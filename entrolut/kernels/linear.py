"""Drop-in PyTorch EntroLUTLinear module backed by fused CUDA GEMV kernels."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from entrolut.kernels.ops import (
    VARIANT_NAMES,
    build_v2_dp4a_dec_lut,
    build_variant_dec_lut,
    compute_max_slab_bytes,
    entrolut_decompress,
    entrolut_gemv,
    fwht_256,
    select_kernel_config,
)

VariantName = Literal[
    "auto",
    "actlut_81",
    "actlut_9x9_shfl",
    "actlut_41_fold",
    "actlut_9x9_smem",
    "direct_lean",
    "direct_ilp2",
    "dp4a_i15",
    "dp4a_i8",
    "v2_ctz_i15",
    "v2_ctz_i8",
    "v2_lock_i15",
    "v2_lock_i8",
]


class EntroLUTLinear(nn.Module):
    """Drop-in replacement for `nn.Linear` consuming `.elut` compressed weights."""

    def __init__(
        self,
        *,
        M: int,
        K: int,
        group_k: int,
        rank: int,
        bitstream_data: torch.Tensor,
        slab_offsets: torch.Tensor,
        thread_byte_offsets: torch.Tensor,
        dec_lut: torch.Tensor,
        scales: torch.Tensor,
        U: torch.Tensor | None = None,
        V: torch.Tensor | None = None,
        u_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        max_slab_bytes: int | None = None,
        slab_k: int = 512,
        rle_mode: str = "none",
        uv_dtype: str = "fp16",
        format_version: str | None = None,
        variant: VariantName = "auto",
        mode: Literal["auto", "wm4", "wk", "wk2_sk", "fused"] = "auto",
        split_k: int = 0,
        decode_max_batch: int = 8,
    ) -> None:
        super().__init__()
        self.in_features = int(K)
        self.out_features = int(M)
        self.M = int(M)
        self.K = int(K)
        self.group_k = int(group_k)
        self.rank = int(rank)
        self.slab_k = int(slab_k)
        self.rle_mode = str(rle_mode)
        self.decode_max_batch = int(decode_max_batch)

        # Infer format_version & uv_dtype cleanly if omitted
        inferred_uv = str(uv_dtype)
        if U is not None and U.numel() > 0:
            if U.dtype == torch.int8:
                inferred_uv = "int8"
            elif hasattr(torch, "float8_e4m3fn") and U.dtype == torch.float8_e4m3fn:
                inferred_uv = "fp8"
        self.uv_dtype = inferred_uv
        self.format_version = (
            str(format_version)
            if format_version is not None
            else ("elut_v2" if (self.slab_k == 1024 or self.rle_mode != "none" or self.uv_dtype != "fp16") else "elut_v1")
        )

        self.variant = variant
        self.mode = mode
        self.split_k = int(split_k)

        self.max_slab_bytes = (
            int(max_slab_bytes)
            if max_slab_bytes is not None and max_slab_bytes > 0
            else compute_max_slab_bytes(slab_offsets)
        )

        # Resolve variant ID once so active_dec_lut is precomputed at load time (4 KB)
        vid, _, _ = select_kernel_config(
            self.M,
            self.K,
            1,
            variant=variant,
            mode=mode,
            split_k=split_k,
            slab_k=self.slab_k,
            rle_mode=self.rle_mode,
        )
        self._resolved_variant_id = vid
        self._resolved_variant_name = VARIANT_NAMES[vid]
        active_lut = build_variant_dec_lut(dec_lut, vid, rle_mode=self.rle_mode)

        # Register canonical .elut buffers
        self.register_buffer("bitstream_data", bitstream_data.contiguous())
        self.register_buffer("slab_offsets", slab_offsets.contiguous())
        self.register_buffer("thread_byte_offsets", thread_byte_offsets.contiguous())
        self.register_buffer("dec_lut", dec_lut.contiguous())
        self.register_buffer("active_dec_lut", active_lut.contiguous())
        if self.slab_k == 1024 and vid not in (8, 9):
            # Cache zero-skip decompressor LUT for fast prefill when running lockstep variant
            self.register_buffer("_v2_decomp_lut", build_v2_dp4a_dec_lut(dec_lut, rle_mode=self.rle_mode).contiguous())
        else:
            self.register_buffer("_v2_decomp_lut", None)

        # Store pre-transposed scales [num_groups, M] for coalesced GPU reads (identical byte count)
        scales_fp16 = scales.to(torch.float16).contiguous()
        self.register_buffer("scales_t", scales_fp16.t().contiguous())

        dev = bitstream_data.device
        if self.rank > 0 and U is not None and V is not None and U.numel() > 0 and V.numel() > 0:
            if self.uv_dtype == "int8":
                if u_scale is None or v_scale is None:
                    raise ValueError("u_scale and v_scale are required when uv_dtype == 'int8'")
                self.register_buffer("U", U.to(torch.int8).contiguous())
                self.register_buffer("V", V.to(torch.int8).contiguous())
                self.register_buffer("u_scale", u_scale.to(torch.float16).contiguous())
                self.register_buffer("v_scale", v_scale.to(torch.float16).contiguous())
            elif self.uv_dtype == "fp8":
                if u_scale is None or v_scale is None:
                    raise ValueError("u_scale and v_scale are required when uv_dtype == 'fp8'")
                # Dequantize fp8 U/V to fp16 once at load time for universal SM80/SM89/SM90 support
                u_fp16 = (U.float() * u_scale.float().unsqueeze(1)).to(torch.float16).contiguous()
                v_fp16 = (V.float() * v_scale.float().unsqueeze(1)).to(torch.float16).contiguous()
                self.register_buffer("U", u_fp16)
                self.register_buffer("V", v_fp16)
                self.register_buffer("u_scale", None)
                self.register_buffer("v_scale", None)
                self.uv_dtype = "fp16"
            else:
                self.register_buffer("U", U.to(torch.float16).contiguous())
                self.register_buffer("V", V.to(torch.float16).contiguous())
                self.register_buffer("u_scale", None)
                self.register_buffer("v_scale", None)
        else:
            self.rank = 0
            empty_dt = torch.int8 if self.uv_dtype == "int8" else torch.float16
            self.register_buffer("U", torch.empty((self.M, 0), dtype=empty_dt, device=dev))
            self.register_buffer("V", torch.empty((0, self.K), dtype=empty_dt, device=dev))
            self.register_buffer("u_scale", None)
            self.register_buffer("v_scale", None)

        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.register_buffer("bias", None)

    @property
    def is_v2(self) -> bool:
        return (
            self.format_version == "elut_v2"
            or self.slab_k == 1024
            or self.rle_mode != "none"
            or self.uv_dtype != "fp16"
        )

    @classmethod
    def from_elut_layer(
        cls,
        layer,
        *,
        variant: VariantName = "auto",
        mode: Literal["auto", "wm4", "wk", "wk2_sk", "fused"] = "auto",
        split_k: int = 0,
        decode_max_batch: int = 8,
    ) -> "EntroLUTLinear":
        """Construct an `EntroLUTLinear` module from an `entrolut.quant.format.EntroLUTLayer`."""
        return cls(
            M=layer.M,
            K=layer.K,
            group_k=layer.group_k,
            rank=layer.rank,
            bitstream_data=layer.bitstream_data,
            slab_offsets=layer.slab_offsets,
            thread_byte_offsets=layer.thread_byte_offsets,
            dec_lut=layer.dec_lut,
            scales=layer.scales,
            U=layer.U,
            V=layer.V,
            u_scale=getattr(layer, "u_scale", None),
            v_scale=getattr(layer, "v_scale", None),
            bias=layer.bias,
            max_slab_bytes=layer.max_slab_bytes,
            slab_k=getattr(layer, "slab_k", 512),
            rle_mode=getattr(layer, "rle_mode", "none"),
            uv_dtype=getattr(layer, "uv_dtype", "fp16"),
            format_version=getattr(layer, "format_version", "elut_v1"),
            variant=variant,
            mode=mode,
            split_k=split_k,
            decode_max_batch=decode_max_batch,
        )

    @classmethod
    def from_elut_file(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cuda",
        variant: VariantName = "auto",
        mode: Literal["auto", "wm4", "wk", "wk2_sk", "fused"] = "auto",
        split_k: int = 0,
    ) -> "EntroLUTLinear":
        """Load a single `.elut` layer file straight into an `EntroLUTLinear` module."""
        from entrolut.quant.format import EntroLUTLayer

        layer = EntroLUTLayer.load(path, device=device)
        return cls.from_elut_layer(layer, variant=variant, mode=mode, split_k=split_k)

    def set_kernel_config(
        self,
        *,
        variant: VariantName | None = None,
        mode: Literal["auto", "wm4", "wk", "wk2_sk", "fused"] | None = None,
        split_k: int | None = None,
    ) -> None:
        """Update kernel dispatch configuration and rebuild `active_dec_lut` on the fly."""
        if variant is not None:
            self.variant = variant
        if mode is not None:
            self.mode = mode
        if split_k is not None:
            self.split_k = int(split_k)
        vid, _, _ = select_kernel_config(
            self.M,
            self.K,
            1,
            variant=self.variant,
            mode=self.mode,
            split_k=self.split_k,
            slab_k=self.slab_k,
            rle_mode=self.rle_mode,
        )
        self._resolved_variant_id = vid
        self._resolved_variant_name = VARIANT_NAMES[vid]
        self.active_dec_lut = build_variant_dec_lut(self.dec_lut, vid, rle_mode=self.rle_mode).contiguous()
        if self.slab_k == 1024 and vid not in (8, 9):
            self._v2_decomp_lut = build_v2_dp4a_dec_lut(self.dec_lut, rle_mode=self.rle_mode).contiguous()
        else:
            self._v2_decomp_lut = None

    def memory_bytes(self) -> int:
        """Exact `.elut` storage bytes (matches `audit_effective_bpw().total_bytes` bit-for-bit)."""
        total = (
            self.bitstream_data.numel() * self.bitstream_data.element_size()
            + self.slab_offsets.numel() * self.slab_offsets.element_size()
            + self.thread_byte_offsets.numel() * self.thread_byte_offsets.element_size()
            + self.dec_lut.numel() * self.dec_lut.element_size()
            + self.scales_t.numel() * self.scales_t.element_size()
            + self.U.numel() * self.U.element_size()
            + self.V.numel() * self.V.element_size()
        )
        if self.u_scale is not None:
            total += self.u_scale.numel() * self.u_scale.element_size()
        if self.v_scale is not None:
            total += self.v_scale.numel() * self.v_scale.element_size()
        return int(total)

    def effective_bpw(self) -> float:
        """Exact effective BPW across all compressed weight buffers."""
        return (self.memory_bytes() * 8.0) / float(self.M * self.K)

    def _forward_prefill_cuda(self, x_2d: torch.Tensor) -> torch.Tensor:
        """Fast GPU prefill (`B > decode_max_batch`) via CUDA FWHT + transient GPU decompress + cuBLAS."""
        orig_dtype = x_2d.dtype
        work_dtype = orig_dtype if orig_dtype in (torch.float16, torch.bfloat16) else torch.float16
        x_work = x_2d if x_2d.dtype == work_dtype else x_2d.to(work_dtype)

        x_rot = fwht_256(x_work)
        if self.slab_k == 1024 or self.rle_mode != "none":
            v2_lut = self.active_dec_lut if self._resolved_variant_id in (8, 9) else self._v2_decomp_lut
            w_tern = entrolut_decompress(
                self.bitstream_data,
                self.slab_offsets,
                self.thread_byte_offsets,
                v2_lut if v2_lut is not None else self.dec_lut,
                self.scales_t,
                M=self.M,
                K=self.K,
                group_k=self.group_k,
                max_slab_bytes=self.max_slab_bytes,
                scales_transposed=True,
                apply_scales=True,
                dtype=work_dtype,
                slab_k=self.slab_k,
                rle_mode=self.rle_mode,
                lut_is_precomputed_v2=(v2_lut is not None),
            )
        else:
            w_tern = entrolut_decompress(
                self.bitstream_data,
                self.slab_offsets,
                self.thread_byte_offsets,
                self.dec_lut,
                self.scales_t,
                M=self.M,
                K=self.K,
                group_k=self.group_k,
                max_slab_bytes=self.max_slab_bytes,
                scales_transposed=True,
                apply_scales=True,
                dtype=work_dtype,
            )
        bias_work = self.bias.to(work_dtype) if self.bias is not None else None
        y = F.linear(x_rot, w_tern, bias_work).float()
        del w_tern

        if self.rank > 0:
            if self.U.dtype == torch.int8:
                v_mat = self.V.to(work_dtype)
                u_mat = self.U.to(work_dtype)
                tmp = F.linear(x_rot, v_mat).float() * self.v_scale.float().unsqueeze(0)
                y = y + F.linear(tmp.to(work_dtype), u_mat).float() * self.u_scale.float().unsqueeze(0)
            else:
                v_mat = self.V if self.V.dtype == work_dtype else self.V.to(work_dtype)
                u_mat = self.U if self.U.dtype == work_dtype else self.U.to(work_dtype)
                tmp = F.linear(x_rot, v_mat)
                y = y + F.linear(tmp, u_mat).float()

        return y.to(orig_dtype)

    def _forward_cpu_fallback(self, x_2d: torch.Tensor) -> torch.Tensor:
        """Bit-exact CPU fallback using `entrolut.quant.reference.entrolut_matvec_ref`."""
        from entrolut.quant.format import EntroLUTLayer
        from entrolut.quant.reference import entrolut_matvec_ref

        layer = EntroLUTLayer(
            bitstream_data=self.bitstream_data,
            slab_offsets=self.slab_offsets,
            thread_byte_offsets=self.thread_byte_offsets,
            dec_lut=self.dec_lut,
            scales=self.scales_t.t().contiguous(),
            U=self.U,
            V=self.V,
            M=self.M,
            K=self.K,
            group_k=self.group_k,
            rank=self.rank,
            slab_k=self.slab_k,
            max_slab_bytes=self.max_slab_bytes,
            format_version=self.format_version,
            bias=self.bias,
            u_scale=self.u_scale,
            v_scale=self.v_scale,
            uv_dtype=self.uv_dtype,
            rle_mode=self.rle_mode,
        )
        return entrolut_matvec_ref(layer, x_2d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.K:
            raise ValueError(f"Expected input last dim {self.K}, got {x.shape[-1]}")

        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.K)
        num_tokens = x_2d.shape[0]

        if not x_2d.is_cuda:
            y_2d = self._forward_cpu_fallback(x_2d)
            return y_2d.reshape(*orig_shape, self.M)

        if num_tokens <= self.decode_max_batch and x_2d.dtype in (torch.float16, torch.bfloat16):
            bias_use = None
            if self.bias is not None:
                bias_use = self.bias if self.bias.dtype == x_2d.dtype else self.bias.to(x_2d.dtype)
                if not bias_use.is_contiguous():
                    bias_use = bias_use.contiguous()
            y_2d = entrolut_gemv(
                x_2d,
                self.bitstream_data,
                self.slab_offsets,
                self.thread_byte_offsets,
                self.active_dec_lut,
                self.scales_t,
                self.U if self.rank > 0 else None,
                self.V if self.rank > 0 else None,
                bias_use,
                M=self.M,
                K=self.K,
                group_k=self.group_k,
                max_slab_bytes=self.max_slab_bytes,
                scales_transposed=True,
                x_already_rotated=False,
                variant=self._resolved_variant_name,
                mode=self.mode,
                split_k=self.split_k,
                lut_is_precomputed=True,
                u_scale=self.u_scale if self.rank > 0 else None,
                v_scale=self.v_scale if self.rank > 0 else None,
                slab_k=self.slab_k,
                rle_mode=self.rle_mode,
            )
            return y_2d.reshape(*orig_shape, self.M)

        y_2d = self._forward_prefill_cuda(x_2d)
        return y_2d.reshape(*orig_shape, self.M)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.K}, out_features={self.M}, slab_k={self.slab_k}, group_k={self.group_k}, "
            f"rank={self.rank}, uv_dtype={self.uv_dtype}, rle_mode={self.rle_mode}, "
            f"eff_bpw={self.effective_bpw():.4f}, variant={self._resolved_variant_name}, bias={self.bias is not None}"
        )
