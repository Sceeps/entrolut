"""Binary .elut serialization, invariant validation, and effective BPW accounting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from entrolut.quant.hadamard import H_BLOCK
from entrolut.quant.huffman import (
    L_MAX,
    NUM_SYMBOLS,
    NUM_SYMBOLS_RLE85,
    SLAB_ALIGN_BYTES,
    SLAB_GUARD_BYTES,
    SLAB_K,
    WARP_M,
    build_pair_dec_lut,
    build_v2_actlut81_dec_lut,
    build_v2_pair_dec_lut,
)
from entrolut.quant.ternarize import UVDtype, dequantize_uv, quantize_uv

ELUT_FORMAT_VERSION: str = "elut_v1"
ELUT_V2_FORMAT_VERSION: str = "elut_v2"
SUPPORTED_FORMAT_VERSIONS = (ELUT_FORMAT_VERSION, ELUT_V2_FORMAT_VERSION)


def _tensor_nbytes(t: torch.Tensor | None) -> int:
    if t is None:
        return 0
    return int(t.numel() * t.element_size())


@dataclass(frozen=True)
class BPWBreakdown:
    """Effective BPW accounting across every `.elut` tensor."""

    M: int
    K: int
    num_weights: int
    bitstream_bytes: int
    slab_offsets_bytes: int
    thread_byte_offsets_bytes: int
    dec_lut_bytes: int
    scales_bytes: int
    u_bytes: int
    v_bytes: int
    total_bytes: int
    total_bits: int
    effective_bpw: float
    bitstream_bpw: float
    slab_offsets_bpw: float
    thread_byte_offsets_bpw: float
    dec_lut_bpw: float
    scales_bpw: float
    svd_bpw: float
    compression_ratio_vs_fp16: float
    uv_scale_bytes: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "M": self.M,
            "K": self.K,
            "num_weights": self.num_weights,
            "bitstream_bytes": self.bitstream_bytes,
            "slab_offsets_bytes": self.slab_offsets_bytes,
            "thread_byte_offsets_bytes": self.thread_byte_offsets_bytes,
            "dec_lut_bytes": self.dec_lut_bytes,
            "scales_bytes": self.scales_bytes,
            "u_bytes": self.u_bytes,
            "v_bytes": self.v_bytes,
            "uv_scale_bytes": self.uv_scale_bytes,
            "total_bytes": self.total_bytes,
            "total_bits": self.total_bits,
            "effective_bpw": self.effective_bpw,
            "bitstream_bpw": self.bitstream_bpw,
            "slab_offsets_bpw": self.slab_offsets_bpw,
            "thread_byte_offsets_bpw": self.thread_byte_offsets_bpw,
            "dec_lut_bpw": self.dec_lut_bpw,
            "scales_bpw": self.scales_bpw,
            "svd_bpw": self.svd_bpw,
            "compression_ratio_vs_fp16": self.compression_ratio_vs_fp16,
        }

    def summary(self) -> str:
        return (
            f"Effective BPW={self.effective_bpw:.4f} ({self.compression_ratio_vs_fp16:.2f}x vs FP16) | "
            f"bitstream={self.bitstream_bpw:.4f}, scales={self.scales_bpw:.4f}, "
            f"thread_off={self.thread_byte_offsets_bpw:.4f}, slab_off={self.slab_offsets_bpw:.4f}, "
            f"lut={self.dec_lut_bpw:.5f}, svd={self.svd_bpw:.4f} | "
            f"total={self.total_bytes / (1024 * 1024):.3f} MiB ({self.M}x{self.K})"
        )


def audit_effective_bpw(
    *,
    M: int,
    K: int,
    bitstream_data: torch.Tensor,
    slab_offsets: torch.Tensor,
    thread_byte_offsets: torch.Tensor,
    dec_lut: torch.Tensor,
    scales: torch.Tensor,
    U: torch.Tensor,
    V: torch.Tensor,
    u_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> BPWBreakdown:
    """Compute exact effective BPW over ALL compressed weight buffers."""
    num_weights = int(M) * int(K)
    if num_weights <= 0:
        raise ValueError(f"Invalid matrix dimensions ({M}, {K})")

    b_stream = _tensor_nbytes(bitstream_data)
    b_slab = _tensor_nbytes(slab_offsets)
    b_thread = _tensor_nbytes(thread_byte_offsets)
    b_lut = _tensor_nbytes(dec_lut)
    b_scales = _tensor_nbytes(scales)
    b_u = _tensor_nbytes(U)
    b_v = _tensor_nbytes(V)
    b_uv_sc = _tensor_nbytes(u_scale) + _tensor_nbytes(v_scale)

    total_bytes = b_stream + b_slab + b_thread + b_lut + b_scales + b_u + b_v + b_uv_sc
    total_bits = total_bytes * 8
    inv_w = 8.0 / float(num_weights)
    eff_bpw = total_bits / float(num_weights)

    return BPWBreakdown(
        M=int(M),
        K=int(K),
        num_weights=num_weights,
        bitstream_bytes=b_stream,
        slab_offsets_bytes=b_slab,
        thread_byte_offsets_bytes=b_thread,
        dec_lut_bytes=b_lut,
        scales_bytes=b_scales,
        u_bytes=b_u,
        v_bytes=b_v,
        uv_scale_bytes=b_uv_sc,
        total_bytes=total_bytes,
        total_bits=total_bits,
        effective_bpw=eff_bpw,
        bitstream_bpw=b_stream * inv_w,
        slab_offsets_bpw=b_slab * inv_w,
        thread_byte_offsets_bpw=b_thread * inv_w,
        dec_lut_bpw=b_lut * inv_w,
        scales_bpw=b_scales * inv_w,
        svd_bpw=(b_u + b_v + b_uv_sc) * inv_w,
        compression_ratio_vs_fp16=16.0 / eff_bpw if eff_bpw > 0 else float("inf"),
    )


def _expected_uv_torch_dtype(uv_dtype: str) -> torch.dtype:
    if uv_dtype == "fp16":
        return torch.float16
    if uv_dtype == "int8":
        return torch.int8
    if uv_dtype == "fp8":
        return torch.float8_e4m3fn
    raise ValueError(f"Unsupported uv_dtype={uv_dtype!r}")


@dataclass
class EntroLUTLayer:
    """In-memory representation of a single `.elut` quantized linear weight matrix."""

    bitstream_data: torch.Tensor          # 1D uint8, len % 16 == 0
    slab_offsets: torch.Tensor            # [M//32, K//slab_k + 1] uint32
    thread_byte_offsets: torch.Tensor     # [M//32, K//slab_k, 32] uint16
    dec_lut: torch.Tensor                 # [1024] uint16
    scales: torch.Tensor                  # [M, K//group_k] float16
    U: torch.Tensor                       # [M, rank] float16 | int8 | float8_e4m3fn
    V: torch.Tensor                       # [rank, K] float16 | int8 | float8_e4m3fn
    M: int
    K: int
    group_k: int
    rank: int
    h_block: int = H_BLOCK
    warp_m: int = WARP_M
    slab_k: int = SLAB_K
    l_max: int = L_MAX
    max_slab_bytes: int = 0
    thread_align_bytes: int = 1
    slab_guard_bytes: int = SLAB_GUARD_BYTES
    format_version: str = ELUT_FORMAT_VERSION
    bias: torch.Tensor | None = None
    # `.elut` fields (default to slab_k=512 defaults for backwards compatibility)
    u_scale: torch.Tensor | None = None   # [M] float16 when uv_dtype in ("int8", "fp8")
    v_scale: torch.Tensor | None = None   # [rank] float16 when uv_dtype in ("int8", "fp8")
    uv_dtype: UVDtype = "fp16"
    rle_mode: str = "none"                # "none" (v1), "ctz" (v2 default), "rle85"

    def __post_init__(self) -> None:
        if self.max_slab_bytes <= 0 and self.slab_offsets.numel() > 0:
            off_np = self.slab_offsets.detach().cpu().numpy().astype(np.int64)
            diffs = off_np[:, 1:] - off_np[:, :-1]
            self.max_slab_bytes = int(diffs.max()) if diffs.size > 0 else 0

    @property
    def is_v2(self) -> bool:
        return (
            self.format_version == ELUT_V2_FORMAT_VERSION
            or self.rle_mode != "none"
            or self.uv_dtype != "fp16"
            or self.slab_k != SLAB_K
        )

    def validate(self) -> None:
        """Strictly validate all `.elut` binary, dtype, shape, and alignment invariants."""
        if self.format_version not in SUPPORTED_FORMAT_VERSIONS:
            raise ValueError(f"Unsupported format_version={self.format_version!r}")
        if self.rle_mode not in ("none", "ctz", "rle85"):
            raise ValueError(f"Unsupported rle_mode={self.rle_mode!r}")
        if self.M <= 0 or self.M % self.warp_m != 0:
            raise ValueError(f"M={self.M} must be a positive multiple of warp_m={self.warp_m}")
        if self.K <= 0 or self.K % self.slab_k != 0 or self.K % self.h_block != 0:
            raise ValueError(
                f"K={self.K} must be a positive multiple of slab_k={self.slab_k} and h_block={self.h_block}"
            )
        if self.group_k <= 0 or self.group_k % self.slab_k != 0 or self.K % self.group_k != 0:
            raise ValueError(
                f"group_k={self.group_k} must be a positive multiple of slab_k={self.slab_k} dividing K={self.K}"
            )

        num_tiles = self.M // self.warp_m
        num_slabs = self.K // self.slab_k
        num_groups = self.K // self.group_k
        lut_size = 1 << self.l_max

        if self.bitstream_data.dtype != torch.uint8 or self.bitstream_data.ndim != 1:
            raise ValueError(f"bitstream_data must be 1D uint8, got {self.bitstream_data.dtype} {tuple(self.bitstream_data.shape)}")
        if not self.bitstream_data.is_contiguous():
            raise ValueError("bitstream_data must be contiguous")
        if self.bitstream_data.numel() % SLAB_ALIGN_BYTES != 0:
            raise ValueError(f"bitstream_data length {self.bitstream_data.numel()} is not 16-byte aligned")

        if self.slab_offsets.dtype != torch.uint32 or tuple(self.slab_offsets.shape) != (num_tiles, num_slabs + 1):
            raise ValueError(
                f"slab_offsets must be uint32[{(num_tiles, num_slabs + 1)}], "
                f"got {self.slab_offsets.dtype}{tuple(self.slab_offsets.shape)}"
            )
        if not self.slab_offsets.is_contiguous():
            raise ValueError("slab_offsets must be contiguous")

        if self.thread_byte_offsets.dtype != torch.uint16 or tuple(self.thread_byte_offsets.shape) != (num_tiles, num_slabs, self.warp_m):
            raise ValueError(
                f"thread_byte_offsets must be uint16[{(num_tiles, num_slabs, self.warp_m)}], "
                f"got {self.thread_byte_offsets.dtype}{tuple(self.thread_byte_offsets.shape)}"
            )
        if not self.thread_byte_offsets.is_contiguous():
            raise ValueError("thread_byte_offsets must be contiguous")

        if self.dec_lut.dtype != torch.uint16 or tuple(self.dec_lut.shape) != (lut_size,):
            raise ValueError(
                f"dec_lut must be uint16[({lut_size},)], got {self.dec_lut.dtype}{tuple(self.dec_lut.shape)}"
            )
        if not self.dec_lut.is_contiguous():
            raise ValueError("dec_lut must be contiguous")

        if self.scales.dtype != torch.float16 or tuple(self.scales.shape) != (self.M, num_groups):
            raise ValueError(
                f"scales must be float16[{(self.M, num_groups)}], got {self.scales.dtype}{tuple(self.scales.shape)}"
            )
        if not torch.isfinite(self.scales).all():
            raise ValueError("scales contains non-finite values")

        exp_uv_dt = _expected_uv_torch_dtype(self.uv_dtype)
        if self.U.dtype != exp_uv_dt or tuple(self.U.shape) != (self.M, self.rank):
            raise ValueError(f"U must be {exp_uv_dt}[{(self.M, self.rank)}], got {self.U.dtype}{tuple(self.U.shape)}")
        if self.V.dtype != exp_uv_dt or tuple(self.V.shape) != (self.rank, self.K):
            raise ValueError(f"V must be {exp_uv_dt}[{(self.rank, self.K)}], got {self.V.dtype}{tuple(self.V.shape)}")

        if self.uv_dtype == "fp16":
            if self.rank > 0 and (not torch.isfinite(self.U).all() or not torch.isfinite(self.V).all()):
                raise ValueError("U or V contains non-finite values")
        else:
            if self.rank > 0:
                if self.u_scale is None or self.u_scale.dtype != torch.float16 or tuple(self.u_scale.shape) != (self.M,):
                    raise ValueError(f"u_scale must be float16[({self.M},)] for uv_dtype={self.uv_dtype!r}")
                if self.v_scale is None or self.v_scale.dtype != torch.float16 or tuple(self.v_scale.shape) != (self.rank,):
                    raise ValueError(f"v_scale must be float16[({self.rank},)] for uv_dtype={self.uv_dtype!r}")
                if not torch.isfinite(self.u_scale).all() or not torch.isfinite(self.v_scale).all():
                    raise ValueError("u_scale or v_scale contains non-finite values")

        if self.bias is not None and tuple(self.bias.shape) != (self.M,):
            raise ValueError(f"bias must have shape ({self.M},), got {tuple(self.bias.shape)}")

        off_np = self.slab_offsets.detach().cpu().numpy().astype(np.int64)
        if int(off_np[0, 0]) != 0:
            raise ValueError(f"slab_offsets[0, 0] must be 0, got {int(off_np[0, 0])}")
        if int(off_np[-1, -1]) != self.bitstream_data.numel():
            raise ValueError(
                f"slab_offsets[-1, -1]={int(off_np[-1, -1])} != bitstream_data.numel()={self.bitstream_data.numel()}"
            )
        if np.any((off_np % SLAB_ALIGN_BYTES) != 0):
            raise ValueError("All slab_offsets must be 16-byte aligned")
        diffs = off_np[:, 1:] - off_np[:, :-1]
        if np.any(diffs <= 0):
            raise ValueError("All slab lengths must be strictly positive")
        if num_tiles > 1 and np.any(off_np[:-1, -1] != off_np[1:, 0]):
            raise ValueError("Row-tile boundaries in slab_offsets are not contiguous")

        t_off_np = self.thread_byte_offsets.detach().cpu().numpy().astype(np.int64)
        if np.any(t_off_np[:, :, 0] != 0):
            raise ValueError("Thread 0 offset inside every slab must be 0")
        if np.any(t_off_np[:, :, 1:] < t_off_np[:, :, :-1]):
            raise ValueError("thread_byte_offsets must be non-decreasing across threads 0..31")
        if np.any(t_off_np[:, :, -1] >= diffs):
            raise ValueError("thread_byte_offsets exceeds slab length")

        max_sym = NUM_SYMBOLS_RLE85 if self.rle_mode == "rle85" else NUM_SYMBOLS
        lut_np = self.dec_lut.detach().cpu().numpy().astype(np.int32)
        lens = lut_np >> 7
        syms = lut_np & 0x7F
        if np.any(lens < 1) or np.any(lens > self.l_max):
            raise ValueError(f"dec_lut contains code_len outside [1..{self.l_max}]")
        if np.any(syms >= max_sym):
            raise ValueError(f"dec_lut contains sym_id >= {max_sym} for rle_mode={self.rle_mode!r}")

    def to(self, device: torch.device | str) -> EntroLUTLayer:
        """Return a new EntroLUTLayer with all tensors moved to `device`."""
        return EntroLUTLayer(
            bitstream_data=self.bitstream_data.to(device),
            slab_offsets=self.slab_offsets.to(device),
            thread_byte_offsets=self.thread_byte_offsets.to(device),
            dec_lut=self.dec_lut.to(device),
            scales=self.scales.to(device),
            U=self.U.to(device),
            V=self.V.to(device),
            M=self.M,
            K=self.K,
            group_k=self.group_k,
            rank=self.rank,
            h_block=self.h_block,
            warp_m=self.warp_m,
            slab_k=self.slab_k,
            l_max=self.l_max,
            max_slab_bytes=self.max_slab_bytes,
            thread_align_bytes=self.thread_align_bytes,
            slab_guard_bytes=self.slab_guard_bytes,
            format_version=self.format_version,
            bias=self.bias.to(device) if self.bias is not None else None,
            u_scale=self.u_scale.to(device) if self.u_scale is not None else None,
            v_scale=self.v_scale.to(device) if self.v_scale is not None else None,
            uv_dtype=self.uv_dtype,
            rle_mode=self.rle_mode,
        )

    def pair_dec_lut(self) -> torch.Tensor:
        """Build 9+9 pair-split decode LUT `[1024]` uint16 from `self.dec_lut`."""
        return build_pair_dec_lut(self.dec_lut)

    def v2_pair_dec_lut(self) -> torch.Tensor:
        """Build unified zero-skip 9+9 pair-split decode LUT `[1024]` uint16."""
        mode = self.rle_mode if self.rle_mode in ("ctz", "rle85") else "ctz"
        return build_v2_pair_dec_lut(self.dec_lut, rle_mode=mode)  # type: ignore[arg-type]

    def v2_actlut81_dec_lut(self) -> torch.Tensor:
        """Build unified zero-skip 81-entry ActLUT decode table `[1024]` uint16."""
        mode = self.rle_mode if self.rle_mode in ("ctz", "rle85") else "ctz"
        return build_v2_actlut81_dec_lut(self.dec_lut, rle_mode=mode)  # type: ignore[arg-type]

    def export_uv_fp(self, dtype: torch.dtype = torch.float16) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize `U, V` to floating-point master weights (for In-format distillation)."""
        return dequantize_uv(self.U, self.V, self.u_scale, self.v_scale, dtype=dtype)

    def with_updated_uv_scales(
        self,
        U_fp: torch.Tensor,
        V_fp: torch.Tensor,
        scales_fp: torch.Tensor | None = None,
        *,
        uv_dtype: UVDtype | None = None,
    ) -> EntroLUTLayer:
        """Return a new layer with frozen bitstream and updated distilled `U, V, scales` (+0.000 BPW)."""
        target_uv_dt = self.uv_dtype if uv_dtype is None else uv_dtype
        U_q, V_q, u_sc, v_sc = quantize_uv(U_fp.detach(), V_fp.detach(), uv_dtype=target_uv_dt)
        new_scales = (
            scales_fp.detach().to(torch.float32).clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
            if scales_fp is not None
            else self.scales
        )
        updated = EntroLUTLayer(
            bitstream_data=self.bitstream_data,
            slab_offsets=self.slab_offsets,
            thread_byte_offsets=self.thread_byte_offsets,
            dec_lut=self.dec_lut,
            scales=new_scales,
            U=U_q,
            V=V_q,
            M=self.M,
            K=self.K,
            group_k=self.group_k,
            rank=int(U_q.shape[1]),
            h_block=self.h_block,
            warp_m=self.warp_m,
            slab_k=self.slab_k,
            l_max=self.l_max,
            max_slab_bytes=self.max_slab_bytes,
            thread_align_bytes=self.thread_align_bytes,
            slab_guard_bytes=self.slab_guard_bytes,
            format_version=self.format_version,
            bias=self.bias,
            u_scale=u_sc,
            v_scale=v_sc,
            uv_dtype=target_uv_dt,
            rle_mode=self.rle_mode,
        )
        updated.validate()
        return updated

    def audit_bpw(self) -> BPWBreakdown:
        """Return effective BPW accounting for this layer (includes u_scale/v_scale)."""
        return audit_effective_bpw(
            M=self.M,
            K=self.K,
            bitstream_data=self.bitstream_data,
            slab_offsets=self.slab_offsets,
            thread_byte_offsets=self.thread_byte_offsets,
            dec_lut=self.dec_lut,
            scales=self.scales,
            U=self.U,
            V=self.V,
            u_scale=self.u_scale,
            v_scale=self.v_scale,
        )

    def _metadata_dict(self) -> dict[str, str]:
        meta = {
            "format_version": self.format_version,
            "M": str(self.M),
            "K": str(self.K),
            "group_k": str(self.group_k),
            "rank": str(self.rank),
            "h_block": str(self.h_block),
            "warp_m": str(self.warp_m),
            "slab_k": str(self.slab_k),
            "l_max": str(self.l_max),
            "max_slab_bytes": str(self.max_slab_bytes),
            "thread_align_bytes": str(self.thread_align_bytes),
            "slab_guard_bytes": str(self.slab_guard_bytes),
            "has_bias": "1" if self.bias is not None else "0",
        }
        if self.is_v2:
            meta["uv_dtype"] = self.uv_dtype
            meta["rle_mode"] = self.rle_mode
            meta["has_uv_scales"] = "1" if (self.u_scale is not None and self.v_scale is not None and self.rank > 0) else "0"
        return meta

    def _tensor_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        p = f"{prefix}." if prefix else ""
        tensors: dict[str, torch.Tensor] = {
            f"{p}bitstream_data": self.bitstream_data.detach().cpu().contiguous(),
            f"{p}slab_offsets": self.slab_offsets.detach().cpu().contiguous(),
            f"{p}thread_byte_offsets": self.thread_byte_offsets.detach().cpu().contiguous(),
            f"{p}dec_lut": self.dec_lut.detach().cpu().contiguous(),
            f"{p}scales": self.scales.detach().cpu().contiguous(),
        }
        if self.rank > 0:
            tensors[f"{p}U"] = self.U.detach().cpu().contiguous()
            tensors[f"{p}V"] = self.V.detach().cpu().contiguous()
            if self.u_scale is not None and self.v_scale is not None:
                tensors[f"{p}u_scale"] = self.u_scale.detach().cpu().contiguous()
                tensors[f"{p}v_scale"] = self.v_scale.detach().cpu().contiguous()
        if self.bias is not None:
            tensors[f"{p}bias"] = self.bias.detach().cpu().contiguous()
        return tensors

    def save(self, path: str | Path) -> Path:
        """Serialize a single `.elut` layer to disk (safetensors container with metadata)."""
        self.validate()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(self._tensor_dict(), str(out_path), metadata=self._metadata_dict())
        return out_path

    @classmethod
    def _from_safe_open(
        cls,
        f,
        meta: dict[str, str],
        *,
        prefix: str = "",
        device: str | torch.device = "cpu",
    ) -> EntroLUTLayer:
        p = f"{prefix}." if prefix else ""
        fmt = meta.get("format_version", ELUT_FORMAT_VERSION)
        if fmt not in SUPPORTED_FORMAT_VERSIONS:
            raise ValueError(f"Unsupported format_version={fmt!r}")
        M = int(meta["M"])
        K = int(meta["K"])
        group_k = int(meta["group_k"])
        rank = int(meta["rank"])
        uv_dtype: UVDtype = meta.get("uv_dtype", "fp16")  # type: ignore[assignment]
        rle_mode = meta.get("rle_mode", "none")
        uv_tdt = _expected_uv_torch_dtype(uv_dtype)

        if rank > 0:
            U = f.get_tensor(f"{p}U")
            V = f.get_tensor(f"{p}V")
            if meta.get("has_uv_scales") == "1":
                u_scale = f.get_tensor(f"{p}u_scale")
                v_scale = f.get_tensor(f"{p}v_scale")
            else:
                u_scale, v_scale = None, None
        else:
            U = torch.empty((M, 0), dtype=uv_tdt, device=device)
            V = torch.empty((0, K), dtype=uv_tdt, device=device)
            u_scale = torch.empty((M,), dtype=torch.float16, device=device) if uv_dtype != "fp16" else None
            v_scale = torch.empty((0,), dtype=torch.float16, device=device) if uv_dtype != "fp16" else None

        bias = f.get_tensor(f"{p}bias") if meta.get("has_bias") == "1" else None
        layer = cls(
            bitstream_data=f.get_tensor(f"{p}bitstream_data"),
            slab_offsets=f.get_tensor(f"{p}slab_offsets"),
            thread_byte_offsets=f.get_tensor(f"{p}thread_byte_offsets"),
            dec_lut=f.get_tensor(f"{p}dec_lut"),
            scales=f.get_tensor(f"{p}scales"),
            U=U,
            V=V,
            M=M,
            K=K,
            group_k=group_k,
            rank=rank,
            h_block=int(meta.get("h_block", H_BLOCK)),
            warp_m=int(meta.get("warp_m", WARP_M)),
            slab_k=int(meta.get("slab_k", SLAB_K)),
            l_max=int(meta.get("l_max", L_MAX)),
            max_slab_bytes=int(meta.get("max_slab_bytes", 0)),
            thread_align_bytes=int(meta.get("thread_align_bytes", 1)),
            slab_guard_bytes=int(meta.get("slab_guard_bytes", SLAB_GUARD_BYTES)),
            format_version=fmt,
            bias=bias,
            u_scale=u_scale,
            v_scale=v_scale,
            uv_dtype=uv_dtype,
            rle_mode=rle_mode,
        )
        layer.validate()
        return layer

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> EntroLUTLayer:
        """Deserialize a single `.elut` layer from disk and validate invariants."""
        in_path = Path(path)
        with safe_open(str(in_path), framework="pt", device=str(device)) as f:
            meta = f.metadata() or {}
            return cls._from_safe_open(f, meta, prefix="", device=device)


def save_elut_checkpoint(layers: Mapping[str, EntroLUTLayer], path: str | Path) -> Path:
    """Save a dictionary of named `.elut` layers into a single safetensors file."""
    tensors: dict[str, torch.Tensor] = {}
    layers_meta: dict[str, dict[str, str]] = {}
    has_v2 = False
    for name, layer in layers.items():
        layer.validate()
        if layer.is_v2:
            has_v2 = True
        layers_meta[name] = layer._metadata_dict()
        tensors.update(layer._tensor_dict(prefix=name))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": ELUT_V2_FORMAT_VERSION if has_v2 else ELUT_FORMAT_VERSION,
        "elut_layers_json": json.dumps(layers_meta, separators=(",", ":")),
    }
    save_file(tensors, str(out_path), metadata=metadata)
    return out_path


def load_elut_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> Dict[str, EntroLUTLayer]:
    """Load a multi-layer `.elut` checkpoint saved by `save_elut_checkpoint`."""
    in_path = Path(path)
    result: Dict[str, EntroLUTLayer] = {}
    with safe_open(str(in_path), framework="pt", device=str(device)) as f:
        top_meta = f.metadata() or {}
        if top_meta.get("format_version") not in SUPPORTED_FORMAT_VERSIONS:
            raise ValueError(f"Unsupported format_version={top_meta.get('format_version')!r}")
        layers_meta: dict[str, dict[str, str]] = json.loads(top_meta["elut_layers_json"])
        for name, meta in layers_meta.items():
            result[name] = EntroLUTLayer._from_safe_open(f, meta, prefix=name, device=device)
    return result


def audit_model_bpw(layers: Mapping[str, EntroLUTLayer]) -> dict[str, float | int]:
    """Aggregate effective BPW across a collection of `.elut` layers."""
    total_weights = 0
    total_bytes = 0
    sums = {
        "bitstream_bytes": 0,
        "slab_offsets_bytes": 0,
        "thread_byte_offsets_bytes": 0,
        "dec_lut_bytes": 0,
        "scales_bytes": 0,
        "u_bytes": 0,
        "v_bytes": 0,
        "uv_scale_bytes": 0,
    }
    for layer in layers.values():
        b = layer.audit_bpw()
        total_weights += b.num_weights
        total_bytes += b.total_bytes
        sums["bitstream_bytes"] += b.bitstream_bytes
        sums["slab_offsets_bytes"] += b.slab_offsets_bytes
        sums["thread_byte_offsets_bytes"] += b.thread_byte_offsets_bytes
        sums["dec_lut_bytes"] += b.dec_lut_bytes
        sums["scales_bytes"] += b.scales_bytes
        sums["u_bytes"] += b.u_bytes
        sums["v_bytes"] += b.v_bytes
        sums["uv_scale_bytes"] += b.uv_scale_bytes

    inv_w = 8.0 / float(max(total_weights, 1))
    eff_bpw = total_bytes * inv_w
    return {
        "num_layers": len(layers),
        "num_weights": total_weights,
        "total_bytes": total_bytes,
        "effective_bpw": eff_bpw,
        "bitstream_bpw": sums["bitstream_bytes"] * inv_w,
        "slab_offsets_bpw": sums["slab_offsets_bytes"] * inv_w,
        "thread_byte_offsets_bpw": sums["thread_byte_offsets_bytes"] * inv_w,
        "dec_lut_bpw": sums["dec_lut_bytes"] * inv_w,
        "scales_bpw": sums["scales_bytes"] * inv_w,
        "svd_bpw": (sums["u_bytes"] + sums["v_bytes"] + sums["uv_scale_bytes"]) * inv_w,
        "compression_ratio_vs_fp16": 16.0 / eff_bpw if eff_bpw > 0 else float("inf"),
    }
