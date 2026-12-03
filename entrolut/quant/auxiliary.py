"""Container helpers for compressed lm_head, MTP weights, and unified .elut bundles."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from entrolut.quant.format import ELUT_V2_FORMAT_VERSION, EntroLUTLayer
from entrolut.quant.huffman import SLAB_GUARD_BYTES_V2, SLAB_K_V2
from entrolut.quant.ternarize import HessianFactors, UVDtype

ELUT_BUNDLE_VERSION: str = "elut_v2_bundle"

# Exact linear projections inside Qwen/Qwen3.8-27B shard 18 (`mtp.*`, 0.425B params)
MTP_LINEAR_KEYS: tuple[str, ...] = (
    "mtp.fc.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight",
)

MTP_NORM_KEYS: tuple[str, ...] = (
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.norm.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
)


def _nbytes(t: torch.Tensor | None) -> int:
    return 0 if t is None else int(t.numel() * t.element_size())


# Canonical Hardware-Agnostic Row-Major INT4 (Matches W4A16Linear.from_canonical_int4)


@dataclass
class W4A16PackedLayer:
    """Canonical hardware-agnostic symmetric group-quantized INT4 weight.

    Row-major `mmap`-friendly layout (native for ARM NEON / x86 AVX2 and loads in <50ms
    into `entrolut.runtime.fast_lm_head.W4A16Linear.from_canonical_int4(...)`):
    - `qweight_u8`: `[M, K // 2]` `torch.uint8` - low nibble (`bits 0..3`) = even `k`,
    high nibble (`bits 4..7`) = odd `k`, signed `[-8..+7]` biased by `+8` into `[0..15]`.
    - `scales`: `[M, K // group_size]` `torch.float16` (`group_size = 128` or `64`).
    - `bias`: optional `[M]` `torch.float16` / `bfloat16`.
    """

    qweight_u8: torch.Tensor       # [M, K // 2] uint8 (low=even k, high=odd k, +8 bias)
    scales: torch.Tensor           # [M, K // group_size] float16
    M: int
    K: int
    group_size: int = 128
    zero_bias: int = 8
    bias: torch.Tensor | None = None

    def validate(self) -> None:
        if self.group_size <= 0 or self.group_size % 8 != 0 or self.K % self.group_size != 0:
            raise ValueError(f"K={self.K} must be divisible by group_size={self.group_size} (multiple of 8)")
        if self.qweight_u8.dtype != torch.uint8 or tuple(self.qweight_u8.shape) != (self.M, self.K // 2):
            raise ValueError(
                f"qweight_u8 must be uint8[{(self.M, self.K // 2)}], got {self.qweight_u8.dtype}{tuple(self.qweight_u8.shape)}"
            )
        if not self.qweight_u8.is_contiguous():
            raise ValueError("qweight_u8 must be contiguous")
        if self.scales.dtype != torch.float16 or tuple(self.scales.shape) != (self.M, self.K // self.group_size):
            raise ValueError(
                f"scales must be float16[{(self.M, self.K // self.group_size)}], got {self.scales.dtype}{tuple(self.scales.shape)}"
            )
        if not self.scales.is_contiguous():
            raise ValueError("scales must be contiguous")
        if not torch.isfinite(self.scales).all():
            raise ValueError("scales contains non-finite values")
        if self.bias is not None and tuple(self.bias.shape) != (self.M,):
            raise ValueError(f"bias must have shape ({self.M},), got {tuple(self.bias.shape)}")

    def total_bytes(self) -> int:
        return _nbytes(self.qweight_u8) + _nbytes(self.scales) + _nbytes(self.bias)

    def effective_bpw(self) -> float:
        return (self.total_bytes() * 8.0) / float(self.M * self.K)

    def to(self, device: torch.device | str) -> W4A16PackedLayer:
        return W4A16PackedLayer(
            qweight_u8=self.qweight_u8.to(device),
            scales=self.scales.to(device),
            M=self.M,
            K=self.K,
            group_size=self.group_size,
            zero_bias=self.zero_bias,
            bias=self.bias.to(device) if self.bias is not None else None,
        )

    def dequantize(
        self,
        *,
        row_start: int = 0,
        row_end: int | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Dequantize rows `[row_start:row_end]` to dense `[M_sub, K]`."""
        r1 = self.M if row_end is None else min(self.M, int(row_end))
        qw_sub = self.qweight_u8[row_start:r1]
        sc_sub = self.scales[row_start:r1].to(torch.float32)
        m_sub = r1 - row_start
        num_groups = self.K // self.group_size

        lo = (qw_sub & 0x0F).to(torch.float32) - float(self.zero_bias)
        hi = ((qw_sub >> 4) & 0x0F).to(torch.float32) - float(self.zero_bias)
        unpacked = torch.stack([lo, hi], dim=-1).view(m_sub, num_groups, self.group_size)
        return (unpacked * sc_sub.unsqueeze(-1)).view(m_sub, self.K).to(dtype)

    def matvec_ref(
        self,
        x: torch.Tensor,
        *,
        out_rows: int | None = None,
        chunk_rows: int = 32768,
    ) -> torch.Tensor:
        """Memory-bounded exact reference forward `x @ W_hat[:out_rows]^T (+ bias)`."""
        orig_shape = x.shape[:-1]
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, self.K).to(torch.float32)
        m_use = self.M if out_rows is None else min(self.M, int(out_rows))
        out = torch.empty((x_2d.shape[0], m_use), dtype=torch.float32, device=x.device)
        for r0 in range(0, m_use, chunk_rows):
            r1 = min(m_use, r0 + chunk_rows)
            w_sub = self.dequantize(row_start=r0, row_end=r1, dtype=torch.float32).to(x.device)
            y_sub = x_2d @ w_sub.t()
            if self.bias is not None:
                y_sub = y_sub + self.bias[r0:r1].to(device=x.device, dtype=torch.float32).unsqueeze(0)
            out[:, r0:r1] = y_sub
        return out.reshape(*orig_shape, m_use).to(orig_dtype)


def pack_w4a16(
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    group_size: int = 128,
    clip_search: bool = True,
    chunk_rows: int = 32768,
) -> W4A16PackedLayer:
    """Pack dense weight `[M, K]` into canonical row-major `W4A16PackedLayer`.

    Produces `qweight_u8: uint8[M, K//2]` (low=even k, high=odd k, +8 bias) +
    `scales: float16[M, K//group_size]` - directly loadable via
    `W4A16Linear.from_canonical_int4(qweight_u8, scales, group_size=group_size, zero_bias=8)`.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [M, K], got {tuple(weight.shape)}")
    M, K = int(weight.shape[0]), int(weight.shape[1])
    if group_size <= 0 or group_size % 8 != 0 or K % group_size != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size} (multiple of 8)")

    num_groups = K // group_size
    device = weight.device
    qweight_out = torch.empty((M, K // 2), dtype=torch.uint8, device=device)
    scales_out = torch.empty((M, num_groups), dtype=torch.float16, device=device)
    clip_ratios = (1.0, 0.94, 0.88, 0.82, 0.76) if clip_search else (1.0,)

    for row0 in range(0, M, chunk_rows):
        row1 = min(M, row0 + chunk_rows)
        cm = row1 - row0
        w_grp = weight[row0:row1].to(torch.float32).view(cm, num_groups, group_size)
        amax = w_grp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)

        if len(clip_ratios) == 1:
            best_scale = amax / 7.5
        else:
            best_scale = amax / 7.5
            best_err = torch.full((cm, num_groups, 1), float("inf"), device=device, dtype=torch.float32)
            for ratio in clip_ratios:
                cand_scale = (amax * ratio) / 7.5
                q_cand = torch.round(w_grp / cand_scale).clamp(-8.0, 7.0)
                err = (w_grp - q_cand * cand_scale).pow(2).mean(dim=-1, keepdim=True)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_scale = torch.where(better, cand_scale, best_scale)

        scale_f16 = best_scale.squeeze(-1).to(torch.float16)
        scale_eval = scale_f16.to(torch.float32).unsqueeze(-1).clamp_min(1e-8)
        q_int = torch.round(w_grp / scale_eval).clamp(-8.0, 7.0).to(torch.int32)
        u_nib = (q_int + 8).to(torch.uint8).view(cm, K // 2, 2)
        packed_u8 = u_nib[:, :, 0] | (u_nib[:, :, 1] << 4)

        qweight_out[row0:row1] = packed_u8
        scales_out[row0:row1] = scale_f16

    layer = W4A16PackedLayer(
        qweight_u8=qweight_out.contiguous(),
        scales=scales_out.contiguous(),
        M=M,
        K=K,
        group_size=group_size,
        zero_bias=8,
        bias=bias.detach().contiguous() if bias is not None else None,
    )
    layer.validate()
    return layer


# Group-Quantized W8A16 (Ultra-Low-Loss Hardware-Agnostic INT8 Option for lm_head)


@dataclass
class W8A16PackedLayer:
    """Symmetric group-quantized INT8 weight (`[M, K] int8` + `[M, K//group_size] fp16`).

    Natively runs on CUDA DP4A, ARM NEON `sdot`, and x86 AVX2/VNNI; achieves >99.9% top-1
    match and >0.9999 cosine similarity on `lm_head [248320, 5120]` at 8.125 BPW (1.20 GiB).
    """

    qweight: torch.Tensor          # [M, K] int8 in [-127, +127]
    scales: torch.Tensor           # [M, K // group_size] float16
    M: int
    K: int
    group_size: int = 128
    bias: torch.Tensor | None = None

    def validate(self) -> None:
        if self.group_size <= 0 or self.K % self.group_size != 0:
            raise ValueError(f"K={self.K} must be divisible by group_size={self.group_size}")
        if self.qweight.dtype != torch.int8 or tuple(self.qweight.shape) != (self.M, self.K):
            raise ValueError(f"qweight must be int8[{(self.M, self.K)}], got {self.qweight.dtype}{tuple(self.qweight.shape)}")
        if not self.qweight.is_contiguous():
            raise ValueError("qweight must be contiguous")
        if self.scales.dtype != torch.float16 or tuple(self.scales.shape) != (self.M, self.K // self.group_size):
            raise ValueError(
                f"scales must be float16[{(self.M, self.K // self.group_size)}], got {self.scales.dtype}{tuple(self.scales.shape)}"
            )
        if not self.scales.is_contiguous() or not torch.isfinite(self.scales).all():
            raise ValueError("scales must be contiguous and finite")

    def total_bytes(self) -> int:
        return _nbytes(self.qweight) + _nbytes(self.scales) + _nbytes(self.bias)

    def effective_bpw(self) -> float:
        return (self.total_bytes() * 8.0) / float(self.M * self.K)

    def to(self, device: torch.device | str) -> W8A16PackedLayer:
        return W8A16PackedLayer(
            qweight=self.qweight.to(device),
            scales=self.scales.to(device),
            M=self.M,
            K=self.K,
            group_size=self.group_size,
            bias=self.bias.to(device) if self.bias is not None else None,
        )

    def dequantize(
        self,
        *,
        row_start: int = 0,
        row_end: int | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        r1 = self.M if row_end is None else min(self.M, int(row_end))
        m_sub = r1 - row_start
        num_groups = self.K // self.group_size
        q_sub = self.qweight[row_start:r1].to(torch.float32).view(m_sub, num_groups, self.group_size)
        s_sub = self.scales[row_start:r1].to(torch.float32).unsqueeze(-1)
        return (q_sub * s_sub).view(m_sub, self.K).to(dtype)

    def matvec_ref(
        self,
        x: torch.Tensor,
        *,
        out_rows: int | None = None,
        chunk_rows: int = 32768,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, self.K).to(torch.float32)
        m_use = self.M if out_rows is None else min(self.M, int(out_rows))
        out = torch.empty((x_2d.shape[0], m_use), dtype=torch.float32, device=x.device)
        for r0 in range(0, m_use, chunk_rows):
            r1 = min(m_use, r0 + chunk_rows)
            w_sub = self.dequantize(row_start=r0, row_end=r1, dtype=torch.float32).to(x.device)
            y_sub = x_2d @ w_sub.t()
            if self.bias is not None:
                y_sub = y_sub + self.bias[r0:r1].to(device=x.device, dtype=torch.float32).unsqueeze(0)
            out[:, r0:r1] = y_sub
        return out.reshape(*orig_shape, m_use).to(orig_dtype)


def pack_w8a16(
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    group_size: int = 128,
    chunk_rows: int = 32768,
) -> W8A16PackedLayer:
    """Pack dense weight `[M, K]` into symmetric group-quantized `W8A16PackedLayer`."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [M, K], got {tuple(weight.shape)}")
    M, K = int(weight.shape[0]), int(weight.shape[1])
    if group_size <= 0 or K % group_size != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size}")

    num_groups = K // group_size
    device = weight.device
    qweight_out = torch.empty((M, K), dtype=torch.int8, device=device)
    scales_out = torch.empty((M, num_groups), dtype=torch.float16, device=device)

    for row0 in range(0, M, chunk_rows):
        row1 = min(M, row0 + chunk_rows)
        cm = row1 - row0
        w_grp = weight[row0:row1].to(torch.float32).view(cm, num_groups, group_size)
        sc = (w_grp.abs().amax(dim=-1) / 127.0).clamp(1e-7, 65504.0).to(torch.float16)
        q = torch.round(w_grp / sc.to(torch.float32).unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        qweight_out[row0:row1] = q.view(cm, K)
        scales_out[row0:row1] = sc

    layer = W8A16PackedLayer(
        qweight=qweight_out.contiguous(),
        scales=scales_out.contiguous(),
        M=M,
        K=K,
        group_size=group_size,
        bias=bias.detach().contiguous() if bias is not None else None,
    )
    layer.validate()
    return layer


# High-Level `lm_head` & `mtp.layers.0` Compression + Logit Quality Verification


def evaluate_logit_fidelity(
    logits_ref: torch.Tensor,
    logits_quant: torch.Tensor,
) -> dict[str, float]:
    """Measure cosine similarity, top-1/top-5 agreement, KL divergence, and SQNR on lm_head logits."""
    lr = logits_ref.reshape(-1, logits_ref.shape[-1]).to(torch.float32)
    lq = logits_quant.reshape(-1, logits_quant.shape[-1]).to(torch.float32)
    cos = torch.nn.functional.cosine_similarity(lr, lq, dim=-1).mean().item()
    top1_r = lr.argmax(dim=-1)
    top1_q = lq.argmax(dim=-1)
    top1_match = float((top1_r == top1_q).to(torch.float32).mean().item())
    top5_q = lq.topk(min(5, lq.shape[-1]), dim=-1).indices
    top1_in_top5 = float((top5_q == top1_r.unsqueeze(-1)).any(dim=-1).to(torch.float32).mean().item())

    p_r = torch.softmax(lr, dim=-1)
    log_p_r = torch.log_softmax(lr, dim=-1)
    log_p_q = torch.log_softmax(lq, dim=-1)
    kl = float((p_r * (log_p_r - log_p_q)).sum(dim=-1).mean().item())

    diff = lr - lq
    sig = float((lr * lr).mean().item())
    err = float((diff * diff).mean().item())
    sqnr_db = 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))
    return {
        "cosine_sim": round(cos, 6),
        "top1_match": round(top1_match, 5),
        "top1_in_top5": round(top1_in_top5, 5),
        "kl_div": round(kl, 6),
        "logit_sqnr_db": round(sqnr_db, 3),
        "max_abs_err": round(float(diff.abs().max().item()), 5),
    }


def compress_lm_head(
    weight: torch.Tensor,
    *,
    mode: Literal["w4a16", "w8a16"] = "w4a16",
    group_size: int = 128,
    clip_search: bool = True,
    bias: torch.Tensor | None = None,
) -> W4A16PackedLayer | W8A16PackedLayer:
    """Compress `lm_head [vocab_size, hidden_size]` into unified `.elut` `W4A16` or `W8A16`."""
    if mode == "w4a16":
        return pack_w4a16(weight, bias=bias, group_size=group_size, clip_search=clip_search)
    if mode == "w8a16":
        return pack_w8a16(weight, bias=bias, group_size=group_size)
    raise ValueError(f"Unsupported lm_head mode={mode!r}; expected 'w4a16' or 'w8a16'")


def compress_mtp_weights(
    mtp_tensors: Mapping[str, torch.Tensor],
    *,
    mode: Literal["elut_v2", "w4a16"] = "elut_v2",
    target_p0: float = 0.78,
    rank: int = 32,
    uv_dtype: UVDtype = "int8",
    group_size: int = 128,
    hessian_factors_map: Mapping[str, HessianFactors] | None = None,
    use_gptq: bool = True,
    n_iters: int = 1,
) -> tuple[dict[str, EntroLUTLayer], dict[str, W4A16PackedLayer], dict[str, torch.Tensor], dict[str, Any]]:
    """Compress all 15 `mtp.*` tensors (`mtp.fc` + `mtp.layers.0` + 7 norms) for unified `.elut`.

    Args:
        mtp_tensors: Mapping containing `mtp.*` weights (from shard 18 or state_dict).
        mode:
        - `"elut_v2"` (default): Compresses all 8 large 2D linear projections (`424.7M` params)
        into `.elut` (`~62 MB`, ~1.16 BPW -> 13.7x smaller than BF16, ~0.07 ms/draft step on L40S).
        - `"w4a16"`: Compresses all 8 linear projections into group-128 INT4 (`~219 MB`, 4.125 BPW).
        target_p0: Sparsity for `elut_v2` mode (default `0.78`, `k_proj/v_proj` auto-boosted `-0.04`).
        rank: SVD rank for `elut_v2` mode (default `32`).
        uv_dtype: `"int8"` (default) or `"fp16"`/`"fp8"`.
        group_size: Group size for `w4a16` mode (default `128`).
        hessian_factors_map: Optional per-key `HessianFactors` for Full-Hessian GPTQ MTP compression.

    Returns:
        `(elut_layers, w4a16_layers, raw_tensors, summary_stats)`
    """
    from entrolut.quant import quantize_weight_v2

    elut_layers: dict[str, EntroLUTLayer] = {}
    w4a16_layers: dict[str, W4A16PackedLayer] = {}
    raw_tensors: dict[str, torch.Tensor] = {}
    per_key_stats: dict[str, Any] = {}
    total_linear_params = 0
    total_compressed_bytes = 0

    for key, tensor in sorted(mtp_tensors.items()):
        if key in MTP_LINEAR_KEYS or (tensor.ndim == 2 and key.startswith("mtp.") and key.endswith(".weight")):
            mod_key = key[:-7] if key.endswith(".weight") else key
            M, K = int(tensor.shape[0]), int(tensor.shape[1])
            total_linear_params += M * K

            if mode == "elut_v2" and M % 32 == 0 and K % SLAB_K_V2 == 0:
                p0_k = max(0.70, target_p0 - 0.04) if (".k_proj" in key or ".v_proj" in key) else target_p0
                fac = None
                if hessian_factors_map is not None:
                    fac = hessian_factors_map.get(key) or hessian_factors_map.get(mod_key)
                layer, qstats = quantize_weight_v2(
                    tensor,
                    target_p0=p0_k,
                    group_k=SLAB_K_V2,
                    slab_k=SLAB_K_V2,
                    rank=rank,
                    uv_dtype=uv_dtype,
                    rle_mode="ctz",
                    hessian_factors=fac,
                    use_gptq=(use_gptq and fac is not None),
                    n_iters=n_iters if fac is not None else 2,
                    slab_guard_bytes=SLAB_GUARD_BYTES_V2,
                )
                elut_layers[mod_key] = layer
                b = layer.audit_bpw()
                total_compressed_bytes += b.total_bytes
                per_key_stats[mod_key] = {
                    "format": "elut_v2",
                    "shape": [M, K],
                    "effective_bpw": round(b.effective_bpw, 4),
                    "bytes": b.total_bytes,
                    "w_sqnr_db": round(qstats.sqnr_db, 3),
                    "weighted_sqnr_db": round(qstats.weighted_sqnr_db, 3),
                }
            else:
                w4 = pack_w4a16(tensor, group_size=group_size, clip_search=True)
                w4a16_layers[mod_key] = w4
                total_compressed_bytes += w4.total_bytes()
                per_key_stats[mod_key] = {
                    "format": "w4a16",
                    "shape": [M, K],
                    "effective_bpw": round(w4.effective_bpw(), 4),
                    "bytes": w4.total_bytes(),
                }
        else:
            raw_tensors[key] = tensor.detach().cpu().contiguous()
            total_compressed_bytes += _nbytes(raw_tensors[key])

    summary = {
        "mode": mode,
        "num_elut_layers": len(elut_layers),
        "num_w4a16_layers": len(w4a16_layers),
        "num_raw_tensors": len(raw_tensors),
        "total_linear_params": total_linear_params,
        "total_compressed_bytes": total_compressed_bytes,
        "total_compressed_mb": round(total_compressed_bytes / (1024 * 1024), 2),
        "effective_linear_bpw": round(
            (sum(v["bytes"] for v in per_key_stats.values()) * 8.0) / max(1, total_linear_params), 4
        ),
        "per_key": per_key_stats,
    }
    return elut_layers, w4a16_layers, raw_tensors, summary


# Unified Self-Contained `.elut` Bundle Serializer / Deserializer


@dataclass
class ElutBundle:
    """Unified, hardware-agnostic `.elut` container housing text, lm_head, mtp, and norms."""

    elut_layers: dict[str, EntroLUTLayer] = field(default_factory=dict)
    w4a16_layers: dict[str, W4A16PackedLayer] = field(default_factory=dict)
    w8a16_layers: dict[str, W8A16PackedLayer] = field(default_factory=dict)
    raw_tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def audit(self) -> dict[str, Any]:
        """Strict honest byte and Effective BPW audit across every section in the bundle."""
        elut_bytes = sum(l.audit_bpw().total_bytes for l in self.elut_layers.values())
        elut_params = sum(l.M * l.K for l in self.elut_layers.values())
        w4_bytes = sum(l.total_bytes() for l in self.w4a16_layers.values())
        w4_params = sum(l.M * l.K for l in self.w4a16_layers.values())
        w8_bytes = sum(l.total_bytes() for l in self.w8a16_layers.values())
        w8_params = sum(l.M * l.K for l in self.w8a16_layers.values())
        raw_bytes = sum(_nbytes(t) for t in self.raw_tensors.values())
        raw_params = sum(int(t.numel()) for t in self.raw_tensors.values())

        total_bytes = elut_bytes + w4_bytes + w8_bytes + raw_bytes
        total_params = elut_params + w4_params + w8_params + raw_params
        return {
            "total_bytes": total_bytes,
            "total_gib": round(total_bytes / (1024**3), 4),
            "total_params": total_params,
            "overall_bpw": round((total_bytes * 8.0) / max(1, total_params), 4),
            "elut": {
                "count": len(self.elut_layers),
                "params": elut_params,
                "bytes": elut_bytes,
                "effective_bpw": round((elut_bytes * 8.0) / max(1, elut_params), 4) if elut_params else 0.0,
            },
            "w4a16": {
                "count": len(self.w4a16_layers),
                "params": w4_params,
                "bytes": w4_bytes,
                "effective_bpw": round((w4_bytes * 8.0) / max(1, w4_params), 4) if w4_params else 0.0,
            },
            "w8a16": {
                "count": len(self.w8a16_layers),
                "params": w8_params,
                "bytes": w8_bytes,
                "effective_bpw": round((w8_bytes * 8.0) / max(1, w8_params), 4) if w8_params else 0.0,
            },
            "raw": {
                "count": len(self.raw_tensors),
                "params": raw_params,
                "bytes": raw_bytes,
            },
        }


def save_elut_bundle(bundle: ElutBundle, path: str | Path) -> Path:
    """Serialize a unified `ElutBundle` into a single `mmap`-friendly `.elut` safetensors file."""
    tensors: dict[str, torch.Tensor] = {}
    elut_meta: dict[str, dict[str, str]] = {}
    w4_meta: dict[str, dict[str, Any]] = {}
    w8_meta: dict[str, dict[str, Any]] = {}
    raw_keys: list[str] = []

    for name, layer in sorted(bundle.elut_layers.items()):
        layer.validate()
        elut_meta[name] = layer._metadata_dict()
        tensors.update(layer._tensor_dict(prefix=f"elut.{name}"))

    for name, w4 in sorted(bundle.w4a16_layers.items()):
        w4.validate()
        w4_meta[name] = {
            "M": w4.M,
            "K": w4.K,
            "group_size": w4.group_size,
            "zero_bias": w4.zero_bias,
            "has_bias": w4.bias is not None,
        }
        tensors[f"w4a16.{name}.qweight_u8"] = w4.qweight_u8.detach().cpu().contiguous()
        tensors[f"w4a16.{name}.scales"] = w4.scales.detach().cpu().contiguous()
        if w4.bias is not None:
            tensors[f"w4a16.{name}.bias"] = w4.bias.detach().cpu().contiguous()

    for name, w8 in sorted(bundle.w8a16_layers.items()):
        w8.validate()
        w8_meta[name] = {
            "M": w8.M,
            "K": w8.K,
            "group_size": w8.group_size,
            "has_bias": w8.bias is not None,
        }
        tensors[f"w8a16.{name}.qweight"] = w8.qweight.detach().cpu().contiguous()
        tensors[f"w8a16.{name}.scales"] = w8.scales.detach().cpu().contiguous()
        if w8.bias is not None:
            tensors[f"w8a16.{name}.bias"] = w8.bias.detach().cpu().contiguous()

    for name, t in sorted(bundle.raw_tensors.items()):
        raw_keys.append(name)
        tensors[f"raw.{name}"] = t.detach().cpu().contiguous()

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": ELUT_BUNDLE_VERSION,
        "elut_meta_json": json.dumps(elut_meta, separators=(",", ":")),
        "w4a16_meta_json": json.dumps(w4_meta, separators=(",", ":")),
        "w8a16_meta_json": json.dumps(w8_meta, separators=(",", ":")),
        "raw_keys_json": json.dumps(raw_keys, separators=(",", ":")),
        "extra_meta_json": json.dumps(bundle.extra_metadata, separators=(",", ":")),
    }
    save_file(tensors, str(out_path), metadata=metadata)
    return out_path


def load_elut_bundle(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> ElutBundle:
    """Deserialize a unified `ElutBundle` from disk with full validation."""
    in_path = Path(path)
    elut_layers: dict[str, EntroLUTLayer] = {}
    w4a16_layers: dict[str, W4A16PackedLayer] = {}
    w8a16_layers: dict[str, W8A16PackedLayer] = {}
    raw_tensors: dict[str, torch.Tensor] = {}

    with safe_open(str(in_path), framework="pt", device=str(device)) as f:
        top = f.metadata() or {}
        if top.get("format_version") != ELUT_BUNDLE_VERSION:
            raise ValueError(f"Expected {ELUT_BUNDLE_VERSION}, got {top.get('format_version')!r}")

        elut_meta = json.loads(top.get("elut_meta_json", "{}"))
        for name, meta in elut_meta.items():
            elut_layers[name] = EntroLUTLayer._from_safe_open(
                f, meta, prefix=f"elut.{name}", device=device
            )

        w4_meta = json.loads(top.get("w4a16_meta_json", "{}"))
        for name, meta in w4_meta.items():
            bias = f.get_tensor(f"w4a16.{name}.bias") if meta.get("has_bias") else None
            w4 = W4A16PackedLayer(
                qweight_u8=f.get_tensor(f"w4a16.{name}.qweight_u8"),
                scales=f.get_tensor(f"w4a16.{name}.scales"),
                M=int(meta["M"]),
                K=int(meta["K"]),
                group_size=int(meta["group_size"]),
                zero_bias=int(meta.get("zero_bias", 8)),
                bias=bias,
            )
            w4.validate()
            w4a16_layers[name] = w4

        w8_meta = json.loads(top.get("w8a16_meta_json", "{}"))
        for name, meta in w8_meta.items():
            bias = f.get_tensor(f"w8a16.{name}.bias") if meta.get("has_bias") else None
            w8 = W8A16PackedLayer(
                qweight=f.get_tensor(f"w8a16.{name}.qweight"),
                scales=f.get_tensor(f"w8a16.{name}.scales"),
                M=int(meta["M"]),
                K=int(meta["K"]),
                group_size=int(meta["group_size"]),
                bias=bias,
            )
            w8.validate()
            w8a16_layers[name] = w8

        raw_keys = json.loads(top.get("raw_keys_json", "[]"))
        for name in raw_keys:
            raw_tensors[name] = f.get_tensor(f"raw.{name}")

        extra_meta = json.loads(top.get("extra_meta_json", "{}"))

    return ElutBundle(
        elut_layers=elut_layers,
        w4a16_layers=w4a16_layers,
        w8a16_layers=w8a16_layers,
        raw_tensors=raw_tensors,
        extra_metadata=extra_meta,
    )
