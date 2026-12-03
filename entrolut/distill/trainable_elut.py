"""Trainable wrapper around frozen .elut layers with fused 2-bit Triton unpack and custom autograd."""

from __future__ import annotations

import collections
import gc
import itertools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from entrolut.quant.format import (
    EntroLUTLayer,
    load_elut_checkpoint,
    save_elut_checkpoint,
)
from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform
from entrolut.quant.reference import decode_trits_from_elut
from entrolut.quant.ternarize import fake_quantize_uv_ste

UVQuantMode = Literal[
    "auto",
    "none",
    "fp16_ste",
    "quant_v2_int8_ste",
    "quant_v2_fp8_ste",
    "int8_per_rank_ste",
    "int8_per_row_ste",
    "fp8_e4m3_per_rank_ste",
    "fp8_e4m3_per_row_ste",
]

TernaryBackend = Literal["auto", "elut_cuda", "packed_2bit"]

_FP8_E4M3_MAX: float = 448.0
_HAS_TORCH_FP8_E4M3: bool = hasattr(torch, "float8_e4m3fn")

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _unpack_2bit_scaled_kernel(
        packed_ptr,
        scales_ptr,
        out_ptr,
        M,
        K,
        K4,
        G,
        group_k,
        APPLY_SCALES: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = offs_k < K
        byte_idx = offs_k >> 2
        bit_shift = (offs_k & 3) << 1
        p = tl.load(packed_ptr + pid_m * K4 + byte_idx, mask=mask, other=1).to(tl.int32)
        val = (((p >> bit_shift) & 3) - 1).to(tl.float32)
        if APPLY_SCALES:
            grp = offs_k // group_k
            sc = tl.load(scales_ptr + pid_m * G + grp, mask=mask, other=0.0).to(tl.float32)
            val = val * sc
        tl.store(out_ptr + pid_m * K + offs_k, val.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_grad_scales_overwrite_wt_kernel(
        gw_ptr,
        packed_ptr,
        scales_ptr,
        grad_scales_ptr,
        K,
        K4,
        G,
        group_k,
        OVERWRITE_WT: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        sc = tl.load(scales_ptr + pid_m * G + pid_g).to(tl.float32)
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        base_k = pid_g * group_k
        for k0 in range(0, group_k, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < group_k
            k_abs = base_k + offs
            p = tl.load(packed_ptr + pid_m * K4 + (k_abs >> 2), mask=mask, other=1).to(tl.int32)
            t = (((p >> ((k_abs & 3) << 1)) & 3) - 1).to(tl.float32)
            gw = tl.load(gw_ptr + pid_m * K + k_abs, mask=mask, other=0.0).to(tl.float32)
            acc += tl.where(mask, gw * t, 0.0)
            if OVERWRITE_WT:
                tl.store(gw_ptr + pid_m * K + k_abs, (t * sc).to(gw_ptr.dtype.element_ty), mask=mask)
        tl.store(grad_scales_ptr + pid_m * G + pid_g, tl.sum(acc, axis=0))

    @triton.jit
    def _decode_elut_to_2bit_kernel(
        bs_i32_ptr,
        slab_offsets_i32_ptr,
        thread_byte_offs_i16_ptr,
        lut_2bit_ptr,
        out_2bit_ptr,
        num_slabs,
        K4,
        SLAB_QUADS: tl.constexpr,
    ):
        """Decode lockstep 81-symbol `.elut` (`ctz`) slab directly to `uint8[M, K//4]` on GPU."""
        tile = tl.program_id(0).to(tl.int64)
        ks = tl.program_id(1).to(tl.int64)
        lane = tl.arange(0, 32).to(tl.int64)

        slab_start = tl.load(slab_offsets_i32_ptr + tile * (num_slabs + 1) + ks).to(tl.int64) & 0xFFFFFFFF
        t_off = tl.load(thread_byte_offs_i16_ptr + (tile * num_slabs + ks) * 32 + lane).to(tl.int64) & 0xFFFF
        start_b = slab_start + t_off

        misalign = (start_b & 3).to(tl.uint64)
        word_pos = start_b >> 2
        w0 = (tl.load(bs_i32_ptr + word_pos).to(tl.int64) & 0xFFFFFFFF).to(tl.uint64)
        w1 = (tl.load(bs_i32_ptr + word_pos + 1).to(tl.int64) & 0xFFFFFFFF).to(tl.uint64)
        bitbuf = ((w1 << 32) | w0) >> (misalign * 8)
        bits_left = (64 - (misalign.to(tl.int32) * 8)).to(tl.int32)
        word_pos = word_pos + 2

        row_base = (tile * 32 + lane) * K4 + ks * SLAB_QUADS
        for q in range(SLAB_QUADS):
            need = bits_left <= 32
            new_w = (tl.load(bs_i32_ptr + word_pos, mask=need, other=0).to(tl.int64) & 0xFFFFFFFF).to(tl.uint64)
            bitbuf = tl.where(need, bitbuf | (new_w << bits_left.to(tl.uint64)), bitbuf)
            bits_left = tl.where(need, bits_left + 32, bits_left)
            word_pos = tl.where(need, word_pos + 1, word_pos)

            peek = (bitbuf & 0x3FF).to(tl.int32)
            entry = tl.load(lut_2bit_ptr + peek).to(tl.int32)
            packed_byte = (entry & 0xFF).to(tl.uint8)
            clen = entry >> 8
            bitbuf = bitbuf >> clen.to(tl.uint64)
            bits_left = bits_left - clen
            tl.store(out_2bit_ptr + row_base + q, packed_byte)


_SYM_TO_PACKED_2BIT_NP: Any = None


def _build_lut_to_2bit_table(dec_lut: torch.Tensor) -> torch.Tensor:
    """Build `[1024]` int32 table mapping 10-bit peek -> `(code_len << 8) | packed_2bit_byte`."""
    global _SYM_TO_PACKED_2BIT_NP
    import numpy as np
    from entrolut.quant.huffman import SYM_TO_TRITS_NP

    if _SYM_TO_PACKED_2BIT_NP is None:
        u = (SYM_TO_TRITS_NP.astype(np.int32) + 1)  # [81, 4] in {0, 1, 2}
        _SYM_TO_PACKED_2BIT_NP = (
            u[:, 0] | (u[:, 1] << 2) | (u[:, 2] << 4) | (u[:, 3] << 6)
        ).astype(np.int32)

    raw = dec_lut.detach().cpu().contiguous().numpy().view(np.uint16).astype(np.int32)
    clen = raw >> 7
    sym = raw & 0x7F
    packed_b = _SYM_TO_PACKED_2BIT_NP[sym]
    lut_i32 = ((clen << 8) | packed_b).astype(np.int32)
    return torch.from_numpy(lut_i32)


def decode_elut_to_2bit_gpu(layer: EntroLUTLayer, device: torch.device) -> torch.Tensor:
    """Decode lockstep `.elut`-`ctz` directly on GPU into `uint8[M, K//4]` (~0.1ms/layer)."""
    bs_u8 = layer.bitstream_data.to(device=device, non_blocking=True).contiguous()
    bs_i32 = bs_u8.view(torch.int32)
    slab_off_i32 = layer.slab_offsets.to(device=device, non_blocking=True).contiguous().view(torch.int32)
    t_off_i16 = layer.thread_byte_offsets.to(device=device, non_blocking=True).contiguous().view(torch.int16)
    lut_2bit = _build_lut_to_2bit_table(layer.dec_lut).to(device=device, non_blocking=True).contiguous()

    num_tiles = layer.M // layer.warp_m
    num_slabs = layer.K // layer.slab_k
    slab_quads = layer.slab_k // 4
    K4 = layer.K // 4

    out_2bit = torch.empty((layer.M, K4), dtype=torch.uint8, device=device)
    _decode_elut_to_2bit_kernel[(num_tiles, num_slabs)](
        bs_i32,
        slab_off_i32,
        t_off_i16,
        lut_2bit,
        out_2bit,
        num_slabs,
        K4,
        SLAB_QUADS=slab_quads,
        num_warps=1,
    )
    return out_2bit


# 1. Compact 2-bit Ternary Packing (Universal CPU/CUDA/+ Fused Triton)


def pack_ternary_2bit(T: torch.Tensor, *, validate: bool = False) -> torch.Tensor:
    """Pack dense ternary matrix `T in {-1, 0, +1}^{M x K}` into `uint8[M, K // 4]`.

    Encoding per trit: `u = t + 1 in {0, 1, 2}` (0 -> -1, 1 -> 0, 2 -> +1),
    packed LSB-first across 4 consecutive columns into 1 byte.
    """
    if T.ndim != 2:
        raise ValueError(f"Expected 2D ternary matrix [M, K], got shape {tuple(T.shape)}")
    M, K = int(T.shape[0]), int(T.shape[1])
    if K % 4 != 0:
        raise ValueError(f"K={K} must be divisible by 4 for 2-bit ternary packing")

    if validate:
        if bool(((T != -1) & (T != 0) & (T != 1)).any().item()):
            raise ValueError("Ternary matrix T contains values outside {-1, 0, +1}")

    u = (T.to(torch.int16) + 1).to(torch.uint8).reshape(M, K // 4, 4)
    packed = (
        u[:, :, 0]
        | (u[:, :, 1] << 2)
        | (u[:, :, 2] << 4)
        | (u[:, :, 3] << 6)
    )
    return packed.contiguous()


def unpack_ternary_2bit(
    packed: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpack `uint8[M, K // 4]` back to dense ternary matrix `T in {-1, 0, +1}^{M x K}`."""
    if packed.ndim != 2 or packed.dtype != torch.uint8:
        raise ValueError(
            f"Expected 2D uint8 tensor [M, K//4], got {packed.dtype}{tuple(packed.shape)}"
        )
    M, K4 = int(packed.shape[0]), int(packed.shape[1])
    K = K4 * 4
    if _HAS_TRITON and packed.is_cuda and dtype in (torch.bfloat16, torch.float16, torch.float32):
        out = torch.empty((M, K), dtype=dtype, device=packed.device)
        block_k = 1024
        grid = (M, triton.cdiv(K, block_k))
        _unpack_2bit_scaled_kernel[grid](
            packed,
            out,  # unused when APPLY_SCALES=False
            out,
            M,
            K,
            K4,
            1,
            K,
            APPLY_SCALES=False,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return out

    out_u8 = torch.empty((M, K4, 4), dtype=torch.uint8, device=packed.device)
    out_u8[:, :, 0] = packed & 0x03
    out_u8[:, :, 1] = (packed >> 2) & 0x03
    out_u8[:, :, 2] = (packed >> 4) & 0x03
    out_u8[:, :, 3] = (packed >> 6) & 0x03
    t = out_u8.reshape(M, K).to(dtype)
    t.sub_(1)
    return t


def unpack_ternary_2bit_scaled(
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_k: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fused 1-pass unpack + group scaling `W_T = diag_group(scales) * T_packed`."""
    M, K4 = int(packed.shape[0]), int(packed.shape[1])
    K = K4 * 4
    G = int(scales.shape[1])
    if _HAS_TRITON and packed.is_cuda and dtype in (torch.bfloat16, torch.float16, torch.float32):
        out = torch.empty((M, K), dtype=dtype, device=packed.device)
        block_k = 1024
        grid = (M, triton.cdiv(K, block_k))
        _unpack_2bit_scaled_kernel[grid](
            packed,
            scales.contiguous(),
            out,
            M,
            K,
            K4,
            G,
            int(group_k),
            APPLY_SCALES=True,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return out

    W_T = unpack_ternary_2bit(packed, dtype=dtype)
    W_T.view(M, G, group_k).mul_(scales.to(dtype).unsqueeze(-1))
    return W_T


def fused_grad_scales_and_overwrite_wt_2bit(
    G_w: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_k: int,
    overwrite_wt: bool,
) -> torch.Tensor:
    """Fused 1-pass Triton backward: compute exact FP32 `grad_scales` & overwrite `G_w` with `W_T`."""
    M, K = int(G_w.shape[0]), int(G_w.shape[1])
    K4 = int(packed.shape[1])
    G = int(scales.shape[1])
    grad_scales = torch.empty((M, G), dtype=torch.float32, device=G_w.device)
    block_k = 512 if group_k <= 512 else 1024
    _fused_grad_scales_overwrite_wt_kernel[(M, G)](
        G_w,
        packed,
        scales.contiguous(),
        grad_scales,
        K,
        K4,
        G,
        int(group_k),
        OVERWRITE_WT=overwrite_wt,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return grad_scales.to(scales.dtype)


def verify_triton_2bit_kernels_cuda(device: str | torch.device = "cuda:0") -> dict[str, float]:
    """Fast (<0.1s) GPU self-test verifying fused Triton 2-bit unpack & backward exactness."""
    if not _HAS_TRITON or not torch.cuda.is_available():
        return {"skipped": 1.0}
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(123)
    M, K, group_k = 128, 2048, 1024
    G = K // group_k
    T_i8 = torch.randint(-1, 2, (M, K), dtype=torch.int8, generator=g)
    packed = pack_ternary_2bit(T_i8).to(dev)
    T_f = T_i8.to(device=dev, dtype=torch.bfloat16)
    scales = (torch.randn((M, G), dtype=torch.float32, generator=g) * 0.05).to(dev)

    u_tri = unpack_ternary_2bit(packed, dtype=torch.bfloat16)
    err_unit = float((u_tri - T_f).abs().max().item())

    w_tri = unpack_ternary_2bit_scaled(packed, scales, group_k=group_k, dtype=torch.bfloat16)
    w_ref = (T_f.view(M, G, group_k) * scales.to(torch.bfloat16).unsqueeze(-1)).reshape(M, K)
    err_scaled = float((w_tri - w_ref).abs().max().item())

    gw = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
    gs_ref = (gw.float() * T_f.float()).view(M, G, group_k).sum(dim=-1)
    gw_copy = gw.clone()
    gs_tri = fused_grad_scales_and_overwrite_wt_2bit(
        gw_copy, packed, scales, group_k=group_k, overwrite_wt=True
    )
    err_gs = float((gs_tri - gs_ref).abs().max().item())
    err_wt = float((gw_copy - w_ref).abs().max().item())

    if err_unit > 0.0 or err_scaled > 1e-3 or err_gs > 2e-2 or err_wt > 1e-3:
        raise AssertionError(
            f"Triton 2-bit GPU self-test FAILED: unit={err_unit}, scaled={err_scaled}, "
            f"gs={err_gs}, wt={err_wt}"
        )
    from entrolut.quant import quantize_weight

    w_small = torch.randn((64, 1024), dtype=torch.float32, generator=g) * 0.05
    v2_l, _ = quantize_weight(
        w_small, target_p0=0.86, group_k=1024, slab_k=1024, rank=8, uv_dtype="int8", rle_mode="ctz", n_iters=1
    )
    p2_cpu = pack_ternary_2bit(decode_trits_from_elut(v2_l))
    p2_gpu = decode_elut_to_2bit_gpu(v2_l, dev).cpu()
    if not torch.equal(p2_cpu, p2_gpu):
        raise AssertionError("Triton GPU `.elut` v2-ctz -> 2-bit decoder mismatch vs CPU oracle!")

    return {
        "err_unit": err_unit,
        "err_scaled": err_scaled,
        "err_grad_scales": err_gs,
        "err_wt_overwrite": err_wt,
        "elut_v2_decode_exact": 1.0,
    }


# 2. QAT Straight-Through Estimators (`scales` FP16, `U/V` FP16 / INT8 / FP8)


@dataclass(frozen=True)
class UVQuantConfig:
    """Configuration for Straight-Through Estimator (STE) QAT on `U`, `V`, and `scales`.

    `mode="auto"` automatically matches the source `.elut` layer's `uv_dtype`:
    - `elut_v1` (`uv_dtype="fp16"`) -> `"fp16_ste"`
    - `elut_v2` (`uv_dtype="int8"`) -> `"quant_v2_int8_ste"` (exact `entrolut.quant.fake_quantize_uv_ste`)
    - `elut_v2` (`uv_dtype="fp8"`) -> `"quant_v2_fp8_ste"` (exact `entrolut.quant.fake_quantize_uv_ste`)
    """

    mode: UVQuantMode = "auto"
    scales_fp16_ste: bool = True
    eps: float = 1e-8

    def resolve_for_layer(self, uv_dtype: str = "fp16") -> "UVQuantConfig":
        if self.mode != "auto":
            return self
        if uv_dtype == "int8":
            return UVQuantConfig(mode="quant_v2_int8_ste", scales_fp16_ste=self.scales_fp16_ste, eps=self.eps)
        if uv_dtype == "fp8":
            return UVQuantConfig(mode="quant_v2_fp8_ste", scales_fp16_ste=self.scales_fp16_ste, eps=self.eps)
        return UVQuantConfig(mode="fp16_ste", scales_fp16_ste=self.scales_fp16_ste, eps=self.eps)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ste_fp16(x: torch.Tensor) -> torch.Tensor:
    """Straight-through FP16 rounding: exact FP16 value in forward, identity gradient in backward."""
    if x.dtype == torch.float16:
        return x
    x_q = x.to(torch.float16).to(x.dtype)
    return x + (x_q - x).detach()


def quantize_int8_symmetric(
    x: torch.Tensor,
    *,
    dim: int,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-channel INT8 quantization along reduction `dim`.

    Returns `(q_int8, scale_fp16)` where `dequant = q_int8.float() * scale_fp16.float()`.
    """
    x_f = x.detach().float()
    amax = x_f.abs().amax(dim=dim, keepdim=True)
    scale = (amax / 127.0).clamp_min(eps).to(torch.float16)
    q = torch.round(x_f / scale.float()).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def _roundtrip_fp8_e4m3(x_scaled: torch.Tensor) -> torch.Tensor:
    """Round-trip tensor values clamped to [-448, 448] through IEEE FP8 E4M3FN precision."""
    x_clamped = x_scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    if _HAS_TORCH_FP8_E4M3:
        try:
            return x_clamped.to(torch.float8_e4m3fn).to(x_scaled.dtype)
        except (RuntimeError, NotImplementedError):
            pass

    # Pure-PyTorch E4M3FN software emulation fallback (3 mantissa bits, bias=7, min_exp=-6)
    sign = torch.sign(x_clamped)
    ax = x_clamped.abs()
    is_zero = ax < 2.0**-10
    exp = torch.floor(torch.log2(ax.clamp_min(2.0**-9)))
    # Normal range: exp >= -6 (3 mantissa bits); subnormal: step = 2^-9
    step = torch.where(exp >= -6.0, torch.pow(2.0, exp - 3.0), torch.full_like(exp, 2.0**-9))
    q_abs = torch.round(ax / step) * step
    q_abs = torch.where(is_zero, torch.zeros_like(q_abs), q_abs.clamp_max(_FP8_E4M3_MAX))
    return (sign * q_abs).to(x_scaled.dtype)


def quantize_fp8_e4m3_per_channel(
    x: torch.Tensor,
    *,
    dim: int,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel FP8 E4M3FN quantization along reduction `dim`.

    Returns `(q_fp8_or_fp16, scale_fp16)` where `dequant = q.float() * scale_fp16.float()`.
    """
    x_f = x.detach().float()
    amax = x_f.abs().amax(dim=dim, keepdim=True)
    scale = (amax / _FP8_E4M3_MAX).clamp_min(eps).to(torch.float16)
    x_scaled = (x_f / scale.float()).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    if _HAS_TORCH_FP8_E4M3:
        try:
            q = x_scaled.to(torch.float8_e4m3fn)
            return q, scale
        except (RuntimeError, NotImplementedError):
            pass
    q = _roundtrip_fp8_e4m3(x_scaled).to(torch.float16)
    return q, scale


def _uv_reduce_dim(mode: UVQuantMode, *, is_u: bool) -> int:
    """Return reduction dimension for per-channel U [M, R] / V [R, K] quantization.

    - `per_rank`: reduce over M for U (scale `[1, R]`), over K for V (scale `[R, 1]`).
    - `per_row`: reduce over R for U (scale `[M, 1]`), over K for V (scale `[R, 1]`).
    """
    if "per_rank" in mode:
        return 0 if is_u else 1
    return 1


def apply_uv_qat(
    w: torch.Tensor,
    cfg: UVQuantConfig,
    *,
    is_u: bool,
) -> torch.Tensor:
    """Apply Straight-Through Estimator (STE) fake-quantization to `U [M, R]` or `V [R, K]`."""
    mode = cfg.mode
    if mode in ("none", "auto") or w.numel() == 0:
        return w
    if mode == "fp16_ste":
        return ste_fp16(w)
    if mode == "quant_v2_int8_ste":
        # Exact match to `entrolut.quant.ternarize.quantize_uv(..., uv_dtype="int8")`:
        # per-row on U [M, R] (dim=1), per-rank on V [R, K] (dim=1)
        q, scale = quantize_int8_symmetric(w, dim=1, eps=max(cfg.eps, 1e-7))
        w_dq = (q.to(torch.float32) * scale.to(torch.float32)).to(w.dtype)
        return w + (w_dq - w).detach()
    if mode == "quant_v2_fp8_ste":
        w_f = w.detach().float()
        amax = w_f.abs().amax(dim=1, keepdim=True)
        scale = (amax / _FP8_E4M3_MAX).clamp(1e-7, 65504.0).to(torch.float16)
        w_q_scaled = _roundtrip_fp8_e4m3(w_f / scale.float())
        w_dq = (w_q_scaled * scale.float()).to(w.dtype)
        return w + (w_dq - w).detach()

    dim = _uv_reduce_dim(mode, is_u=is_u)
    if mode in ("int8_per_rank_ste", "int8_per_row_ste"):
        q, scale = quantize_int8_symmetric(w, dim=dim, eps=cfg.eps)
        w_dq = (q.to(torch.float32) * scale.to(torch.float32)).to(w.dtype)
        return w + (w_dq - w).detach()

    if mode in ("fp8_e4m3_per_rank_ste", "fp8_e4m3_per_row_ste"):
        w_f = w.detach().float()
        amax = w_f.abs().amax(dim=dim, keepdim=True)
        scale = (amax / _FP8_E4M3_MAX).clamp_min(cfg.eps).to(torch.float16)
        w_q_scaled = _roundtrip_fp8_e4m3(w_f / scale.float())
        w_dq = (w_q_scaled * scale.float()).to(w.dtype)
        return w + (w_dq - w).detach()

    raise ValueError(f"Unsupported UVQuantConfig.mode={mode!r}")


def apply_uv_pair_qat(
    U: torch.Tensor,
    V: torch.Tensor,
    cfg: UVQuantConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply paired STE fake-quantization to `(U, V)` delegating INT8/FP8 modes directly to `entrolut.quant`."""
    if cfg.mode == "quant_v2_int8_ste":
        return fake_quantize_uv_ste(U, V, uv_dtype="int8")
    if cfg.mode == "quant_v2_fp8_ste":
        return fake_quantize_uv_ste(U, V, uv_dtype="fp8")
    return apply_uv_qat(U, cfg, is_u=True), apply_uv_qat(V, cfg, is_u=False)


def export_quantized_uv(
    U: torch.Tensor,
    V: torch.Tensor,
    cfg: UVQuantConfig,
) -> dict[str, torch.Tensor]:
    """Export trained `U, V` master weights to exact quantized tensors + scales (for slab_k=1024 `.elut`).

    Always includes `U_fp16` and `V_fp16` (exact dequantized FP16 representation compatible with
    `.elut`) plus native quantized tensors (`U_q, U_scale, V_q, V_scale`) for INT8/FP8 modes.
    """
    mode = cfg.mode
    if mode in ("none", "fp16_ste"):
        u_fp16 = U.detach().cpu().to(torch.float16).contiguous()
        v_fp16 = V.detach().cpu().to(torch.float16).contiguous()
        return {"U_fp16": u_fp16, "V_fp16": v_fp16}

    dim_u = _uv_reduce_dim(mode, is_u=True)
    dim_v = _uv_reduce_dim(mode, is_u=False)

    if mode in ("int8_per_rank_ste", "int8_per_row_ste"):
        u_q, u_s = quantize_int8_symmetric(U.detach().cpu(), dim=dim_u, eps=cfg.eps)
        v_q, v_s = quantize_int8_symmetric(V.detach().cpu(), dim=dim_v, eps=cfg.eps)
        u_fp16 = (u_q.float() * u_s.float()).to(torch.float16).contiguous()
        v_fp16 = (v_q.float() * v_s.float()).to(torch.float16).contiguous()
        return {
            "U_q": u_q.contiguous(),
            "U_scale": u_s.contiguous(),
            "V_q": v_q.contiguous(),
            "V_scale": v_s.contiguous(),
            "U_fp16": u_fp16,
            "V_fp16": v_fp16,
        }

    if mode in ("fp8_e4m3_per_rank_ste", "fp8_e4m3_per_row_ste"):
        u_q, u_s = quantize_fp8_e4m3_per_channel(U.detach().cpu(), dim=dim_u, eps=cfg.eps)
        v_q, v_s = quantize_fp8_e4m3_per_channel(V.detach().cpu(), dim=dim_v, eps=cfg.eps)
        u_fp16 = (u_q.float() * u_s.float()).to(torch.float16).contiguous()
        v_fp16 = (v_q.float() * v_s.float()).to(torch.float16).contiguous()
        return {
            "U_q": u_q.contiguous(),
            "U_scale": u_s.contiguous(),
            "V_q": v_q.contiguous(),
            "V_scale": v_s.contiguous(),
            "U_fp16": u_fp16,
            "V_fp16": v_fp16,
        }

    raise ValueError(f"Unsupported UVQuantConfig.mode={mode!r}")


# 3. Custom Autograd Functions (Exact FWHT & Memory-Efficient Ternary Branch)


def _fast_fwht(x: torch.Tensor, block_size: int = H_BLOCK) -> torch.Tensor:
    """Fast block Walsh-Hadamard transform via cuBLAS GEMM (zero nvcc JIT overhead)."""
    return block_hadamard_transform(x, block_size=block_size)


class FWHT256Function(torch.autograd.Function):
    """Differentiable block Walsh-Hadamard transform (self-adjoint orthogonal involution).

    Because `H_block == H_block.T` and `H_block @ H_block == I`, the backward pass is
    identically `FWHT(grad_output)` with ZERO saved activation tensors.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, block_size: int = H_BLOCK) -> torch.Tensor:
        ctx.block_size = int(block_size)
        return _fast_fwht(x, block_size=ctx.block_size)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return _fast_fwht(grad_output, block_size=ctx.block_size), None


class TernaryScaledLinearFunction(torch.autograd.Function):
    """Memory-efficient custom autograd for `y = x_rot @ (diag_group(scales) * T_frozen)^T`.

    Decompresses frozen ternary `T_frozen` transiently on-the-fly inside forward & backward
    and immediately frees the `[M, K]` buffer so 400 layers across 64 blocks never hold
    dense weights simultaneously.

    Backward computes exact analytical gradients with ONE transient decompression:
    1. `G_w = grad_y.T @ x_rot` (1 GEMM `[M, N] @ [N, K] -> [M, K]`)
    2. `grad_scales = sum_{group_k}(G_w * T_unit)` (accumulated in FP32/FP64)
    3. `W_T = scales * T_unit` (in-place)
    4. `grad_x_rot = grad_y @ W_T` (1 GEMM `[N, M] @ [M, K] -> [N, K]`)
    """

    @staticmethod
    def forward(
        ctx: Any,
        x_rot: torch.Tensor,
        scales: torch.Tensor,
        decompress_unit_fn: Callable[[torch.dtype], torch.Tensor],
        decompress_scaled_fn: Callable[[torch.Tensor, torch.dtype], torch.Tensor] | None,
        fused_bwd_fn: Callable[[torch.Tensor, torch.Tensor, bool], torch.Tensor] | None,
        group_k: int,
        work_dtype: torch.dtype,
    ) -> torch.Tensor:
        M, G = int(scales.shape[0]), int(scales.shape[1])
        x_w = x_rot if x_rot.dtype == work_dtype else x_rot.to(work_dtype)

        if decompress_scaled_fn is not None:
            W_T = decompress_scaled_fn(scales, work_dtype)
        else:
            W_T = decompress_unit_fn(work_dtype)
            W_T.view(M, G, group_k).mul_(scales.to(work_dtype).unsqueeze(-1))

        y = F.linear(x_w, W_T)
        del W_T

        ctx.save_for_backward(x_rot, scales)
        ctx.decompress_unit_fn = decompress_unit_fn
        ctx.decompress_scaled_fn = decompress_scaled_fn
        ctx.fused_bwd_fn = fused_bwd_fn
        ctx.group_k = int(group_k)
        ctx.work_dtype = work_dtype
        return y if y.dtype == x_rot.dtype else y.to(x_rot.dtype)

    @staticmethod
    def backward(
        ctx: Any,
        grad_y: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None, None]:
        x_rot, scales = ctx.saved_tensors
        need_x = bool(ctx.needs_input_grad[0])
        need_s = bool(ctx.needs_input_grad[1])
        if not need_x and not need_s:
            return None, None, None, None, None, None, None

        work_dtype: torch.dtype = ctx.work_dtype
        group_k: int = ctx.group_k
        M, G = int(scales.shape[0]), int(scales.shape[1])

        grad_y_w = grad_y if grad_y.dtype == work_dtype else grad_y.to(work_dtype)
        grad_x_rot: torch.Tensor | None = None
        grad_scales: torch.Tensor | None = None

        if need_s:
            x_rot_w = x_rot if x_rot.dtype == work_dtype else x_rot.to(work_dtype)
            G_w = torch.matmul(grad_y_w.t(), x_rot_w)

            if ctx.fused_bwd_fn is not None and G_w.is_contiguous():
                # Fused 1-pass Triton backward: ZERO T_dense allocation, computes grad_scales
                # and overwrites G_w in-place with W_T = scales * T
                grad_scales = ctx.fused_bwd_fn(G_w, scales, need_x)
                if need_x:
                    grad_x_rot = torch.matmul(grad_y_w, G_w)
                    if grad_x_rot.dtype != x_rot.dtype:
                        grad_x_rot = grad_x_rot.to(x_rot.dtype)
                del G_w
            else:
                # Single transient decompression of unit ternary T in {-1, 0, +1}
                T_dense = ctx.decompress_unit_fn(work_dtype)
                G_w.mul_(T_dense)
                acc_dtype = torch.float64 if work_dtype == torch.float64 else torch.float32
                grad_scales = G_w.view(M, G, group_k).sum(dim=-1, dtype=acc_dtype).to(scales.dtype)
                del G_w

                if need_x:
                    # Reuse T_dense in-place as W_T = scales * T_unit (zero second allocation)
                    T_dense.view(M, G, group_k).mul_(scales.to(work_dtype).unsqueeze(-1))
                    grad_x_rot = torch.matmul(grad_y_w, T_dense)
                    if grad_x_rot.dtype != x_rot.dtype:
                        grad_x_rot = grad_x_rot.to(x_rot.dtype)
                del T_dense
        elif need_x:
            if ctx.decompress_scaled_fn is not None:
                W_T = ctx.decompress_scaled_fn(scales, work_dtype)
            else:
                W_T = ctx.decompress_unit_fn(work_dtype)
                W_T.view(M, G, group_k).mul_(scales.to(work_dtype).unsqueeze(-1))
            grad_x_rot = torch.matmul(grad_y_w, W_T)
            del W_T
            if grad_x_rot.dtype != x_rot.dtype:
                grad_x_rot = grad_x_rot.to(x_rot.dtype)

        return grad_x_rot, grad_scales, None, None, None, None, None


# 4. TrainableEntroLUTLinear Module


def _can_use_elut_cuda_decompress(device: torch.device, format_version: str) -> bool:
    if device.type != "cuda" or format_version != "elut_v1":
        return False
    try:
        from entrolut.kernels.ops import load_entrolut_cuda_ext

        load_entrolut_cuda_ext()
        return True
    except Exception:
        return False


class TrainableEntroLUTLinear(nn.Module):
    """Drop-in trainable wrapper around a frozen `.elut` layer.

    Forward:
    x_rot = FWHT_256(x)
    y = x_rot @ (diag_group(QAT(scales)) * T_frozen)^T
    + (x_rot @ QAT(V)^T) @ QAT(U)^T
    + bias

    Only `U`, `V`, and `scales` are `nn.Parameter`s (in FP32 master weights by default).
    Frozen `T_frozen` is stored either as native `.elut` bitstream (`backend="elut_cuda"`)
    or compact 2-bit packed `uint8[M, K//4]` (`backend="packed_2bit"`).
    """

    def __init__(
        self,
        *,
        M: int,
        K: int,
        group_k: int,
        rank: int,
        scales: torch.Tensor,
        U: torch.Tensor | None = None,
        V: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        h_block: int = H_BLOCK,
        backend: TernaryBackend = "packed_2bit",
        t_packed: torch.Tensor | None = None,
        bitstream_data: torch.Tensor | None = None,
        slab_offsets: torch.Tensor | None = None,
        thread_byte_offsets: torch.Tensor | None = None,
        dec_lut: torch.Tensor | None = None,
        max_slab_bytes: int = 0,
        train_scales: bool = True,
        train_uv: bool = True,
        master_dtype: torch.dtype = torch.float32,
        compute_dtype: torch.dtype | None = None,
        uv_quant_cfg: UVQuantConfig | None = None,
        source_module_name: str = "",
        source_elut_file: str = "",
    ) -> None:
        super().__init__()
        self.in_features = int(K)
        self.out_features = int(M)
        self.M = int(M)
        self.K = int(K)
        self.group_k = int(group_k)
        self.rank = int(rank)
        self.h_block = int(h_block)
        self.max_slab_bytes = int(max_slab_bytes)
        self.compute_dtype = compute_dtype
        self.uv_quant_cfg = uv_quant_cfg if uv_quant_cfg is not None else UVQuantConfig()
        self.source_module_name = source_module_name
        self.source_elut_file = source_elut_file

        if backend not in ("elut_cuda", "packed_2bit"):
            raise ValueError(f"Resolved backend must be 'elut_cuda' or 'packed_2bit', got {backend!r}")
        self.backend: Literal["elut_cuda", "packed_2bit"] = backend

        if self.backend == "elut_cuda":
            if (
                bitstream_data is None
                or slab_offsets is None
                or thread_byte_offsets is None
                or dec_lut is None
            ):
                raise ValueError("elut_cuda backend requires bitstream_data, slab_offsets, thread_byte_offsets, dec_lut")
            self.register_buffer("bitstream_data", bitstream_data.contiguous())
            self.register_buffer("slab_offsets", slab_offsets.contiguous())
            self.register_buffer("thread_byte_offsets", thread_byte_offsets.contiguous())
            self.register_buffer("dec_lut", dec_lut.contiguous())
            self.register_buffer("t_packed", None)
        else:
            if t_packed is None:
                raise ValueError("packed_2bit backend requires t_packed uint8[M, K//4]")
            self.register_buffer("t_packed", t_packed.contiguous())
            self.register_buffer("bitstream_data", None)
            self.register_buffer("slab_offsets", None)
            self.register_buffer("thread_byte_offsets", None)
            self.register_buffer("dec_lut", None)

        # Master trainable parameters (FP32 by default so small AdamW updates don't underflow)
        self.scales = nn.Parameter(
            scales.detach().to(master_dtype).contiguous(),
            requires_grad=bool(train_scales),
        )
        if self.rank > 0:
            if U is None or V is None:
                raise ValueError("rank > 0 requires U and V tensors")
            self.U = nn.Parameter(
                U.detach().to(master_dtype).contiguous(),
                requires_grad=bool(train_uv),
            )
            self.V = nn.Parameter(
                V.detach().to(master_dtype).contiguous(),
                requires_grad=bool(train_uv),
            )
        else:
            self.register_parameter("U", None)
            self.register_parameter("V", None)

        if bias is not None:
            self.register_buffer("bias", bias.detach().contiguous())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_elut_layer(
        cls,
        layer: EntroLUTLayer,
        *,
        device: str | torch.device | None = None,
        backend: TernaryBackend = "auto",
        train_scales: bool = True,
        train_uv: bool = True,
        master_dtype: torch.dtype = torch.float32,
        compute_dtype: torch.dtype | None = None,
        uv_quant_cfg: UVQuantConfig | None = None,
        source_module_name: str = "",
        source_elut_file: str = "",
    ) -> "TrainableEntroLUTLinear":
        """Construct a `TrainableEntroLUTLinear` from a validated `.elut` `EntroLUTLayer`."""
        target_dev = torch.device(device) if device is not None else layer.scales.device
        src_uv_dtype = getattr(layer, "uv_dtype", "fp16")
        resolved_uv_cfg = (uv_quant_cfg if uv_quant_cfg is not None else UVQuantConfig()).resolve_for_layer(
            src_uv_dtype
        )

        # Dequantize U, V to floating-point master weights (handles FP16 AND INT8/FP8)
        if layer.rank > 0:
            if hasattr(layer, "export_uv_fp"):
                u_fp, v_fp = layer.export_uv_fp(dtype=master_dtype)
            else:
                u_fp = layer.U.to(master_dtype)
                v_fp = layer.V.to(master_dtype)
            u_fp = u_fp.to(target_dev)
            v_fp = v_fp.to(target_dev)
        else:
            u_fp = None
            v_fp = None

        resolved_backend: Literal["elut_cuda", "packed_2bit"]
        if backend == "auto":
            if _can_use_elut_cuda_decompress(target_dev, layer.format_version):
                resolved_backend = "elut_cuda"
            else:
                resolved_backend = "packed_2bit"
        else:
            resolved_backend = backend

        if resolved_backend == "elut_cuda":
            return cls(
                M=layer.M,
                K=layer.K,
                group_k=layer.group_k,
                rank=layer.rank,
                scales=layer.scales.to(target_dev),
                U=u_fp,
                V=v_fp,
                bias=layer.bias.to(target_dev) if layer.bias is not None else None,
                h_block=layer.h_block,
                backend="elut_cuda",
                bitstream_data=layer.bitstream_data.to(target_dev),
                slab_offsets=layer.slab_offsets.to(target_dev),
                thread_byte_offsets=layer.thread_byte_offsets.to(target_dev),
                dec_lut=layer.dec_lut.to(target_dev),
                max_slab_bytes=layer.max_slab_bytes,
                train_scales=train_scales,
                train_uv=train_uv,
                master_dtype=master_dtype,
                compute_dtype=compute_dtype,
                uv_quant_cfg=resolved_uv_cfg,
                source_module_name=source_module_name,
                source_elut_file=source_elut_file,
            )

        # Universal 2-bit packed ternary path: uses 0.1ms GPU Triton decoder for ctz on CUDA
        rle_mode = getattr(layer, "rle_mode", "none")
        if _HAS_TRITON and target_dev.type == "cuda" and rle_mode in ("none", "ctz"):
            t_packed = decode_elut_to_2bit_gpu(layer, target_dev)
        else:
            T_int8 = decode_trits_from_elut(layer)  # [M, K] int8 on CPU
            t_packed = pack_ternary_2bit(T_int8, validate=False).to(target_dev)
            del T_int8

        return cls(
            M=layer.M,
            K=layer.K,
            group_k=layer.group_k,
            rank=layer.rank,
            scales=layer.scales.to(target_dev),
            U=u_fp,
            V=v_fp,
            bias=layer.bias.to(target_dev) if layer.bias is not None else None,
            h_block=layer.h_block,
            backend="packed_2bit",
            t_packed=t_packed,
            max_slab_bytes=layer.max_slab_bytes,
            train_scales=train_scales,
            train_uv=train_uv,
            master_dtype=master_dtype,
            compute_dtype=compute_dtype,
            uv_quant_cfg=resolved_uv_cfg,
            source_module_name=source_module_name,
            source_elut_file=source_elut_file,
        )

    def _decompress_unit(self, work_dtype: torch.dtype) -> torch.Tensor:
        """Decompress frozen unit ternary `T in {-1, 0, +1}^{M x K}` transiently."""
        if self.backend == "elut_cuda" and self.bitstream_data is not None and self.bitstream_data.is_cuda:
            if work_dtype in (torch.float16, torch.bfloat16):
                from entrolut.kernels.ops import entrolut_decompress

                dummy_scales = self.scales.detach().to(torch.float16)
                return entrolut_decompress(
                    self.bitstream_data,
                    self.slab_offsets,
                    self.thread_byte_offsets,
                    self.dec_lut,
                    dummy_scales,
                    M=self.M,
                    K=self.K,
                    group_k=self.group_k,
                    max_slab_bytes=self.max_slab_bytes,
                    scales_transposed=False,
                    apply_scales=False,
                    dtype=work_dtype,
                )
            # FP32/FP64 work_dtype fallback on CUDA: decompress BF16 then cast
            from entrolut.kernels.ops import entrolut_decompress

            dummy_scales = self.scales.detach().to(torch.float16)
            return entrolut_decompress(
                self.bitstream_data,
                self.slab_offsets,
                self.thread_byte_offsets,
                self.dec_lut,
                dummy_scales,
                M=self.M,
                K=self.K,
                group_k=self.group_k,
                max_slab_bytes=self.max_slab_bytes,
                scales_transposed=False,
                apply_scales=False,
                dtype=torch.float16,
            ).to(work_dtype)

        assert self.t_packed is not None
        return unpack_ternary_2bit(self.t_packed, dtype=work_dtype)

    def _decompress_scaled(self, scales: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        """Fused CUDA `.elut` or Triton 2-bit decompression + group scaling."""
        if self.backend == "elut_cuda":
            from entrolut.kernels.ops import entrolut_decompress

            return entrolut_decompress(
                self.bitstream_data,
                self.slab_offsets,
                self.thread_byte_offsets,
                self.dec_lut,
                scales.detach().to(torch.float16).contiguous(),
                M=self.M,
                K=self.K,
                group_k=self.group_k,
                max_slab_bytes=self.max_slab_bytes,
                scales_transposed=False,
                apply_scales=True,
                dtype=work_dtype,
            )
        assert self.t_packed is not None
        return unpack_ternary_2bit_scaled(self.t_packed, scales, group_k=self.group_k, dtype=work_dtype)

    def _fused_bwd_2bit(self, G_w: torch.Tensor, scales: torch.Tensor, overwrite_wt: bool) -> torch.Tensor:
        assert self.t_packed is not None
        return fused_grad_scales_and_overwrite_wt_2bit(
            G_w,
            self.t_packed,
            scales,
            group_k=self.group_k,
            overwrite_wt=overwrite_wt,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.K:
            raise ValueError(f"Expected input last dim {self.K}, got {x.shape[-1]}")

        orig_shape = x.shape[:-1]
        orig_dtype = x.dtype
        work_dtype = self.compute_dtype if self.compute_dtype is not None else orig_dtype

        x_2d = x.reshape(-1, self.K)
        x_w = x_2d if x_2d.dtype == work_dtype else x_2d.to(work_dtype)

        # 1. Exact differentiable block-256 FWHT
        x_rot = FWHT256Function.apply(x_w, self.h_block)

        # 2. Frozen ternary branch with trainable group scales
        scales_eff = ste_fp16(self.scales) if self.uv_quant_cfg.scales_fp16_ste else self.scales
        can_fuse_elut_cuda = (
            self.backend == "elut_cuda"
            and self.bitstream_data is not None
            and self.bitstream_data.is_cuda
            and work_dtype in (torch.float16, torch.bfloat16)
            and (self.uv_quant_cfg.scales_fp16_ste or self.scales.dtype == torch.float16)
        )
        can_fuse_triton_2bit = (
            self.backend == "packed_2bit"
            and _HAS_TRITON
            and self.t_packed is not None
            and self.t_packed.is_cuda
            and work_dtype in (torch.float16, torch.bfloat16, torch.float32)
        )
        y_2d = TernaryScaledLinearFunction.apply(
            x_rot,
            scales_eff,
            self._decompress_unit,
            self._decompress_scaled if (can_fuse_elut_cuda or can_fuse_triton_2bit) else None,
            self._fused_bwd_2bit if can_fuse_triton_2bit else None,
            self.group_k,
            work_dtype,
        )

        # 3. Built-in Rank-R SVD branch (differentiable + pluggable QAT STE for slab_k=512 FP16 & INT8/FP8)
        if self.rank > 0 and self.U is not None and self.V is not None:
            U_eff, V_eff = apply_uv_pair_qat(self.U, self.V, self.uv_quant_cfg)
            h = F.linear(x_rot, V_eff.to(work_dtype))
            y_2d = y_2d + F.linear(h, U_eff.to(work_dtype))

        if self.bias is not None:
            y_2d = y_2d + self.bias.to(work_dtype)

        y_out = y_2d.reshape(*orig_shape, self.M)
        return y_out if y_out.dtype == orig_dtype else y_out.to(orig_dtype)

    def to_updated_elut_layer(
        self,
        orig_layer: EntroLUTLayer,
        *,
        uv_quant_cfg: UVQuantConfig | None = None,
    ) -> EntroLUTLayer:
        """Return a new `EntroLUTLayer` with ONLY `scales`, `U`, `V` updated.

        Delegates natively to `orig_layer.with_updated_uv_scales(...)` when available so
        `.elut` layers automatically re-quantize `U, V` to `int8`/`fp8` with `u_scale/v_scale`,
        and strictly verifies byte-for-byte identity of all frozen entropy buffers (+0.000 BPW).
        """
        cfg = (uv_quant_cfg if uv_quant_cfg is not None else self.uv_quant_cfg).resolve_for_layer(
            getattr(orig_layer, "uv_dtype", "fp16")
        )
        scales_fp = self.scales.detach().cpu()
        if not torch.isfinite(scales_fp).all():
            raise ValueError(f"Non-finite scales detected in {self.source_module_name or 'layer'}")

        if self.rank > 0 and self.U is not None and self.V is not None:
            u_fp = self.U.detach().cpu()
            v_fp = self.V.detach().cpu()
            if not torch.isfinite(u_fp).all() or not torch.isfinite(v_fp).all():
                raise ValueError(f"Non-finite U/V detected in {self.source_module_name or 'layer'}")
        else:
            u_fp = torch.empty((self.M, 0), dtype=torch.float32)
            v_fp = torch.empty((0, self.K), dtype=torch.float32)

        if hasattr(orig_layer, "with_updated_uv_scales"):
            # If user forced custom QAT export on slab_k=512 fp16 layer, pre-apply fake quant before fp16 cast
            orig_uv_dt = getattr(orig_layer, "uv_dtype", "fp16")
            if orig_uv_dt == "fp16" and cfg.mode not in ("none", "auto", "fp16_ste", "quant_v2_int8_ste", "quant_v2_fp8_ste"):
                exported = export_quantized_uv(u_fp, v_fp, cfg)
                u_fp = exported["U_fp16"].float()
                v_fp = exported["V_fp16"].float()
            updated = orig_layer.with_updated_uv_scales(u_fp, v_fp, scales_fp, uv_dtype=orig_uv_dt)
        else:
            new_scales = scales_fp.to(torch.float16).contiguous()
            exported = export_quantized_uv(u_fp, v_fp, cfg) if self.rank > 0 else {
                "U_fp16": torch.empty((self.M, 0), dtype=torch.float16),
                "V_fp16": torch.empty((0, self.K), dtype=torch.float16),
            }
            updated = EntroLUTLayer(
                bitstream_data=orig_layer.bitstream_data.detach().cpu().contiguous(),
                slab_offsets=orig_layer.slab_offsets.detach().cpu().contiguous(),
                thread_byte_offsets=orig_layer.thread_byte_offsets.detach().cpu().contiguous(),
                dec_lut=orig_layer.dec_lut.detach().cpu().contiguous(),
                scales=new_scales,
                U=exported["U_fp16"],
                V=exported["V_fp16"],
                M=orig_layer.M,
                K=orig_layer.K,
                group_k=orig_layer.group_k,
                rank=orig_layer.rank,
                h_block=orig_layer.h_block,
                warp_m=orig_layer.warp_m,
                slab_k=orig_layer.slab_k,
                l_max=orig_layer.l_max,
                max_slab_bytes=orig_layer.max_slab_bytes,
                thread_align_bytes=orig_layer.thread_align_bytes,
                slab_guard_bytes=orig_layer.slab_guard_bytes,
                format_version=orig_layer.format_version,
                bias=orig_layer.bias.detach().cpu().contiguous() if orig_layer.bias is not None else None,
            )
            updated.validate()

        verify_zero_bitstream_mutation(orig_layer, updated)
        return updated

    def frozen_storage_bytes(self) -> int:
        """Exact GPU/CPU bytes held by frozen ternary storage in this training module."""
        if self.backend == "elut_cuda":
            return int(
                self.bitstream_data.numel() * self.bitstream_data.element_size()
                + self.slab_offsets.numel() * self.slab_offsets.element_size()
                + self.thread_byte_offsets.numel() * self.thread_byte_offsets.element_size()
                + self.dec_lut.numel() * self.dec_lut.element_size()
            )
        assert self.t_packed is not None
        return int(self.t_packed.numel() * self.t_packed.element_size())

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.K}, out_features={self.M}, group_k={self.group_k}, "
            f"rank={self.rank}, backend={self.backend}, uv_qat={self.uv_quant_cfg.mode}, "
            f"train_scales={self.scales.requires_grad}, "
            f"train_uv={self.U.requires_grad if self.U is not None else False}"
        )


def verify_zero_bitstream_mutation(orig_layer: EntroLUTLayer, new_layer: EntroLUTLayer) -> None:
    """Strictly assert that all frozen entropy buffers and total BPW bytes are unchanged."""
    for field in ("bitstream_data", "slab_offsets", "thread_byte_offsets", "dec_lut"):
        a = getattr(orig_layer, field).detach().cpu()
        b = getattr(new_layer, field).detach().cpu()
        if not torch.equal(a, b):
            raise AssertionError(f"Frozen `.elut` buffer '{field}' was mutated during save-back!")
    orig_bpw = orig_layer.audit_bpw()
    new_bpw = new_layer.audit_bpw()
    if orig_bpw.total_bytes != new_bpw.total_bytes:
        raise AssertionError(
            f"BPW overhead non-zero! orig_bytes={orig_bpw.total_bytes} != new_bytes={new_bpw.total_bytes}"
        )


# 5. Model Patching, Parameter Grouping & In-format `.elut` Save-Back


def _set_nested_module(root: nn.Module, module_name: str, new_module: nn.Module) -> None:
    parts = module_name.split(".")
    parent: Any = root
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    setattr(parent, parts[-1], new_module)


def _get_nested_module(root: nn.Module, module_name: str) -> Any:
    cur: Any = root
    for attr in module_name.split("."):
        cur = getattr(cur, attr)
    return cur


def _map_manifest_module_to_model(mod_name: str, *, is_causal_lm: bool) -> str:
    if is_causal_lm and mod_name.startswith("model.language_model."):
        return "model." + mod_name[len("model.language_model.") :]
    return mod_name


def is_1d_norm_param(param_name: str, param: nn.Parameter) -> bool:
    """Return True for tiny 1D RMSNorm/LayerNorm weights (~0.67M params = 0.0000 extra BPW)."""
    if param.ndim != 1:
        return False
    low = param_name.lower()
    if any(skip in low for skip in ("embed", "lm_head", "conv1d", "a_log", "dt_bias", "bias")):
        return False
    return any(tok in low for tok in ("layernorm", ".norm.", "q_norm", "k_norm", "norm1", "norm2"))


def freeze_non_elut_parameters(
    model: nn.Module,
    *,
    train_norms: bool = False,
    norm_master_dtype: torch.dtype | None = torch.float32,
) -> dict[str, int]:
    """Freeze EVERY parameter in `model` except trainable `TrainableEntroLUTLinear` (+ optional 1D norms)."""
    trainable_ids: set[int] = set()
    uv_params = 0
    scale_params = 0
    norm_params = 0
    norm_modules_count = 0

    for mod in model.modules():
        if isinstance(mod, TrainableEntroLUTLinear):
            if mod.scales.requires_grad:
                trainable_ids.add(id(mod.scales))
                scale_params += mod.scales.numel()
            if mod.U is not None and mod.U.requires_grad:
                trainable_ids.add(id(mod.U))
                uv_params += mod.U.numel()
            if mod.V is not None and mod.V.requires_grad:
                trainable_ids.add(id(mod.V))
                uv_params += mod.V.numel()

    if train_norms:
        for pname, p in model.named_parameters():
            if id(p) in trainable_ids:
                continue
            if is_1d_norm_param(pname, p):
                if norm_master_dtype is not None and p.dtype != norm_master_dtype:
                    p.data = p.data.to(norm_master_dtype)
                p.requires_grad_(True)
                trainable_ids.add(id(p))
                norm_params += p.numel()
                norm_modules_count += 1

    frozen_params = 0
    for p in model.parameters():
        if id(p) not in trainable_ids:
            p.requires_grad_(False)
            frozen_params += p.numel()

    return {
        "trainable_uv_params": uv_params,
        "trainable_scale_params": scale_params,
        "trainable_norm_params": norm_params,
        "trainable_norm_tensors": norm_modules_count,
        "trainable_total_params": uv_params + scale_params + norm_params,
        "frozen_non_elut_params": frozen_params,
    }


def collect_distill_param_groups(
    model: nn.Module,
    *,
    lr_uv: float = 2e-4,
    lr_scales: float = 5e-5,
    lr_norms: float = 1e-4,
    weight_decay_uv: float = 0.01,
    weight_decay_scales: float = 0.0,
    weight_decay_norms: float = 0.0,
) -> list[dict[str, Any]]:
    """Build separate AdamW parameter groups for `(U, V)`, `scales`, and optional 1D `norms`."""
    uv_list: list[nn.Parameter] = []
    scale_list: list[nn.Parameter] = []
    norm_list: list[nn.Parameter] = []
    elut_ids: set[int] = set()

    for mod in model.modules():
        if isinstance(mod, TrainableEntroLUTLinear):
            if mod.U is not None and mod.U.requires_grad:
                uv_list.append(mod.U)
                elut_ids.add(id(mod.U))
            if mod.V is not None and mod.V.requires_grad:
                uv_list.append(mod.V)
                elut_ids.add(id(mod.V))
            if mod.scales.requires_grad:
                scale_list.append(mod.scales)
                elut_ids.add(id(mod.scales))

    for pname, p in model.named_parameters():
        if p.requires_grad and id(p) not in elut_ids and is_1d_norm_param(pname, p):
            norm_list.append(p)

    groups: list[dict[str, Any]] = []
    if uv_list:
        groups.append(
            {
                "name": "uv",
                "params": uv_list,
                "lr": float(lr_uv),
                "weight_decay": float(weight_decay_uv),
            }
        )
    if scale_list:
        groups.append(
            {
                "name": "scales",
                "params": scale_list,
                "lr": float(lr_scales),
                "weight_decay": float(weight_decay_scales),
            }
        )
    if norm_list:
        groups.append(
            {
                "name": "norms",
                "params": norm_list,
                "lr": float(lr_norms),
                "weight_decay": float(weight_decay_norms),
            }
        )
    if not groups:
        raise ValueError("No trainable parameters found in any TrainableEntroLUTLinear or norm module!")
    return groups


def swap_trainable_elut_modules(
    model: nn.Module,
    elut_dir: str | Path,
    manifest: dict[str, Any],
    *,
    is_causal_lm: bool = True,
    device: str | torch.device = "cuda",
    backend: TernaryBackend = "auto",
    train_scales: bool = True,
    train_uv: bool = True,
    train_norms: bool = False,
    master_dtype: torch.dtype = torch.float32,
    compute_dtype: torch.dtype | None = torch.bfloat16,
    uv_quant_cfg: UVQuantConfig | None = None,
    load_workers: int = 8,
) -> dict[str, Any]:
    """Load all `.elut` layer files and swap target linears with `TrainableEntroLUTLinear`.

    Uses parallel CPU workers (`load_workers`) to decode & 2-bit-pack `.elut` layers fast
    before moving compact buffers to GPU.
    """
    elut_dir = Path(elut_dir)
    target_dev = torch.device(device)
    file_to_mods: dict[str, list[str]] = collections.defaultdict(list)
    for mod_name, fname in manifest["module_to_file"].items():
        file_to_mods[fname].append(mod_name)

    def _prepare_file_on_cpu(fname: str) -> list[tuple[str, TrainableEntroLUTLinear]]:
        elut_layers = load_elut_checkpoint(elut_dir / fname, device="cpu")
        built: list[tuple[str, TrainableEntroLUTLinear]] = []
        for mod_name in sorted(file_to_mods[fname]):
            elut_layer = elut_layers[mod_name]
            use_cuda_direct = (
                backend == "elut_cuda"
                or (backend == "auto" and _can_use_elut_cuda_decompress(target_dev, elut_layer.format_version))
            )
            mod_backend: TernaryBackend = "elut_cuda" if use_cuda_direct else "packed_2bit"
            # Build compact buffers on CPU (parallel-safe), move to GPU on main thread
            tmod = TrainableEntroLUTLinear.from_elut_layer(
                elut_layer,
                device="cpu",
                backend=mod_backend,
                train_scales=train_scales,
                train_uv=train_uv,
                master_dtype=master_dtype,
                compute_dtype=compute_dtype,
                uv_quant_cfg=uv_quant_cfg,
                source_module_name=mod_name,
                source_elut_file=fname,
            )
            built.append((mod_name, tmod))
        del elut_layers
        return built

    swapped_count = 0
    frozen_storage_bytes = 0
    trainable_params = 0
    backend_counts: dict[str, int] = collections.defaultdict(int)
    uv_qat_counts: dict[str, int] = collections.defaultdict(int)
    sorted_files = sorted(file_to_mods.keys())

    # Fast GPU Triton decode path: stream safetensors on CPU and decode straight on GPU (<5s for all 64L)
    use_gpu_triton_decode = _HAS_TRITON and target_dev.type == "cuda" and backend != "elut_cuda"
    if use_gpu_triton_decode:
        for fname in sorted_files:
            elut_layers = load_elut_checkpoint(elut_dir / fname, device="cpu")
            for mod_name in sorted(file_to_mods[fname]):
                elut_layer = elut_layers[mod_name]
                trainable_mod = TrainableEntroLUTLinear.from_elut_layer(
                    elut_layer,
                    device=target_dev,
                    backend="packed_2bit",
                    train_scales=train_scales,
                    train_uv=train_uv,
                    master_dtype=master_dtype,
                    compute_dtype=compute_dtype,
                    uv_quant_cfg=uv_quant_cfg,
                    source_module_name=mod_name,
                    source_elut_file=fname,
                )
                target_name = _map_manifest_module_to_model(mod_name, is_causal_lm=is_causal_lm)
                _set_nested_module(model, target_name, trainable_mod)
                swapped_count += 1
                frozen_storage_bytes += trainable_mod.frozen_storage_bytes()
                trainable_params += trainable_mod.trainable_param_count()
                backend_counts[trainable_mod.backend] += 1
                uv_qat_counts[trainable_mod.uv_quant_cfg.mode] += 1
            del elut_layers
    else:
        eff_workers = min(max(1, int(load_workers)), max(1, len(sorted_files)))
        if eff_workers > 1:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                for built_list in pool.map(_prepare_file_on_cpu, sorted_files):
                    for mod_name, trainable_mod in built_list:
                        if target_dev.type != "cpu":
                            trainable_mod = trainable_mod.to(target_dev)
                        target_name = _map_manifest_module_to_model(mod_name, is_causal_lm=is_causal_lm)
                        _set_nested_module(model, target_name, trainable_mod)
                        swapped_count += 1
                        frozen_storage_bytes += trainable_mod.frozen_storage_bytes()
                        trainable_params += trainable_mod.trainable_param_count()
                        backend_counts[trainable_mod.backend] += 1
                        uv_qat_counts[trainable_mod.uv_quant_cfg.mode] += 1
        else:
            for fname in sorted_files:
                for mod_name, trainable_mod in _prepare_file_on_cpu(fname):
                    if target_dev.type != "cpu":
                        trainable_mod = trainable_mod.to(target_dev)
                    target_name = _map_manifest_module_to_model(mod_name, is_causal_lm=is_causal_lm)
                    _set_nested_module(model, target_name, trainable_mod)
                    swapped_count += 1
                    frozen_storage_bytes += trainable_mod.frozen_storage_bytes()
                    trainable_params += trainable_mod.trainable_param_count()
                    backend_counts[trainable_mod.backend] += 1
                    uv_qat_counts[trainable_mod.uv_quant_cfg.mode] += 1

    param_summary = freeze_non_elut_parameters(
        model, train_norms=train_norms, norm_master_dtype=master_dtype if train_norms else None
    )
    return {
        "swapped_modules": swapped_count,
        "frozen_storage_bytes": frozen_storage_bytes,
        "frozen_storage_gib": round(frozen_storage_bytes / (1024**3), 4),
        "trainable_params": trainable_params,
        "backend_counts": dict(backend_counts),
        "uv_qat_counts": dict(uv_qat_counts),
        **param_summary,
    }


def load_trainable_elut_model(
    *,
    model_dir: str | Path,
    elut_dir: str | Path,
    device: str = "cuda:0",
    backend: TernaryBackend = "auto",
    train_scales: bool = True,
    train_uv: bool = True,
    train_norms: bool = False,
    master_dtype: torch.dtype = torch.float32,
    compute_dtype: torch.dtype | None = torch.bfloat16,
    uv_quant_cfg: UVQuantConfig | None = None,
    enable_grad_checkpointing: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Meta-init text-only `Qwen3_5ForCausalLM`, load frozen non-quant weights, swap TrainableEntroLUT."""
    from modal_infra.pipeline import (
        _assign_tensor_to_model,
        _map_checkpoint_key_to_model,
        _materialize_meta_buffers,
    )
    from modal_infra.model_loader import load_model_index
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    elut_dir = Path(elut_dir)
    manifest = json.loads((elut_dir / "manifest.json").read_text(encoding="utf-8"))
    _, index = load_model_index(model_dir)
    weight_map: dict[str, str] = index["weight_map"]

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    full_cfg = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    if not getattr(text_cfg, "_attn_implementation", None):
        text_cfg._attn_implementation = "sdpa"
    if not getattr(full_cfg, "_attn_implementation", None):
        full_cfg._attn_implementation = "sdpa"

    is_causal_lm = False
    model: Any = None
    try:
        from transformers import Qwen3_5ForCausalLM

        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(text_cfg)
        is_causal_lm = True
    except ImportError:
        from transformers import Qwen3_5ForConditionalGeneration

        with torch.device("meta"):
            model = Qwen3_5ForConditionalGeneration(full_cfg)
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            delattr(model.model, "visual")
            model.model.visual = None

    quantized_weight_keys = {f"{m}.weight" for m in manifest["module_to_file"].keys()}

    shard_to_keys: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for ckpt_key, shard in weight_map.items():
        if ckpt_key in quantized_weight_keys:
            continue
        model_key = _map_checkpoint_key_to_model(ckpt_key, is_causal_lm=is_causal_lm)
        if model_key is None:
            continue
        shard_to_keys[shard].append((ckpt_key, model_key))

    loaded_non_quant = 0
    non_quant_bytes = 0
    for shard, pairs in sorted(shard_to_keys.items()):
        with safe_open(str(model_dir / shard), framework="pt", device=str(device)) as f:
            for ckpt_key, model_key in pairs:
                tensor = f.get_tensor(ckpt_key)
                if _assign_tensor_to_model(model, model_key, tensor):
                    loaded_non_quant += 1
                    non_quant_bytes += tensor.numel() * tensor.element_size()

    # Optional distilled 1D norm overrides stored in `elut_dir / "norms.safetensors"` (+0.000 BPW)
    loaded_norm_overrides = 0
    norms_path = elut_dir / "norms.safetensors"
    if norms_path.exists():
        with safe_open(str(norms_path), framework="pt", device=str(device)) as nf:
            for nkey in nf.keys():
                target_nkey = _map_checkpoint_key_to_model(nkey, is_causal_lm=is_causal_lm) or nkey
                if _assign_tensor_to_model(model, target_nkey, nf.get_tensor(nkey)):
                    loaded_norm_overrides += 1

    swap_meta = swap_trainable_elut_modules(
        model,
        elut_dir,
        manifest,
        is_causal_lm=is_causal_lm,
        device=str(device),
        backend=backend,
        train_scales=train_scales,
        train_uv=train_uv,
        train_norms=train_norms,
        master_dtype=master_dtype,
        compute_dtype=compute_dtype,
        uv_quant_cfg=uv_quant_cfg,
    )

    reinit_buffers = _materialize_meta_buffers(model, text_cfg, str(device))

    meta_left = [
        name
        for name, t in itertools.chain(model.named_parameters(), model.named_buffers())
        if t.device.type == "meta"
    ]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors remain: {meta_left[:10]}")

    if hasattr(model, "config"):
        model.config.use_cache = False

    if enable_grad_checkpointing:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        # embed_tokens is frozen, so inputs_embeds would have requires_grad=False
        # and torch.utils.checkpoint would skip backward unless input grads are enabled
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    load_meta = {
        "model_class": model.__class__.__name__,
        "is_causal_lm_text_only": is_causal_lm,
        "load_seconds": round(time.perf_counter() - t0, 2),
        "loaded_non_quant_tensors": loaded_non_quant,
        "loaded_norm_overrides": loaded_norm_overrides,
        "non_quant_gib": round(non_quant_bytes / (1024**3), 4),
        "reinit_buffers": reinit_buffers,
        "grad_checkpointing": enable_grad_checkpointing,
        "uv_quant_cfg": (uv_quant_cfg or UVQuantConfig()).to_dict(),
        "elut": swap_meta,
        "manifest": manifest,
    }
    return model, tokenizer, load_meta


def save_distilled_elut_checkpoint(
    model: nn.Module,
    *,
    src_elut_dir: str | Path,
    dst_elut_dir: str | Path,
    manifest: dict[str, Any] | None = None,
    is_causal_lm: bool = True,
    uv_quant_cfg: UVQuantConfig | None = None,
    distill_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save trained `U`, `V`, `scales` back into `.elut` files with ZERO bitstream modification.

    Reads every original `layer_XX .elut` from `src_elut_dir`, swaps ONLY `scales`, `U`, `V`
    from the corresponding `TrainableEntroLUTLinear` modules, verifies exact byte-equality of
    all frozen entropy buffers and exact `0.000000` BPW delta, and writes atomically to
    `dst_elut_dir` alongside an updated `manifest.json`.
    """
    t0 = time.perf_counter()
    src_elut_dir = Path(src_elut_dir)
    dst_elut_dir = Path(dst_elut_dir)
    dst_elut_dir.mkdir(parents=True, exist_ok=True)

    if manifest is None:
        manifest = json.loads((src_elut_dir / "manifest.json").read_text(encoding="utf-8"))

    file_to_mods: dict[str, list[str]] = collections.defaultdict(list)
    for mod_name, fname in manifest["module_to_file"].items():
        file_to_mods[fname].append(mod_name)

    updated_modules = 0
    total_orig_bytes = 0
    total_new_bytes = 0
    total_weights = 0
    scale_rel_deltas: list[float] = []
    uv_rel_deltas: list[float] = []

    for fname in sorted(file_to_mods.keys()):
        orig_layers = load_elut_checkpoint(src_elut_dir / fname, device="cpu")
        new_layers: dict[str, EntroLUTLayer] = {}

        for mod_name, orig_layer in orig_layers.items():
            if mod_name not in file_to_mods[fname]:
                new_layers[mod_name] = orig_layer
                continue
            target_name = _map_manifest_module_to_model(mod_name, is_causal_lm=is_causal_lm)
            mod = _get_nested_module(model, target_name)
            if not isinstance(mod, TrainableEntroLUTLinear):
                raise TypeError(
                    f"Expected TrainableEntroLUTLinear at '{target_name}', got {type(mod).__name__}"
                )
            new_layer = mod.to_updated_elut_layer(orig_layer, uv_quant_cfg=uv_quant_cfg)
            new_layers[mod_name] = new_layer
            updated_modules += 1

            orig_bpw = orig_layer.audit_bpw()
            new_bpw = new_layer.audit_bpw()
            total_orig_bytes += orig_bpw.total_bytes
            total_new_bytes += new_bpw.total_bytes
            total_weights += new_bpw.num_weights

            # Track relative parameter movement for diagnostics
            s_diff = (new_layer.scales.float() - orig_layer.scales.float()).norm().item()
            s_norm = max(1e-8, orig_layer.scales.float().norm().item())
            scale_rel_deltas.append(s_diff / s_norm)
            if orig_layer.rank > 0:
                orig_u_fp, orig_v_fp = (
                    orig_layer.export_uv_fp(torch.float32)
                    if hasattr(orig_layer, "export_uv_fp")
                    else (orig_layer.U.float(), orig_layer.V.float())
                )
                new_u_fp, new_v_fp = (
                    new_layer.export_uv_fp(torch.float32)
                    if hasattr(new_layer, "export_uv_fp")
                    else (new_layer.U.float(), new_layer.V.float())
                )
                u_diff = (new_u_fp - orig_u_fp).norm().item()
                v_diff = (new_v_fp - orig_v_fp).norm().item()
                uv_norm = max(
                    1e-8,
                    (orig_u_fp.norm().item() ** 2 + orig_v_fp.norm().item() ** 2) ** 0.5,
                )
                uv_rel_deltas.append(((u_diff**2 + v_diff**2) ** 0.5) / uv_norm)

        dst_file = dst_elut_dir / fname
        tmp_file = dst_elut_dir / f".{fname}.tmp"
        save_elut_checkpoint(new_layers, tmp_file)
        os.replace(tmp_file, dst_file)
        del orig_layers, new_layers

    if total_orig_bytes != total_new_bytes:
        raise AssertionError(
            f"Total compressed size changed! orig={total_orig_bytes} != new={total_new_bytes}"
        )

    # Save updated 1D RMSNorm/LayerNorm weights (`norms.safetensors`, +0.000 BPW) when trained
    norm_tensors: dict[str, torch.Tensor] = {}
    for pname, p in model.named_parameters():
        if p.requires_grad and is_1d_norm_param(pname, p):
            # Store canonical key (`model.language_model.*` for Qwen3.8, or original pname)
            save_key = (
                "model.language_model." + pname[len("model.") :]
                if (is_causal_lm and pname.startswith("model.") and not pname.startswith("model.language_model."))
                else pname
            )
            save_dt = torch.bfloat16 if p.is_cuda else p.dtype
            norm_tensors[save_key] = p.detach().cpu().to(save_dt).contiguous()

    norms_file: str | None = None
    if norm_tensors:
        from safetensors.torch import save_file as _st_save_file

        norms_file = "norms.safetensors"
        tmp_norms = dst_elut_dir / f".{norms_file}.tmp"
        _st_save_file(norm_tensors, str(tmp_norms), metadata={"zero_bpw_1d_norms": "1"})
        os.replace(tmp_norms, dst_elut_dir / norms_file)

    eff_bpw = (total_new_bytes * 8.0) / float(max(1, total_weights))
    save_summary: dict[str, Any] = {
        "src_elut_dir": str(src_elut_dir),
        "dst_elut_dir": str(dst_elut_dir),
        "updated_modules": updated_modules,
        "updated_norm_tensors": len(norm_tensors),
        "norms_file": norms_file,
        "total_bytes": total_new_bytes,
        "bpw_delta": 0.0,
        "effective_bpw": round(eff_bpw, 5),
        "mean_scale_rel_delta": round(sum(scale_rel_deltas) / max(1, len(scale_rel_deltas)), 5),
        "mean_uv_rel_delta": round(sum(uv_rel_deltas) / max(1, len(uv_rel_deltas)), 5),
        "save_seconds": round(time.perf_counter() - t0, 2),
        "bitstream_mutation_verified_zero": True,
    }

    out_manifest = dict(manifest)
    out_manifest["output_dir"] = str(dst_elut_dir)
    out_manifest["distillation"] = {
        "save_summary": save_summary,
        **(distill_meta or {}),
    }
    manifest_path = dst_elut_dir / "manifest.json"
    tmp_manifest = dst_elut_dir / ".manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return save_summary
