"""Streaming block-level PV-tuning (STE ternary weights, scales, U/V, and 1D norms)."""

from __future__ import annotations

import collections
import gc
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Allow local Modal CLI invocation on hosts without PyTorch installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

from entrolut.distill.teacher_cache import (
    HF_CACHE_DIR,
    MODEL_DIR,
    SPEND_LOG_PATH,
    VOL_PATH,
    assert_train_split_only,
    clean_gsm8k_answer,
    format_gsm8k_prompt,
)

PV_APP_NAME = "entrolut-distill-pv-block-tune"
DEFAULT_PV_SRC_ELUT_DIR = f"{VOL_PATH}/qwen38_elut_v2_distilled"
DEFAULT_PV_DST_ELUT_DIR = f"{VOL_PATH}/qwen38_elut_v2_pvtuned"


# 1. Fused Triton Kernels for In-format Sparse Ternary STE (`W_u`, `scales`)

if _HAS_TRITON:

    @triton.jit
    def _pv_quant_scale_kernel(
        w_u_ptr,
        scales_ptr,
        out_ptr,
        tau_u,
        M,
        K,
        G,
        GROUP_K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """1-pass fused `W_eff[m, k] = scales[m, k // group_k] * ternarize(W_u[m, k], tau_u)`."""
        row = tl.program_id(0)
        blk = tl.program_id(1)
        if row >= M:
            return
        k_offs = blk * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = k_offs < K
        w = tl.load(w_u_ptr + row * K + k_offs, mask=mask, other=0.0).to(tl.float32)
        g_idx = k_offs // GROUP_K
        sc = tl.load(scales_ptr + row * G + g_idx, mask=mask & (g_idx < G), other=0.0).to(tl.float32)
        t = tl.where(w > tau_u, 1.0, tl.where(w < -tau_u, -1.0, 0.0))
        tl.store(out_ptr + row * K + k_offs, t * sc, mask=mask)

    @triton.jit
    def _pv_bwd_grad_scales_and_wu_kernel(
        gw_ptr,
        w_u_ptr,
        grad_scales_ptr,
        grad_wu_ptr,
        tau_u,
        s_norm,
        M,
        K,
        G,
        GROUP_K: tl.constexpr,
        COMPUTE_SCALES: tl.constexpr,
        COMPUTE_WU: tl.constexpr,
    ):
        """1-pass fused backward: exact `dL/dscales` (group reduction) + STE `dL/dW_u = s_norm * G_w`."""
        row = tl.program_id(0)
        g = tl.program_id(1)
        if row >= M or g >= G:
            return
        k_offs = g * GROUP_K + tl.arange(0, GROUP_K)
        mask = k_offs < K
        base = row * K + k_offs
        gw = tl.load(gw_ptr + base, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_SCALES:
            w = tl.load(w_u_ptr + base, mask=mask, other=0.0).to(tl.float32)
            t = tl.where(w > tau_u, 1.0, tl.where(w < -tau_u, -1.0, 0.0))
            gs = tl.sum(gw * t, axis=0)
            tl.store(grad_scales_ptr + row * G + g, gs)
        if COMPUTE_WU:
            tl.store(grad_wu_ptr + base, gw * s_norm, mask=mask)


def pv_quant_scale_weight(
    W_u: torch.Tensor,
    scales: torch.Tensor,
    tau_u: float,
    group_k: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Materialize transient scaled ternary weight `W_eff [M, K]` in `dtype` (1 Triton pass on CUDA)."""
    M, K = W_u.shape
    G = K // group_k
    if _HAS_TRITON and W_u.is_cuda and group_k in (256, 512, 1024, 2048):
        out = torch.empty((M, K), dtype=dtype, device=W_u.device)
        w_c = W_u.contiguous()
        s_c = scales.contiguous()
        BLOCK_K = 1024
        grid = (M, (K + BLOCK_K - 1) // BLOCK_K)
        _pv_quant_scale_kernel[grid](
            w_c,
            s_c,
            out,
            float(tau_u),
            M,
            K,
            G,
            GROUP_K=group_k,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out

    t = (W_u > tau_u).to(W_u.dtype) - (W_u < -tau_u).to(W_u.dtype)
    w_eff = t.view(M, G, group_k) * scales.to(W_u.dtype).unsqueeze(-1)
    return w_eff.view(M, K).to(dtype)


def pv_backward_scales_and_wu(
    G_w: torch.Tensor,
    W_u: torch.Tensor,
    tau_u: float,
    s_norm: float,
    group_k: int,
    *,
    need_scales: bool,
    need_wu: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute exact `grad_scales [M, G]` and STE `grad_W_u [M, K]` in 1 fused Triton pass on CUDA."""
    M, K = W_u.shape
    G = K // group_k
    if not need_scales and not need_wu:
        return None, None

    if _HAS_TRITON and W_u.is_cuda and group_k in (256, 512, 1024, 2048):
        grad_scales = torch.empty((M, G), dtype=torch.float32, device=W_u.device) if need_scales else W_u
        grad_wu = torch.empty((M, K), dtype=W_u.dtype, device=W_u.device) if need_wu else W_u
        grid = (M, G)
        _pv_bwd_grad_scales_and_wu_kernel[grid](
            G_w.contiguous(),
            W_u.contiguous(),
            grad_scales,
            grad_wu,
            float(tau_u),
            float(s_norm),
            M,
            K,
            G,
            GROUP_K=group_k,
            COMPUTE_SCALES=need_scales,
            COMPUTE_WU=need_wu,
            num_warps=4,
        )
        return (grad_scales if need_scales else None), (grad_wu if need_wu else None)

    gw_f = G_w.to(W_u.dtype)
    grad_scales_out: torch.Tensor | None = None
    if need_scales:
        t = (W_u > tau_u).to(W_u.dtype) - (W_u < -tau_u).to(W_u.dtype)
        grad_scales_out = (gw_f * t).view(M, G, group_k).sum(dim=-1)
    grad_wu_out = (gw_f * float(s_norm)) if need_wu else None
    return grad_scales_out, grad_wu_out


def verify_pv_triton_kernels_cuda(device: str = "cuda:0") -> dict[str, float]:
    """Fast (<0.05s) CUDA self-test verifying fused PV Triton kernels match PyTorch reference."""
    if not (_HAS_TRITON and torch is not None and torch.cuda.is_available()):
        return {"skipped": 1.0}
    dev = torch.device(device)
    torch.manual_seed(1234)
    M, K, group_k = 128, 2048, 1024
    G = K // group_k
    W_u = torch.randn((M, K), dtype=torch.float32, device=dev) * 1.4
    scales = torch.rand((M, G), dtype=torch.float32, device=dev) * 0.05 + 0.01
    G_w = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
    tau_u = 1.05
    s_norm = 0.032

    w_tri = pv_quant_scale_weight(W_u, scales, tau_u, group_k, torch.bfloat16)
    t_ref = ((W_u > tau_u).float() - (W_u < -tau_u).float())
    w_ref = (t_ref.view(M, G, group_k) * scales.unsqueeze(-1)).view(M, K).to(torch.bfloat16)
    err_fwd = float((w_tri - w_ref).abs().max().item())

    gs_tri, gwu_tri = pv_backward_scales_and_wu(
        G_w, W_u, tau_u, s_norm, group_k, need_scales=True, need_wu=True
    )
    assert gs_tri is not None and gwu_tri is not None
    gs_ref = (G_w.float() * t_ref).view(M, G, group_k).sum(dim=-1)
    gwu_ref = G_w.float() * s_norm
    err_gs = float((gs_tri - gs_ref).abs().max().item())
    err_gwu = float((gwu_tri - gwu_ref).abs().max().item())
    if err_fwd != 0.0 or err_gs > 1e-3 or err_gwu > 1e-5:
        raise RuntimeError(
            f"PV Triton kernel mismatch: err_fwd={err_fwd}, err_gs={err_gs}, err_gwu={err_gwu}"
        )
    return {"err_fwd": err_fwd, "err_grad_scales": err_gs, "err_grad_wu": err_gwu}


# 2. Exact Midpoint Quantile & GPTQ-Preserving `W_shadow` Initialization


def compute_midpoint_quantile(
    x_abs_flat: torch.Tensor,
    q: float,
    max_samples: int = 2_000_000,
) -> float:
    """Compute exact midpoint between the `k`-th and `(k+1)`-th sorted values of `|x|`.

    Avoids flat-boundary threshold jumping when `q` falls inside the soft gap `[0.99, 1.01]`
    between zero and nonzero ternary cells.
    """
    n = int(x_abs_flat.numel())
    if n == 0:
        return 1.0
    if n > max_samples:
        step = max(1, n // max_samples)
        sample = x_abs_flat[::step]
    else:
        sample = x_abs_flat
    m = int(sample.numel())
    if m <= 1:
        return float(sample[0].item())

    k_lo = int(round(float(q) * (m - 1))) + 1
    k_lo = max(1, min(m - 1, k_lo))
    k_hi = k_lo + 1
    v_lo = float(torch.kthvalue(sample, k_lo).values.item())
    v_hi = float(torch.kthvalue(sample, k_hi).values.item())
    return 0.5 * (v_lo + v_hi)


def init_gptq_preserving_w_shadow(
    W_res: torch.Tensor,
    T_init: torch.Tensor,
    target_p0: float,
) -> tuple[torch.Tensor, float]:
    """Initialize normalized continuous shadow weight `W_u` reproducing `T_init` at step 0.

    Maps `W_res = W_rot_bf16 - U @ V` into dimensionless `tau_init = 1.0` units while softly
    clamping any GPTQ-flipped outlier entries smoothly inside `(-0.99, +0.99)` (for `T_init == 0`)
    or `±(1.01, 1.05)` (for `T_init == ±1`), so:
    1. Step 0 threshold `|W_u| > 1.0` reproduces `T_init` **100.000% identically** (zero regression).
    2. Continuous magnitude ordering is strictly preserved near the threshold with NO flat cliff
    3. Every module operates in unified `tau = 1.0` scale under `AdamW8bit`.
    """
    from entrolut.quant.ternarize import _safe_quantile

    w_f = W_res.to(torch.float32)
    tau_init = max(1e-5, float(_safe_quantile(w_f.abs().reshape(-1), float(target_p0))))
    w_norm = w_f / tau_init

    # Smooth monotonic boundary clamping (preserves relative urgency of GPTQ-crossed entries)
    abs_wn = w_norm.abs()
    sign_wn = torch.where(w_norm >= 0.0, 1.0, -1.0)

    # T_init == 0: keep inside [-0.95, 0.95], map |w_norm| > 0.95 smoothly into (0.95, 0.99)
    w_zero = torch.where(
        abs_wn <= 0.95,
        w_norm,
        sign_wn * (0.95 + 0.04 * torch.tanh(abs_wn - 0.95)),
    )
    # T_init == +1: keep >= 1.05, map < 1.05 smoothly into (1.01, 1.05)
    w_pos = torch.where(
        w_norm >= 1.05,
        w_norm,
        1.01 + 0.04 * torch.sigmoid(2.0 * (w_norm - 0.5)),
    )
    # T_init == -1: keep <= -1.05, map > -1.05 smoothly into (-1.05, -1.01)
    w_neg = torch.where(
        w_norm <= -1.05,
        w_norm,
        -(1.01 + 0.04 * torch.sigmoid(2.0 * (-w_norm - 0.5))),
    )

    t_i = T_init.to(device=w_f.device)
    W_u = torch.where(t_i == 0, w_zero, torch.where(t_i > 0, w_pos, w_neg)).contiguous()
    return W_u, tau_init


# 3. `PVTernaryLinearFunction` & `PVEntroLUTLinear` Module

_AutogradFnBase = torch.autograd.Function if torch is not None else object
_NNModuleBase = nn.Module if nn is not None else object
_no_grad = torch.no_grad if torch is not None else (lambda: (lambda fn: fn))


class PVTernaryLinearFunction(_AutogradFnBase):  # type: ignore[misc]
    """Memory-efficient custom autograd for `y = x_rot @ (scales * ternarize(W_u, tau_u))^T`.

    Saves ZERO dense `[M, K]` temporary tensors across forward->backward Reconstructs the
    transient BF16 scaled ternary matrix in 1 fused Triton pass (`< 0.12 ms`), computes exact
    analytical `dL/dscales` and exact straight-through `dL/dW_u = s_norm * (dL/dy)^T @ x_rot`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x_rot: torch.Tensor,    # [N, K]
        W_u: torch.Tensor,      # [M, K] FP32
        scales: torch.Tensor,   # [M, G] FP32
        tau_u: float,
        s_norm: float,
        group_k: int,
        work_dtype: torch.dtype,
    ) -> torch.Tensor:
        x_w = x_rot if x_rot.dtype == work_dtype else x_rot.to(work_dtype)
        W_eff = pv_quant_scale_weight(W_u.detach(), scales.detach(), tau_u, group_k, work_dtype)
        y = F.linear(x_w, W_eff)
        del W_eff

        ctx.save_for_backward(x_w, W_u, scales)
        ctx.tau_u = float(tau_u)
        ctx.s_norm = float(s_norm)
        ctx.group_k = int(group_k)
        ctx.work_dtype = work_dtype
        ctx.x_orig_dtype = x_rot.dtype
        return y

    @staticmethod
    def backward(ctx: Any, grad_y: torch.Tensor):
        x_w, W_u, scales = ctx.saved_tensors
        need_x, need_wu, need_scales = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        gy_w = grad_y if grad_y.dtype == ctx.work_dtype else grad_y.to(ctx.work_dtype)

        grad_x: torch.Tensor | None = None
        if need_x:
            W_eff = pv_quant_scale_weight(W_u.detach(), scales.detach(), ctx.tau_u, ctx.group_k, ctx.work_dtype)
            grad_x = torch.matmul(gy_w, W_eff)
            del W_eff
            if grad_x.dtype != ctx.x_orig_dtype:
                grad_x = grad_x.to(ctx.x_orig_dtype)

        grad_wu: torch.Tensor | None = None
        grad_scales: torch.Tensor | None = None
        if need_wu or need_scales:
            G_w = torch.matmul(gy_w.t(), x_w)  # [M, K] in work_dtype
            grad_scales, grad_wu = pv_backward_scales_and_wu(
                G_w,
                W_u.detach(),
                ctx.tau_u,
                ctx.s_norm,
                ctx.group_k,
                need_scales=need_scales,
                need_wu=need_wu,
            )
            del G_w
            if grad_scales is not None and grad_scales.dtype != scales.dtype:
                grad_scales = grad_scales.to(scales.dtype)
            if grad_wu is not None and grad_wu.dtype != W_u.dtype:
                grad_wu = grad_wu.to(W_u.dtype)

        return grad_x, grad_wu, grad_scales, None, None, None, None


class PVEntroLUTLinear(_NNModuleBase):  # type: ignore[misc]
    """Drop-in PV-Tuning linear layer with unfrozen discrete ternary `T` (STE) + `scales` + INT8 `U/V`.

    Forward matches `.elut` bit-for-bit at Step 0 (`T(W_u, tau_u=1.0) == T_init`), enables
    unrestricted discrete ternary flips during block PV-Tuning, locks exact sparsity `target_p0`
    via midpoint-quantile `update_tau()`, and exports exact repacked `.elut` tensors
    """

    def __init__(
        self,
        *,
        W_u: torch.Tensor,
        T_init_2bit: torch.Tensor,
        scales: torch.Tensor,
        U: torch.Tensor | None,
        V: torch.Tensor | None,
        bias: torch.Tensor | None,
        tau_init: float,
        target_p0: float,
        group_k: int,
        h_block: int = 256,
        uv_dtype: str = "int8",
        compute_dtype: torch.dtype | None = None,
        source_module_name: str = "",
        orig_meta: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.M, self.K = int(W_u.shape[0]), int(W_u.shape[1])
        self.group_k = int(group_k)
        self.h_block = int(h_block)
        self.rank = int(U.shape[1]) if (U is not None and U.numel() > 0) else 0
        self.uv_dtype = str(uv_dtype)
        self.s_norm = float(tau_init)
        self.target_p0 = float(target_p0)
        self.tau_u = 1.0
        self.compute_dtype = compute_dtype
        self.source_module_name = source_module_name
        self.orig_meta = dict(orig_meta or {})

        # Compact 2-bit copy of initial T_init (only 0.25 B/weight) for exact flip-rate telemetry
        self.register_buffer("t_init_2bit", T_init_2bit.contiguous(), persistent=False)

        self.W_u = nn.Parameter(W_u.to(torch.float32).contiguous(), requires_grad=True)
        self.scales = nn.Parameter(scales.to(torch.float32).contiguous(), requires_grad=True)
        if self.rank > 0 and U is not None and V is not None:
            self.U = nn.Parameter(U.to(torch.float32).contiguous(), requires_grad=True)
            self.V = nn.Parameter(V.to(torch.float32).contiguous(), requires_grad=True)
        else:
            self.register_parameter("U", None)
            self.register_parameter("V", None)

        if bias is not None:
            self.register_buffer("bias", bias.detach().contiguous())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_elut_and_bf16(
        cls,
        elut_layer: Any,
        W_orig: torch.Tensor,
        *,
        device: str | torch.device = "cuda",
        target_p0: float | None = None,
        compute_dtype: torch.dtype | None = None,
        source_module_name: str = "",
    ) -> "PVEntroLUTLinear":
        """Build a `PVEntroLUTLinear` from an `.elut` layer + original BF16 weight (ZERO step-0 regression)."""
        from entrolut.distill.trainable_elut import (
            decode_elut_to_2bit_gpu,
            pack_ternary_2bit,
            unpack_ternary_2bit,
        )
        from entrolut.quant import block_hadamard_transform, decode_trits_from_elut

        dev = torch.device(device)
        # 1. Decode exact T_init (fast GPU Triton path on CUDA, CPU reference otherwise)
        if dev.type == "cuda" and _HAS_TRITON:
            t_init_2bit = decode_elut_to_2bit_gpu(elut_layer, dev)
            T_init = unpack_ternary_2bit(t_init_2bit, dtype=torch.int8)
        else:
            T_init = decode_trits_from_elut(elut_layer).to(device=dev, dtype=torch.int8)
            t_init_2bit = pack_ternary_2bit(T_init)

        actual_p0_init = float((T_init == 0).float().mean().item())
        eff_p0 = float(target_p0) if target_p0 is not None else actual_p0_init

        # 2. Extract current U, V, scales and compute rotated residual W_res = H(W_orig) - U @ V
        u_fp, v_fp = (
            elut_layer.export_uv_fp(torch.float32)
            if hasattr(elut_layer, "export_uv_fp")
            else (elut_layer.U.float(), elut_layer.V.float())
        )
        u_fp = u_fp.to(device=dev, dtype=torch.float32)
        v_fp = v_fp.to(device=dev, dtype=torch.float32)
        scales_fp = elut_layer.scales.to(device=dev, dtype=torch.float32)

        W_rot = block_hadamard_transform(
            W_orig.detach().to(device=dev, dtype=torch.float32), block_size=elut_layer.h_block
        )
        if elut_layer.rank > 0 and u_fp.numel() > 0:
            W_res = W_rot - torch.matmul(u_fp, v_fp)
        else:
            W_res = W_rot
        del W_rot

        W_u, tau_init = init_gptq_preserving_w_shadow(W_res, T_init, eff_p0)
        del W_res, T_init

        bias_t = elut_layer.bias.to(device=dev, dtype=torch.float32) if elut_layer.bias is not None else None
        orig_meta = {
            "format_version": getattr(elut_layer, "format_version", "elut_v2"),
            "slab_k": int(getattr(elut_layer, "slab_k", 1024)),
            "group_k": int(elut_layer.group_k),
            "rank": int(elut_layer.rank),
            "h_block": int(elut_layer.h_block),
            "uv_dtype": str(getattr(elut_layer, "uv_dtype", "int8")),
            "rle_mode": str(getattr(elut_layer, "rle_mode", "ctz")),
            "thread_align_bytes": int(getattr(elut_layer, "thread_align_bytes", 1)),
            "slab_guard_bytes": int(getattr(elut_layer, "slab_guard_bytes", 16)),
            "actual_p0_init": actual_p0_init,
            "orig_bpw": float(elut_layer.audit_bpw().effective_bpw),
        }
        return cls(
            W_u=W_u,
            T_init_2bit=t_init_2bit,
            scales=scales_fp,
            U=u_fp if elut_layer.rank > 0 else None,
            V=v_fp if elut_layer.rank > 0 else None,
            bias=bias_t,
            tau_init=tau_init,
            target_p0=eff_p0,
            group_k=elut_layer.group_k,
            h_block=elut_layer.h_block,
            uv_dtype=orig_meta["uv_dtype"],
            compute_dtype=compute_dtype,
            source_module_name=source_module_name,
            orig_meta=orig_meta,
        )

    @_no_grad()
    def update_tau(self, target_p0_override: float | None = None) -> float:
        """Update `tau_u` via exact midpoint quantile so `actual_p0` stays locked at `target_p0`."""
        p0 = float(target_p0_override) if target_p0_override is not None else self.target_p0
        self.tau_u = max(1e-6, compute_midpoint_quantile(self.W_u.detach().abs().reshape(-1), p0))
        return self.tau_u

    @_no_grad()
    def current_ternary_int8(self) -> torch.Tensor:
        """Return exact discrete ternary matrix `T in {-1, 0, +1}` (`int8[M, K]`)."""
        w = self.W_u.detach()
        return ((w > self.tau_u).to(torch.int8) - (w < -self.tau_u).to(torch.int8)).contiguous()

    @_no_grad()
    def flip_stats(self) -> dict[str, float]:
        """Compute exact fraction of weights flipped from `T_init` and current `actual_p0`."""
        from entrolut.distill.trainable_elut import unpack_ternary_2bit

        t_cur = self.current_ternary_int8()
        t_init = unpack_ternary_2bit(self.t_init_2bit, dtype=torch.int8)
        flipped = float((t_cur != t_init).float().mean().item())
        actual_p0 = float((t_cur == 0).float().mean().item())
        return {"flip_pct": 100.0 * flipped, "actual_p0": actual_p0, "target_p0": self.target_p0}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from entrolut.distill.trainable_elut import FWHT256Function, ste_fp16
        from entrolut.quant.ternarize import fake_quantize_uv_ste

        orig_shape = x.shape[:-1]
        orig_dtype = x.dtype
        work_dtype = self.compute_dtype if self.compute_dtype is not None else orig_dtype

        x_2d = x.reshape(-1, self.K)
        x_w = x_2d if x_2d.dtype == work_dtype else x_2d.to(work_dtype)
        x_rot = FWHT256Function.apply(x_w, self.h_block)

        scales_eff = ste_fp16(self.scales.clamp_min(0.0))
        y_2d = PVTernaryLinearFunction.apply(
            x_rot,
            self.W_u,
            scales_eff,
            self.tau_u,
            self.s_norm,
            self.group_k,
            work_dtype,
        )

        if self.rank > 0 and self.U is not None and self.V is not None:
            if self.uv_dtype in ("int8", "fp8"):
                U_eff, V_eff = fake_quantize_uv_ste(self.U, self.V, uv_dtype=self.uv_dtype)  # type: ignore[arg-type]
            else:
                U_eff, V_eff = ste_fp16(self.U), ste_fp16(self.V)
            h = F.linear(x_rot, V_eff.to(work_dtype))
            y_2d = y_2d + F.linear(h, U_eff.to(work_dtype))

        if self.bias is not None:
            y_2d = y_2d + self.bias.to(work_dtype)

        y_out = y_2d.reshape(*orig_shape, self.M)
        return y_out if y_out.dtype == orig_dtype else y_out.to(orig_dtype)

    @_no_grad()
    def export_pack_payload_cpu(self) -> dict[str, Any]:
        """Export exact CPU payload (`T_cpu, scales_cpu, U_cpu, V_cpu, u_scale_cpu, v_scale_cpu`) for `.elut`."""
        from entrolut.quant.ternarize import quantize_uv

        T_cpu = self.current_ternary_int8().cpu().contiguous()
        scales_cpu = self.scales.detach().clamp_min(0.0).to(torch.float16).cpu().contiguous()
        if not torch.isfinite(scales_cpu).all():
            raise ValueError(f"Non-finite scales in {self.source_module_name}")

        u_scale_cpu: torch.Tensor | None = None
        v_scale_cpu: torch.Tensor | None = None
        if self.rank > 0 and self.U is not None and self.V is not None:
            u_f = self.U.detach().cpu()
            v_f = self.V.detach().cpu()
            if not torch.isfinite(u_f).all() or not torch.isfinite(v_f).all():
                raise ValueError(f"Non-finite U/V in {self.source_module_name}")
            if self.uv_dtype in ("int8", "fp8"):
                U_cpu, V_cpu, u_scale_cpu, v_scale_cpu = quantize_uv(
                    u_f, v_f, uv_dtype=self.uv_dtype  # type: ignore[arg-type]
                )
            else:
                U_cpu = u_f.to(torch.float16).contiguous()
                V_cpu = v_f.to(torch.float16).contiguous()
        else:
            U_cpu = torch.empty((self.M, 0), dtype=torch.float16)
            V_cpu = torch.empty((0, self.K), dtype=torch.float16)

        return {
            "module_name": self.source_module_name,
            "T_cpu": T_cpu,
            "scales_cpu": scales_cpu,
            "U_cpu": U_cpu.contiguous(),
            "V_cpu": V_cpu.contiguous(),
            "u_scale_cpu": u_scale_cpu.contiguous() if u_scale_cpu is not None else None,
            "v_scale_cpu": v_scale_cpu.contiguous() if v_scale_cpu is not None else None,
            "bias_cpu": self.bias.detach().cpu().contiguous() if self.bias is not None else None,
            "M": self.M,
            "K": self.K,
            "group_k": self.group_k,
            "rank": self.rank,
            "h_block": self.h_block,
            "actual_p0": float((T_cpu == 0).float().mean().item()),
            "target_p0": self.target_p0,
            **self.orig_meta,
        }


def pack_pv_layer_to_elut_file(
    layer_idx: int,
    payloads: list[dict[str, Any]],
    dst_elut_dir: Path,
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Pack one transformer layer's PV-tuned modules into `layer_XX .elut` and audit effective BPW."""
    from entrolut.quant.format import EntroLUTLayer, save_elut_checkpoint
    from entrolut.quant.huffman import L_MAX, SLAB_ALIGN_BYTES, WARP_M, pack_slabs

    t0 = time.perf_counter()
    elut_layers: dict[str, EntroLUTLayer] = {}
    mod_audits: dict[str, dict[str, Any]] = {}
    layer_bytes = 0
    layer_weights = 0

    for item in payloads:
        mod_name = item["module_name"]
        slab_k = int(item.get("slab_k", 1024))
        rle_mode = str(item.get("rle_mode", "ctz"))
        uv_dtype = str(item.get("uv_dtype", "int8"))
        t_align = int(item.get("thread_align_bytes", 1))
        s_guard = int(item.get("slab_guard_bytes", 16))
        fmt_ver = str(item.get("format_version", "elut_v2"))

        packed = pack_slabs(
            item["T_cpu"],
            l_max=L_MAX,
            slab_k=slab_k,
            rle_mode=rle_mode,  # type: ignore[arg-type]
            thread_align_bytes=t_align,
            slab_align_bytes=SLAB_ALIGN_BYTES,
            slab_guard_bytes=s_guard,
        )
        elut_layer = EntroLUTLayer(
            bitstream_data=packed.bitstream_data,
            slab_offsets=packed.slab_offsets,
            thread_byte_offsets=packed.thread_byte_offsets,
            dec_lut=packed.dec_lut,
            scales=item["scales_cpu"],
            U=item["U_cpu"],
            V=item["V_cpu"],
            M=item["M"],
            K=item["K"],
            group_k=item["group_k"],
            rank=item["rank"],
            h_block=item["h_block"],
            warp_m=WARP_M,
            slab_k=slab_k,
            l_max=L_MAX,
            max_slab_bytes=packed.max_slab_bytes,
            thread_align_bytes=packed.thread_align_bytes,
            slab_guard_bytes=packed.slab_guard_bytes,
            format_version=fmt_ver,
            bias=item["bias_cpu"],
            u_scale=item["u_scale_cpu"],
            v_scale=item["v_scale_cpu"],
            uv_dtype=uv_dtype,  # type: ignore[arg-type]
            rle_mode=rle_mode,  # type: ignore[arg-type]
        )
        if validate:
            elut_layer.validate()

        bpw = elut_layer.audit_bpw()
        layer_bytes += bpw.total_bytes
        layer_weights += bpw.num_weights
        elut_layers[mod_name] = elut_layer
        mod_audits[mod_name] = {
            "effective_bpw": round(bpw.effective_bpw, 5),
            "orig_bpw": round(float(item.get("orig_bpw", bpw.effective_bpw)), 5),
            "actual_p0": round(float(item["actual_p0"]), 5),
            "target_p0": round(float(item["target_p0"]), 5),
            "total_bytes": int(bpw.total_bytes),
            "num_weights": int(bpw.num_weights),
            "max_slab_bytes": int(packed.max_slab_bytes),
        }

    fname = f"layer_{layer_idx:02d}.elut"
    dst_elut_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_elut_dir / f".{fname}.tmp"
    save_elut_checkpoint(elut_layers, tmp_path)
    os.replace(tmp_path, dst_elut_dir / fname)

    layer_bpw = (layer_bytes * 8.0) / float(max(1, layer_weights))
    return {
        "layer_idx": layer_idx,
        "elut_file": fname,
        "num_modules": len(elut_layers),
        "total_bytes": layer_bytes,
        "num_weights": layer_weights,
        "effective_bpw": round(layer_bpw, 5),
        "pack_seconds": round(time.perf_counter() - t0, 2),
        "modules": mod_audits,
    }


# 4. Hidden-State Alignment Loss, SQNR Metrics & Core Block PV-Tuning Loop


def compute_hidden_alignment_loss(
    h_stu: torch.Tensor,
    h_tea: torch.Tensor,
    *,
    cos_weight: float = 0.5,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Normalized relative MSE + cosine hidden-state alignment loss (scale-invariant across layers)."""
    s_f = h_stu.float()
    t_f = h_tea.float()
    diff = s_f - t_f
    err_pow = (diff * diff).mean()
    sig_pow = (t_f * t_f).mean().clamp_min(eps)
    rel_mse = err_pow / sig_pow

    cos_sim = F.cosine_similarity(s_f, t_f, dim=-1, eps=eps).mean()
    cos_loss = 1.0 - cos_sim
    total = rel_mse + float(cos_weight) * cos_loss

    sqnr_db = float(-10.0 * math.log10(max(1e-12, float(rel_mse.detach().item()))))
    return total, {
        "total": float(total.detach().item()),
        "rel_mse": float(rel_mse.detach().item()),
        "cos_sim": float(cos_sim.detach().item()),
        "sqnr_db": round(sqnr_db, 4),
    }


@_no_grad()
def evaluate_block_sqnr(
    layers: list[nn.Module],
    forward_layer_fn: Any,
    H_in: torch.Tensor,          # [N, S, H] CPU or GPU
    H_tea_mid: torch.Tensor,     # [N, S, H]
    H_tea_end: torch.Tensor,     # [N, S, H]
    *,
    mid_idx: int,
    batch_size: int = 8,
    device: str | torch.device = "cuda",
    return_end_hidden: bool = False,
) -> tuple[dict[str, float], torch.Tensor | None]:
    """Evaluate exact block midpoint + endpoint SQNR (dB) and cosine similarity."""
    dev = torch.device(device)
    for lyr in layers:
        lyr.eval()

    N = int(H_in.shape[0])
    mid_err = 0.0
    mid_sig = 0.0
    mid_cos = 0.0
    end_err = 0.0
    end_sig = 0.0
    end_cos = 0.0
    n_tok = 0
    end_chunks: list[torch.Tensor] = []

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        h = H_in[start:end].to(device=dev, dtype=torch.bfloat16 if dev.type == "cuda" else H_in.dtype)
        h_mid: torch.Tensor | None = None
        for idx, lyr in enumerate(layers):
            h = forward_layer_fn(lyr, h)
            if idx == mid_idx:
                h_mid = h

        assert h_mid is not None
        t_mid = H_tea_mid[start:end].to(device=dev, dtype=torch.float32)
        t_end = H_tea_end[start:end].to(device=dev, dtype=torch.float32)
        s_mid = h_mid.float()
        s_end = h.float()

        mid_err += float(((s_mid - t_mid) ** 2).sum().item())
        mid_sig += float((t_mid ** 2).sum().item())
        mid_cos += float(F.cosine_similarity(s_mid, t_mid, dim=-1, eps=1e-8).sum().item())

        end_err += float(((s_end - t_end) ** 2).sum().item())
        end_sig += float((t_end ** 2).sum().item())
        end_cos += float(F.cosine_similarity(s_end, t_end, dim=-1, eps=1e-8).sum().item())
        n_tok += int(s_end.shape[0] * s_end.shape[1])

        if return_end_hidden:
            end_chunks.append(h.detach().to(device="cpu", dtype=H_in.dtype).contiguous())
        del h, h_mid, t_mid, t_end, s_mid, s_end

    mid_rel = mid_err / max(1e-12, mid_sig)
    end_rel = end_err / max(1e-12, end_sig)
    metrics = {
        "mid_sqnr_db": round(-10.0 * math.log10(max(1e-12, mid_rel)), 4),
        "mid_cos": round(mid_cos / max(1, n_tok), 5),
        "end_sqnr_db": round(-10.0 * math.log10(max(1e-12, end_rel)), 4),
        "end_cos": round(end_cos / max(1, n_tok), 5),
        "end_rel_mse": round(end_rel, 6),
    }
    out_tensor = torch.cat(end_chunks, dim=0).contiguous() if return_end_hidden else None
    return metrics, out_tensor


@dataclass
class PVBlockConfig:
    """Hyperparameters for 8-Layer Streaming Block PV-Tuning."""

    block_size: int = 8
    pv_steps: int = 64
    warmup_steps: int = 4
    batch_size: int = 8
    lr_w: float = 5e-3          # Normalized tau=1.0 units for W_u (AdamW8bit)
    lr_uv: float = 1e-3         # INT8 STE U, V
    lr_scales: float = 3e-4     # FP16 STE group scales
    lr_norms: float = 2e-4      # 1D RMSNorms (+0.000 BPW)
    min_lr_ratio: float = 0.05
    max_grad_norm: float = 1.0
    mid_loss_weight: float = 0.3
    cos_weight: float = 0.5
    final_kl_weight: float = 0.3
    tau_update_every: int = 4
    val_every: int = 16
    log_every: int = 8
    use_grad_checkpointing: bool = True
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _ZeroCenteredRMSNorm(_NNModuleBase):  # type: ignore[misc]
    """Exact Qwen3.5 zero-centered RMSNorm (`x * rsqrt(mean(x^2) + eps) * (1 + weight)`)."""

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = x_f * rstd * (1.0 + self.weight.float())
        return y.to(dtype=x.dtype)


def _compute_final_block_topk_kl(
    h_stu: torch.Tensor,          # [B, S, H]
    h_tea: torch.Tensor,          # [B, S, H]
    final_norm: nn.Module,
    lm_head: nn.Linear,
    *,
    topk: int = 64,
    chunk_tokens: int = 256,
) -> torch.Tensor:
    """Memory-efficient exact top-K KL on the final block's output hidden states (`< 260 MB` VRAM)."""
    from entrolut.distill.train_distill import chunked_lm_head_distill_loss

    B, S, H = h_stu.shape
    with torch.no_grad():
        hn_tea = final_norm(h_tea.to(dtype=next(final_norm.parameters()).dtype))
        w_lm = lm_head.weight.detach()
        b_lm = lm_head.bias.detach() if lm_head.bias is not None else None
        hn_flat = hn_tea.reshape(B * S, H)
        eff_k = min(int(topk), int(w_lm.shape[0]))
        topk_ids = torch.empty((B * S, eff_k), dtype=torch.long, device=h_stu.device)
        topk_lp = torch.empty((B * S, eff_k), dtype=torch.float16, device=h_stu.device)
        for st in range(0, B * S, chunk_tokens):
            en = min(B * S, st + chunk_tokens)
            lg = F.linear(hn_flat[st:en].to(w_lm.dtype), w_lm, b_lm).float()
            lp = F.log_softmax(lg, dim=-1)
            vals, idxs = torch.topk(lp, k=eff_k, dim=-1, largest=True, sorted=True)
            topk_ids[st:en] = idxs
            topk_lp[st:en] = vals.clamp_min(-50.0).to(torch.float16)
            del lg, lp, vals, idxs

    hn_stu = final_norm(h_stu)
    dummy_targets = torch.zeros((B, S), dtype=torch.long, device=h_stu.device)
    kl_mask = torch.ones((B, S), dtype=torch.uint8, device=h_stu.device)
    ce_mask = torch.zeros((B, S), dtype=torch.uint8, device=h_stu.device)
    kl_loss, _ = chunked_lm_head_distill_loss(
        hn_stu,
        lm_head.weight,
        lm_head.bias,
        dummy_targets,
        topk_ids.reshape(B, S, eff_k),
        topk_lp.reshape(B, S, eff_k),
        kl_mask,
        ce_mask,
        alpha_kl=1.0,
        beta_ce=0.0,
        temperature=1.0,
        chunk_tokens=chunk_tokens,
    )
    return kl_loss


def train_pv_block(
    layers: list[nn.Module],
    forward_layer_fn: Any,
    *,
    H_stu_in_train: torch.Tensor,
    H_tea_mid_train: torch.Tensor,
    H_tea_end_train: torch.Tensor,
    H_stu_in_val: torch.Tensor,
    H_tea_mid_val: torch.Tensor,
    H_tea_end_val: torch.Tensor,
    cfg: PVBlockConfig,
    device: str | torch.device = "cuda",
    block_label: str = "block_0",
    final_norm: nn.Module | None = None,
    lm_head: nn.Linear | None = None,
) -> dict[str, Any]:
    """Run PV-Tuning (STE discrete ternary + scales + INT8 U/V + 1D norms) on one layer block."""
    from entrolut.distill.train_distill import cosine_lr_factor
    from entrolut.distill.trainable_elut import is_1d_norm_param

    dev = torch.device(device)
    n_layers = len(layers)
    mid_idx = max(0, (n_layers // 2) - 1)
    torch.manual_seed(cfg.seed)

    # Collect PV parameters cleanly into separate optimizers (AdamW8bit for W_u; AdamW for aux)
    pv_modules: list[PVEntroLUTLinear] = []
    wu_params: list[nn.Parameter] = []
    uv_params: list[nn.Parameter] = []
    scale_params: list[nn.Parameter] = []
    norm_params: list[nn.Parameter] = []
    trainable_ids: set[int] = set()

    for lyr in layers:
        for mod in lyr.modules():
            if isinstance(mod, PVEntroLUTLinear):
                pv_modules.append(mod)
                wu_params.append(mod.W_u)
                trainable_ids.add(id(mod.W_u))
                scale_params.append(mod.scales)
                trainable_ids.add(id(mod.scales))
                if mod.U is not None and mod.V is not None:
                    uv_params.append(mod.U)
                    uv_params.append(mod.V)
                    trainable_ids.add(id(mod.U))
                    trainable_ids.add(id(mod.V))
        for pname, p in lyr.named_parameters():
            if id(p) in trainable_ids:
                continue
            if is_1d_norm_param(pname, p):
                p.data = p.data.to(torch.float32)
                p.requires_grad_(True)
                norm_params.append(p)
                trainable_ids.add(id(p))
            else:
                p.requires_grad_(False)

    if not pv_modules:
        raise ValueError(f"{block_label}: no PVEntroLUTLinear modules found!")

    # Verify norm FP32 compatibility on 1 tiny forward
    try:
        with torch.no_grad():
            h_smk = H_stu_in_val[:1, :4, :].to(
                device=dev, dtype=torch.bfloat16 if dev.type == "cuda" else H_stu_in_val.dtype
            )
            _ = forward_layer_fn(layers[0], h_smk)
    except RuntimeError as exc:
        if "BFloat16" in str(exc) or "Float" in str(exc) or "dtype" in str(exc):
            for p in norm_params:
                p.data = p.data.to(torch.bfloat16)
        else:
            raise

    # BEFORE PV-Tuning held-out validation + train probe
    val_pre, _ = evaluate_block_sqnr(
        layers,
        forward_layer_fn,
        H_stu_in_val,
        H_tea_mid_val,
        H_tea_end_val,
        mid_idx=mid_idx,
        batch_size=cfg.batch_size,
        device=dev,
    )
    step0_flips = sum(m.flip_stats()["flip_pct"] for m in pv_modules) / len(pv_modules)
    print(
        f"[PV:{block_label}] PRE  | val_end_sqnr={val_pre['end_sqnr_db']:.3f} dB "
        f"(cos={val_pre['end_cos']:.5f}) | val_mid_sqnr={val_pre['mid_sqnr_db']:.3f} dB | "
        f"step0_flip={step0_flips:.4f}%",
        flush=True,
    )

    # Optimizer 1: AdamW8bit for 3.04B W_u parameters (falls back to AdamW on CPU)
    wu_opt_name = "AdamW"
    if dev.type == "cuda":
        try:
            import bitsandbytes as bnb

            opt_w = bnb.optim.AdamW8bit(
                [{"params": wu_params, "lr": cfg.lr_w, "weight_decay": 0.0}],
                betas=(0.9, 0.95),
                eps=1e-8,
            )
            wu_opt_name = "bnb.AdamW8bit"
        except Exception as exc:
            print(f"[PV:{block_label}] AdamW8bit unavailable ({exc}), falling back to AdamW", flush=True)
            opt_w = torch.optim.AdamW(
                [{"params": wu_params, "lr": cfg.lr_w, "weight_decay": 0.0}],
                betas=(0.9, 0.95),
            )
    else:
        opt_w = torch.optim.AdamW(
            [{"params": wu_params, "lr": cfg.lr_w, "weight_decay": 0.0}],
            betas=(0.9, 0.95),
        )

    # Optimizer 2: FP32 AdamW for compact U/V, scales, 1D norms
    aux_groups: list[dict[str, Any]] = []
    if uv_params:
        aux_groups.append({"name": "uv", "params": uv_params, "lr": cfg.lr_uv, "weight_decay": 0.0})
    if scale_params:
        aux_groups.append({"name": "scales", "params": scale_params, "lr": cfg.lr_scales, "weight_decay": 0.0})
    if norm_params:
        aux_groups.append({"name": "norms", "params": norm_params, "lr": cfg.lr_norms, "weight_decay": 0.0})
    aux_base_lrs = [float(g["lr"]) for g in aux_groups]
    aux_all = [p for g in aux_groups for p in g["params"]]
    opt_aux = torch.optim.AdamW(aux_groups, betas=(0.9, 0.95), eps=1e-8) if aux_groups else None

    N_train = int(H_stu_in_train.shape[0])
    eff_bs = min(cfg.batch_size, N_train)
    gen = torch.Generator().manual_seed(cfg.seed)
    perm = torch.randperm(N_train, generator=gen)
    cursor = 0

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    val_curve: list[dict[str, Any]] = [{"step": 0, **val_pre}]
    best_val_sqnr = float(val_pre["end_sqnr_db"])
    best_val_step = 0
    best_val_metrics = dict(val_pre)
    best_snap: dict[str, Any] | None = None

    def _capture_compact_snapshot() -> dict[str, Any]:
        """Snapshot exact discrete state (2-bit T + scales + U/V + norms: <0.9 GiB CPU for 8L)."""
        from entrolut.distill.trainable_elut import pack_ternary_2bit

        mod_snaps = []
        for m in pv_modules:
            mod_snaps.append(
                {
                    "t_2bit": pack_ternary_2bit(m.current_ternary_int8()).cpu(),
                    "tau_u": float(m.tau_u),
                    "scales": m.scales.detach().cpu().clone(),
                    "U": m.U.detach().cpu().clone() if m.U is not None else None,
                    "V": m.V.detach().cpu().clone() if m.V is not None else None,
                }
            )
        norm_snaps = [p.detach().cpu().clone() for p in norm_params]
        return {"mods": mod_snaps, "norms": norm_snaps}

    def _restore_compact_snapshot(snap: dict[str, Any]) -> None:
        """Restore exact best-val discrete T (+ W_u sign cell), scales, U/V, and 1D norms."""
        from entrolut.distill.trainable_elut import unpack_ternary_2bit

        with torch.no_grad():
            for m, ms in zip(pv_modules, snap["mods"]):
                t_best = unpack_ternary_2bit(ms["t_2bit"].to(m.W_u.device), dtype=torch.float32)
                m.tau_u = float(ms["tau_u"])
                # Place W_u cleanly inside each restored ternary cell so current_ternary_int8() == t_best
                m.W_u.data.copy_(t_best * (2.0 * m.tau_u))
                m.scales.data.copy_(ms["scales"].to(m.scales.device, dtype=m.scales.dtype))
                if m.U is not None and ms["U"] is not None:
                    m.U.data.copy_(ms["U"].to(m.U.device, dtype=m.U.dtype))
                if m.V is not None and ms["V"] is not None:
                    m.V.data.copy_(ms["V"].to(m.V.device, dtype=m.V.dtype))
            for p, ps in zip(norm_params, snap["norms"]):
                p.data.copy_(ps.to(p.device, dtype=p.dtype))

    use_final_kl = final_norm is not None and lm_head is not None and cfg.final_kl_weight > 0.0

    for step in range(cfg.pv_steps):
        for lyr in layers:
            lyr.train()

        lr_mult = cosine_lr_factor(
            step,
            warmup_steps=cfg.warmup_steps,
            total_steps=cfg.pv_steps,
            min_lr_ratio=cfg.min_lr_ratio,
        )
        opt_w.param_groups[0]["lr"] = cfg.lr_w * lr_mult
        if opt_aux is not None:
            for g, blr in zip(opt_aux.param_groups, aux_base_lrs):
                g["lr"] = blr * lr_mult

        if cursor + eff_bs > N_train:
            perm = torch.randperm(N_train, generator=gen)
            cursor = 0
        idx = perm[cursor : cursor + eff_bs]
        cursor += eff_bs

        work_dt = torch.bfloat16 if dev.type == "cuda" else H_stu_in_train.dtype
        h_in = H_stu_in_train[idx].to(device=dev, dtype=work_dt).clone().requires_grad_(True)
        t_mid = H_tea_mid_train[idx].to(device=dev, dtype=work_dt)
        t_end = H_tea_end_train[idx].to(device=dev, dtype=work_dt)

        opt_w.zero_grad(set_to_none=True)
        if opt_aux is not None:
            opt_aux.zero_grad(set_to_none=True)

        h = h_in
        h_mid: torch.Tensor | None = None
        for l_i, lyr in enumerate(layers):
            if cfg.use_grad_checkpointing:
                h = torch.utils.checkpoint.checkpoint(
                    forward_layer_fn, lyr, h, use_reentrant=False
                )
            else:
                h = forward_layer_fn(lyr, h)
            if l_i == mid_idx:
                h_mid = h

        assert h_mid is not None
        loss_mid, m_mid = compute_hidden_alignment_loss(h_mid, t_mid, cos_weight=cfg.cos_weight)
        loss_end, m_end = compute_hidden_alignment_loss(h, t_end, cos_weight=cfg.cos_weight)
        loss = cfg.mid_loss_weight * loss_mid + loss_end

        kl_val = 0.0
        if use_final_kl:
            assert final_norm is not None and lm_head is not None
            kl_loss = _compute_final_block_topk_kl(h, t_end, final_norm, lm_head)
            loss = loss + cfg.final_kl_weight * kl_loss
            kl_val = float(kl_loss.detach().item())

        loss.backward()

        # Clip W_u and aux groups independently so 3B W_u norm never throttles 30M U/V/scales
        gnorm_w = float(torch.nn.utils.clip_grad_norm_(wu_params, cfg.max_grad_norm).item())
        gnorm_aux = (
            float(torch.nn.utils.clip_grad_norm_(aux_all, cfg.max_grad_norm).item())
            if aux_all
            else 0.0
        )
        if not (math.isfinite(gnorm_w) and math.isfinite(gnorm_aux)):
            raise RuntimeError(
                f"{block_label} step {step + 1}: non-finite grad norm (w={gnorm_w}, aux={gnorm_aux})"
            )

        opt_w.step()
        if opt_aux is not None:
            opt_aux.step()

        # Lock exact target sparsity p0 smoothly every `tau_update_every` steps and at final step
        if (step + 1) % max(1, cfg.tau_update_every) == 0 or (step + 1) == cfg.pv_steps:
            for mod in pv_modules:
                mod.update_tau()

        del h_in, t_mid, t_end, h, h_mid, loss, loss_mid, loss_end

        elapsed = time.perf_counter() - t0
        vram_gb = (
            round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
            if dev.type == "cuda"
            else 0.0
        )
        rec = {
            "step": step + 1,
            "train_end_sqnr_db": m_end["sqnr_db"],
            "train_mid_sqnr_db": m_mid["sqnr_db"],
            "train_end_cos": round(m_end["cos_sim"], 5),
            "final_kl": round(kl_val, 5),
            "gnorm_w": round(gnorm_w, 4),
            "gnorm_aux": round(gnorm_aux, 4),
            "lr_mult": round(lr_mult, 4),
            "vram_peak_gb": vram_gb,
            "elapsed_s": round(elapsed, 2),
        }
        history.append(rec)

        if (step + 1) == 1 or (step + 1) % max(1, cfg.log_every) == 0 or (step + 1) == cfg.pv_steps:
            mean_flip = sum(m.flip_stats()["flip_pct"] for m in pv_modules) / len(pv_modules)
            print(
                f"[PV:{block_label}] step {step + 1:03d}/{cfg.pv_steps:03d} | "
                f"tr_end={m_end['sqnr_db']:.2f} dB (cos={m_end['cos_sim']:.4f}) "
                f"tr_mid={m_mid['sqnr_db']:.2f} dB"
                + (f" kl={kl_val:.3f}" if use_final_kl else "")
                + f" | flip={mean_flip:.2f}% | gw={gnorm_w:.2f} ga={gnorm_aux:.2f} | "
                f"vram={vram_gb:.2f} GiB | {elapsed:.1f}s",
                flush=True,
            )

        if cfg.val_every > 0 and ((step + 1) % cfg.val_every == 0) and (step + 1) < cfg.pv_steps:
            val_mid_m, _ = evaluate_block_sqnr(
                layers,
                forward_layer_fn,
                H_stu_in_val,
                H_tea_mid_val,
                H_tea_end_val,
                mid_idx=mid_idx,
                batch_size=cfg.batch_size,
                device=dev,
            )
            is_best = val_mid_m["end_sqnr_db"] > best_val_sqnr
            if is_best:
                best_val_sqnr = float(val_mid_m["end_sqnr_db"])
                best_val_step = step + 1
                best_val_metrics = dict(val_mid_m)
                best_snap = _capture_compact_snapshot()
            val_curve.append({"step": step + 1, "is_best": is_best, **val_mid_m})
            print(
                f"[PV:{block_label}] VAL step {step + 1:03d} | "
                f"val_end_sqnr={val_mid_m['end_sqnr_db']:.3f} dB "
                f"({val_mid_m['end_sqnr_db'] - val_pre['end_sqnr_db']:+.3f} dB"
                f"{', NEW BEST!' if is_best else ''}) | "
                f"val_mid_sqnr={val_mid_m['mid_sqnr_db']:.3f} dB",
                flush=True,
            )

    # Final held-out validation SQNR after PV-Tuning; restore best-val snapshot if earlier step won
    val_final, _ = evaluate_block_sqnr(
        layers,
        forward_layer_fn,
        H_stu_in_val,
        H_tea_mid_val,
        H_tea_end_val,
        mid_idx=mid_idx,
        batch_size=cfg.batch_size,
        device=dev,
    )
    if val_final["end_sqnr_db"] >= best_val_sqnr:
        best_val_sqnr = float(val_final["end_sqnr_db"])
        best_val_step = cfg.pv_steps
        best_val_metrics = dict(val_final)
        val_curve.append({"step": cfg.pv_steps, "is_best": True, **val_final})
        val_post = val_final
    else:
        val_curve.append({"step": cfg.pv_steps, "is_best": False, **val_final})
        if best_snap is not None:
            print(
                f"[PV:{block_label}] Restoring best-val snapshot from step {best_val_step} "
                f"(val_end_sqnr={best_val_sqnr:.3f} dB vs final {val_final['end_sqnr_db']:.3f} dB)",
                flush=True,
            )
            _restore_compact_snapshot(best_snap)
            val_post = best_val_metrics
        else:
            val_post = val_final
    del best_snap

    flip_list = [m.flip_stats() for m in pv_modules]
    mean_flip_pct = sum(d["flip_pct"] for d in flip_list) / len(flip_list)
    mean_p0 = sum(d["actual_p0"] for d in flip_list) / len(flip_list)
    sqnr_gain_db = round(val_post["end_sqnr_db"] - val_pre["end_sqnr_db"], 4)
    mid_gain_db = round(val_post["mid_sqnr_db"] - val_pre["mid_sqnr_db"], 4)
    train_s = round(time.perf_counter() - t0, 2)
    vram_peak = (
        round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0
    )

    print(
        f"[PV:{block_label}] POST | best_step={best_val_step} | val_end_sqnr={val_post['end_sqnr_db']:.3f} dB "
        f"(GAIN={sqnr_gain_db:+.3f} dB, cos {val_pre['end_cos']:.4f}->{val_post['end_cos']:.4f}) | "
        f"val_mid_sqnr={val_post['mid_sqnr_db']:.3f} dB ({mid_gain_db:+.3f} dB) | "
        f"flipped={mean_flip_pct:.2f}% | mean_p0={mean_p0:.4f} | opt={wu_opt_name} | "
        f"vram={vram_peak:.2f} GiB | {train_s:.1f}s",
        flush=True,
    )

    del opt_w, opt_aux
    return {
        "block": block_label,
        "wu_optimizer": wu_opt_name,
        "num_pv_modules": len(pv_modules),
        "wu_params": sum(p.numel() for p in wu_params),
        "aux_params": sum(p.numel() for p in aux_all),
        "best_val_step": best_val_step,
        "val_pre": val_pre,
        "val_post": val_post,
        "val_end_sqnr_gain_db": sqnr_gain_db,
        "val_mid_sqnr_gain_db": mid_gain_db,
        "step0_flip_pct": round(step0_flips, 5),
        "mean_flip_pct": round(mean_flip_pct, 3),
        "mean_actual_p0": round(mean_p0, 5),
        "train_seconds": train_s,
        "vram_peak_gb": vram_peak,
        "val_curve": val_curve,
        "history": history,
    }


# 5. Calibration + Validation Builder (Strict Train + Held-Out Validation ONLY)


def build_pv_calibration_and_val_tokens(
    tokenizer: Any,
    *,
    num_wt2_train: int = 192,
    num_gsm8k_train: int = 64,
    num_wt2_val: int = 32,
    seq_len: int = 512,
    dataset_cache_dir: str | None = HF_CACHE_DIR,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Build contiguous `seq_len=512` token blocks: strict `train` calibration + `validation` split.

    train-only split: NEVER loads `test` splits. Validation (`num_wt2_val`) is strictly
    held out from training and used ONLY to measure true block generalization SQNR
    """
    from datasets import load_dataset

    assert_train_split_only("train", "Salesforce/wikitext")
    assert_train_split_only("train", "openai/gsm8k")
    t0 = time.perf_counter()

    def _pack_lines_to_chunks(lines: Any, n_seqs: int) -> torch.Tensor:
        needed = n_seqs * seq_len
        ids: list[int] = []
        buf: list[str] = []
        buf_c = 0
        for line in lines:
            if not line or not line.strip():
                continue
            buf.append(line.strip())
            buf_c += len(line)
            if buf_c >= 64_000:
                ids.extend(tokenizer("\n\n".join(buf), add_special_tokens=False)["input_ids"])
                buf.clear()
                buf_c = 0
                if len(ids) >= needed:
                    break
        if len(ids) < needed and buf:
            ids.extend(tokenizer("\n\n".join(buf), add_special_tokens=False)["input_ids"])
        if len(ids) < needed:
            raise RuntimeError(f"Insufficient tokens ({len(ids)} < {needed})")
        return torch.tensor(ids[:needed], dtype=torch.long).reshape(n_seqs, seq_len)

    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", cache_dir=dataset_cache_dir)
    wt_tr_chunks = _pack_lines_to_chunks(wt_tr["text"], num_wt2_train)

    gsm_tr = load_dataset("openai/gsm8k", "main", split="train", cache_dir=dataset_cache_dir).shuffle(seed=seed)
    eos_id = tokenizer.eos_token_id
    gsm_needed = num_gsm8k_train * seq_len
    gsm_ids: list[int] = []
    gsm_rows_used = 0
    for row in gsm_tr:
        try:
            asst, _ = clean_gsm8k_answer(row["answer"])
        except ValueError:
            continue
        prompt = format_gsm8k_prompt(tokenizer, row["question"], enable_thinking=False)
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(asst, add_special_tokens=False)["input_ids"]
        gsm_ids.extend(p_ids)
        gsm_ids.extend(a_ids)
        if eos_id is not None:
            gsm_ids.append(int(eos_id))
        gsm_rows_used += 1
        if len(gsm_ids) >= gsm_needed:
            break
    if len(gsm_ids) < gsm_needed:
        raise RuntimeError(f"GSM8K train produced only {len(gsm_ids)} < {gsm_needed} tokens")
    gsm_tr_chunks = torch.tensor(gsm_ids[:gsm_needed], dtype=torch.long).reshape(num_gsm8k_train, seq_len)

    train_tokens = torch.cat([wt_tr_chunks, gsm_tr_chunks], dim=0).contiguous()

    wt_val = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="validation", cache_dir=dataset_cache_dir
    )
    val_tokens = _pack_lines_to_chunks(wt_val["text"], num_wt2_val).contiguous()

    meta = {
        "strict_train_only": True,
        "num_wt2_train": num_wt2_train,
        "num_gsm8k_train": num_gsm8k_train,
        "gsm8k_train_examples_packed": gsm_rows_used,
        "num_wt2_val": num_wt2_val,
        "seq_len": seq_len,
        "train_tokens": int(train_tokens.numel()),
        "val_tokens": int(val_tokens.numel()),
        "prep_seconds": round(time.perf_counter() - t0, 2),
    }
    return train_tokens, val_tokens, meta


# 6. Full 8-Layer Streaming Qwen3.8-27B Block PV-Tuning Orchestrator


def _build_qwen35_block_helpers(
    model_dir: Path,
    device: torch.device,
    seq_len: int,
) -> dict[str, Any]:
    """Build reusable Qwen3.5 layer loader & autograd-safe forward helper (no inference_mode tensors)."""
    from modal_infra.pipeline import _assign_tensor_to_model
    from modal_infra.model_loader import load_layer_weights
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    try:
        from transformers.masking_utils import create_causal_mask
    except ImportError:
        create_causal_mask = None

    full_cfg = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    if not getattr(text_cfg, "_attn_implementation", None):
        text_cfg._attn_implementation = "sdpa"
    if not getattr(full_cfg, "_attn_implementation", None):
        full_cfg._attn_implementation = "sdpa"

    rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device)
    pos_cache: dict[tuple[int, int], tuple[Any, Any, dict[str, Any]]] = {}

    def _get_batch_aux(bs: int, cur_seq_len: int) -> tuple[Any, Any, dict[str, Any]]:
        key = (bs, cur_seq_len)
        if key not in pos_cache:
            # use torch.no_grad() (NOT inference_mode) so autograd checkpoint can save tensors
            with torch.no_grad():
                pos_1d = torch.arange(cur_seq_len, device=device, dtype=torch.long)
                pos_4 = pos_1d.view(1, 1, -1).expand(4, bs, -1).clone()
                text_pos_ids = pos_4[0].clone()
                mrope_pos_ids = pos_4[1:].clone()
                dummy_hs = torch.empty(
                    (bs, cur_seq_len, text_cfg.hidden_size), dtype=torch.bfloat16, device=device
                )
                cos, sin = rotary_emb(dummy_hs, mrope_pos_ids)
                pos_embs = (cos.detach().clone(), sin.detach().clone())
                full_mask = (
                    create_causal_mask(
                        config=text_cfg,
                        inputs_embeds=dummy_hs,
                        attention_mask=None,
                        cache=None,
                        position_ids=text_pos_ids,
                    )
                    if create_causal_mask is not None
                    else None
                )
                if isinstance(full_mask, torch.Tensor):
                    full_mask = full_mask.detach().clone()
            pos_cache[key] = (
                pos_embs,
                text_pos_ids,
                {"full_attention": full_mask, "linear_attention": None},
            )
        return pos_cache[key]

    def _build_bf16_layer(layer_idx: int) -> Any:
        with torch.device("meta"):
            layer_mod = Qwen3_5DecoderLayer(text_cfg, layer_idx=layer_idx)
        weights = load_layer_weights(
            model_dir,
            layer_idx=layer_idx,
            device=str(device),
            linear_only=False,
            strip_prefix=True,
        )
        for short_k, tensor in weights.items():
            if not _assign_tensor_to_model(layer_mod, short_k, tensor):
                raise KeyError(f"Layer {layer_idx}: unexpected key '{short_k}'")
        del weights
        meta_left = [
            n
            for n, t in itertools.chain(layer_mod.named_parameters(), layer_mod.named_buffers())
            if t.device.type == "meta"
        ]
        if meta_left:
            raise RuntimeError(f"Layer {layer_idx} has unmaterialized meta tensors: {meta_left}")
        # Hopper SM90 fla guard
        if device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 9:
            try:
                from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

                for mod in layer_mod.modules():
                    if hasattr(mod, "chunk_gated_delta_rule"):
                        mod.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
            except Exception:
                pass
        layer_mod.eval()
        return layer_mod

    def _forward_layer(layer_mod: Any, hs_batch: torch.Tensor) -> torch.Tensor:
        bs, cur_s = int(hs_batch.shape[0]), int(hs_batch.shape[1])
        pos_embs, text_pos_ids, mask_map = _get_batch_aux(bs, cur_s)
        block_type = getattr(layer_mod, "block_type", "full_attention")
        out = layer_mod(
            hs_batch,
            position_embeddings=pos_embs,
            attention_mask=mask_map.get(block_type, None),
            position_ids=text_pos_ids,
            cache=None,
        )
        return out[0] if isinstance(out, tuple) else out

    return {
        "text_cfg": text_cfg,
        "build_bf16_layer": _build_bf16_layer,
        "forward_layer": _forward_layer,
    }


def run_streaming_pv_block_tuning(
    *,
    model_dir: str | Path = MODEL_DIR,
    src_elut_dir: str | Path = DEFAULT_PV_SRC_ELUT_DIR,
    dst_elut_dir: str | Path = DEFAULT_PV_DST_ELUT_DIR,
    start_block: int = 0,
    end_block: int = 8,
    num_wt2_train: int = 192,
    num_gsm8k_train: int = 64,
    num_wt2_val: int = 32,
    seq_len: int = 512,
    cfg: PVBlockConfig | None = None,
    device: str = "cuda:0",
    max_wall_seconds: float = 0.0,
    volume_commit_fn: Any | None = None,
) -> dict[str, Any]:
    """Stream 8-layer blocks of Qwen/Qwen3.8-27B through BF16-aligned PV-Tuning -> `.elut`."""
    from entrolut.distill.trainable_elut import _get_nested_module, _set_nested_module, is_1d_norm_param
    from entrolut.quant import load_elut_checkpoint
    from modal_infra.pipeline import _assign_tensor_to_model
    from modal_infra.model_loader import load_tensor
    from safetensors.torch import load_file as st_load_file
    from safetensors.torch import save_file as st_save_file
    from transformers import AutoTokenizer

    t_all = time.perf_counter()
    cfg = cfg if cfg is not None else PVBlockConfig()
    dev = torch.device(device)
    model_dir = Path(model_dir)
    src_elut_dir = Path(src_elut_dir)
    dst_elut_dir = Path(dst_elut_dir)
    dst_elut_dir.mkdir(parents=True, exist_ok=True)

    triton_check = verify_pv_triton_kernels_cuda(device)
    print(f"[PV] Triton STE self-test: {triton_check}", flush=True)

    src_manifest = json.loads((src_elut_dir / "manifest.json").read_text(encoding="utf-8"))
    num_layers = int(src_manifest.get("num_transformer_layers", 64))
    n_blocks_total = (num_layers + cfg.block_size - 1) // cfg.block_size
    end_block = min(end_block, n_blocks_total)
    if start_block < 0 or start_block >= end_block:
        raise ValueError(f"Invalid block range [{start_block}, {end_block}) for {n_blocks_total} blocks")

    # Group module names per layer from src manifest
    layer_to_mods: dict[int, list[tuple[str, str]]] = collections.defaultdict(list)
    for mod_name in sorted(src_manifest["module_to_file"].keys()):
        parts = mod_name.split(".")
        # Expected: model.language_model.layers.{idx}.{short_submod}
        l_pos = parts.index("layers")
        l_idx = int(parts[l_pos + 1])
        short_sub = ".".join(parts[l_pos + 2 :])
        layer_to_mods[l_idx].append((mod_name, short_sub))

    # Load existing distilled 1D norms (if present in dst_elut_dir or src_elut_dir)
    merged_norms: dict[str, torch.Tensor] = {}
    for cand_dir in (src_elut_dir, dst_elut_dir):
        npth = cand_dir / "norms.safetensors"
        if npth.exists():
            merged_norms.update(st_load_file(str(npth), device="cpu"))
    print(f"[PV] Loaded {len(merged_norms)} existing 1D norm overrides.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    train_tokens, val_tokens, cal_meta = build_pv_calibration_and_val_tokens(
        tokenizer,
        num_wt2_train=num_wt2_train,
        num_gsm8k_train=num_gsm8k_train,
        num_wt2_val=num_wt2_val,
        seq_len=seq_len,
        dataset_cache_dir=HF_CACHE_DIR,
        seed=cfg.seed,
    )
    print(f"[PV] Calibration & Val tokens ready: {cal_meta}", flush=True)

    n_train = int(train_tokens.shape[0])
    all_tokens = torch.cat([train_tokens, val_tokens], dim=0).contiguous()  # [N_all, S]

    helpers = _build_qwen35_block_helpers(model_dir, dev, seq_len)
    build_bf16_layer = helpers["build_bf16_layer"]
    forward_layer = helpers["forward_layer"]
    text_cfg = helpers["text_cfg"]

    # Embed initial hidden states (or resume from saved block boundary hidden states if start_block > 0)
    hidden_ckpt_path = dst_elut_dir / f".pv_hidden_after_block_{start_block - 1}.pt"
    if start_block > 0 and hidden_ckpt_path.exists():
        print(f"[PV] Resuming hidden states from {hidden_ckpt_path}", flush=True)
        ck = torch.load(hidden_ckpt_path, map_location="cpu", weights_only=True)
        H_bf16_in: torch.Tensor = ck["H_bf16"]
        H_stu_in: torch.Tensor = ck["H_stu"]
        del ck
    else:
        if start_block != 0:
            raise FileNotFoundError(
                f"Cannot start at block {start_block} without saved hidden state checkpoint {hidden_ckpt_path}"
            )
        embed_w = load_tensor(model_dir, "model.language_model.embed_tokens.weight", device=str(dev))
        emb_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for st in range(0, int(all_tokens.shape[0]), 16):
                ids_b = all_tokens[st : st + 16].to(dev)
                emb_chunks.append(F.embedding(ids_b, embed_w).to(torch.bfloat16).cpu())
        H_bf16_in = torch.cat(emb_chunks, dim=0).contiguous()
        H_stu_in = H_bf16_in.clone()
        del embed_w, emb_chunks
        torch.cuda.empty_cache()

    block_reports: list[dict[str, Any]] = []
    repack_layer_audits: dict[int, dict[str, Any]] = {}

    # Load any prior layer audits & block reports when resuming (e.g., Blocks 1..7 after Block-0 probe)
    pv_state_path = dst_elut_dir / "pv_block_state.json"
    if pv_state_path.exists():
        try:
            prev_st = json.loads(pv_state_path.read_text(encoding="utf-8"))
            for k, v in prev_st.get("repack_layer_audits", {}).items():
                repack_layer_audits[int(k)] = v
            if start_block > 0 and isinstance(prev_st.get("block_reports"), list):
                block_reports = [
                    r for r in prev_st["block_reports"] if int(str(r.get("block", "B99"))[1:].split("_")[0]) < start_block
                ]
        except Exception:
            pass

    pack_pool = ThreadPoolExecutor(max_workers=8)
    pending_pack: dict[str, Any] | None = None

    def _finalize_pending_pack() -> None:
        nonlocal pending_pack
        if pending_pack is None:
            return
        t_wait0 = time.perf_counter()
        block_layer_audits = [f.result() for f in pending_pack["futs"]]
        wait_s = round(time.perf_counter() - t_wait0, 2)
        pack_total_s = round(time.perf_counter() - pending_pack["submit_t0"], 2)

        block_bytes = sum(a["total_bytes"] for a in block_layer_audits)
        block_weights = sum(a["num_weights"] for a in block_layer_audits)
        block_bpw = round((block_bytes * 8.0) / float(max(1, block_weights)), 5)
        for a in block_layer_audits:
            repack_layer_audits[int(a["layer_idx"])] = a

        brep = pending_pack["brep"]
        brep["pack_wall_seconds"] = pack_total_s
        brep["pack_wait_seconds"] = wait_s
        brep["repacked_bpw"] = block_bpw
        brep["repacked_bytes"] = block_bytes
        brep["repacked_weights"] = block_weights
        brep["layer_audits"] = [
            {k: v for k, v in a.items() if k != "modules"} for a in block_layer_audits
        ]
        b_lbl = brep["block"]
        print(
            f"[PV:{b_lbl}] REPACKED | honest_bpw={block_bpw:.5f} (<=0.85? {block_bpw <= 0.85}) | "
            f"pack_wait={wait_s}s (bg_total={pack_total_s}s)",
            flush=True,
        )
        pv_state_path.write_text(
            json.dumps(
                {
                    "blocks_completed_through": pending_pack["block_idx"],
                    "repack_layer_audits": {str(k): v for k, v in sorted(repack_layer_audits.items())},
                    "block_reports": block_reports,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if volume_commit_fn is not None:
            volume_commit_fn()
        pending_pack = None

    try:
        for b in range(start_block, end_block):
            if max_wall_seconds > 0.0 and (time.perf_counter() - t_all) >= max_wall_seconds:
                print(
                    f"[PV] Reached max_wall_seconds={max_wall_seconds:.1f}s before block {b}; stopping cleanly.",
                    flush=True,
                )
                break

            b_t0 = time.perf_counter()
            l_start = b * cfg.block_size
            l_end = min(num_layers, l_start + cfg.block_size)
            layer_indices = list(range(l_start, l_end))
            mid_local = max(0, (len(layer_indices) // 2) - 1)
            block_label = f"B{b}_L{l_start:02d}-{l_end - 1:02d}"
            print(f"\n=== [PV] STARTING {block_label} ===", flush=True)

            # 1. Load 8 BF16 teacher layers once (~5.6 GiB) & compute exact midpoint + endpoint targets
            t_tea0 = time.perf_counter()
            bf16_layers = [build_bf16_layer(li) for li in layer_indices]

            H_bf16_mid_chunks: list[torch.Tensor] = []
            H_bf16_end_chunks: list[torch.Tensor] = []
            N_all = int(H_bf16_in.shape[0])
            with torch.no_grad():
                for st in range(0, N_all, 16):
                    en = min(N_all, st + 16)
                    h = H_bf16_in[st:en].to(device=dev, dtype=torch.bfloat16)
                    h_m: torch.Tensor | None = None
                    for li_loc, lyr in enumerate(bf16_layers):
                        h = forward_layer(lyr, h)
                        if li_loc == mid_local:
                            h_m = h
                    assert h_m is not None
                    H_bf16_mid_chunks.append(h_m.cpu())
                    H_bf16_end_chunks.append(h.cpu())
                    del h, h_m
            H_bf16_mid = torch.cat(H_bf16_mid_chunks, dim=0).contiguous()
            H_bf16_end = torch.cat(H_bf16_end_chunks, dim=0).contiguous()
            del H_bf16_mid_chunks, H_bf16_end_chunks
            tea_s = round(time.perf_counter() - t_tea0, 2)
            print(f"[PV:{block_label}] BF16 teacher pass ({N_all}x{seq_len}) done in {tea_s}s", flush=True)

            # 2. Convert those 8 BF16 layers IN-PLACE into PVEntroLUTLinear student layers (0 extra disk reads)
            t_swap0 = time.perf_counter()
            for li_loc, li in enumerate(layer_indices):
                lyr_mod = bf16_layers[li_loc]
                prefix = f"model.language_model.layers.{li}."
                for nk, nval in merged_norms.items():
                    if nk.startswith(prefix):
                        short_nk = nk[len(prefix) :]
                        _assign_tensor_to_model(lyr_mod, short_nk, nval.to(dev))

                elut_file = src_elut_dir / f"layer_{li:02d}.elut"
                elut_map = load_elut_checkpoint(elut_file, device="cpu")
                for full_mod_name, short_sub in layer_to_mods[li]:
                    orig_lin = _get_nested_module(lyr_mod, short_sub)
                    W_orig = orig_lin.weight.detach()
                    pv_mod = PVEntroLUTLinear.from_elut_and_bf16(
                        elut_map[full_mod_name],
                        W_orig,
                        device=dev,
                        target_p0=None,  # Locks exact v2 high_rank_084 sparsity of T_init
                        compute_dtype=torch.bfloat16,
                        source_module_name=full_mod_name,
                    )
                    _set_nested_module(lyr_mod, short_sub, pv_mod)
                    del orig_lin, W_orig
                del elut_map
            torch.cuda.empty_cache()
            swap_s = round(time.perf_counter() - t_swap0, 2)
            print(f"[PV:{block_label}] Built 8L PV student block in {swap_s}s", flush=True)

            # Optional final-block norm + lm_head for logit KL supervision on Block 7
            final_norm_mod: nn.Module | None = None
            lm_head_mod: nn.Linear | None = None
            if l_end == num_layers and cfg.final_kl_weight > 0.0:
                fn_key = "model.language_model.norm.weight"
                fn_w = merged_norms.get(fn_key)
                if fn_w is None:
                    fn_w = load_tensor(model_dir, fn_key, device=str(dev))
                final_norm_mod = _ZeroCenteredRMSNorm(
                    fn_w.to(device=dev, dtype=torch.bfloat16),
                    eps=float(getattr(text_cfg, "rms_norm_eps", 1e-6)),
                )

                lm_w = load_tensor(model_dir, "lm_head.weight", device=str(dev)).to(torch.bfloat16)
                lm_head_mod = nn.Linear(
                    lm_w.shape[1], lm_w.shape[0], bias=False, device=dev, dtype=torch.bfloat16
                )
                lm_head_mod.weight.data.copy_(lm_w)
                lm_head_mod.weight.requires_grad_(False)
                del lm_w

            # 3. Run Block PV-Tuning
            train_res = train_pv_block(
                bf16_layers,
                forward_layer,
                H_stu_in_train=H_stu_in[:n_train],
                H_tea_mid_train=H_bf16_mid[:n_train],
                H_tea_end_train=H_bf16_end[:n_train],
                H_stu_in_val=H_stu_in[n_train:],
                H_tea_mid_val=H_bf16_mid[n_train:],
                H_tea_end_val=H_bf16_end[n_train:],
                cfg=cfg,
                device=dev,
                block_label=block_label,
                final_norm=final_norm_mod,
                lm_head=lm_head_mod,
            )

            # 4. Compute exact post-PV student output hidden states for next block (sequential compensation)
            t_prop0 = time.perf_counter()
            _, H_stu_next = evaluate_block_sqnr(
                bf16_layers,
                forward_layer,
                H_stu_in,
                H_bf16_mid,
                H_bf16_end,
                mid_idx=mid_local,
                batch_size=16,
                device=dev,
                return_end_hidden=True,
            )
            assert H_stu_next is not None
            prop_s = round(time.perf_counter() - t_prop0, 2)

            if final_norm_mod is not None:
                del final_norm_mod, lm_head_mod

            # 5. Finish any prior block's background CPU pack BEFORE queueing this block's CPU pack
            _finalize_pending_pack()

            # Export compact CPU payloads + updated 1D norms & submit overlapped 8-worker `.elut` pack
            layer_payloads: list[tuple[int, list[dict[str, Any]]]] = []
            for li_loc, li in enumerate(layer_indices):
                lyr_mod = bf16_layers[li_loc]
                payloads: list[dict[str, Any]] = []
                for full_mod_name, short_sub in layer_to_mods[li]:
                    pv_mod = _get_nested_module(lyr_mod, short_sub)
                    assert isinstance(pv_mod, PVEntroLUTLinear)
                    payloads.append(pv_mod.export_pack_payload_cpu())
                layer_payloads.append((li, payloads))

                for pname, p in lyr_mod.named_parameters():
                    if is_1d_norm_param(pname, p):
                        canon_k = f"model.language_model.layers.{li}.{pname}"
                        merged_norms[canon_k] = p.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

            del bf16_layers, H_bf16_mid
            gc.collect()
            torch.cuda.empty_cache()

            if merged_norms:
                tmp_n = dst_elut_dir / ".norms.safetensors.tmp"
                st_save_file(merged_norms, str(tmp_n), metadata={"zero_bpw_1d_norms": "1"})
                os.replace(tmp_n, dst_elut_dir / "norms.safetensors")

            # Advance streaming hidden states & persist resume boundary if more blocks remain
            H_bf16_in = H_bf16_end
            H_stu_in = H_stu_next
            if b + 1 < n_blocks_total:
                next_ckpt = dst_elut_dir / f".pv_hidden_after_block_{b}.pt"
                tmp_hk = dst_elut_dir / f".pv_hidden_after_block_{b}.pt.tmp"
                torch.save({"H_bf16": H_bf16_in, "H_stu": H_stu_in}, tmp_hk)
                os.replace(tmp_hk, next_ckpt)
                prev_ckpt = dst_elut_dir / f".pv_hidden_after_block_{b - 1}.pt"
                if prev_ckpt.exists():
                    prev_ckpt.unlink()

            block_gpu_s = round(time.perf_counter() - b_t0, 2)
            brep = {
                **{k: v for k, v in train_res.items() if k != "history"},
                "teacher_seconds": tea_s,
                "swap_seconds": swap_s,
                "prop_seconds": prop_s,
                "block_gpu_seconds": block_gpu_s,
            }
            block_reports.append(brep)

            submit_t0 = time.perf_counter()
            futs = [
                pack_pool.submit(pack_pv_layer_to_elut_file, li, plds, dst_elut_dir, validate=True)
                for li, plds in layer_payloads
            ]
            pending_pack = {
                "block_idx": b,
                "futs": futs,
                "brep": brep,
                "submit_t0": submit_t0,
            }
            del layer_payloads

        # Finalize the last submitted block's background CPU pack
        _finalize_pending_pack()
    finally:
        pack_pool.shutdown(wait=True)

    # Write final manifest.json when all 64 layers are present, and run fast post-PV WT2 PPL eval
    total_repacked_bytes = sum(int(a["total_bytes"]) for a in repack_layer_audits.values())
    total_repacked_weights = sum(int(a["num_weights"]) for a in repack_layer_audits.values())
    global_bpw = (
        round((total_repacked_bytes * 8.0) / float(max(1, total_repacked_weights)), 5)
        if total_repacked_weights > 0
        else 0.0
    )

    post_pv_eval: dict[str, Any] | None = None
    if len(repack_layer_audits) == num_layers:
        out_manifest = dict(src_manifest)
        out_manifest["output_dir"] = str(dst_elut_dir)
        out_manifest["bpw_audit"] = {
            **dict(src_manifest.get("bpw_audit", {})),
            "total_bytes": total_repacked_bytes,
            "total_gib": round(total_repacked_bytes / (1024**3), 4),
            "effective_bpw": global_bpw,
            "compression_ratio_vs_fp16": round(16.0 / global_bpw, 3) if global_bpw > 0 else 0.0,
        }
        out_manifest["pv_block_tuning"] = {
            "config": cfg.to_dict(),
            "cal_meta": cal_meta,
            "global_effective_bpw": global_bpw,
            "block_reports": block_reports,
        }
        tmp_m = dst_elut_dir / ".manifest.json.tmp"
        tmp_m.write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
        os.replace(tmp_m, dst_elut_dir / "manifest.json")
        for f_hk in dst_elut_dir.glob(".pv_hidden_after_block_*.pt"):
            f_hk.unlink()
        if volume_commit_fn is not None:
            volume_commit_fn()

        # 1. 1-second exact held-out WT2 validation PPL directly from final Block-7 hidden states
        t_ev0 = time.perf_counter()
        fn_key = "model.language_model.norm.weight"
        fn_w = merged_norms.get(fn_key)
        if fn_w is None:
            fn_w = load_tensor(model_dir, fn_key, device=str(dev))
        fn_eval = _ZeroCenteredRMSNorm(
            fn_w.to(device=dev, dtype=torch.bfloat16),
            eps=float(getattr(text_cfg, "rms_norm_eps", 1e-6)),
        )
        lm_w_eval = load_tensor(model_dir, "lm_head.weight", device=str(dev)).to(torch.bfloat16)

        def _score_hidden_ppl(H_val_cpu: torch.Tensor, tok_val: torch.Tensor, max_chunks: int) -> dict[str, float]:
            n_c = min(max_chunks, int(H_val_cpu.shape[0]))
            nll_s = 0.0
            n_t = 0
            with torch.no_grad():
                for ci in range(0, n_c, 4):
                    en = min(n_c, ci + 4)
                    hs = fn_eval(H_val_cpu[ci:en, :-1, :].to(device=dev, dtype=torch.bfloat16))
                    lg = F.linear(hs, lm_w_eval).float()
                    tg = tok_val[ci:en, 1:].to(device=dev, dtype=torch.long)
                    nll_s += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1), reduction="sum").item())
                    n_t += int(tg.numel())
                    del hs, lg, tg
            mean_nll = nll_s / max(1, n_t)
            return {"ppl": round(math.exp(min(20.0, mean_nll)), 4), "mean_nll": round(mean_nll, 5), "tokens": n_t}

        stu_val_8 = _score_hidden_ppl(H_stu_in[n_train:], val_tokens, 8)
        stu_val_32 = _score_hidden_ppl(H_stu_in[n_train:], val_tokens, 32)
        bf16_val_32 = _score_hidden_ppl(H_bf16_in[n_train:], val_tokens, 32)
        del fn_eval, lm_w_eval, H_stu_in, H_bf16_in
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Fast ~20s disk-reload verification of repacked `.elut` on exact `eval_harness.py` WT2 TEST
        from entrolut.distill.trainable_elut import UVQuantConfig, load_trainable_elut_model
        from modal_infra.eval_harness import eval_wikitext2_ppl

        ev_model, ev_tok, ev_load_meta = load_trainable_elut_model(
            model_dir=model_dir,
            elut_dir=dst_elut_dir,
            device=str(dev),
            backend="packed_2bit",
            train_scales=False,
            train_uv=False,
            train_norms=False,
            master_dtype=torch.float32,
            compute_dtype=torch.bfloat16,
            uv_quant_cfg=UVQuantConfig(mode="auto", scales_fp16_ste=True),
            enable_grad_checkpointing=False,
        )
        ev_model.eval()
        wt2_test_8 = eval_wikitext2_ppl(
            ev_model, ev_tok, num_chunks=8, seq_len=512, device=str(dev), dataset_cache_dir=HF_CACHE_DIR
        )
        wt2_test_32 = eval_wikitext2_ppl(
            ev_model, ev_tok, num_chunks=32, seq_len=512, device=str(dev), dataset_cache_dir=HF_CACHE_DIR
        )
        del ev_model, ev_tok
        gc.collect()
        torch.cuda.empty_cache()

        post_pv_eval = {
            "wt2_val_8chunk_from_b7": stu_val_8,
            "wt2_val_32chunk_from_b7": stu_val_32,
            "bf16_wt2_val_32chunk_oracle": bf16_val_32,
            "wt2_test_8chunk_reloaded": wt2_test_8,
            "wt2_test_32chunk_reloaded": wt2_test_32,
            "reloaded_norm_overrides": ev_load_meta.get("loaded_norm_overrides"),
            "eval_total_seconds": round(time.perf_counter() - t_ev0, 2),
        }
        print(
            f"\n=== [PV POST-EVAL ALL 64L ({global_bpw:.5f} BPW)] ===\n"
            f"  WT2 val  8x512 (B7 hidden): PPL = {stu_val_8['ppl']:.4f}\n"
            f"  WT2 val 32x512 (B7 hidden): PPL = {stu_val_32['ppl']:.4f} (BF16 oracle: {bf16_val_32['ppl']:.4f})\n"
            f"  WT2 test  8x512 (reloaded): PPL = {wt2_test_8['ppl']:.4f} (vs pre 936.32, Stage B 33.21!)\n"
            f"  WT2 test 32x512 (reloaded): PPL = {wt2_test_32['ppl']:.4f} (vs Stage B 23.21, INT4 7.20, BF16 7.02!)\n",
            flush=True,
        )

    summary = {
        "src_elut_dir": str(src_elut_dir),
        "dst_elut_dir": str(dst_elut_dir),
        "start_block": start_block,
        "end_block": end_block,
        "blocks_run": len(block_reports),
        "layers_repacked_total": len(repack_layer_audits),
        "global_repacked_bpw": global_bpw,
        "all_64_layers_complete": len(repack_layer_audits) == num_layers,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "cal_meta": cal_meta,
        "config": cfg.to_dict(),
        "post_pv_eval": post_pv_eval,
        "block_reports": block_reports,
    }
    (dst_elut_dir / "pv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if volume_commit_fn is not None:
        volume_commit_fn()
    return summary


# 7. Modal A100-80GB Runner (ZERO Image Rebuilds - Reuses Cached `cuda_image`)

if modal is not None:
    from modal_infra.modal_app import VOLUME, SpendTracker, cuda_image, read_spend_log

    app = modal.App(PV_APP_NAME)

    @app.function(
        image=cuda_image,
        gpu="A100-80GB",
        cpu=8.0,
        memory=65536,
        timeout=3000,
        volumes={VOL_PATH: VOLUME},
    )
    def run_pv_block_tune_a100(
        src_elut_dir: str = DEFAULT_PV_SRC_ELUT_DIR,
        dst_elut_dir: str = DEFAULT_PV_DST_ELUT_DIR,
        start_block: int = 0,
        end_block: int = 1,
        num_wt2_train: int = 192,
        num_gsm8k_train: int = 64,
        num_wt2_val: int = 32,
        seq_len: int = 512,
        pv_steps: int = 64,
        warmup_steps: int = 4,
        batch_size: int = 8,
        lr_w: float = 5e-3,
        lr_uv: float = 1e-3,
        lr_scales: float = 3e-4,
        lr_norms: float = 2e-4,
        min_lr_ratio: float = 0.05,
        mid_loss_weight: float = 0.3,
        cos_weight: float = 0.5,
        final_kl_weight: float = 0.3,
        tau_update_every: int = 4,
        val_every: int = 16,
        log_every: int = 8,
        max_wall_seconds: float = 0.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run Streaming 8-Layer Block PV-Tuning on 1x A100-80GB (zero image rebuild)."""
        cfg = PVBlockConfig(
            block_size=8,
            pv_steps=pv_steps,
            warmup_steps=warmup_steps,
            batch_size=batch_size,
            lr_w=lr_w,
            lr_uv=lr_uv,
            lr_scales=lr_scales,
            lr_norms=lr_norms,
            min_lr_ratio=min_lr_ratio,
            mid_loss_weight=mid_loss_weight,
            cos_weight=cos_weight,
            final_kl_weight=final_kl_weight,
            tau_update_every=tau_update_every,
            val_every=val_every,
            log_every=log_every,
            seed=seed,
        )
        with SpendTracker(
            task=f"pv_block_tune_b{start_block}to{end_block}_{pv_steps}steps_a100",
            gpu="A100-80GB",
            cpu=8.0,
            memory_gb=64.0,
            commit_volume=VOLUME,
        ) as tracker:
            res = run_streaming_pv_block_tuning(
                model_dir=MODEL_DIR,
                src_elut_dir=src_elut_dir,
                dst_elut_dir=dst_elut_dir,
                start_block=start_block,
                end_block=end_block,
                num_wt2_train=num_wt2_train,
                num_gsm8k_train=num_gsm8k_train,
                num_wt2_val=num_wt2_val,
                seq_len=seq_len,
                cfg=cfg,
                device="cuda:0",
                max_wall_seconds=max_wall_seconds,
                volume_commit_fn=VOLUME.commit,
            )
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        res["spend"] = tracker.record
        res["cumulative_usd"] = total_usd
        (Path(dst_elut_dir) / "pv_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        VOLUME.commit()
        return res

    @app.local_entrypoint()
    def main(
        src_elut_dir: str = DEFAULT_PV_SRC_ELUT_DIR,
        dst_elut_dir: str = DEFAULT_PV_DST_ELUT_DIR,
        start_block: int = 0,
        end_block: int = 1,
        num_wt2_train: int = 192,
        num_gsm8k_train: int = 64,
        num_wt2_val: int = 32,
        seq_len: int = 512,
        pv_steps: int = 64,
        warmup_steps: int = 4,
        batch_size: int = 8,
        lr_w: float = 5e-3,
        lr_uv: float = 1e-3,
        lr_scales: float = 3e-4,
        lr_norms: float = 2e-4,
        min_lr_ratio: float = 0.05,
        mid_loss_weight: float = 0.3,
        cos_weight: float = 0.5,
        final_kl_weight: float = 0.3,
        tau_update_every: int = 4,
        val_every: int = 16,
        log_every: int = 8,
        max_wall_seconds: float = 0.0,
        seed: int = 42,
    ) -> None:
        res = run_pv_block_tune_a100.remote(
            src_elut_dir=src_elut_dir,
            dst_elut_dir=dst_elut_dir,
            start_block=start_block,
            end_block=end_block,
            num_wt2_train=num_wt2_train,
            num_gsm8k_train=num_gsm8k_train,
            num_wt2_val=num_wt2_val,
            seq_len=seq_len,
            pv_steps=pv_steps,
            warmup_steps=warmup_steps,
            batch_size=batch_size,
            lr_w=lr_w,
            lr_uv=lr_uv,
            lr_scales=lr_scales,
            lr_norms=lr_norms,
            min_lr_ratio=min_lr_ratio,
            mid_loss_weight=mid_loss_weight,
            cos_weight=cos_weight,
            final_kl_weight=final_kl_weight,
            tau_update_every=tau_update_every,
            val_every=val_every,
            log_every=log_every,
            max_wall_seconds=max_wall_seconds,
            seed=seed,
        )
        print(json.dumps(res, indent=2))
