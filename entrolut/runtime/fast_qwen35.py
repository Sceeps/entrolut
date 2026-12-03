"""Static-memory, CUDAGraph-capturable Qwen3.5 hybrid decode and verify runner."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as _fla_chunk_gdr,
        fused_recurrent_gated_delta_rule as _fla_fused_recurrent_gdr,
    )

    _HAS_FLA = True
except ImportError:
    _fla_chunk_gdr = None
    _fla_fused_recurrent_gdr = None
    _HAS_FLA = False


# Fused Triton Micro-Kernels (Zero-Centered RMSNorm, Gated RMSNorm, Conv1d, SwiGLU)

if _HAS_TRITON:

    @triton.jit
    def _rmsnorm_zero_centered_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_x,
        stride_y,
        D: tl.constexpr,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / D
        rstd = tl.rsqrt(mean_sq + eps)
        y = x * rstd * (1.0 + w)
        tl.store(y_ptr + row * stride_y + offs, y, mask=mask)

    @triton.jit
    def _add_rmsnorm_zero_centered_kernel(
        res_ptr,
        delta_ptr,
        w_ptr,
        res_out_ptr,
        norm_out_ptr,
        stride_r,
        stride_d,
        stride_ro,
        stride_no,
        D: tl.constexpr,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        """Fused `res_out = res + delta; norm_out = rmsnorm_zero_centered(res_out, w)` (1 launch)."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        r = tl.load(res_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(delta_ptr + row * stride_d + offs, mask=mask, other=0.0).to(tl.float32)
        h = r + d
        tl.store(res_out_ptr + row * stride_ro + offs, h, mask=mask)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(h * h, axis=0) / D
        rstd = tl.rsqrt(mean_sq + eps)
        y = h * rstd * (1.0 + w)
        tl.store(norm_out_ptr + row * stride_no + offs, y, mask=mask)

    @triton.jit
    def _rmsnorm_gated_silu_kernel(
        x_ptr,
        g_ptr,
        w_ptr,
        y_ptr,
        stride_x,
        stride_g,
        stride_y,
        D: tl.constexpr,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / D
        rstd = tl.rsqrt(mean_sq + eps)
        silu_g = g * tl.sigmoid(g)
        y = (x * rstd * w) * silu_g
        tl.store(y_ptr + row * stride_y + offs, y, mask=mask)

    @triton.jit
    def _swiglu_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _causal_conv1d_k4_step_kernel(
        state_in_ptr,   # [B, 3, C]
        x_ptr,          # [B, T, C]
        w_ptr,          # [4, C]
        y_ptr,          # [B, T, C]
        state_out_ptr,  # [B, 3, C]
        C,
        T: tl.constexpr,
        stride_si_b,
        stride_si_k,
        stride_x_b,
        stride_x_t,
        stride_w_k,
        stride_y_b,
        stride_y_t,
        stride_so_b,
        stride_so_k,
        BLOCK_C: tl.constexpr,
    ):
        """Transpose-free 4-tap depthwise causal conv1d + SiLU for T in 1..5."""
        pid_c = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs_c < C

        w0 = tl.load(w_ptr + 0 * stride_w_k + offs_c, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + 1 * stride_w_k + offs_c, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + 2 * stride_w_k + offs_c, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + 3 * stride_w_k + offs_c, mask=mask, other=0.0).to(tl.float32)

        si_base = state_in_ptr + pid_b * stride_si_b + offs_c
        s0 = tl.load(si_base + 0 * stride_si_k, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(si_base + 1 * stride_si_k, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(si_base + 2 * stride_si_k, mask=mask, other=0.0).to(tl.float32)

        xb_base = x_ptr + pid_b * stride_x_b + offs_c
        yb_base = y_ptr + pid_b * stride_y_b + offs_c

        for t in tl.static_range(T):
            xt = tl.load(xb_base + t * stride_x_t, mask=mask, other=0.0).to(tl.float32)
            acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt
            yt = acc * tl.sigmoid(acc)
            tl.store(yb_base + t * stride_y_t, yt, mask=mask)
            s0 = s1
            s1 = s2
            s2 = xt

        so_base = state_out_ptr + pid_b * stride_so_b + offs_c
        tl.store(so_base + 0 * stride_so_k, s0, mask=mask)
        tl.store(so_base + 1 * stride_so_k, s1, mask=mask)
        tl.store(so_base + 2 * stride_so_k, s2, mask=mask)

    @triton.jit
    def _qk_norm_partial_rope_kernel(
        x_ptr,         # [B, T, H, D] (D=256)
        w_ptr,         # [D] zero-centered RMSNorm weight (1 + w)
        cos_ptr,       # [max_seq, ROTARY_DIM] (ROTARY_DIM=64, symmetric halves)
        sin_ptr,       # [max_seq, ROTARY_DIM]
        pos_ptr,       # [T] long position IDs
        out_ptr,       # [B, H, S_out, D] (S_out=T for Q, or S_out=max_seq_len for k_cache scatter)
        stride_xb,
        stride_xt,
        stride_xh,
        stride_cs,
        stride_ob,
        stride_oh,
        stride_os,
        T,
        D: tl.constexpr,
        HALF_R: tl.constexpr,
        EPS: tl.constexpr,
        SCATTER_BY_POS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused zero-centered RMSNorm + partial RoPE + transpose [+ direct KV cache scatter]."""
        pid_bt = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bt // T
        t = pid_bt % T
        pos = tl.load(pos_ptr + t)

        x_base = x_ptr + b * stride_xb + t * stride_xt + pid_h * stride_xh
        out_t = pos if SCATTER_BY_POS else t
        o_base = out_ptr + b * stride_ob + pid_h * stride_oh + out_t * stride_os

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        x_all = tl.load(x_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w_all = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x_all * x_all, axis=0) / D
        rstd = tl.rsqrt(mean_sq + EPS)
        xn_all = x_all * rstd * (1.0 + w_all)

        # Store non-rotary pass-through tail directly
        mask_pass = (offs_d >= (2 * HALF_R)) & mask_d
        tl.store(o_base + offs_d, xn_all, mask=mask_pass)

        # Apply exact partial RoPE on [0..HALF_R) and [HALF_R..2*HALF_R)
        offs_r = tl.arange(0, HALF_R)
        x_lo = tl.load(x_base + offs_r).to(tl.float32)
        w_lo = tl.load(w_ptr + offs_r).to(tl.float32)
        x_hi = tl.load(x_base + HALF_R + offs_r).to(tl.float32)
        w_hi = tl.load(w_ptr + HALF_R + offs_r).to(tl.float32)
        q_lo = x_lo * rstd * (1.0 + w_lo)
        q_hi = x_hi * rstd * (1.0 + w_hi)

        c = tl.load(cos_ptr + pos * stride_cs + offs_r).to(tl.float32)
        s = tl.load(sin_ptr + pos * stride_cs + offs_r).to(tl.float32)
        tl.store(o_base + offs_r, q_lo * c - q_hi * s)
        tl.store(o_base + HALF_R + offs_r, q_hi * c + q_lo * s)

    @triton.jit
    def _attn_transpose_sigmoid_gate_kernel(
        attn_ptr,   # [B, H, T, D]
        gate_ptr,   # [B, T, H, D] (may be non-contiguous strided slice of q_gate)
        out_ptr,    # [B, T, H * D] contiguous
        stride_ab,
        stride_ah,
        stride_at,
        stride_gb,
        stride_gt,
        stride_gh,
        stride_ob,
        stride_ot,
        T,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-copy fused `attn.transpose(1, 2).reshape(...) * sigmoid(gate)` in 1 launch."""
        pid_bt = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bt // T
        t = pid_bt % T
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        a = tl.load(attn_ptr + b * stride_ab + pid_h * stride_ah + t * stride_at + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + b * stride_gb + t * stride_gt + pid_h * stride_gh + offs, mask=mask, other=0.0).to(tl.float32)
        y = a * tl.sigmoid(g)
        tl.store(out_ptr + b * stride_ob + t * stride_ot + pid_h * D + offs, y, mask=mask)


# Portable Math Primitives (Triton on CUDA when enabled, Exact PyTorch on CPU)


def rmsnorm_zero_centered(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """Exact `Qwen3_5RMSNorm`: `rms_norm(x.float()) * (1.0 + weight.float())` -> `x.dtype`."""
    D = int(x.shape[-1])
    if use_triton and _HAS_TRITON and x.is_cuda and D <= 8192:
        x_2d = x.reshape(-1, D).contiguous()
        y_2d = torch.empty_like(x_2d)
        block_d = triton.next_power_of_2(D)
        num_warps = 1 if block_d <= 256 else (4 if block_d <= 2048 else 8)
        _rmsnorm_zero_centered_kernel[(x_2d.shape[0],)](
            x_2d,
            weight,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            D=D,
            eps=eps,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return y_2d.reshape(x.shape)

    x_f = x.float()
    out = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    out = out * (1.0 + weight.float())
    return out.to(x.dtype)


def add_rmsnorm_zero_centered(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `(hidden_new = residual + delta, rmsnorm_zero_centered(hidden_new, weight))`."""
    D = int(residual.shape[-1])
    if use_triton and _HAS_TRITON and residual.is_cuda and D <= 8192:
        r_2d = residual.reshape(-1, D).contiguous()
        d_2d = delta.reshape(-1, D).contiguous()
        ro_2d = torch.empty_like(r_2d)
        no_2d = torch.empty_like(r_2d)
        block_d = triton.next_power_of_2(D)
        num_warps = 1 if block_d <= 256 else (4 if block_d <= 2048 else 8)
        _add_rmsnorm_zero_centered_kernel[(r_2d.shape[0],)](
            r_2d,
            d_2d,
            weight,
            ro_2d,
            no_2d,
            r_2d.stride(0),
            d_2d.stride(0),
            ro_2d.stride(0),
            no_2d.stride(0),
            D=D,
            eps=eps,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return ro_2d.reshape(residual.shape), no_2d.reshape(residual.shape)

    hidden_new = residual + delta
    return hidden_new, rmsnorm_zero_centered(hidden_new, weight, eps, use_triton=False)


def rmsnorm_gated_silu(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """Exact `Qwen3_5RMSNormGated`: `(weight * rms_norm(x)) * silu(gate)` -> `x.dtype`."""
    D = int(x.shape[-1])
    if use_triton and _HAS_TRITON and x.is_cuda and D <= 1024:
        x_2d = x.reshape(-1, D).contiguous()
        g_2d = gate.reshape(-1, D).contiguous()
        y_2d = torch.empty_like(x_2d)
        block_d = triton.next_power_of_2(D)
        num_warps = 1 if block_d <= 256 else 4
        _rmsnorm_gated_silu_kernel[(x_2d.shape[0],)](
            x_2d,
            g_2d,
            weight,
            y_2d,
            x_2d.stride(0),
            g_2d.stride(0),
            y_2d.stride(0),
            D=D,
            eps=eps,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return y_2d.reshape(x.shape)

    orig_dtype = x.dtype
    x_f = x.float()
    h = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    h = (weight * h.to(orig_dtype)) * F.silu(gate.float())
    return h.to(orig_dtype)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor, *, use_triton: bool = True) -> torch.Tensor:
    """Fused `silu(gate) * up`."""
    if use_triton and _HAS_TRITON and gate.is_cuda:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out = torch.empty_like(g_c)
        n = g_c.numel()
        block_n = 1024
        _swiglu_kernel[(triton.cdiv(n, block_n),)](g_c, u_c, out, n, BLOCK_N=block_n, num_warps=4)
        return out
    return F.silu(gate) * up


def causal_conv1d_step_k4(
    x: torch.Tensor,          # [B, T, C]
    state_in: torch.Tensor,   # [B, 3, C]
    weight_kc: torch.Tensor,  # [4, C]
    state_out: torch.Tensor,  # [B, 3, C] (may alias state_in when T=1)
    *,
    out: torch.Tensor | None = None,  # Optional preallocated [B, T, C] with stride(-1)==1
    use_triton: bool = True,
) -> torch.Tensor:
    """Exact 4-tap depthwise causal conv1d + SiLU on `[B, T, C]` updating `state_out [B, 3, C]`."""
    B, T, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if use_triton and _HAS_TRITON and x.is_cuda and 1 <= T <= 5:
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        y = out if (out is not None and out.stride(-1) == 1) else torch.empty_like(x_c)
        block_c = 256
        grid = (triton.cdiv(C, block_c), B)
        _causal_conv1d_k4_step_kernel[grid](
            state_in,
            x_c,
            weight_kc,
            y,
            state_out,
            C,
            T=T,
            stride_si_b=state_in.stride(0),
            stride_si_k=state_in.stride(1),
            stride_x_b=x_c.stride(0),
            stride_x_t=x_c.stride(1),
            stride_w_k=weight_kc.stride(0),
            stride_y_b=y.stride(0),
            stride_y_t=y.stride(1),
            stride_so_b=state_out.stride(0),
            stride_so_k=state_out.stride(1),
            BLOCK_C=block_c,
            num_warps=4,
        )
        return y

    # Exact PyTorch implementation for any T >= 1 (CPU or fallback)
    window = torch.cat([state_in, x], dim=1)  # [B, 3 + T, C]
    w_f = weight_kc.float()
    win_f = window.float()
    # Explicit 4-tap depthwise conv along dim=1 (zero transposes)
    acc = (
        win_f[:, 0:T, :] * w_f[0]
        + win_f[:, 1 : T + 1, :] * w_f[1]
        + win_f[:, 2 : T + 2, :] * w_f[2]
        + win_f[:, 3 : T + 3, :] * w_f[3]
    )
    y = F.silu(acc).to(x.dtype)
    state_out.copy_(window[:, T : T + 3, :])
    if out is not None:
        out.copy_(y)
        return out
    return y


def causal_conv1d_prefill_k4(
    x: torch.Tensor,          # [B, L, C]
    weight_kc: torch.Tensor,  # [4, C]
    state_out: torch.Tensor,  # [B, 3, C]
) -> torch.Tensor:
    """Exact 4-tap causal conv1d + SiLU for prefill `[B, L, C]` starting from zero state."""
    B, L, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    # Transpose to [B, C, L] for fast cuDNN / PyTorch depthwise Conv1d on long L
    w_c1k = weight_kc.t().unsqueeze(1).contiguous()  # [C, 1, 4]
    x_bcl = x.transpose(1, 2).contiguous()
    y_bcl = F.silu(F.conv1d(x_bcl, w_c1k, bias=None, padding=3, groups=C)[:, :, :L])
    # Save exact last 3 raw inputs (left-padded with 0 if L < 3)
    if L >= 3:
        state_out.copy_(x[:, -3:, :])
    else:
        state_out.zero_()
        if L > 0:
            state_out[:, 3 - L :, :].copy_(x)
    return y_bcl.transpose(1, 2).contiguous()


def torch_gated_delta_rule_ref(
    q: torch.Tensor,             # [B, T, H_k, D_k]
    k: torch.Tensor,             # [B, T, H_k, D_k]
    v: torch.Tensor,             # [B, T, H_v, D_v]
    g: torch.Tensor,             # [B, T, H_v] FP32 log-decay
    beta: torch.Tensor,          # [B, T, H_v] FP32 sigmoid gate
    initial_state: torch.Tensor | None = None,  # [B, H_v, D_k, D_v] FP32
    *,
    scale: float | None = None,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch Gated Delta Rule matching `transformers` Qwen3_5 & `fla 0.6.0`."""
    orig_dtype = q.dtype
    B, T, H_k, D_k = q.shape
    H_v, D_v = v.shape[2], v.shape[3]
    if scale is None:
        scale = D_k ** -0.5

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()

    if use_qk_l2norm:
        qf = qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

    if H_v != H_k:
        rep = H_v // H_k
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    qf = qf * scale

    if initial_state is None:
        state = torch.zeros((B, H_v, D_k, D_v), dtype=torch.float32, device=q.device)
    else:
        state = initial_state.float().clone()

    outputs = torch.empty((B, T, H_v, D_v), dtype=torch.float32, device=q.device)
    for t in range(T):
        q_t = qf[:, t]                      # [B, H_v, D_k]
        k_t = kf[:, t]                      # [B, H_v, D_k]
        v_t = vf[:, t]                      # [B, H_v, D_v]
        decay_t = gf[:, t].exp().unsqueeze(-1).unsqueeze(-1)  # [B, H_v, 1, 1]
        beta_t = bf[:, t].unsqueeze(-1)     # [B, H_v, 1]

        state = state * decay_t
        v_pred = (state * k_t.unsqueeze(-1)).sum(dim=-2)  # [B, H_v, D_v]
        delta = (v_t - v_pred) * beta_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs[:, t] = (state * q_t.unsqueeze(-1)).sum(dim=-2)

    return outputs.to(orig_dtype), state


def gated_delta_rule_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    *,
    is_prefill: bool = False,
    use_fla: bool = True,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch Gated Delta Rule to `fla 0.6.0` on CUDA (with fused gate/beta) or exact PyTorch ref."""
    if use_fla and _HAS_FLA and q.is_cuda:
        extra_kw: dict[str, Any] = {}
        if use_gate_in_kernel:
            extra_kw["use_gate_in_kernel"] = True
            extra_kw["A_log"] = A_log
            extra_kw["dt_bias"] = dt_bias
        if use_beta_sigmoid_in_kernel:
            extra_kw["use_beta_sigmoid_in_kernel"] = True

        if is_prefill and q.shape[1] > 8 and _fla_chunk_gdr is not None:
            out, final_state = _fla_chunk_gdr(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                g=g.contiguous(),
                beta=beta.contiguous(),
                initial_state=initial_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                **extra_kw,
            )
            return out, final_state
        if _fla_fused_recurrent_gdr is not None:
            out, final_state = _fla_fused_recurrent_gdr(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                g=g.contiguous(),
                beta=beta.contiguous(),
                initial_state=initial_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                **extra_kw,
            )
            return out, final_state

    if use_gate_in_kernel:
        assert A_log is not None and dt_bias is not None
        g = -A_log.float().exp() * F.softplus(g.float() + dt_bias.float())
    if use_beta_sigmoid_in_kernel:
        beta = torch.sigmoid(beta.float())
    return torch_gated_delta_rule_ref(
        q, k, v, g, beta, initial_state=initial_state, use_qk_l2norm=True
    )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_partial_rope(
    q: torch.Tensor,    # [B, H_q, T, head_dim]
    k: torch.Tensor,    # [B, H_kv, T, head_dim]
    cos: torch.Tensor,  # [1, 1, T, rotary_dim]
    sin: torch.Tensor,  # [1, 1, T, rotary_dim]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3_5 partial RoPE (rotary_dim = int(head_dim * partial_rotary_factor))."""
    rdim = int(cos.shape[-1])
    if rdim == q.shape[-1]:
        return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)
    q_rot, q_pass = q[..., :rdim], q[..., rdim:]
    k_rot, k_pass = k[..., :rdim], k[..., rdim:]
    q_embed = torch.cat(((q_rot * cos) + (rotate_half(q_rot) * sin), q_pass), dim=-1)
    k_embed = torch.cat(((k_rot * cos) + (rotate_half(k_rot) * sin), k_pass), dim=-1)
    return q_embed, k_embed


def fused_qk_norm_partial_rope(
    x: torch.Tensor,            # [B, T, H, D]
    norm_w: torch.Tensor,       # [D]
    cos_table: torch.Tensor,    # [max_seq, rotary_dim]
    sin_table: torch.Tensor,    # [max_seq, rotary_dim]
    pos_ids: torch.Tensor,      # [T]
    *,
    eps: float = 1e-6,
    out_cache: torch.Tensor | None = None,  # Optional [B, H, max_seq, D] for direct scatter
    use_triton: bool = True,
) -> torch.Tensor:
    """Fused zero-centered RMSNorm + partial RoPE + transpose (+ optional direct KV cache scatter)."""
    B, T, H, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
    rotary_dim = int(cos_table.shape[-1])
    half_r = rotary_dim // 2

    if (
        use_triton
        and _HAS_TRITON
        and x.is_cuda
        and (half_r & (half_r - 1)) == 0
        and half_r >= 16
        and D <= 1024
    ):
        # Zero-copy when innermost head dim D is already stride-1 (e.g. sliced q_raw from q_gate)
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        if out_cache is None:
            out = torch.empty((B, H, T, D), dtype=x.dtype, device=x.device)
            scatter = False
        else:
            out = out_cache
            scatter = True
        block_d = triton.next_power_of_2(D)
        num_warps = 2 if block_d <= 256 else 4
        _qk_norm_partial_rope_kernel[(B * T, H)](
            x_c,
            norm_w,
            cos_table,
            sin_table,
            pos_ids,
            out,
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            cos_table.stride(0),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            T,
            D=D,
            HALF_R=half_r,
            EPS=eps,
            SCATTER_BY_POS=scatter,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return out

    # Portable PyTorch fallback
    xn = rmsnorm_zero_centered(x, norm_w, eps, use_triton=False).transpose(1, 2)  # [B, H, T, D]
    cos = cos_table.index_select(0, pos_ids).unsqueeze(0).unsqueeze(0)
    sin = sin_table.index_select(0, pos_ids).unsqueeze(0).unsqueeze(0)
    if rotary_dim == D:
        xr = (xn * cos) + (rotate_half(xn) * sin)
    else:
        x_rot, x_pass = xn[..., :rotary_dim], xn[..., rotary_dim:]
        xr = torch.cat(((x_rot * cos) + (rotate_half(x_rot) * sin), x_pass), dim=-1)
    if out_cache is not None:
        out_cache.index_copy_(2, pos_ids, xr)
        return out_cache
    return xr


def fused_attn_transpose_sigmoid_gate(
    attn_out: torch.Tensor,  # [B, H, T, D]
    gate: torch.Tensor,      # [B, T, H, D] (may be strided slice of q_gate)
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """Zero-copy fused `attn_out.transpose(1, 2).reshape(B, T, H*D) * sigmoid(gate)`."""
    B, H, T, D = int(attn_out.shape[0]), int(attn_out.shape[1]), int(attn_out.shape[2]), int(attn_out.shape[3])
    if use_triton and _HAS_TRITON and attn_out.is_cuda and D <= 1024:
        a_c = attn_out if attn_out.stride(-1) == 1 else attn_out.contiguous()
        g_c = gate if gate.stride(-1) == 1 else gate.contiguous()
        out = torch.empty((B, T, H * D), dtype=attn_out.dtype, device=attn_out.device)
        block_d = triton.next_power_of_2(D)
        num_warps = 2 if block_d <= 256 else 4
        _attn_transpose_sigmoid_gate_kernel[(B * T, H)](
            a_c,
            g_c,
            out,
            a_c.stride(0),
            a_c.stride(1),
            a_c.stride(2),
            g_c.stride(0),
            g_c.stride(1),
            g_c.stride(2),
            out.stride(0),
            out.stride(1),
            T,
            D=D,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return out
    return attn_out.transpose(1, 2).reshape(B, T, H * D) * torch.sigmoid(gate.reshape(B, T, H * D))


def precompute_rope_tables(
    max_seq_len: int,
    head_dim: int,
    partial_rotary_factor: float,
    rope_theta: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute exact 1D text RoPE cos/sin tables `[max_seq_len, rotary_dim]`."""
    rotary_dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
    )
    pos = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype).contiguous(), emb.sin().to(dtype).contiguous()


def sdpa_gqa(
    q: torch.Tensor,          # [B, H_q, T, D]
    k: torch.Tensor,          # [B, H_kv, S, D]
    v: torch.Tensor,          # [B, H_kv, S, D]
    attn_mask: torch.Tensor | None,
    scale: float,
    is_causal: bool = False,
) -> torch.Tensor:
    """GQA scaled dot-product attention using native `enable_gqa=True` when available."""
    try:
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=(q.shape[1] != k.shape[1]),
        )
    except TypeError:
        rep = q.shape[1] // k.shape[1]
        k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v
        return F.scaled_dot_product_attention(
            q, k_exp, v_exp, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, scale=scale
        )


# Extracted Model Config & Static Hybrid Cache (Ping-Pong DeltaNet + Static KV)


@dataclass
class Qwen35RuntimeConfig:
    num_layers: int
    layer_types: tuple[str, ...]
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    partial_rotary_factor: float
    rope_theta: float
    # Linear attention (Gated DeltaNet)
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int

    @classmethod
    def from_hf_config(cls, cfg: Any) -> "Qwen35RuntimeConfig":
        tcfg = getattr(cfg, "text_config", cfg)
        rope_params = getattr(tcfg, "rope_parameters", None) or {}
        num_layers = int(getattr(tcfg, "num_hidden_layers"))
        layer_types = tuple(
            getattr(tcfg, "layer_types", None)
            or [
                "full_attention" if (i + 1) % int(getattr(tcfg, "full_attention_interval", 4)) == 0 else "linear_attention"
                for i in range(num_layers)
            ]
        )
        return cls(
            num_layers=num_layers,
            layer_types=layer_types,
            hidden_size=int(getattr(tcfg, "hidden_size")),
            intermediate_size=int(getattr(tcfg, "intermediate_size")),
            vocab_size=int(getattr(tcfg, "vocab_size")),
            rms_norm_eps=float(getattr(tcfg, "rms_norm_eps", 1e-6)),
            num_attention_heads=int(getattr(tcfg, "num_attention_heads")),
            num_key_value_heads=int(getattr(tcfg, "num_key_value_heads")),
            head_dim=int(getattr(tcfg, "head_dim")),
            partial_rotary_factor=float(
                rope_params.get("partial_rotary_factor", getattr(tcfg, "partial_rotary_factor", 0.25))
            ),
            rope_theta=float(rope_params.get("rope_theta", getattr(tcfg, "rope_theta", 10_000_000.0))),
            linear_num_key_heads=int(getattr(tcfg, "linear_num_key_heads", 16)),
            linear_num_value_heads=int(getattr(tcfg, "linear_num_value_heads", 48)),
            linear_key_head_dim=int(getattr(tcfg, "linear_key_head_dim", 128)),
            linear_value_head_dim=int(getattr(tcfg, "linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(getattr(tcfg, "linear_conv_kernel_dim", 4)),
        )


class StaticQwen35Cache:
    """Fixed-address hybrid cache for CUDAGraph decode + zero-copy MTP verify/rollback.

    Holds:
    - 16 full-attention static KV caches (`k_cache`, `v_cache`).
    - 48 linear-attention double-buffered (`buf in {0, 1}`) `(conv_states, rec_states)`.
    - Compact (`~10 MB`) verify replay buffers (`verify_conv_in`, `verify_{q,k,v,g,beta}`)
    so partial rejection (`1 <= a < T`) rolls back DeltaNet in ~0.4 ms without re-running
    ANY of the 400 transformer linear projections
    """

    def __init__(
        self,
        cfg: Qwen35RuntimeConfig,
        *,
        batch_size: int = 1,
        max_seq_len: int = 2048,
        max_verify_tokens: int = 5,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.cfg = cfg
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.max_verify_tokens = int(max_verify_tokens)
        self.device = device
        self.dtype = dtype

        self.linear_layer_to_slot: dict[int, int] = {}
        self.full_layer_to_slot: dict[int, int] = {}
        lin_idx = 0
        full_idx = 0
        for i, lt in enumerate(cfg.layer_types):
            if lt == "linear_attention":
                self.linear_layer_to_slot[i] = lin_idx
                lin_idx += 1
            else:
                self.full_layer_to_slot[i] = full_idx
                full_idx += 1

        self.num_linear_layers = lin_idx
        self.num_full_layers = full_idx
        self.conv_dim = (
            cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        )
        self.conv_state_len = cfg.linear_conv_kernel_dim - 1
        assert self.conv_state_len == 3, f"Expected conv_kernel_dim=4, got {cfg.linear_conv_kernel_dim}"

        # Static full-attention KV cache
        if self.num_full_layers > 0:
            self.k_cache = torch.zeros(
                (self.num_full_layers, batch_size, cfg.num_key_value_heads, max_seq_len, cfg.head_dim),
                dtype=dtype,
                device=device,
            )
            self.v_cache = torch.zeros_like(self.k_cache)
        else:
            self.k_cache = torch.empty(0, dtype=dtype, device=device)
            self.v_cache = torch.empty(0, dtype=dtype, device=device)

        # Double-buffered Gated DeltaNet states: [2, num_linear, B,...]
        if self.num_linear_layers > 0:
            self.conv_states = torch.zeros(
                (2, self.num_linear_layers, batch_size, self.conv_state_len, self.conv_dim),
                dtype=dtype,
                device=device,
            )
            self.rec_states = torch.zeros(
                (
                    2,
                    self.num_linear_layers,
                    batch_size,
                    cfg.linear_num_value_heads,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim,
                ),
                dtype=torch.float32,
                device=device,
            )
            # Compact fused verify replay buffers (~9.6 MB total across 48 layers at T=5)
            # `verify_qkv` is written directly by `causal_conv1d_step_k4` (zero extra copies)
            T_max = max(1, self.max_verify_tokens)
            self.verify_conv_in = torch.zeros(
                (self.num_linear_layers, batch_size, T_max, self.conv_dim),
                dtype=dtype,
                device=device,
            )
            self.verify_qkv = torch.zeros(
                (self.num_linear_layers, batch_size, T_max, self.conv_dim),
                dtype=dtype,
                device=device,
            )
            self.verify_ab = torch.zeros(
                (self.num_linear_layers, batch_size, T_max, cfg.linear_num_value_heads * 2),
                dtype=dtype,
                device=device,
            )
        else:
            self.conv_states = torch.empty(0, dtype=dtype, device=device)
            self.rec_states = torch.empty(0, dtype=torch.float32, device=device)
            self.verify_conv_in = torch.empty(0, dtype=dtype, device=device)
            self.verify_qkv = torch.empty(0, dtype=dtype, device=device)
            self.verify_ab = torch.empty(0, dtype=dtype, device=device)

        self.kv_positions = torch.arange(max_seq_len, dtype=torch.long, device=device)
        self.active_buf: int = 0
        self.seq_len: int = 0

    def reset(self) -> None:
        if self.num_full_layers > 0:
            self.k_cache.zero_()
            self.v_cache.zero_()
        if self.num_linear_layers > 0:
            self.conv_states.zero_()
            self.rec_states.zero_()
        self.active_buf = 0
        self.seq_len = 0

    def memory_bytes(self) -> int:
        tensors = (
            self.k_cache,
            self.v_cache,
            self.conv_states,
            self.rec_states,
            self.verify_conv_in,
            self.verify_qkv,
            self.verify_ab,
        )
        return sum(t.numel() * t.element_size() for t in tensors)


# Extracted Layer Handles (Zero HF Dynamic Overhead)


@dataclass
class _FastLinearAttnLayer:
    layer_idx: int
    slot: int
    input_norm_w: torch.Tensor
    post_norm_w: torch.Tensor
    in_proj_qkv: nn.Module
    in_proj_z: nn.Module
    w_ab: torch.Tensor        # Pre-fused [2 * H_v, hidden_size]
    conv_w_kc: torch.Tensor   # Pre-transposed [4, conv_dim]
    A_log_f32: torch.Tensor   # [H_v] FP32
    dt_bias_f32: torch.Tensor # [H_v] FP32
    norm_w: torch.Tensor      # [head_v_dim]
    out_proj: nn.Module
    gate_proj: nn.Module
    up_proj: nn.Module
    down_proj: nn.Module


@dataclass
class _FastFullAttnLayer:
    layer_idx: int
    slot: int
    input_norm_w: torch.Tensor
    post_norm_w: torch.Tensor
    q_proj: nn.Module
    k_proj: nn.Module
    v_proj: nn.Module
    o_proj: nn.Module
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    gate_proj: nn.Module
    up_proj: nn.Module
    down_proj: nn.Module


# FastQwen35Runner (Prefill + CUDAGraph B=1..5 Decode/Verify + Exact Rollback)


def apply_distilled_norms(
    model: nn.Module,
    elut_dir: str | Path,
    *,
    device: str | torch.device | None = None,
) -> int:
    """Load optional zero-BPW co-adapted 1D RMSNorm overrides from `<elut_dir>/norms.safetensors`.

    Maps canonical `model.language_model.*` keys cleanly onto `Qwen3_5ForCausalLM` (`model.*`),
    preserving original parameter dtypes and devices. Returns the number of tensors loaded (0 if absent).
    """
    d = Path(elut_dir)
    norm_path = d / "norms.safetensors"
    if not norm_path.exists():
        return 0
    from safetensors.torch import load_file

    dev_str = str(device) if device is not None else "cpu"
    sd = load_file(str(norm_path), device=dev_str)
    model_params = dict(model.named_parameters())
    loaded = 0
    with torch.no_grad():
        for k, v in sd.items():
            cand_keys = [k]
            if k.startswith("model.language_model."):
                cand_keys.append("model." + k[len("model.language_model.") :])
            elif k.startswith("model."):
                cand_keys.append("model.language_model." + k[len("model.") :])
            for ck in cand_keys:
                if ck in model_params and model_params[ck].shape == v.shape:
                    p = model_params[ck]
                    p.copy_(v.to(dtype=p.dtype, device=p.device))
                    loaded += 1
                    break
    return loaded


class FastQwen35Runner:
    """High-throughput CUDAGraph decode & parallel MTP verification engine for `Qwen3_5ForCausalLM`.

    Works transparently with BF16, INT4, or `EntroLUTLinear` layers, plus an
    optional compressed `FastLMHead` (`w4a16` / `fp8`).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        config: Qwen35RuntimeConfig | None = None,
        lm_head: nn.Module | None = None,
        batch_size: int = 1,
        max_seq_len: int = 2048,
        max_verify_tokens: int = 5,
        use_fla: bool = True,
        use_triton_ops: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        # Unwrap Qwen3_5ForConditionalGeneration vs Qwen3_5ForCausalLM vs mock
        text_model = getattr(model, "model", model)
        if hasattr(text_model, "language_model"):
            text_model = text_model.language_model

        self.embed_tokens: nn.Embedding = text_model.embed_tokens
        self.final_norm_w: torch.Tensor = text_model.norm.weight.detach()
        self.lm_head: nn.Module = lm_head if lm_head is not None else model.lm_head

        if config is None:
            hf_cfg = getattr(model, "config", None) or getattr(text_model, "config", None)
            if hf_cfg is None:
                raise ValueError("Must provide `config` when model has no `.config` attribute.")
            config = Qwen35RuntimeConfig.from_hf_config(hf_cfg)
        self.cfg = config

        self.device = torch.device(device) if device is not None else self.embed_tokens.weight.device
        self.dtype = dtype if dtype is not None else self.embed_tokens.weight.dtype
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.max_verify_tokens = int(max_verify_tokens)
        self.use_fla = bool(use_fla and _HAS_FLA and self.device.type == "cuda")
        self.use_triton_ops = bool(use_triton_ops and _HAS_TRITON and self.device.type == "cuda")

        self.cache = StaticQwen35Cache(
            self.cfg,
            batch_size=self.batch_size,
            max_seq_len=self.max_seq_len,
            max_verify_tokens=self.max_verify_tokens,
            device=self.device,
            dtype=self.dtype,
        )

        # Precompute exact 1D text RoPE tables on device
        self.cos_table, self.sin_table = precompute_rope_tables(
            max_seq_len=self.max_seq_len,
            head_dim=self.cfg.head_dim,
            partial_rotary_factor=self.cfg.partial_rotary_factor,
            rope_theta=self.cfg.rope_theta,
            device=self.device,
            dtype=self.dtype,
        )
        self._pos_arange = torch.arange(self.max_seq_len, dtype=torch.long, device=self.device)

        # Extract flat layer descriptors + fuse in_proj_ab & conv_w_kc
        self.layers: list[_FastLinearAttnLayer | _FastFullAttnLayer] = []
        self.linear_layers: list[_FastLinearAttnLayer] = []
        self.full_layers: list[_FastFullAttnLayer] = []

        hf_layers = text_model.layers
        assert len(hf_layers) == self.cfg.num_layers
        for i, hf_layer in enumerate(hf_layers):
            lt = self.cfg.layer_types[i]
            if lt == "linear_attention":
                la = hf_layer.linear_attn
                slot = self.cache.linear_layer_to_slot[i]
                w_a = la.in_proj_a.weight.detach().to(device=self.device, dtype=self.dtype)
                w_b = la.in_proj_b.weight.detach().to(device=self.device, dtype=self.dtype)
                w_ab = torch.cat([w_a, w_b], dim=0).contiguous()
                conv_w = la.conv1d.weight.detach().squeeze(1).t().to(device=self.device, dtype=self.dtype).contiguous()
                desc = _FastLinearAttnLayer(
                    layer_idx=i,
                    slot=slot,
                    input_norm_w=hf_layer.input_layernorm.weight.detach(),
                    post_norm_w=hf_layer.post_attention_layernorm.weight.detach(),
                    in_proj_qkv=la.in_proj_qkv,
                    in_proj_z=la.in_proj_z,
                    w_ab=w_ab,
                    conv_w_kc=conv_w,
                    A_log_f32=la.A_log.detach().to(device=self.device, dtype=torch.float32).contiguous(),
                    dt_bias_f32=la.dt_bias.detach().to(device=self.device, dtype=torch.float32).contiguous(),
                    norm_w=la.norm.weight.detach(),
                    out_proj=la.out_proj,
                    gate_proj=hf_layer.mlp.gate_proj,
                    up_proj=hf_layer.mlp.up_proj,
                    down_proj=hf_layer.mlp.down_proj,
                )
                self.layers.append(desc)
                self.linear_layers.append(desc)
            else:
                sa = hf_layer.self_attn
                slot = self.cache.full_layer_to_slot[i]
                desc = _FastFullAttnLayer(
                    layer_idx=i,
                    slot=slot,
                    input_norm_w=hf_layer.input_layernorm.weight.detach(),
                    post_norm_w=hf_layer.post_attention_layernorm.weight.detach(),
                    q_proj=sa.q_proj,
                    k_proj=sa.k_proj,
                    v_proj=sa.v_proj,
                    o_proj=sa.o_proj,
                    q_norm_w=sa.q_norm.weight.detach(),
                    k_norm_w=sa.k_norm.weight.detach(),
                    gate_proj=hf_layer.mlp.gate_proj,
                    up_proj=hf_layer.mlp.up_proj,
                    down_proj=hf_layer.mlp.down_proj,
                )
                self.layers.append(desc)
                self.full_layers.append(desc)

        self._graph_pool: Any = None
        # Decode/verify graphs keyed by `(T, in_buf, record_verify)`
        self._step_graphs: dict[tuple[int, int, bool], dict[str, Any]] = {}
        # DeltaNet partial-accept rollback replay graphs keyed by `(a, in_buf)`
        self._rollback_graphs: dict[tuple[int, int], Any] = {}
        self.graphs_captured: bool = False

    def reset_cache(self) -> None:
        self.cache.reset()

    # Core Single-Layer Forward Primitives

    def _forward_linear_layer(
        self,
        layer: _FastLinearAttnLayer,
        hidden: torch.Tensor,  # [B, T, H]
        h_norm: torch.Tensor,  # [B, T, H] pre-computed input_layernorm(hidden)
        *,
        in_buf: int,
        out_buf: int,
        is_prefill: bool,
        record_verify: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = hidden.shape
        cfg = self.cfg
        slot = layer.slot

        mixed_qkv = layer.in_proj_qkv(h_norm)  # [B, T, conv_dim]
        z = layer.in_proj_z(h_norm).reshape(B, T, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
        ab = F.linear(h_norm, layer.w_ab)  # [B, T, 2 * H_v]
        a, b = ab.split(cfg.linear_num_value_heads, dim=-1)

        if record_verify:
            self.cache.verify_conv_in[slot, :, :T, :].copy_(mixed_qkv)
            self.cache.verify_ab[slot, :, :T, :].copy_(ab)

        if is_prefill:
            mixed_qkv = causal_conv1d_prefill_k4(
                mixed_qkv,
                layer.conv_w_kc,
                self.cache.conv_states[out_buf, slot],
            )
            init_rec = None
        else:
            # When verifying, write post-conv SiLU output DIRECTLY into `verify_qkv` (zero extra copies)
            verify_out = self.cache.verify_qkv[slot, :, :T, :] if record_verify else None
            mixed_qkv = causal_conv1d_step_k4(
                mixed_qkv,
                self.cache.conv_states[in_buf, slot],
                layer.conv_w_kc,
                self.cache.conv_states[out_buf, slot],
                out=verify_out,
                use_triton=self.use_triton_ops,
            )
            init_rec = self.cache.rec_states[in_buf, slot]

        key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        q, k, v = mixed_qkv.split((key_dim, key_dim, val_dim), dim=-1)
        q = q.reshape(B, T, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
        k = k.reshape(B, T, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
        v = v.reshape(B, T, cfg.linear_num_value_heads, cfg.linear_value_head_dim)

        if self.use_fla:
            # Fused gate (-exp(A_log)*softplus(a+dt_bias)) & sigmoid(b) inside fla Triton kernel
            g_arg = a
            b_arg = b
            fused_gb = True
        else:
            b_arg = torch.sigmoid(b.float())
            g_arg = -layer.A_log_f32.exp() * F.softplus(a.float() + layer.dt_bias_f32)
            fused_gb = False

        core_out, final_rec = gated_delta_rule_step(
            q,
            k,
            v,
            g_arg,
            b_arg,
            init_rec,
            is_prefill=is_prefill,
            use_fla=self.use_fla,
            use_gate_in_kernel=fused_gb,
            use_beta_sigmoid_in_kernel=fused_gb,
            A_log=layer.A_log_f32,
            dt_bias=layer.dt_bias_f32,
        )
        self.cache.rec_states[out_buf, slot].copy_(final_rec)

        core_out = rmsnorm_gated_silu(
            core_out.reshape(-1, cfg.linear_value_head_dim),
            z.reshape(-1, cfg.linear_value_head_dim),
            layer.norm_w,
            cfg.rms_norm_eps,
            use_triton=self.use_triton_ops,
        ).reshape(B, T, val_dim)

        # Fused residual-add + post_attention_layernorm (saves 1 launch + 1 HBM roundtrip/layer)
        hidden, h_mlp = add_rmsnorm_zero_centered(
            hidden,
            layer.out_proj(core_out),
            layer.post_norm_w,
            cfg.rms_norm_eps,
            use_triton=self.use_triton_ops,
        )
        mlp_act = fused_swiglu(layer.gate_proj(h_mlp), layer.up_proj(h_mlp), use_triton=self.use_triton_ops)
        return hidden, layer.down_proj(mlp_act)

    def _forward_full_layer(
        self,
        layer: _FastFullAttnLayer,
        hidden: torch.Tensor,  # [B, T, H]
        h_norm: torch.Tensor,  # [B, T, H] pre-computed input_layernorm(hidden)
        pos_ids: torch.Tensor, # [T] long
        attn_mask: torch.Tensor | None,  # [1, 1, T, max_seq_len] bool or None for prefill
        *,
        is_prefill: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = hidden.shape
        cfg = self.cfg
        slot = layer.slot

        q_gate = layer.q_proj(h_norm).reshape(B, T, cfg.num_attention_heads, cfg.head_dim * 2)
        q_raw, gate = torch.chunk(q_gate, 2, dim=-1)  # both [B, T, H, D], stride(-1)==1

        k_raw = layer.k_proj(h_norm).reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
        v = layer.v_proj(h_norm).reshape(B, T, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)

        q = fused_qk_norm_partial_rope(
            q_raw,
            layer.q_norm_w,
            self.cos_table,
            self.sin_table,
            pos_ids,
            eps=cfg.rms_norm_eps,
            out_cache=None,
            use_triton=self.use_triton_ops,
        )

        if is_prefill:
            k = fused_qk_norm_partial_rope(
                k_raw,
                layer.k_norm_w,
                self.cos_table,
                self.sin_table,
                pos_ids,
                eps=cfg.rms_norm_eps,
                out_cache=None,
                use_triton=self.use_triton_ops,
            )
            self.cache.k_cache[slot, :, :, :T, :].copy_(k)
            self.cache.v_cache[slot, :, :, :T, :].copy_(v)
            attn_out = sdpa_gqa(
                q, k, v, attn_mask=None, scale=cfg.head_dim ** -0.5, is_causal=(T > 1)
            )
        else:
            # Fused k_norm + partial RoPE + direct scatter into static k_cache (zero extra copy)
            fused_qk_norm_partial_rope(
                k_raw,
                layer.k_norm_w,
                self.cos_table,
                self.sin_table,
                pos_ids,
                eps=cfg.rms_norm_eps,
                out_cache=self.cache.k_cache[slot],
                use_triton=self.use_triton_ops,
            )
            self.cache.v_cache[slot].index_copy_(2, pos_ids, v)
            attn_out = sdpa_gqa(
                q,
                self.cache.k_cache[slot],
                self.cache.v_cache[slot],
                attn_mask=attn_mask,
                scale=cfg.head_dim ** -0.5,
                is_causal=False,
            )

        attn_out = fused_attn_transpose_sigmoid_gate(attn_out, gate, use_triton=self.use_triton_ops)
        # Fused residual-add + post_attention_layernorm
        hidden, h_mlp = add_rmsnorm_zero_centered(
            hidden,
            layer.o_proj(attn_out),
            layer.post_norm_w,
            cfg.rms_norm_eps,
            use_triton=self.use_triton_ops,
        )
        mlp_act = fused_swiglu(layer.gate_proj(h_mlp), layer.up_proj(h_mlp), use_triton=self.use_triton_ops)
        return hidden, layer.down_proj(mlp_act)

    def _forward_step_body(
        self,
        input_ids: torch.Tensor,  # [B, T]
        pos_ids: torch.Tensor,    # [T]
        *,
        in_buf: int,
        out_buf: int,
        record_verify: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure tensor-in / tensor-out 64-layer + lm_head forward (CUDAGraph-capturable)."""
        eps = self.cfg.rms_norm_eps
        hidden = self.embed_tokens(input_ids)
        # Causal mask over static KV buffer: True where kv_pos <= token_pos
        attn_mask = (self.cache.kv_positions.unsqueeze(0) <= pos_ids.unsqueeze(1)).unsqueeze(0).unsqueeze(0)

        h_norm = rmsnorm_zero_centered(hidden, self.layers[0].input_norm_w, eps, use_triton=self.use_triton_ops)
        num_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            if isinstance(layer, _FastLinearAttnLayer):
                hidden, mlp_delta = self._forward_linear_layer(
                    layer,
                    hidden,
                    h_norm,
                    in_buf=in_buf,
                    out_buf=out_buf,
                    is_prefill=False,
                    record_verify=record_verify,
                )
            else:
                hidden, mlp_delta = self._forward_full_layer(
                    layer,
                    hidden,
                    h_norm,
                    pos_ids,
                    attn_mask,
                    is_prefill=False,
                )
            next_norm_w = self.layers[i + 1].input_norm_w if (i + 1) < num_layers else self.final_norm_w
            hidden, h_norm = add_rmsnorm_zero_centered(
                hidden, mlp_delta, next_norm_w, eps, use_triton=self.use_triton_ops
            )

        final_hidden = h_norm
        logits = self.lm_head(final_hidden)
        return logits, final_hidden

    def _replay_deltanet_rollback_body(self, num_accepted: int, in_buf: int) -> None:
        """Exact rollback of all 48 DeltaNet `(conv_state, rec_state)` to state after `num_accepted` tokens."""
        out_buf = 1 - in_buf
        a = int(num_accepted)
        assert 1 <= a <= self.max_verify_tokens

        # Exact conv_state rollback across all 48 layers in ONE batched slice op
        # window = [pre_conv_state (3), verify_conv_in[:a]] -> take window[:, :, a : a + 3, :]
        if self.cache.num_linear_layers > 0:
            win = torch.cat(
                [self.cache.conv_states[in_buf], self.cache.verify_conv_in[:, :, :a, :]],
                dim=2,
            )
            self.cache.conv_states[out_buf].copy_(win[:, :, a : a + 3, :])

        # Exact DeltaNet recurrent state replay for ONLY the `a` accepted tokens (zero linear GEMVs)
        cfg = self.cfg
        B = self.batch_size
        key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        for layer in self.linear_layers:
            slot = layer.slot
            q_s, k_s, v_s = self.cache.verify_qkv[slot, :, :a, :].split((key_dim, key_dim, val_dim), dim=-1)
            q_s = q_s.reshape(B, a, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
            k_s = k_s.reshape(B, a, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
            v_s = v_s.reshape(B, a, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
            a_s, b_s = self.cache.verify_ab[slot, :, :a, :].split(cfg.linear_num_value_heads, dim=-1)
            if self.use_fla:
                g_s, beta_s = a_s, b_s
            else:
                beta_s = torch.sigmoid(b_s.float())
                g_s = -layer.A_log_f32.exp() * F.softplus(a_s.float() + layer.dt_bias_f32)
            _, final_rec = gated_delta_rule_step(
                q_s,
                k_s,
                v_s,
                g_s,
                beta_s,
                self.cache.rec_states[in_buf, slot],
                is_prefill=False,
                use_fla=self.use_fla,
                use_gate_in_kernel=self.use_fla,
                use_beta_sigmoid_in_kernel=self.use_fla,
                A_log=layer.A_log_f32,
                dt_bias=layer.dt_bias_f32,
            )
            self.cache.rec_states[out_buf, slot].copy_(final_rec)

    # CUDAGraph Capture (Shared Memory Pool, B=1..5 + Ping-Pong + Rollback)

    def capture_cuda_graphs(
        self,
        decode_batch_sizes: Sequence[int] = (1,),
        verify_batch_sizes: Sequence[int] = (2, 3, 4),
        warmup_iters: int = 2,
    ) -> dict[str, Any]:
        """Warm up all CUDA/Triton/fla/EntroLUT kernels and capture static CUDA Graphs.

        Uses a single `torch.cuda.graph_pool_handle()` shared across all captured graphs
        so capturing `B=1..5` + ping-pong buffers + rollback graphs adds minimal VRAM
        """
        if self.device.type != "cuda":
            return {"captured": False, "reason": "non-cuda device"}

        self._step_graphs.clear()
        self._rollback_graphs.clear()
        self._graph_pool = torch.cuda.graph_pool_handle()

        # Save current cache seq_len & reset cleanly during capture
        self.reset_cache()
        torch.cuda.synchronize(self.device)

        captured_keys: list[str] = []
        # Reuse ONE side stream across warmup + graph capture so stream-keyed static workspaces
        # (e.g. EntroLUT `get_stream_counters`) allocate during warmup, never inside graph capture
        cap_stream = torch.cuda.Stream(device=self.device)
        with torch.inference_mode():
            # 1. Capture decode graphs (record_verify=False, in_buf == out_buf for in-place B=1)
            for T in decode_batch_sizes:
                for in_buf in (0, 1):
                    out_buf = in_buf
                    static_ids = torch.zeros((self.batch_size, T), dtype=torch.long, device=self.device)
                    static_pos = torch.arange(T, dtype=torch.long, device=self.device)

                    # Eager warmup on cap_stream (compiles Triton/fla + caches EntroLUT smem & counters)
                    cap_stream.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(cap_stream):
                        for _ in range(warmup_iters):
                            _ = self._forward_step_body(
                                static_ids, static_pos, in_buf=in_buf, out_buf=out_buf, record_verify=False
                            )
                    torch.cuda.current_stream(self.device).wait_stream(cap_stream)

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._graph_pool, stream=cap_stream):
                        static_logits, static_hidden = self._forward_step_body(
                            static_ids, static_pos, in_buf=in_buf, out_buf=out_buf, record_verify=False
                        )
                    self._step_graphs[(T, in_buf, False)] = {
                        "graph": g,
                        "input_ids": static_ids,
                        "pos_ids": static_pos,
                        "logits": static_logits,
                        "hidden": static_hidden,
                    }
                    captured_keys.append(f"decode_T{T}_b{in_buf}")

            # 2. Capture verify graphs (record_verify=True, ping-pong in_buf -> 1 - in_buf)
            max_v = 0
            for T in verify_batch_sizes:
                if T > self.max_verify_tokens:
                    raise ValueError(f"Requested verify T={T} > max_verify_tokens={self.max_verify_tokens}")
                max_v = max(max_v, T)
                for in_buf in (0, 1):
                    out_buf = 1 - in_buf
                    static_ids = torch.zeros((self.batch_size, T), dtype=torch.long, device=self.device)
                    static_pos = torch.arange(T, dtype=torch.long, device=self.device)

                    cap_stream.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(cap_stream):
                        for _ in range(warmup_iters):
                            _ = self._forward_step_body(
                                static_ids, static_pos, in_buf=in_buf, out_buf=out_buf, record_verify=True
                            )
                    torch.cuda.current_stream(self.device).wait_stream(cap_stream)

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._graph_pool, stream=cap_stream):
                        static_logits, static_hidden = self._forward_step_body(
                            static_ids, static_pos, in_buf=in_buf, out_buf=out_buf, record_verify=True
                        )
                    self._step_graphs[(T, in_buf, True)] = {
                        "graph": g,
                        "input_ids": static_ids,
                        "pos_ids": static_pos,
                        "logits": static_logits,
                        "hidden": static_hidden,
                    }
                    captured_keys.append(f"verify_T{T}_b{in_buf}")

            # 3. Capture DeltaNet rollback replay graphs for a = 1.. max_v - 1
            for a in range(1, max_v):
                for in_buf in (0, 1):
                    cap_stream.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(cap_stream):
                        for _ in range(warmup_iters):
                            self._replay_deltanet_rollback_body(a, in_buf)
                    torch.cuda.current_stream(self.device).wait_stream(cap_stream)

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._graph_pool, stream=cap_stream):
                        self._replay_deltanet_rollback_body(a, in_buf)
                    self._rollback_graphs[(a, in_buf)] = g
                    captured_keys.append(f"rollback_a{a}_b{in_buf}")

        self.reset_cache()
        torch.cuda.synchronize(self.device)
        self.graphs_captured = True
        return {"captured": True, "num_graphs": len(captured_keys), "keys": captured_keys}

    # Public Inference API: Prefill, Decode, Verify, Commit/Rollback

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,  # [B, L]
        *,
        return_all_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run full prefill on `input_ids [B, L]`, populating static hybrid cache.

        Returns:
            `(logits, all_hidden)` where `all_hidden` has shape `[B, L, H]` (post-`model.norm`,
            ready to prefill `NativeMTPModule`) and `logits` has shape `[B, 1, V]` (or `[B, L, V]`
            when `return_all_logits=True`).
        """
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        B, L = int(input_ids.shape[0]), int(input_ids.shape[1])
        if B != self.batch_size:
            raise ValueError(f"Expected batch_size={self.batch_size}, got {B}")
        if L > self.max_seq_len:
            raise ValueError(f"Prefill length {L} exceeds max_seq_len={self.max_seq_len}")

        self.reset_cache()
        input_ids = input_ids.to(device=self.device, dtype=torch.long)
        pos_ids = self._pos_arange[:L]
        eps = self.cfg.rms_norm_eps

        hidden = self.embed_tokens(input_ids)
        buf = self.cache.active_buf

        h_norm = rmsnorm_zero_centered(hidden, self.layers[0].input_norm_w, eps, use_triton=self.use_triton_ops)
        num_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            if isinstance(layer, _FastLinearAttnLayer):
                hidden, mlp_delta = self._forward_linear_layer(
                    layer,
                    hidden,
                    h_norm,
                    in_buf=buf,
                    out_buf=buf,
                    is_prefill=True,
                    record_verify=False,
                )
            else:
                hidden, mlp_delta = self._forward_full_layer(
                    layer,
                    hidden,
                    h_norm,
                    pos_ids,
                    attn_mask=None,
                    is_prefill=True,
                )
            next_norm_w = self.layers[i + 1].input_norm_w if (i + 1) < num_layers else self.final_norm_w
            hidden, h_norm = add_rmsnorm_zero_centered(
                hidden, mlp_delta, next_norm_w, eps, use_triton=self.use_triton_ops
            )

        all_hidden = h_norm
        self.cache.seq_len = L
        logits = self.lm_head(all_hidden if return_all_logits else all_hidden[:, -1:, :])
        return logits, all_hidden

    @torch.inference_mode()
    def decode_step(
        self,
        input_ids: torch.Tensor,  # [B, 1] or [B, T]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance state permanently by `T` tokens (uses captured CUDAGraph when available)."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        T = int(input_ids.shape[1])
        pos = self.cache.seq_len
        if pos + T > self.max_seq_len:
            raise RuntimeError(f"Sequence length {pos + T} exceeds max_seq_len={self.max_seq_len}")

        in_buf = self.cache.active_buf
        key = (T, in_buf, False)
        pos_slice = self._pos_arange[pos : pos + T]

        if key in self._step_graphs:
            entry = self._step_graphs[key]
            entry["input_ids"].copy_(input_ids)
            entry["pos_ids"].copy_(pos_slice)
            entry["graph"].replay()
            self.cache.seq_len = pos + T
            return entry["logits"], entry["hidden"]

        logits, hidden = self._forward_step_body(
            input_ids.to(device=self.device, dtype=torch.long),
            pos_slice,
            in_buf=in_buf,
            out_buf=in_buf,
            record_verify=False,
        )
        self.cache.seq_len = pos + T
        return logits, hidden

    @torch.inference_mode()
    def verify_step(
        self,
        candidate_ids: torch.Tensor,  # [B, T] where T = k + 1 in 2..max_verify_tokens
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Speculatively verify `T` candidate tokens in ONE pass WITHOUT clobbering pre-verify DeltaNet state.

        MUST be followed by `commit_verify(num_accepted, num_proposed=T)` before the next step
        """
        if candidate_ids.ndim == 1:
            candidate_ids = candidate_ids.unsqueeze(0)
        T = int(candidate_ids.shape[1])
        pos = self.cache.seq_len
        if T > self.max_verify_tokens:
            raise ValueError(f"verify_step T={T} > max_verify_tokens={self.max_verify_tokens}")
        if pos + T > self.max_seq_len:
            raise RuntimeError(f"Sequence length {pos + T} exceeds max_seq_len={self.max_seq_len}")

        in_buf = self.cache.active_buf
        out_buf = 1 - in_buf
        key = (T, in_buf, True)
        pos_slice = self._pos_arange[pos : pos + T]

        if key in self._step_graphs:
            entry = self._step_graphs[key]
            entry["input_ids"].copy_(candidate_ids)
            entry["pos_ids"].copy_(pos_slice)
            entry["graph"].replay()
            return entry["logits"], entry["hidden"]

        return self._forward_step_body(
            candidate_ids.to(device=self.device, dtype=torch.long),
            pos_slice,
            in_buf=in_buf,
            out_buf=out_buf,
            record_verify=True,
        )

    @torch.inference_mode()
    def commit_verify(self, num_accepted: int, num_proposed: int) -> None:
        """Commit exact hybrid state after accepting `num_accepted` (`1 <= a <= T`) verified tokens.

        - If `num_accepted == num_proposed`: ZERO-COPY buffer flip (0.000 ms).
        - If `num_accepted < num_proposed`: Replays ONLY the `num_accepted` accepted tokens
        through DeltaNet recurrence (captured CUDAGraph, ~0.4 ms, ZERO linear GEMVs) and
        advances full-attention KV length by `num_accepted` (0.000 ms).
        """
        a = int(num_accepted)
        T = int(num_proposed)
        if not (1 <= a <= T):
            raise ValueError(f"num_accepted={a} must be in [1, {T}]")

        in_buf = self.cache.active_buf
        if a < T:
            rkey = (a, in_buf)
            if rkey in self._rollback_graphs:
                self._rollback_graphs[rkey].replay()
            else:
                self._replay_deltanet_rollback_body(a, in_buf)

        # Flip active ping-pong buffer & advance KV sequence length
        self.cache.active_buf = 1 - in_buf
        self.cache.seq_len += a

    @torch.inference_mode()
    def generate_greedy_timed(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
    ) -> tuple[list[int], float, float]:
        """Un-speculated greedy decode returning `(tokens, prefill_s, pure_decode_s)` apples-to-apples with MTP."""
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(self.device)
        t_pre0 = time.perf_counter()
        logits, _ = self.prefill(prompt_ids)
        next_tok = int(logits[0, -1].argmax(dim=-1).item())
        if is_cuda:
            torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pre0

        generated: list[int] = [next_tok]
        tok_buf = torch.empty((self.batch_size, 1), dtype=torch.long, device=self.device)
        t_dec0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and next_tok == eos_token_id:
                break
            tok_buf.fill_(next_tok)
            logits, _ = self.decode_step(tok_buf)
            next_tok = int(logits[0, -1].argmax(dim=-1).item())
            generated.append(next_tok)
        if is_cuda:
            torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0
        return generated, prefill_s, decode_s

    @torch.inference_mode()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
    ) -> list[int]:
        """Un-speculated greedy decode reference (using CUDAGraph `B=1` if captured)."""
        tokens, _, _ = self.generate_greedy_timed(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )
        return tokens

    @torch.inference_mode()
    def profile_step_breakdown(
        self,
        T: int = 1,
        *,
        iters: int = 10,
    ) -> dict[str, float]:
        """CUDA-event per-component latency breakdown (ms/step) for `T` tokens."""
        if self.device.type != "cuda":
            return {}
        cfg = self.cfg
        pos = max(1, min(self.cache.seq_len, self.max_seq_len - T - 1))
        pos_ids = self._pos_arange[pos : pos + T]
        input_ids = torch.ones((self.batch_size, T), dtype=torch.long, device=self.device)
        cos = self.cos_table.index_select(0, pos_ids).unsqueeze(0).unsqueeze(0)
        sin = self.sin_table.index_select(0, pos_ids).unsqueeze(0).unsqueeze(0)
        attn_mask = (self.cache.kv_positions.unsqueeze(0) <= pos_ids.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
        in_buf = self.cache.active_buf

        totals = {
            "embed_ms": 0.0,
            "deltanet_linear_ms": 0.0,
            "deltanet_ssm_ms": 0.0,
            "fullattn_linear_ms": 0.0,
            "fullattn_sdpa_ms": 0.0,
            "mlp_linear_ms": 0.0,
            "norms_and_act_ms": 0.0,
            "lm_head_ms": 0.0,
        }

        def _time(key: str, fn):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = fn()
            ev1.record()
            torch.cuda.synchronize(self.device)
            totals[key] += ev0.elapsed_time(ev1)
            return out

        for _ in range(iters):
            hidden = _time("embed_ms", lambda: self.embed_tokens(input_ids))
            for layer in self.layers:
                if isinstance(layer, _FastLinearAttnLayer):
                    h_norm = _time(
                        "norms_and_act_ms",
                        lambda l=layer, h=hidden: rmsnorm_zero_centered(
                            h, l.input_norm_w, cfg.rms_norm_eps, use_triton=self.use_triton_ops
                        ),
                    )
                    qkv_z_ab = _time(
                        "deltanet_linear_ms",
                        lambda l=layer, h=h_norm: (
                            l.in_proj_qkv(h),
                            l.in_proj_z(h),
                            F.linear(h, l.w_ab),
                        ),
                    )
                    mixed_qkv, z_raw, ab = qkv_z_ab
                    core_out = _time(
                        "deltanet_ssm_ms",
                        lambda l=layer, mq=mixed_qkv, zr=z_raw, ab_t=ab: self._timed_deltanet_core(
                            l, mq, zr, ab_t, in_buf
                        ),
                    )
                    proj_out = _time("deltanet_linear_ms", lambda l=layer, co=core_out: l.out_proj(co))
                    hidden = hidden + proj_out
                    h_mlp = _time(
                        "norms_and_act_ms",
                        lambda l=layer, h=hidden: rmsnorm_zero_centered(
                            h, l.post_norm_w, cfg.rms_norm_eps, use_triton=self.use_triton_ops
                        ),
                    )
                    g_u = _time(
                        "mlp_linear_ms",
                        lambda l=layer, h=h_mlp: (l.gate_proj(h), l.up_proj(h)),
                    )
                    mlp_act = _time(
                        "norms_and_act_ms",
                        lambda gu=g_u: fused_swiglu(gu[0], gu[1], use_triton=self.use_triton_ops),
                    )
                    mlp_out = _time("mlp_linear_ms", lambda l=layer, a=mlp_act: l.down_proj(a))
                    hidden = hidden + mlp_out
                else:
                    h_norm = _time(
                        "norms_and_act_ms",
                        lambda l=layer, h=hidden: rmsnorm_zero_centered(
                            h, l.input_norm_w, cfg.rms_norm_eps, use_triton=self.use_triton_ops
                        ),
                    )
                    qkv = _time(
                        "fullattn_linear_ms",
                        lambda l=layer, h=h_norm: (l.q_proj(h), l.k_proj(h), l.v_proj(h)),
                    )
                    attn_pre_o = _time(
                        "fullattn_sdpa_ms",
                        lambda l=layer, t_qkv=qkv: self._timed_fullattn_core(
                            l, t_qkv[0], t_qkv[1], t_qkv[2], cos, sin, pos_ids, attn_mask
                        ),
                    )
                    o_out = _time("fullattn_linear_ms", lambda l=layer, a=attn_pre_o: l.o_proj(a))
                    hidden = hidden + o_out
                    h_mlp = _time(
                        "norms_and_act_ms",
                        lambda l=layer, h=hidden: rmsnorm_zero_centered(
                            h, l.post_norm_w, cfg.rms_norm_eps, use_triton=self.use_triton_ops
                        ),
                    )
                    g_u = _time(
                        "mlp_linear_ms",
                        lambda l=layer, h=h_mlp: (l.gate_proj(h), l.up_proj(h)),
                    )
                    mlp_act = _time(
                        "norms_and_act_ms",
                        lambda gu=g_u: fused_swiglu(gu[0], gu[1], use_triton=self.use_triton_ops),
                    )
                    mlp_out = _time("mlp_linear_ms", lambda l=layer, a=mlp_act: l.down_proj(a))
                    hidden = hidden + mlp_out

            final_h = _time(
                "norms_and_act_ms",
                lambda h=hidden: rmsnorm_zero_centered(
                    h, self.final_norm_w, cfg.rms_norm_eps, use_triton=self.use_triton_ops
                ),
            )
            _ = _time("lm_head_ms", lambda h=final_h: self.lm_head(h))

        avg = {k: round(v / max(1, iters), 3) for k, v in totals.items()}
        avg["sum_components_ms"] = round(sum(avg.values()), 3)
        return avg

    def _timed_deltanet_core(
        self,
        layer: _FastLinearAttnLayer,
        mixed_qkv: torch.Tensor,
        z_raw: torch.Tensor,
        ab: torch.Tensor,
        buf: int,
    ) -> torch.Tensor:
        cfg = self.cfg
        B, T, _ = mixed_qkv.shape
        slot = layer.slot
        z = z_raw.reshape(B, T, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
        a, b = ab.split(cfg.linear_num_value_heads, dim=-1)
        mq = causal_conv1d_step_k4(
            mixed_qkv,
            self.cache.conv_states[buf, slot],
            layer.conv_w_kc,
            self.cache.conv_states[buf, slot],
            use_triton=self.use_triton_ops,
        )
        key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        q, k, v = mq.split((key_dim, key_dim, val_dim), dim=-1)
        q = q.reshape(B, T, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
        k = k.reshape(B, T, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
        v = v.reshape(B, T, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
        if self.use_fla:
            core_out, final_rec = gated_delta_rule_step(
                q,
                k,
                v,
                a,
                b,
                self.cache.rec_states[buf, slot],
                is_prefill=False,
                use_fla=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                A_log=layer.A_log_f32,
                dt_bias=layer.dt_bias_f32,
            )
        else:
            beta = torch.sigmoid(b.float())
            g = -layer.A_log_f32.exp() * F.softplus(a.float() + layer.dt_bias_f32)
            core_out, final_rec = gated_delta_rule_step(
                q, k, v, g, beta, self.cache.rec_states[buf, slot], is_prefill=False, use_fla=False
            )
        self.cache.rec_states[buf, slot].copy_(final_rec)
        return rmsnorm_gated_silu(
            core_out.reshape(-1, cfg.linear_value_head_dim),
            z.reshape(-1, cfg.linear_value_head_dim),
            layer.norm_w,
            cfg.rms_norm_eps,
            use_triton=self.use_triton_ops,
        ).reshape(B, T, val_dim)

    def _timed_fullattn_core(
        self,
        layer: _FastFullAttnLayer,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.cfg
        B, T, _ = q_raw.shape
        slot = layer.slot
        q_gate = q_raw.reshape(B, T, cfg.num_attention_heads, cfg.head_dim * 2)
        q, gate = torch.chunk(q_gate, 2, dim=-1)
        gate = gate.reshape(B, T, cfg.num_attention_heads * cfg.head_dim)
        k = k_raw.reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
        v = v_raw.reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
        q = rmsnorm_zero_centered(q, layer.q_norm_w, cfg.rms_norm_eps, use_triton=self.use_triton_ops).transpose(1, 2)
        k = rmsnorm_zero_centered(k, layer.k_norm_w, cfg.rms_norm_eps, use_triton=self.use_triton_ops).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_partial_rope(q, k, cos, sin)
        self.cache.k_cache[slot].index_copy_(2, pos_ids, k)
        self.cache.v_cache[slot].index_copy_(2, pos_ids, v)
        out = sdpa_gqa(
            q, self.cache.k_cache[slot], self.cache.v_cache[slot], attn_mask=attn_mask, scale=cfg.head_dim ** -0.5
        )
        out = out.transpose(1, 2).reshape(B, T, cfg.num_attention_heads * cfg.head_dim)
        return out * torch.sigmoid(gate)
