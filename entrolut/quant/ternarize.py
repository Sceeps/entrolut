"""Hessian-weighted sparse ternarization, GPTQ error feedback, and low-rank SVD."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

from entrolut.quant.hadamard import H_BLOCK

SLAB_K: int = 512
WARP_M: int = 32
UVDtype = Literal["fp16", "int8", "fp8"]


@dataclass
class HessianFactors:
    """Precomputed Cholesky factors for full-Hessian SVD and GPTQ sparse ternarization.

    Given damped rotated Hessian H_d = E[x_rot^T x_rot] + damp * I:
    - L_chol: lower-triangular Cholesky factor (L_chol @ L_chol.T == H_d)
    - U_gptq: upper-triangular Cholesky factor of H_d^{-1} (U_gptq.T @ U_gptq == H_d^{-1})
    - h_diag: diagonal of original H (shape [K])
    - damp_frac: actual damping fraction used to guarantee positive definiteness
    """

    L_chol: torch.Tensor
    U_gptq: torch.Tensor
    h_diag: torch.Tensor
    damp_frac: float


@dataclass
class TernarizeResult:
    """Output of alternating sparse ternarization + low-rank SVD."""

    T: torch.Tensor                  # [M, K] int8 in {-1, 0, +1}
    scales: torch.Tensor             # [M, K // group_k] float16
    U: torch.Tensor                  # [M, rank] float16 | int8 | float8_e4m3fn
    V: torch.Tensor                  # [rank, K] float16 | int8 | float8_e4m3fn
    group_k: int
    rank: int
    target_p0: float
    actual_p0: float
    mse: float
    weighted_mse: float
    sqnr_db: float
    weighted_sqnr_db: float
    u_scale: torch.Tensor | None = None  # [M] float16 when uv_dtype in ("int8", "fp8")
    v_scale: torch.Tensor | None = None  # [rank] float16 when uv_dtype in ("int8", "fp8")
    uv_dtype: UVDtype = "fp16"


def quantize_uv(
    U: torch.Tensor,
    V: torch.Tensor,
    *,
    uv_dtype: UVDtype = "int8",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Quantize low-rank SVD factors U [M, R], V [R, K] into fp16, int8, or fp8_e4m3fn.

    For 8-bit modes (`"int8"` or `"fp8"`), uses **per-row symmetric scaling on U** (`u_scale: fp16[M]`)
    and **per-rank symmetric scaling on V** (`v_scale: fp16[R]`):
    - Achieves ~38.9 dB SQNR on heavy-tailed rotated SVD factors (+14.8 dB over per-rank INT8)
    - Scale overhead is tiny (`(M + R)*16 / (M*K) ≈ 0.002 BPW`)
    - Inference epilogue requires ZERO scaling of K-dim activations:
    `y += u_scale * (U_q @ (v_scale * (V_q @ x_rot)))`
    """
    M, R = U.shape
    _, K = V.shape
    device = U.device
    if uv_dtype == "fp16":
        U_q = U.to(torch.float32).clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
        V_q = V.to(torch.float32).clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
        return U_q, V_q, None, None

    if R == 0:
        dt = torch.int8 if uv_dtype == "int8" else torch.float8_e4m3fn
        return (
            torch.empty((M, 0), dtype=dt, device=device),
            torch.empty((0, K), dtype=dt, device=device),
            torch.empty((M,), dtype=torch.float16, device=device),
            torch.empty((0,), dtype=torch.float16, device=device),
        )

    U_f = U.to(torch.float32)
    V_f = V.to(torch.float32)

    if uv_dtype == "int8":
        qmax = 127.0
        u_sc = (U_f.abs().amax(dim=1) / qmax).clamp(1e-7, 65504.0).to(torch.float16)
        v_sc = (V_f.abs().amax(dim=1) / qmax).clamp(1e-7, 65504.0).to(torch.float16)
        U_q = torch.round(U_f / u_sc.to(torch.float32).unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        V_q = torch.round(V_f / v_sc.to(torch.float32).unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        return U_q, V_q, u_sc.contiguous(), v_sc.contiguous()

    if uv_dtype == "fp8":
        qmax = 448.0
        u_sc = (U_f.abs().amax(dim=1) / qmax).clamp(1e-7, 65504.0).to(torch.float16)
        v_sc = (V_f.abs().amax(dim=1) / qmax).clamp(1e-7, 65504.0).to(torch.float16)
        U_q = (U_f / u_sc.to(torch.float32).unsqueeze(1)).clamp(-qmax, qmax).to(torch.float8_e4m3fn).contiguous()
        V_q = (V_f / v_sc.to(torch.float32).unsqueeze(1)).clamp(-qmax, qmax).to(torch.float8_e4m3fn).contiguous()
        return U_q, V_q, u_sc.contiguous(), v_sc.contiguous()

    raise ValueError(f"Unsupported uv_dtype={uv_dtype!r}; expected 'fp16', 'int8', or 'fp8'")


def dequantize_uv(
    U: torch.Tensor,
    V: torch.Tensor,
    u_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize U [M, R], V [R, K] (fp16, int8, or fp8_e4m3fn) to floating-point master tensors."""
    U_f = U.to(torch.float32)
    V_f = V.to(torch.float32)
    if u_scale is not None and U.shape[1] > 0:
        U_f = U_f * u_scale.to(device=U.device, dtype=torch.float32).unsqueeze(1)
    if v_scale is not None and V.shape[0] > 0:
        V_f = V_f * v_scale.to(device=V.device, dtype=torch.float32).unsqueeze(1)
    return U_f.to(dtype), V_f.to(dtype)


def fake_quantize_uv_ste(
    U: torch.Tensor,
    V: torch.Tensor,
    *,
    uv_dtype: UVDtype = "int8",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Straight-Through Estimator (STE) fake-quantization for INT8/FP8 QAT distillation of U, V.

    Forward pass uses exact `quantize_uv` -> `dequantize_uv` values; backward pass passes
    gradients straight through to master FP16/BF16/FP32 `U` and `V` (distillation hook).
    """
    if uv_dtype == "fp16" or U.shape[1] == 0:
        return U, V
    with torch.no_grad():
        U_q, V_q, u_sc, v_sc = quantize_uv(U.detach(), V.detach(), uv_dtype=uv_dtype)
        U_dq, V_dq = dequantize_uv(U_q, V_q, u_sc, v_sc, dtype=U.dtype)
    U_ste = U + (U_dq - U).detach()
    V_ste = V + (V_dq - V).detach()
    return U_ste, V_ste


def _safe_quantile(x_flat: torch.Tensor, q: float, max_samples: int = 2_000_000) -> float:
    """Compute quantile without triggering PyTorch's 2^24 element limit."""
    n = x_flat.numel()
    if n == 0:
        return 0.0
    if q <= 0.0:
        return float(x_flat.min().item())
    if q >= 1.0:
        return float(x_flat.max().item())

    if n > max_samples:
        step = max(1, n // max_samples)
        sample = x_flat[::step]
    else:
        sample = x_flat

    k = int(round(q * (sample.numel() - 1))) + 1
    k = max(1, min(sample.numel(), k))
    return float(torch.kthvalue(sample, k).values.item())


def _normalize_hessian(
    h_diag: torch.Tensor | None,
    K: int,
    device: torch.device,
    ridge: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized diagonal Hessian `h_norm` (mean=1) and `h_sqrt = sqrt(h_norm)`."""
    if h_diag is None:
        ones = torch.ones((K,), dtype=torch.float32, device=device)
        return ones, ones

    h = h_diag.to(device=device, dtype=torch.float32).reshape(-1)
    if h.numel() != K:
        raise ValueError(f"h_diag length {h.numel()} does not match K={K}")
    h = h.clamp_min(0.0)
    mean_h = float(h.mean().item())
    if mean_h <= 0.0:
        ones = torch.ones((K,), dtype=torch.float32, device=device)
        return ones, ones

    h_norm = h / mean_h
    # Add small ridge so D^{-1/2} in weighted SVD never blows up on dead channels
    h_reg = h_norm + ridge
    h_reg = h_reg / h_reg.mean()
    return h_reg, torch.sqrt(h_reg)


def compute_weighted_svd(
    residual: torch.Tensor,
    rank: int,
    h_sqrt: torch.Tensor | None = None,
    *,
    niter: int = 4,
    oversample: int = 16,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute diagonal-Hessian weighted Rank-R FP16 SVD minimizing ||(E - U V) diag(h_sqrt)||_F.

    Uses exact SVD for small matrices and deterministic Halko-Martinsson-Tropp
    randomized subspace iteration for large matrices. Singular values and column/row
    max-abs norms are balanced symmetrically between U and V to prevent FP16
    overflow or underflow.

    Args:
        residual: Residual matrix [M, K] (float32).
        rank: Target SVD rank R >= 0.
        h_sqrt: Optional column weight vector [K] = sqrt(h_diag_norm).
        niter: Power iterations for randomized SVD (default: 4).
        oversample: Extra columns in randomized range finder (default: 16).
        seed: Deterministic RNG seed for randomized range finder.

    Returns:
        Tuple (U, V) of contiguous float16 tensors with shapes [M, R] and [R, K].
    """
    M, K = residual.shape
    device = residual.device
    if rank <= 0:
        return (
            torch.empty((M, 0), dtype=torch.float16, device=device),
            torch.empty((0, K), dtype=torch.float16, device=device),
        )

    eff_rank = min(rank, M, K)
    E_f = residual.to(torch.float32)
    if h_sqrt is not None:
        d = h_sqrt.to(device=device, dtype=torch.float32).clamp_min(1e-4)
        E_w = E_f * d.unsqueeze(0)
    else:
        d = None
        E_w = E_f

    use_exact = (min(M, K) <= 2 * eff_rank + 32) or (M * K <= 262_144)
    if use_exact:
        U_full, S_full, Vh_full = torch.linalg.svd(E_w, full_matrices=False)
        U_r = U_full[:, :eff_rank]
        S_r = S_full[:eff_rank]
        Vh_r = Vh_full[:eff_rank, :]
    else:
        q = min(eff_rank + oversample, M, K)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        omega = torch.randn((K, q), generator=gen, dtype=torch.float32).to(device)
        Y = E_w @ omega
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        for _ in range(niter):
            Z, _ = torch.linalg.qr(E_w.T @ Q, mode="reduced")
            Q, _ = torch.linalg.qr(E_w @ Z, mode="reduced")
        B = Q.T @ E_w
        Ub, S_b, Vh_b = torch.linalg.svd(B, full_matrices=False)
        U_r = Q @ Ub[:, :eff_rank]
        S_r = S_b[:eff_rank]
        Vh_r = Vh_b[:eff_rank, :]

    if d is not None:
        V_raw = Vh_r / d.unsqueeze(0)
    else:
        V_raw = Vh_r

    s_sqrt = torch.sqrt(S_r.clamp_min(0.0))
    U_f = U_r * s_sqrt.unsqueeze(0)
    V_f = V_raw * s_sqrt.unsqueeze(1)

    # Balance peak magnitudes across U and V per singular vector for clean FP16 scaling
    u_max = U_f.abs().amax(dim=0).clamp_min(1e-12)
    v_max = V_f.abs().amax(dim=1).clamp_min(1e-12)
    bal = torch.sqrt(v_max / u_max)
    U_f = U_f * bal.unsqueeze(0)
    V_f = V_f / bal.unsqueeze(1)

    if eff_rank < rank:
        U_pad = torch.zeros((M, rank), dtype=torch.float32, device=device)
        V_pad = torch.zeros((rank, K), dtype=torch.float32, device=device)
        U_pad[:, :eff_rank] = U_f
        V_pad[:eff_rank, :] = V_f
        U_f, V_f = U_pad, V_pad

    # Clamp to safe FP16 range (never produce inf/nan)
    fp16_max = 65504.0
    U_fp16 = U_f.clamp(-fp16_max, fp16_max).to(torch.float16).contiguous()
    V_fp16 = V_f.clamp(-fp16_max, fp16_max).to(torch.float16).contiguous()
    return U_fp16, V_fp16


def _ternarize_step(
    target: torch.Tensor,
    group_k: int,
    target_p0: float,
    h_norm: torch.Tensor,
    sparsity_mode: Literal["lagrangian", "per_group"] = "lagrangian",
    inner_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single alternating ternarization step solving min_{alpha, T} ||(target - alpha*T) D^{1/2}||_F^2.

    Args:
        target: Float32 tensor [M, K] (= W_rot - U @ V).
        group_k: Scale group size along K (must divide K).
        target_p0: Desired zero fraction in [0, 1).
        h_norm: Normalized diagonal Hessian [K] (positive float32).
        sparsity_mode:
        - "lagrangian": Global MSE-benefit threshold (allocates more nonzeros
        to higher-variance / higher-Hessian rows & groups, minimizing global
        MSE while simultaneously raising P(0000) via Jensen's inequality).
        - "per_group": Fixed target zero fraction inside every (row, group).
        inner_iters: Number of alternating (alpha <-> mask) coordinate updates.

    Returns:
        T: [M, K] int8 in {-1, 0, +1}
        scales: [M, K // group_k] float16
    """
    M, K = target.shape
    num_groups = K // group_k

    A = target.reshape(M, num_groups, group_k)
    abs_A = A.abs()
    H = h_norm.reshape(1, num_groups, group_k)
    H_sqrt = torch.sqrt(H)

    # Initialize per-group mask using top (1 - target_p0) weighted magnitudes
    k_zero = int(round(target_p0 * group_k))
    k_zero = max(0, min(group_k - 1, k_zero))

    weighted_abs = abs_A * H_sqrt
    if k_zero == 0:
        mask = abs_A > 0
    else:
        # kthvalue returns the k_zero-th smallest element along group_k (1-indexed)
        thresh_init = torch.kthvalue(weighted_abs, k_zero, dim=-1, keepdim=True).values
        mask = weighted_abs > thresh_init

    def _update_alpha(m_bool: torch.Tensor) -> torch.Tensor:
        m_f = m_bool.to(torch.float32)
        denom = (H * m_f).sum(dim=-1)
        numer = (H * abs_A * m_f).sum(dim=-1)
        return torch.where(denom > 0.0, numer / denom.clamp_min(1e-12), torch.zeros_like(denom))

    alpha = _update_alpha(mask)

    if sparsity_mode == "per_group":
        for _ in range(max(1, inner_iters)):
            a3 = alpha.unsqueeze(-1)
            # MSE reduction from making (i, g, k) nonzero vs zero
            benefit = H * a3 * (2.0 * abs_A - a3)
            if k_zero == 0:
                mask = benefit > 0.0
            else:
                thresh = torch.kthvalue(benefit, k_zero, dim=-1, keepdim=True).values.clamp_min(0.0)
                mask = benefit > thresh
            alpha = _update_alpha(mask)

        scales_fp16 = alpha.clamp(0.0, 65504.0).to(torch.float16)
        a3_q = scales_fp16.to(torch.float32).unsqueeze(-1)
        benefit_q = H * a3_q * (2.0 * abs_A - a3_q)
        if k_zero == 0:
            mask = (benefit_q > 0.0) & (a3_q > 0.0)
        else:
            thresh_q = torch.kthvalue(benefit_q, k_zero, dim=-1, keepdim=True).values.clamp_min(0.0)
            mask = (benefit_q > thresh_q) & (a3_q > 0.0)
        # Final closed-form least-squares scale polish for exact finalized mask
        scales_fp16 = _update_alpha(mask).clamp(0.0, 65504.0).to(torch.float16)
    elif sparsity_mode == "lagrangian":
        lam = 0.0
        for _ in range(max(1, inner_iters)):
            a3 = alpha.unsqueeze(-1)
            benefit = H * a3 * (2.0 * abs_A - a3)
            lam = max(0.0, _safe_quantile(benefit.reshape(-1), target_p0))
            mask = (benefit > lam) & (a3 > 0.0)
            alpha = _update_alpha(mask)

        # Finalize mask against FP16-quantized alpha, then apply closed-form scale polish
        scales_fp16 = alpha.clamp(0.0, 65504.0).to(torch.float16)
        a3_q = scales_fp16.to(torch.float32).unsqueeze(-1)
        benefit_q = H * a3_q * (2.0 * abs_A - a3_q)
        lam_q = max(0.0, _safe_quantile(benefit_q.reshape(-1), target_p0))
        mask = (benefit_q > lam_q) & (a3_q > 0.0)
        scales_fp16 = _update_alpha(mask).clamp(0.0, 65504.0).to(torch.float16)
    else:
        raise ValueError(f"Unknown sparsity_mode={sparsity_mode!r}; expected 'lagrangian' or 'per_group'")

    # Construct exact int8 ternary tensor in {-1, 0, +1}
    signs = torch.where(A >= 0.0, torch.ones_like(A, dtype=torch.int8), -torch.ones_like(A, dtype=torch.int8))
    T = torch.where(mask, signs, torch.zeros_like(signs)).reshape(M, K).contiguous()
    return T, scales_fp16.contiguous()


def prepare_full_hessian_factors(
    H_full: torch.Tensor,
    *,
    damp_frac: float = 0.01,
    need_gptq: bool = True,
) -> HessianFactors:
    """Compute numerically stable Cholesky factors of full rotated Hessian H = E[x_rot^T x_rot].

    Auto-escalates damping if H is near-singular so Cholesky never fails on dead channels.
    """
    if H_full.ndim != 2 or H_full.shape[0] != H_full.shape[1]:
        raise ValueError(f"Expected square H_full [K, K], got shape {tuple(H_full.shape)}")
    K = H_full.shape[0]
    device = H_full.device
    H_sym = 0.5 * (H_full.to(torch.float32) + H_full.to(torch.float32).t())
    h_diag = torch.diag(H_sym).clamp_min(0.0).clone()
    mean_diag = float(h_diag.mean().item())
    if mean_diag <= 0.0:
        eye = torch.eye(K, dtype=torch.float32, device=device)
        return HessianFactors(L_chol=eye, U_gptq=eye, h_diag=torch.ones(K, device=device), damp_frac=1.0)

    # Normalize H by mean diagonal so scale is O(1) for clean Cholesky & FP16 SVD balancing
    H_norm = H_sym / mean_diag
    diag_idx = torch.arange(K, device=device)

    tried = [damp_frac, max(damp_frac * 5.0, 0.05), 0.10, 0.25, 0.50]
    L_chol: torch.Tensor | None = None
    U_gptq: torch.Tensor | None = None
    used_damp = damp_frac

    for df in tried:
        H_d = H_norm.clone()
        H_d[diag_idx, diag_idx] += df
        try:
            L = torch.linalg.cholesky(H_d)
            if need_gptq:
                H_inv = torch.cholesky_inverse(L)
                H_inv = 0.5 * (H_inv + H_inv.t())
                U_g = torch.linalg.cholesky(H_inv, upper=True)
            else:
                U_g = torch.empty((0, 0), dtype=torch.float32, device=device)
            L_chol = L
            U_gptq = U_g
            used_damp = df
            break
        except RuntimeError:
            continue

    if L_chol is None or U_gptq is None:
        eye = torch.eye(K, dtype=torch.float32, device=device)
        return HessianFactors(L_chol=eye, U_gptq=eye, h_diag=h_diag, damp_frac=1.0)

    return HessianFactors(L_chol=L_chol, U_gptq=U_gptq, h_diag=h_diag, damp_frac=used_damp)


def compute_full_hessian_svd(
    residual: torch.Tensor,
    L_chol: torch.Tensor,
    rank: int,
    *,
    niter: int = 4,
    oversample: int = 16,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact full-Hessian weighted Rank-R FP16 SVD minimizing ||(E - U V) L_chol||_F.

    Captures correlated off-diagonal activation covariance introduced by Block-256 Hadamard
    rotation of heavy-tailed LLM activation channels

    Steps:
    1. E_H = E @ L_chol
    2. Truncated rank-R SVD: E_H ≈ U_r diag(S_r) Vh_r
    3. Triangular solve: V_raw @ L_chol = Vh_r <=> L_chol.T @ V_raw.T = Vh_r.T
    4. Balance peak magnitudes of U and V and cast to FP16.
    """
    M, K = residual.shape
    device = residual.device
    if rank <= 0:
        return (
            torch.empty((M, 0), dtype=torch.float16, device=device),
            torch.empty((0, K), dtype=torch.float16, device=device),
        )

    eff_rank = min(rank, M, K)
    E_f = residual.to(torch.float32)
    L_f = L_chol.to(device=device, dtype=torch.float32)
    E_H = E_f @ L_f

    use_exact = (min(M, K) <= 2 * eff_rank + 32) or (M * K <= 262_144)
    if use_exact:
        U_full, S_full, Vh_full = torch.linalg.svd(E_H, full_matrices=False)
        U_r = U_full[:, :eff_rank]
        S_r = S_full[:eff_rank]
        Vh_r = Vh_full[:eff_rank, :]
    else:
        q = min(eff_rank + oversample, M, K)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        omega = torch.randn((K, q), generator=gen, dtype=torch.float32).to(device)
        Y = E_H @ omega
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        for _ in range(niter):
            Z, _ = torch.linalg.qr(E_H.T @ Q, mode="reduced")
            Q, _ = torch.linalg.qr(E_H @ Z, mode="reduced")
        B = Q.T @ E_H
        Ub, S_b, Vh_b = torch.linalg.svd(B, full_matrices=False)
        U_r = Q @ Ub[:, :eff_rank]
        S_r = S_b[:eff_rank]
        Vh_r = Vh_b[:eff_rank, :]

    # Solve L_f.T @ V_raw.T = Vh_r.T (L_f.T is upper triangular)
    V_raw = torch.linalg.solve_triangular(L_f.t(), Vh_r.t(), upper=True).t()

    s_sqrt = torch.sqrt(S_r.clamp_min(0.0))
    U_f = U_r * s_sqrt.unsqueeze(0)
    V_f = V_raw * s_sqrt.unsqueeze(1)

    u_max = U_f.abs().amax(dim=0).clamp_min(1e-12)
    v_max = V_f.abs().amax(dim=1).clamp_min(1e-12)
    bal = torch.sqrt(v_max / u_max)
    U_f = U_f * bal.unsqueeze(0)
    V_f = V_f / bal.unsqueeze(1)

    if eff_rank < rank:
        U_pad = torch.zeros((M, rank), dtype=torch.float32, device=device)
        V_pad = torch.zeros((rank, K), dtype=torch.float32, device=device)
        U_pad[:, :eff_rank] = U_f
        V_pad[:eff_rank, :] = V_f
        U_f, V_f = U_pad, V_pad

    fp16_max = 65504.0
    U_fp16 = U_f.clamp(-fp16_max, fp16_max).to(torch.float16).contiguous()
    V_fp16 = V_f.clamp(-fp16_max, fp16_max).to(torch.float16).contiguous()
    return U_fp16, V_fp16


def _gptq_sparse_ternarize_step(
    target: torch.Tensor,
    U_gptq: torch.Tensor,
    group_k: int,
    target_p0: float,
    *,
    sparsity_mode: Literal["lagrangian", "per_group"] = "lagrangian",
    inner_iters: int = 3,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-128 GPTQ error-compensated sparse ternarization using H^{-1} Cholesky factor U_gptq.

    Uses the exact OBS conditional curvature 1 / U_gptq[j, j]^2 for both scale initialization
    and sparse ternary thresholding, with per-block adaptive Lagrangian threshold so actual_p0
    tracks target_p0 tightly even after error feedback.
    """
    M, K = target.shape
    device = target.device
    U_g = U_gptq.to(device=device, dtype=torch.float32)
    u_diag = torch.diag(U_g).clamp_min(1e-12)
    curv = 1.0 / (u_diag * u_diag)

    # Initialize group scales using OBS conditional curvature as diagonal weights
    h_curv_norm, _ = _normalize_hessian(curv, K, device)
    _, scales_fp16 = _ternarize_step(
        target=target,
        group_k=group_k,
        target_p0=target_p0,
        h_norm=h_curv_norm,
        sparsity_mode=sparsity_mode,
        inner_iters=inner_iters,
    )
    scales_f = scales_fp16.to(torch.float32)  # [M, K // group_k]

    W_work = target.clone()
    T_out = torch.zeros((M, K), dtype=torch.int8, device=device)

    for b0 in range(0, K, block_size):
        b1 = min(K, b0 + block_size)
        bw = b1 - b0
        W_blk = W_work[:, b0:b1].clone()
        U_blk = U_g[b0:b1, b0:b1]
        curv_blk = curv[b0:b1]

        # Compute adaptive OBS threshold on current post-feedback block so sparsity stays locked to target_p0
        g_start = b0 // group_k
        g_end = (b1 - 1) // group_k
        if g_start == g_end:
            a_blk = scales_f[:, g_start : g_start + 1]  # [M, 1]
        else:
            col_groups = torch.arange(b0, b1, device=device) // group_k
            a_blk = scales_f[:, col_groups]  # [M, bw]

        ben_blk = curv_blk.unsqueeze(0) * a_blk * (2.0 * W_blk.abs() - a_blk)
        lam_blk = max(0.0, _safe_quantile(ben_blk.reshape(-1), target_p0))

        # Precompute exact equivalent magnitude threshold once per 128-col block:
        # curv * a * (2*|w| - a) > lam <=> |w| > 0.5 * (a + lam / (a * curv)) (for a > 0)
        denom_blk = (a_blk * curv_blk.unsqueeze(0)).clamp_min(1e-30)
        tau_blk = torch.where(
            a_blk > 0.0,
            0.5 * (a_blk + lam_blk / denom_blk),
            torch.full_like(W_blk, float("inf")),
        )
        inv_d_list = (1.0 / u_diag[b0:b1]).tolist()
        col_grp_list = [(b0 + j) // group_k for j in range(bw)]

        T_blk_f = torch.empty_like(W_blk)
        Err = torch.empty_like(W_blk)
        for j in range(bw):
            w_j = W_blk[:, j]
            a_j = scales_f[:, col_grp_list[j]]
            keep = w_j.abs() > tau_blk[:, j]
            # Branchless zero-alloc {-1.0, 0.0, +1.0} with tie-break w_j == 0 -> +1 (unreachable since tau >= 0)
            t_f = torch.where(keep, torch.where(w_j >= 0.0, 1.0, -1.0), 0.0)
            T_blk_f[:, j] = t_f
            err_j = (w_j - a_j * t_f) * inv_d_list[j]
            Err[:, j] = err_j
            if j + 1 < bw:
                W_blk[:, j + 1 :].addr_(err_j, U_blk[j, j + 1 :], alpha=-1.0)

        T_out[:, b0:b1] = T_blk_f.to(torch.int8)
        if b1 < K:
            W_work[:, b1:].addmm_(Err, U_g[b0:b1, b1:], beta=1.0, alpha=-1.0)

    return T_out.contiguous(), scales_fp16.contiguous()


def reconstruct_rotated_weight(
    T: torch.Tensor,
    scales: torch.Tensor,
    U: torch.Tensor | None = None,
    V: torch.Tensor | None = None,
    group_k: int | None = None,
    *,
    u_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct dense rotated approximation W_hat_rot = diag_group(scales) * T + U @ V."""
    M, K = T.shape
    num_groups = scales.shape[1]
    if group_k is None:
        group_k = K // num_groups
    if num_groups * group_k != K:
        raise ValueError(f"scales shape {tuple(scales.shape)} incompatible with K={K}, group_k={group_k}")

    W_hat = (
        T.to(torch.float32).reshape(M, num_groups, group_k)
        * scales.to(torch.float32).unsqueeze(-1)
    ).reshape(M, K)

    if U is not None and V is not None and U.shape[1] > 0:
        U_f, V_f = dequantize_uv(U, V, u_scale, v_scale, dtype=torch.float32)
        W_hat = W_hat + (U_f @ V_f)
    return W_hat


def alternating_sparse_ternarize(
    W_rot: torch.Tensor,
    *,
    target_p0: float = 0.75,
    group_k: int = SLAB_K,
    slab_k: int = SLAB_K,
    rank: int = 16,
    uv_dtype: UVDtype = "fp16",
    h_diag: torch.Tensor | None = None,
    H_full: torch.Tensor | None = None,
    hessian_factors: HessianFactors | None = None,
    use_gptq: bool = True,
    damp_frac: float = 0.01,
    n_iters: int = 3,
    sparsity_mode: Literal["lagrangian", "per_group"] = "lagrangian",
    inner_iters: int = 3,
    svd_niter: int = 4,
    init_svd: bool = True,
    seed: int = 0,
) -> TernarizeResult:
    """Hessian-weighted alternating sparse ternarization + Weighted Rank-R SVD residual.

    Supports both `.elut` (`slab_k=512, group_k=512, uv_dtype="fp16"`) and `.elut`
    (`slab_k=1024, group_k=1024, uv_dtype="int8"|"fp8"`), across 3 calibration tiers:
    1. Hessian-free (`h_diag=None, H_full=None, hessian_factors=None`)
    2. Diagonal Hessian (`h_diag=[K]`)
    3. Full Hessian (`H_full=[K, K]` or precomputed `hessian_factors`):
    uses Cholesky full-covariance SVD `||(E - U V) L||_F` and (when `use_gptq=True`)
    Block-128 GPTQ OBS error-compensated sparse ternarization
    """
    if W_rot.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix [M, K], got shape {tuple(W_rot.shape)}")
    M, K = W_rot.shape
    if M % WARP_M != 0:
        raise ValueError(f"M={M} must be divisible by WARP_M={WARP_M}")
    if slab_k <= 0 or slab_k % H_BLOCK != 0 or K % slab_k != 0:
        raise ValueError(f"K={K} must be divisible by slab_k={slab_k} (multiple of {H_BLOCK})")
    if group_k <= 0 or group_k % slab_k != 0 or K % group_k != 0:
        raise ValueError(
            f"group_k={group_k} must be a positive multiple of slab_k={slab_k} dividing K={K}"
        )
    if not (0.0 <= target_p0 < 1.0):
        raise ValueError(f"target_p0 must be in [0, 1), got {target_p0}")
    if rank < 0:
        raise ValueError(f"rank must be >= 0, got {rank}")
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}")

    device = W_rot.device
    W_f = W_rot.to(torch.float32).contiguous()

    factors: HessianFactors | None = hessian_factors
    if factors is None and H_full is not None:
        factors = prepare_full_hessian_factors(
            H_full.to(device=device), damp_frac=damp_frac, need_gptq=use_gptq
        )

    eff_h_diag = factors.h_diag if (factors is not None and h_diag is None) else h_diag
    h_norm, h_sqrt = _normalize_hessian(eff_h_diag, K, device)

    def _fit_svd(
        mat: torch.Tensor, step_seed: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if factors is not None:
            U_16, V_16 = compute_full_hessian_svd(
                mat, factors.L_chol, rank=rank, niter=svd_niter, seed=step_seed
            )
        else:
            U_16, V_16 = compute_weighted_svd(
                mat,
                rank=rank,
                h_sqrt=h_sqrt if eff_h_diag is not None else None,
                niter=svd_niter,
                seed=step_seed,
            )
        return quantize_uv(U_16, V_16, uv_dtype=uv_dtype)

    if rank > 0 and init_svd:
        U, V, u_scale, v_scale = _fit_svd(W_f, seed)
    else:
        U, V, u_scale, v_scale = quantize_uv(
            torch.zeros((M, rank), dtype=torch.float32, device=device),
            torch.zeros((rank, K), dtype=torch.float32, device=device),
            uv_dtype=uv_dtype,
        )

    T: torch.Tensor | None = None
    scales: torch.Tensor | None = None

    num_groups = K // group_k
    outer_steps = n_iters if rank > 0 else 1

    for it in range(outer_steps):
        if rank > 0 and (init_svd or it > 0):
            U_f, V_f = dequantize_uv(U, V, u_scale, v_scale, dtype=torch.float32)
            target = W_f - (U_f @ V_f)
        else:
            target = W_f

        if factors is not None and use_gptq and factors.U_gptq.numel() > 0:
            T, scales = _gptq_sparse_ternarize_step(
                target=target,
                U_gptq=factors.U_gptq,
                group_k=group_k,
                target_p0=target_p0,
                sparsity_mode=sparsity_mode,
                inner_iters=inner_iters,
            )
        else:
            T, scales = _ternarize_step(
                target=target,
                group_k=group_k,
                target_p0=target_p0,
                h_norm=h_norm,
                sparsity_mode=sparsity_mode,
                inner_iters=inner_iters,
            )

        if rank > 0:
            approx_ternary = (
                T.to(torch.float32).reshape(M, num_groups, group_k)
                * scales.to(torch.float32).unsqueeze(-1)
            ).reshape(M, K)
            residual = W_f - approx_ternary
            U, V, u_scale, v_scale = _fit_svd(residual, seed + it + 1)

    assert T is not None and scales is not None

    W_hat = reconstruct_rotated_weight(
        T, scales, U, V, group_k=group_k, u_scale=u_scale, v_scale=v_scale
    )
    err = W_f - W_hat
    mse = float((err * err).mean().item())
    sig_pow = float((W_f * W_f).mean().item())
    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-30) / max(mse, 1e-30))

    if factors is not None:
        L_d = factors.L_chol.to(device=device, dtype=torch.float32)
        err_h = err @ L_d
        sig_h = W_f @ L_d
        w_mse = float((err_h * err_h).mean().item())
        w_sig = float((sig_h * sig_h).mean().item())
    else:
        h_row = h_norm.unsqueeze(0)
        w_mse = float(((err * err) * h_row).mean().item())
        w_sig = float(((W_f * W_f) * h_row).mean().item())
    w_sqnr_db = 10.0 * math.log10(max(w_sig, 1e-30) / max(w_mse, 1e-30))

    actual_p0 = float((T == 0).to(torch.float32).mean().item())

    return TernarizeResult(
        T=T,
        scales=scales,
        U=U,
        V=V,
        group_k=group_k,
        rank=rank,
        target_p0=target_p0,
        actual_p0=actual_p0,
        mse=mse,
        weighted_mse=w_mse,
        sqnr_db=sqnr_db,
        weighted_sqnr_db=w_sqnr_db,
        u_scale=u_scale,
        v_scale=v_scale,
        uv_dtype=uv_dtype,
    )
