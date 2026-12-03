"""Normalized Sylvester block Walsh-Hadamard transform (FWHT)."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch

H_BLOCK: int = 256

# Cache normalized Sylvester Hadamard matrices per (block_size, device_str, dtype)
_HADAMARD_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def hadamard_matrix(
    block_size: int = H_BLOCK,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the normalized Sylvester Walsh-Hadamard matrix of shape [block_size, block_size].

    Cached per (block_size, device, dtype). Entries are +/- (1 / sqrt(block_size)).
    """
    if not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be a power of 2, got {block_size}")

    dev = torch.device("cpu") if device is None else torch.device(device)
    key = (block_size, str(dev), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached

    # Build Sylvester matrix on CPU in float32 via Kronecker doubling
    h = torch.ones((1, 1), dtype=torch.float32)
    cur = 1
    while cur < block_size:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
        cur *= 2

    h = h * (1.0 / math.sqrt(block_size))
    h = h.to(device=dev, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def fwht_butterfly(
    x: torch.Tensor,
    block_size: int = H_BLOCK,
    *,
    normalize: bool = True,
) -> torch.Tensor:
    """Pure radix-2 butterfly block Walsh-Hadamard transform along the last dimension.

    Matches `x @ blkdiag(H_block_size)` bit-for-bit (up to FP rounding).
    Accumulates in float32 if input is float16/bfloat16 for numerical accuracy,
    then casts back to input dtype.

    Args:
        x: Tensor of shape [..., K] with K % block_size == 0.
        block_size: Power-of-two block size (default: 256).
        normalize: If True, multiply by 1 / sqrt(block_size) so transform is orthogonal.

    Returns:
        Transformed tensor of identical shape and dtype as `x`.
    """
    if not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    if x.shape[-1] % block_size != 0:
        raise ValueError(
            f"Last dimension K={x.shape[-1]} must be divisible by block_size={block_size}"
        )

    orig_shape = x.shape
    orig_dtype = x.dtype
    compute_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype

    y = x.to(compute_dtype).reshape(-1, block_size)
    n_blocks = y.shape[0]
    step = 1
    while step < block_size:
        y_view = y.reshape(n_blocks, block_size // (2 * step), 2, step)
        a = y_view[:, :, 0, :]
        b = y_view[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(n_blocks, block_size)
        step <<= 1

    if normalize:
        y = y * (1.0 / math.sqrt(block_size))

    return y.reshape(orig_shape).to(orig_dtype)


def block_hadamard_transform(
    x: torch.Tensor,
    block_size: int = H_BLOCK,
    *,
    use_matmul: bool | None = None,
) -> torch.Tensor:
    """Fast orthogonal normalized block Walsh-Hadamard transform along the last dimension.

    Because H is symmetric (H == H^T) and self-inverse (H @ H == I):
    - Offline weight rotation: W_rot = block_hadamard_transform(W) == W @ blkdiag(H_256)
    - Online input rotation: x_rot = block_hadamard_transform(x) == x @ blkdiag(H_256)
    - Inverse rotation: block_hadamard_transform(W_rot) == W

    Uses a single BLAS/cuBLAS GEMM against the cached `block_size x block_size`
    Hadamard matrix by default for `block_size <= 512` (much faster than 8 eager
    PyTorch butterfly launches on both CPU and GPU), and falls back to the radix-2
    butterfly for larger block sizes or when `use_matmul=False`.

    Args:
        x: Tensor of shape [..., K] with K % block_size == 0.
        block_size: Power-of-two block size (default: 256).
        use_matmul: Override execution backend (True=GEMM, False=butterfly, None=auto).

    Returns:
        Rotated tensor of identical shape and dtype as `x`.
    """
    if not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    if x.shape[-1] % block_size != 0:
        raise ValueError(
            f"Last dimension K={x.shape[-1]} must be divisible by block_size={block_size}"
        )

    if use_matmul is None:
        use_matmul = block_size <= 512

    if not use_matmul:
        return fwht_butterfly(x, block_size=block_size, normalize=True)

    orig_shape = x.shape
    orig_dtype = x.dtype
    compute_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype

    h_mat = hadamard_matrix(block_size, device=x.device, dtype=compute_dtype)
    y = x.to(compute_dtype).reshape(-1, block_size) @ h_mat
    return y.reshape(orig_shape).to(orig_dtype)
