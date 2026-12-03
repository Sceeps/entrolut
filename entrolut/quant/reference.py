"""Reference CPU decoder and matvec implementation for .elut layers."""

from __future__ import annotations

import numpy as np
import torch

from entrolut.quant.format import EntroLUTLayer
from entrolut.quant.hadamard import block_hadamard_transform
from entrolut.quant.huffman import (
    SYM_TO_TRITS_NP,
    WARP_M,
    build_pair_dec_lut,
    symbols_to_trits,
)
from entrolut.quant.ternarize import dequantize_uv, reconstruct_rotated_weight

_DIGIT_TO_TRIT = np.array([0, 1, -1], dtype=np.int8)
_PAIR_IDS = np.arange(9, dtype=np.int32)
PAIR_TO_TRITS_NP: np.ndarray = np.stack(
    [_DIGIT_TO_TRIT[_PAIR_IDS % 3], _DIGIT_TO_TRIT[_PAIR_IDS // 3]], axis=1
)  # [9, 2] int8


def decode_symbols_from_elut(
    layer: EntroLUTLayer,
    *,
    use_pair_lut: bool = False,
    return_skip_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Bit-exact vectorized decoder reading directly from `.elut` slab-interleaved tensors.

    For slab_k=512 (`rle_mode == "none"`):
    Runs exact `SLAB_QUADS` lockstep iterations (`128` for `SLAB_K=512`, `256` for `SLAB_K=1024`).
    for slab_k=1024 (`rle_mode in ("ctz", "rle85")`):
    Runs the EXACT GPU zero-skip loop (`while (q < slab_quads)`):
    - `bit 15 == 1`: zero-skip `q += (entry & 0x1F)` (1..16 zero-quads skipped in 1 step)
    - `bit 15 == 0`: non-zero quad written at `q`, `q += 1`
    Works identically for BOTH `rle_mode="ctz"` and `rle_mode="rle85"` and BOTH
    `v2_pair_dec_lut` (`use_pair_lut=True`) and `v2_actlut81_dec_lut` (`use_pair_lut=False`)
    """
    slab_k = layer.slab_k
    slab_quads = slab_k // 4
    num_tiles = layer.M // WARP_M
    num_slabs = layer.K // slab_k
    total_slabs = num_tiles * num_slabs
    n_streams = total_slabs * WARP_M

    bs_u8 = layer.bitstream_data.detach().cpu().contiguous().numpy()
    assert bs_u8.size % 4 == 0, "bitstream_data must be 4-byte aligned (16-byte aligned in .elut)"
    bs_u32 = bs_u8.view("<u4")
    n_words = bs_u32.size

    slab_off = layer.slab_offsets.detach().cpu().numpy()[:, :-1].reshape(total_slabs).astype(np.int64)
    t_off = layer.thread_byte_offsets.detach().cpu().numpy().reshape(total_slabs, WARP_M).astype(np.int64)
    start_bytes = (slab_off[:, None] + t_off).reshape(n_streams)

    mask_10 = np.uint64((1 << layer.l_max) - 1)

    # Aligned-prologue 64-bit load (identical to GPU aligned-prologue 32-bit refill)
    misalign = (start_bytes & 3).astype(np.uint64)
    word_pos = start_bytes >> 2
    assert int(word_pos.max()) + 1 < n_words, "Bitstream too short for 64-bit aligned prologue"

    w0 = bs_u32[word_pos].astype(np.uint64)
    w1 = bs_u32[word_pos + 1].astype(np.uint64)
    bitbuf = ((w1 << np.uint64(32)) | w0) >> (misalign * np.uint64(8))
    bits_left = (64 - (misalign.astype(np.int32) * 8)).astype(np.int32)
    word_pos = word_pos + 2

    if layer.rle_mode == "none":
        if use_pair_lut:
            lut_u16 = build_pair_dec_lut(layer.dec_lut).detach().cpu().numpy()
        else:
            lut_u16 = layer.dec_lut.detach().cpu().numpy()

        syms_out = np.empty((n_streams, slab_quads), dtype=np.uint8)
        for q in range(slab_quads):
            need_refill = bits_left <= 32
            if np.any(need_refill):
                wp = word_pos[need_refill]
                assert int(wp.max()) < n_words, (
                    f"Speculative 32-bit refill out of bounds at quad {q}: word {int(wp.max())} >= {n_words}"
                )
                new_w = bs_u32[wp].astype(np.uint64)
                bitbuf[need_refill] |= new_w << bits_left[need_refill].astype(np.uint64)
                bits_left[need_refill] += 32
                word_pos[need_refill] += 1

            peek = (bitbuf & mask_10).astype(np.int32)
            entry = lut_u16[peek]
            if use_pair_lut:
                lo_p = (entry & 0x0F).astype(np.uint8)
                hi_p = ((entry >> 4) & 0x0F).astype(np.uint8)
                syms_out[:, q] = lo_p + np.uint8(9) * hi_p
                clen = (entry >> 8).astype(np.int32)
            else:
                syms_out[:, q] = (entry & 0x7F).astype(np.uint8)
                clen = (entry >> 7).astype(np.int32)

            bitbuf >>= clen.astype(np.uint64)
            bits_left -= clen

        out_4d = syms_out.reshape(num_tiles, num_slabs, WARP_M, slab_quads)
        if return_skip_stats:
            return out_4d, {"avg_iters_per_slab": float(slab_quads), "iters_saved_pct": 0.0}
        return out_4d

    # unified zero-skip loop (handles BOTH rle_mode="ctz" and rle_mode="rle85" identically)
    if use_pair_lut:
        lut_u16 = layer.v2_pair_dec_lut().detach().cpu().numpy()
        len_shift = 8
        skip_mask = 0x1F
    else:
        lut_u16 = layer.v2_actlut81_dec_lut().detach().cpu().numpy()
        len_shift = 7
        skip_mask = 0x7F

    # Pre-zero output array so skipped zero-quads are automatically 0
    syms_out = np.zeros((n_streams, slab_quads), dtype=np.uint8)
    q_pos = np.zeros(n_streams, dtype=np.int32)
    active_ids = np.arange(n_streams, dtype=np.int64)
    total_stream_steps = 0

    while active_ids.size > 0:
        total_stream_steps += int(active_ids.size)
        bl_a = bits_left[active_ids]
        need = bl_a <= 32
        if np.any(need):
            ref_ids = active_ids[need]
            wp = word_pos[ref_ids]
            assert int(wp.max()) < n_words, (
                f"v2 speculative 32-bit refill out of bounds: word {int(wp.max())} >= {n_words}"
            )
            new_w = bs_u32[wp].astype(np.uint64)
            bitbuf[ref_ids] |= new_w << bits_left[ref_ids].astype(np.uint64)
            bits_left[ref_ids] += 32
            word_pos[ref_ids] += 1

        bb_a = bitbuf[active_ids]
        peek = (bb_a & mask_10).astype(np.int32)
        entry = lut_u16[peek]
        clen = ((entry >> len_shift) & 0x0F).astype(np.int32)

        bitbuf[active_ids] = bb_a >> clen.astype(np.uint64)
        bits_left[active_ids] -= clen

        is_skip = (entry & 0x8000) != 0
        if np.any(is_skip):
            sk_ids = active_ids[is_skip]
            q_pos[sk_ids] += (entry[is_skip] & skip_mask).astype(np.int32)

        not_skip = ~is_skip
        if np.any(not_skip):
            nz_ids = active_ids[not_skip]
            nz_e = entry[not_skip]
            if use_pair_lut:
                sym_val = (nz_e & 0x0F).astype(np.uint8) + np.uint8(9) * ((nz_e >> 4) & 0x0F).astype(np.uint8)
            else:
                sym_val = (nz_e & 0x7F).astype(np.uint8)
            syms_out[nz_ids, q_pos[nz_ids]] = sym_val
            q_pos[nz_ids] += 1

        active_ids = active_ids[q_pos[active_ids] < slab_quads]

    out_4d = syms_out.reshape(num_tiles, num_slabs, WARP_M, slab_quads)
    if return_skip_stats:
        avg_iters = total_stream_steps / float(max(n_streams, 1))
        saved_pct = (1.0 - avg_iters / float(slab_quads)) * 100.0
        return out_4d, {
            "avg_iters_per_slab": round(avg_iters, 2),
            "slab_quads": float(slab_quads),
            "iters_saved_pct": round(saved_pct, 2),
        }
    return out_4d


def decode_trits_from_elut(layer: EntroLUTLayer, *, use_pair_lut: bool = False) -> torch.Tensor:
    """Decode packed `.elut` bitstream directly back to dense ternary matrix T [M, K] int8."""
    syms = decode_symbols_from_elut(layer, use_pair_lut=use_pair_lut)
    assert isinstance(syms, np.ndarray)
    return symbols_to_trits(syms)


def dequantize_elut_weight(
    layer: EntroLUTLayer,
    *,
    unrotate: bool = True,
    use_pair_lut: bool = False,
) -> torch.Tensor:
    """Reconstruct dense float32 weight matrix from `.elut` layer."""
    device = layer.scales.device
    T = decode_trits_from_elut(layer, use_pair_lut=use_pair_lut).to(device)
    W_hat_rot = reconstruct_rotated_weight(
        T,
        layer.scales,
        layer.U,
        layer.V,
        group_k=layer.group_k,
        u_scale=layer.u_scale,
        v_scale=layer.v_scale,
    )
    if unrotate:
        return block_hadamard_transform(W_hat_rot, block_size=layer.h_block)
    return W_hat_rot


def build_act_lut_81(x_quad: torch.Tensor) -> torch.Tensor:
    """Build 81-entry Activation LUT for 4-trit quads `x_quad` of shape [..., 4]."""
    if x_quad.shape[-1] != 4:
        raise ValueError(f"Expected last dim 4, got {tuple(x_quad.shape)}")
    trits = torch.from_numpy(SYM_TO_TRITS_NP).to(device=x_quad.device, dtype=x_quad.dtype)
    return torch.matmul(x_quad, trits.t())


def build_pair_act_luts(x_quad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 9+9 pair-split Activation LUTs `(lo_lut [..., 9], hi_lut [..., 9])` for `x_quad` [..., 4]."""
    if x_quad.shape[-1] != 4:
        raise ValueError(f"Expected last dim 4, got {tuple(x_quad.shape)}")
    pair_trits = torch.from_numpy(PAIR_TO_TRITS_NP).to(device=x_quad.device, dtype=x_quad.dtype)
    lo_lut = torch.matmul(x_quad[..., 0:2], pair_trits.t())
    hi_lut = torch.matmul(x_quad[..., 2:4], pair_trits.t())
    return lo_lut, hi_lut


def entrolut_matvec_ref(
    layer: EntroLUTLayer,
    x: torch.Tensor,
    *,
    use_pair_lut: bool = False,
    act_lut_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Golden reference matvec `y = x @ W_hat^T (+ bias)` executing directly on `.elut` tensors.

    Follows the exact fused GPU execution pipeline:
    1. Online block-256 FWHT on `x`: `x_rot = blkdiag(H_256) @ x`
    2. Direct LSB-first 10-bit peek decode of `layer.bitstream_data` (with zero-skip for slab_k=1024)
    3. Per-quad `ActLUT[81]` (or `PairLUT[9] + PairLUT[9]`) lookup & FP32 accumulation
    4. Single scale multiply per slab: `acc += scales[m, group_idx] * slab_acc`
    5. Low-rank SVD epilogue (supports FP16, INT8, and FP8 `U, V` with `u_scale[M], v_scale[R]`):
    `y += u_scale * ((x_rot @ V_q^T) * v_scale @ U_q^T)`
    6. Optional bias add
    """
    if x.shape[-1] != layer.K:
        raise ValueError(f"Input last dim {x.shape[-1]} != layer.K={layer.K}")

    orig_shape = x.shape[:-1]
    orig_dtype = x.dtype
    device = x.device
    x_2d = x.reshape(-1, layer.K).to(torch.float32)
    B = x_2d.shape[0]

    x_rot = block_hadamard_transform(x_2d, block_size=layer.h_block)

    slab_k = layer.slab_k
    slab_quads = slab_k // 4
    num_slabs = layer.K // slab_k
    slabs_per_group = layer.group_k // slab_k

    syms_np = decode_symbols_from_elut(layer, use_pair_lut=use_pair_lut)
    assert isinstance(syms_np, np.ndarray)
    syms_t = torch.from_numpy(syms_np).to(device=device, dtype=torch.long)

    x_quads = x_rot.reshape(B, num_slabs, slab_quads, 4).to(act_lut_dtype)
    scales_f = layer.scales.to(device=device, dtype=torch.float32)

    y_acc = torch.zeros((B, layer.M), dtype=torch.float32, device=device)
    quad_idx = torch.arange(slab_quads, device=device)

    if use_pair_lut:
        lo_luts, hi_luts = build_pair_act_luts(x_quads)
        lo_luts_f = lo_luts.to(torch.float32)
        hi_luts_f = hi_luts.to(torch.float32)
        lo_sym = syms_t % 9
        hi_sym = syms_t // 9
        for s in range(num_slabs):
            group_idx = s // slabs_per_group
            lo_s = lo_sym[:, s, :, :].reshape(layer.M, slab_quads)
            hi_s = hi_sym[:, s, :, :].reshape(layer.M, slab_quads)
            alpha_s = scales_f[:, group_idx]
            for b in range(B):
                vals = lo_luts_f[b, s, quad_idx, lo_s] + hi_luts_f[b, s, quad_idx, hi_s]
                y_acc[b] += alpha_s * vals.sum(dim=1)
    else:
        act_luts = build_act_lut_81(x_quads).to(torch.float32)
        for s in range(num_slabs):
            group_idx = s // slabs_per_group
            sym_s = syms_t[:, s, :, :].reshape(layer.M, slab_quads)
            alpha_s = scales_f[:, group_idx]
            for b in range(B):
                vals = act_luts[b, s, quad_idx, sym_s]
                y_acc[b] += alpha_s * vals.sum(dim=1)

    # Low-rank SVD epilogue: exact support for FP16, INT8, and FP8 U, V
    if layer.rank > 0:
        U_f, V_f = dequantize_uv(
            layer.U.to(device),
            layer.V.to(device),
            layer.u_scale.to(device) if layer.u_scale is not None else None,
            layer.v_scale.to(device) if layer.v_scale is not None else None,
            dtype=torch.float32,
        )
        tmp = x_rot @ V_f.t()
        y_acc = y_acc + tmp @ U_f.t()

    if layer.bias is not None:
        y_acc = y_acc + layer.bias.to(device=device, dtype=torch.float32).unsqueeze(0)

    return y_acc.reshape(*orig_shape, layer.M).to(orig_dtype)
