"""4-trit symbol mapping, Package-Merge canonical Huffman (L_max=10), and slab packing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

WARP_M: int = 32
SLAB_K: int = 512               # slab_k=512 default slab width
SLAB_K_V2: int = 1024           # v2 default slab width (halves metadata overhead)
SLAB_QUADS: int = SLAB_K // 4   # 128 (slab_k=512 default)
NUM_SYMBOLS: int = 81           # 3^4 base 4-trit symbols
NUM_SYMBOLS_RLE85: int = 85     # 81 + {81:2x, 82:4x, 83:8x, 84:16x} zero-quad RLE
L_MAX: int = 10
LUT_SIZE: int = 1 << L_MAX      # 1024
SLAB_ALIGN_BYTES: int = 16
SLAB_GUARD_BYTES: int = 8
SLAB_GUARD_BYTES_V2: int = 16   # Guarantees safe aligned-prologue 64b+32b refills even on 1-byte RLE slabs

RLE_RUN_MAP: dict[int, int] = {81: 2, 82: 4, 83: 8, 84: 16}
RleMode = Literal["none", "ctz", "rle85"]


def _build_sym_to_trits() -> np.ndarray:
    digit_to_trit = np.array([0, 1, -1], dtype=np.int8)
    syms = np.arange(NUM_SYMBOLS, dtype=np.int32)
    d0 = syms % 3
    d1 = (syms // 3) % 3
    d2 = (syms // 9) % 3
    d3 = (syms // 27) % 3
    return np.stack(
        [digit_to_trit[d0], digit_to_trit[d1], digit_to_trit[d2], digit_to_trit[d3]],
        axis=1,
    )


SYM_TO_TRITS_NP: np.ndarray = _build_sym_to_trits()  # [81, 4] int8


@dataclass
class HuffmanCodebook:
    """Canonical LSB-first length-limited Huffman codebook over 81 (or 85 RLE) symbols."""

    code_lens: np.ndarray    # [num_symbols] uint8 (0 for unused, 1..L_MAX for active)
    lsb_codes: np.ndarray    # [num_symbols] uint16 (LSB-first code bits)
    dec_lut: torch.Tensor    # [1024] torch.uint16: (code_len << 7) | sym_id
    l_max: int = L_MAX
    num_symbols: int = NUM_SYMBOLS
    entropy_bits_per_sym: float = 0.0
    avg_bits_per_sym: float = 0.0


@dataclass
class PackedSlabs:
    """Slab-interleaved compressed bitstream tensors for `.elut`."""

    bitstream_data: torch.Tensor       # 1D uint8, len % 16 == 0
    slab_offsets: torch.Tensor         # [M//32, K//slab_k + 1] uint32, every entry % 16 == 0
    thread_byte_offsets: torch.Tensor  # [M//32, K//slab_k, 32] uint16
    dec_lut: torch.Tensor              # [1024] uint16
    codebook: HuffmanCodebook
    max_slab_bytes: int
    thread_align_bytes: int
    slab_guard_bytes: int
    slab_k: int = SLAB_K
    rle_mode: str = "none"
    total_tokens_encoded: int = 0      # Total Huffman symbols emitted (equals M*K/4 unless rle85)


def trits_to_symbols(T: torch.Tensor, *, slab_k: int = SLAB_K) -> np.ndarray:
    """Map ternary weight matrix T [M, K] in {-1, 0, +1} to 4-trit symbol IDs [M//32, K//slab_k, 32, slab_k//4].

    Deterministic mapping:
    digit(0)=0, digit(+1)=1, digit(-1)=2
    sym = d0 + 3*d1 + 9*d2 + 27*d3 in [0..80]
    """
    if T.ndim != 2:
        raise ValueError(f"Expected 2D tensor [M, K], got shape {tuple(T.shape)}")
    if slab_k <= 0 or slab_k % 4 != 0:
        raise ValueError(f"slab_k must be a positive multiple of 4, got {slab_k}")
    M, K = T.shape
    if M % WARP_M != 0 or K % slab_k != 0:
        raise ValueError(f"Shape ({M}, {K}) must satisfy M % {WARP_M} == 0 and K % {slab_k} == 0")

    T_i8 = T.detach()
    if T_i8.dtype != torch.int8:
        T_i8 = T_i8.to(torch.int8)

    digits = torch.where(
        T_i8 < 0, torch.tensor(2, dtype=torch.int8, device=T_i8.device), T_i8
    ).to(torch.uint8)
    num_tiles = M // WARP_M
    num_slabs = K // slab_k
    slab_quads = slab_k // 4
    d5 = digits.reshape(num_tiles, WARP_M, num_slabs, slab_quads, 4).permute(0, 2, 1, 3, 4)
    syms = d5[..., 0] + 3 * d5[..., 1] + 9 * d5[..., 2] + 27 * d5[..., 3]
    return syms.contiguous().cpu().numpy()


def symbols_to_trits(syms: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Inverse of `trits_to_symbols`: map [num_tiles, num_slabs, 32, slab_quads] uint8 -> [M, K] int8."""
    if isinstance(syms, torch.Tensor):
        syms_np = syms.detach().cpu().numpy()
    else:
        syms_np = np.asarray(syms)
    if syms_np.ndim != 4 or syms_np.shape[2] != WARP_M:
        raise ValueError(f"Expected shape [num_tiles, num_slabs, 32, slab_quads], got {syms_np.shape}")

    num_tiles, num_slabs, _, slab_quads = syms_np.shape
    slab_k = slab_quads * 4
    trits = SYM_TO_TRITS_NP[syms_np].transpose(0, 2, 1, 3, 4).reshape(num_tiles * WARP_M, num_slabs * slab_k)
    return torch.from_numpy(np.ascontiguousarray(trits))


def rle85_encode_streams(syms_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Greedy 85-symbol RLE zero-quad encoder over `[N_streams, Q]` uint8 symbol streams.

    Replaces contiguous runs of symbol `0` (0,0,0,0) inside each row stream with greedy
    power-of-two zero-run meta-symbols:
    84 -> 16x zero-quad, 83 -> 8x, 82 -> 4x, 81 -> 2x, 0 -> 1x.
    Never crosses slab boundaries (each stream of length `Q` is encoded independently).

    Returns:
        `(padded_syms [N_streams, max_len] uint8, stream_lens [N_streams] int32)`
        where trailing entries beyond `stream_lens[i]` are padded with `0` (ignored via mask).
    """
    n_streams, Q = syms_2d.shape
    if n_streams == 0:
        return np.zeros((0, 0), dtype=np.uint8), np.zeros((0,), dtype=np.int32)

    # Vectorized boundary extraction across all streams using a non-zero sentinel column
    pad = np.empty((n_streams, Q + 1), dtype=np.uint8)
    pad[:, :Q] = syms_2d
    pad[:, Q] = 255  # sentinel guarantees every zero run terminates within its stream
    flat = pad.ravel()
    is_zero = flat == 0

    # Fast path: build per-stream encoded arrays using transition indices (C-speed NumPy)
    # Find transitions into/out of zero runs across the flattened buffer
    diff = np.diff(is_zero.astype(np.int8), prepend=0, append=0)
    z_starts = np.flatnonzero(diff == 1)
    z_ends = np.flatnonzero(diff == -1)

    # Replace runs in-place into an output buffer + keep-mask (vectorized, ZERO per-symbol Python loop)
    # Every zero run of length `L` starting at `s` replaces `L` zeros with <= ceil(L/16)+4 tokens
    # which ALWAYS satisfies `out_len <= L`, so it fits in-place inside `flat[s : s + L]`
    out_buf = flat.copy()
    keep = np.ones(flat.size, dtype=np.bool_)
    # Exclude sentinel columns from keep
    keep[Q :: Q + 1] = False

    if z_starts.size > 0:
        run_lens = z_ends - z_starts
        # Only runs of length >= 2 need modification (runs of length 1 are already sym 0 with keep=True)
        multi = run_lens >= 2
        ms = z_starts[multi]
        mr = run_lens[multi]
        if ms.size > 0:
            # First mark all positions of multi-zero runs as keep=False, then write back greedy tokens
            # Group by run length or write iteratively by powers of two (at most Q//16 + 4 vector steps)
            # Mark positions inside multi-zero runs False using prefix-sum trick:
            delta = np.zeros(flat.size + 1, dtype=np.int32)
            delta[ms] += 1
            delta[ms + mr] -= 1
            in_multi = np.cumsum(delta[:-1]) > 0
            keep[in_multi] = False

            pos = ms.copy()
            rem = mr.copy()
            # Emit 16x tokens while any run >= 16
            while True:
                m16 = rem >= 16
                if not np.any(m16):
                    break
                p16 = pos[m16]
                out_buf[p16] = 84
                keep[p16] = True
                pos[m16] += 1
                rem[m16] -= 16
            # Emit 8x, 4x, 2x, 1x at most once each
            for rl, sym_id in ((8, 83), (4, 82), (2, 81), (1, 0)):
                mk = rem >= rl
                if np.any(mk):
                    pk = pos[mk]
                    out_buf[pk] = sym_id
                    keep[pk] = True
                    pos[mk] += 1
                    rem[mk] -= rl

    keep_2d = keep.reshape(n_streams, Q + 1)
    stream_lens = keep_2d.sum(axis=1, dtype=np.int32)
    max_len = int(stream_lens.max()) if n_streams > 0 else 0

    # Scatter kept tokens cleanly into dense [N_streams, max_len] array
    padded = np.zeros((n_streams, max_len), dtype=np.uint8)
    if max_len > 0:
        # Column index within each row for every kept element
        row_ids = np.repeat(np.arange(n_streams, dtype=np.int64), stream_lens)
        # Compute 0..len[r]-1 per row in pure vectorized NumPy
        starts = np.cumsum(stream_lens, dtype=np.int64) - stream_lens
        total_kept = int(stream_lens.sum())
        col_ids = np.arange(total_kept, dtype=np.int64) - np.repeat(starts, stream_lens)
        padded[row_ids, col_ids] = out_buf[keep]

    return padded, stream_lens


def _reverse_bits(code: int, length: int) -> int:
    """Reverse the lowest `length` bits of integer `code`."""
    rev = 0
    for _ in range(length):
        rev = (rev << 1) | (code & 1)
        code >>= 1
    return rev


def package_merge_code_lengths(counts: np.ndarray, l_max: int = L_MAX) -> np.ndarray:
    """Exact Package-Merge algorithm (Larmore & Hirschberg) for length-limited prefix code.

    Given symbol frequency counts of length N (81 or 85), computes optimal integer
    code lengths `lens[s]` minimizing sum(counts[s] * lens[s]) subject to:
    - lens[s] == 0 iff counts[s] == 0 (except degenerate 1-active-symbol case)
    - 1 <= lens[s] <= l_max for active symbols
    - sum_{active s} 2^{-lens[s]} == 1 (exact Kraft equality)
    """
    counts_i64 = np.asarray(counts, dtype=np.int64).reshape(-1)
    n_total = counts_i64.size
    if np.any(counts_i64 < 0):
        raise ValueError("Symbol counts must be non-negative")

    active = [i for i in range(n_total) if counts_i64[i] > 0]
    n_active = len(active)
    lens = np.zeros(n_total, dtype=np.uint8)

    if n_active == 0:
        lens[0] = 1
        if n_total > 1:
            lens[1] = 1
        return lens

    if n_active == 1:
        s0 = active[0]
        s1 = 1 if s0 == 0 else 0
        lens[s0] = 1
        lens[s1] = 1
        return lens

    if n_active > (1 << l_max):
        raise ValueError(f"Cannot encode {n_active} active symbols with l_max={l_max}")

    base_items: list[tuple[int, list[int]]] = sorted(
        [(int(counts_i64[s]), [s]) for s in active],
        key=lambda x: (x[0], x[1][0]),
    )

    current: list[tuple[int, list[int]]] = list(base_items)
    for _level in range(1, l_max):
        packages: list[tuple[int, list[int]]] = []
        n_pairs = len(current) // 2
        for j in range(n_pairs):
            w0, syms0 = current[2 * j]
            w1, syms1 = current[2 * j + 1]
            packages.append((w0 + w1, syms0 + syms1))
        merged: list[tuple[int, list[int]]] = []
        i, j = 0, 0
        nb, npkg = len(base_items), len(packages)
        while i < nb and j < npkg:
            if base_items[i][0] <= packages[j][0]:
                merged.append(base_items[i])
                i += 1
            else:
                merged.append(packages[j])
                j += 1
        if i < nb:
            merged.extend(base_items[i:])
        if j < npkg:
            merged.extend(packages[j:])
        current = merged

    n_take = 2 * n_active - 2
    assert len(current) >= n_take, f"Package-Merge produced {len(current)} < {n_take} items"
    for _w, syms_list in current[:n_take]:
        for s in syms_list:
            lens[s] += 1

    kraft = 0
    for s in active:
        assert 1 <= lens[s] <= l_max, f"Invalid code length {lens[s]} for symbol {s}"
        kraft += 1 << (l_max - int(lens[s]))
    assert kraft == (1 << l_max), f"Kraft sum mismatch: {kraft} != {1 << l_max}"

    return lens


def build_huffman_codebook(counts: np.ndarray, l_max: int = L_MAX) -> HuffmanCodebook:
    """Build exact Package-Merge L_max=10 canonical LSB-first Huffman codebook and dec_lut[1024].

    Supports both 81-symbol (slab-512/1024-ctz) and 85-symbol (rle85) alphabets (`N <= 127`):
    `dec_lut[peek_10bit] = (code_len << 7) | sym_id` (uint16, length 2^l_max = 1024).
    """
    counts_i64 = np.asarray(counts, dtype=np.int64).reshape(-1)
    n_syms = counts_i64.size
    if n_syms not in (NUM_SYMBOLS, NUM_SYMBOLS_RLE85):
        raise ValueError(f"Expected {NUM_SYMBOLS} or {NUM_SYMBOLS_RLE85} symbol counts, got {n_syms}")

    code_lens = package_merge_code_lengths(counts_i64, l_max=l_max)
    lut_size = 1 << l_max

    active_sorted = sorted(
        [(int(code_lens[s]), s) for s in range(n_syms) if code_lens[s] > 0]
    )

    lsb_codes = np.zeros(n_syms, dtype=np.uint16)
    dec_lut_np = np.zeros(lut_size, dtype=np.uint16)
    filled = np.zeros(lut_size, dtype=np.bool_)

    code = 0
    prev_len = 0
    for length, sym in active_sorted:
        code <<= (length - prev_len)
        lsb = _reverse_bits(code, length)
        lsb_codes[sym] = np.uint16(lsb)

        entry = np.uint16((length << 7) | sym)
        stride = 1 << length
        indices = np.arange(lsb, lut_size, stride, dtype=np.int32)
        assert not np.any(filled[indices]), f"Prefix collision detected for symbol {sym}"
        dec_lut_np[indices] = entry
        filled[indices] = True

        code += 1
        prev_len = length

    assert bool(np.all(filled)), "dec_lut is not 100% populated (incomplete prefix tree)"

    total_syms = int(counts_i64.sum())
    if total_syms > 0:
        probs = counts_i64[counts_i64 > 0] / float(total_syms)
        entropy = float(-np.sum(probs * np.log2(probs)))
        avg_bits = float(np.sum(counts_i64 * code_lens.astype(np.int64)) / float(total_syms))
    else:
        entropy = 0.0
        avg_bits = 1.0

    return HuffmanCodebook(
        code_lens=code_lens,
        lsb_codes=lsb_codes,
        dec_lut=torch.from_numpy(dec_lut_np),
        l_max=l_max,
        num_symbols=n_syms,
        entropy_bits_per_sym=entropy,
        avg_bits_per_sym=avg_bits,
    )


def build_pair_dec_lut(dec_lut: torch.Tensor) -> torch.Tensor:
    """Derive runtime 9+9 pair-split decode LUT from `.elut` `dec_lut[1024]`.

    Input `dec_lut` (uint16[1024]): `(code_len << 7) | sym_id`, `sym_id in 0..80`.
    Output `pair_dec_lut` (uint16[1024]): `(code_len << 8) | (hi_pair << 4) | lo_pair`.
    """
    if dec_lut.ndim != 1 or dec_lut.numel() != LUT_SIZE:
        raise ValueError(f"Expected 1D dec_lut of length {LUT_SIZE}, got shape {tuple(dec_lut.shape)}")

    device = dec_lut.device
    raw = dec_lut.to(torch.int32)
    code_len = raw >> 7
    sym_id = raw & 0x7F
    lo_pair = sym_id % 9
    hi_pair = sym_id // 9
    packed = (code_len << 8) | (hi_pair << 4) | lo_pair
    return packed.to(dtype=torch.uint16, device=device).contiguous()


def build_v2_pair_dec_lut(
    dec_lut: torch.Tensor,
    *,
    rle_mode: RleMode = "ctz",
) -> torch.Tensor:
    """Build unified `.elut` zero-skip 9+9 pair-split decode LUT `[1024]` (`uint16`).

    Bit layout (IDENTICAL for both `rle_mode="ctz"` and `rle_mode="rle85"`):
    - Zero-skip entry (`bit 15 == 1`, i.e. `(int16_t)entry < 0`):
    `(1 << 15) | (consume_len << 8) | skip_quads`
    where `consume_len in 1..10`, `skip_quads in 1..16`.
    - Non-zero quad entry (`bit 15 == 0`, `1 <= sym_id <= 80`):
    `(code_len << 8) | (hi_pair << 4) | lo_pair`
    where `lo_pair = sym_id % 9`, `hi_pair = sym_id // 9`, `code_len in 1..10`.

    When `rle_mode == "ctz"` (and `sym 0` has canonical all-zero codeword `dec_lut[0] & 0x7F == 0`),
    fuses up to `10 // len0` consecutive zero-quads (up to 10 quads = 40 weights when `len0 == 1`)
    into ONE single 10-bit LUT lookup - zero extra bitstream bits, zero Markov penalty
    """
    if dec_lut.ndim != 1 or dec_lut.numel() != LUT_SIZE:
        raise ValueError(f"Expected 1D dec_lut of length {LUT_SIZE}, got shape {tuple(dec_lut.shape)}")

    device = dec_lut.device
    lut_np = dec_lut.detach().cpu().numpy().astype(np.int32)
    out = np.empty(LUT_SIZE, dtype=np.uint16)

    # Check if sym 0 has all-zero LSB-first codeword (true for every canonical sparse codebook)
    can_ctz_fuse = (rle_mode == "ctz") and ((int(lut_np[0]) & 0x7F) == 0)
    len0 = int(lut_np[0]) >> 7 if can_ctz_fuse else 0
    mask0 = (1 << len0) - 1 if can_ctz_fuse else 0

    for peek in range(LUT_SIZE):
        entry = int(lut_np[peek])
        clen = entry >> 7
        sym = entry & 0x7F

        if can_ctz_fuse and (peek & mask0) == 0:
            # Count how many consecutive `len0`-bit zero blocks sit at the LSBs of `peek`
            if peek == 0:
                k = L_MAX // len0
            else:
                tz = (peek & -peek).bit_length() - 1  # exact ctz(peek)
                k = min(L_MAX // len0, tz // len0)
            consume = k * len0
            out[peek] = np.uint16((1 << 15) | (consume << 8) | k)
        elif sym == 0:
            out[peek] = np.uint16((1 << 15) | (clen << 8) | 1)
        elif sym in RLE_RUN_MAP:
            out[peek] = np.uint16((1 << 15) | (clen << 8) | RLE_RUN_MAP[sym])
        else:
            lo_p = sym % 9
            hi_p = sym // 9
            out[peek] = np.uint16((clen << 8) | (hi_p << 4) | lo_p)

    return torch.from_numpy(out).to(device=device).contiguous()


def build_v2_actlut81_dec_lut(
    dec_lut: torch.Tensor,
    *,
    rle_mode: RleMode = "ctz",
) -> torch.Tensor:
    """Build unified `.elut` zero-skip 81-entry ActLUT decode table `[1024]` (`uint16`).

    Bit layout:
    - Zero-skip (`bit 15 == 1`): `(1 << 15) | (consume_len << 7) | skip_quads` (`skip in 1..16`)
    - Non-zero (`bit 15 == 0`): `(code_len << 7) | sym_id` (`sym_id in 1..80`, identical to slab_k=512)
    """
    if dec_lut.ndim != 1 or dec_lut.numel() != LUT_SIZE:
        raise ValueError(f"Expected 1D dec_lut of length {LUT_SIZE}, got shape {tuple(dec_lut.shape)}")

    device = dec_lut.device
    lut_np = dec_lut.detach().cpu().numpy().astype(np.int32)
    out = np.empty(LUT_SIZE, dtype=np.uint16)

    can_ctz_fuse = (rle_mode == "ctz") and ((int(lut_np[0]) & 0x7F) == 0)
    len0 = int(lut_np[0]) >> 7 if can_ctz_fuse else 0
    mask0 = (1 << len0) - 1 if can_ctz_fuse else 0

    for peek in range(LUT_SIZE):
        entry = int(lut_np[peek])
        clen = entry >> 7
        sym = entry & 0x7F
        if can_ctz_fuse and (peek & mask0) == 0:
            k = (L_MAX // len0) if peek == 0 else min(L_MAX // len0, ((peek & -peek).bit_length() - 1) // len0)
            out[peek] = np.uint16((1 << 15) | ((k * len0) << 7) | k)
        elif sym == 0:
            out[peek] = np.uint16((1 << 15) | (clen << 7) | 1)
        elif sym in RLE_RUN_MAP:
            out[peek] = np.uint16((1 << 15) | (clen << 7) | RLE_RUN_MAP[sym])
        else:
            out[peek] = np.uint16((clen << 7) | sym)

    return torch.from_numpy(out).to(device=device).contiguous()


def pack_slabs(
    T: torch.Tensor,
    *,
    codebook: HuffmanCodebook | None = None,
    l_max: int = L_MAX,
    slab_k: int = SLAB_K,
    rle_mode: RleMode = "none",
    thread_align_bytes: int = 1,
    slab_align_bytes: int = SLAB_ALIGN_BYTES,
    slab_guard_bytes: int | None = None,
    chunk_slabs: int = 256,
) -> PackedSlabs:
    """Vectorized slab-interleaved LSB-first Huffman packer.

    Args:
        T: Ternary weight matrix [M, K] int8 in {-1, 0, +1}, M % 32 == 0, K % slab_k == 0.
        codebook: Optional precomputed HuffmanCodebook; built via Package-Merge if None.
        l_max: Maximum Huffman code length (default: 10).
        slab_k: Weights per K-slab (512 or 1024).
        rle_mode: "none" (lockstep), "ctz" (implicit zero-skip on 81-symbol stream), or "rle85".
        thread_align_bytes: Per-thread stream byte alignment inside each slab (default: 1).
        slab_align_bytes: Per-slab byte alignment in bitstream_data (default: 16 for uint4).
        slab_guard_bytes: Trailing zero guard bytes per slab before 16B alignment (default: 8 or 16).
        chunk_slabs: Number of slabs packed per vectorized batch.

    Returns:
        PackedSlabs containing aligned bitstream and offset tensors.
    """
    if thread_align_bytes not in (1, 2, 4):
        raise ValueError(f"thread_align_bytes must be 1, 2, or 4, got {thread_align_bytes}")
    if slab_align_bytes % 16 != 0 or slab_align_bytes <= 0:
        raise ValueError(f"slab_align_bytes must be a positive multiple of 16, got {slab_align_bytes}")
    if rle_mode not in ("none", "ctz", "rle85"):
        raise ValueError(f"rle_mode must be 'none', 'ctz', or 'rle85', got {rle_mode!r}")

    if slab_guard_bytes is None:
        slab_guard_bytes = SLAB_GUARD_BYTES_V2 if (rle_mode != "none" or slab_k >= SLAB_K_V2) else SLAB_GUARD_BYTES
    if slab_guard_bytes < 0:
        raise ValueError(f"slab_guard_bytes must be >= 0, got {slab_guard_bytes}")

    slab_quads = slab_k // 4
    syms_4d = trits_to_symbols(T, slab_k=slab_k)
    num_tiles, num_slabs, _, _ = syms_4d.shape
    total_slabs = num_tiles * num_slabs
    syms_slabs = syms_4d.reshape(total_slabs, WARP_M, slab_quads)

    use_rle85 = rle_mode == "rle85"
    num_syms_alpha = NUM_SYMBOLS_RLE85 if use_rle85 else NUM_SYMBOLS

    rle_cache_chunks: list[tuple[np.ndarray, np.ndarray]] | None = None
    total_tokens_encoded = int(syms_4d.size)

    if use_rle85:
        rle_cache_chunks = []
        counts = np.zeros(NUM_SYMBOLS_RLE85, dtype=np.int64)
        total_tokens_encoded = 0
        for s0 in range(0, total_slabs, chunk_slabs):
            s1 = min(total_slabs, s0 + chunk_slabs)
            n_streams = (s1 - s0) * WARP_M
            enc_syms, enc_lens = rle85_encode_streams(syms_slabs[s0:s1].reshape(n_streams, slab_quads))
            rle_cache_chunks.append((enc_syms, enc_lens))
            total_tokens_encoded += int(enc_lens.sum())
            if codebook is None and enc_syms.shape[1] > 0:
                valid_mask = np.arange(enc_syms.shape[1], dtype=np.int32)[None, :] < enc_lens[:, None]
                counts += np.bincount(enc_syms[valid_mask], minlength=NUM_SYMBOLS_RLE85)
        if codebook is None:
            codebook = build_huffman_codebook(counts, l_max=l_max)
    else:
        if codebook is None:
            counts = np.bincount(syms_4d.ravel(), minlength=NUM_SYMBOLS)
            codebook = build_huffman_codebook(counts, l_max=l_max)

    assert codebook.num_symbols == num_syms_alpha, (
        f"codebook has {codebook.num_symbols} symbols, expected {num_syms_alpha} for rle_mode={rle_mode!r}"
    )

    code_lens_u16 = codebook.code_lens.astype(np.uint16)
    lsb_codes_u64 = codebook.lsb_codes.astype(np.uint64)
    spill_thresh = np.uint64(64 - codebook.l_max)

    max_stream_bytes = (
        ((slab_quads * codebook.l_max + 7) // 8 + thread_align_bytes - 1)
        // thread_align_bytes
        * thread_align_bytes
    )
    max_padded_last_thread = max_stream_bytes + slab_guard_bytes + slab_align_bytes
    buf_u64_words = (max_padded_last_thread + 7) // 8 + 1
    buf_bytes_per_row = buf_u64_words * 8

    thread_offsets_all = np.empty((total_slabs, WARP_M), dtype=np.uint16)
    slab_byte_lens = np.empty((total_slabs,), dtype=np.uint32)
    bitstream_chunks: list[np.ndarray] = []

    col_idx = np.arange(buf_bytes_per_row, dtype=np.int32)[None, :]
    align_bits = 8 * thread_align_bytes

    for chunk_idx, s0 in enumerate(range(0, total_slabs, chunk_slabs)):
        s1 = min(total_slabs, s0 + chunk_slabs)
        n_slabs_c = s1 - s0
        n_streams = n_slabs_c * WARP_M

        if use_rle85:
            assert rle_cache_chunks is not None
            chunk_syms, enc_lens = rle_cache_chunks[chunk_idx]
            q_max = chunk_syms.shape[1]
            valid = np.arange(q_max, dtype=np.int32)[None, :] < enc_lens[:, None]
            lens = np.where(valid, code_lens_u16[chunk_syms], np.uint16(0))
            codes = np.where(valid, lsb_codes_u64[chunk_syms], np.uint64(0))
        else:
            chunk_syms = syms_slabs[s0:s1].reshape(n_streams, slab_quads)
            q_max = slab_quads
            lens = code_lens_u16[chunk_syms]
            codes = lsb_codes_u64[chunk_syms]

        bit_ends = np.cumsum(lens, axis=1, dtype=np.int32)
        bit_starts = bit_ends - lens.astype(np.int32)
        total_bits = bit_ends[:, -1] if q_max > 0 else np.zeros(n_streams, dtype=np.int32)

        stream_bytes = np.maximum(
            thread_align_bytes,
            ((total_bits + (align_bits - 1)) // align_bits) * thread_align_bytes,
        )

        w_idx = bit_starts >> 6
        b_off = (bit_starts & 63).astype(np.uint64)
        lo = codes << b_off
        spill = b_off > spill_thresh
        shift_hi = np.where(spill, np.uint64(64) - b_off, np.uint64(0))
        hi = np.where(spill, codes >> shift_hi, np.uint64(0))

        buf = np.zeros((n_streams, buf_u64_words), dtype=np.uint64)
        buf_flat = buf.ravel()
        row_base = np.arange(n_streams, dtype=np.int64) * buf_u64_words

        for q in range(q_max):
            idx = row_base + w_idx[:, q]
            buf_flat[idx] |= lo[:, q]
            sp_q = spill[:, q]
            if np.any(sp_q):
                buf_flat[idx[sp_q] + 1] |= hi[sp_q, q]

        raw_bytes = buf.astype("<u8", copy=False).view(np.uint8).reshape(n_streams, buf_bytes_per_row)

        sb_2d = stream_bytes.reshape(n_slabs_c, WARP_M)
        t_ends = np.cumsum(sb_2d, axis=1, dtype=np.int32)
        t_offs = t_ends - sb_2d
        assert int(t_offs.max()) <= 65535, f"thread_byte_offset overflow: {int(t_offs.max())}"
        thread_offsets_all[s0:s1] = t_offs.astype(np.uint16)

        raw_slab_len = t_ends[:, -1]
        padded_slab_len = (
            (raw_slab_len + slab_guard_bytes + slab_align_bytes - 1) // slab_align_bytes
        ) * slab_align_bytes
        pad_len = padded_slab_len - raw_slab_len
        slab_byte_lens[s0:s1] = padded_slab_len.astype(np.uint32)

        copy_lens = sb_2d.copy()
        copy_lens[:, WARP_M - 1] += pad_len
        assert int(copy_lens.max()) <= buf_bytes_per_row

        mask = col_idx < copy_lens.reshape(n_streams, 1)
        bitstream_chunks.append(raw_bytes[mask])

    bitstream_np = (
        np.concatenate(bitstream_chunks, axis=0)
        if bitstream_chunks
        else np.zeros((0,), dtype=np.uint8)
    )
    assert bitstream_np.size % slab_align_bytes == 0

    cum_ends = np.cumsum(slab_byte_lens.astype(np.uint64))
    assert int(cum_ends[-1]) <= 0xFFFFFFFF, f"bitstream exceeds 4GB uint32 limit: {int(cum_ends[-1])}"

    flat_starts = np.empty(total_slabs + 1, dtype=np.uint32)
    flat_starts[0] = 0
    flat_starts[1:] = cum_ends.astype(np.uint32)

    slab_offsets_2d = np.empty((num_tiles, num_slabs + 1), dtype=np.uint32)
    for t in range(num_tiles):
        base = t * num_slabs
        slab_offsets_2d[t, :] = flat_starts[base : base + num_slabs + 1]

    thread_offsets_3d = thread_offsets_all.reshape(num_tiles, num_slabs, WARP_M)
    max_slab_bytes = int(slab_byte_lens.max()) if total_slabs > 0 else 0

    return PackedSlabs(
        bitstream_data=torch.from_numpy(np.ascontiguousarray(bitstream_np)),
        slab_offsets=torch.from_numpy(np.ascontiguousarray(slab_offsets_2d)),
        thread_byte_offsets=torch.from_numpy(np.ascontiguousarray(thread_offsets_3d)),
        dec_lut=codebook.dec_lut.contiguous(),
        codebook=codebook,
        max_slab_bytes=max_slab_bytes,
        thread_align_bytes=thread_align_bytes,
        slab_guard_bytes=slab_guard_bytes,
        slab_k=slab_k,
        rle_mode=rle_mode,
        total_tokens_encoded=total_tokens_encoded,
    )
