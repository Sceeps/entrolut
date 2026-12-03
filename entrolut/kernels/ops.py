"""PyTorch C++/CUDA extension loader, runtime LUT builders, and GEMV dispatchers."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch

# Micro-architecture variants (slab_k=512 and slab_k=1024)
VARIANT_MAP: dict[str, int] = {
    "actlut_81": 0,       # v1 Variant A: 81-entry FP32 ActLUT in SMEM
    "actlut_9x9_shfl": 1, # v1 Variant B1: 9+9 pair-split ActLUT in warp registers (__shfl_sync)
    "actlut_41_fold": 2,  # v1 Variant C: 41-entry sign-folded FP32 ActLUT in SMEM
    "actlut_9x9_smem": 3, # v1 Variant B2: 9+9 pair-split FP32 ActLUT in SMEM (zero bank conflicts)
    "direct_lean": 4,     # v1 Variant D1: Hyper-lean single-buf PRMT+HFMA2
    "direct_ilp2": 5,     # v1 Variant D2: Dual-stream ILP=2 PRMT+HFMA2
    "dp4a_i15": 6,        # v1 Variant E1: Exact 15-bit Shifted-Ternary DP4A (B=1..5)
    "dp4a_i8": 7,         # v1 Variant E2: Fast INT8 Shifted-Ternary DP4A (B=1..5)
    "v2_ctz_i15": 8,      # v2 Variant F1: Exact 15-bit Zero-Skip (ctz/rle85) Signed-Trit DP4A (SLAB_K=1024, B=1..5)
    "v2_ctz_i8": 9,       # v2 Variant F2: Fast INT8 Zero-Skip (ctz/rle85) Signed-Trit DP4A + Vec-EntroLUT (SLAB_K=1024, B=1..5)
    "v2_lock_i15": 10,    # v2 Variant G1: Exact 15-bit Lockstep Shifted-Ternary DP4A (SLAB_K=1024, B=1..5)
    "v2_lock_i8": 11,     # v2 Variant G2: Fast INT8 Lockstep Shifted-Ternary DP4A (SLAB_K=1024, B=1..5)
}
VARIANT_NAMES: dict[int, str] = {v: k for k, v in VARIANT_MAP.items()}

MODE_MAP: dict[str, int] = {
    "wm4": 0,    # 4 row tiles/CTA (two-launch)
    "wk": 1,     # 1 row tile/CTA with intra-CTA split-K warps
    "wk2_sk": 2, # 1 row tile/CTA with 2 intra-CTA warps (or 1 when gsk==num_slabs in v2) + grid_split_k
    "fused": 3,  # v2 Single-launch fused wm4 (FWHT + Quant + overlapped V@x + Decode + Split-K + U@v)
}

# Upper FP16 byte for each ternary digit {0: 0x00, +1: 0x3C, -1: 0xBC}
_DIGIT_TO_FP16_HI = np.array([0x00, 0x3C, 0xBC], dtype=np.uint32)
# Shifted-ternary unsigned byte u = trit + 1 in {0, 1, 2} for digit encoding {0->0, 1->+1, 2->-1}
_DIGIT_TO_SHIFTED_U = np.array([1, 2, 0], dtype=np.uint32)
# Signed int8 byte for ternary digit {0->0x00, 1->+1 (0x01), 2->-1 (0xFF)}
_DIGIT_TO_SIGNED_I8 = np.array([0x00, 0x01, 0xFF], dtype=np.uint32)
# 2-bit signed encoding for t3 in bits 25:24 {0->0b00, 1->0b01, 2->0b11}
_DIGIT_TO_SIGNED_2B = np.array([0x00, 0x01, 0x03], dtype=np.uint32)
# Explicit RLE run-length table for rle85 symbols 81..84 (matches entrolut.quant.huffman.RLE_RUN_MAP)
_RLE85_RUN_MAP: dict[int, int] = {81: 2, 82: 4, 83: 8, 84: 16}

# Canonical symbol table for 41-entry sign-folded ActLUT (must match c_fold_sym in entrolut_gemv.cu)
_FOLD_CANON_SYMS: list[int] = (
    [0, 1]
    + list(range(3, 6))
    + list(range(9, 18))
    + list(range(27, 54))
)
assert len(_FOLD_CANON_SYMS) == 41

_NEG_DIGIT = (0, 2, 1)
_SYM_TO_FOLD_NP = np.zeros(81, dtype=np.int32)
_SYM_TO_SIGN_NP = np.zeros(81, dtype=np.int32)
for _fid, _csym in enumerate(_FOLD_CANON_SYMS):
    _SYM_TO_FOLD_NP[_csym] = _fid
    _SYM_TO_SIGN_NP[_csym] = 0
    if _csym > 0:
        _d0 = _csym % 3
        _d1 = (_csym // 3) % 3
        _d2 = (_csym // 9) % 3
        _d3 = _csym // 27
        _nsym = _NEG_DIGIT[_d0] + 3 * _NEG_DIGIT[_d1] + 9 * _NEG_DIGIT[_d2] + 27 * _NEG_DIGIT[_d3]
        _SYM_TO_FOLD_NP[_nsym] = _fid
        _SYM_TO_SIGN_NP[_nsym] = 1


def build_pair_dec_lut(dec_lut: torch.Tensor) -> torch.Tensor:
    """Derive 9+9 pair-split decode LUT `[1024]` uint16 at load time from raw `.elut` `dec_lut`.

    Input entry: `(code_len << 7) | sym_id`
    Output entry: `(code_len << 8) | ((sym_id // 9) << 4) | (sym_id % 9)`
    """
    raw_np = dec_lut.detach().cpu().contiguous().numpy().view(np.uint16).astype(np.int32)
    code_len = raw_np >> 7
    sym = raw_np & 0x7F
    lo_pair = sym % 9
    hi_pair = sym // 9
    pair_np = ((code_len << 8) | (hi_pair << 4) | lo_pair).astype(np.uint16)
    return torch.from_numpy(pair_np).to(device=dec_lut.device)


def build_fold_dec_lut(dec_lut: torch.Tensor) -> torch.Tensor:
    """Derive 41-entry sign-folded decode LUT `[1024]` uint16 at load time from raw `.elut` `dec_lut`.

    Input entry: `(code_len << 7) | sym_id`
    Output entry: `(code_len << 7) | (neg_sign << 6) | fold_id`
    """
    raw_np = dec_lut.detach().cpu().contiguous().numpy().view(np.uint16).astype(np.int32)
    code_len = raw_np >> 7
    sym = raw_np & 0x7F
    fold_id = _SYM_TO_FOLD_NP[sym]
    neg_sign = _SYM_TO_SIGN_NP[sym]
    fold_np = ((code_len << 7) | (neg_sign << 6) | fold_id).astype(np.uint16)
    return torch.from_numpy(fold_np).to(device=dec_lut.device)


def build_direct_hfma2_dec_lut(dec_lut: torch.Tensor) -> torch.Tensor:
    """Derive 32-bit PRMT+HFMA2 decode LUT `[1024]` uint32 at load time from raw `.elut` `dec_lut`."""
    raw_np = dec_lut.detach().cpu().contiguous().numpy().view(np.uint16).astype(np.uint32)
    code_len = raw_np >> 7
    sym = raw_np & 0x7F
    d0 = sym % 3
    d1 = (sym // 3) % 3
    d2 = (sym // 9) % 3
    d3 = sym // 27
    b0 = _DIGIT_TO_FP16_HI[d0] | (code_len & np.uint32(3))
    b1 = _DIGIT_TO_FP16_HI[d1] | ((code_len >> np.uint32(2)) & np.uint32(3))
    b2 = _DIGIT_TO_FP16_HI[d2]
    b3 = _DIGIT_TO_FP16_HI[d3]
    packed = (b0 | (b1 << np.uint32(8)) | (b2 << np.uint32(16)) | (b3 << np.uint32(24))).astype(np.uint32)
    return torch.from_numpy(packed).to(device=dec_lut.device)


def build_dp4a_dec_lut(dec_lut: torch.Tensor) -> torch.Tensor:
    """Derive 32-bit Shifted-Ternary DP4A decode LUT `[1024]` uint32 at load time from raw `.elut` `dec_lut`.

    Packs 4 unsigned shifted trits `u_i = t_i + 1 in {0, 1, 2}` into bytes 0..3 and stores
    `code_len` (1..10) in bits 28..31 (zero overlap since `u3 <= 2` uses only bits 24..25):
    - `len = e >> 28`
    - `u = e & 0x0FFFFFFFu`
    """
    raw_np = dec_lut.detach().cpu().contiguous().numpy().view(np.uint16).astype(np.uint32)
    code_len = raw_np >> np.uint32(7)
    sym = raw_np & np.uint32(0x7F)
    if np.any(sym >= 81):
        raise ValueError("build_dp4a_dec_lut (lockstep shifted-ternary) requires 81-symbol codebook (not rle85)")
    d0 = sym % 3
    d1 = (sym // 3) % 3
    d2 = (sym // 9) % 3
    d3 = sym // 27
    u0 = _DIGIT_TO_SHIFTED_U[d0]
    u1 = _DIGIT_TO_SHIFTED_U[d1]
    u2 = _DIGIT_TO_SHIFTED_U[d2]
    u3 = _DIGIT_TO_SHIFTED_U[d3]
    full = (
        u0
        | (u1 << np.uint32(8))
        | (u2 << np.uint32(16))
        | (u3 << np.uint32(24))
        | (code_len << np.uint32(28))
    ).astype(np.uint32)
    return torch.from_numpy(full).to(device=dec_lut.device)


def build_v2_dp4a_dec_lut(dec_lut: torch.Tensor, rle_mode: str = "ctz") -> torch.Tensor:
    """Derive unified `.elut` Compact 4 KB Branchless Super-LUT `[1024]` uint32 at load time.

    Fuses `leading_zeros + 1_nonzero_quad + trailing_zeros` into ONE single 10-bit lookup
    over the exact canonical `.elut` bitstream (cuts warp-max iterations by >2x at p0=0.87
    while fitting in ONLY 4,096 bytes of SMEM -> 1 single wave on L40S 17408x5120 & 5120x17408):
    `entry[peek] = (consume_bits << 24) | (q_step << 16) | (q_off << 8) | sym_id`
    - `sym_id` (`bits 7:0`, `0..80`): `0` for pure zero-skip (`smem_trits[0] == 0`), `1..80` for non-zero quad
    - `q_off` (`bits 15:8`, `0..16`): offset from `q` to the single non-zero quad
    - `q_step` (`bits 23:16`, `1..32`): total quads advanced (leading zeros + optional non-zero + trailing zeros)
    - `consume_bits` (`bits 31:24`, `1..10`): bits consumed from LSB bitstream

    Supports BOTH `rle_mode="ctz"` (81-sym implicit zero fusion) AND `rle_mode="rle85"` (85-sym RLE)
    """
    raw_np = dec_lut.detach().cpu().contiguous().numpy().view(np.uint16).astype(np.int32)
    if raw_np.size != 1024:
        raise ValueError(f"Expected 1024-entry dec_lut, got {raw_np.size}")

    out = np.empty(1024, dtype=np.uint32)
    can_ctz_fuse = (rle_mode == "ctz") and ((int(raw_np[0]) & 0x7F) == 0)
    len0 = int(raw_np[0]) >> 7 if can_ctz_fuse else 0

    for peek in range(1024):
        if can_ctz_fuse:
            if peek == 0:
                z_before = 10 // len0
            else:
                tz = (peek & -peek).bit_length() - 1
                z_before = min(10 // len0, tz // len0)
            rem_bits = 10 - z_before * len0
            if rem_bits > 0:
                shifted = peek >> (z_before * len0)
                e2 = int(raw_np[shifted])
                clen2 = e2 >> 7
                sym2 = e2 & 0x7F
                if clen2 <= rem_bits and 1 <= sym2 <= 80:
                    rem2 = rem_bits - clen2
                    if rem2 >= len0:
                        sh2 = shifted >> clen2
                        if sh2 == 0:
                            z_after = rem2 // len0
                        else:
                            tz2 = (sh2 & -sh2).bit_length() - 1
                            z_after = min(rem2 // len0, tz2 // len0)
                    else:
                        z_after = 0
                    consume = z_before * len0 + clen2 + z_after * len0
                    q_off = z_before
                    q_step = z_before + 1 + z_after
                    sym_out = sym2
                else:
                    consume = z_before * len0
                    q_off = 0
                    q_step = z_before
                    sym_out = 0
            else:
                consume = z_before * len0
                q_off = 0
                q_step = z_before
                sym_out = 0
        else:
            e1 = int(raw_np[peek])
            clen1 = e1 >> 7
            sym1 = e1 & 0x7F
            run1 = 1 if sym1 == 0 else _RLE85_RUN_MAP.get(sym1, 0)
            rem_bits = 10 - clen1
            if run1 > 0:
                if rem_bits > 0:
                    shifted = peek >> clen1
                    e2 = int(raw_np[shifted])
                    clen2 = e2 >> 7
                    sym2 = e2 & 0x7F
                    run2 = 1 if sym2 == 0 else _RLE85_RUN_MAP.get(sym2, 0)
                    if clen2 <= rem_bits and 1 <= sym2 <= 80:
                        consume = clen1 + clen2
                        q_off = run1
                        q_step = run1 + 1
                        sym_out = sym2
                    elif clen2 <= rem_bits and run2 > 0:
                        consume = clen1 + clen2
                        q_off = 0
                        q_step = run1 + run2
                        sym_out = 0
                    else:
                        consume = clen1
                        q_off = 0
                        q_step = run1
                        sym_out = 0
                else:
                    consume = clen1
                    q_off = 0
                    q_step = run1
                    sym_out = 0
            else:
                sym_out = sym1
                q_off = 0
                if rem_bits > 0:
                    shifted = peek >> clen1
                    e2 = int(raw_np[shifted])
                    clen2 = e2 >> 7
                    sym2 = e2 & 0x7F
                    run2 = 1 if sym2 == 0 else _RLE85_RUN_MAP.get(sym2, 0)
                    if clen2 <= rem_bits and run2 > 0:
                        consume = clen1 + clen2
                        q_step = 1 + run2
                    else:
                        consume = clen1
                        q_step = 1
                else:
                    consume = clen1
                    q_step = 1

        out[peek] = np.uint32((consume << 24) | (q_step << 16) | (q_off << 8) | sym_out)

    return torch.from_numpy(out).to(device=dec_lut.device)


def build_variant_dec_lut(dec_lut: torch.Tensor, variant: str | int, rle_mode: str = "ctz") -> torch.Tensor:
    """Build the runtime `dec_lut` matching the requested micro-architecture variant."""
    vid = VARIANT_MAP[variant] if isinstance(variant, str) else int(variant)
    if vid == 0:
        return dec_lut.contiguous()
    if vid in (1, 3):
        return build_pair_dec_lut(dec_lut)
    if vid == 2:
        return build_fold_dec_lut(dec_lut)
    if vid in (4, 5):
        return build_direct_hfma2_dec_lut(dec_lut)
    if vid in (6, 7, 10, 11):
        return build_dp4a_dec_lut(dec_lut)
    if vid in (8, 9):
        return build_v2_dp4a_dec_lut(dec_lut, rle_mode=rle_mode)
    raise ValueError(f"Unknown EntroLUT variant: {variant!r}")


def compute_max_slab_bytes(slab_offsets: torch.Tensor) -> int:
    """Compute exact maximum compressed slab byte length from `slab_offsets [num_tiles, num_slabs+1]`."""
    off_np = slab_offsets.detach().cpu().contiguous().numpy().view(np.uint32).astype(np.int64)
    diffs = off_np[:, 1:] - off_np[:, :-1]
    return int(diffs.max()) if diffs.size > 0 else 0


def _try_load_cached_ext(candidates: list[Path], verbose: bool = False):
    """Load a pre-compiled `entrolut_cuda_ext` binary directly, bypassing ninja mtime rebuilds."""
    import importlib.util
    import sys

    seen: set[Path] = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            resolved = cand
        if resolved in seen:
            continue
        seen.add(resolved)
        if not (cand.is_file() and cand.stat().st_size > 0):
            continue
        try:
            spec = importlib.util.spec_from_file_location("entrolut_cuda_ext", str(cand))
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if not (hasattr(mod, "entrolut_gemv") and hasattr(mod, "entrolut_gemv_v2")):
                continue
            sys.modules["entrolut_cuda_ext"] = mod
            if verbose:
                print(f"[entrolut_cuda_ext] Loaded cached binary directly (0s build): {cand}", flush=True)
            return mod
        except Exception as exc:
            if verbose:
                print(f"[entrolut_cuda_ext] Cached binary {cand} failed to load ({exc}); falling back to JIT.", flush=True)
    return None


@lru_cache(maxsize=1)
def load_entrolut_cuda_ext(verbose: bool = False):
    """JIT-compile and cache the `entrolut_cuda` PyTorch C++/CUDA extension."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to compile and run entrolut_cuda kernels.")

    import hashlib

    csrc_dir = Path(__file__).resolve().parent / "csrc"
    sources = [
        str(csrc_dir / "bindings.cpp"),
        str(csrc_dir / "entrolut_gemv.cu"),
        str(csrc_dir / "entrolut_gemv_fused.cu"),
    ]

    h = hashlib.sha256()
    for src in sources:
        h.update(Path(src).read_bytes())
    src_hash = h.hexdigest()[:12]

    cap = torch.cuda.get_device_capability()
    sm_tag = f"sm{cap[0]}{cap[1]}"
    build_dir_env = os.environ.get("ENTROLUT_BUILD_DIR", "")
    if build_dir_env:
        build_dir = Path(build_dir_env) / f"{sm_tag}_{src_hash}"
    else:
        build_dir = Path("/tmp") / f"entrolut_cuda_{sm_tag}_{src_hash}"

    verbose_flag = verbose or (os.environ.get("ENTROLUT_VERBOSE_BUILD", "0") == "1")
    skip_direct_cache = (
        os.environ.get("ENTROLUT_FORCE_REBUILD", "0") == "1"
        or os.environ.get("ENTROLUT_PTXAS_V", "0") == "1"
    )
    if not skip_direct_cache:
        ext_suffix = ".pyd" if os.name == "nt" else ".so"
        candidates: list[Path] = [
            build_dir / f"entrolut_cuda_ext{ext_suffix}",
            build_dir / f"entrolut_cuda_ext_{src_hash}{ext_suffix}",
        ]
        if build_dir_env:
            base_env = Path(build_dir_env)
            candidates.extend([
                base_env / f"entrolut_cuda_ext_{src_hash}{ext_suffix}",
                base_env / sm_tag / f"{sm_tag}_{src_hash}" / f"entrolut_cuda_ext{ext_suffix}",
                base_env / sm_tag / f"entrolut_cuda_ext_{src_hash}{ext_suffix}",
                base_env.parent / f"{sm_tag}_{src_hash}" / f"entrolut_cuda_ext{ext_suffix}",
                base_env.parent / f"entrolut_cuda_ext_{src_hash}{ext_suffix}",
            ])
        cached_mod = _try_load_cached_ext(candidates, verbose=verbose_flag)
        if cached_mod is not None:
            return cached_mod

    from torch.utils.cpp_extension import load

    build_dir.mkdir(parents=True, exist_ok=True)

    extra_cuda_cflags = [
        "-O3",
        "--expt-relaxed-constexpr",
        "--ftz=true",
        "-std=c++17",
    ]
    if os.environ.get("ENTROLUT_PTXAS_V", "0") == "1":
        extra_cuda_cflags.append("-Xptxas=-v")
    extra_cflags = ["-O3", "-std=c++17"]

    return load(
        name="entrolut_cuda_ext",
        sources=sources,
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        build_directory=str(build_dir),
        verbose=verbose_flag,
    )


def select_kernel_config(
    M: int,
    K: int,
    B: int,
    variant: str = "auto",
    mode: str = "auto",
    split_k: int = 0,
    *,
    slab_k: int = 512,
    rle_mode: str = "none",
) -> tuple[int, int, int]:
    """Select `(variant_id, mode_id, split_k_param)` tuned for Qwen3.8-27B shapes."""
    num_row_tiles = M // 32
    is_v2 = (int(slab_k) == 1024) or (rle_mode != "none")
    if isinstance(variant, str) and variant.startswith("v2_"):
        is_v2 = True

    if is_v2:
        num_k_slabs = K // 1024
        if variant == "auto":
            vid = VARIANT_MAP["v2_ctz_i15"] if rle_mode == "rle85" else VARIANT_MAP["v2_lock_i15"]
        elif variant == "dp4a_i8":
            vid = VARIANT_MAP["v2_ctz_i8"] if rle_mode == "rle85" else VARIANT_MAP["v2_lock_i8"]
        elif variant == "dp4a_i15":
            vid = VARIANT_MAP["v2_ctz_i15"] if rle_mode == "rle85" else VARIANT_MAP["v2_lock_i15"]
        else:
            vid = VARIANT_MAP[variant] if isinstance(variant, str) else int(variant)

        if rle_mode == "rle85" and vid in (10, 11):
            raise ValueError(f"rle_mode='rle85' requires zero-skip variant v2_ctz_i8/v2_ctz_i15, got {variant!r}")

        if mode == "auto":
            # Single-launch fused wm4 eliminates Kernel 1 + global qx/meta traffic + overlaps V@x
            # For wide K>=16384 (down_proj) at B >= 4, wm4/sk=9 halves atomic contention (~1 ms/step faster).
            if num_k_slabs >= 16 and B >= 4:
                mid = MODE_MAP["wm4"]
            else:
                mid = MODE_MAP["fused"]
        else:
            mid = MODE_MAP[mode] if isinstance(mode, str) else int(mode)

        if split_k > 0:
            sk = int(split_k)
        else:
            if mid == MODE_MAP["fused"]:
                sk = max(1, num_k_slabs)
            elif mid == MODE_MAP["wm4"]:
                if num_k_slabs >= 16 and B >= 4:
                    sk = 9
                else:
                    sk = max(1, num_k_slabs)
            elif mid == MODE_MAP["wk2_sk"]:
                if num_k_slabs >= 16:
                    sk = 17
                else:
                    sk = num_k_slabs
            else:
                if num_k_slabs >= 6:
                    sk = 6
                elif num_k_slabs == 5:
                    sk = 5
                elif num_k_slabs >= 4:
                    sk = 4
                elif num_k_slabs >= 2:
                    sk = 2
                else:
                    sk = 1
        return vid, mid, sk

    # ----.elut (SLAB_K = 512) ----
    num_k_slabs = K // 512

    if variant == "auto":
        vid = VARIANT_MAP["dp4a_i15"]
    else:
        vid = VARIANT_MAP[variant] if isinstance(variant, str) else int(variant)

    if mode == "auto":
        if num_row_tiles >= 300 and num_k_slabs == 10:
            mid = MODE_MAP["wk"]
        elif num_row_tiles <= 200 and num_k_slabs == 12:
            mid = MODE_MAP["wk"]
        elif num_row_tiles < 256 and num_k_slabs >= 8:
            mid = MODE_MAP["wk2_sk"]
        else:
            mid = MODE_MAP["wk"]
    else:
        mid = MODE_MAP[mode] if isinstance(mode, str) else int(mode)

    if split_k > 0:
        sk = int(split_k)
    else:
        if mid == MODE_MAP["wm4"]:
            row_ctas = (num_row_tiles + 3) // 4
            if row_ctas >= 128:
                sk = min(10, num_k_slabs) if num_k_slabs >= 10 else max(1, num_k_slabs // 2)
            else:
                sk = min(10, max(1, num_k_slabs))
        elif mid == MODE_MAP["wk2_sk"]:
            if num_k_slabs >= 10:
                sk = 5
            else:
                sk = max(2, num_k_slabs // 2)
        else:
            if num_k_slabs >= 12:
                sk = 8
            elif num_k_slabs == 10:
                sk = 5
            elif num_k_slabs >= 8:
                sk = 4
            elif num_k_slabs >= 4:
                sk = 2
            else:
                sk = 1

    return vid, mid, sk


def fwht_256(x: torch.Tensor) -> torch.Tensor:
    """Apply normalized block-256 Sylvester Walsh-Hadamard transform along last dimension.

    Uses the fused warp-shuffle CUDA kernel on GPU for FP16/BF16, and vectorized PyTorch fallback on CPU/FP32.
    """
    if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16) and x.shape[-1] % 256 == 0:
        ext = load_entrolut_cuda_ext()
        return ext.fwht_256(x.contiguous())

    orig_shape = x.shape
    orig_dtype = x.dtype
    K = orig_shape[-1]
    if K % 256 != 0:
        raise ValueError(f"Last dim K={K} must be divisible by 256")
    y = x.reshape(-1, K // 256, 256).to(torch.float32)
    h = 1
    while h < 256:
        y = y.reshape(-1, K // 256, 256 // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(-1, K // 256, 256)
        h *= 2
    y = y * (1.0 / 16.0)
    return y.reshape(orig_shape).to(orig_dtype)


def entrolut_gemv(
    x: torch.Tensor,
    bitstream_data: torch.Tensor,
    slab_offsets: torch.Tensor,
    thread_byte_offsets: torch.Tensor,
    dec_lut: torch.Tensor,
    scales: torch.Tensor,
    U: torch.Tensor | None = None,
    V: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    M: int,
    K: int,
    group_k: int,
    max_slab_bytes: int | None = None,
    scales_transposed: bool = False,
    x_already_rotated: bool = False,
    variant: Literal[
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
    ] = "auto",
    mode: Literal["auto", "wm4", "wk", "wk2_sk", "fused"] = "auto",
    split_k: int = 0,
    lut_is_precomputed: bool = False,
    u_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    slab_k: int = 512,
    rle_mode: str = "none",
) -> torch.Tensor:
    """Run fused EntroLUT CUDA GEMV for `x` of shape `[B, K]` (`B <= 8`, FP16 or BF16).

    - `.elut` (`slab_k=1024` / `v2_*`) & slab_k=512 DP4A (`dp4a_i15`/`dp4a_i8`):
    * `B in 1..5`: ONE single fused weight-read launch (zero 4+1 split for MTP k=4).
    * `B in 6..8`: splits cleanly into two `<= 4` fused launches.
    - Slab-512 ActLUT/direct variants (`0..5`):
    * `B in 1..4`: single launch; `B in 5..8`: two launches.
    """
    if x.ndim != 2:
        raise ValueError(f"Expected 2D input [B, K], got {tuple(x.shape)}")
    B = x.shape[0]
    if B < 1 or B > 8:
        raise ValueError(f"entrolut_gemv supports B in 1..8, got B={B}")
    if not x.is_cuda:
        raise RuntimeError("entrolut_gemv requires CUDA tensors")

    ext = load_entrolut_cuda_ext()
    if max_slab_bytes is None:
        max_slab_bytes = compute_max_slab_bytes(slab_offsets)

    vid, mid, sk = select_kernel_config(
        M, K, min(B, 5), variant=variant, mode=mode, split_k=split_k, slab_k=slab_k, rle_mode=rle_mode
    )
    active_lut = dec_lut if lut_is_precomputed else build_variant_dec_lut(dec_lut, vid, rle_mode=rle_mode)

    x_c = x.contiguous()
    is_v2_kernel = vid >= 8
    max_single_b = 5 if (is_v2_kernel or vid in (6, 7)) else 4

    def _run_one(x_chunk: torch.Tensor) -> torch.Tensor:
        if is_v2_kernel:
            exact_15bit = vid in (8, 10)
            zero_skip = vid in (8, 9)
            return ext.entrolut_gemv_v2(
                x_chunk,
                bitstream_data,
                slab_offsets,
                thread_byte_offsets,
                active_lut,
                scales,
                U,
                V,
                u_scale,
                v_scale,
                bias,
                int(M),
                int(K),
                int(group_k),
                int(max_slab_bytes),
                bool(scales_transposed),
                bool(x_already_rotated),
                bool(exact_15bit),
                bool(zero_skip),
                int(mid),
                int(sk),
            )
        return ext.entrolut_gemv(
            x_chunk,
            bitstream_data,
            slab_offsets,
            thread_byte_offsets,
            active_lut,
            scales,
            U,
            V,
            bias,
            int(M),
            int(K),
            int(group_k),
            int(max_slab_bytes),
            bool(scales_transposed),
            bool(x_already_rotated),
            int(vid),
            int(mid),
            int(sk),
        )

    if B <= max_single_b:
        return _run_one(x_c)

    y0 = _run_one(x_c[:4].contiguous())
    y1 = _run_one(x_c[4:].contiguous())
    return torch.cat([y0, y1], dim=0)


def entrolut_decompress(
    bitstream_data: torch.Tensor,
    slab_offsets: torch.Tensor,
    thread_byte_offsets: torch.Tensor,
    dec_lut: torch.Tensor,
    scales: torch.Tensor,
    *,
    M: int,
    K: int,
    group_k: int,
    max_slab_bytes: int | None = None,
    scales_transposed: bool = False,
    apply_scales: bool = True,
    dtype: torch.dtype = torch.float16,
    slab_k: int = 512,
    rle_mode: str = "none",
    lut_is_precomputed_v2: bool = False,
) -> torch.Tensor:
    """Fast GPU decompression of `.elut` (`SLAB_K=512`) or (`SLAB_K=1024`, `ctz`/`rle85`) to dense `[M, K]`."""
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"entrolut_decompress supports float16 or bfloat16, got {dtype}")
    ext = load_entrolut_cuda_ext()
    if max_slab_bytes is None:
        max_slab_bytes = compute_max_slab_bytes(slab_offsets)

    if int(slab_k) == 1024 or rle_mode != "none":
        v2_lut = dec_lut.contiguous() if lut_is_precomputed_v2 else build_v2_dp4a_dec_lut(dec_lut, rle_mode=rle_mode)
        return ext.entrolut_decompress_v2(
            bitstream_data.contiguous(),
            slab_offsets.contiguous(),
            thread_byte_offsets.contiguous(),
            v2_lut,
            scales.contiguous(),
            int(M),
            int(K),
            int(group_k),
            int(max_slab_bytes),
            bool(scales_transposed),
            bool(apply_scales),
            dtype == torch.bfloat16,
        )

    return ext.entrolut_decompress(
        bitstream_data.contiguous(),
        slab_offsets.contiguous(),
        thread_byte_offsets.contiguous(),
        dec_lut.contiguous(),
        scales.contiguous(),
        int(M),
        int(K),
        int(group_k),
        int(max_slab_bytes),
        bool(scales_transposed),
        bool(apply_scales),
        dtype == torch.bfloat16,
    )
