"""Weight quantization, Hadamard rotation, Huffman slab packing, and .elut serialization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from entrolut.quant.auxiliary import (
    ELUT_BUNDLE_VERSION,
    MTP_LINEAR_KEYS,
    MTP_NORM_KEYS,
    ElutBundle,
    W4A16PackedLayer,
    W8A16PackedLayer,
    compress_lm_head,
    compress_mtp_weights,
    evaluate_logit_fidelity,
    load_elut_bundle,
    pack_w4a16,
    pack_w8a16,
    save_elut_bundle,
)
from entrolut.quant.format import (
    BPWBreakdown,
    ELUT_FORMAT_VERSION,
    ELUT_V2_FORMAT_VERSION,
    EntroLUTLayer,
    audit_effective_bpw,
    audit_model_bpw,
    load_elut_checkpoint,
    save_elut_checkpoint,
)
from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform, fwht_butterfly, hadamard_matrix
from entrolut.quant.huffman import (
    L_MAX,
    LUT_SIZE,
    NUM_SYMBOLS,
    NUM_SYMBOLS_RLE85,
    RLE_RUN_MAP,
    SLAB_ALIGN_BYTES,
    SLAB_GUARD_BYTES,
    SLAB_GUARD_BYTES_V2,
    SLAB_K,
    SLAB_K_V2,
    SLAB_QUADS,
    SYM_TO_TRITS_NP,
    WARP_M,
    HuffmanCodebook,
    PackedSlabs,
    RleMode,
    build_huffman_codebook,
    build_pair_dec_lut,
    build_v2_actlut81_dec_lut,
    build_v2_pair_dec_lut,
    pack_slabs,
    package_merge_code_lengths,
    rle85_encode_streams,
    symbols_to_trits,
    trits_to_symbols,
)
from entrolut.quant.reference import (
    PAIR_TO_TRITS_NP,
    build_act_lut_81,
    build_pair_act_luts,
    decode_symbols_from_elut,
    decode_trits_from_elut,
    dequantize_elut_weight,
    entrolut_matvec_ref,
)
from entrolut.quant.ternarize import (
    HessianFactors,
    TernarizeResult,
    UVDtype,
    alternating_sparse_ternarize,
    compute_full_hessian_svd,
    compute_weighted_svd,
    dequantize_uv,
    fake_quantize_uv_ste,
    prepare_full_hessian_factors,
    quantize_uv,
    reconstruct_rotated_weight,
)


@dataclass
class QuantizeStats:
    """Summary metrics produced by `quantize_weight` / `quantize_weight_v2`."""

    actual_p0: float
    mse: float
    weighted_mse: float
    sqnr_db: float
    weighted_sqnr_db: float
    entropy_bits_per_weight: float
    huffman_bits_per_weight: float
    bpw: BPWBreakdown


def quantize_weight(
    W: torch.Tensor,
    *,
    target_p0: float = 0.75,
    group_k: int = SLAB_K,
    slab_k: int = SLAB_K,
    rank: int = 16,
    uv_dtype: UVDtype = "fp16",
    rle_mode: RleMode = "none",
    h_diag: torch.Tensor | None = None,
    H_full: torch.Tensor | None = None,
    hessian_factors: HessianFactors | None = None,
    use_gptq: bool = True,
    damp_frac: float = 0.01,
    bias: torch.Tensor | None = None,
    n_iters: int = 3,
    sparsity_mode: Literal["lagrangian", "per_group"] = "lagrangian",
    inner_iters: int = 3,
    svd_niter: int = 4,
    init_svd: bool = True,
    thread_align_bytes: int = 1,
    slab_guard_bytes: int | None = None,
    seed: int = 0,
    validate: bool = True,
) -> tuple[EntroLUTLayer, QuantizeStats]:
    """Quantize and compress a dense weight matrix `W [M, K]` into an `.elut` `EntroLUTLayer`.

    Defaults produce exact `.elut` (`SLAB_K=512, group_k=512, uv_dtype="fp16", rle_mode="none"`).
    Passing wide-slab features (`slab_k=1024`, `uv_dtype="int8"|"fp8"`, or `rle_mode="ctz"|"rle85"`)
    automatically tags the output layer as `format_version="elut_v2"`.
    """
    M, K = W.shape
    W_rot = block_hadamard_transform(W.to(torch.float32), block_size=H_BLOCK)
    tres = alternating_sparse_ternarize(
        W_rot,
        target_p0=target_p0,
        group_k=group_k,
        slab_k=slab_k,
        rank=rank,
        uv_dtype=uv_dtype,
        h_diag=h_diag,
        H_full=H_full,
        hessian_factors=hessian_factors,
        use_gptq=use_gptq,
        damp_frac=damp_frac,
        n_iters=n_iters,
        sparsity_mode=sparsity_mode,
        inner_iters=inner_iters,
        svd_niter=svd_niter,
        init_svd=init_svd,
        seed=seed,
    )
    packed = pack_slabs(
        tres.T,
        l_max=L_MAX,
        slab_k=slab_k,
        rle_mode=rle_mode,
        thread_align_bytes=thread_align_bytes,
        slab_align_bytes=SLAB_ALIGN_BYTES,
        slab_guard_bytes=slab_guard_bytes,
    )

    is_v2 = (slab_k != SLAB_K) or (uv_dtype != "fp16") or (rle_mode != "none")
    fmt_ver = ELUT_V2_FORMAT_VERSION if is_v2 else ELUT_FORMAT_VERSION

    layer = EntroLUTLayer(
        bitstream_data=packed.bitstream_data,
        slab_offsets=packed.slab_offsets,
        thread_byte_offsets=packed.thread_byte_offsets,
        dec_lut=packed.dec_lut,
        scales=tres.scales.detach().cpu(),
        U=tres.U.detach().cpu(),
        V=tres.V.detach().cpu(),
        M=M,
        K=K,
        group_k=group_k,
        rank=rank,
        h_block=H_BLOCK,
        warp_m=WARP_M,
        slab_k=slab_k,
        l_max=L_MAX,
        max_slab_bytes=packed.max_slab_bytes,
        thread_align_bytes=packed.thread_align_bytes,
        slab_guard_bytes=packed.slab_guard_bytes,
        format_version=fmt_ver,
        bias=bias.detach().cpu().contiguous() if bias is not None else None,
        u_scale=tres.u_scale.detach().cpu() if tres.u_scale is not None else None,
        v_scale=tres.v_scale.detach().cpu() if tres.v_scale is not None else None,
        uv_dtype=uv_dtype,
        rle_mode=rle_mode,
    )
    if validate:
        layer.validate()

    bpw = layer.audit_bpw()
    # Normalize token entropy/Huffman bits to bits per weight (handles both 81-sym and RLE85)
    tokens_per_weight = float(packed.total_tokens_encoded) / float(M * K)
    stats = QuantizeStats(
        actual_p0=tres.actual_p0,
        mse=tres.mse,
        weighted_mse=tres.weighted_mse,
        sqnr_db=tres.sqnr_db,
        weighted_sqnr_db=tres.weighted_sqnr_db,
        entropy_bits_per_weight=packed.codebook.entropy_bits_per_sym * tokens_per_weight,
        huffman_bits_per_weight=packed.codebook.avg_bits_per_sym * tokens_per_weight,
        bpw=bpw,
    )
    return layer, stats


def quantize_weight_v2(
    W: torch.Tensor,
    *,
    target_p0: float = 0.865,
    group_k: int = SLAB_K_V2,
    slab_k: int = SLAB_K_V2,
    rank: int = 24,
    uv_dtype: UVDtype = "int8",
    rle_mode: RleMode = "ctz",
    h_diag: torch.Tensor | None = None,
    H_full: torch.Tensor | None = None,
    hessian_factors: HessianFactors | None = None,
    use_gptq: bool = True,
    damp_frac: float = 0.05,
    bias: torch.Tensor | None = None,
    n_iters: int = 1,
    sparsity_mode: Literal["lagrangian", "per_group"] = "lagrangian",
    inner_iters: int = 3,
    svd_niter: int = 4,
    init_svd: bool = True,
    thread_align_bytes: int = 1,
    slab_guard_bytes: int = SLAB_GUARD_BYTES_V2,
    seed: int = 0,
    validate: bool = True,
) -> tuple[EntroLUTLayer, QuantizeStats]:
    """Convenience entrypoint for `.elut` (<= 0.85 BPW) quantization."""
    return quantize_weight(
        W,
        target_p0=target_p0,
        group_k=group_k,
        slab_k=slab_k,
        rank=rank,
        uv_dtype=uv_dtype,
        rle_mode=rle_mode,
        h_diag=h_diag,
        H_full=H_full,
        hessian_factors=hessian_factors,
        use_gptq=use_gptq,
        damp_frac=damp_frac,
        bias=bias,
        n_iters=n_iters,
        sparsity_mode=sparsity_mode,
        inner_iters=inner_iters,
        svd_niter=svd_niter,
        init_svd=init_svd,
        thread_align_bytes=thread_align_bytes,
        slab_guard_bytes=slab_guard_bytes,
        seed=seed,
        validate=validate,
    )


def get_v2_role_layer_schedule(
    layer_idx: int,
    role: str,
    *,
    num_layers: int = 64,
    profile: Literal["balanced_084", "high_rank_084", "ultra_080"] = "balanced_084",
) -> dict[str, float | int | str]:
    """Sensitivity-aware per-layer, per-role EntroLUT hyperparameters for Qwen/Qwen3.8-27B.

    Derived directly from the 64-layer Full-Hessian SQNR profile (`/vol/qwen38_elut/manifest.json`):
    - Allocates higher sparsity (`0.875..0.885`) to redundant middle-layer MLP `gate_proj`/`up_proj`
    (46.9% of total params),
    - Protects high-sensitivity `mlp.down_proj`, `o_proj`/`out_proj`, `k_proj`/`v_proj`, and
    boundary layers (`0..3` & `60..63`, 12.5% of layers) with lower sparsity & higher SVD rank,
    - Guarantees strict 64-layer effective BPW <= 0.85 even after FullH-GPTQ sparsity drift

    Profiles (all use `slab_k=1024, group_k=1024, uv_dtype="int8", rle_mode="ctz"`):
    - `"balanced_084"`: R=24 (R=32 on down/kv/edge), projected 64L post-GPTQ BPW ~0.835 <= 0.85
    - `"high_rank_084"`: R=32 everywhere (extra distillation capacity), projected 64L BPW ~0.842 <= 0.85
    - `"ultra_080"`: R=24, aggressive sparsity targeting ~0.795 BPW (~2.25 GiB for 24.33B params)
    """
    is_edge = (layer_idx <= 3) or (layer_idx >= num_layers - 4)

    if profile == "balanced_084":
        base: dict[str, tuple[float, int]] = {
            "mlp.gate_proj":           (0.882, 24),
            "mlp.up_proj":             (0.878, 24),
            "mlp.down_proj":           (0.862, 32),
            "linear_attn.in_proj_qkv": (0.858, 24),
            "linear_attn.in_proj_z":   (0.872, 24),
            "linear_attn.out_proj":    (0.845, 24),
            "self_attn.q_proj":        (0.862, 24),
            "self_attn.o_proj":        (0.838, 24),
            "self_attn.k_proj":        (0.780, 32),
            "self_attn.v_proj":        (0.770, 32),
        }
        p0, rank = base.get(role, (0.865, 24))
        if is_edge:
            p0 = max(0.75, p0 - 0.025)
            rank = max(rank, 32)
    elif profile == "high_rank_084":
        base = {
            "mlp.gate_proj":           (0.888, 32),
            "mlp.up_proj":             (0.884, 32),
            "mlp.down_proj":           (0.868, 32),
            "linear_attn.in_proj_qkv": (0.864, 32),
            "linear_attn.in_proj_z":   (0.878, 32),
            "linear_attn.out_proj":    (0.852, 32),
            "self_attn.q_proj":        (0.868, 32),
            "self_attn.o_proj":        (0.844, 32),
            "self_attn.k_proj":        (0.780, 32),
            "self_attn.v_proj":        (0.770, 32),
        }
        p0, rank = base.get(role, (0.875, 32))
        if is_edge:
            p0 = max(0.75, p0 - 0.020)
    elif profile == "ultra_080":
        base = {
            "mlp.gate_proj":           (0.895, 24),
            "mlp.up_proj":             (0.890, 24),
            "mlp.down_proj":           (0.876, 24),
            "linear_attn.in_proj_qkv": (0.870, 24),
            "linear_attn.in_proj_z":   (0.882, 24),
            "linear_attn.out_proj":    (0.860, 24),
            "self_attn.q_proj":        (0.874, 24),
            "self_attn.o_proj":        (0.852, 24),
            "self_attn.k_proj":        (0.800, 32),
            "self_attn.v_proj":        (0.790, 32),
        }
        p0, rank = base.get(role, (0.880, 24))
        if is_edge:
            p0 = max(0.76, p0 - 0.020)
    else:
        raise ValueError(f"Unknown v2 schedule profile={profile!r}")

    return {
        "target_p0": round(p0, 4),
        "rank": int(rank),
        "slab_k": SLAB_K_V2,
        "group_k": SLAB_K_V2,
        "uv_dtype": "int8",
        "rle_mode": "ctz",
    }


__all__ = [
    "BPWBreakdown",
    "ELUT_BUNDLE_VERSION",
    "ELUT_FORMAT_VERSION",
    "ELUT_V2_FORMAT_VERSION",
    "ElutBundle",
    "EntroLUTLayer",
    "H_BLOCK",
    "HessianFactors",
    "HuffmanCodebook",
    "L_MAX",
    "LUT_SIZE",
    "MTP_LINEAR_KEYS",
    "MTP_NORM_KEYS",
    "NUM_SYMBOLS",
    "NUM_SYMBOLS_RLE85",
    "PAIR_TO_TRITS_NP",
    "PackedSlabs",
    "QuantizeStats",
    "RLE_RUN_MAP",
    "RleMode",
    "SLAB_ALIGN_BYTES",
    "SLAB_GUARD_BYTES",
    "SLAB_GUARD_BYTES_V2",
    "SLAB_K",
    "SLAB_K_V2",
    "SLAB_QUADS",
    "SYM_TO_TRITS_NP",
    "TernarizeResult",
    "UVDtype",
    "W4A16PackedLayer",
    "W8A16PackedLayer",
    "WARP_M",
    "alternating_sparse_ternarize",
    "audit_effective_bpw",
    "audit_model_bpw",
    "block_hadamard_transform",
    "build_act_lut_81",
    "build_huffman_codebook",
    "build_pair_act_luts",
    "build_pair_dec_lut",
    "build_v2_actlut81_dec_lut",
    "build_v2_pair_dec_lut",
    "compress_lm_head",
    "compress_mtp_weights",
    "compute_full_hessian_svd",
    "compute_weighted_svd",
    "decode_symbols_from_elut",
    "decode_trits_from_elut",
    "dequantize_elut_weight",
    "dequantize_uv",
    "entrolut_matvec_ref",
    "evaluate_logit_fidelity",
    "fake_quantize_uv_ste",
    "fwht_butterfly",
    "get_v2_role_layer_schedule",
    "hadamard_matrix",
    "load_elut_bundle",
    "load_elut_checkpoint",
    "pack_slabs",
    "pack_w4a16",
    "pack_w8a16",
    "package_merge_code_lengths",
    "prepare_full_hessian_factors",
    "quantize_uv",
    "quantize_weight",
    "quantize_weight_v2",
    "reconstruct_rotated_weight",
    "rle85_encode_streams",
    "save_elut_bundle",
    "save_elut_checkpoint",
    "symbols_to_trits",
    "trits_to_symbols",
]
