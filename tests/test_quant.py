"""Unit and roundtrip tests for Hadamard, ternarization, Huffman packing, and .elut format."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch

from entrolut.quant import (
    ELUT_BUNDLE_VERSION,
    ELUT_FORMAT_VERSION,
    ELUT_V2_FORMAT_VERSION,
    H_BLOCK,
    L_MAX,
    LUT_SIZE,
    MTP_LINEAR_KEYS,
    MTP_NORM_KEYS,
    NUM_SYMBOLS,
    NUM_SYMBOLS_RLE85,
    SLAB_ALIGN_BYTES,
    SLAB_GUARD_BYTES,
    SLAB_GUARD_BYTES_V2,
    SLAB_K,
    SLAB_K_V2,
    WARP_M,
    ElutBundle,
    EntroLUTLayer,
    W4A16PackedLayer,
    W8A16PackedLayer,
    alternating_sparse_ternarize,
    audit_effective_bpw,
    audit_model_bpw,
    block_hadamard_transform,
    build_act_lut_81,
    build_huffman_codebook,
    build_pair_act_luts,
    build_pair_dec_lut,
    build_v2_actlut81_dec_lut,
    build_v2_pair_dec_lut,
    compress_lm_head,
    compress_mtp_weights,
    decode_symbols_from_elut,
    decode_trits_from_elut,
    dequantize_elut_weight,
    dequantize_uv,
    entrolut_matvec_ref,
    evaluate_logit_fidelity,
    fake_quantize_uv_ste,
    fwht_butterfly,
    get_v2_role_layer_schedule,
    hadamard_matrix,
    load_elut_bundle,
    load_elut_checkpoint,
    pack_slabs,
    pack_w4a16,
    pack_w8a16,
    package_merge_code_lengths,
    quantize_uv,
    quantize_weight,
    quantize_weight_v2,
    reconstruct_rotated_weight,
    rle85_encode_streams,
    save_elut_bundle,
    save_elut_checkpoint,
    symbols_to_trits,
    trits_to_symbols,
)


# 1. Block Walsh-Hadamard Transform Tests


def test_hadamard_orthogonality_and_symmetry():
    H = hadamard_matrix(H_BLOCK, dtype=torch.float32)
    assert H.shape == (256, 256)
    # Symmetric: H == H^T
    assert torch.allclose(H, H.t(), atol=1e-7)
    # Orthogonal involution: H @ H == I
    eye = torch.eye(256, dtype=torch.float32)
    err = (H @ H - eye).abs().max().item()
    assert err < 1e-6, f"H @ H max error {err}"
    # Entries are exactly +/- 1/16
    assert torch.allclose(H.abs(), torch.full_like(H, 1.0 / 16.0), atol=0.0)


@pytest.mark.parametrize("shape", [(256,), (256, 512), (1024, 1024), (2, 4, 512)])
def test_fwht_butterfly_matches_matmul_and_self_inverse(shape):
    torch.manual_seed(42)
    x = torch.randn(shape, dtype=torch.float32)
    y_gemm = block_hadamard_transform(x, block_size=256, use_matmul=True)
    y_bfly = fwht_butterfly(x, block_size=256, normalize=True)

    assert y_gemm.shape == shape
    assert y_bfly.shape == shape
    assert (y_gemm - y_bfly).abs().max().item() < 1e-5

    # Self-inverse (involution)
    x_rec = block_hadamard_transform(y_gemm, block_size=256)
    assert (x_rec - x).abs().max().item() < 1e-5

    # Inner product preservation on 2D matrices
    if len(shape) == 2:
        M, K = shape
        v = torch.randn((3, K), dtype=torch.float32)
        v_rot = block_hadamard_transform(v, block_size=256)
        dense_out = v @ x.t()
        rot_out = v_rot @ y_gemm.t()
        assert (dense_out - rot_out).abs().max().item() < 1e-4


def test_fwht_fp16_bf16_dtypes():
    torch.manual_seed(7)
    for dt in (torch.float16, torch.bfloat16):
        x = torch.randn((4, 512), dtype=dt)
        y = block_hadamard_transform(x, block_size=256)
        assert y.dtype == dt
        x_back = block_hadamard_transform(y, block_size=256)
        tol = 1e-2 if dt == torch.float16 else 5e-2
        assert (x_back.float() - x.float()).abs().max().item() < tol


# 2. Symbol Mapping, Package-Merge Huffman, and Pair LUT Tests


def test_4trit_symbol_mapping_determinism():
    # Verify exact mapping: 0->0, +1->1, -1->2, sym = d0 + 3*d1 + 9*d2 + 27*d3
    T = torch.zeros((32, 512), dtype=torch.int8)
    # Put specific quads in row 0
    T[0, 0:4] = torch.tensor([0, 0, 0, 0], dtype=torch.int8)     # sym = 0
    T[0, 4:8] = torch.tensor([1, 0, 0, 0], dtype=torch.int8)     # sym = 1
    T[0, 8:12] = torch.tensor([-1, 0, 0, 0], dtype=torch.int8)   # sym = 2
    T[0, 12:16] = torch.tensor([0, 1, -1, 1], dtype=torch.int8)  # 0 + 3*1 + 9*2 + 27*1 = 48
    T[0, 16:20] = torch.tensor([-1, -1, -1, -1], dtype=torch.int8)  # 2+6+18+54 = 80

    syms = trits_to_symbols(T)
    assert syms.shape == (1, 1, 32, 128)
    assert int(syms[0, 0, 0, 0]) == 0
    assert int(syms[0, 0, 0, 1]) == 1
    assert int(syms[0, 0, 0, 2]) == 2
    assert int(syms[0, 0, 0, 3]) == 48
    assert int(syms[0, 0, 0, 4]) == 80

    T_rec = symbols_to_trits(syms)
    assert torch.equal(T_rec, T)


def test_package_merge_lmax10_extreme_skew_and_edge_cases():
    # Extreme geometric/Fibonacci-like skew across all 81 symbols (unconstrained Huffman would exceed 10 bits)
    counts = np.array([1 if i > 20 else (1 << (20 - i)) for i in range(NUM_SYMBOLS)], dtype=np.int64)
    counts[0] = 10_000_000
    lens = package_merge_code_lengths(counts, l_max=L_MAX)
    assert int(lens.min()) >= 1
    assert int(lens.max()) <= L_MAX
    kraft = sum(1 << (L_MAX - int(l)) for l in lens)
    assert kraft == (1 << L_MAX)

    cb = build_huffman_codebook(counts, l_max=L_MAX)
    assert cb.dec_lut.shape == (LUT_SIZE,)
    assert cb.dec_lut.dtype == torch.uint16
    assert cb.avg_bits_per_sym >= cb.entropy_bits_per_sym - 1e-9

    # Verify every 10-bit peek decodes cleanly and matches pair_dec_lut
    pair_lut = build_pair_dec_lut(cb.dec_lut)
    assert pair_lut.shape == (LUT_SIZE,)
    assert pair_lut.dtype == torch.uint16
    raw_dec = cb.dec_lut.to(torch.int32)
    raw_pair = pair_lut.to(torch.int32)
    assert torch.equal(raw_dec >> 7, raw_pair >> 8)
    sym_from_pair = (raw_pair & 0x0F) + 9 * ((raw_pair >> 4) & 0x0F)
    assert torch.equal(raw_dec & 0x7F, sym_from_pair)

    # Edge case: single active symbol (all zeros)
    counts_one = np.zeros(NUM_SYMBOLS, dtype=np.int64)
    counts_one[0] = 50000
    cb_one = build_huffman_codebook(counts_one, l_max=L_MAX)
    assert int(cb_one.code_lens[0]) == 1

    # Edge case: uniform 81 symbols
    counts_unif = np.full(NUM_SYMBOLS, 1000, dtype=np.int64)
    cb_unif = build_huffman_codebook(counts_unif, l_max=L_MAX)
    assert set(cb_unif.code_lens.tolist()).issubset({6, 7})


def test_act_lut_81_matches_pair_lut_exact():
    torch.manual_seed(123)
    x_quad = torch.randn((4, 128, 4), dtype=torch.float32)
    lut81 = build_act_lut_81(x_quad)            # [4, 128, 81]
    lo, hi = build_pair_act_luts(x_quad)        # [4, 128, 9] each
    assert lut81.shape == (4, 128, 81)
    assert torch.allclose(lut81[..., 0], torch.zeros_like(lut81[..., 0]), atol=0.0)
    for sym in range(NUM_SYMBOLS):
        recombined = lo[..., sym % 9] + hi[..., sym // 9]
        assert (lut81[..., sym] - recombined).abs().max().item() < 1e-6


# 3. 0-Bit-Error Slab-Interleaved Packing & Decoding Roundtrip Tests


@pytest.mark.parametrize(
    "shape,p0,thread_align",
    [
        ((256, 512), 0.75, 1),
        ((256, 512), 0.82, 1),
        ((256, 512), 0.65, 4),
        ((256, 512), 1.00, 1),   # All-zero degenerate boundary test (min stream len 16B)
        ((256, 512), 0.00, 1),   # Dense random {-1,+1} test (long codes up to 10 bits)
        ((1024, 1024), 0.78, 1),
    ],
)
def test_zero_bit_error_slab_roundtrip(shape, p0, thread_align):
    M, K = shape
    torch.manual_seed(int(p0 * 1000) + M + thread_align)
    if p0 == 1.0:
        T = torch.zeros((M, K), dtype=torch.int8)
    else:
        u = torch.rand((M, K))
        signs = torch.where(torch.rand((M, K)) < 0.5, torch.ones((M, K), dtype=torch.int8), -torch.ones((M, K), dtype=torch.int8))
        T = torch.where(u < p0, torch.zeros((M, K), dtype=torch.int8), signs)

    packed = pack_slabs(T, thread_align_bytes=thread_align, slab_guard_bytes=SLAB_GUARD_BYTES)

    # Check alignment & shape invariants
    assert packed.bitstream_data.dtype == torch.uint8
    assert packed.bitstream_data.numel() % SLAB_ALIGN_BYTES == 0
    assert packed.slab_offsets.dtype == torch.uint32
    assert tuple(packed.slab_offsets.shape) == (M // WARP_M, K // SLAB_K + 1)
    assert packed.thread_byte_offsets.dtype == torch.uint16
    assert tuple(packed.thread_byte_offsets.shape) == (M // WARP_M, K // SLAB_K, WARP_M)

    # Wrap in an EntroLUTLayer and validate + roundtrip decode via BOTH dec_lut and pair_dec_lut
    layer = EntroLUTLayer(
        bitstream_data=packed.bitstream_data,
        slab_offsets=packed.slab_offsets,
        thread_byte_offsets=packed.thread_byte_offsets,
        dec_lut=packed.dec_lut,
        scales=torch.ones((M, K // SLAB_K), dtype=torch.float16),
        U=torch.empty((M, 0), dtype=torch.float16),
        V=torch.empty((0, K), dtype=torch.float16),
        M=M,
        K=K,
        group_k=SLAB_K,
        rank=0,
        max_slab_bytes=packed.max_slab_bytes,
        thread_align_bytes=thread_align,
        slab_guard_bytes=SLAB_GUARD_BYTES,
    )
    layer.validate()

    # Check 0-bit-error roundtrip through dec_lut
    T_dec = decode_trits_from_elut(layer, use_pair_lut=False)
    assert torch.equal(T_dec, T), f"Decoded trits differ from input! mismatches={(T_dec != T).sum().item()}"

    # Check 0-bit-error roundtrip through pair_dec_lut (CUDA Variant B)
    T_dec_pair = decode_trits_from_elut(layer, use_pair_lut=True)
    assert torch.equal(T_dec_pair, T), "pair_dec_lut decoded trits differ from input!"


# 4. Ternarization + Weighted SVD & Hessian Calibration Tests


def test_ternarize_hessian_and_svd_improve_quality():
    torch.manual_seed(99)
    M, K = 256, 512
    # Construct structured weight: Gaussian bulk + strong rank-8 low-rank signal
    base = 0.02 * torch.randn((M, K))
    u_true = 0.15 * torch.randn((M, 8))
    v_true = 0.15 * torch.randn((8, K))
    W = base + u_true @ v_true
    W_rot = block_hadamard_transform(W, block_size=256)

    # 1. Rank-16 SVD must significantly improve SQNR over Rank-0 (and SVD-first beats T-first)
    res_r0 = alternating_sparse_ternarize(W_rot, target_p0=0.78, group_k=512, rank=0)
    res_r16_tfirst = alternating_sparse_ternarize(
        W_rot, target_p0=0.78, group_k=512, rank=16, n_iters=3, init_svd=False
    )
    res_r16 = alternating_sparse_ternarize(
        W_rot, target_p0=0.78, group_k=512, rank=16, n_iters=3, init_svd=True
    )
    assert abs(res_r0.actual_p0 - 0.78) < 0.02
    assert abs(res_r16.actual_p0 - 0.78) < 0.02
    assert res_r16.sqnr_db > res_r0.sqnr_db + 10.0, (
        f"Expected Rank-16 SVD-first to boost SQNR >10 dB: r0={res_r0.sqnr_db:.2f} dB, r16={res_r16.sqnr_db:.2f} dB"
    )
    assert res_r16.sqnr_db > res_r16_tfirst.sqnr_db + 3.0, (
        f"Expected SVD-first to beat T-first: svd_first={res_r16.sqnr_db:.2f} dB, t_first={res_r16_tfirst.sqnr_db:.2f} dB"
    )

    # 2. Diagonal-Hessian weighted mode must achieve lower weighted MSE when activations are non-uniform
    h_diag = torch.ones(K)
    h_diag[:64] = 100.0  # First 64 rotated channels carry heavy activation energy
    res_iso = alternating_sparse_ternarize(W_rot, target_p0=0.78, group_k=512, rank=16, h_diag=None)
    res_hess = alternating_sparse_ternarize(W_rot, target_p0=0.78, group_k=512, rank=16, h_diag=h_diag)

    W_hat_iso = reconstruct_rotated_weight(res_iso.T, res_iso.scales, res_iso.U, res_iso.V, group_k=512)
    W_hat_hess = reconstruct_rotated_weight(res_hess.T, res_hess.scales, res_hess.U, res_hess.V, group_k=512)
    h_norm = h_diag / h_diag.mean()
    wmse_iso = (((W_rot - W_hat_iso) ** 2) * h_norm.unsqueeze(0)).mean().item()
    wmse_hess = (((W_rot - W_hat_hess) ** 2) * h_norm.unsqueeze(0)).mean().item()
    assert wmse_hess < wmse_iso * 0.85, (
        f"Expected Hessian-weighted quantization to cut weighted MSE: iso={wmse_iso:.3e}, hess={wmse_hess:.3e}"
    )


def test_full_hessian_svd_and_gptq_crush_correlated_activation_sinks():
    """Verify Full-Hessian Cholesky SVD + Block-128 GPTQ handle correlated power-law activations."""
    torch.manual_seed(42)
    M, K = 256, 512
    # Realistic LLM power-law activation covariance rotated by H_256
    Q = torch.linalg.qr(torch.randn(K, K)).Q
    eig_std = torch.arange(1, K + 1, dtype=torch.float32).pow(-0.8) * 10.0
    X_cal = (torch.randn(2048, K) * eig_std) @ Q.t()
    X_val = (torch.randn(512, K) * eig_std) @ Q.t()
    W = 0.02 * torch.randn(M, K)

    X_cal_rot = block_hadamard_transform(X_cal, block_size=256)
    X_val_rot = block_hadamard_transform(X_val, block_size=256)
    W_rot = block_hadamard_transform(W, block_size=256)

    H_full = (X_cal_rot.t() @ X_cal_rot) / float(X_cal_rot.shape[0])
    h_diag = torch.diag(H_full)

    res_diag = alternating_sparse_ternarize(W_rot, target_p0=0.78, group_k=512, rank=16, h_diag=h_diag)
    res_fsvd = alternating_sparse_ternarize(
        W_rot, target_p0=0.78, group_k=512, rank=16, H_full=H_full, use_gptq=False, damp_frac=0.05, n_iters=2
    )
    res_gptq = alternating_sparse_ternarize(
        W_rot, target_p0=0.78, group_k=512, rank=16, H_full=H_full, use_gptq=True, damp_frac=0.05, n_iters=2
    )

    def _val_act_sqnr(res):
        w_hat = reconstruct_rotated_weight(res.T, res.scales, res.U, res.V, group_k=512)
        y_true = X_val_rot @ W_rot.t()
        diff = X_val_rot @ (W_rot - w_hat).t()
        return 10.0 * float(torch.log10((y_true ** 2).mean() / (diff ** 2).mean().clamp_min(1e-30)).item())

    sq_diag = _val_act_sqnr(res_diag)
    sq_fsvd = _val_act_sqnr(res_fsvd)
    sq_gptq = _val_act_sqnr(res_gptq)

    # Verify sparsity stays tightly locked to target_p0 even with GPTQ error feedback
    assert abs(res_gptq.actual_p0 - 0.78) < 0.02, f"GPTQ sparsity drifted: {res_gptq.actual_p0:.4f}"
    # Verify held-out activation-space SQNR gains over diagonal Hessian
    assert sq_fsvd > sq_diag + 6.0, f"Expected Full-H SVD to beat diagH by >6 dB: {sq_fsvd:.2f} vs {sq_diag:.2f}"
    assert sq_gptq > sq_fsvd + 1.5, f"Expected GPTQ to improve over Full-H SVD: {sq_gptq:.2f} vs {sq_fsvd:.2f}"

    # Verify end-to-end quantize_weight(..., H_full=H_full) passes validation & matvec oracle
    layer, stats = quantize_weight(
        W, target_p0=0.78, group_k=512, rank=16, H_full=H_full, use_gptq=True, damp_frac=0.05, n_iters=2
    )
    y_ref = entrolut_matvec_ref(layer, X_val[:4])
    W_hat_full = dequantize_elut_weight(layer, unrotate=True)
    assert (y_ref - X_val[:4] @ W_hat_full.t()).abs().max().item() < 1e-4


def test_ternarize_per_group_and_per_row_modes():
    torch.manual_seed(11)
    W_rot = block_hadamard_transform(0.02 * torch.randn((256, 1024)))
    res_pg = alternating_sparse_ternarize(
        W_rot, target_p0=0.75, group_k=512, rank=16, sparsity_mode="per_group"
    )
    assert res_pg.scales.shape == (256, 2)
    assert abs(res_pg.actual_p0 - 0.75) < 0.02

    res_row = alternating_sparse_ternarize(
        W_rot, target_p0=0.75, group_k=1024, rank=16, sparsity_mode="lagrangian"
    )
    assert res_row.scales.shape == (256, 1)
    assert abs(res_row.actual_p0 - 0.75) < 0.02


# 5. End-to-End `.elut` Matvec Oracle, Serialization & Honest BPW Audit


@pytest.mark.parametrize(
    "M,K,group_k,rank,use_bias",
    [
        (256, 512, 512, 16, False),
        (256, 512, 512, 0, True),
        (1024, 1024, 512, 16, False),
        (1024, 1024, 1024, 32, True),
    ],
)
def test_end_to_end_matvec_oracle_and_serialization(tmp_path: Path, M, K, group_k, rank, use_bias):
    torch.manual_seed(2026 + M + K + rank)
    W = 0.02 * torch.randn((M, K), dtype=torch.float32)
    bias = 0.01 * torch.randn((M,), dtype=torch.float32) if use_bias else None

    layer, stats = quantize_weight(
        W, target_p0=0.78, group_k=group_k, rank=rank, bias=bias, n_iters=2
    )

    # Save and reload `.elut` file -> exact bit-identical roundtrip
    elut_path = tmp_path / f"layer_{M}x{K}_r{rank}.elut"
    layer.save(elut_path)
    loaded = EntroLUTLayer.load(elut_path)
    assert loaded.format_version == ELUT_FORMAT_VERSION
    assert torch.equal(loaded.bitstream_data, layer.bitstream_data)
    assert torch.equal(loaded.slab_offsets, layer.slab_offsets)
    assert torch.equal(loaded.thread_byte_offsets, layer.thread_byte_offsets)
    assert torch.equal(loaded.dec_lut, layer.dec_lut)
    assert torch.equal(loaded.scales, layer.scales)
    assert torch.equal(loaded.U, layer.U)
    assert torch.equal(loaded.V, layer.V)
    if use_bias:
        assert loaded.bias is not None and torch.equal(loaded.bias, bias)

    # Dense dequantized weight reference: W_hat = (alpha*T + U@V) @ H_256
    W_hat = dequantize_elut_weight(loaded, unrotate=True)
    assert W_hat.shape == (M, K)

    # Verify ActLUT matvec matches dense W_hat @ x for B=1 (1D) and B=4 (2D)
    for x in [torch.randn((K,), dtype=torch.float32), torch.randn((4, K), dtype=torch.float32)]:
        y_dense = x @ W_hat.t()
        if bias is not None:
            y_dense = y_dense + bias

        y_lut81 = entrolut_matvec_ref(loaded, x, use_pair_lut=False, act_lut_dtype=torch.float32)
        y_pair = entrolut_matvec_ref(loaded, x, use_pair_lut=True, act_lut_dtype=torch.float32)

        err_81 = (y_lut81 - y_dense).abs().max().item()
        err_pair = (y_pair - y_dense).abs().max().item()
        assert err_81 < 1e-4, f"ActLUT[81] vs dense max_abs_err={err_81:.3e}"
        assert err_pair < 1e-4, f"PairLUT[9+9] vs dense max_abs_err={err_pair:.3e}"
        assert (y_lut81 - y_pair).abs().max().item() < 1e-5

        # Also check FP16 ActLUT path (mirrors GPU FP16 SMEM ActLUT + FP32 accumulation)
        x_fp16 = x.to(torch.float16)
        y_fp16_lut = entrolut_matvec_ref(loaded, x_fp16, use_pair_lut=False, act_lut_dtype=torch.float16)
        y_fp16_dense = (x_fp16.float() @ W_hat.t() + (bias if bias is not None else 0.0))
        err_fp16 = (y_fp16_lut.float() - y_fp16_dense).abs().max().item()
        assert err_fp16 < 1e-2, f"FP16 ActLUT max_abs_err={err_fp16:.3e} >= 1e-2"

    # Effective BPW audit matches manual formula bit-for-bit
    manual_bytes = (
        loaded.bitstream_data.numel() * loaded.bitstream_data.element_size()
        + loaded.slab_offsets.numel() * loaded.slab_offsets.element_size()
        + loaded.thread_byte_offsets.numel() * loaded.thread_byte_offsets.element_size()
        + loaded.dec_lut.numel() * loaded.dec_lut.element_size()
        + loaded.scales.numel() * loaded.scales.element_size()
        + loaded.U.numel() * loaded.U.element_size()
        + loaded.V.numel() * loaded.V.element_size()
    )
    bpw = loaded.audit_bpw()
    assert bpw.total_bytes == manual_bytes
    assert abs(bpw.effective_bpw - (manual_bytes * 8.0) / (M * K)) < 1e-12
    assert stats.bpw == bpw


def test_realistic_bpw_and_checkpoint_roundtrip(tmp_path: Path):
    """Verify realistic Effective BPW <= 1.25 on LLM-like matrix aspect ratios & multi-layer checkpoint."""
    torch.manual_seed(777)
    # Representative 1024x5120 projection (exact Qwen3.8-27B K=5120 dim, 1/5th M for fast CPU test)
    W1 = 0.02 * torch.randn((1024, 5120), dtype=torch.float32)
    W2 = 0.02 * torch.randn((1024, 1024), dtype=torch.float32)

    t0 = time.perf_counter()
    layer1, stats1 = quantize_weight(W1, target_p0=0.78, group_k=512, rank=16, n_iters=2)
    elapsed = time.perf_counter() - t0
    layer2, stats2 = quantize_weight(W2, target_p0=0.80, group_k=512, rank=16, n_iters=2)

    print(f"\n[1024x5120 p0=0.78 gk=512 R=16] {stats1.bpw.summary()} | SQNR={stats1.sqnr_db:.2f} dB | time={elapsed:.2f}s")
    print(f"[1024x1024 p0=0.80 gk=512 R=16] {stats2.bpw.summary()} | SQNR={stats2.sqnr_db:.2f} dB")

    # Even at M=1024 (5x higher U/V SVD overhead than 5120x17408), BPW must be near/below target
    # On 1024x5120: SVD overhead is 16*(1024+5120)*16 / (1024*5120) = 0.30 BPW (vs 0.065 BPW on 5120x17408)
    # Check bitstream + metadata (excl. small-M SVD distortion) is strictly <= 1.15 BPW:
    non_svd_bpw = stats1.bpw.effective_bpw - stats1.bpw.svd_bpw
    assert non_svd_bpw < 1.12, f"Expected non-SVD BPW < 1.12 at p0=0.78, got {non_svd_bpw:.4f}"

    # Verify projected 5120x17408 effective BPW (where rank=16 SVD is 0.0648 BPW) is well under 1.25 BPW
    proj_svd_bpw = 16.0 * (5120 + 17408) * 16 / (5120 * 17408)
    assert non_svd_bpw + proj_svd_bpw < 1.20, (
        f"Projected Qwen-27B 5120x17408 Effective BPW too high: {non_svd_bpw + proj_svd_bpw:.4f}"
    )

    # Multi-layer checkpoint save/load + model BPW audit
    ckpt = tmp_path / "model.elut"
    save_elut_checkpoint({"layer0.proj_a": layer1, "layer0.proj_b": layer2}, ckpt)
    loaded = load_elut_checkpoint(ckpt)
    assert set(loaded.keys()) == {"layer0.proj_a", "layer0.proj_b"}
    assert torch.equal(loaded["layer0.proj_a"].bitstream_data, layer1.bitstream_data)
    assert torch.equal(loaded["layer0.proj_b"].dec_lut, layer2.dec_lut)

    model_audit = audit_model_bpw(loaded)
    assert model_audit["num_layers"] == 2
    assert model_audit["num_weights"] == 1024 * 5120 + 1024 * 1024
    assert model_audit["total_bytes"] == stats1.bpw.total_bytes + stats2.bpw.total_bytes


def test_packer_throughput_on_cpu():
    """Ensure vectorized slab packer hits multi-million weights/sec on CPU."""
    torch.manual_seed(0)
    M, K = 1024, 2048  # 2.1M weights = 524K symbols
    u = torch.rand((M, K))
    signs = torch.where(torch.rand((M, K)) < 0.5, torch.ones((M, K), dtype=torch.int8), -torch.ones((M, K), dtype=torch.int8))
    T = torch.where(u < 0.78, torch.zeros((M, K), dtype=torch.int8), signs)

    t0 = time.perf_counter()
    packed = pack_slabs(T)
    dt = time.perf_counter() - t0
    w_per_sec = (M * K) / max(dt, 1e-6)
    print(f"\n[Packer CPU benchmark] {M}x{K} ({M*K/1e6:.2f}M weights) packed in {dt*1000:.1f} ms ({w_per_sec/1e6:.1f}M weights/s)")
    # Must be > 2M weights/s even on slow CPU (so 89M weight layer packs in < 45s worst case, typically ~2s)
    assert w_per_sec > 2_000_000, f"Packer too slow: {w_per_sec/1e6:.2f}M weights/s"
    assert packed.bitstream_data.numel() % 16 == 0


# 6. EntroLUT (<= 0.85 BPW): Zero-Skip ctz/RLE85, SLAB_K=1024, INT8/FP8 U/V


def test_v2_rle85_greedy_run_encoding_exact():
    # Craft deterministic streams exercising runs of length 1, 2, 3, 4, 7, 8, 15, 16, 17, 256
    s = np.ones((2, 256), dtype=np.uint8)
    s[0, 0:1] = 0          # run 1 -> [0]
    s[0, 2:4] = 0          # run 2 -> [81]
    s[0, 5:8] = 0          # run 3 -> [81, 0]
    s[0, 10:14] = 0        # run 4 -> [82]
    s[0, 15:22] = 0        # run 7 -> [82, 81, 0]
    s[0, 25:41] = 0        # run 16 -> [84]
    s[0, 45:62] = 0        # run 17 -> [84, 0]
    s[1, :] = 0            # run 256 -> 16 x [84]

    padded, lens = rle85_encode_streams(s)
    assert int(lens[1]) == 16
    assert list(padded[1, :16]) == [84] * 16
    row0 = list(padded[0, : int(lens[0])])
    # Verify exact prefix of row 0: [0, 1, 81, 1, 81, 0, 1, 1, 82, 1, 82, 81, 0,...]
    assert row0[:13] == [0, 1, 81, 1, 81, 0, 1, 1, 82, 1, 82, 81, 0]


@pytest.mark.parametrize(
    "rle_mode,p0",
    [
        ("ctz", 0.72),
        ("ctz", 0.82),
        ("ctz", 0.87),
        ("ctz", 1.00),     # All-zero degenerate slab (tests 16B tail guard + max 10x ctz skip)
        ("ctz", 0.00),     # All-nonzero dense edge case
        ("rle85", 0.82),
        ("rle85", 0.87),
        ("rle85", 1.00),   # All-zero degenerate slab (16 tokens = 2-byte stream)
        ("rle85", 0.00),
    ],
)
def test_v2_zero_bit_error_zero_skip_roundtrip(rle_mode, p0):
    M, K = 256, 1024  # SLAB_K = 1024 (256 quads/row/slab)
    torch.manual_seed(500 + int(p0 * 100) + (1 if rle_mode == "rle85" else 0))
    if p0 == 1.0:
        T = torch.zeros((M, K), dtype=torch.int8)
    else:
        u = torch.rand((M, K))
        signs = torch.where(torch.rand((M, K)) < 0.5, torch.ones((M, K), dtype=torch.int8), -torch.ones((M, K), dtype=torch.int8))
        T = torch.where(u < p0, torch.zeros((M, K), dtype=torch.int8), signs)

    packed = pack_slabs(T, slab_k=SLAB_K_V2, rle_mode=rle_mode)
    assert packed.bitstream_data.numel() % 16 == 0
    assert tuple(packed.slab_offsets.shape) == (M // WARP_M, K // SLAB_K_V2 + 1)
    assert tuple(packed.thread_byte_offsets.shape) == (M // WARP_M, K // SLAB_K_V2, WARP_M)

    layer = EntroLUTLayer(
        bitstream_data=packed.bitstream_data,
        slab_offsets=packed.slab_offsets,
        thread_byte_offsets=packed.thread_byte_offsets,
        dec_lut=packed.dec_lut,
        scales=torch.ones((M, K // SLAB_K_V2), dtype=torch.float16),
        U=torch.empty((M, 0), dtype=torch.int8),
        V=torch.empty((0, K), dtype=torch.int8),
        u_scale=torch.empty((M,), dtype=torch.float16),
        v_scale=torch.empty((0,), dtype=torch.float16),
        M=M,
        K=K,
        group_k=SLAB_K_V2,
        slab_k=SLAB_K_V2,
        rank=0,
        max_slab_bytes=packed.max_slab_bytes,
        slab_guard_bytes=packed.slab_guard_bytes,
        format_version=ELUT_V2_FORMAT_VERSION,
        uv_dtype="int8",
        rle_mode=rle_mode,
    )
    layer.validate()

    # Verify 0-bit-error decode through BOTH v2_actlut81_dec_lut and v2_pair_dec_lut
    syms_81, stats_81 = decode_symbols_from_elut(layer, use_pair_lut=False, return_skip_stats=True)
    syms_pair, stats_pair = decode_symbols_from_elut(layer, use_pair_lut=True, return_skip_stats=True)
    assert torch.equal(symbols_to_trits(syms_81), T)
    assert torch.equal(symbols_to_trits(syms_pair), T)
    assert stats_81["iters_saved_pct"] == stats_pair["iters_saved_pct"]

    if p0 >= 0.87:
        assert stats_pair["iters_saved_pct"] > 24.0, f"Expected >24% loop skip at p0={p0}, got {stats_pair}"


@pytest.mark.parametrize("uv_dtype", ["int8", "fp8"])
def test_v2_uv_quantization_and_ste_distillation_hook(tmp_path: Path, uv_dtype):
    torch.manual_seed(321)
    M, K, R = 256, 1024, 24
    W = 0.02 * torch.randn(M, K) + 0.08 * torch.randn(M, 8) @ torch.randn(8, K)

    # 1. Verify STE QAT forward matches quantize_uv and backward passes gradients to master U, V
    U_m = (0.1 * torch.randn(M, R)).requires_grad_(True)
    V_m = (0.1 * torch.randn(R, K)).requires_grad_(True)
    U_ste, V_ste = fake_quantize_uv_ste(U_m, V_m, uv_dtype=uv_dtype)
    U_q, V_q, u_sc, v_sc = quantize_uv(U_m.detach(), V_m.detach(), uv_dtype=uv_dtype)
    U_dq, V_dq = dequantize_uv(U_q, V_q, u_sc, v_sc, dtype=torch.float32)
    assert torch.allclose(U_ste.detach(), U_dq, atol=0.0)
    assert torch.allclose(V_ste.detach(), V_dq, atol=0.0)
    ((U_ste @ V_ste) ** 2).mean().backward()
    assert U_m.grad is not None and U_m.grad.abs().sum().item() > 0
    assert V_m.grad is not None and V_m.grad.abs().sum().item() > 0

    # 2. End-to-end quantize_weight_v2 +.elut save/load + matvec oracle + effective BPW audit
    layer, stats = quantize_weight_v2(
        W, target_p0=0.87, rank=R, uv_dtype=uv_dtype, rle_mode="ctz", n_iters=2
    )
    assert layer.format_version == ELUT_V2_FORMAT_VERSION
    assert layer.slab_k == SLAB_K_V2 and layer.group_k == SLAB_K_V2
    assert layer.u_scale is not None and layer.v_scale is not None

    p = tmp_path / f"v2_{uv_dtype}.elut"
    layer.save(p)
    loaded = EntroLUTLayer.load(p)
    assert loaded.format_version == ELUT_V2_FORMAT_VERSION
    assert loaded.uv_dtype == uv_dtype
    assert loaded.rle_mode == "ctz"
    assert torch.equal(loaded.bitstream_data, layer.bitstream_data)
    assert torch.equal(loaded.u_scale, layer.u_scale)
    assert torch.equal(loaded.v_scale, layer.v_scale)

    # Verify matvec oracle matches dense dequantized weight for both ActLUT81 and PairLUT
    x = torch.randn((4, K), dtype=torch.float32)
    W_hat = dequantize_elut_weight(loaded, unrotate=True)
    y_dense = x @ W_hat.t()
    y_81 = entrolut_matvec_ref(loaded, x, use_pair_lut=False)
    y_pair = entrolut_matvec_ref(loaded, x, use_pair_lut=True)
    assert (y_81 - y_dense).abs().max().item() < 1e-4
    assert (y_pair - y_dense).abs().max().item() < 1e-4

    # Verify effective BPW includes u_scale & v_scale
    manual_bytes = (
        loaded.bitstream_data.numel() * loaded.bitstream_data.element_size()
        + loaded.slab_offsets.numel() * loaded.slab_offsets.element_size()
        + loaded.thread_byte_offsets.numel() * loaded.thread_byte_offsets.element_size()
        + loaded.dec_lut.numel() * loaded.dec_lut.element_size()
        + loaded.scales.numel() * loaded.scales.element_size()
        + loaded.U.numel() * loaded.U.element_size()
        + loaded.V.numel() * loaded.V.element_size()
        + loaded.u_scale.numel() * loaded.u_scale.element_size()
        + loaded.v_scale.numel() * loaded.v_scale.element_size()
    )
    bpw = loaded.audit_bpw()
    assert bpw.total_bytes == manual_bytes
    assert bpw.uv_scale_bytes == (M + R) * 2

    # 3. Verify In-format distillation save-back (+0.000 BPW, identical bitstream)
    U_master, V_master = loaded.export_uv_fp(dtype=torch.float32)
    U_new = U_master + 0.01 * torch.randn_like(U_master)
    V_new = V_master + 0.01 * torch.randn_like(V_master)
    distilled = loaded.with_updated_uv_scales(U_new, V_new, loaded.scales.float() * 1.05)
    assert torch.equal(distilled.bitstream_data, loaded.bitstream_data)
    assert distilled.audit_bpw().total_bytes == loaded.audit_bpw().total_bytes
    assert not torch.allclose(entrolut_matvec_ref(distilled, x), y_pair)


def test_v2_64layer_schedule_hits_sub_085_bpw():
    """Verify sensitivity-aware 64-layer schedule stays <= 0.85 effective BPW."""
    import math

    roles_lin = [
        ("mlp.gate_proj", 17408, 5120),
        ("mlp.up_proj", 17408, 5120),
        ("mlp.down_proj", 5120, 17408),
        ("linear_attn.in_proj_qkv", 10240, 5120),
        ("linear_attn.in_proj_z", 6144, 5120),
        ("linear_attn.out_proj", 5120, 6144),
    ]
    roles_full = [
        ("mlp.gate_proj", 17408, 5120),
        ("mlp.up_proj", 17408, 5120),
        ("mlp.down_proj", 5120, 17408),
        ("self_attn.q_proj", 12288, 5120),
        ("self_attn.k_proj", 1024, 5120),
        ("self_attn.v_proj", 1024, 5120),
        ("self_attn.o_proj", 5120, 6144),
    ]
    for profile in ("balanced_084", "high_rank_084", "ultra_080"):
        tot_w = 0
        tot_bits = 0.0
        for l_idx in range(64):
            role_list = roles_full if (l_idx % 4 == 3) else roles_lin
            for role, M, K in role_list:
                cfg = get_v2_role_layer_schedule(l_idx, role, profile=profile)
                # Include conservative -0.004 GPTQ sparsity drift in estimate
                p0_eff = float(cfg["target_p0"]) - 0.004
                R = int(cfg["rank"])
                sk = int(cfg["slab_k"])
                gk = int(cfg["group_k"])
                nw = M * K
                tot_w += nw
                h1 = -p0_eff * math.log2(p0_eff) - (1.0 - p0_eff) * math.log2((1.0 - p0_eff) / 2.0)
                stream_bpw = h1 + 0.032
                meta_bits = (
                    M * (K // gk) * 16
                    + (M // 32) * (K // sk) * 32 * 16
                    + (M // 32) * (K // sk + 1) * 32
                    + 1024 * 16
                    + (M * R + R * K) * 8
                    + (M + R) * 16
                )
                tot_bits += nw * stream_bpw + meta_bits
        eff_bpw = tot_bits / tot_w
        print(f"\n[v2 64L schedule {profile}] conservative post-GPTQ projected BPW = {eff_bpw:.4f} ({tot_bits/8/(1024**3):.3f} GiB)")
        assert eff_bpw <= 0.85, f"Profile {profile} exceeded 0.85 BPW: {eff_bpw:.4f}"


# 7. Unified `.elut` Bundle (`lm_head` W4A16/W8A16 + `mtp.layers.0` + Raw Norms)


def test_w4a16_w8a16_lm_head_and_runtime_canonical_interop():
    from entrolut.runtime.fast_lm_head import W4A16Linear

    torch.manual_seed(2027)
    M, K = 1024, 512
    W = 0.03 * torch.randn((M, K), dtype=torch.float32)
    x = torch.randn((8, K), dtype=torch.float32)
    y_ref = x @ W.t()

    # 1. Canonical row-major W4A16 (uint8[M, K//2] + fp16[M, K//128])
    w4 = compress_lm_head(W, mode="w4a16", group_size=128, clip_search=True)
    assert isinstance(w4, W4A16PackedLayer)
    assert w4.qweight_u8.dtype == torch.uint8 and tuple(w4.qweight_u8.shape) == (M, K // 2)
    assert w4.scales.dtype == torch.float16 and tuple(w4.scales.shape) == (M, K // 128)
    assert abs(w4.effective_bpw() - 4.125) < 1e-6

    y_w4 = w4.matvec_ref(x)
    fid4 = evaluate_logit_fidelity(y_ref, y_w4)
    assert fid4["cosine_sim"] > 0.994

    # Exact bit-for-bit interop with W4A16Linear.from_canonical_int4
    rt_lin = W4A16Linear.from_canonical_int4(
        w4.qweight_u8, w4.scales, group_size=w4.group_size, zero_bias=w4.zero_bias
    )
    y_rt = rt_lin(x)
    assert (y_rt - y_w4).abs().max().item() < 1e-4
    # Verify zero-copy vocab_limit row slicing matches exactly
    assert (rt_lin(x, out_rows=256) - w4.matvec_ref(x, out_rows=256)).abs().max().item() < 1e-4

    # 2. Group-128 W8A16 (hardware-agnostic INT8 fallback)
    w8 = compress_lm_head(W, mode="w8a16", group_size=128)
    assert isinstance(w8, W8A16PackedLayer)
    assert abs(w8.effective_bpw() - 8.125) < 1e-6
    y_w8 = w8.matvec_ref(x)
    fid8 = evaluate_logit_fidelity(y_ref, y_w8)
    assert fid8["cosine_sim"] > 0.9999
    assert fid8["top1_match"] == 1.0


def test_unified_elut_v2_bundle_mtp_and_lm_head_roundtrip(tmp_path: Path):
    torch.manual_seed(909)
    # Build mock 15-tensor MTP dict + mock lm_head + mock text layer
    mtp_mock: dict[str, torch.Tensor] = {}
    for k in MTP_NORM_KEYS:
        mtp_mock[k] = torch.randn((1024,), dtype=torch.bfloat16)
    for k in MTP_LINEAR_KEYS:
        in_k = 2048 if k == "mtp.fc.weight" else 1024
        mtp_mock[k] = 0.02 * torch.randn((256, in_k), dtype=torch.bfloat16)

    mtp_elut, mtp_w4, mtp_raw, mtp_stats = compress_mtp_weights(
        mtp_mock, mode="elut_v2", target_p0=0.78, rank=16, uv_dtype="int8"
    )
    assert len(mtp_elut) == len(MTP_LINEAR_KEYS)
    assert len(mtp_w4) == 0
    assert set(mtp_raw.keys()) == set(MTP_NORM_KEYS)
    # Tiny mock 256x1024 has ~0.625 BPW rank-16 SVD overhead (vs ~0.07 on real 5120x17408)
    assert mtp_stats["effective_linear_bpw"] < 1.9

    W_lm = 0.02 * torch.randn((512, 1024), dtype=torch.bfloat16)
    lm_w4 = compress_lm_head(W_lm, mode="w4a16", group_size=128)
    lm_w8 = compress_lm_head(W_lm, mode="w8a16", group_size=128)
    text_l0, _ = quantize_weight_v2(0.02 * torch.randn((256, 1024)), target_p0=0.87, rank=16, n_iters=1)

    bundle = ElutBundle(
        elut_layers={"model.layers.0.mlp.gate_proj": text_l0, **mtp_elut},
        w4a16_layers={"lm_head": lm_w4},
        w8a16_layers={"lm_head_w8_check": lm_w8},
        raw_tensors={**mtp_raw},
        extra_metadata={"model_id": "Qwen/Qwen3.8-27B", "profile": "high_rank_084"},
    )
    audit_before = bundle.audit()
    bundle_path = tmp_path / "unified_v2.elut"
    save_elut_bundle(bundle, bundle_path)
    loaded = load_elut_bundle(bundle_path)
    audit_after = loaded.audit()

    assert audit_after == audit_before
    assert set(loaded.elut_layers.keys()) == set(bundle.elut_layers.keys())
    assert set(loaded.w4a16_layers.keys()) == {"lm_head"}
    assert set(loaded.w8a16_layers.keys()) == {"lm_head_w8_check"}
    assert set(loaded.raw_tensors.keys()) == set(MTP_NORM_KEYS)
    assert torch.equal(loaded.w4a16_layers["lm_head"].qweight_u8, lm_w4.qweight_u8)
    assert torch.equal(loaded.elut_layers["mtp.fc"].bitstream_data, mtp_elut["mtp.fc"].bitstream_data)
    assert loaded.extra_metadata["profile"] == "high_rank_084"


