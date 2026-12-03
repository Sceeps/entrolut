"""CPU and CUDA correctness tests for EntroLUT kernels, LUTs, and EntroLUTLinear."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from entrolut.kernels.linear import EntroLUTLinear
from entrolut.kernels.ops import (
    _FOLD_CANON_SYMS,
    VARIANT_MAP,
    build_direct_hfma2_dec_lut,
    build_dp4a_dec_lut,
    build_fold_dec_lut,
    build_pair_dec_lut,
    build_v2_dp4a_dec_lut,
    compute_max_slab_bytes,
    entrolut_decompress,
    entrolut_gemv,
    fwht_256,
)
from entrolut.quant import quantize_weight, quantize_weight_v2
from entrolut.quant.format import ELUT_V2_FORMAT_VERSION, EntroLUTLayer
from entrolut.quant.hadamard import block_hadamard_transform
from entrolut.quant.huffman import (
    SYM_TO_TRITS_NP,
    build_pair_dec_lut as quant_build_pair_dec_lut,
    build_v2_pair_dec_lut as quant_build_v2_pair_dec_lut,
    pack_slabs,
)
from entrolut.quant.reference import (
    decode_trits_from_elut,
    entrolut_matvec_ref,
)
from entrolut.quant.ternarize import quantize_uv


def make_synthetic_elut_layer(
    M: int,
    K: int,
    *,
    group_k: int = 512,
    rank: int = 16,
    p0: float = 0.76,
    with_bias: bool = False,
    seed: int = 42,
    fast_random_trits: bool = False,
) -> EntroLUTLayer:
    """Create a validated `.elut` layer (either via full quantizer or fast synthetic trits)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bias = (torch.randn((M,), generator=gen) * 0.05).to(torch.float16) if with_bias else None

    if not fast_random_trits:
        W = torch.randn((M, K), generator=gen, dtype=torch.float32) * (1.0 / (K**0.5))
        layer, _ = quantize_weight(
            W,
            target_p0=p0,
            group_k=group_k,
            rank=rank,
            bias=bias,
            n_iters=2,
            seed=seed,
        )
        return layer

    # Fast path for large shapes (e.g. 5120x6144): draw realistic sparse ternary + scales + SVD
    u = torch.rand((M, K), generator=gen)
    T = torch.zeros((M, K), dtype=torch.int8)
    p_nz = (1.0 - p0) * 0.5
    T[u < p_nz] = 1
    T[(u >= p_nz) & (u < 2.0 * p_nz)] = -1
    num_groups = K // group_k
    scales = (torch.rand((M, num_groups), generator=gen) * 0.04 + 0.01).to(torch.float16)
    if rank > 0:
        U = (torch.randn((M, rank), generator=gen) * 0.02).to(torch.float16)
        V = (torch.randn((rank, K), generator=gen) * 0.02).to(torch.float16)
    else:
        U = torch.empty((M, 0), dtype=torch.float16)
        V = torch.empty((0, K), dtype=torch.float16)

    packed = pack_slabs(T)
    layer = EntroLUTLayer(
        bitstream_data=packed.bitstream_data,
        slab_offsets=packed.slab_offsets,
        thread_byte_offsets=packed.thread_byte_offsets,
        dec_lut=packed.dec_lut,
        scales=scales,
        U=U,
        V=V,
        M=M,
        K=K,
        group_k=group_k,
        rank=rank,
        max_slab_bytes=packed.max_slab_bytes,
        bias=bias,
    )
    layer.validate()
    return layer


# CPU Tests (Always Run)


def test_lut_transforms_cpu() -> None:
    """Verify runtime `build_pair_dec_lut` and `build_fold_dec_lut` match `.elut` math bit-for-bit."""
    layer = make_synthetic_elut_layer(256, 512, group_k=512, rank=16, seed=101)

    # 1. Pair LUT must match build_pair_dec_lut bit-for-bit
    pair_a = build_pair_dec_lut(layer.dec_lut)
    pair_b = quant_build_pair_dec_lut(layer.dec_lut)
    assert pair_a.dtype == torch.uint16
    assert torch.equal(pair_a, pair_b)

    # 2. Sign-folded 41-entry LUT must yield exact same code_len & dot product for all 1024 entries
    fold_lut = build_fold_dec_lut(layer.dec_lut)
    assert fold_lut.dtype == torch.uint16
    raw_np = layer.dec_lut.numpy().astype(np.int32)
    fold_np = fold_lut.numpy().astype(np.int32)

    raw_len = raw_np >> 7
    raw_sym = raw_np & 0x7F
    fold_len = fold_np >> 7
    fold_sign = np.where((fold_np & 0x40) != 0, -1.0, 1.0)
    fold_id = fold_np & 0x3F

    assert np.array_equal(raw_len, fold_len)
    assert np.all(fold_id < 41)

    rng = np.random.default_rng(7)
    x4 = rng.standard_normal(4).astype(np.float32)
    act81 = (SYM_TO_TRITS_NP.astype(np.float32) @ x4)
    canon_act41 = act81[np.array(_FOLD_CANON_SYMS, dtype=np.int32)]

    dot_raw = act81[raw_sym]
    dot_fold = fold_sign * canon_act41[fold_id]
    assert np.allclose(dot_raw, dot_fold, atol=1e-6, rtol=0.0)

    # 3. Direct PRMT+HFMA2 uint32 LUT
    direct_lut = build_direct_hfma2_dec_lut(layer.dec_lut)
    assert direct_lut.dtype == torch.uint32
    d_np = direct_lut.numpy().view(np.uint32)
    d_len = (d_np & 3) | ((d_np >> 6) & 0xC)
    assert np.array_equal(raw_len, d_len.astype(np.int32))
    clean = d_np & np.uint32(0xFFFFFCFC)
    for k in range(4):
        hi_byte = ((clean >> (8 * k)) & 0xFF).astype(np.uint16)
        fp16_u16 = (hi_byte << 8).astype(np.uint16)
        trits_f16 = fp16_u16.view(np.float16).astype(np.float32)
        expected_trits = SYM_TO_TRITS_NP[raw_sym, k].astype(np.float32)
        assert np.array_equal(trits_f16, expected_trits)

    # 4. Shifted-Ternary DP4A uint32 LUT: bits 28..31 = code_len, bytes 0..3 = u_i = trit_i + 1 in {0,1,2}
    dp4a_lut = build_dp4a_dec_lut(layer.dec_lut)
    assert dp4a_lut.dtype == torch.uint32
    assert dp4a_lut.numel() == 1024
    p_np = dp4a_lut.numpy().view(np.uint32)
    p_len = (p_np >> np.uint32(28)).astype(np.int32)
    assert np.array_equal(raw_len, p_len)
    u_word = p_np & np.uint32(0x0FFFFFFF)
    for k in range(4):
        u_k = ((u_word >> (8 * k)) & 0xFF).astype(np.int32)
        assert np.all((u_k >= 0) & (u_k <= 2))
        expected_trits = SYM_TO_TRITS_NP[raw_sym, k].astype(np.int32)
        assert np.array_equal(u_k - 1, expected_trits)


def test_fwht_256_cpu_matches_quant() -> None:
    """Verify CPU fallback of `fwht_256` matches `entrolut.quant.hadamard.block_hadamard_transform`."""
    gen = torch.Generator().manual_seed(123)
    x = torch.randn((4, 1024), generator=gen, dtype=torch.float32)
    y_k = fwht_256(x)
    y_q = block_hadamard_transform(x, block_size=256)
    assert (y_k - y_q).abs().max().item() < 1e-5
    # Orthogonality: H @ H == I
    x_rec = fwht_256(y_k)
    assert (x_rec - x).abs().max().item() < 1e-5


def test_entrolut_linear_cpu_roundtrip() -> None:
    """Verify `EntroLUTLinear` CPU fallback and strict Effective BPW parity."""
    layer = make_synthetic_elut_layer(256, 512, group_k=512, rank=16, with_bias=True, seed=55)
    mod = EntroLUTLinear.from_elut_layer(layer)

    # Strict BPW parity with auditor
    audit = layer.audit_bpw()
    assert mod.memory_bytes() == audit.total_bytes
    assert abs(mod.effective_bpw() - audit.effective_bpw) < 1e-9
    assert compute_max_slab_bytes(layer.slab_offsets) == layer.max_slab_bytes

    gen = torch.Generator().manual_seed(99)
    x = torch.randn((2, 3, 512), generator=gen, dtype=torch.float16)
    y_mod = mod(x)
    y_ref = entrolut_matvec_ref(layer, x)
    assert y_mod.shape == (2, 3, 256)
    assert y_mod.dtype == x.dtype
    assert (y_mod.float() - y_ref.float()).abs().max().item() < 1e-4


# CUDA Tests (Run on GPU)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 512), (4, 5120), (3, 17408), (16, 1024)])
def test_fwht_256_cuda(dtype: torch.dtype, shape: tuple[int, int]) -> None:
    """Verify fused warp-shuffle CUDA FWHT_256 accuracy & orthogonality in FP16 and BF16."""
    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    y_cuda = fwht_256(x)
    y_ref = block_hadamard_transform(x.float(), block_size=256).to(dtype)

    tol = 5e-3 if dtype == torch.float16 else 2e-2
    max_err = (y_cuda.float() - y_ref.float()).abs().max().item()
    assert max_err < tol, f"FWHT CUDA max_err={max_err} >= {tol} for {dtype} {shape}"

    # Involution check: FWHT(FWHT(x)) ~= x
    x_rec = fwht_256(y_cuda)
    inv_err = (x_rec.float() - x.float()).abs().max().item()
    assert inv_err < tol * 2.0, f"FWHT involution max_err={inv_err}"


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decompress_cuda_bit_exact(dtype: torch.dtype) -> None:
    """Verify GPU `.elut` bitstream decompression is 0-bit-error vs Python oracle."""
    layer_cpu = make_synthetic_elut_layer(256, 1024, group_k=512, rank=16, seed=7)
    T_ref = decode_trits_from_elut(layer_cpu).to(device="cuda", dtype=torch.float32)

    layer = layer_cpu.to("cuda")
    T_gpu = entrolut_decompress(
        layer.bitstream_data,
        layer.slab_offsets,
        layer.thread_byte_offsets,
        layer.dec_lut,
        layer.scales,
        M=layer.M,
        K=layer.K,
        group_k=layer.group_k,
        max_slab_bytes=layer.max_slab_bytes,
        scales_transposed=False,
        apply_scales=False,
        dtype=dtype,
    )
    # Unscaled ternary weights are exact integers in {-1, 0, +1} -> must be 0.0 error
    assert (T_gpu.float() - T_ref).abs().max().item() == 0.0

    # Scaled decompression (transposed scales)
    scales_t = layer.scales.t().contiguous()
    W_gpu = entrolut_decompress(
        layer.bitstream_data,
        layer.slab_offsets,
        layer.thread_byte_offsets,
        layer.dec_lut,
        scales_t,
        M=layer.M,
        K=layer.K,
        group_k=layer.group_k,
        max_slab_bytes=layer.max_slab_bytes,
        scales_transposed=True,
        apply_scales=True,
        dtype=dtype,
    )
    W_ref = T_ref * layer.scales.float().repeat_interleave(layer.group_k, dim=1)
    max_err = (W_gpu.float() - W_ref).abs().max().item()
    assert max_err < 1e-3, f"Scaled decompress max_err={max_err}"


@pytest.fixture(scope="module")
def cuda_gemv_fixture():
    """Cached `[160, 1024]` `.elut` layer + golden `entrolut_matvec_ref` outputs for fast exhaustive CUDA tests."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    M, K = 160, 1024
    layer_cpu = make_synthetic_elut_layer(M, K, group_k=512, rank=16, with_bias=True, seed=2025)
    layer_gpu = layer_cpu.to("cuda")
    scales_t = layer_gpu.scales.t().contiguous()
    refs: dict[tuple[int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
    for dtype in (torch.float16, torch.bfloat16):
        for B in (1, 2, 3, 4):
            torch.manual_seed(17 + B)
            x = torch.randn((B, K), device="cuda", dtype=dtype) * 0.5
            y_ref = entrolut_matvec_ref(layer_cpu, x.cpu()).to("cuda")
            refs[(B, dtype)] = (x, y_ref)
    return M, K, layer_gpu, scales_t, refs


@requires_cuda
@pytest.mark.parametrize(
    "variant",
    ["actlut_81", "actlut_9x9_shfl", "actlut_41_fold", "actlut_9x9_smem", "direct_lean", "direct_ilp2", "dp4a_i15"],
)
@pytest.mark.parametrize(
    "mode,split_k",
    [("wm4", 1), ("wm4", 2), ("wk", 1), ("wk", 2), ("wk", 5), ("wk2_sk", 2)],
)
@pytest.mark.parametrize("B", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gemv_all_variants_modes_batches_cuda(
    cuda_gemv_fixture,
    variant: str,
    mode: str,
    split_k: int,
    B: int,
    dtype: torch.dtype,
) -> None:
    """Exhaustive numerical correctness across all exact ActLUT/Direct/DP4A-i15 variants (< 1e-2 max abs err)."""
    M, K, layer, scales_t, refs = cuda_gemv_fixture
    x, y_ref = refs[(B, dtype)]
    bias_d = layer.bias.to(dtype).contiguous()

    y_cuda = entrolut_gemv(
        x,
        layer.bitstream_data,
        layer.slab_offsets,
        layer.thread_byte_offsets,
        layer.dec_lut,
        scales_t,
        layer.U,
        layer.V,
        bias_d,
        M=M,
        K=K,
        group_k=layer.group_k,
        max_slab_bytes=layer.max_slab_bytes,
        scales_transposed=True,
        variant=variant,
        mode=mode,
        split_k=split_k,
    )

    assert y_cuda.shape == (B, M)
    assert y_cuda.dtype == dtype
    max_err = (y_cuda.float() - y_ref.float()).abs().max().item()
    assert max_err < 1e-2, (
        f"FAILED variant={variant} mode={mode} sk={split_k} B={B} dtype={dtype}: max_abs_err={max_err:.6f}"
    )


@requires_cuda
@pytest.mark.parametrize("mode,split_k", [("wm4", 1), ("wm4", 2), ("wk", 2), ("wk", 5), ("wk2_sk", 2)])
@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gemv_dp4a_i8_cuda(
    cuda_gemv_fixture,
    mode: str,
    split_k: int,
    B: int,
    dtype: torch.dtype,
) -> None:
    """Verify fast symmetric INT8 DP4A variant (`dp4a_i8`) stays tightly bounded vs exact reference."""
    M, K, layer, scales_t, refs = cuda_gemv_fixture
    x, y_ref = refs[(B, dtype)]
    bias_d = layer.bias.to(dtype).contiguous()

    y_cuda = entrolut_gemv(
        x,
        layer.bitstream_data,
        layer.slab_offsets,
        layer.thread_byte_offsets,
        layer.dec_lut,
        scales_t,
        layer.U,
        layer.V,
        bias_d,
        M=M,
        K=K,
        group_k=layer.group_k,
        max_slab_bytes=layer.max_slab_bytes,
        scales_transposed=True,
        variant="dp4a_i8",
        mode=mode,
        split_k=split_k,
    )
    assert y_cuda.shape == (B, M)
    assert y_cuda.dtype == dtype
    max_err = (y_cuda.float() - y_ref.float()).abs().max().item()
    # Symmetric per-slab INT8 activation quantization (post-FWHT Gaussian -> ~0.3% rel error)
    assert max_err < 2e-2, f"FAILED dp4a_i8 mode={mode} sk={split_k} B={B} dtype={dtype}: max_abs_err={max_err:.6f}"


@requires_cuda
@pytest.mark.parametrize("rank", [0, 16, 32, 48])
@pytest.mark.parametrize("group_k", [512, 1024])
def test_gemv_ranks_and_group_k_cuda(rank: int, group_k: int) -> None:
    """Test rank=0, 16, 32, 48 (>R_CHUNK=32 chunked path) and group_k=512 vs group_k=K."""
    M, K = 256, 1024
    layer_cpu = make_synthetic_elut_layer(M, K, group_k=group_k, rank=rank, with_bias=False, seed=303)
    layer = layer_cpu.to("cuda")

    torch.manual_seed(303)
    x = torch.randn((2, K), device="cuda", dtype=torch.float16) * 0.5
    y_ref = entrolut_matvec_ref(layer_cpu, x.cpu()).to("cuda")

    for variant in ("actlut_41_fold", "dp4a_i15"):
        for mode, sk in [("wm4", 1), ("wm4", 2), ("wk", 2)]:
            y_cuda = entrolut_gemv(
                x,
                layer.bitstream_data,
                layer.slab_offsets,
                layer.thread_byte_offsets,
                layer.dec_lut,
                layer.scales,
                layer.U if rank > 0 else None,
                layer.V if rank > 0 else None,
                None,
                M=M,
                K=K,
                group_k=group_k,
                max_slab_bytes=layer.max_slab_bytes,
                scales_transposed=False,
                variant=variant,
                mode=mode,
                split_k=sk,
            )
            max_err = (y_cuda.float() - y_ref.float()).abs().max().item()
            assert max_err < 1e-2, f"variant={variant} rank={rank} group_k={group_k} mode={mode} sk={sk}: max_err={max_err}"


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("in_shape", [(1, 1, 1024), (4, 1, 1024), (6, 1024), (2, 16, 1024)])
def test_entrolut_linear_cuda_decode_and_prefill(dtype: torch.dtype, in_shape: tuple[int, ...]) -> None:
    """Verify `EntroLUTLinear` on CUDA for B=1,4,6 (fused GEMV) and B=32 (decompress+cuBLAS prefill)."""
    M, K = 256, 1024
    layer_cpu = make_synthetic_elut_layer(M, K, group_k=512, rank=16, with_bias=True, seed=88)
    mod = EntroLUTLinear.from_elut_layer(layer_cpu.to("cuda"))

    torch.manual_seed(88)
    x = torch.randn(in_shape, device="cuda", dtype=dtype) * 0.5
    y_ref = entrolut_matvec_ref(layer_cpu, x.cpu()).to("cuda")
    y_cuda = mod(x)

    assert y_cuda.shape == (*in_shape[:-1], M)
    assert y_cuda.dtype == dtype
    max_err = (y_cuda.float() - y_ref.float()).abs().max().item()
    # BF16 has 7 mantissa bits (1 ULP = 0.015625 for |y| >= 2.0 in B=32 cuBLAS prefill)
    tol = 2e-2 if (dtype == torch.bfloat16 and int(np.prod(in_shape[:-1])) > 8) else 1e-2
    assert max_err < tol, f"EntroLUTLinear shape={in_shape} dtype={dtype}: max_err={max_err:.6f}"


@requires_cuda
@pytest.mark.parametrize("p0", [0.55, 0.77, 0.83])
def test_dp4a_all_compact_lut_modes_cuda(p0: float) -> None:
    """Verify DP4A GPU correctness across all 3 LUT compaction modes (0=full1024, 1=compact288, 2=compact516)."""
    M, K = 256, 1024
    layer_cpu = make_synthetic_elut_layer(M, K, group_k=512, rank=32, p0=p0, with_bias=True, seed=404, fast_random_trits=True)
    layer = layer_cpu.to("cuda")
    torch.manual_seed(404)
    x = torch.randn((2, K), device="cuda", dtype=torch.bfloat16) * 0.4
    y_ref = entrolut_matvec_ref(layer_cpu, x.cpu()).to("cuda")
    for variant, tol in [("dp4a_i15", 1e-2), ("dp4a_i8", 2e-2)]:
        for mode, sk in [("wm4", 2), ("wk2_sk", 2)]:
            y_cuda = entrolut_gemv(
                x, layer.bitstream_data, layer.slab_offsets, layer.thread_byte_offsets,
                layer.dec_lut, layer.scales.t().contiguous(), layer.U, layer.V, layer.bias.to(torch.bfloat16),
                M=M, K=K, group_k=512, max_slab_bytes=layer.max_slab_bytes,
                scales_transposed=True, variant=variant, mode=mode, split_k=sk,
            )
            max_err = (y_cuda.float() - y_ref.float()).abs().max().item()
            assert max_err < tol, f"p0={p0} {variant}/{mode}/sk={sk}: max_err={max_err:.6f}"


@requires_cuda
def test_qwen38_scale_shape_correctness_cuda() -> None:
    """Verify numerical accuracy at real Qwen/Qwen3.8-27B linear dimensions (5120x6144)."""
    M, K = 5120, 6144
    layer_cpu = make_synthetic_elut_layer(
        M, K, group_k=512, rank=16, p0=0.76, seed=777, fast_random_trits=True
    )
    layer = layer_cpu.to("cuda")
    torch.manual_seed(777)
    x = torch.randn((1, K), device="cuda", dtype=torch.float16) * 0.25
    y_ref = entrolut_matvec_ref(layer_cpu, x.cpu()).to("cuda")

    for variant in ["actlut_81", "actlut_9x9_shfl", "actlut_41_fold", "actlut_9x9_smem", "direct_lean", "direct_ilp2", "dp4a_i15", "dp4a_i8"]:
        mod = EntroLUTLinear.from_elut_layer(layer, variant=variant)
        y_cuda = mod(x)
        max_err = (y_cuda.float() - y_ref.float()).abs().max().item()
        tol = 1e-2 if variant != "dp4a_i8" else 2e-2
        assert max_err < tol, f"5120x6144 {variant}: max_err={max_err:.6f}"


# `.elut` Tests (SLAB_K=1024, ctz/rle85, INT8/FP16 U/V, B=1..5, CUDAGraph)


def make_synthetic_elut_v2_layer(
    M: int,
    K: int,
    *,
    group_k: int = 1024,
    rank: int = 24,
    p0: float = 0.87,
    uv_dtype: str = "int8",
    rle_mode: str = "ctz",
    with_bias: bool = False,
    seed: int = 42,
    fast_random_trits: bool = False,
) -> EntroLUTLayer:
    """Create a validated `.elut` layer (`SLAB_K=1024`, `ctz`/`rle85`, `int8`/`fp16` U/V)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bias = (torch.randn((M,), generator=gen) * 0.05).to(torch.float16) if with_bias else None

    if not fast_random_trits:
        W = torch.randn((M, K), generator=gen, dtype=torch.float32) * (1.0 / (K**0.5))
        layer, _ = quantize_weight_v2(
            W,
            target_p0=p0,
            group_k=group_k,
            slab_k=1024,
            rank=rank,
            uv_dtype=uv_dtype,
            rle_mode=rle_mode,
            use_gptq=False,
            bias=bias,
            n_iters=1,
            seed=seed,
        )
        return layer

    u = torch.rand((M, K), generator=gen)
    T = torch.zeros((M, K), dtype=torch.int8)
    p_nz = (1.0 - p0) * 0.5
    T[u < p_nz] = 1
    T[(u >= p_nz) & (u < 2.0 * p_nz)] = -1
    num_groups = K // group_k
    scales = (torch.rand((M, num_groups), generator=gen) * 0.04 + 0.01).to(torch.float16)
    U_fp = torch.randn((M, rank), generator=gen) * 0.02
    V_fp = torch.randn((rank, K), generator=gen) * 0.02
    U_q, V_q, u_scale, v_scale = quantize_uv(U_fp, V_fp, uv_dtype=uv_dtype)

    packed = pack_slabs(T, slab_k=1024, rle_mode=rle_mode)
    layer = EntroLUTLayer(
        bitstream_data=packed.bitstream_data,
        slab_offsets=packed.slab_offsets,
        thread_byte_offsets=packed.thread_byte_offsets,
        dec_lut=packed.dec_lut,
        scales=scales,
        U=U_q,
        V=V_q,
        M=M,
        K=K,
        group_k=group_k,
        rank=rank,
        slab_k=1024,
        max_slab_bytes=packed.max_slab_bytes,
        slab_guard_bytes=packed.slab_guard_bytes,
        format_version=ELUT_V2_FORMAT_VERSION,
        bias=bias,
        u_scale=u_scale,
        v_scale=v_scale,
        uv_dtype=uv_dtype,
        rle_mode=rle_mode,
    )
    layer.validate()
    return layer


@pytest.mark.parametrize("rle_mode", ["ctz", "rle85"])
def test_v2_lut_and_linear_cpu_roundtrip(rle_mode: str) -> None:
    """Verify Compact 4 KB 32-bit Super-LUT encoding, CPU fallback, and exact BPW parity."""
    layer = make_synthetic_elut_v2_layer(
        128, 1024, group_k=1024, rank=24, p0=0.87, uv_dtype="int8", rle_mode=rle_mode, with_bias=True, seed=111
    )
    v2_lut = build_v2_dp4a_dec_lut(layer.dec_lut, rle_mode=rle_mode)
    assert v2_lut.dtype == torch.uint32 and tuple(v2_lut.shape) == (1024,)

    # Simulate Compact 4 KB Super-LUT decoding on every single stream and assert 0-bit-error vs oracle
    e_np = v2_lut.numpy().view(np.uint32)
    T_ref = decode_trits_from_elut(layer).numpy()
    bs = layer.bitstream_data.numpy()
    so = layer.slab_offsets.numpy()
    tbo = layer.thread_byte_offsets.numpy()
    for tile in range(layer.M // 32):
        s0, s1 = int(so[tile, 0]), int(so[tile, 1])
        slab = bs[s0:s1]
        for lane in range(32):
            off = int(tbo[tile, 0, lane])
            bits_int = int.from_bytes(slab[off:].tobytes(), "little")
            pos, q = 0, 0
            rec = np.zeros(1024, dtype=np.int8)
            while q < 256:
                pk = (bits_int >> pos) & 0x3FF
                e = int(e_np[pk])
                sym = e & 0xFF
                q_off = (e >> 8) & 0xFF
                q_step = (e >> 16) & 0xFF
                consume = e >> 24
                assert 1 <= consume <= 10
                assert q_step >= 1
                assert 0 <= sym <= 80
                if sym != 0 and (q + q_off) < 256:
                    base = (q + q_off) * 4
                    for k in range(4):
                        rec[base + k] = SYM_TO_TRITS_NP[sym, k]
                pos += consume
                q += q_step
            assert np.array_equal(rec, T_ref[tile * 32 + lane]), f"Super-LUT mismatch rle={rle_mode} tile={tile} lane={lane}"

    # EntroLUTLinear CPU fallback & exact BPW parity (including u_scale + v_scale)
    mod = EntroLUTLinear.from_elut_layer(layer)
    assert mod.is_v2
    audit = layer.audit_bpw()
    assert mod.memory_bytes() == audit.total_bytes
    assert abs(mod.effective_bpw() - audit.effective_bpw) < 1e-9

    gen = torch.Generator().manual_seed(222)
    x = torch.randn((2, 1024), generator=gen, dtype=torch.float16) * 0.5
    y_mod = mod(x)
    y_ref = entrolut_matvec_ref(layer, x)
    assert (y_mod.float() - y_ref.float()).abs().max().item() < 1e-4

    if rle_mode == "rle85":
        with pytest.raises(ValueError, match="rle85"):
            EntroLUTLinear.from_elut_layer(layer, variant="v2_lock_i8")


def test_load_entrolut_cuda_ext_direct_cache_cpu(tmp_path, monkeypatch) -> None:
    """Verify `load_entrolut_cuda_ext` loads a hash-matched cached binary directly, bypassing ninja."""
    import hashlib
    import importlib.machinery
    import importlib.util
    import os
    import sys
    from pathlib import Path

    from entrolut.kernels import ops as ops_mod

    csrc_dir = Path(ops_mod.__file__).resolve().parent / "csrc"
    h = hashlib.sha256()
    for fname in ("bindings.cpp", "entrolut_gemv.cu", "entrolut_gemv_fused.cu"):
        h.update((csrc_dir / fname).read_bytes())
    src_hash = h.hexdigest()[:12]
    ext_suffix = ".pyd" if os.name == "nt" else ".so"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    monkeypatch.delenv("ENTROLUT_FORCE_REBUILD", raising=False)
    monkeypatch.delenv("ENTROLUT_PTXAS_V", raising=False)

    # Intercept spec_from_file_location to execute our tiny stub.py body stored at the exact.so/.pyd path
    loaded_paths: list[str] = []

    def _fake_spec_from_file_location(name: str, location: str):
        loaded_paths.append(location)
        loader = importlib.machinery.SourceFileLoader(name, location)
        return importlib.util.spec_from_loader(name, loader, origin=location)

    monkeypatch.setattr(importlib.util, "spec_from_file_location", _fake_spec_from_file_location)

    jit_calls: list[dict] = []

    def _fail_if_jit_called(**kwargs):
        jit_calls.append(kwargs)
        raise AssertionError("torch.utils.cpp_extension.load should NOT be called on direct cache hit!")

    import torch.utils.cpp_extension as cpp_ext

    monkeypatch.setattr(cpp_ext, "load", _fail_if_jit_called)

    stub_code = "def entrolut_gemv(*a, **k): pass\ndef entrolut_gemv_v2(*a, **k): pass\nTAG = 'cached_hit'\n"
    prev_sys_mod = sys.modules.get("entrolut_cuda_ext")
    try:
        # Case 1: Standard layout `<ENTROLUT_BUILD_DIR>/sm89_<hash>/entrolut_cuda_ext.<ext>`
        cache1 = tmp_path / "cache1"
        so1 = cache1 / f"sm89_{src_hash}" / f"entrolut_cuda_ext{ext_suffix}"
        so1.parent.mkdir(parents=True)
        so1.write_text(stub_code, encoding="utf-8")
        monkeypatch.setenv("ENTROLUT_BUILD_DIR", str(cache1))
        ops_mod.load_entrolut_cuda_ext.cache_clear()
        mod1 = ops_mod.load_entrolut_cuda_ext()
        assert mod1.TAG == "cached_hit"
        assert sys.modules["entrolut_cuda_ext"] is mod1
        assert Path(loaded_paths[-1]) == so1
        assert len(jit_calls) == 0

        # Case 2: Sibling arch layout `<base>/sm89/sm89_<hash>/entrolut_cuda_ext.<ext>` when env=`<base>`
        cache2 = tmp_path / "cache2"
        so2 = cache2 / "sm89" / f"sm89_{src_hash}" / f"entrolut_cuda_ext{ext_suffix}"
        so2.parent.mkdir(parents=True)
        so2.write_text(stub_code, encoding="utf-8")
        monkeypatch.setenv("ENTROLUT_BUILD_DIR", str(cache2))
        ops_mod.load_entrolut_cuda_ext.cache_clear()
        mod2 = ops_mod.load_entrolut_cuda_ext()
        assert mod2.TAG == "cached_hit"
        assert Path(loaded_paths[-1]) == so2
        assert len(jit_calls) == 0

        # Case 3: Flat hashed layout `<base>/sm89/entrolut_cuda_ext_<hash>.<ext>`
        cache3 = tmp_path / "cache3"
        so3 = cache3 / "sm89" / f"entrolut_cuda_ext_{src_hash}{ext_suffix}"
        so3.parent.mkdir(parents=True)
        so3.write_text(stub_code, encoding="utf-8")
        monkeypatch.setenv("ENTROLUT_BUILD_DIR", str(cache3))
        ops_mod.load_entrolut_cuda_ext.cache_clear()
        mod3 = ops_mod.load_entrolut_cuda_ext()
        assert mod3.TAG == "cached_hit"
        assert Path(loaded_paths[-1]) == so3
        assert len(jit_calls) == 0

        # Case 4: Corrupt cached file safely falls back to torch.utils.cpp_extension.load
        cache4 = tmp_path / "cache4"
        so4 = cache4 / f"sm89_{src_hash}" / f"entrolut_cuda_ext{ext_suffix}"
        so4.parent.mkdir(parents=True)
        so4.write_text("raise OSError('corrupt binary')\n", encoding="utf-8")
        monkeypatch.setenv("ENTROLUT_BUILD_DIR", str(cache4))
        monkeypatch.setattr(cpp_ext, "load", lambda **kw: ("jit_fallback", kw["build_directory"]))
        ops_mod.load_entrolut_cuda_ext.cache_clear()
        res4 = ops_mod.load_entrolut_cuda_ext()
        assert res4[0] == "jit_fallback"
        assert Path(res4[1]) == cache4 / f"sm89_{src_hash}"

        # Case 5: ENTROLUT_FORCE_REBUILD=1 bypasses direct cache load
        monkeypatch.setenv("ENTROLUT_BUILD_DIR", str(cache1))
        monkeypatch.setenv("ENTROLUT_FORCE_REBUILD", "1")
        ops_mod.load_entrolut_cuda_ext.cache_clear()
        res5 = ops_mod.load_entrolut_cuda_ext()
        assert res5[0] == "jit_fallback"
    finally:
        ops_mod.load_entrolut_cuda_ext.cache_clear()
        if prev_sys_mod is None:
            sys.modules.pop("entrolut_cuda_ext", None)
        else:
            sys.modules["entrolut_cuda_ext"] = prev_sys_mod


@requires_cuda
@pytest.mark.parametrize("rle_mode", ["ctz", "rle85"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decompress_v2_cuda_bit_exact(rle_mode: str, dtype: torch.dtype) -> None:
    """Verify GPU `.elut` decompression (`SLAB_K=1024`, `ctz` & `rle85`) is 0-bit-error vs oracle."""
    layer_cpu = make_synthetic_elut_v2_layer(
        256, 2048, group_k=1024, rank=24, p0=0.87, uv_dtype="int8", rle_mode=rle_mode, seed=71
    )
    T_ref = decode_trits_from_elut(layer_cpu).to(device="cuda", dtype=torch.float32)

    layer = layer_cpu.to("cuda")
    T_gpu = entrolut_decompress(
        layer.bitstream_data,
        layer.slab_offsets,
        layer.thread_byte_offsets,
        layer.dec_lut,
        layer.scales,
        M=layer.M,
        K=layer.K,
        group_k=layer.group_k,
        max_slab_bytes=layer.max_slab_bytes,
        scales_transposed=False,
        apply_scales=False,
        dtype=dtype,
        slab_k=1024,
        rle_mode=rle_mode,
    )
    assert (T_gpu.float() - T_ref).abs().max().item() == 0.0

    scales_t = layer.scales.t().contiguous()
    W_gpu = entrolut_decompress(
        layer.bitstream_data,
        layer.slab_offsets,
        layer.thread_byte_offsets,
        layer.dec_lut,
        scales_t,
        M=layer.M,
        K=layer.K,
        group_k=layer.group_k,
        max_slab_bytes=layer.max_slab_bytes,
        scales_transposed=True,
        apply_scales=True,
        dtype=dtype,
        slab_k=1024,
        rle_mode=rle_mode,
    )
    W_ref = T_ref * layer.scales.float().repeat_interleave(layer.group_k, dim=1)
    assert (W_gpu.float() - W_ref).abs().max().item() < 1e-3


@pytest.fixture(scope="module")
def cuda_gemv_v2_fixture():
    """Cached `[160, 2048]` `.elut` (`ctz`, `int8` R=24) layer + golden refs for B=1..5."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    M, K = 160, 2048
    layer_cpu = make_synthetic_elut_v2_layer(
        M, K, group_k=1024, rank=24, p0=0.87, uv_dtype="int8", rle_mode="ctz", with_bias=True, seed=2026
    )
    layer_gpu = layer_cpu.to("cuda")
    scales_t = layer_gpu.scales.t().contiguous()
    refs: dict[tuple[int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
    for dtype in (torch.float16, torch.bfloat16):
        for B in (1, 2, 3, 4, 5):
            torch.manual_seed(31 + B)
            x = torch.randn((B, K), device="cuda", dtype=dtype) * 0.5
            y_ref = entrolut_matvec_ref(layer_cpu, x.cpu()).to("cuda")
            refs[(B, dtype)] = (x, y_ref)
    return M, K, layer_gpu, scales_t, refs


@requires_cuda
@pytest.mark.parametrize("variant", ["v2_ctz_i15", "v2_ctz_i8", "v2_lock_i15", "v2_lock_i8"])
@pytest.mark.parametrize("mode,split_k", [("fused", 1), ("fused", 2), ("wm4", 2), ("wk", 2), ("wk2_sk", 2)])
@pytest.mark.parametrize("B", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gemv_v2_all_variants_modes_batches_cuda(
    cuda_gemv_v2_fixture,
    variant: str,
    mode: str,
    split_k: int,
    B: int,
    dtype: torch.dtype,
) -> None:
    """Exhaustive `.elut` correctness across ctz/lockstep x i15/i8 x modes x B=1..5 x FP16/BF16."""
    M, K, layer, scales_t, refs = cuda_gemv_v2_fixture
    x, y_ref = refs[(B, dtype)]
    bias_d = layer.bias.to(dtype).contiguous()

    y_cuda = entrolut_gemv(
        x,
        layer.bitstream_data,
        layer.slab_offsets,
        layer.thread_byte_offsets,
        layer.dec_lut,
        scales_t,
        layer.U,
        layer.V,
        bias_d,
        M=M,
        K=K,
        group_k=layer.group_k,
        max_slab_bytes=layer.max_slab_bytes,
        scales_transposed=True,
        variant=variant,
        mode=mode,
        split_k=split_k,
        u_scale=layer.u_scale,
        v_scale=layer.v_scale,
        slab_k=1024,
        rle_mode="ctz",
    )
    assert y_cuda.shape == (B, M)
    assert y_cuda.dtype == dtype
    tol = 1e-2 if variant.endswith("i15") else 2e-2
    max_err = (y_cuda.float() - y_ref.float()).abs().max().item()
    assert max_err < tol, f"FAILED v2 {variant}/{mode}/sk={split_k} B={B} {dtype}: max_err={max_err:.6f}"


@requires_cuda
@pytest.mark.parametrize("rle_mode", ["ctz", "rle85"])
@pytest.mark.parametrize("uv_dtype", ["int8", "fp16"])
@pytest.mark.parametrize("rank", [0, 24, 32, 48])
def test_gemv_v2_rle85_uv_dtypes_and_ranks_cuda(rle_mode: str, uv_dtype: str, rank: int) -> None:
    """Verify slab_k=1024 across rle85 & ctz, INT8 & FP16 U/V, ranks 0/24/32/48, and B=1 & B=5."""
    M, K = 160, 2048
    layer_cpu = make_synthetic_elut_v2_layer(
        M, K, group_k=1024, rank=rank, p0=0.87, uv_dtype=uv_dtype, rle_mode=rle_mode, with_bias=True, seed=505 + rank
    )
    mod_i15 = EntroLUTLinear.from_elut_layer(layer_cpu.to("cuda"), variant="v2_ctz_i15")
    mod_i8 = EntroLUTLinear.from_elut_layer(layer_cpu.to("cuda"), variant="v2_ctz_i8")

    for B in (1, 5):
        torch.manual_seed(600 + B)
        x = torch.randn((B, K), device="cuda", dtype=torch.bfloat16) * 0.4
        y_ref = entrolut_matvec_ref(layer_cpu, x.cpu()).to("cuda")
        assert (mod_i15(x).float() - y_ref.float()).abs().max().item() < 1e-2
        assert (mod_i8(x).float() - y_ref.float()).abs().max().item() < 2e-2


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("variant", ["dp4a_i15", "dp4a_i8"])
def test_gemv_v1_batch5_single_read_cuda(dtype: torch.dtype, variant: str) -> None:
    """Verify `.elut` DP4A native single-read B=5 (zero 4+1 split for MTP k=4)."""
    M, K = 160, 1024
    layer_cpu = make_synthetic_elut_layer(M, K, group_k=512, rank=32, with_bias=True, seed=808)
    mod = EntroLUTLinear.from_elut_layer(layer_cpu.to("cuda"), variant=variant)
    torch.manual_seed(808)
    x = torch.randn((5, K), device="cuda", dtype=dtype) * 0.4
    y_ref = entrolut_matvec_ref(layer_cpu, x.cpu()).to("cuda")
    y_cuda = mod(x)
    tol = 1e-2 if variant == "dp4a_i15" else 2e-2
    assert (y_cuda.float() - y_ref.float()).abs().max().item() < tol


@requires_cuda
@pytest.mark.parametrize("B", [1, 4, 5])
@pytest.mark.parametrize("mode,sk", [("fused", 5), ("wk", 5), ("wk2_sk", 5), ("wm4", 5)])
def test_v2_cudagraph_replay_cuda(B: int, mode: str, sk: int) -> None:
    """Prove CUDAGraph safety across 10 replays with changing inputs (self-resetting counters + cg loads)."""
    M, K = 256, 5120
    layer_cpu = make_synthetic_elut_v2_layer(
        M, K, group_k=1024, rank=32, p0=0.87, uv_dtype="int8", rle_mode="ctz",
        with_bias=True, seed=909, fast_random_trits=True,
    )
    mod = EntroLUTLinear.from_elut_layer(layer_cpu.to("cuda"), variant="v2_ctz_i8", mode=mode, split_k=sk)

    static_x = torch.randn((B, K), device="cuda", dtype=torch.bfloat16) * 0.3
    # Capture directly with default `torch.cuda.graph(g)` (exercises uncached capture-stream path)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = mod(static_x)
    torch.cuda.synchronize()

    # Replay 10 times with different random inputs and verify bit-exact match vs eager
    for step in range(10):
        torch.manual_seed(1000 + step)
        x_new = torch.randn((B, K), device="cuda", dtype=torch.bfloat16) * 0.3
        static_x.copy_(x_new)
        g.replay()
        y_eager = mod(x_new)
        torch.cuda.synchronize()
        diff = (static_y.float() - y_eager.float()).abs().max().item()
        assert diff < 1e-4, f"CUDAGraph replay mismatch at step={step} B={B} {mode}/sk={sk}: diff={diff}"


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("in_shape", [(1, 1, 5120), (5, 5120), (2, 8, 5120)])
def test_v2_entrolut_linear_decode_prefill_qwen38_cuda(dtype: torch.dtype, in_shape: tuple[int, ...]) -> None:
    """Verify `EntroLUTLinear` (`INT8` R=32, `ctz`, `SLAB_K=1024`) on real Qwen3.8-27B k_proj shape (1024x5120)."""
    M, K = 1024, 5120
    layer_cpu = make_synthetic_elut_v2_layer(
        M, K, group_k=1024, rank=32, p0=0.87, uv_dtype="int8", rle_mode="ctz",
        with_bias=False, seed=707, fast_random_trits=True,
    )
    mod = EntroLUTLinear.from_elut_layer(layer_cpu.to("cuda"), variant="v2_ctz_i15")

    torch.manual_seed(707)
    x = torch.randn(in_shape, device="cuda", dtype=dtype) * 0.25
    y_ref = entrolut_matvec_ref(layer_cpu, x.cpu()).to("cuda")
    y_cuda = mod(x)
    assert y_cuda.shape == (*in_shape[:-1], M)
    assert y_cuda.dtype == dtype
    tol = 2e-2 if (dtype == torch.bfloat16 and int(np.prod(in_shape[:-1])) > 8) else 1e-2
    assert (y_cuda.float() - y_ref.float()).abs().max().item() < tol

