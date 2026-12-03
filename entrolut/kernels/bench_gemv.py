"""Cold-L2 CUDA GEMV microbenchmark against cuBLAS BF16 and W4A16 Triton."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root is importable (works both locally and when Modal mounts entrypoint at /root/bench_gemv.py)
_HERE = Path(__file__).resolve()
if (_HERE.parent / "tests" / "test_kernel.py").exists():
    _REPO_ROOT = str(_HERE.parent)
elif Path("/root/tests/test_kernel.py").exists():
    _REPO_ROOT = "/root"
else:
    _REPO_ROOT = str(_HERE.parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# All 6 main Qwen/Qwen3.8-27B linear layer shapes (M, K, human_name)
QWEN38_SHAPES: list[tuple[int, int, str]] = [
    (17408, 5120, "mlp.gate_up"),
    (5120, 17408, "mlp.down"),
    (10240, 5120, "deltanet.in_qkvz"),
    (12288, 5120, "attn.qkv_proj"),
    (6144, 5120, "attn.q_proj"),
    (5120, 6144, "attn.o_proj"),
]

# Complete 400-layer Qwen/Qwen3.8-27B linear shape inventory (M, K, name, count_across_64L)
# Sum = 128 + 64 + 48 + 48 + 64 + 16 + 32 = 400 layers = 24,326,963,200 params (24.33B)
QWEN38_400_SHAPES: list[tuple[int, int, str, int]] = [
    (17408, 5120, "mlp.gate_up", 128),
    (5120, 17408, "mlp.down", 64),
    (10240, 5120, "deltanet.in_qkv", 48),
    (6144, 5120, "deltanet.in_z", 48),
    (5120, 6144, "attn.o_out_proj", 64),
    (12288, 5120, "attn.q_proj", 16),
    (1024, 5120, "attn.kv_proj", 32),
]


# Clean Strong W4A16 INT4 GEMV Baseline (Triton Split-K, group_size=128, 4.125 BPW)

def _build_triton_w4a16_gemv():
    """Return a fast split-K W4A16 INT4 GEMV callable (4-bit packed int32 + group-128 FP16 scales)."""
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _w4a16_gemv_splitk_kernel(
        x_ptr,          # [B, K] fp16/bf16
        qw_ptr,         # [M, K // 8] int32 (8 x 4-bit unsigned ints packed per int32)
        scales_ptr,     # [M, K // 128] fp16
        out_ptr,        # [B, M] fp32 (atomic-accumulated across split-K)
        B,
        M,
        K,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,  # must be multiple of 128
    ):
        pid_m = tl.program_id(0)
        pid_sk = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M

        k_per_split = tl.cdiv(K // BLOCK_K, SPLIT_K) * BLOCK_K
        k_start = pid_sk * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K)

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        # Packed stride: K // 8 int32s per row; Scales stride: K // 128 fp16s per row
        stride_qw_m = K // 8
        stride_sc_m = K // 128
        offs_p = tl.arange(0, BLOCK_K // 8)  # packed int32 columns

        for k0 in range(k_start, k_end, BLOCK_K):
            # Load x [BLOCK_K] in 8 strided sub-lanes matching bit-shifts 0,4,8,...,28
            # Layout: pack 8 consecutive k values into 1 int32 -> k = k0 + p*8 + j
            qw = tl.load(
                qw_ptr + offs_m[:, None] * stride_qw_m + (k0 // 8 + offs_p[None, :]),
                mask=m_mask[:, None],
                other=0,
            )  # [BLOCK_M, BLOCK_K//8] int32

            # Scale for each 128-element group (BLOCK_K == 128 -> 1 scale per row)
            sc = tl.load(
                scales_ptr + offs_m * stride_sc_m + (k0 // 128),
                mask=m_mask,
                other=0.0,
            ).to(tl.float32)  # [BLOCK_M]

            # Unpack 8 nibbles per int32 and dot with x
            x_base = x_ptr + pid_b * K + k0
            dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for j in tl.static_range(8):
                xj = tl.load(x_base + offs_p * 8 + j).to(tl.float32)  # [BLOCK_K//8]
                wj = (((qw >> (j * 4)) & 0xF) - 8).to(tl.float32)    # [BLOCK_M, BLOCK_K//8]
                dot += tl.sum(wj * xj[None, :], axis=1)

            acc += dot * sc

        tl.atomic_add(out_ptr + pid_b * M + offs_m, acc, mask=m_mask)

    class TritonW4A16Linear:
        def __init__(self, M: int, K: int, device: str = "cuda", dtype: torch.dtype = torch.float16):
            self.M = M
            self.K = K
            self.dtype = dtype
            self.qw = torch.randint(-2**31, 2**31 - 1, (M, K // 8), dtype=torch.int32, device=device)
            self.scales = (torch.rand((M, K // 128), dtype=torch.float16, device=device) * 0.04 + 0.01)
            self.out_fp32 = torch.empty((8, M), dtype=torch.float32, device=device)
            # Tune split_k for best W4A16 performance on each shape
            self.block_m = 32
            self.split_k = 8 if (M <= 6144 and K >= 12288) else (4 if M <= 6144 else 2)

        def nbytes(self) -> int:
            return self.qw.numel() * 4 + self.scales.numel() * 2

        def bpw(self) -> float:
            return self.nbytes() * 8.0 / float(self.M * self.K)

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            B = x.shape[0]
            out_buf = self.out_fp32[:B]
            out_buf.zero_()
            grid = (triton.cdiv(self.M, self.block_m), self.split_k, B)
            _w4a16_gemv_splitk_kernel[grid](
                x,
                self.qw,
                self.scales,
                out_buf,
                B,
                self.M,
                self.K,
                SPLIT_K=self.split_k,
                BLOCK_M=self.block_m,
                BLOCK_K=128,
                num_warps=4,
            )
            return out_buf.to(self.dtype)

    return TritonW4A16Linear


# Cold-L2 CUDA Event Benchmarker

def benchmark_cuda_fn(
    fn,
    *,
    l2_flush_buf,
    warmup: int = 10,
    iters: int = 40,
    flush_l2: bool = True,
    repeat: int = 1,
) -> float:
    """Measure median kernel latency in microseconds with optional 128 MB L2 cache flush."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        if flush_l2 and l2_flush_buf is not None:
            # Read-only 128 MiB L2 flush evicts all cached weights cleanly with ZERO dirty L2 write-back tail
            _ = l2_flush_buf.sum()
        starts[i].record()
        for _ in range(repeat):
            fn()
        ends[i].record()

    torch.cuda.synchronize()
    times_us = sorted((starts[i].elapsed_time(ends[i]) * 1000.0) / repeat for i in range(iters))
    return float(times_us[len(times_us) // 2])


def benchmark_cuda_graph_fn(
    fn,
    *,
    l2_flush_buf,
    warmup: int = 5,
    iters: int = 40,
    flush_l2: bool = True,
) -> float:
    """Capture `fn` in a CUDA Graph (eliminating Python launch gaps) and measure cold-L2 latency."""
    import torch

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    return benchmark_cuda_fn(
        lambda: g.replay(),
        l2_flush_buf=l2_flush_buf,
        warmup=5,
        iters=iters,
        flush_l2=flush_l2,
        repeat=1,
    )


def make_bench_elut_layer(
    M: int,
    K: int,
    *,
    p0: float = 0.76,
    group_k: int = 512,
    rank: int = 16,
    seed: int = 42,
):
    """Create a realistic `.elut` layer with target sparsity `p0` and honest ~1.10-1.18 BPW."""
    import torch

    from entrolut.quant.format import EntroLUTLayer
    from entrolut.quant.huffman import pack_slabs

    # Fast GPU generation of realistic sparse ternary matrix (matching Qwen3.8-27B Hadamard-rotated p0)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    u = torch.rand((M, K), generator=gen, device="cuda")
    T = torch.zeros((M, K), dtype=torch.int8, device="cuda")
    p_nz = (1.0 - p0) * 0.5
    T[u < p_nz] = 1
    T[(u >= p_nz) & (u < 2.0 * p_nz)] = -1
    T_cpu = T.cpu()
    del u, T

    packed = pack_slabs(T_cpu)

    num_groups = K // group_k
    scales = (torch.rand((M, num_groups), dtype=torch.float32) * 0.04 + 0.01).to(torch.float16)
    if rank > 0:
        U = (torch.randn((M, rank), dtype=torch.float32) * 0.02).to(torch.float16)
        V = (torch.randn((rank, K), dtype=torch.float32) * 0.02).to(torch.float16)
    else:
        U = torch.empty((M, 0), dtype=torch.float16)
        V = torch.empty((0, K), dtype=torch.float16)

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
    )
    layer.validate()
    return layer


def run_benchmark_suite(
    *,
    dtype_str: str = "fp16",
    batches: tuple[int, ...] = (1, 4),
    p0: float = 0.76,
    rank: int = 16,
    group_k: int = 512,
    run_pytest: bool = True,
    sweep_configs: bool = True,
    iters: int = 40,
) -> dict[str, Any]:
    """Run correctness + microbenchmark suite on the active CUDA GPU."""
    import torch
    import torch.nn.functional as F

    from entrolut.kernels.linear import EntroLUTLinear
    from entrolut.kernels.ops import (
        build_variant_dec_lut,
        entrolut_decompress,
        entrolut_gemv,
        fwht_256,
        load_entrolut_cuda_ext,
    )

    dtype = torch.float16 if dtype_str == "fp16" else torch.bfloat16
    props = torch.cuda.get_device_properties(0)
    gpu_info = {
        "name": str(props.name),
        "sm": f"{props.major}.{props.minor}",
        "sm_count": int(props.multi_processor_count),
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
    }
    print(f"=== GPU INFO ===\n{json.dumps(gpu_info, indent=2)}", flush=True)

    # 1. JIT Compile Extension First (timed)
    t_compile = time.perf_counter()
    load_entrolut_cuda_ext(verbose=True)
    compile_s = round(time.perf_counter() - t_compile, 2)
    print(f"[BUILD] entrolut_cuda_ext compiled/loaded in {compile_s:.2f}s", flush=True)

    # 2. Optional full pytest correctness suite
    pytest_ok = None
    if run_pytest:
        print("=== RUNNING pytest tests/test_kernel.py ===", flush=True)
        res = subprocess.run(
            [sys.executable, "-m", "pytest", "-v", "tests/test_kernel.py"],
            cwd=_REPO_ROOT,
            capture_output=False,
        )
        pytest_ok = (res.returncode == 0)
        if not pytest_ok:
            raise RuntimeError("pytest tests/test_kernel.py FAILED! Aborting benchmark.")
        print("[PASS] All tests in tests/test_kernel.py PASSED!", flush=True)

    # 128 MiB L2 cache flush buffer (exceeds A100 40MB, L40S 48MB, H100 50MB L2)
    l2_flush_buf = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    # 3. Standalone FWHT_256 latency check (<5 us KPI; batched repeat=25 inside CUDA Graph)
    fwht_results: dict[str, float] = {}
    for B in batches:
        for K in (5120, 6144, 17408):
            x_tmp = torch.randn((B, K), device="cuda", dtype=dtype)
            # Capture 25 back-to-back FWHT calls in a CUDA Graph to eliminate Python launch gap
            us = benchmark_cuda_graph_fn(
                lambda: [fwht_256(x_tmp) for _ in range(25)],
                l2_flush_buf=l2_flush_buf,
                warmup=3,
                iters=iters,
                flush_l2=False,
            ) / 25.0
            fwht_results[f"B{B}_K{K}"] = round(us, 2)
    print(f"=== STANDALONE FWHT_256 TRUE GPU KERNEL TIME (us) ===\n{json.dumps(fwht_results, indent=2)}", flush=True)

    # Check INT4 baseline availability
    TritonW4A16Linear = None
    try:
        TritonW4A16Linear = _build_triton_w4a16_gemv()
    except Exception as exc:
        print(f"[WARN] Triton W4A16 baseline unavailable: {exc}", flush=True)

    bnb = None
    try:
        import bitsandbytes as bnb_mod
        bnb = bnb_mod
    except Exception as exc:
        print(f"[WARN] bitsandbytes baseline unavailable: {exc}", flush=True)

    # 4. Benchmark all 6 Qwen/Qwen3.8-27B shapes
    variants = [
        "actlut_81",
        "actlut_9x9_shfl",
        "actlut_41_fold",
        "actlut_9x9_smem",
        "direct_lean",
        "direct_ilp2",
        "dp4a_i15",
        "dp4a_i8",
    ]
    all_rows: list[dict[str, Any]] = []

    print(
        f"\n=== GATE 2 MICROBENCHMARK (L2-FLUSHED COLD HBM | dtype={dtype_str} | p0={p0} | R={rank} | group_k={group_k}) ===",
        flush=True,
    )

    for M, K, layer_name in QWEN38_SHAPES:
        print(f"\n--- Shape: {layer_name} ({M}x{K}) ---", flush=True)
        t_pack = time.perf_counter()
        layer_cpu = make_bench_elut_layer(M, K, p0=p0, group_k=group_k, rank=rank, seed=42 + M + K)
        bpw_info = layer_cpu.audit_bpw()
        pack_s = time.perf_counter() - t_pack
        print(f"  Packed in {pack_s:.2f}s | max_slab={layer_cpu.max_slab_bytes}B | {bpw_info.summary()}", flush=True)

        layer_gpu = layer_cpu.to("cuda")
        scales_t = layer_gpu.scales.t().contiguous()
        precomputed_luts = {v: build_variant_dec_lut(layer_gpu.dec_lut, v) for v in variants}

        # Dense FP16/BF16 weight
        W_fp16 = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02
        fp16_bytes = M * K * 2
        elut_bytes = bpw_info.total_bytes

        # Triton W4A16 INT4 baseline
        w4_triton = TritonW4A16Linear(M, K, device="cuda", dtype=dtype) if TritonW4A16Linear is not None else None

        # bitsandbytes 4-bit NF4 baseline
        w4_bnb = None
        if bnb is not None:
            try:
                lin_bnb = bnb.nn.Linear4bit(
                    K, M, bias=False, compute_dtype=dtype, quant_type="nf4", compress_statistics=True
                )
                lin_bnb.weight = bnb.nn.Params4bit(
                    W_fp16.cpu(), requires_grad=False, quant_type="nf4", compress_statistics=True
                )
                w4_bnb = lin_bnb.to("cuda")
            except Exception as exc:
                print(f"  [WARN] bnb Linear4bit init failed: {exc}", flush=True)

        # Decompress latency check
        decomp_us = benchmark_cuda_fn(
            lambda: entrolut_decompress(
                layer_gpu.bitstream_data,
                layer_gpu.slab_offsets,
                layer_gpu.thread_byte_offsets,
                layer_gpu.dec_lut,
                scales_t,
                M=M,
                K=K,
                group_k=group_k,
                max_slab_bytes=layer_gpu.max_slab_bytes,
                scales_transposed=True,
                apply_scales=True,
                dtype=dtype,
            ),
            l2_flush_buf=l2_flush_buf,
            warmup=5,
            iters=20,
            flush_l2=True,
        )

        for B in batches:
            x = torch.randn((B, K), device="cuda", dtype=dtype) * 0.25

            # Baseline 1: cuBLAS FP16/BF16 (CUDA Graph cold-L2 for apple-to-apple kernel comparison)
            fp16_us = benchmark_cuda_graph_fn(
                lambda: F.linear(x, W_fp16),
                l2_flush_buf=l2_flush_buf,
                warmup=5,
                iters=iters,
                flush_l2=True,
            )
            fp16_gbps = (fp16_bytes / 1e9) / (fp16_us / 1e6)

            # Baseline 2: Triton W4A16 INT4
            w4_triton_us = None
            w4_triton_gbps = None
            if w4_triton is not None:
                w4_triton_us = benchmark_cuda_graph_fn(
                    lambda: w4_triton(x),
                    l2_flush_buf=l2_flush_buf,
                    warmup=5,
                    iters=iters,
                    flush_l2=True,
                )
                w4_triton_gbps = (w4_triton.nbytes() / 1e9) / (w4_triton_us / 1e6)

            # Baseline 3: bitsandbytes NF4
            w4_bnb_us = None
            if w4_bnb is not None:
                w4_bnb_us = benchmark_cuda_fn(
                    lambda: w4_bnb(x),
                    l2_flush_buf=l2_flush_buf,
                    warmup=8,
                    iters=iters,
                    flush_l2=True,
                )

            # EntroLUT: sweep variants & dispatch configs (CUDA Graph cold-L2 = true GPU time)
            candidate_configs: list[tuple[str, str, int]] = []
            if sweep_configs:
                for v in variants:
                    if v in ("dp4a_i15", "dp4a_i8"):
                        candidate_configs.extend([
                            (v, "wm4", 1),
                            (v, "wm4", 2),
                            (v, "wm4", 5),
                            (v, "wm4", 10),
                            (v, "wk", 2),
                            (v, "wk", 4),
                            (v, "wk", 5),
                            (v, "wk", 8),
                            (v, "wk2_sk", 3),
                            (v, "wk2_sk", 5),
                        ])
                    elif v in ("direct_lean", "direct_ilp2"):
                        candidate_configs.extend([
                            (v, "wk", 4),
                            (v, "wk", 5),
                            (v, "wk", 8),
                            (v, "wk2_sk", 3),
                            (v, "wk2_sk", 5),
                        ])
                    elif v == "actlut_9x9_shfl":
                        candidate_configs.extend([
                            (v, "wk", 5),
                            (v, "wk2_sk", 5),
                        ])
                    else:
                        candidate_configs.append((v, "wk", 5))
            else:
                for v in variants:
                    candidate_configs.append((v, "auto", 0))

            variant_best: dict[str, dict[str, Any]] = {}
            best_overall: dict[str, Any] | None = None

            for v, mode_name, sk in candidate_configs:
                lut_v = precomputed_luts[v]
                us = benchmark_cuda_graph_fn(
                    lambda v=v, mode_name=mode_name, sk=sk, lut_v=lut_v: entrolut_gemv(
                        x,
                        layer_gpu.bitstream_data,
                        layer_gpu.slab_offsets,
                        layer_gpu.thread_byte_offsets,
                        lut_v,
                        scales_t,
                        layer_gpu.U if rank > 0 else None,
                        layer_gpu.V if rank > 0 else None,
                        None,
                        M=M,
                        K=K,
                        group_k=group_k,
                        max_slab_bytes=layer_gpu.max_slab_bytes,
                        scales_transposed=True,
                        x_already_rotated=False,
                        variant=v,
                        mode=mode_name,
                        split_k=sk,
                        lut_is_precomputed=True,
                    ),
                    l2_flush_buf=l2_flush_buf,
                    warmup=4,
                    iters=iters,
                    flush_l2=True,
                )
                rec = {
                    "variant": v,
                    "mode": mode_name,
                    "split_k": sk,
                    "us": round(us, 2),
                    "elut_gbps": round((elut_bytes / 1e9) / (us / 1e6), 1),
                    "eff_fp16_tbps": round((fp16_bytes / 1e12) / (us / 1e6), 2),
                    "speedup_vs_fp16": round(fp16_us / us, 2),
                    "speedup_vs_w4_triton": round(w4_triton_us / us, 2) if w4_triton_us else None,
                    "speedup_vs_bnb_nf4": round(w4_bnb_us / us, 2) if w4_bnb_us else None,
                }
                if v not in variant_best or us < variant_best[v]["us"]:
                    variant_best[v] = rec
                if best_overall is None or us < best_overall["us"]:
                    best_overall = rec

            # Also benchmark R=0 (pure ternary + FWHT, no SVD) and x_already_rotated on best config
            best_v = best_overall["variant"]
            best_m = best_overall["mode"]
            best_sk = best_overall["split_k"]
            elut_r0_us = benchmark_cuda_graph_fn(
                lambda: entrolut_gemv(
                    x,
                    layer_gpu.bitstream_data,
                    layer_gpu.slab_offsets,
                    layer_gpu.thread_byte_offsets,
                    precomputed_luts[best_v],
                    scales_t,
                    None,
                    None,
                    None,
                    M=M,
                    K=K,
                    group_k=group_k,
                    max_slab_bytes=layer_gpu.max_slab_bytes,
                    scales_transposed=True,
                    x_already_rotated=False,
                    variant=best_v,
                    mode=best_m,
                    split_k=best_sk,
                    lut_is_precomputed=True,
                ),
                l2_flush_buf=l2_flush_buf,
                warmup=4,
                iters=iters,
                flush_l2=True,
            )

            # Also benchmark EntroLUTLinear default auto config (both CUDA graph and eager)
            mod_auto = EntroLUTLinear.from_elut_layer(layer_gpu)
            auto_us = benchmark_cuda_graph_fn(
                lambda: mod_auto(x),
                l2_flush_buf=l2_flush_buf,
                warmup=4,
                iters=iters,
                flush_l2=True,
            )

            row = {
                "shape": f"{M}x{K}",
                "layer": layer_name,
                "B": B,
                "eff_bpw": round(bpw_info.effective_bpw, 4),
                "elut_mib": round(elut_bytes / (1024**2), 2),
                "fp16_us": round(fp16_us, 2),
                "fp16_gbps": round(fp16_gbps, 1),
                "w4_triton_us": round(w4_triton_us, 2) if w4_triton_us else None,
                "w4_triton_gbps": round(w4_triton_gbps, 1) if w4_triton_gbps else None,
                "w4_bnb_us": round(w4_bnb_us, 2) if w4_bnb_us else None,
                "entrolut_best": best_overall,
                "entrolut_r0_us": round(elut_r0_us, 2),
                "entrolut_auto_us": round(auto_us, 2),
                "decompress_us": round(decomp_us, 2),
                "variants_best": variant_best,
            }
            all_rows.append(row)

            w4_str = f"{w4_triton_us:6.1f}us ({fp16_us/w4_triton_us:.2f}x)" if w4_triton_us else "N/A"
            bnb_str = f"{w4_bnb_us:6.1f}us" if w4_bnb_us else "N/A"
            print(
                f"  [B={B}] FP16={fp16_us:6.1f}us ({fp16_gbps:6.0f} GB/s) | "
                f"W4A16-Triton={w4_str} | BnB-NF4={bnb_str} | "
                f"EntroLUT={best_overall['us']:6.1f}us ({best_overall['elut_gbps']:5.0f} GB/s, "
                f"{best_overall['speedup_vs_fp16']:.2f}x vs FP16, "
                f"{best_overall['speedup_vs_w4_triton']}x vs W4A16) "
                f"[{best_v}/{best_m}/sk={best_sk}] (R0={elut_r0_us:.1f}us, auto={auto_us:.1f}us)",
                flush=True,
            )
            v_line = "    Variants: " + " | ".join(
                f"{v}={variant_best[v]['us']:.1f}us ({variant_best[v]['mode']}/sk={variant_best[v]['split_k']})"
                for v in variants
            )
            print(v_line, flush=True)

        del W_fp16, layer_gpu, scales_t, precomputed_luts, w4_triton, w4_bnb
        torch.cuda.empty_cache()

    print("\n=== SUMMARY TABLE (BEST PER SHAPE) ===", flush=True)
    header = (
        f"{'Shape':<12} {'B':>2} {'BPW':>6} {'FP16(us)':>9} {'W4(us)':>8} {'BnB(us)':>8} "
        f"{'ELUT(us)':>9} {'vsFP16':>7} {'vsW4':>6} {'GB/s':>7} {'Best Config':<26}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in all_rows:
        b = r["entrolut_best"]
        w4_s = f"{r['w4_triton_us']:8.1f}" if r["w4_triton_us"] else f"{'N/A':>8}"
        bnb_s = f"{r['w4_bnb_us']:8.1f}" if r["w4_bnb_us"] else f"{'N/A':>8}"
        vsw4_s = f"{b['speedup_vs_w4_triton']:5.2f}x" if b["speedup_vs_w4_triton"] else "   N/A"
        cfg = f"{b['variant']}/{b['mode']}/sk={b['split_k']}"
        print(
            f"{r['shape']:<12} {r['B']:>2} {r['eff_bpw']:>6.3f} {r['fp16_us']:>9.1f} {w4_s} {bnb_s} "
            f"{b['us']:>9.1f} {b['speedup_vs_fp16']:>6.2f}x {vsw4_s:>6} {b['elut_gbps']:>7.1f} {cfg:<26}",
            flush=True,
        )

    # Optional: Benchmark REAL Qwen/Qwen3.8-27B converted layers from /vol/qwen38_elut/layer_00 .elut & layer_03 .elut
    real_layer_rows: list[dict[str, Any]] = []
    real_elut_dir = Path("/vol/qwen38_elut")
    if real_elut_dir.exists():
        from entrolut.quant.format import load_elut_checkpoint

        print("\n=== REAL Qwen/Qwen3.8-27B CONVERTED `.elut` LAYER BENCHMARK ===", flush=True)
        real_targets: list[tuple[str, list[str]]] = [
            ("layer_00.elut", ["mlp.gate_proj", "mlp.down_proj", "linear_attn.in_proj_qkv"]),
            ("layer_03.elut", ["self_attn.q_proj", "self_attn.o_proj"]),
        ]
        for fname, mod_names in real_targets:
            fpath = real_elut_dir / fname
            if not fpath.exists():
                continue
            ckpt = load_elut_checkpoint(fpath, device="cuda")
            for mname in mod_names:
                matched = [k for k in ckpt.keys() if k.endswith(mname)]
                if not matched:
                    continue
                full_key = matched[0]
                layer_g = ckpt[full_key]
                M_r, K_r = layer_g.M, layer_g.K
                bpw_r = layer_g.audit_bpw()
                scales_rt = layer_g.scales.t().contiguous()
                W_dense = torch.randn((M_r, K_r), device="cuda", dtype=dtype) * 0.02
                lut_i15 = build_variant_dec_lut(layer_g.dec_lut, "dp4a_i15")
                lut_i8 = build_variant_dec_lut(layer_g.dec_lut, "dp4a_i8")
                lut_lean = build_variant_dec_lut(layer_g.dec_lut, "direct_lean")

                # Verify numerical accuracy against GPU decompress+GEMM reference on real weights
                x_chk = torch.randn((1, K_r), device="cuda", dtype=dtype) * 0.25
                x_rot_chk = fwht_256(x_chk)
                W_rec = entrolut_decompress(
                    layer_g.bitstream_data, layer_g.slab_offsets, layer_g.thread_byte_offsets,
                    layer_g.dec_lut, scales_rt, M=M_r, K=K_r, group_k=layer_g.group_k,
                    max_slab_bytes=layer_g.max_slab_bytes, scales_transposed=True, apply_scales=True, dtype=dtype,
                )
                y_ref_r = F.linear(x_rot_chk.float(), W_rec.float())
                if layer_g.rank > 0:
                    y_ref_r = y_ref_r + F.linear(F.linear(x_rot_chk.float(), layer_g.V.float()), layer_g.U.float())
                y_i15 = entrolut_gemv(
                    x_chk, layer_g.bitstream_data, layer_g.slab_offsets, layer_g.thread_byte_offsets,
                    lut_i15, scales_rt, layer_g.U if layer_g.rank > 0 else None, layer_g.V if layer_g.rank > 0 else None, None,
                    M=M_r, K=K_r, group_k=layer_g.group_k, max_slab_bytes=layer_g.max_slab_bytes,
                    scales_transposed=True, variant="dp4a_i15", mode="wk2_sk", split_k=5, lut_is_precomputed=True,
                )
                y_i8 = entrolut_gemv(
                    x_chk, layer_g.bitstream_data, layer_g.slab_offsets, layer_g.thread_byte_offsets,
                    lut_i8, scales_rt, layer_g.U if layer_g.rank > 0 else None, layer_g.V if layer_g.rank > 0 else None, None,
                    M=M_r, K=K_r, group_k=layer_g.group_k, max_slab_bytes=layer_g.max_slab_bytes,
                    scales_transposed=True, variant="dp4a_i8", mode="wk2_sk", split_k=5, lut_is_precomputed=True,
                )
                err_i15 = (y_i15.float() - y_ref_r).abs().max().item()
                err_i8 = (y_i8.float() - y_ref_r).abs().max().item()
                rel_i8 = (y_i8.float() - y_ref_r).norm().item() / max(y_ref_r.norm().item(), 1e-8)
                del W_rec

                for B in batches:
                    x_r = torch.randn((B, K_r), device="cuda", dtype=dtype) * 0.25
                    fp16_r_us = benchmark_cuda_graph_fn(lambda: F.linear(x_r, W_dense), l2_flush_buf=l2_flush_buf, warmup=4, iters=iters, flush_l2=True)
                    best_r = None
                    for v_r, lut_r in [("dp4a_i15", lut_i15), ("dp4a_i8", lut_i8), ("direct_lean", lut_lean)]:
                        for m_r, sk_r in [("wm4", 5), ("wm4", 10), ("wk", 5), ("wk", 8), ("wk2_sk", 3), ("wk2_sk", 5)]:
                            us_r = benchmark_cuda_graph_fn(
                                lambda v_r=v_r, m_r=m_r, sk_r=sk_r, lut_r=lut_r: entrolut_gemv(
                                    x_r, layer_g.bitstream_data, layer_g.slab_offsets, layer_g.thread_byte_offsets,
                                    lut_r, scales_rt, layer_g.U if layer_g.rank > 0 else None, layer_g.V if layer_g.rank > 0 else None, None,
                                    M=M_r, K=K_r, group_k=layer_g.group_k, max_slab_bytes=layer_g.max_slab_bytes,
                                    scales_transposed=True, variant=v_r, mode=m_r, split_k=sk_r, lut_is_precomputed=True,
                                ),
                                l2_flush_buf=l2_flush_buf, warmup=3, iters=iters, flush_l2=True,
                            )
                            if best_r is None or us_r < best_r["us"]:
                                best_r = {"variant": v_r, "mode": m_r, "sk": sk_r, "us": round(us_r, 2)}
                    rec_r = {
                        "file": fname, "module": full_key, "shape": f"{M_r}x{K_r}", "B": B,
                        "eff_bpw": round(bpw_r.effective_bpw, 4), "max_slab_bytes": int(layer_g.max_slab_bytes),
                        "lut_numel": int(lut_i8.numel()),
                        "err_i15": round(err_i15, 6), "err_i8": round(err_i8, 6), "rel_i8": round(rel_i8, 5),
                        "fp16_us": round(fp16_r_us, 2), "elut_us": best_r["us"],
                        "speedup_vs_fp16": round(fp16_r_us / best_r["us"], 2), "best": best_r,
                    }
                    real_layer_rows.append(rec_r)
                    print(
                        f"  [REAL {fname}:{mname} {M_r}x{K_r} B={B}] BPW={bpw_r.effective_bpw:.4f} max_slab={layer_g.max_slab_bytes}B lut={lut_i8.numel()} | "
                        f"FP16={fp16_r_us:6.1f}us | ELUT={best_r['us']:6.1f}us ({fp16_r_us/best_r['us']:.2f}x vs FP16) "
                        f"[{best_r['variant']}/{best_r['mode']}/sk={best_r['sk']}] | max_err(i15)={err_i15:.5f} max_err(i8)={err_i8:.5f} (rel={rel_i8:.4f})",
                        flush=True,
                    )
                del W_dense, scales_rt, lut_i15, lut_i8, lut_lean
            del ckpt
            torch.cuda.empty_cache()

    return {
        "gpu": gpu_info,
        "compile_s": compile_s,
        "pytest_ok": pytest_ok,
        "dtype": dtype_str,
        "p0": p0,
        "rank": rank,
        "group_k": group_k,
        "fwht_us": fwht_results,
        "rows": all_rows,
        "real_layers": real_layer_rows,
    }


def make_bench_elut_v2_layer(
    M: int,
    K: int,
    *,
    p0: float = 0.87,
    group_k: int = 1024,
    rank: int = 32,
    uv_dtype: str = "int8",
    rle_mode: str = "ctz",
    seed: int = 42,
):
    """Create a realistic `.elut` layer (`SLAB_K=1024`, `INT8` U/V, `ctz`/`rle85`, ~0.83-0.85 BPW)."""
    import torch

    from entrolut.quant.format import ELUT_V2_FORMAT_VERSION, EntroLUTLayer
    from entrolut.quant.huffman import pack_slabs
    from entrolut.quant.ternarize import quantize_uv

    gen = torch.Generator(device="cuda").manual_seed(seed)
    u = torch.rand((M, K), generator=gen, device="cuda")
    T = torch.zeros((M, K), dtype=torch.int8, device="cuda")
    p_nz = (1.0 - p0) * 0.5
    T[u < p_nz] = 1
    T[(u >= p_nz) & (u < 2.0 * p_nz)] = -1
    T_cpu = T.cpu()
    del u, T

    packed = pack_slabs(T_cpu, slab_k=1024, rle_mode=rle_mode)
    num_groups = K // group_k
    scales = (torch.rand((M, num_groups), dtype=torch.float32) * 0.04 + 0.01).to(torch.float16)
    U_fp = torch.randn((M, rank), dtype=torch.float32) * 0.02
    V_fp = torch.randn((rank, K), dtype=torch.float32) * 0.02
    U_q, V_q, u_scale, v_scale = quantize_uv(U_fp, V_fp, uv_dtype=uv_dtype)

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
        u_scale=u_scale,
        v_scale=v_scale,
        uv_dtype=uv_dtype,
        rle_mode=rle_mode,
    )
    layer.validate()
    return layer


def run_benchmark_suite_v2(
    *,
    dtype_str: str = "bf16",
    batches: tuple[int, ...] = (1, 4, 5),
    p0: float = 0.87,
    rank: int = 32,
    group_k: int = 1024,
    uv_dtype: str = "int8",
    rle_mode: str = "ctz",
    run_pytest: bool = True,
    sweep_configs: bool = True,
    iters: int = 40,
) -> dict[str, Any]:
    """Run `.elut` correctness + A/B (`ctz` vs `lock`) + full 400-layer L40S ms/step suite."""
    import torch
    import torch.nn.functional as F

    from entrolut.kernels.linear import EntroLUTLinear
    from entrolut.kernels.ops import (
        build_variant_dec_lut,
        entrolut_decompress,
        entrolut_gemv,
        fwht_256,
        load_entrolut_cuda_ext,
    )

    dtype = torch.float16 if dtype_str == "fp16" else torch.bfloat16
    props = torch.cuda.get_device_properties(0)
    gpu_info = {
        "name": str(props.name),
        "sm": f"{props.major}.{props.minor}",
        "sm_count": int(props.multi_processor_count),
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
    }
    print(f"=== GPU INFO (v2) ===\n{json.dumps(gpu_info, indent=2)}", flush=True)

    t_compile = time.perf_counter()
    load_entrolut_cuda_ext(verbose=True)
    compile_s = round(time.perf_counter() - t_compile, 2)
    print(f"[BUILD] entrolut_cuda_ext (v1+v2) compiled/loaded in {compile_s:.2f}s", flush=True)

    pytest_ok = None
    if run_pytest:
        print("=== RUNNING pytest tests/test_kernel.py (v1 + v2 + CUDAGraph) ===", flush=True)
        res = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "tests/test_kernel.py"],
            cwd=_REPO_ROOT,
            capture_output=False,
        )
        pytest_ok = (res.returncode == 0)
        if not pytest_ok:
            raise RuntimeError("pytest tests/test_kernel.py FAILED! Aborting benchmark.")
        print("[PASS] All v1 + v2 tests in tests/test_kernel.py PASSED!", flush=True)

    l2_flush_buf = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    TritonW4A16Linear = None
    try:
        TritonW4A16Linear = _build_triton_w4a16_gemv()
    except Exception as exc:
        print(f"[WARN] Triton W4A16 unavailable: {exc}", flush=True)

    bnb = None
    try:
        import bitsandbytes as bnb_mod
        bnb = bnb_mod
    except Exception as exc:
        print(f"[WARN] bitsandbytes unavailable: {exc}", flush=True)

    v2_variants = ["v2_ctz_i8", "v2_ctz_i15", "v2_lock_i8", "v2_lock_i15"] if rle_mode == "ctz" else ["v2_ctz_i8", "v2_ctz_i15"]
    all_rows: list[dict[str, Any]] = []
    # Track exact 400-layer sums in ms per batch
    totals_ms: dict[int, dict[str, float]] = {
        B: {"fp16": 0.0, "w4_triton": 0.0, "best_v2": 0.0, "auto_i8": 0.0, **{v: 0.0 for v in v2_variants}}
        for B in batches
    }
    total_elut_bytes_400 = 0
    total_weights_400 = 0

    print(
        f"\n=== ENTROLUT v2 BENCHMARK (L2-FLUSHED COLD HBM | dtype={dtype_str} | p0={p0} | R={rank} {uv_dtype} | rle={rle_mode} | SLAB_K=1024) ===",
        flush=True,
    )

    for M, K, layer_name, layer_count in QWEN38_400_SHAPES:
        print(f"\n--- Shape: {layer_name} ({M}x{K}, x{layer_count} in 64L) ---", flush=True)
        t_pack = time.perf_counter()
        layer_cpu = make_bench_elut_v2_layer(
            M, K, p0=p0, group_k=group_k, rank=rank, uv_dtype=uv_dtype, rle_mode=rle_mode, seed=1042 + M + K
        )
        bpw_info = layer_cpu.audit_bpw()
        pack_s = time.perf_counter() - t_pack
        print(f"  Packed in {pack_s:.2f}s | max_slab={layer_cpu.max_slab_bytes}B | {bpw_info.summary()}", flush=True)

        total_elut_bytes_400 += bpw_info.total_bytes * layer_count
        total_weights_400 += M * K * layer_count

        layer_gpu = layer_cpu.to("cuda")
        scales_t = layer_gpu.scales.t().contiguous()
        precomputed_luts = {v: build_variant_dec_lut(layer_gpu.dec_lut, v, rle_mode=rle_mode) for v in v2_variants}
        W_fp16 = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02
        fp16_bytes = M * K * 2
        elut_bytes = bpw_info.total_bytes

        w4_triton = TritonW4A16Linear(M, K, device="cuda", dtype=dtype) if TritonW4A16Linear is not None else None
        w4_bnb = None
        if bnb is not None:
            try:
                lin_bnb = bnb.nn.Linear4bit(K, M, bias=False, compute_dtype=dtype, quant_type="nf4", compress_statistics=True)
                lin_bnb.weight = bnb.nn.Params4bit(W_fp16.cpu(), requires_grad=False, quant_type="nf4", compress_statistics=True)
                w4_bnb = lin_bnb.to("cuda")
            except Exception:
                pass

        decomp_us = benchmark_cuda_fn(
            lambda: entrolut_decompress(
                layer_gpu.bitstream_data, layer_gpu.slab_offsets, layer_gpu.thread_byte_offsets,
                precomputed_luts["v2_ctz_i8"], scales_t, M=M, K=K, group_k=group_k,
                max_slab_bytes=layer_gpu.max_slab_bytes, scales_transposed=True, apply_scales=True,
                dtype=dtype, slab_k=1024, rle_mode=rle_mode, lut_is_precomputed_v2=True,
            ),
            l2_flush_buf=l2_flush_buf, warmup=4, iters=20, flush_l2=True,
        )

        num_k_slabs = K // 1024
        for B in batches:
            x = torch.randn((B, K), device="cuda", dtype=dtype) * 0.25
            fp16_us = benchmark_cuda_graph_fn(lambda: F.linear(x, W_fp16), l2_flush_buf=l2_flush_buf, warmup=5, iters=iters, flush_l2=True)
            fp16_gbps = (fp16_bytes / 1e9) / (fp16_us / 1e6)

            w4_triton_us = None
            if w4_triton is not None:
                w4_triton_us = benchmark_cuda_graph_fn(lambda: w4_triton(x), l2_flush_buf=l2_flush_buf, warmup=5, iters=iters, flush_l2=True)
            w4_bnb_us = None
            if w4_bnb is not None:
                w4_bnb_us = benchmark_cuda_fn(lambda: w4_bnb(x), l2_flush_buf=l2_flush_buf, warmup=6, iters=iters, flush_l2=True)

            if sweep_configs:
                if num_k_slabs == 5:
                    modes_sk = [("fused", 5), ("fused", 1), ("wk", 5), ("wm4", 5)]
                elif num_k_slabs == 6:
                    modes_sk = [("fused", 6), ("fused", 3), ("wk", 6), ("wm4", 6)]
                else:
                    modes_sk = [("fused", 17), ("fused", 9), ("wm4", 17), ("wm4", 9)]
            else:
                modes_sk = [("auto", 0)]

            variant_best: dict[str, dict[str, Any]] = {}
            best_overall: dict[str, Any] | None = None

            for v in v2_variants:
                lut_v = precomputed_luts[v]
                for mode_name, sk in modes_sk:
                    us = benchmark_cuda_graph_fn(
                        lambda v=v, m=mode_name, sk=sk, lut_v=lut_v: entrolut_gemv(
                            x, layer_gpu.bitstream_data, layer_gpu.slab_offsets, layer_gpu.thread_byte_offsets,
                            lut_v, scales_t, layer_gpu.U if rank > 0 else None, layer_gpu.V if rank > 0 else None, None,
                            M=M, K=K, group_k=group_k, max_slab_bytes=layer_gpu.max_slab_bytes,
                            scales_transposed=True, x_already_rotated=False,
                            variant=v, mode=m, split_k=sk, lut_is_precomputed=True,
                            u_scale=layer_gpu.u_scale if rank > 0 else None,
                            v_scale=layer_gpu.v_scale if rank > 0 else None,
                            slab_k=1024, rle_mode=rle_mode,
                        ),
                        l2_flush_buf=l2_flush_buf, warmup=4, iters=iters, flush_l2=True,
                    )
                    rec = {
                        "variant": v, "mode": mode_name, "split_k": sk,
                        "us": round(us, 2),
                        "elut_gbps": round((elut_bytes / 1e9) / (us / 1e6), 1),
                        "speedup_vs_fp16": round(fp16_us / us, 2),
                        "speedup_vs_w4_triton": round(w4_triton_us / us, 2) if w4_triton_us else None,
                        "speedup_vs_bnb_nf4": round(w4_bnb_us / us, 2) if w4_bnb_us else None,
                    }
                    if v not in variant_best or us < variant_best[v]["us"]:
                        variant_best[v] = rec
                    if best_overall is None or us < best_overall["us"]:
                        best_overall = rec

            # Also benchmark EntroLUTLinear(variant="v2_ctz_i8") auto dispatch + R=0 breakdown on key shapes
            mod_i8 = EntroLUTLinear.from_elut_layer(layer_gpu, variant="v2_ctz_i8")
            auto_i8_us = benchmark_cuda_graph_fn(lambda: mod_i8(x), l2_flush_buf=l2_flush_buf, warmup=4, iters=iters, flush_l2=True)
            r0_str = ""
            if (M, K) in ((17408, 5120), (5120, 17408), (1024, 5120)):
                bv, bm, bsk = best_overall["variant"], best_overall["mode"], best_overall["split_k"]
                r0_us = benchmark_cuda_graph_fn(
                    lambda bv=bv, bm=bm, bsk=bsk: entrolut_gemv(
                        x, layer_gpu.bitstream_data, layer_gpu.slab_offsets, layer_gpu.thread_byte_offsets,
                        precomputed_luts[bv], scales_t, None, None, None,
                        M=M, K=K, group_k=group_k, max_slab_bytes=layer_gpu.max_slab_bytes,
                        scales_transposed=True, x_already_rotated=False,
                        variant=bv, mode=bm, split_k=bsk, lut_is_precomputed=True,
                        slab_k=1024, rle_mode=rle_mode,
                    ),
                    l2_flush_buf=l2_flush_buf, warmup=3, iters=iters, flush_l2=True,
                )
                r0_str = f" R0={r0_us:.1f}us"

            totals_ms[B]["fp16"] += (fp16_us * layer_count) / 1000.0
            if w4_triton_us:
                totals_ms[B]["w4_triton"] += (w4_triton_us * layer_count) / 1000.0
            totals_ms[B]["best_v2"] += (best_overall["us"] * layer_count) / 1000.0
            totals_ms[B]["auto_i8"] += (auto_i8_us * layer_count) / 1000.0
            for v in v2_variants:
                totals_ms[B][v] += (variant_best[v]["us"] * layer_count) / 1000.0

            row = {
                "shape": f"{M}x{K}", "layer": layer_name, "count_64L": layer_count, "B": B,
                "eff_bpw": round(bpw_info.effective_bpw, 4), "max_slab_bytes": int(layer_cpu.max_slab_bytes),
                "elut_mib": round(elut_bytes / (1024**2), 2),
                "fp16_us": round(fp16_us, 2), "fp16_gbps": round(fp16_gbps, 1),
                "w4_triton_us": round(w4_triton_us, 2) if w4_triton_us else None,
                "w4_bnb_us": round(w4_bnb_us, 2) if w4_bnb_us else None,
                "entrolut_best": best_overall, "auto_i8_us": round(auto_i8_us, 2),
                "decompress_us": round(decomp_us, 2), "variants_best": variant_best,
            }
            all_rows.append(row)

            w4_s = f"{w4_triton_us:5.1f}us" if w4_triton_us else "N/A"
            bnb_s = f"{w4_bnb_us:5.1f}us" if w4_bnb_us else "N/A"
            print(
                f"  [B={B}] BF16/FP16={fp16_us:5.1f}us ({fp16_gbps:5.0f}GB/s) | W4={w4_s} | BnB={bnb_s} | "
                f"v2_best={best_overall['us']:5.1f}us ({best_overall['speedup_vs_fp16']:.2f}x vs dense, {best_overall['elut_gbps']:.0f}GB/s) "
                f"[{best_overall['variant']}/{best_overall['mode']}/sk={best_overall['split_k']}] (auto_i8={auto_i8_us:.1f}us{r0_str})",
                flush=True,
            )
            print(
                "    A/B: " + " | ".join(
                    f"{v}={variant_best[v]['us']:.1f}us ({variant_best[v]['mode']}/sk={variant_best[v]['split_k']})"
                    for v in v2_variants
                ),
                flush=True,
            )

        del W_fp16, layer_gpu, scales_t, precomputed_luts, w4_triton, w4_bnb
        torch.cuda.empty_cache()

    agg_bpw = (total_elut_bytes_400 * 8.0) / float(total_weights_400)
    print(
        f"\n=== 400-LAYER Qwen/Qwen3.8-27B EXACT LINEAR SUM (24.33B params | {total_elut_bytes_400/(1024**3):.3f} GiB | {agg_bpw:.4f} BPW) ===",
        flush=True,
    )
    for B in batches:
        t = totals_ms[B]
        parts = [f"Dense={t['fp16']:.2f}ms", f"W4={t['w4_triton']:.2f}ms", f"Best_v2={t['best_v2']:.2f}ms ({t['fp16']/t['best_v2']:.2f}x)", f"Auto_i8={t['auto_i8']:.2f}ms"]
        for v in v2_variants:
            parts.append(f"{v}={t[v]:.2f}ms")
        print(f"  [B={B}] " + " | ".join(parts), flush=True)

    # Benchmark REAL converted `/vol/qwen38_elut_v2/` layers if present
    real_v2_rows: list[dict[str, Any]] = []
    real_v2_dir = Path("/vol/qwen38_elut_v2")
    if real_v2_dir.exists():
        from entrolut.quant.format import load_elut_checkpoint

        print("\n=== REAL Qwen/Qwen3.8-27B CONVERTED `.elut` v2 LAYER BENCHMARK (/vol/qwen38_elut_v2) ===", flush=True)
        real_targets = [
            ("layer_00.elut", ["mlp.gate_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.out_proj"]),
            ("layer_03.elut", ["self_attn.q_proj", "self_attn.o_proj", "self_attn.k_proj"]),
            ("layer_32.elut", ["mlp.gate_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"]),
            ("layer_35.elut", ["self_attn.q_proj", "self_attn.o_proj", "self_attn.k_proj"]),
        ]
        for fname, mod_names in real_targets:
            fpath = real_v2_dir / fname
            if not fpath.exists():
                continue
            ckpt = load_elut_checkpoint(fpath, device="cuda")
            for mname in mod_names:
                matched = [k for k in ckpt.keys() if k.endswith(mname)]
                if not matched:
                    continue
                full_key = matched[0]
                lg = ckpt[full_key]
                M_r, K_r = lg.M, lg.K
                bpw_r = lg.audit_bpw()
                scales_rt = lg.scales.t().contiguous()
                W_dense = torch.randn((M_r, K_r), device="cuda", dtype=dtype) * 0.02

                # Exact GPU reference check against decompress + float32 SVD
                x_chk = torch.randn((1, K_r), device="cuda", dtype=dtype) * 0.25
                x_rot_chk = fwht_256(x_chk)
                W_rec = entrolut_decompress(
                    lg.bitstream_data, lg.slab_offsets, lg.thread_byte_offsets, lg.dec_lut, scales_rt,
                    M=M_r, K=K_r, group_k=lg.group_k, max_slab_bytes=lg.max_slab_bytes,
                    scales_transposed=True, apply_scales=True, dtype=dtype, slab_k=lg.slab_k, rle_mode=lg.rle_mode,
                )
                y_ref_r = F.linear(x_rot_chk.float(), W_rec.float())
                if lg.rank > 0:
                    if lg.uv_dtype == "int8":
                        tmp = F.linear(x_rot_chk.float(), lg.V.float()) * lg.v_scale.float().unsqueeze(0)
                        y_ref_r = y_ref_r + F.linear(tmp, lg.U.float()) * lg.u_scale.float().unsqueeze(0)
                    else:
                        y_ref_r = y_ref_r + F.linear(F.linear(x_rot_chk.float(), lg.V.float()), lg.U.float())
                del W_rec

                mod_r_i15 = EntroLUTLinear.from_elut_layer(lg, variant="v2_ctz_i15")
                mod_r_i8 = EntroLUTLinear.from_elut_layer(lg, variant="v2_ctz_i8")
                mod_r_lock = EntroLUTLinear.from_elut_layer(lg, variant="v2_lock_i8")
                err_i15 = (mod_r_i15(x_chk).float() - y_ref_r).abs().max().item()
                err_i8 = (mod_r_i8(x_chk).float() - y_ref_r).abs().max().item()
                rel_i8 = (mod_r_i8(x_chk).float() - y_ref_r).norm().item() / max(y_ref_r.norm().item(), 1e-8)

                for B in batches:
                    x_r = torch.randn((B, K_r), device="cuda", dtype=dtype) * 0.25
                    fp16_r_us = benchmark_cuda_graph_fn(lambda: F.linear(x_r, W_dense), l2_flush_buf=l2_flush_buf, warmup=4, iters=iters, flush_l2=True)
                    us_ctz_i8 = benchmark_cuda_graph_fn(lambda: mod_r_i8(x_r), l2_flush_buf=l2_flush_buf, warmup=4, iters=iters, flush_l2=True)
                    us_ctz_i15 = benchmark_cuda_graph_fn(lambda: mod_r_i15(x_r), l2_flush_buf=l2_flush_buf, warmup=4, iters=iters, flush_l2=True)
                    us_lock_i8 = benchmark_cuda_graph_fn(lambda: mod_r_lock(x_r), l2_flush_buf=l2_flush_buf, warmup=4, iters=iters, flush_l2=True)
                    rec_r = {
                        "file": fname, "module": full_key, "shape": f"{M_r}x{K_r}", "B": B,
                        "rank": lg.rank, "uv_dtype": lg.uv_dtype, "rle_mode": lg.rle_mode,
                        "eff_bpw": round(bpw_r.effective_bpw, 4), "max_slab_bytes": int(lg.max_slab_bytes),
                        "err_i15": round(err_i15, 6), "err_i8": round(err_i8, 6), "rel_i8": round(rel_i8, 5),
                        "fp16_us": round(fp16_r_us, 2), "ctz_i8_us": round(us_ctz_i8, 2),
                        "lock_i8_us": round(us_lock_i8, 2), "ctz_i15_us": round(us_ctz_i15, 2),
                        "speedup_i8": round(fp16_r_us / min(us_ctz_i8, us_lock_i8), 2),
                    }
                    real_v2_rows.append(rec_r)
                    print(
                        f"  [REAL v2 {fname}:{mname} {M_r}x{K_r} R={lg.rank} {lg.uv_dtype} B={B}] BPW={bpw_r.effective_bpw:.4f} max_slab={lg.max_slab_bytes}B | "
                        f"Dense={fp16_r_us:5.1f}us | super_i8={us_ctz_i8:5.1f}us ({fp16_r_us/us_ctz_i8:.2f}x) | "
                        f"lock_i8={us_lock_i8:5.1f}us ({fp16_r_us/us_lock_i8:.2f}x) | super_i15={us_ctz_i15:5.1f}us | err(i15)={err_i15:.5f} err(i8)={err_i8:.5f}",
                        flush=True,
                    )
                del W_dense, scales_rt, mod_r_i15, mod_r_i8, mod_r_lock
            del ckpt
            torch.cuda.empty_cache()

    return {
        "gpu": gpu_info, "compile_s": compile_s, "pytest_ok": pytest_ok,
        "dtype": dtype_str, "p0": p0, "rank": rank, "group_k": group_k,
        "uv_dtype": uv_dtype, "rle_mode": rle_mode,
        "agg_bpw_400": round(agg_bpw, 4), "totals_ms_400": totals_ms,
        "rows": all_rows, "real_v2_layers": real_v2_rows,
    }


def run_diagnostic_profile(p0: float = 0.78, rank: int = 32, dtype_str: str = "fp16") -> dict[str, Any]:
    """20-second surgical per-component & per-config profiler (zero guessing)."""
    import torch
    import torch.nn.functional as F

    from entrolut.kernels.ops import (
        build_variant_dec_lut,
        entrolut_gemv,
        fwht_256,
        load_entrolut_cuda_ext,
    )

    dtype = torch.float16 if dtype_str == "fp16" else torch.bfloat16
    ext = load_entrolut_cuda_ext(verbose=False)
    l2_flush_buf = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    report: dict[str, Any] = {}
    for M, K, name in [(17408, 5120, "17408x5120"), (5120, 17408, "5120x17408"), (6144, 5120, "6144x5120")]:
        layer_cpu = make_bench_elut_layer(M, K, p0=p0, group_k=512, rank=rank, seed=42 + M + K)
        layer = layer_cpu.to("cuda")
        scales_t = layer.scales.t().contiguous()
        luts = {
            "direct_lean": build_variant_dec_lut(layer.dec_lut, "direct_lean"),
            "dp4a_i15": build_variant_dec_lut(layer.dec_lut, "dp4a_i15"),
            "dp4a_i8": build_variant_dec_lut(layer.dec_lut, "dp4a_i8"),
        }
        W_fp16 = torch.randn((M, K), device="cuda", dtype=dtype) * 0.02

        print(f"\n=== DIAG {name} (max_slab={layer.max_slab_bytes}B, total={layer.audit_bpw().total_bytes/1048576:.2f} MiB) ===", flush=True)
        for B in (1, 4):
            x = torch.randn((B, K), device="cuda", dtype=dtype) * 0.25
            fp16_cold = benchmark_cuda_graph_fn(lambda: F.linear(x, W_fp16), l2_flush_buf=l2_flush_buf, iters=30, flush_l2=True)
            fp16_warm = benchmark_cuda_graph_fn(lambda: F.linear(x, W_fp16), l2_flush_buf=l2_flush_buf, iters=30, flush_l2=False)
            print(f"  [B={B}] FP16: cold={fp16_cold:.2f}us | warm={fp16_warm:.2f}us", flush=True)

            # Sweep every (mode, sk) for pure single-kernel R=0 x_rot=True (cold & warm) AND full R=32 x_rot=False (cold)
            for v in ("direct_lean", "dp4a_i15", "dp4a_i8"):
                lut_v = luts[v]
                for mode_name, sk in [("wm4", 1), ("wm4", 2), ("wm4", 5), ("wk", 2), ("wk", 4), ("wk", 5), ("wk", 8), ("wk2_sk", 3), ("wk2_sk", 5)]:
                    cold_pure = benchmark_cuda_graph_fn(
                        lambda v=v, m=mode_name, sk=sk, lut_v=lut_v: entrolut_gemv(
                            x, layer.bitstream_data, layer.slab_offsets, layer.thread_byte_offsets,
                            lut_v, scales_t, None, None, None,
                            M=M, K=K, group_k=512, max_slab_bytes=layer.max_slab_bytes,
                            scales_transposed=True, x_already_rotated=True,
                            variant=v, mode=m, split_k=sk, lut_is_precomputed=True,
                        ),
                        l2_flush_buf=l2_flush_buf, warmup=3, iters=25, flush_l2=True,
                    )
                    warm_pure = benchmark_cuda_graph_fn(
                        lambda v=v, m=mode_name, sk=sk, lut_v=lut_v: entrolut_gemv(
                            x, layer.bitstream_data, layer.slab_offsets, layer.thread_byte_offsets,
                            lut_v, scales_t, None, None, None,
                            M=M, K=K, group_k=512, max_slab_bytes=layer.max_slab_bytes,
                            scales_transposed=True, x_already_rotated=True,
                            variant=v, mode=m, split_k=sk, lut_is_precomputed=True,
                        ),
                        l2_flush_buf=l2_flush_buf, warmup=3, iters=25, flush_l2=False,
                    )
                    cold_full = benchmark_cuda_graph_fn(
                        lambda v=v, m=mode_name, sk=sk, lut_v=lut_v: entrolut_gemv(
                            x, layer.bitstream_data, layer.slab_offsets, layer.thread_byte_offsets,
                            lut_v, scales_t, layer.U, layer.V, None,
                            M=M, K=K, group_k=512, max_slab_bytes=layer.max_slab_bytes,
                            scales_transposed=True, x_already_rotated=False,
                            variant=v, mode=m, split_k=sk, lut_is_precomputed=True,
                        ),
                        l2_flush_buf=l2_flush_buf, warmup=3, iters=25, flush_l2=True,
                    )
                    print(
                        f"    {v:<11} {mode_name:<6} sk={sk}: pure_cold={cold_pure:5.1f}us pure_warm={warm_pure:5.1f}us "
                        f"full_R{rank}_cold={cold_full:5.1f}us (FP16/full={fp16_cold/cold_full:.2f}x, FP16/pure={fp16_cold/cold_pure:.2f}x)",
                        flush=True,
                    )
        del W_fp16, layer, scales_t, luts
        torch.cuda.empty_cache()
    return report


# Modal GPU Runner (Reuses modal_infra's cached cuda_image_base & SpendTracker)

try:
    import modal
    from modal_infra.modal_app import (
        SPEND_LOG_PATH,
        VOL_PATH,
        VOLUME,
        SpendTracker,
        cuda_image_base,
        read_spend_log,
    )

    _MODAL_AVAILABLE = True
except Exception:
    _MODAL_AVAILABLE = False

if _MODAL_AVAILABLE:
    bench_app = modal.App("entrolut-gate2-bench")
    # Mount full local dirs so.cu and.cpp files in entrolut/kernels/csrc/ are ALWAYS included
    bench_image = (
        cuda_image_base.env(
            {
                "PYTHONPATH": "/root",
                "ENTROLUT_BUILD_DIR": "/vol/cuda_build_cache",
            }
        )
        .add_local_dir(os.path.join(_REPO_ROOT, "entrolut"), remote_path="/root/entrolut")
        .add_local_dir(os.path.join(_REPO_ROOT, "modal_infra"), remote_path="/root/modal_infra")
        .add_local_dir(os.path.join(_REPO_ROOT, "tests"), remote_path="/root/tests")
    )

    def _run_modal_bench_body(
        gpu_name: str,
        dtype: str,
        batches_csv: str,
        p0: float,
        rank: int,
        group_k: int,
        run_pytest: bool,
        sweep_configs: bool,
        iters: int,
        v2: bool = False,
        uv_dtype: str = "int8",
        rle_mode: str = "ctz",
    ) -> dict[str, Any]:
        batches = tuple(int(x.strip()) for x in batches_csv.split(",") if x.strip())
        # Separate build cache dir per GPU architecture to avoid cross-SM conflicts
        import torch
        cap = torch.cuda.get_device_capability()
        os.environ["ENTROLUT_BUILD_DIR"] = f"/vol/cuda_build_cache/sm{cap[0]}{cap[1]}"
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"
        os.environ["ENTROLUT_PTXAS_V"] = "1"

        tag = "v2_bench" if v2 else "gate2_bench"
        with SpendTracker(
            task=f"{tag}_{gpu_name}_{dtype}",
            gpu=gpu_name,
            cpu=8.0,
            memory_gb=32.0,
            commit_volume=VOLUME,
        ) as tracker:
            if v2:
                res = run_benchmark_suite_v2(
                    dtype_str=dtype,
                    batches=batches,
                    p0=p0,
                    rank=rank,
                    group_k=group_k,
                    uv_dtype=uv_dtype,
                    rle_mode=rle_mode,
                    run_pytest=run_pytest,
                    sweep_configs=sweep_configs,
                    iters=iters,
                )
            else:
                res = run_benchmark_suite(
                    dtype_str=dtype,
                    batches=batches,
                    p0=p0,
                    rank=rank,
                    group_k=group_k,
                    run_pytest=run_pytest,
                    sweep_configs=sweep_configs,
                    iters=iters,
                )
            out_path = Path(VOL_PATH) / f"{tag}_{gpu_name.lower()}_{dtype}.json"
            out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
            VOLUME.commit()

        res["spend"] = tracker.record
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        res["cumulative_usd"] = total_usd
        return res

    @bench_app.function(
        image=bench_image,
        gpu="A100-80GB",
        cpu=8.0,
        memory=32768,
        timeout=480,
        volumes={VOL_PATH: VOLUME},
    )
    def run_bench_a100(
        dtype: str = "fp16",
        batches_csv: str = "1,4",
        p0: float = 0.76,
        rank: int = 16,
        group_k: int = 512,
        run_pytest: bool = True,
        sweep_configs: bool = True,
        iters: int = 40,
        v2: bool = False,
        uv_dtype: str = "int8",
        rle_mode: str = "ctz",
    ) -> dict[str, Any]:
        return _run_modal_bench_body(
            "A100-80GB", dtype, batches_csv, p0, rank, group_k, run_pytest, sweep_configs, iters, v2, uv_dtype, rle_mode
        )

    @bench_app.function(
        image=bench_image,
        gpu="L40S",
        cpu=8.0,
        memory=32768,
        timeout=480,
        volumes={VOL_PATH: VOLUME},
    )
    def run_bench_l40s(
        dtype: str = "fp16",
        batches_csv: str = "1,4",
        p0: float = 0.76,
        rank: int = 16,
        group_k: int = 512,
        run_pytest: bool = True,
        sweep_configs: bool = True,
        iters: int = 40,
        v2: bool = False,
        uv_dtype: str = "int8",
        rle_mode: str = "ctz",
    ) -> dict[str, Any]:
        return _run_modal_bench_body(
            "L40S", dtype, batches_csv, p0, rank, group_k, run_pytest, sweep_configs, iters, v2, uv_dtype, rle_mode
        )

    @bench_app.function(
        image=bench_image,
        gpu="H100",
        cpu=8.0,
        memory=32768,
        timeout=480,
        volumes={VOL_PATH: VOLUME},
    )
    def run_bench_h100(
        dtype: str = "fp16",
        batches_csv: str = "1,4",
        p0: float = 0.76,
        rank: int = 16,
        group_k: int = 512,
        run_pytest: bool = True,
        sweep_configs: bool = True,
        iters: int = 40,
        v2: bool = False,
        uv_dtype: str = "int8",
        rle_mode: str = "ctz",
    ) -> dict[str, Any]:
        return _run_modal_bench_body(
            "H100", dtype, batches_csv, p0, rank, group_k, run_pytest, sweep_configs, iters, v2, uv_dtype, rle_mode
        )

    @bench_app.function(
        image=bench_image,
        gpu="A100-80GB",
        cpu=8.0,
        memory=32768,
        timeout=300,
        volumes={VOL_PATH: VOLUME},
    )
    def run_diag_a100(p0: float = 0.78, rank: int = 32, dtype: str = "fp16") -> dict[str, Any]:
        import torch
        cap = torch.cuda.get_device_capability()
        os.environ["ENTROLUT_BUILD_DIR"] = f"/vol/cuda_build_cache/sm{cap[0]}{cap[1]}"
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"
        with SpendTracker(
            task=f"gate2_diag_A100-80GB_{dtype}",
            gpu="A100-80GB",
            cpu=8.0,
            memory_gb=32.0,
            commit_volume=VOLUME,
        ) as tracker:
            res = run_diagnostic_profile(p0=p0, rank=rank, dtype_str=dtype)
        return {"spend": tracker.record, "res": res}

    @bench_app.local_entrypoint()
    def modal_main(
        gpu: str = "A100-80GB",
        dtype: str = "fp16",
        batches: str = "1,4",
        p0: float = 0.76,
        rank: int = 16,
        group_k: int = 512,
        run_pytest: bool = True,
        sweep: bool = True,
        iters: int = 40,
        diag: bool = False,
        v2: bool = False,
        uv_dtype: str = "int8",
        rle_mode: str = "ctz",
    ) -> None:
        if diag:
            res = run_diag_a100.remote(p0=p0, rank=rank, dtype=dtype)
            print(json.dumps(res.get("spend"), indent=2))
            return
        if v2 and group_k == 512:
            group_k = 1024
        gpu_u = gpu.strip().upper()
        if gpu_u in ("A100-80GB", "A100"):
            res = run_bench_a100.remote(dtype, batches, p0, rank, group_k, run_pytest, sweep, iters, v2, uv_dtype, rle_mode)
        elif gpu_u == "L40S":
            res = run_bench_l40s.remote(dtype, batches, p0, rank, group_k, run_pytest, sweep, iters, v2, uv_dtype, rle_mode)
        elif gpu_u == "H100":
            res = run_bench_h100.remote(dtype, batches, p0, rank, group_k, run_pytest, sweep, iters, v2, uv_dtype, rle_mode)
        else:
            raise ValueError(f"Unsupported gpu={gpu!r}. Use A100-80GB | L40S | H100")

        print("\n=== MODAL RUN COMPLETE ===", flush=True)
        print(json.dumps({"spend": res.get("spend"), "cumulative_usd": res.get("cumulative_usd")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="EntroLUT Gate 2 CUDA GEMV Benchmark")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--batches", default="1,4")
    parser.add_argument("--p0", type=float, default=0.76)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--group-k", type=int, default=512)
    parser.add_argument("--no-pytest", action="store_true")
    parser.add_argument("--no-sweep", action="store_true")
    parser.add_argument("--iters", type=int, default=40)
    args = parser.parse_args()

    batches = tuple(int(x.strip()) for x in args.batches.split(",") if x.strip())
    run_benchmark_suite(
        dtype_str=args.dtype,
        batches=batches,
        p0=args.p0,
        rank=args.rank,
        group_k=args.group_k,
        run_pytest=not args.no_pytest,
        sweep_configs=not args.no_sweep,
        iters=args.iters,
    )


if __name__ == "__main__":
    main()
