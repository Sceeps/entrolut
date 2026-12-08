# EntroLUT

EntroLUT is a sub-1-bit post-training compression format (`.elut`) and fused CUDA GEMV inference engine for large language models.

Pre-converted `Qwen/Qwen3.8-27B` checkpoint (`0.8355 BPW`, `2.37 GiB`): https://huggingface.co/vikzzY2K/Qwen3.8-27B-EntroLUT

![EntroLUT Benchmarks on Qwen3.8-27B](docs/benchmarks.png)

Tested end-to-end on `Qwen/Qwen3.8-27B` (64 layers, 24.33B linear parameters, 51 GiB in BF16):
- Weight size: `2.366 GiB` at `0.8355` effective bits per weight (19.15x smaller than BF16, counting every metadata buffer, scale, offset, lookup table, and INT8 SVD factor).
- Serving memory: `5.96-6.12 GiB` active VRAM including compressed `lm_head`, MTP weights, KV cache, and 48 Gated DeltaNet recurrent states. The original BF16 model does not fit on a 48 GB L40S or 24 GB RTX 4090.
- Kernel speed on NVIDIA L40S (cold L2, 128 MiB flush): up to `7.65x` faster than cuBLAS BF16 and `4.90x` faster than W4A16 Triton INT4. All 400 linear layers run in `10.34 ms` at `B=1` and `15.48 ms` at `B=5` (single weight read).
- End-to-end decode on L40S: `69.73 tok/s` unspeculated (`B=1`, CUDA Graph) and `212.62 tok/s` peak (`199.2 tok/s` mean) with native MTP (`k=4`) and n-gram speculation, matching greedy target tokens `27/27` on L40S and `24/24` on H100.

## Format and Kernel Overview

`.elut` is a hardware-agnostic, little-endian, 16-byte-aligned binary layout. Runtime decode tables are derived on load from a single 2 KB canonical `dec_lut[1024]`, keeping the stored artifact independent of any specific GPU architecture.

```
Offline (.elut packer)                            Online (single-launch CUDA GEMV, B=1..5)
----------------------                            ----------------------------------------
W [M, K]                                          x [B, K] (BF16/FP16)
  |                                                 |
  +-> Block FWHT (H_256)                            +-> In-CTA FWHT_256 + quant -> SMEM qx
  +-> Full-H Cholesky SVD + Block-128 GPTQ          +-> Concurrent V CTAs: tmp = v_scale * (V @ x_rot)
  |     W_rot ~= alpha * T + U_int8 @ V_int8        +-> Cooperative cp.async 128-bit slab load (32x1024)
  +-> 4-trit grouping (81 symbols) +                +-> Branchless 10-bit peek -> shifted-ternary __dp4a
  |     Package-Merge canonical Huffman (L_max=10)  |     (decoded in registers, no dense materialization)
  +-> 16B-aligned slab-interleaved .elut            +-> INT8 U epilogue + scales -> y [B, M]
```

## Benchmarks (`Qwen/Qwen3.8-27B`)

### Cold-L2 Kernel Latency on NVIDIA L40S (SM 8.9, 864 GB/s)

All timings use 128 MiB L2 flushes and CUDA Graphs on real converted `Qwen/Qwen3.8-27B` layers (`0.8355` effective BPW). The CUDA test suite passes `633/633` checks across SM 8.0 (A100), SM 8.9 (L40S), and SM 9.0 (H100).

| Layer shape | Count | Batch | cuBLAS BF16 | W4A16 Triton | EntroLUT (`0.835 BPW`) | vs BF16 | vs W4A16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `17408x5120` (`mlp.gate_proj`/`up_proj`) | 128 | `B=1` | `243.7 us` | `99.3 us` | `31.7 us` (L32, `0.77 BPW`) | `7.65x` | `3.13x` |
| `17408x5120` (`mlp.gate_proj`/`up_proj`) | 128 | `B=5` | `250.9 us` | `228.5 us` | `48.1 us` | `5.19x` | `4.75x` |
| `5120x17408` (`mlp.down_proj`) | 64 | `B=1` | `244.7 us` | `99.3 us` | `32.8 us` (L32, `0.85 BPW`) | `7.47x` | `3.03x` |
| `5120x17408` (`mlp.down_proj`) | 64 | `B=5` | `251.9 us` | `235.7 us` | `48.1 us` | `5.26x` | `4.90x` |
| Sum of all 400 linear layers (24.33B) | 400 | `B=1` | `67.03 ms` | `27.28 ms` | `10.34-10.66 ms` | `6.48x` | `2.64x` |
| Sum of all 400 linear layers (24.33B) | 400 | `B=4` | `69.55 ms` | `53.56 ms` | `13.96 ms` | `4.98x` | `3.84x` |
| Sum of all 400 linear layers (24.33B) | 400 | `B=5` | `69.52 ms` | `63.24 ms` | `15.48 ms` (`3.10 ms/tok`) | `4.49x` | `4.09x` |

### End-to-End Serving and Quality

BF16 `Qwen/Qwen3.8-27B` (50.96 GiB) runs on A100-80GB because it OOMs on L40S (48 GB).

| Configuration | Effective BPW | Linear weights | Active VRAM | Decode `B=1` | Peak spec (`MTP k=4, B=5`) | WikiText-2 PPL (`32x512`) | Exact greedy match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 baseline (A100-80GB) | `16.000` | `45.31 GiB` | `50.96 GiB` | `11.44 tok/s` | - | `7.0243` (GSM8K `85%`) | ref |
| INT4 NF4 (`bitsandbytes`, A100) | `~4.50` | `~14.2 GiB` | `16.72 GiB` | `9.99 tok/s` | - | `7.2017` (GSM8K `75%`) | - |
| EntroLUT (`slab=512`, pre-distill, L40S) | `1.2313` | `3.487 GiB` | `7.24 GiB` | `51.46 tok/s` | `169.30 tok/s` | `163.5` | `18/18` |
| EntroLUT (`slab=1024`, pre-distill, L40S) | `0.8355` | `2.366 GiB` | `5.96 GiB` | `70.03 tok/s` | `191.34 tok/s` | `~936` | `18/18` |
| EntroLUT (`0.8355 BPW`, distilled 1.1M tok, L40S) | `0.8355` | `2.366 GiB` | `6.12 GiB` | `69.73 tok/s` | `212.62 tok/s` (`199.2` mean) | `23.2149` | `27/27` |
| EntroLUT (`0.8355 BPW`, distilled 1.1M tok, H100) | `0.8355` | `2.366 GiB` | `6.21 GiB` | `69.71 tok/s` | `166.04 tok/s` (`141.6` pure MTP) | `23.2149` | `24/24` |

## Technical Notes from Experiments

1. **Decode latency flips from memory-bound to instruction-latency-bound (L40S matches H100).**
   At `0.8355 BPW` (`2.366 GiB`), reading all 400 linear layers over H100 HBM3 (`3,350 GB/s`) takes `0.71 ms`. Single-stream decode (`B=1`) is dominated by the serial Huffman `LDS+SHF` dependency chain (`~10.7 ms`). Because L40S runs at higher boost clocks (`2.52 GHz`, `142 SMs`, `$1.95/hr` on Modal) than H100 (`1.98 GHz`, `132 SMs`, `$3.95/hr`), both cards produce the same `B=1` speed (`69.73` vs `69.71 tok/s`), giving L40S `2x` more tokens per dollar. Getting past `300 tok/s` on L40S and `500 tok/s` on H100 requires 2-way or 4-way ILP multi-stream Huffman decoding.

2. **Block Hadamard rotation moves activation outliers off the Hessian diagonal.**
   Block `H_256` mixes channel spikes into off-diagonal eigenvectors of `H_rot = E[x_rot^T x_rot]`. Diagonal Hessian weighting collapses on sensitive projections (`L3.self_attn.v_proj` drops to `-0.16 dB`). Full-Hessian Cholesky SVD paired with Block-128 GPTQ lifts held-out validation activation SQNR by `+4.17 dB` (`L3.v_proj`: `-0.16 dB` to `+9.31 dB`) at the same BPW.

3. **Implicit `ctz` zero-skip vs lockstep DP4A on real weights.**
   Fusing up to 10 consecutive 1-bit zero-quads (40 zero weights) into one lookup in the 2 KB runtime LUT saves `0.041 BPW` over explicit RLE and skips `35-38%` of loop iterations on i.i.d. synthetic tensors. On real FullH-GPTQ slabs, warp-tail stragglers erase the loop-skip gain, so lockstep shifted-ternary DP4A is `1-8 us` faster on every real layer.

4. **Per-row `U` + per-rank `V` INT8 SVD matches FP16.**
   On held-out validation activations, INT8 SVD gives `11.151 dB` vs `11.154 dB` for FP16 (`-0.003 dB`) and `11.135 dB` for FP8, while cutting rank-32 SVD storage in half (`0.074 BPW`) and mapping directly to CUDA `__dp4a` and ARM NEON `sdot`.

5. **Current quality limit at `0.8355 BPW` and block PV-tuning ablation.**
   In-format distillation of `U`, `V`, `scales`, and 1D RMSNorms (no bitstream edits, `+0.000 BPW`, peak `19.1 GiB` VRAM on A100) reduced 64-layer WikiText-2 PPL from `936` to `23.21` using `1.1M` training tokens (`~$2.45` compute). At `PPL 23.21` with frozen `86.6%`-zero ternary weights, syntax and basic arithmetic recover, while multi-step reasoning stays low (`GSM8K 1/20`, `ARC-C 9/50`).
   An 8-layer streaming block PV-tuning ablation flipped `~750M` discrete ternary weights at `lr_w=1.5e-2`. Every 8-layer block improved in local hidden-state SQNR (`+0.79` to `+5.44 dB`), and pre-polish 8-chunk PPL started at `281.2` (vs `936.3` for GPTQ), but local L2 updates shifted deep recurrent DeltaNet blocks (`L48-L63`, `cos=0.575`) off the global logit-KL manifold, so 100 steps of end-to-end KL polish only reached `47.20` (vs `33.21` for frozen-`T` distillation on the same 8-chunk probe). Reaching `< 8.5 PPL` at `<= 0.85 BPW` will need 5-level quinary weights `{-2,-1,0,+1,+2}`, asymmetric bit allocation (more bits for DeltaNet `linear_attn`, fewer for MLPs), and gentle end-to-end KL PV-tuning over 30-50M tokens.

## Repository Layout

```
entrolut/
├── cli.py                     # CLI: entrolut info | convert | bench
├── quant/                     # Quantization, FWHT, Huffman packing, .elut format
│   ├── hadamard.py            # Normalized Sylvester H_256 FWHT
│   ├── ternarize.py           # Full-Hessian Cholesky SVD + Block-128 GPTQ + INT8 SVD STE
│   ├── huffman.py             # Package-Merge L_max=10 + implicit ctz + slab packer
│   ├── format.py              # .elut serializer and effective BPW accounting
│   ├── auxiliary.py           # Unified .elut bundle (W4A16/W8A16 lm_head + mtp.*)
│   ├── reference.py           # CPU reference decoder and matvec
│   └── sweep.py               # Quantization hyperparameter sweep and ablations
├── kernels/                   # Fused CUDA GEMV kernels and EntroLUTLinear
│   ├── csrc/entrolut_gemv.cu       # slab_k=512 kernels (ActLUT, PRMT+HFMA2, DP4A)
│   ├── csrc/entrolut_gemv_fused.cu # Single-launch fused slab_k=1024 Super-LUT + DP4A + B=1..5
│   ├── csrc/bindings.cpp           # PyTorch C++/CUDA bindings and CUDAGraph-safe counters
│   ├── ops.py                      # Content-hashed cached .so loader and kernel dispatch
│   ├── linear.py                   # Drop-in EntroLUTLinear(nn.Module)
│   └── bench_gemv.py               # Cold-L2 microbenchmark harness
├── distill/                   # In-format distillation and block PV-tuning
│   ├── teacher_cache.py       # Train-only top-K BF16 teacher logit cacher
│   ├── trainable_elut.py      # Fused 1-pass Triton 2-bit unpack + custom autograd
│   ├── train_distill.py       # KL+CE trainer over frozen bitstreams (+0.000 BPW)
│   └── pv_block_tune.py       # 8-layer streaming block PV-tuning (STE ternary flips)
└── runtime/                   # CUDAGraph + fla DeltaNet + native MTP serving runtime
    ├── fast_qwen35.py         # Static hybrid cache, ping-pong rollback, CUDAGraph B=1..5
    ├── mtp_spec.py            # Lossless greedy native MTP + n-gram speculative decoding
    ├── fast_lm_head.py        # Tensor-Core Triton W4A16 (667 GB/s L40S) and FP8 lm_head
    └── benchmark.py           # End-to-end L40S / H100 / B200 benchmark runner
modal_infra/                   # Modal jobs, sharded loader, Hessian collector, eval harness
tests/                         # 95 CPU unit tests + 628 CUDA tests
```

## Quickstart

```bash
pip install -e .

# Inspect effective BPW of an .elut file or checkpoint directory
entrolut info /path/to/elut_dir

# Convert a local HuggingFace safetensors directory to .elut
entrolut convert /path/to/hf_model -o ./out_elut --p0 0.86 --rank 32

# Run a cold-L2 CUDA GEMV benchmark against cuBLAS BF16
entrolut bench -m 17408 -k 5120 -b 1

# Run CPU unit tests
pytest tests/
```

## Next Steps

- Quality at `<= 0.85 BPW`: 5-level quinary quantization `{-2,-1,0,+1,+2}`, asymmetric bit allocation (`linear_attn` at ~1.30 BPW, MLP at ~0.65 BPW, total `<= 0.85 BPW`), and 30-50M token end-to-end KL PV-tuning.
- Decode speed: 2-way and 4-way ILP multi-stream Huffman decoding to halve the `10.7 ms` serial decode latency (`300+ tok/s` on L40S, `500+ tok/s` on H100/B200).
- CPU / mobile backend: standalone C++ ARM NEON (`vqtbl1q_u8` + `sdot`) runtime reading the same `.elut` artifact.

## License

Apache-2.0
