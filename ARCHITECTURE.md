# EntroLUT Architecture Specification

This document defines the binary `.elut` layout, quantization math, CUDA kernel contracts, and module boundaries.

## 1. Weight Representation

Every compressed linear layer `W [M, K]` (`M % 32 == 0`, `K % slab_k == 0`) is rotated offline with a normalized block-256 Sylvester Walsh-Hadamard transform `H_256` (`H_256 == H_256^T`, `H_256 @ H_256 == I`):

```
W_rot = W @ blkdiag(H_256)
W_rot ~= diag_group(scales) * T + U @ V
```

- `T in {-1, 0, +1}^{M x K}`: sparse ternary matrix (`p0 ~= 0.85-0.88` zeros), computed via Full-Hessian Cholesky SVD and Block-128 GPTQ error feedback.
- `scales`: `float16[M, K // group_k]` per-group scaling factors (`group_k = 1024` default, `512` optional).
- `U [M, R]`, `V [R, K]`: low-rank residual (`R = 32` default), stored as symmetric INT8 (`u_scale: float16[M]` per-row, `v_scale: float16[R]` per-rank) or FP16.

Online matvec for input `x [B, K]`:
1. `x_rot = FWHT_256(x)`
2. `y = x_rot @ (diag_group(scales) * T)^T + (x_rot @ V^T) @ U^T (+ bias)`

## 2. Binary `.elut` Layout

`.elut` files are stored in `safetensors` containers with JSON header metadata, little-endian tensors, and 16-byte slab alignment so the same file can be memory-mapped on CUDA, x86 AVX2, or ARM NEON.

### Symbol Encoding and Codebook
- Every 4 consecutive ternary weights `(t0, t1, t2, t3)` map to one symbol in `0..80`:
  `d(0) = 0`, `d(+1) = 1`, `d(-1) = 2`, `sym = d0 + 3*d1 + 9*d2 + 27*d3`.
- Code lengths are computed with exact Package-Merge limited to `L_max = 10` bits, assigned canonically, and bit-reversed to LSB-first order for single-shift decoding.
- `dec_lut`: `uint16[1024]`, entry format `(code_len << 7) | sym_id`.
- Runtime backends derive their own fast lookup tables (e.g., 4 KB 32-bit shifted-ternary DP4A Super-LUT on CUDA, or 16-byte `vqtbl1q_u8` tables on ARM NEON) at load time from `dec_lut`.

### Slab-Interleaved Bitstream
- Matrices are tiled into row tiles of `WARP_M = 32` rows and column slabs of `SLAB_K = 1024` (256 quads; `512` / 128 quads also supported).
- Inside each slab, the 32 row streams are concatenated with 1-byte thread alignment, followed by trailing zero guard bytes (`16` for `slab_k=1024`, `8` for `slab_k=512`) and rounded to a 16-byte boundary so GPU warps fetch whole slabs with coalesced 128-bit `cp.async` loads.

### Tensor Inventory per Layer

| Tensor | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `bitstream_data` | `[N_bytes]` | `uint8` | Concatenated 16B-aligned compressed slabs |
| `slab_offsets` | `[M//32, K//SLAB_K + 1]` | `uint32` | 16B-aligned byte offset of each slab |
| `thread_byte_offsets` | `[M//32, K//SLAB_K, 32]` | `uint16` | Byte offset of each lane stream inside its slab |
| `dec_lut` | `[1024]` | `uint16` | Canonical 10-bit LSB-first decode table |
| `scales` | `[M, K//group_k]` | `float16` | Per-group ternary scales |
| `U` | `[M, R]` | `int8` or `float16` | Left low-rank factor |
| `V` | `[R, K]` | `int8` or `float16` | Right low-rank factor |
| `u_scale` (if INT8/FP8) | `[M]` | `float16` | Per-row dequant scale for `U` |
| `v_scale` (if INT8/FP8) | `[R]` | `float16` | Per-rank dequant scale for `V` |

### Effective BPW Accounting

`audit_effective_bpw` sums the byte size of every tensor in the table above (bitstream, slab offsets, thread offsets, `dec_lut`, `scales`, `U`, `V`, `u_scale`, `v_scale`) and divides `total_bytes * 8` by `M * K`.

### Auxiliary Weights Bundle
`entrolut/quant/auxiliary.py` supports bundling `lm_head` (canonical row-major `W4A16` `uint8[M, K//2]` + `float16[M, K//g]` or `W8A16`), `mtp.*` layers, and 1D RMSNorm overrides (`norms.safetensors`) in the same `safetensors` container convention.

## 3. CUDA GEMV Execution (`entrolut/kernels/`)

For `B = 1..5` (covering single-token decode and speculative verification up to `k=4`), `entrolut_gemv_fused.cu` executes in a single kernel launch:
1. Lower `blockIdx.x` CTAs compute `v_out = v_scale * (V @ x_rot)` concurrently and signal completion via self-resetting atomic counters.
2. GEMV CTAs (`4` warps, `128` threads) issue `cp.async` slab fetches into shared memory while running in-CTA `FWHT_256` and per-slab activation quantization directly into SMEM `qx`.
3. Each warp decodes 32 rows from SMEM using 10-bit peeks into the 4 KB `uint32` LUT and accumulates via shifted-ternary `__dp4a` with zero floating-point multiplies in the inner loop.
4. Atomic split-K reduction merges partial sums, applies `scales`, adds the `U @ v_out` epilogue and optional bias, and resets its own tile counters (compatible with CUDA Graph capture and replay).

For prefill (`B > 8`), `EntroLUTLinear` runs CUDA `FWHT_256`, transiently decompresses the layer on GPU, and calls cuBLAS GEMM.

## 4. In-Format Distillation (`entrolut/distill/`)

`TrainableEntroLUTLinear` keeps the compressed bitstream frozen on disk (`+0.000 BPW`) and optimizes only `U`, `V` (with INT8/FP8 STE), `scales`, and 1D RMSNorms. During training, frozen ternary weights are held in compact 2-bit packed form (`uint8[M, K//4]`) and unpacked transiently inside a fused 1-pass Triton forward/backward kernel so a full 27B model trains in under `20 GiB` VRAM on a single 80 GB GPU.

`pv_block_tune.py` extends this with streaming 8-layer block PV-tuning using continuous shadow weights `W_u` (STE) and `AdamW8bit`, repacking updated ternary weights back into `.elut` with midpoint-quantile sparsity locking.

## 5. Serving Runtime (`entrolut/runtime/`)

`FastQwen35Runner` and `NativeMTPDecoder` execute `Qwen3_5ForCausalLM` with:
- Static preallocated KV caches (16 full-attention layers) and double-buffered ping-pong Gated DeltaNet recurrent/conv states (48 linear-attention layers) for zero-copy rollback on partial speculative accept.
- CUDA Graphs captured for `B=1` decode, `B=2..5` verify, and `a=1..4` DeltaNet rollback replay under a shared memory pool.
- Fused `flash-linear-attention` Gated Delta Rule and Triton micro-kernels (zero-centered RMSNorm, 4-tap causal conv1d, partial RoPE, SwiGLU).
- Tensor-Core Triton `W4A16` (`group_size=64`) or `FP8` `lm_head`, paired with `Qwen/Qwen3.8-27B`'s built-in `mtp.layers.0` head for exact greedy speculative decoding.
