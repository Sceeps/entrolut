// EntroLUT CUDA GEMV kernels (slab_k=512: ActLUT, direct PRMT+HFMA2, shifted-ternary DP4A).
// Targets SM 8.0 (A100), SM 8.9 (L40S), SM 9.0 (H100).

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <algorithm>

namespace entrolut {

constexpr int WARP_SIZE = 32;
constexpr int WARP_M = 32;
constexpr int SLAB_K = 512;
constexpr int QUADS_PER_SLAB = 128;
constexpr int H_BLOCK = 256;
constexpr int R_CHUNK = 32;

// Scalar Conversion & Vectorized Load/Store Helpers

template <typename T>
__device__ __forceinline__ float to_float(T x);

template <>
__device__ __forceinline__ float to_float<__half>(__half x) { return __half2float(x); }

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_float(float x);

template <>
__device__ __forceinline__ __half from_float<__half>(float x) { return __float2half_rn(x); }

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

template <typename T>
__device__ __forceinline__ void load_4_floats(const T* ptr, float& f0, float& f1, float& f2, float& f3);

template <>
__device__ __forceinline__ void load_4_floats<__half>(const __half* ptr, float& f0, float& f1, float& f2, float& f3) {
    uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 p23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    f0 = p01.x; f1 = p01.y; f2 = p23.x; f3 = p23.y;
}

template <>
__device__ __forceinline__ void load_4_floats<__nv_bfloat16>(const __nv_bfloat16* ptr, float& f0, float& f1, float& f2, float& f3) {
    uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    f0 = p01.x; f1 = p01.y; f2 = p23.x; f3 = p23.y;
}

template <typename T>
__device__ __forceinline__ void load_1quad_h2(const T* ptr, __half2& q01, __half2& q23);

template <>
__device__ __forceinline__ void load_1quad_h2<__half>(const __half* ptr, __half2& q01, __half2& q23) {
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
    q01 = *reinterpret_cast<const __half2*>(&raw.x);
    q23 = *reinterpret_cast<const __half2*>(&raw.y);
}

template <>
__device__ __forceinline__ void load_1quad_h2<__nv_bfloat16>(const __nv_bfloat16* ptr, __half2& q01, __half2& q23) {
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
    q01 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x)));
    q23 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y)));
}

template <typename T>
__device__ __forceinline__ void load_2quads_h2(
    const T* ptr,
    __half2& q0_01, __half2& q0_23,
    __half2& q1_01, __half2& q1_23
);

template <>
__device__ __forceinline__ void load_2quads_h2<__half>(
    const __half* ptr,
    __half2& q0_01, __half2& q0_23,
    __half2& q1_01, __half2& q1_23
) {
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    q0_01 = *reinterpret_cast<const __half2*>(&raw.x);
    q0_23 = *reinterpret_cast<const __half2*>(&raw.y);
    q1_01 = *reinterpret_cast<const __half2*>(&raw.z);
    q1_23 = *reinterpret_cast<const __half2*>(&raw.w);
}

template <>
__device__ __forceinline__ void load_2quads_h2<__nv_bfloat16>(
    const __nv_bfloat16* ptr,
    __half2& q0_01, __half2& q0_23,
    __half2& q1_01, __half2& q1_23
) {
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    q0_01 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x)));
    q0_23 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y)));
    q1_01 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z)));
    q1_23 = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w)));
}

template <typename T>
__device__ __forceinline__ void load_8_floats(const T* ptr, float v[8]);

template <>
__device__ __forceinline__ void load_8_floats<__half>(const __half* ptr, float v[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
}

template <>
__device__ __forceinline__ void load_8_floats<__nv_bfloat16>(const __nv_bfloat16* ptr, float v[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
}

template <typename T>
__device__ __forceinline__ void store_8_floats(T* ptr, const float v[8]);

template <>
__device__ __forceinline__ void store_8_floats<__half>(__half* ptr, const float v[8]) {
    uint4 out;
    __half2 p0 = __floats2half2_rn(v[0], v[1]);
    __half2 p1 = __floats2half2_rn(v[2], v[3]);
    __half2 p2 = __floats2half2_rn(v[4], v[5]);
    __half2 p3 = __floats2half2_rn(v[6], v[7]);
    out.x = *reinterpret_cast<const uint32_t*>(&p0);
    out.y = *reinterpret_cast<const uint32_t*>(&p1);
    out.z = *reinterpret_cast<const uint32_t*>(&p2);
    out.w = *reinterpret_cast<const uint32_t*>(&p3);
    *reinterpret_cast<uint4*>(ptr) = out;
}

template <>
__device__ __forceinline__ void store_8_floats<__nv_bfloat16>(__nv_bfloat16* ptr, const float v[8]) {
    uint4 out;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
    __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
    out.x = *reinterpret_cast<const uint32_t*>(&p0);
    out.y = *reinterpret_cast<const uint32_t*>(&p1);
    out.z = *reinterpret_cast<const uint32_t*>(&p2);
    out.w = *reinterpret_cast<const uint32_t*>(&p3);
    *reinterpret_cast<uint4*>(ptr) = out;
}

template <typename T>
__device__ __forceinline__ void store_4_floats(T* ptr, float f0, float f1, float f2, float f3);

template <>
__device__ __forceinline__ void store_4_floats<__half>(__half* ptr, float f0, float f1, float f2, float f3) {
    uint2 out;
    __half2 p0 = __floats2half2_rn(f0, f1);
    __half2 p1 = __floats2half2_rn(f2, f3);
    out.x = *reinterpret_cast<const uint32_t*>(&p0);
    out.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(ptr) = out;
}

template <>
__device__ __forceinline__ void store_4_floats<__nv_bfloat16>(__nv_bfloat16* ptr, float f0, float f1, float f2, float f3) {
    uint2 out;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(f0, f1);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(f2, f3);
    out.x = *reinterpret_cast<const uint32_t*>(&p0);
    out.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(ptr) = out;
}

// Batch Vector Container for SMEM ActLUT Variants (0, 2, 3)

template <int BATCH>
struct BatchVec;

template <>
struct alignas(4) BatchVec<1> {
    float v[1];
    __device__ __forceinline__ void set(int b, float x) { v[0] = x; }
    __device__ __forceinline__ void add_to(float acc[1]) const { acc[0] += v[0]; }
    __device__ __forceinline__ void fma_sign_to(float sign, float acc[1]) const { acc[0] = fmaf(sign, v[0], acc[0]); }
};

template <>
struct alignas(8) BatchVec<2> {
    float2 v;
    __device__ __forceinline__ void set(int b, float x) { if (b == 0) v.x = x; else v.y = x; }
    __device__ __forceinline__ void add_to(float acc[2]) const { acc[0] += v.x; acc[1] += v.y; }
    __device__ __forceinline__ void fma_sign_to(float sign, float acc[2]) const {
        acc[0] = fmaf(sign, v.x, acc[0]);
        acc[1] = fmaf(sign, v.y, acc[1]);
    }
};

template <>
struct alignas(16) BatchVec<3> {
    float4 v;
    __device__ __forceinline__ void set(int b, float x) {
        if (b == 0) v.x = x; else if (b == 1) v.y = x; else v.z = x;
    }
    __device__ __forceinline__ void add_to(float acc[3]) const { acc[0] += v.x; acc[1] += v.y; acc[2] += v.z; }
    __device__ __forceinline__ void fma_sign_to(float sign, float acc[3]) const {
        acc[0] = fmaf(sign, v.x, acc[0]);
        acc[1] = fmaf(sign, v.y, acc[1]);
        acc[2] = fmaf(sign, v.z, acc[2]);
    }
};

template <>
struct alignas(16) BatchVec<4> {
    float4 v;
    __device__ __forceinline__ void set(int b, float x) {
        if (b == 0) v.x = x; else if (b == 1) v.y = x; else if (b == 2) v.z = x; else v.w = x;
    }
    __device__ __forceinline__ void add_to(float acc[4]) const {
        acc[0] += v.x; acc[1] += v.y; acc[2] += v.z; acc[3] += v.w;
    }
    __device__ __forceinline__ void fma_sign_to(float sign, float acc[4]) const {
        acc[0] = fmaf(sign, v.x, acc[0]);
        acc[1] = fmaf(sign, v.y, acc[1]);
        acc[2] = fmaf(sign, v.z, acc[2]);
        acc[3] = fmaf(sign, v.w, acc[3]);
    }
};

// cp.async Helpers (SM 8.0+) & Slab Copy

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void issue_slab_copy(
    uint8_t* __restrict__ smem_dst,
    const uint8_t* __restrict__ gmem_src,
    uint32_t num_bytes,
    int lane
) {
    uint32_t num_vec = num_bytes >> 4;
    uint4* dst_vec = reinterpret_cast<uint4*>(smem_dst);
    const uint4* src_vec = reinterpret_cast<const uint4*>(gmem_src);
    for (uint32_t i = lane; i < num_vec; i += WARP_SIZE) {
        cp_async_16(dst_vec + i, src_vec + i);
    }
}

// Constant Trit Decode Tables

__device__ __constant__ uint8_t c_fold_sym[41] = {
    0, 1,
    3, 4, 5,
    9, 10, 11, 12, 13, 14, 15, 16, 17,
    27, 28, 29, 30, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 47, 48, 49, 50, 51, 52, 53
};

__device__ __forceinline__ float digit_to_trit(int d) {
    return (d == 0) ? 0.0f : ((d == 1) ? 1.0f : -1.0f);
}

__device__ __forceinline__ void sym_to_trits(int sym, float& t0, float& t1, float& t2, float& t3) {
    int d0 = sym % 3;
    int s1 = sym / 3;
    int d1 = s1 % 3;
    int s2 = s1 / 3;
    int d2 = s2 % 3;
    int d3 = s2 / 3;
    t0 = digit_to_trit(d0);
    t1 = digit_to_trit(d1);
    t2 = digit_to_trit(d2);
    t3 = digit_to_trit(d3);
}

// Fast Block-256 Sylvester FWHT + Fused DP4A Quant + Parallel V-Projection

__device__ __forceinline__ void fwht_256_warp_inplace(float v[8], int lane) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i + 2];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
        float a1 = v[i + 1], b1 = v[i + 3];
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float partner = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = fmaf(sign, v[i], partner);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

template <typename scalar_t>
__global__ void fwht_256_kernel(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ x_rot,
    int total_blocks_256
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= total_blocks_256) return;

    int base = warp_id * H_BLOCK + lane * 8;
    float v[8];
    load_8_floats(x + base, v);
    fwht_256_warp_inplace(v, lane);
    store_8_floats(x_rot + base, v);
}

template <typename scalar_t, int BATCH>
__global__ void __launch_bounds__(256, 4) fwht_and_vproj_atomic_kernel(
    const scalar_t* __restrict__ x,
    const __half* __restrict__ V,
    scalar_t* __restrict__ x_rot,
    float* __restrict__ v_out,
    int K,
    int R,
    bool x_already_rotated
) {
    __shared__ float smem_xrot[BATCH][H_BLOCK];

    const int kb = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = kb * H_BLOCK + lane * 8;

    if (warp_id < BATCH) {
        float xv[8];
        load_8_floats(x + warp_id * K + col_base, xv);
        if (!x_already_rotated) {
            fwht_256_warp_inplace(xv, lane);
            store_8_floats(x_rot + warp_id * K + col_base, xv);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) smem_xrot[warp_id][lane * 8 + i] = xv[i];
    }
    __syncthreads();

    for (int r = warp_id; r < R; r += 8) {
        float vr[8];
        load_8_floats(V + r * K + col_base, vr);
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum = fmaf(vr[i], smem_xrot[b][lane * 8 + i], sum);
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            if (lane == 0) atomicAdd(v_out + b * R + r, sum);
        }
    }
}

// L2-coherent bypass-L1 load for inter-CTA atomic-counter reductions (safe across CUDA Graph replays)
__device__ __forceinline__ float load_f32_cg(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
    return val;
}

// Per-slab metadata for shifted-ternary DP4A:
// x: scale_i15 (= amax / 16256.0f), y: q_slab_sum (as float), z: hi_slab_sum (as float), w: unused
// Layout of qx_i15: [BATCH, num_k_slabs, 128] of uint2{packed_hi, packed_lo}
// Layout of qx_i8 : [BATCH, num_k_slabs, 128] of uint32_t{packed_hi}
// Fuses FWHT_256 + DP4A quant (templated EXACT_15BIT: writes ONLY needed buffer)
// + parallel 4-way R-split V @ x_rot with atomic-counter reduction (ZERO cudaMemsetAsync)
template <typename scalar_t, int BATCH, bool EXACT_15BIT>
__global__ void __launch_bounds__(256, 4) fwht_quant_vproj_dp4a_kernel(
    const scalar_t* __restrict__ x,      // [BATCH, K]
    const __half* __restrict__ V,        // [R, K] or nullptr
    uint2* __restrict__ qx_i15,          // [BATCH, num_k_slabs, 128] or nullptr
    uint32_t* __restrict__ qx_i8,        // [BATCH, num_k_slabs, 128] or nullptr
    float4* __restrict__ slab_meta,      // [BATCH, num_k_slabs]
    float* __restrict__ v_part,          // [num_k_slabs, BATCH, R] or nullptr
    float* __restrict__ v_out,           // [BATCH, R] or nullptr
    uint32_t* __restrict__ v_counters,   // [v_split] persistent zeroed counters
    int K,
    int R,
    bool x_already_rotated
) {
    // Grid: (num_k_slabs, v_split), Block: 256 threads (8 warps)
    __shared__ float smem_xrot[BATCH][SLAB_K];
    __shared__ float smem_amax[BATCH][2];
    __shared__ int smem_sum[BATCH][4];
    __shared__ int s_is_last;

    const int ks = blockIdx.x;
    const int vy = blockIdx.y;
    const int num_k_slabs = gridDim.x;
    const int v_split = gridDim.y;
    const int tid = threadIdx.x;          // 0..255
    const int warp_id = tid >> 5;         // 0..7
    const int lane = tid & 31;            // 0..31
    const int slab_k_base = ks * SLAB_K;

    // Step 1: Parallel FWHT_256 across all 2*BATCH blocks (supports B=1..5 cleanly)
    for (int blk = warp_id; blk < 2 * BATCH; blk += 8) {
        int b = blk >> 1;
        int half_id = blk & 1;
        int col_base = slab_k_base + half_id * H_BLOCK + lane * 8;
        float xv[8];
        load_8_floats(x + b * K + col_base, xv);
        if (!x_already_rotated) {
            fwht_256_warp_inplace(xv, lane);
        }
        float local_max = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_xrot[b][half_id * H_BLOCK + lane * 8 + i] = xv[i];
            if (vy == 0) local_max = fmaxf(local_max, fabsf(xv[i]));
        }
        if (vy == 0) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
            }
            if (lane == 0) smem_amax[b][half_id] = local_max;
        }
    }
    __syncthreads();

    // Step 2: Only vy == 0 quantizes the 128 quads and writes slab_meta
    if (vy == 0) {
        if (tid < QUADS_PER_SLAB) {
            int q = tid;
            int w4 = warp_id; // 0..3
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float amax = fmaxf(smem_amax[b][0], smem_amax[b][1]);
                if constexpr (EXACT_15BIT) {
                    float inv_scale = (amax > 1e-12f) ? (16256.0f / amax) : 0.0f;
                    uint32_t p_hi = 0u, p_lo = 0u;
                    int qsum = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int qv = __float2int_rn(smem_xrot[b][q * 4 + i] * inv_scale);
                        qv = max(-16256, min(16256, qv));
                        int hi = (qv >= 0) ? ((qv + 64) >> 7) : -((-qv + 64) >> 7);
                        int lo = qv - (hi * 128);
                        qsum += qv;
                        p_hi |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(hi))) << (i * 8);
                        p_lo |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lo))) << (i * 8);
                    }
                    qx_i15[(b * num_k_slabs + ks) * QUADS_PER_SLAB + q] = make_uint2(p_hi, p_lo);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                    if (lane == 0) smem_sum[b][w4] = qsum;
                } else {
                    float inv_scale = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                    uint32_t p_hi = 0u;
                    int hisum = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int hi = __float2int_rn(smem_xrot[b][q * 4 + i] * inv_scale);
                        hi = max(-127, min(127, hi));
                        hisum += hi;
                        p_hi |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(hi))) << (i * 8);
                    }
                    qx_i8[(b * num_k_slabs + ks) * QUADS_PER_SLAB + q] = p_hi;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) hisum += __shfl_xor_sync(0xffffffffu, hisum, off);
                    if (lane == 0) smem_sum[b][w4] = hisum;
                }
            }
        }
        __syncthreads();

        if (tid < BATCH) {
            int b = tid;
            float amax = fmaxf(smem_amax[b][0], smem_amax[b][1]);
            int tot = smem_sum[b][0] + smem_sum[b][1] + smem_sum[b][2] + smem_sum[b][3];
            if constexpr (EXACT_15BIT) {
                float scale = (amax > 1e-12f) ? (amax / 16256.0f) : 0.0f;
                slab_meta[b * num_k_slabs + ks] = make_float4(scale, static_cast<float>(tot), 0.0f, 0.0f);
            } else {
                float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                slab_meta[b * num_k_slabs + ks] = make_float4(scale, 0.0f, static_cast<float>(tot), 0.0f);
            }
        }
    }

    // Step 3: Parallel V @ x_rot across v_split * num_k_slabs CTAs (zero cudaMemsetAsync)
    if (R > 0 && V != nullptr && v_out != nullptr) {
        const int r_stride = v_split * 8;
        for (int r = vy * 8 + warp_id; r < R; r += r_stride) {
            float vr0[8], vr1[8];
            load_8_floats(V + r * K + slab_k_base + lane * 8, vr0);
            load_8_floats(V + r * K + slab_k_base + H_BLOCK + lane * 8, vr1);
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sum = fmaf(vr0[i], smem_xrot[b][lane * 8 + i], sum);
                    sum = fmaf(vr1[i], smem_xrot[b][H_BLOCK + lane * 8 + i], sum);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
                if (lane == 0) {
                    if (num_k_slabs == 1) {
                        v_out[b * R + r] = sum;
                    } else {
                        v_part[(ks * BATCH + b) * R + r] = sum;
                    }
                }
            }
        }
        if (num_k_slabs > 1) {
            __syncthreads();
            __threadfence();
            if (tid == 0) {
                uint32_t old = atomicAdd(&v_counters[vy], 1u);
                int last = (old == static_cast<uint32_t>(num_k_slabs - 1)) ? 1 : 0;
                if (last) v_counters[vy] = 0u;
                s_is_last = last;
            }
            __syncthreads();
            if (s_is_last) {
                for (int r = vy * 8 + warp_id; r < R; r += r_stride) {
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        float acc = 0.0f;
                        for (int s = lane; s < num_k_slabs; s += WARP_SIZE) {
                            acc += load_f32_cg(&v_part[(s * BATCH + b) * R + r]);
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                        if (lane == 0) v_out[b * R + r] = acc;
                    }
                }
            }
        }
    }
}

// 3-Word Window Bitstream Cursor (1 SHF.R/quad, ZERO hi>>=len, ZERO 64b refill shift)

struct BitStream3W {
    uint32_t word_idx;
    uint32_t w0;
    uint32_t w1;
    uint32_t w2;
    uint32_t bit_pos; // invariant at start of each 3-quad group: bit_pos in [0..31]

    __device__ __forceinline__ void init(const uint32_t* smem_slab_u32, uint32_t byte_off) {
        word_idx = byte_off >> 2;
        bit_pos = (byte_off & 3u) << 3;
        w0 = smem_slab_u32[word_idx];
        w1 = smem_slab_u32[word_idx + 1];
        w2 = smem_slab_u32[word_idx + 2];
        word_idx += 3;
    }

    __device__ __forceinline__ uint32_t peek0() const {
        return __funnelshift_r(w0, w1, bit_pos) & 0x3FFu;
    }

    __device__ __forceinline__ uint32_t peek12() const {
        bool hi = (bit_pos >= 32u);
        uint32_t a = hi ? w1 : w0;
        uint32_t b = hi ? w2 : w1;
        return __funnelshift_r(a, b, bit_pos) & 0x3FFu;
    }

    __device__ __forceinline__ void advance(uint32_t len) {
        bit_pos += len;
    }

    __device__ __forceinline__ void maybe_refill(const uint32_t* smem_slab_u32) {
        if (bit_pos >= 32u) {
            w0 = w1;
            w1 = w2;
            w2 = smem_slab_u32[word_idx++];
            bit_pos -= 32u;
        }
    }
};

// Lean Bitstream Reader State (32-bit SMEM word index, zero stack frame)

struct BitStreamState {
    uint32_t word_idx;
    uint32_t lo;
    uint32_t hi;
    int bits;

    __device__ __forceinline__ void init(const uint32_t* smem_slab_u32, uint32_t byte_off) {
        word_idx = byte_off >> 2;
        uint32_t misalign_bits = (byte_off & 3u) << 3;
        uint32_t w0 = smem_slab_u32[word_idx];
        uint32_t w1 = smem_slab_u32[word_idx + 1];
        word_idx += 2;
        uint64_t bb = (static_cast<uint64_t>(w1) << 32) | static_cast<uint64_t>(w0);
        bb >>= misalign_bits;
        lo = static_cast<uint32_t>(bb);
        hi = static_cast<uint32_t>(bb >> 32);
        bits = 64 - static_cast<int>(misalign_bits);
    }

    __device__ __forceinline__ void maybe_refill(const uint32_t* smem_slab_u32) {
        if (bits <= 32) {
            uint32_t w = smem_slab_u32[word_idx++];
            uint64_t bb = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
            bb |= static_cast<uint64_t>(w) << bits;
            lo = static_cast<uint32_t>(bb);
            hi = static_cast<uint32_t>(bb >> 32);
            bits += 32;
        }
    }

    __device__ __forceinline__ void advance(uint32_t len) {
        lo = __funnelshift_r(lo, hi, len);
        hi >>= len;
        bits -= static_cast<int>(len);
    }
};

// Fast SVD Epilogue Helper

template <int BATCH>
__device__ __forceinline__ void apply_svd_epilogue_warp(
    float acc[BATCH],
    const __half* __restrict__ U,
    const float* __restrict__ v_out,
    int row_tile,
    int lane,
    int R,
    __half* smem_u
) {
    if (R <= 0 || U == nullptr || v_out == nullptr) return;
    int m_base = row_tile * WARP_M;

    if (R <= R_CHUNK && ((R & 7) == 0)) {
        int total_vec = (WARP_M * R) >> 3;
        const uint4* src = reinterpret_cast<const uint4*>(U + m_base * R);
        uint4* dst = reinterpret_cast<uint4*>(smem_u);
        for (int i = lane; i < total_vec; i += WARP_SIZE) dst[i] = src[i];
        __syncwarp();
        const __half* u_row = smem_u + lane * R;
        for (int r = 0; r < R; ++r) {
            float u_val = __half2float(u_row[r]);
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) acc[b] = fmaf(u_val, v_out[b * R + r], acc[b]);
        }
        return;
    }

    for (int r0 = 0; r0 < R; r0 += R_CHUNK) {
        int r_len = (R - r0 < R_CHUNK) ? (R - r0) : R_CHUNK;
        for (int row = 0; row < WARP_M; ++row) {
            if (lane < r_len) smem_u[row * R_CHUNK + lane] = U[(m_base + row) * R + (r0 + lane)];
        }
        __syncwarp();
        const __half* u_row = smem_u + lane * R_CHUNK;
        for (int rr = 0; rr < r_len; ++rr) {
            float u_val = __half2float(u_row[rr]);
            int r = r0 + rr;
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) acc[b] = fmaf(u_val, v_out[b * R + r], acc[b]);
        }
        __syncwarp();
    }
}

// Shifted-Ternary DP4A Inner Loop
// - Branchless 1-instruction `smem_lut32[bs.lo & 0x3FFu]` (minimal serial latency)
// - 3-quad refill cadence (`42` refills/slab vs 64, guaranteed bits >= 33 after refill)
// - Single-launch atomic-counter split-K + 4-way zero-memset V @ x_rot

template <int BATCH, bool EXACT_15BIT>
__device__ __forceinline__ void decode_slab_dp4a(
    BitStreamState& bs,
    const uint32_t* __restrict__ smem_slab_u32,
    const uint32_t* __restrict__ smem_lut32,
    const uint2* __restrict__ qx_i15,
    const uint32_t* __restrict__ qx_i8,
    const float4* __restrict__ slab_meta,
    int num_k_slabs,
    int ks,
    float sc_alpha,
    float total_acc[BATCH]
) {
    int acc_hi[BATCH];
    int acc_lo[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) {
        acc_hi[b] = 0;
        acc_lo[b] = 0;
    }

    if constexpr (EXACT_15BIT) {
        auto step_i15 = [&](const uint32_t qh[BATCH], const uint32_t ql[BATCH]) {
            uint32_t e = smem_lut32[bs.lo & 0x3FFu];
            bs.advance(e >> 28);
            int u = static_cast<int>(e & 0x0FFFFFFFu);
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                acc_hi[b] = __dp4a(u, static_cast<int>(qh[b]), acc_hi[b]);
                acc_lo[b] = __dp4a(u, static_cast<int>(ql[b]), acc_lo[b]);
            }
        };

        // 128 quads = 21 * 6 + 2 (refill every 3 quads; init already guarantees bits >= 40)
        for (int g = 0; g < 21; ++g) {
            int q0 = g * 6;
            uint4 qx01[BATCH];
            uint32_t qh0[BATCH], ql0[BATCH], qh1[BATCH], ql1[BATCH];

            #pragma unroll
            for (int b = 0; b < BATCH; ++b) qx01[b] = __ldg(reinterpret_cast<const uint4*>(qx_i15 + (b * num_k_slabs + ks) * QUADS_PER_SLAB + q0));
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) { qh0[b] = qx01[b].x; ql0[b] = qx01[b].y; qh1[b] = qx01[b].z; ql1[b] = qx01[b].w; }
            step_i15(qh0, ql0);
            step_i15(qh1, ql1);

            #pragma unroll
            for (int b = 0; b < BATCH; ++b) qx01[b] = __ldg(reinterpret_cast<const uint4*>(qx_i15 + (b * num_k_slabs + ks) * QUADS_PER_SLAB + q0 + 2));
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) { qh0[b] = qx01[b].x; ql0[b] = qx01[b].y; qh1[b] = qx01[b].z; ql1[b] = qx01[b].w; }
            step_i15(qh0, ql0);
            bs.maybe_refill(smem_slab_u32);
            step_i15(qh1, ql1);

            #pragma unroll
            for (int b = 0; b < BATCH; ++b) qx01[b] = __ldg(reinterpret_cast<const uint4*>(qx_i15 + (b * num_k_slabs + ks) * QUADS_PER_SLAB + q0 + 4));
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) { qh0[b] = qx01[b].x; ql0[b] = qx01[b].y; qh1[b] = qx01[b].z; ql1[b] = qx01[b].w; }
            step_i15(qh0, ql0);
            step_i15(qh1, ql1);
            bs.maybe_refill(smem_slab_u32);
        }
        // Tail: quads 126, 127
        uint4 qx01[BATCH];
        uint32_t qh0[BATCH], ql0[BATCH], qh1[BATCH], ql1[BATCH];
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) qx01[b] = __ldg(reinterpret_cast<const uint4*>(qx_i15 + (b * num_k_slabs + ks) * QUADS_PER_SLAB + 126));
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) { qh0[b] = qx01[b].x; ql0[b] = qx01[b].y; qh1[b] = qx01[b].z; ql1[b] = qx01[b].w; }
        step_i15(qh0, ql0);
        step_i15(qh1, ql1);

        #pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            float4 meta = __ldg(slab_meta + b * num_k_slabs + ks);
            float raw_dot = static_cast<float>(acc_hi[b] * 128 + acc_lo[b]) - meta.y;
            total_acc[b] = fmaf(raw_dot, meta.x * sc_alpha, total_acc[b]);
        }
    } else {
        auto step_i8 = [&](const int qv[BATCH]) {
            uint32_t e = smem_lut32[bs.lo & 0x3FFu];
            bs.advance(e >> 28);
            int u = static_cast<int>(e & 0x0FFFFFFFu);
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                acc_hi[b] = __dp4a(u, qv[b], acc_hi[b]);
            }
        };

        auto load_q4 = [&](int q, int qv0[BATCH], int qv1[BATCH], int qv2[BATCH], int qv3[BATCH]) {
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                uint4 v = __ldg(reinterpret_cast<const uint4*>(qx_i8 + (b * num_k_slabs + ks) * QUADS_PER_SLAB + q));
                qv0[b] = static_cast<int>(v.x);
                qv1[b] = static_cast<int>(v.y);
                qv2[b] = static_cast<int>(v.z);
                qv3[b] = static_cast<int>(v.w);
            }
        };

        // 128 quads = 10 * 12 + 8 (0.25 LDG/quad + 3-quad refill = 42 refills/slab)
        int qv0[BATCH], qv1[BATCH], qv2[BATCH], qv3[BATCH];
        for (int g = 0; g < 10; ++g) {
            int q0 = g * 12;
            load_q4(q0, qv0, qv1, qv2, qv3);
            step_i8(qv0);
            step_i8(qv1);
            step_i8(qv2);
            bs.maybe_refill(smem_slab_u32);
            step_i8(qv3);

            load_q4(q0 + 4, qv0, qv1, qv2, qv3);
            step_i8(qv0);
            step_i8(qv1);
            bs.maybe_refill(smem_slab_u32);
            step_i8(qv2);
            step_i8(qv3);

            load_q4(q0 + 8, qv0, qv1, qv2, qv3);
            step_i8(qv0);
            bs.maybe_refill(smem_slab_u32);
            step_i8(qv1);
            step_i8(qv2);
            step_i8(qv3);
            bs.maybe_refill(smem_slab_u32);
        }
        // Tail: 8 quads (120..127)
        load_q4(120, qv0, qv1, qv2, qv3);
        step_i8(qv0);
        step_i8(qv1);
        step_i8(qv2);
        bs.maybe_refill(smem_slab_u32);
        step_i8(qv3);

        load_q4(124, qv0, qv1, qv2, qv3);
        step_i8(qv0);
        step_i8(qv1);
        bs.maybe_refill(smem_slab_u32);
        step_i8(qv2);
        step_i8(qv3);

        #pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            float4 meta = __ldg(slab_meta + b * num_k_slabs + ks);
            float raw_dot = static_cast<float>(acc_hi[b]) - meta.z;
            total_acc[b] = fmaf(raw_dot, meta.x * sc_alpha, total_acc[b]);
        }
    }
}

// DP4A Kernel Family A: Multi-Row-Tile (WARPS_M = 4, Single-Launch Split-K)

template <typename scalar_t, int BATCH, bool EXACT_15BIT, int WARPS_M>
__global__ void __launch_bounds__(WARPS_M * 32, (BATCH >= 5) ? 4 : ((BATCH >= 3) ? 6 : 12))
entrolut_gemv_dp4a_wm_kernel(
    const uint2* __restrict__ qx_i15,
    const uint32_t* __restrict__ qx_i8,
    const float4* __restrict__ slab_meta,
    const uint8_t* __restrict__ bitstream_data,
    const uint32_t* __restrict__ slab_offsets,
    const uint16_t* __restrict__ thread_byte_offs,
    const uint32_t* __restrict__ dp4a_lut32,
    const __half* __restrict__ scales,
    const __half* __restrict__ U,
    const float* __restrict__ v_out,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ y_out,
    float* __restrict__ splitk_partials,
    uint32_t* __restrict__ tile_counters,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int slab_stride_bytes, int lut_mode, int lut_words, bool scales_transposed
) {
    extern __shared__ uint8_t smem_raw[];

    const int tid = threadIdx.x;
    const int warp_m = tid >> 5;
    const int lane = tid & 31;
    const int num_threads = WARPS_M * WARP_SIZE;

    const int num_row_tiles = M >> 5;
    const int num_k_slabs = K >> 9;
    const int row_tile = blockIdx.x * WARPS_M + warp_m;
    const bool valid_warp = (row_tile < num_row_tiles);
    const int m = row_tile * WARP_M + lane;

    const int sk = blockIdx.y;
    const int grid_split_k = gridDim.y;
    const int slabs_per_sk = (num_k_slabs + grid_split_k - 1) / grid_split_k;
    const int ks_begin = sk * slabs_per_sk;
    const int ks_end = (ks_begin + slabs_per_sk < num_k_slabs) ? (ks_begin + slabs_per_sk) : num_k_slabs;
    const int num_my_slabs = (ks_end > ks_begin) ? (ks_end - ks_begin) : 0;

    uint32_t* smem_lut32 = reinterpret_cast<uint32_t*>(smem_raw);
    uint8_t* smem_slabs_base = smem_raw + 4096;
    uint8_t* my_slab = smem_slabs_base + warp_m * slab_stride_bytes;
    const uint32_t* my_slab_u32 = reinterpret_cast<const uint32_t*>(my_slab);

    {
        const uint4* src = reinterpret_cast<const uint4*>(dp4a_lut32);
        uint4* dst = reinterpret_cast<uint4*>(smem_lut32);
        for (int i = tid; i < 256; i += num_threads) dst[i] = src[i];
    }
    __syncthreads();

    float total_acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) total_acc[b] = 0.0f;

    if (valid_warp) {
        for (int idx = 0; idx < num_my_slabs; ++idx) {
            int ks = ks_begin + idx;
            uint32_t s0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks];
            uint32_t e0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks + 1];
            issue_slab_copy(my_slab, bitstream_data + s0, e0 - s0, lane);
            cp_async_commit();
            cp_async_wait<0>();
            __syncwarp();

            BitStreamState bs;
            bs.init(my_slab_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * WARP_SIZE + lane]);

            int grp = ks / slabs_per_group;
            float sc = scales_transposed
                ? __half2float(scales[grp * M + m])
                : __half2float(scales[m * num_groups + grp]);

            decode_slab_dp4a<BATCH, EXACT_15BIT>(
                bs, my_slab_u32, smem_lut32, qx_i15, qx_i8, slab_meta,
                num_k_slabs, ks, sc, total_acc
            );
            __syncwarp();
        }
    }

    bool is_last = true;
    if (grid_split_k > 1) {
        if (valid_warp) {
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) splitk_partials[(sk * BATCH + b) * M + m] = total_acc[b];
            __threadfence();
            uint32_t arrived = (lane == 0) ? atomicAdd(&tile_counters[row_tile], 1u) : 0u;
            arrived = __shfl_sync(0xffffffffu, arrived, 0);
            is_last = (arrived == static_cast<uint32_t>(grid_split_k - 1));
            if (is_last && lane == 0) tile_counters[row_tile] = 0u;
        } else {
            is_last = false;
        }
    }

    __syncthreads();
    if (valid_warp && is_last) {
        if (grid_split_k > 1) {
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) total_acc[b] = 0.0f;
            for (int s = 0; s < grid_split_k; ++s) {
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) total_acc[b] += load_f32_cg(&splitk_partials[(s * BATCH + b) * M + m]);
            }
        }
        if (R > 0 && U != nullptr && v_out != nullptr) {
            __half* smem_u = reinterpret_cast<__half*>(smem_slabs_base + warp_m * (WARP_M * R_CHUNK * 2));
            apply_svd_epilogue_warp<BATCH>(total_acc, U, v_out, row_tile, lane, R, smem_u);
        }
        float b_val = (bias != nullptr) ? to_float(bias[m]) : 0.0f;
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) y_out[b * M + m] = from_float<scalar_t>(total_acc[b] + b_val);
    }
}

// DP4A Kernel Family B: Intra-CTA Split-K (WARPS_K in {1, 2, 4, 5, 8} + Single-Launch Split-K)

template <typename scalar_t, int BATCH, bool EXACT_15BIT, int WARPS_K>
__global__ void __launch_bounds__(
    WARPS_K * 32,
    (WARPS_K == 1 ? ((BATCH >= 4) ? 12 : 24)
     : (WARPS_K == 2 ? ((BATCH >= 4) ? 10 : 24)
        : (WARPS_K == 4 ? ((BATCH >= 5) ? 4 : ((BATCH >= 3) ? 6 : 12))
           : (WARPS_K == 5 ? ((BATCH >= 5) ? 4 : ((BATCH >= 3) ? 5 : 8))
              : ((BATCH >= 5) ? 2 : ((BATCH >= 3) ? 3 : 6))))))
)
entrolut_gemv_dp4a_wk_kernel(
    const uint2* __restrict__ qx_i15,
    const uint32_t* __restrict__ qx_i8,
    const float4* __restrict__ slab_meta,
    const uint8_t* __restrict__ bitstream_data,
    const uint32_t* __restrict__ slab_offsets,
    const uint16_t* __restrict__ thread_byte_offs,
    const uint32_t* __restrict__ dp4a_lut32,
    const __half* __restrict__ scales,
    const __half* __restrict__ U,
    const float* __restrict__ v_out,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ y_out,
    float* __restrict__ splitk_partials,
    uint32_t* __restrict__ tile_counters,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int slab_stride_bytes, int lut_mode, int lut_words, bool scales_transposed
) {
    extern __shared__ uint8_t smem_raw[];

    const int tid = threadIdx.x;
    const int warp_k = tid >> 5;
    const int lane = tid & 31;
    const int num_threads = WARPS_K * WARP_SIZE;

    const int row_tile = blockIdx.x;
    const int m = row_tile * WARP_M + lane;
    const int num_k_slabs = K >> 9;

    const int sk = blockIdx.y;
    const int grid_split_k = gridDim.y;
    const int slabs_per_sk = (num_k_slabs + grid_split_k - 1) / grid_split_k;
    const int ks_begin = sk * slabs_per_sk;
    const int ks_end = (ks_begin + slabs_per_sk < num_k_slabs) ? (ks_begin + slabs_per_sk) : num_k_slabs;
    const int sk_slabs = (ks_end > ks_begin) ? (ks_end - ks_begin) : 0;

    uint32_t* smem_lut32 = reinterpret_cast<uint32_t*>(smem_raw);
    uint8_t* smem_slabs_base = smem_raw + 4096;
    uint8_t* my_slab = smem_slabs_base + warp_k * slab_stride_bytes;
    const uint32_t* my_slab_u32 = reinterpret_cast<const uint32_t*>(my_slab);

    {
        const uint4* src = reinterpret_cast<const uint4*>(dp4a_lut32);
        uint4* dst = reinterpret_cast<uint4*>(smem_lut32);
        for (int i = tid; i < 256; i += num_threads) dst[i] = src[i];
    }
    __syncthreads();

    float total_acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) total_acc[b] = 0.0f;

    int num_my_slabs = (warp_k < sk_slabs) ? ((sk_slabs - 1 - warp_k) / WARPS_K + 1) : 0;

    for (int idx = 0; idx < num_my_slabs; ++idx) {
        int ks = ks_begin + warp_k + idx * WARPS_K;
        uint32_t s0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks];
        uint32_t e0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks + 1];
        issue_slab_copy(my_slab, bitstream_data + s0, e0 - s0, lane);
        cp_async_commit();
        cp_async_wait<0>();
        __syncwarp();

        BitStreamState bs;
        bs.init(my_slab_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * WARP_SIZE + lane]);

        int grp = ks / slabs_per_group;
        float sc = scales_transposed
            ? __half2float(scales[grp * M + m])
            : __half2float(scales[m * num_groups + grp]);

        decode_slab_dp4a<BATCH, EXACT_15BIT>(
            bs, my_slab_u32, smem_lut32, qx_i15, qx_i8, slab_meta,
            num_k_slabs, ks, sc, total_acc
        );
        __syncwarp();
    }

    if constexpr (WARPS_K > 1) {
        __syncthreads();
        float* smem_red = reinterpret_cast<float*>(smem_slabs_base);
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) smem_red[(warp_k * BATCH + b) * WARP_SIZE + lane] = total_acc[b];
        __syncthreads();
        if (warp_k == 0) {
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) total_acc[b] += smem_red[(w * BATCH + b) * WARP_SIZE + lane];
            }
        }
    }

    if (warp_k == 0) {
        if (grid_split_k > 1) {
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) splitk_partials[(sk * BATCH + b) * M + m] = total_acc[b];
            __threadfence();
            uint32_t arrived = (lane == 0) ? atomicAdd(&tile_counters[row_tile], 1u) : 0u;
            arrived = __shfl_sync(0xffffffffu, arrived, 0);
            if (arrived != static_cast<uint32_t>(grid_split_k - 1)) return;
            if (lane == 0) tile_counters[row_tile] = 0u;
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) total_acc[b] = 0.0f;
            for (int s = 0; s < grid_split_k; ++s) {
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) total_acc[b] += load_f32_cg(&splitk_partials[(s * BATCH + b) * M + m]);
            }
        }
        if (R > 0 && U != nullptr && v_out != nullptr) {
            constexpr int red_bytes = ((WARPS_K * BATCH * WARP_SIZE * 4 + 15) & ~15);
            __half* smem_u = reinterpret_cast<__half*>(smem_slabs_base + red_bytes);
            apply_svd_epilogue_warp<BATCH>(total_acc, U, v_out, row_tile, lane, R, smem_u);
        }
        float b_val = (bias != nullptr) ? to_float(bias[m]) : 0.0f;
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) y_out[b * M + m] = from_float<scalar_t>(total_acc[b] + b_val);
    }
}

// Direct PRMT+HFMA2 Kernels (Variant 4 = direct_lean, Variant 5 = direct_ilp2)

template <typename scalar_t, int BATCH, bool ILP2, int WARPS_K>
__global__ void __launch_bounds__(WARPS_K * 32, (WARPS_K <= 2 ? 12 : (WARPS_K <= 5 ? 6 : 4)))
entrolut_gemv_fast_kernel(
    const scalar_t* __restrict__ x_rot,
    const uint8_t* __restrict__ bitstream_data,
    const uint32_t* __restrict__ slab_offsets,
    const uint16_t* __restrict__ thread_byte_offs,
    const uint32_t* __restrict__ dec_lut32,
    const __half* __restrict__ scales,
    const __half* __restrict__ U,
    const float* __restrict__ v_out,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ y_out,
    float* __restrict__ splitk_partials,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int slab_stride_bytes, bool scales_transposed
) {
    extern __shared__ uint8_t smem_raw[];

    const int tid = threadIdx.x;
    const int warp_k = tid >> 5;
    const int lane = tid & 31;
    const int num_threads = WARPS_K * WARP_SIZE;

    const int row_tile = blockIdx.x;
    const int m = row_tile * WARP_M + lane;
    const int num_k_slabs = K >> 9;

    const int sk = blockIdx.y;
    const int grid_split_k = gridDim.y;
    const int slabs_per_sk = (num_k_slabs + grid_split_k - 1) / grid_split_k;
    const int ks_begin = sk * slabs_per_sk;
    const int ks_end = (ks_begin + slabs_per_sk < num_k_slabs) ? (ks_begin + slabs_per_sk) : num_k_slabs;
    const int sk_slabs = (ks_end > ks_begin) ? (ks_end - ks_begin) : 0;

    uint32_t* smem_lut32 = reinterpret_cast<uint32_t*>(smem_raw);
    uint8_t* smem_slabs_base = smem_raw + 4096;

    {
        const uint4* src = reinterpret_cast<const uint4*>(dec_lut32);
        uint4* dst = reinterpret_cast<uint4*>(smem_lut32);
        for (int i = tid; i < 256; i += num_threads) dst[i] = src[i];
    }
    __syncthreads();

    float total_acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) total_acc[b] = 0.0f;

    const int num_my_slabs = (warp_k < sk_slabs) ? ((sk_slabs - 1 - warp_k) / WARPS_K + 1) : 0;
    const __half2 zero_h2 = __floats2half2_rn(0.0f, 0.0f);

    if (num_my_slabs > 0) {
        if constexpr (!ILP2) {
            uint8_t* slab_ptr = smem_slabs_base + warp_k * slab_stride_bytes;
            const uint32_t* slab_u32 = reinterpret_cast<const uint32_t*>(slab_ptr);

            for (int idx = 0; idx < num_my_slabs; ++idx) {
                int ks = ks_begin + warp_k + idx * WARPS_K;
                uint32_t s0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks];
                uint32_t e0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks + 1];
                issue_slab_copy(slab_ptr, bitstream_data + s0, e0 - s0, lane);
                cp_async_commit();
                cp_async_wait<0>();
                __syncwarp();

                BitStreamState bs;
                bs.init(slab_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * WARP_SIZE + lane]);

                float slab_acc[BATCH];
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) slab_acc[b] = 0.0f;
                const int slab_k_base = ks * SLAB_K;

                for (int g = 0; g < 21; ++g) {
                    int q0 = g * 6;
                    __half2 h2_acc[BATCH];
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) h2_acc[b] = zero_h2;
                    bs.maybe_refill(slab_u32);
                    #pragma unroll
                    for (int dq = 0; dq < 6; ++dq) {
                        if (dq == 3) bs.maybe_refill(slab_u32);
                        uint32_t e = smem_lut32[bs.lo & 0x3FFu];
                        bs.advance((e & 0x3u) | ((e >> 6) & 0xCu));
                        uint32_t clean = e & 0xFFFFFCFCu;
                        uint32_t w01_u = __byte_perm(clean, 0u, 0x1404u);
                        uint32_t w23_u = __byte_perm(clean, 0u, 0x3424u);
                        __half2 w01 = *reinterpret_cast<const __half2*>(&w01_u);
                        __half2 w23 = *reinterpret_cast<const __half2*>(&w23_u);
                        int x_off = slab_k_base + ((q0 + dq) << 2);
                        #pragma unroll
                        for (int b = 0; b < BATCH; ++b) {
                            __half2 x01, x23;
                            load_1quad_h2(x_rot + b * K + x_off, x01, x23);
                            h2_acc[b] = __hfma2(w01, x01, h2_acc[b]);
                            h2_acc[b] = __hfma2(w23, x23, h2_acc[b]);
                        }
                    }
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        float2 f = __half22float2(h2_acc[b]);
                        slab_acc[b] += f.x + f.y;
                    }
                }
                bs.maybe_refill(slab_u32);
                __half2 h2_acc[BATCH];
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) h2_acc[b] = zero_h2;
                #pragma unroll
                for (int q = 126; q < 128; ++q) {
                    uint32_t e = smem_lut32[bs.lo & 0x3FFu];
                    bs.advance((e & 0x3u) | ((e >> 6) & 0xCu));
                    uint32_t clean = e & 0xFFFFFCFCu;
                    uint32_t w01_u = __byte_perm(clean, 0u, 0x1404u);
                    uint32_t w23_u = __byte_perm(clean, 0u, 0x3424u);
                    __half2 w01 = *reinterpret_cast<const __half2*>(&w01_u);
                    __half2 w23 = *reinterpret_cast<const __half2*>(&w23_u);
                    int x_off = slab_k_base + (q << 2);
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        __half2 x01, x23;
                        load_1quad_h2(x_rot + b * K + x_off, x01, x23);
                        h2_acc[b] = __hfma2(w01, x01, h2_acc[b]);
                        h2_acc[b] = __hfma2(w23, x23, h2_acc[b]);
                    }
                }
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    float2 f = __half22float2(h2_acc[b]);
                    slab_acc[b] += f.x + f.y;
                }
                int grp = ks / slabs_per_group;
                float sc = scales_transposed
                    ? __half2float(scales[grp * M + m])
                    : __half2float(scales[m * num_groups + grp]);
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) total_acc[b] = fmaf(slab_acc[b], sc, total_acc[b]);
                __syncwarp();
            }
        } else {
            uint8_t* slabA_ptr = smem_slabs_base + (warp_k * 2 + 0) * slab_stride_bytes;
            uint8_t* slabB_ptr = smem_slabs_base + (warp_k * 2 + 1) * slab_stride_bytes;
            const uint32_t* slabA_u32 = reinterpret_cast<const uint32_t*>(slabA_ptr);
            const uint32_t* slabB_u32 = reinterpret_cast<const uint32_t*>(slabB_ptr);

            int idx = 0;
            for (; idx + 1 < num_my_slabs; idx += 2) {
                int ksA = ks_begin + warp_k + idx * WARPS_K;
                int ksB = ksA + WARPS_K;
                uint32_t sA = slab_offsets[row_tile * (num_k_slabs + 1) + ksA];
                uint32_t eA_off = slab_offsets[row_tile * (num_k_slabs + 1) + ksA + 1];
                uint32_t sB = slab_offsets[row_tile * (num_k_slabs + 1) + ksB];
                uint32_t eB_off = slab_offsets[row_tile * (num_k_slabs + 1) + ksB + 1];

                issue_slab_copy(slabA_ptr, bitstream_data + sA, eA_off - sA, lane);
                issue_slab_copy(slabB_ptr, bitstream_data + sB, eB_off - sB, lane);
                cp_async_commit();
                cp_async_wait<0>();
                __syncwarp();

                BitStreamState bsA, bsB;
                bsA.init(slabA_u32, thread_byte_offs[(row_tile * num_k_slabs + ksA) * WARP_SIZE + lane]);
                bsB.init(slabB_u32, thread_byte_offs[(row_tile * num_k_slabs + ksB) * WARP_SIZE + lane]);

                float accA[BATCH], accB[BATCH];
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) { accA[b] = 0.0f; accB[b] = 0.0f; }
                const int k_baseA = ksA * SLAB_K;
                const int k_baseB = ksB * SLAB_K;

                for (int g = 0; g < 21; ++g) {
                    int q0 = g * 6;
                    __half2 h2A[BATCH], h2B[BATCH];
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) { h2A[b] = zero_h2; h2B[b] = zero_h2; }
                    bsA.maybe_refill(slabA_u32);
                    bsB.maybe_refill(slabB_u32);
                    #pragma unroll
                    for (int dq = 0; dq < 6; ++dq) {
                        if (dq == 3) { bsA.maybe_refill(slabA_u32); bsB.maybe_refill(slabB_u32); }
                        uint32_t eA = smem_lut32[bsA.lo & 0x3FFu];
                        uint32_t eB = smem_lut32[bsB.lo & 0x3FFu];
                        bsA.advance((eA & 0x3u) | ((eA >> 6) & 0xCu));
                        bsB.advance((eB & 0x3u) | ((eB >> 6) & 0xCu));
                        uint32_t cA = eA & 0xFFFFFCFCu;
                        uint32_t cB = eB & 0xFFFFFCFCu;
                        uint32_t wA01_u = __byte_perm(cA, 0u, 0x1404u);
                        uint32_t wA23_u = __byte_perm(cA, 0u, 0x3424u);
                        uint32_t wB01_u = __byte_perm(cB, 0u, 0x1404u);
                        uint32_t wB23_u = __byte_perm(cB, 0u, 0x3424u);
                        __half2 wA01 = *reinterpret_cast<const __half2*>(&wA01_u);
                        __half2 wA23 = *reinterpret_cast<const __half2*>(&wA23_u);
                        __half2 wB01 = *reinterpret_cast<const __half2*>(&wB01_u);
                        __half2 wB23 = *reinterpret_cast<const __half2*>(&wB23_u);
                        int q_off = (q0 + dq) << 2;
                        #pragma unroll
                        for (int b = 0; b < BATCH; ++b) {
                            __half2 xA01, xA23, xB01, xB23;
                            load_1quad_h2(x_rot + b * K + k_baseA + q_off, xA01, xA23);
                            load_1quad_h2(x_rot + b * K + k_baseB + q_off, xB01, xB23);
                            h2A[b] = __hfma2(wA01, xA01, h2A[b]);
                            h2A[b] = __hfma2(wA23, xA23, h2A[b]);
                            h2B[b] = __hfma2(wB01, xB01, h2B[b]);
                            h2B[b] = __hfma2(wB23, xB23, h2B[b]);
                        }
                    }
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        float2 fA = __half22float2(h2A[b]); float2 fB = __half22float2(h2B[b]);
                        accA[b] += fA.x + fA.y; accB[b] += fB.x + fB.y;
                    }
                }
                bsA.maybe_refill(slabA_u32); bsB.maybe_refill(slabB_u32);
                __half2 h2A[BATCH], h2B[BATCH];
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) { h2A[b] = zero_h2; h2B[b] = zero_h2; }
                #pragma unroll
                for (int q = 126; q < 128; ++q) {
                    uint32_t eA = smem_lut32[bsA.lo & 0x3FFu];
                    uint32_t eB = smem_lut32[bsB.lo & 0x3FFu];
                    bsA.advance((eA & 0x3u) | ((eA >> 6) & 0xCu));
                    bsB.advance((eB & 0x3u) | ((eB >> 6) & 0xCu));
                    uint32_t cA = eA & 0xFFFFFCFCu; uint32_t cB = eB & 0xFFFFFCFCu;
                    uint32_t wA01_u = __byte_perm(cA, 0u, 0x1404u); uint32_t wA23_u = __byte_perm(cA, 0u, 0x3424u);
                    uint32_t wB01_u = __byte_perm(cB, 0u, 0x1404u); uint32_t wB23_u = __byte_perm(cB, 0u, 0x3424u);
                    __half2 wA01 = *reinterpret_cast<const __half2*>(&wA01_u); __half2 wA23 = *reinterpret_cast<const __half2*>(&wA23_u);
                    __half2 wB01 = *reinterpret_cast<const __half2*>(&wB01_u); __half2 wB23 = *reinterpret_cast<const __half2*>(&wB23_u);
                    int q_off = q << 2;
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        __half2 xA01, xA23, xB01, xB23;
                        load_1quad_h2(x_rot + b * K + k_baseA + q_off, xA01, xA23);
                        load_1quad_h2(x_rot + b * K + k_baseB + q_off, xB01, xB23);
                        h2A[b] = __hfma2(wA01, xA01, h2A[b]); h2A[b] = __hfma2(wA23, xA23, h2A[b]);
                        h2B[b] = __hfma2(wB01, xB01, h2B[b]); h2B[b] = __hfma2(wB23, xB23, h2B[b]);
                    }
                }
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    float2 fA = __half22float2(h2A[b]); float2 fB = __half22float2(h2B[b]);
                    accA[b] += fA.x + fA.y; accB[b] += fB.x + fB.y;
                }
                int grpA = ksA / slabs_per_group; int grpB = ksB / slabs_per_group;
                float scA = scales_transposed ? __half2float(scales[grpA * M + m]) : __half2float(scales[m * num_groups + grpA]);
                float scB = scales_transposed ? __half2float(scales[grpB * M + m]) : __half2float(scales[m * num_groups + grpB]);
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    total_acc[b] = fmaf(accA[b], scA, total_acc[b]);
                    total_acc[b] = fmaf(accB[b], scB, total_acc[b]);
                }
                __syncwarp();
            }

            if (idx < num_my_slabs) {
                int ks = ks_begin + warp_k + idx * WARPS_K;
                uint32_t s0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks];
                uint32_t e0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks + 1];
                issue_slab_copy(slabA_ptr, bitstream_data + s0, e0 - s0, lane);
                cp_async_commit();
                cp_async_wait<0>();
                __syncwarp();

                BitStreamState bs;
                bs.init(slabA_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * WARP_SIZE + lane]);
                float slab_acc[BATCH];
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) slab_acc[b] = 0.0f;
                const int slab_k_base = ks * SLAB_K;
                for (int q = 0; q < QUADS_PER_SLAB; ++q) {
                    if (q % 3 == 0) bs.maybe_refill(slabA_u32);
                    uint32_t e = smem_lut32[bs.lo & 0x3FFu];
                    bs.advance((e & 0x3u) | ((e >> 6) & 0xCu));
                    uint32_t clean = e & 0xFFFFFCFCu;
                    uint32_t w01_u = __byte_perm(clean, 0u, 0x1404u);
                    uint32_t w23_u = __byte_perm(clean, 0u, 0x3424u);
                    __half2 w01 = *reinterpret_cast<const __half2*>(&w01_u);
                    __half2 w23 = *reinterpret_cast<const __half2*>(&w23_u);
                    int x_off = slab_k_base + (q << 2);
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        __half2 x01, x23;
                        load_1quad_h2(x_rot + b * K + x_off, x01, x23);
                        __half2 prod = __hfma2(w01, x01, __hmul2(w23, x23));
                        float2 f = __half22float2(prod);
                        slab_acc[b] += f.x + f.y;
                    }
                }
                int grp = ks / slabs_per_group;
                float sc = scales_transposed ? __half2float(scales[grp * M + m]) : __half2float(scales[m * num_groups + grp]);
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) total_acc[b] = fmaf(slab_acc[b], sc, total_acc[b]);
                __syncwarp();
            }
        }
    }

    if constexpr (WARPS_K > 1) {
        __syncthreads();
        float* smem_red = reinterpret_cast<float*>(smem_slabs_base);
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) smem_red[(warp_k * BATCH + b) * WARP_SIZE + lane] = total_acc[b];
        __syncthreads();
        if (warp_k == 0) {
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) total_acc[b] += smem_red[(w * BATCH + b) * WARP_SIZE + lane];
            }
        }
    }

    if (warp_k == 0) {
        if (grid_split_k > 1) {
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) splitk_partials[(sk * BATCH + b) * M + m] = total_acc[b];
            return;
        }
        if (R > 0 && U != nullptr && v_out != nullptr) {
            constexpr int red_bytes = ((WARPS_K * BATCH * WARP_SIZE * 4 + 15) & ~15);
            __half* smem_u = reinterpret_cast<__half*>(smem_slabs_base + red_bytes);
            apply_svd_epilogue_warp<BATCH>(total_acc, U, v_out, row_tile, lane, R, smem_u);
        }
        float b_val = (bias != nullptr) ? to_float(bias[m]) : 0.0f;
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) y_out[b * M + m] = from_float<scalar_t>(total_acc[b] + b_val);
    }
}

// ActLUT Kernel Families (Variants 0=81, 1=9x9_SHFL, 2=41_FOLD, 3=9x9_SMEM)

template <typename scalar_t, int BATCH>
__device__ __forceinline__ void decode_slab_9x9_shfl(
    BitStreamState& bs,
    const uint32_t* __restrict__ smem_slab_u32,
    const uint16_t* __restrict__ smem_dec_lut,
    const scalar_t* __restrict__ x_rot,
    int K, int slab_k_base, float v1_c0, float v1_c1, float slab_acc[BATCH]
) {
    auto step_quad_9x9 = [&](const __half2 x01[BATCH], const __half2 x23[BATCH]) {
        uint32_t entry = smem_dec_lut[bs.lo & 0x3FFu];
        uint32_t len = entry >> 8;
        uint32_t lo_pair = entry & 0xFu;
        uint32_t hi_pair = (entry >> 4) & 0xFu;
        bs.advance(len);

        if constexpr (BATCH == 1) {
            float2 f01 = __half22float2(x01[0]);
            float2 f23 = __half22float2(x23[0]);
            float my_lo = fmaf(v1_c0, f01.x, v1_c1 * f01.y);
            float my_hi = fmaf(v1_c0, f23.x, v1_c1 * f23.y);
            slab_acc[0] += __shfl_sync(0xffffffffu, my_lo, lo_pair)
                         + __shfl_sync(0xffffffffu, my_hi, hi_pair);
        } else {
            #pragma unroll
            for (int b = 0; b < BATCH; b += 2) {
                float2 f01_a = __half22float2(x01[b]); float2 f23_a = __half22float2(x23[b]);
                float lo_a = fmaf(v1_c0, f01_a.x, v1_c1 * f01_a.y);
                float hi_a = fmaf(v1_c0, f23_a.x, v1_c1 * f23_a.y);
                float lo_b = 0.0f, hi_b = 0.0f;
                if (b + 1 < BATCH) {
                    float2 f01_b = __half22float2(x01[b + 1]); float2 f23_b = __half22float2(x23[b + 1]);
                    lo_b = fmaf(v1_c0, f01_b.x, v1_c1 * f01_b.y);
                    hi_b = fmaf(v1_c0, f23_b.x, v1_c1 * f23_b.y);
                }
                __half2 p_lo = __floats2half2_rn(lo_a, lo_b);
                __half2 p_hi = __floats2half2_rn(hi_a, hi_b);
                uint32_t r_lo_u = __shfl_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&p_lo), lo_pair);
                uint32_t r_hi_u = __shfl_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&p_hi), hi_pair);
                float2 r_lo = __half22float2(*reinterpret_cast<const __half2*>(&r_lo_u));
                float2 r_hi = __half22float2(*reinterpret_cast<const __half2*>(&r_hi_u));
                slab_acc[b] += r_lo.x + r_hi.x;
                if (b + 1 < BATCH) slab_acc[b + 1] += r_lo.y + r_hi.y;
            }
        }
    };

    for (int g = 0; g < 21; ++g) {
        int q0 = g * 6;
        bs.maybe_refill(smem_slab_u32);
        __half2 x01_0[BATCH], x23_0[BATCH], x01_1[BATCH], x23_1[BATCH];
        {
            int x_off = slab_k_base + (q0 << 2);
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) load_2quads_h2(x_rot + b * K + x_off, x01_0[b], x23_0[b], x01_1[b], x23_1[b]);
            step_quad_9x9(x01_0, x23_0); step_quad_9x9(x01_1, x23_1);
        }
        {
            int x_off = slab_k_base + ((q0 + 2) << 2);
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) load_2quads_h2(x_rot + b * K + x_off, x01_0[b], x23_0[b], x01_1[b], x23_1[b]);
            step_quad_9x9(x01_0, x23_0); bs.maybe_refill(smem_slab_u32); step_quad_9x9(x01_1, x23_1);
        }
        {
            int x_off = slab_k_base + ((q0 + 4) << 2);
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) load_2quads_h2(x_rot + b * K + x_off, x01_0[b], x23_0[b], x01_1[b], x23_1[b]);
            step_quad_9x9(x01_0, x23_0); step_quad_9x9(x01_1, x23_1);
        }
    }
    {
        bs.maybe_refill(smem_slab_u32);
        __half2 x01_0[BATCH], x23_0[BATCH], x01_1[BATCH], x23_1[BATCH];
        int x_off = slab_k_base + (126 << 2);
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) load_2quads_h2(x_rot + b * K + x_off, x01_0[b], x23_0[b], x01_1[b], x23_1[b]);
        step_quad_9x9(x01_0, x23_0); step_quad_9x9(x01_1, x23_1);
    }
}

template <typename scalar_t, int BATCH, int VARIANT, int WARPS_M>
__global__ void entrolut_gemv_actlut_wm_kernel(
    const scalar_t* __restrict__ x_rot, const uint8_t* __restrict__ bitstream_data,
    const uint32_t* __restrict__ slab_offsets, const uint16_t* __restrict__ thread_byte_offs,
    const uint16_t* __restrict__ dec_lut, const __half* __restrict__ scales,
    const __half* __restrict__ U, const float* __restrict__ v_out,
    const scalar_t* __restrict__ bias, scalar_t* __restrict__ y_out, float* __restrict__ splitk_partials,
    int M, int K, int num_groups, int slabs_per_group, int R, int slab_stride_bytes, bool scales_transposed
) {
    extern __shared__ uint8_t smem_raw[];
    const int tid = threadIdx.x; const int warp_m = tid >> 5; const int lane = tid & 31;
    const int num_threads = WARPS_M * WARP_SIZE;
    const int num_row_tiles = M >> 5; const int num_k_slabs = K >> 9;
    const int row_tile = blockIdx.x * WARPS_M + warp_m;
    const bool valid_warp = (row_tile < num_row_tiles);
    const int m = row_tile * WARP_M + lane;
    const int sk = blockIdx.y; const int grid_split_k = gridDim.y;
    const int slabs_per_sk = (num_k_slabs + grid_split_k - 1) / grid_split_k;
    const int ks_begin = sk * slabs_per_sk;
    const int ks_end = (ks_begin + slabs_per_sk < num_k_slabs) ? (ks_begin + slabs_per_sk) : num_k_slabs;
    const int num_my_slabs = (ks_end > ks_begin) ? (ks_end - ks_begin) : 0;

    uint16_t* smem_dec_lut = reinterpret_cast<uint16_t*>(smem_raw);
    uint8_t* smem_slabs_base = smem_raw + 2048;
    BatchVec<BATCH>* smem_act_base = reinterpret_cast<BatchVec<BATCH>*>(smem_slabs_base + WARPS_M * 2 * slab_stride_bytes);
    {
        const uint4* src = reinterpret_cast<const uint4*>(dec_lut);
        uint4* dst = reinterpret_cast<uint4*>(smem_dec_lut);
        for (int i = tid; i < 128; i += num_threads) dst[i] = src[i];
    }

    int v0_q0 = 0, v0_sym0 = 0, v0_q1 = 0, v0_sym1 = 0; float v0_t0[4] = {}, v0_t1[4] = {};
    if constexpr (VARIANT == 0) {
        v0_q0 = tid / 81; v0_sym0 = tid % 81; sym_to_trits(v0_sym0, v0_t0[0], v0_t0[1], v0_t0[2], v0_t0[3]);
        int idx1 = tid + num_threads;
        if (idx1 < 243) { v0_q1 = idx1 / 81; v0_sym1 = idx1 % 81; sym_to_trits(v0_sym1, v0_t1[0], v0_t1[1], v0_t1[2], v0_t1[3]); }
    }
    float v1_c0 = 0.0f, v1_c1 = 0.0f;
    if constexpr (VARIANT == 1) { v1_c0 = digit_to_trit(lane % 3); v1_c1 = digit_to_trit((lane / 3) % 3); }
    int v2_q = 0, v2_fold = 0; float v2_t[4] = {};
    if constexpr (VARIANT == 2) {
        if (tid < 123) { v2_q = tid / 41; v2_fold = tid % 41; sym_to_trits(c_fold_sym[v2_fold], v2_t[0], v2_t[1], v2_t[2], v2_t[3]); }
    }
    int v3_q = 0, v3_is_hi = 0, v3_pair = 0; float v3_c0 = 0.0f, v3_c1 = 0.0f;
    if constexpr (VARIANT == 3) {
        if (tid < 54) {
            v3_q = tid / 18; int rem = tid % 18; v3_is_hi = (rem >= 9) ? 1 : 0; v3_pair = rem - v3_is_hi * 9;
            v3_c0 = digit_to_trit(v3_pair % 3); v3_c1 = digit_to_trit(v3_pair / 3);
        }
    }
    __syncthreads();

    float total_acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) total_acc[b] = 0.0f;

    if (num_my_slabs > 0) {
        uint8_t* buf0 = smem_slabs_base + (warp_m * 2 + 0) * slab_stride_bytes;
        uint8_t* buf1 = smem_slabs_base + (warp_m * 2 + 1) * slab_stride_bytes;
        if (valid_warp) {
            uint32_t s0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks_begin];
            uint32_t e0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks_begin + 1];
            issue_slab_copy(buf0, bitstream_data + s0, e0 - s0, lane);
            cp_async_commit();
        }
        for (int idx = 0; idx < num_my_slabs; ++idx) {
            int ks = ks_begin + idx;
            uint8_t* cur_ptr = (idx & 1) ? buf1 : buf0;
            uint8_t* nxt_ptr = (idx & 1) ? buf0 : buf1;
            if (valid_warp) {
                if (idx + 1 < num_my_slabs) {
                    int ks_nxt = ks + 1;
                    uint32_t sn = slab_offsets[row_tile * (num_k_slabs + 1) + ks_nxt];
                    uint32_t en = slab_offsets[row_tile * (num_k_slabs + 1) + ks_nxt + 1];
                    issue_slab_copy(nxt_ptr, bitstream_data + sn, en - sn, lane);
                    cp_async_commit(); cp_async_wait<1>();
                } else { cp_async_wait<0>(); }
                __syncwarp();
            }
            const uint32_t* slab_u32 = reinterpret_cast<const uint32_t*>(cur_ptr);
            BitStreamState bs;
            if (valid_warp) bs.init(slab_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * WARP_SIZE + lane]);
            float slab_acc[BATCH];
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) slab_acc[b] = 0.0f;
            const int slab_k_base = ks * SLAB_K;

            if constexpr (VARIANT == 1) {
                if (valid_warp) decode_slab_9x9_shfl<scalar_t, BATCH>(bs, slab_u32, smem_dec_lut, x_rot, K, slab_k_base, v1_c0, v1_c1, slab_acc);
            } else if constexpr (VARIANT == 2) {
                constexpr int STRIDE_Q = 44;
                for (int g = 0; g < 43; ++g) {
                    int q_base = g * 3; int nq = (g < 42) ? 3 : 2;
                    BatchVec<BATCH>* act_ptr = smem_act_base + (g & 1) * (3 * STRIDE_Q);
                    if (tid < nq * 41) {
                        int x_off = slab_k_base + ((q_base + v2_q) << 2);
                        BatchVec<BATCH> val;
                        #pragma unroll
                        for (int b = 0; b < BATCH; ++b) {
                            float x0, x1, x2, x3; load_4_floats(x_rot + b * K + x_off, x0, x1, x2, x3);
                            val.set(b, fmaf(v2_t[0], x0, fmaf(v2_t[1], x1, fmaf(v2_t[2], x2, v2_t[3] * x3))));
                        }
                        act_ptr[v2_q * STRIDE_Q + v2_fold] = val;
                    }
                    __syncthreads();
                    if (valid_warp) {
                        bs.maybe_refill(slab_u32);
                        for (int dq = 0; dq < nq; ++dq) {
                            uint32_t entry = smem_dec_lut[bs.lo & 0x3FFu];
                            bs.advance(entry >> 7);
                            act_ptr[dq * STRIDE_Q + (entry & 0x3Fu)].fma_sign_to((entry & 0x40u) ? -1.0f : 1.0f, slab_acc);
                        }
                    }
                }
                __syncthreads();
            } else if constexpr (VARIANT == 0) {
                constexpr int STRIDE_Q = 84;
                for (int g = 0; g < 43; ++g) {
                    int q_base = g * 3; int nq = (g < 42) ? 3 : 2; int limit = nq * 81;
                    BatchVec<BATCH>* act_ptr = smem_act_base + (g & 1) * (3 * STRIDE_Q);
                    {
                        int x_off = slab_k_base + ((q_base + v0_q0) << 2);
                        BatchVec<BATCH> val;
                        #pragma unroll
                        for (int b = 0; b < BATCH; ++b) {
                            float x0, x1, x2, x3; load_4_floats(x_rot + b * K + x_off, x0, x1, x2, x3);
                            val.set(b, fmaf(v0_t0[0], x0, fmaf(v0_t0[1], x1, fmaf(v0_t0[2], x2, v0_t0[3] * x3))));
                        }
                        act_ptr[v0_q0 * STRIDE_Q + v0_sym0] = val;
                    }
                    if (tid + num_threads < limit) {
                        int x_off = slab_k_base + ((q_base + v0_q1) << 2);
                        BatchVec<BATCH> val;
                        #pragma unroll
                        for (int b = 0; b < BATCH; ++b) {
                            float x0, x1, x2, x3; load_4_floats(x_rot + b * K + x_off, x0, x1, x2, x3);
                            val.set(b, fmaf(v0_t1[0], x0, fmaf(v0_t1[1], x1, fmaf(v0_t1[2], x2, v0_t1[3] * x3))));
                        }
                        act_ptr[v0_q1 * STRIDE_Q + v0_sym1] = val;
                    }
                    __syncthreads();
                    if (valid_warp) {
                        bs.maybe_refill(slab_u32);
                        for (int dq = 0; dq < nq; ++dq) {
                            uint32_t entry = smem_dec_lut[bs.lo & 0x3FFu];
                            bs.advance(entry >> 7);
                            act_ptr[dq * STRIDE_Q + (entry & 0x7Fu)].add_to(slab_acc);
                        }
                    }
                }
                __syncthreads();
            } else if constexpr (VARIANT == 3) {
                constexpr int STRIDE_Q = 20;
                for (int g = 0; g < 43; ++g) {
                    int q_base = g * 3; int nq = (g < 42) ? 3 : 2;
                    BatchVec<BATCH>* act_ptr = smem_act_base + (g & 1) * (3 * STRIDE_Q);
                    if (tid < nq * 18) {
                        int x_off = slab_k_base + ((q_base + v3_q) << 2) + (v3_is_hi << 1);
                        BatchVec<BATCH> val;
                        #pragma unroll
                        for (int b = 0; b < BATCH; ++b) {
                            val.set(b, fmaf(v3_c0, to_float(x_rot[b * K + x_off]), v3_c1 * to_float(x_rot[b * K + x_off + 1])));
                        }
                        act_ptr[v3_q * STRIDE_Q + v3_is_hi * 10 + v3_pair] = val;
                    }
                    __syncthreads();
                    if (valid_warp) {
                        bs.maybe_refill(slab_u32);
                        for (int dq = 0; dq < nq; ++dq) {
                            uint32_t entry = smem_dec_lut[bs.lo & 0x3FFu];
                            bs.advance(entry >> 8);
                            act_ptr[dq * STRIDE_Q + (entry & 0xFu)].add_to(slab_acc);
                            act_ptr[dq * STRIDE_Q + 10 + ((entry >> 4) & 0xFu)].add_to(slab_acc);
                        }
                    }
                }
                __syncthreads();
            }

            if (valid_warp) {
                int grp = ks / slabs_per_group;
                float sc = scales_transposed ? __half2float(scales[grp * M + m]) : __half2float(scales[m * num_groups + grp]);
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) total_acc[b] = fmaf(slab_acc[b], sc, total_acc[b]);
                __syncwarp();
            }
        }
    }

    if (grid_split_k > 1) {
        if (valid_warp) {
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) splitk_partials[(sk * BATCH + b) * M + m] = total_acc[b];
        }
        return;
    }

    __syncthreads();
    if (valid_warp) {
        if (R > 0 && U != nullptr && v_out != nullptr) {
            __half* smem_u = reinterpret_cast<__half*>(smem_slabs_base + warp_m * (WARP_M * R_CHUNK * 2));
            apply_svd_epilogue_warp<BATCH>(total_acc, U, v_out, row_tile, lane, R, smem_u);
        }
        float b_val = (bias != nullptr) ? to_float(bias[m]) : 0.0f;
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) y_out[b * M + m] = from_float<scalar_t>(total_acc[b] + b_val);
    }
}

template <typename scalar_t, int BATCH, int VARIANT, int WARPS_K>
__global__ void entrolut_gemv_actlut_wk_kernel(
    const scalar_t* __restrict__ x_rot, const uint8_t* __restrict__ bitstream_data,
    const uint32_t* __restrict__ slab_offsets, const uint16_t* __restrict__ thread_byte_offs,
    const uint16_t* __restrict__ dec_lut, const __half* __restrict__ scales,
    const __half* __restrict__ U, const float* __restrict__ v_out,
    const scalar_t* __restrict__ bias, scalar_t* __restrict__ y_out, float* __restrict__ splitk_partials,
    int M, int K, int num_groups, int slabs_per_group, int R, int slab_stride_bytes, bool scales_transposed
) {
    extern __shared__ uint8_t smem_raw[];
    const int tid = threadIdx.x; const int warp_k = tid >> 5; const int lane = tid & 31;
    const int num_threads = WARPS_K * WARP_SIZE;
    const int row_tile = blockIdx.x; const int m = row_tile * WARP_M + lane;
    const int num_k_slabs = K >> 9;
    const int sk = blockIdx.y; const int grid_split_k = gridDim.y;
    const int slabs_per_sk = (num_k_slabs + grid_split_k - 1) / grid_split_k;
    const int ks_begin = sk * slabs_per_sk;
    const int ks_end = (ks_begin + slabs_per_sk < num_k_slabs) ? (ks_begin + slabs_per_sk) : num_k_slabs;
    const int sk_slabs = (ks_end > ks_begin) ? (ks_end - ks_begin) : 0;

    uint16_t* smem_dec_lut = reinterpret_cast<uint16_t*>(smem_raw);
    uint8_t* smem_slabs_base = smem_raw + 2048;
    BatchVec<BATCH>* smem_act_all = reinterpret_cast<BatchVec<BATCH>*>(smem_slabs_base + WARPS_K * 2 * slab_stride_bytes);
    {
        const uint4* src = reinterpret_cast<const uint4*>(dec_lut);
        uint4* dst = reinterpret_cast<uint4*>(smem_dec_lut);
        for (int i = tid; i < 128; i += num_threads) dst[i] = src[i];
    }

    float v1_c0 = 0.0f, v1_c1 = 0.0f;
    if constexpr (VARIANT == 1) { v1_c0 = digit_to_trit(lane % 3); v1_c1 = digit_to_trit((lane / 3) % 3); }
    float v2_t0[4] = {}, v2_t1[4] = {};
    if constexpr (VARIANT == 2) {
        sym_to_trits(c_fold_sym[lane], v2_t0[0], v2_t0[1], v2_t0[2], v2_t0[3]);
        if (lane < 9) sym_to_trits(c_fold_sym[lane + 32], v2_t1[0], v2_t1[1], v2_t1[2], v2_t1[3]);
    }
    float v0_t0[4] = {}, v0_t1[4] = {}, v0_t2[4] = {};
    if constexpr (VARIANT == 0) {
        sym_to_trits(lane, v0_t0[0], v0_t0[1], v0_t0[2], v0_t0[3]);
        sym_to_trits(lane + 32, v0_t1[0], v0_t1[1], v0_t1[2], v0_t1[3]);
        if (lane < 17) sym_to_trits(lane + 64, v0_t2[0], v0_t2[1], v0_t2[2], v0_t2[3]);
    }
    int v3_is_hi = 0, v3_pair = 0; float v3_c0 = 0.0f, v3_c1 = 0.0f;
    if constexpr (VARIANT == 3) {
        if (lane < 18) {
            v3_is_hi = (lane >= 9) ? 1 : 0; v3_pair = lane - v3_is_hi * 9;
            v3_c0 = digit_to_trit(v3_pair % 3); v3_c1 = digit_to_trit(v3_pair / 3);
        }
    }
    __syncthreads();

    float total_acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) total_acc[b] = 0.0f;
    int num_my_slabs = (warp_k < sk_slabs) ? ((sk_slabs - 1 - warp_k) / WARPS_K + 1) : 0;

    if (num_my_slabs > 0) {
        uint8_t* buf0 = smem_slabs_base + (warp_k * 2 + 0) * slab_stride_bytes;
        uint8_t* buf1 = smem_slabs_base + (warp_k * 2 + 1) * slab_stride_bytes;
        int ks0 = ks_begin + warp_k;
        uint32_t s0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks0];
        uint32_t e0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks0 + 1];
        issue_slab_copy(buf0, bitstream_data + s0, e0 - s0, lane);
        cp_async_commit();

        for (int idx = 0; idx < num_my_slabs; ++idx) {
            int ks = ks_begin + warp_k + idx * WARPS_K;
            uint8_t* cur_ptr = (idx & 1) ? buf1 : buf0;
            uint8_t* nxt_ptr = (idx & 1) ? buf0 : buf1;
            if (idx + 1 < num_my_slabs) {
                int ks_nxt = ks + WARPS_K;
                uint32_t sn = slab_offsets[row_tile * (num_k_slabs + 1) + ks_nxt];
                uint32_t en = slab_offsets[row_tile * (num_k_slabs + 1) + ks_nxt + 1];
                issue_slab_copy(nxt_ptr, bitstream_data + sn, en - sn, lane);
                cp_async_commit(); cp_async_wait<1>();
            } else { cp_async_wait<0>(); }
            __syncwarp();

            const uint32_t* slab_u32 = reinterpret_cast<const uint32_t*>(cur_ptr);
            BitStreamState bs;
            bs.init(slab_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * WARP_SIZE + lane]);
            float slab_acc[BATCH];
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) slab_acc[b] = 0.0f;
            const int slab_k_base = ks * SLAB_K;

            if constexpr (VARIANT == 1) {
                decode_slab_9x9_shfl<scalar_t, BATCH>(bs, slab_u32, smem_dec_lut, x_rot, K, slab_k_base, v1_c0, v1_c1, slab_acc);
            } else if constexpr (VARIANT == 2) {
                constexpr int STRIDE_Q = 44;
                BatchVec<BATCH>* my_act = smem_act_all + warp_k * (2 * STRIDE_Q);
                for (int q = 0; q < QUADS_PER_SLAB; ++q) {
                    if (q % 3 == 0) bs.maybe_refill(slab_u32);
                    BatchVec<BATCH>* act_ptr = my_act + (q & 1) * STRIDE_Q;
                    int x_off = slab_k_base + (q << 2);
                    BatchVec<BATCH> val0, val1;
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        float x0, x1, x2, x3; load_4_floats(x_rot + b * K + x_off, x0, x1, x2, x3);
                        val0.set(b, fmaf(v2_t0[0], x0, fmaf(v2_t0[1], x1, fmaf(v2_t0[2], x2, v2_t0[3] * x3))));
                        if (lane < 9) val1.set(b, fmaf(v2_t1[0], x0, fmaf(v2_t1[1], x1, fmaf(v2_t1[2], x2, v2_t1[3] * x3))));
                    }
                    act_ptr[lane] = val0; if (lane < 9) act_ptr[lane + 32] = val1;
                    __syncwarp();
                    uint32_t entry = smem_dec_lut[bs.lo & 0x3FFu];
                    bs.advance(entry >> 7);
                    act_ptr[entry & 0x3Fu].fma_sign_to((entry & 0x40u) ? -1.0f : 1.0f, slab_acc);
                }
            } else if constexpr (VARIANT == 0) {
                constexpr int STRIDE_Q = 84;
                BatchVec<BATCH>* my_act = smem_act_all + warp_k * (2 * STRIDE_Q);
                for (int q = 0; q < QUADS_PER_SLAB; ++q) {
                    if (q % 3 == 0) bs.maybe_refill(slab_u32);
                    BatchVec<BATCH>* act_ptr = my_act + (q & 1) * STRIDE_Q;
                    int x_off = slab_k_base + (q << 2);
                    BatchVec<BATCH> val0, val1, val2;
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        float x0, x1, x2, x3; load_4_floats(x_rot + b * K + x_off, x0, x1, x2, x3);
                        val0.set(b, fmaf(v0_t0[0], x0, fmaf(v0_t0[1], x1, fmaf(v0_t0[2], x2, v0_t0[3] * x3))));
                        val1.set(b, fmaf(v0_t1[0], x0, fmaf(v0_t1[1], x1, fmaf(v0_t1[2], x2, v0_t1[3] * x3))));
                        if (lane < 17) val2.set(b, fmaf(v0_t2[0], x0, fmaf(v0_t2[1], x1, fmaf(v0_t2[2], x2, v0_t2[3] * x3))));
                    }
                    act_ptr[lane] = val0; act_ptr[lane + 32] = val1; if (lane < 17) act_ptr[lane + 64] = val2;
                    __syncwarp();
                    uint32_t entry = smem_dec_lut[bs.lo & 0x3FFu];
                    bs.advance(entry >> 7);
                    act_ptr[entry & 0x7Fu].add_to(slab_acc);
                }
            } else if constexpr (VARIANT == 3) {
                constexpr int STRIDE_Q = 20;
                BatchVec<BATCH>* my_act = smem_act_all + warp_k * (2 * STRIDE_Q);
                for (int q = 0; q < QUADS_PER_SLAB; ++q) {
                    if (q % 3 == 0) bs.maybe_refill(slab_u32);
                    BatchVec<BATCH>* act_ptr = my_act + (q & 1) * STRIDE_Q;
                    int x_off = slab_k_base + (q << 2) + (v3_is_hi << 1);
                    if (lane < 18) {
                        BatchVec<BATCH> val;
                        #pragma unroll
                        for (int b = 0; b < BATCH; ++b) {
                            val.set(b, fmaf(v3_c0, to_float(x_rot[b * K + x_off]), v3_c1 * to_float(x_rot[b * K + x_off + 1])));
                        }
                        act_ptr[v3_is_hi * 10 + v3_pair] = val;
                    }
                    __syncwarp();
                    uint32_t entry = smem_dec_lut[bs.lo & 0x3FFu];
                    bs.advance(entry >> 8);
                    act_ptr[entry & 0xFu].add_to(slab_acc);
                    act_ptr[10 + ((entry >> 4) & 0xFu)].add_to(slab_acc);
                }
            }

            int grp = ks / slabs_per_group;
            float sc = scales_transposed ? __half2float(scales[grp * M + m]) : __half2float(scales[m * num_groups + grp]);
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) total_acc[b] = fmaf(slab_acc[b], sc, total_acc[b]);
            __syncwarp();
        }
    }

    if constexpr (WARPS_K > 1) {
        __syncthreads();
        float* smem_red = reinterpret_cast<float*>(smem_slabs_base);
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) smem_red[(warp_k * BATCH + b) * WARP_SIZE + lane] = total_acc[b];
        __syncthreads();
        if (warp_k == 0) {
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) total_acc[b] += smem_red[(w * BATCH + b) * WARP_SIZE + lane];
            }
        }
    }

    if (warp_k == 0) {
        if (grid_split_k > 1) {
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) splitk_partials[(sk * BATCH + b) * M + m] = total_acc[b];
            return;
        }
        if (R > 0 && U != nullptr && v_out != nullptr) {
            constexpr int red_bytes = ((WARPS_K * BATCH * WARP_SIZE * 4 + 15) & ~15);
            __half* smem_u = reinterpret_cast<__half*>(smem_slabs_base + red_bytes);
            apply_svd_epilogue_warp<BATCH>(total_acc, U, v_out, row_tile, lane, R, smem_u);
        }
        float b_val = (bias != nullptr) ? to_float(bias[m]) : 0.0f;
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) y_out[b * M + m] = from_float<scalar_t>(total_acc[b] + b_val);
    }
}

// Split-K Reduction + SVD Epilogue Kernel

template <typename scalar_t, int BATCH>
__global__ void splitk_epilogue_kernel(
    const float* __restrict__ splitk_partials,
    const __half* __restrict__ U,
    const float* __restrict__ v_out,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ y_out,
    int M, int R, int grid_split_k
) {
    constexpr int EPI_WARPS = 4;
    constexpr int u_bytes = WARP_M * R_CHUNK * 2;
    __shared__ uint8_t smem_epi[EPI_WARPS * u_bytes];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_tile = blockIdx.x * EPI_WARPS + warp_id;
    if (row_tile >= (M >> 5)) return;

    int m = row_tile * WARP_M + lane;
    float acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) acc[b] = 0.0f;

    for (int sk = 0; sk < grid_split_k; ++sk) {
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) acc[b] += splitk_partials[(sk * BATCH + b) * M + m];
    }

    if (R > 0 && U != nullptr && v_out != nullptr) {
        __half* smem_u = reinterpret_cast<__half*>(smem_epi + warp_id * u_bytes);
        apply_svd_epilogue_warp<BATCH>(acc, U, v_out, row_tile, lane, R, smem_u);
    }

    float b_val = (bias != nullptr) ? to_float(bias[m]) : 0.0f;
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) y_out[b * M + m] = from_float<scalar_t>(acc[b] + b_val);
}

// Fast GPU Decompression Kernel (.elut -> dense [M, K] alpha * T)

template <typename scalar_t>
__global__ void entrolut_decompress_kernel(
    const uint8_t* __restrict__ bitstream_data, const uint32_t* __restrict__ slab_offsets,
    const uint16_t* __restrict__ thread_byte_offs, const uint16_t* __restrict__ dec_lut,
    const __half* __restrict__ scales, scalar_t* __restrict__ w_out,
    int M, int K, int num_groups, int slabs_per_group,
    int slab_stride_bytes, bool scales_transposed, bool apply_scales
) {
    extern __shared__ uint8_t smem_raw[];
    const int lane = threadIdx.x & 31;
    const int row_tile = blockIdx.x; const int ks = blockIdx.y;
    const int num_k_slabs = K >> 9; const int m = row_tile * WARP_M + lane;
    uint16_t* smem_dec_lut = reinterpret_cast<uint16_t*>(smem_raw);
    uint8_t* smem_slab = smem_raw + 2048;
    {
        const uint4* src = reinterpret_cast<const uint4*>(dec_lut);
        uint4* dst = reinterpret_cast<uint4*>(smem_dec_lut);
        for (int i = lane; i < 128; i += WARP_SIZE) dst[i] = src[i];
    }
    uint32_t s0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks];
    uint32_t e0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks + 1];
    issue_slab_copy(smem_slab, bitstream_data + s0, e0 - s0, lane);
    cp_async_commit(); cp_async_wait<0>(); __syncwarp();

    const uint32_t* slab_u32 = reinterpret_cast<const uint32_t*>(smem_slab);
    BitStreamState bs;
    bs.init(slab_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * WARP_SIZE + lane]);

    float sc = 1.0f;
    if (apply_scales) {
        int grp = ks / slabs_per_group;
        sc = scales_transposed ? __half2float(scales[grp * M + m]) : __half2float(scales[m * num_groups + grp]);
    }
    scalar_t* row_out = w_out + static_cast<int64_t>(m) * K + ks * SLAB_K;
    for (int q = 0; q < QUADS_PER_SLAB; ++q) {
        if (q % 3 == 0) bs.maybe_refill(slab_u32);
        uint32_t entry = smem_dec_lut[bs.lo & 0x3FFu];
        bs.advance(entry >> 7);
        float t0, t1, t2, t3;
        sym_to_trits(static_cast<int>(entry & 0x7Fu), t0, t1, t2, t3);
        store_4_floats(row_out + (q << 2), t0 * sc, t1 * sc, t2 * sc, t3 * sc);
    }
}

// Host C++ Launchers

static inline int align16(int x) { return (x + 15) & ~15; }

static inline int get_max_optin_smem() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cached, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (cached <= 0) cached = 49152;
    }
    return cached;
}

template <typename KernelT>
static inline void ensure_smem_attribute_cached(KernelT kernel, int smem_bytes, int& cached_max) {
    if (smem_bytes > 48 * 1024 && smem_bytes > cached_max) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        cached_max = smem_bytes;
    }
}

template <typename scalar_t>
void launch_fwht_256(const scalar_t* x, scalar_t* x_rot, int total_rows, int K, cudaStream_t stream) {
    int total_blocks_256 = total_rows * (K / H_BLOCK);
    fwht_256_kernel<scalar_t><<<(total_blocks_256 + 3) / 4, 128, 0, stream>>>(x, x_rot, total_blocks_256);
}

template <typename scalar_t, int BATCH>
void launch_fwht_and_vproj_b(
    const scalar_t* x, const __half* V, scalar_t* x_rot, float* v_out,
    int K, int R, bool x_already_rotated, cudaStream_t stream
) {
    cudaMemsetAsync(v_out, 0, static_cast<size_t>(BATCH * R) * sizeof(float), stream);
    fwht_and_vproj_atomic_kernel<scalar_t, BATCH><<<K / H_BLOCK, 256, 0, stream>>>(
        x, V, x_rot, v_out, K, R, x_already_rotated
    );
}

template <typename scalar_t>
void launch_fwht_and_vproj(
    const scalar_t* x, const __half* V, scalar_t* x_rot, float* v_out,
    int B, int K, int R, bool x_already_rotated, cudaStream_t stream
) {
    switch (B) {
        case 1: launch_fwht_and_vproj_b<scalar_t, 1>(x, V, x_rot, v_out, K, R, x_already_rotated, stream); break;
        case 2: launch_fwht_and_vproj_b<scalar_t, 2>(x, V, x_rot, v_out, K, R, x_already_rotated, stream); break;
        case 3: launch_fwht_and_vproj_b<scalar_t, 3>(x, V, x_rot, v_out, K, R, x_already_rotated, stream); break;
        case 4: launch_fwht_and_vproj_b<scalar_t, 4>(x, V, x_rot, v_out, K, R, x_already_rotated, stream); break;
        default: break;
    }
}

template <typename scalar_t, int BATCH, bool EXACT_15BIT>
void launch_fwht_quant_vproj_dp4a_bi(
    const scalar_t* x, const __half* V,
    uint2* qx_i15, uint32_t* qx_i8, float4* slab_meta,
    float* v_part, float* v_out, uint32_t* v_counters,
    int K, int R, bool x_already_rotated, cudaStream_t stream
) {
    int v_split = (R > 0) ? std::min(4, (R + 7) / 8) : 1;
    fwht_quant_vproj_dp4a_kernel<scalar_t, BATCH, EXACT_15BIT><<<dim3(K / SLAB_K, v_split, 1), 256, 0, stream>>>(
        x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated
    );
}

template <typename scalar_t>
void launch_fwht_quant_vproj_dp4a(
    const scalar_t* x, const __half* V,
    uint2* qx_i15, uint32_t* qx_i8, float4* slab_meta,
    float* v_part, float* v_out, uint32_t* v_counters,
    int B, int K, int R, bool exact_15bit, bool x_already_rotated, cudaStream_t stream
) {
    if (exact_15bit) {
        switch (B) {
            case 1: launch_fwht_quant_vproj_dp4a_bi<scalar_t, 1, true>(x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
            case 2: launch_fwht_quant_vproj_dp4a_bi<scalar_t, 2, true>(x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
            case 3: launch_fwht_quant_vproj_dp4a_bi<scalar_t, 3, true>(x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
            case 4: launch_fwht_quant_vproj_dp4a_bi<scalar_t, 4, true>(x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
            case 5: launch_fwht_quant_vproj_dp4a_bi<scalar_t, 5, true>(x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
            default: break;
        }
    } else {
        switch (B) {
            case 1: launch_fwht_quant_vproj_dp4a_bi<scalar_t, 1, false>(x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
            case 2: launch_fwht_quant_vproj_dp4a_bi<scalar_t, 2, false>(x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
            case 3: launch_fwht_quant_vproj_dp4a_bi<scalar_t, 3, false>(x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
            case 4: launch_fwht_quant_vproj_dp4a_bi<scalar_t, 4, false>(x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
            case 5: launch_fwht_quant_vproj_dp4a_bi<scalar_t, 5, false>(x, V, qx_i15, qx_i8, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
            default: break;
        }
    }
}

template <typename scalar_t, int BATCH, bool EXACT_15BIT, int WARPS_K>
void launch_dp4a_wk_impl(
    const uint2* qx_i15, const uint32_t* qx_i8, const float4* slab_meta,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dp4a_lut32, const __half* scales,
    const __half* U, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, uint32_t* tile_counters,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, int lut_mode, int lut_words, bool scales_transposed, int grid_split_k, cudaStream_t stream
) {
    int lut_bytes = lut_words * 4;
    int slab_stride = align16(max_slab_bytes) + 32;
    int main_smem = lut_bytes + WARPS_K * slab_stride;
    int red_bytes = align16(WARPS_K * BATCH * WARP_SIZE * 4);
    int epi_smem = lut_bytes + red_bytes + ((R > 0) ? (WARP_M * R_CHUNK * 2) : 0);
    int smem_bytes = std::max(main_smem, epi_smem);

    static int cached_max_smem = 0;
    auto kernel = entrolut_gemv_dp4a_wk_kernel<scalar_t, BATCH, EXACT_15BIT, WARPS_K>;
    ensure_smem_attribute_cached(kernel, smem_bytes, cached_max_smem);

    int num_row_tiles = M / WARP_M;
    kernel<<<dim3(num_row_tiles, grid_split_k, 1), WARPS_K * WARP_SIZE, smem_bytes, stream>>>(
        qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dp4a_lut32,
        scales, U, v_out, bias, y_out, splitk_partials, tile_counters,
        M, K, num_groups, slabs_per_group, R, slab_stride, lut_mode, lut_words, scales_transposed
    );
}

template <typename scalar_t, int BATCH, bool EXACT_15BIT>
void launch_dp4a_dispatch(
    const uint2* qx_i15, const uint32_t* qx_i8, const float4* slab_meta,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dp4a_lut32, const __half* scales,
    const __half* U, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, uint32_t* tile_counters,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, int lut_mode, int lut_words, bool scales_transposed, int mode, int split_k_param, cudaStream_t stream
) {
    int max_smem = get_max_optin_smem();
    int lut_bytes = lut_words * 4;
    int slab_stride = align16(max_slab_bytes) + 32;
    int num_k_slabs = K / SLAB_K;

    if (mode == 0) {
        // True WARPS_M = 4 shared-LUT CTA (48 warps/SM, single-launch split-K)
        constexpr int WARPS_M = 4;
        int gsk = std::max(1, std::min(split_k_param, num_k_slabs));
        int main_smem = lut_bytes + WARPS_M * slab_stride;
        int epi_smem = (R > 0) ? (lut_bytes + WARPS_M * WARP_M * R_CHUNK * 2) : lut_bytes;
        int smem_bytes = std::max(main_smem, epi_smem);
        static int cached_max_smem = 0;
        auto kernel = entrolut_gemv_dp4a_wm_kernel<scalar_t, BATCH, EXACT_15BIT, WARPS_M>;
        ensure_smem_attribute_cached(kernel, smem_bytes, cached_max_smem);
        int num_row_tiles = M / WARP_M;
        kernel<<<dim3((num_row_tiles + WARPS_M - 1) / WARPS_M, gsk, 1), WARPS_M * WARP_SIZE, smem_bytes, stream>>>(
            qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dp4a_lut32,
            scales, U, v_out, bias, y_out, splitk_partials, tile_counters,
            M, K, num_groups, slabs_per_group, R, slab_stride, lut_mode, lut_words, scales_transposed
        );
        return;
    }

    if (mode == 2) {
        int gsk = std::max(1, std::min(split_k_param, num_k_slabs));
        launch_dp4a_wk_impl<scalar_t, BATCH, EXACT_15BIT, 2>(
            qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dp4a_lut32,
            scales, U, v_out, bias, y_out, splitk_partials, tile_counters,
            M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, gsk, stream
        );
        return;
    }

    int wk = split_k_param;
    if (wk >= 8 && (lut_bytes + 8 * slab_stride) > max_smem) wk = 5;
    if (wk >= 5 && (lut_bytes + 5 * slab_stride) > max_smem) wk = 4;
    if (wk >= 4 && (lut_bytes + 4 * slab_stride) > max_smem) wk = 2;

    if (wk >= 8) launch_dp4a_wk_impl<scalar_t, BATCH, EXACT_15BIT, 8>(qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dp4a_lut32, scales, U, v_out, bias, y_out, nullptr, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, 1, stream);
    else if (wk >= 5) launch_dp4a_wk_impl<scalar_t, BATCH, EXACT_15BIT, 5>(qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dp4a_lut32, scales, U, v_out, bias, y_out, nullptr, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, 1, stream);
    else if (wk >= 4) launch_dp4a_wk_impl<scalar_t, BATCH, EXACT_15BIT, 4>(qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dp4a_lut32, scales, U, v_out, bias, y_out, nullptr, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, 1, stream);
    else if (wk >= 2) launch_dp4a_wk_impl<scalar_t, BATCH, EXACT_15BIT, 2>(qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dp4a_lut32, scales, U, v_out, bias, y_out, nullptr, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, 1, stream);
    else launch_dp4a_wk_impl<scalar_t, BATCH, EXACT_15BIT, 1>(qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dp4a_lut32, scales, U, v_out, bias, y_out, nullptr, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, 1, stream);
}

template <typename scalar_t, int BATCH, bool ILP2, int WARPS_K>
void launch_fast_wk_impl(
    const scalar_t* x_rot, const uint8_t* bitstream_data,
    const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dec_lut32, const __half* scales,
    const __half* U, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed, int grid_split_k, cudaStream_t stream
) {
    constexpr int BUFS_PER_WARP = ILP2 ? 2 : 1;
    int slab_stride = align16(max_slab_bytes) + 16;
    int main_smem = 4096 + WARPS_K * BUFS_PER_WARP * slab_stride;
    int red_bytes = align16(WARPS_K * BATCH * WARP_SIZE * 4);
    int epi_smem = 4096 + red_bytes + ((grid_split_k == 1 && R > 0) ? (WARP_M * R_CHUNK * 2) : 0);
    int smem_bytes = std::max(main_smem, epi_smem);

    static int cached_max_smem = 0;
    auto kernel = entrolut_gemv_fast_kernel<scalar_t, BATCH, ILP2, WARPS_K>;
    ensure_smem_attribute_cached(kernel, smem_bytes, cached_max_smem);

    int num_row_tiles = M / WARP_M;
    kernel<<<dim3(num_row_tiles, grid_split_k, 1), WARPS_K * WARP_SIZE, smem_bytes, stream>>>(
        x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32,
        scales, U, v_out, bias, y_out, splitk_partials,
        M, K, num_groups, slabs_per_group, R, slab_stride, scales_transposed
    );
    if (grid_split_k > 1) {
        splitk_epilogue_kernel<scalar_t, BATCH><<<(num_row_tiles + 3) / 4, 128, 0, stream>>>(
            splitk_partials, U, v_out, bias, y_out, M, R, grid_split_k
        );
    }
}

template <typename scalar_t, int BATCH, bool ILP2>
void launch_fast_dispatch(
    const scalar_t* x_rot, const uint8_t* bitstream_data,
    const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dec_lut32, const __half* scales,
    const __half* U, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed, int mode, int split_k_param, cudaStream_t stream
) {
    int max_smem = get_max_optin_smem();
    constexpr int BUFS_PER_WARP = ILP2 ? 2 : 1;
    int slab_stride = align16(max_slab_bytes) + 16;
    int num_k_slabs = K / SLAB_K;

    if (mode == 2 || mode == 0) {
        int gsk = std::max(1, std::min(split_k_param, num_k_slabs));
        if (mode == 0) launch_fast_wk_impl<scalar_t, BATCH, ILP2, 1>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U, v_out, bias, y_out, splitk_partials, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, gsk, stream);
        else launch_fast_wk_impl<scalar_t, BATCH, ILP2, 2>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U, v_out, bias, y_out, splitk_partials, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, gsk, stream);
        return;
    }

    int wk = split_k_param;
    if (wk >= 8 && (4096 + 8 * BUFS_PER_WARP * slab_stride) > max_smem) wk = 5;
    if (wk >= 5 && (4096 + 5 * BUFS_PER_WARP * slab_stride) > max_smem) wk = 4;
    if (wk >= 4 && (4096 + 4 * BUFS_PER_WARP * slab_stride) > max_smem) wk = 2;

    if (wk >= 8) launch_fast_wk_impl<scalar_t, BATCH, ILP2, 8>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else if (wk >= 5) launch_fast_wk_impl<scalar_t, BATCH, ILP2, 5>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else if (wk >= 4) launch_fast_wk_impl<scalar_t, BATCH, ILP2, 4>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else if (wk >= 2) launch_fast_wk_impl<scalar_t, BATCH, ILP2, 2>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else launch_fast_wk_impl<scalar_t, BATCH, ILP2, 1>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
}

template <typename scalar_t, int BATCH, int VARIANT, int WARPS_K>
void launch_actlut_wk_impl(
    const scalar_t* x_rot, const uint8_t* bitstream_data,
    const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint16_t* dec_lut, const __half* scales,
    const __half* U, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed, int grid_split_k, cudaStream_t stream
) {
    int slab_stride = align16(max_slab_bytes) + 16;
    int act_bytes = 0;
    if constexpr (VARIANT == 0) act_bytes = WARPS_K * 2 * 84 * static_cast<int>(sizeof(BatchVec<BATCH>));
    else if constexpr (VARIANT == 2) act_bytes = WARPS_K * 2 * 44 * static_cast<int>(sizeof(BatchVec<BATCH>));
    else if constexpr (VARIANT == 3) act_bytes = WARPS_K * 2 * 20 * static_cast<int>(sizeof(BatchVec<BATCH>));
    int main_smem = 2048 + WARPS_K * 2 * slab_stride + act_bytes;
    int red_bytes = align16(WARPS_K * BATCH * WARP_SIZE * 4);
    int epi_smem = 2048 + red_bytes + ((grid_split_k == 1 && R > 0) ? (WARP_M * R_CHUNK * 2) : 0);
    int smem_bytes = std::max(main_smem, epi_smem);
    static int cached_max_smem = 0;
    auto kernel = entrolut_gemv_actlut_wk_kernel<scalar_t, BATCH, VARIANT, WARPS_K>;
    ensure_smem_attribute_cached(kernel, smem_bytes, cached_max_smem);
    int num_row_tiles = M / WARP_M;
    kernel<<<dim3(num_row_tiles, grid_split_k, 1), WARPS_K * WARP_SIZE, smem_bytes, stream>>>(
        x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut,
        scales, U, v_out, bias, y_out, splitk_partials,
        M, K, num_groups, slabs_per_group, R, slab_stride, scales_transposed
    );
    if (grid_split_k > 1) {
        splitk_epilogue_kernel<scalar_t, BATCH><<<(num_row_tiles + 3) / 4, 128, 0, stream>>>(
            splitk_partials, U, v_out, bias, y_out, M, R, grid_split_k
        );
    }
}

template <typename scalar_t, int BATCH, int VARIANT>
void launch_actlut_dispatch(
    const scalar_t* x_rot, const uint8_t* bitstream_data,
    const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint16_t* dec_lut, const __half* scales,
    const __half* U, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed, int mode, int split_k_param, cudaStream_t stream
) {
    int max_smem = get_max_optin_smem();
    int slab_stride = align16(max_slab_bytes) + 16;
    int num_k_slabs = K / SLAB_K;
    if (mode == 0) {
        constexpr int WARPS_M = 4;
        int gsk = std::max(1, std::min(split_k_param, num_k_slabs));
        int act_bytes = 0;
        if constexpr (VARIANT == 0) act_bytes = 2 * 3 * 84 * static_cast<int>(sizeof(BatchVec<BATCH>));
        else if constexpr (VARIANT == 2) act_bytes = 2 * 3 * 44 * static_cast<int>(sizeof(BatchVec<BATCH>));
        else if constexpr (VARIANT == 3) act_bytes = 2 * 3 * 20 * static_cast<int>(sizeof(BatchVec<BATCH>));
        int smem_bytes = std::max(2048 + WARPS_M * 2 * slab_stride + act_bytes, (gsk == 1 && R > 0) ? (2048 + WARPS_M * WARP_M * R_CHUNK * 2) : 2048);
        if (smem_bytes > max_smem) {
            launch_actlut_wk_impl<scalar_t, BATCH, VARIANT, 2>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
            return;
        }
        static int cached_max_smem = 0;
        auto kernel = entrolut_gemv_actlut_wm_kernel<scalar_t, BATCH, VARIANT, WARPS_M>;
        ensure_smem_attribute_cached(kernel, smem_bytes, cached_max_smem);
        int num_row_tiles = M / WARP_M;
        kernel<<<dim3((num_row_tiles + WARPS_M - 1) / WARPS_M, gsk, 1), WARPS_M * WARP_SIZE, smem_bytes, stream>>>(
            x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut, scales, U, v_out, bias, y_out, splitk_partials,
            M, K, num_groups, slabs_per_group, R, slab_stride, scales_transposed
        );
        if (gsk > 1) splitk_epilogue_kernel<scalar_t, BATCH><<<(num_row_tiles + 3) / 4, 128, 0, stream>>>(splitk_partials, U, v_out, bias, y_out, M, R, gsk);
        return;
    }
    if (mode == 2) {
        int gsk = std::max(1, std::min(split_k_param, num_k_slabs));
        launch_actlut_wk_impl<scalar_t, BATCH, VARIANT, 2>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut, scales, U, v_out, bias, y_out, splitk_partials, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, gsk, stream);
        return;
    }
    int wk = split_k_param;
    int act_per_w = (VARIANT == 0) ? (2 * 84 * 16) : ((VARIANT == 2) ? (2 * 44 * 16) : 0);
    if (wk >= 8 && (2048 + 8 * (2 * slab_stride + act_per_w)) > max_smem) wk = 5;
    if (wk >= 5 && (2048 + 5 * (2 * slab_stride + act_per_w)) > max_smem) wk = 4;
    if (wk >= 4 && (2048 + 4 * (2 * slab_stride + act_per_w)) > max_smem) wk = 2;
    if (wk >= 8) launch_actlut_wk_impl<scalar_t, BATCH, VARIANT, 8>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else if (wk >= 5) launch_actlut_wk_impl<scalar_t, BATCH, VARIANT, 5>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else if (wk >= 4) launch_actlut_wk_impl<scalar_t, BATCH, VARIANT, 4>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else if (wk >= 2) launch_actlut_wk_impl<scalar_t, BATCH, VARIANT, 2>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else launch_actlut_wk_impl<scalar_t, BATCH, VARIANT, 1>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, dec_lut, scales, U, v_out, bias, y_out, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
}

template <typename scalar_t, int BATCH>
void launch_gemv_dispatch_variant(
    const scalar_t* x_rot, const uint2* qx_i15, const uint32_t* qx_i8, const float4* slab_meta,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const void* dec_lut_raw, const __half* scales,
    const __half* U, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, uint32_t* tile_counters,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, int lut_mode, int lut_words, bool scales_transposed,
    int variant, int mode, int split_k_param, cudaStream_t stream
) {
    const uint16_t* lut16 = reinterpret_cast<const uint16_t*>(dec_lut_raw);
    const uint32_t* lut32 = reinterpret_cast<const uint32_t*>(dec_lut_raw);
    switch (variant) {
        case 0: launch_actlut_dispatch<scalar_t, BATCH, 0>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, lut16, scales, U, v_out, bias, y_out, splitk_partials, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 1: launch_actlut_dispatch<scalar_t, BATCH, 1>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, lut16, scales, U, v_out, bias, y_out, splitk_partials, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 2: launch_actlut_dispatch<scalar_t, BATCH, 2>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, lut16, scales, U, v_out, bias, y_out, splitk_partials, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 3: launch_actlut_dispatch<scalar_t, BATCH, 3>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, lut16, scales, U, v_out, bias, y_out, splitk_partials, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 4: launch_fast_dispatch<scalar_t, BATCH, false>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, lut32, scales, U, v_out, bias, y_out, splitk_partials, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 5: launch_fast_dispatch<scalar_t, BATCH, true>(x_rot, bitstream_data, slab_offsets, thread_byte_offs, lut32, scales, U, v_out, bias, y_out, splitk_partials, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 6: launch_dp4a_dispatch<scalar_t, BATCH, true>(qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, lut32, scales, U, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, mode, split_k_param, stream); break;
        case 7: launch_dp4a_dispatch<scalar_t, BATCH, false>(qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, lut32, scales, U, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, mode, split_k_param, stream); break;
        default: break;
    }
}

template <typename scalar_t>
void launch_entrolut_gemv(
    const scalar_t* x_rot, const uint2* qx_i15, const uint32_t* qx_i8, const float4* slab_meta,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const void* dec_lut_raw, const __half* scales,
    const __half* U, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, uint32_t* tile_counters,
    int B, int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, int lut_mode, int lut_words, bool scales_transposed,
    int variant, int mode, int split_k_param, cudaStream_t stream
) {
    switch (B) {
        case 1: launch_gemv_dispatch_variant<scalar_t, 1>(x_rot, qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut_raw, scales, U, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, variant, mode, split_k_param, stream); break;
        case 2: launch_gemv_dispatch_variant<scalar_t, 2>(x_rot, qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut_raw, scales, U, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, variant, mode, split_k_param, stream); break;
        case 3: launch_gemv_dispatch_variant<scalar_t, 3>(x_rot, qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut_raw, scales, U, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, variant, mode, split_k_param, stream); break;
        case 4: launch_gemv_dispatch_variant<scalar_t, 4>(x_rot, qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut_raw, scales, U, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, variant, mode, split_k_param, stream); break;
        case 5: {
            const uint32_t* lut32 = reinterpret_cast<const uint32_t*>(dec_lut_raw);
            if (variant == 6) {
                launch_dp4a_dispatch<scalar_t, 5, true>(qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, lut32, scales, U, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, mode, split_k_param, stream);
            } else if (variant == 7) {
                launch_dp4a_dispatch<scalar_t, 5, false>(qx_i15, qx_i8, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, lut32, scales, U, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, lut_mode, lut_words, scales_transposed, mode, split_k_param, stream);
            }
            break;
        }
        default: break;
    }
}

template <typename scalar_t>
void launch_entrolut_decompress(
    const uint8_t* bitstream_data, const uint32_t* slab_offsets,
    const uint16_t* thread_byte_offs, const uint16_t* dec_lut,
    const __half* scales, scalar_t* w_out,
    int M, int K, int num_groups, int slabs_per_group,
    int max_slab_bytes, bool scales_transposed, bool apply_scales, cudaStream_t stream
) {
    int slab_stride = align16(max_slab_bytes) + 16;
    int smem_bytes = 2048 + slab_stride;
    static int cached_max_smem = 0;
    auto kernel = entrolut_decompress_kernel<scalar_t>;
    ensure_smem_attribute_cached(kernel, smem_bytes, cached_max_smem);
    kernel<<<dim3(M / WARP_M, K / SLAB_K, 1), WARP_SIZE, smem_bytes, stream>>>(
        bitstream_data, slab_offsets, thread_byte_offs, dec_lut,
        scales, w_out, M, K, num_groups, slabs_per_group, slab_stride, scales_transposed, apply_scales
    );
}

template void launch_fwht_256<__half>(const __half*, __half*, int, int, cudaStream_t);
template void launch_fwht_256<__nv_bfloat16>(const __nv_bfloat16*, __nv_bfloat16*, int, int, cudaStream_t);
template void launch_fwht_and_vproj<__half>(const __half*, const __half*, __half*, float*, int, int, int, bool, cudaStream_t);
template void launch_fwht_and_vproj<__nv_bfloat16>(const __nv_bfloat16*, const __half*, __nv_bfloat16*, float*, int, int, int, bool, cudaStream_t);
template void launch_fwht_quant_vproj_dp4a<__half>(const __half*, const __half*, uint2*, uint32_t*, float4*, float*, float*, uint32_t*, int, int, int, bool, bool, cudaStream_t);
template void launch_fwht_quant_vproj_dp4a<__nv_bfloat16>(const __nv_bfloat16*, const __half*, uint2*, uint32_t*, float4*, float*, float*, uint32_t*, int, int, int, bool, bool, cudaStream_t);
template void launch_entrolut_gemv<__half>(const __half*, const uint2*, const uint32_t*, const float4*, const uint8_t*, const uint32_t*, const uint16_t*, const void*, const __half*, const __half*, const float*, const __half*, __half*, float*, uint32_t*, int, int, int, int, int, int, int, int, int, bool, int, int, int, cudaStream_t);
template void launch_entrolut_gemv<__nv_bfloat16>(const __nv_bfloat16*, const uint2*, const uint32_t*, const float4*, const uint8_t*, const uint32_t*, const uint16_t*, const void*, const __half*, const __half*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float*, uint32_t*, int, int, int, int, int, int, int, int, int, bool, int, int, int, cudaStream_t);
template void launch_entrolut_decompress<__half>(const uint8_t*, const uint32_t*, const uint16_t*, const uint16_t*, const __half*, __half*, int, int, int, int, int, bool, bool, cudaStream_t);
template void launch_entrolut_decompress<__nv_bfloat16>(const uint8_t*, const uint32_t*, const uint16_t*, const uint16_t*, const __half*, __nv_bfloat16*, int, int, int, int, int, bool, bool, cudaStream_t);

} // namespace entrolut
