// EntroLUT single-launch fused CUDA GEMV kernels (slab_k=1024, 4 KB Super-LUT, INT8/FP16 SVD, B=1..5).
// Supports zero-skip (ctz/rle85) and lockstep shifted-ternary DP4A decoding.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <algorithm>

namespace entrolut {

constexpr int V2_WARP_SIZE = 32;
constexpr int V2_WARP_M = 32;
constexpr int V2_SLAB_K = 1024;
constexpr int V2_QUADS_PER_SLAB = 256;
constexpr int V2_H_BLOCK = 256;
constexpr int V2_R_CHUNK = 32;

// Constant 81-entry packed signed int8 trit table for DP4A (only 324 bytes)
// Digit encoding: 0 -> 0 (0x00), 1 -> +1 (0x01), 2 -> -1 (0xFF)
// sym = d0 + 3*d1 + 9*d2 + 27*d3; sym 0 == 0x00000000u (branchless zero-skip no-op)

__device__ __forceinline__ int32_t v2_sym_to_dp4a_trits(int sym) {
    constexpr uint32_t d2b[3] = {0x00u, 0x01u, 0xFFu};
    int d0 = sym % 3;
    int d1 = (sym / 3) % 3;
    int d2 = (sym / 9) % 3;
    int d3 = sym / 27;
    return static_cast<int32_t>(d2b[d0] | (d2b[d1] << 8) | (d2b[d2] << 16) | (d2b[d3] << 24));
}

// Helpers

template <typename T>
__device__ __forceinline__ float v2_to_float(T x);

template <>
__device__ __forceinline__ float v2_to_float<__half>(__half x) { return __half2float(x); }

template <>
__device__ __forceinline__ float v2_to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T v2_from_float(float x);

template <>
__device__ __forceinline__ __half v2_from_float<__half>(float x) { return __float2half_rn(x); }

template <>
__device__ __forceinline__ __nv_bfloat16 v2_from_float<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

template <typename T>
__device__ __forceinline__ void v2_load_8_floats(const T* ptr, float v[8]);

template <>
__device__ __forceinline__ void v2_load_8_floats<__half>(const __half* ptr, float v[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
}

template <>
__device__ __forceinline__ void v2_load_8_floats<__nv_bfloat16>(const __nv_bfloat16* ptr, float v[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
}

__device__ __forceinline__ float v2_dot4_i8_f4(uint32_t w, float4 xf, float acc) {
    float v0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu));
    float v1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu));
    float v2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu));
    float v3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu));
    return fmaf(v0, xf.x, fmaf(v1, xf.y, fmaf(v2, xf.z, fmaf(v3, xf.w, acc))));
}

__device__ __forceinline__ float v2_load_f32_cg(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ float4 v2_load_f32x4_cg(const float* ptr) {
    float4 val;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w) : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint32_t v2_load_u32_acq(const uint32_t* ptr) {
    uint32_t val;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
#else
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
#endif
    return val;
}

__device__ __forceinline__ void v2_cp_async_16(void* smem_dst, const void* gmem_src) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void v2_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void v2_cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void v2_issue_slab_copy(uint8_t* smem_dst, const uint8_t* gmem_src, uint32_t nbytes, int lane) {
    uint32_t nvec = nbytes >> 4;
    for (uint32_t i = lane; i < nvec; i += V2_WARP_SIZE) {
        v2_cp_async_16(smem_dst + (i << 4), gmem_src + (i << 4));
    }
}

__device__ __forceinline__ void v2_fwht_256_warp_inplace(float v[8], int lane) {
    float a0 = v[0] + v[1], b0 = v[0] - v[1];
    float a1 = v[2] + v[3], b1 = v[2] - v[3];
    float a2 = v[4] + v[5], b2 = v[4] - v[5];
    float a3 = v[6] + v[7], b3 = v[6] - v[7];

    float c0 = a0 + a1, d0 = a0 - a1;
    float c1 = b0 + b1, d1 = b0 - b1;
    float c2 = a2 + a3, d2 = a2 - a3;
    float c3 = b2 + b3, d3 = b2 - b3;

    v[0] = c0 + c2; v[1] = c1 + c3; v[2] = d0 + d2; v[3] = d1 + d3;
    v[4] = c0 - c2; v[5] = c1 - c3; v[6] = d0 - d2; v[7] = d1 - d3;

    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float inv_sqrt_256 = 0.0625f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sqrt_256;
}

struct V2BitStreamState {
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

constexpr int v2_align16_ce(int x) { return (x + 15) & ~15; }
static inline int v2_align16(int x) { return (x + 15) & ~15; }

template <int BATCH, bool EXACT_15BIT, bool ZERO_SKIP>
constexpr int v2_smem_qx_bytes() {
    if constexpr (ZERO_SKIP) {
        if constexpr (EXACT_15BIT) {
            return v2_align16_ce((V2_QUADS_PER_SLAB + 1) * BATCH * 8);
        } else {
            if constexpr (BATCH == 1) return v2_align16_ce((V2_QUADS_PER_SLAB + 1) * 4);
            else if constexpr (BATCH == 2) return v2_align16_ce((V2_QUADS_PER_SLAB + 1) * 8);
            else if constexpr (BATCH <= 4) return v2_align16_ce((V2_QUADS_PER_SLAB + 1) * 16);
            else return v2_align16_ce((V2_QUADS_PER_SLAB + 1) * 16) + v2_align16_ce((V2_QUADS_PER_SLAB + 1) * 4);
        }
    } else {
        if constexpr (EXACT_15BIT) {
            return v2_align16_ce(BATCH * V2_QUADS_PER_SLAB * 8);
        } else {
            return v2_align16_ce(BATCH * V2_QUADS_PER_SLAB * 4);
        }
    }
}

template <int BATCH, bool EXACT_15BIT>
__device__ __forceinline__ void v2_load_smem_qx_skip(
    uint8_t* smem_qx_raw,
    const uint2* __restrict__ qx_i15,
    const uint32_t* __restrict__ qx_i8,
    const uint32_t* __restrict__ qx_i8_b4,
    int ks,
    int tid,
    int stride
) {
    const int slab_q_base = ks * V2_QUADS_PER_SLAB;
    if constexpr (EXACT_15BIT) {
        uint2* dst = reinterpret_cast<uint2*>(smem_qx_raw);
        const uint2* src = qx_i15 + slab_q_base * BATCH;
        const int total = V2_QUADS_PER_SLAB * BATCH;
        for (int i = tid; i < total; i += stride) dst[i] = src[i];
        for (int b = tid; b < BATCH; b += stride) dst[total + b] = make_uint2(0u, 0u);
    } else {
        if constexpr (BATCH == 1) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(smem_qx_raw);
            const uint4* src4 = reinterpret_cast<const uint4*>(qx_i8 + slab_q_base);
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            for (int i = tid; i < 64; i += stride) dst4[i] = src4[i];
            if (tid == 0) dst[256] = 0u;
        } else if constexpr (BATCH == 2) {
            uint2* dst = reinterpret_cast<uint2*>(smem_qx_raw);
            const uint4* src4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint2*>(qx_i8) + slab_q_base);
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            for (int i = tid; i < 128; i += stride) dst4[i] = src4[i];
            if (tid == 0) dst[256] = make_uint2(0u, 0u);
        } else if constexpr (BATCH <= 4) {
            uint4* dst = reinterpret_cast<uint4*>(smem_qx_raw);
            const uint4* src = reinterpret_cast<const uint4*>(qx_i8) + slab_q_base;
            for (int i = tid; i < 256; i += stride) dst[i] = src[i];
            if (tid == 0) dst[256] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint4* dst = reinterpret_cast<uint4*>(smem_qx_raw);
            const uint4* src = reinterpret_cast<const uint4*>(qx_i8) + slab_q_base;
            for (int i = tid; i < 256; i += stride) dst[i] = src[i];
            if (tid == 0) dst[256] = make_uint4(0u, 0u, 0u, 0u);
            uint32_t* dst_b4 = reinterpret_cast<uint32_t*>(smem_qx_raw + v2_align16_ce((V2_QUADS_PER_SLAB + 1) * 16));
            const uint4* src_b4 = reinterpret_cast<const uint4*>(qx_i8_b4 + slab_q_base);
            uint4* dst_b4_4 = reinterpret_cast<uint4*>(dst_b4);
            for (int i = tid; i < 64; i += stride) dst_b4_4[i] = src_b4[i];
            if (tid == 0) dst_b4[256] = 0u;
        }
    }
}

static inline int v2_get_max_optin_smem() {
    static int cached = 0;
    if (cached == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cached, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (cached <= 0) cached = 49152;
    }
    return cached;
}

template <typename KernelT>
static inline void v2_ensure_smem_attribute_cached(KernelT kernel, int smem_bytes, int& cached_max) {
    if (smem_bytes > 48 * 1024 && smem_bytes > cached_max) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        cached_max = smem_bytes;
    }
}

// Fused SVD Epilogue supporting BOTH FP16 U and INT8 U (+ per-row u_scale[M])
// Uses `ld.global.cg` for `v_out` -> L1-coherent in single-launch fused mode

template <int BATCH, bool UV_INT8>
__device__ __forceinline__ void v2_apply_svd_epilogue_warp(
    float acc[BATCH],
    const void* __restrict__ U_raw,
    const __half* __restrict__ u_scale,
    const float* __restrict__ v_out,
    int row_tile,
    int lane,
    int R,
    uint8_t* smem_u_raw
) {
    if (R <= 0 || U_raw == nullptr || v_out == nullptr) return;
    const int m_base = row_tile * V2_WARP_M;
    const int m = m_base + lane;

    if constexpr (UV_INT8) {
        const int8_t* U = reinterpret_cast<const int8_t*>(U_raw);
        const float usc = __half2float(u_scale[m]);
        float u_acc[BATCH];
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) u_acc[b] = 0.0f;

        if (R <= V2_R_CHUNK && ((R & 3) == 0)) {
            int total_vec = (V2_WARP_M * R) >> 4;
            const uint4* src = reinterpret_cast<const uint4*>(U + m_base * R);
            uint4* dst = reinterpret_cast<uint4*>(smem_u_raw);
            for (int i = lane; i < total_vec; i += V2_WARP_SIZE) dst[i] = src[i];
            __syncwarp();
            const uint32_t* u_row_u32 = reinterpret_cast<const uint32_t*>(smem_u_raw + lane * R);
            int r_words = R >> 2;
            for (int rw = 0; rw < r_words; ++rw) {
                uint32_t uw = u_row_u32[rw];
                int r = rw << 2;
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    float4 vv = v2_load_f32x4_cg(v_out + b * R + r);
                    u_acc[b] = v2_dot4_i8_f4(uw, vv, u_acc[b]);
                }
            }
        } else {
            int8_t* smem_u = reinterpret_cast<int8_t*>(smem_u_raw);
            for (int r0 = 0; r0 < R; r0 += V2_R_CHUNK) {
                int r_len = (R - r0 < V2_R_CHUNK) ? (R - r0) : V2_R_CHUNK;
                for (int row = 0; row < V2_WARP_M; ++row) {
                    if (lane < r_len) smem_u[row * V2_R_CHUNK + lane] = U[(m_base + row) * R + (r0 + lane)];
                }
                __syncwarp();
                const int8_t* u_row = smem_u + lane * V2_R_CHUNK;
                for (int rr = 0; rr < r_len; ++rr) {
                    float u_val = static_cast<float>(u_row[rr]);
                    int r = r0 + rr;
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) u_acc[b] = fmaf(u_val, v2_load_f32_cg(v_out + b * R + r), u_acc[b]);
                }
                __syncwarp();
            }
        }
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) acc[b] = fmaf(u_acc[b], usc, acc[b]);
    } else {
        const __half* U = reinterpret_cast<const __half*>(U_raw);
        __half* smem_u = reinterpret_cast<__half*>(smem_u_raw);
        if (R <= V2_R_CHUNK && ((R & 7) == 0)) {
            int total_vec = (V2_WARP_M * R) >> 3;
            const uint4* src = reinterpret_cast<const uint4*>(U + m_base * R);
            uint4* dst = reinterpret_cast<uint4*>(smem_u);
            for (int i = lane; i < total_vec; i += V2_WARP_SIZE) dst[i] = src[i];
            __syncwarp();
            const __half* u_row = smem_u + lane * R;
            for (int r = 0; r < R; ++r) {
                float u_val = __half2float(u_row[r]);
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) acc[b] = fmaf(u_val, v2_load_f32_cg(v_out + b * R + r), acc[b]);
            }
        } else {
            for (int r0 = 0; r0 < R; r0 += V2_R_CHUNK) {
                int r_len = (R - r0 < V2_R_CHUNK) ? (R - r0) : V2_R_CHUNK;
                for (int row = 0; row < V2_WARP_M; ++row) {
                    if (lane < r_len) smem_u[row * V2_R_CHUNK + lane] = U[(m_base + row) * R + (r0 + lane)];
                }
                __syncwarp();
                const __half* u_row = smem_u + lane * V2_R_CHUNK;
                for (int rr = 0; rr < r_len; ++rr) {
                    float u_val = __half2float(u_row[rr]);
                    int r = r0 + rr;
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) acc[b] = fmaf(u_val, v2_load_f32_cg(v_out + b * R + r), acc[b]);
                }
                __syncwarp();
            }
        }
    }
}

// Two-Launch Helper Kernel 1 (used by modes 0, 1, 2)

template <typename scalar_t, int BATCH, bool EXACT_15BIT, bool ZERO_SKIP, bool UV_INT8>
__global__ void __launch_bounds__(256, 2) fwht_quant_vproj_v2_kernel(
    const scalar_t* __restrict__ x,
    const void* __restrict__ V_raw,
    const __half* __restrict__ v_scale,
    uint2* __restrict__ qx_i15,
    uint32_t* __restrict__ qx_i8,
    uint32_t* __restrict__ qx_i8_b4,
    float4* __restrict__ slab_meta,
    float* __restrict__ v_part,
    float* __restrict__ v_out,
    uint32_t* __restrict__ v_counters,
    int K,
    int R,
    bool x_already_rotated
) {
    __shared__ float smem_xrot[BATCH][V2_SLAB_K];
    __shared__ float smem_amax[BATCH][4];
    __shared__ int smem_sum[BATCH][8];
    __shared__ int s_is_last;

    const int ks = blockIdx.x;
    const int vy = blockIdx.y;
    const int num_k_slabs = gridDim.x;
    const int v_split = gridDim.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int slab_k_base = ks * V2_SLAB_K;

    for (int blk = warp_id; blk < 4 * BATCH; blk += 8) {
        int b = blk >> 2;
        int qtr = blk & 3;
        int col_base = slab_k_base + qtr * V2_H_BLOCK + lane * 8;
        float xv[8];
        v2_load_8_floats(x + b * K + col_base, xv);
        if (!x_already_rotated) v2_fwht_256_warp_inplace(xv, lane);
        float local_max = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_xrot[b][qtr * V2_H_BLOCK + lane * 8 + i] = xv[i];
            if (vy == 0) local_max = fmaxf(local_max, fabsf(xv[i]));
        }
        if (vy == 0) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
            if (lane == 0) smem_amax[b][qtr] = local_max;
        }
    }
    __syncthreads();

    if (vy == 0) {
        const int q = tid;
        if constexpr (EXACT_15BIT) {
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float amax = fmaxf(fmaxf(smem_amax[b][0], smem_amax[b][1]), fmaxf(smem_amax[b][2], smem_amax[b][3]));
                float inv_scale = (amax > 1e-12f) ? (16256.0f / amax) : 0.0f;
                float4 xf = *reinterpret_cast<const float4*>(&smem_xrot[b][q * 4]);
                float xv4[4] = {xf.x, xf.y, xf.z, xf.w};
                uint32_t p_hi = 0u, p_lo = 0u;
                int qsum = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int qv = __float2int_rn(xv4[i] * inv_scale);
                    qv = max(-16256, min(16256, qv));
                    int hi = (qv >= 0) ? ((qv + 64) >> 7) : -((-qv + 64) >> 7);
                    int lo = qv - (hi * 128);
                    qsum += qv;
                    p_hi |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(hi))) << (i * 8);
                    p_lo |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lo))) << (i * 8);
                }
                if constexpr (ZERO_SKIP) {
                    qx_i15[(ks * V2_QUADS_PER_SLAB + q) * BATCH + b] = make_uint2(p_hi, p_lo);
                } else {
                    qx_i15[(b * num_k_slabs + ks) * V2_QUADS_PER_SLAB + q] = make_uint2(p_hi, p_lo);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                    if (lane == 0) smem_sum[b][warp_id] = qsum;
                }
            }
        } else {
            uint32_t p_hi_arr[BATCH];
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float amax = fmaxf(fmaxf(smem_amax[b][0], smem_amax[b][1]), fmaxf(smem_amax[b][2], smem_amax[b][3]));
                float inv_scale = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                float4 xf = *reinterpret_cast<const float4*>(&smem_xrot[b][q * 4]);
                float xv4[4] = {xf.x, xf.y, xf.z, xf.w};
                uint32_t p_hi = 0u;
                int hisum = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int hi = __float2int_rn(xv4[i] * inv_scale);
                    hi = max(-127, min(127, hi));
                    hisum += hi;
                    p_hi |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(hi))) << (i * 8);
                }
                p_hi_arr[b] = p_hi;
                if constexpr (!ZERO_SKIP) {
                    qx_i8[(b * num_k_slabs + ks) * V2_QUADS_PER_SLAB + q] = p_hi;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) hisum += __shfl_xor_sync(0xffffffffu, hisum, off);
                    if (lane == 0) smem_sum[b][warp_id] = hisum;
                }
            }
            if constexpr (ZERO_SKIP) {
                int q_idx = ks * V2_QUADS_PER_SLAB + q;
                if constexpr (BATCH == 1) qx_i8[q_idx] = p_hi_arr[0];
                else if constexpr (BATCH == 2) reinterpret_cast<uint2*>(qx_i8)[q_idx] = make_uint2(p_hi_arr[0], p_hi_arr[1]);
                else if constexpr (BATCH == 3) reinterpret_cast<uint4*>(qx_i8)[q_idx] = make_uint4(p_hi_arr[0], p_hi_arr[1], p_hi_arr[2], 0u);
                else if constexpr (BATCH == 4) reinterpret_cast<uint4*>(qx_i8)[q_idx] = make_uint4(p_hi_arr[0], p_hi_arr[1], p_hi_arr[2], p_hi_arr[3]);
                else if constexpr (BATCH == 5) {
                    reinterpret_cast<uint4*>(qx_i8)[q_idx] = make_uint4(p_hi_arr[0], p_hi_arr[1], p_hi_arr[2], p_hi_arr[3]);
                    qx_i8_b4[q_idx] = p_hi_arr[4];
                }
            }
        }
        if constexpr (!ZERO_SKIP) __syncthreads();
        if (tid < BATCH) {
            int b = tid;
            float amax = fmaxf(fmaxf(smem_amax[b][0], smem_amax[b][1]), fmaxf(smem_amax[b][2], smem_amax[b][3]));
            int tot = 0;
            if constexpr (!ZERO_SKIP) {
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += smem_sum[b][w];
            }
            if constexpr (EXACT_15BIT) {
                slab_meta[b * num_k_slabs + ks] = make_float4((amax > 1e-12f) ? (amax / 16256.0f) : 0.0f, static_cast<float>(tot), 0.0f, 0.0f);
            } else {
                slab_meta[b * num_k_slabs + ks] = make_float4((amax > 1e-12f) ? (amax / 127.0f) : 0.0f, 0.0f, static_cast<float>(tot), 0.0f);
            }
        }
    }

    if (R > 0 && V_raw != nullptr && v_out != nullptr) {
        const int r_stride = v_split * 8;
        for (int r = vy * 8 + warp_id; r < R; r += r_stride) {
            float sums[BATCH];
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) sums[b] = 0.0f;

            if constexpr (UV_INT8) {
                const int8_t* V_row = reinterpret_cast<const int8_t*>(V_raw) + r * K + slab_k_base;
                uint4 raw0 = *reinterpret_cast<const uint4*>(V_row + lane * 16);
                uint4 raw1 = *reinterpret_cast<const uint4*>(V_row + 512 + lane * 16);
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    const float4* x0 = reinterpret_cast<const float4*>(&smem_xrot[b][lane * 16]);
                    const float4* x1 = reinterpret_cast<const float4*>(&smem_xrot[b][512 + lane * 16]);
                    float s = 0.0f;
                    s = v2_dot4_i8_f4(raw0.x, x0[0], s);
                    s = v2_dot4_i8_f4(raw0.y, x0[1], s);
                    s = v2_dot4_i8_f4(raw0.z, x0[2], s);
                    s = v2_dot4_i8_f4(raw0.w, x0[3], s);
                    s = v2_dot4_i8_f4(raw1.x, x1[0], s);
                    s = v2_dot4_i8_f4(raw1.y, x1[1], s);
                    s = v2_dot4_i8_f4(raw1.z, x1[2], s);
                    s = v2_dot4_i8_f4(raw1.w, x1[3], s);
                    sums[b] = s;
                }
            } else {
                const __half* V_row = reinterpret_cast<const __half*>(V_raw) + r * K + slab_k_base;
                #pragma unroll
                for (int qtr = 0; qtr < 4; ++qtr) {
                    float vr[8];
                    v2_load_8_floats(V_row + qtr * V2_H_BLOCK + lane * 8, vr);
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        const float4* xf = reinterpret_cast<const float4*>(&smem_xrot[b][qtr * V2_H_BLOCK + lane * 8]);
                        float4 a = xf[0], c = xf[1];
                        float s = sums[b];
                        s = fmaf(vr[0], a.x, fmaf(vr[1], a.y, fmaf(vr[2], a.z, fmaf(vr[3], a.w, s))));
                        s = fmaf(vr[4], c.x, fmaf(vr[5], c.y, fmaf(vr[6], c.z, fmaf(vr[7], c.w, s))));
                        sums[b] = s;
                    }
                }
            }

            float vsc = UV_INT8 ? __half2float(v_scale[r]) : 1.0f;
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float s = sums[b];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                if (lane == 0) {
                    if (num_k_slabs == 1) v_out[b * R + r] = s * vsc;
                    else v_part[(ks * BATCH + b) * R + r] = s;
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
                    float vsc = UV_INT8 ? __half2float(v_scale[r]) : 1.0f;
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        float acc = 0.0f;
                        for (int s = lane; s < num_k_slabs; s += V2_WARP_SIZE) acc += v2_load_f32_cg(&v_part[(s * BATCH + b) * R + r]);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                        if (lane == 0) v_out[b * R + r] = acc * vsc;
                    }
                }
            }
        }
    }
}

// Slab decoders (SLAB_K = 1024 = 256 quads)
// Mode A (ZERO_SKIP == true): Compact 4 KB 32-bit Super-LUT (`uint32[1024]` + `smem_trits[81]`) + SMEM `smem_qx`
// Mode B (ZERO_SKIP == false): Lockstep 256-quad shifted-ternary DP4A (supports BOTH SMEM & GMEM `qx`)

template <int BATCH, bool EXACT_15BIT, bool ZERO_SKIP, bool QX_IN_SMEM>
__device__ __forceinline__ void decode_slab_v2_dp4a(
    V2BitStreamState& bs,
    const uint32_t* __restrict__ smem_slab_u32,
    const uint32_t* __restrict__ smem_lut32,
    const int32_t* __restrict__ smem_trits,
    const uint8_t* __restrict__ smem_qx_raw,
    const uint2* __restrict__ gmem_qx_i15,
    const uint32_t* __restrict__ gmem_qx_i8,
    const float4* __restrict__ slab_meta_gmem,
    const float* __restrict__ slab_scale_smem,
    const float* __restrict__ slab_sum_smem,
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

    if constexpr (ZERO_SKIP) {
        int q = 0;
        if constexpr (EXACT_15BIT) {
            const uint2* smem_q15 = reinterpret_cast<const uint2*>(smem_qx_raw);
            while (__any_sync(0xffffffffu, q < V2_QUADS_PER_SLAB)) {
                if (q < V2_QUADS_PER_SLAB) bs.maybe_refill(smem_slab_u32);
                #pragma unroll
                for (int step = 0; step < 3; ++step) {
                    bool active = (q < V2_QUADS_PER_SLAB);
                    uint32_t e = smem_lut32[active ? (bs.lo & 0x3FFu) : 0u];
                    bs.advance(active ? (e >> 24) : 0u);
                    int t = smem_trits[e & 0xFFu];
                    int q_load = min(q + static_cast<int>((e >> 8) & 0xFFu), V2_QUADS_PER_SLAB);
                    const uint2* qptr = smem_q15 + q_load * BATCH;
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        uint2 qv = qptr[b];
                        acc_hi[b] = __dp4a(t, static_cast<int>(qv.x), acc_hi[b]);
                        acc_lo[b] = __dp4a(t, static_cast<int>(qv.y), acc_lo[b]);
                    }
                    q += static_cast<int>((e >> 16) & 0xFFu);
                }
            }
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float x_scale = QX_IN_SMEM ? slab_scale_smem[b] : __ldg(slab_meta_gmem + b * num_k_slabs + ks).x;
                float raw_dot = static_cast<float>(acc_hi[b] * 128 + acc_lo[b]);
                total_acc[b] = fmaf(raw_dot, x_scale * sc_alpha, total_acc[b]);
            }
        } else {
            const uint32_t* smem_q1 = reinterpret_cast<const uint32_t*>(smem_qx_raw);
            const uint2* smem_q2 = reinterpret_cast<const uint2*>(smem_qx_raw);
            const uint4* smem_q4 = reinterpret_cast<const uint4*>(smem_qx_raw);
            const uint32_t* smem_qb4 = reinterpret_cast<const uint32_t*>(
                smem_qx_raw + v2_align16_ce((V2_QUADS_PER_SLAB + 1) * 16)
            );
            while (__any_sync(0xffffffffu, q < V2_QUADS_PER_SLAB)) {
                if (q < V2_QUADS_PER_SLAB) bs.maybe_refill(smem_slab_u32);
                #pragma unroll
                for (int step = 0; step < 3; ++step) {
                    bool active = (q < V2_QUADS_PER_SLAB);
                    uint32_t e = smem_lut32[active ? (bs.lo & 0x3FFu) : 0u];
                    bs.advance(active ? (e >> 24) : 0u);
                    int t = smem_trits[e & 0xFFu];
                    int q_load = min(q + static_cast<int>((e >> 8) & 0xFFu), V2_QUADS_PER_SLAB);
                    if constexpr (BATCH == 1) {
                        acc_hi[0] = __dp4a(t, static_cast<int>(smem_q1[q_load]), acc_hi[0]);
                    } else if constexpr (BATCH == 2) {
                        uint2 q01 = smem_q2[q_load];
                        acc_hi[0] = __dp4a(t, static_cast<int>(q01.x), acc_hi[0]);
                        acc_hi[1] = __dp4a(t, static_cast<int>(q01.y), acc_hi[1]);
                    } else if constexpr (BATCH == 3) {
                        uint4 q03 = smem_q4[q_load];
                        acc_hi[0] = __dp4a(t, static_cast<int>(q03.x), acc_hi[0]);
                        acc_hi[1] = __dp4a(t, static_cast<int>(q03.y), acc_hi[1]);
                        acc_hi[2] = __dp4a(t, static_cast<int>(q03.z), acc_hi[2]);
                    } else if constexpr (BATCH == 4) {
                        uint4 q03 = smem_q4[q_load];
                        acc_hi[0] = __dp4a(t, static_cast<int>(q03.x), acc_hi[0]);
                        acc_hi[1] = __dp4a(t, static_cast<int>(q03.y), acc_hi[1]);
                        acc_hi[2] = __dp4a(t, static_cast<int>(q03.z), acc_hi[2]);
                        acc_hi[3] = __dp4a(t, static_cast<int>(q03.w), acc_hi[3]);
                    } else if constexpr (BATCH == 5) {
                        uint4 q03 = smem_q4[q_load];
                        int q4 = static_cast<int>(smem_qb4[q_load]);
                        acc_hi[0] = __dp4a(t, static_cast<int>(q03.x), acc_hi[0]);
                        acc_hi[1] = __dp4a(t, static_cast<int>(q03.y), acc_hi[1]);
                        acc_hi[2] = __dp4a(t, static_cast<int>(q03.z), acc_hi[2]);
                        acc_hi[3] = __dp4a(t, static_cast<int>(q03.w), acc_hi[3]);
                        acc_hi[4] = __dp4a(t, q4, acc_hi[4]);
                    }
                    q += static_cast<int>((e >> 16) & 0xFFu);
                }
            }
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float x_scale = QX_IN_SMEM ? slab_scale_smem[b] : __ldg(slab_meta_gmem + b * num_k_slabs + ks).x;
                total_acc[b] = fmaf(static_cast<float>(acc_hi[b]), x_scale * sc_alpha, total_acc[b]);
            }
        }
    } else {
        // Lockstep 256-quad shifted-ternary DP4A (zero warp divergence, reads SMEM when QX_IN_SMEM)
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
            auto load_i15_2 = [&](int q, uint32_t qh0[BATCH], uint32_t ql0[BATCH], uint32_t qh1[BATCH], uint32_t ql1[BATCH]) {
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    uint4 v;
                    if constexpr (QX_IN_SMEM) {
                        const uint2* sq = reinterpret_cast<const uint2*>(smem_qx_raw) + b * V2_QUADS_PER_SLAB + q;
                        v = *reinterpret_cast<const uint4*>(sq);
                    } else {
                        v = __ldg(reinterpret_cast<const uint4*>(gmem_qx_i15 + (b * num_k_slabs + ks) * V2_QUADS_PER_SLAB + q));
                    }
                    qh0[b] = v.x; ql0[b] = v.y; qh1[b] = v.z; ql1[b] = v.w;
                }
            };
            uint32_t qh0[BATCH], ql0[BATCH], qh1[BATCH], ql1[BATCH];
            for (int g = 0; g < 42; ++g) {
                int q0 = g * 6;
                load_i15_2(q0, qh0, ql0, qh1, ql1); step_i15(qh0, ql0); step_i15(qh1, ql1);
                load_i15_2(q0 + 2, qh0, ql0, qh1, ql1); step_i15(qh0, ql0); bs.maybe_refill(smem_slab_u32); step_i15(qh1, ql1);
                load_i15_2(q0 + 4, qh0, ql0, qh1, ql1); step_i15(qh0, ql0); step_i15(qh1, ql1); bs.maybe_refill(smem_slab_u32);
            }
            load_i15_2(252, qh0, ql0, qh1, ql1); step_i15(qh0, ql0); step_i15(qh1, ql1);
            load_i15_2(254, qh0, ql0, qh1, ql1); step_i15(qh0, ql0); bs.maybe_refill(smem_slab_u32); step_i15(qh1, ql1);

            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float x_scale, x_sum;
                if constexpr (QX_IN_SMEM) { x_scale = slab_scale_smem[b]; x_sum = slab_sum_smem[b]; }
                else { float4 meta = __ldg(slab_meta_gmem + b * num_k_slabs + ks); x_scale = meta.x; x_sum = meta.y; }
                float raw_dot = static_cast<float>(acc_hi[b] * 128 + acc_lo[b]) - x_sum;
                total_acc[b] = fmaf(raw_dot, x_scale * sc_alpha, total_acc[b]);
            }
        } else {
            auto step_i8 = [&](const int qv[BATCH]) {
                uint32_t e = smem_lut32[bs.lo & 0x3FFu];
                bs.advance(e >> 28);
                int u = static_cast<int>(e & 0x0FFFFFFFu);
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) acc_hi[b] = __dp4a(u, qv[b], acc_hi[b]);
            };
            auto load_q4 = [&](int q, int qv0[BATCH], int qv1[BATCH], int qv2[BATCH], int qv3[BATCH]) {
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    uint4 v;
                    if constexpr (QX_IN_SMEM) {
                        const uint32_t* sq = reinterpret_cast<const uint32_t*>(smem_qx_raw) + b * V2_QUADS_PER_SLAB + q;
                        v = *reinterpret_cast<const uint4*>(sq);
                    } else {
                        v = __ldg(reinterpret_cast<const uint4*>(gmem_qx_i8 + (b * num_k_slabs + ks) * V2_QUADS_PER_SLAB + q));
                    }
                    qv0[b] = static_cast<int>(v.x); qv1[b] = static_cast<int>(v.y);
                    qv2[b] = static_cast<int>(v.z); qv3[b] = static_cast<int>(v.w);
                }
            };
            int qv0[BATCH], qv1[BATCH], qv2[BATCH], qv3[BATCH];
            for (int g = 0; g < 21; ++g) {
                int q0 = g * 12;
                load_q4(q0, qv0, qv1, qv2, qv3);
                step_i8(qv0); step_i8(qv1); step_i8(qv2); bs.maybe_refill(smem_slab_u32); step_i8(qv3);
                load_q4(q0 + 4, qv0, qv1, qv2, qv3);
                step_i8(qv0); step_i8(qv1); bs.maybe_refill(smem_slab_u32); step_i8(qv2); step_i8(qv3);
                load_q4(q0 + 8, qv0, qv1, qv2, qv3);
                step_i8(qv0); bs.maybe_refill(smem_slab_u32); step_i8(qv1); step_i8(qv2); step_i8(qv3); bs.maybe_refill(smem_slab_u32);
            }
            load_q4(252, qv0, qv1, qv2, qv3);
            step_i8(qv0); step_i8(qv1); step_i8(qv2); bs.maybe_refill(smem_slab_u32); step_i8(qv3);

            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float x_scale, x_sum;
                if constexpr (QX_IN_SMEM) { x_scale = slab_scale_smem[b]; x_sum = slab_sum_smem[b]; }
                else { float4 meta = __ldg(slab_meta_gmem + b * num_k_slabs + ks); x_scale = meta.x; x_sum = meta.z; }
                float raw_dot = static_cast<float>(acc_hi[b]) - x_sum;
                total_acc[b] = fmaf(raw_dot, x_scale * sc_alpha, total_acc[b]);
            }
        }
    }
}

// Single-launch fused `wm4` (FWHT + Quant + V@x + Decode + Split-K + U@v + Bias)
// - 1D Grid: [0.. v_total - 1] = `v_ctas` (launched FIRST at t=0, deadlock-free)
// [v_total.. v_total + num_m_ctas * gsk - 1] = GEMV CTAs (4 warps/CTA = 128 threads)
// - ZERO Kernel 1 ZERO global qx/slab_meta traffic overlapped FWHT & V@x_rot
// - Compact 4 KB LUT + 336 B trits + 1 KB qx + 4 * 3.1 KB slabs = 17.8 KB SMEM -> 5 CTAs/SM (1 WAVE)

template <typename scalar_t, int BATCH, bool EXACT_15BIT, bool ZERO_SKIP, bool UV_INT8>
__global__ void __launch_bounds__(128, (BATCH >= 5) ? 4 : ((BATCH >= 3) ? 5 : 8))
entrolut_gemv_v2_fused_wm_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ bitstream_data,
    const uint32_t* __restrict__ slab_offsets,
    const uint16_t* __restrict__ thread_byte_offs,
    const uint32_t* __restrict__ dec_lut32,
    const __half* __restrict__ scales,
    const void* __restrict__ U_raw,
    const void* __restrict__ V_raw,
    const __half* __restrict__ u_scale,
    const __half* __restrict__ v_scale,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ y_out,
    float* __restrict__ splitk_partials,
    float* __restrict__ v_part,
    float* __restrict__ v_out,
    uint32_t* __restrict__ tile_counters,
    uint32_t* __restrict__ v_counters,
    uint32_t* __restrict__ v_ready,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int slab_stride_bytes, bool scales_transposed, bool x_already_rotated,
    int num_m_ctas, int grid_split_k, int v_split, int v_gsk
) {
    extern __shared__ uint8_t smem_raw[];

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;   // 0..127
    const int warp_id = tid >> 5;  // 0..3
    const int lane = tid & 31;     // 0..31
    const int num_k_slabs = K >> 10;
    const int v_total = (R > 0) ? (v_split * v_gsk) : 0;

    // PATH A: Concurrent V @ x_rot CTAs (dispatched FIRST at t = 0.0 us)
    if (bid < v_total) {
        __shared__ int s_is_last;
        float* smem_xrot = reinterpret_cast<float*>(smem_raw);
        float* smem_vacc = smem_xrot + BATCH * V2_SLAB_K;

        const int vy = bid % v_split;
        const int vsk = bid / v_split;
        const int ks_begin = (vsk * num_k_slabs) / v_gsk;
        const int ks_end = ((vsk + 1) * num_k_slabs) / v_gsk;
        const int r_stride = v_split * 4;

        for (int i = tid; i < R * BATCH; i += 128) smem_vacc[i] = 0.0f;
        __syncthreads();

        for (int ks = ks_begin; ks < ks_end; ++ks) {
            const int slab_k_base = ks * V2_SLAB_K;
            // 4 warps = 4 quarters of 256 -> exact 1 quarter per warp
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float xv[8];
                v2_load_8_floats(x + b * K + slab_k_base + warp_id * V2_H_BLOCK + lane * 8, xv);
                if (!x_already_rotated) v2_fwht_256_warp_inplace(xv, lane);
                float* dst = smem_xrot + b * V2_SLAB_K + warp_id * V2_H_BLOCK + lane * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[i] = xv[i];
            }
            __syncthreads();

            for (int r = vy * 4 + warp_id; r < R; r += r_stride) {
                float sums[BATCH];
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) sums[b] = 0.0f;

                if constexpr (UV_INT8) {
                    const int8_t* V_row = reinterpret_cast<const int8_t*>(V_raw) + r * K + slab_k_base;
                    uint4 raw0 = *reinterpret_cast<const uint4*>(V_row + lane * 16);
                    uint4 raw1 = *reinterpret_cast<const uint4*>(V_row + 512 + lane * 16);
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        const float4* x0 = reinterpret_cast<const float4*>(smem_xrot + b * V2_SLAB_K + lane * 16);
                        const float4* x1 = reinterpret_cast<const float4*>(smem_xrot + b * V2_SLAB_K + 512 + lane * 16);
                        float s = 0.0f;
                        s = v2_dot4_i8_f4(raw0.x, x0[0], s);
                        s = v2_dot4_i8_f4(raw0.y, x0[1], s);
                        s = v2_dot4_i8_f4(raw0.z, x0[2], s);
                        s = v2_dot4_i8_f4(raw0.w, x0[3], s);
                        s = v2_dot4_i8_f4(raw1.x, x1[0], s);
                        s = v2_dot4_i8_f4(raw1.y, x1[1], s);
                        s = v2_dot4_i8_f4(raw1.z, x1[2], s);
                        s = v2_dot4_i8_f4(raw1.w, x1[3], s);
                        sums[b] = s;
                    }
                } else {
                    const __half* V_row = reinterpret_cast<const __half*>(V_raw) + r * K + slab_k_base;
                    #pragma unroll
                    for (int qtr = 0; qtr < 4; ++qtr) {
                        float vr[8];
                        v2_load_8_floats(V_row + qtr * V2_H_BLOCK + lane * 8, vr);
                        #pragma unroll
                        for (int b = 0; b < BATCH; ++b) {
                            const float4* xf = reinterpret_cast<const float4*>(smem_xrot + b * V2_SLAB_K + qtr * V2_H_BLOCK + lane * 8);
                            float4 a = xf[0], c = xf[1];
                            float s = sums[b];
                            s = fmaf(vr[0], a.x, fmaf(vr[1], a.y, fmaf(vr[2], a.z, fmaf(vr[3], a.w, s))));
                            s = fmaf(vr[4], c.x, fmaf(vr[5], c.y, fmaf(vr[6], c.z, fmaf(vr[7], c.w, s))));
                            sums[b] = s;
                        }
                    }
                }
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    float s = sums[b];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                    if (lane == 0) smem_vacc[r * BATCH + b] += s;
                }
            }
            if (ks + 1 < ks_end) __syncthreads();
        }
        __syncwarp();

        if (v_gsk == 1) {
            for (int r = vy * 4 + warp_id; r < R; r += r_stride) {
                float vsc = UV_INT8 ? __half2float(v_scale[r]) : 1.0f;
                if (lane < BATCH) {
                    v_out[lane * R + r] = smem_vacc[r * BATCH + lane] * vsc;
                }
            }
            __syncthreads();
            __threadfence();
            if (tid == 0) atomicAdd(&v_ready[0], 1u);
        } else {
            for (int r = vy * 4 + warp_id; r < R; r += r_stride) {
                if (lane < BATCH) {
                    v_part[(vsk * BATCH + lane) * R + r] = smem_vacc[r * BATCH + lane];
                }
            }
            __syncthreads();
            __threadfence();
            if (tid == 0) {
                uint32_t old = atomicAdd(&v_counters[vy], 1u);
                int last = (old == static_cast<uint32_t>(v_gsk - 1)) ? 1 : 0;
                if (last) v_counters[vy] = 0u;
                s_is_last = last;
            }
            __syncthreads();
            if (s_is_last) {
                for (int r = vy * 4 + warp_id; r < R; r += r_stride) {
                    float vsc = UV_INT8 ? __half2float(v_scale[r]) : 1.0f;
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b) {
                        float acc = 0.0f;
                        for (int s = lane; s < v_gsk; s += V2_WARP_SIZE) acc += v2_load_f32_cg(&v_part[(s * BATCH + b) * R + r]);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                        if (lane == 0) v_out[b * R + r] = acc * vsc;
                    }
                }
                __syncthreads();
                __threadfence();
                if (tid == 0) atomicAdd(&v_ready[0], 1u);
            }
        }
        return;
    }

    // PATH B: Fused GEMV CTAs (In-CTA FWHT + Quant overlapped with cp.async)
    __shared__ float smem_amax[BATCH][4];
    __shared__ float smem_scale[BATCH];
    __shared__ int smem_sum[BATCH][4];
    __shared__ float smem_sum_f[BATCH];

    const int g_bid = bid - v_total;
    const int m_cta = g_bid % num_m_ctas;
    const int sk = g_bid / num_m_ctas;

    const int num_row_tiles = M >> 5;
    const int row_tile = m_cta * 4 + warp_id;
    const bool valid_warp = (row_tile < num_row_tiles);
    const int m = row_tile * V2_WARP_M + lane;

    const int ks_begin = (sk * num_k_slabs) / grid_split_k;
    const int ks_end = ((sk + 1) * num_k_slabs) / grid_split_k;
    const int num_my_slabs = (ks_end > ks_begin) ? (ks_end - ks_begin) : 0;

    constexpr int lut_bytes = 4096;
    constexpr int trits_bytes = ZERO_SKIP ? v2_align16_ce(81 * 4) : 0;  // 336 B
    constexpr int qx_bytes = v2_smem_qx_bytes<BATCH, EXACT_15BIT, ZERO_SKIP>();

    uint32_t* smem_lut32 = reinterpret_cast<uint32_t*>(smem_raw);
    int32_t* smem_trits = reinterpret_cast<int32_t*>(smem_raw + lut_bytes);
    uint8_t* smem_qx_ptr = smem_raw + lut_bytes + trits_bytes;
    uint8_t* smem_slabs_base = smem_qx_ptr + qx_bytes;
    uint8_t* my_slab = smem_slabs_base + warp_id * slab_stride_bytes;
    const uint32_t* my_slab_u32 = reinterpret_cast<const uint32_t*>(my_slab);

    // Load 4 KB LUT + 324 B trits cooperatively across all 128 threads
    {
        const uint4* src = reinterpret_cast<const uint4*>(dec_lut32);
        uint4* dst = reinterpret_cast<uint4*>(smem_lut32);
        for (int i = tid; i < 256; i += 128) dst[i] = src[i];
        if constexpr (ZERO_SKIP) {
            if (tid < 81) smem_trits[tid] = v2_sym_to_dp4a_trits(tid);
        }
    }

    float total_acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) total_acc[b] = 0.0f;

    for (int idx = 0; idx < num_my_slabs; ++idx) {
        const int ks = ks_begin + idx;
        const int slab_k_base = ks * V2_SLAB_K;

        // Step 1: Fire cp.async HBM weight fetch IMMEDIATELY
        if (valid_warp) {
            uint32_t s0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks];
            uint32_t e0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks + 1];
            v2_issue_slab_copy(my_slab, bitstream_data + s0, e0 - s0, lane);
            v2_cp_async_commit();
        }

        // Step 2: OVERLAPPED in-CTA FWHT_256 + Quant directly into smem_qx
        // Each warp `warp_id in 0..3` computes quarter `warp_id` (256 floats -> 2 quads per lane)
        float xv[BATCH][8];
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            v2_load_8_floats(x + b * K + slab_k_base + warp_id * V2_H_BLOCK + lane * 8, xv[b]);
            if (!x_already_rotated) v2_fwht_256_warp_inplace(xv[b], lane);
            float local_max = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(xv[b][i]));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
            if (lane == 0) smem_amax[b][warp_id] = local_max;
        }
        __syncthreads();

        const int q0 = warp_id * 64 + lane * 2;
        const int q1 = q0 + 1;

        if constexpr (EXACT_15BIT) {
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float amax = fmaxf(fmaxf(smem_amax[b][0], smem_amax[b][1]), fmaxf(smem_amax[b][2], smem_amax[b][3]));
                float inv_scale = (amax > 1e-12f) ? (16256.0f / amax) : 0.0f;
                int qsum = 0;
                uint2 qq[2];
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    uint32_t p_hi = 0u, p_lo = 0u;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int qv = __float2int_rn(xv[b][pair * 4 + i] * inv_scale);
                        qv = max(-16256, min(16256, qv));
                        int hi = (qv >= 0) ? ((qv + 64) >> 7) : -((-qv + 64) >> 7);
                        int lo = qv - (hi * 128);
                        qsum += qv;
                        p_hi |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(hi))) << (i * 8);
                        p_lo |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lo))) << (i * 8);
                    }
                    qq[pair] = make_uint2(p_hi, p_lo);
                }
                uint2* sq15 = reinterpret_cast<uint2*>(smem_qx_ptr);
                if constexpr (ZERO_SKIP) {
                    sq15[q0 * BATCH + b] = qq[0];
                    sq15[q1 * BATCH + b] = qq[1];
                    if (tid == 0) sq15[V2_QUADS_PER_SLAB * BATCH + b] = make_uint2(0u, 0u);
                } else {
                    sq15[b * V2_QUADS_PER_SLAB + q0] = qq[0];
                    sq15[b * V2_QUADS_PER_SLAB + q1] = qq[1];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                    if (lane == 0) smem_sum[b][warp_id] = qsum;
                }
            }
        } else {
            uint32_t p0_arr[BATCH], p1_arr[BATCH];
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float amax = fmaxf(fmaxf(smem_amax[b][0], smem_amax[b][1]), fmaxf(smem_amax[b][2], smem_amax[b][3]));
                float inv_scale = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                int hisum = 0;
                uint32_t p0 = 0u, p1 = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int h0 = max(-127, min(127, __float2int_rn(xv[b][i] * inv_scale)));
                    int h1 = max(-127, min(127, __float2int_rn(xv[b][4 + i] * inv_scale)));
                    hisum += h0 + h1;
                    p0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h0))) << (i * 8);
                    p1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h1))) << (i * 8);
                }
                p0_arr[b] = p0; p1_arr[b] = p1;
                if constexpr (!ZERO_SKIP) {
                    uint32_t* sq = reinterpret_cast<uint32_t*>(smem_qx_ptr);
                    sq[b * V2_QUADS_PER_SLAB + q0] = p0;
                    sq[b * V2_QUADS_PER_SLAB + q1] = p1;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) hisum += __shfl_xor_sync(0xffffffffu, hisum, off);
                    if (lane == 0) smem_sum[b][warp_id] = hisum;
                }
            }
            if constexpr (ZERO_SKIP) {
                if constexpr (BATCH == 1) {
                    uint32_t* sq1 = reinterpret_cast<uint32_t*>(smem_qx_ptr);
                    sq1[q0] = p0_arr[0]; sq1[q1] = p1_arr[0];
                    if (tid == 0) sq1[256] = 0u;
                } else if constexpr (BATCH == 2) {
                    uint2* sq2 = reinterpret_cast<uint2*>(smem_qx_ptr);
                    sq2[q0] = make_uint2(p0_arr[0], p0_arr[1]);
                    sq2[q1] = make_uint2(p1_arr[0], p1_arr[1]);
                    if (tid == 0) sq2[256] = make_uint2(0u, 0u);
                } else if constexpr (BATCH == 3) {
                    uint4* sq4 = reinterpret_cast<uint4*>(smem_qx_ptr);
                    sq4[q0] = make_uint4(p0_arr[0], p0_arr[1], p0_arr[2], 0u);
                    sq4[q1] = make_uint4(p1_arr[0], p1_arr[1], p1_arr[2], 0u);
                    if (tid == 0) sq4[256] = make_uint4(0u, 0u, 0u, 0u);
                } else if constexpr (BATCH == 4) {
                    uint4* sq4 = reinterpret_cast<uint4*>(smem_qx_ptr);
                    sq4[q0] = make_uint4(p0_arr[0], p0_arr[1], p0_arr[2], p0_arr[3]);
                    sq4[q1] = make_uint4(p1_arr[0], p1_arr[1], p1_arr[2], p1_arr[3]);
                    if (tid == 0) sq4[256] = make_uint4(0u, 0u, 0u, 0u);
                } else if constexpr (BATCH == 5) {
                    uint4* sq4 = reinterpret_cast<uint4*>(smem_qx_ptr);
                    sq4[q0] = make_uint4(p0_arr[0], p0_arr[1], p0_arr[2], p0_arr[3]);
                    sq4[q1] = make_uint4(p1_arr[0], p1_arr[1], p1_arr[2], p1_arr[3]);
                    uint32_t* sqb4 = reinterpret_cast<uint32_t*>(smem_qx_ptr + v2_align16_ce((V2_QUADS_PER_SLAB + 1) * 16));
                    sqb4[q0] = p0_arr[4]; sqb4[q1] = p1_arr[4];
                    if (tid == 0) { sq4[256] = make_uint4(0u, 0u, 0u, 0u); sqb4[256] = 0u; }
                }
            }
        }
        if constexpr (!ZERO_SKIP) __syncthreads();

        if (tid < BATCH) {
            int b = tid;
            float amax = fmaxf(fmaxf(smem_amax[b][0], smem_amax[b][1]), fmaxf(smem_amax[b][2], smem_amax[b][3]));
            if constexpr (EXACT_15BIT) smem_scale[b] = (amax > 1e-12f) ? (amax / 16256.0f) : 0.0f;
            else smem_scale[b] = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            if constexpr (!ZERO_SKIP) {
                smem_sum_f[b] = static_cast<float>(smem_sum[b][0] + smem_sum[b][1] + smem_sum[b][2] + smem_sum[b][3]);
            }
        }

        if (valid_warp) v2_cp_async_wait<0>();
        __syncthreads();

        // Step 3: Decode slab directly from SMEM (zero global qx/meta reads)
        if (valid_warp) {
            V2BitStreamState bs;
            bs.init(my_slab_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * V2_WARP_SIZE + lane]);
            int grp = ks / slabs_per_group;
            float sc = scales_transposed
                ? __half2float(scales[grp * M + m])
                : __half2float(scales[m * num_groups + grp]);
            decode_slab_v2_dp4a<BATCH, EXACT_15BIT, ZERO_SKIP, true>(
                bs, my_slab_u32, smem_lut32, smem_trits, smem_qx_ptr, nullptr, nullptr,
                nullptr, smem_scale, smem_sum_f, num_k_slabs, ks, sc, total_acc
            );
            __syncwarp();
        }
        if (idx + 1 < num_my_slabs) __syncthreads();
    }

    // Step 4: Single-launch split-K reduction + overlapped SVD epilogue + bias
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
                for (int b = 0; b < BATCH; ++b) total_acc[b] += v2_load_f32_cg(&splitk_partials[(s * BATCH + b) * M + m]);
            }
        }
        if (R > 0 && U_raw != nullptr && v_out != nullptr) {
            if (lane == 0) {
                while (v2_load_u32_acq(&v_ready[0]) < static_cast<uint32_t>(v_split)) {}
            }
            __syncwarp();
            constexpr int u_bytes_per_warp = V2_WARP_M * V2_R_CHUNK * (UV_INT8 ? 1 : 2);
            v2_apply_svd_epilogue_warp<BATCH, UV_INT8>(
                total_acc, U_raw, u_scale, v_out, row_tile, lane, R,
                smem_raw + warp_id * u_bytes_per_warp
            );
            __syncwarp();
            if (lane == 0) {
                uint32_t d = atomicAdd(&v_ready[1], 1u);
                if (d == static_cast<uint32_t>(num_row_tiles - 1)) {
                    v_ready[0] = 0u;
                    v_ready[1] = 0u;
                    __threadfence();
                }
            }
        }
        float b_val = (bias != nullptr) ? v2_to_float(bias[m]) : 0.0f;
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) y_out[b * M + m] = v2_from_float<scalar_t>(total_acc[b] + b_val);
    }
}

// Two-Launch Kernels A (`wm4`) & B (`wk`) (modes 0, 1, 2 - kept for A/B & small-M fallback)

template <typename scalar_t, int BATCH, bool EXACT_15BIT, bool ZERO_SKIP, bool UV_INT8, int WARPS_M>
__global__ void __launch_bounds__(WARPS_M * 32, (BATCH >= 5) ? 4 : ((BATCH >= 3) ? 5 : 8))
entrolut_gemv_v2_wm_kernel(
    const uint2* __restrict__ qx_i15,
    const uint32_t* __restrict__ qx_i8,
    const uint32_t* __restrict__ qx_i8_b4,
    const float4* __restrict__ slab_meta,
    const uint8_t* __restrict__ bitstream_data,
    const uint32_t* __restrict__ slab_offsets,
    const uint16_t* __restrict__ thread_byte_offs,
    const uint32_t* __restrict__ dec_lut32,
    const __half* __restrict__ scales,
    const void* __restrict__ U_raw,
    const __half* __restrict__ u_scale,
    const float* __restrict__ v_out,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ y_out,
    float* __restrict__ splitk_partials,
    uint32_t* __restrict__ tile_counters,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int slab_stride_bytes, bool scales_transposed
) {
    extern __shared__ uint8_t smem_raw[];

    const int tid = threadIdx.x;
    const int warp_m = tid >> 5;
    const int lane = tid & 31;
    const int num_threads = WARPS_M * V2_WARP_SIZE;

    const int num_row_tiles = M >> 5;
    const int num_k_slabs = K >> 10;
    const int row_tile = blockIdx.x * WARPS_M + warp_m;
    const bool valid_warp = (row_tile < num_row_tiles);
    const int m = row_tile * V2_WARP_M + lane;

    const int sk = blockIdx.y;
    const int grid_split_k = gridDim.y;
    const int ks_begin = (sk * num_k_slabs) / grid_split_k;
    const int ks_end = ((sk + 1) * num_k_slabs) / grid_split_k;
    const int num_my_slabs = (ks_end > ks_begin) ? (ks_end - ks_begin) : 0;

    constexpr int lut_bytes = 4096;
    constexpr int trits_bytes = ZERO_SKIP ? v2_align16_ce(81 * 4) : 0;
    constexpr int qx_bytes = ZERO_SKIP ? v2_smem_qx_bytes<BATCH, EXACT_15BIT, true>() : 0;

    uint32_t* smem_lut32 = reinterpret_cast<uint32_t*>(smem_raw);
    int32_t* smem_trits = reinterpret_cast<int32_t*>(smem_raw + lut_bytes);
    uint8_t* smem_qx_ptr = smem_raw + lut_bytes + trits_bytes;
    uint8_t* smem_slabs_base = smem_qx_ptr + qx_bytes;
    uint8_t* my_slab = smem_slabs_base + warp_m * slab_stride_bytes;
    const uint32_t* my_slab_u32 = reinterpret_cast<const uint32_t*>(my_slab);

    {
        const uint4* src = reinterpret_cast<const uint4*>(dec_lut32);
        uint4* dst = reinterpret_cast<uint4*>(smem_lut32);
        for (int i = tid; i < 256; i += num_threads) dst[i] = src[i];
        if constexpr (ZERO_SKIP) {
            if (tid < 81) smem_trits[tid] = v2_sym_to_dp4a_trits(tid);
        }
    }
    __syncthreads();

    float total_acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) total_acc[b] = 0.0f;

    for (int idx = 0; idx < num_my_slabs; ++idx) {
        int ks = ks_begin + idx;
        if constexpr (ZERO_SKIP) {
            v2_load_smem_qx_skip<BATCH, EXACT_15BIT>(smem_qx_ptr, qx_i15, qx_i8, qx_i8_b4, ks, tid, num_threads);
            __syncthreads();
        }
        if (valid_warp) {
            uint32_t s0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks];
            uint32_t e0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks + 1];
            v2_issue_slab_copy(my_slab, bitstream_data + s0, e0 - s0, lane);
            v2_cp_async_commit();
            v2_cp_async_wait<0>();
            __syncwarp();

            V2BitStreamState bs;
            bs.init(my_slab_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * V2_WARP_SIZE + lane]);
            int grp = ks / slabs_per_group;
            float sc = scales_transposed
                ? __half2float(scales[grp * M + m])
                : __half2float(scales[m * num_groups + grp]);
            decode_slab_v2_dp4a<BATCH, EXACT_15BIT, ZERO_SKIP, false>(
                bs, my_slab_u32, smem_lut32, smem_trits, smem_qx_ptr, qx_i15, qx_i8,
                slab_meta, nullptr, nullptr, num_k_slabs, ks, sc, total_acc
            );
            __syncwarp();
        }
        if constexpr (ZERO_SKIP) {
            if (idx + 1 < num_my_slabs) __syncthreads();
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
                for (int b = 0; b < BATCH; ++b) total_acc[b] += v2_load_f32_cg(&splitk_partials[(s * BATCH + b) * M + m]);
            }
        }
        if (R > 0 && U_raw != nullptr && v_out != nullptr) {
            constexpr int u_bytes_per_warp = V2_WARP_M * V2_R_CHUNK * (UV_INT8 ? 1 : 2);
            v2_apply_svd_epilogue_warp<BATCH, UV_INT8>(
                total_acc, U_raw, u_scale, v_out, row_tile, lane, R,
                smem_raw + warp_m * u_bytes_per_warp
            );
        }
        float b_val = (bias != nullptr) ? v2_to_float(bias[m]) : 0.0f;
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) y_out[b * M + m] = v2_from_float<scalar_t>(total_acc[b] + b_val);
    }
}

template <typename scalar_t, int BATCH, bool EXACT_15BIT, bool ZERO_SKIP, bool UV_INT8, int WARPS_K>
__global__ void __launch_bounds__(
    WARPS_K * 32,
    (WARPS_K == 1 ? ((BATCH >= 3) ? 12 : 20)
     : (WARPS_K == 2 ? ((BATCH >= 3) ? 10 : 16)
        : (WARPS_K == 4 ? ((BATCH >= 5) ? 4 : ((BATCH >= 2) ? 6 : 12))
           : (WARPS_K == 5 ? ((BATCH >= 5) ? 4 : ((BATCH >= 2) ? 5 : 8))
              : ((BATCH >= 5) ? 3 : ((BATCH >= 2) ? 4 : 6))))))
)
entrolut_gemv_v2_wk_kernel(
    const uint2* __restrict__ qx_i15,
    const uint32_t* __restrict__ qx_i8,
    const uint32_t* __restrict__ qx_i8_b4,
    const float4* __restrict__ slab_meta,
    const uint8_t* __restrict__ bitstream_data,
    const uint32_t* __restrict__ slab_offsets,
    const uint16_t* __restrict__ thread_byte_offs,
    const uint32_t* __restrict__ dec_lut32,
    const __half* __restrict__ scales,
    const void* __restrict__ U_raw,
    const __half* __restrict__ u_scale,
    const float* __restrict__ v_out,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ y_out,
    float* __restrict__ splitk_partials,
    uint32_t* __restrict__ tile_counters,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int slab_stride_bytes, bool scales_transposed
) {
    extern __shared__ uint8_t smem_raw[];

    const int tid = threadIdx.x;
    const int warp_k = tid >> 5;
    const int lane = tid & 31;
    const int num_threads = WARPS_K * V2_WARP_SIZE;

    const int row_tile = blockIdx.x;
    const int m = row_tile * V2_WARP_M + lane;
    const int num_k_slabs = K >> 10;

    const int sk = blockIdx.y;
    const int grid_split_k = gridDim.y;
    const int ks_begin = (sk * num_k_slabs) / grid_split_k;
    const int ks_end = ((sk + 1) * num_k_slabs) / grid_split_k;
    const int sk_slabs = (ks_end > ks_begin) ? (ks_end - ks_begin) : 0;

    constexpr int lut_bytes = 4096;
    constexpr int trits_bytes = ZERO_SKIP ? v2_align16_ce(81 * 4) : 0;
    constexpr int qx_bytes = ZERO_SKIP ? v2_smem_qx_bytes<BATCH, EXACT_15BIT, true>() : 0;

    uint32_t* smem_lut32 = reinterpret_cast<uint32_t*>(smem_raw);
    int32_t* smem_trits = reinterpret_cast<int32_t*>(smem_raw + lut_bytes);
    uint8_t* smem_work_base = smem_raw + lut_bytes + trits_bytes;
    const int per_warp_bytes = slab_stride_bytes + qx_bytes;
    uint8_t* my_slab = smem_work_base + warp_k * per_warp_bytes;
    uint8_t* my_qx = my_slab + slab_stride_bytes;
    const uint32_t* my_slab_u32 = reinterpret_cast<const uint32_t*>(my_slab);

    {
        const uint4* src = reinterpret_cast<const uint4*>(dec_lut32);
        uint4* dst = reinterpret_cast<uint4*>(smem_lut32);
        for (int i = tid; i < 256; i += num_threads) dst[i] = src[i];
        if constexpr (ZERO_SKIP) {
            for (int i = tid; i < 81; i += num_threads) smem_trits[i] = v2_sym_to_dp4a_trits(i);
        }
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
        v2_issue_slab_copy(my_slab, bitstream_data + s0, e0 - s0, lane);
        v2_cp_async_commit();
        if constexpr (ZERO_SKIP) {
            v2_load_smem_qx_skip<BATCH, EXACT_15BIT>(my_qx, qx_i15, qx_i8, qx_i8_b4, ks, lane, V2_WARP_SIZE);
        }
        v2_cp_async_wait<0>();
        __syncwarp();

        V2BitStreamState bs;
        bs.init(my_slab_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * V2_WARP_SIZE + lane]);
        int grp = ks / slabs_per_group;
        float sc = scales_transposed
            ? __half2float(scales[grp * M + m])
            : __half2float(scales[m * num_groups + grp]);
        decode_slab_v2_dp4a<BATCH, EXACT_15BIT, ZERO_SKIP, false>(
            bs, my_slab_u32, smem_lut32, smem_trits, my_qx, qx_i15, qx_i8,
            slab_meta, nullptr, nullptr, num_k_slabs, ks, sc, total_acc
        );
        __syncwarp();
    }

    if constexpr (WARPS_K > 1) {
        __syncthreads();
        float* smem_red = reinterpret_cast<float*>(smem_raw);
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) smem_red[(warp_k * BATCH + b) * V2_WARP_SIZE + lane] = total_acc[b];
        __syncthreads();
        if (warp_k == 0) {
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                #pragma unroll
                for (int b = 0; b < BATCH; ++b) total_acc[b] += smem_red[(w * BATCH + b) * V2_WARP_SIZE + lane];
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
                for (int b = 0; b < BATCH; ++b) total_acc[b] += v2_load_f32_cg(&splitk_partials[(s * BATCH + b) * M + m]);
            }
        }
        if (R > 0 && U_raw != nullptr && v_out != nullptr) {
            constexpr int red_bytes = v2_align16_ce(WARPS_K * BATCH * V2_WARP_SIZE * 4);
            v2_apply_svd_epilogue_warp<BATCH, UV_INT8>(
                total_acc, U_raw, u_scale, v_out, row_tile, lane, R,
                smem_raw + red_bytes
            );
        }
        float b_val = (bias != nullptr) ? v2_to_float(bias[m]) : 0.0f;
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) y_out[b * M + m] = v2_from_float<scalar_t>(total_acc[b] + b_val);
    }
}

// Fast GPU `.elut` Decompressor (SLAB_K = 1024, Compact 4 KB Super-LUT, 0-bit-error)

template <typename scalar_t>
__global__ void entrolut_decompress_v2_kernel(
    const uint8_t* __restrict__ bitstream_data,
    const uint32_t* __restrict__ slab_offsets,
    const uint16_t* __restrict__ thread_byte_offs,
    const uint32_t* __restrict__ v2_super_lut32,
    const __half* __restrict__ scales,
    scalar_t* __restrict__ w_out,
    int M, int K, int num_groups, int slabs_per_group,
    int slab_stride_bytes, bool scales_transposed, bool apply_scales
) {
    extern __shared__ uint8_t smem_raw[];
    uint32_t* smem_lut32 = reinterpret_cast<uint32_t*>(smem_raw);
    int32_t* smem_trits = reinterpret_cast<int32_t*>(smem_raw + 4096);
    uint8_t* smem_slab = smem_raw + 4096 + v2_align16_ce(81 * 4);
    const uint32_t* smem_slab_u32 = reinterpret_cast<const uint32_t*>(smem_slab);

    const int lane = threadIdx.x;
    const int row_tile = blockIdx.x;
    const int ks = blockIdx.y;
    const int num_k_slabs = gridDim.y;
    const int m = row_tile * V2_WARP_M + lane;

    {
        const uint4* src = reinterpret_cast<const uint4*>(v2_super_lut32);
        uint4* dst = reinterpret_cast<uint4*>(smem_lut32);
        for (int i = lane; i < 256; i += V2_WARP_SIZE) dst[i] = src[i];
        for (int i = lane; i < 81; i += V2_WARP_SIZE) smem_trits[i] = v2_sym_to_dp4a_trits(i);
    }

    uint32_t s0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks];
    uint32_t e0 = slab_offsets[row_tile * (num_k_slabs + 1) + ks + 1];
    v2_issue_slab_copy(smem_slab, bitstream_data + s0, e0 - s0, lane);
    v2_cp_async_commit();
    v2_cp_async_wait<0>();
    __syncwarp();

    float sc = 1.0f;
    if (apply_scales) {
        int grp = ks / slabs_per_group;
        sc = scales_transposed ? __half2float(scales[grp * M + m]) : __half2float(scales[m * num_groups + grp]);
    }
    const scalar_t zero_val = v2_from_float<scalar_t>(0.0f);
    scalar_t* out_row = w_out + static_cast<int64_t>(m) * K + ks * V2_SLAB_K;

    V2BitStreamState bs;
    bs.init(smem_slab_u32, thread_byte_offs[(row_tile * num_k_slabs + ks) * V2_WARP_SIZE + lane]);

    int q = 0;
    while (__any_sync(0xffffffffu, q < V2_QUADS_PER_SLAB)) {
        if (q < V2_QUADS_PER_SLAB) {
            bs.maybe_refill(smem_slab_u32);
            uint32_t e = smem_lut32[bs.lo & 0x3FFu];
            bs.advance(e >> 24);
            uint32_t sym = e & 0xFFu;
            int q_off = static_cast<int>((e >> 8) & 0xFFu);
            int q_step = static_cast<int>((e >> 16) & 0xFFu);
            int q_end = min(q + q_step, V2_QUADS_PER_SLAB);
            for (int qq = q; qq < q_end; ++qq) {
                int base = qq << 2;
                out_row[base + 0] = zero_val;
                out_row[base + 1] = zero_val;
                out_row[base + 2] = zero_val;
                out_row[base + 3] = zero_val;
            }
            if (sym != 0u && (q + q_off) < V2_QUADS_PER_SLAB) {
                int32_t t = smem_trits[sym];
                int base = (q + q_off) << 2;
                float t0 = static_cast<float>(static_cast<int8_t>(t & 0xFF));
                float t1 = static_cast<float>(static_cast<int8_t>((t >> 8) & 0xFF));
                float t2 = static_cast<float>(static_cast<int8_t>((t >> 16) & 0xFF));
                float t3 = static_cast<float>(static_cast<int8_t>((t >> 24) & 0xFF));
                out_row[base + 0] = v2_from_float<scalar_t>(t0 * sc);
                out_row[base + 1] = v2_from_float<scalar_t>(t1 * sc);
                out_row[base + 2] = v2_from_float<scalar_t>(t2 * sc);
                out_row[base + 3] = v2_from_float<scalar_t>(t3 * sc);
            }
            q += q_step;
        }
    }
}

// Host Dispatch Wrappers

template <typename scalar_t, int BATCH, bool EXACT_15BIT, bool ZERO_SKIP, bool UV_INT8>
void launch_fwht_quant_vproj_v2_impl(
    const scalar_t* x, const void* V_raw, const __half* v_scale,
    uint2* qx_i15, uint32_t* qx_i8, uint32_t* qx_i8_b4, float4* slab_meta,
    float* v_part, float* v_out, uint32_t* v_counters,
    int K, int R, bool x_already_rotated, cudaStream_t stream
) {
    int v_split = (R > 0) ? std::min(4, (R + 7) / 8) : 1;
    fwht_quant_vproj_v2_kernel<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8>
        <<<dim3(K / V2_SLAB_K, v_split, 1), 256, 0, stream>>>(
            x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta,
            v_part, v_out, v_counters, K, R, x_already_rotated
        );
}

template <typename scalar_t, int BATCH>
void launch_fwht_quant_vproj_v2_b(
    const scalar_t* x, const void* V_raw, const __half* v_scale,
    uint2* qx_i15, uint32_t* qx_i8, uint32_t* qx_i8_b4, float4* slab_meta,
    float* v_part, float* v_out, uint32_t* v_counters,
    int K, int R, bool exact_15bit, bool zero_skip, bool uv_int8, bool x_already_rotated, cudaStream_t stream
) {
    int mask = (exact_15bit ? 4 : 0) | (zero_skip ? 2 : 0) | (uv_int8 ? 1 : 0);
    switch (mask) {
        case 0: launch_fwht_quant_vproj_v2_impl<scalar_t, BATCH, false, false, false>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
        case 1: launch_fwht_quant_vproj_v2_impl<scalar_t, BATCH, false, false, true>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
        case 2: launch_fwht_quant_vproj_v2_impl<scalar_t, BATCH, false, true, false>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
        case 3: launch_fwht_quant_vproj_v2_impl<scalar_t, BATCH, false, true, true>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
        case 4: launch_fwht_quant_vproj_v2_impl<scalar_t, BATCH, true, false, false>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
        case 5: launch_fwht_quant_vproj_v2_impl<scalar_t, BATCH, true, false, true>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
        case 6: launch_fwht_quant_vproj_v2_impl<scalar_t, BATCH, true, true, false>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
        case 7: launch_fwht_quant_vproj_v2_impl<scalar_t, BATCH, true, true, true>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, x_already_rotated, stream); break;
        default: break;
    }
}

template <typename scalar_t>
void launch_fwht_quant_vproj_v2(
    const scalar_t* x, const void* V_raw, const __half* v_scale,
    uint2* qx_i15, uint32_t* qx_i8, uint32_t* qx_i8_b4, float4* slab_meta,
    float* v_part, float* v_out, uint32_t* v_counters,
    int B, int K, int R, bool exact_15bit, bool zero_skip, bool uv_int8, bool x_already_rotated, cudaStream_t stream
) {
    switch (B) {
        case 1: launch_fwht_quant_vproj_v2_b<scalar_t, 1>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, exact_15bit, zero_skip, uv_int8, x_already_rotated, stream); break;
        case 2: launch_fwht_quant_vproj_v2_b<scalar_t, 2>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, exact_15bit, zero_skip, uv_int8, x_already_rotated, stream); break;
        case 3: launch_fwht_quant_vproj_v2_b<scalar_t, 3>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, exact_15bit, zero_skip, uv_int8, x_already_rotated, stream); break;
        case 4: launch_fwht_quant_vproj_v2_b<scalar_t, 4>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, exact_15bit, zero_skip, uv_int8, x_already_rotated, stream); break;
        case 5: launch_fwht_quant_vproj_v2_b<scalar_t, 5>(x, V_raw, v_scale, qx_i15, qx_i8, qx_i8_b4, slab_meta, v_part, v_out, v_counters, K, R, exact_15bit, zero_skip, uv_int8, x_already_rotated, stream); break;
        default: break;
    }
}

template <typename scalar_t, int BATCH, bool EXACT_15BIT, bool ZERO_SKIP, bool UV_INT8>
void launch_v2_fused_wm_impl(
    const scalar_t* x,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dec_lut32, const __half* scales,
    const void* U_raw, const void* V_raw, const __half* u_scale, const __half* v_scale, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, float* v_part, float* v_out,
    uint32_t* tile_counters, uint32_t* v_counters, uint32_t* v_ready,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed, bool x_already_rotated, int split_k_param, cudaStream_t stream
) {
    int num_k_slabs = K / V2_SLAB_K;
    int gsk = std::max(1, std::min(split_k_param, num_k_slabs));
    int num_row_tiles = M / V2_WARP_M;
    int num_m_ctas = (num_row_tiles + 3) / 4;
    int v_split = (R > 0) ? ((R <= 16) ? 1 : 2) : 0;
    int v_gsk = (R > 0) ? std::min(gsk, 8) : 0;
    int v_total = v_split * v_gsk;

    constexpr int lut_bytes = 4096;
    constexpr int trits_bytes = ZERO_SKIP ? v2_align16_ce(81 * 4) : 0;
    constexpr int qx_bytes = v2_smem_qx_bytes<BATCH, EXACT_15BIT, ZERO_SKIP>();
    int slab_stride = v2_align16(max_slab_bytes) + 32;
    int gemv_smem = lut_bytes + trits_bytes + qx_bytes + 4 * slab_stride;
    int u_smem = (R > 0) ? (4 * V2_WARP_M * V2_R_CHUNK * (UV_INT8 ? 1 : 2)) : 0;
    int v_smem = (R > 0) ? ((BATCH * V2_SLAB_K + R * BATCH) * 4) : 0;
    int smem_bytes = std::max({gemv_smem, u_smem, v_smem});

    static int cached_max_smem = 0;
    auto kernel = entrolut_gemv_v2_fused_wm_kernel<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8>;
    v2_ensure_smem_attribute_cached(kernel, smem_bytes, cached_max_smem);

    int total_blocks = v_total + num_m_ctas * gsk;
    kernel<<<total_blocks, 128, smem_bytes, stream>>>(
        x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales,
        U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out,
        tile_counters, v_counters, v_ready,
        M, K, num_groups, slabs_per_group, R, slab_stride, scales_transposed, x_already_rotated,
        num_m_ctas, gsk, v_split, v_gsk
    );
}

template <typename scalar_t, int BATCH>
void launch_entrolut_gemv_v2_fused_b(
    const scalar_t* x,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dec_lut32, const __half* scales,
    const void* U_raw, const void* V_raw, const __half* u_scale, const __half* v_scale, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, float* v_part, float* v_out,
    uint32_t* tile_counters, uint32_t* v_counters, uint32_t* v_ready,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed, bool x_already_rotated,
    bool exact_15bit, bool zero_skip, bool uv_int8, int split_k_param, cudaStream_t stream
) {
    int mask = (exact_15bit ? 4 : 0) | (zero_skip ? 2 : 0) | (uv_int8 ? 1 : 0);
    switch (mask) {
        case 0: launch_v2_fused_wm_impl<scalar_t, BATCH, false, false, false>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, split_k_param, stream); break;
        case 1: launch_v2_fused_wm_impl<scalar_t, BATCH, false, false, true>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, split_k_param, stream); break;
        case 2: launch_v2_fused_wm_impl<scalar_t, BATCH, false, true, false>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, split_k_param, stream); break;
        case 3: launch_v2_fused_wm_impl<scalar_t, BATCH, false, true, true>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, split_k_param, stream); break;
        case 4: launch_v2_fused_wm_impl<scalar_t, BATCH, true, false, false>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, split_k_param, stream); break;
        case 5: launch_v2_fused_wm_impl<scalar_t, BATCH, true, false, true>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, split_k_param, stream); break;
        case 6: launch_v2_fused_wm_impl<scalar_t, BATCH, true, true, false>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, split_k_param, stream); break;
        case 7: launch_v2_fused_wm_impl<scalar_t, BATCH, true, true, true>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, split_k_param, stream); break;
        default: break;
    }
}

template <typename scalar_t>
void launch_entrolut_gemv_v2_fused(
    const scalar_t* x,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dec_lut32, const __half* scales,
    const void* U_raw, const void* V_raw, const __half* u_scale, const __half* v_scale, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, float* v_part, float* v_out,
    uint32_t* tile_counters, uint32_t* v_counters, uint32_t* v_ready,
    int B, int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed, bool x_already_rotated,
    bool exact_15bit, bool zero_skip, bool uv_int8, int split_k_param, cudaStream_t stream
) {
    switch (B) {
        case 1: launch_entrolut_gemv_v2_fused_b<scalar_t, 1>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, exact_15bit, zero_skip, uv_int8, split_k_param, stream); break;
        case 2: launch_entrolut_gemv_v2_fused_b<scalar_t, 2>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, exact_15bit, zero_skip, uv_int8, split_k_param, stream); break;
        case 3: launch_entrolut_gemv_v2_fused_b<scalar_t, 3>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, exact_15bit, zero_skip, uv_int8, split_k_param, stream); break;
        case 4: launch_entrolut_gemv_v2_fused_b<scalar_t, 4>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, exact_15bit, zero_skip, uv_int8, split_k_param, stream); break;
        case 5: launch_entrolut_gemv_v2_fused_b<scalar_t, 5>(x, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, V_raw, u_scale, v_scale, bias, y_out, splitk_partials, v_part, v_out, tile_counters, v_counters, v_ready, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, x_already_rotated, exact_15bit, zero_skip, uv_int8, split_k_param, stream); break;
        default: break;
    }
}

template <typename scalar_t, int BATCH, bool EXACT_15BIT, bool ZERO_SKIP, bool UV_INT8, int WARPS_K>
void launch_v2_wk_impl(
    const uint2* qx_i15, const uint32_t* qx_i8, const uint32_t* qx_i8_b4, const float4* slab_meta,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dec_lut32, const __half* scales,
    const void* U_raw, const __half* u_scale, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, uint32_t* tile_counters,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed, int grid_split_k, cudaStream_t stream
) {
    constexpr int lut_bytes = 4096;
    constexpr int trits_bytes = ZERO_SKIP ? v2_align16_ce(81 * 4) : 0;
    constexpr int qx_bytes = ZERO_SKIP ? v2_smem_qx_bytes<BATCH, EXACT_15BIT, true>() : 0;
    int slab_stride = v2_align16(max_slab_bytes) + 32;
    int main_smem = lut_bytes + trits_bytes + WARPS_K * (slab_stride + qx_bytes);
    int red_bytes = v2_align16(WARPS_K * BATCH * V2_WARP_SIZE * 4);
    int u_bytes = (R > 0) ? (V2_WARP_M * V2_R_CHUNK * (UV_INT8 ? 1 : 2)) : 0;
    int smem_bytes = std::max(main_smem, red_bytes + u_bytes);

    static int cached_max_smem = 0;
    auto kernel = entrolut_gemv_v2_wk_kernel<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8, WARPS_K>;
    v2_ensure_smem_attribute_cached(kernel, smem_bytes, cached_max_smem);

    int num_row_tiles = M / V2_WARP_M;
    kernel<<<dim3(num_row_tiles, grid_split_k, 1), WARPS_K * V2_WARP_SIZE, smem_bytes, stream>>>(
        qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32,
        scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters,
        M, K, num_groups, slabs_per_group, R, slab_stride, scales_transposed
    );
}

template <typename scalar_t, int BATCH, bool EXACT_15BIT, bool ZERO_SKIP, bool UV_INT8>
void launch_v2_dispatch_impl(
    const uint2* qx_i15, const uint32_t* qx_i8, const uint32_t* qx_i8_b4, const float4* slab_meta,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dec_lut32, const __half* scales,
    const void* U_raw, const __half* u_scale, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, uint32_t* tile_counters,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed, int mode, int split_k_param, cudaStream_t stream
) {
    int max_smem = v2_get_max_optin_smem();
    constexpr int lut_bytes = 4096;
    constexpr int trits_bytes = ZERO_SKIP ? v2_align16_ce(81 * 4) : 0;
    constexpr int qx_bytes = ZERO_SKIP ? v2_smem_qx_bytes<BATCH, EXACT_15BIT, true>() : 0;
    int slab_stride = v2_align16(max_slab_bytes) + 32;
    int num_k_slabs = K / V2_SLAB_K;

    if (mode == 0) {
        constexpr int WARPS_M = 4;
        int gsk = std::max(1, std::min(split_k_param, num_k_slabs));
        int main_smem = lut_bytes + trits_bytes + qx_bytes + WARPS_M * slab_stride;
        int u_bytes = (R > 0) ? (WARPS_M * V2_WARP_M * V2_R_CHUNK * (UV_INT8 ? 1 : 2)) : 0;
        int smem_bytes = std::max(main_smem, u_bytes);
        if (smem_bytes <= max_smem) {
            static int cached_max_smem = 0;
            auto kernel = entrolut_gemv_v2_wm_kernel<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8, WARPS_M>;
            v2_ensure_smem_attribute_cached(kernel, smem_bytes, cached_max_smem);
            int num_row_tiles = M / V2_WARP_M;
            kernel<<<dim3((num_row_tiles + WARPS_M - 1) / WARPS_M, gsk, 1), WARPS_M * V2_WARP_SIZE, smem_bytes, stream>>>(
                qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32,
                scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters,
                M, K, num_groups, slabs_per_group, R, slab_stride, scales_transposed
            );
            return;
        }
        launch_v2_wk_impl<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8, 2>(
            qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32,
            scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters,
            M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, gsk, stream
        );
        return;
    }

    if (mode == 2) {
        int gsk = std::max(1, std::min(split_k_param, num_k_slabs));
        if (gsk >= num_k_slabs && num_k_slabs > 1) {
            launch_v2_wk_impl<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8, 1>(
                qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32,
                scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters,
                M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, num_k_slabs, stream
            );
        } else {
            launch_v2_wk_impl<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8, 2>(
                qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32,
                scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters,
                M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, gsk, stream
            );
        }
        return;
    }

    int per_warp = slab_stride + qx_bytes;
    int wk = split_k_param;
    if (wk >= 6 && (lut_bytes + trits_bytes + 6 * per_warp) > max_smem) wk = 5;
    if (wk >= 5 && (lut_bytes + trits_bytes + 5 * per_warp) > max_smem) wk = 4;
    if (wk >= 4 && (lut_bytes + trits_bytes + 4 * per_warp) > max_smem) wk = 2;
    if (wk >= 2 && (lut_bytes + trits_bytes + 2 * per_warp) > max_smem) wk = 1;

    if (wk >= 6) launch_v2_wk_impl<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8, 6>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, nullptr, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else if (wk >= 5) launch_v2_wk_impl<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8, 5>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, nullptr, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else if (wk >= 4) launch_v2_wk_impl<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8, 4>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, nullptr, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else if (wk >= 2) launch_v2_wk_impl<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8, 2>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, nullptr, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
    else launch_v2_wk_impl<scalar_t, BATCH, EXACT_15BIT, ZERO_SKIP, UV_INT8, 1>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, nullptr, nullptr, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, 1, stream);
}

template <typename scalar_t, int BATCH>
void launch_entrolut_gemv_v2_b(
    const uint2* qx_i15, const uint32_t* qx_i8, const uint32_t* qx_i8_b4, const float4* slab_meta,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dec_lut32, const __half* scales,
    const void* U_raw, const __half* u_scale, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, uint32_t* tile_counters,
    int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed,
    bool exact_15bit, bool zero_skip, bool uv_int8, int mode, int split_k_param, cudaStream_t stream
) {
    int mask = (exact_15bit ? 4 : 0) | (zero_skip ? 2 : 0) | (uv_int8 ? 1 : 0);
    switch (mask) {
        case 0: launch_v2_dispatch_impl<scalar_t, BATCH, false, false, false>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 1: launch_v2_dispatch_impl<scalar_t, BATCH, false, false, true>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 2: launch_v2_dispatch_impl<scalar_t, BATCH, false, true, false>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 3: launch_v2_dispatch_impl<scalar_t, BATCH, false, true, true>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 4: launch_v2_dispatch_impl<scalar_t, BATCH, true, false, false>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 5: launch_v2_dispatch_impl<scalar_t, BATCH, true, false, true>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 6: launch_v2_dispatch_impl<scalar_t, BATCH, true, true, false>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        case 7: launch_v2_dispatch_impl<scalar_t, BATCH, true, true, true>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, mode, split_k_param, stream); break;
        default: break;
    }
}

template <typename scalar_t>
void launch_entrolut_gemv_v2(
    const uint2* qx_i15, const uint32_t* qx_i8, const uint32_t* qx_i8_b4, const float4* slab_meta,
    const uint8_t* bitstream_data, const uint32_t* slab_offsets, const uint16_t* thread_byte_offs,
    const uint32_t* dec_lut32, const __half* scales,
    const void* U_raw, const __half* u_scale, const float* v_out, const scalar_t* bias,
    scalar_t* y_out, float* splitk_partials, uint32_t* tile_counters,
    int B, int M, int K, int num_groups, int slabs_per_group, int R,
    int max_slab_bytes, bool scales_transposed,
    bool exact_15bit, bool zero_skip, bool uv_int8, int mode, int split_k_param, cudaStream_t stream
) {
    switch (B) {
        case 1: launch_entrolut_gemv_v2_b<scalar_t, 1>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, exact_15bit, zero_skip, uv_int8, mode, split_k_param, stream); break;
        case 2: launch_entrolut_gemv_v2_b<scalar_t, 2>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, exact_15bit, zero_skip, uv_int8, mode, split_k_param, stream); break;
        case 3: launch_entrolut_gemv_v2_b<scalar_t, 3>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, exact_15bit, zero_skip, uv_int8, mode, split_k_param, stream); break;
        case 4: launch_entrolut_gemv_v2_b<scalar_t, 4>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, exact_15bit, zero_skip, uv_int8, mode, split_k_param, stream); break;
        case 5: launch_entrolut_gemv_v2_b<scalar_t, 5>(qx_i15, qx_i8, qx_i8_b4, slab_meta, bitstream_data, slab_offsets, thread_byte_offs, dec_lut32, scales, U_raw, u_scale, v_out, bias, y_out, splitk_partials, tile_counters, M, K, num_groups, slabs_per_group, R, max_slab_bytes, scales_transposed, exact_15bit, zero_skip, uv_int8, mode, split_k_param, stream); break;
        default: break;
    }
}

template <typename scalar_t>
void launch_entrolut_decompress_v2(
    const uint8_t* bitstream_data, const uint32_t* slab_offsets,
    const uint16_t* thread_byte_offs, const uint32_t* v2_super_lut32,
    const __half* scales, scalar_t* w_out,
    int M, int K, int num_groups, int slabs_per_group,
    int max_slab_bytes, bool scales_transposed, bool apply_scales, cudaStream_t stream
) {
    int slab_stride = v2_align16(max_slab_bytes) + 32;
    int smem_bytes = 4096 + v2_align16(81 * 4) + slab_stride;
    static int cached_max_smem = 0;
    auto kernel = entrolut_decompress_v2_kernel<scalar_t>;
    v2_ensure_smem_attribute_cached(kernel, smem_bytes, cached_max_smem);
    kernel<<<dim3(M / V2_WARP_M, K / V2_SLAB_K, 1), V2_WARP_SIZE, smem_bytes, stream>>>(
        bitstream_data, slab_offsets, thread_byte_offs, v2_super_lut32,
        scales, w_out, M, K, num_groups, slabs_per_group, slab_stride, scales_transposed, apply_scales
    );
}

template void launch_fwht_quant_vproj_v2<__half>(const __half*, const void*, const __half*, uint2*, uint32_t*, uint32_t*, float4*, float*, float*, uint32_t*, int, int, int, bool, bool, bool, bool, cudaStream_t);
template void launch_fwht_quant_vproj_v2<__nv_bfloat16>(const __nv_bfloat16*, const void*, const __half*, uint2*, uint32_t*, uint32_t*, float4*, float*, float*, uint32_t*, int, int, int, bool, bool, bool, bool, cudaStream_t);
template void launch_entrolut_gemv_v2_fused<__half>(const __half*, const uint8_t*, const uint32_t*, const uint16_t*, const uint32_t*, const __half*, const void*, const void*, const __half*, const __half*, const __half*, __half*, float*, float*, float*, uint32_t*, uint32_t*, uint32_t*, int, int, int, int, int, int, int, bool, bool, bool, bool, bool, int, cudaStream_t);
template void launch_entrolut_gemv_v2_fused<__nv_bfloat16>(const __nv_bfloat16*, const uint8_t*, const uint32_t*, const uint16_t*, const uint32_t*, const __half*, const void*, const void*, const __half*, const __half*, const __nv_bfloat16*, __nv_bfloat16*, float*, float*, float*, uint32_t*, uint32_t*, uint32_t*, int, int, int, int, int, int, int, bool, bool, bool, bool, bool, int, cudaStream_t);
template void launch_entrolut_gemv_v2<__half>(const uint2*, const uint32_t*, const uint32_t*, const float4*, const uint8_t*, const uint32_t*, const uint16_t*, const uint32_t*, const __half*, const void*, const __half*, const float*, const __half*, __half*, float*, uint32_t*, int, int, int, int, int, int, int, bool, bool, bool, bool, int, int, cudaStream_t);
template void launch_entrolut_gemv_v2<__nv_bfloat16>(const uint2*, const uint32_t*, const uint32_t*, const float4*, const uint8_t*, const uint32_t*, const uint16_t*, const uint32_t*, const __half*, const void*, const __half*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float*, uint32_t*, int, int, int, int, int, int, int, bool, bool, bool, bool, int, int, cudaStream_t);
template void launch_entrolut_decompress_v2<__half>(const uint8_t*, const uint32_t*, const uint16_t*, const uint32_t*, const __half*, __half*, int, int, int, int, int, bool, bool, cudaStream_t);
template void launch_entrolut_decompress_v2<__nv_bfloat16>(const uint8_t*, const uint32_t*, const uint16_t*, const uint32_t*, const __half*, __nv_bfloat16*, int, int, int, int, int, bool, bool, cudaStream_t);

} // namespace entrolut
