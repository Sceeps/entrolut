// PyTorch C++/CUDA bindings for EntroLUT GEMV and decompression kernels.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace entrolut {

// slab_k=512 launchers (entrolut_gemv.cu)

template <typename scalar_t>
void launch_fwht_256(const scalar_t* x, scalar_t* x_rot, int total_rows, int K, cudaStream_t stream);

template <typename scalar_t>
void launch_fwht_and_vproj(
    const scalar_t* x, const __half* V, scalar_t* x_rot, float* v_out,
    int B, int K, int R, bool x_already_rotated, cudaStream_t stream
);

template <typename scalar_t>
void launch_fwht_quant_vproj_dp4a(
    const scalar_t* x, const __half* V,
    uint2* qx_i15, uint32_t* qx_i8, float4* slab_meta,
    float* v_part, float* v_out, uint32_t* v_counters,
    int B, int K, int R, bool exact_15bit, bool x_already_rotated, cudaStream_t stream
);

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
);

template <typename scalar_t>
void launch_entrolut_decompress(
    const uint8_t* bitstream_data, const uint32_t* slab_offsets,
    const uint16_t* thread_byte_offs, const uint16_t* dec_lut,
    const __half* scales, scalar_t* w_out,
    int M, int K, int num_groups, int slabs_per_group,
    int max_slab_bytes, bool scales_transposed, bool apply_scales, cudaStream_t stream
);

// slab_k=1024 fused launchers (entrolut_gemv_fused.cu)

template <typename scalar_t>
void launch_fwht_quant_vproj_v2(
    const scalar_t* x, const void* V_raw, const __half* v_scale,
    uint2* qx_i15, uint32_t* qx_i8, uint32_t* qx_i8_b4, float4* slab_meta,
    float* v_part, float* v_out, uint32_t* v_counters,
    int B, int K, int R, bool exact_15bit, bool zero_skip, bool uv_int8, bool x_already_rotated, cudaStream_t stream
);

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
);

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
);

template <typename scalar_t>
void launch_entrolut_decompress_v2(
    const uint8_t* bitstream_data, const uint32_t* slab_offsets,
    const uint16_t* thread_byte_offs, const uint32_t* v2_super_lut32,
    const __half* scales, scalar_t* w_out,
    int M, int K, int num_groups, int slabs_per_group,
    int max_slab_bytes, bool scales_transposed, bool apply_scales, cudaStream_t stream
);

} // namespace entrolut

struct StreamCounters {
    torch::Tensor tile_counters;
    torch::Tensor v_counters;
    torch::Tensor v_ready;
};

// CUDAGraph-safe counter acquisition:
// - Normal eager streams: cached per (device, stream) with initial capacity 16384 tiles (covers M up to 524,288, incl. lm_head)
// and self-resetting kernels (zero memset overhead on warm calls and on pre-warmed CUDAGraph streams).
// - Active CUDAGraph capture on an uncached stream (e.g. `with torch.cuda.graph(g):` without prior same-stream warmup):
// returns fresh graph-pool-owned zeroed counters WITHOUT inserting them into the global cache (no dangling pool pointers).
static StreamCounters acquire_stream_counters(const torch::Device& dev, cudaStream_t stream, int64_t min_tiles) {
    static std::mutex mu;
    static std::unordered_map<uint64_t, StreamCounters> cache;

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &capture_status);
    bool is_capturing = (capture_status != cudaStreamCaptureStatusNone);

    uint64_t key = (static_cast<uint64_t>(dev.index()) << 56) ^ reinterpret_cast<uintptr_t>(stream);
    int64_t cap = std::max<int64_t>(16384, min_tiles);

    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = cache.find(key);
        if (it != cache.end() && it->second.tile_counters.numel() >= min_tiles) {
            return it->second;
        }
        if (!is_capturing) {
            auto opts = torch::TensorOptions().dtype(torch::kInt32).device(dev);
            if (it == cache.end()) {
                StreamCounters sc;
                sc.tile_counters = torch::zeros({cap}, opts);
                sc.v_counters = torch::zeros({16}, opts);
                sc.v_ready = torch::zeros({4}, opts);
                auto res = cache.emplace(key, std::move(sc));
                return res.first->second;
            } else {
                it->second.tile_counters = torch::zeros({cap}, opts);
                return it->second;
            }
        }
    }

    auto opts = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    StreamCounters local_sc;
    local_sc.tile_counters = torch::zeros({std::max<int64_t>(min_tiles, 1)}, opts);
    local_sc.v_counters = torch::zeros({16}, opts);
    local_sc.v_ready = torch::zeros({4}, opts);
    return local_sc;
}

static inline void check_cuda_contig(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

torch::Tensor fwht_256_cuda(torch::Tensor x) {
    check_cuda_contig(x, "x");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    int64_t K = x.size(-1);
    TORCH_CHECK(K > 0 && (K % 256) == 0, "K must be a positive multiple of 256, got ", K);
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 || x.scalar_type() == torch::kBFloat16, "x must be fp16/bf16");

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    auto out = torch::empty_like(x);
    int total_rows = static_cast<int>(x.numel() / K);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (x.scalar_type() == torch::kFloat16) {
        entrolut::launch_fwht_256<__half>(
            reinterpret_cast<const __half*>(x.data_ptr()),
            reinterpret_cast<__half*>(out.data_ptr()), total_rows, static_cast<int>(K), stream
        );
    } else {
        entrolut::launch_fwht_256<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), total_rows, static_cast<int>(K), stream
        );
    }
    return out;
}

torch::Tensor entrolut_gemv_cuda(
    torch::Tensor x,
    torch::Tensor bitstream_data,
    torch::Tensor slab_offsets,
    torch::Tensor thread_byte_offsets,
    torch::Tensor dec_lut,
    torch::Tensor scales,
    c10::optional<torch::Tensor> U_opt,
    c10::optional<torch::Tensor> V_opt,
    c10::optional<torch::Tensor> bias_opt,
    int64_t M,
    int64_t K,
    int64_t group_k,
    int64_t max_slab_bytes,
    bool scales_transposed,
    bool x_already_rotated,
    int64_t variant,
    int64_t mode,
    int64_t split_k_param
) {
    check_cuda_contig(x, "x");
    check_cuda_contig(bitstream_data, "bitstream_data");
    check_cuda_contig(slab_offsets, "slab_offsets");
    check_cuda_contig(thread_byte_offsets, "thread_byte_offsets");
    check_cuda_contig(dec_lut, "dec_lut");
    check_cuda_contig(scales, "scales");

    TORCH_CHECK(x.dim() == 2, "x must be 2D [B, K]");
    int64_t B = x.size(0);
    int64_t max_b = (variant == 6 || variant == 7) ? 5 : 4;
    TORCH_CHECK(B >= 1 && B <= max_b, "fused entrolut_gemv_cuda supports B in 1..", max_b, " for variant ", variant, ", got ", B);
    TORCH_CHECK(x.size(1) == K, "x.size(1) must equal K");
    TORCH_CHECK(M > 0 && (M % 32) == 0, "M must be a multiple of 32");
    TORCH_CHECK(K > 0 && (K % 512) == 0, "K must be a multiple of 512");
    TORCH_CHECK(group_k >= 512 && (group_k % 512) == 0 && (K % group_k) == 0, "group_k must be multiple of 512 dividing K");
    TORCH_CHECK(bitstream_data.element_size() == 1, "bitstream_data must be 1-byte dtype");
    TORCH_CHECK(slab_offsets.element_size() == 4, "slab_offsets must be 4-byte dtype");
    TORCH_CHECK(thread_byte_offsets.element_size() == 2, "thread_byte_offsets must be 2-byte dtype");
    int lut_mode = 0;
    int lut_words = static_cast<int>(dec_lut.numel());
    if (variant == 6 || variant == 7) {
        TORCH_CHECK(dec_lut.element_size() == 4, "dp4a dec_lut must be 4-byte dtype");
        if (lut_words == 288) {
            lut_mode = 1;
        } else if (lut_words == 516) {
            lut_mode = 2;
        } else if (lut_words == 1024) {
            lut_mode = 0;
        } else {
            TORCH_CHECK(false, "dp4a dec_lut must have numel in {288, 516, 1024}, got ", lut_words);
        }
    } else if (variant >= 4) {
        TORCH_CHECK(dec_lut.element_size() == 4 && lut_words == 1024, "direct dec_lut must be 1024 x 4-byte");
    } else {
        TORCH_CHECK(dec_lut.element_size() == 2 && lut_words == 1024, "actlut dec_lut must be 1024 x 2-byte");
    }
    TORCH_CHECK(scales.scalar_type() == torch::kFloat16, "scales must be float16");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 || x.scalar_type() == torch::kBFloat16, "x must be fp16/bf16");

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int R = 0;
    const __half* U_ptr = nullptr;
    const __half* V_ptr = nullptr;
    if (U_opt.has_value() && V_opt.has_value() && U_opt->numel() > 0 && V_opt->numel() > 0) {
        check_cuda_contig(*U_opt, "U");
        check_cuda_contig(*V_opt, "V");
        TORCH_CHECK(U_opt->scalar_type() == torch::kFloat16 && V_opt->scalar_type() == torch::kFloat16, "U, V must be fp16");
        R = static_cast<int>(U_opt->size(1));
        U_ptr = reinterpret_cast<const __half*>(U_opt->data_ptr());
        V_ptr = reinterpret_cast<const __half*>(V_opt->data_ptr());
    }

    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->numel() > 0) {
        check_cuda_contig(*bias_opt, "bias");
        TORCH_CHECK(bias_opt->scalar_type() == x.scalar_type() && bias_opt->numel() == M, "bias mismatch");
        bias_ptr = bias_opt->data_ptr();
    }

    torch::Tensor x_rot, v_out, v_part, qx_i15, qx_i8, slab_meta;
    StreamCounters sc;
    float* v_out_ptr = nullptr;
    float* v_part_ptr = nullptr;
    uint2* qx_i15_ptr = nullptr;
    uint32_t* qx_i8_ptr = nullptr;
    float4* slab_meta_ptr = nullptr;
    uint32_t* tile_counters_ptr = nullptr;

    if (variant == 6 || variant == 7) {
        bool exact_15bit = (variant == 6);
        int64_t num_k_slabs = K / 512;
        if (exact_15bit) {
            qx_i15 = torch::empty({B, num_k_slabs, 128, 2}, x.options().dtype(torch::kInt32));
            qx_i15_ptr = reinterpret_cast<uint2*>(qx_i15.data_ptr());
        } else {
            qx_i8 = torch::empty({B, num_k_slabs, 128}, x.options().dtype(torch::kInt32));
            qx_i8_ptr = reinterpret_cast<uint32_t*>(qx_i8.data_ptr());
        }
        slab_meta = torch::empty({B, num_k_slabs, 4}, x.options().dtype(torch::kFloat32));
        slab_meta_ptr = reinterpret_cast<float4*>(slab_meta.data_ptr());

        sc = acquire_stream_counters(x.device(), stream, M / 32);
        tile_counters_ptr = reinterpret_cast<uint32_t*>(sc.tile_counters.data_ptr<int32_t>());
        uint32_t* v_counters_ptr = reinterpret_cast<uint32_t*>(sc.v_counters.data_ptr<int32_t>());

        if (R > 0) {
            v_out = torch::empty({B, R}, x.options().dtype(torch::kFloat32));
            v_out_ptr = v_out.data_ptr<float>();
            if (num_k_slabs > 1) {
                v_part = torch::empty({num_k_slabs, B, R}, x.options().dtype(torch::kFloat32));
                v_part_ptr = v_part.data_ptr<float>();
            }
        }
        if (x.scalar_type() == torch::kFloat16) {
            entrolut::launch_fwht_quant_vproj_dp4a<__half>(
                reinterpret_cast<const __half*>(x.data_ptr()), V_ptr,
                qx_i15_ptr, qx_i8_ptr, slab_meta_ptr, v_part_ptr, v_out_ptr, v_counters_ptr,
                static_cast<int>(B), static_cast<int>(K), R, exact_15bit, x_already_rotated, stream
            );
        } else {
            entrolut::launch_fwht_quant_vproj_dp4a<__nv_bfloat16>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), V_ptr,
                qx_i15_ptr, qx_i8_ptr, slab_meta_ptr, v_part_ptr, v_out_ptr, v_counters_ptr,
                static_cast<int>(B), static_cast<int>(K), R, exact_15bit, x_already_rotated, stream
            );
        }
        x_rot = x;
    } else if (R > 0) {
        v_out = torch::empty({B, R}, x.options().dtype(torch::kFloat32));
        v_out_ptr = v_out.data_ptr<float>();
        x_rot = x_already_rotated ? x : torch::empty_like(x);
        if (x.scalar_type() == torch::kFloat16) {
            entrolut::launch_fwht_and_vproj<__half>(
                reinterpret_cast<const __half*>(x.data_ptr()), V_ptr,
                reinterpret_cast<__half*>(x_rot.data_ptr()), v_out_ptr,
                static_cast<int>(B), static_cast<int>(K), R, x_already_rotated, stream
            );
        } else {
            entrolut::launch_fwht_and_vproj<__nv_bfloat16>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), V_ptr,
                reinterpret_cast<__nv_bfloat16*>(x_rot.data_ptr()), v_out_ptr,
                static_cast<int>(B), static_cast<int>(K), R, x_already_rotated, stream
            );
        }
    } else {
        if (x_already_rotated) {
            x_rot = x;
        } else {
            x_rot = torch::empty_like(x);
            if (x.scalar_type() == torch::kFloat16) {
                entrolut::launch_fwht_256<__half>(
                    reinterpret_cast<const __half*>(x.data_ptr()),
                    reinterpret_cast<__half*>(x_rot.data_ptr()), static_cast<int>(B), static_cast<int>(K), stream
                );
            } else {
                entrolut::launch_fwht_256<__nv_bfloat16>(
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(x_rot.data_ptr()), static_cast<int>(B), static_cast<int>(K), stream
                );
            }
        }
    }

    auto y_out = torch::empty({B, M}, x.options());

    torch::Tensor splitk_partials;
    float* partials_ptr = nullptr;
    int eff_split_k = static_cast<int>(split_k_param);
    if ((mode == 0 || mode == 2) && eff_split_k > 1) {
        int num_k_slabs = static_cast<int>(K / 512);
        if (eff_split_k > num_k_slabs) eff_split_k = num_k_slabs;
        if (eff_split_k > 1) {
            splitk_partials = torch::empty({eff_split_k, B, M}, x.options().dtype(torch::kFloat32));
            partials_ptr = splitk_partials.data_ptr<float>();
        }
    }

    int num_groups = static_cast<int>(K / group_k);
    int slabs_per_group = static_cast<int>(group_k / 512);

    const uint8_t* bs_ptr = reinterpret_cast<const uint8_t*>(bitstream_data.data_ptr());
    const uint32_t* so_ptr = reinterpret_cast<const uint32_t*>(slab_offsets.data_ptr());
    const uint16_t* tbo_ptr = reinterpret_cast<const uint16_t*>(thread_byte_offsets.data_ptr());
    const void* lut_ptr = dec_lut.data_ptr();
    const __half* sc_ptr = reinterpret_cast<const __half*>(scales.data_ptr());

    if (x.scalar_type() == torch::kFloat16) {
        entrolut::launch_entrolut_gemv<__half>(
            reinterpret_cast<const __half*>(x_rot.data_ptr()), qx_i15_ptr, qx_i8_ptr, slab_meta_ptr,
            bs_ptr, so_ptr, tbo_ptr, lut_ptr, sc_ptr, U_ptr, v_out_ptr,
            reinterpret_cast<const __half*>(bias_ptr), reinterpret_cast<__half*>(y_out.data_ptr()),
            partials_ptr, tile_counters_ptr, static_cast<int>(B), static_cast<int>(M), static_cast<int>(K),
            num_groups, slabs_per_group, R, static_cast<int>(max_slab_bytes), lut_mode, lut_words, scales_transposed,
            static_cast<int>(variant), static_cast<int>(mode), eff_split_k, stream
        );
    } else {
        entrolut::launch_entrolut_gemv<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_rot.data_ptr()), qx_i15_ptr, qx_i8_ptr, slab_meta_ptr,
            bs_ptr, so_ptr, tbo_ptr, lut_ptr, sc_ptr, U_ptr, v_out_ptr,
            reinterpret_cast<const __nv_bfloat16*>(bias_ptr), reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr()),
            partials_ptr, tile_counters_ptr, static_cast<int>(B), static_cast<int>(M), static_cast<int>(K),
            num_groups, slabs_per_group, R, static_cast<int>(max_slab_bytes), lut_mode, lut_words, scales_transposed,
            static_cast<int>(variant), static_cast<int>(mode), eff_split_k, stream
        );
    }
    return y_out;
}

torch::Tensor entrolut_gemv_v2_cuda(
    torch::Tensor x,
    torch::Tensor bitstream_data,
    torch::Tensor slab_offsets,
    torch::Tensor thread_byte_offsets,
    torch::Tensor dec_lut,
    torch::Tensor scales,
    c10::optional<torch::Tensor> U_opt,
    c10::optional<torch::Tensor> V_opt,
    c10::optional<torch::Tensor> u_scale_opt,
    c10::optional<torch::Tensor> v_scale_opt,
    c10::optional<torch::Tensor> bias_opt,
    int64_t M,
    int64_t K,
    int64_t group_k,
    int64_t max_slab_bytes,
    bool scales_transposed,
    bool x_already_rotated,
    bool exact_15bit,
    bool zero_skip,
    int64_t mode,
    int64_t split_k_param
) {
    check_cuda_contig(x, "x");
    check_cuda_contig(bitstream_data, "bitstream_data");
    check_cuda_contig(slab_offsets, "slab_offsets");
    check_cuda_contig(thread_byte_offsets, "thread_byte_offsets");
    check_cuda_contig(dec_lut, "dec_lut");
    check_cuda_contig(scales, "scales");

    TORCH_CHECK(x.dim() == 2, "x must be 2D [B, K]");
    int64_t B = x.size(0);
    TORCH_CHECK(B >= 1 && B <= 5, "fused entrolut_gemv_v2_cuda supports B in 1..5, got ", B);
    TORCH_CHECK(x.size(1) == K, "x.size(1) must equal K");
    TORCH_CHECK(M > 0 && (M % 32) == 0, "M must be a multiple of 32");
    TORCH_CHECK(K > 0 && (K % 1024) == 0, "v2 K must be a multiple of 1024, got ", K);
    TORCH_CHECK(group_k >= 1024 && (group_k % 1024) == 0 && (K % group_k) == 0, "v2 group_k must be multiple of 1024 dividing K");
    TORCH_CHECK(bitstream_data.element_size() == 1, "bitstream_data must be 1-byte dtype");
    TORCH_CHECK(slab_offsets.element_size() == 4, "slab_offsets must be 4-byte dtype");
    TORCH_CHECK(thread_byte_offsets.element_size() == 2, "thread_byte_offsets must be 2-byte dtype");
    TORCH_CHECK(dec_lut.element_size() == 4 && dec_lut.numel() == 1024, "v2 dec_lut must be 1024 x 4-byte");
    TORCH_CHECK(scales.scalar_type() == torch::kFloat16, "scales must be float16");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 || x.scalar_type() == torch::kBFloat16, "x must be fp16/bf16");

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int R = 0;
    bool uv_int8 = false;
    const void* U_ptr = nullptr;
    const void* V_ptr = nullptr;
    const __half* u_scale_ptr = nullptr;
    const __half* v_scale_ptr = nullptr;

    if (U_opt.has_value() && V_opt.has_value() && U_opt->numel() > 0 && V_opt->numel() > 0) {
        check_cuda_contig(*U_opt, "U");
        check_cuda_contig(*V_opt, "V");
        TORCH_CHECK(U_opt->scalar_type() == V_opt->scalar_type(), "U and V must share dtype");
        R = static_cast<int>(U_opt->size(1));
        U_ptr = U_opt->data_ptr();
        V_ptr = V_opt->data_ptr();
        if (U_opt->scalar_type() == torch::kInt8) {
            uv_int8 = true;
            TORCH_CHECK(u_scale_opt.has_value() && v_scale_opt.has_value(), "u_scale and v_scale required for int8 U/V");
            check_cuda_contig(*u_scale_opt, "u_scale");
            check_cuda_contig(*v_scale_opt, "v_scale");
            TORCH_CHECK(u_scale_opt->scalar_type() == torch::kFloat16 && u_scale_opt->numel() == M, "u_scale must be fp16[M]");
            TORCH_CHECK(v_scale_opt->scalar_type() == torch::kFloat16 && v_scale_opt->numel() == R, "v_scale must be fp16[R]");
            u_scale_ptr = reinterpret_cast<const __half*>(u_scale_opt->data_ptr());
            v_scale_ptr = reinterpret_cast<const __half*>(v_scale_opt->data_ptr());
        } else {
            TORCH_CHECK(U_opt->scalar_type() == torch::kFloat16, "v2 U/V must be int8 or float16");
        }
    }

    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->numel() > 0) {
        check_cuda_contig(*bias_opt, "bias");
        TORCH_CHECK(bias_opt->scalar_type() == x.scalar_type() && bias_opt->numel() == M, "bias mismatch");
        bias_ptr = bias_opt->data_ptr();
    }

    int64_t num_k_slabs = K / 1024;
    StreamCounters sc = acquire_stream_counters(x.device(), stream, M / 32);
    uint32_t* tile_counters_ptr = reinterpret_cast<uint32_t*>(sc.tile_counters.data_ptr<int32_t>());
    uint32_t* v_counters_ptr = reinterpret_cast<uint32_t*>(sc.v_counters.data_ptr<int32_t>());
    uint32_t* v_ready_ptr = reinterpret_cast<uint32_t*>(sc.v_ready.data_ptr<int32_t>());

    int num_groups = static_cast<int>(K / group_k);
    int slabs_per_group = static_cast<int>(group_k / 1024);
    const uint8_t* bs_ptr = reinterpret_cast<const uint8_t*>(bitstream_data.data_ptr());
    const uint32_t* so_ptr = reinterpret_cast<const uint32_t*>(slab_offsets.data_ptr());
    const uint16_t* tbo_ptr = reinterpret_cast<const uint16_t*>(thread_byte_offsets.data_ptr());
    const uint32_t* lut_ptr = reinterpret_cast<const uint32_t*>(dec_lut.data_ptr());
    const __half* sc_ptr = reinterpret_cast<const __half*>(scales.data_ptr());

    auto y_out = torch::empty({B, M}, x.options());

    // Mode 3: Single-launch fused KERNEL (no separate kernel 1 or global qx/meta buffers)
    if (mode == 3) {
        int eff_split_k = std::max(1, std::min(static_cast<int>(split_k_param), static_cast<int>(num_k_slabs)));
        torch::Tensor splitk_partials, v_out, v_part;
        float* partials_ptr = nullptr;
        float* v_out_ptr = nullptr;
        float* v_part_ptr = nullptr;
        if (eff_split_k > 1) {
            splitk_partials = torch::empty({eff_split_k, B, M}, x.options().dtype(torch::kFloat32));
            partials_ptr = splitk_partials.data_ptr<float>();
        }
        if (R > 0) {
            v_out = torch::empty({B, R}, x.options().dtype(torch::kFloat32));
            v_out_ptr = v_out.data_ptr<float>();
            int v_gsk = std::min(eff_split_k, 8);
            if (v_gsk > 1) {
                v_part = torch::empty({v_gsk, B, R}, x.options().dtype(torch::kFloat32));
                v_part_ptr = v_part.data_ptr<float>();
            }
        }
        if (x.scalar_type() == torch::kFloat16) {
            entrolut::launch_entrolut_gemv_v2_fused<__half>(
                reinterpret_cast<const __half*>(x.data_ptr()),
                bs_ptr, so_ptr, tbo_ptr, lut_ptr, sc_ptr,
                U_ptr, V_ptr, u_scale_ptr, v_scale_ptr, reinterpret_cast<const __half*>(bias_ptr),
                reinterpret_cast<__half*>(y_out.data_ptr()), partials_ptr, v_part_ptr, v_out_ptr,
                tile_counters_ptr, v_counters_ptr, v_ready_ptr,
                static_cast<int>(B), static_cast<int>(M), static_cast<int>(K),
                num_groups, slabs_per_group, R, static_cast<int>(max_slab_bytes),
                scales_transposed, x_already_rotated, exact_15bit, zero_skip, uv_int8, eff_split_k, stream
            );
        } else {
            entrolut::launch_entrolut_gemv_v2_fused<__nv_bfloat16>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                bs_ptr, so_ptr, tbo_ptr, lut_ptr, sc_ptr,
                U_ptr, V_ptr, u_scale_ptr, v_scale_ptr, reinterpret_cast<const __nv_bfloat16*>(bias_ptr),
                reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr()), partials_ptr, v_part_ptr, v_out_ptr,
                tile_counters_ptr, v_counters_ptr, v_ready_ptr,
                static_cast<int>(B), static_cast<int>(M), static_cast<int>(K),
                num_groups, slabs_per_group, R, static_cast<int>(max_slab_bytes),
                scales_transposed, x_already_rotated, exact_15bit, zero_skip, uv_int8, eff_split_k, stream
            );
        }
        return y_out;
    }

    torch::Tensor v_out, v_part, qx_i15, qx_i8, qx_i8_b4, slab_meta;
    float* v_out_ptr = nullptr;
    float* v_part_ptr = nullptr;
    uint2* qx_i15_ptr = nullptr;
    uint32_t* qx_i8_ptr = nullptr;
    uint32_t* qx_i8_b4_ptr = nullptr;

    if (exact_15bit) {
        if (zero_skip) qx_i15 = torch::empty({num_k_slabs, 256, B, 2}, x.options().dtype(torch::kInt32));
        else qx_i15 = torch::empty({B, num_k_slabs, 256, 2}, x.options().dtype(torch::kInt32));
        qx_i15_ptr = reinterpret_cast<uint2*>(qx_i15.data_ptr());
    } else {
        if (zero_skip) {
            int64_t vec_words = (B == 1) ? 1 : ((B == 2) ? 2 : 4);
            qx_i8 = torch::empty({num_k_slabs, 256, vec_words}, x.options().dtype(torch::kInt32));
            qx_i8_ptr = reinterpret_cast<uint32_t*>(qx_i8.data_ptr());
            if (B == 5) {
                qx_i8_b4 = torch::empty({num_k_slabs, 256}, x.options().dtype(torch::kInt32));
                qx_i8_b4_ptr = reinterpret_cast<uint32_t*>(qx_i8_b4.data_ptr());
            }
        } else {
            qx_i8 = torch::empty({B, num_k_slabs, 256}, x.options().dtype(torch::kInt32));
            qx_i8_ptr = reinterpret_cast<uint32_t*>(qx_i8.data_ptr());
        }
    }

    slab_meta = torch::empty({B, num_k_slabs, 4}, x.options().dtype(torch::kFloat32));
    float4* slab_meta_ptr = reinterpret_cast<float4*>(slab_meta.data_ptr());

    if (R > 0) {
        v_out = torch::empty({B, R}, x.options().dtype(torch::kFloat32));
        v_out_ptr = v_out.data_ptr<float>();
        if (num_k_slabs > 1) {
            v_part = torch::empty({num_k_slabs, B, R}, x.options().dtype(torch::kFloat32));
            v_part_ptr = v_part.data_ptr<float>();
        }
    }

    if (x.scalar_type() == torch::kFloat16) {
        entrolut::launch_fwht_quant_vproj_v2<__half>(
            reinterpret_cast<const __half*>(x.data_ptr()), V_ptr, v_scale_ptr,
            qx_i15_ptr, qx_i8_ptr, qx_i8_b4_ptr, slab_meta_ptr,
            v_part_ptr, v_out_ptr, v_counters_ptr,
            static_cast<int>(B), static_cast<int>(K), R,
            exact_15bit, zero_skip, uv_int8, x_already_rotated, stream
        );
    } else {
        entrolut::launch_fwht_quant_vproj_v2<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), V_ptr, v_scale_ptr,
            qx_i15_ptr, qx_i8_ptr, qx_i8_b4_ptr, slab_meta_ptr,
            v_part_ptr, v_out_ptr, v_counters_ptr,
            static_cast<int>(B), static_cast<int>(K), R,
            exact_15bit, zero_skip, uv_int8, x_already_rotated, stream
        );
    }

    torch::Tensor splitk_partials;
    float* partials_ptr = nullptr;
    int eff_split_k = static_cast<int>(split_k_param);
    if ((mode == 0 || mode == 2) && eff_split_k > 1) {
        int nk = static_cast<int>(num_k_slabs);
        if (eff_split_k > nk) eff_split_k = nk;
        if (eff_split_k > 1) {
            splitk_partials = torch::empty({eff_split_k, B, M}, x.options().dtype(torch::kFloat32));
            partials_ptr = splitk_partials.data_ptr<float>();
        }
    }

    if (x.scalar_type() == torch::kFloat16) {
        entrolut::launch_entrolut_gemv_v2<__half>(
            qx_i15_ptr, qx_i8_ptr, qx_i8_b4_ptr, slab_meta_ptr,
            bs_ptr, so_ptr, tbo_ptr, lut_ptr, sc_ptr,
            U_ptr, u_scale_ptr, v_out_ptr, reinterpret_cast<const __half*>(bias_ptr),
            reinterpret_cast<__half*>(y_out.data_ptr()), partials_ptr, tile_counters_ptr,
            static_cast<int>(B), static_cast<int>(M), static_cast<int>(K),
            num_groups, slabs_per_group, R, static_cast<int>(max_slab_bytes), scales_transposed,
            exact_15bit, zero_skip, uv_int8, static_cast<int>(mode), eff_split_k, stream
        );
    } else {
        entrolut::launch_entrolut_gemv_v2<__nv_bfloat16>(
            qx_i15_ptr, qx_i8_ptr, qx_i8_b4_ptr, slab_meta_ptr,
            bs_ptr, so_ptr, tbo_ptr, lut_ptr, sc_ptr,
            U_ptr, u_scale_ptr, v_out_ptr, reinterpret_cast<const __nv_bfloat16*>(bias_ptr),
            reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr()), partials_ptr, tile_counters_ptr,
            static_cast<int>(B), static_cast<int>(M), static_cast<int>(K),
            num_groups, slabs_per_group, R, static_cast<int>(max_slab_bytes), scales_transposed,
            exact_15bit, zero_skip, uv_int8, static_cast<int>(mode), eff_split_k, stream
        );
    }
    return y_out;
}

torch::Tensor entrolut_decompress_cuda(
    torch::Tensor bitstream_data,
    torch::Tensor slab_offsets,
    torch::Tensor thread_byte_offsets,
    torch::Tensor dec_lut,
    torch::Tensor scales,
    int64_t M, int64_t K, int64_t group_k, int64_t max_slab_bytes,
    bool scales_transposed, bool apply_scales, bool output_bf16
) {
    check_cuda_contig(bitstream_data, "bitstream_data");
    check_cuda_contig(slab_offsets, "slab_offsets");
    check_cuda_contig(thread_byte_offsets, "thread_byte_offsets");
    check_cuda_contig(dec_lut, "dec_lut");
    check_cuda_contig(scales, "scales");

    const at::cuda::OptionalCUDAGuard device_guard(bitstream_data.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out_dtype = output_bf16 ? torch::kBFloat16 : torch::kFloat16;
    auto w_out = torch::empty({M, K}, bitstream_data.options().dtype(out_dtype));
    int num_groups = static_cast<int>(K / group_k);
    int slabs_per_group = static_cast<int>(group_k / 512);

    const uint8_t* bs_ptr = reinterpret_cast<const uint8_t*>(bitstream_data.data_ptr());
    const uint32_t* so_ptr = reinterpret_cast<const uint32_t*>(slab_offsets.data_ptr());
    const uint16_t* tbo_ptr = reinterpret_cast<const uint16_t*>(thread_byte_offsets.data_ptr());
    const uint16_t* lut_ptr = reinterpret_cast<const uint16_t*>(dec_lut.data_ptr());
    const __half* sc_ptr = reinterpret_cast<const __half*>(scales.data_ptr());

    if (output_bf16) {
        entrolut::launch_entrolut_decompress<__nv_bfloat16>(
            bs_ptr, so_ptr, tbo_ptr, lut_ptr, sc_ptr,
            reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr()),
            static_cast<int>(M), static_cast<int>(K), num_groups, slabs_per_group,
            static_cast<int>(max_slab_bytes), scales_transposed, apply_scales, stream
        );
    } else {
        entrolut::launch_entrolut_decompress<__half>(
            bs_ptr, so_ptr, tbo_ptr, lut_ptr, sc_ptr,
            reinterpret_cast<__half*>(w_out.data_ptr()),
            static_cast<int>(M), static_cast<int>(K), num_groups, slabs_per_group,
            static_cast<int>(max_slab_bytes), scales_transposed, apply_scales, stream
        );
    }
    return w_out;
}

torch::Tensor entrolut_decompress_v2_cuda(
    torch::Tensor bitstream_data,
    torch::Tensor slab_offsets,
    torch::Tensor thread_byte_offsets,
    torch::Tensor v2_dp4a_lut32,
    torch::Tensor scales,
    int64_t M, int64_t K, int64_t group_k, int64_t max_slab_bytes,
    bool scales_transposed, bool apply_scales, bool output_bf16
) {
    check_cuda_contig(bitstream_data, "bitstream_data");
    check_cuda_contig(slab_offsets, "slab_offsets");
    check_cuda_contig(thread_byte_offsets, "thread_byte_offsets");
    check_cuda_contig(v2_dp4a_lut32, "v2_dp4a_lut32");
    check_cuda_contig(scales, "scales");
    TORCH_CHECK(K > 0 && (K % 1024) == 0, "v2 decompress K must be multiple of 1024, got ", K);
    TORCH_CHECK(group_k >= 1024 && (group_k % 1024) == 0 && (K % group_k) == 0, "v2 decompress group_k mismatch");
    TORCH_CHECK(v2_dp4a_lut32.element_size() == 4 && v2_dp4a_lut32.numel() == 1024, "v2 Super-LUT must be 1024 x 4-byte");

    const at::cuda::OptionalCUDAGuard device_guard(bitstream_data.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out_dtype = output_bf16 ? torch::kBFloat16 : torch::kFloat16;
    auto w_out = torch::empty({M, K}, bitstream_data.options().dtype(out_dtype));
    int num_groups = static_cast<int>(K / group_k);
    int slabs_per_group = static_cast<int>(group_k / 1024);

    const uint8_t* bs_ptr = reinterpret_cast<const uint8_t*>(bitstream_data.data_ptr());
    const uint32_t* so_ptr = reinterpret_cast<const uint32_t*>(slab_offsets.data_ptr());
    const uint16_t* tbo_ptr = reinterpret_cast<const uint16_t*>(thread_byte_offsets.data_ptr());
    const uint32_t* lut_ptr = reinterpret_cast<const uint32_t*>(v2_dp4a_lut32.data_ptr());
    const __half* sc_ptr = reinterpret_cast<const __half*>(scales.data_ptr());

    if (output_bf16) {
        entrolut::launch_entrolut_decompress_v2<__nv_bfloat16>(
            bs_ptr, so_ptr, tbo_ptr, lut_ptr, sc_ptr,
            reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr()),
            static_cast<int>(M), static_cast<int>(K), num_groups, slabs_per_group,
            static_cast<int>(max_slab_bytes), scales_transposed, apply_scales, stream
        );
    } else {
        entrolut::launch_entrolut_decompress_v2<__half>(
            bs_ptr, so_ptr, tbo_ptr, lut_ptr, sc_ptr,
            reinterpret_cast<__half*>(w_out.data_ptr()),
            static_cast<int>(M), static_cast<int>(K), num_groups, slabs_per_group,
            static_cast<int>(max_slab_bytes), scales_transposed, apply_scales, stream
        );
    }
    return w_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwht_256", &fwht_256_cuda, "Block-256 normalized Sylvester FWHT (CUDA)");
    m.def("entrolut_gemv", &entrolut_gemv_cuda, "Fused EntroLUT slab_k=512 GEMV (CUDA)");
    m.def("entrolut_gemv_v2", &entrolut_gemv_v2_cuda, "Fused EntroLUT slab_k=1024 single-launch GEMV (CUDA)");
    m.def("entrolut_decompress", &entrolut_decompress_cuda, "Decompress .elut slab_k=512 weights (CUDA)");
    m.def("entrolut_decompress_v2", &entrolut_decompress_v2_cuda, "Decompress .elut slab_k=1024 weights (CUDA)");
}
