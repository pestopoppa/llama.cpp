#include "norm.cuh"
#include "mmvq.cuh"
#include "mmq-q8-m1.cuh"
#include "q8-preq-emit.cuh"
#include "q36-norm-w13b.cuh"
#include "ak-tf2.cuh"
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

template <int block_size>
static __global__ void norm_f32(
        const float * x, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float2 mean_var = make_float2(0.0f, 0.0f);

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float2 s_sum2[];
    mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = (x[col] - mean) * inv_std;
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

template <int block_size, bool do_multiply = false, bool do_add = false, bool direct_mul = false>
static __global__ void rms_norm_f32(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0)) {
    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    if constexpr (do_multiply && !direct_mul) {
        const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
        const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
        const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
        mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
    }

    if constexpr (do_add) {
        const int add_row     = fastmodulo(row, add_nrows_packed);
        const int add_channel = fastmodulo(channel, add_nchannels_packed);
        const int add_sample  = fastmodulo(sample, add_nsamples_packed);
        add += add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
    }

    float4 x4;
    float  tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    if constexpr (block_size == 384) {
        ggml_cuda_memcpy_1<sizeof(x4)>(&x4, x + 4*tid);
        tmp += x4.x * x4.x;
        tmp += x4.y * x4.y;
        tmp += x4.z * x4.z;
        tmp += x4.w * x4.w;
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = x[col];
            tmp += xi * xi;
        }
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    if constexpr (block_size == 384) {
        const int col = 4*tid;
        if constexpr (do_multiply && do_add) {
            x4.x = scale * x4.x * mul[fastmodulo(col + 0, mul_ncols_packed)]
                + add[fastmodulo(col + 0, add_ncols_packed)];
            x4.y = scale * x4.y * mul[fastmodulo(col + 1, mul_ncols_packed)]
                + add[fastmodulo(col + 1, add_ncols_packed)];
            x4.z = scale * x4.z * mul[fastmodulo(col + 2, mul_ncols_packed)]
                + add[fastmodulo(col + 2, add_ncols_packed)];
            x4.w = scale * x4.w * mul[fastmodulo(col + 3, mul_ncols_packed)]
                + add[fastmodulo(col + 3, add_ncols_packed)];
        } else if constexpr (do_multiply) {
            if constexpr (direct_mul) {
                float4 mul4;
                ggml_cuda_memcpy_1<sizeof(mul4)>(&mul4, mul + col);
                x4.x = scale * x4.x * mul4.x;
                x4.y = scale * x4.y * mul4.y;
                x4.z = scale * x4.z * mul4.z;
                x4.w = scale * x4.w * mul4.w;
            } else {
                x4.x = scale * x4.x * mul[fastmodulo(col + 0, mul_ncols_packed)];
                x4.y = scale * x4.y * mul[fastmodulo(col + 1, mul_ncols_packed)];
                x4.z = scale * x4.z * mul[fastmodulo(col + 2, mul_ncols_packed)];
                x4.w = scale * x4.w * mul[fastmodulo(col + 3, mul_ncols_packed)];
            }
        } else {
            x4.x = scale * x4.x;
            x4.y = scale * x4.y;
            x4.z = scale * x4.z;
            x4.w = scale * x4.w;
        }
        ggml_cuda_memcpy_1<sizeof(x4)>(dst + col, &x4);
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            if constexpr (do_multiply && do_add) {
                const int mul_col = fastmodulo(col, mul_ncols_packed);
                const int add_col = fastmodulo(col, add_ncols_packed);
                dst[col]          = scale * x[col] * mul[mul_col] + add[add_col];
            } else if constexpr (do_multiply) {
                const int mul_col = fastmodulo(col, mul_ncols_packed);
                dst[col]          = scale * x[col] * mul[mul_col];
            } else {
                dst[col] = scale * x[col];
            }
        }
    }
}

#if defined(GGML_USE_HIP)
template <int block_size, bool do_multiply, bool cols_1536 = false>
static __global__ void __launch_bounds__(block_size)
rms_norm_w32v_f32(
        const float * x, float * dst, const int ncols,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const float eps, const float * mul,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3 mul_ncols, const uint3 mul_nrows, const uint3 mul_nchannels, const uint3 mul_nsamples) {
#if defined(__gfx90a__)
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample = blockIdx.z;
    x += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((int64_t(sample)*gridDim.y + channel)*gridDim.x + row)*ncols;
    if constexpr (do_multiply) {
        mul += fastmodulo(sample, mul_nsamples)*mul_stride_sample +
               fastmodulo(channel, mul_nchannels)*mul_stride_channel +
               fastmodulo(row, mul_nrows)*mul_stride_row;
    }

    constexpr int nvec = cols_1536 ? 2 : 4;
    float4 values[nvec];
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float tmp;
    __shared__ float partials[32];
#pragma unroll
    for (int i = 0; i < nvec; ++i) {
        const int col = 4*(tid + i*block_size);
        values[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < ncols) {
            values[i] = reinterpret_cast<const float4 *>(x)[tid + i*block_size];
        }
        if constexpr (cols_1536) {
            float sq = 0.0f;
            sq = fmaf(values[i].x, values[i].x, sq);
            sq = fmaf(values[i].y, values[i].y, sq);
            sq = fmaf(values[i].z, values[i].z, sq);
            sq = fmaf(values[i].w, values[i].w, sq);
            sq = warp_reduce_sum(sq);
            if ((tid % WARP_SIZE) == 0 && col < ncols) {
                partials[tid/WARP_SIZE + i*(block_size/WARP_SIZE)] = sq;
            }
        } else {
            if (col < ncols) {
                sum.x = fmaf(values[i].x, values[i].x, sum.x);
                sum.y = fmaf(values[i].y, values[i].y, sum.y);
                sum.z = fmaf(values[i].z, values[i].z, sum.z);
                sum.w = fmaf(values[i].w, values[i].w, sum.w);
            }
        }
    }

    if constexpr (!cols_1536) {
        // Four adjacent base threads become one thread; retain their reduction tree.
        tmp = (sum.x + sum.y) + (sum.z + sum.w);
        tmp = warp_reduce_sum<8>(tmp);
        if constexpr (block_size == 64) {
            const float p = __shfl(tmp, (tid & 7)*8, 64);
            tmp = warp_reduce_sum((tid % WARP_SIZE) < 8 ? p : 0.0f);
        } else {
            if ((tid & 7) == 0) {
                partials[tid/8] = tmp;
            }
        }
    }
    if constexpr (block_size > 64) {
        __syncthreads();
        const int lane = tid % WARP_SIZE;
        if constexpr (cols_1536) {
            tmp = lane < 12 ? partials[lane] : 0.0f;
        } else {
            tmp = partials[lane];
        }
        tmp = warp_reduce_sum(tmp);
    }
    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);
#pragma unroll
    for (int i = 0; i < nvec; ++i) {
        const int col = 4*(tid + i*block_size);
        if (col < ncols) {
            float4 v = values[i];
            v.x = scale * v.x;
            v.y = scale * v.y;
            v.z = scale * v.z;
            v.w = scale * v.w;
            if constexpr (do_multiply) {
                const int mc = fastmodulo(col, mul_ncols);
                const float4 w = mul_ncols.z == 1 ? make_float4(mul[0], mul[0], mul[0], mul[0]) :
                    *reinterpret_cast<const float4 *>(mul + mc);
                v.x *= w.x;
                v.y *= w.y;
                v.z *= w.z;
                v.w *= w.w;
            }
            reinterpret_cast<float4 *>(dst)[tid + i*block_size] = v;
        }
    }
#else
    GGML_UNUSED_VARS(x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul,
                    mul_stride_row, mul_stride_channel, mul_stride_sample,
                    mul_ncols, mul_nrows, mul_nchannels, mul_nsamples);
    NO_DEVICE_CODE;
#endif
}

static bool rms_norm_w32v_layout(const float * p, int64_t sr, int64_t sc, int64_t ss,
                                  int64_t nr, int64_t nc, int64_t ns) {
    return (reinterpret_cast<uintptr_t>(p) % 16) == 0 &&
           (nr == 1 || sr % 4 == 0) && (nc == 1 || sc % 4 == 0) && (ns == 1 || ss % 4 == 0);
}

template <bool do_multiply>
static bool rms_norm_w32v_cuda(
        const float * x, float * dst, int ncols, int nrows, int nchannels, int nsamples,
        int64_t stride_row, int64_t stride_channel, int64_t stride_sample, float eps, cudaStream_t stream,
        const float * mul = nullptr, int64_t mul_stride_row = 0, int64_t mul_stride_channel = 0,
        int64_t mul_stride_sample = 0, uint32_t mul_ncols = 1, uint32_t mul_nrows = 1,
        uint32_t mul_nchannels = 1, uint32_t mul_nsamples = 1) {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_HIP_RMSNORM_W32V");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    if (!enabled || ncols < 4 || ncols > 4096 || ncols % 4 != 0 ||
        nrows < 1 || nchannels < 1 || nsamples < 1 ||
        reinterpret_cast<uintptr_t>(dst) % 16 != 0 ||
        !rms_norm_w32v_layout(x, stride_row, stride_channel, stride_sample, nrows, nchannels, nsamples)) {
        return false;
    }
    if constexpr (do_multiply) {
        if (mul == nullptr || mul_ncols == 0 || (mul_ncols != 1 && mul_ncols % 4 != 0) ||
            mul_nrows == 0 || mul_nchannels == 0 || mul_nsamples == 0 ||
            !rms_norm_w32v_layout(mul, mul_stride_row, mul_stride_channel, mul_stride_sample,
                                   mul_nrows, mul_nchannels, mul_nsamples)) {
            return false;
        }
    }
    if (!GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return false;
    }
    const dim3 grid(nrows, nchannels, nsamples);
    const uint3 mc = init_fastdiv_values(mul_ncols);
    const uint3 mr = init_fastdiv_values(mul_nrows);
    const uint3 mh = init_fastdiv_values(mul_nchannels);
    const uint3 ms = init_fastdiv_values(mul_nsamples);
    if (ncols < 1024) {
        rms_norm_w32v_f32<64, do_multiply><<<grid, 64, 0, stream>>>(
            x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mc, mr, mh, ms);
    } else if (ncols == 1536) {
        rms_norm_w32v_f32<256, do_multiply, true><<<grid, 256, 0, stream>>>(
            x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mc, mr, mh, ms);
    } else {
        rms_norm_w32v_f32<256, do_multiply><<<grid, 256, 0, stream>>>(
            x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mc, mr, mh, ms);
    }
    return true;
}
#endif

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum(sum_xx);
    sum_xg = warp_reduce_sum(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    ggml_cuda_pdl_lc();

    // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
    const float scale = rsqrtf(fmaxf(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * x[col];
    }
}

static void norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

static void rms_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    if (rms_norm_w32v_cuda<false>(x, dst, ncols, nrows, nchannels, nsamples,
            stride_row, stride_channel, stride_sample, eps, stream)) {
        return;
    }
#endif
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols == 1536) {
        const dim3 block_dims(384, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, 12 * sizeof(float), stream};
        ggml_cuda_kernel_launch(rms_norm_f32<384, false>, launch_params,
            x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0));
    } else if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<256, false>, launch_params,
            x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0));
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<1024, false>, launch_params, x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0));
    }
}

static void rms_norm_mul_f32_cuda(const float *  x,
                                  const float *  mul,
                                  const float *  add,
                                  float *        dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (mul == nullptr) {
        rms_norm_f32_cuda(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
#if defined(GGML_USE_HIP)
    if (add == nullptr && rms_norm_w32v_cuda<true>(x, dst, ncols, nrows, nchannels, nsamples,
            stride_row, stride_channel, stride_sample, eps, stream, mul,
            mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols, mul_nrows, mul_nchannels, mul_nsamples)) {
        return;
    }
#endif
    if (add == nullptr) {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
        if (ncols == 1536 && mul_ncols == 1536 && mul_nrows == 1 && mul_nchannels == 1 && mul_nsamples == 1) {
            const dim3 block_dims(384, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 12 * sizeof(float), stream};
            ggml_cuda_kernel_launch(rms_norm_f32<384, true, false, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0));
        } else if (ncols == 1536) {
            const dim3 block_dims(384, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 12 * sizeof(float), stream};
            ggml_cuda_kernel_launch(rms_norm_f32<384, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0));
        } else if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<256, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0));
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<1024, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0));
        }
    } else {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        if (ncols == 1536) {
            const dim3 block_dims(384, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 12 * sizeof(float), stream};
            ggml_cuda_kernel_launch(rms_norm_f32<384, true, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed);
        } else if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims,block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<256, true, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<1024, true, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed);
        }
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

#if defined(GGML_USE_HIP)
// WAVE 24C-4: Single-pass 576T float4 RMSNorm+mul + capture-scoped Q8_1 (ds_mode=2) for Ink2 E=2304.
// Replaces rms_norm_f32<1024> + subsequent quantize_q8_1_1d<0> on loop layers (~400 calls on Ink2 tg16).
static __global__ void __launch_bounds__(576, 2)
k_rms_norm_mul_e2304_q8_1(
        const float * __restrict__ x,
        const float * __restrict__ w,
        float * __restrict__       dst,
        block_q8_1 * __restrict__  q_out,
        const float                eps) {
#if defined(__gfx90a__)
    constexpr int E        = 2304;
    constexpr int NWARPS   = 9; // 576 / 64
    constexpr int E_BLOCKS = E / QK8_1; // 72
    constexpr int P_BLOCKS = GGML_PAD(E, MATRIX_ROW_PADDING) / QK8_1;

    __shared__ float s_red[NWARPS];

    const int t    = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 6;
    const int lane = tid & 63;

    const float4 xv = ((const float4 *) (x + (int64_t) t * E))[tid];
    const float4 wv = ((const float4 *) w)[tid];
    const float  sq = warp_reduce_sum<64, true>(
        fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w))));
    if (lane == 0) {
        s_red[warp] = sq;
    }
    __syncthreads();

    float inv_rms_lane = 0.0f;
    if (lane == 0) {
        const float tot =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] +
            s_red[5] + s_red[6] + s_red[7] + s_red[8];
        inv_rms_lane = rsqrtf(tot / (float) E + eps);
    }
    const float  inv_rms = __shfl(inv_rms_lane, 0, 64);
    const float4 ov = make_float4(
        xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
        xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
    ((float4 *) (dst + (int64_t) t * E))[tid] = ov;

    float amax = fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w)));
    asm volatile(
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(amax));

    const float d  = amax / 127.0f;
    const bool  nz = d > 0.0f;
    char4 q4;
    q4.x = nz ? (int8_t) roundf(ov.x / d) : 0;
    q4.y = nz ? (int8_t) roundf(ov.y / d) : 0;
    q4.z = nz ? (int8_t) roundf(ov.z / d) : 0;
    q4.w = nz ? (int8_t) roundf(ov.w / d) : 0;

    float qs_sum = (float) ((int) q4.x + (int) q4.y + (int) q4.z + (int) q4.w);
    asm volatile(
        "s_nop 2\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_add_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(qs_sum));

    block_q8_1 * q_row = q_out + (int64_t) t * P_BLOCKS;
    const int ib  = tid >> 3;
    const int iq4 = tid & 7;
    ((char4 *) q_row[ib].qs)[iq4] = q4;
    if (iq4 == 0) {
        q_row[ib].ds = make_half2(__float2half(d), __short_as_half(short(qs_sum)));
    }
    constexpr int PAD_LANES = (P_BLOCKS - E_BLOCKS) * 8;
    if (tid < PAD_LANES) {
        const int pib  = E_BLOCKS + (tid >> 3);
        const int piq4 = tid & 7;
        ((char4 *) q_row[pib].qs)[piq4] = make_char4(0, 0, 0, 0);
        if (piq4 == 0) {
            q_row[pib].ds = make_half2(0.0f, 0.0f);
        }
    }
#else
    GGML_UNUSED_VARS(x, w, dst, q_out, eps);
    NO_DEVICE_CODE;
#endif
}
#endif

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float * src0_d = (const float *) rms_norm_src->data;
    const float * mul_d = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_d = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_d = (float *) mul_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

#if defined(GGML_USE_HIP)
    if (ne00 == 2304 && ne02 == 1 && ne03 == 1 && ne01 >= 1 && ne01 <= MMVQ_MAX_BATCH_SIZE &&
        mul_ncols == 2304 && mul_nrows == 1 && mul_nchannels == 1 && mul_nsamples == 1 &&
        ggml_is_contiguous(rms_norm_src) && ggml_is_contiguous(mul_tensor) &&
        GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc) &&
        (((uintptr_t) src0_d) & 15u) == 0 && (((uintptr_t) mul_d) & 15u) == 0 && (((uintptr_t) dst_d) & 15u) == 0) {
        void * q8_1_ptr = ggml_cuda_mmvq_q8_1_graph_cache_alloc(ctx, mul_tensor, /*ds_mode=*/2, nullptr);
        if (q8_1_ptr != nullptr) {
            k_rms_norm_mul_e2304_q8_1<<<(unsigned) ne01, 576, 0, stream>>>(
                src0_d, mul_d, dst_d, (block_q8_1 *) q8_1_ptr, eps);
            return;
        }
    }
#endif

    rms_norm_mul_f32_cuda(src0_d, mul_d, nullptr, dst_d,
                          ne00, ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ 0, 0, 0,
                          0, 0, 0, 0,
                          eps, stream);
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_d  = (const float *) rms_norm_src->data;
    const float *       mul_d   = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d   = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_d   = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_d   = nullptr;
    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_d   = (float *) add_tensor->src[1]->data;
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_d   = (float *) add_tensor->src[0]->data;
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float *      dst_d  = (float *) add_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d,add_d,dst_d,
                          ne00,ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ add_s01, add_s02, add_s03,
                          add_ncols, add_nrows, add_nchannels, add_nsamples,
                          eps, stream);
}

// AK-RF-27B-TAIL-FUSE G1: residual ADD + RMS_NORM + MUL(weight) in one launch (GGML_CUDA_AK_ADD_RMS_NORM=1, default
// off). One block per row writes the residual sum s = a + b (the ADD node, still consumed by the next residual add) and
// dst = rsqrt(mean(s^2) + eps) * s * w (the MUL node). The per-thread column loop, the block size (256 below 1024 columns,
// else 1024) and the expression order are those of rms_norm_f32<block_size, true> fed by k_bin_bcast's fp32 a + b, so
// the fused outputs are bit-identical to the unfused ADD -> rms_norm+mul pair. ncols == 1536 (the 384-thread float4
// variant) is not fused.


template <int block_size, bool hc_rows = false>
static __global__ void ak_add_rms_norm_mul_f32(const float * __restrict__ a, const float * __restrict__ b,
                                               float * sum, float * dst, const float * __restrict__ w,
                                               const int ncols, const float eps,
                                               int32_t * __restrict__ aq = nullptr, float * __restrict__ ad = nullptr) {
    const int64_t row = (int64_t) blockIdx.x * ncols;
    const int     tid = threadIdx.x;

    a   += row;
    b   += row;
    sum += row;
    dst += row;
    if constexpr (hc_rows) {
        w += row;
    }

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = a[col] + b[col];
        sum[col] = xi;
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    // sum[col] was written by this same thread above (and may alias a or b element-for-element)
    for (int col = tid; col < ncols; col += block_size) {
        const float y = scale * sum[col] * w[col];
        dst[col] = y;
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
        if constexpr (block_size == 1024) {
            if (aq != nullptr && blockIdx.x == 0) {
                q8_preq_emit_32lane(y, col >> 5, tid, aq, ad);
            }
        }
#endif
    }
#if !(defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2))
    GGML_UNUSED_VARS(aq, ad);
#endif
}

// WAVE 24A: Compile-time unrolled 5-register variant for 27B ncols=5120 (exact bit-for-bit order of <1024>,
// zero dynamic VGPR indexing, zero global sum[col] re-read).
// WAVE 26A: Optional inline {aq, ad} emission for nrows==1 (0 extra launch cost).
static __global__ void __launch_bounds__(1024, 1)
ak_add_rms_norm_mul_f32_5120(const float * __restrict__ a, const float * __restrict__ b,
                             float * sum, float * dst, const float * __restrict__ w,
                             const float eps,
                             int32_t * __restrict__ aq = nullptr, float * __restrict__ ad = nullptr) {
    const int64_t row = (int64_t) blockIdx.x * 5120;
    const int     tid = threadIdx.x;

    a   += row;
    b   += row;
    sum += row;
    dst += row;

    const float r0 = a[tid +    0] + b[tid +    0]; sum[tid +    0] = r0;
    const float r1 = a[tid + 1024] + b[tid + 1024]; sum[tid + 1024] = r1;
    const float r2 = a[tid + 2048] + b[tid + 2048]; sum[tid + 2048] = r2;
    const float r3 = a[tid + 3072] + b[tid + 3072]; sum[tid + 3072] = r3;
    const float r4 = a[tid + 4096] + b[tid + 4096]; sum[tid + 4096] = r4;

    float tmp = r0 * r0;
    tmp += r1 * r1;
    tmp += r2 * r2;
    tmp += r3 * r3;
    tmp += r4 * r4;

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);

    const float scale = rsqrtf(tmp / 5120.0f + eps);

    const float y0 = scale * r0 * w[tid +    0]; dst[tid +    0] = y0;
    const float y1 = scale * r1 * w[tid + 1024]; dst[tid + 1024] = y1;
    const float y2 = scale * r2 * w[tid + 2048]; dst[tid + 2048] = y2;
    const float y3 = scale * r3 * w[tid + 3072]; dst[tid + 3072] = y3;
    const float y4 = scale * r4 * w[tid + 4096]; dst[tid + 4096] = y4;
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    if (aq != nullptr && blockIdx.x == 0) {
        const int bl0 = tid >> 5;
        q8_preq_emit_32lane(y0, bl0 +   0, tid, aq, ad);
        q8_preq_emit_32lane(y1, bl0 +  32, tid, aq, ad);
        q8_preq_emit_32lane(y2, bl0 +  64, tid, aq, ad);
        q8_preq_emit_32lane(y3, bl0 +  96, tid, aq, ad);
        q8_preq_emit_32lane(y4, bl0 + 128, tid, aq, ad);
    }
#else
    GGML_UNUSED_VARS(aq, ad);
#endif
}

static std::atomic<uint64_t> g_ak_add_rms_norm_n_calls{0};

uint64_t ggml_cuda_ak_add_rms_norm_n_calls() {
    return g_ak_add_rms_norm_n_calls.load();
}

bool ggml_cuda_ak_add_rms_norm_enabled() {
    static const bool enabled = [] {
        return ggml_c27r6_default_cuda_ak_add_rms_norm(getenv("GGML_CUDA_AK_ADD_RMS_NORM"));
    }();
    return enabled;
}

// [a, b] -> add -> rms_norm -> mul(w). Every tensor is F32, a / b / add / rms_norm / mul share one contiguous shape, w is
// one contiguous row of ncols; the edges are checked here (the caller checks uses with ggml_can_fuse_subgraph).
bool ggml_cuda_ak_add_rms_norm_supported(const ggml_tensor * add, const ggml_tensor * rms_norm, const ggml_tensor * mul) {
    if (add->op != GGML_OP_ADD || rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL) {
        return false;
    }
    if (rms_norm->src[0] != add) {
        return false;
    }
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : (mul->src[1] == rms_norm ? mul->src[0] : nullptr);
    if (w == nullptr || w == rms_norm) {
        return false;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    for (const ggml_tensor * t : { a, b, add, rms_norm, mul, w }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    if (!ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) || !ggml_are_same_shape(rms_norm, add) ||
        !ggml_are_same_shape(mul, add)) {
        return false;
    }
    const int64_t ncols = add->ne[0];
    const char * q4_env = getenv("GGML_HIP_Q4_REUSE_FUSE");
    const bool hc_rows = (q4_env == nullptr || atoi(q4_env) != 0) &&
        ncols == 2048 && add->ne[1] == 4 && add->ne[2] == 1 && add->ne[3] == 1 &&
        w->ne[1] == 4 && w->ne[2] == 1 && w->ne[3] == 1;
    if (ncols == 1536 || ncols > INT32_MAX || w->ne[0] != ncols ||
        (ggml_nrows(w) != 1 && !hc_rows) || ggml_nrows(add) > INT32_MAX) {
        return false;
    }
    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    if (!(eps >= 0.0f)) {
        return false;
    }
    // aliasing: the add result may reuse a / b element-for-element (same shape, contiguous) and so may the mul result;
    // any other overlap (and mul over the add result, or over w) is refused
    auto range = [](const ggml_tensor * t, int64_t & lo, int64_t & hi) {
        lo = (int64_t) t->data;
        hi = lo + (int64_t) ggml_nbytes(t);
    };
    auto ok_pair = [&](const ggml_tensor * out, const ggml_tensor * in, bool exact_ok) {
        int64_t olo, ohi, ilo, ihi;
        range(out, olo, ohi);
        range(in, ilo, ihi);
        if (ohi <= ilo || ihi <= olo) {
            return true;
        }
        return exact_ok && olo == ilo && ohi == ihi;
    };
    return ok_pair(add, a, true) && ok_pair(add, b, true) && ok_pair(add, w, false) &&
           ok_pair(mul, a, true) && ok_pair(mul, b, true) && ok_pair(mul, w, false) && ok_pair(mul, add, false);
}

void ggml_cuda_op_ak_add_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm,
                                        ggml_tensor * mul) {
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const int   ncols = (int) add->ne[0];
    const int   nrows = (int) ggml_nrows(add);
    const float * a_d = (const float *) add->src[0]->data;
    const float * b_d = (const float *) add->src[1]->data;
    float *     sum_d = (float *) add->data;
    float *     dst_d = (float *) mul->data;
    const float * w_d = (const float *) w->data;
    cudaStream_t stream = ctx.stream();

    if (g_ak_add_rms_norm_n_calls.fetch_add(1) == 0) {
        GGML_LOG_INFO("%s: AK-RF-27B-TAIL-FUSE G1 add+rms_norm+mul fused path ran (call 1, ncols=%d, nrows=%d)\n",
                      __func__, ncols, nrows);
    }

#if defined(GGML_USE_HIP)
    if (ncols == 2048 && nrows == 1 && ggml_nrows(w) == 1 && q36_norm_w13b_enabled() &&
            GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) {
        bool wide = true;
        for (const void * out : { (const void *) sum_d, (const void *) dst_d }) {
            for (const void * in : { (const void *) a_d, (const void *) b_d, (const void *) w_d }) {
                wide &= q36_norm_w13b_disjoint(out, 2048 * sizeof(float), in, 2048 * sizeof(float));
            }
        }
        int32_t * aq = nullptr;
        float * ad = nullptr;
        ggml_cuda_q8_m1_preq_claim(ctx, dst_d, 2048 / 32, &aq, &ad);
        k_q36_add_norm_w13b<<<wide ? 8 : 1, 1024, 0, stream>>>(a_d, b_d, sum_d, dst_d, w_d, eps, aq, ad);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif

    if (ggml_nrows(w) == 4) {
        ak_add_rms_norm_mul_f32<1024, true><<<nrows, 1024, 32 * sizeof(float), stream>>>(
            a_d, b_d, sum_d, dst_d, w_d, ncols, eps);
    } else if (ncols < 1024) {
        ak_add_rms_norm_mul_f32<256><<<nrows, 256, 32 * sizeof(float), stream>>>(a_d, b_d, sum_d, dst_d, w_d, ncols, eps);
    } else if (ncols == 5120) {
        int32_t * aq = nullptr;
        float   * ad = nullptr;
        if (nrows == 1) {
            ggml_cuda_q8_m1_preq_claim(ctx, dst_d, 5120 / 32, &aq, &ad);
        }
        ak_add_rms_norm_mul_f32_5120<<<nrows, 1024, 32 * sizeof(float), stream>>>(a_d, b_d, sum_d, dst_d, w_d, eps, aq, ad);
    } else {
        int32_t * aq = nullptr;
        float   * ad = nullptr;
        if (nrows == 1 && (ncols & 1023) == 0) {
            ggml_cuda_q8_m1_preq_claim(ctx, dst_d, ncols / 32, &aq, &ad);
        }
        ak_add_rms_norm_mul_f32<1024><<<nrows, 1024, 32 * sizeof(float), stream>>>(a_d, b_d, sum_d, dst_d, w_d, ncols, eps, aq, ad);
    }
    CUDA_CHECK(cudaGetLastError());
}

// C25-TAILFUSE3 (GGML_CUDA_AK_TF3_NORM_Q8MF=1, default off): fuse [ADD +] RMS_NORM + MUL(weight) -> q8mf_pre_i8
// directly into a #31898 add_scratch stage-major act buffer (same layout as mmq-q8-mf.cu: Q8MF_KS=8, Q8MF_A1=4608,
// Q8MF_MAXM=16) and cooperatively zero up to 2 non-overlapping consumer dst buffers across all 16*1024 threads.
bool ggml_cuda_ak_tf3_norm_q8mf_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_AK_TF3_NORM_Q8MF");
        return e != nullptr && atoi(e) == 1;
    }();
    return enabled;
}

#if defined(__gfx90a__)
template <int offset>
static __device__ __forceinline__ float tf3_ds_swizzle_xor_f32(float x) {
    union {
        float   f;
        int32_t i;
    } u = { x };
    u.i = __builtin_amdgcn_ds_swizzle(u.i, (offset << 10) | 0x1f);
    return u.f;
}
#endif

static __device__ __forceinline__ float tf3_reduce_max_32(float v) {
#if defined(__gfx90a__)
    v = fmaxf(v, tf3_ds_swizzle_xor_f32<16>(v));
    v = fmaxf(v, tf3_ds_swizzle_xor_f32<8>(v));
    v = fmaxf(v, tf3_ds_swizzle_xor_f32<4>(v));
    asm volatile(
        "s_nop 1\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(v));
    __builtin_amdgcn_wave_barrier();
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor(v, o, 32));
    }
    return v;
#endif
}

template <bool has_add>
static __global__ void ak_norm_mul_q8mf_f32(const float * __restrict__ a, const float * __restrict__ b,
                                            float * sum, float * dst, const float * __restrict__ w,
                                            const int ncols, const int nrows, const float eps,
                                            char * __restrict__ act,
                                            float * __restrict__ z0, const int64_t z0_s1, const int z0_N,
                                            float * __restrict__ z1, const int64_t z1_s1, const int z1_N) {
    constexpr int block_size = 1024;
    constexpr int Q8MF_KS_L  = 8;
    constexpr int Q8MF_A1_L  = Q8MF_KS_L * 512 + Q8MF_KS_L * 64; // 4608 B

    const int c      = blockIdx.x; // 0..15 (gridDim.x == 16 == Q8MF_MAXM)
    const int tid    = threadIdx.x;
    const int lane32 = tid & 31;

    // 1. Cooperative zeroing of up to 2 non-overlapping consumer dst tensors across all gridDim.x*1024 threads.
    // Fast float4 vectorized path when contiguous & 16B-aligned (0 divisions; ~20x faster than int64 div/mod on gfx90a).
    const int gtid    = c * block_size + tid;
    const int gstride = gridDim.x * block_size;
    if (z0 != nullptr) {
        if (z0_s1 == z0_N && (z0_N & 3) == 0 && (((uintptr_t) z0) & 15) == 0) {
            float4 * z0_4  = (float4 *) z0;
            const int64_t n4 = ((int64_t) nrows * z0_N) >> 2;
            const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t idx = gtid; idx < n4; idx += gstride) {
                z0_4[idx] = zero4;
            }
        } else {
            const int64_t total = (int64_t) nrows * z0_N;
            for (int64_t idx = gtid; idx < total; idx += gstride) {
                z0[(idx / z0_N) * z0_s1 + (idx % z0_N)] = 0.0f;
            }
        }
    }
    if (z1 != nullptr) {
        if (z1_s1 == z1_N && (z1_N & 3) == 0 && (((uintptr_t) z1) & 15) == 0) {
            float4 * z1_4  = (float4 *) z1;
            const int64_t n4 = ((int64_t) nrows * z1_N) >> 2;
            const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t idx = gtid; idx < n4; idx += gstride) {
                z1_4[idx] = zero4;
            }
        } else {
            const int64_t total = (int64_t) nrows * z1_N;
            for (int64_t idx = gtid; idx < total; idx += gstride) {
                z1[(idx / z1_N) * z1_s1 + (idx % z1_N)] = 0.0f;
            }
        }
    }

    if (c < nrows) {
        const int64_t row = (int64_t) c * ncols;
        const float * ar  = a + row;
        const float * br  = has_add ? (b + row) : nullptr;
        float *       sr  = has_add ? (sum + row) : nullptr;
        float *       dr  = dst + row;

        float tmp = 0.0f;
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = has_add ? (ar[col] + br[col]) : ar[col];
            if constexpr (has_add) {
                sr[col] = xi;
            }
            tmp += xi * xi;
        }

        extern __shared__ float s_sum[];
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

        const float mean  = tmp / ncols;
        const float scale = rsqrtf(mean + eps);

        // ncols % 256 == 0 guarantees every wave64 is 100% uniform on col < ncols.
        for (int col = tid; col < ncols; col += block_size) {
            const float base = has_add ? sr[col] : ar[col];
            const float val  = scale * base * w[col];
            dr[col] = val;

            const float amax = tf3_reduce_max_32(fabsf(val));
            const float d    = amax / 127.0f;
            const int   q    = !(d > 0.0f) ? 0 : (int) roundf(val / d);

            const int blk   = col >> 5;
            char *    st    = act + (int64_t) (blk / Q8MF_KS_L) * Q8MF_A1_L;
            const int b_idx = blk & (Q8MF_KS_L - 1);
            st[b_idx * 512 + ((lane32 >> 3) * 16 + c) * 8 + (lane32 & 7)] = (char) q;
            if (lane32 == 0) {
                ((float *) (st + Q8MF_KS_L * 512))[b_idx * 16 + c] = d;
            }
        }
    } else {
        // Padding columns c in [nrows..15]: zero stage-major act column so 16B loads read clean zeros.
        for (int col = tid; col < ncols; col += block_size) {
            const int blk   = col >> 5;
            char *    st    = act + (int64_t) (blk / Q8MF_KS_L) * Q8MF_A1_L;
            const int b_idx = blk & (Q8MF_KS_L - 1);
            st[b_idx * 512 + ((lane32 >> 3) * 16 + c) * 8 + (lane32 & 7)] = 0;
            if (lane32 == 0) {
                ((float *) (st + Q8MF_KS_L * 512))[b_idx * 16 + c] = 0.0f;
            }
        }
    }
}

void ggml_cuda_op_ak_tf3_norm_q8mf_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm,
                                         ggml_tensor * mul, char * act,
                                         float * z0, int64_t z0_s1, int z0_N,
                                         float * z1, int64_t z1_s1, int z1_N) {
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const bool  has_add = add != nullptr;
    const int   ncols   = (int) mul->ne[0];
    const int   nrows   = (int) ggml_nrows(mul);
    const float * a_d   = (const float *) (has_add ? add->src[0]->data : rms_norm->src[0]->data);
    const float * b_d   = has_add ? (const float *) add->src[1]->data : nullptr;
    float *     sum_d   = has_add ? (float *) add->data : nullptr;
    float *     dst_d   = (float *) mul->data;
    const float * w_d   = (const float *) w->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ncols >= 1024 && ncols % 256 == 0 && nrows >= 1 && nrows <= 16);

    const int n_blocks = (nrows + 3) & ~3; // q8pc/q8mf6 only load columns < GGML_PAD(M, 4)
    static std::atomic<uint64_t> n_calls{0};
    if (n_calls.fetch_add(1) == 0) {
        fprintf(stderr, "ggml_cuda_op_ak_tf3_norm_q8mf_fused: C25-TAILFUSE3 fused norm+q8mf ran (call 1, has_add=%d, ncols=%d, nrows=%d, grid=%d, zeroed=%d)\n",
                (int) has_add, ncols, nrows, n_blocks, (z0 != nullptr) + (z1 != nullptr));
        GGML_LOG_INFO("%s: C25-TAILFUSE3 fused norm+q8mf ran (call 1, has_add=%d, ncols=%d, nrows=%d, grid=%d, zeroed=%d)\n",
                      __func__, (int) has_add, ncols, nrows, n_blocks, (z0 != nullptr) + (z1 != nullptr));
    }

    if (has_add) {
        ak_norm_mul_q8mf_f32<true><<<n_blocks, 1024, 32 * sizeof(float), stream>>>(
            a_d, b_d, sum_d, dst_d, w_d, ncols, nrows, eps, act, z0, z0_s1, z0_N, z1, z1_s1, z1_N);
    } else {
        ak_norm_mul_q8mf_f32<false><<<n_blocks, 1024, 32 * sizeof(float), stream>>>(
            a_d, nullptr, nullptr, dst_d, w_d, ncols, nrows, eps, act, z0, z0_s1, z0_N, z1, z1_s1, z1_N);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

// ---------------------------------------------------------------------------------------------------------------------
// AK-RF-27B-TAIL-FUSE-2 G5 (GGML_CUDA_AK_TF2_G5=1, default off): qwen35 build_norm_gated = MUL(MUL(RMS_NORM(x), w), SILU(z))
// in one launch. Unfused it is rms_norm_f32<bs, true> (n = scale * x * w) then unary_gated_op_kernel<op_silu>
// (out = silu(z) * n): two launches per GDN layer. Same block size (256 below 1024 columns, else 1024; 1536 refused),
// same column loop, reduction and expression order, so the output is bit-identical. The two inner nodes are elided.
// G7 (GGML_CUDA_AK_TF2_G7=1, default off; HIP-GATED-RMSNORM-SIGMOID-VIEW-1): the same chain with SIGMOID(z) instead of
// SILU(z) (qwen4exp build_norm_gated). ACT selects the gate; G7 also takes z with any row strides (the merged-qkvz z view).

#define AK_TF2_ACT_SILU    0
#define AK_TF2_ACT_SIGMOID 1

template <int block_size, int ACT>
static __global__ void ak_tf2_g5_kernel(const float * __restrict__ x, const int64_t stride_row, const int64_t stride_channel,
                                        const int64_t stride_sample, const float * __restrict__ w,
                                        const float * __restrict__ z, const int64_t z_s1, const int64_t z_s2,
                                        const int64_t z_s3, float * __restrict__ dst, const int ncols, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;
    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    const int64_t r = ((int64_t) sample * nchannels + channel) * nrows + row;
    x   += sample * stride_sample + channel * stride_channel + row * stride_row;
    z   += sample * z_s3 + channel * z_s2 + row * z_s1;   // == r * z_s1 when z's rows are uniformly strided (G5)
    dst += r * ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        const float n  = scale * x[col] * w[col];
        const float zc = z[col];
        if constexpr (ACT == AK_TF2_ACT_SIGMOID) {
            dst[col] = (1.0f / (1.0f + expf(-zc))) * n;   // = op_sigmoid(z) * n (unary.cu op_sigmoid, verbatim)
        } else {
            dst[col] = (zc / (1.0f + expf(-zc))) * n;     // = op_silu(z) * n (ggml_cuda_op_silu_single)
        }
    }
}

// norm = RMS_NORM(x), nw = MUL(norm, w) (either order), sl = SILU(z), out = MUL(nw, sl) (either order). x F32 with
// contiguous rows (ne[0] stride 1); w one contiguous F32 row of ncols; z F32 of out's shape with contiguous rows and a
// uniform row stride (rows flat over dims 1..3, as unary_gated indexes it); out contiguous. Uses checked by the caller.
bool ggml_cuda_ak_tf2_g5_supported(const ggml_tensor * norm, const ggml_tensor * nw, const ggml_tensor * sl,
                                   const ggml_tensor * out) {
    if (norm->op != GGML_OP_RMS_NORM || nw->op != GGML_OP_MUL || sl->op != GGML_OP_UNARY || out->op != GGML_OP_MUL) {
        return false;
    }
    // G5 = SILU gate (GGML_CUDA_AK_TF2_G5), G7 = SIGMOID gate (GGML_CUDA_AK_TF2_G7): each knob judged on its own
    const enum ggml_unary_op uop = ggml_get_unary_op(sl);
    const bool is_sigmoid = uop == GGML_UNARY_OP_SIGMOID;
    if (!(uop == GGML_UNARY_OP_SILU && ggml_cuda_ak_tf2_enabled(5)) && !(is_sigmoid && ggml_cuda_ak_tf2_enabled(7))) {
        return false;
    }
    const ggml_tensor * w = nw->src[0] == norm ? nw->src[1] : (nw->src[1] == norm ? nw->src[0] : nullptr);
    if (w == nullptr || w == norm) {
        return false;
    }
    if (!((out->src[0] == nw && out->src[1] == sl) || (out->src[0] == sl && out->src[1] == nw))) {
        return false;
    }
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * z = sl->src[0];
    for (const ggml_tensor * t : { x, w, z, norm, nw, sl, out }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const int64_t ncols = x->ne[0];
    if (!ggml_are_same_shape(x, out) || !ggml_are_same_shape(nw, out) || !ggml_are_same_shape(z, out) ||
        !ggml_is_contiguous(out) || !ggml_is_contiguous(w) || w->ne[0] != ncols || ggml_nrows(w) != 1 ||
        ncols == 1536 || ncols > INT32_MAX || x->nb[0] != sizeof(float) || z->nb[0] != sizeof(float) ||
        z->nb[1] % sizeof(float) != 0 || z->nb[2] % sizeof(float) != 0 || z->nb[3] % sizeof(float) != 0 ||
        (!is_sigmoid && (z->nb[2] != z->nb[1] * z->ne[1] || z->nb[3] != z->nb[2] * z->ne[2])) ||
        x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0 || x->nb[3] % sizeof(float) != 0 ||
        x->ne[1] > INT32_MAX || x->ne[2] > 65535 || x->ne[3] > 65535) {
        return false;
    }
    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    if (!(eps >= 0.0f)) {
        return false;
    }
    // aliasing: ggml-alloc runs RMS_NORM / MUL / UNARY in place, so in the served graph out routinely reuses x's (or
    // z's) buffer. That is safe element-for-element (same range, x / z contiguous with out's shape): each thread reads
    // x[col] and z[col] before it writes dst[col], and the reduction pass only reads. Partial overlap, or any overlap
    // with w, is refused. (Before this rule G5 never fired in llama-server: the smoke's G5 witness stayed absent.)
    // G7's z may be a gapped strided view: it is never contiguous, so any overlap of it with out is refused below.
    const int64_t olo = (int64_t) out->data, ohi = olo + (int64_t) ggml_nbytes(out);
    for (const ggml_tensor * t : { x, w, z }) {
        const int64_t lo = (int64_t) t->data, hi = lo + (int64_t) ggml_nbytes(t);
        if (ohi <= lo || hi <= olo) {
            continue;
        }
        if (t == w || lo != olo || hi != ohi || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_ak_tf2_g5(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * nw,
                         const ggml_tensor * sl, ggml_tensor * out) {
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = nw->src[0] == norm ? nw->src[1] : nw->src[0];
    const ggml_tensor * z = sl->src[0];
    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    const int     ncols = (int) x->ne[0];
    const int64_t sr = x->nb[1] / sizeof(float), sc = x->nb[2] / sizeof(float), ss = x->nb[3] / sizeof(float);
    const int64_t z1 = z->nb[1] / sizeof(float), z2 = z->nb[2] / sizeof(float), z3 = z->nb[3] / sizeof(float);
    const dim3    blocks((unsigned) x->ne[1], (unsigned) x->ne[2], (unsigned) x->ne[3]);
    const bool    sig = ggml_get_unary_op(sl) == GGML_UNARY_OP_SIGMOID;
    if (sig) {
        ggml_cuda_ak_tf2_note(7, "gated rms_norm+mul+sigmoid*mul");
    } else {
        ggml_cuda_ak_tf2_note(5, "gated rms_norm+mul+silu*mul");
    }
    cudaStream_t  stream = ctx.stream();
    const float * xd = (const float *) x->data;
    const float * wd = (const float *) w->data;
    const float * zd = (const float *) z->data;
    float *       od = (float *) out->data;
    // same block size rule as the unfused rms_norm_f32 (256 below 1024 columns, else 1024)
    if (ncols < 1024) {
        if (sig) {
            ak_tf2_g5_kernel<256, AK_TF2_ACT_SIGMOID><<<blocks, 256, 32 * sizeof(float), stream>>>(xd, sr, sc, ss, wd, zd,
                z1, z2, z3, od, ncols, eps);
        } else {
            ak_tf2_g5_kernel<256, AK_TF2_ACT_SILU><<<blocks, 256, 32 * sizeof(float), stream>>>(xd, sr, sc, ss, wd, zd,
                z1, z2, z3, od, ncols, eps);
        }
    } else {
        if (sig) {
            ak_tf2_g5_kernel<1024, AK_TF2_ACT_SIGMOID><<<blocks, 1024, 32 * sizeof(float), stream>>>(xd, sr, sc, ss, wd, zd,
                z1, z2, z3, od, ncols, eps);
        } else {
            ak_tf2_g5_kernel<1024, AK_TF2_ACT_SILU><<<blocks, 1024, 32 * sizeof(float), stream>>>(xd, sr, sc, ss, wd, zd,
                z1, z2, z3, od, ncols, eps);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
