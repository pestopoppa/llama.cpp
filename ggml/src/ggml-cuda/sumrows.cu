#include "reduce_rows.cuh"
#include "shortrow-plan.h"
#include "sumrows.cuh"

#include <atomic>
#include <cstdint>

static const char ggml_hip_shortrow_sumrows_marker[] __attribute__((used)) =
    "GGML_HIP_SHORTROW_OPT_SUMROWS_WAVE64_V1";

static bool ggml_hip_shortrow_sum_enabled() {
    static const bool enabled = ggml_hip_shortrow_env_enabled();
    return enabled;
}

static int ggml_hip_shortrow_sum_max_cols() {
    static const int max_cols = ggml_hip_shortrow_env_max_cols();
    return max_cols;
}

// One-thread-per-row short-row sum_rows kernels (PR #33187 / SHORTROW-HIP-WAVE64-1).
// 64-bit row*ncols indexing supports >2^31-element tensors cleanly with zero LDS and zero spills.
template <int ncols_template>
__launch_bounds__(256, 4)
static __global__ void sum_rows_f32_short(
        const float * __restrict__ x,
        float       * __restrict__ dst,
        const int                  ncols_rt,
        const int64_t              nrows) {
    const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }

    ggml_cuda_pdl_sync();

    if constexpr (ncols_template == 4) {
        const float * __restrict__ xr = x + row * int64_t(4);
        dst[row] = (xr[0] + xr[1]) + (xr[2] + xr[3]);
    } else if constexpr (ncols_template == 8) {
        const float * __restrict__ xr = x + row * int64_t(8);
        const float s0 = (xr[0] + xr[1]) + (xr[2] + xr[3]);
        const float s1 = (xr[4] + xr[5]) + (xr[6] + xr[7]);
        dst[row] = s0 + s1;
    } else {
        const int ncols = ncols_template > 0 ? ncols_template : ncols_rt;
        const float * __restrict__ xr = x + row * int64_t(ncols);
        float sum = 0.0f;
        for (int c = 0; c < ncols; ++c) {
            sum += xr[c];
        }
        dst[row] = sum;
    }
}

__launch_bounds__(256, 4)
static __global__ void sum_rows_f32_short_vec4(
        const float4 * __restrict__ x4,
        float        * __restrict__ dst,
        const int64_t               nrows) {
    const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    ggml_cuda_pdl_sync();
    const float4 v = x4[row];
    dst[row] = (v.x + v.y) + (v.z + v.w);
}

__launch_bounds__(256, 4)
static __global__ void sum_rows_f32_short_vec8(
        const float4 * __restrict__ x4,
        float        * __restrict__ dst,
        const int64_t               nrows) {
    const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    ggml_cuda_pdl_sync();
    const float4 v0 = x4[row * 2 + 0];
    const float4 v1 = x4[row * 2 + 1];
    dst[row] = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
}

__launch_bounds__(256, 4)
static __global__ void sum_rows_f32_short_vec16(
        const float4 * __restrict__ x4,
        float        * __restrict__ dst,
        const int64_t               nrows) {
    const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    ggml_cuda_pdl_sync();
    const float4 v0 = x4[row * 4 + 0];
    const float4 v1 = x4[row * 4 + 1];
    const float4 v2 = x4[row * 4 + 2];
    const float4 v3 = x4[row * 4 + 3];
    const float s01 = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
    const float s23 = ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
    dst[row] = s01 + s23;
}

static void sum_rows_f32_cuda_i64(
        const float * x, float * dst, const int64_t ncols, const int64_t nrows, cudaStream_t stream) {
    ggml_hip_shortrow_sum_plan_input plan_in;
    plan_in.enabled       = ggml_hip_shortrow_sum_enabled();
    plan_in.max_cols      = ggml_hip_shortrow_sum_max_cols();
    plan_in.type          = GGML_TYPE_F32;
    plan_in.is_contiguous = true;
    plan_in.ncols         = ncols;
    plan_in.nrows         = nrows;

    const ggml_hip_shortrow_sum_plan_result plan = ggml_hip_shortrow_sum_rows_plan(plan_in);
    if (plan.route == GGML_HIP_SHORTROW_SUM_ONE_THREAD_PER_ROW) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            GGML_LOG_DEBUG("sum_rows_f32_cuda: %s engaged (ncols=%lld nrows=%lld max_cols=%d)\n",
                ggml_hip_shortrow_sumrows_marker, (long long) ncols, (long long) nrows, plan_in.max_cols);
        }
        const dim3 block_nums((unsigned int) plan.nblocks, 1, 1);
        const dim3 block_dims((unsigned int) plan.block_dim, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params =
            ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        const bool aligned16 = ((uintptr_t) x % 16 == 0);
        if (ncols == 4 && aligned16) {
            ggml_cuda_kernel_launch(sum_rows_f32_short_vec4, launch_params, (const float4 *) x, dst, nrows);
        } else if (ncols == 8 && aligned16) {
            ggml_cuda_kernel_launch(sum_rows_f32_short_vec8, launch_params, (const float4 *) x, dst, nrows);
        } else if (ncols == 16 && aligned16) {
            ggml_cuda_kernel_launch(sum_rows_f32_short_vec16, launch_params, (const float4 *) x, dst, nrows);
        } else if (ncols == 4) {
            ggml_cuda_kernel_launch(sum_rows_f32_short<4>, launch_params, x, dst, 4, nrows);
        } else if (ncols == 8) {
            ggml_cuda_kernel_launch(sum_rows_f32_short<8>, launch_params, x, dst, 8, nrows);
        } else {
            ggml_cuda_kernel_launch(sum_rows_f32_short<0>, launch_params, x, dst, (int) ncols, nrows);
        }
        return;
    }

    const int  id  = ggml_cuda_get_device();
    const int  nsm = ggml_cuda_info().devices[id].nsm;
    const dim3 block_nums((unsigned int) nrows, 1, 1);
    if ((nrows / nsm) < 2) {
        // Increase num threads to 512 for small nrows to better hide the latency
        const dim3 block_dims(512, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(reduce_rows_f32</*norm=*/false>, launch_params, x, dst, (int) ncols);
    } else {
        // Enough active SMs to hide latency, use smaller blocks to allow better scheduling
        const dim3 block_dims(ncols < 1024 ? 32 : 128, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(reduce_rows_f32</*norm=*/false>, launch_params, x, dst, (int) ncols);
    }
}

void sum_rows_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, cudaStream_t stream) {
    sum_rows_f32_cuda_i64(x, dst, (int64_t) ncols, (int64_t) nrows, stream);
}

void ggml_cuda_op_sum_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    sum_rows_f32_cuda_i64(src0_d, dst_d, ncols, nrows, stream);
}
