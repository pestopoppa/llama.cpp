#include "moe-weighted-reduction.cuh"

#include <atomic>
#include <cstdio>

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

static __global__ void moe_weighted_reduction_f32_vec4(const float4 * __restrict__ experts,
                                                       const float * __restrict__ expert_scale,
                                                       const float * __restrict__ weights,
                                                       float4 * __restrict__ dst,
                                                       const int64_t n_embd4,
                                                       const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col4  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    const float    first_w     = weights[first_row];
    const float4   e0          = experts[first_row * n_embd4 + col4];
    float4 sum;
    sum.x = (e0.x * first_scale) * first_w;
    sum.y = (e0.y * first_scale) * first_w;
    sum.z = (e0.z * first_scale) * first_w;
    sum.w = (e0.w * first_scale) * first_w;

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float    w     = weights[row];
        const float4   e     = experts[row * n_embd4 + col4];
        sum.x += (e.x * scale) * w;
        sum.y += (e.y * scale) * w;
        sum.z += (e.z * scale) * w;
        sum.w += (e.w * scale) * w;
    }
    dst[token * n_embd4 + col4] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    if ((n_embd & 3) == 0 && (((uintptr_t) experts) & 15) == 0 && (((uintptr_t) dst) & 15) == 0) {
        const int64_t n_embd4 = n_embd >> 2;
        constexpr int threads = 64;
        const dim3 blocks(n_tokens, (n_embd4 + threads - 1) / threads, 1);
        moe_weighted_reduction_f32_vec4<<<blocks, threads, 0, stream>>>(
            (const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4, n_expert_used);
        return;
    }
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    static std::atomic<uint64_t> n_calls{0};
    if (n_calls.fetch_add(1) == 0) {
        GGML_LOG_INFO("moe_weighted_reduction: #25952 fused MoE weighted expert reduction ran (n_embd=%lld, k=%lld, n_tokens=%lld, scaled=%d)\n",
            (long long) n_embd, (long long) n_expert_used, (long long) n_tokens, expert_scale != nullptr ? 1 : 0);
    }

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}
