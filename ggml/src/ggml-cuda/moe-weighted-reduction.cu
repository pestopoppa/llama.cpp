#include "moe-weighted-reduction.cuh"

#include <atomic>
#include <cstdio>
#include <cstring>

#ifndef GGML_HIP_MOERED_W32Z
#define GGML_HIP_MOERED_W32Z 1
#endif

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

#if defined(GGML_USE_HIP) && GGML_HIP_MOERED_W32Z
template <int n_experts>
static __global__ void moe_weighted_reduction_f32_w32z(const float4 * __restrict__ experts,
                                                       const float * __restrict__ expert_scale,
                                                       const float * __restrict__ weights,
                                                       float4 * __restrict__ dst,
                                                       const int64_t n_embd4) {
    const int64_t token = blockIdx.y;
    const int64_t col4  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_experts;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    const float    first_w     = weights[first_row];
    const float4   e0          = experts[first_row * n_embd4 + col4];
    // Round expert 0 before contracting subsequent multiply-adds.
    float4 sum;
    {
        #pragma clang fp contract(off)
        sum.x = (e0.x * first_scale) * first_w;
        sum.y = (e0.y * first_scale) * first_w;
        sum.z = (e0.z * first_scale) * first_w;
        sum.w = (e0.w * first_scale) * first_w;
    }

    #pragma unroll
    for (int expert = 1; expert < n_experts; ++expert) {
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

#endif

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
#if defined(GGML_USE_HIP) && GGML_HIP_MOERED_W32Z
        static const bool enabled = [] {
            const char * value = std::getenv("GGML_HIP_MOERED_W32Z");
            return value == nullptr || std::strcmp(value, "0") != 0;
        }();
        if (enabled && n_tokens > 0 && n_tokens <= 65535 && (n_embd == 2048 || n_embd == 4096)) {
            constexpr int threads = 128;
            const dim3 blocks((n_embd4 + threads - 1) / threads, n_tokens, 1);
#define LAUNCH_MOERED_W32Z(K) \
    moe_weighted_reduction_f32_w32z<K><<<blocks, threads, 0, stream>>>( \
        (const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4)
            switch (n_expert_used) {
                case 4: LAUNCH_MOERED_W32Z(4); return;
                case 6: LAUNCH_MOERED_W32Z(6); return;
                case 8: LAUNCH_MOERED_W32Z(8); return;
            }
#undef LAUNCH_MOERED_W32Z
        }
#endif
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
