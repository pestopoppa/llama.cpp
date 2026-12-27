// FlashHead two-stage lm_head gather, clean-room wave64 gfx90a kernels (V141-FLASHHEAD-QWEN4-GATHER).
// Compile-only pre-stage: not wired into any dispatch. Bodies exist only in the gfx90a device pass.
// One wave64 per work item; lanes stride the hidden dim; reduction via __shfl_down (no ballots, no 32-lane masks).
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#define FH_WAVE 64
#define FH_BLOCK 256 // 4 waves

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__)
#define FH_BODY 1
#else
#define FH_BODY 0
#endif

static __device__ __forceinline__ float fh_wave_sum(float v) {
#if FH_BODY
#pragma unroll
    for (int o = FH_WAVE / 2; o > 0; o >>= 1) v += __shfl_down(v, o, FH_WAVE);
#endif
    return v;
}

// Stage 1: scores[c] = scale[c] * dot(int8 centroid[c], hidden). One wave per cluster; grid = ceil(n_clusters/4).
__global__ void __launch_bounds__(FH_BLOCK)
flashhead_stage1_i8_kernel(const int8_t * __restrict__ centroids, const float * __restrict__ scales,
                           const float * __restrict__ hidden, float * __restrict__ scores,
                           int n_clusters, int dim) {
#if FH_BODY
    const int lane = threadIdx.x & (FH_WAVE - 1);
    const int c = blockIdx.x * (FH_BLOCK / FH_WAVE) + (threadIdx.x / FH_WAVE);
    if (c >= n_clusters) return; // whole-wave uniform
    const int8_t * row = centroids + (size_t) c * dim;
    float acc = 0.f;
    for (int i = lane; i < dim; i += FH_WAVE) acc += (float) row[i] * hidden[i];
    acc = fh_wave_sum(acc);
    if (lane == 0) scores[c] = scales[c] * acc;
#endif
}

// Stage 2: for gathered slot k = i*cluster_size + j, token = cluster_index[top_ids[i]*cluster_size + j];
// out_logits[k] = dot(lm_head[token], hidden) (exact f32). One wave per slot; grid = ceil(top_p*cs/4).
__global__ void __launch_bounds__(FH_BLOCK)
flashhead_stage2_gather_kernel(const float * __restrict__ lm_head, const float * __restrict__ hidden,
                               const int32_t * __restrict__ cluster_index, const int32_t * __restrict__ top_ids,
                               int32_t * __restrict__ out_tokens, float * __restrict__ out_logits,
                               int top_p, int cluster_size, int dim) {
#if FH_BODY
    const int lane = threadIdx.x & (FH_WAVE - 1);
    const int k = blockIdx.x * (FH_BLOCK / FH_WAVE) + (threadIdx.x / FH_WAVE);
    if (k >= top_p * cluster_size) return; // whole-wave uniform
    const int i = k / cluster_size;
    const int j = k - i * cluster_size;
    const int32_t t = cluster_index[(size_t) top_ids[i] * cluster_size + j];
    const float * row = lm_head + (size_t) t * dim;
    float acc = 0.f;
    for (int d = lane; d < dim; d += FH_WAVE) acc += row[d] * hidden[d];
    acc = fh_wave_sum(acc);
    if (lane == 0) { out_tokens[k] = t; out_logits[k] = acc; }
#endif
}
