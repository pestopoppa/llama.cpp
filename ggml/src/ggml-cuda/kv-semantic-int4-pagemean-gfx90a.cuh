#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__)

#include <hip/hip_runtime.h>

#include <cstdint>

namespace ggml_semantic_int4 {

__device__ __forceinline__ float wave_sum(float value) {
    for (int offset = 32; offset > 0; offset /= 2) {
        value += __shfl_down(value, offset, 64);
    }
    return value;
}

// Launch with 256 threads per block. Output is page-major, 16 logits per page.
// Pass payloads from the query's causal prefix, with queries in the payload basis.
// Only the first sizes[p] entries of each output page are valid.
template<bool Q4_0, class Page>
__global__ __launch_bounds__(256) void pagemean_logits(const float * query, const Page * pages,
                                                      const int * sizes, int count, float * logits) {
    const int lane = threadIdx.x % 64;
    const int p = blockIdx.x * 4 + threadIdx.x / 64;
    if (p >= count) {
        return;
    }

    const Page & page = pages[p];
    float q[4];
    float mean_dot = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = lane + 64 * j;
        q[j] = query[i];
        const float mean = __builtin_bit_cast(float, uint32_t(page.mean[i].bits) << 16);
        mean_dot += q[j] * mean;
    }
    mean_dot = wave_sum(mean_dot);

    for (int slot = 0; slot < sizes[p]; ++slot) {
        const auto & row = page.rows[slot];
        float residual_dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int code;
            uint16_t scale;
            if constexpr (Q4_0) {
                const auto & block = row.blocks[2 * j + lane / 32];
                code = (block.qs[lane % 16] >> (4 * ((lane / 16) % 2))) & 15;
                scale = block.d;
            } else {
                code = (row.qs[32 * j + lane / 2] >> (4 * (lane % 2))) & 15;
                scale = row.scales[j];
            }
            const float delta = (code - 8) * static_cast<float>(__builtin_bit_cast(_Float16, scale));
            residual_dot += q[j] * delta;
        }
        residual_dot = wave_sum(residual_dot);
        if (lane == 0) {
            logits[16 * static_cast<size_t>(p) + slot] = mean_dot + residual_dot;
        }
    }
}

} // namespace ggml_semantic_int4

#endif
