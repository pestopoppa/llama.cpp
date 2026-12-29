#include "blood-shared-kv-wave64.cuh"

#if defined(GGML_USE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int wave_width = 64;
constexpr int lanes_per_query = 8;
constexpr uint32_t tile_rows = 2;

template <int columns_per_lane, typename KV>
__device__ __forceinline__ void accumulate(
        const KV * keys, const KV * values, const float (&query)[columns_per_lane],
        int lane, float scale, float & maximum, float & sum, float (&output)[columns_per_lane]) {
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < columns_per_lane; ++i) {
        dot = fmaf(query[i], float(keys[lane + i * lanes_per_query]), dot);
    }
    for (int offset = lanes_per_query / 2; offset > 0; offset /= 2) {
        dot += __shfl_down(dot, offset, lanes_per_query);
    }

    const float score = __shfl(dot, 0, lanes_per_query) * scale;
    const float next_max = fmaxf(maximum, score);
    const float retain = expf(maximum - next_max);
    const float weight = expf(score - next_max);
    maximum = next_max;
    sum = fmaf(retain, sum, weight);
#pragma unroll
    for (int i = 0; i < columns_per_lane; ++i) {
        output[i] = fmaf(weight, float(values[lane + i * lanes_per_query]), retain * output[i]);
    }
}

template <int head_dim, typename KV>
__global__ __launch_bounds__(wave_width, 4) void blood_shared_kv_wave64(const ggml_hip_blood_kv_group * groups) {
    constexpr int columns_per_lane = head_dim / lanes_per_query;
    __shared__ KV tile_keys[tile_rows * head_dim];
    __shared__ KV tile_values[tile_rows * head_dim];

    const auto & group = groups[blockIdx.x];
    const int lane = threadIdx.x % lanes_per_query;
    const unsigned agent = threadIdx.x / lanes_per_query;
    const bool active = agent < group.count;
    const auto & row = group.agents[agent];
    const float scale = 1.0f / sqrtf(float(head_dim));
    float query[columns_per_lane];
    float output[columns_per_lane] = {};
    float maximum = -INFINITY;
    float sum = 0.0f;

    if (active) {
#pragma unroll
        for (int i = 0; i < columns_per_lane; ++i) {
            query[i] = row.query[lane + i * lanes_per_query];
        }
    }

    for (uint32_t base = 0; base < group.prefix.rows;) {
        const uint32_t rows = min(tile_rows, group.prefix.rows - base);
        const size_t start = size_t(base) * head_dim;
        const auto * keys = static_cast<const KV *>(group.prefix.keys) + start;
        const auto * values = static_cast<const KV *>(group.prefix.values) + start;
        for (unsigned i = threadIdx.x; i < rows * head_dim; i += wave_width) {
            tile_keys[i] = keys[i];
            tile_values[i] = values[i];
        }
        __syncthreads();

        if (active) {
            for (unsigned i = 0; i < rows; ++i) {
                accumulate(tile_keys + i * head_dim, tile_values + i * head_dim,
                           query, lane, scale, maximum, sum, output);
            }
        }
        __syncthreads();
        base += rows;
    }

    if (active) {
        const auto * keys = static_cast<const KV *>(row.suffix.keys);
        const auto * values = static_cast<const KV *>(row.suffix.values);
        for (uint32_t i = 0; i < row.suffix.rows; ++i) {
            const size_t start = size_t(i) * head_dim;
            accumulate(keys + start, values + start, query, lane, scale, maximum, sum, output);
        }

        const float normalize = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
        for (int i = 0; i < columns_per_lane; ++i) {
            row.output[lane + i * lanes_per_query] = output[i] * normalize;
        }
    }
}

} // namespace

hipError_t ggml_hip_blood_shared_kv(
        const ggml_hip_blood_kv_group * groups, uint32_t group_count, ggml_type kv_type,
        int head_dim, const char * gcn_arch, hipStream_t stream) {
    const char * enabled = std::getenv("GGML_HIP_BLOOD_SHARED_KV");
    if (!enabled || std::strcmp(enabled, "1") != 0 ||
            !gcn_arch || std::strncmp(gcn_arch, "gfx90a", 6) != 0 ||
            (gcn_arch[6] != '\0' && gcn_arch[6] != ':')) {
        return hipErrorNotSupported;
    }
    if (!groups || group_count == 0 || group_count > UINT32_MAX / wave_width) {
        return hipErrorInvalidValue;
    }

    if (kv_type == GGML_TYPE_F16 && head_dim == 128) {
        blood_shared_kv_wave64<128, __half><<<group_count, wave_width, 0, stream>>>(groups);
    } else if (kv_type == GGML_TYPE_F16 && head_dim == 256) {
        blood_shared_kv_wave64<256, __half><<<group_count, wave_width, 0, stream>>>(groups);
    } else if (kv_type == GGML_TYPE_F32 && head_dim == 128) {
        blood_shared_kv_wave64<128, float><<<group_count, wave_width, 0, stream>>>(groups);
    } else if (kv_type == GGML_TYPE_F32 && head_dim == 256) {
        blood_shared_kv_wave64<256, float><<<group_count, wave_width, 0, stream>>>(groups);
    } else {
        return hipErrorNotSupported;
    }
    return hipGetLastError();
}
#endif
