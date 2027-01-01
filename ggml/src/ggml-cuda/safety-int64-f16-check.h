#pragma once

#include <cstddef>
#include <cstdint>

namespace ggml_cuda_safety {

constexpr int64_t expert_block_offset(int expert, int stride) {
    return int64_t(expert)*stride;
}

constexpr size_t mmq_tail_bytes(size_t j, size_t block_bytes, size_t load_bytes) {
    return (j*block_bytes + load_bytes - 1)/load_bytes*load_bytes;
}

constexpr int64_t mmq_ids_count(int64_t rows, int64_t tokens, int64_t j) {
    // Include empty Stream-K tiles and the final partial expert tile.
    return rows + (tokens + j - 1)/j*j + j - 1;
}

constexpr float fattn_limit_KQ_sum(float maximum, float sum) {
    return sum > 2.0f ? maximum + 0.69314718f : maximum;
}

} // namespace ggml_cuda_safety
