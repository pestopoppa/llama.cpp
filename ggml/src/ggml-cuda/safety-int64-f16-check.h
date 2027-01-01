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

// DTREE-0-Q8MF-PACKED-CONSUMERS (stride_row_x = -nblk < 0): mirrors mul_mat_q_process_tile's
// tile base-pointer advance for packed Q8_0 weights [row_tile_64][k_stage_8][64 rows][8 blocks].
struct mmq_q8_tile_adv {
    int64_t adv_blocks;
    int     kb0_off;
};

constexpr mmq_q8_tile_adv mmq_q8_0_tile_advance(int64_t offset_x, int stride_row_x, int tile_I) {
    if (stride_row_x < 0) {
        if (tile_I % 64 == 0) {
            return { -offset_x, 0 };
        }
        const int64_t nblk     = -int64_t(stride_row_x);
        const int64_t base_row = (-offset_x) / nblk;
        return { (base_row & ~int64_t(63)) * nblk, -int(base_row & 63) * int(nblk) };
    }
    return { offset_x, 0 };
}

constexpr int64_t mmq_q8_0_blk_offset(int64_t v, int stride) {
    if (stride >= 0) {
        return v;
    }
    const int64_t nblk = -int64_t(stride);
    const int64_t row  = (nblk - 1 - v) / nblk;
    const int64_t b    = v + row*nblk;
    return (row & ~int64_t(63))*nblk + (b >> 3)*512 + (row & 63)*8 + (b & 7);
}

} // namespace ggml_cuda_safety
