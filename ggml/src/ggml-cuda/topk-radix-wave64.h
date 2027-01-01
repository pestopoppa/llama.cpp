#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

inline bool ggml_hip_topk_radix_fused_enabled() {
    const char * value = std::getenv("GGML_HIP_TOPK_RADIX_FUSED");
    return value != nullptr && std::atoi(value) != 0;
}

// Match top_k_radix_key, including signed zeros and NaN payloads.
inline uint32_t topk_float_to_ordered_u32(float x) {
    uint32_t u;
    static_assert(sizeof(u) == sizeof(x), "expected binary32");
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TOPK_RADIX_HD __host__ __device__
#else
#define TOPK_RADIX_HD
#endif

TOPK_RADIX_HD inline constexpr int topk_radix_shift(int pass) {
    return pass == 0 ? 21 : pass == 1 ? 10 : 0;
}

TOPK_RADIX_HD inline constexpr uint32_t topk_radix_mask(int pass) {
    return pass == 2 ? 0x3ffu : 0x7ffu;
}

TOPK_RADIX_HD inline constexpr uint32_t topk_radix_bin(uint32_t key, int pass) {
    return (key >> topk_radix_shift(pass)) & topk_radix_mask(pass);
}

#undef TOPK_RADIX_HD

// Return the number of histogram passes so tests can check exact-bin exits.
inline int topk_radix_3pass_reference(const float * row, int ncols, int k, std::vector<int32_t> & out_idx) {
    out_idx.clear();
    if (k <= 0 || k > ncols) {
        return 0;
    }
    uint32_t prefix = 0;
    uint32_t mask = 0;
    int rank = k;
    for (int pass = 0; pass < 3; ++pass) {
        int hist[2048] = {};
        for (int i = 0; i < ncols; ++i) {
            const uint32_t key = topk_float_to_ordered_u32(row[i]);
            if ((key & mask) == prefix) {
                ++hist[topk_radix_bin(key, pass)];
            }
        }
        int bin = (int) topk_radix_mask(pass);
        while (rank > hist[bin]) {
            rank -= hist[bin--];
        }
        prefix |= (uint32_t) bin << topk_radix_shift(pass);
        mask |= topk_radix_mask(pass) << topk_radix_shift(pass);
        const bool whole = rank == hist[bin];
        if (!whole && pass < 2) {
            continue;
        }
        for (int i = 0; i < ncols; ++i) {
            const uint32_t key = topk_float_to_ordered_u32(row[i]);
            if (key > prefix || (whole && key == prefix)) {
                out_idx.push_back(i);
            }
        }
        for (int i = 0; !whole && i < ncols && (int) out_idx.size() < k; ++i) {
            if (topk_float_to_ordered_u32(row[i]) == prefix) {
                out_idx.push_back(i);
            }
        }
        return pass + 1;
    }
    return 0;
}
