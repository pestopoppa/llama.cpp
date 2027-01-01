#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstring>
#include <vector>

// Both paths expect zeroed expert counts and write only the valid prefix of ids_to_sorted.
static inline int64_t ggml_cuda_moe_counting_sort_ids(
        const char * ids_host, int64_t ne02, int64_t ne11, int64_t ne12,
        int64_t n_expert_used, size_t nb0, size_t nb1,
        int32_t * ids_to_sorted, int32_t * ids_from_sorted, int32_t * tokens_per_expert) {
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            int32_t expert_to_use;
            std::memcpy(&expert_to_use, ids_host + i12*nb1 + iex*nb0, sizeof(expert_to_use));
            GGML_ASSERT(expert_to_use >= -1 && expert_to_use < ne02);
            if (expert_to_use >= 0) {
                ++tokens_per_expert[expert_to_use];
            }
        }
    }

    std::vector<int32_t> expert_offsets(ne02);
    int64_t ne_sorted = 0;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        expert_offsets[i02] = ne_sorted;
        ne_sorted += tokens_per_expert[i02];
    }
    GGML_ASSERT(ne_sorted <= ne12 * n_expert_used);

    // Skipped slots gather from the zero row after the valid rows.
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            int32_t expert_to_use;
            std::memcpy(&expert_to_use, ids_host + i12*nb1 + iex*nb0, sizeof(expert_to_use));
            const int64_t slot = i12*n_expert_used + iex;
            if (expert_to_use >= 0) {
                const int32_t pos = expert_offsets[expert_to_use]++;
                ids_from_sorted[slot] = pos;
                ids_to_sorted[pos] = i12*ne11 + iex % ne11;
            } else {
                ids_from_sorted[slot] = ne_sorted;
            }
        }
    }
    return ne_sorted;
}

static inline int64_t ggml_cuda_moe_legacy_scan_ids(
        const char * ids_host, int64_t ne02, int64_t ne11, int64_t ne12,
        int64_t n_expert_used, size_t nb0, size_t nb1,
        int32_t * ids_to_sorted, int32_t * ids_from_sorted, int32_t * tokens_per_expert) {
    const int64_t ne_get_rows = ne12 * n_expert_used;
    std::fill_n(ids_from_sorted, ne_get_rows, -1);

    int64_t ne_sorted = 0;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                int32_t expert_to_use;
                std::memcpy(&expert_to_use, ids_host + i12*nb1 + iex*nb0, sizeof(expert_to_use));
                GGML_ASSERT(expert_to_use >= -1 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted[i12*n_expert_used + iex] = ne_sorted;
                    ids_to_sorted[ne_sorted++] = i12*ne11 + iex % ne11;
                    ++tokens_per_expert[i02];
                }
            }
        }
    }
    GGML_ASSERT(ne_sorted <= ne_get_rows);
    std::replace(ids_from_sorted, ids_from_sorted + ne_get_rows, int32_t(-1), int32_t(ne_sorted));
    return ne_sorted;
}
