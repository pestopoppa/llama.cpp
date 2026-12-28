#pragma once

#include "ggml.h"

#include <string.h>

#define GGML_MOE_GROUP_MAX_ROWS    16
#define GGML_MOE_GROUP_MAX_RANKS   64
#define GGML_MOE_GROUP_MAX_EXPERTS 1024
#define GGML_MOE_GROUP_MAX_ROUTES  (GGML_MOE_GROUP_MAX_ROWS * GGML_MOE_GROUP_MAX_RANKS)

struct ggml_moe_route_group {
    uint16_t expert_offsets[GGML_MOE_GROUP_MAX_EXPERTS + 1];
    uint8_t grouped_rows[GGML_MOE_GROUP_MAX_ROUTES];
    uint8_t grouped_ranks[GGML_MOE_GROUP_MAX_ROUTES];
    enum ggml_type grouped_precision[GGML_MOE_GROUP_MAX_ROUTES];
    int16_t scatter_index[GGML_MOE_GROUP_MAX_ROUTES]; // row * ranks + rank, -1 for inactive routes
};

static inline bool ggml_moe_needs_batch_threads(uint32_t seq_tokens_total, uint32_t seqs_unique) {
    return seq_tokens_total > seqs_unique;
}

static inline bool ggml_moe_route_group_eligible(bool enabled, const struct ggml_tensor * dst,
        enum ggml_type dot_type) {
    if (!enabled) {
        return false;
    }

    const struct ggml_tensor * weights = dst->src[0];
    const struct ggml_tensor * input   = dst->src[1];
    const struct ggml_tensor * ids     = dst->src[2];
    const int64_t rows    = ids->ne[1];
    const int64_t ranks   = ids->ne[0];
    const int64_t experts = weights->ne[2];
    if (rows < 3 || rows > GGML_MOE_GROUP_MAX_ROWS || ranks < 1 || ranks > GGML_MOE_GROUP_MAX_RANKS ||
            experts < 1 || experts > GGML_MOE_GROUP_MAX_EXPERTS) {
        return false;
    }

    switch (weights->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q8_0:
            break;
        default:
            return false;
    }

    return weights->extra == NULL && input->extra == NULL &&
        ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
        ids->nb[0] == sizeof(int32_t) && ids->nb[1] >= (size_t) ranks * sizeof(int32_t) &&
        ids->nb[1] % sizeof(int32_t) == 0 &&
        (input->type == GGML_TYPE_F32 || input->type == dot_type) &&
        weights->ne[0] > 0 && weights->ne[0] == input->ne[0] && weights->ne[1] > 0 &&
        weights->ne[0] % ggml_blck_size(weights->type) == 0 && input->ne[0] % ggml_blck_size(dot_type) == 0 &&
        weights->ne[3] == 1 && input->ne[3] == 1 && input->ne[2] == rows &&
        input->ne[1] > 0 && ranks % input->ne[1] == 0 &&
        dst->type == GGML_TYPE_F32 && dst->ne[0] == weights->ne[1] && dst->ne[1] == ranks &&
        dst->ne[2] == rows && dst->ne[3] == 1 &&
        weights->nb[0] == ggml_type_size(weights->type) && input->nb[0] == ggml_type_size(input->type) &&
        dst->nb[0] == sizeof(float) &&
        ggml_is_contiguous(weights) && ggml_is_contiguous(input) && ggml_is_contiguous(dst);
}

// The caller validates the dimensions and strides with ggml_moe_route_group_eligible.
// Route precision is optional for homogeneous tensors, including each separate TOPR matmul.
static inline void ggml_moe_route_group_build(struct ggml_moe_route_group * group,
        int rows, int ranks, int experts, const void * ids, size_t ids_row_stride,
        enum ggml_type weight_type, const enum ggml_type * route_precision) {
    uint16_t cursor[GGML_MOE_GROUP_MAX_EXPERTS];
    memset(group->expert_offsets, 0, (experts + 1) * sizeof(group->expert_offsets[0]));
    for (int row = 0; row < rows; ++row) {
        const int32_t * row_ids = (const int32_t *) ((const char *) ids + row * ids_row_stride);
        for (int rank = 0; rank < ranks; ++rank) {
            const int expert = row_ids[rank];
            if (expert >= 0 && expert < experts) {
                ++group->expert_offsets[expert + 1];
            }
        }
    }

    for (int expert = 0; expert < experts; ++expert) {
        cursor[expert] = group->expert_offsets[expert];
        group->expert_offsets[expert + 1] += cursor[expert];
    }

    for (int row = 0; row < rows; ++row) {
        const int32_t * row_ids = (const int32_t *) ((const char *) ids + row * ids_row_stride);
        for (int rank = 0; rank < ranks; ++rank) {
            const int route = row * ranks + rank;
            const int expert = row_ids[rank];
            if (expert < 0 || expert >= experts) {
                group->scatter_index[route] = -1;
                continue;
            }
            const int pos = cursor[expert]++;
            group->scatter_index[route] = pos;
            group->grouped_rows[pos] = row;
            group->grouped_ranks[pos] = rank;
            group->grouped_precision[pos] = route_precision ? route_precision[route] : weight_type;
        }
    }
}
