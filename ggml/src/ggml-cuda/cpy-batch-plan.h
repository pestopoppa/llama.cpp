#pragma once

// AK-C22-SMALLOP-FUSE F1 + INK2-V3 (GGML_CUDA_AK_CPY_BATCH=1, default ON; =0 reverts):
// Host-only planner for batching consecutive same-shape, same-stride, F32->F32 CPY nodes into
// ONE single HIP/CUDA kernel launch:
//   Mode A (same-base rollback run): all src views share base(s0) and all dst views share
//     base(d0) with base(s0) != base(d0) (e.g., build_conv_state_store K = n_rs_seq + 1
//     per-token rollback snapshots).
//   Mode B (disjoint multi-state run): up to AK_CPY_BATCH_MAX (48) CPY nodes across distinct
//     dst base tensors where no src base equals any dst base in the batch (e.g., 48-state
//     recurrent conv rollback / checkpoint restore in 1 single kernel launch).

#include "ggml.h"
#include "ggml-c27r6-defaults.h"
#include "../ggml-impl.h"

#include <cstdlib>
#include <cstring>

#ifndef AK_CPY_BATCH_MAX
#define AK_CPY_BATCH_MAX 48
#endif

namespace ggml_ak_cpy_batch_detail {

inline bool parse_enabled_env(const char * e) {
    // INK2-V3 / C27R6-CHAMPION-DEFAULTS-ON: default ON (=0 cleanly reverts to unbatched cpy_scalar)
    return ggml_c27r6_default_cuda_ak_cpy_batch(e);
}

inline bool same_layout(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->type != b->type) {
        return false;
    }
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (a->ne[d] != b->ne[d] || a->nb[d] != b->nb[d]) {
            return false;
        }
    }
    return true;
}

inline const ggml_tensor * root_base(const ggml_tensor * t) {
    if (t == nullptr) {
        return nullptr;
    }
    while (t->view_src != nullptr && t->view_src != t) {
        t = t->view_src;
    }
    return t;
}

inline bool is_noop_between(const ggml_tensor * n) {
    return n != nullptr && (
        n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
        n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE ||
        n->op == GGML_OP_NONE);
}

struct ak_cpy_batch_plan {
    int n_copies = 0;
    int last_idx = -1;
    int idx[AK_CPY_BATCH_MAX] = {};
    bool multi_state = false;
};

// Match a maximal safe run of up to AK_CPY_BATCH_MAX same-layout F32->F32 CPY nodes starting at cgraph->nodes[i].
// Returns plan.n_copies >= 2 if batchable (skip = plan.last_idx - i), or 0 if not batchable.
inline ak_cpy_batch_plan match_run(const ggml_cgraph * cgraph, int i, bool require_compute_flag = true) {
    ak_cpy_batch_plan out{};
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return out;
    }
    const ggml_tensor * n0 = cgraph->nodes[i];
    if (n0 == nullptr || n0->op != GGML_OP_CPY) {
        return out;
    }
    if (require_compute_flag && (n0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return out;
    }
    const ggml_tensor * s0 = n0->src[0];
    const ggml_tensor * d0 = n0->src[1];
    if (s0 == nullptr || d0 == nullptr || s0 == d0 ||
        s0->type != d0->type || s0->type != GGML_TYPE_F32 ||
        ggml_nelements(s0) != ggml_nelements(d0)) {
        return out;
    }
    const ggml_tensor * sb0 = root_base(s0);
    const ggml_tensor * db0 = root_base(d0);
    if (sb0 == nullptr || db0 == nullptr || sb0 == db0) {
        return out;
    }

    const ggml_tensor * src_bases[AK_CPY_BATCH_MAX] = {};
    const ggml_tensor * dst_bases[AK_CPY_BATCH_MAX] = {};

    out.idx[0]   = i;
    src_bases[0] = sb0;
    dst_bases[0] = db0;
    out.n_copies = 1;
    out.last_idx = i;

    // Mode locks on the 2nd CPY:
    //   same_base_mode == true  -> all copies share (sb0, db0) (rollback snapshot run)
    //   same_base_mode == false -> multi-state disjoint dst bases, zero src/dst base overlap
    bool mode_decided   = false;
    bool same_base_mode = true;

    for (int j = i + 1; j < cgraph->n_nodes && out.n_copies < AK_CPY_BATCH_MAX; ++j) {
        const ggml_tensor * nj = cgraph->nodes[j];
        if (is_noop_between(nj)) {
            continue;
        }
        if (nj == nullptr || nj->op != GGML_OP_CPY ||
            nj->src[0] == nullptr || nj->src[1] == nullptr || nj->src[0] == nj->src[1] ||
            (require_compute_flag && (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) ||
            !same_layout(nj->src[0], s0) || !same_layout(nj->src[1], d0)) {
            break;
        }
        const ggml_tensor * sb = root_base(nj->src[0]);
        const ggml_tensor * db = root_base(nj->src[1]);
        if (sb == nullptr || db == nullptr || sb == db) {
            break;
        }

        const bool is_same_pair = (sb == sb0 && db == db0);
        if (!mode_decided) {
            same_base_mode = is_same_pair;
            mode_decided   = true;
        }

        if (same_base_mode) {
            if (!is_same_pair) {
                break;
            }
        } else {
            // Disjoint multi-state mode:
            //   1. No RAW/WAR hazard: sb != any prior dst_bases[k] and db != any prior src_bases[k]
            //   2. No WAW hazard:     db != any prior dst_bases[k] (distinct destination state tensors)
            bool hazard = false;
            for (int k = 0; k < out.n_copies; ++k) {
                if (sb == dst_bases[k] || db == src_bases[k] || db == dst_bases[k]) {
                    hazard = true;
                    break;
                }
            }
            if (hazard) {
                break;
            }
            out.multi_state = true;
        }

        out.idx[out.n_copies]   = j;
        src_bases[out.n_copies] = sb;
        dst_bases[out.n_copies] = db;
        out.n_copies++;
        out.last_idx = j;
    }

    if (out.n_copies < 2) {
        out.n_copies = 0;
        out.last_idx = -1;
    }
    return out;
}

} // namespace ggml_ak_cpy_batch_detail
