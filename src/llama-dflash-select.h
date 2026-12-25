#pragma once

// Q8-SERVED-DEV-SELECT-1 + Q8-SERVED-IDLE-1-DFLASH-DEV-SELECT-AND-INJECT:
// Greedy DFlash2 selector argmax chain as a ggml graph tail, plus runtime policy and
// multi-slot / multi-ubatch offset invariants shared by llama-context, dflash, and speculative.
//
// lattice: F32 [n_embd, block_size * n_blocks], the DFlash2 selector layout. Row (b*block_size + pos), pos >= 1, holds
//   [ candidate ids (top_k, as F32) | transition scores (top_k x top_k, predecessor-major) | padding ].
// Returns F32 [block_size - 1, n_blocks]: the drafted ids per block, bit-identical to the host chain in
// common/speculative.cpp draft(): depth 1 uses predecessor 0; depth i takes argmax over scores[pred][*] with ties to the
// lowest index (ggml_argmax's DTREE-A rule == std::max_element); the drafted id is ids[argmax].

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static inline ggml_tensor * llama_dflash_anchor_ids(ggml_context * ctx, ggml_tensor * tokens, int64_t blocks, int64_t width) {
    auto * ids = ggml_view_1d(ctx, tokens, blocks, 0);
    // LLAMA_DFLASH_ANCHOR_STRIDED (default 1): 0 -> contiguous copy (A/B fallback)
    static const bool strided = [] { const char * e = std::getenv("LLAMA_DFLASH_ANCHOR_STRIDED"); return !(e && e[0] == '0' && e[1] == 0); }();
    ids->nb[0] = width * tokens->nb[0];
    ids->nb[1] = ids->nb[2] = ids->nb[3] = blocks * ids->nb[0];
    return strided ? ids : ggml_cont(ctx, ids);
}

template <typename Project>
static inline ggml_tensor * llama_dflash2_project(ggml_context * ctx, ggml_tensor * hidden, int64_t blocks, Project project) {
    GGML_ASSERT(blocks > 0 && hidden->ne[1] % blocks == 0);
    const int64_t width = hidden->ne[1] / blocks;
    if (width == 1) {
        return project(hidden);
    }

    // Keep the original block stride and restore the unused anchor slot for logits consumers.
    auto * drafts = ggml_view_3d(ctx, hidden, hidden->ne[0], width - 1, blocks,
            hidden->nb[1], width * hidden->nb[1], hidden->nb[1]);
    auto * logits = project(drafts);
    logits = ggml_pad_ext(ctx, logits, 0, 0, 1, 0, 0, 0, 0, 0);
    return ggml_reshape_2d(ctx, logits, logits->ne[0], hidden->ne[1]);
}

enum llama_dflash_dev_select_mode {
    LLAMA_DFLASH_DEV_SELECT_OFF   = 0, // explicit LLAMA_DFLASH_DEV_SELECT=0
    LLAMA_DFLASH_DEV_SELECT_AUTO  = 1, // unset/empty/"auto": default ON when selector weights are on GPU & greedy/no-pmin/no-tree
    LLAMA_DFLASH_DEV_SELECT_FORCE = 2, // explicit LLAMA_DFLASH_DEV_SELECT=1 (or !=0)
};

enum llama_dflash_dev_inject_mode {
    LLAMA_DFLASH_DEV_INJECT_OFF   = 0, // explicit LLAMA_DFLASH_DEV_INJECT=0
    LLAMA_DFLASH_DEV_INJECT_AUTO  = 1, // unset/empty/"auto": default ON for GPU-resident DFlash2
    LLAMA_DFLASH_DEV_INJECT_FORCE = 2, // explicit LLAMA_DFLASH_DEV_INJECT=1 (or !=0)
};

static inline llama_dflash_dev_select_mode llama_dflash_parse_dev_select_env(const char * env) {
    if (env == nullptr || env[0] == '\0' ||
            std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        return LLAMA_DFLASH_DEV_SELECT_AUTO;
    }
    return std::atoi(env) != 0 ? LLAMA_DFLASH_DEV_SELECT_FORCE : LLAMA_DFLASH_DEV_SELECT_OFF;
}

static inline llama_dflash_dev_inject_mode llama_dflash_parse_dev_inject_env(const char * env) {
    if (env == nullptr || env[0] == '\0' ||
            std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        return LLAMA_DFLASH_DEV_INJECT_AUTO;
    }
    return std::atoi(env) != 0 ? LLAMA_DFLASH_DEV_INJECT_FORCE : LLAMA_DFLASH_DEV_INJECT_OFF;
}

// LLAMA_DFLASH_DEV_INJECT_MULTI: default ON (=1) when unset/empty; =0 restricts DFlash2 dev_inject to n_seq == 1.
static inline bool llama_dflash_parse_dev_inject_multi_env(const char * env) {
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return std::atoi(env) != 0;
}

static inline bool llama_dflash_should_dev_select(
        llama_dflash_dev_select_mode mode,
        bool selector_on_gpu,
        bool is_dflash2,
        bool is_lilicorr,
        bool is_dspark,
        int32_t block_size,
        float max_temperature,
        float p_min,
        bool has_tree_alts) {
    if (!is_dflash2 || is_lilicorr || is_dspark || block_size <= 1) {
        return false;
    }
    if (mode == LLAMA_DFLASH_DEV_SELECT_OFF) {
        return false;
    }
    if (mode == LLAMA_DFLASH_DEV_SELECT_AUTO) {
        if (!selector_on_gpu) {
            return false;
        }
        if (max_temperature > 0.0f || p_min > 0.0f || has_tree_alts) {
            return false;
        }
        return true;
    }
    return true;
}

static inline bool llama_dflash_should_dev_inject(
        llama_dflash_dev_inject_mode inject_mode,
        bool inject_multi_enabled,
        bool selector_on_gpu,
        bool is_dflash2,
        bool is_lilicorr,
        bool is_dspark,
        bool is_dspark41,
        uint32_t n_seq) {
    if (is_dspark41) {
        if (inject_mode == LLAMA_DFLASH_DEV_INJECT_OFF) {
            return false;
        }
        if (inject_mode == LLAMA_DFLASH_DEV_INJECT_FORCE) {
            return true;
        }
        // DF2-SINGLE-SYNC-RING-1: enable DSpark41 device-resident inject by default (AUTO)
        // for single-slot (and multi-slot when MULTI=1; set_dflash_dev_inject enforces kv_unified).
        return n_seq <= 1 || inject_multi_enabled;
    }
    if (!is_dflash2 || is_lilicorr || is_dspark) {
        return false;
    }
    if (inject_mode == LLAMA_DFLASH_DEV_INJECT_OFF) {
        return false;
    }
    if (inject_mode == LLAMA_DFLASH_DEV_INJECT_AUTO && !selector_on_gpu) {
        return false;
    }
    if (n_seq > 1 && !inject_multi_enabled) {
        return false;
    }
    return true;
}

// Bounds-checked ubatch slice into persistent device buffer dflash_dev_inject [n_embd, n_ubatch].
static inline bool llama_dflash_dev_inject_ubatch_slice(
        int64_t n_tokens_prev,
        int64_t ubatch_n_tokens,
        int64_t encoded_n_tokens,
        int64_t buf_capacity,
        int64_t & out_row_offset) {
    if (n_tokens_prev < 0 || ubatch_n_tokens <= 0 || encoded_n_tokens <= 0 || buf_capacity <= 0) {
        return false;
    }
    if (encoded_n_tokens > buf_capacity) {
        return false;
    }
    if (n_tokens_prev > encoded_n_tokens - ubatch_n_tokens) {
        return false;
    }
    out_row_offset = n_tokens_prev;
    return true;
}

// Verifies that each seq_id appears in at most one contiguous run in batch_inp (no interleaving),
// guaranteeing split_seq() peels ubatches in exact 0..n_tokens-1 monotonic order with zero cross-slot aliasing.
static inline bool llama_dflash_dev_inject_seq_contiguous(
        const int32_t * seq_ids,
        int32_t n_tokens) {
    if (n_tokens <= 1) {
        return n_tokens >= 0;
    }
    if (seq_ids == nullptr) {
        return false;
    }
    for (int32_t i = 1; i < n_tokens; ++i) {
        if (seq_ids[i] == seq_ids[i - 1]) {
            continue;
        }
        // seq_ids[i] starts a new run: verify it never appeared earlier
        for (int32_t j = 0; j < i; ++j) {
            if (seq_ids[j] == seq_ids[i]) {
                return false;
            }
        }
    }
    return true;
}

// Computes destination float offset and copy count in embd_nextn across ubatches.
// For full-width outputs (tensor_bytes >= n_rows * n_embd * sizeof(float)), uses token_offset * n_embd.
// For compact dev_select outputs ([block_size - 1, n_blocks]), packs ubatches contiguously via prev_floats.
static inline bool llama_dflash_dev_select_nextn_offset(
        size_t prev_floats,
        int64_t token_offset,
        uint32_t n_embd,
        int64_t n_rows,
        size_t tensor_bytes,
        size_t buf_floats,
        size_t & out_offset_floats,
        size_t & out_copy_floats) {
    if (token_offset < 0 || n_rows <= 0 || n_embd == 0 || (tensor_bytes % sizeof(float)) != 0) {
        return false;
    }
    const size_t full_floats   = static_cast<size_t>(n_rows) * static_cast<size_t>(n_embd);
    const size_t tensor_floats = tensor_bytes / sizeof(float);
    const bool   is_compact    = tensor_floats < full_floats;
    const size_t copy_floats   = is_compact ? tensor_floats : full_floats;
    const size_t dst_offset    = is_compact ? prev_floats : static_cast<size_t>(token_offset) * static_cast<size_t>(n_embd);
    if (dst_offset > buf_floats || copy_floats > buf_floats - dst_offset) {
        return false;
    }
    out_offset_floats = dst_offset;
    out_copy_floats   = copy_floats;
    return true;
}

static inline ggml_tensor * llama_dflash2_dev_select(ggml_context * ctx, ggml_tensor * lattice,
        int64_t top_k, int64_t block_size, int64_t n_blocks) {
    GGML_ASSERT(lattice->type == GGML_TYPE_F32 && ggml_is_contiguous(lattice));
    GGML_ASSERT(block_size > 1 && lattice->ne[1] == block_size * n_blocks);
    GGML_ASSERT(lattice->ne[0] >= top_k * (top_k + 1));

    const size_t es = lattice->nb[0];
    const size_t rs = lattice->nb[1];

    ggml_tensor * chain = nullptr;
    ggml_tensor * pred  = nullptr; // I32 [1, n_blocks]
    for (int64_t pos = 1; pos < block_size; ++pos) {
        ggml_tensor * scores = ggml_view_3d(ctx, lattice, top_k, top_k, n_blocks,
                top_k * es, block_size * rs, pos * rs + top_k * es);
        ggml_tensor * sel;
        if (pred == nullptr) {
            sel = ggml_cont_2d(ctx, ggml_view_2d(ctx, scores, top_k, n_blocks, scores->nb[2], 0), top_k, n_blocks);
        } else {
            sel = ggml_get_rows(ctx, ggml_cont(ctx, scores), pred);  // [top_k, 1, n_blocks]
            sel = ggml_reshape_2d(ctx, sel, top_k, n_blocks);
        }
        ggml_tensor * am = ggml_argmax(ctx, sel);                     // I32 [n_blocks]
        pred = ggml_reshape_2d(ctx, am, 1, n_blocks);

        ggml_tensor * ids = ggml_cont(ctx, ggml_view_3d(ctx, lattice, 1, top_k, n_blocks,
                es, block_size * rs, pos * rs));                       // [1, top_k, n_blocks]
        ggml_tensor * tok = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ids, pred), 1, n_blocks);
        chain = chain ? ggml_concat(ctx, chain, tok, 0) : tok;
    }
    return ggml_cont(ctx, chain);
}
