#pragma once
// P6 (DF2-SINGLE-SYNC-RING-1): Eliminate redundant host<->device backend synchronizations
// on already-synchronized llama_context streams (especially DFlash2 / DSpark verification
// and feature-extraction loops where llama_get_argmax_ith / llama_get_embeddings_layer_inp /
// llama_get_embeddings_nextn are called 16-80x per step after a single async decode).
//
// Runtime kill-switch:
//   GGML_HIP_DF2_SINGLE_SYNC=1 (default ON)  -> track async-submission dirty bit; skip redundant
//                                               ggml_backend_sched_synchronize() when clean &
//                                               n_queued_tokens == 0.
//   GGML_HIP_DF2_SINGLE_SYNC=0               -> revert cleanly to unconditional legacy synchronize().

#include <cstdint>
#include <cstdlib>

static constexpr const char * LLAMA_DF2_SINGLE_SYNC_MARKER =
    "DF2-SINGLE-SYNC-RING-1: single-sync dirty-bit guard + DFlash2 accessor hoist (GGML_HIP_DF2_SINGLE_SYNC)";

static inline bool llama_df2_single_sync_parse_env(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return true; // default ON
    }
    return std::atoi(val) != 0;
}

static inline bool llama_df2_single_sync_from_env() {
    return llama_df2_single_sync_parse_env(std::getenv("GGML_HIP_DF2_SINGLE_SYNC"));
}

struct llama_sync_tracker {
    bool    enabled    = true;
    bool    dirty      = true;
    int64_t n_executed = 0;
    int64_t n_skipped  = 0;

    void reset(bool enable_single_sync) {
        enabled    = enable_single_sync;
        dirty      = true;
        n_executed = 0;
        n_skipped  = 0;
    }

    // Must be called before or upon submitting any asynchronous backend graph or copy.
    void mark_dirty() {
        dirty = true;
    }

    // Returns true if ggml_backend_sched_synchronize() must execute; false if stream is
    // provably clean (no async submissions and no queued perf tokens since last sync).
    bool should_sync(int64_t n_queued_tokens) {
        if (enabled && !dirty && n_queued_tokens == 0) {
            ++n_skipped;
            return false;
        }
        return true;
    }

    // Must be called immediately after ggml_backend_sched_synchronize() completes.
    void on_synced() {
        dirty = false;
        ++n_executed;
    }
};
