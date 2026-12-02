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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr const char * LLAMA_DF2_SINGLE_SYNC_MARKER =
    "DF2-SINGLE-SYNC-RING-1: single-sync dirty-bit guard + Ink2 dev-ring + SWA ring_cap assert + O(K) SpecFit (GGML_HIP_DF2_SINGLE_SYNC, LLAMA_INK2_DSPARK_DEV_RING, LLAMA_DSPARK_SPECFIT)";

static inline bool llama_df2_single_sync_parse_env(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return true; // default ON
    }
    return std::atoi(val) != 0;
}

static inline bool llama_df2_single_sync_from_env() {
    return llama_df2_single_sync_parse_env(std::getenv("GGML_HIP_DF2_SINGLE_SYNC"));
}

// LLAMA_INK2_DSPARK_DEV_RING: default ON (=1) when unset/empty; =0 reverts to host f_rnn ring for ABBA.
static inline bool llama_ink2_dev_ring_parse_env(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return true; // default ON
    }
    return std::atoi(val) != 0;
}

static inline bool llama_ink2_dev_ring_from_env() {
    return llama_ink2_dev_ring_parse_env(std::getenv("LLAMA_INK2_DSPARK_DEV_RING"));
}

// DF2-SINGLE-SYNC-RING-1 SWA ring safety invariant:
// Drafter KV ring capacity per sequence must hold the full sliding window plus one draft block
// so temporary draft-block KV cells never evict live SWA context cells.
static inline bool llama_dflash_swa_ring_cap_ok(uint64_t ring_cap, uint32_t n_swa, int32_t block_size) {
    if (n_swa == 0) {
        return true;
    }
    return block_size > 0 && ring_cap >= (uint64_t) n_swa + (uint64_t) block_size;
}

// DF2-SINGLE-SYNC-RING-1 / SpecFit (arXiv:2610.15417v1 + arXiv:2610.34440v1):
// O(K) (<1 us) 100% lossless adaptive draft-depth selector for linear-chain DSpark.
// Given per-position confidence probabilities probs[0..n_max-1] in [0, 1] and calibrated
// verify+draft cycle costs step_costs[0..K] > 0 (where d=0 means 0 drafts / 1 target token,
// d=k means verify 1+k tokens), chooses:
//   d* = argmax_{d in [n_min..K]} (1 + sum_{j=1..d} P_j) / step_costs[d]
// where P_j = prod_{m=0..j-1} clamp(probs[m], 0, 1) when cumulative_product=true,
// or P_j = clamp(probs[j-1], 0, 1) when cumulative_product=false.
static inline int32_t llama_specfit_select_depth(
        const float * probs,
        int32_t       n_max,
        int32_t       n_min,
        const float * step_costs,
        int32_t       n_costs,
        bool          cumulative_product = true) {
    if (probs == nullptr || n_max <= 0 || step_costs == nullptr || n_costs < 2) {
        return n_max;
    }
    const int32_t K  = std::min(n_max, n_costs - 1);
    const int32_t lo = std::clamp(n_min, 0, K);

    double  best_rate     = -1.0;
    int32_t best_d        = lo;
    double  expected_toks = 1.0;
    double  surv          = 1.0;

    for (int32_t d = 0; d <= K; ++d) {
        if (d > 0) {
            const double p = std::clamp((double) probs[d - 1], 0.0, 1.0);
            surv = cumulative_product ? (surv * p) : p;
            expected_toks += surv;
        }
        if (d >= lo && step_costs[d] > 0.0f) {
            const double rate = expected_toks / (double) step_costs[d];
            if (rate > best_rate) {
                best_rate = rate;
                best_d    = d;
            }
        }
    }
    return best_d;
}

// Parses comma-separated positive float cost table (e.g. "1.0,1.45,1.88,2.28,2.66").
// Returns empty vector if val is null/empty/malformed.
static inline std::vector<float> llama_specfit_parse_costs(const char * val) {
    std::vector<float> out;
    if (val == nullptr || val[0] == '\0') {
        return out;
    }
    const char * p = val;
    while (*p != '\0') {
        char * end = nullptr;
        const float v = std::strtof(p, &end);
        if (end == p || !(v > 0.0f)) {
            out.clear();
            return out;
        }
        out.push_back(v);
        p = end;
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        if (*p == ',') {
            ++p;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
        } else if (*p != '\0') {
            out.clear();
            return out;
        }
    }
    return out;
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
