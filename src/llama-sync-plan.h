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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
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
//
// DS41-VERIFY-0-SPECFIT-AUDIT-1: the cost table is DEPTH-KEYED and validated FAIL-CLOSED.
//   step_costs[d], d = 0..K (K = n_max), cycle cost of verifying 1+d target rows (d>0 includes the
//   DSpark draft pass). Every depth 0..K must be present, finite and > 0; a table that does not
//   cover K is REJECTED (previously K = min(n_max, n_costs-1) silently truncated, so a 4-entry
//   table under --spec-draft-n-max 4 made depth 4 unreachable).
//   d0_sunk_draft_cost >= 0: at selection time the DSpark draft forward has ALREADY run (it is
//   decoded before confidences exist), so choosing d=0 does not refund it. The d=0 renewal cycle
//   costs step_costs[0] + d0_sunk_draft_cost; d>0 costs already include the draft.
// Full renewal-rate search over d = n_min..K:
//   d* = argmax_d (1 + sum_{j=1..d} P_j) / cost_eff[d]
// where P_j = prod_{m<j} clamp(probs[m],0,1) (cumulative_product) or clamp(probs[j-1],0,1).
// Returns -1 on any invalid input (callers must treat that as a hard error, never as "use n_max").
static inline bool llama_specfit_costs_valid(const float * step_costs, int32_t n_costs, int32_t n_max,
                                             float d0_sunk_draft_cost = 0.0f) {
    if (step_costs == nullptr || n_max <= 0 || n_costs < n_max + 1) {
        return false;
    }
    if (!std::isfinite(d0_sunk_draft_cost) || d0_sunk_draft_cost < 0.0f) {
        return false;
    }
    for (int32_t d = 0; d <= n_max; ++d) {
        if (!std::isfinite(step_costs[d]) || !(step_costs[d] > 0.0f)) {
            return false;
        }
    }
    return true;
}

static inline int32_t llama_specfit_select_depth(
        const float * probs,
        int32_t       n_max,
        int32_t       n_min,
        const float * step_costs,
        int32_t       n_costs,
        bool          cumulative_product = true,
        float         d0_sunk_draft_cost = 0.0f) {
    if (probs == nullptr || !llama_specfit_costs_valid(step_costs, n_costs, n_max, d0_sunk_draft_cost)) {
        return -1;
    }
    const int32_t K  = n_max;
    const int32_t lo = std::clamp(n_min, 0, K);

    double  best_rate     = -1.0;
    int32_t best_d        = lo;
    double  expected_toks = 1.0;
    double  surv          = 1.0;

    for (int32_t d = 0; d <= K; ++d) {
        if (d > 0) {
            const float  pf = probs[d - 1];
            const double p  = std::isfinite(pf) ? std::clamp((double) pf, 0.0, 1.0) : 0.0;
            surv = cumulative_product ? (surv * p) : p;
            expected_toks += surv;
        }
        if (d >= lo) {
            const double cost = (double) step_costs[d] + (d == 0 ? (double) d0_sunk_draft_cost : 0.0);
            const double rate = expected_toks / cost;
            if (rate > best_rate) {
                best_rate = rate;
                best_d    = d;
            }
        }
    }
    return best_d;
}

// Parses a SpecFit cost table. Two accepted spellings, never mixed:
//   positional  "1.0,1.45,1.88,2.28,2.66"       -> entry i is depth i
//   depth-keyed "0:1.000,1:1.634,2:2.917,4:4.327" -> explicit depths; gaps stay NaN so validation
//                                                    REJECTS them (no interpolation, no clamping)
// Returns empty vector if val is null/empty/malformed (non-positive, NaN, duplicate depth, depth>64).
static inline std::vector<float> llama_specfit_parse_costs(const char * val) {
    std::vector<float> out;
    if (val == nullptr || val[0] == '\0') {
        return out;
    }
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const bool keyed = std::strchr(val, ':') != nullptr;
    const char * p = val;
    int32_t pos = 0;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        int32_t depth = pos;
        if (keyed) {
            char * dend = nullptr;
            const long dl = std::strtol(p, &dend, 10);
            if (dend == p || dl < 0 || dl > 64) {
                out.clear();
                return out;
            }
            p = dend;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (*p != ':') {
                out.clear();
                return out;
            }
            ++p;
            depth = (int32_t) dl;
        }
        char * end = nullptr;
        const float v = std::strtof(p, &end);
        if (end == p || !std::isfinite(v) || !(v > 0.0f)) {
            out.clear();
            return out;
        }
        if ((int32_t) out.size() <= depth) {
            out.resize((size_t) depth + 1, nan_v);
        }
        if (!std::isnan(out[(size_t) depth])) {
            out.clear(); // duplicate depth
            return out;
        }
        out[(size_t) depth] = v;
        ++pos;
        p = end;
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        if (*p == ',') {
            ++p;
        } else if (*p != '\0') {
            out.clear();
            return out;
        }
    }
    return out;
}

// Parses LLAMA_DSPARK_SPECFIT_D0_SUNK: finite >= 0 cost units. Returns NaN when malformed
// (callers reject); returns `fallback` when unset/empty.
static inline float llama_specfit_parse_d0_sunk(const char * val, float fallback) {
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    char * end = nullptr;
    const float v = std::strtof(val, &end);
    if (end == val || *end != '\0' || !std::isfinite(v) || v < 0.0f) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return v;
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
