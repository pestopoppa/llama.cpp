#pragma once
// DTREE-UNIFIED-GRAPH-AND-TOPK-D2H-1 (a): canonical chain parents for full-width chain ubatches.
// Opt-in via LLAMA_DTREE_UNIFIED_CHAIN=1 (default off => zero behavioral drift): when set, an all-chain
// single-seq-set ubatch with n_tokens > 1 keeps ubatch.parent = [-1, 0, ..., W-2] so chain and tree
// verification share one target graph (allow_reuse keys on parent != nullptr). Single-token and
// non-speculative (batch.parent == nullptr) ubatches are never touched.
#include <cstdint>
#include <cstdlib>
#include <vector>

static inline bool llama_dtree_unified_chain_enabled() {
    static const bool on = [] { const char * e = std::getenv("LLAMA_DTREE_UNIFIED_CHAIN"); return e && std::atoi(e) != 0; }();
    return on;
}

// true iff parent == [-1, 0, 1, ..., n-2]
static inline bool llama_dtree_is_canonical_chain(const int32_t * parent, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        if (parent[i] != (int32_t) i - 1) { return false; }
    }
    return true;
}

// decide whether an all-chain ubatch keeps canonical chain parents (pure; env gate passed in for testing)
static inline bool llama_dtree_keep_chain_parents(bool enabled, bool any_branch, uint32_t n_seqs_unq,
                                                  uint32_t n_tokens, const int32_t * parent) {
    return enabled && !any_branch && n_seqs_unq == 1 && n_tokens > 1 && llama_dtree_is_canonical_chain(parent, n_tokens);
}
