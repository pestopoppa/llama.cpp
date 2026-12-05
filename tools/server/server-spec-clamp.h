#pragma once

// OPT-282: LLAMA_SPEC_CLAMP_DRAFT_RS=1 (default OFF) - on recurrent/hybrid targets with bounded in-cache
// rollback depth (n_rs_seq >= 1), clamp the draft to n_rs_seq so verify uses O(1) in-cache rollback
// instead of serializing a full PARTIAL_ONLY recurrent-state checkpoint every speculative round.

#include <cstring>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

inline bool server_spec_clamp_draft_rs_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = std::getenv("LLAMA_SPEC_CLAMP_DRAFT_RS");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

// returns the draft length to keep; unchanged unless enabled, target is RS-type and draft exceeds n_rs_seq >= 1
inline size_t server_spec_clamp_draft_rs_len(bool enabled, bool tgt_is_rs, uint32_t n_rs_seq, size_t n_draft) {
    if (!enabled || !tgt_is_rs || n_rs_seq < 1 || n_draft <= n_rs_seq) {
        return n_draft;
    }
    return (size_t) n_rs_seq;
}
