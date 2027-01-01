#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

inline bool llama_dflash_is_block(int64_t tokens, uint32_t sequences, uint32_t block_size) {
    return tokens > 0 && sequences > 0 && tokens % sequences == 0 && tokens / sequences <= block_size;
}

struct llama_dflash_arena_stats {
    struct counts {
        uint64_t calls = 0;
        uint64_t reuses = 0;
        uint64_t rebuilds = 0;
    } inject, draft;

    void record(bool injecting, bool reused) {
        auto & c = injecting ? inject : draft;
        ++c.calls;
        if (reused) {
            ++c.reuses;
        } else {
            ++c.rebuilds;
        }
    }
};

// V15-DFLASH2-DUAL-ARENA-REUSE-1: number of graph-cache slots for a DFlash context.
// Encode, inject and draft alternate. Eight slots cover the common shapes and share one compute pool.
// env_dual: LLAMA_DFLASH_DUAL_ARENA value (nullptr or "1" = default 8; "0" = off; 2..16 = explicit slots).
inline uint32_t llama_dflash_dual_arena_slots(bool is_dflash, const char * env_dual, bool graph_reuse_disable,
                                              bool pipeline_parallel, bool env_slots_set, size_t n_backends) {
    if (!is_dflash || env_slots_set || graph_reuse_disable || pipeline_parallel || n_backends < 1 || n_backends > 2) {
        return 1;
    }
    if (env_dual && env_dual[0] != '\0') {
        const int v = atoi(env_dual);
        if (v <= 0) {
            return 1;
        }
        if (v == 1) {
            return 8;
        }
        return (uint32_t) (v > 16 ? 16 : v);
    }
    return 8;
}
