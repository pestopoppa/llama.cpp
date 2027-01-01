#pragma once

#include <cstdint>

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
