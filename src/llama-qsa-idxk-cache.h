#pragma once

// [TAG_QSA_IDXK_CACHE] LLAMA_QSA_IDXK_CACHE=1 (default on for CPU; GPU also requires LLAMA_QSA_IDXK_CACHE_GPU=1): keep the qwen4exp QSA indexer's pooled,
// normed and roped block keys across decode steps, so a step pools+norms+ropes only the blocks that
// are new or changed instead of all n_blocks.
//
// What is cached: the POST-rope row of each block. The rope position of block b is b*ratio (see
// set_input_qsa), a pure function of the block index, so caching after the rope is as exact as caching
// before it and also saves the rope. The cached row is only ever produced by the same graph ops the
// full recompute runs (get_rows -> slice sum -> scale -> rms_norm*w -> rope), all of which are row
// independent on the CPU backend, so a row computed from identical inputs is bit-identical.
// GPU reuse uses the same graph with device-resident rows; backend parity must be verified separately.
//
// The only job of this header is the identical-inputs guarantee. A block's row depends on the raw
// indexer keys of its ratio cells and on its index. Validity rule, per (ratio, stream):
//   - a block is cacheable only when it is complete (every one of its ratio positions has a cell) and
//     every one of its positions is below the lowest position the current ubatch writes;
//   - a cached block stays valid only while (a) its ratio cells and their positions are unchanged and
//     (b) no later ubatch or seq_rm touched a position <= its last position (`on_write`). (b) is what
//     catches an MTP rollback or a prompt-cache suffix re-decode that rewrites a cell at the SAME
//     index and position with a different token;
//   - validity is a prefix: blocks [0, n_valid) are valid, so a hole invalidates everything after it;
//   - anything else (seq_add/seq_div/seq_cp/seq_keep/clear/state_read) resets the stream.
// This header is pure host logic with no ggml dependency so tests/test-qsa-idxk-cache.cpp can drive it.

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <vector>

// map cells to blocks exactly as llama_memory_hybrid_idx_context::set_input_qsa does
//   cell_pos  [n_kv]           position of each cell, < 0 for an empty cell
//   blk_cells [r*n_blocks]     out: cell at slot (b, p%r), 0 where no cell
//   filled    [n_blocks]       out: number of cells landing in block b
// returns false when a cell position runs past the block window (the caller then falls back)
static inline bool llama_qsa_idxk_map(uint32_t r, uint32_t n_blocks, const llama_pos * cell_pos, uint32_t n_kv,
                                      int32_t * blk_cells, int32_t * filled) {
    std::fill(blk_cells, blk_cells + (size_t) r*n_blocks, 0);
    std::fill(filled,    filled    + n_blocks,            0);

    bool ok = true;
    for (uint32_t j = 0; j < n_kv; ++j) {
        const llama_pos p = cell_pos[j];
        if (p < 0) {
            continue;
        }
        const uint32_t b = (uint32_t) p / r;
        if (b >= n_blocks) {
            ok = false;
            continue;
        }
        blk_cells[(size_t) b*r + (uint32_t) p % r] = (int32_t) j;
        filled[b]++;
    }
    return ok;
}

// [TAG_W37B_P3] LLAMA_QSA_INCR_INPUT (default ON, 0 disables)
static inline bool llama_qsa_incr_input_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("LLAMA_QSA_INCR_INPUT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return enabled;
}

// [TAG_W37B_P1] LLAMA_QSA_BLK_CELLS_TAIL (default ON, 0 disables): with the cache on, the blk_cells input holds only
// the recomputed blocks [idxk_c, n_blocks), shared by every layer, instead of all blocks plus one strided view per layer
static inline bool llama_qsa_blk_cells_tail() {
    static const bool enabled = [] {
        const char * e = std::getenv("LLAMA_QSA_BLK_CELLS_TAIL");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return enabled;
}

// Canonical layouts have complete blocks [0, n/r) and one possible partial block.
static inline float llama_qsa_dense_bias(uint32_t b, uint32_t n, uint32_t r) {
    return b >= n/r ? 1e9f : 0.0f;
}

static inline void llama_qsa_dense_input(uint32_t r, uint32_t n_kv, uint32_t n, uint32_t blk0,
        uint32_t n_pb, bool append, int32_t * dst_cell_blk, int32_t * dst_blk_cells,
        int32_t * dst_blk_pos, float * dst_bias) {
    const uint32_t n_blocks = (n_kv + r - 1)/r;
    const uint32_t j = n - 1;
    const uint32_t b = j/r;
    if (dst_cell_blk) {
        if (!append) {
            for (uint32_t c = 0; c < n_kv; ++c) {
                dst_cell_blk[c] = c < n ? c/r : 0;
            }
        } else {
            dst_cell_blk[j] = b;
        }
    }
    if (dst_blk_cells) {
        if (!append) {
            for (uint32_t c = 0; c < r*n_blocks; ++c) {
                dst_blk_cells[c] = c < n ? c : 0;
            }
        } else {
            dst_blk_cells[j] = j;
        }
    }
    if (dst_blk_pos && !append) {
        for (uint32_t sec = 0; sec < 4; ++sec) {
            for (uint32_t c = 0; c < n_pb; ++c) {
                dst_blk_pos[sec*n_pb + c] = (int32_t) ((blk0 + c)*r);
            }
        }
    }
    if (dst_bias) {
        if (!append) {
            for (uint32_t c = 0; c < (uint32_t) n_blocks; ++c) {
                dst_bias[c] = llama_qsa_dense_bias(c, n, r);
            }
        } else if (n % r == 0) {
            dst_bias[b] = 0.0f;
        }
    }
}

// The reference gather uses the last physical cell at each repeated position.
// publish(k, element) records an updated I32/F32 element in input k.
// bc holds blocks [blk0, nb) only; filled and bias cover every block.
template<typename Position, typename Publish>
static void llama_qsa_append_input(uint32_t r, uint32_t nk, uint32_t n, uint32_t old_n,
        const std::vector<llama_pos> & queries, const std::vector<llama_pos> & old_queries,
        std::vector<int32_t> & filled, Position position, Publish publish,
        int32_t * cb, int32_t * bc, float * bias, uint32_t blk0 = 0) {
    const uint32_t nb = (nk + r - 1)/r;
    const bool append = old_n != 0;
    if (!append) {
        filled.assign(nb, 0);
        if (cb) { std::fill(cb, cb + nk, 0); }
        if (bc) { std::fill(bc, bc + (size_t) r*(nb - blk0), 0); }
    }
    for (uint32_t j = old_n; j < n; ++j) {
        const uint32_t pos = position(j), b = pos/r;
        ++filled[b];
        if (cb) { cb[j] = b; publish(0, j); }
        if (bc && pos >= r*blk0) { bc[pos - r*blk0] = j; publish(1, pos - r*blk0); }
    }
    if (!bias) { return; }
    for (size_t t = 0; t < queries.size(); ++t) {
        const uint32_t tail = (queries[t] + 1)/r;
        auto write = [&](uint32_t b) {
            bias[t*nb + b] = b >= tail ? 1e9f : (filled[b] < (int32_t) r ? -INFINITY : 0.0f);
            publish(3, t*nb + b);
        };
        if (!append) {
            for (uint32_t b = 0; b < nb; ++b) { write(b); }
        } else {
            for (uint32_t b = (old_queries[t] + 1)/r; b < tail; ++b) { write(b); }
            // Each query sequence already covers every position below its old tail.
            // Appends cannot change the bias of those complete blocks.
        }
    }
}

struct llama_qsa_idxk_validity {
    bool dense = false;
    uint32_t r       = 0;
    uint32_t n_valid = 0;            // blocks [0, n_valid) hold a valid cached row
    std::vector<int32_t> cells;      // [r*n_valid] the cell of every slot when the row was cached

    void reset() {
        dense = false;
        n_valid = 0;
        cells.clear();
    }

    // Switch to the canonical map without rescanning or copying its unchanged prefix.
    void commit_dense(uint32_t n, llama_pos ub_min_pos) {
        const uint32_t keep = ub_min_pos < 0 ? 0 : std::min(n/r, (uint32_t) ub_min_pos/r);
        if (!dense) {
            cells.clear();
        }
        dense = true;
        const size_t old = cells.size();
        cells.resize((size_t) keep*r);
        for (size_t j = old; j < cells.size(); ++j) {
            cells[j] = (int32_t) j;
        }
        n_valid = keep;
    }

    // a ubatch or a seq_rm writes/removes positions >= p_min: drop every block whose last position >= p_min
    void on_write(llama_pos p_min) {
        if (p_min < 0) {
            p_min = 0;
        }
        const uint32_t keep = (uint32_t) p_min / r;   // block b ends at b*r + r - 1 < p_min  <=>  b < p_min/r
        if (keep < n_valid) {
            n_valid = keep;
            cells.resize((size_t) r*n_valid);
        }
    }

    // leading blocks whose cached row may be reused against the current layout
    uint32_t n_reusable(const int32_t * blk_cells, const int32_t * filled, uint32_t n_blocks) const {
        const uint32_t n = std::min(n_valid, n_blocks);
        for (uint32_t b = 0; b < n; ++b) {
            if (filled[b] != (int32_t) r) {
                return b;
            }
            for (uint32_t i = 0; i < r; ++i) {
                if (blk_cells[(size_t) b*r + i] != cells[(size_t) b*r + i]) {
                    return b;
                }
            }
        }
        return n;
    }

    // leading blocks cacheable after a ubatch whose lowest position (in this stream) is ub_min_pos
    static uint32_t n_cacheable(uint32_t r, const int32_t * filled, uint32_t n_blocks, llama_pos ub_min_pos) {
        const uint32_t lim = ub_min_pos < 0 ? 0 : std::min<uint32_t>(n_blocks, (uint32_t) ub_min_pos / r);
        uint32_t b = 0;
        while (b < lim && filled[b] == (int32_t) r) {
            ++b;
        }
        return b;
    }

    // the step computed successfully: rows [0, c) were valid and reused, rows [c, n_blocks) were just
    // recomputed from the current cells and written, so every cacheable leading block is now valid
    void commit(const int32_t * blk_cells, const int32_t * filled, uint32_t n_blocks, llama_pos ub_min_pos) {
        n_valid = n_cacheable(r, filled, n_blocks, ub_min_pos);
        cells.assign(blk_cells, blk_cells + (size_t) r*n_valid);
        // [TAG_W37B_B3] an identity map is the canonical layout: the next dense step may reuse it
        dense = true;
        for (size_t j = 0; dense && j < cells.size(); ++j) {
            dense = cells[j] == (int32_t) j;
        }
    }
};

// first recomputed block for a step: never past the reusable prefix, never the last block (so at least one
// row is recomputed and no tensor is empty), rounded down to `gran` so graph reuse survives most steps
static inline uint32_t llama_qsa_idxk_split(uint32_t n_reusable_min, uint32_t n_blocks, uint32_t gran) {
    if (n_blocks == 0) {
        return 0;
    }
    uint32_t c = std::min(n_reusable_min, n_blocks - 1);
    if (gran > 1) {
        c = c/gran*gran;
    }
    return c;
}
