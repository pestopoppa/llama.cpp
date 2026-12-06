#pragma once

// Q38FN-CPU-HOST-DEPTH-1: the history collection step of llama_kv_cache::get_prev_tokens(), shared with its unit test.
//
// The reference path walks EVERY used cell (a std::set) per ubatch: O(context) host work per decode step outside the graph
// (perf, ak-q38fn-cpu-hostdepth-perf-20261125: 0.07 ms/step at d1k -> 3.73 ms/step at d32k on Q38FN CPU).
// The fast path (LLAMA_KV_PREV_FAST=1, default off) walks the used cells in reverse and stops once every (seq, pos) key the
// lookup will ask for is present. If any key is absent it walks everything, so the collected values the lookup can observe are
// identical to the reference: reverse + first-insert-wins == forward + last-write-wins for hist, and >= in reverse == the first
// strict > in forward order for `below`.

#include "llama-kv-cells.h"

#include <array>
#include <bitset>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

inline uint64_t llama_kv_prev_key(llama_seq_id seq_id, llama_pos pos) {
    return ((uint64_t) seq_id << 32) | (uint32_t) pos;
}

// needed == nullptr: reference (full forward) walk. Otherwise the fast walk with early stop on `needed`.
inline void llama_kv_prev_collect(
        const std::vector<llama_kv_cells> & v_cells,
        uint32_t n_stream,
        const std::bitset<LLAMA_MAX_SEQ> & seqs,
        llama_pos w0,
        llama_pos p_max,
        const std::unordered_set<uint64_t> * needed,
        std::unordered_map<uint64_t, llama_token> & hist,
        std::array<std::pair<llama_pos, llama_token>, LLAMA_MAX_SEQ> & below) {
    below.fill({ -1, LLAMA_TOKEN_NULL });

    if (needed == nullptr) {
        for (uint32_t s = 0; s < n_stream; ++s) {
            // p_max inclusive: an embd token looks up cells at its own (shared) position
            v_cells[s].for_each_token_in(seqs, 0, p_max + 1,
                [&](llama_seq_id seq_id, llama_pos pos, llama_token tok) {
                    if (pos >= w0) {
                        hist[llama_kv_prev_key(seq_id, pos)] = tok;
                    } else if (pos > below[seq_id].first) {
                        below[seq_id] = { pos, tok };
                    }
                });
        }
        return;
    }

    size_t remaining = needed->size();
    if (remaining == 0) {
        return;
    }

    // streams are visited in reverse too, so "last stream, last cell wins" of the reference is "first visit wins" here
    for (uint32_t s = n_stream; s-- > 0;) {
        const bool done = v_cells[s].for_each_token_in_rev(seqs, 0, p_max + 1,
            [&](llama_seq_id seq_id, llama_pos pos, llama_token tok) {
                if (pos >= w0) {
                    const uint64_t k = llama_kv_prev_key(seq_id, pos);
                    if (hist.emplace(k, tok).second && needed->count(k)) {
                        return --remaining == 0;
                    }
                } else if (pos >= below[seq_id].first && pos >= 0) {
                    below[seq_id] = { pos, tok };
                }
                return false;
            });
        if (done) {
            return;
        }
    }
}

// Wave 31F: O(n_tokens * n) direct probe, no cell walk at all.
// apply_ubatch() records, per seq, the cell it wrote each position to in a small ring indexed by pos (the "hint").
// A hint is trusted only if the hinted cell is used, holds exactly (seq_id, pos) and (seq_id, pos) occurs in exactly one cell
// across all streams (seq_pos counts). Such a cell is then THE only cell the reference walk would collect for that key, so the
// token it yields is identical to the reference (duplicates / stale hints / evicted cells -> the probe fails -> walk fallback).
// On success hist holds every needed key, so the lookup never reaches `below` or any other hist entry.
struct llama_kv_prev_hint {
    llama_pos pos  = -1;
    uint32_t  strm = 0;
    uint32_t  idx  = 0;
};

static constexpr uint32_t LLAMA_KV_PREV_HINT_N = 16; // power of 2, >= the largest n-gram history (n) worth probing

using llama_kv_prev_hint_ring = std::array<llama_kv_prev_hint, LLAMA_KV_PREV_HINT_N>;

inline void llama_kv_prev_hint_set(std::vector<llama_kv_prev_hint_ring> & hints, llama_seq_id seq_id, llama_pos pos, uint32_t strm, uint32_t idx) {
    if (seq_id < 0 || (size_t) seq_id >= hints.size() || pos < 0) {
        return;
    }
    hints[seq_id][(uint32_t) pos & (LLAMA_KV_PREV_HINT_N - 1)] = { pos, strm, idx };
}

// returns true iff every (seq_id, pos) in `needed` was resolved; hist then holds exactly those keys
inline bool llama_kv_prev_probe(
        const std::vector<llama_kv_cells> & v_cells,
        uint32_t n_stream,
        const std::vector<llama_kv_prev_hint_ring> & hints,
        const std::vector<std::pair<llama_seq_id, llama_pos>> & needed,
        std::unordered_map<uint64_t, llama_token> & hist) {
    for (const auto & [seq_id, p] : needed) {
        if (seq_id < 0 || (size_t) seq_id >= hints.size() || p < 0) {
            return false;
        }
        const llama_kv_prev_hint & h = hints[seq_id][(uint32_t) p & (LLAMA_KV_PREV_HINT_N - 1)];
        if (h.pos != p || h.strm >= n_stream) {
            return false;
        }
        const llama_kv_cells & cells = v_cells[h.strm];
        if (h.idx >= cells.size() || cells.is_empty(h.idx) || cells.pos_get(h.idx) != p || !cells.seq_has(h.idx, seq_id)) {
            return false;
        }
        for (uint32_t s = 0; s < n_stream; ++s) {
            if (v_cells[s].seq_pos_count(seq_id, p) != (s == h.strm ? 1 : 0)) {
                return false;
            }
        }
        hist[llama_kv_prev_key(seq_id, p)] = cells.ext_get(h.idx).tok;
    }
    return true;
}
