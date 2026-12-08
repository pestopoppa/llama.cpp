#pragma once

// Expected Attention KV Cache Compression
//
// Scores KV cache entries by predicted future attention importance using
// the Expected Attention algorithm (NVIDIA KVPress). Supports multi-layer
// aggregation, GQA, hybrid SSM memory, and quantized KV types.
//
// Reference: KVPress (github.com/NVIDIA/kvpress), ExpectedAttentionPress

#include "llama.h"

#include <algorithm>
#include <vector>

struct llama_kv_compress_params {
    float compression_ratio = 0.50f;  // fraction of KV entries to REMOVE
    int   n_future          = 128;    // future positions for RoPE averaging
    int   n_sink            = 4;      // sink tokens to protect (never evicted)
    bool  use_covariance    = true;   // include covariance term (more accurate, slower)

    // If true, shift remaining positions to close gaps after eviction via seq_add.
    // The caller must remap its own position-indexed state (token list, checkpoints) using
    // the kept positions from llama_kv_compress_evict_compact(). Default: false (leave gaps).
    bool  compact_positions = false;

    // Layer-adaptive scoring weights. If empty, uniform weighting (1/n_layers).
    // Length must equal the number of attention layers in the KV cache.
    // Higher weight = that layer's scores contribute more to the final ranking.
    // Autopilot control surface: learn per-role weight vectors via NumericSwarm.
    //
    // Example: deep layers matter more for code → weights = [0.5, 0.5, ..., 2.0, 2.0]
    //          early layers matter more for chat → weights = [2.0, 2.0, ..., 0.5, 0.5]
    std::vector<float> layer_weights;
};

// Score all KV positions for a sequence across all attention layers.
// Returns per-position importance scores (higher = more important).
// Sink tokens receive max_score + 1.0 (never evicted).
// Thread-safe: reads KV cache data without modification.
std::vector<float> llama_kv_compress_score(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_compress_params & params);

// Score and evict low-importance KV entries in one call.
// Evicts the bottom `compression_ratio` fraction of non-sink entries.
// Returns number of entries evicted, or -1 on error.
int llama_kv_compress_evict(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_compress_params & params);

// Position-compacting eviction. Evicts the lowest scoring entries outside the first n_sink and
// the last max(1, n_recent) positions, then renumbers the survivors to [0, n_kept).
// kept_positions receives the sorted pre-compaction positions of the survivors.
// Returns the number of entries evicted, or -1 (memory left untouched) if the memory cannot be compacted.
int llama_kv_compress_evict_compact(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_compress_params & params,
        int             n_recent,
        std::vector<llama_pos> * kept_positions);

// nullptr if the memory of ctx supports position compaction, else the reason it does not
const char * llama_kv_compress_compact_unsupported(llama_context * ctx);

// Pick the survivors. positions: sorted occupied positions, scores[i] belongs to positions[i].
inline std::vector<llama_pos> llama_kv_compress_plan(
        const std::vector<llama_pos> & positions,
        const std::vector<float>     & scores,
        float ratio, int n_sink, int n_recent) {
    const int n    = (int) positions.size();
    const int head = std::min(std::max(n_sink, 0), n);
    const int tail = std::min(std::max(n_recent, 1), n - head);

    std::vector<int> cand;
    for (int i = head; i < n - tail; i++) {
        cand.push_back(i);
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return scores[a] < scores[b]; });

    const int n_evict = std::max(0, std::min((int) ((n - head) * ratio), (int) cand.size()));

    std::vector<bool> evict(n, false);
    for (int i = 0; i < n_evict; i++) {
        evict[cand[i]] = true;
    }

    std::vector<llama_pos> kept;
    for (int i = 0; i < n; i++) {
        if (!evict[i]) {
            kept.push_back(positions[i]);
        }
    }
    return kept;
}

// Remove everything not in kept (sorted) from [0, n_pos) and renumber the survivors to [0, kept.size()).
// rm(p0, p1) and add(p0, p1, delta) have llama_memory_seq_rm / llama_memory_seq_add semantics.
template <typename F_rm, typename F_add>
void llama_kv_compress_apply(llama_pos n_pos, const std::vector<llama_pos> & kept, F_rm rm, F_add add) {
    const int n_kept = (int) kept.size();

    llama_pos next = 0;
    for (const llama_pos p : kept) {
        if (p > next) {
            rm(next, p);
        }
        next = p + 1;
    }
    if (n_pos > next) {
        rm(next, n_pos);
    }

    // one bounded shift per contiguous run, in ascending order: the destination is always vacated
    for (int i = 0; i < n_kept; ) {
        int j = i + 1;
        while (j < n_kept && kept[j] == kept[j - 1] + 1) {
            j++;
        }
        if (kept[i] != i) {
            add(kept[i], kept[j - 1] + 1, i - kept[i]);
        }
        i = j;
    }
}
