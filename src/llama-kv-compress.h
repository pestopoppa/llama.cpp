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
#include <map>
#include <string>
#include <utility>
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

    // KVC-GDN-SCORER-REPLAY-1 seam (both default empty = stock behaviour, bit-identical).
    // external_scores: one score per position [0, pos_max] (indexed by position); when non-empty, bypasses EA scoring.
    //   A wrong length / non-finite value fails closed (score() returns {}, evict*() return -1).
    // keep_positions: explicit positions to retain (strictly ascending, >= 0, occupied). The sinks (n_sink) and the
    //   recent tail still survive; every other position is evicted. Overrides compression_ratio / scores.
    // Eviction is gapped (original RoPE positions + recurrent GDN state untouched) unless compact_positions is set,
    // so a separate mask_only mode is not needed.
    std::vector<float>   external_scores;
    std::vector<int32_t> keep_positions;
};

// KVC-GATESIGHT-FUSED-EXTRACT-1: selector "gatesight" (LLAMA_KV_COMPRESS_GATESIGHT). Needs LLAMA_GATESIGHT_MODEL set at
// context creation. Scores the captured GDN features of seq_id over positions [0, pos_max], protects keep_first sinks and
// the last n_recent positions, and fills keep_positions (strictly ascending, ~round(keep_ratio*n) total) for use as
// llama_kv_compress_params::keep_positions. Returns false (out untouched) if capture is off/incomplete. score_ms = scorer time.
#define LLAMA_KV_COMPRESS_GATESIGHT 3
bool llama_kv_compress_gatesight_keep(llama_context * ctx, llama_seq_id seq_id, float keep_ratio, int keep_first,
                                      int n_recent, std::vector<int32_t> & keep_positions, double * score_ms);
// drop the captured features of seq_id (call after position-renumbering compaction)
void llama_kv_compress_gatesight_invalidate(llama_context * ctx, llama_seq_id seq_id);

// Partial-rotary RoPE helpers (only the first d_rot of d_head dims rotate; d_rot even, <= d_head).
// rope_forward(x, pos) rotates by +pos, rope_inverse undoes it; exposed for unit tests.
void llama_kv_compress_rope_inverse(float * out, const float * x, int d_head, int d_rot, float theta_base, int pos);
void llama_kv_compress_rope_forward(float * out, const float * x, int d_head, int d_rot, float theta_base, int pos);

// Score all KV positions for a sequence across all attention layers.
// Returns per-position importance scores (higher = more important).
// Sink tokens receive max_score + 1.0 (never evicted).
// Thread-safe: reads KV cache data without modification.
std::vector<float> llama_kv_compress_score(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_compress_params & params);

// Attention Matching L4 "lower bound" selector (uniform subsample + constant beta, NO NNLS/OLS refit):
// keep the first `keep_first` and last `keep_last` positions plus an evenly strided sample of the middle until
// `keep_ratio` of the sequence is kept, evict the rest (gapped, via llama_memory_seq_rm) and set `beta` on every
// kept position through llama_memory_set_beta (consumed only with LLAMA_KV_AM_BETA=1).
// Returns the number of evicted entries, or -1 on error; *n_beta_set (optional) = positions that took a beta.
int llama_kv_compress_uniform_l4(
        llama_context * ctx,
        llama_seq_id    seq_id,
        float           keep_ratio,
        int             keep_first,
        int             keep_last,
        float           beta,
        int           * n_beta_set);

// ---------------------------------------------------------------------------
// PHOTON/Lux post-prefill KV pooling
// ---------------------------------------------------------------------------

enum llama_kv_photon_rung {
    LLAMA_KV_PHOTON_C0 = 0, // mean-pool, beta = 0
    LLAMA_KV_PHOTON_C1 = 1, // + beta = log(cluster size)
    LLAMA_KV_PHOTON_C2 = 2, // C1 + c2_const_bias on cells with cluster size > 1
    LLAMA_KV_PHOTON_C3 = 3, // C1 + learned low-rank residual (compressor_path)
};

struct llama_kv_photon_params {
    int   chunk_size    = 10;
    int   sink          = 64;
    int   local         = 1024;
    float landmark_frac = 0.12f;
    llama_kv_photon_rung rung = LLAMA_KV_PHOTON_C1;
    float c2_const_bias = 0.0f;
    std::vector<std::pair<llama_pos, llama_pos>> protected_spans; // [start, end)
    std::string compressor_path;
};

struct llama_kv_photon_plan {
    std::vector<int>              exact;  // rows kept as they are, ascending
    std::vector<std::vector<int>> chunks; // rows pooled into one cell each
    std::vector<llama_pos>        starts; // window start of chunks[i]: slot of a member = pos - starts[i]
    int n_landmarks = 0;
    int n_protected = 0;
};

struct llama_kv_photon_result {
    int n_before    = 0;
    int n_after     = 0;
    int n_exact     = 0;
    int n_landmarks = 0;
    int n_protected = 0;
    int n_pooled    = 0; // pooled cells
    int n_merged    = 0; // pooled cells with more than one member
};

// Row plan. positions: sorted occupied positions; score[i]: landmark score of row i (only middle rows are read);
// pinned (optional): rows that must stay exact. Fails closed (false + err) on bad parameters or protected spans.
bool llama_kv_photon_make_plan(
        const std::vector<llama_pos> & positions,
        const std::vector<double>    & score,
        const std::vector<bool>      & pinned,
        const llama_kv_photon_params & params,
        llama_kv_photon_plan         & plan,
        std::string                  & err);

// lexical landmark score per piece (digits, identifiers, rare-in-prompt)
std::vector<double> llama_kv_photon_lexical(const std::vector<std::string> & pieces);

float llama_kv_photon_beta(int cluster_size, const llama_kv_photon_params & params);

// out[n_embd] = mean over members of rows[member]; rows is [n_rows, n_embd]
void llama_kv_photon_mean(const float * rows, size_t n_embd, const std::vector<int> & members, float * out);

struct llama_kv_photon_tensor {
    std::vector<int64_t> shape;
    std::vector<float>   data;
};
using llama_kv_photon_tensors = std::map<std::string, llama_kv_photon_tensor>;

// minimal safetensors reader (F32/F16/BF16 -> f32); false + err on anything malformed
bool llama_kv_photon_load_safetensors(const std::string & path, llama_kv_photon_tensors & out, std::string & err);

// "{il}_{k|v}_{down,slot,up}" = [rank, head_dim], [chunk_size, rank], [head_dim, rank]
struct llama_kv_photon_residual {
    int rank = 0, head_dim = 0, chunk_size = 0;
    const float * down = nullptr;
    const float * slot = nullptr;
    const float * up   = nullptr;

    bool init(const llama_kv_photon_tensors & t, int il, char kv, int head_dim, int chunk_size, std::string & err);

    // out[n_embd] += ((rows[members] @ down^T) * slot[slots]).sum(members) @ up^T, independently for each head
    void add(const float * rows, size_t n_embd, const std::vector<int> & members, const std::vector<int> & slots, float * out) const;
};

// Pool and compact the attention KV of seq_id. Returns the number of cells freed, or -1 (err set, memory untouched).
int llama_kv_compress_photon_pool(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_photon_params & params,
        llama_kv_photon_result * result,
        std::string            * err);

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

// Keep-list / external-score planner. positions: sorted occupied positions; scores: empty (stock) or one per
// positions[i]; keep_positions: empty or strictly ascending subset of positions. Survivors = sinks + tail
// (max(n_recent,0)) + keep_positions, or, without keep_positions, the stock llama_kv_compress_plan().
// Fails closed (false, err set, kept untouched) on bad lengths, negative / unknown / unsorted positions,
// non-finite scores or ratio outside [0,1].
inline bool llama_kv_compress_plan_from_keep_list(
        const std::vector<llama_pos> & positions,
        const std::vector<float>     & scores,
        const std::vector<int32_t>   & keep_positions,
        float ratio, int n_sink, int n_recent,
        std::vector<llama_pos>       & kept,
        std::string                  & err) {
    const int n = (int) positions.size();
    if (!scores.empty() && (int) scores.size() != n) {
        err = "external_scores length does not match the number of positions";
        return false;
    }
    for (const float s : scores) {
        if (!(s == s) || s > 3.4e38f || s < -3.4e38f) {
            err = "external_scores contains a non-finite value";
            return false;
        }
    }
    if (!(ratio >= 0.0f && ratio <= 1.0f)) {
        err = "compression ratio out of [0,1]";
        return false;
    }
    if (keep_positions.empty()) {
        if (scores.empty()) {
            err = "neither scores nor keep_positions given";
            return false;
        }
        kept = llama_kv_compress_plan(positions, scores, ratio, n_sink, n_recent);
        return true;
    }
    std::vector<bool> keep(n, false);
    int64_t prev = -1;
    for (const int32_t p : keep_positions) {
        if (p < 0) { err = "keep_positions contains a negative position"; return false; }
        if (p <= prev) { err = "keep_positions must be strictly ascending"; return false; }
        prev = p;
        const auto it = std::lower_bound(positions.begin(), positions.end(), (llama_pos) p);
        if (it == positions.end() || *it != p) { err = "keep_positions contains a position that is not in the cache"; return false; }
        keep[it - positions.begin()] = true;
    }
    const int head = std::min(std::max(n_sink, 0), n);
    const int tail = std::min(std::max(n_recent, 0), n - head);
    for (int i = 0; i < head; i++) keep[i] = true;
    for (int i = n - tail; i < n; i++) keep[i] = true;
    kept.clear();
    for (int i = 0; i < n; i++) {
        if (keep[i]) kept.push_back(positions[i]);
    }
    return true;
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
