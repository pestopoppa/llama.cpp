// V141-MOE-EXPERT-GROUPING-CLEANROOM-1 (HIP half): expert-keyed route grouping for small-batch MUL_MAT_ID.
//
// Clean-room provenance: written from first principles against the MIT llama.cpp MUL_MAT_ID contract in this
// repository (ids[row][rank] -> expert, negative id = no expert / zero output). No code, kernel, assembly or
// fixture from any external project is reused.
//
// Header-only C++17, no CUDA/HIP or ggml dependency: shared by the host dispatch in ggml-cuda.cu and by the CPU
// unit test tests/test-v141-moe-expert-grouping-hip.cpp.
//
// Specification
// -------------
// Input: B decode rows (tokens), each with n_used routed ranks; ids[row*ids_stride + rank] in [-1, n_experts).
// A route is a valid pair (row, rank) with ids >= 0. R = number of routes, U = number of distinct
// (precision class, expert) buckets. Each bucket's weights are streamed once and reused R/U times on average.
//
//   eligible   : B in [3, 16], n_used >= 1, n_experts >= 1, contiguous rows, supported weight type.
//                Anything else falls back (per layer, per call) to the default path untouched.
//   worthwhile : R > U (at least one bucket carries >= 2 routes). Zero-overlap batches (R == U) fall back,
//                so no gather/scatter overhead is ever paid without weight reuse.
//
// Bucketing (stable): buckets ordered by (class, expert) ascending; inside a bucket routes ordered by
// (row, rank) ascending. Outputs are scattered back to their exact (row, rank) slot, so the router's tie
// order and the downstream weighting/reduction order are unchanged.
//
// Maps (g = grouped index in [0, R)):
//   expert_ids[u], expert_class[u]  bucket u key
//   expert_offsets[u..u+1]          [begin, end) of bucket u in grouped space (size U+1)
//   grouped_to_row[g], grouped_to_rank[g]
//   row_rank_to_grouped[row*n_used + rank] = g, or -1 for sentinel (-1 id) slots
// These form an exact bijection between valid (row, rank) pairs and [0, R).
//
// V141-MOE-TOPR: the top-r correction routes high/low precision through separate MUL_MAT_ID ops with
// separate weight tensors; an optional per-route precision class array additionally keys the buckets, so
// routes of different classes are never merged into one matmul even if they share an expert id.
// V141-TPOOL-NSEQ-GUARD: grouping is a backend-local reordering; it never reads or changes the ubatch, so
// llama_ubatch::needs_batch_threads() (n_seq_tokens_total > n_seqs_unq) is unaffected (mirrored below).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ggml_moe_expert_group {

static constexpr int64_t MIN_ROWS = 3;
static constexpr int64_t MAX_ROWS = 16;

// lever GGML_MOE_EXPERT_GROUPING: "1" enables, anything else (unset, "0", garbage) keeps the default path
inline bool parse_lever(const char * v) {
    return v != nullptr && std::strcmp(v, "1") == 0;
}

struct shape {
    int64_t n_rows         = 0;    // B (ne2 of dst)
    int64_t n_used         = 0;    // n_expert_used (ids->ne[0])
    int64_t n_experts      = 0;    // ne02
    bool    contiguous     = false;
    bool    type_supported = false;
};

inline bool eligible(const shape & s) {
    return s.n_rows >= MIN_ROWS && s.n_rows <= MAX_ROWS && s.n_used >= 1 && s.n_experts >= 1 &&
           s.contiguous && s.type_supported;
}

// mirror of llama_ubatch::needs_batch_threads(); grouping must never alter it
inline bool needs_batch_threads(uint32_t n_seq_tokens_total, uint32_t n_seqs_unq) {
    return n_seq_tokens_total > n_seqs_unq;
}

struct plan {
    int64_t n_rows    = 0;
    int64_t n_used    = 0;
    int64_t n_experts = 0;
    int64_t R         = 0;   // active routes
    int64_t U         = 0;   // active buckets

    std::vector<int32_t> expert_ids;
    std::vector<int32_t> expert_class;
    std::vector<int32_t> expert_offsets;
    std::vector<int32_t> grouped_to_row;
    std::vector<int32_t> grouped_to_rank;
    std::vector<int32_t> row_rank_to_grouped;

    // scratch reused across calls (counting sort over the key space)
    std::vector<int32_t> key_count;

    void clear() {
        n_rows = n_used = n_experts = R = U = 0;
        expert_ids.clear();
        expert_class.clear();
        expert_offsets.clear();
        grouped_to_row.clear();
        grouped_to_rank.clear();
        row_rank_to_grouped.clear();
    }

    double reuse_ratio() const { return U > 0 ? double(R) / double(U) : 0.0; }
    bool   worthwhile()  const { return U > 0 && R > U; }
};

// Builds the plan. ids_stride is the element stride between rows of ids (>= n_used). route_class is optional
// (nullptr = single class) with the same layout as ids; n_classes bounds its values. Returns false (and leaves
// a cleared plan) on out-of-range ids/classes so the caller falls back to the default path.
inline bool build(plan & p, const int32_t * ids, int64_t n_rows, int64_t n_used, int64_t ids_stride,
                  int64_t n_experts, const int32_t * route_class = nullptr, int32_t n_classes = 1) {
    p.clear();
    if (ids == nullptr || n_rows < 0 || n_used < 1 || n_experts < 1 || ids_stride < n_used || n_classes < 1) {
        return false;
    }
    const int64_t n_keys = int64_t(n_classes) * n_experts;
    p.key_count.assign(size_t(n_keys) + 1, 0);
    p.row_rank_to_grouped.assign(size_t(n_rows * n_used), -1);

    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t k = 0; k < n_used; ++k) {
            const int32_t e = ids[r*ids_stride + k];
            if (e < 0) {
                continue; // sentinel slot: zero output, never bucketed
            }
            const int32_t c = route_class ? route_class[r*ids_stride + k] : 0;
            if (e >= n_experts || c < 0 || c >= n_classes) {
                p.clear();
                return false;
            }
            p.key_count[size_t(c)*n_experts + e + 1]++;
            p.R++;
        }
    }
    // exclusive prefix sum -> per-key begin offsets; collect active buckets in (class, expert) order
    for (int64_t key = 0; key < n_keys; ++key) {
        const int32_t cnt = p.key_count[key + 1];
        if (cnt > 0) {
            p.expert_ids.push_back(int32_t(key % n_experts));
            p.expert_class.push_back(int32_t(key / n_experts));
            p.expert_offsets.push_back(p.key_count[key]);
        }
        p.key_count[key + 1] += p.key_count[key];
    }
    p.U = int64_t(p.expert_ids.size());
    p.expert_offsets.push_back(int32_t(p.R));

    p.grouped_to_row.assign(size_t(p.R), -1);
    p.grouped_to_rank.assign(size_t(p.R), -1);
    // stable fill in (row, rank) order: key_count[key] is now the write cursor of that key
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t k = 0; k < n_used; ++k) {
            const int32_t e = ids[r*ids_stride + k];
            if (e < 0) {
                continue;
            }
            const int32_t c   = route_class ? route_class[r*ids_stride + k] : 0;
            const int32_t g   = p.key_count[size_t(c)*n_experts + e]++;
            p.grouped_to_row [g] = int32_t(r);
            p.grouped_to_rank[g] = int32_t(k);
            p.row_rank_to_grouped[r*n_used + k] = g;
        }
    }
    p.n_rows    = n_rows;
    p.n_used    = n_used;
    p.n_experts = n_experts;
    return true;
}

// Device index maps in one buffer: [gather (R) | scatter (n_rows*n_used)].
// gather[g]  = src1 row to read for route g (row*ne11 + rank % ne11; ne11 = 1 broadcasts the token row).
// scatter[s] = grouped output row for slot s, or R for sentinel slots (caller places one zero row at R).
inline void device_maps(const plan & p, int64_t ne11, std::vector<int32_t> & out) {
    out.resize(size_t(p.R + p.n_rows*p.n_used));
    for (int64_t g = 0; g < p.R; ++g) {
        out[g] = int32_t(p.grouped_to_row[g]*ne11 + p.grouped_to_rank[g] % ne11);
    }
    for (int64_t s = 0; s < p.n_rows*p.n_used; ++s) {
        const int32_t g = p.row_rank_to_grouped[s];
        out[p.R + s] = g >= 0 ? g : int32_t(p.R);
    }
}

// Exact invariant check: bijection between valid (row, rank) slots and [0, R), bucket contiguity and order.
inline bool verify(const plan & p, const int32_t * ids, int64_t ids_stride) {
    if (int64_t(p.expert_offsets.size()) != p.U + 1 || p.expert_offsets.front() != 0 || p.expert_offsets.back() != p.R) {
        return false;
    }
    std::vector<uint8_t> hit(size_t(p.R), 0);
    int64_t valid = 0;
    for (int64_t r = 0; r < p.n_rows; ++r) {
        for (int64_t k = 0; k < p.n_used; ++k) {
            const int32_t e = ids[r*ids_stride + k];
            const int32_t g = p.row_rank_to_grouped[r*p.n_used + k];
            if (e < 0) {
                if (g != -1) { return false; }
                continue;
            }
            ++valid;
            if (g < 0 || g >= p.R || hit[g] || p.grouped_to_row[g] != r || p.grouped_to_rank[g] != k) {
                return false;
            }
            hit[g] = 1;
        }
    }
    if (valid != p.R) {
        return false;
    }
    for (int64_t u = 0; u < p.U; ++u) {
        if (p.expert_offsets[u] >= p.expert_offsets[u + 1]) { return false; }
        for (int32_t g = p.expert_offsets[u]; g < p.expert_offsets[u + 1]; ++g) {
            if (ids[p.grouped_to_row[g]*ids_stride + p.grouped_to_rank[g]] != p.expert_ids[u]) { return false; }
            if (g > p.expert_offsets[u] && (p.grouped_to_row[g - 1] > p.grouped_to_row[g] ||
                    (p.grouped_to_row[g - 1] == p.grouped_to_row[g] && p.grouped_to_rank[g - 1] >= p.grouped_to_rank[g]))) {
                return false;
            }
        }
    }
    return true;
}

} // namespace ggml_moe_expert_group
