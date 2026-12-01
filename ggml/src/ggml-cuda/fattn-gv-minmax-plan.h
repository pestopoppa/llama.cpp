#pragma once

// GV-MINMAX-PERSEQ-SPLIT: Deterministic per-sequence min-max KV split planner for
// GQA-verify attention under KPF-41 ROWS_INPLACE padded multi-sequence layouts.
//
// Pure header shared between:
//   - Device planner kernel (gv_minmax_plan_kernel in fattn-gqa-verify.cu) for
//     HIP-graph-safe dynamic per-replay split planning directly from device `rows`
//   - Host dispatch & budget sizing (fattn.cu / fattn-gqa-verify.cu)
//   - Travelling CPU unit test (tests/test-gv-minmax-perseq-split.cpp)
//
// Runtime env knob:
//   GGML_HIP_GV_MINMAX_SPLIT=1 (default ON) enables per-sequence min-max splitting
//   GGML_HIP_GV_MINMAX_SPLIT=0 restores the exact uniform split layout.

#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GGML_GV_MINMAX_HD __host__ __device__ __forceinline__
#else
#define GGML_GV_MINMAX_HD static inline
#endif

#define GGML_HIP_GV_MINMAX_KC                 32
#define GGML_HIP_GV_MINMAX_MAX_SEQ            256
#define GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ 256

struct alignas(16) ggml_hip_gv_minmax_slot {
    int32_t seq;       // sequence index in [0, n_seq), or -1 if slot is inactive
    int32_t c_begin;   // inclusive chunk index in [0, C_s)
    int32_t c_end;     // exclusive chunk index in (c_begin, C_s]
    int32_t seq_split; // split ordinal within this sequence in [0, slot_count)
};

struct alignas(8) ggml_hip_gv_minmax_seq_span {
    int32_t slot_begin; // first slot in [0, budget_B) belonging to this sequence
    int32_t slot_count; // number of contiguous active slots belonging to this sequence
};

struct ggml_hip_gv_minmax_budget {
    int32_t n_chunks;
    int32_t n_splits_uniform;
    int32_t chunks_per_split_uniform;
    int32_t total_budget_B;
};

struct ggml_hip_gv_minmax_plan_stats {
    bool    valid;
    int32_t n_seq;
    int32_t budget_B;
    int32_t active_slots;
    int32_t inactive_slots;
    int32_t optimal_T_chunks;
    int32_t max_chunks_per_slot;
    int64_t total_live_chunks;
    double  mean_chunks_all_slots;
    double  mean_chunks_active_slots;
    double  max_over_mean_all_slots;
    double  max_over_mean_active_slots;
};

static inline bool ggml_hip_gv_minmax_split_env_enabled(const char * env_val) {
    if (env_val == nullptr || env_val[0] == '\0') {
        return true; // default ON
    }
    return std::atoi(env_val) != 0;
}

static inline bool ggml_hip_gv_minmax_split_from_env() {
    return ggml_hip_gv_minmax_split_env_enabled(std::getenv("GGML_HIP_GV_MINMAX_SPLIT"));
}

// Exact uniform split-sizing baseline matching gv_run() in fattn-gqa-verify.cu.
GGML_GV_MINMAX_HD ggml_hip_gv_minmax_budget ggml_hip_gv_minmax_uniform_budget(
        const int32_t n_kv_padded,
        const int32_t n_head_kv,
        const int32_t n_seq,
        const int32_t nsm,
        const int32_t splits_env = 0,
        const int32_t chunk_size = GGML_HIP_GV_MINMAX_KC) {
    ggml_hip_gv_minmax_budget out = { 0, 1, 1, 1 };
    if (n_kv_padded <= 0 || n_head_kv <= 0 || n_seq <= 0 || chunk_size <= 0) {
        return out;
    }
    const int32_t n_chunks = (n_kv_padded + chunk_size - 1) / chunk_size;
    int32_t n_splits = splits_env;
    if (n_splits <= 0) {
        const int32_t base = n_head_kv * n_seq;
        n_splits = (2 * nsm + base - 1) / base;
        const int32_t kv_cap = n_kv_padded / 256 > 1 ? n_kv_padded / 256 : 1;
        if (n_splits > kv_cap) {
            n_splits = kv_cap;
        }
        if (n_splits > GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ) {
            n_splits = GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ;
        }
    }
    if (n_splits < 1) {
        n_splits = 1;
    }
    if (n_splits > n_chunks) {
        n_splits = n_chunks;
    }
    const int32_t chunks_per_split = (n_chunks + n_splits - 1) / n_splits;
    n_splits = (n_chunks + chunks_per_split - 1) / chunks_per_split;

    out.n_chunks                 = n_chunks;
    out.n_splits_uniform         = n_splits;
    out.chunks_per_split_uniform = chunks_per_split;
    out.total_budget_B           = n_splits * n_seq;
    return out;
}

// Binary search over a KPF-41 monotone row list [valid >= 0 ..., -1 ... -1] of length n_rows.
// Returns the exact live row count L_s in [0, n_rows].
GGML_GV_MINMAX_HD int32_t ggml_hip_gv_minmax_find_live_rows(
        const int32_t * __restrict__ rows_s,
        const int32_t n_rows) {
    int32_t lo = 0;
    int32_t hi = n_rows;
    while (lo < hi) {
        const int32_t mid = lo + ((hi - lo) >> 1);
        if (rows_s[mid] >= 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Deterministic exact integer min-max split planner over per-sequence live chunk counts.
//
// Minimizes max_{s: C_s > 0} ceil(C_s / k_s) subject to:
//   - k_s == 0 if C_s == 0, else 1 <= k_s <= min(C_s, max_splits_per_seq)
//   - sum_{s=0..n_seq-1} k_s <= budget_B
//
// After finding the exact optimal ceiling T* via binary search, any leftover budget
// (budget_B - sum ceil(C_s / T*)) is greedily assigned to the sequence with the highest
// current average load C_s / k_s (strictly reducing tail blocks without increasing T*).
// Within each sequence, C_s chunks are partitioned contiguously and evenly across k_s
// splits: the first (C_s % k_s) splits get (C_s / k_s + 1) chunks, the rest get (C_s / k_s).
//
// Returns the number of active slots assigned in [0, budget_B], or -1 on invalid inputs
// (e.g., budget_B < number of active sequences or n_seq out of range).
GGML_GV_MINMAX_HD int32_t ggml_hip_gv_minmax_plan_chunks(
        const int32_t * __restrict__ live_chunks,
        const int32_t n_seq,
        const int32_t budget_B,
        const int32_t max_splits_per_seq,
        int32_t * __restrict__ seq_splits_scratch,
        ggml_hip_gv_minmax_slot * __restrict__ slots,
        ggml_hip_gv_minmax_seq_span * __restrict__ seq_spans,
        int32_t * optimal_T_out = nullptr) {
    if (n_seq <= 0 || n_seq > GGML_HIP_GV_MINMAX_MAX_SEQ || budget_B <= 0 || max_splits_per_seq <= 0) {
        if (optimal_T_out != nullptr) {
            *optimal_T_out = 0;
        }
        return -1;
    }

    int32_t n_active = 0;
    int32_t max_C    = 0;
    for (int32_t s = 0; s < n_seq; ++s) {
        const int32_t c = live_chunks[s] > 0 ? live_chunks[s] : 0;
        seq_splits_scratch[s] = 0;
        if (c > 0) {
            n_active++;
            if (c > max_C) {
                max_C = c;
            }
        }
    }

    if (n_active == 0) {
        for (int32_t s = 0; s < n_seq; ++s) {
            seq_spans[s].slot_begin = 0;
            seq_spans[s].slot_count = 0;
        }
        for (int32_t b = 0; b < budget_B; ++b) {
            slots[b].seq       = -1;
            slots[b].c_begin   = 0;
            slots[b].c_end     = 0;
            slots[b].seq_split = 0;
        }
        if (optimal_T_out != nullptr) {
            *optimal_T_out = 0;
        }
        return 0;
    }

    if (budget_B < n_active) {
        if (optimal_T_out != nullptr) {
            *optimal_T_out = 0;
        }
        return -1;
    }

    // Binary search for minimal feasible ceiling T* in [1, max_C]
    int32_t lo = 1;
    int32_t hi = max_C;
    while (lo < hi) {
        const int32_t mid = lo + ((hi - lo) >> 1);
        int64_t need = 0;
        bool ok = true;
        for (int32_t s = 0; s < n_seq; ++s) {
            const int32_t c = live_chunks[s];
            if (c <= 0) {
                continue;
            }
            const int32_t k = (c + mid - 1) / mid;
            if (k > max_splits_per_seq) {
                ok = false;
                break;
            }
            need += k;
            if (need > budget_B) {
                ok = false;
                break;
            }
        }
        if (ok) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    const int32_t T_star = lo;

    int32_t used = 0;
    for (int32_t s = 0; s < n_seq; ++s) {
        const int32_t c = live_chunks[s];
        if (c > 0) {
            const int32_t k = (c + T_star - 1) / T_star;
            seq_splits_scratch[s] = k;
            used += k;
        }
    }

    // Deterministic greedy water-filling of any remaining budget slots to trim tail blocks
    int32_t rem = budget_B - used;
    while (rem > 0) {
        int32_t best_s = -1;
        int32_t best_c = 0;
        int32_t best_k = 1;
        for (int32_t s = 0; s < n_seq; ++s) {
            const int32_t c = live_chunks[s];
            const int32_t k = seq_splits_scratch[s];
            if (c <= 0 || k >= c || k >= max_splits_per_seq) {
                continue;
            }
            if (best_s < 0) {
                best_s = s;
                best_c = c;
                best_k = k;
            } else {
                const int64_t lhs = (int64_t) c * (int64_t) best_k;
                const int64_t rhs = (int64_t) best_c * (int64_t) k;
                if (lhs > rhs || (lhs == rhs && c > best_c)) {
                    best_s = s;
                    best_c = c;
                    best_k = k;
                }
            }
        }
        if (best_s < 0) {
            break;
        }
        seq_splits_scratch[best_s]++;
        used++;
        rem--;
    }

    // Emit contiguous per-sequence slot descriptors with balanced remainder chunking
    int32_t cursor = 0;
    for (int32_t s = 0; s < n_seq; ++s) {
        const int32_t c = live_chunks[s] > 0 ? live_chunks[s] : 0;
        const int32_t k = seq_splits_scratch[s];
        seq_spans[s].slot_begin = cursor;
        seq_spans[s].slot_count = k;
        if (k > 0) {
            const int32_t q = c / k;
            const int32_t r = c % k;
            int32_t c_pos = 0;
            for (int32_t j = 0; j < k; ++j) {
                const int32_t len = q + (j < r ? 1 : 0);
                slots[cursor].seq       = s;
                slots[cursor].c_begin   = c_pos;
                slots[cursor].c_end     = c_pos + len;
                slots[cursor].seq_split = j;
                c_pos += len;
                cursor++;
            }
        }
    }

    for (int32_t b = cursor; b < budget_B; ++b) {
        slots[b].seq       = -1;
        slots[b].c_begin   = 0;
        slots[b].c_end     = 0;
        slots[b].seq_split = 0;
    }

    if (optimal_T_out != nullptr) {
        *optimal_T_out = T_star;
    }
    return cursor;
}

// Host helper: build a min-max plan from per-sequence token lengths and compute balance metrics.
static inline ggml_hip_gv_minmax_plan_stats ggml_hip_gv_minmax_plan_from_lens(
        const int32_t * kv_lens_tokens,
        const int32_t n_seq,
        const int32_t budget_B,
        const int32_t max_splits_per_seq,
        ggml_hip_gv_minmax_slot * slots,
        ggml_hip_gv_minmax_seq_span * seq_spans,
        const int32_t chunk_size = GGML_HIP_GV_MINMAX_KC) {
    ggml_hip_gv_minmax_plan_stats st = {};
    st.valid    = false;
    st.n_seq    = n_seq;
    st.budget_B = budget_B;
    if (n_seq <= 0 || n_seq > GGML_HIP_GV_MINMAX_MAX_SEQ || budget_B <= 0 || chunk_size <= 0) {
        return st;
    }

    int32_t live_chunks[GGML_HIP_GV_MINMAX_MAX_SEQ];
    int32_t seq_splits[GGML_HIP_GV_MINMAX_MAX_SEQ];
    int64_t total_chunks = 0;
    for (int32_t s = 0; s < n_seq; ++s) {
        const int32_t len = kv_lens_tokens[s] > 0 ? kv_lens_tokens[s] : 0;
        live_chunks[s] = (len + chunk_size - 1) / chunk_size;
        total_chunks += live_chunks[s];
    }

    int32_t T_star = 0;
    const int32_t active = ggml_hip_gv_minmax_plan_chunks(
        live_chunks, n_seq, budget_B, max_splits_per_seq, seq_splits, slots, seq_spans, &T_star);
    if (active < 0) {
        return st;
    }

    int32_t max_c = 0;
    for (int32_t b = 0; b < active; ++b) {
        const int32_t len = slots[b].c_end - slots[b].c_begin;
        if (len > max_c) {
            max_c = len;
        }
    }

    st.valid                    = true;
    st.active_slots             = active;
    st.inactive_slots           = budget_B - active;
    st.optimal_T_chunks         = T_star;
    st.max_chunks_per_slot      = max_c;
    st.total_live_chunks        = total_chunks;
    st.mean_chunks_all_slots    = budget_B > 0 ? (double) total_chunks / (double) budget_B : 0.0;
    st.mean_chunks_active_slots = active > 0 ? (double) total_chunks / (double) active : 0.0;
    st.max_over_mean_all_slots  = st.mean_chunks_all_slots > 0.0 ? (double) max_c / st.mean_chunks_all_slots : 1.0;
    st.max_over_mean_active_slots = st.mean_chunks_active_slots > 0.0 ? (double) max_c / st.mean_chunks_active_slots : 1.0;
    return st;
}
