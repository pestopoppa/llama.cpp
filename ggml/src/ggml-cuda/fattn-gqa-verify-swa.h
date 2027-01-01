#pragma once

#include <stdint.h>
#include <stdbool.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define GV_SWA_HD __host__ __device__
#else
#define GV_SWA_HD
#endif

typedef struct {
    int k_start, active_len, start_chunk, end_chunk, active_chunks, n_splits, chunks_per_split;
} gv_swa_plan;

typedef struct {
    int c_beg, c_end;
} gv_swa_range;

static inline gv_swa_plan gv_swa_split_plan(int n_kv, int window_size, int chunk_size, int desired_splits, int max_splits) {
    gv_swa_plan p = {0, 0, 0, 0, 0, 0, 0};
    if (n_kv <= 0 || chunk_size <= 0 || max_splits <= 0) {
        return p;
    }
    p.k_start = window_size > 0 && window_size < n_kv ? n_kv - window_size : 0;
    p.active_len = n_kv - p.k_start;
    p.start_chunk = p.k_start / chunk_size;
    p.end_chunk = 1 + (n_kv - 1) / chunk_size;
    p.active_chunks = p.end_chunk - p.start_chunk;
    int count = desired_splits < 1 ? 1 : desired_splits;
    count = count > max_splits ? max_splits : count;
    p.chunks_per_split = 1 + (p.active_chunks - 1) / count;
    p.n_splits = 1 + (p.active_chunks - 1) / p.chunks_per_split;
    return p;
}

GV_SWA_HD static inline gv_swa_range gv_swa_split_range(gv_swa_plan p, int split) {
    gv_swa_range r = {p.end_chunk, p.end_chunk};
    if (split >= 0 && split < p.n_splits) {
        r.c_beg = p.start_chunk + split * p.chunks_per_split;
        if (p.chunks_per_split < p.end_chunk - r.c_beg) {
            r.c_end = r.c_beg + p.chunks_per_split;
        }
    }
    return r;
}

GV_SWA_HD static inline int gv_swa_draft_left_bound(int prefix_len, int q_idx, int window_size) {
    if (window_size <= 0) {
        return 0;
    }
    const int left = prefix_len + q_idx - window_size + 1;
    return left > 0 ? left : 0;
}

static inline bool gv_swa_can_handle(int n_head_q, int n_head_kv, int draft_len, int head_dim, int lds_bytes,
        int max_lds_bytes
#ifdef __cplusplus
        = 65536, int arch = 0x90a, bool fp8_mfma = false
#else
        , int arch, bool fp8_mfma
#endif
        ) {
    if (arch != 0x90a || fp8_mfma || n_head_kv <= 0 || n_head_q <= 0 || n_head_q % n_head_kv ||
        draft_len < 1 || draft_len > 16 || head_dim != 256 || lds_bytes < 0 ||
        lds_bytes > 65536 || lds_bytes > max_lds_bytes) {
        return false;
    }
    const int64_t rows = (int64_t) (n_head_q / n_head_kv) * draft_len;
    return rows >= 16 && rows <= 128 && (rows & (rows - 1)) == 0;
}

#undef GV_SWA_HD
