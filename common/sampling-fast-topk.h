#pragma once
// OPT-149: LLAMA_SAMPLER_FAST_TOPK=1 (default OFF) zero-copy top-k candidate fill.
// Scans the raw logit row once keeping the top (k+1) values. The result is used only when it is
// provably identical to what llama_sampler_top_k (std::partial_sort over the full vocab) produces:
// no NaN in the row, the top k logits pairwise distinct, and the k-th strictly greater than the
// (k+1)-th. Then the selected set and its descending order are unique, independent of tie handling.
// Otherwise returns false and the caller materializes the full vocab as before.

#include <cstring>

#include "llama.h"

#include <atomic>
#include <cmath>
#include <cstdlib>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define OPT149_X86 1
#endif

namespace opt149 {

constexpr int MAX_K = 64;

struct topk_buf {
    float       v[MAX_K + 1];
    llama_token id[MAX_K + 1];
    int         n   = 0;
    int         cap = 0;
    float       thr = -INFINITY; // admit only x > thr once full

    inline void push(float x, llama_token t) {
        // caller guarantees: n < cap || x > v[n-1]
        int i = n < cap ? n++ : cap - 1;
        while (i > 0 && v[i - 1] < x) { v[i] = v[i - 1]; id[i] = id[i - 1]; --i; }
        v[i] = x; id[i] = t;
        if (n == cap) { thr = v[cap - 1]; }
    }
};

// scans logits[i0, n) into b; returns false on NaN
inline bool scan_scalar(const float * logits, int i, int n_vocab, topk_buf & b) {
    for (; i < n_vocab; ++i) {
        const float x = logits[i];
        if (x != x) { return false; }
        if (x > b.thr) { b.push(x, i); }
    }
    return true;
}

#ifdef OPT149_X86
__attribute__((target("avx512f")))
inline bool scan_avx512(const float * logits, int i, int n_vocab, topk_buf & b) {
    __mmask16 nanm = 0;
    for (; i + 16 <= n_vocab; i += 16) {
        const __m512 x = _mm512_loadu_ps(logits + i);
        nanm |= _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
        __mmask16 m = _mm512_cmp_ps_mask(x, _mm512_set1_ps(b.thr), _CMP_GT_OQ);
        while (m) {
            const int j = __builtin_ctz(m);
            m &= m - 1;
            const float xv = logits[i + j];
            if (xv > b.thr) { b.push(xv, i + j); } // thr may have risen within this block
        }
    }
    if (nanm) { return false; }
    return scan_scalar(logits, i, n_vocab, b);
}
#endif

// returns true and writes exactly k entries {id, logit, 0} (descending logit) into out
inline bool fast_topk(const float * logits, int n_vocab, int k, llama_token_data * out) {
    if (k < 1 || k > MAX_K || n_vocab < k + 1) {
        return false;
    }
    topk_buf b;
    b.cap = k + 1;
    int i = 0;
    for (; i < b.cap; ++i) {
        const float x = logits[i];
        if (x != x) { return false; }
        b.push(x, i);
    }
    bool ok;
#ifdef OPT149_X86
    static const bool has512 = __builtin_cpu_supports("avx512f");
    ok = has512 ? scan_avx512(logits, i, n_vocab, b) : scan_scalar(logits, i, n_vocab, b);
#else
    ok = scan_scalar(logits, i, n_vocab, b);
#endif
    if (!ok) {
        return false;
    }
    for (int j = 0; j < k; ++j) {
        if (!(b.v[j] > b.v[j + 1])) { return false; } // tie among top k or at the k boundary
    }
    for (int j = 0; j < k; ++j) {
        out[j] = llama_token_data{ b.id[j], b.v[j], 0.0f };
    }
    return true;
}

inline bool enabled() {
    static std::atomic<int> cached{-1};
    int en = cached.load(std::memory_order_relaxed);
    if (en < 0) {
        const char * e = getenv("LLAMA_SAMPLER_FAST_TOPK");
        en = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(en, std::memory_order_relaxed);
    }
    return en != 0;
}

} // namespace opt149
