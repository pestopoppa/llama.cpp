// SPDX-License-Identifier: Apache-2.0
// GGUFlash CPU verification primitives (header-only, no ggml deps):
//  1. fixed-K fixed-order dot / matvec / split-K attention, bit-identical for any verify width M
//  2. tape-and-fold GDN rollback (anchor + compact tape + deterministic fmaf fold) vs full-snapshot rollback
//  3. (seed, position, stream)-keyed stateless RNG + deterministic top-k/top-p/temperature sampler
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

namespace gguflash {

// ---------------------------------------------------------------- 1. fixed-order reductions
constexpr int FO_LANES = 8;   // fixed lane count, independent of M
constexpr int FO_CHUNK = 16;  // fixed split-K chunk (positions) for attention, independent of M

// K-strided 8-lane fmaf accumulation, fixed pairwise tree combine, scalar tail in order.
inline float dot_fixed(const float * a, const float * b, int K) {
    float acc[FO_LANES] = {0, 0, 0, 0, 0, 0, 0, 0};
    int k = 0;
    for (; k + FO_LANES <= K; k += FO_LANES) {
        for (int l = 0; l < FO_LANES; ++l) { acc[l] = std::fmaf(a[k + l], b[k + l], acc[l]); }
    }
    float r = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; k < K; ++k) { r = std::fmaf(a[k], b[k], r); }
    return r;
}

// Naive width-dependent reduction: lane count follows M (contrast path; NOT invariant).
inline float dot_naive(const float * a, const float * b, int K, int M) {
    const int lanes = std::max(1, M);
    std::vector<float> acc(lanes, 0.0f);
    for (int k = 0; k < K; ++k) { acc[k % lanes] += a[k] * b[k]; }
    float r = 0.0f;
    for (int l = 0; l < lanes; ++l) { r += acc[l]; }
    return r;
}

// Batched matvec: W[N,K] x X[M,K] -> Y[M,N]. Loop order over M is free (tiled by 4),
// per-output reduction order is always dot_fixed => result independent of M.
inline void matvec_fixed(const float * W, const float * X, float * Y, int N, int K, int M) {
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int m1 = std::min(M, m0 + 4);
        for (int n = 0; n < N; ++n) {
            for (int m = m0; m < m1; ++m) { Y[(size_t) m * N + n] = dot_fixed(W + (size_t) n * K, X + (size_t) m * K, K); }
        }
    }
}
inline void matvec_naive(const float * W, const float * X, float * Y, int N, int K, int M) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) { Y[(size_t) m * N + n] = dot_naive(W + (size_t) n * K, X + (size_t) m * K, K, M); }
    }
}

// Split-K attention for one query over nkv keys: fixed FO_CHUNK-position chunks, each chunk has its own
// (max, sum, acc[dv]); chunks merged left-to-right. scale applied to scores. Independent of M.
// mode_naive_M > 0 switches the chunk size to ceil(nkv/M) (width-dependent contrast).
inline void attn_one_query(const float * q, const float * Kc, const float * Vc, int nkv, int dk, int dv,
                           float scale, float * out, int naive_M = 0) {
    const int chunk = naive_M > 0 ? std::max(1, (nkv + naive_M - 1) / naive_M) : FO_CHUNK;
    float gm = -INFINITY, gs = 0.0f;
    std::vector<float> gacc(dv, 0.0f), cacc(dv), sc(chunk);
    for (int c0 = 0; c0 < nkv; c0 += chunk) {
        const int c1 = std::min(nkv, c0 + chunk);
        float cm = -INFINITY;
        for (int j = c0; j < c1; ++j) {
            sc[j - c0] = (naive_M > 0 ? dot_naive(q, Kc + (size_t) j * dk, dk, naive_M)
                                      : dot_fixed(q, Kc + (size_t) j * dk, dk)) * scale;
            cm = std::max(cm, sc[j - c0]);
        }
        float cs = 0.0f;
        std::fill(cacc.begin(), cacc.end(), 0.0f);
        for (int j = c0; j < c1; ++j) {
            const float p = std::exp(sc[j - c0] - cm);
            cs += p;
            for (int d = 0; d < dv; ++d) { cacc[d] = std::fmaf(p, Vc[(size_t) j * dv + d], cacc[d]); }
        }
        const float nm = std::max(gm, cm);
        const float a = std::isinf(gm) ? 0.0f : std::exp(gm - nm), b = std::exp(cm - nm);
        gs = gs * a + cs * b;
        for (int d = 0; d < dv; ++d) { gacc[d] = std::fmaf(cacc[d], b, gacc[d] * a); }
        gm = nm;
    }
    for (int d = 0; d < dv; ++d) { out[d] = gacc[d] / gs; }
}

// Verify M queries (positions n_past..n_past+M-1, causal). Query i sees n_past+i+1 keys.
inline void attn_verify(const float * Q, const float * Kc, const float * Vc, int n_past, int M, int dk, int dv,
                        float * out, bool naive = false) {
    const float scale = 1.0f / std::sqrt((float) dk);
    for (int i = 0; i < M; ++i) {
        attn_one_query(Q + (size_t) i * dk, Kc, Vc, n_past + i + 1, dk, dv, scale, out + (size_t) i * dv, naive ? M : 0);
    }
}

// ---------------------------------------------------------------- 2. GDN tape-and-fold
struct GdnDims { int n_heads, dk, dv, d_inner, d_conv; };

struct GdnState {
    GdnDims d{};
    std::vector<float> conv;  // [d_inner][d_conv-1]
    std::vector<float> S;     // [n_heads][dv][dk]
    void init(const GdnDims & dd) { d = dd; conv.assign((size_t) dd.d_inner * (dd.d_conv - 1), 0.0f); S.assign((size_t) dd.n_heads * dd.dv * dd.dk, 0.0f); }
    size_t bytes() const { return (conv.size() + S.size()) * sizeof(float); }
    bool bit_equal(const GdnState & o) const {
        return conv.size() == o.conv.size() && S.size() == o.S.size() &&
               !std::memcmp(conv.data(), o.conv.data(), conv.size() * 4) && !std::memcmp(S.data(), o.S.data(), S.size() * 4);
    }
};

// One speculative row's recurrent inputs. k:[H][dk] v:[H][dv] g,beta:[H]; conv_in:[d_inner]
struct GdnRow { std::vector<float> conv_in, k, v, g, beta; };

// One step: shift conv state, then S_t = g*S + beta*(v - g*S k) k^T  (all fmaf, fixed order)
inline void gdn_step(GdnState & st, const GdnRow & r) {
    const GdnDims & d = st.d;
    const int cw = d.d_conv - 1;
    for (int c = 0; c < d.d_inner; ++c) {
        float * s = st.conv.data() + (size_t) c * cw;
        for (int j = 0; j + 1 < cw; ++j) { s[j] = s[j + 1]; }
        if (cw > 0) { s[cw - 1] = r.conv_in[c]; }
    }
    for (int h = 0; h < d.n_heads; ++h) {
        const float g = r.g[h], beta = r.beta[h];
        const float * k = r.k.data() + (size_t) h * d.dk;
        const float * v = r.v.data() + (size_t) h * d.dv;
        float * S = st.S.data() + (size_t) h * d.dv * d.dk;
        for (int i = 0; i < d.dv; ++i) {
            float * Si = S + (size_t) i * d.dk;
            float sk = 0.0f;
            for (int j = 0; j < d.dk; ++j) { sk = std::fmaf(Si[j], k[j], sk); }
            const float delta = beta * std::fmaf(-g, sk, v[i]);  // beta*(v - g*S k)
            for (int j = 0; j < d.dk; ++j) { Si[j] = std::fmaf(delta, k[j], g * Si[j]); }
        }
    }
}

// Baseline: per-position snapshot slots. slot[0]=anchor, slot[i]=state after i rows. Rollback = copy slot[a].
struct SnapshotRollback {
    std::vector<GdnState> slots;
    void run(const GdnState & anchor, const std::vector<GdnRow> & rows) {
        slots.assign(1, anchor);
        GdnState cur = anchor;
        for (const auto & r : rows) { gdn_step(cur, r); slots.push_back(cur); }
    }
    void rollback(GdnState & out, int a) const { out = slots[a]; }
    size_t bytes() const { size_t b = 0; for (auto & s : slots) { b += s.bytes(); } return b; }
};

// Tape-and-fold: single anchor + tape of rows. Fold replays rows 0..a-1 on the anchor.
struct TapeFold {
    GdnState anchor;
    std::vector<GdnRow> tape;
    void begin(const GdnState & st) { anchor = st; tape.clear(); }
    void log(const GdnRow & r) { tape.push_back(r); }
    void fold(GdnState & out, int a) const {
        out = anchor;
        for (int i = 0; i < a; ++i) { gdn_step(out, tape[i]); }
    }
    static size_t row_bytes(const GdnDims & d) { return ((size_t) d.d_inner + (size_t) d.n_heads * (d.dk + d.dv + 2)) * 4; }
    size_t bytes() const { return anchor.bytes() + tape.size() * row_bytes(anchor.d); }
};

struct FootprintReport { size_t snapshot_one, snapshot_multi, anchor, tape, tapefold_total; };
inline FootprintReport footprint(const GdnDims & d, int n_layers, int W) {
    FootprintReport f{};
    const size_t per_layer = ((size_t) d.d_inner * (d.d_conv - 1) + (size_t) d.n_heads * d.dv * d.dk) * 4;
    f.snapshot_one   = per_layer * n_layers;
    f.snapshot_multi = f.snapshot_one * W;       // W per-position slots
    f.anchor         = f.snapshot_one;
    f.tape           = TapeFold::row_bytes(d) * (size_t) n_layers * W;
    f.tapefold_total = f.anchor + f.tape;
    return f;
}

// ---------------------------------------------------------------- 3. stateless keyed RNG + sampler
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
inline uint64_t keyed_hash(uint64_t seed, uint64_t pos, uint64_t stream) {
    return splitmix64(splitmix64(splitmix64(seed) ^ pos) ^ (stream * 0xD6E8FEB86659FD93ULL));
}
inline double keyed_uniform(uint64_t seed, uint64_t pos, uint64_t stream) {  // [0,1)
    return (double) (keyed_hash(seed, pos, stream) >> 11) * (1.0 / 9007199254740992.0);
}

// temperature -> top-k -> top-p -> inverse-CDF with keyed uniform. Pure function of (logits,params,seed,pos).
inline int sample_keyed(const float * logits, int n, float temp, int top_k, float top_p, uint64_t seed, uint64_t pos, uint64_t stream = 0) {
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) { idx[i] = i; }
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    if (temp <= 0.0f) { return idx[0]; }
    int kk = (top_k > 0 && top_k < n) ? top_k : n;
    std::vector<double> p(kk);
    double mx = logits[idx[0]] / temp, sum = 0.0;
    for (int i = 0; i < kk; ++i) { p[i] = std::exp((double) logits[idx[i]] / temp - mx); sum += p[i]; }
    int keep = kk;
    double cum = 0.0;
    for (int i = 0; i < kk; ++i) { cum += p[i] / sum; if (cum >= top_p) { keep = i + 1; break; } }
    double tot = 0.0;
    for (int i = 0; i < keep; ++i) { tot += p[i]; }
    const double u = keyed_uniform(seed, pos, stream) * tot;
    double c = 0.0;
    for (int i = 0; i < keep; ++i) { c += p[i]; if (u < c) { return idx[i]; } }
    return idx[keep - 1];
}

} // namespace gguflash
