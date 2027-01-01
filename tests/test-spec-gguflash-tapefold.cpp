// SPDX-License-Identifier: Apache-2.0
// SPEC-GGUFLASH-TAPEFOLD-AND-INVARIANCE-1: fixed-order width invariance, GDN tape-and-fold rollback, keyed RNG parity.
#include "gguflash-tapefold.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <random>

using namespace gguflash;
static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static std::vector<float> rnd(size_t n, uint64_t seed, float lo = -1, float hi = 1) {
    std::mt19937_64 g(seed); std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n); for (auto & x : v) { x = u(g); } return v;
}

static void test_invariance() {
    const int N = 37, K = 203, M = 16;  // K not multiple of lanes -> tail path
    auto W = rnd((size_t) N * K, 1), X = rnd((size_t) M * K, 2);
    for (auto & x : X) { x *= 100.0f; }
    std::vector<float> ref((size_t) M * N), y((size_t) M * N), yn((size_t) M * N), yn1((size_t) M * N);
    for (int m = 0; m < M; ++m) { matvec_fixed(W.data(), X.data() + (size_t) m * K, ref.data() + (size_t) m * N, N, K, 1); }
    int bad = 0, naive_diff = 0;
    for (int w = 1; w <= M; ++w) {
        matvec_fixed(W.data(), X.data(), y.data(), N, K, w);
        bad += std::memcmp(y.data(), ref.data(), (size_t) w * N * 4) != 0;
        matvec_naive(W.data(), X.data(), yn.data(), N, K, w);
        for (int m = 0; m < w; ++m) { matvec_naive(W.data(), X.data() + (size_t) m * K, yn1.data() + (size_t) m * N, N, K, 1); }
        naive_diff += std::memcmp(yn.data(), yn1.data(), (size_t) w * N * 4) != 0;
    }
    printf("matvec: widths 1..16 memcmp!=0 count=%d (0 ULP); naive cross-width reordering differs at %d/16 widths\n", bad, naive_diff);
    CHECK(bad == 0); CHECK(naive_diff > 0);

    // split-K attention verify
    const int dk = 64, dv = 48, npast = 100;
    auto Kc = rnd((size_t) (npast + M) * dk, 3, -2, 2), Vc = rnd((size_t) (npast + M) * dv, 4), Q = rnd((size_t) M * dk, 5, -2, 2);
    std::vector<float> aref((size_t) M * dv), a((size_t) M * dv), an((size_t) M * dv), an1((size_t) M * dv);
    for (int m = 0; m < M; ++m) {  // serial: width-1 verify at position npast+m
        attn_verify(Q.data() + (size_t) m * dk, Kc.data(), Vc.data(), npast + m, 1, dk, dv, aref.data() + (size_t) m * dv);
    }
    int abad = 0, andiff = 0;
    for (int w = 1; w <= M; ++w) {
        attn_verify(Q.data(), Kc.data(), Vc.data(), npast, w, dk, dv, a.data());
        abad += std::memcmp(a.data(), aref.data(), (size_t) w * dv * 4) != 0;
        attn_verify(Q.data(), Kc.data(), Vc.data(), npast, w, dk, dv, an.data(), true);
        for (int m = 0; m < w; ++m) { attn_verify(Q.data() + (size_t) m * dk, Kc.data(), Vc.data(), npast + m, 1, dk, dv, an1.data() + (size_t) m * dv, true); }
        andiff += std::memcmp(an.data(), an1.data(), (size_t) w * dv * 4) != 0;
    }
    printf("attn split-K: widths 1..16 memcmp!=0 count=%d (0 ULP); naive differs at %d/16 widths\n", abad, andiff);
    CHECK(abad == 0); CHECK(andiff > 0);
}

static GdnRow make_row(const GdnDims & d, uint64_t seed, int mode) {
    GdnRow r;
    r.conv_in = rnd(d.d_inner, seed * 5 + 1);
    r.k = rnd((size_t) d.n_heads * d.dk, seed * 5 + 2, -0.3f, 0.3f);
    r.v = rnd((size_t) d.n_heads * d.dv, seed * 5 + 3);
    r.g.resize(d.n_heads); r.beta.resize(d.n_heads);
    auto gb = rnd(2 * d.n_heads, seed * 5 + 4, 0, 1);
    for (int h = 0; h < d.n_heads; ++h) {
        float g = gb[h], b = gb[d.n_heads + h];
        if (mode == 1) { g = (h & 1) ? 1e-30f : 0.0f; b = (h & 2) ? 1.0f : 0.0f; }          // extreme decay/beta
        if (mode == 2) { g = (h & 1) ? 1.0f : 0.999999f; b = (h & 1) ? 1e-30f : 1.0f; }
        r.g[h] = g; r.beta[h] = b;
    }
    return r;
}

static void test_tapefold() {
    const GdnDims d{4, 16, 16, 24, 4};
    int cases = 0, bad = 0, nan = 0;
    for (int mode = 0; mode < 3; ++mode) {
        for (int seq = 0; seq < 4; ++seq) {
            GdnState anchor; anchor.init(d);
            auto s0 = rnd(anchor.S.size(), 100 + seq), c0 = rnd(anchor.conv.size(), 200 + seq);
            anchor.S = s0; anchor.conv = c0;
            const int W = 16;
            std::vector<GdnRow> rows;
            for (int i = 0; i < W; ++i) { rows.push_back(make_row(d, mode * 1000 + seq * 100 + i, mode)); }
            SnapshotRollback snap; snap.run(anchor, rows);
            TapeFold tf; tf.begin(anchor); for (auto & r : rows) { tf.log(r); }
            for (int a = 0; a <= W; ++a) {
                GdnState x, y, serial = anchor;
                for (int i = 0; i < a; ++i) { gdn_step(serial, rows[i]); }  // exact serial replay
                snap.rollback(x, a); tf.fold(y, a);
                ++cases;
                bad += !(y.bit_equal(serial)) + !(x.bit_equal(y));
                for (float f : y.S) { nan += !std::isfinite(f); }
            }
        }
    }
    printf("tape-and-fold GDN: %d cases (3 regimes x 4 seqs x accept 0..16) mismatches=%d (0 ULP) non-finite=%d\n", cases, bad, nan);
    CHECK(bad == 0); CHECK(nan == 0);

    const GdnDims q{32, 128, 128, 12288, 4};  // Qwen4-35B-A3B GDN: 30 layers, 32 heads, dk=dv=128, conv channels 2*4096+4096
    auto f = footprint(q, 30, 16);
    const double MiB = 1048576.0;
    printf("Qwen4-35B-A3B (30L,H=32,dk=dv=128,W=16): full snapshot=%.2f MiB (S %.2f + conv %.2f); 16-slot snapshots=%.1f MiB; "
           "anchor=%.2f MiB + tape=%.2f MiB (%.1f KiB/row/layer) = %.1f MiB; saved=%.1f MiB (%.1fx)\n",
           f.snapshot_one / MiB, 30.0 * 32 * 128 * 128 * 4 / MiB, 30.0 * 12288 * 3 * 4 / MiB, f.snapshot_multi / MiB, f.anchor / MiB,
           f.tape / MiB, TapeFold::row_bytes(q) / 1024.0, f.tapefold_total / MiB, (f.snapshot_multi - f.tapefold_total) / MiB,
           (double) f.snapshot_multi / f.tapefold_total);
    CHECK(f.tapefold_total < f.snapshot_multi);
}

// toy target: logits at pos depend on (prev token, pos) through the fixed-order batched matvec
static const int V = 200, KD = 67;
static std::vector<float> g_W;
static void hidden(int prev, int pos, float * h) {
    for (int k = 0; k < KD; ++k) { h[k] = (float) (keyed_uniform(77, (uint64_t) prev * 131 + pos, k) * 2.0 - 1.0) * 3.0f; }
}
static void target_logits(const std::vector<int> & prevs, int pos0, int M, std::vector<float> & out) {
    std::vector<float> H((size_t) M * KD); out.assign((size_t) M * V, 0);
    for (int i = 0; i < M; ++i) { hidden(prevs[i], pos0 + i, H.data() + (size_t) i * KD); }
    matvec_fixed(g_W.data(), H.data(), out.data(), V, KD, M);
}
static const float TEMP = 0.8f, TOPP = 0.95f; static const int TOPK = 40;

static std::vector<int> run_spec(uint64_t seed, int M, int accept_pat, int ntok) {
    // serial oracle for drafting (M=1 path)
    std::vector<int> oracle; int prev = 1; std::vector<float> lg;
    for (int p = 0; p < ntok + 40; ++p) { target_logits({prev}, p, 1, lg); prev = sample_keyed(lg.data(), V, TEMP, TOPK, TOPP, seed, p); oracle.push_back(prev); }
    std::vector<int> out; int last = 1;
    while ((int) out.size() < ntok) {
        const int p0 = (int) out.size();
        const int a_target = std::min(accept_pat, M);
        std::vector<int> draft(M), prevs(M);
        for (int i = 0; i < M; ++i) { draft[i] = i < a_target ? oracle[p0 + i] : (oracle[p0 + i] + 1) % V; }
        prevs[0] = last; for (int i = 1; i < M; ++i) { prevs[i] = draft[i - 1]; }
        target_logits(prevs, p0, M, lg);
        int acc = 0;
        for (int i = 0; i < M; ++i) {
            int s = sample_keyed(lg.data() + (size_t) i * V, V, TEMP, TOPK, TOPP, seed, p0 + i);
            out.push_back(s);
            if (s != draft[i]) { break; }   // reject: emit target sample, roll back the rest
            ++acc;
            if (acc == M) { /* all accepted */ }
        }
        last = out.back();
    }
    out.resize(ntok);
    return out;
}

static void test_rng() {
    g_W = rnd((size_t) V * KD, 9);
    CHECK(keyed_hash(1, 2, 3) == keyed_hash(1, 2, 3)); CHECK(keyed_hash(1, 2, 3) != keyed_hash(1, 3, 2));
    const int pats[] = {0, 1, 3, 7, 16}; const int ntok = 96;
    int total = 0, match = 0;
    for (uint64_t seed : {11ULL, 2024ULL, 0xDEADBEEFULL}) {
        auto serial = run_spec(seed, 1, 0, ntok);
        for (int M = 1; M <= 16; ++M) {
            for (int a : pats) { auto s = run_spec(seed, M, a, ntok); ++total; match += (s == serial); }
        }
    }
    printf("keyed RNG sampling parity: %d/%d (seeds x widths 1..16 x accept {0,1,3,7,16}) token-sequences exact vs serial M=1\n", match, total);
    CHECK(match == total);
}

static void bench(int nthreads) {
    const GdnDims d{32, 128, 128, 12288, 4};
    GdnState anchor; anchor.init(d); anchor.S = rnd(anchor.S.size(), 1, -1, 1);
    std::vector<GdnRow> rows; for (int i = 0; i < 16; ++i) { rows.push_back(make_row(d, i, 0)); }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int t = 0; t < nthreads; ++t) th.emplace_back([&] { SnapshotRollback s; s.run(anchor, rows); GdnState o; s.rollback(o, 7); });
    for (auto & t : th) t.join();
    auto t1 = std::chrono::steady_clock::now();
    th.clear();
    for (int t = 0; t < nthreads; ++t) th.emplace_back([&] { TapeFold f; f.begin(anchor); for (auto & r : rows) f.log(r); GdnState o; f.fold(o, 7); });
    for (auto & t : th) t.join();
    auto t2 = std::chrono::steady_clock::now();
    printf("bench %dt (1 layer, W=16, accept 7): snapshot %.1f ms, tapefold %.1f ms\n", nthreads,
           std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count());
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) { if (!strcmp(argv[i], "--bench-48t")) { bench(48); return 0; } }
    test_invariance(); test_tapefold(); test_rng();
    printf(n_fail ? "FAILED (%d)\n" : "ALL PASS\n", n_fail);
    return n_fail ? 1 : 0;
}
