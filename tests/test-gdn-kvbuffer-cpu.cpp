// [GDN-KVBUFFER-VERIFY-AND-FOLD-1] unit test + Zen 5 microbenchmark for the host factor-buffer engine
// (src/llama-gdn-kvbuffer.{h,cpp}).
//
//   parity    : KVBuffer verify/accept/fold vs dense FP32 S (ggml gated_delta_net op order), 1024 accepted steps,
//               m in {4, 8, 16, 22, 32}, max |o| and |S| drift <= 1e-5
//   rollback  : W = 8, every accepted length j = 0..8 vs the unspeculated prefix (<= 1e-6) and vs dense (<= 1e-5)
//   isolation : np in {1, 4, 8}, interleaved verify/accept/fold, 0 changed bytes in untouched slots
//   save/load : byte-exact roundtrip mid-buffer + bit-exact continuation, also into a fresh engine
//   bench     : W = 4 / 8 verify latency, deferred fold (full flush) p50/p99, pool bytes vs full snapshots
//
// usage: test-gdn-kvbuffer-cpu [--no-bench] [--bench-iters N]

#include "llama-gdn-kvbuffer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using dims_t = llama_gdn_kvbuffer_dims;
using tok_t  = llama_gdn_kvbuffer_tok;

static int g_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { ++g_fail; std::printf("  FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// ---------------------------------------------------------------------------------------------------------------
// dense FP32 reference, same layout and op order as ggml_compute_forward_gated_delta_net (non-KDA):
//   S *= exp(g); delta_c = (v_c - S[c].k) * beta; S[c] += delta_c k; o_c = scale * S[c].q
// ---------------------------------------------------------------------------------------------------------------
struct dense_ref {
    dims_t d;
    std::vector<float> S; // [H_v][dv][dk]
    explicit dense_ref(const dims_t & dd) : d(dd), S(dd.state_floats(), 0.0f) {}

    void step(const tok_t & t, float * o) {
        const float sc = d.sc();
        for (int h = 0; h < d.H_v; ++h) {
            const int hk = h % d.H_k;
            float * s = &S[(size_t) h * d.dv * d.dk];
            const float * k = t.k + (size_t) hk * d.dk;
            const float * q = t.q + (size_t) hk * d.dk;
            const float * v = t.v + (size_t) h * d.dv;
            const float a = std::exp(t.g[h]), b = t.beta[h];
            for (size_t x = 0; x < (size_t) d.dv * d.dk; ++x) s[x] *= a;
            for (int c = 0; c < d.dv; ++c) {
                float * row = s + (size_t) c * d.dk;
                float sum = 0.0f;
                for (int i = 0; i < d.dk; ++i) sum += row[i] * k[i];
                const float delta = (v[c] - sum) * b;
                for (int i = 0; i < d.dk; ++i) row[i] += delta * k[i];
            }
            float * oh = o + (size_t) h * d.dv;
            for (int c = 0; c < d.dv; ++c) {
                const float * row = s + (size_t) c * d.dk;
                float sum = 0.0f;
                for (int i = 0; i < d.dk; ++i) sum += row[i] * q[i];
                oh[c] = sum * sc;
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------
// token generator: L2-normalized q/k per head (as qwen35 does before the op), v ~ U(-1,1),
// beta = sigmoid(N(0,1)), g = log alpha ~ U(-0.3, -0.001)
// ---------------------------------------------------------------------------------------------------------------
struct tok_buf {
    std::vector<float> q, k, v, g, beta;
    tok_t view() const { return { q.data(), k.data(), v.data(), g.data(), beta.data() }; }
};

static tok_buf make_tok(const dims_t & d, std::mt19937 & rng) {
    std::normal_distribution<float>       nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> uv(-1.0f, 1.0f), ug(-0.3f, -0.001f);
    tok_buf t;
    t.q.resize((size_t) d.H_k * d.dk);
    t.k.resize((size_t) d.H_k * d.dk);
    t.v.resize((size_t) d.H_v * d.dv);
    t.g.resize(d.H_v);
    t.beta.resize(d.H_v);
    for (auto * vec : { &t.q, &t.k }) {
        for (int hk = 0; hk < d.H_k; ++hk) {
            float * x = vec->data() + (size_t) hk * d.dk;
            double n2 = 0.0;
            for (int i = 0; i < d.dk; ++i) { x[i] = nd(rng); n2 += (double) x[i] * x[i]; }
            const float inv = (float) (1.0 / std::sqrt(n2 + 1e-6));
            for (int i = 0; i < d.dk; ++i) x[i] *= inv;
        }
    }
    for (auto & x : t.v) x = uv(rng);
    for (auto & x : t.g) x = ug(rng);
    for (auto & x : t.beta) x = 1.0f / (1.0f + std::exp(-nd(rng)));
    return t;
}

static std::vector<tok_buf> make_toks(const dims_t & d, std::mt19937 & rng, int n) {
    std::vector<tok_buf> r;
    for (int i = 0; i < n; ++i) r.push_back(make_tok(d, rng));
    return r;
}
static std::vector<tok_t> views(const std::vector<tok_buf> & b) {
    std::vector<tok_t> r;
    for (const auto & x : b) r.push_back(x.view());
    return r;
}

static float max_abs_diff(const float * a, const float * b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

static std::vector<float> materialized(const llama_gdn_kvbuffer & e, int s) {
    std::vector<float> out(e.dims().state_floats());
    e.materialize(s, out.data());
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// 1. parity vs dense over 1024 accepted steps
// ---------------------------------------------------------------------------------------------------------------
static void test_parity(const dims_t & base_d, int n_steps, const char * tag) {
    std::printf("[parity %s] H_k=%d H_v=%d d_k=%d d_v=%d W=%d, %d accepted steps\n", tag, base_d.H_k, base_d.H_v, base_d.dk, base_d.dv, base_d.W, n_steps);
    for (int m : { 4, 8, 16, 22, 32 }) {
        dims_t d = base_d;
        d.m = m;
        llama_gdn_kvbuffer e(d, 1);
        dense_ref ref(d);
        std::mt19937 rng(1234 + m);
        std::uniform_int_distribution<int> un(1, d.W);
        std::vector<float> o((size_t) d.W * d.H_v * d.dv), oref((size_t) d.H_v * d.dv);
        float err_o = 0.0f, err_s = 0.0f;
        int done = 0, rounds = 0;
        while (done < n_steps) {
            const int n = std::min(un(rng), d.W);
            auto toks = make_toks(d, rng, n);
            auto tv   = views(toks);
            e.verify(0, tv.data(), n, o.data());
            int a = std::uniform_int_distribution<int>(0, n)(rng);
            a = std::min(a, n_steps - done);
            for (int t = 0; t < a; ++t) {
                ref.step(tv[t], oref.data());
                err_o = std::max(err_o, max_abs_diff(&o[(size_t) t * d.H_v * d.dv], oref.data(), oref.size()));
            }
            e.accept(0, a);
            e.maybe_fold(0);
            done += a;
            if (++rounds % 16 == 0) {
                err_s = std::max(err_s, max_abs_diff(materialized(e, 0).data(), ref.S.data(), ref.S.size()));
            }
        }
        err_s = std::max(err_s, max_abs_diff(materialized(e, 0).data(), ref.S.data(), ref.S.size()));
        e.fold(0);
        err_s = std::max(err_s, max_abs_diff(e.base(0), ref.S.data(), ref.S.size()));
        const bool ok = err_o <= 1e-5f && err_s <= 1e-5f;
        std::printf("  m=%2d: rounds=%4d folds=%3llu max|o-o_dense|=%.3e max|S-S_dense|=%.3e %s\n", m, rounds,
                (unsigned long long) e.n_folds, err_o, err_s, ok ? "OK" : "FAIL");
        CHECK(ok, "parity m=%d", m);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 2. accepted-length rollback for every j = 0..W at W = 8
// ---------------------------------------------------------------------------------------------------------------
static void test_rollback(dims_t d) {
    d.W = 8;
    d.m = 16;
    std::printf("[rollback] W=%d m=%d, committed prefix len=5, every j=0..%d\n", d.W, d.m, d.W);
    std::mt19937 rng(777);
    llama_gdn_kvbuffer e(d, 2);
    dense_ref ref(d);
    std::vector<float> o((size_t) d.W * d.H_v * d.dv), oB(o.size()), oref((size_t) d.H_v * d.dv);

    // prefix: 20 tokens -> fold once at 16, then 4 + 1 committed factors (len = 5)
    {
        auto toks = make_toks(d, rng, 20);
        auto tv   = views(toks);
        for (int i = 0; i < 20; i += 4) {
            const int n = std::min(4, 20 - i);
            e.verify(0, &tv[i], n, o.data());
            e.accept(0, n);
            e.maybe_fold(0);
            for (int t = 0; t < n; ++t) ref.step(tv[i + t], oref.data());
        }
        e.verify(0, &tv[0], 1, o.data()); // one more distinct-ish factor
        e.accept(0, 1);
        ref.step(tv[0], oref.data());
    }
    std::printf("  prefix len=%d folds=%llu\n", e.len(0), (unsigned long long) e.n_folds);
    std::vector<uint8_t> prefix;
    e.save(0, prefix);
    const dense_ref ref0 = ref;

    auto draft = make_toks(d, rng, d.W);
    auto dv    = views(draft);
    auto cont  = make_toks(d, rng, 4);
    auto cv    = views(cont);

    for (int j = 0; j <= d.W; ++j) {
        // A: speculate W, accept j
        e.load(0, prefix.data(), prefix.size());
        e.verify(0, dv.data(), d.W, o.data());
        e.accept(0, j);
        // B: unspeculated prefix (only the j accepted tokens ever verified)
        e.load(1, prefix.data(), prefix.size());
        if (j > 0) e.verify(1, dv.data(), j, oB.data());
        e.accept(1, j);

        const auto SA = materialized(e, 0), SB = materialized(e, 1);
        const float err_spec = max_abs_diff(SA.data(), SB.data(), SA.size());
        float err_o = j > 0 ? max_abs_diff(o.data(), oB.data(), (size_t) j * d.H_v * d.dv) : 0.0f;

        dense_ref r = ref0;
        for (int t = 0; t < j; ++t) r.step(dv[t], oref.data());
        const float err_dense = max_abs_diff(SA.data(), r.S.data(), SA.size());

        // continuation after the rollback (both must keep agreeing, incl. across a fold)
        std::vector<float> o2A(o.size()), o2B(o.size());
        e.maybe_fold(0); e.maybe_fold(1);
        e.verify(0, cv.data(), 4, o2A.data()); e.accept(0, 4); e.fold(0);
        e.verify(1, cv.data(), 4, o2B.data()); e.accept(1, 4); e.fold(1);
        err_o = std::max(err_o, max_abs_diff(o2A.data(), o2B.data(), (size_t) 4 * d.H_v * d.dv));
        const float err_cont = max_abs_diff(e.base(0), e.base(1), d.state_floats());

        const bool ok = err_spec <= 1e-6f && err_o <= 1e-6f && err_cont <= 1e-6f && err_dense <= 1e-5f;
        std::printf("  j=%d: |S_spec-S_prefix|=%.3e |o_spec-o_prefix|=%.3e |S_cont|=%.3e |S-S_dense|=%.3e %s\n",
                j, err_spec, err_o, err_cont, err_dense, ok ? "OK" : "FAIL");
        CHECK(ok, "rollback j=%d", j);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. multi-seq isolation
// ---------------------------------------------------------------------------------------------------------------
static void test_isolation(dims_t d) {
    d.W = 8;
    d.m = 8;
    for (int np : { 1, 4, 8 }) {
        llama_gdn_kvbuffer e(d, np);
        std::vector<dense_ref> refs(np, dense_ref(d));
        std::vector<std::mt19937> rngs;
        for (int s = 0; s < np; ++s) rngs.emplace_back(100 + s);
        std::mt19937 sched(4242);
        std::vector<float> o((size_t) d.W * d.H_v * d.dv), oref((size_t) d.H_v * d.dv);
        std::vector<std::vector<uint8_t>> before(np), after(np);
        size_t contaminated = 0, checks = 0;
        float err = 0.0f;
        for (int round = 0; round < 48 * np; ++round) {
            const int s = std::uniform_int_distribution<int>(0, np - 1)(sched);
            for (int x = 0; x < np; ++x) if (x != s) e.save(x, before[x]);
            const int n = std::uniform_int_distribution<int>(1, d.W)(rngs[s]);
            auto toks = make_toks(d, rngs[s], n);
            auto tv   = views(toks);
            e.verify(s, tv.data(), n, o.data());
            const int a = std::uniform_int_distribution<int>(0, n)(rngs[s]);
            for (int t = 0; t < a; ++t) {
                refs[s].step(tv[t], oref.data());
                err = std::max(err, max_abs_diff(&o[(size_t) t * d.H_v * d.dv], oref.data(), oref.size()));
            }
            e.accept(s, a);
            e.maybe_fold(s);
            for (int x = 0; x < np; ++x) {
                if (x == s) continue;
                e.save(x, after[x]);
                ++checks;
                if (before[x].size() != after[x].size()) { contaminated += std::max(before[x].size(), after[x].size()); continue; }
                for (size_t b = 0; b < before[x].size(); ++b) contaminated += before[x][b] != after[x][b];
            }
        }
        for (int s = 0; s < np; ++s) err = std::max(err, max_abs_diff(materialized(e, s).data(), refs[s].S.data(), refs[s].S.size()));
        const bool ok = contaminated == 0 && err <= 1e-5f;
        std::printf("[isolation] np=%d: %zu cross-slot checks, contaminated bytes=%zu, max per-slot drift vs dense=%.3e %s\n",
                np, checks, contaminated, err, ok ? "OK" : "FAIL");
        CHECK(ok, "isolation np=%d", np);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4. save/load
// ---------------------------------------------------------------------------------------------------------------
static void test_save_load(dims_t d) {
    d.W = 8;
    d.m = 16;
    std::mt19937 rng(9);
    llama_gdn_kvbuffer e(d, 3);
    std::vector<float> o((size_t) d.W * d.H_v * d.dv), o2(o.size());
    for (int r = 0; r < 5; ++r) { // len = 15 after: 4*3 + 3 (no fold yet)
        const int n = r < 4 ? 3 : 3;
        auto toks = make_toks(d, rng, n);
        auto tv   = views(toks);
        e.verify(0, tv.data(), n, o.data());
        e.accept(0, n);
        e.maybe_fold(0);
    }
    // leave dangling candidates (must not be serialized)
    auto junk = make_toks(d, rng, 4);
    auto jv   = views(junk);
    e.verify(0, jv.data(), 4, o.data());

    std::vector<uint8_t> A, B, C;
    e.save(0, A);
    e.copy(0, 1); // untouched clone
    // disturb slot 0 heavily, then restore
    for (int r = 0; r < 3; ++r) { e.verify(0, jv.data(), 4, o.data()); e.accept(0, 1); e.maybe_fold(0); }
    const bool loaded = e.load(0, A.data(), A.size());
    e.save(0, B);
    llama_gdn_kvbuffer e2(d, 1);
    const bool loaded2 = e2.load(0, A.data(), A.size());
    e2.save(0, C);
    const bool bytes_ok = loaded && loaded2 && A == B && A == C;

    // bit-exact continuation: restored slot 0, clone slot 1, fresh engine
    auto cont = make_toks(d, rng, 6);
    auto cv   = views(cont);
    std::vector<float> o3(o.size());
    e.verify(0, cv.data(), 6, o.data());  e.accept(0, 6); e.fold(0);
    e.verify(1, cv.data(), 6, o2.data()); e.accept(1, 6); e.fold(1);
    e2.verify(0, cv.data(), 6, o3.data()); e2.accept(0, 6); e2.fold(0);
    const size_t no = (size_t) 6 * d.H_v * d.dv;
    const bool cont_ok = std::memcmp(o.data(), o2.data(), no * 4) == 0 && std::memcmp(o.data(), o3.data(), no * 4) == 0 &&
                         std::memcmp(e.base(0), e.base(1), d.state_floats() * 4) == 0 &&
                         std::memcmp(e.base(0), e2.base(0), d.state_floats() * 4) == 0;
    // corrupt header / size must be rejected
    std::vector<uint8_t> bad = A; bad[0] ^= 1;
    const bool reject_ok = !e2.load(0, bad.data(), bad.size()) && !e2.load(0, A.data(), A.size() - 4);
    const bool ok = bytes_ok && cont_ok && reject_ok;
    std::printf("[save/load] len=%d, %zu bytes: roundtrip byte-exact=%d (same engine) =%d (fresh engine), "
                "continuation bit-exact=%d, bad blobs rejected=%d %s\n",
            15, A.size(), (int) (loaded && A == B), (int) (loaded2 && A == C), (int) cont_ok, (int) reject_ok, ok ? "OK" : "FAIL");
    CHECK(ok, "save/load");
}

// ---------------------------------------------------------------------------------------------------------------
// 5. microbenchmark (single thread)
// ---------------------------------------------------------------------------------------------------------------
using clk = std::chrono::steady_clock;
static double us_since(clk::time_point t0) { return std::chrono::duration<double, std::micro>(clk::now() - t0).count(); }

struct stats { double mean = 0, p50 = 0, p99 = 0; size_t n = 0; };
static stats summarize(std::vector<double> v) {
    stats s;
    s.n = v.size();
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    for (double x : v) s.mean += x;
    s.mean /= v.size();
    s.p50 = v[v.size() / 2];
    s.p99 = v[std::min(v.size() - 1, (size_t) std::ceil(0.99 * v.size()) - 1)];
    return s;
}

static void bench(int H_v, int iters) {
    for (int W : { 4, 8 }) {
        dims_t d;
        d.H_k = 16; d.H_v = H_v; d.dk = 128; d.dv = 128; d.W = W; d.m = 16;
        std::mt19937 rng(31337);
        auto pool = make_toks(d, rng, 64);
        auto pv   = views(pool);
        std::vector<float> o((size_t) W * d.H_v * d.dv), o1((size_t) d.H_v * d.dv);

        // KVBuffer: verify W, accept a ~ U[0, W] (mean acceptance W/2), deferred fold when len >= m
        llama_gdn_kvbuffer e(d, 1);
        std::vector<double> t_verify, t_fold, t_round;
        std::mt19937 ra(5);
        for (int it = 0; it < iters + 16; ++it) {
            const int off = (it * 7) % (64 - W);
            auto t0 = clk::now();
            e.verify(0, &pv[off], W, o.data());
            const double tv = us_since(t0);
            const int a = std::uniform_int_distribution<int>(0, W)(ra);
            auto t1 = clk::now();
            e.accept(0, a);
            const bool folded = e.maybe_fold(0);
            const double tf = us_since(t1);
            if (it >= 16) {
                t_verify.push_back(tv);
                if (folded) t_fold.push_back(tf);
                t_round.push_back(tv + tf);
            }
        }
        // full flush at the worst-case length (cap = m-1+W committed factors)
        std::vector<double> t_flush;
        for (int it = 0; it < std::max(8, iters / 8); ++it) {
            e.fold(0);
            int f = 0;
            while (e.len(0) < d.m - 1) { // m-1 committed, then one full-width accepted verify -> len = cap
                const int n = std::min(W, d.m - 1 - e.len(0));
                e.verify(0, &pv[(f++ * 5) % (64 - W)], n, o.data());
                e.accept(0, n);
            }
            e.verify(0, &pv[(f * 5) % (64 - W)], W, o.data());
            e.accept(0, W);
            auto t0 = clk::now();
            e.fold(0);
            t_flush.push_back(us_since(t0));
        }

        // baseline: dense sequential W-token step writing a full-S snapshot per token + rollback copy
        dense_ref ref(d);
        std::vector<float> snaps((size_t) W * d.state_floats());
        std::vector<double> t_base;
        std::mt19937 rb(5);
        for (int it = 0; it < iters + 16; ++it) {
            const int off = (it * 7) % (64 - W);
            const int a = std::uniform_int_distribution<int>(0, W)(rb);
            auto t0 = clk::now();
            for (int t = 0; t < W; ++t) {
                ref.step(pv[off + t], o1.data());
                std::memcpy(&snaps[(size_t) t * d.state_floats()], ref.S.data(), d.state_floats() * 4);
            }
            if (a > 0 && a < W) std::memcpy(ref.S.data(), &snaps[(size_t) (a - 1) * d.state_floats()], d.state_floats() * 4);
            const double tb = us_since(t0);
            if (it >= 16) t_base.push_back(tb);
        }

        const stats sv = summarize(t_verify), sf = summarize(t_fold), sr = summarize(t_round), sb = summarize(t_base), sfl = summarize(t_flush);
        const double S_bytes   = (double) d.state_floats() * 4;
        const double pool_b    = (double) d.slot_bytes();
        const double snap_b    = (double) (1 + W) * S_bytes; // live + W rollback planes (n_rs_seq = W)
        std::printf("[bench] H_k=16 H_v=%d d=128 W=%d m=%d avx512=%d (%d rounds, 1 thread)\n", H_v, W, d.m, (int) llama_gdn_kvbuffer_has_avx512(), iters);
        std::printf("  kvbuffer verify       : mean %8.1f us  p50 %8.1f  p99 %8.1f\n", sv.mean, sv.p50, sv.p99);
        std::printf("  deferred fold (%4zu)  : mean %8.1f us  p50 %8.1f  p99 %8.1f\n", sf.n, sf.mean, sf.p50, sf.p99);
        std::printf("  full flush (len=%2d)   : mean %8.1f us  p50 %8.1f  p99 %8.1f\n", d.cap(), sfl.mean, sfl.p50, sfl.p99);
        std::printf("  kvbuffer round (v+f)  : mean %8.1f us  p50 %8.1f  p99 %8.1f\n", sr.mean, sr.p50, sr.p99);
        std::printf("  dense+snapshot round  : mean %8.1f us  p50 %8.1f  p99 %8.1f  (speedup mean %.2fx)\n", sb.mean, sb.p50, sb.p99, sb.mean / sr.mean);
        std::printf("  state bytes/slot/layer: kvbuffer %.2f MiB (S_0 %.2f + %d factors x %.1f KiB) vs full snapshots %.2f MiB (%.2fx)\n",
                pool_b / 1048576.0, S_bytes / 1048576.0, d.cap(), d.factor_floats() * 4 / 1024.0, snap_b / 1048576.0, snap_b / pool_b);
    }
}

int main(int argc, char ** argv) {
    bool do_bench = true;
    int  iters    = 400;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") do_bench = false;
        else if (a == "--bench-iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    }
    std::printf("test-gdn-kvbuffer-cpu: avx512 kernels=%d, LLAMA_GDN_KVBUFFER enabled=%d, M=%d\n",
            (int) llama_gdn_kvbuffer_has_avx512(), (int) llama_gdn_kvbuffer_enabled(), llama_gdn_kvbuffer_m_from_env());

    dims_t small;
    small.H_k = 2; small.H_v = 4; small.dk = 128; small.dv = 128; small.W = 8;
    test_parity(small, 1024, "small");
    dims_t real;
    real.H_k = 16; real.H_v = 48; real.dk = 128; real.dv = 128; real.W = 8;
    test_parity(real, 128, "qwen-geometry");
    test_rollback(small);
    test_isolation(small);
    test_save_load(small);
    test_save_load(real);

    if (do_bench) {
        bench(32, iters);
        bench(48, iters);
    }
    std::printf("%s (%d failures)\n", g_fail == 0 ? "ALL PASSED" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
