// test-iqk-fa-multistream.cpp: [IQK-FA-MULTI-STREAM] the iqk CPU FLASH_ATTN_EXT multi-stream /
// multi-row decode path vs the pre-existing routing, GGML_IQK_FA_MULTI_STREAM=1 vs =0.
//
//   split   KV (--no-kv-unified): neq1 = 1, neq3 = n_stream in {1, 2, 4, 8}, mask->ne[3] = neq3, a
//           distinct mask per stream (different lengths, SWA-like starts, -inf holes). =0 routes
//           mask->ne[3] > 1 to the ggml kernel; =1 routes it to iqk (per-slice path for GQA).
//   unified KV (--kv-unified):  neq1 = n_parallel in {1, 2, 4, 8}, neq3 = 1, each query row owns a
//           disjoint slice of a 4096..16384-cell pool. =0 runs iqk's generic per-head path; =1 the
//           per-slice path (mask trim + GQA merge + split-KV over all threads).
// Grid: K/V in {F16, Q8_0} x GQA {32:4 hd128, 16:2 hd256, 8:8 hd128} x softcap {0, 30} x nth {1, 8, 24}.
// Q/K/V are laid out like the llama graph (permuted views of [hd, heads, tokens/cells, streams]).
// Gate: =1 vs =0 max_abs_err < 1e-3 (a gap carried only by the =0 ggml kernel, with =1 within 1e-4 of
// the fp64 reference, is reported as NOTE), =1 vs fp64 reference < 1e-3, no NaN/Inf in either output; for every GQA (rk2 > 1) case with
// neq1*neq3 > 1 the multi-stream path must have been taken (iqk_fa_multi_stream_n_calls).
// Then a speed check at nk = 16384 (unified neq1 = 4, split neq3 = 4, GQA 32:4 F16): =1 must be faster.
// Exit 0 = PASS, 1 = FAIL. No assert(): every check is explicit.

#include "ggml.h"
#include "ggml-cpu.h"
#include "iqk/iqk_flash_attn.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Case {
    ggml_type type;
    int  n_head, n_head_kv, hd;
    float softcap;
    int  nth;
    bool unified;  // true: neq1 = n, neq3 = 1; false: neq1 = 1, neq3 = n
    int  n;
    int  nk;       // KV cells per stream
};

struct Run {
    std::vector<float> out;
    double ms = 0.0;
    unsigned long long ms_calls = 0;
    bool ok = false;
};

// One FLASH_ATTN_EXT graph; built once, computed under both switch settings.
struct Graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_tensor  * out = nullptr;
    ggml_tensor  * q0 = nullptr, * mask = nullptr;
    std::vector<float> kf, vf;   // dequantized K/V cache, [hd*heads_kv, cells, streams]
    ~Graph() { if (ctx) ggml_free(ctx); }
};

bool build(const Case & c, Graph & g, uint32_t seed) {
    const int n_tok = c.unified ? c.n : 1;
    const int n_str = c.unified ? 1 : c.n;
    const int hd = c.hd, nk = c.nk;

    const size_t q_bytes = sizeof(float)*hd*c.n_head*n_tok*n_str;
    const size_t kv_bytes = ggml_row_size(c.type, (int64_t) hd*c.n_head_kv)*nk*n_str;
    const size_t m_bytes = sizeof(ggml_fp16_t)*nk*n_tok*n_str;
    const size_t o_bytes = sizeof(float)*hd*c.n_head*n_tok*n_str;
    ggml_init_params ip = {
        /*.mem_size   =*/ q_bytes + 2*kv_bytes + m_bytes + o_bytes + 64*ggml_tensor_overhead() + ggml_graph_overhead() + (1 << 20),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    g.ctx = ggml_init(ip);
    if (!g.ctx) { fprintf(stderr, "ggml_init failed\n"); return false; }

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);

    // q: [hd, heads, tokens, streams] -> permute -> [hd, tokens, heads, streams]
    ggml_tensor * q0 = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, hd, c.n_head, n_tok, n_str);
    for (int64_t i = 0; i < ggml_nelements(q0); ++i) ((float *) q0->data)[i] = U(rng);
    ggml_tensor * q = ggml_permute(g.ctx, q0, 0, 2, 1, 3);
    g.q0 = q0;

    // k/v cache: [hd*heads_kv, cells, streams] -> view [hd, heads_kv, cells, streams] -> permute
    ggml_tensor * kv[2];
    std::vector<float> tmp((size_t) hd*c.n_head_kv*nk*n_str);
    for (int j = 0; j < 2; ++j) {
        ggml_tensor * cache = ggml_new_tensor_3d(g.ctx, c.type, (int64_t) hd*c.n_head_kv, nk, n_str);
        for (auto & x : tmp) x = U(rng);
        const int64_t nrows = (int64_t) c.n_head_kv*nk*n_str;
        ggml_quantize_chunk(c.type, tmp.data(), cache->data, 0, nrows, hd, nullptr);
        auto & deq = j == 0 ? g.kf : g.vf;
        deq.resize(tmp.size());
        ggml_get_type_traits(c.type)->to_float(cache->data, deq.data(), (int64_t) tmp.size());
        const size_t rs = ggml_row_size(c.type, hd);
        ggml_tensor * view = ggml_view_4d(g.ctx, cache, hd, c.n_head_kv, nk, n_str,
                                          rs, cache->nb[1], cache->nb[2], 0);
        kv[j] = ggml_permute(g.ctx, view, 0, 2, 1, 3);
    }

    // mask [nk, n_tok, 1, n_str]: 0 = visible, -inf = masked, a few -1 (additive mask) cells
    ggml_tensor * mask = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, nk, n_tok, 1, n_str);
    const ggml_fp16_t f_ninf = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t f_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f_m1   = ggml_fp32_to_fp16(-1.0f);
    for (int s = 0; s < n_str; ++s) {
        for (int r = 0; r < n_tok; ++r) {
            auto row = (ggml_fp16_t *) ((char *) mask->data + s*mask->nb[3] + r*mask->nb[1]);
            int lo, hi;
            if (c.unified) {
                const int seg = nk/n_tok;           // row r owns [r*seg, (r+1)*seg)
                lo = r*seg;
                hi = lo + seg - 17 - 32*r;          // not 32-aligned: exercises the trim rounding
            } else {
                lo = (s % 2) ? 64*s + 5 : 0;        // SWA-like start on odd streams
                hi = nk - 17 - s*(nk/(2*n_str));    // distinct length per stream
            }
            if (hi <= lo + 64) hi = lo + 64;
            for (int i = 0; i < nk; ++i) {
                ggml_fp16_t v = (i >= lo && i < hi) ? f_zero : f_ninf;
                if (v == f_zero && (i - lo) % 97 == 3) v = f_m1;
                if (i >= lo + 100 + 31*(s + r) && i < lo + 100 + 31*(s + r) + 40) v = f_ninf; // hole
                row[i] = v;
            }
        }
    }

    g.mask = mask;
    const float scale = 1.0f/sqrtf((float) hd);
    g.out = ggml_flash_attn_ext(g.ctx, q, kv[0], kv[1], mask, scale, 0.0f, c.softcap);
    ggml_flash_attn_ext_set_prec(g.out, GGML_PREC_F32);
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, g.out);
    return true;
}

bool compute(Graph & g, int nth, int ms_on, int reps, Run & r) {
    iqk_fa_set_multi_stream(ms_on);
    ggml_cplan plan = ggml_graph_plan(g.gf, nth, nullptr);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = plan.work_size ? work.data() : nullptr;
    const unsigned long long c0 = iqk_fa_multi_stream_n_calls();
    double best = 1e30;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_graph_compute(g.gf, &plan) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "ggml_graph_compute failed\n");
            return false;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms < best) best = ms;
    }
    r.ms_calls = iqk_fa_multi_stream_n_calls() - c0;
    r.ms = best;
    const int64_t n = ggml_nelements(g.out);
    r.out.assign((const float *) g.out->data, (const float *) g.out->data + n);
    r.ok = true;
    return true;
}

// fp64 reference on the dequantized K/V, dst layout [hd, heads, tokens, streams]; fully masked row -> 0
std::vector<float> reference(const Case & c, const Graph & g) {
    const int n_tok = c.unified ? c.n : 1, n_str = c.unified ? 1 : c.n, hd = c.hd, rk2 = c.n_head/c.n_head_kv;
    const double scale = 1.0/sqrt((double) hd);
    std::vector<float> out((size_t) hd*c.n_head*n_tok*n_str, 0.0f);
    std::vector<double> acc(hd);
    for (int s = 0; s < n_str; ++s) for (int r = 0; r < n_tok; ++r) {
        auto row = (const ggml_fp16_t *) ((const char *) g.mask->data + s*g.mask->nb[3] + r*g.mask->nb[1]);
        for (int h = 0; h < c.n_head; ++h) {
            const float * qp = (const float *) g.q0->data + ((size_t)(s*n_tok + r)*c.n_head + h)*hd;
            double M = -INFINITY, S = 0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int i = 0; i < c.nk; ++i) {
                const float m = ggml_fp16_to_fp32(row[i]);
                if (m == -INFINITY) continue;
                const size_t off = ((size_t)(s*c.nk + i)*c.n_head_kv + h/rk2)*hd;
                double x = 0;
                for (int d = 0; d < hd; ++d) x += (double) qp[d]*g.kf[off + d];
                x *= scale;
                if (c.softcap > 0) x = c.softcap*tanh(x/c.softcap);
                x += m;
                if (x > M) {
                    const double f = exp(M - x);
                    for (int d = 0; d < hd; ++d) acc[d] *= f;
                    S *= f; M = x;
                }
                const double w = exp(x - M);
                S += w;
                for (int d = 0; d < hd; ++d) acc[d] += w*g.vf[off + d];
            }
            float * o = out.data() + ((size_t)(s*n_tok + r)*c.n_head + h)*hd;
            for (int d = 0; d < hd; ++d) o[d] = S > 0 ? (float) (acc[d]/S) : 0.0f;
        }
    }
    return out;
}

double max_err(const std::vector<float> & a, const std::vector<float> & b) {
    double e = 0.0;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, (double) fabsf(a[i] - b[i]));
    return e;
}

int count_bad(const std::vector<float> & v) {
    int n = 0;
    for (float x : v) if (!std::isfinite(x)) ++n;
    return n;
}

const char * tname(ggml_type t) { return ggml_type_name(t); }

} // namespace

int main(int argc, char ** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--quick")) quick = true;

    const ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_Q8_0 };
    struct Gqa { int nh, nkv, hd; } gqas[] = { {32, 4, 128}, {16, 2, 256}, {8, 8, 128} };
    const float softcaps[] = { 0.0f, 30.0f };
    const int nths[] = { 1, 8, 24 };
    const int ns[] = { 1, 2, 4, 8 };

    int n_cases = 0, n_fail = 0, n_ms_cases = 0;
    double worst = 0.0, worst0 = 0.0, worst1 = 0.0;
    uint32_t seed = 1234;
    for (ggml_type t : types) for (auto & gq : gqas) for (float sc : softcaps) for (int nth : nths)
    for (int uni = 0; uni < 2; ++uni) for (int n : ns) {
        if (quick && nth == 1) continue;
        Case c = { t, gq.nh, gq.nkv, gq.hd, sc, nth, uni != 0, n, 0 };
        c.nk = uni ? std::min(16384, 4096*std::max(1, n)) : 4096;
        Graph g;
        if (!build(c, g, seed++)) return 1;
        Run r0, r1;
        if (!compute(g, nth, 0, 1, r0) || !compute(g, nth, 1, 1, r1)) return 1;
        ++n_cases;
        const double err = max_err(r0.out, r1.out);
        const auto ref = reference(c, g);
        const double e0 = max_err(r0.out, ref), e1 = max_err(r1.out, ref);
        worst0 = std::max(worst0, e0); worst1 = std::max(worst1, e1);
        const int bad0 = count_bad(r0.out), bad1 = count_bad(r1.out);
        const bool expect_ms = gq.nh/gq.nkv > 1 && n > 1;
        const bool route_ok = expect_ms ? (r1.ms_calls > 0 && r0.ms_calls == 0) : (r0.ms_calls == 0 && r1.ms_calls == 0);
        n_ms_cases += r1.ms_calls > 0;
        // =1 vs =0 parity < 1e-3. Split KV at =0 is the ggml kernel (F16 V accumulation), measured up to
        // ~1.1e-3 off the fp64 reference on its own: a =0/=1 gap the =1 side does not carry (=1 within
        // 1e-4 of fp64) is the baseline's error, not a parity break, and is reported as such.
        const bool parity = std::isfinite(err) && (err < 1e-3 || (e1 < 1e-4 && e0 >= err - 1e-4));
        if (parity && !(err < 1e-3)) {
            printf("NOTE %-4s %2d:%d nth=%d %s n=%d: =0/=1 gap %.3g is the =0 path's own error (vs fp64: =0 %.3g, =1 %.3g)\n",
                   tname(t), gq.nh, gq.nkv, nth, uni ? "unified" : "split", n, err, e0, e1);
        }
        const bool pass = parity && e1 < 1e-3 && bad0 == 0 && bad1 == 0 && route_ok;
        worst = std::max(worst, std::isfinite(err) ? err : 1e30);
        if (!pass) {
            ++n_fail;
            printf("FAIL %-4s %2d:%d hd%-3d softcap=%-4g nth=%-2d %-7s n=%d nk=%-5d err=%.3g ref_err0=%.3g ref_err1=%.3g nan0=%d nan1=%d ms_calls=%llu/%llu route=%s\n",
                   tname(t), gq.nh, gq.nkv, gq.hd, sc, nth, uni ? "unified" : "split", n, c.nk, err, e0, e1, bad0, bad1,
                   r0.ms_calls, r1.ms_calls, route_ok ? "ok" : "BAD");
        }
    }
    printf("PARITY cases=%d fail=%d multistream_path_cases=%d worst_max_abs_err=%.3g (vs fp64 ref: ms0 %.3g, ms1 %.3g)\n",
           n_cases, n_fail, n_ms_cases, worst, worst0, worst1);

    // speed: nk = 16384, GQA 32:4 hd128 F16, nth 8
    int n_slow = 0;
    for (int uni = 1; uni >= 0; --uni) {
        Case c = { GGML_TYPE_F16, 32, 4, 128, 0.0f, 8, uni != 0, 4, 16384 };
        Graph g;
        if (!build(c, g, 99)) return 1;
        Run r0, r1;
        if (!compute(g, c.nth, 0, 5, r0) || !compute(g, c.nth, 1, 5, r1)) return 1;
        double err = 0.0;
        for (size_t i = 0; i < r0.out.size(); ++i) err = std::max(err, (double) fabsf(r0.out[i] - r1.out[i]));
        const double sp = r0.ms/r1.ms;
        const bool ok = sp > 1.0 && err < 1e-3 && count_bad(r1.out) == 0;
        n_slow += !ok;
        printf("SPEED %-7s n=4 nk=16384 F16 32:4 nth=8: ms0=%.2f ms1=%.2f speedup=%.2fx err=%.3g %s\n",
               uni ? "unified" : "split", r0.ms, r1.ms, sp, err, ok ? "ok" : "FAIL");
    }
    iqk_fa_set_multi_stream(-1);

    const bool pass = n_fail == 0 && n_slow == 0 && n_ms_cases > 0;
    printf("RESULT verdict=%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
