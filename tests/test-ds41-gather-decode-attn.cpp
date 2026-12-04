// DS41 decode/verify widths 1-3: full-plane mask, gathered concat, and two-segment FA.
// Generic ggml without split-KV requires bit parity; MQA512 uses tolerance parity.
// Usage: test-ds41-gather-decode-attn [threads=1] [reps=0] [contexts] [reverse]
// GGML_FA_MQA512=0 GGML_FA_SPLIT_KV=0 selects the bitwise gate.
#include "ggml.h"
#include "ggml-cpu.h"
#include "../src/llama-dsa-sparse-attn.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <limits>
#include <random>
#include <string>
#include <vector>

static constexpr int64_t D      = 512;
static constexpr int64_t N_HEAD = 64;
static constexpr int64_t N_RAW  = 128;  // sliding window
static constexpr int64_t K_SEL  = 512;  // indexer top-k
static constexpr int64_t RATIO  = 4;    // CSA compression ratio

static int n_pass = 0, n_fail = 0;
static void check(bool ok, const char * name) {
    printf("%-64s %s\n", name, ok ? "ok" : "FAIL");
    ok ? ++n_pass : ++n_fail;
}

struct fixture {
    int64_t nt, n_comp;
    bool use_sinks = true;
    std::vector<ggml_fp16_t> raw, comp;              // [n_raw][D], [n_comp][D]
    std::vector<float>       q, sinks;               // [nt][n_head][D], [n_head]
    std::vector<int32_t>     sel;                    // [nt][K_SEL] ascending (deepseek41 sorts once per owner)
    std::vector<int32_t>     sel_unsorted;           // the same sets in indexer (score) order
    std::vector<ggml_fp16_t> comp_mask;
    std::vector<ggml_fp16_t> raw_mask;               // [nt][n_raw]

    fixture(int64_t nt_, int64_t n_comp_, uint32_t seed) : nt(nt_), n_comp(n_comp_) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        raw.resize(N_RAW * D); comp.resize(n_comp * D); q.resize(nt * N_HEAD * D); sinks.resize(N_HEAD);
        for (auto & x : raw)   { x = ggml_fp32_to_fp16(nd(rng)); }
        for (auto & x : comp)  { x = ggml_fp32_to_fp16(nd(rng)); }
        for (auto & x : q)     { x = nd(rng); }
        for (auto & x : sinks) { x = nd(rng); }
        std::vector<int32_t> all(n_comp);
        std::iota(all.begin(), all.end(), 0);
        for (int64_t t = 0; t < nt; ++t) {
            std::shuffle(all.begin(), all.end(), rng);
            for (int32_t j = 0; j < 3; ++j) {
                const int32_t row = j == 0 ? 0 : (int32_t) n_comp - j;
                std::iter_swap(all.begin() + j, std::find(all.begin(), all.end(), row));
            }
            sel_unsorted.insert(sel_unsorted.end(), all.begin(), all.begin() + K_SEL);
            std::vector<int32_t> s(all.begin(), all.begin() + K_SEL);
            std::sort(s.begin(), s.end());
            sel.insert(sel.end(), s.begin(), s.end());
        }
        comp_mask.resize(nt * n_comp);
        for (int64_t t = 0; t < nt; ++t) {
            for (int64_t j = 0; j < n_comp; ++j) {
                comp_mask[t * n_comp + j] = ggml_fp32_to_fp16(j < n_comp - nt + t + 1 ? 0.0f : -INFINITY);
            }
        }
        // causal window: token t of nt sees raw rows [0, N_RAW - nt + t]
        raw_mask.resize(nt * N_RAW);
        for (int64_t t = 0; t < nt; ++t) {
            for (int64_t j = 0; j < N_RAW; ++j) {
                raw_mask[t * N_RAW + j] = ggml_fp32_to_fp16(j <= N_RAW - nt + t ? 0.0f : -INFINITY);
            }
        }
    }
};

enum arm { ARM_MASK, ARM_GATHER, ARM_ZC };

struct built {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_tensor  * out = nullptr;
};

static ggml_tensor * new_t(ggml_context * ctx, ggml_type type, int64_t n0, int64_t n1, int64_t n2, int64_t n3,
        const void * src, size_t bytes) {
    ggml_tensor * t = ggml_new_tensor_4d(ctx, type, n0, n1, n2, n3);
    GGML_ASSERT(ggml_nbytes(t) == bytes);
    memcpy(t->data, src, bytes);
    return t;
}

static built build(const fixture & f, arm a) {
    const int64_t nt = f.nt;
    const float scale = 1.0f / std::sqrt((float) D);
    ggml_init_params ip = { (size_t) 64 * 1024 * 1024 + (size_t) (f.n_comp + N_RAW) * D * 2 * 4 + (size_t) (f.n_comp + N_RAW) * nt * 8 +
                            (size_t) K_SEL * D * 2 * nt * 4, nullptr, false };
    built b;
    b.ctx = ggml_init(ip);
    GGML_ASSERT(b.ctx);
    ggml_context * ctx = b.ctx;

    ggml_tensor * q     = new_t(ctx, GGML_TYPE_F32, D, N_HEAD, nt, 1, f.q.data(), f.q.size() * sizeof(float));
    ggml_tensor * raw_k = new_t(ctx, GGML_TYPE_F16, D, 1, N_RAW, 1, f.raw.data(), f.raw.size() * 2);
    ggml_tensor * comp  = new_t(ctx, GGML_TYPE_F16, D, 1, f.n_comp, 1, f.comp.data(), f.comp.size() * 2);
    ggml_tensor * sinks = new_t(ctx, GGML_TYPE_F32, N_HEAD, 1, 1, 1, f.sinks.data(), f.sinks.size() * sizeof(float));
    ggml_tensor * rmask = new_t(ctx, GGML_TYPE_F16, N_RAW, nt, 1, 1, f.raw_mask.data(), f.raw_mask.size() * 2);
    ggml_tensor * cmask = new_t(ctx, GGML_TYPE_F16, f.n_comp, nt, 1, 1,
            f.comp_mask.data(), f.comp_mask.size() * sizeof(ggml_fp16_t));
    const std::vector<int32_t> & ids_src = f.sel_unsorted;
    ggml_tensor * sel = new_t(ctx, GGML_TYPE_I32, K_SEL, nt, 1, 1, ids_src.data(), ids_src.size() * 4);

    ggml_tensor * out = nullptr;
    if (a == ARM_MASK) {
        // deepseek41.cpp mask branch: k_all = concat(raw, comp, 2), mask = concat(raw_mask, top-k -inf mask, 0).
        // build_top_k_mask: fill(-inf) then 0 at the selected rows (here materialised host-side; same values).
        ggml_tensor * k_all = ggml_concat(ctx, raw_k, comp, 2);
        ggml_tensor * tkm = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, f.n_comp, nt);
        ggml_fp16_t * m = (ggml_fp16_t *) tkm->data;
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int64_t i = 0; i < f.n_comp * nt; ++i) { m[i] = ninf; }
        for (int64_t t = 0; t < nt; ++t) {
            for (int64_t j = 0; j < K_SEL; ++j) { const int32_t row = f.sel_unsorted[t * K_SEL + j];
                m[t * f.n_comp + row] = f.comp_mask[t * f.n_comp + row]; }
        }
        ggml_tensor * kq_mask = ggml_concat(ctx, rmask, tkm, 0);
        ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
        ggml_tensor * kp = ggml_permute(ctx, k_all, 0, 2, 1, 3);
        out = ggml_flash_attn_ext(ctx, qp, kp, kp, kq_mask, scale, 0.0f, 0.0f);
    } else {
        // Sort the I32 top-k set in row order before gathering, as in the model graph.
        ggml_tensor * ord = ggml_argsort(ctx, ggml_cast(ctx, sel, GGML_TYPE_F32), GGML_SORT_ORDER_ASC);
        sel = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, sel, 1, K_SEL, nt), ord), K_SEL, nt);
        ggml_tensor * comp_k = ggml_get_rows(ctx, ggml_view_3d(ctx, comp, D, f.n_comp, 1, comp->nb[2], comp->nb[3], 0),
                ggml_reshape_1d(ctx, sel, K_SEL * nt));
        if (comp_k->type != raw_k->type) { comp_k = ggml_cast(ctx, comp_k, raw_k->type); } // deepseek41: cast before reshape
        comp_k = ggml_reshape_4d(ctx, comp_k, D, 1, K_SEL, nt);
        ggml_tensor * sm = ggml_get_rows(ctx, ggml_reshape_3d(ctx, cmask, 1, f.n_comp, nt), sel);
        if (a == ARM_GATHER) {
            ggml_tensor * raw_rep = nt > 1 ? ggml_repeat_4d(ctx, raw_k, D, 1, N_RAW, nt) : raw_k;
            ggml_tensor * k_all = ggml_concat(ctx, raw_rep, comp_k, 2);
            ggml_tensor * selm = ggml_cast(ctx, ggml_reshape_4d(ctx, sm, K_SEL, 1, 1, nt), GGML_TYPE_F16);
            ggml_tensor * kq_mask = ggml_concat(ctx, ggml_reshape_4d(ctx, rmask, N_RAW, 1, 1, nt), selm, 0);
            // build_attn_mha: split q into n_stream = nt streams
            ggml_tensor * qv = ggml_view_4d(ctx, q, D, N_HEAD, 1, nt, q->nb[1], q->nb[2], q->nb[2], 0);
            ggml_tensor * qp = ggml_permute(ctx, qv, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_permute(ctx, k_all, 0, 2, 1, 3);
            out = ggml_flash_attn_ext(ctx, qp, kp, kp, kq_mask, scale, 0.0f, 0.0f);
        } else {
            ggml_tensor * selm = ggml_cast(ctx, ggml_reshape_2d(ctx, sm, K_SEL, nt), GGML_TYPE_F16);
            ggml_tensor * seg0_mask = ggml_reshape_4d(ctx, rmask, N_RAW, nt, 1, 1); // deepseek41.cpp seg0_mask shape
            ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_permute(ctx, raw_k, 0, 2, 1, 3);
            out = ggml_flash_attn_ext(ctx, qp, kp, kp, seg0_mask, scale, 0.0f, 0.0f);
            out->src[7] = ggml_reshape_4d(ctx, comp_k, D, K_SEL, 1, nt);
            out->src[8] = selm;
        }
    }
    ggml_flash_attn_ext_add_sinks(out, f.use_sinks ? sinks : nullptr);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    b.out = out;
    b.gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(b.gf, out);
    return b;
}

static std::vector<float> run(const fixture & f, arm a, int nth, int reps, double * ms) {
    built b = build(f, a);
    GGML_ASSERT(ggml_graph_compute_with_ctx(b.ctx, b.gf, nth) == GGML_STATUS_SUCCESS);
    if (reps > 0 && ms) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            GGML_ASSERT(ggml_graph_compute_with_ctx(b.ctx, b.gf, nth) == GGML_STATUS_SUCCESS);
        }
        *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    }
    GGML_ASSERT(ggml_nelements(b.out) == f.nt * N_HEAD * D); // [D, n_head, nt] (or [D, n_head, 1, nt]): same order
    std::vector<float> o((const float *) b.out->data, (const float *) b.out->data + ggml_nelements(b.out));
    ggml_free(b.ctx);
    return o;
}

// DSA-IDX.1 scalar reference: main set = visible raw rows, extra set = sorted top-k compressed rows (+N_RAW)
static std::vector<float> oracle(const fixture & f) {
    const int64_t rows = N_RAW + f.n_comp;
    std::vector<float> k(rows * D), qf(f.q.size()), out(f.nt * N_HEAD * D);
    for (int64_t i = 0; i < N_RAW * D; ++i)    { k[i] = ggml_fp16_to_fp32(f.raw[i]); }
    for (int64_t i = 0; i < f.n_comp * D; ++i) { k[N_RAW * D + i] = ggml_fp16_to_fp32(f.comp[i]); }
    for (size_t i = 0; i < qf.size(); ++i)     { qf[i] = f.q[i]; }
    std::vector<int32_t> main_idx(f.nt * N_RAW), extra(f.nt * K_SEL);
    for (int64_t t = 0; t < f.nt; ++t) {
        for (int64_t j = 0; j < N_RAW; ++j) { main_idx[t * N_RAW + j] = j <= N_RAW - f.nt + t ? (int32_t) j : -1; }
        for (int64_t j = 0; j < K_SEL; ++j) {
            const int32_t row = f.sel[t * K_SEL + j];
            extra[t * K_SEL + j] = std::isfinite(ggml_fp16_to_fp32(f.comp_mask[t * f.n_comp + row]))
                    ? (int32_t) (N_RAW + row) : -1;
        }
    }
    llama_dsa_sparse_attn_args a;
    a.n_q = f.nt; a.n_head = N_HEAD; a.d_qk = D; a.d_v = D; a.page_size = 1; a.n_pages = rows;
    a.q = qf.data(); a.k = k.data(); a.v = k.data();
    a.topk = N_RAW; a.indices = main_idx.data(); a.extra_topk = K_SEL; a.extra_indices = extra.data();
    a.attn_sink = f.use_sinks ? f.sinks.data() : nullptr; a.scale = 1.0f / std::sqrt((float) D); a.out = out.data();
    GGML_ASSERT(llama_dsa_sparse_attn_ref(a));
    return out;
}

static double max_abs(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) { return std::numeric_limits<double>::infinity(); }
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { return std::numeric_limits<double>::infinity(); }
        m = std::max(m, (double) std::fabs(a[i] - b[i]));
    }
    return m;
}

int main(int argc, char ** argv) {
    const int nth  = argc > 1 ? std::atoi(argv[1]) : 1;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 0;
    std::vector<int64_t> ctxs = { 4096, 8192, 32768 };
    if (argc > 3) {
        ctxs.clear();
        std::string s = argv[3];
        for (size_t p = 0; p < s.size();) {
            size_t e = s.find(',', p); if (e == std::string::npos) { e = s.size(); }
            ctxs.push_back(std::atoll(s.substr(p, e - p).c_str())); p = e + 1;
        }
    }
    if (nth < 1 || nth > 3 || reps < 0 || ctxs.empty() ||
            std::any_of(ctxs.begin(), ctxs.end(), [](int64_t c) { return c < RATIO * K_SEL || c > 131072; })) {
        fprintf(stderr, "require 1-3 threads, nonnegative reps, and contexts in [2048, 131072]\n");
        return 2;
    }
    const auto set_iqk = (ggml_backend_cpu_set_iqk_fa_t) ggml_backend_reg_get_proc_address(
            ggml_backend_cpu_reg(), "ggml_backend_cpu_set_iqk_fa");
    const auto iqk_calls = (ggml_backend_cpu_iqk_fa_n_calls_t) ggml_backend_reg_get_proc_address(
            ggml_backend_cpu_reg(), "ggml_backend_cpu_iqk_fa_n_calls");
    if (set_iqk) { set_iqk(false); }
    const char * iqk_sinks_env = std::getenv("GGML_IQK_FA_SINKS");
    const bool iqk_sinks = iqk_sinks_env && std::atoi(iqk_sinks_env) != 0;
    const char * mqa = std::getenv("GGML_FA_MQA512");
    const bool zc_ok = ggml_cpu_has_avx512() && ggml_cpu_has_f16c() && !(mqa && mqa[0] && std::atoi(mqa) == 0);
    printf("DS41-C123.1 gather-form decode attention: nth=%d reps=%d kernel=%s zc=%s\n", nth, reps,
            zc_ok ? "mqa512" : "ggml-generic", zc_ok ? "on" : "skipped (needs AVX-512 mqa512)");

    for (int64_t ctx : ctxs) {
        const int64_t n_comp = ctx / RATIO;
        for (int64_t nt = 1; nt <= 3; ++nt) {
            fixture f(nt, n_comp, (uint32_t) (ctx * 7 + nt));
            double t_mask = 0, t_gath = 0, t_zc = 0;
            const bool reverse = argc > 4 && std::strcmp(argv[4], "reverse") == 0;
            std::vector<float> o_mask, o_gath;
            if (reverse) {
                o_gath = run(f, ARM_GATHER, nth, reps, &t_gath);
                o_mask = run(f, ARM_MASK, nth, reps, &t_mask);
            } else {
                o_mask = run(f, ARM_MASK, nth, reps, &t_mask);
                o_gath = run(f, ARM_GATHER, nth, reps, &t_gath);
            }
            const auto o_ref  = oracle(f);
            char name[160];
            snprintf(name, sizeof(name), "ctx=%lld nt=%lld gather == mask (bitwise)", (long long) ctx, (long long) nt);
            // bitwise gate holds for the generic ggml kernel (row-by-row online softmax, masked rows skipped);
            // mqa512 updates the running max per KV block, so the block layout makes it tolerance-class
            const bool bit = memcmp(o_mask.data(), o_gath.data(), o_mask.size() * sizeof(float)) == 0;
            const double e_gm = max_abs(o_gath, o_mask);
            if (zc_ok) {
                snprintf(name, sizeof(name), "ctx=%lld nt=%lld gather ~ mask [mqa512] (%.2e%s < 1e-5)", (long long) ctx,
                        (long long) nt, e_gm, bit ? ", bitwise" : "");
                check(e_gm < 1e-5, name);
            } else {
                check(bit, name);
                if (!bit) { printf("    max|gather-mask| = %.3e\n", e_gm); }
            }
            const double e_ref = max_abs(o_gath, o_ref);
            // the generic ggml kernel rounds Q to F16 before Q.K, mqa512 keeps Q in F32: different tolerance class
            const double tol_ref = zc_ok ? 2e-3 : 1e-2;
            snprintf(name, sizeof(name), "ctx=%lld nt=%lld gather ~ DSA-IDX.1 ref (%.2e < %.0e)", (long long) ctx, (long long) nt,
                    e_ref, tol_ref);
            check(e_ref < tol_ref, name);
            if (zc_ok) {
                const auto o_zc = run(f, ARM_ZC, nth, reps, &t_zc);
                const double e_zc = max_abs(o_zc, o_gath);
                snprintf(name, sizeof(name), "ctx=%lld nt=%lld zc ~ gather (%.2e%s < 2e-3)", (long long) ctx, (long long) nt, e_zc,
                        e_zc == 0.0 ? ", bitwise" : "");
                check(e_zc < 2e-3, name);
            }
            if (set_iqk && iqk_calls && iqk_sinks && nt == 1) {
                const uint64_t before = iqk_calls();
                set_iqk(true);
                const auto o_iqk = run(f, ARM_GATHER, nth, 0, nullptr);
                set_iqk(false);
                check(iqk_calls() > before, "gathered decode executed iqk (no fallback)");
                const double err = max_abs(o_iqk, o_gath);
                snprintf(name, sizeof(name), "ctx=%lld iqk ~ ggml gathered decode (%.2e < 1e-2)", (long long) ctx, err);
                check(err < 1e-2, name);
            }
            if (reps > 0) {
                printf("    latency ctx=%lld nt=%lld ms/call  mask=%.3f  gather=%.3f  zc=%s  (gather/mask=%.3f)\n", (long long) ctx, (long long) nt, t_mask, t_gath,
                        zc_ok ? std::to_string(t_zc).c_str() : "n/a", t_gath / t_mask);
            }
        }
    }
    for (bool sinks : { false, true }) {
        fixture f(3, 1024, 17);
        f.use_sinks = sinks;
        std::fill(f.raw_mask.begin(), f.raw_mask.end(), ggml_fp32_to_fp16(-INFINITY));
        std::fill(f.comp_mask.begin(), f.comp_mask.end(), ggml_fp32_to_fp16(-INFINITY));
        const std::vector<float> zero(f.q.size(), 0.0f);
        check(max_abs(run(f, ARM_MASK, nth, 0, nullptr), zero) == 0.0, "all masked: full-plane zero output");
        check(max_abs(run(f, ARM_GATHER, nth, 0, nullptr), zero) == 0.0, "all masked: gathered zero output");
        if (zc_ok) {
            check(max_abs(run(f, ARM_ZC, nth, 0, nullptr), zero) == 0.0, "all masked: two-segment zero output");
        }
    }
    printf("%d passed, %d failed\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
