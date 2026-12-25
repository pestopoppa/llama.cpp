// DF2-COMPACT-VOCAB-SUBHEAD-1: arbitrary-map compact lm_head (raw row pack + -INF scatter) exact parity & speedup.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static const int64_t V = 248320, K = 49152, D = 2048, N = 8;

static double compute(ggml_cgraph * g, int reps) {
    ggml_cplan plan = ggml_graph_plan(g, 4, nullptr);
    std::vector<uint8_t> ws(plan.work_size + 1); plan.work_data = ws.data();
    ggml_graph_compute(g, &plan);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) ggml_graph_compute(g, &plan);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / std::max(reps, 1);
}

int main() {
    std::mt19937 rng(1); std::normal_distribution<float> nd(0, 0.05f);
    std::vector<float> w((size_t) V * D), x(D * N);
    for (auto & v : w) v = nd(rng);
    for (auto & v : x) v = nd(rng) * 10;
    std::vector<int32_t> ids(V); std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng); ids.resize(K);               // arbitrary non-contiguous map
    int fail = 0;
    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_F32 }) {
        ggml_init_params ip = { (size_t) 4 << 30, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * W = ggml_new_tensor_2d(ctx, t, D, V);
        if (t == GGML_TYPE_F32) memcpy(W->data, w.data(), ggml_nbytes(W));
        else ggml_quantize_chunk(t, w.data(), W->data, 0, V, D, nullptr);
        ggml_tensor * Wc = ggml_new_tensor_2d(ctx, t, D, K);                 // raw-byte row pack
        for (int64_t i = 0; i < K; i++) memcpy((char *) Wc->data + i * Wc->nb[1], (char *) W->data + ids[i] * W->nb[1], W->nb[1]);
        ggml_tensor * I = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, K); memcpy(I->data, ids.data(), K * 4);
        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, N); memcpy(X->data, x.data(), D * N * 4);
        ggml_tensor * Yf = ggml_mul_mat(ctx, W, X);
        ggml_tensor * c  = ggml_mul_mat(ctx, Wc, X);
        ggml_tensor * ct = ggml_cont(ctx, ggml_transpose(ctx, c));
        ggml_tensor * fl = ggml_set_rows(ctx, ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, V), -INFINITY), ct, I);
        ggml_tensor * Yc = ggml_cont(ctx, ggml_transpose(ctx, fl));
        ggml_cgraph * gf = ggml_new_graph(ctx); ggml_build_forward_expand(gf, Yf);
        ggml_cgraph * gc = ggml_new_graph(ctx); ggml_build_forward_expand(gc, Yc);
        double mf = compute(gf, 3), mc = compute(gc, 3);
        const float * f = (const float *) Yf->data, * y = (const float *) Yc->data;
        std::vector<uint8_t> in(V, 0); for (auto i : ids) in[i] = 1;
        double err = 0; int64_t bad = 0;
        for (int64_t n = 0; n < N; n++) for (int64_t v = 0; v < V; v++) {
            if (in[v]) err = std::max(err, (double) std::fabs(f[n*V + v] - y[n*V + v]));
            else if (!(std::isinf(y[n*V + v]) && y[n*V + v] < 0)) bad++;
        }
        printf("%-5s: max_abs_err=%.6f non_oov_inf_violations=%lld full=%.2fms compact=%.2fms speedup=%.2fx\n",
               ggml_type_name(t), err, (long long) bad, mf, mc, mf / mc);
        if (err != 0.0 || bad) { printf("FAIL parity\n"); fail = 1; }
        ggml_free(ctx);
    }
    printf(fail ? "FAIL\n" : "PASS\n");
    return fail;
}
