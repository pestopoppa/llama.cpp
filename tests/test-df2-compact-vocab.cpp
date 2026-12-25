// DF2-COMPACT-VOCAB-SUBHEAD-1: compact top-K lm_head parity, remap roundtrip, CPU speedup.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static const int64_t V = 248320, K = 49152, D = 2048, N = 8;

static std::vector<float> run(ggml_type t, const std::vector<float> & w, const std::vector<float> & x, int64_t rows, int64_t row0, double * ms, int reps) {
    ggml_init_params ip = { 64u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, t, D, V);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, N);
    ggml_tensor * sub = ggml_view_2d(ctx, W, D, rows, W->nb[1], row0 * W->nb[1]);
    ggml_tensor * Y = ggml_mul_mat(ctx, sub, X);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, Y);
    ggml_backend_buffer_t buf = nullptr; (void) buf;
    std::vector<uint8_t> wd(ggml_nbytes(W));
    if (t == GGML_TYPE_F32) { std::copy((uint8_t*)w.data(), (uint8_t*)w.data() + wd.size(), wd.begin()); }
    else for (int64_t r = 0; r < V; r++) ggml_get_type_traits(t)->from_float_ref(w.data() + r*D, wd.data() + r*W->nb[1], D);
    W->data = wd.data(); sub->data = wd.data() + row0 * W->nb[1]; X->data = (void *) x.data();
    std::vector<float> out(rows * N); Y->data = out.data();
    std::vector<uint8_t> wk(1 << 26);
    ggml_cplan plan = ggml_graph_plan(g, 4, nullptr);
    std::vector<uint8_t> ws(plan.work_size); plan.work_data = ws.data();
    ggml_graph_compute(g, &plan);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) ggml_graph_compute(g, &plan);
    *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / std::max(reps, 1);
    ggml_free(ctx);
    return out;
}

int main() {
    std::mt19937 rng(1); std::normal_distribution<float> nd(0, 0.05f);
    std::vector<float> w((size_t) V * D), x(D * N);
    for (auto & v : w) v = nd(rng);
    for (auto & v : x) v = nd(rng) * 10;
    int fail = 0;
    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        double mf, mc;
        auto full = run(t, w, x, V, 0, &mf, 5);
        auto comp = run(t, w, x, K, 0, &mc, 5);
        double err = 0;
        for (int64_t n = 0; n < N; n++) for (int64_t r = 0; r < K; r++) err = std::max(err, (double) std::fabs(full[n*V + r] - comp[n*K + r]));
        printf("%s: max_abs_err=%.3g full=%.3fms compact=%.3fms speedup=%.2fx\n", ggml_type_name(t), err, mf, mc, mf / mc);
        if (err > 1e-5) { printf("FAIL parity\n"); fail = 1; }
    }
    // remap roundtrip + OOV
    std::vector<int32_t> map(K); for (int i = 0; i < K; i++) map[i] = (int32_t) ((i * 5ull) % V);
    std::vector<int32_t> inv(V, -1); for (int i = 0; i < K; i++) inv[map[i]] = i;
    for (int i = 0; i < K; i++) if (inv[map[i]] != i) fail = 1;
    int oov = 0; for (int v = 0; v < V; v++) if (inv[v] < 0) oov++;  // OOV tokens: never drafted, verified by full-vocab target
    printf("remap roundtrip ok=%d oov=%d\n", !fail, oov);
    printf(fail ? "FAIL\n" : "PASS\n");
    return fail;
}
