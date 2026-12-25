// Fused RMS_NORM -> MUL_MAT(Q8_0) (GGML_CPU_HC_MIXES_Q8_FUSED) parity vs unfused graph + microbench.
// Unfused reference = same graph with norm flagged output (fusion rejected). Run with env =0/1 for ABBA timing.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static const float EPS = 1e-6f;
struct model { ggml_context * ctx; ggml_tensor *x, *w, *norm, *out; ggml_cgraph * gf; };

static model build(int64_t K, int64_t N, int64_t M, bool output, float xmag, std::mt19937 & rng) {
    model m = {};
    ggml_init_params ip = { (size_t) (K*M*4*3 + K*N*4 + N*M*4) + 32*ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, false };
    m.ctx = ggml_init(ip);
    m.x = ggml_new_tensor_2d(m.ctx, GGML_TYPE_F32, K, M);
    m.w = ggml_new_tensor_2d(m.ctx, GGML_TYPE_Q8_0, K, N);
    m.norm = ggml_rms_norm(m.ctx, m.x, EPS);
    m.out = ggml_mul_mat(m.ctx, m.w, m.norm);
    m.gf = ggml_new_graph(m.ctx);
    if (output) ggml_set_output(m.norm);
    ggml_build_forward_expand(m.gf, m.out);
    std::normal_distribution<float> d(0.f, 1.f);
    float * x = (float *) m.x->data;
    for (int64_t i = 0; i < K*M; ++i) x[i] = xmag * d(rng);
    std::vector<float> wf(K*N);
    for (auto & v : wf) v = 0.05f * d(rng);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), m.w->data, 0, N, K, nullptr);
    return m;
}

static double run(model & m, ggml_backend_t be, int nth, int reps) {
    ggml_backend_cpu_set_n_threads(be, nth);
    std::vector<double> t;
    for (int i = 0; i < reps + 20; ++i) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_graph_compute(be, m.gf);
        if (i >= 20) t.push_back((double) (ggml_time_us() - t0));
    }
    std::sort(t.begin(), t.end());
    return t[t.size()/2];
}

int main() {
    ggml_backend_t be = ggml_backend_cpu_init();
    std::mt19937 rng(1);
    const int nth = 8;
    int fail = 0, n = 0;
    double worst_abs = 0, worst_rel = 0;
    struct sc { const char * n; float mag; };
    const sc scs[] = { {"normal", 1.f}, {"zero", 0.f}, {"tiny", 1e-20f}, {"huge", 1e18f} };
    for (int64_t K : {4096, 20480}) for (int64_t N : {1, 8, 24, 64}) for (int64_t M : {1, 2, 4, 5, 8, 16, 32}) for (const sc & s : scs) {
        model a = build(K, N, M, true, s.mag, rng);
        model b = build(K, N, M, false, s.mag, rng);
        memcpy(b.x->data, a.x->data, ggml_nbytes(a.x));
        memcpy(b.w->data, a.w->data, ggml_nbytes(a.w));
        ggml_backend_cpu_set_n_threads(be, nth);
        ggml_backend_graph_compute(be, a.gf);
        ggml_backend_graph_compute(be, b.gf);
        double ma = 0, mr = 0, mx = 0;
        for (int64_t i = 0; i < N*M; ++i) {
            const double u = ((float *) a.out->data)[i], f = ((float *) b.out->data)[i];
            double e = std::isfinite(f) ? std::fabs(u - f) : INFINITY;
            ma = std::max(ma, e); mx = std::max(mx, std::fabs(u));
        }
        mr = ma / std::max(mx, 1e-30);
        const bool ok = ma == 0 || mr < 2e-3 || (mx < 1e-6 && ma < 1e-6);
        worst_abs = std::max(worst_abs, ma); if (mx > 1e-6) worst_rel = std::max(worst_rel, mr);
        if (!ok) { printf("FAIL K=%d N=%d M=%d %s abs=%.3e rel=%.3e\n", (int) K, (int) N, (int) M, s.n, ma, mr); fail++; }
        n++;
        ggml_free(a.ctx); ggml_free(b.ctx);
    }
    printf("parity: %d/%d ok, worst abs=%.3e worst rel=%.3e (FUSED=%s)\n", n - fail, n, worst_abs, worst_rel,
           getenv("GGML_CPU_HC_MIXES_Q8_FUSED") ? getenv("GGML_CPU_HC_MIXES_Q8_FUSED") : "default");
    for (int64_t M : {1, 4, 32}) {
        model b = build(20480, 24, M, false, 1.f, rng);
        printf("bench K=20480 N=24 nt=%d nth=%d: %.2f us/call (graph)\n", (int) M, nth, run(b, be, nth, 2000));
        ggml_free(b.ctx);
    }
    ggml_backend_free(be);
    return fail ? 1 : 0;
}
