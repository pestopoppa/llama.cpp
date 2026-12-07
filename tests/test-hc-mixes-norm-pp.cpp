// RMS_NORM(x [K, M]) -> MUL_MAT(W [K, N], norm) CPU fusion for prompt batches (GGML_CPU_HC_MIXES_NORM_PP).
// The unfused reference is the same graph with the norm flagged as an output, which the matcher must reject.
// Whether the fusion ran is read off the norm buffer: the fused path never writes it.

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

static const float SENTINEL = 12345.0f;
static const float EPS      = 1e-6f;

enum norm_use { SINGLE, OUTPUT, TWO_READERS };

struct model {
    ggml_context * ctx;
    ggml_tensor  * x;
    ggml_tensor  * w;
    ggml_tensor  * norm;
    ggml_tensor  * out;
    ggml_cgraph  * gf;
    bool           norm_written;
    double         ms;
};

static model build(int64_t K, int64_t N, int64_t M, ggml_type wtype, norm_use use) {
    model m = {};
    const size_t data = (size_t) (K * M * 4 * 3 + K * N * 4 + N * M * 4);
    ggml_init_params ip = { data + 32 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, nullptr, false };
    m.ctx  = ggml_init(ip);
    m.x    = ggml_new_tensor_2d(m.ctx, GGML_TYPE_F32, K, M);
    m.w    = ggml_new_tensor_2d(m.ctx, wtype, K, N);
    m.norm = ggml_rms_norm(m.ctx, m.x, EPS);
    m.out  = ggml_mul_mat(m.ctx, m.w, m.norm);
    m.gf   = ggml_new_graph(m.ctx);
    if (use == OUTPUT) {
        ggml_set_output(m.norm);
    }
    ggml_build_forward_expand(m.gf, m.out);
    if (use == TWO_READERS) {
        ggml_build_forward_expand(m.gf, ggml_scale(m.ctx, m.norm, 2.0f));
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    float * x = (float *) m.x->data;
    for (int64_t t = 0; t < M; ++t) {
        const float mag = 0.01f * (float) (1 + t % 300);
        for (int64_t i = 0; i < K; ++i) {
            x[t * K + i] = mag * dist(rng);
        }
    }
    for (int64_t i = 0; i < K * N; ++i) {
        const float v = 0.01f * dist(rng);
        if (wtype == GGML_TYPE_F16) {
            ((ggml_fp16_t *) m.w->data)[i] = ggml_fp32_to_fp16(v);
        } else {
            ((float *) m.w->data)[i] = v;
        }
    }
    return m;
}

static bool compute(model & m, ggml_backend_t backend, int nth, int reps) {
    ggml_backend_cpu_set_n_threads(backend, nth);
    float * nd = (float *) m.norm->data;
    std::fill(nd, nd + ggml_nelements(m.norm), SENTINEL);
    std::vector<double> t;
    const int64_t t_warm = ggml_time_us() + 100000; // let the worker threads and core clocks settle
    while ((int) t.size() < reps) {
        const int64_t t0 = ggml_time_us();
        if (ggml_backend_graph_compute(backend, m.gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        if (t0 >= t_warm) {
            t.push_back((ggml_time_us() - t0) / 1000.0);
        }
    }
    std::sort(t.begin(), t.end());
    m.ms = t[t.size() / 2];
    m.norm_written = false;
    for (int64_t i = 0; i < ggml_nelements(m.norm); ++i) {
        m.norm_written = m.norm_written || nd[i] != SENTINEL;
    }
    return true;
}

static double max_diff(const model & a, const model & b) {
    double diff = 0.0;
    for (int64_t i = 0; i < ggml_nelements(a.out); ++i) {
        const double d = std::fabs((double) ((float *) a.out->data)[i] - ((float *) b.out->data)[i]);
        diff = std::isfinite(d) ? std::max(diff, d) : INFINITY;
    }
    return diff;
}

// max |out - FP64 reference|; about 1e-3 for F16 weights, where MUL_MAT rounds the norm to F16
static double err_f64(const model & m) {
    const int64_t K = m.x->ne[0], M = m.x->ne[1], N = m.w->ne[1];
    double err = 0.0;
    for (int64_t t = 0; t < M; ++t) {
        const float * x = (const float *) m.x->data + t * K;
        double ss = 0.0;
        for (int64_t i = 0; i < K; ++i) {
            ss += (double) x[i] * x[i];
        }
        const double scale = 1.0 / std::sqrt(ss / K + EPS);
        for (int64_t r = 0; r < N; ++r) {
            double s = 0.0;
            for (int64_t i = 0; i < K; ++i) {
                const float w = m.w->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((ggml_fp16_t *) m.w->data)[r * K + i])
                                                           : ((float *) m.w->data)[r * K + i];
                s += (double) w * x[i];
            }
            const double e = std::fabs(s * scale - ((float *) m.out->data)[t * N + r]);
            err = std::isfinite(e) ? std::max(err, e) : INFINITY;
        }
    }
    return err;
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();

    auto enabled = [](const char * name) {
        const char * e = getenv(name);
        return e == nullptr || strcmp(e, "0") != 0;
    };
    const bool fuse = enabled("GGML_CPU_HC_MIXES_NORM_FUSE") && !(getenv("GGML_CPU_DISABLE_FUSION") && atoi(getenv("GGML_CPU_DISABLE_FUSION")) == 1);
    const bool pp   = fuse && enabled("GGML_CPU_HC_MIXES_NORM_PP") && ggml_cpu_has_avx512();

    struct shape { int64_t K, N, M; ggml_type type; bool pp_shape; };
    const shape shapes[] = {
        { 20480, 24,   33, GGML_TYPE_F16, true  }, // DS41F
        { 20480, 24,   64, GGML_TYPE_F16, true  },
        { 20480, 24,  512, GGML_TYPE_F16, true  },
        { 20480, 24,   64, GGML_TYPE_F32, true  },
        {  1040,  1,   35, GGML_TYPE_F16, true  }, // short last k block, row/token remainders
        {   528,  5,   37, GGML_TYPE_F16, true  },
        {  2064, 23,   38, GGML_TYPE_F32, true  },
        {  4096, 64,   39, GGML_TYPE_F16, true  },
        {    16, 10, 4096, GGML_TYPE_F16, true  },
        {    16, 10, 4097, GGML_TYPE_F16, false }, // rejected: too many tokens
        {  1030, 24,   64, GGML_TYPE_F16, false }, // rejected: K % 16
        {  1024, 65,   64, GGML_TYPE_F16, false }, // rejected: too many rows
    };

    int n_pass = 0, n_test = 0;
    printf("%6s %3s %5s %4s %3s  %9s %9s %7s  %9s %9s %9s  fused\n",
            "K", "N", "M", "W", "nth", "before_ms", "after_ms", "speedup", "max_diff", "f64_befor", "f64_after");
    for (const shape & s : shapes) {
        model ref = build(s.K, s.N, s.M, s.type, OUTPUT);
        model fus = build(s.K, s.N, s.M, s.type, SINGLE);
        for (int nth : { 1, 8, 48 }) {
            const int reps = 51;
            bool ok = compute(ref, backend, nth, reps) && compute(fus, backend, nth, reps);
            const double diff = max_diff(ref, fus);
            const double e_ref = err_f64(ref), e_fus = err_f64(fus);
            const bool fused = !fus.norm_written;
            const bool acc_ok = fused ? (e_fus <= 1e-5 && e_fus <= e_ref + 1e-5 && (e_ref > 1e-5 || diff <= 1e-5))
                                      : (diff <= 1e-5 && e_fus <= e_ref + 1e-5);
            ok = ok && ref.norm_written && fused == (pp && s.pp_shape) && acc_ok;
            printf("%6d %3d %5d %4s %3d  %9.3f %9.3f %6.2fx  %9.2e %9.2e %9.2e  %d %s\n",
                    (int) s.K, (int) s.N, (int) s.M, ggml_type_name(s.type), nth, ref.ms, fus.ms, ref.ms / fus.ms,
                    diff, e_ref, e_fus, fused, ok ? "OK" : "FAIL");
            n_pass += ok;
            n_test++;
        }
        ggml_free(ref.ctx);
        ggml_free(fus.ctx);
    }

    // a second reader of the norm must keep it materialized
    {
        model ref = build(20480, 24, 64, GGML_TYPE_F16, OUTPUT);
        model two = build(20480, 24, 64, GGML_TYPE_F16, TWO_READERS);
        const bool ok = compute(ref, backend, 8, 1) && compute(two, backend, 8, 1) &&
            two.norm_written && max_diff(ref, two) == 0.0;
        printf("two readers: norm written=%d %s\n", two.norm_written, ok ? "OK" : "FAIL");
        n_pass += ok;
        n_test++;
        ggml_free(ref.ctx);
        ggml_free(two.ctx);
    }

    ggml_backend_free(backend);
    printf("%d/%d tests passed\n", n_pass, n_test);
    return n_pass == n_test ? 0 : 1;
}
