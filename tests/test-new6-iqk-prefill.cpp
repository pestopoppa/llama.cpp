// NEW-6 IQK prefill test: full ggml_mul_mat dispatch (incl. iqk_mul_mat) A/B under env toggles.
//   (a) GGML_IQK_IQ_FUNC16=0 vs 1 on IQ4_XS / IQ3_S (GGML_IQK=1, GGML_IQK_DEQUANT=0), N in {16,24,32}.
//   (b) GGML_IQK_IQ23_REPACK=0 vs 1 on IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS, N in {32,64}.
// Every configuration runs in a fresh fork()ed child (setenv before first ggml use) so the
// function-local static env caches are re-evaluated per mode. Results come back via a pipe.

#include "ggml.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

static int g_fail = 0;
#define NEW6_CHECK(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "NEW6 FAIL [%s:%d] %s: ", __FILE__, __LINE__, #cond); \
        std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); \
        ++g_fail; \
    } \
} while (0)

using EnvList = std::vector<std::pair<const char *, const char *>>;

struct RunResult {
    bool ok = false;
    double ms = 0.0;           // best-of-reps per-call time
    std::vector<float> out;    // N x M
};

static bool write_all(int fd, const void * p, size_t n) {
    const char * c = (const char *) p;
    while (n) { ssize_t w = write(fd, c, n); if (w <= 0) return false; c += w; n -= (size_t) w; }
    return true;
}
static bool read_all(int fd, void * p, size_t n) {
    char * c = (char *) p;
    while (n) { ssize_t r = read(fd, c, n); if (r <= 0) return false; c += r; n -= (size_t) r; }
    return true;
}

// Child body: builds W (M x K, quantized type) * X (K x N, f32) and computes it.
static int child_compute(int fd, ggml_type type, int K, int M, int N, int nth, int reps) {
    std::mt19937 rng(1234u + (unsigned) K * 7u + (unsigned) M);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> wf((size_t) M * K), xf((size_t) K * N), imat((size_t) K, 1.0f);
    for (auto & v : wf) v = dist(rng);
    for (auto & v : xf) v = dist(rng);

    const size_t wbytes = ggml_row_size(type, K) * M;
    ggml_init_params ip = { wbytes + xf.size() * 4 + (size_t) M * N * 4 + 16u * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return 2;
    ggml_tensor * W = ggml_new_tensor_2d(ctx, type, K, M);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_quantize_chunk(type, wf.data(), W->data, 0, M, K, imat.data());
    std::memcpy(X->data, xf.data(), xf.size() * sizeof(float));
    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);

    if (ggml_graph_compute_with_ctx(ctx, gf, nth) != GGML_STATUS_SUCCESS) { ggml_free(ctx); return 3; }
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    const size_t n = (size_t) M * N;
    bool ok = write_all(fd, &best, sizeof(best)) && write_all(fd, Y->data, n * sizeof(float));
    ggml_free(ctx);
    return ok ? 0 : 4;
}

static RunResult run_mode(const EnvList & env, ggml_type type, int K, int M, int N, int nth, int reps) {
    RunResult res;
    int p[2];
    if (pipe(p) != 0) return res;
    pid_t pid = fork();
    if (pid < 0) { close(p[0]); close(p[1]); return res; }
    if (pid == 0) {
        close(p[0]);
        for (auto & e : env) setenv(e.first, e.second, 1);
        int rc = child_compute(p[1], type, K, M, N, nth, reps);
        close(p[1]);
        _exit(rc);
    }
    close(p[1]);
    res.out.resize((size_t) M * N);
    bool ok = read_all(p[0], &res.ms, sizeof(res.ms)) &&
              read_all(p[0], res.out.data(), res.out.size() * sizeof(float));
    close(p[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    res.ok = ok && WIFEXITED(st) && WEXITSTATUS(st) == 0;
    return res;
}

struct ErrStats { double max_abs = 0, rms_ref = 0, max_rel = 0; bool finite = true; };

static ErrStats compare(const std::vector<float> & ref, const std::vector<float> & got) {
    ErrStats s;
    double ss = 0, max_ref = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) s.finite = false;
        s.max_abs = std::max(s.max_abs, (double) std::fabs(ref[i] - got[i]));
        ss += (double) ref[i] * ref[i];
        max_ref = std::max(max_ref, (double) std::fabs(ref[i]));
    }
    s.rms_ref = std::sqrt(ss / std::max<size_t>(1, ref.size()));
    s.max_rel = s.max_abs / std::max(1e-12, max_ref);
    return s;
}

int main() {
    // ---- NEW-6(a): func16 on IQ4_XS / IQ3_S ----
    {
        std::printf("== NEW-6(a) GGML_IQK_IQ_FUNC16 (IQ4_XS, IQ3_S) ==\n");
        const ggml_type types[] = { GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S };
        for (ggml_type t : types) {
            EnvList off = { {"GGML_IQK", "1"}, {"GGML_IQK_DEQUANT", "0"}, {"GGML_IQK_IQ_FUNC16", "0"} };
            EnvList on  = { {"GGML_IQK", "1"}, {"GGML_IQK_DEQUANT", "0"}, {"GGML_IQK_IQ_FUNC16", "1"} };
            for (int N : {16, 24, 32}) {
                RunResult a = run_mode(off, t, 1024, 64, N, 1, 1);
                RunResult b = run_mode(on,  t, 1024, 64, N, 1, 1);
                NEW6_CHECK(a.ok && b.ok, "%s N=%d child failed", ggml_type_name(t), N);
                if (!(a.ok && b.ok)) continue;
                ErrStats e = compare(a.out, b.out);
                double r = e.max_abs / std::max(1e-12, e.rms_ref);
                std::printf("  %-7s K=1024 M=64 N=%2d max_abs=%.3e rms_ref=%.3e max_abs/rms=%.3e\n",
                            ggml_type_name(t), N, e.max_abs, e.rms_ref, r);
                NEW6_CHECK(e.finite && r < 2e-2, "%s N=%d max_abs/rms=%.3e", ggml_type_name(t), N, r);
            }
            RunResult a = run_mode(off, t, 2560, 256, 16, 1, 5);
            RunResult b = run_mode(on,  t, 2560, 256, 16, 1, 5);
            NEW6_CHECK(a.ok && b.ok, "%s bench child failed", ggml_type_name(t));
            if (a.ok && b.ok) {
                std::printf("  %-7s 1T K=2560 M=256 N=16: func16=0 %.3f ms, func16=1 %.3f ms, speedup %.2fx\n",
                            ggml_type_name(t), a.ms, b.ms, a.ms / b.ms);
            }
        }
    }
    // ---- NEW-6(b): Q8_K_R16 repack for IQ2/IQ3_XXS ----
    {
        std::printf("== NEW-6(b) GGML_IQK_IQ23_REPACK (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS) ==\n");
        const ggml_type types[] = { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS };
        EnvList off = { {"GGML_IQK", "1"}, {"GGML_IQK_IQ23_REPACK", "0"} };
        EnvList on  = { {"GGML_IQK", "1"}, {"GGML_IQK_IQ23_REPACK", "1"} };
        for (ggml_type t : types) {
            for (int N : {32, 64}) {
                RunResult a = run_mode(off, t, 1024, 64, N, 1, 3);
                RunResult b = run_mode(on,  t, 1024, 64, N, 1, 3);
                NEW6_CHECK(a.ok && b.ok, "%s N=%d child failed", ggml_type_name(t), N);
                if (!(a.ok && b.ok)) continue;
                ErrStats e = compare(a.out, b.out);
                std::printf("  %-8s K=1024 M=64 N=%2d max_abs=%.3e rel=%.3e  1T %.3f -> %.3f ms (%.2fx)\n",
                            ggml_type_name(t), N, e.max_abs, e.max_rel, a.ms, b.ms, a.ms / b.ms);
                NEW6_CHECK(e.finite && e.max_rel < 3e-2, "%s N=%d max_rel=%.3e (converter bug?)",
                           ggml_type_name(t), N, e.max_rel);
            }
        }
    }
    std::printf(g_fail ? "NEW6: %d FAILURE(S)\n" : "NEW6: ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
