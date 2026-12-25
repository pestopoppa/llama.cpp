// AK-IQ1M-GFX90A-MMQ-AND-Q10-IQK-1 (S2 Zen 5 CPU leg): parity + microbenchmark of the AVX-512 iqk Q1_0
// GEMV/GEMM path (GGML_IQK_Q1_0=1, default) against the stock row-wise ggml_vec_dot_q1_0_q8_0 path
// (GGML_IQK_Q1_0=0).
//
// GGML_IQK_Q1_0 is latched once per process, so the parent re-executes itself twice (=0 and =1) in
// --child mode; each child runs every MUL_MAT / MUL_MAT_ID case with identical seeded data, dumps the
// outputs to a file and prints its timings. The parent compares the dumps (NMSE / max |err| against the
// =0 legacy output) and reports the speedup.
//
//   test-q10-iqk-bench [--threads N] [--quick]      (exit 0 iff every case has nmse <= 1e-5)

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

struct Case {
    const char * op;   // "mm" or "mmid"
    int64_t k, m, ny;  // mm: ny = activation rows; mmid: ny = tokens
    int n_exp, n_used; // mmid only
};

std::vector<Case> make_cases(bool quick) {
    std::vector<Case> cs;
    const int64_t nys[] = {1, 2, 4, 7, 8, 16, 32, 64, 128, 512};
    const int64_t shapes[2][2] = {{2048, 1536}, {7168, 2048}};
    for (const auto & s : shapes) {
        for (int64_t ny : nys) {
            if (quick && ny > 64) continue;
            cs.push_back({"mm", s[0], s[1], ny, 0, 0});
        }
    }
    // DS41F-like expert routing (scaled-down expert count): MUL_MAT_ID over Q1_0 experts
    const int64_t ntoks[] = {1, 4, 32};
    for (const auto & s : shapes) {
        for (int64_t nt : ntoks) cs.push_back({"mmid", s[0], s[1], nt, 8, 4});
    }
    return cs;
}

void fill(std::vector<float> & v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & x : v) x = nd(rng);
}

// returns per-iteration seconds (best of reps), output appended to out
double run_case(const Case & c, int nthreads, std::vector<float> & out) {
    const bool is_id = std::strcmp(c.op, "mmid") == 0;
    const size_t wbytes = ggml_row_size(GGML_TYPE_Q1_0, c.k) * c.m * (is_id ? c.n_exp : 1);
    const size_t abytes = sizeof(float) * c.k * c.ny * (is_id ? c.n_used : 1);
    const size_t obytes = sizeof(float) * c.m * c.ny * (is_id ? c.n_used : 1);
    ggml_init_params ip = { wbytes + abytes * (2 + (size_t) nthreads) + obytes + 512ull * 1024 * 1024, nullptr, false }; // + graph work buffer (fork plans a large fixed scratch)
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w = is_id ? ggml_new_tensor_3d(ctx, GGML_TYPE_Q1_0, c.k, c.m, c.n_exp)
                            : ggml_new_tensor_2d(ctx, GGML_TYPE_Q1_0, c.k, c.m);
    {
        std::vector<float> wf((size_t) c.k * c.m);
        for (int64_t e = 0; e < (is_id ? c.n_exp : 1); ++e) {
            fill(wf, 1234u + (uint32_t) (c.k * 31 + c.m * 7 + e));
            ggml_quantize_chunk(GGML_TYPE_Q1_0, wf.data(), (char *) w->data + e * w->nb[2], 0, c.m, c.k, nullptr);
        }
    }
    ggml_tensor * out_t = nullptr;
    if (!is_id) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.ny);
        std::vector<float> xf((size_t) c.k * c.ny);
        fill(xf, 99u + (uint32_t) (c.k + c.ny));
        std::memcpy(x->data, xf.data(), xf.size() * sizeof(float));
        out_t = ggml_mul_mat(ctx, w, x);
    } else {
        // b: [k, n_used, n_tok] (one activation row per routed slot, like the gate/up after broadcast)
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, c.n_used, c.ny);
        std::vector<float> xf((size_t) c.k * c.n_used * c.ny);
        fill(xf, 77u + (uint32_t) (c.k + c.ny));
        std::memcpy(x->data, xf.data(), xf.size() * sizeof(float));
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_used, c.ny);
        std::mt19937 rng(4242u + (uint32_t) c.ny);
        for (int64_t t = 0; t < c.ny; ++t) {
            std::vector<int> perm(c.n_exp);
            for (int e = 0; e < c.n_exp; ++e) perm[e] = e;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int u = 0; u < c.n_used; ++u) ((int32_t *) ids->data)[t * c.n_used + u] = perm[u];
        }
        out_t = ggml_mul_mat_id(ctx, w, x, ids);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_t);

    ggml_graph_compute_with_ctx(ctx, gf, nthreads); // warm-up + result
    const size_t n_out = (size_t) ggml_nelements(out_t);
    out.insert(out.end(), (const float *) out_t->data, (const float *) out_t->data + n_out);

    using clk = std::chrono::steady_clock;
    double best = 1e30, total = 0.0;
    int reps = 0;
    while ((reps < 5 || total < 0.25) && reps < 2000) {
        const auto t0 = clk::now();
        ggml_graph_compute_with_ctx(ctx, gf, nthreads);
        const double dt = std::chrono::duration<double>(clk::now() - t0).count();
        best = std::min(best, dt);
        total += dt;
        ++reps;
    }
    ggml_free(ctx);
    return best;
}

int child_main(const char * path, int nthreads, bool quick) {
    const auto cs = make_cases(quick);
    std::vector<float> all;
    for (size_t i = 0; i < cs.size(); ++i) {
        const size_t before = all.size();
        const double t = run_case(cs[i], nthreads, all);
        printf("T %zu %zu %.9f\n", i, all.size() - before, t);
        fflush(stdout);
    }
    FILE * f = fopen(path, "wb");
    if (!f) return 2;
    fwrite(all.data(), sizeof(float), all.size(), f);
    fclose(f);
    return 0;
}

struct ChildResult {
    std::vector<double> t;
    std::vector<size_t> n;
    std::vector<float> data;
    bool ok = false;
};

ChildResult run_child(const char * self, int on, int nthreads, bool quick) {
    ChildResult r;
    char path[256];
    snprintf(path, sizeof(path), "/tmp/test-q10-iqk-bench.%d.%d.bin", (int) getpid(), on);
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "GGML_IQK_Q1_0=%d '%s' --child '%s' --threads %d%s", on, self, path, nthreads,
             quick ? " --quick" : "");
    FILE * p = popen(cmd, "r");
    if (!p) return r;
    char line[512];
    while (fgets(line, sizeof(line), p)) {
        size_t idx, cnt;
        double t;
        if (sscanf(line, "T %zu %zu %lf", &idx, &cnt, &t) == 3) {
            r.t.push_back(t);
            r.n.push_back(cnt);
        }
    }
    const int rc = pclose(p);
    if (rc != 0) return r;
    FILE * f = fopen(path, "rb");
    if (!f) return r;
    size_t total = 0;
    for (size_t c : r.n) total += c;
    r.data.resize(total);
    r.ok = fread(r.data.data(), sizeof(float), total, f) == total;
    fclose(f);
    remove(path);
    return r;
}

} // namespace

int main(int argc, char ** argv) {
    int nthreads = 4;
    bool quick = false;
    const char * child = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--quick")) quick = true;
        else if (!strcmp(argv[i], "--child") && i + 1 < argc) child = argv[++i];
    }
    if (child) return child_main(child, nthreads, quick);

    const char * self = "/proc/self/exe";
    char exe[4096];
    const ssize_t ln = readlink(self, exe, sizeof(exe) - 1);
    if (ln > 0) { exe[ln] = '\0'; self = exe; }

    printf("test-q10-iqk-bench: GGML_IQK_Q1_0=1 (iqk AVX-512 ZMM) vs =0 (stock ggml_vec_dot_q1_0_q8_0), %d threads\n", nthreads);
    const ChildResult off = run_child(self, 0, nthreads, quick);
    const ChildResult on  = run_child(self, 1, nthreads, quick);
    const auto cs = make_cases(quick);
    if (!off.ok || !on.ok || off.n.size() != cs.size() || on.n != off.n) {
        fprintf(stderr, "FAIL: child run failed (off.ok=%d on.ok=%d)\n", off.ok, on.ok);
        return 1;
    }

    const double nmse_tol = 1e-5;
    bool pass = true;
    double worst_nmse = 0.0, worst_abs = 0.0;
    printf("%-5s %6s %6s %5s | %12s %12s | %11s %11s %8s\n", "op", "k", "m", "ny", "nmse", "max_abs_err",
           "legacy_us", "iqk_us", "speedup");
    size_t off_i = 0;
    for (size_t i = 0; i < cs.size(); ++i) {
        const size_t n = off.n[i];
        double se = 0.0, sr = 0.0, mabs = 0.0;
        for (size_t j = 0; j < n; ++j) {
            const double a = on.data[off_i + j], b = off.data[off_i + j];
            se += (a - b) * (a - b);
            sr += b * b;
            mabs = std::max(mabs, std::fabs(a - b));
        }
        off_i += n;
        const double nmse = sr > 0 ? se / sr : se;
        const bool ok = std::isfinite(nmse) && nmse <= nmse_tol;
        pass = pass && ok;
        worst_nmse = std::max(worst_nmse, nmse);
        worst_abs  = std::max(worst_abs, mabs);
        printf("%-5s %6" PRId64 " %6" PRId64 " %5" PRId64 " | %12.3e %12.3e | %11.1f %11.1f %7.2fx %s\n",
               cs[i].op, cs[i].k, cs[i].m, cs[i].ny, nmse, mabs, off.t[i] * 1e6, on.t[i] * 1e6,
               off.t[i] / on.t[i], ok ? "" : "FAIL");
    }
    printf("worst nmse = %.3e (tol %.0e), worst max_abs_err = %.3e -> %s\n", worst_nmse, nmse_tol, worst_abs,
           pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
