// ROPE-1M-PHASE-PRECISION-1: GGML_OP_ROPE at 64K..2M positions vs the shared FP64 oracle.
//
// CPU variant: GGML_CPU_ROPE_FP64=0 (legacy fp32 recurrence, must reproduce the large error) vs =1 (fp64, <= 1e-5).
// Adapted from the HIP test. The parent process re-runs itself once per GGML_CPU_ROPE_FP64 mode (the backend caches the variable on first use),
// so one invocation reports fp32 (legacy, must show >0.1 error) vs fp64 (asserted <= 1e-5). Each child runs NORMAL / NEOX /
// MROPE / IMROPE / VISION x {plain, YaRN, freq_factors} x bases {1e4, 1e6, 1e7} x n_dims {64..512}, plus fused callers
// ROPE+VIEW+SET_ROWS and RMS_NORM+MUL+ROPE_MULTI, on the CPU backend. ROPE1M_THREADS=n sets CPU threads.
//
// usage: test-rope-1m-precision-cpu                      both modes (child processes)
//        test-rope-1m-precision-cpu --child <fp32|fp64>  one mode in-process

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

// shared Stage-0 oracle; tests/CMakeLists.txt adds LLAMA_ROPE_FP64_ORACLE_DIR to the include path
#include "rope_fp64_oracle.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

static constexpr double TOL      = 1e-5;
static constexpr int    EXIT_SKIP = 77;

static const int32_t POSITIONS[] = {
    65536, 262144, 1048576, 2097152,                   // fixed
    1048571, 1048575, 1048577, 1048579, 1048583,       // held-out neighbours of 1M
    2097143, 2097151, 2097153, 2097159,                // held-out neighbours of 2M
};
static constexpr int N_TOK  = (int) (sizeof(POSITIONS) / sizeof(POSITIONS[0]));
static constexpr int N_HEAD = 2;

static constexpr int   N_CTX_ORIG = 262144;
static constexpr float BETA_FAST  = 32.0f;
static constexpr float BETA_SLOW  = 1.0f;

enum variant { V_PLAIN, V_YARN, V_FF };
static const char * variant_name(int v) { return v == V_PLAIN ? "plain" : v == V_YARN ? "yarn" : "ff"; }

static const char * mode_name(int m) {
    switch (m) {
        case GGML_ROPE_TYPE_NORMAL: return "NORMAL";
        case GGML_ROPE_TYPE_NEOX:   return "NEOX";
        case GGML_ROPE_TYPE_MROPE:  return "MROPE";
        case GGML_ROPE_TYPE_IMROPE: return "IMROPE";
        case GGML_ROPE_TYPE_VISION: return "VISION";
    }
    return "?";
}

struct rope_case {
    int   mode;
    int   variant;
    float base;
    int   n_dims;     // op n_dims (VISION: ne0 = 2 * n_dims)
    int   sections[4];
    float freq_scale, ext_factor, attn_factor;
    std::vector<float> ff;   // empty = no freq_factors
};

static rope_case make_case(int mode, int variant, float base, int n_dims) {
    rope_case c{};
    c.mode = mode; c.variant = variant; c.base = base; c.n_dims = n_dims;
    const int h = n_dims / 2;
    if (mode == GGML_ROPE_TYPE_VISION) {
        c.sections[0] = h; c.sections[1] = h;          // n_dims pairs: t on [0, h), h on [h, 2h), exponent reset per section
    } else if (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) {
        c.sections[0] = h / 2; c.sections[1] = h / 4; c.sections[2] = h - h / 2 - h / 4;
    }
    c.freq_scale  = variant == V_YARN ? 0.25f : 1.0f;
    c.ext_factor  = variant == V_YARN ? 1.0f  : 0.0f;
    c.attn_factor = 1.0f;
    if (variant == V_FF) {
        const int n_ff = mode == GGML_ROPE_TYPE_VISION ? n_dims : h;   // the vision kernel reads ff[i0/2] for i0 < ne0
        c.ff.resize(n_ff);
        for (int i = 0; i < n_ff; ++i) {
            c.ff[i] = (float) (1.0 + 7.0 * i / (n_ff - 1));            // llama3-style 1..8
        }
    }
    return c;
}

static void positions4(int32_t p, int64_t out[4]) {
    out[0] = p; out[1] = p + 3; out[2] = p + 7; out[3] = p + 11;
}

static rope_oracle::Params oracle_params(const rope_case & c, std::vector<double> & ffd) {
    rope_oracle::Params p;
    p.mode        = c.mode;
    p.n_dims      = c.n_dims;
    p.freq_base   = c.base;
    p.freq_scale  = c.freq_scale;
    p.ext_factor  = c.ext_factor;
    p.attn_factor = c.attn_factor;
    p.beta_fast   = BETA_FAST;
    p.beta_slow   = BETA_SLOW;
    p.n_ctx_orig  = N_CTX_ORIG;
    for (int k = 0; k < 4; ++k) p.sections[k] = c.sections[k];
    ffd.assign(c.ff.begin(), c.ff.end());
    p.freq_factors = ffd.empty() ? nullptr : ffd.data();
    return p;
}

// FP64 reference for one row (ne0 elements), x in place.
// NORMAL / NEOX / MROPE / IMROPE: rope_oracle::apply. VISION: the shared oracle rotates only n_dims/2 pairs without the
// per-section exponent reset, so ggml's vision semantics (n_dims pairs (i, i + n_dims), p = index inside the t / h
// section, ramp on the global pair index) are spelled out here with the oracle's FP64 corr_dims / YaRN formulas.
static void reference_row(const rope_case & c, int32_t pos, double * x) {
    std::vector<double> ffd;
    rope_oracle::Params p = oracle_params(c, ffd);
    int64_t ps[4];
    positions4(pos, ps);
    if (c.mode != GGML_ROPE_TYPE_VISION) {
        rope_oracle::apply(p, ps, x);
        return;
    }
    double cd[2];
    rope_oracle::corr_dims(p, cd);
    const int sd = c.sections[0] + c.sections[1];
    for (int i = 0; i < c.n_dims; ++i) {
        const int sec = i % sd;
        int64_t pv = 0;
        int     e  = 0;
        if (sec < c.sections[0]) { e = sec;                 pv = ps[0]; }
        else                     { e = sec - c.sections[0]; pv = ps[1]; }
        const double ff = ffd.empty() ? 1.0 : ffd[i];
        const double te = (double) pv * std::pow(p.freq_base, -2.0 * e / c.n_dims) / ff;
        double th = p.freq_scale * te, ms = p.attn_factor;
        if (p.ext_factor != 0.0) {
            const double y   = (i - cd[0]) / std::max(0.001, cd[1] - cd[0]);
            const double mix = (1.0 - std::min(1.0, std::max(0.0, y))) * p.ext_factor;
            th = th * (1 - mix) + te * mix;
            ms *= 1.0 + 0.1 * std::log(1.0 / p.freq_scale);
        }
        const double cs = std::cos(th) * ms, sn = std::sin(th) * ms;
        const double x0 = x[i], x1 = x[i + c.n_dims];
        x[i]            = x0 * cs - x1 * sn;
        x[i + c.n_dims] = x0 * sn + x1 * cs;
    }
}

// ggml (FP32) and oracle (FP64) corr_dims must agree, else a YaRN ramp shift would be charged to phase precision
static bool corr_dims_agree(const rope_case & c) {
    float cf[2];
    ggml_rope_yarn_corr_dims(c.n_dims, N_CTX_ORIG, c.base, BETA_FAST, BETA_SLOW, cf);
    std::vector<double> ffd;
    const rope_oracle::Params p = oracle_params(c, ffd);
    double cd[2];
    rope_oracle::corr_dims(p, cd);
    return (double) cf[0] == cd[0] && (double) cf[1] == cd[1];
}

struct runner {
    ggml_backend_t backend = nullptr;
    bool           is_cpu  = true;

    ggml_context * ctx = nullptr;
    ggml_cgraph *  gf  = nullptr;

    void begin() {
        ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        gf  = ggml_new_graph(ctx);
    }
    // allocates, uploads via the callback, computes, returns the buffer (caller frees after reading)
    template <typename F>
    ggml_backend_buffer_t run(ggml_tensor * out, F && upload) {
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf != nullptr);
        upload();
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        return buf;
    }
    void end(ggml_backend_buffer_t buf) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ctx = nullptr;
    }
};

static std::vector<float> rand_vec(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto & e : v) e = d(rng);
    return v;
}

static std::vector<int32_t> pos_vec(bool multi) {
    std::vector<int32_t> v(multi ? 4 * N_TOK : N_TOK);
    for (int t = 0; t < N_TOK; ++t) {
        int64_t p4[4];
        positions4(POSITIONS[t], p4);
        if (multi) {
            for (int k = 0; k < 4; ++k) v[t + k * N_TOK] = (int32_t) p4[k];
        } else {
            v[t] = POSITIONS[t];
        }
    }
    return v;
}

// plain GGML_OP_ROPE (or ROPE+VIEW+SET_ROWS when set_rows): returns max abs error vs the FP64 reference
static double run_rope_case(runner & r, const rope_case & c, bool set_rows) {
    const bool multi = c.mode == GGML_ROPE_TYPE_MROPE || c.mode == GGML_ROPE_TYPE_IMROPE || c.mode == GGML_ROPE_TYPE_VISION;
    const int  ne0   = c.mode == GGML_ROPE_TYPE_VISION ? 2 * c.n_dims : c.n_dims;

    r.begin();
    ggml_tensor * x   = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, ne0, N_HEAD, N_TOK);
    ggml_tensor * pos = ggml_new_tensor_1d(r.ctx, GGML_TYPE_I32, multi ? 4 * N_TOK : N_TOK);
    ggml_tensor * ff  = c.ff.empty() ? nullptr : ggml_new_tensor_1d(r.ctx, GGML_TYPE_F32, (int64_t) c.ff.size());
    int sections[4] = { c.sections[0], c.sections[1], c.sections[2], c.sections[3] };
    ggml_tensor * out;
    if (multi) {
        out = ggml_rope_multi(r.ctx, x, pos, ff, c.n_dims, sections, c.mode, N_CTX_ORIG, c.base, c.freq_scale,
                              c.ext_factor, c.attn_factor, BETA_FAST, BETA_SLOW);
    } else {
        out = ggml_rope_ext(r.ctx, x, pos, ff, c.n_dims, c.mode, N_CTX_ORIG, c.base, c.freq_scale, c.ext_factor,
                            c.attn_factor, BETA_FAST, BETA_SLOW);
    }
    ggml_tensor * cache = nullptr;
    ggml_tensor * idx   = nullptr;
    if (set_rows) {
        // rows land reversed in a [ne0 * N_HEAD, N_TOK] F32 cache (ggml_cuda_should_fuse_rope_set_rows: NORMAL / NEOX)
        ggml_tensor * view = ggml_view_2d(r.ctx, out, ne0 * N_HEAD, N_TOK, out->nb[2], 0);
        cache = ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, ne0 * N_HEAD, N_TOK);
        idx   = ggml_new_tensor_1d(r.ctx, GGML_TYPE_I64, N_TOK);
        out   = ggml_set_rows(r.ctx, cache, view, idx);
    }

    const std::vector<float>   xh = rand_vec((size_t) ne0 * N_HEAD * N_TOK, 1234u + c.n_dims + c.mode);
    const std::vector<int32_t> ph = pos_vec(multi);
    ggml_backend_buffer_t buf = r.run(out, [&] {
        ggml_backend_tensor_set(x, xh.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(pos, ph.data(), 0, ggml_nbytes(pos));
        if (ff) ggml_backend_tensor_set(ff, c.ff.data(), 0, ggml_nbytes(ff));
        if (set_rows) {
            std::vector<int64_t> ih(N_TOK);
            for (int t = 0; t < N_TOK; ++t) ih[t] = N_TOK - 1 - t;
            ggml_backend_tensor_set(idx, ih.data(), 0, ggml_nbytes(idx));
        }
    });
    std::vector<float> yh((size_t) ne0 * N_HEAD * N_TOK);
    ggml_backend_tensor_get(set_rows ? cache : out, yh.data(), 0, yh.size() * sizeof(float));
    r.end(buf);

    double err = 0.0;
    std::vector<double> row(ne0);
    for (int t = 0; t < N_TOK; ++t) {
        for (int h = 0; h < N_HEAD; ++h) {
            const size_t xo = ((size_t) t * N_HEAD + h) * ne0;
            const size_t yo = ((size_t) (set_rows ? N_TOK - 1 - t : t) * N_HEAD + h) * ne0;
            for (int i = 0; i < ne0; ++i) row[i] = xh[xo + i];
            reference_row(c, POSITIONS[t], row.data());
            for (int i = 0; i < ne0; ++i) err = std::max(err, std::fabs((double) yh[yo + i] - row[i]));
        }
    }
    return err;
}

// RMS_NORM + MUL(w) + ROPE_MULTI (head_dim 256 / 128; HIP gfx90a fuses this into k_rms_norm_mul_rope_multi_{256,128})
static double run_norm_rope_case(runner & r, const rope_case & c, int head_dim) {
    constexpr float eps = 1e-6f;
    r.begin();
    ggml_tensor * x   = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, head_dim, N_HEAD, N_TOK);
    ggml_tensor * w   = ggml_new_tensor_1d(r.ctx, GGML_TYPE_F32, head_dim);
    ggml_tensor * pos = ggml_new_tensor_1d(r.ctx, GGML_TYPE_I32, 4 * N_TOK);
    int sections[4] = { c.sections[0], c.sections[1], c.sections[2], c.sections[3] };
    ggml_tensor * nrm = ggml_rms_norm(r.ctx, x, eps);
    ggml_tensor * mul = ggml_mul(r.ctx, nrm, w);
    ggml_tensor * out = ggml_rope_multi(r.ctx, mul, pos, nullptr, c.n_dims, sections, c.mode, N_CTX_ORIG, c.base,
                                        c.freq_scale, c.ext_factor, c.attn_factor, BETA_FAST, BETA_SLOW);

    const std::vector<float>   xh = rand_vec((size_t) head_dim * N_HEAD * N_TOK, 99u + c.n_dims + head_dim);
    std::vector<float>         wh = rand_vec((size_t) head_dim, 7u);
    for (auto & e : wh) e = 0.5f + 0.5f * e;
    const std::vector<int32_t> ph = pos_vec(true);
    ggml_backend_buffer_t buf = r.run(out, [&] {
        ggml_backend_tensor_set(x, xh.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(w, wh.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(pos, ph.data(), 0, ggml_nbytes(pos));
    });
    std::vector<float> yh((size_t) head_dim * N_HEAD * N_TOK);
    ggml_backend_tensor_get(out, yh.data(), 0, yh.size() * sizeof(float));
    r.end(buf);

    double err = 0.0;
    std::vector<double> row(head_dim);
    for (int t = 0; t < N_TOK; ++t) {
        for (int h = 0; h < N_HEAD; ++h) {
            const size_t o = ((size_t) t * N_HEAD + h) * head_dim;
            double sq = 0.0;
            for (int i = 0; i < head_dim; ++i) sq += (double) xh[o + i] * xh[o + i];
            const double sc = 1.0 / std::sqrt(sq / head_dim + eps);
            for (int i = 0; i < head_dim; ++i) row[i] = xh[o + i] * sc * wh[i];
            reference_row(c, POSITIONS[t], row.data());
            for (int i = 0; i < head_dim; ++i) err = std::max(err, std::fabs((double) yh[o + i] - row[i]));
        }
    }
    return err;
}

static int run_child(const char * mode, bool /*force_cpu*/) {
    ggml_backend_load_all();
    runner r;
    r.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    r.is_cpu  = true;
    GGML_ASSERT(r.backend != nullptr);
    if (const char * nt = getenv("ROPE1M_THREADS")) ggml_backend_cpu_set_n_threads(r.backend, atoi(nt));
    const bool precise = strcmp(mode, "fp32") != 0;
    printf("[%s] backend %s GGML_CPU_ROPE_FP64=%s\n", mode, ggml_backend_name(r.backend), getenv("GGML_CPU_ROPE_FP64"));

    static const int   modes[]  = { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE,
                                    GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION };
    static const float bases[]  = { 1e4f, 1e6f, 1e7f };
    static const int   ndims[]  = { 64, 128, 256, 512 };

    int    n_fail = 0, n_cases = 0;
    double worst  = 0.0;
    auto check = [&](const char * what, const rope_case & c, double err, int extra) {
        ++n_cases;
        worst = std::max(worst, err);
        const bool fail = precise && !(err <= TOL);
        n_fail += fail;
        if (fail || getenv("ROPE1M_VERBOSE")) {
            printf("  %-8s %-6s %-5s base=%-8g n_dims=%-3d%s%-4d max_abs_err=%.3e%s\n", what, mode_name(c.mode),
                   variant_name(c.variant), c.base, c.n_dims, extra ? " head=" : "      ", extra ? extra : 0, err,
                   fail ? "  FAIL" : "");
        }
    };

    double worst_by_mode[5] = {};
    for (int mi = 0; mi < 5; ++mi) {
        for (int v = V_PLAIN; v <= V_FF; ++v) {
            for (float b : bases) {
                for (int nd : ndims) {
                    const rope_case c = make_case(modes[mi], v, b, nd);
                    if (v == V_YARN && !corr_dims_agree(c)) {
                        printf("  SETUP: corr_dims FP32 != FP64 for %s base=%g n_dims=%d\n", mode_name(c.mode), b, nd);
                        ++n_fail;
                        continue;
                    }
                    const double e = run_rope_case(r, c, false);
                    worst_by_mode[mi] = std::max(worst_by_mode[mi], e);
                    check("rope", c, e, 0);
                }
            }
        }
    }
    // fused callers
    double worst_sr = 0.0, worst_nr = 0.0;
    for (int m : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX }) {
        for (int v = V_PLAIN; v <= V_FF; ++v) {
            for (float b : bases) {
                for (int nd : ndims) {
                    const rope_case c = make_case(m, v, b, nd);
                    const double e = run_rope_case(r, c, true);
                    worst_sr = std::max(worst_sr, e);
                    check("rope+sr", c, e, 0);
                }
            }
        }
    }
    for (int m : { GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE }) {
        for (int v : { V_PLAIN, V_YARN }) {   // the fused kernel only takes !has_ff
            for (float b : bases) {
                for (int hd : { 256, 128 }) {
                    for (int nd : ndims) {
                        if (nd > hd) continue;
                        const rope_case c = make_case(m, v, b, nd);
                        const double e = run_norm_rope_case(r, c, hd);
                        worst_nr = std::max(worst_nr, e);
                        check("nrm+rope", c, e, hd);
                    }
                }
            }
        }
    }

    printf("[%s] max_abs_err NORMAL=%.3e NEOX=%.3e MROPE=%.3e IMROPE=%.3e VISION=%.3e rope+set_rows=%.3e "
           "rms_norm+mul+rope=%.3e | worst=%.3e over %d cases\n",
           mode, worst_by_mode[0], worst_by_mode[1], worst_by_mode[2], worst_by_mode[3], worst_by_mode[4], worst_sr,
           worst_nr, worst, n_cases);
    ggml_backend_free(r.backend);

    if (!precise && !(worst > 0.1)) {
        printf("[%s] FAIL: legacy fp32 recurrence did not reproduce the >0.1 phase error (worst=%.3e)\n", mode, worst);
        return 1;
    }
    if (n_fail) {
        printf("[%s] FAIL: %d case(s) above %.0e\n", mode, n_fail, TOL);
        return 1;
    }
    printf("[%s] %s\n", mode, precise ? "PASS (<= 1e-5)" : "legacy error reproduced (> 0.1)");
    return 0;
}

int main(int argc, char ** argv) {
    bool        force_cpu  = false;
    const char * child_mode = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--cpu") == 0) {
            force_cpu = true;
        } else if (strcmp(argv[i], "--child") == 0 && i + 1 < argc) {
            child_mode = argv[++i];
        } else {
            fprintf(stderr, "usage: %s [--cpu] [--child fp32|fp64]\n", argv[0]);
            return 2;
        }
    }
    if (child_mode != nullptr) {
        return run_child(child_mode, force_cpu);
    }

#if defined(_WIN32)
    // no re-exec: only the mode inherited from the environment is tested
    const char * m = getenv("GGML_CPU_ROPE_FP64");
    return run_child(m && !strcmp(m, "0") ? "fp32" : "fp64", force_cpu);
#else
    char exe[4096];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n <= 0) {
        fprintf(stderr, "readlink(/proc/self/exe) failed\n");
        return 1;
    }
    exe[n] = '\0';

    int rc = 0;
    for (const char * m : { "fp32", "fp64" }) {
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            setenv("GGML_CPU_ROPE_FP64", strcmp(m, "fp64") == 0 ? "1" : "0", 1);
            if (force_cpu) {
                execl(exe, exe, "--child", m, "--cpu", (char *) nullptr);
            } else {
                execl(exe, exe, "--child", m, (char *) nullptr);
            }
            _exit(127);
        }
        int status = 0;
        if (pid < 0 || waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) {
            fprintf(stderr, "[%s] child did not exit cleanly\n", m);
            rc = 1;
            continue;
        }
        const int code = WEXITSTATUS(status);
        if (code != 0 && code != EXIT_SKIP) {
            rc = 1;
        }
    }
    printf("test-rope-1m-precision-cpu: %s\n", rc == 0 ? "OK" : "FAILED");
    return rc;
#endif
}
