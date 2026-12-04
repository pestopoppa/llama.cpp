// NEW-6(e) Track 7A: root-cause audit of the IQ3_XXS n_rows >= 32 gate (iqk_dispatch.cpp iqk_shape_supported()).
//
// Measures the IQK IQ3_XXS kernel DIRECTLY (iqk_mul_mat_4d, bypassing the dispatch gate) against the reference
// ggml_vec_dot_iq3_xxs_q8_K fed the very same Q8_K activations:
//   n_rows (= src0->ne[1], the gated axis) in {1, 8, 16, 32, 64, 128}, K in {256, 1024, 2560},
//   Ny (activation columns) in {1, 2, 4, 8, 16, 32, 64}, allow_rowexact in {0, 1},
//   data sets: gaussian + extremal (saturating weights/activations, sign-alternating, spikes).
// Env modes (each in a fresh fork()ed child so function-local static env caches are re-read):
//   direct            : defaults (GGML_IQK_IQ23_REPACK unset, GGML_IQK_VBMI_IQ23 unset)
//   iq23_repack       : GGML_IQK_IQ23_REPACK=1  (Q8_K_R16/R8 repack at Ny >= 32)
//   vbmi_iq23         : GGML_IQK_VBMI_IQ23=1    (C26 #38 ZMM kernels, ny 1..4; no-op without VBMI)
// Plus a scalar emulation of the pre-eab0af8f3 bug (+64 offset via _mm256_add_epi32 => +1 grid unit on every
// element whose lower neighbour in the dword is negative) to show the magnitude the gate was hiding and that it
// does not depend on n_rows.
//
// NMSE = sum((y-ref)^2)/sum(ref^2); max_abs = max|y-ref|. Gate: NMSE < 5e-4 (test-backend-ops mul_mat bound).
//
// Not wired into tests/CMakeLists.txt. Manual build (from repo root, after a CPU build in build-cpu/):
//   g++-15 -O2 -std=c++17 -Iggml/include tests/test-new6e-iq3xxs-nmse.cpp -Lbuild-cpu/bin
//       -lggml-cpu -lggml-base -Wl,-rpath,$PWD/build-cpu/bin -o /tmp/test-new6e-iq3xxs-nmse

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

extern "C" bool iqk_mul_mat_4d(long Nx, long Ny, long ne00,
        long ne02, long ne03, long ne12, long ne13,
        long nb02, long nb03, long nb12, long nb13, long nb2, long nb3,
        int typeA, const void * A, long strideA,
        int typeB, const void * B, long strideB,
        float * C, long stride_C, bool allow_rowexact, int ith, int nth);

static int g_fail = 0;
#define NEW6E_CHECK(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "NEW6E FAIL [%s:%d] %s: ", __FILE__, __LINE__, #cond); \
        std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); \
        ++g_fail; \
    } \
} while (0)

static constexpr double k_nmse_gate = 5e-4;
static const int k_rows[] = {1, 8, 16, 32, 64, 128};
static const int k_K[]    = {256, 1024, 2560};
static const int k_Ny[]   = {1, 2, 4, 8, 16, 32, 64};
enum DataSet { DS_GAUSS = 0, DS_EXT_POS, DS_EXT_ALT, DS_EXT_SPIKE, DS_COUNT };
static const char * k_ds_name[DS_COUNT] = {"gauss", "ext_pos", "ext_alt", "ext_spike"};

struct Metric {
    int32_t ds, rows, K, ny, rowexact, ok;
    double nmse, max_abs, ref_rms;
    double bug_nmse;   // scalar emulation of the pre-fix carry bug vs float reference (-1 if not computed)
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

static void fill(DataSet ds, std::mt19937 & rng, std::vector<float> & w, std::vector<float> & x, int K) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    switch (ds) {
        case DS_GAUSS:
            for (auto & v : w) v = nd(rng);
            for (auto & v : x) v = nd(rng);
            break;
        case DS_EXT_POS:      // same-sign, near-uniform magnitude -> max grid codes, Q8_K codes ~ +127 everywhere
            for (auto & v : w) v = 8.0f + 0.01f * nd(rng);
            for (auto & v : x) v = 4.0f + 0.001f * nd(rng);
            break;
        case DS_EXT_ALT:      // alternating signs: every dword has negative lower neighbours (worst case for the carry bug)
            for (size_t i = 0; i < w.size(); ++i) w[i] = ((i & 1) ? 1.0f : -1.0f) * (6.0f + 0.05f * nd(rng));
            for (size_t i = 0; i < x.size(); ++i) x[i] = ((i & 1) ? -1.0f : 1.0f) * (3.0f + 0.05f * nd(rng));
            break;
        case DS_EXT_SPIKE:    // heavy-tailed: one large outlier per 32-block in both operands
            for (auto & v : w) v = nd(rng);
            for (auto & v : x) v = 0.05f * nd(rng);
            for (size_t i = 0; i < w.size(); i += 32) w[i + (rng() % 32)] = (rng() & 1 ? 1.0f : -1.0f) * 40.0f;
            for (size_t i = 0; i < x.size(); i += 32) x[i + (rng() % 32)] = (rng() & 1 ? 1.0f : -1.0f) * 50.0f;
            break;
        default: break;
    }
    (void) K;
}

// Pre-fix arithmetic emulation (eab0af8f3 parent): v' = v + 1 for lanes 1..3 of each int32 when lane-1 is negative,
// in units of the 32-block scale db = d*(0.5+ls)*0.5. Uses ggml's dequant for v*db and recovers db from the block.
static void dequant_iq3xxs_prefix_bug(const uint8_t * row, float * out, int K) {
    const size_t bsz = ggml_type_size(GGML_TYPE_IQ3_XXS);   // 2 + 96
    const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_IQ3_XXS);
    tt->to_float(row, out, K);
    for (int ib = 0; ib < K / 256; ++ib) {
        const uint8_t * blk = row + ib * bsz;
        uint16_t dh; std::memcpy(&dh, blk, 2);
        const float d = ggml_fp16_to_fp32(dh);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux; std::memcpy(&aux, blk + 2 + 64 + 4 * ib32, 4);
            const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
            float * o = out + ib * 256 + ib32 * 32;
            float orig[32]; std::memcpy(orig, o, sizeof(orig));
            for (int j = 0; j < 32; j += 4) {
                for (int l = 1; l < 4; ++l) if (orig[j + l - 1] < 0.0f) o[j + l] += db;
            }
        }
    }
}

static int child_run(int fd, int nth) {
    ggml_cpu_init();
    ggml_quantize_init(GGML_TYPE_IQ3_XXS);
    const auto * cpu_q8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const auto * cpu_iq3 = ggml_get_type_traits_cpu(GGML_TYPE_IQ3_XXS);
    const auto * tq8k    = ggml_get_type_traits(GGML_TYPE_Q8_K);
    const int max_ny = k_Ny[sizeof(k_Ny) / sizeof(k_Ny[0]) - 1];
    const int max_rows = k_rows[sizeof(k_rows) / sizeof(k_rows[0]) - 1];

    for (int ds = 0; ds < DS_COUNT; ++ds) {
        for (int K : k_K) {
            std::mt19937 rng(0x6e1au + 131u * (unsigned) K + 7u * (unsigned) ds);
            std::vector<float> wf((size_t) max_rows * K), xf((size_t) max_ny * K);
            fill((DataSet) ds, rng, wf, xf, K);
            const size_t rsA = ggml_row_size(GGML_TYPE_IQ3_XXS, K);
            const size_t rsB = ggml_row_size(GGML_TYPE_Q8_K, K);
            std::vector<float> imat((size_t) K, 1.0f);
            std::vector<uint8_t> A(rsA * max_rows), B(rsB * max_ny);
            ggml_quantize_chunk(GGML_TYPE_IQ3_XXS, wf.data(), A.data(), 0, max_rows, K, imat.data());
            auto quant_q8k = cpu_q8k->from_float ? cpu_q8k->from_float : tq8k->from_float_ref;
            for (int iy = 0; iy < max_ny; ++iy) quant_q8k(xf.data() + (size_t) iy * K, B.data() + iy * rsB, K);

            // float-domain operands for the bug emulation (Q8_K has to_float == nullptr in ggml type_traits)
            std::vector<float> xq((size_t) max_ny * K), wq((size_t) max_rows * K), wbug((size_t) max_rows * K);
            for (int iy = 0; iy < max_ny; ++iy) {
                const block_q8_K * blks = (const block_q8_K *) (B.data() + iy * rsB);
                for (int ib = 0; ib < K / QK_K; ++ib) {
                    const float d = blks[ib].d;
                    for (int j = 0; j < QK_K; ++j) xq[(size_t) iy * K + ib * QK_K + j] = d * blks[ib].qs[j];
                }
            }
            for (int r = 0; r < max_rows; ++r) {
                ggml_get_type_traits(GGML_TYPE_IQ3_XXS)->to_float(A.data() + r * rsA, wq.data() + (size_t) r * K, K);
                dequant_iq3xxs_prefix_bug(A.data() + r * rsA, wbug.data() + (size_t) r * K, K);
            }

            for (int rows : k_rows) {
                for (int ny : k_Ny) {
                    std::vector<float> ref((size_t) rows * ny);
                    for (int iy = 0; iy < ny; ++iy)
                        for (int r = 0; r < rows; ++r)
                            cpu_iq3->vec_dot(K, &ref[(size_t) iy * rows + r], 0, A.data() + r * rsA, 0,
                                             B.data() + iy * rsB, 0, 1);
                    // bug emulation (independent of env mode / rowexact; computed in double)
                    double be = 0.0, bs = 0.0;
                    for (int iy = 0; iy < ny; ++iy)
                        for (int r = 0; r < rows; ++r) {
                            double s0 = 0.0, s1 = 0.0;
                            for (int k = 0; k < K; ++k) {
                                s0 += (double) wq[(size_t) r * K + k]   * xq[(size_t) iy * K + k];
                                s1 += (double) wbug[(size_t) r * K + k] * xq[(size_t) iy * K + k];
                            }
                            be += (s1 - s0) * (s1 - s0); bs += s0 * s0;
                        }
                    for (int rx = 0; rx < 2; ++rx) {
                        std::vector<float> y((size_t) rows * ny, NAN);
                        bool ok = true;
                        for (int ith = 0; ith < nth; ++ith) {
                            ok = ok && iqk_mul_mat_4d(rows, ny, K, 1, 1, 1, 1,
                                    (long) (rsA * rows), (long) (rsA * rows), (long) (rsB * ny), (long) (rsB * ny),
                                    (long) rows * ny, (long) rows * ny,
                                    GGML_TYPE_IQ3_XXS, A.data(), (long) rsA, GGML_TYPE_Q8_K, B.data(), (long) rsB,
                                    y.data(), rows, rx != 0, ith, nth);
                        }
                        double se = 0.0, sr = 0.0, ma = 0.0;
                        for (size_t i = 0; i < y.size(); ++i) {
                            const double e = (double) y[i] - ref[i];
                            se += e * e; sr += (double) ref[i] * ref[i];
                            if (!(std::fabs(e) <= ma)) ma = std::fabs(e);   // NaN propagates
                        }
                        Metric m{ds, rows, K, ny, rx, ok ? 1 : 0, sr > 0 ? se / sr : se, ma,
                                 std::sqrt(sr / (double) y.size()), bs > 0 ? be / bs : -1.0};
                        if (!write_all(fd, &m, sizeof(m))) return 3;
                    }
                }
            }
        }
    }
    Metric end{-1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    return write_all(fd, &end, sizeof(end)) ? 0 : 3;
}

using EnvList = std::vector<std::pair<const char *, const char *>>;

static bool run_mode(const EnvList & env, int nth, std::vector<Metric> & out) {
    int p[2];
    if (pipe(p) != 0) return false;
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        close(p[0]);
        unsetenv("GGML_IQK_IQ23_REPACK");
        unsetenv("GGML_IQK_VBMI_IQ23");
        for (auto & kv : env) setenv(kv.first, kv.second, 1);
        const int rc = child_run(p[1], nth);
        close(p[1]);
        _exit(rc);
    }
    close(p[1]);
    Metric m;
    bool ok = false;
    while (read_all(p[0], &m, sizeof(m))) {
        if (m.ds < 0) { ok = true; break; }
        out.push_back(m);
    }
    close(p[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return ok && WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? std::max(1, std::atoi(argv[1])) : 1;
    const bool verbose = std::getenv("NEW6E_VERBOSE") != nullptr;
    struct Mode { const char * name; EnvList env; };
    const Mode modes[] = {
        {"direct",      {}},
        {"iq23_repack", {{"GGML_IQK_IQ23_REPACK", "1"}}},
        {"vbmi_iq23",   {{"GGML_IQK_VBMI_IQ23", "1"}}},
    };
    bool bug_printed = false;
    for (const auto & md : modes) {
        std::vector<Metric> res;
        const bool ok = run_mode(md.env, nth, res);
        NEW6E_CHECK(ok, "mode %s: child failed", md.name);
        // per (n_rows) worst NMSE / max_abs over K, Ny, rowexact, data set
        std::printf("mode=%-11s nth=%d\n", md.name, nth);
        for (int rows : k_rows) {
            double wn = 0.0, wa = 0.0, wbug = 0.0; int nunsup = 0, n = 0;
            const Metric * worst = nullptr;
            for (const auto & m : res) {
                if (m.rows != rows) continue;
                ++n;
                if (m.bug_nmse > wbug) wbug = m.bug_nmse;
                if (!m.ok) { ++nunsup; continue; }
                if (!(m.nmse <= wn)) { wn = m.nmse; worst = &m; }
                if (!(m.max_abs <= wa)) wa = m.max_abs;
                NEW6E_CHECK(std::isfinite(m.nmse) && m.nmse < k_nmse_gate,
                    "mode=%s ds=%s rows=%d K=%d ny=%d rowexact=%d nmse=%.3e max_abs=%.3e",
                    md.name, k_ds_name[m.ds], m.rows, m.K, m.ny, m.rowexact, m.nmse, m.max_abs);
                if (verbose)
                    std::printf("  ds=%-9s rows=%3d K=%4d ny=%2d rx=%d nmse=%.3e max_abs=%.3e ref_rms=%.3e bug_nmse=%.3e\n",
                        k_ds_name[m.ds], m.rows, m.K, m.ny, m.rowexact, m.nmse, m.max_abs, m.ref_rms, m.bug_nmse);
            }
            std::printf("  n_rows=%3d cases=%3d unsupported=%2d worst_nmse=%.3e worst_max_abs=%.3e",
                        rows, n, nunsup, wn, wa);
            if (worst) std::printf(" (ds=%s K=%d ny=%d rx=%d)", k_ds_name[worst->ds], worst->K, worst->ny, worst->rowexact);
            if (!bug_printed) std::printf(" | prefix-bug-emul worst_nmse=%.3e", wbug);
            std::printf("\n");
        }
        bug_printed = true;
    }
    std::printf(g_fail ? "NEW6E: %d FAILURE(S)\n" : "NEW6E: ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
