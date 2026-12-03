// [K27-Q5] x86 AVX-512 VNNI lossless Q5_0_4x8 repack GEMV/GEMM + [DS41-W-25] CPU_REPACK NUMA interleave.
//
// Part 1 (Q5_0_4x8): weights generated as unsigned 5-bit u in [0,31] (w = u - 16), packed into plain block_q5_0
// and then through ggml_repack_q5_0_to_q5_0_4x8 (the same packer the repack trait uses).
//   - lossless: every u decoded from the packed layout == original u.
//   - int-exact mode (all scales 1.0): VNNI/generic == exact int64 dot, bit-for-bit, incl. extremal u=0 (-16) /
//     u=31 (+15) weights x all -128 activations; == ggml_vec_dot_q5_0_q8_0 for activations in [-127,127]
//     (ggml's x86 vec_dot sign trick is invalid for -128, which Q8_0 quantization never emits).
//   - random mode: |kernel - ref| <= 1e-5 * sum|per-block terms| vs ggml_vec_dot_q5_0_q8_0 and the exact ref.
//   K in {32, 64, 256, 2560}, M in {1, 4, 8, 64}, N in {4, 8, 20, 32}; plus a 1-thread microbench.
// Part 2 (DS41-W-25): GGML_CPU_REPACK_NUMA_INTERLEAVE=1 -> 16 MiB CPU_REPACK buffer is mmap'd, page aligned,
//   touched, /proc/self/numa_maps shows "interleave" for it, clear() works, and free (munmap) is clean.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#endif

extern "C" {
int  ggml_repack_q5_0_to_q5_0_4x8(void * dst, const void * src, int64_t nrows, int64_t ne0);
void ggml_gemv_q5_0_4x8_q8_0_generic(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemm_q5_0_4x8_q8_0_generic(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q5_0_4x8_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemm_q5_0_4x8_q8_0_avx512vnni(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_vec_dot_q5_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
}

static int g_fail = 0;
static int g_pass = 0;
#define K27Q5_CHECK(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "K27Q5 FAIL [%s:%d] %s: ", __FILE__, __LINE__, #cond); \
        std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

namespace {

struct q5   { ggml_fp16_t d; uint8_t qh[4]; uint8_t qs[16]; };
static_assert(sizeof(q5) == 22, "block_q5_0 size");
struct q5x4 { ggml_fp16_t d[4]; uint8_t qs[64]; uint8_t qh[16]; };
static_assert(sizeof(q5x4) == 88, "block_q5_0x4 size");
struct q8   { ggml_fp16_t d; int8_t qs[32]; };
static_assert(sizeof(q8) == 34, "block_q8_0 size");
struct q8x4 { ggml_fp16_t d[4]; int8_t qs[128]; };
static_assert(sizeof(q8x4) == 136, "block_q8_0x4 size");

enum class mode { random, ones_scale, extremal };

struct wrows { int64_t r = 0, k = 0; std::vector<uint8_t> u; std::vector<float> d; };  // u in [0,31]
struct arows { int64_t r = 0, k = 0; std::vector<int8_t>  q; std::vector<float> d; };

static float f16r(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }

static wrows make_w(int64_t r, int64_t k, mode md, std::mt19937 & rng) {
    wrows x; x.r = r; x.k = k; x.u.resize(r * k); x.d.resize(r * (k / 32));
    std::uniform_int_distribution<int> ud(0, 31);
    std::uniform_real_distribution<float> sd(0.001f, 0.05f);
    for (int64_t i = 0; i < r * k; ++i) {
        if (md == mode::extremal) {
            x.u[i] = ((i / 32) & 1) ? 31 : 0;            // whole blocks of -16 / +15
        } else {
            x.u[i] = (uint8_t) ud(rng);
            if (i % 11 == 0) x.u[i] = 0;
            if (i % 13 == 0) x.u[i] = 31;
        }
    }
    for (auto & v : x.d) v = md == mode::random ? f16r(sd(rng)) : 1.0f;
    return x;
}

static arows make_a(int64_t r, int64_t k, mode md, bool neg128, std::mt19937 & rng) {
    arows x; x.r = r; x.k = k; x.q.resize(r * k); x.d.resize(r * (k / 32));
    std::uniform_int_distribution<int> qd(-128, 127);
    std::uniform_real_distribution<float> sd(0.001f, 0.05f);
    for (int64_t i = 0; i < r * k; ++i) {
        x.q[i] = md == mode::extremal ? (int8_t) -128 : (int8_t) qd(rng);
        if (md != mode::extremal && i % 7 == 0) x.q[i] = -128;
        if (!neg128 && x.q[i] == -128) x.q[i] = -127;   // ggml Q8_0 quantization range
    }
    for (auto & v : x.d) v = md == mode::random ? f16r(sd(rng)) : 1.0f;
    return x;
}

static std::vector<q5> to_q5(const wrows & w) {
    const int64_t nb = w.k / 32;
    std::vector<q5> out(w.r * nb);
    for (int64_t r = 0; r < w.r; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            q5 & o = out[r * nb + b];
            std::memset(&o, 0, sizeof(o));
            o.d = ggml_fp32_to_fp16(w.d[r * nb + b]);
            uint32_t qh = 0;
            for (int e = 0; e < 32; ++e) {
                const int u = w.u[r * w.k + b * 32 + e];
                if (e < 16) o.qs[e] |= (uint8_t) (u & 0xF); else o.qs[e - 16] |= (uint8_t) ((u & 0xF) << 4);
                qh |= (uint32_t) ((u >> 4) & 1) << e;
            }
            std::memcpy(o.qh, &qh, 4);
        }
    }
    return out;
}

// independent decoder of the documented Q5_0_4x8 layout
static int x4_u(const q5x4 & b, int j, int e) {
    const int k = e >> 3, i = e & 7, half = k >> 1, k2 = k & 1, p = (k2 * 4 + j) * 8 + i;
    const int nib = half ? (b.qs[p] >> 4) : (b.qs[p] & 0xF);
    return nib | (((b.qh[half * 8 + (p >> 3)] >> (p & 7)) & 1) << 4);
}

static std::vector<q8> a_plain(const arows & a, int64_t row) {
    const int64_t nb = a.k / 32;
    std::vector<q8> out(nb);
    for (int64_t b = 0; b < nb; ++b) {
        out[b].d = ggml_fp32_to_fp16(a.d[row * nb + b]);
        std::memcpy(out[b].qs, &a.q[row * a.k + b * 32], 32);
    }
    return out;
}

// ggml_quantize_mat_q8_0_4x8 layout: qs[(k*4+m)*8+i] = row m, element 8k+i
static std::vector<q8x4> a_inter(const arows & a) {
    const int64_t nb = a.k / 32;
    std::vector<q8x4> out((a.r / 4) * nb);
    for (int64_t y = 0; y < a.r / 4; ++y) {
        for (int64_t b = 0; b < nb; ++b) {
            q8x4 & o = out[y * nb + b];
            for (int m = 0; m < 4; ++m) {
                o.d[m] = ggml_fp32_to_fp16(a.d[(y * 4 + m) * nb + b]);
                for (int k = 0; k < 4; ++k) {
                    std::memcpy(o.qs + (k * 4 + m) * 8, &a.q[(y * 4 + m) * a.k + b * 32 + k * 8], 8);
                }
            }
        }
    }
    return out;
}

// magc = sum_b |dw*da| * (sum|u*a| + 16*sum|a|): error scale of a float "dot(u,a) - 16*sum(a)" min-correction
// evaluation (cancellation), used only to bound the library vec_dot cross-check.
static void ref_dot(const wrows & w, int64_t n, const arows & a, int64_t m, double & val, double & mag, int64_t & isum, double * magc = nullptr) {
    const int64_t nb = w.k / 32;
    val = 0; mag = 0; isum = 0;
    double mc = 0;
    for (int64_t b = 0; b < nb; ++b) {
        int64_t s = 0, su = 0, sa = 0;
        for (int e = 0; e < 32; ++e) {
            const int u = w.u[n * w.k + b * 32 + e], q = a.q[m * a.k + b * 32 + e];
            s += (int64_t) (u - 16) * q; su += (int64_t) u * std::abs(q); sa += std::abs(q);
        }
        const double sc = (double) w.d[n * nb + b] * a.d[m * nb + b];
        const double t = (double) s * sc;
        val += t; mag += std::fabs(t); isum += s; mc += std::fabs(sc) * (double) (su + 16 * sa);
    }
    if (magc) *magc = mc;
}

static void run_case(int64_t K, int64_t N, int64_t M, mode md, bool neg128, std::mt19937 & rng) {
    const wrows w = make_w(N, K, md, rng);
    const arows a = make_a(M, K, md, neg128, rng);
    const int64_t nb = K / 32;
    const std::vector<q5> wq = to_q5(w);
    std::vector<q5x4> wp((N / 4) * nb);
    K27Q5_CHECK(ggml_repack_q5_0_to_q5_0_4x8(wp.data(), wq.data(), N, K) == 0, "pack K=%lld N=%lld", (long long) K, (long long) N);

    // lossless round trip
    int bad = 0;
    for (int64_t g = 0; g < N / 4; ++g) for (int64_t b = 0; b < nb; ++b) for (int j = 0; j < 4; ++j) {
        const q5x4 & blk = wp[g * nb + b];
        if (ggml_fp16_to_fp32(blk.d[j]) != w.d[(g * 4 + j) * nb + b]) ++bad;
        for (int e = 0; e < 32; ++e) if (x4_u(blk, j, e) != w.u[(g * 4 + j) * K + b * 32 + e]) ++bad;
    }
    K27Q5_CHECK(bad == 0, "lossless K=%lld N=%lld: %d mismatches", (long long) K, (long long) N, bad);

    const bool exact = md != mode::random;
    std::vector<float> ov(N), og(N);
    for (int64_t m = 0; m < M; ++m) {
        const std::vector<q8> ar = a_plain(a, m);
        ggml_gemv_q5_0_4x8_q8_0_avx512vnni((int) K, ov.data(), N, wp.data(), ar.data(), 1, (int) N);
        ggml_gemv_q5_0_4x8_q8_0_generic   ((int) K, og.data(), N, wp.data(), ar.data(), 1, (int) N);
        for (int64_t n = 0; n < N; ++n) {
            double val, mag, magc; int64_t isum;
            ref_dot(w, n, a, m, val, mag, isum, &magc);
            // ggml's x86 vec_dot_q5_0_q8_0 uses the _mm256_sign_epi8 trick, which is only valid for activations in
            // [-127,127] (what Q8_0 quantization produces); with -128 present compare against the exact ref only.
            float vd = (float) (exact ? (double) isum : val);
            if (!neg128) ggml_vec_dot_q5_0_q8_0((int) K, &vd, 0, &wq[n * nb], 0, ar.data(), 0, 1);
            const double tol = 1e-5 * mag + 1e-30;
            if (exact) {
                if (ov[n] != (float) isum || og[n] != (float) isum || vd != (float) isum) {
                    K27Q5_CHECK(false, "GEMV exact K=%lld N=%lld m=%lld n=%lld: vnni=%.1f gen=%.1f vec_dot=%.1f int=%lld",
                                (long long) K, (long long) N, (long long) m, (long long) n, ov[n], og[n], vd, (long long) isum);
                    return;
                }
            } else if (std::fabs(ov[n] - val) > tol || std::fabs(og[n] - val) > tol || std::fabs(vd - val) > 1e-5 * (mag + magc)) {
                K27Q5_CHECK(false, "GEMV K=%lld N=%lld m=%lld n=%lld: vnni=%g gen=%g vec_dot=%g ref=%g tol=%g",
                            (long long) K, (long long) N, (long long) m, (long long) n, ov[n], og[n], vd, val, tol);
                return;
            }
        }
    }
    ++g_pass;

    if (M % 4 == 0) {
        const std::vector<q8x4> ap = a_inter(a);
        std::vector<float> sv(M * N, NAN), sg(M * N, NAN);
        ggml_gemm_q5_0_4x8_q8_0_avx512vnni((int) K, sv.data(), N, wp.data(), ap.data(), (int) M, (int) N);
        ggml_gemm_q5_0_4x8_q8_0_generic   ((int) K, sg.data(), N, wp.data(), ap.data(), (int) M, (int) N);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double val, mag; int64_t isum;
                ref_dot(w, n, a, m, val, mag, isum);
                const float v = sv[m * N + n], g = sg[m * N + n];
                const double tol = 1e-5 * mag + 1e-30;
                const bool ok = exact ? (v == (float) isum && g == (float) isum)
                                      : (std::fabs(v - val) <= tol && std::fabs(g - val) <= tol);
                if (!ok) {
                    K27Q5_CHECK(false, "GEMM K=%lld N=%lld M=%lld m=%lld n=%lld: vnni=%g gen=%g ref=%g int=%lld",
                                (long long) K, (long long) N, (long long) M, (long long) m, (long long) n, v, g, val, (long long) isum);
                    return;
                }
            }
        }
        ++g_pass;
    }
}

template <typename F>
static double bench_ns(F && f, int reps) {
    double best = 1e300;
    for (int t = 0; t < 3; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) f();
        auto t1 = std::chrono::steady_clock::now();
        best = std::fmin(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / reps);
    }
    return best;
}

static void bench(int64_t K, int64_t N, int64_t M, std::mt19937 & rng) {
    const wrows w = make_w(N, K, mode::random, rng);
    const arows a = make_a(M, K, mode::random, false, rng);
    const int64_t nb = K / 32;
    const std::vector<q5> wq = to_q5(w);
    std::vector<q5x4> wp((N / 4) * nb);
    ggml_repack_q5_0_to_q5_0_4x8(wp.data(), wq.data(), N, K);
    std::vector<float> out(M * N);
    double tv, tg, td;
    if (M == 1) {
        const std::vector<q8> ar = a_plain(a, 0);
        tv = bench_ns([&] { ggml_gemv_q5_0_4x8_q8_0_avx512vnni((int) K, out.data(), N, wp.data(), ar.data(), 1, (int) N); }, 20);
        tg = bench_ns([&] { ggml_gemv_q5_0_4x8_q8_0_generic   ((int) K, out.data(), N, wp.data(), ar.data(), 1, (int) N); }, 2);
        td = bench_ns([&] { for (int64_t n = 0; n < N; ++n) ggml_vec_dot_q5_0_q8_0((int) K, &out[n], 0, &wq[n * nb], 0, ar.data(), 0, 1); }, 20);
    } else {
        const std::vector<q8x4> ap = a_inter(a);
        std::vector<std::vector<q8>> ar(M);
        for (int64_t m = 0; m < M; ++m) ar[m] = a_plain(a, m);
        tv = bench_ns([&] { ggml_gemm_q5_0_4x8_q8_0_avx512vnni((int) K, out.data(), N, wp.data(), ap.data(), (int) M, (int) N); }, 3);
        tg = bench_ns([&] { ggml_gemm_q5_0_4x8_q8_0_generic   ((int) K, out.data(), N, wp.data(), ap.data(), (int) M, (int) N); }, 1);
        td = bench_ns([&] { for (int64_t m = 0; m < M; ++m) for (int64_t n = 0; n < N; ++n)
                                ggml_vec_dot_q5_0_q8_0((int) K, &out[m * N + n], 0, &wq[n * nb], 0, ar[m].data(), 0, 1); }, 1);
    }
    const double gop = 2.0 * K * N * M;
    std::printf("  bench 1T %s K=%lld N=%lld M=%lld: vnni %.3f ms (%.1f GOP/s) | generic %.3f ms (x%.2f) | vec_dot_q5_0 %.3f ms (x%.2f)\n",
                M == 1 ? "GEMV" : "GEMM", (long long) K, (long long) N, (long long) M,
                tv * 1e-6, gop / tv, tg * 1e-6, tg / tv, td * 1e-6, td / tv);
}

// RES-VMAB-1(b): isolate cached environment switches from the mbind check.
static void test_mlock(ggml_backend_buffer_type_t buft) {
#if defined(__linux__)
    std::fflush(nullptr);
    const pid_t pid = fork();
    K27Q5_CHECK(pid >= 0, "fork mlock check");
    if (pid < 0) return;
    if (pid == 0) {
        const int failures = g_fail;
        setenv("GGML_CPU_REPACK_NUMA_INTERLEAVE", "0", 1);
        setenv("GGML_CPU_REPACK_MLOCK", "1", 1);
        const size_t sz = 1u << 20;
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, sz);
        K27Q5_CHECK(buffer != nullptr, "mlock alloc 1 MiB");
        if (buffer) {
            auto * base = (unsigned char *) ggml_backend_buffer_get_base(buffer);
            K27Q5_CHECK(base != nullptr, "mlock base");
            if (base) {
                K27Q5_CHECK(ggml_backend_buffer_get_size(buffer) == sz, "mlock size");
                std::memset(base, 0x5A, sz);
                K27Q5_CHECK(base[0] == 0x5A && base[sz - 1] == 0x5A, "mlock touch");
                ggml_backend_buffer_clear(buffer, 0);
                K27Q5_CHECK(base[0] == 0 && base[sz - 1] == 0, "mlock clear");
                size_t locked_kb = 0;
                bool found = false, in_mapping = false, lo = false;
                if (FILE * f = std::fopen("/proc/self/smaps", "r")) {
                    char line[4096];
                    while (std::fgets(line, sizeof(line), f)) {
                        unsigned long start, end;
                        if (std::sscanf(line, "%lx-%lx", &start, &end) == 2) {
                            in_mapping = (uintptr_t) base >= start && (uintptr_t) base < end;
                            found |= in_mapping;
                        } else if (in_mapping) {
                            if (std::strncmp(line, "Locked:", 7) == 0) {
                                std::sscanf(line, "Locked: %zu", &locked_kb);
                            } else if (std::strncmp(line, "VmFlags:", 8) == 0) {
                                lo = std::strstr(line, " lo ") != nullptr;
                            }
                        }
                    }
                    std::fclose(f);
                }
                struct rlimit limit = {};
                const bool have_limit = getrlimit(RLIMIT_MEMLOCK, &limit) == 0;
                std::printf("  mlock smaps: found=%d Locked: %zu kB, lo=%d, RLIMIT_MEMLOCK=%llu\n",
                            found, locked_kb, lo, have_limit ? (unsigned long long) limit.rlim_cur : 0);
                if (lo) {
                    K27Q5_CHECK(locked_kb >= sz / 1024, "locked mapping covers 1 MiB");
                } else {
                    std::printf("  mlock unavailable or smaps inaccessible; allocation remains usable\n");
                }
            }
            ggml_backend_buffer_free(buffer);
        }
        std::fflush(nullptr);
        _exit(g_fail != failures);
    }
    int status = 0;
    pid_t waited;
    do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    K27Q5_CHECK(waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0, "mlock child allocation/touch/free");
#else
    (void) buft;
#endif
}

static void test_numa_interleave() {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
    K27Q5_CHECK(reg != nullptr, "CPU reg");
    if (!reg) return;
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    K27Q5_CHECK(get_extra != nullptr, "ggml_backend_dev_get_extra_bufts");
    if (!get_extra) return;
    ggml_backend_buffer_type_t buft = nullptr;
    for (ggml_backend_buffer_type_t * p = get_extra(dev); p && *p; ++p) {
        if (std::strcmp(ggml_backend_buft_name(*p), "CPU_REPACK") == 0) buft = *p;
    }
    K27Q5_CHECK(buft != nullptr, "CPU_REPACK buft present");
    if (!buft) return;

    test_mlock(buft);

    for (int iter = 0; iter < 2; ++iter) {
        const size_t sz = 16u << 20;
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, sz);
        K27Q5_CHECK(buf != nullptr, "alloc 16 MiB");
        if (!buf) return;
        char * base = (char *) ggml_backend_buffer_get_base(buf);
        K27Q5_CHECK(((uintptr_t) base & 4095u) == 0, "page aligned base %p", (void *) base);
        K27Q5_CHECK(ggml_backend_buffer_get_size(buf) == sz, "size");
        std::memset(base, 0x5A, sz);                 // first touch -> pages placed per interleave policy
        ggml_backend_buffer_clear(buf, 0);
        K27Q5_CHECK(base[0] == 0 && base[sz - 1] == 0, "clear");

        char key[32];
        std::snprintf(key, sizeof(key), "%lx ", (unsigned long) (uintptr_t) base);
        std::string line;
        if (FILE * f = std::fopen("/proc/self/numa_maps", "r")) {
            char buf2[4096];
            while (std::fgets(buf2, sizeof(buf2), f)) {
                if (std::strncmp(buf2, key, std::strlen(key)) == 0) { line = buf2; break; }
            }
            std::fclose(f);
        }
        if (!line.empty() && line.back() == '\n') line.pop_back();
        std::printf("  numa_maps[%d]: %s\n", iter, line.c_str());
        K27Q5_CHECK(line.find("interleave") != std::string::npos, "interleave policy missing: '%s'", line.c_str());
        ggml_backend_buffer_free(buf);               // munmap path (must not free())
        ++g_pass;
    }
}

} // namespace

int main(int argc, char ** argv) {
    setenv("GGML_CPU_REPACK_NUMA_INTERLEAVE", "1", 1);   // read once at first CPU_REPACK alloc
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    }
    ggml_cpu_init();
    std::printf("avx512_vnni=%d\n", ggml_cpu_has_avx512_vnni());

    std::mt19937 rng(1234);
    const int64_t Ks[] = { 32, 64, 256, 2560 };
    const int64_t Ms[] = { 1, 4, 8, 64 };
    const int64_t Ns[] = { 4, 8, 20, 32 };
    for (mode md : { mode::ones_scale, mode::extremal, mode::random }) {
        for (bool neg128 : { true, false }) {
            for (int64_t K : Ks) for (int64_t M : Ms) for (int64_t N : Ns) run_case(K, N, M, md, neg128, rng);
        }
    }
    std::printf("Q5_0_4x8 correctness: %d checks passed, %d failed\n", g_pass, g_fail);

    test_numa_interleave();

    if (do_bench) {
        bench(4096, 4096, 1, rng);
        bench(2560, 2560, 1, rng);
        bench(4096, 1024, 64, rng);
    }
    std::printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
