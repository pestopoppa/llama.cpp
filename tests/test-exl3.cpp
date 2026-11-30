// EXL3 CPU executor tests (EXL3-CPU-DESIGN.md section 7).
//
//  P2  every ISA tier == the scalar tier, bit-exact (GEMV int8 path and GEMM fp32 path)
//  P3  operator output vs an independent canonical reference (materialized_weight_fp32_fma_v1,
//      written here from the EXL3-1 formulas, not from exl3.cpp): rel-L2 envelopes
//      GEMV (int8 activations) <= 0.02, GEMM (fp32) <= 2e-3
//  P1  real fixtures (EXL3-1 real-mul1-k3/k4): operator output vs the fixture's canonical outputs
//
// usage: test-exl3 [fixtures_dir] ; fixtures default to the research repo checkout.

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
bool         ggml_cpu_exl3_supports(const struct ggml_tensor * op);
const char * ggml_cpu_exl3_isa(void);
void         ggml_cpu_exl3_set_isa(const char * name);
void         ggml_cpu_exl3_set_gemv_max_rows(int rows);
void         ggml_cpu_exl3_set_splitk_target(int target);
}

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

// machine-readable proposition results (--json): consumed by tools/exl3/emit_verifier.py
struct Prop { std::string fixture, path, proposition; double value, envelope; bool pass; };
static std::vector<Prop> g_props;
static int g_isa_cmp = 0, g_isa_bad = 0, g_thr_cmp = 0, g_thr_bad = 0;
static double g_worst[2] = { 0, 0 };

// ---------------------------------------------------------------- independent reference

static float h2f(uint16_t h) { return ggml_fp16_to_fp32(h); }
static uint16_t f2h(float f) { return ggml_fp32_to_fp16(f); }
static float hround(float f) { return h2f(f2h(f)); }

static int state_index(int r, int c) {   // EXL3-1 oracle formula
    return ((c % 8) * 4 + (r % 8) / 2) * 8 + r % 2 + (r / 8) * 2 + (c / 8) * 4;
}

static uint16_t window_nhw(const uint16_t * tile, int n_hw, int i, int win = 16) {   // EXL3-1 + Sushi fractional/window oracle
    const int L = 16 * n_hw;
    const int bit_end = ((i + 1) * n_hw) >> 4;
    const int start = (bit_end - 16 + L) % L;
    uint32_t v = 0;
    for (int b = 0; b < 16; ++b) {
        const int bit = (start + b) % L;
        const int word = bit / 32;
        uint32_t w;
        std::memcpy(&w, tile + 2 * word, 4);
        v = (v << 1) | ((w >> (31 - bit % 32)) & 1);
    }
    const uint32_t win_mask = (1u << win) - 1u;
    return uint16_t(v & win_mask);
}

static float mcg(uint16_t s) {   // EXL3-1 oracle: half(half(lo) + half(hi)) of the mixed product
    const uint32_t m = ((uint32_t(s) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return hround(float(double(h2f(uint16_t(m & 0xffff))) + double(h2f(uint16_t(m >> 16)))));
}

static float mul1(uint16_t s) {
    const uint32_t x = uint32_t(s) * 0x83DCD12Du;
    const int bs = int(x & 255) + int((x >> 8) & 255) + int((x >> 16) & 255) + int(x >> 24);
    const double exact = (1024.0 + bs) * (1774.0 / 262144.0) + (-10.3828125);
    return hround(float(exact));   // exact value fits fp32; one rounding to fp16
}

struct Mat {
    int K, k, n;
    int cb = 0;                     // 0 = mul1, 1 = mcg
    std::vector<uint16_t> native;   // [k/16][n/16][n_hw]
    std::vector<uint16_t> suh, svh; // fp16
    int  n_hw          = 0;         // 0 -> 16*K; else even in [32, 64] or 16*K
    int  win           = 16;        // codeword window in [8, 16] (14 for Sushi-3bpw)
    bool has_svh       = true;      // true = "svh", false = "none"
    bool layout_native = false;     // false = "band8-v1", true = "native-v1"
};

static int mat_nhw(const Mat & m) {
    return m.n_hw ? m.n_hw : 16 * m.K;
}

// W[k][n] canonical: fp16 RNE after each stage, H products ascending fp32 FMA
static std::vector<float> materialize(const Mat & m, int win_override = 0, const std::vector<uint16_t> * native_override = nullptr) {
    const int k = m.k, n = m.n, nn = n / 16;
    const int n_hw = mat_nhw(m);
    const int win  = win_override ? win_override : m.win;
    const uint16_t * src_native = native_override ? native_override->data() : m.native.data();
    std::vector<float> q(size_t(k) * n);
    for (int kt = 0; kt < k / 16; ++kt) {
        for (int nt = 0; nt < nn; ++nt) {
            const uint16_t * tile = src_native + (size_t(kt) * nn + nt) * n_hw;
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    const uint16_t st = window_nhw(tile, n_hw, state_index(r, c), win);
                    q[size_t(kt * 16 + r) * n + nt * 16 + c] = m.cb ? mcg(st) : mul1(st);
                }
            }
        }
    }
    const float s = float(1.0 / std::sqrt(128.0));
    auto H = [&](int i, int j) { return (__builtin_popcount(i & j) & 1) ? -s : s; };
    std::vector<float> L(q.size()), W(q.size());
    for (int base = 0; base < k; base += 128) {
        for (int c = 0; c < n; ++c) {
            for (int i = 0; i < 128; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < 128; ++j) acc = std::fma(H(i, j), q[size_t(base + j) * n + c], acc);
                L[size_t(base + i) * n + c] = hround(hround(acc) * h2f(m.suh[base + i]));
            }
        }
    }
    for (int r = 0; r < k; ++r) {
        for (int base = 0; base < n; base += 128) {
            for (int i = 0; i < 128; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < 128; ++j) acc = std::fma(H(i, j), L[size_t(r) * n + base + j], acc);
                W[size_t(r) * n + base + i] = m.has_svh ? hround(hround(acc) * h2f(m.svh[base + i])) : hround(acc);
            }
        }
    }
    return W;
}

static std::vector<uint16_t> to_band8(const Mat & m) {
    const int nk = m.k / 16, nn = m.n / 16, words = mat_nhw(m);
    std::vector<uint16_t> out(m.native.size());
    for (int kt = 0; kt < nk; ++kt) {
        for (int nt = 0; nt < nn; ++nt) {
            const size_t src = (size_t(kt) * nn + nt) * words;
            const size_t dst = ((size_t(nt / 8) * nk * 8) + size_t(kt) * 8 + nt % 8) * words;
            std::memcpy(out.data() + dst, m.native.data() + src, words * 2);
        }
    }
    return out;
}

static Mat random_mat(std::mt19937 & rng, int K, int k, int n, int cb = 0,
                      int n_hw = 0, int win = 16, bool has_svh = true, bool layout_native = false) {
    const int eff_nhw = n_hw ? n_hw : 16 * K;
    const int eff_K   = (eff_nhw + 15) / 16;
    Mat m{eff_K, k, n, cb, {}, {}, {}, eff_nhw, win, has_svh, layout_native};
    m.native.resize(size_t(k / 16) * (n / 16) * eff_nhw);
    for (auto & w : m.native) w = uint16_t(rng());
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    for (int i = 0; i < k; ++i) m.suh.push_back(f2h((rng() & 1 ? -1.f : 1.f) * 0.012f * ud(rng)));
    if (has_svh) {
        for (int i = 0; i < n; ++i) m.svh.push_back(f2h((rng() & 1 ? -1.f : 1.f) * ud(rng)));
    }
    return m;
}

static double rel_l2(const float * a, const float * b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) { num += double(a[i] - b[i]) * (a[i] - b[i]); den += double(b[i]) * b[i]; }
    return std::sqrt(num / std::max(den, 1e-30));
}

// ---------------------------------------------------------------- ggml runner

struct Run { std::vector<float> y; };

// dense: x [k, rows] -> y [n, rows];  experts: x [k, nx, T], ids [nu, T] -> y [n, nu, T]
static std::vector<float> run_ggml(const std::vector<Mat> & ms, const std::vector<float> & x, int rows,
                                   const std::vector<int32_t> * ids, int nu, int nx, int n_threads,
                                   bool force_stamp_op_param = false) {
    const Mat & m0 = ms[0];
    const int E = int(ms.size());
    const bool grouped = ids != nullptr;
    const int n_hw = mat_nhw(m0);
    const int K_cont = (n_hw + 15) / 16;
    size_t mem = 0;
    for (const auto & m : ms) {
        mem += size_t(m.k / 16) * (m.n / 16) * 16 * K_cont * 2 + (m.k + m.n) * 2;
    }
    mem += x.size() * 4 * 2 + size_t(m0.n) * (grouped ? nu * rows : rows) * 4 + (ids ? ids->size() * 4 : 0);
    mem += 64 * 1024 * 1024;
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const ggml_type type = ggml_type((m0.cb ? GGML_TYPE_EXL3M_1 : GGML_TYPE_EXL3_1) + K_cont - 1);
    ggml_tensor * w   = ggml_new_tensor_3d(ctx, type, m0.k, m0.n, E);
    ggml_tensor * suh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, m0.k, E);
    ggml_tensor * svh = m0.has_svh ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, m0.n, E) : nullptr;
    const size_t per = ggml_nbytes(w) / E;
    for (int e = 0; e < E; ++e) {
        const auto payload = ms[e].layout_native ? ms[e].native : to_band8(ms[e]);
        const size_t payload_bytes = payload.size() * sizeof(uint16_t);
        if (payload_bytes > per || (n_hw == 16 * K_cont && payload_bytes != per)) {
            std::printf("size mismatch %zu vs %zu\n", payload_bytes, per);
            std::abort();
        }
        if (payload_bytes < per) {
            std::memset((char *) w->data + e * per, 0, per);
        }
        std::memcpy((char *) w->data + e * per, payload.data(), payload_bytes);
        std::memcpy((char *) suh->data + e * suh->nb[1], ms[e].suh.data(), m0.k * 2);
        if (svh) {
            std::memcpy((char *) svh->data + e * svh->nb[1], ms[e].svh.data(), m0.n * 2);
        }
    }
    ggml_tensor * out;
    if (!grouped) {
        ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m0.k, rows);
        std::memcpy(xt->data, x.data(), x.size() * 4);
        ggml_tensor * w2 = ggml_view_2d(ctx, w, m0.k, m0.n, w->nb[1], 0);
        ggml_tensor * suh2 = ggml_view_1d(ctx, suh, m0.k, 0);
        ggml_tensor * svh2 = svh ? ggml_view_1d(ctx, svh, m0.n, 0) : nullptr;
        out = ggml_mul_mat(ctx, w2, xt);
        out->src[2] = svh2;
        out->src[3] = suh2;
    } else {
        ggml_tensor * xt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, m0.k, nx, rows);
        std::memcpy(xt->data, x.data(), x.size() * 4);
        ggml_tensor * it = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nu, rows);
        std::memcpy(it->data, ids->data(), ids->size() * 4);
        out = ggml_mul_mat_id(ctx, w, xt, it);
        out->src[3] = svh;
        out->src[4] = suh;
    }
    if (force_stamp_op_param || n_hw != 16 * K_cont || m0.win != 16 || !m0.has_svh || m0.layout_native) {
        (out)->op_params[LLAMA_EXL3_OP_PARAM_IDX] = (llama_exl3_pack_op_param(uint16_t(n_hw), uint8_t(m0.win), uint8_t(m0.cb), m0.has_svh, m0.layout_native));
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    std::vector<float> y(ggml_nelements(out));
    std::memcpy(y.data(), out->data, y.size() * 4);
    ggml_free(ctx);
    return y;
}

static std::vector<float> ref_dense(const std::vector<float> & W, int k, int n, const float * x) {
    std::vector<float> y(n);
    for (int c = 0; c < n; ++c) {
        double a = 0;
        for (int r = 0; r < k; ++r) a += double(x[r]) * W[size_t(r) * n + c];
        y[c] = float(a);
    }
    return y;
}

static const char * ISAS[] = { "scalar", "vnni", "vbmi" };

// ---------------------------------------------------------------- tests

static void test_dense(std::mt19937 & rng, int K, int k, int n, int rows, int threads, int cb = 0) {
    Mat m = random_mat(rng, K, k, n, cb);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(size_t(k) * rows);
    for (auto & v : x) v = nd(rng);
    const auto W = materialize(m);
    for (int path = 0; path < 2; ++path) {   // 0: GEMV int8, 1: GEMM fp32
        ggml_cpu_exl3_set_gemv_max_rows(path == 0 ? 1 << 20 : 0);
        std::vector<float> y_scalar;
        for (const char * isa : ISAS) {
            ggml_cpu_exl3_set_isa(isa);
            if (std::strcmp(ggml_cpu_exl3_isa(), isa) != 0) continue;   // tier not on this CPU
            auto y = run_ggml({ m }, x, rows, nullptr, 0, 0, threads);
            if (y_scalar.empty()) {
                y_scalar = y;
                double worst = 0;
                for (int r = 0; r < rows; ++r) {
                    const auto yr = ref_dense(W, k, n, x.data() + size_t(r) * k);
                    worst = std::max(worst, rel_l2(y.data() + size_t(r) * n, yr.data(), n));
                }
                const double env = (path == 0 && cb == 0) ? 0.02 : 2e-3;   // mcg never takes the int8 path
                if (cb == 0) g_worst[path] = std::max(g_worst[path], worst);
                CHECK(worst <= env, "dense %s K%d %dx%d rows%d %s: rel-L2 vs canonical %.3e > %.0e",
                      cb ? "mcg" : "mul1", K, k, n, rows, path ? "gemm" : "gemv", worst, env);
                std::printf("  dense %s K%d %4dx%-4d rows %2d %s: canonical rel-L2 %.2e\n", cb ? "mcg " : "mul1", K, k, n, rows, path ? "gemm" : "gemv", worst);
            } else {
                const bool same = std::memcmp(y.data(), y_scalar.data(), y.size() * 4) == 0;
                g_isa_cmp++; g_isa_bad += !same;
                CHECK(same, "dense K%d %dx%d rows%d %s: ISA %s differs from scalar", K, k, n, rows, path ? "gemm" : "gemv", isa);
                // thread-count independence (split-K S and unit plans never depend on nth)
                const auto y1 = run_ggml({ m }, x, rows, nullptr, 0, 0, 1);
                g_thr_cmp++; g_thr_bad += std::memcmp(y.data(), y1.data(), y.size() * 4) != 0;
                CHECK(std::memcmp(y.data(), y1.data(), y.size() * 4) == 0,
                      "dense K%d %dx%d rows%d %s ISA %s: %d threads differs from 1 thread", K, k, n, rows, path ? "gemm" : "gemv", isa, threads);
            }
        }
    }
    ggml_cpu_exl3_set_isa(nullptr);
    ggml_cpu_exl3_set_gemv_max_rows(8);
}

static void test_experts(std::mt19937 & rng, int K, int k, int n, int E, int nu, int T, int nx, int threads, int cb = 0) {
    std::vector<Mat> ms;
    for (int e = 0; e < E; ++e) ms.push_back(random_mat(rng, K, k, n, cb));
    std::vector<std::vector<float>> Ws;
    for (auto & m : ms) Ws.push_back(materialize(m));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(size_t(k) * nx * T);
    for (auto & v : x) v = nd(rng);
    std::vector<int32_t> ids(size_t(nu) * T);
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> perm(E);
        for (int e = 0; e < E; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s = 0; s < nu; ++s) ids[size_t(t) * nu + s] = perm[s];
    }
    for (int path = 0; path < 2; ++path) {
        ggml_cpu_exl3_set_gemv_max_rows(path == 0 ? 1 << 20 : 0);
        std::vector<float> y_scalar;
        for (const char * isa : ISAS) {
            ggml_cpu_exl3_set_isa(isa);
            if (std::strcmp(ggml_cpu_exl3_isa(), isa) != 0) continue;
            auto y = run_ggml(ms, x, T, &ids, nu, nx, threads);
            if (y_scalar.empty()) {
                y_scalar = y;
                double worst = 0;
                for (int t = 0; t < T; ++t) {
                    for (int s = 0; s < nu; ++s) {
                        const int e = ids[size_t(t) * nu + s];
                        const float * xr = x.data() + (size_t(t) * nx + (s % nx)) * k;
                        const auto yr = ref_dense(Ws[e], k, n, xr);
                        worst = std::max(worst, rel_l2(y.data() + (size_t(t) * nu + s) * n, yr.data(), n));
                    }
                }
                const double env = (path == 0 && cb == 0) ? 0.02 : 2e-3;
                if (cb == 0) g_worst[path] = std::max(g_worst[path], worst);
                CHECK(worst <= env, "experts K%d %dx%d E%d nu%d T%d nx%d %s: rel-L2 %.3e > %.0e",
                      K, k, n, E, nu, T, nx, path ? "gemm" : "gemv", worst, env);
                std::printf("  experts %s K%d %4dx%-4d E%d nu%d T%2d nx%d %s: canonical rel-L2 %.2e\n",
                            cb ? "mcg " : "mul1", K, k, n, E, nu, T, nx, path ? "gemm" : "gemv", worst);
            } else {
                const bool same = std::memcmp(y.data(), y_scalar.data(), y.size() * 4) == 0;
                g_isa_cmp++; g_isa_bad += !same;
                CHECK(same, "experts K%d T%d %s: ISA %s differs from scalar", K, T, path ? "gemm" : "gemv", isa);
            }
        }
    }
    ggml_cpu_exl3_set_isa(nullptr);
    ggml_cpu_exl3_set_gemv_max_rows(8);
}

// minimal parsing of the EXL3-1 fixture json: "activations" and reference "operator_outputs"
static std::vector<std::vector<double>> json_matrix(const std::string & s, const std::string & key) {
    std::vector<std::vector<double>> out;
    size_t p = s.find("\"" + key + "\"");
    if (p == std::string::npos) return out;
    p = s.find('[', p);
    int depth = 0;
    std::vector<double> row;
    std::string num;
    for (size_t i = p; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '[') { depth++; continue; }
        if (c == ']' || c == ',') {
            if (!num.empty()) { row.push_back(std::stod(num)); num.clear(); }
            if (c == ']') {
                if (depth == 2) { out.push_back(row); row.clear(); }
                if (--depth == 0) break;
            }
            continue;
        }
        if (!std::isspace((unsigned char) c)) num += c;
    }
    return out;
}

static std::vector<char> slurp(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static void test_fixture(const std::string & dir, int K, int cb = 0) {
    const auto tr = slurp(dir + "/trellis.bin");
    const auto su = slurp(dir + "/suh.bin");
    const auto sv = slurp(dir + "/svh.bin");
    const auto js = slurp(dir + "/fixture.json");
    if (tr.empty() || su.empty() || sv.empty() || js.empty()) {
        CHECK(false, "real fixture %s missing (fixtures never skip silently)", dir.c_str());
        return;
    }
    Mat m{K, 128, 128, cb, {}, {}, {}};
    m.native.resize(tr.size() / 2);
    std::memcpy(m.native.data(), tr.data(), tr.size());
    m.suh.resize(128); std::memcpy(m.suh.data(), su.data(), 256);
    m.svh.resize(128); std::memcpy(m.svh.data(), sv.data(), 256);
    const std::string s(js.begin(), js.end());
    const auto acts = json_matrix(s, "activations");
    const auto outs = json_matrix(s, "operator_outputs");
    CHECK(acts.size() == 3 && outs.size() == 3, "fixture parse %s", dir.c_str());
    if (acts.size() != outs.size() || acts.empty()) return;
    const int rows = int(acts.size());
    std::vector<float> x;
    for (auto & r : acts) for (double v : r) x.push_back(float(v));
    // independent reference reproduces the fixture outputs (proves the test's own oracle)
    const auto W = materialize(m);
    double self = 0;
    for (int r = 0; r < rows; ++r) {
        const auto yr = ref_dense(W, 128, 128, x.data() + r * 128);
        std::vector<float> fo(outs[r].begin(), outs[r].end());
        self = std::max(self, rel_l2(yr.data(), fo.data(), 128));
    }
    CHECK(self < 1e-6, "fixture %s: test oracle vs fixture outputs %.3e", dir.c_str(), self);
    for (int path = 0; path < 2; ++path) {
        ggml_cpu_exl3_set_gemv_max_rows(path == 0 ? 1 << 20 : 0);
        auto y = run_ggml({ m }, x, rows, nullptr, 0, 0, 4);
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<float> fo(outs[r].begin(), outs[r].end());
            worst = std::max(worst, rel_l2(y.data() + r * 128, fo.data(), 128));
        }
        const double env = (path == 0 && cb == 0) ? 0.02 : 2e-3;
        CHECK(worst <= env, "fixture %s %s: rel-L2 %.3e > %.0e", dir.c_str(), path ? "gemm" : "gemv", worst, env);
        if (cb == 0 || path == 1) {
            const bool fp32 = path == 1 || cb != 0;
            g_props.push_back({ dir.substr(dir.find_last_of('/') + 1), fp32 ? "exl3_cpu_gemm_fp32" : "exl3_cpu_gemv_int8",
                                std::string("llama.cpp CPU EXL3 executor (") + (fp32 ? "fp32 GEMM path" : "int8 GEMV decode") +
                                ", " + (cb ? "mcg" : "mul1") + ") output on the real fixture activations is within relative-L2 " +
                                (fp32 ? "2e-3" : "0.02") + " of the fixture's canonical operator outputs (materialized_weight_fp32_fma_v1)",
                                worst, env, worst <= env });
        }
        std::printf("  real fixture %s %s: rel-L2 vs canonical outputs %.2e (oracle self-check %.1e)\n",
                    dir.substr(dir.find_last_of('/') + 1).c_str(), path ? "gemm" : "gemv", worst, self);
    }
    ggml_cpu_exl3_set_gemv_max_rows(8);
}

// cache-resident single-matrix timing (diagnostic only, not a measurement-constitution result)
static void bench(int K, int k, int n, int rows, int threads, int iters) {
    std::mt19937 rng(7);
    Mat m = random_mat(rng, K, k, n);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(size_t(k) * rows);
    for (auto & v : x) v = nd(rng);
    size_t mem = m.native.size() * 2 + size_t(k + n) * 2 + x.size() * 4 + size_t(n) * rows * 4 + 64 * 1024 * 1024;
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, ggml_type(GGML_TYPE_EXL3_1 + K - 1), k, n);
    ggml_tensor * suh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, k);
    ggml_tensor * svh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n);
    const auto b8 = to_band8(m);
    std::memcpy(w->data, b8.data(), ggml_nbytes(w));
    std::memcpy(suh->data, m.suh.data(), k * 2);
    std::memcpy(svh->data, m.svh.data(), n * 2);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
    std::memcpy(xt->data, x.data(), x.size() * 4);
    ggml_tensor * out = ggml_mul_mat(ctx, w, xt);
    out->src[2] = svh;
    out->src[3] = suh;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_cplan plan = ggml_graph_plan(gf, threads, nullptr);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();
    ggml_graph_compute(gf, &plan);   // warm
    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < iters; ++i) ggml_graph_compute(gf, &plan);
    const double us = double(ggml_time_us() - t0) / iters;
    const double bytes = double(ggml_nbytes(w));
    std::printf("bench K%d %5dx%-5d rows %d threads %d isa %s: %.1f us/op, %.2f GB/s weights, %.2f Gw/s\n",
                K, k, n, rows, threads, ggml_cpu_exl3_isa(), us, bytes / us / 1e3, double(k) * n / us / 1e3);
    ggml_free(ctx);
}

// ---------------------------------------------------------------- Exl3GemmParity & Part 2C tests

struct Exl3GemmParity {
    static constexpr double U_F16      = 1.0 / 2048.0;     // 2^-11
    static constexpr double U_F32      = 1.0 / 16777216.0; // 2^-24
    static constexpr double RMS_FACTOR = 3.0;
    static constexpr unsigned PARITY_SEEDS = 4;
    static constexpr double elem_ceiling(size_t depth) {
        return U_F16 + double(depth) * U_F32;
    }
};

enum class Exl3ParityFail { none, nonfinite, gross_element, systematic };
enum class Exl3Mutation   { none, window, codeword };

static Exl3ParityFail exl3_gemm_parity_verdict(
        bool finite, double kern_max, double rms_kern, double rms_comp, double ceiling) {
    if (!finite) {
        return Exl3ParityFail::nonfinite;
    }
    if (kern_max > ceiling) {
        return Exl3ParityFail::gross_element;
    }
    if (rms_kern > Exl3GemmParity::RMS_FACTOR * std::max(rms_comp, Exl3GemmParity::U_F32)) {
        return Exl3ParityFail::systematic;
    }
    return Exl3ParityFail::none;
}

struct Exl3ParityStats {
    bool   finite   = true;
    double kern_max = 0.0;
    double rms_kern = 0.0;
    double rms_comp = 0.0;
    double ceiling  = 0.0;
    Exl3ParityFail verdict() const {
        return exl3_gemm_parity_verdict(finite, kern_max, rms_kern, rms_comp, ceiling);
    }
};

// Evaluate summand-relative Exl3GemmParity for dense EXL3 operator y = H128(W_inner^T @ H128(suh * x)) * svh
// in FP64 truth vs FP16-matmul composite (matching exl3_gfx90a/test_runtime.hip & ddalcu/sushi Exl3GemmParity),
// with optional window or codeword mutation negative controls.
static Exl3ParityStats eval_dense_parity(
        const Mat & m, const std::vector<float> & x, int rows,
        const std::vector<float> & got,
        Exl3Mutation mutation = Exl3Mutation::none, int forced_win = 0) {
    int eff_win = forced_win ? forced_win : m.win;
    if (mutation == Exl3Mutation::window && !forced_win) {
        eff_win = (m.win == 16) ? 15 : 16;
    }
    std::vector<uint16_t> mut_native;
    const uint16_t * src_native = m.native.data();
    if (mutation == Exl3Mutation::codeword) {
        mut_native = m.native;
        if (!mut_native.empty()) {
            mut_native[0] ^= 0x0040u;
        }
        src_native = mut_native.data();
    }
    const int k = m.k, n = m.n, nn = n / 16;
    const int n_hw = mat_nhw(m);
    std::vector<float> W_inner(size_t(k) * n);
    for (int kt = 0; kt < k / 16; ++kt) {
        for (int nt = 0; nt < nn; ++nt) {
            const uint16_t * tile = src_native + (size_t(kt) * nn + nt) * n_hw;
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    const uint16_t st = window_nhw(tile, n_hw, state_index(r, c), eff_win);
                    W_inner[size_t(kt * 16 + r) * n + nt * 16 + c] = m.cb ? mcg(st) : mul1(st);
                }
            }
        }
    }
    constexpr double HAD_SCALE_F64 = 0.08838834764831845;
    constexpr float  HAD_SCALE_F32 = 0.08838834764831845f;
    auto hsign = [](int i, int j) -> double { return (__builtin_popcount(i & j) & 1) ? -1.0 : 1.0; };

    Exl3ParityStats st{};
    st.ceiling = Exl3GemmParity::elem_ceiling(size_t(k) + 128u);
    double sum_sq_kern = 0.0, sum_sq_comp = 0.0;
    size_t count = 0;
    std::vector<double> a_f64(k);
    std::vector<float>  a_f16(k);
    std::vector<double> truth_raw(n), amag_raw(n);
    std::vector<float>  comp_raw(n);

    for (int r = 0; r < rows; ++r) {
        const float * xr = x.data() + size_t(r) * k;
        for (int base = 0; base < k; base += 128) {
            for (int i = 0; i < 128; ++i) {
                double s64 = 0.0;
                for (int j = 0; j < 128; ++j) {
                    s64 += hsign(i, j) * HAD_SCALE_F64 * double(xr[base + j]) * double(h2f(m.suh[base + j]));
                }
                a_f64[base + i] = s64;
                a_f16[base + i] = (std::fabs(s64) <= 65504.0) ? hround(float(s64)) : float(s64);
            }
        }
        for (int o = 0; o < n; ++o) {
            double tr = 0.0, am = 0.0;
            float ca = 0.0f;
            for (int i = 0; i < k; ++i) {
                const float wv = W_inner[size_t(i) * n + o];
                const double p = double(wv) * a_f64[i];
                tr += p;
                am += std::fabs(p);
                ca = std::fma(wv, a_f16[i], ca);
            }
            truth_raw[o] = tr;
            amag_raw[o]  = am;
            comp_raw[o]  = (std::fabs(ca) <= 65504.0f) ? hround(ca) : ca;
        }
        for (int o = 0; o < n; ++o) {
            const int base = (o / 128) * 128;
            double tv = 0.0, av = 0.0;
            float cv = 0.0f;
            for (int j = 0; j < 128; ++j) {
                const double hs = hsign(j, o % 128) * HAD_SCALE_F64;
                tv += truth_raw[base + j] * hs;
                av += amag_raw[base + j] * HAD_SCALE_F64;
                cv = std::fma(comp_raw[base + j], float(hsign(j, o % 128)) * HAD_SCALE_F32, cv);
            }
            if (m.has_svh) {
                const float sv = h2f(m.svh[o]);
                tv *= double(sv);
                av *= std::fabs(double(sv));
                cv *= sv;
            }
            const float gv = got[size_t(r) * n + o];
            if (!std::isfinite(gv) || !std::isfinite(tv)) {
                st.finite = false;
                continue;
            }
            const double denom = std::max(av, 1e-30);
            const double ek = std::fabs(double(gv) - tv) / denom;
            const double ec = std::fabs(double(cv) - tv) / denom;
            st.kern_max = std::max(st.kern_max, ek);
            sum_sq_kern += ek * ek;
            sum_sq_comp += ec * ec;
            ++count;
        }
    }
    if (count > 0) {
        st.rms_kern = std::sqrt(sum_sq_kern / double(count));
        st.rms_comp = std::sqrt(sum_sq_comp / double(count));
    }
    return st;
}

static void test_metadata_and_loader_contract() {
    std::printf("EXL3 Part 2C metadata, loader & op_params contract tests:\n");

    // 0. Pure Exl3GemmParity verdict unit checks
    {
        const double ceil128 = Exl3GemmParity::elem_ceiling(128);
        CHECK(exl3_gemm_parity_verdict(true,  2.19e-4, 2.65e-5, 2.65e-5, ceil128) == Exl3ParityFail::none,
              "Exl3GemmParity clean pass");
        CHECK(exl3_gemm_parity_verdict(false, 2.19e-4, 2.65e-5, 2.65e-5, ceil128) == Exl3ParityFail::nonfinite,
              "Exl3GemmParity nonfinite reject");
        CHECK(exl3_gemm_parity_verdict(true,  8.0e-3,  2.65e-5, 2.65e-5, ceil128) == Exl3ParityFail::gross_element,
              "Exl3GemmParity gross element reject");
        CHECK(exl3_gemm_parity_verdict(true,  2.19e-4, 1.0e-4,  2.65e-5, ceil128) == Exl3ParityFail::systematic,
              "Exl3GemmParity systematic rms reject");
    }

    auto expect_throw = [](const char * label, const auto & fn, const char * must_contain = nullptr) {
        bool threw = false;
        std::string msg;
        try {
            fn();
        } catch (const std::exception & e) {
            threw = true;
            msg = e.what();
        }
        CHECK(threw, "%s: expected throw", label);
        if (threw && must_contain) {
            CHECK(msg.find(must_contain) != std::string::npos,
                  "%s: expected error containing '%s', got '%s'", label, must_contain, msg.c_str());
        }
    };

    // 1. GGUF KV parsing: Sushi-3bpw (k=3, n_hw=48, mcg, w14, svh, imatrix_sha256)
    {
        gguf_context * g = gguf_init_empty();
        const std::string sha(64, 'a');
        gguf_set_val_str(g, "exl3.layout", "band8-v1");
        gguf_set_val_str(g, "exl3.codebook", "mcg");
        gguf_set_val_u32(g, "exl3.window", 14u);
        gguf_set_val_u32(g, "exl3.n_halfwords", 48u);
        gguf_set_val_str(g, "exl3.out_scales", "svh");
        gguf_set_val_str(g, "exl3.imatrix_sha256", sha.c_str());
        const llama_exl3_file_meta m = llama_exl3_parse_gguf_meta(g);
        CHECK(m.checked && !m.layout_native && m.layout == "band8-v1", "gguf sushi layout");
        CHECK(m.codebook == 1, "gguf sushi codebook=mcg");
        CHECK(m.window == 14, "gguf sushi window=14 (NOT 15)");
        CHECK(m.n_halfwords == 48, "gguf sushi n_halfwords=48");
        CHECK(m.has_svh, "gguf sushi out_scales=svh");
        CHECK(m.imatrix_sha256 == sha, "gguf sushi imatrix_sha256");
        const int32_t packed = llama_exl3_pack_op_param(m.n_halfwords, m.window, uint8_t(m.codebook), m.has_svh, m.layout_native);
        CHECK(packed == int32_t((48u << 16) | (14u << 8) | 1u), "gguf sushi packed op_params[2]");
        gguf_free(g);
    }

    // 2. GGUF KV parsing: native-v1 + out_scales=none + fractional k=2.5 (n_hw=40) + w12
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "exl3.layout", "native-v1");
        gguf_set_val_str(g, "exl3.codebook", "mcg");
        gguf_set_val_u32(g, "exl3.window", 12u);
        gguf_set_val_u32(g, "exl3.n_halfwords", 40u);
        gguf_set_val_str(g, "exl3.out_scales", "none");
        const llama_exl3_file_meta m = llama_exl3_parse_gguf_meta(g);
        CHECK(m.checked && m.layout_native && m.layout == "native-v1", "gguf native-v1 layout");
        CHECK(m.codebook == 1 && m.window == 12 && m.n_halfwords == 40 && !m.has_svh, "gguf fractional w12 none");
        const uint32_t packed = uint32_t(llama_exl3_pack_op_param(m.n_halfwords, m.window, uint8_t(m.codebook), m.has_svh, m.layout_native));
        CHECK((packed & LLAMA_EXL3_FLAG_NO_SVH) != 0u && (packed & LLAMA_EXL3_FLAG_NATIVE) != 0u, "gguf packed flags");
        gguf_free(g);
    }

    // 3. GGUF KV fail-closed rejections
    expect_throw("gguf missing layout", [] {
        gguf_context * g = gguf_init_empty();
        try { llama_exl3_parse_gguf_meta(g); } catch (...) { gguf_free(g); throw; }
        gguf_free(g);
    });
    expect_throw("gguf bad layout", [] {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "exl3.layout", "rowmajor-v0");
        try { llama_exl3_parse_gguf_meta(g); } catch (...) { gguf_free(g); throw; }
        gguf_free(g);
    });
    expect_throw("gguf bad codebook", [] {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "exl3.layout", "band8-v1");
        gguf_set_val_str(g, "exl3.codebook", "q4");
        try { llama_exl3_parse_gguf_meta(g); } catch (...) { gguf_free(g); throw; }
        gguf_free(g);
    });
    expect_throw("gguf window < 8", [] {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "exl3.layout", "band8-v1");
        gguf_set_val_u32(g, "exl3.window", 7u);
        try { llama_exl3_parse_gguf_meta(g); } catch (...) { gguf_free(g); throw; }
        gguf_free(g);
    });
    expect_throw("gguf window > 16", [] {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "exl3.layout", "band8-v1");
        gguf_set_val_u32(g, "exl3.window", 17u);
        try { llama_exl3_parse_gguf_meta(g); } catch (...) { gguf_free(g); throw; }
        gguf_free(g);
    });
    expect_throw("gguf window wrong type", [] {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "exl3.layout", "band8-v1");
        gguf_set_val_str(g, "exl3.window", "14");
        try { llama_exl3_parse_gguf_meta(g); } catch (...) { gguf_free(g); throw; }
        gguf_free(g);
    });
    expect_throw("gguf odd n_halfwords", [] {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "exl3.layout", "band8-v1");
        gguf_set_val_u32(g, "exl3.n_halfwords", 47u);
        try { llama_exl3_parse_gguf_meta(g); } catch (...) { gguf_free(g); throw; }
        gguf_free(g);
    });
    expect_throw("gguf out-of-range n_halfwords", [] {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "exl3.layout", "band8-v1");
        gguf_set_val_u32(g, "exl3.n_halfwords", 10u);
        try { llama_exl3_parse_gguf_meta(g); } catch (...) { gguf_free(g); throw; }
        gguf_free(g);
    });
    expect_throw("gguf bad out_scales", [] {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "exl3.layout", "band8-v1");
        gguf_set_val_str(g, "exl3.out_scales", "bias");
        try { llama_exl3_parse_gguf_meta(g); } catch (...) { gguf_free(g); throw; }
        gguf_free(g);
    });
    expect_throw("gguf bad imatrix_sha256", [] {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "exl3.layout", "band8-v1");
        gguf_set_val_str(g, "exl3.imatrix_sha256", "NOT_A_VALID_SHA256");
        try { llama_exl3_parse_gguf_meta(g); } catch (...) { gguf_free(g); throw; }
        gguf_free(g);
    });

    // 4. Exl3GateUpRateMismatch enforcement
    {
        const llama_exl3_tensor_meta gate { nullptr, nullptr, 48, 1, 14, true, false };
        llama_exl3_validate_gate_up_pair("blk.0.ffn_gate_exps.weight", gate, "blk.0.ffn_up_exps.weight", gate);
        llama_exl3_tensor_meta bad_win = gate; bad_win.window = 15;
        expect_throw("gate/up window mismatch (14 vs 15)", [&] {
            llama_exl3_validate_gate_up_pair("blk.0.ffn_gate_exps.weight", gate, "blk.0.ffn_up_exps.weight", bad_win);
        }, "Exl3GateUpRateMismatch");
        llama_exl3_tensor_meta bad_nhw = gate; bad_nhw.n_halfwords = 40;
        expect_throw("gate/up n_halfwords mismatch (48 vs 40)", [&] {
            llama_exl3_validate_gate_up_pair("blk.0.ffn_gate_exps.weight", gate, "blk.0.ffn_up_exps.weight", bad_nhw);
        }, "Exl3GateUpRateMismatch");
        llama_exl3_tensor_meta bad_cb = gate; bad_cb.codebook = 0;
        expect_throw("gate/up codebook mismatch (mcg vs mul1)", [&] {
            llama_exl3_validate_gate_up_pair("blk.0.ffn_gate_exps.weight", gate, "blk.0.ffn_up_exps.weight", bad_cb);
        }, "Exl3GateUpRateMismatch");
        llama_exl3_tensor_meta bad_svh = gate; bad_svh.has_svh = false;
        expect_throw("gate/up out_scales mismatch (svh vs none)", [&] {
            llama_exl3_validate_gate_up_pair("blk.0.ffn_gate_exps.weight", gate, "blk.0.ffn_up_exps.weight", bad_svh);
        }, "Exl3GateUpRateMismatch");
    }

    // 5. Safetensors __metadata__ adapter (Sushi-3bpw k=3 mcg w14 svh + fail-closed checks)
    {
        const std::string hdr =
            "{\"__metadata__\":{\"k\":\"3\",\"codebook\":\"mcg\",\"window\":\"14\",\"out_scales\":\"svh\"},"
            "\"trellis\":{\"dtype\":\"U16\",\"shape\":[8,8,48],\"data_offsets\":[0,6144]}}";
        const llama_exl3_file_meta m = llama_exl3_parse_safetensors_meta(hdr, 48);
        CHECK(m.checked && m.layout_native && m.codebook == 1 && m.window == 14 && m.n_halfwords == 48 && m.has_svh,
              "safetensors sushi-3bpw __metadata__ parse");
        expect_throw("safetensors window=7", [] {
            llama_exl3_parse_safetensors_meta("{\"__metadata__\":{\"k\":\"3\",\"codebook\":\"mcg\",\"window\":\"7\"}}", 48);
        });
        expect_throw("safetensors window=17", [] {
            llama_exl3_parse_safetensors_meta("{\"__metadata__\":{\"k\":\"3\",\"codebook\":\"mcg\",\"window\":\"17\"}}", 48);
        });
        expect_throw("safetensors k vs tensor n_hw conflict", [] {
            llama_exl3_parse_safetensors_meta("{\"__metadata__\":{\"k\":\"2.5\",\"codebook\":\"mcg\",\"window\":\"14\"}}", 48);
        });
        expect_throw("safetensors bad codebook", [] {
            llama_exl3_parse_safetensors_meta("{\"__metadata__\":{\"k\":\"3\",\"codebook\":\"bad\",\"window\":\"14\"}}", 48);
        });
        expect_throw("safetensors bad out_scales", [] {
            llama_exl3_parse_safetensors_meta("{\"__metadata__\":{\"k\":\"3\",\"codebook\":\"mcg\",\"out_scales\":\"bad\"}}", 48);
        });
    }

    // 6. ggml_cpu_exl3_supports() fail-closed op_params[2] contract
    {
        ggml_init_params ip = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_EXL3M_3, 128, 128);
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);
        ggml_tensor * suh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 128);
        ggml_tensor * svh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 128);
        ggml_tensor * op  = ggml_mul_mat(ctx, w, x);
        op->src[2] = svh;
        op->src[3] = suh;

        (op)->op_params[LLAMA_EXL3_OP_PARAM_IDX] = (llama_exl3_pack_op_param(48, 14, 1, true, false));
        CHECK(ggml_cpu_exl3_supports(op), "supports: valid k=3 mcg w14 svh");

        (op)->op_params[LLAMA_EXL3_OP_PARAM_IDX] = (llama_exl3_pack_op_param(48, 7, 1, true, false));
        CHECK(!ggml_cpu_exl3_supports(op), "supports: reject window=7");

        (op)->op_params[LLAMA_EXL3_OP_PARAM_IDX] = (llama_exl3_pack_op_param(48, 17, 1, true, false));
        CHECK(!ggml_cpu_exl3_supports(op), "supports: reject window=17");

        (op)->op_params[LLAMA_EXL3_OP_PARAM_IDX] = (llama_exl3_pack_op_param(48, 14, 0, true, false));
        CHECK(!ggml_cpu_exl3_supports(op), "supports: reject codebook mismatch mul1 vs EXL3M_3");

        (op)->op_params[LLAMA_EXL3_OP_PARAM_IDX] = (llama_exl3_pack_op_param(47, 14, 1, true, false));
        CHECK(!ggml_cpu_exl3_supports(op), "supports: reject odd n_halfwords=47");

        (op)->op_params[LLAMA_EXL3_OP_PARAM_IDX] = (llama_exl3_pack_op_param(64, 14, 1, true, false));
        CHECK(!ggml_cpu_exl3_supports(op), "supports: reject n_halfwords=64 on EXL3M_3");

        (op)->op_params[LLAMA_EXL3_OP_PARAM_IDX] = (llama_exl3_pack_op_param(32, 14, 1, true, false));
        CHECK(!ggml_cpu_exl3_supports(op), "supports: reject n_halfwords=32 on EXL3M_3");

        op->src[2] = nullptr;
        (op)->op_params[LLAMA_EXL3_OP_PARAM_IDX] = (llama_exl3_pack_op_param(48, 14, 1, true, false));
        CHECK(!ggml_cpu_exl3_supports(op), "supports: reject missing svh when has_svh=true");

        (op)->op_params[LLAMA_EXL3_OP_PARAM_IDX] = (llama_exl3_pack_op_param(40, 12, 1, false, true));
        CHECK(ggml_cpu_exl3_supports(op), "supports: accept k=2.5 mcg w12 out_scales=none native-v1");

        op->src[2] = svh;
        CHECK(!ggml_cpu_exl3_supports(op), "supports: reject unexpected svh when has_svh=false");
        ggml_free(ctx);
    }

    std::printf("  metadata, loader & op_params contract: OK\n");
}

static void test_sushi_w14_and_variants(std::mt19937 & rng) {
    std::printf("EXL3 Sushi-3bpw (k=3, mcg, w14, svh) & variant host parity tests:\n");
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Sushi-3bpw primary configuration: k=3 (n_hw=48), mcg, w14, svh (band8-v1, all ISA tiers + 1T/NT + Exl3GemmParity + mutations)
    for (int rows : { 1, 4 }) {
        Mat m = random_mat(rng, 3, 256, 256, /*cb=*/1, /*n_hw=*/48, /*win=*/14, /*has_svh=*/true, /*layout_native=*/false);
        std::vector<float> x(size_t(m.k) * rows);
        for (auto & v : x) v = hround(nd(rng));
        const auto W = materialize(m);
        std::vector<float> y_scalar;
        for (const char * isa : ISAS) {
            ggml_cpu_exl3_set_isa(isa);
            if (std::strcmp(ggml_cpu_exl3_isa(), isa) != 0) continue;
            const auto y = run_ggml({ m }, x, rows, nullptr, 0, 0, 4, true);
            if (y_scalar.empty()) {
                y_scalar = y;
                double worst = 0.0;
                for (int r = 0; r < rows; ++r) {
                    const auto yr = ref_dense(W, m.k, m.n, x.data() + size_t(r) * m.k);
                    worst = std::max(worst, rel_l2(y.data() + size_t(r) * m.n, yr.data(), m.n));
                }
                CHECK(worst <= 2e-3, "sushi k3 mcg w14 svh rows=%d: rel-L2 %.3e > 2e-3", rows, worst);
                const auto st = eval_dense_parity(m, x, rows, y);
                CHECK(st.verdict() == Exl3ParityFail::none,
                      "sushi k3 mcg w14 svh rows=%d: Exl3GemmParity fail (kern_max=%.3e ceil=%.3e rms_k=%.3e rms_c=%.3e)",
                      rows, st.kern_max, st.ceiling, st.rms_kern, st.rms_comp);
                // Negative controls: w14 vs w15 (the Sushi-3bpw trap!), w14 vs w16, and codeword bit flip
                const auto st_w15 = eval_dense_parity(m, x, rows, y, Exl3Mutation::window, 15);
                CHECK(st_w15.verdict() != Exl3ParityFail::none, "sushi k3 mcg w14: w15 mutation must fail parity");
                const auto st_w16 = eval_dense_parity(m, x, rows, y, Exl3Mutation::window, 16);
                CHECK(st_w16.verdict() != Exl3ParityFail::none, "sushi k3 mcg w14: w16 mutation must fail parity");
                const auto st_cw  = eval_dense_parity(m, x, rows, y, Exl3Mutation::codeword);
                CHECK(st_cw.verdict() != Exl3ParityFail::none, "sushi k3 mcg w14: codeword mutation must fail parity");
                std::printf("  sushi k=3 mcg w14 svh 256x256 rows=%d: rel-L2 %.2e, kern_max %.2e <= %.2e (w15/w16/cw mutations rejected)\n",
                            rows, worst, st.kern_max, st.ceiling);
            } else {
                const bool same = std::memcmp(y.data(), y_scalar.data(), y.size() * 4) == 0;
                g_isa_cmp++; g_isa_bad += !same;
                CHECK(same, "sushi k3 mcg w14 rows=%d: ISA %s differs from scalar", rows, isa);
                const auto y1 = run_ggml({ m }, x, rows, nullptr, 0, 0, 1, true);
                g_thr_cmp++; g_thr_bad += std::memcmp(y.data(), y1.data(), y.size() * 4) != 0;
                CHECK(std::memcmp(y.data(), y1.data(), y.size() * 4) == 0,
                      "sushi k3 mcg w14 rows=%d ISA %s: 4 threads differs from 1 thread", rows, isa);
            }
        }
    }
    ggml_cpu_exl3_set_isa(nullptr);

    // 2. Sushi-3bpw MoE experts (MUL_MAT_ID: k=3, mcg, w14, svh) across all ISA tiers
    {
        const int E = 6, nu = 3, T = 2, nx = 3, k = 256, n = 128;
        std::vector<Mat> ms;
        std::vector<std::vector<float>> Ws;
        for (int e = 0; e < E; ++e) {
            ms.push_back(random_mat(rng, 3, k, n, 1, 48, 14, true, false));
            Ws.push_back(materialize(ms.back()));
        }
        std::vector<float> x(size_t(k) * nx * T);
        for (auto & v : x) v = hround(nd(rng));
        std::vector<int32_t> ids(size_t(nu) * T);
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < nu; ++s) ids[size_t(t) * nu + s] = (t * 2 + s) % E;
        }
        std::vector<float> y_scalar;
        for (const char * isa : ISAS) {
            ggml_cpu_exl3_set_isa(isa);
            if (std::strcmp(ggml_cpu_exl3_isa(), isa) != 0) continue;
            const auto y = run_ggml(ms, x, T, &ids, nu, nx, 4, true);
            if (y_scalar.empty()) {
                y_scalar = y;
                double worst = 0.0;
                for (int t = 0; t < T; ++t) {
                    for (int s = 0; s < nu; ++s) {
                        const int e = ids[size_t(t) * nu + s];
                        const float * xr = x.data() + (size_t(t) * nx + (s % nx)) * k;
                        const auto yr = ref_dense(Ws[e], k, n, xr);
                        worst = std::max(worst, rel_l2(y.data() + (size_t(t) * nu + s) * n, yr.data(), n));
                    }
                }
                CHECK(worst <= 2e-3, "sushi MoE k3 mcg w14 svh: rel-L2 %.3e > 2e-3", worst);
                std::printf("  sushi MoE k=3 mcg w14 svh 256x128 E6 nu3 T2: rel-L2 %.2e\n", worst);
            } else {
                const bool same = std::memcmp(y.data(), y_scalar.data(), y.size() * 4) == 0;
                g_isa_cmp++; g_isa_bad += !same;
                CHECK(same, "sushi MoE k3 mcg w14: ISA %s differs from scalar", isa);
            }
        }
        ggml_cpu_exl3_set_isa(nullptr);
    }

    // 3. mul1 w14 across GEMV int8 & GEMM fp32 (all ISA tiers bit-identical)
    {
        Mat m = random_mat(rng, 3, 256, 256, /*cb=*/0, /*n_hw=*/48, /*win=*/14, /*has_svh=*/true, /*layout_native=*/false);
        std::vector<float> x(size_t(m.k) * 2);
        for (auto & v : x) v = hround(nd(rng));
        const auto W = materialize(m);
        for (int path = 0; path < 2; ++path) {
            ggml_cpu_exl3_set_gemv_max_rows(path == 0 ? 1 << 20 : 0);
            std::vector<float> y_scalar;
            for (const char * isa : ISAS) {
                ggml_cpu_exl3_set_isa(isa);
                if (std::strcmp(ggml_cpu_exl3_isa(), isa) != 0) continue;
                const auto y = run_ggml({ m }, x, 2, nullptr, 0, 0, 4, true);
                if (y_scalar.empty()) {
                    y_scalar = y;
                    double worst = 0.0;
                    for (int r = 0; r < 2; ++r) {
                        const auto yr = ref_dense(W, m.k, m.n, x.data() + size_t(r) * m.k);
                        worst = std::max(worst, rel_l2(y.data() + size_t(r) * m.n, yr.data(), m.n));
                    }
                    const double env = path == 0 ? 0.02 : 2e-3;
                    CHECK(worst <= env, "mul1 k3 w14 %s: rel-L2 %.3e > %.0e", path ? "gemm" : "gemv", worst, env);
                } else {
                    const bool same = std::memcmp(y.data(), y_scalar.data(), y.size() * 4) == 0;
                    g_isa_cmp++; g_isa_bad += !same;
                    CHECK(same, "mul1 k3 w14 %s: ISA %s differs from scalar", path ? "gemm" : "gemv", isa);
                }
            }
        }
        ggml_cpu_exl3_set_isa(nullptr);
        ggml_cpu_exl3_set_gemv_max_rows(8);
    }

    // 4. out_scales="none" (has_svh=false) + native-v1 + fractional k=2.5 (n_hw=40) w12
    for (bool native : { false, true }) {
        for (bool has_svh : { true, false }) {
            Mat m = random_mat(rng, 3, 256, 256, /*cb=*/1, /*n_hw=*/40, /*win=*/12, has_svh, native);
            std::vector<float> x(size_t(m.k) * 2);
            for (auto & v : x) v = hround(nd(rng));
            const auto W = materialize(m);
            const auto y = run_ggml({ m }, x, 2, nullptr, 0, 0, 4, true);
            double worst = 0.0;
            for (int r = 0; r < 2; ++r) {
                const auto yr = ref_dense(W, m.k, m.n, x.data() + size_t(r) * m.k);
                worst = std::max(worst, rel_l2(y.data() + size_t(r) * m.n, yr.data(), m.n));
            }
            CHECK(worst <= 2e-3, "k2.5 mcg w12 svh=%d native=%d: rel-L2 %.3e > 2e-3", int(has_svh), int(native), worst);
        }
    }
    std::printf("  variant parity (mul1 w14, k2.5 w12, out_scales=none, native-v1): OK\n");
}

// Minimal safetensors binary reader for the 6 vendored 128x128 MIT fixtures (ddalcu/sushi).
struct SfTensorSlice {
    std::string dtype;
    std::vector<size_t> shape;
    size_t start = 0, end = 0;
};

struct SfParsed {
    std::string header_json;
    std::map<std::string, SfTensorSlice> tensors;
    std::vector<uint8_t> data;
};

static bool load_safetensors_file(const std::string & path, SfParsed & out) {
    const auto raw = slurp(path);
    if (raw.size() < 8) return false;
    uint64_t hlen = 0;
    std::memcpy(&hlen, raw.data(), 8);
    if (hlen == 0 || 8 + hlen > raw.size()) return false;
    out.header_json.assign(raw.data() + 8, size_t(hlen));
    out.data.assign(reinterpret_cast<const uint8_t *>(raw.data() + 8 + size_t(hlen)),
                    reinterpret_cast<const uint8_t *>(raw.data() + raw.size()));
    struct Scanner {
        const std::string & s;
        size_t p = 0;
        void ws() { while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p; }
        char peek() { ws(); return p < s.size() ? s[p] : '\0'; }
        bool consume(char ch) { if (peek() != ch) return false; ++p; return true; }
        std::string str() {
            if (!consume('"')) return {};
            std::string r;
            while (p < s.size() && s[p] != '"') {
                if (s[p] == '\\' && p + 1 < s.size()) { ++p; r.push_back(s[p++]); }
                else r.push_back(s[p++]);
            }
            consume('"');
            return r;
        }
        size_t uint_v() {
            ws();
            size_t st = p;
            while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
            return st == p ? 0 : size_t(std::stoull(s.substr(st, p - st)));
        }
        void skip() {
            const char c = peek();
            if (c == '"') { str(); }
            else if (c == '{') {
                consume('{');
                if (peek() != '}') {
                    for (;;) { str(); consume(':'); skip(); if (!consume(',')) break; }
                }
                consume('}');
            } else if (c == '[') {
                consume('[');
                if (peek() != ']') {
                    for (;;) { skip(); if (!consume(',')) break; }
                }
                consume(']');
            } else {
                while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
                       !std::isspace(static_cast<unsigned char>(s[p]))) ++p;
            }
        }
    } sc { out.header_json, 0 };
    if (!sc.consume('{')) return false;
    if (sc.peek() != '}') {
        for (;;) {
            const std::string key = sc.str();
            if (!sc.consume(':')) return false;
            if (key == "__metadata__") {
                sc.skip();
            } else {
                SfTensorSlice t{};
                if (!sc.consume('{')) return false;
                if (sc.peek() != '}') {
                    for (;;) {
                        const std::string fk = sc.str();
                        if (!sc.consume(':')) return false;
                        if (fk == "dtype") {
                            t.dtype = sc.str();
                        } else if (fk == "shape") {
                            sc.consume('[');
                            if (sc.peek() != ']') {
                                for (;;) { t.shape.push_back(sc.uint_v()); if (!sc.consume(',')) break; }
                            }
                            sc.consume(']');
                        } else if (fk == "data_offsets") {
                            sc.consume('[');
                            t.start = sc.uint_v();
                            sc.consume(',');
                            t.end = sc.uint_v();
                            sc.consume(']');
                        } else {
                            sc.skip();
                        }
                        if (!sc.consume(',')) break;
                    }
                }
                if (!sc.consume('}')) return false;
                if (t.start > t.end || t.end > out.data.size()) return false;
                out.tensors[key] = t;
            }
            if (!sc.consume(',')) break;
        }
    }
    return sc.consume('}');
}

static void test_safetensors_fixture(const std::string & path, int n_hw, int cb, int win) {
    SfParsed sf{};
    if (!load_safetensors_file(path, sf)) {
        CHECK(false, "safetensors fixture %s missing or malformed", path.c_str());
        return;
    }
    // 1. Validate __metadata__ through the real loader adapter
    try {
        const llama_exl3_file_meta fmeta = llama_exl3_parse_safetensors_meta(sf.header_json, uint16_t(n_hw));
        CHECK(fmeta.n_halfwords == uint16_t(n_hw), "sf %s: meta n_halfwords %u != %d", path.c_str(), unsigned(fmeta.n_halfwords), n_hw);
        CHECK(fmeta.codebook == cb, "sf %s: meta codebook %d != %d", path.c_str(), fmeta.codebook, cb);
        CHECK(fmeta.window == uint8_t(win), "sf %s: meta window %u != %d", path.c_str(), unsigned(fmeta.window), win);
        CHECK(fmeta.has_svh, "sf %s: meta has_svh", path.c_str());
    } catch (const std::exception & e) {
        CHECK(false, "sf %s: llama_exl3_parse_safetensors_meta threw: %s", path.c_str(), e.what());
        return;
    }

    auto get_t = [&](const char * name, const char * dtype, const std::vector<size_t> & shape) -> const SfTensorSlice * {
        const auto it = sf.tensors.find(name);
        if (it == sf.tensors.end()) { CHECK(false, "sf %s: missing tensor %s", path.c_str(), name); return nullptr; }
        CHECK(it->second.dtype == dtype && it->second.shape == shape, "sf %s: bad shape/dtype for %s", path.c_str(), name);
        return &it->second;
    };
    const auto * t_tr  = get_t("trellis", "U16", { 8, 8, size_t(n_hw) });
    const auto * t_suh = get_t("suh",     "F16", { 128 });
    const auto * t_svh = get_t("svh",     "F16", { 128 });
    const auto * t_in  = get_t("inner",   "F16", { 128, 128 });
    const auto * t_pub = get_t("public",  "F16", { 128, 128 });
    if (!t_tr || !t_suh || !t_svh || !t_in || !t_pub) return;

    Mat m{};
    m.K = (n_hw + 15) / 16;
    m.k = 128;
    m.n = 128;
    m.cb = cb;
    m.n_hw = n_hw;
    m.win = win;
    m.has_svh = true;
    m.native.resize(64u * size_t(n_hw));
    std::memcpy(m.native.data(), sf.data.data() + t_tr->start, m.native.size() * 2);
    m.suh.resize(128);
    std::memcpy(m.suh.data(), sf.data.data() + t_suh->start, 256);
    m.svh.resize(128);
    std::memcpy(m.svh.data(), sf.data.data() + t_svh->start, 256);

    auto read_f16_vec = [&](const SfTensorSlice * sl) {
        const size_t cnt = (sl->end - sl->start) / 2;
        std::vector<float> v(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            uint16_t u = 0;
            std::memcpy(&u, sf.data.data() + sl->start + i * 2, 2);
            v[i] = h2f(u);
        }
        return v;
    };
    const auto fix_inner  = read_f16_vec(t_in);
    const auto fix_public = read_f16_vec(t_pub);

    // 2. Exact host inner decode match vs fixture inner
    std::vector<float> host_inner(128 * 128);
    int inner_mismatches = 0;
    for (int kt = 0; kt < 8; ++kt) {
        for (int nt = 0; nt < 8; ++nt) {
            const uint16_t * tile = m.native.data() + (size_t(kt) * 8 + nt) * n_hw;
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    const uint16_t st = window_nhw(tile, n_hw, state_index(r, c), win);
                    const float val = cb ? mcg(st) : mul1(st);
                    const size_t idx = size_t(kt * 16 + r) * 128 + nt * 16 + c;
                    host_inner[idx] = val;
                    if (val != fix_inner[idx]) ++inner_mismatches;
                }
            }
        }
    }
    CHECK(inner_mismatches == 0, "sf %s: host inner decode had %d mismatches vs fixture inner", path.c_str(), inner_mismatches);

    // 3. Exact host public reconstruction match (Sushi FP32 H128 -> *suh -> H128 -> *svh -> F16)
    const float hs = float(1.0 / std::sqrt(128.0));
    auto H = [&](int i, int j) { return (__builtin_popcount(i & j) & 1) ? -hs : hs; };
    std::vector<float> tmp(128 * 128);
    for (int r = 0; r < 128; ++r) {
        for (int c = 0; c < 128; ++c) {
            float sum = 0.0f;
            for (int j = 0; j < 128; ++j) sum += H(r, j) * host_inner[size_t(j) * 128 + c];
            tmp[size_t(r) * 128 + c] = sum * h2f(m.suh[r]);
        }
    }
    int pub_mismatches = 0;
    for (int r = 0; r < 128; ++r) {
        for (int c = 0; c < 128; ++c) {
            float sum = 0.0f;
            for (int j = 0; j < 128; ++j) sum += tmp[size_t(r) * 128 + j] * H(j, c);
            const float pub_val = hround(sum * h2f(m.svh[c]));
            if (pub_val != fix_public[size_t(r) * 128 + c]) ++pub_mismatches;
        }
    }
    CHECK(pub_mismatches == 0, "sf %s: host public reconstruction had %d mismatches vs fixture public", path.c_str(), pub_mismatches);

    // 4. CPU ggml executor parity across 4 seeds (band8-v1 & native-v1) + outlier finiteness + window/codeword mutations
    ggml_cpu_exl3_set_gemv_max_rows(0); // FP32 GEMM path for Exl3GemmParity
    double worst_kmax = 0.0;
    for (bool native : { false, true }) {
        Mat mc = m;
        mc.layout_native = native;
        for (unsigned seed = 0; seed < Exl3GemmParity::PARITY_SEEDS; ++seed) {
            std::mt19937 frng(7000u + unsigned(n_hw) * 13u + unsigned(win) * 5u + seed * 31u + (native ? 997u : 0u));
            std::uniform_int_distribution<int> idist(-1000, 1000);
            const int rows = 4;
            std::vector<float> x(size_t(rows) * 128);
            for (auto & v : x) v = hround(float(idist(frng)) / 1000.0f);
            const auto y = run_ggml({ mc }, x, rows, nullptr, 0, 0, 4, true);
            const auto st = eval_dense_parity(mc, x, rows, y);
            worst_kmax = std::max(worst_kmax, st.kern_max);
            CHECK(st.verdict() == Exl3ParityFail::none,
                  "sf %s native=%d seed=%u: Exl3GemmParity fail (kern_max=%.3e ceil=%.3e rms_k=%.3e rms_c=%.3e)",
                  path.c_str(), int(native), seed, st.kern_max, st.ceiling, st.rms_kern, st.rms_comp);
            if (!native && seed == 0) {
                const auto st_win = eval_dense_parity(mc, x, rows, y, Exl3Mutation::window);
                CHECK(st_win.verdict() != Exl3ParityFail::none, "sf %s: Exl3Mutation::window must fail", path.c_str());
                const auto st_cw = eval_dense_parity(mc, x, rows, y, Exl3Mutation::codeword);
                CHECK(st_cw.verdict() != Exl3ParityFail::none, "sf %s: Exl3Mutation::codeword must fail", path.c_str());
                // Outlier finiteness check
                std::vector<float> x_out = x;
                for (auto & v : x_out) v = hround(v * 256.0f);
                const auto y_out = run_ggml({ mc }, x_out, rows, nullptr, 0, 0, 4, true);
                const auto st_out = eval_dense_parity(mc, x_out, rows, y_out);
                CHECK(st_out.finite && st_out.verdict() == Exl3ParityFail::none, "sf %s: outlier parity fail", path.c_str());
            }
        }
    }
    ggml_cpu_exl3_set_gemv_max_rows(8);
    const std::string fname = path.substr(path.find_last_of('/') + 1);
    std::printf("  safetensors MIT fixture %-36s (n_hw=%2d cb=%-4s w%2d): inner=EXACT public=EXACT kern_max=%.2e\n",
                fname.c_str(), n_hw, cb ? "mcg" : "mul1", win, worst_kmax);
}

static void test_sushi_mit_fixtures(const std::string & fix_root) {
    const std::string dir = fix_root + "/sushi_mit";
    std::printf("EXL3 vendored MIT 128x128 safetensors fixtures (%s):\n", dir.c_str());
    test_safetensors_fixture(dir + "/exl3_k2_linear.safetensors",           32, 0, 16);
    test_safetensors_fixture(dir + "/exl3_k3_linear.safetensors",           48, 0, 16);
    test_safetensors_fixture(dir + "/exl3_k4_linear.safetensors",           64, 0, 16);
    test_safetensors_fixture(dir + "/exl3_k3_mcg_linear.safetensors",       48, 1, 16);
    test_safetensors_fixture(dir + "/exl3_k2p5_mcg_linear.safetensors",     40, 1, 16);
    test_safetensors_fixture(dir + "/exl3_k2p5_mcg_w12_linear.safetensors", 40, 1, 12);
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        ggml_time_init();
        const int threads = argc > 2 ? std::atoi(argv[2]) : 1;
        for (const char * isa : { "vbmi", "vnni", "scalar" }) {
            ggml_cpu_exl3_set_isa(isa);
            if (std::strcmp(ggml_cpu_exl3_isa(), isa) != 0) continue;
            const int it = std::strcmp(isa, "scalar") == 0 ? 3 : 300;
            bench(3, 2560, 640, 1, threads, it);
            bench(3, 640, 2560, 1, threads, it);
            bench(4, 2560, 640, 1, threads, it);
            bench(5, 2560, 1280, 1, threads, it);
            bench(3, 2560, 640, 4, threads, it);
            bench(3, 2560, 640, 8, threads, it);
        }
        ggml_cpu_exl3_set_isa(nullptr);
        ggml_cpu_exl3_set_gemv_max_rows(1 << 20);
        std::printf("GEMV int8 path:\n");
        for (int r : { 2, 4, 8, 12, 16 }) bench(3, 2560, 640, r, threads, 100);
        ggml_cpu_exl3_set_gemv_max_rows(0);
        std::printf("GEMM fp32 path:\n");
        for (int r : { 2, 4, 8, 12, 16, 32 }) bench(3, 2560, 640, r, threads, 100);
        bench(5, 2560, 1280, 128, threads, 5);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--safetensors-fixture") {
        if (argc < 6) {
            std::printf("usage: %s --safetensors-fixture PATH N_HW CB(mul1|mcg) WIN\n", argv[0]);
            return 2;
        }
        const std::string path = argv[2];
        const int n_hw = std::atoi(argv[3]);
        const std::string cb_s = argv[4];
        const int cb = (cb_s == "mcg" || cb_s == "1") ? 1 : 0;
        const int win = std::atoi(argv[5]);
        test_safetensors_fixture(path, n_hw, cb, win);
        if (g_fail) {
            std::printf("%d FAILURES\n", g_fail);
            return 1;
        }
        std::printf("ALL PASS\n");
        return 0;
    }
    std::string fix = "/workspace/repos/epyc-inference-research/scripts/kernel_rnd/exl3/fixtures";
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--json" && i + 1 < argc) json_out = argv[++i];
        else fix = argv[i];
    }
    std::printf("EXL3 CPU executor tests; best ISA on this host: %s\n", ggml_cpu_exl3_isa());
    std::mt19937 rng(1234);
    test_metadata_and_loader_contract();
    test_sushi_w14_and_variants(rng);
    test_sushi_mit_fixtures(fix);
    test_fixture(fix + "/real-mul1-k3", 3);
    test_fixture(fix + "/real-mul1-k4", 4);
    test_fixture(fix + "/real-mcg-k4", 4, 1);
    for (int K : { 1, 2, 3, 4, 5, 6, 7, 8 }) {
        test_dense(rng, K, 256, 256, 1, 3, 1);
    }
    test_dense(rng, 4, 2560, 256, 3, 6, 1);
    test_experts(rng, 4, 256, 128, 6, 3, 2, 3, 4, 1);
    for (int K : { 1, 2, 3, 4, 5, 6, 7, 8 }) {
        test_dense(rng, K, 256, 256, 1, 3);
    }
    for (int rows : { 2, 3, 4, 5, 8, 13 }) {
        test_dense(rng, 3, 384, 256, rows, 4);
    }
    test_dense(rng, 5, 640, 384, 1, 7);
    test_dense(rng, 5, 640, 384, 6, 2);
    test_experts(rng, 3, 256, 128, 6, 3, 1, 1, 5);    // decode: shared input per token
    test_experts(rng, 3, 128, 256, 6, 3, 1, 3, 3);    // decode: per-slot input (down_proj shape)
    test_experts(rng, 3, 256, 128, 6, 3, 7, 1, 4);    // small batch
    test_experts(rng, 4, 128, 256, 8, 4, 24, 4, 6);   // prefill-ish, mixed group sizes
    // split-K heavy shapes (kb_n = 20: S up to 10)
    test_dense(rng, 3, 2560, 256, 1, 6);
    test_dense(rng, 5, 2560, 128, 2, 5);
    test_experts(rng, 3, 2560, 128, 4, 2, 1, 1, 6);
    test_experts(rng, 3, 2560, 128, 5, 3, 2, 3, 4);
    // the same with split-K disabled (S = 1 path)
    ggml_cpu_exl3_set_splitk_target(1);
    std::printf("split-K disabled:\n");
    test_dense(rng, 3, 384, 256, 1, 4);
    test_dense(rng, 5, 640, 384, 3, 3);
    test_experts(rng, 3, 256, 128, 6, 3, 1, 1, 5);
    ggml_cpu_exl3_set_splitk_target(64);
    g_props.push_back({ "synthetic-k1-k8", "exl3_cpu_isa_tiers",
                        std::string("every enabled ISA tier (") + ggml_cpu_exl3_isa() + " and below) produces bit-identical outputs to the scalar tier on all synthetic dense and expert cases (GEMV and GEMM paths)",
                        double(g_isa_bad), 0.0, g_isa_bad == 0 && g_isa_cmp > 0 });
    g_props.push_back({ "synthetic-k1-k8", "exl3_cpu_thread_count",
                        "outputs are bit-identical between the multi-thread and the single-thread run on all synthetic dense cases",
                        double(g_thr_bad), 0.0, g_thr_bad == 0 && g_thr_cmp > 0 });
    g_props.push_back({ "synthetic-k1-k8", "exl3_cpu_gemv_int8",
                        "int8 GEMV output is within relative-L2 0.02 of an independent canonical reference on all synthetic cases",
                        g_worst[0], 0.02, g_worst[0] <= 0.02 });
    g_props.push_back({ "synthetic-k1-k8", "exl3_cpu_gemm_fp32",
                        "fp32 GEMM output is within relative-L2 2e-3 of an independent canonical reference on all synthetic cases",
                        g_worst[1], 2e-3, g_worst[1] <= 2e-3 });
    if (!json_out.empty()) {
        FILE * f = std::fopen(json_out.c_str(), "w");
        std::fprintf(f, "{\"isa\": \"%s\", \"failures\": %d, \"isa_comparisons\": %d, \"thread_comparisons\": %d, \"props\": [", ggml_cpu_exl3_isa(), g_fail, g_isa_cmp, g_thr_cmp);
        for (size_t i = 0; i < g_props.size(); ++i) {
            const Prop & p = g_props[i];
            std::fprintf(f, "%s{\"fixture\": \"%s\", \"path\": \"%s\", \"proposition\": \"%s\", \"value\": %.9g, \"envelope\": %.9g, \"pass\": %s}",
                         i ? ", " : "", p.fixture.c_str(), p.path.c_str(), p.proposition.c_str(), p.value, p.envelope, p.pass ? "true" : "false");
        }
        std::fprintf(f, "]}\n");
        std::fclose(f);
    }
    if (g_fail) {
        std::printf("%d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
