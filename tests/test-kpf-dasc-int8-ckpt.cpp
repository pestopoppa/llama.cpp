// KPF-DASC: unit test for opt-in recurrent S-state checkpoint compression (bf16 / int8 + zero-row sparsity)
#include "../src/llama-memory-recurrent.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;
#define KPF_CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

static const size_t N_ROWS = 48 * 128, ROW_LEN = 128;

static std::vector<float> make_state(double sparsity, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<float> v(N_ROWS * ROW_LEN, 0.0f);
    for (size_t r = 0; r < N_ROWS; ++r) {
        if (u(rng) < sparsity) continue;
        const float rs = 0.2f + 3.0f * u(rng);
        for (size_t i = 0; i < ROW_LEN; ++i) v[r * ROW_LEN + i] = nd(rng) * rs;
    }
    return v;
}

static void check_mode(llama_rs_ckpt_comp_mode mode, const char * name, double max_rel, double min_cos, double min_ratio_dense, double min_ratio_sparse) {
    for (int s = 0; s < 2; ++s) {
        const auto x = make_state(s ? 0.35 : 0.0, 1234 + s);
        std::vector<uint8_t> blob;
        std::vector<float> y;
        KPF_CHECK(llama_rs_ckpt_compress_f32(x.data(), N_ROWS, ROW_LEN, mode, blob));
        KPF_CHECK(llama_rs_ckpt_decompress_f32(blob.data(), blob.size(), x.size(), y));
        KPF_CHECK(y.size() == x.size());
        if (y.size() != x.size()) return;
        double dot = 0, nx = 0, ny = 0, max_err = 0, amax = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            dot += (double) x[i] * y[i]; nx += (double) x[i] * x[i]; ny += (double) y[i] * y[i];
            max_err = std::fmax(max_err, std::fabs((double) x[i] - y[i]));
            amax    = std::fmax(amax, std::fabs((double) x[i]));
        }
        // max_rel_err: per-row max abs error normalized by that row's absmax
        double max_rel_err = 0;
        for (size_t r = 0; r < N_ROWS; ++r) {
            double ra = 0, re = 0;
            for (size_t i = 0; i < ROW_LEN; ++i) {
                ra = std::fmax(ra, std::fabs((double) x[r * ROW_LEN + i]));
                re = std::fmax(re, std::fabs((double) x[r * ROW_LEN + i] - y[r * ROW_LEN + i]));
            }
            if (ra > 0) max_rel_err = std::fmax(max_rel_err, re / ra); else KPF_CHECK(re == 0);
        }
        const double cos   = dot / (std::sqrt(nx) * std::sqrt(ny));
        const double ratio = (double) (x.size() * sizeof(float)) / blob.size();
        std::printf("%-4s %-6s: %zu -> %zu bytes, ratio %.4fx, max_rel_err %.3e, cos_sim %.8f\n",
                    name, s ? "sparse" : "dense", x.size() * sizeof(float), blob.size(), ratio, max_rel_err, cos);
        KPF_CHECK(max_rel_err < max_rel);
        KPF_CHECK(cos > min_cos);
        KPF_CHECK(ratio >= (s ? min_ratio_sparse : min_ratio_dense));
    }
}

int main() {
    unsetenv("LLAMA_RS_CKPT_COMP");
    KPF_CHECK(llama_rs_ckpt_comp_from_env() == LLAMA_RS_CKPT_COMP_OFF);
    setenv("LLAMA_RS_CKPT_COMP", "bogus", 1);
    KPF_CHECK(llama_rs_ckpt_comp_from_env() == LLAMA_RS_CKPT_COMP_OFF);
    setenv("LLAMA_RS_CKPT_COMP", "bf16", 1);
    KPF_CHECK(llama_rs_ckpt_comp_from_env() == LLAMA_RS_CKPT_COMP_BF16);
    setenv("LLAMA_RS_CKPT_COMP", "int8", 1);
    KPF_CHECK(llama_rs_ckpt_comp_from_env() == LLAMA_RS_CKPT_COMP_INT8);
    unsetenv("LLAMA_RS_CKPT_COMP");

    check_mode(LLAMA_RS_CKPT_COMP_BF16, "bf16", 1e-2, 0.9999, 1.99, 2.9);
    check_mode(LLAMA_RS_CKPT_COMP_INT8, "int8", 2e-2, 0.9995, 3.85, 5.0);

    // negative cases
    const auto x = make_state(0.35, 7);
    std::vector<uint8_t> blob, bad;
    std::vector<float> y;
    KPF_CHECK(llama_rs_ckpt_compress_f32(x.data(), N_ROWS, ROW_LEN, LLAMA_RS_CKPT_COMP_INT8, blob));
    KPF_CHECK(!llama_rs_ckpt_compress_f32(x.data(), N_ROWS, ROW_LEN, LLAMA_RS_CKPT_COMP_OFF, bad));

    bad = blob; bad[0] ^= 0xFF;                       // corrupt magic
    KPF_CHECK(!llama_rs_ckpt_decompress_f32(bad.data(), bad.size(), x.size(), y));
    KPF_CHECK(!llama_rs_ckpt_decompress_f32(blob.data(), blob.size() - 1, x.size(), y)); // truncated
    KPF_CHECK(!llama_rs_ckpt_decompress_f32(blob.data(), 10, x.size(), y));              // truncated header
    bad = blob; { uint32_t m = 7; std::memcpy(bad.data() + 4, &m, 4); }                  // bad mode
    KPF_CHECK(!llama_rs_ckpt_decompress_f32(bad.data(), bad.size(), x.size(), y));
    KPF_CHECK(!llama_rs_ckpt_decompress_f32(blob.data(), blob.size(), x.size() - 1, y)); // wrong expected_floats
    KPF_CHECK(!llama_rs_ckpt_decompress_f32(nullptr, 0, x.size(), y));
    KPF_CHECK(llama_rs_ckpt_decompress_f32(blob.data(), blob.size(), x.size(), y));      // original still OK

    std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
