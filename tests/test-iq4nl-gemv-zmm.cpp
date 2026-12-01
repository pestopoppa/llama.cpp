// [IQ4NL-GEMV-ZMM] Travelling CPU unit test + built-in micro-A/B benchmark for the widened
// 512-bit AVX-512 ZMM ggml_gemv_iq4_nl_8x8_q8_0 kernel (GGML_CPU_IQ4NL_ZMM=1 default ON,
// =0 reverts to the 256-bit AVX2 LUT path).
//
// Verifies:
//   1. Bit-exact parity (memcmp == 0, max_abs_diff == 0.0) between ZMM (ON) and AVX2 (OFF)
//      through the CPU_REPACK buffer across Q38FN expert-down shapes (K in {640, 1024, 2560,
//      4096, 10240}, N in {64, 640, 2560}), non-16-aligned/edge shapes (N in {8, 16, 24, 40,
//      56, 72, 120}, K in {32, 64, 96, 160}), large-K (K = 16416 > 512 blocks stack threshold),
//      and Q38FN MoE MUL_MAT_ID (k=640, m=2560, n_used=10).
//   2. GGML_CPU_IQ4NL_ZMM env kill-switch default (=1) and =0 revert semantics.
//   3. Built-in --bench mode (paired interleaved ON vs OFF micro-A/B at 1T and --threads N).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return false; \
    } \
} while (0)

struct mat_fixture {
    int64_t k = 0;
    int64_t n = 0;
    ggml_context * wctx = nullptr;
    ggml_context * gctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_backend_buffer_t gbuf = nullptr;
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
    ggml_tensor * out = nullptr;
    ggml_cgraph * gf = nullptr;
    std::string buft_name;
    size_t weight_bytes = 0;

    ~mat_fixture() {
        if (gbuf) ggml_backend_buffer_free(gbuf);
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (gctx) ggml_free(gctx);
        if (wctx) ggml_free(wctx);
    }
};

static bool init_mat_fixture(
        mat_fixture & f,
        ggml_backend_dev_t dev,
        ggml_backend_t be,
        int64_t k,
        int64_t n,
        int64_t nr,
        uint32_t seed) {
    f.k = k;
    f.n = n;

    auto get_extra = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");

    ggml_init_params wp = { 4 * ggml_tensor_overhead(), nullptr, true };
    f.wctx = ggml_init(wp);
    f.a    = ggml_new_tensor_2d(f.wctx, GGML_TYPE_IQ4_NL, k, n);

    ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    f.gctx = ggml_init(gp);
    f.b    = ggml_new_tensor_2d(f.gctx, GGML_TYPE_F32, k, nr);
    f.out  = ggml_mul_mat(f.gctx, f.a, f.b);

    for (ggml_backend_buffer_type_t * e = get_extra ? get_extra(dev) : nullptr; e && *e; ++e) {
        ggml_backend_buffer_t tb = ggml_backend_alloc_ctx_tensors_from_buft(f.wctx, *e);
        if (!tb) continue;
        if (ggml_backend_dev_supports_op(dev, f.out)) {
            f.wbuf = tb;
            f.buft_name = ggml_backend_buft_name(*e);
            break;
        }
        ggml_backend_buffer_free(tb);
        f.a->buffer = nullptr;
        f.a->data   = nullptr;
        f.a->extra  = nullptr;
    }
    CHECK(f.wbuf != nullptr, "CPU_REPACK did not accept IQ4_NL [%lld, %lld]", (long long) k, (long long) n);
    CHECK(f.buft_name.find("REPACK") != std::string::npos,
          "expected REPACK buffer for IQ4_NL [%lld, %lld], got %s",
          (long long) k, (long long) n, f.buft_name.c_str());

    ggml_backend_buffer_set_usage(f.wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const size_t row_bytes = ggml_row_size(GGML_TYPE_IQ4_NL, k);
    f.weight_bytes = row_bytes * (size_t) n;
    std::vector<float> wf((size_t) k * (size_t) n);
    for (float & v : wf) v = nd(rng);
    std::vector<uint8_t> wq(f.weight_bytes);
    ggml_quantize_chunk(GGML_TYPE_IQ4_NL, wf.data(), wq.data(), 0, n, k, nullptr);
    ggml_backend_tensor_set(f.a, wq.data(), 0, wq.size());

    f.gbuf = ggml_backend_alloc_ctx_tensors(f.gctx, be);
    CHECK(f.gbuf != nullptr, "gbuf alloc failed");

    std::vector<float> bf((size_t) k * (size_t) nr);
    for (float & v : bf) v = nd(rng);
    ggml_backend_tensor_set(f.b, bf.data(), 0, bf.size() * sizeof(float));

    f.gf = ggml_new_graph(f.gctx);
    ggml_build_forward_expand(f.gf, f.out);
    return true;
}

static bool compare_exact(
        const std::vector<float> & ref,
        const std::vector<float> & got,
        float & max_abs_diff,
        bool & bit_exact) {
    if (ref.size() != got.size() || ref.empty()) {
        return false;
    }
    bit_exact = (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
    max_abs_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            return false;
        }
        max_abs_diff = std::max(max_abs_diff, std::fabs(ref[i] - got[i]));
    }
    return true;
}

static bool test_mul_mat_shape(
        ggml_backend_dev_t dev,
        ggml_backend_t be,
        int64_t k,
        int64_t n,
        int64_t nr,
        uint32_t seed) {
    mat_fixture f;
    if (!init_mat_fixture(f, dev, be, k, n, nr, seed)) {
        return false;
    }

    std::vector<float> out_avx2((size_t) n * (size_t) nr);
    std::vector<float> out_zmm((size_t) n * (size_t) nr);

    ggml_cpu_set_iq4nl_zmm(0);
    CHECK(ggml_cpu_get_iq4nl_zmm() == 0, "failed to disable IQ4NL ZMM");
    CHECK(ggml_backend_graph_compute(be, f.gf) == GGML_STATUS_SUCCESS, "AVX2 compute failed");
    ggml_backend_tensor_get(f.out, out_avx2.data(), 0, out_avx2.size() * sizeof(float));

    ggml_cpu_set_iq4nl_zmm(1);
    CHECK(ggml_cpu_get_iq4nl_zmm() == 1, "failed to enable IQ4NL ZMM");
    CHECK(ggml_backend_graph_compute(be, f.gf) == GGML_STATUS_SUCCESS, "ZMM compute failed");
    ggml_backend_tensor_get(f.out, out_zmm.data(), 0, out_zmm.size() * sizeof(float));

    float max_diff = 0.0f;
    bool bit_exact = false;
    CHECK(compare_exact(out_avx2, out_zmm, max_diff, bit_exact),
          "non-finite or size mismatch for [%lld, %lld] nr=%lld", (long long) k, (long long) n, (long long) nr);
    CHECK(bit_exact && max_diff == 0.0f,
          "parity mismatch for [%lld, %lld] nr=%lld: max_abs_diff=%.9g bit_exact=%d",
          (long long) k, (long long) n, (long long) nr, max_diff, bit_exact ? 1 : 0);

    std::printf("  PASS MUL_MAT K=%-5lld N=%-5lld nr=%lld buft=%s bit_exact=%d max_abs_diff=%.1e\n",
                (long long) k, (long long) n, (long long) nr, f.buft_name.c_str(), bit_exact ? 1 : 0, max_diff);
    return true;
}

static bool test_mul_mat_id_q38fn(
        ggml_backend_dev_t dev,
        ggml_backend_t be,
        int64_t k,
        int64_t m,
        int64_t n_mats,
        int64_t n_used,
        int64_t n_tok,
        uint32_t seed) {
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");

    ggml_init_params wp = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * as = ggml_new_tensor_3d(wctx, GGML_TYPE_IQ4_NL, k, m, n_mats);

    ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * b   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, k, n_used, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * out = ggml_mul_mat_id(gctx, as, b, ids);

    ggml_backend_buffer_t wbuf = nullptr;
    std::string chosen;
    for (ggml_backend_buffer_type_t * e = get_extra ? get_extra(dev) : nullptr; e && *e; ++e) {
        ggml_backend_buffer_t tb = ggml_backend_alloc_ctx_tensors_from_buft(wctx, *e);
        if (!tb) continue;
        if (ggml_backend_dev_supports_op(dev, out)) {
            wbuf = tb;
            chosen = ggml_backend_buft_name(*e);
            break;
        }
        ggml_backend_buffer_free(tb);
        as->buffer = nullptr; as->data = nullptr; as->extra = nullptr;
    }
    CHECK(wbuf != nullptr && chosen.find("REPACK") != std::string::npos,
          "expected REPACK buffer for MUL_MAT_ID, got %s", chosen.c_str());

    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> wf((size_t) k * (size_t) m * (size_t) n_mats);
    for (float & x : wf) x = nd(rng);
    std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_IQ4_NL, k) * (size_t) m * (size_t) n_mats);
    ggml_quantize_chunk(GGML_TYPE_IQ4_NL, wf.data(), wq.data(), 0, m * n_mats, k, nullptr);
    ggml_backend_tensor_set(as, wq.data(), 0, wq.size());

    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, be);
    std::vector<float> bf((size_t) k * (size_t) n_used * (size_t) n_tok);
    for (float & x : bf) x = nd(rng);
    std::vector<int32_t> idv((size_t) n_used * (size_t) n_tok);
    for (int64_t t = 0; t < n_tok; ++t) {
        std::vector<int32_t> p((size_t) n_mats);
        std::iota(p.begin(), p.end(), 0);
        std::shuffle(p.begin(), p.end(), rng);
        for (int64_t j = 0; j < n_used; ++j) {
            idv[(size_t) (t * n_used + j)] = p[(size_t) j];
        }
    }
    ggml_backend_tensor_set(b, bf.data(), 0, bf.size() * sizeof(float));
    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);

    std::vector<float> out_avx2((size_t) m * (size_t) n_used * (size_t) n_tok);
    std::vector<float> out_zmm((size_t) m * (size_t) n_used * (size_t) n_tok);

    ggml_cpu_set_iq4nl_zmm(0);
    CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "MMID AVX2 failed");
    ggml_backend_tensor_get(out, out_avx2.data(), 0, out_avx2.size() * sizeof(float));

    ggml_cpu_set_iq4nl_zmm(1);
    CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "MMID ZMM failed");
    ggml_backend_tensor_get(out, out_zmm.data(), 0, out_zmm.size() * sizeof(float));

    float max_diff = 0.0f;
    bool bit_exact = false;
    const bool cmp_ok = compare_exact(out_avx2, out_zmm, max_diff, bit_exact);

    ggml_backend_buffer_free(gbuf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(gctx);
    ggml_free(wctx);

    CHECK(cmp_ok && bit_exact && max_diff == 0.0f,
          "MMID parity mismatch [%lld, %lld] n_used=%lld n_tok=%lld: max_abs_diff=%.9g bit_exact=%d",
          (long long) k, (long long) m, (long long) n_used, (long long) n_tok, max_diff, bit_exact ? 1 : 0);

    std::printf("  PASS MUL_MAT_ID K=%-5lld M=%-5lld experts=%lld top=%lld n_tok=%lld buft=%s bit_exact=%d max_abs_diff=%.1e\n",
                (long long) k, (long long) m, (long long) n_mats, (long long) n_used, (long long) n_tok,
                chosen.c_str(), bit_exact ? 1 : 0, max_diff);
    return true;
}

static bool test_env_killswitch() {
    // Reset to env-read mode (-1) and check against current GGML_CPU_IQ4NL_ZMM env var
    ggml_cpu_set_iq4nl_zmm(-1);
    const char * env = std::getenv("GGML_CPU_IQ4NL_ZMM");
    const int expected_env = (env == nullptr || std::atoi(env) != 0) ? 1 : 0;
    const int got_env = ggml_cpu_get_iq4nl_zmm();
    CHECK(got_env == expected_env, "env read mismatch: env=%s expected=%d got=%d",
          env ? env : "(unset)", expected_env, got_env);

    // Explicit toggle OFF -> ON -> env-reset
    ggml_cpu_set_iq4nl_zmm(0);
    CHECK(ggml_cpu_get_iq4nl_zmm() == 0, "set(0) failed");
    ggml_cpu_set_iq4nl_zmm(1);
    CHECK(ggml_cpu_get_iq4nl_zmm() == 1, "set(1) failed");
    ggml_cpu_set_iq4nl_zmm(-1);
    CHECK(ggml_cpu_get_iq4nl_zmm() == expected_env, "reset(-1) failed");

    std::printf("  PASS ENV_KILLSWITCH GGML_CPU_IQ4NL_ZMM=%s -> %d (toggle 0/1/-1 OK)\n",
                env ? env : "(unset->1)", got_env);
    return true;
}

static double median_us(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static bool run_bench_for_threads(
        ggml_backend_dev_t dev,
        int n_threads,
        int warmup,
        int iters) {
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_cpu_set_n_threads(be, n_threads);

    struct shape_desc {
        const char * name;
        int64_t k;
        int64_t n;
    };
    const shape_desc shapes[] = {
        { "Q38FN_expert_down_640x2560",    640,  2560 },
        { "Q38FN_expert_up_2560x640",     2560,   640 },
        { "Q38FN_dense_2560x10240",       2560, 10240 },
        { "Q38FN_dense_10240x2560",      10240,  2560 },
        { "Q38FN_square_4096x2560",       4096,  2560 },
    };

    std::printf("\n=== BENCH IQ4NL-GEMV-ZMM threads=%d warmup=%d iters=%d ===\n", n_threads, warmup, iters);
    for (const auto & sh : shapes) {
        mat_fixture f;
        if (!init_mat_fixture(f, dev, be, sh.k, sh.n, 1, 1337u)) {
            ggml_backend_free(be);
            return false;
        }
        std::vector<float> out_off((size_t) sh.n), out_on((size_t) sh.n);

        // Warmup both paths + verify bit-exact parity
        ggml_cpu_set_iq4nl_zmm(0);
        for (int i = 0; i < warmup; ++i) ggml_backend_graph_compute(be, f.gf);
        ggml_backend_tensor_get(f.out, out_off.data(), 0, out_off.size() * sizeof(float));

        ggml_cpu_set_iq4nl_zmm(1);
        for (int i = 0; i < warmup; ++i) ggml_backend_graph_compute(be, f.gf);
        ggml_backend_tensor_get(f.out, out_on.data(), 0, out_on.size() * sizeof(float));

        float max_diff = 0.0f;
        bool bit_exact = false;
        CHECK(compare_exact(out_off, out_on, max_diff, bit_exact) && bit_exact,
              "bench parity failed for %s", sh.name);

        // Interleaved ABBA pairs to cancel cache/thermal drift
        std::vector<double> us_off, us_on;
        us_off.reserve((size_t) iters);
        us_on.reserve((size_t) iters);
        for (int it = 0; it < iters; ++it) {
            const int order[2] = { (it & 1) ? 1 : 0, (it & 1) ? 0 : 1 };
            for (int arm : order) {
                ggml_cpu_set_iq4nl_zmm(arm);
                const auto t0 = std::chrono::steady_clock::now();
                ggml_backend_graph_compute(be, f.gf);
                const auto t1 = std::chrono::steady_clock::now();
                const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                if (arm == 0) us_off.push_back(us);
                else          us_on.push_back(us);
            }
        }
        const double med_off = median_us(us_off);
        const double med_on  = median_us(us_on);
        const double gb_off  = ((double) f.weight_bytes / 1e9) / (med_off * 1e-6);
        const double gb_on   = ((double) f.weight_bytes / 1e9) / (med_on  * 1e-6);
        const double speedup = med_off / med_on;

        std::printf("  BENCH %-28s [%5lld x %5lld] bytes=%8zu avx2=%.2f us (%.2f GB/s) zmm=%.2f us (%.2f GB/s) speedup=%.3fx bit_exact=%d\n",
                    sh.name, (long long) sh.k, (long long) sh.n, f.weight_bytes,
                    med_off, gb_off, med_on, gb_on, speedup, bit_exact ? 1 : 0);
    }

    ggml_backend_free(be);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    bool do_bench = false;
    int  bench_threads = 8;
    int  bench_iters   = 40;
    int  bench_warmup  = 6;
    int  test_threads  = 4;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            bench_threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            bench_iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            bench_warmup = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--test-threads") == 0 && i + 1 < argc) {
            test_threads = std::atoi(argv[++i]);
        }
    }

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        std::fprintf(stderr, "FATAL: no CPU backend device\n");
        return 1;
    }

    // 1. Env kill-switch check (before any override)
    if (!test_env_killswitch()) {
        return 1;
    }

    // 2. Unit parity tests across Q38FN shapes + edge/unaligned shapes + large-K + MoE MUL_MAT_ID
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_cpu_set_n_threads(be, test_threads);

    struct test_shape { int64_t k; int64_t n; int64_t nr; };
    const test_shape shapes[] = {
        // Q38FN expert-down & dense shapes (K in {640, 1024, 2560, 4096, 10240}, N in {64, 640, 2560})
        {   640,   64, 1 },
        {   640,  640, 1 },
        {   640, 2560, 1 },
        {  1024,   64, 1 },
        {  1024,  640, 1 },
        {  1024, 2560, 1 },
        {  2560,   64, 1 },
        {  2560,  640, 1 },
        {  2560, 2560, 1 },
        {  2560, 10240, 1 },
        {  4096,   64, 1 },
        {  4096,  640, 1 },
        {  4096, 2560, 1 },
        { 10240,   64, 1 },
        { 10240,  640, 1 },
        { 10240, 2560, 1 },
        // Small & non-16-aligned edge shapes (exercises 8-col ZMM tail + multi-row nr=2,3 GEMV tail)
        {    32,    8, 1 },
        {    64,   16, 1 },
        {    96,   24, 1 },
        {   160,   40, 1 },
        {   640,   56, 1 },
        {   640,   72, 1 },
        {   640,  120, 2 },
        {   640,  120, 3 },
        // Large-K (> 512 blocks = 16384 -> tests non-stack-cached fallback path + 8-col tail)
        { 16416,   24, 1 },
    };

    int n_passed = 1; // env killswitch
    uint32_t seed = 20261201u;
    for (const auto & sh : shapes) {
        if (!test_mul_mat_shape(dev, be, sh.k, sh.n, sh.nr, seed++)) {
            ggml_backend_free(be);
            return 1;
        }
        n_passed++;
    }

    // Q38FN MoE MUL_MAT_ID (k=640, m=2560, n_used=10) for decode n_tok=1 and verify n_tok=4
    for (int64_t n_tok : { int64_t(1), int64_t(4) }) {
        if (!test_mul_mat_id_q38fn(dev, be, 640, 2560, 32, 10, n_tok, seed++)) {
            ggml_backend_free(be);
            return 1;
        }
        n_passed++;
    }

    // Restore env mode before optional bench
    ggml_cpu_set_iq4nl_zmm(-1);
    ggml_backend_free(be);

    std::printf("SUMMARY test-iq4nl-gemv-zmm passed=%d failed=0 bit_exact=true\n", n_passed);

    if (do_bench) {
        if (!run_bench_for_threads(dev, 1, bench_warmup, bench_iters)) {
            return 1;
        }
        if (bench_threads > 1) {
            if (!run_bench_for_threads(dev, bench_threads, bench_warmup, bench_iters)) {
                return 1;
            }
        }
    }

    return 0;
}
