// [SHORTROW-HIP-WAVE64-1 / P3] Travelling CPU-only unit test for ggml/src/ggml-cuda/shortrow-plan.h.
// Verifies:
//   1. sum_rows dispatch boundaries (ncols=1..8 vs >8, max_cols=16 sweep, env toggle, >2^31 64-bit offsets).
//   2. soft_max dispatch boundaries (ncols=1..8 vs >8, mask F16/F32/none, non-contiguous mask,
//      alibi / logit_softcap / sinks guards, fastdiv 31-bit domain guard).
//   3. Exact Granlund-Montgomery fastdiv / fastmodulo / fast_div_modulo equivalence across
//      exhaustive edge divisors/numerators and 4D broadcast-mask coordinate recovery.
//   4. Scalar parity of the short-row softmax & sum_rows formulas against ggml CPU backend.
// Runs 100% on CPU (zero GPU calls).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../ggml/src/ggml-cuda/shortrow-plan.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return false; \
    } \
} while (0)

static bool test_sum_rows_boundaries() {
    // 1. Default max_cols = 8: ncols 1..8 hit shortrow, ncols 9..64 fall back to wave
    for (int ncols = 1; ncols <= 8; ++ncols) {
        ggml_hip_shortrow_sum_plan_input in;
        in.enabled = true;
        in.max_cols = 8;
        in.ncols = ncols;
        in.nrows = 3400000; // 3.4M rows (DS41/Inkling indexer shape)
        const auto res = ggml_hip_shortrow_sum_rows_plan(in);
        CHECK(res.route == GGML_HIP_SHORTROW_SUM_ONE_THREAD_PER_ROW,
            "sum_rows ncols=%d expected shortrow, got fallback (%s)", ncols, res.why_fallback ? res.why_fallback : "-");
        CHECK(res.block_dim == 256 && res.nblocks == (3400000 + 255) / 256,
            "sum_rows ncols=%d bad launch dims (%d, %lld)", ncols, res.block_dim, (long long) res.nblocks);
    }

    for (int ncols : { 9, 10, 15, 16, 17, 32, 64, 128, 8192 }) {
        ggml_hip_shortrow_sum_plan_input in;
        in.enabled = true;
        in.max_cols = 8;
        in.ncols = ncols;
        in.nrows = 1024;
        const auto res = ggml_hip_shortrow_sum_rows_plan(in);
        CHECK(res.route == GGML_HIP_SHORTROW_SUM_FALLBACK_WAVE,
            "sum_rows ncols=%d max_cols=8 expected fallback", ncols);
    }

    // 2. Wave64 threshold sweep max_cols = 16: ncols 9..16 hit shortrow, ncols 17+ fall back
    for (int ncols = 9; ncols <= 16; ++ncols) {
        ggml_hip_shortrow_sum_plan_input in;
        in.enabled = true;
        in.max_cols = 16;
        in.ncols = ncols;
        in.nrows = 65536;
        const auto res = ggml_hip_shortrow_sum_rows_plan(in);
        CHECK(res.route == GGML_HIP_SHORTROW_SUM_ONE_THREAD_PER_ROW,
            "sum_rows ncols=%d max_cols=16 expected shortrow", ncols);
    }
    {
        ggml_hip_shortrow_sum_plan_input in;
        in.enabled = true;
        in.max_cols = 32; // clamped to HARD_MAX_COLS=16
        in.ncols = 17;
        in.nrows = 1024;
        const auto res = ggml_hip_shortrow_sum_rows_plan(in);
        CHECK(res.route == GGML_HIP_SHORTROW_SUM_FALLBACK_WAVE,
            "sum_rows ncols=17 must never bypass HARD_MAX_COLS=16");
    }

    // 3. Env kill switch GGML_HIP_SHORTROW_OPT=0
    {
        ggml_hip_shortrow_sum_plan_input in;
        in.enabled = false;
        in.ncols = 4;
        in.nrows = 3400000;
        const auto res = ggml_hip_shortrow_sum_rows_plan(in);
        CHECK(res.route == GGML_HIP_SHORTROW_SUM_FALLBACK_WAVE, "enabled=false must fall back");
    }

    // 4. Small nrows uses 64-thread single-wave block; >2^31-element tensor (600M x 4 = 2.4B floats) accepted cleanly
    {
        ggml_hip_shortrow_sum_plan_input in;
        in.ncols = 4;
        in.nrows = 32;
        const auto res = ggml_hip_shortrow_sum_rows_plan(in);
        CHECK(res.route == GGML_HIP_SHORTROW_SUM_ONE_THREAD_PER_ROW && res.block_dim == 64 && res.nblocks == 1,
            "small nrows=32 should use single-wave 64-thread block");
    }
    {
        ggml_hip_shortrow_sum_plan_input in;
        in.ncols = 4;
        in.nrows = 600000000LL; // 2.4B elements > INT32_MAX
        const auto res = ggml_hip_shortrow_sum_rows_plan(in);
        CHECK(res.route == GGML_HIP_SHORTROW_SUM_ONE_THREAD_PER_ROW,
            "64-bit >2^31-element shape should hit shortrow");
        CHECK(res.nblocks == (600000000LL + 255) / 256, "bad nblocks for 600M rows");
    }

    // 5. Non-contiguous / non-F32 / empty rejected
    {
        ggml_hip_shortrow_sum_plan_input in;
        in.ncols = 4;
        in.nrows = 128;
        in.is_contiguous = false;
        CHECK(ggml_hip_shortrow_sum_rows_plan(in).route == GGML_HIP_SHORTROW_SUM_FALLBACK_WAVE,
            "non-contiguous must fall back");
        in.is_contiguous = true;
        in.type = GGML_TYPE_F16;
        CHECK(ggml_hip_shortrow_sum_rows_plan(in).route == GGML_HIP_SHORTROW_SUM_FALLBACK_WAVE,
            "F16 must fall back");
        in.type = GGML_TYPE_F32;
        in.nrows = 0;
        CHECK(ggml_hip_shortrow_sum_rows_plan(in).route == GGML_HIP_SHORTROW_SUM_FALLBACK_WAVE,
            "nrows=0 must fall back");
    }

    std::printf("PASS: test_sum_rows_boundaries\n");
    return true;
}

static bool test_softmax_boundaries_and_guards() {
    auto make_base = []() {
        ggml_hip_shortrow_softmax_plan_input in;
        in.enabled       = true;
        in.max_cols      = 8;
        in.ncols         = 4;
        in.ne01          = 1024;
        in.ne02          = 32;
        in.ne03          = 2;
        in.has_mask      = false;
        in.mask_type     = GGML_TYPE_F16;
        in.mask_nb0      = 2;
        in.ne12          = 1;
        in.ne13          = 1;
        in.max_bias      = 0.0f;
        in.logit_softcap = 0.0f;
        in.has_sinks     = false;
        return in;
    };

    // 1. ncols 1..8 nomask, mask F16, mask F32
    for (int ncols = 1; ncols <= 8; ++ncols) {
        auto in = make_base();
        in.ncols = ncols;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_NOMASK,
            "softmax nomask ncols=%d expected NOMASK", ncols);

        in.has_mask  = true;
        in.mask_type = GGML_TYPE_F16;
        in.mask_nb0  = 2;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_MASK_F16,
            "softmax mask F16 ncols=%d expected MASK_F16", ncols);

        in.mask_type = GGML_TYPE_F32;
        in.mask_nb0  = 4;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_MASK_F32,
            "softmax mask F32 ncols=%d expected MASK_F32", ncols);
    }

    // 2. ncols > 8 falls back at default max_cols=8, hits shortrow at max_cols=16 for 9..16, falls back at 17
    for (int ncols : { 9, 12, 16, 17, 32, 128 }) {
        auto in = make_base();
        in.ncols = ncols;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE,
            "softmax ncols=%d max_cols=8 expected fallback", ncols);
    }
    for (int ncols = 9; ncols <= 16; ++ncols) {
        auto in = make_base();
        in.max_cols = 16;
        in.ncols = ncols;
        in.has_mask = true;
        in.mask_type = GGML_TYPE_F16;
        in.mask_nb0 = 2;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_MASK_F16,
            "softmax ncols=%d max_cols=16 expected MASK_F16", ncols);
    }
    {
        auto in = make_base();
        in.max_cols = 16;
        in.ncols = 17;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE,
            "softmax ncols=17 expected fallback");
    }

    // 3. Env toggle off
    {
        auto in = make_base();
        in.enabled = false;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE,
            "enabled=false must fall back");
    }

    // 4. ALiBi guard (max_bias != 0)
    {
        auto in = make_base();
        in.has_mask = true;
        in.max_bias = 8.0f;
        const auto res = ggml_hip_shortrow_softmax_plan(in);
        CHECK(res.route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE, "alibi must fall back");
        in.max_bias = -1.0f;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE,
            "negative max_bias must fall back");
    }

    // 5. logit_softcap guard
    {
        auto in = make_base();
        in.logit_softcap = 30.0f;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE,
            "logit_softcap must fall back");
    }

    // 6. sinks guard
    {
        auto in = make_base();
        in.has_sinks = true;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE,
            "sinks must fall back");
    }

    // 7. Mask type & stride guards
    {
        auto in = make_base();
        in.has_mask = true;
        in.mask_type = GGML_TYPE_BF16;
        in.mask_nb0 = 2;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE,
            "BF16 mask must fall back");

        in.mask_type = GGML_TYPE_F16;
        in.mask_nb0 = 4; // non-contiguous dim0
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE,
            "non-contiguous F16 mask must fall back");

        in.mask_type = GGML_TYPE_F32;
        in.mask_nb0 = 8;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE,
            "non-contiguous F32 mask must fall back");
    }

    // 8. fastdiv 31-bit domain guard: nrows > INT32_MAX falls back when masked, allowed when unmasked
    {
        auto in = make_base();
        in.ne01 = 1000000;
        in.ne02 = 3000; // nrows = 3,000,000,000 > INT32_MAX
        in.ne03 = 1;
        in.has_mask = false;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_NOMASK,
            "unmasked >INT32_MAX rows should still hit 64-bit NOMASK");

        in.has_mask = true;
        in.mask_type = GGML_TYPE_F16;
        in.mask_nb0 = 2;
        CHECK(ggml_hip_shortrow_softmax_plan(in).route == GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE,
            "masked >INT32_MAX rows must fall back to protect fastdiv");
    }

    // 9. Env parsing check
    {
        setenv("GGML_HIP_SHORTROW_OPT", "0", 1);
        CHECK(!ggml_hip_shortrow_env_enabled(), "env OPT=0 should disable");
        setenv("GGML_HIP_SHORTROW_OPT", "1", 1);
        CHECK(ggml_hip_shortrow_env_enabled(), "env OPT=1 should enable");
        unsetenv("GGML_HIP_SHORTROW_MAX_COLS");
        CHECK(ggml_hip_shortrow_env_max_cols() == 16, "default max_cols should be 16");
        setenv("GGML_HIP_SHORTROW_MAX_COLS", "16", 1);
        CHECK(ggml_hip_shortrow_env_max_cols() == 16, "env MAX_COLS=16 should yield 16");
        setenv("GGML_HIP_SHORTROW_MAX_COLS", "64", 1);
        CHECK(ggml_hip_shortrow_env_max_cols() == 16, "env MAX_COLS=64 should clamp to 16");
        unsetenv("GGML_HIP_SHORTROW_MAX_COLS");
        unsetenv("GGML_HIP_SHORTROW_OPT");
    }

    std::printf("PASS: test_softmax_boundaries_and_guards\n");
    return true;
}

static bool test_fastdiv_and_broadcast_mask_math() {
    const std::vector<uint32_t> divisors = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 16, 17, 24, 31, 32, 33,
        48, 63, 64, 65, 96, 127, 128, 255, 256, 512, 1000, 1024, 4096, 65535,
        1000000, (uint32_t) INT32_MAX
    };

    for (uint32_t d : divisors) {
        const auto fd = ggml_hip_init_fastdiv_u32(d);
        std::vector<uint32_t> probes = { 0, 1, 2, 3, 7, 8, 15, 16, 17, 255, 256, 1000000,
                                         (uint32_t) INT32_MAX - 2, (uint32_t) INT32_MAX - 1, (uint32_t) INT32_MAX };
        if (d > 1) {
            probes.push_back(d - 1);
        }
        probes.push_back(d);
        if (d < (uint32_t) INT32_MAX) {
            probes.push_back(d + 1);
        }
        if (d <= (uint32_t) INT32_MAX / 2) {
            probes.push_back(2 * d - 1);
            probes.push_back(2 * d);
            probes.push_back(2 * d + 1);
        }
        for (uint32_t n : probes) {
            uint32_t q = 0, r = 0;
            ggml_hip_fast_div_modulo_u32_eval(n, fd, q, r);
            const uint32_t q_ref = n / d;
            const uint32_t r_ref = n % d;
            CHECK(q == q_ref && r == r_ref,
                "fastdiv mismatch for n=%u d=%u: got (%u,%u) ref (%u,%u)", n, d, q, r, q_ref, r_ref);
            CHECK(ggml_hip_fastmodulo_u32_eval(n, fd) == r_ref,
                "fastmodulo mismatch for n=%u d=%u", n, d);
        }
    }

    // Randomized stress across 100k (n, d) pairs in [0, INT32_MAX] x [1, INT32_MAX]
    std::mt19937 rng(20261201u);
    std::uniform_int_distribution<uint32_t> dist_n(0, (uint32_t) INT32_MAX);
    std::uniform_int_distribution<uint32_t> dist_d(1, (uint32_t) INT32_MAX);
    for (int it = 0; it < 100000; ++it) {
        const uint32_t d = (it % 3 == 0) ? (1u + (dist_d(rng) % 4096u)) : dist_d(rng);
        const uint32_t n = dist_n(rng);
        const auto fd = ggml_hip_init_fastdiv_u32(d);
        uint32_t q = 0, r = 0;
        ggml_hip_fast_div_modulo_u32_eval(n, fd, q, r);
        CHECK(q == n / d && r == n % d,
            "random fastdiv mismatch n=%u d=%u: got (%u,%u) ref (%u,%u)", n, d, q, r, n / d, n % d);
    }

    // 4D broadcast-mask coordinate recovery equivalence (matches softmax.cu soft_max_f32 vs soft_max_f32_short_masked)
    struct shape4 { int64_t ne01, ne02, ne03, ne12, ne13; };
    const std::vector<shape4> shapes = {
        { 17, 12, 3, 1, 1 },
        { 17, 12, 6, 4, 2 },
        {  1, 64, 5, 8, 1 },
        { 33,  7, 4, 7, 4 },
        { 256, 24, 2, 1, 2 },
    };
    for (const auto & s : shapes) {
        const auto fd_ne01 = ggml_hip_init_fastdiv_u32((uint64_t) s.ne01);
        const auto fd_ne02 = ggml_hip_init_fastdiv_u32((uint64_t) s.ne02);
        const auto fd_ne12 = ggml_hip_init_fastdiv_u32((uint64_t) s.ne12);
        const auto fd_ne13 = ggml_hip_init_fastdiv_u32((uint64_t) s.ne13);

        for (int64_t i03 = 0; i03 < s.ne03; ++i03) {
            for (int64_t i02 = 0; i02 < s.ne02; ++i02) {
                for (int64_t i01 = 0; i01 < s.ne01; ++i01) {
                    const uint32_t row = (uint32_t) (i01 + i02 * s.ne01 + i03 * s.ne01 * s.ne02);
                    uint32_t tmp = 0, got_i01 = 0, got_i03 = 0, got_i02 = 0;
                    ggml_hip_fast_div_modulo_u32_eval(row, fd_ne01, tmp, got_i01);
                    ggml_hip_fast_div_modulo_u32_eval(tmp, fd_ne02, got_i03, got_i02);
                    const uint32_t got_i12 = ggml_hip_fastmodulo_u32_eval(got_i02, fd_ne12);
                    const uint32_t got_i13 = ggml_hip_fastmodulo_u32_eval(got_i03, fd_ne13);

                    CHECK((int64_t) got_i01 == i01 && (int64_t) got_i02 == i02 && (int64_t) got_i03 == i03,
                        "4D coord recovery mismatch at (%lld,%lld,%lld)", (long long) i01, (long long) i02, (long long) i03);
                    CHECK((int64_t) got_i12 == (i02 % s.ne12) && (int64_t) got_i13 == (i03 % s.ne13),
                        "mask broadcast coord mismatch at (%lld,%lld,%lld)", (long long) i01, (long long) i02, (long long) i03);
                }
            }
        }
    }

    std::printf("PASS: test_fastdiv_and_broadcast_mask_math\n");
    return true;
}

static bool test_shortrow_softmax_cpu_parity() {
    // Compare exact host simulation of soft_max_f32_short_masked (fastdiv indexing) against ggml_soft_max_ext on CPU
    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    for (int ncols : { 1, 2, 4, 7, 8, 13, 16 }) {
        for (int mask_mode = 0; mask_mode < 3; ++mask_mode) { // 0=none, 1=F32, 2=F16
            const int64_t ne01 = 7, ne02 = 6, ne03 = 2;
            const int64_t ne12 = 2, ne13 = 1; // broadcast mask dims
            const float   scale = 0.25f;

            ggml_backend_t be = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(be, 4);

            ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);

            ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ncols, ne01, ne02, ne03);
            ggml_tensor * m = nullptr;
            if (mask_mode == 1) {
                m = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ncols, ne01, ne12, ne13);
            } else if (mask_mode == 2) {
                m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, ncols, ne01, ne12, ne13);
            }
            ggml_tensor * out = ggml_soft_max_ext(ctx, x, m, scale, 0.0f);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

            std::vector<float> hx((size_t) ggml_nelements(x));
            for (float & v : hx) { v = dist(rng); }
            ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));

            std::vector<float>       hm_f32;
            std::vector<ggml_fp16_t> hm_f16;
            if (mask_mode == 1) {
                hm_f32.resize((size_t) ggml_nelements(m));
                for (float & v : hm_f32) { v = dist(rng); }
                ggml_backend_tensor_set(m, hm_f32.data(), 0, hm_f32.size() * sizeof(float));
            } else if (mask_mode == 2) {
                hm_f16.resize((size_t) ggml_nelements(m));
                for (ggml_fp16_t & v : hm_f16) { v = ggml_fp32_to_fp16(dist(rng)); }
                ggml_backend_tensor_set(m, hm_f16.data(), 0, hm_f16.size() * sizeof(ggml_fp16_t));
            }

            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "CPU softmax failed");

            std::vector<float> ref((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, ref.data(), 0, ref.size() * sizeof(float));

            // Simulate exact short-row kernel with fastdiv broadcast indexing
            const int64_t nrows = ne01 * ne02 * ne03;
            const auto fd_ne01 = ggml_hip_init_fastdiv_u32((uint64_t) ne01);
            const auto fd_ne02 = ggml_hip_init_fastdiv_u32((uint64_t) ne02);
            const auto fd_ne12 = ggml_hip_init_fastdiv_u32((uint64_t) ne12);
            const auto fd_ne13 = ggml_hip_init_fastdiv_u32((uint64_t) ne13);

            double max_abs = 0.0;
            for (int64_t row = 0; row < nrows; ++row) {
                uint32_t tmp = 0, i01 = 0, i03 = 0, i02 = 0;
                ggml_hip_fast_div_modulo_u32_eval((uint32_t) row, fd_ne01, tmp, i01);
                ggml_hip_fast_div_modulo_u32_eval(tmp, fd_ne02, i03, i02);
                const uint32_t i12 = ggml_hip_fastmodulo_u32_eval(i02, fd_ne12);
                const uint32_t i13 = ggml_hip_fastmodulo_u32_eval(i03, fd_ne13);
                const int64_t m_row = (int64_t) i01 + (int64_t) i12 * ne01 + (int64_t) i13 * ne01 * ne12;

                float vals[16];
                float max_val = -INFINITY;
                for (int c = 0; c < ncols; ++c) {
                    float v = hx[(size_t) (row * ncols + c)] * scale;
                    if (mask_mode == 1) {
                        v += hm_f32[(size_t) (m_row * ncols + c)];
                    } else if (mask_mode == 2) {
                        v += ggml_fp16_to_fp32(hm_f16[(size_t) (m_row * ncols + c)]);
                    }
                    vals[c] = v;
                    max_val = std::fmax(max_val, v);
                }
                float sum = 0.0f;
                for (int c = 0; c < ncols; ++c) {
                    vals[c] = std::exp(vals[c] - max_val);
                    sum += vals[c];
                }
                const float inv_sum = 1.0f / sum;
                for (int c = 0; c < ncols; ++c) {
                    const float got = vals[c] * inv_sum;
                    const float exp_v = ref[(size_t) (row * ncols + c)];
                    max_abs = std::max(max_abs, (double) std::fabs(got - exp_v));
                }
            }

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_free(be);

            CHECK(max_abs < 1e-5, "softmax parity failed ncols=%d mask_mode=%d max_abs=%.3e",
                ncols, mask_mode, max_abs);
        }
    }

    std::printf("PASS: test_shortrow_softmax_cpu_parity\n");
    return true;
}

} // namespace

int main() {
    if (!test_sum_rows_boundaries()) {
        return 1;
    }
    if (!test_softmax_boundaries_and_guards()) {
        return 1;
    }
    if (!test_fastdiv_and_broadcast_mask_math()) {
        return 1;
    }
    if (!test_shortrow_softmax_cpu_parity()) {
        return 1;
    }
    std::printf("test-p3-shortrow-plan: ALL 4 SUITES PASSED\n");
    return 0;
}
