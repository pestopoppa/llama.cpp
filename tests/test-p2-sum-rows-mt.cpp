// [CPU-SUMROWS-MT-AVX512-1 / P2] Travelling unit test for GGML_CPU_SUM_ROWS_MT=1.
// Verifies numerical parity (<= 1e-5 rel / exact F32 reduction accuracy) of the multi-threaded
// AVX-512 ggml_compute_forward_sum_rows_f32 path vs legacy scalar GGML_CPU_SUM_ROWS_MT=0
// across short (ncols=1..16), medium (17..1024), large (8192x8192), single-row,
// contiguous, and non-contiguous (permuted / sliced) 4D shapes on CPU (zero GPU).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct sum_rows_case {
    const char * name;
    std::array<int64_t, 4> ne;
    bool permute;
    bool slice;
    int  nth;
};

static std::vector<float> run_sum_rows(
        const sum_rows_case & tc,
        const std::vector<float> & input,
        const bool mt_enabled,
        std::array<int64_t, 4> & out_ne) {
    setenv("GGML_CPU_SUM_ROWS_MT", mt_enabled ? "1" : "0", 1);

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, tc.nth);

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * a_base = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, tc.ne.data());
    ggml_tensor * a = a_base;
    if (tc.slice) {
        a = ggml_view_4d(
            ctx, a,
            tc.ne[0], tc.ne[1], tc.ne[2] / 2, tc.ne[3] - 1,
            a->nb[1], a->nb[2] * 2, a->nb[3], /*offset=*/a->nb[3]);
    }
    if (tc.permute) {
        a = ggml_permute(ctx, a, 0, 2, 3, 1);
    }

    ggml_tensor * out = ggml_sum_rows(ctx, a);
    for (int d = 0; d < 4; ++d) {
        out_ne[d] = out->ne[d];
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(a_base, input.data(), 0, input.size() * sizeof(float));

    ggml_status st = ggml_backend_graph_compute(be, gf);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL: graph compute failed for %s (mt=%d)\n", tc.name, (int) mt_enabled);
        std::exit(1);
    }

    std::vector<float> res((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return res;
}

static bool verify_case(const sum_rows_case & tc, std::mt19937 & rng) {
    const size_t n_in = (size_t) tc.ne[0] * tc.ne[1] * tc.ne[2] * tc.ne[3];
    std::vector<float> input(n_in);
    // Avoid zero-centered cancellation while keeping negative + positive values
    std::uniform_real_distribution<float> dist(-0.9f, 1.1f);
    for (size_t i = 0; i < n_in; ++i) {
        input[i] = dist(rng);
    }

    std::array<int64_t, 4> out_ne_ref = {};
    std::array<int64_t, 4> out_ne_opt = {};
    const std::vector<float> ref = run_sum_rows(tc, input, /*mt_enabled=*/false, out_ne_ref);
    const std::vector<float> opt = run_sum_rows(tc, input, /*mt_enabled=*/true,  out_ne_opt);

    if (out_ne_ref != out_ne_opt || ref.size() != opt.size()) {
        std::fprintf(stderr, "FAIL: %s output shape mismatch\n", tc.name);
        return false;
    }

    // Also verify legacy MT=0 matches independent F64 scalar sum on contiguous cases
    if (!tc.permute && !tc.slice) {
        const int64_t ncols = tc.ne[0];
        const int64_t nrows = (int64_t) ref.size();
        for (int64_t r = 0; r < std::min<int64_t>(nrows, 1024); ++r) {
            double s = 0.0;
            for (int64_t c = 0; c < ncols; ++c) {
                s += (double) input[(size_t) r * ncols + c];
            }
            const float expected = (float) s;
            if (std::memcmp(&expected, &ref[(size_t) r], sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: %s legacy MT=0 mismatch vs f64 at row %lld: got %.8g expected %.8g\n",
                    tc.name, (long long) r, ref[(size_t) r], expected);
                return false;
            }
        }
    }

    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t worst_idx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(opt[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "FAIL: %s non-finite at idx %zu (ref=%g opt=%g)\n", tc.name, i, ref[i], opt[i]);
            return false;
        }
        const double abs_err = std::fabs((double) opt[i] - (double) ref[i]);
        const double denom   = std::max(1.0, std::fabs((double) ref[i]));
        const double rel_err = abs_err / denom;
        if (rel_err > max_rel) {
            max_rel = rel_err;
            worst_idx = i;
        }
        if (abs_err > max_abs) {
            max_abs = abs_err;
        }
        // Exact F32 parity for ncols <= 2 (single add or copy)
        if (!tc.permute && !tc.slice && tc.ne[0] <= 2) {
            const float exact = (tc.ne[0] == 1)
                ? input[i]
                : (input[2 * i] + input[2 * i + 1]);
            if (std::memcmp(&exact, &opt[i], sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: %s ncols<=2 not exact F32 at idx %zu\n", tc.name, i);
                return false;
            }
        }
    }

    constexpr double kTol = 1e-5;
    if (max_rel > kTol) {
        std::fprintf(stderr,
            "FAIL: %s max_rel=%.3e > %.1e at idx=%zu (ref=%.8g opt=%.8g max_abs=%.3e)\n",
            tc.name, max_rel, kTol, worst_idx, ref[worst_idx], opt[worst_idx], max_abs);
        return false;
    }

    std::printf("PASS: %-34s ne=[%lld,%lld,%lld,%lld] perm=%d slice=%d nth=%d max_rel=%.2e max_abs=%.2e\n",
        tc.name,
        (long long) tc.ne[0], (long long) tc.ne[1], (long long) tc.ne[2], (long long) tc.ne[3],
        (int) tc.permute, (int) tc.slice, tc.nth, max_rel, max_abs);
    return true;
}

} // namespace

int main() {
    std::mt19937 rng(20261201u);

    const std::vector<sum_rows_case> cases = {
        // Single-row edge cases (zero regression, stays 1-task)
        { "single_row_1",          {    1,       1, 1, 1 }, false, false, 8 },
        { "single_row_4",          {    4,       1, 1, 1 }, false, false, 8 },
        { "single_row_15",         {   15,       1, 1, 1 }, false, false, 8 },
        { "single_row_16",         {   16,       1, 1, 1 }, false, false, 8 },
        { "single_row_33",         {   33,       1, 1, 1 }, false, false, 8 },
        { "single_row_8192",       { 8192,       1, 1, 1 }, false, false, 8 },

        // Short contiguous rows (all ncols 1..16 including 16-row ZMM batch + tails)
        { "short_c1_r65",          {    1,      65, 1, 1 }, false, false, 8 },
        { "short_c2_r4097",        {    2,    4097, 1, 1 }, false, false, 8 },
        { "short_c3_r2049",        {    3,    2049, 1, 1 }, false, false, 8 },
        { "short_c4_r15",          {    4,      15, 1, 1 }, false, false, 8 },
        { "short_c4_r16",          {    4,      16, 1, 1 }, false, false, 8 },
        { "short_c4_r17",          {    4,      17, 1, 1 }, false, false, 8 },
        { "short_c4_r65537",       {    4,   65537, 1, 1 }, false, false, 8 },
        { "short_c5_r3003",        {    5,    3003, 1, 1 }, false, false, 8 },
        { "short_c7_r1025",        {    7,    1025, 1, 1 }, false, false, 8 },
        { "short_c8_r16385",       {    8,   16385, 1, 1 }, false, false, 8 },
        { "short_c9_r1027",        {    9,    1027, 1, 1 }, false, false, 8 },
        { "short_c13_r1031",       {   13,    1031, 1, 1 }, false, false, 8 },
        { "short_c15_r1039",       {   15,    1039, 1, 1 }, false, false, 8 },
        { "short_c16_r8193",       {   16,    8193, 1, 1 }, false, false, 8 },
        { "short_c4_1M_rows",      {    4, 1048576, 1, 1 }, false, false, 8 },

        // Medium rows across 1T / 4T / 8T
        { "med_c17_r513_1t",       {   17,     513, 1, 1 }, false, false, 1 },
        { "med_c33_r1024_4t",      {   33,    1024, 1, 1 }, false, false, 4 },
        { "med_c64_r512_8t",       {   64,     512, 1, 1 }, false, false, 8 },
        { "med_c128_r8192_8t",     {  128,    8192, 1, 1 }, false, false, 8 },
        { "med_c255_r257_8t",      {  255,     257, 1, 1 }, false, false, 8 },
        { "med_c1024_r256_8t",     { 1024,     256, 1, 1 }, false, false, 8 },

        // Large smoking-gun shape (8192 x 8192)
        { "large_8192x8192_8t",    { 8192,    8192, 1, 1 }, false, false, 8 },

        // Non-contiguous (permuted / sliced 4D)
        { "noncontig_11x5x6x3_p",  {   11,       5, 6, 3 }, true,  false, 8 },
        { "noncontig_11x5x6x3_s",  {   11,       5, 6, 3 }, false, true,  8 },
        { "noncontig_11x5x6x3_ps", {   11,       5, 6, 3 }, true,  true,  8 },
        { "noncontig_16x5x6x3_ps", {   16,       5, 6, 3 }, true,  true,  8 },
        { "noncontig_128x17x9x3_p",{  128,      17, 9, 3 }, true,  false, 8 },
        { "noncontig_64x129x8x3_ps",{  64,     129, 8, 3 }, true,  true,  8 },
    };

    int passed = 0;
    for (const auto & tc : cases) {
        if (!verify_case(tc, rng)) {
            return 1;
        }
        ++passed;
    }

    std::printf("test-p2-sum-rows-mt: ALL %d/%zu CASES PASSED\n", passed, cases.size());
    return 0;
}
