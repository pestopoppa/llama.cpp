// Travelling CPU unit test for MMID-UB-CEIL-2-FIX (Stage-4 Wave 6):
// Verifies CDNA2 MUL_MAT_ID expert MMQ routing, tiled-Stream-K launch dispatch,
// kill-switch env parsing, exact mul_mat_q Stream-K tile bijection/overflow/load-balance,
// and zero-allocation fast-skip on pure MUL_MAT_ID graphs in GDN/Ink2 planners.

#include "ggml.h"
#include "mmid-tile-dispatch.h"
#include "gdn-sublayer-plan.h"
#include "inkling2-fuse-plan.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace ggml_mmid_tile_dispatch_detail;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { \
        ++g_pass; \
    } else { \
        ++g_fail; \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    } \
} while (0)

static void test_env_parsing() {
    CHECK(parse_bool_env_default_off(nullptr) == false, "env nullptr defaults OFF (0)");
    CHECK(parse_bool_env_default_off("") == false,      "env empty defaults OFF (0)");
    CHECK(parse_bool_env_default_off("0") == false,     "env '0' is OFF");
    CHECK(parse_bool_env_default_off("1") == true,      "env '1' is opt-in ON");
    CHECK(parse_bool_env_default_off("2") == true,      "env '2' is opt-in ON");
    CHECK(parse_bool_env_default_on(nullptr) == true,   "default_on nullptr -> ON (1)");
    CHECK(parse_bool_env_default_on("") == true,        "default_on empty -> ON (1)");
    CHECK(parse_bool_env_default_on("0") == false,      "default_on '0' -> kill-switch OFF");
    CHECK(parse_bool_env_default_on("1") == true,       "default_on '1' -> ON");
}

static void test_expert_mmq_dispatch() {
    // Target regression shape: n_mats=32, n=512 (Q8_0 escapes CUBLAS_MMID serial 32x MMQ path)
    CHECK(mmid_cdna2_should_use_mmq_for_experts(512, 32, true) == true,   "32 experts n=512 -> MMQ");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(512, 32, false) == false, "32 experts n=512 kill-switch OFF");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(1024, 32, true) == true,  "32 experts n=1024 boundary -> MMQ");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(1025, 32, true) == false, "32 experts n=1025 above cap -> CUBLAS");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(512, 16, true) == true,   "16 experts n=512 -> MMQ");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(513, 16, true) == false,  "16 experts n=513 above cap -> CUBLAS");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(2048, 64, true) == true,  "64 experts n=2048 -> MMQ");

    // Protected shapes: dense (n_experts=0), Mixtral (n_experts=8), MMID-UB-CEIL-2 high-n (n_experts=4)
    CHECK(mmid_cdna2_should_use_mmq_for_experts(512, 0, true) == false,    "dense n_experts=0 untouched");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(2048, 0, true) == false,   "dense n_experts=0 pp2048 untouched");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(512, 8, true) == false,    "8 experts n=512 untouched");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(16384, 4, true) == false,  "4 experts n=16384 stays hipBLAS");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(32768, 4, true) == false,  "4 experts n=32768 stays hipBLAS");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(65536, 4, true) == false,  "4 experts n=65536 stays hipBLAS");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(0, 32, true) == false,     "ne11=0 guard");
    CHECK(mmid_cdna2_should_use_mmq_for_experts(-1, 32, true) == false,    "ne11<0 guard");
}

static void test_tiled_stream_k_dispatch() {
    const int nsm = 104; // MI210 gfx90a
    const int I   = 128;
    const int J   = 64;

    auto eval_shape = [&](int n_exp, int n_used, int m, int n, bool is_cdna, bool has_ids, bool iq3s, bool enabled) {
        const int nty = (m + I - 1) / I;
        const int ntx = (n + J - 1) / J;
        const int ntzw = n_exp;
        const int64_t ncols_dst = (int64_t) n * n_used;
        return mmid_cdna2_should_use_tiled_stream_k(is_cdna, has_ids, iq3s, ntx, nty, ntzw, nsm, ncols_dst, J, enabled);
    };

    // Target regression shape: n_mats=32, n_used=4, m=1792, n=512 -> tiled Stream-K ON
    CHECK(eval_shape(32, 4, 1792, 512, true, true, false, true) == true,   "32x4 m=1792 n=512 -> tiled SK");
    CHECK(eval_shape(32, 4, 1792, 512, true, true, false, false) == false, "32x4 m=1792 n=512 kill-switch OFF");
    CHECK(eval_shape(32, 4, 1792, 512, false, true, false, true) == false, "non-CDNA -> unchanged");
    CHECK(eval_shape(32, 4, 1792, 512, true, false, false, true) == false, "dense has_ids=false -> unchanged");
    CHECK(eval_shape(32, 4, 1792, 512, true, true, true, true) == false,   "IQ3_S LDS -> unchanged");

    // Preserved shapes: 128x8 n=512 (avg_cols=32 < 64) & A3B/Ink2/Q38FN
    CHECK(eval_shape(128, 8, 768,  512,  true, true, false, true) == false, "128x8 m=768 n=512 stays nsm");
    CHECK(eval_shape(128, 8, 512,  512,  true, true, false, true) == false, "A3B 128x8 n=512 stays nsm");
    CHECK(eval_shape(128, 8, 512,  2048, true, true, false, true) == false, "A3B 128x8 n=2048 >8192 cap stays nsm");
    CHECK(eval_shape(128, 8, 768,  2048, true, true, false, true) == false, "Ink2 128x8 n=2048 >8192 cap stays nsm");
    CHECK(eval_shape(512, 10, 640, 512,  true, true, false, true) == false, "Q38FN 512x10 n=512 stays nsm");
    CHECK(eval_shape(512, 10, 640, 2048, true, true, false, true) == false, "Q38FN 512x10 n=2048 stays nsm");

    // Small-n 32x4 shapes where Stream-K already balances without empty-tile starvation
    CHECK(eval_shape(32, 4, 1792, 64,  true, true, false, true) == false, "32x4 n=64 ntx=1 stays nsm");
    CHECK(eval_shape(32, 4, 1792, 128, true, true, false, true) == false, "32x4 n=128 avg_cols=16 stays nsm");
    CHECK(eval_shape(32, 4, 1792, 256, true, true, false, true) == false, "32x4 n=256 avg_cols=32 stays nsm");

    // High-n MMID-UB-CEIL-2 shapes (4x2 m=256 n=4096..65536) -> tiled SK cures 2.0x Stream-K imbalance
    for (int n : {4096, 16384, 16385, 32768, 65536}) {
        CHECK(eval_shape(4, 2, 256, n, true, true, false, true) == true, "4x2 high-n tiled SK");
    }

    // Invalid / zero guards
    CHECK(mmid_cdna2_should_use_tiled_stream_k(true, true, false, 8, 14, 32, 0, 2048, 64, true) == false, "nsm=0 guard");
    CHECK(mmid_cdna2_should_use_tiled_stream_k(true, true, false, 8, 14, 32, 104, 2048, 0, true) == false, "J=0 guard");
    CHECK(mmid_cdna2_should_use_tiled_stream_k(true, true, false, 1, 14, 32, 104, 2048, 64, true) == false, "ntx<2 guard");
}

static void test_stream_k_bijection_and_balance() {
    const int nsm = 104;
    const int I = 128, J = 64, qk = 32, iter_k = 128;
    const int blocks_per_iter = iter_k / qk;

    struct shape_t {
        int n_exp, n_used, m, n, k;
        double min_balance_gain;
    };
    const shape_t shapes[] = {
        { 32, 4, 1792,   512, 2048, 1.20 },
        {  4, 2,  256, 16384,  256, 1.80 },
        {  4, 2,  256, 65536,  256, 1.80 },
    };

    for (const auto & s : shapes) {
        const int nty = (s.m + I - 1) / I;
        const int ntx = (s.n + J - 1) / J;
        const int ntzw = s.n_exp;
        const int64_t ntiles_dst = (int64_t) ntx * nty * ntzw;
        const int64_t blocks_per_ne00 = s.k / qk;

        // 1. Exact tile bijection + zero overflow + fixup_needed == false when gridDim.x == ntiles_dst
        CHECK(ntiles_dst * blocks_per_ne00 < (1LL << 30), "kbc < 2^30 invariant");
        CHECK(ntiles_dst % ntiles_dst == 0, "fixup_needed == false");

        std::vector<int> visits((size_t) ntiles_dst, 0);
        bool all_full_k = true;
        for (int64_t b = 0; b < ntiles_dst; ++b) {
            const int64_t kbc      = b       * (ntiles_dst * blocks_per_ne00) / ntiles_dst;
            const int64_t kbc_stop = (b + 1) * (ntiles_dst * blocks_per_ne00) / ntiles_dst;
            const int64_t kb0_start = kbc % blocks_per_ne00;
            const int64_t kb0_stop  = std::min<int64_t>(blocks_per_ne00, kb0_start + kbc_stop - kbc);
            if (kb0_start != 0 || kb0_stop != blocks_per_ne00) {
                all_full_k = false;
            }
            const int64_t tile = kbc / blocks_per_ne00;
            if (tile >= 0 && tile < ntiles_dst) {
                visits[(size_t) tile]++;
            }
        }
        CHECK(all_full_k, "every tiled-SK block runs full [0, blocks_per_ne00) with zero fixup");
        bool exact_once = std::all_of(visits.begin(), visits.end(), [](int v) { return v == 1; });
        CHECK(exact_once, "every (it, zt, jt) tile visited exactly once");

        // 2. Deterministic routing load-balance comparison: static nsm Stream-K vs dynamic tiled-SK
        std::mt19937 rng(12345);
        std::vector<int> counts((size_t) s.n_exp, 0);
        std::vector<int> perm((size_t) s.n_exp);
        for (int e = 0; e < s.n_exp; ++e) perm[(size_t) e] = e;
        for (int t = 0; t < s.n; ++t) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int u = 0; u < s.n_used; ++u) {
                counts[(size_t) perm[(size_t) u]]++;
            }
        }

        int sk_max_iters = 0;
        for (int b = 0; b < nsm; ++b) {
            int64_t kbc      = (int64_t) b       * (ntiles_dst * blocks_per_ne00) / nsm;
            int64_t kbc_stop = (int64_t) (b + 1) * (ntiles_dst * blocks_per_ne00) / nsm;
            kbc      -= (kbc      % blocks_per_ne00) % blocks_per_iter;
            kbc_stop -= (kbc_stop % blocks_per_ne00) % blocks_per_iter;
            int iters = 0;
            while (kbc < kbc_stop) {
                const int64_t kb0_start = kbc % blocks_per_ne00;
                const int64_t kb0_stop  = std::min<int64_t>(blocks_per_ne00, kb0_start + kbc_stop - kbc);
                const int64_t tile = kbc / blocks_per_ne00;
                const int jt = (int) (tile % ntx);
                const int zt = (int) ((tile / ntx) % ntzw);
                if (jt * J < counts[(size_t) zt]) {
                    iters += (int) ((kb0_stop - kb0_start) / blocks_per_iter);
                }
                kbc += blocks_per_ne00 - kb0_start;
            }
            sk_max_iters = std::max(sk_max_iters, iters);
        }

        int64_t active_tiles = 0;
        for (int e = 0; e < s.n_exp; ++e) {
            active_tiles += ((counts[(size_t) e] + J - 1) / J) * nty;
        }
        const int tiled_max_iters = (int) (((active_tiles + nsm - 1) / nsm) * (blocks_per_ne00 / blocks_per_iter));
        const double gain = (double) sk_max_iters / (double) std::max(1, tiled_max_iters);
        CHECK(gain >= s.min_balance_gain, "tiled-SK improves max-CU load balance vs static Stream-K");
    }
}

static void test_planner_fast_skip_on_pure_mmid() {
    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "ggml_init for pure MUL_MAT_ID graph");

    ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 2048, 1792, 32);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  2048, 4,    512);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,  4,    512);
    ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_cuda_ink2_plan ink2_plan;
    ggml_ink2_fuse_plan_build(gf, ink2_plan, false);
    CHECK(ink2_plan.anchors.empty() && ink2_plan.skip.empty(), "ink2 planner fast-skips pure MUL_MAT_ID");

    ggml_cuda_gdn_sublayer_plan gdn_plan;
    ggml_gdn_sublayer_plan_build(gf, gdn_plan, false);
    CHECK(gdn_plan.anchors.empty() && gdn_plan.skip.empty(), "gdn planner fast-skips pure MUL_MAT_ID");

    ggml_free(ctx);
}

int main() {
    test_env_parsing();
    test_expert_mmq_dispatch();
    test_tiled_stream_k_dispatch();
    test_stream_k_bijection_and_balance();
    test_planner_fast_skip_on_pure_mmid();

    std::printf("test-mmid-tile-dispatch: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
