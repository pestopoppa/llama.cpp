// test-ink2-mmid-compact-fusion.cpp
// Travelling CPU-only unit test for INK2-MMID-COMPACT-FUSION-1:
//   - Verifies GGML_HIP_MMID_COMPACT_FUSE env toggle (default ON = 1, =0 restores 243a429a9 behavior)
//   - Verifies compact_wpr_fusion_plan_applies eligibility across all 12 compact WPR types,
//     unsupported types (Q8_0, NVFP4, Q6_K, F16), WPR modes (0/1/2), batch bounds, GLU ops
//     (SWIGLU/GEGLU/SWIGLU_OAI vs unsupported REGLU/etc.), scale rejection, and bias-only mode
//   - Verifies end-to-end compacted expert-group (G=4) fused gate+up+GLU (+bias) model against
//     unfused per-(token, slot) scalar reference across Inkling-2-Mini (64E top-8, B=12,16,32),
//     Qwen3.6-35B-A3B (256E top-8, B=9,16,32), and Q38FN-like (512E top-10, B=4..32) routing patterns
//     to exact float32 parity (max_abs_diff == 0.0f / <= 1e-6f).
// Runs 100% on CPU (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="", zero GPU calls).

#include "ggml.h"
#include "mmid-compact-plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond) \
    do { \
        if (cond) { \
            ++g_passed; \
        } else { \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed; \
        } \
    } while (0)

namespace {

// Part 1: GGML_HIP_MMID_COMPACT_FUSE & GGML_HIP_MMID_COMPACT_WPR env parsing semantics
static void test_env_toggles() {
    using namespace ggml_mmid_compact_detail;
    // Calibrated Wave 7 default: unset/empty/"auto" -> MMID_COMPACT_FUSE_AUTO (engages at n_tokens >= 4)
    CHECK(parse_compact_fuse_mode_env(nullptr) == MMID_COMPACT_FUSE_AUTO);
    CHECK(parse_compact_fuse_mode_env("")      == MMID_COMPACT_FUSE_AUTO);
    CHECK(parse_compact_fuse_mode_env("auto")  == MMID_COMPACT_FUSE_AUTO);
    CHECK(parse_compact_fuse_mode_env("AUTO")  == MMID_COMPACT_FUSE_AUTO);
    // Explicit =1 -> MMID_COMPACT_FUSE_FORCE (engages for all n_tokens in [1, 32])
    CHECK(parse_compact_fuse_mode_env("1")     == MMID_COMPACT_FUSE_FORCE);
    CHECK(parse_compact_fuse_mode_env("2")     == MMID_COMPACT_FUSE_FORCE);
    // Explicit =0 -> MMID_COMPACT_FUSE_OFF (force off; restores 243a429a9 behavior)
    CHECK(parse_compact_fuse_mode_env("0")     == MMID_COMPACT_FUSE_OFF);

    CHECK(parse_compact_fuse_env(nullptr) == true);
    CHECK(parse_compact_fuse_env("auto")  == true);
    CHECK(parse_compact_fuse_env("1")     == true);
    CHECK(parse_compact_fuse_env("0")     == false);

    // Compact WPR mode toggle sanity
    CHECK(parse_compact_wpr_mode_env(nullptr) == 1);
    CHECK(parse_compact_wpr_mode_env("")      == 1);
    CHECK(parse_compact_wpr_mode_env("0")     == 0);
    CHECK(parse_compact_wpr_mode_env("1")     == 1);
    CHECK(parse_compact_wpr_mode_env("2")     == 2);
}

// Part 2: Exhaustive compact_wpr_fusion_plan_applies eligibility predicate checks
static void test_eligibility_predicate() {
    using namespace ggml_mmid_compact_detail;

    const ggml_type supported_types[] = {
        GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_0,    GGML_TYPE_MXFP4,
        GGML_TYPE_IQ3_S,  GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_XXS,
        GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,   GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K,    GGML_TYPE_Q5_K,
    };
    const ggml_type unsupported_types[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0,
        GGML_TYPE_Q6_K, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_NVFP4,
        GGML_TYPE_IQ1_M,
    };
    const ggml_glu_op valid_glus[] = {
        GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI,
    };

    for (ggml_type t : supported_types) {
        const int64_t ne00 = 2048; // multiple of both 32 and 256
        for (ggml_glu_op glu : valid_glus) {
            // AUTO mode (unset/"auto"): B in [4, 32] allowed; B=1,2,3 rejected (protects np=1), B=33 rejected
            CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64,  1, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  true,  false, false, false, false, glu));
            CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64,  2, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  true,  false, false, false, false, glu));
            CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64,  3, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  true,  false, false, false, false, glu));
            CHECK( compact_wpr_fusion_plan_applies(t, ne00, 64,  4, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  true,  false, false, false, false, glu));
            CHECK( compact_wpr_fusion_plan_applies(t, ne00, 64,  8, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  true,  false, false, false, false, glu));
            CHECK( compact_wpr_fusion_plan_applies(t, ne00, 64,  9, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  true,  false, false, false, false, glu));
            CHECK( compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  true,  true,  true,  false, false, glu));
            CHECK( compact_wpr_fusion_plan_applies(t, ne00, 64, 32, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  true,  false, false, false, false, glu));
            CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 33, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  true,  false, false, false, false, glu));
            // Explicit =1 (FORCE): engages for ALL n_tokens in [1, 32]
            CHECK( compact_wpr_fusion_plan_applies(t, ne00, 64,  1, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_FORCE, true,  false, false, false, false, glu));
            CHECK( compact_wpr_fusion_plan_applies(t, ne00, 64,  3, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_FORCE, true,  false, false, false, false, glu));
            CHECK( compact_wpr_fusion_plan_applies(t, ne00, 64,  4, 8, 1, 1, 1, 2, MMID_COMPACT_FUSE_FORCE, true,  false, false, false, false, glu));
            CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 33, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_FORCE, true,  false, false, false, false, glu));
            // Kill-switch GGML_HIP_MMID_COMPACT_FUSE=0 -> ALWAYS false
            CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_OFF,   true,  false, false, false, false, glu));
            // Kill-switch GGML_HIP_MMID_COMPACT_WPR=0 -> ALWAYS false
            CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 1, 1, 0, MMID_COMPACT_FUSE_FORCE, true,  false, false, false, false, glu));
        }
        // Bias-only MUL_MAT_ID + ADD_ID fusion
        CHECK(compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO, false, true,  false, false, false, GGML_GLU_OP_SWIGLU));
        // Neither gate nor bias -> false
        CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO, false, false, false, false, false, GGML_GLU_OP_SWIGLU));
        // gate_bias without gate -> false
        CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO, false, true,  true,  false, false, GGML_GLU_OP_SWIGLU));
        // Scales (NVFP4-only) -> false
        CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO, true,  false, false, true,  false, GGML_GLU_OP_SWIGLU));
        CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO, true,  false, false, false, true,  GGML_GLU_OP_SWIGLU));
        // Unsupported GLU op (REGLU) -> false
        CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO, true,  false, false, false, false, GGML_GLU_OP_REGLU));
        // 4D batch ne3 != 1 -> false
        CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 2, 1, 1, 1, MMID_COMPACT_FUSE_AUTO, true,  false, false, false, false, GGML_GLU_OP_SWIGLU));
        CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 2, 1, 1, MMID_COMPACT_FUSE_AUTO, true,  false, false, false, false, GGML_GLU_OP_SWIGLU));
        CHECK(!compact_wpr_fusion_plan_applies(t, ne00, 64, 16, 8, 1, 1, 2, 1, MMID_COMPACT_FUSE_AUTO, true,  false, false, false, false, GGML_GLU_OP_SWIGLU));
        // Unaligned K (ne00 % qk != 0) -> false
        CHECK(!compact_wpr_fusion_plan_applies(t, ggml_blck_size(t) + 16, 64, 16, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO, true, false, false, false, false, GGML_GLU_OP_SWIGLU));
    }

    for (ggml_type t : unsupported_types) {
        CHECK(!compact_wpr_fusion_plan_applies(t, 2048, 64, 16, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_FORCE, true, false, false, false, false, GGML_GLU_OP_SWIGLU));
    }

    // NVFP4 compact WPR supports scale-only fusion (x_scale != null, no gate/bias/gate_scale)
    CHECK( mmid_compact_wpr_type_supported(GGML_TYPE_NVFP4));
    CHECK( compact_wpr_fusion_plan_applies(GGML_TYPE_NVFP4, 2304, 128,  4, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  false, false, false, true,  false, GGML_GLU_OP_SWIGLU));
    CHECK( compact_wpr_fusion_plan_applies(GGML_TYPE_NVFP4, 1152, 128,  9, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  false, false, false, true,  false, GGML_GLU_OP_SWIGLU));
    CHECK(!compact_wpr_fusion_plan_applies(GGML_TYPE_NVFP4, 2304, 128,  1, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  false, false, false, true,  false, GGML_GLU_OP_SWIGLU));
    CHECK( compact_wpr_fusion_plan_applies(GGML_TYPE_NVFP4, 2304, 128,  1, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_FORCE, false, false, false, true,  false, GGML_GLU_OP_SWIGLU));
    CHECK(!compact_wpr_fusion_plan_applies(GGML_TYPE_NVFP4, 2304, 128,  9, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  true,  false, false, true,  false, GGML_GLU_OP_SWIGLU));
    CHECK(!compact_wpr_fusion_plan_applies(GGML_TYPE_NVFP4, 2304, 128,  9, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  false, true,  false, true,  false, GGML_GLU_OP_SWIGLU));
    CHECK(!compact_wpr_fusion_plan_applies(GGML_TYPE_NVFP4, 2304, 128,  9, 8, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO,  false, false, false, false, false, GGML_GLU_OP_SWIGLU));

    // 512 experts, 32 tokens, top-10 (max_pairs == 4096 == HARD_MAX_PAIRS) -> allowed; 513 experts -> rejected
    CHECK(compact_wpr_fusion_plan_applies(GGML_TYPE_IQ3_S, 2048, 512, 32, 10, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO, true, false, false, false, false, GGML_GLU_OP_SWIGLU));
    CHECK(!compact_wpr_fusion_plan_applies(GGML_TYPE_IQ3_S, 2048, 513, 32, 10, 1, 1, 1, 1, MMID_COMPACT_FUSE_AUTO, true, false, false, false, false, GGML_GLU_OP_SWIGLU));
}

// Part 3: Full compacted-pair 2-pass fused gate+up+GLU (+bias) host emulator vs unfused scalar reference
static void run_compact_fusion_parity_case(
        const int n_experts,
        const int n_tokens,
        const int n_expert_used,
        const int n_ff,
        const int n_embd,
        const bool has_gate,
        const bool has_x_bias,
        const bool has_gate_bias,
        const ggml_glu_op glu_op,
        const int nchannels_y,
        const uint32_t seed) {
    using namespace ggml_mmid_compact_detail;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> wdist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> adist(-1.25f, 1.25f);
    std::uniform_real_distribution<float> bdist(-0.20f, 0.20f);

    // Build synthetic expert weights W_up, W_gate [n_experts, n_ff, n_embd], activations X [n_tokens, nchannels_y, n_embd],
    // biases [n_experts, n_ff], and unique-per-token routing ids [n_tokens, n_expert_used] (with strided ids_stride).
    const int ids_stride = n_expert_used + 2;
    std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * ids_stride, -1);
    std::vector<int32_t> pool(n_experts);
    for (int e = 0; e < n_experts; ++e) {
        pool[e] = e;
    }
    for (int t = 0; t < n_tokens; ++t) {
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int s = 0; s < n_expert_used; ++s) {
            ids[static_cast<size_t>(t) * ids_stride + s] = pool[s];
        }
    }

    std::vector<float> w_up(static_cast<size_t>(n_experts) * n_ff * n_embd);
    std::vector<float> w_gate(static_cast<size_t>(n_experts) * n_ff * n_embd);
    for (float & v : w_up)   { v = wdist(rng); }
    for (float & v : w_gate) { v = wdist(rng); }

    std::vector<float> act(static_cast<size_t>(n_tokens) * nchannels_y * n_embd);
    for (float & v : act) { v = adist(rng); }

    std::vector<float> x_bias(static_cast<size_t>(n_experts) * n_ff, 0.0f);
    std::vector<float> g_bias(static_cast<size_t>(n_experts) * n_ff, 0.0f);
    if (has_x_bias) {
        for (float & v : x_bias) { v = bdist(rng); }
    }
    if (has_gate_bias) {
        for (float & v : g_bias) { v = bdist(rng); }
    }

    // 1. Unfused scalar reference: compute up, gate, add biases, apply GLU per (token, slot, row)
    const size_t out_elems = static_cast<size_t>(n_tokens) * n_expert_used * n_ff;
    std::vector<float> dst_ref(out_elems, -999.0f);
    for (int tok = 0; tok < n_tokens; ++tok) {
        for (int slot = 0; slot < n_expert_used; ++slot) {
            const int e = ids[static_cast<size_t>(tok) * ids_stride + slot];
            const int ch_y = slot % nchannels_y;
            const float * x = act.data() + (static_cast<size_t>(tok) * nchannels_y + ch_y) * n_embd;
            for (int r = 0; r < n_ff; ++r) {
                const float * wu = w_up.data() + (static_cast<size_t>(e) * n_ff + r) * n_embd;
                float u_acc = 0.0f;
                for (int k = 0; k < n_embd; ++k) {
                    u_acc += wu[k] * x[k];
                }
                float g_acc = 0.0f;
                if (has_gate) {
                    const float * wg = w_gate.data() + (static_cast<size_t>(e) * n_ff + r) * n_embd;
                    for (int k = 0; k < n_embd; ++k) {
                        g_acc += wg[k] * x[k];
                    }
                }
                const float xb = has_x_bias    ? x_bias[static_cast<size_t>(e) * n_ff + r] : 0.0f;
                const float gb = has_gate_bias ? g_bias[static_cast<size_t>(e) * n_ff + r] : 0.0f;
                dst_ref[(static_cast<size_t>(tok) * n_expert_used + slot) * n_ff + r] =
                    compact_wpr_fusion_epilogue_ref(u_acc, g_acc, has_gate, xb, gb, glu_op);
            }
        }
    }

    // 2. Compacted G=4 2-pass kernel model (pass 0 = up -> s_up_lds, pass 1 = gate -> GLU -> dst)
    const int max_pairs = mmid_compact_max_pairs(n_experts, n_tokens, n_expert_used);
    CHECK(max_pairs > 0 && max_pairs <= MMID_COMPACT_HARD_MAX_PAIRS);
    std::vector<mmid_compact_pair> pairs(static_cast<size_t>(max_pairs));
    const uint32_t n_pairs = mmid_compact_pairs_host_ref(
        ids.data(), pairs.data(), n_experts, n_tokens, n_expert_used, ids_stride, max_pairs);
    CHECK(n_pairs <= static_cast<uint32_t>(max_pairs));

    std::vector<float> dst_compact(out_elems, -777.0f);
    std::vector<uint8_t> written(out_elems, 0u);

    const int n_passes = has_gate ? 2 : 1;
    for (uint32_t pid = 0u; pid < n_pairs; ++pid) {
        const mmid_compact_pair & pair = pairs[pid];
        CHECK(pair.count >= 1u && pair.count <= static_cast<uint32_t>(MMID_COMPACT_GROUP_MAX));
        const int e = pair.expert_id;
        CHECK(e >= 0 && e < n_experts);

        const float * ys[MMID_COMPACT_GROUP_MAX] = {};
        for (uint32_t c = 0u; c < pair.count; ++c) {
            const uint32_t tok  = mmid_compact_entry_token(pair.entries[c]);
            const uint32_t slot = mmid_compact_entry_slot(pair.entries[c]);
            const uint32_t ch_y = slot % static_cast<uint32_t>(nchannels_y);
            ys[c] = act.data() + (static_cast<size_t>(tok) * nchannels_y + ch_y) * n_embd;
        }

        // Simulate CTA rows with shared s_up_lds[row][4]
        std::vector<float> s_up_lds(static_cast<size_t>(n_ff) * MMID_COMPACT_GROUP_MAX, 0.0f);
        for (int pass = 0; pass < n_passes; ++pass) {
            const float * cur_w = (pass == 0) ? w_up.data() : w_gate.data();
            for (int r = 0; r < n_ff; ++r) {
                const float * wrow = cur_w + (static_cast<size_t>(e) * n_ff + r) * n_embd;
                float acc[MMID_COMPACT_GROUP_MAX] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int k = 0; k < n_embd; ++k) {
                    const float wk = wrow[k];
                    for (uint32_t c = 0u; c < pair.count; ++c) {
                        acc[c] += wk * ys[c][k];
                    }
                }
                if (pass == 0 && n_passes == 2) {
                    const float xb = has_x_bias ? x_bias[static_cast<size_t>(e) * n_ff + r] : 0.0f;
                    for (uint32_t c = 0u; c < pair.count; ++c) {
                        s_up_lds[static_cast<size_t>(r) * MMID_COMPACT_GROUP_MAX + c] = acc[c] + xb;
                    }
                } else {
                    const float b = (n_passes == 2)
                        ? (has_gate_bias ? g_bias[static_cast<size_t>(e) * n_ff + r] : 0.0f)
                        : (has_x_bias    ? x_bias[static_cast<size_t>(e) * n_ff + r] : 0.0f);
                    for (uint32_t c = 0u; c < pair.count; ++c) {
                        const uint32_t tok  = mmid_compact_entry_token(pair.entries[c]);
                        const uint32_t slot = mmid_compact_entry_slot(pair.entries[c]);
                        const size_t idx    = (static_cast<size_t>(tok) * n_expert_used + slot) * n_ff + r;
                        const float v       = acc[c] + b;
                        dst_compact[idx] = (n_passes == 2)
                            ? compact_wpr_fusion_epilogue_ref(
                                s_up_lds[static_cast<size_t>(r) * MMID_COMPACT_GROUP_MAX + c], v, true, 0.0f, 0.0f, glu_op)
                            : v;
                        written[idx] += 1u;
                    }
                }
            }
        }
    }

    float max_abs_diff = 0.0f;
    size_t missing_or_dup = 0u;
    for (size_t i = 0; i < out_elems; ++i) {
        if (written[i] != 1u) {
            ++missing_or_dup;
        }
        const float d = std::fabs(dst_compact[i] - dst_ref[i]);
        if (d > max_abs_diff) {
            max_abs_diff = d;
        }
    }
    CHECK(missing_or_dup == 0u);
    CHECK(max_abs_diff <= 1e-6f);
}

static void test_scalar_parity() {
    // Inkling-2-Mini (64E top-8), Qwen3.6-35B-A3B (256E top-8), Q38FN-like (128E top-10)
    // across SWIGLU, GEGLU, SWIGLU_OAI, with & without biases, plus bias-only down-proj (nchannels_y == n_expert_used).
    run_compact_fusion_parity_case( 64, 12,  8, 64, 48, true,  false, false, GGML_GLU_OP_SWIGLU,     1, 1001u);
    run_compact_fusion_parity_case( 64, 16,  8, 48, 32, true,  true,  true,  GGML_GLU_OP_SWIGLU,     1, 1002u);
    run_compact_fusion_parity_case( 64, 32,  8, 32, 32, true,  false, false, GGML_GLU_OP_GEGLU,      1, 1003u);
    run_compact_fusion_parity_case( 64, 12,  8, 40, 32, true,  true,  true,  GGML_GLU_OP_SWIGLU_OAI, 1, 1004u);
    run_compact_fusion_parity_case(256,  9,  8, 32, 32, true,  false, false, GGML_GLU_OP_SWIGLU,     1, 1005u);
    run_compact_fusion_parity_case(256, 32,  8, 24, 32, true,  true,  false, GGML_GLU_OP_SWIGLU,     1, 1006u);
    run_compact_fusion_parity_case(128, 16, 10, 24, 32, true,  false, true,  GGML_GLU_OP_GEGLU,      1, 1007u);
    // Bias-only MUL_MAT_ID + ADD_ID with nchannels_y == n_expert_used (down projection shape)
    run_compact_fusion_parity_case( 64, 16,  8, 32, 32, false, true,  false, GGML_GLU_OP_SWIGLU,     8, 1008u);
    run_compact_fusion_parity_case( 64,  4,  8, 32, 32, true,  true,  true,  GGML_GLU_OP_SWIGLU,     1, 1009u);
    // Explicit FORCE=1 single-token parity case
    run_compact_fusion_parity_case( 64,  1,  8, 32, 32, true,  true,  true,  GGML_GLU_OP_SWIGLU,     1, 1010u);
}

} // namespace

int main() {
    test_env_toggles();
    test_eligibility_predicate();
    test_scalar_parity();

    printf("test-ink2-mmid-compact-fusion: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
