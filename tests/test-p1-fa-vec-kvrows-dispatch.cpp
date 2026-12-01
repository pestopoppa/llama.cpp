// [FA-MMA-DEQ-D512-1 / P1] Travelling CPU-only unit test for ggml/src/ggml-cuda/fattn-vec-kvrows-plan.h.
// Verifies:
//   1. Same-type compiled non-F16 pairs (Q8_0/Q8_0, Q4_0/Q4_0) on unified KV (np=4, T=1, D=64/128/256)
//      hit GGML_HIP_FA_VEC_KVROWS_INPLACE.
//   2. Mixed K/V pairs (Q8_0/Q4_0, Q4_0/Q8_0, F16/Q8_0, etc.) keep MMA / fallback.
//   3. Non-compiled head widths (D=512, 576, 192, 320, 80, asymmetric D_k!=D_v) and D=64 softcap fall back safely.
//   4. Multi-row slices (T>1), ALiBi bias, F16/F32 KV, AMD BF16, Q4_1/Q5_0/Q5_1 FA_ALL_QUANTS gating,
//      GQA-verify np=1 preference, alignment/stride guards, and GGML_HIP_FA_VEC_KVROWS=0 env toggle.
//   5. Host-side indexed kv_rows attention equivalence vs dense masked unified-KV attention (with -1 padding chunks).
// Runs 100% on CPU (zero GPU calls).

#include "ggml.h"
#include "../ggml/src/ggml-cuda/fattn-vec-kvrows-plan.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return false; \
    } \
} while (0)

static ggml_hip_fa_vec_kvrows_plan_input make_served_27b_np4_case(
        const int64_t D, const ggml_type tk, const ggml_type tv, const int64_t np = 4, const int64_t T = 1) {
    ggml_hip_fa_vec_kvrows_plan_input in;
    in.enabled                 = true;
    in.is_amd                  = true;
    in.fa_all_quants           = false;
    in.has_rows_key            = true;
    in.has_qsa_sparse          = false;
    in.keep_gqa_verify_inplace = false;
    in.n_rows                  = 98304;  // per-sequence live rows (multiple of 256)
    in.n_slices                = np;
    in.D_k                     = D;
    in.D_v                     = D;
    in.n_q_total               = np * T;
    in.n_kv                    = 393216; // 393k unified KV cache
    in.q_ne2                   = 24;
    in.k_ne2                   = 4;
    in.v_ne2                   = 4;
    in.q_ne3                   = 1;
    in.k_ne3                   = 1;
    in.v_ne3                   = 1;
    in.type_k                  = tk;
    in.type_v                  = tv;
    in.has_mask                = true;
    in.mask_type               = GGML_TYPE_F16;
    in.mask_ne0                = in.n_kv;
    in.mask_ne1                = in.n_q_total;
    in.mask_ne2                = 1;
    in.mask_ne3                = 1;
    in.mask_nb0                = 2;
    in.mask_nb1                = (size_t) in.n_kv * 2;
    in.max_bias                = 0.0f;
    in.logit_softcap           = 0.0f;
    in.q_nb0                   = sizeof(float);
    in.q_nb1                   = (size_t) D * sizeof(float) * (size_t) in.q_ne2;
    in.q_nb2                   = (size_t) D * sizeof(float);
    in.k_nb0                   = ggml_type_size(tk);
    in.k_nb2                   = ggml_row_size(tk, D);
    in.k_nb1                   = in.k_nb2 * (size_t) in.k_ne2;
    in.k_data_addr             = 0x10000u;
    in.v_nb0                   = ggml_type_size(tv);
    in.v_nb2                   = ggml_row_size(tv, D);
    in.v_nb1                   = in.v_nb2 * (size_t) in.v_ne2;
    in.v_data_addr             = 0x20000u;
    return in;
}

static bool test_same_type_quantized_hits_vec_kvrows() {
    for (int64_t D : { 64, 128, 256 }) {
        for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
            const auto in = make_served_27b_np4_case(D, t, t, /*np=*/4, /*T=*/1);
            const auto r  = ggml_hip_fa_vec_kvrows_plan(in);
            CHECK(r.route == GGML_HIP_FA_VEC_KVROWS_INPLACE,
                "expected vec_kvrows for D=%lld %s/%s, got fallback (%s)",
                (long long) D, ggml_type_name(t), ggml_type_name(t), r.why_fallback ? r.why_fallback : "-");
        }
    }

    // logit_softcap supported on D=128 and D=256, rejected on D=64
    for (int64_t D : { 128, 256 }) {
        auto in = make_served_27b_np4_case(D, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        in.logit_softcap = 30.0f;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_INPLACE,
            "D=%lld softcap should hit vec_kvrows", (long long) D);
    }
    {
        auto in = make_served_27b_np4_case(64, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        in.logit_softcap = 30.0f;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "D=64 softcap must fall back safely");
    }

    // Q4_1 / Q5_0 / Q5_1 gated by FA_ALL_QUANTS
    for (ggml_type t : { GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1 }) {
        auto in = make_served_27b_np4_case(128, t, t);
        in.fa_all_quants = false;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "%s must fall back without FA_ALL_QUANTS", ggml_type_name(t));
        in.fa_all_quants = true;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_INPLACE,
            "%s should hit vec_kvrows with FA_ALL_QUANTS", ggml_type_name(t));
    }

    // BF16: excluded on AMD, allowed on non-AMD
    {
        auto in = make_served_27b_np4_case(128, GGML_TYPE_BF16, GGML_TYPE_BF16);
        in.is_amd = true;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "BF16 must fall back on AMD");
        in.is_amd = false;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_INPLACE,
            "BF16 should hit vec_kvrows on non-AMD");
    }

    std::printf("PASS: test_same_type_quantized_hits_vec_kvrows\n");
    return true;
}

static bool test_mixed_types_and_non_f16_guards() {
    // Mixed pairs must stay on MMA / fallback
    const std::vector<std::pair<ggml_type, ggml_type>> mixed = {
        { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 },
        { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 },
        { GGML_TYPE_F16,  GGML_TYPE_Q8_0 },
        { GGML_TYPE_Q8_0, GGML_TYPE_F16  },
        { GGML_TYPE_F16,  GGML_TYPE_Q4_0 },
        { GGML_TYPE_BF16, GGML_TYPE_Q8_0 },
    };
    for (auto [tk, tv] : mixed) {
        auto in = make_served_27b_np4_case(256, tk, tv);
        in.fa_all_quants = true; // even with ALL_QUANTS, mixed pairs keep MMA
        const auto r = ggml_hip_fa_vec_kvrows_plan(in);
        CHECK(r.route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "mixed %s/%s must fall back to keep MMA", ggml_type_name(tk), ggml_type_name(tv));
    }

    // F16/F16 and F32/F32 keep their existing paths
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        auto in = make_served_27b_np4_case(256, t, t);
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "%s/%s must keep existing non-vec_kvrows path", ggml_type_name(t), ggml_type_name(t));
    }

    std::printf("PASS: test_mixed_types_and_non_f16_guards\n");
    return true;
}

static bool test_head_dim_and_feature_fallbacks() {
    // Non-compiled head widths (D=512, D=576, D=192, D=320, D=80, D=96, D=112, D=40, D=72)
    for (int64_t D : { 40, 72, 80, 96, 112, 192, 320, 512, 576 }) {
        auto in = make_served_27b_np4_case(D, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "D=%lld must fall back safely", (long long) D);
    }

    // Asymmetric D_k != D_v
    {
        auto in = make_served_27b_np4_case(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        in.D_v = 128;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "asymmetric D_k!=D_v must fall back");
    }

    // Multi-row slices (T > 1: speculative verify / prefill keep MMA or GQA-verify)
    for (int64_t T : { 2, 4, 8, 16, 128 }) {
        auto in = make_served_27b_np4_case(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, /*np=*/4, T);
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "multi-row slice T=%lld must fall back", (long long) T);
    }

    // ALiBi bias
    {
        auto in = make_served_27b_np4_case(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        in.max_bias = 8.0f;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "ALiBi must fall back");
    }

    // Env toggle off
    {
        auto in = make_served_27b_np4_case(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        in.enabled = false;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "enabled=false must fall back");
    }

    // Keep GQA-verify in-place for np=1 D=256 Q8_0
    {
        auto in = make_served_27b_np4_case(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, /*np=*/1, /*T=*/1);
        in.keep_gqa_verify_inplace = true;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK,
            "keep_gqa_verify_inplace=true must keep GQA-verify in-place");
    }

    // Missing rows_key, unaligned n_rows, QSA sparse, non-unified ne3, misaligned K/V address
    {
        auto in = make_served_27b_np4_case(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        in.has_rows_key = false;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK, "no rows_key");

        in = make_served_27b_np4_case(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        in.n_rows = 300; // not multiple of 256
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK, "n_rows mod 256 != 0");

        in = make_served_27b_np4_case(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        in.has_qsa_sparse = true;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK, "qsa sparse");

        in = make_served_27b_np4_case(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        in.k_ne3 = 2;
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK, "k_ne3 != 1");

        in = make_served_27b_np4_case(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        in.k_data_addr = 0x10001u; // misaligned
        CHECK(ggml_hip_fa_vec_kvrows_plan(in).route == GGML_HIP_FA_VEC_KVROWS_FALLBACK, "odd K data addr");
    }

    // Env parsing check
    {
        unsetenv("GGML_HIP_FA_VEC_KVROWS");
        CHECK(ggml_hip_fa_vec_kvrows_env_enabled(), "default GGML_HIP_FA_VEC_KVROWS should be enabled");
        setenv("GGML_HIP_FA_VEC_KVROWS", "0", 1);
        CHECK(!ggml_hip_fa_vec_kvrows_env_enabled(), "GGML_HIP_FA_VEC_KVROWS=0 should disable");
        setenv("GGML_HIP_FA_VEC_KVROWS", "1", 1);
        CHECK(ggml_hip_fa_vec_kvrows_env_enabled(), "GGML_HIP_FA_VEC_KVROWS=1 should enable");
        unsetenv("GGML_HIP_FA_VEC_KVROWS");
    }

    std::printf("PASS: test_head_dim_and_feature_fallbacks\n");
    return true;
}

static bool test_indexed_kvrows_math_equivalence() {
    // Verify that indexed kv_rows reads (with -1 padding & chunk skipping & split-KV combine)
    // produce exact equivalence against dense unified-KV masked FlashAttention across np=4 sequences.
    std::mt19937 rng(20261201u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int D         = 64;
    const int n_kv_full = 1024;
    const int S         = 4;
    const int n_rows    = 512; // multiple of 256, padded with -1 for shorter sequences
    const float scale   = 1.0f / std::sqrt((float) D);

    std::vector<float> Q((size_t) S * D);
    std::vector<float> K((size_t) n_kv_full * D);
    std::vector<float> V((size_t) n_kv_full * D);
    for (float & v : Q) { v = dist(rng); }
    for (float & v : K) { v = dist(rng); }
    for (float & v : V) { v = dist(rng); }

    // Interleaved unified KV cache cells across 4 sequences of unequal lengths (0, 37, 180, 311)
    const int seq_lens[S] = { 0, 37, 180, 311 };
    std::vector<float>   mask((size_t) S * n_kv_full, -INFINITY);
    std::vector<int32_t> kv_rows((size_t) S * n_rows, -1);

    int next_cell = 0;
    for (int s = 0; s < S; ++s) {
        for (int i = 0; i < seq_lens[s]; ++i) {
            const int cell = (next_cell * 7 + s * 13) % n_kv_full;
            next_cell++;
            // Ensure unique cell per sequence by simple linear probe
            int c = cell;
            while (std::isfinite(mask[(size_t) s * n_kv_full + c])) {
                c = (c + 1) % n_kv_full;
            }
            mask[(size_t) s * n_kv_full + c] = 0.0f;
            kv_rows[(size_t) s * n_rows + i] = c;
        }
    }

    for (float softcap : { 0.0f, 30.0f }) {
        double max_abs = 0.0;
        for (int s = 0; s < S; ++s) {
            // Dense reference over all n_kv_full cells
            std::vector<float> scores(n_kv_full);
            float m_ref = -INFINITY;
            for (int k = 0; k < n_kv_full; ++k) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += Q[(size_t) s * D + d] * K[(size_t) k * D + d];
                }
                dot *= scale;
                if (softcap != 0.0f) {
                    dot = softcap * std::tanh(dot / softcap);
                }
                dot += mask[(size_t) s * n_kv_full + k];
                scores[k] = dot;
                m_ref = std::fmax(m_ref, dot);
            }
            std::vector<float> out_ref(D, 0.0f);
            float sum_ref = 0.0f;
            if (std::isfinite(m_ref)) {
                for (int k = 0; k < n_kv_full; ++k) {
                    const float p = std::exp(scores[k] - m_ref);
                    sum_ref += p;
                    for (int d = 0; d < D; ++d) {
                        out_ref[d] += p * V[(size_t) k * D + d];
                    }
                }
                for (int d = 0; d < D; ++d) {
                    out_ref[d] = (sum_ref == 0.0f) ? 0.0f : (out_ref[d] / sum_ref);
                }
            }

            // Indexed kv_rows simulation with 128-key chunks, all-padding chunk skip, and 2-split combine
            const int nsplits = 2;
            const int nthreads = 128;
            float part_max[nsplits];
            float part_sum[nsplits];
            std::vector<float> part_vkq((size_t) nsplits * D, 0.0f);

            for (int sp = 0; sp < nsplits; ++sp) {
                float kq_max = -FLT_MAX / 2.0f;
                float kq_sum = 0.0f;
                for (int k0 = sp * nthreads; k0 < n_rows; k0 += nsplits * nthreads) {
                    bool any_valid = false;
                    for (int t = 0; t < nthreads; ++t) {
                        if (kv_rows[(size_t) s * n_rows + k0 + t] >= 0) {
                            any_valid = true;
                            break;
                        }
                    }
                    if (!any_valid) {
                        continue;
                    }
                    float chunk_s[128];
                    float kq_max_new = kq_max;
                    for (int t = 0; t < nthreads; ++t) {
                        const int32_t kr = kv_rows[(size_t) s * n_rows + k0 + t];
                        float v = -INFINITY;
                        if (kr >= 0) {
                            float dot = 0.0f;
                            for (int d = 0; d < D; ++d) {
                                dot += Q[(size_t) s * D + d] * K[(size_t) kr * D + d];
                            }
                            dot *= (softcap != 0.0f ? (scale / softcap) : scale);
                            if (softcap != 0.0f) {
                                dot = softcap * std::tanh(dot);
                            }
                            v = dot + mask[(size_t) s * n_kv_full + kr];
                        }
                        chunk_s[t] = v;
                        kq_max_new = std::fmax(kq_max_new, v);
                    }
                    const float rescale = std::exp(kq_max - kq_max_new);
                    kq_max = kq_max_new;
                    kq_sum *= rescale;
                    for (int d = 0; d < D; ++d) {
                        part_vkq[(size_t) sp * D + d] *= rescale;
                    }
                    for (int t = 0; t < nthreads; ++t) {
                        const int32_t kr = kv_rows[(size_t) s * n_rows + k0 + t];
                        if (kr < 0) {
                            continue;
                        }
                        const float p = std::exp(chunk_s[t] - kq_max);
                        kq_sum += p;
                        for (int d = 0; d < D; ++d) {
                            part_vkq[(size_t) sp * D + d] += p * V[(size_t) kr * D + d];
                        }
                    }
                }
                part_max[sp] = kq_max;
                part_sum[sp] = kq_sum;
            }

            // Combine splits (mirrors flash_attn_combine_results)
            const float gmax = std::fmax(part_max[0], part_max[1]);
            for (int d = 0; d < D; ++d) {
                float num = 0.0f, den = 0.0f;
                for (int sp = 0; sp < nsplits; ++sp) {
                    const float sc = (part_max[sp] == -INFINITY) ? 0.0f : std::exp(part_max[sp] - gmax);
                    num += sc * part_vkq[(size_t) sp * D + d];
                    den += sc * part_sum[sp];
                }
                const float got = (den == 0.0f) ? 0.0f : (num / den);
                CHECK(std::isfinite(got), "non-finite output for seq=%d softcap=%g", s, softcap);
                max_abs = std::max(max_abs, (double) std::fabs(got - out_ref[d]));
            }
        }
        CHECK(max_abs < 1e-5, "indexed kv_rows math mismatch softcap=%g max_abs=%.3e", softcap, max_abs);
    }

    std::printf("PASS: test_indexed_kvrows_math_equivalence\n");
    return true;
}

} // namespace

int main() {
    if (!test_same_type_quantized_hits_vec_kvrows()) {
        return 1;
    }
    if (!test_mixed_types_and_non_f16_guards()) {
        return 1;
    }
    if (!test_head_dim_and_feature_fallbacks()) {
        return 1;
    }
    if (!test_indexed_kvrows_math_equivalence()) {
        return 1;
    }
    std::printf("test-p1-fa-vec-kvrows-dispatch: ALL 4 SUITES PASSED\n");
    return 0;
}
