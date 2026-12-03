// C27R6-CHAMPION-DEFAULTS-ON travelling CPU unit test (Wave 8).
// Verifies that:
//   1. With clean unset (or empty) env, EVERY promoted bit-exact MI210 GPU (23 + HIP graphs)
//      and E22 CPU (5) champion knob resolves to its exact default-ON value.
//   2. Explicit `=0` override cleanly disables EVERY promoted knob for paired ABBA verification.
//   3. Non-HIP builds keep HIP-only knobs (`GGML_HIP_Q8_MF`, `GGML_HIP_Q8_MF_INPLACE`,
//      `GGML_HIP_VATTN_RF`) disabled by default.
//   4. Regressed / experimental knobs (`LLAMA_DSPARK_BATCH_SLOTS`, `GGML_HIP_TOPK_MOE_STAGE`,
//      `GGML_HIP_I8PC`, `GGML_HIP_GV_LDS_ALIAS`, `LLAMA_LSA_CPU`) remain strictly default-OFF.
//   5. Live compiled CPU runtime getters (`ggml_cpu_get_iq4nl_zmm`, `ggml_backend_cpu_get_iqk_fa`,
//      `llama_lsa_cpu::get_config`) honor clean-unset default-ON and explicit `=0` kill-switch
//      in fresh child processes (CPU-only, zero GPU touches).

#include "ggml-backend.h"
#include "ggml-c27r6-defaults.h"
#include "ggml-cpu.h"
#include "cpy-batch-plan.h"
#include "mmid-compact-plan.h"
#include "mmid-tile-dispatch.h"
#include "llama-dflash-select.h"
#include "llama-lsa-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>

extern "C" bool iqk_q8_0_zmm_enabled(void);

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        ++g_passed;                                                          \
    } else {                                                                 \
        ++g_failed;                                                          \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    }                                                                        \
} while (0)

static void test_gpu_promoted_defaults() {
    // 1. GGML_HIP_Q8_M1_OPT (default 1)
    CHECK( ggml_c27r6_default_hip_q8_m1_opt(nullptr), "GGML_HIP_Q8_M1_OPT unset -> ON");
    CHECK( ggml_c27r6_default_hip_q8_m1_opt(""),      "GGML_HIP_Q8_M1_OPT empty -> ON");
    CHECK( ggml_c27r6_default_hip_q8_m1_opt("1"),     "GGML_HIP_Q8_M1_OPT=1 -> ON");
    CHECK(!ggml_c27r6_default_hip_q8_m1_opt("0"),     "GGML_HIP_Q8_M1_OPT=0 -> OFF");

    // 2. GGML_HIP_Q8_MF (HIP default 6; non-HIP default 0)
    CHECK(ggml_c27r6_default_hip_q8_mf(nullptr, true)  == 6, "GGML_HIP_Q8_MF unset (HIP) -> 6");
    CHECK(ggml_c27r6_default_hip_q8_mf("",      true)  == 6, "GGML_HIP_Q8_MF empty (HIP) -> 6");
    CHECK(ggml_c27r6_default_hip_q8_mf("0",     true)  == 0, "GGML_HIP_Q8_MF=0 -> 0");
    CHECK(ggml_c27r6_default_hip_q8_mf("3",     true)  == 3, "GGML_HIP_Q8_MF=3 -> 3");
    CHECK(ggml_c27r6_default_hip_q8_mf("6",     true)  == 6, "GGML_HIP_Q8_MF=6 -> 6");
    CHECK(ggml_c27r6_default_hip_q8_mf("99",    true)  == 0, "GGML_HIP_Q8_MF invalid -> 0");
    CHECK(ggml_c27r6_default_hip_q8_mf(nullptr, false) == 0, "GGML_HIP_Q8_MF unset (non-HIP) -> 0");

    // 3. GGML_HIP_Q8_M1_BEFORE_MF (default 1 when M1_OPT enabled)
    CHECK( ggml_c27r6_default_hip_q8_m1_before_mf(nullptr, true),  "GGML_HIP_Q8_M1_BEFORE_MF unset -> ON");
    CHECK( ggml_c27r6_default_hip_q8_m1_before_mf("",      true),  "GGML_HIP_Q8_M1_BEFORE_MF empty -> ON");
    CHECK( ggml_c27r6_default_hip_q8_m1_before_mf("1",     true),  "GGML_HIP_Q8_M1_BEFORE_MF=1 -> ON");
    CHECK(!ggml_c27r6_default_hip_q8_m1_before_mf("0",     true),  "GGML_HIP_Q8_M1_BEFORE_MF=0 -> OFF");
    CHECK(!ggml_c27r6_default_hip_q8_m1_before_mf(nullptr, false), "GGML_HIP_Q8_M1_BEFORE_MF w/ M1_OPT=0 -> OFF");

    // 4. GGML_HIP_Q8_MF_INPLACE (HIP default 1 with MF=6; =0 off; =2 any-buffer; non-HIP default 0)
    CHECK(ggml_c27r6_default_hip_q8_mf_inplace(nullptr, 6, true)  == 1, "GGML_HIP_Q8_MF_INPLACE unset (HIP, MF=6) -> 1");
    CHECK(ggml_c27r6_default_hip_q8_mf_inplace("",      6, true)  == 1, "GGML_HIP_Q8_MF_INPLACE empty (HIP, MF=6) -> 1");
    CHECK(ggml_c27r6_default_hip_q8_mf_inplace("0",     6, true)  == 0, "GGML_HIP_Q8_MF_INPLACE=0 -> 0");
    CHECK(ggml_c27r6_default_hip_q8_mf_inplace("2",     6, true)  == 2, "GGML_HIP_Q8_MF_INPLACE=2 -> 2");
    CHECK(ggml_c27r6_default_hip_q8_mf_inplace(nullptr, 0, true)  == 0, "GGML_HIP_Q8_MF_INPLACE w/ MF=0 -> 0");
    CHECK(ggml_c27r6_default_hip_q8_mf_inplace(nullptr, 6, false) == 0, "GGML_HIP_Q8_MF_INPLACE unset (non-HIP) -> 0");

    // 5. GGML_HIP_Q8_MF_DET (default 1)
    CHECK( ggml_c27r6_default_hip_q8_mf_det(nullptr), "GGML_HIP_Q8_MF_DET unset -> ON");
    CHECK( ggml_c27r6_default_hip_q8_mf_det(""),      "GGML_HIP_Q8_MF_DET empty -> ON");
    CHECK( ggml_c27r6_default_hip_q8_mf_det("1"),     "GGML_HIP_Q8_MF_DET=1 -> ON");
    CHECK(!ggml_c27r6_default_hip_q8_mf_det("0"),     "GGML_HIP_Q8_MF_DET=0 -> OFF");

    // 6. GGML_HIP_Q8_SKINNY_DET (default 1)
    CHECK( ggml_c27r6_default_hip_q8_skinny_det(nullptr), "GGML_HIP_Q8_SKINNY_DET unset -> ON");
    CHECK( ggml_c27r6_default_hip_q8_skinny_det(""),      "GGML_HIP_Q8_SKINNY_DET empty -> ON");
    CHECK( ggml_c27r6_default_hip_q8_skinny_det("1"),     "GGML_HIP_Q8_SKINNY_DET=1 -> ON");
    CHECK(!ggml_c27r6_default_hip_q8_skinny_det("0"),     "GGML_HIP_Q8_SKINNY_DET=0 -> OFF");

    // 7. GGML_HIP_Q8IP_NOPACK_GETROWS (default 1)
    CHECK( ggml_c27r6_default_hip_q8ip_nopack_getrows(nullptr), "GGML_HIP_Q8IP_NOPACK_GETROWS unset -> ON");
    CHECK( ggml_c27r6_default_hip_q8ip_nopack_getrows(""),      "GGML_HIP_Q8IP_NOPACK_GETROWS empty -> ON");
    CHECK( ggml_c27r6_default_hip_q8ip_nopack_getrows("1"),     "GGML_HIP_Q8IP_NOPACK_GETROWS=1 -> ON");
    CHECK(!ggml_c27r6_default_hip_q8ip_nopack_getrows("0"),     "GGML_HIP_Q8IP_NOPACK_GETROWS=0 -> OFF");

    // 8. GGML_HIP_LOWQUANT_RPB4 (default 1)
    CHECK( ggml_c27r6_default_hip_lowquant_rpb4(nullptr), "GGML_HIP_LOWQUANT_RPB4 unset -> ON");
    CHECK( ggml_c27r6_default_hip_lowquant_rpb4(""),      "GGML_HIP_LOWQUANT_RPB4 empty -> ON");
    CHECK( ggml_c27r6_default_hip_lowquant_rpb4("1"),     "GGML_HIP_LOWQUANT_RPB4=1 -> ON");
    CHECK(!ggml_c27r6_default_hip_lowquant_rpb4("0"),     "GGML_HIP_LOWQUANT_RPB4=0 -> OFF");

    // 9. GGML_HIP_MMVF_TINY_K (default 1)
    CHECK( ggml_c27r6_default_hip_mmvf_tiny_k(nullptr), "GGML_HIP_MMVF_TINY_K unset -> ON");
    CHECK( ggml_c27r6_default_hip_mmvf_tiny_k(""),      "GGML_HIP_MMVF_TINY_K empty -> ON");
    CHECK( ggml_c27r6_default_hip_mmvf_tiny_k("1"),     "GGML_HIP_MMVF_TINY_K=1 -> ON");
    CHECK(!ggml_c27r6_default_hip_mmvf_tiny_k("0"),     "GGML_HIP_MMVF_TINY_K=0 -> OFF");

    // 10. GGML_HIP_TOPK_CAND (default 1)
    CHECK( ggml_c27r6_default_hip_topk_cand(nullptr), "GGML_HIP_TOPK_CAND unset -> ON");
    CHECK( ggml_c27r6_default_hip_topk_cand(""),      "GGML_HIP_TOPK_CAND empty -> ON");
    CHECK( ggml_c27r6_default_hip_topk_cand("1"),     "GGML_HIP_TOPK_CAND=1 -> ON");
    CHECK(!ggml_c27r6_default_hip_topk_cand("0"),     "GGML_HIP_TOPK_CAND=0 -> OFF");

    // 11. GGML_HIP_VATTN_RF (HIP default 7; non-HIP default 0)
    CHECK(ggml_c27r6_default_hip_vattn_rf(nullptr, true)  == 7, "GGML_HIP_VATTN_RF unset (HIP) -> 7");
    CHECK(ggml_c27r6_default_hip_vattn_rf("",      true)  == 7, "GGML_HIP_VATTN_RF empty (HIP) -> 7");
    CHECK(ggml_c27r6_default_hip_vattn_rf("7",     true)  == 7, "GGML_HIP_VATTN_RF=7 -> 7");
    CHECK(ggml_c27r6_default_hip_vattn_rf("0",     true)  == 0, "GGML_HIP_VATTN_RF=0 -> 0");
    CHECK(ggml_c27r6_default_hip_vattn_rf(nullptr, false) == 0, "GGML_HIP_VATTN_RF unset (non-HIP) -> 0");

    // 12. GGML_CUDA_AK_ADD_RMS_NORM (default 1)
    CHECK( ggml_c27r6_default_cuda_ak_add_rms_norm(nullptr), "GGML_CUDA_AK_ADD_RMS_NORM unset -> ON");
    CHECK( ggml_c27r6_default_cuda_ak_add_rms_norm(""),      "GGML_CUDA_AK_ADD_RMS_NORM empty -> ON");
    CHECK( ggml_c27r6_default_cuda_ak_add_rms_norm("1"),     "GGML_CUDA_AK_ADD_RMS_NORM=1 -> ON");
    CHECK(!ggml_c27r6_default_cuda_ak_add_rms_norm("0"),     "GGML_CUDA_AK_ADD_RMS_NORM=0 -> OFF");

    // 13. GGML_CUDA_AK_CPY_BATCH (default 1, also via cpy-batch-plan.h)
    CHECK( ggml_ak_cpy_batch_detail::parse_enabled_env(nullptr), "GGML_CUDA_AK_CPY_BATCH unset -> ON");
    CHECK( ggml_ak_cpy_batch_detail::parse_enabled_env(""),      "GGML_CUDA_AK_CPY_BATCH empty -> ON");
    CHECK( ggml_ak_cpy_batch_detail::parse_enabled_env("1"),     "GGML_CUDA_AK_CPY_BATCH=1 -> ON");
    CHECK(!ggml_ak_cpy_batch_detail::parse_enabled_env("0"),     "GGML_CUDA_AK_CPY_BATCH=0 -> OFF");

    // 14-17. GGML_CUDA_AK_TF2_G2 / G3 / G5 / G6 (default 1; unused groups remain OFF)
    const int tf2_groups[4] = { 2, 3, 5, 6 };
    for (int g : tf2_groups) {
        CHECK( ggml_c27r6_default_cuda_ak_tf2_group(g, nullptr), "GGML_CUDA_AK_TF2_G* unset -> ON");
        CHECK( ggml_c27r6_default_cuda_ak_tf2_group(g, ""),      "GGML_CUDA_AK_TF2_G* empty -> ON");
        CHECK( ggml_c27r6_default_cuda_ak_tf2_group(g, "1"),     "GGML_CUDA_AK_TF2_G*=1 -> ON");
        CHECK(!ggml_c27r6_default_cuda_ak_tf2_group(g, "0"),     "GGML_CUDA_AK_TF2_G*=0 -> OFF");
    }
    CHECK(!ggml_c27r6_default_cuda_ak_tf2_group(0, "1"), "GGML_CUDA_AK_TF2 unused G0 -> OFF");
    CHECK(!ggml_c27r6_default_cuda_ak_tf2_group(4, "1"), "GGML_CUDA_AK_TF2 unused G4 -> OFF");

    // 18. GGML_CUDA_AK_CONCAT_FLAT (default 1)
    CHECK( ggml_c27r6_default_cuda_ak_concat_flat(nullptr), "GGML_CUDA_AK_CONCAT_FLAT unset -> ON");
    CHECK( ggml_c27r6_default_cuda_ak_concat_flat(""),      "GGML_CUDA_AK_CONCAT_FLAT empty -> ON");
    CHECK( ggml_c27r6_default_cuda_ak_concat_flat("1"),     "GGML_CUDA_AK_CONCAT_FLAT=1 -> ON");
    CHECK(!ggml_c27r6_default_cuda_ak_concat_flat("0"),     "GGML_CUDA_AK_CONCAT_FLAT=0 -> OFF");

    // 19. GGML_CUDA_INK2_FUSE (default 1)
    CHECK( ggml_c27r6_default_cuda_ink2_fuse(nullptr), "GGML_CUDA_INK2_FUSE unset -> ON");
    CHECK( ggml_c27r6_default_cuda_ink2_fuse(""),      "GGML_CUDA_INK2_FUSE empty -> ON");
    CHECK( ggml_c27r6_default_cuda_ink2_fuse("1"),     "GGML_CUDA_INK2_FUSE=1 -> ON");
    CHECK(!ggml_c27r6_default_cuda_ink2_fuse("0"),     "GGML_CUDA_INK2_FUSE=0 -> OFF");

    // 20. GGML_HIP_MMID_COMPACT_WPR (default 1, also via mmid-compact-plan.h)
    CHECK(ggml_mmid_compact_detail::parse_compact_wpr_mode_env(nullptr) == 1, "GGML_HIP_MMID_COMPACT_WPR unset -> 1");
    CHECK(ggml_mmid_compact_detail::parse_compact_wpr_mode_env("")      == 1, "GGML_HIP_MMID_COMPACT_WPR empty -> 1");
    CHECK(ggml_mmid_compact_detail::parse_compact_wpr_mode_env("1")     == 1, "GGML_HIP_MMID_COMPACT_WPR=1 -> 1");
    CHECK(ggml_mmid_compact_detail::parse_compact_wpr_mode_env("2")     == 2, "GGML_HIP_MMID_COMPACT_WPR=2 -> 2");
    CHECK(ggml_mmid_compact_detail::parse_compact_wpr_mode_env("0")     == 0, "GGML_HIP_MMID_COMPACT_WPR=0 -> 0");

    // 21. LLAMA_QKV_CONCAT (default 1)
    CHECK( ggml_c27r6_default_llama_qkv_concat(nullptr), "LLAMA_QKV_CONCAT unset -> ON");
    CHECK( ggml_c27r6_default_llama_qkv_concat(""),      "LLAMA_QKV_CONCAT empty -> ON");
    CHECK( ggml_c27r6_default_llama_qkv_concat("1"),     "LLAMA_QKV_CONCAT=1 -> ON");
    CHECK(!ggml_c27r6_default_llama_qkv_concat("0"),     "LLAMA_QKV_CONCAT=0 -> OFF");

    // 22. LLAMA_AK_DF2_CONV (default 1)
    CHECK( ggml_c27r6_default_llama_ak_df2_conv(nullptr), "LLAMA_AK_DF2_CONV unset -> ON");
    CHECK( ggml_c27r6_default_llama_ak_df2_conv(""),      "LLAMA_AK_DF2_CONV empty -> ON");
    CHECK( ggml_c27r6_default_llama_ak_df2_conv("1"),     "LLAMA_AK_DF2_CONV=1 -> ON");
    CHECK(!ggml_c27r6_default_llama_ak_df2_conv("0"),     "LLAMA_AK_DF2_CONV=0 -> OFF");

    // 23. LLAMA_DFLASH_DEV_INJECT (default AUTO -> ON for GPU-resident DFlash2; =0 -> OFF)
    const auto inj_unset = llama_dflash_parse_dev_inject_env(nullptr);
    const auto inj_empty = llama_dflash_parse_dev_inject_env("");
    const auto inj_zero  = llama_dflash_parse_dev_inject_env("0");
    const auto inj_one   = llama_dflash_parse_dev_inject_env("1");
    CHECK(inj_unset == LLAMA_DFLASH_DEV_INJECT_AUTO,  "LLAMA_DFLASH_DEV_INJECT unset -> AUTO");
    CHECK(inj_empty == LLAMA_DFLASH_DEV_INJECT_AUTO,  "LLAMA_DFLASH_DEV_INJECT empty -> AUTO");
    CHECK(inj_zero  == LLAMA_DFLASH_DEV_INJECT_OFF,   "LLAMA_DFLASH_DEV_INJECT=0 -> OFF");
    CHECK(inj_one   == LLAMA_DFLASH_DEV_INJECT_FORCE, "LLAMA_DFLASH_DEV_INJECT=1 -> FORCE");
    CHECK( llama_dflash_should_dev_inject(inj_unset, true, true,  true, false, false, false, 4), "DFLASH_DEV_INJECT unset+GPU -> ON");
    CHECK(!llama_dflash_should_dev_inject(inj_zero,  true, true,  true, false, false, false, 4), "DFLASH_DEV_INJECT=0+GPU -> OFF");
    CHECK(!llama_dflash_should_dev_inject(inj_unset, true, false, true, false, false, false, 4), "DFLASH_DEV_INJECT unset+CPU -> OFF");

    // 24. GGML_HIP_GRAPHS / GGML_CUDA_GRAPHS (default ON; =0 or GGML_CUDA_DISABLE_GRAPHS disables)
    CHECK( ggml_c27r6_default_hip_graphs_enabled(nullptr, nullptr, nullptr), "HIP/CUDA graphs unset -> ON");
    CHECK( ggml_c27r6_default_hip_graphs_enabled(nullptr, "1",     nullptr), "GGML_HIP_GRAPHS=1 -> ON");
    CHECK( ggml_c27r6_default_hip_graphs_enabled(nullptr, nullptr, "1"),     "GGML_CUDA_GRAPHS=1 -> ON");
    CHECK(!ggml_c27r6_default_hip_graphs_enabled(nullptr, "0",     nullptr), "GGML_HIP_GRAPHS=0 -> OFF");
    CHECK(!ggml_c27r6_default_hip_graphs_enabled(nullptr, nullptr, "0"),     "GGML_CUDA_GRAPHS=0 -> OFF");
    CHECK(!ggml_c27r6_default_hip_graphs_enabled("1",     nullptr, nullptr), "GGML_CUDA_DISABLE_GRAPHS=1 -> OFF");
}

static void test_cpu_promoted_defaults() {
    // 1. GGML_CPU_IQ4NL_ZMM (default 1)
    CHECK(ggml_c27r6_default_cpu_iq4nl_zmm(nullptr) == 1, "GGML_CPU_IQ4NL_ZMM unset -> 1");
    CHECK(ggml_c27r6_default_cpu_iq4nl_zmm("")      == 1, "GGML_CPU_IQ4NL_ZMM empty -> 1");
    CHECK(ggml_c27r6_default_cpu_iq4nl_zmm("1")     == 1, "GGML_CPU_IQ4NL_ZMM=1 -> 1");
    CHECK(ggml_c27r6_default_cpu_iq4nl_zmm("0")     == 0, "GGML_CPU_IQ4NL_ZMM=0 -> 0");

    // 2. GGML_IQK_Q8_0_ZMM (default 1)
    CHECK( ggml_c27r6_default_iqk_q8_0_zmm(nullptr), "GGML_IQK_Q8_0_ZMM unset -> ON");
    CHECK( ggml_c27r6_default_iqk_q8_0_zmm(""),      "GGML_IQK_Q8_0_ZMM empty -> ON");
    CHECK( ggml_c27r6_default_iqk_q8_0_zmm("1"),     "GGML_IQK_Q8_0_ZMM=1 -> ON");
    CHECK(!ggml_c27r6_default_iqk_q8_0_zmm("0"),     "GGML_IQK_Q8_0_ZMM=0 -> OFF");

    // 3. GGML_IQK_SLAB_WEIGHTED_ALL (default 1)
    CHECK( ggml_c27r6_default_iqk_slab_weighted_all(nullptr), "GGML_IQK_SLAB_WEIGHTED_ALL unset -> ON");
    CHECK( ggml_c27r6_default_iqk_slab_weighted_all(""),      "GGML_IQK_SLAB_WEIGHTED_ALL empty -> ON");
    CHECK( ggml_c27r6_default_iqk_slab_weighted_all("1"),     "GGML_IQK_SLAB_WEIGHTED_ALL=1 -> ON");
    CHECK(!ggml_c27r6_default_iqk_slab_weighted_all("0"),     "GGML_IQK_SLAB_WEIGHTED_ALL=0 -> OFF");

    // 4. GGML_MOE_WSUM_FOLD (default 1; honors alias GGML_CPU_MOE_WSUM_FOLD)
    CHECK( ggml_c27r6_default_moe_wsum_fold(nullptr, nullptr), "GGML_MOE_WSUM_FOLD unset -> ON");
    CHECK( ggml_c27r6_default_moe_wsum_fold("",      ""),      "GGML_MOE_WSUM_FOLD empty -> ON");
    CHECK( ggml_c27r6_default_moe_wsum_fold("1",     nullptr), "GGML_MOE_WSUM_FOLD=1 -> ON");
    CHECK(!ggml_c27r6_default_moe_wsum_fold("0",     nullptr), "GGML_MOE_WSUM_FOLD=0 -> OFF");
    CHECK(!ggml_c27r6_default_moe_wsum_fold(nullptr, "0"),     "GGML_CPU_MOE_WSUM_FOLD=0 -> OFF");
    CHECK( ggml_c27r6_default_moe_wsum_fold("1",     "0"),     "GGML_MOE_WSUM_FOLD=1 overrides alias=0");

    // 5. GGML_IQK_FA (default 1; =0 kill-switch)
    CHECK( ggml_c27r6_default_iqk_fa(nullptr), "GGML_IQK_FA unset -> ON");
    CHECK( ggml_c27r6_default_iqk_fa(""),      "GGML_IQK_FA empty -> ON");
    CHECK( ggml_c27r6_default_iqk_fa("1"),     "GGML_IQK_FA=1 -> ON");
    CHECK(!ggml_c27r6_default_iqk_fa("0"),     "GGML_IQK_FA=0 -> OFF");
    CHECK( ggml_c27r6_default_cpu_hc_fuse(nullptr), "GGML_CPU_HC_FUSE unset -> ON");
    CHECK( ggml_c27r6_default_cpu_hc_fuse(""),      "GGML_CPU_HC_FUSE empty -> ON");
    CHECK(!ggml_c27r6_default_cpu_hc_fuse("0"),     "GGML_CPU_HC_FUSE=0 -> OFF");
    CHECK( ggml_c27r6_default_llama_kv_prev_fast(nullptr), "LLAMA_KV_PREV_FAST unset -> ON");
    CHECK( ggml_c27r6_default_llama_kv_prev_fast(""),      "LLAMA_KV_PREV_FAST empty -> ON");
    CHECK(!ggml_c27r6_default_llama_kv_prev_fast("0"),     "LLAMA_KV_PREV_FAST=0 -> OFF");
    CHECK( ggml_c27r6_default_conv_state_fwd(nullptr), "GGML_CONV_STATE_FWD unset -> ON");
    CHECK( ggml_c27r6_default_conv_state_fwd(""),      "GGML_CONV_STATE_FWD empty -> ON");
    CHECK( ggml_c27r6_default_conv_state_fwd("1"),     "GGML_CONV_STATE_FWD=1 -> ON");
    CHECK(!ggml_c27r6_default_conv_state_fwd("0"),     "GGML_CONV_STATE_FWD=0 -> OFF");
    CHECK( ggml_c27r6_default_router_bf16(nullptr),    "GGML_ROUTER_BF16 unset -> ON");
    CHECK( ggml_c27r6_default_router_bf16(""),         "GGML_ROUTER_BF16 empty -> ON");
    CHECK( ggml_c27r6_default_router_bf16("1"),        "GGML_ROUTER_BF16=1 -> ON");
    CHECK(!ggml_c27r6_default_router_bf16("0"),        "GGML_ROUTER_BF16=0 -> OFF");
    CHECK( ggml_c27r6_default_llama_qsa_idxk_cache(nullptr), "LLAMA_QSA_IDXK_CACHE unset -> ON");
    CHECK( ggml_c27r6_default_llama_qsa_idxk_cache(""),      "LLAMA_QSA_IDXK_CACHE empty -> ON");
    CHECK(!ggml_c27r6_default_llama_qsa_idxk_cache("0"),     "LLAMA_QSA_IDXK_CACHE=0 -> OFF");
}

static void test_must_stay_default_off_and_wave6() {
    // Regressed / experimental knobs MUST remain default-OFF
    CHECK(!ggml_c27r6_default_hip_topk_moe_stage(nullptr), "GGML_HIP_TOPK_MOE_STAGE unset -> OFF");
    CHECK(!ggml_c27r6_default_hip_topk_moe_stage(""),      "GGML_HIP_TOPK_MOE_STAGE empty -> OFF");
    CHECK(!ggml_c27r6_default_hip_topk_moe_stage("0"),     "GGML_HIP_TOPK_MOE_STAGE=0 -> OFF");
    CHECK( ggml_c27r6_default_hip_topk_moe_stage("1"),     "GGML_HIP_TOPK_MOE_STAGE=1 -> opt-in ON");

    CHECK(!ggml_c27r6_default_hip_i8pc(nullptr), "GGML_HIP_I8PC unset -> OFF");
    CHECK(!ggml_c27r6_default_hip_i8pc(""),      "GGML_HIP_I8PC empty -> OFF");
    CHECK(!ggml_c27r6_default_hip_i8pc("0"),     "GGML_HIP_I8PC=0 -> OFF");
    CHECK( ggml_c27r6_default_hip_i8pc("1"),     "GGML_HIP_I8PC=1 -> opt-in ON");

    CHECK(!ggml_c27r6_default_hip_gv_lds_alias(nullptr), "GGML_HIP_GV_LDS_ALIAS unset -> OFF");
    CHECK(!ggml_c27r6_default_hip_gv_lds_alias(""),      "GGML_HIP_GV_LDS_ALIAS empty -> OFF");
    CHECK(!ggml_c27r6_default_hip_gv_lds_alias("0"),     "GGML_HIP_GV_LDS_ALIAS=0 -> OFF");
    CHECK( ggml_c27r6_default_hip_gv_lds_alias("1"),     "GGML_HIP_GV_LDS_ALIAS=1 -> opt-in ON");

    CHECK(ggml_c27r6_default_llama_dspark_batch_slots(nullptr) == 0, "LLAMA_DSPARK_BATCH_SLOTS unset -> 0 (OFF)");
    CHECK(ggml_c27r6_default_llama_dspark_batch_slots("")      == 0, "LLAMA_DSPARK_BATCH_SLOTS empty -> 0 (OFF)");
    CHECK(ggml_c27r6_default_llama_dspark_batch_slots("0")     == 0, "LLAMA_DSPARK_BATCH_SLOTS=0 -> 0 (OFF)");
    CHECK(ggml_c27r6_default_llama_dspark_batch_slots("1")     == 1, "LLAMA_DSPARK_BATCH_SLOTS=1 -> 1 (opt-in)");
    CHECK(ggml_c27r6_default_llama_dspark_batch_slots("2")     == 2, "LLAMA_DSPARK_BATCH_SLOTS=2 -> 2 (opt-in)");

    // Wave 6 / Wave 31B MMID defaults:
    // - GGML_HIP_MMID_TILED_SK stays OFF (empty-WG regression on 32x4 n=512)
    // - GGML_HIP_MMID_EXPERT_MMQ promoted to default ON (2.95x on 32x4 q8_0 n=256, 2.22x on n=512 vs C21)
    CHECK(!ggml_mmid_tile_dispatch_detail::parse_bool_env_default_off(nullptr), "MMID_TILED_SK unset -> OFF (0)");
    CHECK(!ggml_mmid_tile_dispatch_detail::parse_bool_env_default_off(""),      "MMID_TILED_SK empty -> OFF (0)");
    CHECK(!ggml_mmid_tile_dispatch_detail::parse_bool_env_default_off("0"),     "MMID_TILED_SK=0 -> OFF");
    CHECK( ggml_mmid_tile_dispatch_detail::parse_bool_env_default_off("1"),     "MMID_TILED_SK=1 -> opt-in ON");
    CHECK( ggml_mmid_tile_dispatch_detail::parse_bool_env_default_on(nullptr),  "MMID_EXPERT_MMQ unset -> ON (1)");
    CHECK( ggml_mmid_tile_dispatch_detail::parse_bool_env_default_on(""),       "MMID_EXPERT_MMQ empty -> ON (1)");
    CHECK(!ggml_mmid_tile_dispatch_detail::parse_bool_env_default_on("0"),      "MMID_EXPERT_MMQ=0 -> kill-switch OFF");
    CHECK( ggml_mmid_tile_dispatch_detail::parse_bool_env_default_on("1"),      "MMID_EXPERT_MMQ=1 -> ON");

    // Freshness marker non-empty
    CHECK(std::strcmp(GGML_C27R6_WAVE8_CHAMPION_DEFAULTS_MARKER,
                      "c27r6-wave8: C27R6-CHAMPION-DEFAULTS-ON") == 0,
          "Wave 8 freshness marker exact string");
}

static int run_child_live_check(const char * mode) {
    // Keep strictly CPU-only inside child processes
    setenv("HIP_VISIBLE_DEVICES", "", 1);
    setenv("ROCR_VISIBLE_DEVICES", "", 1);

    const bool expect_on = std::strcmp(mode, "clean") == 0;

    // 1. Live GGML_CPU_IQ4NL_ZMM getter
    ggml_cpu_set_iq4nl_zmm(-1);
    const int iq4nl = ggml_cpu_get_iq4nl_zmm();
    CHECK(iq4nl == (expect_on ? 1 : 0),
          expect_on ? "live ggml_cpu_get_iq4nl_zmm() clean unset -> 1"
                    : "live ggml_cpu_get_iq4nl_zmm() with =0 -> 0");

    // 1b. Live GGML_IQK_Q8_0_ZMM getter (default ON on AVX-512 VNNI host, =0 kill-switch -> false)
#if defined(__AVX512VNNI__)
    CHECK(iqk_q8_0_zmm_enabled() == expect_on,
          expect_on ? "live iqk_q8_0_zmm_enabled() clean unset -> true"
                    : "live iqk_q8_0_zmm_enabled() with =0 -> false");
#else
    if (!expect_on) {
        CHECK(!iqk_q8_0_zmm_enabled(), "live iqk_q8_0_zmm_enabled() with =0 -> false");
    }
#endif

    // 2. Live GGML_IQK_FA getter via CPU backend registry (if compiled with -DGGML_IQK_FLASH_ATTENTION=ON)
    ggml_backend_reg_t cpu_reg = ggml_backend_cpu_reg();
    auto * get_iqk_fa = (ggml_backend_cpu_get_iqk_fa_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_get_iqk_fa");
    auto * set_iqk_fa = (ggml_backend_cpu_set_iqk_fa_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_iqk_fa");
    if (get_iqk_fa != nullptr && set_iqk_fa != nullptr) {
        CHECK(get_iqk_fa() == expect_on,
              expect_on ? "live ggml_backend_cpu_get_iqk_fa() clean unset -> true"
                        : "live ggml_backend_cpu_get_iqk_fa() with GGML_IQK_FA=0 -> false");
        // Verify argv override (set_iqk_fa) takes precedence over env
        set_iqk_fa(!expect_on);
        CHECK(get_iqk_fa() == !expect_on, "live ggml_backend_cpu_set_iqk_fa() overrides env");
        set_iqk_fa(expect_on);
        CHECK(get_iqk_fa() == expect_on, "live ggml_backend_cpu_set_iqk_fa() restores state");
    }

    // 3. Live LLAMA_LSA_CPU and Wave 6/31B MMID flags in clean env
    if (expect_on) {
        CHECK(!llama_lsa_cpu::get_config().enabled, "live llama_lsa_cpu::get_config().enabled clean unset -> false");
        CHECK(!ggml_mmid_tile_dispatch_detail::mmid_cdna2_tiled_sk_enabled(),   "live GGML_HIP_MMID_TILED_SK clean unset -> 0");
        CHECK( ggml_mmid_tile_dispatch_detail::mmid_cdna2_expert_mmq_enabled(), "live GGML_HIP_MMID_EXPERT_MMQ clean unset -> 1");
    } else {
        CHECK(!ggml_mmid_tile_dispatch_detail::mmid_cdna2_expert_mmq_enabled(), "live GGML_HIP_MMID_EXPERT_MMQ with =0 -> 0");
    }

    return g_failed == 0 ? 0 : 1;
}

static bool spawn_self_child(const char * self_exe, const char * mode) {
    pid_t pid = fork();
    if (pid < 0) {
        return false;
    }
    if (pid == 0) {
        // Clear all relevant env vars first
        static const char * const vars[] = {
            "GGML_CPU_IQ4NL_ZMM",
            "GGML_IQK_Q8_0_ZMM",
            "GGML_IQK_SLAB_WEIGHTED_ALL",
            "GGML_MOE_WSUM_FOLD",
            "GGML_CPU_MOE_WSUM_FOLD",
            "GGML_IQK_FA",
            "LLAMA_LSA_CPU",
            "LLAMA_LSA_CPU_MAP",
            "LLAMA_DSPARK_BATCH_SLOTS",
            "LLAMA_QKV_CONCAT",
            "LLAMA_AK_DF2_CONV",
            "LLAMA_DFLASH_DEV_INJECT",
            "GGML_HIP_Q8_M1_OPT",
            "GGML_HIP_Q8_MF",
            "GGML_HIP_Q8_M1_BEFORE_MF",
            "GGML_HIP_Q8_MF_INPLACE",
            "GGML_HIP_Q8_MF_DET",
            "GGML_HIP_Q8_SKINNY_DET",
            "GGML_HIP_Q8IP_NOPACK_GETROWS",
            "GGML_HIP_LOWQUANT_RPB4",
            "GGML_HIP_MMVF_TINY_K",
            "GGML_HIP_TOPK_CAND",
            "GGML_HIP_VATTN_RF",
            "GGML_CUDA_AK_ADD_RMS_NORM",
            "GGML_CUDA_AK_CPY_BATCH",
            "GGML_CUDA_AK_TF2_G2",
            "GGML_CUDA_AK_TF2_G3",
            "GGML_CUDA_AK_TF2_G5",
            "GGML_CUDA_AK_TF2_G6",
            "GGML_CUDA_AK_CONCAT_FLAT",
            "GGML_CUDA_INK2_FUSE",
            "GGML_HIP_MMID_COMPACT_WPR",
            "GGML_HIP_MMID_TILED_SK",
            "GGML_HIP_MMID_EXPERT_MMQ",
            "GGML_HIP_TOPK_MOE_STAGE",
            "GGML_HIP_I8PC",
            "GGML_HIP_GV_LDS_ALIAS",
            "GGML_HIP_GRAPHS",
            "GGML_CUDA_GRAPHS",
            "GGML_CUDA_DISABLE_GRAPHS",
        };
        for (const char * v : vars) {
            unsetenv(v);
        }
        if (std::strcmp(mode, "zero") == 0) {
            setenv("GGML_CPU_IQ4NL_ZMM", "0", 1);
            setenv("GGML_IQK_Q8_0_ZMM", "0", 1);
            setenv("GGML_IQK_SLAB_WEIGHTED_ALL", "0", 1);
            setenv("GGML_HIP_MMID_EXPERT_MMQ", "0", 1);
            setenv("GGML_MOE_WSUM_FOLD", "0", 1);
            setenv("GGML_IQK_FA", "0", 1);
        }
        setenv("HIP_VISIBLE_DEVICES", "", 1);
        setenv("ROCR_VISIBLE_DEVICES", "", 1);
        char arg0[512];
        char arg1[32];
        char arg2[32];
        std::snprintf(arg0, sizeof(arg0), "%s", self_exe);
        std::snprintf(arg1, sizeof(arg1), "--child");
        std::snprintf(arg2, sizeof(arg2), "%s", mode);
        char * argv_c[] = { arg0, arg1, arg2, nullptr };
        execv(self_exe, argv_c);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--child") == 0) {
        return run_child_live_check(argv[2]);
    }

    test_gpu_promoted_defaults();
    test_cpu_promoted_defaults();
    test_must_stay_default_off_and_wave6();

    CHECK(spawn_self_child(argv[0], "clean"), "child process clean-unset live runtime defaults PASS");
    CHECK(spawn_self_child(argv[0], "zero"),  "child process explicit =0 live runtime kill-switches PASS");

    std::printf("test-c27r6-champion-defaults: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
