#pragma once

// C27-r6 Stage-4 Wave 8 (C27R6-CHAMPION-DEFAULTS-ON):
// Authoritative env-default resolution for proven bit-exact MI210 (gfx90a) & E22 CPU
// champion knobs so bare invocation runs at champion speed while preserving explicit
// `=0` kill-switches for paired ABBA verification.
//
// Regressed / experimental knobs (LLAMA_DSPARK_BATCH_SLOTS, GGML_HIP_TOPK_MOE_STAGE,
// GGML_HIP_I8PC, GGML_HIP_GV_LDS_ALIAS, LLAMA_LSA_CPU) remain strictly default-OFF.

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define GGML_C27R6_WAVE8_CHAMPION_DEFAULTS_MARKER "c27r6-wave8: C27R6-CHAMPION-DEFAULTS-ON"

static inline bool ggml_c27r6_env_bool_default_on(const char * e) {
    if (e == NULL || e[0] == '\0') {
        return true;
    }
    return atoi(e) != 0;
}

static inline bool ggml_c27r6_env_bool_default_off(const char * e) {
    if (e == NULL || e[0] == '\0') {
        return false;
    }
    return atoi(e) != 0;
}

static inline int ggml_c27r6_env_int_or(const char * e, int def) {
    if (e == NULL || e[0] == '\0') {
        return def;
    }
    return atoi(e);
}

// ---------------------------------------------------------------------------
// MI210 / GPU champion defaults (default ON on HIP/CUDA, explicit =0 disables)
// ---------------------------------------------------------------------------

static inline bool ggml_c27r6_default_hip_q8_m1_opt(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline int ggml_c27r6_default_hip_q8_mf(const char * e, bool is_hip) {
    const int v = ggml_c27r6_env_int_or(e, is_hip ? 6 : 0);
    return (v >= 1 && v <= 6) ? v : 0;
}

static inline bool ggml_c27r6_default_hip_q8_m1_before_mf(const char * e, bool m1_opt_enabled) {
    return m1_opt_enabled && ggml_c27r6_env_bool_default_on(e);
}

static inline int ggml_c27r6_default_hip_q8_mf_inplace(const char * e, int mf_variant, bool is_hip) {
    const int v = ggml_c27r6_env_int_or(e, is_hip ? 1 : 0);
    if (v <= 0 || (mf_variant != 3 && mf_variant != 4 && mf_variant != 6)) {
        return 0;
    }
    return v > 2 ? 2 : v;
}

static inline bool ggml_c27r6_default_hip_q8_mf_det(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_hip_q8_skinny_det(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_hip_q8ip_nopack_getrows(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_hip_lowquant_rpb4(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_hip_mmvf_tiny_k(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_hip_topk_cand(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline int ggml_c27r6_default_hip_vattn_rf(const char * e, bool is_hip) {
    return ggml_c27r6_env_int_or(e, is_hip ? 7 : 0);
}

static inline bool ggml_c27r6_default_cuda_ak_add_rms_norm(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_cuda_ak_cpy_batch(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_cuda_ak_tf2_group(int group, const char * e) {
    if (group == 2 || group == 3 || group == 5 || group == 6) {
        return ggml_c27r6_env_bool_default_on(e);
    }
    if (group == 7) {   // G7 = G5 with a SIGMOID gate (qwen4exp), opt-in
        return ggml_c27r6_env_bool_default_off(e);
    }
    return false;
}

static inline bool ggml_c27r6_default_cuda_ak_concat_flat(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_cuda_ink2_fuse(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline int ggml_c27r6_default_hip_mmid_compact_wpr(const char * e) {
    if (e == NULL || e[0] == '\0') {
        return 1;
    }
    const int v = atoi(e);
    return v <= 0 ? 0 : (v >= 2 ? 2 : 1);
}

static inline bool ggml_c27r6_default_llama_qkv_concat(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_llama_ak_df2_conv(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_hip_graphs_enabled(
        const char * disable_graphs_env,
        const char * hip_graphs_env,
        const char * cuda_graphs_env) {
    if (disable_graphs_env != NULL) {
        return false;
    }
    if (hip_graphs_env != NULL && hip_graphs_env[0] != '\0' && atoi(hip_graphs_env) == 0) {
        return false;
    }
    if (cuda_graphs_env != NULL && cuda_graphs_env[0] != '\0' && atoi(cuda_graphs_env) == 0) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// E22 CPU champion defaults (default ON, explicit =0 disables)
// ---------------------------------------------------------------------------

static inline int ggml_c27r6_default_cpu_iq4nl_zmm(const char * e) {
    return ggml_c27r6_env_bool_default_on(e) ? 1 : 0;
}

static inline bool ggml_c27r6_default_iqk_q8_0_zmm(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_iqk_slab_weighted_all(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_moe_wsum_fold(const char * primary_e, const char * alias_e) {
    const char * e = (primary_e != NULL && primary_e[0] != '\0') ? primary_e : alias_e;
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_iqk_fa(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

// Wave 10-11 bit-exact CPU wins (default ON, explicit =0 disables)
static inline bool ggml_c27r6_default_cpu_hc_fuse(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_llama_kv_prev_fast(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_llama_qsa_idxk_cache(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

// Wave 14A: conv-state forwarding & BF16 router shadows (O(1) spot-check, >=1 MiB, mmap interleaved; =0 disables)
static inline bool ggml_c27r6_default_conv_state_fwd(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

static inline bool ggml_c27r6_default_router_bf16(const char * e) {
    return ggml_c27r6_env_bool_default_on(e);
}

// ---------------------------------------------------------------------------
// Regressed / experimental guards — MUST STAY DEFAULT-OFF (=0)
// ---------------------------------------------------------------------------

static inline bool ggml_c27r6_default_hip_topk_moe_stage(const char * e) {
    return ggml_c27r6_env_bool_default_off(e);
}

static inline bool ggml_c27r6_default_hip_i8pc(const char * e) {
    return ggml_c27r6_env_bool_default_off(e);
}

static inline bool ggml_c27r6_default_hip_gv_lds_alias(const char * e) {
    return ggml_c27r6_env_bool_default_off(e);
}

static inline int ggml_c27r6_default_llama_dspark_batch_slots(const char * e) {
    if (e == NULL || e[0] == '\0') {
        return 0;
    }
    const int v = atoi(e);
    return v <= 0 ? 0 : (v == 2 ? 2 : 1);
}
