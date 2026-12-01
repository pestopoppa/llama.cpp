#pragma once

// FA-MMA-DEQ-D512-1 (P1 / PR #32520 port):
// Host-only dispatch planner for indexed kv_rows in-place reads in flash_attn_ext_vec
// for same-type compiled non-F16 quantized KV pairs on unified KV caches.
// Shared between fattn.cu and CPU-only travelling unit test test-p1-fa-vec-kvrows-dispatch.

#include "ggml.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

static constexpr int64_t GGML_HIP_FA_VEC_KVROWS_STRIDE = 256; // FATTN_KQ_STRIDE

static inline bool ggml_hip_fa_vec_kvrows_env_enabled() {
    const char * env = std::getenv("GGML_HIP_FA_VEC_KVROWS");
    return env == nullptr || std::atoi(env) != 0;
}

static inline bool ggml_hip_fa_vec_kvrows_type_compiled(
        const ggml_type type, const bool is_amd, const bool fa_all_quants) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
            return true;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
            return fa_all_quants;
        case GGML_TYPE_BF16:
            // On AMD CDNA/RDNA, fattn.cu excludes BF16 from the vector kernel (high VGPR/AGPR Occ=1).
            return !is_amd;
        default:
            // F16/F32 keep their existing paths; other quant types are not compiled in vec.
            return false;
    }
}

enum ggml_hip_fa_vec_kvrows_route {
    GGML_HIP_FA_VEC_KVROWS_FALLBACK = 0,
    GGML_HIP_FA_VEC_KVROWS_INPLACE  = 1,
};

struct ggml_hip_fa_vec_kvrows_plan_input {
    bool      enabled                 = true;
    bool      is_amd                  = true;
    bool      fa_all_quants           = false;
    bool      has_rows_key            = false;
    bool      has_qsa_sparse          = false;
    bool      keep_gqa_verify_inplace = false;
    int64_t   n_rows                  = 0;
    int64_t   n_slices                = 0;
    int64_t   D_k                     = 0;
    int64_t   D_v                     = 0;
    int64_t   n_q_total               = 0;
    int64_t   n_kv                    = 0;
    int64_t   q_ne2                   = 0;
    int64_t   k_ne2                   = 0;
    int64_t   v_ne2                   = 0;
    int64_t   q_ne3                   = 1;
    int64_t   k_ne3                   = 1;
    int64_t   v_ne3                   = 1;
    ggml_type type_k                  = GGML_TYPE_Q8_0;
    ggml_type type_v                  = GGML_TYPE_Q8_0;
    bool      has_mask                = true;
    ggml_type mask_type               = GGML_TYPE_F16;
    int64_t   mask_ne0                = 0;
    int64_t   mask_ne1                = 0;
    int64_t   mask_ne2                = 1;
    int64_t   mask_ne3                = 1;
    size_t    mask_nb0                = 2;
    size_t    mask_nb1                = 0;
    float     max_bias                = 0.0f;
    float     logit_softcap           = 0.0f;
    size_t    q_nb0                   = sizeof(float);
    size_t    q_nb1                   = 0;
    size_t    q_nb2                   = 0;
    size_t    k_nb0                   = 0;
    size_t    k_nb1                   = 0;
    size_t    k_nb2                   = 0;
    uintptr_t k_data_addr             = 0;
    size_t    v_nb0                   = 0;
    size_t    v_nb1                   = 0;
    size_t    v_nb2                   = 0;
    uintptr_t v_data_addr             = 0;
};

struct ggml_hip_fa_vec_kvrows_plan_result {
    ggml_hip_fa_vec_kvrows_route route        = GGML_HIP_FA_VEC_KVROWS_FALLBACK;
    const char *                 why_fallback = nullptr;
};

static inline ggml_hip_fa_vec_kvrows_plan_result ggml_hip_fa_vec_kvrows_plan(
        const ggml_hip_fa_vec_kvrows_plan_input & in) {
    ggml_hip_fa_vec_kvrows_plan_result r = {};
    if (!in.enabled) {
        r.why_fallback = "disabled (GGML_HIP_FA_VEC_KVROWS=0)";
        return r;
    }
    if (!in.has_rows_key) {
        r.why_fallback = "no kv_rows list";
        return r;
    }
    if (in.has_qsa_sparse) {
        r.why_fallback = "qsa sparse FA";
        return r;
    }
    if (in.keep_gqa_verify_inplace) {
        r.why_fallback = "gqa_verify inplace preferred";
        return r;
    }
    if (in.n_rows <= 0 || in.n_rows % GGML_HIP_FA_VEC_KVROWS_STRIDE != 0 ||
        in.n_slices <= 0 || in.n_slices > 65535) {
        r.why_fallback = "invalid n_rows/n_slices";
        return r;
    }
    if (in.q_ne3 != 1 || in.k_ne3 != 1 || in.v_ne3 != 1) {
        r.why_fallback = "non-unified ne3 != 1";
        return r;
    }
    if (in.n_q_total != in.n_slices) {
        r.why_fallback = "nrows per slice != 1 (keep MMA/GQA-verify)";
        return r;
    }
    if (in.max_bias != 0.0f) {
        r.why_fallback = "ALiBi bias unsupported in vec_kvrows";
        return r;
    }
    if (in.D_k != in.D_v || !(in.D_k == 64 || in.D_k == 128 || in.D_k == 256)) {
        r.why_fallback = "head dim not compiled for vec_kvrows";
        return r;
    }
    if (in.logit_softcap != 0.0f && !(in.D_k == 128 || in.D_k == 256)) {
        r.why_fallback = "logit_softcap only compiled for D=128/256";
        return r;
    }
    if (in.type_k != in.type_v) {
        r.why_fallback = "mixed K/V types (keep MMA)";
        return r;
    }
    if (!ggml_hip_fa_vec_kvrows_type_compiled(in.type_k, in.is_amd, in.fa_all_quants)) {
        r.why_fallback = "K/V type not compiled non-F16 vec_kvrows";
        return r;
    }
    if (in.k_ne2 <= 0 || in.v_ne2 != in.k_ne2 || in.q_ne2 <= 0 || in.q_ne2 % in.k_ne2 != 0) {
        r.why_fallback = "invalid GQA head counts";
        return r;
    }
    if (!in.has_mask || in.mask_type != GGML_TYPE_F16 || in.mask_ne2 != 1 || in.mask_ne3 != 1 ||
        in.mask_ne0 < in.n_kv || in.mask_ne1 < in.n_q_total || in.mask_nb0 != 2u) {
        r.why_fallback = "mask invalid";
        return r;
    }
    if (in.q_nb0 != sizeof(float) ||
        in.k_nb0 != ggml_type_size(in.type_k) ||
        in.v_nb0 != ggml_type_size(in.type_v)) {
        r.why_fallback = "non-unit element stride";
        return r;
    }
    if (in.q_nb1 > (size_t) INT32_MAX || in.q_nb2 > (size_t) INT32_MAX ||
        in.k_nb1 > (size_t) INT32_MAX || in.k_nb2 > (size_t) INT32_MAX ||
        in.v_nb1 > (size_t) INT32_MAX || in.v_nb2 > (size_t) INT32_MAX ||
        in.mask_nb1 > (size_t) INT32_MAX) {
        r.why_fallback = "stride exceeds int32";
        return r;
    }
    if ((in.k_nb1 % 2 != 0) || (in.k_nb2 % 2 != 0) || (in.k_data_addr % 2 != 0) ||
        (in.v_nb1 % 2 != 0) || (in.v_nb2 % 2 != 0) || (in.v_data_addr % 2 != 0)) {
        r.why_fallback = "K/V stride or address not 2-byte aligned";
        return r;
    }

    r.route = GGML_HIP_FA_VEC_KVROWS_INPLACE;
    return r;
}
