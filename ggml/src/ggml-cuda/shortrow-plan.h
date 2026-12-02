#pragma once

// SHORTROW-HIP-WAVE64-1 (P3 / PR #33187 port for CDNA2 gfx90a Wave64):
// Host-only dispatch planner and fastdiv/fastmodulo math shared between
// sumrows.cu, softmax.cu, and the CPU-only travelling unit test test-p3-shortrow-plan.

#include "ggml.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

static constexpr int GGML_HIP_SHORTROW_DEFAULT_MAX_COLS = 16;
static constexpr int GGML_HIP_SHORTROW_HARD_MAX_COLS    = 16;

// Host-side mirror of common.cuh init_fastdiv_values / fastdiv / fastmodulo / fast_div_modulo
// (Granlund-Montgomery 1994 fig. 4.1: exact for all 0 <= n <= INT32_MAX, 1 <= d <= INT32_MAX).
struct ggml_hip_fastdiv_u32 {
    uint32_t mp;
    uint32_t L;
    uint32_t d;
};

static inline ggml_hip_fastdiv_u32 ggml_hip_init_fastdiv_u32(uint64_t d_64) {
    GGML_ASSERT(d_64 != 0);
    GGML_ASSERT(d_64 <= (uint64_t) UINT32_MAX);
    const uint32_t d = (uint32_t) d_64;
    uint32_t L = 0;
    while (L < 32 && (uint32_t{ 1 } << L) < d) {
        L++;
    }
    const uint32_t mp = (uint32_t) (((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << L) - d)) / d + 1);
    return { mp, L, d };
}

static inline uint32_t ggml_hip_fastdiv_u32_eval(uint32_t n, ggml_hip_fastdiv_u32 fd) {
    const uint32_t hi = (uint32_t) (((uint64_t) n * (uint64_t) fd.mp) >> 32);
    return (hi + n) >> fd.L;
}

static inline uint32_t ggml_hip_fastmodulo_u32_eval(uint32_t n, ggml_hip_fastdiv_u32 fd) {
    return n - ggml_hip_fastdiv_u32_eval(n, fd) * fd.d;
}

static inline void ggml_hip_fast_div_modulo_u32_eval(
        uint32_t n, ggml_hip_fastdiv_u32 fd, uint32_t & q_out, uint32_t & r_out) {
    q_out = ggml_hip_fastdiv_u32_eval(n, fd);
    r_out = n - q_out * fd.d;
}

static inline bool ggml_hip_shortrow_env_enabled() {
    const char * env = std::getenv("GGML_HIP_SHORTROW_OPT");
    return env == nullptr || std::atoi(env) != 0;
}

static inline int ggml_hip_shortrow_env_max_cols() {
    const char * env = std::getenv("GGML_HIP_SHORTROW_MAX_COLS");
    if (env == nullptr || env[0] == '\0') {
        return GGML_HIP_SHORTROW_DEFAULT_MAX_COLS;
    }
    int v = std::atoi(env);
    if (v < 1) {
        return 0;
    }
    if (v > GGML_HIP_SHORTROW_HARD_MAX_COLS) {
        v = GGML_HIP_SHORTROW_HARD_MAX_COLS;
    }
    return v;
}

enum ggml_hip_shortrow_sum_route {
    GGML_HIP_SHORTROW_SUM_FALLBACK_WAVE      = 0,
    GGML_HIP_SHORTROW_SUM_ONE_THREAD_PER_ROW = 1,
};

struct ggml_hip_shortrow_sum_plan_input {
    bool      enabled       = true;
    int       max_cols      = GGML_HIP_SHORTROW_DEFAULT_MAX_COLS;
    ggml_type type          = GGML_TYPE_F32;
    bool      is_contiguous = true;
    int64_t   ncols         = 0;
    int64_t   nrows         = 0;
};

struct ggml_hip_shortrow_sum_plan_result {
    ggml_hip_shortrow_sum_route route        = GGML_HIP_SHORTROW_SUM_FALLBACK_WAVE;
    int                         block_dim    = 0;
    int64_t                     nblocks      = 0;
    const char *                why_fallback = nullptr;
};

static inline ggml_hip_shortrow_sum_plan_result ggml_hip_shortrow_sum_rows_plan(
        const ggml_hip_shortrow_sum_plan_input & in) {
    ggml_hip_shortrow_sum_plan_result r = {};
    if (!in.enabled) {
        r.why_fallback = "disabled (GGML_HIP_SHORTROW_OPT=0)";
        return r;
    }
    if (in.type != GGML_TYPE_F32) {
        r.why_fallback = "unsupported dtype";
        return r;
    }
    if (!in.is_contiguous) {
        r.why_fallback = "non-contiguous input";
        return r;
    }
    const int eff_max = in.max_cols > GGML_HIP_SHORTROW_HARD_MAX_COLS
        ? GGML_HIP_SHORTROW_HARD_MAX_COLS
        : in.max_cols;
    if (in.ncols <= 0 || eff_max <= 0 || in.ncols > eff_max) {
        r.why_fallback = "ncols outside shortrow bound";
        return r;
    }
    if (in.nrows <= 0) {
        r.why_fallback = "nrows <= 0";
        return r;
    }

    const int     block_dim = (in.nrows <= 64) ? 64 : 256;
    const int64_t nblocks   = (in.nrows + block_dim - 1) / block_dim;
    if (nblocks > (int64_t) INT32_MAX) {
        r.why_fallback = "gridDim.x overflow";
        return r;
    }

    r.route     = GGML_HIP_SHORTROW_SUM_ONE_THREAD_PER_ROW;
    r.block_dim = block_dim;
    r.nblocks   = nblocks;
    return r;
}

enum ggml_hip_shortrow_softmax_route {
    GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE = 0,
    GGML_HIP_SHORTROW_SOFTMAX_NOMASK        = 1,
    GGML_HIP_SHORTROW_SOFTMAX_MASK_F16      = 2,
    GGML_HIP_SHORTROW_SOFTMAX_MASK_F32      = 3,
};

struct ggml_hip_shortrow_softmax_plan_input {
    bool      enabled       = true;
    int       max_cols      = GGML_HIP_SHORTROW_DEFAULT_MAX_COLS;
    int64_t   ncols         = 0;
    int64_t   ne01          = 0;
    int64_t   ne02          = 0;
    int64_t   ne03          = 0;
    bool      has_mask      = false;
    ggml_type mask_type     = GGML_TYPE_F32;
    size_t    mask_nb0      = 0;
    int64_t   ne12          = 1;
    int64_t   ne13          = 1;
    float     max_bias      = 0.0f;
    float     logit_softcap = 0.0f;
    bool      has_sinks     = false;
};

struct ggml_hip_shortrow_softmax_plan_result {
    ggml_hip_shortrow_softmax_route route        = GGML_HIP_SHORTROW_SOFTMAX_FALLBACK_WAVE;
    int                             block_dim    = 0;
    int64_t                         nblocks      = 0;
    int64_t                         nrows        = 0;
    const char *                    why_fallback = nullptr;
};

static inline ggml_hip_shortrow_softmax_plan_result ggml_hip_shortrow_softmax_plan(
        const ggml_hip_shortrow_softmax_plan_input & in) {
    ggml_hip_shortrow_softmax_plan_result r = {};
    if (!in.enabled) {
        r.why_fallback = "disabled (GGML_HIP_SHORTROW_OPT=0)";
        return r;
    }
    const int eff_max = in.max_cols > GGML_HIP_SHORTROW_HARD_MAX_COLS
        ? GGML_HIP_SHORTROW_HARD_MAX_COLS
        : in.max_cols;
    if (in.ncols <= 0 || eff_max <= 0 || in.ncols > eff_max) {
        r.why_fallback = "ncols outside shortrow bound";
        return r;
    }
    if (in.ne01 <= 0 || in.ne02 <= 0 || in.ne03 <= 0) {
        r.why_fallback = "empty rows";
        return r;
    }
    if (in.max_bias != 0.0f) {
        r.why_fallback = "alibi unsupported in shortrow";
        return r;
    }
    if (in.logit_softcap != 0.0f) {
        r.why_fallback = "logit_softcap unsupported in shortrow";
        return r;
    }
    if (in.has_sinks) {
        r.why_fallback = "sinks unsupported in shortrow";
        return r;
    }

    // Overflow-safe nrows = ne01 * ne02 * ne03
    if (in.ne01 > INT64_MAX / in.ne02) {
        r.why_fallback = "nrows overflow";
        return r;
    }
    const int64_t n012 = in.ne01 * in.ne02;
    if (n012 > INT64_MAX / in.ne03) {
        r.why_fallback = "nrows overflow";
        return r;
    }
    const int64_t nrows = n012 * in.ne03;

    const int     block_dim = (nrows <= 64) ? 64 : 256;
    const int64_t nblocks   = (nrows + block_dim - 1) / block_dim;
    if (nblocks > (int64_t) INT32_MAX) {
        r.why_fallback = "gridDim.x overflow";
        return r;
    }

    if (!in.has_mask) {
        r.route     = GGML_HIP_SHORTROW_SOFTMAX_NOMASK;
        r.block_dim = block_dim;
        r.nblocks   = nblocks;
        r.nrows     = nrows;
        return r;
    }

    if (in.mask_type != GGML_TYPE_F16 && in.mask_type != GGML_TYPE_F32) {
        r.why_fallback = "unsupported mask type";
        return r;
    }
    const size_t expected_nb0 = (in.mask_type == GGML_TYPE_F16) ? 2u : 4u;
    if (in.mask_nb0 != expected_nb0) {
        r.why_fallback = "non-contiguous mask dim0";
        return r;
    }
    if (in.ne12 <= 0 || in.ne13 <= 0) {
        r.why_fallback = "invalid mask broadcast dims";
        return r;
    }
    // fastdiv computes (umulhi(n, mp) + n) >> L: strictly overflow-free for n <= INT32_MAX, 1 <= d <= INT32_MAX.
    if (nrows > (int64_t) INT32_MAX ||
        in.ne01 > (int64_t) INT32_MAX || in.ne02 > (int64_t) INT32_MAX ||
        in.ne12 > (int64_t) INT32_MAX || in.ne13 > (int64_t) INT32_MAX) {
        r.why_fallback = "dims exceed fastdiv 31-bit domain";
        return r;
    }

    r.route     = (in.mask_type == GGML_TYPE_F16)
        ? GGML_HIP_SHORTROW_SOFTMAX_MASK_F16
        : GGML_HIP_SHORTROW_SOFTMAX_MASK_F32;
    r.block_dim = block_dim;
    r.nblocks   = nblocks;
    r.nrows     = nrows;
    return r;
}
