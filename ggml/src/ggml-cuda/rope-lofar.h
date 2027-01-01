// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

struct ggml_hip_rope_lofar_cfg {
    bool enabled = false;
    int32_t sink_tokens = 4;
    int32_t near_window = 2048;
    int32_t band_lo = 0;
    int32_t band_hi = 0;
    float band_scale = 0.0f;
};

#if defined(__HIPCC__) || defined(__CUDACC__) || defined(__MUSACC__)
__host__ __device__
#endif
inline float ggml_hip_rope_lofar_effective_theta(
        float theta_base, int32_t pos, int32_t pair_idx, const ggml_hip_rope_lofar_cfg & cfg) {
    if (!cfg.enabled || pos < cfg.sink_tokens || pos < cfg.near_window) {
        return theta_base;
    }
    if (pair_idx >= cfg.band_lo && pair_idx < cfg.band_hi) {
        return theta_base * cfg.band_scale;
    }
    return theta_base;
}

// Return the YaRN extrapolation mix for a valid rotary pair.
inline float ggml_hip_rope_yarn_ramp(int32_t pair_idx, int32_t n_dims, float ext_factor, float corr_lo, float corr_hi) {
    if (pair_idx < 0 || pair_idx >= n_dims / 2) {
        return 0.0f;
    }
    const float y = (pair_idx - corr_lo) / std::max(0.001f, corr_hi - corr_lo);
    return (1.0f - std::clamp(y, 0.0f, 1.0f)) * ext_factor;
}
