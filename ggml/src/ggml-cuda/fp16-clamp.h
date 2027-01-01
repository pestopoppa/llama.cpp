#pragma once

#include <cstdlib>

inline bool ggml_hip_fp16_clamp_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("GGML_HIP_FP16_CLAMP");
        return v && v[0] == '1' && !v[1];
    }();
    return enabled;
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline float ggml_hip_clamp_fp16_val(float x) {
    return x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x;
}
