#pragma once

#include "ggml.h"
#include <cstdlib>

inline bool ggml_q4_wave3b_enabled() {
#if defined(GGML_USE_HIP)
    const char * v = std::getenv("GGML_HIP_Q4_WAVE3B");
    return v == nullptr || std::atoi(v) != 0;
#else
    return false;
#endif
}

inline bool ggml_q4_wave3b_moe_preq(int64_t tokens, int64_t used, int64_t K, int64_t N, bool fused) {
    return ggml_q4_wave3b_enabled() && tokens >= 2 && tokens <= 8 && used == 8 &&
           ((fused && K == 2048 && N == 512) || (!fused && K == 512 && N == 2048));
}

inline bool ggml_q4_wave3b_strided_f32(const ggml_tensor * t) {
    if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return false;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (t->nb[i] % sizeof(float) || t->nb[i] < t->nb[i - 1] * t->ne[i - 1]) return false;
    }
    return true;
}
