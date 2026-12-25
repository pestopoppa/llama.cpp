#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

// Match torch.linspace(...).long(), including its float32 endpoint arithmetic.
inline std::vector<int32_t> mtmd_muse_glimmer_frame_indices(int32_t source_frames, int32_t n) {
    if (source_frames <= 0 || n <= 0) {
        return {};
    }
    const int32_t last = n > 1 && source_frames > 1 ? source_frames - 1 : 0;
    const float step = n > 1 ? (float) last / (n - 1) : 0.0f;
    std::vector<int32_t> indices(n);
    for (int32_t i = 0; i < n - 1; i++) {
        indices[i] = i < n / 2 ? (int32_t) (i * step)
                              : (int32_t) std::fma(-step, (float) (n - 1 - i), (float) last);
    }
    indices.back() = last;
    return indices;
}
