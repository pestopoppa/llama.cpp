#pragma once

#include <cmath>
#include <cstdlib>
#include <limits>

namespace amd_moe {
constexpr int tile_tokens = 16;

inline int hit_threshold() {
    const char * v = std::getenv("GGML_HIP_MOE_HIT_THRESH");
    char * end = nullptr;
    const long n = v ? std::strtol(v, &end, 10) : 0;
    return n > 0 && n <= std::numeric_limits<int>::max() && !*end ? int(n) : 4;
}

// Hits are grouped by expert. Stream -1 denotes CPU work.
template<class Submit>
void plan_layer(const int * hits, int experts, Submit submit, int threshold = hit_threshold()) {
    int next = 0;
    for (int e = 0; e < experts; ++e) {
        const int stream = hits[e] >= threshold ? next++ % 2 : -1;
        for (int i = 0; i < hits[e]; i += tile_tokens) {
            const int left = hits[e] - i;
            submit(e, i, left < tile_tokens ? left : tile_tokens, stream);
        }
    }
}

// One grouped tile, contiguous [tokens, width]. Device callers partition elements by lane.
#ifdef __HIPCC__
__host__ __device__
#endif
inline void swiglu_tile(const float * gate, const float * up, float * out,
                        int tokens, int width, int lane = 0, int stride = 1) {
    for (int i = lane; i < tokens * width; i += stride) {
        out[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
    }
}
} // namespace amd_moe
