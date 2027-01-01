// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define LORA_HD __host__ __device__
#else
#define LORA_HD
#endif

namespace routed_lora {

// Each request owns its row until all of its routed work completes.
struct lora_scales {
    float * values;
    unsigned slots;
    unsigned experts;

    LORA_HD bool set(unsigned slot, unsigned expert, float scale) const {
        if (slot >= slots || expert >= experts) {
            return false;
        }
        values[size_t(slot) * experts + expert] = scale;
        return true;
    }

    LORA_HD float apply(unsigned slot, unsigned expert, float base, float delta) const {
        if (slot >= slots || expert >= experts) {
            return base;
        }
        const float scale = values[size_t(slot) * experts + expert];
        return scale == 0.0f ? base : base + scale * delta;
    }
};

} // namespace routed_lora
#undef LORA_HD
