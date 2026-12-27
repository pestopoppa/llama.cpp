// ak-isa-superopt-gfx90a.cuh -- clean-room gfx90a ISA superopt: Loop B winner B3 only
// (Q4_0 nibble -> f32 via v_cvt_f32_ubyteN on masked byte lanes; 8 live accumulators).
// Loop A (IQ4_NL lookup) is NO_KEEP and intentionally absent.
#pragma once
#include <stdint.h>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__)
#include <hip/hip_runtime.h>

namespace ggml_hip_ak_superopt {

// K in [0,8): nibble K of word w, centered by -8, as f32.
template <int K>
__device__ __forceinline__ float q40_centered_b3(uint32_t w) {
    uint32_t bytes = (w >> (4 * (K / 4))) & 0x0f0f0f0fu;
    float value;
    asm("v_cvt_f32_ubyte%c2 %0, %1" : "=v"(value) : "v"(bytes), "n"(K % 4));
    return value - 8.0f;
}

// Accumulate one packed word (8 nibbles) scaled by d into acc[8].
__device__ __forceinline__ void q40_consume_b3(uint32_t w, float d, float (&acc)[8]) {
    acc[0] += q40_centered_b3<0>(w) * d; acc[1] += q40_centered_b3<1>(w) * d;
    acc[2] += q40_centered_b3<2>(w) * d; acc[3] += q40_centered_b3<3>(w) * d;
    acc[4] += q40_centered_b3<4>(w) * d; acc[5] += q40_centered_b3<5>(w) * d;
    acc[6] += q40_centered_b3<6>(w) * d; acc[7] += q40_centered_b3<7>(w) * d;
}

// Inner loop: `steps` words (multiple of 4), word stride N*4 between steps as in the bench.
__device__ __forceinline__ void q40_loop_b3(const uint32_t * words, const float * scale,
                                            float * out, int steps, int N, int i) {
    float acc[8] = {};
    const float d = scale[i];
    #pragma unroll 1
    for (int t = 0; t < steps; t += 4) {
        uint4 row;
        __builtin_memcpy(&row, __builtin_assume_aligned(words + (size_t) t * N + 4 * i, 16), sizeof row);
        q40_consume_b3(row.x, d, acc); q40_consume_b3(row.y, d, acc);
        q40_consume_b3(row.z, d, acc); q40_consume_b3(row.w, d, acc);
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) out[(size_t) k * N + i] = acc[k];
}

}  // namespace ggml_hip_ak_superopt
#endif  // __HIP_DEVICE_COMPILE__ && __gfx90a__
