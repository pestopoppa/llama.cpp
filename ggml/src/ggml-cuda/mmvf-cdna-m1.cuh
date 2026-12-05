#pragma once
#include "common.cuh"

// WAVE 6G (GGML_HIP_MMVF_WAVE6G, default ON): batched-load row dot for the CDNA2 M=1 GEMVs.
// The U=1 form is the original Wave 19B loop: one 16B load pair, then s_waitcnt vmcnt(0), per iteration,
// i.e. ncols/(64*vec) serialized HBM round trips per wave (8 for a 2048-col F32 router). U>1 issues up to U
// iterations' loads back-to-back before the first FMA. The per-lane FMA chain visits the same k in the same
// order with the same expression and the guarded tail is a prefix, so results are bit-identical to U=1.
template <typename T, int U>
static __device__ __forceinline__ float mmvf_cdna_m1_row_dot(
        const T * __restrict__ x_row, const float * __restrict__ y, const int ncols, const int lane) {
    float sum = 0.0f;
    if constexpr (std::is_same_v<T, float>) {
        const float4 * x4 = (const float4 *) x_row;
        const float4 * y4 = (const float4 *) y;
        const int n4 = ncols >> 2;
        for (int k0 = lane; k0 < n4; k0 += 64*U) {
            float4 xv[U];
            float4 yv[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                // past-the-end slots re-load k0 (always valid, L2 hit) and are skipped below: no predicated loads.
                const int k = (U == 1 || k0 + 64*u < n4) ? k0 + 64*u : k0;
                xv[u] = x4[k];
                yv[u] = y4[k];
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (U == 1 || k0 + 64*u < n4) {
                    sum = fmaf(xv[u].x, yv[u].x, fmaf(xv[u].y, yv[u].y, fmaf(xv[u].z, yv[u].z, fmaf(xv[u].w, yv[u].w, sum))));
                }
            }
        }
    } else {
        const uint4  * x8 = (const uint4  *) x_row;
        const float4 * y4 = (const float4 *) y;
        const int n8 = ncols >> 3;
        for (int k0 = lane; k0 < n8; k0 += 64*U) {
            uint4  raw[U];
            float4 y0[U];
            float4 y1[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int k = (U == 1 || k0 + 64*u < n8) ? k0 + 64*u : k0;
                raw[u] = x8[k];
                y0[u]  = y4[2 * k];
                y1[u]  = y4[2 * k + 1];
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (!(U == 1 || k0 + 64*u < n8)) {
                    continue;
                }
                if constexpr (std::is_same_v<T, half>) {
                    const float2 h0 = __half22float2(*reinterpret_cast<const half2 *>(&raw[u].x));
                    const float2 h1 = __half22float2(*reinterpret_cast<const half2 *>(&raw[u].y));
                    const float2 h2 = __half22float2(*reinterpret_cast<const half2 *>(&raw[u].z));
                    const float2 h3 = __half22float2(*reinterpret_cast<const half2 *>(&raw[u].w));
                    sum = fmaf(h0.x, y0[u].x, fmaf(h0.y, y0[u].y, fmaf(h1.x, y0[u].z, fmaf(h1.y, y0[u].w, sum))));
                    sum = fmaf(h2.x, y1[u].x, fmaf(h2.y, y1[u].y, fmaf(h3.x, y1[u].z, fmaf(h3.y, y1[u].w, sum))));
                } else {
                    sum = fmaf(__uint_as_float(raw[u].x << 16),          y0[u].x,
                          fmaf(__uint_as_float(raw[u].x & 0xFFFF0000u),  y0[u].y,
                          fmaf(__uint_as_float(raw[u].y << 16),          y0[u].z,
                          fmaf(__uint_as_float(raw[u].y & 0xFFFF0000u),  y0[u].w, sum))));
                    sum = fmaf(__uint_as_float(raw[u].z << 16),          y1[u].x,
                          fmaf(__uint_as_float(raw[u].z & 0xFFFF0000u),  y1[u].y,
                          fmaf(__uint_as_float(raw[u].w << 16),          y1[u].z,
                          fmaf(__uint_as_float(raw[u].w & 0xFFFF0000u),  y1[u].w, sum))));
                }
            }
        }
    }
    return sum;
}
