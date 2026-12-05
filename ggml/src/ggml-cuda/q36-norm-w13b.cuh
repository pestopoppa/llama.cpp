#pragma once
#include <cstdlib>
#include <cstdint>
#include "q8-preq-emit.cuh"

// Decode-only Q36 specialization. Off restores the original launch and math.
static bool q36_norm_w13b_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_Q36_NORM_W13B");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool q36_moe_norm_w18b_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_Q36_MOE_NORM_W18B");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// Redundant row reductions require disjoint output/input byte intervals.
// Compare full intervals, including partial overlaps. Single-WG path handles aliases.
static bool q36_norm_w13b_disjoint(const void * out, size_t out_bytes, const void * in, size_t in_bytes) {
    const uintptr_t a = (uintptr_t) out, b = (uintptr_t) in;
    return a <= b ? out_bytes <= b - a : in_bytes <= a - b;
}

#if defined(GGML_USE_HIP)
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
// Division by 2048 is an exact power-of-two scale (rounded if subnormal).
// Keep its rounding separate from +eps; LLVM otherwise contracts the constant multiply.
static __device__ __forceinline__ float q36_norm_w13b_mean(float ss) {
    float mean;
    asm volatile("v_mul_f32 %0, 0x3a000000, %1" : "=v"(mean) : "v"(ss));
    return mean;
}
#endif
// Keep the original 1024-thread partition and BOTH logical 32-lane trees.
// Specializing E=2048 keeps both residuals in registers and removes loop/reload latency.
__launch_bounds__(1024, 1)
static __global__ void k_q36_add_norm_w13b(
        const float * a, const float * b, float * sum, float * dst, const float * w,
        float eps, int32_t * aq, float * ad) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int tid = threadIdx.x;
    __shared__ float partial[32];
    const float r0 = a[tid] + b[tid];
    const float r1 = a[tid + 1024] + b[tid + 1024];
    // Explicit fmaf prevents contraction from swapping the rounded square.
    float ss = fmaf(r0, r0, 0.0f);
    ss = fmaf(r1, r1, ss);
    ss = warp_reduce_sum<32>(ss);
    if ((tid & 31) == 0) partial[tid >> 5] = ss;
    __syncthreads();
    ss = warp_reduce_sum<32>(partial[tid & 31]);
    const float scale = rsqrtf(q36_norm_w13b_mean(ss) + eps);
    // Each wide-grid WG owns 128 virtual threads (256 scalar outputs).
    if (gridDim.x == 1 || (unsigned) (tid >> 7) == blockIdx.x) {
        sum[tid] = r0;
        sum[tid + 1024] = r1;
        const float y0 = scale * r0 * w[tid];
        const float y1 = scale * r1 * w[tid + 1024];
        dst[tid] = y0;
        dst[tid + 1024] = y1;
        if (aq != nullptr) {
            q8_preq_emit_32lane(y0, tid >> 5, tid, aq, ad);
            q8_preq_emit_32lane(y1, (tid + 1024) >> 5, tid, aq, ad);
        }
    }
#else
    GGML_UNUSED_VARS(a, b, sum, dst, w, eps, aq, ad);
    NO_DEVICE_CODE;
#endif
}

// Q36 E=2048, K=8. Two virtual groups retain all eight original wave64s.
// Distinct LDS arrays remove the old barrier protecting gate partials from reuse.
__launch_bounds__(256, 2)
static __global__ void k_q36_moe_norm_w13b(
        const float * experts, const float * expert_scale, const float * weights,
        const float * w, const float * x, const float * shexp, const float * residual,
        const float * norm_w, float * dst_res, float * dst_norm,
        float eps, int32_t * aq, float * ad) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    __shared__ float gate_partial[8], norm_partial[8];
    float4 mv[2], sv[2], rv[2], nw[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = tid + j * 256;
        const float4 wv = ((const float4 *) w)[col];
        const float4 xv = ((const float4 *) x)[col];
        sv[j] = ((const float4 *) shexp)[col];
        rv[j] = ((const float4 *) residual)[col];
        nw[j] = ((const float4 *) norm_w)[col];
        float acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, wv.w * xv.w)));
        const float s0 = expert_scale != nullptr ? expert_scale[0] : 1.0f;
        const float ew0 = weights[0];
        const float4 e0 = ((const float4 *) experts)[col];
        mv[j] = make_float4((e0.x * s0) * ew0, (e0.y * s0) * ew0,
                           (e0.z * s0) * ew0, (e0.w * s0) * ew0);
#pragma unroll
        for (int ex = 1; ex < 8; ++ex) {
            const float sc = expert_scale != nullptr ? expert_scale[ex] : 1.0f;
            const float ew = weights[ex];
            const float4 ev = ((const float4 *) experts)[ex * 512 + col];
            mv[j].x += (ev.x * sc) * ew;
            mv[j].y += (ev.y * sc) * ew;
            mv[j].z += (ev.z * sc) * ew;
            mv[j].w += (ev.w * sc) * ew;
        }
        acc = warp_reduce_sum<64, true>(acc);
        if (lane == 0) gate_partial[wave + j * 4] = acc;
    }
    __syncthreads();
    const float dot = (gate_partial[0] + gate_partial[1]) + (gate_partial[2] + gate_partial[3]) +
                      (gate_partial[4] + gate_partial[5]) + (gate_partial[6] + gate_partial[7]);
    const float gate = 1.0f / (1.0f + expf(-dot));
    float4 reg[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        reg[j] = make_float4(rv[j].x + fmaf(sv[j].x, gate, mv[j].x),
                            rv[j].y + fmaf(sv[j].y, gate, mv[j].y),
                            rv[j].z + fmaf(sv[j].z, gate, mv[j].z),
                            rv[j].w + fmaf(sv[j].w, gate, mv[j].w));
        float ss = fmaf(reg[j].x, reg[j].x, fmaf(reg[j].y, reg[j].y,
                        fmaf(reg[j].z, reg[j].z, reg[j].w * reg[j].w)));
        ss = warp_reduce_sum<64, true>(ss);
        if (lane == 0) norm_partial[wave + j * 4] = ss;
    }
    __syncthreads();
    const float ss = (norm_partial[0] + norm_partial[1]) + (norm_partial[2] + norm_partial[3]) +
                     (norm_partial[4] + norm_partial[5]) + (norm_partial[6] + norm_partial[7]);
    const float scale = rsqrtf(q36_norm_w13b_mean(ss) + eps);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = tid + j * 256;
        // One original wave of 64 float4s per WG; disjoint output/prequant writes.
        if (gridDim.x == 1 || (unsigned) (col >> 6) == blockIdx.x) {
            const float4 y = make_float4(scale * reg[j].x * nw[j].x, scale * reg[j].y * nw[j].y,
                                        scale * reg[j].z * nw[j].z, scale * reg[j].w * nw[j].w);
            ((float4 *) dst_res)[col] = reg[j];
            ((float4 *) dst_norm)[col] = y;
            if (aq != nullptr) q8_preq_emit_8lane_f4(y, col >> 3, col & 7, aq, ad);
        }
    }
#else
    GGML_UNUSED_VARS(experts, expert_scale, weights, w, x, shexp, residual, norm_w, dst_res, dst_norm, eps, aq, ad);
    NO_DEVICE_CODE;
#endif
}
// W18B: one float4 column per thread (512 threads = 8 wave64s). Wave w covers
// cols [64w,64w+64) exactly as (wave+j*4) did in the 256-thread kernel, so every
// warp tree, LDS partial slot and final combine order is identical (bit-exact).
// Halves the serial per-thread load chain (8 experts + 5 vectors, 13 vs 26 float4).
__launch_bounds__(512, 1)
static __global__ void k_q36_moe_norm_w13b_512(
        const float * experts, const float * expert_scale, const float * weights,
        const float * w, const float * x, const float * shexp, const float * residual,
        const float * norm_w, float * dst_res, float * dst_norm,
        float eps, int32_t * aq, float * ad) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int col = threadIdx.x;
    const int lane = col & 63;
    const int wave = col >> 6;
    __shared__ float gate_partial[8], norm_partial[8];
    const float4 wv = ((const float4 *) w)[col];
    const float4 xv = ((const float4 *) x)[col];
    const float4 sv = ((const float4 *) shexp)[col];
    const float4 rv = ((const float4 *) residual)[col];
    const float4 nw = ((const float4 *) norm_w)[col];
    float4 ev[8];
#pragma unroll
    for (int ex = 0; ex < 8; ++ex) ev[ex] = ((const float4 *) experts)[ex * 512 + col];
    float acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, wv.w * xv.w)));
    acc = warp_reduce_sum<64, true>(acc);
    if (lane == 0) gate_partial[wave] = acc;
    const float s0 = expert_scale != nullptr ? expert_scale[0] : 1.0f;
    const float ew0 = weights[0];
    float4 mv = make_float4((ev[0].x * s0) * ew0, (ev[0].y * s0) * ew0,
                            (ev[0].z * s0) * ew0, (ev[0].w * s0) * ew0);
#pragma unroll
    for (int ex = 1; ex < 8; ++ex) {
        const float sc = expert_scale != nullptr ? expert_scale[ex] : 1.0f;
        const float ew = weights[ex];
        mv.x += (ev[ex].x * sc) * ew;
        mv.y += (ev[ex].y * sc) * ew;
        mv.z += (ev[ex].z * sc) * ew;
        mv.w += (ev[ex].w * sc) * ew;
    }
    __syncthreads();
    const float dot = (gate_partial[0] + gate_partial[1]) + (gate_partial[2] + gate_partial[3]) +
                      (gate_partial[4] + gate_partial[5]) + (gate_partial[6] + gate_partial[7]);
    const float gate = 1.0f / (1.0f + expf(-dot));
    const float4 reg = make_float4(rv.x + fmaf(sv.x, gate, mv.x), rv.y + fmaf(sv.y, gate, mv.y),
                                   rv.z + fmaf(sv.z, gate, mv.z), rv.w + fmaf(sv.w, gate, mv.w));
    float ss = fmaf(reg.x, reg.x, fmaf(reg.y, reg.y, fmaf(reg.z, reg.z, reg.w * reg.w)));
    ss = warp_reduce_sum<64, true>(ss);
    if (lane == 0) norm_partial[wave] = ss;
    __syncthreads();
    ss = (norm_partial[0] + norm_partial[1]) + (norm_partial[2] + norm_partial[3]) +
         (norm_partial[4] + norm_partial[5]) + (norm_partial[6] + norm_partial[7]);
    const float scale = rsqrtf(q36_norm_w13b_mean(ss) + eps);
    if (gridDim.x == 1 || (unsigned) wave == blockIdx.x) {
        const float4 y = make_float4(scale * reg.x * nw.x, scale * reg.y * nw.y,
                                     scale * reg.z * nw.z, scale * reg.w * nw.w);
        ((float4 *) dst_res)[col] = reg;
        ((float4 *) dst_norm)[col] = y;
        if (aq != nullptr) q8_preq_emit_8lane_f4(y, col >> 3, col & 7, aq, ad);
    }
#else
    GGML_UNUSED_VARS(experts, expert_scale, weights, w, x, shexp, residual, norm_w, dst_res, dst_norm, eps, aq, ad);
    NO_DEVICE_CODE;
#endif
}
#endif
