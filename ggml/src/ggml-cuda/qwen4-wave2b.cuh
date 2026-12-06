#pragma once

__launch_bounds__(256, 4)
static __global__ void k_q4_moe_shexp_hc_combine(
        const float * experts, const float * scale, const float * weights, const int k,
        const float * gw, const float * gx, const float * shexp,
        const float * res, const int64_t res_s1, const int64_t res_s2,
        const char * inj, const int64_t inj_s1, float * dst,
        const int E, const int H, const int has_s1, const float s1, const float b1, const float s2, const float b2) {
    const int t = blockIdx.y;
    experts += (int64_t) t * E * k;
    if (scale) scale += (int64_t) t * k;
    weights += (int64_t) t * k;
    gx += (int64_t) t * E;
    shexp += (int64_t) t * E;
    res += (int64_t) t * res_s2;
    inj += (int64_t) t * inj_s1;
    dst += (int64_t) t * E * H;
    __shared__ float sw[4];
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int E4 = E / 4;
    float acc = 0.0f;
    for (int j = tid; j < E4; j += 256) {
        const float4 w = ((const float4 *) gw)[j];
        const float4 x = ((const float4 *) gx)[j];
        acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc))));
    }
    acc = warp_reduce_sum<64, true>(acc);
    if (lane == 0) sw[tid >> 6] = acc;
    __syncthreads();
    const float gate = q4hc_sigmoid(sw[0] + sw[1] + sw[2] + sw[3]);
    const int e4 = blockIdx.x * 64 + tid;
    if (tid >= 64 || e4 >= E4) return;
    float4 sum = ((const float4 *) experts)[e4];
    const float a0 = scale ? scale[0] : 1.0f;
    sum.x = __fmul_rn(__fmul_rn(sum.x, a0), weights[0]);
    sum.y = __fmul_rn(__fmul_rn(sum.y, a0), weights[0]);
    sum.z = __fmul_rn(__fmul_rn(sum.z, a0), weights[0]);
    sum.w = __fmul_rn(__fmul_rn(sum.w, a0), weights[0]);
    for (int j = 1; j < k; ++j) {
        const float4 e = ((const float4 *) experts)[j * E4 + e4];
        const float a = scale ? scale[j] : 1.0f;
        sum.x = fmaf(__fmul_rn(e.x, a), weights[j], sum.x);
        sum.y = fmaf(__fmul_rn(e.y, a), weights[j], sum.y);
        sum.z = fmaf(__fmul_rn(e.z, a), weights[j], sum.z);
        sum.w = fmaf(__fmul_rn(e.w, a), weights[j], sum.w);
    }
    const float4 se = ((const float4 *) shexp)[e4];
    const float4 bo = make_float4(fmaf(se.x, gate, sum.x), fmaf(se.y, gate, sum.y),
                                 fmaf(se.z, gate, sum.z), fmaf(se.w, gate, sum.w));
    for (int h = 0; h < H; ++h) {
        float v = ((const float *) inj)[h];
        if (has_s1) v = s1 * v + b1;
        const float w = s2 * q4hc_sigmoid(v) + b2;
        const float4 r = ((const float4 *) (res + h * res_s1))[e4];
        ((float4 *) (dst + h * E))[e4] = make_float4(
            __fadd_rn(r.x, __fmul_rn(bo.x, w)), __fadd_rn(r.y, __fmul_rn(bo.y, w)),
            __fadd_rn(r.z, __fmul_rn(bo.z, w)), __fadd_rn(r.w, __fmul_rn(bo.w, w)));
    }
}

// WAVE 7C-R5 (GGML_HIP_Q4_WAVE7C_COMBINE, default 1): widened k_q4_moe_shexp_hc_combine.
// The wave2b kernel ran E/256 = 8 WGs per token with only ONE active wave each (tid < 64), and walked a serial
// dependent-load chain: gate-dot loads -> barrier -> scale/weights -> k expert float4s (runtime-k loop) ->
// shexp -> H x {inj, res} -> store (~12-16 L2/HBM round trips on 8 waves of a 104-CU GPU).
// This variant: grid = (E/32, T) WGs of 256 threads; thread (h = tid >> 3, c = tid & 7) owns output float4
// (h, e4 = blockIdx.x * 8 + c). Every independent load (k experts, scale, weights, shexp, res, inj) is issued
// at kernel entry, before the gate dot, so the whole kernel waits on ONE memory round trip at the barrier.
// Bit-identical to k_q4_moe_shexp_hc_combine: the gate dot keeps the same 256-thread partition and reduction
// order (recomputed per WG), and the expert sum / bo / HC-mix keep the same op order and rounding.
// res may alias dst at the same index: each thread reads res(h, e4) before it writes dst(h, e4).
template <int KMAX>
__launch_bounds__(256, 4)
static __global__ void k_q4_moe_shexp_hc_combine_w7(
        const float * experts, const float * scale, const float * weights, const int k,
        const float * gw, const float * gx, const float * shexp,
        const float * res, const int64_t res_s1, const int64_t res_s2,
        const char * inj, const int64_t inj_s1, float * dst,
        const int E, const int H, const int has_s1, const float s1, const float b1, const float s2, const float b2) {
    const int t = blockIdx.y;
    experts += (int64_t) t * E * k;
    if (scale) scale += (int64_t) t * k;
    weights += (int64_t) t * k;
    gx += (int64_t) t * E;
    shexp += (int64_t) t * E;
    res += (int64_t) t * res_s2;
    inj += (int64_t) t * inj_s1;
    dst += (int64_t) t * E * H;
    __shared__ float sw[4];
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int E4   = E / 4;
    const int h    = tid >> 3;
    const int e4   = blockIdx.x * 8 + (tid & 7);
    const bool act = h < H && e4 < E4;

    // Phase 0: issue every gate-independent load up front.
    float4 ex[KMAX];
    float4 se = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r  = se;
    float  iv = 0.0f;
    if (act) {
#pragma unroll
        for (int j = 0; j < KMAX; ++j) {
            if (j < k) {
                ex[j] = ((const float4 *) experts)[j * E4 + e4];
            }
        }
        se = ((const float4 *) shexp)[e4];
        r  = ((const float4 *) (res + h * res_s1))[e4];
        iv = ((const float *) inj)[h];
    }

    // Phase 1: shexp gate dot, identical partition and order to the wave2b kernel.
    float acc = 0.0f;
    for (int j = tid; j < E4; j += 256) {
        const float4 w = ((const float4 *) gw)[j];
        const float4 x = ((const float4 *) gx)[j];
        acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc))));
    }
    acc = warp_reduce_sum<64, true>(acc);
    if (lane == 0) sw[tid >> 6] = acc;
    __syncthreads();
    if (!act) return;
    const float gate = q4hc_sigmoid(sw[0] + sw[1] + sw[2] + sw[3]);

    // Phase 2: routed sum (same op order as wave2b), + gate * shexp, HC mix for stream h.
    const float a0 = scale ? scale[0] : 1.0f;
    float4 sum;
    sum.x = __fmul_rn(__fmul_rn(ex[0].x, a0), weights[0]);
    sum.y = __fmul_rn(__fmul_rn(ex[0].y, a0), weights[0]);
    sum.z = __fmul_rn(__fmul_rn(ex[0].z, a0), weights[0]);
    sum.w = __fmul_rn(__fmul_rn(ex[0].w, a0), weights[0]);
#pragma unroll
    for (int j = 1; j < KMAX; ++j) {
        if (j < k) {
            const float a = scale ? scale[j] : 1.0f;
            sum.x = fmaf(__fmul_rn(ex[j].x, a), weights[j], sum.x);
            sum.y = fmaf(__fmul_rn(ex[j].y, a), weights[j], sum.y);
            sum.z = fmaf(__fmul_rn(ex[j].z, a), weights[j], sum.z);
            sum.w = fmaf(__fmul_rn(ex[j].w, a), weights[j], sum.w);
        }
    }
    const float4 bo = make_float4(fmaf(se.x, gate, sum.x), fmaf(se.y, gate, sum.y),
                                 fmaf(se.z, gate, sum.z), fmaf(se.w, gate, sum.w));
    float v = iv;
    if (has_s1) v = s1 * v + b1;
    const float w = s2 * q4hc_sigmoid(v) + b2;
    ((float4 *) (dst + h * E))[e4] = make_float4(
        __fadd_rn(r.x, __fmul_rn(bo.x, w)), __fadd_rn(r.y, __fmul_rn(bo.y, w)),
        __fadd_rn(r.z, __fmul_rn(bo.z, w)), __fadd_rn(r.w, __fmul_rn(bo.w, w)));
}

// WAVE 30B (GGML_HIP_Q4_W30B_COMBINE, default 1): k_q4_moe_shexp_hc_combine_w7<8> with a ONE-round-trip critical path.
// gfx90a ISA of w7<8> showed (a) scale[j]/weights[j] loaded AFTER the gate barrier as 8 serial
// {global_load_dword x2; s_waitcnt vmcnt(0)} pairs (8 dependent L2 round trips per WG), and (b) the gate-dot loop
// (E4 = 512 -> 2 iterations/thread) issuing its second gw/gx pair only after the first returned.
// This variant issues every load (k experts, scale[0..k), weights[0..k), shexp, res, inj, both gate pairs) at entry,
// computes the routed sum and the HC stream weight BEFORE the barrier, and leaves only fma(se, gate, sum) + the
// HC mix + one store after it. Bit-identical to w7<KMAX>: same gate partition/chain/reduction, same routed-sum,
// bo and HC-mix expressions (__fmul_rn/__fadd_rn/fmaf) in the same order. res may alias dst at the same index.
template <int KMAX>
__launch_bounds__(256, 4)
static __global__ void k_q4_moe_shexp_hc_combine_w30(
        const float * experts, const float * scale, const float * weights, const int k,
        const float * gw, const float * gx, const float * shexp,
        const float * res, const int64_t res_s1, const int64_t res_s2,
        const char * inj, const int64_t inj_s1, float * dst,
        const int E, const int H, const int has_s1, const float s1, const float b1, const float s2, const float b2) {
    const int t = blockIdx.y;
    experts += (int64_t) t * E * k;
    if (scale) scale += (int64_t) t * k;
    weights += (int64_t) t * k;
    gx += (int64_t) t * E;
    shexp += (int64_t) t * E;
    res += (int64_t) t * res_s2;
    inj += (int64_t) t * inj_s1;
    dst += (int64_t) t * E * H;
    __shared__ float sw[4];
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int E4   = E / 4;
    const int h    = tid >> 3;
    const int e4   = blockIdx.x * 8 + (tid & 7);
    const bool act = h < H && e4 < E4;

    // Phase 0a: the first two gate-dot pairs (all of it for E4 <= 512), issued together.
    const int  j0 = tid, j1 = tid + 256;
    const bool g0 = j0 < E4, g1 = j1 < E4;
    float4 gw0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), gx0 = gw0, gw1 = gw0, gx1 = gw0;
    if (g0) { gw0 = ((const float4 *) gw)[j0]; gx0 = ((const float4 *) gx)[j0]; }
    if (g1) { gw1 = ((const float4 *) gw)[j1]; gx1 = ((const float4 *) gx)[j1]; }

    // Phase 0b: every other gate-independent load, including scale/weights (w7 loaded these after the barrier).
    float4 ex[KMAX];
    float  av[KMAX];
    float  wv[KMAX];
    float4 se = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r  = se;
    float  iv = 0.0f;
    if (act) {
#pragma unroll
        for (int j = 0; j < KMAX; ++j) {
            if (j < k) {
                ex[j] = ((const float4 *) experts)[j * E4 + e4];
                av[j] = scale ? scale[j] : 1.0f;
                wv[j] = weights[j];
            }
        }
        se = ((const float4 *) shexp)[e4];
        r  = ((const float4 *) (res + h * res_s1))[e4];
        iv = ((const float *) inj)[h];
    }

    // Phase 1: shexp gate dot. Same per-thread chain as w7: acc = chain(j0, 0) -> chain(j1, acc) -> j0+512, ...
    float acc = 0.0f;
    if (g0) acc = fmaf(gw0.x, gx0.x, fmaf(gw0.y, gx0.y, fmaf(gw0.z, gx0.z, fmaf(gw0.w, gx0.w, acc))));
    if (g1) acc = fmaf(gw1.x, gx1.x, fmaf(gw1.y, gx1.y, fmaf(gw1.z, gx1.z, fmaf(gw1.w, gx1.w, acc))));
    for (int j = tid + 512; j < E4; j += 256) {
        const float4 w = ((const float4 *) gw)[j];
        const float4 x = ((const float4 *) gx)[j];
        acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc))));
    }
    acc = warp_reduce_sum<64, true>(acc);
    if (lane == 0) sw[tid >> 6] = acc;

    // Phase 2 (overlaps the barrier): routed sum and HC stream weight, same op order as w7.
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  w   = 0.0f;
    if (act) {
        sum.x = __fmul_rn(__fmul_rn(ex[0].x, av[0]), wv[0]);
        sum.y = __fmul_rn(__fmul_rn(ex[0].y, av[0]), wv[0]);
        sum.z = __fmul_rn(__fmul_rn(ex[0].z, av[0]), wv[0]);
        sum.w = __fmul_rn(__fmul_rn(ex[0].w, av[0]), wv[0]);
#pragma unroll
        for (int j = 1; j < KMAX; ++j) {
            if (j < k) {
                sum.x = fmaf(__fmul_rn(ex[j].x, av[j]), wv[j], sum.x);
                sum.y = fmaf(__fmul_rn(ex[j].y, av[j]), wv[j], sum.y);
                sum.z = fmaf(__fmul_rn(ex[j].z, av[j]), wv[j], sum.z);
                sum.w = fmaf(__fmul_rn(ex[j].w, av[j]), wv[j], sum.w);
            }
        }
        float v = iv;
        if (has_s1) v = s1 * v + b1;
        w = s2 * q4hc_sigmoid(v) + b2;
    }
    __syncthreads();
    if (!act) return;
    const float gate = q4hc_sigmoid(sw[0] + sw[1] + sw[2] + sw[3]);
    const float4 bo = make_float4(fmaf(se.x, gate, sum.x), fmaf(se.y, gate, sum.y),
                                 fmaf(se.z, gate, sum.z), fmaf(se.w, gate, sum.w));
    ((float4 *) (dst + h * E))[e4] = make_float4(
        __fadd_rn(r.x, __fmul_rn(bo.x, w)), __fadd_rn(r.y, __fmul_rn(bo.y, w)),
        __fadd_rn(r.z, __fmul_rn(bo.z, w)), __fadd_rn(r.w, __fmul_rn(bo.w, w)));
}
