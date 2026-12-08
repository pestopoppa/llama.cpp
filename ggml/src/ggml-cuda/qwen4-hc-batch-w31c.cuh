#pragma once

#ifndef GGML_HIP_Q4_HC_BATCH_W31C
#define GGML_HIP_Q4_HC_BATCH_W31C 1
#endif

#if GGML_HIP_Q4_HC_BATCH_W31C

// Separate launches give each role its own register budget and use stream-local scratch.
#define Q4W31C_UP_NTH 256
#define Q4W31C_EB 16
#define Q4W31C_UR (4 * Q4W31C_EB)

template <int NT> struct q4w31c_smem_up {
    float4 los[NT][Q4W8_R / 4];
    float  xs[NT][Q4W31C_UR];
};

template <ggml_type WT, int NT, int RW = 2>
static __device__ __forceinline__ void q4w31c_down_role(const q4hc_down_args & a, const int bd, q4w17_smem_down & sm, float * part) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = tid >> 6;
    const int j    = w & 1;
    const int p    = w >> 1;
    const int sh   = bd % a.H;
    const int rg   = bd / a.H;
    const int c    = sh * 2 + j;
    const int d0   = c * 1024;
    const int o0   = rg * (4 * RW) + p * RW;
    const float * xst = a.x + sh * a.x_s1 + lane * 8;
    constexpr int NQ = (2 * NT + 7) / 8;
    float4 xa[NQ][4];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tau = min(w + 8 * q, 2 * NT - 1);
        const float * xp = xst + (tau >> 1) * a.x_s2 + (tau & 1) * 1024;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            xa[q][2 * h + 0] = ((const float4 *) (xp + h * 512))[0];
            xa[q][2 * h + 1] = ((const float4 *) (xp + h * 512))[1];
        }
    }
    const float4 gq = ((const float4 *) (a.gamma + sh * 2048))[tid];
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    q4w17_wt<WT> wr[RW][2];
#pragma unroll
    for (int rb = 0; rb < RW; ++rb) {
        const char * wrow = a.W + (size_t) (unsigned) min(o0 + rb, a.Rout - 1) *
                                      (WT == GGML_TYPE_BF16 ? 8192 * 2 : 8192 / QK8_0 * sizeof(block_q8_0));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            wr[rb][h].load(wrow, d0 + h * 512 + lane * 8);
        }
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tau = w + 8 * q;
        float z[16];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            z[4*k] = xa[q][k].x; z[4*k+1] = xa[q][k].y;
            z[4*k+2] = xa[q][k].z; z[4*k+3] = xa[q][k].w;
        }
        float s = __fmaf_rn(z[0], z[0], q4w17_square(z[1]));
#pragma unroll
        for (int k = 2; k < 8; k += 2) {
            s = __fmaf_rn(z[k], z[k], s);
            s = __fadd_rn(s, q4w17_square(z[k+1]));
        }
        s = __fmaf_rn(z[8], z[8], s);
        if ((tau & 1) == 0) {
            s = __fadd_rn(s, q4w17_square(z[9]));
        } else {
            s = __fmaf_rn(z[9], z[9], s);
        }
#pragma unroll
        for (int k = 10; k < 16; ++k) {
            s = __fmaf_rn(z[k], z[k], s);
        }
        s = q4w8_wave_sum(s);
        if (lane == 0 && tau < 2 * NT) {
            sm.ssq[tau >> 1][tau & 1] = s;
        }
    }
    sm.g[tid] = gq;
    q4w17_dwt<WT> wd[RW][2];
#pragma unroll
    for (int rb = 0; rb < RW; ++rb) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if constexpr (WT == GGML_TYPE_Q8_0) {
                wd[rb][h].set(wr[rb][h]);
            } else {
                wd[rb][h] = wr[rb][h];
            }
            q4w17_opaque(wd[rb][h]);
        }
    }
    __syncthreads();
    const float4 * gs = sm.g + j * 256 + lane * 2;

#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        float4 xc[4];
        {
            const float * xp = xst + t * a.x_s2 + j * 1024;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                xc[2 * h + 0] = ((const float4 *) (xp + h * 512))[0];
                xc[2 * h + 1] = ((const float4 *) (xp + h * 512))[1];
            }
        }
        float sq = 0.0f;
        sq += sm.ssq[t][0];
        sq += sm.ssq[t][1];
        const float r = rsqrtf(sq / (float) a.E + a.eps);
        q4w10_pair s01 = { 0.0f, 0.0f };
        q4w10_pair s23 = { 0.0f, 0.0f };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 g = gs[(k >> 1) * 128 + (k & 1)];
            float4       y;
            y.x = r * xc[k].x * g.x;
            y.y = r * xc[k].y * g.y;
            y.z = r * xc[k].z * g.z;
            y.w = r * xc[k].w * g.w;
            if (rg == 0 && p == 0) {
                ((float4 *) (a.xn + (size_t) t * (a.E * a.H) + d0 + (k >> 1) * 512 + lane * 8))[k & 1] = y;
            }
            const int h = k >> 1;
            q4w17_opaque(wd[0][h]); q4w17_opaque(wd[1][h]); if constexpr (RW == 4) { q4w17_opaque(wd[2][h]); q4w17_opaque(wd[3][h]); }
            if (k & 1) {
                s01 = q4w17_dot2q<1>(wd[0][h], wd[1][h], y, s01);
                if constexpr (RW == 4) { s23 = q4w17_dot2q<1>(wd[2][h], wd[3][h], y, s23); }
            } else {
                s01 = q4w17_dot2q<0>(wd[0][h], wd[1][h], y, s01);
                if constexpr (RW == 4) { s23 = q4w17_dot2q<0>(wd[2][h], wd[3][h], y, s23); }
            }
        }
        float v[4] = { s01[0], s01[1], s23[0], s23[1] };
        if constexpr (RW == 4) {
            q4w17_halve<32, 4>(v, lane);
            q4w17_halve<16, 2>(v, lane);
        } else {
            q4w17_halve<32, 2>(v, lane);
            v[0] += q4w17_xor<16>(v[0]);
        }
        float u = v[0];
        u += q4w8_ror<8>(u);
        u += q4w8_ror<4>(u);
        u += q4w8_ror<2>(u);
        u += q4w8_ror<1>(u);
        const int o = o0 + (lane / (64 / RW));
        if ((lane % (64 / RW)) == 0 && o < a.Rout) {
            part[((size_t) t * a.Rout + o) * 8 + c] = u;
        }
    }
}

template <ggml_type WT, int NT, bool A39 = false>
static __device__ __forceinline__ void q4w31c_up_role(const q4hc_up_args & a, const int bu, q4w31c_smem_up<NT> & sm,
                                                     const q4w6_lo_args & w6) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    q4w17_wt<WT> wr[Q4W8_NG];
#pragma unroll
    for (int i = 0; i < Q4W8_NG; ++i) {
        const int g  = lane + 64 * i;
        const int jr = wave * 16 + (g >> 5);
        const int kg = g & 31;
        const int s  = jr / Q4W31C_EB;
        const int e  = bu * Q4W31C_EB + (jr - s * Q4W31C_EB);
        wr[i].load(a.W + (size_t) (unsigned) (s * 2048 + e) *
                             (WT == GGML_TYPE_BF16 ? Q4W8_R * 2 : Q4W8_R / QK8_0 * sizeof(block_q8_0)), kg * 8);
    }
    constexpr int NX = (NT * Q4W31C_UR + Q4W31C_UP_NTH - 1) / Q4W31C_UP_NTH;
    float xsv[NX];
#pragma unroll
    for (int k = 0; k < NX; ++k) {
        const int idx = min(tid + Q4W31C_UP_NTH * k, NT * Q4W31C_UR - 1);
        const int t   = idx / Q4W31C_UR;
        const int jr  = idx % Q4W31C_UR;
        const int s   = jr / Q4W31C_EB;
        const int e   = bu * Q4W31C_EB + (jr - s * Q4W31C_EB);
        xsv[k] = a.xn[(size_t) t * (a.E * a.H) + s * a.E + e];
    }
    // Bound the staging registers independently of the token count.
#pragma unroll 1
    for (int t0 = 0; t0 < NT; t0 += 2) {
        float4 pa[2], pb[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int t = min(t0 + k, NT - 1);
            const float4 * pp = (const float4 *) (w6.part + ((size_t) t * w6.Rout + tid) * 8);
            pa[k] = pp[0];
            pb[k] = pp[1];
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int t = t0 + k;
            if (t < NT) {
                float v = 0.0f;
                v += pa[k].x; v += pa[k].y; v += pa[k].z; v += pa[k].w;
                v += pb[k].x; v += pb[k].y; v += pb[k].z; v += pb[k].w;
                const float l = w6.s_lo * v + w6.b_lo;
                ((float *) sm.los[t])[tid] = q4hc_silu(l);
                if (bu == 0) {
                    w6.lo[t * w6.lo_ld + tid] = l;
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NX; ++k) {
        const int idx = tid + Q4W31C_UP_NTH * k;
        if (idx < NT * Q4W31C_UR) {
            sm.xs[idx / Q4W31C_UR][idx % Q4W31C_UR] = xsv[k];
        }
    }
    if (bu == 0) {
        const int nx = w6.Rout - Q4W8_R;
        for (int idx = tid; idx < NT * nx; idx += Q4W31C_UP_NTH) {
            const int t = idx / nx;
            const int i = Q4W8_R + (idx - t * nx);
            const float4 * pp = (const float4 *) (w6.part + ((size_t) t * w6.Rout + i) * 8);
            const float4   p0 = pp[0];
            const float4   p1 = pp[1];
            float          v  = 0.0f;
            v += p0.x; v += p0.y; v += p0.z; v += p0.w;
            v += p1.x; v += p1.y; v += p1.z; v += p1.w;
            w6.lo[t * w6.lo_ld + i] = w6.s_lo * v + w6.b_lo;
        }
    }
    __syncthreads();

    const int kg = lane & 31;
    const int jr = wave * 16 + (lane >> 5) + 2 * ((kg >> 2) & 7);
#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        const float4 xa = sm.los[t][kg * 2];
        const float4 xb = sm.los[t][kg * 2 + 1];
        float u[Q4W8_NG];
#pragma unroll
        for (int i = 0; i < Q4W8_NG; i += 2) {
            q4w17_opaque(wr[i]);
            q4w17_opaque(wr[i + 1]);
            const q4w10_pair s = q4w10_dot2(wr[i], wr[i + 1], xa, xb, (q4w10_pair) { 0.0f, 0.0f });
            u[i]     = s[0];
            u[i + 1] = s[1];
        }
        q4w17_halve<16, 8, A39>(u, lane);
        q4w17_halve<8, 4, A39>(u, lane);
        q4w17_halve<4, 2, A39>(u, lane);
        float v = u[0];
        v += q4w17_xor<2>(v);
        v += q4w17_xor<1>(v);
        if ((kg & 3) == 0) {
            // Each xs element has one reader; reuse it for the gated value.
            sm.xs[t][jr] = __fmul_rn(sm.xs[t][jr], q4hc_sigmoid(v));
        }
    }
    __syncthreads();

    if (tid < NT * Q4W31C_EB) {
        const int t   = tid / Q4W31C_EB;
        const int el  = tid % Q4W31C_EB;
        float     sum = 0.0f;
        for (int s = 0; s < a.H; ++s) {
            sum = __fadd_rn(sum, sm.xs[t][s * Q4W31C_EB + el]);
        }
        a.dst[t * a.dst_ld + bu * Q4W31C_EB + el] = sum / (float) a.H;
    }

}

template <ggml_type WT, int NT>
__launch_bounds__(Q4HC_NTH, 4) static __global__
void k_q4hc_batch_down_w31c(const q4hc_down_args a, float * part) {
    static_assert(NT >= 2 && NT <= 8, "q4w31c T");
    __shared__ q4w17_smem_down sm;
    q4w31c_down_role<WT, NT>(a, blockIdx.x, sm, part);
}

template <ggml_type WT, int NT>
__launch_bounds__(Q4W31C_UP_NTH, 4) static __global__
void k_q4hc_batch_up_w31c(const q4hc_up_args a, const q4w6_lo_args lo) {
    __shared__ q4w31c_smem_up<NT> sm;
    q4w31c_up_role<WT, NT>(a, blockIdx.x, sm, lo);
}

// Wave39A (GGML_HIP_Q4_HC_W39=1): k_q4hc_batch_up_w31c without the select ladder of q4w17_halve
template <ggml_type WT, int NT>
__launch_bounds__(Q4W31C_UP_NTH, 4) static __global__
void k_q4hc_batch_up_w39a(const q4hc_up_args a, const q4w6_lo_args lo) {
    __shared__ q4w31c_smem_up<NT> sm;
    q4w31c_up_role<WT, NT, true>(a, blockIdx.x, sm, lo);
}

// ================================================================ Wave32O (GGML_HIP_Q4_HC_CMIX_W32O=1, default 1)
// k_q4hc_batch_cdown_w32o<WT, NT>: k_q4hc_combine + k_q4hc_batch_down_w31c in one launch, T = 2..8; the combine dst,
// xn and part are bit-identical. Folding naively would load res AND bo at both places where w31c loads x (the rms
// pre-pass and every wave's token loop): 2 x 40 KB per token in each of the 132 blocks. Instead:
//  - wave w owns the (token, 1024-chunk) tasks tau = w, w + 8 (the w31c rms pre-pass mapping). It builds x for the task
//    once, squares it, and hands it to the 4 waves that need it through LDS: 16 KB of global reads per token and block.
//  - LDS holds a window of 2 tokens (16 KB + 16 B), so the 132 blocks still fit 2 per CU. The writer and reader of an
//    element are the same lane, so [k][lane] float4 rows are contiguous across the wave.
//  - the tasks of windows 2 / 3 (T > 4) are fetched while window 1 is being consumed.
//  - gamma and the decoded weights stay in registers: one decode per launch instead of one per token.
// Rows, lanes, FMA chains, the rms chain, butterflies and chunk partials are those of q4w31c_down_role.
// Precondition (planner F3, rechecked in q4w32o_make_cmb): res does not overlap out.
struct q4w32o_cmb_args {
    const float * res;
    int64_t       res_s1, res_s2;  // floats
    const float * bo;
    int64_t       bo_s2;           // floats
    const char *  inj;
    int64_t       inj_nb1;         // bytes
    float *       out;             // [2048, 4, T] contiguous (== the mix x)
    int           has_s1;
    float         s1, b1, s2, b2;
};

struct q4w32o_smem_down {
    float4 x[2][2][4][64];  // [token & 1][chunk of the stream][k][lane]
    float  ssq[2][2];       // [token & 1][chunk of the stream]
};

struct q4w32o_task {
    float4 r[4], b[4];
    float  v;
};

static __device__ __forceinline__ void q4w32o_load(q4w32o_task & k, const q4w32o_cmb_args & cb, const int sh,
                                                   const int tau, const int lane) {
    const int     t  = tau >> 1;
    const int     e0 = (tau & 1) * 1024 + lane * 8;
    const float * rp = cb.res + t * cb.res_s2 + sh * cb.res_s1 + e0;
    const float * bp = cb.bo + t * cb.bo_s2 + e0;
    k.v = *(const float *) (cb.inj + t * cb.inj_nb1 + sh * (int64_t) sizeof(float));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        k.r[2 * h + 0] = ((const float4 *) (rp + h * 512))[0];
        k.r[2 * h + 1] = ((const float4 *) (rp + h * 512))[1];
        k.b[2 * h + 0] = ((const float4 *) (bp + h * 512))[0];
        k.b[2 * h + 1] = ((const float4 *) (bp + h * 512))[1];
    }
}

// x = fma(bo, w, res): what k_q4hc_combine compiles to (v_pk_fma_f32), written out so it cannot depend on contraction.
// Returns the w31c rms chain of the task, summed over the wave.
static __device__ __forceinline__ float q4w32o_combine(float4 (&x)[4], const q4w32o_task & k, const q4w32o_cmb_args & cb,
                                                       const int tau) {
    const float w = q4hc_cmb_w(k.v, cb.has_s1, cb.s1, cb.b1, cb.s2, cb.b2);
    float       z[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i].x = __fmaf_rn(k.b[i].x, w, k.r[i].x);
        x[i].y = __fmaf_rn(k.b[i].y, w, k.r[i].y);
        x[i].z = __fmaf_rn(k.b[i].z, w, k.r[i].z);
        x[i].w = __fmaf_rn(k.b[i].w, w, k.r[i].w);
        asm volatile("" : "+v"(x[i].x), "+v"(x[i].y), "+v"(x[i].z), "+v"(x[i].w));
        z[4 * i] = x[i].x; z[4 * i + 1] = x[i].y; z[4 * i + 2] = x[i].z; z[4 * i + 3] = x[i].w;
    }
    float s = __fmaf_rn(z[0], z[0], q4w17_square(z[1]));
#pragma unroll
    for (int i = 2; i < 8; i += 2) {
        s = __fmaf_rn(z[i], z[i], s);
        s = __fadd_rn(s, q4w17_square(z[i + 1]));
    }
    s = __fmaf_rn(z[8], z[8], s);
    if ((tau & 1) == 0) {
        s = __fadd_rn(s, q4w17_square(z[9]));
    } else {
        s = __fmaf_rn(z[9], z[9], s);
    }
#pragma unroll
    for (int i = 10; i < 16; ++i) {
        s = __fmaf_rn(z[i], z[i], s);
    }
    return q4w8_wave_sum(s);
}

// 8 weights of two rows as FP32 pairs: the values q4w10_dot2 / q4w17_dot2q decode on every use
static __device__ __forceinline__ void q4w32o_decode(q4w10_pair (&w)[8], const q4w10_wq8 & wa, const q4w10_wq8 & wb) {
    const uint32_t   a0 = __builtin_amdgcn_alignbit(wa.w1, wa.w0, wa.sh);
    const uint32_t   a1 = __builtin_amdgcn_alignbit(wa.w2, wa.w1, wa.sh);
    const uint32_t   b0 = __builtin_amdgcn_alignbit(wb.w1, wb.w0, wb.sh);
    const uint32_t   b1 = __builtin_amdgcn_alignbit(wb.w2, wb.w1, wb.sh);
    const q4w10_pair d  = { q4hc_h2f(wa.dh), q4hc_h2f(wb.dh) };
    w[0] = q4w10_decode2<0>(a0, b0, d);
    w[1] = q4w10_decode2<1>(a0, b0, d);
    w[2] = q4w10_decode2<2>(a0, b0, d);
    w[3] = q4w10_decode2<3>(a0, b0, d);
    w[4] = q4w10_decode2<0>(a1, b1, d);
    w[5] = q4w10_decode2<1>(a1, b1, d);
    w[6] = q4w10_decode2<2>(a1, b1, d);
    w[7] = q4w10_decode2<3>(a1, b1, d);
}
static __device__ __forceinline__ void q4w32o_decode(q4w10_pair (&w)[8], const q4hc_wg<GGML_TYPE_BF16> & wa,
                                                     const q4hc_wg<GGML_TYPE_BF16> & wb) {
    const uint32_t qa[4] = { wa.q.x, wa.q.y, wa.q.z, wa.q.w };
    const uint32_t qb[4] = { wb.q.x, wb.q.y, wb.q.z, wb.q.w };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        w[2 * k]     = (q4w10_pair) { __uint_as_float(qa[k] << 16), __uint_as_float(qb[k] << 16) };
        w[2 * k + 1] = (q4w10_pair) { __uint_as_float(qa[k] & 0xffff0000u), __uint_as_float(qb[k] & 0xffff0000u) };
    }
}

template <ggml_type WT, int NT>
static __device__ __forceinline__ void q4w32o_cdown_role(const q4hc_down_args & a, const q4w32o_cmb_args & cb, const int bd,
                                                         q4w32o_smem_down & sm, float * part) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = tid >> 6;
    const int j    = w & 1;
    const int p    = w >> 1;
    const int sh   = bd & 3;   // H == 4
    const int rg   = bd >> 2;
    const int c    = sh * 2 + j;
    const int d0   = c * 1024;
    const int o0   = rg * 8 + p * 2;

    // issue order == need order: res / bo / inj of the first task, gamma, weights
    q4w32o_task task;
    q4w32o_load(task, cb, sh, min(w, 2 * NT - 1), lane);
    float4 g[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        g[k] = ((const float4 *) (a.gamma + d0 + (k >> 1) * 512 + lane * 8))[k & 1];
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    q4w17_wt<WT> wr[2][2];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        const char * wrow = a.W + (size_t) (unsigned) min(o0 + rb, a.Rout - 1) *
                                      (WT == GGML_TYPE_BF16 ? 8192 * 2 : 8192 / QK8_0 * sizeof(block_q8_0));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            wr[rb][h].load(wrow, d0 + h * 512 + lane * 8);
        }
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);

    float4 x[4];
    float  ssq = 0.0f;
    // build x of task tau; the rg == 0 block of each stream also stores it (the combine output)
    auto build = [&](const int tau) __attribute__((always_inline)) {
        ssq = q4w32o_combine(x, task, cb, tau);
        if (rg == 0 && tau < 2 * NT) {
            float * op = cb.out + (size_t) ((tau >> 1) * 4 + sh) * 2048 + (tau & 1) * 1024 + lane * 8;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                ((float4 *) (op + (k >> 1) * 512))[k & 1] = x[k];
            }
        }
    };
    build(w);

    q4w10_pair wd[2][8];
    q4w32o_decode(wd[0], wr[0][0], wr[1][0]);
    q4w32o_decode(wd[1], wr[0][1], wr[1][1]);

#pragma unroll
    for (int win = 0; win < (NT + 1) / 2; ++win) {
        if (win > 0) {
            __syncthreads();  // every wave is done with the previous window
        }
        const int tau = w + 8 * (win >> 1);
        if (win == 2) {
            build(tau);
        }
        if ((w >> 2) == (win & 1) && tau < 2 * NT) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sm.x[(tau >> 1) & 1][tau & 1][k][lane] = x[k];
            }
            if (lane == 0) {
                sm.ssq[(tau >> 1) & 1][tau & 1] = ssq;
            }
        }
        if (NT > 4 && win == 1) {
            q4w32o_load(task, cb, sh, min(w + 8, 2 * NT - 1), lane);
        }
        __syncthreads();

#pragma unroll
        for (int t = 2 * win; t < min(2 * win + 2, NT); ++t) {
            float sq = 0.0f;
            sq += sm.ssq[t & 1][0];
            sq += sm.ssq[t & 1][1];
            const float      r  = rsqrtf(sq / 2048.0f + a.eps);
            const q4w10_pair rr = { r, r };
            q4w10_pair       s  = { 0.0f, 0.0f };
            float4           xk[4];  // all LDS reads first: one wait per token
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                xk[k] = sm.x[t & 1][j][k][lane];
            }
            q4w10_pair y[4][2];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                y[k][0] = rr * (q4w10_pair) { xk[k].x, xk[k].y } * (q4w10_pair) { g[k].x, g[k].y };
                y[k][1] = rr * (q4w10_pair) { xk[k].z, xk[k].w } * (q4w10_pair) { g[k].z, g[k].w };
            }
            if (rg == 0 && p == 0) {
                float * np = a.xn + (size_t) t * 8192 + d0 + lane * 8;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    ((float4 *) (np + (k >> 1) * 512))[k & 1] = make_float4(y[k][0][0], y[k][0][1], y[k][1][0], y[k][1][1]);
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const q4w10_pair * wk = wd[k >> 1] + (k & 1) * 4;
                s = __builtin_elementwise_fma(wk[0], (q4w10_pair) { y[k][0][0], y[k][0][0] }, s);
                s = __builtin_elementwise_fma(wk[1], (q4w10_pair) { y[k][0][1], y[k][0][1] }, s);
                s = __builtin_elementwise_fma(wk[2], (q4w10_pair) { y[k][1][0], y[k][1][0] }, s);
                s = __builtin_elementwise_fma(wk[3], (q4w10_pair) { y[k][1][1], y[k][1][1] }, s);
            }
            float v[2] = { s[0], s[1] };
            q4w17_halve<32, 2>(v, lane);
            v[0] += q4w17_xor<16>(v[0]);
            float u = v[0];
            u += q4w8_ror<8>(u);
            u += q4w8_ror<4>(u);
            u += q4w8_ror<2>(u);
            u += q4w8_ror<1>(u);
            const int o = o0 + (lane >> 5);
            if ((lane & 31) == 0 && o < a.Rout) {
                part[((size_t) t * a.Rout + o) * 8 + c] = u;
            }
        }
    }
}

// GGML_HIP_Q4_HC_UP_W32O=1 (default 1): q4w31c_up_role with the same rows, lanes and arithmetic, but
//  - the partials of all T tokens and xn are requested together and ahead of the weights. w31c issues them after the
//    weights, two tokens at a time: loads return in order, so T / 2 serialized waits start behind the HBM reads;
//  - the weights are decoded once per launch instead of once per token.
template <ggml_type WT, int NT>
static __device__ __forceinline__ void q4w32o_up_role(const q4hc_up_args & a, const int bu, q4w31c_smem_up<NT> & sm,
                                                      const q4w6_lo_args & w6) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    float4 pa[NT], pb[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float4 * pp = (const float4 *) (w6.part + ((size_t) t * w6.Rout + tid) * 8);
        pa[t] = pp[0];
        pb[t] = pp[1];
    }
    constexpr int NX = (NT * Q4W31C_UR + Q4W31C_UP_NTH - 1) / Q4W31C_UP_NTH;
    float xsv[NX];
#pragma unroll
    for (int k = 0; k < NX; ++k) {
        const int idx = min(tid + Q4W31C_UP_NTH * k, NT * Q4W31C_UR - 1);
        const int t   = idx / Q4W31C_UR;
        const int jr  = idx % Q4W31C_UR;
        const int s   = jr / Q4W31C_EB;
        const int e   = bu * Q4W31C_EB + (jr - s * Q4W31C_EB);
        xsv[k] = a.xn[(size_t) t * 8192 + s * 2048 + e];
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    q4w17_wt<WT> wr[Q4W8_NG];
#pragma unroll
    for (int i = 0; i < Q4W8_NG; ++i) {
        const int g  = lane + 64 * i;
        const int jr = wave * 16 + (g >> 5);
        const int kg = g & 31;
        const int s  = jr / Q4W31C_EB;
        const int e  = bu * Q4W31C_EB + (jr - s * Q4W31C_EB);
        wr[i].load(a.W + (size_t) (unsigned) (s * 2048 + e) *
                             (WT == GGML_TYPE_BF16 ? Q4W8_R * 2 : Q4W8_R / QK8_0 * sizeof(block_q8_0)), kg * 8);
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        asm volatile("" : "+v"(pa[t].x), "+v"(pa[t].y), "+v"(pa[t].z), "+v"(pa[t].w));  // keep the sums below the loads
        float v = 0.0f;
        v += pa[t].x; v += pa[t].y; v += pa[t].z; v += pa[t].w;
        v += pb[t].x; v += pb[t].y; v += pb[t].z; v += pb[t].w;
        const float l = w6.s_lo * v + w6.b_lo;
        ((float *) sm.los[t])[tid] = q4hc_silu(l);
        if (bu == 0) {
            w6.lo[t * w6.lo_ld + tid] = l;
        }
    }
#pragma unroll
    for (int k = 0; k < NX; ++k) {
        const int idx = tid + Q4W31C_UP_NTH * k;
        if (idx < NT * Q4W31C_UR) {
            sm.xs[idx / Q4W31C_UR][idx % Q4W31C_UR] = xsv[k];
        }
    }
    if (bu == 0) {
        const int nx = w6.Rout - Q4W8_R;
        for (int idx = tid; idx < NT * nx; idx += Q4W31C_UP_NTH) {
            const int t = idx / nx;
            const int i = Q4W8_R + (idx - t * nx);
            const float4 * pp = (const float4 *) (w6.part + ((size_t) t * w6.Rout + i) * 8);
            const float4   p0 = pp[0];
            const float4   p1 = pp[1];
            float          v  = 0.0f;
            v += p0.x; v += p0.y; v += p0.z; v += p0.w;
            v += p1.x; v += p1.y; v += p1.z; v += p1.w;
            w6.lo[t * w6.lo_ld + i] = w6.s_lo * v + w6.b_lo;
        }
    }
    q4w10_pair wd[Q4W8_NG / 2][8];
#pragma unroll
    for (int i = 0; i < Q4W8_NG / 2; ++i) {
        q4w32o_decode(wd[i], wr[2 * i], wr[2 * i + 1]);
    }
    __syncthreads();

    const int kg = lane & 31;
    const int jr = wave * 16 + (lane >> 5) + 2 * ((kg >> 2) & 7);
#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        const float4 xa   = sm.los[t][kg * 2];
        const float4 xb   = sm.los[t][kg * 2 + 1];
        const float  z[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float        u[Q4W8_NG];
#pragma unroll
        for (int i = 0; i < Q4W8_NG / 2; ++i) {
            q4w10_pair s = { 0.0f, 0.0f };
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s = __builtin_elementwise_fma(wd[i][k], (q4w10_pair) { z[k], z[k] }, s);
            }
            u[2 * i]     = s[0];
            u[2 * i + 1] = s[1];
        }
        q4w17_halve<16, 8>(u, lane);
        q4w17_halve<8, 4>(u, lane);
        q4w17_halve<4, 2>(u, lane);
        float v = u[0];
        v += q4w17_xor<2>(v);
        v += q4w17_xor<1>(v);
        if ((kg & 3) == 0) {
            sm.xs[t][jr] = __fmul_rn(sm.xs[t][jr], q4hc_sigmoid(v));
        }
    }
    __syncthreads();

    if (tid < NT * Q4W31C_EB) {
        const int t   = tid / Q4W31C_EB;
        const int el  = tid % Q4W31C_EB;
        float     sum = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            sum = __fadd_rn(sum, sm.xs[t][s * Q4W31C_EB + el]);
        }
        a.dst[t * a.dst_ld + bu * Q4W31C_EB + el] = sum / 4.0f;
    }
}

template <ggml_type WT, int NT>
__launch_bounds__(Q4HC_NTH, 4) static __global__
void k_q4hc_batch_cdown_w32o(const q4hc_down_args a, const q4w32o_cmb_args cb, float * part) {
    static_assert(NT >= 2 && NT <= 8, "q4w32o T");
    __shared__ q4w32o_smem_down sm;
    q4w32o_cdown_role<WT, NT>(a, cb, blockIdx.x, sm, part);
}

template <ggml_type WT, int NT>
__launch_bounds__(Q4W31C_UP_NTH, 4) static __global__
void k_q4hc_batch_up_w32o(const q4hc_up_args a, const q4w6_lo_args lo) {
    __shared__ q4w31c_smem_up<NT> sm;
    q4w32o_up_role<WT, NT>(a, blockIdx.x, sm, lo);
}

#include "qwen4-hc-mfma-w39.cuh"

static bool q4hc_batch_w31c_enabled() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4_HC_BATCH_W31C", 1) != 0;
    return v;
}

// 0 = no fold at T > 1: k_q4hc_combine + k_q4hc_batch_down_w31c. Part of ggml_cuda_q4hc_mode_sig (launch count).
static bool q4hc_w32o_cmix() {
    static const bool v = q4hc_batch_w31c_enabled() && q4hc_env_int("GGML_HIP_Q4_HC_CMIX_W32O", 1) != 0;
    return v;
}

// 0 = k_q4hc_batch_up_w31c
static bool q4hc_w32o_up() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4_HC_UP_W32O", 0) != 0;
    return v;
}

// GGML_HIP_Q4_HC_W39: 0 = the launches above (default), 1 = Wave39A up (bit-identical), 2 = MFMA down / cdown + up, T = 2..16,
// 3 = MFMA up only, 4 = MFMA down / cdown only (3, 4: T <= 8 per launch), 5 = 2 with BF16 MFMAs for BF16 weights (rounds the
// activations to BF16). Two launches per mix in every mode.
// Read once per process. Part of ggml_cuda_q4hc_mode_sig.
static int q4hc_w39() {
    static const int v = [] {
        const int m = q4hc_batch_w31c_enabled() ? q4hc_env_int("GGML_HIP_Q4_HC_W39", 0) : 0;
        return m >= 1 && m <= 5 ? m : 0;
    }();
    return v;
}

// largest T of one W39 launch pair; 0 if slices of <= 8 tokens are the limit
static int q4hc_w39_max_t() {
    return q4hc_w39() == 2 || q4hc_w39() == 5 ? 16 : 0;
}

static bool q4w32o_make_cmb(const ggml_cuda_q4hc_anchor & an, const ggml_tensor * cdst, const ggml_cuda_q4hc_anchor & can,
                            q4w32o_cmb_args & cb) {
    const char * r0 = (const char *) can.res->data;
    const char * o0 = (const char *) cdst->data;
    if (!q4hc_w32o_cmix() || can.experts || can.T != an.T || can.E != an.E || can.H != an.H || cdst != an.x ||
        !ggml_is_contiguous(cdst) || (r0 < o0 + ggml_nbytes(cdst) && o0 < r0 + ggml_nbytes(can.res))) {
        return false;
    }
    cb.res     = (const float *) can.res->data;
    cb.res_s1  = (int64_t) (can.res->nb[1] / sizeof(float));
    cb.res_s2  = (int64_t) (can.res->nb[2] / sizeof(float));
    cb.bo      = (const float *) can.bo->data;
    cb.bo_s2   = (int64_t) (can.bo->nb[2] / sizeof(float));
    cb.inj     = (const char *) can.inj->data;
    cb.inj_nb1 = (int64_t) can.inj->nb[1];
    cb.out     = (float *) cdst->data;
    cb.has_s1  = can.has_s1 ? 1 : 0;
    cb.s1 = can.s1; cb.b1 = can.b1; cb.s2 = can.s2; cb.b2 = can.b2;
    return true;
}

template <ggml_type WT, int NT>
static void q4hc_batch_launch_w31c(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_anchor & an,
                                   ggml_tensor * dst, const q4w32o_cmb_args * cb) {
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) NT * an.Rout * 8);
    const q4hc_down_args da = q4hc_make_down(an);
    const q4hc_up_args   ua = q4hc_make_up(an, dst);
    const q4w6_lo_args   la = { part.get(), da.Rout, da.s_lo, da.b_lo, da.lo, da.lo_ld };
    const unsigned nd = (unsigned) (an.H * ((an.Rout + 7) / 8));
    const unsigned nu = (unsigned) (an.E / Q4W31C_EB);
    const int w39 = q4hc_w39();
    if (w39 == 4) {
        q4w39_launch_down<WT>(da, cb, part.get(), NT, 8, ctx.stream());
    } else if (cb) {
        k_q4hc_batch_cdown_w32o<WT, NT><<<nd, Q4HC_NTH, 0, ctx.stream()>>>(da, *cb, part.get());
    } else {
        k_q4hc_batch_down_w31c<WT, NT><<<nd, Q4HC_NTH, 0, ctx.stream()>>>(da, part.get());
    }
    CUDA_CHECK(cudaGetLastError());
    if (w39 == 3) {
        q4w39_launch_up<WT, 8>(ua, la, NT, ctx.stream());
    } else if (w39 == 1) {
        k_q4hc_batch_up_w39a<WT, NT><<<nu, Q4W31C_UP_NTH, 0, ctx.stream()>>>(ua, la);
    } else if (q4hc_w32o_up()) {
        k_q4hc_batch_up_w32o<WT, NT><<<nu, Q4W31C_UP_NTH, 0, ctx.stream()>>>(ua, la);
    } else {
        k_q4hc_batch_up_w31c<WT, NT><<<nu, Q4W31C_UP_NTH, 0, ctx.stream()>>>(ua, la);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type WT>
static void q4hc_batch_tokens_w31c(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_anchor & an,
                                   ggml_tensor * dst, const q4w32o_cmb_args * cb) {
    if (q4hc_w39_max_t() > 0) {
        const int T = (int) an.T;
        ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) T * an.Rout * 4);
        const q4hc_down_args da = q4hc_make_down(an);
        const q4w6_lo_args   la = { part.get(), da.Rout, da.s_lo, da.b_lo, da.lo, da.lo_ld };
        const q4hc_up_args   ua = q4hc_make_up(an, dst);
        const auto run = [&](auto bk) {
            q4w39_launch_down<WT, bk>(da, cb, part.get(), T, 4, ctx.stream());
            CUDA_CHECK(cudaGetLastError());
            q4w39_launch_up<WT, 4, bk>(ua, la, T, ctx.stream());
            CUDA_CHECK(cudaGetLastError());
        };
        if constexpr (WT == GGML_TYPE_BF16) {
            if (q4hc_w39() == 5) {
                run(std::true_type{});
                return;
            }
        }
        run(std::false_type{});
        return;
    }
    switch (an.T) {
#define Q4W31C_CASE(T) case T: q4hc_batch_launch_w31c<WT, T>(ctx, an, dst, cb); break
        Q4W31C_CASE(2);
        Q4W31C_CASE(3);
        Q4W31C_CASE(4);
        Q4W31C_CASE(5);
        Q4W31C_CASE(6);
        Q4W31C_CASE(7);
        Q4W31C_CASE(8);
#undef Q4W31C_CASE
        default: GGML_ABORT("q4w31c T=%d", (int) an.T);
    }
}

// cdst / can: Wave32O, the folded combine whose dst is an.x (or nullptr). false: nothing was launched.
static bool q4hc_batch_w31c(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_anchor & an, ggml_tensor * dst,
                            const ggml_tensor * cdst = nullptr, const ggml_cuda_q4hc_anchor * can = nullptr) {
    const bool enabled = q4hc_batch_w31c_enabled();
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (!enabled || dev.cc != GGML_CUDA_CC_CDNA2 || dev.warp_size != 64 ||
        an.T < 2 || an.T > std::max(8, q4hc_w39_max_t()) || an.E != 2048 || an.H != 4 || an.R != 256 ||
        (an.Rout != 256 && an.Rout != 260) || an.w_down->type != an.w_up->type) {
        return false;
    }
    q4w32o_cmb_args cb_args;
    if (can && !q4w32o_make_cmb(an, cdst, *can, cb_args)) {
        return false;
    }
    const q4w32o_cmb_args * cb = can ? &cb_args : nullptr;
    const uintptr_t al = (uintptr_t) an.w_down->data | (uintptr_t) an.w_up->data;
    switch (an.w_down->type) {
        case GGML_TYPE_BF16:
            if (an.w_down->nb[1] != 8192 * 2 || an.w_up->nb[1] != 256 * 2 || (al & 15) != 0) {
                return false;
            }
            q4hc_batch_tokens_w31c<GGML_TYPE_BF16>(ctx, an, dst, cb);
            return true;
        case GGML_TYPE_Q8_0:
            if (an.w_down->nb[1] != 8192 / QK8_0 * sizeof(block_q8_0) ||
                an.w_up->nb[1] != 256 / QK8_0 * sizeof(block_q8_0) || (al & 3) != 0) {
                return false;
            }
            q4hc_batch_tokens_w31c<GGML_TYPE_Q8_0>(ctx, an, dst, cb);
            return true;
        default:
            return false;
    }
}

#undef Q4W31C_UP_NTH
#undef Q4W31C_EB
#undef Q4W31C_UR
#undef Q4W39_NTH
#undef Q4W39_FN
#undef Q4W39_PIN
#undef Q4W39_WAVE_ORDER
#undef Q4W39_STQ
#endif
