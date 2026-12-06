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

template <ggml_type WT, int NT>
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
        q4w17_halve<16, 8>(u, lane);
        q4w17_halve<8, 4>(u, lane);
        q4w17_halve<4, 2>(u, lane);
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

template <ggml_type WT, int NT>
static void q4hc_batch_launch_w31c(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_anchor & an,
                                   ggml_tensor * dst) {
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) NT * an.Rout * 8);
    const q4hc_down_args da = q4hc_make_down(an);
    const q4hc_up_args   ua = q4hc_make_up(an, dst);
    const q4w6_lo_args   la = { part.get(), da.Rout, da.s_lo, da.b_lo, da.lo, da.lo_ld };
    const unsigned nd = (unsigned) (an.H * ((an.Rout + 7) / 8));
    const unsigned nu = (unsigned) (an.E / Q4W31C_EB);
    k_q4hc_batch_down_w31c<WT, NT><<<nd, Q4HC_NTH, 0, ctx.stream()>>>(da, part.get());
    CUDA_CHECK(cudaGetLastError());
    k_q4hc_batch_up_w31c<WT, NT><<<nu, Q4W31C_UP_NTH, 0, ctx.stream()>>>(ua, la);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type WT>
static void q4hc_batch_tokens_w31c(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_anchor & an,
                                   ggml_tensor * dst) {
    switch (an.T) {
#define Q4W31C_CASE(T) case T: q4hc_batch_launch_w31c<WT, T>(ctx, an, dst); break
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

static bool q4hc_batch_w31c(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_anchor & an, ggml_tensor * dst) {
    static const bool enabled = q4hc_env_int("GGML_HIP_Q4_HC_BATCH_W31C", 1) != 0;
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (!enabled || dev.cc != GGML_CUDA_CC_CDNA2 || dev.warp_size != 64 ||
        an.T < 2 || an.T > 8 || an.E != 2048 || an.H != 4 || an.R != 256 ||
        (an.Rout != 256 && an.Rout != 260) || an.w_down->type != an.w_up->type) {
        return false;
    }
    const uintptr_t al = (uintptr_t) an.w_down->data | (uintptr_t) an.w_up->data;
    switch (an.w_down->type) {
        case GGML_TYPE_BF16:
            if (an.w_down->nb[1] != 8192 * 2 || an.w_up->nb[1] != 256 * 2 || (al & 15) != 0) {
                return false;
            }
            q4hc_batch_tokens_w31c<GGML_TYPE_BF16>(ctx, an, dst);
            return true;
        case GGML_TYPE_Q8_0:
            if (an.w_down->nb[1] != 8192 / QK8_0 * sizeof(block_q8_0) ||
                an.w_up->nb[1] != 256 / QK8_0 * sizeof(block_q8_0) || (al & 3) != 0) {
                return false;
            }
            q4hc_batch_tokens_w31c<GGML_TYPE_Q8_0>(ctx, an, dst);
            return true;
        default:
            return false;
    }
}

#undef Q4W31C_UP_NTH
#undef Q4W31C_EB
#undef Q4W31C_UR
#endif
