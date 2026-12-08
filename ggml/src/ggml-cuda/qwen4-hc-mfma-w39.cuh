#pragma once

// ================================================================ Wave39 (GGML_HIP_Q4_HC_W39, default 0)
// FP32 MFMA (v_mfma_f32_16x16x4f32) versions of the batched qwen4 HC mix, T = 2..16, E = 2048, H = 4, R = 256,
// Rout = 256 / 260, Q8_0 or BF16 weights. Included by qwen4-hc-batch-w31c.cuh.
//
// MFMA operands, for lane = lk * 16 + lt (D = A B):  a = A[lt][lk],  b = B[lk][lt],  lane holds D[4 lk + v][lt], v = 0..3.
// A is the activation (lt = token), B the weights (lt = output row). One wave multiplies 16 rows x 256 columns in 64
// steps: the lane owns columns [64 lk, 64 lk + 64) of row lt, i.e. two whole Q8_0 blocks (68 bytes, dword aligned) or 128
// bytes of BF16, loads them once and decodes each weight once for all tokens. The sums over the columns happen in
// the MFMA: there are no per-token reductions.
//
// down (H * ceil(Rout / 16) = 68 blocks x 8 waves): block = 16 rows x one stream, wave = 256 columns.
//   The rms factor r of a (token, stream) is a common factor of the whole dot product, so the MFMAs run on x * gamma before
//   r is known and r is applied to the block's sum. That leaves one barrier in the kernel.
//   Token t of xn (and of the folded combine's output) is stored by row group t, not all of them by row group 0.
// up (E / 32 = 64 blocks x 8 waves): block = 32 columns x 4 streams, wave = 16 columns of one stream.
//
// Weights, rms, gamma, scale, silu, sigmoid and the mean use the expressions of the W31C kernels in fp32. The
// summation order differs and r is applied last, so results are equal up to fp32 rounding, not bit-identical.
// Partials: part[t][o][4] (one per stream); PC = 8 keeps the W31C layout (two per stream) for the down-only / up-only modes.

#define Q4W39_NTH 512

typedef float    q4w39_f4 __attribute__((ext_vector_type(4)));
typedef uint32_t q4w39_u4 __attribute__((ext_vector_type(4)));
typedef q4w39_u4 q4w39_u4_a4 __attribute__((aligned(4)));

// f(0), .., f(N - 1) with constant indices, so the arrays are split into registers before any loop pass runs
template <typename F, int... I>
static __device__ __forceinline__ void q4w39_each(std::integer_sequence<int, I...>, F && f) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, typename F> static __device__ __forceinline__ void q4w39_for(F && f) {
    q4w39_each(std::make_integer_sequence<int, N>{}, f);
}
#define Q4W39_FN(i) [&](auto i) __attribute__((always_inline))

// Nothing is scheduled across it (keeps the loads in issue order ahead of their uses); emits no instruction.
#define Q4W39_PIN()                      \
    do {                                 \
        asm volatile("" ::: "memory");   \
        __builtin_amdgcn_sched_barrier(0); \
    } while (0)

static __device__ __forceinline__ q4w39_f4 q4w39_mfma(const float a, const float b, const q4w39_f4 c) {
#if defined(AMD_MFMA_AVAILABLE)
    return __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, c, 0, 0, 0);
#else
    (void) a; (void) b;
    return c;  // never launched: q4hc_batch_w31c requires CDNA2
#endif
}

// v of lane L of this 16-lane row (row_newbcast, gfx90a)
template <int L> static __device__ __forceinline__ float q4w39_bcast(const float v) {
#if defined(AMD_MFMA_AVAILABLE)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x150 + L, 0xf, 0xf, true));
#else
    return v;
#endif
}

// whatever the registers hold, for lanes whose value is never used: zeroing 64 registers would delay the loads behind it
static __device__ __forceinline__ q4w39_f4 q4w39_any() {
    q4w39_f4 v;
    asm volatile("" : "=v"(v));
    return v;
}

// 64 consecutive weights of one row, starting at a multiple of 64
template <ggml_type WT> struct q4w39_w64;

template <> struct q4w39_w64<GGML_TYPE_Q8_0> {
    static constexpr int ROW_UP = 256 / QK8_0 * (int) sizeof(block_q8_0);
    static constexpr int ROW_DN = 8192 / QK8_0 * (int) sizeof(block_q8_0);
    static constexpr int BYTES  = 2 * (int) sizeof(block_q8_0);  // 17 dwords: { d, q[32] }, { d, q[32] }
    q4w39_u4 v[4];
    uint32_t l;
    __device__ __forceinline__ void load(const char * p) {
        q4w39_for<4>(Q4W39_FN(i) { v[i] = ((const q4w39_u4_a4 *) p)[i]; });
        l = ((const uint32_t *) p)[16];
    }
    template <int D> __device__ __forceinline__ uint32_t dw() const {
        if constexpr (D == 16) {
            return l;
        } else {
            return v[D >> 2][D & 3];
        }
    }
    template <int I> __device__ __forceinline__ float q() const {
        constexpr int o = I < 32 ? I + 2 : I + 4;
        return q4w10_byte<(o & 3)>(dw<(o >> 2)>());
    }
    template <int Q> __device__ __forceinline__ void get4(float (&w)[4]) const {  // weights 4 Q .. 4 Q + 3
        const float      d = q4hc_h2f(Q < 8 ? (dw<0>() & 0xffffu) : (dw<8>() >> 16));
        const q4w10_pair a = (q4w10_pair) { q<4 * Q + 0>(), q<4 * Q + 1>() } * (q4w10_pair) { d, d };
        const q4w10_pair b = (q4w10_pair) { q<4 * Q + 2>(), q<4 * Q + 3>() } * (q4w10_pair) { d, d };
        w[0] = a[0]; w[1] = a[1]; w[2] = b[0]; w[3] = b[1];
    }
};

template <> struct q4w39_w64<GGML_TYPE_BF16> {
    static constexpr int ROW_UP = 256 * 2;
    static constexpr int ROW_DN = 8192 * 2;
    static constexpr int BYTES  = 64 * 2;
    q4w39_u4 v[8];
    __device__ __forceinline__ void load(const char * p) {
        q4w39_for<8>(Q4W39_FN(i) { v[i] = ((const q4w39_u4 *) p)[i]; });
    }
    template <int Q> __device__ __forceinline__ void get4(float (&w)[4]) const {
        const uint32_t a = v[Q >> 1][2 * (Q & 1)];
        const uint32_t b = v[Q >> 1][2 * (Q & 1) + 1];
        w[0] = __uint_as_float(a << 16); w[1] = __uint_as_float(a & 0xffff0000u);
        w[2] = __uint_as_float(b << 16); w[3] = __uint_as_float(b & 0xffff0000u);
    }
};

// ---------------------------------------------------------------------------------------------------------------- down
struct q4w39_smem_down {
    q4w39_f4 acc[8][64];   // [wave][lane]: partial sums of tokens 4 lk .. 4 lk + 3, row lt
    float    ssq[16][8];   // [token][wave]
};

static __device__ __forceinline__ float q4w39_rms(const q4w39_smem_down & sm, const int t, const float eps) {
    const q4w39_f4 a = ((const q4w39_f4 *) sm.ssq[t])[0];
    const q4w39_f4 b = ((const q4w39_f4 *) sm.ssq[t])[1];
    const q4w39_f4 s = a + b;
    return rsqrtf(((s[0] + s[1]) + (s[2] + s[3])) / 2048.0f + eps);
}

// CF: x = res + bo * w(inj) is built here (the folded combine) and stored to cb.out instead of being loaded from a.x
template <ggml_type WT, bool CF>
static __device__ __forceinline__ void q4w39_down_role(const q4hc_down_args & a, const q4w32o_cmb_args & cb, const int T,
                                                       const int pc, const int bd, q4w39_smem_down & sm, float * part) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = tid >> 6;
    const int lt   = lane & 15;
    const int lk   = lane >> 4;
    const int sh   = bd & 3;  // H == 4
    const int rg   = bd >> 2;
    const int e0   = w * 256 + lk * 64;

    // ---- issue order == need order: activations, gamma, weights. Lanes lt >= T own no token: their x is never used.
    q4w39_f4 x[16], bo[CF ? 16 : 1];
    float    vinj = 0.0f;
    if (lt < T) {
        if constexpr (CF) {
            const q4w39_f4 * rp = (const q4w39_f4 *) (cb.res + lt * cb.res_s2 + sh * cb.res_s1 + e0);
            const q4w39_f4 * bp = (const q4w39_f4 *) (cb.bo + lt * cb.bo_s2 + e0);
            vinj = *(const float *) (cb.inj + lt * cb.inj_nb1 + sh * (int64_t) sizeof(float));
            q4w39_for<16>(Q4W39_FN(q) { x[q] = rp[q]; bo[q] = bp[q]; });
        } else {
            const q4w39_f4 * xp = (const q4w39_f4 *) (a.x + lt * a.x_s2 + sh * a.x_s1 + e0);
            q4w39_for<16>(Q4W39_FN(q) { x[q] = xp[q]; });
        }
    } else {
        q4w39_for<16>(Q4W39_FN(q) {
            x[q] = q4w39_any();
            if constexpr (CF) {
                bo[q] = q4w39_any();
            }
        });
    }
    // gamma[e0 + 4 q + c] is component c of lane lt == q: one load per lane, broadcast inside the 16-lane row
    const q4w39_f4 g = *(const q4w39_f4 *) (a.gamma + sh * 2048 + e0 + lt * 4);
    q4w39_w64<WT> wr;
    wr.load(a.W + (size_t) (unsigned) min(rg * 16 + lt, a.Rout - 1) * q4w39_w64<WT>::ROW_DN +
            (size_t) (unsigned) ((sh * 2048 + e0) / 64) * q4w39_w64<WT>::BYTES);
    Q4W39_PIN();

    if constexpr (CF) {
        const float cw = q4hc_cmb_w(vinj, cb.has_s1, cb.s1, cb.b1, cb.s2, cb.b2);
        q4w39_for<16>(Q4W39_FN(q) {  // x = fma(bo, w, res), as q4w32o_combine
            x[q] = __builtin_elementwise_fma(bo[q], (q4w39_f4) { cw, cw, cw, cw }, x[q]);
        });
        if (lt == rg && rg < T) {
            q4w39_f4 * op = (q4w39_f4 *) (cb.out + (size_t) (rg * 4 + sh) * 2048 + e0);
            q4w39_for<16>(Q4W39_FN(q) { op[q] = x[q]; });
        }
    }

    q4w10_pair ss = { 0.0f, 0.0f };
    q4w39_for<16>(Q4W39_FN(q) {
        ss = __builtin_elementwise_fma(x[q].xy, x[q].xy, ss);
        ss = __builtin_elementwise_fma(x[q].zw, x[q].zw, ss);
        x[q] = (q4w39_f4) { x[q][0] * q4w39_bcast<q>(g[0]), x[q][1] * q4w39_bcast<q>(g[1]),
                            x[q][2] * q4w39_bcast<q>(g[2]), x[q][3] * q4w39_bcast<q>(g[3]) };
    });
    float s = ss[0] + ss[1];
    s += q4w17_xor<16>(s);
    s += q4w17_xor<32>(s);
    if (lane < 16) {
        sm.ssq[lt][w] = s;
    }

    q4w39_f4 acc = { 0.0f, 0.0f, 0.0f, 0.0f };
    q4w39_for<16>(Q4W39_FN(q) {
        float wf[4];
        wr.template get4<q>(wf);
        q4w39_for<4>(Q4W39_FN(c) { acc = q4w39_mfma(x[q][(int) c], wf[c], acc); });
    });
    sm.acc[w][lane] = acc;
    __syncthreads();

    if (lt == rg && rg < T) {
        const float  r  = q4w39_rms(sm, rg, a.eps);
        q4w39_f4 *   np = (q4w39_f4 *) (a.xn + (size_t) rg * 8192 + sh * 2048 + e0);
        q4w39_for<16>(Q4W39_FN(q) { np[q] = x[q] * (q4w39_f4) { r, r, r, r }; });
    }
    const int t = 4 * lk + w;  // waves 0..3: one token each of the lane's four
    const int o = rg * 16 + lt;
    if (w < 4 && t < T && o < a.Rout) {
        float v = 0.0f;
        q4w39_for<8>(Q4W39_FN(i) { v += ((const float *) &sm.acc[i][lane])[w]; });
        v *= q4w39_rms(sm, t, a.eps);
        float * pp = part + ((size_t) (unsigned) (t * a.Rout + o)) * pc;
        if (pc == 4) {
            pp[sh] = v;
        } else {  // W31C layout: two chunks per stream
            pp[2 * sh]     = v;
            pp[2 * sh + 1] = 0.0f;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------ up
// MT: token capacity (4, 8, 16) >= T
template <int MT> struct q4w39_smem_up {
    q4w39_f4 los[MT][Q4W8_R / 4];  // silu(lo)
    q4w39_f4 gl[8][MT * 4];        // [wave][lane]: xn * sigmoid(u) of tokens 4 lk .. 4 lk + 3, column lt
};

template <int PC> static __device__ __forceinline__ float q4w39_psum(const q4w39_f4 (&p)[PC / 4]) {
    float v = 0.0f;
    q4w39_for<PC>(Q4W39_FN(i) { v += p[i >> 2][i & 3]; });
    return v;
}

template <ggml_type WT, int MT, int PC>
static __device__ __forceinline__ void q4w39_up_role(const q4hc_up_args & a, const q4w6_lo_args & w6, const int T, const int bu,
                                                     q4w39_smem_up<MT> & sm) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = tid >> 6;
    const int lt   = lane & 15;
    const int lk   = lane >> 4;
    const int row  = (w & 3) * 2048 + bu * 32 + (w >> 2) * 16 + lt;  // stream w & 3
    const int k0   = tid & 255;
    const int t0   = tid >> 8;

    q4w39_f4 p[MT / 2][PC / 4];
    q4w39_for<MT / 2>(Q4W39_FN(i) {
        const q4w39_f4 * pp = (const q4w39_f4 *) (w6.part + (size_t) (unsigned) (min(2 * i + t0, T - 1) * w6.Rout + k0) * PC);
        q4w39_for<PC / 4>(Q4W39_FN(h) { p[i][h] = pp[h]; });
    });
    float xn[4];
    q4w39_for<4>(Q4W39_FN(v) { xn[v] = a.xn[(size_t) (unsigned) min(4 * lk + v, T - 1) * 8192 + row]; });
    q4w39_w64<WT> wr;
    wr.load(a.W + (size_t) (unsigned) row * q4w39_w64<WT>::ROW_UP + lk * q4w39_w64<WT>::BYTES);
    Q4W39_PIN();

    q4w39_for<MT / 2>(Q4W39_FN(i) {
        const int   t = 2 * i + t0;
        const float l = w6.s_lo * q4w39_psum<PC>(p[i]) + w6.b_lo;
        ((float *) sm.los[t])[k0] = q4hc_silu(l);
        if (bu == t && t < T) {
            w6.lo[t * w6.lo_ld + k0] = l;
        }
    });
    if (bu == 16) {  // the inject rows
        const int nx = w6.Rout - Q4W8_R;
        if (tid < T * nx) {
            const int t = tid / nx;
            const int i = Q4W8_R + (tid - t * nx);
            const q4w39_f4 * pp = (const q4w39_f4 *) (w6.part + (size_t) (unsigned) (t * w6.Rout + i) * PC);
            q4w39_f4 q[PC / 4];
            q4w39_for<PC / 4>(Q4W39_FN(h) { q[h] = pp[h]; });
            w6.lo[t * w6.lo_ld + i] = w6.s_lo * q4w39_psum<PC>(q) + w6.b_lo;
        }
    }
    __syncthreads();

    const q4w39_f4 * ls = sm.los[lt & (MT - 1)] + lk * 16;
    q4w39_f4 acc = { 0.0f, 0.0f, 0.0f, 0.0f };
    q4w39_for<16>(Q4W39_FN(q) {
        const q4w39_f4 x = ls[q];
        float wf[4];
        wr.template get4<q>(wf);
        q4w39_for<4>(Q4W39_FN(c) { acc = q4w39_mfma(x[(int) c], wf[c], acc); });
    });
    if (lk < MT / 4) {
        q4w39_f4 gv;
        q4w39_for<4>(Q4W39_FN(v) { gv[(int) v] = __fmul_rn(xn[v], q4hc_sigmoid(acc[(int) v])); });
        sm.gl[w][lane] = gv;
    }
    __syncthreads();

    const int t = tid >> 5;
    if (t < T) {  // MEAN_D1 over the streams
        const int el  = tid & 31;
        float     sum = 0.0f;
        q4w39_for<4>(Q4W39_FN(s) {
            sum = __fadd_rn(sum, ((const float *) &sm.gl[(el >> 4) * 4 + s][(t >> 2) * 16 + (el & 15)])[t & 3]);
        });
        a.dst[t * a.dst_ld + bu * 32 + el] = sum / 4.0f;
    }
}

// At most one block per CU and two waves per SIMD, so up to 256 VGPRs cost no occupancy.
template <ggml_type WT, bool CF>
__launch_bounds__(Q4W39_NTH) __attribute__((amdgpu_waves_per_eu(2))) static __global__
void k_q4hc_batch_down_w39m(const q4hc_down_args a, const q4w32o_cmb_args cb, float * part, const int T, const int pc) {
    __shared__ q4w39_smem_down sm;
    q4w39_down_role<WT, CF>(a, cb, T, pc, blockIdx.x, sm, part);
}

template <ggml_type WT, int MT, int PC>
__launch_bounds__(Q4W39_NTH) __attribute__((amdgpu_waves_per_eu(2))) static __global__
void k_q4hc_batch_up_w39m(const q4hc_up_args a, const q4w6_lo_args lo, const int T) {
    __shared__ q4w39_smem_up<MT> sm;
    q4w39_up_role<WT, MT, PC>(a, lo, T, blockIdx.x, sm);
}

// ------------------------------------------------------------------------------------------------------------------ host
template <ggml_type WT>
static void q4w39_launch_down(const q4hc_down_args & da, const q4w32o_cmb_args * cb, float * part, const int T, const int pc,
                              cudaStream_t stream) {
    const unsigned nd = (unsigned) (4 * ((da.Rout + 15) / 16));
    if (cb) {
        k_q4hc_batch_down_w39m<WT, true><<<nd, Q4W39_NTH, 0, stream>>>(da, *cb, part, T, pc);
    } else {
        k_q4hc_batch_down_w39m<WT, false><<<nd, Q4W39_NTH, 0, stream>>>(da, q4w32o_cmb_args{}, part, T, pc);
    }
}

template <ggml_type WT, int PC>
static void q4w39_launch_up(const q4hc_up_args & ua, const q4w6_lo_args & la, const int T, cudaStream_t stream) {
    constexpr unsigned nu = 2048 / 32;
    if (T <= 4) {
        k_q4hc_batch_up_w39m<WT, 4, PC><<<nu, Q4W39_NTH, 0, stream>>>(ua, la, T);
    } else if (T <= 8) {
        k_q4hc_batch_up_w39m<WT, 8, PC><<<nu, Q4W39_NTH, 0, stream>>>(ua, la, T);
    } else if constexpr (PC == 4) {
        k_q4hc_batch_up_w39m<WT, 16, PC><<<nu, Q4W39_NTH, 0, stream>>>(ua, la, T);
    } else {
        GGML_ABORT("q4w39 up: T=%d with W31C partials", T);
    }
}
