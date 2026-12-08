#pragma once

// ================================================================ Wave39 (GGML_HIP_Q4_HC_W39, default 0)
// FP32 MFMA (v_mfma_f32_16x16x4f32) versions of the batched qwen4 HC mix, T = 2..16, E = 2048, H = 4, R = 256,
// Rout = 256 / 260, Q8_0 or BF16 weights. Included by qwen4-hc-batch-w31c.cuh.
//
// MFMA operands, for lane = lk * 16 + lt (D = A B):  a = A[lt][lk],  b = B[lk][lt],  lane holds D[4 lk + v][lt], v = 0..3.
// A is the activation (lt = token), B the weights (lt = output row). One wave multiplies 16 rows x 256 columns, the lane
// owns 64 columns of row lt and decodes each weight once for all tokens. The sums over the columns happen in the MFMA.
//
// v2 memory access: in the MFMA layout adjacent lanes are different tokens / rows, so loading straight into it is one L1 access per
// lane, and each 64-byte line is touched by up to four instructions (8 waves x 64 live lines do not fit in the 16 KB L1).
// Instead a wave loads its data in memory order (lane i = 16 bytes at 16 i: four adjacent lanes share a line, every line is
// touched once) and transposes it through its own 4352 bytes of LDS. All LDS rows have a stride of 16 bytes mod 128, so eight
// adjacent lanes always hit all 32 banks, both when writing along a row and when reading down a column.
// The transposes need no barrier: the LDS instructions of one wave execute in order (Q4W39_WAVE_ORDER).
//
// down (H * ceil(Rout / 16) = 68 blocks x 8 waves): block = 16 rows x one stream, wave = 256 columns.
//   The rms factor r of a (token, stream) is a common factor of the whole dot product, so the MFMAs run on x * gamma before
//   r is known and r is applied to the block's sum. That leaves one barrier in the kernel.
//   Token t of xn (and of the folded combine's output) is stored by row group t, not all of them by row group 0.
// up (E / 32 = 64 blocks x 8 waves): block = 32 columns x 4 streams, wave = 16 columns of one stream.
//
// Weights, rms, gamma, scale, silu, sigmoid and the mean use the expressions of the W31C kernels in fp32. The
// summation order differs and r is applied last, so results are equal up to fp32 rounding, not bit-identical.
// BK (mode 5, BF16 weights only): v_mfma_f32_16x16x16bf16_1k, four columns per lane and MFMA, but the activations are rounded to BF16.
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

// Orders this wave's LDS writes before its later LDS reads (and vice versa). Every lane of the wave must execute it.
#define Q4W39_WAVE_ORDER() Q4W39_PIN()

// v of lane L of this 16-lane row (row_newbcast, gfx90a)
template <int L> static __device__ __forceinline__ float q4w39_bcast(const float v) {
#if defined(AMD_MFMA_AVAILABLE)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x150 + L, 0xf, 0xf, true));
#else
    return v;
#endif
}

typedef uint32_t q4w39_u2 __attribute__((ext_vector_type(2)));
typedef short q4w39_s4 __attribute__((__vector_size__(8)));

// four BF16 columns per lane: 16 columns per MFMA
static __device__ __forceinline__ q4w39_f4 q4w39_mfma_bf16(const q4w39_u2 a, const q4w39_u2 b, const q4w39_f4 c) {
#if defined(AMD_MFMA_AVAILABLE)
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(__builtin_bit_cast(q4w39_s4, a), __builtin_bit_cast(q4w39_s4, b), c, 0, 0, 0);
#else
    (void) a; (void) b;
    return c;
#endif
}

// two fp32 -> two BF16, round to nearest (ties away from zero)
static __device__ __forceinline__ uint32_t q4w39_bf16x2(const float lo, const float hi) {
    return ((__float_as_uint(lo) + 0x8000u) >> 16) | ((__float_as_uint(hi) + 0x8000u) & 0xffff0000u);
}

// whatever the registers hold, for lanes whose value is never used: zeroing 64 registers would delay the loads behind it
static __device__ __forceinline__ q4w39_f4 q4w39_any() {
    q4w39_f4 v;
    asm volatile("" : "=v"(v));
    return v;
}

// Signed byte B -> float. Not q4w10_byte: that is inline asm, which LLVM's hazard recognizer skips, and gfx90a does not interlock
// a VALU write to the SrcC / vDst registers of an MFMA in flight. No asm that emits instructions may be used next to the MFMAs.
template <int B> static __device__ __forceinline__ float q4w39_byte(const uint32_t q) {
    return (float) ((int32_t) (q << (24 - 8 * B)) >> 24);
}

// LDS of one wave for the transposes: 16 rows of 17 x 16 bytes
#define Q4W39_STQ 17
struct q4w39_stage {
    q4w39_u4 b[16 * Q4W39_STQ];
};

// The 16 x 256 weights of a wave. load(): memory order, rowp(r) = first byte of row r (0..15) of the wave's 256 columns.
// turn(): through the LDS into the MFMA layout, 64 weights of row lt per lane. get4<Q>(): weights of column group
// quad(lk, Q) = columns 4 quad .. 4 quad + 3. owner(i): the (lk, Q) with quad(lk, Q) == i.
template <ggml_type WT> struct q4w39_w64;

template <> struct q4w39_w64<GGML_TYPE_Q8_0> {
    static constexpr int ROW_UP = 256 / QK8_0 * (int) sizeof(block_q8_0);
    static constexpr int ROW_DN = 8192 / QK8_0 * (int) sizeof(block_q8_0);
    static constexpr int BYTES  = 256 / QK8_0 * (int) sizeof(block_q8_0);  // 272 = 17 x 16 per row: 4.25 loads per lane
    q4w39_u4 v[5];
    uint32_t l;
    static __device__ __forceinline__ int quad(const int lk, const int q) { return lk * 16 + q; }
    static __device__ __forceinline__ void owner(const int i, int & lk, int & q) { lk = i >> 4; q = i & 15; }
    template <typename F> __device__ __forceinline__ void load(const int lane, F && rowp) {
        const auto at = [&](const int n) __attribute__((always_inline)) {
            const int r = (n * 241) >> 12;  // n / 17 for n < 272
            return *(const q4w39_u4 *) (rowp(r) + (n - r * Q4W39_STQ) * 16);
        };
        q4w39_for<4>(Q4W39_FN(j) { v[j] = at(j * 64 + lane); });
        if (lane < 16) {
            v[4] = at(256 + lane);
        } else {
            v[4] = __builtin_bit_cast(q4w39_u4, q4w39_any());
        }
    }
    __device__ __forceinline__ void turn(q4w39_stage & st, const int lane) {
        q4w39_for<4>(Q4W39_FN(j) { st.b[j * 64 + lane] = v[j]; });
        if (lane < 16) {
            st.b[256 + lane] = v[4];
        }
        Q4W39_WAVE_ORDER();
        const char * p = (const char *) st.b + (lane & 15) * BYTES + (lane >> 4) * (BYTES / 4);
        q4w39_for<4>(Q4W39_FN(i) { v[i] = ((const q4w39_u4_a4 *) p)[i]; });  // 17 dwords: { d, q[32] }, { d, q[32] }
        l = ((const uint32_t *) p)[16];
        Q4W39_WAVE_ORDER();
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
        return q4w39_byte<(o & 3)>(dw<(o >> 2)>());
    }
    template <int Q> __device__ __forceinline__ void get4(float (&w)[4]) const {
        const float      d = q4hc_h2f(Q < 8 ? (dw<0>() & 0xffffu) : (dw<8>() >> 16));
        const q4w10_pair a = (q4w10_pair) { q<4 * Q + 0>(), q<4 * Q + 1>() } * (q4w10_pair) { d, d };
        const q4w10_pair b = (q4w10_pair) { q<4 * Q + 2>(), q<4 * Q + 3>() } * (q4w10_pair) { d, d };
        w[0] = a[0]; w[1] = a[1]; w[2] = b[0]; w[3] = b[1];
    }
};

template <> struct q4w39_w64<GGML_TYPE_BF16> {
    static constexpr int ROW_UP = 256 * 2;
    static constexpr int ROW_DN = 8192 * 2;
    static constexpr int BYTES  = 256 * 2;
    q4w39_u4 v[8];  // [0..3]: columns 0..127, [4..7]: columns 128..255
    static __device__ __forceinline__ int quad(const int lk, const int q) { return (q >> 3) * 32 + lk * 8 + (q & 7); }
    static __device__ __forceinline__ void owner(const int i, int & lk, int & q) { lk = (i >> 3) & 3; q = (i >> 5) * 8 + (i & 7); }
    template <typename F> __device__ __forceinline__ void load(const int lane, F && rowp) {
        q4w39_for<4>(Q4W39_FN(g) {
            const q4w39_u4 * p = (const q4w39_u4 *) (rowp(g * 4 + (lane >> 4)) + (lane & 15) * 16);
            v[g]     = p[0];
            v[4 + g] = p[16];
        });
    }
    __device__ __forceinline__ void turn(q4w39_stage & st, const int lane) {
        q4w39_for<2>(Q4W39_FN(h) {
            q4w39_for<4>(Q4W39_FN(g) { st.b[(g * 4 + (lane >> 4)) * Q4W39_STQ + (lane & 15)] = v[h * 4 + g]; });
            Q4W39_WAVE_ORDER();
            const q4w39_u4 * p = st.b + (lane & 15) * Q4W39_STQ + (lane >> 4) * 4;
            q4w39_for<4>(Q4W39_FN(m) { v[h * 4 + m] = p[m]; });
            Q4W39_WAVE_ORDER();
        });
    }
    template <int D> __device__ __forceinline__ uint32_t dw() const { return v[D >> 2][D & 3]; }  // two weights
    template <int Q> __device__ __forceinline__ void get4(float (&w)[4]) const {
        const uint32_t a = dw<2 * Q>();
        const uint32_t b = dw<2 * Q + 1>();
        w[0] = __uint_as_float(a << 16); w[1] = __uint_as_float(a & 0xffff0000u);
        w[2] = __uint_as_float(b << 16); w[3] = __uint_as_float(b & 0xffff0000u);
    }
};

// acc += the four columns of group Q
template <int Q, bool BK, ggml_type WT>
static __device__ __forceinline__ void q4w39_mul4(const q4w39_f4 & x, const q4w39_w64<WT> & wr, q4w39_f4 & acc) {
    if constexpr (BK) {
        static_assert(WT == GGML_TYPE_BF16, "q4w39 BK");
        acc = q4w39_mfma_bf16((q4w39_u2) { q4w39_bf16x2(x[0], x[1]), q4w39_bf16x2(x[2], x[3]) },
                              (q4w39_u2) { wr.template dw<2 * Q>(), wr.template dw<2 * Q + 1>() }, acc);
    } else {
        float wf[4];
        wr.template get4<Q>(wf);
        q4w39_for<4>(Q4W39_FN(c) { acc = q4w39_mfma(x[(int) c], wf[c], acc); });
    }
}

// ---------------------------------------------------------------------------------------------------------------- down
struct q4w39_smem_down {
    q4w39_stage st[8];     // [wave]
    q4w39_f4    acc[8][64];  // [wave][lane]: partial sums of tokens 4 lk .. 4 lk + 3, row lt
    float       ssq[16][8];  // [token][wave]
};

static __device__ __forceinline__ float q4w39_rms(const q4w39_smem_down & sm, const int t, const float eps) {
    const q4w39_f4 a = ((const q4w39_f4 *) sm.ssq[t])[0];
    const q4w39_f4 b = ((const q4w39_f4 *) sm.ssq[t])[1];
    const q4w39_f4 s = a + b;
    return rsqrtf(((s[0] + s[1]) + (s[2] + s[3])) / 2048.0f + eps);
}

// v[t] = x * gamma of token t, columns 4 lane .. 4 lane + 3  ->  o[Q] = token lt, column group quad(lk, Q).
// MT / 4 rounds of 64 / MT groups per lane, so that a round fits in the stage. Lanes lt >= MT own no token.
template <ggml_type WT, int MT>
static __device__ __forceinline__ void q4w39_turn_x(const q4w39_f4 (&v)[MT], q4w39_f4 (&o)[16], q4w39_stage & st, const int lane) {
    constexpr int NQ = 64 / MT;
    constexpr int LD = 4 * NQ + 1;
    static_assert(MT * LD <= 16 * Q4W39_STQ, "q4w39 stage");
    const int lt = lane & 15;
    const int lk = lane >> 4;
    int ok, oq;
    q4w39_w64<WT>::owner(lane, ok, oq);
    q4w39_f4 * b = (q4w39_f4 *) st.b;
    q4w39_for<MT / 4>(Q4W39_FN(h) {
        if (oq / NQ == h) {
            q4w39_for<MT>(Q4W39_FN(t) { b[t * LD + ok * NQ + oq % NQ] = v[t]; });
        }
        Q4W39_WAVE_ORDER();
        if (lt < MT) {
            q4w39_for<NQ>(Q4W39_FN(m) { o[h * NQ + m] = b[lt * LD + lk * NQ + m]; });
        } else {
            q4w39_for<NQ>(Q4W39_FN(m) { o[h * NQ + m] = q4w39_any(); });
        }
        Q4W39_WAVE_ORDER();
    });
}

// MT: token capacity (4, 8, 16) >= T
// CF: x = res + bo * w(inj) is built here (the folded combine) and stored to cb.out instead of being loaded from a.x
template <ggml_type WT, bool CF, int MT, bool BK>
static __device__ __forceinline__ void q4w39_down_role(const q4hc_down_args & a, const q4w32o_cmb_args & cb, const int T,
                                                       const int pc, const int bd, q4w39_smem_down & sm, float * part) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = tid >> 6;
    const int lt   = lane & 15;
    const int lk   = lane >> 4;
    const int sh   = bd & 3;  // H == 4
    const int rg   = bd >> 2;
    const int e0   = w * 256 + lane * 4;

    // ---- issue order == need order: activations, gamma, weights
    q4w39_f4 x[MT], bo[CF ? MT : 1];
    float    cw = 0.0f;
    if constexpr (CF) {  // lane lt: the combine weight of token lt, broadcast inside the 16-lane row below
        cw = *(const float *) (cb.inj + min(lt, T - 1) * cb.inj_nb1 + sh * (int64_t) sizeof(float));
    }
    q4w39_for<MT>(Q4W39_FN(i) {
        const int t = min((int) i, T - 1);
        if constexpr (CF) {
            x[i]  = *(const q4w39_f4 *) (cb.res + t * cb.res_s2 + sh * cb.res_s1 + e0);
            bo[i] = *(const q4w39_f4 *) (cb.bo + t * cb.bo_s2 + e0);
        } else {
            x[i] = *(const q4w39_f4 *) (a.x + t * a.x_s2 + sh * a.x_s1 + e0);
        }
    });
    const q4w39_f4 g = *(const q4w39_f4 *) (a.gamma + sh * 2048 + e0);
    q4w39_w64<WT> wr;
    const char * wp = a.W + (size_t) (unsigned) (sh * 8 + w) * q4w39_w64<WT>::BYTES;
    wr.load(lane, [&](const int r) __attribute__((always_inline)) {
        return wp + (size_t) (unsigned) min(rg * 16 + r, a.Rout - 1) * q4w39_w64<WT>::ROW_DN;
    });
    Q4W39_PIN();

    if constexpr (CF) {
        cw = q4hc_cmb_w(cw, cb.has_s1, cb.s1, cb.b1, cb.s2, cb.b2);
    }
    q4w39_f4 xr = { 0.0f, 0.0f, 0.0f, 0.0f };  // x * gamma of token rg, which this block stores
    float    ss[MT];
    q4w39_for<MT>(Q4W39_FN(t) {
        if constexpr (CF) {  // x = fma(bo, w, res), as q4w32o_combine
            const float c = q4w39_bcast<t>(cw);
            x[t] = __builtin_elementwise_fma(bo[t], (q4w39_f4) { c, c, c, c }, x[t]);
            if (t == rg && rg < T) {
                *(q4w39_f4 *) (cb.out + (size_t) (rg * 4 + sh) * 2048 + e0) = x[t];
            }
        }
        q4w10_pair s = x[t].xy * x[t].xy;
        s = __builtin_elementwise_fma(x[t].zw, x[t].zw, s);
        ss[t] = s[0] + s[1];
        x[t] *= g;
        if (t == rg) {
            xr = x[t];
        }
    });
    // recursive halving: lane & (MT - 1) ends up with the sum of that token
    if constexpr (MT >= 16) { q4w17_halve<8, 16, true>(ss, lane); }
    if constexpr (MT >= 8)  { q4w17_halve<4, 8, true>(ss, lane); }
    q4w17_halve<2, 4, true>(ss, lane);
    q4w17_halve<1, 2, true>(ss, lane);
    float s = ss[0];
    if constexpr (MT < 8)  { s += q4w17_xor<4>(s); }
    if constexpr (MT < 16) { s += q4w17_xor<8>(s); }
    s += q4w17_xor<16>(s);
    s += q4w17_xor<32>(s);
    if (lane < MT) {
        sm.ssq[lane][w] = s;
    }

    q4w39_f4 xt[16];
    q4w39_turn_x<WT, MT>(x, xt, sm.st[w], lane);
    wr.turn(sm.st[w], lane);
    q4w39_f4 acc = { 0.0f, 0.0f, 0.0f, 0.0f };
    q4w39_for<16>(Q4W39_FN(q) { q4w39_mul4<q, BK>(xt[q], wr, acc); });
    sm.acc[w][lane] = acc;
    __syncthreads();

    if (rg < T) {
        const float r = q4w39_rms(sm, rg, a.eps);
        *(q4w39_f4 *) (a.xn + (size_t) rg * 8192 + sh * 2048 + e0) = xr * (q4w39_f4) { r, r, r, r };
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
template <int MT> struct q4w39_smem_up {
    q4w39_stage st[8];             // [wave]
    q4w39_f4 los[MT][Q4W8_R / 4 + 1];  // silu(lo); + 1: lanes lt = 0..7 read eight tokens from eight different bank groups
    q4w39_f4 gl[8][MT * 4];        // [wave][lane]: xn * sigmoid(u) of tokens 4 lk .. 4 lk + 3, column lt
};

template <int PC> static __device__ __forceinline__ float q4w39_psum(const q4w39_f4 (&p)[PC / 4]) {
    float v = 0.0f;
    q4w39_for<PC>(Q4W39_FN(i) { v += p[i >> 2][i & 3]; });
    return v;
}

template <ggml_type WT, int MT, int PC, bool BK>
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
    const char * wp = a.W + (size_t) (unsigned) (row - lt) * q4w39_w64<WT>::ROW_UP;
    wr.load(lane, [&](const int r) __attribute__((always_inline)) { return wp + r * q4w39_w64<WT>::ROW_UP; });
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

    wr.turn(sm.st[w], lane);
    const q4w39_f4 * ls = sm.los[lt & (MT - 1)];
    q4w39_f4 acc = { 0.0f, 0.0f, 0.0f, 0.0f };
    q4w39_for<16>(Q4W39_FN(q) { q4w39_mul4<q, BK>(ls[q4w39_w64<WT>::quad(lk, q)], wr, acc); });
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

// The LDS size (> 32 KB) keeps it at one block per CU, i.e. two waves per SIMD: up to 256 VGPRs cost no occupancy.
template <ggml_type WT, bool CF, int MT, bool BK>
__launch_bounds__(Q4W39_NTH) __attribute__((amdgpu_waves_per_eu(2))) static __global__
void k_q4hc_batch_down_w39m(const q4hc_down_args a, const q4w32o_cmb_args cb, float * part, const int T, const int pc) {
    __shared__ q4w39_smem_down sm;
    q4w39_down_role<WT, CF, MT, BK>(a, cb, T, pc, blockIdx.x, sm, part);
}

template <ggml_type WT, int MT, int PC, bool BK>
__launch_bounds__(Q4W39_NTH) __attribute__((amdgpu_waves_per_eu(2))) static __global__
void k_q4hc_batch_up_w39m(const q4hc_up_args a, const q4w6_lo_args lo, const int T) {
    __shared__ q4w39_smem_up<MT> sm;
    q4w39_up_role<WT, MT, PC, BK>(a, lo, T, blockIdx.x, sm);
}

// ------------------------------------------------------------------------------------------------------------------ host
template <ggml_type WT, int MT, bool BK>
static void q4w39_launch_down_mt(const q4hc_down_args & da, const q4w32o_cmb_args * cb, float * part, const int T, const int pc,
                                 cudaStream_t stream) {
    const unsigned nd = (unsigned) (4 * ((da.Rout + 15) / 16));
    if (cb) {
        k_q4hc_batch_down_w39m<WT, true, MT, BK><<<nd, Q4W39_NTH, 0, stream>>>(da, *cb, part, T, pc);
    } else {
        k_q4hc_batch_down_w39m<WT, false, MT, BK><<<nd, Q4W39_NTH, 0, stream>>>(da, q4w32o_cmb_args{}, part, T, pc);
    }
}

template <ggml_type WT, bool BK = false>
static void q4w39_launch_down(const q4hc_down_args & da, const q4w32o_cmb_args * cb, float * part, const int T, const int pc,
                              cudaStream_t stream) {
    if (T <= 4) {
        q4w39_launch_down_mt<WT, 4, BK>(da, cb, part, T, pc, stream);
    } else if (T <= 8) {
        q4w39_launch_down_mt<WT, 8, BK>(da, cb, part, T, pc, stream);
    } else {
        q4w39_launch_down_mt<WT, 16, BK>(da, cb, part, T, pc, stream);
    }
}

template <ggml_type WT, int PC, bool BK = false>
static void q4w39_launch_up(const q4hc_up_args & ua, const q4w6_lo_args & la, const int T, cudaStream_t stream) {
    constexpr unsigned nu = 2048 / 32;
    if (T <= 4) {
        k_q4hc_batch_up_w39m<WT, 4, PC, BK><<<nu, Q4W39_NTH, 0, stream>>>(ua, la, T);
    } else if (T <= 8) {
        k_q4hc_batch_up_w39m<WT, 8, PC, BK><<<nu, Q4W39_NTH, 0, stream>>>(ua, la, T);
    } else if constexpr (PC == 4) {
        k_q4hc_batch_up_w39m<WT, 16, PC, BK><<<nu, Q4W39_NTH, 0, stream>>>(ua, la, T);
    } else {
        GGML_ABORT("q4w39 up: T=%d with W31C partials", T);
    }
}
