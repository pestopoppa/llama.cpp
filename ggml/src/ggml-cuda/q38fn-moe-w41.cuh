#pragma once

// Wave 41 (GGML_HIP_Q38FN_W41, default 2, 0 = off): Q38FN routed MoE for gfx90a, 1..32 tokens, top-10.
//   1: q38fn_w41_gu, IQ3_S fused gate + up + SwiGLU, K = 2560, N = 640.
//   2: 1 and q38fn_w41_dn, IQ4_NL down, K = 640, N = 2560.
// LLAMA_SPLIT_MODE_TENSOR splits the 640: gate + up take any multiple of 64 rows, down takes K = 320 (2 devices).
// GGML_HIP_Q38FN_W41_T1  (default 1, 0 = off): also T = 1.
// GGML_HIP_Q38FN_W41_T32 (default 1, 0 = off): also T = 9..32.
// GGML_HIP_Q38FN_W41_OPT (default auto: 0 at T = 1, 1 at T >= 2): 1 = twice the rows per workgroup.
//
// One wave per workgroup, no pair list: the lowest (token, slot) entry that selected an expert serves all of its entries.
// Both rows split into 1.25 blocks per lane, so no lane idles. Weights are loaded and decoded once into VGPRs.
//   IQ3_S  (80 groups of 32 weights): lane L takes group L and the 8 weights L & 3 of group 64 + (L >> 2).
//   IQ4_NL (20 blocks of 32 weights): 16 lanes per row. Lane l takes block l and dword l & 3 of block 16 + (l >> 2).
//          (10 blocks, K = 320):       8 lanes per row. Lane l takes block l and dword l & 3 of block  8 + (l >> 2).
// The scales and the last groups are loaded one dword per lane and broadcast within quads (a quad never spans two blocks).
//
// Included by mmq-q8-m1.cu after q4k-moe-w40.cuh (its helpers are reused). With Q4W40_CPU_EMULATE: lane math only.

#include "q4k-moe-w40.cuh"

#ifdef Q4W40_CPU_EMULATE
#define Q38W41_M inline
#else
#define Q38W41_M __device__ __forceinline__
#endif

#define Q38W41_E     2560
#define Q38W41_F     640
#define Q38W41_TOPK  10
#define Q38W41_MAX_T 32
#define Q38W41_I3_BLOCK 110  // sizeof(block_iq3_s): d 0, qs 2, qh 66, signs 74, scales 106
#define Q38W41_NL_BLOCK 18   // sizeof(block_iq4_nl): d 0, qs 2
#define Q38W41_I3_ROW (Q38W41_E / 256 * Q38W41_I3_BLOCK)
#define Q38W41_NL_ROW(K) ((K) / 32 * Q38W41_NL_BLOCK)
#define Q38W41_NL_LANES(K) ((K) / 40)  // lanes per row: 1.25 blocks each

// ---------------------------------------------------------------- lane math, shared with the CPU check

#if defined(Q4W40_CPU_EMULATE) || defined(__gfx90a__)
template <typename T>
Q4W40_D T q38w41_load(const char * p) {  // any alignment
    T r;
    __builtin_memcpy(&r, p, sizeof(T));
    return r;
}

// Decoded weights of one row on one lane: a whole group of 32 and 8 weights of a shared group.
struct q38w41_row {
    int32_t w[8], t[2];
    float   s, ts;
};

struct q38w41_act {
    q4w40_i4 a0, a1;
    int32_t  t[2];
    float    d, td;
};

// Block of the activation vector, and block / part of the shared group.
Q4W40_D int q38w41_i3_tail(const int L) { return 64 + (L >> 2); }
template <int LANES>
Q4W40_D int q38w41_nl_tail(const int l) { return LANES + (l >> 2); }

template <bool IQ3, int LANES = 64>
Q4W40_D q38w41_act q38w41_load_act(const q4w40_q8 * y, const int l) {
    q38w41_act r;
    const q4w40_q8 * m = y + l;
    const q4w40_q8 * t = y + (IQ3 ? q38w41_i3_tail(l) : q38w41_nl_tail<LANES>(l));
    const uint32_t ds = m->ds, tds = t->ds;
    const int u = l & 3;
    r.a0 = q4w40_load4(m->qs);
    r.a1 = q4w40_load4(m->qs + 4);
    r.t[0] = t->qs[IQ3 ? 2 * u : u];
    r.t[1] = t->qs[IQ3 ? 2 * u + 1 : u + 4];
    r.d  = q4w40_h2f(ds);
    r.td = q4w40_h2f(tds);
    return r;
}

Q4W40_D float q38w41_dot(const q38w41_row & w, const q38w41_act & a) {
    int32_t p = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p = q4w40_sdot4(w.w[i],     a.a0[i], p);
        p = q4w40_sdot4(w.w[i + 4], a.a1[i], p);
    }
    const int32_t q = q4w40_sdot4(w.t[1], a.t[1], q4w40_sdot4(w.t[0], a.t[0], 0));
    return w.s * a.d * (float) p + w.ts * a.td * (float) q;
}

// ---- IQ3_S
struct q38w41_i3_raw {
    uint32_t q0, q1, sg;  // qs and signs of group L
    uint32_t c;           // by L & 3: qh dword, scales dword, d, d
    uint32_t a;           // shared group, by L & 3: qs 0..3, qs 4..7, signs, d
    uint32_t b;           // shared group, by L & 1: qh byte, scale byte
};
struct q38w41_i3_quad {
    uint32_t c0, c1, c2, a0, a1, a2, a3, b0, b1;
};

// p: the row, uniform.
Q4W40_D q38w41_i3_raw q38w41_i3_load(const char * p, const int L) {
    q38w41_i3_raw r;
    const uint32_t g = L & 7, u = L & 3, sb = (L >> 3) * Q38W41_I3_BLOCK;
    const uint32_t tg = (L >> 2) & 7, tsb = (8 + (L >> 5)) * Q38W41_I3_BLOCK;
    const uint64_t q = q38w41_load<uint64_t>(p + (size_t) (sb + 2 + 8 * g));
    r.q0 = (uint32_t) q;
    r.q1 = (uint32_t) (q >> 32);
    r.sg = q38w41_load<uint32_t>(p + (size_t) (sb + 74 + 4 * g));
    r.c  = q38w41_load<uint32_t>(p + (size_t) (sb + (u == 0 ? 66 + (g & 4) : u == 1 ? 106u : 0u)));
    r.a  = q38w41_load<uint32_t>(p + (size_t) (tsb + (u == 0 ? 2 + 8 * tg : u == 1 ? 6 + 8 * tg : u == 2 ? 74 + 4 * tg : 0u)));
    r.b  = *(const uint8_t *) (p + (size_t) (tsb + ((u & 1) ? 106 + (tg >> 1) : 66 + tg)));
    return r;
}

// Negates the bytes of g whose bit is set in the low 4 bits of s. Grid bytes are in 1..15: no carry between bytes.
Q4W40_D int32_t q38w41_signs(const uint32_t g, const uint32_t s) {
    const uint32_t b = ((s & 15u) * 0x00204081u) & 0x01010101u;
    return (int32_t) ((g ^ ((b << 8) - b)) + b);
}

Q4W40_D q38w41_row q38w41_i3_decode(const q38w41_i3_raw & r, const q38w41_i3_quad & q, const int L, const uint32_t * grid) {
    q38w41_row o;
    const uint32_t g = L & 7, u = L & 3, tg = (L >> 2) & 7;
    const uint32_t qh = (q.c0 >> (8 * u)) & 255u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t qs = i < 4 ? r.q0 : r.q1;
        const uint32_t ix = ((qs >> (8 * (i & 3))) & 255u) | (((qh >> i) & 1u) << 8);
        o.w[i] = q38w41_signs(grid[ix], r.sg >> (4 * i));
    }
    o.s = q4w40_h2f(q.c2) * (float) (int) (1 + 2 * ((q.c1 >> (4 * g)) & 15u));
    const uint32_t tq = (u & 2 ? q.a1 : q.a0) >> (16 * (u & 1));
    const uint32_t th = q.b0 >> (2 * u), ts = q.a2 >> (8 * u);
    o.t[0] = q38w41_signs(grid[(tq & 255u) | ((th & 1u) << 8)], ts);
    o.t[1] = q38w41_signs(grid[((tq >> 8) & 255u) | ((th & 2u) << 7)], ts >> 4);
    o.ts = q4w40_h2f(q.a3) * (float) (int) (1 + 2 * ((q.b1 >> (4 * (tg & 1))) & 15u));
    return o;
}

// ---- IQ4_NL
struct q38w41_nl_raw {
    q4w40_i4 q;
    uint32_t d, td;
    int32_t  t;
};

template <int LANES>
Q4W40_D q38w41_nl_raw q38w41_nl_load(const char * p, const uint32_t row_off, const int l) {
    q38w41_nl_raw r;
    const uint32_t m = row_off + l * Q38W41_NL_BLOCK, t = row_off + q38w41_nl_tail<LANES>(l) * Q38W41_NL_BLOCK;
    r.q  = q38w41_load<q4w40_i4>(p + (size_t) (m + 2));
    r.d  = q38w41_load<uint16_t>(p + (size_t) m);
    r.t  = q38w41_load<int32_t>(p + (size_t) (t + 2 + 4 * (l & 3)));
    r.td = q38w41_load<uint16_t>(p + (size_t) t);
    return r;
}

// kvalues_iq4nl of the low nibble of every byte.
Q4W40_D int32_t q38w41_nl_lut(const uint32_t x) {
    const uint32_t i  = x & 0x07070707u;
    const uint32_t lo = q4w40_perm(0xF6EADDCFu, 0xBFAD9881u, i);  // -127 -104 -83 -65 -49 -35 -22 -10
    const uint32_t hi = q4w40_perm(0x71594535u, 0x26190D01u, i);  //    1   13  25  38  53  69  89 113
    return (int32_t) q4w40_perm(hi, lo, 0x03020100u | ((x & 0x08080808u) >> 1));
}

Q4W40_D q38w41_row q38w41_nl_decode(const q38w41_nl_raw & r) {
    q38w41_row o;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o.w[i]     = q38w41_nl_lut((uint32_t) r.q[i]);
        o.w[i + 4] = q38w41_nl_lut((uint32_t) r.q[i] >> 4);
    }
    o.t[0] = q38w41_nl_lut((uint32_t) r.t);
    o.t[1] = q38w41_nl_lut((uint32_t) r.t >> 4);
    o.s  = q4w40_h2f(r.d);
    o.ts = q4w40_h2f(r.td);
    return o;
}

// ---- election. entry = token * 10 + slot. TM: largest T (1, 6, 12, 32).
template <int TM>
struct q38w41_set {
    static constexpr int NW = (TM * Q38W41_TOPK + 63) / 64;
    unsigned long long m[NW];

    // Removes and returns the lowest entry, -1 if there is none. Constant word indices keep the masks in SGPRs.
    Q38W41_M int pop() {
        int en = -1;
#pragma unroll
        for (int w = NW - 1; w >= 0; --w) {
            en = m[w] != 0 ? w * 64 + __builtin_ffsll((long long) m[w]) - 1 : en;
        }
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            m[w] = en >= 0 && w == (en >> 6) ? m[w] & (m[w] - 1) : m[w];
        }
        return en;
    }
};
#endif // Q4W40_CPU_EMULATE || __gfx90a__

#ifndef Q4W40_CPU_EMULATE
#if defined(GGML_USE_HIP)
// Activation buffer per stream: 10 x 20 blocks per token for down, 80 blocks per token for gate/up.
#define Q38W41_Y_STRIDE GGML_PAD(Q38W41_MAX_T * Q38W41_TOPK * (Q38W41_F / 32) * 36, 4096)
static_assert(Q38W41_MAX_T * (Q38W41_E / 32) * 36 <= Q38W41_Y_STRIDE, "q38w41 activation buffer");
static_assert(sizeof(block_iq3_s) == Q38W41_I3_BLOCK && sizeof(block_iq4_nl) == Q38W41_NL_BLOCK, "q38w41 layouts");

#if defined(__gfx90a__)
#define Q38W41_QUAD(v_, ctrl_) __builtin_amdgcn_mov_dpp(v_, ctrl_, 0xf, 0xf, false)

Q4W40_D q38w41_i3_quad q38w41_i3_quad_get(const q38w41_i3_raw & r) {
    q38w41_i3_quad q;
    q.c0 = Q38W41_QUAD(r.c, 0x00);
    q.c1 = Q38W41_QUAD(r.c, 0x55);
    q.c2 = Q38W41_QUAD(r.c, 0xAA);
    q.a0 = Q38W41_QUAD(r.a, 0x00);
    q.a1 = Q38W41_QUAD(r.a, 0x55);
    q.a2 = Q38W41_QUAD(r.a, 0xAA);
    q.a3 = Q38W41_QUAD(r.a, 0xFF);
    q.b0 = Q38W41_QUAD(r.b, 0x00);
    q.b1 = Q38W41_QUAD(r.b, 0x55);
    return q;
}

// All ids are read once. False if a lower entry selected the same expert (its workgroup owns it) or the id is out of range.
// T = 1 needs no election: the 10 slots hold distinct experts, and a duplicate would only be computed twice.
template <int TM>
Q4W40_D bool q38w41_claim(const int32_t * ids, const int ids_ld, const int n_experts, const int first, int & e, q38w41_set<TM> & s) {
    if constexpr (TM == 1) {
        e = __builtin_amdgcn_readfirstlane(ids[first]);
        s.m[0] = 0;
        return (unsigned) e < (unsigned) n_experts;
    } else {
        constexpr int NW = q38w41_set<TM>::NW;
        const int n = (int) gridDim.z * Q38W41_TOPK;
        int id[NW];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int en = w * 64 + (int) threadIdx.x;
            id[w] = -1;
            if (en < n) {
                id[w] = ids[en / Q38W41_TOPK * ids_ld + en % Q38W41_TOPK];
            }
        }
        int mine = id[0];
#pragma unroll
        for (int w = 1; w < NW; ++w) {
            mine = w == (first >> 6) ? id[w] : mine;
        }
        e = __builtin_amdgcn_readlane(mine, first & 63);
        if ((unsigned) e >= (unsigned) n_experts) {
            return false;
        }
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            s.m[w] = __ballot(id[w] == e);
        }
        return s.pop() == first;
    }
}
#endif // __gfx90a__

// ---------------------------------------------------------------- kernels

// OPT = 1 needs more than the 64 VGPRs that 8 waves per SIMD allow.
#define Q38W41_LAUNCH_BOUNDS(OPT) __launch_bounds__(64, (OPT) ? 4 : 8)
#define Q38W41_GU_ROWS(OPT) ((OPT) ? 2 : 1)
#define Q38W41_DN_SETS(OPT) ((OPT) ? 4 : 2)
#define Q38W41_DN_ROWS(K, OPT) (64 / Q38W41_NL_LANES(K) * Q38W41_DN_SETS(OPT))

// grid (n_ff / R rows, 10 slots, T tokens). n_ff: 640, or the part of this device
template <int TM, int OPT>
static __global__ void Q38W41_LAUNCH_BOUNDS(OPT)
q38fn_w41_gu(const char * __restrict__ U, const char * __restrict__ G, const void * __restrict__ yv,
             const int32_t * __restrict__ ids, const int ids_ld, const int n_experts,
             float * __restrict__ dst, const int dst_s1, const int dst_s2, const int n_ff) {
#if defined(__gfx90a__)
    constexpr int R = Q38W41_GU_ROWS(OPT);
    const q4w40_q8 * y = (const q4w40_q8 *) yv;
    const int first = (int) (blockIdx.z * Q38W41_TOPK + blockIdx.y);
    int e;
    q38w41_set<TM> set;
    if (!q38w41_claim<TM>(ids, ids_ld, n_experts, first, e, set)) {
        if (e < 0 && blockIdx.x == 0) {  // negative id: no expert, the output row is zero
            zero_mmid_row(dst + (size_t) blockIdx.z * dst_s2 + blockIdx.y * dst_s1, n_ff);
        }
        return;
    }
    __shared__ q4w40_i4 lds[128];
    const int L = threadIdx.x, row = (int) blockIdx.x * R;
    const size_t off = (size_t) e * (size_t) (unsigned) (n_ff * Q38W41_I3_ROW) + (size_t) (unsigned) (row * Q38W41_I3_ROW);
    const q4w40_i4 g0 = q4w40_load4(iq3s_grid + 4 * L), g1 = q4w40_load4(iq3s_grid + 256 + 4 * L);
    q38w41_i3_raw raw[2 * R];  // up, gate of each row
#pragma unroll
    for (int i = 0; i < 2 * R; ++i) {
        raw[i] = q38w41_i3_load(((i & 1) ? G : U) + off + (i >> 1) * Q38W41_I3_ROW, L);
    }
    __builtin_amdgcn_sched_barrier(0);
    lds[L]      = g0;
    lds[64 + L] = g1;
    __syncthreads();
    q38w41_row w[2 * R];
#pragma unroll
    for (int i = 0; i < 2 * R; ++i) {
        w[i] = q38w41_i3_decode(raw[i], q38w41_i3_quad_get(raw[i]), L, (const uint32_t *) lds);
    }
    int en = first;
    do {
        const int tok = en / Q38W41_TOPK, slot = en - tok * Q38W41_TOPK;
        const q38w41_act a = q38w41_load_act<true>(y + tok * (Q38W41_E / 32), L);
        float v[2 * R];
#pragma unroll
        for (int i = 0; i < 2 * R; ++i) {
            v[i] = q38w41_dot(w[i], a);
        }
        q4w40_reduce<64>(v);
        if (L == 63) {
            float * o = dst + (size_t) tok * dst_s2 + slot * dst_s1 + row;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                o[r] = v[2 * r] * ggml_cuda_op_silu_single(v[2 * r + 1]);
            }
        }
        en = TM == 1 ? -1 : set.pop();
    } while (en >= 0);
#else
    GGML_UNUSED_VARS(U, G, yv, ids, ids_ld, n_experts, dst, dst_s1, dst_s2, n_ff);
    NO_DEVICE_CODE;
#endif
}

// grid (2560 / rows, 10 slots, T tokens): 4 (K = 320: 8) rows across the wave x R
template <int K, int TM, int OPT>
static __global__ void Q38W41_LAUNCH_BOUNDS(OPT)
q38fn_w41_dn(const char * __restrict__ W, const void * __restrict__ yv,
             const int32_t * __restrict__ ids, const int ids_ld, const int n_experts,
             float * __restrict__ dst, const int dst_s1, const int dst_s2) {
#if defined(__gfx90a__)
    constexpr int R     = Q38W41_DN_SETS(OPT);
    constexpr int LANES = Q38W41_NL_LANES(K);
    constexpr int RW    = 64 / LANES;  // rows across the wave
    const q4w40_q8 * y = (const q4w40_q8 *) yv;
    const int first = (int) (blockIdx.z * Q38W41_TOPK + blockIdx.y);
    int e;
    q38w41_set<TM> set;
    if (!q38w41_claim<TM>(ids, ids_ld, n_experts, first, e, set)) {
        if (e < 0 && blockIdx.x == 0) {  // negative id: no expert, the output row is zero
            zero_mmid_row(dst + (size_t) blockIdx.z * dst_s2 + blockIdx.y * dst_s1, Q38W41_E);
        }
        return;
    }
    const int L = threadIdx.x, l = L % LANES, lr = L / LANES, row = (int) blockIdx.x * (RW * R);
    const char * p = W + (size_t) e * (Q38W41_E * Q38W41_NL_ROW(K)) + (size_t) (unsigned) (row * Q38W41_NL_ROW(K));
    q38w41_nl_raw raw[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        raw[i] = q38w41_nl_load<LANES>(p + i * (RW * Q38W41_NL_ROW(K)), lr * Q38W41_NL_ROW(K), l);
    }
    __builtin_amdgcn_sched_barrier(0);
    q38w41_row w[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        w[i] = q38w41_nl_decode(raw[i]);
    }
    int en = first;
    do {
        const int tok = en / Q38W41_TOPK, slot = en - tok * Q38W41_TOPK;
        const q38w41_act a = q38w41_load_act<false, LANES>(y + en * (K / 32), l);
        float v[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            v[i] = q38w41_dot(w[i], a);
        }
        q4w40_reduce<LANES>(v);
        if (l == 0) {
            float * o = dst + (size_t) tok * dst_s2 + slot * dst_s1 + row + lr;
#pragma unroll
            for (int i = 0; i < R; ++i) {
                o[RW * i] = v[i];
            }
        }
        en = TM == 1 ? -1 : set.pop();
    } while (en >= 0);
#else
    GGML_UNUSED_VARS(W, yv, ids, ids_ld, n_experts, dst, dst_s1, dst_s2);
    NO_DEVICE_CODE;
#endif
}
#endif // GGML_USE_HIP

// ---------------------------------------------------------------- host

int ggml_cuda_q38fn_w41_mode() {
#if defined(GGML_USE_HIP)
    static const int mode = [] {
        const int m = q8m1_env_int("GGML_HIP_Q38FN_W41", 2);
        return m >= 1 && m <= 2 ? m : 0;
    }();
    return mode;
#else
    return 0;
#endif
}

static bool q38w41_t_ok(const int64_t T) {
#if defined(GGML_USE_HIP)
    static const bool t1  = q8m1_env_int("GGML_HIP_Q38FN_W41_T1",  1) != 0;
    static const bool t32 = q8m1_env_int("GGML_HIP_Q38FN_W41_T32", 1) != 0;
    return T == 1 ? t1 : T <= 8 ? T >= 2 : t32 && T <= Q38W41_MAX_T;
#else
    GGML_UNUSED(T);
    return false;
#endif
}

bool ggml_cuda_q38fn_w41_eligible(
        const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids, const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const int cc) {
#if defined(GGML_USE_HIP)
    if (ggml_cuda_q38fn_w41_mode() < (fusion ? 1 : 2) || !GGML_CUDA_CC_IS_CDNA2(cc) || !w || !x || !ids || !dst) {
        return false;
    }
    const ggml_type type = fusion ? GGML_TYPE_IQ3_S : GGML_TYPE_IQ4_NL;
    // the FFN dim is 640, or the part of this device with LLAMA_SPLIT_MODE_TENSOR
    const int64_t F = w->ne[fusion ? 1 : 0];
    if (fusion ? F <= 0 || F > Q38W41_F || F % 64 != 0 : F != Q38W41_F && F != Q38W41_F / 2) {
        return false;
    }
    const int64_t K = fusion ? Q38W41_E : F;
    const int64_t N = fusion ? F : Q38W41_E;
    const int64_t T = dst->ne[2];
    auto weight_ok = [&](const ggml_tensor * t) {
        return t->type == type && t->ne[0] == K && t->ne[1] == N && t->ne[2] == w->ne[2] && t->ne[3] == 1 &&
            ggml_is_contiguous(t) && ((uintptr_t) t->data & 3u) == 0;
    };
    if (!q38w41_t_ok(T) || !weight_ok(w) || w->ne[2] <= 0 ||
            x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
            x->ne[0] != K || x->ne[1] != (fusion ? 1 : Q38W41_TOPK) || x->ne[2] != T || x->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->ne[0] != Q38W41_TOPK || ids->ne[1] != T || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
            dst->ne[0] != N || dst->ne[1] != Q38W41_TOPK || dst->ne[3] != 1) {
        return false;
    }
    return !fusion || (fusion->gate && weight_ok(fusion->gate) && fusion->glu_op == GGML_GLU_OP_SWIGLU &&
        !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale && fusion->clamp_limit == 0.0f);
#else
    GGML_UNUSED_VARS(w, x, ids, dst, fusion, cc);
    return false;
#endif
}

// Must run before ggml_cuda_q4_moe_w40_prepare. Both waves share ctx.w40_q8_buf: the Wave 40 slices, then the Wave 41 slices.
// So this also allocates for graphs that only Wave 40 serves. Never resized: captured graphs keep the pointer.
void ggml_cuda_q38fn_w41_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q38fn_w41_mode() || !graph || ctx.w40_q8_buf != nullptr ||
            !GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) {
        return;
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * n = graph->nodes[i];
        if (n->op == GGML_OP_MUL_MAT_ID && (n->src[0]->type == GGML_TYPE_IQ3_S || n->src[0]->type == GGML_TYPE_IQ4_NL ||
                n->src[0]->type == GGML_TYPE_Q4_K)) {
            ggml_cuda_set_device(ctx.device);
            CUDA_CHECK(cudaMalloc(&ctx.w40_q8_buf, (size_t) GGML_CUDA_MAX_STREAMS * (Q4W40_Y_STRIDE + Q38W41_Y_STRIDE)));
            return;
        }
    }
#else
    GGML_UNUSED_VARS(ctx, graph);
#endif
}

#if defined(GGML_USE_HIP)
static int q38w41_opt(const int T) {
    static const int env = q8m1_env_int("GGML_HIP_Q38FN_W41_OPT", -1);
    return env == -1 ? T > 1 : env & 1;
}

// K: of the down projection, 0 = gate + up. n_ff: the FFN dim. args: the kernel arguments.
template <int K, int TM, int OPT, typename... A>
static void q38w41_launch_opt(const int T, const int n_ff, cudaStream_t stream, A... args) {
    if constexpr (K == 0) {
        q38fn_w41_gu<TM, OPT><<<dim3(n_ff / Q38W41_GU_ROWS(OPT), Q38W41_TOPK, T), 64, 0, stream>>>(args..., n_ff);
    } else {
        q38fn_w41_dn<K, TM, OPT><<<dim3(Q38W41_E / Q38W41_DN_ROWS(K, OPT), Q38W41_TOPK, T), 64, 0, stream>>>(args...);
    }
}
template <int K, int TM, typename... A>
static void q38w41_launch_tm(const int T, const int n_ff, cudaStream_t stream, A... args) {
    if (q38w41_opt(T)) {
        q38w41_launch_opt<K, TM, 1>(T, n_ff, stream, args...);
    } else {
        q38w41_launch_opt<K, TM, 0>(T, n_ff, stream, args...);
    }
}
template <int K, typename... A>
static void q38w41_launch(const int T, const int n_ff, cudaStream_t stream, A... args) {
    if (T == 1) {
        q38w41_launch_tm<K, 1>(T, n_ff, stream, args...);
    } else if (T <= 6) {
        q38w41_launch_tm<K, 6>(T, n_ff, stream, args...);
    } else if (T <= 12) {
        q38w41_launch_tm<K, 12>(T, n_ff, stream, args...);
    } else {
        q38w41_launch_tm<K, 32>(T, n_ff, stream, args...);
    }
}
#endif

bool ggml_cuda_q38fn_w41_try(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q38fn_w41_eligible(w, x, ids, dst, fusion, ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    GGML_ASSERT(ctx.w40_q8_buf != nullptr && ctx.curr_stream_no >= 0 && ctx.curr_stream_no < GGML_CUDA_MAX_STREAMS);
    void *    y      = (char *) ctx.w40_q8_buf + (size_t) GGML_CUDA_MAX_STREAMS * Q4W40_Y_STRIDE +
        (size_t) ctx.curr_stream_no * Q38W41_Y_STRIDE;
    const int T      = (int) dst->ne[2];
    const int n_ff   = (int) w->ne[fusion ? 1 : 0];
    const int ids_ld = (int) (ids->nb[1] / sizeof(int32_t));
    const int s1     = (int) (dst->nb[1] / sizeof(float));
    const int s2     = (int) (dst->nb[2] / sizeof(float));
    quantize_row_q8_1_cuda((const float *) x->data, nullptr, y, w->type, x->ne[0], x->nb[1] / sizeof(float),
        x->nb[2] / sizeof(float), x->nb[3] / sizeof(float), x->ne[0], x->ne[1], x->ne[2], x->ne[3], stream);
    if (fusion) {
        q38w41_launch<0>(T, n_ff, stream, (const char *) w->data, (const char *) fusion->gate->data, (const void *) y,
            (const int32_t *) ids->data, ids_ld, (int) w->ne[2], (float *) dst->data, s1, s2);
    } else if (n_ff == Q38W41_F) {
        q38w41_launch<Q38W41_F>(T, n_ff, stream, (const char *) w->data, (const void *) y,
            (const int32_t *) ids->data, ids_ld, (int) w->ne[2], (float *) dst->data, s1, s2);
    } else {
        q38w41_launch<Q38W41_F / 2>(T, n_ff, stream, (const char *) w->data, (const void *) y,
            (const int32_t *) ids->data, ids_ld, (int) w->ne[2], (float *) dst->data, s1, s2);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<unsigned> seen{0};
    const unsigned bit = 1u << (2 * (T == 1 ? 0 : T <= 6 ? 1 : T <= 12 ? 2 : 3) + (fusion != nullptr));
    if (!(seen.fetch_or(bit) & bit)) {
        GGML_LOG_INFO("W41 Q38FN MoE: projection=%s n_ff=%d T=%d mode=%d opt=%d\n", fusion ? "gate_up" : "down", n_ff, T,
            ggml_cuda_q38fn_w41_mode(), q38w41_opt(T));
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, w, x, ids, dst, fusion);
    return false;
#endif
}
#endif // !Q4W40_CPU_EMULATE
