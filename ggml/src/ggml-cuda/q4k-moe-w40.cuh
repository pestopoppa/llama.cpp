#pragma once

// Wave 40 (GGML_HIP_Q4_MOE_W40, default 3, 0 = off): Q4_K routed MoE for gfx90a, 1..32 tokens, top-8, E = 2048, F = 512.
//   1: q4w40_gu, fused gate + up + SwiGLU.
//   2: 1 and q4w40_dn, down. Neither kernel needs the compact pair list.
//   3: 2 and the Q8_0 shared expert as slot 8 of both kernels (graph order: ggml_cuda_shexp9_order).
// GGML_HIP_Q4_W40_T1  (default 1, 0 = off): also T = 1.
// GGML_HIP_Q4_W40_T32 (default 1, 0 = off): also T = 9..32.
// GGML_HIP_Q4_W40_OPT (default auto: 0 at T = 1, 3 at T >= 2; bit mask, 0 = off): 1 = one header dword per lane + quad DPP instead of a 16-B load per lane.
//   2 = twice the rows per workgroup: half the workgroups, id ballots and activation loads.
//
// One wave per workgroup. A 144-B block_q4_K is a 16-B header and 8 x 16 B of nibbles, so every lane takes one 16-B chunk and
// the header of its block: 64 lanes hold one K = 2048 row, 16 lanes hold one K = 512 row. All weights of the wave (2304 B)
// are loaded in one flight and decoded once, then reused for every (token, slot) entry that selected the expert.
//
// Included by mmq-q8-m1.cu (Q8_0 row helpers) and, with Q4W40_CPU_EMULATE, by tests/test-moe-w40-cpu.cpp.

#ifdef Q4W40_CPU_EMULATE
#include <cstdint>
#include <cstring>
#define Q4W40_D static inline
#else
#define Q4W40_D static __device__ __forceinline__
#endif

// ---------------------------------------------------------------- lane math, shared with the CPU check

#if defined(Q4W40_CPU_EMULATE) || defined(__gfx90a__)
#ifdef Q4W40_CPU_EMULATE
struct q4w40_i4 {
    int32_t v[4];
    int32_t operator[](int i) const { return v[i]; }
};
Q4W40_D q4w40_i4 q4w40_load4(const void * p) { q4w40_i4 r; memcpy(&r, p, sizeof(r)); return r; }
Q4W40_D uint32_t q4w40_perm(uint32_t hi, uint32_t lo, uint32_t sel) {  // v_perm_b32, selectors 0..7 only
    const uint64_t t = ((uint64_t) hi << 32) | lo;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) { r |= (uint32_t) ((t >> (8 * ((sel >> (8 * i)) & 7))) & 255) << (8 * i); }
    return r;
}
Q4W40_D int32_t q4w40_sdot4(int32_t a, int32_t b, int32_t c) {
    for (int i = 0; i < 4; ++i) { c += (int8_t) ((uint32_t) a >> (8 * i)) * (int8_t) ((uint32_t) b >> (8 * i)); }
    return c;
}
#else
typedef int q4w40_i4 __attribute__((ext_vector_type(4)));
typedef int q4w40_i4_a4 __attribute__((ext_vector_type(4), aligned(4)));
Q4W40_D q4w40_i4 q4w40_load4(const void * p) { return *(const q4w40_i4_a4 *) p; }
Q4W40_D uint32_t q4w40_perm(uint32_t hi, uint32_t lo, uint32_t sel) { return __builtin_amdgcn_perm(hi, lo, sel); }
Q4W40_D int32_t q4w40_sdot4(int32_t a, int32_t b, int32_t c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
#endif

// block_q8_1 as 9 dwords. ds: low half = d (f16), high half = exact int16 sum of qs (Q4_K encoding of quantize_q8_1).
struct q4w40_q8 {
    uint32_t ds;
    int32_t  qs[8];
};
static_assert(sizeof(q4w40_q8) == 36, "q4w40_q8 must match block_q8_1");

Q4W40_D float q4w40_h2f(const uint32_t bits) {
    union { uint16_t u; _Float16 h; } c;
    c.u = (uint16_t) bits;
    return (float) c.h;
}

#define Q4W40_BLOCK 144  // sizeof(block_q4_K)

// Lane L of a row: chunk c = L & 7 of super-block L >> 3. c holds 16 low and 16 high nibbles: half h of sub-blocks 2g, 2g + 1.
struct q4w40_lane {
    int sb, c, g, h;
    __attribute__((always_inline))
#ifndef Q4W40_CPU_EMULATE
    __device__
#endif
    q4w40_lane(const int L) : sb(L >> 3), c(L & 7), g((L & 7) >> 1), h(L & 1) {}
};

struct q4w40_row {
    uint32_t lo[4], hi[4];
    float    s0, s1;  // d * scale of the two sub-blocks
    float    m0, m1;  // -dmin * min, 0 on the lanes with h = 1: the sum of a sub-block is counted once
};

// hd: block header { d | dmin << 16, scales[12] }, qs: the 16-B chunk of this lane.
Q4W40_D q4w40_row q4w40_decode(const q4w40_i4 hd, const q4w40_i4 qs, const q4w40_lane l) {
    q4w40_row r;
    const uint32_t sh  = 16 * (l.g & 1);
    const uint32_t h3  = (uint32_t) hd[3] >> sh;
    const uint32_t s01 = q4w40_perm((uint32_t) hd[2] >> sh, (uint32_t) hd[1] >> sh, 0x05040100u);
    // bytes: scale(2g), scale(2g + 1), min(2g), min(2g + 1)
    const uint32_t aux = l.g < 2 ? s01 & 0x3f3f3f3fu :
        (q4w40_perm(h3 >> 4, h3, 0x05040100u) & 0x0f0f0f0fu) | ((s01 >> 2) & 0x30303030u);
    const float d  = q4w40_h2f((uint32_t) hd[0]);
    const float dm = l.h == 0 ? -q4w40_h2f((uint32_t) hd[0] >> 16) : 0.0f;
    r.s0 = d * (float) (aux & 255u);
    r.s1 = d * (float) ((aux >> 8) & 255u);
    r.m0 = dm * (float) ((aux >> 16) & 255u);
    r.m1 = dm * (float) (aux >> 24);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r.lo[i] = (uint32_t) qs[i] & 0x0f0f0f0fu;
        r.hi[i] = ((uint32_t) qs[i] >> 4) & 0x0f0f0f0fu;
    }
    return r;
}

struct q4w40_act {
    q4w40_i4 a0, a1;
    float    d0, d1;  // activation scales
    float    b0, b1;  // d * sum(qs)
};

// y: the quantized activation vector of one entry.
Q4W40_D q4w40_act q4w40_load_act(const q4w40_q8 * y, const q4w40_lane l) {
    q4w40_act r;
    y += 8 * l.sb + 2 * l.g;
    const uint32_t ds0 = y[0].ds, ds1 = y[1].ds;
    r.a0 = q4w40_load4(y[0].qs + 4 * l.h);
    r.a1 = q4w40_load4(y[1].qs + 4 * l.h);
    r.d0 = q4w40_h2f(ds0);
    r.d1 = q4w40_h2f(ds1);
    r.b0 = r.d0 * (float) ((int32_t) ds0 >> 16);
    r.b1 = r.d1 * (float) ((int32_t) ds1 >> 16);
    return r;
}

Q4W40_D float q4w40_dot(const q4w40_row & w, const q4w40_act & a) {
    int32_t p = 0, q = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p = q4w40_sdot4((int32_t) w.lo[i], a.a0[i], p);
        q = q4w40_sdot4((int32_t) w.hi[i], a.a1[i], q);
    }
    return w.s0 * (a.d0 * (float) p) + w.s1 * (a.d1 * (float) q) + w.m0 * a.b0 + w.m1 * a.b1;
}

// entry = token * 8 + slot. Activation vectors: gate/up reads x[token]; down reads the 8 T routed vectors, then the T shared ones.
Q4W40_D int q4w40_vec_gu(const int entry) { return entry >> 3; }
Q4W40_D int q4w40_vec_dn(const int entry) { return entry; }
Q4W40_D int q4w40_vec_dn_shexp(const int T, const int tok) { return 8 * T + tok; }
#endif // Q4W40_CPU_EMULATE || __gfx90a__

#if defined(GGML_USE_HIP) && !defined(Q4W40_CPU_EMULATE)
#define Q4W40_E 2048
#define Q4W40_F 512
#define Q4W40_MAX_T 32
// Activation buffer: down needs (8 routed + 1 shared) x 16 blocks per token, gate/up 64 blocks per token.
#define Q4W40_Y_BYTES (Q4W40_MAX_T * 9 * (Q4W40_F / 32) * 36)
#define Q4W40_Y_STRIDE GGML_PAD(Q4W40_Y_BYTES, 4096)  // per stream
static_assert(Q4W40_MAX_T * (Q4W40_E / 32) * 36 <= Q4W40_Y_BYTES, "q4w40 activation buffer");
static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q8_1) == 36, "q4w40 layouts");

// ---------------------------------------------------------------- device helpers

#if defined(__gfx90a__)
// Builtins only: LLVM inserts the DPP wait states. 0xB1 = quad_perm [1,0,3,2], 0x4E = quad_perm [2,3,0,1],
// 0x141 = row_half_mirror, 0x140 = row_mirror, 0x142 = row_bcast:15, 0x143 = row_bcast:31.
#define Q4W40_DPP(v_, ctrl_) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v_), ctrl_, 0xf, 0xf, true))

// Sum over each group of 16 lanes, on all of its lanes.
Q4W40_D float q4w40_red16(float v) {
    v += Q4W40_DPP(v, 0xB1);
    v += Q4W40_DPP(v, 0x4E);
    v += Q4W40_DPP(v, 0x141);
    v += Q4W40_DPP(v, 0x140);
    return v;
}
// Sum over each group of 32 lanes, valid on lanes 16..31 and 48..63.
Q4W40_D float q4w40_red32(float v) {
    v = q4w40_red16(v);
    v += Q4W40_DPP(v, 0x142);
    return v;
}
// Sum over the wave, valid on lanes 48..63: (row 3 + row 2) + (row 1 + row 0).
Q4W40_D float q4w40_red64(float v) {
    v = q4w40_red32(v);
    v += Q4W40_DPP(v, 0x143);
    return v;
}

// Interleaved q4w40_red8 / 16 / 32 / 64 of N values: same sums, and each stage fills the DPP wait states of the previous one.
template <int S, int N>
Q4W40_D void q4w40_reduce(float (&v)[N]) {
#define Q4W40_STAGE(ctrl_) for (int i = 0; i < N; ++i) { v[i] += Q4W40_DPP(v[i], ctrl_); }
#pragma unroll
    Q4W40_STAGE(0xB1)
#pragma unroll
    Q4W40_STAGE(0x4E)
#pragma unroll
    Q4W40_STAGE(0x141)
    if constexpr (S >= 16) {
#pragma unroll
        Q4W40_STAGE(0x140)
    }
    if constexpr (S >= 32) {
#pragma unroll
        Q4W40_STAGE(0x142)
    }
    if constexpr (S >= 64) {
#pragma unroll
        Q4W40_STAGE(0x143)
    }
#undef Q4W40_STAGE
}

// Block header. DPP: lane L loads dword L & 3, then each quad broadcasts all four (a quad never spans two super-blocks).
template <bool DPP>
Q4W40_D q4w40_i4 q4w40_header_load(const char * p) {
    if constexpr (DPP) {
        q4w40_i4 h = { 0, 0, 0, 0 };
        h[0] = ((const int *) p)[threadIdx.x & 3];
        return h;
    } else {
        return q4w40_load4(p);
    }
}
template <bool DPP>
Q4W40_D q4w40_i4 q4w40_header_get(const q4w40_i4 h) {
    if constexpr (DPP) {
        q4w40_i4 r;
        r[0] = __builtin_amdgcn_mov_dpp(h[0], 0x00, 0xf, 0xf, false);
        r[1] = __builtin_amdgcn_mov_dpp(h[0], 0x55, 0xf, 0xf, false);
        r[2] = __builtin_amdgcn_mov_dpp(h[0], 0xAA, 0xf, 0xf, false);
        r[3] = __builtin_amdgcn_mov_dpp(h[0], 0xFF, 0xf, 0xf, false);
        return r;
    } else {
        return h;
    }
}

// The entries (token * 8 + slot) served by this workgroup. TM: 1, 8 or 32, the largest T.
template <int TM>
struct q4w40_set {
    static constexpr int NW = TM > 8 ? TM / 8 : 1;
    unsigned long long m[NW];

    // Removes and returns the lowest entry, -1 if there is none. Constant word indices keep the masks in SGPRs.
    __device__ __forceinline__ int pop() {
        int en = -1;
#pragma unroll
        for (int w = NW - 1; w >= 0; --w) {
            en = m[w] != 0 ? w * 64 + __ffsll(m[w]) - 1 : en;
        }
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            m[w] = en >= 0 && w == (en >> 6) ? m[w] & (m[w] - 1) : m[w];
        }
        return en;
    }
};

// All ids are read once. False if a lower entry selected the expert of entry `first` (another workgroup owns it) or the id is
// out of range. T = 1 needs no election: the 8 slots hold distinct experts, and a duplicate would only be computed twice.
template <int TM>
Q4W40_D bool q4w40_claim(const int32_t * ids, const int ids_ld, const int n_experts, const int first, int & e, q4w40_set<TM> & s) {
    if constexpr (TM == 1) {
        e = __builtin_amdgcn_readfirstlane(ids[first]);
        s.m[0] = 0;
        return (unsigned) e < (unsigned) n_experts;
    } else {
        constexpr int NW = q4w40_set<TM>::NW;
        const int lane = threadIdx.x;
        int id[NW];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int t = w * 8 + (lane >> 3);
            id[w] = -1;
            if (t < (int) gridDim.z) {
                id[w] = ids[t * ids_ld + (lane & 7)];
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

// Shared expert, gate + up: one Q8_0 row of each, 64 blocks (2 x 32) per row, reused for all tokens.
Q4W40_D void q4w40_gu_shexp(const char * __restrict__ U, const char * __restrict__ G, const q4w40_q8 * __restrict__ y,
                            float * __restrict__ dst, const int row) {
    constexpr int RB = Q4W40_E / 32 * 34;
    const int L = threadIdx.x, q = L & 3;
    const uint32_t sh = (q & 2) ? 0u : 2u;
    const q8m1_int4 ru = q8m1_make_rsrc(U + (size_t) row * RB, RB), rg = q8m1_make_rsrc(G + (size_t) row * RB, RB);
    const int x4 = (int) q8m1_lane_x4_off(L), x1 = q == 1 ? x4 : (int) Q8M1_OOB;
    q8m1_int4 wu[2], wg[2];
    int tu[2], tg[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        wu[k] = q8m1_buf_x4(ru, x4, k * 1088, 0);
        tu[k] = q8m1_buf_x1(ru, x1, k * 1088 + 16, 0);
        wg[k] = q8m1_buf_x4(rg, x4, k * 1088, 0);
        tg[k] = q8m1_buf_x1(rg, x1, k * 1088 + 16, 0);
    }
    __builtin_amdgcn_sched_barrier(0);
    for (int t = 0; t < (int) gridDim.z; ++t) {
        float u = 0.0f, g = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const q4w40_q8 * b = y + t * (Q4W40_E / 32) + 32 * k + (L >> 1);
            const q8m1_int4 a  = q4w40_load4(b->qs + 4 * (L & 1));
            const float     da = q4w40_h2f(b->ds);
            q8m1_dot_row(wu[k], tu[k], q, sh, a, da, u);
            q8m1_dot_row(wg[k], tg[k], q, sh, a, da, g);
            __builtin_amdgcn_sched_barrier(0);
        }
        u = q4w40_red64(u);
        g = q4w40_red64(g);
        if (L == 63) {
            dst[t * Q4W40_F + row] = u * ggml_cuda_op_silu_single(g);
        }
    }
}

// Shared expert, down: 4 Q8_0 rows of 16 blocks per half wave.
Q4W40_D void q4w40_dn_shexp(const char * __restrict__ W, const q4w40_q8 * __restrict__ y, float * __restrict__ dst, const int group) {
    constexpr int RB = Q4W40_F / 32 * 34;
    const int L = threadIdx.x & 31, q = L & 3;
    const int row = group * 8 + ((int) threadIdx.x >> 5) * 4;
    const uint32_t sh = (q & 2) ? 0u : 2u;
    const q8m1_int4 rs = q8m1_make_rsrc(W + (size_t) group * (8 * RB), 8 * RB);
    const int x4 = (int) q8m1_lane_x4_off(L) + ((int) threadIdx.x >> 5) * (4 * RB), x1 = q == 1 ? x4 : (int) Q8M1_OOB;
    q8m1_int4 w[4];
    int tl[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        w[r]  = q8m1_buf_x4(rs, x4, r * RB, 0);
        tl[r] = q8m1_buf_x1(rs, x1, r * RB + 16, 0);
    }
    __builtin_amdgcn_sched_barrier(0);
    for (int t = 0; t < (int) gridDim.z; ++t) {
        const q4w40_q8 * b = y + q4w40_vec_dn_shexp(gridDim.z, t) * (Q4W40_F / 32) + (L >> 1);
        const q8m1_int4 a  = q4w40_load4(b->qs + 4 * (L & 1));
        const float     da = q4w40_h2f(b->ds);
        float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            q8m1_dot_row(w[r], tl[r], q, sh, a, da, s[r]);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r] = q4w40_red32(s[r]);
        }
        if (L == 31) {
            float * o = dst + t * Q4W40_E + row;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                o[r] = s[r];
            }
        }
    }
}
#endif // __gfx90a__

// ---------------------------------------------------------------- kernels

// TM: largest T (1, 8, 32). OPT: GGML_HIP_Q4_W40_OPT. R = 2 needs more than the 64 VGPRs that 8 waves per SIMD allow.
#define Q4W40_LAUNCH_BOUNDS(OPT) __launch_bounds__(64, ((OPT) & 2) ? 4 : 8)

// grid (512 / R rows, 8 + SHEXP slots, T tokens)
template <bool SHEXP, int TM, int OPT>
static __global__ void Q4W40_LAUNCH_BOUNDS(OPT)
q4w40_gu(const char * __restrict__ U, const char * __restrict__ G, const void * __restrict__ yv,
         const int32_t * __restrict__ ids, const int ids_ld, const int n_experts,
         float * __restrict__ dst, const int dst_s1, const int dst_s2,
         const char * __restrict__ SU, const char * __restrict__ SG, float * __restrict__ sdst) {
#if defined(__gfx90a__)
    constexpr int  R   = (OPT & 2) ? 2 : 1;
    constexpr bool DPP = (OPT & 1) != 0;
    const q4w40_q8 * y = (const q4w40_q8 *) yv;
    const int row = (int) blockIdx.x * R;
    if constexpr (SHEXP) {
        if (blockIdx.y == 8) {
            if (blockIdx.z == 0) {
#pragma unroll 1
                for (int r = 0; r < R; ++r) {
                    q4w40_gu_shexp(SU, SG, y, sdst, row + r);
                }
            }
            return;
        }
    }
    constexpr int RB = Q4W40_E / 256 * Q4W40_BLOCK;
    const int first = (int) (blockIdx.z * 8 + blockIdx.y);
    int e;
    q4w40_set<TM> set;
    if (!q4w40_claim<TM>(ids, ids_ld, n_experts, first, e, set)) {
        if (e < 0) {
            zero_mmid_row(dst + (size_t) blockIdx.z * dst_s2 + blockIdx.y * dst_s1, Q4W40_F);
        }
        return;
    }
    const int L = threadIdx.x;
    const q4w40_lane l(L);
    const size_t off = (size_t) e * (Q4W40_F * RB) + (size_t) (unsigned) (row * RB) + l.sb * Q4W40_BLOCK;
    q4w40_i4  h[2 * R], q[2 * R];  // up, gate of each row
    q4w40_row w[2 * R];
#pragma unroll
    for (int i = 0; i < 2 * R; ++i) {
        const char * p = ((i & 1) ? G : U) + off + (i >> 1) * RB;
        h[i] = q4w40_header_load<DPP>(p);
        q[i] = q4w40_load4(p + 16 + 16 * l.c);
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int i = 0; i < 2 * R; ++i) {
        w[i] = q4w40_decode(q4w40_header_get<DPP>(h[i]), q[i], l);
    }
    int en = first;
    do {
        const q4w40_act a = q4w40_load_act(y + q4w40_vec_gu(en) * (Q4W40_E / 32), l);
        float v[2 * R];
#pragma unroll
        for (int i = 0; i < 2 * R; ++i) {
            v[i] = q4w40_dot(w[i], a);
        }
        q4w40_reduce<64>(v);
        if (L == 63) {
            float * o = dst + (size_t) (en >> 3) * dst_s2 + (en & 7) * dst_s1 + row;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                o[r] = v[2 * r] * ggml_cuda_op_silu_single(v[2 * r + 1]);
            }
        }
        en = TM == 1 ? -1 : set.pop();
    } while (en >= 0);
#else
    GGML_UNUSED_VARS(U, G, yv, ids, ids_ld, n_experts, dst, dst_s1, dst_s2, SU, SG, sdst);
    NO_DEVICE_CODE;
#endif
}

// grid (2048 / 8 / R rows, 8 + SHEXP slots, T tokens): 4 rows across the wave x 2 R
template <bool SHEXP, int TM, int OPT>
static __global__ void Q4W40_LAUNCH_BOUNDS(OPT)
q4w40_dn(const char * __restrict__ W, const void * __restrict__ yv,
         const int32_t * __restrict__ ids, const int ids_ld, const int n_experts,
         float * __restrict__ dst, const int dst_s1, const int dst_s2,
         const char * __restrict__ SW, float * __restrict__ sdst) {
#if defined(__gfx90a__)
    constexpr int  R   = (OPT & 2) ? 2 : 1;
    constexpr bool DPP = (OPT & 1) != 0;
    const q4w40_q8 * y = (const q4w40_q8 *) yv;
    if constexpr (SHEXP) {
        if (blockIdx.y == 8) {
            if (blockIdx.z == 0) {
#pragma unroll 1
                for (int r = 0; r < R; ++r) {
                    q4w40_dn_shexp(SW, y, sdst, (int) blockIdx.x * R + r);
                }
            }
            return;
        }
    }
    constexpr int RB = Q4W40_F / 256 * Q4W40_BLOCK;
    const int first = (int) (blockIdx.z * 8 + blockIdx.y);
    int e;
    q4w40_set<TM> set;
    if (!q4w40_claim<TM>(ids, ids_ld, n_experts, first, e, set)) {
        if (e < 0) {
            zero_mmid_row(dst + (size_t) blockIdx.z * dst_s2 + blockIdx.y * dst_s1, Q4W40_E);
        }
        return;
    }
    const int L = threadIdx.x, row = (int) blockIdx.x * (8 * R) + (L >> 4);
    const q4w40_lane l(L & 15);
    const char * p = W + (size_t) e * (Q4W40_E * RB) + (size_t) (unsigned) (row * RB + l.sb * Q4W40_BLOCK);
    q4w40_i4  h[2 * R], q[2 * R];
    q4w40_row w[2 * R];
#pragma unroll
    for (int i = 0; i < 2 * R; ++i) {
        h[i] = q4w40_header_load<DPP>(p + i * (4 * RB));
        q[i] = q4w40_load4(p + i * (4 * RB) + 16 + 16 * l.c);
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int i = 0; i < 2 * R; ++i) {
        w[i] = q4w40_decode(q4w40_header_get<DPP>(h[i]), q[i], l);
    }
    int en = first;
    do {
        const q4w40_act a = q4w40_load_act(y + q4w40_vec_dn(en) * (Q4W40_F / 32), l);
        float v[2 * R];
#pragma unroll
        for (int i = 0; i < 2 * R; ++i) {
            v[i] = q4w40_dot(w[i], a);
        }
        q4w40_reduce<16>(v);
        if ((L & 15) == 0) {
            float * o = dst + (size_t) (en >> 3) * dst_s2 + (en & 7) * dst_s1 + row;
#pragma unroll
            for (int i = 0; i < 2 * R; ++i) {
                o[4 * i] = v[i];
            }
        }
        en = TM == 1 ? -1 : set.pop();
    } while (en >= 0);
#else
    GGML_UNUSED_VARS(W, yv, ids, ids_ld, n_experts, dst, dst_s1, dst_s2, SW, sdst);
    NO_DEVICE_CODE;
#endif
}

// Mode 3 down: quantize the 8 T routed and T shared SwiGLU outputs (contiguous, F = 512) to block_q8_1 in one launch.
// Same arithmetic as quantize_q8_1_vec4<2>. 8 lanes per block, grid (2, 9 T).
static __global__ void __launch_bounds__(64, 8)
q4w40_preq(const float * __restrict__ routed, const float * __restrict__ shared, const int n_routed, void * __restrict__ yv) {
#if defined(__gfx90a__)
    const int vec = blockIdx.y, i4 = threadIdx.x & 7, bl = (int) blockIdx.x * 8 + ((int) threadIdx.x >> 3);
    const float * x = vec < n_routed ? routed + (size_t) vec * Q4W40_F : shared + (size_t) (vec - n_routed) * Q4W40_F;
    const float4 v = *(const float4 *) (x + bl * 32 + i4 * 4);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, Q4W40_DPP(amax, 0xB1));
    amax = fmaxf(amax, Q4W40_DPP(amax, 0x4E));
    amax = fmaxf(amax, Q4W40_DPP(amax, 0x141));
    const float d  = amax / 127.0f;
    const bool  nz = d > 0.0f;
    const int q0 = nz ? (int8_t) roundf(v.x / d) : 0;
    const int q1 = nz ? (int8_t) roundf(v.y / d) : 0;
    const int q2 = nz ? (int8_t) roundf(v.z / d) : 0;
    const int q3 = nz ? (int8_t) roundf(v.w / d) : 0;
    float sum = (float) (q0 + q1 + q2 + q3);  // exact: |sum| <= 32 * 127
    sum += Q4W40_DPP(sum, 0xB1);
    sum += Q4W40_DPP(sum, 0x4E);
    sum += Q4W40_DPP(sum, 0x141);
    q4w40_q8 * y = (q4w40_q8 *) yv + vec * (Q4W40_F / 32) + bl;
    y->qs[i4] = (q0 & 255) | ((q1 & 255) << 8) | ((q2 & 255) << 16) | (int) ((unsigned) q3 << 24);
    if (i4 == 0) {
        union { _Float16 h; uint16_t u; } c;
        c.h = (_Float16) d;
        y->ds = (uint32_t) c.u | ((uint32_t) (int) sum << 16);
    }
#else
    GGML_UNUSED_VARS(routed, shared, n_routed, yv);
    NO_DEVICE_CODE;
#endif
}
#endif // GGML_USE_HIP && !Q4W40_CPU_EMULATE

// ---------------------------------------------------------------- host

#ifndef Q4W40_CPU_EMULATE
int ggml_cuda_q4_moe_w40_mode() {
#if defined(GGML_USE_HIP)
    static const int mode = [] {
        const int m = q8m1_env_int("GGML_HIP_Q4_MOE_W40", 3);
        return m >= 1 && m <= 3 ? m : 0;
    }();
    return mode;
#else
    return 0;
#endif
}

static bool q4w40_t_ok(const int64_t T) {
#if defined(GGML_USE_HIP)
    static const bool t1  = q8m1_env_int("GGML_HIP_Q4_W40_T1",  1) != 0;
    static const bool t32 = q8m1_env_int("GGML_HIP_Q4_W40_T32", 1) != 0;
    return T == 1 ? t1 : T <= 8 ? T >= 2 : t32 && T <= Q4W40_MAX_T;
#else
    GGML_UNUSED(T);
    return false;
#endif
}

bool ggml_cuda_q4_moe_w40_shexp_allows_t(const int64_t n_tokens) {
    return ggml_cuda_q4_moe_w40_mode() == 3 && q4w40_t_ok(n_tokens);
}

bool ggml_cuda_q4_moe_w40_eligible(
        const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids, const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const int cc) {
#if defined(GGML_USE_HIP)
    const int mode = ggml_cuda_q4_moe_w40_mode();
    if (mode < (fusion ? 1 : 2) || !GGML_CUDA_CC_IS_CDNA2(cc) || !w || !x || !ids || !dst) {
        return false;
    }
    const int64_t K = fusion ? Q4W40_E : Q4W40_F;
    const int64_t N = fusion ? Q4W40_F : Q4W40_E;
    const int64_t T = dst->ne[2];
    auto weight_ok = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_Q4_K && t->ne[0] == K && t->ne[1] == N && t->ne[2] == w->ne[2] && t->ne[3] == 1 &&
            ggml_is_contiguous(t) && ((uintptr_t) t->data & 3u) == 0;
    };
    if (!q4w40_t_ok(T) || !weight_ok(w) || w->ne[2] <= 0 ||
            x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
            x->ne[0] != K || x->ne[1] != (fusion ? 1 : 8) || x->ne[2] != T || x->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->ne[0] != 8 || ids->ne[1] != T || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
            dst->ne[0] != N || dst->ne[1] != 8 || dst->ne[3] != 1) {
        return false;
    }
    return !fusion || (fusion->gate && weight_ok(fusion->gate) && fusion->glu_op == GGML_GLU_OP_SWIGLU &&
        !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale && fusion->clamp_limit == 0.0f);
#else
    GGML_UNUSED_VARS(w, x, ids, dst, fusion, cc);
    return false;
#endif
}

// Called before every capture or direct run. One slice per stream, so no stream allocates during HIP graph capture.
// The node test covers everything ggml_cuda_q4_moe_w40_eligible accepts. Never resized: captured graphs keep the pointer.
void ggml_cuda_q4_moe_w40_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q4_moe_w40_mode() || !graph || ctx.w40_q8_buf != nullptr ||
            !GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) {
        return;
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * n = graph->nodes[i];
        if (n->op == GGML_OP_MUL_MAT_ID && n->src[0]->type == GGML_TYPE_Q4_K && q4w40_t_ok(n->ne[2])) {
            ggml_cuda_set_device(ctx.device);
            CUDA_CHECK(cudaMalloc(&ctx.w40_q8_buf, (size_t) GGML_CUDA_MAX_STREAMS * Q4W40_Y_STRIDE));
            return;
        }
    }
#else
    GGML_UNUSED_VARS(ctx, graph);
#endif
}

#if defined(GGML_USE_HIP)
static void * q4w40_y(const ggml_backend_cuda_context & ctx) {
    GGML_ASSERT(ctx.w40_q8_buf != nullptr && ctx.curr_stream_no >= 0 && ctx.curr_stream_no < GGML_CUDA_MAX_STREAMS);
    return (char *) ctx.w40_q8_buf + (size_t) ctx.curr_stream_no * Q4W40_Y_STRIDE;
}

static void q4w40_quantize(const ggml_tensor * x, void * y, cudaStream_t stream) {
    quantize_row_q8_1_cuda((const float *) x->data, nullptr, y, GGML_TYPE_Q4_K, x->ne[0], x->nb[1] / sizeof(float),
        x->nb[2] / sizeof(float), x->nb[3] / sizeof(float), x->ne[0], x->ne[1], x->ne[2], x->ne[3], stream);
}

// Unset (auto): 0 at T = 1 (latency), 3 at T >= 2. An explicit value applies to every T.
static int q4w40_opt(const int T) {
    static const int env = q8m1_env_int("GGML_HIP_Q4_W40_OPT", -1);
    return env == -1 ? (T == 1 ? 0 : 3) : env & 3;
}

static void q4w40_log(const bool up, const bool shexp, const int T) {
    static std::atomic<unsigned> seen{0};
    const unsigned bit = 1u << (4 * (T == 1 ? 0 : T <= 8 ? 1 : 2) + 2 * up + shexp);
    if (!(seen.fetch_or(bit) & bit)) {
        GGML_LOG_INFO("W40 Q4_K MoE: projection=%s shexp=%d T=%d mode=%d opt=%d\n", up ? "gate_up" : "down", shexp, T,
            ggml_cuda_q4_moe_w40_mode(), q4w40_opt(T));
    }
}

// args: the kernel arguments.
template <bool UP, bool SHEXP, int TM, int OPT, typename... A>
static void q4w40_launch_opt(const int T, cudaStream_t stream, A... args) {
    constexpr int R = (OPT & 2) ? 2 : 1;
    if constexpr (UP) {
        q4w40_gu<SHEXP, TM, OPT><<<dim3(Q4W40_F / R, SHEXP ? 9 : 8, T), 64, 0, stream>>>(args...);
    } else {
        q4w40_dn<SHEXP, TM, OPT><<<dim3(Q4W40_E / (8 * R), SHEXP ? 9 : 8, T), 64, 0, stream>>>(args...);
    }
}
template <bool UP, bool SHEXP, int TM, typename... A>
static void q4w40_launch_tm(const int T, cudaStream_t stream, A... args) {
    switch (q4w40_opt(T)) {
        case 0:  q4w40_launch_opt<UP, SHEXP, TM, 0>(T, stream, args...); break;
        case 1:  q4w40_launch_opt<UP, SHEXP, TM, 1>(T, stream, args...); break;
        case 2:  q4w40_launch_opt<UP, SHEXP, TM, 2>(T, stream, args...); break;
        default: q4w40_launch_opt<UP, SHEXP, TM, 3>(T, stream, args...); break;
    }
}
template <bool UP, bool SHEXP, typename... A>
static void q4w40_launch(const int T, cudaStream_t stream, A... args) {
    if (T == 1) {
        q4w40_launch_tm<UP, SHEXP, 1>(T, stream, args...);
    } else if (T <= 8) {
        q4w40_launch_tm<UP, SHEXP, 8>(T, stream, args...);
    } else {
        q4w40_launch_tm<UP, SHEXP, 32>(T, stream, args...);
    }
}
#endif

bool ggml_cuda_q4_moe_w40_try(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q4_moe_w40_eligible(w, x, ids, dst, fusion, ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    void *       y      = q4w40_y(ctx);
    const int    T      = (int) dst->ne[2];
    const int    ids_ld = (int) (ids->nb[1] / sizeof(int32_t));
    const int    s1     = (int) (dst->nb[1] / sizeof(float));
    const int    s2     = (int) (dst->nb[2] / sizeof(float));
    q4w40_quantize(x, y, stream);
    if (fusion) {
        q4w40_launch<true, false>(T, stream, (const char *) w->data, (const char *) fusion->gate->data, y,
            (const int32_t *) ids->data, ids_ld, (int) w->ne[2], (float *) dst->data, s1, s2,
            (const char *) nullptr, (const char *) nullptr, (float *) nullptr);
    } else {
        q4w40_launch<false, false>(T, stream, (const char *) w->data, y,
            (const int32_t *) ids->data, ids_ld, (int) w->ne[2], (float *) dst->data, s1, s2,
            (const char *) nullptr, (float *) nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
    q4w40_log(fusion != nullptr, false, T);
    return true;
#else
    GGML_UNUSED_VARS(ctx, w, x, ids, dst, fusion);
    return false;
#endif
}

// up: routed / shared are the two GLU nodes. Otherwise they are the two down projections.
bool ggml_cuda_q4_moe_w40_shexp_try(
        ggml_backend_cuda_context & ctx, ggml_tensor * routed, ggml_tensor * shared, const bool up) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * rm = up ? routed->src[1] : routed;
    const ggml_tensor * sm = up ? shared->src[1] : shared;
    const ggml_tensor * rx = rm->src[1];
    const ggml_tensor * sx = sm->src[1];
    const ggml_tensor * ids = rm->src[2];
    const int64_t T = routed->ne[2];
    if (!ggml_cuda_q4_moe_w40_shexp_allows_t(T)) {
        return false;
    }
    ggml_cuda_mm_fusion_args_host fusion{};
    const ggml_tensor * sg = nullptr;
    if (up) {
        if (ggml_get_glu_op(routed) != GGML_GLU_OP_SWIGLU || ggml_get_glu_op(shared) != GGML_GLU_OP_SWIGLU ||
                ggml_get_op_params_i32(routed, 1) != 0 || ggml_get_op_params_i32(shared, 1) != 0) {
            return false;
        }
        fusion.gate   = routed->src[0]->src[0];
        fusion.glu_op = GGML_GLU_OP_SWIGLU;
        sg = shared->src[0]->src[0];
    }
    const int64_t K = up ? Q4W40_E : Q4W40_F;
    const int64_t N = up ? Q4W40_F : Q4W40_E;
    auto weight_ok = [&](const ggml_tensor * w) {
        return w->type == GGML_TYPE_Q8_0 && w->ne[0] == K && w->ne[1] == N && w->ne[2] == 1 && w->ne[3] == 1 &&
            ggml_is_contiguous(w) && !ggml_cuda_q8ip_is_packed(w) && ((uintptr_t) w->data & 3u) == 0;
    };
    auto f32_ok = [](const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == 1 &&
            ggml_is_contiguous(t) && ((uintptr_t) t->data & 15u) == 0;
    };
    if (!ggml_cuda_q4_moe_w40_eligible(rm->src[0], rx, ids, routed, up ? &fusion : nullptr, ggml_cuda_info().devices[ctx.device].cc) ||
            !weight_ok(sm->src[0]) || (up && !weight_ok(sg)) ||
            !f32_ok(rx, K, up ? 1 : 8, T) || !f32_ok(sx, K, T, 1) || (up && rx->data != sx->data) ||
            !f32_ok(routed, N, 8, T) || !f32_ok(shared, N, T, 1)) {
        return false;
    }
    const char * rd = (const char *) routed->data;
    const char * sd = (const char *) shared->data;
    if (rd < sd + ggml_nbytes(shared) && sd < rd + ggml_nbytes(routed)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    void *       y      = q4w40_y(ctx);
    const int    ids_ld = (int) (ids->nb[1] / sizeof(int32_t));
    const int    n_exp  = (int) rm->src[0]->ne[2];
    if (up) {
        q4w40_quantize(rx, y, stream);
        q4w40_launch<true, true>((int) T, stream, (const char *) rm->src[0]->data, (const char *) fusion.gate->data, y,
            (const int32_t *) ids->data, ids_ld, n_exp, (float *) routed->data, Q4W40_F, 8 * Q4W40_F,
            (const char *) sm->src[0]->data, (const char *) sg->data, (float *) shared->data);
    } else {
        q4w40_preq<<<dim3(Q4W40_F / 256, 9 * T), 64, 0, stream>>>((const float *) rx->data, (const float *) sx->data, 8 * (int) T, y);
        q4w40_launch<false, true>((int) T, stream, (const char *) rm->src[0]->data, y,
            (const int32_t *) ids->data, ids_ld, n_exp, (float *) routed->data, Q4W40_E, 8 * Q4W40_E,
            (const char *) sm->src[0]->data, (float *) shared->data);
    }
    CUDA_CHECK(cudaGetLastError());
    q4w40_log(up, true, (int) T);
    return true;
#else
    GGML_UNUSED_VARS(ctx, routed, shared, up);
    return false;
#endif
}
#endif // !Q4W40_CPU_EMULATE
