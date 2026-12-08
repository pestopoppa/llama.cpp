// EXL3-LB1c-Q4K-MFMA L1 (GGML_HIP_Q4_MF=1, default off): streaming int8 MFMA MUL_MAT for Q4_K / Q5_K / IQ4_XS at M = 1..32 on
// gfx90a. Same machinery as q8mf6_mul_mat_det (mmq-q8-mf.cu), adapted to 256-element super-blocks in natural layout:
//  * UNIT = 64 weight rows x 1 super-block (256 k): 9216 (Q4_K) / 11264 (Q5_K) / 8704 (IQ4_XS) bytes.
//  * v2 memory path: a unit is ONE flat list of 16 B chunks, [64 rows x whole super-block (header, qh, qs)] then [H activation
//    stages]; thread t loads chunks t + 256 i and writes them to the same offsets in LDS. Row segments are read by consecutive
//    lanes. v1 loaded headers and qh with lane = row, i.e. 64 lanes on 16 rows, 4 times over: 480 / 736 / 496 L1 line requests
//    per unit (offline address count) against 288 / 344 / 306 here. One K-quant unit at M <= 16 is 3.5 (Q4_K) / 4 (Q5_K)
//    dwordx4 per lane (v1: 5 / 5.5), so P = 3 units are in flight in registers.
//  * LDS row pitch = 144 / 176 / 144 B. v1 staged 128 B per row = exactly the 32 LDS banks, so the 16 rows of a wave's weight
//    read all hit the same banks (16-way conflict).
//  * wave w owns rows 16w..16w+15 of the tile and all 8 sub-blocks, so there is no cross-wave reduction.
//  * v3 MFMA, K-quants: srcA = weights (16 rows x 16 k), srcB = activations (16 k x 16 columns); lane l holds column l % 16 and
//    weight rows 4 * (l / 16) .. + 3 of D. 2 int8 MFMA per sub-block and half into a fresh i32 tile, then in f32 pairs
//    au += dot * (sc * da) and once per unit acc += au * d. A lane needs one da per sub-block (v2: 4), the 4 row scales are shared
//    by both column halves and a result is one dwordx4 store. The min term of a whole unit, sum_b (dmin * m_b) * (da * isum)_b,
//    is a 16 x 8 x 16 product: 2 v_mfma_f32_16x16x4f32. LDS reads per lane and unit, Q4_K: 368 -> 216 B (H = 1), 688 -> 320 B (H = 2).
//  * IQ4_XS keeps the v2 order (srcA = activations; lane l holds row l % 16 and columns 4 * (l / 16) .. + 3): it has no min term and
//    unpacking the scales of 4 rows costs ~50 VALU per unit, more than the LDS reads it saves.
//  * deterministic split-K: WG g streams units [gU/G, (g+1)U/G) of the flattened (tile, super-block) space. Tiles inside the
//    range are stored directly, the <= 2 split tiles go to `part`; the last WG to arrive at a split tile sums its partials in
//    ascending WG order, so the result does not depend on the arrival order. The tickets are zeroed by the pre-pass.
//    v3: that sum loads up to 8 partials x 4 rows per lane at once. v2 waited for every single dword, M / 4 * (WGs per tile)
//    dependent HBM round trips (24..40 at M = 32), ~0.9 us each in a fit of the stage 53 timings: most of its "fixed" cost.
//  * v3 pre-pass: 4 columns per WG; applies a fused GLU (as quantize_mmq_q8_1 does for MMQ); two MUL_MATs with the same src1
//    (ffn_up, ffn_gate) share one pre-pass. Every dispatch saved is ~4.5 us.
//  * M not a multiple of 16: activation columns >= M are never loaded (out-of-range buffer loads return 0), never stored.
//  * GGML_HIP_Q4_MF_REPACK (default 0): experiment, reads a unit-contiguous copy [tile][super-block][64 rows][block] of the
//    weight instead of the natural layout (same kernel, other strides). 1 = copy cached per weight and never freed (costs the
//    weight's size in VRAM; only for weights that stay put, i.e. llama-bench / server), 2 = copied on every call (correctness
//    runs: test buffers reuse addresses). Q8_0 gained 1.13-1.26x from the same layout (DTREE-0-Q8MF-HBM-CEILING).
#include "mmq-q4-mf.cuh"
#include "unary.cuh"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>

#define Q4MF_NT     256                 // threads per WG (4 waves)
#define Q4MF_RT     64                  // weight rows per tile
#define Q4MF_CT     16                  // columns per MFMA tile
#define Q4MF_KB     8                   // 32-element sub-blocks per super-block
#define Q4MF_P      3                   // units in flight per WG
#define Q4MF_AQ     (Q4MF_KB * 32 * Q4MF_CT)                  // int8 activations per unit and half
#define Q4MF_AF     (Q4MF_KB * Q4MF_CT * (int) sizeof(float)) // one f32 per (sub-block, column)
#define Q4MF_DUMMY  1024
#define Q4MF_NR     8                   // partials in flight per lane in the split-tile sum

template <ggml_type type> struct q4mf_traits;
template <> struct q4mf_traits<GGML_TYPE_Q4_K> {
    static constexpr int  block = sizeof(block_q4_K), qs = offsetof(block_q4_K, qs), qh = -1;
    static constexpr bool has_min = true, iq4 = false;
};
template <> struct q4mf_traits<GGML_TYPE_Q5_K> {
    static constexpr int  block = sizeof(block_q5_K), qs = offsetof(block_q5_K, qs), qh = offsetof(block_q5_K, qh);
    static constexpr bool has_min = true, iq4 = false;
};
template <> struct q4mf_traits<GGML_TYPE_IQ4_XS> {
    static constexpr int  block = sizeof(block_iq4_xs), qs = offsetof(block_iq4_xs, qs), qh = -1;
    static constexpr bool has_min = false, iq4 = true;
};
static_assert(QK_K == 256 && q4mf_traits<GGML_TYPE_Q4_K>::block == 144 && q4mf_traits<GGML_TYPE_Q5_K>::block == 176 &&
              q4mf_traits<GGML_TYPE_IQ4_XS>::block == 136, "q4mf: unexpected super-block layout");

// activation bytes per unit and column half: [8 sub-blocks][4 g][16 col][8 B] int8, [8][16] f32 da, K-quants: [8][16] f32 da*isum
static constexpr int q4mf_astage(const bool iq4) {
    return Q4MF_AQ + Q4MF_AF + (iq4 ? 0 : Q4MF_AF);
}
template <ggml_type type> static constexpr int q4mf_astage() {
    static_assert(q4mf_traits<type>::has_min != q4mf_traits<type>::iq4, "q4mf: the activation layout is keyed on iq4");
    return q4mf_astage(q4mf_traits<type>::iq4);
}
static constexpr int q4mf_wgs_per_cu(const int H) {
    return H == 1 ? 4 : 3;
}
// 16 B chunks per row and super-block. IQ4_XS: 136 B = 8.5 chunks, the 9th one re-reads 8 bytes (block bytes 120..135)
template <ggml_type type> static constexpr int q4mf_row_chunks() {
    return (q4mf_traits<type>::block + 15) / 16;
}
// chunks per unit: weights, then the activation stages of the H column halves; loads per thread
template <ggml_type type, int H> static constexpr int q4mf_chunks() {
    return Q4MF_RT * q4mf_row_chunks<type>() + H * q4mf_astage<type>() / 16;
}
template <ggml_type type, int H> static constexpr int q4mf_loads() {
    return (q4mf_chunks<type, H>() + Q4MF_NT - 1) / Q4MF_NT;
}
// threads without a chunk in the last round load nothing and write to a dummy slot, if the LDS budget has room for one.
// Otherwise (Q5_K at H = 2) they load and write their first chunk a second time.
template <ggml_type type, int H> static constexpr bool q4mf_has_dummy() {
    return q4mf_chunks<type, H>() % Q4MF_NT != 0 &&
        q4mf_chunks<type, H>() * 16 + Q4MF_DUMMY <= 65536 / q4mf_wgs_per_cu(H);
}
template <ggml_type type, int H> static constexpr int q4mf_lds() {
    return q4mf_chunks<type, H>() * 16 + (q4mf_has_dummy<type, H>() ? Q4MF_DUMMY : 0);
}

// 16-entry kvalues_iq4nl lookup on 4 packed nibbles with two v_perm_b32. v_perm_b32 returns table byte s for selectors 0..7,
// the replicated sign of table byte 1/3/5/7 for 8..11, 0x00 for 12 and 0xff for 13..15. The half of the table that a nibble
// does not address therefore contributes a known 0x00 / 0xff, which is folded into the other half's entries:
// kvalues_iq4nl[x] == perm(LO, x) ^ perm(HI, x ^ 8). Checked for all 16 codes below.
static constexpr int      q4mf_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static constexpr uint64_t q4mf_iq4_lo    = 0x0915'22cf'4052'9881ull;
static constexpr uint64_t q4mf_iq4_hi    = 0x8ea6'ba35'2619'0dfeull;

static constexpr int q4mf_perm_byte(const uint64_t t, const int s) {
    return s < 8 ? (int) ((t >> (8 * s)) & 0xff) : s < 12 ? (((t >> (16 * (s - 8) + 15)) & 1) ? 0xff : 0) : s == 12 ? 0 : 0xff;
}
static constexpr bool q4mf_iq4_table_ok(const int x) {
    return x == 16 || ((q4mf_perm_byte(q4mf_iq4_lo, x) ^ q4mf_perm_byte(q4mf_iq4_hi, x ^ 8)) == (q4mf_iq4nl[x] & 0xff) &&
                       q4mf_iq4_table_ok(x + 1));
}
static_assert(q4mf_iq4_table_ok(0), "q4mf: IQ4 v_perm tables do not reproduce kvalues_iq4nl");

#if defined(GGML_USE_HIP)

#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
#define Q4MF_DEVICE
#endif

#ifdef Q4MF_DEVICE
typedef int q4mf_v4i __attribute__((ext_vector_type(4)));
typedef float q4mf_v4f __attribute__((ext_vector_type(4)));
typedef float q4mf_v4f_a4 __attribute__((ext_vector_type(4), aligned(4)));   // dst rows are only 4 B aligned

// raw buffer loads: voffset >= num_records returns 0 without memory traffic
__device__ q4mf_v4i q4mf_buf_x4(q4mf_v4i rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v4i32");

// LDS-only WG barrier: __syncthreads() would also drain vmcnt, i.e. wait for the prefetched units
#define Q4MF_LDS_BARRIER() asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")

static __device__ __forceinline__ q4mf_v4i q4mf_make_rsrc(const void * base, const uint32_t num_bytes) {
    union { q4mf_v4i v; struct { const void * p; uint32_t range; uint32_t cfg; } s; } u;
    u.s.p     = base;
    u.s.range = num_bytes;
    u.s.cfg   = 0x00020000u;   // gfx9 raw buffer dword3, as mmq-q8-mf.cu
    return u.v;
}

static __device__ __forceinline__ int q4mf_copy(const int v) {   // a v_mov that is neither coalesced nor hoisted
    int r;
    asm volatile("v_mov_b32_e32 %0, %1" : "=v"(r) : "v"(v));
    return r;
}

// opaque: keeps the packed bytes, so that each is converted by one v_cvt_f32_ubyteN (LLVM would extract it from the header first)
static __device__ __forceinline__ uint32_t q4mf_opaque(uint32_t v) {
    asm("" : "+v"(v));
    return v;
}

static __device__ __forceinline__ float q4mf_half(const uint32_t bits) {
    union { uint16_t u; _Float16 h; } c;
    c.u = (uint16_t) bits;
    return (float) c.h;
}

// split-K partition: first unit of WG g, owner of unit u. U * G < 2^32 is checked by the host.
static __device__ __forceinline__ int q4mf_u0(const int g, const int U, const int G) {
    return (int) (((uint32_t) g * (uint32_t) U) / (uint32_t) G);
}
static __device__ __forceinline__ int q4mf_owner(const int u, const int U, const int G) {
    return (int) ((((uint32_t) u + 1u) * (uint32_t) G - 1u) / (uint32_t) U);
}

static __device__ __forceinline__ int q4mf_iq4_lut(const int x) {
    return (int) (__builtin_amdgcn_perm((uint32_t) (q4mf_iq4_lo >> 32), (uint32_t) q4mf_iq4_lo, (uint32_t) x) ^
                  __builtin_amdgcn_perm((uint32_t) (q4mf_iq4_hi >> 32), (uint32_t) q4mf_iq4_hi, (uint32_t) x ^ 0x08080808u));
}

template <int X> static __device__ __forceinline__ int q4mf_swz(const int v) {   // value of lane (l ^ X) within 32 lanes
    return __builtin_amdgcn_ds_swizzle(v, (X << 10) | 0x1f);
}
template <int X> static __device__ __forceinline__ float q4mf_max_step(const float v) {
    union { float f; int i; } u;
    u.f = v;
    u.i = q4mf_swz<X>(u.i);
    return fmaxf(v, u.f);
}
#endif // Q4MF_DEVICE

// as quantize_glu_apply (quantize.cu); GGML_GLU_OP_COUNT = no GLU
template <ggml_glu_op op>
static __device__ __forceinline__ float q4mf_glu(const float gate, const float up, const float alpha, const float limit) {
    if constexpr (op == GGML_GLU_OP_SWIGLU) {
        return ggml_cuda_op_silu_single(gate) * up;
    } else if constexpr (op == GGML_GLU_OP_GEGLU) {
        return ggml_cuda_op_gelu_single(gate) * up;
    } else {
        static_assert(op == GGML_GLU_OP_SWIGLU_OAI, "q4mf: unsupported glu op");
        return ggml_cuda_op_swiglu_oai_single(gate, up, alpha, limit);
    }
}

// Pre-pass: quantize src1 (q8_1 style: d = amax / 127 per 32 values) once per call and zero the split-K tickets.
// op != COUNT: src1 is a GLU that was not computed, y = its gate and up = its up input.
// Grid (S super-blocks, M / 4 rounded up), 32 threads per sub-block, 4 columns per thread; columns >= M are written as zeros.
// Element i of a sub-block goes to byte e of lane group g. The K-quants store values 0..31 of a sub-block in one nibble of 32
// consecutive bytes (g = i / 8, e = i % 8); IQ4_XS stores value i and i + 16 in the two nibbles of byte i, so one raw weight
// dword feeds both MFMAs of the sub-block (g = i % 16 / 4, e = 4 * (i / 16) + i % 4).
template <bool iq4, ggml_glu_op op>
static __global__ void __launch_bounds__(Q4MF_NT)
q4mf_pre(const float * __restrict__ y, const int64_t s1, const float * __restrict__ up, const int64_t us1, const float alpha,
         const float limit, const int S, const int M, char * __restrict__ act, uint32_t * __restrict__ tickets, const int n_tickets) {
#ifdef Q4MF_DEVICE
    const int nthr = gridDim.x * gridDim.y * Q4MF_NT;
    for (int t = (blockIdx.y * gridDim.x + blockIdx.x) * Q4MF_NT + threadIdx.x; t < n_tickets; t += nthr) {
        tickets[t] = 0u;
    }
    const int ks = blockIdx.x;
    const int c0 = 4 * blockIdx.y;
    const int b  = threadIdx.x >> 5;
    const int i  = threadIdx.x & 31;
    const int g  = iq4 ? (i & 15) >> 2 : i >> 3;
    const int e  = iq4 ? ((i >> 4) << 2) + (i & 3) : i & 7;
    const int64_t k = (int64_t) ks * QK_K + threadIdx.x;

    float x[4], u[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {   // all loads first
        const bool ok = c0 + r < M;   // uniform
        x[r] = ok ? y[(c0 + r) * s1 + k] : 0.0f;
        u[r] = ok && op != GGML_GLU_OP_COUNT ? up[(c0 + r) * us1 + k] : 0.0f;
    }
    char * st = act + ((int64_t) (c0 / Q4MF_CT) * S + ks) * q4mf_astage(iq4);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if constexpr (op != GGML_GLU_OP_COUNT) {
            x[r] = c0 + r < M ? q4mf_glu<op>(x[r], u[r], alpha, limit) : 0.0f;
        }
        float amax = fabsf(x[r]);
        amax = q4mf_max_step<16>(amax);
        amax = q4mf_max_step< 8>(amax);
        amax = q4mf_max_step< 4>(amax);
        amax = q4mf_max_step< 2>(amax);
        amax = q4mf_max_step< 1>(amax);
        const float d_inv_raw = amax > 0.0f ? 127.0f / amax : 0.0f;
        const float d_inv     = isfinite(d_inv_raw) ? d_inv_raw : 0.0f;
        const float d         = d_inv > 0.0f ? amax / 127.0f : 0.0f;
        const int   q         = (int) roundf(x[r] * d_inv);

        const int ct = c0 % Q4MF_CT + r;
        st[b * 512 + (g * Q4MF_CT + ct) * 8 + e] = (char) q;
        int isum = 0;
        if constexpr (!iq4) {
            isum = q;
            isum += q4mf_swz<16>(isum);
            isum += q4mf_swz< 8>(isum);
            isum += q4mf_swz< 4>(isum);
            isum += q4mf_swz< 2>(isum);
            isum += q4mf_swz< 1>(isum);
        }
        if (i == 0) {
            float * f = (float *) (st + Q4MF_AQ);
            f[b * Q4MF_CT + ct] = d;
            if constexpr (!iq4) {
                f[(Q4MF_KB + b) * Q4MF_CT + ct] = d * (float) isum;
            }
        }
    }
#else
    GGML_UNUSED(y); GGML_UNUSED(s1); GGML_UNUSED(up); GGML_UNUSED(us1); GGML_UNUSED(alpha); GGML_UNUSED(limit); GGML_UNUSED(S);
    GGML_UNUSED(M); GGML_UNUSED(act); GGML_UNUSED(tickets); GGML_UNUSED(n_tickets);
    NO_DEVICE_CODE;
#endif // Q4MF_DEVICE
}

// H = 1: M = 1..16, H = 2: M = 17..32 (each weight unit is read once and used against both column halves).
template <ggml_type type, int H>
static __global__ void __launch_bounds__(Q4MF_NT, q4mf_wgs_per_cu(H))
q4mf_mul_mat(const char * __restrict__ W, const uint32_t wbytes, const uint32_t row_stride, const uint32_t unit_stride,
             const uint32_t tile_stride, const char * __restrict__ act, const uint32_t abytes, const int S, const int U, const int G,
             const int M, float * __restrict__ out, const int64_t out_s1, float * part, uint32_t * tickets) {
#ifdef Q4MF_DEVICE
    using T = q4mf_traits<type>;
    constexpr int ASTAGE = q4mf_astage<type>();
    constexpr int RC     = q4mf_row_chunks<type>();
    constexpr int LROW   = 16 * RC;                // LDS bytes per row
    constexpr int NW     = Q4MF_RT * RC;           // weight chunks
    constexpr int NA     = ASTAGE / 16;            // activation chunks per half
    constexpr int NC     = q4mf_chunks<type, H>();
    constexpr int NL     = q4mf_loads<type, H>();
    constexpr bool DUMMY = q4mf_has_dummy<type, H>();
    static_assert(NW % 64 == 0 && (DUMMY || NC % 64 == 0), "q4mf: one wave's load must use a single buffer");
    static_assert(q4mf_lds<type, H>() <= 65536 / q4mf_wgs_per_cu(H), "q4mf: LDS budget");
    __shared__ __attribute__((aligned(16))) char lds[q4mf_lds<type, H>()];

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = q4mf_u0(g,     U, G);
    const int u1   = q4mf_u0(g + 1, U, G);   // > u0 since G <= U
    const int j    = lane & 15;              // weight row (srcA / srcB fragment) within the wave; K-quants: also the column of D
    const int gq   = lane >> 4;              // k group of the fragments, row group (IQ4_XS: column group) of D

    const char * lr = lds + (16 * w + j) * LROW;        // the weight row of the lane's srcA fragment
    const char * ld = lds + (16 * w + 4 * gq) * LROW;   // K-quants: the first of the 4 weight rows of the lane's part of D

    // chunk n = tid + 256 i: byte offset within the unit (va) and, per wave, the buffer it comes from (from_w)
    constexpr uint32_t OOB = 0x80000000u;
    uint32_t va[NL];
    bool     from_w[NL];
#pragma unroll
    for (int i = 0; i < NL; ++i) {
        const int n0 = 64 * w + Q4MF_NT * i;       // uniform
        from_w[i] = n0 < NW || (!DUMMY && n0 >= NC);
        const int n = !DUMMY && n0 >= NC ? tid : tid + Q4MF_NT * i;
        if (from_w[i]) {
            va[i] = (uint32_t) (n / RC) * row_stride + (uint32_t) min(16 * (n % RC), T::block - 16);
        } else {
            const int  h  = H > 1 && n - NW >= NA ? 1 : 0;
            const int  q  = n - NW - h * NA;
            const int  Mh = M - h * Q4MF_CT;
            const bool ok = n < NC && (q < 256 ? 2 * (q & 7) < Mh : 4 * (q & 3) < Mh);
            va[i] = ok ? (uint32_t) (h * S * ASTAGE + q * 16) : OOB;
        }
    }
    const int nl   = tid + Q4MF_NT * (NL - 1);     // last round: LDS address of the chunk, dummy slot or the repeated chunk
    char *    last = lds + 16 * (nl < NC ? nl : DUMMY ? NC + lane : tid);

    const q4mf_v4i wrsrc = q4mf_make_rsrc(W,   wbytes);
    const q4mf_v4i arsrc = q4mf_make_rsrc(act, abytes);

    struct regs { q4mf_v4i c[NL]; };
    int ui = u0, it = u0 / S, iks = u0 - (u0 / S) * S;
    auto issue_next = [&](regs & R) __attribute__((always_inline)) {
        const bool     live = ui < u1;
        const uint32_t sw   = live ? (uint32_t) it * tile_stride + (uint32_t) iks * unit_stride : wbytes;
        const uint32_t sa   = live ? (uint32_t) iks * ASTAGE : abytes;
#pragma unroll
        for (int i = 0; i < NL; ++i) {
            R.c[i] = q4mf_buf_x4(from_w[i] ? wrsrc : arsrc, (int) ((from_w[i] ? sw : sa) + va[i]), 0, 0);
        }
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++it;
        }
    };

    // branch-free: a divergent ds_write would split the block and drain the prefetch
    auto commit = [&](const regs & R) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < NL - 1; ++i) {
            *(q4mf_v4i *) (lds + (tid + Q4MF_NT * i) * 16) = R.c[i];
        }
        *(q4mf_v4i *) last = R.c[NL - 1];
    };

    const q4mf_v4f zero4 = {0.0f, 0.0f, 0.0f, 0.0f};
    q4mf_v4f acc[H];   // per half: column j, rows 4 * gq .. + 3 (IQ4_XS: row j, columns 4 * gq .. + 3)
    q4mf_v4f au[H];    // the same for the current unit, without the factor d
#pragma unroll
    for (int h = 0; h < H; ++h) {
        acc[h] = zero4;
    }

    // Scheduling fence, after every pair of sub-blocks (H = 1) or every sub-block (H = 2), i.e. every 4 int8 MFMAs: without it
    // the LDS reads of later sub-blocks are hoisted over earlier ones and the kernel spills at the VGPR cap.
    auto fence = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            asm volatile("" : "+v"(au[h]));
        }
        __builtin_amdgcn_sched_barrier(0);
    };

    // sub-block b: w0 / w1 = the lane's 4 + 4 int8 weights (row j), sc = scale of the 4 rows of D (q4mf_v4f) or of row j (float)
    auto sub_block = [&](const int b, const int w0, const int w1, const auto sc) __attribute__((always_inline)) {
        q4mf_v4i s[H];
        q4mf_v4f f[H];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const char * la = lds + NW * 16 + h * ASTAGE;
            const int2   a  = *(const int2 *) (la + b * 512 + lane * 8);
            const q4mf_v4i z = {0, 0, 0, 0};
            if constexpr (T::iq4) {
                f[h] = *(const q4mf_v4f *) (la + Q4MF_AQ + b * 64 + gq * 16) * sc;
                s[h] = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z,    0, 0, 0);
                s[h] = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s[h], 0, 0, 0);
            } else {
                f[h] = sc * *(const float *) (la + Q4MF_AQ + b * 64 + j * 4);
                s[h] = __builtin_amdgcn_mfma_i32_16x16x16i8(w0, a.x, z,    0, 0, 0);
                s[h] = __builtin_amdgcn_mfma_i32_16x16x16i8(w1, a.y, s[h], 0, 0, 0);
            }
        }
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const q4mf_v4f t = {(float) s[h][0], (float) s[h][1], (float) s[h][2], (float) s[h][3]};
            au[h] = b == 0 ? t * f[h] : au[h] + t * f[h];
        }
        if (H > 1 || b % 2 == 1) {
            fence();
        }
    };

    auto compute = [&]() __attribute__((always_inline)) {
        constexpr int m4 = 0x0F0F0F0F;
        q4mf_v4f d;
        if constexpr (T::iq4) {                   // header {d | scales_h << 16, scales_l}
            const int2     hd = *(const int2 *) lr;
            const uint32_t h0 = (uint32_t) hd.x, h1 = (uint32_t) hd.y;
            const float    d1 = q4mf_half(h0);
            d = q4mf_v4f{d1, d1, d1, d1};
#pragma unroll
            for (int b = 0; b < Q4MF_KB; ++b) {   // sub-block 7 lies in the overlapping 9th chunk
                const int v  = *(const int *) (lr + T::qs + 16 * b + (b == 7 ? LROW - T::block : 0) + 4 * gq);
                const int ls = (int) (((h1 >> (4 * b)) & 15u) | (((h0 >> (16 + 2 * b)) & 3u) << 4));
                sub_block(b, q4mf_iq4_lut(v & m4), q4mf_iq4_lut((v >> 4) & m4), (float) (ls - 32));
            }
        } else {                                  // header {d | dmin << 16, scales[12]}, as get_scale_min_k4 but 4 at a time
            {   // min term of all 8 sub-blocks: srcA = -dmin * min (row j, sub-block 4 p + gq), srcB = da * isum
                const q4mf_v4i hd = *(const q4mf_v4i *) lr;
                const uint32_t h2 = (uint32_t) hd[2], h3 = (uint32_t) hd[3];
                const uint32_t mn[2] = {h2 & 0x3F3F3F3Fu, ((h3 >> 4) & 0x0F0F0F0Fu) | ((h2 >> 2) & 0x30303030u)};
                const float    dm    = -q4mf_half((uint32_t) hd[0] >> 16);
                const float    m0    = dm * (float) ((mn[0] >> (8 * gq)) & 0xFFu);
                const float    m1    = dm * (float) ((mn[1] >> (8 * gq)) & 0xFFu);
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    const float * ds = (const float *) (lds + NW * 16 + h * ASTAGE + Q4MF_AQ + Q4MF_AF) + lane;
                    acc[h] = __builtin_amdgcn_mfma_f32_16x16x4f32(m0, ds[0],  acc[h], 0, 0, 0);
                    acc[h] = __builtin_amdgcn_mfma_f32_16x16x4f32(m1, ds[64], acc[h], 0, 0, 0);
                }
            }
            uint32_t sc[4][2];   // 8 scales, one per byte, of the 4 rows of D
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const q4mf_v4i hd = *(const q4mf_v4i *) (ld + r * LROW);
                const uint32_t h1 = (uint32_t) hd[1], h3 = (uint32_t) hd[3];
                sc[r][0] = q4mf_opaque(h1 & 0x3F3F3F3Fu);
                sc[r][1] = q4mf_opaque((h3 & 0x0F0F0F0Fu) | ((h1 >> 2) & 0x30303030u));
                d[r] = q4mf_half((uint32_t) hd[0]);
            }
            auto scales = [&](const int b) __attribute__((always_inline)) {
                const int wd = b >> 2, sh = 8 * (b & 3);
                return q4mf_v4f{(float) ((sc[0][wd] >> sh) & 0xFFu), (float) ((sc[1][wd] >> sh) & 0xFFu),
                                (float) ((sc[2][wd] >> sh) & 0xFFu), (float) ((sc[3][wd] >> sh) & 0xFFu)};
            };
            uint32_t x0 = 0, x1 = 0;
            if constexpr (T::qh >= 0) {
                const int2 qh = *(const int2 *) (lr + T::qh + 8 * gq);
                x0 = (uint32_t) qh.x;
                x1 = (uint32_t) qh.y;
            }
#pragma unroll
            for (int p = 0; p < Q4MF_KB / 2; ++p) {
                const int2 v = *(const int2 *) (lr + T::qs + 32 * p + 8 * gq);
                int lo0 = v.x & m4, lo1 = v.y & m4, hi0 = (v.x >> 4) & m4, hi1 = (v.y >> 4) & m4;
                if constexpr (T::qh >= 0) {   // bit 2p / 2p + 1 of each qh byte is bit 4 of the low / high nibble's value
                    constexpr int m1 = 0x10101010;
                    lo0 |= (int) ((x0 >> (2 * p))     << 4) & m1;
                    lo1 |= (int) ((x1 >> (2 * p))     << 4) & m1;
                    hi0 |= (int) ((x0 >> (2 * p + 1)) << 4) & m1;
                    hi1 |= (int) ((x1 >> (2 * p + 1)) << 4) & m1;
                }
                sub_block(2 * p,     lo0, lo1, scales(2 * p));
                sub_block(2 * p + 1, hi0, hi1, scales(2 * p + 1));
            }
        }
#pragma unroll
        for (int h = 0; h < H; ++h) {
            acc[h] += au[h] * d;
        }
    };

    constexpr size_t SLOT = (size_t) H * Q4MF_CT * Q4MF_RT;   // floats per partial tile
    int ct = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_unit = [&](const int uc) __attribute__((always_inline)) {
        if (cks == S - 1 || uc == u1 - 1) {   // uniform
            const int  ts   = ct * S;
            const bool full = ts >= u0 && ts + S <= u1;
            const int  slot = ts < u0 ? 0 : 1;
            const int  cf   = q4mf_copy(T::iq4 ? 4 * gq : j);   // opaque: keeps the store addresses from being hoisted
#pragma unroll
            for (int h = 0; h < H; ++h) {
#pragma unroll
                for (int r = 0; r < (T::iq4 ? 4 : 1); ++r) {
                    const int col = h * Q4MF_CT + cf + r;
                    float *   to  = full ? out + (int64_t) col * out_s1 + ct * Q4MF_RT
                                         : part + ((size_t) g * 2 + slot) * SLOT + col * Q4MF_RT;
                    if (col < M) {
                        if constexpr (T::iq4) {
                            to[16 * w + j] = acc[h][r];
                        } else {
                            *(q4mf_v4f_a4 *) (to + 16 * w + 4 * gq) = acc[h];
                        }
                    }
                }
                acc[h] = zero4;
            }
        }
        if (++cks == S) {
            cks = 0;
            ++ct;
        }
    };

    regs R[Q4MF_P];
#pragma unroll
    for (int p = 0; p < Q4MF_P; ++p) {
        issue_next(R[p]);
        asm volatile("" ::: "memory");
    }
    for (int u = u0; u < u1; u += Q4MF_P) {
#pragma unroll
        for (int p = 0; p < Q4MF_P; ++p) {
            commit(R[p]);
            issue_next(R[p]);
            Q4MF_LDS_BARRIER();   // weights and activations of all 4 waves are in LDS
            if (u + p < u1) {
                compute();
                end_of_unit(u + p);
            }
            Q4MF_LDS_BARRIER();   // LDS is free for the next unit
        }
    }

    // split tiles: the last WG to arrive sums the partials in ascending WG order (cf. q8mf6_det_epilogue)
    const int  tA = u0 / S;
    const int  tB = (u1 - 1) / S;
    const bool pA = tA * S < u0 || tA * S + S > u1;
    const bool pB = tB != tA && tB * S + S > u1;
    if (!pA && !pB) {
        return;
    }
    asm volatile("" ::: "memory");
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    uint32_t * s_last = (uint32_t *) lds;   // the stream is done with it
    if (tid < 2) {
        uint32_t last = 0u;
        if (tid == 0 ? pA : pB) {
            const int ts = (tid == 0 ? tA : tB) * S;
            const uint32_t prev = __hip_atomic_fetch_add(&tickets[tid == 0 ? tA : tB], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            last = prev == (uint32_t) (q4mf_owner(ts + S - 1, U, G) - q4mf_owner(ts, U, G));
        }
        s_last[tid] = last;
    }
    __syncthreads();
    if (!s_last[0] && !s_last[1]) {
        return;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    asm volatile("" ::: "memory");
    const q4mf_v4i prsrc = q4mf_make_rsrc(part, (uint32_t) ((size_t) G * 2 * SLOT * sizeof(float)));
    for (int k = 0; k < 2; ++k) {
        if (!s_last[k]) {
            continue;
        }
        const int t  = k == 0 ? tA : tB;
        const int ts = t * S;
        const int g0 = q4mf_owner(ts,         U, G);
        const int g1 = q4mf_owner(ts + S - 1, U, G);
        // M * 16 items of 4 rows, thread t has items t + 256 h. Partials of WGs > g1 and columns >= M: out of range, 0.
        q4mf_v4f sum[H];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            sum[h] = q4mf_v4f{0.0f, 0.0f, 0.0f, 0.0f};
        }
        for (int gg = g0; gg <= g1; gg += Q4MF_NR) {
            q4mf_v4i p[H][Q4MF_NR];
#pragma unroll
            for (int n = 0; n < Q4MF_NR; ++n) {
                // a tile starts in slot 1 of its first WG and continues in slot 0 of the others
                const uint32_t o = ((uint32_t) (gg + n) * 2 + (gg + n == g0 ? 1 : 0)) * (uint32_t) (SLOT * sizeof(float));
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    const bool ok = gg + n <= g1 && h * Q4MF_CT + (tid >> 4) < M;
                    p[h][n] = q4mf_buf_x4(prsrc, (int) (ok ? o + (uint32_t) (tid + h * Q4MF_NT) * 16 : OOB), 0, 0);
                }
            }
#pragma unroll
            for (int n = 0; n < Q4MF_NR; ++n) {
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    union { q4mf_v4i i; q4mf_v4f f; } v;
                    v.i = p[h][n];
                    sum[h] += v.f;
                }
            }
        }
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const int col = h * Q4MF_CT + (tid >> 4);
            if (col < M) {
                *(q4mf_v4f_a4 *) (out + (int64_t) col * out_s1 + t * Q4MF_RT + 4 * (tid & 15)) = sum[h];
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(row_stride); GGML_UNUSED(unit_stride); GGML_UNUSED(tile_stride); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S);
    GGML_UNUSED(U); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1); GGML_UNUSED(part);
    GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // Q4MF_DEVICE
}

// natural rows -> [tile][super-block][64 rows][block], a permutation of whole blocks (8 B words: every block size is a multiple)
static __global__ void q4mf_repack(const uint64_t * __restrict__ W, const int S, const int bw, const int64_t n_words,
                                   uint64_t * __restrict__ P) {
    for (int64_t i = (int64_t) blockIdx.x * Q4MF_NT + threadIdx.x; i < n_words; i += (int64_t) gridDim.x * Q4MF_NT) {
        const int64_t blk = i / bw;
        const int64_t r   = blk % Q4MF_RT;
        const int64_t u   = blk / Q4MF_RT;
        P[i] = W[((u / S * Q4MF_RT + r) * S + u % S) * bw + i % bw];
    }
}

struct q4mf_cfg { int mmin, mmax, repack; };   // M range (mmax = 0: off)

static const q4mf_cfg & q4mf_get_cfg() {
    static const q4mf_cfg cfg = [] {
        auto env = [](const char * name, const int def) {
            const char * v = getenv(name);
            return v == nullptr || *v == '\0' ? def : atoi(v);
        };
        q4mf_cfg c;
        // M = 1, 2: stock MMVQ is faster (stage 53: 40 vs 70 us at M = 1). M = 25..32: v1 lost to stock MMQ (pp32 446 vs 506 t/s),
        // v2 won or tied in all 6 op timings at M = 32 (stage 53v3b, 131..174 vs 155..183 us) and v3 only removes work from it.
        c.mmin   = std::max(1, env("GGML_HIP_Q4_MF_MIN", 3));
        c.mmax   = env("GGML_HIP_Q4_MF", 0) == 0 ? 0 : std::max(0, std::min(2 * Q4MF_CT, env("GGML_HIP_Q4_MF_MAX", 32)));
        c.repack = std::max(0, std::min(2, env("GGML_HIP_Q4_MF_REPACK", 0)));
        return c;
    }();
    return cfg;
}

// GGML_HIP_Q4_MF_REPACK: the unit-contiguous copy of src0, cached (1) or rebuilt in a pool buffer on every call (2)
static const char * q4mf_get_packed(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_cuda_pool_alloc<char> & tmp) {
    static std::map<std::tuple<const void *, int64_t, int64_t, int, int>, char *> cache;
    static std::mutex mu;
    const size_t nbytes = ggml_nbytes(src0);
    auto fill = [&](char * P) {
        const int64_t n_words = (int64_t) (nbytes / sizeof(uint64_t));
        const int     grid    = (int) std::min<int64_t>((n_words + Q4MF_NT - 1) / Q4MF_NT, 65535);
        q4mf_repack<<<grid, Q4MF_NT, 0, ctx.stream()>>>((const uint64_t *) src0->data, (int) (src0->ne[0] / QK_K),
            (int) (ggml_type_size(src0->type) / sizeof(uint64_t)), n_words, (uint64_t *) P);
        CUDA_CHECK(cudaGetLastError());
        return P;
    };
    if (q4mf_get_cfg().repack == 2) {
        return fill(tmp.alloc(ctx.pool(), nbytes));
    }
    std::lock_guard<std::mutex> lock(mu);
    char *& P = cache[{src0->data, src0->ne[0], src0->ne[1], (int) src0->type, ctx.device}];
    if (P == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &P, nbytes));
        fill(P);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));   // another context's stream may use the copy next
    }
    return P;
}

template <bool iq4>
static void q4mf_launch_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const bool fuse_glu, const int S, const int M,
                            char * act, uint32_t * tickets, const int n_tickets) {
    const dim3 grid(S, (M + 3) / 4, 1);   // the kernel loads activations in chunks of 2 and 4 columns: zero-pad to a multiple of 4
    cudaStream_t stream = ctx.stream();
    if (!fuse_glu) {
        q4mf_pre<iq4, GGML_GLU_OP_COUNT><<<grid, Q4MF_NT, 0, stream>>>((const float *) src1->data, src1->nb[1] / sizeof(float),
            nullptr, 0, 0.0f, 0.0f, S, M, act, tickets, n_tickets);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // inputs as in quantize_glu_mmq_q8_1_cuda (quantize.cu)
    const ggml_tensor * gate = src1->src[0];
    const ggml_tensor * up   = src1->src[1] != nullptr ? src1->src[1] : gate;
    const float * gate_d = (const float *) gate->data;
    const float * up_d   = (const float *) up->data;
    if (src1->src[1] == nullptr) {
        const bool swapped = ggml_get_op_params_i32(src1, 1);
        gate_d += swapped ? src1->ne[0] : 0;
        up_d   += swapped ? 0 : src1->ne[0];
    }
    const int64_t gs1 = gate->nb[1] / sizeof(float);
    const int64_t us1 = up->nb[1] / sizeof(float);
    const float alpha = ggml_get_op_params_f32(src1, 2);
    const float limit = ggml_get_op_params_f32(src1, 3);
    switch (ggml_get_glu_op(src1)) {
        case GGML_GLU_OP_SWIGLU:
            q4mf_pre<iq4, GGML_GLU_OP_SWIGLU><<<grid, Q4MF_NT, 0, stream>>>(gate_d, gs1, up_d, us1, 0.0f, 0.0f, S, M, act, tickets, n_tickets);
            break;
        case GGML_GLU_OP_GEGLU:
            q4mf_pre<iq4, GGML_GLU_OP_GEGLU><<<grid, Q4MF_NT, 0, stream>>>(gate_d, gs1, up_d, us1, 0.0f, 0.0f, S, M, act, tickets, n_tickets);
            break;
        case GGML_GLU_OP_SWIGLU_OAI:
            q4mf_pre<iq4, GGML_GLU_OP_SWIGLU_OAI><<<grid, Q4MF_NT, 0, stream>>>(gate_d, gs1, up_d, us1, alpha, limit, S, M, act, tickets, n_tickets);
            break;
        default:
            GGML_ABORT("q4_mf: unsupported glu op");
    }
    CUDA_CHECK(cudaGetLastError());
}

struct q4mf_geom {
    int H, S, n_tiles, U, G;
    bool split;   // some tile is shared by several WGs: needs `part` and tickets
    q4mf_geom(const ggml_tensor * src0, const int M, const int nsm) {
        H       = M > Q4MF_CT ? 2 : 1;
        S       = (int) (src0->ne[0] / QK_K);
        n_tiles = (int) (src0->ne[1] / Q4MF_RT);
        U       = n_tiles * S;
        G       = std::min(U, q4mf_wgs_per_cu(H) * nsm);
        split   = U % G != 0 || (U / G) % S != 0;
        GGML_ASSERT(((uint64_t) U + 1) * (uint64_t) G <= UINT32_MAX);   // q4mf_u0, q4mf_owner
    }
};

template <ggml_type type>
static void q4mf_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const int M, const char * act, const size_t abytes,
                        uint32_t * tickets, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    const q4mf_geom q(src0, M, ggml_cuda_info().devices[ctx.device].nsm);
    const int64_t   dst_s1 = dst->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (q.split) {
        part.alloc((size_t) q.G * 2 * q.H * Q4MF_CT * Q4MF_RT);
    }

    ggml_cuda_pool_alloc<char> packed;
    const bool     pk      = q4mf_get_cfg().repack != 0;
    const char *   W       = pk ? q4mf_get_packed(ctx, src0, packed) : (const char *) src0->data;
    const uint32_t wbytes  = (uint32_t) ggml_nbytes(src0);
    const uint32_t block   = q4mf_traits<type>::block;
    const uint32_t nb01    = (uint32_t) src0->nb[1];
    const uint32_t s_row   = pk ? block : nb01;             // weight row, super-block and tile strides
    const uint32_t s_unit  = pk ? Q4MF_RT * block : block;
    const uint32_t s_tile  = Q4MF_RT * nb01;
    if (q.H == 1) {
        q4mf_mul_mat<type, 1><<<q.G, Q4MF_NT, 0, stream>>>(W, wbytes, s_row, s_unit, s_tile, act, (uint32_t) abytes,
            q.S, q.U, q.G, M, (float *) dst->data, dst_s1, part.get(), tickets);
    } else {
        q4mf_mul_mat<type, 2><<<q.G, Q4MF_NT, 0, stream>>>(W, wbytes, s_row, s_unit, s_tile, act, (uint32_t) abytes,
            q.S, q.U, q.G, M, (float *) dst->data, dst_s1, part.get(), tickets);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool q4mf_covers(const ggml_tensor * src0, const int64_t M, const int cc) {
    return M >= q4mf_get_cfg().mmin && M <= q4mf_get_cfg().mmax && GGML_CUDA_CC_IS_CDNA2(cc) &&
        (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_IQ4_XS) &&
        src0->ne[0] > 0 && src0->ne[0] % QK_K == 0 && src0->ne[1] > 0 && src0->ne[1] % Q4MF_RT == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_is_contiguous(src0) &&
        ggml_nbytes(src0) < (size_t) INT32_MAX - 4096;   // 32-bit buffer offsets, OOB = 2^31
}

bool ggml_cuda_q4_mf_eligible(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    return q4mf_covers(src0, src1->ne[1], cc) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 && ggml_is_contiguous(src1) &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0 &&
        ((uintptr_t) src0->data) % 16 == 0;
}

bool ggml_cuda_q4_mf_pair_eligible(const ggml_tensor * mm0, const ggml_tensor * mm1, const int cc) {
    return mm0->op == GGML_OP_MUL_MAT && mm1->op == GGML_OP_MUL_MAT && mm0->src[1] == mm1->src[1] &&
        (mm0->src[0]->type == GGML_TYPE_IQ4_XS) == (mm1->src[0]->type == GGML_TYPE_IQ4_XS) &&   // same activation layout
        ggml_cuda_q4_mf_eligible(mm0->src[0], mm0->src[1], mm0, cc) && ggml_cuda_q4_mf_eligible(mm1->src[0], mm1->src[1], mm1, cc);
}

void ggml_cuda_mul_mat_q4_mf(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_tensor * dst, ggml_tensor * dst2,
                             const bool fuse_glu) {
    static const bool logged = [] {   // path witness
        GGML_LOG_INFO("ggml_cuda_q4_mf: streaming int8 MFMA Q4_K/Q5_K/IQ4_XS path ran (v3, M = %d..%d, repack %d)\n",
            q4mf_get_cfg().mmin, q4mf_get_cfg().mmax, q4mf_get_cfg().repack);
        return true;
    }();
    GGML_UNUSED(logged);

    const bool iq4 = dst->src[0]->type == GGML_TYPE_IQ4_XS;
    const int  nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int  M   = (int) src1->ne[1];
    ggml_tensor * const dsts[2] = {dst, dst2};
    int n_tickets[2] = {0, 0};   // none if every tile is computed by one WG
    for (int i = 0; i < 2; ++i) {
        if (dsts[i] != nullptr) {
            const q4mf_geom q(dsts[i]->src[0], M, nsm);
            n_tickets[i] = q.split ? q.n_tiles : 0;
        }
    }
    const q4mf_geom q(dst->src[0], M, nsm);
    const size_t    abytes = (size_t) q.H * q.S * q4mf_astage(iq4);

    ggml_cuda_pool_alloc<char>     act(ctx.pool(), abytes);
    ggml_cuda_pool_alloc<uint32_t> tickets(ctx.pool(), std::max(1, n_tickets[0] + n_tickets[1]));
    if (iq4) {
        q4mf_launch_pre<true> (ctx, src1, fuse_glu, q.S, M, act.get(), tickets.get(), n_tickets[0] + n_tickets[1]);
    } else {
        q4mf_launch_pre<false>(ctx, src1, fuse_glu, q.S, M, act.get(), tickets.get(), n_tickets[0] + n_tickets[1]);
    }
    for (int i = 0; i < 2; ++i) {
        if (dsts[i] == nullptr) {
            continue;
        }
        const ggml_tensor * src0 = dsts[i]->src[0];
        uint32_t *          tk   = tickets.get() + (i == 0 ? 0 : n_tickets[0]);
        switch (src0->type) {
            case GGML_TYPE_Q4_K:   q4mf_launch<GGML_TYPE_Q4_K>  (ctx, src0, M, act.get(), abytes, tk, dsts[i]); break;
            case GGML_TYPE_Q5_K:   q4mf_launch<GGML_TYPE_Q5_K>  (ctx, src0, M, act.get(), abytes, tk, dsts[i]); break;
            case GGML_TYPE_IQ4_XS: q4mf_launch<GGML_TYPE_IQ4_XS>(ctx, src0, M, act.get(), abytes, tk, dsts[i]); break;
            default: GGML_ABORT("q4_mf: unsupported type %s", ggml_type_name(src0->type));
        }
    }
}

#else // !GGML_USE_HIP

bool ggml_cuda_q4_mf_eligible(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}
bool ggml_cuda_q4_mf_pair_eligible(const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}
void ggml_cuda_mul_mat_q4_mf(ggml_backend_cuda_context &, const ggml_tensor *, ggml_tensor *, ggml_tensor *, bool) {
    GGML_ABORT("q4_mf: HIP only");
}

#endif // GGML_USE_HIP
