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
//  * MFMA: srcA = activations (16 columns x 16 k), srcB = weights (16 k x 16 rows); lane l holds weight row l % 16 and columns
//    4 * (l / 16) .. + 3 of D. 2 MFMA per sub-block and half into a fresh i32 tile, then
//    acc += dot * ((d * sc) * da) - (dmin * m) * (da * isum) in f32 pairs (v_pk_fma_f32; IQ4_XS has no min term).
//  * deterministic split-K: WG g streams units [gU/G, (g+1)U/G) of the flattened (tile, super-block) space. Tiles inside the
//    range are stored directly, the <= 2 split tiles go to `part`; the last WG to arrive at a split tile sums its partials in
//    ascending WG order, so the result does not depend on the arrival order. The tickets are zeroed by the pre-pass.
//  * M not a multiple of 16: activation columns >= M are never loaded (out-of-range buffer loads return 0), never stored.
//  * GGML_HIP_Q4_MF_REPACK (default 0): experiment, reads a unit-contiguous copy [tile][super-block][64 rows][block] of the
//    weight instead of the natural layout (same kernel, other strides). 1 = copy cached per weight and never freed (costs the
//    weight's size in VRAM; only for weights that stay put, i.e. llama-bench / server), 2 = copied on every call (correctness
//    runs: test buffers reuse addresses). Q8_0 gained 1.13-1.26x from the same layout (DTREE-0-Q8MF-HBM-CEILING).
#include "mmq-q4-mf.cuh"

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
template <ggml_type type> static constexpr int q4mf_astage() {
    return Q4MF_AQ + Q4MF_AF + (q4mf_traits<type>::has_min ? Q4MF_AF : 0);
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
typedef float q4mf_v2f __attribute__((ext_vector_type(2)));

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

static __device__ __forceinline__ float q4mf_half(const uint32_t bits) {
    union { uint16_t u; _Float16 h; } c;
    c.u = (uint16_t) bits;
    return (float) c.h;
}

// split-K partition: first unit of WG g, owner of unit u
static __device__ __forceinline__ int q4mf_u0(const int g, const int U, const int G) {
    return (int) (((int64_t) g * U) / G);
}
static __device__ __forceinline__ int q4mf_owner(const int u, const int U, const int G) {
    return (int) ((((int64_t) u + 1) * G - 1) / U);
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

// Pre-pass: quantize src1 (q8_1 style: d = amax / 127 per 32 values) once per call and zero the split-K tickets.
// Grid (S super-blocks, columns rounded up to 4), 32 threads per (sub-block, column); columns >= M are written as zeros.
// Element i of a sub-block goes to byte e of lane group g. The K-quants store values 0..31 of a sub-block in one nibble of 32
// consecutive bytes (g = i / 8, e = i % 8); IQ4_XS stores value i and i + 16 in the two nibbles of byte i, so one raw weight
// dword feeds both MFMAs of the sub-block (g = i % 16 / 4, e = 4 * (i / 16) + i % 4).
template <ggml_type type>
static __global__ void __launch_bounds__(Q4MF_NT)
q4mf_pre(const float * __restrict__ y, const int64_t s1, const int S, const int M, char * __restrict__ act,
         uint32_t * __restrict__ tickets, const int n_tiles) {
#ifdef Q4MF_DEVICE
    const int nthr = gridDim.x * gridDim.y * Q4MF_NT;
    for (int t = (blockIdx.y * gridDim.x + blockIdx.x) * Q4MF_NT + threadIdx.x; t < n_tiles; t += nthr) {
        tickets[t] = 0u;
    }
    const int ks = blockIdx.x;
    const int c  = blockIdx.y;
    const int b  = threadIdx.x >> 5;
    const int i  = threadIdx.x & 31;
    const float x = c < M ? y[c * s1 + (int64_t) ks * QK_K + threadIdx.x] : 0.0f;

    float amax = fabsf(x);
    amax = q4mf_max_step<16>(amax);
    amax = q4mf_max_step< 8>(amax);
    amax = q4mf_max_step< 4>(amax);
    amax = q4mf_max_step< 2>(amax);
    amax = q4mf_max_step< 1>(amax);
    const float d_inv_raw = amax > 0.0f ? 127.0f / amax : 0.0f;
    const float d_inv     = isfinite(d_inv_raw) ? d_inv_raw : 0.0f;
    const float d         = d_inv > 0.0f ? amax / 127.0f : 0.0f;
    const int   q         = (int) roundf(x * d_inv);

    char * st = act + ((int64_t) (c / Q4MF_CT) * S + ks) * q4mf_astage<type>();
    const int ct = c % Q4MF_CT;
    const int g  = q4mf_traits<type>::iq4 ? (i & 15) >> 2 : i >> 3;
    const int e  = q4mf_traits<type>::iq4 ? ((i >> 4) << 2) + (i & 3) : i & 7;
    st[b * 512 + (g * Q4MF_CT + ct) * 8 + e] = (char) q;
    int isum = 0;
    if constexpr (q4mf_traits<type>::has_min) {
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
        if constexpr (q4mf_traits<type>::has_min) {
            f[(Q4MF_KB + b) * Q4MF_CT + ct] = d * (float) isum;
        }
    }
#else
    GGML_UNUSED(y); GGML_UNUSED(s1); GGML_UNUSED(S); GGML_UNUSED(M); GGML_UNUSED(act); GGML_UNUSED(tickets);
    GGML_UNUSED(n_tiles);
    NO_DEVICE_CODE;
#endif // Q4MF_DEVICE
}

// H = 1: M = 1..16, H = 2: M = 17..32 (each weight unit is read once and used against both column halves).
template <ggml_type type, int H>
static __global__ void __launch_bounds__(Q4MF_NT, q4mf_wgs_per_cu(H))
q4mf_mul_mat(const char * __restrict__ W, const uint32_t wbytes, const uint32_t row_stride, const uint32_t unit_stride,
             const uint32_t tile_stride, const char * __restrict__ act, const uint32_t abytes, const int S, const int U, const int G,
             const int M, float * __restrict__ out, const int64_t out_s1, float * __restrict__ part, uint32_t * __restrict__ tickets) {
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
    const int j    = lane & 15;              // weight row within the wave
    const int gq   = lane >> 4;              // k group of the fragments, column group of D
    const int c0   = 4 * gq;

    const char * lr = lds + (16 * w + j) * LROW;   // the lane's weight row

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

    q4mf_v2f acc[H][2];   // columns c0 .. c0 + 3 of each half
#pragma unroll
    for (int h = 0; h < H; ++h) {
        acc[h][0] = acc[h][1] = q4mf_v2f{0.0f, 0.0f};
    }

    // Scheduling fence, after every pair of sub-blocks (H = 1) or every column half (H = 2): without it the LDS reads of later
    // sub-blocks are hoisted over earlier ones and the kernel spills at the VGPR cap.
    auto fence = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            asm volatile("" : "+v"(acc[h][0]), "+v"(acc[h][1]));
        }
        __builtin_amdgcn_sched_barrier(0);
    };

    // sub-block b: w0 / w1 = the lane's 4 + 4 int8 weights, sm = {d * scale, dmin * min}
    auto sub_block = [&](const int b, const int w0, const int w1, const q4mf_v2f sm) __attribute__((always_inline)) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const char * la = lds + NW * 16 + h * ASTAGE;
            const int2   a  = *(const int2 *) (la + b * 512 + lane * 8);
            const float4 da = *(const float4 *) (la + Q4MF_AQ + b * 64 + gq * 16);
            const q4mf_v4i z = {0, 0, 0, 0};
            q4mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
            s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
            acc[h][0] += q4mf_v2f{(float) s[0], (float) s[1]} * (q4mf_v2f{da.x, da.y} * sm[0]);
            acc[h][1] += q4mf_v2f{(float) s[2], (float) s[3]} * (q4mf_v2f{da.z, da.w} * sm[0]);
            if constexpr (T::has_min) {
                const float4 ds = *(const float4 *) (la + Q4MF_AQ + Q4MF_AF + b * 64 + gq * 16);   // da * isum
                acc[h][0] -= q4mf_v2f{ds.x, ds.y} * sm[1];
                acc[h][1] -= q4mf_v2f{ds.z, ds.w} * sm[1];
            }
            if (H > 1 || b % 2 == 1) {
                fence();
            }
        }
    };

    auto compute = [&]() __attribute__((always_inline)) {
        constexpr int m4 = 0x0F0F0F0F;
        if constexpr (T::iq4) {                   // header {d | scales_h << 16, scales_l}
            const int2     hd = *(const int2 *) lr;
            const uint32_t h0 = (uint32_t) hd.x, h1 = (uint32_t) hd.y;
            const float    d  = q4mf_half(h0);
#pragma unroll
            for (int b = 0; b < Q4MF_KB; ++b) {   // sub-block 7 lies in the overlapping 9th chunk
                const int v  = *(const int *) (lr + T::qs + 16 * b + (b == 7 ? LROW - T::block : 0) + 4 * gq);
                const int ls = (int) (((h1 >> (4 * b)) & 15u) | (((h0 >> (16 + 2 * b)) & 3u) << 4));
                sub_block(b, q4mf_iq4_lut(v & m4), q4mf_iq4_lut((v >> 4) & m4), q4mf_v2f{d * (float) (ls - 32), 0.0f});
            }
        } else {                                  // header {d | dmin << 16, scales[12]}, as get_scale_min_k4 but 4 at a time
            const q4mf_v4i hd = *(const q4mf_v4i *) lr;
            const uint32_t h1 = (uint32_t) hd[1], h2 = (uint32_t) hd[2], h3 = (uint32_t) hd[3];
            const q4mf_v2f dd = {q4mf_half((uint32_t) hd[0]), q4mf_half((uint32_t) hd[0] >> 16)};
            const uint32_t sc[2] = {h1 & 0x3F3F3F3Fu, (h3 & 0x0F0F0F0Fu)        | ((h1 >> 2) & 0x30303030u)};
            const uint32_t mn[2] = {h2 & 0x3F3F3F3Fu, ((h3 >> 4) & 0x0F0F0F0Fu) | ((h2 >> 2) & 0x30303030u)};
            auto scales = [&](const int b) __attribute__((always_inline)) {
                const int sh = 8 * (b & 3);
                return q4mf_v2f{(float) ((sc[b >> 2] >> sh) & 0xFFu), (float) ((mn[b >> 2] >> sh) & 0xFFu)} * dd;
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
    };

    constexpr size_t SLOT = (size_t) H * Q4MF_CT * Q4MF_RT;   // floats per partial tile
    int ct = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_unit = [&](const int uc) __attribute__((always_inline)) {
        if (cks == S - 1 || uc == u1 - 1) {   // uniform
            const int  ts   = ct * S;
            const bool full = ts >= u0 && ts + S <= u1;
            const int  row  = 16 * w + j;
            const int  slot = ts < u0 ? 0 : 1;
            const int  cf   = q4mf_copy(c0);   // opaque: keeps the store addresses (2 VGPRs per column) from being hoisted
#pragma unroll
            for (int h = 0; h < H; ++h) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int   col = h * Q4MF_CT + cf + r;
                    const float v   = acc[h][r >> 1][r & 1];
                    if (col < M) {
                        if (full) {
                            out[(int64_t) col * out_s1 + ct * Q4MF_RT + row] = v;
                        } else {
                            __hip_atomic_store(part + ((size_t) g * 2 + slot) * SLOT + col * Q4MF_RT + row, v,
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
                acc[h][0] = acc[h][1] = q4mf_v2f{0.0f, 0.0f};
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
    for (int k = 0; k < 2; ++k) {
        if (!s_last[k]) {
            continue;
        }
        const int t  = k == 0 ? tA : tB;
        const int ts = t * S;
        const int g0 = q4mf_owner(ts,         U, G);
        const int g1 = q4mf_owner(ts + S - 1, U, G);
        for (int e = tid; e < M * Q4MF_RT; e += Q4MF_NT) {
            float sum = 0.0f;
            for (int gg = g0; gg <= g1; ++gg) {
                sum += part[((size_t) gg * 2 + (ts < q4mf_u0(gg, U, G) ? 0 : 1)) * SLOT + e];
            }
            out[(int64_t) (e / Q4MF_RT) * out_s1 + t * Q4MF_RT + e % Q4MF_RT] = sum;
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
        // M = 1, 2: stock MMVQ is faster (stage 53: 40 vs 70 us at M = 1). M = 25..32: stock MMQ was (pp32 506 vs 446 t/s).
        c.mmin   = std::max(1, env("GGML_HIP_Q4_MF_MIN", 3));
        c.mmax   = env("GGML_HIP_Q4_MF", 0) == 0 ? 0 : std::max(0, std::min(2 * Q4MF_CT, env("GGML_HIP_Q4_MF_MAX", 24)));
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

template <ggml_type type>
static void q4mf_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    const int     M       = (int) src1->ne[1];
    const int     H       = M > Q4MF_CT ? 2 : 1;
    const int     S       = (int) (src0->ne[0] / QK_K);
    const int     n_tiles = (int) (src0->ne[1] / Q4MF_RT);
    const int     U       = n_tiles * S;
    const int     G       = std::min(U, q4mf_wgs_per_cu(H) * ggml_cuda_info().devices[ctx.device].nsm);
    const int64_t dst_s1  = dst->nb[1] / sizeof(float);
    const size_t  abytes  = (size_t) H * S * q4mf_astage<type>();

    ggml_cuda_pool_alloc<char>     act(ctx.pool(), abytes);
    ggml_cuda_pool_alloc<float>    part(ctx.pool(), (size_t) G * 2 * H * Q4MF_CT * Q4MF_RT);
    ggml_cuda_pool_alloc<uint32_t> tickets(ctx.pool(), n_tiles);

    // the kernel loads activations in chunks of 2 and 4 columns: zero-pad to a multiple of 4
    q4mf_pre<type><<<dim3(S, (M + 3) & ~3, 1), Q4MF_NT, 0, stream>>>(
        (const float *) src1->data, src1->nb[1] / sizeof(float), S, M, act.get(), tickets.get(), n_tiles);

    ggml_cuda_pool_alloc<char> packed;
    const bool     pk      = q4mf_get_cfg().repack != 0;
    const char *   W       = pk ? q4mf_get_packed(ctx, src0, packed) : (const char *) src0->data;
    const uint32_t wbytes  = (uint32_t) ggml_nbytes(src0);
    const uint32_t block   = q4mf_traits<type>::block;
    const uint32_t nb01    = (uint32_t) src0->nb[1];
    const uint32_t s_row   = pk ? block : nb01;             // weight row, super-block and tile strides
    const uint32_t s_unit  = pk ? Q4MF_RT * block : block;
    const uint32_t s_tile  = Q4MF_RT * nb01;
    if (H == 1) {
        q4mf_mul_mat<type, 1><<<G, Q4MF_NT, 0, stream>>>(W, wbytes, s_row, s_unit, s_tile, act.get(), (uint32_t) abytes,
            S, U, G, M, (float *) dst->data, dst_s1, part.get(), tickets.get());
    } else {
        q4mf_mul_mat<type, 2><<<G, Q4MF_NT, 0, stream>>>(W, wbytes, s_row, s_unit, s_tile, act.get(), (uint32_t) abytes,
            S, U, G, M, (float *) dst->data, dst_s1, part.get(), tickets.get());
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_q4_mf_covers(const ggml_tensor * src0, const int64_t M, const int cc) {
    return M >= q4mf_get_cfg().mmin && M <= q4mf_get_cfg().mmax && GGML_CUDA_CC_IS_CDNA2(cc) &&
        (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_IQ4_XS) &&
        src0->ne[0] > 0 && src0->ne[0] % QK_K == 0 && src0->ne[1] > 0 && src0->ne[1] % Q4MF_RT == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_is_contiguous(src0) &&
        ggml_nbytes(src0) < (size_t) INT32_MAX - 4096;   // 32-bit buffer offsets, OOB = 2^31
}

bool ggml_cuda_q4_mf_eligible(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    return ggml_cuda_q4_mf_covers(src0, src1->ne[1], cc) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 && ggml_is_contiguous(src1) &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0 &&
        ((uintptr_t) src0->data) % 16 == 0;
}

void ggml_cuda_mul_mat_q4_mf(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const bool logged = [] {   // path witness
        GGML_LOG_INFO("ggml_cuda_q4_mf: streaming int8 MFMA Q4_K/Q5_K/IQ4_XS path ran (v2, M = %d..%d, repack %d)\n",
            q4mf_get_cfg().mmin, q4mf_get_cfg().mmax, q4mf_get_cfg().repack);
        return true;
    }();
    GGML_UNUSED(logged);
    switch (src0->type) {
        case GGML_TYPE_Q4_K:   q4mf_launch<GGML_TYPE_Q4_K>  (ctx, src0, src1, dst); break;
        case GGML_TYPE_Q5_K:   q4mf_launch<GGML_TYPE_Q5_K>  (ctx, src0, src1, dst); break;
        case GGML_TYPE_IQ4_XS: q4mf_launch<GGML_TYPE_IQ4_XS>(ctx, src0, src1, dst); break;
        default: GGML_ABORT("q4_mf: unsupported type %s", ggml_type_name(src0->type));
    }
}

#else // !GGML_USE_HIP

bool ggml_cuda_q4_mf_covers(const ggml_tensor *, int64_t, int) {
    return false;
}
bool ggml_cuda_q4_mf_eligible(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}
void ggml_cuda_mul_mat_q4_mf(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("q4_mf: HIP only");
}

#endif // GGML_USE_HIP
