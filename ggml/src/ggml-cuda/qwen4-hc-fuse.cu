// S1-Q4-FUSE Track A: fused qwen4exp hyper-connection mix / combine on HIP gfx90a (wave64). See qwen4-hc-fuse.cuh.
//
// Every scalar expression mirrors the unfused kernel it replaces, in the same operand order:
//   norm.cu rms_norm_f32 (fused mul): scale = rsqrtf(sumsq / ncols + eps); y = scale * x * gamma
//   scale.cu: y = s * x + b            unary.cu: sigmoid 1/(1+expf(-x)), silu x/(1+expf(-x))
//   binbcast: mul a*b, add a+b         hc-fuse.cu k_mean_d1: sum over hc from 0.0f in stream order, then / hc
// The two matvecs accumulate in FP32 like mul_mat_vec_f (BF16/F16/F32 weights converted exactly), only the reduction
// order differs (relative error ~1e-7 * sqrt(D)). Q8_0 weights are dequantized exactly (d * q) and dotted with the FP32
// activation (the stock MMVQ path quantizes the activation to q8_1 instead; see qwen4-hc-fuse.cuh).
// The combine is bit-identical to the unfused chain (explicit _rn ops so no FMA contraction merges mul and add).

#include "qwen4-hc-fuse.cuh"
#include "mmq-q8-m1.cuh"
#include "q8-preq-emit.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

// ------------------------------------------------------------------------------------------------------ env gates
static int q4hc_env_int(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

static int q4hc_mode() {
    static const int v = q4hc_env_int("GGML_HIP_Q4_HC_FUSE", 1);  // 0 off, 1 all, 2 mix only, 3 combine only
    return v;
}

bool ggml_cuda_q4hc_enabled() {
    return q4hc_mode() != 0;
}

static std::atomic<uint64_t> g_q4hc_n_calls{0};
static std::atomic<int>      g_q4hc_logged_plan{0};

uint64_t ggml_cuda_q4hc_n_calls() {
    return g_q4hc_n_calls.load(std::memory_order_relaxed);
}

// ------------------------------------------------------------------------------------------------------ device helpers
static __device__ __forceinline__ float q4hc_wave_sum(float v) {  // full wave64
#pragma unroll
    for (int m = 32; m > 0; m >>= 1) {
        v += __shfl_xor(v, m, 64);
    }
    return v;
}

static __device__ __forceinline__ float q4hc_half_wave_sum(float v) {  // within each 32-lane half of the wave
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor(v, m, 64);
    }
    return v;
}

static __device__ __forceinline__ float q4hc_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float q4hc_silu(float x) { return x / (1.0f + expf(-x)); }
static __device__ __forceinline__ float q4hc_h2f(uint32_t bits16) { return __half2float(__ushort_as_half((unsigned short) bits16)); }

// 8 consecutive weights of one row, held raw in registers between load (issued early) and use
template <ggml_type WT> struct q4hc_wg;

template <> struct q4hc_wg<GGML_TYPE_F32> {
    float4 a, b;
    __device__ __forceinline__ void load(const char * row, int idx) {
        const float4 * p = (const float4 *) (row + (size_t) idx * sizeof(float));
        a = p[0];
        b = p[1];
    }
    __device__ __forceinline__ void get(float w[8]) const {
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    }
};

template <> struct q4hc_wg<GGML_TYPE_BF16> {
    uint4 q;
    __device__ __forceinline__ void load(const char * row, int idx) { q = *(const uint4 *) (row + (size_t) idx * 2); }
    __device__ __forceinline__ void get(float w[8]) const {  // bf16 -> f32 is exact: the 16 bits are the high half
        w[0] = __uint_as_float(q.x << 16); w[1] = __uint_as_float(q.x & 0xffff0000u);
        w[2] = __uint_as_float(q.y << 16); w[3] = __uint_as_float(q.y & 0xffff0000u);
        w[4] = __uint_as_float(q.z << 16); w[5] = __uint_as_float(q.z & 0xffff0000u);
        w[6] = __uint_as_float(q.w << 16); w[7] = __uint_as_float(q.w & 0xffff0000u);
    }
};

template <> struct q4hc_wg<GGML_TYPE_F16> {
    uint4 q;
    __device__ __forceinline__ void load(const char * row, int idx) { q = *(const uint4 *) (row + (size_t) idx * 2); }
    __device__ __forceinline__ void get(float w[8]) const {
        w[0] = q4hc_h2f(q.x & 0xffffu); w[1] = q4hc_h2f(q.x >> 16);
        w[2] = q4hc_h2f(q.y & 0xffffu); w[3] = q4hc_h2f(q.y >> 16);
        w[4] = q4hc_h2f(q.z & 0xffffu); w[5] = q4hc_h2f(q.z >> 16);
        w[6] = q4hc_h2f(q.w & 0xffffu); w[7] = q4hc_h2f(q.w >> 16);
    }
};

// block_q8_0 = { ggml_half d; int8_t qs[32]; } = 34 bytes; idx % 8 == 0 so the 8 quants sit at an even offset.
// Wave2: the 8 quants are fetched with 2 (aligned) or 3 (2 mod 4) dword loads + v_alignbit instead of 4 ushort loads.
// The dword window is 4-aligned and starts inside the tensor, so it never crosses a page past the tensor end.
template <> struct q4hc_wg<GGML_TYPE_Q8_0> {
    uint32_t q0, q1;
    float    d;
    __device__ __forceinline__ void load(const char * row, int idx) {
        const char *     blk = row + (size_t) (idx / QK8_0) * sizeof(block_q8_0);
        const uintptr_t  p   = (uintptr_t) (blk + sizeof(ggml_half) + (idx % QK8_0));
        const uint32_t * a   = (const uint32_t *) (p & ~(uintptr_t) 3);
        const uint32_t   sh  = (uint32_t) (p & 3) * 8;  // 0 or 16
        d = q4hc_h2f(*(const uint16_t *) blk);
        const uint32_t w0 = a[0];
        const uint32_t w1 = a[1];
        const uint32_t w2 = sh ? a[2] : 0u;
        q0 = __builtin_amdgcn_alignbit(w1, w0, sh);  // ({w1,w0} >> sh)[31:0]
        q1 = __builtin_amdgcn_alignbit(w2, w1, sh);
    }
    __device__ __forceinline__ void get(float w[8]) const {  // dequantize_q8_0: (float) q * d
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k]     = (float) (int8_t) ((q0 >> (8 * k)) & 0xff) * d;
            w[k + 4] = (float) (int8_t) ((q1 >> (8 * k)) & 0xff) * d;
        }
    }
};

static_assert(sizeof(block_q8_0) == 34, "block_q8_0 layout");

// Wave3A (GGML_HIP_Q4_WAVE3A=1): same bytes and math as q4hc_wg<Q8_0> (bit-identical weights), but
//  - the dword window is derived by pointer arithmetic (no uintptr_t round-trip), so the loads stay global_load
//    instead of flat_load (flat also ties up lgkmcnt and blocks the scalar/LDS waits);
//  - the third dword is loaded unconditionally from a selected address (a[1] when aligned, unused then since
//    alignbit(x, w1, 0) == w1) instead of a branch around the load, which serialized the vmcnt waits.
// Same page-safety argument as wave2: every dword is 4-aligned and starts inside the tensor.
struct q4hc_wg_q8w3 {
    uint32_t q0, q1;
    float    d;
    __device__ __forceinline__ void load(const char * row, int idx) {
        const char *     blk = row + (size_t) (idx / QK8_0) * sizeof(block_q8_0);
        const char *     pq  = blk + sizeof(ggml_half) + (idx % QK8_0);
        const uint32_t   mis = (uint32_t) ((uintptr_t) pq & 3);  // 0 or 2
        const uint32_t * a   = (const uint32_t *) (pq - mis);
        const uint32_t   sh  = mis * 8;
        d = q4hc_h2f(*(const uint16_t *) blk);
        const uint32_t w0 = a[0];
        const uint32_t w1 = a[1];
        const uint32_t w2 = a[mis ? 2 : 1];
        q0 = __builtin_amdgcn_alignbit(w1, w0, sh);
        q1 = __builtin_amdgcn_alignbit(w2, w1, sh);
    }
    __device__ __forceinline__ void get(float w[8]) const {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k]     = (float) (int8_t) ((q0 >> (8 * k)) & 0xff) * d;
            w[k + 4] = (float) (int8_t) ((q1 >> (8 * k)) & 0xff) * d;
        }
    }
};
template <ggml_type WT, bool W3>
using q4hc_wgt = std::conditional_t<W3 && WT == GGML_TYPE_Q8_0, q4hc_wg_q8w3, q4hc_wg<WT>>;
// W3 instantiations exist only where they change code: Q8_0 loads (any T) and the T == 1 Q8_1 emission.
template <ggml_type WT, int NT> static constexpr bool q4hc_w3_inst = WT == GGML_TYPE_Q8_0 || NT == 1;
#define Q4HC_PREQ_MAXQB 256  // max E/32 for the fused Q8_1 emission

// 8-wide FMA chain in the same order as wave 1 (w[k] * a[k] accumulated k = 0..7)
static __device__ __forceinline__ float q4hc_dot8(const float w[8], const float4 a, const float4 b, float s) {
    s = fmaf(w[0], a.x, s); s = fmaf(w[1], a.y, s); s = fmaf(w[2], a.z, s); s = fmaf(w[3], a.w, s);
    s = fmaf(w[4], b.x, s); s = fmaf(w[5], b.y, s); s = fmaf(w[6], b.z, s); s = fmaf(w[7], b.w, s);
    return s;
}

// ------------------------------------------------------------------------------------------------- wave2 layout
// Shapes in the Qwen4-35B-A3B GGUF: E=2048, H=4 -> D=8192, R=256, Rout=260 (merged) / 256 (head). Per mix:
//   down 8192x260 (BF16 4.26 MB, Q8_0 2.26 MB) + up 256x8192 (BF16 4.19 MB, Q8_0 2.23 MB) = HBM floor ~6.5 us BF16 /
//   ~3.5 us Q8_0 at ~1.3 TB/s. Wave 1 missed it by 4-6x because k_q4hc_down kept its whole-row weight array in
//   scratch (dynamic index after the `break`ed unroll: 208-528 B/lane private segment) and ran on 65 of 104 CUs.
// Wave 2: 512-thread blocks (8 waves).
//   down: wave w owns 1024-element chunk w of D (NC <= 8 chunks), a block owns Q4HC_RB rows -> 130 blocks x 8 waves.
//         x/gamma are loaded once into registers and reused for rms (sum of squares) and xn; ONE barrier gets the
//         per-stream rms from the 8 chunk partials, a second reduces the 8 chunk dot partials (fixed order).
//   up:   a block owns 64 up-rows (EB = 64/H columns x H streams) -> 128 blocks; lane (wave, i) owns the 8-weight
//         group g = lane + 64 i of the wave's 8 rows, i < R/64; every weight load is issued before lo is touched.
//   mix1 (GGML_HIP_Q4_HC_FUSE_1K=1): both roles in ONE launch. Roles come from a dispatch-order ticket, so every up
//         block that spins on the "down done" counter knows all down blocks already hold a CU (no co-residency
//         assumption). Up blocks prefetch their weights before spinning, so the up HBM stream overlaps the down one.
#define Q4HC_NW 8    // waves per block
#define Q4HC_NTH 512 // threads per block
#define Q4HC_RB 2    // down rows per block

struct q4hc_down_args {
    const float * x;
    int64_t       x_s1, x_s2;  // floats
    const float * gamma;
    int           E, H, NC;
    const char *  W;
    int64_t       w_nb1;
    int           Rout;
    float         eps, s_lo, b_lo;
    float *       lo;
    int64_t       lo_ld;
    float *       xn;
};

struct q4hc_up_args {
    const float * lo;
    int64_t       lo_ld;
    int           R;
    const float * xn;
    const char *  W;
    int64_t       w_nb1;
    int           E, H;
    float *       dst;
    int64_t       dst_ld;
    int32_t *     aq;  // Wave3A: Q8_1 prequant of dst (T == 1) into the claimed preq cache, or nullptr
    float *       ad;
};

template <int NT> struct q4hc_smem_down {
    float ssq[NT][Q4HC_NW];             // per-chunk sum of squares
    float part[Q4HC_NW][Q4HC_RB][NT];   // per-chunk dot partials
};
template <int NT> struct q4hc_smem_up {
    float4 los[NT][128];  // silu(lo), R <= 512
    float  xs[NT][64];    // xn at this block's 64 rows
    float  gl[NT][64];    // xn * sigmoid(u)
};
template <int NT> union q4hc_smem {
    q4hc_smem_down<NT> d;
    q4hc_smem_up<NT>   u;
};

// ---------------------------------------------------------------------------------------- role: norm + down
//   r[t,s] = rsqrtf(sum_e x[t,s,e]^2 / E + eps); xn[t, s*E+e] = (r * x) * gamma[s*E+e]      (norm.cu op order)
//   lo[t, o] = s_lo * dot(W[o, :], xn[t, :]) + b_lo                                          (scale.cu)
// Down block bd (of nbd) owns rows bd*RB .. +RB; it stores xn chunk c iff c % nbd == bd (each chunk exactly once).
template <ggml_type WT, int NT, bool W3>
static __device__ __forceinline__ void q4hc_down_role(const q4hc_down_args & a, const int bd, const int nbd, q4hc_smem_down<NT> & sm) {
    const int  tid  = threadIdx.x;
    const int  lane = tid & 63;
    const int  c    = tid >> 6;  // this wave's chunk
    const bool act  = c < a.NC;
    const int  d0   = c * 1024;
    const int  sh   = act ? d0 / a.E : 0;  // E % 1024 == 0: a chunk never straddles two streams
    const int  e0   = d0 - sh * a.E;
    const int  CPS  = a.E / 1024;          // chunks per stream

    // 1. weights first (2 rows x 2 x 16 B per lane; rows past Rout re-read the last row and are never stored)
    q4hc_wgt<WT, W3> wr[Q4HC_RB][2];
#pragma unroll
    for (int rb = 0; rb < Q4HC_RB; ++rb) {
        const int    o    = min(bd * Q4HC_RB + rb, a.Rout - 1);
        const char * wrow = a.W + (size_t) o * a.w_nb1;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (act) {
                wr[rb][h].load(wrow, d0 + h * 512 + lane * 8);
            }
        }
    }

    // 2. x (all tokens) and gamma for this lane's 16 elements, kept in registers
    float4 xv[NT][4];
    float4 gv[4];
    float  ss[NT];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int off = h * 512 + lane * 8;
        if (act) {
            const float4 * gp = (const float4 *) (a.gamma + d0 + off);
            gv[2 * h + 0] = gp[0];
            gv[2 * h + 1] = gp[1];
        } else {
            gv[2 * h + 0] = gv[2 * h + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (act) {
                const float4 * xp = (const float4 *) (a.x + t * a.x_s2 + sh * a.x_s1 + e0 + off);
                xv[t][2 * h + 0] = xp[0];
                xv[t][2 * h + 1] = xp[1];
            } else {
                xv[t][2 * h + 0] = xv[t][2 * h + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s += xv[t][k].x * xv[t][k].x;
            s += xv[t][k].y * xv[t][k].y;
            s += xv[t][k].z * xv[t][k].z;
            s += xv[t][k].w * xv[t][k].w;
        }
        ss[t] = q4hc_wave_sum(s);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            sm.ssq[t][c] = ss[t];  // 0 for idle waves
        }
    }
    __syncthreads();

    // 3. xn = (r * x) * gamma, stored once; dot with both rows
    const bool store_xn = act && (c % nbd) == bd;
    float      acc[Q4HC_RB][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float sq = 0.0f;
        for (int k = 0; k < CPS; ++k) {  // fixed chunk order -> deterministic
            sq += sm.ssq[t][sh * CPS + k];
        }
        const float r = rsqrtf(sq / (float) a.E + a.eps);
        float4      y[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            y[k].x = r * xv[t][k].x * gv[k].x;
            y[k].y = r * xv[t][k].y * gv[k].y;
            y[k].z = r * xv[t][k].z * gv[k].z;
            y[k].w = r * xv[t][k].w * gv[k].w;
        }
        if (store_xn) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float4 * xo = (float4 *) (a.xn + (size_t) t * (a.E * a.H) + d0 + h * 512 + lane * 8);
                xo[0] = y[2 * h + 0];
                xo[1] = y[2 * h + 1];
            }
        }
#pragma unroll
        for (int rb = 0; rb < Q4HC_RB; ++rb) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (act) {
                    float w[8];
                    wr[rb][h].get(w);
                    s = q4hc_dot8(w, y[2 * h + 0], y[2 * h + 1], s);
                }
            }
            acc[rb][t] = s;
        }
    }
#pragma unroll
    for (int rb = 0; rb < Q4HC_RB; ++rb) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = q4hc_wave_sum(acc[rb][t]);
            if (lane == 0) {
                sm.part[c][rb][t] = v;
            }
        }
    }
    __syncthreads();

    // 4. sum the chunk partials in chunk order and apply the SCALE op (s * x + b, as scale.cu)
    if (tid < Q4HC_RB * NT) {
        const int rb = tid / NT;
        const int t  = tid - rb * NT;
        const int o  = bd * Q4HC_RB + rb;
        if (o < a.Rout) {
            float v = 0.0f;
            for (int k = 0; k < a.NC; ++k) {
                v += sm.part[k][rb][t];
            }
            a.lo[t * a.lo_ld + o] = a.s_lo * v + a.b_lo;
        }
    }
}

// ------------------------------------------------------------------------------ role: up + sigmoid + gate + mean
// Up block bu owns EB = 64/H output columns e and the 64 up-rows d = s*E + e (s < H). Wave w owns block rows
// w*8 .. w*8+7; lane group g = lane + 64 i (i < R/64) -> row w*8 + g/(R/8), weights [8*(g%(R/8)), +8).
//   u[t,d] = dot(W_up[d, :], silu(lo[t, 0:R]));  out[t,e] = (sum_s xn[t, s*E+e] * sigmoid(u[t, s*E+e])) / H
// WAIT: single-pass mix1, spin until `*ready >= need` (all down blocks stored lo/xn) after issuing the weight loads.
// Wave3A: one 32-element Q8_1 block of out spans 32/EB up blocks; each bumps a per-block counter after its out
// stores and the last arrival re-reads the 32 floats (agent-scope, L1 bypass) and emits {aq, ad} with the same
// q8_preq_emit_32lane as norm.cu / k_mean_d1, then re-arms the counter. Values are read back from dst, so the
// quantized block is exactly quantize(dst) and dst itself is unchanged.
static __device__ unsigned int g_q4hc_preq_cnt[Q4HC_PREQ_MAXQB];

// Wave6A: the up role rebuilds lo itself from the down role's per-chunk dot partials (see q4w6_down_role).
struct q4w6_lo_args {
    const float * part;  // [T][Rout][8] chunk partials, written by the down role of the same launch
    int           Rout;
    float         s_lo, b_lo;
    float *       lo;    // up block 0 still publishes lo[t, 0:Rout] (rows R..Rout-1 feed the inject tail)
    int64_t       lo_ld;
};

template <ggml_type WT, int NT, bool WAIT, bool W3, bool W6 = false>
static __device__ __forceinline__ void q4hc_up_role(const q4hc_up_args & a, const int bu, q4hc_smem_up<NT> & sm,
                                                    const unsigned int * ready, const unsigned int need,
                                                    const q4w6_lo_args * w6 = nullptr) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int EB   = 64 / a.H;
    const int lsh  = a.R == 512 ? 6 : 5;  // log2(lanes per row): R in {256, 512}
    const int NI   = a.R >> 6;            // 4 or 8 groups per lane

    q4hc_wgt<WT, W3> wr[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < NI) {
            const int g  = lane + 64 * i;
            const int j  = wave * 8 + (g >> lsh);
            const int kg = g & ((1 << lsh) - 1);
            const int s  = j / EB;
            const int e  = bu * EB + (j - s * EB);
            wr[i].load(a.W + (size_t) (s * a.E + e) * a.w_nb1, kg * 8);
        }
    }

    if constexpr (WAIT) {
        if (tid == 0) {
            if constexpr (W6) {
                // Wave6A: relaxed (glc, L1-bypassing) poll, ONE acquire fence after it. The acquire load polled
                // with s_waitcnt + buffer_wbinvl1_vol every 64 clk, wiping the CU's L1 under co-resident blocks.
                // relaxed read of the released value + acquire fence == acquire load (fence synchronizes-with).
                while (__hip_atomic_load(ready, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < need) {
                    __builtin_amdgcn_s_sleep(1);
                }
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            } else {
                while (__hip_atomic_load(ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < need) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");  // every wave: drop stale L1 lines before reading lo / xn
    }

    // stage silu(lo) (the SILU node) and this block's xn slice
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if constexpr (W6) {
            // lo = SCALE(sum of the 8 chunk partials in chunk order from 0.0f): the exact expression and operand
            // order of q4hc_down_role step 4, so lo / silu(lo) are bit-identical to the mix1 path.
            const int nrow = bu == 0 ? w6->Rout : a.R;
            for (int i = tid; i < nrow; i += Q4HC_NTH) {
                const float4 * pp = (const float4 *) (w6->part + ((size_t) t * w6->Rout + i) * 8);
                const float4   p0 = pp[0];
                const float4   p1 = pp[1];
                float          v  = 0.0f;
                v += p0.x; v += p0.y; v += p0.z; v += p0.w;
                v += p1.x; v += p1.y; v += p1.z; v += p1.w;
                const float l = w6->s_lo * v + w6->b_lo;
                if (i < a.R) {
                    ((float *) sm.los[t])[i] = q4hc_silu(l);
                }
                if (bu == 0) {
                    w6->lo[t * w6->lo_ld + i] = l;
                }
            }
        } else {
            for (int i = tid; i < a.R; i += Q4HC_NTH) {
                ((float *) sm.los[t])[i] = q4hc_silu(a.lo[t * a.lo_ld + i]);
            }
        }
        if (tid < 64) {
            const int s = tid / EB;
            const int e = bu * EB + (tid - s * EB);
            sm.xs[t][tid] = a.xn[(size_t) t * (a.E * a.H) + s * a.E + e];
        }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < NI) {
            const int g  = lane + 64 * i;
            const int j  = wave * 8 + (g >> lsh);
            const int kg = g & ((1 << lsh) - 1);
            float     w[8];
            wr[i].get(w);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float u = q4hc_dot8(w, sm.los[t][kg * 2 + 0], sm.los[t][kg * 2 + 1], 0.0f);
                u       = lsh == 5 ? q4hc_half_wave_sum(u) : q4hc_wave_sum(u);
                if (kg == 0) {
                    sm.gl[t][j] = __fmul_rn(sm.xs[t][j], q4hc_sigmoid(u));  // MUL(xn, SIGMOID(u))
                }
            }
        }
    }
    __syncthreads();

    // MEAN_D1 over the hc streams
    if (tid < NT * EB) {
        const int t   = tid / EB;
        const int el  = tid - t * EB;
        float     sum = 0.0f;
        for (int s = 0; s < a.H; ++s) {
            sum = __fadd_rn(sum, sm.gl[t][s * EB + el]);
        }
        a.dst[t * a.dst_ld + bu * EB + el] = sum / (float) a.H;
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    if constexpr (W3 && NT == 1) {
        if (a.aq != nullptr) {  // host guarantees EB | 32, E % 32 == 0, E / 32 <= Q4HC_PREQ_MAXQB
            __shared__ int last;
            const int      qb   = (bu * EB) >> 5;
            const unsigned need = (unsigned) (32 / EB);
            __threadfence();  // this block's out stores reach L2 before the counter bump
            __syncthreads();
            if (tid == 0) {
                const unsigned f = __hip_atomic_fetch_add(&g_q4hc_preq_cnt[qb], 1u, __ATOMIC_ACQ_REL,
                                                          __HIP_MEMORY_SCOPE_AGENT);
                last = f == need - 1;
                if (last) {
                    __hip_atomic_store(&g_q4hc_preq_cnt[qb], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __syncthreads();
            if (last && tid < 64) {  // wave 0; lanes 32..63 mirror 0..31 (identical duplicate stores)
                const float v = __hip_atomic_load(a.dst + qb * 32 + (lane & 31), __ATOMIC_ACQUIRE,
                                                  __HIP_MEMORY_SCOPE_AGENT);
                q8_preq_emit_32lane(v, qb, lane, a.aq, a.ad);
            }
        }
    }
#endif
}

// --------------------------------------------------------------------------------------------- kernels
template <ggml_type WT, int NT, bool W3>
__launch_bounds__(Q4HC_NTH) static __global__ void k_q4hc_down(const q4hc_down_args a) {
    __shared__ q4hc_smem_down<NT> sm;
    q4hc_down_role<WT, NT, W3>(a, blockIdx.x, gridDim.x, sm);
}

template <ggml_type WT, int NT, bool W3>
__launch_bounds__(Q4HC_NTH) static __global__ void k_q4hc_up(const q4hc_up_args a) {
    __shared__ q4hc_smem_up<NT> sm;
    q4hc_up_role<WT, NT, false, W3>(a, blockIdx.x, sm, nullptr, 0);
}

// [0] role ticket, [1] down blocks done, [2] blocks retired. Zero at module load; the last block of every launch
// puts them back to zero, and stream order serializes launches. One set per device (a __device__ variable is
// per-device). NOT safe for two mix1 launches running concurrently on different streams of the same device.
static __device__ unsigned int g_q4hc_mix1_sync[4];

template <ggml_type WT, int NT, bool W3>
__launch_bounds__(Q4HC_NTH) static __global__ void k_q4hc_mix1(const q4hc_down_args da, const q4hc_up_args ua,
                                                                const int n_down, const int n_up) {
    __shared__ q4hc_smem<NT> sm;
    __shared__ int           role;
    unsigned int * sync = g_q4hc_mix1_sync;
    if (threadIdx.x == 0) {
        role = (int) atomicAdd(&sync[0], 1u);
    }
    __syncthreads();
    const int b = role;
    if (b < n_down) {
        q4hc_down_role<WT, NT, W3>(da, b, n_down, sm.d);
        __threadfence();  // every thread's lo / xn stores reach L2 before the release below
        __syncthreads();
        if (threadIdx.x == 0) {
            __hip_atomic_fetch_add(&sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        q4hc_up_role<WT, NT, true, W3>(ua, b - n_down, sm.u, &sync[1], (unsigned int) n_down);
    }
    if (threadIdx.x == 0) {
        const unsigned int f = atomicAdd(&sync[2], 1u);
        if (f == (unsigned int) (n_down + n_up - 1)) {  // last block out: every spinner has passed
            atomicExch(&sync[0], 0u);
            atomicExch(&sync[1], 0u);
            atomicExch(&sync[2], 0u);
        }
    }
}


// ================================================================================== Wave6A (GGML_HIP_Q4_WAVE6A=1)
// k_q4hc_mix1 is not HBM-bound: BF16 and Q8_0 take the same ~24 us at T=1 although Q8_0 streams half the bytes.
//  (1) every one of the 130 down blocks re-reads ALL of x[T] and gamma (64 KB at T=1, 160 KB at T=4) to rebuild
//      the per-stream rms: 8.3 MB (T=1) / 20.8 MB (T=4) of L1-miss traffic vs 4.26 MB BF16 / 2.26 MB Q8_0 weights;
//  (2) xv[NT][4] (16*NT VGPRs) lives across the ssq barrier -> 131 VGPR at Q8_0 T=4 = 1 block/CU = 104 slots for
//      258 blocks: up blocks spin on CUs while down blocks queue -> 3 serialized residency rounds (2 for BF16 T=4).
// Wave6A split-D down role: a block owns ONE hc stream (both 1024-chunks of it) and Q4W6_DR = 16 rows; wave
// (j = w & 1, p = w >> 1) owns chunk 2s+j for rows 4p..4p+3. The rms needs only this stream, so each wave squares
// both chunks itself (no LDS / barrier, x never held across tokens) and writes its per-chunk wave-reduced dot to
// part[t][o][c]. The up role sums the 8 partials in chunk order -> lo. Per (row, chunk, token) the lane mapping,
// FMA chain, butterfly and chunk-order sum are those of q4hc_down_role, so lo / xn / dst are bit-identical.
// Grid: 4*ceil(Rout/16) = 68 down + 128 up = 196 blocks, <= 128 VGPR (amdgpu_waves_per_eu(4)) -> 2 blocks/CU =
// 208 slots: one residency round for every T in 1..8. Unique x/gamma traffic: 1.1 MB (T=1), 2.7 MB (T=4).
#define Q4W6_RW 4                // rows per wave
#define Q4W6_DR (4 * Q4W6_RW)    // rows per down block (4 wave pairs)
#define Q4W6_MAX_ROUT 512
static __device__ __align__(16) float g_q4w6_part[8 * Q4W6_MAX_ROUT * 8];  // [T<=8][Rout<=512][8 chunks]
// [0] role ticket, [64] down blocks done, [128] blocks retired: 256 B apart, so the 196 tickets, the up-block polls
// and the retire count do not serialize on one L2 line. Same reset / single-stream contract as g_q4hc_mix1_sync.
static __device__ unsigned int g_q4w6_sync[192];

// Keeps the PACKED weights live across the token loop: without it LICM hoists get() (the fp32 dequant, 2x the
// registers of BF16 / 2.7x of Q8_0) out of the loop and the kernel spills from T = 2. Empty asm: values unchanged.
static __device__ __forceinline__ void q4w6_opaque(q4hc_wg<GGML_TYPE_F32> & g) {
    asm volatile("" : "+v"(g.a.x), "+v"(g.a.y), "+v"(g.a.z), "+v"(g.a.w), "+v"(g.b.x), "+v"(g.b.y), "+v"(g.b.z), "+v"(g.b.w));
}
static __device__ __forceinline__ void q4w6_opaque(q4hc_wg<GGML_TYPE_BF16> & g) {
    asm volatile("" : "+v"(g.q.x), "+v"(g.q.y), "+v"(g.q.z), "+v"(g.q.w));
}
static __device__ __forceinline__ void q4w6_opaque(q4hc_wg<GGML_TYPE_F16> & g) {
    asm volatile("" : "+v"(g.q.x), "+v"(g.q.y), "+v"(g.q.z), "+v"(g.q.w));
}
static __device__ __forceinline__ void q4w6_opaque(q4hc_wg<GGML_TYPE_Q8_0> & g) {
    asm volatile("" : "+v"(g.q0), "+v"(g.q1), "+v"(g.d));
}
static __device__ __forceinline__ void q4w6_opaque(q4hc_wg_q8w3 & g) {
    asm volatile("" : "+v"(g.q0), "+v"(g.q1), "+v"(g.d));
}

// both 1024-chunks of one stream for one token: [jj][2h + {0,1}] = x[jj*1024 + h*512 + lane*8 + {0..3, 4..7}]
static __device__ __forceinline__ void q4w6_load_x(float4 (&xv)[2][4], const float * xs) {
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float4 * xp = (const float4 *) (xs + jj * 1024 + h * 512);
            xv[jj][2 * h + 0] = xp[0];
            xv[jj][2 * h + 1] = xp[1];
        }
    }
}

template <ggml_type WT, int NT, bool W3>
static __device__ __forceinline__ void q4w6_down_role(const q4hc_down_args & a, const int bd) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = tid >> 6;
    const int j    = w & 1;           // chunk within the stream
    const int p    = w >> 1;          // row quad
    const int sh   = bd % a.H;        // stream
    const int rg   = bd / a.H;        // row group
    const int c    = sh * 2 + j;      // global chunk (E == 2048: 2 chunks per stream)
    const int d0   = c * 1024;
    const int o0   = rg * Q4W6_DR + p * Q4W6_RW;

    // 1. weights first (Q4W6_RW rows x 2 x 8 elems per lane; rows past Rout re-read the last row, never stored)
    q4hc_wgt<WT, W3> wr[Q4W6_RW][2];
#pragma unroll
    for (int rb = 0; rb < Q4W6_RW; ++rb) {
        const char * wrow = a.W + (size_t) min(o0 + rb, a.Rout - 1) * a.w_nb1;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            wr[rb][h].load(wrow, d0 + h * 512 + lane * 8);
        }
    }
    float4 gv[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 * gp = (const float4 *) (a.gamma + d0 + h * 512 + lane * 8);
        gv[2 * h + 0] = gp[0];
        gv[2 * h + 1] = gp[1];
    }
    const bool store_xn = rg == 0 && p == 0;  // each chunk stored exactly once

    // The token loop stays rolled and x is loaded per token: unrolling (or a one-token prefetch, +32 VGPR) hoists
    // the loads and spills from T = 2 under the 128-VGPR budget that keeps 2 blocks/CU (208 slots >= 196 blocks).
    const float * xs = a.x + sh * a.x_s1 + lane * 8;
#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        float4 xc[2][4];  // [chunk j'][k]: both chunks of this stream, token t
        q4w6_load_x(xc, xs + t * a.x_s2);
        float ssc[2];
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {  // per-chunk sum of squares: same lane mapping / order as q4hc_down_role
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                s += xc[jj][k].x * xc[jj][k].x;
                s += xc[jj][k].y * xc[jj][k].y;
                s += xc[jj][k].z * xc[jj][k].z;
                s += xc[jj][k].w * xc[jj][k].w;
            }
            ssc[jj] = q4hc_wave_sum(s);  // xor butterfly: every lane holds the bits lane 0 stored to sm.ssq
        }
        float sq = 0.0f;  // chunk order 2s, 2s+1 from 0.0f
        sq += ssc[0];
        sq += ssc[1];
        const float r = rsqrtf(sq / (float) a.E + a.eps);
        float4      y[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 xo = j ? xc[1][k] : xc[0][k];
            y[k].x = r * xo.x * gv[k].x;
            y[k].y = r * xo.y * gv[k].y;
            y[k].z = r * xo.z * gv[k].z;
            y[k].w = r * xo.w * gv[k].w;
        }
        if (store_xn) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float4 * xo = (float4 *) (a.xn + (size_t) t * (a.E * a.H) + d0 + h * 512 + lane * 8);
                xo[0] = y[2 * h + 0];
                xo[1] = y[2 * h + 1];
            }
        }
        // 3. per-row chunk partial -> part[t][o][c]
#pragma unroll
        for (int rb = 0; rb < Q4W6_RW; ++rb) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float wf[8];
                if constexpr (NT > 1) {
                    q4w6_opaque(wr[rb][h]);
                }
                wr[rb][h].get(wf);
                s = q4hc_dot8(wf, y[2 * h + 0], y[2 * h + 1], s);
            }
            const float v = q4hc_wave_sum(s);
            const int   o = o0 + rb;
            if (lane == 0 && o < a.Rout) {
                g_q4w6_part[((size_t) t * a.Rout + o) * 8 + c] = v;
            }
        }
    }
}

template <ggml_type WT, int NT, bool W3>
__launch_bounds__(Q4HC_NTH) __attribute__((amdgpu_waves_per_eu(4))) static __global__
void k_q4hc_mix6(const q4hc_down_args da, const q4hc_up_args ua, const int n_down, const int n_up) {
    __shared__ q4hc_smem_up<NT> sm;
    __shared__ int              role;
    unsigned int * sync = g_q4w6_sync;
    if (threadIdx.x == 0) {
        role = (int) atomicAdd(&sync[0], 1u);
    }
    __syncthreads();
    const int b = role;
    if (b < n_down) {
        q4w6_down_role<WT, NT, W3>(da, b);
        __threadfence();  // every thread's part / xn stores reach L2 before the release below
        __syncthreads();
        if (threadIdx.x == 0) {
            __hip_atomic_fetch_add(&sync[64], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        const q4w6_lo_args la = { g_q4w6_part, da.Rout, da.s_lo, da.b_lo, da.lo, da.lo_ld };
        q4hc_up_role<WT, NT, true, W3, true>(ua, b - n_down, sm, &sync[64], (unsigned int) n_down, &la);
    }
    if (threadIdx.x == 0) {
        const unsigned int f = atomicAdd(&sync[128], 1u);
        if (f == (unsigned int) (n_down + n_up - 1)) {  // last block out: every spinner has passed
            atomicExch(&sync[0], 0u);
            atomicExch(&sync[64], 0u);
            atomicExch(&sync[128], 0u);
        }
    }
}

// ================================================================================== Wave8A (GGML_HIP_Q4_WAVE8A=1)
// k_q4hc_mix8<WT>: T == 1, R == 256 replacement for k_q4hc_mix6<WT, 1, true>; lo / xn / dst / {aq, ad} bit-identical.
// mix6 at T=1 is a chain of dependent round trips, not an HBM stream (wave8_a_analysis.md):
//  (1) loads are never consumed at issue. q4hc_wg_q8w3::load() does alignbit + f16->f32 on the loaded dwords, so the
//      Q8_0 up prefetch was NI = 4 SERIALIZED HBM round trips (s_waitcnt vmcnt(0) after each group) before the poll;
//      q4w8_wq8 keeps the raw dwords / half (same addresses) and assembles q0, q1, d in get(). In the down role LLVM
//      sank the weight loads behind x -> vmcnt(0) -> rms butterfly -> gamma (both types): here x, gamma, weights
//      are issued in need order and pinned by a sched_barrier, so the rms chain runs under the weight latency.
//  (2) butterfly sums: xor 32 stays ds_bpermute, xor 16 is ds_swizzle, xor 8/4/2/1 are DPP row_ror 8/4/2/1. At step
//      m every lane holds the same bits as every lane that differs from it only above bit log2(m) (fp add is
//      commutative, so both butterfly partners compute the same sum); row_ror m reads such a lane with bit log2(m)
//      flipped and the lower bits intact, so every add sees the operands of v + shfl_xor(v, m).
//  (3) up block = 32 output columns (EB = 32: 128 up-rows, 64 blocks), so one block owns a whole Q8_1 block of dst
//      and the Wave3A prequant is emitted from registers: no threadfence / counter atomic / dst re-read / re-arm.
//  (4) only up blocks retire, right after the poll and alongside the lo / xn loads; the last one re-arms the sync
//      words (every ticket was taken and every down release was seen before any up block passes the poll).
#define Q4W8_R  256
#define Q4W8_EB 32
#define Q4W8_UR (Q4W8_EB * 4)                         // up-rows per up block (H == 4)
#define Q4W8_NG (Q4W8_UR * Q4W8_R / (Q4HC_NTH * 8))   // 8-weight groups per lane (8)
static_assert(Q4W8_NG == 8, "q4w8 up layout");

// [0] role ticket, [64] down blocks done, [128] up blocks retired. Same single-stream contract as g_q4w6_sync.
static __device__ unsigned int g_q4w8_sync[192];

template <int N> static __device__ __forceinline__ float q4w8_ror(float v) {  // DPP row_ror:N, every lane valid
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x120 + N, 0xf, 0xf, false));
}
static __device__ __forceinline__ float q4w8_sum16(float v) {  // xor 16, 8, 4, 2, 1 steps
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401f));  // lane ^ 16 (bitmask mode)
    v += q4w8_ror<8>(v);
    v += q4w8_ror<4>(v);
    v += q4w8_ror<2>(v);
    v += q4w8_ror<1>(v);
    return v;
}
static __device__ __forceinline__ float q4w8_wave_sum(float v) {  // == q4hc_wave_sum bit for bit
    v += __shfl_xor(v, 32, 64);
    return q4w8_sum16(v);
}

// Q8_0 group held raw: the dwords / half of q4hc_wg_q8w3::load, assembled in get() (identical q0, q1, d).
struct q4w8_wq8 {
    uint32_t w0, w1, w2, sh, dh;
    __device__ __forceinline__ void load(const char * row, int idx) {
        const char *     blk = row + (size_t) (idx / QK8_0) * sizeof(block_q8_0);
        const char *     pq  = blk + sizeof(ggml_half) + (idx % QK8_0);
        const uint32_t   mis = (uint32_t) ((uintptr_t) pq & 3);  // 0 or 2
        const uint32_t * a   = (const uint32_t *) (pq - mis);
        sh = mis * 8;
        dh = *(const uint16_t *) blk;
        w0 = a[0];
        w1 = a[1];
        w2 = a[mis ? 2 : 1];
    }
    __device__ __forceinline__ void get(float w[8]) const {
        const uint32_t q0 = __builtin_amdgcn_alignbit(w1, w0, sh);
        const uint32_t q1 = __builtin_amdgcn_alignbit(w2, w1, sh);
        const float    d  = q4hc_h2f(dh);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k]     = (float) (int8_t) ((q0 >> (8 * k)) & 0xff) * d;
            w[k + 4] = (float) (int8_t) ((q1 >> (8 * k)) & 0xff) * d;
        }
    }
};
template <ggml_type WT> using q4w8_wt = std::conditional_t<WT == GGML_TYPE_Q8_0, q4w8_wq8, q4hc_wg<WT>>;

// SDWA sign-extends the selected byte before converting, without a separate shift/extract.
template <int B> static __device__ __forceinline__ float q4w10_byte(uint32_t q) {
    float v;
    if constexpr (B == 0) {
        asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0" : "=v"(v) : "v"(q));
    } else if constexpr (B == 1) {
        asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1" : "=v"(v) : "v"(q));
    } else if constexpr (B == 2) {
        asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2" : "=v"(v) : "v"(q));
    } else {
        asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3" : "=v"(v) : "v"(q));
    }
    return v;
}
// Rows are dword-aligned and have the dense strides checked at launch.
struct q4w10_wq8 {
    uint32_t w0, w1, w2, sh, dh;
    __device__ __forceinline__ void load(const char * row, int idx) {
        const char * blk = row + (idx / QK8_0) * sizeof(block_q8_0);
        const unsigned mis = ((idx / QK8_0) & 1) ? 0u : 2u;
        const uint32_t * a = (const uint32_t *) (blk + sizeof(ggml_half) + idx % QK8_0 - mis);
        sh = mis * 8;
        dh = *(const uint16_t *) blk;
        typedef uint32_t pair_u32 __attribute__((ext_vector_type(2), aligned(4)));
        const pair_u32 q = *(const pair_u32 *) a;
        w0 = q[0]; w1 = q[1]; w2 = a[mis ? 2 : 1];
    }
};
template <ggml_type WT, bool W10>
using q4w10_wt = std::conditional_t<W10 && WT == GGML_TYPE_Q8_0, q4w10_wq8, q4w8_wt<WT>>;

using q4w10_pair = float __attribute__((ext_vector_type(2)));

template <int B>
static __device__ __forceinline__ q4w10_pair q4w10_decode2(uint32_t a, uint32_t b, q4w10_pair d) {
    return (q4w10_pair) { q4w10_byte<B>(a), q4w10_byte<B>(b) } * d;
}

// Pair independent rows, keeping each row's FMA order unchanged.
static __device__ __forceinline__ q4w10_pair q4w10_dot2(const q4w10_wq8 & wa, const q4w10_wq8 & wb,
                                                      const float4 a, const float4 b, q4w10_pair s) {
    const uint32_t a0 = __builtin_amdgcn_alignbit(wa.w1, wa.w0, wa.sh);
    const uint32_t a1 = __builtin_amdgcn_alignbit(wa.w2, wa.w1, wa.sh);
    const uint32_t b0 = __builtin_amdgcn_alignbit(wb.w1, wb.w0, wb.sh);
    const uint32_t b1 = __builtin_amdgcn_alignbit(wb.w2, wb.w1, wb.sh);
    const q4w10_pair d = { q4hc_h2f(wa.dh), q4hc_h2f(wb.dh) };
    const q4w10_pair w[8] = {
        q4w10_decode2<0>(a0, b0, d), q4w10_decode2<1>(a0, b0, d),
        q4w10_decode2<2>(a0, b0, d), q4w10_decode2<3>(a0, b0, d),
        q4w10_decode2<0>(a1, b1, d), q4w10_decode2<1>(a1, b1, d),
        q4w10_decode2<2>(a1, b1, d), q4w10_decode2<3>(a1, b1, d),
    };
    const float z[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s = __builtin_elementwise_fma(w[k], (q4w10_pair) { z[k], z[k] }, s);
    }
    return s;
}

// Wave12B: exact BF16 expansion, with independent rows paired into packed FP32 FMAs.
static __device__ __forceinline__ q4w10_pair q4w10_dot2(const q4hc_wg<GGML_TYPE_BF16> & wa,
        const q4hc_wg<GGML_TYPE_BF16> & wb, const float4 a, const float4 b, q4w10_pair s) {
    const uint32_t qa[4] = { wa.q.x, wa.q.y, wa.q.z, wa.q.w };
    const uint32_t qb[4] = { wb.q.x, wb.q.y, wb.q.z, wb.q.w };
    const float z[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const q4w10_pair lo = { __uint_as_float(qa[k] << 16), __uint_as_float(qb[k] << 16) };
        const q4w10_pair hi = { __uint_as_float(qa[k] & 0xffff0000u), __uint_as_float(qb[k] & 0xffff0000u) };
        s = __builtin_elementwise_fma(lo, (q4w10_pair) { z[2*k], z[2*k] }, s);
        s = __builtin_elementwise_fma(hi, (q4w10_pair) { z[2*k+1], z[2*k+1] }, s);
    }
    return s;
}

// ================================================================ Wave9D (GGML_HIP_Q4_COMBINE_MIX_FUSE=1, default 1)
// k_q4hc_combine (T == 1, plain form) folded into the k_q4hc_mix8 that consumes its output as x:
//   x[s, e] = __fadd_rn(res[s, e], __fmul_rn(bo[e], w_s)),  w_s = q4hc_cmb_w(inj[s])   (k_q4hc_combine, same ops)
// down role: x is built in registers from res / bo / inj instead of being loaded (no global round trip);
// up role:   block bu stores x[s, 32 bu .. 32 bu + 31] for all s to `out` (the combine dst) AFTER its poll: every down
//            block has finished reading res by then, so an exact res == out alias (in-place residual) is safe; each
//            up block reads and writes only its own disjoint slice, so up blocks never race with each other.
struct q4w9_cmb_args {
    const float * res;
    int64_t       res_s1;  // floats
    const float * bo;
    const float * inj;     // [H] (nb0 == 4, T == 1)
    float *       out;     // [E, H] contiguous (== the mix x)
    int           has_s1;
    float         s1, b1, s2, b2;
};

// SCALE(SIGMOID([SCALE(inj)]), 2): the single expression shared with k_q4hc_combine (identical codegen / contraction)
static __device__ __forceinline__ float q4hc_cmb_w(float v, const int has_s1, const float s1, const float b1,
                                                   const float s2, const float b2) {
    if (has_s1) {
        v = s1 * v + b1;                             // SCALE(inject, 1/hc)  (un-merged form only)
    }
    return s2 * q4hc_sigmoid(v) + b2;                // SCALE(SIGMOID(.), 2)
}

// q4w6_down_role at NT == 1 (same lane mapping, FMA chains, butterflies and chunk-order sums).
template <ggml_type WT, bool CF, bool W10, bool W12, int RW = Q4W6_RW>
static __device__ __forceinline__ void q4w8_down_role(const q4hc_down_args & a, const int bd, const q4w9_cmb_args & cb) {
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

    // issue order == need order (vmcnt retires in order): x (rms), gamma (xn), weights (dot); nothing consumed yet
    float4 xc[2][4];
    float4 bc[2][4];  // CF: block_out at this lane's 16 e (dead after the in-register combine)
    float  vinj = 0.0f;
    if constexpr (CF) {
        vinj = cb.inj[sh];
        q4w6_load_x(xc, cb.res + sh * cb.res_s1 + lane * 8);  // xc holds res until the combine below
        q4w6_load_x(bc, cb.bo + lane * 8);
    } else {
        q4w6_load_x(xc, a.x + sh * a.x_s1 + lane * 8);
    }
    float4 gv[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 * gp = (const float4 *) (a.gamma + d0 + h * 512 + lane * 8);
        gv[2 * h + 0] = gp[0];
        gv[2 * h + 1] = gp[1];
    }
    if constexpr (CF) {
        // ADD(res, MUL(REPEAT(bo), w)) exactly as k_q4hc_combine, element for element. Done BEFORE the weight loads
        // are issued (gamma stays in flight): holding bo (32 VGPRs) across the weight prefetch spilled (128 VGPR cap
        // of amdgpu_waves_per_eu(4)). The ordered empty asm pins the math above the barrier below (values unchanged).
        const float wsc = q4hc_cmb_w(vinj, cb.has_s1, cb.s1, cb.b1, cb.s2, cb.b2);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                xc[jj][k].x = __fadd_rn(xc[jj][k].x, __fmul_rn(bc[jj][k].x, wsc));
                xc[jj][k].y = __fadd_rn(xc[jj][k].y, __fmul_rn(bc[jj][k].y, wsc));
                xc[jj][k].z = __fadd_rn(xc[jj][k].z, __fmul_rn(bc[jj][k].z, wsc));
                xc[jj][k].w = __fadd_rn(xc[jj][k].w, __fmul_rn(bc[jj][k].w, wsc));
                asm volatile("" : "+v"(xc[jj][k].x), "+v"(xc[jj][k].y), "+v"(xc[jj][k].z), "+v"(xc[jj][k].w));
            }
        }
    }
    asm volatile("" ::: "memory");      // IR + MIR: x / gamma loads stay ahead of the weight loads
    __builtin_amdgcn_sched_barrier(0);
    q4w10_wt<WT, W10> wr[RW][2];
#pragma unroll
    for (int rb = 0; rb < RW; ++rb) {
        const char * wrow;
        if constexpr (W10 || W12) {
            wrow = a.W + (size_t) (unsigned) min(o0 + rb, a.Rout - 1) * (W12 ? 8192 * 2 : 8192 / QK8_0 * sizeof(block_q8_0));
        } else {
            wrow = a.W + (size_t) min(o0 + rb, a.Rout - 1) * a.w_nb1;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            wr[rb][h].load(wrow, d0 + h * 512 + lane * 8);
        }
    }
    asm volatile("" ::: "memory");      // ... and every load stays above the rms chain (LLVM sank them behind it):
    __builtin_amdgcn_sched_barrier(0);  // the SelectionDAG hoists pure math above a bare barrier, so x is routed
#pragma unroll                          // through ordered empty asm (values unchanged) -> the chain waits on x only
    for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            asm volatile("" : "+v"(xc[jj][k].x), "+v"(xc[jj][k].y), "+v"(xc[jj][k].z), "+v"(xc[jj][k].w));
        }
    }

    float ssc[2];
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s += xc[jj][k].x * xc[jj][k].x;
            s += xc[jj][k].y * xc[jj][k].y;
            s += xc[jj][k].z * xc[jj][k].z;
            s += xc[jj][k].w * xc[jj][k].w;
        }
        ssc[jj] = q4w8_wave_sum(s);
    }
    float sq = 0.0f;
    sq += ssc[0];
    sq += ssc[1];
    const float r = rsqrtf(sq / (float) a.E + a.eps);
    float4      y[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 xo = j ? xc[1][k] : xc[0][k];
        y[k].x = r * xo.x * gv[k].x;
        y[k].y = r * xo.y * gv[k].y;
        y[k].z = r * xo.z * gv[k].z;
        y[k].w = r * xo.w * gv[k].w;
    }
    if (rg == 0 && p == 0) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float4 * xo = (float4 *) (a.xn + d0 + h * 512 + lane * 8);
            xo[0] = y[2 * h + 0];
            xo[1] = y[2 * h + 1];
        }
    }
    if constexpr (W10 || W12) {
#pragma unroll
        for (int rb = 0; rb < RW; rb += 2) {
            q4w10_pair s = { 0.0f, 0.0f };
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                s = q4w10_dot2(wr[rb][h], wr[rb + 1][h], y[2 * h], y[2 * h + 1], s);
            }
            const float v0 = q4w8_wave_sum(s[0]);
            const float v1 = q4w8_wave_sum(s[1]);
            const int o = o0 + rb;
            if (lane == 0 && o < a.Rout) {
                g_q4w6_part[(size_t) o * 8 + c] = v0;
            }
            if (lane == 0 && o + 1 < a.Rout) {
                g_q4w6_part[(size_t) (o + 1) * 8 + c] = v1;
            }
        }
    } else {
#pragma unroll
        for (int rb = 0; rb < RW; ++rb) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float wf[8];
                wr[rb][h].get(wf);
                s = q4hc_dot8(wf, y[2 * h + 0], y[2 * h + 1], s);
            }
            const float v = q4w8_wave_sum(s);
            const int   o = o0 + rb;
            if (lane == 0 && o < a.Rout) {
                g_q4w6_part[(size_t) o * 8 + c] = v;
            }
        }
    }
}

struct q4w8_smem_up {
    float4 los[Q4W8_R / 4];  // silu(lo)
    float  xs[Q4W8_UR];      // xn at this block's 128 up-rows
    float  gl[Q4W8_UR];      // xn * sigmoid(u)
};

// q4hc_up_role<WT, 1, true, true, true> with EB = 32: up-row j = wave*16 + (g >> 5) (s = j / 32, e = bu*32 + j % 32),
// lane group g = lane + 64 i (i < 8), kg = g & 31: the per-row lane mapping, dot8 chain and half-wave butterfly of
// mix6, so u, gl and the MEAN_D1 output are bit-identical.
template <ggml_type WT, bool CF, bool W10, bool W12>
static __device__ __forceinline__ void q4w8_up_role(const q4hc_up_args & a, const int bu, q4w8_smem_up & sm,
                                                    unsigned int * sync, const unsigned int n_down,
                                                    const unsigned int n_up, const q4w6_lo_args & w6,
                                                    const q4w9_cmb_args & cb) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    q4w10_wt<WT, W10> wr[Q4W8_NG];
#pragma unroll
    for (int i = 0; i < Q4W8_NG; ++i) {
        const int g  = lane + 64 * i;
        const int j  = wave * 16 + (g >> 5);
        const int kg = g & 31;
        const int s  = j / Q4W8_EB;
        const int e  = bu * Q4W8_EB + (j - s * Q4W8_EB);
        if constexpr (W10 || W12) {
            wr[i].load(a.W + (size_t) (unsigned) (s * 2048 + e) * (W12 ? Q4W8_R * 2 : Q4W8_R / QK8_0 * sizeof(block_q8_0)), kg * 8);
        } else {
            wr[i].load(a.W + (size_t) (s * a.E + e) * a.w_nb1, kg * 8);
        }
    }

    // CF: prefetch this block's combine slice (waves 0-1: s = tid / 32, e = 32 bu + tid % 32). Down blocks never
    // write res / bo / inj and no other block touches this slice, so reading before the poll is safe even if res == out.
    float cr = 0.0f, cbo = 0.0f, ci = 0.0f;
    if constexpr (CF) {
        if (tid < Q4W8_UR) {
            const int s = tid / Q4W8_EB;
            const int e = bu * Q4W8_EB + (tid - s * Q4W8_EB);
            cr  = cb.res[s * cb.res_s1 + e];
            cbo = cb.bo[e];
            ci  = cb.inj[s];
        }
    }

    if (tid == 0) {  // Wave6A poll: relaxed L1-bypassing loads, one acquire fence after
        while (__hip_atomic_load(&sync[64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < n_down) {
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    if constexpr (CF) {  // every down block is past its res reads: publish the combine output (the residual)
        if (tid < Q4W8_UR) {
            const int   s   = tid / Q4W8_EB;
            const int   e   = bu * Q4W8_EB + (tid - s * Q4W8_EB);
            const float wsc = q4hc_cmb_w(ci, cb.has_s1, cb.s1, cb.b1, cb.s2, cb.b2);
            cb.out[s * a.E + e] = __fadd_rn(cr, __fmul_rn(cbo, wsc));
        }
    }

    // retire on wave 7 (no lo / xn staging work): its round trip runs alongside waves 0-4's part / xn loads
    // instead of after the dst stores; checked at the very end
    constexpr int RT = Q4HC_NTH - 64;
    unsigned int  f  = 0;
    if (tid == RT) {
        f = __hip_atomic_fetch_add(&sync[128], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    const int nrow = bu == 0 ? w6.Rout : Q4W8_R;
    for (int i = tid; i < nrow; i += Q4HC_NTH) {
        const float4 * pp = (const float4 *) (w6.part + (size_t) i * 8);
        const float4   p0 = pp[0];
        const float4   p1 = pp[1];
        float          v  = 0.0f;
        v += p0.x; v += p0.y; v += p0.z; v += p0.w;
        v += p1.x; v += p1.y; v += p1.z; v += p1.w;
        const float l = w6.s_lo * v + w6.b_lo;
        if (i < Q4W8_R) {
            ((float *) sm.los)[i] = q4hc_silu(l);
        }
        if (bu == 0) {
            w6.lo[i] = l;
        }
    }
    if (tid < Q4W8_UR) {
        const int s = tid / Q4W8_EB;
        const int e = bu * Q4W8_EB + (tid - s * Q4W8_EB);
        sm.xs[tid] = a.xn[s * a.E + e];
    }
    __syncthreads();

    if constexpr (W10 || W12) {
        const int kg = lane & 31;
        const float4 xa = sm.los[kg * 2];
        const float4 xb = sm.los[kg * 2 + 1];
#pragma unroll
        for (int i = 0; i < Q4W8_NG; i += 2) {
            q4w10_pair u = q4w10_dot2(wr[i], wr[i + 1], xa, xb, (q4w10_pair) { 0.0f, 0.0f });
            const float u0 = q4w8_sum16(u[0]);
            const float u1 = q4w8_sum16(u[1]);
            const int j = wave * 16 + (lane >> 5) + 2 * i;
            if (kg == 0) {
                sm.gl[j] = u0;
                sm.gl[j + 2] = u1;
            }
        }
        __syncthreads();
        if (tid < Q4W8_UR) {
            sm.gl[tid] = __fmul_rn(sm.xs[tid], q4hc_sigmoid(sm.gl[tid]));
        }
    } else {
#pragma unroll
        for (int i = 0; i < Q4W8_NG; ++i) {
            const int g  = lane + 64 * i;
            const int j  = wave * 16 + (g >> 5);
            const int kg = g & 31;
            float w[8];
            wr[i].get(w);
            float u = q4hc_dot8(w, sm.los[kg * 2], sm.los[kg * 2 + 1], 0.0f);
            u = q4w8_sum16(u);
            if (kg == 0) {
                sm.gl[j] = __fmul_rn(sm.xs[j], q4hc_sigmoid(u));
            }
        }
    }
    __syncthreads();

    // MEAN_D1 over the hc streams; wave 0, lanes 32..63 mirror 0..31 (same bits) for the 32-lane Q8_1 emission
    if (tid < 64) {
        const int el  = lane & 31;
        float     sum = 0.0f;
        for (int s = 0; s < a.H; ++s) {
            sum = __fadd_rn(sum, sm.gl[s * Q4W8_EB + el]);
        }
        const float v = sum / (float) a.H;
        if (lane < 32) {
            a.dst[bu * Q4W8_EB + el] = v;
        }
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
        if (a.aq != nullptr) {  // Q8_1 block bu of dst == quantize(dst[32 bu .. 32 bu + 31])
            q8_preq_emit_32lane(v, bu, lane, a.aq, a.ad);
        }
#endif
    }

    if (tid == RT && f == n_up - 1) {  // last up block: all tickets taken, all polls passed -> re-arm
        atomicExch(&sync[0], 0u);
        atomicExch(&sync[64], 0u);
        atomicExch(&sync[128], 0u);
    }
}

template <ggml_type WT, bool CF, bool W10, bool W12, bool W18>
static __device__ __forceinline__ void q4w8_mix_body(const q4hc_down_args & da, const q4hc_up_args & ua, const int n_down,
                                                     const int n_up, const q4w9_cmb_args & cb) {
    static_assert(!W10 || WT == GGML_TYPE_Q8_0, "q4w10 weight type");
    static_assert(!W12 || WT == GGML_TYPE_BF16, "q4w12 weight type");
    __shared__ q4w8_smem_up sm;
    __shared__ int          role;
    unsigned int * sync = g_q4w8_sync;
    int b;
    if constexpr (W18) {
        b = (int) blockIdx.x;
    } else {
        if (threadIdx.x == 0) {
            role = (int) atomicAdd(&sync[0], 1u);
        }
        __syncthreads();
        b = role;
    }
    if (b < n_down) {
        q4w8_down_role<WT, CF, W10, W12, W18 ? 2 : Q4W6_RW>(da, b, cb);
        __threadfence();  // part / xn stores reach L2 before the release below
        __syncthreads();
        if (threadIdx.x == 0) {
            __hip_atomic_fetch_add(&sync[64], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        const q4w6_lo_args la = { g_q4w6_part, da.Rout, da.s_lo, da.b_lo, da.lo, da.lo_ld };
        q4w8_up_role<WT, CF, W10, W12>(ua, b - n_down, sm, sync, (unsigned int) n_down, (unsigned int) n_up, la, cb);
    }
}

template <ggml_type WT, bool W10 = false, bool W12 = false, bool W18 = false>
__launch_bounds__(Q4HC_NTH) __attribute__((amdgpu_waves_per_eu(4))) static __global__
void k_q4hc_mix8(const q4hc_down_args da, const q4hc_up_args ua, const int n_down, const int n_up) {
    q4w8_mix_body<WT, false, W10, W12, W18>(da, ua, n_down, n_up, q4w9_cmb_args{});
}

// Wave9D: k_q4hc_combine + k_q4hc_mix8 in one launch (same grid, same sync words, same outputs + the combine dst).
template <ggml_type WT, bool W10 = false, bool W12 = false, bool W18 = false>
__launch_bounds__(Q4HC_NTH) __attribute__((amdgpu_waves_per_eu(4))) static __global__
void k_q4hc_cmix8(const q4hc_down_args da, const q4hc_up_args ua, const int n_down, const int n_up, const q4w9_cmb_args cb) {
    q4w8_mix_body<WT, true, W10, W12, W18>(da, ua, n_down, n_up, cb);
}

// ================================================================ Wave17D (GGML_HIP_Q4HC_T28_W17D=1, default 1)
// k_q4hc_mix17<WT, NT>: 2 <= T <= 8, R == 256, dense BF16 / Q8_0 replacement for k_q4hc_mix6<WT, NT, *>;
// lo / xn / dst bit-identical. mix6 at T > 1 reads the weights once and does not spill (108 / 118 VGPR), but each
// token is a chain of steps that wait on each other: (1) a rolled down loop whose x load (both chunks, 32 VGPR) is
// waited on at the top of every token, then 2 + 4 full ds_bpermute butterflies (6 steps each, 144 bpermute / wave);
// (2) the up role stages part -> silu(lo) one token at a time (runtime-trip loop: one L2 round trip per token)
// and runs NI * NT = 16 half-wave bpermute butterflies (80 / wave) + 16 wave-wide sigmoids.
// mix17:
//  down: an rms pre-pass (wave w squares (t, chunk) tasks w, w+8: every x load in flight at once, one barrier)
//        loads only this wave's own chunk in the token loop (16 VGPR), without next-token prefetch; the 4 row dots
//        use the Wave10A/12B paired-row packed FP32 chains; the 4 row sums share ONE reduce-scatter
//        (2 bpermute + 1 swizzle + 4 DPP per token instead of 4 x 6 bpermute).
//  up:   Wave8A layout (EB = 32, 64 blocks) for every token; all T part / xn loads are issued together; the 8 row
//        partials of a lane are reduce-scattered over the half wave (4 + 1 swizzle, 2 + 2 DPP per token), so
//        every lane takes ONE sigmoid per token instead of 8.
// Recursive halving == xor butterfly bit for bit: at every step a lane adds its value and its xor partner's value
// of the same (row, token) sum, exactly the operands of v + shfl_xor(v, m) (fp add is commutative), in the same
// mask order (32,) 16, 8, 4, 2, 1; per-row FMA chains, chunk-order sums, rms / SCALE / SILU / SIGMOID / MEAN_D1
// expressions are those of q4w6_down_role / q4hc_up_role.
static __device__ unsigned int g_q4w17_sync[192];  // [0] ticket, [64] down done, [128] up retired (as g_q4w8_sync)

template <int XM> static __device__ __forceinline__ float q4w17_xor(float v) {  // exact v[lane ^ XM]
    if constexpr (XM == 32) {
        return __shfl_xor(v, 32, 64);
    } else if constexpr (XM == 16 || XM == 4) {
        return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x1f | (XM << 10)));  // xor in 32 lanes
    } else if constexpr (XM == 8) {
        return q4w8_ror<8>(v);  // row_ror:8 == xor 8 inside a 16-lane row
    } else if constexpr (XM == 2) {
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xf, 0xf, false));  // quad_perm [2,3,0,1]
    } else {
        static_assert(XM == 1, "q4w17_xor");
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xf, 0xf, false));  // quad_perm [1,0,3,2]
    }
}

// one recursive-halving step: lanes with (lane & XM) keep the upper half of v, the others the lower half
// A39 (Wave39A, GGML_HIP_Q4_HC_W39=1): select values, not addresses. Otherwise LLVM turns hi ? v[i] : v[j] into a variable index
// into v, which costs a compare / select ladder per element. Same operands, same bits.
template <int XM, int ACTIVE, bool A39 = false, int N> static __device__ __forceinline__ void q4w17_halve(float (&v)[N], const int lane) {
    const bool hi = (lane & XM) != 0;
#pragma unroll
    for (int k = 0; k < ACTIVE / 2; ++k) {
        if constexpr (A39) {
            float lo = v[k], up = v[k + ACTIVE / 2];
            asm volatile("" : "+v"(lo), "+v"(up));
            v[k] = (hi ? up : lo) + q4w17_xor<XM>(hi ? lo : up);
            continue;
        }
        const float keep = hi ? v[k + ACTIVE / 2] : v[k];
        const float send = hi ? v[k] : v[k + ACTIVE / 2];
        v[k] = keep + q4w17_xor<XM>(send);
    }
}

// keep the packed weights live across the token loop (no hoisted fp32 decode: +32..64 VGPR)
static __device__ __forceinline__ void q4w17_opaque(q4w10_wq8 & g) {
    asm volatile("" : "+v"(g.w0), "+v"(g.w1), "+v"(g.w2), "+v"(g.dh));
}
static __device__ __forceinline__ void q4w17_opaque(q4hc_wg<GGML_TYPE_BF16> & g) {
    asm volatile("" : "+v"(g.q.x), "+v"(g.q.y), "+v"(g.q.z), "+v"(g.q.w));
}

template <ggml_type WT> using q4w17_wt = q4w10_wt<WT, WT == GGML_TYPE_Q8_0>;

// Q8_0 down-role group after the loads landed: q0 / q1 / d exactly as q4w10_dot2 assembles them (3 VGPR, not 5)
struct q4w17_q8a {
    uint32_t q0, q1;
    float    d;
    __device__ __forceinline__ void set(const q4w10_wq8 & g) {
        q0 = __builtin_amdgcn_alignbit(g.w1, g.w0, g.sh);
        q1 = __builtin_amdgcn_alignbit(g.w2, g.w1, g.sh);
        d  = q4hc_h2f(g.dh);
    }
};
static __device__ __forceinline__ void q4w17_opaque(q4w17_q8a & g) {
    asm volatile("" : "+v"(g.q0), "+v"(g.q1), "+v"(g.d));
}
// q4w10_dot2 (Q8_0) over the 4 elements of one float4: weights k0 .. k0+3 of the group (bytes of q0 or q1)
template <int HALF>
static __device__ __forceinline__ q4w10_pair q4w17_dot2q(const q4w17_q8a & wa, const q4w17_q8a & wb, const float4 a,
                                                         q4w10_pair s) {
    const uint32_t qa = HALF ? wa.q1 : wa.q0;
    const uint32_t qb = HALF ? wb.q1 : wb.q0;
    const q4w10_pair d = { wa.d, wb.d };
    s = __builtin_elementwise_fma(q4w10_decode2<0>(qa, qb, d), (q4w10_pair) { a.x, a.x }, s);
    s = __builtin_elementwise_fma(q4w10_decode2<1>(qa, qb, d), (q4w10_pair) { a.y, a.y }, s);
    s = __builtin_elementwise_fma(q4w10_decode2<2>(qa, qb, d), (q4w10_pair) { a.z, a.z }, s);
    s = __builtin_elementwise_fma(q4w10_decode2<3>(qa, qb, d), (q4w10_pair) { a.w, a.w }, s);
    return s;
}
// BF16 counterpart (q4w10_dot2 BF16 order): dwords 2*HALF, 2*HALF+1 of the group
template <int HALF>
static __device__ __forceinline__ q4w10_pair q4w17_dot2q(const q4hc_wg<GGML_TYPE_BF16> & wa,
        const q4hc_wg<GGML_TYPE_BF16> & wb, const float4 a, q4w10_pair s) {
    const uint32_t qa[2] = { HALF ? wa.q.z : wa.q.x, HALF ? wa.q.w : wa.q.y };
    const uint32_t qb[2] = { HALF ? wb.q.z : wb.q.x, HALF ? wb.q.w : wb.q.y };
    const float z[4] = { a.x, a.y, a.z, a.w };
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const q4w10_pair lo = { __uint_as_float(qa[k] << 16), __uint_as_float(qb[k] << 16) };
        const q4w10_pair hi = { __uint_as_float(qa[k] & 0xffff0000u), __uint_as_float(qb[k] & 0xffff0000u) };
        s = __builtin_elementwise_fma(lo, (q4w10_pair) { z[2*k], z[2*k] }, s);
        s = __builtin_elementwise_fma(hi, (q4w10_pair) { z[2*k+1], z[2*k+1] }, s);
    }
    return s;
}
template <ggml_type WT> using q4w17_dwt = std::conditional_t<WT == GGML_TYPE_Q8_0, q4w17_q8a, q4hc_wg<GGML_TYPE_BF16>>;

struct q4w17_smem_down {
    float4 g[512];    // gamma of this block's stream (both 1024-chunks)
    float  ssq[8][2]; // [t][chunk of the stream] wave-summed squares
};
template <int NT> struct q4w17_smem_up {
    float4 los[NT][Q4W8_R / 4];  // silu(lo)
    float  xs[NT][Q4W8_UR];
    float  gl[NT][Q4W8_UR];
};
template <int NT> union q4w17_smem {
    q4w17_smem_down    d;
    q4w17_smem_up<NT>  u;
};

static __device__ __forceinline__ float q4w17_square(float x) {
    float v = x * x;
    asm volatile("" : "+v"(v));
    return v;
}

template <ggml_type WT, int NT, int RW = Q4W6_RW>
static __device__ __forceinline__ void q4w17_down_role(const q4hc_down_args & a, const int bd, q4w17_smem_down & sm) {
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
    const float * xst = a.x + sh * a.x_s1 + lane * 8;  // + t * x_s2 + chunk * 1024 + h * 512

    // Issue RMS tasks, gamma and weights before the token loop.
    constexpr int NQ = (2 * NT + 7) / 8;  // rms tasks per wave
    float4 xa[NQ][4];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tau = min(w + 8 * q, 2 * NT - 1);  // idle waves re-read the last task (never stored)
        const float * xp = xst + (tau >> 1) * a.x_s2 + (tau & 1) * 1024;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            xa[q][2 * h + 0] = ((const float4 *) (xp + h * 512))[0];
            xa[q][2 * h + 1] = ((const float4 *) (xp + h * 512))[1];
        }
    }
    const float4 gq = ((const float4 *) (a.gamma + sh * 2048))[tid];  // -> LDS (16 fewer VGPR in the loop)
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

    // rms pre-pass: same lane mapping / squaring order as q4w6_down_role's ssc[jj], same butterfly bits
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tau = w + 8 * q;
        // Match mix6's gfx90a SLP contraction: odd squares through element 7 (9 for chunk 0) round separately.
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
            q4w17_opaque(wd[rb][h]);  // materialize here: the raw dwords die before the loop
        }
    }
    __syncthreads();
    const float4 * gs = sm.g + j * 256 + lane * 2;  // + h * 128 + {0, 1}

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
        float sq = 0.0f;  // chunk order 2s, 2s+1 from 0.0f
        sq += sm.ssq[t][0];
        sq += sm.ssq[t][1];
        const float r = rsqrtf(sq / (float) a.E + a.eps);
        // y one float4 at a time, consumed by every row pair in the q4w10_dot2 element order (h, k = 0..7)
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
        // Scatter rows while preserving the xor mask order 32, 16, 8, 4, 2, 1.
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
            g_q4w6_part[((size_t) t * a.Rout + o) * 8 + c] = u;
        }
    }
}

template <ggml_type WT, int NT>
static __device__ __forceinline__ void q4w17_up_role(const q4hc_up_args & a, const int bu, q4w17_smem_up<NT> & sm,
                                                     unsigned int * sync, const unsigned int n_down,
                                                     const unsigned int n_up, const q4w6_lo_args & w6) {
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    q4w17_wt<WT> wr[Q4W8_NG];
#pragma unroll
    for (int i = 0; i < Q4W8_NG; ++i) {
        const int g  = lane + 64 * i;
        const int jr = wave * 16 + (g >> 5);
        const int kg = g & 31;
        const int s  = jr / Q4W8_EB;
        const int e  = bu * Q4W8_EB + (jr - s * Q4W8_EB);
        wr[i].load(a.W + (size_t) (unsigned) (s * 2048 + e) *
                             (WT == GGML_TYPE_BF16 ? Q4W8_R * 2 : Q4W8_R / QK8_0 * sizeof(block_q8_0)), kg * 8);
    }

    if (tid == 0) {  // Wave6A poll
        while (__hip_atomic_load(&sync[64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < n_down) {
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    constexpr int RT = Q4HC_NTH - 64;
    unsigned int  f  = 0;
    if (tid == RT) {
        f = __hip_atomic_fetch_add(&sync[128], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    // silu(lo) for every token: all part loads in flight together (lo = SCALE(chunk-order sum), as q4hc_up_role)
    constexpr int NK = (NT * Q4W8_R + Q4HC_NTH - 1) / Q4HC_NTH;
    float4 pa[NK], pb[NK];
#pragma unroll
    for (int k = 0; k < NK; ++k) {
        const int idx = min(tid + Q4HC_NTH * k, NT * Q4W8_R - 1);
        const float4 * pp = (const float4 *) (w6.part + ((size_t) (idx >> 8) * w6.Rout + (idx & 255)) * 8);
        pa[k] = pp[0];
        pb[k] = pp[1];
    }
    constexpr int NX = (NT * Q4W8_UR + Q4HC_NTH - 1) / Q4HC_NTH;
    float xsv[NX];
#pragma unroll
    for (int k = 0; k < NX; ++k) {
        const int idx = min(tid + Q4HC_NTH * k, NT * Q4W8_UR - 1);
        const int t   = idx >> 7;
        const int jr  = idx & 127;
        const int s   = jr / Q4W8_EB;
        const int e   = bu * Q4W8_EB + (jr - s * Q4W8_EB);
        xsv[k] = a.xn[(size_t) t * (a.E * a.H) + s * a.E + e];
    }
#pragma unroll
    for (int k = 0; k < NK; ++k) {
        const int idx = tid + Q4HC_NTH * k;
        if (idx < NT * Q4W8_R) {
            const int t = idx >> 8;
            const int i = idx & 255;
            float     v = 0.0f;
            v += pa[k].x; v += pa[k].y; v += pa[k].z; v += pa[k].w;
            v += pb[k].x; v += pb[k].y; v += pb[k].z; v += pb[k].w;
            const float l = w6.s_lo * v + w6.b_lo;
            ((float *) sm.los[t])[i] = q4hc_silu(l);
            if (bu == 0) {
                w6.lo[t * w6.lo_ld + i] = l;
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NX; ++k) {
        const int idx = tid + Q4HC_NTH * k;
        if (idx < NT * Q4W8_UR) {
            sm.xs[idx >> 7][idx & 127] = xsv[k];
        }
    }
    if (bu == 0) {  // lo rows R .. Rout-1 (inject tail): published only
        const int nx = w6.Rout - Q4W8_R;
        for (int idx = tid; idx < NT * nx; idx += Q4HC_NTH) {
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
    const int jr = wave * 16 + (lane >> 5) + 2 * ((kg >> 2) & 7);  // the up-row this lane holds after the halving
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
        q4w17_halve<16, 8>(u, lane);  // index bit 2
        q4w17_halve<8, 4>(u, lane);   // index bit 1
        q4w17_halve<4, 2>(u, lane);   // index bit 0 -> i = (kg >> 2) & 7
        float v = u[0];
        v += q4w17_xor<2>(v);
        v += q4w17_xor<1>(v);
        if ((kg & 3) == 0) {
            sm.gl[t][jr] = __fmul_rn(sm.xs[t][jr], q4hc_sigmoid(v));  // MUL(xn, SIGMOID(u))
        }
    }
    __syncthreads();

    if (tid < NT * Q4W8_EB) {  // MEAN_D1 over the hc streams
        const int t   = tid >> 5;
        const int el  = tid & 31;
        float     sum = 0.0f;
        for (int s = 0; s < a.H; ++s) {
            sum = __fadd_rn(sum, sm.gl[t][s * Q4W8_EB + el]);
        }
        a.dst[t * a.dst_ld + bu * Q4W8_EB + el] = sum / (float) a.H;
    }

    if (tid == RT && f == n_up - 1) {  // last up block re-arms (as q4w8_up_role)
        atomicExch(&sync[0], 0u);
        atomicExch(&sync[64], 0u);
        atomicExch(&sync[128], 0u);
    }
}

template <ggml_type WT, int NT, bool W19 = false>
__launch_bounds__(Q4HC_NTH, 4) static __global__
void k_q4hc_mix17(const q4hc_down_args da, const q4hc_up_args ua, const int n_down, const int n_up) {
    static_assert(WT == GGML_TYPE_BF16 || WT == GGML_TYPE_Q8_0, "q4w17 weight type");
    static_assert(NT >= 2 && NT <= 8, "q4w17 T");
    __shared__ q4w17_smem<NT> sm;
    __shared__ int            role;
    unsigned int * sync = g_q4w17_sync;
    if (threadIdx.x == 0) {
        role = (int) atomicAdd(&sync[0], 1u);
    }
    __syncthreads();
    const int b = role;
    if (b < n_down) {
        q4w17_down_role<WT, NT, W19 ? 2 : Q4W6_RW>(da, b, sm.d);
        __threadfence();  // part / xn stores reach L2 before the release below
        __syncthreads();
        if (threadIdx.x == 0) {
            __hip_atomic_fetch_add(&sync[64], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        const q4w6_lo_args la = { g_q4w6_part, da.Rout, da.s_lo, da.b_lo, da.lo, da.lo_ld };
        q4w17_up_role<WT, NT>(ua, b - n_down, sm.u, sync, (unsigned int) n_down, (unsigned int) n_up, la);
    }
}

#include "qwen4-wave2b.cuh"

// ------------------------------------------------------------------------------------------------- combine
// out[t,s,e] = res[t,s,e] + bo[t,e] * (s2 * sigmoid([s1 *] inj[t,s] [+ b1]) + b2); float4 over e.
// res may alias out exactly (same index): no __restrict__ on either. grid = (ceil(E4/256), H*T): no 64-bit div/mod.
static __global__ void k_q4hc_combine(const float * res, const int64_t res_s1, const int64_t res_s2,
                                      const float * __restrict__ bo, const int64_t bo_s2, const char * __restrict__ inj,
                                      const int64_t inj_nb1, float * out, const int E4, const int H, const int T,
                                      const int has_s1, const float s1, const float b1, const float s2, const float b2) {
    const int e4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int sh = blockIdx.y % H;
    const int t  = blockIdx.y / H;
    if (e4 >= E4) {
        return;
    }
    float v = *(const float *) (inj + t * inj_nb1 + sh * (int64_t) sizeof(float));
    const float  w  = q4hc_cmb_w(v, has_s1, s1, b1, s2, b2);  // [SCALE] -> SIGMOID -> SCALE (shared with Wave9D)
    const float4 b4 = ((const float4 *) (bo + t * bo_s2))[e4];
    const float4 r4 = ((const float4 *) (res + t * res_s2 + sh * res_s1))[e4];
    float4       y;
    y.x = __fadd_rn(r4.x, __fmul_rn(b4.x, w));       // ADD(res, MUL(REPEAT(bo), w))
    y.y = __fadd_rn(r4.y, __fmul_rn(b4.y, w));
    y.z = __fadd_rn(r4.z, __fmul_rn(b4.z, w));
    y.w = __fadd_rn(r4.w, __fmul_rn(b4.w, w));
    ((float4 *) (out + ((int64_t) t * H + sh) * (int64_t) E4 * 4))[e4] = y;
}

// ------------------------------------------------------------------------------------------------- host launch
static q4hc_down_args q4hc_make_down(const ggml_cuda_q4hc_anchor & an) {
    q4hc_down_args a;
    a.x     = (const float *) an.x->data;
    a.x_s1  = (int64_t) (an.x->nb[1] / sizeof(float));
    a.x_s2  = (int64_t) (an.x->nb[2] / sizeof(float));
    a.gamma = (const float *) an.gamma->data;
    a.E     = (int) an.E;
    a.H     = (int) an.H;
    a.NC    = (int) (an.E * an.H / 1024);
    a.W     = (const char *) an.w_down->data;
    a.w_nb1 = (int64_t) an.w_down->nb[1];
    a.Rout  = (int) an.Rout;
    a.eps   = an.eps;
    a.s_lo  = an.s_lo;
    a.b_lo  = an.b_lo;
    a.lo    = (float *) an.lo;
    a.lo_ld = an.lo_ld;
    a.xn    = (float *) an.xn;
    return a;
}

static q4hc_up_args q4hc_make_up(const ggml_cuda_q4hc_anchor & an, ggml_tensor * dst) {
    q4hc_up_args a;
    a.lo     = (const float *) an.lo;
    a.lo_ld  = an.lo_ld;
    a.R      = (int) an.R;
    a.xn     = (const float *) an.xn;
    a.W      = (const char *) an.w_up->data;
    a.w_nb1  = (int64_t) an.w_up->nb[1];
    a.E      = (int) an.E;
    a.H      = (int) an.H;
    a.dst    = (float *) dst->data;
    a.dst_ld = (int64_t) (dst->nb[2] / sizeof(float));
    a.aq     = nullptr;
    a.ad     = nullptr;
    return a;
}

static unsigned q4hc_n_down(const ggml_cuda_q4hc_anchor & an) { return (unsigned) ((an.Rout + Q4HC_RB - 1) / Q4HC_RB); }
static unsigned q4hc_n_up(const ggml_cuda_q4hc_anchor & an) { return (unsigned) (an.E * an.H / 64); }

// w3: GGML_HIP_Q4_WAVE3A. aq/ad: claimed preq cache for dst (T == 1 only), else nullptr.
template <ggml_type WT, int NT>
static void q4hc_launch_down(const ggml_cuda_q4hc_anchor & an, cudaStream_t stream, bool w3) {
    if constexpr (WT == GGML_TYPE_Q8_0) {
        if (w3) {
            k_q4hc_down<WT, NT, true><<<q4hc_n_down(an), Q4HC_NTH, 0, stream>>>(q4hc_make_down(an));
            return;
        }
    }
    GGML_UNUSED(w3);
    k_q4hc_down<WT, NT, false><<<q4hc_n_down(an), Q4HC_NTH, 0, stream>>>(q4hc_make_down(an));
}

template <ggml_type WT, int NT>
static void q4hc_launch_up(const ggml_cuda_q4hc_anchor & an, ggml_tensor * dst, cudaStream_t stream, bool w3,
                           int32_t * aq, float * ad) {
    q4hc_up_args ua = q4hc_make_up(an, dst);
    if constexpr (q4hc_w3_inst<WT, NT>) {
        if (w3) {
            ua.aq = aq;
            ua.ad = ad;
            k_q4hc_up<WT, NT, true><<<q4hc_n_up(an), Q4HC_NTH, 0, stream>>>(ua);
            return;
        }
    }
    GGML_UNUSED_VARS(w3, aq, ad);
    k_q4hc_up<WT, NT, false><<<q4hc_n_up(an), Q4HC_NTH, 0, stream>>>(ua);
}

template <ggml_type WT, int NT>
static void q4hc_launch_mix1(const ggml_cuda_q4hc_anchor & an, ggml_tensor * dst, cudaStream_t stream, bool w3,
                             int32_t * aq, float * ad) {
    const unsigned nd = q4hc_n_down(an), nu = q4hc_n_up(an);
    q4hc_up_args   ua = q4hc_make_up(an, dst);
    if constexpr (q4hc_w3_inst<WT, NT>) {
        if (w3) {
            ua.aq = aq;
            ua.ad = ad;
            k_q4hc_mix1<WT, NT, true><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu);
            return;
        }
    }
    GGML_UNUSED_VARS(w3, aq, ad);
    k_q4hc_mix1<WT, NT, false><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu);
}

// Wave6A launch: split-D down role + lo-from-partials up role (bit-identical outputs to q4hc_launch_mix1).
template <ggml_type WT, int NT>
static void q4hc_launch_mix6(const ggml_cuda_q4hc_anchor & an, ggml_tensor * dst, cudaStream_t stream, bool w3,
                             int32_t * aq, float * ad) {
    if constexpr (WT == GGML_TYPE_F32) {  // F32 weights (not shipped) need 2x the weight VGPRs and spill at T = 2
        q4hc_launch_mix1<WT, NT>(an, dst, stream, w3, aq, ad);
    } else {
        const unsigned nd = (unsigned) (an.H * ((an.Rout + Q4W6_DR - 1) / Q4W6_DR)), nu = q4hc_n_up(an);
        q4hc_up_args   ua = q4hc_make_up(an, dst);
        if constexpr (q4hc_w3_inst<WT, NT>) {
            if (w3) {
                ua.aq = aq;
                ua.ad = ad;
                k_q4hc_mix6<WT, NT, true><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu);
                return;
            }
        }
        GGML_UNUSED_VARS(w3, aq, ad);
        k_q4hc_mix6<WT, NT, false><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu);
    }
}

// Q8_0 mix8: direct SDWA decode, paired FP32 rows, and one sigmoid stage.
static bool q4hc_wave10a() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4_WAVE10A", 1) != 0;
    return v;
}

// Dense BF16 row pairing and consolidated up sigmoid; retain the original fallback.
static bool q4hc_wave12b() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4_WAVE12B", 1) != 0;
    return v;
}

static bool q4hc_wave18c() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4HC_W18C", 1) != 0;
    return v;
}

// Wave8A launch (T == 1, R == 256, w3): 4*ceil(Rout/16) down + E*H/128 up blocks (68 + 64 for Rout = 260).
// aq / ad: claimed preq cache for dst or nullptr. Returns false for weight types it does not cover (F32).
// cb != nullptr: Wave9D k_q4hc_cmix8 (the folded combine is computed and stored by the same launch).
static bool q4hc_launch_mix8(const ggml_cuda_q4hc_anchor & an, ggml_tensor * dst, cudaStream_t stream, int32_t * aq,
                             float * ad, const q4w9_cmb_args * cb = nullptr) {
    const unsigned nd = (unsigned) (an.H * ((an.Rout + Q4W6_DR - 1) / Q4W6_DR)), nu = (unsigned) (an.E * an.H / Q4W8_UR);
    q4hc_up_args   ua = q4hc_make_up(an, dst);
    ua.aq = aq;
    ua.ad = ad;
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (q4hc_wave18c() && dev.cc == GGML_CUDA_CC_CDNA2 && dev.nsm == 104 && dev.warp_size == 64 &&
        an.T == 1 && an.E == 2048 && an.H == 4 && an.R == Q4W8_R && (an.Rout == 256 || an.Rout == 260)) {
        const unsigned nd18 = (unsigned) (an.H * ((an.Rout + 7) / 8));
        if (cb && an.w_down->type == GGML_TYPE_BF16 && q4hc_wave12b() &&
            an.w_down->nb[1] == 8192 * 2 && an.w_up->nb[1] == Q4W8_R * 2 &&
            (((uintptr_t) an.w_down->data | (uintptr_t) an.w_up->data) & 15) == 0) {
            k_q4hc_cmix8<GGML_TYPE_BF16, false, true, true><<<nd18 + nu, Q4HC_NTH, 0, stream>>>(
                q4hc_make_down(an), ua, (int) nd18, (int) nu, *cb);
            return true;
        }
        if (!cb && an.w_down->type == GGML_TYPE_Q8_0 && q4hc_wave10a() &&
            an.w_down->nb[1] == 8192 / QK8_0 * sizeof(block_q8_0) &&
            an.w_up->nb[1] == Q4W8_R / QK8_0 * sizeof(block_q8_0) &&
            (((uintptr_t) an.w_down->data | (uintptr_t) an.w_up->data) & 3) == 0) {
            k_q4hc_mix8<GGML_TYPE_Q8_0, true, false, true><<<nd18 + nu, Q4HC_NTH, 0, stream>>>(
                q4hc_make_down(an), ua, (int) nd18, (int) nu);
            return true;
        }
    }
    if (cb) {
        switch (an.w_down->type) {
            case GGML_TYPE_BF16:
                if (q4hc_wave12b() && an.w_down->nb[1] == 8192 * 2 && an.w_up->nb[1] == Q4W8_R * 2 &&
                    (((uintptr_t) an.w_down->data | (uintptr_t) an.w_up->data) & 15) == 0) {
                    k_q4hc_cmix8<GGML_TYPE_BF16, false, true><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu, *cb);
                } else {
                    k_q4hc_cmix8<GGML_TYPE_BF16><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu, *cb);
                }
                return true;
            case GGML_TYPE_F16:  k_q4hc_cmix8<GGML_TYPE_F16><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu, *cb);  return true;
            case GGML_TYPE_Q8_0:
                if (q4hc_wave10a() && an.w_down->nb[1] == 8192 / QK8_0 * sizeof(block_q8_0) &&
                    an.w_up->nb[1] == Q4W8_R / QK8_0 * sizeof(block_q8_0) &&
                    (((uintptr_t) an.w_down->data | (uintptr_t) an.w_up->data) & 3) == 0) {
                    k_q4hc_cmix8<GGML_TYPE_Q8_0, true><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu, *cb);
                } else {
                    k_q4hc_cmix8<GGML_TYPE_Q8_0><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu, *cb);
                }
                return true;
            default: return false;
        }
    }
    switch (an.w_down->type) {
        case GGML_TYPE_BF16:
                if (q4hc_wave12b() && an.w_down->nb[1] == 8192 * 2 && an.w_up->nb[1] == Q4W8_R * 2 &&
                    (((uintptr_t) an.w_down->data | (uintptr_t) an.w_up->data) & 15) == 0) {
                    k_q4hc_mix8<GGML_TYPE_BF16, false, true><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu);
                } else {
                    k_q4hc_mix8<GGML_TYPE_BF16><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu);
                }
                return true;
        case GGML_TYPE_F16:  k_q4hc_mix8<GGML_TYPE_F16><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu);  return true;
        case GGML_TYPE_Q8_0:
            if (q4hc_wave10a() && an.w_down->nb[1] == 8192 / QK8_0 * sizeof(block_q8_0) &&
                    an.w_up->nb[1] == Q4W8_R / QK8_0 * sizeof(block_q8_0) &&
                    (((uintptr_t) an.w_down->data | (uintptr_t) an.w_up->data) & 3) == 0) {
                k_q4hc_mix8<GGML_TYPE_Q8_0, true><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu);
            } else {
                k_q4hc_mix8<GGML_TYPE_Q8_0><<<nd + nu, Q4HC_NTH, 0, stream>>>(q4hc_make_down(an), ua, (int) nd, (int) nu);
            }
            return true;
        default: return false;
    }
}

#define Q4HC_NT_SWITCH(FN, WT, ...)                   \
    switch (an.T) {                                     \
        case 1: FN<WT, 1>(__VA_ARGS__); break;          \
        case 2: FN<WT, 2>(__VA_ARGS__); break;          \
        case 3: FN<WT, 3>(__VA_ARGS__); break;          \
        case 4: FN<WT, 4>(__VA_ARGS__); break;          \
        case 5: FN<WT, 5>(__VA_ARGS__); break;          \
        case 6: FN<WT, 6>(__VA_ARGS__); break;          \
        case 7: FN<WT, 7>(__VA_ARGS__); break;          \
        case 8: FN<WT, 8>(__VA_ARGS__); break;          \
        default: GGML_ABORT("q4hc: T=%d", (int) an.T);  \
    }

#define Q4HC_TYPE_SWITCH(TYPE, FN, ...)                                                 \
    switch (TYPE) {                                                                     \
        case GGML_TYPE_F32:  Q4HC_NT_SWITCH(FN, GGML_TYPE_F32, __VA_ARGS__);  break;    \
        case GGML_TYPE_F16:  Q4HC_NT_SWITCH(FN, GGML_TYPE_F16, __VA_ARGS__);  break;    \
        case GGML_TYPE_BF16: Q4HC_NT_SWITCH(FN, GGML_TYPE_BF16, __VA_ARGS__); break;    \
        case GGML_TYPE_Q8_0: Q4HC_NT_SWITCH(FN, GGML_TYPE_Q8_0, __VA_ARGS__); break;    \
        default: GGML_ABORT("q4hc: weight type %s", ggml_type_name(TYPE));            \
    }

static bool q4hc_onepass() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4_HC_FUSE_1K", 1) != 0;
    return v;
}

// GGML_HIP_Q4_WAVE3A default 1: fused Q8_1 prequant of the mix output (T == 1) + Q8_0 global-load fix.
// 0 = the wave2 kernels exactly (ABBA baseline). Part of ggml_cuda_q4hc_mode_sig (HIP-graph capture key).
static bool q4hc_wave3a() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4_WAVE3A", 1) != 0;
    return v;
}

// GGML_HIP_Q4_WAVE6A default 1: k_q4hc_mix6 replaces k_q4hc_mix1 where its shape contract holds (E == 2048 ->
// 2 chunks per stream, H == 4 -> 8 chunk partials, R in {256, 512}, R <= Rout <= 512). 0 = k_q4hc_mix1 exactly.
static bool q4hc_wave6a() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4_WAVE6A", 1) != 0;
    return v;
}

static bool q4hc_wave6a_ok(const ggml_cuda_q4hc_anchor & an) {
    return an.E == 2048 && an.H == 4 && (an.R == 256 || an.R == 512) && an.R <= an.Rout && an.Rout <= Q4W6_MAX_ROUT &&
           an.T >= 1 && an.T <= 8;
}

// GGML_HIP_Q4_WAVE8A default 1: k_q4hc_mix8 replaces k_q4hc_mix6<WT, 1, true> at T == 1, R == 256 (Wave3A on).
// 0 = k_q4hc_mix6 exactly. Bit-identical outputs; part of ggml_cuda_q4hc_mode_sig.
static bool q4hc_wave8a() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4_WAVE8A", 1) != 0;
    return v;
}

// GGML_HIP_Q4HC_T28_W17D default 1: k_q4hc_mix17 replaces k_q4hc_mix6 at 2 <= T <= 8, R == 256 for dense BF16 / Q8_0
// (Wave10A / Wave12B stride + alignment contract). 0 = k_q4hc_mix6 exactly. Part of ggml_cuda_q4hc_mode_sig.
static bool q4hc_w17d() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4HC_T28_W17D", 1) != 0;
    return v;
}

static bool q4hc_w19d() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4HC_T28_W19D", 1) != 0;
    return v;
}

template <ggml_type WT, bool W19 = false>
static void q4hc_launch_mix17_t(const ggml_cuda_q4hc_anchor & an, ggml_tensor * dst, cudaStream_t stream) {
    const unsigned nd = (unsigned) (an.H * ((an.Rout + (W19 ? 8 : Q4W6_DR) - 1) / (W19 ? 8 : Q4W6_DR))), nu = (unsigned) (an.E * an.H / Q4W8_UR);
    const q4hc_down_args da = q4hc_make_down(an);
    const q4hc_up_args   ua = q4hc_make_up(an, dst);  // aq / ad stay nullptr (T > 1)
    switch (an.T) {
        case 2: k_q4hc_mix17<WT, 2, W19><<<nd + nu, Q4HC_NTH, 0, stream>>>(da, ua, (int) nd, (int) nu); break;
        case 3: k_q4hc_mix17<WT, 3, W19><<<nd + nu, Q4HC_NTH, 0, stream>>>(da, ua, (int) nd, (int) nu); break;
        case 4: k_q4hc_mix17<WT, 4, W19><<<nd + nu, Q4HC_NTH, 0, stream>>>(da, ua, (int) nd, (int) nu); break;
        case 5: k_q4hc_mix17<WT, 5, W19><<<nd + nu, Q4HC_NTH, 0, stream>>>(da, ua, (int) nd, (int) nu); break;
        case 6: k_q4hc_mix17<WT, 6, W19><<<nd + nu, Q4HC_NTH, 0, stream>>>(da, ua, (int) nd, (int) nu); break;
        case 7: k_q4hc_mix17<WT, 7, W19><<<nd + nu, Q4HC_NTH, 0, stream>>>(da, ua, (int) nd, (int) nu); break;
        case 8: k_q4hc_mix17<WT, 8, W19><<<nd + nu, Q4HC_NTH, 0, stream>>>(da, ua, (int) nd, (int) nu); break;
        default: GGML_ABORT("q4hc mix17: T=%d", (int) an.T);
    }
}

// Caller guarantees q4hc_wave6a_ok(an) and an.w_down->type == an.w_up->type. false: not covered -> mix6.
static bool q4hc_launch_mix17(const ggml_cuda_q4hc_anchor & an, ggml_tensor * dst, cudaStream_t stream) {
    if (an.T < 2 || an.T > 8 || an.R != Q4W8_R) {
        return false;
    }
    const uintptr_t al = (uintptr_t) an.w_down->data | (uintptr_t) an.w_up->data;
    switch (an.w_down->type) {
        case GGML_TYPE_BF16:
            if (an.w_down->nb[1] != 8192 * 2 || an.w_up->nb[1] != Q4W8_R * 2 || (al & 15) != 0) {
                return false;
            }
            {
            const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
            if (q4hc_w19d() && dev.cc == GGML_CUDA_CC_CDNA2 && dev.nsm == 104 && dev.warp_size == 64 &&
                (an.Rout == 256 || an.Rout == 260)) {
                q4hc_launch_mix17_t<GGML_TYPE_BF16, true>(an, dst, stream);
            } else {
                q4hc_launch_mix17_t<GGML_TYPE_BF16>(an, dst, stream);
            }
            }
            return true;
        case GGML_TYPE_Q8_0:
            if (an.w_down->nb[1] != 8192 / QK8_0 * sizeof(block_q8_0) ||
                an.w_up->nb[1] != Q4W8_R / QK8_0 * sizeof(block_q8_0) || (al & 3) != 0) {
                return false;
            }
            {
            const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
            if (q4hc_w19d() && dev.cc == GGML_CUDA_CC_CDNA2 && dev.nsm == 104 && dev.warp_size == 64 &&
                (an.Rout == 256 || an.Rout == 260)) {
                q4hc_launch_mix17_t<GGML_TYPE_Q8_0, true>(an, dst, stream);
            } else {
                q4hc_launch_mix17_t<GGML_TYPE_Q8_0>(an, dst, stream);
            }
            }
            return true;
        default:
            return false;
    }
}

#if defined(GGML_USE_HIP)
#include "qwen4-hc-batch-w31c.cuh"
#endif

// GGML_HIP_Q4_COMBINE_MIX_FUSE default 1: fold a plain T == 1 combine into the mix that reads its output (Wave9D).
// 0 = the Wave8A launches exactly. Part of ggml_cuda_q4hc_mode_sig (it changes the plan / launch count).
static bool q4hc_wave9d() {
    static const bool v = q4hc_env_int("GGML_HIP_Q4_COMBINE_MIX_FUSE", 1) != 0;
    return v;
}

static void q4hc_run_combine(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q4hc_anchor & an);
static void q4hc_run_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q4hc_anchor & an,
                         ggml_tensor * cdst = nullptr, const ggml_cuda_q4hc_anchor * can = nullptr);

#if defined(GGML_USE_HIP) && GGML_HIP_Q4_HC_BATCH_W31C
// Wave35B (GGML_HIP_Q4_HC_SLICE_T32, default on): a BF16 mix with 9 <= T <= 32 as balanced W31C slices of <= 8 tokens.
// Slices are independent: the planner proved over all T tokens that x / gamma (and res / bo / inj of a folded combine)
// do not overlap anything the mix writes (dst, lo, xn; for the fold also the combine dst), so an early slice never
// clobbers an input of a later one. The `part` scratch is per launch (<= 8 tokens, from the pool) and may be reused by the
// next slice: all launches go to the same in-order stream, which HIP-graph capture records as a linear chain.
// Wave39 (mode 2): 9 <= T <= 16 runs in one launch pair.
static void q4hc_run_mix_sliced(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q4hc_anchor & an,
                                ggml_tensor * cdst, const ggml_cuda_q4hc_anchor * can) {
    if (an.T <= q4hc_w39_max_t()) {
        if (q4hc_batch_w31c(ctx, an, dst, cdst, can)) {
            return;
        }
        if (can) {
            q4hc_run_combine(ctx, cdst, *can);
            can = nullptr;
            if (q4hc_batch_w31c(ctx, an, dst)) {
                return;
            }
        }
        // Not a W39 shape. The planner accepts every type at T <= 16 in this mode; a slice of <= 8 tokens is an ordinary mix.
        for (int64_t i = 0; i < ggml_q4hc_slice_count(an.T); ++i) {
            int64_t t0, n;
            ggml_q4hc_slice_range(an.T, i, t0, n);
            ggml_cuda_q4hc_mix_slice s(an, dst, nullptr, t0, n);
            q4hc_run_mix(ctx, &s.dst, s.an);
        }
        return;
    }
    GGML_ASSERT(an.T <= GGML_Q4HC_SLICE_MAX_T && an.w_down->type == GGML_TYPE_BF16 && an.w_up->type == GGML_TYPE_BF16);
    q4w32o_cmb_args whole;  // overlap check over all T tokens: a per-slice check would miss cross-slice overlap
    if (can && !q4w32o_make_cmb(an, cdst, *can, whole)) {
        q4hc_run_combine(ctx, cdst, *can);
        can = nullptr;
    }
    const int64_t ns = ggml_q4hc_slice_count(an.T);
    for (int64_t i = 0; i < ns; ++i) {
        int64_t t0, n;
        ggml_q4hc_slice_range(an.T, i, t0, n);
        ggml_cuda_q4hc_mix_slice s(an, dst, can, t0, n);
        const bool ok = q4hc_batch_w31c(ctx, s.an, &s.dst, can ? &s.x : nullptr, can ? &s.can : nullptr);
        GGML_ASSERT(ok && "q4hc slice: planner accepted a mix q4hc_batch_w31c rejects");
    }
}
#endif

// Wave35B mix slices need the W31C launch path on every device: there is no other fused kernel for T > 8, and the plan
// options are per process. A lowered GGML_HIP_Q4_HC_FUSE_MAX_T also disables them (no hole between max_t and 9).
static bool q4hc_mix_slice_available(const ggml_cuda_q4hc_opts & o) {
#if defined(GGML_USE_HIP) && GGML_HIP_Q4_HC_BATCH_W31C
    if (!o.mix || o.max_t != GGML_Q4HC_SLICE_NT || !q4hc_batch_w31c_enabled() || !q4hc_onepass() || !q4hc_wave6a()) {
        return false;
    }
    const auto & info = ggml_cuda_info();
    for (int i = 0; i < info.device_count; ++i) {
        if (info.devices[i].cc != GGML_CUDA_CC_CDNA2 || info.devices[i].warp_size != 64) {
            return false;
        }
    }
    return info.device_count > 0;
#else
    GGML_UNUSED(o);
    return false;
#endif
}

// cdst / can: the folded combine (its dst is an.x), or nullptr. If the fused k_q4hc_cmix8 cannot run for this anchor,
// the combine is launched here first (the planner proved its inputs are still intact at this point), then the mix.
static void q4hc_run_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q4hc_anchor & an,
                         ggml_tensor * cdst, const ggml_cuda_q4hc_anchor * can) {
#if defined(GGML_USE_HIP) && GGML_HIP_Q4_HC_BATCH_W31C
    if (an.T > GGML_Q4HC_SLICE_NT) {  // Wave35B
        q4hc_run_mix_sliced(ctx, dst, an, cdst, can);
        return;
    }
#endif
    cudaStream_t stream = ctx.stream();
    const bool   w3     = q4hc_wave3a();
    int32_t *    aq     = nullptr;
    float *      ad     = nullptr;
#if defined(GGML_USE_HIP)
    // The caller (q4hc_try) already invalidated the cache; a successful claim publishes dst as its new source.
    const int64_t EB = an.H > 0 ? 64 / an.H : 0;
    if (w3 && an.T == 1 && EB > 0 && EB <= 32 && 32 % EB == 0 && an.E % 32 == 0 && an.E / 32 <= Q4HC_PREQ_MAXQB &&
            ggml_is_contiguous(dst)) {
        if (!ggml_cuda_q8_m1_preq_claim(ctx, dst->data, (int) (an.E / 32), &aq, &ad)) {
            aq = nullptr;
            ad = nullptr;
        }
    }
#endif
    const bool fold_ok = q4hc_onepass() && an.w_down->type == an.w_up->type && q4hc_wave6a() && q4hc_wave6a_ok(an);
    if (can && !fold_ok) {  // no mix8-family path: run the deferred combine before the mix
        q4hc_run_combine(ctx, cdst, *can);
        can = nullptr;
    }
    if (q4hc_onepass() && an.w_down->type == an.w_up->type) {
        if (q4hc_wave6a() && q4hc_wave6a_ok(an)) {
            const bool m8 = w3 && q4hc_wave8a() && an.T == 1 && an.R == Q4W8_R;
            if (m8 && can && !can->experts && can->T == 1 && can->E == an.E && can->H == an.H) {
                q4w9_cmb_args cb;
                cb.res    = (const float *) can->res->data;
                cb.res_s1 = (int64_t) (can->res->nb[1] / sizeof(float));
                cb.bo     = (const float *) can->bo->data;
                cb.inj    = (const float *) can->inj->data;
                cb.out    = (float *) cdst->data;
                cb.has_s1 = can->has_s1 ? 1 : 0;
                cb.s1 = can->s1; cb.b1 = can->b1; cb.s2 = can->s2; cb.b2 = can->b2;
                if (q4hc_launch_mix8(an, dst, stream, aq, ad, &cb)) {
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
#if defined(GGML_USE_HIP) && GGML_HIP_Q4_HC_BATCH_W31C
            if (can && an.T >= 2 && q4hc_batch_w31c(ctx, an, dst, cdst, can)) {  // Wave32O: combine + down in one launch
                return;
            }
#endif
            if (can) {  // fused path not taken: run the deferred combine now
                q4hc_run_combine(ctx, cdst, *can);
                can = nullptr;
            }
            if (m8 && q4hc_launch_mix8(an, dst, stream, aq, ad)) {
                CUDA_CHECK(cudaGetLastError());
                return;
            }
#if defined(GGML_USE_HIP) && GGML_HIP_Q4_HC_BATCH_W31C
            if (an.T >= 2 && an.T <= 8 && q4hc_batch_w31c(ctx, an, dst)) {
                return;
            }
#endif
            if (q4hc_w17d() && an.T >= 2 && q4hc_launch_mix17(an, dst, stream)) {  // Wave17D
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            Q4HC_TYPE_SWITCH(an.w_down->type, q4hc_launch_mix6, an, dst, stream, w3, aq, ad);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        Q4HC_TYPE_SWITCH(an.w_down->type, q4hc_launch_mix1, an, dst, stream, w3, aq, ad);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    Q4HC_TYPE_SWITCH(an.w_down->type, q4hc_launch_down, an, stream, w3);
    CUDA_CHECK(cudaGetLastError());
    Q4HC_TYPE_SWITCH(an.w_up->type, q4hc_launch_up, an, dst, stream, w3, aq, ad);
    CUDA_CHECK(cudaGetLastError());
}

static void q4hc_run_combine(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q4hc_anchor & an) {
    if (an.experts) {
        // WAVE 7C-R5 (GGML_HIP_Q4_WAVE7C_COMBINE, default 1): 64 WGs/token (E/32) + all loads issued up front.
        // 0 = wave2b kernel exactly. Bit-identical outputs; read once per process (no HIP-graph key change needed).
        static const bool w7c = q4hc_env_int("GGML_HIP_Q4_WAVE7C_COMBINE", 1) != 0;
        const int k = (int) an.experts->ne[1];
        if (w7c && an.H <= 32 && k <= 16) {
            const dim3 grid((unsigned) ((an.E / 4 + 7) / 8), (unsigned) an.T);
#define Q4W7C_ARGS                                                                                                  \
            (const float *) an.experts->data, an.expert_scale ? (const float *) an.expert_scale->data : nullptr,    \
            (const float *) an.weights->data, k, (const float *) an.gate_w->data,                                   \
            (const float *) an.gate_x->data, (const float *) an.shexp->data, (const float *) an.res->data,          \
            an.res->nb[1] / sizeof(float), an.res->nb[2] / sizeof(float),                                           \
            (const char *) an.inj->data, an.inj->nb[1], (float *) dst->data,                                        \
            (int) an.E, (int) an.H, an.has_s1, an.s1, an.b1, an.s2, an.b2
            // WAVE 30B (GGML_HIP_Q4_W30B_COMBINE, default 1): all loads before the gate barrier (bit-identical);
            // 0 = Wave 7C w7<8> exactly. Read once per process.
            static const bool w30b = q4hc_env_int("GGML_HIP_Q4_W30B_COMBINE", 1) != 0;
            if (k <= 8 && w30b) {
                k_q4_moe_shexp_hc_combine_w30<8><<<grid, 256, 0, ctx.stream()>>>(Q4W7C_ARGS);
            } else if (k <= 8) {
                k_q4_moe_shexp_hc_combine_w7<8><<<grid, 256, 0, ctx.stream()>>>(Q4W7C_ARGS);
            } else {
                k_q4_moe_shexp_hc_combine_w7<16><<<grid, 256, 0, ctx.stream()>>>(Q4W7C_ARGS);
            }
#undef Q4W7C_ARGS
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        k_q4_moe_shexp_hc_combine<<<dim3((unsigned) (an.E / 256), (unsigned) an.T), 256, 0, ctx.stream()>>>(
            (const float *) an.experts->data, an.expert_scale ? (const float *) an.expert_scale->data : nullptr,
            (const float *) an.weights->data, (int) an.experts->ne[1], (const float *) an.gate_w->data,
            (const float *) an.gate_x->data, (const float *) an.shexp->data, (const float *) an.res->data,
            an.res->nb[1] / sizeof(float), an.res->nb[2] / sizeof(float),
            (const char *) an.inj->data, an.inj->nb[1], (float *) dst->data,
            (int) an.E, (int) an.H, an.has_s1, an.s1, an.b1, an.s2, an.b2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int  E4 = (int) (an.E / 4);
    const dim3 grid((unsigned) ((E4 + 255) / 256), (unsigned) (an.H * an.T), 1);
    k_q4hc_combine<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) an.res->data, (int64_t) (an.res->nb[1] / sizeof(float)), (int64_t) (an.res->nb[2] / sizeof(float)),
        (const float *) an.bo->data, (int64_t) (an.bo->nb[2] / sizeof(float)), (const char *) an.inj->data,
        (int64_t) an.inj->nb[1], (float *) dst->data, E4, (int) an.H, (int) an.T, an.has_s1 ? 1 : 0, an.s1, an.b1, an.s2,
        an.b2);
    CUDA_CHECK(cudaGetLastError());
}

static void q4hc_count(const ggml_tensor * dst, ggml_cuda_q4hc_kind kind) {
    const uint64_t c = g_q4hc_n_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (c == 1) {
        GGML_LOG_INFO("ggml_cuda_q4hc: qwen4 hyper-connection fused path ran (call 1) kind=%s node=%s\n",
                      kind == Q4HC_MIX ? "mix" : "combine", dst->name);
    }
}

static bool q4hc_try(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_plan & plan, ggml_tensor * node, ggml_cuda_q4hc_kind kind) {
    if (plan.anchors.empty()) {
        return false;
    }
    const auto is = plan.skip.find(node);
    if (is != plan.skip.end()) {
        return is->second == kind;  // elided into a later anchor of this kind
    }
    const auto ia = plan.anchors.find(node);
    if (ia == plan.anchors.end() || ia->second.kind != kind) {
        return false;
    }
    ctx.q8_m1_preq_invalidate();  // memory below is written outside the normal op path (same as the H13b / GDN hooks)
    if (kind == Q4HC_MIX) {
        const ggml_cuda_q4hc_anchor & an = ia->second;
        if (an.fold) {  // Wave9D: the combine producing an.x was deferred to this anchor
            const auto ic = plan.anchors.find(an.fold);
            GGML_ASSERT(ic != plan.anchors.end() && ic->second.kind == Q4HC_COMBINE && ic->second.folded);
            q4hc_run_mix(ctx, node, an, const_cast<ggml_tensor *>(an.fold), &ic->second);
        } else {
            q4hc_run_mix(ctx, node, an);
        }
    } else if (ia->second.folded) {
        // Wave9D: runs inside the consuming mix anchor (nothing between here and it reads / writes its memory)
    } else {
        q4hc_run_combine(ctx, node, ia->second);
    }
    q4hc_count(node, kind);
    return true;
}

bool ggml_cuda_try_qwen4_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_plan & plan, ggml_tensor * node) {
    return q4hc_try(ctx, plan, node, Q4HC_MIX);
}

bool ggml_cuda_try_qwen4_hc_combine(ggml_backend_cuda_context & ctx, const ggml_cuda_q4hc_plan & plan, ggml_tensor * node) {
    return q4hc_try(ctx, plan, node, Q4HC_COMBINE);
}

// ------------------------------------------------------------------------------------------------- planning
static const ggml_cuda_q4hc_opts & q4hc_opts() {
    static const ggml_cuda_q4hc_opts opts = [] {
        ggml_cuda_q4hc_opts o;
        const int m = q4hc_mode();
        o.wave2b   = q4hc_env_int("GGML_HIP_Q4_WAVE2B", 1) != 0;
        o.wave3b   = ggml_q4_wave3b_enabled();
        o.mix      = m == 1 || m == 2;
        o.combine  = m == 1 || m == 3;
        o.allow_q8 = q4hc_env_int("GGML_HIP_Q4_HC_FUSE_Q8", 1) != 0;
        const int t = q4hc_env_int("GGML_HIP_Q4_HC_FUSE_MAX_T", 8);
        o.max_t    = t < 1 ? 1 : (t > 8 ? 8 : t);
        o.fold     = q4hc_wave9d() && o.mix && o.combine;
#if defined(GGML_USE_HIP) && GGML_HIP_Q4_HC_BATCH_W31C
        o.fold_max_t = q4hc_w32o_cmix() ? 8 : 1;
#endif
        if (ggml_q4hc_slice_t32_enabled()) {  // Wave35B
            o.moe_max_t = GGML_Q4HC_SLICE_MAX_T;
            if (q4hc_mix_slice_available(o)) {
                o.mix_slice_t = GGML_Q4HC_SLICE_MAX_T;
                if (o.fold_max_t > 1) {
                    o.fold_max_t = GGML_Q4HC_SLICE_MAX_T;
                }
#if defined(GGML_USE_HIP) && GGML_HIP_Q4_HC_BATCH_W31C
                if (q4hc_w39_max_t() > o.max_t) {  // Wave39 mode 2: Q8_0 mixes at 9 <= T <= 16 too
                    o.max_t = q4hc_w39_max_t();
                }
#endif
            }
        }
        return o;
    }();
    return opts;
}

int ggml_cuda_q4hc_mode_sig() {
    const ggml_cuda_q4hc_opts & o = q4hc_opts();
#if defined(GGML_USE_HIP) && GGML_HIP_Q4_HC_BATCH_W31C
    const int w39 = q4hc_w39();
#else
    const int w39 = 0;
#endif
    return (w39 << 24) | (q4hc_mode() & 0xF) | ((o.allow_q8 ? 1 : 0) << 4) | (((int) o.max_t & 0xF) << 5) | ((q4hc_onepass() ? 1 : 0) << 9) | ((o.wave2b ? 1 : 0) << 10) |
           ((q4hc_wave3a() ? 1 : 0) << 11) | ((o.wave3b ? 1 : 0) << 12) |
           ((q4hc_wave6a() ? 1 : 0) << 13) | ((q4hc_wave8a() ? 1 : 0) << 14) |
           ((q4hc_opts().fold ? 1 : 0) << 15) | ((q4hc_wave10a() ? 1 : 0) << 16) | ((q4hc_wave12b() ? 1 : 0) << 17) |
           ((q4hc_w17d() ? 1 : 0) << 18) | ((q4hc_wave18c() ? 1 : 0) << 19) | ((q4hc_w19d() ? 1 : 0) << 20) |
           ((o.fold_max_t > 1 ? 1 : 0) << 21) | ((o.mix_slice_t > 0 ? 1 : 0) << 22) | ((o.moe_max_t > 8 ? 1 : 0) << 23);
}

void ggml_cuda_q4hc_add_alloc_deps(ggml_cgraph * cgraph, void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
                                   void * user_data) {
    if (!add_alloc_dep || q4hc_mode() == 0) {
        return;
    }
    ggml_cuda_q4hc_plan p;
    ggml_cuda_q4hc_plan_build(cgraph, q4hc_opts(), p, /*check_addresses=*/false);
    auto dep = [&](const ggml_tensor * x, const ggml_tensor * dst) {
        if (!x) return;
        ggml_tensor * r = const_cast<ggml_tensor *>(ggml_hc_plan_detail::root_of(x));
        if (r->buffer == nullptr && r->data == nullptr && (r->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0) {
            add_alloc_dep(user_data, r, const_cast<ggml_tensor *>(dst));
        }
    };
    for (const auto & kv : p.anchors) {
        const ggml_cuda_q4hc_anchor & an = kv.second;
        for (const ggml_tensor * x : { an.x, an.gamma, an.res, an.bo, an.inj, an.experts, an.expert_scale,
                                      an.weights, an.gate_w, an.gate_x, an.shexp }) dep(x, kv.first);
        if (an.fold) {  // Wave9D: the deferred combine reads res / bo / inj at the mix anchor
            const auto ic = p.anchors.find(an.fold);
            if (ic != p.anchors.end()) {
                for (const ggml_tensor * x : { ic->second.res, ic->second.bo, ic->second.inj }) dep(x, kv.first);
            }
        }
        const auto sc = p.scratch.find(kv.first);
        if (sc != p.scratch.end()) {
            for (const ggml_tensor * t : sc->second) dep(t, kv.first);
        }
    }
}

void ggml_cuda_q4hc_fuse_plan(const ggml_cgraph * cgraph, ggml_cuda_q4hc_plan & plan) {
    plan.skip.clear();
    plan.anchors.clear();
    plan.chains.clear();
    plan.scratch.clear();
    plan.n_unsafe = plan.n_mix = plan.n_combine = plan.n_fold = 0;
    const int mode = q4hc_mode();
    if (mode == 0) {
        return;
    }
    const ggml_cuda_q4hc_opts & opts = q4hc_opts();
    ggml_cuda_q4hc_plan_build(cgraph, opts, plan);
    if ((plan.n_mix > 0 || plan.n_combine > 0 || plan.n_unsafe > 0) && g_q4hc_logged_plan.fetch_add(1) == 0) {
        GGML_LOG_INFO("ggml_cuda_q4hc: first planned graph: %d mix + %d combine fused, %d kept unfused by the lifetime guard "
                      "(GGML_HIP_Q4_HC_FUSE=%d Q8=%d MAX_T=%d 1K=%d), %d combine folded into mix (GGML_HIP_Q4_COMBINE_MIX_FUSE)\n",
                      plan.n_mix, plan.n_combine, plan.n_unsafe, mode, opts.allow_q8 ? 1 : 0, (int) opts.max_t,
                      q4hc_onepass() ? 1 : 0, plan.n_fold);
    }
}
