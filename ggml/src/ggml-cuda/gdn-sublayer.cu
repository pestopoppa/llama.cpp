// C26-GDN-SUBLAYER (Arm 1 of C26-GDN-SUBLAYER-AND-MFMA-SMOKE, INF-48):
// Single-launch 10-op GDN decode/verify sub-layer fusion for MI210 (gfx90a).
//
// Fuses per GDN layer (for n_tokens in 1..16, S_v in {64, 128}, DCONV=4, non-KDA, non-tree, non-replay):
//   CONCAT(conv_states, qkv_mixed^T)
//   + K_conv x CPY(conv_state rollback slots)   [self-resetting atomicInc ticket over G * CTAS readers]
//   + SSM_CONV + SILU(conv)
//   + L2_NORM(Q) + L2_NORM(K)
//   + ADD(alpha, dt) + SOFTPLUS + MUL(a)        [gate -> exp(g)]
//   + SIGMOID(beta)                             [beta]
//   + GATED_DELTA_NET (+ state snapshot scatter)[single-pass S^T k + S^T q, strict __fmul_rn/__fmaf_rn]
//   + RMS_NORM + MUL(ssm_norm) + SILU(z) + MUL  [in-LDS for CTAS=1; deterministic last-WG atomicInc otherwise]
//
// Default ON on HIP; GGML_HIP_GDN_SUBLAYER=0 disables (read dynamically per call).
// W32H defaults on for CDNA2; GGML_HIP_GDN_W32H=0 restores the original kernel and CTAS heuristic.
// Optional CTAS override: GGML_HIP_GDN_SUBLAYER_CTAS=1|2|4 (4 requires W32H).

#include "gdn-sublayer.cuh"
#include "ggml-lever-registry.h"
#include "mmq-q8-m1.cuh"
#include "q8-preq-emit.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#define GDN_SL_LPC     8
#define GDN_SL_THREADS 256
#define GDN_SL_CH      8

static std::atomic<uint64_t> g_gdn_sublayer_n_calls{0};
static std::atomic<bool>     g_gdn_sublayer_witness_logged{false};
static std::atomic<int>      g_gdn_sublayer_unsafe_logged{0};

bool ggml_cuda_gdn_sublayer_enabled() {
#if defined(GGML_USE_HIP)
    // Literal env name so strings(1) verifies presence in libggml-hip.so.
    // WAVE 20A: default ON on HIP (GGML_HIP_GDN_SUBLAYER=0 disables; read dynamically for parity tests).
    const char * s = getenv("GGML_HIP_GDN_SUBLAYER");
    return (s == nullptr || atoi(s) != 0) && ggml_lever_enabled(GGML_LEVER_G1_GDN_SUBLAYER);
#else
    return false;
#endif
}

// WAVE 7C-R3 (GGML_HIP_OUTPROJ_PREQ, default 1): at T == 1 && B == 1, the gated-RMSNorm epilogue also writes the
// Q8_1 {aq, ad} of its output into the claimed L2-hot preq cache (ggml_cuda_q8_m1_preq_claim), so the following
// ssm_out GEMV (q8mf6_direct_m1_nosk_ksplit_preq<2>) skips per-K-step inline re-quantization. 0 = previous behavior.
static bool gdn_sl_outproj_preq_on() {
#if defined(GGML_USE_HIP)
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_OUTPROJ_PREQ");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
#else
    return false;
#endif
}

uint64_t ggml_cuda_gdn_sublayer_n_calls() {
    return g_gdn_sublayer_n_calls.load(std::memory_order_relaxed);
}

// -----------------------------------------------------------------------------
// Device precision, vector I/O, DPP reduction & agent-scope memory helpers
// -----------------------------------------------------------------------------

static __device__ __forceinline__ float gdn_sl_load(float x) { return x; }
static __device__ __forceinline__ float gdn_sl_load(const nv_bfloat16 & x) { return __bfloat162float(x); }
template <typename T> static __device__ __forceinline__ T gdn_sl_store(float x);
template <> __device__ __forceinline__ float       gdn_sl_store<float>(float x)       { return x; }
template <> __device__ __forceinline__ nv_bfloat16 gdn_sl_store<nv_bfloat16>(float x) { return __float2bfloat16(x); }

template <typename state_t>
static __device__ __forceinline__ void gdn_sl_ld4(const state_t * p, float * o) {
    if constexpr (std::is_same_v<state_t, float>) {
        const float4 x = *(const float4 *) p;
        o[0] = x.x; o[1] = x.y; o[2] = x.z; o[3] = x.w;
    } else {
        const uint2 x = *(const uint2 *) p;
        const state_t * e = (const state_t *) &x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = gdn_sl_load(e[j]);
        }
    }
}

template <typename state_t, bool nt>
static __device__ __forceinline__ void gdn_sl_st4(state_t * p, const float * o) {
    if constexpr (std::is_same_v<state_t, float>) {
#if defined(GGML_USE_HIP)
        if constexpr (nt) {
            typedef float gdn_sl_v4f __attribute__((ext_vector_type(4)));
            const gdn_sl_v4f xv = { o[0], o[1], o[2], o[3] };
            __builtin_nontemporal_store(xv, (gdn_sl_v4f *) p);
            return;
        }
#endif
        *(float4 *) p = make_float4(o[0], o[1], o[2], o[3]);
    } else {
        uint2 x;
        state_t * e = (state_t *) &x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            e[j] = gdn_sl_store<state_t>(o[j]);
        }
#if defined(GGML_USE_HIP)
        if constexpr (nt) {
            typedef unsigned int gdn_sl_v2u __attribute__((ext_vector_type(2)));
            const gdn_sl_v2u xv = { x.x, x.y };
            __builtin_nontemporal_store(xv, (gdn_sl_v2u *) p);
            return;
        }
#endif
        *(uint2 *) p = x;
    }
}

// 3-step DPP half-row butterfly sum for two floats at once (bit-identical across all 8 lanes)
static __device__ __forceinline__ float2 gdn_sl_sum8x2(float2 x) {
#if defined(GGML_USE_HIP)
    x.x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x.x), 0xB1,  0xF, 0xF, true));
    x.y += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x.y), 0xB1,  0xF, 0xF, true));
    x.x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x.x), 0x4E,  0xF, 0xF, true));
    x.y += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x.y), 0x4E,  0xF, 0xF, true));
    x.x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x.x), 0x141, 0xF, 0xF, true));
    x.y += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x.y), 0x141, 0xF, 0xF, true));
    return x;
#else
    x.x = warp_reduce_sum<GDN_SL_LPC>(x.x);
    x.y = warp_reduce_sum<GDN_SL_LPC>(x.y);
    return x;
#endif
}

static __device__ __forceinline__ float gdn_sl_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float gdn_sl_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float gdn_sl_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

static __device__ __forceinline__ void gdn_sl_fence_release() {
#if defined(GGML_USE_HIP)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    __threadfence();
#endif
}

static __device__ __forceinline__ void gdn_sl_fence_acquire() {
#if defined(GGML_USE_HIP)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
    __threadfence();
#endif
}

static __device__ __forceinline__ void gdn_sl_agent_store_f32(float * addr, float val) {
#if defined(GGML_USE_HIP)
    __hip_atomic_store(addr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *addr = val;
#endif
}

static __device__ __forceinline__ float gdn_sl_agent_load_f32(const float * addr) {
#if defined(GGML_USE_HIP)
    return __hip_atomic_load(addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *addr;
#endif
}

// -----------------------------------------------------------------------------
// Kernel parameter pack (passed by value, ~380 B)
// -----------------------------------------------------------------------------

template <typename state_t>
struct gdn_sublayer_params {
    const float *   conv_st;   // [3, C, B] (or [3*C, N_slots] when conv_idx != nullptr)
    const int32_t * conv_idx;  // optional I32[B] row index into conv_st
    int64_t         st_s1;     // channel stride (floats)
    int64_t         st_s2;     // seq/slot stride (floats)
    const float *   qkv;       // [T, C, B] transposed view of qkv_mixed
    int64_t         qkv_s0;    // token stride (floats)
    int64_t         qkv_s1;    // channel stride (floats, 1 when coalesced)
    int64_t         qkv_s2;    // seq stride (floats)
    const float *   conv_w;    // [4, C]
    int64_t         w_s1;      // channel stride (floats)
    const float *   alpha;     // [H_v, T, B]
    int64_t         alpha_s1, alpha_s2;
    const float *   dt;        // [H_v]
    const float *   a;         // [H_v]
    const float *   beta;      // [1, H_v, T, B]
    int64_t         beta_s1, beta_s2, beta_s3;
    const state_t * state_in;  // [S_v, S_v, H_v, B] (or [D, N_slots] when state_idx != nullptr)
    const int32_t * state_idx; // optional I32[B] row index into state_in
    int64_t         state_in_s3; // elements of state_t per sequence/slot in state_in
    state_t *       state_dst; // destination slot 0
    int64_t         state_slot_stride; // elements of state_t between rollback slots
    const float *   norm_w;    // [S_v]
    const float *   z_in;      // [S_v, H_v, T, B]
    int64_t         z_s1;      // head stride (floats)
    int64_t         z_s2, z_s3;
    float *         dst;       // [S_v, H_v, T, B] contiguous output

    uint32_t *      conv_counts; // self-resetting atomicInc tickets [B * H_k]
    uint32_t *      rms_counts;  // self-resetting atomicInc tickets [B * H_v]
    float *         rms_ss;      // partial sum-of-squares [B * H_v * 2 * TMAX]

    int64_t         H_k;
    int64_t         H_v;
    int64_t         q_off;
    int64_t         k_off;
    int64_t         v_off;
    uint3           hk_magic;    // fastmodulo(h_idx, H_k)
    float           scale;       // 1 / sqrt(S_v)
    float           eps_q;
    float           eps_k;
    float           eps_rms;
    int             n_tokens;
    int             K_state;
    int             K_conv;
    uint32_t        G_ctas;      // (H_v / H_k) * CTAS
    uint8_t         dt_first;
    uint8_t         a_first;
    uint8_t         z_sigmoid;

    int32_t         conv_sidx[GDN_SUBLAYER_MAX_CONV_SLOTS];
    float *         conv_dst[GDN_SUBLAYER_MAX_CONV_SLOTS];
    int64_t         conv_dst_s1[GDN_SUBLAYER_MAX_CONV_SLOTS];

    int32_t *       preq_aq;     // WAVE 7C-R3: Q8_1 emit target (nullptr = off; host sets it only for T == 1 && B == 1)
    float *         preq_ad;
};

// WAVE 7C-R3: one wave stores 64 contiguous outputs (two 32-float Q8 blocks, lane L <-> element L). elem is the
// flat dst index (row * S_v + cidx), so elem & 31 == lane & 31. Bit-identical to q8_prequant_vecs_f32: same
// exact max, d = amax / 127, rintf(v * 127 / amax), ok_d guard. All 64 lanes of the wave must be active.
template <typename state_t>
static __device__ __forceinline__ void gdn_sl_preq_emit(const gdn_sublayer_params<state_t> & p, const float y,
                                                        const int64_t elem) {
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    q8_preq_emit_32lane(y, (int) (elem >> 5), (int) (elem & 31), p.preq_aq, p.preq_ad);
#else
    GGML_UNUSED(p); GGML_UNUSED(y); GGML_UNUSED(elem);
#endif
}

// -----------------------------------------------------------------------------
// Fused 10-op GDN decode/verify sub-layer kernel (gfx90a wave64, 0 spills)
//   grid  = (H_v, B, CTAS), where CTAS = S_v / ((256 / 8) * C) in {1, 2, 4}
//   block = (256, 1, 1)
// -----------------------------------------------------------------------------

// WAVE 15C (HOIST, GGML_HIP_GDN_HOIST_W15C, default 1; only with SINGLE / T == 1): the recurrent-state register
// loads (Phase 1, C * NCH 16-B loads/thread, 4.19 MB/layer) are issued at kernel entry, before Phase 0, so the HBM
// latency of S overlaps the conv / L2-norm / atomicInc / k.q chain. Pure load re-ordering: S is only read by this WG
// (its own CPB columns) and is not touched by Phase 0, so every arithmetic op and FP32 reduction order is unchanged.
template <int S_v, bool keep_rs_t, typename state_t, int C, bool NT, bool SINGLE = false, bool HOIST = false>
__global__ void __launch_bounds__(GDN_SL_THREADS, 2)
gdn_sublayer_cuda(const gdn_sublayer_params<state_t> p) {
    constexpr int TPB  = GDN_SL_THREADS; // 256
    constexpr int LPC  = GDN_SL_LPC;     // 8
    constexpr int CPB  = (TPB / LPC) * C;
    constexpr int CTAS = S_v / CPB;      // 1, 2 or 4
    constexpr int RPL  = S_v / LPC;      // 16 (S_v=128) or 8 (S_v=64)
    constexpr int NCH  = RPL / 4;        // 4 or 2
    constexpr int CH   = SINGLE ? 1 : GDN_SL_CH;      // 8
    constexpr int WARP = ggml_cuda_get_physical_warp_size();
    constexpr int NW   = TPB / WARP;     // 4 on gfx90a (wave64)
    constexpr int WPG  = S_v / WARP;     // 2 (S_v=128) or 1 (S_v=64) on gfx90a

    static_assert(S_v == 128 || S_v == 64, "S_v must be 64 or 128");
    static_assert(CTAS == 1 || CTAS == 2 || CTAS == 4, "CTAS must be 1, 2 or 4");
    static_assert(RPL % 4 == 0, "S_v must be a multiple of 4 * LPC");

    // Staging is per sequence (blockIdx.y): CH-wide tiles and TMAX-wide gates, independent of B*T.
    __shared__ float q_s[CH][S_v];
    __shared__ float k_s[CH][S_v];
    __shared__ float v_s[CH][CPB];
    __shared__ float o_s[CH][CPB];
    __shared__ float kq_s[CH];
    __shared__ float eg_s[SINGLE ? 1 : GDN_SUBLAYER_TMAX];
    __shared__ float b_s[SINGLE ? 1 : GDN_SUBLAYER_TMAX];
    __shared__ float red_s[CH][NW];
    __shared__ int   s_flag;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const uint32_t bidz     = blockIdx.z;
    const int      tid      = threadIdx.x;
    const int      lane     = tid % LPC;
    const int      cl       = tid / LPC;
    const int      wv       = tid / WARP;
    const int      wl       = tid % WARP;
    const int      col0     = (int) bidz * CPB;
    const int      col      = col0 + cl * C;
    const uint32_t hk       = fastmodulo(h_idx, p.hk_magic);
    // WAVE11B: identical arithmetic and CTA mapping; only specialize the token extent.
    const int      n_tokens = SINGLE ? 1 : p.n_tokens;

    const float * qkv_seq = p.qkv + (int64_t) sequence * p.qkv_s2;
    const int64_t conv_row = p.conv_idx ? (int64_t) p.conv_idx[sequence] : (int64_t) sequence;
    const float * st_seq  = p.conv_st + conv_row * p.st_s2;

    constexpr bool EARLY_S = SINGLE && HOIST;
    const state_t * curr_state;
    state_t       * state_out;
    float s[C * RPL];
    // Phase 1 state-pointer setup + S register load (at kernel entry when EARLY_S, else at Phase 1). A macro, not a
    // lambda: a by-reference capture of p makes the compiler emit flat_load (also counted by lgkmcnt) instead of
    // global_load for S.
#define GDN_SL_LOAD_STATE()                                                                                         \
    {                                                                                                               \
        const int64_t state_row  = p.state_idx ? (int64_t) p.state_idx[sequence] : (int64_t) sequence;            \
        const int64_t state_in_head  = state_row * p.state_in_s3 + (int64_t) h_idx * S_v * S_v;                    \
        /* Indexed reads do not change the contiguous sequence-indexed destination. */                             \
        const int64_t state_dst_head = ((int64_t) sequence * p.H_v + h_idx) * S_v * S_v;                           \
        curr_state = p.state_in  + state_in_head  + (int64_t) col * S_v;                                           \
        state_out  = p.state_dst + state_dst_head + (int64_t) col * S_v;                                           \
        _Pragma("unroll")                                                                                           \
        for (int cc = 0; cc < C; ++cc) {                                                                            \
            _Pragma("unroll")                                                                                       \
            for (int c = 0; c < NCH; ++c) {                                                                         \
                gdn_sl_ld4(curr_state + cc * S_v + c * 4 * LPC + 4 * lane, s + cc * RPL + 4 * c);                  \
            }                                                                                                       \
        }                                                                                                           \
    }
    if constexpr (EARLY_S) {
        GDN_SL_LOAD_STATE();
    }

    // -------------------------------------------------------------------------
    // Phase 0.0: Per-token gate (exp(softplus(alpha + dt) * a)) & beta (sigmoid)
    // -------------------------------------------------------------------------
    if (tid < n_tokens) {
        const int64_t ai = h_idx + (int64_t) tid * p.alpha_s1 + (int64_t) sequence * p.alpha_s2;
        const int64_t bi = (int64_t) h_idx * p.beta_s1 + (int64_t) tid * p.beta_s2 + (int64_t) sequence * p.beta_s3;
        const float   al = p.alpha[ai];
        const float   dtv = p.dt[h_idx];
        const float   av  = p.a[h_idx];
        const float   s_a = p.dt_first ? (dtv + al) : (al + dtv);
        const float   sp  = gdn_sl_softplus(s_a);
        const float   g   = p.a_first ? __fmul_rn(av, sp) : __fmul_rn(sp, av);
        eg_s[tid] = expf(g);
        b_s[tid]  = gdn_sl_sigmoid(p.beta[bi]);
    }

    const int nc0 = n_tokens < CH ? n_tokens : CH;

    // -------------------------------------------------------------------------
    // Phase 0.1: V conv1d + SiLU for chunk 0 + disjoint V conv-state shift writeback
    // (V channels col0..col0+CPB-1 are disjoint across all WGs -> zero atomics!)
    // -------------------------------------------------------------------------
    if (tid < CPB) {
        const int64_t ch_v = p.v_off + (int64_t) h_idx * S_v + col0 + tid;
        const float * hp   = st_seq + ch_v * p.st_s1;
        const float * wp   = p.conv_w + ch_v * p.w_s1;
        const float   hi0  = hp[0], hi1 = hp[1], hi2 = hp[2];
        const float   w0   = wp[0], w1  = wp[1], w2  = wp[2], w3 = wp[3];
        const float * qch  = qkv_seq + ch_v * p.qkv_s1;

        float x0 = hi0, x1 = hi1, x2 = hi2;
        for (int tt = 0; tt < nc0; ++tt) {
            const float x3 = qch[(int64_t) tt * p.qkv_s0];
            float sumf = __fmul_rn(x0, w0);
            sumf = __fmaf_rn(x1, w1, sumf);
            sumf = __fmaf_rn(x2, w2, sumf);
            sumf = __fmaf_rn(x3, w3, sumf);
            v_s[tt][tid] = gdn_sl_silu(sumf);
            x0 = x1; x1 = x2; x2 = x3;
        }

        for (int k = 0; k < p.K_conv; ++k) {
            const int sidx = p.conv_sidx[k];
            float * cd = p.conv_dst[k] + (int64_t) sequence * p.conv_dst_s1[k] + ch_v * 3;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int idx = sidx + j;
                float val;
                if (idx == 0)      val = hi0;
                else if (idx == 1) val = hi1;
                else if (idx == 2) val = hi2;
                else               val = qch[(int64_t) (idx - 3) * p.qkv_s0];
                cd[j] = val;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 0.2: Shared Q & K conv1d + SiLU + L2-norm for chunk 0
    //            + self-resetting atomicInc last-reader Q/K conv-state shift
    // -------------------------------------------------------------------------
    {
        float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f;
        int64_t ch_qk = 0;
        const bool active_qk = (tid < 2 * S_v);
        const int  is_k      = tid / S_v;
        const int  ch_local  = tid % S_v;

        if (active_qk) {
            ch_qk = (is_k ? p.k_off : p.q_off) + (int64_t) hk * S_v + ch_local;
            const float * hp  = st_seq + ch_qk * p.st_s1;
            const float * wp  = p.conv_w + ch_qk * p.w_s1;
            hi0 = hp[0]; hi1 = hp[1]; hi2 = hp[2];
            const float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
            const float * qch = qkv_seq + ch_qk * p.qkv_s1;

            float x0 = hi0, x1 = hi1, x2 = hi2;
            for (int tt = 0; tt < nc0; ++tt) {
                const float x3 = qch[(int64_t) tt * p.qkv_s0];
                float sumf = __fmul_rn(x0, w0);
                sumf = __fmaf_rn(x1, w1, sumf);
                sumf = __fmaf_rn(x2, w2, sumf);
                sumf = __fmaf_rn(x3, w3, sumf);
                const float y = gdn_sl_silu(sumf);
                if constexpr (WPG == 1) {
                    const float ss   = warp_reduce_sum<WARP>(__fmul_rn(y, y));
                    const float eps  = is_k ? p.eps_k : p.eps_q;
                    const float norm = __fmul_rn(rsqrtf(fmaxf(ss, __fmul_rn(eps, eps))), y);
                    if (is_k) k_s[tt][ch_local] = norm;
                    else      q_s[tt][ch_local] = norm;
                } else {
                    if (is_k) k_s[tt][ch_local] = y;
                    else      q_s[tt][ch_local] = y;
                    const float ws = warp_reduce_sum<WARP, true>(__fmul_rn(y, y));
                    if (wl == 0) {
                        red_s[tt][wv] = ws;
                    }
                }
                x0 = x1; x1 = x2; x2 = x3;
            }
        }

        // All threads have retired their conv_st reads and published q_s/k_s/red_s.
        // Emit per-wave release fence BEFORE __syncthreads() so ALL 4 waves drain vmcnt(0) prior to tid==0 atomicInc.
        if (p.K_conv > 0 && p.G_ctas > 1u) {
            gdn_sl_fence_release();
        }
        __syncthreads();

        if (tid == 0) {
            if (p.K_conv > 0) {
                if (p.G_ctas > 1u) {
                    const uint32_t tk = atomicInc(p.conv_counts + (int64_t) sequence * p.H_k + hk, p.G_ctas - 1u);
                    s_flag = (tk == p.G_ctas - 1u) ? 1 : 0;
                } else {
                    s_flag = 1;
                }
            } else {
                s_flag = 0;
            }
        }

        if constexpr (WPG > 1) {
            if (active_qk) {
                const int   wbase = is_k ? WPG : 0;
                const float eps   = is_k ? p.eps_k : p.eps_q;
                const float eps2  = __fmul_rn(eps, eps);
                for (int tt = 0; tt < nc0; ++tt) {
                    float ss = 0.0f;
#pragma unroll
                    for (int wi = 0; wi < WPG; ++wi) {
                        ss += red_s[tt][wbase + wi];
                    }
                    const float rsc = rsqrtf(fmaxf(ss, eps2));
                    if (is_k) k_s[tt][ch_local] = __fmul_rn(rsc, k_s[tt][ch_local]);
                    else      q_s[tt][ch_local] = __fmul_rn(rsc, q_s[tt][ch_local]);
                }
            }
        }

        __syncthreads();

        if (s_flag && active_qk) {
            gdn_sl_fence_acquire();
            const float * qch = qkv_seq + ch_qk * p.qkv_s1;
            for (int k = 0; k < p.K_conv; ++k) {
                const int sidx = p.conv_sidx[k];
                float * cd = p.conv_dst[k] + (int64_t) sequence * p.conv_dst_s1[k] + ch_qk * 3;
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int idx = sidx + j;
                    float val;
                    if (idx == 0)      val = hi0;
                    else if (idx == 1) val = hi1;
                    else if (idx == 2) val = hi2;
                    else               val = qch[(int64_t) (idx - 3) * p.qkv_s0];
                    cd[j] = val;
                }
            }
        }
    }

    // Phase 0.3: k_t . q_t for chunk 0 (one wave per token)
    for (int tt = wv; tt < nc0; tt += NW) {
        float a = 0.0f;
        for (int i = wl; i < S_v; i += WARP) {
            a = __fmaf_rn(k_s[tt][i], q_s[tt][i], a);
        }
        a = warp_reduce_sum<WARP, true>(a);
        if (wl == 0) {
            kq_s[tt] = a;
        }
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Phase 1: Load recurrent state S into registers & run chunked recurrence
    // -------------------------------------------------------------------------
    if constexpr (!EARLY_S) {
        GDN_SL_LOAD_STATE();
    }
#undef GDN_SL_LOAD_STATE

    for (int t0 = 0; t0 < n_tokens; t0 += CH) {
        const int nc = (n_tokens - t0) < CH ? (n_tokens - t0) : CH;

        // Re-stage q_s, k_s, v_s, kq_s for chunks t0 >= CH (t0 >= 8 >= 3 -> 100% from qkv, zero conv_st!)
        if (t0 > 0) {
            __syncthreads();

            if (tid < CPB) {
                const int64_t ch_v = p.v_off + (int64_t) h_idx * S_v + col0 + tid;
                const float * wp   = p.conv_w + ch_v * p.w_s1;
                const float   w0   = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
                const float * qch  = qkv_seq + ch_v * p.qkv_s1;
                float x0 = qch[(int64_t) (t0 - 3) * p.qkv_s0];
                float x1 = qch[(int64_t) (t0 - 2) * p.qkv_s0];
                float x2 = qch[(int64_t) (t0 - 1) * p.qkv_s0];
                for (int tt = 0; tt < nc; ++tt) {
                    const float x3 = qch[(int64_t) (t0 + tt) * p.qkv_s0];
                    float sumf = __fmul_rn(x0, w0);
                    sumf = __fmaf_rn(x1, w1, sumf);
                    sumf = __fmaf_rn(x2, w2, sumf);
                    sumf = __fmaf_rn(x3, w3, sumf);
                    v_s[tt][tid] = gdn_sl_silu(sumf);
                    x0 = x1; x1 = x2; x2 = x3;
                }
            }

            if (tid < 2 * S_v) {
                const int     is_k     = tid / S_v;
                const int     ch_local = tid % S_v;
                const int64_t ch_qk    = (is_k ? p.k_off : p.q_off) + (int64_t) hk * S_v + ch_local;
                const float * wp       = p.conv_w + ch_qk * p.w_s1;
                const float   w0       = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
                const float * qch      = qkv_seq + ch_qk * p.qkv_s1;
                float x0 = qch[(int64_t) (t0 - 3) * p.qkv_s0];
                float x1 = qch[(int64_t) (t0 - 2) * p.qkv_s0];
                float x2 = qch[(int64_t) (t0 - 1) * p.qkv_s0];
                for (int tt = 0; tt < nc; ++tt) {
                    const float x3 = qch[(int64_t) (t0 + tt) * p.qkv_s0];
                    float sumf = __fmul_rn(x0, w0);
                    sumf = __fmaf_rn(x1, w1, sumf);
                    sumf = __fmaf_rn(x2, w2, sumf);
                    sumf = __fmaf_rn(x3, w3, sumf);
                    const float y = gdn_sl_silu(sumf);
                    if constexpr (WPG == 1) {
                        const float ss   = warp_reduce_sum<WARP>(__fmul_rn(y, y));
                        const float eps  = is_k ? p.eps_k : p.eps_q;
                        const float norm = __fmul_rn(rsqrtf(fmaxf(ss, __fmul_rn(eps, eps))), y);
                        if (is_k) k_s[tt][ch_local] = norm;
                        else      q_s[tt][ch_local] = norm;
                    } else {
                        if (is_k) k_s[tt][ch_local] = y;
                        else      q_s[tt][ch_local] = y;
                        const float ws = warp_reduce_sum<WARP, true>(__fmul_rn(y, y));
                        if (wl == 0) {
                            red_s[tt][wv] = ws;
                        }
                    }
                    x0 = x1; x1 = x2; x2 = x3;
                }
            }

            __syncthreads();

            if constexpr (WPG > 1) {
                if (tid < 2 * S_v) {
                    const int   is_k     = tid / S_v;
                    const int   ch_local = tid % S_v;
                    const int   wbase    = is_k ? WPG : 0;
                    const float eps      = is_k ? p.eps_k : p.eps_q;
                    const float eps2     = __fmul_rn(eps, eps);
                    for (int tt = 0; tt < nc; ++tt) {
                        float ss = 0.0f;
#pragma unroll
                        for (int wi = 0; wi < WPG; ++wi) {
                            ss += red_s[tt][wbase + wi];
                        }
                        const float rsc = rsqrtf(fmaxf(ss, eps2));
                        if (is_k) k_s[tt][ch_local] = __fmul_rn(rsc, k_s[tt][ch_local]);
                        else      q_s[tt][ch_local] = __fmul_rn(rsc, q_s[tt][ch_local]);
                    }
                }
                __syncthreads();
            }

            for (int tt = wv; tt < nc; tt += NW) {
                float a = 0.0f;
                for (int i = wl; i < S_v; i += WARP) {
                    a = __fmaf_rn(k_s[tt][i], q_s[tt][i], a);
                }
                a = warp_reduce_sum<WARP, true>(a);
                if (wl == 0) {
                    kq_s[tt] = a;
                }
            }
            __syncthreads();
        }

        // Core GDN recurrence: single-pass S^T k + S^T q with strict __fmul_rn / __fmaf_rn
        for (int tt = 0; tt < nc; ++tt) {
            const int t = t0 + tt;
            float kr[RPL];
            float2 acc[C];
#pragma unroll
            for (int cc = 0; cc < C; ++cc) {
                acc[cc] = make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
                const float4 k4 = *(const float4 *) &k_s[tt][c * 4 * LPC + 4 * lane];
                const float4 q4 = *(const float4 *) &q_s[tt][c * 4 * LPC + 4 * lane];
                kr[4 * c + 0] = k4.x; kr[4 * c + 1] = k4.y; kr[4 * c + 2] = k4.z; kr[4 * c + 3] = k4.w;
#pragma unroll
                for (int cc = 0; cc < C; ++cc) {
                    const float * sc = s + cc * RPL + 4 * c;
                    acc[cc].x = __fmaf_rn(sc[0], k4.x, acc[cc].x); acc[cc].y = __fmaf_rn(sc[0], q4.x, acc[cc].y);
                    acc[cc].x = __fmaf_rn(sc[1], k4.y, acc[cc].x); acc[cc].y = __fmaf_rn(sc[1], q4.y, acc[cc].y);
                    acc[cc].x = __fmaf_rn(sc[2], k4.z, acc[cc].x); acc[cc].y = __fmaf_rn(sc[2], q4.z, acc[cc].y);
                    acc[cc].x = __fmaf_rn(sc[3], k4.w, acc[cc].x); acc[cc].y = __fmaf_rn(sc[3], q4.w, acc[cc].y);
                }
            }
#pragma unroll
            for (int cc = 0; cc < C; ++cc) {
                acc[cc] = gdn_sl_sum8x2(acc[cc]);
            }

            const float g_val = eg_s[t];
            const float b_val = b_s[t];
            const float kq_v  = kq_s[tt];
            const int   slot  = n_tokens - 1 - t;
#pragma unroll
            for (int cc = 0; cc < C; ++cc) {
                const float delta = __fmul_rn(v_s[tt][cl * C + cc] - __fmul_rn(g_val, acc[cc].x), b_val);
                if (lane == 0) {
                    const float o_val = __fmul_rn(__fmaf_rn(delta, kq_v, __fmul_rn(g_val, acc[cc].y)), p.scale);
                    o_s[tt][cl * C + cc] = gdn_sl_load(gdn_sl_store<state_t>(o_val));
                }
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    s[cc * RPL + r] = __fmaf_rn(delta, kr[r], __fmul_rn(g_val, s[cc * RPL + r]));
                }
                if constexpr (keep_rs_t) {
                    if (slot < p.K_state) {
                        state_t * snap = state_out + (int64_t) slot * p.state_slot_stride + cc * S_v;
#pragma unroll
                        for (int c = 0; c < NCH; ++c) {
                            if (slot == 0) {
                                gdn_sl_st4<state_t, false>(snap + c * 4 * LPC + 4 * lane, s + cc * RPL + 4 * c);
                            } else {
                                gdn_sl_st4<state_t, NT>(snap + c * 4 * LPC + 4 * lane, s + cc * RPL + 4 * c);
                            }
                        }
                    }
                }
            }
        }

        // Chunk Epilogue: Post-GDN Gated RMSNorm (in-LDS for CTAS=1, glc partial push for CTAS=2)
        __syncthreads();

        if constexpr (CTAS == 1) {
            constexpr int NGRP = TPB / S_v; // 2 (S_v=128) or 4 (S_v=64)
            const int grp  = tid / S_v;
            const int cidx = tid % S_v;
            if constexpr (WPG == 1) {
                // Entire S_v fits in one wave (S_v=64 on gfx90a): zero extra barrier!
                const float w_c = p.norm_w[cidx];
                for (int tt = grp; tt < nc; tt += NGRP) {
                    const float ov    = o_s[tt][cidx];
                    const float ss    = warp_reduce_sum<WARP>(__fmul_rn(ov, ov));
                    const float rsc   = rsqrtf(ss / (float) S_v + p.eps_rms);
                    const int64_t row = ((int64_t) sequence * n_tokens + (t0 + tt)) * p.H_v + h_idx;
                    const float zc    = p.z_in[(int64_t) sequence * p.z_s3 + (int64_t) (t0 + tt) * p.z_s2 +
                                                  (int64_t) h_idx * p.z_s1 + cidx];
                    const float nv    = __fmul_rn(__fmul_rn(rsc, ov), w_c);
                    const float yv    = __fmul_rn(p.z_sigmoid ? gdn_sl_sigmoid(zc) : gdn_sl_silu(zc), nv);
                    p.dst[row * S_v + cidx] = yv;
                    if (p.preq_aq != nullptr) {
                        gdn_sl_preq_emit(p, yv, row * S_v + cidx);
                    }
                }
            } else {
                const int wlocal = wv % WPG;
                for (int tt = grp; tt < nc; tt += NGRP) {
                    const float ov = o_s[tt][cidx];
                    const float ws = warp_reduce_sum<WARP, true>(__fmul_rn(ov, ov));
                    if (wl == 0) {
                        red_s[tt][wlocal] = ws;
                    }
                }
                __syncthreads();
                const float w_c = p.norm_w[cidx];
                for (int tt = grp; tt < nc; tt += NGRP) {
                    float ss = 0.0f;
#pragma unroll
                    for (int wi = 0; wi < WPG; ++wi) {
                        ss += red_s[tt][wi];
                    }
                    const float rsc   = rsqrtf(ss / (float) S_v + p.eps_rms);
                    const float ov    = o_s[tt][cidx];
                    const int64_t row = ((int64_t) sequence * n_tokens + (t0 + tt)) * p.H_v + h_idx;
                    const float zc    = p.z_in[(int64_t) sequence * p.z_s3 + (int64_t) (t0 + tt) * p.z_s2 +
                                                  (int64_t) h_idx * p.z_s1 + cidx];
                    const float nv    = __fmul_rn(__fmul_rn(rsc, ov), w_c);
                    const float yv    = __fmul_rn(p.z_sigmoid ? gdn_sl_sigmoid(zc) : gdn_sl_silu(zc), nv);
                    p.dst[row * S_v + cidx] = yv;
                    if (p.preq_aq != nullptr) {
                        gdn_sl_preq_emit(p, yv, row * S_v + cidx);
                    }
                }
            }
        } else if constexpr (CTAS == 4) {
            if (tid < CPB) {
                for (int tt = 0; tt < nc; ++tt) {
                    const int64_t row = ((int64_t) sequence * n_tokens + (t0 + tt)) * p.H_v + h_idx;
                    gdn_sl_agent_store_f32(&p.dst[row * S_v + col0 + tid], o_s[tt][tid]);
                }
            }
        } else {
            // CTAS == 2 (S_v == 128, CPB == 64): write 64-col raw outputs & ss_half via agent-scope glc stores
            static_assert(CPB == 64, "CTAS == 2 expects CPB == 64");
            constexpr int HGRP = TPB / CPB; // 4
            const int hgrp = tid / CPB;
            const int hcol = tid % CPB;
            for (int tt = hgrp; tt < nc; tt += HGRP) {
                const float ov    = o_s[tt][hcol];
                const int64_t row = ((int64_t) sequence * n_tokens + (t0 + tt)) * p.H_v + h_idx;
                gdn_sl_agent_store_f32(&p.dst[row * S_v + col0 + hcol], ov);
                if constexpr (WARP == 64) {
                    const float ss_h = warp_reduce_sum<64, true>(__fmul_rn(ov, ov));
                    if (hcol == 0) {
                        const int64_t ssi = (((int64_t) sequence * p.H_v + h_idx) * 2 + bidz) * GDN_SUBLAYER_TMAX + (t0 + tt);
                        gdn_sl_agent_store_f32(&p.rms_ss[ssi], ss_h);
                    }
                } else {
                    const float ws = warp_reduce_sum<WARP, true>(__fmul_rn(ov, ov));
                    if (wl == 0) {
                        red_s[tt][wv & 1] = ws;
                    }
                }
            }
            if constexpr (WARP != 64) {
                __syncthreads();
                if (tid < nc) {
                    const float ss_h = red_s[tid][0] + red_s[tid][1];
                    const int64_t ssi = (((int64_t) sequence * p.H_v + h_idx) * 2 + bidz) * GDN_SUBLAYER_TMAX + (t0 + tid);
                    gdn_sl_agent_store_f32(&p.rms_ss[ssi], ss_h);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: Store final state (K == 1) + CTAS == 2 deterministic RMSNorm finalize
    // -------------------------------------------------------------------------
    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int cc = 0; cc < C; ++cc) {
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
                gdn_sl_st4<state_t, false>(state_out + cc * S_v + c * 4 * LPC + 4 * lane, s + cc * RPL + 4 * c);
            }
        }
    }

    if constexpr (CTAS == 4) {
        gdn_sl_fence_release();
        __syncthreads();
        if (tid == 0) {
            const uint32_t tk = atomicInc(p.rms_counts + (int64_t) sequence * p.H_v + h_idx, CTAS - 1u);
            s_flag = (tk == CTAS - 1u) ? 1 : 0;
        }
        __syncthreads();
        if (s_flag) {
            gdn_sl_fence_acquire();
            constexpr int NGRP = TPB / S_v;
            const int grp = tid / S_v;
            const int cidx = tid % S_v;
            const float w_c = p.norm_w[cidx];
            for (int t0 = 0; t0 < n_tokens; t0 += CH) {
                const int nc = (n_tokens - t0) < CH ? (n_tokens - t0) : CH;
                for (int tt = grp; tt < nc; tt += NGRP) {
                    const int64_t row = ((int64_t) sequence * n_tokens + t0 + tt) * p.H_v + h_idx;
                    const float ov = gdn_sl_agent_load_f32(&p.dst[row * S_v + cidx]);
                    // Preserve the two 64-lane trees used by CTAS == 2.
                    const float ws = warp_reduce_sum<WARP, true>(__fmul_rn(ov, ov));
                    if (wl == 0) {
                        red_s[tt][wv % WPG] = ws;
                    }
                }
                __syncthreads();
                for (int tt = grp; tt < nc; tt += NGRP) {
                    const float rsc = rsqrtf((red_s[tt][0] + red_s[tt][1]) / (float) S_v + p.eps_rms);
                    const int64_t row = ((int64_t) sequence * n_tokens + t0 + tt) * p.H_v + h_idx;
                    const float ov = gdn_sl_agent_load_f32(&p.dst[row * S_v + cidx]);
                    const float zc = p.z_in[(int64_t) sequence * p.z_s3 + (int64_t) (t0 + tt) * p.z_s2 +
                                           (int64_t) h_idx * p.z_s1 + cidx];
                    const float nv = __fmul_rn(__fmul_rn(rsc, ov), w_c);
                    const float yv = __fmul_rn(p.z_sigmoid ? gdn_sl_sigmoid(zc) : gdn_sl_silu(zc), nv);
                    p.dst[row * S_v + cidx] = yv;
                    if (p.preq_aq != nullptr) {
                        gdn_sl_preq_emit(p, yv, row * S_v + cidx);
                    }
                }
                if (t0 + CH < n_tokens) {
                    __syncthreads();
                }
            }
        }
    }

    if constexpr (CTAS == 2) {
        // Emit per-wave release fence BEFORE __syncthreads() so ALL 4 waves drain their agent-scope
        // stores (p.dst + p.rms_ss) to L2 (s_waitcnt vmcnt(0)) before tid==0 signals atomicInc!
        gdn_sl_fence_release();
        __syncthreads();
        if (tid == 0) {
            const uint32_t tk = atomicInc(p.rms_counts + (int64_t) sequence * p.H_v + h_idx, 1u);
            s_flag = (tk == 1u) ? 1 : 0;
        }
        __syncthreads();

        if (s_flag) {
            gdn_sl_fence_acquire();
            constexpr int NGRP = TPB / S_v; // 2 groups of 128 cols
            const int grp  = tid / S_v;
            const int cidx = tid % S_v;
            const float w_c = p.norm_w[cidx];
            const int64_t ss_base = ((int64_t) sequence * p.H_v + h_idx) * 2 * GDN_SUBLAYER_TMAX;

            for (int t = grp; t < n_tokens; t += NGRP) {
                // Fixed deterministic order: ss0 + ss1 (never atomicAdd float)
                const float ss0   = gdn_sl_agent_load_f32(&p.rms_ss[ss_base + t]);
                const float ss1   = gdn_sl_agent_load_f32(&p.rms_ss[ss_base + GDN_SUBLAYER_TMAX + t]);
                const float rsc   = rsqrtf((ss0 + ss1) / (float) S_v + p.eps_rms);
                const int64_t row = ((int64_t) sequence * n_tokens + t) * p.H_v + h_idx;
                const float ov    = gdn_sl_agent_load_f32(&p.dst[row * S_v + cidx]);
                const float zc    = p.z_in[(int64_t) sequence * p.z_s3 + (int64_t) t * p.z_s2 +
                                              (int64_t) h_idx * p.z_s1 + cidx];
                const float nv    = __fmul_rn(__fmul_rn(rsc, ov), w_c);
                const float yv    = __fmul_rn(p.z_sigmoid ? gdn_sl_sigmoid(zc) : gdn_sl_silu(zc), nv);
                p.dst[row * S_v + cidx] = yv;
                if (p.preq_aq != nullptr) {
                    gdn_sl_preq_emit(p, yv, row * S_v + cidx);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Host preparation, planning & launch
// -----------------------------------------------------------------------------

void ggml_cuda_gdn_sublayer_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (!ggml_cuda_gdn_sublayer_enabled() || cgraph == nullptr) {
        return;
    }

    size_t need_conv = 4096;
    size_t need_rms  = 4096;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (!n || n->op != GGML_OP_GATED_DELTA_NET || !n->src[0] || !n->src[2]) {
            continue;
        }
        const size_t H_k = (size_t) n->src[0]->ne[1];
        const size_t H_v = (size_t) n->src[2]->ne[1];
        const size_t B   = (size_t) n->src[2]->ne[3];
        if (B * H_k > need_conv) need_conv = B * H_k;
        if (B * H_v > need_rms)  need_rms  = B * H_v;
    }

    const size_t need_ss = need_rms * 2u * GDN_SUBLAYER_TMAX;

    if (need_conv > ctx.gdn_sublayer_conv_counts_cap) {
        if (ctx.gdn_sublayer_conv_counts != nullptr) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(ctx.gdn_sublayer_conv_counts));
            ctx.gdn_sublayer_conv_counts     = nullptr;
            ctx.gdn_sublayer_conv_counts_cap = 0;
        }
        const size_t cap = std::max<size_t>(need_conv, 4096u);
        CUDA_CHECK(cudaMalloc(&ctx.gdn_sublayer_conv_counts, cap * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(ctx.gdn_sublayer_conv_counts, 0, cap * sizeof(uint32_t)));
        ctx.gdn_sublayer_conv_counts_cap = cap;
    }

    if (need_rms > ctx.gdn_sublayer_rms_counts_cap) {
        if (ctx.gdn_sublayer_rms_counts != nullptr) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(ctx.gdn_sublayer_rms_counts));
            ctx.gdn_sublayer_rms_counts     = nullptr;
            ctx.gdn_sublayer_rms_counts_cap = 0;
        }
        const size_t cap = std::max<size_t>(need_rms, 4096u);
        CUDA_CHECK(cudaMalloc(&ctx.gdn_sublayer_rms_counts, cap * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(ctx.gdn_sublayer_rms_counts, 0, cap * sizeof(uint32_t)));
        ctx.gdn_sublayer_rms_counts_cap = cap;
    }

    if (need_ss > ctx.gdn_sublayer_rms_ss_cap) {
        if (ctx.gdn_sublayer_rms_ss != nullptr) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(ctx.gdn_sublayer_rms_ss));
            ctx.gdn_sublayer_rms_ss     = nullptr;
            ctx.gdn_sublayer_rms_ss_cap = 0;
        }
        const size_t cap = std::max<size_t>(need_ss, 4096u * 2u * GDN_SUBLAYER_TMAX);
        CUDA_CHECK(cudaMalloc(&ctx.gdn_sublayer_rms_ss, cap * sizeof(float)));
        ctx.gdn_sublayer_rms_ss_cap = cap;
    }
}

void ggml_cuda_gdn_sublayer_build_plan(const ggml_cgraph * cgraph, ggml_cuda_gdn_sublayer_plan & plan, bool check_addresses) {
    plan.skip.clear();
    plan.anchors.clear();
    plan.n_unsafe  = 0;
    plan.last_fail = 0;
    if (!ggml_cuda_gdn_sublayer_enabled()) {
        return;
    }
    ggml_gdn_sublayer_plan_build(cgraph, plan, check_addresses);
    if (check_addresses && plan.n_unsafe > 0) {
        const char * dbg = getenv("GGML_HIP_GDN_SUBLAYER_DEBUG");
        if ((dbg != nullptr && dbg[0] == '1') || g_gdn_sublayer_unsafe_logged.fetch_add(1) == 0) {
            fprintf(stderr,
                "[GGML_HIP_GDN_SUBLAYER] C7R buffer-lifetime guard kept %d sub-layer(s) unfused (last_fail=%d)\n",
                plan.n_unsafe, plan.last_fail);
        }
    }
}

template <typename state_t>
static void gdn_sublayer_launch_typed(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_sublayer_anchor & an, int ctas) {
    gdn_sublayer_params<state_t> p{};
    p.conv_st           = (const float *) an.conv_st->data;
    p.conv_idx          = an.conv_idx ? (const int32_t *) an.conv_idx->data : nullptr;
    p.st_s1             = an.conv_idx ? (int64_t) (GDN_SUBLAYER_DCONV - 1) : (int64_t) (an.conv_st->nb[1] / sizeof(float));
    p.st_s2             = an.conv_idx ? (int64_t) (an.conv_st->nb[1] / sizeof(float)) : (int64_t) (an.conv_st->nb[2] / sizeof(float));
    p.qkv               = (const float *) an.qkv_t->data;
    p.qkv_s0            = (int64_t) (an.qkv_t->nb[0] / sizeof(float));
    p.qkv_s1            = (int64_t) (an.qkv_t->nb[1] / sizeof(float));
    p.qkv_s2            = (int64_t) (an.qkv_t->nb[2] / sizeof(float));
    p.conv_w            = (const float *) an.conv_w->data;
    p.w_s1              = (int64_t) (an.conv_w->nb[1] / sizeof(float));
    p.alpha             = (const float *) an.alpha->data;
    p.alpha_s1          = an.H_v;
    p.alpha_s2          = an.H_v * an.T;
    p.dt                = (const float *) an.dt->data;
    p.a                 = (const float *) an.a->data;
    p.beta              = (const float *) an.beta->data;
    p.beta_s1           = 1;
    p.beta_s2           = an.H_v;
    p.beta_s3           = an.H_v * an.T;
    if (an.z_sigmoid) {
        p.alpha_s1 = an.alpha->nb[1] / sizeof(float);
        p.alpha_s2 = an.alpha->nb[2] / sizeof(float);
        p.beta_s1  = an.beta->nb[1] / sizeof(float);
        p.beta_s2  = an.beta->nb[2] / sizeof(float);
        p.beta_s3  = an.beta->nb[3] / sizeof(float);
    }
    p.state_in          = (const state_t *) an.state_in->data;
    p.state_idx         = an.state_idx ? (const int32_t *) an.state_idx->data : nullptr;
    p.state_in_s3       = an.state_idx ? (int64_t) (an.state_in->nb[1] / sizeof(state_t))
                                       : (int64_t) (an.H_v * an.S_v * an.S_v);
    p.state_dst         = (state_t *) ((char *) an.state_dst->data + an.state_dst_off);
    p.state_slot_stride = an.state_slot_stride;
    p.norm_w            = (const float *) an.norm_w->data;
    p.z_in              = (const float *) an.z_in->data;
    p.z_s1              = (int64_t) (an.z_in->nb[1] / sizeof(float));
    p.z_s2              = an.z_in->nb[2] / sizeof(float);
    p.z_s3              = an.z_in->nb[3] / sizeof(float);
    p.dst               = (float *) an.dst->data;

    p.conv_counts       = ctx.gdn_sublayer_conv_counts;
    p.rms_counts        = ctx.gdn_sublayer_rms_counts;
    p.rms_ss            = ctx.gdn_sublayer_rms_ss;

    p.H_k               = an.H_k;
    p.H_v               = an.H_v;
    p.q_off             = an.q_off;
    p.k_off             = an.k_off;
    p.v_off             = an.v_off;
    p.hk_magic          = init_fastdiv_values(an.H_k);
    p.scale             = 1.0f / sqrtf((float) an.S_v);
    p.eps_q             = an.eps_q;
    p.eps_k             = an.eps_k;
    p.eps_rms           = an.eps_rms;
    p.n_tokens          = (int) an.T;
    p.K_state           = an.K_state;
    p.K_conv            = an.K_conv;
    p.G_ctas            = (uint32_t) ((an.H_v / an.H_k) * (int64_t) ctas);
    p.dt_first          = an.dt_first ? 1 : 0;
    p.a_first           = an.a_first ? 1 : 0;
    p.z_sigmoid         = an.z_sigmoid ? 1 : 0;

    for (int k = 0; k < an.K_conv; ++k) {
        p.conv_sidx[k]   = an.conv_sidx[k];
        p.conv_dst[k]    = (float *) an.conv_dst[k]->data;
        p.conv_dst_s1[k] = an.conv_dst_s1[k];
    }

    // WAVE 7C-R3: the dispatcher invalidated the preq cache before this anchor; a successful claim publishes dst
    // (S_v * H_v floats, T == B == 1) as the cache source for the following out-proj (ensure() cache hit).
    p.preq_aq = nullptr;
    p.preq_ad = nullptr;
    if (gdn_sl_outproj_preq_on() && an.T == 1 && an.B == 1 && ((an.S_v * an.H_v) & 1023) == 0) {
        int32_t * aq = nullptr;
        float *   ad = nullptr;
        if (ggml_cuda_q8_m1_preq_claim(ctx, an.dst->data, (int) ((an.S_v * an.H_v) / 32), &aq, &ad)) {
            p.preq_aq = aq;
            p.preq_ad = ad;
        }
    }

    const dim3 grid((unsigned) an.H_v, (unsigned) an.B, (unsigned) ctas);
    const dim3 block(GDN_SL_THREADS, 1, 1);
    cudaStream_t stream = ctx.stream();
    const bool keep_rs = an.K_state > 1;

    static const bool wave11b = [] {
        const char * e = getenv("GGML_HIP_GDN_WAVE11B");
        return e == nullptr || atoi(e) != 0;
    }();
    const bool single = wave11b && an.T == 1;
    // WAVE 15C: hoist the S register loads to kernel entry in the T == 1 kernel (bit-identical; load order only).
    static const bool hoist = [] {
        const char * e = getenv("GGML_HIP_GDN_HOIST_W15C");
        return e == nullptr || atoi(e) != 0;
    }();

    if (an.S_v == 128) {
        if (ctas == 4) {
            if (keep_rs) {
                if (single) {
                    if (hoist) {
                        gdn_sublayer_cuda<128, true, state_t, 1, true, true, true><<<grid, block, 0, stream>>>(p);
                    } else {
                        gdn_sublayer_cuda<128, true, state_t, 1, true, true><<<grid, block, 0, stream>>>(p);
                    }
                } else {
                    gdn_sublayer_cuda<128, true, state_t, 1, true><<<grid, block, 0, stream>>>(p);
                }
            } else {
                if (single) {
                    if (hoist) {
                        gdn_sublayer_cuda<128, false, state_t, 1, false, true, true><<<grid, block, 0, stream>>>(p);
                    } else {
                        gdn_sublayer_cuda<128, false, state_t, 1, false, true><<<grid, block, 0, stream>>>(p);
                    }
                } else {
                    gdn_sublayer_cuda<128, false, state_t, 1, false><<<grid, block, 0, stream>>>(p);
                }
            }
        } else if (ctas == 2) {
            if (keep_rs) {
                if (single) {
                    if (hoist) {
                        gdn_sublayer_cuda<128, true,  state_t, 2, true , true, true><<<grid, block, 0, stream>>>(p);
                    } else {
                        gdn_sublayer_cuda<128, true,  state_t, 2, true , true><<<grid, block, 0, stream>>>(p);
                    }
                } else {
                    gdn_sublayer_cuda<128, true,  state_t, 2, true ><<<grid, block, 0, stream>>>(p);
                }
            } else {
                if (single) {
                    if (hoist) {
                        gdn_sublayer_cuda<128, false, state_t, 2, false, true, true><<<grid, block, 0, stream>>>(p);
                    } else {
                        gdn_sublayer_cuda<128, false, state_t, 2, false, true><<<grid, block, 0, stream>>>(p);
                    }
                } else {
                    gdn_sublayer_cuda<128, false, state_t, 2, false><<<grid, block, 0, stream>>>(p);
                }
            }
        } else {
            if (keep_rs) {
                if (single) {
                    if (hoist) {
                        gdn_sublayer_cuda<128, true,  state_t, 4, true , true, true><<<grid, block, 0, stream>>>(p);
                    } else {
                        gdn_sublayer_cuda<128, true,  state_t, 4, true , true><<<grid, block, 0, stream>>>(p);
                    }
                } else {
                    gdn_sublayer_cuda<128, true,  state_t, 4, true ><<<grid, block, 0, stream>>>(p);
                }
            } else {
                if (single) {
                    if (hoist) {
                        gdn_sublayer_cuda<128, false, state_t, 4, false, true, true><<<grid, block, 0, stream>>>(p);
                    } else {
                        gdn_sublayer_cuda<128, false, state_t, 4, false, true><<<grid, block, 0, stream>>>(p);
                    }
                } else {
                    gdn_sublayer_cuda<128, false, state_t, 4, false><<<grid, block, 0, stream>>>(p);
                }
            }
        }
    } else {
        // S_v == 64: CTAS == 1 (C == 2, all 64 cols in one WG)
        if (keep_rs) {
            if (single) {
                if (hoist) {
                    gdn_sublayer_cuda<64, true,  state_t, 2, true , true, true><<<grid, block, 0, stream>>>(p);
                } else {
                    gdn_sublayer_cuda<64, true,  state_t, 2, true , true><<<grid, block, 0, stream>>>(p);
                }
            } else {
                gdn_sublayer_cuda<64, true,  state_t, 2, true ><<<grid, block, 0, stream>>>(p);
            }
        } else {
            if (single) {
                if (hoist) {
                    gdn_sublayer_cuda<64, false, state_t, 2, false, true, true><<<grid, block, 0, stream>>>(p);
                } else {
                    gdn_sublayer_cuda<64, false, state_t, 2, false, true><<<grid, block, 0, stream>>>(p);
                }
            } else {
                gdn_sublayer_cuda<64, false, state_t, 2, false><<<grid, block, 0, stream>>>(p);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_gdn_sublayer_run(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_sublayer_anchor & an) {
    GGML_ASSERT(ctx.gdn_sublayer_conv_counts != nullptr);
    GGML_ASSERT(ctx.gdn_sublayer_rms_counts  != nullptr);
    GGML_ASSERT(ctx.gdn_sublayer_rms_ss      != nullptr);
    GGML_ASSERT((size_t) an.B * (size_t) an.H_k <= ctx.gdn_sublayer_conv_counts_cap);
    GGML_ASSERT((size_t) an.B * (size_t) an.H_v <= ctx.gdn_sublayer_rms_counts_cap);

    bool w32h = false;
#if defined(GGML_USE_HIP)
    const char * we = getenv("GGML_HIP_GDN_W32H");
    w32h = GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc) &&
           (we == nullptr || atoi(we) != 0);
#endif
    int ctas = 1;
    if (an.S_v == 128) {
        const char * ce = getenv("GGML_HIP_GDN_SUBLAYER_CTAS");
        if (ce != nullptr && (ce[0] == '1' || ce[0] == '2' || (w32h && ce[0] == '4'))) {
            ctas = ce[0] - '0';
        } else {
            // C=1/2/4 means CTAS=4/2/1. Increase parallelism for small CDNA2 grids.
            const int64_t heads = an.H_v * an.B;
            ctas = (w32h && heads <= 256) ? ((heads <= 64) ? 4 : 2) : ((heads <= 64) ? 2 : 1);
        }
    }

    if (an.state_type == GGML_TYPE_F32) {
        gdn_sublayer_launch_typed<float>(ctx, an, ctas);
    } else {
        gdn_sublayer_launch_typed<nv_bfloat16>(ctx, an, ctas);
    }

    g_gdn_sublayer_n_calls.fetch_add(1, std::memory_order_relaxed);
    if (!g_gdn_sublayer_witness_logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr,
            "[GGML_HIP_GDN_SUBLAYER] fused 10-op GDN decode/verify sub-layer active "
            "(call 1, S_v=%lld, H_k=%lld, H_v=%lld, T=%lld, B=%lld, K_state=%d, K_conv=%d, ctas=%d, ops_fused=%d, state=%s)\n",
            (long long) an.S_v, (long long) an.H_k, (long long) an.H_v, (long long) an.T, (long long) an.B,
            an.K_state, an.K_conv, ctas, an.ops_fused, an.state_type == GGML_TYPE_F32 ? "f32" : "bf16");
        GGML_LOG_WARN(
            "[GGML_HIP_GDN_SUBLAYER] fused 10-op GDN decode/verify sub-layer active "
            "(call 1, S_v=%lld, H_k=%lld, H_v=%lld, T=%lld, B=%lld, K_state=%d, K_conv=%d, ctas=%d, ops_fused=%d, state=%s)\n",
            (long long) an.S_v, (long long) an.H_k, (long long) an.H_v, (long long) an.T, (long long) an.B,
            an.K_state, an.K_conv, ctas, an.ops_fused, an.state_type == GGML_TYPE_F32 ? "f32" : "bf16");
    }
}
