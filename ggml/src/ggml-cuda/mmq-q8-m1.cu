// Q8-BW-ROOFLINE-M1 (2026-12-01): gfx90a 8-WG/CU fused-quantize full-coalesced M=1 Q8_0 GEMV + SwiGLU.
//
// Targets both M=1 Q8_0 decode bottlenecks on MI210 (Qwen3.8-27B Q8_0):
//   1) Eliminates 100% of quantize_q8_1_1d launches (5.9% of decode kernel time) on dense Q8_0 M=1
//      MUL_MAT (both standalone and fused gate+up+SwiGLU) via in-LDS float4-DPP quantization.
//   2) Replaces unaligned 2-B global_load_dwordx4 + separate global_load_ushort scale loads + 37.5%
//      dead warps (K=5120 at 8 warps) + 7-14 KB LDS cross-warp reduce + zero K-loop prefetch with:
//        - Exact 68-B block-pair quad-lane loads (1 aligned buffer_load_dwordx4 + 16-lane 4-B bridge,
//          1.000x zero overfetch, zero scale loads, 1-cycle DPP quad_perm scale/tail broadcast).
//        - 8,064 B static LDS (K_PAGE = 224 blocks = 7,168 floats) -> 8 WGs/CU = 32 waves/CU, ZERO
//          barriers inside the streaming loop for K <= 7,168.
//        - P=2 ping-pong K-loop software prefetch (zero register copies, vmcnt overlap across steps).
//        - Interleaved 64-lane DPP reduction (zero s_nop stalls, zero atomics, 100% deterministic).
//
// Runtime A/B toggle:
//   GGML_HIP_Q8_M1_OPT=1 (default ON)       -> enables this kernel.
//   GGML_HIP_Q8_M1_OPT=0                    -> reverts cleanly to incumbent quantize_q8_1_1d + mul_mat_vec_q.
//   GGML_HIP_Q8_M1_BIAS=1 (default ON)      -> fuses 1D contiguous F32 x_bias (MUL_MAT+ADD residual/bias); =0 reverts.
//   GGML_HIP_Q8_M1_BEFORE_MF=1 (default ON) -> dispatches M=1 q8m1_gemv ahead of Q8_MF=1..6 when M1_OPT!=0; =0 restores C27-r4 order.
//   GGML_HIP_Q8_M1_SLC=0|1                  -> 0 (default L2-cached boundary lines), 1 (slc nontemporal).
//   GGML_HIP_Q8_M1_YT=0|2|4                 -> 0 (auto: 2 for N<=8192, 4 for N>8192), 2 or 4 explicit.

#include "mmq-q8-m1.cuh"
#include "mmq-q8-mf.cuh"
#include "mmid.cuh"
#include "quantize.cuh"
#include "q8m1-gemv-plan.h"
#include "qwen4-wave3b-plan.h"
#include "unary.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>

// Distinct content-freshness build markers for strings(1) verification (Q8-BW-ROOFLINE-M1 + V2-BIAS + HYBRID-M1-MF6).
static const char q8m1_roofline_build_marker[] __attribute__((used)) =
    "Q8-BW-ROOFLINE-M1: gfx90a 8-WG/CU fused-quantize coalesced M=1 Q8_0 GEMV+SwiGLU (GGML_HIP_Q8_M1_OPT)";
static const char q8m1_v2_bias_build_marker[] __attribute__((used)) =
    "Q8-BW-ROOFLINE-M1-V2-BIAS: M=1 Q8_0 fused MUL_MAT+ADD x_bias epilogue (GGML_HIP_Q8_M1_BIAS)";
static const char q8m1_before_mf_build_marker[] __attribute__((used)) =
    "Q8-BW-HYBRID-M1-MF6: M=1 q8m1_gemv precedence ahead of Q8_MF (GGML_HIP_Q8_M1_BEFORE_MF)";

static int q8m1_env_int(const char * name, int def) {
    const char * v = getenv(name);
    return (v && *v) ? atoi(v) : def;
}

struct q8m1_cfg {
    bool enabled;
    bool bias_enabled;
    bool before_mf;
    int  slc;
    int  yt;
};

static const q8m1_cfg & q8m1_get_cfg() {
    static const q8m1_cfg cfg = [] {
        q8m1_cfg c;
        c.enabled      = ggml_c27r6_default_hip_q8_m1_opt(getenv("GGML_HIP_Q8_M1_OPT"));
        c.bias_enabled = q8m1_env_int("GGML_HIP_Q8_M1_BIAS", 1) != 0;
        c.before_mf    = ggml_c27r6_default_hip_q8_m1_before_mf(getenv("GGML_HIP_Q8_M1_BEFORE_MF"), c.enabled);
        c.slc          = q8m1_env_int("GGML_HIP_Q8_M1_SLC", 0) != 0 ? 1 : 0;
        const int raw_yt = q8m1_env_int("GGML_HIP_Q8_M1_YT", 0);
        c.yt           = (raw_yt == 2 || raw_yt == 4) ? raw_yt : 0;
        return c;
    }();
    return cfg;
}

bool ggml_cuda_q8_m1_before_mf_enabled() {
#if defined(GGML_USE_HIP)
    return q8m1_get_cfg().before_mf;
#else
    return false;
#endif
}

#if defined(GGML_USE_HIP)
typedef int q8m1_int4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ q8m1_int4 q8m1_make_rsrc(const void * base, uint32_t num_bytes) {
    union { q8m1_int4 v; struct { const void * p; uint32_t range; uint32_t cfg; } s; } u;
    u.s.p     = base;
    u.s.range = num_bytes;
    u.s.cfg   = 0x00020000u;   // gfx9 raw buffer dword3
    return u.v;
}

__device__ q8m1_int4 q8m1_buf_x4(q8m1_int4 rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ int       q8m1_buf_x1(q8m1_int4 rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.i32");

#define Q8M1_LDS_BARRIER() asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")

// Interleaved 2-chain 64-lane DPP reduction (1 s_nop between paired stages -> lane 63 holds exact total).
static __device__ __forceinline__ void q8m1_dpp_reduce2(float & v0, float & v1) {
    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0"
        : "+v"(v0), "+v"(v1));
}

// Interleaved 4-chain 64-lane DPP reduction (zero s_nop between stages -> lane 63 holds exact totals).
static __device__ __forceinline__ void q8m1_dpp_reduce4(float & v0, float & v1, float & v2, float & v3) {
    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %2, %2, %2 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %3, %3, %3 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:0"
        : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
}

// Quantize one page [page_b0, min(page_b0 + Q8M1_KPAGE, nblk)) of f32 activations directly into LDS.
static __device__ __forceinline__ void q8m1_quantize_page_lds(
        const float * __restrict__ y, const int nblk, const int page_b0, const int page_blks,
        int * __restrict__ s_yq, float * __restrict__ s_yd, const int tid_in) {
    int tid = tid_in;
    asm volatile("" : "+v"(tid)); // Prevent LLVM from hoisting quantize address VGPRs across the hot K-loop.
    const int i4 = tid & 7;
    const int b_tid = tid >> 3;   // 0..31 (32 blocks per pass across 256 threads)
    for (int b_off = 0; b_off < page_blks; b_off += 32) {
        const int bl = b_off + b_tid;
        const int bg = page_b0 + bl;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (bg < nblk) {
            v = *(const float4 *) (y + (int64_t) bg * 32 + i4 * 4);
        }
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        asm volatile(
            "s_nop 2\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 2\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 2\n\t"
            "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(amax));
        const float d     = amax * (1.0f / 127.0f);
        const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const bool  ok_d  = (d > 0.0f) && isfinite(d) && isfinite(d_inv);
        int32_t q4 = 0;
        if (ok_d) {
            const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
            const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
            const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
            const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
            q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        s_yq[bl * 8 + i4] = q4;
        if (i4 == 0) {
            s_yd[bl] = ok_d ? d : 0.0f;
        }
    }
}

// Decode one 68-B pair lane (q8m1_int4 + 4-B bridge) into 4 aligned int8x4 words + f32 scale and accumulate dot4.
static __device__ __forceinline__ void q8m1_dot_row(
        const q8m1_int4 wv, const int w4, const int q, const uint32_t sh,
        const q8m1_int4 a, const float da, float & acc) {
    const uint32_t w0 = (uint32_t) wv[0];
    const uint32_t w1 = (uint32_t) wv[1];
    const uint32_t w2 = (uint32_t) wv[2];
    const uint32_t w3 = (uint32_t) wv[3];
    const uint32_t b4 = (uint32_t) w4;

    // 1-cycle quad_perm:[1,1,1,1] (0x55): lane q=0 receives lane q=1's w0 (bytes +16..+19).
    const uint32_t q1_w0 = (uint32_t) __builtin_amdgcn_mov_dpp((int) w0, 0x55, 0xf, 0xf, true);
    const uint32_t tail  = (q == 0) ? q1_w0 : b4;

    // 1-cycle quad_perm:[0,0,1,1] (0x50): q=0,1 receive q=0's w0 (lo16=d0); q=2,3 receive q=1's b4 (hi16=d1).
    const uint32_t src_d = (q == 0) ? w0 : b4;
    const uint32_t d_w   = (uint32_t) __builtin_amdgcn_mov_dpp((int) src_d, 0x50, 0xf, 0xf, true);
    const uint16_t dw16  = (uint16_t) ((q & 2) ? (d_w >> 16) : (d_w & 0xffffu));
    const float    dw    = __half2float(__ushort_as_half(dw16));

    const int qw0 = (int) __builtin_amdgcn_alignbyte(w1,   w0, sh);
    const int qw1 = (int) __builtin_amdgcn_alignbyte(w2,   w1, sh);
    const int qw2 = (int) __builtin_amdgcn_alignbyte(w3,   w2, sh);
    const int qw3 = (int) __builtin_amdgcn_alignbyte(tail, w3, sh);

    int s = ggml_cuda_dp4a(qw0, a[0], 0);
    s     = ggml_cuda_dp4a(qw1, a[1], s);
    s     = ggml_cuda_dp4a(qw2, a[2], s);
    s     = ggml_cuda_dp4a(qw3, a[3], s);
    acc  += (float) s * (dw * da);
}
#endif // defined(GGML_USE_HIP)

// YT: output rows per wave (2 or 4). FUSED_SWIGLU: false = W@x, true = silu(W_gate@x)*(W_up@x) (YT==2 -> 4 weight rows/wave).
// AUX: buffer load cache policy (0 = L2-cached boundary lines, 2 = slc nontemporal).
template <int YT, bool FUSED_SWIGLU, int AUX, bool W39_SHARED = false>
static __global__ void __launch_bounds__(Q8M1_NT, (FUSED_SWIGLU || YT == 4) ? 6 : 8)
q8m1_gemv(const char * __restrict__ W, const char * __restrict__ W_gate,
          const int nb01, const int nblk, const int N, const uint32_t wbytes,
          const float * __restrict__ y, const int n_wg_tiles, const int n_rnd,
          const float * x_bias, float * dst) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    if constexpr (W39_SHARED) {
        y += (int64_t) blockIdx.y * nblk * 32;
        dst += (int64_t) blockIdx.y * N;
    }
    static_assert(YT == 1 || YT == 2 || (YT == 4 && !FUSED_SWIGLU), "q8m1_gemv supports YT=1|2|4 (YT=1|2 for fused SwiGLU)");
    constexpr int NROW = FUSED_SWIGLU ? (2 * YT) : YT;

    __shared__ __attribute__((aligned(16))) int   s_yq[Q8M1_KPAGE * 8];
    __shared__ __attribute__((aligned(16))) float s_yd[Q8M1_KPAGE];

    const int tid  = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int m    = lane >> 2;    // 0..15 block-pair within 32-block step
    const int q    = lane & 3;     // 0..3 lane within 68-B pair
    const bool is_q1 = (q == 1);
    const int hb   = lane & 1;     // 0..1 half-block
    const int bl_l = lane >> 1;    // 0..31 block within 32-block step
    const uint32_t sh = (q & 2) ? 0u : 2u;

    const q8m1_int4 rsrc_up   = q8m1_make_rsrc(W, wbytes);
    const q8m1_int4 rsrc_gate = q8m1_make_rsrc(FUSED_SWIGLU ? W_gate : W, wbytes);

    struct stage_regs {
        q8m1_int4 w[NROW];
        int       w4[NROW];
    };

    int cur_page = -1;

    for (int rnd = 0; rnd < n_rnd; ++rnd) {
        const int wg_tile = rnd * (int) gridDim.x + (int) blockIdx.x;
        if (wg_tile >= n_wg_tiles) {
            break; // Workgroup-uniform early exit: zero tail waste on partial last round.
        }
        const int row0 = (wg_tile * Q8M1_NWAVES + wave) * YT;

        int lane_r = lane;
        asm volatile("" : "+v"(lane_r)); // Keep x4_off local to round setup instead of live across hot K-loop.
        const uint32_t x4_off = q8m1_lane_x4_off(lane_r);

        uint32_t voff_x4[YT];
#pragma unroll
        for (int yi = 0; yi < YT; ++yi) {
            const int  row = row0 + yi;
            const bool ok  = (row < N);
            const uint32_t rb = (uint32_t) row * (uint32_t) nb01;
            voff_x4[yi] = ok ? (rb + x4_off) : Q8M1_OOB;
        }

        float acc[NROW];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            acc[r] = 0.0f;
        }

        auto load_step = [&](stage_regs & R, const int k0) {
            const bool pair_ok = (k0 + 2 * m) < nblk;
            const bool x1_ok   = pair_ok && is_q1;
            const int  soff    = k0 * 34;
            const int  soff_x1 = soff + 16; // For q==1: x1_off == x4_off + 16; Q8M1_OOB + soff_x1 never wraps.
#pragma unroll
            for (int yi = 0; yi < YT; ++yi) {
                const int vx4 = pair_ok ? (int) voff_x4[yi] : (int) Q8M1_OOB;
                const int vx1 = x1_ok   ? (int) voff_x4[yi] : (int) Q8M1_OOB;
                R.w[yi]  = q8m1_buf_x4(rsrc_up, vx4, soff, AUX);
                R.w4[yi] = q8m1_buf_x1(rsrc_up, vx1, soff_x1, AUX);
                if constexpr (FUSED_SWIGLU) {
                    R.w[YT + yi]  = q8m1_buf_x4(rsrc_gate, vx4, soff, AUX);
                    R.w4[YT + yi] = q8m1_buf_x1(rsrc_gate, vx1, soff_x1, AUX);
                }
            }
        };

        auto compute_step = [&](const stage_regs & R, const int rel_k0) {
            const int bl = rel_k0 + bl_l;
            const q8m1_int4 a = *(const q8m1_int4 *) &s_yq[bl * 8 + hb * 4];
            const float    da = s_yd[bl];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                q8m1_dot_row(R.w[r], R.w4[r], q, sh, a, da, acc[r]);
            }
        };

        for (int page_b0 = 0; page_b0 < nblk; page_b0 += Q8M1_KPAGE) {
            const int page_blks = min(Q8M1_KPAGE, nblk - page_b0);
            const int n_steps   = (page_blks + 31) >> 5;
            stage_regs R[2];

            if (cur_page != page_b0) {
                if (cur_page >= 0) {
                    Q8M1_LDS_BARRIER();
                }
                q8m1_quantize_page_lds(y, nblk, page_b0, page_blks, s_yq, s_yd, tid);
                // Issue first weight step right before the LDS barrier so HBM fetch overlaps lgkmcnt(0)+s_barrier!
                load_step(R[0], page_b0);
                Q8M1_LDS_BARRIER();
                cur_page = page_b0;
            } else {
                load_step(R[0], page_b0);
                __builtin_amdgcn_sched_barrier(0);
            }

            // Branch-free P=2 ping-pong K-loop: R[0] and R[1] strictly alternate with in-place VGPR reuse
            // and steady-state s_waitcnt vmcnt(2*NROW) so next step's HBM loads stay in flight during compute!
            int s = 0;
            for (; s + 2 < n_steps; s += 2) {
                load_step(R[1], page_b0 + (s + 1) * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[0], s * 32);
                __builtin_amdgcn_sched_barrier(0);
                load_step(R[0], page_b0 + (s + 2) * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[1], (s + 1) * 32);
                __builtin_amdgcn_sched_barrier(0);
            }
            if (s + 1 < n_steps) {
                load_step(R[1], page_b0 + (s + 1) * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[0], s * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[1], (s + 1) * 32);
            } else if (s < n_steps) {
                compute_step(R[0], s * 32);
            }
        }

        // Interleaved 64-lane DPP reduction (deterministic, lane 63 holds exact totals).
        if constexpr (NROW == 4) {
            q8m1_dpp_reduce4(acc[0], acc[1], acc[2], acc[3]);
        } else if constexpr (NROW == 2) {
            q8m1_dpp_reduce2(acc[0], acc[1]);
        } else {
            float dummy = 0.0f;
            q8m1_dpp_reduce2(acc[0], dummy);
        }

        if (lane == 63) {
            const float * bias_ptr = x_bias;
            if constexpr (!FUSED_SWIGLU) {
                // Keep x_bias strictly in SGPRs until epilogue so LLVM never hoists bias loads into the K-loop.
                asm volatile("" : "+s"(bias_ptr));
            }
#pragma unroll
            for (int yi = 0; yi < YT; ++yi) {
                const int row = row0 + yi;
                if (row < N) {
                    if constexpr (FUSED_SWIGLU) {
                        dst[row] = acc[yi] * ggml_cuda_op_silu_single(acc[YT + yi]);
                    } else {
                        float val = acc[yi];
                        if (bias_ptr != nullptr) {
                            val += bias_ptr[row];
                        }
                        dst[row] = val;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(W_gate); GGML_UNUSED(nb01); GGML_UNUSED(nblk); GGML_UNUSED(N);
    GGML_UNUSED(wbytes); GGML_UNUSED(y); GGML_UNUSED(n_wg_tiles); GGML_UNUSED(n_rnd);
    GGML_UNUSED(x_bias); GGML_UNUSED(dst);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

bool ggml_cuda_shexp_w39_supported(const ggml_tensor * up, const ggml_tensor * gate,
        const ggml_tensor * glu, const ggml_tensor * down, int cc) {
#if defined(GGML_USE_HIP)
    // 0: off. 1 (default): T = 1 only, larger T belongs to shexp9 / shexp_t (Q8_0) and Wave 40 mode 3 (Q4_K). 2: T = 1..8.
    static const int mode  = q8m1_env_int("GGML_HIP_SHEXP_FUSE_W39", 1);
    const int64_t    max_t = mode == 1 ? 1 : mode == 2 ? 8 : 0;
    if (max_t == 0 || !GGML_CUDA_CC_IS_CDNA2(cc) || !up || !gate || !glu || !down ||
            up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU ||
            down->op != GGML_OP_MUL_MAT || down->src[1] != glu ||
            glu->src[0] != gate || glu->src[1] != up || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            up->src[1] != gate->src[1] || !up->src[0] || !gate->src[0] || !down->src[0] || !up->src[1]) {
        return false;
    }
    const auto * x = up->src[1];
    const int64_t T = x->ne[1];
    if (T < 1 || T > max_t || x->ne[0] != 2048 || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
            glu->type != GGML_TYPE_F32 || down->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(glu) || !ggml_is_contiguous(down) ||
            ((uintptr_t) x->data & 15u) || ((uintptr_t) glu->data & 15u)) { return false; }
    for (const auto * mm : {up, gate, down}) {
        const auto * w = mm->src[0];
        const bool d = mm == down;
        if (w->type != GGML_TYPE_Q8_0 || w->ne[0] != (d ? 512 : 2048) ||
                w->ne[1] != (d ? 2048 : 512) || w->ne[2] != 1 || w->ne[3] != 1 ||
                mm->ne[0] != w->ne[1] || mm->ne[1] != T || mm->ne[2] != 1 || mm->ne[3] != 1 ||
                !ggml_is_contiguous(w) || ((uintptr_t) w->data & 1u)) { return false; }
    }
    return glu->ne[0] == 512 && glu->ne[1] == T && glu->ne[2] == 1 && glu->ne[3] == 1;
#else
    GGML_UNUSED_VARS(up, gate, glu, down, cc);
    return false;
#endif
}

void ggml_cuda_shexp_w39(ggml_backend_cuda_context & ctx, const ggml_tensor * up,
        const ggml_tensor * gate, ggml_tensor * glu, ggml_tensor * down) {
#if defined(GGML_USE_HIP)
    const auto * wu = up->src[0];
    const auto * wg = gate->src[0];
    const auto * wd = down->src[0];
    const int T = up->src[1]->ne[1];
    // Each CTA shares one LDS quantization between its gate and up rows. No global scratch or tickets.
    q8m1_gemv<1, true, 0, true><<<dim3(512 / Q8M1_NWAVES, T), Q8M1_NT, 0, ctx.stream()>>>(
        (const char *) wu->data, (const char *) wg->data, wu->nb[1], 64, 512, ggml_nbytes(wu),
        (const float *) up->src[1]->data, 512 / Q8M1_NWAVES, 1, nullptr, (float *) glu->data);
    q8m1_gemv<2, false, 0, true><<<dim3(2048 / (2 * Q8M1_NWAVES), T), Q8M1_NT, 0, ctx.stream()>>>(
        (const char *) wd->data, (const char *) wd->data, wd->nb[1], 16, 2048, ggml_nbytes(wd),
        (const float *) glu->data, 2048 / (2 * Q8M1_NWAVES), 1, nullptr, (float *) down->data);
    static std::atomic<bool> seen{false};
    if (!seen.exchange(true)) { GGML_LOG_INFO("W39 shared Q8_0: two launches, E=2048 F=512 T=%d\n", T); }
#else
    GGML_UNUSED_VARS(ctx, up, gate, glu, down);
#endif
}

bool ggml_cuda_q8_m1_opt_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    const q8m1_cfg & cfg = q8m1_get_cfg();
    if (!cfg.enabled) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_CDNA2(cc)) {
        return false;
    }
    if (ids != nullptr) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const ggml_tensor * gate   = nullptr;
    const ggml_tensor * x_bias = nullptr;
    if (fusion != nullptr) {
        const bool any_other = fusion->gate_bias != nullptr || fusion->clamp_limit != 0.0f ||
                               fusion->x_scale != nullptr || fusion->gate_scale != nullptr;
        const bool has_x_bias = fusion->x_bias != nullptr;
        const bool bias_shape_ok = has_x_bias &&
            fusion->x_bias->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(fusion->x_bias) &&
            ggml_are_same_shape(fusion->x_bias, dst) &&
            fusion->x_bias->nb[0] == sizeof(float);
        if (!q8m1_bias_fusion_eligible(
                cfg.bias_enabled,
                fusion->gate != nullptr,
                has_x_bias,
                bias_shape_ok,
                has_x_bias ? (uintptr_t) fusion->x_bias->data : 0u,
                any_other)) {
            return false;
        }
        if (has_x_bias) {
            x_bias = fusion->x_bias;
        }
        if (fusion->gate != nullptr) {
            if (fusion->glu_op != GGML_GLU_OP_SWIGLU ||
                fusion->gate->type != GGML_TYPE_Q8_0 ||
                !ggml_is_contiguous(fusion->gate) ||
                !ggml_are_same_shape(fusion->gate, src0) ||
                !ggml_are_same_stride(fusion->gate, src0)) {
                return false;
            }
            gate = fusion->gate;
        }
    }

    const int ncu = ggml_cuda_info().devices[ctx.device].nsm;
    const q8m1_launch_plan plan = q8m1_make_plan(
        src0->ne[0], src0->ne[1], src0->nb[1], (uintptr_t) src0->data,
        gate ? (uintptr_t) gate->data : 0u, gate != nullptr, (uintptr_t) src1->data,
        ncu, cfg.enabled, cfg.yt);
    if (!plan.eligible) {
        return false;
    }

    {
        static std::atomic<int64_t> n_calls{0};
        if (n_calls.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8_m1: fused-quantize M=1 Q8_0 GEMV ran (call 1, yt=%d, fused=%d, bias=%d, before_mf=%d, slc=%d, %s | %s | %s)\n",
                plan.yt, gate != nullptr ? 1 : 0, x_bias != nullptr ? 1 : 0, cfg.before_mf ? 1 : 0, cfg.slc,
                q8m1_roofline_build_marker, q8m1_v2_bias_build_marker, q8m1_before_mf_build_marker);
        }
    }
    if (x_bias != nullptr) {
        static std::atomic<int64_t> n_bias_calls{0};
        if (n_bias_calls.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8_m1: fused MUL_MAT+ADD x_bias path ran (call 1, N=%lld, K=%lld, yt=%d, %s)\n",
                (long long) src0->ne[1], (long long) src0->ne[0], plan.yt, q8m1_v2_bias_build_marker);
        }
    }

    cudaStream_t stream = ctx.stream();
    const char * W      = (const char *) src0->data;
    const char * Wg     = gate ? (const char *) gate->data : W;
    const float * y     = (const float *) src1->data;
    const float * xb    = x_bias ? (const float *) x_bias->data : nullptr;
    float * d           = (float *) dst->data;
    const int nb01      = (int) src0->nb[1];
    const int N         = (int) src0->ne[1];

    if (gate != nullptr) {
        if (plan.yt == 1) {
            if (cfg.slc != 0) {
                q8m1_gemv<1, true, 2><<<plan.G, Q8M1_NT, 0, stream>>>(
                    W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, nullptr, d);
            } else {
                q8m1_gemv<1, true, 0><<<plan.G, Q8M1_NT, 0, stream>>>(
                    W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, nullptr, d);
            }
        } else {
            if (cfg.slc != 0) {
                q8m1_gemv<2, true, 2><<<plan.G, Q8M1_NT, 0, stream>>>(
                    W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, nullptr, d);
            } else {
                q8m1_gemv<2, true, 0><<<plan.G, Q8M1_NT, 0, stream>>>(
                    W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, nullptr, d);
            }
        }
    } else if (plan.yt == 4) {
        if (cfg.slc != 0) {
            q8m1_gemv<4, false, 2><<<plan.G, Q8M1_NT, 0, stream>>>(
                W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, xb, d);
        } else {
            q8m1_gemv<4, false, 0><<<plan.G, Q8M1_NT, 0, stream>>>(
                W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, xb, d);
        }
    } else if (plan.yt == 1) {
        if (cfg.slc != 0) {
            q8m1_gemv<1, false, 2><<<plan.G, Q8M1_NT, 0, stream>>>(
                W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, xb, d);
        } else {
            q8m1_gemv<1, false, 0><<<plan.G, Q8M1_NT, 0, stream>>>(
                W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, xb, d);
        }
    } else {
        if (cfg.slc != 0) {
            q8m1_gemv<2, false, 2><<<plan.G, Q8M1_NT, 0, stream>>>(
                W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, xb, d);
        } else {
            q8m1_gemv<2, false, 0><<<plan.G, Q8M1_NT, 0, stream>>>(
                W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, xb, d);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(ids); GGML_UNUSED(dst); GGML_UNUSED(fusion);
    return false;
#endif
}

template <int AUX>
static __global__ void __launch_bounds__(Q8M1_NT, 8)
q8m1_gemv_pair(const char * __restrict__ W0, const char * __restrict__ W1,
               const int nb01, const int nblk, const int N, const uint32_t wbytes,
               const float * __restrict__ y, const int n_wg_tiles, const int n_rnd,
               float * __restrict__ dst0, float * __restrict__ dst1) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const char * W   = (blockIdx.y == 0) ? W0   : W1;
    float      * dst = (blockIdx.y == 0) ? dst0 : dst1;

    __shared__ __attribute__((aligned(16))) int   s_yq[Q8M1_KPAGE * 8];
    __shared__ __attribute__((aligned(16))) float s_yd[Q8M1_KPAGE];

    const int tid  = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int m    = lane >> 2;
    const int q    = lane & 3;
    const bool is_q1 = (q == 1);
    const int hb   = lane & 1;
    const int bl_l = lane >> 1;
    const uint32_t sh = (q & 2) ? 0u : 2u;

    const q8m1_int4 rsrc = q8m1_make_rsrc(W, wbytes);

    struct stage_regs {
        q8m1_int4 w;
        int       w4;
    };

    int cur_page = -1;

    for (int rnd = 0; rnd < n_rnd; ++rnd) {
        const int wg_tile = rnd * (int) gridDim.x + (int) blockIdx.x;
        if (wg_tile >= n_wg_tiles) {
            break;
        }
        const int row = wg_tile * Q8M1_NWAVES + wave;

        int lane_r = lane;
        asm volatile("" : "+v"(lane_r));
        const uint32_t x4_off  = q8m1_lane_x4_off(lane_r);
        const uint32_t voff_x4 = (row < N) ? ((uint32_t) row * (uint32_t) nb01 + x4_off) : Q8M1_OOB;

        float acc = 0.0f;

        auto load_step = [&](stage_regs & R, const int k0) {
            const bool pair_ok = (k0 + 2 * m) < nblk;
            const bool x1_ok   = pair_ok && is_q1;
            const int  soff    = k0 * 34;
            const int  soff_x1 = soff + 16;
            R.w  = q8m1_buf_x4(rsrc, pair_ok ? (int) voff_x4 : (int) Q8M1_OOB, soff, AUX);
            R.w4 = q8m1_buf_x1(rsrc, x1_ok   ? (int) voff_x4 : (int) Q8M1_OOB, soff_x1, AUX);
        };

        auto compute_step = [&](const stage_regs & R, const int rel_k0) {
            const int bl = rel_k0 + bl_l;
            const q8m1_int4 a = *(const q8m1_int4 *) &s_yq[bl * 8 + hb * 4];
            const float    da = s_yd[bl];
            q8m1_dot_row(R.w, R.w4, q, sh, a, da, acc);
        };

        for (int page_b0 = 0; page_b0 < nblk; page_b0 += Q8M1_KPAGE) {
            const int page_blks = min(Q8M1_KPAGE, nblk - page_b0);
            const int n_steps   = (page_blks + 31) >> 5;
            stage_regs R[2];

            if (cur_page != page_b0) {
                if (cur_page >= 0) {
                    Q8M1_LDS_BARRIER();
                }
                q8m1_quantize_page_lds(y, nblk, page_b0, page_blks, s_yq, s_yd, tid);
                load_step(R[0], page_b0);
                Q8M1_LDS_BARRIER();
                cur_page = page_b0;
            } else {
                load_step(R[0], page_b0);
                __builtin_amdgcn_sched_barrier(0);
            }

            int s = 0;
            for (; s + 2 < n_steps; s += 2) {
                load_step(R[1], page_b0 + (s + 1) * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[0], s * 32);
                __builtin_amdgcn_sched_barrier(0);
                load_step(R[0], page_b0 + (s + 2) * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[1], (s + 1) * 32);
                __builtin_amdgcn_sched_barrier(0);
            }
            if (s + 1 < n_steps) {
                load_step(R[1], page_b0 + (s + 1) * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[0], s * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[1], (s + 1) * 32);
            } else if (s < n_steps) {
                compute_step(R[0], s * 32);
            }
        }

        float dummy = 0.0f;
        q8m1_dpp_reduce2(acc, dummy);
        if (lane == 63 && row < N) {
            dst[row] = acc;
        }
    }
#else
    GGML_UNUSED(W0); GGML_UNUSED(W1); GGML_UNUSED(nb01); GGML_UNUSED(nblk); GGML_UNUSED(N);
    GGML_UNUSED(wbytes); GGML_UNUSED(y); GGML_UNUSED(n_wg_tiles); GGML_UNUSED(n_rnd);
    GGML_UNUSED(dst0); GGML_UNUSED(dst1);
    NO_DEVICE_CODE;
#endif
}

static bool q8m1_pair_enabled() {
    static const bool on = []() {
        const char * v = getenv("GGML_HIP_Q8_M1_PAIR");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

bool ggml_cuda_q8_m1_pair_supported(const ggml_tensor * mm0, const ggml_tensor * mm1, const int cc) {
#if defined(GGML_USE_HIP)
    if (!q8m1_pair_enabled() || !q8m1_get_cfg().enabled || !GGML_CUDA_CC_IS_CDNA2(cc)) {
        return false;
    }
    if (!mm0 || !mm1 || mm0->op != GGML_OP_MUL_MAT || mm1->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w0 = mm0->src[0];
    const ggml_tensor * x0 = mm0->src[1];
    const ggml_tensor * w1 = mm1->src[0];
    const ggml_tensor * x1 = mm1->src[1];
    if (!w0 || !x0 || !w1 || !x1 || x0 != x1) {
        return false;
    }
    if (w0->type != GGML_TYPE_Q8_0 || w1->type != GGML_TYPE_Q8_0 ||
        x0->type != GGML_TYPE_F32  || mm0->type != GGML_TYPE_F32 || mm1->type != GGML_TYPE_F32) {
        return false;
    }
    if (x0->ne[1] != 1 || x0->ne[2] != 1 || x0->ne[3] != 1 ||
        w0->ne[2] != 1 || w0->ne[3] != 1 || w1->ne[2] != 1 || w1->ne[3] != 1 ||
        mm0->ne[1] != 1 || mm0->ne[2] != 1 || mm0->ne[3] != 1 ||
        mm1->ne[1] != 1 || mm1->ne[2] != 1 || mm1->ne[3] != 1) {
        return false;
    }
    if (w0->ne[0] != w1->ne[0] || w0->ne[1] != w1->ne[1] || w0->ne[1] > 512) {
        return false;
    }
    if (!ggml_is_contiguous(w0) || !ggml_is_contiguous(w1) || !ggml_is_contiguous(x0) ||
        !ggml_is_contiguous(mm0) || !ggml_is_contiguous(mm1)) {
        return false;
    }
    if (ggml_get_op_params_i32(mm0, 0) != GGML_PREC_DEFAULT || ggml_get_op_params_i32(mm1, 0) != GGML_PREC_DEFAULT) {
        return false;
    }
    const int64_t ne00 = w0->ne[0];
    if (ne00 < 64 || (ne00 % 64) != 0) {
        return false;
    }
    const int64_t expected_nb01 = (ne00 / 32) * 34;
    if (w0->nb[1] != expected_nb01 || w1->nb[1] != expected_nb01 || (expected_nb01 & 3) != 0) {
        return false;
    }
    return true;
#else
    GGML_UNUSED(mm0); GGML_UNUSED(mm1); GGML_UNUSED(cc);
    return false;
#endif
}

#if defined(GGML_USE_HIP)
// Shared (non-launching) eligibility for q8m1_gemv_pair: support + alignment + launch plan (yt == 1).
static bool q8m1_pair_plan(const ggml_backend_cuda_context & ctx, const ggml_tensor * mm0, const ggml_tensor * mm1,
                           q8m1_launch_plan & plan) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_q8_m1_pair_supported(mm0, mm1, cc)) {
        return false;
    }
    const ggml_tensor * w0 = mm0->src[0];
    const ggml_tensor * w1 = mm1->src[0];
    const ggml_tensor * x  = mm0->src[1];
    if ((((uintptr_t) w0->data) & 3u) != 0 || (((uintptr_t) w1->data) & 3u) != 0 ||
        (((uintptr_t) x->data)  & 15u) != 0 || mm0->data == mm1->data) {
        return false;
    }
    const int ncu = ggml_cuda_info().devices[ctx.device].nsm;
    const q8m1_cfg & cfg = q8m1_get_cfg();
    plan = q8m1_make_plan(
        w0->ne[0], w0->ne[1], w0->nb[1], (uintptr_t) w0->data,
        0u, false, (uintptr_t) x->data, ncu, cfg.enabled, 1);
    return plan.eligible && plan.yt == 1;
}
#endif

// WAVE 16A: true iff ggml_cuda_q8_m1_pair_try(ctx, mm0, mm1) would launch q8m1_gemv_pair (no launch, no side effects).
bool ggml_cuda_q8_m1_pair_eligible(const ggml_backend_cuda_context & ctx, const ggml_tensor * mm0, const ggml_tensor * mm1) {
#if defined(GGML_USE_HIP)
    q8m1_launch_plan plan;
    return q8m1_pair_plan(ctx, mm0, mm1, plan);
#else
    GGML_UNUSED(ctx); GGML_UNUSED(mm0); GGML_UNUSED(mm1);
    return false;
#endif
}

bool ggml_cuda_q8_m1_pair_try(ggml_backend_cuda_context & ctx, ggml_tensor * mm0, ggml_tensor * mm1) {
#if defined(GGML_USE_HIP)
    q8m1_launch_plan plan;
    if (!q8m1_pair_plan(ctx, mm0, mm1, plan)) {
        return false;
    }
    const ggml_tensor * w0 = mm0->src[0];
    const ggml_tensor * w1 = mm1->src[0];
    const ggml_tensor * x  = mm0->src[1];
    const q8m1_cfg & cfg = q8m1_get_cfg();
    cudaStream_t stream = ctx.stream();
    const dim3 grid((unsigned) plan.G, 2u, 1u);
    if (cfg.slc != 0) {
        q8m1_gemv_pair<2><<<grid, Q8M1_NT, 0, stream>>>(
            (const char *) w0->data, (const char *) w1->data,
            (int) w0->nb[1], plan.nblk, (int) w0->ne[1], plan.wbytes,
            (const float *) x->data, plan.n_wg_tiles, plan.n_rnd,
            (float *) mm0->data, (float *) mm1->data);
    } else {
        q8m1_gemv_pair<0><<<grid, Q8M1_NT, 0, stream>>>(
            (const char *) w0->data, (const char *) w1->data,
            (int) w0->nb[1], plan.nblk, (int) w0->ne[1], plan.wbytes,
            (const float *) x->data, plan.n_wg_tiles, plan.n_rnd,
            (float *) mm0->data, (float *) mm1->data);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(mm0); GGML_UNUSED(mm1);
    return false;
#endif
}

// ====================================================================================================
// MMID-Q8-PAIR: persistent wave64 Q8_0 MoE MUL_MAT_ID, n_tokens <= 16 (GGML_HIP_MMID_Q8_PAIR)
// ====================================================================================================
static const char q8_moe_pair_build_marker[] __attribute__((used)) =
    "MMID-Q8-PAIR: persistent wave64 Q8_0 MoE MUL_MAT_ID n<=16 (q8_moe_m1_gemv / q8_moe_pair_gemv, GGML_HIP_MMID_Q8_PAIR)";

#define Q8MOE_KPG       64                    // blocks per K page (2048 floats)
#define Q8MOE_MAX_CNT   MMID_COMPACT_GROUP_MAX
#define Q8MOE_MAX_TOKENS 16

#if defined(GGML_USE_HIP)

// One (expert, row_tile) tile for CNT input vectors: quantize page -> LDS, stream expert rows once, DPP reduce, store.
//   ys[c]   : f32 activation vector c (K floats, 16-B aligned)
//   doff[c] : byte offset of output vector c inside dst
template <int CNT, int YT, bool FUSED_SWIGLU, int AUX>
static __device__ __forceinline__ void q8moe_tile(
        const char * __restrict__ Wup, const char * __restrict__ Wgate,
        const int nb01, const int nblk, const int N, const uint32_t wbytes, const int row_tile,
        const float * const (&ys)[CNT], const size_t (&doff)[CNT], char * dst,
        int * __restrict__ s_yq, float * __restrict__ s_yd, const int nvalid, const bool do_quant,
        const bool need_pre_barrier) {
    constexpr int NROW = FUSED_SWIGLU ? (2 * YT) : YT;
    constexpr int NACC = CNT * NROW;

    const int tid  = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int m    = lane >> 2;
    const int q    = lane & 3;
    const bool is_q1 = (q == 1);
    const int hb   = lane & 1;
    const int bl_l = lane >> 1;
    const uint32_t sh = (q & 2) ? 0u : 2u;

    const q8m1_int4 rsrc_up   = q8m1_make_rsrc(Wup, wbytes);
    const q8m1_int4 rsrc_gate = q8m1_make_rsrc(FUSED_SWIGLU ? Wgate : Wup, wbytes);

    struct stage_regs {
        q8m1_int4 w[NROW];
        int       w4[NROW];
    };

    const int row0 = (row_tile * Q8M1_NWAVES + wave) * YT;

    int lane_r = lane;
    asm volatile("" : "+v"(lane_r));
    const uint32_t x4_off = q8m1_lane_x4_off(lane_r);

    uint32_t voff_x4[YT];
#pragma unroll
    for (int yi = 0; yi < YT; ++yi) {
        const int row = row0 + yi;
        voff_x4[yi] = (row < N) ? ((uint32_t) row * (uint32_t) nb01 + x4_off) : Q8M1_OOB;
    }

    float acc[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) {
        acc[i] = 0.0f;
    }

    auto load_step = [&](stage_regs & R, const int k0) {
        const bool pair_ok = (k0 + 2 * m) < nblk;
        const bool x1_ok   = pair_ok && is_q1;
        const int  soff    = k0 * 34;
        const int  soff_x1 = soff + 16;
#pragma unroll
        for (int yi = 0; yi < YT; ++yi) {
            const int vx4 = pair_ok ? (int) voff_x4[yi] : (int) Q8M1_OOB;
            const int vx1 = x1_ok   ? (int) voff_x4[yi] : (int) Q8M1_OOB;
            R.w[yi]  = q8m1_buf_x4(rsrc_up, vx4, soff, AUX);
            R.w4[yi] = q8m1_buf_x1(rsrc_up, vx1, soff_x1, AUX);
            if constexpr (FUSED_SWIGLU) {
                R.w[YT + yi]  = q8m1_buf_x4(rsrc_gate, vx4, soff, AUX);
                R.w4[YT + yi] = q8m1_buf_x1(rsrc_gate, vx1, soff_x1, AUX);
            }
        }
    };

    auto compute_step = [&](const stage_regs & R, const int rel_k0) {
        const int bl = rel_k0 + bl_l;
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            // Decode the 68-B pair lane once per weight row; reuse for all CNT input vectors.
            const uint32_t w0 = (uint32_t) R.w[r][0];
            const uint32_t w1 = (uint32_t) R.w[r][1];
            const uint32_t w2 = (uint32_t) R.w[r][2];
            const uint32_t w3 = (uint32_t) R.w[r][3];
            const uint32_t b4 = (uint32_t) R.w4[r];
            const uint32_t q1_w0 = (uint32_t) __builtin_amdgcn_mov_dpp((int) w0, 0x55, 0xf, 0xf, true);
            const uint32_t tail  = (q == 0) ? q1_w0 : b4;
            const uint32_t src_d = (q == 0) ? w0 : b4;
            const uint32_t d_w   = (uint32_t) __builtin_amdgcn_mov_dpp((int) src_d, 0x50, 0xf, 0xf, true);
            const uint16_t dw16  = (uint16_t) ((q & 2) ? (d_w >> 16) : (d_w & 0xffffu));
            const float    dw    = __half2float(__ushort_as_half(dw16));
            const int qw0 = (int) __builtin_amdgcn_alignbyte(w1,   w0, sh);
            const int qw1 = (int) __builtin_amdgcn_alignbyte(w2,   w1, sh);
            const int qw2 = (int) __builtin_amdgcn_alignbyte(w3,   w2, sh);
            const int qw3 = (int) __builtin_amdgcn_alignbyte(tail, w3, sh);
#pragma unroll
            for (int c = 0; c < CNT; ++c) {
                // No nvalid branch here (kept it breaks P=2 load scheduling); absent vectors read in-bounds LDS and are never stored.
                const q8m1_int4 a = *(const q8m1_int4 *) &s_yq[(c * Q8MOE_KPG + bl) * 8 + hb * 4];
                const float    da = s_yd[c * Q8MOE_KPG + bl];
                int s = ggml_cuda_dp4a(qw0, a[0], 0);
                s     = ggml_cuda_dp4a(qw1, a[1], s);
                s     = ggml_cuda_dp4a(qw2, a[2], s);
                s     = ggml_cuda_dp4a(qw3, a[3], s);
                acc[c * NROW + r] += (float) s * (dw * da);
            }
        }
    };

    for (int page_b0 = 0; page_b0 < nblk; page_b0 += Q8MOE_KPG) {
        const int page_blks = min(Q8MOE_KPG, nblk - page_b0);
        const int n_steps   = (page_blks + 31) >> 5;
        stage_regs R[2];

        // do_quant is workgroup-uniform. When false (single-page K, same activation vectors as the previous
        // tile) LDS already holds the quantized vectors and is only read -> no barrier / quantize needed.
        // Skip the pre-barrier on the very first tile/page (LDS not yet read by this WG).
        // For CNT == 1 (q8_moe_m1_gemv), issue load_step(R[0]) BEFORE quantize so HBM latency overlaps quant+barrier.
        if constexpr (CNT == 1) {
            load_step(R[0], page_b0);
            if (do_quant) {
                if (need_pre_barrier || page_b0 > 0) {
                    Q8M1_LDS_BARRIER();
                }
                if (0 < nvalid) {
                    q8m1_quantize_page_lds(ys[0], nblk, page_b0, page_blks, s_yq, s_yd, tid);
                }
                Q8M1_LDS_BARRIER();
            }
        } else {
            if (do_quant) {
                if (need_pre_barrier || page_b0 > 0) {
                    Q8M1_LDS_BARRIER(); // previous page / tile finished reading LDS
                }
#pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    if (c < nvalid) {
                        q8m1_quantize_page_lds(ys[c], nblk, page_b0, page_blks,
                            s_yq + c * Q8MOE_KPG * 8, s_yd + c * Q8MOE_KPG, tid);
                    }
                }
            }
            load_step(R[0], page_b0); // HBM fetch overlaps the LDS barrier
            if (do_quant) {
                Q8M1_LDS_BARRIER();
            }
        }

        int s = 0;
        for (; s + 2 < n_steps; s += 2) {
            load_step(R[1], page_b0 + (s + 1) * 32);
            __builtin_amdgcn_sched_barrier(0);
            compute_step(R[0], s * 32);
            __builtin_amdgcn_sched_barrier(0);
            load_step(R[0], page_b0 + (s + 2) * 32);
            __builtin_amdgcn_sched_barrier(0);
            compute_step(R[1], (s + 1) * 32);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (s + 1 < n_steps) {
            load_step(R[1], page_b0 + (s + 1) * 32);
            __builtin_amdgcn_sched_barrier(0);
            compute_step(R[0], s * 32);
            __builtin_amdgcn_sched_barrier(0);
            compute_step(R[1], (s + 1) * 32);
        } else if (s < n_steps) {
            compute_step(R[0], s * 32);
        }
    }

    // Deterministic interleaved DPP reduction (lane 63 holds exact totals).
#pragma unroll
    for (int i = 0; i + 4 <= NACC; i += 4) {
        q8m1_dpp_reduce4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
    }
    if constexpr ((NACC & 3) == 2) {
        q8m1_dpp_reduce2(acc[NACC - 2], acc[NACC - 1]);
    }

    if (lane == 63) {
#pragma unroll
        for (int c = 0; c < CNT; ++c) {
            if (c >= nvalid) {
                continue;
            }
            float * o = (float *) (dst + doff[c]);
#pragma unroll
            for (int yi = 0; yi < YT; ++yi) {
                const int row = row0 + yi;
                if (row < N) {
                    if constexpr (FUSED_SWIGLU) {
                        o[row] = acc[c * NROW + yi] * ggml_cuda_op_silu_single(acc[c * NROW + YT + yi]);
                    } else {
                        o[row] = acc[c * NROW + yi];
                    }
                }
            }
        }
    }
}

// n_tokens >= 1 (low expert reuse): tile = (tok * n_used + slot) * n_row_tiles + row_tile; expert read directly from ids (zero compaction launch).
// src1 is either broadcast across slots (src1_slot_stride == 0, gate/up) or per-slot (down: slot * nb11).
template <int YT, bool FUSED_SWIGLU, int AUX>
static __global__ void __launch_bounds__(Q8M1_NT, FUSED_SWIGLU ? 6 : 7)
q8_moe_m1_gemv(const char * __restrict__ W, const char * __restrict__ W_gate,
               const int nblk, const int N, const uint32_t wbytes, const int n_experts,
               const char * __restrict__ src1, const uint32_t src1_slot_stride,
               const int32_t * __restrict__ ids, const int n_used, const uint32_t n_tiles,
               char * dst, const uint32_t dst_nb1,
               const uint32_t nb12, const uint32_t ids_nb1, const uint32_t dst_nb2) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    static_assert(YT == 2 || (YT == 4 && !FUSED_SWIGLU), "YT=2|4 (YT=2 for fused SwiGLU)");
    __shared__ __attribute__((aligned(16))) int   s_yq[Q8MOE_KPG * 8];
    __shared__ __attribute__((aligned(16))) float s_yd[Q8MOE_KPG];

    // Contiguous tile range per persistent WG; the quantized activation vector stays in LDS across tiles
    // that share it (single-page K only).
    // Host guarantees gridDim.x * n_tiles < 2^32 -> exact 32-bit arithmetic.
    // Tile = (tok * n_used + slot) * n_row_tiles + row_tile (n_tokens >= 1, no compaction).
    const int nb01        = nblk * 34;
    const int n_row_tiles = (N + Q8M1_NWAVES * YT - 1) / (Q8M1_NWAVES * YT);
    const int t_start = (int) ((blockIdx.x * n_tiles) / gridDim.x);
    const int t_end   = (int) (((blockIdx.x + 1) * n_tiles) / gridDim.x);
    const bool single_page = nblk <= Q8MOE_KPG;
    const char * ids_bytes = (const char *) ids;
    int  cached_key = -1;
    bool lds_used   = false;
    for (int tile = t_start; tile < t_end; ++tile) {
        const int pair_lin = tile / n_row_tiles;
        const int row_tile = tile - pair_lin * n_row_tiles;
        const int tok      = pair_lin / n_used;
        const int slot     = pair_lin - tok * n_used;
        const int e = *(const int32_t *) (ids_bytes + (uint64_t) (uint32_t) tok * ids_nb1 + (uint64_t) (uint32_t) slot * sizeof(int32_t));
        if ((uint32_t) e >= (uint32_t) n_experts) {
            if (e < 0) {
                float * o = (float *) (dst + (size_t) ((uint64_t) (uint32_t) tok * dst_nb2 +
                                                       (uint64_t) (uint32_t) slot * dst_nb1));
                for (int r = threadIdx.x; r < Q8M1_NWAVES * YT; r += blockDim.x) {
                    const int row = row_tile * (Q8M1_NWAVES * YT) + r;
                    if (row < N) {
                        o[row] = 0.0f;
                    }
                }
            }
            continue; // workgroup-uniform skip
        }
        // Broadcast src1 (gate/up): all slots of a token share one vector; per-slot (down): one vector per pair.
        const int key = src1_slot_stride == 0 ? tok : pair_lin;
        const bool dq = !(single_page && key == cached_key);
        const float * ys[1]   = { (const float *) (src1 + (size_t) ((uint64_t) (uint32_t) tok * nb12 +
                                                                   (uint64_t) (uint32_t) slot * src1_slot_stride)) };
        const size_t  doff[1] = { (size_t) ((uint64_t) (uint32_t) tok * dst_nb2 + (uint64_t) (uint32_t) slot * dst_nb1) };
        const size_t  eoff    = (size_t) ((uint64_t) (uint32_t) e * (uint64_t) wbytes); // nb02 == wbytes; 64-bit safe
        q8moe_tile<1, YT, FUSED_SWIGLU, AUX>(
            W + eoff, FUSED_SWIGLU ? W_gate + eoff : W,
            nb01, nblk, N, wbytes, row_tile, ys, doff, dst, s_yq, s_yd, 1, dq, lds_used);
        cached_key = single_page ? key : -1;
        lds_used   = true;
    }
#else
    GGML_UNUSED_VARS(W, W_gate, nblk, N, wbytes, n_experts, src1, src1_slot_stride, ids, n_used,
        n_tiles, dst, dst_nb1, nb12, ids_nb1, dst_nb2);
    NO_DEVICE_CODE;
#endif
}

// n_tokens in [2, 16]: tile = pair_idx * n_row_tiles + row_tile over the device-compacted (expert, <=4 tokens) pairs.
// Persistent grid; loop bound read from *n_pairs_ptr on device -> zero empty CTAs.
template <int YT, bool FUSED_SWIGLU, int AUX>
static __global__ void __launch_bounds__(Q8M1_NT, FUSED_SWIGLU ? 4 : 6)
q8_moe_pair_gemv(const char * __restrict__ W, const char * __restrict__ W_gate,
                 const int nblk, const int N, const uint32_t wbytes, const int n_experts,
                 const char * __restrict__ src1, const uint32_t nb11, const uint32_t nb12,
                 const mmid_compact_pair * pairs, const uint32_t * n_pairs_ptr,
                 char * dst, const uint32_t dst_nb1, const uint32_t dst_nb2) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    static_assert(YT == 2 || (YT == 4 && !FUSED_SWIGLU), "YT=2|4 (YT=2 for fused SwiGLU)");
    __shared__ __attribute__((aligned(16))) int   s_yq[Q8MOE_MAX_CNT * Q8MOE_KPG * 8];
    __shared__ __attribute__((aligned(16))) float s_yd[Q8MOE_MAX_CNT * Q8MOE_KPG];

    // nb01 == nblk * sizeof(block_q8_0) (asserted in q8_moe_check); nb11 == 0 means src1 broadcast across slots.
    const int nb01 = nblk * 34;
    const int n_row_tiles = (N + Q8M1_NWAVES * YT - 1) / (Q8M1_NWAVES * YT);
    // Host guarantees gridDim.x * max_pairs * n_row_tiles < 2^32 -> exact 32-bit arithmetic.
    const uint32_t n_tiles = (*n_pairs_ptr) * (uint32_t) n_row_tiles;
    const uint32_t t_start = (blockIdx.x * n_tiles) / gridDim.x;
    const uint32_t t_end   = ((blockIdx.x + 1) * n_tiles) / gridDim.x;
    const bool single_page = nblk <= Q8MOE_KPG;
    uint32_t cached_pair = 0xffffffffu;
    bool     lds_used    = false;
    // Single runtime-count code path: vectors are processed in chunks of <=2 (one tile instantiation).
    for (uint32_t tile = t_start; tile < t_end; ++tile) {
        const uint32_t pair_idx = tile / (uint32_t) n_row_tiles;
        const int      row_tile = (int) (tile - pair_idx * (uint32_t) n_row_tiles);
        const mmid_compact_pair * pp = pairs + pair_idx;
        const int      e     = pp->expert_id;
        const int      count = (int) min((uint32_t) pp->count, (uint32_t) Q8MOE_MAX_CNT);
        if ((uint32_t) e >= (uint32_t) n_experts || count == 0) {
            continue; // workgroup-uniform skip
        }
        const size_t eoff = (size_t) ((uint64_t) (uint32_t) e * (uint64_t) wbytes); // nb02 == wbytes; 64-bit safe
        const char * Wup = W + eoff;
        const char * Wgt = FUSED_SWIGLU ? W_gate + eoff : W;
        const bool dq = !(single_page && pair_idx == cached_pair);

#pragma unroll 1
        for (int c0 = 0; c0 < count; c0 += 2) {
            const int nvalid = min(2, count - c0);
            const float * ys[2];
            size_t        doff[2];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t ent  = pp->entries[c0 + (c < nvalid ? c : 0)];
                const uint64_t tok  = (uint32_t) mmid_compact_entry_token(ent);
                const uint64_t slot = (uint32_t) mmid_compact_entry_slot(ent);
                ys[c]   = (const float *) (src1 + (size_t) (tok * nb12 + slot * nb11));
                doff[c] = (size_t) (tok * dst_nb2 + slot * dst_nb1);
            }
            q8moe_tile<2, YT, FUSED_SWIGLU, AUX>(Wup, Wgt, nb01, nblk, N, wbytes, row_tile,
                ys, doff, dst, s_yq + c0 * Q8MOE_KPG * 8, s_yd + c0 * Q8MOE_KPG, nvalid, dq, lds_used);
            lds_used = true;
        }
        cached_pair = single_page ? pair_idx : 0xffffffffu;
    }
#else
    GGML_UNUSED_VARS(W, W_gate, nblk, N, wbytes, n_experts, src1, nb11, nb12, pairs,
        n_pairs_ptr, dst, dst_nb1, dst_nb2);
    NO_DEVICE_CODE;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// MMID-Q8-PAIR-HW16 (Wave 11 Prize 1b): half-wave packed K==512 (nblk==16) unfused Q8_0 MoE `down` path.
// K=512 is exactly 16 blocks = 8 x 68-B block pairs, so one 32-lane half-wave covers a whole weight row
// (m = hlane>>2 in 0..7, q = hlane&3) with ZERO idle lanes / OOB weight loads. Each wave64 = 2 half-waves x 4 rows
// = 8 rows; a CTA (4 waves) = 32 rows. All 8 weight loads/lane (4 rows x {dwordx4, dword}) are issued up front in two
// row-pair batches R[0] (rows 0,1) / R[1] (rows 2,3); compute(R[0]) overlaps R[1] still in flight.
// Gated by GGML_HIP_MMID_Q8_PAIR_HW (default 1; 0 -> previous YT=2 wave-per-row-pair kernels).
// ---------------------------------------------------------------------------------------------------------------
#define Q8HW_NBLK     16
#define Q8HW_ROWS_CTA (Q8M1_NWAVES * 8)    // 32 output rows per CTA

// 32-lane half-wave DPP reduction: identical to q8m1_dpp_reduce2 minus row_bcast:31 (which would cross the half
// boundary). row_shr stays inside 16-lane rows; row_bcast:15 (mask 0xa) adds lane 15 -> row 1 and lane 47 -> row 3.
// Afterwards lane 31 = exact sum of lanes 0..31, lane 63 = exact sum of lanes 32..63.
static __device__ __forceinline__ void q8m1_dpp_reduce2_half32(float & v0, float & v1) {
    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 0\n\t"
        "v_add_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0\n\t"
        "v_add_f32_dpp %1, %1, %1 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:0"
        : "+v"(v0), "+v"(v1));
}

// Quantize one 16-block activation vector (512 floats) into LDS using 128 threads (tid_in in 0..127).
static __device__ __forceinline__ void q8m1_quantize16_lds(
        const float * __restrict__ y, int * __restrict__ s_yq, float * __restrict__ s_yd, const int tid_in) {
    int tid = tid_in;
    asm volatile("" : "+v"(tid));
    const int i4 = tid & 7;
    const int bl = tid >> 3;   // 0..15
    const float4 v = *(const float4 *) (y + (int64_t) bl * 32 + i4 * 4);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    asm volatile(
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(amax));
    const float d     = amax * (1.0f / 127.0f);
    const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const bool  ok_d  = (d > 0.0f) && isfinite(d) && isfinite(d_inv);
    int32_t q4 = 0;
    if (ok_d) {
        const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
        const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
        const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
        const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
        q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    s_yq[bl * 8 + i4] = q4;
    if (i4 == 0) {
        s_yd[bl] = ok_d ? d : 0.0f;
    }
}

// One (expert, 32-row tile) for CNT activation vectors, K == 512. LDS holds CNT x (16 x 32 B + 16 x 4 B).
template <int CNT, int AUX>
static __device__ __forceinline__ void q8moe_tile_hw16(
        const char * __restrict__ Wup, const int N, const uint32_t wbytes, const int row_tile,
        const float * const (&ys)[CNT], const size_t (&doff)[CNT], char * dst,
        int * __restrict__ s_yq, float * __restrict__ s_yd, const int nvalid, const bool do_quant,
        const bool need_pre_barrier) {
    constexpr int NROW = 4;
    constexpr int NACC = CNT * NROW;

    const int tid   = threadIdx.x;
    const int wave  = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane  = tid & 63;
    const int half  = lane >> 5;
    const int hlane = lane & 31;
    const int q     = hlane & 3;
    const bool is_q1 = (q == 1);
    const int hb    = hlane & 1;
    const int bl_l  = hlane >> 1;   // 0..15
    const uint32_t sh = (q & 2) ? 0u : 2u;

    const q8m1_int4 rsrc = q8m1_make_rsrc(Wup, wbytes);
    const int row_base = (row_tile * Q8M1_NWAVES + wave) * 8 + half * 4;

    int hl = hlane;
    asm volatile("" : "+v"(hl));
    const uint32_t x4_off = q8m1_lane_x4_off(hl);   // m < 8 -> offsets < 544 (one row)

    uint32_t voff[NROW];
#pragma unroll
    for (int yi = 0; yi < NROW; ++yi) {
        const int row = row_base + yi;
        voff[yi] = (row < N) ? ((uint32_t) row * (uint32_t) (Q8HW_NBLK * 34) + x4_off) : Q8M1_OOB;
    }

    float acc[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) {
        acc[i] = 0.0f;
    }

    struct pair_regs {
        q8m1_int4 w[2];
        int       w4[2];
    };

    auto load_pair = [&](pair_regs & R, const int r0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int vx1 = is_q1 ? (int) voff[r0 + j] : (int) Q8M1_OOB;
            R.w[j]  = q8m1_buf_x4(rsrc, (int) voff[r0 + j], 0, AUX);
            R.w4[j] = q8m1_buf_x1(rsrc, vx1, 16, AUX);
        }
    };

    auto compute_pair = [&](const pair_regs & R, const int r0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t w0 = (uint32_t) R.w[j][0];
            const uint32_t w1 = (uint32_t) R.w[j][1];
            const uint32_t w2 = (uint32_t) R.w[j][2];
            const uint32_t w3 = (uint32_t) R.w[j][3];
            const uint32_t b4 = (uint32_t) R.w4[j];
            const uint32_t q1_w0 = (uint32_t) __builtin_amdgcn_mov_dpp((int) w0, 0x55, 0xf, 0xf, true);
            const uint32_t tail  = (q == 0) ? q1_w0 : b4;
            const uint32_t src_d = (q == 0) ? w0 : b4;
            const uint32_t d_w   = (uint32_t) __builtin_amdgcn_mov_dpp((int) src_d, 0x50, 0xf, 0xf, true);
            const uint16_t dw16  = (uint16_t) ((q & 2) ? (d_w >> 16) : (d_w & 0xffffu));
            const float    dw    = __half2float(__ushort_as_half(dw16));
            const int qw0 = (int) __builtin_amdgcn_alignbyte(w1,   w0, sh);
            const int qw1 = (int) __builtin_amdgcn_alignbyte(w2,   w1, sh);
            const int qw2 = (int) __builtin_amdgcn_alignbyte(w3,   w2, sh);
            const int qw3 = (int) __builtin_amdgcn_alignbyte(tail, w3, sh);
#pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const q8m1_int4 a = *(const q8m1_int4 *) &s_yq[(c * Q8HW_NBLK + bl_l) * 8 + hb * 4];
                const float    da = s_yd[c * Q8HW_NBLK + bl_l];
                int s = ggml_cuda_dp4a(qw0, a[0], 0);
                s     = ggml_cuda_dp4a(qw1, a[1], s);
                s     = ggml_cuda_dp4a(qw2, a[2], s);
                s     = ggml_cuda_dp4a(qw3, a[3], s);
                acc[c * NROW + r0 + j] += (float) s * (dw * da);
            }
        }
    };

    // Issue HBM weight loads BEFORE quantize/barriers so weight fetch latency overlaps src1 quantize + LDS sync.
    // do_quant is workgroup-uniform; when false LDS already holds these vectors (read-only) -> no barrier.
    pair_regs R[2];
    load_pair(R[0], 0);
    load_pair(R[1], 2);
    if (do_quant) {
        if (need_pre_barrier) {
            Q8M1_LDS_BARRIER(); // previous tile finished reading LDS
        }
#pragma unroll
        for (int c = 0; c < CNT; ++c) {
            if (c < nvalid && (tid >> 7) == (c & 1)) {
                q8m1_quantize16_lds(ys[c], s_yq + c * Q8HW_NBLK * 8, s_yd + c * Q8HW_NBLK, tid & 127);
            }
        }
        Q8M1_LDS_BARRIER();
    }
    __builtin_amdgcn_sched_barrier(0);
    compute_pair(R[0], 0);  // R[1] still in flight
    __builtin_amdgcn_sched_barrier(0);
    compute_pair(R[1], 2);

#pragma unroll
    for (int i = 0; i < NACC; i += 2) {
        q8m1_dpp_reduce2_half32(acc[i], acc[i + 1]);
    }

    if (hlane == 31) {
#pragma unroll
        for (int c = 0; c < CNT; ++c) {
            if (c >= nvalid) {
                continue;
            }
            float * o = (float *) (dst + doff[c]);
#pragma unroll
            for (int yi = 0; yi < NROW; ++yi) {
                const int row = row_base + yi;
                if (row < N) {
                    o[row] = acc[c * NROW + yi];
                }
            }
        }
    }
}

// Direct (compaction-free) half-wave K==512 variant of q8_moe_m1_gemv (unfused). Tile = pair_lin * n_row_tiles + row_tile
// with 32-row tiles. LDS = 16 x 36 B = 576 B.
template <int AUX>
static __global__ void __launch_bounds__(Q8M1_NT, 7)
q8_moe_m1_hw16_gemv(const char * __restrict__ W, const int N, const uint32_t wbytes, const int n_experts,
                    const char * __restrict__ src1, const uint32_t src1_slot_stride,
                    const int32_t * __restrict__ ids, const int n_used, const uint32_t n_tiles,
                    char * dst, const uint32_t dst_nb1,
                    const uint32_t nb12, const uint32_t ids_nb1, const uint32_t dst_nb2) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) int   s_yq[Q8HW_NBLK * 8];
    __shared__ __attribute__((aligned(16))) float s_yd[Q8HW_NBLK];

    const int n_row_tiles = (N + Q8HW_ROWS_CTA - 1) / Q8HW_ROWS_CTA;
    // Host guarantees gridDim.x * n_tiles < 2^32.
    const int t_start = (int) ((blockIdx.x * n_tiles) / gridDim.x);
    const int t_end   = (int) (((blockIdx.x + 1) * n_tiles) / gridDim.x);
    const char * ids_bytes = (const char *) ids;
    int  cached_key = -1;
    bool lds_used   = false;
    for (int tile = t_start; tile < t_end; ++tile) {
        const int pair_lin = tile / n_row_tiles;
        const int row_tile = tile - pair_lin * n_row_tiles;
        const int tok      = pair_lin / n_used;
        const int slot     = pair_lin - tok * n_used;
        const int e = *(const int32_t *) (ids_bytes + (uint64_t) (uint32_t) tok * ids_nb1 + (uint64_t) (uint32_t) slot * sizeof(int32_t));
        if ((uint32_t) e >= (uint32_t) n_experts) {
            if (e < 0) {
                float * o = (float *) (dst + (size_t) ((uint64_t) (uint32_t) tok * dst_nb2 +
                                                       (uint64_t) (uint32_t) slot * dst_nb1));
                for (int r = threadIdx.x; r < Q8HW_ROWS_CTA; r += blockDim.x) {
                    const int row = row_tile * (Q8HW_ROWS_CTA) + r;
                    if (row < N) {
                        o[row] = 0.0f;
                    }
                }
            }
            cached_key = -1; // LDS stays valid, but keep it simple/safe
            continue;        // workgroup-uniform skip
        }
        const int key = src1_slot_stride == 0 ? tok : pair_lin;
        const bool dq = key != cached_key;
        const float * ys[1]   = { (const float *) (src1 + (size_t) ((uint64_t) (uint32_t) tok * nb12 +
                                                                   (uint64_t) (uint32_t) slot * src1_slot_stride)) };
        const size_t  doff[1] = { (size_t) ((uint64_t) (uint32_t) tok * dst_nb2 + (uint64_t) (uint32_t) slot * dst_nb1) };
        const size_t  eoff    = (size_t) ((uint64_t) (uint32_t) e * (uint64_t) wbytes);
        q8moe_tile_hw16<1, AUX>(W + eoff, N, wbytes, row_tile, ys, doff, dst, s_yq, s_yd, 1, dq, lds_used);
        cached_key = key;
        lds_used   = true;
    }
#else
    GGML_UNUSED_VARS(W, N, wbytes, n_experts, src1, src1_slot_stride, ids, n_used, n_tiles, dst, dst_nb1,
        nb12, ids_nb1, dst_nb2);
    NO_DEVICE_CODE;
#endif
}

// Compacted (expert, <=MAX_CNT tokens) half-wave K==512 variant of q8_moe_pair_gemv (unfused). LDS = MAX_CNT x 576 B.
template <int AUX>
static __global__ void __launch_bounds__(Q8M1_NT, 6)
q8_moe_pair_hw16_gemv(const char * __restrict__ W, const int N, const uint32_t wbytes, const int n_experts,
                      const char * __restrict__ src1, const uint32_t nb11, const uint32_t nb12,
                      const mmid_compact_pair * pairs, const uint32_t * n_pairs_ptr,
                      char * dst, const uint32_t dst_nb1, const uint32_t dst_nb2) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) int   s_yq[Q8MOE_MAX_CNT * Q8HW_NBLK * 8];
    __shared__ __attribute__((aligned(16))) float s_yd[Q8MOE_MAX_CNT * Q8HW_NBLK];

    const int n_row_tiles = (N + Q8HW_ROWS_CTA - 1) / Q8HW_ROWS_CTA;
    // Host guarantees gridDim.x * max_pairs * n_row_tiles < 2^32.
    const uint32_t n_tiles = (*n_pairs_ptr) * (uint32_t) n_row_tiles;
    const uint32_t t_start = (blockIdx.x * n_tiles) / gridDim.x;
    const uint32_t t_end   = ((blockIdx.x + 1) * n_tiles) / gridDim.x;
    uint32_t cached_pair = 0xffffffffu;
    bool     lds_used    = false;
    for (uint32_t tile = t_start; tile < t_end; ++tile) {
        const uint32_t pair_idx = tile / (uint32_t) n_row_tiles;
        const int      row_tile = (int) (tile - pair_idx * (uint32_t) n_row_tiles);
        const mmid_compact_pair * pp = pairs + pair_idx;
        const int      e     = pp->expert_id;
        const int      count = (int) min((uint32_t) pp->count, (uint32_t) Q8MOE_MAX_CNT);
        if ((uint32_t) e >= (uint32_t) n_experts || count == 0) {
            cached_pair = 0xffffffffu;
            continue; // workgroup-uniform skip
        }
        const size_t eoff = (size_t) ((uint64_t) (uint32_t) e * (uint64_t) wbytes);
        const char * Wup = W + eoff;
        const bool dq = pair_idx != cached_pair;

#pragma unroll 1
        for (int c0 = 0; c0 < count; c0 += 2) {
            const int nvalid = min(2, count - c0);
            const float * ys[2];
            size_t        doff[2];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t ent  = pp->entries[c0 + (c < nvalid ? c : 0)];
                const uint64_t tok  = (uint32_t) mmid_compact_entry_token(ent);
                const uint64_t slot = (uint32_t) mmid_compact_entry_slot(ent);
                ys[c]   = (const float *) (src1 + (size_t) (tok * nb12 + slot * nb11));
                doff[c] = (size_t) (tok * dst_nb2 + slot * dst_nb1);
            }
            q8moe_tile_hw16<2, AUX>(Wup, N, wbytes, row_tile, ys, doff, dst,
                s_yq + c0 * Q8HW_NBLK * 8, s_yd + c0 * Q8HW_NBLK, nvalid, dq, lds_used);
            lds_used = true;
        }
        cached_pair = pair_idx;
    }
#else
    GGML_UNUSED_VARS(W, N, wbytes, n_experts, src1, nb11, nb12, pairs, n_pairs_ptr, dst, dst_nb1, dst_nb2);
    NO_DEVICE_CODE;
#endif
}

struct q8moe_shape {
    int64_t K, N, n_experts, n_used, n_tokens;
    int     nblk;
    bool    fused;
    bool    src1_bcast;
};

// Wave 34D (GGML_HIP_MOE_W34D, default 0): W33I ballot weight sharing for the concurrent verify widths.
//   1: T = 9..16, replaces pair compaction + q8_moe_pair_*gemv. Same per-row FP32 order, bit-identical.
//   2: also T = 17..32, replaces MMQ (J = 32). MMQ sums in a different order, so this is NOT bit-identical to =0.
#define Q8MOE_W34D_MAX_TOKENS 32

static int q8_moe_w34d_max_tokens() {
    static const int max_tokens = [] {
        const int mode = q8m1_env_int("GGML_HIP_MOE_W34D", 2); // Wave 34D: default ON mode=2 (=0 disables)
        // ggml_cuda_mul_mat_vec_q only accepts fused T > 16 nodes while compact WPR is enabled.
        return mode <= 0 ? 0 : (mode >= 2 && ggml_cuda_mmid_compact_wpr_enabled() ? Q8MOE_W34D_MAX_TOKENS : 16);
    }();
    return max_tokens;
}

static bool q8_moe_w34d_applies(const q8moe_shape & sh) {
    return sh.n_tokens > 8 && sh.n_tokens <= q8_moe_w34d_max_tokens() && sh.n_experts == 256 && sh.n_used == 8 &&
        (sh.fused ? sh.K == 2048 && sh.N == 512 : sh.K == 512 && sh.N == 2048);
}

static bool q8moe_check(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_cuda_mm_fusion_args_host * fusion, q8moe_shape & sh) {
    if (!ggml_cuda_mmid_q8_pair_enabled() || src0 == nullptr || src1 == nullptr || ids == nullptr) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    if (!GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[dev].cc) || ggml_cuda_info().devices[dev].warp_size != 64) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t K = src0->ne[0], N = src0->ne[1], E = src0->ne[2];
    const int64_t n_used = ids->ne[0], n_tok = src1->ne[2];
    if (n_tok < 1 || n_tok > std::max(Q8MOE_MAX_TOKENS, q8_moe_w34d_max_tokens())) {
        return false;
    }
    if (K < 64 || (K % 64) != 0 || N <= 0 || E <= 0 || E > MMID_COMPACT_MAX_EXPERTS ||
            n_used <= 0 || n_used > 65535 || src0->ne[3] != 1 || src1->ne[3] != 1 ||
            ids->ne[1] != n_tok || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (src1->ne[0] != K || (src1->ne[1] != 1 && src1->ne[1] != n_used)) {
        return false;
    }
    const int64_t nblk = K / 32;
    if (src0->nb[1] != nblk * 34 || (src0->nb[2] & 3) != 0 || src0->nb[2] != N * src0->nb[1] ||
            ((uintptr_t) src0->data & 3u) != 0) {
        return false;
    }
    const int64_t wbytes = N * src0->nb[1];
    if (wbytes <= 0 || wbytes >= 0x7fff0000ll - src0->nb[1]) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] & 15) != 0 || (src1->nb[2] & 15) != 0 ||
            ((uintptr_t) src1->data & 15u) != 0) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t) || (ids->nb[1] & 3) != 0 || ((uintptr_t) ids->data & 3u) != 0) {
        return false;
    }
    sh.fused = false;
    if (fusion != nullptr) {
        if (fusion->x_bias != nullptr || fusion->gate_bias != nullptr ||
                fusion->x_scale != nullptr || fusion->gate_scale != nullptr || fusion->clamp_limit != 0.0f) {
            return false;
        }
        if (fusion->gate != nullptr) {
            const ggml_tensor * g = fusion->gate;
            if (fusion->glu_op != GGML_GLU_OP_SWIGLU || g->type != GGML_TYPE_Q8_0 ||
                    !ggml_are_same_shape(g, src0) || !ggml_are_same_stride(g, src0) ||
                    ((uintptr_t) g->data & 3u) != 0) {
                return false;
            }
            sh.fused = true;
        }
    }
    sh.K = K; sh.N = N; sh.n_experts = E; sh.n_used = n_used; sh.n_tokens = n_tok;
    sh.nblk = (int) nblk;
    sh.src1_bcast = (src1->ne[1] == 1);
    return n_tok <= Q8MOE_MAX_TOKENS || q8_moe_w34d_applies(sh);
}
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_q8_moe_pair_fusion_eligible(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    q8moe_shape sh;
    return q8moe_check(src0, src1, ids, fusion, sh);
#else
    GGML_UNUSED_VARS(src0, src1, ids, fusion);
    return false;
#endif
}

// ====================================================================================================
// WAVE 26A (GGML_HIP_Q8_M1_PREQUANT=1): L2-hot pre-quantized {int32_t aq, float ad} activation cache
// + 1-wave64 zero-LDS zero-barrier Q8_0 MoE kernels (q8_moe_m1_w64_preq / q8_moe_m1_hw16_w64_preq).
// ====================================================================================================
static constexpr size_t Q8_M1_PREQ_BYTES = 128u * 1024u;
static constexpr size_t Q8_MOE_PREQ_COUNTER_BYTES = 9u * 16u * sizeof(unsigned);

// Wave 35C (GGML_HIP_MOE_SHEXP_T, default 3): fold the shared expert into the W33I / W34D ballot kernels as a 9th slot.
//   0: off. 1: T = 2..8 (W33I). 2: T = 2..32 (W34D above 8). 3: T = 5..32. T = 1 keeps using GGML_HIP_MOE_SHEXP9.
#if defined(GGML_USE_HIP)
static int q8_moe_shexp_t_mode() {
    static const int mode = std::max(0, std::min(3, q8m1_env_int("GGML_HIP_MOE_SHEXP_T", 3)));
    return mode;
}
#endif

// {aq, ad} bytes of the down activations: n_slots vectors per token, 32 padded blocks each, 32 + 4 B per block.
static constexpr size_t q8_moe_down_preq_bytes(size_t n_tokens, size_t n_slots) {
    return n_tokens * n_slots * 32u * 36u;
}
static_assert(q8_moe_down_preq_bytes(8, 9) <= Q8_M1_PREQ_BYTES, "T <= 8 must fit without W34D");

// Capacity of the first {aq, ad} region. W34D down needs 8 vectors per token (288 KiB at T = 32), W35C needs 9 (324 KiB).
static size_t q8_m1_preq_capacity() {
#if defined(GGML_USE_HIP)
    if (q8_moe_w34d_max_tokens() > 0) {
        return q8_moe_down_preq_bytes(Q8MOE_W34D_MAX_TOKENS, q8_moe_shexp_t_mode() > 0 ? 9 : 8);
    }
#endif
    return Q8_M1_PREQ_BYTES;
}

bool ggml_cuda_q8_moe_preq_emit_enabled() {
#if defined(GGML_USE_HIP)
    static const bool enabled = q8m1_env_int("GGML_HIP_Q8_MOE_PREQ_EMIT", 1) != 0;
    return enabled;
#else
    return false;
#endif
}

static size_t q8_moe_preq_offset(int nblk, int nvec) {
    return ggml_cuda_q8_moe_preq_emit_enabled() && nblk == 16 && (nvec == 8 || nvec == 9) ? q8_m1_preq_capacity() : 0;
}

static size_t q8_moe_preq_alloc_bytes() {
    return ggml_cuda_q8_moe_preq_emit_enabled() ? q8_m1_preq_capacity() + Q8_M1_PREQ_BYTES + Q8_MOE_PREQ_COUNTER_BYTES : q8_m1_preq_capacity();
}

bool ggml_cuda_q8_m1_preq_enabled() {
#if defined(GGML_USE_HIP)
    static const bool en = [] {
        const char * v = getenv("GGML_HIP_Q8_M1_PREQUANT");
        return (v && *v) ? atoi(v) != 0 : true;
    }();
    return en;
#else
    return false;
#endif
}

void ggml_cuda_q8_m1_preq_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
#if defined(GGML_USE_HIP)
    if (ctx.q8_m1_preq_buf != nullptr || cgraph == nullptr || !ggml_cuda_q8_m1_preq_enabled()) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_CDNA2(cc)) {
        return;
    }
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamGetCaptureInfo_v2(ctx.stream(), &cap, nullptr, nullptr, nullptr, nullptr) == hipSuccess &&
            cap != hipStreamCaptureStatusNone) {
        return;
    }
    CUDA_CHECK(cudaMalloc(&ctx.q8_m1_preq_buf, q8_moe_preq_alloc_bytes()));
    if (ggml_cuda_q8_moe_preq_emit_enabled()) {
        CUDA_CHECK(cudaMemsetAsync((char *) ctx.q8_m1_preq_buf + q8_m1_preq_capacity() + Q8_M1_PREQ_BYTES, 0,
            Q8_MOE_PREQ_COUNTER_BYTES, ctx.stream()));
    }
#else
    GGML_UNUSED_VARS(ctx, cgraph);
#endif
}

#if defined(GGML_USE_HIP)
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
static __device__ __forceinline__ void q8_moe_preq_quantize(
        const float4 v, const size_t blk_out, const int i4, const bool write,
        int32_t * aq, float * ad) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    asm volatile(
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(amax));
    const float d     = amax * (1.0f / 127.0f);
    const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const bool  ok_d  = (d > 0.0f) && isfinite(d) && isfinite(d_inv);
    int32_t q4 = 0;
    if (ok_d) {
        const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
        const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
        const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
        const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
        q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (write) {
        aq[blk_out * 8 + i4] = q4;
        if (i4 == 0) {
            ad[blk_out] = ok_d ? d : 0.0f;
        }
    }
}
#endif

// Quantize n_vecs F32 vectors (nblk * 32 floats each, byte stride vec_stride_bytes) into L2-hot
// {int32_t aq[n_vecs * nblk_pad * 8], float ad[n_vecs * nblk_pad]} with zero-padded tail blocks
// [nblk .. nblk_pad-1]. Exact bit-for-bit match to q8m1_quantize_page_lds and q8mf6_direct_m1_nosk.
static __global__ void __launch_bounds__(256, 8)
q8_prequant_vecs_f32(const char * __restrict__ src, const uint32_t vec_stride_bytes,
                     const int nblk, const int nblk_pad,
                     int32_t * __restrict__ aq, float * __restrict__ ad) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int tid = threadIdx.x;
    const int i4  = tid & 7;
    const int bl  = (int) blockIdx.x * ((int) blockDim.x >> 3) + (tid >> 3);
    const int vec = (int) blockIdx.y;
    if (bl >= nblk_pad) {
        return;
    }
    const size_t blk_out = (size_t) vec * (size_t) nblk_pad + (size_t) bl;
    if (bl >= nblk) {
        aq[blk_out * 8 + i4] = 0;
        if (i4 == 0) {
            ad[blk_out] = 0.0f;
        }
        return;
    }
    const float * y = (const float *) (src + (size_t) vec * (size_t) vec_stride_bytes);
    const float4 v = *(const float4 *) (y + (int64_t) bl * 32 + i4 * 4);
    q8_moe_preq_quantize(v, blk_out, i4, true, aq, ad);
#else
    GGML_UNUSED_VARS(src, vec_stride_bytes, nblk, nblk_pad, aq, ad);
    NO_DEVICE_CODE;
#endif
}

// W35C down: quantize the routed [512, 8, T] and shared [512, T] SwiGLU outputs (both contiguous) in one launch.
// Vectors [0, n_routed) are routed (tok * 8 + slot), vectors [n_routed, n_routed + T) are shared (n_routed + tok).
static __global__ void __launch_bounds__(256, 8)
q8_prequant_moe_shexp_f32(const float * __restrict__ routed, const float * __restrict__ shared, const int n_routed,
                          int32_t * __restrict__ aq, float * __restrict__ ad) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int i4  = (int) threadIdx.x & 7;
    const int bl  = (int) threadIdx.x >> 3;
    const int vec = (int) blockIdx.y;
    const size_t blk_out = (size_t) vec * 32 + (size_t) bl;
    if (bl >= Q8HW_NBLK) {
        aq[blk_out * 8 + i4] = 0;
        if (i4 == 0) {
            ad[blk_out] = 0.0f;
        }
        return;
    }
    const float * y = vec < n_routed ? routed + (size_t) vec * 512 : shared + (size_t) (vec - n_routed) * 512;
    const float4 v = *(const float4 *) (y + bl * 32 + i4 * 4);
    q8_moe_preq_quantize(v, blk_out, i4, true, aq, ad);
#else
    GGML_UNUSED_VARS(routed, shared, n_routed, aq, ad);
    NO_DEVICE_CODE;
#endif
}

// W35C: ballot word w of the shared slot. Every token is a match, encoded as entry = tok * 8 (one bit per byte).
static constexpr __host__ __device__ unsigned long long q8_moe_shexp_t_mask(const int n_tokens, const int w) {
    const int n = n_tokens - 8 * w;
    return n <= 0 ? 0ull : 0x0101010101010101ull >> (n >= 8 ? 0 : 8 * (8 - n));
}

// One lane per routed vector; top-8 and T<=8 are checked by the dispatcher.
static __device__ __forceinline__ unsigned long long q8_moe_w33i_matches(
        const int32_t * ids, uint32_t ids_nb1, int expert) {
    const int lane = threadIdx.x;
    const int tok = lane >> 3;
    bool match = false;
    if (tok < (int) gridDim.z) {
        const int32_t * row = (const int32_t *) ((const char *) ids + (size_t) tok * ids_nb1);
        match = row[lane & 7] == expert;
    }
    return __ballot(match);
}

// W34D: NW ballot words cover T <= NW * 8. All ids are loaded before the first ballot (one memory round trip).
template <int NW>
static __device__ __forceinline__ void q8_moe_w34d_matches(
        const int32_t * ids, uint32_t ids_nb1, int expert, unsigned long long (&m)[NW]) {
    const int lane = threadIdx.x;
    int id[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        const int tok = w * 8 + (lane >> 3);
        id[w] = -1; // expert is in [0, n_experts)
        if (tok < (int) gridDim.z) {
            id[w] = ((const int32_t *) ((const char *) ids + (size_t) tok * ids_nb1))[lane & 7];
        }
    }
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        m[w] = __ballot(id[w] == expert);
    }
}

// Lowest remaining entry (tok * 8 + slot), or -1. Constant word indices keep the masks in SGPRs.
template <int NW>
static __device__ __forceinline__ int q8_moe_w34d_first(const unsigned long long (&m)[NW]) {
    int entry = -1;
#pragma unroll
    for (int w = NW - 1; w >= 0; --w) {
        entry = m[w] != 0 ? w * 64 + __ffsll(m[w]) - 1 : entry;
    }
    return entry;
}

template <int NW>
static __device__ __forceinline__ void q8_moe_w34d_pop(unsigned long long (&m)[NW], const int entry) {
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        m[w] = w == (entry >> 6) ? m[w] & (m[w] - 1) : m[w];
    }
}

static bool q8_moe_w33i_enabled() {
    static const bool enabled = q8m1_env_int("GGML_HIP_MOE_M1_W33I", 1) != 0; // Wave 33I-v2: default ON (=0 disables)
    return enabled;
}

// W33I already reuses weights for gate/up and down at T=4..8. GGML_HIP_MOE_M1_W34A (default 0) extends the same
// kernels to the MTP verify widths T=2..3: 1 = down only, 2 = down and fused gate/up. Requires W33I.
static int q8_moe_w34a_mode() {
    static const int mode = q8m1_env_int("GGML_HIP_MOE_M1_W34A", 2); // Wave 34A: default ON mode=2 (=0 disables)
    return mode;
}

// 1-wave64 (64-thread), ZERO-LDS, ZERO-BARRIER, ZERO-QUANT Q8_0 MoE MUL_MAT_ID kernel (n_tokens * n_used <= 16).
// Reads L2-hot pre-quantized {aq, ad} once per K-step and reuses across all NROW (2 or 4) weight rows.
// W33I retains K=2048 weights across matching vectors in a single wave.
// NW > 1 (W34D) widens the W33I ballot to NW * 64 routed vectors.
// SHEXP_T (W35C) adds slot n_used = shared expert: its tok == 0 WG streams W_shared once for all tokens.
template <int YT, bool FUSED_SWIGLU, int AUX, bool W18A = false, bool W33I = false, int NW = 1, bool SHEXP_T = false>
static __global__ void __launch_bounds__(64, 8)
q8_moe_m1_w64_preq(const char * __restrict__ W, const char * __restrict__ W_gate,
                   const int nblk_arg, const int nblk_pad, const int N, const uint32_t wbytes, const int n_experts,
                   const int32_t * __restrict__ aq, const float * __restrict__ ad, const int src1_bcast,
                   const int32_t * __restrict__ ids, const int n_used, const uint32_t ids_nb1,
                   char * dst, const uint32_t dst_nb1, const uint32_t dst_nb2,
                   int32_t * emit_aq, float * emit_ad, unsigned * emit_count,
                   const char * W_shared = nullptr, const char * W_shared_gate = nullptr, char * shared_dst = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    static_assert((YT == 1 && FUSED_SWIGLU) || (YT == 2 && !FUSED_SWIGLU),
        "q8_moe_m1_w64_preq uses YT=1 for fused SwiGLU (2 rows/wave, 0 spills) and YT=2 for unfused");
    constexpr int NROW = FUSED_SWIGLU ? (2 * YT) : YT;
    static_assert(!W33I || (YT == 1 && FUSED_SWIGLU), "W33I requires fused K=2048 gate/up");
    static_assert(NW == 1 || W33I, "W34D extends W33I");
    static_assert(!SHEXP_T || W33I, "W35C extends W33I / W34D");
    const int nblk = (W18A || W33I) ? 64 : nblk_arg;

    const int lane = threadIdx.x;
    const int row0 = (int) blockIdx.x * YT;
    int slot = (int) blockIdx.y;
    int tok  = (int) blockIdx.z;

    const bool shared = W_shared != nullptr && slot == n_used;
    if constexpr (SHEXP_T) {
        if (shared && tok != 0) {
            return;
        }
    }
    const int e = shared ? 0 : *(const int32_t *) ((const char *) ids + (uint64_t) (uint32_t) tok * ids_nb1 +
                                      (uint64_t) (uint32_t) slot * sizeof(int32_t));
    if ((uint32_t) e >= (uint32_t) n_experts) {
        if (e < 0) {
            zero_mmid_row((float *) (dst + (size_t) ((uint64_t) (uint32_t) tok * dst_nb2 +
                                                     (uint64_t) (uint32_t) slot * dst_nb1)), N);
        }
        return;
    }

    const int first = SHEXP_T && shared ? 0 : tok * n_used + slot;
    unsigned long long matches = 0;
    [[maybe_unused]] unsigned long long wide[NW];
    if constexpr (NW > 1) {
        if (SHEXP_T && shared) {
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                wide[w] = q8_moe_shexp_t_mask((int) gridDim.z, w);
            }
        } else {
            q8_moe_w34d_matches(ids, ids_nb1, e, wide);
        }
        if (q8_moe_w34d_first(wide) != first) {
            return;
        }
    } else if constexpr (W33I) {
        matches = SHEXP_T && shared ? q8_moe_shexp_t_mask((int) gridDim.z, 0) : q8_moe_w33i_matches(ids, ids_nb1, e);
        if (__ffsll(matches) - 1 != first) {
            return;
        }
    }

    const int m     = lane >> 2;
    const int q     = lane & 3;
    const bool is_q1 = (q == 1);
    const int hb    = lane & 1;
    const int bl_l  = lane >> 1;
    const uint32_t sh = (q & 2) ? 0u : 2u;

    const size_t eoff = (size_t) ((uint64_t) (uint32_t) e * (uint64_t) wbytes);
    const q8m1_int4 rsrc_up   = q8m1_make_rsrc(shared ? W_shared : W + eoff, wbytes);
    const q8m1_int4 rsrc_gate = q8m1_make_rsrc(shared ? W_shared_gate : (FUSED_SWIGLU ? W_gate + eoff : W + eoff), wbytes);

    const int vec = src1_bcast ? tok : (tok * n_used + slot);
    const int32_t * aq_v = aq + (size_t) vec * (size_t) nblk_pad * 8;
    const float   * ad_v = ad + (size_t) vec * (size_t) nblk_pad;

    const int nb01 = nblk * 34;
    int lane_r = lane;
    asm volatile("" : "+v"(lane_r));
    const uint32_t x4_off = q8m1_lane_x4_off(lane_r);

    uint32_t voff_x4[YT];
#pragma unroll
    for (int yi = 0; yi < YT; ++yi) {
        const int row = row0 + yi;
        voff_x4[yi] = (row < N) ? ((uint32_t) row * (uint32_t) nb01 + x4_off) : Q8M1_OOB;
    }

    float acc[NROW];
#pragma unroll
    for (int i = 0; i < NROW; ++i) {
        acc[i] = 0.0f;
    }

    struct stage_regs {
        q8m1_int4 w[NROW];
        int       w4[NROW];
        q8m1_int4 a;
        float     da;
    };

    auto load_step = [&](stage_regs & R, const int k0) __attribute__((always_inline)) {
        if constexpr (W18A && !W33I) {
            const int bl = k0 + bl_l;
            R.a  = *(const q8m1_int4 *) (aq_v + bl * 8 + hb * 4);
            R.da = ad_v[bl];
        }
        const bool pair_ok = (k0 + 2 * m) < nblk;
        const bool x1_ok   = pair_ok && is_q1;
        const int  soff    = k0 * 34;
        const int  soff_x1 = soff + 16;
#pragma unroll
        for (int yi = 0; yi < YT; ++yi) {
            const int vx4 = pair_ok ? (int) voff_x4[yi] : (int) Q8M1_OOB;
            const int vx1 = x1_ok   ? (int) voff_x4[yi] : (int) Q8M1_OOB;
            R.w[yi]  = q8m1_buf_x4(rsrc_up, vx4, soff, AUX);
            R.w4[yi] = q8m1_buf_x1(rsrc_up, vx1, soff_x1, AUX);
            if constexpr (FUSED_SWIGLU) {
                R.w[YT + yi]  = q8m1_buf_x4(rsrc_gate, vx4, soff, AUX);
                R.w4[YT + yi] = q8m1_buf_x1(rsrc_gate, vx1, soff_x1, AUX);
            }
        }
    };

    auto compute_step = [&](const stage_regs & R, const int k0) __attribute__((always_inline)) {
        const int bl = k0 + bl_l;
        const q8m1_int4 a  = (W18A && !W33I) ? R.a : *(const q8m1_int4 *) (aq_v + bl * 8 + hb * 4);
        const float     da = (W18A && !W33I) ? R.da : ad_v[bl];
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
            q8m1_dot_row(R.w[r], R.w4[r], q, sh, a, da, acc[r]);
        }
    };

    const int n_steps = (nblk + 31) >> 5;
    stage_regs R[2];
    load_step(R[0], 0);
    if constexpr (W18A && !W33I) {
        __builtin_amdgcn_sched_barrier(0);
    }

    if constexpr (W33I) {
        load_step(R[1], 32);
        __builtin_amdgcn_sched_barrier(0);
    }
    int entry = first;
    do {
        if constexpr (W33I) {
            tok = entry >> 3;
            slot = entry & 7;
            if constexpr (NW > 1) {
                q8_moe_w34d_pop(wide, entry);
            } else {
                matches &= matches - 1;
            }
            const int v = src1_bcast ? tok : (tok * n_used + slot);
            aq_v = aq + (size_t) v * nblk_pad * 8;
            ad_v = ad + (size_t) v * nblk_pad;
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                acc[r] = 0.0f;
            }
            compute_step(R[0], 0);
            __builtin_amdgcn_sched_barrier(0);
            compute_step(R[1], 32);
        } else {
            int s = 0;
            for (; s + 2 < n_steps; s += 2) {
                load_step(R[1], (s + 1) * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[0], s * 32);
                __builtin_amdgcn_sched_barrier(0);
                load_step(R[0], (s + 2) * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[1], (s + 1) * 32);
                __builtin_amdgcn_sched_barrier(0);
            }
            if (s + 1 < n_steps) {
                load_step(R[1], (s + 1) * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[0], s * 32);
                __builtin_amdgcn_sched_barrier(0);
                compute_step(R[1], (s + 1) * 32);
            } else if (s < n_steps) {
                compute_step(R[0], s * 32);
            }
        }

        if constexpr (NROW == 4) {
            q8m1_dpp_reduce4(acc[0], acc[1], acc[2], acc[3]);
        } else {
            q8m1_dpp_reduce2(acc[0], acc[1]);
        }

        if (lane == 63) {
            float * o = (float *) (shared ? shared_dst + (SHEXP_T ? (size_t) tok * N * sizeof(float) : 0)
                                          : dst + (size_t) ((uint64_t) (uint32_t) tok * dst_nb2 +
                                                            (uint64_t) (uint32_t) slot * dst_nb1));
#pragma unroll
            for (int yi = 0; yi < YT; ++yi) {
                const int row = row0 + yi;
                if (row < N) {
                    if constexpr (FUSED_SWIGLU) {
                        o[row] = acc[yi] * ggml_cuda_op_silu_single(acc[YT + yi]);
                    } else {
                        o[row] = acc[yi];
                    }
                }
            }
        }
        if constexpr (FUSED_SWIGLU && !W33I) {
            if (emit_aq != nullptr) {
                const int qb = row0 >> 5;
                const int cb = slot * 16 + qb;
                unsigned last = 0;
                if (lane == 63) {
                    __threadfence();
                    const unsigned ticket = __hip_atomic_fetch_add(emit_count + cb, 1u,
                        __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    last = ticket == 31u;
                }
                last = __shfl(last, 63);
                if (last) {
                    const float * o = (const float *) (shared ? shared_dst : dst + (size_t) slot * dst_nb1);
                    const int i4 = lane & 7;
                    const int off = qb * 32 + i4 * 4;
                    const float4 v = make_float4(
                        __hip_atomic_load(o + off + 0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT),
                        __hip_atomic_load(o + off + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT),
                        __hip_atomic_load(o + off + 2, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT),
                        __hip_atomic_load(o + off + 3, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
                    const int bl = slot * 32 + qb;
                    q8_moe_preq_quantize(v, bl, i4, lane < 8, emit_aq, emit_ad);
                    if (lane < 8) {
                        emit_aq[(bl + 16) * 8 + i4] = 0;
                        if (i4 == 0) {
                            emit_ad[bl + 16] = 0.0f;
                        }
                    }
                    if (lane == 63) {
                        __hip_atomic_store(emit_count + cb, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
        if constexpr (NW > 1) {
            entry = q8_moe_w34d_first(wide);
        } else if constexpr (W33I) {
            entry = __ffsll(matches) - 1;
        }
    } while (NW > 1 ? entry >= 0 : (W33I && matches != 0));
#else
    GGML_UNUSED_VARS(W, W_gate, nblk_arg, nblk_pad, N, wbytes, n_experts, aq, ad, src1_bcast,
        ids, n_used, ids_nb1, dst, dst_nb1, dst_nb2, emit_aq, emit_ad, emit_count, W_shared, W_shared_gate, shared_dst);
    NO_DEVICE_CODE;
#endif
}

// 1-wave64 (64-thread = 2 half-waves x 4 rows = 8 rows/WG), ZERO-LDS, ZERO-BARRIER, ZERO-QUANT
// K==512 (nblk==16) unfused Q8_0 MoE `down` kernel reading L2-hot pre-quantized {aq, ad}.
// W33I reuses loaded weights across matching vectors in a single wave.
// NW > 1 (W34D) widens the W33I ballot to NW * 64 routed vectors.
// SHEXP_T (W35C) adds slot n_used = shared expert: its tok == 0 WG streams W_shared once for all tokens.
template <int AUX, bool W18A = false, bool W33I = false, int NW = 1, bool SHEXP_T = false>
static __global__ void __launch_bounds__(64, 8)
q8_moe_m1_hw16_w64_preq(const char * __restrict__ W, const int nblk_pad, const int N,
                        const uint32_t wbytes, const int n_experts,
                        const int32_t * __restrict__ aq, const float * __restrict__ ad, const int src1_bcast,
                        const int32_t * __restrict__ ids, const int n_used, const uint32_t ids_nb1,
                        char * dst, const uint32_t dst_nb1, const uint32_t dst_nb2,
                        const char * W_shared = nullptr, char * shared_dst = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int NROW = 4;
    static_assert(NW == 1 || W33I, "W34D extends W33I");
    static_assert(!SHEXP_T || W33I, "W35C extends W33I / W34D");

    const int lane  = threadIdx.x;
    const int half  = lane >> 5;
    const int hlane = lane & 31;
    int slot  = (int) blockIdx.y;
    int tok   = (int) blockIdx.z;

    const bool shared = W_shared != nullptr && slot == n_used;
    if constexpr (SHEXP_T) {
        if (shared && tok != 0) {
            return;
        }
    }
    const int e = shared ? 0 : *(const int32_t *) ((const char *) ids + (uint64_t) (uint32_t) tok * ids_nb1 +
                                      (uint64_t) (uint32_t) slot * sizeof(int32_t));
    if ((uint32_t) e >= (uint32_t) n_experts) {
        if (e < 0) {
            zero_mmid_row((float *) (dst + (size_t) ((uint64_t) (uint32_t) tok * dst_nb2 +
                                                     (uint64_t) (uint32_t) slot * dst_nb1)), N);
        }
        return;
    }

    const int first = SHEXP_T && shared ? 0 : tok * n_used + slot;
    unsigned long long matches = 0;
    [[maybe_unused]] unsigned long long wide[NW];
    if constexpr (NW > 1) {
        if (SHEXP_T && shared) {
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                wide[w] = q8_moe_shexp_t_mask((int) gridDim.z, w);
            }
        } else {
            q8_moe_w34d_matches(ids, ids_nb1, e, wide);
        }
        if (q8_moe_w34d_first(wide) != first) {
            return;
        }
    } else if constexpr (W33I) {
        matches = SHEXP_T && shared ? q8_moe_shexp_t_mask((int) gridDim.z, 0) : q8_moe_w33i_matches(ids, ids_nb1, e);
        if (__ffsll(matches) - 1 != first) {
            return;
        }
    }

    const int q      = hlane & 3;
    const bool is_q1 = (q == 1);
    const int hb     = hlane & 1;
    const int bl_l   = hlane >> 1;   // 0..15
    const uint32_t sh = (q & 2) ? 0u : 2u;

    const size_t eoff = (size_t) ((uint64_t) (uint32_t) e * (uint64_t) wbytes);
    const q8m1_int4 rsrc = q8m1_make_rsrc(shared ? W_shared : W + eoff, wbytes);
    const int row_base = (int) blockIdx.x * 8 + half * 4;

    int hl = hlane;
    asm volatile("" : "+v"(hl));
    const uint32_t x4_off = q8m1_lane_x4_off(hl);

    uint32_t voff[NROW];
#pragma unroll
    for (int yi = 0; yi < NROW; ++yi) {
        const int row = row_base + yi;
        voff[yi] = (row < N) ? ((uint32_t) row * (uint32_t) (Q8HW_NBLK * 34) + x4_off) : Q8M1_OOB;
    }

    const int vec = src1_bcast ? tok : (tok * n_used + slot);
    const int32_t * aq_v = aq + (size_t) vec * (size_t) nblk_pad * 8;
    const float   * ad_v = ad + (size_t) vec * (size_t) nblk_pad;

    struct pair_regs {
        q8m1_int4 w[2];
        int       w4[2];
    };

    auto load_pair = [&](pair_regs & R, const int r0) __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int vx1 = is_q1 ? (int) voff[r0 + j] : (int) Q8M1_OOB;
            R.w[j]  = q8m1_buf_x4(rsrc, (int) voff[r0 + j], 0, AUX);
            R.w4[j] = q8m1_buf_x1(rsrc, vx1, 16, AUX);
        }
    };

    pair_regs R[2];
    q8m1_int4 a;
    float da;
    if constexpr (W18A && !W33I) {
        a  = *(const q8m1_int4 *) (aq_v + bl_l * 8 + hb * 4);
        da = ad_v[bl_l];
        __builtin_amdgcn_sched_barrier(0);
    }
    load_pair(R[0], 0);
    if constexpr (W18A && !W33I) {
        __builtin_amdgcn_sched_barrier(0);
    }
    load_pair(R[1], 2);
    if constexpr (!W18A && !W33I) {
        a  = *(const q8m1_int4 *) (aq_v + bl_l * 8 + hb * 4);
        da = ad_v[bl_l];
    }

    int entry = first;
    do {
        if constexpr (W33I) {
            tok = entry >> 3;
            slot = entry & 7;
            if constexpr (NW > 1) {
                q8_moe_w34d_pop(wide, entry);
            } else {
                matches &= matches - 1;
            }
            const int v = src1_bcast ? tok :
                SHEXP_T && shared ? (int) gridDim.z * n_used + tok : (tok * n_used + slot);
            a = *(const q8m1_int4 *) (aq + ((size_t) v * nblk_pad + bl_l) * 8 + hb * 4);
            da = ad[(size_t) v * nblk_pad + bl_l];
        }
        float acc[NROW] = { 0.0f, 0.0f, 0.0f, 0.0f };
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            q8m1_dot_row(R[0].w[j], R[0].w4[j], q, sh, a, da, acc[j]);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            q8m1_dot_row(R[1].w[j], R[1].w4[j], q, sh, a, da, acc[2 + j]);
        }

        q8m1_dpp_reduce2_half32(acc[0], acc[1]);
        q8m1_dpp_reduce2_half32(acc[2], acc[3]);

        if (hlane == 31) {
            float * o = (float *) (shared ? shared_dst + (SHEXP_T ? (size_t) tok * N * sizeof(float) : 0)
                                          : dst + (size_t) ((uint64_t) (uint32_t) tok * dst_nb2 +
                                                            (uint64_t) (uint32_t) slot * dst_nb1));
#pragma unroll
            for (int yi = 0; yi < NROW; ++yi) {
                const int row = row_base + yi;
                if (row < N) {
                    o[row] = acc[yi];
                }
            }
        }
        if constexpr (NW > 1) {
            entry = q8_moe_w34d_first(wide);
        } else if constexpr (W33I) {
            entry = __ffsll(matches) - 1;
        }
    } while (NW > 1 ? entry >= 0 : (W33I && matches != 0));
#else
    GGML_UNUSED_VARS(W, nblk_pad, N, wbytes, n_experts, aq, ad, src1_bcast,
        ids, n_used, ids_nb1, dst, dst_nb1, dst_nb2, W_shared, shared_dst);
    NO_DEVICE_CODE;
#endif
}
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_q8_m1_preq_claim(
        ggml_backend_cuda_context & ctx,
        const void * dst_data,
        const int nblk,
        int32_t ** out_aq,
        float ** out_ad) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q8_m1_preq_enabled() || ctx.curr_stream_no != 0 ||
            dst_data == nullptr || nblk <= 0 || (nblk & 31) != 0 ||
            (((uintptr_t) dst_data) & 15u) != 0) {
        return false;
    }
    // Under GGML_HIP_I8PC=1, 27B K=5120 weights use q8pc_direct_m1_* (not q8mf6_*_preq); skip emitting unused {aq, ad}.
    static const bool i8pc_on = ggml_c27r6_default_hip_i8pc(getenv("GGML_HIP_I8PC"));
    if (i8pc_on && nblk == 5120 / 32) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_CDNA2(cc)) {
        return false;
    }
    const size_t aq_bytes = ((size_t) nblk * 32u + 63u) & ~63u;
    const size_t ad_bytes = (size_t) nblk * sizeof(float);
    if (aq_bytes + ad_bytes > Q8_M1_PREQ_BYTES) {
        return false;
    }
    if (ctx.q8_m1_preq_buf == nullptr) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamGetCaptureInfo_v2(ctx.stream(), &cap, nullptr, nullptr, nullptr, nullptr) == hipSuccess &&
                cap == hipStreamCaptureStatusNone) {
            if (cudaMalloc(&ctx.q8_m1_preq_buf, q8_moe_preq_alloc_bytes()) != cudaSuccess) {
                (void) cudaGetLastError();
                ctx.q8_m1_preq_buf = nullptr;
                return false;
            }
            if (ggml_cuda_q8_moe_preq_emit_enabled()) {
                CUDA_CHECK(cudaMemsetAsync((char *) ctx.q8_m1_preq_buf + q8_m1_preq_capacity() + Q8_M1_PREQ_BYTES, 0,
                    Q8_MOE_PREQ_COUNTER_BYTES, ctx.stream()));
            }
        } else {
            return false;
        }
    }
    int32_t * aq = (int32_t *) ctx.q8_m1_preq_buf;
    float   * ad = (float *) ((char *) ctx.q8_m1_preq_buf + aq_bytes);
    ctx.q8_m1_preq_src_data  = dst_data;
    ctx.q8_m1_preq_src_bytes = (size_t) nblk * 32u * sizeof(float);
    ctx.q8_m1_preq_nblk      = nblk;
    ctx.q8_m1_preq_nblk_pad  = nblk;
    ctx.q8_m1_preq_nvec      = 1;
    ctx.q8_m1_preq_vstride   = 0u;
    ctx.q8_m1_preq_stream    = ctx.stream();
    ctx.q8_m1_preq_epoch     = ctx.graph_compute_epoch;
    *out_aq = aq;
    *out_ad = ad;
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst_data, nblk, out_aq, out_ad);
    return false;
#endif
}

bool ggml_cuda_q8_m1_preq_ensure(
        ggml_backend_cuda_context & ctx,
        const void * src_data,
        const int nblk,
        const int n_vecs,
        const uint32_t vec_stride_bytes,
        const int32_t ** out_aq,
        const float ** out_ad,
        int * out_nblk_pad,
        const bool allow_launch) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q8_m1_preq_enabled() || ctx.curr_stream_no != 0 ||
            src_data == nullptr || nblk <= 0 || n_vecs <= 0 ||
            (((uintptr_t) src_data) & 15u) != 0 || (n_vecs > 1 && (vec_stride_bytes & 15u) != 0)) {
        return false;
    }
    const uint32_t eff_stride = (n_vecs > 1) ? vec_stride_bytes : 0u;
    const int nblk_pad = (nblk + 31) & ~31;
    const size_t aq_bytes = ((size_t) n_vecs * (size_t) nblk_pad * 32u + 63u) & ~63u;
    const size_t ad_bytes = (size_t) n_vecs * (size_t) nblk_pad * sizeof(float);
    if (aq_bytes + ad_bytes > (q8_moe_preq_offset(nblk, n_vecs) ? Q8_M1_PREQ_BYTES : q8_m1_preq_capacity())) {
        return false;
    }
    const size_t offset = q8_moe_preq_offset(nblk, n_vecs);
    cudaStream_t stream = ctx.stream();
    const bool cache_hit =
        ctx.q8_m1_preq_buf      != nullptr &&
        ctx.q8_m1_preq_epoch    == ctx.graph_compute_epoch &&
        ctx.q8_m1_preq_stream   == stream &&
        ctx.q8_m1_preq_src_data == src_data &&
        ctx.q8_m1_preq_nblk     == nblk &&
        ctx.q8_m1_preq_nblk_pad == nblk_pad &&
        ctx.q8_m1_preq_nvec     == n_vecs &&
        ctx.q8_m1_preq_vstride  == eff_stride;

    if (!cache_hit) {
        if (!allow_launch) {
            return false;
        }
        if (ctx.q8_m1_preq_buf == nullptr) {
            hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
            if (hipStreamGetCaptureInfo_v2(stream, &cap, nullptr, nullptr, nullptr, nullptr) == hipSuccess &&
                    cap == hipStreamCaptureStatusNone) {
                if (cudaMalloc(&ctx.q8_m1_preq_buf, q8_moe_preq_alloc_bytes()) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ctx.q8_m1_preq_buf = nullptr;
                    return false;
                }
                if (ggml_cuda_q8_moe_preq_emit_enabled()) {
                    CUDA_CHECK(cudaMemsetAsync((char *) ctx.q8_m1_preq_buf + q8_m1_preq_capacity() + Q8_M1_PREQ_BYTES, 0,
                        Q8_MOE_PREQ_COUNTER_BYTES, stream));
                }
            } else {
                return false;
            }
        }
        int32_t * aq = (int32_t *) ((char *) ctx.q8_m1_preq_buf + offset);
        float   * ad = (float *) ((char *) ctx.q8_m1_preq_buf + offset + aq_bytes);
        const dim3 grid((unsigned) (nblk_pad >> 5), (unsigned) n_vecs, 1);
        q8_prequant_vecs_f32<<<grid, 256, 0, stream>>>(
            (const char *) src_data, eff_stride, nblk, nblk_pad, aq, ad);
        CUDA_CHECK(cudaGetLastError());

        const size_t vec_bytes = (size_t) nblk * 32u * sizeof(float);
        const size_t span_bytes = n_vecs > 1
            ? (size_t) (n_vecs - 1) * (size_t) eff_stride + vec_bytes
            : vec_bytes;
        ctx.q8_m1_preq_src_data  = src_data;
        ctx.q8_m1_preq_src_bytes = span_bytes;
        ctx.q8_m1_preq_nblk      = nblk;
        ctx.q8_m1_preq_nblk_pad  = nblk_pad;
        ctx.q8_m1_preq_nvec      = n_vecs;
        ctx.q8_m1_preq_vstride   = eff_stride;
        ctx.q8_m1_preq_stream    = stream;
        ctx.q8_m1_preq_epoch     = ctx.graph_compute_epoch;
    }
    *out_aq = (const int32_t *) ((const char *) ctx.q8_m1_preq_buf + offset);
    *out_ad = (const float *) ((const char *) ctx.q8_m1_preq_buf + offset + aq_bytes);
    if (out_nblk_pad != nullptr) {
        *out_nblk_pad = nblk_pad;
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, src_data, nblk, n_vecs, vec_stride_bytes, out_aq, out_ad, out_nblk_pad, allow_launch);
    return false;
#endif
}

bool ggml_cuda_q8_moe_pair_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(GGML_USE_HIP)
    q8moe_shape sh;
    if (dst == nullptr || !q8moe_check(src0, src1, ids, fusion, sh)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->ne[0] != sh.N || dst->ne[1] != sh.n_used || dst->ne[2] != sh.n_tokens ||
            dst->ne[3] != 1 || dst->nb[0] != sizeof(float) || (dst->nb[1] & 3) != 0 || (dst->nb[2] & 3) != 0 ||
            ((uintptr_t) dst->data & 3u) != 0) {
        return false;
    }
    const q8m1_cfg & cfg = q8m1_get_cfg();
    const int ncu = ggml_cuda_info().devices[ctx.device].nsm;
    cudaStream_t stream = ctx.stream();

    constexpr int YT = 2;
    const int  N          = (int) sh.N;
    const int  n_row_tiles = (int) ((sh.N + 4 * YT - 1) / (4 * YT));
    const char * W   = (const char *) src0->data;
    const char * Wg  = sh.fused ? (const char *) fusion->gate->data : W;
    // Device kernels derive the expert stride from wbytes (== nb02, enforced in q8moe_check) and use 32-bit
    // activation/dst strides; reject anything that would not fit.
    if (src1->nb[1] > 0xffffffffull || src1->nb[2] > 0xffffffffull ||
            dst->nb[1] > 0xffffffffull || dst->nb[2] > 0xffffffffull) {
        return false;
    }
    const uint32_t wbytes = (uint32_t) (sh.N * src0->nb[1]);
    const int    n_experts = (int) sh.n_experts;

    {
        static std::atomic<int64_t> n_calls{0};
        if (n_calls.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8_moe_pair: first call (n_tokens=%d, N=%d, K=%d, n_used=%d, fused=%d, %s)\n",
                (int) sh.n_tokens, N, (int) sh.K, (int) sh.n_used, sh.fused ? 1 : 0, q8_moe_pair_build_marker);
        }
    }

    // Wave 34D: one WG per (row tile, slot, token); the first route of each expert streams its weights for all its tokens.
    // If the prequantized activations are unavailable, the pair path below handles the same T <= 32.
    if (q8_moe_w34d_applies(sh) && (sh.src1_bcast || src1->nb[2] == (size_t) sh.n_used * src1->nb[1])) {
        const int      n_vecs  = (int) (sh.src1_bcast ? sh.n_tokens : sh.n_tokens * sh.n_used);
        const uint32_t vstride = (uint32_t) (sh.src1_bcast ? src1->nb[2] : src1->nb[1]);
        const int32_t * aq = nullptr;
        const float   * ad = nullptr;
        int nblk_pad = 0;
        if (ggml_cuda_q8_m1_preq_ensure(ctx, src1->data, sh.nblk, n_vecs, vstride, &aq, &ad, &nblk_pad, /*allow_launch =*/ true)) {
            const int bcast_i = sh.src1_bcast ? 1 : 0;
            const dim3 grid((unsigned) (sh.fused ? N : N / 8), (unsigned) sh.n_used, (unsigned) sh.n_tokens);
#define Q8MOE_W34D_LAUNCH(NW_) \
            if (sh.fused) { \
                q8_moe_m1_w64_preq<1, true, 0, false, true, NW_><<<grid, 64, 0, stream>>>(W, Wg, sh.nblk, nblk_pad, N, wbytes, n_experts, \
                    aq, ad, bcast_i, (const int32_t *) ids->data, (int) sh.n_used, (uint32_t) ids->nb[1], \
                    (char *) dst->data, (uint32_t) dst->nb[1], (uint32_t) dst->nb[2], nullptr, nullptr, nullptr); \
            } else { \
                q8_moe_m1_hw16_w64_preq<0, false, true, NW_><<<grid, 64, 0, stream>>>(W, nblk_pad, N, wbytes, n_experts, \
                    aq, ad, bcast_i, (const int32_t *) ids->data, (int) sh.n_used, (uint32_t) ids->nb[1], \
                    (char *) dst->data, (uint32_t) dst->nb[1], (uint32_t) dst->nb[2]); \
            }
            if (sh.n_tokens <= 16) { Q8MOE_W34D_LAUNCH(2) } else { Q8MOE_W34D_LAUNCH(4) }
#undef Q8MOE_W34D_LAUNCH
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }

    // Direct (compaction-free) path when expert reuse is tiny; GGML_HIP_MMID_Q8_DIRECT_MAX overrides the n_tokens cap.
    static const int direct_max_env = [] {
        const char * v = getenv("GGML_HIP_MMID_Q8_DIRECT_MAX");
        return v ? std::max(0, std::min(Q8MOE_MAX_TOKENS, atoi(v))) : -1;
    }();
    const bool direct = sh.n_tokens == 1 ||
        (direct_max_env >= 0 ? sh.n_tokens <= direct_max_env
                             : (sh.n_tokens <= 8 && sh.n_tokens * sh.n_used * 4 <= sh.n_experts));
    // GGML_HIP_MMID_Q8_PAIR_HW (default 1): half-wave packed K==512 unfused path (32 rows/CTA, zero idle lanes).
    static const bool hw16_env = [] {
        const char * v = getenv("GGML_HIP_MMID_Q8_PAIR_HW");
        return (v && *v) ? atoi(v) != 0 : true;
    }();
    const bool hw16 = hw16_env && !sh.fused && sh.nblk == Q8HW_NBLK;
    const int  n_row_tiles_hw = (int) ((sh.N + Q8HW_ROWS_CTA - 1) / Q8HW_ROWS_CTA);

    const int64_t total_tiles = sh.n_tokens * sh.n_used * (hw16 ? n_row_tiles_hw : n_row_tiles);
    const int occ_d = sh.fused ? 6 : 7;
    const int G_d   = (int) std::min<int64_t>(total_tiles, (int64_t) occ_d * ncu);
    if (direct && (uint64_t) G_d * (uint64_t) total_tiles < 0xffffffffull) {
        const uint32_t slot_stride = sh.src1_bcast ? 0 : (uint32_t) src1->nb[1];
        const bool slc = cfg.slc != 0;

        // WAVE 26A (GGML_HIP_Q8_MOE_W64: 0=off, 1=both [default], 2=non-hw16 only, 3=hw16 only):
        // 1-wave64 zero-LDS zero-barrier kernels reading L2-hot pre-quantized {aq, ad}.
        static const int moe_w64_mode = [] {
            const char * v = getenv("GGML_HIP_Q8_MOE_W64");
            return (v && *v) ? atoi(v) : 1;
        }();
        const bool w64_want = hw16 ? (moe_w64_mode == 1 || moe_w64_mode == 3)
                                   : (moe_w64_mode == 1 || moe_w64_mode == 2);
        const int  n_vecs       = sh.src1_bcast ? (int) sh.n_tokens : (int) (sh.n_tokens * sh.n_used);
        const bool stride_1d_ok = (sh.n_tokens == 1) || sh.src1_bcast || (src1->nb[2] == (size_t) sh.n_used * src1->nb[1]);
        const uint32_t vstride  = sh.src1_bcast ? (uint32_t) src1->nb[2] : (uint32_t) src1->nb[1];
        const int  yt_w64       = sh.fused ? 1 : YT;
        const int  gx_w64       = hw16 ? ((N + 7) / 8) : ((N + yt_w64 - 1) / yt_w64);
        const bool q4_batch = ggml_q4_wave3b_moe_preq(sh.n_tokens, sh.n_used, sh.K, sh.N, sh.fused);
        if (w64_want && n_vecs <= (q4_batch ? 64 : 16) && stride_1d_ok &&
                gx_w64 > 0 && gx_w64 <= 65535 && sh.n_used <= 65535 && sh.n_tokens <= 65535) {
            const int32_t * aq = nullptr;
            const float   * ad = nullptr;
            int nblk_pad = 0;
            static const bool wave2b = [] {
                const char * v = getenv("GGML_HIP_Q4_WAVE2B");
                return v == nullptr || atoi(v) != 0;
            }();
            const bool qwen4_shape = q4_batch || (sh.n_tokens == 1 && sh.n_used == 8 &&
                ((sh.fused && sh.K == 2048 && sh.N == 512) || (!sh.fused && sh.K == 512 && sh.N == 2048)));
            const bool allow_launch = wave2b && qwen4_shape && ctx.q8_m1_preq_buf != nullptr;
            if (ggml_cuda_q8_m1_preq_ensure(ctx, src1->data, sh.nblk, n_vecs, vstride, &aq, &ad, &nblk_pad, allow_launch)) {
                const bool w33i = q8_moe_w33i_enabled() && qwen4_shape && (sh.fused || hw16) &&
                    sh.n_experts == 256 && sh.n_used == 8 && sh.n_tokens <= 8;
                const bool w34a = q8_moe_w34a_mode() >= (sh.fused ? 2 : 1);
                const bool w33i_reuse = w33i && sh.n_tokens >= (w34a ? 2 : 4);
                // Low-reuse loads bypass L1; SLC additionally requests non-temporal loads.
                const dim3 grid_w64((unsigned) gx_w64, (unsigned) sh.n_used, (unsigned) sh.n_tokens);
                const int bcast_i = sh.src1_bcast ? 1 : 0;
                // WAVE 19C (GGML_HIP_MOE_T28_W19C, default 1): reuse the compiled Wave 18A early activation
                // staging for batched T=2..8 only on the exact q4_batch shapes (up: K=2048/nblk=64; down: hw16 nblk=16).
                static const bool w19c = q8m1_env_int("GGML_HIP_MOE_T28_W19C", 1) != 0;
                const bool w19c_up = w19c && q4_batch && sh.n_tokens > 1 && sh.fused && sh.nblk == 64 && sh.K == 2048 && N == 512;
                const bool w19c_dn = w19c && q4_batch && sh.n_tokens > 1 && hw16 && sh.nblk == Q8HW_NBLK && sh.K == 512 && N == 2048;
                if (hw16) {
#define Q8MOE_HW_W64_LAUNCH(A_, P_, I_) \
                    q8_moe_m1_hw16_w64_preq<A_, P_, I_><<<grid_w64, 64, 0, stream>>>(W, nblk_pad, N, wbytes, n_experts, \
                        aq, ad, bcast_i, (const int32_t *) ids->data, (int) sh.n_used, (uint32_t) ids->nb[1], \
                        (char *) dst->data, (uint32_t) dst->nb[1], (uint32_t) dst->nb[2])
                    if (w33i_reuse) { Q8MOE_HW_W64_LAUNCH(0, false, true); }
                    else if (w33i) { if (slc) { Q8MOE_HW_W64_LAUNCH(3, true, false); } else { Q8MOE_HW_W64_LAUNCH(1, true, false); } }
                    else if (w19c_dn) { if (slc) { Q8MOE_HW_W64_LAUNCH(2, true, false); } else { Q8MOE_HW_W64_LAUNCH(0, true, false); } }
                    else         { if (slc) { Q8MOE_HW_W64_LAUNCH(2, false, false); } else { Q8MOE_HW_W64_LAUNCH(0, false, false); } }
#undef Q8MOE_HW_W64_LAUNCH
                    CUDA_CHECK(cudaGetLastError());
                    return true;
                }
                int32_t * emit_aq = nullptr;
                float * emit_ad = nullptr;
                unsigned * emit_count = nullptr;
                const bool emit = ggml_cuda_q8_moe_preq_emit_enabled() && sh.fused &&
                    sh.n_tokens == 1 && sh.n_used == 8 && sh.K == 2048 && N == 512 &&
                    (((uintptr_t) dst->data & 15u) == 0) && dst->nb[1] >= 512 * sizeof(float) &&
                    (dst->nb[1] & 15u) == 0;
                if (emit) {
                    emit_aq = (int32_t *) ((char *) ctx.q8_m1_preq_buf + q8_m1_preq_capacity());
                    emit_ad = (float *) (emit_aq + 8 * 32 * 8);
                    emit_count = (unsigned *) ((char *) ctx.q8_m1_preq_buf + q8_m1_preq_capacity() + Q8_M1_PREQ_BYTES);
                }
#define Q8MOE_W64_LAUNCH(Y_, F_, A_, P_, I_) \
                q8_moe_m1_w64_preq<Y_, F_, A_, P_, I_><<<grid_w64, 64, 0, stream>>>(W, Wg, sh.nblk, nblk_pad, N, wbytes, n_experts, \
                    aq, ad, bcast_i, (const int32_t *) ids->data, (int) sh.n_used, (uint32_t) ids->nb[1], \
                    (char *) dst->data, (uint32_t) dst->nb[1], (uint32_t) dst->nb[2], emit_aq, emit_ad, emit_count)
                if (w33i_reuse) { Q8MOE_W64_LAUNCH(1, true, 0, false, true); }
                else if (w33i) { if (slc) { Q8MOE_W64_LAUNCH(1, true, 3, true, false); } else { Q8MOE_W64_LAUNCH(1, true, 1, true, false); } }
                else if (sh.fused && w19c_up) { if (slc) { Q8MOE_W64_LAUNCH(1, true, 2, true, false); } else { Q8MOE_W64_LAUNCH(1, true, 0, true, false); } }
                else if (sh.fused) { if (slc) { Q8MOE_W64_LAUNCH(1, true, 2, false, false); } else { Q8MOE_W64_LAUNCH(1, true, 0, false, false); } }
                else          { if (slc) { Q8MOE_W64_LAUNCH(YT, false, 2, false, false); } else { Q8MOE_W64_LAUNCH(YT, false, 0, false, false); } }
#undef Q8MOE_W64_LAUNCH
                CUDA_CHECK(cudaGetLastError());
                if (emit) {
                    ctx.q8_m1_preq_src_data = dst->data;
                    ctx.q8_m1_preq_src_bytes = 7 * dst->nb[1] + 512 * sizeof(float);
                    ctx.q8_m1_preq_nblk = 16;
                    ctx.q8_m1_preq_nblk_pad = 32;
                    ctx.q8_m1_preq_nvec = 8;
                    ctx.q8_m1_preq_vstride = (uint32_t) dst->nb[1];
                    ctx.q8_m1_preq_stream = stream;
                    ctx.q8_m1_preq_epoch = ctx.graph_compute_epoch;
                }
                return true;
            }
        }

        if (hw16) {
#define Q8MOE_HW_M1_LAUNCH(A_) \
            q8_moe_m1_hw16_gemv<A_><<<G_d, Q8M1_NT, 0, stream>>>(W, N, wbytes, n_experts, \
                (const char *) src1->data, slot_stride, (const int32_t *) ids->data, (int) sh.n_used, (uint32_t) total_tiles, \
                (char *) dst->data, (uint32_t) dst->nb[1], (uint32_t) src1->nb[2], \
                (uint32_t) ids->nb[1], (uint32_t) dst->nb[2])
            if (slc) { Q8MOE_HW_M1_LAUNCH(2); } else { Q8MOE_HW_M1_LAUNCH(0); }
#undef Q8MOE_HW_M1_LAUNCH
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
#define Q8MOE_M1_LAUNCH(F_, A_) \
        q8_moe_m1_gemv<YT, F_, A_><<<G_d, Q8M1_NT, 0, stream>>>(W, Wg, sh.nblk, N, wbytes, n_experts, \
            (const char *) src1->data, slot_stride, (const int32_t *) ids->data, (int) sh.n_used, (uint32_t) total_tiles, \
            (char *) dst->data, (uint32_t) dst->nb[1], (uint32_t) src1->nb[2], \
            (uint32_t) ids->nb[1], (uint32_t) dst->nb[2])
        if (sh.fused) { if (slc) { Q8MOE_M1_LAUNCH(true, 2); } else { Q8MOE_M1_LAUNCH(true, 0); } }
        else          { if (slc) { Q8MOE_M1_LAUNCH(false, 2); } else { Q8MOE_M1_LAUNCH(false, 0); } }
#undef Q8MOE_M1_LAUNCH
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    ggml_cuda_pool_alloc<char> fallback(ctx.pool());
    const mmid_compact_pair * pairs = nullptr;
    const uint32_t * n_pairs = nullptr;
    int max_pairs = 0;
    if (!ggml_cuda_mmid_compact_get_pairs(ctx, ids, n_experts, (int) sh.n_tokens, (int) sh.n_used,
            (int) (ids->nb[1] / sizeof(int32_t)), fallback, stream, &pairs, &n_pairs, &max_pairs)) {
        return false;
    }
    const int occ = sh.fused ? 4 : 6;
    const int64_t pair_row_tiles = hw16 ? n_row_tiles_hw : n_row_tiles;
    const int G   = (int) std::min<int64_t>((int64_t) max_pairs * pair_row_tiles, (int64_t) occ * ncu);
    if ((uint64_t) G * (uint64_t) max_pairs * (uint64_t) pair_row_tiles >= 0xffffffffull) {
        return false;
    }
    const bool slc = cfg.slc != 0;
    ggml_cuda_zero_negative_mmid_rows(ids, dst, stream); // compacted: negative IDs get no pair
    if (hw16) {
#define Q8MOE_HW_PAIR_LAUNCH(A_) \
        q8_moe_pair_hw16_gemv<A_><<<G, Q8M1_NT, 0, stream>>>(W, N, wbytes, n_experts, \
            (const char *) src1->data, sh.src1_bcast ? 0u : (uint32_t) src1->nb[1], (uint32_t) src1->nb[2], pairs, n_pairs, \
            (char *) dst->data, (uint32_t) dst->nb[1], (uint32_t) dst->nb[2])
        if (slc) { Q8MOE_HW_PAIR_LAUNCH(2); } else { Q8MOE_HW_PAIR_LAUNCH(0); }
#undef Q8MOE_HW_PAIR_LAUNCH
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
#define Q8MOE_PAIR_LAUNCH(F_, A_) \
    q8_moe_pair_gemv<YT, F_, A_><<<G, Q8M1_NT, 0, stream>>>(W, Wg, sh.nblk, N, wbytes, n_experts, \
        (const char *) src1->data, sh.src1_bcast ? 0u : (uint32_t) src1->nb[1], (uint32_t) src1->nb[2], pairs, n_pairs, \
        (char *) dst->data, (uint32_t) dst->nb[1], (uint32_t) dst->nb[2])
    if (sh.fused) { if (slc) { Q8MOE_PAIR_LAUNCH(true, 2); } else { Q8MOE_PAIR_LAUNCH(true, 0); } }
    else          { if (slc) { Q8MOE_PAIR_LAUNCH(false, 2); } else { Q8MOE_PAIR_LAUNCH(false, 0); } }
#undef Q8MOE_PAIR_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, fusion);
    return false;
#endif
}

bool ggml_cuda_q8_moe_shexp9_enabled() {
#if defined(GGML_USE_HIP)
    static const bool enabled = q8m1_env_int("GGML_HIP_MOE_SHEXP9", 1) != 0;
    return enabled && ggml_cuda_q8_m1_preq_enabled() && ggml_cuda_q8_moe_preq_emit_enabled();
#else
    return false;
#endif
}

bool ggml_cuda_q8_moe_shexp9_try(ggml_backend_cuda_context & ctx,
        ggml_tensor * routed, ggml_tensor * shared, bool up) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q8_moe_shexp9_enabled() || ctx.curr_stream_no != 0 || !ctx.q8_m1_preq_buf) {
        return false;
    }
    const ggml_tensor * rm = up ? routed->src[1] : routed;
    const ggml_tensor * sm = up ? shared->src[1] : shared;
    ggml_cuda_mm_fusion_args_host fusion{};
    if (up) {
        fusion.gate = routed->src[0]->src[0];
        fusion.glu_op = GGML_GLU_OP_SWIGLU;
    }
    q8moe_shape sh;
    if (!q8moe_check(rm->src[0], rm->src[1], rm->src[2], up ? &fusion : nullptr, sh) ||
            sh.n_tokens != 1 || sh.n_used != 8 || sh.K != (up ? 2048 : 512) ||
            sh.N != (up ? 512 : 2048) || (up && !sh.src1_bcast)) {
        return false;
    }
    auto dense_ok = [](const ggml_tensor * w, int k, int n) {
        return w && w->type == GGML_TYPE_Q8_0 && w->ne[0] == k && w->ne[1] == n &&
            w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) &&
            !ggml_cuda_q8ip_is_packed(w) && ((uintptr_t) w->data & 3u) == 0;
    };
    if (ggml_cuda_q8ip_is_packed(rm->src[0]) ||
            (up && ggml_cuda_q8ip_is_packed(fusion.gate)) ||
            !dense_ok(sm->src[0], sh.K, sh.N) ||
            (up && (!dense_ok(shared->src[0]->src[0], sh.K, sh.N) ||
                    sm->src[1]->data != rm->src[1]->data)) ||
            routed->type != GGML_TYPE_F32 || shared->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared) ||
            ggml_nelements(routed) != sh.N * 8 || ggml_nelements(shared) != sh.N ||
            ((uintptr_t) routed->data & 15u) || ((uintptr_t) shared->data & 15u)) {
        return false;
    }
    const int32_t * aq = nullptr;
    const float * ad = nullptr;
    int pad = 0;
    // Down must consume all nine vectors emitted by the immediately preceding fused up.
    if (!ggml_cuda_q8_m1_preq_ensure(ctx, rm->src[1]->data, sh.nblk, up ? 1 : 9,
            up ? 0 : (uint32_t) rm->src[1]->nb[1], &aq, &ad, &pad, up)) {
        return false;
    }
    const char * W = (const char *) rm->src[0]->data;
    const char * S = (const char *) sm->src[0]->data;
    const uint32_t bytes = (uint32_t) (sh.N * rm->src[0]->nb[1]);
    const int32_t * ids = (const int32_t *) rm->src[2]->data;
    const uint32_t ids_stride = (uint32_t) rm->src[2]->nb[1];
    const int aux = q8m1_get_cfg().slc ? 2 : 0;
    const bool w33i = q8_moe_w33i_enabled() && sh.n_experts == 256;
    static const bool w18a = q8m1_env_int("GGML_HIP_MOE_W18A", 1) != 0;
    if (up) {
        int32_t * eq = (int32_t *) ((char *) ctx.q8_m1_preq_buf + q8_m1_preq_capacity());
        float * ed = (float *) (eq + 9 * 32 * 8);
        unsigned * ec = (unsigned *) ((char *) ctx.q8_m1_preq_buf + q8_m1_preq_capacity() + Q8_M1_PREQ_BYTES);
        const dim3 grid(512, 9, 1);
#define SHEXP9_UP(A, P) \
        q8_moe_m1_w64_preq<1, true, A, P><<<grid, 64, 0, ctx.stream()>>>(W, \
            (const char *) fusion.gate->data, 64, pad, 512, bytes, sh.n_experts, aq, ad, 1, \
            ids, 8, ids_stride, (char *) routed->data, routed->nb[1], routed->nb[2], eq, ed, ec, \
            S, (const char *) shared->src[0]->src[0]->data, (char *) shared->data)
        if (w33i) {
            if (aux) { SHEXP9_UP(3, true); } else { SHEXP9_UP(1, true); }
        } else if (w18a) {
            if (aux) { SHEXP9_UP(2, true); } else { SHEXP9_UP(0, true); }
        } else {
            if (aux) { SHEXP9_UP(2, false); } else { SHEXP9_UP(0, false); }
        }
#undef SHEXP9_UP
        ctx.q8_m1_preq_src_data = routed->data;
        ctx.q8_m1_preq_src_bytes = ggml_nbytes(routed);
        ctx.q8_m1_preq_nblk = 16;
        ctx.q8_m1_preq_nblk_pad = 32;
        ctx.q8_m1_preq_nvec = 9;
        ctx.q8_m1_preq_vstride = routed->nb[1];
        ctx.q8_m1_preq_stream = ctx.stream();
        ctx.q8_m1_preq_epoch = ctx.graph_compute_epoch;
    } else {
        const dim3 grid(256, 9, 1);
#define SHEXP9_DOWN(A, P) \
        q8_moe_m1_hw16_w64_preq<A, P><<<grid, 64, 0, ctx.stream()>>>(W, pad, 2048, bytes, \
            sh.n_experts, aq, ad, 0, ids, 8, ids_stride, (char *) routed->data, \
            routed->nb[1], routed->nb[2], S, (char *) shared->data)
        if (w33i) {
            if (aux) { SHEXP9_DOWN(3, true); } else { SHEXP9_DOWN(1, true); }
        } else if (w18a) {
            if (aux) { SHEXP9_DOWN(2, true); } else { SHEXP9_DOWN(0, true); }
        } else {
            if (aux) { SHEXP9_DOWN(2, false); } else { SHEXP9_DOWN(0, false); }
        }
#undef SHEXP9_DOWN
        ctx.q8_m1_preq_invalidate();
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, routed, shared, up);
    return false;
#endif
}

bool ggml_cuda_q8_moe_shexp_allows_t(const int64_t n_tokens) {
#if defined(GGML_USE_HIP)
    const int mode = q8_moe_shexp_t_mode();
    const int min_t = mode == 3 ? 5 : 2;
    const int max_t = mode == 1 ? 8 : 32;
    return mode != 0 && n_tokens >= min_t && n_tokens <= max_t;
#else
    GGML_UNUSED(n_tokens);
    return false;
#endif
}

bool ggml_cuda_q8_moe_shexp_t_supported(const int64_t n_tokens) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q8_moe_shexp_allows_t(n_tokens) || !ggml_cuda_q8_moe_shexp9_enabled()) {
        return false;
    }
    if (n_tokens <= 8) {
        return q8_moe_w33i_enabled() && (n_tokens >= 4 || q8_moe_w34a_mode() >= 2);
    }
    return n_tokens <= q8_moe_w34d_max_tokens();
#else
    GGML_UNUSED(n_tokens);
    return false;
#endif
}

bool ggml_cuda_q8_moe_shexp_t_try(ggml_backend_cuda_context & ctx,
        ggml_tensor * routed, ggml_tensor * shared, const bool up) {
#if defined(GGML_USE_HIP)
    // The buffer is only allocated outside HIP graph capture (ggml_cuda_q8_m1_preq_prepare).
    if (ctx.curr_stream_no != 0 || ctx.q8_m1_preq_buf == nullptr) {
        return false;
    }
    const ggml_tensor * rm = up ? routed->src[1] : routed;
    const ggml_tensor * sm = up ? shared->src[1] : shared;
    const ggml_tensor * rx = rm->src[1];
    const ggml_tensor * sx = sm->src[1];
    ggml_cuda_mm_fusion_args_host fusion{};
    if (up) {
        fusion.gate   = routed->src[0]->src[0];
        fusion.glu_op = GGML_GLU_OP_SWIGLU;
    }
    const int K = up ? 2048 : 512;
    const int N = up ? 512 : 2048;
    q8moe_shape sh;
    if (!q8moe_check(rm->src[0], rx, rm->src[2], up ? &fusion : nullptr, sh) ||
            !ggml_cuda_q8_moe_shexp_t_supported(sh.n_tokens) ||
            sh.n_used != 8 || sh.n_experts != 256 || sh.K != K || sh.N != N || sh.src1_bcast != up) {
        return false;
    }
    const int T = (int) sh.n_tokens;
    auto weight_ok = [&](const ggml_tensor * w) {
        return w->type == GGML_TYPE_Q8_0 && w->ne[0] == K && w->ne[1] == N && w->ne[2] == 1 && w->ne[3] == 1 &&
            ggml_is_contiguous(w) && !ggml_cuda_q8ip_is_packed(w) && ((uintptr_t) w->data & 3u) == 0;
    };
    auto f32_ok = [](const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == 1 &&
            ggml_is_contiguous(t) && ((uintptr_t) t->data & 15u) == 0;
    };
    if (ggml_cuda_q8ip_is_packed(rm->src[0]) || (up && ggml_cuda_q8ip_is_packed(fusion.gate)) ||
            !weight_ok(sm->src[0]) || (up && !weight_ok(shared->src[0]->src[0])) ||
            !f32_ok(rx, K, up ? 1 : 8, T) || !f32_ok(sx, K, T, 1) || (up && rx->data != sx->data) ||
            !f32_ok(routed, N, 8, T) || !f32_ok(shared, N, T, 1)) {
        return false;
    }
    const char * rd = (const char *) routed->data;
    const char * sd = (const char *) shared->data;
    if (rd < sd + ggml_nbytes(shared) && sd < rd + ggml_nbytes(routed)) {
        return false;
    }

    cudaStream_t    stream = ctx.stream();
    const int32_t * aq     = nullptr;
    const float   * ad     = nullptr;
    int             pad    = 32;
    if (up) {
        if (!ggml_cuda_q8_m1_preq_ensure(ctx, rx->data, K / 32, T, (uint32_t) rx->nb[2], &aq, &ad, &pad)) {
            return false;
        }
    } else {
        if (q8_moe_down_preq_bytes(T, 9) > q8_m1_preq_capacity()) {
            return false;
        }
        int32_t * eq = (int32_t *) ctx.q8_m1_preq_buf;
        float   * ed = (float *) (eq + (size_t) 9 * T * pad * 8);
        ctx.q8_m1_preq_invalidate(); // overwrites whatever the cache described
        q8_prequant_moe_shexp_f32<<<dim3(1, 9 * T, 1), 256, 0, stream>>>(
            (const float *) rx->data, (const float *) sx->data, 8 * T, eq, ed);
        CUDA_CHECK(cudaGetLastError());
        aq = eq;
        ad = ed;
    }

    const char    * W       = (const char *) rm->src[0]->data;
    const char    * S       = (const char *) sm->src[0]->data;
    const uint32_t  wbytes  = (uint32_t) (N * rm->src[0]->nb[1]);
    const int32_t * ids     = (const int32_t *) rm->src[2]->data;
    const uint32_t  ids_nb1 = (uint32_t) rm->src[2]->nb[1];
    const dim3      grid(up ? N : N / 8, 9, T);
#define SHEXP_T_LAUNCH(NW_) \
    if (up) { \
        q8_moe_m1_w64_preq<1, true, 0, false, true, NW_, true><<<grid, 64, 0, stream>>>(W, (const char *) fusion.gate->data, \
            K / 32, pad, N, wbytes, 256, aq, ad, 1, ids, 8, ids_nb1, \
            (char *) routed->data, (uint32_t) routed->nb[1], (uint32_t) routed->nb[2], nullptr, nullptr, nullptr, \
            S, (const char *) shared->src[0]->src[0]->data, (char *) shared->data); \
    } else { \
        q8_moe_m1_hw16_w64_preq<0, false, true, NW_, true><<<grid, 64, 0, stream>>>(W, pad, N, wbytes, 256, \
            aq, ad, 0, ids, 8, ids_nb1, (char *) routed->data, (uint32_t) routed->nb[1], (uint32_t) routed->nb[2], \
            S, (char *) shared->data); \
    }
    if (T <= 8) { SHEXP_T_LAUNCH(1) } else if (T <= 16) { SHEXP_T_LAUNCH(2) } else { SHEXP_T_LAUNCH(4) }
#undef SHEXP_T_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, routed, shared, up);
    return false;
#endif
}

#include "q4k-moe-w40.cuh"
#include "q38fn-moe-w41.cuh"
