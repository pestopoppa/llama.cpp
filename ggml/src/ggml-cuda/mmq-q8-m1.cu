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
#include "q8m1-gemv-plan.h"
#include "unary.cuh"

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
template <int YT, bool FUSED_SWIGLU, int AUX>
static __global__ void __launch_bounds__(Q8M1_NT, (FUSED_SWIGLU || YT == 4) ? 6 : 8)
q8m1_gemv(const char * __restrict__ W, const char * __restrict__ W_gate,
          const int nb01, const int nblk, const int N, const uint32_t wbytes,
          const float * __restrict__ y, const int n_wg_tiles, const int n_rnd,
          const float * x_bias, float * dst) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    static_assert(YT == 2 || (YT == 4 && !FUSED_SWIGLU), "q8m1_gemv supports YT=2|4 (YT=2 for fused SwiGLU)");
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
        } else {
            q8m1_dpp_reduce2(acc[0], acc[1]);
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
        const bool any_other = fusion->gate_bias != nullptr ||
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
        if (cfg.slc != 0) {
            q8m1_gemv<2, true, 2><<<plan.G, Q8M1_NT, 0, stream>>>(
                W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, nullptr, d);
        } else {
            q8m1_gemv<2, true, 0><<<plan.G, Q8M1_NT, 0, stream>>>(
                W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, nullptr, d);
        }
    } else if (plan.yt == 4) {
        if (cfg.slc != 0) {
            q8m1_gemv<4, false, 2><<<plan.G, Q8M1_NT, 0, stream>>>(
                W, Wg, nb01, plan.nblk, N, plan.wbytes, y, plan.n_wg_tiles, plan.n_rnd, xb, d);
        } else {
            q8m1_gemv<4, false, 0><<<plan.G, Q8M1_NT, 0, stream>>>(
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
