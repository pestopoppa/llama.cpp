#pragma once
// Q8-BW-ROOFLINE-M1: shared host+device planner & quad-pair offset math for the gfx90a
// 8-WG/CU fused-quantize full-coalesced M=1 Q8_0 GEMV + SwiGLU kernel (mmq-q8-m1.cu).
//
// Why this exists:
//   - On C27-r3 (dc7f6eb49), M=1 Q8_0 decode runs quantize_q8_1_1d (5.9% of decode kernel time:
//     scalar float load, 3 ds_swizzle stalls, 2 IEEE divides, 1-byte stores) followed by
//     mul_mat_vec_q<Q8_0, 1, eight_warp> (~70.2% of 1,638 GB/s HBM peak: 37.5% dead warps on K=5120,
//     unaligned 2-B global_load_dwordx4 + separate global_load_ushort scale loads, 7-14 KB LDS
//     cross-warp reduce + 8-warp barrier, zero K-loop prefetch).
//   - q8m1_gemv fuses float4-DPP activation quantization directly into an 8,064 B static LDS page
//     (K_PAGE = 224 Q8_0 blocks = 7,168 floats -> 8 WGs/CU = 32 waves/CU = 8 waves/SIMD, ZERO
//     quantize_q8_1 launch, ZERO barriers in the streaming loop for K <= 7,168).
//   - Weight streaming uses exact 68-B block-pair quad-lane loads: 1 aligned buffer_load_dwordx4
//     (64 B/quad) + 1 masked 16-lane buffer_load_dword (4 B bridge) = 1.000x zero-overfetch, ZERO
//     buffer_load_ushort scale loads, 1-cycle DPP quad_perm scale/tail broadcast, P=2 ping-pong
//     software prefetch (zero register copies), and interleaved 64-lane DPP reduction (zero s_nop,
//     zero atomics, 100% bit-exact deterministic).

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define Q8M1_HD __host__ __device__ __forceinline__
#else
#define Q8M1_HD static inline
#endif

#define Q8M1_NWAVES 4                              // 4 waves/WG = 256 threads
#define Q8M1_NT     (Q8M1_NWAVES * 64)             // 256 threads/WG
#define Q8M1_KPAGE  224                            // 224 Q8_0 blocks = 7,168 floats (7 * 32 blocks)
#define Q8M1_LDS_Q  (Q8M1_KPAGE * 32)              // 7,168 B int8 quantized activations
#define Q8M1_LDS_D  (Q8M1_KPAGE * 4)               // 896 B f32 block scales (higher prec than fp16 q8_1)
#define Q8M1_LDS_B  (Q8M1_LDS_Q + Q8M1_LDS_D)      // 8,064 B <= 8,192 B -> 8 WGs/CU (32 waves/CU)
#define Q8M1_OOB    0x80000000u                    // > any eligible wbytes (< 0x7fff0000); never wraps

// Within a 32-block (1,088 B = 16 pairs x 68 B) wave step, lane l = 4*m + q (m in 0..15, q in 0..3):
//   q=0: bytes 68*m +  0 .. +15  [d0 | qs0[0..13]]
//   q=1: bytes 68*m + 16 .. +31  [qs0[14..29]]  (+ 4-B bridge at 68*m + 32: [qs0[30..31] | d1])
//   q=2: bytes 68*m + 36 .. +51  [qs1[0..15]]
//   q=3: bytes 68*m + 52 .. +67  [qs1[16..31]]
Q8M1_HD uint32_t q8m1_lane_x4_off(const int lane) {
    const uint32_t m = (uint32_t) (lane >> 2);
    const uint32_t q = (uint32_t) (lane & 3);
    return m * 68u + q * 16u + ((q & 2u) ? 4u : 0u);
}

Q8M1_HD uint32_t q8m1_lane_x1_off(const int lane) {
    const uint32_t m = (uint32_t) (lane >> 2);
    const uint32_t q = (uint32_t) (lane & 3);
    return (q == 1u) ? (m * 68u + 32u) : Q8M1_OOB;
}

struct q8m1_launch_plan {
    bool     eligible;
    int      yt;          // output rows per wave: 2 (N<=8192 or fused SwiGLU) or 4 (N>8192 non-fused)
    int      nblk;        // K / 32 (always even since K % 64 == 0)
    int      n_wg_tiles;  // ceil(N / (4 * yt))
    int      G;           // launched WGs: min(n_wg_tiles, max_wgs)
    int      n_rnd;       // uniform rounds per WG: ceil(n_wg_tiles / G)
    uint32_t wbytes;      // N * nb01
};

static inline q8m1_launch_plan q8m1_make_plan(
        const int64_t ne00, const int64_t ne01, const int64_t nb01, const uintptr_t w_addr,
        const uintptr_t gate_addr, const bool has_gate, const uintptr_t y_addr,
        const int ncu, const bool enabled, const int yt_override) {
    q8m1_launch_plan p{};
    p.eligible = false;
    if (!enabled || ne00 < 64 || (ne00 % 64) != 0 || ne01 <= 0) {
        return p;
    }
    const int64_t nblk = ne00 / 32;
    const int64_t expected_nb01 = nblk * 34;
    if (nb01 != expected_nb01 || (nb01 & 3) != 0) {
        return p;
    }
    if ((w_addr & 3u) != 0 || (y_addr & 15u) != 0) {
        return p;
    }
    if (has_gate && (gate_addr & 3u) != 0) {
        return p;
    }
    const int64_t wbytes = ne01 * nb01;
    // Keep wbytes + soff strictly < 0x7fff0000 so Q8M1_OOB + soff never wraps uint32 and always traps OOB.
    if (wbytes <= 0 || wbytes >= 0x7fff0000ll - nb01) {
        return p;
    }
    int yt = has_gate ? (ne01 <= 1024 ? 1 : 2) : (ne01 > 8192 ? 4 : (ne01 <= 512 ? 1 : 2));
    if (!has_gate && (yt_override == 1 || yt_override == 2 || yt_override == 4)) {
        yt = yt_override;
    }
    const int64_t rows_per_wg    = (int64_t) Q8M1_NWAVES * yt;
    const int64_t n_wg_tiles     = (ne01 + rows_per_wg - 1) / rows_per_wg;
    const int     occ_wgs        = ((has_gate && yt >= 2) || yt == 4) ? 6 : 8;
    const int     resident_wgs   = occ_wgs * (ncu > 0 ? ncu : 1);
    const int64_t persist_thresh = (int64_t) 4 * resident_wgs;
    // Launch 1 WG per tile for all standard transformer layers (dynamic HW load balance, zero tail cliff);
    // switch to persistent LDS-cached rounds for huge vocab projections (lm_head) to amortize quantization.
    const int     G              = (int) (n_wg_tiles <= persist_thresh ? n_wg_tiles : resident_wgs);
    const int     n_rnd          = (int) ((n_wg_tiles + G - 1) / G);

    p.eligible   = true;
    p.yt         = yt;
    p.nblk       = (int) nblk;
    p.n_wg_tiles = (int) n_wg_tiles;
    p.G          = G;
    p.n_rnd      = n_rnd;
    p.wbytes     = (uint32_t) wbytes;
    return p;
}

// Q8-BW-ROOFLINE-M1-V2-BIAS: eligibility guard for fusing 1D contiguous F32 MUL_MAT+ADD residual/bias
// (eliminating the 18.88% tg32 fallthrough on 27B ffn_down + attn_out residual adds).
static inline bool q8m1_bias_fusion_eligible(
        const bool      bias_enabled,
        const bool      has_gate,
        const bool      has_x_bias,
        const bool      x_bias_f32_cont_same_shape,
        const uintptr_t x_bias_addr,
        const bool      any_other_fusion) {
    if (any_other_fusion) {
        return false;
    }
    if (!has_x_bias) {
        return true;
    }
    return bias_enabled && !has_gate && x_bias_f32_cont_same_shape && ((x_bias_addr & 3u) == 0u);
}

// Q8-BW-HYBRID-M1-MF6: precedence guard for dispatching M==1 natural-Q8_0 q8m1_gemv ahead of Q8_MF
// (GGML_HIP_Q8_MF=1..6) on CDNA2. Default ON (=1) when GGML_HIP_Q8_M1_OPT is enabled; setting
// GGML_HIP_Q8_M1_BEFORE_MF=0 (or GGML_HIP_Q8_M1_OPT=0) restores exact C27-r4 precedence.
// In-place stage-packed weights (is_q8ip_packed) are never sent to natural-layout q8m1_gemv;
// M >= 2 continues routing to Q8_MF / Q8_WVSK unchanged.
static inline bool q8m1_should_dispatch_before_mf(
        const int64_t ne11,
        const bool    m1_opt_enabled,
        const bool    m1_before_mf_env,
        const bool    is_cdna2,
        const bool    is_q8ip_packed) {
    return ne11 == 1 && m1_opt_enabled && m1_before_mf_env && is_cdna2 && !is_q8ip_packed;
}
