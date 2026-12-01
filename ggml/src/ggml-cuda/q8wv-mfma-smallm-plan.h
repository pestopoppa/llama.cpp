#pragma once
// Q8-BW-ROOFLINE-SMALLM28: shared host+device planner & index math for the gfx90a 4-WG/CU
// low-LDS (13,056 B) natural-Q8_0 int8 MFMA kernel (q8wv_mul_mat_mfma8, M = 2..8) in mmq-q8-wvsk.cu.
//
// Why this exists:
//   - On C27-r3 (dc7f6eb49), M=2..4 dense Q8_0 hits mul_mat_vec_q (8 B/lane scalar loads, ~39-50% peak),
//     and M=5..8 hits q8wv_mul_mat<5..8> which allocates 65,536 B static LDS -> hard-capped to 1 WG/CU,
//     UN=1 (no prefetch) at M=6..8, 3 VMEM loads per 17 B, 0.101 inst/weight-B -> ~38-55% of MI210 HBM peak.
//   - q8wv_mul_mat_mfma8 uses a compact 8-column activation stage (2,304 B = 144 aligned 16-B chunks):
//     all live activation chunks fit in ONE buffer_load_dwordx4 per thread across 256 threads (dropping R.a[1],
//     saving ~10 VGPRs and 20% of VMEM + ds_write_b128 instructions per stage vs 16-col MFMA).
//   - Static LDS = 8,704 B weights + 2,304 B compact act + 2,048 B dummy/kh-red = 13,056 B (5.02x smaller than
//     q8wv_mul_mat's 65,536 B) -> 4 WGs/CU (16 waves/CU, 4 waves/SIMD, <= 128 VGPR, 0 spills, 0 scratch).
//   - Natural (unpacked) Q8_0 layout: zero load-time repacking, zero persistent VRAM overhead, 100% HIP-graph safe.
//   - Balanced 32-bit fastdiv stream-K across G = min(4*ncu, U) WGs + non-blocking last-CTA agent-scope
//     release/acquire deterministic ticket reduction in ascending WG order.

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define Q8WV_SM_HD __host__ __device__ __forceinline__
#else
#define Q8WV_SM_HD static inline
#endif

#define Q8WV_SM_MAXM    8                                      // compact 8-column tile (M = 2..8)
#define Q8WV_SM_RT      32                                     // weight rows per half-tile
#define Q8WV_SM_KS      8                                      // Q8_0 blocks per K-stage (256 K)
#define Q8WV_SM_ROWB    (Q8WV_SM_KS * 34)                      // 272 B: one row of a stage = 17 aligned 16-B chunks
#define Q8WV_SM_WSTAGE  (Q8WV_SM_RT * Q8WV_SM_ROWB)            // 8,704 B of natural Q8_0 weights per unit
#define Q8WV_SM_NCHUNK  (Q8WV_SM_WSTAGE / 16)                  // 544 aligned 16-B chunks
#define Q8WV_SM_NT      256                                    // threads per WG (4 waves)
#define Q8WV_SM_AQ_B    (Q8WV_SM_KS * 4 * Q8WV_SM_MAXM * 8)    // 2,048 B int8 act: [8 blk][4 gq][8 col][8 B]
#define Q8WV_SM_AD_B    (Q8WV_SM_KS * Q8WV_SM_MAXM * 4)        // 256 B f32 scales: [8 blk][8 col]
#define Q8WV_SM_A1      (Q8WV_SM_AQ_B + Q8WV_SM_AD_B)          // 2,304 B = 144 aligned 16-B chunks (<= 256 threads!)
#define Q8WV_SM_ACHUNKS (Q8WV_SM_A1 / 16)                      // 144 chunks -> 1 dwordx4 load per thread
#define Q8WV_SM_RED     2048                                   // dummy commit sink / kh reduce (1 KiB) / s_last, disjoint
#define Q8WV_SM_LDS_B   (Q8WV_SM_WSTAGE + Q8WV_SM_A1 + Q8WV_SM_RED) // 13,056 B -> 4 WGs/CU (16 waves/CU)
#define Q8WV_SM_OOB     0x80000000u                            // > any eligible wbytes/abytes (< 0x7fff0000); never wraps

// Balanced stream-K partition of U units across G WGs (1 <= G <= U, G * U <= 0x7fffffff):
//   WG g owns [q8wv_sm_u0(g, U, G), q8wv_sm_u0(g + 1, U, G)).
//   Unit u is owned by q8wv_sm_owner(u, U, G) iff u in [u0(g), u0(g+1)).
Q8WV_SM_HD int q8wv_sm_u0(const int g, const int U, const int G) {
    return (int) (((uint64_t) (uint32_t) g * (uint32_t) U) / (uint32_t) G);
}

Q8WV_SM_HD int q8wv_sm_owner(const int u, const int U, const int G) {
    return (int) ((((uint64_t) (uint32_t) u + 1u) * (uint32_t) G - 1u) / (uint32_t) U);
}

// Natural-layout byte offset of 16-B chunk q in [0, 544) within a 32-row x 272-B unit (relative to row0*nb01 + ks*272).
Q8WV_SM_HD uint32_t q8wv_sm_vb_offset(const int q, const int nb01) {
    if (q < Q8WV_SM_NCHUNK) {
        return (uint32_t) ((q / 17) * nb01 + (q % 17) * 16);
    }
    return Q8WV_SM_OOB;
}

// Compact 8-column activation-stage 16-B chunk offset q in [0, 144); columns >= M are forced OOB so L2 traffic
// scales linearly with M (13% of weight traffic at M=4, 26% at M=8).
//   q in [0, 128):   int8 chunk -> b = q>>4, gq = (q>>2)&3, col_pair = q&3 (columns 2*(q&3), 2*(q&3)+1).
//   q in [128, 144): f32 scale chunk -> s = q-128, b = s>>1, col_quad = s&1 (columns 4*(s&1) .. +3).
Q8WV_SM_HD uint32_t q8wv_sm_ab_offset(const int q, const int M) {
    const bool ok = q < 128 ? (2 * (q & 3) < M) : (q < Q8WV_SM_ACHUNKS && 4 * ((q - 128) & 1) < M);
    return ok ? (uint32_t) (q * 16) : Q8WV_SM_OOB;
}

// Partial-tile buffer slot (0 or 1) for a split tile starting at unit ts = ht * S in WG owning [u0, u1).
Q8WV_SM_HD int q8wv_sm_part_slot(const int ts, const int u0) {
    return ts < u0 ? 0 : 1;
}

// Epilogue partial-tile descriptors for WG owning [u0, u1): at most two split tiles (htA first, htB last).
Q8WV_SM_HD void q8wv_sm_epilogue_tiles(const int u0, const int u1, const int S,
                                       int & htA, int & htB, bool & pA, bool & pB) {
    htA = u0 / S;
    htB = (u1 - 1) / S;
    pA  = (htA * S < u0) || (htA * S + S > u1);
    pB  = (htB != htA) && (htB * S + S > u1);
}

// Host launch geometry & eligibility check for q8wv_mul_mat_mfma8 (natural Q8_0 weights, M in [mmin..8]).
struct q8wv_sm_launch_plan {
    bool     use_mfma8;
    int      n_ht;
    int      S;
    int      U;
    int      G;
    int      pre_cols;   // padded column count for pre_i8 launch: (M + 3) & ~3 (4 for M<=4, 8 for M<=8)
    uint32_t tstride;
    uint32_t wbytes;
    uint32_t abytes;
};

static inline q8wv_sm_launch_plan q8wv_sm_make_plan(
        const int64_t ne00, const int64_t ne01, const int64_t nb01, const uintptr_t data_addr,
        const int64_t s1, const uintptr_t y_addr,
        const int M, const int ncu, const int mmin, const bool smallm_enabled, const int wg_override) {
    q8wv_sm_launch_plan p{};
    p.use_mfma8 = false;
    if (!smallm_enabled || M < mmin || M > Q8WV_SM_MAXM || ne00 < 256 || (ne00 % 256) != 0 || ne01 <= 0) {
        return p;
    }
    const int64_t expected_nb01 = (ne00 / 32) * 34;
    if (nb01 != expected_nb01 || (nb01 % 16) != 0 || (data_addr & 15u) != 0) {
        return p;
    }
    // Vectorized float4 pre-pass requires 16-B aligned src1 rows.
    if ((s1 & 3) != 0 || (y_addr & 15u) != 0) {
        return p;
    }
    // Guarantee (N + 32) * nb01 < 0x7fff0000 so sw + vb[i] never overflows uint32 and always triggers V# OOB for row >= N.
    const int64_t max_addr_span = (ne01 + Q8WV_SM_RT) * nb01;
    if (max_addr_span <= 0 || max_addr_span >= 0x7fff0000ll) {
        return p;
    }
    const int64_t n_ht = (ne01 + Q8WV_SM_RT - 1) / Q8WV_SM_RT;
    const int64_t S    = ne00 / (32 * Q8WV_SM_KS);
    const int64_t U    = n_ht * S;
    const int64_t ab   = S * Q8WV_SM_A1;
    if (U <= 0 || U > 0x7fffffffll || ab <= 0 || ab >= 0x7fff0000ll) {
        return p;
    }
    const int target_g = wg_override > 0 ? wg_override : 4 * (ncu > 0 ? ncu : 1);
    const int G = (int) (U < target_g ? U : target_g);
    // Guarantee 32-bit fastdiv products (g+1)*U and (u+1)*G stay strictly within uint31 (< 2^31) so fastdiv never wraps.
    if (G <= 0 || (int64_t) G * U > 0x7fffffffll) {
        return p;
    }
    p.use_mfma8 = true;
    p.n_ht      = (int) n_ht;
    p.S         = (int) S;
    p.U         = (int) U;
    p.G         = G;
    p.pre_cols  = (M + 3) & ~3;
    p.tstride   = (uint32_t) ((int64_t) Q8WV_SM_RT * nb01);
    p.wbytes    = (uint32_t) (ne01 * nb01);
    p.abytes    = (uint32_t) ab;
    return p;
}
