#pragma once
// Q8-MULTICOL-GEMV-1 (handoffs/active/rocm-kernel-authoring.md): shared host+device planner & index math
// for the gfx90a 4-WG/CU natural-Q8_0 int8 MFMA kernel (q8wv_mul_mat_mfma16, ncols=9..16) in mmq-q8-wvsk.cu.
//
// Geometry:
//   - Unit = 32 weight rows x 8 Q8_0 blocks (256 K) = 32 x 272 B = 8,704 B (544 aligned 16-B chunks).
//   - Natural (unpacked) Q8_0 layout: zero load-time repack, zero VRAM overhead, 100% HIP-graph safe.
//   - 4 waves/WG (256 threads), 15,360 B static LDS -> 4 WGs/CU (16 waves/CU = 4 waves/SIMD, <= 128 VGPR).
//   - Balanced stream-K over U = ceil(N/32) * (K/256) units across G = min(4*ncu, U) WGs, walking K-inner
//     so consecutive stages of a 32-row tile hit shared 128-B L2 boundary lines (L2-cached aux=0).
//   - Non-blocking last-CTA agent-scope release/acquire ticket reduction in ascending WG order: deterministic,
//     zero spin-wait, zero extra launch, zero cudaMalloc (tickets & partials allocated from ctx.pool()).

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define Q8WV_MF_HD __host__ __device__ __forceinline__
#else
#define Q8WV_MF_HD static inline
#endif

#define Q8WV_MF_MAXM    16
#define Q8WV_MF_RT      32                         // weight rows per half-tile
#define Q8WV_MF_KS      8                          // Q8_0 blocks per K-stage (256 K)
#define Q8WV_MF_ROWB    (Q8WV_MF_KS * 34)          // 272 B: one row of a stage = 17 aligned 16-B chunks
#define Q8WV_MF_WSTAGE  (Q8WV_MF_RT * Q8WV_MF_ROWB)// 8,704 B of natural Q8_0 weights per unit
#define Q8WV_MF_NCHUNK  (Q8WV_MF_WSTAGE / 16)      // 544 aligned 16-B chunks
#define Q8WV_MF_NT      256                        // threads per WG (4 waves)
#define Q8WV_MF_A1      (Q8WV_MF_KS * 512 + Q8WV_MF_KS * 64) // 4,608 B int8 + f32 scale activation stage
#define Q8WV_MF_RED     2048                       // dummy commit slot (1 KiB) / kh reduction (2 KiB), disjoint lifetimes
#define Q8WV_MF_LDS_B   (Q8WV_MF_WSTAGE + Q8WV_MF_A1 + Q8WV_MF_RED) // 15,360 B -> 4 WGs fit 64 KiB LDS
#define Q8WV_MF_OOB     0x80000000u                // > any eligible wbytes/abytes (< 0x7fff0000); sum never wraps uint32

// Balanced stream-K partition of U units across G WGs (1 <= G <= U):
//   WG g owns [q8wv_mf_u0(g, U, G), q8wv_mf_u0(g + 1, U, G)).
//   Unit u is owned by q8wv_mf_owner(u, U, G) iff u in [u0(g), u0(g+1)).
Q8WV_MF_HD int q8wv_mf_u0(const int g, const int U, const int G) {
    return (int) (((int64_t) g * U) / G);
}

Q8WV_MF_HD int q8wv_mf_owner(const int u, const int U, const int G) {
    return (int) ((((int64_t) u + 1) * G - 1) / U);
}

// Natural-layout byte offset of 16-B chunk q in [0, 544) within a 32-row x 272-B unit (relative to row0*nb01 + ks*272).
Q8WV_MF_HD uint32_t q8wv_mf_vb_offset(const int q, const int nb01) {
    if (q < Q8WV_MF_NCHUNK) {
        return (uint32_t) ((q / 17) * nb01 + (q % 17) * 16);
    }
    return Q8WV_MF_OOB;
}

// Activation-stage 16-B chunk offset q in [0, 288); columns >= M are forced OOB so L2 traffic scales with M.
Q8WV_MF_HD uint32_t q8wv_mf_ab_offset(const int q, const int M) {
    const bool ok = q < 256 ? (2 * (q % 8) < M) : (q < 288 && 4 * ((q - 256) % 4) < M);
    return ok ? (uint32_t) (q * 16) : Q8WV_MF_OOB;
}

// Partial-tile buffer slot (0 or 1) for a split tile starting at unit ts = ht * S in WG owning [u0, u1).
Q8WV_MF_HD int q8wv_mf_part_slot(const int ts, const int u0) {
    return ts < u0 ? 0 : 1;
}

// Epilogue partial-tile descriptors for WG owning [u0, u1): at most two split tiles (htA first, htB last).
Q8WV_MF_HD void q8wv_mf_epilogue_tiles(const int u0, const int u1, const int S,
                                       int & htA, int & htB, bool & pA, bool & pB) {
    htA = u0 / S;
    htB = (u1 - 1) / S;
    pA  = (htA * S < u0) || (htA * S + S > u1);
    pB  = (htB != htA) && (htB * S + S > u1);
}

// Host launch geometry & eligibility check for q8wv_mul_mat_mfma16 (natural Q8_0 weights).
struct q8wv_mf_launch_plan {
    bool     use_mfma16;
    int      n_ht;
    int      S;
    int      U;
    int      G;
    uint32_t tstride;
    uint32_t wbytes;
    uint32_t abytes;
};

static inline q8wv_mf_launch_plan q8wv_mf_make_plan(
        const int64_t ne00, const int64_t ne01, const int64_t nb01, const uintptr_t data_addr,
        const int M, const int ncu, const int mfma_min, const bool mfma_enabled, const int wg_override) {
    q8wv_mf_launch_plan p{};
    p.use_mfma16 = false;
    if (!mfma_enabled || M < mfma_min || M > Q8WV_MF_MAXM || ne00 < 256 || (ne00 % 256) != 0 || ne01 <= 0) {
        return p;
    }
    const int64_t expected_nb01 = (ne00 / 32) * 34;
    if (nb01 != expected_nb01 || (nb01 % 16) != 0 || (data_addr & 15u) != 0) {
        return p;
    }
    // Guarantee (N + 32) * nb01 < 0x7fff0000 so sw + vb[i] never overflows uint32 and always triggers V# OOB for row >= N.
    const int64_t max_addr_span = (ne01 + Q8WV_MF_RT) * nb01;
    if (max_addr_span <= 0 || max_addr_span >= 0x7fff0000ll) {
        return p;
    }
    const int64_t n_ht = (ne01 + Q8WV_MF_RT - 1) / Q8WV_MF_RT;
    const int64_t S    = ne00 / (32 * Q8WV_MF_KS);
    const int64_t U    = n_ht * S;
    const int64_t ab   = S * Q8WV_MF_A1;
    if (U <= 0 || U > 0x7fffffffll || ab <= 0 || ab >= 0x7fff0000ll) {
        return p;
    }
    const int target_g = wg_override > 0 ? wg_override : 4 * (ncu > 0 ? ncu : 1);
    const int G = (int) (U < target_g ? U : target_g);
    p.use_mfma16 = true;
    p.n_ht       = (int) n_ht;
    p.S          = (int) S;
    p.U          = (int) U;
    p.G          = G > 0 ? G : 1;
    p.tstride    = (uint32_t) ((int64_t) Q8WV_MF_RT * nb01);
    p.wbytes     = (uint32_t) (ne01 * nb01);
    p.abytes     = (uint32_t) ab;
    return p;
}
