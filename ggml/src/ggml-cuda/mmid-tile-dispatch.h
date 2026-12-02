#pragma once

// MMID-UB-CEIL-2-FIX (Stage-4 Wave 6):
// Host-testable CDNA2 MUL_MAT_ID MMQ dispatch & tiled-Stream-K launch planner.
//
// Root cause of MMID-UB-CEIL-2 C27-r5 vs C21 n_mats=32, n_used=4, m=1792, n=512, k=2048 gap:
// 1. GPU ISA audit confirms mul_mat_q<Q4_0/Q8_0, J=16..64> and mul_mat_q_stream_k_fixup are
//    100% bit-for-bit identical between C21 (98ff8a42a) and C27-r5 (857d70ad1), and
//    mm_ids_helper_global<N> is never launched at n <= 16384 (smpbo/4).
// 2. For Q8_0 at n_mats=32, n_used=4, n=512, ggml_cuda_should_use_mmq only enabled MMQ for
//    n_experts > 64 || ne11 <= 128, forcing 32-expert Q8_0 into CUBLAS_MMID (2x stream sync +
//    host sort + 2x get_rows + 32 serial starved MMQs at ~64 tokens/expert -> ~1885 us vs ~800 us
//    on single-launch MMQ_MMID).
// 3. For Q4_0/Q8_0 MMQ_MMID at n_mats=32, n_used=4, m=1792, n=512 (avg_cols=64 == J=64, ntx=8,
//    ntiles_dst=3584), static Stream-K (gridDim.x = nsm = 104) suffers 1.42x worst-case CU
//    starvation because experts straddle 1 vs 2 J=64 tiles while 81% of tiles are empty, and
//    pays tmp_fixup allocation + mul_mat_q_stream_k_fixup launch. Similarly at n=4096..65536
//    (n_mats=4, n_used=2), static Stream-K suffers ~2.0x CU imbalance (half of CUs get empty
//    tiles). Launching the unchanged mul_mat_q kernel with gridDim.x = ntiles_dst (same tiled
//    Stream-K launch NVIDIA uses at >=90% efficiency) lets the AMD workgroup dispatcher
//    dynamically load-balance active tiles (1.29x-2.0x better balance), eliminates tmp_fixup
//    and fixup launch, and adds zero new kernels / zero spills.
//
// Env flags (updated Wave 31B / MMID-UB-CEIL-2 closure):
// - GGML_HIP_MMID_EXPERT_MMQ=1 (default ON; =0 reverts to CUBLAS_MMID; live MI210 proves
//   EXPERT_MMQ=1 + TILED_SK=0 speeds up 32x4 q8_0 n=256 2.95x [1335->453 us] and n=512 2.22x
//   [1911->861 us] vs C21, while Wave 6's regression was solely from TILED_SK=1).
// - GGML_HIP_MMID_TILED_SK=0   (default OFF; =1 opt-in; empty-WG overhead regressed 32x4 n=512).

#include <cstdint>
#include <cstdlib>

namespace ggml_mmid_tile_dispatch_detail {

inline bool parse_bool_env_default_off(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    return std::atoi(e) != 0;
}

inline bool parse_bool_env_default_on(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return true;
    }
    return std::atoi(e) != 0;
}

inline bool mmid_cdna2_expert_mmq_enabled() {
    static const bool on = parse_bool_env_default_on(std::getenv("GGML_HIP_MMID_EXPERT_MMQ"));
    return on;
}

inline bool mmid_cdna2_tiled_sk_enabled() {
    static const bool on = parse_bool_env_default_off(std::getenv("GGML_HIP_MMID_TILED_SK"));
    return on;
}

// On CDNA2 (non-CDNA3 MFMA), route moderate-expert MoE shapes (n_experts >= 16) with
// bounded token counts (ne11 <= 32 * n_experts) through single-launch MMQ_MMID rather
// than host-syncing CUBLAS_MMID (which serializes n_experts tiny MMQ launches anyway).
// Preserves:
// - n_experts == 0 (all dense Q8_0/K-quant prefill stays hipBLAS for ne11 > 128)
// - n_experts == 4, n=16384..65536 (stays hipBLAS where 4x8192+ wins)
// - n_experts == 8 (Mixtral large-n stays hipBLAS)
// - n_experts > 64 (already MMQ_MMID)
inline bool mmid_cdna2_should_use_mmq_for_experts(
        const int64_t ne11,
        const int64_t n_experts,
        const bool    enabled) {
    if (!enabled) {
        return false;
    }
    if (n_experts < 16 || ne11 <= 0) {
        return false;
    }
    return ne11 <= 32 * n_experts;
}

// Decide whether CDNA MMQ_MMID should launch mul_mat_q with gridDim.x = ntiles_dst
// (dynamic HW workgroup scheduling, fixup_needed == false, zero tmp_fixup) instead of
// static gridDim.x = nsm Stream-K.
//
// Conditions:
// - CDNA + MoE (has_ids) + non-IQ3_S-LDS (avoids 2 KiB LDS grid init per empty block)
// - ntx >= 2 (multi-tile x dimension where empty jt tiles cause static Stream-K imbalance)
// - avg_cols = ncols_dst / ntzw >= J (experts straddle >= 1 full J-tile; sparse shapes
//   like 128x8 n=512 [avg_cols=32 < 64] or Q38FN 512x10 [avg_cols=10..40] stay on nsm)
// - 4 * nsm <= ntiles_dst <= 8192 (bounds empty-WG launch overhead; leaves A3B/Ink2
//   pp2048 [ntiles=16384..65536] untouched)
// - expected_active_tiles >= 2 * nsm (guarantees >= 2 full waves of active tiles across CUs)
inline bool mmid_cdna2_should_use_tiled_stream_k(
        const bool    is_cdna,
        const bool    has_ids,
        const bool    uses_iq3s_lds,
        const int     ntx,
        const int     nty,
        const int     ntzw,
        const int     nsm,
        const int64_t ncols_dst,
        const int     J,
        const bool    enabled) {
    if (!enabled || !is_cdna || !has_ids || uses_iq3s_lds) {
        return false;
    }
    if (nsm <= 0 || J <= 0 || ntx < 2 || nty <= 0 || ntzw <= 0 || ncols_dst <= 0) {
        return false;
    }
    const int64_t ntiles_dst = (int64_t) ntx * (int64_t) nty * (int64_t) ntzw;
    if (ntiles_dst < 4 * (int64_t) nsm || ntiles_dst > 8192) {
        return false;
    }
    const int64_t avg_cols = ncols_dst / (int64_t) ntzw;
    if (avg_cols < (int64_t) J) {
        return false;
    }
    const int64_t tiles_per_expert      = (avg_cols + J - 1) / J;
    const int64_t expected_active_tiles = (int64_t) nty * (int64_t) ntzw * tiles_per_expert;
    return expected_active_tiles >= 2 * (int64_t) nsm;
}

} // namespace ggml_mmid_tile_dispatch_detail
