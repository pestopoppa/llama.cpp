// AK-ASM-H10: GQA-packed multi-token verify attention for head_dim 256 (see fattn-gqa-verify.cuh).
//
// Technique after AITER pa_*_mtp asm (GQA-packed paged attention for MTP/spec verify), written as a HIP kernel with
// MFMA builtins because the AITER asm is head_size 128 only.
//
// Layout of one workgroup: (KV split, KV head, sequence). Rows R = gqa * n_q, row r = h_local * n_q + q. Wave w owns the
// 16-row tile r in [16w, 16w+16). Per 32-key chunk:
//   1. mask chunk -> LDS; chunk skipped if every mask value of the n_q rows is -inf (KV not yet filled / causal tail)
//   2. K chunk -> LDS as f16 row-major [key][d], V chunk -> LDS as f16 transposed [d][key]; q8_0 is dequantized in
//      registers between the global load and the LDS store
//   3. S = Q K^T (v_mfma_f32_16x16x16f16, Q fragments resident in VGPRs), online softmax in f32, P -> LDS (f16)
//   4. O += P V (MFMA, 16 accumulator tiles of 16x16 per wave)
// Partials (unnormalized O, running max m, running sum l) per split go to a pool buffer; a merge kernel combines the
// splits with the usual LSE rescaling and writes dst [D, n_head, n_q, n_seq].
//
// MFMA 16x16x16 f16 operand layout (lane l, kq = l / 16):
//   A[i][k]  : i = l % 16, k = 4*kq + 0..3
//   B[k][j]  : j = l % 16, k = 4*kq + 0..3
//   D[i][j]  : i = 4*kq + v (v = 0..3), j = l % 16

#include "fattn-gqa-verify.cuh"
#include "fattn-kv-rows.cuh"
#include "fattn-common.cuh"
#include "fattn-gv-minmax-plan.h"
#include "fattn-gqa-verify-swa.h"

#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cfloat>
#include <type_traits>

#define GV_D        256
#define GV_KC       32                  // keys per chunk
#define GV_KSTR     (GV_D + 8)          // sK row stride (halves)
#define GV_VTSTR    (GV_KC + 8)         // sVt row stride (halves)
#define GV_PSTR     (GV_KC + 8)         // sP row stride (halves)
#define GV_MAX_NQ   16
#define GV_MAX_TILES 12
#define GV_MAX_ROWS (16 * GV_MAX_TILES)
#define GV_MAX_WAVES GV_MAX_TILES
#define GV_MIN_WAVES 4
#define GV_PIPE_MAX_WAVES 8   // pipelined variant: <= 8 tiles (gqa*n_q <= 128), 256-VGPR budget

static int gv_env_int(const char * name, int def) {
    const char * s = getenv(name);
    return s ? atoi(s) : def;
}

static bool gv_enabled() {
    static const bool v = gv_env_int("GGML_CUDA_FA_GQA_VERIFY", 1) != 0;
    return v;
}

// C8-FOLD1: default 1 routes n_q=1 decode through gv (27B Q8_0 tg64 1.08x @32k, 1.25x @128k vs 2);
// GGML_CUDA_FA_GQA_VERIFY_MIN_NQ=2 restores the old vec-kernel decode path. n_q=1 never groups
// (gv_group_rows returns 0 below n_q 2) and multi-seq n_q=1 decode is rejected by rows_are_seqs.
// C8-FOLD3: the n_q=1 win is q8_0-KV only (f16 KV: A3B tg@32k 0.928, 27B 0.978 in the fold2 gate), so the
// default is 1 when K and V are q8_0 and 2 otherwise; the env var, when set, wins for every K/V type.
static int gv_min_nq(const bool kv_q8_0) {
    static const int env = gv_env_int("GGML_CUDA_FA_GQA_VERIFY_MIN_NQ", -1);
    if (env >= 0) {
        return env;
    }
    return kv_q8_0 ? 1 : 2;
}

static int gv_splits_env() {
    static const int v = gv_env_int("GGML_CUDA_FA_GQA_VERIFY_SPLITS", 0);
    return v;
}

// GGML_CUDA_FA_GQA_VERIFY_PIPE: register-prefetch pipelined K/V load, default ON (H10 gate r3: best arm, 2.63x geomean vs C6
// over kv>=32k n_q 2..16, no cell < 0.95); =0 selects the single-buffered kernel.
static bool gv_pipe() {
    static const bool v = gv_env_int("GGML_CUDA_FA_GQA_VERIFY_PIPE", 1) != 0;
    return v;
}

// GGML_HIP_GV_PREFETCH_LATE: C9-LONGCTX-FA-BANDWIDTH prefetch-overlap variant of the q8_0 pipelined kernel, default ON (=0 disables). Holds the
// raw blocks in the dwords the global loads produce and defers all 16-bit extraction to store_raw, so that the wave does not wait on
// vmcnt before the chunk's MFMA work. The bytes read and the arithmetic of store_raw are unchanged, so results are identical.
static bool gv_prefetch_late() {
    static const bool v = gv_env_int("GGML_HIP_GV_PREFETCH_LATE", 1) != 0;
    return v;
}

// C8-1-LCATTN: multi-sequence verify (unified KV, n_seqs_unq > 1, e.g. DFlash2 np4: 4 seqs x 9 tokens = 36 rows).
// The query rows are split into row groups of G rows (G = rows per sequence when they divide evenly), each group a
// virtual sequence of the GQA-packed kernel (grid.z = n_seq * n_grp); each workgroup trims its KV split to the live
// chunk range of its own rows' mask before loading K/V, so a group only streams the KV cells of its own sequence.
// Default ON; GGML_HIP_GV_MULTISEQ=0 restores the C7r selection (n_q > 16 -> flash_attn_ext_f16).
// C15-GV-BW (C8-1-H17): deeper register prefetch for the q8_0 LATE pipeline. GGML_HIP_GV_PREFETCH_DEPTH=N (1..3, default 1 =
// the shipped single-chunk prefetch) keeps the raw blocks of chunks c+1..c+N in registers, so N chunks (N x 17.4 KB per
// workgroup) are in flight instead of one. Chunk order, dequant arithmetic and MFMA order are unchanged: output is bitwise
// identical to depth 1.
static int gv_prefetch_depth() {
    static const int v = std::max(1, std::min(3, gv_env_int("GGML_HIP_GV_PREFETCH_DEPTH", 1)));
    return v;
}

// C15-GV-BW: GGML_HIP_GV_LDS_ALIAS=1 (default 0) lets sK and sVt share one LDS buffer (V is dequantized into it after the
// S = QK^T step), cutting the q8_0 LATE kernel from 44.5 KB to 27.6 KB of LDS so that 2 workgroups co-reside per CU
// (__launch_bounds__(256, 2)); the 52-split x 4-head grid (208 WGs) then runs in one round on 104 CUs instead of two.
// One extra barrier per chunk; arithmetic and order unchanged, so output is bitwise identical. Applies when nwaves == 4.
static bool gv_lds_alias() {
    static const bool v = ggml_c27r6_default_hip_gv_lds_alias(getenv("GGML_HIP_GV_LDS_ALIAS"));
    return v;
}

static bool gv_multiseq() {
    static const bool v = gv_env_int("GGML_HIP_GV_MULTISEQ", 1) != 0;
    return v;
}

static int gv_multiseq_max_nq() {
    static const int v = gv_env_int("GGML_HIP_GV_MULTISEQ_MAX_NQ", 64);
    return v;
}

// row-group size for a call with n_q query rows, gqa q heads per KV head and n_su distinct sequences; 0 = no grouping
static int gv_group_rows(const int n_q, const int gqa, const int n_su) {
    if (!gv_multiseq() || n_q < 2) {
        return 0;
    }
    if (n_su > 1 && n_q % n_su == 0) {
        const int g = n_q / n_su;
        if (g <= GV_MAX_NQ && gqa * g <= 16 * GV_PIPE_MAX_WAVES) {
            return g;
        }
    }
    if (n_q <= GV_MAX_NQ && gqa * n_q <= GV_MAX_ROWS) {
        return 0; // single group: unchanged H10 path
    }
    int g = std::min(GV_MAX_NQ, (16 * GV_PIPE_MAX_WAVES) / gqa);
    return g >= 1 ? g : 0;
}

// GGML_HIP_VATTN_RF=7 (C22 VATTN-ROOFLINE-5, default 7 on HIP; =0 disables): wave-independent split-K streaming kernel (gv7_kernel below).
// Selected only for the single-sequence q8_0 shapes (n_vseq 1, no row list, R = gqa*n_q <= 64, aligned views); every
// other call keeps the C21 path. RF=7 does not enable RF1.
static bool gv_vattn_rf7() {
#if defined(GGML_USE_HIP)
    static const bool v = ggml_c27r6_default_hip_vattn_rf(getenv("GGML_HIP_VATTN_RF"), true) == 7;
    return v;
#else
    return false;
#endif
}

static bool gv_vattn_rf7_mt() {
    static const bool v = gv_env_int("GGML_HIP_VATTN_RF7_MT", 1) != 0;
    return v;
}

static bool gv_debug() {
    static const bool v = gv_env_int("GGML_CUDA_FA_GQA_VERIFY_DEBUG", 0) != 0;
    return v;
}

// GV-MINMAX-PERSEQ-SPLIT: per-sequence min-max KV split planner for KPF-41 ROWS_INPLACE multi-seq layouts
// (RKA-TRACE-SHARES-1: eliminates 2.42x-3.83x uniform-split imbalance across skewed np>1 batches).
// Default ON (=1); GGML_HIP_GV_MINMAX_SPLIT=0 restores the exact uniform split layout.
static bool gv_minmax_split_enabled() {
    static const bool v = ggml_hip_gv_minmax_split_from_env();
    return v;
}

static_assert(GV_D * GV_VTSTR >= GV_KC * GV_KSTR, "LDS alias: sVt buffer must hold sK");

static size_t gv_smem_bytes(const int nwaves, const bool alias = false) {
    return sizeof(_Float16) * (size_t) ((alias ? 0 : GV_KC * GV_KSTR) + GV_D * GV_VTSTR + nwaves * 16 * GV_PSTR) +
           sizeof(float) * (size_t) (GV_MAX_NQ * GV_KC);
}

#if defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
typedef _Float16 gv_halfx4 __attribute__((ext_vector_type(4)));
typedef float    gv_floatx4 __attribute__((ext_vector_type(4)));

struct gv_no_mid {
    __device__ __forceinline__ void operator()() const {}
};

// steps 3+4 of one 32-key chunk (sK / sVt / smask filled, block-synchronized); contains one __syncthreads(), after which
// mid() runs (the LDS-alias variant stores V there, over sK, and adds its own barrier)
template <typename Mid = gv_no_mid>
static __device__ __forceinline__ void gv_compute_chunk(
        const bool tile_active, const _Float16 * sK, const _Float16 * sVt, _Float16 * sP, const float * smask,
        const gv_halfx4 (&qa)[GV_D / 16], gv_floatx4 (&o)[GV_D / 16], float (&m_run)[4], float (&l_run)[4],
        const bool (&row_ok)[4], const int (&row_q)[4], const float scale, const int li, const int kq, Mid mid = Mid()) {
    // 3. S = Q K^T, online softmax, P -> sP
    float alpha[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (tile_active) {
        gv_floatx4 S[GV_KC / 16];
#pragma unroll
        for (int nb = 0; nb < GV_KC / 16; ++nb) {
            S[nb] = (gv_floatx4) {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < GV_D / 16; ++s) {
                const gv_halfx4 kb = *(const gv_halfx4 *) (sK + (nb * 16 + li) * GV_KSTR + 16 * s + 4 * kq);
                S[nb] = __builtin_amdgcn_mfma_f32_16x16x16f16(qa[s], kb, S[nb], 0, 0, 0);
            }
        }

        float rmax[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            rmax[v] = -FLT_MAX / 2.0f;
#pragma unroll
            for (int nb = 0; nb < GV_KC / 16; ++nb) {
                const float mv = row_ok[v] ? smask[row_q[v] * GV_KC + nb * 16 + li] : -INFINITY;
                S[nb][v] = S[nb][v] * scale + mv;
                rmax[v] = fmaxf(rmax[v], S[nb][v]);
            }
        }
#if defined(__gfx90a__)
        // Interleaved 4-chain DPP quad_perm (0 s_nop!) + ds_swizzle XOR-4/8 (replaces 16 ds_bpermutes)
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_max_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_max_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_max_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_max_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_max_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_max_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(rmax[0]), "+v"(rmax[1]), "+v"(rmax[2]), "+v"(rmax[3]));
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            rmax[v] = fmaxf(rmax[v], __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(rmax[v]), (4 << 10) | 0x1f)));
            rmax[v] = fmaxf(rmax[v], __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(rmax[v]), (8 << 10) | 0x1f)));
        }
#else
#pragma unroll
        for (int v = 0; v < 4; ++v) {
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                rmax[v] = fmaxf(rmax[v], __shfl_xor(rmax[v], off, 64));
            }
        }
#endif

        float rsum[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const float m_new = fmaxf(m_run[v], rmax[v]);
            alpha[v] = __expf(m_run[v] - m_new);
            float rs = 0.0f;
#pragma unroll
            for (int nb = 0; nb < GV_KC / 16; ++nb) {
                const float p = __expf(S[nb][v] - m_new);
                rs += p;
                sP[(4 * kq + v) * GV_PSTR + nb * 16 + li] = (_Float16) p;
            }
            rsum[v] = rs;
            m_run[v] = m_new;
        }
#if defined(__gfx90a__)
        // Interleaved 4-chain DPP quad_perm (0 s_nop!) + ds_swizzle XOR-4/8 (replaces 16 ds_bpermutes)
        asm volatile(
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_add_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "v_add_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(rsum[0]), "+v"(rsum[1]), "+v"(rsum[2]), "+v"(rsum[3]));
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            rsum[v] += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(rsum[v]), (4 << 10) | 0x1f));
            rsum[v] += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(rsum[v]), (8 << 10) | 0x1f));
            l_run[v] = l_run[v] * alpha[v] + rsum[v];
        }
#else
#pragma unroll
        for (int v = 0; v < 4; ++v) {
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                rsum[v] += __shfl_xor(rsum[v], off, 64);
            }
            l_run[v] = l_run[v] * alpha[v] + rsum[v];
        }
#endif
    }
    __syncthreads();
    mid();

    // 4. O = O*alpha + P V
    if (tile_active) {
#pragma unroll
        for (int nb = 0; nb < GV_D / 16; ++nb) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                o[nb][v] *= alpha[v];
            }
        }
#pragma unroll
        for (int t = 0; t < GV_KC / 16; ++t) {
            const gv_halfx4 pa = *(const gv_halfx4 *) (sP + li * GV_PSTR + 16 * t + 4 * kq);
#pragma unroll
            for (int nb = 0; nb < GV_D / 16; ++nb) {
                const gv_halfx4 vb = *(const gv_halfx4 *) (sVt + (nb * 16 + li) * GV_VTSTR + 16 * t + 4 * kq);
                o[nb] = __builtin_amdgcn_mfma_f32_16x16x16f16(pa, vb, o[nb], 0, 0, 0);
            }
        }
    }
}
#endif

// KPF-41 FAROWS-INPLACE: with ROWS the kernel reads the K/V rows of slice `seq` in place from the unified KV cache through
// the per-slice row list (rows_s = rows + seq*rows_s1, entry i = KV cell of gathered row i; < 0 = zero padding).
// Padded loads use a safe address but must not consume cell 0. Without ROWS it is the
// identity, so the non-ROWS instantiations compile to the unchanged code.
template <bool ROWS>
static __device__ __forceinline__ int64_t gv_kv_row(const int32_t * __restrict__ rows_s, const int i) {
    if constexpr (ROWS) {
        const int32_t r = rows_s[i];
        return (int64_t) (r < 0 ? 0 : r);
    } else {
        GGML_UNUSED(rows_s);
        return (int64_t) i;
    }
}

template <bool KV_Q8, bool PIPE, bool LATE = false, bool ROWS = false, int PD = 1, bool ALIAS = false>
static __global__ void __launch_bounds__(ALIAS ? 64 * GV_MIN_WAVES : (PIPE ? 64 * GV_PIPE_MAX_WAVES : 64 * GV_MAX_WAVES), ALIAS ? 2 : 1) gv_fattn_kernel(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const char * __restrict__ mask, float * __restrict__ Opart, float2 * __restrict__ MLpart,
        const float scale, const int n_q_tot, const int gqa, const int n_head_kv, const int n_grp, const int G,
        const gv_swa_plan plan, const int prefix, const int window,
        const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t nb11, const int64_t nb12, const int64_t nb13,
        const int64_t nb21, const int64_t nb22, const int64_t nb23,
        const int64_t nb31, const int64_t nb33, const int ne33,
        const int32_t * __restrict__ rows = nullptr, const int64_t rows_s1 = 0) {
#if defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
    extern __shared__ char gv_smem[];
    _Float16 * sK   = (_Float16 *) gv_smem;
    _Float16 * sVt  = ALIAS ? sK : sK + GV_KC * GV_KSTR;
    _Float16 * sP0  = sVt + GV_D * GV_VTSTR;
    const int nthreads = blockDim.x;
    const int nwaves   = nthreads / 64;
    float    * smask = (float *) (sP0 + nwaves * 16 * GV_PSTR);

    const int split = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int vseq  = blockIdx.z;          // virtual sequence = (sequence, row group)
    const int n_vseq = gridDim.z;
    const int seq   = vseq / n_grp;
    const int q0    = (vseq % n_grp) * G;  // first query row of this group
    const int n_q   = min(G, n_q_tot - q0);
    const int tid   = threadIdx.x;
    const int w     = tid / 64;
    const int l     = tid % 64;
    const int li    = l % 16;
    const int kq    = l / 16;

    const int R      = gqa * n_q;
    const int Rs     = gqa * G;            // partial-buffer row stride per (vseq, hkv)
    const int ntiles = (R + 15) / 16;
    const bool tile_active = w < ntiles;
    _Float16 * sP = sP0 + w * 16 * GV_PSTR;

    const char * Kb = K + seq * nb13 + hkv * nb12;
    const char * Vb = V + seq * nb23 + hkv * nb22;
    const int32_t * rows_s = ROWS ? rows + (int64_t) seq * rows_s1 : nullptr; // ROWS: host passes nb13 = nb23 = 0
    const char * Mb = mask + (seq % ne33) * nb33 + (int64_t) q0 * nb31;

    // Q fragments of this wave's tile (A operand), f32 -> f16
    gv_halfx4 qa[GV_D / 16];
    {
        const int r = 16 * w + li;
        const bool valid = tile_active && r < R;
        const int h = valid ? r / n_q : 0;
        const int q = valid ? r % n_q : 0;
        const float * Qr = (const float *) (Q + seq * nb03 + (int64_t) (hkv * gqa + h) * nb02 + (int64_t) (q0 + q) * nb01);
#pragma unroll
        for (int s = 0; s < GV_D / 16; ++s) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                qa[s][t] = valid ? (_Float16) Qr[16 * s + 4 * kq + t] : (_Float16) 0.0f;
            }
        }
    }

    gv_floatx4 o[GV_D / 16];
#pragma unroll
    for (int nb = 0; nb < GV_D / 16; ++nb) {
        o[nb] = (gv_floatx4) {0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_run[4];
    float l_run[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        m_run[v] = -FLT_MAX / 2.0f;
        l_run[v] = 0.0f;
    }

    // row -> query index for the mask, per accumulator row v
    int row_q[4];
    bool row_ok[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int r = 16 * w + 4 * kq + v;
        row_ok[v] = tile_active && r < R;
        row_q[v]  = row_ok[v] ? r % n_q : 0;
    }

    const gv_swa_range range = gv_swa_split_range(plan, split);
    auto load_mask = [&](int kbase, int i) {
        const int q = i / GV_KC;
        const int key = kbase + i % GV_KC;
        return key < gv_swa_draft_left_bound(prefix, q0 + q, window) ? (uint16_t) 0xfc00 :
            *(const uint16_t *) (Mb + q * nb31 + (int64_t) key * sizeof(half));
    };
    int c_begin = range.c_beg;
    int c_end   = range.c_end;

    if (n_grp > 1) {
        // live-range trim: [first, last] chunk of this split with a non -inf mask value in this group's rows
        __shared__ int s_lo;
        __shared__ int s_hi;
        if (tid == 0) {
            s_lo = c_end;
            s_hi = c_begin - 1;
        }
        __syncthreads();
        int my_lo = c_end;
        int my_hi = c_begin - 1;
        const int nk = (c_end - c_begin) * GV_KC;
        for (int i = tid; i < n_q * nk; i += nthreads) {
            const int q   = i / nk;
            const int key = c_begin * GV_KC + i % nk;
            const uint16_t u = *(const uint16_t *) (Mb + q * nb31 + (int64_t) key * sizeof(half));
            if (u != 0xFC00) {
                my_lo = min(my_lo, key / GV_KC);
                my_hi = max(my_hi, key / GV_KC);
            }
        }
        if (my_lo < c_end) {
            atomicMin(&s_lo, my_lo);
        }
        if (my_hi >= c_begin) {
            atomicMax(&s_hi, my_hi);
        }
        __syncthreads();
        c_begin = s_lo;
        c_end   = s_hi + 1;
    }

    if constexpr (PIPE && KV_Q8 && LATE && (PD > 1 || ALIAS)) {
        // C15-GV-BW: PD-deep register ring of raw q8_0 blocks (slot j holds chunk c0 + j), optional LDS alias of sK/sVt.
        // Same bytes, same dequant expressions, same chunk and MFMA order as the PD = 1 LATE branch below.
        struct __attribute__((packed, aligned(2))) gv_q8_raw { uint32_t w[8]; uint16_t tail; };
        uint32_t kw[PD][8];
        uint32_t vw[PD][8];
        uint16_t kt[PD];
        uint16_t vt[PD];
        uint16_t rm[PD][2];
        const bool ld = tid < GV_KC * (GV_D / QK8_0);
        const int  bb = tid / GV_KC;
        const int  kk = tid % GV_KC;

        auto load_raw = [&](const int c, const int j) __attribute__((always_inline)) {
            const int kbase = c * GV_KC;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int i = tid + s * nthreads;
                if (i < n_q * GV_KC) {
                    rm[j][s] = load_mask(kbase, i);
                }
            }
            if (ld) {
                const gv_q8_raw * qk = (const gv_q8_raw *) (Kb + (int64_t) (kbase + kk) * nb11 + bb * (int64_t) sizeof(block_q8_0));
                const gv_q8_raw * qv = (const gv_q8_raw *) (Vb + (int64_t) (kbase + kk) * nb21 + bb * (int64_t) sizeof(block_q8_0));
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    kw[j][t] = qk->w[t];
                    vw[j][t] = qv->w[t];
                }
                kt[j] = qk->tail;
                vt[j] = qv->tail;
            }
        };

        // mask + K of slot j -> smask / sK; returns the chunk's liveness bit
        auto store_mk = [&](const int j) __attribute__((always_inline)) -> int {
            uint32_t x0 = kt[j], x1 = vt[j], x2 = rm[j][0], x3 = rm[j][1];
            asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3));
            kt[j] = (uint16_t) x0; vt[j] = (uint16_t) x1; rm[j][0] = (uint16_t) x2; rm[j][1] = (uint16_t) x3;
            int any = 0;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int i = tid + s * nthreads;
                if (i < n_q * GV_KC) {
                    const float mv = __half2float(__ushort_as_half(rm[j][s]));
                    smask[i] = mv;
                    any |= mv != -INFINITY;
                }
            }
            if (ld) {
                const float dk = __half2float(__ushort_as_half((uint16_t) kw[j][0]));
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    _Float16 tmp[8];
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int k = 1 + 4 * g + t;
                        const uint16_t u = k == QK8_0 / 2 ? kt[j] : (uint16_t) (kw[j][k / 2] >> (16 * (k % 2)));
                        tmp[2 * t + 0] = (_Float16) (dk * (float) (int8_t) (u & 0xFF));
                        tmp[2 * t + 1] = (_Float16) (dk * (float) (int8_t) (u >> 8));
                    }
                    *(uint4 *) (sK + kk * GV_KSTR + bb * QK8_0 + 8 * g) = *(const uint4 *) tmp;
                }
            }
            return any;
        };

        // V words (8 dwords + tail) -> sVt
        auto store_v = [&](const uint32_t (&w8)[8], const uint16_t tl) __attribute__((always_inline)) {
            if (ld) {
                const float dv = __half2float(__ushort_as_half((uint16_t) w8[0]));
#pragma unroll
                for (int t = 0; t < QK8_0 / 2; ++t) {
                    const int k = 1 + t;
                    const uint16_t u = k == QK8_0 / 2 ? tl : (uint16_t) (w8[k / 2] >> (16 * (k % 2)));
                    sVt[(bb * QK8_0 + 2 * t + 0) * GV_VTSTR + kk] = (_Float16) (dv * (float) (int8_t) (u & 0xFF));
                    sVt[(bb * QK8_0 + 2 * t + 1) * GV_VTSTR + kk] = (_Float16) (dv * (float) (int8_t) (u >> 8));
                }
            }
        };

#pragma unroll
        for (int j = 0; j < PD; ++j) {
            if (c_begin + j < c_end) {
                load_raw(c_begin + j, j);
            }
        }
        for (int c0 = c_begin; c0 < c_end; c0 += PD) {
#pragma unroll
            for (int j = 0; j < PD; ++j) {
                const int c = c0 + j;
                if (c < c_end) { // block-uniform
                    uint32_t vcur[8];
                    uint16_t vtcur = 0;
                    int live;
                    if constexpr (ALIAS) {
                        live = __syncthreads_or(store_mk(j));
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            vcur[t] = vw[j][t];
                        }
                        vtcur = vt[j];
                    } else {
                        const int any = store_mk(j);
                        store_v(vw[j], vt[j]);
                        live = __syncthreads_or(any);
                    }
                    if (c + PD < c_end) {
                        load_raw(c + PD, j); // in flight during the next PD chunks
                    }
                    if (live) {
                        if constexpr (ALIAS) {
                            gv_compute_chunk(tile_active, sK, sVt, sP, smask, qa, o, m_run, l_run, row_ok, row_q, scale, li, kq,
                                [&]() __attribute__((always_inline)) { store_v(vcur, vtcur); __syncthreads(); });
                        } else {
                            gv_compute_chunk(tile_active, sK, sVt, sP, smask, qa, o, m_run, l_run, row_ok, row_q, scale, li, kq);
                        }
                    }
                    __syncthreads();
                }
            }
        }
    } else
    if constexpr (PIPE) {
        // Software pipeline: the raw global data of chunk c+1 (mask halves, q8_0 blocks or f16 16-byte rows) is loaded into
        // registers while chunk c is computed, then dequantized/stored to LDS after the end-of-chunk barrier.
        // nthreads in [256, 512]: q8_0 = 1 block of K + 1 of V per thread, f16 = up to 4 x 16 B of K and of V, mask = up to 2.
        constexpr int NK = KV_Q8 ? 1 : (GV_KC * (GV_D / 8) + 255) / 256;
        uint16_t rk[KV_Q8 ? 1 + QK8_0 / 2 : 1];
        uint16_t rv[KV_Q8 ? 1 + QK8_0 / 2 : 1];
        uint32_t fk[4 * NK]; // plain words: an array of HIP_vector_type uint4 is not promoted to registers (scratch)
        uint32_t fv[4 * NK];
        uint16_t rm[2];
        // LATE: block_q8_0 (34 B, 2-aligned) as 8 dwords + the last halfword. No 16-bit value exists until store_raw.
        struct __attribute__((packed, aligned(2))) gv_q8_raw { uint32_t w[8]; uint16_t tail; };
        uint32_t kw[LATE ? 8 : 1];
        uint32_t vw[LATE ? 8 : 1];
        uint16_t kt = 0;
        uint16_t vt = 0;

        auto load_raw = [&](const int c) __attribute__((always_inline)) {
            const int kbase = c * GV_KC;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int i = tid + s * nthreads;
                if constexpr (LATE) {
                    // no select against a default: store_raw reads rm[s] only under this same condition
                    if (i < n_q * GV_KC) {
                        rm[s] = load_mask(kbase, i);
                    }
                } else {
                rm[s] = i < n_q * GV_KC ?
                    load_mask(kbase, i) : (uint16_t) 0xFC00;
                }
            }
            if constexpr (KV_Q8) {
                if (tid < GV_KC * (GV_D / QK8_0)) {
                    const int b = tid / GV_KC, key = tid % GV_KC;
                    const uint16_t * pk = (const uint16_t *) (Kb + gv_kv_row<ROWS>(rows_s, kbase + key) * nb11 + b * (int64_t) sizeof(block_q8_0));
                    const uint16_t * pv = (const uint16_t *) (Vb + gv_kv_row<ROWS>(rows_s, kbase + key) * nb21 + b * (int64_t) sizeof(block_q8_0));
                    if constexpr (LATE) {
                        const gv_q8_raw * qk = (const gv_q8_raw *) pk;
                        const gv_q8_raw * qv = (const gv_q8_raw *) pv;
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            kw[t] = (ROWS ? rows_s[kbase + key] : 0) < 0 ? 0 : qk->w[t];
                            vw[t] = (ROWS ? rows_s[kbase + key] : 0) < 0 ? 0 : qv->w[t];
                        }
                        kt = (ROWS ? rows_s[kbase + key] : 0) < 0 ? 0 : qk->tail;
                        vt = (ROWS ? rows_s[kbase + key] : 0) < 0 ? 0 : qv->tail;
                    } else {
#pragma unroll
                    for (int t = 0; t < 1 + QK8_0 / 2; ++t) {
                        rk[t] = (ROWS ? rows_s[kbase + key] : 0) < 0 ? 0 : pk[t];
                        rv[t] = (ROWS ? rows_s[kbase + key] : 0) < 0 ? 0 : pv[t];
                    }
                    }
                }
            } else {
#pragma unroll
                for (int s = 0; s < NK; ++s) {
                    const int i = tid + s * nthreads;
                    if (i < GV_KC * (GV_D / 8)) {
                        const int cc = i / GV_KC, key = i % GV_KC;
                        const uint4 tk = ggml_fattn_kv_row_load((const uint4 *) (Kb + gv_kv_row<ROWS>(rows_s, kbase + key) * nb11 + cc * 16), (ROWS ? rows_s[kbase + key] : 0));
                        const uint4 tv = ggml_fattn_kv_row_load((const uint4 *) (Vb + gv_kv_row<ROWS>(rows_s, kbase + key) * nb21 + cc * 16), (ROWS ? rows_s[kbase + key] : 0));
                        fk[4 * s + 0] = tk.x; fk[4 * s + 1] = tk.y; fk[4 * s + 2] = tk.z; fk[4 * s + 3] = tk.w;
                        fv[4 * s + 0] = tv.x; fv[4 * s + 1] = tv.y; fv[4 * s + 2] = tv.z; fv[4 * s + 3] = tv.w;
                    }
                }
            }
        };

        // halfword k of the raw block: same bytes as pk[k] (little-endian) in both representations
        auto raw_k = [&](const int k) __attribute__((always_inline)) -> uint16_t {
            if constexpr (LATE) {
                return k == QK8_0 / 2 ? kt : (uint16_t) (kw[k / 2] >> (16 * (k % 2)));
            } else {
                return rk[k];
            }
        };
        auto raw_v = [&](const int k) __attribute__((always_inline)) -> uint16_t {
            if constexpr (LATE) {
                return k == QK8_0 / 2 ? vt : (uint16_t) (vw[k / 2] >> (16 * (k % 2)));
            } else {
                return rv[k];
            }
        };

        auto store_raw = [&]() __attribute__((always_inline)) -> int {
            int any = 0;
            if constexpr (LATE) {
                // opaque point of first use of the raw halfwords: without it the scheduler hoists `tail >> 8` beside the load.
                uint32_t x0 = kt, x1 = vt, x2 = rm[0], x3 = rm[1];
                asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3));
                kt = (uint16_t) x0; vt = (uint16_t) x1; rm[0] = (uint16_t) x2; rm[1] = (uint16_t) x3;
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int i = tid + s * nthreads;
                if (i < n_q * GV_KC) {
                    const float mv = __half2float(__ushort_as_half(rm[s]));
                    smask[i] = mv;
                    any |= mv != -INFINITY;
                }
            }
            if constexpr (KV_Q8) {
                if (tid < GV_KC * (GV_D / QK8_0)) {
                    const int b = tid / GV_KC, key = tid % GV_KC;
                    const float dk = __half2float(__ushort_as_half(raw_k(0)));
                    const float dv = __half2float(__ushort_as_half(raw_v(0)));
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        _Float16 tmp[8];
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const uint16_t u = raw_k(1 + 4 * g + t);
                            tmp[2 * t + 0] = (_Float16) (dk * (float) (int8_t) (u & 0xFF));
                            tmp[2 * t + 1] = (_Float16) (dk * (float) (int8_t) (u >> 8));
                        }
                        *(uint4 *) (sK + key * GV_KSTR + b * QK8_0 + 8 * g) = *(const uint4 *) tmp;
                    }
#pragma unroll
                    for (int t = 0; t < QK8_0 / 2; ++t) {
                        const uint16_t u = raw_v(1 + t);
                        sVt[(b * QK8_0 + 2 * t + 0) * GV_VTSTR + key] = (_Float16) (dv * (float) (int8_t) (u & 0xFF));
                        sVt[(b * QK8_0 + 2 * t + 1) * GV_VTSTR + key] = (_Float16) (dv * (float) (int8_t) (u >> 8));
                    }
                }
            } else {
#pragma unroll
                for (int s = 0; s < NK; ++s) {
                    const int i = tid + s * nthreads;
                    if (i < GV_KC * (GV_D / 8)) {
                        const int cc = i / GV_KC, key = i % GV_KC;
                        *(uint4 *) (sK + key * GV_KSTR + cc * 8) = make_uint4(fk[4 * s + 0], fk[4 * s + 1], fk[4 * s + 2], fk[4 * s + 3]);
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const uint16_t hb = (uint16_t) (fv[4 * s + t / 2] >> (16 * (t % 2)));
                            *(uint16_t *) (sVt + (cc * 8 + t) * GV_VTSTR + key) = hb;
                        }
                    }
                }
            }
            return any;
        };

        if (c_begin < c_end) {
            load_raw(c_begin);
        }
        for (int c = c_begin; c < c_end; ++c) {
            const int live = __syncthreads_or(store_raw());
            if (c + 1 < c_end) {
                load_raw(c + 1); // in flight during the MFMA work below
            }
            if (live) {
                gv_compute_chunk(tile_active, sK, sVt, sP, smask, qa, o, m_run, l_run, row_ok, row_q, scale, li, kq);
            }
            __syncthreads();
        }
    } else
    for (int c = c_begin; c < c_end; ++c) {
        const int kbase = c * GV_KC;

        // 1. mask chunk + skip test
        int any_live = 0;
        for (int i = tid; i < n_q * GV_KC; i += nthreads) {
            const int q = i / GV_KC;
            const int j = i % GV_KC;
            const float mv = __half2float(__ushort_as_half(load_mask(kbase, q * GV_KC + j)));
            smask[q * GV_KC + j] = mv;
            any_live |= mv != -INFINITY;
        }
        if (!__syncthreads_or(any_live)) {
            continue;
        }

        // 2. K -> sK [key][d], V -> sVt [d][key]
        if constexpr (KV_Q8) {
            for (int i = tid; i < GV_KC * (GV_D / QK8_0); i += nthreads) {
                const int b   = i / GV_KC;
                const int key = i % GV_KC;
                {
                    const char * blk = Kb + gv_kv_row<ROWS>(rows_s, kbase + key) * nb11 + b * (int64_t) sizeof(block_q8_0);
                    const uint16_t d_bits = *(const uint16_t *) blk & ((ROWS ? rows_s[kbase + key] : 0) < 0 ? 0u : 0xffffu);
                    const float d = __half2float(__ushort_as_half(d_bits));
                    const uint16_t * qs = (const uint16_t *) (blk + sizeof(half));
#pragma unroll (ROWS ? 1 : 4)
                    for (int g = 0; g < 4; ++g) {
                        _Float16 tmp[8];
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const uint16_t u = qs[4 * g + t];
                            tmp[2 * t + 0] = (_Float16) (d * (float) (int8_t) (u & 0xFF));
                            tmp[2 * t + 1] = (_Float16) (d * (float) (int8_t) (u >> 8));
                        }
                        *(uint4 *) (sK + key * GV_KSTR + b * QK8_0 + 8 * g) = *(const uint4 *) tmp;
                    }
                }
                {
                    const char * blk = Vb + gv_kv_row<ROWS>(rows_s, kbase + key) * nb21 + b * (int64_t) sizeof(block_q8_0);
                    const uint16_t d_bits = *(const uint16_t *) blk & ((ROWS ? rows_s[kbase + key] : 0) < 0 ? 0u : 0xffffu);
                    const float d = __half2float(__ushort_as_half(d_bits));
                    const uint16_t * qs = (const uint16_t *) (blk + sizeof(half));
#pragma unroll
                    for (int t = 0; t < QK8_0 / 2; ++t) {
                        const uint16_t u = qs[t];
                        sVt[(b * QK8_0 + 2 * t + 0) * GV_VTSTR + key] = (_Float16) (d * (float) (int8_t) (u & 0xFF));
                        sVt[(b * QK8_0 + 2 * t + 1) * GV_VTSTR + key] = (_Float16) (d * (float) (int8_t) (u >> 8));
                    }
                }
            }
        } else {
            for (int i = tid; i < GV_KC * (GV_D / 8); i += nthreads) {
                const int cc  = i / GV_KC;
                const int key = i % GV_KC;
                const uint4 kv = ggml_fattn_kv_row_load((const uint4 *) (Kb + gv_kv_row<ROWS>(rows_s, kbase + key) * nb11 + cc * 16), (ROWS ? rows_s[kbase + key] : 0));
                *(uint4 *) (sK + key * GV_KSTR + cc * 8) = kv;
                const uint4 vv = ggml_fattn_kv_row_load((const uint4 *) (Vb + gv_kv_row<ROWS>(rows_s, kbase + key) * nb21 + cc * 16), (ROWS ? rows_s[kbase + key] : 0));
                const _Float16 * vh = (const _Float16 *) &vv;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    sVt[(cc * 8 + t) * GV_VTSTR + key] = vh[t];
                }
            }
        }
        __syncthreads();

        gv_compute_chunk(tile_active, sK, sVt, sP, smask, qa, o, m_run, l_run, row_ok, row_q, scale, li, kq);
        __syncthreads();
    }

    // partials: Opart[(((split*n_seq + seq)*n_head_kv + hkv)*R + r)*D + d], MLpart[... r]
    if (tile_active) {
        const int64_t base_row = ((int64_t) (split * n_vseq + vseq) * n_head_kv + hkv) * Rs;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            if (!row_ok[v]) {
                continue;
            }
            const int r = 16 * w + 4 * kq + v;
            float * Or = Opart + (base_row + r) * GV_D;
#pragma unroll
            for (int nb = 0; nb < GV_D / 16; ++nb) {
                Or[nb * 16 + li] = o[nb][v];
            }
            if (li == 0) {
                MLpart[base_row + r] = make_float2(m_run[v], l_run[v]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, Opart, MLpart, scale, n_q_tot, gqa, n_head_kv, n_grp, G, plan, prefix, window,
        nb01, nb02, nb03, nb11, nb12, nb13, nb21, nb22, nb23, nb31, nb33, ne33, rows, rows_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
}

// one block per (row r, kv head, seq), one thread per d
static __global__ void gv_merge_kernel(
        const float * __restrict__ Opart, const float2 * __restrict__ MLpart, float * __restrict__ dst,
        const int n_splits, const int n_q_tot, const int gqa, const int n_head_kv, const int n_grp, const int G) {
    const int r    = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int vseq = blockIdx.z;
    const int n_seq = gridDim.z;           // virtual sequences
    const int d    = threadIdx.x;
    const int R    = gqa * G;              // row stride
    const int q0   = (vseq % n_grp) * G;
    const int n_q  = min(G, n_q_tot - q0);
    if (r >= gqa * n_q) {
        return;
    }

    float M = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = MLpart[((int64_t) (s * n_seq + vseq) * n_head_kv + hkv) * R + r];
        if (ml.y > 0.0f) {
            M = fmaxf(M, ml.x);
        }
    }
    float acc = 0.0f;
    float L   = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const int64_t row = ((int64_t) (s * n_seq + vseq) * n_head_kv + hkv) * R + r;
        const float2 ml = MLpart[row];
        if (ml.y > 0.0f) {
            const float f = __expf(ml.x - M);
            L   += f * ml.y;
            acc += f * Opart[row * GV_D + d];
        }
    }
    const int h = r / n_q;
    const int q = q0 + r % n_q;
    const int seq = vseq / n_grp;
    const int n_head = n_head_kv * gqa;
    dst[(((int64_t) seq * n_q_tot + q) * n_head + hkv * gqa + h) * GV_D + d] = L > 0.0f ? acc / L : 0.0f;
}

static __device__ __forceinline__ float gv_fwht64_wave_f32(float val, const int lane) {
    val *= 0.125f; // 1.0f / sqrtf(64.0f) exact
#pragma unroll
    for (int h = 1; h < 64; h *= 2) {
        const float val2 = __shfl_xor_sync(0xFFFFFFFF, val, h, 64);
        val = (lane & h) == 0 ? val + val2 : val2 - val;
    }
    return val;
}

static __global__ void gv_merge_fwht64_kernel(
        const float * __restrict__ Opart, const float2 * __restrict__ MLpart, float * __restrict__ dst,
        const int n_splits, const int n_q_tot, const int gqa, const int n_head_kv, const int n_grp, const int G) {
    const int r    = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int vseq = blockIdx.z;
    const int n_seq = gridDim.z;
    const int d    = threadIdx.x;
    const int R    = gqa * G;
    const int q0   = (vseq % n_grp) * G;
    const int n_q  = min(G, n_q_tot - q0);
    if (r >= gqa * n_q) {
        return;
    }

    float M = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = MLpart[((int64_t) (s * n_seq + vseq) * n_head_kv + hkv) * R + r];
        if (ml.y > 0.0f) {
            M = fmaxf(M, ml.x);
        }
    }
    float acc = 0.0f;
    float L   = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const int64_t row = ((int64_t) (s * n_seq + vseq) * n_head_kv + hkv) * R + r;
        const float2 ml = MLpart[row];
        if (ml.y > 0.0f) {
            const float f = __expf(ml.x - M);
            L   += f * ml.y;
            acc += f * Opart[row * GV_D + d];
        }
    }
    const int h = r / n_q;
    const int q = q0 + r % n_q;
    const int seq = vseq / n_grp;
    const int n_head = n_head_kv * gqa;
    const float out_v = gv_fwht64_wave_f32(L > 0.0f ? acc / L : 0.0f, d & 63);
    dst[(((int64_t) seq * n_q_tot + q) * n_head + hkv * gqa + h) * GV_D + d] = out_v;
}

// ---------------------------------------------------------------------------------------------------------------------
// GV-MINMAX-PERSEQ-SPLIT: Device-side per-sequence min-max split planner + ROWS_INPLACE verify & merge kernels.
// Keeps every baseline gv_fattn_kernel / gv_merge_kernel instantiation 100% untouched (0 removed, 0 regressions).
// Because gv_minmax_plan_kernel reads device `rows` directly inside the stream / HIP graph, replayed HIP graphs
// automatically adapt to changing per-sequence KV lengths with zero host synchronization.
static __global__ void __launch_bounds__(64) gv_minmax_plan_kernel(
        const int32_t * __restrict__ rows,
        const int64_t rows_s1,
        const int32_t n_rows,
        const int32_t n_seq,
        const int32_t n_chunks,
        const int32_t budget_B,
        const int32_t max_splits_per_seq,
        ggml_hip_gv_minmax_slot * __restrict__ slots,
        ggml_hip_gv_minmax_seq_span * __restrict__ seq_spans) {
    __shared__ int32_t s_live_chunks[GGML_HIP_GV_MINMAX_MAX_SEQ];
    __shared__ int32_t s_seq_splits[GGML_HIP_GV_MINMAX_MAX_SEQ];

    const int32_t tid = (int32_t) threadIdx.x;
    for (int32_t s = tid; s < n_seq; s += (int32_t) blockDim.x) {
        const int32_t live_rows = ggml_hip_gv_minmax_find_live_rows(rows + (int64_t) s * rows_s1, n_rows);
        int32_t c = (live_rows + GV_KC - 1) / GV_KC;
        if (c > n_chunks) {
            c = n_chunks;
        }
        s_live_chunks[s] = c;
    }
    __syncthreads();

    if (tid == 0) {
        ggml_hip_gv_minmax_plan_chunks(
            s_live_chunks, n_seq, budget_B, max_splits_per_seq, s_seq_splits, slots, seq_spans);
    }
}

template <bool KV_Q8, bool PIPE, bool LATE = false>
static __global__ void __launch_bounds__(PIPE ? 64 * GV_PIPE_MAX_WAVES : 64 * GV_MAX_WAVES, 1) gv_fattn_minmax_kernel(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const char * __restrict__ mask, float * __restrict__ Opart, float2 * __restrict__ MLpart,
        const float scale, const int n_q, const int gqa, const int n_head_kv,
        const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t nb11, const int64_t nb12,
        const int64_t nb21, const int64_t nb22,
        const int64_t nb31, const int64_t nb33, const int ne33,
        const int32_t * __restrict__ rows, const int64_t rows_s1,
        const ggml_hip_gv_minmax_slot * __restrict__ slots) {
#if defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
    const int slot = blockIdx.x;
    const ggml_hip_gv_minmax_slot slot_info = slots[slot];
    if (slot_info.seq < 0 || slot_info.c_begin >= slot_info.c_end) {
        return;
    }

    extern __shared__ char gv_smem[];
    _Float16 * sK   = (_Float16 *) gv_smem;
    _Float16 * sVt  = sK + GV_KC * GV_KSTR;
    _Float16 * sP0  = sVt + GV_D * GV_VTSTR;
    const int nthreads = blockDim.x;
    const int nwaves   = nthreads / 64;
    float    * smask   = (float *) (sP0 + nwaves * 16 * GV_PSTR);

    const int hkv     = blockIdx.y;
    const int seq     = slot_info.seq;
    const int c_begin = slot_info.c_begin;
    const int c_end   = slot_info.c_end;
    const int tid     = threadIdx.x;
    const int w       = tid / 64;
    const int l       = tid % 64;
    const int li      = l % 16;
    const int kq      = l / 16;

    const int R      = gqa * n_q;
    const int ntiles = (R + 15) / 16;
    const bool tile_active = w < ntiles;
    _Float16 * sP = sP0 + w * 16 * GV_PSTR;

    const char * Kb = K + hkv * nb12;
    const char * Vb = V + hkv * nb22;
    const int32_t * rows_s = rows + (int64_t) seq * rows_s1;
    const char * Mb = mask + (seq % ne33) * nb33;

    gv_halfx4 qa[GV_D / 16];
    {
        const int r = 16 * w + li;
        const bool valid = tile_active && r < R;
        const int h = valid ? r / n_q : 0;
        const int q = valid ? r % n_q : 0;
        const float * Qr = (const float *) (Q + seq * nb03 + (int64_t) (hkv * gqa + h) * nb02 + (int64_t) q * nb01);
#pragma unroll
        for (int s = 0; s < GV_D / 16; ++s) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                qa[s][t] = valid ? (_Float16) Qr[16 * s + 4 * kq + t] : (_Float16) 0.0f;
            }
        }
    }

    gv_floatx4 o[GV_D / 16];
#pragma unroll
    for (int nb = 0; nb < GV_D / 16; ++nb) {
        o[nb] = (gv_floatx4) {0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_run[4];
    float l_run[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        m_run[v] = -FLT_MAX / 2.0f;
        l_run[v] = 0.0f;
    }

    int row_q[4];
    bool row_ok[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int r = 16 * w + 4 * kq + v;
        row_ok[v] = tile_active && r < R;
        row_q[v]  = row_ok[v] ? r % n_q : 0;
    }

    if constexpr (PIPE) {
        constexpr int NK = KV_Q8 ? 1 : (GV_KC * (GV_D / 8) + 255) / 256;
        uint16_t rk[KV_Q8 ? 1 + QK8_0 / 2 : 1];
        uint16_t rv[KV_Q8 ? 1 + QK8_0 / 2 : 1];
        uint32_t fk[4 * NK];
        uint32_t fv[4 * NK];
        uint16_t rm[2];
        struct __attribute__((packed, aligned(2))) gv_q8_raw { uint32_t w[8]; uint16_t tail; };
        uint32_t kw[LATE ? 8 : 1];
        uint32_t vw[LATE ? 8 : 1];
        uint16_t kt = 0;
        uint16_t vt = 0;

        auto load_raw = [&](const int c) __attribute__((always_inline)) {
            const int kbase = c * GV_KC;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int i = tid + s * nthreads;
                if constexpr (LATE) {
                    if (i < n_q * GV_KC) {
                        rm[s] = *(const uint16_t *) (Mb + (i / GV_KC) * nb31 + (int64_t) (kbase + i % GV_KC) * sizeof(half));
                    }
                } else {
                    rm[s] = i < n_q * GV_KC ?
                        *(const uint16_t *) (Mb + (i / GV_KC) * nb31 + (int64_t) (kbase + i % GV_KC) * sizeof(half)) : (uint16_t) 0xFC00;
                }
            }
            if constexpr (KV_Q8) {
                if (tid < GV_KC * (GV_D / QK8_0)) {
                    const int b = tid / GV_KC, key = tid % GV_KC;
                    const uint16_t * pk = (const uint16_t *) (Kb + gv_kv_row<true>(rows_s, kbase + key) * nb11 + b * (int64_t) sizeof(block_q8_0));
                    const uint16_t * pv = (const uint16_t *) (Vb + gv_kv_row<true>(rows_s, kbase + key) * nb21 + b * (int64_t) sizeof(block_q8_0));
                    if constexpr (LATE) {
                        const gv_q8_raw * qk = (const gv_q8_raw *) pk;
                        const gv_q8_raw * qv = (const gv_q8_raw *) pv;
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            kw[t] = rows_s[kbase + key] < 0 ? 0 : qk->w[t];
                            vw[t] = rows_s[kbase + key] < 0 ? 0 : qv->w[t];
                        }
                        kt = rows_s[kbase + key] < 0 ? 0 : qk->tail;
                        vt = rows_s[kbase + key] < 0 ? 0 : qv->tail;
                    } else {
#pragma unroll
                        for (int t = 0; t < 1 + QK8_0 / 2; ++t) {
                            rk[t] = rows_s[kbase + key] < 0 ? 0 : pk[t];
                            rv[t] = rows_s[kbase + key] < 0 ? 0 : pv[t];
                        }
                    }
                }
            } else {
#pragma unroll
                for (int s = 0; s < NK; ++s) {
                    const int i = tid + s * nthreads;
                    if (i < GV_KC * (GV_D / 8)) {
                        const int cc = i / GV_KC, key = i % GV_KC;
                        const uint4 tk = ggml_fattn_kv_row_load((const uint4 *) (Kb + gv_kv_row<true>(rows_s, kbase + key) * nb11 + cc * 16), rows_s[kbase + key]);
                        const uint4 tv = ggml_fattn_kv_row_load((const uint4 *) (Vb + gv_kv_row<true>(rows_s, kbase + key) * nb21 + cc * 16), rows_s[kbase + key]);
                        fk[4 * s + 0] = tk.x; fk[4 * s + 1] = tk.y; fk[4 * s + 2] = tk.z; fk[4 * s + 3] = tk.w;
                        fv[4 * s + 0] = tv.x; fv[4 * s + 1] = tv.y; fv[4 * s + 2] = tv.z; fv[4 * s + 3] = tv.w;
                    }
                }
            }
        };

        auto raw_k = [&](const int k) __attribute__((always_inline)) -> uint16_t {
            if constexpr (LATE) {
                return k == QK8_0 / 2 ? kt : (uint16_t) (kw[k / 2] >> (16 * (k % 2)));
            } else {
                return rk[k];
            }
        };
        auto raw_v = [&](const int k) __attribute__((always_inline)) -> uint16_t {
            if constexpr (LATE) {
                return k == QK8_0 / 2 ? vt : (uint16_t) (vw[k / 2] >> (16 * (k % 2)));
            } else {
                return rv[k];
            }
        };

        auto store_raw = [&]() __attribute__((always_inline)) -> int {
            int any = 0;
            if constexpr (LATE) {
                uint32_t x0 = kt, x1 = vt, x2 = rm[0], x3 = rm[1];
                asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3));
                kt = (uint16_t) x0; vt = (uint16_t) x1; rm[0] = (uint16_t) x2; rm[1] = (uint16_t) x3;
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int i = tid + s * nthreads;
                if (i < n_q * GV_KC) {
                    const float mv = __half2float(__ushort_as_half(rm[s]));
                    smask[i] = mv;
                    any |= mv != -INFINITY;
                }
            }
            if constexpr (KV_Q8) {
                if (tid < GV_KC * (GV_D / QK8_0)) {
                    const int b = tid / GV_KC, key = tid % GV_KC;
                    const float dk = __half2float(__ushort_as_half(raw_k(0)));
                    const float dv = __half2float(__ushort_as_half(raw_v(0)));
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        _Float16 tmp[8];
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const uint16_t u = raw_k(1 + 4 * g + t);
                            tmp[2 * t + 0] = (_Float16) (dk * (float) (int8_t) (u & 0xFF));
                            tmp[2 * t + 1] = (_Float16) (dk * (float) (int8_t) (u >> 8));
                        }
                        *(uint4 *) (sK + key * GV_KSTR + b * QK8_0 + 8 * g) = *(const uint4 *) tmp;
                    }
#pragma unroll
                    for (int t = 0; t < QK8_0 / 2; ++t) {
                        const uint16_t u = raw_v(1 + t);
                        sVt[(b * QK8_0 + 2 * t + 0) * GV_VTSTR + key] = (_Float16) (dv * (float) (int8_t) (u & 0xFF));
                        sVt[(b * QK8_0 + 2 * t + 1) * GV_VTSTR + key] = (_Float16) (dv * (float) (int8_t) (u >> 8));
                    }
                }
            } else {
#pragma unroll
                for (int s = 0; s < NK; ++s) {
                    const int i = tid + s * nthreads;
                    if (i < GV_KC * (GV_D / 8)) {
                        const int cc = i / GV_KC, key = i % GV_KC;
                        *(uint4 *) (sK + key * GV_KSTR + cc * 8) = make_uint4(fk[4 * s + 0], fk[4 * s + 1], fk[4 * s + 2], fk[4 * s + 3]);
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const uint16_t hb = (uint16_t) (fv[4 * s + t / 2] >> (16 * (t % 2)));
                            *(uint16_t *) (sVt + (cc * 8 + t) * GV_VTSTR + key) = hb;
                        }
                    }
                }
            }
            return any;
        };

        load_raw(c_begin);
        for (int c = c_begin; c < c_end; ++c) {
            const int live = __syncthreads_or(store_raw());
            if (c + 1 < c_end) {
                load_raw(c + 1);
            }
            if (live) {
                gv_compute_chunk(tile_active, sK, sVt, sP, smask, qa, o, m_run, l_run, row_ok, row_q, scale, li, kq);
            }
            __syncthreads();
        }
    } else {
        for (int c = c_begin; c < c_end; ++c) {
            const int kbase = c * GV_KC;

            int any_live = 0;
            for (int i = tid; i < n_q * GV_KC; i += nthreads) {
                const int q = i / GV_KC;
                const int j = i % GV_KC;
                const float mv = __half2float(*(const half *) (Mb + q * nb31 + (int64_t) (kbase + j) * sizeof(half)));
                smask[q * GV_KC + j] = mv;
                any_live |= mv != -INFINITY;
            }
            if (!__syncthreads_or(any_live)) {
                continue;
            }

            if constexpr (KV_Q8) {
                for (int i = tid; i < GV_KC * (GV_D / QK8_0); i += nthreads) {
                    const int b   = i / GV_KC;
                    const int key = i % GV_KC;
                    {
                        const char * blk = Kb + gv_kv_row<true>(rows_s, kbase + key) * nb11 + b * (int64_t) sizeof(block_q8_0);
                        const float d = __half2float(ggml_fattn_kv_row_load((const half *) blk, rows_s[kbase + key]));
                        const uint16_t * qs = (const uint16_t *) (blk + sizeof(half));
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            _Float16 tmp[8];
#pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                const uint16_t u = qs[4 * g + t];
                                tmp[2 * t + 0] = (_Float16) (d * (float) (int8_t) (u & 0xFF));
                                tmp[2 * t + 1] = (_Float16) (d * (float) (int8_t) (u >> 8));
                            }
                            *(uint4 *) (sK + key * GV_KSTR + b * QK8_0 + 8 * g) = *(const uint4 *) tmp;
                        }
                    }
                    {
                        const char * blk = Vb + gv_kv_row<true>(rows_s, kbase + key) * nb21 + b * (int64_t) sizeof(block_q8_0);
                        const float d = __half2float(ggml_fattn_kv_row_load((const half *) blk, rows_s[kbase + key]));
                        const uint16_t * qs = (const uint16_t *) (blk + sizeof(half));
#pragma unroll
                        for (int t = 0; t < QK8_0 / 2; ++t) {
                            const uint16_t u = qs[t];
                            sVt[(b * QK8_0 + 2 * t + 0) * GV_VTSTR + key] = (_Float16) (d * (float) (int8_t) (u & 0xFF));
                            sVt[(b * QK8_0 + 2 * t + 1) * GV_VTSTR + key] = (_Float16) (d * (float) (int8_t) (u >> 8));
                        }
                    }
                }
            } else {
                for (int i = tid; i < GV_KC * (GV_D / 8); i += nthreads) {
                    const int cc  = i / GV_KC;
                    const int key = i % GV_KC;
                    const uint4 kv = ggml_fattn_kv_row_load((const uint4 *) (Kb + gv_kv_row<true>(rows_s, kbase + key) * nb11 + cc * 16), rows_s[kbase + key]);
                    *(uint4 *) (sK + key * GV_KSTR + cc * 8) = kv;
                    const uint4 vv = ggml_fattn_kv_row_load((const uint4 *) (Vb + gv_kv_row<true>(rows_s, kbase + key) * nb21 + cc * 16), rows_s[kbase + key]);
                    const _Float16 * vh = (const _Float16 *) &vv;
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        sVt[(cc * 8 + t) * GV_VTSTR + key] = vh[t];
                    }
                }
            }
            __syncthreads();

            gv_compute_chunk(tile_active, sK, sVt, sP, smask, qa, o, m_run, l_run, row_ok, row_q, scale, li, kq);
            __syncthreads();
        }
    }

    if (tile_active) {
        const int64_t base_row = ((int64_t) slot * n_head_kv + hkv) * R;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            if (!row_ok[v]) {
                continue;
            }
            const int r = 16 * w + 4 * kq + v;
            float * Or = Opart + (base_row + r) * GV_D;
#pragma unroll
            for (int nb = 0; nb < GV_D / 16; ++nb) {
                Or[nb * 16 + li] = o[nb][v];
            }
            if (li == 0) {
                MLpart[base_row + r] = make_float2(m_run[v], l_run[v]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, Opart, MLpart, scale, n_q, gqa, n_head_kv,
        nb01, nb02, nb03, nb11, nb12, nb21, nb22, nb31, nb33, ne33, rows, rows_s1, slots);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
}

static __global__ void __launch_bounds__(GV_D) gv_merge_minmax_kernel(
        const float * __restrict__ Opart, const float2 * __restrict__ MLpart, float * __restrict__ dst,
        const ggml_hip_gv_minmax_seq_span * __restrict__ seq_spans,
        const int n_q, const int gqa, const int n_head_kv) {
    const int r   = blockIdx.x;
    const int hkv = blockIdx.y;
    const int seq = blockIdx.z;
    const int d   = threadIdx.x;
    const int R   = gqa * n_q;
    if (r >= R) {
        return;
    }

    const ggml_hip_gv_minmax_seq_span span = seq_spans[seq];
    const int s_begin = span.slot_begin;
    const int s_end   = s_begin + span.slot_count;

    float M = -FLT_MAX;
    for (int s = s_begin; s < s_end; ++s) {
        const float2 ml = MLpart[((int64_t) s * n_head_kv + hkv) * R + r];
        if (ml.y > 0.0f) {
            M = fmaxf(M, ml.x);
        }
    }
    float acc = 0.0f;
    float L   = 0.0f;
    for (int s = s_begin; s < s_end; ++s) {
        const int64_t row = ((int64_t) s * n_head_kv + hkv) * R + r;
        const float2 ml = MLpart[row];
        if (ml.y > 0.0f) {
            const float f = __expf(ml.x - M);
            L   += f * ml.y;
            acc += f * Opart[row * GV_D + d];
        }
    }
    const int h      = r / n_q;
    const int q      = r % n_q;
    const int n_head = n_head_kv * gqa;
    dst[(((int64_t) seq * n_q + q) * n_head + hkv * gqa + h) * GV_D + d] = L > 0.0f ? acc / L : 0.0f;
}


// ---------------------------------------------------------------------------------------------------------------------
// GGML_HIP_VATTN_RF=7: wave-independent split-K streaming verify attention for q8_0 K/V (design:
// /mnt/raid0/llm/tmp/vattn-rf7-design-20261125.md). No LDS and no barrier inside the key loop: each wave streams its own
// 16-key chunks global -> VGPR straight into the MFMA operands, with the next chunk's loads in flight while it computes.
//   S^T[key][row] = K Q^T : A = K  (lane l%16 = key, kq = l/16 owns d in [64kq, 64kq+64) = two whole q8_0 blocks, 68 B,
//                                   4-byte aligned -> 4 dwordx4 + 1 dword), B = Q^T (Q fragments resident).
//   The S^T D layout (lane l%16 = row, 4 consecutive keys per lane) is exactly the B operand of
//   O^T[d][row] = V^T P^T, so P never leaves the registers. A = V^T with the d permutation d = 16*(l%16) + n for output
//   tile n: lane l%16 = i reads 16 contiguous bytes (one half of q8_0 block i/2) of each of its 4 keys.
//   Every O^T value a lane holds belongs to its row l%16, so the online-softmax rescale is a per-lane scalar.
// A workgroup is 4 waves on one (row tile, split, KV head) sharing the Q tile in LDS (read-only after one barrier); wave
// w takes chunks cb + w, cb + w + 4, ...; per wave one K set (issued right after the previous QK^T) and one V set
// (issued right after the previous PV) are in flight. The 4 wave partials are combined once per split in LDS in a fixed
// order, then a parallel merge combines the splits in index order: deterministic run to run.
#define GV7_WAVES 4
#define GV7_KC    16

#if defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
typedef uint32_t gv7_u32x4 __attribute__((ext_vector_type(4)));
typedef gv7_u32x4 gv7_u32x4_a4 __attribute__((aligned(4)));
typedef uint32_t gv7_u32x2 __attribute__((ext_vector_type(2)));
typedef _Float16 gv7_halfx2 __attribute__((ext_vector_type(2)));

// K group of one chunk (issued right after the previous chunk's QK^T) and V group (issued right after its PV): one
// register set each, so a wave holds 17 + 2 + 24 raw dwords instead of two full chunks.
struct gv7_kraw {
    gv7_u32x4 k[4];   // K bytes [68kq, 68kq+64) of key c0 + l%16
    uint32_t  k16;    // K bytes [68kq+64, 68kq+68)
    gv7_u32x2 m;      // 4 f16 mask values (keys c0 + 4kq .. +3, query row of lane l%16)
};
struct gv7_vraw {
    gv7_u32x4 v[4];   // V 16-byte coalesced quad window (68*m + 16*q + (q>=2 ? 4 : 0)), keys c0 + 4kq + t
    uint32_t  vb;     // V bridge dword (offset 68*m + 32) for key c0 + 4kq + (li & 3)
};

// uniform (SGPR) chunk bases + 32-bit lane offsets, so the loads use the saddr form and hold no 64-bit VGPR pointers
static __device__ __forceinline__ void gv7_load_k(gv7_kraw & r, const char * __restrict__ kc, const uint32_t koff,
        const char * __restrict__ mc, const uint32_t moff) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r.k[i] = *(const gv7_u32x4_a4 *) (kc + koff + 16 * i);
    }
    r.k16 = *(const uint32_t *) (kc + koff + 64);
    r.m   = *(const gv7_u32x2 *) (mc + moff);
}

static __device__ __forceinline__ void gv7_load_v(gv7_vraw & r, const char * __restrict__ vc, const int64_t nb21,
        const uint32_t vwoff, const uint32_t vboff) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const char * p = vc + t * nb21;
        r.v[t] = *(const gv7_u32x4_a4 *) (p + vwoff);
    }
    r.vb = *(const uint32_t *) (vc + vboff);
}

static __device__ __forceinline__ void gv7_unpack_v_scales(
        const gv7_vraw & r, const int vq_lane,
        gv7_halfx2 & vs01, gv7_halfx2 & vs23) {
    const uint32_t d0_0 = (uint32_t) __builtin_amdgcn_mov_dpp((int) (uint32_t) r.v[0][0], 0x00, 0xf, 0xf, true);
    const uint32_t d0_1 = (uint32_t) __builtin_amdgcn_mov_dpp((int) (uint32_t) r.v[1][0], 0x00, 0xf, 0xf, true);
    const uint32_t d0_2 = (uint32_t) __builtin_amdgcn_mov_dpp((int) (uint32_t) r.v[2][0], 0x00, 0xf, 0xf, true);
    const uint32_t d0_3 = (uint32_t) __builtin_amdgcn_mov_dpp((int) (uint32_t) r.v[3][0], 0x00, 0xf, 0xf, true);
    const uint32_t br_0 = (uint32_t) __builtin_amdgcn_mov_dpp((int) r.vb, 0x00, 0xf, 0xf, true);
    const uint32_t br_1 = (uint32_t) __builtin_amdgcn_mov_dpp((int) r.vb, 0x55, 0xf, 0xf, true);
    const uint32_t br_2 = (uint32_t) __builtin_amdgcn_mov_dpp((int) r.vb, 0xaa, 0xf, 0xf, true);
    const uint32_t br_3 = (uint32_t) __builtin_amdgcn_mov_dpp((int) r.vb, 0xff, 0xf, 0xf, true);
    const uint16_t sc0 = (uint16_t) ((vq_lane < 2) ? (d0_0 & 0xffffu) : (br_0 >> 16));
    const uint16_t sc1 = (uint16_t) ((vq_lane < 2) ? (d0_1 & 0xffffu) : (br_1 >> 16));
    const uint16_t sc2 = (uint16_t) ((vq_lane < 2) ? (d0_2 & 0xffffu) : (br_2 >> 16));
    const uint16_t sc3 = (uint16_t) ((vq_lane < 2) ? (d0_3 & 0xffffu) : (br_3 >> 16));
    vs01 = __builtin_bit_cast(gv7_halfx2, (uint32_t) sc0 | ((uint32_t) sc1 << 16));
    vs23 = __builtin_bit_cast(gv7_halfx2, (uint32_t) sc2 | ((uint32_t) sc3 << 16));
}

template <int W>
static __device__ __forceinline__ void gv7_unpack_v_word(
        const gv7_vraw & r, const int vq_lane, const int vshift,
        uint32_t (&vq_w)[4], const uint32_t xor_mask) {
    if constexpr (W < 3) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t lo = r.v[t][W];
            const uint32_t hi = r.v[t][W + 1];
            vq_w[t] = __builtin_amdgcn_alignbyte(hi, lo, vshift) ^ xor_mask;
        }
    } else {
        auto do_t = [&](const int t, const uint32_t br_w) __attribute__((always_inline)) {
            const uint32_t lo   = r.v[t][3];
            const uint32_t rv0  = r.v[t][0];
            const uint32_t q1_w = (uint32_t) __builtin_amdgcn_mov_dpp((int) rv0, 0x55, 0xf, 0xf, true);
            const uint32_t hi   = (vq_lane == 0) ? q1_w : br_w;
            vq_w[t] = __builtin_amdgcn_alignbyte(hi, lo, vshift) ^ xor_mask;
        };
        do_t(0, (uint32_t) __builtin_amdgcn_mov_dpp((int) r.vb, 0x00, 0xf, 0xf, true));
        do_t(1, (uint32_t) __builtin_amdgcn_mov_dpp((int) r.vb, 0x55, 0xf, 0xf, true));
        do_t(2, (uint32_t) __builtin_amdgcn_mov_dpp((int) r.vb, 0xaa, 0xf, 0xf, true));
        do_t(3, (uint32_t) __builtin_amdgcn_mov_dpp((int) r.vb, 0xff, 0xf, 0xf, true));
    }
}

template <int T>
static __device__ __forceinline__ void gv7_unpack_v_key(
        const gv7_vraw & r, const int vq_lane, const int vshift,
        uint32_t (&vq_t)[4], uint16_t & sc_t, const uint32_t xor_mask) {
    constexpr int br_dpp = (T == 0) ? 0x00 : (T == 1) ? 0x55 : (T == 2) ? 0xaa : 0xff;
    const uint32_t rv0 = r.v[T][0];
    const uint32_t rv1 = r.v[T][1];
    const uint32_t rv2 = r.v[T][2];
    const uint32_t rv3 = r.v[T][3];
    const uint32_t d0_w = (uint32_t) __builtin_amdgcn_mov_dpp((int) rv0,  0x00,   0xf, 0xf, true);
    const uint32_t q1_w = (uint32_t) __builtin_amdgcn_mov_dpp((int) rv0,  0x55,   0xf, 0xf, true);
    const uint32_t br_w = (uint32_t) __builtin_amdgcn_mov_dpp((int) r.vb, br_dpp, 0xf, 0xf, true);
    const uint32_t tail = (vq_lane == 0) ? q1_w : br_w;
    vq_t[0] = __builtin_amdgcn_alignbyte(rv1,  rv0, vshift) ^ xor_mask;
    vq_t[1] = __builtin_amdgcn_alignbyte(rv2,  rv1, vshift) ^ xor_mask;
    vq_t[2] = __builtin_amdgcn_alignbyte(rv3,  rv2, vshift) ^ xor_mask;
    vq_t[3] = __builtin_amdgcn_alignbyte(tail, rv3, vshift) ^ xor_mask;
    sc_t    = (uint16_t) ((vq_lane < 2) ? (d0_w & 0xffffu) : (br_w >> 16));
}

static __device__ __forceinline__ void gv7_unpack_v_q8(
        const gv7_vraw & r, const int vq_lane, const int vshift,
        uint32_t (&vq)[4][4], uint16_t (&sc)[4], const uint32_t xor_mask) {
    gv7_unpack_v_key<0>(r, vq_lane, vshift, vq[0], sc[0], xor_mask);
    gv7_unpack_v_key<1>(r, vq_lane, vshift, vq[1], sc[1], xor_mask);
    gv7_unpack_v_key<2>(r, vq_lane, vshift, vq[2], sc[2], xor_mask);
    gv7_unpack_v_key<3>(r, vq_lane, vshift, vq[3], sc[3], xor_mask);
}

// 4 signed bytes of x -> 4 halves * s2 (exact integer via the 0x6400 magic, one f16 rounding in the scale product)
static __device__ __forceinline__ gv_halfx4 gv7_deq4(uint32_t x, const gv7_halfx2 s2) {
    x ^= 0x80808080u;
    const uint32_t lo = __builtin_amdgcn_perm(0x64646464u, x, 0x04010400u);
    const uint32_t hi = __builtin_amdgcn_perm(0x64646464u, x, 0x04030402u);
    const gv7_halfx2 off = {(_Float16) 1152.0f, (_Float16) 1152.0f};
    const gv7_halfx2 a = (__builtin_bit_cast(gv7_halfx2, lo) - off) * s2;
    const gv7_halfx2 b = (__builtin_bit_cast(gv7_halfx2, hi) - off) * s2;
    return (gv_halfx4) {a.x, a.y, b.x, b.y};
}

// S^T = K Q^T over d (16 MFMA steps, d = 64kq + 4s + t); Q^T fragments read from LDS (row stride GV7_QSTR halves)
static __device__ __forceinline__ gv_floatx4 gv7_qk(const gv7_kraw & r, const _Float16 * __restrict__ sq) {
    uint32_t kd[17];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        kd[i] = r.k[i / 4][i % 4];
    }
    kd[16] = r.k16;
    const _Float16 ks0 = __builtin_bit_cast(_Float16, (uint16_t) (kd[0] & 0xffffu));
    const _Float16 ks1 = __builtin_bit_cast(_Float16, (uint16_t) (kd[8] >> 16));
    const gv7_halfx2 ks0x2 = {ks0, ks0};
    const gv7_halfx2 ks1x2 = {ks1, ks1};
    gv_floatx4 S = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const gv_halfx4 qb = *(const gv_halfx4 *) (sq + 4 * s);
        const uint32_t x = s < 8 ? __builtin_amdgcn_alignbyte(kd[s + 1], kd[s], 2) : kd[s + 1];
        const gv_halfx4 ka = gv7_deq4(x, s < 8 ? ks0x2 : ks1x2);
        S = __builtin_amdgcn_mfma_f32_16x16x16f16(ka, qb, S, 0, 0, 0);
    }
    return S;
}

// online softmax over the lane's 4 keys of row l%16; returns P^T (the PV B operand) and the O rescale factor
static __device__ __forceinline__ gv_halfx4 gv7_softmax(const gv_floatx4 S, const gv7_u32x2 mraw, float & m_run,
        float & l_run, const float scale, float & alpha, float (&p)[4], int key, int left) {
    // ROCm 6.2 Clang 18 miscompiles __builtin_bit_cast directly on ext_vector_type element (mraw.y -> mraw.x);
    // materialize scalar uint32_t locals first so Clang emits extractelement before the bitcast.
    const uint32_t m01 = mraw.x;
    const uint32_t m23 = mraw.y;
    const gv7_halfx2 mk01 = __builtin_bit_cast(gv7_halfx2, m01);
    const gv7_halfx2 mk23 = __builtin_bit_cast(gv7_halfx2, m23);
    float sv[4];
    sv[0] = S[0] * scale + (float) mk01.x;
    sv[1] = S[1] * scale + (float) mk01.y;
    sv[2] = S[2] * scale + (float) mk23.x;
    sv[3] = S[3] * scale + (float) mk23.y;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (key + i < left) {
            sv[i] = -INFINITY;
        }
    }
    float mx = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
    mx = fmaxf(mx, __shfl_xor(mx, 16));
    mx = fmaxf(mx, __shfl_xor(mx, 32));
    const float m_new = fmaxf(m_run, mx);          // m_run starts at -FLT_MAX: finite even for an all -inf chunk
    alpha = __expf(m_run - m_new);
    m_run = m_new;
    float psum = 0.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        p[v] = __expf(sv[v] - m_new);
        psum += p[v];
    }
    l_run = l_run * alpha + psum;
    return (gv_halfx4) {(_Float16) p[0], (_Float16) p[1], (_Float16) p[2], (_Float16) p[3]};
}

// O^T = V^T P^T, d = 16*(l%16) + n
template <int W>
static __device__ __forceinline__ void gv7_pv_word(
        const gv7_vraw & r, const gv7_halfx2 vs01, const gv7_halfx2 vs23,
        const gv7_halfx2 off, const gv_halfx4 pb, gv_floatx4 (&o)[GV_D / 16], const int vq_lane, const int vshift) {
    uint32_t vq_w[4];
    gv7_unpack_v_word<W>(r, vq_lane, vshift, vq_w, 0x80808080u);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t sel = (uint32_t) b | 0x0c00u | ((uint32_t) (4 + b) << 16) | 0x0c000000u;
        const uint32_t x01 = __builtin_amdgcn_perm(vq_w[1], vq_w[0], sel) | 0x64006400u;
        const uint32_t x23 = __builtin_amdgcn_perm(vq_w[3], vq_w[2], sel) | 0x64006400u;
        const gv7_halfx2 a01 = (__builtin_bit_cast(gv7_halfx2, x01) - off) * vs01;
        const gv7_halfx2 a23 = (__builtin_bit_cast(gv7_halfx2, x23) - off) * vs23;
        const gv_halfx4 va = {a01.x, a01.y, a23.x, a23.y};
        o[4 * W + b] = __builtin_amdgcn_mfma_f32_16x16x16f16(va, pb, o[4 * W + b], 0, 0, 0);
    }
}

static __device__ __forceinline__ void gv7_pv(const gv7_vraw & r, const gv_halfx4 pb, const float alpha,
        gv_floatx4 (&o)[GV_D / 16], const int vq_lane, const int vshift) {
    gv7_halfx2 vs01, vs23;
    gv7_unpack_v_scales(r, vq_lane, vs01, vs23);
    const gv7_halfx2 off = {(_Float16) 1152.0f, (_Float16) 1152.0f};
    if (__any(alpha != 1.0f)) {
#pragma unroll
        for (int n = 0; n < GV_D / 16; ++n) {
            o[n] *= alpha;
        }
    }
    gv7_pv_word<0>(r, vs01, vs23, off, pb, o, vq_lane, vshift);
    gv7_pv_word<1>(r, vs01, vs23, off, pb, o, vq_lane, vshift);
    gv7_pv_word<2>(r, vs01, vs23, off, pb, o, vq_lane, vshift);
    gv7_pv_word<3>(r, vs01, vs23, off, pb, o, vq_lane, vshift);
}

// GGML_HIP_VATTN_RF7_PREC (VATTN-ROOFLINE-5 r2): the same lane data through v_mfma_f32_16x16x4f32, one f16 MFMA = 4 f32
// MFMAs on sub-step t (A[i][k=kq] / B[k=kq][j] = element t of the f16 fragment). Dequant q*d is exact in f32 and P/Q stay
// f32, so no operand is rounded to f16 (C21/RF1 round Q, K, V and P to f16).
static __device__ __forceinline__ void gv7_k4f(const uint32_t x, const float d, float (&k)[4]) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        k[t] = (float) (int8_t) (uint8_t) (x >> (8 * t)) * d;
    }
}

static __device__ __forceinline__ gv_floatx4 gv7_qk32(const gv7_kraw & r, const float * __restrict__ sq) {
    uint32_t kd[17];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        kd[i] = r.k[i / 4][i % 4];
    }
    kd[16] = r.k16;
    const float ks0 = (float) __builtin_bit_cast(_Float16, (uint16_t) (kd[0] & 0xffffu));
    const float ks1 = (float) __builtin_bit_cast(_Float16, (uint16_t) (kd[8] >> 16));
    gv_floatx4 S = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const float4 qb = *(const float4 *) (sq + 4 * s);
        const uint32_t x = s < 8 ? __builtin_amdgcn_alignbyte(kd[s + 1], kd[s], 2) : kd[s + 1];
        float ka[4];
        gv7_k4f(x, s < 8 ? ks0 : ks1, ka);
        S = __builtin_amdgcn_mfma_f32_16x16x4f32(ka[0], qb.x, S, 0, 0, 0);
        S = __builtin_amdgcn_mfma_f32_16x16x4f32(ka[1], qb.y, S, 0, 0, 0);
        S = __builtin_amdgcn_mfma_f32_16x16x4f32(ka[2], qb.z, S, 0, 0, 0);
        S = __builtin_amdgcn_mfma_f32_16x16x4f32(ka[3], qb.w, S, 0, 0, 0);
    }
    return S;
}

static __device__ __forceinline__ void gv7_pv32(const gv7_vraw & r, const float (&p)[4], const float alpha,
        gv_floatx4 (&o)[GV_D / 16], const int vq_lane, const int vshift) {
    uint32_t vq[4][4];
    uint16_t sc_u16[4];
    gv7_unpack_v_q8(r, vq_lane, vshift, vq, sc_u16, 0u);
    float sc[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        sc[t] = (float) __builtin_bit_cast(_Float16, sc_u16[t]);
    }
#pragma unroll
    for (int n = 0; n < GV_D / 16; ++n) {
        o[n] *= alpha;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float va = (float) (int8_t) (uint8_t) (vq[t][n / 4] >> (8 * (n % 4))) * sc[t];
            o[n] = __builtin_amdgcn_mfma_f32_16x16x4f32(va, p[t], o[n], 0, 0, 0);
        }
    }
}

// ---------------- Wave 35B: V = Q4_0 (K stays Q8_0) ----------------
typedef gv7_u32x2 gv7_u32x2_a4 __attribute__((aligned(4)));

// lane (li = l%16, q = li&3, m = li>>2), key t = 4kq + t: dwords [36m + 8q, 36m + 8q + 12) of the V row
// (D = 256: max 36*3 + 8*3 + 12 = 144 = 8 * sizeof(block_q4_0) = nb21, all offsets 4-byte aligned)
struct gv7_vraw_q4 {
    gv7_u32x2 a[4];   // dw0, dw1
    uint32_t  c[4];   // dw2
};
static_assert(sizeof(block_q4_0) == 18, "Q4_0 block");

static __device__ __forceinline__ uint32_t gv7_q4_voff(const int vm_pair, const int vq_lane) {
    return (uint32_t) (36 * vm_pair + 8 * vq_lane);
}

static __device__ __forceinline__ void gv7_load_v(gv7_vraw_q4 & r, const char * __restrict__ vc, const int64_t nb21,
        const uint32_t vwoff, const uint32_t /*vboff (unused)*/) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const char * p = vc + t * nb21 + vwoff;
        r.a[t] = *(const gv7_u32x2_a4 *) p;
        r.c[t] = *(const uint32_t *) (p + 8);
    }
}

// own qs word I (I=0: qs[8*(q&1) + 0..3], I=1: qs[8*(q&1) + 4..7]) of key t
template <int I>
static __device__ __forceinline__ uint32_t gv7_q4_own(const gv7_vraw_q4 & r, const int t, const int vq_lane, const int vshift) {
    const uint32_t dw0 = r.a[t].x;
    const uint32_t dw1 = r.a[t].y;
    const uint32_t dw2 = r.c[t];
    const bool     lo2 = vq_lane < 2;
    const uint32_t lo  = lo2 ? dw0 : dw1;
    const uint32_t mid = lo2 ? dw1 : dw2;
    if constexpr (I == 0) {
        return __builtin_amdgcn_alignbyte(mid, lo, vshift);
    } else {
        return __builtin_amdgcn_alignbyte(dw2, mid, vshift);
    }
}

static __device__ __forceinline__ void gv7_unpack_v_scales(
        const gv7_vraw_q4 & r, const int vq_lane, gv7_halfx2 & vs01, gv7_halfx2 & vs23) {
    const bool odd = (vq_lane & 1) != 0;
    uint16_t sc[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t own = r.a[t].x;
        const uint32_t par = (uint32_t) __builtin_amdgcn_mov_dpp((int) own, 0xB1, 0xf, 0xf, true);  // quad_perm [1,0,3,2]
        const uint32_t src = odd ? par : own;
        sc[t] = (uint16_t) ((vq_lane < 2) ? (src & 0xffffu) : (src >> 16));
    }
    vs01 = __builtin_bit_cast(gv7_halfx2, (uint32_t) sc[0] | ((uint32_t) sc[1] << 16));
    vs23 = __builtin_bit_cast(gv7_halfx2, (uint32_t) sc[2] | ((uint32_t) sc[3] << 16));
}

// vq_w[t] byte k = 4-bit code (0..15) of element 16*(q&1) + 4W + k of key t (same contract as the Q8 path, unsigned)
template <int W>
static __device__ __forceinline__ void gv7_unpack_v_word(
        const gv7_vraw_q4 & r, const int vq_lane, const int vshift, uint32_t (&vq_w)[4]) {
    const bool     odd     = (vq_lane & 1) != 0;
    const bool     use_own = (odd == (W >= 2));   // even lane owns qs[0..7] (W 0,1), odd owns qs[8..15] (W 2,3)
    const uint32_t nsh     = odd ? 4u : 0u;       // even: low nibbles (elems 0..15), odd: high (16..31)
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t own = gv7_q4_own<W & 1>(r, t, vq_lane, vshift);
        const uint32_t par = (uint32_t) __builtin_amdgcn_mov_dpp((int) own, 0xB1, 0xf, 0xf, true);
        const uint32_t src = use_own ? own : par;
        vq_w[t] = (src >> nsh) & 0x0F0F0F0Fu;
    }
}

// 4 keys' word W -> 4 MFMA A fragments (n = 4W + b); (1024 + nib) - 1032 = nib - 8 exact, one rounding in * d
static __device__ __forceinline__ void gv7_q4_va(const uint32_t (&vq_w)[4], const gv7_halfx2 vs01, const gv7_halfx2 vs23,
        gv_halfx4 (&va)[4]) {
    const gv7_halfx2 off = {(_Float16) 1032.0f, (_Float16) 1032.0f};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t sel = (uint32_t) b | 0x0c00u | ((uint32_t) (4 + b) << 16) | 0x0c000000u;
        const uint32_t x01 = __builtin_amdgcn_perm(vq_w[1], vq_w[0], sel) | 0x64006400u;
        const uint32_t x23 = __builtin_amdgcn_perm(vq_w[3], vq_w[2], sel) | 0x64006400u;
        const gv7_halfx2 a01 = (__builtin_bit_cast(gv7_halfx2, x01) - off) * vs01;
        const gv7_halfx2 a23 = (__builtin_bit_cast(gv7_halfx2, x23) - off) * vs23;
        va[b] = (gv_halfx4) {a01.x, a01.y, a23.x, a23.y};
    }
}

template <int W>
static __device__ __forceinline__ void gv7_pv_word_q4(const gv7_vraw_q4 & r, const gv7_halfx2 vs01, const gv7_halfx2 vs23,
        const gv_halfx4 pb, gv_floatx4 (&o)[GV_D / 16], const int vq_lane, const int vshift) {
    uint32_t vq_w[4];
    gv7_unpack_v_word<W>(r, vq_lane, vshift, vq_w);
    gv_halfx4 va[4];
    gv7_q4_va(vq_w, vs01, vs23, va);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        o[4 * W + b] = __builtin_amdgcn_mfma_f32_16x16x16f16(va[b], pb, o[4 * W + b], 0, 0, 0);
    }
}

static __device__ __forceinline__ void gv7_pv(const gv7_vraw_q4 & r, const gv_halfx4 pb, const float alpha,
        gv_floatx4 (&o)[GV_D / 16], const int vq_lane, const int vshift) {
    gv7_halfx2 vs01, vs23;
    gv7_unpack_v_scales(r, vq_lane, vs01, vs23);
    if (__any(alpha != 1.0f)) {
#pragma unroll
        for (int n = 0; n < GV_D / 16; ++n) {
            o[n] *= alpha;
        }
    }
    gv7_pv_word_q4<0>(r, vs01, vs23, pb, o, vq_lane, vshift);
    gv7_pv_word_q4<1>(r, vs01, vs23, pb, o, vq_lane, vshift);
    gv7_pv_word_q4<2>(r, vs01, vs23, pb, o, vq_lane, vshift);
    gv7_pv_word_q4<3>(r, vs01, vs23, pb, o, vq_lane, vshift);
}

// PREC 1/2 (f32 MFMA) variant: only so gv7_kernel<1|2, true> compiles; the dispatcher instantiates VQ4 for PREC 0 only
static __device__ __forceinline__ void gv7_pv32(const gv7_vraw_q4 & r, const float (&p)[4], const float alpha,
        gv_floatx4 (&o)[GV_D / 16], const int vq_lane, const int vshift) {
    gv7_halfx2 vs01, vs23;
    gv7_unpack_v_scales(r, vq_lane, vs01, vs23);
    const float sc[4] = {(float) vs01.x, (float) vs01.y, (float) vs23.x, (float) vs23.y};
    uint32_t vq[4][4];   // [W][t]
    gv7_unpack_v_word<0>(r, vq_lane, vshift, vq[0]);
    gv7_unpack_v_word<1>(r, vq_lane, vshift, vq[1]);
    gv7_unpack_v_word<2>(r, vq_lane, vshift, vq[2]);
    gv7_unpack_v_word<3>(r, vq_lane, vshift, vq[3]);
#pragma unroll
    for (int n = 0; n < GV_D / 16; ++n) {
        o[n] *= alpha;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float va = (float) ((int) ((vq[n / 4][t] >> (8 * (n % 4))) & 0xFu) - 8) * sc[t];
            o[n] = __builtin_amdgcn_mfma_f32_16x16x4f32(va, p[t], o[n], 0, 0, 0);
        }
    }
}
#endif // defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)

#define GV7_QSTR32 (GV_D + 4)    // PREC 2 sQ row stride (floats): 1040 B, 16-byte aligned rows
#define GV7_QSTR  (GV_D + 8)     // sQ row stride (halves): 528 B, 16-byte aligned rows, 2-way banked fragment reads
#define GV7_SLOT  ((GV_D / 16) * 4 * 64)   // floats: one wave's O^T partial (16 KB)

// grid (row tile, split, n_vseq * KV head), 4 waves, 2 WG per CU (8 waves/CU; launch_bounds 3 keeps PREC==0 <=168 VGPR / Occ=3).
// Opart rows: (((split * n_vseq + vs) * n_head_kv + hkv) * R + r), MLpart = (max, sum).
template <int PREC, bool VQ4 = false>
static __global__ void __launch_bounds__(64 * GV7_WAVES, PREC == 0 ? 3 : 2) gv7_kernel(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const char * __restrict__ mask, float * __restrict__ Opart, float2 * __restrict__ MLpart,
        const float scale, const int n_q, const int G, const int n_grp, const int n_vseq, const int ne33,
        const int gqa, const int n_head_kv, const gv_swa_plan plan, const int prefix, const int window,
        const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t nb11, const int64_t nb12, const int64_t nb13,
        const int64_t nb21, const int64_t nb22, const int64_t nb23,
        const int64_t nb31, const int64_t nb33) {
#if defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
    // sQ (16 x GV7_QSTR f16, 8.4 KB) during the key loop; one O slot (16 KB) for the end-of-split combine; sml apart
    constexpr int SBUF_FLOATS = (PREC == 2 && 16 * GV7_QSTR32 > GV7_SLOT) ? 16 * GV7_QSTR32 : GV7_SLOT;
    __shared__ float sbuf[SBUF_FLOATS];
    __shared__ float sml[GV7_WAVES * 32];
    _Float16 * sQ = (_Float16 *) sbuf;
    float * sQ32 = sbuf;

    const int tile  = blockIdx.x;
    const int split = blockIdx.y;
    const int z     = blockIdx.z;
    const int hkv   = z % n_head_kv;
    const int vs    = z / n_head_kv;
    const int seq   = vs / n_grp;
    const int grp   = vs % n_grp;
    const int q0    = grp * G;
    const int nq_g  = min(G, n_q - q0);
    const int tid   = threadIdx.x;
    const int w     = __builtin_amdgcn_readfirstlane(tid / 64);
    const int l     = tid % 64;
    const int li    = l % 16;
    const int kq    = l / 16;
    const int R     = gqa * G;

    const char * Qs = Q    + (int64_t) seq * nb03;
    const char * Ms = mask + (int64_t) (seq % ne33) * nb33 + (int64_t) q0 * nb31;

    // Q tile -> LDS as f16 [row][d]: thread -> row tid/16, 16 d at 16*(tid%16)
    {
        const int rr = tid / 16;
        const int r  = 16 * tile + rr;
        const int h  = r / G;
        const int ql = r % G;
        const bool ok = (r < R) && (ql < nq_g);
        const float4 * Qr = (const float4 *) (Qs + (int64_t) (hkv * gqa + (ok ? h : 0)) * nb02 + (int64_t) (ok ? (q0 + ql) : 0) * nb01) + 4 * (tid % 16);
        float4 f[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] = ok ? Qr[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if constexpr (PREC == 2) {
            float4 * dq = (float4 *) (sQ32 + rr * GV7_QSTR32 + 16 * (tid % 16));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dq[i] = f[i];
            }
        } else {
            gv_halfx4 hq[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hq[i] = (gv_halfx4) {(_Float16) f[i].x, (_Float16) f[i].y, (_Float16) f[i].z, (_Float16) f[i].w};
            }
            gv_halfx4 * dq = (gv_halfx4 *) (sQ + rr * GV7_QSTR + 16 * (tid % 16));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dq[i] = hq[i];
            }
        }
    }
    __syncthreads();
    const _Float16 * sq = sQ + li * GV7_QSTR + 64 * kq;   // B operand of lane (row li, kq): + 4s per MFMA step
    const float * sq32 = sQ32 + li * GV7_QSTR32 + 64 * kq;

    gv_floatx4 o[GV_D / 16];
#pragma unroll
    for (int n = 0; n < GV_D / 16; ++n) {
        o[n] = (gv_floatx4) {0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_run = -FLT_MAX;
    float l_run = 0.0f;

    const int  r     = 16 * tile + li;
    const int  ql    = r % G;
    const bool valid = (r < R) && (ql < nq_g);
    const int  qm    = valid ? ql : 0;
    // per-lane 32-bit byte offsets (the chunk / head part of every address is uniform)
    const int vq_lane = li & 3;
    const int vm_pair = li >> 2;
    const int vshift  = (vq_lane < 2) ? 2 : 0;
    const uint32_t vrow  = (uint32_t) (4 * kq) * (uint32_t) nb21;
    using gv7_vraw_t = typename std::conditional<VQ4, gv7_vraw_q4, gv7_vraw>::type;
    const uint32_t vwoff = vrow + (VQ4 ? gv7_q4_voff(vm_pair, vq_lane)
                                       : (uint32_t) (68 * vm_pair + 16 * vq_lane + ((vq_lane & 2) ? 4 : 0)));
    const uint32_t vboff = (uint32_t) (4 * kq + vq_lane) * (uint32_t) nb21 + (uint32_t) (68 * vm_pair + 32);
    const uint32_t koff  = (uint32_t) li * (uint32_t) nb11 + 68u * (uint32_t) kq;
    const uint32_t moff  = (uint32_t) qm * (uint32_t) nb31 + 8u * (uint32_t) kq;

    const char * Kh = K + (int64_t) seq * nb13 + (int64_t) hkv * nb12;
    const char * Vh = V + (int64_t) seq * nb23 + (int64_t) hkv * nb22;
    const gv_swa_range range = gv_swa_split_range(plan, split);
    const int cb = range.c_beg;
    const int ce = range.c_end;

    const int64_t k_step = (int64_t) GV7_WAVES * GV7_KC * nb11;
    const int64_t v_step = (int64_t) GV7_WAVES * GV7_KC * nb21;
    const int64_t m_step = (int64_t) GV7_WAVES * GV7_KC * 2;
    gv7_kraw rk;
    gv7_vraw_t rv;
    int c = cb + w;
    const char * kc = Kh + (int64_t) c * GV7_KC * nb11;
    const char * vc = Vh + (int64_t) c * GV7_KC * nb21;
    const char * mc = Ms + (int64_t) c * GV7_KC * 2;
    if (c < ce) {
        gv7_load_k(rk, kc, koff, mc, moff);
        gv7_load_v(rv, vc, nb21, vwoff, vboff);
    }
    for (; c < ce; c += GV7_WAVES) {
        const bool has_next = (c + GV7_WAVES) < ce;
        if constexpr (PREC < 2) {
            // Wave-uniform conditional step clamped in-bounds on the final iter: unconditional K/V prefetch
            // eliminates the control-flow merge that forced SIInsertWaitcnts to emit s_waitcnt vmcnt(0),
            // while uniform SGPR pointer stepping avoids 64-bit VGPR address multiplies.
            kc += has_next ? k_step : 0;
            vc += has_next ? v_step : 0;
            mc += has_next ? m_step : 0;
        }
        gv_floatx4 S;
        if constexpr (PREC == 2) {
            S = gv7_qk32(rk, sq32);
        } else {
            S = gv7_qk(rk, sq);
        }
        const gv7_u32x2 mraw = rk.m;
        if constexpr (PREC == 2) {
            if (has_next) {
                kc += k_step;
                mc += m_step;
                gv7_load_k(rk, kc, koff, mc, moff);
            }
        } else {
            gv7_load_k(rk, kc, koff, mc, moff);
        }
        float alpha;
        float pf[4];
        const gv_halfx4 pb = gv7_softmax(S, mraw, m_run, l_run, scale, alpha, pf, c * GV7_KC + 4 * kq,
                gv_swa_draft_left_bound(prefix, q0 + qm, window));
        if constexpr (PREC >= 1) {
            gv7_pv32(rv, pf, alpha, o, vq_lane, vshift);
        } else {
            gv7_pv(rv, pb, alpha, o, vq_lane, vshift);
        }
        if constexpr (PREC == 2) {
            if (has_next) {
                vc += v_step;
                gv7_load_v(rv, vc, nb21, vwoff, vboff);
            }
        } else {
            gv7_load_v(rv, vc, nb21, vwoff, vboff);
        }
    }

    // row sum over the 4 kq lane groups (m_run is already uniform across them)
    l_run += __shfl_xor(l_run, 16);
    l_run += __shfl_xor(l_run, 32);

    // ---- combine the 4 wave partials of this workgroup in a fixed order ((O3 + O2) + O1) + O0 -> deterministic
    if (kq == 0) {
        sml[w * 32 + li]      = m_run;
        sml[w * 32 + 16 + li] = l_run;
    }
    __syncthreads();   // also: every wave is past its last sQ read, so sbuf may now hold O
    float M = -FLT_MAX;
#pragma unroll
    for (int u = 0; u < GV7_WAVES; ++u) {
        if (sml[u * 32 + 16 + li] > 0.0f) {
            M = fmaxf(M, sml[u * 32 + li]);
        }
    }
    float Lt = 0.0f;
#pragma unroll
    for (int u = GV7_WAVES - 1; u >= 0; --u) {
        const float lu = sml[u * 32 + 16 + li];
        Lt += lu > 0.0f ? __expf(sml[u * 32 + li] - M) * lu : 0.0f;
    }
    const float f_self = l_run > 0.0f ? __expf(m_run - M) : 0.0f;
#pragma unroll
    for (int n = 0; n < GV_D / 16; ++n) {
        o[n] *= f_self;
    }
#pragma unroll
    for (int u = GV7_WAVES - 1; u >= 0; --u) {
        if (w == u) {
            if (u < GV7_WAVES - 1) {
#pragma unroll
                for (int n = 0; n < GV_D / 16; ++n) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        o[n][v] += sbuf[(n * 4 + v) * 64 + l];
                    }
                }
            }
            if (u > 0) {
#pragma unroll
                for (int n = 0; n < GV_D / 16; ++n) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        sbuf[(n * 4 + v) * 64 + l] = o[n][v];
                    }
                }
            }
        }
        if (u > 0) {
            __syncthreads();
        }
    }
    if (w == 0 && valid) {
        const int64_t row = (((int64_t) split * n_vseq + vs) * n_head_kv + hkv) * R + r;
        float * op = Opart + row * GV_D;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
#pragma unroll
            for (int n4 = 0; n4 < 4; ++n4) {
                float4 f;
                f.x = o[4 * n4 + 0][v];
                f.y = o[4 * n4 + 1][v];
                f.z = o[4 * n4 + 2][v];
                f.w = o[4 * n4 + 3][v];
                *(float4 *) (op + 16 * (4 * kq + v) + 4 * n4) = f;
            }
        }
        if (kq == 0) {
            MLpart[row] = make_float2(M, Lt);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, Opart, MLpart, scale, n_q, G, n_grp, n_vseq, ne33, gqa, n_head_kv, plan, prefix, window,
                     nb01, nb02, nb03, nb11, nb12, nb13, nb21, nb22, nb23, nb31, nb33);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
}

// ---------------------------------------------------------------------------------------------------------------------
// RF7-v2 Shared-KV Multi-Tile Verify FA (gv7_mt_kernel<NT>, NT in {2, 3}, PREC=0 FP16 MFMA):
// Shares each K and V HBM load AND i8->f16 dequantization across NT contiguous 16-row query tiles (32 or 48 query rows),
// eliminating NT-fold redundant KV HBM bandwidth at verify widths M=3..8 (e.g. 27B DFlash2 M=8: R=48 -> NT=3 = 3.0x less
// KV HBM traffic!). Zero __syncthreads() inside the KV loop; 1 WG/CU (512 total VGPR+AGPR per SIMD on gfx90a -> 0 spills).
#if defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
struct gv7_konly {
    gv7_u32x4 k[4];
    uint32_t  k16;
};

static __device__ __forceinline__ void gv7_load_k_only(gv7_konly & r, const char * __restrict__ kc, const uint32_t koff) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r.k[i] = *(const gv7_u32x4_a4 *) (kc + koff + 16 * i);
    }
    r.k16 = *(const uint32_t *) (kc + koff + 64);
}

template <int NT>
static __device__ __forceinline__ void gv7_qk_mt(
        const gv7_konly & r, const _Float16 * __restrict__ sq0, gv_floatx4 (&S)[NT]) {
    uint32_t kd[17];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        kd[i] = r.k[i / 4][i % 4];
    }
    kd[16] = r.k16;
    const _Float16 ks0 = __builtin_bit_cast(_Float16, (uint16_t) (kd[0] & 0xffffu));
    const _Float16 ks1 = __builtin_bit_cast(_Float16, (uint16_t) (kd[8] >> 16));
    const gv7_halfx2 ks0x2 = {ks0, ks0};
    const gv7_halfx2 ks1x2 = {ks1, ks1};
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        S[t] = (gv_floatx4) {0.0f, 0.0f, 0.0f, 0.0f};
    }
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const uint32_t x = s < 8 ? __builtin_amdgcn_alignbyte(kd[s + 1], kd[s], 2) : kd[s + 1];
        const gv_halfx4 ka = gv7_deq4(x, s < 8 ? ks0x2 : ks1x2);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const gv_halfx4 qb = *(const gv_halfx4 *) (sq0 + t * (16 * GV7_QSTR) + 4 * s);
            S[t] = __builtin_amdgcn_mfma_f32_16x16x16f16(ka, qb, S[t], 0, 0, 0);
        }
    }
}

template <int NT, int W>
static __device__ __forceinline__ void gv7_pv_mt_word(
        const gv7_vraw & r, const gv7_halfx2 vs01, const gv7_halfx2 vs23,
        const gv7_halfx2 off, const gv_halfx4 (&pb)[NT], const float (&alpha)[NT],
        gv_floatx4 (&o)[NT][GV_D / 16], const int vq_lane, const int vshift) {
    uint32_t vq_w[4];
    gv7_unpack_v_word<W>(r, vq_lane, vshift, vq_w, 0x80808080u);
    gv_halfx4 va[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t sel = (uint32_t) b | 0x0c00u | ((uint32_t) (4 + b) << 16) | 0x0c000000u;
        const uint32_t x01 = __builtin_amdgcn_perm(vq_w[1], vq_w[0], sel) | 0x64006400u;
        const uint32_t x23 = __builtin_amdgcn_perm(vq_w[3], vq_w[2], sel) | 0x64006400u;
        const gv7_halfx2 a01 = (__builtin_bit_cast(gv7_halfx2, x01) - off) * vs01;
        const gv7_halfx2 a23 = (__builtin_bit_cast(gv7_halfx2, x23) - off) * vs23;
        va[b] = (gv_halfx4) {a01.x, a01.y, a23.x, a23.y};
    }
#pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        const gv_halfx4 pm = pb[mt];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int n = 4 * W + b;
            o[mt][n] = __builtin_amdgcn_mfma_f32_16x16x16f16(va[b], pm, o[mt][n], 0, 0, 0);
        }
        if constexpr (NT != 2) {
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

// Wave 35A TRIM-1: pin 128-bit AGPR tuple in-place inside the rescale branch so LLVM cannot hoist
// v_accvgpr_read out of the branch AND keeps o[mt][n] coalesced in a[N:N+3] (0 v_accvgpr_mov, packed v_pk_mul_f32).
static __device__ __forceinline__ void gv7_scale_agpr4(gv_floatx4 & o4, const float s) {
    asm volatile("" : "+a"(o4));
    o4 *= s;
    asm volatile("" : "+a"(o4));
}

template <int NT>
static __device__ __forceinline__ void gv7_pv_mt(
        const gv7_vraw & r, const gv_halfx4 (&pb)[NT], const float (&alpha)[NT],
        gv_floatx4 (&o)[NT][GV_D / 16], const int vq_lane, const int vshift) {
    gv7_halfx2 vs01, vs23;
    gv7_unpack_v_scales(r, vq_lane, vs01, vs23);
    const gv7_halfx2 off = {(_Float16) 1152.0f, (_Float16) 1152.0f};
    // Wave 35A TRIM-1: one wave-uniform rescale branch (x1.0 is exact for tiles whose max did not move).
    bool need = false;
#pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        need |= (alpha[mt] != 1.0f);
    }
    if constexpr (NT == 3) {
        if (__any(need)) {
            // AGPR-resident rescale; asm volatile("+a") keeps o[mt][n] in AGPRs across the branch entry/exit
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
#pragma unroll
                for (int n = 0; n < GV_D / 16; ++n) {
                    gv7_scale_agpr4(o[mt][n], alpha[mt]);
                }
            }
        }
    } else {
        // NT==2: o lives in VGPRs (256-reg budget, no AGPR tax) -> keep the C++ form
        if (__any(need)) {
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
#pragma unroll
                for (int n = 0; n < GV_D / 16; ++n) {
                    o[mt][n] *= alpha[mt];
                }
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0); // nothing from PV may migrate above the rescale join
    gv7_pv_mt_word<NT, 0>(r, vs01, vs23, off, pb, alpha, o, vq_lane, vshift);
    gv7_pv_mt_word<NT, 1>(r, vs01, vs23, off, pb, alpha, o, vq_lane, vshift);
    gv7_pv_mt_word<NT, 2>(r, vs01, vs23, off, pb, alpha, o, vq_lane, vshift);
    gv7_pv_mt_word<NT, 3>(r, vs01, vs23, off, pb, alpha, o, vq_lane, vshift);
}

// Wave 35B: Q4_0-V multi-tile PV, same Wave 35A TRIM-1 rescale (AGPR-pinned for NT==3) as the Q8 overload above
template <int NT, int W>
static __device__ __forceinline__ void gv7_pv_mt_word_q4(const gv7_vraw_q4 & r, const gv7_halfx2 vs01, const gv7_halfx2 vs23,
        const gv_halfx4 (&pb)[NT], gv_floatx4 (&o)[NT][GV_D / 16], const int vq_lane, const int vshift) {
    uint32_t vq_w[4];
    gv7_unpack_v_word<W>(r, vq_lane, vshift, vq_w);
    gv_halfx4 va[4];
    gv7_q4_va(vq_w, vs01, vs23, va);
#pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        const gv_halfx4 pm = pb[mt];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int n = 4 * W + b;
            o[mt][n] = __builtin_amdgcn_mfma_f32_16x16x16f16(va[b], pm, o[mt][n], 0, 0, 0);
        }
        if constexpr (NT != 2) {
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

template <int NT>
static __device__ __forceinline__ void gv7_pv_mt(
        const gv7_vraw_q4 & r, const gv_halfx4 (&pb)[NT], const float (&alpha)[NT],
        gv_floatx4 (&o)[NT][GV_D / 16], const int vq_lane, const int vshift) {
    gv7_halfx2 vs01, vs23;
    gv7_unpack_v_scales(r, vq_lane, vs01, vs23);
    bool need = false;
#pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        need |= (alpha[mt] != 1.0f);
    }
    if constexpr (NT == 3) {
        if (__any(need)) {
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
#pragma unroll
                for (int n = 0; n < GV_D / 16; ++n) {
                    gv7_scale_agpr4(o[mt][n], alpha[mt]);
                }
            }
        }
    } else {
        if (__any(need)) {
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
#pragma unroll
                for (int n = 0; n < GV_D / 16; ++n) {
                    o[mt][n] *= alpha[mt];
                }
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0); // nothing from PV may migrate above the rescale join
    gv7_pv_mt_word_q4<NT, 0>(r, vs01, vs23, pb, o, vq_lane, vshift);
    gv7_pv_mt_word_q4<NT, 1>(r, vs01, vs23, pb, o, vq_lane, vshift);
    gv7_pv_mt_word_q4<NT, 2>(r, vs01, vs23, pb, o, vq_lane, vshift);
    gv7_pv_mt_word_q4<NT, 3>(r, vs01, vs23, pb, o, vq_lane, vshift);
}
#endif // defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)

template <int NT, bool VQ4 = false>
static __global__ void __launch_bounds__(64 * GV7_WAVES, NT == 2 ? 2 : 1) gv7_mt_kernel(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const char * __restrict__ mask, float * __restrict__ Opart, float2 * __restrict__ MLpart,
        const float scale, const int n_q, const int G, const int n_grp, const int n_vseq, const int ne33,
        const int gqa, const int n_head_kv, const gv_swa_plan plan, const int prefix, const int window,
        const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t nb11, const int64_t nb12, const int64_t nb13,
        const int64_t nb21, const int64_t nb22, const int64_t nb23,
        const int64_t nb31, const int64_t nb33) {
#if defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
    constexpr int Q_FLOATS = (NT * 16 * GV7_QSTR) / 2;
    __shared__ float sbuf[Q_FLOATS > GV7_SLOT ? Q_FLOATS : GV7_SLOT];
    __shared__ float sml[GV7_WAVES * 32];
    _Float16 * sQ = (_Float16 *) sbuf;

    const int tile_base = blockIdx.x * NT;
    const int split     = blockIdx.y;
    const int z         = blockIdx.z;
    const int hkv       = z % n_head_kv;
    const int vs        = z / n_head_kv;
    const int seq       = vs / n_grp;
    const int grp       = vs % n_grp;
    const int q0        = grp * G;
    const int nq_g      = min(G, n_q - q0);
    const int tid       = threadIdx.x;
    const int w         = __builtin_amdgcn_readfirstlane(tid / 64);
    const int l         = tid % 64;
    const int li        = l % 16;
    const int kq        = l / 16;
    const int R         = gqa * G;

    const char * Qs = Q    + (int64_t) seq * nb03;
    const char * Ms = mask + (int64_t) (seq % ne33) * nb33 + (int64_t) q0 * nb31;

    // Load NT x 16 Q rows -> LDS as f16
    {
        const int rr = tid / 16;
        const int c4 = tid % 16;
#pragma unroll
        for (int mt = 0; mt < NT; ++mt) {
            const int r  = 16 * (tile_base + mt) + rr;
            const int h  = r / G;
            const int ql = r % G;
            const bool ok = (r < R) && (ql < nq_g);
            const float4 * Qr = (const float4 *) (Qs + (int64_t) (hkv * gqa + (ok ? h : 0)) * nb02 + (int64_t) (ok ? (q0 + ql) : 0) * nb01) + 4 * c4;
            gv_halfx4 * dq = (gv_halfx4 *) (sQ + (mt * 16 + rr) * GV7_QSTR + 16 * c4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 f = ok ? Qr[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                dq[i] = (gv_halfx4) {(_Float16) f.x, (_Float16) f.y, (_Float16) f.z, (_Float16) f.w};
            }
        }
    }
    __syncthreads();

    const _Float16 * sq0 = sQ + li * GV7_QSTR + 64 * kq;
    uint32_t moff[NT];
    int left[NT];
    float    m_run[NT];
    float    l_run[NT];
    gv_floatx4 o[NT][GV_D / 16];
#pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        const int r_i = 16 * (tile_base + mt) + li;
        const int ql  = r_i % G;
        const int qm  = (r_i < R && ql < nq_g) ? ql : 0;
        left[mt] = gv_swa_draft_left_bound(prefix, q0 + qm, window);
        moff[mt]  = (uint32_t) qm * (uint32_t) nb31 + 8u * (uint32_t) kq;
        m_run[mt] = -FLT_MAX;
        l_run[mt] = 0.0f;
#pragma unroll
        for (int n = 0; n < GV_D / 16; ++n) {
            o[mt][n] = (gv_floatx4) {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const int vq_lane = li & 3;
    const int vm_pair = li >> 2;
    const int vshift  = (vq_lane < 2) ? 2 : 0;
    const uint32_t vrow  = (uint32_t) (4 * kq) * (uint32_t) nb21;
    using gv7_vraw_t = typename std::conditional<VQ4, gv7_vraw_q4, gv7_vraw>::type;
    const uint32_t vwoff = vrow + (VQ4 ? gv7_q4_voff(vm_pair, vq_lane)
                                       : (uint32_t) (68 * vm_pair + 16 * vq_lane + ((vq_lane & 2) ? 4 : 0)));
    const uint32_t vboff = (uint32_t) (4 * kq + vq_lane) * (uint32_t) nb21 + (uint32_t) (68 * vm_pair + 32);
    const uint32_t koff  = (uint32_t) li * (uint32_t) nb11 + 68u * (uint32_t) kq;

    const char * Kh = K + (int64_t) seq * nb13 + (int64_t) hkv * nb12;
    const char * Vh = V + (int64_t) seq * nb23 + (int64_t) hkv * nb22;
    const gv_swa_range range = gv_swa_split_range(plan, split);
    const int cb = range.c_beg;
    const int ce = range.c_end;

    int c = cb + w;
#define GV7_KC_PTR(C_) (Kh + (int64_t) (C_) * GV7_KC * nb11)
#define GV7_VC_PTR(C_) (Vh + (int64_t) (C_) * GV7_KC * nb21)
#define GV7_MC_PTR(C_) (Ms + (int64_t) (C_) * GV7_KC * 2)
    if constexpr (NT == 2) {
        gv7_konly rk;
        gv7_vraw_t rv;
        const int64_t k_step = (int64_t) GV7_WAVES * GV7_KC * nb11;
        const int64_t v_step = (int64_t) GV7_WAVES * GV7_KC * nb21;
        const int64_t m_step = (int64_t) GV7_WAVES * GV7_KC * 2;
        const char * kc = Kh + (int64_t) c * GV7_KC * nb11;
        const char * vc = Vh + (int64_t) c * GV7_KC * nb21;
        const char * mc = Ms + (int64_t) c * GV7_KC * 2;
        // Wave 35A TRIM-2: mask prefetched 1 chunk ahead, issued after K(next) and before V(next)
        gv7_u32x2 mcur[NT];
        if (c < ce) {
            gv7_load_k_only(rk, kc, koff);
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                mcur[mt] = *(const gv7_u32x2 *) (mc + moff[mt]);
            }
            gv7_load_v(rv, vc, nb21, vwoff, vboff);
        }
        for (; c < ce; c += GV7_WAVES) {
            const bool has_next = (c + GV7_WAVES) < ce;
            kc += has_next ? k_step : 0;
            vc += has_next ? v_step : 0;
            mc += has_next ? m_step : 0;
            gv_floatx4 S[NT];
            gv7_qk_mt<NT>(rk, sq0, S);
            gv7_load_k_only(rk, kc, koff);
            gv7_u32x2 mnext[NT];
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                mnext[mt] = *(const gv7_u32x2 *) (mc + moff[mt]);
            }
            __builtin_amdgcn_sched_barrier(0); // pin issue order: K(n), M(n) before softmax / V
            float     alpha[NT];
            gv_halfx4 pb[NT];
            float     pf_unused[4];
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                pb[mt] = gv7_softmax(S[mt], mcur[mt], m_run[mt], l_run[mt], scale, alpha[mt], pf_unused,
                    c * GV7_KC + 4 * kq, left[mt]);
            }
            gv7_pv_mt<NT>(rv, pb, alpha, o, vq_lane, vshift);
            gv7_load_v(rv, vc, nb21, vwoff, vboff);
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                mcur[mt] = mnext[mt];
            }
        }
    } else {
        gv7_konly rk;
        gv7_vraw_t rv;
        // Wave 35A TRIM-2: mask prefetched 1 chunk ahead, issued after K(next) and before V(next)
        gv7_u32x2 mcur[NT];
        if (c < ce) {
            gv7_load_k_only(rk, GV7_KC_PTR(c), koff);
            const char * mc0 = GV7_MC_PTR(c);
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                mcur[mt] = *(const gv7_u32x2 *) (mc0 + moff[mt]);
            }
            gv7_load_v(rv, GV7_VC_PTR(c), nb21, vwoff, vboff);
        }
        for (; c < ce; c += GV7_WAVES) {
            const int cn = (c + GV7_WAVES < ce) ? (c + GV7_WAVES) : c;
            gv_floatx4 S[NT];
            gv7_qk_mt<NT>(rk, sq0, S);
            gv7_load_k_only(rk, GV7_KC_PTR(cn), koff);
            gv7_u32x2 mnext[NT];
            const char * mcn = GV7_MC_PTR(cn);
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                mnext[mt] = *(const gv7_u32x2 *) (mcn + moff[mt]);
            }
            __builtin_amdgcn_sched_barrier(0); // pin issue order: K(n), M(n) before softmax / V
            float     alpha[NT];
            gv_halfx4 pb[NT];
            float     pf_unused[4];
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                pb[mt] = gv7_softmax(S[mt], mcur[mt], m_run[mt], l_run[mt], scale, alpha[mt], pf_unused,
                    c * GV7_KC + 4 * kq, left[mt]);
            }
            gv7_pv_mt<NT>(rv, pb, alpha, o, vq_lane, vshift);
            gv7_load_v(rv, GV7_VC_PTR(cn), nb21, vwoff, vboff);
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                mcur[mt] = mnext[mt];
            }
        }
    }
#undef GV7_KC_PTR
#undef GV7_VC_PTR
#undef GV7_MC_PTR

    // Deterministic per-tile combine reusing sbuf (all waves done with sQ after the first barrier)
    // MUST unroll so o[mt][n] stays in VGPR/AGPR instead of spilling 768 B to private scratch!
#pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        const int r_i = 16 * (tile_base + mt) + li;
        l_run[mt] += __shfl_xor(l_run[mt], 16);
        l_run[mt] += __shfl_xor(l_run[mt], 32);
        if (kq == 0) {
            sml[w * 32 + li]      = m_run[mt];
            sml[w * 32 + 16 + li] = l_run[mt];
        }
        __syncthreads();
        float M = -FLT_MAX;
#pragma unroll
        for (int u = 0; u < GV7_WAVES; ++u) {
            if (sml[u * 32 + 16 + li] > 0.0f) {
                M = fmaxf(M, sml[u * 32 + li]);
            }
        }
        float Lt = 0.0f;
#pragma unroll
        for (int u = GV7_WAVES - 1; u >= 0; --u) {
            const float lu = sml[u * 32 + 16 + li];
            Lt += lu > 0.0f ? __expf(sml[u * 32 + li] - M) * lu : 0.0f;
        }
        const float f_self = l_run[mt] > 0.0f ? __expf(m_run[mt] - M) : 0.0f;
#pragma unroll
        for (int n = 0; n < GV_D / 16; ++n) {
            o[mt][n] *= f_self;
        }
#pragma unroll
        for (int u = GV7_WAVES - 1; u >= 0; --u) {
            if (w == u) {
                if (u < GV7_WAVES - 1) {
#pragma unroll
                    for (int n = 0; n < GV_D / 16; ++n) {
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            o[mt][n][v] += sbuf[(n * 4 + v) * 64 + l];
                        }
                    }
                }
                if (u > 0) {
#pragma unroll
                    for (int n = 0; n < GV_D / 16; ++n) {
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            sbuf[(n * 4 + v) * 64 + l] = o[mt][n][v];
                        }
                    }
                }
            }
            if (u > 0) {
                __syncthreads();
            }
        }
        if (w == 0 && r_i < R && (r_i % G) < nq_g) {
            const int64_t row = (((int64_t) split * n_vseq + vs) * n_head_kv + hkv) * R + r_i;
            float * op = Opart + row * GV_D;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
#pragma unroll
                for (int n4 = 0; n4 < 4; ++n4) {
                    float4 f;
                    f.x = o[mt][4 * n4 + 0][v];
                    f.y = o[mt][4 * n4 + 1][v];
                    f.z = o[mt][4 * n4 + 2][v];
                    f.w = o[mt][4 * n4 + 3][v];
                    *(float4 *) (op + 16 * (4 * kq + v) + 4 * n4) = f;
                }
            }
            if (kq == 0) {
                MLpart[row] = make_float2(M, Lt);
            }
        }
        if (mt + 1 < NT) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, Opart, MLpart, scale, n_q, G, n_grp, n_vseq, ne33, gqa, n_head_kv, plan, prefix, window,
                     nb01, nb02, nb03, nb11, nb12, nb13, nb21, nb22, nb23, nb31, nb33);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave 27 P4: RF7 KPF-41 ROWS_INPLACE (rows != nullptr, unified KV cache, np >= 2 multi-seq verify).
// Skips all-padding chunks (__all(rr < 0)) in 1 cycle; branchless max(rr, 0) K loads + __shfl(rr, 4*kq+t, 16) V loads
// achieve 100% coalesced 5-load K + 5-load V reads with zero scratch promotion and zero spills.
#if defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
static __device__ __forceinline__ void gv7_rows_load_k_only(
        gv7_konly & r, const char * __restrict__ Kh, const uint32_t nb11_u32,
        const uint32_t koff_inrow, const int32_t rr) {
    const uint32_t kr   = (rr < 0) ? 0u : (uint32_t) rr;
    const uint32_t koff = kr * nb11_u32 + koff_inrow;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r.k[i] = rr < 0 ? gv7_u32x4_a4{} : *(const gv7_u32x4_a4 *) (Kh + koff + 16u * i);
    }
    r.k16 = ggml_fattn_kv_row_load((const uint32_t *) (Kh + koff + 64u), rr);
}

static __device__ __forceinline__ void gv7_rows_load_k(
        gv7_kraw & r, const char * __restrict__ Kh, const uint32_t nb11_u32,
        const uint32_t koff_inrow, const char * __restrict__ mc, const uint32_t moff,
        const int32_t rr) {
    const uint32_t kr   = (rr < 0) ? 0u : (uint32_t) rr;
    const uint32_t koff = kr * nb11_u32 + koff_inrow;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r.k[i] = rr < 0 ? gv7_u32x4_a4{} : *(const gv7_u32x4_a4 *) (Kh + koff + 16u * i);
    }
    r.k16 = ggml_fattn_kv_row_load((const uint32_t *) (Kh + koff + 64u), rr);
    r.m   = *(const gv7_u32x2 *) (mc + moff);
}

static __device__ __forceinline__ void gv7_rows_load_v(
        gv7_vraw & r, const char * __restrict__ Vh, const uint32_t nb21_u32,
        const uint32_t vwoff_inrow, const uint32_t vboff_inrow,
        const int kq, const int vq_lane, const int32_t rr) {
    const int32_t  r_vb  = __shfl(rr, 4 * kq + vq_lane, 16);
    const uint32_t vr_vb = (r_vb < 0) ? 0u : (uint32_t) r_vb;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int32_t  rt = __shfl(rr, 4 * kq + t, 16);
        const uint32_t vr = (rt < 0) ? 0u : (uint32_t) rt;
        r.v[t] = rt < 0 ? gv7_u32x4_a4{} : *(const gv7_u32x4_a4 *) (Vh + (vr * nb21_u32 + vwoff_inrow));
    }
    r.vb = ggml_fattn_kv_row_load((const uint32_t *) (Vh + (vr_vb * nb21_u32 + vboff_inrow)), r_vb);
}

static __device__ __forceinline__ void gv7_rows_load_v(
        gv7_vraw_q4 & r, const char * __restrict__ Vh, const uint32_t nb21_u32,
        const uint32_t vwoff_inrow, const uint32_t /*vboff_inrow*/,
        const int kq, const int /*vq_lane*/, const int32_t rr) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int32_t  rt = __shfl(rr, 4 * kq + t, 16);
        const uint32_t vr = (rt < 0) ? 0u : (uint32_t) rt;
        const char * p = Vh + (vr * nb21_u32 + vwoff_inrow);
        r.a[t] = rt < 0 ? gv7_u32x2_a4{} : *(const gv7_u32x2_a4 *) p;
        r.c[t] = ggml_fattn_kv_row_load((const uint32_t *) (p + 8), rt);
    }
}
#endif // defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)

template <bool VQ4 = false>
static __global__ void __launch_bounds__(64 * GV7_WAVES, 3) gv7_rows_kernel(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const char * __restrict__ mask, float * __restrict__ Opart, float2 * __restrict__ MLpart,
        const float scale, const int n_q, const int G, const int n_grp, const int n_vseq, const int ne33,
        const int gqa, const int n_head_kv, const gv_swa_plan plan, const int prefix, const int window,
        const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t nb11, const int64_t nb12,
        const int64_t nb21, const int64_t nb22,
        const int64_t nb31, const int64_t nb33,
        const int32_t * __restrict__ rows, const int64_t rows_s1) {
#if defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
    __shared__ float sbuf[GV7_SLOT];
    __shared__ float sml[GV7_WAVES * 32];
    _Float16 * sQ = (_Float16 *) sbuf;

    const int tile  = blockIdx.x;
    const int split = blockIdx.y;
    const int z     = blockIdx.z;
    const int hkv   = z % n_head_kv;
    const int vs    = z / n_head_kv;
    const int seq   = vs / n_grp;
    const int grp   = vs % n_grp;
    const int q0    = grp * G;
    const int nq_g  = min(G, n_q - q0);
    const int tid   = threadIdx.x;
    const int w     = __builtin_amdgcn_readfirstlane(tid / 64);
    const int l     = tid % 64;
    const int li    = l % 16;
    const int kq    = l / 16;
    const int R     = gqa * G;

    const char * Qs = Q    + (int64_t) seq * nb03;
    const char * Ms = mask + (int64_t) (seq % ne33) * nb33 + (int64_t) q0 * nb31;

    {
        const int rr = tid / 16;
        const int r  = 16 * tile + rr;
        const int h  = r / G;
        const int ql = r % G;
        const bool ok = (r < R) && (ql < nq_g);
        const float4 * Qr = (const float4 *) (Qs + (int64_t) (hkv * gqa + (ok ? h : 0)) * nb02 + (int64_t) (ok ? (q0 + ql) : 0) * nb01) + 4 * (tid % 16);
        gv_halfx4 * dq = (gv_halfx4 *) (sQ + rr * GV7_QSTR + 16 * (tid % 16));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = ok ? Qr[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            dq[i] = (gv_halfx4) {(_Float16) f.x, (_Float16) f.y, (_Float16) f.z, (_Float16) f.w};
        }
    }
    __syncthreads();
    const _Float16 * sq = sQ + li * GV7_QSTR + 64 * kq;

    gv_floatx4 o[GV_D / 16];
#pragma unroll
    for (int n = 0; n < GV_D / 16; ++n) {
        o[n] = (gv_floatx4) {0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_run = -FLT_MAX;
    float l_run = 0.0f;

    const int  r     = 16 * tile + li;
    const int  ql    = r % G;
    const bool valid = (r < R) && (ql < nq_g);
    const int  qm    = valid ? ql : 0;

    const int vq_lane = li & 3;
    const int vm_pair = li >> 2;
    const int vshift  = (vq_lane < 2) ? 2 : 0;
    using gv7_vraw_t = typename std::conditional<VQ4, gv7_vraw_q4, gv7_vraw>::type;
    const uint32_t vwoff_inrow = VQ4 ? gv7_q4_voff(vm_pair, vq_lane)
                                     : (uint32_t) (68 * vm_pair + 16 * vq_lane + ((vq_lane & 2) ? 4 : 0));
    const uint32_t vboff_inrow = (uint32_t) (68 * vm_pair + 32);
    const uint32_t koff_inrow  = 68u * (uint32_t) kq;
    const uint32_t moff  = (uint32_t) qm * (uint32_t) nb31 + 8u * (uint32_t) kq;

    const char * Kh = K + (int64_t) hkv * nb12;
    const char * Vh = V + (int64_t) hkv * nb22;
    const int32_t * rows_s = rows + (int64_t) seq * rows_s1;
    const gv_swa_range range = gv_swa_split_range(plan, split);
    const int cb = range.c_beg;
    const int ce = range.c_end;

    for (int c = cb + w; c < ce; c += GV7_WAVES) {
        const int32_t rr = rows_s[c * GV7_KC + li];
        if (__all(rr < 0)) {
            continue;
        }
        const char * mc = Ms + (int64_t) c * GV7_KC * 2;
        gv7_kraw rk;
        gv7_vraw_t rv;
        gv7_rows_load_k(rk, Kh, (uint32_t) nb11, koff_inrow, mc, moff, rr);
        gv7_rows_load_v(rv, Vh, (uint32_t) nb21, vwoff_inrow, vboff_inrow, kq, vq_lane, rr);
        const gv_floatx4 S = gv7_qk(rk, sq);
        float alpha;
        float pf[4];
        const gv_halfx4 pb = gv7_softmax(S, rk.m, m_run, l_run, scale, alpha, pf, c * GV7_KC + 4 * kq,
                gv_swa_draft_left_bound(prefix, q0 + qm, window));
        gv7_pv(rv, pb, alpha, o, vq_lane, vshift);
    }

    l_run += __shfl_xor(l_run, 16);
    l_run += __shfl_xor(l_run, 32);
    if (kq == 0) {
        sml[w * 32 + li]      = m_run;
        sml[w * 32 + 16 + li] = l_run;
    }
    __syncthreads();
    float M = -FLT_MAX;
#pragma unroll
    for (int u = 0; u < GV7_WAVES; ++u) {
        if (sml[u * 32 + 16 + li] > 0.0f) {
            M = fmaxf(M, sml[u * 32 + li]);
        }
    }
    float Lt = 0.0f;
#pragma unroll
    for (int u = GV7_WAVES - 1; u >= 0; --u) {
        const float lu = sml[u * 32 + 16 + li];
        Lt += lu > 0.0f ? __expf(sml[u * 32 + li] - M) * lu : 0.0f;
    }
    const float f_self = l_run > 0.0f ? __expf(m_run - M) : 0.0f;
#pragma unroll
    for (int n = 0; n < GV_D / 16; ++n) {
        o[n] *= f_self;
    }
#pragma unroll
    for (int u = GV7_WAVES - 1; u >= 0; --u) {
        if (w == u) {
            if (u < GV7_WAVES - 1) {
#pragma unroll
                for (int n = 0; n < GV_D / 16; ++n) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        o[n][v] += sbuf[(n * 4 + v) * 64 + l];
                    }
                }
            }
            if (u > 0) {
#pragma unroll
                for (int n = 0; n < GV_D / 16; ++n) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        sbuf[(n * 4 + v) * 64 + l] = o[n][v];
                    }
                }
            }
        }
        if (u > 0) {
            __syncthreads();
        }
    }
    if (w == 0 && valid) {
        const int64_t row = (((int64_t) split * n_vseq + vs) * n_head_kv + hkv) * R + r;
        float * op = Opart + row * GV_D;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
#pragma unroll
            for (int n4 = 0; n4 < 4; ++n4) {
                float4 f;
                f.x = o[4 * n4 + 0][v];
                f.y = o[4 * n4 + 1][v];
                f.z = o[4 * n4 + 2][v];
                f.w = o[4 * n4 + 3][v];
                *(float4 *) (op + 16 * (4 * kq + v) + 4 * n4) = f;
            }
        }
        if (kq == 0) {
            MLpart[row] = make_float2(M, Lt);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, Opart, MLpart, scale, n_q, G, n_grp, n_vseq, ne33, gqa, n_head_kv, plan, prefix, window,
                     nb01, nb02, nb03, nb11, nb12, nb21, nb22, nb31, nb33, rows, rows_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
}

template <int NT, bool VQ4 = false>
static __global__ void __launch_bounds__(64 * GV7_WAVES, 1) gv7_rows_mt_kernel(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const char * __restrict__ mask, float * __restrict__ Opart, float2 * __restrict__ MLpart,
        const float scale, const int n_q, const int G, const int n_grp, const int n_vseq, const int ne33,
        const int gqa, const int n_head_kv, const gv_swa_plan plan, const int prefix, const int window,
        const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t nb11, const int64_t nb12,
        const int64_t nb21, const int64_t nb22,
        const int64_t nb31, const int64_t nb33,
        const int32_t * __restrict__ rows, const int64_t rows_s1) {
#if defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
    constexpr int Q_FLOATS = (NT * 16 * GV7_QSTR) / 2;
    __shared__ float sbuf[Q_FLOATS > GV7_SLOT ? Q_FLOATS : GV7_SLOT];
    __shared__ float sml[GV7_WAVES * 32];
    _Float16 * sQ = (_Float16 *) sbuf;

    const int tile_base = blockIdx.x * NT;
    const int split     = blockIdx.y;
    const int z         = blockIdx.z;
    const int hkv       = z % n_head_kv;
    const int vs        = z / n_head_kv;
    const int seq       = vs / n_grp;
    const int grp       = vs % n_grp;
    const int q0        = grp * G;
    const int nq_g      = min(G, n_q - q0);
    const int tid       = threadIdx.x;
    const int w         = __builtin_amdgcn_readfirstlane(tid / 64);
    const int l         = tid % 64;
    const int li        = l % 16;
    const int kq        = l / 16;
    const int R         = gqa * G;

    const char * Qs = Q    + (int64_t) seq * nb03;
    const char * Ms = mask + (int64_t) (seq % ne33) * nb33 + (int64_t) q0 * nb31;

    {
        const int rr = tid / 16;
        const int c4 = tid % 16;
#pragma unroll
        for (int mt = 0; mt < NT; ++mt) {
            const int r  = 16 * (tile_base + mt) + rr;
            const int h  = r / G;
            const int ql = r % G;
            const bool ok = (r < R) && (ql < nq_g);
            const float4 * Qr = (const float4 *) (Qs + (int64_t) (hkv * gqa + (ok ? h : 0)) * nb02 + (int64_t) (ok ? (q0 + ql) : 0) * nb01) + 4 * c4;
            gv_halfx4 * dq = (gv_halfx4 *) (sQ + (mt * 16 + rr) * GV7_QSTR + 16 * c4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 f = ok ? Qr[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                dq[i] = (gv_halfx4) {(_Float16) f.x, (_Float16) f.y, (_Float16) f.z, (_Float16) f.w};
            }
        }
    }
    __syncthreads();

    const _Float16 * sq0 = sQ + li * GV7_QSTR + 64 * kq;
    uint32_t moff[NT];
    int left[NT];
    float    m_run[NT];
    float    l_run[NT];
    gv_floatx4 o[NT][GV_D / 16];
#pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        const int r_i = 16 * (tile_base + mt) + li;
        const int ql  = r_i % G;
        const int qm  = (r_i < R && ql < nq_g) ? ql : 0;
        left[mt] = gv_swa_draft_left_bound(prefix, q0 + qm, window);
        moff[mt]  = (uint32_t) qm * (uint32_t) nb31 + 8u * (uint32_t) kq;
        m_run[mt] = -FLT_MAX;
        l_run[mt] = 0.0f;
#pragma unroll
        for (int n = 0; n < GV_D / 16; ++n) {
            o[mt][n] = (gv_floatx4) {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const int vq_lane = li & 3;
    const int vm_pair = li >> 2;
    const int vshift  = (vq_lane < 2) ? 2 : 0;
    using gv7_vraw_t = typename std::conditional<VQ4, gv7_vraw_q4, gv7_vraw>::type;
    const uint32_t vwoff_inrow = VQ4 ? gv7_q4_voff(vm_pair, vq_lane)
                                     : (uint32_t) (68 * vm_pair + 16 * vq_lane + ((vq_lane & 2) ? 4 : 0));
    const uint32_t vboff_inrow = (uint32_t) (68 * vm_pair + 32);
    const uint32_t koff_inrow  = 68u * (uint32_t) kq;

    const char * Kh = K + (int64_t) hkv * nb12;
    const char * Vh = V + (int64_t) hkv * nb22;
    const int32_t * rows_s = rows + (int64_t) seq * rows_s1;
    const gv_swa_range range = gv_swa_split_range(plan, split);
    const int cb = range.c_beg;
    const int ce = range.c_end;

    // Wave 35A TRIM-2 (NT==3): mask of chunk c is carried from the previous iteration and the mask of the next chunk
    // (cn, clamped to c on the last one, so always < ce <= n_chunks) is issued after QK and before the V loads.
    int c = cb + w;
    gv7_u32x2 mcur[NT];
    if constexpr (NT == 3) {
        if (c < ce) {
            const char * mc0 = Ms + (int64_t) c * GV7_KC * 2;
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                mcur[mt] = *(const gv7_u32x2 *) (mc0 + moff[mt]);
            }
        }
    }
    for (; c < ce; c += GV7_WAVES) {
        const int cn = (c + GV7_WAVES < ce) ? (c + GV7_WAVES) : c;
        const int32_t rr = rows_s[c * GV7_KC + li];
        if (__all(rr < 0)) {
            if constexpr (NT == 3) {
                const char * mcn = Ms + (int64_t) cn * GV7_KC * 2;
#pragma unroll
                for (int mt = 0; mt < NT; ++mt) {
                    mcur[mt] = *(const gv7_u32x2 *) (mcn + moff[mt]);
                }
            }
            continue;
        }
        gv7_konly rk;
        gv7_rows_load_k_only(rk, Kh, (uint32_t) nb11, koff_inrow, rr);
        if constexpr (NT != 3) {
            const char * mc = Ms + (int64_t) c * GV7_KC * 2;
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                mcur[mt] = *(const gv7_u32x2 *) (mc + moff[mt]);
            }
        }
        gv_floatx4 S[NT];
        gv7_qk_mt<NT>(rk, sq0, S);
        gv7_u32x2 mnext[NT];
        if constexpr (NT == 3) {
            const char * mcn = Ms + (int64_t) cn * GV7_KC * 2;
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                mnext[mt] = *(const gv7_u32x2 *) (mcn + moff[mt]);
            }
            __builtin_amdgcn_sched_barrier(0); // pin issue order: K(n), M(n+1) before V(n) / softmax
        }
        gv7_vraw_t rv;
        gv7_rows_load_v(rv, Vh, (uint32_t) nb21, vwoff_inrow, vboff_inrow, kq, vq_lane, rr);
        float     alpha[NT];
        gv_halfx4 pb[NT];
        float     pf_unused[4];
#pragma unroll
        for (int mt = 0; mt < NT; ++mt) {
            pb[mt] = gv7_softmax(S[mt], mcur[mt], m_run[mt], l_run[mt], scale, alpha[mt], pf_unused,
                    c * GV7_KC + 4 * kq, left[mt]);
        }
        gv7_pv_mt<NT>(rv, pb, alpha, o, vq_lane, vshift);
        if constexpr (NT == 3) {
#pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                mcur[mt] = mnext[mt];
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        const int r_i = 16 * (tile_base + mt) + li;
        l_run[mt] += __shfl_xor(l_run[mt], 16);
        l_run[mt] += __shfl_xor(l_run[mt], 32);
        if (kq == 0) {
            sml[w * 32 + li]      = m_run[mt];
            sml[w * 32 + 16 + li] = l_run[mt];
        }
        __syncthreads();
        float M = -FLT_MAX;
#pragma unroll
        for (int u = 0; u < GV7_WAVES; ++u) {
            if (sml[u * 32 + 16 + li] > 0.0f) {
                M = fmaxf(M, sml[u * 32 + li]);
            }
        }
        float Lt = 0.0f;
#pragma unroll
        for (int u = GV7_WAVES - 1; u >= 0; --u) {
            const float lu = sml[u * 32 + 16 + li];
            Lt += lu > 0.0f ? __expf(sml[u * 32 + li] - M) * lu : 0.0f;
        }
        const float f_self = l_run[mt] > 0.0f ? __expf(m_run[mt] - M) : 0.0f;
#pragma unroll
        for (int n = 0; n < GV_D / 16; ++n) {
            o[mt][n] *= f_self;
        }
#pragma unroll
        for (int u = GV7_WAVES - 1; u >= 0; --u) {
            if (w == u) {
                if (u < GV7_WAVES - 1) {
#pragma unroll
                    for (int n = 0; n < GV_D / 16; ++n) {
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            o[mt][n][v] += sbuf[(n * 4 + v) * 64 + l];
                        }
                    }
                }
                if (u > 0) {
#pragma unroll
                    for (int n = 0; n < GV_D / 16; ++n) {
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            sbuf[(n * 4 + v) * 64 + l] = o[mt][n][v];
                        }
                    }
                }
            }
            if (u > 0) {
                __syncthreads();
            }
        }
        if (w == 0 && r_i < R && (r_i % G) < nq_g) {
            const int64_t row = (((int64_t) split * n_vseq + vs) * n_head_kv + hkv) * R + r_i;
            float * op = Opart + row * GV_D;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
#pragma unroll
                for (int n4 = 0; n4 < 4; ++n4) {
                    float4 f;
                    f.x = o[mt][4 * n4 + 0][v];
                    f.y = o[mt][4 * n4 + 1][v];
                    f.z = o[mt][4 * n4 + 2][v];
                    f.w = o[mt][4 * n4 + 3][v];
                    *(float4 *) (op + 16 * (4 * kq + v) + 4 * n4) = f;
                }
            }
            if (kq == 0) {
                MLpart[row] = make_float2(M, Lt);
            }
        }
        if (mt + 1 < NT) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, Opart, MLpart, scale, n_q, G, n_grp, n_vseq, ne33, gqa, n_head_kv, plan, prefix, window,
                     nb01, nb02, nb03, nb11, nb12, nb21, nb22, nb31, nb33, rows, rows_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(AMD_MFMA_AVAILABLE)
}

// parallel deterministic split merge: 4 waves x 64 lanes (float4 = 256 dims/wave) split-parallel over n_splits
static __global__ void __launch_bounds__(GV_D) gv7_merge_kernel(
        const float * __restrict__ Opart, const float2 * __restrict__ MLpart, float * __restrict__ dst,
        const int n_splits, const int n_q, const int G, const int n_grp, const int n_vseq,
        const int gqa, const int n_head_kv) {
    __shared__ float  sf[GV_D];
    __shared__ float  sl[GV_D];
    __shared__ float  swm[GV_D / 64];
    __shared__ float4 sacc[4][64];
    const int r   = blockIdx.x;
    const int hkv = blockIdx.y;
    const int vs  = blockIdx.z;
    const int seq = vs / n_grp;
    const int grp = vs % n_grp;
    const int h   = r / G;
    const int ql  = r % G;
    const int q   = grp * G + ql;
    if (q >= n_q) {
        return;
    }
    const int t   = threadIdx.x;
    const int w   = t >> 6;
    const int l   = t & 63;
    const int R   = gqa * G;

    float m = -FLT_MAX;
    float lv = 0.0f;
    if (t < n_splits) {
        const float2 ml = MLpart[(((int64_t) t * n_vseq + vs) * n_head_kv + hkv) * R + r];
        lv = ml.y;
        m  = lv > 0.0f ? ml.x : -FLT_MAX;
    }
    float mx = m;
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, off));
    }
    if (l == 0) {
        swm[w] = mx;
    }
    __syncthreads();
    float M = swm[0];
#pragma unroll
    for (int u = 1; u < GV_D / 64; ++u) {
        M = fmaxf(M, swm[u]);
    }
    const float f = (t < n_splits && lv > 0.0f) ? __expf(m - M) : 0.0f;
    sf[t] = f;
    float lw = f * lv;
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        lw += __shfl_xor(lw, off);
    }
    if (l == 0) {
        sl[w] = lw;
    }
    __syncthreads();

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 * op4 = (const float4 *) (Opart + (((int64_t) vs * n_head_kv + hkv) * R + r) * GV_D) + l;
    const int64_t sstride4 = ((int64_t) n_vseq * n_head_kv * R * GV_D) >> 2;
    int s = w;
    for (; s + 12 < n_splits; s += 16) {
        const float4 ov0 = op4[(int64_t) (s +  0) * sstride4];
        const float4 ov1 = op4[(int64_t) (s +  4) * sstride4];
        const float4 ov2 = op4[(int64_t) (s +  8) * sstride4];
        const float4 ov3 = op4[(int64_t) (s + 12) * sstride4];
        const float  f0  = sf[s +  0];
        const float  f1  = sf[s +  4];
        const float  f2  = sf[s +  8];
        const float  f3  = sf[s + 12];
        acc.x += f0 * ov0.x + f1 * ov1.x + f2 * ov2.x + f3 * ov3.x;
        acc.y += f0 * ov0.y + f1 * ov1.y + f2 * ov2.y + f3 * ov3.y;
        acc.z += f0 * ov0.z + f1 * ov1.z + f2 * ov2.z + f3 * ov3.z;
        acc.w += f0 * ov0.w + f1 * ov1.w + f2 * ov2.w + f3 * ov3.w;
    }
    for (; s < n_splits; s += 4) {
        const float4 ov = op4[(int64_t) s * sstride4];
        const float  fw = sf[s];
        acc.x += fw * ov.x;
        acc.y += fw * ov.y;
        acc.z += fw * ov.z;
        acc.w += fw * ov.w;
    }
    sacc[w][l] = acc;
    __syncthreads();
    if (w == 0) {
        const float L = sl[0] + sl[1] + sl[2] + sl[3];
        const float invL = L > 0.0f ? 1.0f / L : 0.0f;
        const float4 a1 = sacc[1][l];
        const float4 a2 = sacc[2][l];
        const float4 a3 = sacc[3][l];
        float4 out;
        out.x = ((acc.x + a1.x) + (a2.x + a3.x)) * invL;
        out.y = ((acc.y + a1.y) + (a2.y + a3.y)) * invL;
        out.z = ((acc.z + a1.z) + (a2.z + a3.z)) * invL;
        out.w = ((acc.w + a1.w) + (a2.w + a3.w)) * invL;
        const int n_head = n_head_kv * gqa;
        float4 * dst4 = (float4 *) (dst + (((int64_t) seq * n_q + q) * n_head + hkv * gqa + h) * GV_D);
        dst4[l] = out;
    }
}

static __global__ void __launch_bounds__(GV_D) gv7_merge_fwht64_kernel(
        const float * __restrict__ Opart, const float2 * __restrict__ MLpart, float * __restrict__ dst,
        const int n_splits, const int n_q, const int G, const int n_grp, const int n_vseq,
        const int gqa, const int n_head_kv) {
    __shared__ float  sf[GV_D];
    __shared__ float  sl[GV_D];
    __shared__ float  swm[GV_D / 64];
    __shared__ float4 sacc[4][64];
    const int r   = blockIdx.x;
    const int hkv = blockIdx.y;
    const int vs  = blockIdx.z;
    const int seq = vs / n_grp;
    const int grp = vs % n_grp;
    const int h   = r / G;
    const int ql  = r % G;
    const int q   = grp * G + ql;
    if (q >= n_q) {
        return;
    }
    const int t   = threadIdx.x;
    const int w   = t >> 6;
    const int l   = t & 63;
    const int R   = gqa * G;

    float m = -FLT_MAX;
    float lv = 0.0f;
    if (t < n_splits) {
        const float2 ml = MLpart[(((int64_t) t * n_vseq + vs) * n_head_kv + hkv) * R + r];
        lv = ml.y;
        m  = lv > 0.0f ? ml.x : -FLT_MAX;
    }
    float mx = m;
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, off));
    }
    if (l == 0) {
        swm[w] = mx;
    }
    __syncthreads();
    float M = swm[0];
#pragma unroll
    for (int u = 1; u < GV_D / 64; ++u) {
        M = fmaxf(M, swm[u]);
    }
    const float f = (t < n_splits && lv > 0.0f) ? __expf(m - M) : 0.0f;
    sf[t] = f;
    float lw = f * lv;
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        lw += __shfl_xor(lw, off);
    }
    if (l == 0) {
        sl[w] = lw;
    }
    __syncthreads();

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 * op4 = (const float4 *) (Opart + (((int64_t) vs * n_head_kv + hkv) * R + r) * GV_D) + l;
    const int64_t sstride4 = ((int64_t) n_vseq * n_head_kv * R * GV_D) >> 2;
    int s = w;
    for (; s + 12 < n_splits; s += 16) {
        const float4 ov0 = op4[(int64_t) (s +  0) * sstride4];
        const float4 ov1 = op4[(int64_t) (s +  4) * sstride4];
        const float4 ov2 = op4[(int64_t) (s +  8) * sstride4];
        const float4 ov3 = op4[(int64_t) (s + 12) * sstride4];
        const float  f0  = sf[s +  0];
        const float  f1  = sf[s +  4];
        const float  f2  = sf[s +  8];
        const float  f3  = sf[s + 12];
        acc.x += f0 * ov0.x + f1 * ov1.x + f2 * ov2.x + f3 * ov3.x;
        acc.y += f0 * ov0.y + f1 * ov1.y + f2 * ov2.y + f3 * ov3.y;
        acc.z += f0 * ov0.z + f1 * ov1.z + f2 * ov2.z + f3 * ov3.z;
        acc.w += f0 * ov0.w + f1 * ov1.w + f2 * ov2.w + f3 * ov3.w;
    }
    for (; s < n_splits; s += 4) {
        const float4 ov = op4[(int64_t) s * sstride4];
        const float  fw = sf[s];
        acc.x += fw * ov.x;
        acc.y += fw * ov.y;
        acc.z += fw * ov.z;
        acc.w += fw * ov.w;
    }
    sacc[w][l] = acc;
    __syncthreads();

    const float * sflat = (const float *) sacc;
    const float sum = ((sflat[0 * GV_D + t] + sflat[1 * GV_D + t]) + (sflat[2 * GV_D + t] + sflat[3 * GV_D + t]));
    const float L = sl[0] + sl[1] + sl[2] + sl[3];
    const int n_head = n_head_kv * gqa;
    const float out_v = gv_fwht64_wave_f32(L > 0.0f ? sum / L : 0.0f, t & 63);
    dst[(((int64_t) seq * n_q + q) * n_head + hkv * gqa + h) * GV_D + t] = out_v;
}

static thread_local float * g_gv_fwht64_out      = nullptr;
static thread_local bool    g_gv_fwht64_consumed = false;

float * ggml_cuda_fattn_gqa_verify_get_fwht64_out() {
    return g_gv_fwht64_out;
}

void ggml_cuda_fattn_gqa_verify_set_fwht64_out(float * dst_fwht64) {
    g_gv_fwht64_out      = dst_fwht64;
    g_gv_fwht64_consumed = false;
}

bool ggml_cuda_fattn_gqa_verify_take_fwht64_consumed() {
    const bool c         = g_gv_fwht64_consumed;
    g_gv_fwht64_out      = nullptr;
    g_gv_fwht64_consumed = false;
    return c;
}

// GGML_CUDA_FA_GQA_VERIFY_DEBUG=1: the first 32 rejections of hd256 FA nodes are logged with their reason (WARN level, so that
// llama-server's default verbosity shows them; ggml INFO lines are filtered there).
static bool gv_reject(const ggml_tensor * dst, const char * why) {
    // expected rejections (kill switch, prefill ubatches, single-token decode) are not logged: they would fill the 32 slots
    const bool expected = strncmp(why, "disabled", 8) == 0 || strncmp(why, "n_q outside", 11) == 0;
    if (gv_debug() && !expected && dst->src[0]->ne[0] == GV_D) {
        static int n_rej = 0;
        if (n_rej++ < 32) {
            const ggml_tensor * Q = dst->src[0];
            const ggml_tensor * K = dst->src[1];
            const ggml_tensor * M = dst->src[3];
            GGML_LOG_WARN("ggml_cuda_fattn_gqa_verify: reject %s: %s (Q %lld,%lld,%lld,%lld K %lld,%lld,%lld,%lld %s nb %zu,%zu,%zu mask %lld,%lld,%lld,%lld)\n",
                dst->name, why, (long long) Q->ne[0], (long long) Q->ne[1], (long long) Q->ne[2], (long long) Q->ne[3],
                (long long) K->ne[0], (long long) K->ne[1], (long long) K->ne[2], (long long) K->ne[3], ggml_type_name(K->type),
                K->nb[1], K->nb[2], K->nb[3],
                M ? (long long) M->ne[0] : -1LL, M ? (long long) M->ne[1] : -1LL, M ? (long long) M->ne[2] : -1LL, M ? (long long) M->ne[3] : -1LL);
        }
    }
    return false;
}

bool ggml_cuda_fattn_gqa_verify_applicable(const int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!gv_enabled()) {
        return gv_reject(dst, "disabled (GGML_CUDA_FA_GQA_VERIFY=0)");
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!amd_mfma_available(cc)) {
        return gv_reject(dst, "no MFMA");
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return gv_reject(dst, "Q/dst not f32 or dst not contiguous");
    }
    if (Q->ne[0] != GV_D || K->ne[0] != GV_D || V->ne[0] != GV_D) {
        return gv_reject(dst, "head dim != 256");
    }
    const bool kv_same = K->type == V->type && (K->type == GGML_TYPE_F16 || K->type == GGML_TYPE_Q8_0);
    // Wave 35B: K=Q8_0 / V=Q4_0 runs only on the RF7 wave-stream kernels (the legacy gv kernel assumes K->type == V->type),
    // so admit it only when gv_run's rf7 predicate is guaranteed to hold; otherwise fattn.cu falls back to vec / CK.
    const bool kv_q8q4 = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q4_0 && gv_env_int("GGML_HIP_GV_Q4V", 1) != 0;
    if (!kv_same && !kv_q8q4) {
        return gv_reject(dst, "K/V type not f16/f16, q8_0/q8_0 or q8_0/q4_0");
    }
    if (kv_q8q4) {
        const int64_t nq_  = Q->ne[1];
        const int64_t gqa_ = K->ne[2] > 0 ? Q->ne[2] / K->ne[2] : 0;
        const int     g0_  = gv_group_rows((int) nq_, (int) gqa_, ggml_flash_attn_ext_get_n_seq_inline(dst));
        const int64_t R_   = gqa_ * (g0_ > 0 ? g0_ : nq_);
        // rows-list (KPF-41) calls additionally need RF7_ROWS on and nb2 < 2^31; checked unconditionally (conservative)
        const bool rf7_ok = gv_vattn_rf7() && gv_env_int("GGML_HIP_VATTN_RF7_PREC", 0) == 0 &&
            gv_env_int("GGML_HIP_VATTN_RF7_ROWS", 1) != 0 && R_ <= 192 &&
            K->nb[2] < (1LL << 31) && V->nb[2] < (1LL << 31) &&
            K->nb[1] % 4 == 0 && K->nb[2] % 4 == 0 && K->nb[3] % 4 == 0 &&
            V->nb[1] % 4 == 0 && V->nb[2] % 4 == 0 && V->nb[3] % 4 == 0 &&
            (uintptr_t) K->data % 4 == 0 && (uintptr_t) V->data % 4 == 0 &&
            mask != nullptr && mask->nb[1] % 8 == 0 && mask->nb[3] % 8 == 0 && (uintptr_t) mask->data % 8 == 0 &&
            Q->nb[1] % 16 == 0 && Q->nb[2] % 16 == 0 && Q->nb[3] % 16 == 0 && (uintptr_t) Q->data % 16 == 0;
        if (!rf7_ok) {
            return gv_reject(dst, "q8_0/q4_0 K/V requires the RF7 PREC=0 path (R<=192, aligned views)");
        }
    }
    if (mask == nullptr || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || sinks != nullptr) {
        return gv_reject(dst, "mask missing/not f16/ne2!=1 or sinks");
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return gv_reject(dst, "ALiBi or softcap");
    }
    const int64_t n_q = Q->ne[1];
    if (K->ne[2] == 0 || Q->ne[2] % K->ne[2] != 0 || V->ne[2] != K->ne[2]) {
        return gv_reject(dst, "GQA layout");
    }
    const int64_t gqa = Q->ne[2] / K->ne[2];
    // C8-1-LCATTN: multi-sequence verify batches (n_q > 16 or gqa*n_q > 192) run as row groups
    const int n_grp_rows = n_q <= gv_multiseq_max_nq() ?
        gv_group_rows((int) n_q, (int) gqa, ggml_flash_attn_ext_get_n_seq_inline(dst)) : 0;
    if (n_q < gv_min_nq(K->type == GGML_TYPE_Q8_0 && (V->type == GGML_TYPE_Q8_0 || V->type == GGML_TYPE_Q4_0)) || n_q < 1 || (n_q > GV_MAX_NQ && n_grp_rows == 0)) {
        return gv_reject(dst, "n_q outside [MIN_NQ,16] (multiseq off or > MAX_NQ)");
    }
    if (n_grp_rows == 0 && gqa * n_q > GV_MAX_ROWS) {
        return gv_reject(dst, "gqa*n_q > 192");
    }
    if (K->ne[1] % FATTN_KQ_STRIDE != 0 || V->ne[1] != K->ne[1] || mask->ne[0] < K->ne[1] || mask->ne[1] < n_q) {
        return gv_reject(dst, "n_kv not multiple of 256 or mask too small");
    }
    if (K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
        return gv_reject(dst, "K/V/Q ne3 mismatch");
    }
    if (Q->nb[0] != sizeof(float) || K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return gv_reject(dst, "non-unit element stride");
    }
    // f16: 16-byte loads per key row
    if (K->type == GGML_TYPE_F16) {
        if (K->nb[1] % 16 != 0 || V->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || V->nb[2] % 16 != 0 ||
            K->nb[3] % 16 != 0 || V->nb[3] % 16 != 0 ||
            (uintptr_t) K->data % 16 != 0 || (uintptr_t) V->data % 16 != 0) {
            return gv_reject(dst, "f16 K/V stride/alignment not 16 B");
        }
    } else {
        if (K->nb[1] % 2 != 0 || V->nb[1] % 2 != 0 || (uintptr_t) K->data % 2 != 0 || (uintptr_t) V->data % 2 != 0) {
            return gv_reject(dst, "q8_0 K/V stride/alignment");
        }
    }
    // batched decode of several sequences on a unified KV stays on the per-sequence vec layout
    if (ggml_cuda_fattn_rows_are_seqs(dst)) {
        return gv_reject(dst, "rows_are_seqs (multi-sequence decode)");
    }
    if (gv_debug()) {
        static int n_ok = 0;
        if (n_ok++ < 4) {
            GGML_LOG_WARN("ggml_cuda_fattn_gqa_verify: accept %s n_q=%lld n_kv=%lld type=%s\n", dst->name, (long long) Q->ne[1], (long long) K->ne[1], ggml_type_name(K->type));
        }
    }
    return true;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

static void gv_run(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const int32_t * rows,
        const int64_t rows_s1,
        const bool rows_all_full_uniform = false) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int n_q       = (int) Q->ne[1];
    const int n_head_kv = (int) K->ne[2];
    const int gqa       = (int) (Q->ne[2] / K->ne[2]);
    const int n_seq     = (int) Q->ne[3];
    const int n_kv      = (int) K->ne[1];
    const int G0        = gv_group_rows(n_q, gqa, ggml_flash_attn_ext_get_n_seq_inline(dst));
    const int G         = G0 > 0 ? G0 : n_q;
    const int n_grp     = (n_q + G - 1) / G;
    const int n_vseq    = n_seq * n_grp;
    const int R         = gqa * G;
    const int ntiles    = (R + 15) / 16;
    const int nwaves    = std::max(ntiles, GV_MIN_WAVES);
    GGML_ASSERT(ntiles <= GV_MAX_TILES);
    const bool pipe     = gv_pipe() && ntiles <= GV_PIPE_MAX_WAVES;

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    static const int rf7_prec_env = std::max(0, std::min(2, gv_env_int("GGML_HIP_VATTN_RF7_PREC", 0)));
    static const int rf7_rows_env = gv_env_int("GGML_HIP_VATTN_RF7_ROWS", 1);
    const bool rf7_rows_ok = (rows == nullptr) || (rf7_rows_env != 0 && rf7_prec_env == 0 &&
                     K->nb[2] < (1LL << 31) && V->nb[2] < (1LL << 31));
    const bool vq4 = (V->type == GGML_TYPE_Q4_0);
    const bool rf7 = gv_vattn_rf7() && rf7_rows_ok && R <= 192 &&
                     K->type == GGML_TYPE_Q8_0 && (V->type == GGML_TYPE_Q8_0 || (vq4 && rf7_prec_env == 0)) &&
                     K->nb[1] % 4 == 0 && K->nb[2] % 4 == 0 && (rows != nullptr || K->nb[3] % 4 == 0) &&
                     V->nb[1] % 4 == 0 && V->nb[2] % 4 == 0 && (rows != nullptr || V->nb[3] % 4 == 0) &&
                     (uintptr_t) K->data % 4 == 0 && (uintptr_t) V->data % 4 == 0 &&
                     mask->nb[1] % 8 == 0 && mask->nb[3] % 8 == 0 && (uintptr_t) mask->data % 8 == 0 &&
                     Q->nb[1] % 16 == 0 && Q->nb[2] % 16 == 0 && Q->nb[3] % 16 == 0 && (uintptr_t) Q->data % 16 == 0;
    // Wave 35B: q8_0/q4_0 is admitted by ggml_cuda_fattn_gqa_verify_applicable only when rf7 holds; the legacy gv
    // kernel below assumes K->type == V->type
    GGML_ASSERT(rf7 || !vq4);
    // Explicit override for contiguous logical keys. Padded caches need the live prefix length.
    const int requested = gv_env_int("GGML_HIP_GV_SWA_WINDOW", 0);
    const int prefix = requested > 0 ? gv_env_int("GGML_HIP_GV_SWA_PREFIX", n_kv - n_q) : 0;
    const int arch = ggml_cuda_info().devices[ctx.device].cc - GGML_CUDA_CC_OFFSET_AMD;
    const int window = requested > 0 && prefix >= 0 && prefix <= n_kv - n_q &&
        gv_swa_can_handle(Q->ne[2], n_head_kv, n_q, GV_D, gv_smem_bytes(nwaves), 65536, arch) ? requested : 0;
    // The first query can reach n_q - 1 keys farther back than the last.
    const bool trim = window && gv_env_int("GGML_HIP_GV_SWA_SPLITKV", 1);
    const int end = trim ? prefix + n_q : n_kv;
    const int span = trim ? end - gv_swa_draft_left_bound(prefix, 0, window) : 0;
    if (rf7) {
        const int nrt      = (R + 15) / 16;
        const int n_chunks = gv_swa_split_plan(end, span, GV7_KC, 1, 1).active_chunks;
        const int nsm      = ggml_cuda_info().devices[ctx.device].nsm;
        const int ne33_rf7 = (int) mask->ne[3];
        const int prec     = rf7_prec_env;
        static const int mt_env = gv_env_int("GGML_HIP_VATTN_RF7_MT", 1);
        // Crossover: at kv < 16384, single-tile 2-WG/CU wins; at kv >= 16384, shared-KV multi-tile wins.
        // mt_env == 2 forces NT=2 even for nrt==3 (for A/B vs NT=3); mt_env == 0 forces NT=1.
        int mt = 1;
        if (prec == 0 && mt_env != 0 && nrt >= 2 && (n_kv >= 16384 || mt_env == 2 || mt_env == 3)) {
            if (mt_env == 2) {
                mt = 2;
            } else if (mt_env == 3) {
                mt = 3;
            } else {
                mt = (nrt == 2) ? 2 : 3;
            }
        }
        const int nrt_grid = (nrt + mt - 1) / mt;
        static const int wg3_env = gv_env_int("GGML_HIP_VATTN_RF7_WG3", 0);
        // Wave 33: 1 WG/CU for mt==1 at long context (n_kv>=16384) eliminates L2/HBM split contention
        // (+7.7%..+16.1% contig, +14.6%..+25.2% strided on 27B/35B d=32k..128k). GGML_HIP_VATTN_RF7_WG1=0 reverts.
        static const int wg1_env = gv_env_int("GGML_HIP_VATTN_RF7_WG1", 1);
        const int wg_per_cu = (mt == 3) ? 1
            : ((mt == 1 && prec == 0 && wg3_env != 0) ? 3
            : ((mt == 1 && prec == 0 && wg1_env != 0 && n_kv >= 16384) ? 1 : 2));
        // resident round (1 WG/CU for multi-tile 512-reg mode and long-context single-tile, 2 WG/CU otherwise), >= 4 chunks per wave
        static const int rf7_splits_env = gv_env_int("GGML_HIP_VATTN_RF7_SPLITS", 0);
        const int forced_splits = rf7_splits_env > 0 ? rf7_splits_env : gv_splits_env();
        int n_splits = forced_splits > 0 ? forced_splits :
            std::min(std::max(1, (wg_per_cu * nsm) / (n_head_kv * nrt_grid * n_vseq)), std::max(1, n_chunks / (4 * GV7_WAVES)));
        const gv_swa_plan plan = gv_swa_split_plan(end, span, GV7_KC, n_splits, GV_D);
        n_splits = plan.n_splits;
        const int chunks_per_split = plan.chunks_per_split;

        const size_t n_rows_part = (size_t) n_splits * n_vseq * n_head_kv * R;
        ggml_cuda_pool_alloc<float>  Opart(ctx.pool(), n_rows_part * GV_D);
        ggml_cuda_pool_alloc<float2> MLpart(ctx.pool(), n_rows_part);
        cudaStream_t stream = ctx.stream();
#define GV7_LAUNCH(P_, VQ_) gv7_kernel<P_, VQ_><<<dim3(nrt, n_splits, n_head_kv * n_vseq), dim3(64 * GV7_WAVES), 0, stream>>>( \
            (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const char *) mask->data, \
            Opart.get(), MLpart.get(), scale, n_q, G, n_grp, n_vseq, ne33_rf7, gqa, n_head_kv, plan, prefix, window, \
            Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3], mask->nb[1], mask->nb[3])
#define GV7_MT_LAUNCH(NT_, VQ_) gv7_mt_kernel<NT_, VQ_><<<dim3(nrt_grid, n_splits, n_head_kv * n_vseq), dim3(64 * GV7_WAVES), 0, stream>>>( \
            (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const char *) mask->data, \
            Opart.get(), MLpart.get(), scale, n_q, G, n_grp, n_vseq, ne33_rf7, gqa, n_head_kv, plan, prefix, window, \
            Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3], mask->nb[1], mask->nb[3])
#define GV7_ROWS_MT_LAUNCH(NT_, VQ_) gv7_rows_mt_kernel<NT_, VQ_><<<dim3(nrt_grid, n_splits, n_head_kv * n_vseq), dim3(64 * GV7_WAVES), 0, stream>>>( \
            (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const char *) mask->data, \
            Opart.get(), MLpart.get(), scale, n_q, G, n_grp, n_vseq, ne33_rf7, gqa, n_head_kv, plan, prefix, window, \
            Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], V->nb[1], V->nb[2], mask->nb[1], mask->nb[3], rows, rows_s1)
#define GV7_ROWS_LAUNCH(VQ_) gv7_rows_kernel<VQ_><<<dim3(nrt, n_splits, n_head_kv * n_vseq), dim3(64 * GV7_WAVES), 0, stream>>>( \
            (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const char *) mask->data, \
            Opart.get(), MLpart.get(), scale, n_q, G, n_grp, n_vseq, ne33_rf7, gqa, n_head_kv, plan, prefix, window, \
            Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], V->nb[1], V->nb[2], mask->nb[1], mask->nb[3], rows, rows_s1)
        if (vq4) {
            // Wave 35B: K=Q8_0 / V=Q4_0, PREC 0 only (rf7 above requires rf7_prec_env == 0 for vq4)
            GGML_ASSERT(prec == 0);
            if (rows != nullptr) {
                if (mt == 3) {
                    GV7_ROWS_MT_LAUNCH(3, true);
                } else if (mt == 2) {
                    GV7_ROWS_MT_LAUNCH(2, true);
                } else {
                    GV7_ROWS_LAUNCH(true);
                }
            } else if (mt == 3) {
                GV7_MT_LAUNCH(3, true);
            } else if (mt == 2) {
                GV7_MT_LAUNCH(2, true);
            } else {
                GV7_LAUNCH(0, true);
            }
        } else if (rows != nullptr) {
            if (mt == 3) {
                GV7_ROWS_MT_LAUNCH(3, false);
            } else if (mt == 2) {
                GV7_ROWS_MT_LAUNCH(2, false);
            } else {
                GV7_ROWS_LAUNCH(false);
            }
        } else if (mt == 3) {
            GV7_MT_LAUNCH(3, false);
        } else if (mt == 2) {
            GV7_MT_LAUNCH(2, false);
        } else if (prec == 2) {
            GV7_LAUNCH(2, false);
        } else if (prec == 1) {
            GV7_LAUNCH(1, false);
        } else {
            GV7_LAUNCH(0, false);
        }
#undef GV7_ROWS_LAUNCH
#undef GV7_ROWS_MT_LAUNCH
#undef GV7_MT_LAUNCH
#undef GV7_LAUNCH
        CUDA_CHECK(cudaGetLastError());
        if (g_gv_fwht64_out != nullptr) {
            float * fwht_dst = g_gv_fwht64_out;
            g_gv_fwht64_out      = nullptr;
            g_gv_fwht64_consumed = true;
            gv7_merge_fwht64_kernel<<<dim3(R, n_head_kv, n_vseq), dim3(GV_D), 0, stream>>>(
                Opart.get(), MLpart.get(), fwht_dst, n_splits, n_q, G, n_grp, n_vseq, gqa, n_head_kv);
        } else {
            gv7_merge_kernel<<<dim3(R, n_head_kv, n_vseq), dim3(GV_D), 0, stream>>>(
                Opart.get(), MLpart.get(), (float *) dst->data, n_splits, n_q, G, n_grp, n_vseq, gqa, n_head_kv);
        }
        CUDA_CHECK(cudaGetLastError());
        static int n_rf7_calls = 0;
        if (n_rf7_calls++ == 0) {
            fprintf(stderr, "ggml_cuda_fattn_gqa_verify: GGML_HIP_VATTN_RF=7 wave-stream launch ran (prec=%d mt=%d splits=%d tiles=%d/%d n_vseq=%d R=%d chunks/split=%d vq4=%d)\n",
                prec, mt, n_splits, nrt, nrt_grid, n_vseq, R, chunks_per_split, (int) vq4);
            GGML_LOG_INFO("ggml_cuda_fattn_gqa_verify: GGML_HIP_VATTN_RF=7 wave-stream launch ran (prec=%d mt=%d splits=%d tiles=%d/%d n_vseq=%d R=%d chunks/split=%d vq4=%d)\n",
                prec, mt, n_splits, nrt, nrt_grid, n_vseq, R, chunks_per_split, (int) vq4);
        }
        return;
    }


    const int n_chunks = n_kv / GV_KC;
    const int nsm      = ggml_cuda_info().devices[ctx.device].nsm;
    int n_splits = gv_splits_env();
    if (n_splits <= 0) {
        // grouped: each group streams ~1/n_grp of the KV (live-range trim), so size the splits per real sequence
        const int base = n_head_kv * n_seq;
        n_splits = (2 * nsm + base - 1) / base;
        n_splits = std::min(n_splits, std::max(1, (trim ? span : n_kv) / 256));
        n_splits = std::min(n_splits, 256);
    }
    const gv_swa_plan plan = gv_swa_split_plan(end, span, GV_KC, n_splits, n_chunks);
    n_splits = plan.n_splits;

    const size_t n_rows_part = (size_t) n_splits * n_vseq * n_head_kv * R;
    ggml_cuda_pool_alloc<float>  Opart(ctx.pool(), n_rows_part * GV_D);
    ggml_cuda_pool_alloc<float2> MLpart(ctx.pool(), n_rows_part);

    cudaStream_t stream = ctx.stream();
    const dim3 block(64 * nwaves);

    const int ne33 = (int) mask->ne[3];
    const bool q8 = K->type == GGML_TYPE_Q8_0;
    const bool late = pipe && q8 && gv_prefetch_late();

    // GV-MINMAX-PERSEQ-SPLIT: redistribute the total split budget B = n_splits * n_seq across sequences
    // according to each sequence's live KV chunk count under KPF-41 ROWS_INPLACE (n_seq > 1, n_grp == 1).
    // Falls back bit-identically to the uniform path when GGML_HIP_GV_MINMAX_SPLIT=0, n_seq==1, or
    // (outside HIP graph capture) when all sequences fill the full padded chunk count.
    const int budget_B = n_splits * n_seq;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (rows != nullptr) {
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    }
    const bool use_minmax = !window && rows != nullptr
        && gv_minmax_split_enabled()
        && n_seq > 1
        && n_seq <= GGML_HIP_GV_MINMAX_MAX_SEQ
        && n_grp == 1
        && budget_B > n_seq
        && (cap_status != cudaStreamCaptureStatusNone || !rows_all_full_uniform);

    if (use_minmax) {
        const size_t smem_mm = gv_smem_bytes(nwaves, false);
        const int max_splits_per_seq = std::min(budget_B, GGML_HIP_GV_MINMAX_MAX_SPLITS_PER_SEQ);
        ggml_cuda_pool_alloc<ggml_hip_gv_minmax_slot>     slots_d(ctx.pool(), (size_t) budget_B);
        ggml_cuda_pool_alloc<ggml_hip_gv_minmax_seq_span> seq_spans_d(ctx.pool(), (size_t) n_seq);

        gv_minmax_plan_kernel<<<dim3(1), dim3(64), 0, stream>>>(
            rows, rows_s1, n_kv, n_seq, n_chunks, budget_B, max_splits_per_seq,
            slots_d.get(), seq_spans_d.get());
        CUDA_CHECK(cudaGetLastError());

        const dim3 grid_mm(budget_B, n_head_kv, 1);
#define GV_LAUNCH_MM(Q8, PIPE_, LATE_) \
        gv_fattn_minmax_kernel<Q8, PIPE_, LATE_><<<grid_mm, block, smem_mm, stream>>>( \
            (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const char *) mask->data, \
            Opart.get(), MLpart.get(), scale, n_q, gqa, n_head_kv, \
            Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], V->nb[1], V->nb[2], \
            mask->nb[1], mask->nb[3], ne33, rows, rows_s1, slots_d.get())
        if (late) {
            GV_LAUNCH_MM(true, true, true);
        } else if (pipe) {
            if (q8) {
                GV_LAUNCH_MM(true, true, false);
            } else {
                GV_LAUNCH_MM(false, true, false);
            }
        } else {
            if (q8) {
                GV_LAUNCH_MM(true, false, false);
            } else {
                GV_LAUNCH_MM(false, false, false);
            }
        }
#undef GV_LAUNCH_MM
        CUDA_CHECK(cudaGetLastError());

        gv_merge_minmax_kernel<<<dim3(R, n_head_kv, n_seq), dim3(GV_D), 0, stream>>>(
            Opart.get(), MLpart.get(), (float *) dst->data, seq_spans_d.get(), n_q, gqa, n_head_kv);
        CUDA_CHECK(cudaGetLastError());

        static int n_minmax_calls = 0;
        if (n_minmax_calls++ == 0) {
            GGML_LOG_WARN("ggml_cuda_fattn_gqa_verify: GGML_HIP_GV_MINMAX_SPLIT per-sequence min-max planner ran (n_seq=%d budget=%d n_chunks=%d n_head_kv=%d)\n",
                n_seq, budget_B, n_chunks, n_head_kv);
        }
        return;
    }

    const dim3 grid(n_splits, n_head_kv, n_vseq);
    // ROWS (KPF-41 in-place): K/V are the unified cache itself, one slice per ne[3] -> no per-slice K/V offset
    const int64_t nb13 = rows ? 0 : K->nb[3];
    const int64_t nb23 = rows ? 0 : V->nb[3];
    const int  pd    = (late && !rows) ? gv_prefetch_depth() : 1;
    const bool alias = late && !rows && nwaves == GV_MIN_WAVES && gv_lds_alias();
    const size_t smem = gv_smem_bytes(nwaves, alias);
#define GV_LAUNCH(Q8, PIPE_, LATE_, ROWS_) \
    gv_fattn_kernel<Q8, PIPE_, LATE_, ROWS_><<<grid, block, smem, stream>>>( \
        (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const char *) mask->data, \
        Opart.get(), MLpart.get(), scale, n_q, gqa, n_head_kv, n_grp, G, plan, prefix, window, \
        Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], nb13, V->nb[1], V->nb[2], nb23, \
        mask->nb[1], mask->nb[3], ne33, rows, rows_s1)
#define GV_LAUNCH_R(Q8, PIPE_, LATE_) do { if (rows) { GV_LAUNCH(Q8, PIPE_, LATE_, true); } else { GV_LAUNCH(Q8, PIPE_, LATE_, false); } } while (0)
#define GV_LAUNCH_BW(PD_, AL_) \
    gv_fattn_kernel<true, true, true, false, PD_, AL_><<<grid, block, smem, stream>>>( \
        (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const char *) mask->data, \
        Opart.get(), MLpart.get(), scale, n_q, gqa, n_head_kv, n_grp, G, plan, prefix, window, \
        Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], nb13, V->nb[1], V->nb[2], nb23, \
        mask->nb[1], mask->nb[3], ne33, nullptr, 0)
    if (late && !rows && (pd > 1 || alias)) {
        if (alias) {
            if (pd == 3) {
                GV_LAUNCH_BW(3, true);
            } else if (pd == 2) {
                GV_LAUNCH_BW(2, true);
            } else {
                GV_LAUNCH_BW(1, true);
            }
        } else if (pd == 3) {
            GV_LAUNCH_BW(3, false);
        } else {
            GV_LAUNCH_BW(2, false);
        }
    } else if (late) {
        GV_LAUNCH_R(true, true, true);
    } else if (pipe) {
        if (q8) {
            GV_LAUNCH_R(true, true, false);
        } else {
            GV_LAUNCH_R(false, true, false);
        }
    } else {
        if (q8) {
            GV_LAUNCH_R(true, false, false);
        } else {
            GV_LAUNCH_R(false, false, false);
        }
    }
#undef GV_LAUNCH_BW
#undef GV_LAUNCH_R
#undef GV_LAUNCH
    CUDA_CHECK(cudaGetLastError());

    if (g_gv_fwht64_out != nullptr) {
        float * fwht_dst = g_gv_fwht64_out;
        g_gv_fwht64_out      = nullptr;
        g_gv_fwht64_consumed = true;
        gv_merge_fwht64_kernel<<<dim3(R, n_head_kv, n_vseq), dim3(GV_D), 0, stream>>>(
            Opart.get(), MLpart.get(), fwht_dst, n_splits, n_q, gqa, n_head_kv, n_grp, G);
    } else {
        gv_merge_kernel<<<dim3(R, n_head_kv, n_vseq), dim3(GV_D), 0, stream>>>(
            Opart.get(), MLpart.get(), (float *) dst->data, n_splits, n_q, gqa, n_head_kv, n_grp, G);
    }
    CUDA_CHECK(cudaGetLastError());

    // path witness for the gate: emitted once per process, on the first call
    static int n_calls = 0;
    if (n_calls++ == 0) {
        GGML_LOG_WARN("ggml_cuda_fattn_gqa_verify: GQA-packed verify attention ran (call 1)\n");
    }
    static int n_ms_calls = 0;
    if (n_grp > 1 && n_ms_calls++ == 0) {
        GGML_LOG_WARN("ggml_cuda_fattn_gqa_verify: GGML_HIP_GV_MULTISEQ row-group variant ran (n_q=%d G=%d n_grp=%d)\n", n_q, G, n_grp);
    }
    static int n_pipe_calls = 0;
    if (pipe && n_pipe_calls++ == 0) {
        GGML_LOG_WARN("ggml_cuda_fattn_gqa_verify: pipelined K/V load variant ran (call 1)\n");
    }
    static int n_rows_calls = 0;
    if (rows && n_rows_calls++ == 0) {
        GGML_LOG_WARN("ggml_cuda_fattn_gqa_verify: GGML_CUDA_FA_ROWS_INPLACE in-place row-list K/V read ran (call 1)\n");
    }
    static int n_bw_calls = 0;
    if (late && !rows && (pd > 1 || alias) && n_bw_calls++ == 0) {
        GGML_LOG_WARN("ggml_cuda_fattn_gqa_verify: C15-GV-BW variant ran (prefetch_depth=%d lds_alias=%d smem=%zu)\n", pd, (int) alias, smem);
        fprintf(stderr, "ggml_cuda_fattn_gqa_verify: C15-GV-BW variant ran (prefetch_depth=%d lds_alias=%d smem=%zu)\n", pd, (int) alias, smem);
    }
    static int n_late_calls = 0;
    if (late && n_late_calls++ == 0) {
        GGML_LOG_WARN("ggml_cuda_fattn_gqa_verify: GGML_HIP_GV_PREFETCH_LATE prefetch-overlap path ran (call 1)\n");
    }
    if (gv_debug() && n_calls <= 8) {
        GGML_LOG_WARN("%s: %s n_q=%d gqa=%d n_head_kv=%d n_kv=%d n_seq=%d type=%s splits=%d waves=%d smem=%zu pipe=%d\n",
            __func__, dst->name, n_q, gqa, n_head_kv, n_kv, n_seq, ggml_type_name(K->type), n_splits, nwaves, smem, (int) pipe);
    }
}

void ggml_cuda_fattn_gqa_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    gv_run(ctx, dst, nullptr, 0);
}

// KPF-41 FAROWS-INPLACE: dst is the gathered [D, n_rows, H_kv, n_slices] view of the UP-FAROWS-HIP plan, except that
// src[1]/src[2] point at the unified K/V cache itself (ne[1] = n_rows, nb[1]/nb[2] of the cache) and `rows` is the
// device row list [n_rows, n_slices] (row stride rows_s1). The caller gathers only the mask.
void ggml_cuda_fattn_gqa_verify_rows(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const int32_t * rows,
        const int64_t rows_s1,
        const bool rows_all_full_uniform) {
    GGML_ASSERT(rows != nullptr);
    gv_run(ctx, dst, rows, rows_s1, rows_all_full_uniform);
}
