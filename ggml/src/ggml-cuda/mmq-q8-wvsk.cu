// AK-ASM-H1b (autokernel-loop.md AK-ASM-H1): wvSplitK-style skinny-M Q8_0 MUL_MAT for DFlash verify on gfx90a,
// for LARGE weights (> 6 MiB by default). Small weights stay on mmq-q8-skinny.cu (it wins 1.2-4.5x there); large ones
// lost there (0.75-0.83x of C6, gate r5 14372feeb), C6 sitting at ~570 GB/s = ~35% of MI210 HBM (1.64 TB/s).
//
// Design note (2026-11-06) - port of AITER wvSplitK_hf_big_ (csrc/kernels/custom_kernels.cu) to Q8_0 weights
//  What AITER does and why it streams fast:
//   * grid = #CUs, ONE persistent 1024-thread WG per CU (64 KB static LDS forces 1 WG/CU), 16 waves.
//   * a wave owns YTILE whole weight rows (columns of their B) over the FULL K; the 64 lanes split K ("split-K inside
//     the wave"): every lane issues one 16 B nontemporal load per row per UNRL step, so one wave instruction moves
//     1 KB contiguous of one row (perfect coalescing, no LDS for weights, no MFMA), and YTILE*UNRL such loads are
//     issued back to back before any math -> YTILE*UNRL KB in flight per wave, 16 waves per CU.
//   * activations (N <= 4 columns there) are paged into LDS in K chunks that fit 64 KB ("PCML"), all waves of the WG
//     walk the same K chunk sequence (row loop rounded up so every wave runs the same trip count -> barriers are safe).
//   * the activation chunk in LDS is reused by the YTILE rows of every wave of the CU; the per-row result is reduced
//     across the 64 lanes with 6 DPP adds (row_shr 8/4/2, wave_shr 1, row_bcast 15/31) and lane 63 stores it: no
//     atomics, no split-K across waves, deterministic.
//   * mindiv(): the number of active waves per WG is reduced so the row tiles divide evenly over CUs (no last-round tail).
//  Q8_0 variant (this file):
//   * lane l of a wave handles half h = l%2 (16 qs bytes) of Q8_0 block bb = k1 + 32u + l/2: one wave instruction per
//     row covers 32 blocks = 1088 contiguous bytes. Q8_0 qs are only 2-byte aligned, so each lane loads an aligned
//     20 B window (buffer_load_dwordx4 + buffer_load_dword, slc = nontemporal like AITER's loadnt) and funnel-shifts it
//     (v_alignbyte by 0 or 2 bytes) - plus a 16-bit load of the block scale (same cache line, TA hit). Raw buffer loads
//     with the tensor as the V# range: past-the-end windows and invalid lanes (offset forced out of range) read 0.
//   * activations are quantized once per call to int8 + f32 scale per 32 (q8_1-like, same precision model as C6
//     MMVQ's vec_dot_type), paged into LDS as [M][P blocks][32 B] + [M][P] f32, P = largest multiple of 32*UNRL with
//     M*P*36 <= 64 KB (M=16: 96 blocks, M=8: 224, M=5: 320). The resident page is kept across row tiles, so when K
//     fits one page (K <= 7168 at M=8, <= 10240 at M=5) the activations are staged ONCE per kernel.
//   * math: v_dot4_i32_i8 x4 per (row, column, half-block), f32 acc += i32 * d_w * d_a. Accumulators YTILE*M f32.
//     YTILE = 4 rows/wave; UNRL = 2 for M <= 5, else 1 (16 waves/CU cap the kernel at 128 VGPR; UNRL 2 at M 6..8
//     and odd M 9..15 spilled - odd M > 8 runs the M+1 instantiation with a zero column). ISA (ROCm 6.2, gfx90a):
//     79-126 VGPR, 0 VGPR/SGPR spills, 0 scratch, LDS 65536, v_dot4c_i32_i8 + v_alignbyte_b32 + buffer_load_dwordx4 slc.
//   * weight loads for step k1 are issued BEFORE the (rare) page-restage barrier, so HBM stays busy across it.
//  Bandwidth estimate (MI210: 104 CU, 1.7 GHz, HBM 1.64 TB/s peak, ~1.35 TB/s practical stream):
//   * bytes in flight: 16 waves x 4 rows x UNRL x 1088 B = 70 KB/CU (M>5) .. 139 KB/CU (M<=5); Little's law at
//     1.35 TB/s x ~2 us loaded latency needs ~26 KB/CU -> 2.7-5x headroom (it3 had ~60 KB/CU but LDS-DMA dword ops).
//   * LDS reads: M*(16+4) B per lane per 4 rows*17 B of weight = 4.7 B/B at M=16 -> cap ~4.8 TB/s of weight
//     (128 B/clk/CU); 1.5 B/B at M=5. VALU (~7 lane-ops per column per 16 B): cap ~6 TB/s at M=16.
//   * L2 activation staging when K > P (M=16): 16*nblk*36 B per WG per row-tile round vs 14 waves*4 rows*nb01 of
//     weight -> +30% L2 (not HBM) reads, 2 extra barriers per round. mindiv balance >= 97% on every 27B shape.
//   * => expected 0.95-1.2 TB/s at M<=8 (1.65-2.1x C6) and 0.8-1.05 TB/s at M=16 (1.4-1.8x C6); pessimistic
//     (window loads splitting TA segments, barrier serialization): ~0.7 TB/s = 1.2x. Gate target 1.10x = ~630 GB/s.
//  Env: GGML_HIP_Q8_WVSK=0 disables (C6 route), GGML_HIP_Q8_WVSK_MIN_BYTES (default 6 MiB: fast path only when the
//       Q8_0 weight is strictly larger), GGML_HIP_Q8_WVSK_MIN / _MAX (M range, default 5..11), GGML_HIP_Q8_WVSK_WAVES
//       (max waves per WG, default 16).
#include "mmq-q8-wvsk.cuh"
#include "q8wv-mfma16-plan.h"
#include "q8wv-mfma-smallm-plan.h"

#include <atomic>
#include <climits>
#include <cstdlib>

#define Q8WV_MAXM    16
#define Q8WV_YT      4
#define Q8WV_LDS_B   65536
#define Q8WV_MAXWAVE 16

// Distinct content-freshness build markers for strings(1) verification (Q8-MULTICOL-GEMV-1 + Q8-BW-ROOFLINE-SMALLM28).
static const char q8wv_multicol16_build_marker[] __attribute__((used)) =
    "Q8-MULTICOL-GEMV-1-NCOLS16: gfx90a 4-WG/CU natural-Q8_0 MFMA16 + wvsk ncols=9..16 (GGML_HIP_Q8WV_16)";
static const char q8wv_smallm_build_marker[] __attribute__((used)) =
    "Q8-BW-ROOFLINE-SMALLM28: gfx90a 4-WG/CU 13KB-LDS natural-Q8_0 MFMA8 M=2..8 (GGML_HIP_Q8WV_MFMA_SMALLM)";

static int q8wv_env_int(const char * name, int def) {
    const char * v = getenv(name);
    return (v && *v) ? atoi(v) : def;
}

static bool q8wv_env_set(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && *v != '\0';
}

struct q8wv_cfg {
    bool    enabled;
    int     mmin;
    int     mmax;
    int     waves;
    int64_t min_bytes;
    int     q8wv16;      // GGML_HIP_Q8WV_16: 1 (default ON: MFMA16 + wvsk fallback for 9..16), 2 (wvsk v_dot4), 0 (revert to ncols<=8)
    int     mfma_min;    // GGML_HIP_Q8WV_MFMA_MIN: default 9
    int     mfma_slc;    // GGML_HIP_Q8WV_MFMA_SLC: 0 (default L2-cached boundary lines), 1 (slc nontemporal)
    int     mfma_wg;     // GGML_HIP_Q8WV_MFMA_WG: 0 (auto 4 * ncu)
    int     smallm;      // GGML_HIP_Q8WV_MFMA_SMALLM: 1 (default ON: 4-WG/CU MFMA8 for M=2..8), 0 (revert to C27-r3), 2 (legacy v_dot4 M=2..8)
    int     smallm_slc;  // GGML_HIP_Q8WV_MFMA_SMALLM_SLC: 0 (default L2-cached boundary lines), 1 (slc nontemporal)
    int     smallm_wg;   // GGML_HIP_Q8WV_MFMA_SMALLM_WG: 0 (auto 4 * ncu)
    int     smallm_p;    // GGML_HIP_Q8WV_MFMA_SMALLM_P: 0 (auto: P=3 when U>=3*G else P=2), 2 or 3 explicit
};

static const q8wv_cfg & q8wv_get_cfg() {
    static const q8wv_cfg cfg = [] {
        q8wv_cfg c;
        c.enabled    = q8wv_env_int("GGML_HIP_Q8_WVSK", 1) != 0;
        // Q8-BW-ROOFLINE-SMALLM28 (2026-12-01): eliminate BOTH the M=2..4 scalar MMVQ bottleneck (~39-50% peak)
        // and the M=5..8 q8wv_mul_mat 65,536 B LDS 1-WG/CU cliff (~38-55% peak) via a 13,056 B LDS 4-WG/CU
        // natural-Q8_0 MFMA8 kernel behind GGML_HIP_Q8WV_MFMA_SMALLM=1 (default ON).
        // GGML_HIP_Q8WV_MFMA_SMALLM=0 cleanly reverts mmin to 5 and M=5..8 to incumbent q8wv_mul_mat<5..8> for A/B.
        c.smallm     = q8wv_env_int("GGML_HIP_Q8WV_MFMA_SMALLM", 1);
        const int def_min = c.smallm != 0 ? 2 : 5;
        c.mmin       = std::max(2, q8wv_env_set("GGML_HIP_Q8_WVSK_MIN")
                                       ? q8wv_env_int("GGML_HIP_Q8_WVSK_MIN", def_min)
                                       : def_min);
        // Q8-MULTICOL-GEMV-1 (2026-12-01): eliminate the pp8->pp16 (+29.2 ms/step, 621.7->386.5 GB/s) mul_mat_q cliff on
        // MI210 by defaulting ncols<=16 ON via GGML_HIP_Q8WV_16=1 (4-WG/CU natural-Q8_0 MFMA16 for M=9..16 with K%256==0,
        // single-pass q8wv_mul_mat<MK,1> fallback otherwise). GGML_HIP_Q8WV_16=0 cleanly reverts to ncols<=8 for A/B;
        // GGML_HIP_Q8WV_16=2 forces q8wv_mul_mat<MK,1> (v_dot4) for M=9..16.
        c.q8wv16     = q8wv_env_int("GGML_HIP_Q8WV_16", 1);
        const int def_max = c.q8wv16 != 0 ? Q8WV_MAXM : 8;
        int raw_max = def_max;
        if (q8wv_env_set("GGML_HIP_Q8WV_MAX_NCOLS")) {
            raw_max = q8wv_env_int("GGML_HIP_Q8WV_MAX_NCOLS", def_max);
        } else if (q8wv_env_set("GGML_HIP_Q8_WVSK_MAX")) {
            raw_max = q8wv_env_int("GGML_HIP_Q8_WVSK_MAX", def_max);
        }
        c.mmax       = std::min(Q8WV_MAXM, std::max(1, raw_max));
        c.waves      = std::min(Q8WV_MAXWAVE, std::max(1, q8wv_env_int("GGML_HIP_Q8_WVSK_WAVES", Q8WV_MAXWAVE)));
        const char * mb = getenv("GGML_HIP_Q8_WVSK_MIN_BYTES");
        c.min_bytes  = (mb && *mb) ? std::max(0ll, atoll(mb)) : (6ll << 20);
        c.mfma_min   = std::max(1, q8wv_env_int("GGML_HIP_Q8WV_MFMA_MIN", 9));
        c.mfma_slc   = q8wv_env_int("GGML_HIP_Q8WV_MFMA_SLC", 0) != 0 ? 1 : 0;
        c.mfma_wg    = std::max(0, q8wv_env_int("GGML_HIP_Q8WV_MFMA_WG", 0));
        c.smallm_slc = q8wv_env_int("GGML_HIP_Q8WV_MFMA_SMALLM_SLC", 0) != 0 ? 1 : 0;
        c.smallm_wg  = std::max(0, q8wv_env_int("GGML_HIP_Q8WV_MFMA_SMALLM_WG", 0));
        const int raw_p = q8wv_env_int("GGML_HIP_Q8WV_MFMA_SMALLM_P", 0);
        c.smallm_p   = (raw_p == 2 || raw_p == 3) ? raw_p : 0;
        return c;
    }();
    return cfg;
}

bool ggml_cuda_q8_wvsk_eligible(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
#if defined(GGML_USE_HIP)
    const q8wv_cfg & cfg = q8wv_get_cfg();
    if (!cfg.enabled || !GGML_CUDA_CC_IS_CDNA2(cc)) {
        return false;
    }
    const int64_t nbytes = (int64_t) ggml_nbytes(src0);
    const bool base_ok = src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] >= cfg.mmin && src1->ne[1] <= cfg.mmax &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src0) && src0->nb[1] % 4 == 0 && src0->ne[0] % 64 == 0 &&   // even nblk: no V#-straddling window at the tensor end
        src1->nb[0] == sizeof(float) && src1->nb[1] % sizeof(float) == 0 &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0 &&
        nbytes > cfg.min_bytes && nbytes < (int64_t) INT32_MAX - 4096;
    if (!base_ok) {
        return false;
    }
    // When M=2..4 was unlocked solely by GGML_HIP_Q8WV_MFMA_SMALLM=1, require full MFMA8 shape/alignment
    // eligibility so K%256!=0 or unaligned M=2..4 falls back cleanly to MMVQ rather than legacy 65KB-LDS wvsk.
    if (src1->ne[1] < 5 && cfg.smallm == 1 && !q8wv_env_set("GGML_HIP_Q8_WVSK_MIN")) {
        const q8wv_sm_launch_plan smp = q8wv_sm_make_plan(
            src0->ne[0], src0->ne[1], src0->nb[1], (uintptr_t) src0->data,
            (int64_t) (src1->nb[1] / sizeof(float)), (uintptr_t) src1->data,
            (int) src1->ne[1], 1, cfg.mmin, /*smallm_enabled=*/true, /*wg_override=*/0);
        return smp.use_mfma8;
    }
    return true;
#else
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(cc);
    return false;
#endif
}

// y: [M][K] f32 (row stride s1 floats) -> yq: [MK][nblk*32] int8, yd: [MK][nblk] f32 (columns >= M zero)
static __global__ void q8wv_quantize(const float * __restrict__ y, const int64_t s1, const int nblk, const int M,
                                     int8_t * __restrict__ yq, float * __restrict__ yd) {
    const int c   = blockIdx.y;
    const int blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int i   = threadIdx.x % 32;
    if (blk >= nblk) {
        return;
    }
    const float x = c < M ? y[c * s1 + (int64_t) blk * 32 + i] : 0.0f;   // padded columns are 0
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    }
    const float d = amax / 127.0f;
    const int   q = amax == 0.0f ? 0 : (int) roundf(x / d);
    yq[((int64_t) c * nblk + blk) * 32 + i] = (int8_t) q;
    if (i == 0) {
        yd[(int64_t) c * nblk + blk] = d;
    }
}

#if defined(GGML_USE_HIP)
typedef int q8wv_int4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ q8wv_int4 q8wv_make_rsrc(const void * base, uint32_t num_bytes) {
    union { q8wv_int4 v; struct { const void * p; uint32_t range; uint32_t cfg; } s; } u;
    u.s.p     = base;
    u.s.range = num_bytes;
    u.s.cfg   = 0x00020000u;   // gfx9 raw buffer dword3, as mmvq.cu q8pf_make_rsrc / CK
    return u.v;
}

// aux: bit0 glc, bit1 slc (slc = nontemporal streaming, AITER loadnt)
__device__ q8wv_int4 q8wv_buf_x4(q8wv_int4 rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ int       q8wv_buf_x1(q8wv_int4 rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.i32");
__device__ short     q8wv_buf_s16(q8wv_int4 rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.i16");

// LDS-only WG barrier: __syncthreads() would also drain vmcnt, i.e. wait for this step's weight loads issued just above
#define Q8WV_LDS_BARRIER() asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
#define Q8WV_DPP_ADD(x, ctrl) asm("s_nop 0\n\tv_add_f32 %0, %2, %3 " ctrl " bound_ctrl:0" : "=v"(x) : "0"(x), "v"(x), "v"(x))
#endif // defined(GGML_USE_HIP)

// grid = #CUs, block = (64, wv); every wave runs the same number of row-tile iterations (n_rnd) so the WG-wide
// barriers of the activation page restage are uniform.
template <int M, int UN>
static __global__ void __launch_bounds__(64 * Q8WV_MAXWAVE)
q8wv_mul_mat(const char * __restrict__ W, const int nb01, const int nblk, const int N, const uint32_t wbytes,
             const int8_t * __restrict__ yq, const float * __restrict__ yd, const int P, const int n_tiles, const int n_rnd,
             const int m_real, float * __restrict__ dst, const int64_t dst_s1) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ q8wv_int4 lds[Q8WV_LDS_B / 16];
    float * lds_d = (float *) &lds[M * P * 2];

    const int lane = threadIdx.x;
    const int wv   = blockDim.y;
    const int tid  = threadIdx.y * 64 + lane;
    const int nthr = 64 * wv;
    const int h    = lane & 1;
    const int hb   = lane >> 1;
    const q8wv_int4 rsrc = q8wv_make_rsrc(W, wbytes);
    const q8wv_int4 * yq4 = (const q8wv_int4 *) yq;

    int page = INT_MIN / 2;   // first block of the resident activation page

    for (int rnd = 0; rnd < n_rnd; ++rnd) {
        const int  t      = (rnd * gridDim.x + blockIdx.x) * wv + threadIdx.y;
        const bool active = t < n_tiles;
        const int  row0   = t * Q8WV_YT;

        float acc[Q8WV_YT][M];
#pragma unroll
        for (int y = 0; y < Q8WV_YT; ++y) {
#pragma unroll
            for (int n = 0; n < M; ++n) {
                acc[y][n] = 0.0f;
            }
        }

        for (int k1 = 0; k1 < nblk; k1 += 32 * UN) {
            // 1) weight windows for this step, all issued before any wait (AITER: bigB loads first)
            q8wv_int4 wa[Q8WV_YT][UN];
            int       wb[Q8WV_YT][UN];
            short     ws[Q8WV_YT][UN];
            int       sh[UN];
#pragma unroll
            for (int u = 0; u < UN; ++u) {
                const int bb = k1 + 32 * u + hb;
                const int tb = bb * 34 + 2 + 16 * h;   // first qs byte of this lane's half block (row-relative)
                sh[u] = tb & 3;
#pragma unroll
                for (int y = 0; y < Q8WV_YT; ++y) {
                    const int  row = row0 + y;
                    const bool ok  = active && row < N && bb < nblk;
                    const int  rb  = row * nb01;
                    const int  vo  = ok ? rb + (tb & ~3) : 0x7ffffff0;   // out of V# range -> reads 0
                    const int  vs  = ok ? rb + bb * 34   : 0x7ffffff0;
                    wa[y][u] = q8wv_buf_x4(rsrc, vo,      0, 2);
                    wb[y][u] = q8wv_buf_x1(rsrc, vo + 16, 0, 2);
                    ws[y][u] = q8wv_buf_s16(rsrc, vs,     0, 0);
                }
            }

            // 2) activation page restage (uniform across the WG: every wave has the same k1 sequence)
            if (k1 < page || k1 >= page + P) {
                Q8WV_LDS_BARRIER();
                for (int i = tid; i < M * P * 2; i += nthr) {
                    const int n = i / (2 * P);
                    const int r = i - n * 2 * P;
                    const int b = k1 + r / 2;
                    q8wv_int4 v = {0, 0, 0, 0};
                    if (b < nblk) {
                        v = yq4[((int64_t) n * nblk + b) * 2 + (r & 1)];
                    }
                    lds[i] = v;
                }
                for (int i = tid; i < M * P; i += nthr) {
                    const int n = i / P;
                    const int b = k1 + (i - n * P);
                    lds_d[i] = b < nblk ? yd[(int64_t) n * nblk + b] : 0.0f;
                }
                Q8WV_LDS_BARRIER();
                page = k1;
            }

            // 3) math: 4 x v_dot4_i32_i8 per (row, column, half block)
#pragma unroll
            for (int u = 0; u < UN; ++u) {
                const int bl = k1 - page + 32 * u + hb;
                int qw[Q8WV_YT][4];
                float dw[Q8WV_YT];
#pragma unroll
                for (int y = 0; y < Q8WV_YT; ++y) {
                    const int d5[5] = {wa[y][u][0], wa[y][u][1], wa[y][u][2], wa[y][u][3], wb[y][u]};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        qw[y][j] = (int) __builtin_amdgcn_alignbyte((uint32_t) d5[j + 1], (uint32_t) d5[j], (uint32_t) sh[u]);
                    }
                    dw[y] = __half2float(__ushort_as_half((unsigned short) ws[y][u]));
                }
#pragma unroll
                for (int n = 0; n < M; ++n) {
                    const q8wv_int4 a  = lds[(n * P + bl) * 2 + h];
                    const float     da = lds_d[n * P + bl];
#pragma unroll
                    for (int y = 0; y < Q8WV_YT; ++y) {
                        int s = ggml_cuda_dp4a(qw[y][0], a[0], 0);
                        s     = ggml_cuda_dp4a(qw[y][1], a[1], s);
                        s     = ggml_cuda_dp4a(qw[y][2], a[2], s);
                        s     = ggml_cuda_dp4a(qw[y][3], a[3], s);
                        acc[y][n] += (float) s * (dw[y] * da);
                    }
                }
            }
        }

        // 4) 64-lane DPP reduction (AITER), lane 63 holds the row total
#pragma unroll
        for (int y = 0; y < Q8WV_YT; ++y) {
#pragma unroll
            for (int n = 0; n < M; ++n) {
                Q8WV_DPP_ADD(acc[y][n], "row_shr:8");
                Q8WV_DPP_ADD(acc[y][n], "row_shr:4");
                Q8WV_DPP_ADD(acc[y][n], "row_shr:2");
                Q8WV_DPP_ADD(acc[y][n], "wave_shr:1");
                Q8WV_DPP_ADD(acc[y][n], "row_bcast:15");
                Q8WV_DPP_ADD(acc[y][n], "row_bcast:31");
            }
        }
        if (active && lane == 63) {
#pragma unroll
            for (int y = 0; y < Q8WV_YT; ++y) {
                if (row0 + y < N) {
#pragma unroll
                    for (int n = 0; n < M - 1; ++n) {
                        dst[(int64_t) n * dst_s1 + row0 + y] = acc[y][n];
                    }
                    if (m_real == M) {   // else the last column is the zero pad
                        dst[(int64_t) (M - 1) * dst_s1 + row0 + y] = acc[y][M - 1];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(nb01); GGML_UNUSED(nblk); GGML_UNUSED(N); GGML_UNUSED(wbytes); GGML_UNUSED(yq);
    GGML_UNUSED(yd); GGML_UNUSED(P); GGML_UNUSED(n_tiles); GGML_UNUSED(n_rnd); GGML_UNUSED(m_real); GGML_UNUSED(dst); GGML_UNUSED(dst_s1);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

template <int M>
static void q8wv_launch(const char * W, int nb01, int nblk, int N, uint32_t wbytes, const int8_t * yq, const float * yd,
                        int ncu, int max_waves, int m_real, float * dst, int64_t dst_s1, cudaStream_t stream) {
    constexpr int UN   = M <= 5 ? 2 : 1;   // UN=2 at M 6..8 spills under the 128-VGPR cap of 16 waves/CU
    constexpr int STEP = 32 * UN;
    int P = (Q8WV_LDS_B / (36 * M)) / STEP * STEP;
    P = std::min(P, (nblk + STEP - 1) / STEP * STEP);
    GGML_ASSERT(P >= STEP && M * P * 36 <= Q8WV_LDS_B);

    // mindiv (AITER): fewest rounds at max_waves, then the fewest waves per WG that still need only that many rounds
    const int n_tiles = (N + Q8WV_YT - 1) / Q8WV_YT;
    const int n_rnd   = (n_tiles + ncu * max_waves - 1) / (ncu * max_waves);
    const int wv      = (n_tiles + ncu * n_rnd - 1) / (ncu * n_rnd);
    const dim3 block(64, wv, 1);
    q8wv_mul_mat<M, UN><<<ncu, block, 0, stream>>>(W, nb01, nblk, N, wbytes, yq, yd, P, n_tiles, n_rnd, m_real, dst, dst_s1);
}

// ---------------------------------------------------------------------------------------------------------------------
// Q8-MULTICOL-GEMV-1 (2026-12-01): gfx90a 4-WG/CU natural-Q8_0 int8 MFMA kernel for M = 9..16 (eliminates the
// pp8 -> pp16 +29.2 ms/step mul_mat_q cliff without load-time weight repacking or extra VRAM).
//   - Unit = 32 weight rows x 8 Q8_0 blocks (256 K) = 8,704 B (544 aligned 16-B chunks, natural Q8_0 layout).
//   - LDS  = 8,704 B weights + 4,608 B int8+scale act stage + 2,048 B dummy/kh-red = 15,360 B -> 4 WGs/CU (16 waves/CU).
//   - P = 2 register prefetch stages, L2-cached weight loads (aux=0 by default so consecutive K-stages of the same
//     32-row tile hit shared 128-B L2 boundary lines; 416 WGs x 32 rows x 128 B = 1.7 MB << 8 MB MI210 L2).
//   - Balanced stream-K across G = min(4*ncu, U) WGs + non-blocking last-CTA agent-scope deterministic ticket reduction
//     with pool-allocated tickets zeroed in q8wv_mfma_pre_i8 (zero cudaMalloc, zero extra launch, 100% HIP-graph safe).
// ---------------------------------------------------------------------------------------------------------------------

static __global__ void q8wv_mfma_pre_i8(const float * __restrict__ y, const int64_t s1, const int nblk, const int M,
                                        char * __restrict__ act, uint32_t * __restrict__ tickets, const int n_ht) {
    const int nthr = gridDim.x * gridDim.y * blockDim.x;
    const int gtid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    for (int i = gtid; i < n_ht; i += nthr) {
        tickets[i] = 0u;
    }
    const int c   = blockIdx.y;
    const int blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int i   = threadIdx.x % 32;
    if (blk >= nblk) {
        return;
    }
    const float x = c < M ? y[(int64_t) c * s1 + (int64_t) blk * 32 + i] : 0.0f;
    float amax = fabsf(x);
#if defined(__gfx90a__)
    {
        union { float f; int32_t i; } u;
        u.f = amax; u.i = __builtin_amdgcn_ds_swizzle(u.i, (16 << 10) | 0x1f); amax = fmaxf(amax, u.f);
        u.f = amax; u.i = __builtin_amdgcn_ds_swizzle(u.i, ( 8 << 10) | 0x1f); amax = fmaxf(amax, u.f);
        u.f = amax; u.i = __builtin_amdgcn_ds_swizzle(u.i, ( 4 << 10) | 0x1f); amax = fmaxf(amax, u.f);
        asm volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "+v"(amax));
        __builtin_amdgcn_wave_barrier();
    }
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    }
#endif
    const float d     = amax / 127.0f;
    const float d_inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const bool  ok_d  = (d > 0.0f) && isfinite(d_inv);
    const int   q     = ok_d ? (int) roundf(x * d_inv) : 0;
    char * st = act + (int64_t) (blk / Q8WV_MF_KS) * Q8WV_MF_A1;
    const int b = blk % Q8WV_MF_KS;
    st[b * 512 + ((i / 8) * 16 + c) * 8 + (i % 8)] = (char) q;
    if (i == 0) {
        ((float *) (st + Q8WV_MF_KS * 512))[b * 16 + c] = ok_d ? d : 0.0f;
    }
}

static __device__ __forceinline__ void q8wv_mfma_det_epilogue(
        char * __restrict__ red, const float * __restrict__ part, uint32_t * __restrict__ tickets,
        float * __restrict__ out, const int64_t out_s1,
        const int u0, const int u1, const int S, const int U, const int G, const int M, const int N, const int tid) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    if (u0 >= u1) {
        return;
    }
    int  htA, htB;
    bool pA, pB;
    q8wv_mf_epilogue_tiles(u0, u1, S, htA, htB, pA, pB);
    if (!pA && !pB) {
        return;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    uint32_t * s_last = (uint32_t *) red;
    if (tid == 0) {
        s_last[0] = 0u;
        s_last[1] = 0u;
        if (pA) {
            const int ts = htA * S;
            const int g0 = q8wv_mf_owner(ts, U, G);
            const int g1 = q8wv_mf_owner(ts + S - 1, U, G);
            const uint32_t prev = __hip_atomic_fetch_add(
                &tickets[htA], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_last[0] = (prev == (uint32_t) (g1 - g0)) ? 1u : 0u;
        }
        if (pB) {
            const int ts = htB * S;
            const int g0 = q8wv_mf_owner(ts, U, G);
            const int g1 = q8wv_mf_owner(ts + S - 1, U, G);
            const uint32_t prev = __hip_atomic_fetch_add(
                &tickets[htB], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_last[1] = (prev == (uint32_t) (g1 - g0)) ? 1u : 0u;
        }
    }
    __syncthreads();
    if (s_last[0] || s_last[1]) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (!s_last[k]) {
                continue;
            }
            const int ht = (k == 0) ? htA : htB;
            const int ts = ht * S;
            const int g0 = q8wv_mf_owner(ts, U, G);
            const int g1 = q8wv_mf_owner(ts + S - 1, U, G);
            for (int e = tid; e < M * Q8WV_MF_RT; e += Q8WV_MF_NT) {
                const int col = e >> 5;
                const int rl  = e & 31;
                const int row = ht * Q8WV_MF_RT + rl;
                if (row < N) {
                    float sum = 0.0f;
                    for (int gg = g0; gg <= g1; ++gg) {
                        const int sl = q8wv_mf_part_slot(ts, q8wv_mf_u0(gg, U, G));
                        const float * gp = part + ((size_t) gg * 2 + (size_t) sl) * (Q8WV_MF_MAXM * Q8WV_MF_RT)
                                           + col * Q8WV_MF_RT + rl;
                        sum += __hip_atomic_load(gp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    out[(int64_t) col * out_s1 + row] = sum;
                }
            }
        }
    }
#else
    GGML_UNUSED(red); GGML_UNUSED(part); GGML_UNUSED(tickets); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    GGML_UNUSED(u0); GGML_UNUSED(u1); GGML_UNUSED(S); GGML_UNUSED(U); GGML_UNUSED(G);
    GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(tid);
#endif
}

template <int P, int AUX>
static __global__ void __launch_bounds__(Q8WV_MF_NT, 4)
q8wv_mul_mat_mfma16(const char * __restrict__ W, const int nb01, const uint32_t tstride, const uint32_t wbytes,
                    const char * __restrict__ act, const uint32_t abytes,
                    const int S, const int U, const int G, const int M, const int N,
                    float * __restrict__ out, const int64_t out_s1,
                    float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[Q8WV_MF_LDS_B];
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = q8wv_mf_u0(g, U, G);
    const int u1   = q8wv_mf_u0(g + 1, U, G);

    const uint32_t vb0 = q8wv_mf_vb_offset(tid,       nb01);
    const uint32_t vb1 = q8wv_mf_vb_offset(tid + 256, nb01);
    const uint32_t vb2 = q8wv_mf_vb_offset(tid + 512, nb01);
    const uint32_t ab0 = q8wv_mf_ab_offset(tid,       M);
    const uint32_t ab1 = q8wv_mf_ab_offset(tid + 256, M);

    const q8wv_int4 wrsrc = q8wv_make_rsrc(W, wbytes);
    const q8wv_int4 arsrc = q8wv_make_rsrc(act, abytes);

    struct regs { q8wv_int4 w[3]; q8wv_int4 a[2]; };
    int ui = u0, iht = u0 / S, iks = u0 - (u0 / S) * S;
    auto issue_next = [&](regs & R) {
        const bool live = ui < u1;
        const uint32_t sw = live ? ((uint32_t) iht * tstride + (uint32_t) (iks * Q8WV_MF_ROWB)) : wbytes;
        const uint32_t sa = live ? (uint32_t) (iks * Q8WV_MF_A1) : abytes;
        R.w[0] = q8wv_buf_x4(wrsrc, (int) (sw + vb0), 0, AUX);
        R.w[1] = q8wv_buf_x4(wrsrc, (int) (sw + vb1), 0, AUX);
        R.w[2] = q8wv_buf_x4(wrsrc, (int) (sw + vb2), 0, AUX);
        R.a[0] = q8wv_buf_x4(arsrc, (int) (sa + ab0), 0, 0);
        R.a[1] = q8wv_buf_x4(arsrc, (int) (sa + ab1), 0, 0);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };

    char * red = lds + Q8WV_MF_WSTAGE + Q8WV_MF_A1;
    auto commit = [&](const regs & R) {
        *(q8wv_int4 *) (lds + tid * 16)         = R.w[0];
        *(q8wv_int4 *) (lds + (tid + 256) * 16) = R.w[1];
        *(q8wv_int4 *) (tid < 32 ? lds + (tid + 512) * 16 : red + lane * 16) = R.w[2];
        *(q8wv_int4 *) (lds + Q8WV_MF_WSTAGE + tid * 16) = R.a[0];
        *(q8wv_int4 *) (tid < 32 ? lds + Q8WV_MF_WSTAGE + (tid + 256) * 16 : red + lane * 16) = R.a[1];
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto compute = [&]() {
        const char * lw = lds + (16 * rg + j) * Q8WV_MF_ROWB;
        const char * la = lds + Q8WV_MF_WSTAGE;
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int i = 4 * kh + ii;
            int w0, w1;
            if (ii % 2 == 0) {
                const int * p = (const int *) (lw + 34 * i + 8 * gq);
                const int d0 = p[0], d1 = p[1], d2 = p[2];
                w0 = (int) __builtin_amdgcn_alignbyte((uint32_t) d1, (uint32_t) d0, 2);
                w1 = (int) __builtin_amdgcn_alignbyte((uint32_t) d2, (uint32_t) d1, 2);
            } else {
                const int * p = (const int *) (lw + 34 * i + 2 + 8 * gq);
                w0 = p[0];
                w1 = p[1];
            }
            const float  dw = __half2float(*(const __half *) (lw + 34 * i));
            const int2   a  = *(const int2 *) (la + i * 512 + lane * 8);
            const float4 da = *(const float4 *) (la + Q8WV_MF_KS * 512 + i * 64 + gq * 16);
            const q8wv_int4 z = {0, 0, 0, 0};
            q8wv_int4 s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
            s           = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
            acc[0] += (float) s[0] * (dw * da.x);
            acc[1] += (float) s[1] * (dw * da.y);
            acc[2] += (float) s[2] * (dw * da.z);
            acc[3] += (float) s[3] * (dw * da.w);
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_unit = [&](const int uc) {
        if (cks == S - 1 || uc == u1 - 1) {
            float * rf = (float *) red;
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc[r];
                }
            }
            Q8WV_LDS_BARRIER();
            if (kh == 0) {
                const int  ts   = cht * S;
                const bool full = ts >= u0 && ts + S <= u1;
                if (full) {
                    const int row = cht * Q8WV_MF_RT + 16 * rg + j;
                    if (row < N) {
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float v = acc[r] + rf[(rg * 4 + r) * 64 + lane];
                            if (c0 + r < M) {
                                out[(int64_t) (c0 + r) * out_s1 + row] = v;
                            }
                        }
                    }
                } else {
                    const int slot = q8wv_mf_part_slot(ts, u0);
                    float * pp = part + ((size_t) g * 2 + (size_t) slot) * (Q8WV_MF_MAXM * Q8WV_MF_RT)
                                 + c0 * Q8WV_MF_RT + 16 * rg + j;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float v = acc[r] + rf[(rg * 4 + r) * 64 + lane];
                        if (c0 + r < M) {
                            __hip_atomic_store(pp + r * Q8WV_MF_RT, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r] = 0.0f;
            }
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
    };

    regs R[P];
#pragma unroll
    for (int jj = 0; jj < P; ++jj) {
        issue_next(R[jj]);
        asm volatile("" ::: "memory");
    }
    int u = u0;
    do {
#pragma unroll
        for (int jj = 0; jj < P; ++jj) {
            commit(R[jj]);
            issue_next(R[jj]);
            Q8WV_LDS_BARRIER();
            if (u + jj < u1) {
                compute();
                end_of_unit(u + jj);
            }
            Q8WV_LDS_BARRIER();
        }
        u += P;
    } while (u < u1);

    q8wv_mfma_det_epilogue(red, part, tickets, out, out_s1, u0, u1, S, U, G, M, N, tid);
#else
    GGML_UNUSED(W); GGML_UNUSED(nb01); GGML_UNUSED(tstride); GGML_UNUSED(wbytes);
    GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S); GGML_UNUSED(U); GGML_UNUSED(G);
    GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// ---------------------------------------------------------------------------------------------------------------------
// Q8-BW-ROOFLINE-SMALLM28 (2026-12-01): gfx90a 4-WG/CU low-LDS (13,056 B) natural-Q8_0 int8 MFMA kernel for M = 2..8.
// Eliminates BOTH the M=2..4 scalar MMVQ bottleneck (~39-50% peak) AND the M=5..8 q8wv_mul_mat 65,536 B LDS 1-WG/CU
// cliff (~38-55% peak) without load-time weight repacking or extra VRAM.
//   - Unit = 32 weight rows x 8 Q8_0 blocks (256 K) = 8,704 B (544 aligned 16-B chunks, natural Q8_0 layout).
//   - Compact 8-column activation stage = 2,304 B (144 aligned 16-B chunks) -> ONE buffer_load_dwordx4 per thread!
//   - LDS = 8,704 B weights + 2,304 B compact act + 2,048 B dummy/kh-red = 13,056 B -> 4 WGs/CU (16 waves/CU).
//   - 32-bit fastdiv stream-K partition (eliminates ~300-inst 64-bit software division prologue/epilogue).
//   - Vectorized float4 + pure 1-cycle DPP q8wv_mfma8_pre_i8 (zero ds_swizzle, char4 32-bit stores, grid.y=(M+3)&~3).
//   - Non-blocking last-CTA agent-scope deterministic ticket reduction (pool-allocated, 100% HIP-graph safe).
// ---------------------------------------------------------------------------------------------------------------------

static __global__ void __launch_bounds__(256, 4)
q8wv_mfma8_pre_i8(const float * __restrict__ y, const int64_t s1, const int nblk, const int M,
                  char * __restrict__ act, uint32_t * __restrict__ tickets, const int n_ht) {
    const int nthr = gridDim.x * gridDim.y * blockDim.x;
    const int gtid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    for (int i = gtid; i < n_ht; i += nthr) {
        tickets[i] = 0u;
    }
    // 8 lanes per Q8_0 block (4 floats/lane = float4), 32 blocks per 256-thread WG.
    const int c   = blockIdx.y;
    const int blk = blockIdx.x * (blockDim.x >> 3) + (threadIdx.x >> 3);
    const int i4  = threadIdx.x & 7;
    if (blk >= nblk) {
        return;
    }
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (c < M) {
        v = *(const float4 *) (y + (int64_t) c * s1 + (int64_t) blk * 32 + i4 * 4);
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#if defined(__gfx90a__)
    asm volatile(
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(amax));
#else
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o, 8));
    }
#endif
    const float d     = amax * (1.0f / 127.0f);
    const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const bool  ok_d  = (d > 0.0f) && isfinite(d) && isfinite(d_inv);
    uint32_t q4 = 0u;
    if (ok_d) {
        const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
        const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
        const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
        const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
        q4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    char * st = act + (int64_t) (blk / Q8WV_SM_KS) * Q8WV_SM_A1;
    const int b   = blk % Q8WV_SM_KS;
    const int gq  = i4 >> 1;
    const int sub = (i4 & 1) << 2;
    *(uint32_t *) (st + b * 256 + (gq * Q8WV_SM_MAXM + c) * 8 + sub) = q4;
    if (i4 == 0) {
        ((float *) (st + Q8WV_SM_AQ_B))[b * Q8WV_SM_MAXM + c] = ok_d ? d : 0.0f;
    }
}

static __device__ __forceinline__ void q8wv_mfma8_det_epilogue(
        char * __restrict__ red, const float * __restrict__ part, uint32_t * __restrict__ tickets,
        float * __restrict__ out, const int64_t out_s1,
        const int u0, const int u1, const int S, const uint3 S_fd,
        const int U, const uint3 U_fd, const int G, const uint3 G_fd,
        const int M, const int N, const int tid) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    if (u0 >= u1) {
        return;
    }
    const int  htA = (int) fastdiv((uint32_t) u0, S_fd);
    const int  htB = (int) fastdiv((uint32_t) (u1 - 1), S_fd);
    const bool pA  = (htA * S < u0) || (htA * S + S > u1);
    const bool pB  = (htB != htA) && (htB * S + S > u1);
    if (!pA && !pB) {
        return;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    uint32_t * s_last = (uint32_t *) red;
    if (tid == 0) {
        s_last[0] = 0u;
        s_last[1] = 0u;
        if (pA) {
            const uint32_t ts = (uint32_t) (htA * S);
            const uint32_t g0 = fastdiv((ts + 1u) * (uint32_t) G - 1u, U_fd);
            const uint32_t g1 = fastdiv((ts + (uint32_t) S) * (uint32_t) G - 1u, U_fd);
            const uint32_t prev = __hip_atomic_fetch_add(
                &tickets[htA], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_last[0] = (prev == (g1 - g0)) ? 1u : 0u;
        }
        if (pB) {
            const uint32_t ts = (uint32_t) (htB * S);
            const uint32_t g0 = fastdiv((ts + 1u) * (uint32_t) G - 1u, U_fd);
            const uint32_t g1 = fastdiv((ts + (uint32_t) S) * (uint32_t) G - 1u, U_fd);
            const uint32_t prev = __hip_atomic_fetch_add(
                &tickets[htB], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_last[1] = (prev == (g1 - g0)) ? 1u : 0u;
        }
    }
    __syncthreads();
    if (s_last[0] || s_last[1]) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (!s_last[k]) {
                continue;
            }
            const int      ht = (k == 0) ? htA : htB;
            const uint32_t ts = (uint32_t) (ht * S);
            const int      g0 = (int) fastdiv((ts + 1u) * (uint32_t) G - 1u, U_fd);
            const int      g1 = (int) fastdiv((ts + (uint32_t) S) * (uint32_t) G - 1u, U_fd);
            // M * 32 <= 256 == Q8WV_SM_NT -> single pass, zero loop overhead!
            if (tid < M * Q8WV_SM_RT) {
                const int col = tid >> 5;
                const int rl  = tid & 31;
                const int row = ht * Q8WV_SM_RT + rl;
                if (row < N) {
                    float sum = 0.0f;
                    for (int gg = g0; gg <= g1; ++gg) {
                        const int u0_gg = (int) fastdiv((uint32_t) gg * (uint32_t) U, G_fd);
                        const int sl    = q8wv_sm_part_slot((int) ts, u0_gg);
                        const float * gp = part + ((size_t) gg * 2 + (size_t) sl) * (Q8WV_SM_MAXM * Q8WV_SM_RT)
                                           + col * Q8WV_SM_RT + rl;
                        sum += __hip_atomic_load(gp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    out[(int64_t) col * out_s1 + row] = sum;
                }
            }
        }
    }
#else
    GGML_UNUSED(red); GGML_UNUSED(part); GGML_UNUSED(tickets); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    GGML_UNUSED(u0); GGML_UNUSED(u1); GGML_UNUSED(S); GGML_UNUSED(S_fd);
    GGML_UNUSED(U); GGML_UNUSED(U_fd); GGML_UNUSED(G); GGML_UNUSED(G_fd);
    GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(tid);
#endif
}

template <int P, int AUX>
static __global__ void __launch_bounds__(Q8WV_SM_NT, 4)
q8wv_mul_mat_mfma8(const char * __restrict__ W, const int nb01, const uint32_t tstride, const uint32_t wbytes,
                   const char * __restrict__ act, const uint32_t abytes,
                   const int S, const uint3 S_fd, const int U, const uint3 U_fd, const int G, const uint3 G_fd,
                   const int M, const int N,
                   float * __restrict__ out, const int64_t out_s1,
                   float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[Q8WV_SM_LDS_B];
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) fastdiv((uint32_t) g * (uint32_t) U, G_fd);
    const int u1   = (int) fastdiv((uint32_t) (g + 1) * (uint32_t) U, G_fd);

    const uint32_t vb0 = q8wv_sm_vb_offset(tid,       nb01);
    const uint32_t vb1 = q8wv_sm_vb_offset(tid + 256, nb01);
    const uint32_t vb2 = q8wv_sm_vb_offset(tid + 512, nb01);
    const uint32_t ab0 = q8wv_sm_ab_offset(tid,       M);

    const q8wv_int4 wrsrc = q8wv_make_rsrc(W, wbytes);
    const q8wv_int4 arsrc = q8wv_make_rsrc(act, abytes);

    // Compact 8-column stage: ONLY 4 buffer_load_dwordx4 per thread (3 weights + 1 packed act)!
    struct regs { q8wv_int4 w[3]; q8wv_int4 a; };
    int ui = u0;
    int iht = (int) fastdiv((uint32_t) u0, S_fd);
    int iks = u0 - iht * S;
    auto issue_next = [&](regs & R) {
        const bool live = ui < u1;
        const uint32_t sw = live ? ((uint32_t) iht * tstride + (uint32_t) (iks * Q8WV_SM_ROWB)) : wbytes;
        const uint32_t sa = live ? (uint32_t) (iks * Q8WV_SM_A1) : abytes;
        R.w[0] = q8wv_buf_x4(wrsrc, (int) (sw + vb0), 0, AUX);
        R.w[1] = q8wv_buf_x4(wrsrc, (int) (sw + vb1), 0, AUX);
        R.w[2] = q8wv_buf_x4(wrsrc, (int) (sw + vb2), 0, AUX);
        R.a    = q8wv_buf_x4(arsrc, (int) (sa + ab0), 0, 0);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };

    char * red = lds + Q8WV_SM_WSTAGE + Q8WV_SM_A1;
    auto commit = [&](const regs & R) {
        *(q8wv_int4 *) (lds + tid * 16)         = R.w[0];
        *(q8wv_int4 *) (lds + (tid + 256) * 16) = R.w[1];
        *(q8wv_int4 *) (tid < 32 ? lds + (tid + 512) * 16 : red + lane * 16) = R.w[2];
        *(q8wv_int4 *) (tid < Q8WV_SM_ACHUNKS ? lds + Q8WV_SM_WSTAGE + tid * 16 : red + lane * 16) = R.a;
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto compute = [&]() {
        const char * lw = lds + (16 * rg + j) * Q8WV_SM_ROWB + (4 * kh) * 34;
        const char * la = lds + Q8WV_SM_WSTAGE + (4 * kh) * 256 + (gq * Q8WV_SM_MAXM + (j & 7)) * 8;
        const char * ld = lds + Q8WV_SM_WSTAGE + Q8WV_SM_AQ_B + (4 * kh) * 32 + (gq & 1) * 16;
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            int w0, w1;
            if (ii % 2 == 0) {
                const int * p = (const int *) (lw + 34 * ii + 8 * gq);
                const int d0 = p[0], d1 = p[1], d2 = p[2];
                w0 = (int) __builtin_amdgcn_alignbyte((uint32_t) d1, (uint32_t) d0, 2);
                w1 = (int) __builtin_amdgcn_alignbyte((uint32_t) d2, (uint32_t) d1, 2);
            } else {
                const int * p = (const int *) (lw + 34 * ii + 2 + 8 * gq);
                w0 = p[0];
                w1 = p[1];
            }
            const float  dw = __half2float(*(const __half *) (lw + 34 * ii));
            const int2   a  = *(const int2 *) (la + ii * 256);
            const float4 da = *(const float4 *) (ld + ii * 32);
            const q8wv_int4 z = {0, 0, 0, 0};
            q8wv_int4 s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
            s           = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
            acc[0] += (float) s[0] * (dw * da.x);
            acc[1] += (float) s[1] * (dw * da.y);
            acc[2] += (float) s[2] * (dw * da.z);
            acc[3] += (float) s[3] * (dw * da.w);
        }
    };

    int cht = (int) fastdiv((uint32_t) u0, S_fd);
    int cks = u0 - cht * S;
    auto end_of_unit = [&](const int uc) {
        if (cks == S - 1 || uc == u1 - 1) {
            float * rf = (float *) red;
            // Only lanes 0..31 (c0 = 0, 4 -> columns 0..7) hold live outputs for M <= 8!
            if (kh == 1 && lane < 32) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 32 + lane] = acc[r];
                }
            }
            Q8WV_LDS_BARRIER();
            if (kh == 0 && lane < 32) {
                const int  ts   = cht * S;
                const bool full = ts >= u0 && ts + S <= u1;
                // Keep flush pointers out of the hot streaming loop (saves 10 VGPRs across P=2/P=3 stages).
                int c0_f = c0;
                asm volatile("" : "+v"(c0_f));
                if (full) {
                    const int row = cht * Q8WV_SM_RT + 16 * rg + j;
                    if (row < N) {
                        float * op = out + (int64_t) c0_f * out_s1 + row;
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float v = acc[r] + rf[(rg * 4 + r) * 32 + lane];
                            if (c0_f + r < M) {
                                op[(int64_t) r * out_s1] = v;
                            }
                        }
                    }
                } else {
                    const int slot = q8wv_sm_part_slot(ts, u0);
                    float * pp = part + ((size_t) g * 2 + (size_t) slot) * (Q8WV_SM_MAXM * Q8WV_SM_RT)
                                 + c0_f * Q8WV_SM_RT + 16 * rg + j;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float v = acc[r] + rf[(rg * 4 + r) * 32 + lane];
                        if (c0_f + r < M) {
                            __hip_atomic_store(pp + r * Q8WV_SM_RT, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r] = 0.0f;
            }
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
    };

    regs R[P];
#pragma unroll
    for (int jj = 0; jj < P; ++jj) {
        issue_next(R[jj]);
        asm volatile("" ::: "memory");
    }
    int u = u0;
    do {
#pragma unroll
        for (int jj = 0; jj < P; ++jj) {
            commit(R[jj]);
            issue_next(R[jj]);
            Q8WV_LDS_BARRIER();
            if (u + jj < u1) {
                compute();
                end_of_unit(u + jj);
            }
            Q8WV_LDS_BARRIER();
        }
        u += P;
    } while (u < u1);

    q8wv_mfma8_det_epilogue(red, part, tickets, out, out_s1, u0, u1, S, S_fd, U, U_fd, G, G_fd, M, N, tid);
#else
    GGML_UNUSED(W); GGML_UNUSED(nb01); GGML_UNUSED(tstride); GGML_UNUSED(wbytes);
    GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S); GGML_UNUSED(S_fd);
    GGML_UNUSED(U); GGML_UNUSED(U_fd); GGML_UNUSED(G); GGML_UNUSED(G_fd);
    GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

void ggml_cuda_mul_mat_q8_wvsk(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const q8wv_cfg & cfg = q8wv_get_cfg();
    {
        // Path witness (gate packets grep it; also the build's strings content marker).
        static std::atomic<int64_t> n_calls{0};
        if (n_calls.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8_wvsk: gfx90a wvSplitK Q8_0 path ran (call 1, dpp reduce, lds act pages; %s | %s)\n",
                q8wv_multicol16_build_marker, q8wv_smallm_build_marker);
        }
    }
    cudaStream_t stream = ctx.stream();
    const int     N      = (int) src0->ne[1];
    const int     M      = (int) src1->ne[1];
    const int     nblk   = (int) (src0->ne[0] / 32);
    const int64_t s1     = src1->nb[1] / sizeof(float);
    const int64_t dst_s1 = dst->nb[1]  / sizeof(float);
    const int     ncu    = ggml_cuda_info().devices[ctx.device].nsm;
    GGML_ASSERT(M >= 1 && M <= Q8WV_MAXM);

    // Q8-MULTICOL-GEMV-1: route M in [mfma_min..16] (default 9..16) to the 4-WG/CU natural-Q8_0 MFMA16 kernel when
    // eligible (K % 256 == 0, 16-B aligned); otherwise fall through cleanly to q8wv_mul_mat<MK, 1>.
    const q8wv_mf_launch_plan mfp = q8wv_mf_make_plan(
        src0->ne[0], src0->ne[1], src0->nb[1], (uintptr_t) src0->data,
        M, ncu, cfg.mfma_min, cfg.q8wv16 == 1, cfg.mfma_wg);
    if (mfp.use_mfma16) {
        {
            static std::atomic<int64_t> n_mfma_calls{0};
            if (n_mfma_calls.fetch_add(1) == 0) {
                GGML_LOG_INFO("ggml_cuda_q8_wvsk: MFMA16 natural-Q8_0 4-WG/CU path ran (call 1, M=%d, slc=%d, %s)\n",
                    M, cfg.mfma_slc, q8wv_multicol16_build_marker);
            }
        }
        ggml_cuda_pool_alloc<char>     act(ctx.pool(), (size_t) mfp.abytes);
        ggml_cuda_pool_alloc<uint32_t> tickets(ctx.pool(), (size_t) mfp.n_ht);
        ggml_cuda_pool_alloc<float>    part(ctx.pool(), (size_t) mfp.G * 2 * Q8WV_MF_MAXM * Q8WV_MF_RT);
        {
            const dim3 grid((nblk + 7) / 8, Q8WV_MF_MAXM, 1);
            q8wv_mfma_pre_i8<<<grid, 256, 0, stream>>>(
                (const float *) src1->data, s1, nblk, M, act.get(), tickets.get(), mfp.n_ht);
        }
        const char * W    = (const char *) src0->data;
        const int    nb01 = (int) src0->nb[1];
        float *      d    = (float *) dst->data;
        if (cfg.mfma_slc != 0) {
            q8wv_mul_mat_mfma16<2, 2><<<mfp.G, Q8WV_MF_NT, 0, stream>>>(
                W, nb01, mfp.tstride, mfp.wbytes, act.get(), mfp.abytes,
                mfp.S, mfp.U, mfp.G, M, N, d, dst_s1, part.get(), tickets.get());
        } else {
            q8wv_mul_mat_mfma16<2, 0><<<mfp.G, Q8WV_MF_NT, 0, stream>>>(
                W, nb01, mfp.tstride, mfp.wbytes, act.get(), mfp.abytes,
                mfp.S, mfp.U, mfp.G, M, N, d, dst_s1, part.get(), tickets.get());
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Q8-BW-ROOFLINE-SMALLM28: route M in [mmin..8] (default 2..8) to the 13,056 B LDS 4-WG/CU natural-Q8_0
    // MFMA8 kernel when eligible (K % 256 == 0, 16-B aligned); otherwise fall through cleanly to q8wv_mul_mat.
    const q8wv_sm_launch_plan smp = q8wv_sm_make_plan(
        src0->ne[0], src0->ne[1], src0->nb[1], (uintptr_t) src0->data,
        s1, (uintptr_t) src1->data,
        M, ncu, cfg.mmin, cfg.smallm == 1, cfg.smallm_wg);
    if (smp.use_mfma8) {
        const int use_p = cfg.smallm_p != 0 ? cfg.smallm_p : (smp.U >= 3 * smp.G ? 3 : 2);
        {
            static std::atomic<int64_t> n_sm_calls{0};
            if (n_sm_calls.fetch_add(1) == 0) {
                GGML_LOG_INFO("ggml_cuda_q8_wvsk: MFMA8 small-M 4-WG/CU 13KB-LDS path ran (call 1, M=%d, P=%d, slc=%d, %s)\n",
                    M, use_p, cfg.smallm_slc, q8wv_smallm_build_marker);
            }
        }
        ggml_cuda_pool_alloc<char>     act(ctx.pool(), (size_t) smp.abytes);
        ggml_cuda_pool_alloc<uint32_t> tickets(ctx.pool(), (size_t) smp.n_ht);
        ggml_cuda_pool_alloc<float>    part(ctx.pool(), (size_t) smp.G * 2 * Q8WV_SM_MAXM * Q8WV_SM_RT);
        {
            // 32 Q8_0 blocks per 256-thread WG (8 lanes/block via float4)
            const dim3 grid((nblk + 31) / 32, smp.pre_cols, 1);
            q8wv_mfma8_pre_i8<<<grid, 256, 0, stream>>>(
                (const float *) src1->data, s1, nblk, M, act.get(), tickets.get(), smp.n_ht);
        }
        const uint3 S_fd = init_fastdiv_values((uint64_t) smp.S);
        const uint3 U_fd = init_fastdiv_values((uint64_t) smp.U);
        const uint3 G_fd = init_fastdiv_values((uint64_t) smp.G);
        const char * W    = (const char *) src0->data;
        const int    nb01 = (int) src0->nb[1];
        float *      d    = (float *) dst->data;
        if (use_p == 3) {
            if (cfg.smallm_slc != 0) {
                q8wv_mul_mat_mfma8<3, 2><<<smp.G, Q8WV_SM_NT, 0, stream>>>(
                    W, nb01, smp.tstride, smp.wbytes, act.get(), smp.abytes,
                    smp.S, S_fd, smp.U, U_fd, smp.G, G_fd, M, N, d, dst_s1, part.get(), tickets.get());
            } else {
                q8wv_mul_mat_mfma8<3, 0><<<smp.G, Q8WV_SM_NT, 0, stream>>>(
                    W, nb01, smp.tstride, smp.wbytes, act.get(), smp.abytes,
                    smp.S, S_fd, smp.U, U_fd, smp.G, G_fd, M, N, d, dst_s1, part.get(), tickets.get());
            }
        } else {
            if (cfg.smallm_slc != 0) {
                q8wv_mul_mat_mfma8<2, 2><<<smp.G, Q8WV_SM_NT, 0, stream>>>(
                    W, nb01, smp.tstride, smp.wbytes, act.get(), smp.abytes,
                    smp.S, S_fd, smp.U, U_fd, smp.G, G_fd, M, N, d, dst_s1, part.get(), tickets.get());
            } else {
                q8wv_mul_mat_mfma8<2, 0><<<smp.G, Q8WV_SM_NT, 0, stream>>>(
                    W, nb01, smp.tstride, smp.wbytes, act.get(), smp.abytes,
                    smp.S, S_fd, smp.U, U_fd, smp.G, G_fd, M, N, d, dst_s1, part.get(), tickets.get());
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // odd M > 8 runs the M+1 instantiation with a zero column (odd 9..15 spill under the 128-VGPR cap; even do not)
    const int MK = (M > 8 && (M & 1)) ? M + 1 : M;
    ggml_cuda_pool_alloc<int8_t> yq(ctx.pool(), (size_t) MK * nblk * 32);
    ggml_cuda_pool_alloc<float>  yd(ctx.pool(), (size_t) MK * nblk);
    {
        const dim3 grid((nblk + 7) / 8, MK, 1);
        q8wv_quantize<<<grid, 256, 0, stream>>>((const float *) src1->data, s1, nblk, M, yq.get(), yd.get());
    }
    const char *   W      = (const char *) src0->data;
    const int      nb01   = (int) src0->nb[1];
    const uint32_t wbytes = (uint32_t) ggml_nbytes(src0);
    float *        d      = (float *) dst->data;
    switch (MK) {
#define Q8WV_CASE(m) case m: q8wv_launch<m>(W, nb01, nblk, N, wbytes, yq.get(), yd.get(), ncu, cfg.waves, M, d, dst_s1, stream); break;
        Q8WV_CASE(2)  Q8WV_CASE(3)  Q8WV_CASE(4)  Q8WV_CASE(5)  Q8WV_CASE(6)  Q8WV_CASE(7)  Q8WV_CASE(8)
        Q8WV_CASE(10) Q8WV_CASE(12) Q8WV_CASE(14) Q8WV_CASE(16)
#undef Q8WV_CASE
        default: GGML_ABORT("q8_wvsk: unsupported M=%d", MK);
    }
    CUDA_CHECK(cudaGetLastError());
}
