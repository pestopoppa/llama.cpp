#include "mmvf-cdna-m1.cuh"
// DTREE-0-Q8MF-V2 (speculative-decoding.md): roofline redesign of the gfx90a small-M Q8_0 MUL_MAT for DFlash / tree
// verify (M = 9..16 verify rows, including the LM head at M = W), LARGE weights only (> 6 MiB by default). OPT-IN:
//   GGML_HIP_Q8_MF=1  int8: q8_1-style activations (int8 + per-block scale, quantised once per call) x int8 weights on
//                     v_mfma_i32_16x16x16i8, per-block i32 -> f32 scale epilogue
//   GGML_HIP_Q8_MF=2  f16:  f16 activations (converted once per call) x Q8_0 weights dequantised IN REGISTERS to f16
//                     (scale folded in) on v_mfma_f32_32x32x8f16, f32 accumulation over all of K, no epilogue
// Routed in ggml-cuda.cu BEFORE the wvsk branch, CDNA2 only, so with the knob off nothing changes.
//
// Roofline (27B Q8_0, MI210: 104 CU, 1.7 GHz, ~1.6 TB/s HBM, 181 TOPS int8 / 181 TFLOPS f16 MFMA): at M <= 16 the verify
// GEMM is a weight stream: ~28 GB/pass = ~17.5 ms at any M, i.e. ~15.4 GB/s = ~9 B/clk per CU. Target t16 ~ t1.
//
// Why v1 (2c9381805) falls short of the HBM rate (offline accounting of its ISA, isa-stats.json of v1):
//  * per Q8_0 block and lane it issued 3 loads (buffer_load_dwordx2 + buffer_load_dword + buffer_load_ushort) for 8.5
//    useful bytes, with lane = weight row: one wave instruction touches 16 rows x 32-34 B, i.e. 16-32 distinct 64 B
//    lines, each line partially, and the SAME line is requested again by the next instruction (dword after dwordx2,
//    ushort scale) and by the next block (a 64 B line holds ~1.9 blocks). ~48-80 line requests per 544 B of weights
//    = 7-11 B per TA/TCP tag lookup, against a need of ~9 B/clk/CU; with slc (stream) loads the L1 does not keep the
//    line, so the re-requests go to L2: ~3-5x L2 request amplification -> L2-request bound well below HBM rate.
//  * 16 waves x 16 rows = 256 concurrent 34 B-stride row streams per CU (poor DRAM page locality).
//  * a full-WG LDS barrier per 16-row tile synchronises 16 waves every ~87 KB of weight.
//  * K > 8192 (ffn_down) needed C chunks + a second (reduce) launch; at N = 5120 G = 104/C WGs per chunk with an uneven
//    tile count -> idle CUs in the tail.
//
// V2 design (both variants share the memory path; only the LDS -> MFMA fragment code differs):
//  * STAGE = 64 weight rows x 8 Q8_0 blocks (256 k) = 64 x 272 B = 17408 B. 272 = 17 x 16, and the row stride is a
//    multiple of 16 when K % 256 == 0, so every row segment of a stage is 17 ALIGNED dwordx4 chunks: the 256 threads load
//    the stage as 1088 fully used 16 B chunks (4.25 buffer_load_dwordx4 per thread, slc), each 64 B line requested
//    exactly once by 4 adjacent lanes. ~1 KB per wave instruction vs ~180 B in v1.
//  * the stage is written raw to LDS (ds_write_b128) and re-read in MFMA fragment layout (Q8_0 qs are only 2-byte aligned:
//    aligned dword reads + v_alignbyte, parity of the block is compile-time) -> LDS traffic ~3x the weight bytes, well
//    under the 128 B/clk/CU LDS rate (the HBM share is ~9 B/clk/CU).
//  * activations are quantised (MF=1: int8 + f32 scale per (block, column), q8_1 style) / converted (MF=2: f16) ONCE per
//    call into a stage-major buffer (L2 resident, <= 16 x K x 2 B) and staged into LDS together with the weights: one
//    activation stage (4.5 / 8 KB) feeds all 64 rows of the stage -> activation L2 traffic 26 % / 47 % of the weight
//    bytes, all 16 MFMA columns fed from one K-tile weight load.
//  * double-buffered LDS stage + TWO more stages in flight in VGPRs (prefetch distance 2 stages, ~35 KB weight bytes in
//    flight per CU, Little: 1.6 TB/s x ~2 us / 104 CU ~ 31 KB), ONE LDS-only barrier per stage (does not drain vmcnt).
//  * stream-K: the flattened (64-row tile, stage) space of T = ceil(N/64) * K/256 stages is cut into G = #CU contiguous
//    ranges of L = ceil(T/G) stages, one persistent WG (4 waves) per CU, so every CU streams the same byte count at any
//    N (N = 5120: 80 tiles x 20 stages / 104 = 15.4 stages each; LM head: 746 each). Tiles fully inside a range are
//    stored directly; the <= 2 boundary tiles per WG write a 16 x 64 f32 partial and bump a per-tile counter; the LAST
//    arriving WG sums the partials in WG order (deterministic, independent of arrival) and stores. No second launch,
//    counters are zeroed by the activation pre-pass (same stream, before the GEMM).
//  * MF=1 fragments: wave w owns rows 16w..16w+15 of the tile and all 8 blocks of the stage. MFMA srcA = activations
//    (16 columns x 16 k), srcB = weights (16 k x 16 rows), D[col][row]: lane l holds weight row l%16 in B and D, and
//    qs bytes 8g..8g+7 (g = l/16) of each block; 2 MFMA per block into a fresh i32 tile, then acc += i32 * (d_w * d_a).
//  * MF=2 fragments: wave w owns rows 32*(w&1).. +31 and blocks 4*(w>>1).. +3 of every stage (the two K halves are summed
//    through LDS once per tile flush). MFMA srcA = activations (32 "rows" = columns, 16..31 zero), srcB = weights; lane l
//    holds weight row l%32 and qs bytes 16h..16h+15 (h = l/32) of each block, dequantised with the magic-number trick
//    (x ^ 0x80 | 0x6400 as f16 = 1152 + x, v_perm_b32) then (h - 1152) * d_w in packed f16; 4 MFMA per block.
//    At M <= 16 half of each 32x32x8 MFMA is padding: its per-byte MFMA cost is 2x MF=1's (still ~1.9x the HBM share).
//  * odd M / M < 16: zero activation columns, only columns < M are stored. Rows >= N clamp to N-1 at load, dropped at store.
//  Env: GGML_HIP_Q8_MF=1|2 (V2) or 3|4 (V3, below) (default 0 = off), GGML_HIP_Q8_MF_MIN / _MAX (M range, default 9..16),
//       GGML_HIP_Q8_MF_MIN_BYTES (default 6 MiB: only weights strictly larger), GGML_HIP_Q8_MF_WG (WG count, default #CU
//       for V2, 2 x #CU for V3), GGML_HIP_Q8_MF_SLC (V3 only: 1 = slc/nontemporal weight loads, default 0).
//
// DTREE-0-Q8MF-V3 (speculative-decoding.md): V3 memory path. Gate V2 (ak-dtree0-q8mf2-gate-gpu-20261120) was flat in M but
// its op rate topped out at 0.75-0.95 TB/s (head 248320x5120 n1: 949 GB/s = 9.1 GB/s/CU, 1.9 us per 17 KB stage).
//  Why (Little's law, offline): V2 keeps 1 WG of 4 waves per CU (LDS-bound) and 2 register stages; the commit of stage u+1
//  waits until it lands, so the bytes in flight per CU oscillate between ~1 stage (17 KB, just before a commit returns)
//  and 2 stages (35 KB, just after the next issue): ~26 KB average. 9.1 GB/s/CU x L = 26 KB -> loaded latency L ~ 2.8 us,
//  i.e. V2 is latency-bound. 1.25 TB/s needs 12 GB/s/CU x ~3 us (latency rises with load) ~ 36 KB in flight AT ALL TIMES
//  per CU; wvsk (1.15-1.24 TB/s at small M) keeps ~70 KB/CU in flight (16 waves x 4 rows x 1088 B).
//  Second V2 cost: every boundary (stream-K partial) tile ran __threadfence + __syncthreads mid-stream, which drains vmcnt
//  (gfx9 has one in-order vmcnt for loads and stores): a full pipeline drain (~1 latency) per WG in the middle of ~16-19
//  stages (~5-8 %). Third: partition L = ceil(T/G) idles CUs (N=5120, K=6144: 19 x 102 WGs, 2 CUs idle).
//  V3 (GGML_HIP_Q8_MF=3: int8 v_mfma_i32_16x16x16i8, same fragments as MF=1; =4: f16 v_mfma_f32_16x16x16f16 with the
//  in-register magic-number dequant, f32 accumulation over all K - 16x16x16 instead of MF=2's 32x32x8 because at M <= 16
//  half of a 32-wide MFMA is padding: half the MFMA cycles per byte, no cross-wave K-half reduction, no LDS scratch):
//  * TWO 4-wave WGs per CU (__launch_bounds__(256, 2): <= 256 VGPR+AGPR per wave; LDS per WG = ONE stage buffer, 23 / 26
//    KB, so 2 x <= 64 KB): the two WGs run their barriers independently, one computes / syncs while the other streams.
//  * THREE register stages per WG (prefetch distance 3): at the commit of stage u the WG still has u+1, u+2 fully in
//    flight -> >= 2 stages x 17.4 KB x 2 WGs = 70 KB in flight per CU at the minimum, up to 104 KB (2-3x Little's 36 KB,
//    the wvsk operating point). Per wave 21 x dwordx4 outstanding (vmcnt cap 63). Single LDS buffer: 2 LDS-only barriers
//    per stage (after the commit; after the compute), neither waits on vmcnt.
//  * stream-K with a balanced split: WG g streams stages [floor(gT/G), floor((g+1)T/G)) (+-1 stage between WGs, owner of
//    stage u = floor(((u+1)G - 1)/T)); G = 2 x #CU (all 208 WG slots, each CU gets 2).
//  * boundary tiles: the first partial tile's accumulator is HELD in 4 VGPRs and written together with the last one AFTER
//    the stream (the only fence/syncthreads of the kernel run with nothing useful in flight) -> no mid-stream drain.
//  * rows >= N and stages past the WG's range: full offset in voffset (soffset 0), so the raw-buffer range check returns 0
//    with no memory traffic (no row clamp multiply, no clamped re-reads of the last stage at the tail).
//  * activation chunks whose columns are all >= M are pointed out of range too: activation L2 traffic scales with M
//    (MF=3 26 % / MF=4 47 % of the weight bytes at M = 16, 1/16 of that at M = 1), which is what routes n 1..8 here.
//  * weight loads default to NOT slc: a 272 B row segment of a stage shares its first / last 128 B L2 line with the
//    neighbouring k-stage, read one stage (~3 us) later; with slc that line may be evicted and refetched (up to ~23-47 %
//    HBM overfetch, offline line accounting); GGML_HIP_Q8_MF_SLC=1 restores slc for an A/B.
//  MFMA load per CU per 2 stages (one per WG): 2 x 4 waves x 16 MFMA x 32 clk on 4 SIMDs = 1024 clk per 34.8 KB -> cap
//  ~58 GB/s/CU (5x the HBM share); LDS ~3 B per weight byte (cap ~40 GB/s/CU at 128 B/clk).
#include "mmq-q8-mf.cuh"
#include "mmq-q8-m1.cuh"
#include "mmq-q8-w8.cuh"
#include "i8gemm-asm-gfx90a.cuh"
#include "ak-tf2.cuh"

#include "quantize.cuh"
#include "mmq.cuh"
#include "convert.cuh"
#include <atomic>
#include <climits>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <cstring>
#include <vector>

#define Q8MF_MAXM    16
#define Q8MF5_KC     16                          // V4: Q8_0 blocks per LDS activation chunk (512 k)
#define Q8MF_RT      64                          // weight rows per tile
#define Q8MF_KS      8                           // Q8_0 blocks per stage (256 k)
#define Q8MF_ROWB    (Q8MF_KS * 34)              // 272 B: one row of a stage = 17 aligned dwordx4
#define Q8MF_WSTAGE  (Q8MF_RT * Q8MF_ROWB)       // 17408 B of weights per stage
#define Q8MF_NCHUNK  (Q8MF_WSTAGE / 16)          // 1088 dwordx4 chunks
#define Q8MF_NT      256                         // threads per WG (4 waves)
#define Q8MF_NLD     5                           // ceil(1088 / 256) weight loads per thread per stage
#define Q8MF_A1      (Q8MF_KS * 512 + Q8MF_KS * 64)   // MF=1 activation stage: [8][4 g][16 col][8 B] int8 + [8][16] f32
#define Q8MF_A2      (Q8MF_KS * 1024)                 // MF=2 activation stage: [8][2 h][16 col][16] f16

static int q8mf_env_int(const char * name, int def) {
    const char * v = getenv(name);
    return (v && *v) ? atoi(v) : def;
}

struct q8mf_cfg {
    int variant; bool det; bool poison; bool tamper; int mmin; int mmax; int wg; int slc; int repack; int64_t min_bytes;
    int64_t rows_exact; int64_t rows_exact_min_k;   // AK-BW-27B-ATTN-KV-CONCAT arm (a)
};

static const q8mf_cfg & q8mf_get_cfg() {
    static const q8mf_cfg cfg = [] {
        q8mf_cfg c;
#if defined(GGML_USE_HIP)
        c.variant = ggml_c27r6_default_hip_q8_mf(getenv("GGML_HIP_Q8_MF"), true);
#else
        c.variant = ggml_c27r6_default_hip_q8_mf(getenv("GGML_HIP_Q8_MF"), false);
#endif
        // C26-SPLITK-DETERMINISTIC-PLAN-1 (#37b): default-ON agent-scope deterministic ticket barrier
        // for q8mf2/q8mf3/q8mf6/q8pc split-K reductions (GGML_HIP_Q8_MF_DET=0 restores legacy atomic fallback).
        c.det     = ggml_c27r6_default_hip_q8_mf_det(getenv("GGML_HIP_Q8_MF_DET"));
        c.poison  = q8mf_env_int("GGML_HIP_Q8_MF_POISON", 0) != 0;
        c.tamper  = q8mf_env_int("GGML_HIP_Q8_MF_TAMPER", 0) != 0;
        c.slc     = q8mf_env_int("GGML_HIP_Q8_MF_SLC", 0) != 0 ? 1 : 0;
        c.mmin    = std::max(1, q8mf_env_int("GGML_HIP_Q8_MF_MIN", c.variant == 5 ? 1 : 9));
        c.mmax    = std::min(Q8MF_MAXM, q8mf_env_int("GGML_HIP_Q8_MF_MAX", 16));
        c.wg      = std::max(0, q8mf_env_int("GGML_HIP_Q8_MF_WG", 0));
        // DTREE-0-Q8MF-HBM-CEILING: 1 = stage-contiguous repacked weight copy cached per (data, N, K) (perf), 2 = repack on
        // every call (correctness: test buffers reuse addresses). V3 only.
        c.repack  = std::max(0, std::min(2, q8mf_env_int("GGML_HIP_Q8_MF_REPACK", 0)));
        const char * mb = getenv("GGML_HIP_Q8_MF_MIN_BYTES");
        c.min_bytes = (mb && *mb) ? std::max(0ll, atoll(mb)) : (c.variant == 5 ? 0ll : (6ll << 20));
        // AK-BW-27B-ATTN-KV-CONCAT arm (a): GGML_HIP_Q8_MF_KV_ROWS=R (default 0 = off) lets Q8_0 weights with EXACTLY R rows
        // and K >= GGML_HIP_Q8_MF_KV_MIN_K (default 4096) bypass the MIN_BYTES floor. Targets the 27B full-attention K/V
        // projections (1024 x 5120 Q8_0, 5.6 MB < 6 MiB) without routing tiny tensors (ssm_alpha/beta) the way MIN_BYTES=0 does.
        c.rows_exact       = std::max(0, q8mf_env_int("GGML_HIP_Q8_MF_KV_ROWS", 0));
        c.rows_exact_min_k = std::max(1, q8mf_env_int("GGML_HIP_Q8_MF_KV_MIN_K", 4096));
        return c;
    }();
    return cfg;
}

static const char q8mf_kv_rows_marker[] __attribute__((used)) =
    "ggml-cuda: Q8_0 MF exact-row-count MIN_BYTES bypass (GGML_HIP_Q8_MF_KV_ROWS)";

static const char q8mf_det_build_marker[] __attribute__((used)) =
    "ggml-cuda: Q8_0 MF agent-scope deterministic ticket barrier (GGML_HIP_Q8_MF_DET)";

static uint32_t * q8mf_get_tickets(int device, size_t n_tiles, cudaStream_t stream) {
    static uint32_t * buf[GGML_CUDA_MAX_DEVICES] = {nullptr};
    static size_t     cap[GGML_CUDA_MAX_DEVICES] = {0};
    if (n_tiles > cap[device]) {
        const size_t prev_cap = cap[device];
        if (buf[device]) {
            CUDA_CHECK(cudaFree(buf[device]));
            buf[device] = nullptr;
            cap[device] = 0;
        }
        const size_t new_cap = std::max(n_tiles, prev_cap ? prev_cap * 2 : (size_t) 8192);
        CUDA_CHECK(cudaMalloc(&buf[device], new_cap * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemsetAsync(buf[device], 0, new_cap * sizeof(uint32_t), stream));
        cap[device] = new_cap;
    }
    return buf[device];
}

// size gate shared by the MF route and the in-place repack (they must agree, or a packed weight takes the natural path)
static bool q8mf_size_ok(const ggml_tensor * w, const int64_t nbytes) {
    const q8mf_cfg & cfg = q8mf_get_cfg();
    if (nbytes >= (int64_t) INT32_MAX - 4096) {
        return false;
    }
    if (nbytes > cfg.min_bytes) {
        return true;
    }
    if (cfg.rows_exact > 0 && w->ne[1] == cfg.rows_exact && w->ne[0] >= cfg.rows_exact_min_k) {
        static std::atomic<int> n_hit{0};
        if (n_hit.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8_mf: KV_ROWS bypass engaged (GGML_HIP_Q8_MF_KV_ROWS=%lld, %s %lldx%lld, %lld B <= MIN_BYTES)\n",
                (long long) cfg.rows_exact, w->name, (long long) w->ne[0], (long long) w->ne[1], (long long) nbytes);
        }
        return true;
    }
    return false;
}

bool ggml_cuda_q8_mf_eligible(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
#if defined(GGML_USE_HIP)
    const q8mf_cfg & cfg = q8mf_get_cfg();
    if (cfg.variant == 0 || !GGML_CUDA_CC_IS_CDNA2(cc)) {
        return false;
    }
    const int64_t nbytes = (int64_t) ggml_nbytes(src0);
    if (cfg.variant == 5) {   // V4 mmvq-multicol: any M in [mmin..mmax] <= 16, K % 512 == 0
        return src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            src1->ne[1] >= cfg.mmin && src1->ne[1] <= cfg.mmax &&
            src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
            ggml_is_contiguous(src0) && src0->ne[0] % (32 * Q8MF5_KC) == 0 &&
            src1->nb[0] == sizeof(float) && src1->nb[1] % sizeof(float) == 0 &&
            dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0 &&
            q8mf_size_ok(src0, nbytes);
    }
    return src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] >= cfg.mmin && src1->ne[1] <= cfg.mmax &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src0) &&
        src0->ne[0] % 256 == 0 &&                         // whole stages; row stride 34 * K/32 is then a multiple of 16
        ((uintptr_t) src0->data) % 16 == 0 &&             // dwordx4 weight chunks
        src1->nb[0] == sizeof(float) && src1->nb[1] % sizeof(float) == 0 &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0 &&
        q8mf_size_ok(src0, nbytes);
#else
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(cc);
    return false;
#endif
}

// zero the per-tile stream-K counters (grid-stride over the whole pre-pass grid)
static __device__ __forceinline__ void q8mf_zero_counters(int * __restrict__ cnt, const int ncnt) {
    const int nthr = gridDim.x * gridDim.y * blockDim.x;
    for (int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x; i < ncnt; i += nthr) {
        cnt[i] = 0;
    }
}

// MF=1 pre-pass. y: [M][K] f32 (row stride s1 floats) -> stage-major act: stage s at s * Q8MF_A1:
//   [8 blk][4 g][16 col][8 B] int8 (qs bytes 8g..8g+7 of the block) then [8 blk][16 col] f32 scale. Columns >= M are zero.
// One 32-thread group per (block, column).
// AK-RF-27B-TAIL-FUSE-2 G2: with yg != nullptr the activation is the SwiGLU silu(y) * yg (row stride gs1), computed with
// unary_gated_op_kernel<op_silu>'s expression, so the quantized act is bit-identical to quantizing the GLU node's output.
static __global__ void q8mf_pre_i8(const float * __restrict__ y, const int64_t s1, const int nblk, const int M,
                                   char * __restrict__ act, int * __restrict__ cnt, const int ncnt,
                                   float * __restrict__ z = nullptr, const int64_t zs1 = 0, const int zN = 0,
                                   const float * __restrict__ yg = nullptr, const int64_t gs1 = 0) {
    q8mf_zero_counters(cnt, ncnt);
    if (z != nullptr) {   // V5: zero dst [M][zN] (row stride zs1) for the atomic partial-tile adds
        const int nthr = gridDim.x * gridDim.y * blockDim.x;
        const int gtid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
        if (zs1 == zN && (zN & 3) == 0 && (((uintptr_t) z) & 15) == 0) {
            float4 * z4 = (float4 *) z;
            const int64_t n4 = ((int64_t) M * zN) >> 2;
            const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t i = gtid; i < n4; i += nthr) {
                z4[i] = zero4;
            }
        } else {
            const int64_t ne = (int64_t) M * zN;
            for (int64_t i = gtid; i < ne; i += nthr) {
                z[(i / zN) * zs1 + i % zN] = 0.0f;
            }
        }
    }
    const int c   = blockIdx.y;
    const int blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int i   = threadIdx.x % 32;
    if (blk >= nblk) {
        return;
    }
    float x = 0.0f;
    if (c < M) {
        const float yv = y[c * s1 + (int64_t) blk * 32 + i];
        x = yg == nullptr ? yv : (yv / (1.0f + expf(-yv))) * yg[c * gs1 + (int64_t) blk * 32 + i];
    }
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
    const float d = amax / 127.0f;
    const int   q = !(d > 0.0f) ? 0 : (int) roundf(x / d);
    const int   tile = c >> 4;
    const int   ct   = c & 15;
    const int   S    = nblk / Q8MF_KS;
    char * st = act + ((int64_t) tile * S + (blk / Q8MF_KS)) * Q8MF_A1;
    const int b = blk % Q8MF_KS;
    st[b * 512 + ((i / 8) * 16 + ct) * 8 + (i % 8)] = (char) q;
    if (i == 0) {
        ((float *) (st + Q8MF_KS * 512))[b * 16 + ct] = d;
    }
}

// MF=2 pre-pass. y -> act [nblk][2 h][16 col][16 k] f16 (k = 32 blk + 16 h + e). Columns >= M are zero.
static __global__ void q8mf_pre_f16(const float * __restrict__ y, const int64_t s1, const int nblk, const int M,
                                    char * __restrict__ act, int * __restrict__ cnt, const int ncnt) {
    q8mf_zero_counters(cnt, ncnt);
    const int c   = blockIdx.y;
    const int blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int i   = threadIdx.x % 32;
    if (blk >= nblk) {
        return;
    }
    const float x = c < M ? y[c * s1 + (int64_t) blk * 32 + i] : 0.0f;
    ((__half *) act)[(((int64_t) blk * 2 + i / 16) * 16 + c) * 16 + (i % 16)] = __float2half(x);
}

// MF=4 (V3) pre-pass. y -> act [nblk][4 g][16 col][8 k] f16 (k = 32 blk + 8 g + e): lane (col, g) of the 16x16x16 MFMA A
// fragment reads its 8 values of a block as one 16 B ds_read. Columns >= M are zero.
static __global__ void q8mf_pre_f16x16(const float * __restrict__ y, const int64_t s1, const int nblk, const int M,
                                       char * __restrict__ act, int * __restrict__ cnt, const int ncnt) {
    q8mf_zero_counters(cnt, ncnt);
    const int c   = blockIdx.y;
    const int blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int i   = threadIdx.x % 32;
    if (blk >= nblk) {
        return;
    }
    const float x = c < M ? y[c * s1 + (int64_t) blk * 32 + i] : 0.0f;
    ((__half *) act)[(((int64_t) blk * 4 + i / 8) * 16 + c) * 8 + (i % 8)] = __float2half(x);
}

#if defined(GGML_USE_HIP)
typedef int      q8mf_v4i  __attribute__((ext_vector_type(4)));
typedef float    q8mf_v16f __attribute__((ext_vector_type(16)));
typedef _Float16 q8mf_v4h  __attribute__((ext_vector_type(4)));
typedef _Float16 q8mf_v2h  __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ q8mf_v4i q8mf_make_rsrc(const void * base, uint32_t num_bytes) {
    union { q8mf_v4i v; struct { const void * p; uint32_t range; uint32_t cfg; } s; } u;
    u.s.p     = base;
    u.s.range = num_bytes;
    u.s.cfg   = 0x00020000u;   // gfx9 raw buffer dword3, as mmq-q8-wvsk.cu / mmvq.cu / CK
    return u.v;
}

// aux: bit0 glc, bit1 slc (slc = nontemporal streaming). Out-of-range voffset (>= num_records) returns 0, no traffic.
__device__ q8mf_v4i q8mf_buf_x4(q8mf_v4i rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ int      q8mf_buf_x1(q8mf_v4i rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.i32");

// LDS-only WG barrier: __syncthreads() would also drain vmcnt, i.e. wait for the prefetched stages' loads
#define Q8MF_LDS_BARRIER() asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")

// per-thread stage registers: 5 weight chunks + 2 activation chunks
struct q8mf_regs {
    q8mf_v4i w[Q8MF_NLD];
    q8mf_v4i a[2];
};

// weight chunk q (0..1087) of a stage = row q/17, byte 16*(q%17) of that row's 272 B segment
struct q8mf_geom {
    int r[Q8MF_NLD];     // row within the tile
    int c16[Q8MF_NLD];   // byte offset within the row segment
};

// issue the global loads of stage u (clamped by the caller to a real stage): weight rows clamp to N-1, the 5th chunk of
// waves 1..3 (q >= 1088) and activation chunks past the stage are pointed out of range (load 0, no memory traffic).
template <int ASTAGE>
static __device__ __forceinline__ void q8mf_issue(q8mf_regs & R, const q8mf_geom & G, const int u, const int S,
                                                  const q8mf_v4i wrsrc, const q8mf_v4i arsrc, const int nb01, const int N,
                                                  const uint32_t wbytes, const uint32_t abytes, const int tid) {
    const int tile = u / S;
    const int ks   = u - tile * S;
    const int soff = tile * Q8MF_RT * nb01 + ks * Q8MF_ROWB;   // uniform (SGPR)
    const int rlim = N - 1 - tile * Q8MF_RT;
#pragma unroll
    for (int i = 0; i < Q8MF_NLD; ++i) {
        // soffset must stay uniform (a lane-dependent soffset makes the compiler emit a readfirstlane waterfall loop);
        // the invalid 5th chunk goes out of range through voffset alone (voffset >= num_records -> 0, no traffic)
        const int vo = (i < Q8MF_NLD - 1 || tid < Q8MF_NCHUNK - (Q8MF_NLD - 1) * Q8MF_NT) ?
            min(G.r[i], rlim) * nb01 + G.c16[i] : (int) wbytes;
        R.w[i] = q8mf_buf_x4(wrsrc, vo, soff, 2);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        R.a[i] = q8mf_buf_x4(arsrc, q * 16 < ASTAGE ? ks * ASTAGE + q * 16 : (int) abytes, 0, 0);
    }
}

// branch-free commit: chunks past the stage (5th weight chunk of waves 1..3, MF=1 activation chunk 2 of threads >= 32) are
// written to a per-lane dummy slot instead of being skipped: a divergent ds_write becomes an exec branch, which splits the
// block and makes the waitcnt pass drain the whole prefetch (vmcnt(0)) at the next stage commit.
template <int ASTAGE>
static __device__ __forceinline__ void q8mf_commit(const q8mf_regs & R, char * __restrict__ lds, char * __restrict__ dummy,
                                                   const int tid) {
#pragma unroll
    for (int i = 0; i < Q8MF_NLD; ++i) {
        const int q = tid + i * Q8MF_NT;
        char * dst = (i < Q8MF_NLD - 1 || q < Q8MF_NCHUNK) ? lds + q * 16 : dummy + (tid & 63) * 16;
        *(q8mf_v4i *) dst = R.w[i];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        char * dst = q * 16 < ASTAGE ? lds + Q8MF_WSTAGE + q * 16 : dummy + (tid & 63) * 16;
        *(q8mf_v4i *) dst = R.a[i];
    }
}

// MF=1: one stage, wave w = rows 16w..16w+15, all 8 blocks. lane l: weight row j = l%16, k group g = l/16.
static __device__ __forceinline__ void q8mf_compute_i8(const char * __restrict__ lds, const int w, const int lane,
                                                       float (&acc)[4]) {
    const int j = lane & 15;
    const int g = lane >> 4;
    const char * lw = lds + (16 * w + j) * Q8MF_ROWB;
    const char * la = lds + Q8MF_WSTAGE;
#pragma unroll
    for (int i = 0; i < Q8MF_KS; ++i) {
        int w0, w1;
        if (i % 2 == 0) {   // qs of an even block start at 2 mod 4: aligned 12 B window + funnel shift by 2 bytes
            const int * p = (const int *) (lw + 34 * i + 8 * g);
            const int d0 = p[0], d1 = p[1], d2 = p[2];
            w0 = (int) __builtin_amdgcn_alignbyte((uint32_t) d1, (uint32_t) d0, 2);
            w1 = (int) __builtin_amdgcn_alignbyte((uint32_t) d2, (uint32_t) d1, 2);
        } else {            // odd block: qs dword aligned
            const int * p = (const int *) (lw + 34 * i + 2 + 8 * g);
            w0 = p[0];
            w1 = p[1];
        }
        const float dw = __half2float(*(const __half *) (lw + 34 * i));
        const int2   a  = *(const int2 *) (la + i * 512 + lane * 8);
        const float4 da = *(const float4 *) (la + Q8MF_KS * 512 + i * 64 + g * 16);
        const q8mf_v4i z = {0, 0, 0, 0};
        q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
        s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
        acc[0] += (float) s[0] * (dw * da.x);
        acc[1] += (float) s[1] * (dw * da.y);
        acc[2] += (float) s[2] * (dw * da.z);
        acc[3] += (float) s[3] * (dw * da.w);
    }
}

// 4 int8 (one dword, k order = byte order) -> 4 f16 * d: (x ^ 0x80) | 0x6400 is the f16 1024 + (x + 128) exactly, so
// (h - 1152) is x exactly and the scale is applied after (a fused h*d - 1152*d would lose ~half an int step).
static __device__ __forceinline__ q8mf_v4h q8mf_dequant4(const int w, const q8mf_v2h d2) {
    const uint32_t u  = (uint32_t) w ^ 0x80808080u;
    const uint32_t lo = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);   // bytes {u0, 0x64, u1, 0x64}
    const uint32_t hi = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);   // bytes {u2, 0x64, u3, 0x64}
    const q8mf_v2h off = {(_Float16) 1152.0f, (_Float16) 1152.0f};
    const q8mf_v2h l = (__builtin_bit_cast(q8mf_v2h, lo) - off) * d2;
    const q8mf_v2h h = (__builtin_bit_cast(q8mf_v2h, hi) - off) * d2;
    return q8mf_v4h{l.x, l.y, h.x, h.y};
}

// MF=2: one stage, wave w = rows 32*(w&1).. +31, blocks 4*(w>>1).. +3. lane l: weight row j = l%32, k half h = l/32.
static __device__ __forceinline__ void q8mf_compute_f16(const char * __restrict__ lds, const int w, const int lane,
                                                        q8mf_v16f & acc) {
    const int j  = lane & 31;
    const int h  = lane >> 5;
    const int kg = w >> 1;
    const char * lw = lds + (32 * (w & 1) + j) * Q8MF_ROWB + kg * (4 * 34);
    const char * la = lds + Q8MF_WSTAGE + kg * (4 * 1024) + (h * 16 + (j & 15)) * 32;
    const bool  act_lane = j < 16;   // srcA rows 16..31 (activation columns 16..31) are zero padding
#pragma unroll
    for (int ii = 0; ii < 4; ++ii) {   // block 4*kg + ii: parity == parity of ii (4*kg is even)
        int wq[4];
        if (ii % 2 == 0) {
            const int * p = (const int *) (lw + 34 * ii + 16 * h);
            const int d0 = p[0], d1 = p[1], d2 = p[2], d3 = p[3], d4 = p[4];
            wq[0] = (int) __builtin_amdgcn_alignbyte((uint32_t) d1, (uint32_t) d0, 2);
            wq[1] = (int) __builtin_amdgcn_alignbyte((uint32_t) d2, (uint32_t) d1, 2);
            wq[2] = (int) __builtin_amdgcn_alignbyte((uint32_t) d3, (uint32_t) d2, 2);
            wq[3] = (int) __builtin_amdgcn_alignbyte((uint32_t) d4, (uint32_t) d3, 2);
        } else {
            const int * p = (const int *) (lw + 34 * ii + 2 + 16 * h);
            wq[0] = p[0]; wq[1] = p[1]; wq[2] = p[2]; wq[3] = p[3];
        }
        const _Float16 dw = *(const _Float16 *) (lw + 34 * ii);
        const q8mf_v2h d2 = {dw, dw};
        const q8mf_v4i z4 = {0, 0, 0, 0};
        const q8mf_v4i a01 = act_lane ? *(const q8mf_v4i *) (la + ii * 1024)      : z4;   // k 16h + 0..7
        const q8mf_v4i a23 = act_lane ? *(const q8mf_v4i *) (la + ii * 1024 + 16) : z4;   // k 16h + 8..15
        const q8mf_v4h A0 = __builtin_bit_cast(q8mf_v4h, int2{a01[0], a01[1]});
        const q8mf_v4h A1 = __builtin_bit_cast(q8mf_v4h, int2{a01[2], a01[3]});
        const q8mf_v4h A2 = __builtin_bit_cast(q8mf_v4h, int2{a23[0], a23[1]});
        const q8mf_v4h A3 = __builtin_bit_cast(q8mf_v4h, int2{a23[2], a23[3]});
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(A0, q8mf_dequant4(wq[0], d2), acc, 0, 0, 0);
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(A1, q8mf_dequant4(wq[1], d2), acc, 0, 0, 0);
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(A2, q8mf_dequant4(wq[2], d2), acc, 0, 0, 0);
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(A3, q8mf_dequant4(wq[3], d2), acc, 0, 0, 0);
    }
}

typedef float q8mf_v4f __attribute__((ext_vector_type(4)));

// MF=4 (V3): one stage, wave w = rows 16w..16w+15, all 8 blocks; lane l: weight row j = l%16, k group g = l/16 holding qs
// bytes 8g..8g+7 of each block (MF=1's weight fragment), dequantised to f16 (scale folded in), 2 x 16x16x16 f16 MFMA per
// block: srcA = activations (16 columns x 16 k), srcB = weights, D[col][row] as MF=1, f32 accumulation over all of K.
static __device__ __forceinline__ void q8mf_compute_f16x16(const char * __restrict__ lds, const int w, const int lane,
                                                           q8mf_v4f & acc) {
    const int j = lane & 15;
    const int g = lane >> 4;
    const char * lw = lds + (16 * w + j) * Q8MF_ROWB;
    const char * la = lds + Q8MF_WSTAGE;
#pragma unroll
    for (int i = 0; i < Q8MF_KS; ++i) {
        int w0, w1;
        if (i % 2 == 0) {
            const int * p = (const int *) (lw + 34 * i + 8 * g);
            const int d0 = p[0], d1 = p[1], d2 = p[2];
            w0 = (int) __builtin_amdgcn_alignbyte((uint32_t) d1, (uint32_t) d0, 2);
            w1 = (int) __builtin_amdgcn_alignbyte((uint32_t) d2, (uint32_t) d1, 2);
        } else {
            const int * p = (const int *) (lw + 34 * i + 2 + 8 * g);
            w0 = p[0];
            w1 = p[1];
        }
        const _Float16 dw = *(const _Float16 *) (lw + 34 * i);
        const q8mf_v2h d2 = {dw, dw};
        const q8mf_v4i a  = *(const q8mf_v4i *) (la + i * 1024 + lane * 16);   // [blk][g][col][8 f16], lane = 16 g + col
        const q8mf_v4h A0 = __builtin_bit_cast(q8mf_v4h, int2{a[0], a[1]});    // k 8g + 0..3
        const q8mf_v4h A1 = __builtin_bit_cast(q8mf_v4h, int2{a[2], a[3]});    // k 8g + 4..7
        acc = __builtin_amdgcn_mfma_f32_16x16x16f16(A0, q8mf_dequant4(w0, d2), acc, 0, 0, 0);
        acc = __builtin_amdgcn_mfma_f32_16x16x16f16(A1, q8mf_dequant4(w1, d2), acc, 0, 0, 0);
    }
}

// V3 stage registers / issue: full byte offset in voffset (soffset 0), so out-of-range lanes (rows >= N, the 5th weight
// chunk of waves 1..3, activation chunks of columns >= M, stages past the WG's range) read 0 with no memory traffic.
template <int AUX>
static __device__ __forceinline__ void q8mf3_issue(q8mf_regs & R, const uint32_t (&vb)[Q8MF_NLD], const uint32_t (&ab)[2],
                                                   const uint32_t sw, const uint32_t sa,
                                                   const q8mf_v4i wrsrc, const q8mf_v4i arsrc) {
#pragma unroll
    for (int i = 0; i < Q8MF_NLD; ++i) {
        R.w[i] = q8mf_buf_x4(wrsrc, (int) (sw + vb[i]), 0, AUX);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        R.a[i] = q8mf_buf_x4(arsrc, (int) (sa + ab[i]), 0, 0);
    }
}
#endif // defined(GGML_USE_HIP)

// grid = G persistent WGs, block = 256 (4 waves). WG g streams stages [g*L, min(g*L + L, T)) of the flattened
// (tile, stage) space (stage u -> tile u / S, k stage u % S).
template <int V>
static __global__ void __launch_bounds__(Q8MF_NT)
q8mf2_mul_mat(const char * __restrict__ W, const int nb01, const int N, const uint32_t wbytes,
              const char * __restrict__ act, const uint32_t abytes, const int S, const int T, const int L, const int M,
              float * __restrict__ out, const int64_t out_s1, float * __restrict__ part, int * __restrict__ cnt) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int ASTAGE = V == 1 ? Q8MF_A1 : Q8MF_A2;
    constexpr int BUF    = Q8MF_WSTAGE + ASTAGE;
    constexpr int SCR    = V == 1 ? 0 : 2 * 8 * 64 * 4;   // MF=2 K-half reduction scratch [rg][8 reg][64 lane] f32
    __shared__ __attribute__((aligned(16))) char lds[2 * BUF + SCR + 64 * 16];   // + per-lane dummy commit slot
    __shared__ int s_last;

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = g * L;
    const int u1   = min(u0 + L, T);
    if (u0 >= u1) {
        return;
    }

    q8mf_geom G;
#pragma unroll
    for (int i = 0; i < Q8MF_NLD; ++i) {
        const int q = min(tid + i * Q8MF_NT, Q8MF_NCHUNK - 1);
        G.r[i]   = q / 17;
        G.c16[i] = (q % 17) * 16;
    }
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(act, abytes);

    float     acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    q8mf_v16f acc2    = {};

    // flush the accumulator of the tile whose last stage in this WG's range is u
    auto flush = [&](const int u) {
        const int  t       = u / S;
        const int  ts      = t * S;
        const bool partial = ts < u0 || ts + S > u1;
        // owner lanes and their (column, row-in-tile) elements
        constexpr int NV = V == 1 ? 4 : 8;
        float v[NV];
        int   cols[NV], rl[NV];
        bool  owner;
        if constexpr (V == 1) {
            owner = true;
#pragma unroll
            for (int r = 0; r < 4; ++r) {   // D lane l reg r = D[col 4*(l/16) + r][row l%16]
                v[r] = acc1[r]; cols[r] = 4 * (lane >> 4) + r; rl[r] = 16 * w + (lane & 15);
            }
        } else {
            float * scr = (float *) (lds + 2 * BUF);
            const int rg = w & 1;
            if (w >= 2) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    scr[(rg * 8 + r) * 64 + lane] = acc2[r];
                }
            }
            Q8MF_LDS_BARRIER();
            owner = w < 2;
#pragma unroll
            for (int r = 0; r < 8; ++r) {   // D lane l reg r = D[col 8*(r/4) + 4*(l/32) + r%4][row l%32]; regs 8..15 = cols >= 16
                v[r]    = owner ? acc2[r] + scr[(rg * 8 + r) * 64 + lane] : 0.0f;
                cols[r] = 8 * (r >> 2) + 4 * (lane >> 5) + (r & 3);
                rl[r]   = 32 * rg + (lane & 31);
            }
        }
        if (!partial) {
            if (owner) {
#pragma unroll
                for (int e = 0; e < NV; ++e) {
                    const int row = t * Q8MF_RT + rl[e];
                    if (cols[e] < M && row < N) {
                        out[(int64_t) cols[e] * out_s1 + row] = v[e];
                    }
                }
            }
        } else {
            const int slot = ts < u0 ? 0 : 1;
            float * pp = part + ((int64_t) g * 2 + slot) * (Q8MF_MAXM * Q8MF_RT);
            if (owner) {
#pragma unroll
                for (int e = 0; e < NV; ++e) {
                    __hip_atomic_store(&pp[cols[e] * Q8MF_RT + rl[e]], v[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __syncthreads();
            const int g0 = ts / L;
            const int g1 = (ts + S - 1) / L;
            if (tid == 0) {
                const uint32_t prev = __hip_atomic_fetch_add(
                    (uint32_t *) (cnt + t), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                s_last = prev == (uint32_t) (g1 - g0);
            }
            __syncthreads();
            if (s_last) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                for (int e = tid; e < Q8MF_MAXM * Q8MF_RT; e += Q8MF_NT) {
                    const int col = e / Q8MF_RT;
                    const int r   = e % Q8MF_RT;
                    const int row = t * Q8MF_RT + r;
                    if (col < M && row < N) {
                        float s = 0.0f;
                        for (int gg = g0; gg <= g1; ++gg) {   // WG order: deterministic
                            const int sl = ts < gg * L ? 0 : 1;
                            s += __hip_atomic_load(part + ((int64_t) gg * 2 + sl) * (Q8MF_MAXM * Q8MF_RT) + e,
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                        out[(int64_t) col * out_s1 + row] = s;
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    __hip_atomic_store((uint32_t *) (cnt + t), 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
        if constexpr (V == 1) {
            acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;
        } else {
            acc2 = q8mf_v16f{};
        }
    };
    auto compute = [&](const char * buf) {
        if constexpr (V == 1) {
            q8mf_compute_i8(buf, w, lane, acc1);
        } else {
            q8mf_compute_f16(buf, w, lane, acc2);
        }
    };
    auto is_end = [&](const int u) { return u == u1 - 1 || (u + 1) % S == 0; };

    char * buf0  = lds;
    char * buf1  = lds + BUF;
    char * dummy = lds + 2 * BUF + SCR;
    q8mf_regs RA, RB;
    q8mf_issue<ASTAGE>(RA, G, u0, S, wrsrc, arsrc, nb01, N, wbytes, abytes, tid);
    q8mf_commit<ASTAGE>(RA, buf0, dummy, tid);
    // compiler barriers: RA's loads must be issued before RB's (vmcnt retires in issue order; the waitcnt pass then lets
    // RB stay in flight while RA is committed)
    asm volatile("" ::: "memory");
    q8mf_issue<ASTAGE>(RA, G, min(u0 + 1, u1 - 1), S, wrsrc, arsrc, nb01, N, wbytes, abytes, tid);
    asm volatile("" ::: "memory");
    q8mf_issue<ASTAGE>(RB, G, min(u0 + 2, u1 - 1), S, wrsrc, arsrc, nb01, N, wbytes, abytes, tid);
    Q8MF_LDS_BARRIER();
    // invariant at the top of an iteration: buf0 = stage u, RA = stage u+1, RB = stage u+2 (in flight, clamped).
    // ONE loop exit, at the bottom: a mid-body break makes the waitcnt pass lose the in-flight order across the back
    // edge and wait vmcnt(6..0) at the first commit (drains the 2-stage prefetch every other stage; ISA-verified). An odd
    // stage count runs one extra (clamped, harmless) commit/issue/barrier instead.
    int u = u0;
    do {
        compute(buf0);
        if (is_end(u)) {
            flush(u);
        }
        q8mf_commit<ASTAGE>(RA, buf1, dummy, tid);
        q8mf_issue<ASTAGE>(RA, G, min(u + 3, u1 - 1), S, wrsrc, arsrc, nb01, N, wbytes, abytes, tid);
        Q8MF_LDS_BARRIER();
        if (u + 1 < u1) {
            compute(buf1);
            if (is_end(u + 1)) {
                flush(u + 1);
            }
        }
        q8mf_commit<ASTAGE>(RB, buf0, dummy, tid);
        q8mf_issue<ASTAGE>(RB, G, min(u + 4, u1 - 1), S, wrsrc, arsrc, nb01, N, wbytes, abytes, tid);
        Q8MF_LDS_BARRIER();
        u += 2;
    } while (u < u1);
#else
    GGML_UNUSED(W); GGML_UNUSED(nb01); GGML_UNUSED(N); GGML_UNUSED(wbytes); GGML_UNUSED(act); GGML_UNUSED(abytes);
    GGML_UNUSED(S); GGML_UNUSED(T); GGML_UNUSED(L); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    GGML_UNUSED(part); GGML_UNUSED(cnt);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// V3: grid = G persistent WGs (2 per CU), block = 256 (4 waves). WG g streams stages [u0, u1) = [floor(gT/G),
// floor((g+1)T/G)) of the flattened (tile, stage) space; owner(u) = floor(((u+1)G - 1)/T). Three register stages in
// flight, one LDS stage buffer. V = 3 (int8) or 4 (f16); AUX = weight-load cache bits (0, or 2 = slc).
#define Q8MF3_P 3
static __device__ __forceinline__ int q8mf3_u0(const int g, const int T, const int G) {
    return (int) (((int64_t) g * T) / G);
}
static __device__ __forceinline__ int q8mf3_owner(const int u, const int T, const int G) {
    return (int) ((((int64_t) u + 1) * G - 1) / T);
}

template <int V, int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 2)
q8mf3_mul_mat(const char * __restrict__ W, const int nb01, const int kstride, const uint32_t tstride, const uint32_t wbytes,
              const char * __restrict__ act,
              const uint32_t abytes, const int S, const int T, const int G, const int M, const int N,
              float * __restrict__ out, const int64_t out_s1, float * __restrict__ part, int * __restrict__ cnt) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int ASTAGE = V == 3 ? Q8MF_A1 : Q8MF_A2;   // MF=3: MF=1's int8 + scale stage; MF=4: [8][4 g][16 col][8] f16
    __shared__ __attribute__((aligned(16))) char lds[Q8MF_WSTAGE + ASTAGE + 64 * 16];   // + per-lane dummy commit slot
    __shared__ int s_last[2];

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = q8mf3_u0(g, T, G);
    const int u1   = q8mf3_u0(g + 1, T, G);   // > u0 since G <= T

    constexpr uint32_t OOB = 0x80000000u;      // > any wbytes / abytes (< INT32_MAX - 4096); sum with a base stays < 2^32
    uint32_t vb[Q8MF_NLD];
#pragma unroll
    for (int i = 0; i < Q8MF_NLD; ++i) {
        const int q = tid + i * Q8MF_NT;
        vb[i] = q < Q8MF_NCHUNK ? (uint32_t) ((q / 17) * nb01 + (q % 17) * 16) : OOB;
    }
    uint32_t ab[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        bool ok;
        if constexpr (V == 3) {   // int8 part [8][4 g][16 col][8 B]: chunk = 2 columns; scales [8][16 col] f32: chunk = 4 columns
            ok = q < 256 ? 2 * (q % 8) < M : (q < 288 && 4 * ((q - 256) % 4) < M);
        } else {                  // [8][4 g][16 col][16 B]: chunk = 1 column
            ok = q < 512 && (q % 16) < M;
        }
        ab[i] = ok ? (uint32_t) (q * 16) : OOB;
    }
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(act, abytes);

    // issue pointer: stage ui = (it, iks); stages >= u1 go fully out of range
    int ui = u0, it = u0 / S, iks = u0 - (u0 / S) * S;
    auto issue_next = [&](q8mf_regs & R) {
        const bool live = ui < u1;
        const uint32_t sw = live ? (uint32_t) it * tstride + (uint32_t) (iks * kstride) : wbytes;
        const uint32_t sa = live ? (uint32_t) (iks * ASTAGE) : abytes;
        q8mf3_issue<AUX>(R, vb, ab, sw, sa, wrsrc, arsrc);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++it;
        }
    };

    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // MF=3
    q8mf_v4f acc4 = {0.0f, 0.0f, 0.0f, 0.0f};    // MF=4
    float pacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};    // held first partial tile (slot 0)
    bool  have_p  = false;                       // uniform
    const int rl  = 16 * w + (lane & 15);        // D lane l reg r = D[col 4*(l/16) + r][row-in-tile l%16]
    const int c0  = 4 * (lane >> 4);

    // compute pointer: stage uc = (ct, cks)
    int ct = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_stage = [&](const int uc) {   // tile flush when uc is the tile's last stage in this WG's range
        if (cks == S - 1 || uc == u1 - 1) {
            float v[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = V == 3 ? acc1[r] : acc4[r];
            }
            const int  ts      = ct * S;
            const bool partial = ts < u0 || ts + S > u1;
            if (!partial) {
                const int row = ct * Q8MF_RT + rl;
                if (row < N) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (c0 + r < M) {
                            out[(int64_t) (c0 + r) * out_s1 + row] = v[r];
                        }
                    }
                }
            } else if (uc != u1 - 1) {   // first partial tile (starts before u0, ends inside the range): hold to the end
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pacc[r] = v[r];
                }
                have_p = true;
            }
            if (uc != u1 - 1) {   // the last tile's accumulator stays live for the epilogue
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    acc1[r] = 0.0f;
                    acc4[r] = 0.0f;
                }
            }
        }
        if (++cks == S) {
            cks = 0;
            ++ct;
        }
    };

    char * dummy = lds + Q8MF_WSTAGE + ASTAGE;
    q8mf_regs R[Q8MF3_P];
#pragma unroll
    for (int j = 0; j < Q8MF3_P; ++j) {
        issue_next(R[j]);
        asm volatile("" ::: "memory");   // keep R[0], R[1], R[2] in issue order (vmcnt retires in order)
    }
    // invariant at the top of step j of an iteration: R[j] holds stage u + j, R[j+1..] the next ones (in flight).
    // ONE loop exit at the bottom (a mid-body exit makes the waitcnt pass drain the prefetch, see V2); a stage count that
    // is not a multiple of 3 runs up to 2 extra (out-of-range, zero-traffic) commit / issue / barrier steps.
    int u = u0;
    do {
#pragma unroll
        for (int j = 0; j < Q8MF3_P; ++j) {
            q8mf_commit<ASTAGE>(R[j], lds, dummy, tid);
            issue_next(R[j]);
            Q8MF_LDS_BARRIER();
            if (u + j < u1) {
                if constexpr (V == 3) {
                    q8mf_compute_i8(lds, w, lane, acc1);
                } else {
                    q8mf_compute_f16x16(lds, w, lane, acc4);
                }
                end_of_stage(u + j);
            }
            Q8MF_LDS_BARRIER();   // every wave is done reading the buffer before the next commit overwrites it
        }
        u += Q8MF3_P;
    } while (u < u1);

    // epilogue: <= 2 partial tiles. A = held first partial (slot 0, tile u0 / S); B = last tile if partial.
    const int  tA  = u0 / S;
    const int  tB  = (u1 - 1) / S;
    const bool pB  = tB * S < u0 || tB * S + S > u1;
    const int  sB  = tB * S < u0 ? 0 : 1;
    if (!have_p && !pB) {
        return;
    }
    float * pg = part + (int64_t) g * 2 * (Q8MF_MAXM * Q8MF_RT);
    if (have_p) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            __hip_atomic_store(&pg[(c0 + r) * Q8MF_RT + rl], pacc[r], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    if (pB) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            __hip_atomic_store(&pg[sB * (Q8MF_MAXM * Q8MF_RT) + (c0 + r) * Q8MF_RT + rl],
                               V == 3 ? acc1[r] : acc4[r], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0) {
        s_last[0] = 0;
        s_last[1] = 0;
        if (have_p) {
            const int ts = tA * S;
            const uint32_t prev = __hip_atomic_fetch_add(
                (uint32_t *) (cnt + tA), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_last[0] = prev == (uint32_t) (q8mf3_owner(ts + S - 1, T, G) - q8mf3_owner(ts, T, G));
        }
        if (pB) {
            const int ts = tB * S;
            const uint32_t prev = __hip_atomic_fetch_add(
                (uint32_t *) (cnt + tB), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_last[1] = prev == (uint32_t) (q8mf3_owner(ts + S - 1, T, G) - q8mf3_owner(ts, T, G));
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (!s_last[k]) {
            continue;
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int t  = k == 0 ? tA : tB;
        const int ts = t * S;
        const int g0 = q8mf3_owner(ts, T, G);
        const int g1 = q8mf3_owner(ts + S - 1, T, G);
        for (int e = tid; e < Q8MF_MAXM * Q8MF_RT; e += Q8MF_NT) {
            const int col = e / Q8MF_RT;
            const int r   = e % Q8MF_RT;
            const int row = t * Q8MF_RT + r;
            if (col < M && row < N) {
                float s = 0.0f;
                for (int gg = g0; gg <= g1; ++gg) {   // WG order: deterministic
                    const int sl = ts < q8mf3_u0(gg, T, G) ? 0 : 1;
                    s += __hip_atomic_load(part + ((int64_t) gg * 2 + sl) * (Q8MF_MAXM * Q8MF_RT) + e,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                out[(int64_t) col * out_s1 + row] = s;
            }
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store((uint32_t *) (cnt + t), 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(nb01); GGML_UNUSED(wbytes); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S);
    GGML_UNUSED(T); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    GGML_UNUSED(part); GGML_UNUSED(cnt);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}


// ---------------------------------------------------------------------------------------------------------------------
// DTREE-0-Q8MF-V4 (GGML_HIP_Q8_MF=5) "V4 mmvq-multicol": MMVQ that serves up to 16 columns.
//   Keeps MMVQ's Q8_0 weight access (4 lanes per 34-B block, 2 ints/lane via get_int_b2, one wave = 16 contiguous
//   blocks of a row) and its occupancy (small register file: RPW x NC <= 32 f32 accumulators). Activations are
//   quantised ONCE per call to q8_1 (quantize_row_q8_1_cuda, the MMVQ path) and the NC columns' q8_1 tile for the
//   current 512-k chunk is staged in LDS (NC*16*36 B <= 9.2 KB) and shared by the 4 waves of the WG. int8 math via
//   ggml_cuda_dp4a (v_dot4_i32_i8 on gfx90a). WG = 4 waves, each wave owns RPW rows; grid = ceil(N / (4*RPW)).
//   NC buckets: 1, 2, 4, 8, 16 (M padded up to the bucket; padded columns are zero and never written).
// ---------------------------------------------------------------------------------------------------------------------
static const char q8mf5_build_marker[] __attribute__((used)) = "ggml-cuda: V4 mmvq-multicol Q8_0 small-M kernel (GGML_HIP_Q8_MF=5)";

template <int NC, int RPW>
static __global__ void __launch_bounds__(256, 2)
q8mf5_mul_mat(const char * __restrict__ W, const int nb01, const int N, const block_q8_1 * __restrict__ Y,
              const int s11, const int nchunk, const int M, float * __restrict__ dst, const int64_t dst_s1) {
    __shared__ __align__(16) int   s_q[NC * Q8MF5_KC * 8];
    __shared__               float s_d[NC * Q8MF5_KC];
    const int tid  = threadIdx.x;
    const int wave = tid / 64;
    const int lane = tid % 64;
    const int b    = lane / 4;       // block within the chunk
    const int i    = lane % 4;       // int pair within the block
    const int row0 = (blockIdx.x * 4 + wave) * RPW;

    const block_q8_0 * wr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        wr[r] = (const block_q8_0 *) (W + (int64_t) min(row0 + r, N - 1) * nb01);
    }
    float acc[RPW][NC];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    for (int ch = 0; ch < nchunk; ++ch) {
        const int kb = ch * Q8MF5_KC + b;
        // issue the weight loads first so they overlap the LDS fill + barrier
        int   w0[RPW], w1[RPW];
        float dw[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const block_q8_0 * bw = wr[r] + kb;
            w0[r] = get_int_b2(bw->qs, 2 * i + 0);
            w1[r] = get_int_b2(bw->qs, 2 * i + 1);
            dw[r] = __half2float(bw->d);
        }
        __syncthreads();
        for (int e = tid; e < NC * Q8MF5_KC * 8; e += 256) {
            const int c = e / (Q8MF5_KC * 8);
            const int k = (e / 8) % Q8MF5_KC;
            const int j = e % 8;
            s_q[e] = c < M ? ((const int *) Y[(int64_t) c * s11 + ch * Q8MF5_KC + k].qs)[j] : 0;
        }
        for (int e = tid; e < NC * Q8MF5_KC; e += 256) {
            const int c = e / Q8MF5_KC;
            s_d[e] = c < M ? __low2float(Y[(int64_t) c * s11 + ch * Q8MF5_KC + e % Q8MF5_KC].ds) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int2  a  = *(const int2 *) &s_q[(c * Q8MF5_KC + b) * 8 + 2 * i];
            const float da = s_d[c * Q8MF5_KC + b];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int sumi = ggml_cuda_dp4a(w1[r], a.y, ggml_cuda_dp4a(w0[r], a.x, 0));
                acc[r][c] += dw[r] * da * (float) sumi;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = (r == 0 && c == 0) ? warp_reduce_sum<64, true>(acc[r][c]) : warp_reduce_sum<64>(acc[r][c]);
            if (lane == ((r * NC + c) & 63) && c < M && row0 + r < N) {
                dst[(int64_t) c * dst_s1 + row0 + r] = v;
            }
        }
    }
}

static void ggml_cuda_mul_mat_q8_mf5(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    {
        static std::atomic<int64_t> n_calls{0};
        if (n_calls.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8_mf: V4 mmvq-multicol small-M Q8_0 path ran (call 1, GGML_HIP_Q8_MF=5, %s)\n",
                q8mf5_build_marker);
        }
    }
    cudaStream_t stream = ctx.stream();
    const int64_t ne10 = src1->ne[0];
    const int     M    = (int) src1->ne[1];
    const int     N    = (int) src0->ne[1];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> q(ctx.pool(), (size_t) M * ne10_padded * sizeof(block_q8_1) / QK8_1);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    quantize_row_q8_1_cuda((const float *) src1->data, nullptr, q.get(), src0->type, ne10, s11, s11 * M, s11 * M,
        ne10_padded, M, 1, 1, stream);
    const block_q8_1 * Y = (const block_q8_1 *) q.get();
    const int ys     = (int) (ne10_padded / QK8_1);
    const int nchunk = (int) (ne10 / (32 * Q8MF5_KC));
    const int nb01   = (int) src0->nb[1];
    const int64_t dst_s1 = dst->nb[1] / sizeof(float);
    const char * W = (const char *) src0->data;
    float * d = (float *) dst->data;
#define Q8MF5_LAUNCH(NC, RPW) \
    q8mf5_mul_mat<NC, RPW><<<(N + 4 * RPW - 1) / (4 * RPW), 256, 0, stream>>>(W, nb01, N, Y, ys, nchunk, M, d, dst_s1)
    if (M <= 1) {        Q8MF5_LAUNCH(1, 4);
    } else if (M <= 2) { Q8MF5_LAUNCH(2, 4);
    } else if (M <= 4) { Q8MF5_LAUNCH(4, 4);
    } else if (M <= 8) { Q8MF5_LAUNCH(8, 4);
    } else {             Q8MF5_LAUNCH(16, 2);
    }
#undef Q8MF5_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}

// DTREE-0-Q8MF-HBM-CEILING: stage-contiguous repack. Natural layout: a stage = 64 rows x 272 B segments at row stride nb01
// (64 scattered 272 B pieces, each straddling 3-4 128 B lines shared with the neighbouring k-stages). Packed layout:
// [tile][k-stage][64 rows][272 B] -> each stage is ONE contiguous, 128 B aligned 17408 B block and a WG's stream-K range
// is one contiguous byte range. Block bytes are unchanged (pure permutation; rows >= N are zero), so the compute path is
// identical. Grid-stride over 16 B chunks.
static __global__ void q8mf_repack_stage(const char * __restrict__ W, const int64_t nb01, const int N, const int S,
                                         const int64_t nchunk, char * __restrict__ P) {
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < nchunk; q += (int64_t) gridDim.x * blockDim.x) {
        const int64_t st  = q / Q8MF_NCHUNK;         // packed stage index = tile * S + ks
        const int     c   = (int) (q % Q8MF_NCHUNK);
        const int64_t t   = st / S;
        const int     ks  = (int) (st % S);
        const int     row = (int) (t * Q8MF_RT) + c / 17;
        int4 v = make_int4(0, 0, 0, 0);
        if (row < N) {
            v = *(const int4 *) (W + row * nb01 + (int64_t) ks * Q8MF_ROWB + (c % 17) * 16);
        }
        *(int4 *) (P + q * 16) = v;
    }
}

struct q8mf_pack_key {
    const void * data; int64_t n; int64_t k; int dev;
    bool operator<(const q8mf_pack_key & o) const {
        return std::tie(data, n, k, dev) < std::tie(o.data, o.n, o.k, o.dev);
    }
};

// returns the packed copy (cached for repack == 1, a pool buffer refreshed every call for repack == 2)
static const char * q8mf_get_packed(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, int repack,
                                    ggml_cuda_pool_alloc<char> & tmp, size_t & pbytes) {
    static std::map<q8mf_pack_key, char *> cache;
    static std::mutex mu;
    const int     N       = (int) src0->ne[1];
    const int     S       = (int) (src0->ne[0] / 256);
    const int64_t n_tiles = (N + Q8MF_RT - 1) / Q8MF_RT;
    pbytes = (size_t) n_tiles * S * Q8MF_WSTAGE;
    const int64_t nchunk = (int64_t) pbytes / 16;
    cudaStream_t stream = ctx.stream();
    auto launch = [&](char * P) {
        const int grid = (int) std::min<int64_t>((nchunk + 255) / 256, 65535);
        q8mf_repack_stage<<<grid, 256, 0, stream>>>((const char *) src0->data, (int64_t) src0->nb[1], N, S, nchunk, P);
        CUDA_CHECK(cudaGetLastError());
    };
    if (repack == 2) {
        char * P = tmp.alloc(ctx.pool(), pbytes);
        launch(P);
        return P;
    }
    std::lock_guard<std::mutex> lk(mu);
    const q8mf_pack_key key{src0->data, src0->ne[1], src0->ne[0], ctx.device};
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    char * P = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &P, pbytes));   // experiment: never freed (one copy per weight; op-perf / A/B only)
    launch(P);
    cache.emplace(key, P);
    return P;
}

// ---------------------------------------------------------------------------------------------------------------------
// DTREE-0-Q8MF-REPACK-INPLACE (GGML_HIP_Q8_MF_INPLACE=1|2, needs GGML_HIP_Q8_MF=3|4): the HBM-CEILING stage-contiguous
// layout applied IN PLACE once, when a weight's upload completes. No cached copy, no persistent extra VRAM.
//   Packed layout [tile][k-stage][64 rows][272 B] is a permutation INSIDE each 64-row tile: a tile is 64*nb01 contiguous
//   bytes in both layouts (nb01 = S*272), so with N % 64 == 0 the packed tensor has exactly ggml_nbytes bytes.
//   Upload: after the write that completes the tensor (offset + size == nbytes; the llama loader writes chunks in order)
//   the tiles are permuted on device, batch by batch, through a transient <= 16 MiB cudaMalloc scratch that is freed
//   before returning (not the pool, which would keep it).
//   Consumers: MUL_MAT src0 at n <= 16 -> V3 reads the packed layout directly (n1 included, overriding MF_MIN);
//   every other consumer (MMQ prefill n > 16, MMVQ / fusions, get_rows, cpy, ...) gets a transient natural copy in a
//   pool buffer (ggml_cuda_q8ip_substitute) - correct for every op, cost one extra weight pass on that op only;
//   fusions involving a packed weight are disabled; get_tensor unpacks on the host (CPU fallback / state save read the
//   natural layout); buffer cpy_tensor refuses (generic get/set path); a write into a packed tensor first unpacks it.
//   =1 packs only tensors in GGML_BACKEND_BUFFER_USAGE_WEIGHTS buffers (model weights), =2 any buffer (test-backend-ops).
//   token_embd* is never packed (its consumer is get_rows).
// ---------------------------------------------------------------------------------------------------------------------
static const char q8ip_build_marker[] __attribute__((used)) =
    "ggml-cuda: Q8_0 in-place stage-contiguous load-time repack (GGML_HIP_Q8_MF_INPLACE)";

static int q8ip_mode() {
    static const int m = [] {
        const int variant = q8mf_get_cfg().variant;
#if defined(GGML_USE_HIP)
        const int v = ggml_c27r6_default_hip_q8_mf_inplace(getenv("GGML_HIP_Q8_MF_INPLACE"), variant, true);
#else
        const int v = ggml_c27r6_default_hip_q8_mf_inplace(getenv("GGML_HIP_Q8_MF_INPLACE"), variant, false);
#endif
        if (v <= 0) {
            return 0;
        }
        GGML_LOG_INFO("ggml_cuda_q8ip: in-place Q8_0 stage-contiguous repack enabled (GGML_HIP_Q8_MF_INPLACE=%d, MF=%d)\n",
            v, variant);
        return v;
    }();
    return m;
}

static std::mutex                               q8ip_mu;
static std::map<const void *, size_t>           q8ip_packed;   // data -> nbytes
static std::map<const void *, size_t>           q8ip_progress; // data -> bytes written in order since offset 0
static std::atomic<int>                         q8ip_count{0};
// Q8-W8-INPLACE-E2E-1: the subset of q8ip_packed holding the Q8W8 design 5 q8wp layout (GGML_HIP_Q8W8_INPLACE) instead
// of the V5I stage layout. Every q8ip consumer that reads the stage layout checks ggml_cuda_q8ip_is_stage; generic
// guards (fusion off, substitute, get/cpy) keep ggml_cuda_q8ip_is_packed (either format).
static std::map<const void *, size_t>           q8ip_wp;

bool ggml_cuda_q8ip_any() {
    return q8ip_count.load(std::memory_order_relaxed) > 0;
}

bool ggml_cuda_q8ip_is_packed(const ggml_tensor * t) {
    if (!ggml_cuda_q8ip_any() || t == nullptr || t->type != GGML_TYPE_Q8_0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(q8ip_mu);
    return q8ip_packed.count(t->data) != 0;
}

bool ggml_cuda_q8ip_is_q8wp(const ggml_tensor * t) {
    if (!ggml_cuda_q8ip_any() || t == nullptr || t->type != GGML_TYPE_Q8_0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(q8ip_mu);
    return q8ip_wp.count(t->data) != 0;
}

bool ggml_cuda_q8ip_is_stage(const ggml_tensor * t) {
    if (!ggml_cuda_q8ip_any() || t == nullptr || t->type != GGML_TYPE_Q8_0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(q8ip_mu);
    return q8ip_packed.count(t->data) != 0 && q8ip_wp.count(t->data) == 0;
}

static bool q8ip_base_is_wp(const ggml_tensor * b) {
    std::lock_guard<std::mutex> lk(q8ip_mu);
    return q8ip_wp.count(b->data) != 0;
}

// a view of a packed tensor (e.g. a weight slice) - returns the packed base or nullptr
static const ggml_tensor * q8ip_packed_base(const ggml_tensor * t) {
    if (!ggml_cuda_q8ip_any() || t == nullptr) {
        return nullptr;
    }
    const ggml_tensor * b = t->view_src ? t->view_src : t;
    return ggml_cuda_q8ip_is_packed(b) ? b : nullptr;
}

// AK-BW-27B-DRAFT-Q8IP-PERMUTE: GET_ROWS-only weights (DFlash2 selector_predecessor/successor, rank x n_vocab) cannot read the
// packed layout, so packing them makes every draft graph unpack the whole tensor into a transient copy
// (ggml_cuda_q8ip_substitute; 4.4 x 96 us per draft segment on C18). GGML_HIP_Q8IP_NOPACK_GETROWS=1 (default ON; =0 disables)
// leaves them natural. Bit-identical: GET_ROWS reads the same natural bytes either way.
static bool q8ip_nopack_getrows() {
    static const bool on = [] {
        return ggml_c27r6_default_hip_q8ip_nopack_getrows(getenv("GGML_HIP_Q8IP_NOPACK_GETROWS"));
    }();
    return on;
}

static bool q8ip_shape_ok(const ggml_tensor * t) {
    const int64_t nbytes = (int64_t) ggml_nbytes(t);
    // both DFlash2 GET_ROWS selectors (llama-arch.cpp: SELECTOR_PREV/NEXT -> GGML_OP_GET_ROWS); selector_hidden is a
    // MUL_MAT weight and stays packed
    if (q8ip_nopack_getrows() &&
        (strstr(t->name, "selector_successor") != nullptr || strstr(t->name, "selector_predecessor") != nullptr)) {
        static std::atomic<int> n_skip{0};
        if (n_skip.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8ip: NOPACK_GETROWS leaves %s natural (GET_ROWS consumer)\n", t->name);
        }
        return false;
    }
    return t->type == GGML_TYPE_Q8_0 && t->view_src == nullptr && t->ne[2] == 1 && t->ne[3] == 1 &&
        ggml_is_contiguous(t) && t->ne[0] % 256 == 0 && t->ne[1] % Q8MF_RT == 0 && ((uintptr_t) t->data) % 16 == 0 &&
        q8mf_size_ok(t, nbytes) && strncmp(t->name, "token_embd", 10) != 0;
}

// Q8-W8-INPLACE-E2E-1: the q8wp layout wins for a tensor both layouts accept
static bool q8ip_want_wp(const ggml_tensor * t, bool weights_buffer) {
    const int wm = ggml_cuda_q8wp_ip_mode();
    return wm > 0 && (wm == 2 || weights_buffer) && ggml_cuda_q8wp_ip_shape_ok(t);
}

bool ggml_cuda_q8ip_want(const ggml_tensor * t, bool weights_buffer) {
#if defined(GGML_USE_HIP)
    const int dev = ggml_cuda_get_device();
    if (dev < 0 || dev >= ggml_cuda_info().device_count ||
        !GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[dev].cc)) {
        return false;
    }
#else
    GGML_UNUSED(t); GGML_UNUSED(weights_buffer);
    return false;
#endif
    if (q8ip_want_wp(t, weights_buffer)) {
        return true;
    }
    const int mode = q8ip_mode();
    if (mode == 0 || (mode == 1 && !weights_buffer)) {
        return false;
    }
    return q8ip_shape_ok(t);
}

// natural <-> packed, chunk q of the packed range [tile0 ..): packed q*16 <-> natural row*nb01 + ks*272 + (c%17)*16
template <bool TO_PACKED>
static __global__ void q8ip_permute(const char * __restrict__ src, char * __restrict__ dst, const int64_t nb01, const int S,
                                    const int64_t nchunk) {
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < nchunk; q += (int64_t) gridDim.x * blockDim.x) {
        const int64_t st  = q / Q8MF_NCHUNK;
        const int     c   = (int) (q % Q8MF_NCHUNK);
        const int64_t t   = st / S;
        const int     ks  = (int) (st % S);
        const int64_t row = t * Q8MF_RT + c / 17;
        const int64_t nat = row * nb01 + (int64_t) ks * Q8MF_ROWB + (c % 17) * 16;
        if (TO_PACKED) {
            *(int4 *) (dst + q * 16) = *(const int4 *) (src + nat);
        } else {
            *(int4 *) (dst + nat) = *(const int4 *) (src + q * 16);
        }
    }
}

// in place, through a transient scratch (<= 16 MiB, whole tiles), synchronous on `stream`
static void q8ip_permute_inplace(char * data, const int64_t N, const int64_t K, bool to_packed, cudaStream_t stream) {
    const int64_t nb01  = K / 32 * 34;
    const int     S     = (int) (K / 256);
    const int64_t tileb = Q8MF_RT * nb01;
    const int64_t ntile = N / Q8MF_RT;
    const int64_t bt    = std::max<int64_t>(1, std::min<int64_t>(ntile, (16ll << 20) / tileb));
    char * scratch = nullptr;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMalloc((void **) &scratch, (size_t) (bt * tileb)));
    for (int64_t t0 = 0; t0 < ntile; t0 += bt) {
        const int64_t nt  = std::min(bt, ntile - t0);
        char *        dst = data + t0 * tileb;
        CUDA_CHECK(cudaMemcpyAsync(scratch, dst, (size_t) (nt * tileb), cudaMemcpyDeviceToDevice, stream));
        const int64_t nchunk = nt * tileb / 16;
        const int     grid   = (int) std::min<int64_t>((nchunk + 255) / 256, 65535);
        if (to_packed) {
            q8ip_permute<true><<<grid, 256, 0, stream>>>(scratch, dst, nb01, S, nchunk);
        } else {
            q8ip_permute<false><<<grid, 256, 0, stream>>>(scratch, dst, nb01, S, nchunk);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(scratch));
}

// ---------------------------------------------------------------------------------------------------------------------
// AK-ASM-I8GEMM-PERCHANNEL-GEMV (GGML_HIP_I8PC=1; needs GGML_HIP_Q8_MF=6 and GGML_HIP_Q8_MF_INPLACE=1|2; default OFF).
// "Per-channel" = one scale per OUTPUT ROW (output channel) instead of Q8_0's one f16 scale per 32-weight block. At the
// load-time in-place repack an eligible Q8_0 weight is REQUANTIZED (lossy, measured on 27B by AK-ASM-I8GEMM-PERCHANNEL-KLD:
// KLD 0.001015, dPPL +0.082 %) into a dense int8 layout:
//   s_row = f16_round_up(max_b(|d_b| * max|q_b|) / 127)     (f16-representable, so the unpack back to Q8_0 is exact)
//   q'    = clamp(rint(q * d_b / s_row), -127, 127)
//   bytes [tile = 64 rows][k-stage = 256 k][64 rows][256 B] int8, then N f32 row scales at byte N * K.
// N * (K + 4) <= N * K * 34 / 32 for K >= 64, so it fits in the Q8_0 allocation; the tail bytes are unused.
// The half-tile unit (32 rows x 1 k-stage) is 8192 contiguous B instead of 8704 (1/17 fewer weight bytes, no per-block
// scale load or multiply): q8pc_mul_mat (below q8mf6) reads it at n 1..16 and applies s_row once at the flush.
// Every other consumer (prefill MMQ/cuBLAS, get_rows, cpy, fusions, host get) gets a Q8_0 natural copy with d = s_row in
// every block (ggml_cuda_q8ip_substitute / ggml_cuda_q8ip_get), i.e. the model is consistently the requantized one.
// Shape gate: the 27B verify K dims {5120, 6144, 17408} (GGML_HIP_I8PC_ANYSHAPE=1 lifts it for tests), on top of the
// q8ip gate (N % 64 == 0, K % 256 == 0, contiguous 2-D, < 2 GiB, not token_embd).
// ---------------------------------------------------------------------------------------------------------------------
static const char q8pc_build_marker[] __attribute__((used)) =
    "ggml-cuda: I8PC per-output-channel int8 requant layout + q8pc_mul_mat (GGML_HIP_I8PC)";

#define Q8PC_HB    (32 * 256)          // 8192 B: half-tile unit (32 rows x 256 int8)
#define Q8PC_STAGE (Q8MF_RT * 256)     // 16384 B: one k-stage of a 64-row tile
#define Q8PC_LROW  272                 // LDS row pitch (256 + 16 B pad: rows shift 4 banks, as Q8_0's 272 B rows)

static bool q8pc_on() {
    static const bool on = [] {
        if (!ggml_c27r6_default_hip_i8pc(getenv("GGML_HIP_I8PC"))) {
            return false;
        }
        if (q8mf_get_cfg().variant != 6) {
            GGML_LOG_WARN("ggml_cuda_q8pc: GGML_HIP_I8PC=1 ignored: needs GGML_HIP_Q8_MF=6 (and GGML_HIP_Q8_MF_INPLACE)\n");
            return false;
        }
        GGML_LOG_INFO("ggml_cuda_q8pc: I8PC per-channel int8 requant enabled (%s)\n", q8pc_build_marker);
        return true;
    }();
    return on;
}

struct q8pc_registration {
    ggml_backend_buffer_t buffer;
    int64_t k;
    int64_t rows;
};

// Guarded by q8ip_mu; subset of q8ip_packed.
static std::map<const void *, q8pc_registration> q8pc_set;

static bool q8pc_shape_ok(const ggml_tensor * t) {
    static const bool any = q8mf_env_int("GGML_HIP_I8PC_ANYSHAPE", 0) != 0;
    const int64_t K = t->ne[0];
    return any || K == 5120 || K == 6144 || K == 17408;
}

// base tensor (not a view) packed as I8PC with matching shape?
static bool q8pc_is_base(const ggml_tensor * b) {
    if (b == nullptr || !ggml_cuda_q8ip_any()) {
        return false;
    }
    std::lock_guard<std::mutex> lk(q8ip_mu);
    const auto it = q8pc_set.find(b->data);
    return it != q8pc_set.end() && it->second.rows == b->ne[1] && it->second.k == b->ne[0];
}

// same lookup-by-data semantics as ggml_cuda_q8ip_is_packed (a slice view has other data and gets a natural copy)
static bool ggml_cuda_q8pc_is_packed(const ggml_tensor * t) {
    return t != nullptr && q8pc_is_base(t);
}

#if defined(GGML_USE_HIP)
bool ggml_cuda_q8pc_is_registered_base(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_Q8_0 || t->view_src || t->view_offs != 0 || !q8pc_shape_ok(t)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(q8ip_mu);
    const auto packed = q8ip_packed.find(t->data);
    const auto pc = q8pc_set.find(t->data);
    return packed != q8ip_packed.end() && packed->second == ggml_nbytes(t) &&
        pc != q8pc_set.end() && pc->second.buffer == t->buffer && pc->second.k == t->ne[0] &&
        pc->second.rows == t->ne[1];
}
#endif

static __host__ __device__ __forceinline__ int64_t q8pc_off(const int64_t r, const int64_t k, const int S) {
    return (((r / Q8MF_RT) * S + k / 256) * Q8MF_RT + r % Q8MF_RT) * 256 + k % 256;
}

// natural Q8_0 rows (src, row pitch nb01) -> I8PC int8 (dst, local rows from 0) + f32 row scales (sc). One WG per row.
static __global__ void q8pc_pack(const char * __restrict__ src, char * __restrict__ dst, float * __restrict__ sc,
                                 const int64_t nb01, const int nb, const int S) {
    __shared__ float red[256];
    const int64_t r   = blockIdx.x;
    const int     tid = threadIdx.x;
    const char *  row = src + r * nb01;
    float v = 0.0f;
    for (int b = tid; b < nb; b += blockDim.x) {
        const char * blk = row + (int64_t) b * 34;
        const float  d   = fabsf(__half2float(*(const __half *) blk));
        int m = 0;
        for (int e = 0; e < 32; ++e) {
            m = max(m, abs((int) (int8_t) blk[2 + e]));
        }
        v = fmaxf(v, d * (float) m);
    }
    red[tid] = v;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) {
            red[tid] = fmaxf(red[tid], red[tid + o]);
        }
        __syncthreads();
    }
    const float s0 = red[0] / 127.0f;
    __half h = __float2half(s0);
    if (__half2float(h) < s0) {   // round up: |q'| <= 127 without clamping in exact arithmetic
        h = __ushort_as_half((unsigned short) (__half_as_ushort(h) + 1));
    }
    const float s   = __half2float(h);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    for (int b = tid; b < nb; b += blockDim.x) {
        const char * blk = row + (int64_t) b * 34;
        const float  d   = __half2float(*(const __half *) blk);
        char *       o   = dst + q8pc_off(r, (int64_t) b * 32, S);
        for (int e = 0; e < 32; ++e) {
            const float x = (float) (int8_t) blk[2 + e] * d * inv;
            o[e] = (char) (int) fminf(127.0f, fmaxf(-127.0f, rintf(x)));
        }
    }
    if (tid == 0) {
        sc[r] = s;
    }
}

// I8PC (src, local rows from 0, scales sc) -> natural Q8_0 rows (dst, pitch nb01), d = s_row in every block (exact)
static __global__ void q8pc_unpack(const char * __restrict__ src, const float * __restrict__ sc, char * __restrict__ dst,
                                   const int64_t nb01, const int nb, const int S, const int64_t nrows) {
    const int64_t total = nrows * nb;
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < total; q += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = q / nb;
        const int     b = (int) (q % nb);
        char *        o = dst + r * nb01 + (int64_t) b * 34;
        const char *  i = src + q8pc_off(r, (int64_t) b * 32, S);
        *(__half *) o = __float2half(sc[r]);
        for (int e = 0; e < 32; ++e) {
            o[2 + e] = i[e];
        }
    }
}

#if defined(GGML_USE_HIP)
static __global__ void q8pc_to_f16_h20(
        const char * __restrict__ packed, const float * __restrict__ row_scale,
        half * __restrict__ natural_f16, int64_t k, int64_t elements, int stages) {
    const int64_t first = 8 * ((int64_t) blockDim.x * blockIdx.x + threadIdx.x);
    const int64_t step = 8 * (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = first; i < elements; i += step) {
        const int64_t row = i / k;
        const int64_t column = i - row * k;
        const auto * q16 = reinterpret_cast<const uint16_t *>(packed + q8pc_off(row, column, stages));
        const half d = __float2half(row_scale[row]);
        alignas(16) half2 fragment[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t q = q16[j];
            const int8_t q0 = static_cast<int8_t>(q & 0xff);
            const int8_t q1 = static_cast<int8_t>(q >> 8);
            fragment[j] = __hmul2(make_half2(q0, q1), __half2half2(d));
        }
        __builtin_memcpy(natural_f16 + i, fragment, sizeof(fragment));
    }
}

void ggml_cuda_q8pc_convert_f16(const void * packed, half * natural_f16,
        int64_t rows, int64_t k, cudaStream_t stream) {
    GGML_ASSERT(rows > 0 && k > 0 && rows % Q8MF_RT == 0 && k % 256 == 0);
    GGML_ASSERT((uintptr_t) packed % alignof(float) == 0 && (uintptr_t) natural_f16 % 16 == 0);
    const int64_t elements = rows * k;
    const auto * bytes = static_cast<const char *>(packed);
    const auto * scales = reinterpret_cast<const float *>(bytes + elements);
    constexpr int block = 256;
    const int grid = (int) std::min<int64_t>((elements / 8 + block - 1) / block, 65535);
    q8pc_to_f16_h20<<<grid, block, 0, stream>>>(bytes, scales, natural_f16, k, elements, (int) (k / 256));
    CUDA_CHECK(cudaGetLastError());
}
#endif

// in place natural -> I8PC: ascending tile batches (the I8PC output of batch t ends at (t0+nt)*64*K <= the natural start
// of batch t+1), scales collected in a transient buffer and written at N*K after the last batch (that range still holds
// natural bytes until then). Synchronous on `stream`, transient cudaMalloc freed before return.
static void q8pc_pack_inplace(char * data, const int64_t N, const int64_t K, cudaStream_t stream) {
    const int64_t nb01  = K / 32 * 34;
    const int     S     = (int) (K / 256);
    const int64_t tileb = Q8MF_RT * nb01;
    const int64_t ntile = N / Q8MF_RT;
    const int64_t bt    = std::max<int64_t>(1, std::min<int64_t>(ntile, (16ll << 20) / tileb));
    char *  scratch = nullptr;
    float * sc      = nullptr;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMalloc((void **) &scratch, (size_t) (bt * tileb)));
    CUDA_CHECK(cudaMalloc((void **) &sc, (size_t) N * sizeof(float)));
    for (int64_t t0 = 0; t0 < ntile; t0 += bt) {
        const int64_t nt = std::min(bt, ntile - t0);
        CUDA_CHECK(cudaMemcpyAsync(scratch, data + t0 * tileb, (size_t) (nt * tileb), cudaMemcpyDeviceToDevice, stream));
        q8pc_pack<<<(unsigned) (nt * Q8MF_RT), 256, 0, stream>>>(scratch, data + t0 * Q8MF_RT * K, sc + t0 * Q8MF_RT, nb01,
                                                                (int) (K / 32), S);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaMemcpyAsync(data + N * K, sc, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(scratch));
    CUDA_CHECK(cudaFree(sc));
}

// in place I8PC -> natural Q8_0 (d = s_row): scales saved first, then DESCENDING tile batches (the natural output of batch
// t starts at t0*64*nb01 >= the I8PC end of every lower batch).
static void q8pc_unpack_inplace(char * data, const int64_t N, const int64_t K, cudaStream_t stream) {
    const int64_t nb01  = K / 32 * 34;
    const int     S     = (int) (K / 256);
    const int64_t tileb = Q8MF_RT * nb01;
    const int64_t pcb   = Q8MF_RT * K;
    const int64_t ntile = N / Q8MF_RT;
    const int64_t bt    = std::max<int64_t>(1, std::min<int64_t>(ntile, (16ll << 20) / tileb));
    char *  scratch = nullptr;
    float * sc      = nullptr;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMalloc((void **) &scratch, (size_t) (bt * pcb)));
    CUDA_CHECK(cudaMalloc((void **) &sc, (size_t) N * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(sc, data + N * K, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    const int64_t nbatch = (ntile + bt - 1) / bt;
    for (int64_t bi = nbatch - 1; bi >= 0; --bi) {
        const int64_t t0 = bi * bt;
        const int64_t nt = std::min(bt, ntile - t0);
        CUDA_CHECK(cudaMemcpyAsync(scratch, data + t0 * pcb, (size_t) (nt * pcb), cudaMemcpyDeviceToDevice, stream));
        const int64_t total = nt * Q8MF_RT * (K / 32);
        const int     grid  = (int) std::min<int64_t>((total + 255) / 256, 65535);
        q8pc_unpack<<<grid, 256, 0, stream>>>(scratch, sc + t0 * Q8MF_RT, data + t0 * tileb, nb01, (int) (K / 32), S,
                                              nt * Q8MF_RT);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(scratch));
    CUDA_CHECK(cudaFree(sc));
}

void ggml_cuda_q8ip_before_write(ggml_tensor * t, size_t offset, size_t size, cudaStream_t stream) {
    ggml_cuda_q8w8_invalidate((const char *) t->data + offset, size);   // Q8W8 design 5 packed-copy cache
    ggml_cuda_i8gemm_asm_invalidate((const char *) t->data + offset, size);   // i8gemm asm BpreShuffle cache
    if (!ggml_cuda_q8ip_any()) {
        return;
    }
    const ggml_tensor * b = q8ip_packed_base(t);
    if (b == nullptr) {
        return;
    }
    const size_t boff = (size_t) ((const char *) t->data - (const char *) b->data) + offset;
    const bool whole = boff == 0 && size >= ggml_nbytes(b);
    const bool pc = q8pc_is_base(b);
    const bool wp = q8ip_base_is_wp(b);
    if (!whole) {   // keep the bytes outside the write: back to natural first
        if (pc) {   // I8PC: the kept bytes come back as the requantized Q8_0 (d = s_row), not the original blocks
            q8pc_unpack_inplace((char *) b->data, b->ne[1], b->ne[0], stream);
        } else if (wp) {
            ggml_cuda_q8wp_permute_inplace((char *) b->data, b->ne[1], b->ne[0], false, stream);
        } else {
            q8ip_permute_inplace((char *) b->data, b->ne[1], b->ne[0], false, stream);
        }
    }
    std::lock_guard<std::mutex> lk(q8ip_mu);
    q8pc_set.erase(b->data);
    q8ip_packed.erase(b->data);
    q8ip_wp.erase(b->data);
    q8ip_count.fetch_sub(1);
}

void ggml_cuda_q8ip_after_write(ggml_tensor * t, size_t offset, size_t size, bool weights_buffer, cudaStream_t stream) {
    if (!ggml_cuda_q8ip_want(t, weights_buffer)) {
        return;
    }
    const size_t nbytes = ggml_nbytes(t);
    {
        std::lock_guard<std::mutex> lk(q8ip_mu);
        size_t & p = q8ip_progress[t->data];
        if (offset == 0) {
            p = 0;
        }
        if (offset != p) {   // out-of-order chunking: never pack this tensor (stays natural, always correct)
            q8ip_progress.erase(t->data);
            return;
        }
        p += size;
        if (p < nbytes) {
            return;
        }
        q8ip_progress.erase(t->data);
    }
    // C22 fold (coordinator ruling 2026-11-25): I8PC and q8wp are exclusive layouts; I8PC (+5.7 % served) wins for a tensor
    // both accept, q8wp (~+1 %) takes only the shapes I8PC rejects. I8PC keeps its C21-era precondition: the V5I in-place
    // mode must want the tensor (q8ip_mode + q8ip_shape_ok), exactly as in the I8PC-only store.
    const int  ipm = q8ip_mode();
    const bool ip_want = !(ipm == 0 || (ipm == 1 && !weights_buffer)) && q8ip_shape_ok(t);
    const bool pc = ip_want && q8pc_on() && q8pc_shape_ok(t);
    const bool wp = !pc && q8ip_want_wp(t, weights_buffer);
    if (pc) {   // AK-ASM-I8GEMM-PERCHANNEL-GEMV: requantize to the per-row int8 layout instead of the Q8_0 permutation
        q8pc_pack_inplace((char *) t->data, t->ne[1], t->ne[0], stream);
    } else if (wp) {
        ggml_cuda_q8wp_permute_inplace((char *) t->data, t->ne[1], t->ne[0], true, stream);
    } else {
        q8ip_permute_inplace((char *) t->data, t->ne[1], t->ne[0], true, stream);
    }
    std::lock_guard<std::mutex> lk(q8ip_mu);
    if (pc) {
        q8pc_set[t->data] = {t->buffer, t->ne[0], t->ne[1]};
        static std::atomic<int64_t> n_pc{0};
        const int64_t n = n_pc.fetch_add(1) + 1;
        if (n == 1 || (n & (n - 1)) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8pc: requantized %lld Q8_0 tensors to I8PC per-channel int8 (last %s %lldx%lld)\n",
                (long long) n, t->name, (long long) t->ne[0], (long long) t->ne[1]);
        }
    }
    if (q8ip_packed.emplace(t->data, nbytes).second) {
        q8ip_count.fetch_add(1);
    }
    if (wp) {
        q8ip_wp[t->data] = nbytes;
        static std::atomic<int64_t> n_wp{0};
        static std::atomic<int64_t> b_wp{0};
        const int64_t n  = n_wp.fetch_add(1) + 1;
        const int64_t bb = b_wp.fetch_add((int64_t) nbytes) + (int64_t) nbytes;
        if (n == 1 || (n & (n - 1)) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8_w8: q8wp repacked %lld Q8_0 tensors IN PLACE (%.1f MiB; last %s %lldx%lld)\n",
                (long long) n, bb / 1048576.0, t->name, (long long) t->ne[0], (long long) t->ne[1]);
        }
        return;
    }
    static std::atomic<int64_t> n_packed{0};
    static std::atomic<int64_t> b_packed{0};
    const int64_t n = n_packed.fetch_add(1) + 1;
    const int64_t bb = b_packed.fetch_add((int64_t) nbytes) + (int64_t) nbytes;
    if (n == 1 || (n & (n - 1)) == 0) {
        GGML_LOG_INFO("ggml_cuda_q8ip: packed %lld Q8_0 tensors in place (%.1f MiB; last %s %lldx%lld)\n",
            (long long) n, bb / 1048576.0, t->name, (long long) t->ne[0], (long long) t->ne[1]);
    }
}

void ggml_cuda_q8ip_forget_range(const void * base, size_t size) {
    ggml_cuda_q8w8_invalidate(base, size);   // Q8W8 design 5 packed-copy cache
    ggml_cuda_i8gemm_asm_invalidate(base, size);   // i8gemm asm BpreShuffle cache
    if (!ggml_cuda_q8ip_any()) {
        std::lock_guard<std::mutex> lk(q8ip_mu);
        q8ip_progress.clear();
        return;
    }
    std::lock_guard<std::mutex> lk(q8ip_mu);
    const char * lo = (const char *) base;
    const char * hi = lo + size;
    for (auto it = q8pc_set.lower_bound(lo); it != q8pc_set.end() && (const char *) it->first < hi; ) {
        it = q8pc_set.erase(it);
    }
    for (auto it = q8ip_packed.lower_bound(lo); it != q8ip_packed.end() && (const char *) it->first < hi; ) {
        it = q8ip_packed.erase(it);
        q8ip_count.fetch_sub(1);
    }
    for (auto it = q8ip_progress.lower_bound(lo); it != q8ip_progress.end() && (const char *) it->first < hi; ) {
        it = q8ip_progress.erase(it);
    }
    for (auto it = q8ip_wp.lower_bound(lo); it != q8ip_wp.end() && (const char *) it->first < hi; ) {
        it = q8ip_wp.erase(it);
    }
}

// host-side read of a (view of a) packed tensor in the natural layout
bool ggml_cuda_q8ip_get(const ggml_tensor * t, void * data, size_t offset, size_t size) {
    const ggml_tensor * b = q8ip_packed_base(t);
    if (b == nullptr) {
        return false;
    }
    const size_t  nbytes = ggml_nbytes(b);
    const size_t  boff0  = (size_t) ((const char *) t->data - (const char *) b->data) + offset;
    if (q8ip_base_is_wp(b)) {   // Q8-W8-INPLACE-E2E-1: unpack on the device into a transient buffer, copy the range out
        char * tmp = nullptr;
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMalloc((void **) &tmp, nbytes));
        ggml_cuda_q8wp_permute((const char *) b->data, tmp, b->ne[1], b->ne[0], false, cudaStreamPerThread);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        CUDA_CHECK(cudaMemcpy(data, tmp + boff0, size, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(tmp));
        return true;
    }
    const int64_t nb01   = b->nb[1];
    const int     S      = (int) (b->ne[0] / 256);
    std::vector<char> pk(nbytes), nat(nbytes);
    CUDA_CHECK(cudaMemcpy(pk.data(), b->data, nbytes, cudaMemcpyDeviceToHost));
    const int64_t nchunk = q8pc_is_base(b) ? 0 : (int64_t) nbytes / 16;
    if (nchunk == 0) {   // I8PC: natural Q8_0 with d = s_row in every block
        const int64_t N = b->ne[1], K = b->ne[0];
        const float * sc = (const float *) (pk.data() + N * K);
        for (int64_t r = 0; r < N; ++r) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(sc[r]);
            for (int64_t bb = 0; bb < K / 32; ++bb) {
                char * o = nat.data() + r * nb01 + bb * 34;
                memcpy(o, &d, 2);
                memcpy(o + 2, pk.data() + q8pc_off(r, bb * 32, S), 32);
            }
        }
    }
    for (int64_t q = 0; q < nchunk; ++q) {
        const int64_t st = q / Q8MF_NCHUNK;
        const int     c  = (int) (q % Q8MF_NCHUNK);
        const int64_t row = (st / S) * Q8MF_RT + c / 17;
        memcpy(nat.data() + row * nb01 + (st % S) * Q8MF_ROWB + (c % 17) * 16, pk.data() + q * 16, 16);
    }
    const size_t boff = (size_t) ((const char *) t->data - (const char *) b->data) + offset;
    memcpy(data, nat.data() + boff, size);
    return true;
}

static bool q8pc_m32_on() {
    static const bool on = q8mf_env_int("GGML_HIP_Q8PC_M32", 1) != 0;
    return on;
}

// GGML_HIP_Q8_MF6_M32 (default 1): q8mf6 det kernel for M = 17..32 on the stage-packed Q8_0 layout (needs V5/MF=6 + det tickets)
static bool q8mf6_m32_on() {
    static const bool on = q8mf_env_int("GGML_HIP_Q8_MF6_M32", 1) != 0 &&
        q8mf_get_cfg().variant == 6 && q8mf_get_cfg().det;
    return on;
}

static int q8mf_max_m(const ggml_tensor * w) {
    if (ggml_cuda_q8pc_is_packed(w)) {
        return q8pc_m32_on() ? 2 * Q8MF_MAXM : Q8MF_MAXM;
    }
    return q8mf6_m32_on() ? 2 * Q8MF_MAXM : Q8MF_MAXM;
}

// WAVE 11C (GGML_HIP_Q8MF_BATCH_NE2=1, default ON): shared-weight Q8_0 batches with tokens in ne[2]
// ([K,1,T,1], T=2..8) go to MF6-det with inline quantization instead of q8ip_permute + MMVQ fallback.
// ne[1]>1 batches (MTP verify) are deliberately NOT touched. =0 restores the previous routing.
static bool q8mf_batch_ne2_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("GGML_HIP_Q8MF_BATCH_NE2");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return enabled;
}

static int q8mf_batch_ne2(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * dst,
                          size_t & x_stride, size_t & dst_stride) {
    if (!q8mf_batch_ne2_enabled() || w->type != GGML_TYPE_Q8_0 ||
            x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[3] != 1 || dst->ne[3] != 1 ||
            x->ne[0] != w->ne[0] || dst->ne[0] != w->ne[1] ||
            x->ne[1] != 1 || x->ne[2] < 2 || x->ne[2] > 8 ||
            dst->ne[1] != 1 || dst->ne[2] != x->ne[2] ||
            x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return 0;
    }
    x_stride   = x->nb[2];
    dst_stride = dst->nb[2];
    if (((uintptr_t) x->data & 15u) != 0 || (x_stride & 15u) != 0 ||
            x_stride < (size_t) x->ne[0] * sizeof(float) ||
            ((uintptr_t) dst->data & 3u) != 0 || (dst_stride & 3u) != 0 ||
            dst_stride < (size_t) dst->ne[0] * sizeof(float)) {
        return 0;
    }
    return (int) x->ne[2];
}

// Flatten only shared-weight, dense [K,T,B] inputs. Keep the packed weight layout unchanged.
static int q8mf_flatten_3d(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * dst) {
    static const bool enabled = q8mf_env_int("GGML_HIP_MF6_FLATTEN_3D", 0) == 1;
    const q8mf_cfg & cfg = q8mf_get_cfg();
    if (!enabled || cfg.variant != 6 || !cfg.det || cfg.tamper ||
            w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_cuda_q8ip_is_stage(w) || ggml_cuda_q8pc_is_packed(w) || !ggml_is_contiguous(w) ||
            w->ne[0] <= 0 || w->ne[0] > INT_MAX || w->ne[1] <= 0 || w->ne[1] > INT_MAX ||
            w->ne[0] % 256 != 0 || w->ne[1] % Q8MF_RT != 0 ||
            w->ne[2] != 1 || w->ne[3] != 1 || x->ne[3] != 1 || dst->ne[3] != 1 ||
            x->ne[0] != w->ne[0] || dst->ne[0] != w->ne[1] ||
            x->ne[1] <= 1 || x->ne[2] <= 1 || x->ne[1] > INT_MAX / x->ne[2] ||
            dst->ne[1] != x->ne[1] || dst->ne[2] != x->ne[2] ||
            x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            x->nb[1] != (size_t) x->ne[0] * sizeof(float) ||
            dst->nb[1] != (size_t) dst->ne[0] * sizeof(float) ||
            (size_t) x->ne[1] > SIZE_MAX / x->nb[1] ||
            (size_t) dst->ne[1] > SIZE_MAX / dst->nb[1] ||
            x->nb[2] != (size_t) x->ne[1] * x->nb[1] ||
            dst->nb[2] != (size_t) dst->ne[1] * dst->nb[1] ||
            (size_t) x->ne[2] > SIZE_MAX / x->nb[2] ||
            (size_t) dst->ne[2] > SIZE_MAX / dst->nb[2] ||
            ((uintptr_t) w->data & 15u) != 0 || ((uintptr_t) x->data & 15u) != 0 ||
            ((uintptr_t) dst->data & 3u) != 0) {
        return 0;
    }
    return (int) (x->ne[1] * x->ne[2]);
}

bool ggml_cuda_q8ip_mf_handles(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (q8mf_flatten_3d(src0, src1, dst)) {
        return true;
    }
    size_t xs = 0, ds = 0;
    if (q8mf_batch_ne2(src0, src1, dst, xs, ds) &&
            q8mf_get_cfg().variant == 6 && q8mf_get_cfg().det &&
            ggml_cuda_q8ip_is_stage(src0) && !ggml_cuda_q8pc_is_packed(src0) &&
            ggml_is_contiguous(src0) && src0->ne[0] % 256 == 0 && src0->ne[1] % Q8MF_RT == 0) {
        return true;
    }
    const int max_m = q8mf_max_m(src0);
    return ggml_cuda_q8ip_is_stage(src0) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] >= 1 && src1->ne[1] <= max_m && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % sizeof(float) == 0 &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0;
}

// any other consumer: point dst->src[i] at a transient natural copy (pool) for the duration of the op
void ggml_cuda_q8ip_substitute(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_q8ip_subst & s) {
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        ggml_tensor * src = dst->src[i];
        const ggml_tensor * b = q8ip_packed_base(src);
        if (b == nullptr) {
            continue;
        }
        if (dst->op == GGML_OP_MUL_MAT && i == 0 && src == b && ggml_cuda_q8ip_mf_handles(src, dst->src[1], dst)) {
            continue;
        }
        if (dst->op == GGML_OP_MUL_MAT && i == 0 && src == b &&
            ggml_cuda_q8_w8_packed_handles(src, dst->src[1], dst, ggml_cuda_info().devices[ctx.device].cc)) {
            continue;   // Q8-W8-INPLACE-E2E-1: q8wp reads the q8wp layout at n 1..8
        }
        if (dst->op == GGML_OP_MUL_MAT && i == 0 && src == b &&
            ggml_cuda_q8ip_mmq_handles(src, dst->src[1], dst, ggml_cuda_info().devices[ctx.device].cc)) {
            continue;   // DTREE-0-Q8MF-PACKED-CONSUMERS: MMQ reads the packed layout
        }
        if (dst->op == GGML_OP_MUL_MAT && i == 0 && src == b &&
            ggml_cuda_q8ip_blas_handles(src, dst->src[1], dst, ggml_cuda_info().devices[ctx.device].cc)) {
            continue;   // DTREE-0-Q8MF-PACKED-CONSUMERS: packed -> f16 convert + cuBLAS
        }
        static std::atomic<int64_t> n_sub{0};
        if (n_sub.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8ip: op %s (%s) reads packed %s -> transient natural copy\n",
                ggml_op_desc(dst), dst->name, b->name);
        }
        const size_t nbytes = ggml_nbytes(b);
        char * nat = s.buf[i].alloc(ctx.pool(), nbytes);
        if (q8ip_base_is_wp(b)) {   // Q8-W8-INPLACE-E2E-1: unpack-on-read of the q8wp layout
            static std::atomic<int64_t> n_wsub{0};
            if (n_wsub.fetch_add(1) == 0) {
                GGML_LOG_INFO("ggml_cuda_q8_w8: op %s (%s) reads q8wp in-place %s -> transient natural copy\n",
                    ggml_op_desc(dst), dst->name, b->name);
            }
            ggml_cuda_q8wp_permute((const char *) b->data, nat, b->ne[1], b->ne[0], false, ctx.stream());
        } else {
        const int64_t nchunk = (int64_t) nbytes / 16;
        const int     grid   = (int) std::min<int64_t>((nchunk + 255) / 256, 65535);
        if (q8pc_is_base(b)) {   // I8PC -> requantized natural Q8_0 copy
            const int64_t N = b->ne[1], K = b->ne[0];
            const int64_t total = N * (K / 32);
            const int     g2    = (int) std::min<int64_t>((total + 255) / 256, 65535);
            q8pc_unpack<<<g2, 256, 0, ctx.stream()>>>((const char *) b->data, (const float *) ((const char *) b->data + N * K),
                                                      nat, (int64_t) b->nb[1], (int) (K / 32), (int) (K / 256), N);
        } else {
            q8ip_permute<false><<<grid, 256, 0, ctx.stream()>>>((const char *) b->data, nat, (int64_t) b->nb[1], (int) (b->ne[0] / 256), nchunk);
        }
        CUDA_CHECK(cudaGetLastError());
        }
        s.copy[i]          = *src;
        s.copy[i].data     = nat + ((const char *) src->data - (const char *) b->data);
        s.copy[i].view_src = nullptr;
        s.orig[i]          = src;
        dst->src[i]        = &s.copy[i];
    }
}

void ggml_cuda_q8ip_restore(ggml_tensor * dst, ggml_cuda_q8ip_subst & s) {
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (s.orig[i]) {
            dst->src[i] = s.orig[i];
            s.orig[i]   = nullptr;
        }
    }
}

// AK-BW-27B-ATTN-KV-CONCAT + I8PC/V5I compatibility: a zero-copy row-concat alias (e.g. wqkv_cat = [wq|wk|wv]) is bound
// AFTER load-time in-place packing of wq (and optionally wk, wv). Before graph capture/compute, coalesce any partial
// packed sub-tensors inside [lo, lo + total_bytes) into ONE unified I8PC (unpacking sub-tensors then packing the full
// concat tensor once — idempotent on already-I8PC rows and putting all N row scales at lo + N*K) or ONE unified V5I
// stage-packed tensor (packing only natural gaps). Runs once per concat tensor; steady-state graph replays skip it.
void ggml_cuda_q8ip_prepare_graph(const ggml_cgraph * cgraph, cudaStream_t stream) {
    if (!ggml_cuda_q8ip_any() || cgraph == nullptr) {
        return;
    }
    std::vector<const ggml_tensor *> cands;
    {
        std::lock_guard<std::mutex> lk(q8ip_mu);
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (node == nullptr || node->op != GGML_OP_MUL_MAT) {
                continue;
            }
            const ggml_tensor * s0 = node->src[0];
            if (s0 == nullptr || s0->type != GGML_TYPE_Q8_0 || s0->view_src != nullptr ||
                s0->ne[2] != 1 || s0->ne[3] != 1 || !ggml_is_contiguous(s0) ||
                s0->ne[0] % 256 != 0 || s0->ne[1] % Q8MF_RT != 0 || ((uintptr_t) s0->data) % 16 != 0) {
                continue;
            }
            const size_t total = ggml_nbytes(s0);
            if (!q8mf_size_ok(s0, (int64_t) total)) {
                continue;
            }
            const char * lo = (const char *) s0->data;
            const char * hi = lo + total;
            auto it = q8ip_packed.lower_bound(lo);
            if (it == q8ip_packed.end() || (const char *) it->first >= hi) {
                continue;
            }
            if (it->first == lo && it->second == total) {
                continue;   // already packed as one exact tensor
            }
            bool dup = false;
            for (const ggml_tensor * prev : cands) {
                if (prev->data == s0->data) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                cands.push_back(s0);
            }
        }
    }
    if (cands.empty()) {
        return;
    }

    int n_coal_pc = 0, n_coal_st = 0;
    for (const ggml_tensor * s0 : cands) {
        const char * lo    = (const char *) s0->data;
        const size_t total = ggml_nbytes(s0);
        const char * hi    = lo + total;
        const int64_t K    = s0->ne[0];
        const int64_t N    = s0->ne[1];
        const int64_t nb01 = K / 32 * 34;

        // Safety: refuse coalescing if another node in the same graph reads a strict sub-tensor inside [lo, hi)
        bool sub_used = false;
        for (int i = 0; i < cgraph->n_nodes && !sub_used; ++i) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (!node) continue;
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                const ggml_tensor * sk = node->src[k];
                if (!sk || sk == s0) continue;
                const ggml_tensor * sb = sk->view_src ? sk->view_src : sk;
                if (sb->data >= (const void *) lo && sb->data < (const void *) hi && ggml_nbytes(sb) < total) {
                    sub_used = true;
                    break;
                }
            }
        }
        if (sub_used) {
            continue;
        }

        struct sub_entry {
            char *  ptr;
            size_t  sz;
            bool    is_pc;
            int64_t pc_k;
            int64_t pc_rows;
            bool    is_wp;
        };
        std::vector<sub_entry> subs;
        bool any_pc = false;
        {
            std::lock_guard<std::mutex> lk(q8ip_mu);
            for (auto it = q8ip_packed.lower_bound(lo); it != q8ip_packed.end() && (const char *) it->first < hi; ++it) {
                if ((const char *) it->first + it->second > hi) {
                    subs.clear();
                    break;
                }
                sub_entry e{ (char *) it->first, it->second, false, 0, 0, q8ip_wp.count(it->first) != 0 };
                const auto pit = q8pc_set.find(it->first);
                if (pit != q8pc_set.end()) {
                    e.is_pc   = true;
                    e.pc_k    = pit->second.k;
                    e.pc_rows = pit->second.rows;
                    any_pc    = true;
                }
                subs.push_back(e);
            }
        }
        if (subs.empty()) {
            continue;
        }

        const bool want_pc = any_pc && q8pc_on() && q8pc_shape_ok(s0);
        if (want_pc) {
            for (const auto & e : subs) {
                if (e.is_pc) {
                    q8pc_unpack_inplace(e.ptr, e.pc_rows, e.pc_k, stream);
                } else if (e.is_wp) {
                    ggml_cuda_q8wp_permute_inplace(e.ptr, (int64_t) (e.sz / nb01), K, false, stream);
                } else {
                    q8ip_permute_inplace(e.ptr, (int64_t) (e.sz / nb01), K, false, stream);
                }
            }
            q8pc_pack_inplace((char *) lo, N, K, stream);
            {
                std::lock_guard<std::mutex> lk(q8ip_mu);
                for (const auto & e : subs) {
                    q8pc_set.erase(e.ptr);
                    q8ip_wp.erase(e.ptr);
                    if (q8ip_packed.erase(e.ptr) > 0) {
                        q8ip_count.fetch_sub(1);
                    }
                }
                q8pc_set[lo]    = { s0->buffer, K, N };
                q8ip_packed[lo] = total;
                q8ip_count.fetch_add(1);
            }
            ++n_coal_pc;
        } else {
            const char * cur = lo;
            for (const auto & e : subs) {
                if (e.ptr > cur) {
                    q8ip_permute_inplace((char *) cur, (int64_t) ((e.ptr - cur) / nb01), K, true, stream);
                }
                if (e.is_pc) {
                    q8pc_unpack_inplace(e.ptr, e.pc_rows, e.pc_k, stream);
                    q8ip_permute_inplace(e.ptr, (int64_t) (e.sz / nb01), K, true, stream);
                } else if (e.is_wp) {
                    ggml_cuda_q8wp_permute_inplace(e.ptr, (int64_t) (e.sz / nb01), K, false, stream);
                    q8ip_permute_inplace(e.ptr, (int64_t) (e.sz / nb01), K, true, stream);
                }
                cur = e.ptr + e.sz;
            }
            if (cur < hi) {
                q8ip_permute_inplace((char *) cur, (int64_t) ((hi - cur) / nb01), K, true, stream);
            }
            {
                std::lock_guard<std::mutex> lk(q8ip_mu);
                for (const auto & e : subs) {
                    q8pc_set.erase(e.ptr);
                    q8ip_wp.erase(e.ptr);
                    if (q8ip_packed.erase(e.ptr) > 0) {
                        q8ip_count.fetch_sub(1);
                    }
                }
                q8ip_packed[lo] = total;
                q8ip_count.fetch_add(1);
            }
            ++n_coal_st;
        }
    }
    if (n_coal_pc > 0 || n_coal_st > 0) {
        GGML_LOG_INFO("ggml_cuda_q8ip: coalesced %d I8PC + %d V5I stage-packed concat weight(s) in place\n",
            n_coal_pc, n_coal_st);
        fprintf(stderr, "[ggml_cuda_q8ip] coalesced %d I8PC + %d V5I stage-packed concat weight(s) in place\n",
            n_coal_pc, n_coal_st);
    }
}


// ---------------------------------------------------------------------------------------------------------------------
// DTREE-0-Q8MF-V5 (GGML_HIP_Q8_MF=6, packed layout only; unpacked weights run V3 MF=3): 4 WGs/CU (<= 128 VGPR, 4
// waves/SIMD) persistent balanced-range grid over HALF-TILE units. The in-place packed layout [tile][k-stage][64 rows]
// [272 B] makes rows 0..31 / 32..63 of a stage two contiguous 8704 B blocks, so a unit (half-tile ht, k-stage ks) is one
// contiguous 8704 B range: 544 dwordx4 chunks, thread t loads chunks t, t + 256 (+ t + 512 for t < 32) straight into an
// identical LDS image (no row math). LDS = 8704 B weights + 4608 B q8_1-style int8 activation stage + 2 KiB (dummy commit
// slot / kh-pair reduction) = 15 KiB -> 4 WGs fit the 64 KiB LDS. Wave w = (rg = w & 1: rows 16 rg.., kh = w >> 1: blocks
// 4 kh..4 kh + 3); 2 x mfma_i32_16x16x16i8 per block. P = 2 register stages in flight (118 VGPR, 0 scratch; P = 3/4 hit the
// 128-VGPR cap and spill 32/124 B/lane, so they are not instantiated).
// Tail: no stream-K fixup pass. At a half-tile flush the kh = 1 waves hand their accumulators to kh = 0 through LDS; a
// half-tile owned entirely by this WG is stored, a split one is added with global_atomic_add_f32 into dst, which the
// pre-pass zeroes. Unit order = (ht, ks) flattened, so each WG's weight range is contiguous per half-tile.
// ---------------------------------------------------------------------------------------------------------------------
static const char q8mf6_build_marker[] __attribute__((used)) =
    "ggml-cuda: V5 4-WG/CU half-tile packed Q8_0 small-M kernel (GGML_HIP_Q8_MF=6)";

#define Q8MF6_HB    (32 * Q8MF_ROWB)   // 8704 B: half a packed stage
#define Q8MF6_RED   2048

// Non-blocking last-CTA agent-scope deterministic epilogue for V5 half-tile kernels (q8mf6/q8pc/q8pc_m32):
// Runs AFTER the register-pipelined main loop (zero extra VGPRs in the hot loop; reuses `red` LDS = +0 B LDS).
// Each WG has at most 2 partial half-tiles (htA = u0/S, htB = (u1-1)/S). Stores to `part` are drained across all
// 4 waves via agent-scope release fence + __syncthreads(), then tid==0 increments tickets[ht] with agent-scope
// release. ONLY the unique last-arriving WG acquires (buffer_inv), sums partials in exact ascending WG order
// gg = g0..g1 after acquire fence, optionally multiplies wsc[row], stores `out`, and self-resets tickets[ht]=0.
// WAVE 15C: tid==0/tid==1 issue pA/pB ticket atomics in parallel, self-reset tickets immediately upon winning
// (zero trailing __syncthreads() or s_waitcnt), and use plain cached loads after buffer_wbinvl1_vol acquire fence
// (zero per-iteration s_waitcnt vmcnt(0) inside the partial-sum loop).
template <int MAXM, bool FUSED_SWIGLU = false, bool PAIRED_R64 = false>
static __device__ __forceinline__ void q8mf6_det_epilogue(
        char * __restrict__ red, const float * __restrict__ part, uint32_t * __restrict__ tickets,
        const float * __restrict__ wsc, float * __restrict__ out, const int64_t out_s1,
        const int u0, const int u1, const int S, const int U, const int G, const int M, const int tid) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    if (u0 >= u1) {
        return;
    }
    const int  htA = u0 / S;
    const int  htB = (u1 - 1) / S;
    const bool pA  = (htA * S < u0) || (htA * S + S > u1);
    const bool pB  = (htB != htA) && (htB * S + S > u1);
    if (!pA && !pB) {
        return;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    uint32_t * s_last = (uint32_t *) red;
    if (tid < 2) {
        const bool is_b = (tid == 1);
        const bool do_p = is_b ? pB : pA;
        uint32_t last = 0u;
        if (do_p) {
            const int ht = is_b ? htB : htA;
            const int ts = ht * S;
            const int g0 = q8mf3_owner(ts, U, G);
            const int g1 = q8mf3_owner(ts + S - 1, U, G);
            const uint32_t prev = __hip_atomic_fetch_add(
                &tickets[ht], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (prev == (uint32_t) (g1 - g0)) {
                last = 1u;
                // All other WGs for this half-tile already incremented tickets[ht]; reset immediately for next launch.
                __hip_atomic_store(&tickets[ht], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        s_last[tid] = last;
    }
    __syncthreads();
    if (s_last[0] || s_last[1]) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        constexpr size_t SLOT_STRIDE = (size_t) ((FUSED_SWIGLU || PAIRED_R64) ? 2 : 1) * (size_t) (MAXM * 32);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (!s_last[k]) {
                continue;
            }
            const int ht = (k == 0) ? htA : htB;
            const int ts = ht * S;
            const int g0 = q8mf3_owner(ts, U, G);
            const int g1 = q8mf3_owner(ts + S - 1, U, G);
            for (int e = tid; e < M * 32; e += Q8MF_NT) {
                const int col = e >> 5;
                const int rl  = e & 31;
                const size_t elem_off = (size_t) col * 32 + (size_t) rl;
                if constexpr (FUSED_SWIGLU) {
                    const int row = ht * 32 + rl;
                    float sum_g = 0.0f;
                    float sum_u = 0.0f;
                    if (g1 == g0 + 1) {
                        const int sl0 = (ts < q8mf3_u0(g0,     U, G)) ? 0 : 1;
                        const int sl1 = (ts < q8mf3_u0(g0 + 1, U, G)) ? 0 : 1;
                        const float * p0 = part + ((size_t) g0 * 2 + (size_t) sl0) * SLOT_STRIDE + elem_off;
                        const float * p1 = part + ((size_t) (g0 + 1) * 2 + (size_t) sl1) * SLOT_STRIDE + elem_off;
                        const float g_a = p0[0], u_a = p0[MAXM * 32];
                        const float g_b = p1[0], u_b = p1[MAXM * 32];
                        sum_g = g_a + g_b;
                        sum_u = u_a + u_b;
                    } else {
                        for (int gg = g0; gg <= g1; ++gg) {
                            const int sl = (ts < q8mf3_u0(gg, U, G)) ? 0 : 1;
                            const float * gp = part + ((size_t) gg * 2 + (size_t) sl) * SLOT_STRIDE + elem_off;
                            sum_g += gp[0];
                            sum_u += gp[MAXM * 32];
                        }
                    }
                    out[(int64_t) col * out_s1 + row] = (sum_g / (1.0f + expf(-sum_g))) * sum_u;
                } else if constexpr (PAIRED_R64) {
                    const int row0 = ht * 64 + rl;
                    float sum0 = 0.0f;
                    float sum1 = 0.0f;
                    if (g1 == g0 + 1) {
                        const int sl0 = (ts < q8mf3_u0(g0,     U, G)) ? 0 : 1;
                        const int sl1 = (ts < q8mf3_u0(g0 + 1, U, G)) ? 0 : 1;
                        const float * p0 = part + ((size_t) g0 * 2 + (size_t) sl0) * SLOT_STRIDE + elem_off;
                        const float * p1 = part + ((size_t) (g0 + 1) * 2 + (size_t) sl1) * SLOT_STRIDE + elem_off;
                        sum0 = p0[0]         + p1[0];
                        sum1 = p0[MAXM * 32] + p1[MAXM * 32];
                    } else {
                        for (int gg = g0; gg <= g1; ++gg) {
                            const int sl = (ts < q8mf3_u0(gg, U, G)) ? 0 : 1;
                            const float * gp = part + ((size_t) gg * 2 + (size_t) sl) * SLOT_STRIDE + elem_off;
                            sum0 += gp[0];
                            sum1 += gp[MAXM * 32];
                        }
                    }
                    out[(int64_t) col * out_s1 + row0]      = sum0;
                    out[(int64_t) col * out_s1 + row0 + 32] = sum1;
                } else {
                    const int row = ht * 32 + rl;
                    float sum = 0.0f;
                    if (g1 == g0 + 1) {
                        const int sl0 = (ts < q8mf3_u0(g0,     U, G)) ? 0 : 1;
                        const int sl1 = (ts < q8mf3_u0(g0 + 1, U, G)) ? 0 : 1;
                        const float v0 = part[((size_t) g0 * 2 + (size_t) sl0) * SLOT_STRIDE + elem_off];
                        const float v1 = part[((size_t) (g0 + 1) * 2 + (size_t) sl1) * SLOT_STRIDE + elem_off];
                        sum = v0 + v1;
                    } else {
                        for (int gg = g0; gg <= g1; ++gg) {
                            const int sl = (ts < q8mf3_u0(gg, U, G)) ? 0 : 1;
                            sum += part[((size_t) gg * 2 + (size_t) sl) * SLOT_STRIDE + elem_off];
                        }
                    }
                    if (wsc != nullptr) {
                        sum *= wsc[row];
                    }
                    out[(int64_t) col * out_s1 + row] = sum;
                }
            }
        }
    }
#else
    GGML_UNUSED(red); GGML_UNUSED(part); GGML_UNUSED(tickets); GGML_UNUSED(wsc);
    GGML_UNUSED(out); GGML_UNUSED(out_s1); GGML_UNUSED(u0); GGML_UNUSED(u1);
    GGML_UNUSED(S); GGML_UNUSED(U); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(tid);
#endif
}

template <int P, int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 4)
q8mf6_mul_mat(const char * __restrict__ W, const uint32_t wbytes, const char * __restrict__ act, const uint32_t abytes,
              const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[Q8MF6_HB + Q8MF_A1 + Q8MF6_RED];
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);

    constexpr uint32_t OOB = 0x80000000u;
    const uint32_t vb2 = tid < 32 ? (uint32_t) ((tid + 512) * 16) : OOB;
    uint32_t ab[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok = q < 256 ? 2 * (q % 8) < M : (q < 288 && 4 * ((q - 256) % 4) < M);
        ab[i] = ok ? (uint32_t) (q * 16) : OOB;
    }
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(act, abytes);

    struct regs { q8mf_v4i w[3]; q8mf_v4i a[2]; };
    int ui = u0, iht = u0 / S, iks = u0 - (u0 / S) * S;
    auto issue_next = [&](regs & R) {
        const bool live = ui < u1;
        // unit (ht, ks) at ((ht >> 1) * S + ks) * 17408 + (ht & 1) * 8704
        const uint32_t sw = live ? ((uint32_t) ((iht >> 1) * S + iks) * Q8MF_WSTAGE + (uint32_t) (iht & 1) * Q8MF6_HB) : wbytes;
        const uint32_t sa = live ? (uint32_t) (iks * Q8MF_A1) : abytes;
        R.w[0] = q8mf_buf_x4(wrsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(wrsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        R.w[2] = q8mf_buf_x4(wrsrc, (int) (sw + vb2), 0, AUX);
        R.a[0] = q8mf_buf_x4(arsrc, (int) (sa + ab[0]), 0, 0);
        R.a[1] = q8mf_buf_x4(arsrc, (int) (sa + ab[1]), 0, 0);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };
    char * red   = lds + Q8MF6_HB + Q8MF_A1;   // dummy commit slot (1 KiB) / kh reduction (2 KiB), never live together
    auto commit = [&](const regs & R) {
        *(q8mf_v4i *) (lds + tid * 16)         = R.w[0];
        *(q8mf_v4i *) (lds + (tid + 256) * 16) = R.w[1];
        *(q8mf_v4i *) (tid < 32 ? lds + (tid + 512) * 16 : red + lane * 16) = R.w[2];
        *(q8mf_v4i *) (lds + Q8MF6_HB + tid * 16) = R.a[0];
        *(q8mf_v4i *) (tid < 32 ? lds + Q8MF6_HB + (tid + 256) * 16 : red + lane * 16) = R.a[1];
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto compute = [&]() {
        const char * lw = lds + (16 * rg + j) * Q8MF_ROWB;
        const char * la = lds + Q8MF6_HB;
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int i = 4 * kh + ii;   // parity of i == parity of ii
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
            const float4 da = *(const float4 *) (la + Q8MF_KS * 512 + i * 64 + gq * 16);
            const q8mf_v4i z = {0, 0, 0, 0};
            q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
            s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
            acc[0] += (float) s[0] * (dw * da.x);
            acc[1] += (float) s[1] * (dw * da.y);
            acc[2] += (float) s[2] * (dw * da.z);
            acc[3] += (float) s[3] * (dw * da.w);
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_unit = [&](const int uc) {
        if (cks == S - 1 || uc == u1 - 1) {   // uniform
            float * rf = (float *) red;
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
                const int  ts   = cht * S;
                const bool full = ts >= u0 && ts + S <= u1;
                const int  row  = (cht >> 1) * Q8MF_RT + (cht & 1) * 32 + 16 * rg + j;   // packed => N % 64 == 0
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float v = acc[r] + rf[(rg * 4 + r) * 64 + lane];
                    if (c0 + r < M) {
                        float * o = out + (int64_t) (c0 + r) * out_s1 + row;
                        if (full) {
                            *o = v;
                        } else {
                            unsafeAtomicAdd(o, v);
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
            Q8MF_LDS_BARRIER();
            if (u + jj < u1) {
                compute();
                end_of_unit(u + jj);
            }
            Q8MF_LDS_BARRIER();
        }
        u += P;
    } while (u < u1);
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S); GGML_UNUSED(U);
    GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// Deterministic sibling of q8mf6_mul_mat (preserves q8mf6_mul_mat mangled name & atomic A/B fallback).
static __device__ __forceinline__ int q8mf_quant32(float x, float & d);

template <int P, int AUX, int INLINE_CNT = 0, bool NOSK = false, bool BOUNDED = false>
static __global__ void __launch_bounds__(Q8MF_NT, !NOSK && INLINE_CNT > 4 ? 3 : 4)
q8mf6_mul_mat_det(const char * __restrict__ W, const uint32_t wbytes, const char * __restrict__ act, const uint32_t abytes,
                  const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                  float * __restrict__ part, uint32_t * __restrict__ tickets,
                  const float * __restrict__ src1 = nullptr, const int64_t s1 = 0) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[Q8MF6_HB + Q8MF_A1 + Q8MF6_RED];
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = NOSK ? g * S : (int) (((int64_t) g * U) / G);
    const int u1   = NOSK ? (g + 1) * S : (int) (((int64_t) (g + 1) * U) / G);

    constexpr uint32_t OOB = 0x80000000u;
    const uint32_t vb2 = tid < 32 ? (uint32_t) ((tid + 512) * 16) : OOB;
    uint32_t ab[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok = q < 256 ? 2 * (q % 8) < M : (q < 288 && 4 * ((q - 256) % 4) < M);
        ab[i] = ok ? (uint32_t) (q * 16) : OOB;
    }
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(act, abytes);

    struct regs { q8mf_v4i w[3]; q8mf_v4i a[2]; float x[INLINE_CNT > 0 ? INLINE_CNT : 1]; };
    int ui = u0, iht = NOSK ? g : u0 / S, iks = NOSK ? 0 : u0 - (u0 / S) * S;
    auto issue_next = [&](regs & R) {
        if constexpr (BOUNDED) {
            if (ui >= u1) {
                return;
            }
        }
        const bool live = ui < u1;
        const uint32_t sw = live ? ((uint32_t) ((iht >> 1) * S + iks) * Q8MF_WSTAGE + (uint32_t) (iht & 1) * Q8MF6_HB) : wbytes;
        const uint32_t sa = live ? (uint32_t) (iks * Q8MF_A1) : abytes;
        R.w[0] = q8mf_buf_x4(wrsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(wrsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        R.w[2] = q8mf_buf_x4(wrsrc, (int) (sw + vb2), 0, AUX);
        if constexpr (INLINE_CNT == 0) {
            R.a[0] = q8mf_buf_x4(arsrc, (int) (sa + ab[0]), 0, 0);
            R.a[1] = q8mf_buf_x4(arsrc, (int) (sa + ab[1]), 0, 0);
        } else {
#pragma unroll
            for (int c = 0; c < INLINE_CNT; ++c) {
                R.x[c] = live && c < M ? src1[c * s1 + (int64_t) iks * 256 + tid] : 0.0f;
            }
        }
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };
    char * red = lds + Q8MF6_HB + Q8MF_A1;
    auto commit = [&](const regs & R) {
        *(q8mf_v4i *) (lds + tid * 16)         = R.w[0];
        *(q8mf_v4i *) (lds + (tid + 256) * 16) = R.w[1];
        *(q8mf_v4i *) (tid < 32 ? lds + (tid + 512) * 16 : red + lane * 16) = R.w[2];
        if constexpr (INLINE_CNT == 0) {
            *(q8mf_v4i *) (lds + Q8MF6_HB + tid * 16) = R.a[0];
            *(q8mf_v4i *) (tid < 32 ? lds + Q8MF6_HB + (tid + 256) * 16 : red + lane * 16) = R.a[1];
        } else {
            char * la = lds + Q8MF6_HB;
            const int blk = tid >> 5, i = tid & 31;
#pragma unroll
            for (int c = 0; c < INLINE_CNT; ++c) {
                float d;
                const int q = q8mf_quant32(R.x[c], d);
                la[blk * 512 + ((i / 8) * 16 + c) * 8 + i % 8] = (char) q;
                if (i == 0) {
                    ((float *) (la + Q8MF_KS * 512))[blk * 16 + c] = d;
                }
            }
        }
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto compute = [&]() {
        const char * lw = lds + (16 * rg + j) * Q8MF_ROWB;
        const char * la = lds + Q8MF6_HB;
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
            const float4 da = *(const float4 *) (la + Q8MF_KS * 512 + i * 64 + gq * 16);
            const q8mf_v4i z = {0, 0, 0, 0};
            q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
            s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
            acc[0] += (float) s[0] * (dw * da.x);
            acc[1] += (float) s[1] * (dw * da.y);
            acc[2] += (float) s[2] * (dw * da.z);
            acc[3] += (float) s[3] * (dw * da.w);
            if constexpr (NOSK && INLINE_CNT > 4) {
                asm volatile("" : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]));
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    };

    int cht = NOSK ? g : u0 / S, cks = NOSK ? 0 : u0 - (u0 / S) * S;
    // Preserve Stream-K rounding boundaries inside the owning CTA.
    const int first = NOSK ? q8mf3_owner(u0, U, G) : 0;
    const int last  = NOSK ? q8mf3_owner(u1 - 1, U, G) : 0;
    int owner = first;
    int end = NOSK ? min(u1, q8mf3_u0(owner + 1, U, G)) : u1;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto end_of_unit = [&](const int uc) {
        if (NOSK ? uc == end - 1 : (cks == S - 1 || uc == u1 - 1)) {   // uniform
            float * rf = (float *) red;
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
                const int  ts   = cht * S;
                const bool full = ts >= u0 && ts + S <= u1;
                if constexpr (NOSK) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float v = acc[r] + rf[(rg * 4 + r) * 64 + lane];
                        if (first == last || (last == first + 1 && owner == first)) {
                            sum[r] = v;
                        } else {
                            sum[r] += v;
                        }
                        if (uc == u1 - 1 && c0 + r < M) {
                            out[(int64_t) (c0 + r) * out_s1 + g * 32 + 16 * rg + j] = sum[r];
                        }
                    }
                } else if (full) {
                    const int row = cht * 32 + 16 * rg + j;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float v = acc[r] + rf[(rg * 4 + r) * 64 + lane];
                        if (c0 + r < M) {
                            out[(int64_t) (c0 + r) * out_s1 + row] = v;
                        }
                    }
                } else {
                    const int slot = ts < u0 ? 0 : 1;
                    float * pp = part + ((size_t) g * 2 + (size_t) slot) * (Q8MF_MAXM * 32) + c0 * 32 + 16 * rg + j;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float v = acc[r] + rf[(rg * 4 + r) * 64 + lane];
                        if (c0 + r < M) {
                            __hip_atomic_store(pp + r * 32, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
            }
            if constexpr (NOSK) {
                ++owner;
                end = min(u1, q8mf3_u0(owner + 1, U, G));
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

    if constexpr (INLINE_CNT > 0) {
        // Padded MFMA columns stay zero for every K stage.
        for (int i = tid; i < Q8MF_A1; i += Q8MF_NT) {
            lds[Q8MF6_HB + i] = 0;
        }
        Q8MF_LDS_BARRIER();
    }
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
            if constexpr (BOUNDED) {
                // The whole CTA skips padding; no uninitialized stage reaches LDS.
                if (u + jj >= u1) {
                    break;
                }
            }
            commit(R[jj]);
            if constexpr (NOSK && INLINE_CNT > 0) {
                __builtin_amdgcn_sched_barrier(0);
            }
            issue_next(R[jj]);
            Q8MF_LDS_BARRIER();
            if (u + jj < u1) {
                if constexpr (NOSK) {
                    __builtin_amdgcn_sched_barrier(0);
                }
                compute();
                if constexpr (NOSK) {
                    asm volatile("" : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]));
                    __builtin_amdgcn_sched_barrier(0);
                }
                end_of_unit(u + jj);
            }
            Q8MF_LDS_BARRIER();
        }
        u += P;
    } while (u < u1);

    if constexpr (!NOSK) {
        q8mf6_det_epilogue<Q8MF_MAXM>(red, part, tickets, nullptr, out, out_s1, u0, u1, S, U, G, M, tid);
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S); GGML_UNUSED(U);
    GGML_UNUSED(src1); GGML_UNUSED(s1); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1); GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}


// WAVE 15A (GGML_HIP_Q8_MF6_GLU_M16, default 1): Stream-K fused stage-packed Q8_0 gate+up+SwiGLU for M = 2..16.
// Loads & commits pre-quantized activation tile ONCE per 256-K unit and consumes it against BOTH W_gate and W_up
// (in-order vmcnt ping-pong between Rwg/Ra and Rwu), applying silu(gate)*up directly in registers (full tiles) or
// q8mf6_det_epilogue<Q8MF_MAXM, true> (split tiles). Eliminates 64 q8mf_pre_i8 launches, 64 q8mf6 launches + fences,
// 2x activation L2 reads, and 100% of intermediate gate/up DRAM traffic on 27B pp8/pp16 (DF2 np=1/2).
template <int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 4)
q8mf6_mul_mat_det_glu(const char * __restrict__ W_up, const char * __restrict__ W_gate, const uint32_t wbytes,
                      const char * __restrict__ act, const uint32_t abytes,
                      const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                      float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[Q8MF6_HB + Q8MF_A1 + Q8MF6_RED];
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);
    if (u0 >= u1) {
        return;
    }

    constexpr uint32_t OOB = 0x80000000u;
    const uint32_t vb2 = tid < 32 ? (uint32_t) ((tid + 512) * 16) : OOB;
    uint32_t ab[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok = q < 256 ? 2 * (q % 8) < M : (q < 288 && 4 * ((q - 256) % 4) < M);
        ab[i] = ok ? (uint32_t) (q * 16) : OOB;
    }
    const q8mf_v4i rsrc_gate = q8mf_make_rsrc(W_gate, wbytes);
    const q8mf_v4i rsrc_up   = q8mf_make_rsrc(W_up,   wbytes);
    const q8mf_v4i arsrc     = q8mf_make_rsrc(act,    abytes);

    struct wregs { q8mf_v4i w[3]; };
    struct aregs { q8mf_v4i a[2]; };

    auto issue_w = [&](const q8mf_v4i rsrc, wregs & R, const int ht, const int ks, const bool live) __attribute__((always_inline)) {
        const uint32_t sw = live ? ((uint32_t) ((ht >> 1) * S + ks) * Q8MF_WSTAGE + (uint32_t) (ht & 1) * Q8MF6_HB) : wbytes;
        R.w[0] = q8mf_buf_x4(rsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(rsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        R.w[2] = q8mf_buf_x4(rsrc, (int) (sw + vb2), 0, AUX);
    };
    auto issue_a = [&](aregs & Ra, const int ks, const bool live) __attribute__((always_inline)) {
        const uint32_t sa = live ? (uint32_t) (ks * Q8MF_A1) : abytes;
        Ra.a[0] = q8mf_buf_x4(arsrc, (int) (sa + ab[0]), 0, 0);
        Ra.a[1] = q8mf_buf_x4(arsrc, (int) (sa + ab[1]), 0, 0);
    };

    char * red = lds + Q8MF6_HB + Q8MF_A1;
    auto commit_w = [&](const wregs & R) __attribute__((always_inline)) {
        *(q8mf_v4i *) (lds + tid * 16)         = R.w[0];
        *(q8mf_v4i *) (lds + (tid + 256) * 16) = R.w[1];
        *(q8mf_v4i *) (tid < 32 ? lds + (tid + 512) * 16 : red + lane * 16) = R.w[2];
    };
    auto commit_a = [&](const aregs & Ra) __attribute__((always_inline)) {
        *(q8mf_v4i *) (lds + Q8MF6_HB + tid * 16) = Ra.a[0];
        *(q8mf_v4i *) (tid < 32 ? lds + Q8MF6_HB + (tid + 256) * 16 : red + lane * 16) = Ra.a[1];
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto compute_into = [&](float (&acc)[4]) __attribute__((always_inline)) {
        const char * lw = lds + (16 * rg + j) * Q8MF_ROWB;
        const char * la = lds + Q8MF6_HB;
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
            const float4 da = *(const float4 *) (la + Q8MF_KS * 512 + i * 64 + gq * 16);
            const q8mf_v4i z = {0, 0, 0, 0};
            q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
            s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
            acc[0] += (float) s[0] * (dw * da.x);
            acc[1] += (float) s[1] * (dw * da.y);
            acc[2] += (float) s[2] * (dw * da.z);
            acc[3] += (float) s[3] * (dw * da.w);
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    int nht = cht, nks = cks;
    auto advance_next = [&]() __attribute__((always_inline)) {
        if (++nks == S) {
            nks = 0;
            ++nht;
        }
    };

    wregs Rg, Ru;
    aregs Ra;
    issue_w(rsrc_gate, Rg, nht, nks, true);
    issue_a(Ra, nks, true);
    asm volatile("" ::: "memory");
    issue_w(rsrc_up, Ru, nht, nks, true);
    asm volatile("" ::: "memory");
    advance_next();

    for (int u = u0; u < u1; ++u) {
        const bool next_live = (u + 1) < u1;
        commit_w(Rg);
        commit_a(Ra);
        issue_w(rsrc_gate, Rg, nht, nks, next_live);
        issue_a(Ra, nks, next_live);
        Q8MF_LDS_BARRIER();
        compute_into(acc_g);
        Q8MF_LDS_BARRIER();

        commit_w(Ru);
        issue_w(rsrc_up, Ru, nht, nks, next_live);
        advance_next();
        Q8MF_LDS_BARRIER();
        compute_into(acc_u);

        if (cks == S - 1 || u == u1 - 1) {
            float * rf = (float *) red;
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc_g[r];
                }
            }
            Q8MF_LDS_BARRIER();
            float vg0 = 0.0f, vg1 = 0.0f, vg2 = 0.0f, vg3 = 0.0f;
            if (kh == 0) {
                vg0 = acc_g[0] + rf[(rg * 4 + 0) * 64 + lane];
                vg1 = acc_g[1] + rf[(rg * 4 + 1) * 64 + lane];
                vg2 = acc_g[2] + rf[(rg * 4 + 2) * 64 + lane];
                vg3 = acc_g[3] + rf[(rg * 4 + 3) * 64 + lane];
            }
            Q8MF_LDS_BARRIER();
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc_u[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
                const float vu0 = acc_u[0] + rf[(rg * 4 + 0) * 64 + lane];
                const float vu1 = acc_u[1] + rf[(rg * 4 + 1) * 64 + lane];
                const float vu2 = acc_u[2] + rf[(rg * 4 + 2) * 64 + lane];
                const float vu3 = acc_u[3] + rf[(rg * 4 + 3) * 64 + lane];
                const int  ts   = cht * S;
                const bool full = ts >= u0 && ts + S <= u1;
                if (full) {
                    const int row = cht * 32 + 16 * rg + j;
                    if (c0 + 0 < M) out[(int64_t) (c0 + 0) * out_s1 + row] = (vg0 / (1.0f + expf(-vg0))) * vu0;
                    if (c0 + 1 < M) out[(int64_t) (c0 + 1) * out_s1 + row] = (vg1 / (1.0f + expf(-vg1))) * vu1;
                    if (c0 + 2 < M) out[(int64_t) (c0 + 2) * out_s1 + row] = (vg2 / (1.0f + expf(-vg2))) * vu2;
                    if (c0 + 3 < M) out[(int64_t) (c0 + 3) * out_s1 + row] = (vg3 / (1.0f + expf(-vg3))) * vu3;
                } else {
                    const int slot = ts < u0 ? 0 : 1;
                    constexpr size_t SLOT_STRIDE = (size_t) 2 * (size_t) (Q8MF_MAXM * 32);
                    float * pg = part + ((size_t) g * 2 + (size_t) slot) * SLOT_STRIDE + c0 * 32 + 16 * rg + j;
                    float * pu = pg + Q8MF_MAXM * 32;
                    if (c0 + 0 < M) { pg[0 * 32] = vg0; pu[0 * 32] = vu0; }
                    if (c0 + 1 < M) { pg[1 * 32] = vg1; pu[1 * 32] = vu1; }
                    if (c0 + 2 < M) { pg[2 * 32] = vg2; pu[2 * 32] = vu2; }
                    if (c0 + 3 < M) { pg[3 * 32] = vg3; pu[3 * 32] = vu3; }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc_g[r] = 0.0f;
                acc_u[r] = 0.0f;
            }
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
        Q8MF_LDS_BARRIER();
    }

    q8mf6_det_epilogue<Q8MF_MAXM, true>(red, part, tickets, nullptr, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W_up); GGML_UNUSED(W_gate); GGML_UNUSED(wbytes); GGML_UNUSED(act); GGML_UNUSED(abytes);
    GGML_UNUSED(S); GGML_UNUSED(U); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// WAVE 15B (GGML_HIP_Q8_MF6_GLU_M32, default 1): Stream-K fused stage-packed Q8_0 gate+up+SwiGLU for M = 17..32
// (27B + DF2 np=4 verify at n = 32). Loads & commits BOTH 4.5 KiB act halves (9 KiB) ONCE per 256-K unit and consumes
// them against BOTH W_gate and W_up (3 WGs/CU, 19968 B LDS, <= 168 VGPR, 0 spills, 0 scratch), eliminating 64
// q8mf_pre_i8 launches, 64 q8mf6_m32 launches, 2x activation L2/LDS traffic, and 285 MB of intermediate gate/up DRAM.
template <int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 3)
q8mf6_mul_mat_det_glu_m32(const char * __restrict__ W_up, const char * __restrict__ W_gate, const uint32_t wbytes,
                          const char * __restrict__ act, const uint32_t abytes,
                          const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                          float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[Q8MF6_HB + 2 * Q8MF_A1 + Q8MF6_RED];   // 19968 B
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);
    if (u0 >= u1) {
        return;
    }

    constexpr uint32_t OOB = 0x80000000u;
    const uint32_t vb2 = tid < 32 ? (uint32_t) ((tid + 512) * 16) : OOB;
    uint32_t ab0[2], ab1[2];
    const int M1 = M - Q8MF_MAXM;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok0 = q < 256 ? 2 * (q % 8) < M  : (q < 288 && 4 * ((q - 256) % 4) < M);
        const bool ok1 = q < 256 ? 2 * (q % 8) < M1 : (q < 288 && 4 * ((q - 256) % 4) < M1);
        ab0[i] = ok0 ? (uint32_t) (q * 16) : OOB;
        ab1[i] = ok1 ? (uint32_t) (q * 16) + (uint32_t) S * Q8MF_A1 : OOB;
    }
    const q8mf_v4i rsrc_gate = q8mf_make_rsrc(W_gate, wbytes);
    const q8mf_v4i rsrc_up   = q8mf_make_rsrc(W_up,   wbytes);
    const q8mf_v4i arsrc     = q8mf_make_rsrc(act,    abytes);

    struct wregs { q8mf_v4i w[3]; };
    q8mf_v4i H0a, H0b, H1a, H1b;

    auto issue_w = [&](const q8mf_v4i rsrc, wregs & R, const int ht, const int ks, const bool live) __attribute__((always_inline)) {
        const uint32_t sw = live ? ((uint32_t) ((ht >> 1) * S + ks) * Q8MF_WSTAGE + (uint32_t) (ht & 1) * Q8MF6_HB) : wbytes;
        R.w[0] = q8mf_buf_x4(rsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(rsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        R.w[2] = q8mf_buf_x4(rsrc, (int) (sw + vb2), 0, AUX);
    };
    auto issue_a = [&](const int ks, const bool live) __attribute__((always_inline)) {
        const uint32_t sa = live ? (uint32_t) (ks * Q8MF_A1) : abytes;
        H0a = q8mf_buf_x4(arsrc, (int) (sa + ab0[0]), 0, 0);
        H0b = q8mf_buf_x4(arsrc, (int) (sa + ab0[1]), 0, 0);
        H1a = q8mf_buf_x4(arsrc, (int) (sa + ab1[0]), 0, 0);
        H1b = q8mf_buf_x4(arsrc, (int) (sa + ab1[1]), 0, 0);
    };

    char * red = lds + Q8MF6_HB + 2 * Q8MF_A1;
    auto commit_w = [&](const wregs & R) __attribute__((always_inline)) {
        *(q8mf_v4i *) (lds + tid * 16)         = R.w[0];
        *(q8mf_v4i *) (lds + (tid + 256) * 16) = R.w[1];
        *(q8mf_v4i *) (tid < 32 ? lds + (tid + 512) * 16 : red + lane * 16) = R.w[2];
    };
    auto commit_a = [&]() __attribute__((always_inline)) {
        char * a0 = lds + Q8MF6_HB;
        char * a1 = lds + Q8MF6_HB + Q8MF_A1;
        *(q8mf_v4i *) (a0 + tid * 16) = H0a;
        *(q8mf_v4i *) (tid < 32 ? a0 + (tid + 256) * 16 : red + lane * 16) = H0b;
        *(q8mf_v4i *) (a1 + tid * 16) = H1a;
        *(q8mf_v4i *) (tid < 32 ? a1 + (tid + 256) * 16 : red + lane * 16) = H1b;
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto compute_into = [&](float (&a0)[4], float (&a1)[4]) __attribute__((always_inline)) {
        const char * lw  = lds + (16 * rg + j) * Q8MF_ROWB;
        const char * la0 = lds + Q8MF6_HB;
        const char * la1 = lds + Q8MF6_HB + Q8MF_A1;
#pragma unroll 2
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
            const float  dw  = __half2float(*(const __half *) (lw + 34 * i));
            const q8mf_v4i z = {0, 0, 0, 0};
            {
                const int2   a  = *(const int2 *) (la0 + i * 512 + lane * 8);
                const float4 da = *(const float4 *) (la0 + Q8MF_KS * 512 + i * 64 + gq * 16);
                q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
                s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
                a0[0] += (float) s[0] * (dw * da.x);
                a0[1] += (float) s[1] * (dw * da.y);
                a0[2] += (float) s[2] * (dw * da.z);
                a0[3] += (float) s[3] * (dw * da.w);
            }
            {
                const int2   a  = *(const int2 *) (la1 + i * 512 + lane * 8);
                const float4 da = *(const float4 *) (la1 + Q8MF_KS * 512 + i * 64 + gq * 16);
                q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
                s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
                a1[0] += (float) s[0] * (dw * da.x);
                a1[1] += (float) s[1] * (dw * da.y);
                a1[2] += (float) s[2] * (dw * da.z);
                a1[3] += (float) s[3] * (dw * da.w);
            }
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    int nht = cht, nks = cks;
    auto advance_next = [&]() __attribute__((always_inline)) {
        if (++nks == S) {
            nks = 0;
            ++nht;
        }
    };

    // Single shared weight-register buffer Rw (never live for gate and up simultaneously -> -12 VGPR -> <=168 VGPR, occ=3!):
    // W_up(u) overlaps compute_into(acc_g), and act(u+1)+W_gate(u+1) overlap compute_into(acc_u) (16 MFMAs each).
    wregs Rw;
    issue_a(nks, true);
    issue_w(rsrc_gate, Rw, nht, nks, true);
    asm volatile("" ::: "memory");
    advance_next();

    auto flush_half = [&](float (&ag)[4], float (&au)[4], const int col_base, const int ts, const bool full, const int row) __attribute__((always_inline)) {
        float * rf = (float *) red;
        if (kh == 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                rf[(rg * 4 + r) * 64 + lane] = ag[r];
            }
        }
        Q8MF_LDS_BARRIER();
        float vg0 = 0.0f, vg1 = 0.0f, vg2 = 0.0f, vg3 = 0.0f;
        if (kh == 0) {
            vg0 = ag[0] + rf[(rg * 4 + 0) * 64 + lane];
            vg1 = ag[1] + rf[(rg * 4 + 1) * 64 + lane];
            vg2 = ag[2] + rf[(rg * 4 + 2) * 64 + lane];
            vg3 = ag[3] + rf[(rg * 4 + 3) * 64 + lane];
        }
        Q8MF_LDS_BARRIER();
        if (kh == 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                rf[(rg * 4 + r) * 64 + lane] = au[r];
            }
        }
        Q8MF_LDS_BARRIER();
        if (kh == 0) {
            const float vu0 = au[0] + rf[(rg * 4 + 0) * 64 + lane];
            const float vu1 = au[1] + rf[(rg * 4 + 1) * 64 + lane];
            const float vu2 = au[2] + rf[(rg * 4 + 2) * 64 + lane];
            const float vu3 = au[3] + rf[(rg * 4 + 3) * 64 + lane];
            const int cb = col_base + c0;
            if (full) {
                if (cb + 0 < M) out[(int64_t) (cb + 0) * out_s1 + row] = (vg0 / (1.0f + expf(-vg0))) * vu0;
                if (cb + 1 < M) out[(int64_t) (cb + 1) * out_s1 + row] = (vg1 / (1.0f + expf(-vg1))) * vu1;
                if (cb + 2 < M) out[(int64_t) (cb + 2) * out_s1 + row] = (vg2 / (1.0f + expf(-vg2))) * vu2;
                if (cb + 3 < M) out[(int64_t) (cb + 3) * out_s1 + row] = (vg3 / (1.0f + expf(-vg3))) * vu3;
            } else {
                const int slot = ts < u0 ? 0 : 1;
                constexpr size_t HALF_STRIDE = (size_t) (2 * Q8MF_MAXM * 32);
                constexpr size_t SLOT_STRIDE = (size_t) 2 * HALF_STRIDE;
                float * pg = part + ((size_t) g * 2 + (size_t) slot) * SLOT_STRIDE + (size_t) cb * 32 + 16 * rg + j;
                float * pu = pg + HALF_STRIDE;
                if (cb + 0 < M) { pg[0 * 32] = vg0; pu[0 * 32] = vu0; }
                if (cb + 1 < M) { pg[1 * 32] = vg1; pu[1 * 32] = vu1; }
                if (cb + 2 < M) { pg[2 * 32] = vg2; pu[2 * 32] = vu2; }
                if (cb + 3 < M) { pg[3 * 32] = vg3; pu[3 * 32] = vu3; }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            ag[r] = 0.0f;
            au[r] = 0.0f;
        }
    };

    for (int u = u0; u < u1; ++u) {
        const bool next_live = (u + 1) < u1;
        commit_w(Rw);
        commit_a();
        issue_w(rsrc_up, Rw, cht, cks, true);
        Q8MF_LDS_BARRIER();
        compute_into(acc_g0, acc_g1);
        Q8MF_LDS_BARRIER();

        commit_w(Rw);
        issue_a(nks, next_live);
        issue_w(rsrc_gate, Rw, nht, nks, next_live);
        advance_next();
        Q8MF_LDS_BARRIER();
        compute_into(acc_u0, acc_u1);

        if (cks == S - 1 || u == u1 - 1) {
            const int  ts   = cht * S;
            const bool full = ts >= u0 && ts + S <= u1;
            const int  row  = cht * 32 + 16 * rg + j;
            flush_half(acc_g0, acc_u0, 0,         ts, full, row);
            Q8MF_LDS_BARRIER();
            flush_half(acc_g1, acc_u1, Q8MF_MAXM, ts, full, row);
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
        Q8MF_LDS_BARRIER();
    }

    q8mf6_det_epilogue<2 * Q8MF_MAXM, true>(red, part, tickets, nullptr, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W_up); GGML_UNUSED(W_gate); GGML_UNUSED(wbytes); GGML_UNUSED(act); GGML_UNUSED(abytes);
    GGML_UNUSED(S); GGML_UNUSED(U); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// WAVE 18A-M32 (GGML_HIP_Q8_MF6_R64_M32, default 1): 64-row paired stage-packed Q8_0 Stream-K MFMA for M = 17..32.
// Single shared weight register buffer Rw (128 VGPR, occ=3, 0 spills, 19968 B LDS) loading 9 KiB activations ONCE per 64 rows.
template <int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 3)
q8mf6_mul_mat_det_r64_m32(const char * __restrict__ W, const uint32_t wbytes,
                          const char * __restrict__ act, const uint32_t abytes,
                          const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                          float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[Q8MF6_HB + 2 * Q8MF_A1 + Q8MF6_RED];
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);
    if (u0 >= u1) {
        return;
    }

    constexpr uint32_t OOB = 0x80000000u;
    const uint32_t vb2 = tid < 32 ? (uint32_t) ((tid + 512) * 16) : OOB;
    uint32_t ab0[2], ab1[2];
    const int M1 = M - Q8MF_MAXM;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok0 = q < 256 ? 2 * (q % 8) < M  : (q < 288 && 4 * ((q - 256) % 4) < M);
        const bool ok1 = q < 256 ? 2 * (q % 8) < M1 : (q < 288 && 4 * ((q - 256) % 4) < M1);
        ab0[i] = ok0 ? (uint32_t) (q * 16) : OOB;
        ab1[i] = ok1 ? (uint32_t) (q * 16) + (uint32_t) S * Q8MF_A1 : OOB;
    }
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W,   wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(act, abytes);

    struct wregs { q8mf_v4i w[3]; };
    q8mf_v4i H0a, H0b, H1a, H1b;

    auto issue_w = [&](wregs & R, const int ft, const int ks, const int half, const bool live) __attribute__((always_inline)) {
        const uint32_t sw = live ? ((uint32_t) (ft * S + ks) * Q8MF_WSTAGE + (uint32_t) half * Q8MF6_HB) : wbytes;
        R.w[0] = q8mf_buf_x4(wrsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(wrsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        R.w[2] = q8mf_buf_x4(wrsrc, (int) (sw + vb2), 0, AUX);
    };
    auto issue_a = [&](const int ks, const bool live) __attribute__((always_inline)) {
        const uint32_t sa = live ? (uint32_t) (ks * Q8MF_A1) : abytes;
        H0a = q8mf_buf_x4(arsrc, (int) (sa + ab0[0]), 0, 0);
        H0b = q8mf_buf_x4(arsrc, (int) (sa + ab0[1]), 0, 0);
        H1a = q8mf_buf_x4(arsrc, (int) (sa + ab1[0]), 0, 0);
        H1b = q8mf_buf_x4(arsrc, (int) (sa + ab1[1]), 0, 0);
    };

    char * red = lds + Q8MF6_HB + 2 * Q8MF_A1;
    auto commit_w = [&](const wregs & R) __attribute__((always_inline)) {
        *(q8mf_v4i *) (lds + tid * 16)         = R.w[0];
        *(q8mf_v4i *) (lds + (tid + 256) * 16) = R.w[1];
        *(q8mf_v4i *) (tid < 32 ? lds + (tid + 512) * 16 : red + lane * 16) = R.w[2];
    };
    auto commit_a = [&]() __attribute__((always_inline)) {
        char * a0 = lds + Q8MF6_HB;
        char * a1 = lds + Q8MF6_HB + Q8MF_A1;
        *(q8mf_v4i *) (a0 + tid * 16) = H0a;
        *(q8mf_v4i *) (tid < 32 ? a0 + (tid + 256) * 16 : red + lane * 16) = H0b;
        *(q8mf_v4i *) (a1 + tid * 16) = H1a;
        *(q8mf_v4i *) (tid < 32 ? a1 + (tid + 256) * 16 : red + lane * 16) = H1b;
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc0_0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc0_1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1_0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1_1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto compute_into = [&](float (&a0)[4], float (&a1)[4]) __attribute__((always_inline)) {
        const char * lw  = lds + (16 * rg + j) * Q8MF_ROWB;
        const char * la0 = lds + Q8MF6_HB;
        const char * la1 = lds + Q8MF6_HB + Q8MF_A1;
#pragma unroll 2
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
            const float  dw  = __half2float(*(const __half *) (lw + 34 * i));
            const q8mf_v4i z = {0, 0, 0, 0};
            {
                const int2   a  = *(const int2 *) (la0 + i * 512 + lane * 8);
                const float4 da = *(const float4 *) (la0 + Q8MF_KS * 512 + i * 64 + gq * 16);
                q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
                s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
                a0[0] += (float) s[0] * (dw * da.x);
                a0[1] += (float) s[1] * (dw * da.y);
                a0[2] += (float) s[2] * (dw * da.z);
                a0[3] += (float) s[3] * (dw * da.w);
            }
            {
                const int2   a  = *(const int2 *) (la1 + i * 512 + lane * 8);
                const float4 da = *(const float4 *) (la1 + Q8MF_KS * 512 + i * 64 + gq * 16);
                q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
                s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
                a1[0] += (float) s[0] * (dw * da.x);
                a1[1] += (float) s[1] * (dw * da.y);
                a1[2] += (float) s[2] * (dw * da.z);
                a1[3] += (float) s[3] * (dw * da.w);
            }
        }
    };

    int cft = u0 / S, cks = u0 - (u0 / S) * S;
    int nft = cft, nks = cks;
    auto advance_next = [&]() __attribute__((always_inline)) {
        if (++nks == S) {
            nks = 0;
            ++nft;
        }
    };

    wregs Rw;
    issue_a(nks, true);
    issue_w(Rw, nft, nks, 0, true);
    asm volatile("" ::: "memory");
    advance_next();

    auto flush_half = [&](float (&a0)[4], float (&a1)[4], const int col_base, const int ts, const bool full, const int row0) __attribute__((always_inline)) {
        float * rf = (float *) red;
        const int cb = col_base + c0;
        const int slot = ts < u0 ? 0 : 1;
        constexpr size_t HALF_STRIDE = (size_t) (2 * Q8MF_MAXM * 32);
        constexpr size_t SLOT_STRIDE = (size_t) 2 * HALF_STRIDE;
        float * p0 = part + ((size_t) g * 2 + (size_t) slot) * SLOT_STRIDE + (size_t) cb * 32 + 16 * rg + j;
        if (kh == 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                rf[(rg * 4 + r) * 64 + lane] = a0[r];
            }
        }
        Q8MF_LDS_BARRIER();
        if (kh == 0) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float v = a0[r] + rf[(rg * 4 + r) * 64 + lane];
                if (cb + r < M) {
                    if (full) {
                        out[(int64_t) (cb + r) * out_s1 + row0] = v;
                    } else {
                        __hip_atomic_store(p0 + r * 32, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
        Q8MF_LDS_BARRIER();
        if (kh == 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                rf[(rg * 4 + r) * 64 + lane] = a1[r];
            }
        }
        Q8MF_LDS_BARRIER();
        if (kh == 0) {
            float * p1 = p0 + HALF_STRIDE;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float v = a1[r] + rf[(rg * 4 + r) * 64 + lane];
                if (cb + r < M) {
                    if (full) {
                        out[(int64_t) (cb + r) * out_s1 + row0 + 32] = v;
                    } else {
                        __hip_atomic_store(p1 + r * 32, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            a0[r] = 0.0f;
            a1[r] = 0.0f;
        }
    };

    for (int u = u0; u < u1; ++u) {
        const bool next_live = (u + 1) < u1;
        commit_w(Rw);
        commit_a();
        issue_w(Rw, cft, cks, 1, true);
        Q8MF_LDS_BARRIER();
        compute_into(acc0_0, acc0_1);
        Q8MF_LDS_BARRIER();

        commit_w(Rw);
        issue_a(nks, next_live);
        issue_w(Rw, nft, nks, 0, next_live);
        advance_next();
        Q8MF_LDS_BARRIER();
        compute_into(acc1_0, acc1_1);

        if (cks == S - 1 || u == u1 - 1) {
            const int  ts   = cft * S;
            const bool full = ts >= u0 && ts + S <= u1;
            const int  row0 = cft * 64 + 16 * rg + j;
            flush_half(acc0_0, acc1_0, 0,         ts, full, row0);
            Q8MF_LDS_BARRIER();
            flush_half(acc0_1, acc1_1, Q8MF_MAXM, ts, full, row0);
        }
        if (++cks == S) {
            cks = 0;
            ++cft;
        }
        Q8MF_LDS_BARRIER();
    }

    q8mf6_det_epilogue<2 * Q8MF_MAXM, false, true>(red, part, tickets, nullptr, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(act); GGML_UNUSED(abytes);
    GGML_UNUSED(S); GGML_UNUSED(U); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// ---------------------------------------------------------------------------------------------------------------------
// PRIZE-2 (GGML_HIP_Q8_MF6_M32, default 1): M = 17..32 on the stage-packed Q8_0 layout (27B + DF2 np=4 verify at n = 32).
// Each 8.7 KB weight half-tile is streamed from HBM ONCE and consumed against BOTH activation column halves (pre-pass layout:
// cols 0..15 at tile 0, cols 16..31 at tile 1; act = 2 * S * Q8MF_A1 B). Round 2: __launch_bounds__(256, 3) (<= 168 VGPR, 0
// spills) and BOTH 4.5 KiB act halves resident in LDS at once: 8704 + 2 * 4608 + 2048 = 19968 B <= 65536 / 3 -> 3 WGs/CU.
// Per unit: commit W + act0 + act1 -> ONE compute barrier -> 8 MFMA/block (weights read once from LDS) -> ONE reuse barrier
// (2 barriers/unit instead of 4; the flush adds its own). P = 2 weight-only register ring; both halves' act registers (16
// VGPR) are issued one stage ahead BEFORE the weight reload so the in-order vmcnt wait never drains the freshest weights.
// The det epilogue reduces 2 * Q8MF_MAXM columns (part stride 2 * 16 * 32 floats per slot).
// ---------------------------------------------------------------------------------------------------------------------
template <int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 3)
q8mf6_mul_mat_det_m32(const char * __restrict__ W, const uint32_t wbytes, const char * __restrict__ act, const uint32_t abytes,
                      const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                      float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[Q8MF6_HB + 2 * Q8MF_A1 + Q8MF6_RED];   // 19968 B
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);

    constexpr uint32_t OOB = 0x80000000u;
    const uint32_t vb2 = tid < 32 ? (uint32_t) ((tid + 512) * 16) : OOB;
    uint32_t ab0[2], ab1[2];
    const int M1 = M - Q8MF_MAXM;   // >= 1
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok0 = q < 256 ? 2 * (q % 8) < M  : (q < 288 && 4 * ((q - 256) % 4) < M);
        const bool ok1 = q < 256 ? 2 * (q % 8) < M1 : (q < 288 && 4 * ((q - 256) % 4) < M1);
        ab0[i] = ok0 ? (uint32_t) (q * 16) : OOB;
        ab1[i] = ok1 ? (uint32_t) (q * 16) + (uint32_t) S * Q8MF_A1 : OOB;
    }
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(act, abytes);

    struct w_regs { q8mf_v4i w[3]; };
    int ui = u0, iht = u0 / S, iks = u0 - (u0 / S) * S;   // weight issue cursor
    int ua = u0, aks = iks;                                // activation issue cursor
    auto issue_w = [&](w_regs & R) {
        const bool live = ui < u1;
        const uint32_t sw = live ? ((uint32_t) ((iht >> 1) * S + iks) * Q8MF_WSTAGE + (uint32_t) (iht & 1) * Q8MF6_HB) : wbytes;
        R.w[0] = q8mf_buf_x4(wrsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(wrsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        R.w[2] = q8mf_buf_x4(wrsrc, (int) (sw + vb2), 0, AUX);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };
    q8mf_v4i H0a, H0b, H1a, H1b;
    auto issue_a = [&]() {
        const bool live = ua < u1;
        const uint32_t sa = live ? (uint32_t) (aks * Q8MF_A1) : abytes;
        H0a = q8mf_buf_x4(arsrc, (int) (sa + ab0[0]), 0, 0);
        H0b = q8mf_buf_x4(arsrc, (int) (sa + ab0[1]), 0, 0);
        H1a = q8mf_buf_x4(arsrc, (int) (sa + ab1[0]), 0, 0);
        H1b = q8mf_buf_x4(arsrc, (int) (sa + ab1[1]), 0, 0);
        ++ua;
        if (++aks == S) {
            aks = 0;
        }
    };
    char * red = lds + Q8MF6_HB + 2 * Q8MF_A1;
    auto commit_w = [&](const w_regs & R) {
        *(q8mf_v4i *) (lds + tid * 16)         = R.w[0];
        *(q8mf_v4i *) (lds + (tid + 256) * 16) = R.w[1];
        *(q8mf_v4i *) (tid < 32 ? lds + (tid + 512) * 16 : red + lane * 16) = R.w[2];
    };
    // act half h at lds + HB + h * A1 (chunks 0..255 by tid, chunks 256..287 by tid < 32; others -> dummy slot in `red`)
    auto commit_a = [&]() {
        char * a0 = lds + Q8MF6_HB;
        char * a1 = lds + Q8MF6_HB + Q8MF_A1;
        *(q8mf_v4i *) (a0 + tid * 16) = H0a;
        *(q8mf_v4i *) (tid < 32 ? a0 + (tid + 256) * 16 : red + lane * 16) = H0b;
        *(q8mf_v4i *) (a1 + tid * 16) = H1a;
        *(q8mf_v4i *) (tid < 32 ? a1 + (tid + 256) * 16 : red + lane * 16) = H1b;
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto compute = [&]() {
        const char * lw  = lds + (16 * rg + j) * Q8MF_ROWB;
        const char * la0 = lds + Q8MF6_HB;
        const char * la1 = lds + Q8MF6_HB + Q8MF_A1;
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
            const float  dw  = __half2float(*(const __half *) (lw + 34 * i));
            const q8mf_v4i z = {0, 0, 0, 0};
            {
                const int2   a  = *(const int2 *) (la0 + i * 512 + lane * 8);
                const float4 da = *(const float4 *) (la0 + Q8MF_KS * 512 + i * 64 + gq * 16);
                q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
                s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
                acc0[0] += (float) s[0] * (dw * da.x);
                acc0[1] += (float) s[1] * (dw * da.y);
                acc0[2] += (float) s[2] * (dw * da.z);
                acc0[3] += (float) s[3] * (dw * da.w);
            }
            {
                const int2   a  = *(const int2 *) (la1 + i * 512 + lane * 8);
                const float4 da = *(const float4 *) (la1 + Q8MF_KS * 512 + i * 64 + gq * 16);
                q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, w0, z, 0, 0, 0);
                s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, w1, s, 0, 0, 0);
                acc1[0] += (float) s[0] * (dw * da.x);
                acc1[1] += (float) s[1] * (dw * da.y);
                acc1[2] += (float) s[2] * (dw * da.z);
                acc1[3] += (float) s[3] * (dw * da.w);
            }
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_unit = [&](const int uc) {
        if (cks == S - 1 || uc == u1 - 1) {   // uniform
            float * rf = (float *) red;
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc0[r];
                }
            }
            Q8MF_LDS_BARRIER();
            float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (kh == 0) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    v0[r] = acc0[r] + rf[(rg * 4 + r) * 64 + lane];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc1[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
                const int  ts   = cht * S;
                const bool full = ts >= u0 && ts + S <= u1;
                const int  slot = ts < u0 ? 0 : 1;
                const int  row  = cht * 32 + 16 * rg + j;
                float * pp0 = part + ((size_t) g * 2 + (size_t) slot) * (2 * Q8MF_MAXM * 32) + c0 * 32 + 16 * rg + j;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float v1 = acc1[r] + rf[(rg * 4 + r) * 64 + lane];
                    if (full) {
                        if (c0 + r < M) {
                            out[(int64_t) (c0 + r) * out_s1 + row] = v0[r];
                        }
                        if (Q8MF_MAXM + c0 + r < M) {
                            out[(int64_t) (Q8MF_MAXM + c0 + r) * out_s1 + row] = v1;
                        }
                    } else {
                        if (c0 + r < M) {
                            __hip_atomic_store(pp0 + r * 32, v0[r], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                        if (Q8MF_MAXM + c0 + r < M) {
                            __hip_atomic_store(pp0 + (Q8MF_MAXM + r) * 32, v1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc0[r] = 0.0f;
                acc1[r] = 0.0f;
            }
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
    };

    w_regs R[2];
    issue_a();   // act(u0) first, then 2 weight stages
    asm volatile("" ::: "memory");
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
        issue_w(R[jj]);
        asm volatile("" ::: "memory");
    }
    int u = u0;
    do {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            commit_w(R[jj]);
            commit_a();
            issue_a();               // act(next), both halves, BEFORE the weight reload (vmcnt order)
            issue_w(R[jj]);
            Q8MF_LDS_BARRIER();      // barrier 1/2: W + act0 + act1 resident
            if (u + jj < u1) {
                compute();
                end_of_unit(u + jj);
            }
            Q8MF_LDS_BARRIER();      // barrier 2/2: LDS free for the next commit
        }
        u += 2;
    } while (u < u1);

    q8mf6_det_epilogue<2 * Q8MF_MAXM>(red, part, tickets, nullptr, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S); GGML_UNUSED(U);
    GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1); GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// ---------------------------------------------------------------------------------------------------------------------
// PRIZE-2 R2 (GGML_HIP_Q8_MF6_INLINE, default 1): INLINE-QUANTIZING small-M kernels. No q8mf_pre_i8 launch, no act pool:
// each unit's 256 activation floats per column (src1 + c * s1 + iks * 256 + tid; block b = tid >> 5, element i = tid & 31)
// are loaded one stage ahead with the weights, quantized in registers with q8mf_pre_i8's exact formula (32-lane amax,
// d = amax / 127, q = roundf(x / d)) and written to a small LDS act image, then one compute barrier. LDS is ~9.5 / 12.3 KB so
// 6 / 5 WGs/CU fit. Same unit order, flush order, kh0 + kh1 add and det epilogue as q8mf6_mul_mat_det -> per-column float
// arithmetic is bit-identical to the MFMA path (integer block sums are exact; float accumulate order is unchanged).
// ---------------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ float q8mf_amax32(float amax) {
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
    return amax;
}

// bit-identical to q8mf_pre_i8's quantization of one element (x) of a 32-element block; d = block scale
static __device__ __forceinline__ int q8mf_quant32(const float x, float & d) {
    const float amax = q8mf_amax32(fabsf(x));
    d = amax / 127.0f;
    return !(d > 0.0f) ? 0 : (int) roundf(x / d);
}

#define Q8MF6_IN1_ACT 512    // 256 B int8 [8 blk][32] + 32 B f32 scale [8 blk], padded
#define Q8MF6_IN1_RED 256

// M == 1 (27B decode). Wave (rg = w & 1: rows 16 rg.., kh = w >> 1: blocks 4 kh..4 kh + 3). Lane (j = lane >> 2: row 16 rg + j,
// gq = lane & 3: weight bytes 8 gq..8 gq + 7 of each block). Per block: two sdot4, quad-DPP integer sum over gq (exact, so the
// float chain below is the MFMA path's), acc += (float) s * (dw * da). No MFMA, 1 float acc.
// FUSED_SILU: act = silu(src1) * src1_gate (q8mf_pre_i8's G2 expression, bit-identical). Pipeline depth is fixed at 2 (P=3 regressed tg64).
template <int AUX, bool FUSED_SILU>
static __global__ void __launch_bounds__(Q8MF_NT, 6)
q8mf6_inline_m1(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ src1,
                const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                float * __restrict__ part, uint32_t * __restrict__ tickets, const float * __restrict__ src1_gate = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[Q8MF6_HB + Q8MF6_IN1_ACT + Q8MF6_IN1_RED];   // 9472 B
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);

    constexpr uint32_t OOB = 0x80000000u;
    const uint32_t vb2 = tid < 32 ? (uint32_t) ((tid + 512) * 16) : OOB;
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);

    char * la  = lds + Q8MF6_HB;                    // [8 blk][32 B] int8
    char * lda = lds + Q8MF6_HB + 256;              // [8 blk] f32
    char * red = lds + Q8MF6_HB + Q8MF6_IN1_ACT;    // 256 B: kh reduction (32 floats) / epilogue tickets

    struct regs { q8mf_v4i w[3]; float x; };
    int ui = u0, iht = u0 / S, iks = u0 - (u0 / S) * S;
    auto issue_next = [&](regs & R) {
        const bool live = ui < u1;
        float x = 0.0f;
        if (live) {
            const float yv = src1[(int64_t) iks * 256 + tid];
            if (FUSED_SILU) {
                x = (yv / (1.0f + expf(-yv))) * src1_gate[(int64_t) iks * 256 + tid];
            } else {
                x = yv;
            }
        }
        R.x = x;
        const uint32_t sw = live ? ((uint32_t) ((iht >> 1) * S + iks) * Q8MF_WSTAGE + (uint32_t) (iht & 1) * Q8MF6_HB) : wbytes;
        R.w[0] = q8mf_buf_x4(wrsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(wrsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        R.w[2] = q8mf_buf_x4(wrsrc, (int) (sw + vb2), 0, AUX);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };
    auto commit = [&](const regs & R) {
        *(q8mf_v4i *) (lds + tid * 16)         = R.w[0];
        *(q8mf_v4i *) (lds + (tid + 256) * 16) = R.w[1];
        if (tid < 32) {
            *(q8mf_v4i *) (lds + (tid + 512) * 16) = R.w[2];
        }
        float d;
        const int q = q8mf_quant32(R.x, d);
        la[tid] = (char) q;                         // block tid >> 5, element tid & 31
        if ((tid & 31) == 0) {
            ((float *) lda)[tid >> 5] = d;
        }
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane >> 2;
    const int gq = lane & 3;
    float acc = 0.0f;
    auto compute = [&]() {
        const char * lw = lds + (16 * rg + j) * Q8MF_ROWB;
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
            const float dw = __half2float(*(const __half *) (lw + 34 * i));
            const int2  a  = *(const int2 *) (la + i * 32 + 8 * gq);
            const float da = ((const float *) lda)[i];
            int s = ggml_cuda_dp4a(w0, a.x, 0);
            s     = ggml_cuda_dp4a(w1, a.y, s);
            s += __builtin_amdgcn_mov_dpp(s, 0xB1, 0xF, 0xF, false);   // quad_perm [1,0,3,2]
            s += __builtin_amdgcn_mov_dpp(s, 0x4E, 0xF, 0xF, false);   // quad_perm [2,3,0,1]
            acc += (float) s * (dw * da);
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_unit = [&](const int uc) {
        if (cks == S - 1 || uc == u1 - 1) {   // uniform
            float * rf = (float *) red;
            if (kh == 1 && gq == 0) {
                rf[16 * rg + j] = acc;
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0 && gq == 0) {
                const int  ts   = cht * S;
                const bool full = ts >= u0 && ts + S <= u1;
                const float v   = acc + rf[16 * rg + j];
                if (full) {
                    out[cht * 32 + 16 * rg + j] = v;
                } else {
                    const int slot = ts < u0 ? 0 : 1;
                    __hip_atomic_store(part + ((size_t) g * 2 + (size_t) slot) * 32 + 16 * rg + j, v,
                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            acc = 0.0f;
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
    };

    regs R[2];
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
        issue_next(R[jj]);
        asm volatile("" ::: "memory");
    }
    int u = u0;
    do {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            commit(R[jj]);
            issue_next(R[jj]);
            Q8MF_LDS_BARRIER();
            if (u + jj < u1) {
                compute();
                end_of_unit(u + jj);
            }
            Q8MF_LDS_BARRIER();
        }
        u += 2;
    } while (u < u1);

    q8mf6_det_epilogue<1>(red, part, tickets, nullptr, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(src1); GGML_UNUSED(src1_gate); GGML_UNUSED(S); GGML_UNUSED(U);
    GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1); GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// ---------------------------------------------------------------------------------------------------------------------
// WAVE 12 (GGML_HIP_Q8_MF6_DIRECT_M1, default 1): ZERO-WEIGHT-LDS direct-register M == 1 stage-packed Q8_0 GEMV.
// Each 32-row x 8-block half-tile (8,704 B) is 8 contiguous 1,088-B chunks (4 rows x 4 pairs x 68 B). Each of the
// 4 waves owns 2 chunks (8 rows); within a wave, lane l = 16*sub_row + 4*m + q loads 1 aligned dwordx4 (+ 4-B bridge
// for q==1) directly from HBM into registers (0 B weight LDS, 0 ds_write/ds_read for weights). Activations use a
// double-buffered 576-B LDS tile (1 barrier per unit, 0 barriers at end-of-unit via 16-lane pure-DPP row reduction).
// Total LDS = 832 B -> 8 WGs/CU (832 WGs on MI210), targeting ~1.28-1.33 TB/s on 27B & 35B-A3B dense Q8_0 decode.
// ---------------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ void q8mf6_dpp_dot_pair(
        const q8mf_v4i wv, const int w4, const int q, const uint32_t sh,
        const q8mf_v4i a, const float da, float & acc) {
    const uint32_t w0 = (uint32_t) wv[0];
    const uint32_t w1 = (uint32_t) wv[1];
    const uint32_t w2 = (uint32_t) wv[2];
    const uint32_t w3 = (uint32_t) wv[3];
    const uint32_t b4 = (uint32_t) w4;

    // quad_perm:[1,1,1,1] (0x55): lane q=0 receives lane q=1's w0 (bytes +16..+19).
    const uint32_t q1_w0 = (uint32_t) __builtin_amdgcn_mov_dpp((int) w0, 0x55, 0xf, 0xf, true);
    const uint32_t tail  = (q == 0) ? q1_w0 : b4;

    // quad_perm:[0,0,1,1] (0x50): q=0,1 receive q=0's w0 (lo16=d0); q=2,3 receive q=1's b4 (hi16=d1).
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

// Interleaved 2-chain 16-lane DPP reduction within each CDNA2 16-lane DPP row (lanes 15,31,47,63 hold row totals).
static __device__ __forceinline__ void q8mf6_dpp_reduce16_2(float & v0, float & v1) {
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
        "v_add_f32_dpp %1, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(v0), "+v"(v1));
}

// Fast 32-lane activation quantization matching q8mf_pre_i8 scale (d = amax / 127) with reciprocal multiply.
static __device__ __forceinline__ int q8mf_quant32_fast(const float x, float & d) {
    const float amax = q8mf_amax32(fabsf(x));
    d = amax * (1.0f / 127.0f);
    const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    return (amax > 0.0f) ? (int) rintf(x * d_inv) : 0;
}

template <int AUX, bool FUSED_SILU>
static __global__ void __launch_bounds__(Q8MF_NT, 8)
q8mf6_direct_m1(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ src1,
                const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                float * __restrict__ part, uint32_t * __restrict__ tickets, const float * __restrict__ src1_gate = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char  la[2][256];
    __shared__ __attribute__((aligned(16))) float lda[2][8];
    __shared__ __attribute__((aligned(16))) char  red[64];

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);
    if (u0 >= u1) {
        return;
    }

    constexpr uint32_t OOB = 0x80000000u;
    const int      q       = lane & 3;
    const bool     is_q1   = (q == 1);
    const uint32_t sh      = (q & 2) ? 0u : 2u;
    const int      bl      = (lane >> 1) & 7;   // 0..7 block within 8-block stage
    const int      hb      = lane & 1;          // 0..1 half-block (16 int8 elements)
    const int      sub_row = lane >> 4;         // 0..3 row within 4-row wave chunk
    const uint32_t x4_off  = (uint32_t) (lane >> 2) * 68u + (uint32_t) q * 16u + ((q & 2) ? 4u : 0u);
    const int      voff0   = (int) ((uint32_t) (2 * w)     * 1088u + x4_off);
    const int      voff1   = (int) ((uint32_t) (2 * w + 1) * 1088u + x4_off);
    const int      voff1_0 = is_q1 ? (voff0 + 16) : (int) OOB;
    const int      voff1_1 = is_q1 ? (voff1 + 16) : (int) OOB;

    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);

    struct regs {
        q8mf_v4i w[2];
        int      w4[2];
        float    x;
    };

    int ui = u0, iht = u0 / S, iks = u0 - iht * S;
    auto issue_next = [&](regs & R) {
        const bool live = ui < u1;
        float x = 0.0f;
        if (live) {
            const float yv = src1[(int64_t) iks * 256 + tid];
            if constexpr (FUSED_SILU) {
                x = (yv / (1.0f + expf(-yv))) * src1_gate[(int64_t) iks * 256 + tid];
            } else {
                x = yv;
            }
        }
        R.x = x;
        const int soff = live ? (int) (((uint32_t) ((iht >> 1) * S + iks) * Q8MF_WSTAGE) + (uint32_t) (iht & 1) * Q8MF6_HB) : 0;
        R.w[0]  = q8mf_buf_x4(wrsrc, live ? voff0   : (int) OOB, soff, AUX);
        R.w4[0] = q8mf_buf_x1(wrsrc, live ? voff1_0 : (int) OOB, soff, AUX);
        R.w[1]  = q8mf_buf_x4(wrsrc, live ? voff1   : (int) OOB, soff, AUX);
        R.w4[1] = q8mf_buf_x1(wrsrc, live ? voff1_1 : (int) OOB, soff, AUX);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };

    auto commit_act = [&](const float x_val, const int buf) {
        float d;
        const int qv = q8mf_quant32_fast(x_val, d);
        la[buf][tid] = (char) qv;
        if ((tid & 31) == 0) {
            lda[buf][tid >> 5] = d;
        }
    };

    float acc0 = 0.0f, acc1 = 0.0f;
    auto compute = [&](const regs & R, const int buf) {
        const q8mf_v4i a  = *(const q8mf_v4i *) (la[buf] + bl * 32 + hb * 16);
        const float    da = lda[buf][bl];
        q8mf6_dpp_dot_pair(R.w[0], R.w4[0], q, sh, a, da, acc0);
        q8mf6_dpp_dot_pair(R.w[1], R.w4[1], q, sh, a, da, acc1);
    };

    int cht = u0 / S, cks = u0 - cht * S;
    auto end_of_unit = [&](const int uc) {
        if (cks == S - 1 || uc == u1 - 1) {   // workgroup-uniform
            q8mf6_dpp_reduce16_2(acc0, acc1);
            if ((lane & 15) == 15) {
                const int  ts   = cht * S;
                const bool full = ts >= u0 && ts + S <= u1;
                const int  r0   = 8 * w + sub_row;
                const int  r1   = r0 + 4;
                if (full) {
                    out[cht * 32 + r0] = acc0;
                    out[cht * 32 + r1] = acc1;
                } else {
                    const int slot = ts < u0 ? 0 : 1;
                    float * gp = part + ((size_t) g * 2 + (size_t) slot) * 32;
                    __hip_atomic_store(gp + r0, acc0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(gp + r1, acc1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            acc0 = 0.0f;
            acc1 = 0.0f;
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");
    commit_act(R[0].x, 0);

    int u = u0;
    do {
        Q8MF_LDS_BARRIER();
        compute(R[0], 0);
        end_of_unit(u);
        issue_next(R[0]);
        commit_act(R[1].x, 1);

        Q8MF_LDS_BARRIER();
        if (u + 1 < u1) {
            compute(R[1], 1);
            end_of_unit(u + 1);
        }
        issue_next(R[1]);
        commit_act(R[0].x, 0);
        u += 2;
    } while (u < u1);

    q8mf6_det_epilogue<1>(red, part, tickets, nullptr, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(src1); GGML_UNUSED(src1_gate); GGML_UNUSED(S); GGML_UNUSED(U);
    GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1); GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// WAVE 12B (GGML_HIP_Q8_MF6_GLU_M1, default 1): zero-split-K fused stage-packed Q8_0 gate+up+SwiGLU for M == 1.
// Each WG owns 16 consecutive rows (1 quarter of a 64-row Q8MF_WSTAGE tile; 4 waves x 4 rows/wave = 4,352 B/stage
// per matrix). Shares one src1 quantization across both W_gate and W_up, applies silu(gate)*up directly in registers,
// and eliminates 1 launch + 1 ramp + intermediate gate/up writes + all split-K part/ticket atomics.
template <int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 8)
q8mf6_direct_m1_glu(const char * __restrict__ W_up, const char * __restrict__ W_gate, const uint32_t wbytes,
                    const float * __restrict__ src1, const int S, float * __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char  la[2][256];
    __shared__ __attribute__((aligned(16))) float lda[2][8];

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int b    = blockIdx.x;        // 16-row strip index (0 .. N/16 - 1)
    const int rt   = b >> 2;            // 64-row Q8MF_WSTAGE tile index
    const int q4   = b & 3;             // 16-row quarter inside 64-row tile

    constexpr uint32_t OOB = 0x80000000u;
    const int      q       = lane & 3;
    const bool     is_q1   = (q == 1);
    const uint32_t sh      = (q & 2) ? 0u : 2u;
    const int      bl      = (lane >> 1) & 7;
    const int      hb      = lane & 1;
    const int      sub_row = lane >> 4;
    const uint32_t x4_off  = (uint32_t) (lane >> 2) * 68u + (uint32_t) q * 16u + ((q & 2) ? 4u : 0u);
    const int      voff0   = (int) ((uint32_t) (4 * q4 + w) * 1088u + x4_off);
    const int      voff1   = is_q1 ? (voff0 + 16) : (int) OOB;

    const q8mf_v4i rsrc_up   = q8mf_make_rsrc(W_up,   wbytes);
    const q8mf_v4i rsrc_gate = q8mf_make_rsrc(W_gate, wbytes);

    struct regs {
        q8mf_v4i wg;
        int      wg4;
        q8mf_v4i wu;
        int      wu4;
        float    x;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8MF_WSTAGE;
    int iks = 0;
    auto issue_next = [&](regs & R) {
        const bool live = iks < S;
        R.x = live ? src1[(int64_t) iks * 256 + tid] : 0.0f;
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8MF_WSTAGE) : 0;
        const int vo   = live ? voff0 : (int) OOB;
        const int vo1  = live ? voff1 : (int) OOB;
        R.wg  = q8mf_buf_x4(rsrc_gate, vo,  soff, AUX);
        R.wg4 = q8mf_buf_x1(rsrc_gate, vo1, soff, AUX);
        R.wu  = q8mf_buf_x4(rsrc_up,   vo,  soff, AUX);
        R.wu4 = q8mf_buf_x1(rsrc_up,   vo1, soff, AUX);
        ++iks;
    };

    auto commit_act = [&](const float x_val, const int buf) {
        float d;
        const int qv = q8mf_quant32_fast(x_val, d);
        la[buf][tid] = (char) qv;
        if ((tid & 31) == 0) {
            lda[buf][tid >> 5] = d;
        }
    };

    float acc_g = 0.0f, acc_u = 0.0f;
    auto compute = [&](const regs & R, const int buf) {
        const q8mf_v4i a  = *(const q8mf_v4i *) (la[buf] + bl * 32 + hb * 16);
        const float    da = lda[buf][bl];
        q8mf6_dpp_dot_pair(R.wg, R.wg4, q, sh, a, da, acc_g);
        q8mf6_dpp_dot_pair(R.wu, R.wu4, q, sh, a, da, acc_u);
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");
    commit_act(R[0].x, 0);

    for (int ks = 0; ks < S; ks += 2) {
        Q8MF_LDS_BARRIER();
        compute(R[0], 0);
        issue_next(R[0]);
        commit_act(R[1].x, 1);

        Q8MF_LDS_BARRIER();
        if (ks + 1 < S) {
            compute(R[1], 1);
        }
        issue_next(R[1]);
        commit_act(R[0].x, 0);
    }

    q8mf6_dpp_reduce16_2(acc_g, acc_u);
    if ((lane & 15) == 15) {
        const int row = 16 * b + 4 * w + sub_row;
        out[row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
#else
    GGML_UNUSED(W_up); GGML_UNUSED(W_gate); GGML_UNUSED(wbytes); GGML_UNUSED(src1); GGML_UNUSED(S); GGML_UNUSED(out);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

static __device__ __forceinline__ void q8mf_w16a_reduce64(float & v0, float & v1) {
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

static bool q8mf_w19a_on() {
    static const bool on = q8mf_env_int("GGML_HIP_Q8MF_W19A", 1) != 0;
    return on;
}

#define Q8MF_W19A_DISPATCH(...) \
    do { \
        if (q8mf_w19a_on()) { \
            constexpr bool W19A = true; \
            __VA_ARGS__; \
        } else { \
            constexpr bool W19A = false; \
            __VA_ARGS__; \
        } \
    } while (0)

// WAVE 26A (GGML_HIP_Q8_MF6_NOSK_PREQ=1): 1-wave64 (64-thread, 4 rows/WG), ZERO-LDS, ZERO-BARRIER,
// ZERO-QUANT fused stage-packed Q8_0 gate+up+SwiGLU for M == 1 reading L2-hot pre-quantized {aq, ad}.
template <int AUX>
static __global__ void __launch_bounds__(64, 8)
q8mf6_direct_m1_glu_preq(const char * __restrict__ W_up, const char * __restrict__ W_gate, const uint32_t wbytes,
                         const int32_t * __restrict__ aq, const float * __restrict__ ad, const int S,
                         float * __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int lane    = threadIdx.x;
    const int b       = blockIdx.x;        // 4-row chunk index (0 .. N/4 - 1)
    const int rt      = b >> 4;            // 64-row Q8MF_WSTAGE tile index
    const int c16     = b & 15;            // 4-row chunk inside 64-row tile (0..15)

    constexpr uint32_t OOB = 0x80000000u;
    const int      q       = lane & 3;
    const bool     is_q1   = (q == 1);
    const uint32_t sh      = (q & 2) ? 0u : 2u;
    const int      bl      = (lane >> 1) & 7;
    const int      hb      = lane & 1;
    const int      sub_row = lane >> 4;
    const uint32_t x4_off  = (uint32_t) (lane >> 2) * 68u + (uint32_t) q * 16u + ((q & 2) ? 4u : 0u);
    const int      voff0   = (int) ((uint32_t) c16 * 1088u + x4_off);
    const int      voff1   = is_q1 ? (voff0 + 16) : (int) OOB;

    const q8mf_v4i rsrc_up   = q8mf_make_rsrc(W_up,   wbytes);
    const q8mf_v4i rsrc_gate = q8mf_make_rsrc(W_gate, wbytes);

    struct regs {
        q8mf_v4i wg;
        int      wg4;
        q8mf_v4i wu;
        int      wu4;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8MF_WSTAGE;
    int iks = 0;
    auto issue_next = [&](regs & R) __attribute__((always_inline)) {
        const bool live = iks < S;
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8MF_WSTAGE) : 0;
        const int vo   = live ? voff0 : (int) OOB;
        const int vo1  = live ? voff1 : (int) OOB;
        R.wg  = q8mf_buf_x4(rsrc_gate, vo,  soff, AUX);
        R.wg4 = q8mf_buf_x1(rsrc_gate, vo1, soff, AUX);
        R.wu  = q8mf_buf_x4(rsrc_up,   vo,  soff, AUX);
        R.wu4 = q8mf_buf_x1(rsrc_up,   vo1, soff, AUX);
        ++iks;
    };

    float acc_g = 0.0f, acc_u = 0.0f;
    auto step = [&](const regs & R, const int ks) __attribute__((always_inline)) {
        const int blk = ks * 8 + bl;
        const q8mf_v4i a  = *(const q8mf_v4i *) (aq + blk * 8 + hb * 4);
        const float    da = ad[blk];
        q8mf6_dpp_dot_pair(R.wg, R.wg4, q, sh, a, da, acc_g);
        q8mf6_dpp_dot_pair(R.wu, R.wu4, q, sh, a, da, acc_u);
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");

    for (int ks = 0; ks < S; ks += 2) {
        step(R[0], ks);
        issue_next(R[0]);
        if (ks + 1 < S) {
            step(R[1], ks + 1);
            issue_next(R[1]);
        }
    }

    q8mf6_dpp_reduce16_2(acc_g, acc_u);
    if ((lane & 15) == 15) {
        out[4 * b + sub_row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, wbytes, aq, ad, S, out);
    NO_DEVICE_CODE;
#endif
}

// WAVE 12H (GGML_HIP_Q8_MF6_NOSK_M1, default 1): 1-wave (64-thread, 4 rows/WG), ZERO-BARRIER, ZERO-SPLIT-K
// direct-register M == 1 stage-packed Q8_0 GEMV for N >= 4096. Single wave = hardware lockstep (zero __syncthreads,
// zero ds_swizzle via float4 3-DPP amax, 288 B LDS, zero part/tickets/det_epilogue).
template <int AUX>
static __global__ void __launch_bounds__(64, 8)
q8mf6_direct_m1_nosk(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ src1,
                     const int S, float * __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) int   s_yq[64];  // 256 B int8 [8 blk][8 int32]
    __shared__ __attribute__((aligned(16))) float s_yd[8];   //  32 B f32  [8 blk]

    const int lane    = threadIdx.x;
    const int b       = blockIdx.x;        // 4-row chunk index (0 .. N/4 - 1)
    const int rt      = b >> 4;            // 64-row Q8MF_WSTAGE tile index
    const int c16     = b & 15;            // 4-row chunk inside 64-row tile (0..15)

    constexpr uint32_t OOB = 0x80000000u;
    const int      q       = lane & 3;
    const bool     is_q1   = (q == 1);
    const uint32_t sh      = (q & 2) ? 0u : 2u;
    const int      bl      = (lane >> 1) & 7;
    const int      hb      = lane & 1;
    const int      sub_row = lane >> 4;
    const uint32_t x4_off  = (uint32_t) (lane >> 2) * 68u + (uint32_t) q * 16u + ((q & 2) ? 4u : 0u);
    const int      voff0   = (int) ((uint32_t) c16 * 1088u + x4_off);
    const int      voff1   = is_q1 ? (voff0 + 16) : (int) OOB;

    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);

    struct regs {
        q8mf_v4i w;
        int      w4;
        float4   v;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8MF_WSTAGE;
    int iks = 0;
    auto issue_next = [&](regs & R) {
        const bool live = iks < S;
        R.v = live ? *(const float4 *) (src1 + (int64_t) iks * 256 + lane * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8MF_WSTAGE) : 0;
        R.w  = q8mf_buf_x4(wrsrc, live ? voff0 : (int) OOB, soff, AUX);
        R.w4 = q8mf_buf_x1(wrsrc, live ? voff1 : (int) OOB, soff, AUX);
        ++iks;
    };

    float acc = 0.0f;
    auto step = [&](const regs & R) {
        const float4 v = R.v;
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
        int32_t q4 = 0;
        if (amax > 0.0f) {
            const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
            const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
            const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
            const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
            q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        s_yq[lane] = q4;
        if ((lane & 7) == 0) {
            s_yd[lane >> 3] = d;
        }
        __builtin_amdgcn_wave_barrier();
        const q8mf_v4i a  = *(const q8mf_v4i *) (s_yq + bl * 8 + hb * 4);
        const float    da = s_yd[bl];
        q8mf6_dpp_dot_pair(R.w, R.w4, q, sh, a, da, acc);
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");

    for (int ks = 0; ks < S; ks += 2) {
        step(R[0]);
        issue_next(R[0]);
        if (ks + 1 < S) {
            step(R[1]);
            issue_next(R[1]);
        }
    }

    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(acc));
    if ((lane & 15) == 15) {
        out[4 * b + sub_row] = acc;
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(src1); GGML_UNUSED(S); GGML_UNUSED(out);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// WAVE 14A (GGML_HIP_Q8_MF6_NOSK_R8, default 1): 1-wave (64-thread, 8 rows/WG = 2 consecutive 4-row chunks),
// ZERO-BARRIER, ZERO-SPLIT-K direct-register M == 1 stage-packed Q8_0 GEMV for large N (default N >= 8192).
// Amortizes src1 float4 loads, 3-DPP amax, 127/amax rcp, 4x rintf quant, and LDS traffic 2x across 2 chunks
// while doubling weight loads in flight per vmcnt wait (matching q8mf6_direct_m1_glu's 1.3 TB/s efficiency).
template <int AUX>
static __global__ void __launch_bounds__(64, 8)
q8mf6_direct_m1_nosk_r8(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ src1,
                        const int S, float * __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) int   s_yq[64];  // 256 B int8 [8 blk][8 int32]
    __shared__ __attribute__((aligned(16))) float s_yd[8];   //  32 B f32  [8 blk]

    const int lane    = threadIdx.x;
    const int b       = blockIdx.x;        // 8-row pair-chunk index (0 .. N/8 - 1)
    const int rt      = b >> 3;            // 64-row Q8MF_WSTAGE tile index
    const int c8      = b & 7;             // 8-row pair-chunk inside 64-row tile (0..7)

    constexpr uint32_t OOB = 0x80000000u;
    const int      q       = lane & 3;
    const bool     is_q1   = (q == 1);
    const uint32_t sh      = (q & 2) ? 0u : 2u;
    const int      bl      = (lane >> 1) & 7;
    const int      hb      = lane & 1;
    const int      sub_row = lane >> 4;
    const uint32_t x4_off  = (uint32_t) (lane >> 2) * 68u + (uint32_t) q * 16u + ((q & 2) ? 4u : 0u);
    const int      voff0_a = (int) ((uint32_t) c8 * 2176u + x4_off);
    const int      voff1_a = is_q1 ? (voff0_a + 16) : (int) OOB;
    const int      voff0_b = voff0_a + 1088;
    const int      voff1_b = is_q1 ? (voff0_b + 16) : (int) OOB;

    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);

    struct regs {
        q8mf_v4i wa;
        int      wa4;
        q8mf_v4i wb;
        int      wb4;
        float4   v;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8MF_WSTAGE;
    int iks = 0;
    auto issue_next = [&](regs & R) __attribute__((always_inline)) {
        const bool live = iks < S;
        R.v = live ? *(const float4 *) (src1 + (int64_t) iks * 256 + lane * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8MF_WSTAGE) : 0;
        R.wa  = q8mf_buf_x4(wrsrc, live ? voff0_a : (int) OOB, soff, AUX);
        R.wa4 = q8mf_buf_x1(wrsrc, live ? voff1_a : (int) OOB, soff, AUX);
        R.wb  = q8mf_buf_x4(wrsrc, live ? voff0_b : (int) OOB, soff, AUX);
        R.wb4 = q8mf_buf_x1(wrsrc, live ? voff1_b : (int) OOB, soff, AUX);
        ++iks;
    };

    float acc0 = 0.0f, acc1 = 0.0f;
    auto step = [&](const regs & R) __attribute__((always_inline)) {
        const float4 v = R.v;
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
        int32_t q4 = 0;
        if (amax > 0.0f) {
            const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
            const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
            const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
            const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
            q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        s_yq[lane] = q4;
        if ((lane & 7) == 0) {
            s_yd[lane >> 3] = d;
        }
        __builtin_amdgcn_wave_barrier();
        const q8mf_v4i a  = *(const q8mf_v4i *) (s_yq + bl * 8 + hb * 4);
        const float    da = s_yd[bl];
        q8mf6_dpp_dot_pair(R.wa, R.wa4, q, sh, a, da, acc0);
        q8mf6_dpp_dot_pair(R.wb, R.wb4, q, sh, a, da, acc1);
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");

    for (int ks = 0; ks < S; ks += 2) {
        step(R[0]);
        issue_next(R[0]);
        if (ks + 1 < S) {
            step(R[1]);
            issue_next(R[1]);
        }
    }

    q8mf6_dpp_reduce16_2(acc0, acc1);
    if ((lane & 15) == 15) {
        out[8 * b + sub_row]     = acc0;
        out[8 * b + 4 + sub_row] = acc1;
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(src1); GGML_UNUSED(S); GGML_UNUSED(out);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// WAVE 16B (GGML_HIP_Q8_MF6_NOSK_KSPLIT, default 4 when N <= 2048 && S >= 8): KW-wave (128/256-thread, 4 rows/WG)
// split-K-in-LDS zero-atomic zero-ticket deterministic stage-packed Q8_0 M==1 GEMV for medium-N shapes like 35B-A3B
// [2048, 4096] (512 WGs x 4 waves = 2,048 waves = 19.7 waves/CU instead of 4.92 waves/CU!). Zero barriers inside K-loop;
// single __syncthreads() at kernel end reduces KW partial sums per row in 64 B LDS.
template <int KW, int AUX>
static __global__ void __launch_bounds__(KW * 64, 8 / (KW > 1 ? 1 : 1))
q8mf6_direct_m1_nosk_ksplit(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ src1,
                            const int S, float * __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    static_assert(KW == 2 || KW == 4, "KW must be 2 or 4");
    __shared__ __attribute__((aligned(16))) int   s_yq[KW][64];
    __shared__ __attribute__((aligned(16))) float s_yd[KW][8];
    __shared__ __attribute__((aligned(16))) float s_red[KW][4];

    const int tid     = threadIdx.x;
    const int w       = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane    = tid & 63;
    const int b       = blockIdx.x;        // 4-row chunk index (0 .. N/4 - 1)
    const int rt      = b >> 4;            // 64-row Q8MF_WSTAGE tile index
    const int c16     = b & 15;            // 4-row chunk inside 64-row tile (0..15)

    const int ks0     = (w * S) / KW;
    const int ks1     = ((w + 1) * S) / KW;

    constexpr uint32_t OOB = 0x80000000u;
    const int      q       = lane & 3;
    const bool     is_q1   = (q == 1);
    const uint32_t sh      = (q & 2) ? 0u : 2u;
    const int      bl      = (lane >> 1) & 7;
    const int      hb      = lane & 1;
    const int      sub_row = lane >> 4;
    const uint32_t x4_off  = (uint32_t) (lane >> 2) * 68u + (uint32_t) q * 16u + ((q & 2) ? 4u : 0u);
    const int      voff0   = (int) ((uint32_t) c16 * 1088u + x4_off);
    const int      voff1   = is_q1 ? (voff0 + 16) : (int) OOB;

    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);

    struct regs {
        q8mf_v4i w;
        int      w4;
        float4   v;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8MF_WSTAGE;
    int iks = ks0;
    auto issue_next = [&](regs & R) __attribute__((always_inline)) {
        const bool live = iks < ks1;
        R.v = live ? *(const float4 *) (src1 + (int64_t) iks * 256 + lane * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8MF_WSTAGE) : 0;
        R.w  = q8mf_buf_x4(wrsrc, live ? voff0 : (int) OOB, soff, AUX);
        R.w4 = q8mf_buf_x1(wrsrc, live ? voff1 : (int) OOB, soff, AUX);
        ++iks;
    };

    float acc = 0.0f;
    auto step = [&](const regs & R) __attribute__((always_inline)) {
        const float4 v = R.v;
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
        int32_t q4 = 0;
        if (amax > 0.0f) {
            const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
            const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
            const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
            const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
            q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        s_yq[w][lane] = q4;
        if ((lane & 7) == 0) {
            s_yd[w][lane >> 3] = d;
        }
        __builtin_amdgcn_wave_barrier();
        const q8mf_v4i a  = *(const q8mf_v4i *) (s_yq[w] + bl * 8 + hb * 4);
        const float    da = s_yd[w][bl];
        q8mf6_dpp_dot_pair(R.w, R.w4, q, sh, a, da, acc);
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");

    for (int ks = ks0; ks < ks1; ks += 2) {
        step(R[0]);
        issue_next(R[0]);
        if (ks + 1 < ks1) {
            step(R[1]);
            issue_next(R[1]);
        }
    }

    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(acc));
    if ((lane & 15) == 15) {
        s_red[w][sub_row] = acc;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = s_red[0][tid];
#pragma unroll
        for (int ww = 1; ww < KW; ++ww) {
            tot += s_red[ww][tid];
        }
        out[4 * b + tid] = tot;
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(src1); GGML_UNUSED(S); GGML_UNUSED(out);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// WAVE 26A (GGML_HIP_Q8_MF6_NOSK_PREQ=1): Zero-LDS, zero-quant pre-quantized variants of
// q8mf6_direct_m1_nosk / r8 / ksplit reading L2-hot {int32_t aq, float ad}. Eliminates all per-WG
// float4 loads, 3-DPP amax, 127/amax rcp, 4x rintf, and LDS traffic inside the K-loop (100% bit-exact).
template <int AUX, bool TRIPLE = false, bool BF16 = false, bool QUAD = false, bool W19A = false>
static __global__ void __launch_bounds__(64, 8)
q8mf6_direct_m1_nosk_preq(const char * __restrict__ W, uint32_t wbytes,
                          const int32_t * __restrict__ aq, const float * __restrict__ ad,
                          const int S, float * __restrict__ out,
                          const char * W1 = nullptr, const char * W2 = nullptr,
                          const uint32_t small_bytes = 0, const int small_n = 0, const int main_blocks = 0,
                          float * out1 = nullptr, float * out2 = nullptr, const float * raw_x = nullptr,
                          const char * W3 = nullptr, const uint32_t bytes3 = 0,
                          const int blocks3 = 0, float * out3 = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int lane    = threadIdx.x;
    int b             = blockIdx.x;
    // WAVE 16B: merged BF16 beta/alpha rows retain the MMVF FMA chain and shuffle tree.
    if (BF16 && b >= main_blocks) {
        const int row = b - main_blocks;
        float sum = mmvf_cdna_m1_row_dot<nv_bfloat16, 4>(
            (const nv_bfloat16 *) W1 + (int64_t) row * S * 256, raw_x, S * 256, lane);
        sum = warp_reduce_sum<64, true>(sum);
        if (lane == 0) {
            out1[row] = sum;
        }
        return;
    }
    // Uniform per-wave branch: appended WGs preserve q8m1_gemv_pair's
    // 32-block/lane-strided accumulation and full wave64 reduction exactly.
    if (TRIPLE && b >= main_blocks) {
        const int small_b = b - main_blocks;
        const bool second = small_b >= small_n;
        const int row = second ? small_b - small_n : small_b;
        const char * Ws = second ? W2 : W1;
        float * dst = second ? out2 : out1;
        const int q = lane & 3;
        const int hb = lane & 1;
        const uint32_t sh = (q & 2) ? 0u : 2u;
        const int nb01 = S * 8 * 34;
        const int voff = row * nb01 + (lane >> 2) * 68 + q * 16 + ((q & 2) ? 4 : 0);
        const q8mf_v4i rsrc = q8mf_make_rsrc(Ws, small_bytes);
        float acc = 0.0f;
        // Eligibility requires K % 1024 == 0: every 32-block step is full.
        for (int k0 = 0; k0 < S * 8; k0 += 32) {
            const q8mf_v4i w = q8mf_buf_x4(rsrc, voff, k0 * 34, AUX);
            const int w4 = q8mf_buf_x1(rsrc, q == 1 ? voff : (int) 0x80000000u, k0 * 34 + 16, AUX);
            const int blk = k0 + (lane >> 1);
            const q8mf_v4i a = *(const q8mf_v4i *) (aq + blk * 8 + hb * 4);
            q8mf6_dpp_dot_pair(w, w4, q, sh, a, ad[blk], acc);
        }
        float dummy = 0.0f;
        q8mf_w16a_reduce64(acc, dummy);
        if (lane == 63) {
            dst[row] = acc;
        }
        return;
    }
    // WAVE 17A: select a second packed range before the unchanged four-row loop.
    // Every wave executes one original GEMV path; no cross-output reduction.
    if (QUAD && b >= main_blocks - blocks3) {
        b -= main_blocks - blocks3;
        W = W3;
        wbytes = bytes3;
        out = out3;
    }
    const int rt      = b >> 4;
    const int c16     = b & 15;

    constexpr uint32_t OOB = 0x80000000u;
    const int      q       = lane & 3;
    const bool     is_q1   = (q == 1);
    const uint32_t sh      = (q & 2) ? 0u : 2u;
    const int      bl      = (lane >> 1) & 7;
    const int      hb      = lane & 1;
    const int      sub_row = lane >> 4;
    const uint32_t x4_off  = (uint32_t) (lane >> 2) * 68u + (uint32_t) q * 16u + ((q & 2) ? 4u : 0u);
    const int      voff0   = (int) ((uint32_t) c16 * 1088u + x4_off);
    const int      voff1   = is_q1 ? (voff0 + 16) : (int) OOB;

    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(aq, (uint32_t) S * 256u);
    const q8mf_v4i drsrc = q8mf_make_rsrc(ad, (uint32_t) S * 32u);

    struct regs {
        q8mf_v4i a;
        float    da;
        q8mf_v4i w;
        int      w4;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8MF_WSTAGE;
    int iks = 0;
    auto issue_next = [&](regs & R) __attribute__((always_inline)) {
        const bool live = iks < S;
        if constexpr (W19A) {
            const int blk = iks * 8 + bl;
            R.a  = q8mf_buf_x4(arsrc, blk * 32 + hb * 16, 0, 0);
            R.da = __int_as_float(q8mf_buf_x1(drsrc, blk * 4, 0, 0));
            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8MF_WSTAGE) : 0;
        R.w  = q8mf_buf_x4(wrsrc, live ? voff0 : (int) OOB, soff, AUX);
        R.w4 = q8mf_buf_x1(wrsrc, live ? voff1 : (int) OOB, soff, AUX);
        if constexpr (W19A) {
            __builtin_amdgcn_sched_barrier(0);
        }
        ++iks;
    };

    float acc = 0.0f;
    auto step = [&](const regs & R, const int ks) __attribute__((always_inline)) {
        const int blk = ks * 8 + bl;
        const q8mf_v4i a  = W19A ? R.a : *(const q8mf_v4i *) (aq + blk * 8 + hb * 4);
        const float    da = W19A ? R.da : ad[blk];
        q8mf6_dpp_dot_pair(R.w, R.w4, q, sh, a, da, acc);
        if constexpr (W19A) {
            // Keep each stage fused before refilling its registers.
            asm volatile("" : "+v"(acc));
        }
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");

    if constexpr (W19A) {
        int ks = 0;
        for (; ks + 1 < S; ks += 2) {
            step(R[0], ks);
            issue_next(R[0]);
            step(R[1], ks + 1);
            issue_next(R[1]);
        }
        if (ks < S) {
            step(R[0], ks);
        }
    } else {
        for (int ks = 0; ks < S; ks += 2) {
            step(R[0], ks);
            issue_next(R[0]);
            if (ks + 1 < S) {
                step(R[1], ks + 1);
                issue_next(R[1]);
            }
        }
    }

    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(acc));
    if ((lane & 15) == 15) {
        out[4 * b + sub_row] = acc;
    }
#else
    GGML_UNUSED_VARS(W, wbytes, aq, ad, S, out, W1, W2, small_bytes, small_n, main_blocks, out1, out2, raw_x, W3, bytes3, blocks3, out3);
    NO_DEVICE_CODE;
#endif
}

template <int AUX, bool W19A = false>
static __global__ void __launch_bounds__(64, 8)
q8mf6_direct_m1_nosk_r8_preq(const char * __restrict__ W, const uint32_t wbytes,
                             const int32_t * __restrict__ aq, const float * __restrict__ ad,
                             const int S, float * __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int lane    = threadIdx.x;
    const int b       = blockIdx.x;
    const int rt      = b >> 3;
    const int c8      = b & 7;

    constexpr uint32_t OOB = 0x80000000u;
    const int      q       = lane & 3;
    const bool     is_q1   = (q == 1);
    const uint32_t sh      = (q & 2) ? 0u : 2u;
    const int      bl      = (lane >> 1) & 7;
    const int      hb      = lane & 1;
    const int      sub_row = lane >> 4;
    const uint32_t x4_off  = (uint32_t) (lane >> 2) * 68u + (uint32_t) q * 16u + ((q & 2) ? 4u : 0u);
    const int      voff0_a = (int) ((uint32_t) c8 * 2176u + x4_off);
    const int      voff1_a = is_q1 ? (voff0_a + 16) : (int) OOB;
    const int      voff0_b = voff0_a + 1088;
    const int      voff1_b = is_q1 ? (voff0_b + 16) : (int) OOB;

    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(aq, (uint32_t) S * 256u);
    const q8mf_v4i drsrc = q8mf_make_rsrc(ad, (uint32_t) S * 32u);

    struct regs {
        q8mf_v4i a;
        float    da;
        q8mf_v4i wa;
        int      wa4;
        q8mf_v4i wb;
        int      wb4;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8MF_WSTAGE;
    int iks = 0;
    auto issue_next = [&](regs & R) __attribute__((always_inline)) {
        const bool live = iks < S;
        if constexpr (W19A) {
            const int blk = iks * 8 + bl;
            R.a  = q8mf_buf_x4(arsrc, blk * 32 + hb * 16, 0, 0);
            R.da = __int_as_float(q8mf_buf_x1(drsrc, blk * 4, 0, 0));
            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8MF_WSTAGE) : 0;
        R.wa  = q8mf_buf_x4(wrsrc, live ? voff0_a : (int) OOB, soff, AUX);
        R.wa4 = q8mf_buf_x1(wrsrc, live ? voff1_a : (int) OOB, soff, AUX);
        R.wb  = q8mf_buf_x4(wrsrc, live ? voff0_b : (int) OOB, soff, AUX);
        R.wb4 = q8mf_buf_x1(wrsrc, live ? voff1_b : (int) OOB, soff, AUX);
        if constexpr (W19A) {
            __builtin_amdgcn_sched_barrier(0);
        }
        ++iks;
    };

    float acc0 = 0.0f, acc1 = 0.0f;
    auto step = [&](const regs & R, const int ks) __attribute__((always_inline)) {
        const int blk = ks * 8 + bl;
        const q8mf_v4i a  = W19A ? R.a : *(const q8mf_v4i *) (aq + blk * 8 + hb * 4);
        const float    da = W19A ? R.da : ad[blk];
        q8mf6_dpp_dot_pair(R.wa, R.wa4, q, sh, a, da, acc0);
        q8mf6_dpp_dot_pair(R.wb, R.wb4, q, sh, a, da, acc1);
        if constexpr (W19A) {
            // Keep each stage fused before refilling its registers.
            asm volatile("" : "+v"(acc0), "+v"(acc1));
        }
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");

    if constexpr (W19A) {
        int ks = 0;
        for (; ks + 1 < S; ks += 2) {
            step(R[0], ks);
            issue_next(R[0]);
            step(R[1], ks + 1);
            issue_next(R[1]);
        }
        if (ks < S) {
            step(R[0], ks);
        }
    } else {
        for (int ks = 0; ks < S; ks += 2) {
            step(R[0], ks);
            issue_next(R[0]);
            if (ks + 1 < S) {
                step(R[1], ks + 1);
                issue_next(R[1]);
            }
        }
    }

    q8mf6_dpp_reduce16_2(acc0, acc1);
    if ((lane & 15) == 15) {
        out[8 * b + sub_row]     = acc0;
        out[8 * b + 4 + sub_row] = acc1;
    }
#else
    GGML_UNUSED_VARS(W, wbytes, aq, ad, S, out);
    NO_DEVICE_CODE;
#endif
}

template <int KW, int AUX, bool W19A = false>
static __global__ void __launch_bounds__(KW * 64, 8)
q8mf6_direct_m1_nosk_ksplit_preq(const char * __restrict__ W, const uint32_t wbytes,
                                 const int32_t * __restrict__ aq, const float * __restrict__ ad,
                                 const int S, float * __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    static_assert(KW == 2 || KW == 4, "KW must be 2 or 4");
    __shared__ __attribute__((aligned(16))) float s_red[KW][4];

    const int tid     = threadIdx.x;
    const int w       = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane    = tid & 63;
    const int b       = blockIdx.x;
    const int rt      = b >> 4;
    const int c16     = b & 15;

    const int ks0     = (w * S) / KW;
    const int ks1     = ((w + 1) * S) / KW;

    constexpr uint32_t OOB = 0x80000000u;
    const int      q       = lane & 3;
    const bool     is_q1   = (q == 1);
    const uint32_t sh      = (q & 2) ? 0u : 2u;
    const int      bl      = (lane >> 1) & 7;
    const int      hb      = lane & 1;
    const int      sub_row = lane >> 4;
    const uint32_t x4_off  = (uint32_t) (lane >> 2) * 68u + (uint32_t) q * 16u + ((q & 2) ? 4u : 0u);
    const int      voff0   = (int) ((uint32_t) c16 * 1088u + x4_off);
    const int      voff1   = is_q1 ? (voff0 + 16) : (int) OOB;

    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(aq, (uint32_t) ks1 * 256u);
    const q8mf_v4i drsrc = q8mf_make_rsrc(ad, (uint32_t) ks1 * 32u);

    struct regs {
        q8mf_v4i a;
        float    da;
        q8mf_v4i w;
        int      w4;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8MF_WSTAGE;
    int iks = ks0;
    auto issue_next = [&](regs & R) __attribute__((always_inline)) {
        const bool live = iks < ks1;
        if constexpr (W19A) {
            const int blk = iks * 8 + bl;
            R.a  = q8mf_buf_x4(arsrc, blk * 32 + hb * 16, 0, 0);
            R.da = __int_as_float(q8mf_buf_x1(drsrc, blk * 4, 0, 0));
            asm volatile("" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8MF_WSTAGE) : 0;
        R.w  = q8mf_buf_x4(wrsrc, live ? voff0 : (int) OOB, soff, AUX);
        R.w4 = q8mf_buf_x1(wrsrc, live ? voff1 : (int) OOB, soff, AUX);
        if constexpr (W19A) {
            __builtin_amdgcn_sched_barrier(0);
        }
        ++iks;
    };

    float acc = 0.0f;
    auto step = [&](const regs & R, const int ks) __attribute__((always_inline)) {
        const int blk = ks * 8 + bl;
        const q8mf_v4i a  = W19A ? R.a : *(const q8mf_v4i *) (aq + blk * 8 + hb * 4);
        const float    da = W19A ? R.da : ad[blk];
        q8mf6_dpp_dot_pair(R.w, R.w4, q, sh, a, da, acc);
        if constexpr (W19A) {
            // Keep each stage fused before refilling its registers.
            asm volatile("" : "+v"(acc));
        }
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");

    if constexpr (W19A) {
        int ks = ks0;
        for (; ks + 1 < ks1; ks += 2) {
            step(R[0], ks);
            issue_next(R[0]);
            step(R[1], ks + 1);
            issue_next(R[1]);
        }
        if (ks < ks1) {
            step(R[0], ks);
        }
    } else {
        for (int ks = ks0; ks < ks1; ks += 2) {
            step(R[0], ks);
            issue_next(R[0]);
            if (ks + 1 < ks1) {
                step(R[1], ks + 1);
                issue_next(R[1]);
            }
        }
    }

    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(acc));
    if ((lane & 15) == 15) {
        s_red[w][sub_row] = acc;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = s_red[0][tid];
#pragma unroll
        for (int ww = 1; ww < KW; ++ww) {
            tot += s_red[ww][tid];
        }
        out[4 * b + tid] = tot;
    }
#else
    GGML_UNUSED_VARS(W, wbytes, aq, ad, S, out);
    NO_DEVICE_CODE;
#endif
}

// GGML_HIP_Q8_MF6_NOSK_M1 (default 1; 0 = fall back to Stream-K q8mf6_direct_m1 for ABBA)
static bool q8mf6_nosk_m1_on() {
    static const bool on = q8mf_env_int("GGML_HIP_Q8_MF6_NOSK_M1", 1) != 0;
    return on;
}

// GGML_HIP_Q8_MF6_NOSK_MIN_N (default 2048: covers 35B-A3B [2048, 4096] ssm_out/attn_output)
static int q8mf6_nosk_min_n() {
    static const int v = q8mf_env_int("GGML_HIP_Q8_MF6_NOSK_MIN_N", 2048);
    return v;
}

// GGML_HIP_Q8_MF6_NOSK_R8 (default 1; 0 = 4-row nosk), MIN_N (default 8192), MIN_S (default 12 -> K >= 3072)
static bool q8mf6_nosk_r8_on() {
    static const bool on = q8mf_env_int("GGML_HIP_Q8_MF6_NOSK_R8", 1) != 0;
    return on;
}

static int q8mf6_nosk_r8_min_n() {
    static const int v = q8mf_env_int("GGML_HIP_Q8_MF6_NOSK_R8_MIN_N", 8192);
    return v;
}

static int q8mf6_nosk_r8_min_s() {
    static const int v = q8mf_env_int("GGML_HIP_Q8_MF6_NOSK_R8_MIN_S", 12);
    return v;
}

// GGML_HIP_Q8_MF6_NOSK_KSPLIT (default 2: 2-wave K-split in LDS for N <= 2048 && S >= 8; 0/1 = 1-wave, 4 = 4-wave)
static int q8mf6_nosk_ksplit() {
    static const int v = q8mf_env_int("GGML_HIP_Q8_MF6_NOSK_KSPLIT", 2);
    return v;
}

// GGML_HIP_Q8_MF6_INLINE (default 1; 0 = q8mf_pre_i8 + q8mf6_mul_mat_det for M == 1, for ABBA)
static bool q8mf6_inline_on() {
    static const bool on = q8mf_env_int("GGML_HIP_Q8_MF6_INLINE", 1) != 0;
    return on;
}

// GGML_HIP_Q8_MF6_DIRECT_M1 (default 1; 0 = fall back to q8mf6_inline_m1 for ABBA)
static bool q8mf6_direct_m1_on() {
    static const bool on = q8mf_env_int("GGML_HIP_Q8_MF6_DIRECT_M1", 1) != 0;
    return on;
}

// Shared four-row main eligibility; evaluated before allocation.
// This predicate is also used before allocation; it must not inspect data alignment.
static bool q8mf_w16_main_supported(const ggml_tensor * main, int cc) {
#if defined(GGML_USE_HIP)
    static const bool preq = q8mf_env_int("GGML_HIP_Q8_MF6_NOSK_PREQ", 1) != 0;
    const q8mf_cfg & cfg = q8mf_get_cfg();
    if (!preq || !GGML_CUDA_CC_IS_CDNA2(cc) || cfg.variant != 6 || !cfg.det ||
        cfg.poison || cfg.tamper || cfg.wg != 0 || !q8mf6_inline_on() || !q8mf6_direct_m1_on() ||
        !q8mf6_nosk_m1_on() || !main || main->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = main->src[0];
    const ggml_tensor * x = main->src[1];
    if (!w || !x || w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        !ggml_cuda_q8ip_is_stage(w) ||
        ggml_cuda_q8pc_is_packed(w) ||
        w->ne[0] % 1024 != 0 || w->ne[1] % 64 != 0 || w->ne[1] < q8mf6_nosk_min_n() ||
        ggml_nbytes(w) >= 0x7fff0000ull || !ggml_is_contiguous(w) || !ggml_is_contiguous(main) ||
        w->ne[2] != 1 || w->ne[3] != 1 || main->type != GGML_TYPE_F32 ||
        x->ne[0] != w->ne[0] || main->ne[0] != w->ne[1] ||
        main->ne[1] != 1 || main->ne[2] != 1 || main->ne[3] != 1 ||
        ggml_get_op_params_i32(main, 0) != GGML_PREC_DEFAULT) {
        return false;
    }
    const int64_t N = w->ne[1], S = w->ne[0] / 256;
    // Preserve the existing main GEMV's arithmetic: r8 and K-split have different lane mappings.
    static const int preq_kw = q8mf_env_int("GGML_HIP_Q8_MF6_PREQ_KSPLIT", 2);
    return !(q8mf6_nosk_r8_on() && ((N >= q8mf6_nosk_r8_min_n() && S >= q8mf6_nosk_r8_min_s()) || N >= 65536)) &&
           !(N <= 2048 && S >= 8 && preq_kw == 2);
#else
    GGML_UNUSED_VARS(main, cc);
    return false;
#endif
}

bool ggml_cuda_q8mf_triple_w16a_supported(const ggml_tensor * main, const ggml_tensor * mm1,
                                         const ggml_tensor * mm2, int cc, bool extension) {
    static const bool enabled_a = q8mf_env_int("GGML_HIP_Q8MF_TRIPLE_W16A", 1) != 0;
    static const bool enabled_b = q8mf_env_int("GGML_HIP_Q8MF_TRIPLE_W16B", 1) != 0;
    return (extension ? enabled_b : enabled_a) && q8mf_w16_main_supported(main, cc) &&
        ggml_cuda_q8_m1_pair_supported(mm1, mm2, cc) && main->src[1] == mm1->src[1] &&
        main->src[0]->ne[0] == mm1->src[0]->ne[0] &&
        !ggml_cuda_q8ip_is_packed(mm1->src[0]) && !ggml_cuda_q8ip_is_packed(mm2->src[0]) &&
        mm1->ne[0] == mm1->src[0]->ne[1] && mm2->ne[0] == mm2->src[0]->ne[1];
}

bool ggml_cuda_q8mf_bf16_w16b_supported(const ggml_tensor * main, const ggml_tensor * small, int cc) {
    static const bool enabled = q8mf_env_int("GGML_HIP_Q8MF_TRIPLE_W16B", 1) != 0;
    static const bool mmvf = q8mf_env_int("GGML_HIP_MMVF_CDNA_M1", 1) != 0;
    static const bool wave6g = q8mf_env_int("GGML_HIP_MMVF_WAVE6G", 1) != 0;
    if (!enabled || !mmvf || !wave6g || !q8mf_w16_main_supported(main, cc) ||
        !small || small->op != GGML_OP_MUL_MAT || !small->src[0] ||
        small->src[1] != main->src[1]) {
        return false;
    }
    const ggml_tensor * w = small->src[0];
    return w->type == GGML_TYPE_BF16 && small->type == GGML_TYPE_F32 &&
        w->ne[0] == main->src[0]->ne[0] && w->ne[1] > 0 && w->ne[1] <= 512 &&
        w->ne[2] == 1 && w->ne[3] == 1 && small->ne[0] == w->ne[1] &&
        small->ne[1] == 1 && small->ne[2] == 1 && small->ne[3] == 1 &&
        ggml_is_contiguous(w) && ggml_is_contiguous(small) &&
        ggml_get_op_params_i32(small, 0) == GGML_PREC_DEFAULT;
}

// WAVE 17A: two packed siblings, optionally followed by two natural Q8 rows
// or Qwen4 split-qkv/z's merged BF16 beta/alpha. No allocation/data checks here.
bool ggml_cuda_q8mf_quad_w17a_supported(const ggml_tensor * a, const ggml_tensor * b,
                                      const ggml_tensor * c, const ggml_tensor * d, int cc) {
    static const bool enabled = q8mf_env_int("GGML_HIP_Q8MF_QUAD_W17A", 1) != 0;
    if (!enabled || !q8mf_w16_main_supported(a, cc) || !q8mf_w16_main_supported(b, cc) ||
        a->src[1] != b->src[1] || a->src[0]->ne[0] != b->src[0]->ne[0]) {
        return false;
    }
    if (!c) {
        return d == nullptr;
    }
    if (!d) {
        return ggml_cuda_q8mf_bf16_w16b_supported(a, c, cc);
    }
    return ggml_cuda_q8_m1_pair_supported(c, d, cc) && c->src[1] == a->src[1] &&
        c->src[0]->ne[0] == a->src[0]->ne[0] && c->src[0]->ne[1] > 0 &&
        !ggml_cuda_q8ip_is_packed(c->src[0]) && !ggml_cuda_q8ip_is_packed(d->src[0]) &&
        c->ne[0] == c->src[0]->ne[1] && d->ne[0] == d->src[0]->ne[1];
}

bool ggml_cuda_q8mf_quad_w17a_try(ggml_backend_cuda_context & ctx, ggml_tensor * a,
                                ggml_tensor * b, ggml_tensor * c, ggml_tensor * d) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q8mf_quad_w17a_supported(a, b, c, d, ggml_cuda_info().devices[ctx.device].cc) ||
        (d && !ggml_cuda_q8_m1_pair_eligible(ctx, c, d)) ||
        (((uintptr_t) a->src[1]->data) & 15u)) {
        return false;
    }
    const ggml_tensor * ops[] = { a, b, c, d };
    const int count = d ? 4 : c ? 3 : 2;
    auto overlaps = [](const ggml_tensor * x, const ggml_tensor * y) {
        const uintptr_t xp = (uintptr_t) x->data, yp = (uintptr_t) y->data;
        return xp <= yp ? yp - xp < ggml_nbytes(x) : xp - yp < ggml_nbytes(y);
    };
    for (int i = 0; i < count; ++i) {
        const ggml_tensor * dst = ops[i];
        if (!dst->data || (((uintptr_t) dst->data) & 3u) || ctx.ak_tf3_consumer_act.count(dst) ||
            !dst->src[0]->data || (((uintptr_t) dst->src[0]->data) & (i < 2 ? 15u : 3u))) {
            return false;
        }
        for (int j = 0; j < count; ++j) {
            if (!ops[j]->src[1]->data || overlaps(dst, ops[j]->src[0]) ||
                overlaps(dst, ops[j]->src[1]) || (i != j && overlaps(dst, ops[j]))) {
                return false;
            }
        }
    }
    const int32_t * aq = nullptr;
    const float * ad = nullptr;
    const int K = a->src[0]->ne[0];
    if (!ggml_cuda_q8_m1_preq_ensure(ctx, a->src[1]->data, K / 32, 1, 0u,
                                    &aq, &ad, nullptr, true)) {
        return false;
    }
    const int blocks_b = b->ne[0] / 4;
    const int blocks = a->ne[0] / 4 + blocks_b;
    const int small_n = c ? c->ne[0] : 0;
    const dim3 grid(blocks + (d ? 2 * small_n : small_n), 1, 1);
#define W17A_LAUNCH(A, T, B) \
    Q8MF_W19A_DISPATCH(q8mf6_direct_m1_nosk_preq<A, T, B, true, W19A><<<grid, 64, 0, ctx.stream()>>>( \
        (const char *) a->src[0]->data, ggml_nbytes(a->src[0]), aq, ad, K / 256, (float *) a->data, \
        c ? (const char *) c->src[0]->data : nullptr, d ? (const char *) d->src[0]->data : nullptr, \
        c ? ggml_nbytes(c->src[0]) : 0, small_n, blocks, \
        c ? (float *) c->data : nullptr, d ? (float *) d->data : nullptr, (const float *) a->src[1]->data, \
        (const char *) b->src[0]->data, ggml_nbytes(b->src[0]), blocks_b, (float *) b->data))
    if (q8mf_get_cfg().slc) {
        if (d) { W17A_LAUNCH(2, true, false); }
        else if (c) { W17A_LAUNCH(2, false, true); }
        else { W17A_LAUNCH(2, false, false); }
    } else {
        if (d) { W17A_LAUNCH(0, true, false); }
        else if (c) { W17A_LAUNCH(0, false, true); }
        else { W17A_LAUNCH(0, false, false); }
    }
#undef W17A_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, a, b, c, d);
    return false;
#endif
}

bool ggml_cuda_q8mf_triple_w16a_try(ggml_backend_cuda_context & ctx, ggml_tensor * main,
                                   ggml_tensor * mm1, ggml_tensor * mm2, bool extension) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_q8mf_triple_w16a_supported(main, mm1, mm2, cc, extension) ||
        !ggml_cuda_q8_m1_pair_eligible(ctx, mm1, mm2) ||
        (((uintptr_t) main->src[0]->data) & 15u) || (((uintptr_t) main->data) & 3u) ||
        (((uintptr_t) mm1->data) & 3u) || (((uintptr_t) mm2->data) & 3u) ||
        ctx.ak_tf3_consumer_act.count(main)) {
        return false;
    }
    // Reject partial aliases as well as identical pointers, including static weights.
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t ap = (uintptr_t) a->data, bp = (uintptr_t) b->data;
        return ap <= bp ? bp - ap < ggml_nbytes(a) : ap - bp < ggml_nbytes(b);
    };
    for (const ggml_tensor * dst : { main, mm1, mm2 }) {
        if (!dst->data) {
            return false;
        }
        for (const ggml_tensor * src : { main->src[0], mm1->src[0], mm2->src[0], main->src[1] }) {
            if (!src->data || overlaps(dst, src)) {
                return false;
            }
        }
    }
    if (overlaps(main, mm1) || overlaps(main, mm2) || overlaps(mm1, mm2)) {
        return false;
    }
    const ggml_tensor * w = main->src[0];
    const int32_t * aq = nullptr;
    const float * ad = nullptr;
    static const int64_t min_bytes = (int64_t) q8mf_env_int("GGML_HIP_Q8_M1_PREQ_MIN_MB", 24) * (1024ll * 1024ll);
    if (!ggml_cuda_q8_m1_preq_ensure(ctx, main->src[1]->data, w->ne[0] / 32, 1, 0u,
                                    &aq, &ad, nullptr, extension || (int64_t) ggml_nbytes(w) >= min_bytes)) {
        return false;
    }
    const int blocks = w->ne[1] / 4;
    const int small_n = mm1->src[0]->ne[1];
    const dim3 grid(blocks + 2 * small_n, 1, 1);
    // The pair and main cache-policy knobs are independent; arithmetic is unaffected.
    if (q8mf_get_cfg().slc) {
        Q8MF_W19A_DISPATCH(q8mf6_direct_m1_nosk_preq<2, true, false, false, W19A><<<grid, 64, 0, ctx.stream()>>>(
            (const char *) w->data, ggml_nbytes(w), aq, ad, w->ne[0] / 256, (float *) main->data,
            (const char *) mm1->src[0]->data, (const char *) mm2->src[0]->data,
            ggml_nbytes(mm1->src[0]), small_n, blocks, (float *) mm1->data, (float *) mm2->data));
    } else {
        Q8MF_W19A_DISPATCH(q8mf6_direct_m1_nosk_preq<0, true, false, false, W19A><<<grid, 64, 0, ctx.stream()>>>(
            (const char *) w->data, ggml_nbytes(w), aq, ad, w->ne[0] / 256, (float *) main->data,
            (const char *) mm1->src[0]->data, (const char *) mm2->src[0]->data,
            ggml_nbytes(mm1->src[0]), small_n, blocks, (float *) mm1->data, (float *) mm2->data));
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, main, mm1, mm2, extension);
    return false;
#endif
}

bool ggml_cuda_q8mf_bf16_w16b_try(ggml_backend_cuda_context & ctx, ggml_tensor * main, ggml_tensor * small) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_q8mf_bf16_w16b_supported(main, small, ggml_cuda_info().devices[ctx.device].cc) ||
        ctx.ak_tf3_consumer_act.count(main)) {
        return false;
    }
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t ap = (uintptr_t) a->data, bp = (uintptr_t) b->data;
        return ap <= bp ? bp - ap < ggml_nbytes(a) : ap - bp < ggml_nbytes(b);
    };
    for (const ggml_tensor * t : {main->src[0], small->src[0], main->src[1]}) {
        if (!t->data || ((uintptr_t) t->data & 15u)) {
            return false;
        }
    }
    if (!main->data || !small->data || ((uintptr_t) main->data & 3u) ||
        ((uintptr_t) small->data & 3u) || overlaps(main, small)) {
        return false;
    }
    for (const ggml_tensor * dst : {main, small}) {
        for (const ggml_tensor * src : {main->src[0], small->src[0], main->src[1]}) {
            if (overlaps(dst, src)) {
                return false;
            }
        }
    }
    const ggml_tensor * w = main->src[0];
    const int32_t * aq = nullptr;
    const float * ad = nullptr;
    if (!ggml_cuda_q8_m1_preq_ensure(ctx, main->src[1]->data, w->ne[0] / 32, 1, 0u,
                                    &aq, &ad, nullptr, true)) {
        return false;
    }
    const int blocks = w->ne[1] / 4;
    const dim3 grid(blocks + small->ne[0], 1, 1);
#define W16B_BF16_LAUNCH(A) \
    Q8MF_W19A_DISPATCH(q8mf6_direct_m1_nosk_preq<A, false, true, false, W19A><<<grid, 64, 0, ctx.stream()>>>( \
        (const char *) w->data, ggml_nbytes(w), aq, ad, w->ne[0] / 256, (float *) main->data, \
        (const char *) small->src[0]->data, nullptr, 0, small->ne[0], blocks, \
        (float *) small->data, nullptr, (const float *) main->src[1]->data))
    if (q8mf_get_cfg().slc) {
        W16B_BF16_LAUNCH(2);
    } else {
        W16B_BF16_LAUNCH(0);
    }
#undef W16B_BF16_LAUNCH
    return true;
#else
    GGML_UNUSED_VARS(ctx, main, small);
    return false;
#endif
}

static void ggml_cuda_mul_mat_q8_mf6(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                     const ggml_tensor * src1_gate = nullptr, bool flattened = false) {
    const q8mf_cfg & cfg = q8mf_get_cfg();
    size_t batch_xs = 0, batch_ds = 0;
    const int batch = q8mf_batch_ne2(src0, src1, dst, batch_xs, batch_ds);
    const int M0 = batch ? batch : (int) src1->ne[1];
    const bool m32 = M0 > Q8MF_MAXM;
    {
        static std::atomic<int64_t> n_calls{0};
        if (n_calls.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8_mf: V5 4-WG/CU half-tile packed path ran (call 1, GGML_HIP_Q8_MF=6, P=2, inline=%d, slc=%d, reduce=%s, %s)\n",
                (int) q8mf6_inline_on(), cfg.slc, cfg.det ? "det-ticket" : "atomic", q8mf6_build_marker);
        }
    }
    cudaStream_t stream = ctx.stream();
    const int     N      = (int) src0->ne[1];
    const int     M      = M0;
    const int     nblk   = (int) (src0->ne[0] / 32);
    const int64_t s1     = (batch ? batch_xs : src1->nb[1]) / sizeof(float);
    const int64_t dst_s1 = (batch ? batch_ds : dst->nb[1]) / sizeof(float);
    const int     S      = nblk / Q8MF_KS;
    const int     n_ft   = N / Q8MF_RT;
    const int     n_ht   = n_ft * 2;
    const int     U      = n_ht * S;
    const int     U_r64  = n_ft * S;
    const int     ncu    = ggml_cuda_info().devices[ctx.device].nsm;
    GGML_ASSERT(M >= 1 && M <= (m32 ? 2 * Q8MF_MAXM : Q8MF_MAXM) && (!m32 || cfg.det) && nblk % Q8MF_KS == 0 && N % Q8MF_RT == 0);
    bool tf3_pre = false;   // TF3 pre-quantized act available for this consumer -> keep the pre-pass-based kernel
    if (!flattened && !m32 && src1_gate == nullptr && !ctx.ak_tf3_act_ready.empty()) {
        auto it = ctx.ak_tf3_consumer_act.find(dst);
        tf3_pre = it != ctx.ak_tf3_consumer_act.end() && ctx.ak_tf3_act_ready.count(it->second) && it->second->data != nullptr;
    }
    static const bool w33k_en = q8mf_env_int("GGML_HIP_Q8MF_W33K", 1) != 0; // Wave 33K: default ON (=0 disables)
    const bool w33k = w33k_en && cfg.det && M >= 2 && M <= Q8MF_MAXM;
    static const bool preq_batch_w32nv2 = q8mf_env_int("GGML_HIP_Q8MF6_PREQ_BATCH_W32NV2", 1) != 0;
    static const bool nosk_mfma_w32nv2 = q8mf_env_int("GGML_HIP_Q8MF6_NOSK_MFMA_W32NV2", 0) != 0;
    static const int nosk_min_ht_w32nv2 = std::max(1, q8mf_env_int("GGML_HIP_Q8MF6_NOSK_MFMA_W32NV2_MIN_HT", 128));
    const bool nosk_mt_ok = nosk_mfma_w32nv2 && cfg.det && M >= 2 && M <= 8 &&
        n_ht >= nosk_min_ht_w32nv2 && cfg.wg == 0 && !cfg.poison && !cfg.tamper && src1_gate == nullptr;
    const bool batch_inline = batch && cfg.det && !tf3_pre && q8mf6_inline_on() &&
        !w33k && !preq_batch_w32nv2 && src1_gate == nullptr && !cfg.poison && !cfg.tamper;
    const int inline_cnt = M <= 2 ? 2 : (M <= 4 ? 4 : 8);
    const bool inline_ok    = cfg.det && !tf3_pre && q8mf6_inline_on() && !m32 && M == 1;
    const bool direct_m1_ok = inline_ok && q8mf6_direct_m1_on() && ggml_nbytes(src0) < 0x7fff0000ull;
    const bool nosk_m1_ok   = !flattened && direct_m1_ok && src1_gate == nullptr && q8mf6_nosk_m1_on() &&
                              N >= q8mf6_nosk_min_n() && (((uintptr_t) src1->data) & 15u) == 0 && cfg.wg == 0;
    static const bool r64_m32_en = q8mf_env_int("GGML_HIP_Q8_MF6_R64_M32", 1) != 0;
    const bool r64_m32_ok = cfg.det && !inline_ok && m32 && cfg.wg == 0 && r64_m32_en && U_r64 >= 6 * ncu;
    if (nosk_m1_ok) {
        const char *   W_d    = (const char *) src0->data;
        const uint32_t wbytes = (uint32_t) ggml_nbytes(src0);
        const int      kw     = q8mf6_nosk_ksplit();

        static const bool nosk_preq_en = q8mf_env_int("GGML_HIP_Q8_MF6_NOSK_PREQ", 1) != 0;
        static const int  preq_kw_2048 = q8mf_env_int("GGML_HIP_Q8_MF6_PREQ_KSPLIT", 2);
        static const int64_t preq_min_bytes = (int64_t) q8mf_env_int("GGML_HIP_Q8_M1_PREQ_MIN_MB", 24) * (1024ll * 1024ll);
        const bool allow_launch = (int64_t) ggml_nbytes(src0) >= preq_min_bytes;
        const int32_t * aq = nullptr;
        const float   * ad = nullptr;
        if (nosk_preq_en && ggml_cuda_q8_m1_preq_ensure(ctx, src1->data, nblk, 1, 0u, &aq, &ad, nullptr, allow_launch)) {
            if (!allow_launch) {
                // WAVE 7C-R3 witness: a below-PREQ_MIN_MB GEMV (e.g. 2048x4096 out-proj) consumed a producer-emitted
                // {aq, ad} (GDN sub-layer / attention gate / norm epilogue) instead of inline re-quantization.
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_INFO("ggml_cuda_q8_mf: nosk M=1 GEMV consumed producer-emitted Q8_1 (N=%d, K=%d, %s)\n",
                        N, nblk * 32, (N <= 2048 && S >= 8 && preq_kw_2048 == 2) ? "ksplit_preq<2>" : "nosk_preq");
                }
            }
            if (q8mf6_nosk_r8_on() && ((N >= q8mf6_nosk_r8_min_n() && S >= q8mf6_nosk_r8_min_s()) || N >= 65536)) {
                const dim3 grid(N / 8, 1, 1);
                if (cfg.slc) {
                    Q8MF_W19A_DISPATCH(q8mf6_direct_m1_nosk_r8_preq<2, W19A><<<grid, 64, 0, stream>>>(W_d, wbytes, aq, ad, S, (float *) dst->data));
                } else {
                    Q8MF_W19A_DISPATCH(q8mf6_direct_m1_nosk_r8_preq<0, W19A><<<grid, 64, 0, stream>>>(W_d, wbytes, aq, ad, S, (float *) dst->data));
                }
            } else if (N <= 2048 && S >= 8 && preq_kw_2048 == 2) {
                const dim3 grid(N / 4, 1, 1);
                if (cfg.slc) {
                    Q8MF_W19A_DISPATCH(q8mf6_direct_m1_nosk_ksplit_preq<2, 2, W19A><<<grid, 128, 0, stream>>>(W_d, wbytes, aq, ad, S, (float *) dst->data));
                } else {
                    Q8MF_W19A_DISPATCH(q8mf6_direct_m1_nosk_ksplit_preq<2, 0, W19A><<<grid, 128, 0, stream>>>(W_d, wbytes, aq, ad, S, (float *) dst->data));
                }
            } else {
                const dim3 grid(N / 4, 1, 1);
                if (cfg.slc) {
                    Q8MF_W19A_DISPATCH(q8mf6_direct_m1_nosk_preq<2, false, false, false, W19A><<<grid, 64, 0, stream>>>(W_d, wbytes, aq, ad, S, (float *) dst->data));
                } else {
                    Q8MF_W19A_DISPATCH(q8mf6_direct_m1_nosk_preq<0, false, false, false, W19A><<<grid, 64, 0, stream>>>(W_d, wbytes, aq, ad, S, (float *) dst->data));
                }
            }
            return;
        }

        if (q8mf6_nosk_r8_on() && ((N >= q8mf6_nosk_r8_min_n() && S >= q8mf6_nosk_r8_min_s()) || N >= 65536)) {
            const dim3 grid(N / 8, 1, 1);
            if (cfg.slc) {
                q8mf6_direct_m1_nosk_r8<2><<<grid, 64, 0, stream>>>(W_d, wbytes, (const float *) src1->data, S, (float *) dst->data);
            } else {
                q8mf6_direct_m1_nosk_r8<0><<<grid, 64, 0, stream>>>(W_d, wbytes, (const float *) src1->data, S, (float *) dst->data);
            }
        } else if (N <= 2048 && S >= 8 && (kw == 2 || kw == 4)) {
            const dim3 grid(N / 4, 1, 1);
            if (kw == 4) {
                if (cfg.slc) {
                    q8mf6_direct_m1_nosk_ksplit<4, 2><<<grid, 256, 0, stream>>>(W_d, wbytes, (const float *) src1->data, S, (float *) dst->data);
                } else {
                    q8mf6_direct_m1_nosk_ksplit<4, 0><<<grid, 256, 0, stream>>>(W_d, wbytes, (const float *) src1->data, S, (float *) dst->data);
                }
            } else {
                if (cfg.slc) {
                    q8mf6_direct_m1_nosk_ksplit<2, 2><<<grid, 128, 0, stream>>>(W_d, wbytes, (const float *) src1->data, S, (float *) dst->data);
                } else {
                    q8mf6_direct_m1_nosk_ksplit<2, 0><<<grid, 128, 0, stream>>>(W_d, wbytes, (const float *) src1->data, S, (float *) dst->data);
                }
            }
        } else {
            const dim3 grid(N / 4, 1, 1);
            if (cfg.slc) {
                q8mf6_direct_m1_nosk<2><<<grid, 64, 0, stream>>>(W_d, wbytes, (const float *) src1->data, S, (float *) dst->data);
            } else {
                q8mf6_direct_m1_nosk<0><<<grid, 64, 0, stream>>>(W_d, wbytes, (const float *) src1->data, S, (float *) dst->data);
            }
        }
        return;
    }
    const int  G = r64_m32_ok ? 3 * ncu
                              : std::max(1, std::min(cfg.wg > 0 ? cfg.wg : (direct_m1_ok ? 8 : (inline_ok ? 6 : (m32 ? 3 : 4))) * ncu, U));
    const size_t abytes = (size_t) S * Q8MF_A1 * (m32 ? 2 : 1);
    float * d = (float *) dst->data;
    char * pre_act = nullptr;
    bool   dst_zeroed = false;
    if (!flattened && !m32 && src1_gate == nullptr && !ctx.ak_tf3_act_ready.empty()) {
        auto it = ctx.ak_tf3_consumer_act.find(dst);
        if (it != ctx.ak_tf3_consumer_act.end() && ctx.ak_tf3_act_ready.count(it->second) && it->second->data != nullptr) {
            pre_act    = (char *) it->second->data;
            dst_zeroed = ctx.ak_tf3_dst_zeroed.count(dst) > 0;
        }
    }
    ggml_cuda_pool_alloc<char> act;
    char * act_ptr = pre_act;
    if (inline_ok || batch_inline) {
        // inline-quantizing kernels read src1 directly: no act pool, no q8mf_pre_i8 launch
    } else if (act_ptr != nullptr) {
        if (!cfg.det && !dst_zeroed) {
            CUDA_CHECK(cudaMemsetAsync(d, 0, (size_t) M * dst_s1 * sizeof(float), stream));
        }
        static std::atomic<uint64_t> n_tf3_hits{0};
        if (n_tf3_hits.fetch_add(1) == 0) {
            fprintf(stderr, "ggml_cuda_q8mf_tf3: C25-TAILFUSE3 consumer reused pre-quantized act (path=V5I, dst_zeroed=%d, M=%d, K=%d, N=%d)\n",
                    (int) dst_zeroed, M, (int) src0->ne[0], N);
            GGML_LOG_INFO("ggml_cuda_q8mf_tf3: C25-TAILFUSE3 consumer reused pre-quantized act (path=V5I, dst_zeroed=%d, M=%d, K=%d, N=%d)\n",
                          (int) dst_zeroed, M, (int) src0->ne[0], N);
        }
    } else {
        act.alloc(ctx.pool(), abytes);
        act_ptr = act.get();
        // det: z_ptr == nullptr, so blocks with blockIdx.y >= M have no side effect except writing zero act for padded columns.
        // Cover whole 4-column groups (the kernels load 2- and 4-column chunks); atomic mode keeps the full grid (dst zeroing).
        const int gy = cfg.det ? std::min(m32 ? 2 * Q8MF_MAXM : Q8MF_MAXM, (M + 3) & ~3) : Q8MF_MAXM;
        const dim3 grid((nblk + 7) / 8, gy, 1);
        float * z_ptr = cfg.det ? nullptr : d;
        const int64_t z_s1 = cfg.det ? 0 : dst_s1;
        const int z_N = cfg.det ? 0 : N;
        if (src1_gate == nullptr) {
            q8mf_pre_i8<<<grid, 256, 0, stream>>>((const float *) src1->data, s1, nblk, M, act_ptr, nullptr, 0, z_ptr, z_s1, z_N);
        } else {
            q8mf_pre_i8<<<grid, 256, 0, stream>>>((const float *) src1->data, s1, nblk, M, act_ptr, nullptr, 0, z_ptr, z_s1, z_N,
                (const float *) src1_gate->data, src1_gate->nb[1] / sizeof(float));
        }
    }
    const char *   W      = (const char *) src0->data;
    const uint32_t wbytes = (uint32_t) ggml_nbytes(src0);
    if (nosk_mt_ok) {
#define Q8MF6_NOSK(C, AA) q8mf6_mul_mat_det<2, AA, C, true><<<n_ht, Q8MF_NT, 0, stream>>>( \
            W, wbytes, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1, nullptr, nullptr, \
            (const float *) src1->data, s1)
#define Q8MF6_NOSK_CASE(C) case C: if (cfg.slc) { Q8MF6_NOSK(C, 2); } else { Q8MF6_NOSK(C, 0); } break
        if (batch_inline) {
            switch (inline_cnt) {
                Q8MF6_NOSK_CASE(2); Q8MF6_NOSK_CASE(4); Q8MF6_NOSK_CASE(8);
            }
        } else {
            if (cfg.slc) { Q8MF6_NOSK(0, 2); } else { Q8MF6_NOSK(0, 0); }
        }
#undef Q8MF6_NOSK_CASE
#undef Q8MF6_NOSK
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (cfg.det) {
        const size_t part_elems = inline_ok ? (size_t) G * 2 * 32
                                            : (size_t) G * 2 * (r64_m32_ok ? 2 : 1) * (m32 ? 2 : 1) * Q8MF_MAXM * 32;
        ggml_cuda_pool_alloc<float> part(ctx.pool(), part_elems);
        uint32_t * tickets = q8mf_get_tickets(ctx.device, (size_t) (r64_m32_ok ? n_ft : n_ht), stream);
        if (cfg.poison) {
            CUDA_CHECK(cudaMemsetAsync(part.get(), 0xa5, part_elems * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d, 0xa5, (size_t) M * dst_s1 * sizeof(float), stream));
        }
#define Q8MF6_W33K(AA)    q8mf6_mul_mat_det<2, AA, 0, false, true><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1, part.get(), tickets)
#define Q8MF6_DET(AA)     q8mf6_mul_mat_det<2, AA><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1, part.get(), tickets)
#define Q8MF6_M32(AA)     q8mf6_mul_mat_det_m32<AA><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1, part.get(), tickets)
#define Q8MF6_R64_M32(AA) q8mf6_mul_mat_det_r64_m32<AA><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, act_ptr, (uint32_t) abytes, S, U_r64, G, M, d, dst_s1, part.get(), tickets)
#define Q8MF6_IN1(AA, FS) q8mf6_inline_m1<AA, FS><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, (const float *) src1->data, S, U, G, M, d, dst_s1, part.get(), tickets, gate_ptr)
#define Q8MF6_DR1(AA, FS) q8mf6_direct_m1<AA, FS><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, (const float *) src1->data, S, U, G, M, d, dst_s1, part.get(), tickets, gate_ptr)
        const float * gate_ptr = src1_gate != nullptr ? (const float *) src1_gate->data : nullptr;
        const bool    fs       = src1_gate != nullptr;
        if (direct_m1_ok) {
            if (fs) { if (cfg.slc) { Q8MF6_DR1(2, true); } else { Q8MF6_DR1(0, true); } }
            else    { if (cfg.slc) { Q8MF6_DR1(2, false); } else { Q8MF6_DR1(0, false); } }
        } else if (batch_inline) {
#define Q8MF6_BATCH(C, A) q8mf6_mul_mat_det<2, A, C><<<G, Q8MF_NT, 0, stream>>>( \
                W, wbytes, nullptr, 0u, S, U, G, M, d, dst_s1, part.get(), tickets, (const float *) src1->data, s1)
#define Q8MF6_BATCH_CASE(C) case C: if (cfg.slc) { Q8MF6_BATCH(C, 2); } else { Q8MF6_BATCH(C, 0); } break
            switch (inline_cnt) {
                Q8MF6_BATCH_CASE(2); Q8MF6_BATCH_CASE(4); Q8MF6_BATCH_CASE(8);
            }
#undef Q8MF6_BATCH_CASE
#undef Q8MF6_BATCH
        } else if (inline_ok) {
            if (fs) { if (cfg.slc) { Q8MF6_IN1(2, true); } else { Q8MF6_IN1(0, true); } }
            else    { if (cfg.slc) { Q8MF6_IN1(2, false); } else { Q8MF6_IN1(0, false); } }
        } else if (r64_m32_ok) {
            if (cfg.slc) { Q8MF6_R64_M32(2); } else { Q8MF6_R64_M32(0); }
        } else if (m32) {
            if (cfg.slc) { Q8MF6_M32(2); } else { Q8MF6_M32(0); }
        } else if (w33k) {
            if (cfg.slc) { Q8MF6_W33K(2); } else { Q8MF6_W33K(0); }
        } else {
            if (cfg.slc) { Q8MF6_DET(2); } else { Q8MF6_DET(0); }
        }
#undef Q8MF6_DR1
#undef Q8MF6_IN1
#undef Q8MF6_R64_M32
#undef Q8MF6_M32
#undef Q8MF6_DET
#undef Q8MF6_W33K
        if (cfg.tamper && N > 0 && M > 0) {
            uint32_t bits = 0;
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(&bits, d, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            bits ^= 1u;
            CUDA_CHECK(cudaMemcpy(d, &bits, sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
    } else {
#define Q8MF6_L(AA) q8mf6_mul_mat<2, AA><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1)
        if (cfg.slc) { Q8MF6_L(2); } else { Q8MF6_L(0); }
#undef Q8MF6_L
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------------
// AK-ASM-I8GEMM-PERCHANNEL-GEMV: q8pc_mul_mat = q8mf6 (V5 4-WG/CU persistent half-tile grid, P = 2 register stages,
// 2 x mfma_i32_16x16x16i8 per 32-k block, kh-pair LDS reduction, atomic tail on split half-tiles) over the I8PC layout.
// Differences from q8mf6: a unit is 8192 B = 512 dwordx4 (thread t loads chunks t, t + 256; no third chunk), the weight
// image is written to LDS at a 272 B row pitch (chunk q -> row q >> 4, byte 16 (q & 15)) so the 16 rows a wave reads stay
// 4 banks apart, the inner loop has no per-block f16 scale load or multiply (acc += s * da), and the row scale is applied
// once at the flush (s_row from the f32 table at W + N*K). Same activation pre-pass (q8mf_pre_i8) and dst zeroing.
// ---------------------------------------------------------------------------------------------------------------------
template <int P, int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 4)
q8pc_mul_mat(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ wsc,
             const char * __restrict__ act, const uint32_t abytes,
             const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[32 * Q8PC_LROW + Q8MF_A1 + Q8MF6_RED];
    constexpr int LW = 32 * Q8PC_LROW;   // 8704 B
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);

    constexpr uint32_t OOB = 0x80000000u;
    uint32_t ab[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok = q < 256 ? 2 * (q % 8) < M : (q < 288 && 4 * ((q - 256) % 4) < M);
        ab[i] = ok ? (uint32_t) (q * 16) : OOB;
    }
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(act, abytes);

    struct regs { q8mf_v4i w[2]; q8mf_v4i a[2]; };
    int ui = u0, iht = u0 / S, iks = u0 - (u0 / S) * S;
    auto issue_next = [&](regs & R) {
        const bool live = ui < u1;
        // unit (ht, ks) at ((ht >> 1) * S + ks) * 16384 + (ht & 1) * 8192
        const uint32_t sw = live ? ((uint32_t) ((iht >> 1) * S + iks) * Q8PC_STAGE + (uint32_t) (iht & 1) * Q8PC_HB) : wbytes;
        const uint32_t sa = live ? (uint32_t) (iks * Q8MF_A1) : abytes;
        R.w[0] = q8mf_buf_x4(wrsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(wrsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        R.a[0] = q8mf_buf_x4(arsrc, (int) (sa + ab[0]), 0, 0);
        R.a[1] = q8mf_buf_x4(arsrc, (int) (sa + ab[1]), 0, 0);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };
    char * red = lds + LW + Q8MF_A1;   // dummy commit slot / kh reduction, never live together
    // chunk q = row (q >> 4), 16 B column (q & 15); tid and tid + 256 are rows tid >> 4 and 16 + (tid >> 4), same column
    const int wl0 = (tid >> 4) * Q8PC_LROW + (tid & 15) * 16;
    auto commit = [&](const regs & R) {
        *(q8mf_v4i *) (lds + wl0)                  = R.w[0];
        *(q8mf_v4i *) (lds + wl0 + 16 * Q8PC_LROW) = R.w[1];
        *(q8mf_v4i *) (lds + LW + tid * 16) = R.a[0];
        *(q8mf_v4i *) (tid < 32 ? lds + LW + (tid + 256) * 16 : red + lane * 16) = R.a[1];
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto compute = [&]() {
        const char * lw = lds + (16 * rg + j) * Q8PC_LROW + 8 * gq;
        const char * la = lds + LW;
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int    i  = 4 * kh + ii;
            const int2   wv = *(const int2 *) (lw + 32 * i);
            const int2   a  = *(const int2 *) (la + i * 512 + lane * 8);
            const float4 da = *(const float4 *) (la + Q8MF_KS * 512 + i * 64 + gq * 16);
            const q8mf_v4i z = {0, 0, 0, 0};
            q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, wv.x, z, 0, 0, 0);
            s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, wv.y, s, 0, 0, 0);
            acc[0] += (float) s[0] * da.x;
            acc[1] += (float) s[1] * da.y;
            acc[2] += (float) s[2] * da.z;
            acc[3] += (float) s[3] * da.w;
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_unit = [&](const int uc) {
        if (cks == S - 1 || uc == u1 - 1) {   // uniform
            float * rf = (float *) red;
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
                const int   ts   = cht * S;
                const bool  full = ts >= u0 && ts + S <= u1;
                const int   row  = (cht >> 1) * Q8MF_RT + (cht & 1) * 32 + 16 * rg + j;
                const float srow = wsc[row];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float v = (acc[r] + rf[(rg * 4 + r) * 64 + lane]) * srow;
                    if (c0 + r < M) {
                        float * o = out + (int64_t) (c0 + r) * out_s1 + row;
                        if (full) {
                            *o = v;
                        } else {
                            unsafeAtomicAdd(o, v);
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
            Q8MF_LDS_BARRIER();
            if (u + jj < u1) {
                compute();
                end_of_unit(u + jj);
            }
            Q8MF_LDS_BARRIER();
        }
        u += P;
    } while (u < u1);
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(wsc); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S);
    GGML_UNUSED(U); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// C26-Q8PC-M32: single-weight-stream I8PC kernel for M = 17..32 (e.g. 27B np4 DFlash2 verify M=32).
// Shares one 8704 B weight tile in LDS across two 16-col activation tiles (LW + 2*A1 + RED = 19968 B -> 3 WG/CU),
// eliminating both the ~28 GB/step q8pc_unpack cliff and any 2x weight re-streaming.
template <int P, int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 3)
q8pc_mul_mat_m32(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ wsc,
                 const char * __restrict__ act, const uint32_t abytes,
                 const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int LW = 32 * Q8PC_LROW;   // 8704 B
    __shared__ __attribute__((aligned(16))) char lds[LW + 2 * Q8MF_A1 + Q8MF6_RED];   // 19968 B -> 3 WG/CU
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);

    constexpr uint32_t OOB = 0x80000000u;
    const int M1 = M - Q8MF_MAXM;
    uint32_t ab0[2], ab1[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        ab0[i] = q < 288 ? (uint32_t) (q * 16) : OOB;
        const bool ok1 = q < 256 ? 2 * (q % 8) < M1 : (q < 288 && 4 * ((q - 256) % 4) < M1);
        ab1[i] = ok1 ? (uint32_t) (q * 16) : OOB;
    }
    const q8mf_v4i wrsrc  = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i a0rsrc = q8mf_make_rsrc(act, abytes);
    const q8mf_v4i a1rsrc = q8mf_make_rsrc(act + abytes, abytes);

    struct regs_w { q8mf_v4i w[2]; };
    struct regs_a { q8mf_v4i a0[2]; q8mf_v4i a1[2]; };
    int ui = u0, iht = u0 / S, iks = u0 - (u0 / S) * S;
    auto issue_w = [&](regs_w & R) {
        const bool live = ui < u1;
        const uint32_t sw = live ? ((uint32_t) ((iht >> 1) * S + iks) * Q8PC_STAGE + (uint32_t) (iht & 1) * Q8PC_HB) : wbytes;
        R.w[0] = q8mf_buf_x4(wrsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(wrsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };
    int aui = u0, aiks = u0 - (u0 / S) * S;
    auto issue_a = [&](regs_a & A) {
        const bool live = aui < u1;
        const uint32_t sa = live ? (uint32_t) (aiks * Q8MF_A1) : abytes;
        A.a0[0] = q8mf_buf_x4(a0rsrc, (int) (sa + ab0[0]), 0, 0);
        A.a0[1] = q8mf_buf_x4(a0rsrc, (int) (sa + ab0[1]), 0, 0);
        A.a1[0] = q8mf_buf_x4(a1rsrc, (int) (sa + ab1[0]), 0, 0);
        A.a1[1] = q8mf_buf_x4(a1rsrc, (int) (sa + ab1[1]), 0, 0);
        ++aui;
        if (++aiks == S) {
            aiks = 0;
        }
    };
    char * red = lds + LW + 2 * Q8MF_A1;
    const int wl0 = (tid >> 4) * Q8PC_LROW + (tid & 15) * 16;
    auto commit = [&](const regs_w & R, const regs_a & A) {
        *(q8mf_v4i *) (lds + wl0)                  = R.w[0];
        *(q8mf_v4i *) (lds + wl0 + 16 * Q8PC_LROW) = R.w[1];
        *(q8mf_v4i *) (lds + LW + tid * 16)                                                = A.a0[0];
        *(q8mf_v4i *) (tid < 32 ? lds + LW + (tid + 256) * 16 : red + lane * 16)           = A.a0[1];
        *(q8mf_v4i *) (lds + LW + Q8MF_A1 + tid * 16)                                      = A.a1[0];
        *(q8mf_v4i *) (tid < 32 ? lds + LW + Q8MF_A1 + (tid + 256) * 16 : red + lane * 16) = A.a1[1];
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto compute = [&]() {
        const char * lw  = lds + (16 * rg + j) * Q8PC_LROW + 8 * gq;
        const char * la0 = lds + LW;
        const char * la1 = lds + LW + Q8MF_A1;
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int    i   = 4 * kh + ii;
            const int2   wv  = *(const int2 *) (lw + 32 * i);
            const q8mf_v4i z = {0, 0, 0, 0};

            const int2   a0  = *(const int2 *) (la0 + i * 512 + lane * 8);
            const float4 da0 = *(const float4 *) (la0 + Q8MF_KS * 512 + i * 64 + gq * 16);
            q8mf_v4i s0 = __builtin_amdgcn_mfma_i32_16x16x16i8(a0.x, wv.x, z, 0, 0, 0);
            s0          = __builtin_amdgcn_mfma_i32_16x16x16i8(a0.y, wv.y, s0, 0, 0, 0);
            acc0[0] += (float) s0[0] * da0.x;
            acc0[1] += (float) s0[1] * da0.y;
            acc0[2] += (float) s0[2] * da0.z;
            acc0[3] += (float) s0[3] * da0.w;

            const int2   a1  = *(const int2 *) (la1 + i * 512 + lane * 8);
            const float4 da1 = *(const float4 *) (la1 + Q8MF_KS * 512 + i * 64 + gq * 16);
            q8mf_v4i s1 = __builtin_amdgcn_mfma_i32_16x16x16i8(a1.x, wv.x, z, 0, 0, 0);
            s1          = __builtin_amdgcn_mfma_i32_16x16x16i8(a1.y, wv.y, s1, 0, 0, 0);
            acc1[0] += (float) s1[0] * da1.x;
            acc1[1] += (float) s1[1] * da1.y;
            acc1[2] += (float) s1[2] * da1.z;
            acc1[3] += (float) s1[3] * da1.w;
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_unit = [&](const int uc) {
        if (cks == S - 1 || uc == u1 - 1) {   // uniform
            float * rf = (float *) red;
            const int   ts   = cht * S;
            const bool  full = ts >= u0 && ts + S <= u1;
            const int   row  = (cht >> 1) * Q8MF_RT + (cht & 1) * 32 + 16 * rg + j;
            const float srow = kh == 0 ? wsc[row] : 0.0f;

            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc0[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float v = (acc0[r] + rf[(rg * 4 + r) * 64 + lane]) * srow;
                    float * o = out + (int64_t) (c0 + r) * out_s1 + row;
                    if (full) {
                        *o = v;
                    } else {
                        unsafeAtomicAdd(o, v);
                    }
                }
            }
            Q8MF_LDS_BARRIER();

            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc1[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float v = (acc1[r] + rf[(rg * 4 + r) * 64 + lane]) * srow;
                    if (Q8MF_MAXM + c0 + r < M) {
                        float * o = out + (int64_t) (Q8MF_MAXM + c0 + r) * out_s1 + row;
                        if (full) {
                            *o = v;
                        } else {
                            unsafeAtomicAdd(o, v);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc0[r] = 0.0f;
                acc1[r] = 0.0f;
            }
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
    };

    regs_w RW[P];
    regs_a RA;
#pragma unroll
    for (int jj = 0; jj < P; ++jj) {
        issue_w(RW[jj]);
        asm volatile("" ::: "memory");
    }
    issue_a(RA);
    int u = u0;
    do {
#pragma unroll
        for (int jj = 0; jj < P; ++jj) {
            commit(RW[jj], RA);
            issue_w(RW[jj]);
            issue_a(RA);
            Q8MF_LDS_BARRIER();
            if (u + jj < u1) {
                compute();
                end_of_unit(u + jj);
            }
            Q8MF_LDS_BARRIER();
        }
        u += P;
    } while (u < u1);
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(wsc); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S);
    GGML_UNUSED(U); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// Deterministic sibling of q8pc_mul_mat (preserves q8pc_mul_mat mangled name & atomic A/B fallback).
template <int P, int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 4)
q8pc_mul_mat_det(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ wsc,
                 const char * __restrict__ act, const uint32_t abytes,
                 const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                 float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) char lds[32 * Q8PC_LROW + Q8MF_A1 + Q8MF6_RED];
    constexpr int LW = 32 * Q8PC_LROW;   // 8704 B
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);

    constexpr uint32_t OOB = 0x80000000u;
    uint32_t ab[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok = q < 256 ? 2 * (q % 8) < M : (q < 288 && 4 * ((q - 256) % 4) < M);
        ab[i] = ok ? (uint32_t) (q * 16) : OOB;
    }
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(act, abytes);

    struct regs { q8mf_v4i w[2]; q8mf_v4i a[2]; };
    int ui = u0, iht = u0 / S, iks = u0 - (u0 / S) * S;
    auto issue_next = [&](regs & R) {
        const bool live = ui < u1;
        const uint32_t sw = live ? ((uint32_t) ((iht >> 1) * S + iks) * Q8PC_STAGE + (uint32_t) (iht & 1) * Q8PC_HB) : wbytes;
        const uint32_t sa = live ? (uint32_t) (iks * Q8MF_A1) : abytes;
        R.w[0] = q8mf_buf_x4(wrsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(wrsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        R.a[0] = q8mf_buf_x4(arsrc, (int) (sa + ab[0]), 0, 0);
        R.a[1] = q8mf_buf_x4(arsrc, (int) (sa + ab[1]), 0, 0);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };
    char * red = lds + LW + Q8MF_A1;
    const int wl0 = (tid >> 4) * Q8PC_LROW + (tid & 15) * 16;
    auto commit = [&](const regs & R) {
        *(q8mf_v4i *) (lds + wl0)                  = R.w[0];
        *(q8mf_v4i *) (lds + wl0 + 16 * Q8PC_LROW) = R.w[1];
        *(q8mf_v4i *) (lds + LW + tid * 16) = R.a[0];
        *(q8mf_v4i *) (tid < 32 ? lds + LW + (tid + 256) * 16 : red + lane * 16) = R.a[1];
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto compute = [&]() {
        const char * lw = lds + (16 * rg + j) * Q8PC_LROW + 8 * gq;
        const char * la = lds + LW;
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int    i  = 4 * kh + ii;
            const int2   wv = *(const int2 *) (lw + 32 * i);
            const int2   a  = *(const int2 *) (la + i * 512 + lane * 8);
            const float4 da = *(const float4 *) (la + Q8MF_KS * 512 + i * 64 + gq * 16);
            const q8mf_v4i z = {0, 0, 0, 0};
            q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, wv.x, z, 0, 0, 0);
            s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, wv.y, s, 0, 0, 0);
            acc[0] += (float) s[0] * da.x;
            acc[1] += (float) s[1] * da.y;
            acc[2] += (float) s[2] * da.z;
            acc[3] += (float) s[3] * da.w;
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_unit = [&](const int uc) {
        if (cks == S - 1 || uc == u1 - 1) {   // uniform
            float * rf = (float *) red;
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
                const int  ts   = cht * S;
                const bool full = ts >= u0 && ts + S <= u1;
                if (full) {
                    const int   row  = cht * 32 + 16 * rg + j;
                    const float srow = wsc[row];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float v = (acc[r] + rf[(rg * 4 + r) * 64 + lane]) * srow;
                        if (c0 + r < M) {
                            out[(int64_t) (c0 + r) * out_s1 + row] = v;
                        }
                    }
                } else {
                    const int slot = ts < u0 ? 0 : 1;
                    float * pp = part + ((size_t) g * 2 + (size_t) slot) * (Q8MF_MAXM * 32) + c0 * 32 + 16 * rg + j;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float v = acc[r] + rf[(rg * 4 + r) * 64 + lane];
                        if (c0 + r < M) {
                            __hip_atomic_store(pp + r * 32, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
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
            Q8MF_LDS_BARRIER();
            if (u + jj < u1) {
                compute();
                end_of_unit(u + jj);
            }
            Q8MF_LDS_BARRIER();
        }
        u += P;
    } while (u < u1);

    q8mf6_det_epilogue<Q8MF_MAXM>(red, part, tickets, wsc, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(wsc); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S);
    GGML_UNUSED(U); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1); GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// Deterministic sibling of q8pc_mul_mat_m32 (preserves q8pc_mul_mat_m32 mangled name & atomic A/B fallback).
template <int P, int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 3)
q8pc_mul_mat_m32_det(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ wsc,
                     const char * __restrict__ act, const uint32_t abytes,
                     const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                     float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int LW = 32 * Q8PC_LROW;   // 8704 B
    __shared__ __attribute__((aligned(16))) char lds[LW + 2 * Q8MF_A1 + Q8MF6_RED];   // 19968 B -> 3 WG/CU
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);

    constexpr uint32_t OOB = 0x80000000u;
    const int M1 = M - Q8MF_MAXM;
    uint32_t ab0[2], ab1[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        ab0[i] = q < 288 ? (uint32_t) (q * 16) : OOB;
        const bool ok1 = q < 256 ? 2 * (q % 8) < M1 : (q < 288 && 4 * ((q - 256) % 4) < M1);
        ab1[i] = ok1 ? (uint32_t) (q * 16) : OOB;
    }
    const q8mf_v4i wrsrc  = q8mf_make_rsrc(W, wbytes);
    const q8mf_v4i a0rsrc = q8mf_make_rsrc(act, abytes);
    const q8mf_v4i a1rsrc = q8mf_make_rsrc(act + abytes, abytes);

    struct regs_w { q8mf_v4i w[2]; };
    struct regs_a { q8mf_v4i a0[2]; q8mf_v4i a1[2]; };
    int ui = u0, iht = u0 / S, iks = u0 - (u0 / S) * S;
    auto issue_w = [&](regs_w & R) {
        const bool live = ui < u1;
        const uint32_t sw = live ? ((uint32_t) ((iht >> 1) * S + iks) * Q8PC_STAGE + (uint32_t) (iht & 1) * Q8PC_HB) : wbytes;
        R.w[0] = q8mf_buf_x4(wrsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(wrsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
        ++ui;
        if (++iks == S) {
            iks = 0;
            ++iht;
        }
    };
    int aui = u0, aiks = u0 - (u0 / S) * S;
    auto issue_a = [&](regs_a & A) {
        const bool live = aui < u1;
        const uint32_t sa = live ? (uint32_t) (aiks * Q8MF_A1) : abytes;
        A.a0[0] = q8mf_buf_x4(a0rsrc, (int) (sa + ab0[0]), 0, 0);
        A.a0[1] = q8mf_buf_x4(a0rsrc, (int) (sa + ab0[1]), 0, 0);
        A.a1[0] = q8mf_buf_x4(a1rsrc, (int) (sa + ab1[0]), 0, 0);
        A.a1[1] = q8mf_buf_x4(a1rsrc, (int) (sa + ab1[1]), 0, 0);
        ++aui;
        if (++aiks == S) {
            aiks = 0;
        }
    };
    char * red = lds + LW + 2 * Q8MF_A1;
    const int wl0 = (tid >> 4) * Q8PC_LROW + (tid & 15) * 16;
    auto commit = [&](const regs_w & R, const regs_a & A) {
        *(q8mf_v4i *) (lds + wl0)                  = R.w[0];
        *(q8mf_v4i *) (lds + wl0 + 16 * Q8PC_LROW) = R.w[1];
        *(q8mf_v4i *) (lds + LW + tid * 16)                                                = A.a0[0];
        *(q8mf_v4i *) (tid < 32 ? lds + LW + (tid + 256) * 16 : red + lane * 16)           = A.a0[1];
        *(q8mf_v4i *) (lds + LW + Q8MF_A1 + tid * 16)                                      = A.a1[0];
        *(q8mf_v4i *) (tid < 32 ? lds + LW + Q8MF_A1 + (tid + 256) * 16 : red + lane * 16) = A.a1[1];
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto compute = [&]() {
        const char * lw  = lds + (16 * rg + j) * Q8PC_LROW + 8 * gq;
        const char * la0 = lds + LW;
        const char * la1 = lds + LW + Q8MF_A1;
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int    i   = 4 * kh + ii;
            const int2   wv  = *(const int2 *) (lw + 32 * i);
            const q8mf_v4i z = {0, 0, 0, 0};

            const int2   a0  = *(const int2 *) (la0 + i * 512 + lane * 8);
            const float4 da0 = *(const float4 *) (la0 + Q8MF_KS * 512 + i * 64 + gq * 16);
            q8mf_v4i s0 = __builtin_amdgcn_mfma_i32_16x16x16i8(a0.x, wv.x, z, 0, 0, 0);
            s0          = __builtin_amdgcn_mfma_i32_16x16x16i8(a0.y, wv.y, s0, 0, 0, 0);
            acc0[0] += (float) s0[0] * da0.x;
            acc0[1] += (float) s0[1] * da0.y;
            acc0[2] += (float) s0[2] * da0.z;
            acc0[3] += (float) s0[3] * da0.w;

            const int2   a1  = *(const int2 *) (la1 + i * 512 + lane * 8);
            const float4 da1 = *(const float4 *) (la1 + Q8MF_KS * 512 + i * 64 + gq * 16);
            q8mf_v4i s1 = __builtin_amdgcn_mfma_i32_16x16x16i8(a1.x, wv.x, z, 0, 0, 0);
            s1          = __builtin_amdgcn_mfma_i32_16x16x16i8(a1.y, wv.y, s1, 0, 0, 0);
            acc1[0] += (float) s1[0] * da1.x;
            acc1[1] += (float) s1[1] * da1.y;
            acc1[2] += (float) s1[2] * da1.z;
            acc1[3] += (float) s1[3] * da1.w;
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    auto end_of_unit = [&](const int uc) {
        if (cks == S - 1 || uc == u1 - 1) {   // uniform
            float * rf = (float *) red;
            const int   ts   = cht * S;
            const bool  full = ts >= u0 && ts + S <= u1;
            const int   rl   = 16 * rg + j;
            const int   row  = cht * 32 + rl;
            const float srow = (kh == 0 && full) ? wsc[row] : 0.0f;
            const int   slot = ts < u0 ? 0 : 1;
            float * pp0 = part + ((size_t) g * 2 + (size_t) slot) * (2 * Q8MF_MAXM * 32) + c0 * 32 + rl;

            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc0[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
                if (full) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        out[(int64_t) (c0 + r) * out_s1 + row] = (acc0[r] + rf[(rg * 4 + r) * 64 + lane]) * srow;
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        __hip_atomic_store(pp0 + r * 32, acc0[r] + rf[(rg * 4 + r) * 64 + lane],
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
            Q8MF_LDS_BARRIER();

            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc1[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
                if (full) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (Q8MF_MAXM + c0 + r < M) {
                            out[(int64_t) (Q8MF_MAXM + c0 + r) * out_s1 + row] =
                                (acc1[r] + rf[(rg * 4 + r) * 64 + lane]) * srow;
                        }
                    }
                } else {
                    float * pp1 = pp0 + Q8MF_MAXM * 32;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (Q8MF_MAXM + c0 + r < M) {
                            __hip_atomic_store(pp1 + r * 32, acc1[r] + rf[(rg * 4 + r) * 64 + lane],
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc0[r] = 0.0f;
                acc1[r] = 0.0f;
            }
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
    };

    regs_w RW[P];
    regs_a RA;
#pragma unroll
    for (int jj = 0; jj < P; ++jj) {
        issue_w(RW[jj]);
        asm volatile("" ::: "memory");
    }
    issue_a(RA);
    int u = u0;
    do {
#pragma unroll
        for (int jj = 0; jj < P; ++jj) {
            commit(RW[jj], RA);
            issue_w(RW[jj]);
            issue_a(RA);
            Q8MF_LDS_BARRIER();
            if (u + jj < u1) {
                compute();
                end_of_unit(u + jj);
            }
            Q8MF_LDS_BARRIER();
        }
        u += P;
    } while (u < u1);

    q8mf6_det_epilogue<2 * Q8MF_MAXM>(red, part, tickets, wsc, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(wsc); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S);
    GGML_UNUSED(U); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1); GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif // defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
}

// ---------------------------------------------------------------------------------------------------------------------
// WAVE 22A: Direct-register M == 1 + fused gate+up+SwiGLU M=1..32 kernels on the 1.000 B/w I8PC per-channel layout.
// Each 4-row chunk of a 64-row Q8PC_STAGE (16,384 B) is a contiguous 16B-aligned 1,024 B slice: 64 lanes read 16 B each
// in ONE coalesced buffer_load_dwordx4 with ZERO w4 extra load, ZERO alignbyte, ZERO per-block FP16 scale unpack, and
// ZERO __syncthreads() (single wave64 lockstep + 3-DPP amax + 4x sdot4 + 4-DPP row reduce + single wsc[row] scale).
// ---------------------------------------------------------------------------------------------------------------------
template <int AUX, bool HAS_GATE>
static __global__ void __launch_bounds__(64, 8)
q8pc_direct_m1_nosk(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ wsc,
                    const float * __restrict__ src1, const float * __restrict__ src1_gate,
                    const int S, float * __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) int   s_yq[64];
    __shared__ __attribute__((aligned(16))) float s_yd[8];

    const int lane    = threadIdx.x;
    const int b       = blockIdx.x;        // 4-row chunk index (0 .. N/4 - 1)
    const int rt      = b >> 4;            // 64-row Q8PC_STAGE tile index
    const int c16     = b & 15;            // 4-row chunk inside 64-row tile (0..15)
    const int sub_row = lane >> 4;         // 0..3
    const int col16   = lane & 15;         // 0..15 (16 int8 weights = 4 int32 words per lane)

    constexpr uint32_t OOB = 0x80000000u;
    const int voff = c16 * 1024 + lane * 16;
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);

    struct regs {
        q8mf_v4i w;
        float4   v;
        float4   g;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8PC_STAGE;
    int iks = 0;
    auto issue_next = [&](regs & R) __attribute__((always_inline)) {
        const bool live = iks < S;
        R.v = live ? *(const float4 *) (src1 + (int64_t) iks * 256 + lane * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (HAS_GATE) {
            R.g = live ? *(const float4 *) (src1_gate + (int64_t) iks * 256 + lane * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8PC_STAGE) : 0;
        R.w = q8mf_buf_x4(wrsrc, live ? voff : (int) OOB, soff, AUX);
        ++iks;
    };

    float acc = 0.0f;
    auto step = [&](const regs & R) __attribute__((always_inline)) {
        float4 v = R.v;
        if constexpr (HAS_GATE) {
            v.x *= R.g.x / (1.0f + expf(-R.g.x));
            v.y *= R.g.y / (1.0f + expf(-R.g.y));
            v.z *= R.g.z / (1.0f + expf(-R.g.z));
            v.w *= R.g.w / (1.0f + expf(-R.g.w));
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
        int32_t q4 = 0;
        if (amax > 0.0f) {
            const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
            const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
            const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
            const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
            q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        s_yq[lane] = q4;
        if ((lane & 7) == 0) {
            s_yd[lane >> 3] = d;
        }
        __builtin_amdgcn_wave_barrier();
        const q8mf_v4i a  = *(const q8mf_v4i *) (s_yq + col16 * 4);
        const float    da = s_yd[col16 >> 1];
        int32_t dot = __builtin_amdgcn_sdot4(R.w[0], a[0], 0,   false);
        dot         = __builtin_amdgcn_sdot4(R.w[1], a[1], dot, false);
        dot         = __builtin_amdgcn_sdot4(R.w[2], a[2], dot, false);
        dot         = __builtin_amdgcn_sdot4(R.w[3], a[3], dot, false);
        acc += (float) dot * da;
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");

    for (int ks = 0; ks < S; ks += 2) {
        step(R[0]);
        issue_next(R[0]);
        if (ks + 1 < S) {
            step(R[1]);
            issue_next(R[1]);
        }
    }

    asm volatile(
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 1\n\t"
        "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(acc));
    if ((lane & 15) == 15) {
        const int row = 4 * b + sub_row;
        out[row] = acc * wsc[row];
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(wsc); GGML_UNUSED(src1); GGML_UNUSED(src1_gate); GGML_UNUSED(S); GGML_UNUSED(out);
    NO_DEVICE_CODE;
#endif
}

template <int AUX, bool HAS_GATE>
static __global__ void __launch_bounds__(64, 8)
q8pc_direct_m1_nosk_r8(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ wsc,
                       const float * __restrict__ src1, const float * __restrict__ src1_gate,
                       const int S, float * __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) int   s_yq[64];
    __shared__ __attribute__((aligned(16))) float s_yd[8];

    const int lane    = threadIdx.x;
    const int b       = blockIdx.x;        // 8-row pair-chunk index (0 .. N/8 - 1)
    const int rt      = b >> 3;            // 64-row Q8PC_STAGE tile index
    const int c8      = b & 7;             // 8-row chunk inside 64-row tile (0..7)
    const int sub_row = lane >> 4;
    const int col16   = lane & 15;

    constexpr uint32_t OOB = 0x80000000u;
    const int voff_a = c8 * 2048 + lane * 16;
    const int voff_b = voff_a + 1024;
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W, wbytes);

    struct regs {
        q8mf_v4i wa;
        q8mf_v4i wb;
        float4   v;
        float4   g;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8PC_STAGE;
    int iks = 0;
    auto issue_next = [&](regs & R) __attribute__((always_inline)) {
        const bool live = iks < S;
        R.v = live ? *(const float4 *) (src1 + (int64_t) iks * 256 + lane * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (HAS_GATE) {
            R.g = live ? *(const float4 *) (src1_gate + (int64_t) iks * 256 + lane * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8PC_STAGE) : 0;
        R.wa = q8mf_buf_x4(wrsrc, live ? voff_a : (int) OOB, soff, AUX);
        R.wb = q8mf_buf_x4(wrsrc, live ? voff_b : (int) OOB, soff, AUX);
        ++iks;
    };

    float acc0 = 0.0f, acc1 = 0.0f;
    auto step = [&](const regs & R) __attribute__((always_inline)) {
        float4 v = R.v;
        if constexpr (HAS_GATE) {
            v.x *= R.g.x / (1.0f + expf(-R.g.x));
            v.y *= R.g.y / (1.0f + expf(-R.g.y));
            v.z *= R.g.z / (1.0f + expf(-R.g.z));
            v.w *= R.g.w / (1.0f + expf(-R.g.w));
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
        int32_t q4 = 0;
        if (amax > 0.0f) {
            const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
            const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
            const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
            const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
            q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        s_yq[lane] = q4;
        if ((lane & 7) == 0) {
            s_yd[lane >> 3] = d;
        }
        __builtin_amdgcn_wave_barrier();
        const q8mf_v4i a  = *(const q8mf_v4i *) (s_yq + col16 * 4);
        const float    da = s_yd[col16 >> 1];
        int32_t d0 = __builtin_amdgcn_sdot4(R.wa[0], a[0], 0,  false);
        d0         = __builtin_amdgcn_sdot4(R.wa[1], a[1], d0, false);
        d0         = __builtin_amdgcn_sdot4(R.wa[2], a[2], d0, false);
        d0         = __builtin_amdgcn_sdot4(R.wa[3], a[3], d0, false);
        int32_t d1 = __builtin_amdgcn_sdot4(R.wb[0], a[0], 0,  false);
        d1         = __builtin_amdgcn_sdot4(R.wb[1], a[1], d1, false);
        d1         = __builtin_amdgcn_sdot4(R.wb[2], a[2], d1, false);
        d1         = __builtin_amdgcn_sdot4(R.wb[3], a[3], d1, false);
        acc0 += (float) d0 * da;
        acc1 += (float) d1 * da;
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");

    for (int ks = 0; ks < S; ks += 2) {
        step(R[0]);
        issue_next(R[0]);
        if (ks + 1 < S) {
            step(R[1]);
            issue_next(R[1]);
        }
    }

    q8mf6_dpp_reduce16_2(acc0, acc1);
    if ((lane & 15) == 15) {
        const int r0 = 8 * b + sub_row;
        const int r1 = r0 + 4;
        out[r0] = acc0 * wsc[r0];
        out[r1] = acc1 * wsc[r1];
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(wsc); GGML_UNUSED(src1); GGML_UNUSED(src1_gate); GGML_UNUSED(S); GGML_UNUSED(out);
    NO_DEVICE_CODE;
#endif
}

template <int AUX>
static __global__ void __launch_bounds__(64, 8)
q8pc_direct_m1_glu(const char * __restrict__ W_up, const float * __restrict__ wsc_up,
                   const char * __restrict__ W_gate, const float * __restrict__ wsc_gate,
                   const uint32_t wbytes, const float * __restrict__ src1, const int S, float * __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ __attribute__((aligned(16))) int   s_yq[64];
    __shared__ __attribute__((aligned(16))) float s_yd[8];

    const int lane    = threadIdx.x;
    const int b       = blockIdx.x;        // 4-row chunk index (0 .. N/4 - 1)
    const int rt      = b >> 4;
    const int c16     = b & 15;
    const int sub_row = lane >> 4;
    const int col16   = lane & 15;

    constexpr uint32_t OOB = 0x80000000u;
    const int voff = c16 * 1024 + lane * 16;
    const q8mf_v4i rsrc_gate = q8mf_make_rsrc(W_gate, wbytes);
    const q8mf_v4i rsrc_up   = q8mf_make_rsrc(W_up,   wbytes);

    struct regs {
        q8mf_v4i wg;
        q8mf_v4i wu;
        float4   v;
    };

    const uint32_t rt_base = (uint32_t) (rt * S) * Q8PC_STAGE;
    int iks = 0;
    auto issue_next = [&](regs & R) __attribute__((always_inline)) {
        const bool live = iks < S;
        R.v = live ? *(const float4 *) (src1 + (int64_t) iks * 256 + lane * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int soff = live ? (int) (rt_base + (uint32_t) iks * Q8PC_STAGE) : 0;
        const int vo   = live ? voff : (int) OOB;
        R.wg = q8mf_buf_x4(rsrc_gate, vo, soff, AUX);
        R.wu = q8mf_buf_x4(rsrc_up,   vo, soff, AUX);
        ++iks;
    };

    float acc_g = 0.0f, acc_u = 0.0f;
    auto step = [&](const regs & R) __attribute__((always_inline)) {
        const float4 v = R.v;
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
        int32_t q4 = 0;
        if (amax > 0.0f) {
            const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
            const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
            const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
            const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
            q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        s_yq[lane] = q4;
        if ((lane & 7) == 0) {
            s_yd[lane >> 3] = d;
        }
        __builtin_amdgcn_wave_barrier();
        const q8mf_v4i a  = *(const q8mf_v4i *) (s_yq + col16 * 4);
        const float    da = s_yd[col16 >> 1];
        int32_t dg = __builtin_amdgcn_sdot4(R.wg[0], a[0], 0,  false);
        dg         = __builtin_amdgcn_sdot4(R.wg[1], a[1], dg, false);
        dg         = __builtin_amdgcn_sdot4(R.wg[2], a[2], dg, false);
        dg         = __builtin_amdgcn_sdot4(R.wg[3], a[3], dg, false);
        int32_t du = __builtin_amdgcn_sdot4(R.wu[0], a[0], 0,  false);
        du         = __builtin_amdgcn_sdot4(R.wu[1], a[1], du, false);
        du         = __builtin_amdgcn_sdot4(R.wu[2], a[2], du, false);
        du         = __builtin_amdgcn_sdot4(R.wu[3], a[3], du, false);
        acc_g += (float) dg * da;
        acc_u += (float) du * da;
    };

    regs R[2];
    issue_next(R[0]);
    asm volatile("" ::: "memory");
    issue_next(R[1]);
    asm volatile("" ::: "memory");

    for (int ks = 0; ks < S; ks += 2) {
        step(R[0]);
        issue_next(R[0]);
        if (ks + 1 < S) {
            step(R[1]);
            issue_next(R[1]);
        }
    }

    q8mf6_dpp_reduce16_2(acc_g, acc_u);
    if ((lane & 15) == 15) {
        const int   row = 4 * b + sub_row;
        const float gv  = acc_g * wsc_gate[row];
        const float uv  = acc_u * wsc_up[row];
        out[row] = (gv / (1.0f + expf(-gv))) * uv;
    }
#else
    GGML_UNUSED(W_up); GGML_UNUSED(wsc_up); GGML_UNUSED(W_gate); GGML_UNUSED(wsc_gate);
    GGML_UNUSED(wbytes); GGML_UNUSED(src1); GGML_UNUSED(S); GGML_UNUSED(out);
    NO_DEVICE_CODE;
#endif
}

template <int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 4)
q8pc_mul_mat_det_glu(const char * __restrict__ W_up, const float * __restrict__ wsc_up,
                     const char * __restrict__ W_gate, const float * __restrict__ wsc_gate,
                     const uint32_t wbytes, const char * __restrict__ act, const uint32_t abytes,
                     const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                     float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int LW = 32 * Q8PC_LROW;   // 8704 B
    __shared__ __attribute__((aligned(16))) char lds[LW + Q8MF_A1 + Q8MF6_RED];
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);
    if (u0 >= u1) {
        return;
    }

    constexpr uint32_t OOB = 0x80000000u;
    uint32_t ab[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok = q < 256 ? 2 * (q % 8) < M : (q < 288 && 4 * ((q - 256) % 4) < M);
        ab[i] = ok ? (uint32_t) (q * 16) : OOB;
    }
    const q8mf_v4i rsrc_gate = q8mf_make_rsrc(W_gate, wbytes);
    const q8mf_v4i rsrc_up   = q8mf_make_rsrc(W_up,   wbytes);
    const q8mf_v4i arsrc     = q8mf_make_rsrc(act,    abytes);

    struct wregs { q8mf_v4i w[2]; };
    struct aregs { q8mf_v4i a[2]; };

    auto issue_w = [&](const q8mf_v4i rsrc, wregs & R, const int ht, const int ks, const bool live) __attribute__((always_inline)) {
        const uint32_t sw = live ? ((uint32_t) ((ht >> 1) * S + ks) * Q8PC_STAGE + (uint32_t) (ht & 1) * Q8PC_HB) : wbytes;
        R.w[0] = q8mf_buf_x4(rsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(rsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
    };
    auto issue_a = [&](aregs & Ra, const int ks, const bool live) __attribute__((always_inline)) {
        const uint32_t sa = live ? (uint32_t) (ks * Q8MF_A1) : abytes;
        Ra.a[0] = q8mf_buf_x4(arsrc, (int) (sa + ab[0]), 0, 0);
        Ra.a[1] = q8mf_buf_x4(arsrc, (int) (sa + ab[1]), 0, 0);
    };

    char * red = lds + LW + Q8MF_A1;
    const int wl0 = (tid >> 4) * Q8PC_LROW + (tid & 15) * 16;
    auto commit_w = [&](const wregs & R) __attribute__((always_inline)) {
        *(q8mf_v4i *) (lds + wl0)                  = R.w[0];
        *(q8mf_v4i *) (lds + wl0 + 16 * Q8PC_LROW) = R.w[1];
    };
    auto commit_a = [&](const aregs & Ra) __attribute__((always_inline)) {
        *(q8mf_v4i *) (lds + LW + tid * 16) = Ra.a[0];
        *(q8mf_v4i *) (tid < 32 ? lds + LW + (tid + 256) * 16 : red + lane * 16) = Ra.a[1];
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto compute_into = [&](float (&acc)[4]) __attribute__((always_inline)) {
        const char * lw = lds + (16 * rg + j) * Q8PC_LROW + 8 * gq;
        const char * la = lds + LW;
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int    i  = 4 * kh + ii;
            const int2   wv = *(const int2 *) (lw + 32 * i);
            const int2   a  = *(const int2 *) (la + i * 512 + lane * 8);
            const float4 da = *(const float4 *) (la + Q8MF_KS * 512 + i * 64 + gq * 16);
            const q8mf_v4i z = {0, 0, 0, 0};
            q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, wv.x, z, 0, 0, 0);
            s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, wv.y, s, 0, 0, 0);
            acc[0] += (float) s[0] * da.x;
            acc[1] += (float) s[1] * da.y;
            acc[2] += (float) s[2] * da.z;
            acc[3] += (float) s[3] * da.w;
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    int nht = cht, nks = cks;
    auto advance_next = [&]() __attribute__((always_inline)) {
        if (++nks == S) {
            nks = 0;
            ++nht;
        }
    };

    wregs Rg, Ru;
    aregs Ra;
    issue_w(rsrc_gate, Rg, nht, nks, true);
    issue_a(Ra, nks, true);
    asm volatile("" ::: "memory");
    issue_w(rsrc_up, Ru, nht, nks, true);
    asm volatile("" ::: "memory");
    advance_next();

    for (int u = u0; u < u1; ++u) {
        const bool next_live = (u + 1) < u1;
        commit_w(Rg);
        commit_a(Ra);
        issue_w(rsrc_gate, Rg, nht, nks, next_live);
        issue_a(Ra, nks, next_live);
        Q8MF_LDS_BARRIER();
        compute_into(acc_g);
        Q8MF_LDS_BARRIER();

        commit_w(Ru);
        issue_w(rsrc_up, Ru, nht, nks, next_live);
        advance_next();
        Q8MF_LDS_BARRIER();
        compute_into(acc_u);

        if (cks == S - 1 || u == u1 - 1) {
            float * rf = (float *) red;
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc_g[r];
                }
            }
            Q8MF_LDS_BARRIER();
            const int row = cht * 32 + 16 * rg + j;
            float vg0 = 0.0f, vg1 = 0.0f, vg2 = 0.0f, vg3 = 0.0f;
            if (kh == 0) {
                const float sg = wsc_gate[row];
                vg0 = (acc_g[0] + rf[(rg * 4 + 0) * 64 + lane]) * sg;
                vg1 = (acc_g[1] + rf[(rg * 4 + 1) * 64 + lane]) * sg;
                vg2 = (acc_g[2] + rf[(rg * 4 + 2) * 64 + lane]) * sg;
                vg3 = (acc_g[3] + rf[(rg * 4 + 3) * 64 + lane]) * sg;
            }
            Q8MF_LDS_BARRIER();
            if (kh == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    rf[(rg * 4 + r) * 64 + lane] = acc_u[r];
                }
            }
            Q8MF_LDS_BARRIER();
            if (kh == 0) {
                const float su = wsc_up[row];
                const float vu0 = (acc_u[0] + rf[(rg * 4 + 0) * 64 + lane]) * su;
                const float vu1 = (acc_u[1] + rf[(rg * 4 + 1) * 64 + lane]) * su;
                const float vu2 = (acc_u[2] + rf[(rg * 4 + 2) * 64 + lane]) * su;
                const float vu3 = (acc_u[3] + rf[(rg * 4 + 3) * 64 + lane]) * su;
                const int  ts   = cht * S;
                const bool full = ts >= u0 && ts + S <= u1;
                if (full) {
                    if (c0 + 0 < M) out[(int64_t) (c0 + 0) * out_s1 + row] = (vg0 / (1.0f + expf(-vg0))) * vu0;
                    if (c0 + 1 < M) out[(int64_t) (c0 + 1) * out_s1 + row] = (vg1 / (1.0f + expf(-vg1))) * vu1;
                    if (c0 + 2 < M) out[(int64_t) (c0 + 2) * out_s1 + row] = (vg2 / (1.0f + expf(-vg2))) * vu2;
                    if (c0 + 3 < M) out[(int64_t) (c0 + 3) * out_s1 + row] = (vg3 / (1.0f + expf(-vg3))) * vu3;
                } else {
                    const int slot = ts < u0 ? 0 : 1;
                    constexpr size_t SLOT_STRIDE = (size_t) 2 * (size_t) (Q8MF_MAXM * 32);
                    float * pg = part + ((size_t) g * 2 + (size_t) slot) * SLOT_STRIDE + c0 * 32 + 16 * rg + j;
                    float * pu = pg + Q8MF_MAXM * 32;
                    if (c0 + 0 < M) { __hip_atomic_store(pg + 0 * 32, vg0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); __hip_atomic_store(pu + 0 * 32, vu0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
                    if (c0 + 1 < M) { __hip_atomic_store(pg + 1 * 32, vg1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); __hip_atomic_store(pu + 1 * 32, vu1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
                    if (c0 + 2 < M) { __hip_atomic_store(pg + 2 * 32, vg2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); __hip_atomic_store(pu + 2 * 32, vu2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
                    if (c0 + 3 < M) { __hip_atomic_store(pg + 3 * 32, vg3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); __hip_atomic_store(pu + 3 * 32, vu3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc_g[r] = 0.0f;
                acc_u[r] = 0.0f;
            }
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
        Q8MF_LDS_BARRIER();
    }

    q8mf6_det_epilogue<Q8MF_MAXM, true>(red, part, tickets, nullptr, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W_up); GGML_UNUSED(wsc_up); GGML_UNUSED(W_gate); GGML_UNUSED(wsc_gate);
    GGML_UNUSED(wbytes); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S); GGML_UNUSED(U); GGML_UNUSED(G);
    GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1); GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif
}

template <int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 3)
q8pc_mul_mat_det_glu_m32(const char * __restrict__ W_up, const float * __restrict__ wsc_up,
                         const char * __restrict__ W_gate, const float * __restrict__ wsc_gate,
                         const uint32_t wbytes, const char * __restrict__ act, const uint32_t abytes,
                         const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                         float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int LW = 32 * Q8PC_LROW;   // 8704 B
    __shared__ __attribute__((aligned(16))) char lds[LW + 2 * Q8MF_A1 + Q8MF6_RED];   // 19968 B -> 3 WG/CU
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);
    if (u0 >= u1) {
        return;
    }

    constexpr uint32_t OOB = 0x80000000u;
    uint32_t ab0[2], ab1[2];
    const int M1 = M - Q8MF_MAXM;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok0 = q < 256 ? 2 * (q % 8) < M  : (q < 288 && 4 * ((q - 256) % 4) < M);
        const bool ok1 = q < 256 ? 2 * (q % 8) < M1 : (q < 288 && 4 * ((q - 256) % 4) < M1);
        ab0[i] = ok0 ? (uint32_t) (q * 16) : OOB;
        ab1[i] = ok1 ? (uint32_t) (q * 16) + (uint32_t) S * Q8MF_A1 : OOB;
    }
    const q8mf_v4i rsrc_gate = q8mf_make_rsrc(W_gate, wbytes);
    const q8mf_v4i rsrc_up   = q8mf_make_rsrc(W_up,   wbytes);
    const q8mf_v4i arsrc     = q8mf_make_rsrc(act,    abytes);

    struct wregs { q8mf_v4i w[2]; };
    q8mf_v4i H0a, H0b, H1a, H1b;

    auto issue_w = [&](const q8mf_v4i rsrc, wregs & R, const int ht, const int ks, const bool live) __attribute__((always_inline)) {
        const uint32_t sw = live ? ((uint32_t) ((ht >> 1) * S + ks) * Q8PC_STAGE + (uint32_t) (ht & 1) * Q8PC_HB) : wbytes;
        R.w[0] = q8mf_buf_x4(rsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(rsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
    };
    auto issue_a = [&](const int ks, const bool live) __attribute__((always_inline)) {
        const uint32_t sa = live ? (uint32_t) (ks * Q8MF_A1) : abytes;
        H0a = q8mf_buf_x4(arsrc, (int) (sa + ab0[0]), 0, 0);
        H0b = q8mf_buf_x4(arsrc, (int) (sa + ab0[1]), 0, 0);
        H1a = q8mf_buf_x4(arsrc, (int) (sa + ab1[0]), 0, 0);
        H1b = q8mf_buf_x4(arsrc, (int) (sa + ab1[1]), 0, 0);
    };

    char * red = lds + LW + 2 * Q8MF_A1;
    const int wl0 = (tid >> 4) * Q8PC_LROW + (tid & 15) * 16;
    auto commit_w = [&](const wregs & R) __attribute__((always_inline)) {
        *(q8mf_v4i *) (lds + wl0)                  = R.w[0];
        *(q8mf_v4i *) (lds + wl0 + 16 * Q8PC_LROW) = R.w[1];
    };
    auto commit_a = [&]() __attribute__((always_inline)) {
        char * a0 = lds + LW;
        char * a1 = lds + LW + Q8MF_A1;
        *(q8mf_v4i *) (a0 + tid * 16) = H0a;
        *(q8mf_v4i *) (tid < 32 ? a0 + (tid + 256) * 16 : red + lane * 16) = H0b;
        *(q8mf_v4i *) (a1 + tid * 16) = H1a;
        *(q8mf_v4i *) (tid < 32 ? a1 + (tid + 256) * 16 : red + lane * 16) = H1b;
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto compute_into = [&](float (&a0)[4], float (&a1)[4]) __attribute__((always_inline)) {
        const char * lw  = lds + (16 * rg + j) * Q8PC_LROW + 8 * gq;
        const char * la0 = lds + LW;
        const char * la1 = lds + LW + Q8MF_A1;
#pragma unroll 2
        for (int ii = 0; ii < 4; ++ii) {
            const int    i  = 4 * kh + ii;
            const int2   wv = *(const int2 *) (lw + 32 * i);
            const q8mf_v4i z = {0, 0, 0, 0};
            {
                const int2   a  = *(const int2 *) (la0 + i * 512 + lane * 8);
                const float4 da = *(const float4 *) (la0 + Q8MF_KS * 512 + i * 64 + gq * 16);
                q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, wv.x, z, 0, 0, 0);
                s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, wv.y, s, 0, 0, 0);
                a0[0] += (float) s[0] * da.x;
                a0[1] += (float) s[1] * da.y;
                a0[2] += (float) s[2] * da.z;
                a0[3] += (float) s[3] * da.w;
            }
            {
                const int2   a  = *(const int2 *) (la1 + i * 512 + lane * 8);
                const float4 da = *(const float4 *) (la1 + Q8MF_KS * 512 + i * 64 + gq * 16);
                q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, wv.x, z, 0, 0, 0);
                s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, wv.y, s, 0, 0, 0);
                a1[0] += (float) s[0] * da.x;
                a1[1] += (float) s[1] * da.y;
                a1[2] += (float) s[2] * da.z;
                a1[3] += (float) s[3] * da.w;
            }
        }
    };

    int cht = u0 / S, cks = u0 - (u0 / S) * S;
    int nht = cht, nks = cks;
    auto advance_next = [&]() __attribute__((always_inline)) {
        if (++nks == S) {
            nks = 0;
            ++nht;
        }
    };

    wregs Rw;
    issue_a(nks, true);
    issue_w(rsrc_gate, Rw, nht, nks, true);
    asm volatile("" ::: "memory");
    advance_next();

    auto flush_half = [&](float (&ag)[4], float (&au)[4], const int col_base, const int ts, const bool full, const int row) __attribute__((always_inline)) {
        float * rf = (float *) red;
        if (kh == 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                rf[(rg * 4 + r) * 64 + lane] = ag[r];
            }
        }
        Q8MF_LDS_BARRIER();
        float vg0 = 0.0f, vg1 = 0.0f, vg2 = 0.0f, vg3 = 0.0f;
        if (kh == 0) {
            const float sg = wsc_gate[row];
            vg0 = (ag[0] + rf[(rg * 4 + 0) * 64 + lane]) * sg;
            vg1 = (ag[1] + rf[(rg * 4 + 1) * 64 + lane]) * sg;
            vg2 = (ag[2] + rf[(rg * 4 + 2) * 64 + lane]) * sg;
            vg3 = (ag[3] + rf[(rg * 4 + 3) * 64 + lane]) * sg;
        }
        Q8MF_LDS_BARRIER();
        if (kh == 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                rf[(rg * 4 + r) * 64 + lane] = au[r];
            }
        }
        Q8MF_LDS_BARRIER();
        if (kh == 0) {
            const float su = wsc_up[row];
            const float vu0 = (au[0] + rf[(rg * 4 + 0) * 64 + lane]) * su;
            const float vu1 = (au[1] + rf[(rg * 4 + 1) * 64 + lane]) * su;
            const float vu2 = (au[2] + rf[(rg * 4 + 2) * 64 + lane]) * su;
            const float vu3 = (au[3] + rf[(rg * 4 + 3) * 64 + lane]) * su;
            const int cb = col_base + c0;
            if (full) {
                if (cb + 0 < M) out[(int64_t) (cb + 0) * out_s1 + row] = (vg0 / (1.0f + expf(-vg0))) * vu0;
                if (cb + 1 < M) out[(int64_t) (cb + 1) * out_s1 + row] = (vg1 / (1.0f + expf(-vg1))) * vu1;
                if (cb + 2 < M) out[(int64_t) (cb + 2) * out_s1 + row] = (vg2 / (1.0f + expf(-vg2))) * vu2;
                if (cb + 3 < M) out[(int64_t) (cb + 3) * out_s1 + row] = (vg3 / (1.0f + expf(-vg3))) * vu3;
            } else {
                const int slot = ts < u0 ? 0 : 1;
                constexpr size_t HALF_STRIDE = (size_t) (2 * Q8MF_MAXM * 32);
                constexpr size_t SLOT_STRIDE = (size_t) 2 * HALF_STRIDE;
                float * pg = part + ((size_t) g * 2 + (size_t) slot) * SLOT_STRIDE + (size_t) cb * 32 + 16 * rg + j;
                float * pu = pg + HALF_STRIDE;
                if (cb + 0 < M) { __hip_atomic_store(pg + 0 * 32, vg0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); __hip_atomic_store(pu + 0 * 32, vu0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
                if (cb + 1 < M) { __hip_atomic_store(pg + 1 * 32, vg1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); __hip_atomic_store(pu + 1 * 32, vu1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
                if (cb + 2 < M) { __hip_atomic_store(pg + 2 * 32, vg2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); __hip_atomic_store(pu + 2 * 32, vu2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
                if (cb + 3 < M) { __hip_atomic_store(pg + 3 * 32, vg3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); __hip_atomic_store(pu + 3 * 32, vu3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            ag[r] = 0.0f;
            au[r] = 0.0f;
        }
    };

    for (int u = u0; u < u1; ++u) {
        const bool next_live = (u + 1) < u1;
        commit_w(Rw);
        commit_a();
        issue_w(rsrc_up, Rw, cht, cks, true);
        Q8MF_LDS_BARRIER();
        compute_into(acc_g0, acc_g1);
        Q8MF_LDS_BARRIER();

        commit_w(Rw);
        issue_a(nks, next_live);
        issue_w(rsrc_gate, Rw, nht, nks, next_live);
        advance_next();
        Q8MF_LDS_BARRIER();
        compute_into(acc_u0, acc_u1);

        if (cks == S - 1 || u == u1 - 1) {
            const int  ts   = cht * S;
            const bool full = ts >= u0 && ts + S <= u1;
            const int  row  = cht * 32 + 16 * rg + j;
            flush_half(acc_g0, acc_u0, 0,         ts, full, row);
            Q8MF_LDS_BARRIER();
            flush_half(acc_g1, acc_u1, Q8MF_MAXM, ts, full, row);
        }
        if (++cks == S) {
            cks = 0;
            ++cht;
        }
        Q8MF_LDS_BARRIER();
    }

    q8mf6_det_epilogue<2 * Q8MF_MAXM, true>(red, part, tickets, nullptr, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W_up); GGML_UNUSED(wsc_up); GGML_UNUSED(W_gate); GGML_UNUSED(wsc_gate);
    GGML_UNUSED(wbytes); GGML_UNUSED(act); GGML_UNUSED(abytes); GGML_UNUSED(S); GGML_UNUSED(U); GGML_UNUSED(G);
    GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1); GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif
}

// WAVE 23B: 64-row paired M=17..32 deterministic Stream-K kernel on 1.000 B/w I8PC weights.
// Exact I8PC counterpart of q8mf6_mul_mat_det_r64_m32: loads 1 activation stage once for two 32-row halves
// (64 rows total), ZERO alignbyte/FP16-scale unpack, single wsc[row] scale at flush -> lifts 27B+DF2 np=4 I8PC!
template <int AUX>
static __global__ void __launch_bounds__(Q8MF_NT, 3)
q8pc_mul_mat_det_r64_m32(const char * __restrict__ W, const uint32_t wbytes, const float * __restrict__ wsc,
                         const char * __restrict__ act, const uint32_t abytes,
                         const int S, const int U, const int G, const int M, float * __restrict__ out, const int64_t out_s1,
                         float * __restrict__ part, uint32_t * __restrict__ tickets) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int LW = 32 * Q8PC_LROW;   // 8704 B
    __shared__ __attribute__((aligned(16))) char lds[LW + 2 * Q8MF_A1 + Q8MF6_RED];   // 19968 B -> 3 WG/CU
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int w    = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int g    = blockIdx.x;
    const int u0   = (int) (((int64_t) g * U) / G);
    const int u1   = (int) (((int64_t) (g + 1) * U) / G);
    if (u0 >= u1) {
        return;
    }

    constexpr uint32_t OOB = 0x80000000u;
    uint32_t ab0[2], ab1[2];
    const int M1 = M - Q8MF_MAXM;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int q = tid + i * Q8MF_NT;
        const bool ok0 = q < 256 ? 2 * (q % 8) < M  : (q < 288 && 4 * ((q - 256) % 4) < M);
        const bool ok1 = q < 256 ? 2 * (q % 8) < M1 : (q < 288 && 4 * ((q - 256) % 4) < M1);
        ab0[i] = ok0 ? (uint32_t) (q * 16) : OOB;
        ab1[i] = ok1 ? (uint32_t) (q * 16) + (uint32_t) S * Q8MF_A1 : OOB;
    }
    const q8mf_v4i wrsrc = q8mf_make_rsrc(W,   wbytes);
    const q8mf_v4i arsrc = q8mf_make_rsrc(act, abytes);

    struct wregs { q8mf_v4i w[2]; };
    q8mf_v4i H0a, H0b, H1a, H1b;

    auto issue_w = [&](wregs & R, const int ft, const int ks, const int half, const bool live) __attribute__((always_inline)) {
        const uint32_t sw = live ? ((uint32_t) (ft * S + ks) * Q8PC_STAGE + (uint32_t) half * Q8PC_HB) : wbytes;
        R.w[0] = q8mf_buf_x4(wrsrc, (int) (sw + tid * 16), 0, AUX);
        R.w[1] = q8mf_buf_x4(wrsrc, (int) (sw + (tid + 256) * 16), 0, AUX);
    };
    auto issue_a = [&](const int ks, const bool live) __attribute__((always_inline)) {
        const uint32_t sa = live ? (uint32_t) (ks * Q8MF_A1) : abytes;
        H0a = q8mf_buf_x4(arsrc, (int) (sa + ab0[0]), 0, 0);
        H0b = q8mf_buf_x4(arsrc, (int) (sa + ab0[1]), 0, 0);
        H1a = q8mf_buf_x4(arsrc, (int) (sa + ab1[0]), 0, 0);
        H1b = q8mf_buf_x4(arsrc, (int) (sa + ab1[1]), 0, 0);
    };

    char * red = lds + LW + 2 * Q8MF_A1;
    const int wl0 = (tid >> 4) * Q8PC_LROW + (tid & 15) * 16;
    auto commit_w = [&](const wregs & R) __attribute__((always_inline)) {
        *(q8mf_v4i *) (lds + wl0)                  = R.w[0];
        *(q8mf_v4i *) (lds + wl0 + 16 * Q8PC_LROW) = R.w[1];
    };
    auto commit_a = [&]() __attribute__((always_inline)) {
        char * a0 = lds + LW;
        char * a1 = lds + LW + Q8MF_A1;
        *(q8mf_v4i *) (a0 + tid * 16) = H0a;
        *(q8mf_v4i *) (tid < 32 ? a0 + (tid + 256) * 16 : red + lane * 16) = H0b;
        *(q8mf_v4i *) (a1 + tid * 16) = H1a;
        *(q8mf_v4i *) (tid < 32 ? a1 + (tid + 256) * 16 : red + lane * 16) = H1b;
    };

    const int rg = w & 1;
    const int kh = w >> 1;
    const int j  = lane & 15;
    const int gq = lane >> 4;
    const int c0 = 4 * gq;
    float acc0_0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc0_1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1_0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1_1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto compute_into = [&](float (&a0)[4], float (&a1)[4]) __attribute__((always_inline)) {
        const char * lw  = lds + (16 * rg + j) * Q8PC_LROW + 8 * gq;
        const char * la0 = lds + LW;
        const char * la1 = lds + LW + Q8MF_A1;
#pragma unroll 2
        for (int ii = 0; ii < 4; ++ii) {
            const int    i  = 4 * kh + ii;
            const int2   wv = *(const int2 *) (lw + 32 * i);
            const q8mf_v4i z = {0, 0, 0, 0};
            {
                const int2   a  = *(const int2 *) (la0 + i * 512 + lane * 8);
                const float4 da = *(const float4 *) (la0 + Q8MF_KS * 512 + i * 64 + gq * 16);
                q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, wv.x, z, 0, 0, 0);
                s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, wv.y, s, 0, 0, 0);
                a0[0] += (float) s[0] * da.x;
                a0[1] += (float) s[1] * da.y;
                a0[2] += (float) s[2] * da.z;
                a0[3] += (float) s[3] * da.w;
            }
            {
                const int2   a  = *(const int2 *) (la1 + i * 512 + lane * 8);
                const float4 da = *(const float4 *) (la1 + Q8MF_KS * 512 + i * 64 + gq * 16);
                q8mf_v4i s = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, wv.x, z, 0, 0, 0);
                s          = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, wv.y, s, 0, 0, 0);
                a1[0] += (float) s[0] * da.x;
                a1[1] += (float) s[1] * da.y;
                a1[2] += (float) s[2] * da.z;
                a1[3] += (float) s[3] * da.w;
            }
        }
    };

    int cft = u0 / S, cks = u0 - (u0 / S) * S;
    int nft = cft, nks = cks;
    auto advance_next = [&]() __attribute__((always_inline)) {
        if (++nks == S) {
            nks = 0;
            ++nft;
        }
    };

    wregs Rw;
    issue_a(nks, true);
    issue_w(Rw, nft, nks, 0, true);
    asm volatile("" ::: "memory");
    advance_next();

    auto flush_half = [&](float (&a0)[4], float (&a1)[4], const int col_base, const int ts, const bool full, const int row0) __attribute__((always_inline)) {
        float * rf = (float *) red;
        const int cb = col_base + c0;
        const int slot = ts < u0 ? 0 : 1;
        constexpr size_t HALF_STRIDE = (size_t) (2 * Q8MF_MAXM * 32);
        constexpr size_t SLOT_STRIDE = (size_t) 2 * HALF_STRIDE;
        float * p0 = part + ((size_t) g * 2 + (size_t) slot) * SLOT_STRIDE + (size_t) cb * 32 + 16 * rg + j;
        if (kh == 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                rf[(rg * 4 + r) * 64 + lane] = a0[r];
            }
        }
        Q8MF_LDS_BARRIER();
        if (kh == 0) {
            const float sc0 = wsc[row0];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float v = (a0[r] + rf[(rg * 4 + r) * 64 + lane]) * sc0;
                if (cb + r < M) {
                    if (full) {
                        out[(int64_t) (cb + r) * out_s1 + row0] = v;
                    } else {
                        __hip_atomic_store(p0 + r * 32, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
        Q8MF_LDS_BARRIER();
        if (kh == 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                rf[(rg * 4 + r) * 64 + lane] = a1[r];
            }
        }
        Q8MF_LDS_BARRIER();
        if (kh == 0) {
            const float sc1 = wsc[row0 + 32];
            float * p1 = p0 + HALF_STRIDE;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float v = (a1[r] + rf[(rg * 4 + r) * 64 + lane]) * sc1;
                if (cb + r < M) {
                    if (full) {
                        out[(int64_t) (cb + r) * out_s1 + row0 + 32] = v;
                    } else {
                        __hip_atomic_store(p1 + r * 32, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            a0[r] = 0.0f;
            a1[r] = 0.0f;
        }
    };

    for (int u = u0; u < u1; ++u) {
        const bool next_live = (u + 1) < u1;
        commit_w(Rw);
        commit_a();
        issue_w(Rw, cft, cks, 1, true);
        Q8MF_LDS_BARRIER();
        compute_into(acc0_0, acc0_1);
        Q8MF_LDS_BARRIER();

        commit_w(Rw);
        issue_a(nks, next_live);
        issue_w(Rw, nft, nks, 0, next_live);
        advance_next();
        Q8MF_LDS_BARRIER();
        compute_into(acc1_0, acc1_1);

        if (cks == S - 1 || u == u1 - 1) {
            const int  ts   = cft * S;
            const bool full = ts >= u0 && ts + S <= u1;
            const int  row0 = cft * 64 + 16 * rg + j;
            flush_half(acc0_0, acc1_0, 0,         ts, full, row0);
            Q8MF_LDS_BARRIER();
            flush_half(acc0_1, acc1_1, Q8MF_MAXM, ts, full, row0);
        }
        if (++cks == S) {
            cks = 0;
            ++cft;
        }
        Q8MF_LDS_BARRIER();
    }

    q8mf6_det_epilogue<2 * Q8MF_MAXM, false, true>(red, part, tickets, nullptr, out, out_s1, u0, u1, S, U, G, M, tid);
#else
    GGML_UNUSED(W); GGML_UNUSED(wbytes); GGML_UNUSED(wsc); GGML_UNUSED(act); GGML_UNUSED(abytes);
    GGML_UNUSED(S); GGML_UNUSED(U); GGML_UNUSED(G); GGML_UNUSED(M); GGML_UNUSED(out); GGML_UNUSED(out_s1);
    GGML_UNUSED(part); GGML_UNUSED(tickets);
    NO_DEVICE_CODE;
#endif
}

static void ggml_cuda_mul_mat_q8_pc(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * src1_gate = nullptr) {
    const q8mf_cfg & cfg = q8mf_get_cfg();
    const int M = (int) src1->ne[1];
    const bool m32 = M > Q8MF_MAXM;
    {
        static std::atomic<int64_t> n_calls{0};
        if (n_calls.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8pc: I8PC per-channel int8 packed path ran (call 1, P=2, slc=%d, reduce=%s, %s)\n",
                cfg.slc, cfg.det ? "det-ticket" : "atomic", q8pc_build_marker);
        }
        if (m32) {
            static std::atomic<int64_t> n_m32_calls{0};
            if (n_m32_calls.fetch_add(1) == 0) {
                GGML_LOG_INFO("ggml_cuda_q8pc_m32: C26-Q8PC-M32 single-weight-stream M=17..32 path ran (call 1, M=%d, K=%lld, N=%lld, slc=%d, reduce=%s)\n",
                    M, (long long) src0->ne[0], (long long) src0->ne[1], cfg.slc, cfg.det ? "det-ticket" : "atomic");
            }
        }
    }
    cudaStream_t stream = ctx.stream();
    const int     N      = (int) src0->ne[1];
    const int     nblk   = (int) (src0->ne[0] / 32);
    const int64_t s1     = src1->nb[1] / sizeof(float);
    const int64_t dst_s1 = dst->nb[1]  / sizeof(float);
    const int     S      = nblk / Q8MF_KS;
    const int     n_ht   = (N / Q8MF_RT) * 2;
    const int     U      = n_ht * S;
    const int     ncu    = ggml_cuda_info().devices[ctx.device].nsm;
    GGML_ASSERT(M >= 1 && M <= 2 * Q8MF_MAXM && nblk % Q8MF_KS == 0 && N % Q8MF_RT == 0);
    const char *   W      = (const char *) src0->data;
    const uint32_t wbytes = (uint32_t) ((int64_t) N * src0->ne[0]);   // int8 region only; the scale table follows it
    const float *  wsc    = (const float *) (W + (int64_t) N * src0->ne[0]);
    float * d = (float *) dst->data;

    // WAVE 22A: Direct-register zero-barrier M == 1 path on 1.000 B/w I8PC weights (supports optional G2 SwiGLU gate).
    if (M == 1 && !cfg.poison && !cfg.tamper && q8mf6_direct_m1_on() && q8mf6_nosk_m1_on() &&
        dst_s1 == N && (int64_t) N * src0->ne[0] < 0x7fff0000ll) {
        const bool use_r8 = q8mf6_nosk_r8_on() && N >= 8192 && (N % 8) == 0;
        const float * x_ptr = (const float *) src1->data;
        const float * g_ptr = src1_gate ? (const float *) src1_gate->data : nullptr;
        if (use_r8) {
            const dim3 grid(N / 8, 1, 1);
            if (g_ptr != nullptr) {
                if (cfg.slc) q8pc_direct_m1_nosk_r8<2, true><<<grid, 64, 0, stream>>>(W, wbytes, wsc, x_ptr, g_ptr, S, d);
                else         q8pc_direct_m1_nosk_r8<0, true><<<grid, 64, 0, stream>>>(W, wbytes, wsc, x_ptr, g_ptr, S, d);
            } else {
                if (cfg.slc) q8pc_direct_m1_nosk_r8<2, false><<<grid, 64, 0, stream>>>(W, wbytes, wsc, x_ptr, nullptr, S, d);
                else         q8pc_direct_m1_nosk_r8<0, false><<<grid, 64, 0, stream>>>(W, wbytes, wsc, x_ptr, nullptr, S, d);
            }
        } else {
            const dim3 grid(N / 4, 1, 1);
            if (g_ptr != nullptr) {
                if (cfg.slc) q8pc_direct_m1_nosk<2, true><<<grid, 64, 0, stream>>>(W, wbytes, wsc, x_ptr, g_ptr, S, d);
                else         q8pc_direct_m1_nosk<0, true><<<grid, 64, 0, stream>>>(W, wbytes, wsc, x_ptr, g_ptr, S, d);
            } else {
                if (cfg.slc) q8pc_direct_m1_nosk<2, false><<<grid, 64, 0, stream>>>(W, wbytes, wsc, x_ptr, nullptr, S, d);
                else         q8pc_direct_m1_nosk<0, false><<<grid, 64, 0, stream>>>(W, wbytes, wsc, x_ptr, nullptr, S, d);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int n_ft  = N / Q8MF_RT;
    const int U_r64 = n_ft * S;
    static const bool r64_m32_en = q8mf_env_int("GGML_HIP_Q8_MF6_R64_M32", 1) != 0;
    const bool r64_m32_ok = cfg.det && m32 && cfg.wg == 0 && r64_m32_en && U_r64 >= 6 * ncu;
    const int G = r64_m32_ok ? 3 * ncu
                             : std::max(1, std::min(cfg.wg > 0 ? cfg.wg : (m32 ? 3 : 4) * ncu, U));
    const size_t abytes = (size_t) S * Q8MF_A1;
    char * pre_act = nullptr;
    bool   dst_zeroed = false;
    if (!m32 && src1_gate == nullptr && !ctx.ak_tf3_act_ready.empty()) {
        auto it = ctx.ak_tf3_consumer_act.find(dst);
        if (it != ctx.ak_tf3_consumer_act.end() && ctx.ak_tf3_act_ready.count(it->second) && it->second->data != nullptr) {
            pre_act    = (char *) it->second->data;
            dst_zeroed = ctx.ak_tf3_dst_zeroed.count(dst) > 0;
        }
    }
    ggml_cuda_pool_alloc<char> act;
    char * act_ptr = pre_act;
    if (act_ptr != nullptr) {
        if (!cfg.det && !dst_zeroed) {
            CUDA_CHECK(cudaMemsetAsync(d, 0, (size_t) M * dst_s1 * sizeof(float), stream));
        }
        static std::atomic<uint64_t> n_tf3_pc_hits{0};
        if (n_tf3_pc_hits.fetch_add(1) == 0) {
            fprintf(stderr, "ggml_cuda_q8mf_tf3: C25-TAILFUSE3 consumer reused pre-quantized act (path=I8PC, dst_zeroed=%d, M=%d, K=%d, N=%d)\n",
                    (int) dst_zeroed, M, (int) src0->ne[0], N);
            GGML_LOG_INFO("ggml_cuda_q8mf_tf3: C25-TAILFUSE3 consumer reused pre-quantized act (path=I8PC, dst_zeroed=%d, M=%d, K=%d, N=%d)\n",
                          (int) dst_zeroed, M, (int) src0->ne[0], N);
        }
    } else {
        act.alloc(ctx.pool(), m32 ? 2 * abytes : abytes);
        act_ptr = act.get();
        const int gy = cfg.det ? std::min(m32 ? 2 * Q8MF_MAXM : Q8MF_MAXM, (M + 3) & ~3) : (m32 ? 2 * Q8MF_MAXM : Q8MF_MAXM);   // det: z == nullptr, y >= M blocks are no-ops
        const dim3 grid((nblk + 7) / 8, gy, 1);
        float * z_ptr = cfg.det ? nullptr : d;
        const int64_t z_s1 = cfg.det ? 0 : dst_s1;
        const int z_N = cfg.det ? 0 : N;
        if (src1_gate == nullptr) {
            q8mf_pre_i8<<<grid, 256, 0, stream>>>((const float *) src1->data, s1, nblk, M, act_ptr, nullptr, 0, z_ptr, z_s1, z_N);
        } else {
            q8mf_pre_i8<<<grid, 256, 0, stream>>>((const float *) src1->data, s1, nblk, M, act_ptr, nullptr, 0, z_ptr, z_s1, z_N,
                (const float *) src1_gate->data, src1_gate->nb[1] / sizeof(float));
        }
    }
    if (cfg.det) {
        const size_t max_m = m32 ? (size_t) (2 * Q8MF_MAXM) : (size_t) Q8MF_MAXM;
        const size_t part_elems = (size_t) G * 2 * (r64_m32_ok ? 2 : 1) * max_m * 32;
        ggml_cuda_pool_alloc<float> part(ctx.pool(), part_elems);
        uint32_t * tickets = q8mf_get_tickets(ctx.device, (size_t) (r64_m32_ok ? n_ft : n_ht), stream);
        if (cfg.poison) {
            CUDA_CHECK(cudaMemsetAsync(part.get(), 0xa5, part_elems * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d, 0xa5, (size_t) M * dst_s1 * sizeof(float), stream));
        }
        if (r64_m32_ok) {
            if (cfg.slc) {
                q8pc_mul_mat_det_r64_m32<2><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, wsc, act_ptr, (uint32_t) (2 * abytes), S, U_r64, G, M, d, dst_s1, part.get(), tickets);
            } else {
                q8pc_mul_mat_det_r64_m32<0><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, wsc, act_ptr, (uint32_t) (2 * abytes), S, U_r64, G, M, d, dst_s1, part.get(), tickets);
            }
        } else if (m32) {
            if (cfg.slc) {
                q8pc_mul_mat_m32_det<2, 2><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, wsc, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1, part.get(), tickets);
            } else {
                q8pc_mul_mat_m32_det<2, 0><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, wsc, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1, part.get(), tickets);
            }
        } else if (cfg.slc) {
            q8pc_mul_mat_det<2, 2><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, wsc, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1, part.get(), tickets);
        } else {
            q8pc_mul_mat_det<2, 0><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, wsc, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1, part.get(), tickets);
        }
        if (cfg.tamper && N > 0 && M > 0) {
            uint32_t bits = 0;
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(&bits, d, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            bits ^= 1u;
            CUDA_CHECK(cudaMemcpy(d, &bits, sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
    } else if (m32) {
        if (cfg.slc) {
            q8pc_mul_mat_m32<2, 2><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, wsc, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1);
        } else {
            q8pc_mul_mat_m32<2, 0><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, wsc, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1);
        }
    } else if (cfg.slc) {
        q8pc_mul_mat<2, 2><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, wsc, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1);
    } else {
        q8pc_mul_mat<2, 0><<<G, Q8MF_NT, 0, stream>>>(W, wbytes, wsc, act_ptr, (uint32_t) abytes, S, U, G, M, d, dst_s1);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------------
// DTREE-0-Q8MF-PACKED-CONSUMERS: consumers that read the in-place packed layout directly (no natural copy).
// (a) q8ip_mmvq: n1 (GGML_HIP_Q8IP_MMVQ_MAX=0 -> V3) Q8_0 x q8_1 matvec. A WG (256 threads) owns Q8IPV_R = 8
//     consecutive rows of one 64-row tile; in the packed layout those rows' segment of a k-stage is ONE contiguous,
//     16 B aligned 8 x 272 = 2176 B run (136 dwordx4), so each iteration streams Q8IPV_U = 8 stages = 8 contiguous runs
//     with fully used dwordx4 loads (next group prefetched into VGPRs while the current one is consumed) into LDS together with the group's 2304 B of q8_1 activations (no per-block global y loads), then 2 threads per Q8_0 block (16 quants each, 4 dp4a per column) consume
//     them. 17 KB LDS, N/8 WGs (17408 rows -> 2176 WGs) -> high occupancy, no stream-K / atomics.
// (b) MMQ prefill (n > 16): ggml_cuda_mul_mat_q is called with a NEGATIVE row stride (-K/32) for a packed weight; the
//     Q8_0 tile loader decodes (row, block) from the natural index and reads the packed address (in-stage blocks stay
//     contiguous because MMQ's 8-block k-iteration == one packed stage). See mmq-load-tiles.cuh.
// (c) cuBLAS prefill (n > 16 where MMQ is not chosen - the 27B default on gfx90a): the h20 q8_0 -> f16 src0 convert reads
//     the packed layout directly (h20_q8_0_packed_to_f16_vec, convert.cu) - one pass instead of natural copy + convert.
static const char q8ipc_build_marker[] __attribute__((used)) =
    "ggml-cuda: Q8_0 packed-layout consumers MMVQ+MMQ (DTREE-0-Q8MF-PACKED-CONSUMERS)";

#define Q8IPV_R  8
#define Q8IPV_U  8                             // stages per iteration (8 x 2176 B = 17 KB per WG in flight)
#define Q8IPV_NT 256
#define Q8IPV_CH (Q8IPV_R * Q8MF_ROWB / 16)   // 136 dwordx4 per (stage, 8-row group)
#define Q8IPV_NL ((Q8IPV_U * Q8IPV_CH + Q8IPV_NT - 1) / Q8IPV_NT)   // 5 dwordx4 per thread per iteration
#define Q8IPV_YC (Q8IPV_U * Q8MF_KS * 36 / 16)                       // 144 dwordx4 of q8_1 activations per iteration

// aligned dword read of a 2-byte aligned LDS int pair (Q8_0 qs): two ds_read_b32 + v_alignbyte
static __device__ __forceinline__ int q8ipv_ld(const char * p) {
    const uintptr_t a = (uintptr_t) p;
    const uint32_t * w = (const uint32_t *) (a & ~(uintptr_t) 3);
    return (int) __builtin_amdgcn_alignbyte(w[1], w[0], (uint32_t) (a & 3));
}

template <int NC>
static __global__ void __launch_bounds__(Q8IPV_NT) q8ip_mmvq(const char * __restrict__ W, const block_q8_1 * __restrict__ y,
        const int S, const int sy, float * __restrict__ dst, const int dst_s1) {
    static_assert(NC == 1, "activations staged in LDS for one column");
    __shared__ int4  lds[Q8IPV_U * Q8IPV_CH + 1];   // +1: the alignbyte read of the last block may touch 4 B past it
    __shared__ int4  ldy[Q8IPV_YC];                  // the group's 64 q8_1 activation blocks (2304 B, contiguous)
    const int ybytes = sy * (int) sizeof(block_q8_1);
    __shared__ float red[NC][Q8IPV_R];
    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x * Q8IPV_R;
    const char * base = W + (int64_t) (row0 >> 6) * S * Q8MF_WSTAGE + (row0 & 63) * Q8MF_ROWB;
    const int r = (tid & 127) >> 4;   // row of the group
    const int b = (tid & 15) >> 1;    // block of the stage row
    const int h = tid & 1;            // half block (16 quants)
    const int g = tid >> 7;           // stage parity
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc[j] = 0.0f;
    }
    // dwordx4 i of a thread covers chunk q = tid + 256 i of the group: (stage u, chunk c) precomputed once (S-independent)
#define Q8IPV_OFF(i) ((tid + (i) * Q8IPV_NT) / Q8IPV_CH * Q8MF_WSTAGE + (tid + (i) * Q8IPV_NT) % Q8IPV_CH * 16)
    const int o0 = Q8IPV_OFF(0), o1 = Q8IPV_OFF(1), o2 = Q8IPV_OFF(2), o3 = Q8IPV_OFF(3), o4 = Q8IPV_OFF(4);
#undef Q8IPV_OFF
    static_assert(Q8IPV_NL == 5, "Q8IPV_ISSUE is unrolled by hand for 5 dwordx4 per thread");
#define Q8IPV_LD1(i, src_, nu_) p##i = *(const int4 *) ((src_) + (tid + (i) * Q8IPV_NT < (nu_) * Q8IPV_CH ? o##i : 0))
#define Q8IPV_ISSUE(ks0_) do {                                                             \
        const int nu_ = min(Q8IPV_U, S - (ks0_));   /* chunks of stages >= nu re-read stage 0 */ \
        const char * src_ = base + (int64_t) (ks0_) * Q8MF_WSTAGE;                         \
        Q8IPV_LD1(0, src_, nu_); Q8IPV_LD1(1, src_, nu_); Q8IPV_LD1(2, src_, nu_);         \
        Q8IPV_LD1(3, src_, nu_); Q8IPV_LD1(4, src_, nu_);                                  \
        const int yo_ = (ks0_) * Q8MF_KS * (int) sizeof(block_q8_1) + tid * 16;            \
        if (tid < Q8IPV_YC && yo_ + 16 <= ybytes) {                                        \
            py = *(const int4 *) ((const char *) y + yo_);                                 \
        }                                                                                  \
    } while (0)
    int4 p0, p1, p2, p3, p4, py = make_int4(0, 0, 0, 0);
    Q8IPV_ISSUE(0);
    for (int ks0 = 0; ks0 < S; ks0 += Q8IPV_U) {
        const int nu = min(Q8IPV_U, S - ks0);
        // slots of stages >= nu hold junk and are never consumed; 1088 = 4 x 256 + 64 -> only the 5th is partial
        lds[tid]                = p0;
        lds[tid + Q8IPV_NT]     = p1;
        lds[tid + 2 * Q8IPV_NT] = p2;
        lds[tid + 3 * Q8IPV_NT] = p3;
        if (tid + 4 * Q8IPV_NT < Q8IPV_U * Q8IPV_CH) {
            lds[tid + 4 * Q8IPV_NT] = p4;
        }
        if (tid < Q8IPV_YC) {
            ldy[tid] = py;
        }
        __syncthreads();
        if (ks0 + Q8IPV_U < S) {
            Q8IPV_ISSUE(ks0 + Q8IPV_U);   // next group in flight while this one is consumed
        }
#pragma unroll
        for (int u0 = 0; u0 < Q8IPV_U; u0 += 2) {
            const int u = u0 + g;
            if (u < nu) {
                const char * blk = (const char *) lds + u * (Q8IPV_CH * 16) + r * Q8MF_ROWB + b * 34;
                const float dx = __half2float(*(const half *) blk);
                const char * qx = blk + 2 + h * 16;
                int xi[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    xi[k] = q8ipv_ld(qx + 4*k);
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const block_q8_1 * yb = (const block_q8_1 *) ldy + u * Q8MF_KS + b;
                    const int * yq = (const int *) yb->qs + h * 4;   // 36 B blocks: dword aligned only
                    int s = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        s = ggml_cuda_dp4a(xi[k], yq[k], s);
                    }
                    acc[j] += dx * __low2float(yb->ds) * (float) s;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc[j] = warp_reduce_sum<16>(acc[j]);
    }
    if (g == 1 && (tid & 15) == 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            red[j][r] = acc[j];
        }
    }
    __syncthreads();
    if (g == 0 && (tid & 15) == 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            dst[j * dst_s1 + row0 + r] = acc[j] + red[j][r];
        }
    }
#undef Q8IPV_ISSUE
#undef Q8IPV_LD1
}

static int q8ip_mmvq_max() {
    static const int v = std::max(0, std::min(1, q8mf_env_int("GGML_HIP_Q8IP_MMVQ_MAX", 0)));   // n1 only; default 0 (C17: packed n1 MMVQ loses on M=1)
    return v;
}

static void q8ip_mul_mat_vec(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static std::atomic<int64_t> n_calls{0};
    if (n_calls.fetch_add(1) == 0) {
        GGML_LOG_INFO("ggml_cuda_q8ip: packed-layout MMVQ ran (call 1, n=%lld, GGML_HIP_Q8IP_MMVQ_MAX=%d)\n",
            (long long) src1->ne[1], q8ip_mmvq_max());
    }
    cudaStream_t stream = ctx.stream();
    const int64_t K   = src0->ne[0];
    const int     N   = (int) src0->ne[1];
    const int     M   = (int) src1->ne[1];
    const int64_t Kp  = GGML_PAD(K, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> yq(ctx.pool(), (size_t) M * Kp / QK8_1 * sizeof(block_q8_1));
    const int64_t s11 = src1->nb[1] / sizeof(float);
    quantize_row_q8_1_cuda((const float *) src1->data, nullptr, yq.get(), GGML_TYPE_Q8_0, K, s11, s11 * M, s11 * M, Kp, M, 1, 1, stream);
    const int S      = (int) (K / 256);
    const int sy     = (int) (Kp / QK8_1);
    const int dst_s1 = (int) (dst->nb[1] / sizeof(float));
    const block_q8_1 * y = (const block_q8_1 *) yq.get();
    float * d = (float *) dst->data;
    const char * W = (const char *) src0->data;
    const int grid = N / Q8IPV_R;
    switch (M) {
        case 1: q8ip_mmvq<1><<<grid, Q8IPV_NT, 0, stream>>>(W, y, S, sy, d, dst_s1); break;
        default: GGML_ABORT("q8ip_mmvq: bad n %d", M);
    }
    CUDA_CHECK(cudaGetLastError());
}

// prefill (n > Q8MF_MAXM): MMQ reads the packed layout (GGML_HIP_Q8IP_MMQ=0 -> transient natural copy as before)
// prefill on the cuBLAS route (this tree's default for Q8_0 at large n on gfx90a): packed -> natural f16 in one pass
bool ggml_cuda_q8ip_blas_handles(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    static const bool on = q8mf_env_int("GGML_HIP_Q8IP_BLAS", 1) != 0;
    if (on && ggml_cuda_q8ip_is_q8wp(src0)) {   // Q8-W8-INPLACE-E2E-1: q8wp -> natural f16 one-pass convert + cuBLAS
        return ggml_cuda_h20_enabled() && getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") == nullptr && src0->view_src == nullptr &&
            src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && dst->op_params[0] != GGML_PREC_F32 &&
            fast_fp16_hardware_available(cc) && ggml_is_contiguous(dst) &&
            src1->ne[1] > Q8MF_MAXM && src1->ne[2] == 1 && src1->ne[3] == 1;
    }
    return on && ggml_cuda_h20_enabled() && getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") == nullptr &&
        ggml_cuda_q8ip_is_stage(src0) && !ggml_cuda_q8pc_is_packed(src0) && src1->type == GGML_TYPE_F32 &&
        dst->type == GGML_TYPE_F32 && dst->op_params[0] != GGML_PREC_F32 && fast_fp16_hardware_available(cc) && ggml_is_contiguous(dst) &&
        src1->ne[1] > Q8MF_MAXM && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        !ggml_cuda_q8ip_mmq_handles(src0, src1, dst, cc);
}

bool ggml_cuda_q8ip_mmq_handles(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    static const bool on = q8mf_env_int("GGML_HIP_Q8IP_MMQ", 1) != 0;
    // I8PC tensors are not Q8_0-packed: prefill gets the requantized natural copy (ggml_cuda_q8ip_substitute)
    return on && ggml_cuda_q8ip_is_stage(src0) && !ggml_cuda_q8pc_is_packed(src0) && src1->type == GGML_TYPE_F32 &&
        dst->type == GGML_TYPE_F32 && src1->ne[1] > Q8MF_MAXM && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_cuda_should_use_mmq(GGML_TYPE_Q8_0, cc, src1->ne[1], /*n_experts =*/ 0);
}

void ggml_cuda_mul_mat_q8_mf(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const q8mf_cfg & cfg0 = q8mf_get_cfg();
    const int flat_m = q8mf_flatten_3d(src0, src1, dst);
    if (flat_m != 0) {
        const int max_m = q8mf_max_m(src0);
        for (int64_t first = 0; first < flat_m; first += max_m) {
            const int count = (int) std::min<int64_t>(max_m, flat_m - first);
            ggml_tensor x = *src1;
            ggml_tensor y = *dst;
            x.data = (char *) src1->data + (size_t) first * src1->nb[1];
            y.data = (char *) dst->data + (size_t) first * dst->nb[1];
            x.ne[1] = y.ne[1] = count;
            x.ne[2] = y.ne[2] = 1;
            x.nb[2] = x.nb[3] = (size_t) count * x.nb[1];
            y.nb[2] = y.nb[3] = (size_t) count * y.nb[1];
            // Pool allocations and ticket resets stay ordered on the capture stream.
            ggml_cuda_mul_mat_q8_mf6(ctx, src0, &x, &y, nullptr, true);
        }
        return;
    }
    if (ggml_cuda_q8pc_is_packed(src0)) {   // AK-ASM-I8GEMM-PERCHANNEL-GEMV: I8PC layout, n 1..16 (mf_handles)
        ggml_cuda_mul_mat_q8_pc(ctx, src0, src1, dst);
        return;
    }
    size_t ne2_xs = 0, ne2_ds = 0;
    if (q8mf_batch_ne2(src0, src1, dst, ne2_xs, ne2_ds) == 0 && src1->ne[1] <= q8ip_mmvq_max() && ggml_cuda_q8ip_is_stage(src0)) {   // DTREE-0-Q8MF-PACKED-CONSUMERS
        q8ip_mul_mat_vec(ctx, src0, src1, dst);
        return;
    }
    if (cfg0.variant == 6 && ggml_cuda_q8ip_is_stage(src0)) {
        ggml_cuda_mul_mat_q8_mf6(ctx, src0, src1, dst);
        return;
    }
    q8mf_cfg cfg = cfg0;
    if (cfg.variant == 6) {   // V5 reads only the packed layout; natural-layout weights run V3 (MF=3)
        cfg.variant = 3;
    }
    if (cfg.variant == 5) {
        ggml_cuda_mul_mat_q8_mf5(ctx, src0, src1, dst);
        return;
    }
    {
        // Path witness (gate packets grep it; also a content marker of the build).
        static std::atomic<int64_t> n_calls{0};
        if (n_calls.fetch_add(1) == 0) {
            if (cfg.variant <= 2) {
                GGML_LOG_INFO("ggml_cuda_q8_mf: V2 stream-K small-M Q8_0 path ran (call 1, GGML_HIP_Q8_MF=%d, %s)\n",
                    cfg.variant, cfg.variant == 1 ? "int8 mfma_i32_16x16x16i8" : "f16 mfma_f32_32x32x8f16 in-register dequant");
            } else {
                GGML_LOG_INFO("ggml_cuda_q8_mf: V3 2-WG/CU 3-stage stream-K small-M Q8_0 path ran (call 1, GGML_HIP_Q8_MF=%d, %s, "
                    "slc=%d, repack=%d)\n", cfg.variant, cfg.variant == 3 ? "int8 mfma_i32_16x16x16i8" : "f16 mfma_f32_16x16x16f16 in-register dequant",
                    cfg.slc, cfg.repack);
            }
        }
    }
    GGML_ASSERT(cfg.variant >= 1 && cfg.variant <= 4);
    cudaStream_t stream = ctx.stream();

    const int     N       = (int) src0->ne[1];
    const int     M       = (int) src1->ne[1];
    const int     nblk    = (int) (src0->ne[0] / 32);
    const int64_t s1      = src1->nb[1] / sizeof(float);
    const int64_t dst_s1  = dst->nb[1]  / sizeof(float);
    const int     n_tiles = (N + Q8MF_RT - 1) / Q8MF_RT;
    const int     S       = nblk / Q8MF_KS;
    const int     T       = n_tiles * S;
    const int     ncu     = ggml_cuda_info().devices[ctx.device].nsm;
    GGML_ASSERT(M >= 1 && M <= Q8MF_MAXM && nblk % Q8MF_KS == 0);

    const bool v3 = cfg.variant >= 3;
    int G, L = 0;
    if (v3) {   // balanced split, 2 WGs per CU (every WG gets >= 1 stage)
        G = std::max(1, std::min(cfg.wg > 0 ? cfg.wg : 2 * ncu, T));
    } else {
        const int G0 = std::max(1, std::min(cfg.wg > 0 ? cfg.wg : ncu, T));
        L = (T + G0 - 1) / G0;
        G = (T + L - 1) / L;
    }

    const int  astage = cfg.variant == 1 || cfg.variant == 3 ? Q8MF_A1 : Q8MF_A2;
    const size_t abytes = (size_t) S * astage;
    ggml_cuda_pool_alloc<char>  act(ctx.pool(), abytes);
    ggml_cuda_pool_alloc<int>   cnt_pool;
    int * cnt_ptr = nullptr;
    int * pre_cnt = nullptr;
    int   pre_ncnt = 0;
    if (cfg.det) {
        cnt_ptr = (int *) q8mf_get_tickets(ctx.device, (size_t) n_tiles, stream);
    } else {
        cnt_pool.alloc(ctx.pool(), (size_t) n_tiles);
        cnt_ptr  = cnt_pool.get();
        pre_cnt  = cnt_ptr;
        pre_ncnt = n_tiles;
    }
    const size_t part_elems = (size_t) G * 2 * Q8MF_MAXM * Q8MF_RT;
    ggml_cuda_pool_alloc<float> part(ctx.pool(), part_elems);
    if (cfg.poison && cfg.det) {
        CUDA_CHECK(cudaMemsetAsync(part.get(), 0xa5, part_elems * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0xa5, (size_t) M * dst_s1 * sizeof(float), stream));
    }
    {
        const dim3 grid((nblk + 7) / 8, Q8MF_MAXM, 1);
        if (cfg.variant == 1 || cfg.variant == 3) {
            q8mf_pre_i8<<<grid, 256, 0, stream>>>((const float *) src1->data, s1, nblk, M, act.get(), pre_cnt, pre_ncnt);
        } else if (cfg.variant == 2) {
            q8mf_pre_f16<<<grid, 256, 0, stream>>>((const float *) src1->data, s1, nblk, M, act.get(), pre_cnt, pre_ncnt);
        } else {
            q8mf_pre_f16x16<<<grid, 256, 0, stream>>>((const float *) src1->data, s1, nblk, M, act.get(), pre_cnt, pre_ncnt);
        }
    }

    const char *   W      = (const char *) src0->data;
    const int      nb01   = (int) src0->nb[1];
    uint32_t       wbytes = (uint32_t) ggml_nbytes(src0);   // = N * nb01 (contiguous): rows >= N are out of range
    // V3 addressing: chunk q of a stage at (q/17)*rowstride + (q%17)*16, stage (tile, ks) at tile*tstride + ks*kstride
    int      rowstride = nb01;
    int      kstride   = Q8MF_ROWB;
    uint32_t tstride   = (uint32_t) Q8MF_RT * (uint32_t) nb01;
    ggml_cuda_pool_alloc<char> ptmp;
    if (v3 && ggml_cuda_q8ip_is_stage(src0)) {   // DTREE-0-Q8MF-REPACK-INPLACE: weight already packed in place
        rowstride = Q8MF_ROWB;
        kstride   = Q8MF_WSTAGE;
        tstride   = (uint32_t) S * Q8MF_WSTAGE;
    } else if (v3 && cfg.repack > 0) {
        size_t pbytes = 0;
        W         = q8mf_get_packed(ctx, src0, cfg.repack, ptmp, pbytes);
        wbytes    = (uint32_t) pbytes;
        rowstride = Q8MF_ROWB;
        kstride   = Q8MF_WSTAGE;
        tstride   = (uint32_t) S * Q8MF_WSTAGE;
    }
    float *        d      = (float *) dst->data;
    switch (cfg.variant * 2 + cfg.slc) {
        case 2: case 3:
            q8mf2_mul_mat<1><<<G, Q8MF_NT, 0, stream>>>(W, nb01, N, wbytes, act.get(), (uint32_t) abytes, S, T, L, M, d, dst_s1, part.get(), cnt_ptr);
            break;
        case 4: case 5:
            q8mf2_mul_mat<2><<<G, Q8MF_NT, 0, stream>>>(W, nb01, N, wbytes, act.get(), (uint32_t) abytes, S, T, L, M, d, dst_s1, part.get(), cnt_ptr);
            break;
#define Q8MF3_CASE(c, v, aux) case c: \
            q8mf3_mul_mat<v, aux><<<G, Q8MF_NT, 0, stream>>>(W, rowstride, kstride, tstride, wbytes, act.get(), (uint32_t) abytes, S, T, G, M, N, d, dst_s1, part.get(), cnt_ptr); \
            break;
        Q8MF3_CASE(6, 3, 0) Q8MF3_CASE(7, 3, 2) Q8MF3_CASE(8, 4, 0) Q8MF3_CASE(9, 4, 2)
#undef Q8MF3_CASE
        default: GGML_ABORT("q8_mf: bad variant %d", cfg.variant);
    }
    if (cfg.tamper && cfg.det && N > 0 && M > 0) {
        uint32_t bits = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(&bits, d, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bits ^= 1u;
        CUDA_CHECK(cudaMemcpy(d, &bits, sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------------
// AK-RF-27B-TAIL-FUSE-2 G2 (GGML_CUDA_AK_TF2_G2=1, default off): FFN SwiGLU folded into the down-proj's V5 (MF=6) pre-pass.
// glu = GLU(SWIGLU, a, b) (split form, not swapped), mm = MUL_MAT(W packed Q8_0, glu): the pre-pass quantizes silu(a) * b
// directly, the GLU launch and its [ff, M] f32 round trip are gone. Same path as ggml_cuda_mul_mat_q8_mf would take
// for (W, glu) (variant 6, packed weight, n above the packed-MMVQ cap), so dst is the knob-off result bit-for-bit up to
// the V5 kernel's own atomic order.
bool ggml_cuda_q8_mf6_glu_supported(const ggml_tensor * glu, const ggml_tensor * mm) {
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || mm->op != GGML_OP_MUL_MAT ||
        mm->src[1] != glu || glu->src[1] == nullptr || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const ggml_tensor * a  = glu->src[0];
    const ggml_tensor * b  = glu->src[1];
    const ggml_tensor * w  = mm->src[0];
    const bool is_pc = ggml_cuda_q8pc_is_packed(w);
    if (q8mf_get_cfg().variant != 6 || !ggml_cuda_q8ip_is_stage(w) || !ggml_cuda_q8ip_mf_handles(w, glu, mm) ||
        (!is_pc && glu->ne[1] <= q8ip_mmvq_max())) {
        return false;
    }
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, glu) || !ggml_are_same_shape(b, glu) || a->ne[2] != 1 || a->ne[3] != 1 ||
        a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || a->nb[1] % sizeof(float) != 0 ||
        b->nb[1] % sizeof(float) != 0) {
        return false;
    }
    // Belt-and-suspenders aliasing guard: q8mf_pre_i8 zeros mm->data while reading a and b.
    // graph_optimize adds add_alloc_dep(mm, a/b); refuse fusion if mm still aliases either input.
    if (mm->data != nullptr) {
        auto overlaps = [](const ggml_tensor * x, const ggml_tensor * y) {
            if (x->data == nullptr || y->data == nullptr) return false;
            const uintptr_t x0 = (uintptr_t) x->data, x1 = x0 + ggml_nbytes(x);
            const uintptr_t y0 = (uintptr_t) y->data, y1 = y0 + ggml_nbytes(y);
            return x0 < y1 && y0 < x1;
        };
        if (overlaps(mm, a) || overlaps(mm, b)) {
            return false;
        }
    }
    const int nblk = (int) (w->ne[0] / 32);
    const int max_m = q8mf_max_m(w);
    return glu->ne[0] == w->ne[0] && nblk % Q8MF_KS == 0 && w->ne[1] % Q8MF_RT == 0 && glu->ne[1] >= 1 &&
           glu->ne[1] <= max_m;
}

void ggml_cuda_q8_mf6_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * mm) {
    ggml_cuda_ak_tf2_note(2, "swiglu into the q8mf6 down-proj pre-pass");
    if (ggml_cuda_q8pc_is_packed(mm->src[0])) {
        ggml_cuda_mul_mat_q8_pc(ctx, mm->src[0], glu->src[0], mm, glu->src[1]);
    } else {
        ggml_cuda_mul_mat_q8_mf6(ctx, mm->src[0], glu->src[0], mm, glu->src[1]);
    }
}

// WAVE 12B (GGML_HIP_Q8_MF6_GLU_M1, default 1) + WAVE 15A (GGML_HIP_Q8_MF6_GLU_M16, default 1):
// Fused stage-packed Q8_0 gate+up+SwiGLU for M == 1 (zero-split-K direct) and M = 2..16 (Stream-K MFMA).
static bool q8mf6_glu_m1_on() {
    static const bool on = q8mf_env_int("GGML_HIP_Q8_MF6_GLU_M1", 1) != 0;
    return on;
}

static bool q8mf6_glu_m16_on() {
    static const bool on = q8mf_env_int("GGML_HIP_Q8_MF6_GLU_M16", 1) != 0;
    return on;
}

static bool q8mf6_glu_m32_on() {
    static const bool on = q8mf_env_int("GGML_HIP_Q8_MF6_GLU_M32", 1) != 0;
    return on;
}

bool ggml_cuda_q8_mf6_gate_up_glu_supported(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
#if defined(GGML_USE_HIP)
    const q8mf_cfg & cfg = q8mf_get_cfg();
    if (cfg.variant != 6 || !cfg.det) {
        return false;
    }
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * src1   = up->src[1];
    if (src1 != gate->src[1] || src1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t M = src1->ne[1];
    const int64_t max_m = q8mf_max_m(w_up);
    if (M < 1 || M > max_m || glu->ne[1] != M || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        glu->ne[2] != 1 || glu->ne[3] != 1) {
        return false;
    }
    if (M == 1) {
        if (!q8mf6_glu_m1_on() || !q8mf6_direct_m1_on() || !q8mf6_inline_on()) {
            return false;
        }
    } else if (M <= Q8MF_MAXM) {
        if (!q8mf6_glu_m16_on()) {
            return false;
        }
    } else {
        if (!q8mf6_glu_m32_on()) {
            return false;
        }
    }
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
        glu->nb[0] != sizeof(float) || (glu->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    const bool is_pc_up   = ggml_cuda_q8pc_is_packed(w_up);
    const bool is_pc_gate = ggml_cuda_q8pc_is_packed(w_gate);
    if (is_pc_up != is_pc_gate) {
        return false;
    }
    if (!is_pc_up && (!ggml_cuda_q8ip_is_stage(w_up) || !ggml_cuda_q8ip_is_stage(w_gate))) {
        return false;
    }
    if (!ggml_are_same_shape(w_up, w_gate) || w_up->type != GGML_TYPE_Q8_0 || w_gate->type != GGML_TYPE_Q8_0) {
        return false;
    }
    const int64_t K = w_up->ne[0];
    const int64_t N = w_up->ne[1];
    if (K < 256 || (K % 256) != 0 || N < 4096 || (N % Q8MF_RT) != 0 || src1->ne[0] != K || glu->ne[0] != N) {
        return false;
    }
    if (ggml_nbytes(w_up) >= 0x7fff0000ull || ggml_nbytes(w_gate) >= 0x7fff0000ull) {
        return false;
    }
    return true;
#else
    GGML_UNUSED(up); GGML_UNUSED(gate); GGML_UNUSED(glu);
    return false;
#endif
}

void ggml_cuda_q8_mf6_gate_up_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * w_up, const ggml_tensor * w_gate,
                                  const ggml_tensor * src1, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const q8mf_cfg & cfg = q8mf_get_cfg();
    const int      M      = (int) src1->ne[1];
    const int      N      = (int) w_up->ne[1];
    const int      nblk   = (int) (w_up->ne[0] / 32);
    const int      S      = nblk / Q8MF_KS;
    const bool     is_pc  = ggml_cuda_q8pc_is_packed(w_up);
    const uint32_t wbytes = is_pc ? (uint32_t) ((int64_t) N * w_up->ne[0]) : (uint32_t) ggml_nbytes(w_up);
    const float *  wsc_up   = is_pc ? (const float *) ((const char *) w_up->data   + (int64_t) N * w_up->ne[0])   : nullptr;
    const float *  wsc_gate = is_pc ? (const float *) ((const char *) w_gate->data + (int64_t) N * w_gate->ne[0]) : nullptr;
    cudaStream_t   stream = ctx.stream();
    if (M == 1) {
        if (is_pc) {
            const dim3 grid(N / 4, 1, 1);
            if (cfg.slc) {
                q8pc_direct_m1_glu<2><<<grid, 64, 0, stream>>>(
                    (const char *) w_up->data, wsc_up, (const char *) w_gate->data, wsc_gate,
                    wbytes, (const float *) src1->data, S, (float *) dst->data);
            } else {
                q8pc_direct_m1_glu<0><<<grid, 64, 0, stream>>>(
                    (const char *) w_up->data, wsc_up, (const char *) w_gate->data, wsc_gate,
                    wbytes, (const float *) src1->data, S, (float *) dst->data);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        static const bool glu_preq_en = q8mf_env_int("GGML_HIP_Q8_MF6_NOSK_PREQ", 1) != 0;
        static const int64_t glu_preq_min_bytes = (int64_t) q8mf_env_int("GGML_HIP_Q8_M1_PREQ_MIN_MB", 24) * (1024ll * 1024ll);
        if (glu_preq_en && (((uintptr_t) src1->data) & 15u) == 0) {
            const int32_t * aq = nullptr;
            const float   * ad = nullptr;
            const bool allow_launch = (int64_t) ggml_nbytes(w_up) >= glu_preq_min_bytes;
            if (ggml_cuda_q8_m1_preq_ensure(ctx, src1->data, (int) (w_up->ne[0] / 32), 1, 0u, &aq, &ad, nullptr, allow_launch)) {
                const dim3 grid_preq(N / 4, 1, 1);
                if (cfg.slc) {
                    q8mf6_direct_m1_glu_preq<2><<<grid_preq, 64, 0, stream>>>(
                        (const char *) w_up->data, (const char *) w_gate->data, wbytes, aq, ad, S, (float *) dst->data);
                } else {
                    q8mf6_direct_m1_glu_preq<0><<<grid_preq, 64, 0, stream>>>(
                        (const char *) w_up->data, (const char *) w_gate->data, wbytes, aq, ad, S, (float *) dst->data);
                }
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        const dim3 grid(N / 16, 1, 1);
        {
            static std::atomic<int64_t> n_calls{0};
            if (n_calls.fetch_add(1) == 0) {
                GGML_LOG_INFO("ggml_cuda_q8_mf6: fused gate+up+SwiGLU M=1 direct kernel ran (call 1, N=%d, K=%lld, grid=%d, GGML_HIP_Q8_MF6_GLU_M1=1)\n",
                    N, (long long) w_up->ne[0], N / 16);
            }
        }
        if (cfg.slc) {
            q8mf6_direct_m1_glu<2><<<grid, Q8MF_NT, 0, stream>>>(
                (const char *) w_up->data, (const char *) w_gate->data, wbytes, (const float *) src1->data, S, (float *) dst->data);
        } else {
            q8mf6_direct_m1_glu<0><<<grid, Q8MF_NT, 0, stream>>>(
                (const char *) w_up->data, (const char *) w_gate->data, wbytes, (const float *) src1->data, S, (float *) dst->data);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool    m32    = M > Q8MF_MAXM;
    const int64_t s1     = src1->nb[1] / sizeof(float);
    const int64_t dst_s1 = dst->nb[1] / sizeof(float);
    const int     n_ht   = (N / Q8MF_RT) * 2;
    const int     U      = n_ht * S;
    const int     ncu    = ggml_cuda_info().devices[ctx.device].nsm;
    const int     G      = std::max(1, std::min((cfg.wg > 0 ? cfg.wg : (m32 ? 3 : 4) * ncu), U));
    const size_t  abytes = (size_t) S * Q8MF_A1 * (m32 ? 2 : 1);
    ggml_cuda_pool_alloc<char> act(ctx.pool(), abytes);
    const int gy = std::min(m32 ? 2 * Q8MF_MAXM : Q8MF_MAXM, (M + 3) & ~3);
    const dim3 pgrid((nblk + 7) / 8, gy, 1);
    q8mf_pre_i8<<<pgrid, 256, 0, stream>>>((const float *) src1->data, s1, nblk, M, act.get(), nullptr, 0, nullptr, 0, 0);

    const size_t part_elems = (size_t) G * 2 * 2 * (m32 ? 2 : 1) * Q8MF_MAXM * 32;
    ggml_cuda_pool_alloc<float> part(ctx.pool(), part_elems);
    uint32_t * tickets = q8mf_get_tickets(ctx.device, (size_t) n_ht, stream);
    if (m32) {
        if (is_pc) {
            if (cfg.slc) {
                q8pc_mul_mat_det_glu_m32<2><<<G, Q8MF_NT, 0, stream>>>(
                    (const char *) w_up->data, wsc_up, (const char *) w_gate->data, wsc_gate,
                    wbytes, act.get(), (uint32_t) abytes, S, U, G, M, (float *) dst->data, dst_s1, part.get(), tickets);
            } else {
                q8pc_mul_mat_det_glu_m32<0><<<G, Q8MF_NT, 0, stream>>>(
                    (const char *) w_up->data, wsc_up, (const char *) w_gate->data, wsc_gate,
                    wbytes, act.get(), (uint32_t) abytes, S, U, G, M, (float *) dst->data, dst_s1, part.get(), tickets);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        static std::atomic<int64_t> n_calls_m32{0};
        if (n_calls_m32.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8_mf6: fused gate+up+SwiGLU M=%d Stream-K m32 kernel ran (call 1, N=%d, K=%lld, G=%d, GGML_HIP_Q8_MF6_GLU_M32=1)\n",
                M, N, (long long) w_up->ne[0], G);
        }
        if (cfg.slc) {
            q8mf6_mul_mat_det_glu_m32<2><<<G, Q8MF_NT, 0, stream>>>(
                (const char *) w_up->data, (const char *) w_gate->data, wbytes, act.get(), (uint32_t) abytes,
                S, U, G, M, (float *) dst->data, dst_s1, part.get(), tickets);
        } else {
            q8mf6_mul_mat_det_glu_m32<0><<<G, Q8MF_NT, 0, stream>>>(
                (const char *) w_up->data, (const char *) w_gate->data, wbytes, act.get(), (uint32_t) abytes,
                S, U, G, M, (float *) dst->data, dst_s1, part.get(), tickets);
        }
    } else {
        if (is_pc) {
            if (cfg.slc) {
                q8pc_mul_mat_det_glu<2><<<G, Q8MF_NT, 0, stream>>>(
                    (const char *) w_up->data, wsc_up, (const char *) w_gate->data, wsc_gate,
                    wbytes, act.get(), (uint32_t) abytes, S, U, G, M, (float *) dst->data, dst_s1, part.get(), tickets);
            } else {
                q8pc_mul_mat_det_glu<0><<<G, Q8MF_NT, 0, stream>>>(
                    (const char *) w_up->data, wsc_up, (const char *) w_gate->data, wsc_gate,
                    wbytes, act.get(), (uint32_t) abytes, S, U, G, M, (float *) dst->data, dst_s1, part.get(), tickets);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        static std::atomic<int64_t> n_calls_m16{0};
        if (n_calls_m16.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8_mf6: fused gate+up+SwiGLU M=%d Stream-K kernel ran (call 1, N=%d, K=%lld, G=%d, GGML_HIP_Q8_MF6_GLU_M16=1)\n",
                M, N, (long long) w_up->ne[0], G);
        }
        if (cfg.slc) {
            q8mf6_mul_mat_det_glu<2><<<G, Q8MF_NT, 0, stream>>>(
                (const char *) w_up->data, (const char *) w_gate->data, wbytes, act.get(), (uint32_t) abytes,
                S, U, G, M, (float *) dst->data, dst_s1, part.get(), tickets);
        } else {
            q8mf6_mul_mat_det_glu<0><<<G, Q8MF_NT, 0, stream>>>(
                (const char *) w_up->data, (const char *) w_gate->data, wbytes, act.get(), (uint32_t) abytes,
                S, U, G, M, (float *) dst->data, dst_s1, part.get(), tickets);
        }
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED(ctx); GGML_UNUSED(w_up); GGML_UNUSED(w_gate); GGML_UNUSED(src1); GGML_UNUSED(dst);
#endif
}
