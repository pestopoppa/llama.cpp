// V15-BIFOCAL-GPU-RESIDENT: 100% GPU-resident BIFOCAL v1/v2 anchor-residual engine (CUDA/HIP).
//
// Everything in the hot path (capture_q_async, update_cells_async, compute_step_async) is enqueued on the
// caller backend's stream without any host<->device synchronization:
//   - host-side index arrays are staged through a BF_STAGE_SLOTS-deep pinned ring; each slot carries an event
//     recorded after its last consumer, so a slot is only waited on when the ring wraps with work still in flight;
//   - the target stream publishes captured Q (and, transitively, the KV it wrote) with q_ready_event, the cell
//     table upload publishes cells_ready_event; compute_step_async makes its stream wait on both;
//   - device scratch that grows is never freed while possibly in flight (retired buffers are freed in destroy()).
//
// Numerics (see common/speculative-bifocal.cpp for the FP32 CPU reference):
//   - Hadamard un-rotation: the normalized Sylvester FWHT H is symmetric with H*H = I, so for rotated K/V
//       dot(q, H k) = dot(H q, k)          (near scores + select_slots scores rotate q once instead of every key)
//       sum_t w_t H v_t = H sum_t w_t v_t  (far V accumulates in the rotated basis, un-rotated once at the end)
//     Far-K projection needs the un-rotated K itself and runs the exact CPU butterfly in shared memory.
//   - softmax normalizers are accumulated in double; select_slots mass is accumulated per position in a fixed
//     (query, head) order in double (deterministic, no atomics) and rounded to FP32 once.
//   - top-k: exact 4 x 8-bit radix threshold on order-preserving uint32 keys, ties -> smaller position, emitted
//     directly in ascending position order by an ordered block scan (equivalent to select + sort).

#include "bifocal.cuh"

#include "common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#define BF_THREADS          256
#define BF_SCORE_HEADS      8
#define BF_SCORE_KEYS       64
#define BF_SCORE_QUERIES    4               // recent queries sharing one K read in select_slots scoring
#define BF_SCORE_SMEM_MAX   (32 * 1024)     // max bytes of staged queries per score block
#define BF_NEAR_SPLITS      32              // max split-K blocks per (kv head, head chunk) over the near window
#define BF_NEAR_MIN_KEYS    64              // min near keys per split
#define BF_MASS_SMEM_MAX    (32 * 1024)
#define BF_STAGE_SLOTS      64
#define BF_STAGE_INIT_BYTES (64 * 1024)
#define BF_MAX_HEAD_DIM     1024
#define BF_MAX_FAR_SLOTS    4096
#define BF_GEMV_SMEM_MAX    12288 // max res_out width (floats) staged in shared memory

static_assert(BF_THREADS % WARP_SIZE == 0, "BF_THREADS must be a multiple of WARP_SIZE");
static_assert((BF_THREADS & (BF_THREADS - 1)) == 0, "BF_THREADS must be a power of two");

// ---------------------------------------------------------------------------------------------------------------
// device helpers
// ---------------------------------------------------------------------------------------------------------------

struct bf_kv_dev {
    const char * k;
    const char * v;
    size_t       k_nb1;   // K row stride (bytes)
    size_t       v_nb1;   // V row stride (bytes), unused when v_trans
    int32_t      k_type;
    int32_t      v_type;
    int32_t      n_cells;
    int32_t      v_trans;
    int32_t      rot_k;   // FWHT block size or 0
    int32_t      rot_v;   // FWHT block size or 0
};

// element `idx` of a contiguous run of TYPE values (compile-time type; idx >= 0, QK = 32 -> shifts)
template <int TYPE>
static __device__ __forceinline__ float bf_load_elem_t(const char * __restrict__ base, const int64_t idx) {
    static_assert(QK8_0 == 32 && QK4_0 == 32, "shift constants assume 32-wide blocks");
    const uint64_t u = (uint64_t) idx;
    if constexpr (TYPE == GGML_TYPE_F32) {
        return ((const float *) base)[idx];
    } else if constexpr (TYPE == GGML_TYPE_F16) {
        return __half2float(((const half *) base)[idx]);
    } else if constexpr (TYPE == GGML_TYPE_BF16) {
        return __uint_as_float((uint32_t) ((const uint16_t *) base)[idx] << 16);
    } else if constexpr (TYPE == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) base + (u >> 5);
        const float d = b->d;
        return (float) b->qs[u & 31] * d;
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        const block_q4_0 * b = (const block_q4_0 *) base + (u >> 5);
        const int   j = (int) (u & 31);
        const int   q = j < 16 ? (b->qs[j] & 0xF) : (b->qs[j - 16] >> 4);
        const float d = b->d;
        return ((float) q - 8.0f) * d;
    } else {
        return 0.0f;
    }
}

// runtime-dispatch fallback
static __device__ __forceinline__ float bf_load_elem(const char * __restrict__ base, const int type, const int64_t idx) {
    switch (type) {
        case GGML_TYPE_F32:  return bf_load_elem_t<GGML_TYPE_F32>(base, idx);
        case GGML_TYPE_F16:  return bf_load_elem_t<GGML_TYPE_F16 >(base, idx);
        case GGML_TYPE_BF16: return bf_load_elem_t<GGML_TYPE_BF16>(base, idx);
        case GGML_TYPE_Q8_0: return bf_load_elem_t<GGML_TYPE_Q8_0>(base, idx);
        case GGML_TYPE_Q4_0: return bf_load_elem_t<GGML_TYPE_Q4_0>(base, idx);
        default:             return 0.0f;
    }
}

template <int KTYPE>
static __device__ __forceinline__ float bf_load_k_t(const bf_kv_dev & kv, const int cell, const int col) {
    if ((unsigned) cell >= (unsigned) kv.n_cells) {
        return 0.0f;
    }
    if constexpr (KTYPE < 0) {
        return bf_load_elem(kv.k + (size_t) cell * kv.k_nb1, kv.k_type, col);
    } else {
        return bf_load_elem_t<KTYPE>(kv.k + (size_t) cell * kv.k_nb1, col);
    }
}

static __device__ __forceinline__ float bf_load_k(const bf_kv_dev & kv, const int cell, const int col) {
    if ((unsigned) cell >= (unsigned) kv.n_cells) {
        return 0.0f;
    }
    return bf_load_elem(kv.k + (size_t) cell * kv.k_nb1, kv.k_type, col);
}

static __device__ __forceinline__ float bf_load_v(const bf_kv_dev & kv, const int cell, const int col) {
    if ((unsigned) cell >= (unsigned) kv.n_cells) {
        return 0.0f;
    }
    if (kv.v_trans) {
        return bf_load_elem(kv.v, kv.v_type, (int64_t) col * kv.n_cells + cell);
    }
    return bf_load_elem(kv.v + (size_t) cell * kv.v_nb1, kv.v_type, col);
}

// In-place normalized FWHT over consecutive blocks of `blk` floats of x[0..n) (n % blk == 0, blk power of 2).
// Exact CPU order: for (step = 1; step < blk; step *= 2) pairs (x, y) -> (x + y, x - y); then * 1/sqrt(blk).
// Must be called by every thread of the block, with x visible to all threads (caller syncs before).
static __device__ void bf_fwht_smem(float * x, const int n, const int blk) {
    for (int step = 1; step < blk; step <<= 1) {
        for (int p = threadIdx.x; p < n/2; p += blockDim.x) {
            const int   i = (p / step) * 2 * step + (p % step);
            const int   j = i + step;
            const float a = x[i];
            const float b = x[j];
            x[i] = a + b;
            x[j] = a - b;
        }
        __syncthreads();
    }
    const float s = 1.0f / sqrtf((float) blk);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        x[i] *= s;
    }
    __syncthreads();
}

// warp-size agnostic block reductions (blockDim.x == BF_THREADS), result broadcast to all threads
template <typename T>
static __device__ T bf_block_sum(T v, T * red) {
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = BF_THREADS/2; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] = red[tid] + red[tid + s];
        }
        __syncthreads();
    }
    const T r = red[0];
    __syncthreads();
    return r;
}

static __device__ float bf_block_max(float v, float * red) {
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = BF_THREADS/2; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] = fmaxf(red[tid], red[tid + s]);
        }
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}

// IEEE-754 order-preserving key (larger float -> larger key); -0 canonicalized to +0 so it ties with +0
static __device__ __forceinline__ uint32_t bf_key(const float x) {
    uint32_t b = __float_as_uint(x);
    if (b == 0x80000000u) {
        b = 0u;
    }
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

// ---------------------------------------------------------------------------------------------------------------
// kernels
// ---------------------------------------------------------------------------------------------------------------

// meta[3*i + {0,1,2}] = (src_row, seq_id, ring_slot)
static __global__ void bf_capture_q_kernel(
        const float * __restrict__ q, const int32_t * __restrict__ meta, float * __restrict__ ring,
        const int32_t q_ring_cap, const int32_t W) {
    const int32_t src  = meta[3*blockIdx.x + 0];
    const int32_t seq  = meta[3*blockIdx.x + 1];
    const int32_t slot = meta[3*blockIdx.x + 2];
    const float * s = q    + (size_t) src * W;
    float       * d = ring + ((size_t) seq * q_ring_cap + slot) * W;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        d[i] = s[i];
    }
}

// select_slots scores: grid (ceil(refresh / kpb), n_qchunks * n_kv * n_hchunks), one logical warp per key.
// A block holds NQ recent queries x up to BF_SCORE_HEADS q heads of one kv head in shared memory, so every K row
// is read once per (NQ queries, kv head). Per-(query, head) dot products keep the exact per-lane order + warp tree.
template <int NQ, int KTYPE>
static __global__ void bf_select_score_kernel(
        const float * __restrict__ q_ring_seq, const int32_t * __restrict__ recent, const int32_t * __restrict__ p2c,
        const bf_kv_dev kv, float * __restrict__ scores, const int64_t stride,
        const int count, const int refresh, const int n_q_heads, const int n_kv, const int group, const int hd,
        const int n_hchunks, const int kpb, const float scale) {
    extern __shared__ float bf_smem[];
    float * qs = bf_smem; // [NQ][ng][hd]

    const int y   = blockIdx.y;
    const int hc  = y % n_hchunks;
    const int kvh = (y / n_hchunks) % n_kv;
    const int a0  = (y / (n_hchunks * n_kv)) * NQ;
    const int nq  = min(NQ, count - a0);
    const int end_max = refresh - count + a0 + nq; // causal end (exclusive) of the last query of this chunk
    const int t0  = blockIdx.x * kpb;
    if (nq <= 0 || t0 >= end_max) {
        return; // uniform per block
    }
    const int t1 = min(t0 + kpb, end_max);
    const int h0 = kvh * group + hc * BF_SCORE_HEADS;
    const int ng = min(BF_SCORE_HEADS, group - hc * BF_SCORE_HEADS);
    const int W  = n_q_heads * hd;
    const int gh = ng * hd;

    for (int qa = 0; qa < nq; ++qa) {
        const float * q = q_ring_seq + (size_t) recent[a0 + qa] * W + (size_t) h0 * hd;
        for (int i = threadIdx.x; i < gh; i += blockDim.x) {
            qs[qa * gh + i] = q[i];
        }
    }
    __syncthreads();
    if (kv.rot_k) {
        bf_fwht_smem(qs, nq * gh, kv.rot_k); // dot(q, H k_rot) == dot(H q, k_rot)
    }

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int nw   = blockDim.x / WARP_SIZE;
    for (int t = t0 + warp; t < t1; t += nw) {
        const int cell = p2c[t];
        float acc[NQ][BF_SCORE_HEADS];
#pragma unroll
        for (int qa = 0; qa < NQ; ++qa) {
#pragma unroll
            for (int g = 0; g < BF_SCORE_HEADS; ++g) {
                acc[qa][g] = 0.0f;
            }
        }
        for (int e = lane; e < hd; e += WARP_SIZE) {
            const float kval = bf_load_k_t<KTYPE>(kv, cell, kvh * hd + e);
#pragma unroll
            for (int qa = 0; qa < NQ; ++qa) {
#pragma unroll
                for (int g = 0; g < BF_SCORE_HEADS; ++g) {
                    if (qa < nq && g < ng) {
                        acc[qa][g] += qs[(qa * ng + g) * hd + e] * kval;
                    }
                }
            }
        }
#pragma unroll
        for (int qa = 0; qa < NQ; ++qa) {
            const int  a  = a0 + qa;
            const bool ok = t < refresh - count + a + 1;
#pragma unroll
            for (int g = 0; g < BF_SCORE_HEADS; ++g) {
                if (qa < nq && g < ng) { // uniform
                    const float s = warp_reduce_sum<WARP_SIZE>(acc[qa][g]);
                    if (ok && lane == 0) {
                        scores[(size_t) (a * n_q_heads + h0 + g) * stride + t] = scale * s;
                    }
                }
            }
        }
    }
}

// per (query a, q head h): peak = max_t s[t], inv_sum = 1 / sum_t (double) expf(s[t] - peak) over t < causal end
// (float exp like the FP32 CPU reference, double accumulation)
static __global__ void bf_select_stats_kernel(
        const float * __restrict__ scores, const int64_t stride, const int count, const int refresh, const int n_q_heads,
        float * __restrict__ peak_out, double * __restrict__ inv_sum_out) {
    __shared__ float  redf[BF_THREADS];
    __shared__ double redd[BF_THREADS];
    const int ah  = blockIdx.x;
    const int a   = ah / n_q_heads;
    const int end = refresh - count + a + 1;
    const float * s = scores + (size_t) ah * stride;

    float m = -INFINITY;
    for (int t = threadIdx.x; t < end; t += blockDim.x) {
        m = fmaxf(m, s[t]);
    }
    m = bf_block_max(m, redf);

    double sum = 0.0;
    for (int t = threadIdx.x; t < end; t += blockDim.x) {
        sum += (double) expf(s[t] - m);
    }
    sum = bf_block_sum<double>(sum, redd);
    if (threadIdx.x == 0) {
        peak_out[ah]    = m;
        inv_sum_out[ah] = 1.0 / sum;
    }
}

// mass[t] = sum_{a, h : t < end_a} (double) expf(s[a,h,t] - peak[a,h]) * inv_sum[a,h], t < far_end;
// fixed order, no atomics. peak / inv_sum staged in dynamic shared memory when use_smem.
static __global__ void bf_select_mass_kernel(
        const float * __restrict__ scores, const int64_t stride, const float * __restrict__ peak,
        const double * __restrict__ inv_sum, const int count, const int refresh, const int n_q_heads, const int far_end,
        const int use_smem, float * __restrict__ mass) {
    extern __shared__ double bf_smem_d[];
    const int n_ah = count * n_q_heads;
    if (use_smem) {
        float * s_peak = (float *) (bf_smem_d + n_ah);
        for (int i = threadIdx.x; i < n_ah; i += blockDim.x) {
            bf_smem_d[i] = inv_sum[i];
            s_peak[i]    = peak[i];
        }
        __syncthreads();
    }
    const double * is = use_smem ? bf_smem_d : inv_sum;
    const float  * pk = use_smem ? (const float *) (bf_smem_d + n_ah) : peak;

    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= far_end) {
        return;
    }
    double m = 0.0;
    for (int a = 0; a < count; ++a) {
        const int end = refresh - count + a + 1;
        if (t >= end) {
            continue;
        }
        const float * sa = scores + (size_t) a * n_q_heads * stride + t;
        for (int h = 0; h < n_q_heads; ++h) {
            const int ah = a * n_q_heads + h;
            m += (double) expf(sa[(size_t) h * stride] - pk[ah]) * is[ah];
        }
    }
    mass[t] = (float) m;
}

// Exact top-k of mass[0..n) (larger wins, equal -> smaller position wins), emitted in ascending position order.
// 1 block of BF_THREADS threads.
static __global__ void bf_topk_kernel(
        const float * __restrict__ mass, const int n, const int k, const int32_t * __restrict__ p2c,
        int32_t * __restrict__ out_slots, int32_t * __restrict__ out_cells) {
    __shared__ unsigned int hist[256];
    __shared__ uint32_t     s_prefix;
    __shared__ uint32_t     s_mask;
    __shared__ int          s_krem;
    __shared__ int          s_gt[BF_THREADS];
    __shared__ int          s_tie[BF_THREADS];

    const int  tid      = threadIdx.x;
    const bool take_all = k >= n;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask   = 0u;
        s_krem   = k;
    }
    __syncthreads();

    if (!take_all) {
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            for (int i = tid; i < 256; i += blockDim.x) {
                hist[i] = 0u;
            }
            __syncthreads();
            const uint32_t prefix = s_prefix;
            const uint32_t mask   = s_mask;
            for (int t = tid; t < n; t += blockDim.x) {
                const uint32_t key = bf_key(mass[t]);
                if ((key & mask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0;
                for (int b = 255; b >= 0; --b) {
                    const int c = (int) hist[b];
                    if (cum + c >= s_krem) {
                        s_prefix |= (uint32_t) b << shift;
                        s_mask   |= 0xFFu << shift;
                        s_krem   -= cum;
                        break;
                    }
                    cum += c;
                }
            }
            __syncthreads();
        }
    }
    const uint32_t thr  = s_prefix; // key of the k-th largest element
    const int      krem = s_krem;   // how many elements equal to thr are taken (smallest positions first)

    // ordered emission: each thread owns a contiguous run of positions
    const int per = (n + BF_THREADS - 1) / BF_THREADS;
    const int lo  = min(tid * per, n);
    const int hi  = min(lo + per, n);
    int n_gt = 0;
    int n_tie = 0;
    for (int t = lo; t < hi; ++t) {
        if (take_all) {
            ++n_gt;
        } else {
            const uint32_t key = bf_key(mass[t]);
            n_gt  += key >  thr;
            n_tie += key == thr;
        }
    }
    s_gt[tid]  = n_gt;
    s_tie[tid] = n_tie;
    __syncthreads();
    if (tid == 0) {
        int cg = 0;
        int ct = 0;
        for (int i = 0; i < BF_THREADS; ++i) {
            const int g = s_gt[i];
            const int c = s_tie[i];
            s_gt[i]  = cg;
            s_tie[i] = ct;
            cg += g;
            ct += c;
        }
    }
    __syncthreads();
    int gt_before  = s_gt[tid];
    int tie_before = s_tie[tid];
    for (int t = lo; t < hi; ++t) {
        bool gt  = take_all;
        bool tie = false;
        if (!take_all) {
            const uint32_t key = bf_key(mass[t]);
            gt  = key >  thr;
            tie = key == thr;
        }
        if (gt || (tie && tie_before < krem)) {
            const int idx = gt_before + min(tie_before, krem);
            out_slots[idx] = t;
            out_cells[idx] = p2c[t];
        }
        gt_before  += gt;
        tie_before += tie;
    }
}

// Incremental far-K projection: grid (n_far, n_kv), reuse prev (pos, cell) projections, otherwise
// fk[slot, h, e] = sum_d K[cell, h, d] * k_adapter[(h * hd + d) * hd + e] (K un-rotated when attn_rot_k).
static __global__ void bf_far_k_project_kernel(
        const int32_t * __restrict__ slots, const int32_t * __restrict__ cells,
        const int32_t * __restrict__ prev_slots, const int32_t * __restrict__ prev_cells, const int prev_n,
        const float * __restrict__ prev_fk, float * __restrict__ fk,
        const bf_kv_dev kv, const float * __restrict__ k_adapter, const int n_kv, const int hd) {
    extern __shared__ float bf_smem[];
    float * ks = bf_smem; // [hd]
    __shared__ int s_found;

    const int slot = blockIdx.x;
    const int h    = blockIdx.y;
    const int pos  = slots[slot];
    const int cell = cells[slot];

    if (threadIdx.x == 0) {
        // prev_slots holds strictly ascending positions (bf_topk_kernel emission order): binary search
        int lo = 0;
        int hi = prev_n;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (prev_slots[mid] < pos) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        s_found = (lo < prev_n && prev_slots[lo] == pos && prev_cells[lo] == cell) ? lo : INT_MAX;
    }
    __syncthreads();
    const int found = s_found;

    float * dst = fk + ((size_t) slot * n_kv + h) * hd;
    if (found != INT_MAX) {
        const float * src = prev_fk + ((size_t) found * n_kv + h) * hd;
        for (int e = threadIdx.x; e < hd; e += blockDim.x) {
            dst[e] = src[e];
        }
        return; // uniform per block
    }

    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        ks[e] = bf_load_k(kv, cell, h * hd + e);
    }
    __syncthreads();
    if (kv.rot_k) {
        bf_fwht_smem(ks, hd, kv.rot_k);
    }
    const float * A = k_adapter + (size_t) h * hd * hd;
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        float acc = 0.0f;
        for (int d = 0; d < hd; ++d) {
            acc += ks[d] * A[(size_t) d * hd + e];
        }
        dst[e] = acc;
    }
}

// Near-window partial softmax statistics (split-K, GQA-shared K reads): grid (n_splits, n_kv * n_hchunks),
// BF_THREADS threads, dynamic smem qs[BF_SCORE_HEADS * hd] (rotated q when attn_rot_k).
// Block `split` scans near keys [split * kps, min((split + 1) * kps, n_near)) once for up to BF_SCORE_HEADS q heads
// and writes per (split, head) the running max m and sum l = sum exp(s - m) (m = -inf, l = 0 for empty splits).
static __global__ void bf_attend_near_split_kernel(
        const float * __restrict__ q_ring_seq, const int anchor_slot, const int32_t * __restrict__ p2c,
        const int near0, const int n_near, const int kps, const bf_kv_dev kv, const int n_q_heads, const int n_kv,
        const int group, const int hd, const int n_hchunks, const float scale,
        float * __restrict__ near_m, double * __restrict__ near_l) {
    extern __shared__ float bf_smem[];
    float * qs = bf_smem;

    constexpr int NW = BF_THREADS / WARP_SIZE;
    __shared__ float s_m[NW][BF_SCORE_HEADS];
    __shared__ float s_l[NW][BF_SCORE_HEADS];

    const int split = blockIdx.x;
    const int hc    = blockIdx.y % n_hchunks;
    const int kvh   = (blockIdx.y / n_hchunks) % n_kv;
    const int h0    = kvh * group + hc * BF_SCORE_HEADS;
    const int ng    = min(BF_SCORE_HEADS, group - hc * BF_SCORE_HEADS);
    const int W     = n_q_heads * hd;

    const float * q = q_ring_seq + (size_t) anchor_slot * W + (size_t) h0 * hd;
    for (int i = threadIdx.x; i < ng * hd; i += blockDim.x) {
        qs[i] = q[i];
    }
    __syncthreads();
    if (kv.rot_k) {
        bf_fwht_smem(qs, ng * hd, kv.rot_k); // near keys are stored rotated
    }

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int t0   = split * kps;
    const int t1   = min(t0 + kps, n_near);

    float m[BF_SCORE_HEADS];
    float l[BF_SCORE_HEADS];
#pragma unroll
    for (int g = 0; g < BF_SCORE_HEADS; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }
    for (int t = t0 + warp; t < t1; t += NW) {
        const int cell = p2c[near0 + t];
        float acc[BF_SCORE_HEADS];
#pragma unroll
        for (int g = 0; g < BF_SCORE_HEADS; ++g) {
            acc[g] = 0.0f;
        }
        for (int e = lane; e < hd; e += WARP_SIZE) {
            const float kval = bf_load_k(kv, cell, kvh * hd + e);
#pragma unroll
            for (int g = 0; g < BF_SCORE_HEADS; ++g) {
                if (g < ng) {
                    acc[g] += qs[g * hd + e] * kval;
                }
            }
        }
#pragma unroll
        for (int g = 0; g < BF_SCORE_HEADS; ++g) {
            if (g < ng) { // uniform
                const float s = scale * warp_reduce_sum<WARP_SIZE>(acc[g]);
                if (s > m[g]) {
                    l[g] = l[g] * expf(m[g] - s) + 1.0f;
                    m[g] = s;
                } else {
                    l[g] += expf(s - m[g]);
                }
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < BF_SCORE_HEADS; ++g) {
            s_m[warp][g] = m[g];
            s_l[warp][g] = l[g];
        }
    }
    __syncthreads();
    if ((int) threadIdx.x < ng) {
        const int g = threadIdx.x;
        float M = -INFINITY;
        for (int w = 0; w < NW; ++w) {
            M = fmaxf(M, s_m[w][g]);
        }
        double L = 0.0;
        for (int w = 0; w < NW; ++w) {
            if (s_l[w][g] > 0.0f) {
                L += (double) s_l[w][g] * exp((double) s_m[w][g] - (double) M);
            }
        }
        near_m[(size_t) split * n_q_heads + h0 + g] = M;
        near_l[(size_t) split * n_q_heads + h0 + g] = L;
    }
}

// far-V accumulation for row-major V: type switch and block index math hoisted out of the cell loop
template <int VT>
static __device__ __forceinline__ float bf_far_acc(
        const bf_kv_dev & kv, const float * __restrict__ ws, const int32_t * __restrict__ cs, const int n_far, const int col) {
    float acc = 0.0f;
    const unsigned ncell = (unsigned) kv.n_cells;
    const int blk = col >> 5, j = col & 31, bi = j & 15;
    const bool hi = j >= 16;
#pragma unroll 8
    for (int t = 0; t < n_far; ++t) {
        const int cell = cs[t];
        float v = 0.0f;
        if ((unsigned) cell < ncell) {
            const char * row = kv.v + (size_t) cell * kv.v_nb1;
            if constexpr (VT == GGML_TYPE_F32) {
                v = ((const float *) row)[col];
            } else if constexpr (VT == GGML_TYPE_F16) {
                v = __half2float(((const half *) row)[col]);
            } else if constexpr (VT == GGML_TYPE_BF16) {
                v = __uint_as_float((uint32_t) ((const uint16_t *) row)[col] << 16);
            } else if constexpr (VT == GGML_TYPE_Q8_0) {
                const block_q8_0 * b = (const block_q8_0 *) row + blk;
                v = (float) b->qs[j] * (float) b->d;
            } else {
                const block_q4_0 * b = (const block_q4_0 *) row + blk;
                const int q = hi ? (b->qs[bi] >> 4) : (b->qs[bi] & 0xF);
                v = ((float) q - 8.0f) * (float) b->d;
            }
        }
        acc += ws[t] * v;
    }
    return acc;
}

// Far keys + final joint softmax + far-only V accumulation: grid n_q_heads, BF_THREADS threads.
// Merges the n_splits near partials (m, l) with the far scores in double, then lse -> far weights.
// dynamic smem: q[hd] | o[hd] | w[n_far] | cells[n_far] (int)
static __global__ void bf_attend_far_kernel(
        const float * __restrict__ q_ring_seq, const int anchor_slot, const float * __restrict__ fk,
        const int32_t * __restrict__ far_cells, const int n_far, const float * __restrict__ near_m,
        const double * __restrict__ near_l, const int n_splits, const bf_kv_dev kv, const int n_q_heads,
        const int n_kv, const int group, const int hd, const float scale, float * __restrict__ o_out) {
    extern __shared__ float bf_smem[];
    float * qs = bf_smem;
    float * os = qs + hd;
    float * ws = os + hd;
    int   * cs = (int *) (ws + n_far);

    constexpr int NW = BF_THREADS / WARP_SIZE;
    __shared__ float  redf[BF_THREADS];
    __shared__ double redd[BF_THREADS];

    const int h   = blockIdx.x;
    const int kvh = h / group;
    const int W   = n_q_heads * hd;

    const float * q = q_ring_seq + (size_t) anchor_slot * W + (size_t) h * hd;
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        qs[e] = q[e];
    }
    for (int t = threadIdx.x; t < n_far; t += blockDim.x) {
        cs[t] = far_cells[t];
    }
    __syncthreads();

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    for (int t = warp; t < n_far; t += NW) {
        const float * k = fk + ((size_t) t * n_kv + kvh) * hd;
        float acc = 0.0f;
        for (int e = lane; e < hd; e += WARP_SIZE) {
            acc += qs[e] * k[e];
        }
        acc = warp_reduce_sum<WARP_SIZE>(acc);
        if (lane == 0) {
            ws[t] = scale * acc;
        }
    }
    __syncthreads();

    float mx = -INFINITY;
    for (int t = threadIdx.x; t < n_far; t += blockDim.x) {
        mx = fmaxf(mx, ws[t]);
    }
    for (int sp = threadIdx.x; sp < n_splits; sp += blockDim.x) {
        if (near_l[(size_t) sp * n_q_heads + h] > 0.0) {
            mx = fmaxf(mx, near_m[(size_t) sp * n_q_heads + h]);
        }
    }
    const float M = bf_block_max(mx, redf);

    double L = 0.0;
    for (int t = threadIdx.x; t < n_far; t += blockDim.x) {
        L += (double) expf(ws[t] - M);
    }
    for (int sp = threadIdx.x; sp < n_splits; sp += blockDim.x) {
        const double ls = near_l[(size_t) sp * n_q_heads + h];
        if (ls > 0.0) {
            L += ls * exp((double) near_m[(size_t) sp * n_q_heads + h] - (double) M);
        }
    }
    L = bf_block_sum<double>(L, redd);
    const double lse = (double) M + log(L);

    for (int t = threadIdx.x; t < n_far; t += blockDim.x) {
        ws[t] = (float) exp((double) ws[t] - lse);
    }
    __syncthreads();

    if (kv.v_trans) {
        // column-major V: one logical warp per output dim, lanes over (mostly contiguous) far cells
        for (int e = warp; e < hd; e += NW) {
            const int col = kvh * hd + e;
            float acc = 0.0f;
            for (int t = lane; t < n_far; t += WARP_SIZE) {
                acc += ws[t] * bf_load_v(kv, cs[t], col);
            }
            acc = warp_reduce_sum<WARP_SIZE>(acc);
            if (lane == 0) {
                os[e] = acc;
            }
        }
    } else {
        for (int e = threadIdx.x; e < hd; e += blockDim.x) {
            const int col = kvh * hd + e;
            float acc = 0.0f;
            switch (kv.v_type) {
                case GGML_TYPE_F16:  acc = bf_far_acc<GGML_TYPE_F16 >(kv, ws, cs, n_far, col); break;
                case GGML_TYPE_Q8_0: acc = bf_far_acc<GGML_TYPE_Q8_0>(kv, ws, cs, n_far, col); break;
                case GGML_TYPE_Q4_0: acc = bf_far_acc<GGML_TYPE_Q4_0>(kv, ws, cs, n_far, col); break;
                case GGML_TYPE_F32:  acc = bf_far_acc<GGML_TYPE_F32 >(kv, ws, cs, n_far, col); break;
                case GGML_TYPE_BF16: acc = bf_far_acc<GGML_TYPE_BF16>(kv, ws, cs, n_far, col); break;
                default: break;
            }
            os[e] = acc;
        }
    }
    __syncthreads();
    if (kv.rot_v) {
        bf_fwht_smem(os, hd, kv.rot_v); // sum_t w_t H v_t == H sum_t w_t v_t
    }
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        o_out[(size_t) h * hd + e] = os[e];
    }
}

static __device__ __forceinline__ float bf_bf16_lo(const uint32_t u) { return __uint_as_float(u << 16); }
static __device__ __forceinline__ float bf_bf16_hi(const uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

// raw[m] = dot(o[0..width), res_out[m, 0..width)): one logical warp per output channel.
// R is FP32, or raw BF16 bits when BF16W (same 4-element lane chunks -> identical summation order).
template <bool BF16W>
static __global__ void bf_res_out_gemv_kernel(
        const float * __restrict__ o, const void * __restrict__ Rv, const int width, const int hidden,
        const int use_smem, float * __restrict__ raw) {
    extern __shared__ float bf_smem[];
    if (use_smem) {
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            bf_smem[i] = o[i];
        }
        __syncthreads();
    }
    const float * x = use_smem ? bf_smem : o;

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int nw   = blockDim.x / WARP_SIZE;
    const int m    = blockIdx.x * nw + warp;
    if (m >= hidden) {
        return; // uniform per warp, no further block barriers
    }
    float acc = 0.0f;
    if constexpr (BF16W) {
        const uint16_t * r = (const uint16_t *) Rv + (size_t) m * width;
        if ((width & 3) == 0) {
            const uint2 * r4 = (const uint2 *) r;
            for (int i = lane; i < width/4; i += WARP_SIZE) {
                const uint2 v = r4[i];
                acc += x[4*i + 0] * bf_bf16_lo(v.x);
                acc += x[4*i + 1] * bf_bf16_hi(v.x);
                acc += x[4*i + 2] * bf_bf16_lo(v.y);
                acc += x[4*i + 3] * bf_bf16_hi(v.y);
            }
        } else {
            for (int i = lane; i < width; i += WARP_SIZE) {
                acc += x[i] * bf_bf16_lo((uint32_t) r[i]);
            }
        }
    } else {
        const float * r = (const float *) Rv + (size_t) m * width;
        if ((width & 3) == 0) {
            const float4 * r4 = (const float4 *) r;
            for (int i = lane; i < width/4; i += WARP_SIZE) {
                const float4 v = r4[i];
                acc += x[4*i + 0] * v.x;
                acc += x[4*i + 1] * v.y;
                acc += x[4*i + 2] * v.z;
                acc += x[4*i + 3] * v.w;
            }
        } else {
            for (int i = lane; i < width; i += WARP_SIZE) {
                acc += x[i] * r[i];
            }
        }
    }
    acc = warp_reduce_sum<WARP_SIZE>(acc);
    if (lane == 0) {
        raw[m] = acc;
    }
}

// grid block_len: row j of dst (v2: unit RMSNorm * tanh(alpha) * tanh(slot_gate[min(j, S-1)]); v1: raw)
static __global__ void bf_scatter_kernel(
        const float * __restrict__ raw, const int hidden, const int version, const float eps,
        const float * __restrict__ tanh_alpha, const float * __restrict__ tanh_slot, const int max_slots_gate,
        float * __restrict__ dst, const int64_t dst_stride, const int dst_off) {
    __shared__ float red[BF_THREADS];
    const int j = blockIdx.x;
    float * out = dst + (int64_t) (dst_off + j) * dst_stride;
    if (version == 2) {
        float ss = 0.0f;
        for (int m = threadIdx.x; m < hidden; m += blockDim.x) {
            ss += raw[m] * raw[m];
        }
        ss = bf_block_sum<float>(ss, red);
        const float inv_rms = 1.0f / sqrtf(ss / (float) hidden + eps);
        const float sg      = tanh_slot[min(j, max_slots_gate - 1)];
        for (int m = threadIdx.x; m < hidden; m += blockDim.x) {
            out[m] = raw[m] * inv_rms * tanh_alpha[m] * sg;
        }
    } else {
        for (int m = threadIdx.x; m < hidden; m += blockDim.x) {
            out[m] = raw[m];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// host state
// ---------------------------------------------------------------------------------------------------------------

namespace {

struct bf_stage_slot {
    void *      h       = nullptr; // pinned host
    void *      d       = nullptr; // device
    size_t      cap     = 0;
    cudaEvent_t ev      = nullptr;
    bool        pending = false;
};

struct bf_far_buf {
    int32_t * slots = nullptr; // [far_slots] ascending positions
    int32_t * cells = nullptr; // [far_slots]
    float   * fk    = nullptr; // [far_slots * n_kv * hd]
    int32_t   n     = 0;       // valid entries (host shadow)
};

struct bf_seq {
    int32_t * d_p2c     = nullptr;
    int32_t   cap_cells = 0;
    int32_t   len_cells = 0;

    bf_far_buf far[2];
    int        cur   = 0; // far[cur] is the active selection / projection
    int32_t    n_far = 0; // active far count (host shadow of the device selection)

    float  * d_o      = nullptr; // [width]
    float  * d_raw    = nullptr; // [hidden]
    float  * d_peak   = nullptr; // [q_ring_cap * n_q_heads]
    double * d_sum    = nullptr; // [q_ring_cap * n_q_heads] 1 / softmax normalizer
    float  * d_near_m = nullptr; // [BF_NEAR_SPLITS * n_q_heads]
    double * d_near_l = nullptr; // [BF_NEAR_SPLITS * n_q_heads]
    float  * d_scores = nullptr;
    size_t   scores_cap = 0;
    float  * d_mass   = nullptr;
    size_t   mass_cap = 0;
};

} // namespace

struct ggml_bifocal_gpu_state {
    ggml_bifocal_gpu_config cfg = {};
    int     device    = 0;
    int32_t n_q_heads = 0;
    int32_t width     = 0; // n_q_heads * head_dim

    float * d_k_adapter  = nullptr;
    void  * d_res_out    = nullptr; // [hidden * width] raw BF16 bits when res_out_bf16, else FP32
    bool    res_out_bf16 = false;
    float * d_tanh_alpha = nullptr;
    float * d_tanh_slot  = nullptr;
    float * d_q_ring     = nullptr; // [n_seq_max][q_ring_cap][width]

    std::vector<bf_seq> seqs;

    bf_stage_slot stage[BF_STAGE_SLOTS];
    int           stage_next = 0;

    cudaEvent_t q_ready_event     = nullptr;
    cudaEvent_t cells_ready_event = nullptr;

    std::vector<void *> retired; // grown-out device buffers, freed in destroy()
    std::mutex          mtx;
};

template <typename T>
static bool bf_malloc(T ** p, size_t n_elems) {
    *p = nullptr;
    if (n_elems == 0) {
        return true;
    }
    void * q = nullptr;
    if (cudaMalloc(&q, n_elems * sizeof(T)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    *p = (T *) q;
    return true;
}

// geometric growth of a scratch buffer whose old contents need not be kept
template <typename T>
static bool bf_grow_scratch(ggml_bifocal_gpu_state * st, T ** p, size_t * cap, size_t need) {
    if (need <= *cap && *p) {
        return true;
    }
    const size_t nc = std::max(need, std::max<size_t>(*cap * 2, 1024));
    T * np = nullptr;
    if (!bf_malloc(&np, nc)) {
        return false;
    }
    if (*p) {
        st->retired.push_back(*p);
    }
    *p   = np;
    *cap = nc;
    return true;
}

static bf_stage_slot * bf_stage_acquire(ggml_bifocal_gpu_state * st, size_t bytes) {
    bf_stage_slot & s = st->stage[st->stage_next];
    st->stage_next = (st->stage_next + 1) % BF_STAGE_SLOTS;
    if (s.pending) {
        // only blocks when BF_STAGE_SLOTS staged uploads are still in flight
        CUDA_CHECK(cudaEventSynchronize(s.ev));
        s.pending = false;
    }
    if (bytes > s.cap || !s.h || !s.d) {
        const size_t nc = std::max(bytes, std::max<size_t>(s.cap * 2, BF_STAGE_INIT_BYTES));
        void * nh = nullptr;
        void * nd = nullptr;
        if (cudaMallocHost(&nh, nc) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cudaMalloc(&nd, nc) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(nh);
            return nullptr;
        }
        if (s.h) {
            (void) cudaFreeHost(s.h); // its last use completed (event synchronized above)
        }
        if (s.d) {
            st->retired.push_back(s.d);
        }
        s.h   = nh;
        s.d   = nd;
        s.cap = nc;
    }
    return &s;
}

static void bf_stage_release(bf_stage_slot * s, cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(s->ev, stream));
    s->pending = true;
}

static ggml_backend_cuda_context * bf_ctx(ggml_bifocal_gpu_state * st, ggml_backend_t backend) {
    if (!st || !backend || !ggml_backend_is_cuda(backend)) {
        return nullptr;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (ctx->device != st->device) {
        return nullptr;
    }
    ggml_cuda_set_device(ctx->device);
    return ctx;
}

static bool bf_is_pow2(int32_t x) {
    return x > 0 && (x & (x - 1)) == 0;
}

static void bf_free_all(ggml_bifocal_gpu_state * st) {
    auto f = [](void * p) { if (p) { (void) cudaFree(p); } };
    f(st->d_k_adapter);
    f(st->d_res_out);
    f(st->d_tanh_alpha);
    f(st->d_tanh_slot);
    f(st->d_q_ring);
    for (bf_seq & s : st->seqs) {
        f(s.d_p2c);
        for (bf_far_buf & b : s.far) {
            f(b.slots);
            f(b.cells);
            f(b.fk);
        }
        f(s.d_o);
        f(s.d_raw);
        f(s.d_peak);
        f(s.d_sum);
        f(s.d_near_m);
        f(s.d_near_l);
        f(s.d_scores);
        f(s.d_mass);
    }
    for (void * p : st->retired) {
        f(p);
    }
    st->retired.clear();
    for (bf_stage_slot & s : st->stage) {
        if (s.h) {
            (void) cudaFreeHost(s.h);
        }
        f(s.d);
        if (s.ev) {
            (void) cudaEventDestroy(s.ev);
        }
        s = bf_stage_slot();
    }
    if (st->q_ready_event) {
        (void) cudaEventDestroy(st->q_ready_event);
    }
    if (st->cells_ready_event) {
        (void) cudaEventDestroy(st->cells_ready_event);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// ops
// ---------------------------------------------------------------------------------------------------------------

static void bf_destroy(ggml_bifocal_gpu_state * st) {
    if (!st) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(st->mtx);
        ggml_cuda_set_device(st->device);
        (void) cudaDeviceSynchronize(); // nothing in flight may still reference state buffers
        bf_free_all(st);
    }
    delete st;
}

static ggml_bifocal_gpu_state * bf_create(ggml_backend_t backend, const ggml_bifocal_gpu_config * cfg) {
    if (!backend || !cfg || !ggml_backend_is_cuda(backend)) {
        return nullptr;
    }
    const ggml_bifocal_gpu_config & c = *cfg;
    if ((c.version != 1 && c.version != 2) || c.near_window < 0 || c.far_slots < 0 || c.far_slots > BF_MAX_FAR_SLOTS ||
            c.refresh_stride < 0 || c.n_kv_heads <= 0 || c.group <= 0 || c.head_dim <= 0 || c.head_dim > BF_MAX_HEAD_DIM ||
            (c.head_dim & 1) || c.hidden <= 0 || c.n_seq_max <= 0 || c.q_ring_cap <= 0 || !c.k_adapter || !c.res_out) {
        return nullptr;
    }
    if (c.version == 2 && (c.max_slots_gate <= 0 || !c.alpha_gate || !c.slot_gate)) {
        return nullptr;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_bifocal_gpu_state * st = new ggml_bifocal_gpu_state();
    st->cfg            = c;
    st->cfg.k_adapter  = nullptr;
    st->cfg.res_out    = nullptr;
    st->cfg.alpha_gate = nullptr;
    st->cfg.slot_gate  = nullptr;
    st->device         = ctx->device;
    st->n_q_heads      = c.n_kv_heads * c.group;
    st->width          = st->n_q_heads * c.head_dim;
    ggml_cuda_set_device(st->device);

    const size_t hd      = (size_t) c.head_dim;
    const size_t n_adapt = (size_t) c.n_kv_heads * hd * hd;
    const size_t n_res   = (size_t) c.hidden * st->width;
    const size_t n_fk    = (size_t) c.far_slots * c.n_kv_heads * hd;
    const size_t n_stats = (size_t) c.q_ring_cap * st->n_q_heads;

    // res_out loaded from a BF16 GGUF tensor is exactly BF16-representable: keep it as raw BF16 bits on device
    // (half the VRAM and GEMV bytes, bit-exact). Any other FP32 res_out keeps the FP32 path.
    std::vector<uint16_t> res_bf16;
    {
        bool exact = true;
        for (size_t i = 0; i < n_res && exact; ++i) {
            uint32_t u;
            memcpy(&u, c.res_out + i, sizeof(u));
            exact = (u & 0xFFFFu) == 0;
        }
        if (exact) {
            res_bf16.resize(n_res);
            for (size_t i = 0; i < n_res; ++i) {
                uint32_t u;
                memcpy(&u, c.res_out + i, sizeof(u));
                res_bf16[i] = (uint16_t) (u >> 16);
            }
        }
    }
    st->res_out_bf16 = !res_bf16.empty();
    const size_t res_bytes = n_res * (st->res_out_bf16 ? sizeof(uint16_t) : sizeof(float));

    bool ok = bf_malloc(&st->d_k_adapter, n_adapt) && bf_malloc((char **) &st->d_res_out, res_bytes) &&
              bf_malloc(&st->d_q_ring, (size_t) c.n_seq_max * c.q_ring_cap * st->width);
    if (ok && c.version == 2) {
        ok = bf_malloc(&st->d_tanh_alpha, (size_t) c.hidden) && bf_malloc(&st->d_tanh_slot, (size_t) c.max_slots_gate);
    }
    st->seqs.resize(c.n_seq_max);
    for (bf_seq & s : st->seqs) {
        if (!ok) {
            break;
        }
        for (bf_far_buf & b : s.far) {
            ok = ok && bf_malloc(&b.slots, (size_t) c.far_slots) && bf_malloc(&b.cells, (size_t) c.far_slots) &&
                 bf_malloc(&b.fk, n_fk);
        }
        ok = ok && bf_malloc(&s.d_o, (size_t) st->width) && bf_malloc(&s.d_raw, (size_t) c.hidden) &&
             bf_malloc(&s.d_peak, n_stats) && bf_malloc(&s.d_sum, n_stats) &&
             bf_malloc(&s.d_near_m, (size_t) BF_NEAR_SPLITS * st->n_q_heads) &&
             bf_malloc(&s.d_near_l, (size_t) BF_NEAR_SPLITS * st->n_q_heads);
    }
    for (bf_stage_slot & s : st->stage) {
        ok = ok && cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaEventCreateWithFlags(&st->q_ready_event,     cudaEventDisableTiming) == cudaSuccess;
    ok = ok && cudaEventCreateWithFlags(&st->cells_ready_event, cudaEventDisableTiming) == cudaSuccess;

    if (ok) {
        ok = cudaMemcpy(st->d_k_adapter, c.k_adapter, n_adapt * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(st->d_res_out, st->res_out_bf16 ? (const void *) res_bf16.data() : (const void *) c.res_out,
                        res_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok && c.version == 2) {
        // tanh gates are constant: precompute once on the host (std::tanh, same as the FP32 CPU reference)
        std::vector<float> ta(c.hidden), ts(c.max_slots_gate);
        for (int32_t m = 0; m < c.hidden; ++m) {
            ta[m] = std::tanh(c.alpha_gate[m]);
        }
        for (int32_t j = 0; j < c.max_slots_gate; ++j) {
            ts[j] = std::tanh(c.slot_gate[j]);
        }
        ok = cudaMemcpy(st->d_tanh_alpha, ta.data(), ta.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(st->d_tanh_slot,  ts.data(), ts.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        // give both events a completed record so early waits are trivially satisfied on every runtime
        cudaStream_t stream = ctx->stream();
        ok = cudaEventRecord(st->q_ready_event, stream) == cudaSuccess &&
             cudaEventRecord(st->cells_ready_event, stream) == cudaSuccess &&
             cudaStreamSynchronize(stream) == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        bf_free_all(st);
        delete st;
        return nullptr;
    }
    return st;
}

static void bf_reset_seq(ggml_bifocal_gpu_state * st, int32_t seq_id) {
    if (!st || seq_id < 0 || seq_id >= st->cfg.n_seq_max) {
        return;
    }
    std::lock_guard<std::mutex> lock(st->mtx);
    bf_seq & s = st->seqs[seq_id];
    // host shadows only: every later launch is parameterized by them, in-flight work is unaffected
    s.len_cells = 0;
    s.far[0].n  = 0;
    s.far[1].n  = 0;
    s.cur       = 0;
    s.n_far     = 0;
}

static bool bf_capture_q_async(
        ggml_bifocal_gpu_state * st, ggml_backend_t backend, const ggml_tensor * q_tensor,
        const int32_t * src_rows, const int32_t * seq_ids, const int32_t * ring_slots, int32_t n_entries) {
    if (!st || n_entries < 0) {
        return false;
    }
    if (n_entries == 0) {
        return true;
    }
    if (!q_tensor || !q_tensor->data || !src_rows || !seq_ids || !ring_slots) {
        return false;
    }
    std::lock_guard<std::mutex> lock(st->mtx);
    ggml_backend_cuda_context * ctx = bf_ctx(st, backend);
    if (!ctx || q_tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(q_tensor)) {
        return false;
    }
    const int64_t W   = st->width;
    const int64_t nel = ggml_nelements(q_tensor);
    if (nel % W != 0) {
        return false;
    }
    const int64_t n_rows = nel / W;
    for (int32_t i = 0; i < n_entries; ++i) {
        if (src_rows[i] < 0 || src_rows[i] >= n_rows || seq_ids[i] < 0 || seq_ids[i] >= st->cfg.n_seq_max ||
                ring_slots[i] < 0 || ring_slots[i] >= st->cfg.q_ring_cap) {
            return false;
        }
    }
    cudaStream_t stream = ctx->stream();

    bf_stage_slot * s = bf_stage_acquire(st, (size_t) n_entries * 3 * sizeof(int32_t));
    if (!s) {
        return false;
    }
    int32_t * h = (int32_t *) s->h;
    for (int32_t i = 0; i < n_entries; ++i) {
        h[3*i + 0] = src_rows[i];
        h[3*i + 1] = seq_ids[i];
        h[3*i + 2] = ring_slots[i];
    }
    CUDA_CHECK(cudaMemcpyAsync(s->d, s->h, (size_t) n_entries * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    bf_capture_q_kernel<<<n_entries, BF_THREADS, 0, stream>>>(
        (const float *) q_tensor->data, (const int32_t *) s->d, st->d_q_ring, st->cfg.q_ring_cap, (int32_t) W);
    CUDA_CHECK(cudaGetLastError());
    bf_stage_release(s, stream);
    CUDA_CHECK(cudaEventRecord(st->q_ready_event, stream));
    return true;
}

static bool bf_update_cells_async(
        ggml_bifocal_gpu_state * st, ggml_backend_t backend, int32_t seq_id, const int32_t * host_cells,
        int32_t dirty_start, int32_t length) {
    if (!st || seq_id < 0 || seq_id >= st->cfg.n_seq_max || dirty_start < 0 || length < dirty_start) {
        return false;
    }
    if (length > dirty_start && !host_cells) {
        return false;
    }
    std::lock_guard<std::mutex> lock(st->mtx);
    ggml_backend_cuda_context * ctx = bf_ctx(st, backend);
    if (!ctx) {
        return false;
    }
    bf_seq & s = st->seqs[seq_id];
    if (dirty_start > s.len_cells) {
        return false; // would leave a hole of never-uploaded entries
    }
    cudaStream_t stream = ctx->stream();

    if (length > s.cap_cells) {
        const int64_t nc64 = std::max<int64_t>(length, std::max<int64_t>((int64_t) s.cap_cells * 2, 4096));
        const int32_t nc   = (int32_t) std::min<int64_t>(nc64, INT32_MAX);
        int32_t * np = nullptr;
        if (!bf_malloc(&np, (size_t) nc)) {
            return false;
        }
        if (s.d_p2c && dirty_start > 0) {
            CUDA_CHECK(cudaMemcpyAsync(np, s.d_p2c, (size_t) dirty_start * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        }
        if (s.d_p2c) {
            st->retired.push_back(s.d_p2c); // may still be read by work enqueued on another stream
        }
        s.d_p2c     = np;
        s.cap_cells = nc;
    }
    const int32_t n = length - dirty_start;
    if (n > 0) {
        bf_stage_slot * sl = bf_stage_acquire(st, (size_t) n * sizeof(int32_t));
        if (!sl) {
            return false;
        }
        memcpy(sl->h, host_cells + dirty_start, (size_t) n * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(s.d_p2c + dirty_start, sl->h, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        bf_stage_release(sl, stream);
    }
    s.len_cells = length;
    CUDA_CHECK(cudaEventRecord(st->cells_ready_event, stream));
    return true;
}

static bool bf_kv_type_ok(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0;
}

static bool bf_kv_type_quant(ggml_type t) {
    return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0;
}

static bool bf_make_kv(const ggml_bifocal_gpu_state * st, const ggml_bifocal_kv_view * kv, bf_kv_dev * out) {
    if (!kv || !kv->k_tensor || !kv->v_tensor || !kv->k_tensor->data || !kv->v_tensor->data || kv->n_cells <= 0) {
        return false;
    }
    const ggml_tensor * k  = kv->k_tensor;
    const ggml_tensor * v  = kv->v_tensor;
    const int64_t       hd = st->cfg.head_dim;
    const int64_t       kw = (int64_t) st->cfg.n_kv_heads * hd;
    if (!bf_kv_type_ok(k->type) || !bf_kv_type_ok(v->type)) {
        return false;
    }
    if ((bf_kv_type_quant(k->type) || bf_kv_type_quant(v->type)) && hd % QK8_0 != 0) {
        return false; // QK8_0 == QK4_0 == 32: heads must start on a block boundary
    }
    // last read of row-major data ends at (n_cells - 1) * nb1 + row_size(kw)
    if (k->ne[0] < kw || (size_t) (kv->n_cells - 1) * k->nb[1] + ggml_row_size(k->type, kw) > ggml_nbytes(k)) {
        return false;
    }
    if (kv->v_trans) {
        if (bf_kv_type_quant(v->type) ||
                (size_t) kw * (size_t) kv->n_cells * ggml_type_size(v->type) > ggml_nbytes(v)) {
            return false;
        }
    } else if (v->ne[0] < kw || (size_t) (kv->n_cells - 1) * v->nb[1] + ggml_row_size(v->type, kw) > ggml_nbytes(v)) {
        return false;
    }
    if (kv->attn_rot_k && (!bf_is_pow2(kv->rot_block_k) || kv->rot_block_k < 2 || hd % kv->rot_block_k != 0)) {
        return false;
    }
    if (kv->attn_rot_v && (!bf_is_pow2(kv->rot_block_v) || kv->rot_block_v < 2 || hd % kv->rot_block_v != 0)) {
        return false;
    }
    out->k       = (const char *) k->data;
    out->v       = (const char *) v->data;
    out->k_nb1   = k->nb[1];
    out->v_nb1   = v->nb[1];
    out->k_type  = (int32_t) k->type;
    out->v_type  = (int32_t) v->type;
    out->n_cells = kv->n_cells;
    out->v_trans = kv->v_trans ? 1 : 0;
    out->rot_k   = kv->attn_rot_k ? kv->rot_block_k : 0;
    out->rot_v   = kv->attn_rot_v ? kv->rot_block_v : 0;
    return true;
}

static bool bf_compute_step_async(
        ggml_bifocal_gpu_state * st, ggml_backend_t backend, int32_t seq_id, const ggml_bifocal_kv_view * kv,
        bool zero_only, bool do_refresh, int32_t length, int32_t refresh, const int32_t * recent_q_slots,
        int32_t recent_count, int32_t anchor_q_slot, ggml_tensor * dst_res, int32_t dst_token_offset, int32_t block_len) {
    if (!st || !dst_res || !dst_res->data || seq_id < 0 || seq_id >= st->cfg.n_seq_max || dst_res->type != GGML_TYPE_F32 ||
            dst_token_offset < 0 || block_len < 0) {
        return false;
    }
    if (block_len == 0) {
        return true;
    }
    std::lock_guard<std::mutex> lock(st->mtx);
    ggml_backend_cuda_context * ctx = bf_ctx(st, backend);
    if (!ctx) {
        return false;
    }
    const ggml_bifocal_gpu_config & c = st->cfg;
    const int32_t hidden = c.hidden;
    const int32_t hd     = c.head_dim;
    const int32_t H      = st->n_q_heads;

    // destination rows
    int64_t dst_stride;
    if (dst_res->ne[0] == hidden) {
        if (dst_res->nb[0] != sizeof(float) || dst_res->nb[1] % sizeof(float) != 0) {
            return false;
        }
        dst_stride = (int64_t) (dst_res->nb[1] / sizeof(float));
    } else if (ggml_is_contiguous(dst_res)) {
        dst_stride = hidden;
    } else {
        return false;
    }
    const int64_t last_end = ((int64_t) dst_token_offset + block_len - 1) * dst_stride + hidden;
    if ((size_t) last_end * sizeof(float) > ggml_nbytes(dst_res)) {
        return false;
    }
    float * dst = (float *) dst_res->data;

    cudaStream_t stream = ctx->stream();
    auto zero_rows = [&]() {
        if (dst_stride == hidden) {
            CUDA_CHECK(cudaMemsetAsync(dst + (int64_t) dst_token_offset * hidden, 0,
                                       (size_t) block_len * hidden * sizeof(float), stream));
        } else {
            for (int32_t j = 0; j < block_len; ++j) {
                CUDA_CHECK(cudaMemsetAsync(dst + (int64_t) (dst_token_offset + j) * dst_stride, 0,
                                           (size_t) hidden * sizeof(float), stream));
            }
        }
    };
    if (zero_only) {
        zero_rows();
        return true;
    }

    bf_seq & s = st->seqs[seq_id];
    bf_kv_dev kd = {};
    if (!bf_make_kv(st, kv, &kd)) {
        return false;
    }
    if (length < 0 || length > s.len_cells) {
        return false;
    }

    // order after the target stream's Q capture / KV writes and the cell-table upload (no host stall)
    CUDA_CHECK(cudaStreamWaitEvent(stream, st->q_ready_event, 0));
    CUDA_CHECK(cudaStreamWaitEvent(stream, st->cells_ready_event, 0));

    if (do_refresh) {
        const int32_t count   = std::min(recent_count, refresh);
        const int32_t far_end = refresh - c.near_window;
        int32_t nf_new = 0;
        if (far_end > 0 && c.far_slots > 0 && count > 0) {
            nf_new = std::min(far_end, c.far_slots);
        }
        if (nf_new > 0) {
            if (!recent_q_slots || refresh > s.len_cells || count > c.q_ring_cap) {
                return false;
            }
            const int32_t * recent = recent_q_slots + (recent_count - count); // most recent `count` queries
            for (int32_t a = 0; a < count; ++a) {
                if (recent[a] < 0 || recent[a] >= c.q_ring_cap) {
                    return false;
                }
            }
            const int64_t stride = refresh;
            if (!bf_grow_scratch(st, &s.d_scores, &s.scores_cap, (size_t) count * H * stride) ||
                    !bf_grow_scratch(st, &s.d_mass, &s.mass_cap, (size_t) far_end)) {
                return false;
            }
            bf_stage_slot * sl = bf_stage_acquire(st, (size_t) count * sizeof(int32_t));
            if (!sl) {
                return false;
            }
            memcpy(sl->h, recent, (size_t) count * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(sl->d, sl->h, (size_t) count * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

            const float * q_ring_seq = st->d_q_ring + (size_t) seq_id * c.q_ring_cap * st->width;
            const int     n_hchunks  = (c.group + BF_SCORE_HEADS - 1) / BF_SCORE_HEADS;
            const int     ng_max     = std::min(c.group, BF_SCORE_HEADS);
            int nq = 1;
            while (nq < BF_SCORE_QUERIES && nq < count &&
                    (size_t) 2 * nq * ng_max * hd * sizeof(float) <= BF_SCORE_SMEM_MAX) {
                nq *= 2;
            }
            const int    kpb       = nq > 1 ? BF_SCORE_KEYS / 2 : BF_SCORE_KEYS;
            const int    n_qchunks = (count + nq - 1) / nq;
            const dim3   sgrid((refresh + kpb - 1) / kpb, n_qchunks * c.n_kv_heads * n_hchunks);
            const size_t ssmem     = (size_t) nq * ng_max * hd * sizeof(float);
            auto launch_score = [&](auto kernel) {
                kernel<<<sgrid, BF_THREADS, ssmem, stream>>>(
                    q_ring_seq, (const int32_t *) sl->d, s.d_p2c, kd, s.d_scores, stride,
                    count, refresh, H, c.n_kv_heads, c.group, hd, n_hchunks, kpb, c.attention_scale);
            };
#define BF_LAUNCH_SCORE(KT) \
            switch (nq) { \
                case 4:  launch_score(bf_select_score_kernel<4, KT>); break; \
                case 2:  launch_score(bf_select_score_kernel<2, KT>); break; \
                default: launch_score(bf_select_score_kernel<1, KT>); break; \
            }
            switch (kd.k_type) {
                case GGML_TYPE_F16:  BF_LAUNCH_SCORE(GGML_TYPE_F16)  break;
                case GGML_TYPE_Q8_0: BF_LAUNCH_SCORE(GGML_TYPE_Q8_0) break;
                case GGML_TYPE_Q4_0: BF_LAUNCH_SCORE(GGML_TYPE_Q4_0) break;
                case GGML_TYPE_F32:  BF_LAUNCH_SCORE(GGML_TYPE_F32)  break;
                default:             BF_LAUNCH_SCORE(-1)             break;
            }
#undef BF_LAUNCH_SCORE
            CUDA_CHECK(cudaGetLastError());
            bf_stage_release(sl, stream);

            bf_select_stats_kernel<<<count * H, BF_THREADS, 0, stream>>>(
                s.d_scores, stride, count, refresh, H, s.d_peak, s.d_sum);
            CUDA_CHECK(cudaGetLastError());

            const size_t msmem    = (size_t) count * H * (sizeof(double) + sizeof(float));
            const int    mass_smem = msmem <= BF_MASS_SMEM_MAX ? 1 : 0;
            bf_select_mass_kernel<<<(far_end + BF_THREADS - 1) / BF_THREADS, BF_THREADS, mass_smem ? msmem : 0, stream>>>(
                s.d_scores, stride, s.d_peak, s.d_sum, count, refresh, H, far_end, mass_smem, s.d_mass);
            CUDA_CHECK(cudaGetLastError());

            bf_far_buf & nb = s.far[1 - s.cur];
            const bf_far_buf & pb = s.far[s.cur];
            bf_topk_kernel<<<1, BF_THREADS, 0, stream>>>(s.d_mass, far_end, nf_new, s.d_p2c, nb.slots, nb.cells);
            CUDA_CHECK(cudaGetLastError());

            bf_far_k_project_kernel<<<dim3(nf_new, c.n_kv_heads), BF_THREADS, hd * sizeof(float), stream>>>(
                nb.slots, nb.cells, pb.slots, pb.cells, pb.n, pb.fk, nb.fk, kd, st->d_k_adapter, c.n_kv_heads, hd);
            CUDA_CHECK(cudaGetLastError());

            nb.n  = nf_new;
            s.cur = 1 - s.cur; // pointer swap: the new projection becomes the reuse source of the next refresh
        }
        s.n_far = nf_new;
    }

    if (s.n_far <= 0) {
        zero_rows();
        return true;
    }
    if (anchor_q_slot < 0 || anchor_q_slot >= c.q_ring_cap) {
        return false;
    }
    const int32_t      n_near = std::min(c.near_window, length);
    const bf_far_buf & fb     = s.far[s.cur];
    const float * q_ring_seq  = st->d_q_ring + (size_t) seq_id * c.q_ring_cap * st->width;

    const int n_hchunks = (c.group + BF_SCORE_HEADS - 1) / BF_SCORE_HEADS;
    int n_splits = 0;
    int kps      = 0;
    if (n_near > 0) {
        n_splits = std::min(BF_NEAR_SPLITS, (n_near + BF_NEAR_MIN_KEYS - 1) / BF_NEAR_MIN_KEYS);
        kps      = (n_near + n_splits - 1) / n_splits;
        n_splits = (n_near + kps - 1) / kps; // no empty trailing split
        bf_attend_near_split_kernel<<<dim3(n_splits, c.n_kv_heads * n_hchunks), BF_THREADS,
                                      (size_t) std::min(c.group, BF_SCORE_HEADS) * hd * sizeof(float), stream>>>(
            q_ring_seq, anchor_q_slot, s.d_p2c, length - n_near, n_near, kps, kd, H, c.n_kv_heads, c.group, hd,
            n_hchunks, c.attention_scale, s.d_near_m, s.d_near_l);
        CUDA_CHECK(cudaGetLastError());
    }
    const size_t att_smem = (size_t) 2 * hd * sizeof(float) + (size_t) s.n_far * (sizeof(float) + sizeof(int32_t));
    bf_attend_far_kernel<<<H, BF_THREADS, att_smem, stream>>>(
        q_ring_seq, anchor_q_slot, fb.fk, fb.cells, s.n_far, s.d_near_m, s.d_near_l, n_splits, kd,
        H, c.n_kv_heads, c.group, hd, c.attention_scale, s.d_o);
    CUDA_CHECK(cudaGetLastError());

    const int rows_per_block = BF_THREADS / WARP_SIZE;
    const int use_smem       = st->width <= BF_GEMV_SMEM_MAX ? 1 : 0;
    const dim3   ggrid((hidden + rows_per_block - 1) / rows_per_block);
    const size_t gsmem = use_smem ? (size_t) st->width * sizeof(float) : 0;
    if (st->res_out_bf16) {
        bf_res_out_gemv_kernel<true><<<ggrid, BF_THREADS, gsmem, stream>>>(
            s.d_o, st->d_res_out, st->width, hidden, use_smem, s.d_raw);
    } else {
        bf_res_out_gemv_kernel<false><<<ggrid, BF_THREADS, gsmem, stream>>>(
            s.d_o, st->d_res_out, st->width, hidden, use_smem, s.d_raw);
    }
    CUDA_CHECK(cudaGetLastError());

    bf_scatter_kernel<<<block_len, BF_THREADS, 0, stream>>>(
        s.d_raw, hidden, c.version, c.res_norm_eps, st->d_tanh_alpha, st->d_tanh_slot, c.max_slots_gate,
        dst, dst_stride, dst_token_offset);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static int32_t bf_debug_get_slots(
        ggml_bifocal_gpu_state * st, ggml_backend_t backend, int32_t seq_id, int32_t * out_slots, int32_t capacity) {
    if (!st || seq_id < 0 || seq_id >= st->cfg.n_seq_max) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(st->mtx);
    ggml_backend_cuda_context * ctx = bf_ctx(st, backend);
    if (!ctx) {
        return 0;
    }
    const bf_seq & s = st->seqs[seq_id];
    cudaStream_t stream = ctx->stream();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int32_t n = s.n_far;
    const int32_t m = out_slots ? std::min(n, std::max(capacity, 0)) : 0;
    if (m > 0) {
        CUDA_CHECK(cudaMemcpy(out_slots, s.far[s.cur].slots, (size_t) m * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    return n;
}

static const ggml_bifocal_ops bf_ops = {
    /* .create             = */ bf_create,
    /* .destroy            = */ bf_destroy,
    /* .reset_seq          = */ bf_reset_seq,
    /* .capture_q_async    = */ bf_capture_q_async,
    /* .update_cells_async = */ bf_update_cells_async,
    /* .compute_step_async = */ bf_compute_step_async,
    /* .debug_get_slots    = */ bf_debug_get_slots,
};

const struct ggml_bifocal_ops * ggml_backend_cuda_bifocal_get_ops(void) {
    return &bf_ops;
}
