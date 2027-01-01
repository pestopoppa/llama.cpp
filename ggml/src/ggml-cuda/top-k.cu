#include "argsort.cuh"
#include "top-k.cuh"
#include "topk-radix-wave64.h"
#include "qsa-indexer-fuse.cuh"
#include "qsa-indexer-fuse-plan.h"

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
#    if (CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 2)
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 2
#endif      // GGML_CUDA_USE_CUB

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

#endif                            // CUB_TOP_K_AVAILABLE


// ---------------------------------------------------------------------------------------------
// AK-ASM-H12: radix-select top-k for rows wider than the bitonic limit (no CUB on HIP)

#include <cstdlib>

bool ggml_cuda_top_k_radix_enabled() {
    static const bool v = [] {
        const char * s = getenv("GGML_CUDA_TOPK_RADIX");
        return s == nullptr || atoi(s) != 0;
    }();
    return v;
}

// Canonical cell order for unordered radix outputs; =0 restores the ABBA baseline.
static bool top_k_index_sort_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("GGML_HIP_QSA_TOPK_SORT");
        return s != nullptr && atoi(s) != 0; // Opt-in deterministic sorted top-k (ABBA -3.64% @ 32k / -1.24% @ 130k > 1% default-ON gate)
    }();
    return enabled;
}

static constexpr int TOPK_SORT_KMAX = 4096;
static constexpr int TOPK_SORT_TIES = 256; // cutoff ties the sort resolves itself, at most one per thread

// {gt_cursor, bin, initial_gt, boundary_size, boundary_cursor, prefix, remaining, tie_limit, tie_cursor, sort_ties}
// sort_ties > 0: ALL that many cutoff ties are in the tie scratch row; k_top_k_index_sort keeps the lowest `remaining`.
static constexpr int TOPK_W25C_HEAD = 10;
static constexpr int TOPK_W25C_BINS = 4096;

// Ascending sort of k distinct cells < bound: one LDS bit per cell, a popcount scan, then every set bit is emitted at its
// rank. No sorting passes. WINDOWED handles bound > 32*WORDS one window at a time, from an LDS copy of the cells.
// PARTITIONED assigns disjoint cell ranges to workgroups; src must be separate from dst.
// LDS: 6*WORDS bytes (+ 16 KiB if WINDOWED), with room for at least TOPK_SORT_TIES cells.
template <int WORDS, bool WINDOWED, bool PARTITIONED = false>
static __global__ void __launch_bounds__(256) k_top_k_index_sort(int * dst, const int k, const int bound,
                                                                 const int * head, const int * ties,
                                                                 const int * src) {
    constexpr int NT    = 256;
    constexpr int WS    = ggml_cuda_get_physical_warp_size();
    constexpr int NW    = NT / WS;
    constexpr int LOCAL = (WORDS + NT - 1) / NT;
    constexpr int SPAN  = WORDS * 32;
    constexpr int BATCH = 8;
    __shared__ uint32_t bits[WORDS < TOPK_SORT_TIES ? TOPK_SORT_TIES : WORDS];
    __shared__ uint16_t rank[WORDS];
    __shared__ int      waves[NW];
    __shared__ int      lower[PARTITIONED ? NW : 1];
    __shared__ int      cells[WINDOWED ? TOPK_SORT_KMAX : 1];
    const int t    = threadIdx.x;
    const int lane = t % WS;
    const int wave = t / WS;
    const int r = PARTITIONED ? blockIdx.y : blockIdx.x;
    int * row = dst + (size_t) r*k;
    const int * input = PARTITIONED ? src + (size_t) r*k : row;

    int n     = k;  // cells taken from row
    int extra = -1; // cutoff tie kept by this thread
    if (head != nullptr) {
        const int * hrow = head + (size_t) r*TOPK_W25C_HEAD;
        const int   m    = hrow[9];
        if (m > 0) {
            const int rem = hrow[6];
            n = k - rem;
            if (t < m) {
                bits[t] = (uint32_t) ties[(size_t) r*TOPK_W25C_BINS + t];
            }
            __syncthreads();
            if (t < m) {
                const uint32_t mine = bits[t];
                int below = 0;
                for (int j = 0; j < m; ++j) {
                    below += bits[j] < mine ? 1 : 0;
                }
                extra = below < rem ? (int) mine : -1;
            }
            __syncthreads();
        }
    }
    if constexpr (WINDOWED) {
        for (int i = t; i < n; i += NT) {
            cells[i] = row[i];
        }
        __syncthreads();
    }

    int done = 0;
    for (int64_t win = PARTITIONED ? (int64_t) blockIdx.x*SPAN : 0; win < bound; win += SPAN) {
        int below = 0;
        for (int w = t; w < WORDS; w += NT) {
            bits[w] = 0;
        }
        __syncthreads();
        for (int base = t; base < n; base += BATCH*NT) {
            // issue all loads of the batch before the first use
            uint32_t c[BATCH];
#pragma unroll
            for (int j = 0; j < BATCH; ++j) {
                const int i = base + j*NT;
                c[j] = 0xffffffffu;
                if (i < n) {
                    const uint32_t cell = (uint32_t) (WINDOWED ? cells[i] : input[i]);
                    c[j] = cell - (uint32_t) win;
                    if constexpr (PARTITIONED) {
                        below += cell < (uint32_t) win;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < BATCH; ++j) {
                if (c[j] < (uint32_t) SPAN) {
                    atomicOr(&bits[c[j] >> 5], 1u << (c[j] & 31u));
                }
            }
        }
        const uint32_t tie = (uint32_t) extra - (uint32_t) win;
        if (extra >= 0 && tie < (uint32_t) SPAN) {
            atomicOr(&bits[tie >> 5], 1u << (tie & 31u));
        }
        if constexpr (PARTITIONED) {
            below += extra >= 0 && (uint32_t) extra < (uint32_t) win;
        }
        __syncthreads();

        int count = 0;
        for (int j = 0; j < LOCAL; ++j) {
            if (t*LOCAL + j < WORDS) {
                count += __popc(bits[t*LOCAL + j]);
            }
        }
        int scan = count;
#pragma unroll
        for (int off = 1; off < WS; off *= 2) {
            const int other = __shfl_up(scan, off, WS);
            if (lane >= off) {
                scan += other;
            }
            if constexpr (PARTITIONED) {
                const int other_below = __shfl_up(below, off, WS);
                if (lane >= off) {
                    below += other_below;
                }
            }
        }
        if (lane == WS - 1) {
            waves[wave] = scan;
            if constexpr (PARTITIONED) {
                lower[wave] = below;
            }
        }
        __syncthreads();
        int at    = done + scan - count;
        int total = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int c = waves[w];
            if (w < wave) {
                at += c;
            }
            total += c;
            if constexpr (PARTITIONED) {
                at += lower[w];
            }
        }
        for (int j = 0; j < LOCAL; ++j) {
            if (t*LOCAL + j < WORDS) {
                rank[t*LOCAL + j] = (uint16_t) at;
                at += __popc(bits[t*LOCAL + j]);
            }
        }
        __syncthreads();

        // interleaved words, so that a dense run of cells is spread over the threads
        for (int w = t; w < WORDS; w += NT) {
            uint32_t b = bits[w];
            int      o = rank[w];
            for (; b != 0; b &= b - 1) {
                row[o++] = (int) win + 32*w + __ffsll((unsigned long long) b) - 1;
            }
        }
        if constexpr (PARTITIONED) {
            break;
        }
        done += total;
        if constexpr (WINDOWED) {
            __syncthreads();
        }
    }
}

// cells are < bound; head/ties: W25C state and tie scratch, or nullptr when dst is already the exact set
static void top_k_index_sort(int * dst, const int64_t nrows, const int k, const int bound, cudaStream_t stream,
                             const int * head = nullptr, const int * ties = nullptr, const int * src = nullptr) {
    if (!top_k_index_sort_enabled() || k <= 1 || k > TOPK_SORT_KMAX) {
        return;
    }
    const unsigned rows = (unsigned) nrows;
    if (src != nullptr) {
        k_top_k_index_sort<64, false, true><<<dim3((bound + 2047)/2048, rows, 1), 256, 0, stream>>>(
            dst, k, bound, head, ties, src);
    } else if (bound <= 2048*32) {
        k_top_k_index_sort<2048, false><<<rows, 256, 0, stream>>>(dst, k, bound, head, ties, nullptr);
    } else if (bound <= 4096*32) {
        k_top_k_index_sort<4096, false><<<rows, 256, 0, stream>>>(dst, k, bound, head, ties, nullptr);
#if defined(GGML_USE_HIP) // 48 KiB LDS + a few bytes: over the NVIDIA limit
    } else if (bound <= 8192*32) {
        k_top_k_index_sort<8192, false><<<rows, 256, 0, stream>>>(dst, k, bound, head, ties, nullptr);
#endif
    } else {
        k_top_k_index_sort<4096, true><<<rows, 256, 0, stream>>>(dst, k, bound, head, ties, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Find the remaining-th lowest cell index, independent of candidate compaction order.
// All 256 threads participate; cell(i) < bound, or -1 for a non-tie. One workgroup scans all n: keep it off the hot path.
template <typename F>
static __device__ int top_k_tie_limit(const int n, const int remaining, const int bound, F cell) {
    __shared__ int hist[256];
    __shared__ uint32_t prefix;
    __shared__ int rank;
    const int t = threadIdx.x;
    if (t == 0) {
        prefix = 0;
        rank = remaining;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (shift > 0 && ((uint32_t) (bound - 1) >> shift) == 0) {
            continue; // this digit is 0 in every cell
        }
        hist[t] = 0;
        __syncthreads();
        const uint32_t mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n; i += 256) {
            const int c = cell(i);
            if (c >= 0 && ((uint32_t) c & mask) == prefix) {
                atomicAdd(hist + (((uint32_t) c >> shift) & 255u), 1);
            }
        }
        __syncthreads();
        if (t == 0) {
            int b = 0;
            while (b < 255 && rank > hist[b]) {
                rank -= hist[b++];
            }
            prefix |= (uint32_t) b << shift;
        }
        __syncthreads();
    }
    return (int) prefix;
}

static __device__ __forceinline__ uint32_t top_k_radix_key(const float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u); // order-preserving: larger float -> larger key
}

// one workgroup per row: 4 passes of an 8-bit histogram find the k-th largest key T, then a collect
// pass writes every index with key > T plus cutoff ties (lowest indices when deterministic).
template <int NT>
static __global__ void __launch_bounds__(NT) k_top_k_radix(const float * src, int * dst, const int ncols, const int k, const bool deterministic) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_remaining;
    __shared__ int      s_gt;
    __shared__ int      s_eq;

    const int64_t row = blockIdx.x;
    const float * x = src + row*ncols;
    int         * y = dst + row*k;
    const int     t = threadIdx.x;

    if (t == 0) {
        s_prefix    = 0;
        s_mask      = 0;
        s_remaining = k;
        s_gt        = 0;
        s_eq        = 0;
    }

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += NT) {
            hist[i] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t mask   = s_mask;
        for (int i = t; i < ncols; i += NT) {
            const uint32_t key = top_k_radix_key(x[i]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 0xFF], 1u);
            }
        }
        __syncthreads();
        if (t == 0) {
            int remaining = s_remaining;
            int b = 255;
            for (; b > 0; --b) {
                const int c = (int) hist[b];
                if (c >= remaining) {
                    break;
                }
                remaining -= c;
            }
            s_remaining = remaining;
            s_prefix    = prefix | ((uint32_t) b << shift);
            s_mask      = mask | (0xFFu << shift);
        }
        __syncthreads();
    }

    const uint32_t T        = s_prefix;
    const int      n_eq     = s_remaining;
    const int      n_gt_all = k - n_eq;

    const int limit = deterministic && (int) hist[T & 255u] > n_eq ?
        top_k_tie_limit(ncols, n_eq, ncols, [&](int i) { return top_k_radix_key(x[i]) == T ? i : -1; }) : INT32_MAX;
    for (int i = t; i < ncols; i += NT) {
        const uint32_t key = top_k_radix_key(x[i]);
        if (key > T) {
            y[atomicAdd(&s_gt, 1)] = i;
        } else if (key == T && i <= limit) {
            const int e = atomicAdd(&s_eq, 1);
            if (e < n_eq) {
                y[n_gt_all + e] = i;
            }
        }
    }
}

static void top_k_radix_cuda(const float * src, int * dst, const int ncols, const int64_t nrows, const int k, cudaStream_t stream) {
    constexpr int NT = 256;
    k_top_k_radix<NT><<<nrows, NT, 0, stream>>>(src, dst, ncols, k, top_k_index_sort_enabled());
    static int n_calls = 0;
    if (n_calls++ == 0) {
        GGML_LOG_INFO("ggml_cuda_top_k_radix: radix select top-k ran (call 1)\n");
    }
}

// ---------------------------------------------------------------------------------------------
// AK-GAP-1-IDSORT: multi-block small-k top-k (GGML_HIP_TOPK_FAST, default ON since C17; =0 disables). The radix select above
// runs ONE workgroup per row, so a single vocab-wide row (A3B-MTP drafter backend top_k(10) over n_vocab)
// occupies one CU for 5 full passes (~1.3 ms on MI210). Here each element is packed into a 64-bit key
// (order-preserving float key << 32 | ~index): a strict total order in which ties go to the LOWEST index.
// Pass 1: many blocks per row, each thread keeps a sorted register list of its K best, then k rounds of a
// block-wide max emit the block's k best. Pass 2: one block per row merges the partial lists the same way.
// Output: the k indices sorted by value descending, ties by ascending index (deterministic).

bool ggml_cuda_top_k_fast_enabled() {
    static const bool v = [] {
        const char * s = getenv("GGML_HIP_TOPK_FAST");
        return s == nullptr || atoi(s) != 0;   // C17: default ON (=0 disables)
    }();
    return v;
}

static constexpr int TOPK_FAST_KMAX = 16;
static constexpr int TOPK_FAST_NT   = 256;
static constexpr int TOPK_FAST_EPT  = 8; // elements per thread per pass-1 block

static __device__ __forceinline__ uint64_t top_k_fast_pack(const float f, const int i) {
    return ((uint64_t) top_k_radix_key(f) << 32) | (uint64_t) (0xFFFFFFFFu - (uint32_t) i);
}

template <int K>
static __device__ __forceinline__ void top_k_fast_insert(uint64_t (&l)[K], uint64_t v) {
    if (v <= l[K - 1]) {
        return;
    }
    l[K - 1] = v;
#pragma unroll
    for (int j = K - 1; j > 0; --j) {
        if (l[j] > l[j - 1]) {
            const uint64_t tmp = l[j]; l[j] = l[j - 1]; l[j - 1] = tmp;
        }
    }
}

static __device__ __forceinline__ uint64_t top_k_fast_warp_max(uint64_t v) {
    constexpr int ws = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int off = ws/2; off > 0; off >>= 1) {
        const uint32_t lo = __shfl_xor((uint32_t) (v & 0xFFFFFFFFu), off, ws);
        const uint32_t hi = __shfl_xor((uint32_t) (v >> 32), off, ws);
        const uint64_t o  = ((uint64_t) hi << 32) | lo;
        v = o > v ? o : v;
    }
    return v;
}

// k rounds of block max over each thread's list head; out(r, value) is called by thread 0
template <int NT, int K, typename F>
static __device__ __forceinline__ void top_k_fast_emit(uint64_t (&l)[K], const int k, F out) {
    constexpr int ws = ggml_cuda_get_physical_warp_size();
    constexpr int nw = NT / ws;
    __shared__ uint64_t s_w[nw];
    const int t = threadIdx.x;
    for (int r = 0; r < k; ++r) {
        uint64_t m = top_k_fast_warp_max(l[0]);
        if (t % ws == 0) {
            s_w[t / ws] = m;
        }
        __syncthreads();
        m = s_w[0];
#pragma unroll
        for (int w = 1; w < nw; ++w) {
            m = s_w[w] > m ? s_w[w] : m;
        }
        if (t == 0) {
            out(r, m);
        }
        if (l[0] == m) { // unique for real elements (distinct indices); 0 sentinels pop harmlessly
#pragma unroll
            for (int j = 0; j < K - 1; ++j) {
                l[j] = l[j + 1];
            }
            l[K - 1] = 0;
        }
        __syncthreads();
    }
}

template <int NT, int K>
static __global__ void __launch_bounds__(NT) k_top_k_fast_p1(const float * src, uint64_t * part, const int ncols, const int k, const int chunk) {
    const int64_t row = blockIdx.y;
    const int     b   = blockIdx.x;
    const float * x   = src + row*ncols;
    uint64_t    * p   = part + (row*gridDim.x + b)*k;
    const int start = b*chunk;
    const int end   = min(ncols, start + chunk);

    uint64_t l[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        l[j] = 0;
    }
    for (int i = start + threadIdx.x; i < end; i += NT) {
        top_k_fast_insert<K>(l, top_k_fast_pack(x[i], i));
    }
    top_k_fast_emit<NT, K>(l, k, [&](int r, uint64_t m) { p[r] = m; });
}

template <int NT, int K>
static __global__ void __launch_bounds__(NT) k_top_k_fast_p2(const uint64_t * part, int * dst, const int nparts, const int k) {
    const int64_t row = blockIdx.x;
    const uint64_t * p = part + row*nparts;
    int            * y = dst + row*k;

    uint64_t l[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        l[j] = 0;
    }
    for (int i = threadIdx.x; i < nparts; i += NT) {
        top_k_fast_insert<K>(l, p[i]);
    }
    top_k_fast_emit<NT, K>(l, k, [&](int r, uint64_t m) { y[r] = (int) (0xFFFFFFFFu - (uint32_t) (m & 0xFFFFFFFFu)); });
}

static void top_k_fast_cuda(ggml_cuda_pool & pool, const float * src, int * dst, const int ncols, const int64_t nrows, const int k, cudaStream_t stream) {
    constexpr int NT = TOPK_FAST_NT;
    constexpr int K  = TOPK_FAST_KMAX;
    const int chunk = NT*TOPK_FAST_EPT;
    const int nb    = (ncols + chunk - 1) / chunk;
    ggml_cuda_pool_alloc<uint64_t> part(pool, (size_t) nrows*nb*k);
    k_top_k_fast_p1<NT, K><<<dim3(nb, nrows, 1), NT, 0, stream>>>(src, part.get(), ncols, k, chunk);
    k_top_k_fast_p2<NT, K><<<nrows, NT, 0, stream>>>(part.get(), dst, nb*k, k);
    static int n_calls = 0;
    if (n_calls++ == 0) {
        GGML_LOG_INFO("ggml_cuda_top_k_fast: GGML_HIP_TOPK_FAST multi-block top-k ran (call 1, ncols=%d k=%d nrows=%lld nb=%d)\n",
                      ncols, k, (long long) nrows, nb);
    }
}

// ---------------------------------------------------------------------------------------------
// C26-SPLITK-DETERMINISTIC-PLAN-1 (#37c) + DS41F d64k multi-CU wave64 LDS Top-K & cand_topk:
//  1. ggml_cuda_cand_topk: wave64-safe 1024-bin LDS histogram -> threshold -> gather into packed
//     [head[0]=count, head[1]=thresh_bin, idx[cap], val[cap]] per row (<= 4,160 B LDS, 0 spills).
//  2. top_k_cand_exact_cuda: multi-CU (up to 104 WGs/row) exact TOP_K for ncols > 1024, k > 16,
//     nrows <= 32 (covers DS41F 8x lid_top_k(k=512) + 1x cand_topk(k=2048) + TBO large-k shapes).
//     Early-skips bitwise -INFINITY (0xFF800000u) before LDS atomicAdd to eliminate the 70%
//     bucket collision in DS41F L24/28/32/36, with exact -INFINITY backfill if non_neginf < k.

static const char topk_cand_build_marker[] __attribute__((used)) =
    "ggml-cuda: wave64 LDS multi-CU top-k + cand_topk with -inf early-skip (GGML_HIP_TOPK_CAND)";

bool ggml_cuda_top_k_cand_enabled() {
    static const bool v = [] {
        return ggml_c27r6_default_hip_topk_cand(getenv("GGML_HIP_TOPK_CAND")); // default ON (=0 disables)
    }();
    return v;
}

static constexpr int TOPK_CAND_BINS = 1024;
static constexpr int TOPK_CAND_BLK  = 256;

static __device__ __forceinline__ bool top_k_is_neginf(const float f) {
    return __float_as_uint(f) == 0xFF800000u;
}

static __device__ __forceinline__ int top_k_cand_bin_linear(const float v, const float lo, const float inv_w) {
    const int b = (int) ((v - lo) * inv_w);
    return b < 0 ? 0 : (b >= TOPK_CAND_BINS ? TOPK_CAND_BINS - 1 : b);
}

// Pass 1 (shared by cand_topk and exact multi-CU TOP_K): 4 KiB LDS 1024-bin histogram per WG.
// In IEEE mode (LINEAR == false), early-skips -INFINITY before atomicAdd to avoid LDS bucket serialization.
template <bool LINEAR>
static __global__ void __launch_bounds__(TOPK_CAND_BLK)
k_cand_hist(const float * __restrict__ x, int * __restrict__ part,
            const int ncols, const int per, const int n_part,
            const float lo, const float inv_w) {
    __shared__ int h[TOPK_CAND_BINS]; // 4,096 B LDS
    const int t = threadIdx.x;
#pragma unroll
    for (int j = t; j < TOPK_CAND_BINS; j += TOPK_CAND_BLK) {
        h[j] = 0;
    }
    __syncthreads();

    const int64_t row   = blockIdx.y;
    const int     b     = blockIdx.x;
    const int     start = b * per;
    const int     end   = min(ncols, start + per);
    const float * xr    = x + row * ncols;

    for (int i = start + t; i < end; i += TOPK_CAND_BLK) {
        const float v = xr[i];
        int bin;
        if constexpr (LINEAR) {
            bin = top_k_cand_bin_linear(v, lo, inv_w);
        } else {
            if (top_k_is_neginf(v)) {
                continue;
            }
            bin = (int) (top_k_radix_key(v) >> 22);
        }
        atomicAdd(&h[bin], 1);
    }
    __syncthreads();

    int * dst = part + ((size_t) row * (size_t) n_part + (size_t) b) * TOPK_CAND_BINS;
#pragma unroll
    for (int j = t; j < TOPK_CAND_BINS; j += TOPK_CAND_BLK) {
        dst[j] = h[j];
    }
}

// Wave64-safe threshold scan helper (4,160 B LDS on gfx90a wave64, 4,224 B on wave32).
static __device__ __forceinline__ void cand_threshold_scan(
        const int * __restrict__ prow, const int n_part, int & c_out, int & above_out) {
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    constexpr int NW = TOPK_CAND_BINS / WS; // 16 on gfx90a (wave64), 32 on NVIDIA (wave32)
    __shared__ int cnt[TOPK_CAND_BINS];     // 4,096 B
    __shared__ int wcnt[NW];                //    64 B (gfx90a) / 128 B (NVIDIA)

    const int j    = threadIdx.x;
    const int lane = j & (WS - 1);
    const int warp = j / WS;

    int c = 0;
    for (int b = 0; b < n_part; ++b) {
        c += prow[(size_t) b * TOPK_CAND_BINS + j];
    }
    cnt[j] = c;

    int ws = c;
#pragma unroll
    for (int o = WS / 2; o > 0; o >>= 1) {
        ws += __shfl_xor(ws, o, WS);
    }
    if (lane == 0) {
        wcnt[warp] = ws;
    }
    __syncthreads();

    int above = 0;
    for (int w = warp + 1; w < NW; ++w) {
        above += wcnt[w];
    }
    for (int i = j + 1; i < (warp + 1) * WS; ++i) {
        above += cnt[i];
    }

    c_out     = c;
    above_out = above;
}

// Pass 2 (cand_topk packed output): writes row_out[0] = 0 (count), row_out[1] = thresh_bin (-1 if non_neginf < K).
static __global__ void __launch_bounds__(TOPK_CAND_BINS)
k_cand_threshold_packed(const int * __restrict__ part, const int n_part, const int K,
                        const int row_stride_i32, int32_t * __restrict__ out_packed) {
    const int64_t row  = blockIdx.x;
    const int *   prow = part + (size_t) row * (size_t) n_part * TOPK_CAND_BINS;
    int c = 0, above = 0;
    cand_threshold_scan(prow, n_part, c, above);

    const int j = threadIdx.x;
    int32_t * hrow = out_packed + (size_t) row * (size_t) row_stride_i32;
    if (above < K && above + c >= K) {
        hrow[1] = j;
    }
    if (j == 0) {
        hrow[0] = 0;
        if (above + c < K) {
            hrow[1] = -1; // fewer than K non-(-inf) entries: gather all up to cap
        }
    }
}

// Pass 3 (cand_topk packed output): 0 B LDS, gathers elements with bin >= thresh_bin into out_packed.
template <bool LINEAR>
static __global__ void __launch_bounds__(TOPK_CAND_BLK)
k_cand_gather_packed(const float * __restrict__ x, const int ncols, const int cap,
                     const int row_stride_i32, int32_t * __restrict__ out_packed,
                     const float lo, const float inv_w) {
    const int64_t row = blockIdx.y;
    const int     i   = blockIdx.x * TOPK_CAND_BLK + threadIdx.x;
    if (i >= ncols) {
        return;
    }
    int32_t * hrow = out_packed + (size_t) row * (size_t) row_stride_i32;
    const int tb   = hrow[1];
    const float v  = x[row * ncols + i];

    bool take = false;
    if constexpr (LINEAR) {
        take = (tb < 0) || (top_k_cand_bin_linear(v, lo, inv_w) >= tb);
    } else {
        if (tb < 0) {
            take = true;
        } else if (!top_k_is_neginf(v)) {
            take = ((int) (top_k_radix_key(v) >> 22) >= tb);
        }
    }
    if (take) {
        const int at = atomicAdd(&hrow[0], 1);
        if (at < cap) {
            hrow[2 + at]       = i;
            hrow[2 + cap + at] = (int32_t) __float_as_uint(v);
        }
    }
}

void ggml_cuda_cand_topk(ggml_cuda_pool & pool,
                         const float *    x,
                         int              n_vocab,
                         int              n_rows,
                         int              K,
                         int              cap,
                         int32_t *        out_packed,
                         cudaStream_t     stream,
                         float            softcap) {
    if (n_rows <= 0 || n_vocab <= 0 || cap <= 0) {
        return;
    }
    const int target_wgs = (n_rows <= 4) ? 104 : (n_rows <= 8 ? 208 : 256);
    const int max_parts  = std::max(1, std::min(104, target_wgs / n_rows));
    const int n_part     = std::max(1, std::min(max_parts, (n_vocab + TOPK_CAND_BLK - 1) / TOPK_CAND_BLK));
    const int per        = (n_vocab + n_part - 1) / n_part;
    const int row_stride = 2 + 2 * cap;

    ggml_cuda_pool_alloc<int> part(pool, (size_t) n_rows * (size_t) n_part * TOPK_CAND_BINS);

    if (softcap > 0.0f) {
        const float lo    = -softcap;
        const float inv_w = (float) TOPK_CAND_BINS / (2.0f * softcap);
        k_cand_hist<true><<<dim3(n_part, n_rows, 1), TOPK_CAND_BLK, 0, stream>>>(
            x, part.get(), n_vocab, per, n_part, lo, inv_w);
        k_cand_threshold_packed<<<n_rows, TOPK_CAND_BINS, 0, stream>>>(
            part.get(), n_part, K, row_stride, out_packed);
        k_cand_gather_packed<true><<<dim3((n_vocab + TOPK_CAND_BLK - 1) / TOPK_CAND_BLK, n_rows, 1), TOPK_CAND_BLK, 0, stream>>>(
            x, n_vocab, cap, row_stride, out_packed, lo, inv_w);
    } else {
        k_cand_hist<false><<<dim3(n_part, n_rows, 1), TOPK_CAND_BLK, 0, stream>>>(
            x, part.get(), n_vocab, per, n_part, 0.0f, 0.0f);
        k_cand_threshold_packed<<<n_rows, TOPK_CAND_BINS, 0, stream>>>(
            part.get(), n_part, K, row_stride, out_packed);
        k_cand_gather_packed<false><<<dim3((n_vocab + TOPK_CAND_BLK - 1) / TOPK_CAND_BLK, n_rows, 1), TOPK_CAND_BLK, 0, stream>>>(
            x, n_vocab, cap, row_stride, out_packed, 0.0f, 0.0f);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Pass 2 (exact multi-CU TOP_K): head[row*5 + 0..4] = {gt_cnt=0, tb, n_gt_expected, n_eq_bin, eq_cnt=0}.
// If non_neginf < k, sets tb=-1, n_gt_expected=non_neginf, n_eq_bin=0 (Pass 3 fills remaining slots with -inf).
static __global__ void __launch_bounds__(TOPK_CAND_BINS)
k_cand_threshold_exact(const int * __restrict__ part, const int n_part, const int k, int * __restrict__ head) {
    const int64_t row  = blockIdx.x;
    const int *   prow = part + (size_t) row * (size_t) n_part * TOPK_CAND_BINS;
    int c = 0, above = 0;
    cand_threshold_scan(prow, n_part, c, above);

    const int j    = threadIdx.x;
    int *     hrow = head + (size_t) row * 5;
    if (above < k && above + c >= k) {
        hrow[1] = j;
        hrow[2] = above;
        hrow[3] = c;
    }
    if (j == 0) {
        hrow[0] = 0;
        hrow[4] = 0;
        if (above + c < k) {
            hrow[1] = -1;
            hrow[2] = above + c;
            hrow[3] = 0;
        }
    }
}

// Pass 3 (exact multi-CU TOP_K): multi-WG split. Writes bin > tb directly to dst, compacts bin == tb into (eq_idx, eq_key).
// Early-skips -INFINITY when tb >= 0; deterministic backfill is deferred to refinement/collection.
template <int BITS, int HEAD_STRIDE>
static __global__ void __launch_bounds__(TOPK_CAND_BLK)
k_cand_exact_split(const float * __restrict__ src, int * __restrict__ dst,
                   int * __restrict__ head, int * __restrict__ eq_idx, uint32_t * __restrict__ eq_key,
                   const int ncols, const int per, const int k, const bool deterministic) {
    const int64_t row   = blockIdx.y;
    const int     b     = blockIdx.x;
    const int     t     = threadIdx.x;
    const int     start = b * per;
    const int     end   = min(ncols, start + per);

    const float * x    = src + row * ncols;
    int *         y    = dst + row * k;
    int *         hrow = head + (size_t) row * HEAD_STRIDE;
    const int     tb   = hrow[1];
    const int     n_gt = hrow[2];

    if (tb < 0) {
        const int rem_inf = k - n_gt;
        for (int i = start + t; i < end; i += TOPK_CAND_BLK) {
            const float v = x[i];
            if (!top_k_is_neginf(v)) {
                y[atomicAdd(&hrow[0], 1)] = i;
            } else if (!deterministic && rem_inf > 0 && *(const volatile int *) &hrow[4] < rem_inf) {
                const int s = atomicAdd(&hrow[4], 1);
                if (s < rem_inf) {
                    y[n_gt + s] = i;
                }
            }
        }
        return;
    }

    const int  n_eq_bin  = hrow[3];
    const bool exact_bin = (n_eq_bin == k - n_gt);
    int *      eq_i      = eq_idx + row * ncols;
    uint32_t * eq_k      = eq_key + row * ncols;

    for (int i = start + t; i < end; i += TOPK_CAND_BLK) {
        const float v = x[i];
        if (top_k_is_neginf(v)) {
            continue;
        }
        const uint32_t key = top_k_radix_key(v);
        const int      bin = (int) (key >> (32 - BITS));
        if (bin > tb || (exact_bin && bin == tb)) {
            y[atomicAdd(&hrow[0], 1)] = i;
        } else if (bin == tb) {
            const int s = atomicAdd(&hrow[4], 1);
            eq_i[s] = i;
            eq_k[s] = key;
        }
    }
}

// The compact multi-CU path has already emitted the upper bins. A whole-row replay
// includes those bins in the output quota but uses the same residual rank.
template <typename Key, typename Index>
static __device__ void top_k_cand_refine_22(uint32_t * hist, int * y, int n_eq_bin, int ncols,
                                           int tb, int rem, int quota, bool deterministic,
                                           Key key_at, Index index_at) {
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_remaining;
    __shared__ int      s_gt;
    __shared__ int      s_eq;

    const int t = threadIdx.x;

    if (t == 0) {
        s_prefix    = (uint32_t) tb << 22;
        s_mask      = 0xFFC00000u;
        s_remaining = rem;
        s_gt        = 0;
        s_eq        = 0;
    }
    __syncthreads();

    constexpr int shifts[3] = { 14, 6, 0 };
    constexpr int nbins[3]  = { 256, 256, 64 };
    constexpr uint32_t dmasks[3] = { 0xFFu, 0xFFu, 0x3Fu };

    for (int pass = 0; pass < 3; ++pass) {
        const int      shift = shifts[pass];
        const int      nb    = nbins[pass];
        const uint32_t dmask = dmasks[pass];
        if (t < nb) {
            hist[t] = 0;
        }
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t mask   = s_mask;
        for (int i = t; i < n_eq_bin; i += TOPK_CAND_BLK) {
            const uint32_t key = key_at(i);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & dmask], 1u);
            }
        }
        __syncthreads();

        if (t == 0) {
            int remaining = s_remaining;
            int b = nb - 1;
            for (; b > 0; --b) {
                const int c = (int) hist[b];
                if (c >= remaining) {
                    break;
                }
                remaining -= c;
            }
            s_remaining = remaining;
            s_prefix    = prefix | ((uint32_t) b << shift);
            s_mask      = mask | (dmask << shift);
        }
        __syncthreads();
    }

    const uint32_t T        = s_prefix;
    const int      n_eq     = s_remaining;
    const int      n_gt_bin = quota - n_eq;

    const int limit = deterministic && (int) hist[T & 63u] > n_eq ?
        top_k_tie_limit(n_eq_bin, n_eq, ncols, [&](int i) { return key_at(i) == T ? index_at(i) : -1; }) : INT32_MAX;
    for (int i = t; i < n_eq_bin; i += TOPK_CAND_BLK) {
        const uint32_t key = key_at(i);
        if (key > T) {
            y[atomicAdd(&s_gt, 1)] = index_at(i);
        } else if (key == T && index_at(i) <= limit) {
            const int e = atomicAdd(&s_eq, 1);
            if (e < n_eq) {
                y[n_gt_bin + e] = index_at(i);
            }
        }
    }
}

// Pass 4 (exact multi-CU TOP_K): 1 WG/row refines the boundary bin (remaining 22 bits: 8+8+6).
static __global__ void __launch_bounds__(TOPK_CAND_BLK)
k_cand_exact_refine(const float * __restrict__ src, const int * __restrict__ eq_idx, const uint32_t * __restrict__ eq_key,
                    const int * __restrict__ head, int * __restrict__ dst,
                    const int ncols, const int k, const bool deterministic) {
    const int64_t row  = blockIdx.x;
    const int *   hrow = head + (size_t) row * 5;
    const int     tb   = hrow[1];
    const int     n_gt = hrow[2];
    const int     n_eq_bin = hrow[3];
    const int     rem  = k - n_gt;
    if (tb < 0 && deterministic && rem > 0) {
        const float * x = src + row*ncols;
        const int limit = top_k_tie_limit(ncols, rem, ncols, [&](int i) { return top_k_is_neginf(x[i]) ? i : -1; });
        __shared__ int cursor;
        if (threadIdx.x == 0) { cursor = 0; }
        __syncthreads();
        for (int i = threadIdx.x; i <= limit; i += TOPK_CAND_BLK) {
            if (top_k_is_neginf(x[i])) {
                dst[row*k + n_gt + atomicAdd(&cursor, 1)] = i;
            }
        }
    }
    if (tb < 0 || rem <= 0 || n_eq_bin <= rem) {
        return;
    }

    __shared__ uint32_t hist[256];
    const int * eq_i = eq_idx + row * ncols;
    const uint32_t * eq_k = eq_key + row * ncols;
    top_k_cand_refine_22(hist, dst + row * k + n_gt, n_eq_bin, ncols, tb, rem, rem, deterministic,
                         [&](int i) { return eq_k[i]; }, [&](int i) { return eq_i[i]; });
}


#if defined(GGML_USE_HIP)
static bool top_k_w25c_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("GGML_HIP_TOPK_W25C");
        return s == nullptr || atoi(s) != 0;
    }();
    return enabled;
}

// Collapse the first active lane's bin to one LDS atomic. Inactive lanes use bin = -1.
static __device__ __forceinline__ void top_k_w25c_hist_add(int * hist, const int bin) {
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    const unsigned long long valid = __ballot(bin >= 0);
    if (valid == 0) {
        return;
    }
    const int leader = __ffsll(valid) - 1;
    const int first = __shfl(bin, leader, WS);
    const unsigned long long same = __ballot(bin == first);
    if ((int) (threadIdx.x % WS) == leader) {
        atomicAdd(hist + first, __popcll(same));
    }
    if (bin >= 0 && bin != first) {
        atomicAdd(hist + bin, 1);
    }
}

template <int SHIFT, int BITS, bool INITIAL>
static __global__ void __launch_bounds__(TOPK_CAND_BLK)
k_cand_w25c_hist(const float * __restrict__ src, const uint32_t * __restrict__ eq_key,
                 const int * __restrict__ head, int * __restrict__ counts, const int ncols, const int k) {
    constexpr int NB = 1 << BITS;
    __shared__ int hist[NB];
    const int row = blockIdx.y;
    const int t = threadIdx.x;
    const int * hrow = head + (size_t) row * TOPK_W25C_HEAD;
    int n = ncols;
    uint32_t prefix = 0;
    if constexpr (!INITIAL) {
        if (hrow[1] < 0 || hrow[3] <= k - hrow[2]) {
            return;
        }
        n = hrow[3];
        prefix = (uint32_t) hrow[5];
    }
    for (int b = t; b < NB; b += TOPK_CAND_BLK) {
        hist[b] = 0;
    }
    __syncthreads();
    const int per = (n + gridDim.x - 1) / gridDim.x;
    const int start = blockIdx.x * per;
    const int end = min(n, start + per);
    for (int base = start; base < end; base += TOPK_CAND_BLK) {
        const int i = base + t;
        int bin = -1;
        if (i < end) {
            if constexpr (INITIAL) {
                const float v = src[(size_t) row * ncols + i];
                if (!top_k_is_neginf(v)) {
                    bin = (int) (top_k_radix_key(v) >> SHIFT);
                }
            } else {
                const uint32_t key = eq_key[(size_t) row * ncols + i];
                constexpr uint32_t mask = ~((1u << (SHIFT + BITS)) - 1u);
                if ((key & mask) == prefix) {
                    bin = (int) ((key >> SHIFT) & (NB - 1));
                }
            }
        }
        top_k_w25c_hist_add(hist, bin);
    }
    __syncthreads();
    int * crow = counts + (size_t) row * 4096;
    for (int b = t; b < NB; b += TOPK_CAND_BLK) {
        const int c = hist[b];
        if (c != 0) {
            atomicAdd(crow + b, c);
        }
    }
}

// Coalesced histogram loads, a wave suffix scan, and at most 16 bins per thread.
template <int SHIFT, int BITS, bool INITIAL>
static __global__ void __launch_bounds__(TOPK_CAND_BLK)
k_cand_w25c_threshold(int * __restrict__ counts, int * __restrict__ head, const int k,
                      const int * eq_idx, const uint32_t * eq_key, const int ncols, const bool deterministic) {
    constexpr int NB = 1 << BITS;
    constexpr int LOCAL = NB / TOPK_CAND_BLK;
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    constexpr int NW = TOPK_CAND_BLK / WS;
    __shared__ int hist[NB];
    __shared__ int waves[NW];
    const int t = threadIdx.x;
    const int lane = t % WS;
    const int wave = t / WS;
    int * hrow = head + (size_t) blockIdx.x * TOPK_W25C_HEAD;
    if constexpr (!INITIAL) {
        if (hrow[1] < 0 || hrow[3] <= k - hrow[2]) {
            return;
        }
    }
    // Snapshot the state before any lane publishes the next radix prefix.
    const int remaining = INITIAL ? k : hrow[6];
    const uint32_t prefix = INITIAL ? 0u : (uint32_t) hrow[5];
    int * crow = counts + (size_t) blockIdx.x * 4096;
    for (int b = t; b < NB; b += TOPK_CAND_BLK) {
        hist[b] = crow[b];
        crow[b] = 0;
    }
    __syncthreads();
    int c = 0;
#pragma unroll
    for (int j = 0; j < LOCAL; ++j) {
        c += hist[t * LOCAL + j];
    }
    int suffix = c;
#pragma unroll
    for (int off = 1; off < WS; off *= 2) {
        const int other = __shfl_down(suffix, off, WS);
        if (lane + off < WS) {
            suffix += other;
        }
    }
    if (lane == 0) {
        waves[wave] = suffix;
    }
    __syncthreads();
    int above = suffix - c;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        if (w > wave) {
            above += waves[w];
        }
    }
    if constexpr (INITIAL) {
        if (t == 0) {
            hrow[0] = 0;
            hrow[4] = 0;
            hrow[8] = 0;
            hrow[9] = 0;
            if (above + c < k) {
                hrow[1] = -1;
                hrow[2] = above + c;
                hrow[3] = 0;
            }
        }
    }
#pragma unroll
    for (int j = LOCAL - 1; j >= 0; --j) {
        const int b = t * LOCAL + j;
        const int n = hist[b];
        if (above < remaining && above + n >= remaining) {
            hrow[5] = (int) (prefix | ((uint32_t) b << SHIFT));
            hrow[6] = remaining - above;
            if constexpr (INITIAL) {
                hrow[1] = b;
                hrow[2] = above;
                hrow[3] = n;
            }
            if constexpr (SHIFT == 0) {
                hrow[7] = n;
            }
        }
        above += n;
    }
    if constexpr (SHIFT == 0) {
        __syncthreads();
        const int * indices = eq_idx + (size_t) blockIdx.x*ncols;
        const uint32_t * keys = eq_key + (size_t) blockIdx.x*ncols;
        const uint32_t threshold = (uint32_t) hrow[5];
        const int n_tie = hrow[7];
        const int rem   = hrow[6];
        // QSA scores tie in blocks of r cells, so nearly every call cuts through a (small) tie: leave it to the sort.
        const bool cut     = deterministic && n_tie > rem;
        const bool to_sort = cut && n_tie <= TOPK_SORT_TIES && k <= TOPK_SORT_KMAX;
        const int limit = cut && !to_sort ?
            top_k_tie_limit(hrow[3], rem, ncols, [&](int i) { return keys[i] == threshold ? indices[i] : -1; }) : INT32_MAX;
        __syncthreads();
        if (t == 0) {
            hrow[7] = limit;
            hrow[9] = to_sort ? n_tie : 0;
        }
    }
}

static __device__ __forceinline__ int top_k_w25c_reserve(int * counter, const bool take) {
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    const int lane = threadIdx.x % WS;
    const unsigned long long mask = __ballot(take);
    int base = 0;
    if (lane == 0 && mask != 0) {
        base = atomicAdd(counter, __popcll(mask));
    }
    base = __shfl(base, 0, WS);
    return base + __popcll(mask & ((1ull << lane) - 1));
}

static __global__ void __launch_bounds__(TOPK_CAND_BLK)
k_cand_w25c_collect(const float * __restrict__ src, const int * __restrict__ eq_idx, const uint32_t * __restrict__ eq_key,
                    int * __restrict__ head, int * __restrict__ dst, int * __restrict__ ties,
                    const int ncols, const int k, const bool deterministic) {
    const int row = blockIdx.y;
    int * hrow = head + (size_t) row * TOPK_W25C_HEAD;
    if (hrow[1] < 0 && deterministic && blockIdx.x == 0) {
        const float * x = src + (size_t) row*ncols;
        const int rem = k - hrow[2];
        if (rem > 0) {
            const int limit = top_k_tie_limit(ncols, rem, ncols, [&](int i) { return top_k_is_neginf(x[i]) ? i : -1; });
            for (int i = threadIdx.x; i <= limit; i += TOPK_CAND_BLK) {
                if (top_k_is_neginf(x[i])) {
                    dst[(size_t) row*k + hrow[2] + atomicAdd(hrow + 8, 1)] = i;
                }
            }
        }
    }
    if (hrow[1] < 0 || hrow[3] <= k - hrow[2]) {
        return;
    }
    const uint32_t threshold = (uint32_t) hrow[5];
    const int rem = hrow[6];
    const int n = hrow[3];
    const int * indices = eq_idx + (size_t) row*ncols;
    const int limit = hrow[7];
    const bool to_sort = hrow[9] > 0;
    const int per = (n + gridDim.x - 1) / gridDim.x;
    const int start = blockIdx.x * per;
    const int end = min(n, start + per);
    for (int base = start; base < end; base += TOPK_CAND_BLK) {
        const int i = base + threadIdx.x;
        const uint32_t key = i < end ? eq_key[(size_t) row * ncols + i] : 0;
        const bool greater = i < end && key > threshold;
        const bool equal = i < end && key == threshold && (limit == INT32_MAX || indices[i] <= limit);
        const int gt_at = top_k_w25c_reserve(hrow, greater);
        const int eq_at = top_k_w25c_reserve(hrow + 8, equal);
        if (greater) {
            dst[(size_t) row * k + gt_at] = eq_idx[(size_t) row * ncols + i];
        } else if (equal && to_sort) {
            ties[(size_t) row * TOPK_W25C_BINS + eq_at] = eq_idx[(size_t) row * ncols + i];
        } else if (equal && eq_at < rem) {
            dst[(size_t) row * k + k - rem + eq_at] = eq_idx[(size_t) row * ncols + i];
        }
    }
}

static void top_k_cand_w25c_cuda(ggml_cuda_pool & pool, const float * src, int * dst,
                                const int ncols, const int64_t nrows, const int k, cudaStream_t stream) {
    const int target_wgs = nrows <= 4 ? 104 : (nrows <= 8 ? 208 : 256);
    const int max_parts = std::max(1, std::min(104, target_wgs / (int) nrows));
    const int n_part = std::max(1, std::min(max_parts, (ncols + TOPK_CAND_BLK - 1) / TOPK_CAND_BLK));
    const int per = (ncols + n_part - 1) / n_part;
    ggml_cuda_pool_alloc<int> counts(pool, (size_t) nrows * 4096);
    ggml_cuda_pool_alloc<int> head(pool, (size_t) nrows * TOPK_W25C_HEAD);
    ggml_cuda_pool_alloc<int> eq_idx(pool, (size_t) nrows * ncols);
    ggml_cuda_pool_alloc<uint32_t> eq_key(pool, (size_t) nrows * ncols);
    ggml_cuda_pool_alloc<int> sort_input(pool);
    const bool partitioned_sort = top_k_index_sort_enabled() && nrows == 1 && k > 1 && k <= TOPK_SORT_KMAX &&
                                  ncols <= 262144;
    int * selected = partitioned_sort ? sort_input.alloc(k) : dst;
    const dim3 grid(n_part, (unsigned) nrows, 1);
    CUDA_CHECK(cudaMemsetAsync(counts.get(), 0, (size_t) nrows * 4096 * sizeof(int), stream));
    k_cand_w25c_hist<20, 12, true><<<grid, TOPK_CAND_BLK, 0, stream>>>(
        src, eq_key.get(), head.get(), counts.get(), ncols, k);
    k_cand_w25c_threshold<20, 12, true><<<(unsigned) nrows, TOPK_CAND_BLK, 0, stream>>>(
        counts.get(), head.get(), k, eq_idx.get(), eq_key.get(), ncols, top_k_index_sort_enabled());
    k_cand_exact_split<12, TOPK_W25C_HEAD><<<grid, TOPK_CAND_BLK, 0, stream>>>(
        src, selected, head.get(), eq_idx.get(), eq_key.get(), ncols, per, k, top_k_index_sort_enabled());
    k_cand_w25c_hist<10, 10, false><<<grid, TOPK_CAND_BLK, 0, stream>>>(
        src, eq_key.get(), head.get(), counts.get(), ncols, k);
    k_cand_w25c_threshold<10, 10, false><<<(unsigned) nrows, TOPK_CAND_BLK, 0, stream>>>(
        counts.get(), head.get(), k, eq_idx.get(), eq_key.get(), ncols, top_k_index_sort_enabled());
    k_cand_w25c_hist<0, 10, false><<<grid, TOPK_CAND_BLK, 0, stream>>>(
        src, eq_key.get(), head.get(), counts.get(), ncols, k);
    k_cand_w25c_threshold<0, 10, false><<<(unsigned) nrows, TOPK_CAND_BLK, 0, stream>>>(
        counts.get(), head.get(), k, eq_idx.get(), eq_key.get(), ncols, top_k_index_sort_enabled());
    k_cand_w25c_collect<<<grid, TOPK_CAND_BLK, 0, stream>>>(
        src, eq_idx.get(), eq_key.get(), head.get(), selected, counts.get(), ncols, k, top_k_index_sort_enabled());
    CUDA_CHECK(cudaGetLastError());
    top_k_index_sort(dst, nrows, k, ncols, stream, head.get(), counts.get(), sort_input.get());
}
#endif


// Each thread scans a contiguous slice; only the wave totals need extra LDS.
template <int SHIFT, int BITS, typename Count>
static __device__ __forceinline__ void top_k_w29e_threshold(
        Count * hist, int * waves, uint32_t & prefix, int & remaining) {
    constexpr int NT = 256;
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    constexpr int NW = NT / WS;
    constexpr int LOCAL = (1 << BITS) / NT;
    const int t = threadIdx.x;
    const int lane = t % WS;
    const int wave = t / WS;
    const uint32_t old_prefix = prefix;
    const int old_remaining = remaining;
    int count = 0;
#pragma unroll
    for (int j = 0; j < LOCAL; ++j) {
        count += hist[t * LOCAL + j];
    }
    int suffix = count;
#pragma unroll
    for (int off = 1; off < WS; off *= 2) {
#if defined(GGML_USE_HIP)
        const int other = __shfl_down(suffix, off, WS);
#else
        const int other = __shfl_down_sync(0xffffffff, suffix, off, WS);
#endif
        if (lane + off < WS) {
            suffix += other;
        }
    }
    if (lane == 0) {
        waves[wave] = suffix;
    }
    __syncthreads();
    int above = suffix - count;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        if (w > wave) {
            above += waves[w];
        }
    }
#pragma unroll
    for (int j = LOCAL - 1; j >= 0; --j) {
        const int bin = t * LOCAL + j;
        const int n = hist[bin];
        if (above < old_remaining && above + n >= old_remaining) {
            prefix = old_prefix | ((uint32_t) bin << SHIFT);
            remaining = old_remaining - above;
        }
        above += n;
    }
    __syncthreads();
}

// Start the first quad before column zero when the row is misaligned.
static __device__ __forceinline__ float4 top_k_fused_load(const float * x, int64_t i, int n) {
    if (i >= 0 && i + 3 < n) {
        return *reinterpret_cast<const float4 *>(x + i);
    }
    return make_float4(i >= 0 && i < n ? x[i] : 0.0f,
                       i + 1 >= 0 && i + 1 < n ? x[i + 1] : 0.0f,
                       i + 2 >= 0 && i + 2 < n ? x[i + 2] : 0.0f,
                       i + 3 >= 0 && i + 3 < n ? x[i + 3] : 0.0f);
}

template <int NT = 256>
static __global__ void __launch_bounds__(NT) top_k_radix_fused_row_wave64(
        const float * src, int * dst, int ncols, int k) {
    static_assert(NT == 256, "threshold scan requires 256 threads");
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    constexpr int NW = NT / WS;
    __shared__ uint32_t s_hist[2048];
    __shared__ int waves[NW];
    __shared__ uint32_t prefix;
    __shared__ int remaining;
    const int t = threadIdx.x;
    const float * x = src + (size_t) blockIdx.x * ncols;
    int * y = dst + (size_t) blockIdx.x * k;
    const int head = ((uintptr_t) x & 15u) / sizeof(float);
    if (t == 0) {
        prefix = 0;
        remaining = k;
    }
    uint32_t mask = 0;
    bool whole = false;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = topk_radix_shift(pass);
        const int bins = topk_radix_mask(pass) + 1;
        for (int b = t; b < bins; b += NT) {
            s_hist[b] = 0;
        }
        __syncthreads();
        const uint32_t selected = prefix;
        for (int64_t i = 4 * t - head; i < ncols; i += 4 * NT) {
            const float4 v = top_k_fused_load(x, i, ncols);
            const uint32_t key[] = { top_k_radix_key(v.x), top_k_radix_key(v.y),
                                     top_k_radix_key(v.z), top_k_radix_key(v.w) };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (i + j >= 0 && i + j < ncols && (key[j] & mask) == selected) {
                    atomicAdd(&s_hist[topk_radix_bin(key[j], pass)], 1u);
                }
            }
        }
        __syncthreads();
        if (pass == 0) top_k_w29e_threshold<21, 11>(s_hist, waves, prefix, remaining);
        if (pass == 1) top_k_w29e_threshold<10, 11>(s_hist, waves, prefix, remaining);
        if (pass == 2) top_k_w29e_threshold< 0, 10>(s_hist, waves, prefix, remaining);
        mask |= (uint32_t) (bins - 1) << shift;
        whole = s_hist[topk_radix_bin(prefix, pass)] == (uint32_t) remaining;
        __syncthreads(); // All waves must read the pivot before histogram reuse.
        if (whole) {
            break;
        }
    }

    const uint32_t threshold = prefix;
    const int ties = whole ? 0 : remaining;
    int gt_cursor = 0;
    int eq_cursor = 0;
    // Each tile has at most 1024 columns, so both counts fit in separate 16-bit fields.
    for (int64_t base = -head; base < ncols; base += 4 * NT) {
        const int64_t i = base + 4 * t;
        const float4 v = top_k_fused_load(x, i, ncols);
        const uint32_t key[] = { top_k_radix_key(v.x), top_k_radix_key(v.y),
                                 top_k_radix_key(v.z), top_k_radix_key(v.w) };
        unsigned count = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j >= 0 && i + j < ncols) {
                count += key[j] > threshold || (whole && key[j] == threshold) ? 1u :
                         key[j] == threshold ? 65536u : 0u;
            }
        }
        const unsigned scan = warp_prefix_inclusive_sum<unsigned, WS>(count);
        if (t % WS == WS - 1) {
            waves[t / WS] = (int) scan;
        }
        __syncthreads();
        unsigned before = scan - count;
        unsigned total = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < t / WS) {
                before += waves[w];
            }
            total += waves[w];
        }
        int gt = gt_cursor + (int) (before & 65535u);
        int eq = eq_cursor + (int) (before >> 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j < 0 || i + j >= ncols) {
                continue;
            }
            if (key[j] > threshold || (whole && key[j] == threshold)) {
                y[gt++] = (int) (i + j);
            } else if (key[j] == threshold && eq < ties) {
                y[k - ties + eq++] = (int) (i + j);
            }
        }
        gt_cursor += (int) (total & 65535u);
        eq_cursor += (int) (total >> 16);
        __syncthreads();
    }
}

#if defined(GGML_USE_HIP)
static bool top_k_prefill_w29e_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("GGML_HIP_TOPK_PREFILL_W29E");
        return s == nullptr || atoi(s) != 0;
    }();
    return enabled;
}

static __device__ __forceinline__ float4 top_k_w29e_load(const float * x, const int i, const int n) {
    if (i + 3 < n && ((uintptr_t) (x + i) & 15u) == 0) {
        return *reinterpret_cast<const float4 *>(x + i);
    }
    return make_float4(i < n ? x[i] : 0.0f, i + 1 < n ? x[i + 1] : 0.0f,
                      i + 2 < n ? x[i + 2] : 0.0f, i + 3 < n ? x[i + 3] : 0.0f);
}

static bool top_k_self_enabled(int64_t ncols, int64_t nrows, int64_t k) {
    if (nrows <= 32 || ncols < 16384 || ncols > INT32_MAX - 256 || (k != 512 && k != 2048)) {
        return false;
    }
    const char * enabled = getenv("GGML_HIP_TOPK_SELF_SAMPLE");
    return enabled && enabled[0] == '1' && enabled[1] == 0 &&
           ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_CDNA2;
}

// One workgroup owns a row, including recovery. No scratch allocation or host decision during graph capture.
struct top_k_self_lds {
    static constexpr int capacity = 6144;
    static constexpr int frontier_capacity = 480;
    union {
        uint32_t keys[512];
        int indices[capacity];
    };
    int frontier[frontier_capacity];
    uint32_t frontier_keys[frontier_capacity];
    union {
        int hist[256];
        uint32_t digits[256];
    };
    int waves[8];
    int count, invalid, greater, equal, remaining;
    uint32_t prefix;
};

static_assert(sizeof(top_k_self_lds) + 2 * 1032 + 20 <= 31744, "include both tie scans and radix state");

static __device__ __forceinline__ bool top_k_self_finite(float v) {
    return (__float_as_uint(v) & 0x7fffffffu) < 0x7f800000u;
}

static __device__ __forceinline__ float top_k_self_value(uint32_t key) {
    return __uint_as_float(key & 0x80000000u ? key ^ 0x80000000u : ~key);
}

// Replay the 1024-bin candidate selector in one workgroup, reusing the failed staging slab.
static __device__ void top_k_self_fallback(top_k_self_lds & s, const float * x, int * y,
                                          int ncols, int k) {
    auto key = [&](int i) { return top_k_radix_key(x[i]); };
    const int t = threadIdx.x;
    for (int i = t; i < TOPK_CAND_BINS; i += 256) {
        s.indices[i] = 0;
    }
    if (t == 0) {
        s.prefix = 0;
        s.remaining = k;
    }
    __syncthreads();
    for (int base = 0; base < ncols; base += 256) {
        const int i = base + t;
        top_k_w25c_hist_add(s.indices, i < ncols ? int(key(i) >> 22) : -1);
    }
    __syncthreads();
    top_k_w29e_threshold<22, 10>(s.indices, s.waves, s.prefix, s.remaining);
    top_k_cand_refine_22(s.digits, y, ncols, ncols, s.prefix >> 22, s.remaining, k, true,
                         key, [](int i) { return i; });
}

static __device__ void top_k_self_refine(top_k_self_lds & s, int * y, int ncols, int k) {
    const int t = threadIdx.x;
    const int n = s.count;
    auto index = [&](int i) { return s.frontier[i]; };
    auto key = [&](int i) { return s.frontier_keys[i]; };
    if (t == 0) {
        s.prefix = 0;
        s.equal = 0;
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t mask = pass == 0 ? 0u : 0xffffffffu << (shift + 8);
        const uint32_t prefix = s.prefix;
        s.hist[t] = 0;
        __syncthreads();
        for (int64_t base = 0; base < n; base += 256) {
            const int i = base + t;
            const uint32_t v = i < n ? key(i) : 0;
            top_k_w25c_hist_add(s.hist, i < n && (v & mask) == prefix ? int((v >> shift) & 255) : -1);
        }
        __syncthreads();
        if (pass == 0) top_k_w29e_threshold<24, 8>(s.hist, s.waves, s.prefix, s.remaining);
        if (pass == 1) top_k_w29e_threshold<16, 8>(s.hist, s.waves, s.prefix, s.remaining);
        if (pass == 2) top_k_w29e_threshold< 8, 8>(s.hist, s.waves, s.prefix, s.remaining);
        if (pass == 3) top_k_w29e_threshold< 0, 8>(s.hist, s.waves, s.prefix, s.remaining);
    }
    const uint32_t cut = s.prefix;
    const int rem = s.remaining;
    const int limit = s.hist[cut & 255] > rem ?
        top_k_tie_limit(n, rem, ncols, [&](int i) { return key(i) == cut ? index(i) : -1; }) : INT32_MAX;
    for (int64_t i = t; i < n; i += 256) {
        const uint32_t v = key(i);
        if (v > cut) {
            y[atomicAdd(&s.greater, 1)] = index(i);
        } else if (v == cut && index(i) <= limit) {
            const int at = atomicAdd(&s.equal, 1);
            if (at < rem) {
                y[k - rem + at] = index(i);
            }
        }
    }
}

static __global__ void __launch_bounds__(256) k_top_k_self_sample(
        const float * src, int * dst, int ncols, int k) {
    __shared__ top_k_self_lds s;
    const int t = threadIdx.x;
    const float * x = src + (size_t) blockIdx.x * ncols;
    int * y = dst + (size_t) blockIdx.x * k;

    const int samples = 16LL * ncols > 256 * k ? 512 : 256;
    const int ra = max(4, 1 + (samples * (7 * k / 4) - 1) / ncols);
    const int rk = samples * k / ncols;
    const int windows = samples / 8;
    const int stride = (ncols / 8) / windows;
    // Skip the prefix sink in the sample only. The full scan still sees every column.
    const int phase = 1 + (blockIdx.x * 17u) % (stride - 1);
    for (int i = t; i < samples; i += 256) {
        const int window = (int) ((int64_t) (i / 8) * (ncols / 8) / windows) + phase;
        s.keys[i] = top_k_radix_key(x[8 * window + i % 8]);
    }
    __syncthreads();
    for (int size = 2; size <= samples; size *= 2) {
        for (int d = size / 2; d; d /= 2) {
            for (int j = t; j < samples / 2; j += 256) {
                const int i = 2 * j - (j & (d - 1));
                const uint32_t a = s.keys[i], b = s.keys[i + d];
                s.keys[i]     = (i & size) ? min(a, b) : max(a, b);
                s.keys[i + d] = (i & size) ? max(a, b) : min(a, b);
            }
            __syncthreads();
        }
    }
    const float hi = top_k_self_value(s.keys[0]);
    const float lo = top_k_self_value(s.keys[samples - 1]);
    const float anchor = top_k_self_value(s.keys[max(1, rk) - 1]);
    const float threshold = top_k_self_value(s.keys[ra - 1]);
    const float rescue = top_k_self_value(s.keys[2 * ra - 1]);
    if (t == 0) {
        s.count = s.invalid = s.greater = 0;
        s.prefix = 0;
        s.remaining = k;
    }
    s.hist[t] = 0;
    __syncthreads();
    const float width = (hi - lo) / 256;
    const float upper = threshold + fmaxf(4 * (anchor - threshold), 8 * width);
    const float scale = upper > threshold ? 256.0f / (upper - threshold) : 0;
    if (hi > threshold && upper > threshold && scale > 0 &&
        top_k_self_finite(scale) && top_k_self_finite(hi) && top_k_self_finite(lo)) {
        auto bin = [&](float v) { return int(fminf(255.0f, fmaxf(0.0f, (v - threshold) * scale))); };
        for (int pass = 0; pass < 2; ++pass) {
            __syncthreads();
            // The rescue band is disjoint and maps into bin zero, including any original bin-zero ties.
            for (int64_t base = 0; base < ncols; base += 1024) {
                const int i = (int) min(base + 4 * t, (int64_t) ncols);
                const float4 v = top_k_w29e_load(x, i, ncols);
                const float values[4] = { v.x, v.y, v.z, v.w };
                bool take[4];
                bool invalid = false;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float f = values[j];
                    invalid |= !top_k_self_finite(f) && !top_k_is_neginf(f);
                    take[j] = i + j < ncols && (pass == 0 ? f >= threshold : f >= rescue && f < threshold);
                }
                if (invalid) {
                    atomicExch(&s.invalid, 1);
                }
                if (!__ballot(take[0] | take[1] | take[2] | take[3])) {
                    continue;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int at = top_k_w25c_reserve(&s.count, take[j]);
                    if (take[j] && at < s.capacity) {
                        const int b = bin(values[j]);
                        // Wide rows retain the full index and recompute the bin during collection.
                        s.indices[at] = ncols <= (1 << 24) ? int((uint32_t(b) << 24) | (i + j)) : i + j;
                        atomicAdd(&s.hist[b], 1);
                    }
                }
            }
            __syncthreads();
            if (s.invalid || s.count >= k || !(rescue < threshold)) {
                break;
            }
        }
        const int admitted = s.count;
        if (!s.invalid && admitted >= k && admitted <= s.capacity) {
            top_k_w29e_threshold<0, 8>(s.hist, s.waves, s.prefix, s.remaining);
            const int boundary = s.prefix;
            if (s.hist[boundary] <= s.frontier_capacity) {
                if (t == 0) {
                    s.count = 0;
                }
                __syncthreads();
                for (int base = 0; base < admitted; base += 256) {
                    const int i = base + t;
                    const uint32_t entry = i < admitted ? s.indices[i] : 0;
                    const int idx = ncols <= (1 << 24) ? entry & 0xffffffu : entry;
                    const int b = i >= admitted ? -1 : (ncols <= (1 << 24) ? int(entry >> 24) : bin(x[idx]));
                    const int out = top_k_w25c_reserve(&s.greater, b > boundary);
                    if (b > boundary) {
                        y[out] = idx;
                    } else if (b == boundary) {
                        const int at = atomicAdd(&s.count, 1);
                        s.frontier[at] = idx;
                        s.frontier_keys[at] = top_k_radix_key(x[idx]);
                    }
                }
                __syncthreads();
                top_k_self_refine(s, y, ncols, k);
                return;
            }
        }
    }
    __syncthreads();
    top_k_self_fallback(s, x, y, ncols, k);
}

static __global__ void __launch_bounds__(256) k_top_k_prefill_w29e(
        const float * __restrict__ src, int * __restrict__ dst,
        uint32_t * __restrict__ candidates, const int ncols, const int k) {
    constexpr int NT = 256;
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    constexpr int NW = NT / WS;
    __shared__ int hist[4096];
    __shared__ int waves[NW];
    __shared__ uint32_t prefix;
    __shared__ int remaining;
    __shared__ int candidate_count;
    const int t = threadIdx.x;
    const float * x = src + (size_t) blockIdx.x * ncols;
    int * y = dst + (size_t) blockIdx.x * k;
    uint32_t * keys = candidates + (size_t) blockIdx.x * ncols;
    if (t == 0) {
        prefix = 0;
        remaining = k;
        candidate_count = 0;
    }
    for (int b = t; b < 4096; b += NT) {
        hist[b] = 0;
    }
    __syncthreads();
    for (int64_t base = 0; base < ncols; base += 4 * NT) {
        const int64_t i = base + 4 * t;
        const float4 v = top_k_w29e_load(x, (int) min(i, (int64_t) ncols), ncols);
        const uint32_t key[4] = { top_k_radix_key(v.x), top_k_radix_key(v.y),
                                  top_k_radix_key(v.z), top_k_radix_key(v.w) };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            top_k_w25c_hist_add(hist, i + j < ncols ? (int) (key[j] >> 20) : -1);
        }
    }
    __syncthreads();
    top_k_w29e_threshold<20, 12>(hist, waves, prefix, remaining);
    const uint32_t initial_prefix = prefix;
    const bool whole_bucket = hist[initial_prefix >> 20] == remaining;
    if (!whole_bucket) {
        // Compact only the boundary bucket; the scratch row cannot overflow, even for all-equal inputs.
        for (int64_t base = 0; base < ncols; base += 4 * NT) {
            const int64_t i = base + 4 * t;
            const float4 v = top_k_w29e_load(x, (int) min(i, (int64_t) ncols), ncols);
            const uint32_t key[4] = { top_k_radix_key(v.x), top_k_radix_key(v.y),
                                      top_k_radix_key(v.z), top_k_radix_key(v.w) };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool take = i + j < ncols && (key[j] & 0xfff00000u) == initial_prefix;
                const int at = top_k_w25c_reserve(&candidate_count, take);
                if (take) {
                    keys[at] = key[j];
                }
            }
        }
        __syncthreads();
        for (int shift = 10; shift >= 0; shift -= 10) {
            for (int b = t; b < 1024; b += NT) {
                hist[b] = 0;
            }
            __syncthreads();
            const uint32_t selected = prefix;
            const uint32_t mask = shift == 10 ? 0xfff00000u : 0xfffffc00u;
            for (int64_t base = 0; base < candidate_count; base += NT) {
                const int64_t i = base + t;
                const uint32_t key = i < candidate_count ? keys[i] : 0;
                const int bin = i < candidate_count && (key & mask) == selected ? (int) ((key >> shift) & 1023) : -1;
                top_k_w25c_hist_add(hist, bin);
            }
            __syncthreads();
            if (shift == 10) {
                top_k_w29e_threshold<10, 10>(hist, waves, prefix, remaining);
            } else {
                top_k_w29e_threshold<0, 10>(hist, waves, prefix, remaining);
            }
        }
    }
    const uint32_t threshold = prefix;
    const int ties = whole_bucket ? 0 : remaining;
    int gt_cursor = 0;
    int eq_cursor = 0;
    // Ordered block scans make cutoff ties select the lowest column indices.
    for (int64_t base = 0; base < ncols; base += 4 * NT) {
        const int64_t i = base + 4 * t;
        const float4 v = top_k_w29e_load(x, (int) min(i, (int64_t) ncols), ncols);
        const uint32_t key[4] = { top_k_radix_key(v.x), top_k_radix_key(v.y),
                                  top_k_radix_key(v.z), top_k_radix_key(v.w) };
        unsigned count = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            count += i + j < ncols ? (key[j] > threshold || (whole_bucket && key[j] == threshold) ? 1u :
                                      (key[j] == threshold ? 65536u : 0u)) : 0u;
        }
        unsigned scan = count;
#pragma unroll
        for (int off = 1; off < WS; off *= 2) {
            const unsigned other = __shfl_up(scan, off, WS);
            if (t % WS >= off) {
                scan += other;
            }
        }
        if (t % WS == WS - 1) {
            waves[t / WS] = (int) scan;
        }
        __syncthreads();
        unsigned before = scan - count;
        unsigned total = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const unsigned n = (unsigned) waves[w];
            if (w < t / WS) {
                before += n;
            }
            total += n;
        }
        int gt = gt_cursor + (int) (before & 65535u);
        int eq = eq_cursor + (int) (before >> 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j < ncols && (key[j] > threshold || (whole_bucket && key[j] == threshold))) {
                y[gt++] = (int) (i + j);
            } else if (i + j < ncols && key[j] == threshold) {
                if (eq < ties) {
                    y[k - ties + eq] = (int) (i + j);
                }
                ++eq;
            }
        }
        gt_cursor += (int) (total & 65535u);
        eq_cursor += (int) (total >> 16);
        __syncthreads();
    }
}

static void top_k_prefill_w29e_cuda(ggml_cuda_pool & pool, const float * src, int * dst,
                                   const int ncols, const int64_t nrows, const int k, cudaStream_t stream) {
    // Bound scratch to 256 rows while keeping enough independent workgroups for MI210.
    const int64_t batch = std::min(nrows, (int64_t) 256);
    ggml_cuda_pool_alloc<uint32_t> candidates(pool, (size_t) batch * ncols);
    for (int64_t row = 0; row < nrows; row += batch) {
        const int rows = (int) std::min(batch, nrows - row);
        k_top_k_prefill_w29e<<<rows, 256, 0, stream>>>(
            src + row * ncols, dst + row * k, candidates.get(), ncols, k);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------
// WAVE 34C (GGML_HIP_QSA_W34C, default 0): W29E for block-expanded QSA scores, where the r = 4 cells of a block are
// adjacent and score the same. W29E reads all ncols scores three times; here they are read once and reduced to one
// key per quad of cells, and the later passes scan the quad keys (a quarter of the bytes, steps and barriers).
//   =1  TOP_K node only: quads come from the expanded scores
//   =2  =1, and where WAVE 33X expand is followed by its TOP_K, quads come straight from block score + mask, so the
//       [n_kv, n_tps] expanded scores are never written (ggml_cuda_top_k_w34c_fused)
//
// The output is the W29E sequence, not just the same set: the attention sums in top-k order, so order is numerics.
// Every histogram holds the same per-cell counts as in W29E (a quad adds 4), hence the same threshold, whole_bucket and
// tie count, and the ordered collection emits the same cells in the same order. Keep the 12/10/10 split: whole_bucket,
// and with it the position of the cutoff cells, depends on the width of the first digit.
// A quad whose cells differ is stored as TOPK_W34C_MIXED and its cells are read again. A uniform quad with that very
// key takes the same route, so no key value is reserved.

static constexpr uint32_t TOPK_W34C_MIXED = 0;

typedef uint32_t top_k_w34c_u4 __attribute__((vector_size(16), aligned(4), may_alias));

static __device__ __forceinline__ bool top_k_w34c_same(const top_k_w34c_u4 v) {
    return ((v[0] ^ v[1]) | (v[0] ^ v[2]) | (v[0] ^ v[3])) == 0;
}

// quad(): key of the first cell of quad q; uniform = all four cells have it. cell(): key of any one cell.
struct top_k_w34c_dense {
    const float * x;
    int           ncols;

    __device__ __forceinline__ top_k_w34c_dense row(const int u) const {
        return { x + (size_t) u*ncols, ncols };
    }
    __device__ __forceinline__ uint32_t quad(const int q, bool & uniform) const {
        const top_k_w34c_u4 v = *(const top_k_w34c_u4 *) (x + 4*(size_t) q);
        uniform = top_k_w34c_same(v);
        return top_k_radix_key(__uint_as_float(v[0]));
    }
    __device__ __forceinline__ uint32_t cell(const int c) const {
        return top_k_radix_key(x[c]);
    }
};

struct top_k_w34c_blocks {
    const float *   z;      // [B, T, S] block scores
    const int32_t * cells;  // [ncols, S]
    const float *   mask;   // [ncols, T, S]
    int             B, T, ncols;

    __device__ __forceinline__ top_k_w34c_blocks row(const int u) const {
        return { z + (size_t) u*B, cells + (size_t) (u/T)*ncols, mask + (size_t) u*ncols, B, T, ncols };
    }
    __device__ __forceinline__ uint32_t quad(const int q, bool & uniform) const {
        const top_k_w34c_u4 b = *(const top_k_w34c_u4 *) (cells + 4*(size_t) q);
        const top_k_w34c_u4 m = *(const top_k_w34c_u4 *) (mask  + 4*(size_t) q);
        uniform = top_k_w34c_same(b) && top_k_w34c_same(m);
        return top_k_radix_key(z[b[0]] + __uint_as_float(m[0]));
    }
    __device__ __forceinline__ uint32_t cell(const int c) const {
        return top_k_radix_key(z[cells[c]] + mask[c]);
    }
};

// top_k_w25c_hist_add with a weight
static __device__ __forceinline__ void top_k_w34c_hist_add(int * hist, const int bin, const int weight) {
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    const unsigned long long valid = __ballot(bin >= 0);
    if (valid == 0) {
        return;
    }
    const int leader = __ffsll(valid) - 1;
    const int first = __shfl(bin, leader, WS);
    const unsigned long long same = __ballot(bin == first);
    if ((int) (threadIdx.x % WS) == leader) {
        atomicAdd(hist + first, __popcll(same)*weight);
    }
    if (bin >= 0 && bin != first) {
        atomicAdd(hist + bin, weight);
    }
}

// one workgroup per row; quads: [ncols/4] scratch per row; ncols % 16 == 0
template <typename SRC>
static __global__ void __launch_bounds__(256) k_top_k_w34c(
        const SRC src, int * __restrict__ dst, uint32_t * __restrict__ quads, const int ncols, const int k) {
    constexpr int NT = 256;
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    constexpr int NW = NT / WS;
    __shared__ int hist[4096];
    __shared__ int waves[2*NW];
    __shared__ uint32_t prefix;
    __shared__ int remaining;
    const int t    = threadIdx.x;
    const int lane = t % WS;
    const int wave = t / WS;
    const int nq   = ncols / 4;
    const SRC x    = src.row(blockIdx.x);
    int      * y   = dst   + (size_t) blockIdx.x * k;
    uint32_t * qk  = quads + (size_t) blockIdx.x * nq;
    if (t == 0) {
        prefix = 0;
        remaining = k;
    }
    for (int b = t; b < 4096; b += NT) {
        hist[b] = 0;
    }
    __syncthreads();

    for (int base = 0; base < nq; base += 4 * NT) {
        uint32_t key[4];
        bool uniform[4];
        // issue all loads before the first use
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = base + j * NT + t;
            key[j] = 0;
            uniform[j] = true;
            if (q < nq) {
                key[j] = x.quad(q, uniform[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = base + j * NT + t;
            const bool mixed = !uniform[j];
            if (__ballot(mixed) != 0) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    top_k_w34c_hist_add(hist, mixed ? (int) (x.cell(4 * q + c) >> 20) : -1, 1);
                }
            }
            top_k_w34c_hist_add(hist, q < nq && !mixed ? (int) (key[j] >> 20) : -1, 4);
            if (q < nq) {
                qk[q] = mixed ? TOPK_W34C_MIXED : key[j];
            }
        }
    }
    __syncthreads();
    top_k_w29e_threshold<20, 12>(hist, waves, prefix, remaining);
    const bool whole_bucket = hist[prefix >> 20] == remaining;

    if (!whole_bucket) {
        for (int shift = 10; shift >= 0; shift -= 10) {
            __syncthreads();
            for (int b = t; b < 1024; b += NT) {
                hist[b] = 0;
            }
            __syncthreads();
            const uint32_t selected = prefix;
            const uint32_t mask = shift == 10 ? 0xfff00000u : 0xfffffc00u;
            for (int base = 0; base < nq; base += 4 * NT) {
                const int q = base + 4 * t;
                top_k_w34c_u4 key = { 0, 0, 0, 0 };
                if (q < nq) {
                    key = *(const top_k_w34c_u4 *) (qk + q);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool mixed = q < nq && key[j] == TOPK_W34C_MIXED;
                    if (__ballot(mixed) != 0) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const uint32_t ck = mixed ? x.cell(4 * (q + j) + c) : 0;
                            top_k_w34c_hist_add(hist, mixed && (ck & mask) == selected ? (int) ((ck >> shift) & 1023) : -1, 1);
                        }
                    }
                    const bool take = q < nq && !mixed && (key[j] & mask) == selected;
                    top_k_w34c_hist_add(hist, take ? (int) ((key[j] >> shift) & 1023) : -1, 4);
                }
            }
            __syncthreads();
            if (shift == 10) {
                top_k_w29e_threshold<10, 10>(hist, waves, prefix, remaining);
            } else {
                top_k_w29e_threshold<0, 10>(hist, waves, prefix, remaining);
            }
        }
    }

    const uint32_t threshold = prefix;
    const int ties = whole_bucket ? 0 : remaining;
    int gt_cursor = 0;
    int eq_cursor = 0;
    int side = 0;
    // Ordered block scans, as in W29E: 16 cells per thread and step, bit c of gt/eq = cell 4*q + c
    for (int base = 0; base < nq; base += 4 * NT, side ^= NW) {
        const int q = base + 4 * t;
        unsigned gt = 0;
        unsigned eq = 0;
        if (q < nq) {
            const top_k_w34c_u4 key = *(const top_k_w34c_u4 *) (qk + q);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (key[j] != TOPK_W34C_MIXED) {
                    gt |= (key[j] >  threshold ? 15u : 0u) << (4 * j);
                    eq |= (key[j] == threshold ? 15u : 0u) << (4 * j);
                } else {
#pragma unroll
                    for (int c = 4 * j; c < 4 * j + 4; ++c) {
                        const uint32_t ck = x.cell(4 * q + c);
                        gt |= (ck >  threshold ? 1u : 0u) << c;
                        eq |= (ck == threshold ? 1u : 0u) << c;
                    }
                }
            }
            if (whole_bucket) {
                gt |= eq;
                eq = 0;
            }
        }
        const unsigned count = (unsigned) __popcll(gt) | ((unsigned) __popcll(eq) << 16);
        unsigned scan = count;
#pragma unroll
        for (int off = 1; off < WS; off *= 2) {
            const unsigned other = __shfl_up(scan, off, WS);
            if (lane >= off) {
                scan += other;
            }
        }
        // Two sides: a wave still reading this step's totals cannot see the next step's, so one barrier per step is enough.
        if (lane == WS - 1) {
            waves[side + wave] = (int) scan;
        }
        __syncthreads();
        unsigned before = scan - count;
        unsigned total = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const unsigned n = (unsigned) waves[side + w];
            if (w < wave) {
                before += n;
            }
            total += n;
        }
        int gt_at = gt_cursor + (int) (before & 65535u);
        int eq_at = eq_cursor + (int) (before >> 16);
        for (; gt != 0; gt &= gt - 1) {
            y[gt_at++] = 4 * q + __ffsll((unsigned long long) gt) - 1;
        }
        for (; eq != 0 && eq_at < ties; eq &= eq - 1) {
            y[k - ties + eq_at++] = 4 * q + __ffsll((unsigned long long) eq) - 1;
        }
        gt_cursor += (int) (total & 65535u);
        eq_cursor += (int) (total >> 16);
    }
}

int ggml_cuda_top_k_w34c_mode() {
    static const int mode = [] {
        const char * s = getenv("GGML_HIP_QSA_W34C");
        return top_k_prefill_w29e_enabled() ? (s != nullptr ? atoi(s) : 2) : 0; // Wave 34C: default ON mode=2 (=0 disables)
    }();
    return mode;
}

// expanded = ADD(CONT(PERMUTE(GET_ROWS(block scores, cells))), mask): other score rows have no equal quads to exploit
static bool top_k_w34c_is_expanded(const ggml_tensor * t) {
    for (const ggml_op op : { GGML_OP_ADD, GGML_OP_CONT, GGML_OP_PERMUTE }) {
        if (t == nullptr || t->op != op) {
            return false;
        }
        t = t->src[0];
    }
    return t != nullptr && t->op == GGML_OP_GET_ROWS;
}

static void top_k_w34c_cuda(ggml_cuda_pool & pool, const float * src, int * dst,
                            const int ncols, const int64_t nrows, const int k, cudaStream_t stream) {
    // a quarter of the W29E scratch per row, so four times the rows for the same pool size
    const int64_t batch = std::min(nrows, (int64_t) 1024);
    ggml_cuda_pool_alloc<uint32_t> quads(pool, (size_t) batch * (ncols / 4));
    for (int64_t row = 0; row < nrows; row += batch) {
        const int rows = (int) std::min(batch, nrows - row);
        const top_k_w34c_dense x = { src + row * ncols, ncols };
        k_top_k_w34c<top_k_w34c_dense><<<rows, 256, 0, stream>>>(x, dst + row * k, quads.get(), ncols, k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_top_k_w34c_fused(const ggml_qsa_idxfuse_plan & p, cudaStream_t stream) {
    const top_k_w34c_blocks x = { p.scratch, (const int32_t *) p.cells->data, (const float *) p.mask->data,
                                  (int) p.B, (int) p.T, (int) p.L };
    const int rows = (int) (p.T * p.S);
    k_top_k_w34c<top_k_w34c_blocks><<<rows, 256, 0, stream>>>(x, (int *) p.topk->data, p.quads, (int) p.L, (int) p.topk->ne[0]);
    top_k_index_sort((int *) p.topk->data, rows, (int) p.topk->ne[0], (int) p.L, stream);
    CUDA_CHECK(cudaGetLastError());
}
#endif

static void top_k_cand_exact_cuda(ggml_cuda_pool & pool, const float * src, int * dst,
                                  const int ncols, const int64_t nrows, const int k, cudaStream_t stream,
                                  const bool self_sample = false) {
#if defined(GGML_USE_HIP)
    if (self_sample) {
        k_top_k_self_sample<<<(unsigned) nrows, 256, 0, stream>>>(
            src, dst, ncols, k);
        top_k_index_sort(dst, nrows, k, ncols, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (top_k_w25c_enabled()) {
        top_k_cand_w25c_cuda(pool, src, dst, ncols, nrows, k, stream);
        return;
    }
#else
    GGML_UNUSED(self_sample);
#endif
    const int target_wgs = (nrows <= 4) ? 104 : (nrows <= 8 ? 208 : 256);
    const int max_parts  = std::max(1, std::min(104, target_wgs / (int) nrows));
    const int n_part     = std::max(1, std::min(max_parts, (ncols + TOPK_CAND_BLK - 1) / TOPK_CAND_BLK));
    const int per        = (ncols + n_part - 1) / n_part;

    ggml_cuda_pool_alloc<int>      part(pool, (size_t) nrows * (size_t) n_part * TOPK_CAND_BINS);
    ggml_cuda_pool_alloc<int>      head(pool, (size_t) nrows * 5);
    ggml_cuda_pool_alloc<int>      eq_idx(pool, (size_t) nrows * (size_t) ncols);
    ggml_cuda_pool_alloc<uint32_t> eq_key(pool, (size_t) nrows * (size_t) ncols);

    k_cand_hist<false><<<dim3(n_part, (unsigned) nrows, 1), TOPK_CAND_BLK, 0, stream>>>(
        src, part.get(), ncols, per, n_part, 0.0f, 0.0f);
    k_cand_threshold_exact<<<(unsigned) nrows, TOPK_CAND_BINS, 0, stream>>>(
        part.get(), n_part, k, head.get());
    k_cand_exact_split<10, 5><<<dim3(n_part, (unsigned) nrows, 1), TOPK_CAND_BLK, 0, stream>>>(
        src, dst, head.get(), eq_idx.get(), eq_key.get(), ncols, per, k, top_k_index_sort_enabled());
    k_cand_exact_refine<<<(unsigned) nrows, TOPK_CAND_BLK, 0, stream>>>(
        src, eq_idx.get(), eq_key.get(), head.get(), dst, ncols, k, top_k_index_sort_enabled());
    top_k_index_sort(dst, nrows, k, ncols, stream);

    static int n_calls = 0;
    if (n_calls++ == 0) {
        GGML_LOG_INFO("ggml_cuda_top_k_cand: GGML_HIP_TOPK_CAND multi-CU wave64 LDS top-k ran "
                      "(call 1, ncols=%d k=%d nrows=%lld n_part=%d, %s)\n",
                      ncols, k, (long long) nrows, n_part, topk_cand_build_marker);
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    if (ggml_hip_topk_radix_fused_enabled() && k > 0 && k <= ncols && ncols <= INT32_MAX &&
        nrows > 0 && nrows <= INT32_MAX && ggml_is_contiguous(dst)) {
        top_k_radix_fused_row_wave64<256><<<(unsigned) nrows, 256, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ggml_cuda_pool & pool  = ctx.pool();
#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Switch to `DeviceSegmentedTopK` for multi-row TopK once implemented
    // https://github.com/NVIDIA/cccl/issues/6391
    // TODO: investigate if there exists a point where parallelized argsort is faster than sequential top-k
    for (int i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    // Fall back to argsort + copy
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_bitonic    = shared_mem <= max_shared_mem && ncols <= 1024;
    const int    chunk_nrows    = argsort_f32_i32_cuda_cub_chunk_nrows(src0->nb[1], nrows);

    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * chunk_nrows);
    int *                     tmp_dst = temp_dst_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        if (use_bitonic) {
            argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        } else {
            argsort_f32_i32_cuda_cub(pool, src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src0_d += ncols * iter_nrows;
        dst_d  += k     * iter_nrows;
    }
#else                             // GGML_CUDA_USE_CUB
    if (ncols > 1024 && k <= TOPK_FAST_KMAX && nrows <= 65535 && ggml_cuda_top_k_fast_enabled()) {
        top_k_fast_cuda(pool, src0_d, dst_d, (int) ncols, nrows, (int) k, stream);
        return;
    }
#if defined(GGML_USE_HIP)
    if (top_k_self_enabled(ncols, nrows, k)) {
        top_k_cand_exact_cuda(pool, src0_d, dst_d, (int) ncols, nrows, (int) k, stream, true);
        return;
    }
#endif
    if (ncols > 1024 && k > TOPK_FAST_KMAX && k <= ncols && nrows <= 32 && ggml_cuda_top_k_cand_enabled()) {
        top_k_cand_exact_cuda(pool, src0_d, dst_d, (int) ncols, nrows, (int) k, stream); // includes the index sort
        return;
    }
#if defined(GGML_USE_HIP)
    if (nrows > 32 && ncols >= 4096 && ncols <= INT32_MAX - 4 && k > 0 && k <= 4096 && k <= ncols &&
        top_k_prefill_w29e_enabled()) {
        if (ggml_cuda_top_k_w34c_mode() >= 1 && ncols % 16 == 0 && top_k_w34c_is_expanded(src0)) {
            top_k_w34c_cuda(pool, src0_d, dst_d, (int) ncols, nrows, (int) k, stream);
            top_k_index_sort(dst_d, nrows, (int) k, (int) ncols, stream);
            return;
        }
        top_k_prefill_w29e_cuda(pool, src0_d, dst_d, (int) ncols, nrows, (int) k, stream);
        top_k_index_sort(dst_d, nrows, (int) k, (int) ncols, stream);
        return;
    }
#endif
    if (ncols > 1024 && ggml_cuda_top_k_radix_enabled()) {
        top_k_radix_cuda(src0_d, dst_d, (int) ncols, nrows, (int) k, stream);
        top_k_index_sort(dst_d, nrows, (int) k, (int) ncols, stream);
        return;
    }
    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * nrows);
    int *                     tmp_dst = temp_dst_alloc.get();
    argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
    CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), nrows,
                                 cudaMemcpyDeviceToDevice, stream));
#endif
}
