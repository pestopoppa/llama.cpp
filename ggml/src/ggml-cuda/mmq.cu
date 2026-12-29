#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "mmid-tile-dispatch.h"
#include "mmq-q8-mf.cuh"

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

static const char mmid_ub_ceil_2_fix_build_marker[] __attribute__((used)) =
    "ggml-cuda: MMID-UB-CEIL-2-FIX CDNA2 tiled-Stream-K + MoE expert MMQ dispatch (GGML_HIP_MMID_TILED_SK, GGML_HIP_MMID_EXPERT_MMQ)";

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_q_case<GGML_TYPE_MXFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_q_case<GGML_TYPE_IQ1_M>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

// ====================================================================================================
// Wave 32W (GGML_HIP_MMQ_PREFILL_W32W, default ON, =0 restores the base dispatch): gfx90a Q8_0 MUL_MAT_ID prefill.
//
// mul_mat_q<Q8_0, 64, false> re-tests the packed-layout flag (stride < 0) before each of its 8 row loads, so the loads
// cannot be batched: every K step pays ~11 dependent memory round trips while the MFMA units idle. Its static Stream-K
// split also covers the padded (32 tiles/expert) grid, so one workgroup per CU gets whatever its experts happen to hold.
// w32w_mul_mat_q8_0_moe computes the same tiles with
//   - all loads of a K step batched, and issued one step ahead (also across tiles) behind the MFMA work,
//   - a split over the active tiles only, weighted by their active 16-column groups, rows innermost (L2 reuse of x and y),
//   - inactive 16-column groups skipped, and no fixup pass.
// Results are bit-identical to base + fixup: same per-element order, same fused / unfused accumulation, and tiles that
// the base grid splits along K are summed in the same two parts.
// ====================================================================================================

static bool ggml_cuda_mmq_w32w_enabled() {
#if defined(GGML_USE_HIP)
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_MMQ_PREFILL_W32W");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
#else
    return false;
#endif // defined(GGML_USE_HIP)
}

#if defined(GGML_USE_HIP)

static constexpr int W32W_I           = 128;
static constexpr int W32W_J           = 64;
static constexpr int W32W_NTHREADS    = 512;
static constexpr int W32W_GROUP       = 16;                                                        // columns per MFMA tile
static constexpr int W32W_FULL_COST   = 1 + W32W_J/W32W_GROUP;                                     // fixed + 4 column groups
static constexpr int W32W_MAX_EXPERTS = W32W_NTHREADS - 1;
static constexpr int W32W_X_STRIDE    = ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0); // 76
static constexpr int W32W_BLOCKS_ITER = 256/QK8_0;
static constexpr int W32W_Y_INTS      = sizeof(block_q8_1_mmq)/sizeof(int);                        // 36

struct alignas(16) w32w_shared {
    int tile_x[W32W_I*W32W_X_STRIDE]; // per row: 64 ints of quants, 8 float scales, padding
    int tile_y[W32W_J*W32W_Y_INTS];
    int ids   [W32W_J];
    int bounds[W32W_NTHREADS];
    int cost  [W32W_NTHREADS];        // exclusive prefix sum of the per-expert cost (one row tile)
    int start;
};
static_assert(sizeof(w32w_shared) <= 64*1024, "w32w_shared does not fit into the LDS");
static_assert(W32W_X_STRIDE % 4 == 0 && W32W_Y_INTS == 36, "unexpected tile layout");

#if defined(__gfx90a__)

// Cost of one row tile of an expert with n columns; tile jt costs 1 + its number of active 16-column groups.
static __device__ __forceinline__ int w32w_expert_cost(const int n) {
    const int r = n % W32W_J;
    return (n/W32W_J)*W32W_FULL_COST + (r > 0 ? 1 + (r + W32W_GROUP - 1)/W32W_GROUP : 0);
}

// First K block of the second part if the base Stream-K grid splits this tile along K, 0 otherwise.
// Requires ntiles >= nblocks, i.e. at most one split per tile.
static __device__ __forceinline__ uint32_t w32w_base_split(
        const uint32_t tile, const uint32_t ntiles, const uint32_t nblocks, const uint32_t nk) {
    const uint32_t b     = ((tile + 1)*nblocks - 1)/ntiles; // last base block that starts before the end of this tile
    const uint32_t bound = b*(ntiles*nk/nblocks) + b*(ntiles*nk % nblocks)/nblocks;
    const uint32_t first = tile*nk;
    return bound > first ? (bound - first) & ~uint32_t(W32W_BLOCKS_ITER - 1) : 0;
}

typedef int   w32w_i4 __attribute__((ext_vector_type(4)));
typedef float w32w_f4 __attribute__((ext_vector_type(4)));
typedef int   w32w_i2 __attribute__((ext_vector_type(2)));
typedef w32w_i4 w32w_i4_a2 __attribute__((aligned(2)));
typedef w32w_i4 w32w_i4_a4 __attribute__((aligned(4)));
typedef w32w_f4 w32w_f4_a4 __attribute__((aligned(4)));

struct w32w_cursor {
    int e, jt, it, kb;  // expert, column tile, row tile, K block
    int col_low, ncols; // of the expert
    int weight;         // start of the tile in cost space
};

static __device__ __forceinline__ int w32w_ngroups(const w32w_cursor & c) {
    return min(W32W_J, c.ncols - c.jt*W32W_J + W32W_GROUP - 1)/W32W_GROUP;
}

static __device__ __forceinline__ int w32w_uniform(const int v) {
    return __builtin_amdgcn_readfirstlane(v);
}

static __device__ __forceinline__ void w32w_load_expert(w32w_cursor & c, const w32w_shared & s) {
    c.col_low = w32w_uniform(s.bounds[c.e]);
    c.ncols   = w32w_uniform(s.bounds[c.e + 1]) - c.col_low;
}

// Next active tile, rows innermost; returns false once the tile would start at or after weight_stop.
static __device__ __forceinline__ bool w32w_advance_tile(
        w32w_cursor & c, const w32w_shared & s, const int nty, const int n_experts, const int weight_stop) {
    c.kb      = 0;
    c.weight += 1 + w32w_ngroups(c);
    if (c.weight >= weight_stop) {
        return false;
    }
    if (++c.it < nty) {
        return true;
    }
    c.it = 0;
    if (++c.jt*W32W_J < c.ncols) {
        return true;
    }
    c.jt = 0;
    do {
        if (++c.e >= n_experts) {
            return false;
        }
        w32w_load_expert(c, s);
    } while (c.ncols <= 0);
    return true;
}

// Values of one K step that are in flight between global memory and the LDS.
struct w32w_regs_x {
    w32w_i4  qs[W32W_I/32];
    uint16_t d [W32W_I/64];
    int      id;
};
struct w32w_regs_y {
    w32w_i4 v[2];
};

static __device__ __forceinline__ void w32w_fetch_x(
        w32w_regs_x & r, const char * __restrict__ x, const int32_t * __restrict__ ids_dst,
        const w32w_cursor & c, const int stride_row, const int64_t stride_expert) {
    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const char * base = x + (c.e*stride_expert + int64_t(c.it)*W32W_I*stride_row + c.kb)*int64_t(sizeof(block_q8_0));

    const uint32_t row_bytes = stride_row*sizeof(block_q8_0);
    const uint32_t off_qs = (wave*4 + lane/16)*row_bytes + ((lane % 16)/2)*sizeof(block_q8_0) + sizeof(ggml_half) + (lane % 2)*16;
    const uint32_t off_d  = (wave*8 + lane/ 8)*row_bytes +  (lane %  8)   *sizeof(block_q8_0);
#pragma unroll
    for (int n = 0; n < W32W_I/32; ++n) {
        r.qs[n] = *(const w32w_i4_a2 *) (base + n*32*int64_t(row_bytes) + off_qs);
    }
#pragma unroll
    for (int n = 0; n < W32W_I/64; ++n) {
        r.d[n] = *(const uint16_t *) (base + n*64*int64_t(row_bytes) + off_d);
    }
    r.id = ids_dst[c.col_low + c.jt*W32W_J + lane]; // ids_dst is padded by J - 1
}

static __device__ __forceinline__ void w32w_fetch_y(
        w32w_regs_y & r, const int * __restrict__ y, const w32w_cursor & c, const int half, const int ncols_y) {
    const int tid = threadIdx.y*64 + threadIdx.x;
    const int * base = y + (int64_t(ncols_y)*(c.kb/4 + half) + c.col_low + c.jt*W32W_J)*W32W_Y_INTS;
    // 64 columns * 144 bytes = 576 * 16 bytes, the last 64 are read redundantly by all waves
    r.v[0] = *(const w32w_i4_a4 *) (base + uint32_t(4*tid));
    r.v[1] = *(const w32w_i4_a4 *) (base + W32W_NTHREADS*4 + uint32_t(4*threadIdx.x));
}

static __device__ __forceinline__ void w32w_store_x(const w32w_regs_x & r, w32w_shared & s) {
    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
#pragma unroll
    for (int n = 0; n < W32W_I/32; ++n) {
        *(w32w_i4 *) (s.tile_x + (n*32 + wave*4 + lane/16)*W32W_X_STRIDE + (lane % 16)*4) = r.qs[n];
    }
#pragma unroll
    for (int n = 0; n < W32W_I/64; ++n) {
        ((float *) s.tile_x)[(n*64 + wave*8 + lane/8)*W32W_X_STRIDE + 2*MMQ_TILE_NE_K + lane % 8] =
            __half2float(*(const half *) &r.d[n]);
    }
    if (wave == 0) {
        s.ids[lane] = r.id;
    }
}

static __device__ __forceinline__ void w32w_store_y(const w32w_regs_y & r, w32w_shared & s) {
    const int tid = threadIdx.y*64 + threadIdx.x;
    *(w32w_i4 *) (s.tile_y + 4*tid) = r.v[0];
    if (threadIdx.y == 0) {
        *(w32w_i4 *) (s.tile_y + W32W_NTHREADS*4 + 4*tid) = r.v[1];
    }
}

// sum += (C*dA)*dB, fused or not. The base kernel fuses all accumulators but the last pair of columns 48..63.
static __device__ __forceinline__ float w32w_accumulate(const float sum, const float CdA, const float dB, const bool fused) {
#pragma clang fp contract(off)
    if (fused) {
        return __builtin_fmaf(CdA, dB, sum);
    }
    const float tmp = CdA*dB;
    return sum + tmp;
}

struct w32w_tile_a {
    w32w_i2 qs[MMQ_TILE_NE_K/8];
    w32w_f4 d [4];
};

// One wave computes 16 rows x 16 columns over 128 of the 256 values of a K step.
template <int group>
static __device__ __forceinline__ void w32w_vec_dot_group(const w32w_shared & s, const w32w_tile_a & A, w32w_f4 & sum) {
    constexpr int nk = MMQ_TILE_NE_K/8; // Q8_0 blocks in 128 values
    const int * yr = s.tile_y + (group*W32W_GROUP + threadIdx.x % 16)*W32W_Y_INTS;
    const w32w_f4 dB = *(const w32w_f4 *) yr;
    w32w_i2 B[nk];
    w32w_i4 C[nk];
#pragma unroll
    for (int k = 0; k < nk; ++k) {
        B[k] = *(const w32w_i2 *) (yr + 4 + 8*k + 2*(threadIdx.x/16));
    }
#pragma unroll
    for (int k = 0; k < nk; ++k) {
        C[k] = __builtin_amdgcn_mfma_i32_16x16x16i8(A.qs[k].x, B[k].x, w32w_i4{0, 0, 0, 0}, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < nk; ++k) {
        C[k] = __builtin_amdgcn_mfma_i32_16x16x16i8(A.qs[k].y, B[k].y, C[k], 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < nk; ++k) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[l] = w32w_accumulate(sum[l], float(C[k][l])*A.d[l][k], dB[k], /*fused =*/ group < 3 || l < 2);
        }
    }
}

static __device__ __forceinline__ void w32w_vec_dot(const w32w_shared & s, w32w_f4 (&sum)[W32W_J/W32W_GROUP], const int half, const int ngroups) {
    const int col4 = threadIdx.x/16;
    const int i0   = threadIdx.y*16;

    w32w_tile_a A;
#pragma unroll
    for (int k = 0; k < MMQ_TILE_NE_K/8; ++k) {
        A.qs[k] = *(const w32w_i2 *) (s.tile_x + (i0 + threadIdx.x % 16)*W32W_X_STRIDE + half*MMQ_TILE_NE_K + 2*col4 + 8*k);
    }
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        A.d[l] = *(const w32w_f4 *) (s.tile_x + (i0 + 4*col4 + l)*W32W_X_STRIDE + 2*MMQ_TILE_NE_K + 4*half);
    }

    w32w_vec_dot_group<0>(s, A, sum[0]);
    if (ngroups > 1) {
        w32w_vec_dot_group<1>(s, A, sum[1]);
        if (ngroups > 2) {
            w32w_vec_dot_group<2>(s, A, sum[2]);
            if (ngroups > 3) {
                w32w_vec_dot_group<3>(s, A, sum[3]);
            }
        }
    }
}
#endif // defined(__gfx90a__)

__launch_bounds__(W32W_NTHREADS, 1)
static __global__ void w32w_mul_mat_q8_0_moe(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        const int nk, const int nty, const int ntx, const int n_experts,
        const int stride_row_x, const int64_t stride_expert_x, const int ncols_y, const int stride_col_dst) {
#if defined(__gfx90a__)
    __shared__ w32w_shared s;

    const int lane = threadIdx.x;
    const int tid  = threadIdx.y*64 + lane;
    zero_negative_mmid_rows(ids_dst, expert_bounds, dst, nty*W32W_I, stride_col_dst);

    // Exclusive prefix sum of the expert costs, cost[n_experts] is the total.
    {
        const int low = expert_bounds[min(tid, n_experts)];
        s.bounds[tid] = low;
        __syncthreads();
        int v = tid > 0 && tid <= n_experts ? w32w_expert_cost(low - s.bounds[max(tid, 1) - 1]) : 0;
        s.cost[tid] = v;
        __syncthreads();
        for (int offset = 1; offset <= n_experts; offset *= 2) {
            const int lower = s.cost[max(tid - offset, 0)];
            v += tid >= offset ? lower : 0;
            __syncthreads();
            s.cost[tid] = v;
            __syncthreads();
        }
    }

    // This block owns the tiles that start in [weight_start, weight_stop).
    const int total        = w32w_uniform(s.cost[n_experts])*nty;
    const int weight_start = int(int64_t(total)* blockIdx.x     /gridDim.x);
    const int weight_stop  = int(int64_t(total)*(blockIdx.x + 1)/gridDim.x);
    if (weight_start >= weight_stop) {
        return;
    }
    if (tid < n_experts && s.cost[tid]*nty <= weight_start && weight_start < s.cost[min(tid + 1, n_experts)]*nty) {
        s.start = tid;
    }
    __syncthreads();

    w32w_cursor cur;
    cur.e = w32w_uniform(s.start);
    w32w_load_expert(cur, s);
    {
        const int rel  = weight_start - w32w_uniform(s.cost[cur.e])*nty;
        cur.kb     = 0;
        cur.jt     = min(rel/(W32W_FULL_COST*nty), (cur.ncols - 1)/W32W_J);
        const int rel_jt = rel - cur.jt*W32W_FULL_COST*nty;
        const int cost   = 1 + w32w_ngroups(cur);
        cur.it     = rel_jt/cost;
        cur.weight = weight_start - rel_jt + cur.it*cost;
        if (cur.weight < weight_start && !w32w_advance_tile(cur, s, nty, n_experts, weight_stop)) {
            return;
        }
    }

    const uint32_t ntiles = uint32_t(nty)*n_experts*ntx;

    w32w_regs_x rx;
    w32w_regs_y ry;
    w32w_fetch_x(rx, x, ids_dst, cur, stride_row_x, stride_expert_x);
    w32w_fetch_y(ry, y, cur, 0, ncols_y);

    const w32w_f4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
    w32w_f4 sum  [W32W_J/W32W_GROUP] = {zero, zero, zero, zero};
    w32w_f4 first[W32W_J/W32W_GROUP] = {zero, zero, zero, zero}; // first part of a tile that is split in the base grid
    int split = w32w_uniform(w32w_base_split((cur.it*n_experts + cur.e)*ntx + cur.jt, ntiles, gridDim.x, nk));

    bool more = true;
    while (more) {
        const int ngroups = w32w_ngroups(cur);

        if (split > 0 && cur.kb == split) {
#pragma unroll
            for (int g = 0; g < W32W_J/W32W_GROUP; ++g) {
                first[g] = sum[g];
                sum  [g] = zero;
            }
        }

        w32w_store_x(rx, s);
        w32w_store_y(ry, s);
        w32w_fetch_y(ry, y, cur, 1, ncols_y);
        __syncthreads();
        w32w_vec_dot(s, sum, 0, ngroups);
        __syncthreads();
        w32w_store_y(ry, s);

        // Start loading the next step, the data arrives while the second half is being computed.
        w32w_cursor next = cur;
        next.kb += W32W_BLOCKS_ITER;
        const bool tile_done = next.kb >= nk;
        if (tile_done) {
            more = w32w_advance_tile(next, s, nty, n_experts, weight_stop);
        }
        if (more) {
            w32w_fetch_x(rx, x, ids_dst, next, stride_row_x, stride_expert_x);
            w32w_fetch_y(ry, y, next, 0, ncols_y);
        }
        __syncthreads();
        w32w_vec_dot(s, sum, 1, ngroups);

        if (tile_done) {
            float * dst_tile = dst + cur.it*W32W_I + threadIdx.y*16 + (lane/16)*4;
            const int ncols  = cur.ncols - cur.jt*W32W_J;
#pragma unroll
            for (int g = 0; g < W32W_J/W32W_GROUP; ++g) {
                const int j = g*W32W_GROUP + lane % 16;
                if (j < ncols) {
                    *(w32w_f4_a4 *) (dst_tile + int64_t(s.ids[j])*stride_col_dst) = split > 0 ? sum[g] + (zero + first[g]) : sum[g];
                }
                sum[g] = zero;
            }
            if (more) {
                split = w32w_uniform(w32w_base_split((next.it*n_experts + next.e)*ntx + next.jt, ntiles, gridDim.x, nk));
            }
        }
        cur = next;
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(x, y, ids_dst, expert_bounds, dst, nk, nty, ntx, n_experts, stride_row_x, stride_expert_x, ncols_y, stride_col_dst);
    NO_DEVICE_CODE;
#endif // defined(__gfx90a__)
}

// ====================================================================================================
// Wave 33J (GGML_HIP_MMQ_MOE_W33J, default OFF, =1 replaces w32w_mul_mat_q8_0_moe): same tiles, two workgroups per CU.
//
// w32w_mul_mat_q8_0_moe holds 52 KB of LDS and 252 VGPRs, either of which limits a CU to one workgroup (2 waves per SIMD).
// Its waves also move in lockstep: two barriers per 128 values, all MFMAs of a half step first, all accumulation after.
//   - K step of 128 values. x is private to a wave, so it only passes through a small LDS window to be transposed, and its
//     scales are broadcast with DPP. y is double-buffered. 30 KB of LDS and one barrier per step.
//   - Accumulation of a column group is issued behind the MFMAs of the next one (straight-line code per group count).
//   - LDS strides of 2 (mod 32) dwords: the 16 lanes that read 8 bytes each from 16 rows / columns hit 32 different banks.
//   - The first part of a tile that the base grid splits along K waits in dst instead of in 16 VGPRs.
// Bit-identical to w32w_mul_mat_q8_0_moe: same per-element order, same fused / unfused accumulation, same K splits.
// ====================================================================================================

static bool ggml_cuda_mmq_moe_w33j_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_MMQ_MOE_W33J");
        return e == nullptr || atoi(e) != 0; // Wave 33J: default ON (=0 disables)
    }();
    return on;
}

static constexpr int W33J_WG_PER_CU   = 2;
static constexpr int W33J_BLOCKS_ITER = MMQ_TILE_NE_K*4/QK8_0; // Q8_0 blocks per K step
static constexpr int W33J_X_STRIDE    = 16 + 2;                // ints per row: 2 blocks, padding
static constexpr int W33J_Y_STRIDE    = 32 + 2;                // ints per column: 4 blocks, id, padding

struct alignas(16) w33j_tile_y {
    float d [W32W_J*4];
    int   qs[W32W_J*W33J_Y_STRIDE];
};

struct alignas(16) w33j_shared {
    w33j_tile_y y[2];
    union {
        int x   [W32W_I*W33J_X_STRIDE];
        int cost[W32W_NTHREADS];       // only used to find the first tile
    };
    int bounds[W32W_NTHREADS];
};
static_assert(W33J_WG_PER_CU*sizeof(w33j_shared) <= 64*1024, "w33j_shared is too large for the workgroups per CU");
static_assert(W33J_X_STRIDE % 32 == 18 && W33J_Y_STRIDE % 32 == 2 && W33J_BLOCKS_ITER == 4, "unexpected tile layout");

#if defined(__gfx90a__)

typedef float w33j_f2 __attribute__((ext_vector_type(2)));

// Byte offsets of a thread, computed once. Everything else that depends on the thread is not kept in the main loop: it has
// to fit into 128 VGPRs.
struct w33j_offsets {
    uint32_t x, dx, y, aux;            // global memory
    uint32_t y_wr, aux_wr, y_rd, d_rd; // w33j_tile_y
    uint32_t x_wr, x_rd;               // w33j_shared::x
    int      wave;                     // uniform

    __device__ __forceinline__ w33j_offsets(const int stride_row) {
        const uint32_t lane = threadIdx.x;
        const uint32_t tid  = threadIdx.y*64 + lane;
        const uint32_t row0 = threadIdx.y*16;
        const uint32_t row_bytes = stride_row*sizeof(block_q8_0);
        wave   = w32w_uniform(threadIdx.y);
        x      = (row0 + lane/4)*row_bytes + ((lane % 4)/2)*sizeof(block_q8_0) + sizeof(ggml_half) + (lane % 2)*16;
        dx     = (row0 + (lane/16)*4 + lane % 4)*row_bytes + ((lane % 16)/4)*sizeof(block_q8_0);
        y      = 4*((tid/8)*W32W_Y_INTS + 4 + (tid % 8)*4);
        aux    = 4*(wave < 4 ? (tid/4)*W32W_Y_INTS + tid % 4 : lane);
        y_wr   = offsetof(w33j_tile_y, qs) + 4*((tid/8)*W33J_Y_STRIDE + (tid % 8)*4);
        aux_wr = wave < 4 ? offsetof(w33j_tile_y, d) + 4*tid : offsetof(w33j_tile_y, qs) + 4*(lane*W33J_Y_STRIDE + 32);
        y_rd   = offsetof(w33j_tile_y, qs) + 4*((lane % 16)*W33J_Y_STRIDE + (lane/16)*2);
        d_rd   = offsetof(w33j_tile_y, d)  + 4*((lane % 16)*4);
        x_wr   = 4*((row0 + lane/ 4)*W33J_X_STRIDE + (lane % 4)*4);
        x_rd   = 4*((row0 + lane%16)*W33J_X_STRIDE + (lane/16)*2);
    }
};

struct w33j_regs {
    w32w_i4  x[2]; // 16 rows x 2 blocks each
    uint16_t dx;
    w32w_i4  y;
    int      aux;  // waves 0..3: scales of y, wave 4: ids
};

struct w33j_tile_a {
    w32w_i2 qs[W33J_BLOCKS_ITER];
    w33j_f2 d [W33J_BLOCKS_ITER][2]; // rows {0, 1}, {2, 3} of the 4 rows that a lane accumulates
};

// Orders the LDS accesses of the lanes of one wave. No instruction: a wave issues its LDS accesses in order.
static __device__ __forceinline__ void w33j_wave_fence() {
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
}

// Hides that an offset is constant. Otherwise the uniform part of the address is split up and added to the offset outside
// of the main loop, which takes more VGPRs than global_load with an SGPR base.
static __device__ __forceinline__ uint32_t w33j_opaque(uint32_t v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}

static __device__ __forceinline__ void w33j_fetch(
        w33j_regs & r, const w33j_offsets & o, const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const w32w_cursor & c, const int stride_row, const int64_t stride_expert, const int ncols_y) {
    const char * base_x = x + (c.e*stride_expert + int64_t(c.it)*W32W_I*stride_row + c.kb)*int64_t(sizeof(block_q8_0));
    const uint32_t off_x = w33j_opaque(o.x);
    r.x[0] = *(const w32w_i4_a2 *) (base_x + off_x);
    r.x[1] = *(const w32w_i4_a2 *) (base_x + off_x + 2*sizeof(block_q8_0));
    r.dx   = *(const uint16_t   *) (base_x + w33j_opaque(o.dx));

    const int64_t col = c.col_low + c.jt*W32W_J;
    const char * base_y = (const char *) (y + (int64_t(ncols_y)*(c.kb/4) + col)*W32W_Y_INTS);
    r.y = *(const w32w_i4_a4 *) (base_y + w33j_opaque(o.y));
    if (o.wave <= 4) {
        const char * base_aux = o.wave < 4 ? base_y : (const char *) (ids_dst + col); // ids_dst is padded by J - 1
        r.aux = *(const int *) (base_aux + w33j_opaque(o.aux));
    }
}

static __device__ __forceinline__ void w33j_store_y(const w33j_regs & r, const w33j_offsets & o, w33j_tile_y & t) {
    w32w_i2 * qs = (w32w_i2 *) ((char *) &t + o.y_wr);
    qs[0] = r.y.xy;
    qs[1] = r.y.zw;
    if (o.wave <= 4) {
        *(int *) ((char *) &t + o.aux_wr) = r.aux;
    }
}

template <int i>
static __device__ __forceinline__ float w33j_row_bcast(const float d) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(d), 0x150 + i /* row_newbcast:i */, 0xf, 0xf, true));
}

// 16 contiguous bytes per lane -> 4 bytes of row lane % 16 per lane and MFMA.
template <typename tile_a>
static __device__ __forceinline__ void w33j_transpose_qs(const w33j_regs & r, const w33j_offsets & o, w33j_shared & s, tile_a & A) {
    w32w_i2       * wr = (w32w_i2       *) ((char *) s.x + o.x_wr);
    const w32w_i2 * rd = (const w32w_i2 *) ((char *) s.x + o.x_rd);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        w33j_wave_fence();
        wr[0] = r.x[n].xy;
        wr[1] = r.x[n].zw;
        w33j_wave_fence();
        A.qs[2*n + 0] = rd[0];
        A.qs[2*n + 1] = rd[4];
    }
    w33j_wave_fence();
}

static __device__ __forceinline__ void w33j_transpose_x(const w33j_regs & r, const w33j_offsets & o, w33j_shared & s, w33j_tile_a & A) {
    w33j_transpose_qs(r, o, s, A);
    const float d = __half2float(*(const half *) &r.dx);
    A.d[0][0] = {w33j_row_bcast< 0>(d), w33j_row_bcast< 1>(d)};
    A.d[0][1] = {w33j_row_bcast< 2>(d), w33j_row_bcast< 3>(d)};
    A.d[1][0] = {w33j_row_bcast< 4>(d), w33j_row_bcast< 5>(d)};
    A.d[1][1] = {w33j_row_bcast< 6>(d), w33j_row_bcast< 7>(d)};
    A.d[2][0] = {w33j_row_bcast< 8>(d), w33j_row_bcast< 9>(d)};
    A.d[2][1] = {w33j_row_bcast<10>(d), w33j_row_bcast<11>(d)};
    A.d[3][0] = {w33j_row_bcast<12>(d), w33j_row_bcast<13>(d)};
    A.d[3][1] = {w33j_row_bcast<14>(d), w33j_row_bcast<15>(d)};
}

struct w33j_group {
    w32w_i2 B[W33J_BLOCKS_ITER];
    w32w_f4 dB;
    w32w_i4 C[W33J_BLOCKS_ITER];
};

static __device__ __forceinline__ void w33j_load_group(const w33j_tile_y & t, const w33j_offsets & o, w33j_group & q, const int g) {
    const w32w_i2 * qs = (const w32w_i2 *) ((const char *) &t + o.y_rd) + g*(W32W_GROUP*W33J_Y_STRIDE/2);
#pragma unroll
    for (int k = 0; k < W33J_BLOCKS_ITER; ++k) {
        q.B[k] = qs[4*k];
    }
    q.dB = ((const w32w_f4 *) ((const char *) &t + o.d_rd))[g*W32W_GROUP];
}

template <typename tile_a>
static __device__ __forceinline__ void w33j_mfma_group(const tile_a & A, w33j_group & q) {
#pragma unroll
    for (int k = 0; k < W33J_BLOCKS_ITER; ++k) {
        q.C[k] = __builtin_amdgcn_mfma_i32_16x16x16i8(A.qs[k].x, q.B[k].x, w32w_i4{0, 0, 0, 0}, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < W33J_BLOCKS_ITER; ++k) {
        q.C[k] = __builtin_amdgcn_mfma_i32_16x16x16i8(A.qs[k].y, q.B[k].y, q.C[k], 0, 0, 0);
    }
}

// sum += (C*dA)*dB, see w32w_accumulate.
static __device__ __forceinline__ void w33j_accumulate_group(const w33j_tile_a & A, const w33j_group & q, w33j_f2 (&sum)[2], const int g) {
#pragma clang fp contract(off)
#pragma unroll
    for (int k = 0; k < W33J_BLOCKS_ITER; ++k) {
        const w33j_f2 dB = {q.dB[k], q.dB[k]};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const w33j_f2 C   = {float(q.C[k][2*h]), float(q.C[k][2*h + 1])};
            const w33j_f2 CdA = C*A.d[k][h];
            if (g < 3 || h == 0) {
                sum[h] = __builtin_elementwise_fma(CdA, dB, sum[h]);
            } else {
                const w33j_f2 tmp = CdA*dB;
                sum[h] = sum[h] + tmp;
            }
        }
    }
}

// One wave computes 16 rows x 16*ngroups columns over 128 values.
template <int ngroups>
static __device__ __forceinline__ void w33j_vec_dot(const w33j_tile_y & t, const w33j_offsets & o, const w33j_tile_a & A, w33j_f2 (&sum)[ngroups][2]) {
    w33j_group q[ngroups];
    w33j_load_group(t, o, q[0], 0);
#pragma unroll
    for (int g = 0; g < ngroups; ++g) {
        __builtin_amdgcn_sched_barrier(0); // limits the groups in flight, all of them do not fit into the VGPRs
        w33j_mfma_group(A, q[g]);
        if (g > 0) {
            w33j_accumulate_group(A, q[g - 1], sum[g - 1], g - 1);
        }
        if (g + 1 < ngroups) {
            w33j_load_group(t, o, q[g + 1], g + 1);
        }
    }
    w33j_accumulate_group(A, q[ngroups - 1], sum[ngroups - 1], ngroups - 1);
}

struct w33j_q4k_regs {
    w33j_regs base;
    half2 dm;
};

struct w33j_q4k_tile_a {
    int qs[W33J_BLOCKS_ITER];
    float dm;
};
static_assert(sizeof(w33j_q4k_tile_a) == 5*sizeof(int), "unexpected Q4_K register tile size");
static_assert(sizeof(block_q4_K) == 144 && QK_K == 256, "unexpected Q4_K block layout");

static __device__ __forceinline__ void w33j_fetch(
        w33j_q4k_regs & r, const w33j_offsets & o, const char * __restrict__ x, const int * __restrict__ y,
        const int32_t * __restrict__ ids_dst, const w32w_cursor & c,
        const int stride_row, const int64_t stride_expert, const int ncols_y) {
    const int lane = threadIdx.x;
    const int row0 = o.wave*16;
    const block_q4_K * bx = (const block_q4_K *) x + c.e*stride_expert + int64_t(c.it)*W32W_I*stride_row + c.kb/8;
    const int half = (c.kb % 8)/4;
    const block_q4_K * bd = bx + (row0 + (lane/16)*4 + lane % 4)*int64_t(stride_row);
    const int sb = half*4 + (lane % 16)/4;
    const int sc = (uint32_t(unpack_scales_q45_K((const int *) bd->scales, sb/4    )) >> (8*(sb % 4))) & 63;
    const int m  = (uint32_t(unpack_scales_q45_K((const int *) bd->scales, sb/4 + 2)) >> (8*(sb % 4))) & 63;
    // Match load_tiles_q4_K's FP16 coefficient rounding before the FP32 affine accumulation.
    r.dm = (bd->dm*make_half2(1.0f, -1.0f))*make_half2(float(sc), float(m));
    __builtin_amdgcn_sched_barrier(0);

    const block_q4_K * bq = bx + (row0 + lane/4)*int64_t(stride_row);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const w32w_i4 raw = *(const w32w_i4_a4 *) (bq->qs + half*64 + n*32 + (lane % 2)*16);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qs = (uint32_t(raw[l]) >> (4*((lane % 4)/2))) & 0x0f0f0f0f;
            if (n == 0) {
                r.base.x[0][l] = qs;
            } else {
                r.base.x[0][l] |= qs << 4;
            }
        }
    }

    const int64_t col = c.col_low + c.jt*W32W_J;
    const char * base_y = (const char *) (y + (int64_t(ncols_y)*(c.kb/4) + col)*W32W_Y_INTS);
    r.base.y = *(const w32w_i4_a4 *) (base_y + w33j_opaque(o.y));
    if (o.wave <= 4) {
        const char * base_aux = o.wave < 4 ? base_y : (const char *) (ids_dst + col);
        r.base.aux = *(const int *) (base_aux + w33j_opaque(o.aux));
    }
}

static __device__ __forceinline__ void w33j_store_y(const w33j_q4k_regs & r, const w33j_offsets & o, w33j_tile_y & t) {
    w33j_store_y(r.base, o, t);
}

template <int k>
static __device__ __forceinline__ w32w_i4 w33j_q4k_bcast(const float dm) {
    return {__float_as_int(w33j_row_bcast<4*k + 0>(dm)), __float_as_int(w33j_row_bcast<4*k + 1>(dm)),
            __float_as_int(w33j_row_bcast<4*k + 2>(dm)), __float_as_int(w33j_row_bcast<4*k + 3>(dm))};
}

static __device__ __forceinline__ void w33j_transpose_packed_x(
        const w33j_regs & r, const w33j_offsets & o, w33j_shared & s, int (&qs)[W33J_BLOCKS_ITER]) {
    w32w_i2 * wr = (w32w_i2 *) ((char *) s.x + o.x_wr);
    const w32w_i2 * rd = (const w32w_i2 *) ((char *) s.x + o.x_rd);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        w33j_wave_fence();
        wr[0] = (r.x[0].xy >> (4*n)) & 0x0f0f0f0f;
        wr[1] = (r.x[0].zw >> (4*n)) & 0x0f0f0f0f;
        w33j_wave_fence();
        qs[2*n + 0] = rd[0].x | (rd[0].y << 4);
        qs[2*n + 1] = rd[4].x | (rd[4].y << 4);
    }
    w33j_wave_fence();
}

static __device__ __forceinline__ void w33j_transpose_x(
        const w33j_q4k_regs & r, const w33j_offsets & o, w33j_shared & s, w33j_q4k_tile_a & A) {
    w33j_transpose_packed_x(r.base, o, s, A.qs);
    A.dm = __int_as_float(*(const int *) &r.dm);
}

template <ggml_type type>
struct w33j_lut_regs {
    w33j_regs base;
    float d;
};

template <ggml_type type>
struct w33j_lut_tile_a {
    int qs[W33J_BLOCKS_ITER];
    float d;
};
static_assert(sizeof(block_iq4_xs) == 136 && QK_K == 256, "unexpected IQ4_XS block layout");
static_assert(sizeof(w33j_lut_tile_a<GGML_TYPE_IQ4_XS>) == 5*sizeof(int), "unexpected IQ4_XS register tile size");

static __device__ __forceinline__ void w33j_fetch(
        w33j_lut_regs<GGML_TYPE_IQ4_XS> & r, const w33j_offsets & o, const char * __restrict__ x, const int * __restrict__ y,
        const int32_t * __restrict__ ids_dst, const w32w_cursor & c,
        const int stride_row, const int64_t stride_expert, const int ncols_y) {
    const int lane = threadIdx.x;
    const int row0 = o.wave*16;
    const block_iq4_xs * bx = (const block_iq4_xs *) x + c.e*stride_expert + int64_t(c.it)*W32W_I*stride_row + c.kb/8;
    const int half = (c.kb % 8)/4;
    const block_iq4_xs * bd = bx + (row0 + (lane/16)*4 + lane % 4)*int64_t(stride_row);
    const int sb = half*4 + (lane % 16)/4;
    const int sc = ((bd->scales_l[sb/2] >> (4*(sb % 2))) & 15) | (((bd->scales_h >> (2*sb)) & 3) << 4);
    r.d = __half2float(bd->d)*(sc - 32);
    __builtin_amdgcn_sched_barrier(0);

    const block_iq4_xs * bq = bx + (row0 + lane/4)*int64_t(stride_row);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const w32w_i4 raw = *(const w32w_i4_a4 *) (bq->qs + half*64 + n*32 + ((lane % 4)/2)*16);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qs = (uint32_t(raw[l]) >> (4*(lane % 2))) & 0x0f0f0f0f;
            if (n == 0) {
                r.base.x[0][l] = qs;
            } else {
                r.base.x[0][l] |= qs << 4;
            }
        }
    }

    const int64_t col = c.col_low + c.jt*W32W_J;
    const char * base_y = (const char *) (y + (int64_t(ncols_y)*(c.kb/4) + col)*W32W_Y_INTS);
    r.base.y = *(const w32w_i4_a4 *) (base_y + w33j_opaque(o.y));
    if (o.wave <= 4) {
        const char * base_aux = o.wave < 4 ? base_y : (const char *) (ids_dst + col);
        r.base.aux = *(const int *) (base_aux + w33j_opaque(o.aux));
    }
}

static_assert(sizeof(block_iq4_nl) == 18 && QK4_NL == 32, "unexpected IQ4_NL block layout");
static_assert(sizeof(block_mxfp4) == 17 && QK_MXFP4 == 32, "unexpected MXFP4 block layout");

template <ggml_type type>
static __device__ __forceinline__ void w33j_fetch(
        w33j_lut_regs<type> & r, const w33j_offsets & o, const char * __restrict__ x, const int * __restrict__ y,
        const int32_t * __restrict__ ids_dst, const w32w_cursor & c,
        const int stride_row, const int64_t stride_expert, const int ncols_y) {
    static_assert(type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_MXFP4, "unexpected LUT type");
    using block = std::conditional_t<type == GGML_TYPE_IQ4_NL, block_iq4_nl, block_mxfp4>;
    const int lane = threadIdx.x;
    const int row0 = o.wave*16;
    const block * bx = (const block *) x + c.e*stride_expert + int64_t(c.it)*W32W_I*stride_row + c.kb;
    const block * bd = bx + (row0 + (lane/16)*4 + lane % 4)*int64_t(stride_row) + (lane % 16)/4;
    if constexpr (type == GGML_TYPE_IQ4_NL) {
        r.d = __half2float(bd->d);
    } else {
        r.d = ggml_cuda_e8m0_to_fp32(bd->e)*0.5f;
    }
    __builtin_amdgcn_sched_barrier(0);

    const block * bq = bx + (row0 + lane/4)*int64_t(stride_row) + (lane % 4)/2;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        w32w_i4 raw;
        // Blocks have only byte (MXFP4) or half (IQ4_NL) alignment.
        __builtin_memcpy(&raw, bq[2*n].qs, sizeof(raw));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qs = (uint32_t(raw[l]) >> (4*(lane % 2))) & 0x0f0f0f0f;
            if (n == 0) {
                r.base.x[0][l] = qs;
            } else {
                r.base.x[0][l] |= qs << 4;
            }
        }
    }

    const int64_t col = c.col_low + c.jt*W32W_J;
    const char * base_y = (const char *) (y + (int64_t(ncols_y)*(c.kb/4) + col)*W32W_Y_INTS);
    r.base.y = *(const w32w_i4_a4 *) (base_y + w33j_opaque(o.y));
    if (o.wave <= 4) {
        const char * base_aux = o.wave < 4 ? base_y : (const char *) (ids_dst + col);
        r.base.aux = *(const int *) (base_aux + w33j_opaque(o.aux));
    }
}

template <ggml_type type>
static __device__ __forceinline__ void w33j_store_y(const w33j_lut_regs<type> & r, const w33j_offsets & o, w33j_tile_y & t) {
    w33j_store_y(r.base, o, t);
}

template <ggml_type type>
static __device__ __forceinline__ void w33j_transpose_x(
        const w33j_lut_regs<type> & r, const w33j_offsets & o, w33j_shared & s, w33j_lut_tile_a<type> & A) {
    w33j_transpose_packed_x(r.base, o, s, A.qs);
    A.d = r.d;
}

template <int k, ggml_type type>
static __device__ __forceinline__ void w33j_lut_dot_block(
        const w33j_tile_y & t, const w33j_offsets & o, const w33j_lut_tile_a<type> & A,
        w33j_f2 (&sum)[2], const int g) {
    __builtin_amdgcn_sched_barrier(0);
    const w32w_i2 * qs = (const w32w_i2 *) ((const char *) &t + o.y_rd) + g*(W32W_GROUP*W33J_Y_STRIDE/2);
    const w32w_i2 B = qs[4*k];
    const int2 a = get_int_from_table_16(A.qs[k], type == GGML_TYPE_MXFP4 ? kvalues_mxfp4 : kvalues_iq4nl);
    w32w_i4 C = __builtin_amdgcn_mfma_i32_16x16x16i8(a.x, B.x, w32w_i4{0, 0, 0, 0}, 0, 0, 0);
    C = __builtin_amdgcn_mfma_i32_16x16x16i8(a.y, B.y, C, 0, 0, 0);
    const float dB = ((const float *) ((const char *) &t + o.d_rd))[g*W32W_GROUP*4 + k];
    const w32w_i4 packed = w33j_q4k_bcast<k>(A.d);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            sum[h][l] += __int_as_float(packed[2*h + l])*dB*C[2*h + l];
        }
    }
}

template <int ngroups, ggml_type type>
static __device__ __forceinline__ void w33j_vec_dot(
        const w33j_tile_y & t, const w33j_offsets & o, const w33j_lut_tile_a<type> & A, w33j_f2 (&sum)[ngroups][2]) {
#pragma unroll
    for (int g = 0; g < ngroups; ++g) {
        w33j_lut_dot_block<0>(t, o, A, sum[g], g);
        w33j_lut_dot_block<1>(t, o, A, sum[g], g);
        w33j_lut_dot_block<2>(t, o, A, sum[g], g);
        w33j_lut_dot_block<3>(t, o, A, sum[g], g);
    }
}

struct w33j_iq3s_regs {
    w33j_regs base;
    float d;
};

struct w33j_iq3s_tile_a {
    w32w_i2 qs[W33J_BLOCKS_ITER];
    float d;
};
static_assert(sizeof(block_iq3_s) == 110 && QK_K == 256, "unexpected IQ3_S block layout");

static __device__ __forceinline__ void w33j_fetch(
        w33j_iq3s_regs & r, const w33j_offsets & o, const char * __restrict__ x, const int * __restrict__ y,
        const int32_t * __restrict__ ids_dst, const w32w_cursor & c,
        const int stride_row, const int64_t stride_expert, const int ncols_y) {
    const int lane = threadIdx.x;
    const int row0 = o.wave*16;
    const block_iq3_s * bx = (const block_iq3_s *) x + c.e*stride_expert + int64_t(c.it)*W32W_I*stride_row + c.kb/8;
    const int half = (c.kb % 8)/4;
    const block_iq3_s * bd = bx + (row0 + (lane/16)*4 + lane % 4)*int64_t(stride_row);
    const int sb = half*4 + (lane % 16)/4;
    const int sc = (bd->scales[sb/2] >> (4*(sb % 2))) & 15;
    r.d = __half2float(bd->d)*(1 + 2*sc);
    __builtin_amdgcn_sched_barrier(0);

    const block_iq3_s * bq = bx + (row0 + lane/4)*int64_t(stride_row);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int k = half*128 + n*64 + (lane % 4)*16;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int g = k/4 + l;
            const int idx = bq->qs[g] | (((bq->qh[g/8] >> (g % 8)) & 1) << 8);
            const int signs = (bq->signs[g/2] >> (4*(g % 2))) & 15;
            r.base.x[n][l] = iq3s_apply_signs_hip(iq3s_grid[idx], signs);
        }
    }

    const int64_t col = c.col_low + c.jt*W32W_J;
    const char * base_y = (const char *) (y + (int64_t(ncols_y)*(c.kb/4) + col)*W32W_Y_INTS);
    r.base.y = *(const w32w_i4_a4 *) (base_y + w33j_opaque(o.y));
    if (o.wave <= 4) {
        const char * base_aux = o.wave < 4 ? base_y : (const char *) (ids_dst + col);
        r.base.aux = *(const int *) (base_aux + w33j_opaque(o.aux));
    }
}

static __device__ __forceinline__ void w33j_store_y(const w33j_iq3s_regs & r, const w33j_offsets & o, w33j_tile_y & t) {
    w33j_store_y(r.base, o, t);
}

static __device__ __forceinline__ void w33j_transpose_x(
        const w33j_iq3s_regs & r, const w33j_offsets & o, w33j_shared & s, w33j_iq3s_tile_a & A) {
    w33j_transpose_qs(r.base, o, s, A);
    A.d = r.d;
}

template <int k>
static __device__ __forceinline__ void w33j_iq3s_dot_block(
        const w33j_tile_y & t, const w33j_offsets & o, const w33j_iq3s_tile_a & A,
        w33j_f2 (&sum)[2], const int g) {
    __builtin_amdgcn_sched_barrier(0);
    const w32w_i2 * qs = (const w32w_i2 *) ((const char *) &t + o.y_rd) + g*(W32W_GROUP*W33J_Y_STRIDE/2);
    const w32w_i2 B = qs[4*k];
    w32w_i4 C = __builtin_amdgcn_mfma_i32_16x16x16i8(A.qs[k].x, B.x, w32w_i4{0, 0, 0, 0}, 0, 0, 0);
    C = __builtin_amdgcn_mfma_i32_16x16x16i8(A.qs[k].y, B.y, C, 0, 0, 0);
    const float dB = ((const float *) ((const char *) &t + o.d_rd))[g*W32W_GROUP*4 + k];
    const w32w_i4 packed = w33j_q4k_bcast<k>(A.d);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            sum[h][l] += __int_as_float(packed[2*h + l])*dB*C[2*h + l];
        }
    }
}

template <int ngroups>
static __device__ __forceinline__ void w33j_vec_dot(
        const w33j_tile_y & t, const w33j_offsets & o, const w33j_iq3s_tile_a & A, w33j_f2 (&sum)[ngroups][2]) {
#pragma unroll
    for (int g = 0; g < ngroups; ++g) {
        w33j_iq3s_dot_block<0>(t, o, A, sum[g], g);
        w33j_iq3s_dot_block<1>(t, o, A, sum[g], g);
        w33j_iq3s_dot_block<2>(t, o, A, sum[g], g);
        w33j_iq3s_dot_block<3>(t, o, A, sum[g], g);
    }
}

template <int k>
static __device__ __forceinline__ void w33j_q4k_dot_block(
        const w33j_tile_y & t, const w33j_offsets & o, const w33j_q4k_tile_a & A,
        w33j_f2 (&sum)[2], const int g) {
    __builtin_amdgcn_sched_barrier(0);
    const w32w_i2 * qs = (const w32w_i2 *) ((const char *) &t + o.y_rd) + g*(W32W_GROUP*W33J_Y_STRIDE/2);
    const w32w_i2 B = qs[4*k];
    w32w_i4 C = __builtin_amdgcn_mfma_i32_16x16x16i8(A.qs[k] & 0x0f0f0f0f, B.x, w32w_i4{0, 0, 0, 0}, 0, 0, 0);
    C = __builtin_amdgcn_mfma_i32_16x16x16i8((uint32_t(A.qs[k]) >> 4) & 0x0f0f0f0f, B.y, C, 0, 0, 0);
    const int bits = ((const int *) ((const char *) &t + o.d_rd))[g*W32W_GROUP*4 + k];
    const float2 ds = q8_1_mmq_ds4_d_dsum(*(const half2 *) &bits);
    const w32w_i4 packed = w33j_q4k_bcast<k>(A.dm);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int packed_dm = packed[2*h + l];
            const float2 dm = __half22float2(*(const half2 *) &packed_dm);
            sum[h][l] += dm.x*ds.x*C[2*h + l];
            sum[h][l] += dm.y*ds.y;
        }
    }
}

template <int ngroups>
static __device__ __forceinline__ void w33j_vec_dot(
        const w33j_tile_y & t, const w33j_offsets & o, const w33j_q4k_tile_a & A, w33j_f2 (&sum)[ngroups][2]) {
#pragma unroll
    for (int g = 0; g < ngroups; ++g) {
        w33j_q4k_dot_block<0>(t, o, A, sum[g], g);
        w33j_q4k_dot_block<1>(t, o, A, sum[g], g);
        w33j_q4k_dot_block<2>(t, o, A, sum[g], g);
        w33j_q4k_dot_block<3>(t, o, A, sum[g], g);
    }
}
#endif // defined(__gfx90a__)

// HIP passes the second launch bound on as the minimum number of waves per SIMD: 4 are both workgroups, at most 128 VGPRs.
template <ggml_type type>
static __device__ __forceinline__ void w33j_mul_mat_moe(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        const int nk, const int nty, const int ntx, const int n_experts,
        const int stride_row_x, const int64_t stride_expert_x, const int ncols_y, const int stride_col_dst, const int nblocks_base, w33j_shared & s) {
#if defined(__gfx90a__)
    const int tid = threadIdx.y*64 + threadIdx.x;
    zero_negative_mmid_rows(ids_dst, expert_bounds, dst, nty*W32W_I, stride_col_dst);

    // Exclusive prefix sum of the expert costs, cost[n_experts] is the total.
    {
        const int low = expert_bounds[min(tid, n_experts)];
        s.bounds[tid] = low;
        __syncthreads();
        int v = tid > 0 && tid <= n_experts ? w32w_expert_cost(low - s.bounds[max(tid, 1) - 1]) : 0;
        s.cost[tid] = v;
        __syncthreads();
        for (int offset = 1; offset <= n_experts; offset *= 2) {
            const int lower = s.cost[max(tid - offset, 0)];
            v += tid >= offset ? lower : 0;
            __syncthreads();
            s.cost[tid] = v;
            __syncthreads();
        }
    }

    // This block owns the tiles that start in [weight_start, weight_stop).
    const int total        = w32w_uniform(s.cost[n_experts])*nty;
    const int weight_start = int(int64_t(total)* blockIdx.x     /gridDim.x);
    const int weight_stop  = int(int64_t(total)*(blockIdx.x + 1)/gridDim.x);
    if (weight_start >= weight_stop) {
        return;
    }
    if (tid < n_experts && s.cost[tid]*nty <= weight_start && weight_start < s.cost[min(tid + 1, n_experts)]*nty) {
        s.y[0].qs[0] = tid;
    }
    __syncthreads();

    w32w_cursor cur;
    cur.e       = w32w_uniform(s.y[0].qs[0]);
    cur.kb      = 0;
    cur.col_low = w32w_uniform(s.bounds[cur.e]);
    cur.ncols   = w32w_uniform(s.bounds[cur.e + 1]) - cur.col_low;
    const int rel = weight_start - w32w_uniform(s.cost[cur.e])*nty;
    __syncthreads(); // cost and the first expert share their memory with the tiles

    // w32w_advance_tile with the bounds of this kernel
    auto advance_tile = [&](w32w_cursor & c) __attribute__((always_inline)) -> bool {
        c.kb      = 0;
        c.weight += 1 + w32w_ngroups(c);
        if (c.weight >= weight_stop) {
            return false;
        }
        if (++c.it < nty) {
            return true;
        }
        c.it = 0;
        if (++c.jt*W32W_J < c.ncols) {
            return true;
        }
        c.jt = 0;
        do {
            if (++c.e >= n_experts) {
                return false;
            }
            c.col_low = w32w_uniform(s.bounds[c.e]);
            c.ncols   = w32w_uniform(s.bounds[c.e + 1]) - c.col_low;
        } while (c.ncols <= 0);
        return true;
    };

    {
        cur.jt     = min(rel/(W32W_FULL_COST*nty), (cur.ncols - 1)/W32W_J);
        const int rel_jt = rel - cur.jt*W32W_FULL_COST*nty;
        const int cost   = 1 + w32w_ngroups(cur);
        cur.it     = rel_jt/cost;
        cur.weight = weight_start - rel_jt + cur.it*cost;
        if (cur.weight < weight_start && !advance_tile(cur)) {
            return;
        }
    }

    const uint32_t ntiles = uint32_t(nty)*n_experts*ntx;
    auto base_split = [&](const w32w_cursor & c) -> int {
        return w32w_uniform(w32w_base_split((c.it*n_experts + c.e)*ntx + c.jt, ntiles, nblocks_base, nk));
    };

    const w33j_offsets o(stride_row_x);
    std::conditional_t<type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_MXFP4, w33j_lut_regs<type>,
        std::conditional_t<type == GGML_TYPE_IQ3_S, w33j_iq3s_regs,
        std::conditional_t<type == GGML_TYPE_Q4_K, w33j_q4k_regs, w33j_regs>>> r;
    w33j_fetch(r, o, x, y, ids_dst, cur, stride_row_x, stride_expert_x, ncols_y);

    int buf  = 0;
    int more = 1; // not a bool, the compiler would keep it in a VGPR

    // K blocks [cur.kb, kb_stop) of a tile. Leaves cur at the next part or tile, whose first K step is already being loaded.
    auto run_part = [&](auto ngroups_const, const int kb_stop, const bool add_first_part) __attribute__((always_inline)) {
        constexpr int ngroups = decltype(ngroups_const)::value;
        const w32w_cursor tile = cur;

        w33j_f2 sum[ngroups][2];
#pragma unroll
        for (int g = 0; g < ngroups; ++g) {
            sum[g][0] = {0.0f, 0.0f};
            sum[g][1] = {0.0f, 0.0f};
        }

        bool part_done;
        do {
            // y[buf] was last read in the step before the previous barrier.
            w33j_tile_y & tile_y = s.y[buf];
            w33j_store_y(r, o, tile_y);
            std::conditional_t<type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_MXFP4, w33j_lut_tile_a<type>,
                std::conditional_t<type == GGML_TYPE_IQ3_S, w33j_iq3s_tile_a,
                std::conditional_t<type == GGML_TYPE_Q4_K, w33j_q4k_tile_a, w33j_tile_a>>> A;
            w33j_transpose_x(r, o, s, A);

            // Start loading the next step, the data arrives while this one is being computed.
            cur.kb   += W33J_BLOCKS_ITER;
            part_done = cur.kb >= kb_stop;
            if (cur.kb >= nk) {
                more = advance_tile(cur) ? 1 : 0;
            }
            if (more != 0) {
                w33j_fetch(r, o, x, y, ids_dst, cur, stride_row_x, stride_expert_x, ncols_y);
            }
            __syncthreads();

            w33j_vec_dot<ngroups>(tile_y, o, A, sum);
            buf ^= 1;
        } while (!part_done);

        uint32_t lane = threadIdx.x;
        __asm__ volatile("" : "+v"(lane)); // keeps the addresses below out of the main loop
        const int * ids  = s.y[buf ^ 1].qs + 32;
        float * dst_tile = dst + tile.it*W32W_I + o.wave*16 + (lane/16)*4;
        const int ncols  = tile.ncols - tile.jt*W32W_J;
#pragma unroll
        for (int g = 0; g < ngroups; ++g) {
            const int j = g*W32W_GROUP + lane % 16;
            if (j < ncols) {
                w32w_f4_a4 * p = (w32w_f4_a4 *) (dst_tile + int64_t(ids[j*W33J_Y_STRIDE])*stride_col_dst);
                w32w_f4 v = {sum[g][0].x, sum[g][0].y, sum[g][1].x, sum[g][1].y};
                if (add_first_part) {
                    const w32w_f4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
                    v = v + (zero + *p);
                }
                *p = v;
            }
        }
    };

    while (more != 0) {
        // A tile that the base grid splits along K is computed in the same two parts.
        const int  split   = base_split(cur);
        const bool second  = split > 0 && cur.kb >= split;
        const int  kb_stop = split > 0 && !second ? split : nk;
        switch (w32w_ngroups(cur)) {
            case 1:  run_part(std::integral_constant<int, 1>{}, kb_stop, second); break;
            case 2:  run_part(std::integral_constant<int, 2>{}, kb_stop, second); break;
            case 3:  run_part(std::integral_constant<int, 3>{}, kb_stop, second); break;
            default: run_part(std::integral_constant<int, 4>{}, kb_stop, second); break;
        }
    }
#else
    GGML_UNUSED_VARS(x, y, ids_dst, expert_bounds, dst, nk, nty, ntx, n_experts, stride_row_x, stride_expert_x, ncols_y, stride_col_dst, nblocks_base, s);
    NO_DEVICE_CODE;
#endif // defined(__gfx90a__)
}

__launch_bounds__(W32W_NTHREADS, W33J_WG_PER_CU*W32W_NTHREADS/64/4)
static __global__ void w33j_mul_mat_q8_0_moe(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        const int nk, const int nty, const int ntx, const int n_experts,
        const int stride_row_x, const int64_t stride_expert_x, const int ncols_y, const int stride_col_dst, const int nblocks_base) {
    __shared__ w33j_shared s;
    w33j_mul_mat_moe<GGML_TYPE_Q8_0>(x, y, ids_dst, expert_bounds, dst, nk, nty, ntx, n_experts,
        stride_row_x, stride_expert_x, ncols_y, stride_col_dst, nblocks_base, s);
}

__launch_bounds__(W32W_NTHREADS, W33J_WG_PER_CU*W32W_NTHREADS/64/4)
static __global__ void w33j_mul_mat_q4_k_moe(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        const int nk, const int nty, const int ntx, const int n_experts,
        const int stride_row_x, const int64_t stride_expert_x, const int ncols_y, const int stride_col_dst, const int nblocks_base) {
    __shared__ w33j_shared s;
    w33j_mul_mat_moe<GGML_TYPE_Q4_K>(x, y, ids_dst, expert_bounds, dst, nk, nty, ntx, n_experts,
        stride_row_x, stride_expert_x, ncols_y, stride_col_dst, nblocks_base, s);
}

__launch_bounds__(W32W_NTHREADS, W33J_WG_PER_CU*W32W_NTHREADS/64/4)
static __global__ void w33j_mul_mat_iq4_xs_moe(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        const int nk, const int nty, const int ntx, const int n_experts,
        const int stride_row_x, const int64_t stride_expert_x, const int ncols_y, const int stride_col_dst, const int nblocks_base) {
    __shared__ w33j_shared s;
    w33j_mul_mat_moe<GGML_TYPE_IQ4_XS>(x, y, ids_dst, expert_bounds, dst, nk, nty, ntx, n_experts,
        stride_row_x, stride_expert_x, ncols_y, stride_col_dst, nblocks_base, s);
}

__launch_bounds__(W32W_NTHREADS, W33J_WG_PER_CU*W32W_NTHREADS/64/4)
static __global__ void w33j_mul_mat_iq4_nl_moe(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        const int nk, const int nty, const int ntx, const int n_experts,
        const int stride_row_x, const int64_t stride_expert_x, const int ncols_y, const int stride_col_dst, const int nblocks_base) {
    __shared__ w33j_shared s;
    w33j_mul_mat_moe<GGML_TYPE_IQ4_NL>(x, y, ids_dst, expert_bounds, dst, nk, nty, ntx, n_experts,
        stride_row_x, stride_expert_x, ncols_y, stride_col_dst, nblocks_base, s);
}

__launch_bounds__(W32W_NTHREADS, W33J_WG_PER_CU*W32W_NTHREADS/64/4)
static __global__ void w33j_mul_mat_mxfp4_moe(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        const int nk, const int nty, const int ntx, const int n_experts,
        const int stride_row_x, const int64_t stride_expert_x, const int ncols_y, const int stride_col_dst, const int nblocks_base) {
    __shared__ w33j_shared s;
    w33j_mul_mat_moe<GGML_TYPE_MXFP4>(x, y, ids_dst, expert_bounds, dst, nk, nty, ntx, n_experts,
        stride_row_x, stride_expert_x, ncols_y, stride_col_dst, nblocks_base, s);
}

__launch_bounds__(W32W_NTHREADS, W33J_WG_PER_CU*W32W_NTHREADS/64/4)
static __global__ void w33j_mul_mat_iq3_s_moe(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        const int nk, const int nty, const int ntx, const int n_experts,
        const int stride_row_x, const int64_t stride_expert_x, const int ncols_y, const int stride_col_dst, const int nblocks_base) {
    __shared__ w33j_shared s;
    w33j_mul_mat_moe<GGML_TYPE_IQ3_S>(x, y, ids_dst, expert_bounds, dst, nk, nty, ntx, n_experts,
        stride_row_x, stride_expert_x, ncols_y, stride_col_dst, nblocks_base, s);
}

// Replacement for mm_ids_helper: one block per expert walks all ids, 8 tokens and one memory round trip at a time.
// Here a block handles 32 experts: ids -> one bit per (expert, token) -> popcount prefix -> every id looks up its own row.
// Outputs are identical to ggml_cuda_launch_mm_ids_helper for ids that are unique within a token.
static constexpr int W32W_IDS_NTHREADS   = 256;
static constexpr int W32W_IDS_EXPERTS    = 32;
static constexpr int W32W_IDS_SEGMENTS   = W32W_IDS_NTHREADS/W32W_IDS_EXPERTS;
static constexpr int W32W_IDS_MAX_TOKENS = 4096;
static constexpr int W32W_IDS_BATCH      = 8; // int4 loads in flight per thread

struct w32w_ids_word {
    uint32_t mask; // tokens [32*w, 32*w + 32) that use the expert
    uint32_t row;  // compact row of the first of them
};

struct w32w_ids_shared {
    w32w_ids_word words[W32W_IDS_EXPERTS][W32W_IDS_MAX_TOKENS/32];
    uint32_t      nseg [W32W_IDS_EXPERTS][W32W_IDS_SEGMENTS];
    uint32_t      nexp [W32W_IDS_EXPERTS];
    uint32_t      nlower;
};

template <int n_expert_used>
__launch_bounds__(W32W_IDS_NTHREADS, 1)
static __global__ void w32w_mm_ids(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, const int nids_dst) {
    constexpr int quads_per_token = n_expert_used/4;
    static_assert(n_expert_used % 4 == 0, "bad n_expert_used");

    __shared__ w32w_ids_shared s;

    const int tid    = threadIdx.x;
    const int e_low  = blockIdx.x*W32W_IDS_EXPERTS;
    const int e_high = min(e_low + W32W_IDS_EXPERTS, n_experts);
    const int nwords = (n_tokens + 31)/32;
    const int nquads = n_tokens*quads_per_token;

    const int e_local = tid % W32W_IDS_EXPERTS;
    const int segment = tid / W32W_IDS_EXPERTS;

    for (int w = segment; w < nwords; w += W32W_IDS_SEGMENTS) {
        s.words[e_local][w].mask = 0;
    }
    if (tid == 0) {
        s.nlower = 0;
    }
    __syncthreads();

    // The index is clamped instead of skipping the load, branches would serialize the loads.
    auto load_batch = [&](const int q0, int4 (&batch)[W32W_IDS_BATCH]) {
#pragma unroll
        for (int n = 0; n < W32W_IDS_BATCH; ++n) {
            const int q = min(q0 + n*W32W_IDS_NTHREADS, nquads - 1);
            const int32_t * p = ids + int64_t(q/quads_per_token)*si1 + 4*(q % quads_per_token);
            __builtin_memcpy(&batch[n], __builtin_assume_aligned(p, 4), sizeof(int4));
        }
    };

    uint32_t nlower = 0;
    for (int q0 = tid; q0 < nquads; q0 += W32W_IDS_BATCH*W32W_IDS_NTHREADS) {
        int4 batch[W32W_IDS_BATCH];
        load_batch(q0, batch);
#pragma unroll
        for (int n = 0; n < W32W_IDS_BATCH; ++n) {
            const int q = q0 + n*W32W_IDS_NTHREADS;
            const int it = q/quads_per_token;
            const int e4[4] = {batch[n].x, batch[n].y, batch[n].z, batch[n].w};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                nlower += q < nquads && e4[l] < e_low;
                if (q < nquads && e4[l] >= e_low && e4[l] < e_high) {
                    atomicOr(&s.words[e4[l] - e_low][it/32].mask, 1u << (it % 32));
                }
            }
        }
    }
    atomicAdd(&s.nlower, nlower);
    __syncthreads();

    if (blockIdx.x == 0 && tid < ggml_cuda_get_physical_warp_size()) {
        init_negative_mmid_maps(ids, ids_src1, ids_dst, n_tokens*n_expert_used,
            n_expert_used, si1, write_inverse, s.nlower, nids_dst);
    }

    // Compact row of each word = ids with a lower expert + tokens of this expert in lower words.
    const int seg_words = (nwords + W32W_IDS_SEGMENTS - 1)/W32W_IDS_SEGMENTS;
    const int w_low     = min( segment     *seg_words, nwords);
    const int w_high    = min((segment + 1)*seg_words, nwords);
    uint32_t n = 0;
    for (int w = w_low; w < w_high; ++w) {
        n += __popc(s.words[e_local][w].mask);
    }
    s.nseg[e_local][segment] = n;
    __syncthreads();

    uint32_t row = 0;
    uint32_t n_expert = 0;
#pragma unroll
    for (int i = 0; i < W32W_IDS_SEGMENTS; ++i) {
        const uint32_t ni = s.nseg[e_local][i];
        n_expert += ni;
        row      += i < segment ? ni : 0;
    }
    if (segment == 0) {
        s.nexp[e_local] = n_expert;
    }
    __syncthreads();

    uint32_t expert_start = s.nlower;
#pragma unroll
    for (int i = 0; i < W32W_IDS_EXPERTS; ++i) {
        const uint32_t ni = s.nexp[i];
        expert_start += i < e_local ? ni : 0;
    }
    row += expert_start;
    for (int w = w_low; w < w_high; ++w) {
        s.words[e_local][w].row = row;
        row += __popc(s.words[e_local][w].mask);
    }
    if (segment == 0 && e_low + e_local < n_experts) {
        expert_bounds[e_low + e_local] = expert_start;
        if (e_low + e_local == n_experts - 1) {
            expert_bounds[n_experts] = expert_start + n_expert;
        }
    }
    __syncthreads();

    for (int q0 = tid; q0 < nquads; q0 += W32W_IDS_BATCH*W32W_IDS_NTHREADS) {
        int4 batch[W32W_IDS_BATCH];
        load_batch(q0, batch);
#pragma unroll
        for (int n = 0; n < W32W_IDS_BATCH; ++n) {
            const int q = q0 + n*W32W_IDS_NTHREADS;
            const int it   = q/quads_per_token;
            const int slot = 4*(q % quads_per_token);
            const int e4[4] = {batch[n].x, batch[n].y, batch[n].z, batch[n].w};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                if (q >= nquads || e4[l] < e_low || e4[l] >= e_high) {
                    continue;
                }
                const w32w_ids_word word = s.words[e4[l] - e_low][it/32];
                const int i = word.row + __popc(word.mask & ((1u << (it % 32)) - 1));
                const int iex_used = slot + l;
                ids_dst[i] = it*n_expert_used + iex_used;
                // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
                if (write_inverse) {
                    ids_src1[it*n_expert_used + iex_used] = i;
                } else {
                    ids_src1[i] = it*sis1 + iex_used % nchannels_y;
                }
            }
        }
    }
}

static bool w32w_device_ok() {
    const ggml_cuda_device_info::cuda_device_info & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    return ggml_cuda_mmq_w32w_enabled() && dev.cc == GGML_CUDA_CC_CDNA2 && dev.warp_size == 64;
}

static bool w32w_launch_mm_ids(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        const int64_t n_experts, const int64_t n_tokens, const int64_t n_expert_used, const int64_t nchannels_y,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream, const int nids_dst) {
    // For few tokens the per-expert blocks of mm_ids_helper are done after a handful of iterations.
    if (!w32w_device_ok() || n_tokens < 128 || n_tokens > W32W_IDS_MAX_TOKENS) {
        return false;
    }
    const dim3 block_nums((n_experts + W32W_IDS_EXPERTS - 1)/W32W_IDS_EXPERTS, 1, 1);
    const dim3 block_dims(W32W_IDS_NTHREADS, 1, 1);
    switch (n_expert_used) {
        case  4:
            w32w_mm_ids< 4><<<block_nums, block_dims, 0, stream>>>(
                ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, nchannels_y, si1, sis1, write_inverse, nids_dst);
            return true;
        case  8:
            w32w_mm_ids< 8><<<block_nums, block_dims, 0, stream>>>(
                ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, nchannels_y, si1, sis1, write_inverse, nids_dst);
            return true;
        case 16:
            w32w_mm_ids<16><<<block_nums, block_dims, 0, stream>>>(
                ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, nchannels_y, si1, sis1, write_inverse, nids_dst);
            return true;
        default:
            return false;
    }
}

static bool w33j_q4k_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_W33J_Q4K");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// Keep sparse small-token MoE on the existing path until the crossover is measured.
static int w33j_q4k_min_t() {
    static const int n = [] {
        const char * e = getenv("GGML_HIP_W33J_Q4K_MIN_T");
        return e == nullptr || e[0] == '\0' ? 64 : std::max(1, atoi(e));
    }();
    return n;
}

static bool w33j_iq4xs_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_W33J_IQ4XS");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// Keep sparse small-token MoE on the existing path until the crossover is measured.
static int w33j_iq4xs_min_t() {
    static const int n = [] {
        const char * e = getenv("GGML_HIP_W33J_IQ4XS_MIN_T");
        return e == nullptr || e[0] == '\0' ? 64 : std::max(1, atoi(e));
    }();
    return n;
}

static bool w33j_iq3s_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_W33J_IQ3S");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// Keep sparse small-token MoE on the existing path until the crossover is measured.
static int w33j_iq3s_min_t() {
    static const int n = [] {
        const char * e = getenv("GGML_HIP_W33J_IQ3S_MIN_T");
        return e == nullptr || e[0] == '\0' ? 64 : std::max(1, atoi(e));
    }();
    return n;
}

static bool w33j_iq4nl_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_W33J_IQ4NL");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// Keep sparse small-token MoE on the existing path until the crossover is measured.
static int w33j_iq4nl_min_t() {
    static const int n = [] {
        const char * e = getenv("GGML_HIP_W33J_IQ4NL_MIN_T");
        return e == nullptr || e[0] == '\0' ? 64 : std::max(1, atoi(e));
    }();
    return n;
}

static bool w33j_mxfp4_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_W33J_MXFP4");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// Keep sparse small-token MoE on the existing path until the crossover is measured.
static int w33j_mxfp4_min_t() {
    static const int n = [] {
        const char * e = getenv("GGML_HIP_W33J_MXFP4_MIN_T");
        return e == nullptr || e[0] == '\0' ? 64 : std::max(1, atoi(e));
    }();
    return n;
}

static bool w32w_launch_mul_mat_q(const mmq_args & args, cudaStream_t stream) {
    const bool q4k = args.type_x == GGML_TYPE_Q4_K;
    const bool iq3s = args.type_x == GGML_TYPE_IQ3_S;
    const bool iq4xs = args.type_x == GGML_TYPE_IQ4_XS;
    const bool iq4nl = args.type_x == GGML_TYPE_IQ4_NL;
    const bool mxfp4 = args.type_x == GGML_TYPE_MXFP4;
    if (!w32w_device_ok() || (args.type_x != GGML_TYPE_Q8_0 && !q4k && !iq3s && !iq4xs && !iq4nl && !mxfp4) || args.ids_dst == nullptr ||
            args.expert_bounds == nullptr || args.J_best != W32W_J ||
            (q4k && (!w33j_q4k_enabled() || args.ncols_max < w33j_q4k_min_t() ||
                     reinterpret_cast<uintptr_t>(args.x) % 4 != 0)) ||
            // IQ3_S only for sparse MoE (e.g. Q38FN, E = 512); dense expert counts such as E = 16 stay on the existing path.
            (iq3s && (!w33j_iq3s_enabled() || args.nchannels_y < 128 || args.ncols_max < w33j_iq3s_min_t() ||
                       reinterpret_cast<uintptr_t>(args.x) % 2 != 0)) ||
            (iq4xs && (!w33j_iq4xs_enabled() || args.ncols_max < w33j_iq4xs_min_t() ||
                        reinterpret_cast<uintptr_t>(args.x) % 4 != 0)) ||
            (iq4nl && (!w33j_iq4nl_enabled() || args.ncols_max < w33j_iq4nl_min_t() ||
                        reinterpret_cast<uintptr_t>(args.x) % 2 != 0)) ||
            (mxfp4 && (!w33j_mxfp4_enabled() || args.ncols_max < w33j_mxfp4_min_t())) ||
            ggml_mmid_tile_dispatch_detail::mmid_cdna2_tiled_sk_enabled()) {
        return false;
    }
    if (args.nrows_x % W32W_I != 0 || args.ncols_x % (W32W_BLOCKS_ITER*QK8_0) != 0 || args.stride_row_x <= 0 ||
            args.nchannels_x != args.nchannels_y || args.nchannels_x <= 0 || args.nchannels_x > W32W_MAX_EXPERTS ||
            args.nsamples_x != 1 || args.nsamples_y != 1) {
        return false;
    }
    const int64_t nblocks = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm; // same grid as the base Stream-K launch
    const int64_t nk      = args.ncols_x/QK8_0;
    const int64_t nty     = args.nrows_x/W32W_I;
    const int64_t ntx     = (args.ncols_max + W32W_J - 1)/W32W_J;
    const int64_t ntiles  = nty*ntx*args.nchannels_y;
    const int64_t max_row_offset = W32W_I*args.stride_row_x*(int64_t) (iq3s ? sizeof(block_iq3_s) : iq4xs ? sizeof(block_iq4_xs) : iq4nl ? sizeof(block_iq4_nl) :
        mxfp4 ? sizeof(block_mxfp4) : q4k ? sizeof(block_q4_K) : sizeof(block_q8_0));
    if (ntiles < nblocks || ntiles*nk >= (1 << 30) || (ntiles + 1)*nblocks >= INT_MAX || max_row_offset >= INT_MAX ||
            nty*W32W_FULL_COST*(args.ncols_dst/W32W_GROUP + 2*args.nchannels_y) >= INT_MAX) {
        return false;
    }
    const dim3 block_dims(64, W32W_NTHREADS/64, 1);
    if (iq3s) {
        const dim3 block_nums_iq3s(W33J_WG_PER_CU*nblocks, 1, 1);
        w33j_mul_mat_iq3_s_moe<<<block_nums_iq3s, block_dims, 0, stream>>>(
            args.x, args.y, args.ids_dst, args.expert_bounds, args.dst, nk, nty, ntx, args.nchannels_y,
            args.stride_row_x, args.stride_channel_x, args.ncols_y, args.nrows_dst, nblocks);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (iq4xs) {
        const dim3 block_nums_iq4xs(W33J_WG_PER_CU*nblocks, 1, 1);
        w33j_mul_mat_iq4_xs_moe<<<block_nums_iq4xs, block_dims, 0, stream>>>(
            args.x, args.y, args.ids_dst, args.expert_bounds, args.dst, nk, nty, ntx, args.nchannels_y,
            args.stride_row_x, args.stride_channel_x, args.ncols_y, args.nrows_dst, nblocks);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (iq4nl) {
        const dim3 block_nums_iq4nl(W33J_WG_PER_CU*nblocks, 1, 1);
        w33j_mul_mat_iq4_nl_moe<<<block_nums_iq4nl, block_dims, 0, stream>>>(
            args.x, args.y, args.ids_dst, args.expert_bounds, args.dst, nk, nty, ntx, args.nchannels_y,
            args.stride_row_x, args.stride_channel_x, args.ncols_y, args.nrows_dst, nblocks);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (mxfp4) {
        const dim3 block_nums_mxfp4(W33J_WG_PER_CU*nblocks, 1, 1);
        w33j_mul_mat_mxfp4_moe<<<block_nums_mxfp4, block_dims, 0, stream>>>(
            args.x, args.y, args.ids_dst, args.expert_bounds, args.dst, nk, nty, ntx, args.nchannels_y,
            args.stride_row_x, args.stride_channel_x, args.ncols_y, args.nrows_dst, nblocks);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (q4k) {
        const dim3 block_nums_q4k(W33J_WG_PER_CU*nblocks, 1, 1);
        w33j_mul_mat_q4_k_moe<<<block_nums_q4k, block_dims, 0, stream>>>(
            args.x, args.y, args.ids_dst, args.expert_bounds, args.dst, nk, nty, ntx, args.nchannels_y,
            args.stride_row_x, args.stride_channel_x, args.ncols_y, args.nrows_dst, nblocks);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (ggml_cuda_mmq_moe_w33j_enabled()) {
        const dim3 block_nums_w33j(W33J_WG_PER_CU*nblocks, 1, 1);
        w33j_mul_mat_q8_0_moe<<<block_nums_w33j, block_dims, 0, stream>>>(
            args.x, args.y, args.ids_dst, args.expert_bounds, args.dst, nk, nty, ntx, args.nchannels_y,
            args.stride_row_x, args.stride_channel_x, args.ncols_y, args.nrows_dst, nblocks);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    const dim3 block_nums(nblocks, 1, 1);
    w32w_mul_mat_q8_0_moe<<<block_nums, block_dims, 0, stream>>>(
        args.x, args.y, args.ids_dst, args.expert_bounds, args.dst, nk, nty, ntx, args.nchannels_y,
        args.stride_row_x, args.stride_channel_x, args.ncols_y, args.nrows_dst);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // defined(GGML_USE_HIP)

bool ggml_cuda_mmq_scratch_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MMQ_SCRATCH_REUSE");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool mmq_select_J(const ggml_type type, const int64_t ne01, const int64_t ncols_opt, const int cc, const size_t smpbo,
        int & J_best, int & nthreads_best) {
    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);
    J_best        = 0;
    nthreads_best = 0;
    int ntiles_J_best = INT_MAX;
    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }
        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }
        const int ntiles_x = (ncols_opt + config.J - 1) / config.J;
        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            nthreads_best = config.nthreads;
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best > 0;
}

bool ggml_cuda_mmq_compute_scratch_layout(
        int cc, size_t smpbo,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        size_t & off_ids_dst, size_t & off_exp_bounds, size_t & off_q8_1, size_t & total_bytes, int & J_best) {
    if (!src0 || !src1 || !dst || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (ids != nullptr) {
        if (src1->ne[3] != 1 || src1->nb[2] % src1->nb[1] != 0 || dst->nb[2] % dst->nb[1] != 0 ||
            ids->nb[0] != ggml_element_size(ids) || dst->ne[1] != ids->ne[0]) {
            return false;
        }
    }
    const int64_t ncols_opt = ids ? src1->ne[2] : src1->ne[1];
    int nthreads_best = 0;
    if (!mmq_select_J(src0->type, src0->ne[1], ncols_opt, cc, smpbo, J_best, nthreads_best)) {
        return false;
    }
    const bool use_native_fp4 = blackwell_mma_available(cc) && (src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4);
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const size_t src1_load_chunk_size = (size_t) nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        off_ids_dst    = 0;
        off_exp_bounds = 0;
        off_q8_1       = 0;
        const size_t nbytes_q8_1 = (size_t) src1->ne[3] * src1->ne[2] * src1->ne[1] * ne10_padded * y_block_size / y_values_per_block
            + src1_q8_1_padding;
        total_bytes = GGML_PAD(nbytes_q8_1, 256);
        return true;
    }
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows   = src1->ne[2] * n_expert_used;
    const int64_t ids_fixup_padding = ((src1->ne[2] + J_best - 1)/J_best)*J_best + J_best - 1;
    const size_t  ids_dst_bytes = GGML_PAD((size_t) (ne_get_rows + ids_fixup_padding) * sizeof(int32_t), 256);
    const size_t  exp_bytes     = GGML_PAD((size_t) (src0->ne[2] + 1) * sizeof(int32_t), 256);
    const size_t  q8_1_bytes    = GGML_PAD((size_t) src1->ne[2] * n_expert_used * ne10_padded * y_block_size / y_values_per_block
        + src1_q8_1_padding, 256);
    off_ids_dst    = 0;
    off_exp_bounds = ids_dst_bytes;
    off_q8_1       = ids_dst_bytes + exp_bytes;
    total_bytes    = off_q8_1 + q8_1_bytes;
    return true;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const bool fuse_glu) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    // DTREE-0-Q8MF-PACKED-CONSUMERS: a negative row stride tells the Q8_0 tile loader the weight is in the in-place
    // packed [tile][k-stage][64 rows][272 B] layout (2D, no ids only).
    const bool q8ip_packed = !ids && ggml_cuda_q8ip_is_stage(src0);   // stage layout only (q8wp never reaches MMQ)
    GGML_ASSERT(!q8ip_packed || (ne02 == 1 && ne03 == 1));
    if (q8ip_packed) {
        static std::atomic<int64_t> n_calls{0};
        if (n_calls.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8ip: packed-layout MMQ ran (call 1, n=%lld)\n", (long long) ne11);
        }
    }
    const int64_t s01 = (q8ip_packed ? -1 : 1) * (int64_t) (src0->nb[1] / ts_src0);
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    const bool use_native_fp4 = blackwell_mma_available(cc) && (src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4);
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    // Tile width selection hoisted from mul_mat_q_switch_J so the src1 padding can be sized against it
    // (upstream fc9ce6b9d). This tree has no prec_src1 / RDNA ncols_opt: optimize against ne11 (dense) or ne12 (MoE),
    // which equals the ncols_max the old switch_J used.
    int J_best        = 0;
    int nthreads_best = 0;
    {
        const int64_t ncols_opt = ids ? ne12 : ne11;

        int ntiles_J_best = INT_MAX;

        for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
            const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc);
            if (config.type == GGML_TYPE_COUNT) {
                continue;
            }

            if (mmq_get_nbytes_shared(config, cc) > smpbo) {
                continue;
            }

            const int ntiles_x = (ncols_opt + config.J - 1) / config.J;

            if (ntiles_x < ntiles_J_best) {
                J_best = J;
                nthreads_best = config.nthreads;
                ntiles_J_best = ntiles_x;
            }
        }
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    // C26-MMQ-SCRATCH (#31898 add_scratch): check if graph_optimize reserved a shared scratch tensor for sibling MMQ / MMQ_MMID nodes
    const ggml_backend_cuda_context::mmq_scratch_plan * splan = nullptr;
    if (!fuse_glu && ctx.curr_stream_no == 0 && ctx.stream_context().concurrent_events.empty() && !ctx.mmq_scratch_map.empty()) {
        auto it = ctx.mmq_scratch_map.find(dst);
        if (it != ctx.mmq_scratch_map.end() && it->second.scratch != nullptr && it->second.scratch->data != nullptr &&
            it->second.is_mmid == (ids != nullptr) && it->second.J_best == J_best &&
            ggml_nbytes(it->second.scratch) >= it->second.total_bytes) {
            const uintptr_t s0 = (uintptr_t) it->second.scratch->data, s1p = s0 + ggml_nbytes(it->second.scratch);
            const uintptr_t d0 = (uintptr_t) dst->data,                d1p = d0 + ggml_nbytes(dst);
            if (!(s0 < d1p && d0 < s1p)) {
                splan = &it->second;
            }
        }
    }

    if (!ids) {
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1_pool;
        char * src1_q8_1_ptr = nullptr;
        bool need_quant = true;
        if (splan != nullptr && splan->off_q8_1 + nbytes_src1_q8_1 <= splan->total_bytes) {
            src1_q8_1_ptr = (char *) splan->scratch->data + splan->off_q8_1;
            if (ctx.mmq_scratch_ready.count(splan->scratch) > 0) {
                need_quant = false;
                static std::atomic<uint64_t> n_dense_hits{0};
                if (n_dense_hits.fetch_add(1) == 0) {
                    GGML_LOG_INFO("mmq_scratch_reuse: C26-MMQ-SCRATCH reused dense MMQ q8_1 (#31898 add_scratch, ne00=%lld, ne11=%lld)\n",
                        (long long) ne00, (long long) ne11);
                }
            }
        } else {
            src1_q8_1_pool.alloc(ctx.pool(), nbytes_src1_q8_1);
            src1_q8_1_ptr = src1_q8_1_pool.get();
        }

        if (need_quant) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1_d, nullptr, src1_q8_1_ptr, src0->type, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else if (fuse_glu) {
                quantize_glu_mmq_q8_1_cuda(src1, nullptr, src1_q8_1_ptr, src0->type, ne10_padded,
                                           ne11, ne12, ne13, stream);
            } else {
                quantize_mmq_q8_1_cuda(src1_d, nullptr, src1_q8_1_ptr, src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
            if (splan != nullptr) {
                ctx.mmq_scratch_ready.insert(splan->scratch);
            }
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1_ptr, nullptr, nullptr, dst_d,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ne1, J_best};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    // Stream-K fixup reads the tile's IDs before rejecting an empty expert tile.
    const int64_t nids_dst = ne_get_rows + ((ne12 + J_best - 1)/J_best)*J_best + J_best - 1;
    GGML_ASSERT(ne1 == n_expert_used);

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;

    ggml_cuda_pool_alloc<int32_t> ids_src1_pool;
    ggml_cuda_pool_alloc<int32_t> ids_dst_pool;
    ggml_cuda_pool_alloc<int32_t> expert_bounds_pool;
    ggml_cuda_pool_alloc<char>    src1_q8_1_pool;

    int32_t * ids_dst_ptr       = nullptr;
    int32_t * expert_bounds_ptr = nullptr;
    char *    src1_q8_1_ptr     = nullptr;
    bool      need_prep         = true;

    if (splan != nullptr && splan->off_q8_1 + nbytes_src1_q8_1 <= splan->total_bytes) {
        ids_dst_ptr       = (int32_t *) ((char *) splan->scratch->data + splan->off_ids_dst);
        expert_bounds_ptr = (int32_t *) ((char *) splan->scratch->data + splan->off_exp_bounds);
        src1_q8_1_ptr     = (char *)    splan->scratch->data + splan->off_q8_1;
        if (ctx.mmq_scratch_ready.count(splan->scratch) > 0) {
            need_prep = false;
            static std::atomic<uint64_t> n_mmid_hits{0};
            if (n_mmid_hits.fetch_add(1) == 0) {
                fprintf(stderr, "mmq_scratch_reuse: C26-MMQ-SCRATCH reused MMQ_MMID q8_1+ids_dst+expert_bounds (#31898 add_scratch, ne00=%lld, ne12=%lld, n_exp=%lld)\n",
                    (long long) ne00, (long long) ne12, (long long) ne02);
                GGML_LOG_INFO("mmq_scratch_reuse: C26-MMQ-SCRATCH reused MMQ_MMID q8_1+ids_dst+expert_bounds (#31898 add_scratch, ne00=%lld, ne12=%lld, n_exp=%lld)\n",
                    (long long) ne00, (long long) ne12, (long long) ne02);
            }
        }
    } else {
        // Preserve C21 pool allocation order & lifetime (ids_src1 -> ids_dst -> expert_bounds -> src1_q8_1)
        // when no sibling scratch plan is active so pool slots never ping-pong between ids_src1 and ids_dst.
        ids_src1_pool.alloc(ctx.pool(), ne_get_rows);
        ids_dst_pool.alloc(ctx.pool(), nids_dst);
        expert_bounds_pool.alloc(ctx.pool(), ne02 + 1);
        src1_q8_1_pool.alloc(ctx.pool(), nbytes_src1_q8_1);
        ids_dst_ptr       = ids_dst_pool.get();
        expert_bounds_ptr = expert_bounds_pool.get();
        src1_q8_1_ptr     = src1_q8_1_pool.get();
    }

    if (need_prep) {
        if (ids_src1_pool.get() == nullptr) {
            ids_src1_pool.alloc(ctx.pool(), ne_get_rows);
        }
        int32_t * ids_src1_ptr = ids_src1_pool.get();
        // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
        // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
        const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

        {
            GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
            const int si1  = ids->nb[1] / ggml_element_size(ids);
            const int sis1 = nb12 / nb11;

#if defined(GGML_USE_HIP)
            if (!w32w_launch_mm_ids((const int32_t *) ids->data, ids_src1_ptr, ids_dst_ptr, expert_bounds_ptr,
                    ne02, ne12, n_expert_used, ne11, si1, sis1, /*write_inverse =*/ dedup_bcast, stream, nids_dst))
#endif // defined(GGML_USE_HIP)
            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1_ptr, ids_dst_ptr, expert_bounds_ptr,
                ne02, ne12, n_expert_used, ne11, si1, sis1, /*write_inverse =*/ dedup_bcast, stream, nids_dst);
            CUDA_CHECK(cudaGetLastError());
        }

        const int64_t ne11_flat = ne12*n_expert_used;
        const int64_t ne12_flat = 1;
        const int64_t ne13_flat = 1;

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;

            if (dedup_bcast) {
                // quantize each token once, scatter its block to all n_expert_used slots
                if (use_native_fp4) {
                    quantize_scatter_mmq_fp4_cuda(src1_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10,
                                            /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
                } else {
                    quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10,
                                            /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
                }
            } else if (use_native_fp4) {
                quantize_mmq_fp4_cuda(src1_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            } else if (fuse_glu) {
                quantize_glu_mmq_q8_1_cuda(src1, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10_padded,
                                           ne11_flat, ne12_flat, ne13_flat, stream);
            } else {
                quantize_mmq_q8_1_cuda(src1_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10, s11, s12, s13,
                                       ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        if (splan != nullptr) {
            ctx.mmq_scratch_ready.insert(splan->scratch);
        }
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1_ptr, ids_dst_ptr, expert_bounds_ptr, dst_d,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ne12, J_best};

#if defined(GGML_USE_HIP)
    if (w32w_launch_mul_mat_q(args, stream)) {
        return;
    }
#endif // defined(GGML_USE_HIP)
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}

bool ggml_cuda_iq1m_mmq_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_IQ1M_MMQ");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return enabled;
}

static int64_t ggml_cuda_cdna2_dense_mmq_max_n() {
    static const int64_t max_n = []() -> int64_t {
        const char * env = std::getenv("GGML_HIP_MMQ_MAX_N");
        if (env == nullptr) {
            return 512;
        }
        char * end = nullptr;
        errno = 0;
        const auto n = std::strtoll(env, &end, 10);
        return errno == 0 && end != env && *end == '\0' && n >= 0 ? n : 512;
    }();
    return max_n;
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            mmq_supported = true;
            break;
        case GGML_TYPE_IQ1_M:
            // AK-IQ1M-GFX90A-MMQ-AND-Q10-IQK-1: GGML_HIP_IQ1M_MMQ (default 1; =0 restores the stock non-MMQ fallback).
            mmq_supported = ggml_cuda_iq1m_mmq_enabled() && !(n_experts >= 32 && ne11 <= 16);
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        return false;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (GGML_CUDA_CC_IS_CDNA2(cc) && n_experts == 0) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_IQ1_S:
                case GGML_TYPE_IQ1_M:
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                case GGML_TYPE_IQ3_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= ggml_cuda_cdna2_dense_mmq_max_n();
                default:
                    break;
            }
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (ggml_mmid_tile_dispatch_detail::mmid_cdna2_should_use_mmq_for_experts(
                ne11, n_experts, ggml_mmid_tile_dispatch_detail::mmid_cdna2_expert_mmq_enabled())) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10) lacks native dp4a, loses to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA) {
        return n_experts > 0;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}
