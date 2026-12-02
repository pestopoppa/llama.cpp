#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        // DTREE-A: ties go to the lowest index (the host greedy rule), independent of the lane order
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
                const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
                if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

static __global__ void argmax_f32_stage1(
        const float * __restrict__ x,
        float * __restrict__       part_val,
        int32_t * __restrict__     part_idx,
        const int64_t              ncols,
        const int                  n_splits) {
    const int     split = (int) blockIdx.x;
    const int64_t row   = (int64_t) blockIdx.y;
    const float * rowx  = x + row * ncols;

    const int64_t n4 = ncols >> 2;
    const int64_t c0 = (n4 * split) / n_splits;
    const int64_t c1 = (n4 * (split + 1)) / n_splits;

    float maxval = -FLT_MAX;
    int   argmax = -1;

    const float4 * rowx4 = (const float4 *) rowx;
    for (int64_t c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
        const float4  v    = rowx4[c];
        const int32_t base = (int32_t) (c << 2);
        if (v.x > maxval) { maxval = v.x; argmax = base + 0; }
        if (v.y > maxval) { maxval = v.y; argmax = base + 1; }
        if (v.z > maxval) { maxval = v.z; argmax = base + 2; }
        if (v.w > maxval) { maxval = v.w; argmax = base + 3; }
    }

    if (split == n_splits - 1) {
        for (int64_t col = (n4 << 2) + threadIdx.x; col < ncols; col += blockDim.x) {
            const float val = rowx[col];
            if (val > maxval || (val == maxval && (argmax < 0 || (int) col < argmax))) {
                maxval = val;
                argmax = (int) col;
            }
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 256 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }
        __syncthreads();
        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            } else {
                maxval = -FLT_MAX;
                argmax = -1;
            }
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
                const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
                if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        const int64_t out_idx = row * n_splits + split;
        part_val[out_idx] = maxval;
        part_idx[out_idx] = argmax;
    }
}

static __global__ void argmax_f32_stage2(
        const float * __restrict__   part_val,
        const int32_t * __restrict__ part_idx,
        int32_t * __restrict__       dst,
        const int                    n_splits) {
    const int64_t row = (int64_t) blockIdx.x;
    const int     tid = (int) threadIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    if (tid < n_splits) {
        const int64_t off = row * n_splits + tid;
        maxval = part_val[off];
        argmax = part_idx[off];
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    if (n_warps > 1) {
        __shared__ float shared_maxval[2];
        __shared__ int   shared_argmax[2];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }
        __syncthreads();
        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            } else {
                maxval = -FLT_MAX;
                argmax = -1;
            }
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
                const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
                if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    // WAVE 22B-1 / WAVE 24A: Multi-WG vectorized float4 argmax for large vocab / small batch
    // (cuts 248,320-vocab M=1 argmax from ~102 us on 1 CU to ~9 us across 60 CUs, bit-exact tie-breaking).
    // Allow ne00 % 4 != 0 when nrows == 1 (e.g. Inkling-2 vocab) since row 0 is 16B-aligned and stage1 handles the scalar tail.
    if (ne00 >= 16384 && ne00 <= INT32_MAX && nrows > 0 && nrows <= 64 &&
        ((ne00 & 3) == 0 || nrows == 1) && (((uintptr_t) src0_d) & 15u) == 0) {
        const int n_splits = std::min<int>(64, std::max<int>(2, (int) (ne00 / 4096)));
        ggml_cuda_pool_alloc<float>   part_val(ctx.pool(), (size_t) nrows * (size_t) n_splits);
        ggml_cuda_pool_alloc<int32_t> part_idx(ctx.pool(), (size_t) nrows * (size_t) n_splits);
        argmax_f32_stage1<<<dim3((unsigned) n_splits, (unsigned) nrows, 1), dim3(256, 1, 1), 0, stream>>>(
            src0_d, part_val.get(), part_idx.get(), ne00, n_splits);
        argmax_f32_stage2<<<dim3((unsigned) nrows, 1, 1), dim3(64, 1, 1), 0, stream>>>(
            part_val.get(), part_idx.get(), dst_d, n_splits);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}
