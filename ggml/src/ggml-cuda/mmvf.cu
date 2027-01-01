#include "ggml.h"
#include "common.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "convert.cuh"

#include "mmvf-cdna-m1.cuh"

// WAVE 19B (GGML_HIP_MMVF_CDNA_M1=1): 1-wave64 zero-LDS zero-barrier 16B-vectorized M=1 GEMV for CDNA2.
template <typename T, int U = 1>
__launch_bounds__(64, 8)
static __global__ void mul_mat_vec_f_cdna_m1(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int64_t stride_row) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int row  = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const T * x_row = x + (int64_t) row * stride_row;
    float sum = mmvf_cdna_m1_row_dot<T, U>(x_row, y, ncols, lane);

    sum = warp_reduce_sum<64, true>(sum);
    if (lane == 0) {
        dst[row] = sum;
    }
#else
    GGML_UNUSED_VARS(x, y, dst, ncols, stride_row);
    NO_DEVICE_CODE;
#endif
}

// WAVE 25A: Twin M=1 GEMV (flat grid n0+n1, zero wasted WGs) fusing two adjacent small-N M=1 GEMVs (bit-exact).
template <typename T, int U = 1>
__launch_bounds__(64, 8)
static __global__ void mul_mat_vec_f_cdna_m1_pair(
        const T * __restrict__ x0, const int64_t stride0, const int n0,
        const float * __restrict__ y0, float * __restrict__ dst0,
        const T * __restrict__ x1, const int64_t stride1, const int n1,
        const float * __restrict__ y1, float * __restrict__ dst1,
        const int ncols) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int gid   = (int) blockIdx.x;
    const bool is1  = gid >= n0;
    const int row   = is1 ? (gid - n0) : gid;
    if (is1 && row >= n1) {
        return;
    }
    const T *     x_base = is1 ? x1      : x0;
    const int64_t stride = is1 ? stride1 : stride0;
    const float * y      = is1 ? y1      : y0;
    float *       dst    = is1 ? dst1    : dst0;

    const int lane = (int) threadIdx.x;
    const T * x_row = x_base + (int64_t) row * stride;
    float sum = mmvf_cdna_m1_row_dot<T, U>(x_row, y, ncols, lane);

    sum = warp_reduce_sum<64, true>(sum);
    if (lane == 0) {
        dst[row] = sum;
    }
#else
    GGML_UNUSED_VARS(x0, stride0, n0, y0, dst0, x1, stride1, n1, y1, dst1, ncols);
    NO_DEVICE_CODE;
#endif
}

// GGML_HIP_MMVF_CDNA_F16_M1 (default ON): CDNA2 F16 M=1 GEMV with F32 accumulation, one wave64 per output element, no LDS.
// grid = [rows, channels, samples], so grouped projections (DS41F MLA wo_a: one src0/src1 channel per head group) are one
// launch. Each lane reads 8 consecutive columns per step; U steps are loaded back-to-back, so ncols = 4096 costs 2 round
// trips to memory with U = 4. Live registers at U = 4: 16 (x) + 32 (y) + addressing, inside the 64 VGPRs of __launch_bounds__(64, 8).
template <int U>
__launch_bounds__(64, 8)
static __global__ void mul_mat_vec_f16_cdna_m1(
        const half * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, const int ncols, const int64_t stride_row,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t stride_sample_x,  const int64_t stride_sample_y,  const int64_t stride_sample_dst) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int64_t row     = blockIdx.x;
    const int64_t channel = blockIdx.y;
    const int64_t sample  = blockIdx.z;
    const int     lane    = (int) threadIdx.x;

    const uint4  * x8 = (const uint4  *) (x + int64_t(sample)*stride_sample_x + int64_t(channel)*stride_channel_x + int64_t(row)*stride_row);
    const float4 * y4 = (const float4 *) (y + int64_t(sample)*stride_sample_y + int64_t(channel)*stride_channel_y);

    const int n8 = ncols >> 3;

    float sum = 0.0f;
    auto mad8 = [&](const uint4 xv, const float4 y0, const float4 y1) {
        const float2 h0 = __half22float2(*reinterpret_cast<const half2 *>(&xv.x));
        const float2 h1 = __half22float2(*reinterpret_cast<const half2 *>(&xv.y));
        const float2 h2 = __half22float2(*reinterpret_cast<const half2 *>(&xv.z));
        const float2 h3 = __half22float2(*reinterpret_cast<const half2 *>(&xv.w));
        sum = fmaf(h0.x, y0.x, fmaf(h0.y, y0.y, fmaf(h1.x, y0.z, fmaf(h1.y, y0.w, sum))));
        sum = fmaf(h2.x, y1.x, fmaf(h2.y, y1.y, fmaf(h3.x, y1.z, fmaf(h3.y, y1.w, sum))));
    };

    int k0 = 0;
    for (; k0 + 64*U <= n8; k0 += 64*U) {
        uint4  xv[U];
        float4 y0[U];
        float4 y1[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int k = k0 + 64*u + lane;
            xv[u] = x8[k];
            y0[u] = y4[2*k + 0];
            y1[u] = y4[2*k + 1];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            mad8(xv[u], y0[u], y1[u]);
        }
    }
    for (; k0 < n8; k0 += 64) {
        const int k = k0 + lane;
        if (k < n8) {
            mad8(x8[k], y4[2*k + 0], y4[2*k + 1]);
        }
    }

    sum = warp_reduce_sum<64, true>(sum);
    if (lane == 0) {
        dst[int64_t(sample)*stride_sample_dst + int64_t(channel)*stride_channel_dst + row] = sum;
    }
#else
    GGML_UNUSED_VARS(x, y, dst, ncols, stride_row, stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst);
    NO_DEVICE_CODE;
#endif
}

// WAVE 6G (GGML_HIP_MMVF_WAVE6G, default ON): CDNA2 multi-column (ncols_dst = 2..8) GEMV.
// Bit-exact mirror of mul_mat_vec_f<T, float, ncols_dst, 128> (no ids/fusion, 1 channel/sample): same thread->col2
// mapping, same per-column FMA order, same 2-wave DPP reduce + LDS pair add. The generic loop issues one 8B x load +
// ncols_dst 8B y loads and then waits vmcnt(0) every iteration (ncols/256 serialized HBM round trips: 8 for K=2048);
// here U iterations' loads are issued back-to-back before the first FMA so a row costs ~ceil(niter/U) round trips.
template <typename T, int ncols_dst, int U>
__launch_bounds__(128, 4)
static __global__ void mul_mat_vec_f_cdna_mt(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols2, const int64_t stride_row, const int stride_col_y2, const int stride_col_dst) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    using raw_t = std::conditional_t<std::is_same_v<T, float>, float2, std::conditional_t<std::is_same_v<T, half>, half2, int>>;
    constexpr int block_size = 128;
    constexpr int warp_size  = 64;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    const raw_t  * x2 = (const raw_t *) (x + (int64_t) row * stride_row);
    const float2 * y2 = (const float2 *) y;

    float sumf[ncols_dst] = {0.0f};

    for (int c0 = tid; c0 < ncols2; c0 += U*block_size) {
        raw_t  xr[U];
        float2 yr[U][ncols_dst];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            // past-the-end slots re-load c0 (always valid) and are skipped in the FMA loop: no predicated loads.
            const int col2 = c0 + u*block_size < ncols2 ? c0 + u*block_size : c0;
            xr[u] = x2[col2];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                yr[u][j] = y2[int64_t(j)*stride_col_y2 + col2];
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (c0 + u*block_size >= ncols2) {
                continue;
            }
            float2 tmpx;
            if constexpr (std::is_same_v<T, float>) {
                tmpx = xr[u];
            } else if constexpr (std::is_same_v<T, half>) {
                tmpx = __half22float2(xr[u]);
            } else {
                tmpx.x = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&xr[u])[0]);
                tmpx.y = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&xr[u])[1]);
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                ggml_cuda_mad(sumf[j], tmpx.x, yr[u][j].x);
                ggml_cuda_mad(sumf[j], tmpx.y, yr[u][j].y);
            }
        }
    }

    __shared__ float buf_iw[2*ncols_dst];
    const int w = tid / warp_size;
    const int l = tid % warp_size;
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, true>(sumf[j]);
        if (l == 0) {
            buf_iw[w * ncols_dst + j] = sumf[j];
        }
    }
    __syncthreads();
    if (tid >= ncols_dst) {
        return;
    }
    dst[int64_t(tid)*stride_col_dst + row] = buf_iw[tid] + buf_iw[ncols_dst + tid];
#else
    GGML_UNUSED_VARS(x, y, dst, ncols2, stride_row, stride_col_y2, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

// WAVE 32L (GGML_HIP_MMVF_W32L, default ON): K=2048 GEMV with one wave64 CTA per output element, no LDS / barrier.
// Must return the bits of mul_mat_vec_f_cdna_mt, including WHERE THAT KERNEL ROUNDS. ggml_cuda_mad is "acc += v*u" and
// the HIP default -ffp-contract=fast leaves fusing to the backend: for F32 the SLP vectorizer pairs the last two columns
// into v_pk_mul_f32 + v_pk_add_f32 (two roundings) while the other columns become v_fmac_f32 (one rounding).
// The bit mask holds the unfused steps of a lane chain (step = 2*u + component). ROCm 6.2 / clang 18, gfx90a:
//   F32  ncols_dst 3..8: columns ncols_dst-2 and ncols_dst-1 unfused in all 16 steps, other columns fused
//   F32  ncols_dst 2   : column 1 unfused in step 1 only, column 0 fused
//   BF16 ncols_dst 2..8: all columns fused
// Re-derive the table from the ISA when the compiler, the HIP FP flags or mul_mat_vec_f_cdna_mt change.
static constexpr uint32_t MMVF_W32L_FUSED    = 0x0000u;
static constexpr uint32_t MMVF_W32L_UNFUSED  = 0xFFFFu;
static constexpr uint32_t MMVF_W32L_T2_COL1  = 0x0002u;

template <bool unfused>
static __device__ __forceinline__ float mmvf_w32l_mad(const float acc, const float v, const float u) {
    if constexpr (unfused) {
#pragma clang fp contract(off)
        const float p = v*u;
        return acc + p;
    } else {
        return __builtin_fmaf(v, u, acc);
    }
}

// Both 128-thread lane chains (tid = lane, lane + 64) of mul_mat_vec_f_cdna_mt for one output element.
template <typename T, uint32_t unfused_steps>
static __device__ __forceinline__ float mmvf_w32l_dot(const T * __restrict__ x_row, const float * __restrict__ y, const int lane) {
    using raw_t = std::conditional_t<std::is_same_v<T, float>, float2, int>;
    const raw_t  * x2 = (const raw_t *) x_row;
    const float2 * y2 = (const float2 *) y;
    raw_t  xr[2][8];
    float2 yr[2][8];
    // The unfused chain needs product temporaries: its last load pair is issued after step 0 to stay within 64 VGPRs.
    constexpr int n_first = unfused_steps == MMVF_W32L_UNFUSED ? 7 : 8;
    auto load = [&](const int u) {
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const int k = lane + 64*w + 128*u;
            xr[w][u] = x2[k];
            yr[w][u] = y2[k];
        }
    };
#pragma unroll
    for (int u = 0; u < n_first; ++u) {
        load(u);
    }
    float sum[2] = {0.0f, 0.0f};
    auto step = [&](auto iu) {
        constexpr int u = decltype(iu)::value;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            float2 xv;
            if constexpr (std::is_same_v<T, float>) {
                xv = xr[w][u];
            } else {
                xv.x = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&xr[w][u])[0]);
                xv.y = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&xr[w][u])[1]);
            }
            sum[w] = mmvf_w32l_mad<((unfused_steps >> (2*u + 0)) & 1u) != 0>(sum[w], xv.x, yr[w][u].x);
            sum[w] = mmvf_w32l_mad<((unfused_steps >> (2*u + 1)) & 1u) != 0>(sum[w], xv.y, yr[w][u].y);
        }
    };
    step(std::integral_constant<int, 0>{});
    if constexpr (n_first == 7) {
        load(7);
    }
    step(std::integral_constant<int, 1>{});
    step(std::integral_constant<int, 2>{});
    step(std::integral_constant<int, 3>{});
    step(std::integral_constant<int, 4>{});
    step(std::integral_constant<int, 5>{});
    step(std::integral_constant<int, 6>{});
    step(std::integral_constant<int, 7>{});
    sum[0] = warp_reduce_sum<64, true>(sum[0]);
    sum[1] = warp_reduce_sum<64, true>(sum[1]);
    return sum[0] + sum[1];
}

// Columns >= tail_col use tail_steps, the others are fully fused. blockIdx.y is uniform, so the branch is scalar.
template <typename T, bool single_column, uint32_t tail_steps = MMVF_W32L_FUSED>
__launch_bounds__(64, 8)
static __global__ void mul_mat_vec_f_cdna_w32l(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst, const int tail_col) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int row  = (int) blockIdx.x;
    const int col  = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    const T * x_row = x + (int64_t) row * stride_row;
    y   += (int64_t) col * stride_col_y;
    dst += (int64_t) col * stride_col_dst;
    float sum;
    if constexpr (single_column) {
        constexpr int U = std::is_same_v<T, float> ? 8 : 4;
        sum = warp_reduce_sum<64, true>(mmvf_cdna_m1_row_dot<T, U>(x_row, y, 2048, lane));
    } else if constexpr (tail_steps == MMVF_W32L_FUSED) {
        sum = mmvf_w32l_dot<T, MMVF_W32L_FUSED>(x_row, y, lane);
    } else if (col >= tail_col) {
        sum = mmvf_w32l_dot<T, tail_steps>(x_row, y, lane);
    } else {
        sum = mmvf_w32l_dot<T, MMVF_W32L_FUSED>(x_row, y, lane);
    }
    if (lane == 0) {
        dst[row] = sum;
    }
    GGML_UNUSED(tail_col);
#else
    GGML_UNUSED_VARS(x, y, dst, stride_row, stride_col_y, stride_col_dst, tail_col);
    NO_DEVICE_CODE;
#endif
}

#if defined(GGML_USE_HIP)
static bool ggml_hip_mmvf_w32l_enabled() {
    static const bool en = []() {
        const char * v = getenv("GGML_HIP_MMVF_W32L");
        return v == nullptr || atoi(v) != 0;
    }();
    return en;
}

static bool ggml_hip_mmvf_wave6g_enabled() {
    static const bool en = []() {
        const char * v = getenv("GGML_HIP_MMVF_WAVE6G");
        return v == nullptr || atoi(v) != 0;
    }();
    return en;
}

// V142-F32-SSM-AB-OCCUPANCY-1 (GGML_HIP_MMVF_SMALL_M, default ON): CDNA2 small-nrows F32 split-K float4 GEMV.
// Small-N F32 projections (Qwen3.x ssm_alpha/ssm_beta [K=5120, N=48]) launch only N CTAs on 104 CUs; split K into
// k_splits slices -> grid (k_splits, nrows) = >= 192 CTAs. Stage 1 writes FP32 partials to pool scratch, stage 2 sums
// them in fixed split order (deterministic, no atomics). All math in FP32.
#define MMVF_SMALL_M_BLOCK 256
template <int ncols_dst>
__launch_bounds__(MMVF_SMALL_M_BLOCK, 1)
static __global__ void mul_mat_vec_f32_small_m_splitk(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ partials,
        const int ncols4, const int split_len4, const int64_t stride_row, const int64_t stride_col_y) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int split = (int) blockIdx.x;
    const int row   = (int) blockIdx.y;
    const int nrows = (int) gridDim.y;
    const int tid   = (int) threadIdx.x;

    const int k_beg = split * split_len4;
    const int k_end = min(k_beg + split_len4, ncols4);

    const float4 * x4 = (const float4 *) (x + (int64_t) row * stride_row);
    const float4 * y4 = (const float4 *) y;

    float acc[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        acc[c] = 0.0f;
    }
    for (int k = k_beg + tid; k < k_end; k += MMVF_SMALL_M_BLOCK) {
        const float4 xv = x4[k];
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const float4 yv = y4[(int64_t) c * (stride_col_y / 4) + k];
            acc[c] = fmaf(xv.x, yv.x, acc[c]);
            acc[c] = fmaf(xv.y, yv.y, acc[c]);
            acc[c] = fmaf(xv.z, yv.z, acc[c]);
            acc[c] = fmaf(xv.w, yv.w, acc[c]);
        }
    }

    constexpr int nwarps = MMVF_SMALL_M_BLOCK / 64;
    __shared__ float red[nwarps][ncols_dst];
    const int warp = tid / 64;
    const int lane = tid % 64;
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        acc[c] = warp_reduce_sum<64>(acc[c]);
    }
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            red[warp][c] = acc[c];
        }
    }
    __syncthreads();
    if (tid < ncols_dst) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            s += red[w][tid];
        }
        partials[((int64_t) split * nrows + row) * ncols_dst + tid] = s;
    }
#else
    GGML_UNUSED_VARS(x, y, partials, ncols4, split_len4, stride_row, stride_col_y);
    NO_DEVICE_CODE;
#endif
}

__launch_bounds__(64, 1)
static __global__ void mul_mat_vec_f32_small_m_reduce(
        const float * __restrict__ partials, float * __restrict__ dst,
        const int nrows, const int ncols_dst, const int k_splits, const int64_t stride_col_dst) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= int64_t(nrows) * ncols_dst) {
        return;
    }
    const int row = idx / ncols_dst;
    const int col = idx % ncols_dst;
    float s = 0.0f;
    for (int sp = 0; sp < k_splits; ++sp) {
        s += partials[((int64_t) sp * nrows + row) * ncols_dst + col];
    }
    dst[(int64_t) col * stride_col_dst + row] = s;
#else
    GGML_UNUSED_VARS(partials, dst, nrows, ncols_dst, k_splits, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

static bool ggml_hip_mmvf_small_m_enabled() {
    static const bool en = []() {
        const char * v = getenv("GGML_HIP_MMVF_SMALL_M");
        return v == nullptr || atoi(v) != 0;
    }();
    return en;
}

static void ggml_hip_mmvf_small_m_launch(
        ggml_backend_cuda_context & ctx, const float * x, const float * y, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst) {
    // Smallest k_splits in {2,4,8} with nrows*k_splits >= 192, capped so each split has >= 64 float4 (256 floats).
    const int ncols4 = (int) (ncols / 4);
    int k_splits = 2;
    while (k_splits < 8 && nrows * k_splits < 192 && ncols4 / (k_splits * 2) >= 64) {
        k_splits *= 2;
    }
    const int split_len4 = (ncols4 + k_splits - 1) / k_splits;

    ggml_cuda_pool_alloc<float> partials(ctx.pool(), (size_t) k_splits * nrows * ncols_dst);

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("GGML_HIP_MMVF_SMALL_M: active (F32 split-K float4: K=%lld N=%lld M=%lld k_splits=%d grid=%lld)\n",
            (long long) ncols, (long long) nrows, (long long) ncols_dst, k_splits, (long long) (nrows * k_splits));
    }

    cudaStream_t stream = ctx.stream();
    const dim3 grid1((unsigned) k_splits, (unsigned) nrows, 1);
    const dim3 block1(MMVF_SMALL_M_BLOCK, 1, 1);
    float * p = partials.get();
    switch (ncols_dst) {
        case 1: mul_mat_vec_f32_small_m_splitk<1><<<grid1, block1, 0, stream>>>(x, y, p, ncols4, split_len4, stride_row, stride_col_y); break;
        case 2: mul_mat_vec_f32_small_m_splitk<2><<<grid1, block1, 0, stream>>>(x, y, p, ncols4, split_len4, stride_row, stride_col_y); break;
        case 3: mul_mat_vec_f32_small_m_splitk<3><<<grid1, block1, 0, stream>>>(x, y, p, ncols4, split_len4, stride_row, stride_col_y); break;
        case 4: mul_mat_vec_f32_small_m_splitk<4><<<grid1, block1, 0, stream>>>(x, y, p, ncols4, split_len4, stride_row, stride_col_y); break;
        case 5: mul_mat_vec_f32_small_m_splitk<5><<<grid1, block1, 0, stream>>>(x, y, p, ncols4, split_len4, stride_row, stride_col_y); break;
        case 6: mul_mat_vec_f32_small_m_splitk<6><<<grid1, block1, 0, stream>>>(x, y, p, ncols4, split_len4, stride_row, stride_col_y); break;
        case 7: mul_mat_vec_f32_small_m_splitk<7><<<grid1, block1, 0, stream>>>(x, y, p, ncols4, split_len4, stride_row, stride_col_y); break;
        case 8: mul_mat_vec_f32_small_m_splitk<8><<<grid1, block1, 0, stream>>>(x, y, p, ncols4, split_len4, stride_row, stride_col_y); break;
        default: GGML_ABORT("fatal error");
    }
    const int64_t nout = nrows * ncols_dst;
    mul_mat_vec_f32_small_m_reduce<<<(nout + 63) / 64, 64, 0, stream>>>(
        p, dst, (int) nrows, (int) ncols_dst, k_splits, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
static void ggml_hip_mmvf_cdna_mt_launch(
        const T * x, const float * y, float * dst, const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst, cudaStream_t stream) {
    const dim3 grid((unsigned) nrows, 1, 1);
    const dim3 block(128, 1, 1);
    const int ncols2 = (int) (ncols / 2);
    const int sy2    = (int) (stride_col_y / 2);
    const int sd     = (int) stride_col_dst;
    switch (ncols_dst) {
        case 2: mul_mat_vec_f_cdna_mt<T, 2, 8><<<grid, block, 0, stream>>>(x, y, dst, ncols2, stride_row, sy2, sd); break;
        case 3: mul_mat_vec_f_cdna_mt<T, 3, 8><<<grid, block, 0, stream>>>(x, y, dst, ncols2, stride_row, sy2, sd); break;
        case 4: mul_mat_vec_f_cdna_mt<T, 4, 8><<<grid, block, 0, stream>>>(x, y, dst, ncols2, stride_row, sy2, sd); break;
        case 5: mul_mat_vec_f_cdna_mt<T, 5, 4><<<grid, block, 0, stream>>>(x, y, dst, ncols2, stride_row, sy2, sd); break;
        case 6: mul_mat_vec_f_cdna_mt<T, 6, 4><<<grid, block, 0, stream>>>(x, y, dst, ncols2, stride_row, sy2, sd); break;
        case 7: mul_mat_vec_f_cdna_mt<T, 7, 4><<<grid, block, 0, stream>>>(x, y, dst, ncols2, stride_row, sy2, sd); break;
        case 8: mul_mat_vec_f_cdna_mt<T, 8, 4><<<grid, block, 0, stream>>>(x, y, dst, ncols2, stride_row, sy2, sd); break;
        default: GGML_ABORT("fatal error");
    }
}
#endif // defined(GGML_USE_HIP)

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const float * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    const T       * GGML_CUDA_RESTRICT x   = x_ptr;
    const float   * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + int64_t(token_idx) * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + int64_t(token_idx) * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        dst += int64_t(token_idx)*stride_col_dst;
    }
    if (ids && channel_x < 0) {
        if (tid < ncols_dst) {
            dst[int64_t(tid)*stride_col_dst + row] = 0.0f;
        }
        return;
    }
    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    if constexpr (is_multi_token_id) {
        y += int64_t(token_idx)*stride_col_y2*2;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        glu_op = fusion.glu_op;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
    }

    const float2 * y2 = (const float2 *) y;

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if constexpr (block_size > warp_size && !(block_size == 2 * warp_size && ncols_dst <= 8)) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if constexpr (std::is_same_v<T, float>) {
        const float2 * x2 = (const float2 *) x;
        [[maybe_unused]] const float2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const float2 *) gate_x;
            }
        }

        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
            float2 tmpx_gate = make_float2(0.0f, 0.0f);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[int64_t(j)*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
    } else if constexpr (std::is_same_v<T, half>) {
        const half2 * x2 = (const half2 *) x;
        [[maybe_unused]] const half2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const half2 *) gate_x;
            }
        }

        if (std::is_same_v<type_acc, float>) {
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = __half22float2(x2[col2]);
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = __half22float2(gate_x2[col2]);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[int64_t(j)*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else {
#ifdef FP16_AVAILABLE
            half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
            half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const half2 tmpx = x2[col2];
                half2 tmpx_gate = make_half2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[int64_t(j)*stride_col_y2 + col2];
                    sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                        }
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
            }

            if constexpr (has_fusion) {
                if (use_gate) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                    }
                }
            }
#else
            NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
        }
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
        const int * x2 = (const int *) x;
        const int * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const int *) gate_x;
            }
        }
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const int tmpx = x2[col2];
            int tmpx_gate = 0;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[int64_t(j)*stride_col_y2 + col2];
                const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                        const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                        ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                    }
                }
            }
        }
#else
        const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
        [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const nv_bfloat162 *) gate_x;
            }
        }
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const nv_bfloat162 tmpx = x2[col2];
            [[maybe_unused]] nv_bfloat162 tmpx_gate;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[int64_t(j)*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
#endif
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }

    ggml_cuda_pdl_lc();
    float value = 0.0f;
    float gate_value = 0.0f;
    if constexpr (block_size == 2 * warp_size && ncols_dst <= 8) {
        const int w = tid / warp_size;
        const int l = tid % warp_size;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[j] = warp_reduce_sum<warp_size, true>(sumf[j]);
            if (l == 0) {
                buf_iw[w * ncols_dst + j] = sumf[j];
            }
            if constexpr (has_fusion) {
                if (use_gate) {
                    sumf_gate[j] = warp_reduce_sum<warp_size, true>(sumf_gate[j]);
                    if (l == 0) {
                        buf_iw_gate[w * ncols_dst + j] = sumf_gate[j];
                    }
                }
            }
        }
        __syncthreads();
        if (tid >= ncols_dst) {
            return;
        }
        value = buf_iw[tid] + buf_iw[ncols_dst + tid];
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_value = buf_iw_gate[tid] + buf_iw_gate[ncols_dst + tid];
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf[j]);

            if constexpr (has_fusion) {
                if (use_gate) {
                    sumf_gate[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf_gate[j]);
                }
            }

            if (block_size > warp_size) {
                if (tid % warp_size == 0) {
                    buf_iw[tid/warp_size] = sumf[j];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            buf_iw_gate[tid/warp_size] = sumf_gate[j];
                        }
                    }
                }
                __syncthreads();
                if (tid < warp_size) {
                    sumf[j] = buf_iw[tid];
                    sumf[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf[j]);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            sumf_gate[j] = buf_iw_gate[tid];
                            sumf_gate[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf_gate[j]);
                        }
                    }
                }

                if (j < ncols_dst) {
                    __syncthreads();
                }
            }
        }

        if (tid >= ncols_dst) {
            return;
        }

        value = sumf[tid];
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_value = sumf_gate[tid];
            }
        }
    }

    if constexpr (has_fusion) {
        if (use_bias) {
            value += x_bias[int64_t(tid)*stride_col_dst + row];
        }

        if (use_gate) {
            if (use_gate_bias) {
                gate_value += gate_bias[int64_t(tid)*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                default:
                    break;
            }
        }
    }

    dst[int64_t(tid)*stride_col_dst + row] = value;

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, glu_op, gate_x, x_bias, gate_bias, sumf_gate, gate_value);
    }
}

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false>
void launch_mul_mat_vec_f_cuda(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default: {
            GGML_ABORT("fatal error");
        } break;
    }
}

template <typename T, typename type_acc>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

template<typename T>
static void mul_mat_vec_f_cuda(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream) {

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_DEFAULT) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec(dst->op_params[0]) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    GGML_ASSERT(!fusion || fusion->clamp_limit == 0.0f);
    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        fusion_local.glu_op = fusion->glu_op;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

#if defined(GGML_USE_HIP)
    // WAVE 19B (GGML_HIP_MMVF_CDNA_M1=1): 1-wave64 zero-LDS zero-barrier 16B-vectorized M=1 GEMV on CDNA2.
    // Eliminates 2-wave LDS + __syncthreads() + narrow 4B/8B loads on Ink2 bf16/f32 & 35B-A3B f32 routers.
    static const bool cdna_m1_en = []() {
        const char * v = getenv("GGML_HIP_MMVF_CDNA_M1");
        return v == nullptr || atoi(v) != 0;
    }();
    if (ggml_hip_mmvf_w32l_enabled() && ggml_hip_mmvf_wave6g_enabled() &&
        (ncols_dst != 1 || cdna_m1_en) && GGML_CUDA_CC_IS_CDNA2(cc) &&
        ne00 == 2048 && ne01 >= 16 && ne01 <= 256 && ncols_dst >= 1 && ncols_dst <= 8 &&
        ids == nullptr && fusion == nullptr && ne02 == 1 && ne12 == 1 && ne03 == 1 && ne13 == 1 &&
        (((uintptr_t) src0->data) & 15u) == 0 && (((uintptr_t) src1->data) & 15u) == 0 &&
        (s01 & 7) == 0 && (stride_col_y & 3) == 0) {
        const dim3 grid((unsigned) ne01, (unsigned) ncols_dst, 1);
        const dim3 block(64, 1, 1);
        if (src0->type == GGML_TYPE_F32) {
            if (ncols_dst == 1) {
                mul_mat_vec_f_cdna_w32l<float, true><<<grid, block, 0, ctx.stream()>>>(
                    (const float *) src0->data, src1_d, dst_d, s01, stride_col_y, stride_col_dst, 0);
            } else if (ncols_dst == 2) {
                mul_mat_vec_f_cdna_w32l<float, false, MMVF_W32L_T2_COL1><<<grid, block, 0, ctx.stream()>>>(
                    (const float *) src0->data, src1_d, dst_d, s01, stride_col_y, stride_col_dst, 1);
            } else {
                mul_mat_vec_f_cdna_w32l<float, false, MMVF_W32L_UNFUSED><<<grid, block, 0, ctx.stream()>>>(
                    (const float *) src0->data, src1_d, dst_d, s01, stride_col_y, stride_col_dst, (int) ncols_dst - 2);
            }
            return;
        }
        if (src0->type == GGML_TYPE_BF16) {
            if (ncols_dst == 1) {
                mul_mat_vec_f_cdna_w32l<nv_bfloat16, true><<<grid, block, 0, ctx.stream()>>>(
                    (const nv_bfloat16 *) src0->data, src1_d, dst_d, s01, stride_col_y, stride_col_dst, 0);
            } else {
                mul_mat_vec_f_cdna_w32l<nv_bfloat16, false><<<grid, block, 0, ctx.stream()>>>(
                    (const nv_bfloat16 *) src0->data, src1_d, dst_d, s01, stride_col_y, stride_col_dst, 0);
            }
            return;
        }
    }
    // V142-F32-SSM-AB-OCCUPANCY-1: CDNA2 small-nrows F32 split-K float4 (after W32L, which keeps K == 2048 & N >= 16).
    if (ggml_hip_mmvf_small_m_enabled() && GGML_CUDA_CC_IS_CDNA2(cc) &&
        src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ids == nullptr && fusion == nullptr &&
        ne01 >= 1 && ne01 <= 128 && ne00 >= 1024 && ne00 <= INT32_MAX && (ne00 & 3) == 0 &&
        ncols_dst >= 1 && ncols_dst <= 8 && nchannels_dst == 1 && ne3 == 1 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        (nb01 & 15) == 0 && (nb11 & 15) == 0 &&
        (((uintptr_t) src0->data) & 15u) == 0 && (((uintptr_t) src1->data) & 15u) == 0) {
        ggml_hip_mmvf_small_m_launch(ctx, (const float *) src0->data, src1_d, dst_d, ne00, ne01, ncols_dst,
            s01, stride_col_y, stride_col_dst);
        return;
    }
    if (cdna_m1_en && GGML_CUDA_CC_IS_CDNA2(cc) && ncols_dst == 1 && ids == nullptr && fusion == nullptr &&
        ne02 == 1 && ne12 == 1 && ne03 == 1 && ne13 == 1 &&
        (((uintptr_t) src0->data) & 15u) == 0 && (((uintptr_t) src1->data) & 15u) == 0) {
        if (src0->type == GGML_TYPE_F32 && (ne00 & 3) == 0 && (s01 & 3) == 0) {
            if (ggml_hip_mmvf_wave6g_enabled()) {
                mul_mat_vec_f_cdna_m1<float, 8><<<(unsigned) ne01, 64, 0, ctx.stream()>>>(
                    (const float *) src0->data, src1_d, dst_d, (int) ne00, s01);
            } else {
                mul_mat_vec_f_cdna_m1<float><<<(unsigned) ne01, 64, 0, ctx.stream()>>>(
                    (const float *) src0->data, src1_d, dst_d, (int) ne00, s01);
            }
            return;
        }
        if (src0->type == GGML_TYPE_F16 && prec == GGML_PREC_F32 && (ne00 & 7) == 0 && (s01 & 7) == 0) {
            if (ggml_hip_mmvf_wave6g_enabled()) {
                mul_mat_vec_f_cdna_m1<half, 4><<<(unsigned) ne01, 64, 0, ctx.stream()>>>(
                    (const half *) src0->data, src1_d, dst_d, (int) ne00, s01);
            } else {
                mul_mat_vec_f_cdna_m1<half><<<(unsigned) ne01, 64, 0, ctx.stream()>>>(
                    (const half *) src0->data, src1_d, dst_d, (int) ne00, s01);
            }
            return;
        }
        if (src0->type == GGML_TYPE_BF16 && (ne00 & 7) == 0 && (s01 & 7) == 0) {
            if (ggml_hip_mmvf_wave6g_enabled()) {
                mul_mat_vec_f_cdna_m1<nv_bfloat16, 4><<<(unsigned) ne01, 64, 0, ctx.stream()>>>(
                    (const nv_bfloat16 *) src0->data, src1_d, dst_d, (int) ne00, s01);
            } else {
                mul_mat_vec_f_cdna_m1<nv_bfloat16><<<(unsigned) ne01, 64, 0, ctx.stream()>>>(
                    (const nv_bfloat16 *) src0->data, src1_d, dst_d, (int) ne00, s01);
            }
            return;
        }
    }
    // F16 M=1 with any src0 precision hint and with grouped/batched channels and samples (ne2/ne3 equal or src0 broadcast).
    static const bool cdna_f16_m1_en = []() {
        const char * v = getenv("GGML_HIP_MMVF_CDNA_F16_M1");
        return v == nullptr || atoi(v) != 0;
    }();
    if (cdna_f16_m1_en && GGML_CUDA_CC_IS_CDNA2(cc) && src0->type == GGML_TYPE_F16 && ncols_dst == 1 &&
        ids == nullptr && fusion == nullptr && ne00 <= INT32_MAX/2 &&
        (ne02 == ne12 || ne02 == 1) && (ne03 == ne13 || ne03 == 1) &&
        (ne00 & 7) == 0 && (s01 & 7) == 0 && (s02 & 7) == 0 && (s03 & 7) == 0 && (s12 & 3) == 0 && (s13 & 3) == 0 &&
        (((uintptr_t) src0->data) & 15u) == 0 && (((uintptr_t) src1->data) & 15u) == 0) {
        const dim3 grid((unsigned) ne01, (unsigned) ne12, (unsigned) ne13);
        const dim3 block(64, 1, 1);
        mul_mat_vec_f16_cdna_m1<4><<<grid, block, 0, ctx.stream()>>>(
            (const half *) src0->data, src1_d, dst_d, (int) ne00, s01,
            ne02 == 1 ? 0 : s02, s12, s2, ne03 == 1 ? 0 : s03, s13, s3);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // WAVE 6G: CDNA2 ncols_dst = 2..8 (np>1 decode, MTP verify) -> batched-load bit-exact mirror of the
    // mul_mat_vec_f<T, float, ncols_dst, 128> instance the generic path would pick (block 128 iff ne00 > 128 on CDNA).
    if (ggml_hip_mmvf_wave6g_enabled() && GGML_CUDA_CC_IS_CDNA2(cc) && ncols_dst >= 2 && ncols_dst <= 8 &&
        ids == nullptr && fusion == nullptr && ne02 == 1 && ne12 == 1 && ne03 == 1 && ne13 == 1 &&
        ne00 > 128 && ne00 <= INT32_MAX && (ne00 & 1) == 0 && (s01 & 1) == 0 && (stride_col_y & 1) == 0 &&
        ne01 <= INT32_MAX && stride_col_dst <= INT32_MAX) {
        if (src0->type == GGML_TYPE_F32) {
            ggml_hip_mmvf_cdna_mt_launch((const float *) src0->data, src1_d, dst_d, ne00, ne01, ncols_dst,
                s01, stride_col_y, stride_col_dst, ctx.stream());
            return;
        }
        if (src0->type == GGML_TYPE_F16 && prec != GGML_PREC_DEFAULT) {
            ggml_hip_mmvf_cdna_mt_launch((const half *) src0->data, src1_d, dst_d, ne00, ne01, ncols_dst,
                s01, stride_col_y, stride_col_dst, ctx.stream());
            return;
        }
        if (src0->type == GGML_TYPE_BF16) {
            ggml_hip_mmvf_cdna_mt_launch((const nv_bfloat16 *) src0->data, src1_d, dst_d, ne00, ne01, ncols_dst,
                s01, stride_col_y, stride_col_dst, ctx.stream());
            return;
        }
    }
#endif

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec(dst->op_params[0]) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

// RKA-A3B-N4-STEP: on CDNA (fp32/bf16 MFMA present) F32 and BF16 weights leave MMVF at ne11 >= 4 and fall to
// MMF (64-row blocks: only ne01/64 workgroups, e.g. 4 for a 2048x256 MoE router) or, when ne01 % 64 != 0
// (shared-expert gate, ne01 = 1), to hipBLAS. That is the only CDNA dispatch threshold between ne11 = 3 and 4 on
// the Qwen3.6-35B-A3B verify path (40 F32 ffn_gate_inp + 1 BF16 MTP router). GGML_HIP_MMVF_CDNA_MAX_NE11 = N
// (1..MMVF_MAX_BATCH_SIZE) keeps F32/BF16 on MMVF up to ne11 = N on CDNA. [C19] Unset = 8 (default ON); invalid = upstream (3).
static int ggml_cuda_mmvf_cdna_max_ne11() {
    static const int v = []() {
        const char * s = getenv("GGML_HIP_MMVF_CDNA_MAX_NE11");
        const int n = s ? atoi(s) : 8;   // [C19] default 8 (operator decision 2026-11-22); =3 restores upstream
        return (n >= 1 && n <= MMVF_MAX_BATCH_SIZE) ? n : 3;
    }();
    return v;
}

bool ggml_cuda_should_use_mmvf(enum ggml_type type, int cc, const int64_t * src0_ne, const size_t * src0_nb, int64_t ne11) {
    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type);
    if (src0_nb[0] != ts) {
        return false;
    }

    // Pointers not aligned to the size of half2/nv_bfloat162/float2 would result in a crash:
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src0_nb[i] % (2*ts) != 0) {
            return false;
        }
    }

    switch (type) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= ggml_cuda_mmvf_cdna_max_ne11();
                }
                return ne11 <= 8;
            }
            return ne11 <= 8;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= 8;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= 8;
            }
            return ne11 <= 8;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= 8;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= (GGML_CUDA_CC_IS_CDNA(cc) ? ggml_cuda_mmvf_cdna_max_ne11() : 3);
                }
                return ne11 <= 8;
            }
            return ne11 <= 8;
        default:
            return false;
    }
}

// EVL-02 INK2-MI210-FIX1: single-launch tiny-K F32 GEMM eliminating rocBLAS Tensile overhead
// on odd-ne00 (e.g., Inkling-2 mix_agg [3|5, 2304] x [3|5, 1|3]) and ne11 in (8..32] tiny-K
// (e.g., Inkling-2 attn_rel_bias [16, 1025] x [16, 24]). Default ON; GGML_HIP_MMVF_TINY_K=0 disables.
static const char mmvf_tiny_k_build_marker[] __attribute__((used)) =
    "ggml-cuda: tiny-K F32 GEMM for odd-ne00 and ne11<=32 (GGML_HIP_MMVF_TINY_K)";

static bool ggml_cuda_mmvf_tiny_k_enabled() {
    static const bool on = [] {
        return ggml_c27r6_default_hip_mmvf_tiny_k(getenv("GGML_HIP_MMVF_TINY_K"));
    }();
    return on;
}

__launch_bounds__(64, 4)
static __global__ void mul_mat_f32_tiny_k(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int nrows,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s11, const int64_t s12, const int64_t s13,
        const int64_t s1,  const int64_t s2,  const int64_t s3,
        const int ne12, const int ch_ratio, const int sm_ratio) {
    const int row = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    const int col = (int) blockIdx.y;
    const int z   = (int) blockIdx.z;
    const int i2  = z % ne12;
    const int i3  = z / ne12;
    const int i02 = i2 / ch_ratio;
    const int i03 = i3 / sm_ratio;

    const float * x_row = x + (int64_t) i03 * s03 + (int64_t) i02 * s02 + (int64_t) row * s01;
    const float * y_col = y + (int64_t) i3  * s13 + (int64_t) i2  * s12 + (int64_t) col * s11;

    float sum = 0.0f;
    for (int k = 0; k < ncols; ++k) {
        sum = fmaf(x_row[k], y_col[k], sum);
    }
    dst[(int64_t) i3 * s3 + (int64_t) i2 * s2 + (int64_t) col * s1 + row] = sum;
}

bool ggml_cuda_should_use_mmvf_tiny_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    if (!ggml_cuda_mmvf_tiny_k_enabled() || !GGML_CUDA_CC_IS_AMD(cc)) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    if (ne00 <= 0 || ne00 > 32 || ne01 <= 0 || ne11 <= 0 || ne11 > 32) {
        return false;
    }
    if (ne02 <= 0 || ne03 <= 0 || ne12 % ne02 != 0 || ne13 % ne03 != 0 || ne12 * ne13 > 65535) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (src0->nb[d] % sizeof(float) != 0 || src1->nb[d] % sizeof(float) != 0 || dst->nb[d] % sizeof(float) != 0) {
            return false;
        }
    }
    // Only intercept cases that standard MMVF rejects (odd ne00 or ne11 > MMVF CDNA cap)
    return !ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11);
}

void ggml_cuda_mul_mat_f32_tiny_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    constexpr int threads = 64;
    const dim3 blocks((unsigned) ((ne01 + threads - 1) / threads), (unsigned) ne11, (unsigned) (ne12 * ne13));
    const int64_t s01 = src0->nb[1] / sizeof(float);
    const int64_t s02 = src0->nb[2] / sizeof(float);
    const int64_t s03 = src0->nb[3] / sizeof(float);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t s12 = src1->nb[2] / sizeof(float);
    const int64_t s13 = src1->nb[3] / sizeof(float);
    const int64_t s1  =  dst->nb[1] / sizeof(float);
    const int64_t s2  =  dst->nb[2] / sizeof(float);
    const int64_t s3  =  dst->nb[3] / sizeof(float);
    const int ch_ratio = (int) (ne12 / ne02);
    const int sm_ratio = (int) (ne13 / ne03);
    mul_mat_f32_tiny_k<<<blocks, threads, 0, ctx.stream()>>>(
        (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
        (int) ne00, (int) ne01, s01, s02, s03, s11, s12, s13, s1, s2, s3,
        (int) ne12, ch_ratio, sm_ratio);
    CUDA_CHECK(cudaGetLastError());
}

// WAVE 17D: single-launch 2-wave CDNA2 MMVF for 9 <= ne11 <= 16 (replaces 2x MMVF_CHUNK=8 launches,
// reads src0 weights ONCE, and uses a single __syncthreads() across the 2 wave64s).
template <typename T>
__launch_bounds__(128, 4)
static __global__ void mul_mat_vec_f_cdna_m16(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols2, const int ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y2, const int64_t stride_col_dst) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int warp_size = 64;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    const T * x_row = x + (int64_t) row * stride_row;
    const float2 * y2 = (const float2 *) y;

    float sumf[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    for (int col2 = tid; col2 < ncols2; col2 += 128) {
        float2 tmpx;
        if constexpr (std::is_same_v<T, float>) {
            tmpx = ((const float2 *) x_row)[col2];
        } else if constexpr (std::is_same_v<T, half>) {
            tmpx = __half22float2(((const half2 *) x_row)[col2]);
        } else {
            const int raw = ((const int *) x_row)[col2];
            tmpx.x = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&raw)[0]);
            tmpx.y = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&raw)[1]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 tmpy = y2[(int64_t) j * stride_col_y2 + col2];
            sumf[j] = fmaf(tmpx.x, tmpy.x, fmaf(tmpx.y, tmpy.y, sumf[j]));
        }
#pragma unroll
        for (int j = 8; j < 16; ++j) {
            if (j < ncols_dst) {
                const float2 tmpy = y2[(int64_t) j * stride_col_y2 + col2];
                sumf[j] = fmaf(tmpx.x, tmpy.x, fmaf(tmpx.y, tmpy.y, sumf[j]));
            }
        }
    }

    __shared__ float s_w[2][16];
    const int w = tid / warp_size;
    const int l = tid % warp_size;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float s = warp_reduce_sum<warp_size, true>(sumf[j]);
        if (l == 0) {
            s_w[w][j] = s;
        }
    }
#pragma unroll
    for (int j = 8; j < 16; ++j) {
        if (j < ncols_dst) {
            const float s = warp_reduce_sum<warp_size, true>(sumf[j]);
            if (l == 0) {
                s_w[w][j] = s;
            }
        }
    }
    __syncthreads();
    if (tid < ncols_dst) {
        dst[(int64_t) tid * stride_col_dst + row] = s_w[0][tid] + s_w[1][tid];
    }
#else
    GGML_UNUSED(x); GGML_UNUSED(y); GGML_UNUSED(dst); GGML_UNUSED(ncols2); GGML_UNUSED(ncols_dst);
    GGML_UNUSED(stride_row); GGML_UNUSED(stride_col_y2); GGML_UNUSED(stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_mul_mat_vec_f_cdna_m16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ne00 % 2 == 0 && ne11 >= 9 && ne11 <= 16);
    const size_t ts_src0 = ggml_type_size(src0->type);
    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t s1  = dst->nb[1]  / sizeof(float);
    const dim3 blocks((unsigned) ne01, 1, 1);
    const dim3 threads(128, 1, 1);
    switch (src0->type) {
        case GGML_TYPE_F32:
            mul_mat_vec_f_cdna_m16<float><<<blocks, threads, 0, ctx.stream()>>>(
                (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
                (int) (ne00 / 2), (int) ne11, s01, s11 / 2, s1);
            break;
        case GGML_TYPE_F16:
            mul_mat_vec_f_cdna_m16<half><<<blocks, threads, 0, ctx.stream()>>>(
                (const half *) src0->data, (const float *) src1->data, (float *) dst->data,
                (int) (ne00 / 2), (int) ne11, s01, s11 / 2, s1);
            break;
        case GGML_TYPE_BF16:
            mul_mat_vec_f_cdna_m16<nv_bfloat16><<<blocks, threads, 0, ctx.stream()>>>(
                (const nv_bfloat16 *) src0->data, (const float *) src1->data, (float *) dst->data,
                (int) (ne00 / 2), (int) ne11, s01, s11 / 2, s1);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_mmvf_cdna_m1_pair_supported(const ggml_tensor * mm0, const ggml_tensor * mm1, int cc) {
#if defined(GGML_USE_HIP)
    static const bool enabled = []() {
        const char * v = getenv("GGML_HIP_MMVF_M1_PAIR");
        return v == nullptr || atoi(v) != 0;
    }();
    if (!enabled || !GGML_CUDA_CC_IS_CDNA2(cc)) {
        return false;
    }
    if (mm0 == nullptr || mm1 == nullptr || mm0->op != GGML_OP_MUL_MAT || mm1->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * a0 = mm0->src[0];
    const ggml_tensor * a1 = mm1->src[0];
    const ggml_tensor * b0 = mm0->src[1];
    const ggml_tensor * b1 = mm1->src[1];
    if (a0 == nullptr || a1 == nullptr || b0 == nullptr || b1 == nullptr) {
        return false;
    }
    if (a1 == mm0 || b1 == mm0 || a1->view_src == mm0 || b1->view_src == mm0) {
        return false;
    }
    if (b0->type != GGML_TYPE_F32 || b1->type != GGML_TYPE_F32 ||
        mm0->type != GGML_TYPE_F32 || mm1->type != GGML_TYPE_F32) {
        return false;
    }
    if (a0->type != a1->type ||
        (a0->type != GGML_TYPE_F32 && a0->type != GGML_TYPE_F16 && a0->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (a0->type == GGML_TYPE_F16 &&
        (ggml_get_op_params_i32(mm0, 0) != GGML_PREC_F32 || ggml_get_op_params_i32(mm1, 0) != GGML_PREC_F32)) {
        return false;
    }
    if (mm0->ne[1] != 1 || mm1->ne[1] != 1 ||
        a0->ne[2] != 1 || a0->ne[3] != 1 || a1->ne[2] != 1 || a1->ne[3] != 1 ||
        b0->ne[1] != 1 || b0->ne[2] != 1 || b0->ne[3] != 1 ||
        b1->ne[1] != 1 || b1->ne[2] != 1 || b1->ne[3] != 1) {
        return false;
    }
    if (a0->ne[0] != a1->ne[0] || a0->ne[0] != b0->ne[0] || a1->ne[0] != b1->ne[0] || a0->ne[0] > INT32_MAX) {
        return false;
    }
    if (a0->ne[1] > 1024 || a1->ne[1] > 1024 || a0->ne[1] <= 0 || a1->ne[1] <= 0) {
        return false;
    }
    const size_t ts0 = ggml_type_size(a0->type);
    if (a0->nb[0] != ts0 || a1->nb[0] != ts0 || b0->nb[0] != sizeof(float) || b1->nb[0] != sizeof(float) ||
        mm0->nb[0] != sizeof(float) || mm1->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t s01_0 = a0->nb[1] / ts0;
    const int64_t s01_1 = a1->nb[1] / ts0;
    const int64_t ne00  = a0->ne[0];
    if (a0->type == GGML_TYPE_F32) {
        if ((ne00 & 3) != 0 || (s01_0 & 3) != 0 || (s01_1 & 3) != 0) {
            return false;
        }
    } else {
        if ((ne00 & 7) != 0 || (s01_0 & 7) != 0 || (s01_1 & 7) != 0) {
            return false;
        }
    }
    if ((((uintptr_t) a0->data) & 15u) != 0 || (((uintptr_t) a1->data) & 15u) != 0 ||
        (((uintptr_t) b0->data) & 15u) != 0 || (((uintptr_t) b1->data) & 15u) != 0) {
        return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(mm0, mm1, cc);
    return false;
#endif
}

bool ggml_cuda_mmvf_cdna_m1_pair_try(ggml_backend_cuda_context & ctx, ggml_tensor * mm0, ggml_tensor * mm1) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * a0 = mm0->src[0];
    const ggml_tensor * a1 = mm1->src[0];
    const ggml_tensor * b0 = mm0->src[1];
    const ggml_tensor * b1 = mm1->src[1];
    const size_t  ts0    = ggml_type_size(a0->type);
    const int64_t s01_0  = a0->nb[1] / ts0;
    const int64_t s01_1  = a1->nb[1] / ts0;
    const int     n0     = (int) a0->ne[1];
    const int     n1     = (int) a1->ne[1];
    const int     ncols  = (int) a0->ne[0];
    const dim3    grid((unsigned) (n0 + n1), 1, 1);
    const dim3    block(64, 1, 1);
    cudaStream_t  stream = ctx.stream();

    if (a0->type == GGML_TYPE_F32) {
        if (ggml_hip_mmvf_wave6g_enabled()) {
            mul_mat_vec_f_cdna_m1_pair<float, 8><<<grid, block, 0, stream>>>(
                (const float *) a0->data, s01_0, n0, (const float *) b0->data, (float *) mm0->data,
                (const float *) a1->data, s01_1, n1, (const float *) b1->data, (float *) mm1->data,
                ncols);
        } else {
            mul_mat_vec_f_cdna_m1_pair<float><<<grid, block, 0, stream>>>(
                (const float *) a0->data, s01_0, n0, (const float *) b0->data, (float *) mm0->data,
                (const float *) a1->data, s01_1, n1, (const float *) b1->data, (float *) mm1->data,
                ncols);
        }
    } else if (a0->type == GGML_TYPE_F16) {
        if (ggml_hip_mmvf_wave6g_enabled()) {
            mul_mat_vec_f_cdna_m1_pair<half, 4><<<grid, block, 0, stream>>>(
                (const half *) a0->data, s01_0, n0, (const float *) b0->data, (float *) mm0->data,
                (const half *) a1->data, s01_1, n1, (const float *) b1->data, (float *) mm1->data,
                ncols);
        } else {
            mul_mat_vec_f_cdna_m1_pair<half><<<grid, block, 0, stream>>>(
                (const half *) a0->data, s01_0, n0, (const float *) b0->data, (float *) mm0->data,
                (const half *) a1->data, s01_1, n1, (const float *) b1->data, (float *) mm1->data,
                ncols);
        }
    } else if (a0->type == GGML_TYPE_BF16) {
        if (ggml_hip_mmvf_wave6g_enabled()) {
            mul_mat_vec_f_cdna_m1_pair<nv_bfloat16, 4><<<grid, block, 0, stream>>>(
                (const nv_bfloat16 *) a0->data, s01_0, n0, (const float *) b0->data, (float *) mm0->data,
                (const nv_bfloat16 *) a1->data, s01_1, n1, (const float *) b1->data, (float *) mm1->data,
                ncols);
        } else {
            mul_mat_vec_f_cdna_m1_pair<nv_bfloat16><<<grid, block, 0, stream>>>(
                (const nv_bfloat16 *) a0->data, s01_0, n0, (const float *) b0->data, (float *) mm0->data,
                (const nv_bfloat16 *) a1->data, s01_1, n1, (const float *) b1->data, (float *) mm1->data,
                ncols);
        }
    } else {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, mm0, mm1);
    return false;
#endif
}
