#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

// [INK2-GDN-DEPTHMIX] d_conv == 4, n_t == 1 (GDN / short-conv decode): the thread's whole window and its weight row are
// one 16-byte row each, so both are fetched with a single global_load_dwordx4 (the scalar kernel issues 4 strided dword
// loads for each). The host gates this on 16 B aligned base pointers and 16 B row strides (scalar fallback otherwise).
// Taps are summed in the scalar kernel's order (x0*w0 + x1*w1 + x2*w2 + x3*w3, then + b) -> identical results.
// One channel per thread, tail-guarded (no nr % block_size requirement), no LDS, no PDL.
template <bool apply_silu, int block_size>
__launch_bounds__(block_size)
static __global__ void ssm_conv_f32_vec4_t1(const float4 * __restrict__ x, const float4 * __restrict__ w,
                                            const float * __restrict__ bias, float * __restrict__ dst,
                                            const int64_t x_s2, const int64_t dst_s2, const int nr) {
    const int s = blockIdx.x;
    const int c = blockIdx.y * block_size + threadIdx.x;
    if (c >= nr) {
        return;
    }
    const float4 xv = x[s * x_s2 + c];
    const float4 wv = w[c];
    const float  b  = bias != nullptr ? bias[c] : 0.0f;

    float sumf = 0.0f;
    sumf += xv.x * wv.x;
    sumf += xv.y * wv.y;
    sumf += xv.z * wv.z;
    sumf += xv.w * wv.w;
    sumf += b;
    dst[s * dst_s2 + c] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
}

// [INK2-GDN-FUSION-AUDIT] alias-safe in-place SSM_CONV(+bias)(+SILU) (PR 33504 pattern). Only launched when
// ggml_cuda_ssm_conv_classify_alias() proved that every element thread (s, c) writes lies inside thread (s, c)'s own
// conv window (out[c, i, s] == x[s][c][k + i]). The whole window (d_conv - 1 + n_t <= d_conv - 1 + max_t floats,
// constant-indexed -> VGPRs, no scratch) is read into registers before the first store, so the in-place overwrite
// cannot feed back into this thread's taps and no other thread touches the window. x / dst are deliberately NOT
// __restrict__ (they alias): the compiler must keep the program-order loads-before-stores.
template <bool apply_silu, int d_conv, int max_t>
static __global__ void ssm_conv_inplace_f32(const float * x, const float * __restrict__ w_base, const float * __restrict__ bias,
                                            float * dst, const int64_t x_nb1, const int64_t x_nb2, const int64_t w_nb1,
                                            const int64_t dst_nb0, const int64_t dst_nb1, const int64_t dst_nb2,
                                            const int nr, const int n_t) {
    constexpr int ncols_max = d_conv - 1 + max_t;
    const int s = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= nr) {
        return;
    }
    const int     ncols = d_conv - 1 + n_t;
    const float * xr    = (const float *) ((const char *) x + s * x_nb2 + c * x_nb1);
    const float * wr    = (const float *) ((const char *) w_base + c * w_nb1);

    float win[ncols_max];
#pragma unroll
    for (int j = 0; j < ncols_max; ++j) {
        win[j] = j < ncols ? xr[j] : 0.0f;
    }
    float w[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        w[j] = wr[j];
    }
    const float b = bias != nullptr ? bias[c] : 0.0f;

    char * yr = (char *) dst + s * dst_nb2 + c * dst_nb0;
#pragma unroll
    for (int i = 0; i < max_t; ++i) {
        if (i < n_t) {
            float sumf = 0.0f;
#pragma unroll
            for (int j = 0; j < d_conv; ++j) {
                sumf += win[i + j] * w[j];
            }
            sumf += b;
            *(float *) (yr + i * dst_nb1) = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        }
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = col < d_conv - 1 + local_n_t ? x_block[row * stride_x + col] : 0.0f;
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

// [W29I-SSM-CONV-FAST] stage prefill tiles in registers before writing LDS.
// Keep the original compute loop: full unrolling changes HIP FP contraction.
template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
__launch_bounds__(split_d_inner)
static __global__ void ssm_conv_long_token_fast_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                                    const float * __restrict__ bias,
                                                    const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                                    const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                                    const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    constexpr int n_loads     = (total_elems + split_d_inner - 1) / split_d_inner;

    const int tid  = threadIdx.x;
    const int bidz = blockIdx.x;   // token chunk (fastest)
    const int bidy = blockIdx.y;   // channel block
    const int bidx = blockIdx.z;   // sequence

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int valid_col = d_conv - 1 + local_n_t;
    const int n_cols = load_cols;

    __shared__ float smem[total_elems];

    float stage[n_loads];
#pragma unroll
    for (int k = 0; k < n_loads; ++k) {
        const int e   = k * split_d_inner + tid;
        const int row = e / load_cols;
        const int col = e - row * load_cols;
        stage[k] = (e < total_elems && col < valid_col) ? x_block[row * stride_x + col] : 0.0f;
    }

    float w[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }
    const float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

#pragma unroll
    for (int k = 0; k < n_loads; ++k) {
        const int e = k * split_d_inner + tid;
        if (e < total_elems) {
            smem[e] = stage[k];
        }
    }
    __syncthreads();

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

#if defined(GGML_USE_HIP)
// Input rows are contiguous in time; pad LDS to reduce channel-stride bank conflicts.
template <bool apply_silu>
__launch_bounds__(128)
static __global__ void ssm_conv_prefill_w32y_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias, float * __restrict__ dst,
                                               const int64_t x_s1, const int64_t x_s2, const int64_t w_s1,
                                               const int64_t y_s1, const int64_t y_s2, const int64_t n_t) {
    constexpr int channels = 32;
    constexpr int tokens = 32;
    constexpr int pitch = 41;
    __shared__ float tile[channels * pitch];
    const int tid = threadIdx.x;
    const int load_c = tid / 4;
    const int load_v = tid % 4;
    const int64_t t0 = (int64_t) blockIdx.x * tokens;
    const int64_t c0 = (int64_t) blockIdx.y * channels;
    const int valid = (int) min((int64_t) tokens, n_t - t0) + 3;
    const float * row = src0 + (int64_t) blockIdx.z * x_s2 + (c0 + load_c) * x_s1 + t0;
    const int shift = ((uintptr_t) row & 15) / sizeof(float);

    // Only complete, aligned vectors use float4; row heads and tails stay in bounds.
    for (int v = load_v * 4; v < 40; v += 16) {
        const int i = v - shift;
        float4 x;
        if (i >= 0 && i + 3 < valid) {
            // Preserve a single vector transaction across the scalar boundary path.
            typedef float vector4 __attribute__((ext_vector_type(4)));
            const vector4 v4 = *(const volatile vector4 *) (row + i);
            x = make_float4(v4[0], v4[1], v4[2], v4[3]);
        } else {
            x.x = i     >= 0 && i     < valid ? row[i    ] : 0.0f;
            x.y = i + 1 >= 0 && i + 1 < valid ? row[i + 1] : 0.0f;
            x.z = i + 2 >= 0 && i + 2 < valid ? row[i + 2] : 0.0f;
            x.w = i + 3 >= 0 && i + 3 < valid ? row[i + 3] : 0.0f;
        }
        tile[load_c * pitch + v    ] = x.x;
        tile[load_c * pitch + v + 1] = x.y;
        tile[load_c * pitch + v + 2] = x.z;
        tile[load_c * pitch + v + 3] = x.w;
    }
    __syncthreads();

    const int c = tid % channels;
    const int t = (tid / channels) * 8;
    const float * xr = src0 + (int64_t) blockIdx.z * x_s2 + (c0 + c) * x_s1 + t0;
    const int offset = ((uintptr_t) xr & 15) / sizeof(float);
    const float * window = tile + c * pitch + offset + t;
    const float4 w = *(const float4 *) (src1 + (c0 + c) * w_s1);
    const float b = bias != nullptr ? bias[c0 + c] : 0.0f;
    float x0 = window[0];
    float x1 = window[1];
    float x2 = window[2];
    for (int i = 0; i < 8 && t0 + t + i < n_t; ++i) {
        const float x3 = window[i + 3];
        float sumf;
        {
#pragma clang fp contract(off)
            // Match the base kernel's non-unit output-stride arithmetic.
            sumf = 0.0f;
            sumf += x0 * w.x;
            sumf += x1 * w.y;
            sumf += x2 * w.z;
            sumf += x3 * w.w;
        }
        sumf += b;
        dst[(int64_t) blockIdx.z * y_s2 + (t0 + t + i) * y_s1 + c0 + c] =
            apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
}

static bool ggml_cuda_ssm_conv_w32y_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_SSM_CONV_W32Y");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}
#endif

static bool ggml_cuda_ssm_conv_fast_w29i_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_SSM_CONV_FAST_W29I");   // default ON; =0 -> original long-token kernel
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// [AK-DTREE-2] tree-verification SSM_CONV: token t's window is its d_conv-1 nearest ancestors (walking
// parent links; conv history columns once the walk passes the root) then t. One thread per channel,
// taps summed in the chain kernel's order. parent: I32 [n_t, n_s].
template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_tree_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                         const float * __restrict__ bias, const int32_t * __restrict__ parent,
                                         const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                         float * __restrict__ dst, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                         const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);
    const int32_t * par   = parent + bidx * n_t;

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float w[d_conv];
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }
    const float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        int widx[d_conv];
        int pos = (int) i + (int) d_conv - 1;
        widx[d_conv - 1] = pos;
#pragma unroll
        for (int j = (int) d_conv - 2; j >= 0; j--) {
            if (pos >= (int) d_conv - 1) {
                const int p = par[pos - ((int) d_conv - 1)];
                pos = p >= 0 ? p + (int) d_conv - 1 : (int) d_conv - 2;
            } else {
                pos = pos - 1;
            }
            widx[j] = pos;
        }
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x_block[tid * stride_x + widx[j]] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

// [DTREE-ROUND-OVERHEAD-2] fused tree SSM_CONV: taps gathered by parent index straight from the conv history
// h [nk, nr, n_s] (column-major per channel) and the token inputs x [nr, n_t, n_s] (no concat / transposes); the
// conv state after column i (its window's last nk taps) is written to sd slot n_t-1-i. One thread per channel,
// taps summed in the chain kernel's order (bit-identical to ssm_conv_tree_f32). The history is read into
// registers before any state write, so the scatter may alias it.
template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_tree_fused_f32(const float * __restrict__ h, const float * __restrict__ x,
                                               const float * __restrict__ src1, const float * __restrict__ bias,
                                               const int32_t * __restrict__ parent,
                                               const int64_t h_nb2, const int64_t x_nb1, const int64_t x_nb2,
                                               const int src1_nb1,
                                               float * __restrict__ dst, const int dst_nb1, const int dst_nb2,
                                               float * sd, const int64_t sd_nb1, const int64_t sd_nb2,
                                               const int64_t n_t) {
    constexpr int nk = (int) d_conv - 1;
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int ch   = blockIdx.y * split_d_inner + tid;

    const float * hb = (const float *) ((const char *) h + bidx * h_nb2) + (int64_t) ch * nk;
    const char  * xb = (const char *) x + bidx * x_nb2 + (int64_t) ch * sizeof(float);
    const float * w_row = (const float *) ((const char *) src1 + (int64_t) ch * src1_nb1);
    float *       yb = (float *) ((char *) dst + bidx * dst_nb2) + ch;
    char  *       sb = (char *) sd + bidx * sd_nb2 + (int64_t) ch * nk * sizeof(float);
    const int32_t * par = parent + bidx * n_t;

    float w[d_conv];
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_row[j];
    }
    float hist[nk];
#pragma unroll
    for (int j = 0; j < nk; j++) {
        hist[j] = hb[j];
    }
    const float b = bias != nullptr ? bias[ch] : 0.0f;
    const int stride_y = dst_nb1 / sizeof(float);

    for (int64_t i = 0; i < n_t; i++) {
        int widx[d_conv];
        int pos = (int) i + nk;
        widx[d_conv - 1] = pos;
#pragma unroll
        for (int j = (int) d_conv - 2; j >= 0; j--) {
            if (pos >= nk) {
                const int p = par[pos - nk];
                pos = p >= 0 ? p + nk : nk - 1;
            } else {
                pos = pos - 1;
            }
            widx[j] = pos;
        }
        float tap[d_conv];
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            const int q = widx[j];
            if (q < nk) {
                float hv = hist[0];
#pragma unroll
                for (int m = 1; m < nk; m++) {
                    hv = q == m ? hist[m] : hv;
                }
                tap[j] = hv;
            } else {
                tap[j] = *(const float *) (xb + (int64_t) (q - nk) * x_nb1);
            }
        }
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += tap[j] * w[j];
        }
        sumf += b;
        yb[i * stride_y] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;

        float * st = (float *) (sb + (n_t - 1 - i) * sd_nb1);
#pragma unroll
        for (int j = 0; j < nk; j++) {
            st[j] = tap[1 + j];
        }
    }
}

template <bool apply_silu>
static void ssm_conv_tree_fused_f32_cuda(const ggml_tensor * dst, const ggml_tensor * out, const float * bias,
                                         cudaStream_t stream) {
    const ggml_tensor * h   = dst->src[0];
    const ggml_tensor * c   = dst->src[1];
    const ggml_tensor * par = dst->src[2];
    const ggml_tensor * x   = dst->src[3];
    const ggml_tensor * sd  = dst->src[4];
    const int64_t nc  = c->ne[0];
    const int64_t nr  = c->ne[1];
    const int64_t n_t = out->ne[1];
    const int64_t n_s = out->ne[2];
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);
    const dim3 blocks(n_s, nr / threads, 1);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        ssm_conv_tree_fused_f32<apply_silu, threads, kNC><<<blocks, threads, 0, stream>>>(
            (const float *) h->data, (const float *) x->data, (const float *) c->data, bias, (const int32_t *) par->data,
            h->nb[2], x->nb[1], x->nb[2], c->nb[1], (float *) out->data, out->nb[1], out->nb[2],
            (float *) sd->data, sd->nb[1], sd->nb[2], n_t);
    };
    switch (nc) {
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        default: GGML_ABORT("fused tree SSM_CONV supports kernel sizes 3, 4, 5");
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream, const int32_t * parent = nullptr) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (parent != nullptr) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            ssm_conv_tree_f32<apply_silu, threads, kNC><<<blocks, threads, 0, stream>>>(
                src0, src1, bias, parent, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
#if defined(GGML_USE_HIP)
            if (kNC == 4 && ggml_cuda_ssm_conv_w32y_enabled() && nr / 32 <= 65535 &&
                src0_nb0 == sizeof(float) && src0_nb1 >= (n_t + 3) * (int64_t) sizeof(float) &&
                src0_nb1 % sizeof(float) == 0 && src0_nb2 % sizeof(float) == 0 &&
                src1_nb1 >= 4 * (int) sizeof(float) && src1_nb1 % 16 == 0 && ((uintptr_t) src1 & 15) == 0 &&
                dst_nb0 == sizeof(float) && dst_nb1 >= nr * (int64_t) sizeof(float) &&
                dst_nb1 % sizeof(float) == 0 && dst_nb2 % sizeof(float) == 0 &&
                (n_t + split_n_t - 1) / split_n_t <= INT_MAX && n_s <= 65535) {
                const dim3 blocks((unsigned) ((n_t + split_n_t - 1) / split_n_t), nr / 32, n_s);
                ssm_conv_prefill_w32y_f32<apply_silu><<<blocks, threads, 0, stream>>>(
                    src0, src1, bias, dst, src0_nb1 / sizeof(float), src0_nb2 / sizeof(float),
                    src1_nb1 / sizeof(float), dst_nb1 / sizeof(float), dst_nb2 / sizeof(float), n_t);
                return;
            }
#endif
            if (ggml_cuda_ssm_conv_fast_w29i_enabled() && (n_t + split_n_t - 1) / split_n_t <= INT_MAX && n_s <= 65535) {
                const dim3 fblocks((unsigned) ((n_t + split_n_t - 1) / split_n_t), (nr + threads - 1) / threads, n_s);
                ssm_conv_long_token_fast_f32<apply_silu, threads, kNC, split_n_t><<<fblocks, threads, 0, stream>>>(
                    src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
                return;
            }
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [INK2-GDN-FUSION-AUDIT] fusion hit/miss/alias-reject counters (GGML_HIP_SSM_CONV_FUSION_STATS=1)
static std::atomic<uint64_t> g_ssm_conv_stats[GGML_CUDA_SSM_CONV_STAT_COUNT];
static std::atomic<uint64_t> g_ssm_conv_stats_evals{0};
static std::atomic<uint64_t> g_ssm_conv_stats_logged_sum{0};

bool ggml_cuda_ssm_conv_stats_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_SSM_CONV_FUSION_STATS");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

void ggml_cuda_ssm_conv_stats_add(ggml_cuda_ssm_conv_stat s) {
    if (ggml_cuda_ssm_conv_stats_enabled()) {
        g_ssm_conv_stats[s].fetch_add(1, std::memory_order_relaxed);
    }
}

void ggml_cuda_ssm_conv_fusion_stats(uint64_t * out) {
    for (int k = 0; k < GGML_CUDA_SSM_CONV_STAT_COUNT; ++k) {
        out[k] = g_ssm_conv_stats[k].load(std::memory_order_relaxed);
    }
}

static void ggml_cuda_ssm_conv_stats_log(const char * where) {
    uint64_t v[GGML_CUDA_SSM_CONV_STAT_COUNT];
    ggml_cuda_ssm_conv_fusion_stats(v);
    fprintf(stderr, "ssm_conv fusion stats [%s, evals=%llu]: hit_silu=%llu hit_add_silu=%llu hit_inplace=%llu "
            "alias_reject=%llu miss=%llu vec4=%llu scalar=%llu\n", where,
            (unsigned long long) g_ssm_conv_stats_evals.load(std::memory_order_relaxed),
            (unsigned long long) v[0], (unsigned long long) v[1], (unsigned long long) v[2], (unsigned long long) v[3],
            (unsigned long long) v[4], (unsigned long long) v[5], (unsigned long long) v[6]);
}

// logged at power-of-two graph-eval counts (only when something changed) -> O(log n) lines per run
void ggml_cuda_ssm_conv_stats_on_graph_eval() {
    if (!ggml_cuda_ssm_conv_stats_enabled()) {
        return;
    }
    const uint64_t n = g_ssm_conv_stats_evals.fetch_add(1, std::memory_order_relaxed) + 1;
    if ((n & (n - 1)) != 0) {
        return;
    }
    uint64_t v[GGML_CUDA_SSM_CONV_STAT_COUNT];
    ggml_cuda_ssm_conv_fusion_stats(v);
    uint64_t sum = 0;
    for (uint64_t e : v) {
        sum += e;
    }
    if (sum != g_ssm_conv_stats_logged_sum.exchange(sum, std::memory_order_relaxed)) {
        ggml_cuda_ssm_conv_stats_log("graph-eval");
    }
}

namespace {
struct ggml_cuda_ssm_conv_stats_exit_logger {
    ~ggml_cuda_ssm_conv_stats_exit_logger() {
        if (ggml_cuda_ssm_conv_stats_enabled()) {
            ggml_cuda_ssm_conv_stats_log("exit");
        }
    }
};
// declared after the counters -> destroyed before them
static ggml_cuda_ssm_conv_stats_exit_logger g_ssm_conv_stats_exit_logger;
}

static bool ggml_cuda_ssm_conv_vec4_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_SSM_CONV_VEC4");   // default ON; =0 forces the scalar kernels
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool ssm_conv_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    return a0 <= b0 ? b0 - a0 < ggml_nbytes(a) : a0 - b0 < ggml_nbytes(b);
}

static bool ssm_conv_nc_supported(int64_t nc) {
    return nc == 3 || nc == 4 || nc == 5 || nc == 9 || nc == 15;
}

static constexpr int SSM_CONV_INPLACE_MAX_T = 8;

ggml_cuda_ssm_conv_alias ggml_cuda_ssm_conv_classify_alias(const ggml_tensor * conv, const ggml_tensor * bias, const ggml_tensor * out) {
    if (out == nullptr || out == conv) {
        return GGML_CUDA_SSM_CONV_ALIAS_NONE;   // unfused: dst of a non-inplace op never overlaps its live srcs
    }
    const ggml_tensor * x = conv->src[0];
    // weights, tree parent / token inputs / state destination, bias: never writable by the fused output
    for (int k = 1; k < GGML_MAX_SRC; ++k) {
        if (ssm_conv_ranges_overlap(out, conv->src[k])) {
            return GGML_CUDA_SSM_CONV_ALIAS_UNSAFE;
        }
    }
    if (bias != nullptr && ssm_conv_ranges_overlap(out, bias)) {
        return GGML_CUDA_SSM_CONV_ALIAS_UNSAFE;
    }
    const bool tree = ggml_get_op_params_i32(conv, 0) == 1 || conv->src[2] != nullptr;
    if (!ssm_conv_ranges_overlap(out, x)) {
        // the chain kernels write dim 0 contiguously: a strided fused output is a layout reject
        return out->nb[0] == sizeof(float) ? GGML_CUDA_SSM_CONV_ALIAS_NONE : GGML_CUDA_SSM_CONV_ALIAS_UNSAFE;
    }
    // overlap with the conv window: only the per-thread self-window placement is safe
    if (tree || x->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return GGML_CUDA_SSM_CONV_ALIAS_UNSAFE;
    }
    const int64_t nc    = conv->src[1]->ne[0];
    const int64_t ncols = x->ne[0];
    const int64_t nr    = x->ne[1];
    const int64_t n_t   = out->ne[1];
    const int64_t n_s   = out->ne[2];
    if (!ssm_conv_nc_supported(nc) || n_t < 1 || n_t > SSM_CONV_INPLACE_MAX_T || ncols != nc - 1 + n_t ||
        out->ne[0] != nr || n_s != x->ne[2] || out->ne[3] != 1 || x->ne[3] != 1) {
        return GGML_CUDA_SSM_CONV_ALIAS_UNSAFE;
    }
    if (out->nb[0] != x->nb[1] || out->nb[1] != sizeof(float) || (n_s > 1 && out->nb[2] != x->nb[2])) {
        return GGML_CUDA_SSM_CONV_ALIAS_UNSAFE;
    }
    if (x->nb[1] < (size_t) ncols * sizeof(float) ||
        (n_s > 1 && x->nb[2] < (size_t) (nr - 1) * x->nb[1] + (size_t) ncols * sizeof(float))) {
        return GGML_CUDA_SSM_CONV_ALIAS_UNSAFE;
    }
    const uintptr_t x_addr = (uintptr_t) x->data;
    const uintptr_t out_addr = (uintptr_t) out->data;
    if (out_addr < x_addr || (out_addr - x_addr) % sizeof(float) != 0 ||
        (out_addr - x_addr) / sizeof(float) > (size_t) (ncols - n_t)) {
        return GGML_CUDA_SSM_CONV_ALIAS_UNSAFE;
    }
    return GGML_CUDA_SSM_CONV_ALIAS_INPLACE_SAFE;
}

template <bool apply_silu>
static void ssm_conv_inplace_f32_cuda(const ggml_tensor * x, const ggml_tensor * w, const float * bias, const ggml_tensor * out,
                                      cudaStream_t stream) {
    const int nc  = (int) w->ne[0];
    const int nr  = (int) x->ne[1];
    const int n_t = (int) out->ne[1];
    const int n_s = (int) out->ne[2];
    const int threads = 64;   // one wave64 per block: decode grids (nr / 64 * n_s) cover the 104 CUs
    const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        ssm_conv_inplace_f32<apply_silu, kNC, SSM_CONV_INPLACE_MAX_T><<<blocks, threads, 0, stream>>>(
            (const float *) x->data, (const float *) w->data, bias, (float *) out->data, x->nb[1], x->nb[2], w->nb[1],
            out->nb[0], out->nb[1], out->nb[2], nr, n_t);
    };
    switch (nc) {
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("in-place SSM_CONV supports kernel sizes 3, 4, 5, 9, 15");
    }
}

// Prefer four waves per block when there are enough blocks to cover the device, otherwise use three.
template <bool apply_silu>
static void ssm_conv_f32_vec4_t1_cuda(const float * x, const float * w, const float * bias, float * dst,
                                      const int64_t x_nb2, const int64_t dst_nb2, const int64_t nr, const int64_t n_s,
                                      const int nsm, cudaStream_t stream) {
    const bool big = ((nr + 255) / 256) * n_s >= nsm;
    if (big) {
        const dim3 blocks(n_s, (nr + 255) / 256, 1);
        ssm_conv_f32_vec4_t1<apply_silu, 256><<<blocks, 256, 0, stream>>>(
            (const float4 *) x, (const float4 *) w, bias, dst, x_nb2 / 16, dst_nb2 / (int64_t) sizeof(float), (int) nr);
    } else {
        const dim3 blocks(n_s, (nr + 191) / 192, 1);
        ssm_conv_f32_vec4_t1<apply_silu, 192><<<blocks, 192, 0, stream>>>(
            (const float4 *) x, (const float4 *) w, bias, dst, x_nb2 / 16, dst_nb2 / (int64_t) sizeof(float), (int) nr);
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    // [INK2-GDN-FUSION-AUDIT] the dispatcher (ggml_cuda_try_fuse) already rejected UNSAFE aliasing
    const ggml_cuda_ssm_conv_alias alias = ggml_cuda_ssm_conv_classify_alias(dst, bias, out);
    GGML_ASSERT(alias != GGML_CUDA_SSM_CONV_ALIAS_UNSAFE);

    if (ggml_get_op_params_i32(dst, 0) == 1) {
        GGML_ASSERT(out->type == GGML_TYPE_F32 && out->nb[0] == sizeof(float));
        ggml_cuda_ssm_conv_stats_add(GGML_CUDA_SSM_CONV_STAT_SCALAR);
        if (fuse_silu) {
            ssm_conv_tree_fused_f32_cuda<true>(dst, out, bias != nullptr ? (const float *) bias->data : nullptr, ctx.stream());
        } else {
            ssm_conv_tree_fused_f32_cuda<false>(dst, out, nullptr, ctx.stream());
        }
        return;
    }

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    // [AK-DTREE-2] tree variant: parent links in src[2]
    const int32_t * parent_d = dst->src[2] != nullptr ? (const int32_t *) dst->src[2]->data : nullptr;
    if (parent_d != nullptr) {
        GGML_ASSERT(dst->src[2]->type == GGML_TYPE_I32 && ggml_is_contiguous(dst->src[2]));
    }

    if (alias == GGML_CUDA_SSM_CONV_ALIAS_INPLACE_SAFE) {
        GGML_ASSERT(fuse_silu && parent_d == nullptr);
        ggml_cuda_ssm_conv_stats_add(GGML_CUDA_SSM_CONV_STAT_SCALAR);
        ssm_conv_inplace_f32_cuda<true>(src0, src1, bias_d, out, stream);
        return;
    }

    // [INK2-GDN-DEPTHMIX] float4 decode path (PR 33507 pattern), alignment-gated with the scalar kernels as fallback
    const bool vec4 = ggml_cuda_ssm_conv_vec4_enabled() && parent_d == nullptr && nc == 4 && n_t == 1 &&
        src0->nb[1] == 4 * sizeof(float) && src0->nb[2] % 16 == 0 && src1->nb[1] == 4 * sizeof(float) &&
        out->nb[0] == sizeof(float) && out->nb[2] % sizeof(float) == 0 &&
        (((uintptr_t) src0_d | (uintptr_t) src1_d) & 15u) == 0 && nr <= INT_MAX;
    if (vec4) {
        ggml_cuda_ssm_conv_stats_add(GGML_CUDA_SSM_CONV_STAT_VEC4);
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        if (fuse_silu) {
            ssm_conv_f32_vec4_t1_cuda<true>(src0_d, src1_d, bias_d, dst_d, src0->nb[2], out->nb[2], nr, n_s, nsm, stream);
        } else {
            ssm_conv_f32_vec4_t1_cuda<false>(src0_d, src1_d, bias_d, dst_d, src0->nb[2], out->nb[2], nr, n_s, nsm, stream);
        }
        return;
    }
    ggml_cuda_ssm_conv_stats_add(GGML_CUDA_SSM_CONV_STAT_SCALAR);

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream, parent_d);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream, parent_d);
    }
}
