#include "convert.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "rope.cuh"
#include "rope-lofar.h"

#if defined(GGML_USE_HIP)
#include <cmath>
#include <cstdlib>

static bool rope_lofar_parse_index(const char * value, char ** end, int32_t & result) {
    if (value == nullptr) {
        return false;
    }
    const long parsed = std::strtol(value, end, 10);
    if (*end == value || parsed < 0 || parsed > INT32_MAX) {
        return false;
    }
    result = static_cast<int32_t>(parsed);
    return true;
}
#endif

static ggml_hip_rope_lofar_cfg rope_lofar_config() {
#if defined(GGML_USE_HIP)
    static const ggml_hip_rope_lofar_cfg cfg = [] {
        ggml_hip_rope_lofar_cfg config;
        const char * enabled = std::getenv("GGML_HIP_ROPE_LOFAR");
        if (enabled == nullptr || enabled[0] != '1' || enabled[1] != '\0') {
            return config;
        }
        config.enabled = true;

        char * end;
        int32_t index;
        if (rope_lofar_parse_index(std::getenv("GGML_HIP_ROPE_LOFAR_SINK"), &end, index) && *end == '\0') {
            config.sink_tokens = index;
        }
        if (rope_lofar_parse_index(std::getenv("GGML_HIP_ROPE_LOFAR_NEAR"), &end, index) && *end == '\0') {
            config.near_window = index;
        }
        int32_t lo, hi;
        if (rope_lofar_parse_index(std::getenv("GGML_HIP_ROPE_LOFAR_BAND"), &end, lo) && *end == ':' &&
            rope_lofar_parse_index(end + 1, &end, hi) && *end == '\0' && lo < hi) {
            config.band_lo = lo;
            config.band_hi = hi;
        }
        if (const char * value = std::getenv("GGML_HIP_ROPE_LOFAR_SCALE")) {
            const float scale = std::strtof(value, &end);
            if (end != value && *end == '\0' && std::isfinite(scale) && scale >= 0.0f && scale <= 1.0f) {
                config.band_scale = scale;
            }
        }
        return config;
    }();
    if (cfg.enabled && cfg.band_lo < cfg.band_hi && cfg.band_scale != 1.0f &&
        GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return cfg;
    }
#endif
    return {};
}

struct rope_corr_dims {
    float v[2];
};


struct mrope_sections {
    int v[4];
};

#if defined(__gfx90a__)
static __device__ __forceinline__ float rope_neox_quad_broadcast(float x) {
    union {
        float f;
        int32_t i;
    } value = {x};

    value.i = __builtin_amdgcn_mov_dpp(value.i, 0x00, 0xf, 0xf, false);

    return value.f;
}
#endif // defined(__gfx90a__)

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_norm(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const ggml_hip_rope_lofar_cfg lofar) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 + i1 * s01 + i2 * s02 + i3 * s03;
    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0;
        idst += row_indices[i2] * set_rows_stride;
    }

    const auto & store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            float2 v = make_float2(x0, x1);
            ggml_cuda_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<half, D>) {
            half2 v = make_half2(x0, x1);
            ggml_cuda_memcpy_1<4>(dst + idst, &v);
        }
    };
    if (i0 >= n_dims) {
        store_coaelsced(x[ix + 0], x[ix + 1]);
        return;
    }

    float theta_base = pos[i2]*powf(theta_scale, i0/2.0f);
    theta_base = ggml_hip_rope_lofar_effective_theta(theta_base, pos[i2], i0 / 2, lofar);

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + 1];

    store_coaelsced(x0 * cos_theta - x1 * sin_theta, x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_neox(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const ggml_hip_rope_lofar_cfg lofar) {
    ggml_cuda_pdl_lc();
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

#if defined(__gfx90a__)
    const int head_blocks = (ne01 + 3) / 4;
    const int i23 = blockIdx.x / head_blocks;
    const int i1  = 4 * (blockIdx.x - i23 * head_blocks) + threadIdx.x;

    if (i0 >= ne00) {
        return;
    }

    const uint32_t i3 = i23 / ne02;
    const uint32_t i2 = i23 - i3 * ne02;
#else
    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;
#endif // defined(__gfx90a__)

    ggml_cuda_pdl_sync();

    float cos_theta = 0.0f;
    float sin_theta = 0.0f;

    if (i0 < n_dims) {
#if defined(__gfx90a__)
        if (threadIdx.x == 0) {
#endif // defined(__gfx90a__)
            float theta_base = pos[i2]*powf(theta_scale, i0/2.0f);
            theta_base = ggml_hip_rope_lofar_effective_theta(theta_base, pos[i2], i0 / 2, lofar);
            const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;
            rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);
#if defined(__gfx90a__)
        }
        cos_theta = rope_neox_quad_broadcast(cos_theta);
        sin_theta = rope_neox_quad_broadcast(sin_theta);
#endif // defined(__gfx90a__)
    }

#if defined(__gfx90a__)
    if (i1 >= ne01) {
        return;
    }
#endif // defined(__gfx90a__)

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 >= n_dims) {
        dst[idst + i0 / 2 + 0] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims/2];

    dst[idst + 0]          = ggml_cuda_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_dims / 2] = ggml_cuda_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

// AK-RF-27B-TAIL-FUSE-2 G6: D may differ from T (F32 rope -> F16 KV cache) and set_rows_stride != 0 writes row
// row_indices[i2] of the cache (ROPE + VIEW + SET_ROWS, as rope_norm / rope_neox); the knob-off call passes D = T, 0.
template <bool forward, bool has_ff, typename T, typename D = T>
static __global__ void rope_multi(const T *            x,
                                  D *                  dst,
                                  const int            ne00,
                                  const int            ne01,
                                  const int            ne02,
                                  const int            s01,
                                  const int            s02,
                                  const int            s03,
                                  const int            s1,
                                  const int            s2,
                                  const int            s3,
                                  const int            n_dims,
                                  const int32_t *      pos,
                                  const float          freq_scale,
                                  const float          ext_factor,
                                  const float          attn_factor,
                                  const rope_corr_dims corr_dims,
                                  const float          theta_scale,
                                  const float *        freq_factors,
                                  const mrope_sections sections,
                                  const bool           is_imrope,
                                  const int64_t *      row_indices,
                                  const int            set_rows_stride,
                                  const ggml_hip_rope_lofar_cfg lofar) {
    const int i0 = 2 * (blockDim.y * blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    ggml_cuda_pdl_sync();
    if (i0 >= n_dims) {
        dst[idst + i0/2 + 0] = ggml_cuda_cast<D>(x[ix + i0/2 + 0]);
        dst[idst + i0/2 + 1] = ggml_cuda_cast<D>(x[ix + i0/2 + 1]);

        return;
    }

    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (i0 / 2) % sect_dims;

    const float theta_pow = powf(theta_scale, i0 / 2.0f); // hoisted out of the 8 M-RoPE sector branches
    int pos_axis = -1;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {         // h
            pos_axis = 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {  // w
            pos_axis = 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {  // t
            pos_axis = 0;
        } else {
            pos_axis = 3;
        }
    } else {
        if (sector < sections.v[0]) {
            pos_axis = 0;
        } else if (sector >= sections.v[0] && sector < sec_w) {
            pos_axis = 1;
        } else if (sector >= sec_w && sector < sec_w + sections.v[2]) {
            pos_axis = 2;
        } else if (sector >= sec_w + sections.v[2]) {
            pos_axis = 3;
        }
    }

    const int32_t position = pos_axis < 0 ? 0 : pos[i2 + ne02 * pos_axis];
    float theta_base = pos_axis < 0 ? 0.0f : position * theta_pow;
    theta_base = ggml_hip_rope_lofar_effective_theta(theta_base, position, i0 / 2, lofar);

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims/2];

    dst[idst + 0]        = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
    dst[idst + n_dims/2] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
}

template <bool forward, bool has_ff, typename T>
static __global__ void rope_vision(const T *            x,
                                   T *                  dst,
                                   const int            ne00,
                                   const int            ne01,
                                   const int            ne02,
                                   const int            s01,
                                   const int            s02,
                                   const int            s03,
                                   const int            s1,
                                   const int            s2,
                                   const int            s3,
                                   const int            n_dims,
                                   const int32_t *      pos,
                                   const float          freq_scale,
                                   const float          ext_factor,
                                   const float          attn_factor,
                                   const rope_corr_dims corr_dims,
                                   const float          theta_scale,
                                   const float *        freq_factors,
                                   const mrope_sections sections) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();
    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (sector < sections.v[0]) {
        const int p = sector;
        theta_base  = pos[i2] * powf(theta_scale, p);
    } else if (sector >= sections.v[0] && sector < sec_w) {
        const int p = sector - sections.v[0];
        theta_base  = pos[i2 + ne02] * powf(theta_scale, p);
    }

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims];

    dst[idst + 0]      = x0*cos_theta - x1*sin_theta;
    dst[idst + n_dims] = x0*sin_theta + x1*cos_theta;
}

template <bool forward, typename T, typename D>
static void rope_norm_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    const auto lofar = rope_lofar_config();
    if (freq_factors == nullptr) {
        rope_norm<forward, false><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, lofar);
    } else {
        rope_norm<forward, true><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, lofar);
    }
}

template <bool forward, typename T, typename D>
static void rope_neox_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const bool use_quad_broadcast = ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_CDNA2;
    const dim3 block_dims = use_quad_broadcast ?
        dim3(4, CUDA_ROPE_BLOCK_SIZE / 4, 1) : dim3(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_y = (ne00 + 2 * block_dims.y - 1) / (2 * block_dims.y);
    const int n_blocks_x = use_quad_broadcast ? (nr / ne01) * ((ne01 + 3) / 4) : nr;
    const dim3 block_nums(n_blocks_x, n_blocks_y, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};

    const auto lofar = rope_lofar_config();
    if (freq_factors == nullptr) {
        ggml_cuda_kernel_launch(rope_neox<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, lofar);
    } else {
        ggml_cuda_kernel_launch(rope_neox<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, lofar);
    }
}

template <bool forward, typename T, typename D = T>
static void rope_multi_cuda(const T *            x,
                            D *                  dst,
                            const int            ne00,
                            const int            ne01,
                            const int            ne02,
                            const int            s01,
                            const int            s02,
                            const int            s03,
                            const int            s1,
                            const int            s2,
                            const int            s3,
                            const int            n_dims,
                            const int            nr,
                            const int32_t *      pos,
                            const float          freq_scale,
                            const float          freq_base,
                            const float          ext_factor,
                            const float          attn_factor,
                            const rope_corr_dims corr_dims,
                            const float *        freq_factors,
                            const mrope_sections sections,
                            const bool           is_imrope,
                            cudaStream_t         stream,
                            const int64_t *      row_indices     = nullptr,
                            const int            set_rows_stride = 0) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    const auto lofar = rope_lofar_config();
    if (freq_factors == nullptr) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, lofar);
    } else {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, lofar);
    }
}

template <bool forward, typename T>
static void rope_vision_cuda(const T *            x,
                             T *                  dst,
                             const int            ne00,
                             const int            ne01,
                             const int            ne02,
                             const int            s01,
                             const int            s02,
                             const int            s03,
                             const int            s1,
                             const int            s2,
                             const int            s3,
                             const int            n_dims,
                             const int            nr,
                             const int32_t *      pos,
                             const float          freq_scale,
                             const float          freq_base,
                             const float          ext_factor,
                             const float          attn_factor,
                             const rope_corr_dims corr_dims,
                             const float *        freq_factors,
                             const mrope_sections sections,
                             cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);
    // break down (head_dim, heads, seq) into (CUDA_ROPE_BLOCK_SIZE, x, heads * seq)
    // where x ~= ceil(head_dim / CUDA_ROPE_BLOCK_SIZE);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    if (freq_factors == nullptr) {
        rope_vision<forward, false, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    } else {
        rope_vision<forward, true, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    }
}

template <bool forward>
void ggml_cuda_op_rope_impl(ggml_backend_cuda_context & ctx,
                            ggml_tensor *               dst,
                            const ggml_tensor *         set_rows = nullptr) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;

    void *          dst_d           = dst->data;
    const int64_t * row_indices     = nullptr;
    ggml_type       dst_type        = dst->type;
    int             set_rows_stride = 0;

    if (set_rows != nullptr) {
        GGML_ASSERT(forward);
        dst_d           = set_rows->data;
        row_indices     = (const int64_t *) set_rows->src[1]->data;
        dst_type        = set_rows->type;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    // When not fused, src0 and dst types must match
    // When fused (ROPE+VIEW+SET_ROWS), src0 may be F32 and dst may be F16
    GGML_ASSERT(src0->type == dst->type || (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    const size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    const size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    const size_t s3 = dst->nb[3] / ggml_type_size(dst->type);

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    //const int n_ctx      = ((int32_t *) dst->op_params)[3];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    mrope_sections sections;

    // RoPE alteration for extended context
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const bool is_neox = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 || sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00/2);
    }

    const int32_t * pos = (const int32_t *) src1_d;

    const float * freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *) src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);

    // compute
    if (is_neox) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_mrope && !is_vision) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {   // AK-RF-27B-TAIL-FUSE-2 G6 fused set_rows only
            GGML_ASSERT(set_rows != nullptr);
            rope_multi_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                     s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                     corr_dims, freq_factors, sections, is_imrope, stream, row_indices, set_rows_stride);
        } else if (src0->type == GGML_TYPE_F32) {
            rope_multi_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                     s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                     corr_dims, freq_factors, sections, is_imrope, stream, row_indices, set_rows_stride);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_multi_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                     s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                     corr_dims, freq_factors, sections, is_imrope, stream, row_indices, set_rows_stride);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_vision) {
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    }
}

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<true>(ctx, dst);
}

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<false>(ctx, dst);
}

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * set_rows) {
    ggml_cuda_op_rope_impl<true>(ctx, rope, set_rows);
}

#if defined(GGML_USE_HIP)
// WAVE 25C: 1-wave64-per-head fused RMS_NORM(256) + MUL(w) + ROPE_MULTI (forward, F32->F32, !has_ff).
// Eliminates rms_norm_f32<256> launches (340/tg16 on 35B, 544/tg16 on 27B) and replaces 256T rope_multi
// with 0-LDS, 0-barrier, 0-divmod in-register RMSNorm -> weight mul -> IMRoPE/MRoPE.
static __device__ __forceinline__ void rope_multi_cos_sin_f32(
        const int i0, const int i2, const int ne02,
        const int32_t * __restrict__ pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const mrope_sections sections, const bool is_imrope,
        float & cos_theta, float & sin_theta) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (i0 / 2) % sect_dims;

    // Wave 18E-RoPE: hoist powf(theta_scale, i0 / 2.0f) once out of all 8 divergent M-RoPE branches (-58% gfx90a ISA, 7->1 v_exp_f32)
    const float theta_power = powf(theta_scale, i0 / 2.0f);
    float theta_base = 0.0f;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            theta_base = pos[i2 + ne02 * 1] * theta_power;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            theta_base = pos[i2 + ne02 * 2] * theta_power;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            theta_base = pos[i2] * theta_power;
        } else {
            theta_base = pos[i2 + ne02 * 3] * theta_power;
        }
    } else {
        if (sector < sections.v[0]) {
            theta_base = pos[i2] * theta_power;
        } else if (sector < sec_w) {
            theta_base = pos[i2 + ne02 * 1] * theta_power;
        } else if (sector < sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 2] * theta_power;
        } else {
            theta_base = pos[i2 + ne02 * 3] * theta_power;
        }
    }
    rope_yarn<true>(theta_base, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);
}

template <int N_DIMS>
static __global__ void __launch_bounds__(64, 8)
k_rms_norm_mul_rope_multi_256(
        const float * __restrict__   x,
        const float * __restrict__   w,
        float * __restrict__         dst,
        const int64_t                s01,
        const int64_t                s02,
        const int64_t                s1,
        const int64_t                s2,
        const int                    ne02,
        const float                  eps,
        const int32_t * __restrict__ pos,
        const float                  freq_scale,
        const float                  ext_factor,
        const float                  attn_factor,
        const rope_corr_dims         corr_dims,
        const float                  theta_scale,
        const mrope_sections         sections,
        const bool                   is_imrope) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int i1   = (int) blockIdx.x;
    const int i2   = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;

    const float * x_row   = x   + (int64_t) i1 * s01 + (int64_t) i2 * s02;
    float *       dst_row = dst + (int64_t) i1 * s1  + (int64_t) i2 * s2;

    float v0 = x_row[lane +   0];
    float v1 = x_row[lane +  64];
    float v2 = x_row[lane + 128];
    float v3 = x_row[lane + 192];

    const float sq0 = warp_reduce_sum<64, false>(v0 * v0);
    const float sq1 = warp_reduce_sum<64, false>(v1 * v1);
    const float sq2 = warp_reduce_sum<64, false>(v2 * v2);
    const float sq3 = warp_reduce_sum<64, false>(v3 * v3);
    const float sq  = (sq0 + sq1) + (sq2 + sq3);
    const float scale = rsqrtf(sq / 256.0f + eps);

    v0 = v0 * scale * w[lane +   0];
    v1 = v1 * scale * w[lane +  64];
    v2 = v2 * scale * w[lane + 128];
    v3 = v3 * scale * w[lane + 192];

    if constexpr (N_DIMS == 64) {
        const int i0 = 2 * (lane & 31);
        float c, s;
        rope_multi_cos_sin_f32(i0, i2, ne02, pos, freq_scale, ext_factor, attn_factor,
                               corr_dims, theta_scale, sections, is_imrope, c, s);
        const float vp = __shfl_xor(v0, 32, 64);
        dst_row[lane +   0] = (lane < 32) ? (v0 * c - vp * s) : (vp * s + v0 * c);
        dst_row[lane +  64] = v1;
        dst_row[lane + 128] = v2;
        dst_row[lane + 192] = v3;
    } else if constexpr (N_DIMS == 128) {
        const int i0 = 2 * lane;
        float c, s;
        rope_multi_cos_sin_f32(i0, i2, ne02, pos, freq_scale, ext_factor, attn_factor,
                               corr_dims, theta_scale, sections, is_imrope, c, s);
        dst_row[lane +   0] = v0 * c - v1 * s;
        dst_row[lane +  64] = v0 * s + v1 * c;
        dst_row[lane + 128] = v2;
        dst_row[lane + 192] = v3;
    } else {
        static_assert(N_DIMS == 256, "N_DIMS must be 64, 128, or 256");
        float c0, s0, c1, s1_;
        rope_multi_cos_sin_f32(2 * lane,       i2, ne02, pos, freq_scale, ext_factor, attn_factor,
                               corr_dims, theta_scale, sections, is_imrope, c0, s0);
        rope_multi_cos_sin_f32(2 * lane + 128, i2, ne02, pos, freq_scale, ext_factor, attn_factor,
                               corr_dims, theta_scale, sections, is_imrope, c1, s1_);
        dst_row[lane +   0] = v0 * c0 - v2 * s0;
        dst_row[lane +  64] = v1 * c1 - v3 * s1_;
        dst_row[lane + 128] = v0 * s0 + v2 * c0;
        dst_row[lane + 192] = v1 * s1_ + v3 * c1;
    }
#else
    GGML_UNUSED_VARS(x, w, dst, s01, s02, s1, s2, ne02, eps, pos, freq_scale, ext_factor, attn_factor,
                     corr_dims, theta_scale, sections, is_imrope);
    NO_DEVICE_CODE;
#endif
}

// WAVE 30D (GGML_HIP_QSA_NORM_ROPE_W30D=1 default, =0 disables): head_dim=128 twin of the kernel above for the
// Qwen4 QSA indexer q/k (idx_dim=128, n_rot=64), which the ne[0]==256 planner check used to reject (20 rms_norm_f32<256>
// + 20 rope_multi launches/tok). Bit-exact vs rms_norm_f32<256,true> + rope_multi: thread t of warps 0/1 holds x[t] /
// x[64+t] there too, warps 2/3 add 0.0f, and the DPP block reduce yields (sq0 + sq1) + 0; mean = sum / 128.
template <int N_DIMS>
static __global__ void __launch_bounds__(64, 8)
k_rms_norm_mul_rope_multi_128(
        const float * __restrict__   x,
        const float * __restrict__   w,
        float * __restrict__         dst,
        const int64_t                s01,
        const int64_t                s02,
        const int64_t                s1,
        const int64_t                s2,
        const int                    ne02,
        const float                  eps,
        const int32_t * __restrict__ pos,
        const float                  freq_scale,
        const float                  ext_factor,
        const float                  attn_factor,
        const rope_corr_dims         corr_dims,
        const float                  theta_scale,
        const mrope_sections         sections,
        const bool                   is_imrope) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int i1   = (int) blockIdx.x;
    const int i2   = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;

    const float * x_row   = x   + (int64_t) i1 * s01 + (int64_t) i2 * s02;
    float *       dst_row = dst + (int64_t) i1 * s1  + (int64_t) i2 * s2;

    float v0 = x_row[lane +  0];
    float v1 = x_row[lane + 64];

    const float sq0 = warp_reduce_sum<64, false>(v0 * v0);
    const float sq1 = warp_reduce_sum<64, false>(v1 * v1);
    const float sq  = sq0 + sq1;
    const float scale = rsqrtf(sq / 128.0f + eps);

    v0 = v0 * scale * w[lane +  0];
    v1 = v1 * scale * w[lane + 64];

    if constexpr (N_DIMS == 64) {
        const int i0 = 2 * (lane & 31);
        float c, s;
        rope_multi_cos_sin_f32(i0, i2, ne02, pos, freq_scale, ext_factor, attn_factor,
                               corr_dims, theta_scale, sections, is_imrope, c, s);
        const float vp = __shfl_xor(v0, 32, 64);
        dst_row[lane +  0] = (lane < 32) ? (v0 * c - vp * s) : (vp * s + v0 * c);
        dst_row[lane + 64] = v1;
    } else {
        static_assert(N_DIMS == 128, "N_DIMS must be 64 or 128");
        const int i0 = 2 * lane;
        float c, s;
        rope_multi_cos_sin_f32(i0, i2, ne02, pos, freq_scale, ext_factor, attn_factor,
                               corr_dims, theta_scale, sections, is_imrope, c, s);
        dst_row[lane +  0] = v0 * c - v1 * s;
        dst_row[lane + 64] = v0 * s + v1 * c;
    }
#else
    GGML_UNUSED_VARS(x, w, dst, s01, s02, s1, s2, ne02, eps, pos, freq_scale, ext_factor, attn_factor,
                     corr_dims, theta_scale, sections, is_imrope);
    NO_DEVICE_CODE;
#endif
}

static bool ggml_hip_qsa_norm_rope_w30d_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_QSA_NORM_ROPE_W30D");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}
#endif

bool ggml_cuda_op_rms_norm_mul_rope_multi_256(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms_norm_node,
        const ggml_tensor * mul_node,
        ggml_tensor * rope_node) {
#if defined(GGML_USE_HIP)
    if (!GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    if (rope_lofar_config().enabled) {
        return false;
    }
    const ggml_tensor * x = rms_norm_node->src[0];
    const ggml_tensor * w = (mul_node->src[0] == rms_norm_node) ? mul_node->src[1] : mul_node->src[0];
    const ggml_tensor * pos_t = rope_node->src[1];
    if (x == nullptr || w == nullptr || pos_t == nullptr || rope_node->src[2] != nullptr) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || rope_node->type != GGML_TYPE_F32 ||
        pos_t->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t head_dim = x->ne[0];
    if (head_dim != 256 && !(head_dim == 128 && ggml_hip_qsa_norm_rope_w30d_enabled())) {
        return false;
    }
    if (x->ne[3] != 1 || rope_node->ne[3] != 1 ||
        !ggml_are_same_shape(x, rope_node) || w->ne[0] != head_dim || ggml_nrows(w) != 1 || !ggml_is_contiguous(w)) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || (x->nb[1] % sizeof(float)) != 0 || (x->nb[2] % sizeof(float)) != 0 ||
        rope_node->nb[0] != sizeof(float) || (rope_node->nb[1] % sizeof(float)) != 0 || (rope_node->nb[2] % sizeof(float)) != 0) {
        return false;
    }

    float eps = 0.0f;
    memcpy(&eps, rms_norm_node->op_params, sizeof(float));
    if (!(eps >= 0.0f)) {
        return false;
    }

    const int n_dims     = ((const int32_t *) rope_node->op_params)[1];
    const int mode       = ((const int32_t *) rope_node->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope_node->op_params)[4];
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;
    if (!is_mrope || is_vision || (n_dims != 64 && n_dims != 128 && n_dims != 256) || n_dims > head_dim) {
        return false;
    }

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope_node->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope_node->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope_node->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope_node->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope_node->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope_node->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope_node->op_params + 11, sizeof(int) * 4);
    if (sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3] <= 0) {
        return false;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    const int64_t s01 = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t s02 = (int64_t) (x->nb[2] / sizeof(float));
    const int64_t s1  = (int64_t) (rope_node->nb[1] / sizeof(float));
    const int64_t s2  = (int64_t) (rope_node->nb[2] / sizeof(float));
    const dim3 grid((unsigned) x->ne[1], (unsigned) x->ne[2], 1);
    const dim3 block(64, 1, 1);
    cudaStream_t stream = ctx.stream();

    if (head_dim == 128) {
        if (n_dims == 64) {
            k_rms_norm_mul_rope_multi_128<64><<<grid, block, 0, stream>>>(
                (const float *) x->data, (const float *) w->data, (float *) rope_node->data,
                s01, s02, s1, s2, (int) x->ne[2], eps, (const int32_t *) pos_t->data,
                freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_imrope);
        } else {
            k_rms_norm_mul_rope_multi_128<128><<<grid, block, 0, stream>>>(
                (const float *) x->data, (const float *) w->data, (float *) rope_node->data,
                s01, s02, s1, s2, (int) x->ne[2], eps, (const int32_t *) pos_t->data,
                freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_imrope);
        }
    } else if (n_dims == 64) {
        k_rms_norm_mul_rope_multi_256<64><<<grid, block, 0, stream>>>(
            (const float *) x->data, (const float *) w->data, (float *) rope_node->data,
            s01, s02, s1, s2, (int) x->ne[2], eps, (const int32_t *) pos_t->data,
            freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_imrope);
    } else if (n_dims == 128) {
        k_rms_norm_mul_rope_multi_256<128><<<grid, block, 0, stream>>>(
            (const float *) x->data, (const float *) w->data, (float *) rope_node->data,
            s01, s02, s1, s2, (int) x->ne[2], eps, (const int32_t *) pos_t->data,
            freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_imrope);
    } else {
        k_rms_norm_mul_rope_multi_256<256><<<grid, block, 0, stream>>>(
            (const float *) x->data, (const float *) w->data, (float *) rope_node->data,
            s01, s02, s1, s2, (int) x->ne[2], eps, (const int32_t *) pos_t->data,
            freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, is_imrope);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, rms_norm_node, mul_node, rope_node);
    return false;
#endif
}

#if defined(GGML_USE_HIP)
// WAVE 32I: one wave64 per (head, token). Every stage is the arithmetic of the kernel it replaces:
//   k_rms_norm_mul_rope_multi_256<64> -> [fwht_cuda<256>] -> k_set_rows / k_set_rows_quant_q8_0_w32
// w32i_f32_seam stands where the F32 intermediate used to be stored and reloaded: it keeps the compiler from contracting
// or narrowing across the old kernel boundary, so each stage rounds exactly as it did in its own kernel.
struct w32i_dst {
    char *          data;
    const int64_t * rows;
    int64_t         nb_row;   // bytes between cache rows
    int64_t         nb_head;  // bytes between heads inside the cache
};

struct w32i_args {
    const float *   x;
    const float *   w;
    const int32_t * pos;
    const float *   v;        // V source (F32), HAS_V only
    int64_t         s01, s02; // x strides: head, token (elements)
    int64_t         v_s_head, v_s_tok;
    w32i_dst        k_dst;
    w32i_dst        v_dst;
    int             ne02;
    float           eps;
    float           freq_scale, ext_factor, attn_factor, theta_scale;
    float           fwht_scale;
    rope_corr_dims  corr_dims;
    mrope_sections  sections;
    bool            is_imrope;
};

static __device__ __forceinline__ float w32i_f32_seam(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v));
#endif
    return v;
}

// 64 consecutive elements (one per lane) starting at element 64*seg of the head
template <bool Q8>
static __device__ __forceinline__ void w32i_store(char * head, const int seg, const int lane, const float v) {
    if constexpr (Q8) {
        // as k_set_rows_quant_q8_0_w32
        const int sub = lane & 31;
        float amax = fabsf(v);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
        }
        const float d  = amax / ((1 << 7) - 1);
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        block_q8_0 * blk = (block_q8_0 *) head + 2 * seg + (lane >> 5);
        if (sub == 0) {
            blk->d = d;
        }
        blk->qs[sub] = (int8_t) roundf(v * id);
    } else {
        ((half *) head)[64 * seg + lane] = ggml_cuda_cast<half>(v);
    }
}

template <bool Q8, bool FWHT, bool HAS_V>
static __global__ void __launch_bounds__(64, 8)
k_norm_rope_set_rows_w32i(const w32i_args a) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    const int i1   = (int) blockIdx.x;
    const int i2   = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;

    const float * x_row = a.x + (int64_t) i1 * a.s01 + (int64_t) i2 * a.s02;

    float r[4];
    r[0] = x_row[lane +   0];
    r[1] = x_row[lane +  64];
    r[2] = x_row[lane + 128];
    r[3] = x_row[lane + 192];

    const float sq0 = warp_reduce_sum<64, false>(r[0] * r[0]);
    const float sq1 = warp_reduce_sum<64, false>(r[1] * r[1]);
    const float sq2 = warp_reduce_sum<64, false>(r[2] * r[2]);
    const float sq3 = warp_reduce_sum<64, false>(r[3] * r[3]);
    const float sq  = (sq0 + sq1) + (sq2 + sq3);
    const float scale = rsqrtf(sq / 256.0f + a.eps);

    r[0] = r[0] * scale * a.w[lane +   0];
    r[1] = r[1] * scale * a.w[lane +  64];
    r[2] = r[2] * scale * a.w[lane + 128];
    r[3] = r[3] * scale * a.w[lane + 192];

    {
        const int i0 = 2 * (lane & 31);
        float c, s;
        rope_multi_cos_sin_f32(i0, i2, a.ne02, a.pos, a.freq_scale, a.ext_factor, a.attn_factor,
                               a.corr_dims, a.theta_scale, a.sections, a.is_imrope, c, s);
        const float v0 = r[0];
        const float vp = __shfl_xor(v0, 32, 64);
        r[0] = (lane < 32) ? (v0 * c - vp * s) : (vp * s + v0 * c);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        r[j] = w32i_f32_seam(r[j]);
    }

    if constexpr (FWHT) {
        // as fwht_cuda<256>
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r[j] = r[j] * a.fwht_scale;
        }
#pragma unroll
        for (int h = 1; h < 64; h *= 2) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float val  = r[j];
                const float val2 = __shfl_xor(val, h, 64);
                r[j] = (lane & h) == 0 ? val + val2 : val2 - val;
            }
        }
#pragma unroll
        for (int step = 1; step < 4; step *= 2) {
#pragma unroll
            for (int j = 0; j < 4; j += 2 * step) {
#pragma unroll
                for (int k = 0; k < step; ++k) {
                    const float p = r[j + k];
                    const float q = r[j + k + step];
                    r[j + k]        = p + q;
                    r[j + k + step] = p - q;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r[j] = w32i_f32_seam(r[j]);
        }
    }

    char * k_head = a.k_dst.data + a.k_dst.rows[i2] * a.k_dst.nb_row + (int64_t) i1 * a.k_dst.nb_head;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w32i_store<Q8>(k_head, j, lane, r[j]);
    }

    if constexpr (HAS_V) {
        const float * v_row  = a.v + (int64_t) i1 * a.v_s_head + (int64_t) i2 * a.v_s_tok;
        char *        v_head = a.v_dst.data + a.v_dst.rows[i2] * a.v_dst.nb_row + (int64_t) i1 * a.v_dst.nb_head;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w32i_store<Q8>(v_head, j, lane, v_row[64 * j + lane]);
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// Map a SET_ROWS of [256, n_head, n_tokens] F32 data to per-(head, token) strides. Accepts both KV layouts of
// llama_kv_cache::cpy_k / cpy_v: merged rows [256*n_head, n_tokens] and head-major [256, n_tokens, n_head].
static bool w32i_map_set_rows(const ggml_tensor * sr, const int64_t n_head, const int64_t n_tok,
                              w32i_dst & dst, int64_t & s_head, int64_t & s_tok) {
    const ggml_tensor * src = sr->src[0];
    const ggml_tensor * idx = sr->src[1];
    if (sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (src->type != GGML_TYPE_F32 || src->nb[0] != sizeof(float) || src->ne[1] != n_tok || src->ne[3] != 1 ||
        src->nb[1] % sizeof(float) != 0 || src->nb[2] % sizeof(float) != 0 ||
        idx->type != GGML_TYPE_I64 || idx->nb[0] != sizeof(int64_t) || idx->ne[0] != n_tok || ggml_nrows(idx) != 1 ||
        sr->nb[0] != ggml_type_size(sr->type) || sr->ne[0] != src->ne[0]) {
        return false;
    }
    dst.data   = (char *) sr->data;
    dst.rows   = (const int64_t *) idx->data;
    dst.nb_row = (int64_t) sr->nb[1];
    s_tok      = (int64_t) (src->nb[1] / sizeof(float));
    if (src->ne[0] == 256 * n_head && src->ne[2] == 1) {
        dst.nb_head = (int64_t) ggml_row_size(sr->type, 256);
        s_head      = 256;
        return true;
    }
    if (src->ne[0] == 256 && src->ne[2] == n_head) {
        dst.nb_head = (int64_t) sr->nb[2];
        s_head      = (int64_t) (src->nb[2] / sizeof(float));
        return true;
    }
    return false;
}

template <bool Q8, bool FWHT>
static void w32i_launch(const w32i_args & a, const bool has_v, const dim3 grid, cudaStream_t stream) {
    const dim3 block(64, 1, 1);
    if (has_v) {
        k_norm_rope_set_rows_w32i<Q8, FWHT, true ><<<grid, block, 0, stream>>>(a);
    } else {
        k_norm_rope_set_rows_w32i<Q8, FWHT, false><<<grid, block, 0, stream>>>(a);
    }
}
#endif // GGML_USE_HIP

bool ggml_cuda_op_norm_rope_set_rows_w32i(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms_norm_node,
        const ggml_tensor * mul_node,
        const ggml_tensor * rope_node,
        const ggml_tensor * fwht_node,
        ggml_tensor *       set_rows_k,
        ggml_tensor *       set_rows_v) {
#if defined(GGML_USE_HIP)
    if (!GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    if (rope_lofar_config().enabled) {
        return false;
    }
    const ggml_tensor * x     = rms_norm_node->src[0];
    const ggml_tensor * w     = (mul_node->src[0] == rms_norm_node) ? mul_node->src[1] : mul_node->src[0];
    const ggml_tensor * pos_t = rope_node->src[1];
    if (rope_node->src[2] != nullptr || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        rope_node->type != GGML_TYPE_F32 || pos_t->type != GGML_TYPE_I32) {
        return false;
    }
    if (x->ne[0] != 256 || x->ne[3] != 1 || ggml_is_empty(x) || !ggml_are_same_shape(x, rope_node) ||
        !ggml_is_contiguous(rope_node) || w->ne[0] != 256 || ggml_nrows(w) != 1 || !ggml_is_contiguous(w) ||
        x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0) {
        return false;
    }
    const int64_t n_head = x->ne[1];
    const int64_t n_tok  = x->ne[2];

    w32i_args a = {};
    memcpy(&a.eps, rms_norm_node->op_params, sizeof(float));
    if (!(a.eps >= 0.0f)) {
        return false;
    }

    const int32_t * op         = (const int32_t *) rope_node->op_params;
    const int       n_dims     = op[1];
    const int       mode       = op[2];
    const int       n_ctx_orig = op[4];
    if (!(mode & GGML_ROPE_TYPE_MROPE) || mode == GGML_ROPE_TYPE_VISION || n_dims != 64) {
        return false;
    }
    float freq_base, beta_fast, beta_slow;
    memcpy(&freq_base,     op +  5, sizeof(float));
    memcpy(&a.freq_scale,  op +  6, sizeof(float));
    memcpy(&a.ext_factor,  op +  7, sizeof(float));
    memcpy(&a.attn_factor, op +  8, sizeof(float));
    memcpy(&beta_fast,     op +  9, sizeof(float));
    memcpy(&beta_slow,     op + 10, sizeof(float));
    memcpy(&a.sections.v,  op + 11, sizeof(int) * 4);
    if (a.sections.v[0] + a.sections.v[1] + a.sections.v[2] + a.sections.v[3] <= 0) {
        return false;
    }
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, a.corr_dims.v);
    a.theta_scale = powf(freq_base, -2.0f / n_dims);
    a.is_imrope   = mode == GGML_ROPE_TYPE_IMROPE;

    if (fwht_node != nullptr) {
        // one 256-point transform per head, i.e. per workgroup
        if (fwht_node->type != GGML_TYPE_F32 || fwht_node->ne[0] != 256 || !ggml_is_contiguous(fwht_node) ||
            ggml_nelements(fwht_node) != ggml_nelements(rope_node) || !ggml_is_contiguous(fwht_node->src[1]) ||
            fwht_node->src[1]->ne[0] != 256 || fwht_node->src[1]->data != rope_node->data) {
            return false;
        }
        a.fwht_scale = 1 / sqrtf(256);
    }

    // the K source must be exactly the (elided) rope / fwht output, seen as [256, n_head, n_tokens]
    const void * k_mem = fwht_node != nullptr ? fwht_node->data : rope_node->data;
    int64_t s_head = 0;
    int64_t s_tok  = 0;
    if (set_rows_k->src[0]->data != k_mem || !w32i_map_set_rows(set_rows_k, n_head, n_tok, a.k_dst, s_head, s_tok) ||
        s_head != 256 || s_tok != 256 * n_head) {
        return false;
    }
    if (set_rows_v != nullptr) {
        if (set_rows_v->type != set_rows_k->type ||
            !w32i_map_set_rows(set_rows_v, n_head, n_tok, a.v_dst, a.v_s_head, a.v_s_tok)) {
            return false;
        }
        a.v = (const float *) set_rows_v->src[0]->data;
    }

    a.x    = (const float *) x->data;
    a.w    = (const float *) w->data;
    a.pos  = (const int32_t *) pos_t->data;
    a.s01  = (int64_t) (x->nb[1] / sizeof(float));
    a.s02  = (int64_t) (x->nb[2] / sizeof(float));
    a.ne02 = (int) n_tok;

    const dim3   grid((unsigned) n_head, (unsigned) n_tok, 1);
    cudaStream_t stream = ctx.stream();
    const bool   has_v  = set_rows_v != nullptr;
    if (set_rows_k->type == GGML_TYPE_Q8_0) {
        if (fwht_node != nullptr) {
            w32i_launch<true, true>(a, has_v, grid, stream);
        } else {
            w32i_launch<true, false>(a, has_v, grid, stream);
        }
    } else {
        if (fwht_node != nullptr) {
            return false;   // the KV cache only rotates when it is quantized
        }
        w32i_launch<false, false>(a, has_v, grid, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, rms_norm_node, mul_node, rope_node, fwht_node, set_rows_k, set_rows_v);
    return false;
#endif
}
