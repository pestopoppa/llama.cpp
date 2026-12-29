#include "utility-2d-coalesce.cuh"

#if defined(GGML_USE_HIP)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

constexpr unsigned tile_width = 64;
constexpr unsigned max_batch = 65535;

constexpr bool stateless(ggml_op op, int32_t unary) {
    return op == GGML_OP_SCALE || op == GGML_OP_RMS_NORM ||
           (op == GGML_OP_UNARY && unary == GGML_UNARY_OP_RELU);
}

static_assert(!stateless(GGML_OP_CPY, 0), "copy into cache must use the original dispatch");
static_assert(!stateless(GGML_OP_SET_ROWS, 0), "row writes must use the original dispatch");
static_assert(!stateless(GGML_OP_GATED_DELTA_NET, 0), "recurrent state must use the original dispatch");

constexpr bool disjoint(uintptr_t a, uintptr_t a_end, uintptr_t b, uintptr_t b_end) {
    return a_end <= b || b_end <= a;
}

static_assert(!disjoint(4, 12, 4, 12) && !disjoint(4, 12, 8, 16), "reject output aliases");

bool tensor_range(const ggml_tensor * tensor, uintptr_t & begin, uintptr_t & end) {
    begin = reinterpret_cast<uintptr_t>(tensor->data);
    const size_t row_bytes = size_t(tensor->ne[0]) * sizeof(float);
    const size_t gaps = size_t(tensor->ne[1] - 1);
    const size_t stride = tensor->nb[1];
    if (!begin || begin % alignof(float) || tensor->nb[0] != sizeof(float) ||
            stride < row_bytes || stride % sizeof(float) ||
            row_bytes > UINTPTR_MAX - begin || stride > (UINTPTR_MAX - begin - row_bytes) / gaps) {
        return false;
    }
    end = begin + gaps * stride + row_bytes;
    return true;
}

struct affine_rows {
    const float * src;
    float * dst;
    size_t src_stride;
    size_t dst_stride;
    unsigned width;
};

__global__ __launch_bounds__(tile_width) void utility_2d_affine_f32(
        affine_rows rows, bool relu, float scale, float bias) {
    const unsigned column = blockIdx.x * tile_width + threadIdx.x;
    const unsigned token = blockIdx.y;
    if (column < rows.width) {
        const float input = rows.src[token * rows.src_stride + column];
        rows.dst[token * rows.dst_stride + column] = relu ? fmaxf(input, 0.0f) : scale * input + bias;
    }
}

__global__ __launch_bounds__(tile_width) void utility_2d_rms_f32(affine_rows rows, float eps) {
    const unsigned token = blockIdx.y;
    const float * src = rows.src + token * rows.src_stride;
    float * dst = rows.dst + token * rows.dst_stride;

    // One x tile owns the entire reduction for this token.
    float squares = 0.0f;
    for (unsigned col = threadIdx.x; col < rows.width; col += tile_width) {
        squares += src[col] * src[col];
    }
    for (unsigned step = tile_width / 2; step; step /= 2) {
        squares += __shfl_down(squares, step, tile_width);
    }
    const float inv_rms = rsqrtf(__shfl(squares, 0, tile_width) / rows.width + eps);
    for (unsigned col = threadIdx.x; col < rows.width; col += tile_width) {
        dst[col] = src[col] * inv_rms;
    }
}

} // namespace

bool ggml_hip_utility_2d_eligible(const ggml_tensor * dst, bool independent_tokens) {
    if (!independent_tokens || !dst || dst->view_src || !stateless(dst->op, dst->op_params[0])) {
        return false;
    }

    const ggml_tensor * src = dst->src[0];
    if (!src || src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            dst->ne[0] <= 0 || dst->ne[0] > INT32_MAX ||
            dst->ne[1] < 2 || dst->ne[1] > max_batch) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            return false;
        }
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (src->ne[i] != dst->ne[i] || (i >= 2 && dst->ne[i] != 1)) {
            return false;
        }
    }

    uintptr_t src_begin, src_end, dst_begin, dst_end;
    return tensor_range(src, src_begin, src_end) && tensor_range(dst, dst_begin, dst_end) &&
           disjoint(src_begin, src_end, dst_begin, dst_end);
}

hipError_t ggml_hip_utility_2d_coalesce(
        ggml_tensor * dst, bool independent_tokens, const char * gcn_arch, hipStream_t stream) {
    const char * enabled = std::getenv("GGML_HIP_2D_UTIL_COALESCE");
    if (!enabled || std::strcmp(enabled, "1") != 0 ||
            !gcn_arch || std::strncmp(gcn_arch, "gfx90a", 6) != 0 ||
            (gcn_arch[6] != '\0' && gcn_arch[6] != ':') ||
            !ggml_hip_utility_2d_eligible(dst, independent_tokens)) {
        return hipErrorNotSupported;
    }

    const ggml_tensor * src = dst->src[0];
    const affine_rows rows = {static_cast<const float *>(src->data), static_cast<float *>(dst->data),
                              src->nb[1] / sizeof(float), dst->nb[1] / sizeof(float), unsigned(dst->ne[0])};
    const unsigned batch = unsigned(dst->ne[1]);
    if (dst->op == GGML_OP_RMS_NORM) {
        float eps;
        std::memcpy(&eps, dst->op_params, sizeof(eps));
        if (!std::isfinite(eps) || eps < 0.0f) {
            return hipErrorNotSupported;
        }
        utility_2d_rms_f32<<<dim3(1, batch), tile_width, 0, stream>>>(rows, eps);
    } else {
        const bool relu = dst->op == GGML_OP_UNARY;
        float params[2] = {};
        if (!relu) {
            std::memcpy(params, dst->op_params, sizeof(params));
        }
        const unsigned tiles = (rows.width + tile_width - 1) / tile_width;
        utility_2d_affine_f32<<<dim3(tiles, batch), tile_width, 0, stream>>>(rows, relu, params[0], params[1]);
    }
    return hipGetLastError();
}
#endif
