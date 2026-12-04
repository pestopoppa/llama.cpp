#include "exl3.cuh"

#include <climits>
#include <cmath>

#if defined(GGML_USE_HIP)
namespace {

enum class Codebook { mul1, mcg };
struct Matrix {
    const uint32_t * packed;
    const half * suh;
    const half * svh;
    unsigned padded_inputs, padded_outputs, n_halfwords, window;
    Codebook codebook;
    bool native;
};
struct DeviceRoute {
    unsigned token;
    int local_expert;
};

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx90a__)
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
__device__ inline float half_round(float x) { return __half2float(__float2half_rn(x)); }
__device__ inline float half_bits(uint16_t u) { return __half2float(__ushort_as_half(u)); }
// Keep LLVM from folding the two full-rate u24 products into a slow u32 multiply.
__device__ inline uint32_t mul_u16_u32_u24(uint16_t a, uint32_t b) {
    uint32_t x = uint32_t(a);
    uint32_t hi, lo;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(hi) : "s"(b >> 8), "v"(x));
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(lo) : "s"(b & 0xFFu), "v"(x));
    return (hi << 8) + lo;
}
__device__ inline uint16_t state_at_n(const uint32_t * tile, unsigned n_hw, unsigned r, unsigned c, unsigned window = 16u) {
    unsigned element = ((c % 8u) * 4u + (r % 8u) / 2u) * 8u + (r % 2u) + (r / 8u) * 2u + (c / 8u) * 4u;
    unsigned total_bits = 16u * n_hw;
    unsigned word_count = n_hw >> 1;
    unsigned bit_end = ((element + 1u) * n_hw) >> 4;
    unsigned pos = (bit_end + total_bits - 16u) % total_bits;
    unsigned w0 = pos >> 5;
    uint64_t pair = (uint64_t(tile[w0]) << 32) | uint64_t(tile[(w0 + 1u) % word_count]);
    uint32_t win_mask = (1u << window) - 1u;
    return uint16_t((pair >> (48u - (pos & 31u))) & win_mask);
}
__device__ inline float decode(uint16_t state, Codebook cb) {
    if (cb == Codebook::mcg) {
        uint32_t u = (mul_u16_u32_u24(state, 0xcbac1fedu) & 0x8fff8fffu) ^ 0x3b603b60u;
        return half_round(half_bits(uint16_t(u)) + half_bits(uint16_t(u >> 16)));
    }
    uint32_t u = mul_u16_u32_u24(state, 0x83dcd12du);
    uint16_t sum = 0x6400u + (u & 255u) + ((u >> 8) & 255u) + ((u >> 16) & 255u) + (u >> 24);
    return half_round(fmaf(half_bits(sum), half_bits(0x1eee), half_bits(0xc931)));
}
__device__ inline float packed_value(const Matrix & m, unsigned r, unsigned c, unsigned n_hw = 0u) {
    n_hw = n_hw ? n_hw : m.n_halfwords;
    const size_t tile_idx = m.native
        ? size_t(r / 16u) * (m.padded_outputs / 16u) + c / 16u
        : size_t(c / 128u) * (m.padded_inputs / 16u) * 8u + (r / 16u) * 8u + (c % 128u) / 16u;
    const auto * tile = m.packed + tile_idx * (n_hw >> 1);
    return decode(state_at_n(tile, n_hw, r % 16u, c % 16u, m.window), m.codebook);
}

__device__ inline float hsign(unsigned a, unsigned b) {
    return (__popc(a & b) & 1) ? -1.0f : 1.0f;
}

__global__ void init_matrices(Matrix base, Matrix * matrices, unsigned experts, size_t expert_bytes) {
    unsigned e = blockIdx.x * 64u + threadIdx.x;
    if (e >= experts) return;
    base.packed = reinterpret_cast<const uint32_t *>(reinterpret_cast<const char *>(base.packed) + e * expert_bytes);
    base.suh += size_t(e) * base.padded_inputs;
    if (base.svh) base.svh += size_t(e) * base.padded_outputs;
    matrices[e] = base;
}

__global__ void init_routes(DeviceRoute * routes, const char * ids, size_t id_stride,
                            unsigned topk, unsigned channels, unsigned count, unsigned experts) {
    unsigned r = blockIdx.x * 64u + threadIdx.x;
    if (r >= count) return;
    unsigned slot = r % topk, token = r / topk;
    int expert = ids ? reinterpret_cast<const int32_t *>(ids + token * id_stride)[slot] : 0;
    if (expert < -1 || expert >= int(experts)) __builtin_trap();
    routes[r] = { ids ? token * channels + slot % channels : r, expert };
}

__global__ void group_routes(const DeviceRoute * routes, uint32_t * order, unsigned * counts,
                             unsigned count) {
    unsigned expert = blockIdx.x;
    unsigned n = 0;
    for (unsigned r = 0; r < count; ++r) {
        if (routes[r].local_expert == int(expert)) order[size_t(expert) * count + n++] = r;
    }
    counts[expert] = n;
}

__global__ void prepare_activations(const Matrix * matrices, const DeviceRoute * routes,
                                    const float * x, float * a, unsigned inputs) {
    unsigned route = blockIdx.y, i = blockIdx.x * 64u + threadIdx.x;
    if (i >= inputs) return;
    const auto rr = routes[route];
    float sum = 0.0f;
    if (rr.local_expert >= 0) {
        const auto & m = matrices[rr.local_expert];
        for (unsigned j = 0; j < 128u; ++j) {
            unsigned pos = i / 128u * 128u + j;
            float v = x[size_t(rr.token) * inputs + pos] * __half2float(m.suh[pos]);
            sum = fmaf(hsign(i % 128u, j) * 0.08838834764831845f, v, sum);
        }
    }
    a[size_t(route) * inputs + i] = half_round(sum);
}

__global__ void gemv(const Matrix * matrices, const DeviceRoute * routes, const float * a,
                     float * out, unsigned inputs, unsigned outputs) {
    unsigned route = blockIdx.y, c = blockIdx.x * 64u + threadIdx.x;
    if (c >= outputs) return;
    const auto rr = routes[route];
    float sum = 0.0f;
    if (rr.local_expert >= 0) {
        const auto & m = matrices[rr.local_expert];
        for (unsigned i = 0; i < inputs; ++i) {
            sum = fmaf(packed_value(m, i, c), a[size_t(route) * inputs + i], sum);
        }
    }
    out[size_t(route) * outputs + c] = sum;
}

// CDNA2 lanes supply row/column lane%16 and K elements 4*(lane/16)+j.
// Accumulator j maps to row 4*(lane/16)+j, column lane%16.
template<unsigned WIN>
__global__ void mfma_tiled(const Matrix * matrices, const uint32_t * order,
                           const unsigned * counts, unsigned capacity, unsigned expert,
                           const float * a, float * out, unsigned inputs, unsigned outputs) {
    static_assert(WIN >= 16u && WIN % 16u == 0u, "WIN must be a positive multiple of 16");
    constexpr unsigned M_TILES = WIN / 16u;
    const unsigned count = counts[expert];
    const size_t first = size_t(expert) * capacity;
    if (blockIdx.y * WIN >= count) return;
    const unsigned lane = threadIdx.x, lane_mod = lane & 15u, group = lane >> 4;
    const unsigned ncol = blockIdx.x * 16u + lane_mod, row_base = blockIdx.y * WIN;
    Float4 acc[M_TILES];
    unsigned route_m[M_TILES];
    float scale_a[M_TILES], inv_scale_a[M_TILES];
#pragma unroll
    for (unsigned mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = { 0.0f, 0.0f, 0.0f, 0.0f };
        unsigned mrow = row_base + mt * 16u + lane_mod;
        route_m[mt] = mrow < count ? order[first + mrow] : 0u;
        // Power-of-two scaling avoids MFMA FP16 subnormal FTZ and overflow.
        float rmax = 0.0f;
        if (mrow < count) {
            const float * arow = a + size_t(route_m[mt]) * inputs;
            for (unsigned k0 = 0; k0 < inputs; k0 += 16u) {
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    rmax = fmaxf(rmax, fabsf(arow[k0 + group * 4u + j]));
                }
            }
        }
        rmax = fmaxf(rmax, __shfl_xor(rmax, 16));
        rmax = fmaxf(rmax, __shfl_xor(rmax, 32));
        int shift = 0;
        if (rmax > 0.0f) {
            int e = 0;
            frexpf(rmax, &e);
            if (e < 0) shift = -e < 14 ? -e : 14;
            else if (e > 8) shift = 8 - e > -14 ? 8 - e : -14;
        }
        scale_a[mt] = ldexpf(1.0f, shift);
        inv_scale_a[mt] = ldexpf(1.0f, -shift);
    }
    const auto & mat = matrices[expert];
    for (unsigned k0 = 0; k0 < inputs; k0 += 16u) {
        // Per-column scaling lifts FP16 weight subnormals before MFMA.
        float bw[4];
        float bmax = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            unsigned ki = k0 + group * 4u + j;
            bw[j] = ncol < outputs ? packed_value(mat, ki, ncol) : 0.0f;
            bmax = fmaxf(bmax, fabsf(bw[j]));
        }
        bmax = fmaxf(bmax, __shfl_xor(bmax, 16));
        bmax = fmaxf(bmax, __shfl_xor(bmax, 32));
        int bshift = 0;
        if (bmax > 0.0f) {
            int e = 0;
            frexpf(bmax, &e);
            bshift = 15 - e;
            bshift = bshift < -14 ? -14 : (bshift > 40 ? 40 : bshift);
        }
        float scale_b = ldexpf(1.0f, bshift), inv_scale_b = ldexpf(1.0f, -bshift);
        Half4 bv;
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) bv[j] = _Float16(bw[j] * scale_b);
#pragma unroll
        for (unsigned mt = 0; mt < M_TILES; ++mt) {
            unsigned mrow = row_base + mt * 16u + lane_mod;
            Half4 av;
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                unsigned ki = k0 + group * 4u + j;
                av[j] = mrow < count ? _Float16(a[size_t(route_m[mt]) * inputs + ki] * scale_a[mt]) : _Float16(0);
            }
            Float4 part = __builtin_amdgcn_mfma_f32_16x16x16f16(
                av, bv, Float4{ 0.0f, 0.0f, 0.0f, 0.0f }, 0, 0, 0);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) acc[mt][j] = fmaf(part[j], inv_scale_b, acc[mt][j]);
        }
    }
#pragma unroll
    for (unsigned mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            unsigned row = row_base + mt * 16u + group * 4u + j;
            float inv_s = __shfl(inv_scale_a[mt], int(group * 4u + j));
            if (row < count && ncol < outputs) {
                unsigned route = order[first + row];
                out[size_t(route) * outputs + ncol] = acc[mt][j] * inv_s;
            }
        }
    }
}

__global__ void finish_routes(const Matrix * matrices, const DeviceRoute * routes, const float * raw,
                              float * out, unsigned outputs) {
    unsigned route = blockIdx.y, c = blockIdx.x * 64u + threadIdx.x;
    if (c >= outputs) return;
    const auto rr = routes[route];
    float value = 0.0f;
    if (rr.local_expert >= 0) {
        const auto & m = matrices[rr.local_expert];
        for (unsigned j = 0; j < 128u; ++j) {
            value = fmaf(raw[size_t(route) * outputs + c / 128u * 128u + j],
                         hsign(j, c % 128u) * 0.08838834764831845f, value);
        }
        if (m.svh) value *= __half2float(m.svh[c]);
    }
    out[size_t(route) * outputs + c] = value;
}
#endif

struct Config {
    unsigned nhw, window, codebook;
    bool native, has_svh;
};

Config config(const ggml_tensor * op) {
    const uint32_t p = uint32_t(ggml_get_op_params_i32(op, 2));
    if (!p) return { unsigned(16 * ggml_exl3_bits(op->src[0]->type)), 16,
                     unsigned(ggml_exl3_codebook(op->src[0]->type)), false, true };
    return { (p >> 16) & 255u, (p >> 8) & 255u, p & 255u,
             (p & (1u << 25)) != 0, (p & (1u << 24)) == 0 };
}

bool aux_ok(const ggml_tensor * t, int64_t width, int64_t experts) {
    return t && t->type == GGML_TYPE_F16 && t->ne[0] == width && t->ne[1] == experts &&
           t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
}
} // namespace
#endif

bool ggml_cuda_exl3_supports(const ggml_tensor * op, int device) {
#if defined(GGML_USE_HIP)
    if (ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_CDNA2 ||
        ggml_cuda_info().devices[device].warp_size != 64) return false;
    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) return false;
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    if (!w || !x || !ggml_type_is_exl3(w->type)) return false;
    if (w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 0 ||
        w->ne[0] > INT_MAX || w->ne[1] > INT_MAX || w->ne[2] > 65535 ||
        w->ne[0] % 128 || w->ne[1] % 128 || w->ne[3] != 1 ||
        w->view_offs % sizeof(uint32_t) || !ggml_is_contiguous(w)) return false;
    if (x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || x->ne[0] != w->ne[0] ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(op) || op->ne[0] != w->ne[1]) return false;
    const Config c = config(op);
    const uint32_t p = uint32_t(ggml_get_op_params_i32(op, 2));
    const bool valid_nhw = (c.nhw >= 32 && c.nhw <= 64 && c.nhw % 2 == 0) ||
                           (c.nhw >= 16 && c.nhw <= 128 && c.nhw % 16 == 0);
    if ((p & 0xfc000000u) || !valid_nhw || c.window < 8 || c.window > 16 || c.codebook > 1 ||
        (c.nhw + 15) / 16 != unsigned(ggml_exl3_bits(w->type))) return false;
    if (size_t(w->ne[0] / 16) * size_t(w->ne[1] / 16) * c.nhw * 2 > w->nb[2]) return false;
    const bool grouped = op->op == GGML_OP_MUL_MAT_ID;
    if (grouped) {
        const auto * ids = op->src[2];
        if (!ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->ne[0] <= 0 || ids->ne[1] <= 0 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            x->ne[1] <= 0 || ids->ne[0] % x->ne[1] != 0 || x->ne[2] != ids->ne[1] || x->ne[3] != 1 ||
            op->ne[1] != ids->ne[0] || op->ne[2] != ids->ne[1] || op->ne[3] != 1) return false;
    } else if (w->ne[2] != 1 || op->ne[1] != x->ne[1] || op->ne[2] != x->ne[2] || op->ne[3] != x->ne[3]) {
        return false;
    }
    if (ggml_nrows(op) <= 0 || ggml_nrows(op) > 65535) return false;
    const auto * svh = op->src[grouped ? 3 : 2];
    const auto * suh = op->src[grouped ? 4 : 3];
    // Placement probes precede auxiliary source attachment in the model loader.
    if (!svh && !suh) return true;
    return aux_ok(suh, w->ne[0], w->ne[2]) &&
           (c.has_svh ? aux_ok(svh, w->ne[1], w->ne[2]) : svh == nullptr);
#else
    GGML_UNUSED(op);
    GGML_UNUSED(device);
    return false;
#endif
}

void ggml_cuda_exl3_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) && (!defined(__HIP_DEVICE_COMPILE__) || defined(__gfx90a__))
    GGML_ASSERT(ggml_cuda_exl3_supports(dst, ctx.device));
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    const bool grouped = dst->op == GGML_OP_MUL_MAT_ID;
    const auto * ids = grouped ? dst->src[2] : nullptr;
    const auto * svh = dst->src[grouped ? 3 : 2];
    const auto * suh = dst->src[grouped ? 4 : 3];
    const Config c = config(dst);
    GGML_ASSERT(aux_ok(suh, w->ne[0], w->ne[2]) &&
                (c.has_svh ? aux_ok(svh, w->ne[1], w->ne[2]) : svh == nullptr));
    GGML_ASSERT(w->data && x->data && dst->data && suh->data && (!svh || svh->data) && (!ids || ids->data));
    const unsigned inputs = w->ne[0], outputs = w->ne[1], experts = w->ne[2];
    const unsigned rows = ggml_nrows(dst);
    Matrix base { static_cast<const uint32_t *>(w->data), static_cast<const half *>(suh->data),
                  svh ? static_cast<const half *>(svh->data) : nullptr,
                  inputs, outputs, c.nhw, c.window, c.codebook ? Codebook::mcg : Codebook::mul1, c.native };
    ggml_cuda_pool_alloc<Matrix> matrices(ctx.pool(), experts);
    ggml_cuda_pool_alloc<DeviceRoute> routes(ctx.pool(), rows);
    ggml_cuda_pool_alloc<float> activations(ctx.pool(), size_t(rows) * inputs);
    ggml_cuda_pool_alloc<float> raw(ctx.pool(), size_t(rows) * outputs);
    const auto stream = ctx.stream();
    init_matrices<<<(experts + 63) / 64, 64, 0, stream>>>(base, matrices.get(), experts, w->nb[2]);
    CUDA_CHECK(cudaGetLastError());
    init_routes<<<(rows + 63) / 64, 64, 0, stream>>>(routes.get(), ids ? static_cast<const char *>(ids->data) : nullptr,
        ids ? ids->nb[1] : 0, ids ? unsigned(ids->ne[0]) : 1, unsigned(x->ne[1]), rows, experts);
    CUDA_CHECK(cudaGetLastError());
    prepare_activations<<<dim3((inputs + 63) / 64, rows), 64, 0, stream>>>(
        matrices.get(), routes.get(), static_cast<const float *>(x->data), activations.get(), inputs);
    CUDA_CHECK(cudaGetLastError());
    if (rows < 16) {
        gemv<<<dim3((outputs + 63) / 64, rows), 64, 0, stream>>>(
            matrices.get(), routes.get(), activations.get(), raw.get(), inputs, outputs);
        CUDA_CHECK(cudaGetLastError());
    } else {
        ggml_cuda_pool_alloc<uint32_t> order(ctx.pool(), size_t(experts) * rows);
        ggml_cuda_pool_alloc<unsigned> counts(ctx.pool(), experts);
        group_routes<<<experts, 1, 0, stream>>>(routes.get(), order.get(), counts.get(), rows);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemsetAsync(raw.get(), 0, size_t(rows) * outputs * sizeof(float), stream));
        for (unsigned e = 0; e < experts; ++e) {
            mfma_tiled<16><<<dim3((outputs + 15) / 16, (rows + 15) / 16), 64, 0, stream>>>(
                matrices.get(), order.get(), counts.get(), rows, e, activations.get(), raw.get(), inputs, outputs);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    finish_routes<<<dim3((outputs + 63) / 64, rows), 64, 0, stream>>>(
        matrices.get(), routes.get(), raw.get(), static_cast<float *>(dst->data), outputs);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("EXL3 requires HIP gfx90a wave64");
#endif
}
