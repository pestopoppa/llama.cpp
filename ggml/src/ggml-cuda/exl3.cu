#include "exl3.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>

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
namespace fast {
constexpr int CB_MCG = 1;   // 1
constexpr int CB_MUL1 = 2; // 2
constexpr int U = 4;                               // k-blocks (of 16 inputs) per chunk
constexpr float HNORM = 0.08838834764831845f;      // 1/sqrt(128)
constexpr float MUL1_C1 = 0x1.bb8p-8f;             // binary16 0x1eee (exact)
constexpr float MUL1_C2 = -0x1.4c4p+3f;            // binary16 0xc931 (exact)

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t cu32; // uniform -> s_load
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

template <int SEL>
__device__ __forceinline__ uint32_t mulc(uint32_t D, uint32_t cl_s, uint32_t ch_v) {
    uint32_t hi, u;
    if constexpr (SEL) {
        asm("v_mul_lo_u16_sdwa %0, %1, %2 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_0"
            : "=v"(hi) : "v"(D), "v"(ch_v));
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(u) : "v"(D), "s"(cl_s), "v"(hi));
    } else {
        asm("v_mul_lo_u16_sdwa %0, %1, %2 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_0"
            : "=v"(hi) : "v"(D), "v"(ch_v));
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(u) : "v"(D), "s"(cl_s), "v"(hi));
    }
    return u;
}
template <int K, int O> struct StateSrc {
    static constexpr int b = 16 + (O + 1) * K;
    static constexpr bool raw = (b % 16) == 0;
    static constexpr bool k4lead = K == 4 && !raw && ((b % 32) == 20 || (b % 32) == 24 || (b % 32) == 28);
    static constexpr int a = raw ? (b - (b % 32)) : (k4lead ? b : b - 16);
    static constexpr int sel = raw ? ((b % 32) == 0 ? 1 : 0) : (k4lead ? 1 : 0);
};
template <int a>
__device__ __forceinline__ uint32_t anchor(const uint32_t* S) {
    if constexpr ((a & 31) == 0) return S[a >> 5];
    else return __builtin_amdgcn_alignbit(S[a >> 5], S[(a >> 5) + 1], 32 - (a & 31));
}
template <int K, int O>
__device__ __forceinline__ uint32_t umul_state(const uint32_t* S, uint32_t cl_s, uint32_t ch_v) {
    using T = StateSrc<K, O>;
    static_assert(T::a >= 0 && (T::a & 31) + 32 <= 64 && (T::a >> 5) + ((T::a & 31) ? 1 : 0) <= K, "anchor out of run");
    return mulc<T::sel>(anchor<T::a>(S), cl_s, ch_v);
}
template <int CB, int MODE>
__device__ __forceinline__ h2 decode_pair(uint32_t ua, uint32_t ub) {
    if constexpr (CB == CB_MUL1) {
        uint32_t p = __builtin_amdgcn_sad_hi_u8(ub, 0u, __builtin_amdgcn_sad_u8(ua, 0u, 0x64006400u));
        h2 h = __builtin_bit_cast(h2, p);
        if constexpr (MODE == 1) return h;
        const h2 c1 = {__builtin_bit_cast(_Float16, (uint16_t)0x1eee), __builtin_bit_cast(_Float16, (uint16_t)0x1eee)};
        const h2 c2 = {__builtin_bit_cast(_Float16, (uint16_t)0xc931), __builtin_bit_cast(_Float16, (uint16_t)0xc931)};
        return __builtin_elementwise_fma(h, c1, c2); // v_pk_fma_f16 (single binary16 rounding)
    } else {
        ua = (ua & 0x8fff8fffu) ^ 0x3b603b60u;
        ub = (ub & 0x8fff8fffu) ^ 0x3b603b60u;
        uint32_t lo = __builtin_amdgcn_perm(ub, ua, 0x05040100u); // (ua.lo, ub.lo)
        uint32_t hi = __builtin_amdgcn_perm(ub, ua, 0x07060302u); // (ua.hi, ub.hi)
        return __builtin_bit_cast(h2, lo) + __builtin_bit_cast(h2, hi); // v_pk_add_f16
    }
}
template <int CB> constexpr uint32_t code_lo() { return CB == CB_MUL1 ? 0xd12du : 0x1fedu; }
template <int CB> constexpr uint32_t code_hi() { return CB == CB_MUL1 ? 0x83dcu : 0xcbacu; }


__device__ __forceinline__ size_t tile_offset(unsigned kb, unsigned band, unsigned tile,
                                              unsigned Kin, unsigned N, bool native) {
    return native ? size_t(kb) * (N / 16) + band * 8 + tile
                  : (size_t(band) * (Kin / 16) + kb) * 8 + tile;
}
template <int K, int CB, int M, int MODE, int O = 0>
__device__ __forceinline__ void kblock(const uint32_t* S, cu32* xk, float (&acc)[M][2], uint32_t cl_s, uint32_t ch_v) {
    if constexpr (O < 32) {
        constexpr int sel = (O >> 2) & 1, t = (O >> 3) + 4 * ((O >> 1) & 1);
        h2 w = decode_pair<CB, MODE>(umul_state<K, O>(S, cl_s, ch_v), umul_state<K, O + 1>(S, cl_s, ch_v));
#pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m][sel] = __builtin_amdgcn_fdot2(w, __builtin_bit_cast(h2, xk[m * 8 + t]), acc[m][sel], false);
        kblock<K, CB, M, MODE, O + 2>(S, xk, acc, cl_s, ch_v);
    }
}


__device__ __forceinline__ void fwht128(float& v0, float& v1, unsigned lane) {
    float a = v0 + v1, b = v0 - v1; v0 = a; v1 = b;
#pragma unroll
    for (int h = 32; h >= 1; h >>= 1) {
        float p0 = __shfl_xor(v0, h), p1 = __shfl_xor(v1, h);
        bool up = lane & h;
        v0 = up ? p0 - v0 : v0 + p0;
        v1 = up ? p1 - v1 : v1 + p1;
    }
}
__device__ __forceinline__ float wave_sum(float v) { // fixed butterfly order -> deterministic, all lanes hold result
#pragma unroll
    for (int h = 32; h >= 1; h >>= 1) v += __shfl_xor(v, h);
    return v;
}
__global__ __launch_bounds__(64) void stage1_xhat(const float* __restrict__ x, const half* __restrict__ suh,
                                                  uint16_t* __restrict__ xs, unsigned Kin, unsigned M,
                                                  unsigned* cnt, unsigned ncnt) {
    unsigned blk = blockIdx.x, m = blockIdx.y, l = threadIdx.x;
    unsigned ci = (m * gridDim.x + blk) * 64u + l;
    if (ci < ncnt) cnt[ci] = 0;
    if (blk >= Kin / 128u) return;
    unsigned i0 = blk * 128 + l, i1 = i0 + 64;
    float v0 = x[size_t(m) * Kin + i0] * __half2float(suh[i0]), v1 = x[size_t(m) * Kin + i1] * __half2float(suh[i1]);
    fwht128(v0, v1, l);
    // Round before scaling so FP16 subnormals agree with the oracle.
    _Float16 h0 = (_Float16)(half_round(v0 * HNORM) * 256.f), h1 = (_Float16)(half_round(v1 * HNORM) * 256.f);
    for (int q = 0; q < 2; ++q) {
        unsigned i = q ? i1 : i0; _Float16 h = q ? h1 : h0;
        unsigned kb = i >> 4, t = (i & 15) >> 1, e = i & 1;
        xs[(size_t(kb) * M + m) * 16 + 2 * t + e] = __builtin_bit_cast(uint16_t, h);
    }
}

template <int MODE>
__device__ __forceinline__ void epilogue(float v0, float v1, unsigned m, unsigned og, unsigned lane, const float* __restrict__ xsum,
                                         unsigned nb, const half* __restrict__ svh, float* __restrict__ y, unsigned N) {
    if constexpr (MODE == 1) {
        float s = 0.f;
        for (unsigned b = lane; b < nb; b += 64u) s += xsum[size_t(m) * nb + b];
        s = wave_sum(s);
        v0 = MUL1_C1 * v0 + MUL1_C2 * s;
        v1 = MUL1_C1 * v1 + MUL1_C2 * s;
    }
    v0 *= 1.f/256.f; v1 *= 1.f/256.f;
    fwht128(v0, v1, lane);
    unsigned c0 = og * 128u + lane, c1 = c0 + 64u;
    y[size_t(m) * N + c0] = v0 * HNORM * (svh ? __half2float(svh[c0]) : 1.f);
    y[size_t(m) * N + c1] = v1 * HNORM * (svh ? __half2float(svh[c1]) : 1.f);
}

struct S2Args {
    const uint32_t* packed; const uint32_t* xs; float* ws; unsigned N, Kin, cpb, nsplit, fuse;
    unsigned* cnt; const float* xsum; const half* svh; float* y; bool native;
};
template <int K, int CB, int M, bool REPACK, int MODE>
__global__ __launch_bounds__(256) void stage2_gemv(S2Args A) {
    __shared__ float red[4][M][2][64];
    unsigned& last_sh = *reinterpret_cast<unsigned*>(&red[0][0][0][0]); // reused after the partial stores
    const unsigned lane = threadIdx.x & 63u;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const unsigned og = blockIdx.x, split = blockIdx.y;
    const unsigned t = lane >> 3, p = lane & 7u;
    const unsigned src = ((lane & ~7u) | ((lane - 1u) & 7u)) << 2; // ds_bpermute byte address of lane-1 (circular in tile)
    const unsigned chunks_total = A.Kin / 64u;
    const uint32_t cl_s = __builtin_amdgcn_readfirstlane(code_lo<CB>()), ch_v = code_hi<CB>();
    cu32* cx = (cu32*)A.xs;
    float acc[M][2];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m][0] = acc[m][1] = 0.f;
    const unsigned c_begin = split * A.cpb, c_end = min(c_begin + A.cpb, chunks_total);
    for (unsigned c = c_begin + wave; c < c_end; c += 4u) {
        uint32_t wd[U][K];
        if constexpr (REPACK) {
            const u32x4* base = reinterpret_cast<const u32x4*>(A.packed + (size_t(og) * chunks_total + c) * (64u * U * K));
            uint32_t flat[U * K];
#pragma unroll
            for (int i = 0; i < K; ++i) {
                u32x4 v = __builtin_nontemporal_load(base + i * 64 + lane);
                flat[4 * i] = v.x; flat[4 * i + 1] = v.y; flat[4 * i + 2] = v.z; flat[4 * i + 3] = v.w;
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int j = 0; j < K; ++j) wd[u][j] = flat[u * K + j];
        } else {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const uint32_t* tp = A.packed + tile_offset(c * U + u, og, t, A.Kin, A.N, A.native) * (8u * K) + p * K;
                if constexpr (K == 4) {
                    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(tp));
                    wd[u][0] = v.x; wd[u][1] = v.y; wd[u][2] = v.z; wd[u][3] = v.w;
                } else {
#pragma unroll
                    for (int j = 0; j < K; ++j) wd[u][j] = __builtin_nontemporal_load(tp + j);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            uint32_t S[K + 1];
            S[0] = (uint32_t)__builtin_amdgcn_ds_bpermute((int)src, (int)wd[u][K - 1]);
#pragma unroll
            for (int j = 0; j < K; ++j) S[j + 1] = wd[u][j];
            kblock<K, CB, M, MODE>(S, cx + size_t(c * U + u) * M * 8u, acc, cl_s, ch_v);
            if constexpr (M >= 3) __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) { red[wave][m][0][lane] = acc[m][0]; red[wave][m][1][lane] = acc[m][1]; }
    __syncthreads();
    const unsigned N = A.N, nb = A.Kin / 128u;
    if (A.fuse && A.nsplit == 1) {
        for (unsigned m = wave; m < unsigned(M); m += 4) {
            float v[2];
            for (int q = 0; q < 2; ++q) {
                unsigned cc = lane + 64u * q, l8 = (cc >> 4) * 8u + (cc & 7u), sel = (cc >> 3) & 1u;
                v[q] = red[0][m][sel][l8] + red[1][m][sel][l8] + red[2][m][sel][l8] + red[3][m][sel][l8];
            }
            epilogue<MODE>(v[0], v[1], m, og, lane, A.xsum, nb, A.svh, A.y, N);
        }
        return;
    }
    for (unsigned e = threadIdx.x; e < unsigned(M) * 128u; e += 256u) {
        unsigned m = e >> 7, sel = (e >> 6) & 1u, l = e & 63u;
        float s = red[0][m][sel][l] + red[1][m][sel][l] + red[2][m][sel][l] + red[3][m][sel][l];
        unsigned col = og * 128u + (l >> 3) * 16u + (l & 7u) + 8u * sel;
        A.ws[(size_t(split) * M + m) * N + col] = s;
    }
    if (!A.fuse) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned prev = __hip_atomic_fetch_add(A.cnt + og, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last_sh = prev == A.nsplit - 1u;
    }
    __syncthreads();
    if (!last_sh) return;
    __threadfence();
    for (unsigned m = wave; m < unsigned(M); m += 4) {
        unsigned c0 = og * 128u + lane;
        float v0 = 0.f, v1 = 0.f;
        for (unsigned s = 0; s < A.nsplit; ++s) { // fixed order -> deterministic
            const float* r = A.ws + (size_t(s) * M + m) * N;
            v0 += __hip_atomic_load(r + c0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            v1 += __hip_atomic_load(r + c0 + 64u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        epilogue<MODE>(v0, v1, m, og, lane, A.xsum, nb, A.svh, A.y, N);
    }
    if (threadIdx.x == 0) A.cnt[og] = 0u; // re-arm for the next launch (kernel boundary orders it)
}

using h4 = _Float16 __attribute__((ext_vector_type(4)));
using f4 = float __attribute__((ext_vector_type(4)));
struct MA {
 const uint32_t* packed; const uint16_t* xs; float* ws; float* y; const half* svh;
 unsigned N, Kin, M, cpb, nsplit, fuse; unsigned* cnt; bool native;
};
template<int K,int CB,int BN,int O=0,int END=32>
__device__ __forceinline__ void decode_lds(const uint32_t* S, uint32_t* dst, unsigned col,
                                          uint32_t cl, uint32_t ch) {
 if constexpr(O<END) {
  constexpr int r=2*(O>>3)+8*((O>>1)&1), c=8*((O>>2)&1);
  h2 w=decode_pair<CB,0>(umul_state<K,O>(S,cl,ch),umul_state<K,O+1>(S,cl,ch));
  unsigned cc=col+c;
  unsigned sw=((cc&7)+(cc/16)*8+(cc&8)*(BN/16))^(((r/2>>1)&3)*8);
  dst[(r/2)*BN+sw]=__builtin_bit_cast(uint32_t,w);
  if constexpr((O&3)==2)__builtin_amdgcn_sched_barrier(0);
  decode_lds<K,CB,BN,O+2,END>(S,dst,col,cl,ch);
 }
}
template<int K,int CB,int BN,int BK>
__device__ __forceinline__ void load_tile(MA A, uint32_t* dst, unsigned kb0) {
 unsigned wave=threadIdx.x>>6, l=threadIdx.x&63, p=l&7, tile=l>>3;
 const unsigned kb=BK==32?wave/2:wave;
 if(kb<BK/16 && l<BN/2 && kb0+kb<A.Kin/16) {
  const uint32_t* ptr=A.packed+tile_offset(kb0+kb, blockIdx.x, tile, A.Kin, A.N, A.native)*(8*K)+p*K;
  uint32_t wd[K];
#pragma unroll
  for(int j=0;j<K;++j) wd[j]=__builtin_nontemporal_load(ptr+j);
  uint32_t S[K+1];
  S[0]=__shfl(wd[K-1], (l&~7u)|((p-1)&7));
#pragma unroll
  for(int j=0;j<K;++j) S[j+1]=wd[j];
  if constexpr(BK==32) {
   // Two waves share each K16 block, with disjoint decoded pairs.
   if(wave&1) decode_lds<K,CB,BN,16,32>(S,dst+kb*8*BN,tile*16+p,code_lo<CB>(),code_hi<CB>());
   else decode_lds<K,CB,BN,0,16>(S,dst+kb*8*BN,tile*16+p,code_lo<CB>(),code_hi<CB>());
  } else {
   decode_lds<K,CB,BN>(S,dst+kb*8*BN,tile*16+p,code_lo<CB>(),code_hi<CB>());
  }
 }
}
// Lane l^H inside a 16-lane row (H=1,2,4,8) via DPP, no LDS.
template<int H> __device__ __forceinline__ float xor16(float v) {
 int x=__float_as_int(v);
 if constexpr(H==1) x=__builtin_amdgcn_mov_dpp(x,0xB1,0xF,0xF,true);       // quad_perm [1,0,3,2]
 else if constexpr(H==2) x=__builtin_amdgcn_mov_dpp(x,0x4E,0xF,0xF,true);  // quad_perm [2,3,0,1]
 else if constexpr(H==4) x=__builtin_amdgcn_mov_dpp(                       // half_mirror (l^7), then l^3
   __builtin_amdgcn_mov_dpp(x,0x141,0xF,0xF,true),0x1B,0xF,0xF,true);
 else x=__builtin_amdgcn_mov_dpp(x,0x128,0xF,0xF,true);                    // row_ror:8
 return __int_as_float(x);
}
template<int H> __device__ __forceinline__ void reg_fwht_lane1(float (&r)[8], unsigned lm) {
 const float s=(lm&H)?-1.f:1.f; // fma(+-1,v,p) == v+p / p-v exactly, as in fwht128
#pragma unroll
 for(int n=0;n<8;++n) r[n]=__builtin_fmaf(s,r[n],xor16<H>(r[n]));
}
// Single-row fwht128 over 8 floats (column n*16+lm): keeps peak VGPRs <=64 for Occupancy=4 on BM=128.
__device__ __forceinline__ void reg_fwht128_row(float (&r)[8], unsigned lm) {
#pragma unroll
 for(int h=4;h>=1;h>>=1)
#pragma unroll
  for(int n=0;n<8;++n) if(!(n&h)) { float a=r[n]+r[n+h], b=r[n]-r[n+h]; r[n]=a; r[n+h]=b; }
 reg_fwht_lane1<8>(r,lm); reg_fwht_lane1<4>(r,lm); reg_fwht_lane1<2>(r,lm); reg_fwht_lane1<1>(r,lm);
}
// REG: whole-K block (nsplit==1) with one wave per 128 columns; FWHT + scale on the
// accumulators, y written directly (no ws, no stage3_out, no sh.out).
template<int K,int CB,int BM,int BN,int BK,bool FUSED=true,bool REG=false>
__global__ __launch_bounds__(256, REG ? 4 : 1) void stage2_mfma(MA A) {
 constexpr int MW=BM>=64?4:BM/16, MT=BM/(16*MW), NW=4/MW, NT=BN/16/NW, WORDS=BK*BN;
 static_assert(BM==16||BM==32||BM==64||BM==128);
 __shared__ union { uint32_t w[WORDS]; float out[(FUSED&&BN==128)?BM*BN:1]; } sh;
 unsigned l=threadIdx.x&63, wave=threadIdx.x>>6, lm=l&15, g=l>>4;
 unsigned mb=blockIdx.y*BM, nb=blockIdx.x*BN;
 unsigned ms=mb+(wave%MW)*16*MT, nc=(wave/MW)*NT*16;
 f4 acc[MT][NT];
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) acc[mt][n]=f4{0,0,0,0};
 unsigned begin=blockIdx.z*A.cpb, end=min(begin+A.cpb,A.Kin/BK);
 load_tile<K,CB,BN,BK>(A,sh.w,begin*(BK/16));
 __syncthreads();
 for(unsigned kt=begin;kt<end;++kt) {
  unsigned buf=(kt-begin)&1u;
  if(kt+1<end) load_tile<K,CB,BN,BK>(A,sh.w+(1-buf)*(BK/2*BN),(kt+1)*(BK/16));
#pragma unroll
  for(int kk=0;kk<BK/16;++kk) {
   h4 av[MT];
#pragma unroll
   for(int mt=0;mt<MT;++mt){unsigned m=ms+mt*16+lm;
    av[mt]=m<A.M?*reinterpret_cast<const h4*>(A.xs+(size_t(kt*(BK/16)+kk)*A.M+m)*16+g*4):h4{0,0,0,0};}
#pragma unroll
   for(int n=0;n<NT;++n) {
    unsigned col=nc+n*16+lm;
    unsigned ix=buf*(BK/2*BN)+(kk*8+g*2)*BN+(((col&7)+(col/16)*8+(col&8)*(BN/16))^(g*8));
    h2 b0=__builtin_bit_cast(h2,sh.w[ix]), b1=__builtin_bit_cast(h2,sh.w[ix+BN]);
    h4 bv={b0[0],b0[1],b1[0],b1[1]};
#pragma unroll
    for(int mt=0;mt<MT;++mt)acc[mt][n]=__builtin_amdgcn_mfma_f32_16x16x16f16(av[mt],bv,acc[mt][n],0,0,0);
   }
  }
  __syncthreads();
 }
 if constexpr(REG) {
  static_assert(NW==1 && NT==8 && BN==128, "REG needs one wave per 128 columns");
  // Process 1 row at a time (nounroll over mt,j) so peak VGPRs stay <=64 (full 4 waves/SIMD on BM=128).
  const __half * svp = A.svh ? (A.svh + nb + lm) : nullptr;
#pragma unroll
  for(int mt=0;mt<MT;++mt) {
#pragma unroll
   for(int j=0;j<4;++j) {
    unsigned m=ms+mt*16+g*4+j;
    if(m<A.M) {
     float r[8];
#pragma unroll
     for(int n=0;n<8;++n) r[n]=acc[mt][n][j]*(1.f/256.f);
     reg_fwht128_row(r,lm);
     float * yp = A.y + size_t(m)*A.N + nb + lm;
#pragma unroll
     for(int n=0;n<8;++n) yp[n*16]=r[n]*HNORM*(svp?__half2float(svp[n*16]):1.f);
    }
   }
  }
  return;
 }
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) {
#pragma unroll
  for(int j=0;j<4;++j) {
   unsigned m=ms+mt*16+g*4+j, col=nb+nc+n*16+lm;
   if(m<A.M) {
    float v=acc[mt][n][j];
    if(FUSED && A.fuse && A.nsplit==1 && BN==128) sh.out[(m-mb)*BN+col-nb]=v;
    else A.ws[(size_t(blockIdx.z)*A.M+m)*A.N+col]=v;
   }
  }
 }
 if(!FUSED || !A.fuse || BN!=128) return;
 __syncthreads();
 if(A.nsplit>1) {
  __threadfence();
  if(threadIdx.x==0) {
   size_t ix=size_t(blockIdx.y)*gridDim.x+blockIdx.x;
   sh.w[0]=__hip_atomic_fetch_add(A.cnt+ix,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==A.nsplit-1;
  }
  __syncthreads();
  if(!sh.w[0]) return;
  __threadfence();
 }
 for(unsigned r=wave;r<BM && mb+r<A.M;r+=4) {
  float v0=0,v1=0;
  if(A.nsplit==1) { v0=sh.out[r*128+l];v1=sh.out[r*128+l+64]; }
  else for(unsigned k=0;k<A.nsplit;++k) {
   const float* p=A.ws+(size_t(k)*A.M+mb+r)*A.N+nb+l;
   v0+=__hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
   v1+=__hip_atomic_load(p+64,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
  }
  epilogue<0>(v0,v1,mb+r,blockIdx.x,l,nullptr,0,A.svh,A.y,A.N);
 }
 if(threadIdx.x==0 && A.nsplit>1) A.cnt[size_t(blockIdx.y)*gridDim.x+blockIdx.x]=0;
}


__global__ __launch_bounds__(256) void stage3_out(const float * ws, float * y, const half * svh,
                                                unsigned N, unsigned M, unsigned nsplit) {
    unsigned lane=threadIdx.x&63u, m=blockIdx.y*4+(threadIdx.x>>6), og=blockIdx.x;
    if(m>=M) return;
    float a=0, b=0;
    for(unsigned s=0;s<nsplit;++s) {
        const float * p=ws+(size_t(s)*M+m)*N+og*128+lane;
        a+=p[0]; b+=p[64];
    }
    epilogue<0>(a,b,m,og,lane,nullptr,0,svh,y,N);
}


struct Moe {
    const uint32_t * packed;
    const half * su, * sv;
    const float * x;
    float * y, * ws;
    uint16_t * xs;
    const char * ids;
    size_t expert_words, id_stride;
    unsigned E, rows, topk, channels, N, Kin, nsplit, cpb, m_nsplit, m_cpb, ws_stride;
    bool native;
    int * counts, * ranks, * g_tasks, * m_tasks, * g_count, * m_count;
    unsigned * offsets;
};
__device__ __forceinline__ int expert_at(Moe A, unsigned slot) {
    int e = reinterpret_cast<const int32_t *>(A.ids + (slot / A.topk) * A.id_stride)[slot % A.topk];
    if (e < -1 || e >= int(A.E)) __builtin_trap();
    return e;
}
__device__ __forceinline__ size_t input_row(Moe A, unsigned slot) {
    return size_t(slot / A.topk) * A.channels + (slot % A.topk) % A.channels;
}
__device__ __forceinline__ float output_scale(Moe A, unsigned e, unsigned col) {
    return A.sv ? __half2float(A.sv[size_t(e) * A.N + col]) : 1.f;
}
__global__ void moe_routes(Moe A) {
    unsigned l=threadIdx.x&63, e=blockIdx.x*4+(threadIdx.x>>6);
    if(e>=A.E)return;
    unsigned n=0;
    for(unsigned base=0;base<A.rows;base+=64){
        unsigned slot=base+l;
        bool hit=slot<A.rows && expert_at(A,slot)==int(e);
        unsigned long long mask=__ballot(hit);
        unsigned r=n+__popcll(mask&((1ull<<l)-1));
        if(hit)A.ranks[slot]=r;
        n+=__popcll(mask);
    }
    if(l==0)A.counts[e]=n;
}
__global__ void moe_tasks(Moe A) {
    unsigned offset=0, ng=0, nm=0;
    for(unsigned e=0;e<A.E;++e){
        unsigned n=A.counts[e]; A.offsets[e]=offset;
        offset+=n==0?0:n==1?1:n<=4?4:n<=8?8:n;
        if(n && n<=8)A.g_tasks[ng++]=e;
        if(n>8)for(unsigned mb=0;mb<(n+63)/64;++mb){
            A.m_tasks[2*nm]=e;A.m_tasks[2*nm+1]=mb;++nm;
        }
    }
    *A.g_count=ng;*A.m_count=nm;
}
__global__ __launch_bounds__(256) void moe_xhat(Moe A) {
    unsigned slot=blockIdx.y*4+(threadIdx.x>>6),l=threadIdx.x&63;
    if(slot>=A.rows)return;
    int e=expert_at(A,slot);if(e<0)return;
    unsigned r=A.ranks[slot],n=A.counts[e],m=n==1?1:n<=4?4:n<=8?8:n;
    unsigned i=blockIdx.x*128+l;
    float a=A.x[input_row(A,slot)*A.Kin+i]*__half2float(A.su[size_t(e)*A.Kin+i]);
    float b=A.x[input_row(A,slot)*A.Kin+i+64]*__half2float(A.su[size_t(e)*A.Kin+i+64]);
    fwht128(a,b,l);
    for(unsigned q=0;q<2;++q){unsigned ix=i+q*64;
        A.xs[size_t(A.offsets[e])*A.Kin+(size_t(ix/16)*m+r)*16+ix%16]=
            __builtin_bit_cast(uint16_t,_Float16((q?b:a)*HNORM*256.f));
    }
}
template <int K, int CB, int M, int MODE, int O = 0>
__device__ __forceinline__ void local_kblock(const uint32_t* S, const uint32_t* xk, float (&acc)[M][2], uint32_t cl_s, uint32_t ch_v) {
    if constexpr (O < 32) {
        constexpr int sel = (O >> 2) & 1, t = (O >> 3) + 4 * ((O >> 1) & 1);
        h2 w = decode_pair<CB, MODE>(umul_state<K, O>(S, cl_s, ch_v), umul_state<K, O + 1>(S, cl_s, ch_v));
#pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m][sel] = __builtin_amdgcn_fdot2(w, __builtin_bit_cast(h2, xk[m * 8 + t]), acc[m][sel], false);
        __builtin_amdgcn_sched_barrier(0);
        local_kblock<K, CB, M, MODE, O + 2>(S, xk, acc, cl_s, ch_v);
    }
}


template <int K, int CB, int M, int O = 0>
__device__ __forceinline__ void local_kblock_f32(const uint32_t* S, const float* xk, float (&acc)[M][2]) {
    if constexpr (O < 32) {
        constexpr int sel = (O >> 2) & 1, t = (O >> 3) + 4 * ((O >> 1) & 1);
        h2 w = decode_pair<CB, 0>(umul_state<K, O>(S, code_lo<CB>(), code_hi<CB>()),
                                 umul_state<K, O + 1>(S, code_lo<CB>(), code_hi<CB>()));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m][sel] = fmaf(float(w[0]), xk[m * 16 + 2 * t], acc[m][sel]);
            acc[m][sel] = fmaf(float(w[1]), xk[m * 16 + 2 * t + 1], acc[m][sel]);
        }
        local_kblock_f32<K, CB, M, O + 2>(S, xk, acc);
    }
}
template<int K,int CB> __global__ __launch_bounds__(256) void moe_small(Moe A) {
 const unsigned slot=blockIdx.y,l=threadIdx.x&63,w=threadIdx.x>>6,og=blockIdx.x;
 const int e=__builtin_amdgcn_readfirstlane(expert_at(A,slot));
 if(e<0){if(threadIdx.x<128)A.y[size_t(slot)*A.N+og*128+threadIdx.x]=0;return;}
 const size_t tok=input_row(A,slot);
 __shared__ union {float x[4*64];float red[4][2][64];} sh;
 float acc[1][2]={{0,0}};
 const unsigned begin=blockIdx.z*A.cpb,end=min(begin+A.cpb,A.Kin/64);
 for(unsigned cb=begin;cb<end;cb+=4){
  if(w<2){
   unsigned i=w*128+l,gi=cb*64+i;float a=0,b=0;
   if(gi<A.Kin){
    a=A.x[tok*A.Kin+gi]*__half2float(A.su[size_t(e)*A.Kin+gi]);
    b=A.x[tok*A.Kin+gi+64]*__half2float(A.su[size_t(e)*A.Kin+gi+64]);
   }
   fwht128(a,b,l);sh.x[i]=a*HNORM;sh.x[i+64]=b*HNORM;
  }
  __syncthreads();
  unsigned c=cb+w;
  if(c<end){
   #pragma unroll 1
   for(unsigned u=0;u<4;++u){
    const uint32_t* ptr=A.packed+size_t(e)*A.expert_words+
        tile_offset(c*4+u,og,l>>3,A.Kin,A.N,A.native)*(8*K)+(l&7)*K;
    uint32_t wd[K],S[K+1];
    #pragma unroll
    for(int j=0;j<K;++j)wd[j]=__builtin_nontemporal_load(ptr+j);
    S[0]=__shfl(wd[K-1],(l&~7u)|((l-1)&7));
    #pragma unroll
    for(int j=0;j<K;++j)S[j+1]=wd[j];
    local_kblock_f32<K,CB,1>(S,sh.x+(w*4+u)*16,acc);
   }
  }
  __syncthreads();
 }
 sh.red[w][0][l]=acc[0][0];sh.red[w][1][l]=acc[0][1];
 __syncthreads();
 if(w==0){
  unsigned rl=(l/16)*8+l%8,sel=(l%16)/8;float a=0,b=0;
  #pragma unroll
  for(unsigned q=0;q<4;++q){a+=sh.red[q][sel][rl];b+=sh.red[q][sel][rl+32];}
  unsigned col=og*128+l;
  if(A.nsplit>1){
   A.ws[(size_t(blockIdx.z)*A.rows+slot)*A.N+col]=a;
   A.ws[(size_t(blockIdx.z)*A.rows+slot)*A.N+col+64]=b;
  }else{
   fwht128(a,b,l);
   A.y[size_t(slot)*A.N+col]=a*HNORM*output_scale(A,e,col);
   A.y[size_t(slot)*A.N+col+64]=b*HNORM*output_scale(A,e,col+64);
  }
 }
}
__global__ __launch_bounds__(256) void moe_small_out(Moe A) {
 unsigned slot=blockIdx.y*4+(threadIdx.x>>6),l=threadIdx.x&63,col=blockIdx.x*128+l;
 if(slot>=A.rows)return;
 int e=expert_at(A,slot);float a=0,b=0;
 if(e>=0){
  for(unsigned s=0;s<A.nsplit;++s){
   const float* p=A.ws+(size_t(s)*A.rows+slot)*A.N+col;
   a+=p[0];b+=p[64];
  }
  fwht128(a,b,l);
  a*=HNORM*output_scale(A,e,col);b*=HNORM*output_scale(A,e,col+64);
 }
 A.y[size_t(slot)*A.N+col]=a;A.y[size_t(slot)*A.N+col+64]=b;
}
template <int K, int CB, int M, int NW, bool PRELOAD, int SB=0>
__device__ __forceinline__ void moe_gemv_body(Moe G,unsigned expert) {
    S2Args A{G.packed+size_t(expert)*G.expert_words,
        reinterpret_cast<const uint32_t *>(G.xs+size_t(G.offsets[expert])*G.Kin),
        G.ws+size_t(G.offsets[expert])*G.ws_stride*G.N,
        G.N,G.Kin,G.cpb,G.nsplit,0,nullptr,nullptr,nullptr,nullptr,G.native};
    constexpr bool REPACK=false; constexpr int MODE=0;
    __shared__ float red[NW][M][2][64];
    const unsigned lane = threadIdx.x & 63u;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const unsigned og = blockIdx.x, split = blockIdx.y;
    const unsigned t = lane >> 3, p = lane & 7u;
    const unsigned src = ((lane & ~7u) | ((lane - 1u) & 7u)) << 2; // ds_bpermute byte address of lane-1 (circular in tile)
    const unsigned chunks_total = A.Kin / 64u;
    const uint32_t cl_s = __builtin_amdgcn_readfirstlane(code_lo<CB>()), ch_v = code_hi<CB>();
    const uint32_t* cx = A.xs;
    float acc[M][2];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m][0] = acc[m][1] = 0.f;
    const unsigned c_begin = split * A.cpb, c_end = min(c_begin + A.cpb, chunks_total);
    for (unsigned c = c_begin + wave; c < c_end; c += NW) {
        uint32_t wd[U][K];
        if constexpr (PRELOAD && REPACK) {
            const u32x4* base = reinterpret_cast<const u32x4*>(A.packed + (size_t(og) * chunks_total + c) * (64u * U * K));
            uint32_t flat[U * K];
#pragma unroll
            for (int i = 0; i < K; ++i) {
                u32x4 v = __builtin_nontemporal_load(base + i * 64 + lane);
                flat[4 * i] = v.x; flat[4 * i + 1] = v.y; flat[4 * i + 2] = v.z; flat[4 * i + 3] = v.w;
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int j = 0; j < K; ++j) wd[u][j] = flat[u * K + j];
        } else if constexpr(PRELOAD) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const uint32_t* tp = A.packed + tile_offset(c * U + u, og, t, A.Kin, A.N, A.native) * (8u * K) + p * K;
                if constexpr (K == 4) {
                    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(tp));
                    wd[u][0] = v.x; wd[u][1] = v.y; wd[u][2] = v.z; wd[u][3] = v.w;
                } else {
#pragma unroll
                    for (int j = 0; j < K; ++j) wd[u][j] = __builtin_nontemporal_load(tp + j);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if constexpr(!PRELOAD) {
                const uint32_t* tp=A.packed+tile_offset(c*U+u,og,t,A.Kin,A.N,A.native)*(8u*K)+p*K;
#pragma unroll
                for(int j=0;j<K;++j)wd[u][j]=__builtin_nontemporal_load(tp+j);
            }
            uint32_t S[K + 1];
            S[0] = (uint32_t)__builtin_amdgcn_ds_bpermute((int)src, (int)wd[u][K - 1]);
#pragma unroll
            for (int j = 0; j < K; ++j) S[j + 1] = wd[u][j];
            local_kblock<K, CB, M, MODE>(S, cx + size_t(c * U + u) * M * 8u, acc, cl_s, ch_v);
            if constexpr (M >= 3) __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) { red[wave][m][0][lane] = acc[m][0]; red[wave][m][1][lane] = acc[m][1]; }
    __syncthreads();
    for(unsigned i=threadIdx.x;i<M*128u;i+=NW*64){
      unsigned m=i>>7,sel=(i>>6)&1,l=i&63;float v=0;
      for(unsigned w=0;w<NW;++w)v+=red[w][m][sel][l];
      unsigned col=og*128+(l>>3)*16+(l&7)+8*sel;A.ws[(size_t(split)*M+m)*A.N+col]=v;
    }
}
template<int K,int CB> __global__ __launch_bounds__(256) void moe_gemv(Moe G){
 for(unsigned task=blockIdx.z;task<unsigned(*G.g_count);task+=gridDim.z){
  unsigned expert=G.g_tasks[task],n=G.counts[expert];
  if(n==1)moe_gemv_body<K,CB,1,4,true>(G,expert);
  else if(n<=4)moe_gemv_body<K,CB,4,4,true>(G,expert);
  else moe_gemv_body<K,CB,8,4,true>(G,expert);
  __syncthreads();
 }
}
template<int K,int CB,int BM,int BN,int BK,bool FUSED=true>
__device__ __forceinline__ void moe_mfma_body(Moe G,unsigned e,unsigned mbid,uint32_t* shared_w) {
 unsigned count=G.counts[e];
 MA A{G.packed+size_t(e)*G.expert_words,G.xs+size_t(G.offsets[e])*G.Kin,
      G.ws+size_t(G.offsets[e])*G.ws_stride*G.N,nullptr,nullptr,
      G.N,G.Kin,count,G.m_cpb,G.m_nsplit,0,nullptr,G.native};
 constexpr int MW=BM>=64?4:BM/16, MT=BM/(16*MW), NW=4/MW, NT=BN/16/NW, WORDS=BK*BN;
 static_assert(BM==16||BM==32||BM==64||BM==128);
 union Shared { uint32_t w[WORDS]; float out[(FUSED&&BN==128)?BM*BN:1]; }; Shared& sh=*reinterpret_cast<Shared*>(shared_w);
 unsigned l=threadIdx.x&63, wave=threadIdx.x>>6, lm=l&15, g=l>>4;
 unsigned mb=mbid*BM, nb=blockIdx.x*BN;
 unsigned ms=mb+(wave%MW)*16*MT, nc=(wave/MW)*NT*16;
 f4 acc[MT][NT];
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) acc[mt][n]=f4{0,0,0,0};
 unsigned begin=blockIdx.y*A.cpb, end=min(begin+A.cpb,A.Kin/BK);
 load_tile<K,CB,BN,BK>(A,sh.w,begin*(BK/16));
 __syncthreads();
 for(unsigned kt=begin;kt<end;++kt) {
  unsigned buf=(kt-begin)&1u;
  if(kt+1<end) load_tile<K,CB,BN,BK>(A,sh.w+(1-buf)*(BK/2*BN),(kt+1)*(BK/16));
#pragma unroll
  for(int kk=0;kk<BK/16;++kk) {
   h4 av[MT];
#pragma unroll
   for(int mt=0;mt<MT;++mt){unsigned m=ms+mt*16+lm;
    av[mt]=m<unsigned(G.counts[e])?*reinterpret_cast<const h4*>(A.xs+(size_t(kt*(BK/16)+kk)*A.M+m)*16+g*4):h4{0,0,0,0};}
#pragma unroll
   for(int n=0;n<NT;++n) {
    unsigned col=nc+n*16+lm;
    unsigned ix=buf*(BK/2*BN)+(kk*8+g*2)*BN+(((col&7)+(col/16)*8+(col&8)*(BN/16))^(g*8));
    h2 b0=__builtin_bit_cast(h2,sh.w[ix]), b1=__builtin_bit_cast(h2,sh.w[ix+BN]);
    h4 bv={b0[0],b0[1],b1[0],b1[1]};
#pragma unroll
    for(int mt=0;mt<MT;++mt)acc[mt][n]=__builtin_amdgcn_mfma_f32_16x16x16f16(av[mt],bv,acc[mt][n],0,0,0);
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) {
#pragma unroll
  for(int j=0;j<4;++j) {
   unsigned m=ms+mt*16+g*4+j, col=nb+nc+n*16+lm;
   if(m<A.M) {
    float v=acc[mt][n][j];
    A.ws[(size_t(blockIdx.y)*A.M+m)*A.N+col]=v;
   }
  }
 }


}

template<int K,int CB> __global__ __launch_bounds__(256) void moe_mfma(Moe G) {
    __shared__ uint32_t w[32*128];
    for(unsigned task=blockIdx.z;task<unsigned(*G.m_count);task+=gridDim.z){
        unsigned e=G.m_tasks[2*task],mb=G.m_tasks[2*task+1],n=G.counts[e];
        if(n<=16)moe_mfma_body<K,CB,16,128,32,false>(G,e,mb,w);
        else if(n<=32)moe_mfma_body<K,CB,32,128,32,false>(G,e,mb,w);
        else moe_mfma_body<K,CB,64,128,32,false>(G,e,mb,w);
        __syncthreads();
    }
}
__global__ __launch_bounds__(256) void moe_out(Moe A) {
    unsigned slot=blockIdx.y*4+(threadIdx.x>>6),l=threadIdx.x&63,i=blockIdx.x*128+l;
    if(slot>=A.rows)return;
    int e=expert_at(A,slot);
    float a=0,b=0;
    if(e>=0){
        unsigned r=A.ranks[slot],n=A.counts[e],m=n==1?1:n<=4?4:n<=8?8:n;
        for(unsigned split=0;split<(n>8?A.m_nsplit:A.nsplit);++split){
            const float * p=A.ws+size_t(A.offsets[e])*A.ws_stride*A.N+(size_t(split)*m+r)*A.N+i;
            a+=p[0];b+=p[64];
        }
        a*=1.f/256;b*=1.f/256;fwht128(a,b,l);
        a*=HNORM*output_scale(A,e,i);b*=HNORM*output_scale(A,e,i+64);
    }
    A.y[size_t(slot)*A.N+i]=a;A.y[size_t(slot)*A.N+i+64]=b;
}

} // namespace fast
template<int K, int CB>
void launch_dense(ggml_backend_cuda_context & ctx, Matrix base, const float * x, float * y, unsigned rows) {
    const unsigned N=base.padded_outputs, Kin=base.padded_inputs;
    const auto stream=ctx.stream();
    ggml_cuda_pool_alloc<uint16_t> xs(ctx.pool(),size_t(rows)*Kin);
    // Keep wide MCG on MFMA to avoid SGPR spills.
    const unsigned bk=rows<=8 && !(CB==fast::CB_MCG && K>=5 && rows==8)?64:32;
    const unsigned bm=rows<=16?16:rows<=32?32:rows<=64?64:128;
    const size_t tiles=size_t(N/128)*((rows+bm-1)/bm);
    const unsigned wanted=tiles<208?(208+tiles-1)/tiles:1;
    const unsigned chunks=Kin/bk, cpb=(chunks+wanted-1)/wanted, ns=(chunks+cpb-1)/cpb;
    // GGML_HIP_EXL3_REG_FWHT=0 restores the ws + stage3_out path for BM>=64.
    static const bool reg_env=[]{const char * e=std::getenv("GGML_HIP_EXL3_REG_FWHT");return !e || std::atoi(e)!=0;}();
    const bool reg=reg_env && bk==32 && bm>=64 && ns==1;
    ggml_cuda_pool_alloc<float> ws(ctx.pool());
    ggml_cuda_pool_alloc<unsigned> cnt(ctx.pool());
    if(ns>1 || (bm>=64 && !reg)){
        ws.alloc(size_t(ns)*rows*N);
        if(bm<64) {
            cnt.alloc(size_t(N/128)*((rows+bm-1)/bm));
        }
    }
    const unsigned ncnt=ns>1 && bm<64?unsigned(tiles):0;
    fast::stage1_xhat<<<dim3(std::max(Kin/128,(ncnt+63)/64),rows),64,0,stream>>>(
        x,base.suh,xs.get(),Kin,rows,cnt.get(),ncnt);
    CUDA_CHECK(cudaGetLastError());
    if(bk==64){
        fast::S2Args A{base.packed,reinterpret_cast<const uint32_t *>(xs.get()),ws.get(),N,Kin,cpb,ns,1,
                       cnt.get(),nullptr,base.svh,y,base.native};
        const dim3 grid(N/128,ns);
        switch(rows){
            case 1:fast::stage2_gemv<K,CB,1,false,0><<<grid,256,0,stream>>>(A);break;
            case 2:fast::stage2_gemv<K,CB,2,false,0><<<grid,256,0,stream>>>(A);break;
            case 3:fast::stage2_gemv<K,CB,3,false,0><<<grid,256,0,stream>>>(A);break;
            case 4:fast::stage2_gemv<K,CB,4,false,0><<<grid,256,0,stream>>>(A);break;
            case 5:fast::stage2_gemv<K,CB,5,false,0><<<grid,256,0,stream>>>(A);break;
            case 6:fast::stage2_gemv<K,CB,6,false,0><<<grid,256,0,stream>>>(A);break;
            case 7:fast::stage2_gemv<K,CB,7,false,0><<<grid,256,0,stream>>>(A);break;
            case 8:if constexpr(CB!=fast::CB_MCG || K<5)fast::stage2_gemv<K,CB,8,false,0><<<grid,256,0,stream>>>(A);break;
        }
    }else{
        fast::MA A{base.packed,xs.get(),ws.get(),y,base.svh,N,Kin,rows,cpb,ns,1,cnt.get(),base.native};
        const dim3 grid(N/128,(rows+bm-1)/bm,ns);
        switch(bm){
            case 16:fast::stage2_mfma<K,CB,16,128,32><<<grid,256,0,stream>>>(A);break;
            case 32:fast::stage2_mfma<K,CB,32,128,32><<<grid,256,0,stream>>>(A);break;
            case 64:
                if(reg)fast::stage2_mfma<K,CB,64,128,32,false,true><<<grid,256,0,stream>>>(A);
                else fast::stage2_mfma<K,CB,64,128,32,false><<<grid,256,0,stream>>>(A);
                break;
            case 128:
                if(reg)fast::stage2_mfma<K,CB,128,128,32,false,true><<<grid,256,0,stream>>>(A);
                else fast::stage2_mfma<K,CB,128,128,32,false><<<grid,256,0,stream>>>(A);
                break;
        }
        if(bm>=64 && !reg) {
            CUDA_CHECK(cudaGetLastError());
            fast::stage3_out<<<dim3(N/128,(rows+3)/4),256,0,stream>>>(ws.get(),y,base.svh,N,rows,ns);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

template<int K, int CB>
void launch_grouped(ggml_backend_cuda_context & ctx, Matrix base, const float * x, float * y,
                    const ggml_tensor * ids, unsigned channels, unsigned experts, size_t expert_bytes) {
    fast::Moe A{};
    A.packed=base.packed;A.su=base.suh;A.sv=base.svh;A.x=x;A.y=y;
    A.ids=static_cast<const char *>(ids->data);A.id_stride=ids->nb[1];
    A.expert_words=expert_bytes/sizeof(uint32_t);A.E=experts;
    A.topk=ids->ne[0];A.channels=channels;A.rows=ids->ne[0]*ids->ne[1];
    A.Kin=base.padded_inputs;A.N=base.padded_outputs;A.native=base.native;
    const auto stream=ctx.stream();
    const char * small32_env=std::getenv("GGML_HIP_EXL3_MOE_SMALL32");
    const bool small32=(!small32_env || std::atoi(small32_env)!=0) &&
                       ids->ne[1]<=32 && A.rows<=8*experts;
    if(ids->ne[1]<=16 || small32){
        const unsigned tiles=(A.N/128)*A.topk;
        const unsigned wanted=ids->ne[1]==1?(208+tiles-1)/tiles:1;
        A.cpb=((A.Kin/64+wanted-1)/wanted+3)/4*4;
        A.nsplit=(A.Kin/64+A.cpb-1)/A.cpb;
        ggml_cuda_pool_alloc<float> small_ws(ctx.pool());
        if(A.nsplit>1){small_ws.alloc(size_t(A.nsplit)*A.rows*A.N);A.ws=small_ws.get();}
        fast::moe_small<K,CB><<<dim3(A.N/128,A.rows,A.nsplit),256,0,stream>>>(A);
        CUDA_CHECK(cudaGetLastError());
        if(A.nsplit>1)fast::moe_small_out<<<dim3(A.N/128,(A.rows+3)/4),256,0,stream>>>(A);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // At most seven padding rows per expert for fixed-M GEMV.
    const size_t capacity=size_t(A.rows)+size_t(experts)*7;
    A.nsplit=4;A.cpb=(A.Kin/64+3)/4;A.nsplit=(A.Kin/64+A.cpb-1)/A.cpb;
    A.m_nsplit=4;A.m_cpb=(A.Kin/32+3)/4;A.m_nsplit=(A.Kin/32+A.m_cpb-1)/A.m_cpb;
    A.ws_stride=std::max(A.nsplit,A.m_nsplit);
    ggml_cuda_pool_alloc<uint16_t> xs(ctx.pool(),capacity*A.Kin);
    ggml_cuda_pool_alloc<float> ws(ctx.pool(),capacity*A.ws_stride*A.N);
    ggml_cuda_pool_alloc<int> counts(ctx.pool(),experts);
    ggml_cuda_pool_alloc<int> ranks(ctx.pool(),A.rows), gt(ctx.pool(),experts);
    ggml_cuda_pool_alloc<int> mt(ctx.pool(),2*(size_t(experts)+(A.rows+63)/64)), tasks(ctx.pool(),2);
    ggml_cuda_pool_alloc<unsigned> offsets(ctx.pool(),experts);
    A.xs=xs.get();A.ws=ws.get();A.counts=counts.get();A.ranks=ranks.get();
    A.g_tasks=gt.get();A.m_tasks=mt.get();A.g_count=tasks.get();A.m_count=tasks.get()+1;A.offsets=offsets.get();
    fast::moe_routes<<<(experts+3)/4,256,0,stream>>>(A);
    CUDA_CHECK(cudaGetLastError());
    fast::moe_tasks<<<1,1,0,stream>>>(A);
    CUDA_CHECK(cudaGetLastError());
    fast::moe_xhat<<<dim3(A.Kin/128,(A.rows+3)/4),256,0,stream>>>(A);
    CUDA_CHECK(cudaGetLastError());
    fast::moe_gemv<K,CB><<<dim3(A.N/128,A.nsplit,8),256,0,stream>>>(A);
    CUDA_CHECK(cudaGetLastError());
    fast::moe_mfma<K,CB><<<dim3(A.N/128,A.m_nsplit,8),256,0,stream>>>(A);
    CUDA_CHECK(cudaGetLastError());
    fast::moe_out<<<dim3(A.N/128,(A.rows+3)/4),256,0,stream>>>(A);
    CUDA_CHECK(cudaGetLastError());
}

template<int K, int CB>
void launch_fast(ggml_backend_cuda_context & ctx, Matrix base, const ggml_tensor * x, ggml_tensor * dst) {
    if(dst->op==GGML_OP_MUL_MAT_ID){
        launch_grouped<K,CB>(ctx,base,static_cast<const float *>(x->data),static_cast<float *>(dst->data),
                            dst->src[2],x->ne[1],dst->src[0]->ne[2],dst->src[0]->nb[2]);
    }else{
        launch_dense<K,CB>(ctx,base,static_cast<const float *>(x->data),static_cast<float *>(dst->data),ggml_nrows(dst));
    }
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
    const char * fast_env=std::getenv("GGML_HIP_EXL3_FAST");
    const char * oracle_env=std::getenv("GGML_HIP_EXL3_ORACLE");
    if ((!fast_env || std::atoi(fast_env)!=0) && (!oracle_env || std::atoi(oracle_env)==0) &&
        c.window==16 && c.nhw>=32 && c.nhw<=96 && c.nhw%16==0 &&
        inputs%128==0 && outputs%128==0) {
        switch(c.nhw) {
            case 32:
                if(c.codebook)launch_fast<2,fast::CB_MCG>(ctx,base,x,dst);
                else launch_fast<2,fast::CB_MUL1>(ctx,base,x,dst);
                break;
            case 48:
                if(c.codebook)launch_fast<3,fast::CB_MCG>(ctx,base,x,dst);
                else launch_fast<3,fast::CB_MUL1>(ctx,base,x,dst);
                break;
            case 64:
                if(c.codebook)launch_fast<4,fast::CB_MCG>(ctx,base,x,dst);
                else launch_fast<4,fast::CB_MUL1>(ctx,base,x,dst);
                break;
            case 80:
                if(c.codebook)launch_fast<5,fast::CB_MCG>(ctx,base,x,dst);
                else launch_fast<5,fast::CB_MUL1>(ctx,base,x,dst);
                break;
            case 96:
                if(c.codebook)launch_fast<6,fast::CB_MCG>(ctx,base,x,dst);
                else launch_fast<6,fast::CB_MUL1>(ctx,base,x,dst);
                break;
        }
        return;
    }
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
