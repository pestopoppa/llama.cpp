#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif

namespace amd_soa {
inline bool enabled() {
    const char * v = std::getenv("GGML_HIP_AMD_SOA_FP16_MFMA");
    return v && v[0] == '1' && !v[1];
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline float reduce(const float * partial, size_t stride, int splits) {
    float sum = 0;
    for (int s = 0; s < splits; ++s) {
        sum += partial[s * stride];
    }
    return sum;
}

// X[M,K], Q[N,K], scales[N,K/32]. Split whole Q8_0 blocks cyclically.
template<class Half>
float reference(const Half * x, const int8_t * q, const Half * scales,
                int blocks, int splits, float * partial) {
    for (int s = 0; s < splits; ++s) {
        float sum = 0;
        for (int b = s; b < blocks; b += splits) {
            for (int j = b * 32; j < (b + 1) * 32; ++j) {
                sum += float(x[j]) * float(Half(float(scales[b]) * q[j]));
            }
        }
        partial[s] = sum;
    }
    return reduce(partial, 1, splits);
}

#if defined(__HIPCC__) && (!defined(__HIP_DEVICE_COMPILE__) || defined(__gfx90a__))
using frag = _Float16 __attribute__((ext_vector_type(4)));
using acc = float __attribute__((ext_vector_type(4)));

static __global__ void dense(const _Float16 * x, const int8_t * q, const _Float16 * scales,
                             float * partial, int blocks) {
    __shared__ _Float16 tile[2][128][32];
    const int tid = threadIdx.x;
    const int wave = tid / 64;
    const int lane = tid % 64;
    const int m = blockIdx.y * 64;
    const int n = blockIdx.x * 64;
    const int row = tid / 8;
    const int col = tid % 8 * 4;
    const int a = wave / 2 * 16;
    const int b = wave % 2 * 32;
    acc sums[2] = {};
    auto stage = [&](int slot, int k) {
        const size_t xi = (size_t(m + row) * blocks + k) * 32 + col;
        const size_t qi = size_t(n + row) * blocks + k;
        const float d = scales[qi];
        for (int j = 0; j < 4; ++j) {
            tile[slot][row][col+j] = x[xi+j];
            tile[slot][64+row][col+j] = _Float16(d * q[qi*32+col+j]);
        }
    };
    int slot = 0;
    stage(slot, blockIdx.z);
    for (int k = blockIdx.z; k < blocks; k += gridDim.z) {
        __syncthreads();
        if (k + int(gridDim.z) < blocks) {
            stage(slot ^ 1, k + gridDim.z);
        }
        for (int h = 0; h < 32; h += 16) {
            const int offset = h + lane / 16 * 4;
            frag lhs, rhs[2];
            for (int j = 0; j < 4; ++j) {
                lhs[j] = tile[slot][a + lane%16][offset+j];
                for (int t = 0; t < 2; ++t) {
                    rhs[t][j] = tile[slot][64 + b + t*16 + lane%16][offset+j];
                }
            }
#if defined(__gfx90a__)
            for (int t = 0; t < 2; ++t) {
                sums[t] = __builtin_amdgcn_mfma_f32_16x16x16f16(lhs, rhs[t], sums[t], 0, 0, 0);
            }
#endif
        }
        slot ^= 1;
    }
    const size_t ld = size_t(gridDim.x) * 64;
    for (int j = 0; j < 4; ++j) {
        const size_t r = size_t(blockIdx.z) * gridDim.y * 64 + m + a + lane/16*4 + j;
        for (int t = 0; t < 2; ++t) {
            partial[r*ld + n + b + t*16 + lane%16] = sums[t][j];
        }
    }
}

static __global__ void finish(const float * partial, float * out, size_t count, int splits) {
    const size_t i = size_t(blockIdx.x)*256 + threadIdx.x;
    if (i < count) {
        out[i] = reduce(partial + i, count, splits);
    }
}

// Caller supplies splits*M*N floats of scratch and a gfx90a stream.
inline bool launch(const _Float16 * x, const int8_t * q, const _Float16 * scales,
                   float * scratch, float * out, int m, int n, int k, int splits, hipStream_t stream) {
    if (!enabled() || m <= 0 || n <= 0 || m%64 || n%64 || k%32 || splits < 1 ||
        splits > k/32 || splits > 65535) {
        return false;
    }
    const size_t count = size_t(m)*n;
    if (count/256 > 0x7fffffff) {
        return false;
    }
    dense<<<dim3(n/64, m/64, splits), 512, 0, stream>>>(x, q, scales, scratch, k/32);
    if (hipGetLastError() != hipSuccess) {
        return false;
    }
    finish<<<count/256, 256, 0, stream>>>(scratch, out, count, splits);
    return hipGetLastError() == hipSuccess;
}
#endif
} // namespace amd_soa
