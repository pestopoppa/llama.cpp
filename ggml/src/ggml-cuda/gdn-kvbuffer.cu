#include <cstring>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "gdn-kvbuffer.cuh"

namespace {
constexpr int D = 128;
constexpr int CAP = 32 - 1 + 8;
constexpr float SCALE = 0.08838834764831844f;

template<typename T>
struct record {
    float * g;
    T * k;
    T * u;

    __device__ record(gdn_kvb_slot s, int j) {
        const int stride = s.hv + (s.hk + s.hv)*D*sizeof(T)/sizeof(float);
        g = s.base + s.hv*D*D + j*stride;
        k = reinterpret_cast<T *>(g + s.hv);
        u = k + s.hk*D;
    }
};

template<int N>
__device__ float sum(float x) {
#pragma unroll
    for (int i = N/2; i; i /= 2) {
        x += __shfl_xor(x, i, N);
    }
    return x;
}

// Four waves per tile. Each eight-lane group keeps one row of S_0 across the draft.
template<typename T>
__global__ void verify_tile(gdn_kvb_slot s, gdn_kvb_input in, int n, float * out) {
    const int tid = threadIdx.x, row = tid/8, lane = tid%8;
    const int h = blockIdx.y, hk = h % s.hk, first = blockIdx.x*32;
    const int col = h*D + first;
    __shared__ float sk[32], sq[32], ck[CAP], cq[CAP];
    float base[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        base[r] = s.base[(col + row)*D + lane + 8*r];
    }

    // One suffix per lane group, plus the total decay for the frozen base.
    float total = 0, suffix[2] = {};
    for (int j = s.len - 1; j >= 0; --j) {
        const float g = record<T>(s, j).g[h];
        total += g;
        if (j > row) {
            suffix[0] += g;
        }
    }
    for (int t = 0; t < n; ++t) {
        const int p = s.len + t, key = (t*s.hk + hk)*D;
        const float g = in.g[t*s.hv + h];
        total += g;
        record<T> dst(s, p);
        if (first == 0 && tid == 0) {
            dst.g[h] = g;
        }
        float k[16], q[16], a = 0, b = 0;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = lane + 8*r;
            k[r] = float(T(in.k[key + i]));
            q[r] = in.q[key + i];
            a = fmaf(base[r], k[r], a);
            b = fmaf(base[r], q[r], b);
            if (first == 0 && h < s.hk && row == 0) {
                dst.k[hk*D + i] = T(k[r]);
            }
        }
        a = sum<8>(a);
        b = sum<8>(b);
        if (lane == 0) {
            sk[row] = a;
            sq[row] = b;
        }

        // Read draft keys from input so independent tiles never depend on another block's stores.
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int j = row + z*32;
            if (j <= p) {
                suffix[z] += j == p ? 0.0f : g;
                float x = 0, y = 0;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const int i = hk*D + lane + 8*r;
                    const float kj = j < s.len ? float(record<T>(s, j).k[i]) :
                                     float(T(in.k[(j - s.len)*s.hk*D + i]));
                    x = fmaf(kj, k[r], x);
                    y = fmaf(kj, q[r], y);
                }
                x = sum<8>(x);
                y = sum<8>(y);
                if (lane == 0) {
                    const float decay = expf(suffix[z]);
                    ck[j] = decay*x;
                    cq[j] = decay*y;
                }
            }
        }
        __syncthreads();
        if (tid < 32) {
            const int c = col + tid, idx = t*s.hv*D + c;
            float ret = expf(total)*sk[tid], o = expf(total)*sq[tid];
            for (int j = 0; j < p; ++j) {
                const float u = float(record<T>(s, j).u[c]);
                ret = fmaf(ck[j], u, ret);
                o   = fmaf(cq[j], u, o);
            }
            const T u = T(in.beta[t*s.hv + h]*(in.v[idx] - ret));
            dst.u[c] = u;
            out[idx] = SCALE*fmaf(cq[p], float(u), o);
        }
        __syncthreads();
    }
}

template<typename T>
__global__ void fold_tile(gdn_kvb_slot s) {
    const int i = threadIdx.x, h = blockIdx.y, c = h*D + blockIdx.x*8;
    __shared__ float decay[CAP + 1];
    if (i == 0) {
        float total = 0;
        for (int j = s.len - 1; j >= 0; --j) {
            decay[j] = expf(total);
            total += record<T>(s, j).g[h];
        }
        decay[s.len] = expf(total);
    }
    __syncthreads();
    float a[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        a[r] = decay[s.len]*s.base[(c + r)*D + i];
    }
    for (int j = 0; j < s.len; ++j) {
        record<T> f(s, j);
        const float k = float(f.k[(h % s.hk)*D + i]);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            a[r] = fmaf(decay[j]*float(f.u[c + r]), k, a[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        s.base[(c + r)*D + i] = a[r];
    }
}

__global__ void scan(float * state, int hk, int hv, gdn_kvb_input in, int n, float * out) {
    const int h = blockIdx.y, c = h*D + blockIdx.x*4 + threadIdx.x/64, i = threadIdx.x%64;
    float x = state[c*D + i], y = state[c*D + i + 64];
    for (int t = 0; t < n; ++t) {
        const int key = (t*hk + h%hk)*D + i, v = t*hv*D + c;
        const float a = expf(in.g[t*hv + h]), k = in.k[key], l = in.k[key + 64];
        const float u = in.beta[t*hv + h]*(in.v[v] - a*sum<64>(x*k + y*l));
        x = a*x + k*u;
        y = a*y + l*u;
        const float o = sum<64>(x*in.q[key] + y*in.q[key + 64]);
        if (i == 0) {
            out[v] = SCALE*o;
        }
        float * snapshot = state + (n - t)*hv*D*D + c*D;
        snapshot[i] = x;
        snapshot[i + 64] = y;
    }
}
} // namespace

hipError_t gdn_kvb_slot::verify(gdn_kvb_input in, int n, float * out, hipStream_t stream) {
    if (hk <= 0 || hv <= 0 || hv%hk || m < 1 || m > 32 || width < 1 || width > 8 ||
        len < 0 || len >= m || n < 1 || n > width) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(D/32, hv);
    if (fp16) {
        verify_tile<half><<<grid, 256, 0, stream>>>(*this, in, n, out);
    } else {
        verify_tile<float><<<grid, 256, 0, stream>>>(*this, in, n, out);
    }
    const hipError_t err = hipGetLastError();
    pending = err == hipSuccess ? n : 0;
    return err;
}

hipError_t gdn_kvb_slot::accept(int n) {
    if (n < 0 || n > pending) {
        return hipErrorInvalidValue;
    }
    len += n;
    pending = 0;
    return hipSuccess;
}

hipError_t gdn_kvb_slot::fold(hipStream_t stream) {
    if (len < 0 || len > CAP || len > m - 1 + width || hk <= 0 || hv <= 0 || hv%hk) {
        return hipErrorInvalidValue;
    }
    if (len) {
        const dim3 grid(D/8, hv);
        if (fp16) {
            fold_tile<half><<<grid, D, 0, stream>>>(*this);
        } else {
            fold_tile<float><<<grid, D, 0, stream>>>(*this);
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return err;
        }
    }
    len = pending = 0;
    return hipSuccess;
}

hipError_t gdn_kvb_scan(float * state, int hk, int hv, gdn_kvb_input in, int n, float * out, hipStream_t stream) {
    scan<<<dim3(D/4, hv), 256, 0, stream>>>(state, hk, hv, in, n, out);
    return hipGetLastError();
}

hipError_t gdn_kvb_slot::save(std::vector<uint8_t> & blob, hipStream_t stream) const {
    const uint32_t hdr[] = { 0x4b564246u, fp16 ? 0x10002u : 2u, uint32_t(hk), uint32_t(hv),
                             D, D, uint32_t(m), uint32_t(width), uint32_t(len) };
    blob.resize(sizeof(hdr) + bytes(len));
    std::memcpy(blob.data(), hdr, sizeof(hdr));
    hipError_t err = hipMemcpyAsync(blob.data() + sizeof(hdr), base, bytes(len), hipMemcpyDeviceToHost, stream);
    return err == hipSuccess ? hipStreamSynchronize(stream) : err;
}

hipError_t gdn_kvb_slot::load(const std::vector<uint8_t> & blob, hipStream_t stream) {
    uint32_t hdr[9];
    if (blob.size() < sizeof(hdr)) {
        return hipErrorInvalidValue;
    }
    std::memcpy(hdr, blob.data(), sizeof(hdr));
    if (hdr[0] != 0x4b564246u || hdr[1] != (fp16 ? 0x10002u : 2u) || hdr[2] != uint32_t(hk) ||
        hdr[3] != uint32_t(hv) || hdr[4] != D || hdr[5] != D || hdr[8] > uint32_t(m - 1 + width) ||
        blob.size() != sizeof(hdr) + bytes(hdr[8])) {
        return hipErrorInvalidValue;
    }
    hipError_t err = hipMemcpyAsync(base, blob.data() + sizeof(hdr), bytes(hdr[8]), hipMemcpyHostToDevice, stream);
    if (err == hipSuccess) {
        err = hipStreamSynchronize(stream);
    }
    if (err == hipSuccess) {
        len = hdr[8];
        pending = 0;
    }
    return err;
}
