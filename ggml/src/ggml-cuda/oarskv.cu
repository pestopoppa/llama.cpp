// V15-OARSKV-PACKED-2P5BIT-KV-1: packed 2/4-bit K + 2-bit V cache kernels.
//
// One 64-thread block (a single wave64 on CDNA2 gfx90a) per (32-cell group or cell, KV head). Each lane owns
// four adjacent channels, so every row access is one coalesced 8-byte load/store per lane (512 B per row).
// The math is the shared codec in ggml-oarskv.h, which keeps the kernels bit-identical to the CPU reference.

#include "oarskv.cuh"
#include "../ggml-oarskv.h"

#define OARSKV_THREADS 64
static_assert(OARSKV_HEAD_DIM == 4*OARSKV_THREADS, "one lane per 4 channels");

// ---- pack ----

// key group: lane owns channels c = tid + 64*j (coalesced 2-byte loads, one min/max pass, one code pass)
static __global__ void __launch_bounds__(OARSKV_THREADS)
oarskv_pack_k(uint8_t * __restrict__ packed, const size_t nb1, const half * __restrict__ ring, const int n_ring,
              const int n_embd, const int32_t * __restrict__ ctl, const int32_t * __restrict__ order) {
    const int g = ctl[blockIdx.x];
    if (g < 0) {
        return;
    }
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;
    const int32_t * ord = order + h*OARSKV_ORDER_N;
    const int nu = OARSKV_HEAD_DIM - ord[OARSKV_ORD_NPROT];
    uint8_t * dst  = packed + (size_t) g*nb1 + ord[OARSKV_ORD_OFFSET];
    uint8_t * meta = dst + nu*8 + (OARSKV_HEAD_DIM - nu)*16;
    const half * src = ring + h*OARSKV_HEAD_DIM;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tid + OARSKV_THREADS*j;
        float mn = INFINITY, mx = -INFINITY;
        for (int t = 0; t < OARSKV_GROUP; ++t) {
            const float x = __half2float(src[(size_t) ((g*OARSKV_GROUP + t) % n_ring)*n_embd + c]);
            mn = fminf(mn, x);
            mx = fmaxf(mx, x);
        }
        const int      s    = ord[OARSKV_ORD_C2S + c];
        const bool     is4  = s >= nu;
        const uint32_t q    = is4 ? 15u : 3u;
        const int      bits = is4 ? 4 : 2;
        const uint32_t m    = oarskv_meta(mn, mx);
        const float    fmin = oarskv_meta_min(m);
        const float    inv  = oarskv_inv(oarskv_meta_range(m), q);
        *(uint32_t *) (meta + 4*s) = m;

        uint32_t * words = (uint32_t *) (dst + oarskv_k_slot_off(s, nu));
        uint32_t w = 0;
        for (int t = 0; t < OARSKV_GROUP; ++t) {
            const float x = __half2float(src[(size_t) ((g*OARSKV_GROUP + t) % n_ring)*n_embd + c]);
            w |= oarskv_code(x, fmin, inv, q) << ((t*bits) & 31);
            if (((t + 1)*bits & 31) == 0) {
                words[(t*bits) >> 5] = w;
                w = 0;
            }
        }
    }
}

// value token: lane owns channels 4*tid..4*tid+3, 8 lanes share one 32-channel group
static __global__ void __launch_bounds__(OARSKV_THREADS)
oarskv_pack_v(uint8_t * __restrict__ packed, const size_t nb1, const half * __restrict__ ring, const int n_ring,
              const int n_embd, const int32_t * __restrict__ ctl) {
    const int g = ctl[blockIdx.x / OARSKV_GROUP];
    if (g < 0) {
        return;
    }
    const int cell = g*OARSKV_GROUP + blockIdx.x % OARSKV_GROUP;
    const int h    = blockIdx.y;
    const int tid  = threadIdx.x;

    const uint2 raw = *(const uint2 *) (ring + (size_t) (cell % n_ring)*n_embd + h*OARSKV_HEAD_DIM + 4*tid);
    const half2 a = *(const half2 *) &raw.x;
    const half2 b = *(const half2 *) &raw.y;
    const float x[4] = { __low2float(a), __high2float(a), __low2float(b), __high2float(b) };

    float mn = fminf(fminf(x[0], x[1]), fminf(x[2], x[3]));
    float mx = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFF, mn, off, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFF, mx, off, 8));
    }
    const uint32_t m    = oarskv_meta(mn, mx);
    const float    fmin = oarskv_meta_min(m);
    const float    inv  = oarskv_inv(oarskv_meta_range(m), 3);

    uint8_t * dst = packed + (size_t) cell*nb1 + h*OARSKV_V_HEAD_B;
    uint32_t byte = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        byte |= oarskv_code(x[i], fmin, inv, 3) << (2*i);
    }
    dst[tid] = (uint8_t) byte;
    if ((tid & 7) == 0) {
        *(uint32_t *) (dst + OARSKV_V_META_OFF + 4*(tid >> 3)) = m;
    }
}

// ---- dequantize 32 cells of one head into rows (read and restore share this) ----

struct oarskv_rows {
    char * base;
    size_t row_stride;  // bytes between consecutive cells (ignored when n_ring > 0)
    int    n_ring;      // > 0: rows live in a ring at (cell % n_ring)*ring_stride
    size_t ring_stride;
    __device__ half * row(int cell) const {
        return (half *) (base + (n_ring > 0 ? (size_t) (cell % n_ring)*ring_stride : (size_t) cell*row_stride));
    }
};

static __device__ __forceinline__ void oarskv_st4(half * p, const float y[4]) {
    half2 a = __floats2half2_rn(y[0], y[1]);
    half2 b = __floats2half2_rn(y[2], y[3]);
    uint2 raw;
    raw.x = *(uint32_t *) &a;
    raw.y = *(uint32_t *) &b;
    *(uint2 *) p = raw;
}

static __device__ void oarskv_deq_k_group(const oarskv_rows out, const int cell0, const int n, const int h,
                                          const uint8_t * __restrict__ packed, const size_t nb1,
                                          const int32_t * __restrict__ ord) {
    const int tid = threadIdx.x;
    const int nu  = OARSKV_HEAD_DIM - ord[OARSKV_ORD_NPROT];
    const uint8_t * src  = packed + (size_t) (cell0 / OARSKV_GROUP)*nb1 + ord[OARSKV_ORD_OFFSET];
    const uint8_t * meta = src + nu*8 + (OARSKV_HEAD_DIM - nu)*16;

    uint32_t w[4][4];
    float    fmin[4], step[4];
    bool     is4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int s = ord[OARSKV_ORD_C2S + 4*tid + i];
        is4[i] = s >= nu;
        const uint32_t m = *(const uint32_t *) (meta + 4*s);
        fmin[i] = oarskv_meta_min(m);
        step[i] = oarskv_step(oarskv_meta_range(m), is4[i] ? 15u : 3u);
        const uint32_t * codes = (const uint32_t *) (src + oarskv_k_slot_off(s, nu));
        w[i][0] = codes[0];
        w[i][1] = codes[1];
        w[i][2] = is4[i] ? codes[2] : 0u;
        w[i][3] = is4[i] ? codes[3] : 0u;
    }
    const int t0 = cell0 % OARSKV_GROUP;
#pragma unroll
    for (int t = 0; t < OARSKV_GROUP; ++t) {
        if (t < t0 || t >= t0 + n) {
            continue;
        }
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t c2 = (w[i][t >> 4] >> (2*(t & 15))) & 3u;
            const uint32_t c4 = (w[i][t >> 3] >> (4*(t &  7))) & 15u;
            y[i] = oarskv_deq(is4[i] ? c4 : c2, fmin[i], step[i]);
        }
        oarskv_st4(out.row(cell0 - t0 + t) + h*OARSKV_HEAD_DIM + 4*tid, y);
    }
}

static __device__ void oarskv_deq_v_cells(const oarskv_rows out, const int cell0, const int n, const int h,
                                          const uint8_t * __restrict__ packed, const size_t nb1) {
    const int tid = threadIdx.x;
    for (int t = 0; t < n; ++t) {
        const uint8_t * src = packed + (size_t) (cell0 + t)*nb1 + h*OARSKV_V_HEAD_B;
        const uint32_t code = src[tid];
        const uint32_t m    = *(const uint32_t *) (src + OARSKV_V_META_OFF + 4*(tid >> 3));
        const float    fmin = oarskv_meta_min(m);
        const float    step = oarskv_step(oarskv_meta_range(m), 3);
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            y[i] = oarskv_deq((code >> (2*i)) & 3u, fmin, step);
        }
        oarskv_st4(out.row(cell0 + t) + h*OARSKV_HEAD_DIM + 4*tid, y);
    }
}

// ---- read: sealed groups are dequantized, everything newer comes from the native ring ----

static __global__ void __launch_bounds__(OARSKV_THREADS)
oarskv_read(half * __restrict__ dst, const size_t nb2_dst, const int n_kv,
            const uint8_t * __restrict__ packed, const size_t nb1, const half * __restrict__ ring, const int n_ring,
            const int n_embd, const int32_t * __restrict__ ctl, const int32_t * __restrict__ order) {
    const int cell0 = blockIdx.x*OARSKV_GROUP;
    const int h     = blockIdx.y;
    const int n     = min(OARSKV_GROUP, n_kv - cell0);
    // dst is contiguous [256, n_head, n_kv]: head h of cell c starts at c*nb2 + h*256 halves
    const oarskv_rows out = { (char *) dst, nb2_dst, 0, 0 };

    if (cell0 < ctl[0]*OARSKV_GROUP) {
        if (order) {
            oarskv_deq_k_group(out, cell0, n, h, packed, nb1, order + h*OARSKV_ORDER_N);
        } else {
            oarskv_deq_v_cells(out, cell0, n, h, packed, nb1);
        }
        return;
    }
    const int tid = threadIdx.x;
    for (int t = 0; t < n; ++t) {
        const int cell = cell0 + t;
        *(uint2 *) (out.row(cell) + h*OARSKV_HEAD_DIM + 4*tid) =
            *(const uint2 *) (ring + (size_t) (cell % n_ring)*n_embd + h*OARSKV_HEAD_DIM + 4*tid);
    }
}

static __global__ void __launch_bounds__(OARSKV_THREADS)
oarskv_restore(half * __restrict__ ring, const int n_ring, const int n_embd, const uint8_t * __restrict__ packed,
               const size_t nb1, const int32_t * __restrict__ ctl, const int32_t * __restrict__ order) {
    const int g = ctl[0];
    const int n = min(ctl[1], OARSKV_GROUP);
    if (g < 0 || n <= 0) {
        return;
    }
    const int h = blockIdx.y;
    const oarskv_rows out = { (char *) ring, 0, n_ring, (size_t) n_embd*sizeof(half) };
    if (order) {
        oarskv_deq_k_group(out, g*OARSKV_GROUP, n, h, packed, nb1, order + h*OARSKV_ORDER_N);
    } else {
        oarskv_deq_v_cells(out, g*OARSKV_GROUP, n, h, packed, nb1);
    }
}

bool ggml_cuda_oarskv_supported(const ggml_tensor * op) {
    const int mode = ggml_get_op_params_i32(op, 0);
    const ggml_tensor * ring = mode == GGML_OARSKV_RESTORE ? op->src[0] : op->src[1];
    return ring->ne[0] % OARSKV_HEAD_DIM == 0 && ring->ne[1] % OARSKV_GROUP == 0 &&
           (mode != GGML_OARSKV_READ || ggml_is_contiguous(op));
}

void ggml_cuda_op_oarskv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int mode = ggml_get_op_params_i32(dst, 0);
    const ggml_tensor * ring   = mode == GGML_OARSKV_RESTORE ? dst->src[0] : dst->src[1];
    const ggml_tensor * packed = mode == GGML_OARSKV_RESTORE ? dst->src[1] : dst->src[0];
    const ggml_tensor * ctl    = dst->src[2];
    const int32_t * order  = dst->src[3] ? (const int32_t *) dst->src[3]->data : nullptr;
    const int       n_head = (int) (ring->ne[0] / OARSKV_HEAD_DIM);
    const int       n_ring = (int) ring->ne[1];
    const int       n_embd = (int) ring->ne[0];
    cudaStream_t stream = ctx.stream();

    half    * ring_d   = (half *) ring->data;
    uint8_t * packed_d = (uint8_t *) packed->data;
    const int32_t * ctl_d = (const int32_t *) ctl->data;

    switch (mode) {
        case GGML_OARSKV_PACK: {
            const int n_ctl = (int) ggml_nelements(ctl);
            if (order) {
                oarskv_pack_k<<<dim3(n_ctl, n_head), OARSKV_THREADS, 0, stream>>>(
                    packed_d, packed->nb[1], ring_d, n_ring, n_embd, ctl_d, order);
            } else {
                oarskv_pack_v<<<dim3(n_ctl*OARSKV_GROUP, n_head), OARSKV_THREADS, 0, stream>>>(
                    packed_d, packed->nb[1], ring_d, n_ring, n_embd, ctl_d);
            }
        } break;
        case GGML_OARSKV_READ: {
            const int n_kv = (int) dst->ne[2];
            oarskv_read<<<dim3((n_kv + OARSKV_GROUP - 1)/OARSKV_GROUP, n_head), OARSKV_THREADS, 0, stream>>>(
                (half *) dst->data, dst->nb[2], n_kv, packed_d, packed->nb[1], ring_d, n_ring, n_embd, ctl_d, order);
        } break;
        case GGML_OARSKV_RESTORE: {
            oarskv_restore<<<dim3(1, n_head), OARSKV_THREADS, 0, stream>>>(
                ring_d, n_ring, n_embd, packed_d, packed->nb[1], ctl_d, order);
        } break;
        default:
            GGML_ABORT("unknown oarskv mode");
    }
}
