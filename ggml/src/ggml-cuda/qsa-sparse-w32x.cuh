#pragma once

#include "fattn.cuh"

// W32X: MFMA prefill kernel for G = 8 (default ON; GGML_HIP_QSA_PREFILL_W32X=0 -> W29B). Included by
// qsa-sparse.cu after W29B; taken wherever W29B would be, for D = 256, G = 8, F16 or Q8_0 K/V, or Q8_0 K + Q4_0 V.
//
// W29B (MI210, Q8_0, 2048 query tokens, width 2051): 12.9 ms per call, ~540 CU cycles per wave and 8-cell
// batch, against ~310-350 VALU instructions in the loop of which only 33 are packed FMAs. It is issue bound: the score
// is scalar mul/fmac/add, every operand goes through LDS (staging + 16 ds_read_b128 per wave and batch), and
// each of the 4 waves repeats the softmax shuffles for its 2 heads.
//
// W32X: a workgroup is one wave that owns all 8 heads of a (query token, kv head[, split]). No LDS storage, no
// barriers. Per batch of 16 cells, with li = lane % 16, kq = lane / 16:
//   S^T[cell][head] = K Q^T : 64 x v_mfma_f32_16x16x4f32. A = K: lane gathers dims [64kq, 64kq + 64) of cell li.
//                             B = Q^T: lane holds the same dims of head li (li >= 8: zero) in VGPRs.
//   The accumulator leaves cells 4kq + t (t = 0..3) of head li in the lane, which is the B operand of
//   O^T[dim][head] = V^T P^T: 64 MFMAs. A = V^T: lane gathers dims [16li, 16li + 16) of cells 4kq + t.
//                             MFMA tile n holds dims 16i + n.
// so no score, probability or V value crosses lanes; only the per-head max and sum do (xor 16, 32). All values a
// lane accumulates belong to head li: the online-softmax rescale is a lane scalar.
// Each K/V byte is loaded by one lane per (token, kv head). K of batch m+1 is issued after the score of batch m
// and V of batch m before its score, so each gather is hidden by one MFMA phase with one register set per tensor.
//
// Precision: operands are fp32 and exact (f16 -> f32; Q8_0 d*q has 11 + 8 significant bits), softmax and
// accumulation are fp32 as in W29B. Only the summation order differs (fp32 reassociation), so the result is not
// bit-identical to W29B. Unlike W29B, fully masked batches are not skipped (a branch around the accumulator
// update makes the compiler keep two copies of it and spill).

static bool qsa_w32x() {
    static const bool v = qsa_env_int("GGML_HIP_QSA_PREFILL_W32X", 1) != 0;
    return v;
}

// W36B (GGML_HIP_QSA_W32X_SPLIT_SIG, default ON, 0 disables): split-KV with the W32F-2 output gate, applied by the combine kernel
static bool qsa_w32x_split_sig() {
    static const bool v = qsa_env_int("GGML_HIP_QSA_W32X_SPLIT_SIG", 1) != 0;
    return v;
}

// W36B/W37C (GGML_HIP_QSA_W32X_MIN_ROWS, default 4, 0 = W29B threshold only): extra, lower query-row (n_tps*n_stream) minimum
static int qsa_w32x_min_rows() {
    static const int v = std::max(0, qsa_env_int("GGML_HIP_QSA_W32X_MIN_ROWS", 4));
    return v;
}

// W37C (GGML_HIP_QSA_W32X_SPLIT_ROUND, default OFF): round the split count down and cells_per_split up to a 16-cell batch
static bool qsa_w32x_split_round() {
    static const bool v = qsa_env_int("GGML_HIP_QSA_W32X_SPLIT_ROUND", 0) != 0;
    return v;
}

// the W32F-2 output-gate epilogue (qsa_params::sigmoid) is honoured when that patch is applied as well
template <typename P, typename = void>
struct qsa_w32x_has_sigmoid {
    static constexpr bool value = false;
};
template <typename P>
struct qsa_w32x_has_sigmoid<P, decltype((void) &P::sigmoid)> {
    static constexpr bool value = true;
};

#if defined(AMD_MFMA_AVAILABLE)
// The machine scheduler sinks the gathers down to their first use to save registers, which exposes their latency.
// Nothing is scheduled across sched_barrier(0); it emits no instruction.
#define QSA_W32X_PIN() __builtin_amdgcn_sched_barrier(0)

typedef float    qsa_w32x_f4 __attribute__((ext_vector_type(4)));
typedef uint32_t qsa_w32x_u4 __attribute__((ext_vector_type(4)));
typedef qsa_w32x_u4 qsa_w32x_u4_a4 __attribute__((aligned(4)));

// D(16x16) += A(16x4) B(4x16): a = A[lane%16][lane/16], b = B[lane/16][lane%16], lane holds D[4*(lane/16) + v][lane%16]
static __device__ __forceinline__ qsa_w32x_f4 qsa_w32x_mfma(const float a, const float b, const qsa_w32x_f4 c) {
    return __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, c, 0, 0, 0);
}

static __device__ __forceinline__ float qsa_w32x_h2f(const uint32_t bits) {
    const uint16_t h = (uint16_t) bits; // scalar first: clang 18 miscompiles bit_cast of vector elements
    return (float) __builtin_bit_cast(_Float16, h);
}

// d*q of signed byte b of w, given wx = w ^ 0x80808080 (bytes q + 128) and d128 = -128*d: v_cvt_f32_ubyte + v_fma.
// Exact: the fma rounds once and d*q fits in 19 significant bits.
static __device__ __forceinline__ float qsa_w32x_deq(const uint32_t wx, const int b, const float d, const float d128) {
    return __builtin_fmaf((float) ((wx >> (8*b)) & 0xFFu), d, d128);
}

// value of lane (lane & ~3) + Q
template <int Q>
static __device__ __forceinline__ uint32_t qsa_w32x_quad(const uint32_t v) {
    return (uint32_t) __builtin_amdgcn_update_dpp(0, (int) v, Q*0x55, 0xF, 0xF, true);
}

static __device__ __forceinline__ void qsa_w32x_load4(uint32_t * dst, const char * src) {
    const qsa_w32x_u4 v = *(const qsa_w32x_u4_a4 *) src;
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}

template <ggml_type k_type, ggml_type v_type> struct qsa_w32x_raw;

template <> struct qsa_w32x_raw<GGML_TYPE_F16, GGML_TYPE_F16> {
    uint32_t k[32];
    uint32_t v[4][8];

    __device__ __forceinline__ void load_k(const char * row, const int kq) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qsa_w32x_load4(&k[4*i], row + 128*kq + 16*i);
        }
    }
    __device__ __forceinline__ float k_elem(const int s) const {
        return qsa_w32x_h2f(k[s/2] >> (16*(s%2)));
    }
    __device__ __forceinline__ void load_v(const char * const (&row)[4], const int li) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            qsa_w32x_load4(&v[t][0], row[t] + 32*li);
            qsa_w32x_load4(&v[t][4], row[t] + 32*li + 16);
        }
    }
    // zero the V of masked cells (a masked row may hold anything, 0*inf would poison the sum)
    __device__ __forceinline__ void prep_v(const bool (&valid)[4], const int) {
        if (__any(!(valid[0] && valid[1] && valid[2] && valid[3]))) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[t][i] = valid[t] ? v[t][i] : 0u;
                }
            }
        }
    }
    __device__ __forceinline__ float v_elem(const int t, const int n) const {
        return qsa_w32x_h2f(v[t][n/2] >> (16*(n%2)));
    }
};

// Q8_0 K: the two 34-byte blocks of dims [64kq, 64kq + 64) = 17 aligned dwords
struct qsa_w32x_k_q8 {
    uint32_t k[17];

    __device__ __forceinline__ void load_k(const char * row, const int kq) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qsa_w32x_load4(&k[4*i], row + 68*kq + 16*i);
        }
        k[16] = *(const uint32_t *) (row + 68*kq + 64);
    }
    __device__ __forceinline__ float k_elem(const int s) const {
        const int      w = s/4;
        const uint32_t x = w < 8 ? __builtin_amdgcn_alignbyte(k[w + 1], k[w], 2) : k[w + 1];
        const float    d = w < 8 ? qsa_w32x_h2f(k[0]) : qsa_w32x_h2f(k[8] >> 16);
        return qsa_w32x_deq(x ^ 0x80808080u, s%4, d, -128.0f*d);
    }
};

// Q8_0 V: a 68-byte block pair is shared by
// the 4 lanes of a quad (q = li % 4, 16 dims each): 4 dwords per lane at 16q + (q >= 2 ? 4 : 0), and the dword at
// 32 (last 2 bytes of block 0 + scale of block 1) of cell t is loaded by lane q = t (layout of gv7, fattn-gqa-verify.cu).
template <> struct qsa_w32x_raw<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0> : qsa_w32x_k_q8 {
    uint32_t v[4][4];
    uint32_t vb;
    float    vd[4];

    __device__ __forceinline__ void load_v(const char * const (&row)[4], const int li) {
        const int q = li % 4;
        const int m = li / 4;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            qsa_w32x_load4(v[t], row[t] + 68*m + 16*q + (q >= 2 ? 4 : 0));
        }
        const char * rb = q < 2 ? (q == 0 ? row[0] : row[1]) : (q == 2 ? row[2] : row[3]);
        vb = *(const uint32_t *) (rb + 68*m + 32);
    }
    template <int T>
    __device__ __forceinline__ void prep_v_cell(const bool valid, const int q) {
        const uint32_t w0 = v[T][0], w1 = v[T][1], w2 = v[T][2], w3 = v[T][3];
        const uint32_t first = qsa_w32x_quad<0>(w0);
        const uint32_t next  = qsa_w32x_quad<1>(w0);
        const uint32_t brdg  = qsa_w32x_quad<T>(vb);
        const uint32_t tail  = q == 0 ? next : brdg;
        const uint32_t sh    = q < 2 ? 2 : 0;
        v[T][0] = __builtin_amdgcn_alignbyte(w1,   w0, sh) ^ 0x80808080u;
        v[T][1] = __builtin_amdgcn_alignbyte(w2,   w1, sh) ^ 0x80808080u;
        v[T][2] = __builtin_amdgcn_alignbyte(w3,   w2, sh) ^ 0x80808080u;
        v[T][3] = __builtin_amdgcn_alignbyte(tail, w3, sh) ^ 0x80808080u;
        vd[T]   = valid ? qsa_w32x_h2f(q < 2 ? first : brdg >> 16) : 0.0f;
    }
    __device__ __forceinline__ void prep_v(const bool (&valid)[4], const int li) {
        prep_v_cell<0>(valid[0], li % 4);
        prep_v_cell<1>(valid[1], li % 4);
        prep_v_cell<2>(valid[2], li % 4);
        prep_v_cell<3>(valid[3], li % 4);
    }
    __device__ __forceinline__ float v_elem(const int t, const int n) const {
        return qsa_w32x_deq(v[t][n/4], n%4, vd[t], -128.0f*vd[t]);
    }
};

// Q4_0 V: 18-byte blocks {half d; qs[16]}, low nibbles = dims 0..15, high nibbles = dims 16..31. A lane's 16 dims are
// one nibble of all 16 qs bytes of block li/2, so lanes li and li ^ 1 read the same 5 aligned dwords of the 36-byte
// block pair: even block at 0 (d = low half of dword 0, qs from byte 2), odd block at 16 (d = high half of dword 0,
// qs from byte 4).
template <> struct qsa_w32x_raw<GGML_TYPE_Q8_0, GGML_TYPE_Q4_0> : qsa_w32x_k_q8 {
    uint32_t v[4][4]; // prep_v: one isolated nibble per byte
    uint32_t vt[4];
    float    vd[4];

    __device__ __forceinline__ void load_v(const char * const (&row)[4], const int li) {
        const int off = 36*(li / 4) + ((li & 2) ? 16 : 0);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            qsa_w32x_load4(v[t], row[t] + off);
            vt[t] = *(const uint32_t *) (row[t] + off + 16);
        }
    }
    __device__ __forceinline__ void prep_v(const bool (&valid)[4], const int li) {
        const bool     odd = (li & 2) != 0;
        const uint32_t sh  = (li & 1) ? 4 : 0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t w[5] = { v[t][0], v[t][1], v[t][2], v[t][3], vt[t] };
            vd[t] = valid[t] ? qsa_w32x_h2f(odd ? w[0] >> 16 : w[0]) : 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t x = odd ? w[i + 1] : __builtin_amdgcn_alignbyte(w[i + 1], w[i], 2);
                v[t][i] = (x >> sh) & 0x0F0F0F0Fu;
            }
        }
    }
    __device__ __forceinline__ float v_elem(const int t, const int n) const {
        return qsa_q4_deq(v[t][n/4], n%4, vd[t], -8.0f*vd[t]); // exact
    }
};
#endif // AMD_MFMA_AVAILABLE

// grid as W29B, 64 threads (one wave64)
template <int D, int G, ggml_type k_type, ggml_type v_type, bool sigmoid, typename P>
static __global__ void __launch_bounds__(64, 2) k_qsa_sparse_attn_w32x(const P p) {
#if defined(AMD_MFMA_AVAILABLE)
    static_assert(D == 256 && G <= 16, "W32X layout");
    constexpr int NC = 16;   // cells per batch
    constexpr int NS = D/4;  // MFMA steps of the score
    constexpr int NA = 8;    // partial accumulators of the score
    constexpr int NO = D/16; // output tiles

    const int lane  = threadIdx.x;
    const int li    = lane % 16;
    const int kq    = lane / 16;
    const int token = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int st    = blockIdx.z / p.n_split;
    const int split = blockIdx.z % p.n_split;

    const char * kbase = p.k + kvh*p.nbk2 + st*p.nbk3;
    const char * vbase = p.v + kvh*p.nbv2 + st*p.nbv3;
    const char * mrow  = p.mask + token*p.nbm1 + (st % p.mask_ne3)*p.nbm3;
    const char * trow  = p.top_k + token*p.nbt1 + st*p.nbt2;

    const int c_begin = split*p.cells_per_split;
    const int c_end   = min(p.width, c_begin + p.cells_per_split);
    const int nbatch  = (c_end - c_begin + NC - 1)/NC;

    float q[NS];
    {
        const char * qrow = p.q + token*p.nbq1 + (int64_t) (kvh*G + (li < G ? li : 0))*p.nbq2 + st*p.nbq3;
#pragma unroll
        for (int i = 0; i < NS/4; ++i) {
            const float4 v = *(const float4 *) (qrow + (NS*kq + 4*i)*sizeof(float));
            q[4*i + 0] = li < G ? v.x : 0.0f;
            q[4*i + 1] = li < G ? v.y : 0.0f;
            q[4*i + 2] = li < G ? v.z : 0.0f;
            q[4*i + 3] = li < G ? v.w : 0.0f;
        }
    }

    qsa_w32x_f4 o[NO];
#pragma unroll
    for (int n = 0; n < NO; ++n) {
        o[n] = (qsa_w32x_f4) {0.0f, 0.0f, 0.0f, 0.0f};
    }
    float M = -INFINITY;
    float L = 0.0f;

    // raw row index of cell c; the load is always in bounds, idx_row() rejects cells past the split / out of range
    auto load_idx = [&](const int c) -> int {
        return *(const int *) (trow + (uint32_t) min(c, c_end - 1)*(uint32_t) sizeof(int));
    };
    auto idx_row = [&](const int c, const int j) -> int {
        return (c < c_end && j >= 0 && j < p.n_kv) ? j : -1;
    };

    qsa_w32x_raw<k_type, v_type> raw;
    int      jk;    // raw index of cell li
    int      jv[4]; // raw indices, then rows, of cells 4kq + t
    uint32_t rm[4]; // f16 mask of cells 4kq + t

    auto load_indices = [&](const int c0) {
        jk = load_idx(c0 + li);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            jv[t] = load_idx(c0 + 4*kq + t);
        }
    };
    auto load_mk = [&](const int c0) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            jv[t] = idx_row(c0 + 4*kq + t, jv[t]);
            rm[t] = *(const uint16_t *) (mrow + (uint32_t) max(jv[t], 0)*(uint32_t) sizeof(uint16_t));
        }
        raw.load_k(kbase + (uint32_t) max(idx_row(c0 + li, jk), 0)*(uint32_t) p.nbk1, kq);
    };

    load_indices(c_begin);
    load_mk(c_begin);

    for (int m = 0; m < nbatch; ++m) {
        // ---- V of batch m, then the indices of batch m+1
        const char * vrow[4];
        bool inrange[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            inrange[t] = jv[t] >= 0;
            vrow[t]    = vbase + (uint32_t) max(jv[t], 0)*(uint32_t) p.nbv1;
        }
        raw.load_v(vrow, li);
        const int c1 = c_begin + NC*(m + 1);
        load_indices(c1);
        QSA_W32X_PIN();

        // ---- score
        // NA partial sums, added pairwise: a single D-term chain has 2-4x the rounding error of W29B
        qsa_w32x_f4 S[NA];
#pragma unroll
        for (int a = 0; a < NA; ++a) {
            S[a] = (qsa_w32x_f4) {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int i = 0; i < NS/NA; ++i) {
                S[a] = qsa_w32x_mfma(raw.k_elem(a*(NS/NA) + i), q[a*(NS/NA) + i], S[a]);
            }
        }
#pragma unroll
        for (int h = NA/2; h > 0; h /= 2) {
#pragma unroll
            for (int a = 0; a < h; ++a) {
                S[a] += S[a + h];
            }
        }
        float mb[4];
        bool  valid[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            mb[t]    = qsa_w32x_h2f(rm[t]);
            valid[t] = inrange[t] && mb[t] != -INFINITY;
        }

        // ---- mask and K of batch m+1
        QSA_W32X_PIN();
        load_mk(c1);
        QSA_W32X_PIN();

        // ---- online softmax, head = li
        float s[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            s[t] = valid[t] ? S[0][t]*p.scale + mb[t] : -INFINITY;
        }
        float bm = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
        bm = fmaxf(bm, qsa_w29b_xor<16>(bm));
        bm = fmaxf(bm, qsa_w29b_xor<32>(bm));
        const float mnew  = fmaxf(M, bm);
        const bool  ok    = mnew != -INFINITY; // false while every cell so far is masked
        const float alpha = ok ? expf(M - mnew) : 1.0f;
        float pe[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            pe[t] = ok ? expf(s[t] - mnew) : 0.0f;
        }
        float bs = (pe[0] + pe[1]) + (pe[2] + pe[3]);
        bs += qsa_w29b_xor<16>(bs);
        bs += qsa_w29b_xor<32>(bs);
        L = L*alpha + bs;
        M = mnew;

        // ---- value
        raw.prep_v(valid, li);
#pragma unroll
        for (int n = 0; n < NO; ++n) {
            o[n] *= alpha;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                o[n] = qsa_w32x_mfma(raw.v_elem(t, n), pe[t], o[n]);
            }
        }
    }

    if (li >= G) {
        return;
    }
    const int64_t n_rows = (int64_t) p.n_head*p.n_tps*p.n_stream;
    const int64_t row    = kvh*G + li + (int64_t) p.n_head*(token + (int64_t) p.n_tps*st);
    const float   inv    = p.n_split > 1 ? 1.0f : (L > 0.0f ? 1.0f/L : 0.0f);
    float * out = p.n_split > 1 ? p.part_o + (split*n_rows + row)*D : p.dst + row*D;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int d0 = 16*(4*kq + v);
#pragma unroll
        for (int n = 0; n < NO; n += 4) {
            float4 r = make_float4(o[n][v]*inv, o[n + 1][v]*inv, o[n + 2][v]*inv, o[n + 3][v]*inv);
            if constexpr (sigmoid) {
                qsa_sigmoid_apply(r, p.sigmoid, row, d0 + n);
            }
            *(float4 *) (out + d0 + n) = r;
        }
    }
    if (p.n_split > 1 && kq == 0) {
        p.part_ml[split*n_rows + row] = make_float2(M, L);
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // AMD_MFMA_AVAILABLE
}

// W32X can take these tensors on this device; independent of the split, so the split code can ask first
template <int D, int G, typename P>
static bool qsa_w32x_ok(const ggml_backend_cuda_context & ctx, const P & p) {
    if constexpr (D != 256 || G != 8) {
        return false;
    } else {
        // dword-aligned Q8_0 / Q4_0 rows (a 34 / 18 B block pair is 17 / 9 dwords); row offsets are 32-bit
        const bool fits = (uint64_t) p.n_kv*p.nbk1 <= UINT32_MAX && (uint64_t) p.n_kv*p.nbv1 <= UINT32_MAX &&
            (uintptr_t) p.k % 4 == 0 && p.nbk1 % 4 == 0 && p.nbk2 % 4 == 0 && p.nbk3 % 4 == 0 &&
            (uintptr_t) p.v % 4 == 0 && p.nbv1 % 4 == 0 && p.nbv2 % 4 == 0 && p.nbv3 % 4 == 0;
        return qsa_w32x() && fits && GGML_CUDA_CC_IS_CDNA(ggml_cuda_info().devices[ctx.device].cc);
    }
}

// launches W32X (and the W25D combine when split) if it applies; p is complete and W29B has been selected
template <int D, int G, ggml_type k_type, ggml_type v_type, typename P>
static bool qsa_w32x_try(ggml_backend_cuda_context & ctx, P p) {
    if constexpr (D != 256 || G != 8) {
        return false;
    } else {
        if (!qsa_w32x_ok<D, G>(ctx, p)) {
            return false;
        }
        cudaStream_t stream = ctx.stream();
        const int64_t n_rows = (int64_t) p.n_head*p.n_tps*p.n_stream;
        const dim3 grid(p.n_tps, p.n_head_kv, p.n_stream*p.n_split);
        if constexpr (qsa_w32x_has_sigmoid<P>::value) {
            if (p.sigmoid.gate != nullptr) {
                if (p.n_split > 1 && !qsa_w32x_split_sig()) {
                    return false; // the gate is applied by the W32F-2 combine
                }
                auto & epi = g_fa_sigmoid_epi;
                p.dst = epi.out;
                ctx.q8_m1_preq_invalidate_if_overlap(p.dst, n_rows*D*sizeof(float));
                epi.consumed = true;
                if (p.n_split > 1) {
                    // never gate the partials: the combine applies the sigmoid once, after normalisation
                    k_qsa_sparse_attn_w32x<D, G, k_type, v_type, false, P><<<grid, 64, 0, stream>>>(p);
                    const dim3 grid_c(n_rows, D/64);
                    k_qsa_sparse_combine_w25d<D, true><<<grid_c, 256, 0, stream>>>(
                        p.part_o, p.part_ml, p.dst, p.n_split, n_rows, p.sigmoid);
                } else {
                    k_qsa_sparse_attn_w32x<D, G, k_type, v_type, true, P><<<grid, 64, 0, stream>>>(p);
                }
                return true;
            }
        }
        k_qsa_sparse_attn_w32x<D, G, k_type, v_type, false, P><<<grid, 64, 0, stream>>>(p);
        if (p.n_split > 1) {
            const dim3 grid_c(n_rows, D/64);
            k_qsa_sparse_combine_w25d<D><<<grid_c, 256, 0, stream>>>(p.part_o, p.part_ml, p.dst, p.n_split, n_rows);
        }
        return true;
    }
}
