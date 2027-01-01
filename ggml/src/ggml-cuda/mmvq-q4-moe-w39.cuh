#pragma once

#ifdef W39_CPU_EMULATE
#include "../ggml-quants.h"
#include <cstring>
#include <type_traits>
#else
#include "mmid.cuh"
#endif

// CPU emulation includes the same packed decode without CUDA dependencies.
#ifdef W39_CPU_EMULATE
#define W39_HD inline
#define W39_D inline
#else
#define W39_HD __host__ __device__ __forceinline__
#define W39_D __device__ __forceinline__
#endif

#if defined(GGML_USE_HIP) || defined(W39_CPU_EMULATE)
static constexpr uint64_t W39_IQ_LO = 0x091522cf40529881ull;
static constexpr uint64_t W39_IQ_HI = 0x8ea6ba3526190dfeull;

W39_D int w39_iq_lut(int x) {
#if defined(__gfx90a__)
    return __builtin_amdgcn_perm(uint32_t(W39_IQ_LO >> 32), uint32_t(W39_IQ_LO), x) ^
           __builtin_amdgcn_perm(uint32_t(W39_IQ_HI >> 32), uint32_t(W39_IQ_HI), x ^ 0x08080808u);
#elif defined(W39_CPU_EMULATE)
    auto perm = [](uint64_t t, int s) {
        return s < 8 ? int((t >> (8 * s)) & 255) : s < 12 ? (((t >> (16 * (s - 8) + 15)) & 1) ? 255 : 0) : s == 12 ? 0 : 255;
    };
    uint32_t y = 0;
    for (int i = 0; i < 4; ++i) {
        const int s = (uint32_t(x) >> (8 * i)) & 15;
        y |= uint32_t(perm(W39_IQ_LO, s) ^ perm(W39_IQ_HI, s ^ 8)) << (8 * i);
    }
    return y;
#else
    return 0;
#endif
}

W39_D float w39_half(ggml_half h) {
#ifdef W39_CPU_EMULATE
    _Float16 f;
    memcpy(&f, &h, sizeof(f));
    return float(f);
#else
    return __half2float(h);
#endif
}

W39_D float w39_ad(ggml_half2 ds) {
#ifdef W39_CPU_EMULATE
    return w39_half(uint16_t(ds));
#else
    return __low2float(ds);
#endif
}

W39_D int w39_isum(ggml_half2 ds) {
#ifdef W39_CPU_EMULATE
    return int16_t(ds >> 16);
#else
    return q8_1_q4k_isum(ds);
#endif
}

W39_D int w39_dp4a(int w, int a) {
#ifdef W39_CPU_EMULATE
    int v = 0;
    for (int i = 0; i < 4; ++i) { v += int8_t(uint32_t(w) >> (8 * i)) * int8_t(uint32_t(a) >> (8 * i)); }
    return v;
#else
    return ggml_cuda_dp4a(w, a, 0);
#endif
}

struct w39_decoded {
    int lo, hi;
    float dl, dh, ml, mh;
};

W39_D float w39_half_bits(uint16_t bits) {
    union { uint16_t bits; ggml_half h; } u;
    u.bits = bits;
    return w39_half(u.h);
}

template <ggml_type type>
W39_D w39_decoded w39_decode(const char * p, int lane, int j) {
    w39_decoded v;
    constexpr int nh = type == GGML_TYPE_IQ4_XS ? 2 : 4;
    uint32_t dm, s0, s1 = 0, s2 = 0;
#if defined(__gfx90a__)
    const uint32_t header = lane < nh ? ((const uint32_t *) p)[lane] : 0;
    dm = __shfl(header, 0, 16);
    s0 = __shfl(header, 1, 16);
    if constexpr (nh == 4) {
        s1 = __shfl(header, 2, 16);
        s2 = __shfl(header, 3, 16);
    }
#else
    uint32_t header[nh];
    memcpy(header, p, sizeof(header));
    dm = header[0];
    s0 = header[1];
    if constexpr (nh == 4) { s1 = header[2]; s2 = header[3]; }
#endif
    const float d = w39_half_bits(dm);
    if constexpr (type == GGML_TYPE_IQ4_XS) {
        const auto * w = (const block_iq4_xs *) p;
        const int b = (lane >> 2) + 4 * j;
        const int q = ((const int *) w->qs)[lane + 16 * j];
        v.lo = w39_iq_lut(q & 0x0f0f0f0f);
        v.hi = w39_iq_lut((q >> 4) & 0x0f0f0f0f);
        const int scale = ((s0 >> (4 * b)) & 15) | (((dm >> (16 + 2 * b)) & 3) << 4);
        v.dl = v.dh = d * (scale - 32);
        v.ml = v.mh = 0.0f;
    } else {
        using block = typename std::conditional<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>::type;
        const auto * w = (const block *) p;
        const int b = 2 * (lane >> 3) + 4 * j;
        const int q = ((const int *) w->qs)[lane + 16 * j];
        v.lo = q & 0x0f0f0f0f;
        v.hi = (q >> 4) & 0x0f0f0f0f;
        if constexpr (type == GGML_TYPE_Q5_K) {
            const uint32_t h = ((const uint32_t *) w->qh)[lane & 7] >> b;
            v.lo |= (h << 4) & 0x10101010;
            v.hi |= (h << 3) & 0x10101010;
        }
        const int shift = 8 * (b & 3);
        const uint32_t lo = s0 >> shift, mi = s1 >> shift, hi = s2 >> shift;
        const int sc0 = b < 4 ? lo & 63 : (hi & 15) | (((lo >> 6) & 3) << 4);
        const int sc1 = b < 4 ? (lo >> 8) & 63 : ((hi >> 8) & 15) | (((lo >> 14) & 3) << 4);
        const int mn0 = b < 4 ? mi & 63 : ((hi >> 4) & 15) | (((mi >> 6) & 3) << 4);
        const int mn1 = b < 4 ? (mi >> 8) & 63 : ((hi >> 12) & 15) | (((mi >> 14) & 3) << 4);
        v.dl = d * sc0;
        v.dh = d * sc1;
        v.ml = w39_half_bits(dm >> 16) * mn0;
        v.mh = w39_half_bits(dm >> 16) * mn1;
    }
    return v;
}

template <ggml_type type>
W39_D float w39_dot(w39_decoded w, const block_q8_1 * y, int lane, int j) {
    constexpr bool iq = type == GGML_TYPE_IQ4_XS;
    const int b = iq ? (lane >> 2) + 4 * j : 2 * (lane >> 3) + 4 * j;
    const int q = iq ? lane & 3 : lane & 7;
    const int a0 = ((const int *) y[b].qs)[q];
    const int a1 = ((const int *) y[iq ? b : b + 1].qs)[iq ? q + 4 : q];
    const float d0 = w39_ad(y[b].ds);
    const float d1 = w39_ad(y[iq ? b : b + 1].ds);
    float v = w.dl * (d0 * w39_dp4a(w.lo, a0)) + w.dh * (d1 * w39_dp4a(w.hi, a1));
    if constexpr (type == GGML_TYPE_Q4_K) {
        if (q == 0) {
            v -= w.ml * (d0 * w39_isum(y[b].ds)) + w.mh * (d1 * w39_isum(y[b + 1].ds));
        }
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        v -= w.ml * (d0 * w39_dp4a(0x01010101, a0)) +
             w.mh * (d1 * w39_dp4a(0x01010101, a1));
    }
    return v;
}

#endif

#if defined(GGML_USE_HIP) && !defined(W39_CPU_EMULATE)
template <ggml_type type, bool fused, bool direct, int C>
static __device__ __forceinline__ void w39_rows(
        const char * up, const char * gate, const block_q8_1 * y, float * dst, const uint32_t * entries,
        int expert, int count, int K, int N, int nch_y, int sy, int dy, int dc,
        size_t row_bytes, size_t expert_bytes) {
#if defined(__gfx90a__)
    const int lane = threadIdx.x & 15;
    const int group = threadIdx.x >> 4;
    constexpr int rows = direct ? 8 : 32;
    constexpr int serial = direct ? 1 : 2;
    constexpr int bs = type == GGML_TYPE_Q4_K ? sizeof(block_q4_K) :
                       type == GGML_TYPE_Q5_K ? sizeof(block_q5_K) : sizeof(block_iq4_xs);
#pragma unroll 1
    for (int r = 0; r < serial; ++r) {
        const int row = blockIdx.x * rows + r * 16 + group;
        float u[C] = {}, g[C] = {};
        const char * wu = up + expert * expert_bytes + row * row_bytes;
        const char * wg = fused ? gate + expert * expert_bytes + row * row_bytes : wu;
#pragma unroll 1
        for (int k = 0; k < K / 256; ++k) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const w39_decoded a = w39_decode<type>(wu + k * bs, lane, j);
                const w39_decoded b = fused ? w39_decode<type>(wg + k * bs, lane, j) : a;
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    if (c < count) {
                        const int token = mmid_compact_entry_token(entries[c]);
                        const int slot = mmid_compact_entry_slot(entries[c]);
                        const block_q8_1 * yc = y + (int64_t(token) * nch_y + slot % nch_y) * sy + 8 * k;
                        u[c] += w39_dot<type>(a, yc, lane, j);
                        if constexpr (fused) { g[c] += w39_dot<type>(b, yc, lane, j); }
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) {
#pragma unroll
            for (int mask = 8; mask; mask >>= 1) {
                u[c] += __shfl_xor(u[c], mask, 16);
                if constexpr (fused) { g[c] += __shfl_xor(g[c], mask, 16); }
            }
            if (lane == 0 && c < count && row < N) {
                const int token = mmid_compact_entry_token(entries[c]);
                const int slot = mmid_compact_entry_slot(entries[c]);
                dst[int64_t(token) * dy + int64_t(slot) * dc + row] = fused ? u[c] * ggml_cuda_op_silu_single(g[c]) : u[c];
            }
        }
    }
#else
    GGML_UNUSED_VARS(up, gate, y, dst, entries, expert, count, K, N, nch_y, sy, dy, dc, row_bytes, expert_bytes);
#endif
}

template <ggml_type type, bool fused, bool direct, int C>
static __global__ __launch_bounds__(direct ? 128 : 256)
void mmvq_q4_moe_w39(const char * up, const char * gate, const block_q8_1 * y, const int32_t * ids,
        const mmid_compact_pair * pairs, const uint32_t * n_pairs, float * dst,
        int K, int N, int used, int ids_stride, int nch_y, int sy, int dy, int dc,
        size_t row_bytes, size_t expert_bytes, int n_experts) {
#if defined(__gfx90a__)
    const int pi = blockIdx.y;
    int expert, count;
    uint32_t entries[C];
    if constexpr (direct) {
        expert = ids[pi];
        count = 1;
        entries[0] = mmid_compact_pack_entry(0, pi);
    } else {
        if (pi >= *n_pairs) { return; }
        const auto p = pairs[pi];
        expert = p.expert_id;
        count = p.count;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            entries[c] = p.entries[c % 4];
        }
        if constexpr (C == 8) {
            if (pi > 0 && pairs[pi - 1].expert_id == expert) { return; }
            if (pi + 1 < *n_pairs && pairs[pi + 1].expert_id == expert) {
                const auto next = pairs[pi + 1];
                count += next.count;
#pragma unroll
                for (int c = 4; c < 8; ++c) { entries[c] = next.entries[c - 4]; }
            }
        }
    }
    if ((unsigned) expert >= (unsigned) n_experts) {
        if constexpr (direct) {
            if (expert < 0) { zero_mmid_row(dst + (size_t) pi * dc, N); }
        }
        return;
    }
    if constexpr (!direct) {
        bool duplicate = false;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            if (c < count) {
                const int t = mmid_compact_entry_token(entries[c]);
                const int first = mmid_compact_entry_slot(entries[c]);
#pragma unroll 1
                for (int s = first + 1; s < used; ++s) { duplicate |= ids[int64_t(t) * ids_stride + s] == expert; }
            }
        }
        // The compact bitmask keeps one slot per token. Revisit all slots for duplicate IDs.
        if (duplicate) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                if (c < count) {
                    const int t = mmid_compact_entry_token(entries[c]);
#pragma unroll 1
                    for (int s = mmid_compact_entry_slot(entries[c]); s < used; ++s) {
                        if (ids[int64_t(t) * ids_stride + s] == expert) {
                            const uint32_t entry = mmid_compact_pack_entry(t, s);
                            w39_rows<type, fused, direct, 1>(up, gate, y, dst, &entry, expert, 1,
                                K, N, nch_y, sy, dy, dc, row_bytes, expert_bytes);
                        }
                    }
                }
            }
            return;
        }
    }
#define W39_ROWS(COUNT) w39_rows<type, fused, direct, COUNT>(up, gate, y, dst, entries, expert, count, \
        K, N, nch_y, sy, dy, dc, row_bytes, expert_bytes)
    if constexpr (direct) {
        W39_ROWS(1);
    } else {
        if (count == 1) { W39_ROWS(1); }
        else if (count == 2) { W39_ROWS(2); }
        else if (count <= 4) { W39_ROWS(4); }
        else if constexpr (C == 8) { W39_ROWS(8); }
    }
#undef W39_ROWS

#else
    GGML_UNUSED_VARS(up, gate, y, ids, pairs, n_pairs, dst, K, N, used, ids_stride, nch_y, sy, dy, dc,
                     row_bytes, expert_bytes, n_experts);
    NO_DEVICE_CODE;
#endif
}
#endif

#undef W39_HD
#undef W39_D
