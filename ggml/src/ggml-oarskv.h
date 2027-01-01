#pragma once

// OARSKV packed KV codec (V15-OARSKV-PACKED-2P5BIT-KV-1), shared by the CPU op, the HIP/CUDA
// kernels and the unit test so that every backend produces the same bits.
//
// Layout (oarskv-packed-layout-v1, little endian, codes unsigned LSB first):
//   K: per 32-token group and KV head: [2-bit slab | 4-bit slab | metadata]
//      slot s < n_unprot -> 2-bit channel, 8 bytes (32 tokens), at s*8
//      slot s >= n_unprot -> 4-bit channel, 16 bytes, at n_unprot*8 + (s - n_unprot)*16
//      metadata: 4 bytes per slot (BF16 minimum, BF16 range) at n_unprot*8 + n_prot*16 + 4*s
//      slots are "ascending unprotected channels then ascending protected channels"
//   V: per token and KV head: 64 bytes of 2-bit codes in channel order, then
//      8 x (BF16 minimum, BF16 range) for the 32-channel groups (96 bytes)
//   dequant: minimum + code * (range / (2^bits - 1)); zero range gives the minimum
//
// Quantization picks minimum = BF16 rounded toward -inf of min(x) and range = BF16 rounded toward +inf
// of max(x) - minimum, so the grid covers every value; codes round to nearest and clamp.
// Only exactly rounded operations (sub, mul, div, fmaf) are used: no contraction-dependent math.

#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define OARSKV_HD static inline __host__ __device__
#else
#define OARSKV_HD static inline
#endif

#define OARSKV_GROUP      32                        // tokens per key group, channels per value group
#define OARSKV_HEAD_DIM   256
#define OARSKV_V_HEAD_B   96                        // 64 code bytes + 8 groups * 4 metadata bytes
#define OARSKV_V_META_OFF 64
#define OARSKV_ORDER_N    (2 + 2*OARSKV_HEAD_DIM)   // n_prot, head byte offset, slot->channel, channel->slot

#define OARSKV_ORD_NPROT  0
#define OARSKV_ORD_OFFSET 1
#define OARSKV_ORD_S2C    2
#define OARSKV_ORD_C2S    (2 + OARSKV_HEAD_DIM)

OARSKV_HD uint32_t oarskv_f32_bits(float f) { union { float f; uint32_t u; } x; x.f = f; return x.u; }
OARSKV_HD float    oarskv_bits_f32(uint32_t u) { union { float f; uint32_t u; } x; x.u = u; return x.f; }

OARSKV_HD float oarskv_bf16_to_f32(uint16_t h) { return oarskv_bits_f32((uint32_t) h << 16); }

// largest BF16 <= f (finite f)
OARSKV_HD uint16_t oarskv_bf16_floor(float f) {
    const uint32_t u = oarskv_f32_bits(f);
    uint16_t h = (uint16_t) (u >> 16);
    if ((u & 0xFFFFu) && (u & 0x80000000u)) {
        h++; // negative with dropped bits: step the magnitude up
    }
    return h;
}

// smallest BF16 >= f (finite, non-negative f)
OARSKV_HD uint16_t oarskv_bf16_ceil(float f) {
    const uint32_t u = oarskv_f32_bits(f);
    uint16_t h = (uint16_t) (u >> 16);
    if (u & 0xFFFFu) {
        h++;
    }
    return h;
}

// metadata word: BF16 minimum in the low half, BF16 range in the high half
OARSKV_HD uint32_t oarskv_meta(float mn, float mx) {
    const uint16_t bmin = oarskv_bf16_floor(mn);
    const float    r    = mx - oarskv_bf16_to_f32(bmin);
    const uint16_t brng = r > 0.0f ? oarskv_bf16_ceil(r) : (uint16_t) 0;
    return (uint32_t) bmin | ((uint32_t) brng << 16);
}

OARSKV_HD float oarskv_meta_min  (uint32_t m) { return oarskv_bf16_to_f32((uint16_t) (m & 0xFFFFu)); }
OARSKV_HD float oarskv_meta_range(uint32_t m) { return oarskv_bf16_to_f32((uint16_t) (m >> 16)); }

OARSKV_HD float oarskv_inv (float range, uint32_t q) { return range > 0.0f ? (float) q / range : 0.0f; }
OARSKV_HD float oarskv_step(float range, uint32_t q) { return range / (float) q; }

OARSKV_HD uint32_t oarskv_code(float x, float mn, float inv, uint32_t q) {
    float t = fmaf(x - mn, inv, 0.5f);
    t = fminf(fmaxf(t, 0.0f), (float) q); // NaN -> 0
    return (uint32_t) t;
}

OARSKV_HD float oarskv_deq(uint32_t code, float mn, float step) { return fmaf((float) code, step, mn); }

OARSKV_HD uint32_t oarskv_k_head_bytes(int n_prot) {
    return (uint32_t) ((OARSKV_HEAD_DIM - n_prot)*8 + n_prot*16 + OARSKV_HEAD_DIM*4);
}

OARSKV_HD uint32_t oarskv_k_slot_off(int slot, int n_unprot) {
    return slot < n_unprot ? (uint32_t) slot*8 : (uint32_t) (n_unprot*8 + (slot - n_unprot)*16);
}

// little-endian byte loads so the host reference does not depend on alignment
static inline uint32_t oarskv_ld32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
static inline void oarskv_st32(uint8_t * p, uint32_t v) {
    p[0] = (uint8_t) v; p[1] = (uint8_t) (v >> 8); p[2] = (uint8_t) (v >> 16); p[3] = (uint8_t) (v >> 24);
}

// ---- host reference (one head) ---------------------------------------------------------------------------------

// x: [32 tokens][256 channels]; ord: OARSKV_ORDER_N entries of this head; dst: oarskv_k_head_bytes(n_prot) bytes
static inline void oarskv_ref_pack_k_head(uint8_t * dst, const int32_t * ord, const float * x) {
    const int np = ord[OARSKV_ORD_NPROT];
    const int nu = OARSKV_HEAD_DIM - np;
    uint8_t * meta = dst + nu*8 + np*16;
    memset(dst, 0, (size_t) (nu*8 + np*16));
    for (int s = 0; s < OARSKV_HEAD_DIM; ++s) {
        const int      c    = ord[OARSKV_ORD_S2C + s];
        const int      bits = s < nu ? 2 : 4;
        const uint32_t q    = (1u << bits) - 1;
        float mn = x[c], mx = x[c];
        for (int t = 1; t < OARSKV_GROUP; ++t) {
            mn = fminf(mn, x[t*OARSKV_HEAD_DIM + c]);
            mx = fmaxf(mx, x[t*OARSKV_HEAD_DIM + c]);
        }
        const uint32_t m = oarskv_meta(mn, mx);
        oarskv_st32(meta + 4*s, m);
        const float fmin = oarskv_meta_min(m);
        const float inv  = oarskv_inv(oarskv_meta_range(m), q);
        uint8_t * codes = dst + oarskv_k_slot_off(s, nu);
        for (int t = 0; t < OARSKV_GROUP; ++t) {
            const uint32_t code = oarskv_code(x[t*OARSKV_HEAD_DIM + c], fmin, inv, q);
            codes[(t*bits)/8] |= (uint8_t) (code << ((t*bits) % 8));
        }
    }
}

// y: [32 tokens][256 channels] in the original channel order
static inline void oarskv_ref_unpack_k_head(float * y, const uint8_t * src, const int32_t * ord) {
    const int np = ord[OARSKV_ORD_NPROT];
    const int nu = OARSKV_HEAD_DIM - np;
    const uint8_t * meta = src + nu*8 + np*16;
    for (int s = 0; s < OARSKV_HEAD_DIM; ++s) {
        const int      c    = ord[OARSKV_ORD_S2C + s];
        const int      bits = s < nu ? 2 : 4;
        const uint32_t q    = (1u << bits) - 1;
        const uint32_t m    = oarskv_ld32(meta + 4*s);
        const float    fmin = oarskv_meta_min(m);
        const float    step = oarskv_step(oarskv_meta_range(m), q);
        const uint8_t * codes = src + oarskv_k_slot_off(s, nu);
        for (int t = 0; t < OARSKV_GROUP; ++t) {
            const uint32_t code = (codes[(t*bits)/8] >> ((t*bits) % 8)) & q;
            y[t*OARSKV_HEAD_DIM + c] = oarskv_deq(code, fmin, step);
        }
    }
}

// x: 256 channels of one token; dst: 96 bytes
static inline void oarskv_ref_pack_v_head(uint8_t * dst, const float * x) {
    memset(dst, 0, OARSKV_V_META_OFF);
    for (int j = 0; j < OARSKV_HEAD_DIM/OARSKV_GROUP; ++j) {
        const float * g = x + j*OARSKV_GROUP;
        float mn = g[0], mx = g[0];
        for (int i = 1; i < OARSKV_GROUP; ++i) {
            mn = fminf(mn, g[i]);
            mx = fmaxf(mx, g[i]);
        }
        const uint32_t m = oarskv_meta(mn, mx);
        oarskv_st32(dst + OARSKV_V_META_OFF + 4*j, m);
        const float fmin = oarskv_meta_min(m);
        const float inv  = oarskv_inv(oarskv_meta_range(m), 3);
        for (int i = 0; i < OARSKV_GROUP; ++i) {
            const int c = j*OARSKV_GROUP + i;
            dst[c/4] |= (uint8_t) (oarskv_code(g[i], fmin, inv, 3) << (2*(c % 4)));
        }
    }
}

static inline void oarskv_ref_unpack_v_head(float * y, const uint8_t * src) {
    for (int c = 0; c < OARSKV_HEAD_DIM; ++c) {
        const uint32_t m = oarskv_ld32(src + OARSKV_V_META_OFF + 4*(c/OARSKV_GROUP));
        y[c] = oarskv_deq((src[c/4] >> (2*(c % 4))) & 3u, oarskv_meta_min(m), oarskv_step(oarskv_meta_range(m), 3));
    }
}
