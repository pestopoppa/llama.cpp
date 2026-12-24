#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)
#define TQ1_INLINE static __device__ __forceinline__
#else
#define TQ1_INLINE static inline
#endif

TQ1_INLINE int tq1_0_trit(const uint8_t b, const int n) {
    const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    const uint8_t q = (uint8_t) (b * pow3[n]);
    return (int) (((uint16_t) q * 3) >> 8) - 1;
}

TQ1_INLINE int tq1_0_get(const block_tq1_0 * x, const int r) {
    if (r < 160) {
        return tq1_0_trit(x->qs[r % 32], r / 32);
    }
    if (r < 240) {
        const int s = r - 160;
        return tq1_0_trit(x->qs[32 + s % 16], s / 16);
    }
    const int s = r - 240;
    return tq1_0_trit(x->qh[s % 4], s / 4);
}

// A logical 32-lane subgroup covers a block in eight coalesced stripes.
TQ1_INLINE void tq1_0_lane(const block_tq1_0 * x, int lane, float t[8]) {
    const uint8_t q = x->qs[lane];
    for (int n = 0; n < 5; ++n) {
        t[n] = tq1_0_trit(q, n);
    }
    const uint8_t tail = x->qs[32 + lane % 16];
    t[5] = tq1_0_trit(tail, lane / 16);
    t[6] = tq1_0_trit(tail, 2 + lane / 16);
    t[7] = lane < 16 ? tq1_0_trit(tail, 4) : tq1_0_trit(x->qh[lane % 4], (lane - 16) / 4);
}

#undef TQ1_INLINE
