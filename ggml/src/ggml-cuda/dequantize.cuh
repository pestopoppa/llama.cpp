#include "common.cuh"

#if defined(GGML_USE_HIP)
static inline bool ggml_hip_table16_enabled() {
    static const bool enabled = [] { const char * e = getenv("GGML_HIP_TABLE16"); return !e || atoi(e) != 0; }();
    return enabled;
}

template<bool mxfp4>
static __device__ __forceinline__ uint32_t ggml_hip_table16(uint32_t q) {
    const uint32_t a = mxfp4 ? 0x03020100u : 0xbfad9881u;
    const uint32_t b = mxfp4 ? 0x0c080604u : 0xf6eaddcfu;
    const uint32_t c = mxfp4 ? 0xfdfeff00u : 0x26190d01u;
    const uint32_t d = mxfp4 ? 0xf4f8fafcu : 0x71594535u;
    const uint32_t lo = __builtin_amdgcn_perm(b, a, q & 0x07070707u);
    const uint32_t hi = __builtin_amdgcn_perm(d, c, q & 0x07070707u);
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((q & 0x08080808u) >> 1));
}

static __device__ __forceinline__ int ggml_hip_table16_byte(uint32_t v, int i) {
    return (int8_t) (v >> (8*i));
}
#endif

static __device__ __forceinline__ void dequantize_q1_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q1_0 * x = (const block_q1_0 *) vx;

    const float d = x[ib].d;

    const int bit_index_0 = iqs;
    const int bit_index_1 = iqs + 1;

    const int byte_index_0 = bit_index_0 / 8;
    const int bit_offset_0 = bit_index_0 % 8;

    const int byte_index_1 = bit_index_1 / 8;
    const int bit_offset_1 = bit_index_1 % 8;

    // Extract bits: 1 = +d, 0 = -d (branchless)
    const int bit_0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 1;
    const int bit_1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 1;

    v.x = (2*bit_0 - 1) * d;
    v.y = (2*bit_1 - 1) * d;
}

static __device__ __forceinline__ void dequantize_q2_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q2_0 * x = (const block_q2_0 *) vx;

    const float d = x[ib].d;

    // iqs is even (QR2_0 == 1, two consecutive values per call), so both 2-bit codes are in the same byte.
    const int q = x[ib].qs[iqs / 4] >> (2*(iqs % 4));

    // 00 = -d, 01 = 0, 10 = +d, 11 = +2d
    v.x = (((q >> 0) & 3) - 1) * d;
    v.y = (((q >> 2) & 3) - 1) * d;
}

template<bool use_table16 = false>
static __device__ __forceinline__ void dequantize_iq4_nl(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_iq4_nl * x = (const block_iq4_nl *) vx;
    const float d = x[ib].d;
    const int q = x[ib].qs[iqs];
#if defined(GGML_USE_HIP)
    if constexpr (use_table16) {
        v.x = d * ggml_hip_table16_byte(ggml_hip_table16<false>(q), 0);
        v.y = d * ggml_hip_table16_byte(ggml_hip_table16<false>(q >> 4), 0);
        return;
    }
#endif
    v.x = d * kvalues_iq4nl[q & 0xf];
    v.y = d * kvalues_iq4nl[q >> 4];
}

static __device__ __forceinline__ void dequantize_q4_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const float d = x[ib].d;

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x - 8.0f) * d;
    v.y = (v.y - 8.0f) * d;
}

static __device__ __forceinline__ void dequantize_q4_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q5_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const float d = x[ib].d;

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x - 16.0f) * d;
    v.y = (v.y - 16.0f) * d;
}

static __device__ __forceinline__ void dequantize_q5_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q8_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const float d = x[ib].d;

    v.x = x[ib].qs[iqs + 0];
    v.y = x[ib].qs[iqs + 1];

    v.x *= d;
    v.y *= d;
}
