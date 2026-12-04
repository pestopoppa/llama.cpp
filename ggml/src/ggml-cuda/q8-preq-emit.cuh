#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
static __device__ __forceinline__ void q8_preq_emit_32lane(
        const float val, const int bl, const int tid,
        int32_t * __restrict__ aq, float * __restrict__ ad) {
    float amax = fabsf(val);
    asm volatile(
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(amax));
    amax = fmaxf(amax, __shfl_xor(amax, 16));
    const float d     = amax * (1.0f / 127.0f);
    const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const bool  ok_d  = (d > 0.0f) && isfinite(d) && isfinite(d_inv);
    const uint32_t qb = ok_d ? ((uint32_t) (int8_t) (int) rintf(val * d_inv) & 0xffu) : 0u;
    const uint32_t b1 = (uint32_t) __builtin_amdgcn_mov_dpp((int) qb, 0x55, 0xf, 0xf, true);
    const uint32_t b2 = (uint32_t) __builtin_amdgcn_mov_dpp((int) qb, 0xaa, 0xf, 0xf, true);
    const uint32_t b3 = (uint32_t) __builtin_amdgcn_mov_dpp((int) qb, 0xff, 0xf, 0xf, true);
    if ((tid & 3) == 0) {
        aq[bl * 8 + ((tid & 31) >> 2)] = (int32_t) (qb | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if ((tid & 31) == 0) {
        ad[bl] = ok_d ? d : 0.0f;
    }
}

// WAVE 7C-R3: 8 lanes x float4 = one 32-float block (i4 = lane & 7 = int32 slot). Same DPP max, d, d_inv, ok_d and
// rintf as q8_moe_preq_quantize / q8_prequant_vecs_f32 -> bit-identical {aq, ad}. All 64 lanes must be active.
static __device__ __forceinline__ void q8_preq_emit_8lane_f4(
        const float4 v, const int bl, const int i4,
        int32_t * __restrict__ aq, float * __restrict__ ad) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    asm volatile(
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "s_nop 2\n\t"
        "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(amax));
    const float d     = amax * (1.0f / 127.0f);
    const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const bool  ok_d  = (d > 0.0f) && isfinite(d) && isfinite(d_inv);
    int32_t q4 = 0;
    if (ok_d) {
        const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(v.x * d_inv) & 0xffu;
        const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(v.y * d_inv) & 0xffu;
        const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(v.z * d_inv) & 0xffu;
        const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(v.w * d_inv) & 0xffu;
        q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    aq[bl * 8 + i4] = q4;
    if (i4 == 0) {
        ad[bl] = ok_d ? d : 0.0f;
    }
}
#endif
