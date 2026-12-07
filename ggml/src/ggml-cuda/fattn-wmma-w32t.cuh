#pragma once

// WAVE 32T: GQA-packed D=256 prefill FlashAttention for gfx90a, bit-compatible with
//     flash_attn_ext_f16<256, 16, 4, 64, float, false> (fattn-wmma-f16.cu).
//
// The base kernel works on 16 query tokens of ONE head per block, so the 8 heads that share a K/V head each stream K and V
// again, V as 16 bit scatter loads. This kernel works on 8 tokens x 8 heads = 64 columns per block:
//   - Every wave owns 16 columns (2 tokens x 8 heads) for all KV rows. K and V are read from global memory once per block,
//     16 KV rows (8 KiB) per step, as whole contiguous rows, and are handed to the 4 waves through a double buffer in LDS.
//     The rows of step s+1 are requested before the MFMAs of step s.
//   - The MFMA output layout (column = lane%16, row = 4*(lane/16) + reg) is also the MFMA B input layout, so the KQ tile goes
//     through the softmax and into the V product in registers.
//
// What keeps the result bit-identical to the base kernel (do not "simplify" without giving that up):
//   - the softmax maximum is updated once per FATTN_KQ_STRIDE rows,
//   - the row sum is added in the order of the base: lane sums over k, k+64, k+128, k+192, then the warp_reduce_sum<64> tree,
//   - the VKQ accumulator is rounded to FP16 after every 16 KV rows (rocWMMA's emulated FP16 accumulator),
//   - the KV split (gridDim.y) is the one the base kernel would get, see ggml_cuda_flash_attn_ext_wmma_w32t.

#define W32T_D       256
#define W32T_NCOLS1  8 // query tokens per block
#define W32T_NCOLS2  8 // heads per block, all of them share one K/V head
#define W32T_NWAVES  4
#define W32T_MIN_NQ  32

#if defined(GGML_USE_HIP) && defined(__gfx90a__)
#define W32T_DEVICE_CODE
// LLVM doubles the argument on gfx90a: at most 256 VGPRs + AGPRs = 2 waves/SIMD. It also selects the VGPR form of the MFMA,
// whose results need no v_accvgpr_read/write for the FP16 rounding.
#define W32T_KERNEL_ATTR  __attribute__((amdgpu_num_vgpr(128)))
#define W32T_MFMA(a, b, c) __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0)
#define W32T_SCHED_FENCE() __builtin_amdgcn_sched_barrier(0) // keeps prefetches early and the register pressure bounded
#define W32T_KEEP_F32(x)   asm volatile("" : "+v"(x))
#define W32T_UNIFORM(x)    __builtin_amdgcn_readfirstlane(x)
#elif !defined(W32T_KERNEL_ATTR) // the host parity test brings its own definitions
#define W32T_KERNEL_ATTR
#endif

#if defined(W32T_DEVICE_CODE)
typedef __attribute__((ext_vector_type(4))) _Float16 w32t_h4;
typedef __attribute__((ext_vector_type(8))) _Float16 w32t_h8;
typedef __attribute__((ext_vector_type(4))) float    w32t_f4;
typedef __attribute__((ext_vector_type(2))) uint32_t w32t_u2;
typedef __attribute__((ext_vector_type(FATTN_KQ_STRIDE/16))) uint32_t w32t_u16; // register array, can be indexed with a loop variable

// The 4 KV rows of a 16 row step that this wave fetches, 4 consecutive elements per lane: one load is one whole row.
// src is the same for all lanes (SGPR), offs is the 32 bit byte offset of the lane (VGPR): no 64 bit VALU address math.
static __device__ __forceinline__ void w32t_fetch(w32t_h4 (&rows)[4], const char * src, const uint32_t offs, const int64_t nb_row) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        rows[r] = *(const w32t_h4 *) (src + r*nb_row + offs);
    }
}

static __device__ __forceinline__ void w32t_round(w32t_f4 & x) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        x[r] = (float) (_Float16) x[r];
    }
}
#endif // defined(W32T_DEVICE_CODE)

__launch_bounds__(W32T_NWAVES*64, 1)
W32T_KERNEL_ATTR
static __global__ void flash_attn_ext_f16_w32t(
        const char * Q_ptr,
        const char * K_ptr,
        const char * V_ptr,
        const char * mask_ptr,
        const char * sinks_ptr,
        const int  * KV_max_ptr,
        const uint8_t * KV_live_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int64_t nb32, const int64_t nb33) {
#if defined(W32T_DEVICE_CODE)
    constexpr int D      = W32T_D;
    constexpr int nfrag  = D/16;                 // MFMA blocks along the head dimension
    constexpr int nsteps = FATTN_KQ_STRIDE/16;   // MFMA blocks along the KV dimension
    constexpr int nbuf   = 16*D/4;               // LDS buffer size of one step in units of 4 halves

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int col  = lane % 16; // MFMA column (B, C) or row (A)
    const int quad = lane / 16; // MFMA k = 4*quad + 0..3 (A, B), row = 4*quad + 0..3 (C)

    const int n_tiles_z = ne02 / W32T_NCOLS2;
    const int sequence  = blockIdx.z / n_tiles_z;
    const int head0     = (blockIdx.z - sequence*n_tiles_z) * W32T_NCOLS2;
    const int head      = head0 + col % W32T_NCOLS2;
    const int head_kv   = head0 / (ne02 / ne12);

    // Columns past the last token repeat the last token, their results are dropped at the end:
    const int  i_token = blockIdx.x*W32T_NCOLS1 + 2*wave + col/W32T_NCOLS2;
    const int  i_tok_r = min(i_token, int(ne01.z) - 1);

    const float    * Q    = (const float    *) (Q_ptr + int64_t(nb03)*sequence + int64_t(nb02)*head + int64_t(nb01)*i_tok_r);
    const char * K    = K_ptr + nb13*sequence + int64_t(nb12)*head_kv;
    const char * V    = V_ptr + nb13*sequence + int64_t(nb12)*head_kv; // K and V have same shape
    const char * mask = mask_ptr + nb33*(sequence % ne33) + int64_t(nb31)*(blockIdx.x*W32T_NCOLS1);

    const int64_t  nb_row    = nb11;
    const uint32_t offs_lane = 4*sizeof(_Float16)*lane;
    const uint32_t offs_mask = uint32_t(nb31)*uint32_t(i_tok_r - int(blockIdx.x*W32T_NCOLS1)) + 4*sizeof(_Float16)*quad;

    // This wave fetches the rows 4*wave + 0..3 of every step:
    const int wave_u = W32T_UNIFORM(wave);
    const char * K_fetch = K + 4*wave_u*nb_row;
    const char * V_fetch = V + 4*wave_u*nb_row;

    // Double buffer for the 16 KV rows of a step.
    // K: [D/4][16 rows][4 elements], the row index is rotated by the D/4 index: no bank conflicts for writes and reads.
    // V: [4 row quads][D][4 rows], i.e. transposed.
    __shared__ __align__(16) w32t_h4 buf[2*nbuf];

    int iK_w[4];
    int iK_r[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        iK_w[r] = lane*16 + ((4*wave + r + lane) & 15);
        iK_r[r] = (4*r + quad)*16 + ((col + 4*r + quad) & 15);
    }
    const int iV_w = wave*D + 4*lane;
    const int iV_r = quad*D + col;

    const auto put_K = [&](const int ib, const w32t_h4 (&rows)[4]) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            buf[ib*nbuf + iK_w[r]] = rows[r];
        }
    };
    const auto put_V = [&](const int ib, const w32t_h4 (&rows)[4]) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const w32t_h8 tmp = {
                rows[0][i + 0], rows[1][i + 0], rows[2][i + 0], rows[3][i + 0],
                rows[0][i + 1], rows[1][i + 1], rows[2][i + 1], rows[3][i + 1],
            };
            *(w32t_h8 *) &buf[ib*nbuf + iV_w + i] = tmp;
        }
    };

    // MFMA inputs for the 4 blocks 4*g + 0..3 along the head dimension:
    const auto get_K = [&](w32t_h4 (&frag)[4], const int ib, const int g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            frag[i] = buf[ib*nbuf + iK_r[i] + g*256];
        }
    };
    const auto get_V = [&](w32t_h4 (&frag)[4], const int ib, const int g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            frag[i] = buf[ib*nbuf + iV_r + 16*(4*g + i)];
        }
    };

    w32t_h4 Q_b[nfrag];
#pragma unroll
    for (int f = 0; f < nfrag; ++f) {
        const w32t_f4 tmp = *(const w32t_f4 *) (Q + 16*f + 4*quad);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float tmp_s = tmp[r] * scale;
            W32T_KEEP_F32(tmp_s); // the base rounds to FP32 and then to FP16, v_fma_mixlo_f16 would round once
            Q_b[f][r] = (_Float16) tmp_s;
        }
    }

    half2 VKQ[nfrag][2];
#pragma unroll
    for (int f = 0; f < nfrag; ++f) {
        VKQ[f][0] = make_half2(0.0f, 0.0f);
        VKQ[f][1] = make_half2(0.0f, 0.0f);
    }
    float KQ_max    = -FLT_MAX/2.0f;
    float KQ_rowsum = 0.0f;

    const int k_VKQ_max = W32T_UNIFORM(KV_max_ptr ? KV_max_ptr[sequence*gridDim.x + blockIdx.x] : ne11);
    const uint8_t * KV_live_row = KV_live_ptr ? KV_live_ptr + int64_t(sequence*gridDim.x + blockIdx.x)*(ne11/FATTN_KQ_STRIDE) : nullptr;
    const auto next_live = [&](int k) -> int {
        if (KV_live_row) {
            while (k < k_VKQ_max && flash_attn_kv_chunk_is_dead<FATTN_KQ_STRIDE>(KV_live_row, k)) {
                k += gridDim.y*FATTN_KQ_STRIDE;
            }
        }
        return W32T_UNIFORM(k);
    };

    int k_VKQ_0 = next_live(blockIdx.y*FATTN_KQ_STRIDE);

    w32t_h4 rows[4]; // rows in flight
    if (k_VKQ_0 < k_VKQ_max) {
        w32t_fetch(rows, K_fetch + k_VKQ_0*nb_row, offs_lane, nb_row);
        put_K(0, rows);
    }
    __syncthreads();

    while (k_VKQ_0 < k_VKQ_max) {
        const int  k_VKQ_next = next_live(k_VKQ_0 + gridDim.y*FATTN_KQ_STRIDE);
        const bool has_next   = k_VKQ_next < k_VKQ_max;

        // KQ, 16 KV rows per step. Reads buffer s%2, fills buffer (s+1)%2.
        w32t_f4 KQ[nsteps];
#pragma unroll
        for (int s = 0; s < nsteps; ++s) {
            if (s + 1 < nsteps) {
                w32t_fetch(rows, K_fetch + (k_VKQ_0 + 16*(s + 1))*nb_row, offs_lane, nb_row);
            } else {
                w32t_fetch(rows, V_fetch + k_VKQ_0*nb_row, offs_lane, nb_row);
            }
            W32T_SCHED_FENCE();

            w32t_f4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
            w32t_h4 K_a[4];
            get_K(K_a, s % 2, 0);
#pragma unroll
            for (int g = 0; g < nfrag/4; ++g) {
                w32t_h4 K_a_next[4];
                if (g + 1 < nfrag/4) {
                    get_K(K_a_next, s % 2, g + 1);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc = W32T_MFMA(K_a[i], Q_b[4*g + i], acc);
                    K_a[i] = K_a_next[i];
                }
                W32T_SCHED_FENCE();
            }
            KQ[s] = acc;
            W32T_SCHED_FENCE();

            if (s + 1 < nsteps) {
                put_K((s + 1) % 2, rows);
            } else {
                put_V(0, rows);
            }
            __syncthreads();
        }

        w32t_fetch(rows, V_fetch + (k_VKQ_0 + 16)*nb_row, offs_lane, nb_row);

        // Softmax in registers. Lane and register r of step s hold KV row 16*s + 4*quad + r.
        float KQ_max_new = KQ_max;
        {
            w32t_h4 mask_tmp[nsteps];
#pragma unroll
            for (int s = 0; s < nsteps; ++s) {
                mask_tmp[s] = *(const w32t_h4 *) (mask + (k_VKQ_0 + 16*s)*int64_t(sizeof(_Float16)) + offs_mask);
            }
#pragma unroll
            for (int s = 0; s < nsteps; ++s) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    KQ[s][r] += (float) mask_tmp[s][r];
                    KQ_max_new = max(KQ_max_new, KQ[s][r] + FATTN_KQ_MAX_OFFSET);
                }
                W32T_SCHED_FENCE();
            }
        }
        KQ_max_new = fmaxf(KQ_max_new, __shfl_xor_sync(0xffffffff, KQ_max_new, 32, 64));
        KQ_max_new = fmaxf(KQ_max_new, __shfl_xor_sync(0xffffffff, KQ_max_new, 16, 64));

        const float diff_max = KQ_max - KQ_max_new;
        float KQ_max_scale = expf(diff_max);
        if (diff_max <= SOFTMAX_FTZ_THRESHOLD) {
            KQ_max_scale = 0.0f;
        }
        KQ_max = KQ_max_new;

        w32t_u16 KQ_b[2]; // KQ_b[i][s]: rows 16*s + 4*quad + 2*i + 0..1 as FP16
        float sum[4][4]; // [(k/16) % 4][k % 4], the lane sums of the base kernel
#pragma unroll
        for (int s = 0; s < nsteps; ++s) {
            w32t_h4 KQ_h;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float diff = KQ[s][r] - KQ_max;
                float val = expf(diff);
                if (diff <= SOFTMAX_FTZ_THRESHOLD) {
                    val = 0.0f;
                }
                sum[s % 4][r] = s < 4 ? val : sum[s % 4][r] + val;
                KQ_h[r] = (_Float16) val;
            }
            KQ_b[0][s] = __builtin_bit_cast(w32t_u2, KQ_h)[0];
            KQ_b[1][s] = __builtin_bit_cast(w32t_u2, KQ_h)[1];
            W32T_SCHED_FENCE();
        }
        // Order of warp_reduce_sum<64>: lane distance 1, 2 (registers here), 4, 8 (lanes here), 16, 32 (registers here).
        float part[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            part[i]  = (sum[i][0] + sum[i][1]) + (sum[i][2] + sum[i][3]);
            part[i] += __shfl_xor_sync(0xffffffff, part[i], 16, 64);
            part[i] += __shfl_xor_sync(0xffffffff, part[i], 32, 64);
        }
        KQ_rowsum = KQ_max_scale*KQ_rowsum + ((part[0] + part[1]) + (part[2] + part[3]));

        // V*KQ, same buffer scheme. Only two steps are unrolled, otherwise the KV loop does not fit into the 32 KiB
        // instruction cache.
        w32t_f4 VKQ_c[nfrag];
#pragma unroll
        for (int f = 0; f < nfrag; ++f) {
            VKQ_c[f] = (w32t_f4) {0.0f, 0.0f, 0.0f, 0.0f};
        }
        const auto step_V = [&](const int s, const int ib) {
            const w32t_h4 KQ_s = __builtin_bit_cast(w32t_h4, (w32t_u2) {KQ_b[0][s], KQ_b[1][s]});

            // Block f is rounded 8 MFMAs after it was written, i.e. without waiting for the result. For f >= 8 that is in
            // the next step, right before the block is used again. After the last step make_half2 below does it.
            w32t_h4 V_a[4];
            get_V(V_a, ib, 0);
#pragma unroll
            for (int g = 0; g < nfrag/4; ++g) {
                w32t_h4 V_a_next[4];
                if (g + 1 < nfrag/4) {
                    get_V(V_a_next, ib, g + 1);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int f = 4*g + i;
                    VKQ_c[f] = W32T_MFMA(V_a[i], KQ_s, VKQ_c[f]);
                    V_a[i] = V_a_next[i];
                    w32t_round(VKQ_c[(f + nfrag/2) % nfrag]);
                }
                W32T_SCHED_FENCE();
            }
        };

        // On entry of step s the rows of step s are in LDS and the rows of step s+1 are in flight.
#pragma nounroll
        for (int s0 = 0; s0 < nsteps - 2; s0 += 2) {
#pragma unroll
            for (int ib = 0; ib < 2; ++ib) {
                step_V(s0 + ib, ib);
                put_V(1 - ib, rows);
                w32t_fetch(rows, V_fetch + (k_VKQ_0 + 16*(s0 + ib + 2))*nb_row, offs_lane, nb_row);
                W32T_SCHED_FENCE();
                __syncthreads();
            }
        }
        // The last two steps fetch the first K rows of the next KV chunk:
        step_V(nsteps - 2, 0);
        put_V(1, rows);
        if (has_next) {
            w32t_fetch(rows, K_fetch + k_VKQ_next*nb_row, offs_lane, nb_row);
        }
        W32T_SCHED_FENCE();
        __syncthreads();

        step_V(nsteps - 1, 1);
        if (has_next) {
            put_K(0, rows);
        }
        __syncthreads();

        const half2 VKQ_scale = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
        for (int f = 0; f < nfrag; ++f) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                half2 VKQ_add = make_half2(0.0f, 0.0f);
                VKQ_add += make_half2(VKQ_c[f][2*i + 0], VKQ_c[f][2*i + 1]);
                VKQ[f][i] = VKQ_scale*VKQ[f][i] + VKQ_add;
            }
        }

        k_VKQ_0 = k_VKQ_next;
    }

    if (i_token >= int(ne01.z)) {
        return;
    }

    const int64_t j_dst = (int64_t(sequence*int(ne01.z) + i_token)*ne02 + head)*gridDim.y + blockIdx.y;

#pragma unroll
    for (int f = 0; f < nfrag; ++f) {
        w32t_f4 dst_val = {
            __low2float(VKQ[f][0]), __high2float(VKQ[f][0]), __low2float(VKQ[f][1]), __high2float(VKQ[f][1]),
        };
        if (gridDim.y == 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                dst_val[r] = fattn_div_rowsum(dst_val[r], KQ_rowsum);
            }
        }
        *(w32t_f4 *) (dst_ptr + j_dst*D + 16*f + 4*quad) = dst_val;
    }

    if (gridDim.y != 1 && quad == 0) {
        dst_meta_ptr[j_dst] = make_float2(KQ_max, KQ_rowsum);
    }

    GGML_UNUSED_VARS(sinks_ptr, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne03, ne10, ne13,
        nb21, nb22, nb23, ne31, ne32, nb32);
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_live_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              nb01, nb02, nb03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              nb31, nb32, nb33);
    NO_DEVICE_CODE;
#endif // defined(W32T_DEVICE_CODE)
}
