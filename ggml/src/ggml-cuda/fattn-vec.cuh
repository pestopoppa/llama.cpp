#include "common.cuh"
#include "fattn-common.cuh"

static int ggml_cuda_fattn_vec_get_nthreads_host(const int cc) {
    return 128;
    GGML_UNUSED(cc);
}

static constexpr __device__ int ggml_cuda_fattn_vec_get_nthreads_device() {
    return 128;
}

// Currently llvm with the amdgcn target does not support unrolling loops
// that contain a break that can not be resolved at compile time.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif // __clang__
// Wave 10C (GGML_HIP_FA256_WAVE10C): v_dot2_f32_f16 without the side effects of ggml_cuda_mad. ggml_cuda_mad emits
// `asm volatile`, which LLVM treats as an unmodeled side effect, so no global load can be scheduled above an earlier
// dot: in flash_attn_ext_vec<256> every one of the 32 K and 32 V dwordx4 loads of an iteration was followed by
// s_waitcnt vmcnt(0) (one full L2/HBM round trip each). Same instruction, same operand order -> bit-identical sums.
static __device__ __forceinline__ void ggml_cuda_fattn_dot2_nv(float & acc, const half2 v, const half2 u) {
#if defined(GGML_USE_HIP) && defined(V_DOT2_F32_F16_AVAILABLE)
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(v), "v"(u));
#else
    ggml_cuda_mad(acc, v, u);
#endif // defined(GGML_USE_HIP) && defined(V_DOT2_F32_F16_AVAILABLE)
}

// Wave 10C prefetch batch sizes: K rows (of nthreads_KQ = 8) and V cells (of WARP_SIZE/V_cols_per_iter = 8) whose
// loads are in flight together. 4/4 keeps the kernel at <= 128 VGPRs (4 waves/SIMD, same max_blocks_per_sm and hence
// the same parallel_blocks / combine as the baseline kernel at every n_kv), 8/8 needs ~220 VGPRs (2 waves/SIMD).
#ifndef FATTN_VEC_W10C_K_ROWS
#define FATTN_VEC_W10C_K_ROWS 4
#endif
#ifndef FATTN_VEC_W10C_V_CELLS
#define FATTN_VEC_W10C_V_CELLS 4
#endif
// Keeps the next batch's loads below the current batch's math so that the VGPR budget above holds (the AMDGPU
// scheduler otherwise hoists every batch's loads to the top: 164 VGPRs at 4/4).
#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
#define FATTN_VEC_W10C_SCHED_FENCE() __builtin_amdgcn_sched_barrier(0)
#else
#define FATTN_VEC_W10C_SCHED_FENCE() do {} while (0)
#endif

template<int D, int ncols, ggml_type type_K, ggml_type type_V, bool use_logit_softcap, bool fuse_combine = false,
         bool dead_skip_d256 = false, bool mlp_d256 = false, bool sig_epi = false, bool inplace = false> // D == head size
__launch_bounds__(ggml_cuda_fattn_vec_get_nthreads_device(), 1)
static __global__ void flash_attn_ext_vec(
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
    ggml_cuda_pdl_lc();
#ifdef FLASH_ATTN_AVAILABLE
    const char * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char * GGML_CUDA_RESTRICT K        = K_ptr;
    const char * GGML_CUDA_RESTRICT V        = V_ptr;
    const char * GGML_CUDA_RESTRICT mask     = mask_ptr;
    // WAVE 26A: in the sig_epi variant (parallel_blocks == 1 only, host-guaranteed) the otherwise unused sinks /
    // dst_meta args carry the Q8_1 preq buffer and the gate base; real sinks are absent (host-checked).
    const char * GGML_CUDA_RESTRICT sinks    = sig_epi ? nullptr : sinks_ptr;
    const int  * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    const uint8_t * GGML_CUDA_RESTRICT KV_live = KV_live_ptr;
    float      * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    if constexpr (fuse_combine) {
        static_assert(D == 128 && ncols == 1, "fused combine requires D == 128 and ncols == 1");
    }
    if constexpr (fuse_combine || inplace) {
        const size_t nrows = size_t(ne01.z)*ne02*ne03;
        dst      = (float *) dst_meta_ptr;
        dst_meta = (float2 *) (dst + nrows*gridDim.y*D);
    }

    // Skip unused kernel variants for faster compilation:
    if (use_logit_softcap && !(D == 128 || D == 256)) {
        GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_live, dst, dst_meta, scale,
            max_bias, m0, m1, n_head_log2, logit_softcap,
            ne00, ne01, ne02, ne03,
                  nb01, nb02, nb03,
            ne10, ne11, ne12, ne13,
                  nb11, nb12, nb13,
                  nb21, nb22, nb23,
                  ne31, ne32, ne33,
                  nb31, nb32, nb33);
        NO_DEVICE_CODE;
        return;
    }

    //In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

#ifdef GGML_USE_HIP
#ifdef RDNA
    constexpr int nthreads_KQ_q = 2;
#else
    constexpr int nthreads_KQ_q = 4;
#endif // RDNA
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);
#else
    constexpr int nthreads_KQ_q = (D/4 < 32 ? D/4 : 32);
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);
#endif // GGML_USE_HIP

    constexpr int nthreads    = ggml_cuda_fattn_vec_get_nthreads_device();
    constexpr int nthreads_KQ = (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_BF16) ? 128 / cpy_nb : nthreads_KQ_q;
    constexpr int nthreads_V  = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 128 / cpy_nb : nthreads_V_q;

    static_assert(WARP_SIZE % nthreads_KQ == 0, "bad nthreads_K");
    static_assert(WARP_SIZE % nthreads_V  == 0, "bad nthreads_V");

    constexpr int V_rows_per_thread = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 2*cpy_ne : 4;
    constexpr int V_cols_per_iter   = WARP_SIZE / nthreads_V;

    constexpr vec_dot_KQ_t vec_dot_KQ = get_vec_dot_KQ<type_K, D, nthreads_KQ>();
    constexpr bool Q_q8_1 = type_K != GGML_TYPE_F16 && type_K != GGML_TYPE_BF16;
#ifdef V_DOT2_F32_F16_AVAILABLE
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, half,  V_rows_per_thread>();
#else
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, float, V_rows_per_thread>();
#endif // V_DOT2_F32_F16_AVAILABLE

    const int ic0 = blockIdx.x * ncols; // Index of the Q/QKV column to work on.

    const int sequence = blockIdx.z / ne02;
    const int head = blockIdx.z - sequence*ne02;
    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.
    // FA-INT64-OFFSET: 64-bit products of the int32 strides
    Q += nb03*sequence + int64_t(nb02)*head      + int64_t(nb01)*ic0;
    K += nb13*sequence + int64_t(nb12)*(head / gqa_ratio);
    V += nb23*sequence + int64_t(nb22)*(head / gqa_ratio);

    const half * maskh  = mask ? (const half  *) (mask + nb33*(sequence % ne33) + nb32*(head % ne32) + int64_t(nb31)*ic0) : nullptr;

    const float slope = get_alibi_slope(max_bias, head, n_head_log2, m0, m1);

    static_assert(D % (2*WARP_SIZE) == 0, "D not divisible by 2*WARP_SIZE == 64.");
    constexpr int nwarps = nthreads / WARP_SIZE;
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    __builtin_assume(tid < nthreads);

    constexpr int ne_KQ      = ncols*D;
    constexpr int ne_combine = nwarps*V_cols_per_iter*D;
#ifdef V_DOT2_F32_F16_AVAILABLE
    half2            VKQ[ncols][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
    __shared__ __align__(8) half KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];
#else
    float2           VKQ[ncols][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
    __shared__ __align__(8) float KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];
#endif // V_DOT2_F32_F16_AVAILABLE

    float KQ_max[ncols];
    float KQ_sum[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        KQ_max[j] = -FLT_MAX/2.0f;
        KQ_sum[j] = 0.0f;
    }

    // Convert Q to float2 (f16 K) or q8_1 (quantized K) and store in registers:
#ifdef V_DOT2_F32_F16_AVAILABLE
    half2  Q_reg[ncols][(D/2)/nthreads_KQ]; // Will be initialized completely.
#else
    __align__(16) float2 Q_reg[ncols][(D/2)/nthreads_KQ] = {{{0.0f, 0.0f}}}; // May be only partially initialized.
#endif // V_DOT2_F32_F16_AVAILABLE
    int    Q_i32[ncols][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];
    float2  Q_ds[ncols][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];

    ggml_cuda_pdl_sync();
    if constexpr (Q_q8_1) {
#pragma unroll
        for (int j0 = 0; j0 < ncols; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j0 + nwarps > ncols && j >= ncols) {
                break;
            }

            // Reuse KQ as temporary storage for converting Q to q8_1:
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));

            // Set memory to zero if out of bounds:
            if (ncols > 1 && ic0 + j >= int(ne01.z)) {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += WARP_SIZE) {
                    const int i = i0 + threadIdx.x;

                    if (i0 + WARP_SIZE <= int(D/sizeof(int)) || i < int(D/sizeof(int))) {
                        tmp_q_i32[i] = 0;
                    }
                }
                if (threadIdx.x < D/QK8_1) {
                    tmp_q_ds[threadIdx.x] = make_float2(0.0f, 0.0f);
                }
            } else {
                const float * Q_f = (const float *) (Q + j*nb01);
                constexpr int nthreads_quantize = D/sizeof(int) < WARP_SIZE ? D/sizeof(int) : WARP_SIZE;
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                    quantize_q8_1_to_shared<float2, nthreads_quantize>
                        (Q_f + i0*sizeof(int), scale, tmp_q_i32 + i0, tmp_q_ds + i0/QI8_1);
                }
            }
        }

        __syncthreads();

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));

#pragma unroll
            for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_KQ) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ);

                Q_i32[j][i0/nthreads_KQ] = tmp_q_i32[i];
                Q_ds[j][i0/nthreads_KQ]  = tmp_q_ds[i/QI8_1];
            }
        }

        __syncthreads();
    } else {
#ifdef V_DOT2_F32_F16_AVAILABLE
        const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float2 * Q_j = (const float2 *) (Q + j*nb01);
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;

                __align__(16) float2 tmp[cpy_ne] = {{0.0f, 0.0f}};
                if (ncols == 1 || ic0 + j < int(ne01.z)) {
                    ggml_cuda_memcpy_1<cpy_nb>(tmp,            &Q_j[i]);
                    ggml_cuda_memcpy_1<cpy_nb>(tmp + cpy_ne/2, &Q_j[i + cpy_ne/2]);
                }
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne; ++i1) {
                    Q_reg[j][i0/nthreads_KQ + i1] = make_half2(tmp[i1].x, tmp[i1].y);
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                Q_reg[j][k] *= scale_h2;
            }
        }
#else
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float2 * Q_j = (const float2 *) (Q + j*nb01);
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;
                if (ncols == 1 || ic0 + j < int(ne01.z)) {
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ],            &Q_j[i]);
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ + cpy_ne/2], &Q_j[i + cpy_ne/2]);
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                Q_reg[j][k].x *= scale;
                Q_reg[j][k].y *= scale;
            }
        }
#endif // V_DOT2_F32_F16_AVAILABLE
    }

    const int k_VKQ_max = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
    const uint8_t * KV_live_row = KV_live ? KV_live + int64_t(sequence*gridDim.x + blockIdx.x)*(ne11/FATTN_KQ_STRIDE) : nullptr;
    K     += blockIdx.y*nthreads * nb11;
    V     += blockIdx.y*nthreads * nb21;
    maskh += blockIdx.y*nthreads;
    for (int k_VKQ_0 = blockIdx.y*nthreads; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nthreads,
             // Increment pointers after each loop:
             K += gridDim.y*nthreads*nb11, V += gridDim.y*nthreads*nb21, maskh += gridDim.y*nthreads) {

        // Skip KV chunks that are fully masked for all Q columns of this block (e.g. other sequences in a unified KV cache):
        if (KV_live_row && flash_attn_kv_chunk_is_dead<nthreads>(KV_live_row, k_VKQ_0)) {
            continue;
        }

        // WAVE 17B: Per-warp inline -INF mask skip for ncols==1, D<=128 (covers per-head masks like Inkling-2
        // where mask->ne[2] > 1 bypasses KV_max/KV_live, plus SWA/padded KV tails). Zero __syncthreads() in loop.
        [[maybe_unused]] uint32_t warp_live_bits = 0xFFFFFFFFu;
        [[maybe_unused]] bool     wave_all_live  = true;
        if constexpr (ncols == 1 && D <= 128) {
            if (mask) {
                const uint16_t m_bits = __half_as_ushort(maskh[threadIdx.y*WARP_SIZE + threadIdx.x]);
#if defined(GGML_USE_HIP) && defined(CDNA2)
                const uint64_t live_mask64 = __ballot(m_bits != 0xFC00u);
                if (live_mask64 == 0ULL) {
                    continue;
                }
                wave_all_live  = (live_mask64 == ~0ULL);
                warp_live_bits = (threadIdx.y & 1) ? static_cast<uint32_t>(live_mask64 >> 32)
                                                   : static_cast<uint32_t>(live_mask64);
                if (warp_live_bits == 0u) {
                    continue;
                }
#else
                if (!warp_reduce_any<WARP_SIZE>(m_bits != 0xFC00u)) {
                    continue;
                }
#endif
            }
        }

        // Wave 6C (GGML_HIP_Q4_WAVE6C): per-warp skip of fully -INF KV chunks for D == 256 decode. The D <= 128 skip
        // above does not cover D = 256 (Qwen4 full attention), so at short context a single-token FA walked the whole
        // 256-padded KV (2 serial 128-cell iterations per block, 16 blocks on 104 CUs) although only n_past cells are
        // live. Each warp only reads/writes its own KQ slice in this loop (no block barrier), so a warp-uniform
        // continue is exact: the skipped cells would contribute exp(-inf) = 0 and leave KQ_max/KQ_sum/VKQ unchanged.
        if constexpr ((dead_skip_d256 || mlp_d256) && ncols == 1 && D == 256) {
            if (mask) {
                const uint16_t m_bits = __half_as_ushort(maskh[threadIdx.y*WARP_SIZE + threadIdx.x]);
                if (!warp_reduce_any<WARP_SIZE>(m_bits != 0xFC00u)) {
                    continue;
                }
            }
        }

        // Calculate KQ tile and keep track of new maximum KQ values:
        float KQ_reg[ncols]; // KQ in registers.

        float KQ_max_new[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            KQ_max_new[j] = KQ_max[j];
        }

#if defined(GGML_USE_HIP) && defined(V_DOT2_F32_F16_AVAILABLE)
        // Wave 10C: issue all K (8 rows x 4 dwordx4) and mask loads of this 128-cell chunk before the first dot, then
        // reduce exactly as below (same per-row dot order, same reductions, same mask add -> bit-identical KQ).
        if constexpr (mlp_d256) {
            static_assert(ncols == 1 && D == 256 && type_K == GGML_TYPE_F16 && nthreads_KQ < WARP_SIZE, "bad Wave 10C config");
            constexpr int ne_K_thread = (D/2)/nthreads_KQ; // half2 per thread per K row
#pragma unroll
            for (int i_KQ_b = 0; i_KQ_b < nthreads_KQ; i_KQ_b += FATTN_VEC_W10C_K_ROWS) {
                __align__(16) half2 K_pf[FATTN_VEC_W10C_K_ROWS][ne_K_thread];
                half                mask_pf[FATTN_VEC_W10C_K_ROWS];
#pragma unroll
                for (int i_KQ_1 = 0; i_KQ_1 < FATTN_VEC_W10C_K_ROWS; ++i_KQ_1) {
                    const int i_KQ = threadIdx.y*WARP_SIZE + (threadIdx.x & ~(nthreads_KQ-1)) + i_KQ_b + i_KQ_1;
                    const half2 * K_h2 = (const half2 *) (K + i_KQ*nb11);
#pragma unroll
                    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads_KQ*cpy_ne) {
                        ggml_cuda_memcpy_1<cpy_nb>(&K_pf[i_KQ_1][k_KQ_0/nthreads_KQ], K_h2 + k_KQ_0 + (threadIdx.x % nthreads_KQ)*cpy_ne);
                    }
                    mask_pf[i_KQ_1] = mask ? maskh[i_KQ] : __float2half(0.0f);
                }
#pragma unroll
                for (int i_KQ_1 = 0; i_KQ_1 < FATTN_VEC_W10C_K_ROWS; ++i_KQ_1) {
                    float sum = 0.0f;
#pragma unroll
                    for (int k = 0; k < ne_K_thread; ++k) {
                        ggml_cuda_fattn_dot2_nv(sum, K_pf[i_KQ_1][k], Q_reg[0][k]);
                    }
                    sum = warp_reduce_sum<nthreads_KQ>(sum);

                    if (use_logit_softcap) {
                        sum = logit_softcap*tanhf(sum);
                    }

                    if (mask) {
                        sum += slope*__half2float(mask_pf[i_KQ_1]);
                    }

                    KQ_max_new[0] = fmaxf(KQ_max_new[0], sum + FATTN_KQ_MAX_OFFSET);

                    if (threadIdx.x % nthreads_KQ == uint32_t(i_KQ_b + i_KQ_1)) {
                        KQ_reg[0] = sum;
                    }
                }
                FATTN_VEC_W10C_SCHED_FENCE();
            }
        } else
#endif // defined(GGML_USE_HIP) && defined(V_DOT2_F32_F16_AVAILABLE)
        {
#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
            const int i_KQ = threadIdx.y*WARP_SIZE + (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1))) + i_KQ_0;

#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                float sum = vec_dot_KQ(K + i_KQ*nb11, Q_reg[j], Q_i32[j], Q_ds[j]);
                sum = warp_reduce_sum<nthreads_KQ>(sum);

                if (use_logit_softcap) {
                    sum = logit_softcap*tanhf(sum);
                }

                if (mask && (ncols == 1 || ic0 + j < int(ne01.z))) {
                    sum += slope*__half2float(maskh[j*ne11 + i_KQ]);
                }

                KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);

                if ((nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ) == uint32_t(i_KQ_0)) {
                    KQ_reg[j] = sum;
                }
            }
        }
        }

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int offset = nthreads_KQ; offset < WARP_SIZE; offset <<= 1) {
                KQ_max_new[j] = fmaxf(KQ_max_new[j], __shfl_xor_sync(0xFFFFFFFF, KQ_max_new[j], offset, WARP_SIZE));
            }
            const float KQ_max_scale = expf(KQ_max[j] - KQ_max_new[j]);
            KQ_max[j] = KQ_max_new[j];

            KQ_reg[j] = expf(KQ_reg[j] - KQ_max[j]);
            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + KQ_reg[j];
            KQ[j*nthreads + tid] = KQ_reg[j];

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }

#ifndef GGML_USE_HIP
        __syncwarp();
#endif // GGML_USE_HIP

#if defined(GGML_USE_HIP) && defined(CDNA2)
        if constexpr (ncols == 1 && D <= 128 && V_cols_per_iter == 1) {
            if (mask && !wave_all_live) {
                uint32_t live_it = warp_live_bits;
                while (live_it != 0u) {
                    const int k0 = __ffs(live_it) - 1;
                    live_it &= live_it - 1u;
                    const int k = threadIdx.y*WARP_SIZE + k0;
#ifdef V_DOT2_F32_F16_AVAILABLE
                    const half2 KQ_k0 = __half2half2(KQ[k]);
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                        half2 tmp[V_rows_per_thread/2];
                        if constexpr (type_V == GGML_TYPE_BF16) {
                            float2 tmp_f[V_rows_per_thread/2];
                            dequantize_V(V + k*nb21, tmp_f, 2*i_VKQ_0 + threadIdx.x*V_rows_per_thread);
#pragma unroll
                            for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                                tmp[i_VKQ_1] = __float22half2_rn(tmp_f[i_VKQ_1]);
                            }
                        } else {
                            dequantize_V(V + k*nb21, tmp, 2*i_VKQ_0 + threadIdx.x*V_rows_per_thread);
                        }
#pragma unroll
                        for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                            VKQ[0][i_VKQ_0/nthreads_V + i_VKQ_1] += tmp[i_VKQ_1]*KQ_k0;
                        }
                    }
#else
                    const float KQ_k0 = KQ[k];
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                        float2 tmp[V_rows_per_thread/2];
                        dequantize_V(V + k*nb21, tmp, 2*i_VKQ_0 + threadIdx.x*V_rows_per_thread);
#pragma unroll
                        for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                            VKQ[0][i_VKQ_0/nthreads_V + i_VKQ_1].x += tmp[i_VKQ_1].x*KQ_k0;
                            VKQ[0][i_VKQ_0/nthreads_V + i_VKQ_1].y += tmp[i_VKQ_1].y*KQ_k0;
                        }
                    }
#endif // V_DOT2_F32_F16_AVAILABLE
                }
                continue;
            }
        }
#endif // defined(GGML_USE_HIP) && defined(CDNA2)

#if defined(GGML_USE_HIP) && defined(V_DOT2_F32_F16_AVAILABLE)
        // Wave 10C: issue all V loads (8 cells x 4 dwordx4 per thread) before the first FMA, then accumulate in the
        // original (k0, i_VKQ_0, i_VKQ_1) order -> bit-identical VKQ.
        if constexpr (mlp_d256) {
            static_assert(type_V == GGML_TYPE_F16 && nthreads_V < WARP_SIZE, "bad Wave 10C config");
            constexpr int ne_V_thread = (D/2)/nthreads_V; // half2 per thread per V row
#pragma unroll
            for (int k_b = 0; k_b < WARP_SIZE; k_b += FATTN_VEC_W10C_V_CELLS*V_cols_per_iter) {
                __align__(16) half2 V_pf[FATTN_VEC_W10C_V_CELLS][ne_V_thread];
                half2 KQ_k_pf[FATTN_VEC_W10C_V_CELLS];
#pragma unroll
                for (int k_1 = 0; k_1 < FATTN_VEC_W10C_V_CELLS; ++k_1) {
                    const int k = threadIdx.y*WARP_SIZE + k_b + k_1*V_cols_per_iter + threadIdx.x / nthreads_V;
                    KQ_k_pf[k_1] = __half2half2(KQ[k]);
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                        dequantize_V(V + k*nb21, &V_pf[k_1][i_VKQ_0/nthreads_V],
                            2*i_VKQ_0 + (threadIdx.x % nthreads_V)*V_rows_per_thread);
                    }
                }
#pragma unroll
                for (int k_1 = 0; k_1 < FATTN_VEC_W10C_V_CELLS; ++k_1) {
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
#pragma unroll
                        for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                            VKQ[0][i_VKQ_0/nthreads_V + i_VKQ_1] += V_pf[k_1][i_VKQ_0/nthreads_V + i_VKQ_1]*KQ_k_pf[k_1];
                        }
                    }
                }
                FATTN_VEC_W10C_SCHED_FENCE();
            }
            continue;
        }
#endif // defined(GGML_USE_HIP) && defined(V_DOT2_F32_F16_AVAILABLE)

#pragma unroll
        for (int k0 = 0; k0 < WARP_SIZE; k0 += V_cols_per_iter) {
            const int k = threadIdx.y*WARP_SIZE + k0 + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V);

#ifdef V_DOT2_F32_F16_AVAILABLE
            half2 KQ_k[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                KQ_k[j] = __half2half2(KQ[j*nthreads + k]);
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                half2 tmp[V_rows_per_thread/2];
                if constexpr (type_V == GGML_TYPE_BF16) {
                    float2 tmp_f[V_rows_per_thread/2];
                    dequantize_V(V + k*nb21, tmp_f,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                    for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                        tmp[i_VKQ_1] = __float22half2_rn(tmp_f[i_VKQ_1]);
                    }
                } else {
                    dequantize_V(V + k*nb21, tmp,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
                }
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1] += tmp[i_VKQ_1]*KQ_k[j];
                    }
                }
            }
#else
            float KQ_k[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                KQ_k[j] = KQ[j*nthreads + k];
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                float2 tmp[V_rows_per_thread/2];
                dequantize_V(V + k*nb21, tmp,
                    2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].x += tmp[i_VKQ_1].x*KQ_k[j];
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].y += tmp[i_VKQ_1].y*KQ_k[j];
                    }
                }
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }

#ifndef GGML_USE_HIP
        __syncwarp(); // Needed for KQ synchronization (WAR on KQ before the next iteration writes it).
#endif // GGML_USE_HIP
    }

    if (sinks && blockIdx.y == 0) {
        const float sink = ((const float *) sinks)[head];

#pragma unroll
        for (int j0 = 0; j0 < ncols; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j0 + nwarps > ncols && j >= ncols) {
                break;
            }

            const float kqmax_new_j = fmaxf(sink, KQ_max[j]);
            const float KQ_max_scale = expf(KQ_max[j] - kqmax_new_j);
            KQ_max[j] = kqmax_new_j;

            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + (threadIdx.x == 0 ? expf(sink - KQ_max[j]) : 0.0f);

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    __shared__ float KQ_max_shared[ncols][WARP_SIZE];
    __shared__ float KQ_sum_shared[ncols][WARP_SIZE];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (threadIdx.y == 0) {
            KQ_max_shared[j][threadIdx.x] = -FLT_MAX/2.0f;
            KQ_sum_shared[j][threadIdx.x] = 0.0f;
        }
    }

    __syncthreads();

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (threadIdx.x == 0) {
            KQ_max_shared[j][threadIdx.y] = KQ_max[j];
        }
    }
    __syncthreads();

#pragma unroll
    for (int j_VKQ = 0; j_VKQ < ncols; ++j_VKQ) {
        if (ncols > 1 && ic0 + j_VKQ >= int(ne01.z)) {
            break;
        }

        float kqmax_new = KQ_max_shared[j_VKQ][threadIdx.x];
        kqmax_new = warp_reduce_max(kqmax_new);
        const float kqmax_scale = expf(KQ_max[j_VKQ] - kqmax_new);
        KQ_max[j_VKQ] = kqmax_new;

#ifdef V_DOT2_F32_F16_AVAILABLE
        half2 * VKQ_tmp = (half2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
            + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);

        const half2 kqmax_scale_h2 = make_half2(kqmax_scale, kqmax_scale);
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V] *= kqmax_scale_h2;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread*sizeof(half)>(VKQ_tmp + i_VKQ, &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
        }
#else
        float2 * VKQ_tmp = (float2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
            + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);

#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].x *= kqmax_scale;
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].y *= kqmax_scale;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ,                       &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
            ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ + V_rows_per_thread/4, &VKQ[j_VKQ][i_VKQ_0/nthreads_V + V_rows_per_thread/4]);
        }
#endif // V_DOT2_F32_F16_AVAILABLE

        KQ_sum[j_VKQ] *= kqmax_scale;
        KQ_sum[j_VKQ] = warp_reduce_sum<WARP_SIZE, true>(KQ_sum[j_VKQ]);
        if (threadIdx.x == 0) {
            KQ_sum_shared[j_VKQ][threadIdx.y] = KQ_sum[j_VKQ];
        }

        __syncthreads();

        if (nthreads <= D || tid < D) {
            KQ_sum[j_VKQ] = KQ_sum_shared[j_VKQ][threadIdx.x];
            KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);

#pragma unroll
            for (int i0 = 0; i0 < D; i0 += nthreads) {
                float dst_val = 0;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
#pragma unroll
                    for (int v = 0; v < V_cols_per_iter; ++v) {
                        dst_val += float(KQ[w*V_cols_per_iter*D + v*D + i0 + tid]);
                    }
                }
                if constexpr (!sig_epi) {
                    if (gridDim.y == 1) {
                        dst_val = fattn_div_rowsum(dst_val, KQ_sum[j_VKQ]);
                    }
                    dst[(((sequence*int(ne01.z) + ic0 + j_VKQ)*ne02 + head)*gridDim.y + blockIdx.y)*D + i0 + tid] = dst_val;
                } else {
                    // WAVE 26A: parallel_blocks == 1 epilogue, dst = MUL output. Same expression/order as 24B-2 and
                    // the 21C combine epilogue -> bit-identical. Gate rows are 2*D floats apart (host-checked).
                    static_assert(D == 256 && ncols == 1, "sig_epi: D == 256, ncols == 1 only");
                    const int   row  = (sequence*int(ne01.z) + ic0 + j_VKQ)*ne02 + head;
                    const float attn = fattn_div_rowsum(dst_val, KQ_sum[j_VKQ]);
                    const float g    = ((const float *) dst_meta_ptr)[(int64_t) row*(2*D) + i0 + tid];
                    const float out  = (1.0f / (1.0f + expf(-g))) * attn;
                    dst[(int64_t) row*D + i0 + tid] = out;
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
                    if (sinks_ptr != nullptr) { // uniform; all nthreads (<= D) lanes active, 32-lane aligned blocks
                        int32_t * aq = (int32_t *) sinks_ptr;
                        float   * ad = (float *) ((char *) aq + (size_t) D*ne02*int(ne01.z)*ne03);
                        q8_preq_emit_32lane(out, row*(D/32) + ((i0 + tid) >> 5), tid, aq, ad);
                    }
#endif
                }
            }
        }

        if (j_VKQ < ncols-1) {
            __syncthreads();
        }

    }

    if (gridDim.y != 1 && tid < ncols && (ncols == 1 || ic0 + tid < int(ne01.z))) {
        dst_meta[((sequence*int(ne01.z) + ic0 + tid)*ne02 + head)*gridDim.y + blockIdx.y] = make_float2(KQ_max[tid], KQ_sum[tid]);
    }

    if constexpr (fuse_combine) {
        const int j_dst_unrolled = (sequence*int(ne01.z) + ic0)*ne02 + head;
        const size_t nrows = size_t(ne01.z)*ne02*ne03;
        unsigned int * completion = (unsigned int *) (dst_meta + nrows*gridDim.y);

        __threadfence();
        __syncthreads();

        __shared__ bool is_last;
        if (tid == 0) {
            is_last = atomicAdd(completion + j_dst_unrolled, 1u) == gridDim.y - 1;
        }
        __syncthreads();

        if (!is_last) {
            return;
        }

        float2 * meta = (float2 *) KQ;
        for (int i = tid; i < int(gridDim.y); i += nthreads) {
            meta[i] = dst_meta[j_dst_unrolled*gridDim.y + i];
        }
        __syncthreads();

        const float * VKQ_parts = dst + j_dst_unrolled*gridDim.y*D;
        for (int i = tid; i < D; i += nthreads) {
            float kqmax = meta[0].x;
            for (int l = 1; l < int(gridDim.y); ++l) {
                kqmax = max(kqmax, meta[l].x);
            }

            float VKQ_numerator   = 0.0f;
            float VKQ_denominator = 0.0f;
            for (int l = 0; l < int(gridDim.y); ++l) {
                const float KQ_max_scale = fattn_combine_scale(meta[l].x, kqmax);

                VKQ_numerator   += KQ_max_scale*VKQ_parts[l*D + i];
                VKQ_denominator += KQ_max_scale*meta[l].y;
            }

            dst_ptr[j_dst_unrolled*D + i] = fattn_div_rowsum(VKQ_numerator, VKQ_denominator);
        }

        __syncthreads();
        if (tid == 0) {
            atomicExch(completion + j_dst_unrolled, 0u);
        }
    }
#ifdef GGML_USE_HIP
    if constexpr (inplace) {
        unsigned int * counters = (unsigned int *) (dst_meta + size_t(ne01.z)*ne02*ne03*gridDim.y);
        for (int j = 0; j < ncols && ic0 + j < int(ne01.z); ++j) {
            ggml_hip_wavefit_combine<D>(dst, dst_meta, counters, dst_ptr, (sequence*int(ne01.z) + ic0 + j)*ne02 + head);
        }
    }
#endif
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
#endif // FLASH_ATTN_AVAILABLE
}

#if defined(GGML_USE_HIP)
// Wave 11A (GGML_HIP_FA256_GQA): GQA-grouped D = 256 F16 decode on top of Wave 10C. One CTA handles G query heads
// that share one KV head (launch_fattn<256, 1, G>: blockIdx.z = sequence*(ne02/G) + head_group), so every K/V byte
// of a 128-cell chunk is loaded ONCE per CTA instead of once per query head (G x fewer VMEM loads / L2->CU bytes /
// HBM bytes for K and V). Per query head the arithmetic is the Wave 10C single-head kernel verbatim: same thread ->
// (row, dim) mapping, same v_dot2_f32_f16 order, same warp_reduce_sum<8>, same expf/KQ_sum/VKQ half2 update order,
// same block combine -> bit-identical (KQ_max, KQ_sum, VKQ) per (head, blockIdx.y) for the same parallel_blocks.
// Register budget: the G scaled Q vectors live in LDS (bit-identical half2 values, 16 B ds_read broadcast, 8 unique
// addresses per wave) so that only VKQ (16 VGPR/head) and 4 scalars/head scale with G.
// K rows / V cells per prefetch batch. G = 4 uses 2 K rows (VKQ = 64 VGPR): 232/243 VGPR, 0 spills, 2 waves/SIMD on
// gfx90a; 4 K rows push the softcap variant to 256 VGPR + AGPR spills. G = 8 (VKQ = 128 VGPR) always spills -> not built.
#ifndef FATTN_VEC_W11A_K_ROWS
#define FATTN_VEC_W11A_K_ROWS 4
#endif
#ifndef FATTN_VEC_W11A_K_ROWS_G4
#define FATTN_VEC_W11A_K_ROWS_G4 2
#endif
#ifndef FATTN_VEC_W11A_V_CELLS
#define FATTN_VEC_W11A_V_CELLS 4
#endif
// Wave 23B: Q8_0 K/V variant (type_KV = GGML_TYPE_Q8_0) of the same grouped kernel. Per query head the arithmetic is
// the generic flash_attn_ext_vec<256, 1, Q8_0, Q8_0> (Wave 6C dead-skip) kernel verbatim: Q quantized to q8_1 with
// quantize_q8_1_to_shared, nthreads_KQ = 4 lanes per K row, vec_dot_q8_0_q8_1_impl<float, 1> per int in the same
// k_KQ_0 order, warp_reduce_sum<4>, nthreads_V = 32 / 4 V rows per thread dequantize_V_q8_0<half, 4> in the same
// (k, i_VKQ_0, i_VKQ_1) order -> bit-identical (KQ_max, KQ_sum, VKQ) per (head, blockIdx.y) at equal parallel_blocks.
// gfx90a (-Rpass-analysis=kernel-resource-usage): K_ROWS=2/V_CELLS=4 -> G4 232 VGPR (softcap 234), G2 201, 0 AGPR,
// 0 spills, 2 waves/SIMD; K_ROWS=4 -> 256 VGPR + 74 AGPR, 1 wave/SIMD; K_ROWS=1 -> G4 200 VGPR (fewer loads in flight).
#ifndef FATTN_VEC_W23B_Q8_K_ROWS
#define FATTN_VEC_W23B_Q8_K_ROWS 2
#endif
#ifndef FATTN_VEC_W23B_Q8_V_CELLS
#define FATTN_VEC_W23B_Q8_V_CELLS 4
#endif

template<int G, bool use_logit_softcap, ggml_type type_KV = GGML_TYPE_F16, bool inplace = false>
__launch_bounds__(ggml_cuda_fattn_vec_get_nthreads_device(), 1)
static __global__ void flash_attn_ext_vec_gqa_d256(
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
    ggml_cuda_pdl_lc();
#if defined(FLASH_ATTN_AVAILABLE) && defined(V_DOT2_F32_F16_AVAILABLE)
    const char * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char * GGML_CUDA_RESTRICT K        = K_ptr;
    const char * GGML_CUDA_RESTRICT V        = V_ptr;
    const char * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const char * GGML_CUDA_RESTRICT sinks    = sinks_ptr;
    const int  * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    const uint8_t * GGML_CUDA_RESTRICT KV_live = KV_live_ptr;
    float      * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    constexpr int D        = 256;
    if constexpr (inplace) {
        dst      = (float *) dst_meta_ptr;
        dst_meta = (float2 *) (dst + size_t(ne01.z)*ne02*ne03*gridDim.y*D);
    }

    constexpr int cpy_nb   = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne   = cpy_nb / 4;
    constexpr int nthreads = ggml_cuda_fattn_vec_get_nthreads_device();
    constexpr int nwarps   = nthreads / WARP_SIZE;
    constexpr bool is_q8 = type_KV == GGML_TYPE_Q8_0;
    static_assert(type_KV == GGML_TYPE_F16 || type_KV == GGML_TYPE_Q8_0, "bad Wave 11A/23B type");
    // Q8_0 lane geometry = generic kernel on HIP non-RDNA: nthreads_KQ_q = 4, nthreads_V_q = min(D/4, 32) = 32.
    constexpr int nthreads_KQ = is_q8 ? 4  : 128 / cpy_nb;
    constexpr int nthreads_V  = is_q8 ? 32 : 128 / cpy_nb;
    constexpr int V_rows_per_thread = is_q8 ? 4 : 2*cpy_ne;
    constexpr int V_cols_per_iter   = WARP_SIZE / nthreads_V;
    constexpr int ne_K_thread = is_q8 ? D/(int(sizeof(int))*nthreads_KQ) // q8 ints per thread per K row
                                      : (D/2)/nthreads_KQ;                // half2 per thread per K row
    constexpr int ne_V_thread = (D/2)/nthreads_V;  // half2 per thread per V row
    constexpr int K_ROWS  = is_q8 ? FATTN_VEC_W23B_Q8_K_ROWS : (G >= 4 ? FATTN_VEC_W11A_K_ROWS_G4 : FATTN_VEC_W11A_K_ROWS);
    constexpr int V_CELLS = is_q8 ? FATTN_VEC_W23B_Q8_V_CELLS : FATTN_VEC_W11A_V_CELLS;
    // Q8_0: nthreads_V == WARP_SIZE (32) -> V_cols_per_iter == 1, exactly as in the generic kernel.
    static_assert((G == 2 || G == 4) && nthreads_KQ < WARP_SIZE && nthreads_V <= WARP_SIZE, "bad Wave 11A config");
    static_assert(nthreads_KQ % K_ROWS == 0 && WARP_SIZE % (V_CELLS*V_cols_per_iter) == 0, "bad W11A batch");
    static_assert(!is_q8 || (QI8_0 % nthreads_KQ == 0 && QI8_1 == QI8_0 && ne_K_thread*nthreads_KQ == D/4), "bad W23B");
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_KV, half, V_rows_per_thread>();
    // Q8_0: q8_1 Q per head, lane-major ([g][lane % nthreads_KQ][ne_K_thread] ints -> 16 B ds_reads) + one d per
    // 32-element block ([g][D/QK8_1] floats, only .x of the q8_1 ds is used by vec_dot_q8_0_q8_1_impl).
    constexpr int ne_Qd = D/QK8_1;

    const int ic0       = blockIdx.x; // ncols1 == 1
    const int ngroups   = ne02 / G;
    const int sequence  = blockIdx.z / ngroups;
    const int head0     = (blockIdx.z - sequence*ngroups)*G;
    const int gqa_ratio = ne02 / ne12;  // host guarantees gqa_ratio % G == 0 -> all G heads share head0/gqa_ratio
    Q += nb03*sequence + int64_t(nb02)*head0 + int64_t(nb01)*ic0;
    K += nb13*sequence + int64_t(nb12)*(head0 / gqa_ratio);
    V += nb23*sequence + int64_t(nb22)*(head0 / gqa_ratio);

    // Host guarantees mask->ne[2] == 1 (no per-head mask) and max_bias == 0 (slope == 1.0f for every head): all G
    // heads share one mask row, one slope and therefore one Wave 6C dead-chunk decision. Per-head masks / ALiBi fall
    // back to the single-head kernel (keeps the SGPR budget: no per-head mask pointers / slopes / live bits).
    const half * maskh0 = mask ? (const half *) (mask + nb33*(sequence % ne33) + int64_t(nb31)*ic0) : nullptr;
    const float slope   = get_alibi_slope(max_bias, head0, n_head_log2, m0, m1);

    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    __builtin_assume(tid < nthreads);

    // LDS: [G*nthreads] softmax weights | [G*D] scaled Q (half); aliased by the [nwarps*V_cols_per_iter*D] combine.
    constexpr int ne_KQ      = G*nthreads;
    constexpr int ne_Q       = is_q8 ? 0 : G*D;
    constexpr int ne_combine = nwarps*V_cols_per_iter*D;
    __shared__ __align__(16) half KQ[ne_KQ + ne_Q > ne_combine ? ne_KQ + ne_Q : ne_combine];
    half2 * Q_sh = (half2 *) (KQ + ne_KQ);
    // Q8_0 only (size 1 for F16): final lane-major q8_1 Q + per-block d, and the quantizer's natural-order scratch.
    __shared__ __align__(16) int   Q8_sh [is_q8 ? G*nthreads_KQ*ne_K_thread : 1];
    __shared__ __align__(16) float Q8d_sh[is_q8 ? G*ne_Qd : 1];
    __shared__ __align__(16) int   Q8_tmp[is_q8 ? G*(D/int(sizeof(int)) + 2*ne_Qd) : 1];

    half2 VKQ[G][ne_V_thread] = {{{0.0f, 0.0f}}};
    float KQ_max[G];
    float KQ_sum[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        KQ_max[g] = -FLT_MAX/2.0f;
        KQ_sum[g] = 0.0f;
    }

    ggml_cuda_pdl_sync();
    if constexpr (is_q8) {
        // Same quantizer call as the generic kernel (one warp per head, ni = min(D/4, WARP_SIZE) lanes) -> identical
        // q8_1 values; then transpose to lane-major so the K loop reads its ne_K_thread ints with 16 B ds_reads.
        constexpr int nthreads_quantize = D/int(sizeof(int)) < WARP_SIZE ? D/int(sizeof(int)) : WARP_SIZE;
#pragma unroll
        for (int g0 = 0; g0 < G; g0 += nwarps) {
            const int g = g0 + threadIdx.y;
            if (g0 + nwarps > G && g >= G) {
                break;
            }
            int    * tmp_q_i32 = Q8_tmp + g*(D/int(sizeof(int)) + 2*ne_Qd);
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/int(sizeof(int)));
            const float * Q_f = (const float *) (Q + int64_t(nb02)*g);
#pragma unroll
            for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                quantize_q8_1_to_shared<float2, nthreads_quantize>
                    (Q_f + i0*sizeof(int), scale, tmp_q_i32 + i0, tmp_q_ds + i0/QI8_1);
            }
        }
        __syncthreads();
        // Generic mapping: lane l (l = lane % nthreads_KQ) uses Q_i32[m] = q[m*nthreads_KQ + l], Q_d = ds[that/QI8_1].x
#pragma unroll
        for (int idx0 = 0; idx0 < G*(D/int(sizeof(int))); idx0 += nthreads) {
            const int idx = idx0 + tid;
            const int g   = idx / (D/int(sizeof(int)));
            const int i   = idx % (D/int(sizeof(int)));       // natural int index = m*nthreads_KQ + l
            const int l   = i % nthreads_KQ;
            const int m   = i / nthreads_KQ;
            Q8_sh[(g*nthreads_KQ + l)*ne_K_thread + m] = Q8_tmp[g*(D/int(sizeof(int)) + 2*ne_Qd) + i];
        }
        if (tid < G*ne_Qd) {
            const int g = tid / ne_Qd;
            const int b = tid % ne_Qd;
            Q8d_sh[tid] = ((const float2 *) (Q8_tmp + g*(D/int(sizeof(int)) + 2*ne_Qd) + D/int(sizeof(int))))[b].x;
        }
    } else {
        // Same conversion as the single-head kernel: make_half2(q.x, q.y) * half2(scale) -> identical half2 Q values.
        const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
        for (int idx0 = 0; idx0 < G*(D/2); idx0 += nthreads) {
            const int idx = idx0 + tid;
            const int g   = idx / (D/2);
            const int i   = idx % (D/2);
            const float2 q = ((const float2 *) (Q + int64_t(nb02)*g))[i];
            Q_sh[idx] = make_half2(q.x, q.y) * scale_h2;
        }
    }
    __syncthreads();

    const int k_VKQ_max = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
    const uint8_t * KV_live_row = KV_live ? KV_live + int64_t(sequence*gridDim.x + blockIdx.x)*(ne11/FATTN_KQ_STRIDE) : nullptr;
    K += blockIdx.y*nthreads * nb11;
    V += blockIdx.y*nthreads * nb21;
    for (int k_VKQ_0 = blockIdx.y*nthreads; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nthreads,
             K += gridDim.y*nthreads*nb11, V += gridDim.y*nthreads*nb21) {

        if (KV_live_row && flash_attn_kv_chunk_is_dead<nthreads>(KV_live_row, k_VKQ_0)) {
            continue;
        }

        // Wave 6C per-warp dead-chunk skip (shared mask row -> same warp-uniform decision for all G heads, exactly
        // like the single-head kernel's `continue`: no KQ_max/KQ_sum/VKQ update for any head).
        if (mask) {
            const uint16_t m_bits = __half_as_ushort(maskh0[k_VKQ_0 + threadIdx.y*WARP_SIZE + threadIdx.x]);
            if (!warp_reduce_any<WARP_SIZE>(m_bits != 0xFC00u)) {
                continue;
            }
        }

        float KQ_reg[G];
        float KQ_max_new[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            KQ_reg[g]     = 0.0f;
            KQ_max_new[g] = KQ_max[g];
        }

        // K: each K row batch is loaded once and dotted with all G Q vectors (Wave 10C order per head).
        if constexpr (is_q8) {
#pragma unroll
        for (int i_KQ_b = 0; i_KQ_b < nthreads_KQ; i_KQ_b += K_ROWS) {
            int  K_pf[K_ROWS][ne_K_thread];
            half Kd_pf[K_ROWS][ne_Qd];
            half mask_pf[K_ROWS];
            const int l = threadIdx.x % nthreads_KQ;
#pragma unroll
            for (int i_KQ_1 = 0; i_KQ_1 < K_ROWS; ++i_KQ_1) {
                const int i_KQ = threadIdx.y*WARP_SIZE + (threadIdx.x & ~(nthreads_KQ-1)) + i_KQ_b + i_KQ_1;
                const block_q8_0 * K_q8_0 = (const block_q8_0 *) (K + i_KQ*nb11);
#pragma unroll
                for (int m = 0; m < ne_K_thread; ++m) {
                    const int k_KQ = m*nthreads_KQ + l;
                    ggml_cuda_memcpy_1<sizeof(int), 2>(&K_pf[i_KQ_1][m], K_q8_0[k_KQ/QI8_0].qs + sizeof(int)*(k_KQ % QI8_0));
                }
#pragma unroll
                for (int b = 0; b < ne_Qd; ++b) {
                    Kd_pf[i_KQ_1][b] = K_q8_0[b].d;
                }
                mask_pf[i_KQ_1] = mask ? maskh0[k_VKQ_0 + i_KQ] : __float2half(0.0f);
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                __align__(16) int   Q_i[ne_K_thread];
                __align__(16) float Q_d[ne_Qd];
#pragma unroll
                for (int m0 = 0; m0 < ne_K_thread; m0 += cpy_nb/int(sizeof(int))) {
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_i[m0], Q8_sh + (g*nthreads_KQ + l)*ne_K_thread + m0);
                }
#pragma unroll
                for (int b0 = 0; b0 < ne_Qd; b0 += cpy_nb/int(sizeof(float))) {
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_d[b0], Q8d_sh + g*ne_Qd + b0);
                }
#pragma unroll
                for (int i_KQ_1 = 0; i_KQ_1 < K_ROWS; ++i_KQ_1) {
                    // == vec_dot_fattn_vec_KQ_q8_0<D, nthreads_KQ>: same per-int term, same accumulation order.
                    float sum = 0.0f;
#pragma unroll
                    for (int m = 0; m < ne_K_thread; ++m) {
                        const int ib = (m*nthreads_KQ)/QI8_0; // == (m*nthreads_KQ + l)/QI8_0 since QI8_0 % nthreads_KQ == 0
                        const float Kd = Kd_pf[i_KQ_1][ib];
                        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&K_pf[i_KQ_1][m], &Q_i[m], Kd, Q_d[ib]);
                    }
                    sum = warp_reduce_sum<nthreads_KQ>(sum);

                    if (use_logit_softcap) {
                        sum = logit_softcap*tanhf(sum);
                    }

                    if (mask) {
                        sum += slope*__half2float(mask_pf[i_KQ_1]);
                    }

                    KQ_max_new[g] = fmaxf(KQ_max_new[g], sum + FATTN_KQ_MAX_OFFSET);

                    if (l == i_KQ_b + i_KQ_1) {
                        KQ_reg[g] = sum;
                    }
                }
            }
            FATTN_VEC_W10C_SCHED_FENCE();
        }
        } else {
#pragma unroll
        for (int i_KQ_b = 0; i_KQ_b < nthreads_KQ; i_KQ_b += K_ROWS) {
            __align__(16) half2 K_pf[K_ROWS][ne_K_thread];
            half                mask_pf[K_ROWS];
#pragma unroll
            for (int i_KQ_1 = 0; i_KQ_1 < K_ROWS; ++i_KQ_1) {
                const int i_KQ = threadIdx.y*WARP_SIZE + (threadIdx.x & ~(nthreads_KQ-1)) + i_KQ_b + i_KQ_1;
                const half2 * K_h2 = (const half2 *) (K + i_KQ*nb11);
#pragma unroll
                for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads_KQ*cpy_ne) {
                    ggml_cuda_memcpy_1<cpy_nb>(&K_pf[i_KQ_1][k_KQ_0/nthreads_KQ], K_h2 + k_KQ_0 + (threadIdx.x % nthreads_KQ)*cpy_ne);
                }
                mask_pf[i_KQ_1] = mask ? maskh0[k_VKQ_0 + i_KQ] : __float2half(0.0f);
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                __align__(16) half2 Q_g[ne_K_thread];
#pragma unroll
                for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads_KQ*cpy_ne) {
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_g[k_KQ_0/nthreads_KQ], Q_sh + g*(D/2) + k_KQ_0 + (threadIdx.x % nthreads_KQ)*cpy_ne);
                }
#pragma unroll
                for (int i_KQ_1 = 0; i_KQ_1 < K_ROWS; ++i_KQ_1) {
                    float sum = 0.0f;
#pragma unroll
                    for (int k = 0; k < ne_K_thread; ++k) {
                        ggml_cuda_fattn_dot2_nv(sum, K_pf[i_KQ_1][k], Q_g[k]);
                    }
                    sum = warp_reduce_sum<nthreads_KQ>(sum);

                    if (use_logit_softcap) {
                        sum = logit_softcap*tanhf(sum);
                    }

                    if (mask) {
                        sum += slope*__half2float(mask_pf[i_KQ_1]);
                    }

                    KQ_max_new[g] = fmaxf(KQ_max_new[g], sum + FATTN_KQ_MAX_OFFSET);

                    if (threadIdx.x % nthreads_KQ == uint32_t(i_KQ_b + i_KQ_1)) {
                        KQ_reg[g] = sum;
                    }
                }
            }
            FATTN_VEC_W10C_SCHED_FENCE();
        }
        }

#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int offset = nthreads_KQ; offset < WARP_SIZE; offset <<= 1) {
                KQ_max_new[g] = fmaxf(KQ_max_new[g], __shfl_xor_sync(0xFFFFFFFF, KQ_max_new[g], offset, WARP_SIZE));
            }
            const float KQ_max_scale = expf(KQ_max[g] - KQ_max_new[g]);
            KQ_max[g] = KQ_max_new[g];

            KQ_reg[g] = expf(KQ_reg[g] - KQ_max[g]);
            KQ_sum[g] = KQ_sum[g]*KQ_max_scale + KQ_reg[g];
            KQ[g*nthreads + tid] = KQ_reg[g];

            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[g][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
        }

        // V: each V cell batch is loaded once and accumulated into all G heads (Wave 10C (k_1, i_VKQ_0, i_VKQ_1)
        // order per head). KQ is only read by the warp that wrote it -> no barrier (same as the single-head kernel).
#pragma unroll
        for (int k_b = 0; k_b < WARP_SIZE; k_b += V_CELLS*V_cols_per_iter) {
            __align__(16) half2 V_pf[V_CELLS][ne_V_thread];
#pragma unroll
            for (int k_1 = 0; k_1 < V_CELLS; ++k_1) {
                const int k = threadIdx.y*WARP_SIZE + k_b + k_1*V_cols_per_iter + threadIdx.x / nthreads_V;
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                    dequantize_V(V + k*nb21, &V_pf[k_1][i_VKQ_0/nthreads_V],
                        2*i_VKQ_0 + (threadIdx.x % nthreads_V)*V_rows_per_thread);
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                half2 KQ_k_pf[V_CELLS];
#pragma unroll
                for (int k_1 = 0; k_1 < V_CELLS; ++k_1) {
                    const int k = threadIdx.y*WARP_SIZE + k_b + k_1*V_cols_per_iter + threadIdx.x / nthreads_V;
                    KQ_k_pf[k_1] = __half2half2(KQ[g*nthreads + k]);
                }
#pragma unroll
                for (int k_1 = 0; k_1 < V_CELLS; ++k_1) {
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
#pragma unroll
                        for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                            VKQ[g][i_VKQ_0/nthreads_V + i_VKQ_1] += V_pf[k_1][i_VKQ_0/nthreads_V + i_VKQ_1]*KQ_k_pf[k_1];
                        }
                    }
                }
            }
            FATTN_VEC_W10C_SCHED_FENCE();
        }
    }

    // Sinks: as in the single-head kernel only warp 0 folds the sink in (ncols == 1 -> j = threadIdx.y == 0).
    if (sinks && blockIdx.y == 0 && threadIdx.y == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float sink = ((const float *) sinks)[head0 + g];

            const float kqmax_new_g = fmaxf(sink, KQ_max[g]);
            const float KQ_max_scale = expf(KQ_max[g] - kqmax_new_g);
            KQ_max[g] = kqmax_new_g;

            KQ_sum[g] = KQ_sum[g]*KQ_max_scale + (threadIdx.x == 0 ? expf(sink - KQ_max[g]) : 0.0f);

            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[g][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
        }
    }

    __shared__ float KQ_max_shared[G][WARP_SIZE];
    __shared__ float KQ_sum_shared[G][WARP_SIZE];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (threadIdx.y == 0) {
            KQ_max_shared[g][threadIdx.x] = -FLT_MAX/2.0f;
            KQ_sum_shared[g][threadIdx.x] = 0.0f;
        }
    }

    __syncthreads();

#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (threadIdx.x == 0) {
            KQ_max_shared[g][threadIdx.y] = KQ_max[g];
        }
    }
    __syncthreads();

#pragma unroll
    for (int g = 0; g < G; ++g) {
        float kqmax_new = KQ_max_shared[g][threadIdx.x];
        kqmax_new = warp_reduce_max(kqmax_new);
        const float kqmax_scale = expf(KQ_max[g] - kqmax_new);
        KQ_max[g] = kqmax_new;

        half2 * VKQ_tmp = (half2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2) + (threadIdx.x / nthreads_V)*(D/2);

        const half2 kqmax_scale_h2 = make_half2(kqmax_scale, kqmax_scale);
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[g][i_VKQ_0/nthreads_V] *= kqmax_scale_h2;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread*sizeof(half)>(VKQ_tmp + i_VKQ, &VKQ[g][i_VKQ_0/nthreads_V]);
        }

        KQ_sum[g] *= kqmax_scale;
        KQ_sum[g] = warp_reduce_sum<WARP_SIZE, true>(KQ_sum[g]);
        if (threadIdx.x == 0) {
            KQ_sum_shared[g][threadIdx.y] = KQ_sum[g];
        }

        __syncthreads();

        KQ_sum[g] = KQ_sum_shared[g][threadIdx.x];
        KQ_sum[g] = warp_reduce_sum(KQ_sum[g]);

#pragma unroll
        for (int i0 = 0; i0 < D; i0 += nthreads) {
            float dst_val = 0;
#pragma unroll
            for (int w = 0; w < nwarps; ++w) {
#pragma unroll
                for (int v = 0; v < V_cols_per_iter; ++v) {
                    dst_val += float(KQ[w*V_cols_per_iter*D + v*D + i0 + tid]);
                }
            }
            if (gridDim.y == 1) {
                dst_val = fattn_div_rowsum(dst_val, KQ_sum[g]);
            }
            dst[(((sequence*int(ne01.z) + ic0)*ne02 + head0 + g)*gridDim.y + blockIdx.y)*D + i0 + tid] = dst_val;
        }

        if (g < G-1) {
            __syncthreads();
        }
    }

    if (gridDim.y != 1 && tid == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            dst_meta[((sequence*int(ne01.z) + ic0)*ne02 + head0 + g)*gridDim.y + blockIdx.y] = make_float2(KQ_max[g], KQ_sum[g]);
        }
    }
#ifdef GGML_USE_HIP
    if constexpr (inplace) {
        unsigned int * counters = (unsigned int *) (dst_meta + size_t(ne01.z)*ne02*ne03*gridDim.y);
        for (int g = 0; g < G; ++g) {
            ggml_hip_wavefit_combine<D>(dst, dst_meta, counters, dst_ptr, (sequence*int(ne01.z) + ic0)*ne02 + head0 + g);
        }
    }
#endif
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
#endif // defined(FLASH_ATTN_AVAILABLE) && defined(V_DOT2_F32_F16_AVAILABLE)
}
#endif // defined(GGML_USE_HIP)
#ifdef __clang__
#pragma clang diagnostic pop
#endif // __clang__

#ifdef GGML_USE_HIP
static bool launch_flash_attn_ext_vec_fused_combine(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int D = 128;
    constexpr int ncols = 1;
    constexpr int nthreads = 128;

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const dim3 block_dim(WARP_SIZE, nthreads/WARP_SIZE, 1);
    const auto producer_kernel = flash_attn_ext_vec<D, ncols, GGML_TYPE_F16, GGML_TYPE_F16, false>;
    const auto fused_kernel = flash_attn_ext_vec<D, ncols, GGML_TYPE_F16, GGML_TYPE_F16, false, true>;

    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks_per_sm, producer_kernel, nthreads, 0));

    const int ntiles_dst = Q->ne[1]*Q->ne[2]*Q->ne[3];
    const int ntiles_KV  = (K->ne[1] + D - 1)/D;
    const int parallel_blocks = ggml_cuda_fattn_parallel_blocks(ntiles_dst, ntiles_KV, max_blocks_per_sm, nsm);

    // Keep the legacy fused path when WaveFit is off. Its shared metadata holds at most 128 splits.
    if (parallel_blocks <= 2 || parallel_blocks > 128 ||
            (ggml_hip_fattn_wavefit_enabled() && !ggml_hip_fattn_wavefit_merge(dst, parallel_blocks))) {
        return false;
    }

    ggml_cuda_pool_alloc<char> scratch(ctx.pool(),
        parallel_blocks*ggml_nelements(dst)*sizeof(float) +
        parallel_blocks*ggml_nrows(dst)*sizeof(float2) +
        ggml_nrows(dst)*sizeof(unsigned int));

    const size_t completion_offset =
        parallel_blocks*ggml_nelements(dst)*sizeof(float) +
        parallel_blocks*ggml_nrows(dst)*sizeof(float2);
    CUDA_CHECK(cudaMemsetAsync(
        scratch.ptr + completion_offset, 0, ggml_nrows(dst)*sizeof(unsigned int), ctx.stream()));

    ggml_cuda_pool_alloc<uint8_t> KV_live(ctx.pool());
    if (ggml_cuda_fattn_mask_skip_enabled(Q, K, mask)) {
        KV_live.alloc(size_t(Q->ne[1])*Q->ne[3]*(K->ne[1]/FATTN_KQ_STRIDE));
        ggml_cuda_fattn_compute_KV_live<ncols>(Q, K, mask, KV_live.ptr, ctx.stream());
    }

    float scale    = 1.0f;
    float max_bias = 0.0f;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(Q->ne[2]))));
    const float m0 = powf(2.0f, -max_bias/n_head_log2);
    const float m1 = powf(2.0f, -(max_bias/2.0f)/n_head_log2);
    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);

    const dim3 blocks_num(Q->ne[1], parallel_blocks, Q->ne[2]*Q->ne[3]);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(blocks_num, block_dim, 0, ctx.stream());
    ggml_cuda_kernel_launch(fused_kernel, launch_params,
        (const char *) Q->data,
        (const char *) K->data,
        (const char *) V->data,
        mask ? (const char *) mask->data : nullptr,
        sinks ? (const char *) sinks->data : nullptr,
        nullptr,
        KV_live.ptr,
        (float *) dst->data,
        (float2 *) scratch.ptr,
        scale, max_bias, m0, m1, n_head_log2, 0.0f,
        Q->ne[0], ne01, Q->ne[2], Q->ne[3], Q->nb[1], Q->nb[2], Q->nb[3],
        K->ne[0], K->ne[1], K->ne[2], K->ne[3], K->nb[1], K->nb[2], K->nb[3],
        V->nb[1], V->nb[2], V->nb[3],
        mask ? mask->ne[1] : 0, mask ? mask->ne[2] : 0, mask ? mask->ne[3] : 0,
        mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif // GGML_USE_HIP

#ifdef GGML_USE_HIP
// Wave 11A host side: GQA-grouped D = 256 F16 decode (see flash_attn_ext_vec_gqa_d256); Wave 23B adds the Q8_0 K/V
// instance (type_KV). Returns false -> the caller launches the single-head kernel. Env (read once):
//   GGML_HIP_FA256_GQA          unset/!=0 = ON (default), 0 = OFF (Wave 10C single-head kernel)
//   GGML_HIP_FA256_GQA_Q8       unset/!=0 = ON (default), 0 = OFF for Q8_0 K/V only (generic Wave 6C Q8_0 kernel)
//   GGML_HIP_FA256_GQA_G        heads per CTA, 2/4 (default 4); halved until it divides n_head/n_head_kv
//   GGML_HIP_FA256_GQA_MIN_KV   use the grouped kernel only for n_kv >= this (default 0)
//   GGML_HIP_FA256_GQA_EXACT_PB =1: use the KV split count the single-head kernel would use -> output bitwise
//                               identical to Wave 10C (A/B validation; with GGML_HIP_FA_VEC_LONGCTX_PB unset)
template <bool use_logit_softcap, ggml_type type_KV = GGML_TYPE_F16>
static bool launch_flash_attn_ext_vec_gqa_d256(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const fattn_kernel_t single_head_kernel) {
    static_assert(type_KV == GGML_TYPE_F16 || type_KV == GGML_TYPE_Q8_0, "bad Wave 11A/23B type");
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_FA256_GQA");
        if (e != nullptr && atoi(e) == 0) {
            return false;
        }
        if constexpr (type_KV == GGML_TYPE_Q8_0) {
            const char * e8 = getenv("GGML_HIP_FA256_GQA_Q8");
            return e8 == nullptr || atoi(e8) != 0;
        }
        return true;
    }();
    static const int G_req = [] {
        const char * e = getenv("GGML_HIP_FA256_GQA_G");
        return e ? atoi(e) : 4;
    }();
    static const int64_t min_kv = [] {
        const char * e = getenv("GGML_HIP_FA256_GQA_MIN_KV");
        return e ? (int64_t) atoll(e) : (int64_t) 4096;
    }();
    static const bool exact_pb = [] {
        const char * e = getenv("GGML_HIP_FA256_GQA_EXACT_PB");
        return e != nullptr && atoi(e) != 0;
    }();
    if (!enabled) {
        return false;
    }

    constexpr int D        = 256;
    constexpr int nthreads = 128;
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if (K->type != type_KV || V->type != type_KV || K->ne[0] != D || V->ne[0] != D ||
            K->ne[1] < min_kv || K->ne[1] % nthreads != 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    // The grouped kernel shares one mask row and one ALiBi slope across its G heads.
    const ggml_tensor * mask = dst->src[3];
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if ((mask && mask->ne[2] > 1) || max_bias != 0.0f) {
        return false;
    }
    const int64_t gqa_ratio = Q->ne[2] / K->ne[2];
    int G = G_req >= 4 ? 4 : 2;
    while (G > 1 && gqa_ratio % G != 0) {
        G /= 2;
    }
    if (G < 2) {
        return false;
    }

    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const int nwarps = nthreads / WARP_SIZE;

    int parallel_blocks_fixed = 0;
    if (exact_pb) {
        // Mirror launch_fattn<D, 1, 1> for the single-head kernel: same occupancy, ntiles_dst, ntiles_KV (nbatch_fa = D).
        int max_blocks_per_sm = 1;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, single_head_kernel, nthreads, 0));
        const int ntiles_dst = Q->ne[1]*Q->ne[2]*Q->ne[3];
        const int ntiles_KV  = (K->ne[1] + D - 1) / D;
        parallel_blocks_fixed = ggml_cuda_fattn_parallel_blocks(ntiles_dst, ntiles_KV, max_blocks_per_sm, nsm);
    }

    // nbatch_fa = 128 (one kernel chunk): lets the split count go up to n_kv/128 to make up for the G x fewer CTAs.
    constexpr int nbatch_fa = nthreads;
    constexpr bool need_f16 = type_KV == GGML_TYPE_F16; // Q8_0 K/V are read in place (no F16 conversion pass)
    switch (G) {
        case 4:
            launch_fattn<D, 1, 4>(ctx, dst, flash_attn_ext_vec_gqa_d256<4, use_logit_softcap, type_KV>, nwarps, 0, nbatch_fa,
                need_f16, need_f16, false, WARP_SIZE, true, parallel_blocks_fixed, nullptr,
                flash_attn_ext_vec_gqa_d256<4, use_logit_softcap, type_KV, true>);
            break;
        default:
            launch_fattn<D, 1, 2>(ctx, dst, flash_attn_ext_vec_gqa_d256<2, use_logit_softcap, type_KV>, nwarps, 0, nbatch_fa,
                need_f16, need_f16, false, WARP_SIZE, true, parallel_blocks_fixed, nullptr,
                flash_attn_ext_vec_gqa_d256<2, use_logit_softcap, type_KV, true>);
            break;
    }
    return true;
}
#endif // GGML_USE_HIP

template <int D, int cols_per_block, ggml_type type_K, ggml_type type_V, bool use_logit_softcap>
void ggml_cuda_flash_attn_ext_vec_case_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

#ifdef GGML_USE_HIP
    if constexpr (D == 128 && cols_per_block == 1 && type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16 && !use_logit_softcap) {
        const ggml_tensor * Q = dst->src[0];
        const ggml_tensor * K = dst->src[1];
        const ggml_tensor * V = dst->src[2];
        // One query row per block: decode, or a batch in which every row is a different sequence (see
        // ggml_cuda_fattn_rows_are_seqs, the block grid has one block row per query row either way):
        if (cc == GGML_CUDA_CC_CDNA2 && (Q->ne[1] == 1 || ggml_cuda_fattn_rows_are_seqs(dst)) && Q->ne[3] == 1 &&
            K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
            launch_flash_attn_ext_vec_fused_combine(ctx, dst)) {
            return;
        }
    }
#endif // GGML_USE_HIP

    const int nthreads = ggml_cuda_fattn_vec_get_nthreads_host(cc);
    const int nwarps   = nthreads / WARP_SIZE;
    fattn_kernel_t fattn_kernel = flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap>;
#ifdef GGML_USE_HIP
    fattn_kernel_t inplace_kernel = flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap,
                                                     false, false, false, false, true>;
    // Wave 6C: D = 256 single-column decode skips fully masked 32-cell KV chunks (GGML_HIP_Q4_WAVE6C=0 disables).
    // Instantiated for the same-type F16 and Q8_0 caches only, to bound the extra template instances.
    if constexpr (D == 256 && cols_per_block == 1 && type_K == type_V &&
                  (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0)) {
        static const bool wave6c = [] {
            const char * e = getenv("GGML_HIP_Q4_WAVE6C");
            return e == nullptr || atoi(e) != 0;
        }();
        if (wave6c && dst->src[3] != nullptr) {
            fattn_kernel = flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap, false, true>;
            inplace_kernel = flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap, false, true, false, false, true>;
        }
    }
    // Wave 10C: F16 K/V D = 256 single-column decode issues all K/V loads of a 128-cell chunk before consuming them
    // (bit-identical; GGML_HIP_FA256_WAVE10C=0 restores the Wave 6C / upstream kernel above). Includes the Wave 6C
    // dead-chunk skip when a mask is present.
    if constexpr (D == 256 && cols_per_block == 1 && type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
        static const bool wave10c = [] {
            const char * e = getenv("GGML_HIP_FA256_WAVE10C");
            return e == nullptr || atoi(e) != 0;
        }();
        if (wave10c && GGML_CUDA_CC_IS_CDNA(cc)) {
            fattn_kernel = flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap, false, false, true>;
            inplace_kernel = flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap, false, false, true, false, true>;
        }
    }
    // Wave 11A: G query heads sharing one KV head per CTA -> K/V streamed once per G heads (GGML_HIP_FA256_GQA=0 off).
    // Wave 23B: same for Q8_0 K/V (GGML_HIP_FA256_GQA_Q8=0 off).
    if constexpr (D == 256 && cols_per_block == 1 && type_K == type_V &&
                  (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0)) {
        if (GGML_CUDA_CC_IS_CDNA(cc) &&
                launch_flash_attn_ext_vec_gqa_d256<use_logit_softcap, type_K>(ctx, dst, fattn_kernel)) {
            return;
        }
    }
    // WAVE 26A: sigmoid output-gate epilogue twin of whichever single-head kernel was selected above. launch_fattn uses it
    // only when parallel_blocks == 1 and ggml_cuda_try_fuse armed g_fa_sigmoid_epi for this node (else unused).
    fattn_kernel_t sig_epi_kernel = nullptr;
    if constexpr (D == 256 && cols_per_block == 1 && type_K == type_V &&
                  (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0)) {
        if (g_fa_sigmoid_epi.fa == dst && !g_fa_sigmoid_epi.consumed) {
            if (fattn_kernel == flash_attn_ext_vec<D, 1, type_K, type_V, use_logit_softcap>) {
                sig_epi_kernel = flash_attn_ext_vec<D, 1, type_K, type_V, use_logit_softcap, false, false, false, true>;
            } else if (fattn_kernel == flash_attn_ext_vec<D, 1, type_K, type_V, use_logit_softcap, false, true>) {
                sig_epi_kernel = flash_attn_ext_vec<D, 1, type_K, type_V, use_logit_softcap, false, true, false, true>;
            }
            if constexpr (type_K == GGML_TYPE_F16) {
                if (fattn_kernel == flash_attn_ext_vec<D, 1, type_K, type_V, use_logit_softcap, false, false, true>) {
                    sig_epi_kernel = flash_attn_ext_vec<D, 1, type_K, type_V, use_logit_softcap, false, false, true, true>;
                }
            }
        }
    }
#endif // GGML_USE_HIP
    const bool need_f16_K = type_K == GGML_TYPE_F16;
    const bool need_f16_V = type_V == GGML_TYPE_F16;
    constexpr size_t nbytes_shared = 0;
#ifdef GGML_USE_HIP
    launch_fattn<D, cols_per_block, 1>(ctx, dst, fattn_kernel, nwarps, nbytes_shared, D, need_f16_K, need_f16_V, false,
        WARP_SIZE, true, 0, sig_epi_kernel, inplace_kernel);
#else
    launch_fattn<D, cols_per_block, 1>(ctx, dst, fattn_kernel, nwarps, nbytes_shared, D, need_f16_K, need_f16_V, false);
#endif // GGML_USE_HIP
}

template <int D, ggml_type type_K, ggml_type type_V>
void ggml_cuda_flash_attn_ext_vec_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV = dst;
    const ggml_tensor * Q   = dst->src[0];

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    // One query row per block for decode, and for batches in which every query row is a different sequence of a
    // unified KV cache: each row then iterates only over the KV blocks of its own sequence.
    if (Q->ne[1] == 1 || ggml_cuda_fattn_rows_are_seqs(dst)) {
        constexpr int cols_per_block = 1;
        if (logit_softcap == 0.0f) {
            constexpr bool use_logit_softcap = false;
            ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
        } else {
            constexpr bool use_logit_softcap = true;
            ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
        }
        return;
    }

    constexpr int cols_per_block = 2;
    if (logit_softcap == 0.0f) {
        constexpr bool use_logit_softcap = false;
        ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
    } else {
        constexpr bool use_logit_softcap = true;
        ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// FA-MMA-DEQ-D512-1 (P1 / PR #32520 port): Indexed kv_rows in-place reads in flash_attn_ext_vec
// for same-type compiled non-F16 quantized KV pairs (ncols == 1 per slice, max_bias == 0, unified KV cache).
// Kept separate from flash_attn_ext_vec so existing kernels suffer zero VGPR/SGPR/occupancy changes.

typedef void (* fattn_vec_kvrows_kernel_t)(
        const char    * __restrict__ Q,
        const char    * __restrict__ K,
        const char    * __restrict__ V,
        const char    * __restrict__ mask,
        const char    * __restrict__ sinks,
        const int32_t * __restrict__ kv_rows,
        float         * __restrict__ dst,
        float2        * __restrict__ dst_meta,
        const float     scale,
        const float     logit_softcap,
        const int32_t   ne02,
        const int32_t   nb02, const int32_t nb03,
        const int32_t   n_rows, const int32_t kv_rows_s1,
        const int32_t   ne12,
        const int32_t   nb11, const int32_t nb12,
        const int32_t   nb21, const int32_t nb22,
        const int64_t   nb33);

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif // __clang__
template<int D, ggml_type type_K, ggml_type type_V, bool use_logit_softcap, bool inplace = false>
__launch_bounds__(ggml_cuda_fattn_vec_get_nthreads_device(), 1)
static __global__ void flash_attn_ext_vec_kvrows(
        const char    * Q_ptr,
        const char    * K_ptr,
        const char    * V_ptr,
        const char    * mask_ptr,
        const char    * sinks_ptr,
        const int32_t * kv_rows_ptr,
        float         * dst_ptr,
        float2        * dst_meta_ptr,
        const float     scale,
        const float     logit_softcap,
        const int32_t   ne02,
        const int32_t   nb02, const int32_t nb03,
        const int32_t   n_rows, const int32_t kv_rows_s1,
        const int32_t   ne12,
        const int32_t   nb11, const int32_t nb12,
        const int32_t   nb21, const int32_t nb22,
        const int64_t   nb33) {
    ggml_cuda_pdl_lc();
#ifdef FLASH_ATTN_AVAILABLE
    const char    * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char    * GGML_CUDA_RESTRICT K        = K_ptr;
    const char    * GGML_CUDA_RESTRICT V        = V_ptr;
    const char    * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const char    * GGML_CUDA_RESTRICT sinks    = sinks_ptr;
    const int32_t * GGML_CUDA_RESTRICT kv_rows  = kv_rows_ptr;
    float         * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2        * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    static_assert(!use_logit_softcap || D == 128 || D == 256, "softcap only compiled for D=128/256");

    if constexpr (inplace) {
        dst      = (float *) dst_meta_ptr;
        dst_meta = (float2 *) (dst + size_t(gridDim.z)*gridDim.y*D);
    }

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

#ifdef GGML_USE_HIP
#ifdef RDNA
    constexpr int nthreads_KQ_q = 2;
#else
    constexpr int nthreads_KQ_q = 4;
#endif // RDNA
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);
#else
    constexpr int nthreads_KQ_q = (D/4 < 32 ? D/4 : 32);
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);
#endif // GGML_USE_HIP

    constexpr int nthreads    = ggml_cuda_fattn_vec_get_nthreads_device();
    constexpr int nthreads_KQ = (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_BF16) ? 128 / cpy_nb : nthreads_KQ_q;
    constexpr int nthreads_V  = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 128 / cpy_nb : nthreads_V_q;

    static_assert(WARP_SIZE % nthreads_KQ == 0, "bad nthreads_K");
    static_assert(WARP_SIZE % nthreads_V  == 0, "bad nthreads_V");
    static_assert(D % (2*WARP_SIZE) == 0, "D not divisible by 2*WARP_SIZE == 64.");

    constexpr int V_rows_per_thread = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 2*cpy_ne : 4;
    constexpr int V_cols_per_iter   = WARP_SIZE / nthreads_V;

    constexpr vec_dot_KQ_t vec_dot_KQ = get_vec_dot_KQ<type_K, D, nthreads_KQ>();
    constexpr bool Q_q8_1 = type_K != GGML_TYPE_F16 && type_K != GGML_TYPE_BF16;
#ifdef V_DOT2_F32_F16_AVAILABLE
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, half,  V_rows_per_thread>();
#else
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, float, V_rows_per_thread>();
#endif // V_DOT2_F32_F16_AVAILABLE

    const int sequence  = blockIdx.z / ne02;
    const int head      = blockIdx.z - sequence*ne02;
    const int gqa_ratio = ne02 / ne12;

    Q += int64_t(nb03)*sequence + int64_t(nb02)*head;
    K += int64_t(nb12)*(head / gqa_ratio);
    V += int64_t(nb22)*(head / gqa_ratio);

    const half    * maskh       = mask ? (const half *) (mask + nb33*sequence) : nullptr;
    const int32_t * kv_rows_seq = kv_rows + int64_t(sequence)*kv_rows_s1;

    constexpr int nwarps = nthreads / WARP_SIZE;
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    __builtin_assume(tid < nthreads);

    constexpr int ne_KQ      = D;
    constexpr int ne_combine = nwarps*V_cols_per_iter*D;
#ifdef V_DOT2_F32_F16_AVAILABLE
    half2            VKQ[(D/2)/nthreads_V] = {{0.0f, 0.0f}};
    __shared__ __align__(8) half KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];
#else
    float2           VKQ[(D/2)/nthreads_V] = {{0.0f, 0.0f}};
    __shared__ __align__(8) float KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];
#endif // V_DOT2_F32_F16_AVAILABLE
    __shared__ int32_t kv_row_s[nthreads];

    float KQ_max = -FLT_MAX/2.0f;
    float KQ_sum = 0.0f;

#ifdef V_DOT2_F32_F16_AVAILABLE
    half2  Q_reg[(D/2)/nthreads_KQ];
#else
    __align__(16) float2 Q_reg[(D/2)/nthreads_KQ] = {{0.0f, 0.0f}};
#endif // V_DOT2_F32_F16_AVAILABLE
    int    Q_i32[1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];
    float2  Q_ds[1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];

    ggml_cuda_pdl_sync();
    if constexpr (Q_q8_1) {
        if (threadIdx.y == 0) {
            int    * tmp_q_i32 = (int    *) &KQ[0];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));
            const float * Q_f  = (const float *) Q;
            constexpr int nthreads_quantize = D/sizeof(int) < WARP_SIZE ? D/sizeof(int) : WARP_SIZE;
#pragma unroll
            for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                quantize_q8_1_to_shared<float2, nthreads_quantize>
                    (Q_f + i0*sizeof(int), scale, tmp_q_i32 + i0, tmp_q_ds + i0/QI8_1);
            }
        }
        __syncthreads();

        int    * tmp_q_i32 = (int    *) &KQ[0];
        float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));
#pragma unroll
        for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_KQ) {
            const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ);
            Q_i32[i0/nthreads_KQ] = tmp_q_i32[i];
            Q_ds[i0/nthreads_KQ]  = tmp_q_ds[i/QI8_1];
        }
        __syncthreads();
    } else {
        const float2 * Q_j = (const float2 *) Q;
#ifdef V_DOT2_F32_F16_AVAILABLE
        const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
        for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
            const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;
            __align__(16) float2 tmp[cpy_ne];
            ggml_cuda_memcpy_1<cpy_nb>(tmp,            &Q_j[i]);
            ggml_cuda_memcpy_1<cpy_nb>(tmp + cpy_ne/2, &Q_j[i + cpy_ne/2]);
#pragma unroll
            for (int i1 = 0; i1 < cpy_ne; ++i1) {
                Q_reg[i0/nthreads_KQ + i1] = make_half2(tmp[i1].x, tmp[i1].y);
            }
        }
#pragma unroll
        for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
            Q_reg[k] *= scale_h2;
        }
#else
#pragma unroll
        for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
            const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;
            ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[i0/nthreads_KQ],            &Q_j[i]);
            ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[i0/nthreads_KQ + cpy_ne/2], &Q_j[i + cpy_ne/2]);
        }
#pragma unroll
        for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
            Q_reg[k].x *= scale;
            Q_reg[k].y *= scale;
        }
#endif // V_DOT2_F32_F16_AVAILABLE
    }

    for (int k_VKQ_0 = blockIdx.y*nthreads; k_VKQ_0 < n_rows; k_VKQ_0 += gridDim.y*nthreads) {
        const int32_t my_kv_row = (k_VKQ_0 + tid < n_rows) ? kv_rows_seq[k_VKQ_0 + tid] : -1;
        if (!__any_sync(0xFFFFFFFF, my_kv_row >= 0)) {
            continue;
        }
        kv_row_s[tid] = my_kv_row;
#ifdef GGML_USE_HIP
        __builtin_amdgcn_wave_barrier();
#else
        __syncwarp();
#endif

        float KQ_reg     = -INFINITY;
        float KQ_max_new = KQ_max;

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
            const int i_KQ = threadIdx.y*WARP_SIZE + (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1))) + i_KQ_0;
            const int32_t kr = kv_row_s[i_KQ];

            float sum = 0.0f;
            if (kr >= 0) {
                sum = vec_dot_KQ(K + int64_t(kr)*nb11, Q_reg, Q_i32, Q_ds);
            }
            sum = warp_reduce_sum<nthreads_KQ>(sum);

            if (kr >= 0) {
                if constexpr (use_logit_softcap) {
                    sum = logit_softcap*tanhf(sum);
                }
                if (maskh) {
                    sum += __half2float(maskh[kr]);
                }
            } else {
                sum = -INFINITY;
            }

            KQ_max_new = fmaxf(KQ_max_new, sum + FATTN_KQ_MAX_OFFSET);

            if ((nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ) == uint32_t(i_KQ_0)) {
                KQ_reg = sum;
            }
        }

#pragma unroll
        for (int offset = nthreads_KQ; offset < WARP_SIZE; offset <<= 1) {
            KQ_max_new = fmaxf(KQ_max_new, __shfl_xor_sync(0xFFFFFFFF, KQ_max_new, offset, WARP_SIZE));
        }
        const float KQ_max_scale = expf(KQ_max - KQ_max_new);
        KQ_max = KQ_max_new;

        KQ_reg  = expf(KQ_reg - KQ_max);
        KQ_sum  = KQ_sum*KQ_max_scale + KQ_reg;
        KQ[tid] = KQ_reg;

#ifdef V_DOT2_F32_F16_AVAILABLE
        const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
        }
#else
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[i_VKQ_0/nthreads_V].x *= KQ_max_scale;
            VKQ[i_VKQ_0/nthreads_V].y *= KQ_max_scale;
        }
#endif // V_DOT2_F32_F16_AVAILABLE

#ifdef GGML_USE_HIP
        __builtin_amdgcn_wave_barrier();
#else
        __syncwarp();
#endif

#pragma unroll
        for (int k0 = 0; k0 < WARP_SIZE; k0 += V_cols_per_iter) {
            const int k = threadIdx.y*WARP_SIZE + k0 + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V);
            const int32_t kr = kv_row_s[k];
            if (kr < 0) {
                continue;
            }

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_k = __half2half2(KQ[k]);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                half2 tmp[V_rows_per_thread/2];
                if constexpr (type_V == GGML_TYPE_BF16) {
                    float2 tmp_f[V_rows_per_thread/2];
                    dequantize_V(V + int64_t(kr)*nb21, tmp_f,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                    for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                        tmp[i_VKQ_1] = __float22half2_rn(tmp_f[i_VKQ_1]);
                    }
                } else {
                    dequantize_V(V + int64_t(kr)*nb21, tmp,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
                }
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                    VKQ[i_VKQ_0/nthreads_V + i_VKQ_1] += tmp[i_VKQ_1]*KQ_k;
                }
            }
#else
            const float KQ_k = KQ[k];
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                float2 tmp[V_rows_per_thread/2];
                dequantize_V(V + int64_t(kr)*nb21, tmp,
                    2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                    VKQ[i_VKQ_0/nthreads_V + i_VKQ_1].x += tmp[i_VKQ_1].x*KQ_k;
                    VKQ[i_VKQ_0/nthreads_V + i_VKQ_1].y += tmp[i_VKQ_1].y*KQ_k;
                }
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }

#ifdef GGML_USE_HIP
        __builtin_amdgcn_wave_barrier();
#else
        __syncwarp();
#endif
    }

    if (sinks && blockIdx.y == 0 && threadIdx.y == 0) {
        const float sink = ((const float *) sinks)[head];
        const float kqmax_new_j  = fmaxf(sink, KQ_max);
        const float KQ_max_scale = expf(KQ_max - kqmax_new_j);
        KQ_max = kqmax_new_j;
        KQ_sum = KQ_sum*KQ_max_scale + (threadIdx.x == 0 ? expf(sink - KQ_max) : 0.0f);

#ifdef V_DOT2_F32_F16_AVAILABLE
        const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
        }
#else
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[i_VKQ_0/nthreads_V].x *= KQ_max_scale;
            VKQ[i_VKQ_0/nthreads_V].y *= KQ_max_scale;
        }
#endif // V_DOT2_F32_F16_AVAILABLE
    }

    __shared__ float KQ_max_shared[WARP_SIZE];
    __shared__ float KQ_sum_shared[WARP_SIZE];
    if (threadIdx.y == 0) {
        KQ_max_shared[threadIdx.x] = -FLT_MAX/2.0f;
        KQ_sum_shared[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        KQ_max_shared[threadIdx.y] = KQ_max;
    }
    __syncthreads();

    float kqmax_new = KQ_max_shared[threadIdx.x];
    kqmax_new = warp_reduce_max(kqmax_new);
    const float kqmax_scale = expf(KQ_max - kqmax_new);
    KQ_max = kqmax_new;

#ifdef V_DOT2_F32_F16_AVAILABLE
    half2 * VKQ_tmp = (half2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
        + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);
    const half2 kqmax_scale_h2 = make_half2(kqmax_scale, kqmax_scale);
#pragma unroll
    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
        VKQ[i_VKQ_0/nthreads_V] *= kqmax_scale_h2;
    }
#pragma unroll
    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
        const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);
        ggml_cuda_memcpy_1<V_rows_per_thread*sizeof(half)>(VKQ_tmp + i_VKQ, &VKQ[i_VKQ_0/nthreads_V]);
    }
#else
    float2 * VKQ_tmp = (float2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
        + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);
#pragma unroll
    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
        VKQ[i_VKQ_0/nthreads_V].x *= kqmax_scale;
        VKQ[i_VKQ_0/nthreads_V].y *= kqmax_scale;
    }
#pragma unroll
    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
        const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);
        ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ,                       &VKQ[i_VKQ_0/nthreads_V]);
        ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ + V_rows_per_thread/4, &VKQ[i_VKQ_0/nthreads_V + V_rows_per_thread/4]);
    }
#endif // V_DOT2_F32_F16_AVAILABLE

    KQ_sum *= kqmax_scale;
    KQ_sum  = warp_reduce_sum<WARP_SIZE, true>(KQ_sum);
    if (threadIdx.x == 0) {
        KQ_sum_shared[threadIdx.y] = KQ_sum;
    }
    __syncthreads();

    if (nthreads <= D || tid < D) {
        KQ_sum = KQ_sum_shared[threadIdx.x];
        KQ_sum = warp_reduce_sum(KQ_sum);

#pragma unroll
        for (int i0 = 0; i0 < D; i0 += nthreads) {
            float dst_val = 0.0f;
#pragma unroll
            for (int w = 0; w < nwarps; ++w) {
#pragma unroll
                for (int v = 0; v < V_cols_per_iter; ++v) {
                    dst_val += float(KQ[w*V_cols_per_iter*D + v*D + i0 + tid]);
                }
            }
            if (gridDim.y == 1) {
                dst_val = fattn_div_rowsum(dst_val, KQ_sum);
            }
            dst[((sequence*ne02 + head)*gridDim.y + blockIdx.y)*D + i0 + tid] = dst_val;
        }
    }

    if (gridDim.y != 1 && tid == 0) {
        dst_meta[(sequence*ne02 + head)*gridDim.y + blockIdx.y] = make_float2(KQ_max, KQ_sum);
    }
#ifdef GGML_USE_HIP
    if constexpr (inplace) {
        unsigned int * counters = (unsigned int *) (dst_meta + size_t(gridDim.z)*gridDim.y);
        ggml_hip_wavefit_combine<D>(dst, dst_meta, counters, dst_ptr, sequence*ne02 + head);
    }
#endif
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, kv_rows_ptr, dst_ptr, dst_meta_ptr,
        scale, logit_softcap, ne02, nb02, nb03, n_rows, kv_rows_s1, ne12, nb11, nb12, nb21, nb22, nb33);
    NO_DEVICE_CODE;
#endif // FLASH_ATTN_AVAILABLE
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif // __clang__

template <int D, ggml_type type_K, ggml_type type_V, bool use_logit_softcap>
static void ggml_cuda_flash_attn_ext_vec_kvrows_case_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int32_t * kv_rows, const int64_t kv_rows_s1) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_ASSERT(Q->ne[1] == 1);
    GGML_ASSERT(Q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(kv_rows != nullptr);

    const int id       = ggml_cuda_get_device();
    const int cc       = ggml_cuda_info().devices[id].cc;
    const int nsm      = ggml_cuda_info().devices[id].nsm;
    const int nthreads = ggml_cuda_fattn_vec_get_nthreads_host(cc);
    const int nwarps   = nthreads / WARP_SIZE;

    fattn_vec_kvrows_kernel_t kernel = flash_attn_ext_vec_kvrows<D, type_K, type_V, use_logit_softcap>;
    const dim3 block_dim(WARP_SIZE, nwarps, 1);

    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks_per_sm, kernel, block_dim.x * block_dim.y * block_dim.z, 0));
    GGML_ASSERT(max_blocks_per_sm > 0);

    const int n_rows     = (int) K->ne[1];
    const int ntiles_dst = (int) (Q->ne[2] * Q->ne[3]);
    const int ntiles_KV  = std::max(1, (n_rows + nthreads - 1) / nthreads);

    const int parallel_blocks = ggml_cuda_fattn_parallel_blocks(ntiles_dst, ntiles_KV, max_blocks_per_sm, nsm);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);
    bool inplace = false;
#ifdef GGML_USE_HIP
    inplace = ggml_hip_fattn_wavefit_merge(dst, parallel_blocks);
    if (inplace) {
        kernel = flash_attn_ext_vec_kvrows<D, type_K, type_V, use_logit_softcap, true>;
        ggml_hip_wavefit_alloc(dst_tmp_meta, dst, parallel_blocks, main_stream);
    }
#endif
    if (parallel_blocks > 1 && !inplace) {
        dst_tmp.alloc(parallel_blocks * ggml_nelements(dst));
        dst_tmp_meta.alloc(parallel_blocks * ggml_nrows(dst));
    }

    float scale         = 1.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const dim3 blocks_num(1, parallel_blocks, (unsigned int) ntiles_dst);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(blocks_num, block_dim, 0, main_stream);
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const char *) Q->data,
        (const char *) K->data,
        (const char *) V->data,
        mask  ? (const char *) mask->data  : nullptr,
        sinks ? (const char *) sinks->data : nullptr,
        kv_rows,
        parallel_blocks > 1 && !inplace ? dst_tmp.ptr : (float *) dst->data,
        dst_tmp_meta.ptr,
        scale, logit_softcap,
        (int32_t) Q->ne[2],
        (int32_t) Q->nb[2], (int32_t) Q->nb[3],
        (int32_t) n_rows,   (int32_t) kv_rows_s1,
        (int32_t) K->ne[2],
        (int32_t) K->nb[1], (int32_t) K->nb[2],
        (int32_t) V->nb[1], (int32_t) V->nb[2],
        mask ? (int64_t) mask->nb[3] : int64_t(0));
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks > 1 && !inplace) {
        const dim3 block_dim_combine(D, 1, 1);
        const dim3 blocks_num_combine((unsigned int) Q->ne[1], (unsigned int) Q->ne[2], (unsigned int) Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks * sizeof(float2);
        const ggml_cuda_kernel_launch_params combine_params =
            ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);
        bool sigmoid_fused = false;
#if defined(GGML_USE_HIP)
        // WAVE 21C: the decode vec/kv-rows path launches its own combine (not launch_fattn), so WAVE 18B's
        // epilogue was never consumed here and the gate fell back to 24B-2 (k_sigmoid_mul_strided_3d). Same math.
        if constexpr (D == 256) {
            ggml_cuda_fa_sigmoid_epi & epi = g_fa_sigmoid_epi;
            if (epi.fa == dst && !epi.consumed && GGML_CUDA_CC_IS_CDNA2(cc) && ggml_is_contiguous(dst) &&
                    epi.ne0 == D && epi.ne1 == Q->ne[2] && epi.ne2 == Q->ne[1]*Q->ne[3] &&
                    ggml_nelements(dst) == epi.ne0*epi.ne1*epi.ne2) {
                int32_t * preq_aq = nullptr;
                float   * preq_ad = nullptr;
                const int64_t total = ggml_nelements(dst);
                if (epi.want_preq && (total & 1023) == 0 &&
                        !ggml_cuda_q8_m1_preq_claim(ctx, epi.out, (int) (total / 32), &preq_aq, &preq_ad)) {
                    preq_aq = nullptr;
                    preq_ad = nullptr;
                }
                ggml_cuda_kernel_launch(flash_attn_combine_results<D, true>, combine_params,
                    dst_tmp.ptr, dst_tmp_meta.ptr, epi.out, parallel_blocks,
                    epi.gate, epi.s1, epi.s2, preq_aq, preq_ad);
                epi.consumed  = true;
                sigmoid_fused = true;
            }
        }
#endif // defined(GGML_USE_HIP)
        if (!sigmoid_fused) {
            ggml_cuda_kernel_launch(flash_attn_combine_results<D>, combine_params,
                dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, parallel_blocks,
                (const float *) nullptr, (int64_t) 0, (int64_t) 0, (int32_t *) nullptr, (float *) nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int D, ggml_type type_K, ggml_type type_V>
void ggml_cuda_flash_attn_ext_vec_kvrows_case(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int32_t * kv_rows, const int64_t kv_rows_s1) {
    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    if constexpr (D == 128 || D == 256) {
        if (logit_softcap != 0.0f) {
            ggml_cuda_flash_attn_ext_vec_kvrows_case_impl<D, type_K, type_V, true>(ctx, dst, kv_rows, kv_rows_s1);
            return;
        }
    }
    GGML_ASSERT(logit_softcap == 0.0f);
    ggml_cuda_flash_attn_ext_vec_kvrows_case_impl<D, type_K, type_V, false>(ctx, dst, kv_rows, kv_rows_s1);
}

#define DECL_FATTN_VEC_KVROWS_CASE(D, type_K, type_V)                              \
    template void ggml_cuda_flash_attn_ext_vec_kvrows_case                         \
    <D, type_K, type_V>(ggml_backend_cuda_context & ctx, ggml_tensor * dst,        \
        const int32_t * kv_rows, const int64_t kv_rows_s1)

#define EXTERN_DECL_FATTN_VEC_KVROWS_SAME_TYPE(type_KV)        \
    extern DECL_FATTN_VEC_KVROWS_CASE( 64, type_KV, type_KV);  \
    extern DECL_FATTN_VEC_KVROWS_CASE(128, type_KV, type_KV);  \
    extern DECL_FATTN_VEC_KVROWS_CASE(256, type_KV, type_KV);

EXTERN_DECL_FATTN_VEC_KVROWS_SAME_TYPE(GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_KVROWS_SAME_TYPE(GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_KVROWS_SAME_TYPE(GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_KVROWS_SAME_TYPE(GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_KVROWS_SAME_TYPE(GGML_TYPE_Q8_0)
#ifndef GGML_USE_HIP
EXTERN_DECL_FATTN_VEC_KVROWS_SAME_TYPE(GGML_TYPE_BF16)
#endif

#define DECL_FATTN_VEC_CASE(D, type_K, type_V)                              \
    template void ggml_cuda_flash_attn_ext_vec_case                         \
    <D, type_K, type_V>(ggml_backend_cuda_context & ctx, ggml_tensor * dst) \

#define EXTERN_DECL_FATTN_VEC_CASES(D, type_K)             \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_F16);  \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q4_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q4_1); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q5_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q5_1); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q8_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_BF16); \

EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_BF16)

EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_BF16)

EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_BF16)
