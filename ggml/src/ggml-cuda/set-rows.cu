#include "set-rows.cuh"
#include "cpy-utils.cuh"

typedef void (*set_rows_kernel_t)(const char * src, char * dst);

// Generic quantized set_rows kernel template
template <typename idx_t, typename block_type, int qk, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_quant(const float * __restrict__ src0,
                                        const idx_t * __restrict__ src1,
                                        block_type * __restrict__ dst,
                                        const int64_t ne_total,
                                        const int64_t ne10,
                                        const int64_t ne11,
                                        const int64_t ne12,
                                        const int64_t ne13,
                                        const int64_t s01,
                                        const int64_t s02,
                                        const int64_t s03,
                                        const int64_t s10,
                                        const int64_t s11,
                                        const int64_t s12,
                                        const int64_t s1,
                                        const int64_t s2,
                                        const int64_t s3,
                                        const uint3   ne00,
                                        const uint3   ne01,
                                        const uint3   ne02,
                                        const uint3   ne11_fd,
                                        const uint3   ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * qk;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const float * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    block_type * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type);

    const float * src_block = src0_row + i00;
    block_type * dst_block = dst_row_ptr + i00 / qk;

    quantize_func(src_block, dst_block);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

// Template dispatch function for quantized set_rows
template<typename idx_t, typename block_type, int qk, void (*quantize_func)(const float*, block_type*)>
static void set_rows_cuda_quant(
        const float * src0_d, const idx_t * src1_d, block_type * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    GGML_ASSERT(ne00 % qk == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / qk;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1;
    const int64_t s2  = nb2;
    const int64_t s3  = nb3;

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        k_set_rows_quant<idx_t, block_type, qk, quantize_func><<<grid_size, block_size, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01, s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd,
            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}

// WAVE 18B: 32-lane sub-warp coalesced Q8_0 set_rows quantization on CDNA2 (replaces 1-thread-per-32-element
// serial scalar loop in k_set_rows_quant; bit-exact with quantize_f32_q8_0_block, 0 LDS, 0 barriers).
#if defined(GGML_USE_HIP)
template<typename idx_t>
static __global__ void __launch_bounds__(256, 4)
k_set_rows_quant_q8_0_w32(const float * __restrict__ src0,
                          const idx_t * __restrict__ src1,
                          block_q8_0 * __restrict__ dst,
                          const int64_t ne_total,
                          const int64_t s01,
                          const int64_t s02,
                          const int64_t s03,
                          const int64_t s10,
                          const int64_t s11,
                          const int64_t s12,
                          const int64_t s1,
                          const int64_t s2,
                          const int64_t s3,
                          const uint3   ne00,
                          const uint3   ne01,
                          const uint3   ne02,
                          const uint3   ne11_fd,
                          const uint3   ne12_fd) {
    const int64_t blk  = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (blk >= ne_total) {
        return;
    }

    const int64_t i_base = blk * QK8_0;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const float * src_block = src0 + i01*s01 + i02*s02 + i03*s03 + i00;
    block_q8_0 * dst_block  = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_q8_0) + i00 / QK8_0;

    const float v = src_block[lane];
    float amax = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
    }
    const float d  = amax / ((1 << 7) - 1);
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    if (lane == 0) {
        dst_block->d = d;
    }
    dst_block->qs[lane] = (int8_t) roundf(v * id);
}

template<typename idx_t>
static void set_rows_cuda_quant_q8_0_w32(
        const float * src0_d, const idx_t * src1_d, block_q8_0 * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK8_0 == 0);
    GGML_UNUSED(ne10); GGML_UNUSED(ne13);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / QK8_0;
    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const int64_t s01 = nb01/sizeof(float);
        const int64_t s02 = nb02/sizeof(float);
        const int64_t s03 = nb03/sizeof(float);
        const int64_t s10 = nb10/sizeof(idx_t);
        const int64_t s11 = nb11/sizeof(idx_t);
        const int64_t s12 = nb12/sizeof(idx_t);
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        const int blocks_per_wg = 8; // 256 / 32
        const int num_blocks = (int) ((ne_total + blocks_per_wg - 1) / blocks_per_wg);
        k_set_rows_quant_q8_0_w32<idx_t><<<num_blocks, 256, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, s01, s02, s03, s10, s11, s12,
            (int64_t) nb1, (int64_t) nb2, (int64_t) nb3,
            ne00_fd, ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}
#endif

template <typename src_t, typename idx_t, typename dst_t>
static __global__ void k_set_rows(const src_t * src0_ptr,
                                  const idx_t * src1_ptr,
                                  dst_t * dst_ptr,
                                  const int64_t ne_total,
                                  const int64_t ne10,
                                  const int64_t ne11,
                                  const int64_t ne12,
                                  const int64_t ne13,
                                  const int64_t s01,
                                  const int64_t s02,
                                  const int64_t s03,
                                  const int64_t s10,
                                  const int64_t s11,
                                  const int64_t s12,
                                  const int64_t s1,
                                  const int64_t s2,
                                  const int64_t s3,
                                  const uint3   ne00,
                                  const uint3   ne01,
                                  const uint3   ne02,
                                  const uint3   ne11_fd,
                                  const uint3   ne12_fd) {
    const src_t * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const idx_t * GGML_CUDA_RESTRICT src1 = src1_ptr;
    dst_t       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    dst_t * dst_row_ptr    = dst + dst_row*s1 + i02*s2 + i03*s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

template<typename src_t, typename idx_t, typename dst_t>
static void set_rows_cuda(
        const src_t * src0_d, const idx_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    const int64_t ne_total = ne00 * ne01 * ne02 * ne03;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);


    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1/sizeof(dst_t);
    const int64_t s2  = nb2/sizeof(dst_t);
    const int64_t s3  = nb3/sizeof(dst_t);

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_size, block_size, 0, stream);
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t>, launch_params,
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01,
            s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd, ne01_fd, ne02_fd,
            ne11_fd, ne12_fd);
    }
}

template<typename src_t, typename idx_t>
static void set_rows_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const src_t * src0_d = (const src_t *)src0->data;
    const idx_t * src1_d = (const idx_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F32) {
        set_rows_cuda(
            src0_d, src1_d, (float*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_BF16) {
        set_rows_cuda(
            src0_d, src1_d, (nv_bfloat16*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_0) {
        set_rows_cuda_quant<idx_t, block_q4_0, QK4_0, quantize_f32_q4_0_block>(
            src0_d, src1_d, (block_q4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_1) {
        set_rows_cuda_quant<idx_t, block_q4_1, QK4_1, quantize_f32_q4_1_block>(
            src0_d, src1_d, (block_q4_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_0) {
        set_rows_cuda_quant<idx_t, block_q5_0, QK5_0, quantize_f32_q5_0_block>(
            src0_d, src1_d, (block_q5_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_1) {
        set_rows_cuda_quant<idx_t, block_q5_1, QK5_1, quantize_f32_q5_1_block>(
            src0_d, src1_d, (block_q5_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_0) {
#if defined(GGML_USE_HIP)
        if (GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[ctx.device].cc)) {
            set_rows_cuda_quant_q8_0_w32<idx_t>(
                src0_d, src1_d, (block_q8_0*)dst->data,
                ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream
            );
        } else
#endif
        set_rows_cuda_quant<idx_t, block_q8_0, QK8_0, quantize_f32_q8_0_block>(
            src0_d, src1_d, (block_q8_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_IQ4_NL) {
        set_rows_cuda_quant<idx_t, block_iq4_nl, QK4_NL, quantize_f32_iq4_nl_block>(
            src0_d, src1_d, (block_iq4_nl*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int32_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int32_t * src1_d = (const int32_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int64_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int64_t * src1_d = (const int64_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}


void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (src0->type == GGML_TYPE_F32) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<float, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<float, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<half, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<half, int32_t>(ctx, src0, src1, dst);
        }
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}

#if defined(GGML_USE_HIP)
// WAVE 24B-1: Fused FWHT + Q8_0 SET_ROWS for full-attention K & V KV-cache writes on CDNA2 (wave64).
// Performs the exact fwht_cuda<N> butterfly in registers and quantizes each 32-element half-wave
// identically to k_set_rows_quant_q8_0_w32 directly into block_q8_0 KV cache (0 LDS, 0 intermediate F32 write, bit-exact).
template <int N, typename idx_t>
static __global__ void __launch_bounds__(64, 8)
k_fwht_set_rows_q8_0(const float * __restrict__ src,
                     const idx_t * __restrict__ src1,
                     block_q8_0 * __restrict__  dst,
                     const int64_t              blocks_per_row,
                     const int64_t              s10,
                     const int64_t              s1_bytes,
                     const float                scale) {
    constexpr int warp_size = 64;
    static_assert(N % warp_size == 0, "N must be a multiple of 64");
    constexpr int el_w = N / warp_size;

    const int64_t h_blk = (int64_t) blockIdx.x;
    const int64_t tok   = (int64_t) blockIdx.y;
    const int64_t r     = tok * blocks_per_row + h_blk;

    const int lane = (int) threadIdx.x;
    const float * src_row = src + r * N;

    float reg[el_w];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = src_row[i * warp_size + lane] * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = __shfl_xor_sync(0xFFFFFFFF, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    const int64_t dst_row = (int64_t) src1[tok * s10];
    block_q8_0 * dst_base = dst + (dst_row * s1_bytes) / sizeof(block_q8_0) + h_blk * (N / QK8_0);

    const int half_wave = lane >> 5;
    const int sub_lane  = lane & 31;

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const float v = reg[i];
        float amax = fabsf(v);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
        }
        const float d  = amax / ((1 << 7) - 1);
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        block_q8_0 * blk = dst_base + i * 2 + half_wave;
        if (sub_lane == 0) {
            blk->d = d;
        }
        blk->qs[sub_lane] = (int8_t) roundf(v * id);
    }
}

template <typename idx_t>
static bool launch_fwht_set_rows_q8_0(
        const float * src_d, const idx_t * idx_d, block_q8_0 * dst_d,
        const int64_t n_tokens, const int64_t blocks_per_row,
        const int64_t s10, const int64_t s1_bytes, const int hadamard_n,
        cudaStream_t stream) {
    const float scale = 1.0f / sqrtf((float) hadamard_n);
    const dim3 grid((unsigned) blocks_per_row, (unsigned) n_tokens, 1);
    const dim3 block(64, 1, 1);
    switch (hadamard_n) {
        case 64:
            k_fwht_set_rows_q8_0<64, idx_t><<<grid, block, 0, stream>>>(
                src_d, idx_d, dst_d, blocks_per_row, s10, s1_bytes, scale);
            return true;
        case 128:
            k_fwht_set_rows_q8_0<128, idx_t><<<grid, block, 0, stream>>>(
                src_d, idx_d, dst_d, blocks_per_row, s10, s1_bytes, scale);
            return true;
        case 256:
            k_fwht_set_rows_q8_0<256, idx_t><<<grid, block, 0, stream>>>(
                src_d, idx_d, dst_d, blocks_per_row, s10, s1_bytes, scale);
            return true;
        case 512:
            k_fwht_set_rows_q8_0<512, idx_t><<<grid, block, 0, stream>>>(
                src_d, idx_d, dst_d, blocks_per_row, s10, s1_bytes, scale);
            return true;
        default:
            return false;
    }
}
#endif

bool ggml_cuda_op_fwht_set_rows_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * fwht_src,
        const ggml_tensor * set_rows_idx,
        ggml_tensor * set_rows_dst,
        int hadamard_n) {
#if defined(GGML_USE_HIP)
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (warp_size != 64) {
        return false;
    }
    if (!ggml_is_contiguous(fwht_src) || fwht_src->type != GGML_TYPE_F32 ||
        set_rows_dst->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (set_rows_dst->ne[0] % hadamard_n != 0 || set_rows_dst->ne[2] != 1 || set_rows_dst->ne[3] != 1 ||
        set_rows_idx->ne[1] != 1 || set_rows_idx->ne[2] != 1 || set_rows_idx->ne[3] != 1) {
        return false;
    }
    const int64_t total_fwht_rows = ggml_nrows(fwht_src);
    const int64_t blocks_per_row  = set_rows_dst->ne[0] / hadamard_n;
    const int64_t n_tokens        = set_rows_dst->src[0]->ne[1];
    if (total_fwht_rows <= 0 || blocks_per_row <= 0 || n_tokens <= 0 ||
        total_fwht_rows != blocks_per_row * n_tokens) {
        return false;
    }
    const float * src_d = (const float *) fwht_src->data;
    block_q8_0 *  dst_d = (block_q8_0 *) set_rows_dst->data;
    const int64_t s1_bytes = (int64_t) set_rows_dst->nb[1];
    cudaStream_t  stream = ctx.stream();
    if (set_rows_idx->type == GGML_TYPE_I64) {
        const int64_t s10 = (int64_t) (set_rows_idx->nb[0] / sizeof(int64_t));
        return launch_fwht_set_rows_q8_0<int64_t>(
            src_d, (const int64_t *) set_rows_idx->data, dst_d,
            n_tokens, blocks_per_row, s10, s1_bytes, hadamard_n, stream);
    } else if (set_rows_idx->type == GGML_TYPE_I32) {
        const int64_t s10 = (int64_t) (set_rows_idx->nb[0] / sizeof(int32_t));
        return launch_fwht_set_rows_q8_0<int32_t>(
            src_d, (const int32_t *) set_rows_idx->data, dst_d,
            n_tokens, blocks_per_row, s10, s1_bytes, hadamard_n, stream);
    }
    return false;
#else
    GGML_UNUSED_VARS(ctx, fwht_src, set_rows_idx, set_rows_dst, hadamard_n);
    return false;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// WAVE 26B: multi-tensor SET_ROWS (K + V [+ indexer K] of one layer in one launch, GGML_HIP_SET_ROWS_PAIR).
// Each blockIdx.y runs the exact k_set_rows<src_t, idx_t, dst_t> element mapping for its own tensor, so the
// written bytes are identical to N separate launches (bit-exact, no reordering of any arithmetic).
struct set_rows_multi_args {
    const void * src0;
    const void * src1;
    void       * dst;
    int64_t ne_total;
    int64_t s01, s02, s03;
    int64_t s10, s11, s12;
    int64_t s1, s2, s3;
    uint3   ne00, ne01, ne02, ne11_fd, ne12_fd;
};

struct set_rows_multi_pack {
    set_rows_multi_args t[GGML_CUDA_SET_ROWS_MULTI_MAX];
};

template <typename src_t, typename idx_t, typename dst_t>
static __global__ void k_set_rows_multi(const set_rows_multi_pack pack) {
    const set_rows_multi_args & a = pack.t[blockIdx.y];
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= a.ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, a.ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, a.ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, a.ne11_fd);
    const int64_t i10 = i01;

    const src_t * src0 = (const src_t *) a.src0;
    const idx_t * src1 = (const idx_t *) a.src1;
    dst_t       * dst  = (dst_t       *) a.dst;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*a.s10 + i11*a.s11 + i12*a.s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*a.s01 + i02*a.s02 + i03*a.s03;
    dst_t * dst_row_ptr    = dst + dst_row*a.s1 + i02*a.s2 + i03*a.s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);
}

static bool set_rows_multi_one_ok(const ggml_tensor * t) {
    if (t == nullptr || t->op != GGML_OP_SET_ROWS) {
        return false;
    }
    const ggml_tensor * s0 = t->src[0];
    const ggml_tensor * s1 = t->src[1];
    if (s0 == nullptr || s1 == nullptr || s0->type != GGML_TYPE_F32) {
        return false;
    }
    if (s1->type != GGML_TYPE_I64 && s1->type != GGML_TYPE_I32) {
        return false;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
        return false;
    }
    const int64_t ne_total = ggml_nelements(s0);
    // same preconditions as the single-launch path (it skips the launch for empty shapes)
    return ne_total > 0 && ne_total <= INT32_MAX && s0->ne[0] > 0 && s0->ne[1] > 0 && s0->ne[2] > 0 &&
           s1->ne[1] > 0 && s1->ne[2] > 0;
}

bool ggml_cuda_set_rows_multi_supported(const ggml_tensor * a, const ggml_tensor * b) {
    return set_rows_multi_one_ok(a) && set_rows_multi_one_ok(b) &&
           a->type == b->type && a->src[1]->type == b->src[1]->type;
}

template <typename idx_t, typename dst_t>
static void set_rows_multi_launch(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n) {
    set_rows_multi_pack pack = {};
    int64_t max_total = 0;
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * dst  = dsts[k];
        const ggml_tensor * src0 = dst->src[0];
        const ggml_tensor * src1 = dst->src[1];
        set_rows_multi_args & a = pack.t[k];
        a.src0     = src0->data;
        a.src1     = src1->data;
        a.dst      = dst->data;
        a.ne_total = ggml_nelements(src0);
        a.s01 = src0->nb[1]/sizeof(float);
        a.s02 = src0->nb[2]/sizeof(float);
        a.s03 = src0->nb[3]/sizeof(float);
        a.s10 = src1->nb[0]/sizeof(idx_t);
        a.s11 = src1->nb[1]/sizeof(idx_t);
        a.s12 = src1->nb[2]/sizeof(idx_t);
        a.s1  = dst->nb[1]/sizeof(dst_t);
        a.s2  = dst->nb[2]/sizeof(dst_t);
        a.s3  = dst->nb[3]/sizeof(dst_t);
        a.ne00    = init_fastdiv_values((uint32_t) src0->ne[0]);
        a.ne01    = init_fastdiv_values((uint32_t) src0->ne[1]);
        a.ne02    = init_fastdiv_values((uint32_t) src0->ne[2]);
        a.ne11_fd = init_fastdiv_values((uint32_t) src1->ne[1]);
        a.ne12_fd = init_fastdiv_values((uint32_t) src1->ne[2]);
        max_total = std::max(max_total, a.ne_total);
    }
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size((unsigned) ((max_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE), (unsigned) n);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_size, block_size, 0, ctx.stream());
    ggml_cuda_kernel_launch(k_set_rows_multi<float, idx_t, dst_t>, launch_params, pack);
}

template <typename idx_t>
static void set_rows_multi_dispatch_dst(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n) {
    switch (dsts[0]->type) {
        case GGML_TYPE_F32:  set_rows_multi_launch<idx_t, float>      (ctx, dsts, n); break;
        case GGML_TYPE_F16:  set_rows_multi_launch<idx_t, half>       (ctx, dsts, n); break;
        case GGML_TYPE_BF16: set_rows_multi_launch<idx_t, nv_bfloat16>(ctx, dsts, n); break;
        default: GGML_ABORT("unsupported");
    }
}

bool ggml_cuda_op_set_rows_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n) {
    if (n < 2 || n > GGML_CUDA_SET_ROWS_MULTI_MAX) {
        return false;
    }
    for (int k = 1; k < n; ++k) {
        if (!ggml_cuda_set_rows_multi_supported(dsts[0], dsts[k])) {
            return false;
        }
    }
    if (dsts[0]->src[1]->type == GGML_TYPE_I64) {
        set_rows_multi_dispatch_dst<int64_t>(ctx, dsts, n);
    } else {
        set_rows_multi_dispatch_dst<int32_t>(ctx, dsts, n);
    }
    return true;
}
