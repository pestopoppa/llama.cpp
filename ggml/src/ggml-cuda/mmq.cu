#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "mmid-tile-dispatch.h"
#include "mmq-q8-mf.cuh"

#include <atomic>
#include <cstdint>

static const char mmid_ub_ceil_2_fix_build_marker[] __attribute__((used)) =
    "ggml-cuda: MMID-UB-CEIL-2-FIX CDNA2 tiled-Stream-K + MoE expert MMQ dispatch (GGML_HIP_MMID_TILED_SK, GGML_HIP_MMID_EXPERT_MMQ)";

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_q_case<GGML_TYPE_MXFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

bool ggml_cuda_mmq_scratch_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MMQ_SCRATCH_REUSE");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool mmq_select_J(const ggml_type type, const int64_t ne01, const int64_t ncols_opt, const int cc, const size_t smpbo,
        int & J_best, int & nthreads_best) {
    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);
    J_best        = 0;
    nthreads_best = 0;
    int ntiles_J_best = INT_MAX;
    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }
        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }
        const int ntiles_x = (ncols_opt + config.J - 1) / config.J;
        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            nthreads_best = config.nthreads;
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best > 0;
}

bool ggml_cuda_mmq_compute_scratch_layout(
        int cc, size_t smpbo,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        size_t & off_ids_dst, size_t & off_exp_bounds, size_t & off_q8_1, size_t & total_bytes, int & J_best) {
    if (!src0 || !src1 || !dst || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (ids != nullptr) {
        if (src1->ne[3] != 1 || src1->nb[2] % src1->nb[1] != 0 || dst->nb[2] % dst->nb[1] != 0 ||
            ids->nb[0] != ggml_element_size(ids) || dst->ne[1] != ids->ne[0]) {
            return false;
        }
    }
    const int64_t ncols_opt = ids ? src1->ne[2] : src1->ne[1];
    int nthreads_best = 0;
    if (!mmq_select_J(src0->type, src0->ne[1], ncols_opt, cc, smpbo, J_best, nthreads_best)) {
        return false;
    }
    const bool use_native_fp4 = blackwell_mma_available(cc) && (src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4);
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const size_t src1_load_chunk_size = (size_t) nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        off_ids_dst    = 0;
        off_exp_bounds = 0;
        off_q8_1       = 0;
        const size_t nbytes_q8_1 = (size_t) src1->ne[3] * src1->ne[2] * src1->ne[1] * ne10_padded * y_block_size / y_values_per_block
            + src1_q8_1_padding;
        total_bytes = GGML_PAD(nbytes_q8_1, 256);
        return true;
    }
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows   = src1->ne[2] * n_expert_used;
    const size_t  ids_dst_bytes = GGML_PAD((size_t) (ne_get_rows + J_best - 1) * sizeof(int32_t), 256);
    const size_t  exp_bytes     = GGML_PAD((size_t) (src0->ne[2] + 1) * sizeof(int32_t), 256);
    const size_t  q8_1_bytes    = GGML_PAD((size_t) src1->ne[2] * n_expert_used * ne10_padded * y_block_size / y_values_per_block
        + src1_q8_1_padding, 256);
    off_ids_dst    = 0;
    off_exp_bounds = ids_dst_bytes;
    off_q8_1       = ids_dst_bytes + exp_bytes;
    total_bytes    = off_q8_1 + q8_1_bytes;
    return true;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const bool fuse_glu) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    // DTREE-0-Q8MF-PACKED-CONSUMERS: a negative row stride tells the Q8_0 tile loader the weight is in the in-place
    // packed [tile][k-stage][64 rows][272 B] layout (2D, no ids only).
    const bool q8ip_packed = !ids && ggml_cuda_q8ip_is_stage(src0);   // stage layout only (q8wp never reaches MMQ)
    GGML_ASSERT(!q8ip_packed || (ne02 == 1 && ne03 == 1));
    if (q8ip_packed) {
        static std::atomic<int64_t> n_calls{0};
        if (n_calls.fetch_add(1) == 0) {
            GGML_LOG_INFO("ggml_cuda_q8ip: packed-layout MMQ ran (call 1, n=%lld)\n", (long long) ne11);
        }
    }
    const int64_t s01 = (q8ip_packed ? -1 : 1) * (int64_t) (src0->nb[1] / ts_src0);
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    const bool use_native_fp4 = blackwell_mma_available(cc) && (src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4);
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    // Tile width selection hoisted from mul_mat_q_switch_J so the src1 padding can be sized against it
    // (upstream fc9ce6b9d). This tree has no prec_src1 / RDNA ncols_opt: optimize against ne11 (dense) or ne12 (MoE),
    // which equals the ncols_max the old switch_J used.
    int J_best        = 0;
    int nthreads_best = 0;
    {
        const int64_t ncols_opt = ids ? ne12 : ne11;

        int ntiles_J_best = INT_MAX;

        for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
            const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc);
            if (config.type == GGML_TYPE_COUNT) {
                continue;
            }

            if (mmq_get_nbytes_shared(config, cc) > smpbo) {
                continue;
            }

            const int ntiles_x = (ncols_opt + config.J - 1) / config.J;

            if (ntiles_x < ntiles_J_best) {
                J_best = J;
                nthreads_best = config.nthreads;
                ntiles_J_best = ntiles_x;
            }
        }
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    // C26-MMQ-SCRATCH (#31898 add_scratch): check if graph_optimize reserved a shared scratch tensor for sibling MMQ / MMQ_MMID nodes
    const ggml_backend_cuda_context::mmq_scratch_plan * splan = nullptr;
    if (!fuse_glu && ctx.curr_stream_no == 0 && ctx.stream_context().concurrent_events.empty() && !ctx.mmq_scratch_map.empty()) {
        auto it = ctx.mmq_scratch_map.find(dst);
        if (it != ctx.mmq_scratch_map.end() && it->second.scratch != nullptr && it->second.scratch->data != nullptr &&
            it->second.is_mmid == (ids != nullptr) && it->second.J_best == J_best &&
            ggml_nbytes(it->second.scratch) >= it->second.total_bytes) {
            const uintptr_t s0 = (uintptr_t) it->second.scratch->data, s1p = s0 + ggml_nbytes(it->second.scratch);
            const uintptr_t d0 = (uintptr_t) dst->data,                d1p = d0 + ggml_nbytes(dst);
            if (!(s0 < d1p && d0 < s1p)) {
                splan = &it->second;
            }
        }
    }

    if (!ids) {
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1_pool;
        char * src1_q8_1_ptr = nullptr;
        bool need_quant = true;
        if (splan != nullptr && splan->off_q8_1 + nbytes_src1_q8_1 <= splan->total_bytes) {
            src1_q8_1_ptr = (char *) splan->scratch->data + splan->off_q8_1;
            if (ctx.mmq_scratch_ready.count(splan->scratch) > 0) {
                need_quant = false;
                static std::atomic<uint64_t> n_dense_hits{0};
                if (n_dense_hits.fetch_add(1) == 0) {
                    GGML_LOG_INFO("mmq_scratch_reuse: C26-MMQ-SCRATCH reused dense MMQ q8_1 (#31898 add_scratch, ne00=%lld, ne11=%lld)\n",
                        (long long) ne00, (long long) ne11);
                }
            }
        } else {
            src1_q8_1_pool.alloc(ctx.pool(), nbytes_src1_q8_1);
            src1_q8_1_ptr = src1_q8_1_pool.get();
        }

        if (need_quant) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1_d, nullptr, src1_q8_1_ptr, src0->type, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else if (fuse_glu) {
                quantize_glu_mmq_q8_1_cuda(src1, nullptr, src1_q8_1_ptr, src0->type, ne10_padded,
                                           ne11, ne12, ne13, stream);
            } else {
                quantize_mmq_q8_1_cuda(src1_d, nullptr, src1_q8_1_ptr, src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
            if (splan != nullptr) {
                ctx.mmq_scratch_ready.insert(splan->scratch);
            }
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1_ptr, nullptr, nullptr, dst_d,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ne1, J_best};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;

    ggml_cuda_pool_alloc<int32_t> ids_src1_pool;
    ggml_cuda_pool_alloc<int32_t> ids_dst_pool;
    ggml_cuda_pool_alloc<int32_t> expert_bounds_pool;
    ggml_cuda_pool_alloc<char>    src1_q8_1_pool;

    int32_t * ids_dst_ptr       = nullptr;
    int32_t * expert_bounds_ptr = nullptr;
    char *    src1_q8_1_ptr     = nullptr;
    bool      need_prep         = true;

    if (splan != nullptr && splan->off_q8_1 + nbytes_src1_q8_1 <= splan->total_bytes) {
        ids_dst_ptr       = (int32_t *) ((char *) splan->scratch->data + splan->off_ids_dst);
        expert_bounds_ptr = (int32_t *) ((char *) splan->scratch->data + splan->off_exp_bounds);
        src1_q8_1_ptr     = (char *)    splan->scratch->data + splan->off_q8_1;
        if (ctx.mmq_scratch_ready.count(splan->scratch) > 0) {
            need_prep = false;
            static std::atomic<uint64_t> n_mmid_hits{0};
            if (n_mmid_hits.fetch_add(1) == 0) {
                fprintf(stderr, "mmq_scratch_reuse: C26-MMQ-SCRATCH reused MMQ_MMID q8_1+ids_dst+expert_bounds (#31898 add_scratch, ne00=%lld, ne12=%lld, n_exp=%lld)\n",
                    (long long) ne00, (long long) ne12, (long long) ne02);
                GGML_LOG_INFO("mmq_scratch_reuse: C26-MMQ-SCRATCH reused MMQ_MMID q8_1+ids_dst+expert_bounds (#31898 add_scratch, ne00=%lld, ne12=%lld, n_exp=%lld)\n",
                    (long long) ne00, (long long) ne12, (long long) ne02);
            }
        }
    } else {
        // Preserve C21 pool allocation order & lifetime (ids_src1 -> ids_dst -> expert_bounds -> src1_q8_1)
        // when no sibling scratch plan is active so pool slots never ping-pong between ids_src1 and ids_dst.
        ids_src1_pool.alloc(ctx.pool(), ne_get_rows);
        ids_dst_pool.alloc(ctx.pool(), ne_get_rows + J_best - 1);
        expert_bounds_pool.alloc(ctx.pool(), ne02 + 1);
        src1_q8_1_pool.alloc(ctx.pool(), nbytes_src1_q8_1);
        ids_dst_ptr       = ids_dst_pool.get();
        expert_bounds_ptr = expert_bounds_pool.get();
        src1_q8_1_ptr     = src1_q8_1_pool.get();
    }

    if (need_prep) {
        if (ids_src1_pool.get() == nullptr) {
            ids_src1_pool.alloc(ctx.pool(), ne_get_rows);
        }
        int32_t * ids_src1_ptr = ids_src1_pool.get();
        // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
        // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
        const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

        {
            GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
            const int si1  = ids->nb[1] / ggml_element_size(ids);
            const int sis1 = nb12 / nb11;

            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1_ptr, ids_dst_ptr, expert_bounds_ptr,
                ne02, ne12, n_expert_used, ne11, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
            CUDA_CHECK(cudaGetLastError());
        }

        const int64_t ne11_flat = ne12*n_expert_used;
        const int64_t ne12_flat = 1;
        const int64_t ne13_flat = 1;

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;

            if (dedup_bcast) {
                // quantize each token once, scatter its block to all n_expert_used slots
                if (use_native_fp4) {
                    quantize_scatter_mmq_fp4_cuda(src1_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10,
                                            /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
                } else {
                    quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10,
                                            /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
                }
            } else if (use_native_fp4) {
                quantize_mmq_fp4_cuda(src1_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            } else if (fuse_glu) {
                quantize_glu_mmq_q8_1_cuda(src1, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10_padded,
                                           ne11_flat, ne12_flat, ne13_flat, stream);
            } else {
                quantize_mmq_q8_1_cuda(src1_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10, s11, s12, s13,
                                       ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        if (splan != nullptr) {
            ctx.mmq_scratch_ready.insert(splan->scratch);
        }
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1_ptr, ids_dst_ptr, expert_bounds_ptr, dst_d,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ne12, J_best};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        return false;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (ggml_mmid_tile_dispatch_detail::mmid_cdna2_should_use_mmq_for_experts(
                ne11, n_experts, ggml_mmid_tile_dispatch_detail::mmid_cdna2_expert_mmq_enabled())) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10) lacks native dp4a, loses to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA) {
        return n_experts > 0;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}
