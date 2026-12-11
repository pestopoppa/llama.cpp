#include "mmvq.cuh"
#include "common.cuh"
#include "mmid.cuh"

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The upper and lower bounds for the ith expert in the compact src1 tensor are stored in expert_bounds[i:i+1].
// store_global == false: original single-pass kernel (mm_ids_helper), compact indices staged in shared memory (n_tokens*4 bytes).
// store_global == true : used only when n_tokens*4 bytes exceeds smpbo (C22 MMID-TILE / MMID-UB-CEIL-2, mm_ids_helper_global).
//                        A pre-pass over ids computes nex_prev, then the same compaction scan writes each mapping straight to
//                        global memory in the same order with zero shared memory; outputs are identical to the staged path.
template <int n_expert_used_template, bool store_global>
static __device__ __forceinline__ void mm_ids_helper_impl(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, const int nids_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;
    const int expert = blockIdx.x;

    // token slots per warp lane group, padded to a power of 2 so a warp divides evenly
    constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;

    mm_ids_helper_store * store = nullptr;
    if constexpr (!store_global) {
        extern __shared__ char data_mm_ids_helper[];
        store = (mm_ids_helper_store *) data_mm_ids_helper;
    }

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int it_compact = 0; // Running index for the compact slice of this expert.

    if constexpr (store_global) {
        // Pre-pass: nex_prev must be known before any compact index can be written to global memory.
        for (int i = threadIdx.x; i < n_tokens*n_expert_used; i += warp_size) {
            const int it  = i / n_expert_used;
            const int iex = i % n_expert_used;
            nex_prev += ids[it*si1 + iex] < expert;
        }
        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
    }

    // Emits one compact entry; staged in shared memory, or written directly in the store_global path.
    auto emit = [&](const int itc, const int it, const int iex_used) {
        if constexpr (store_global) {
            ids_dst[nex_prev + itc] = it*n_expert_used + iex_used;
            if (write_inverse) {
                ids_src1[it*n_expert_used + iex_used] = nex_prev + itc;
            } else {
                ids_src1[nex_prev + itc] = it*sis1 + iex_used % nchannels_y;
            }
        } else {
            store[itc] = mm_ids_helper_store(it, iex_used);
        }
    };

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        for (int it = 0; it < n_tokens; ++it) {
            int iex_used = -1; // The index at which the expert is used, if any.
            for (int iex = threadIdx.x; iex < n_expert_used; iex += warp_size) {
                const int expert_used = ids[it*si1 + iex];
                if constexpr (!store_global) {
                    nex_prev += expert_used < expert;
                }
                if (expert_used == expert) {
                    iex_used = iex;
                }
            }

            if (iex_used != -1) {
                emit(it_compact, it, iex_used);
            }

            if (warp_reduce_any<warp_size>(iex_used != -1)) {
                it_compact++;
            }
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        for (int it0 = 0; it0 < n_tokens; it0 += warp_size/neu_padded) {
            const int it = it0 + threadIdx.x / neu_padded;

            const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.
            const int expert_used = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                ids[it*si1 + iex] : INT_MAX;
            const int iex_used = expert_used == expert ? iex : -1;
            if constexpr (!store_global) {
                nex_prev += expert_used < expert;
            }

            // Whether the threads at this token position have used the expert:
            const int it_compact_add_self = warp_reduce_any<neu_padded>(iex_used != -1);

            // Do a scan over threads at lower token positions in warp to get the correct index for writing data:
            int it_compact_add_lower = 0;
#pragma unroll
            for (int offset = neu_padded; offset < warp_size; offset += neu_padded) {
                const int tmp = __shfl_up_sync(0xFFFFFFFF, it_compact_add_self, offset, warp_size);
                if (threadIdx.x >= static_cast<unsigned int>(offset)) {
                    it_compact_add_lower += tmp;
                }
            }

            if (iex_used != -1) {
                emit(it_compact + it_compact_add_lower, it, iex_used);
            }

            // The thread with the highest index in the warp always has the sum over the whole warp, use it to increment all threads:
            it_compact += __shfl_sync(0xFFFFFFFF, it_compact_add_lower + it_compact_add_self, warp_size - 1, warp_size);
        }
    }
    if constexpr (!store_global) {
        nex_prev = warp_reduce_sum<warp_size>(nex_prev);

        for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
            const mm_ids_helper_store store_it = store[itc];
            const int it       = store_it.it();
            const int iex_used = store_it.iex_used();
            ids_dst[nex_prev + itc] = it*n_expert_used + iex_used;
            // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
            if (write_inverse) {
                ids_src1[it*n_expert_used + iex_used] = nex_prev + itc;
            } else {
                ids_src1[nex_prev + itc] = it*sis1 + iex_used % nchannels_y;
            }
        }
    }

    if (expert == 0 && nids_dst > 0) {
        init_negative_mmid_maps(ids, ids_src1, ids_dst, n_tokens*n_expert_used,
            n_expert_used, si1, write_inverse, nex_prev, nids_dst);
    }

    if (threadIdx.x != 0) {
        return;
    }

    expert_bounds[expert] = nex_prev;

    if (expert < static_cast<int>(gridDim.x) - 1) {
        return;
    }

    expert_bounds[gridDim.x] = nex_prev + it_compact;
}

// Preserve original mangled symbol names & codegen for all n_tokens <= smpbo/4.
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, const int nids_dst) {
    mm_ids_helper_impl<n_expert_used_template, false>(
        ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse, nids_dst);
}

// Global-memory sibling launched only when n_tokens * sizeof(mm_ids_helper_store) > smpbo (MMID-UB-CEIL-2).
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper_global(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, const int nids_dst) {
    mm_ids_helper_impl<n_expert_used_template, true>(
        ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse, nids_dst);
}

static const char mmid_ub_ceil_build_marker[] __attribute__((used)) =
    "ggml-cuda: MMID-UB-CEIL-2 global-memory mm_ids_helper_global above smpbo (C22 MMID-TILE)";

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream, const int nids_dst) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t nbytes_shared = n_tokens*sizeof(mm_ids_helper_store);
    if (nbytes_shared <= smpbo) {
        // Unchanged path for every n_tokens that fit (n_tokens <= smpbo/4, 16384 on MI210).
        CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_helper<n_expert_used_template>, smpbo);
        mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
            (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse, nids_dst);
    } else {
        // Above the shared-memory ceiling: two-pass, global-memory mapping, zero shared memory.
        mm_ids_helper_global<n_expert_used_template><<<num_blocks, block_size, 0, stream>>>
            (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse, nids_dst);
    }
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream, const int nids_dst) {
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream, nids_dst);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream, nids_dst);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream, nids_dst);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream, nids_dst);
            break;
        case 10:
            launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream, nids_dst);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream, nids_dst);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream, nids_dst);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream, nids_dst);
            break;
    }
}

// ====================================================================================================
// INK2-V3 CDNA2 Expert-Grouped Packed-Tail Compact WPR MUL_MAT_ID (GGML_HIP_MMID_COMPACT_WPR)
// ====================================================================================================

static const char mmid_compact_pairs_build_marker[] __attribute__((used)) =
    "ggml-cuda: INK2-MMID-COMPACT-PAIRS-V3 2048B LDS G=4 bitmask compaction (GGML_HIP_MMID_COMPACT_WPR)";

int ggml_cuda_mmid_compact_wpr_mode() {
    static const int mode = [] {
        return ggml_mmid_compact_detail::parse_compact_wpr_mode_env(std::getenv("GGML_HIP_MMID_COMPACT_WPR"));
    }();
    return mode;
}

bool ggml_cuda_mmid_compact_wpr_enabled() {
#if defined(GGML_USE_HIP)
    return ggml_cuda_mmid_compact_wpr_mode() > 0;
#else
    return false;
#endif
}

static bool ggml_cuda_mmid_nvfp4_wpr_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_HIP_NVFP4_WPR");
        return (e == nullptr || e[0] == '\0') ? true : (std::atoi(e) != 0);
    }();
    return enabled;
}

bool ggml_cuda_mmid_compact_wpr_applies(
        const ggml_type type,
        const int64_t   ne00,
        const int64_t   n_experts,
        const int64_t   n_tokens,
        const int       cc) {
#if defined(GGML_USE_HIP)
    if (cc != GGML_CUDA_CC_CDNA2) {
        return false;
    }
    if (type == GGML_TYPE_NVFP4 && !ggml_cuda_mmid_nvfp4_wpr_enabled()) {
        return false;
    }
    return ggml_mmid_compact_detail::compact_wpr_plan_applies(
        type, ne00, n_experts, n_tokens, ggml_cuda_mmid_compact_wpr_mode());
#else
    GGML_UNUSED_VARS(type, ne00, n_experts, n_tokens, cc);
    return false;
#endif
}

int ggml_cuda_mmid_compact_fuse_mode() {
#if defined(GGML_USE_HIP)
    static const char k_compact_fuse_tune_marker[] __attribute__((used)) =
        "ggml-cuda: WAVE5-DEFAULT-GATING-TUNE GGML_HIP_MMID_COMPACT_FUSE auto>=4 / 0=off / 1=all";
    static const int mode = [] {
        const int m = ggml_mmid_compact_detail::parse_compact_fuse_mode_env(std::getenv("GGML_HIP_MMID_COMPACT_FUSE"));
        GGML_LOG_INFO("%s: GGML_HIP_MMID_COMPACT_FUSE mode=%d (%s)\n", __func__, m, k_compact_fuse_tune_marker);
        return m;
    }();
    return mode;
#else
    return MMID_COMPACT_FUSE_OFF;
#endif
}

bool ggml_cuda_mmid_compact_fuse_enabled() {
    return ggml_cuda_mmid_compact_fuse_mode() != MMID_COMPACT_FUSE_OFF;
}

bool ggml_cuda_mmid_compact_wpr_fusion_applies(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        const int cc,
        const int warp_size) {
#if defined(GGML_USE_HIP)
    if (cc != GGML_CUDA_CC_CDNA2 || warp_size != 64 ||
        src0 == nullptr || src1 == nullptr || dst == nullptr || fusion == nullptr || fusion->clamp_limit != 0.0f) {
        return false;
    }
    if (src0->type == GGML_TYPE_NVFP4 && !ggml_cuda_mmid_nvfp4_wpr_enabled()) {
        return false;
    }
    if (fusion->x_scale != nullptr &&
        (src0->type != GGML_TYPE_NVFP4 || fusion->x_scale->type != GGML_TYPE_F32 ||
         !ggml_is_contiguous(fusion->x_scale) || ggml_nelements(fusion->x_scale) != src0->ne[2])) {
        return false;
    }
    if (fusion->gate != nullptr &&
        (fusion->gate->type != src0->type || !ggml_are_same_stride(fusion->gate, src0))) {
        return false;
    }
    if (fusion->x_bias != nullptr &&
        (fusion->x_bias->type != GGML_TYPE_F32 ||
         fusion->x_bias->ne[0] != dst->ne[0] || fusion->x_bias->ne[1] != src0->ne[2])) {
        return false;
    }
    if (fusion->gate_bias != nullptr &&
        (fusion->gate_bias->type != GGML_TYPE_F32 ||
         fusion->gate_bias->ne[0] != dst->ne[0] || fusion->gate_bias->ne[1] != src0->ne[2])) {
        return false;
    }
    return ggml_mmid_compact_detail::compact_wpr_fusion_plan_applies(
        src0->type, src0->ne[0], src0->ne[2], dst->ne[2], dst->ne[1],
        src0->ne[3], src1->ne[3], dst->ne[3],
        ggml_cuda_mmid_compact_wpr_mode(),
        ggml_cuda_mmid_compact_fuse_mode(),
        fusion->gate       != nullptr,
        fusion->x_bias     != nullptr,
        fusion->gate_bias  != nullptr,
        fusion->x_scale    != nullptr,
        fusion->gate_scale != nullptr,
        fusion->glu_op);
#else
    GGML_UNUSED_VARS(src0, src1, dst, fusion, cc, warp_size);
    return false;
#endif
}

void ggml_cuda_mmid_compact_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
#if defined(GGML_USE_HIP)
    if (ctx.mmid_compact_buf != nullptr || cgraph == nullptr || (!ggml_cuda_mmid_compact_wpr_enabled() && !ggml_cuda_q4_moe_w39_mode())) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_CDNA2) {
        return;
    }
    const int wpr_mode  = ggml_cuda_mmid_compact_wpr_mode();
    const int fuse_mode = ggml_cuda_mmid_compact_fuse_mode();
    bool needed = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const ggml_tensor * src0 = node->src[0];
            const ggml_tensor * src1 = node->src[1];
            if (src0 != nullptr && src1 != nullptr &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                src0->ne[3] == 1 && src1->ne[3] == 1 && node->ne[3] == 1 &&
                ((ggml_cuda_q4_moe_w39_mode() && node->ne[2] >= 2 && node->ne[2] <= 8 &&
                  (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_IQ4_XS)) ||
                 ggml_cuda_mmid_compact_wpr_applies(src0->type, src0->ne[0], src0->ne[2], node->ne[2], cc) ||
                 ggml_mmid_compact_detail::compact_wpr_fusion_node_eligible(
                     src0->type, src0->ne[0], src0->ne[2], node->ne[2], node->ne[1], wpr_mode, fuse_mode))) {
                needed = true;
                break;
            }
        }
    }
    if (!needed) {
        return;
    }
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaMalloc(&ctx.mmid_compact_buf, MMID_COMPACT_PERSISTENT_BYTES));
#else
    GGML_UNUSED_VARS(ctx, cgraph);
#endif
}

__launch_bounds__(64, 1)
static __global__ void mmid_compact_pairs_kernel(
        const int32_t * __restrict__ ids,
        mmid_compact_pair * __restrict__ pairs,
        uint32_t * __restrict__ n_pairs_out,
        const int n_experts,
        const int n_tokens,
        const int n_expert_used,
        const int ids_stride,
        const int max_pairs) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int warp_size = 64;
    const int lane = static_cast<int>(threadIdx.x);
    __shared__ mmid_compact_lds_state lds;

    for (int e = lane; e < n_experts; e += warp_size) {
        lds.expert_mask[e] = 0u;
    }
    __syncthreads();

    const int n_entries = n_tokens * n_expert_used;
    for (int p = lane; p < n_entries; p += warp_size) {
        const int tok  = p / n_expert_used;
        const int slot = p % n_expert_used;
        const int e    = ids[tok * ids_stride + slot];
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(n_experts)) {
            atomicOr(&lds.expert_mask[e], 1u << static_cast<uint32_t>(tok));
        }
    }
    __syncthreads();

    uint32_t pair_base = 0u;
    for (int e0 = 0; e0 < n_experts; e0 += warp_size) {
        const int      e           = e0 + lane;
        const uint32_t mask        = (e < n_experts) ? lds.expert_mask[e] : 0u;
        const uint32_t cnt         = static_cast<uint32_t>(__popc(mask));
        const uint32_t np          = (cnt + MMID_COMPACT_GROUP_MAX - 1u) / MMID_COMPACT_GROUP_MAX;
        const uint32_t inc         = warp_prefix_inclusive_sum<uint32_t, warp_size>(np);
        const uint32_t total_chunk = __shfl_sync(0xffffffffu, inc, warp_size - 1, warp_size);

        if (mask != 0u) {
            uint32_t pair_idx = pair_base + (inc - np);
            uint32_t rem      = mask;
            while (rem != 0u) {
                mmid_compact_pair out_pair;
                out_pair.expert_id  = e;
                out_pair.token_mask = 0u;
                out_pair._pad       = 0u;
                uint32_t c = 0u;
#pragma unroll
                for (int k = 0; k < MMID_COMPACT_GROUP_MAX; ++k) {
                    if (rem != 0u) {
                        const uint32_t tok = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                        rem &= rem - 1u;
                        out_pair.token_mask |= (1u << tok);
                        uint32_t matched_slot = 0u;
                        const int32_t * row_ids = ids + tok * ids_stride;
                        for (int s = 0; s < n_expert_used; ++s) {
                            if (row_ids[s] == e) {
                                matched_slot = static_cast<uint32_t>(s);
                                break;
                            }
                        }
                        out_pair.entries[k] = mmid_compact_pack_entry(tok, matched_slot);
                        ++c;
                    } else {
                        out_pair.entries[k] = 0u;
                    }
                }
                out_pair.count = c;
                if (pair_idx < static_cast<uint32_t>(max_pairs)) {
                    pairs[pair_idx] = out_pair;
                }
                ++pair_idx;
            }
        }
        pair_base += total_chunk;
    }

    if (lane == 0) {
        *n_pairs_out = pair_base;
    }
#else
    GGML_UNUSED_VARS(ids, pairs, n_pairs_out, n_experts, n_tokens, n_expert_used, ids_stride, max_pairs);
    NO_DEVICE_CODE;
#endif
}

// WAVE11-MMID-COMPACT-FAST: 256-thread zero-rescan variant. Phase 1 records slot per (tok, expert) in LDS so Phase 2
// never re-reads `ids` (unless duplicate expert ids within a token row are detected -> legacy first-match rescan).
__launch_bounds__(256, 1)
static __global__ void mmid_compact_pairs_kernel_v2(
        const int32_t * __restrict__ ids,
        mmid_compact_pair * __restrict__ pairs,
        uint32_t * __restrict__ n_pairs_out,
        const int n_experts,
        const int n_tokens,
        const int n_expert_used,
        const int ids_stride,
        const int max_pairs) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    constexpr int warp_size = 64;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & (warp_size - 1);
    const int wave = tid >> 6;
    __shared__ uint32_t expert_mask[MMID_COMPACT_MAX_EXPERTS];
    __shared__ uint8_t  slot_lut[MMID_COMPACT_MAX_TOKENS][MMID_COMPACT_MAX_EXPERTS];
    __shared__ uint32_t wave_tot[4];
    __shared__ uint32_t has_dup;

    for (int e = tid; e < n_experts; e += 256) {
        expert_mask[e] = 0u;
    }
    if (tid == 0) {
        has_dup = 0u;
    }
    __syncthreads();

    const int n_entries = n_tokens * n_expert_used;
    for (int p = tid; p < n_entries; p += 256) {
        const int tok  = p / n_expert_used;
        const int slot = p - tok * n_expert_used;
        const int e    = ids[tok * ids_stride + slot];
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(n_experts)) {
            const uint32_t bit = 1u << static_cast<uint32_t>(tok);
            const uint32_t old = atomicOr(&expert_mask[e], bit);
            if (old & bit) {
                has_dup = 1u;
            }
            slot_lut[tok][e] = static_cast<uint8_t>(slot);
        }
    }
    __syncthreads();
    const bool dup = has_dup != 0u;

    uint32_t pair_base = 0u;
    for (int e0 = 0; e0 < n_experts; e0 += 256) {
        const int      e    = e0 + tid;
        const uint32_t mask = (e < n_experts) ? expert_mask[e] : 0u;
        const uint32_t cnt  = static_cast<uint32_t>(__popc(mask));
        const uint32_t np   = (cnt + MMID_COMPACT_GROUP_MAX - 1u) / MMID_COMPACT_GROUP_MAX;
        const uint32_t inc  = warp_prefix_inclusive_sum<uint32_t, warp_size>(np);
        if (lane == warp_size - 1) {
            wave_tot[wave] = inc;
        }
        __syncthreads();
        uint32_t woff = 0u;
        uint32_t chunk_total = 0u;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t t = wave_tot[w];
            woff        += (w < wave) ? t : 0u;
            chunk_total += t;
        }

        if (mask != 0u) {
            uint32_t pair_idx = pair_base + woff + (inc - np);
            uint32_t rem      = mask;
            while (rem != 0u) {
                mmid_compact_pair out_pair;
                out_pair.expert_id  = e;
                out_pair.token_mask = 0u;
                out_pair._pad       = 0u;
                uint32_t c = 0u;
#pragma unroll
                for (int k = 0; k < MMID_COMPACT_GROUP_MAX; ++k) {
                    if (rem != 0u) {
                        const uint32_t tok = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                        rem &= rem - 1u;
                        out_pair.token_mask |= (1u << tok);
                        uint32_t matched_slot = 0u;
                        if (!dup) {
                            matched_slot = slot_lut[tok][e];
                        } else {
                            const int32_t * row_ids = ids + tok * ids_stride;
                            for (int s = 0; s < n_expert_used; ++s) {
                                if (row_ids[s] == e) {
                                    matched_slot = static_cast<uint32_t>(s);
                                    break;
                                }
                            }
                        }
                        out_pair.entries[k] = mmid_compact_pack_entry(tok, matched_slot);
                        ++c;
                    } else {
                        out_pair.entries[k] = 0u;
                    }
                }
                out_pair.count = c;
                if (pair_idx < static_cast<uint32_t>(max_pairs)) {
                    pairs[pair_idx] = out_pair;
                }
                ++pair_idx;
            }
        }
        pair_base += chunk_total;
        __syncthreads(); // protect wave_tot before next chunk overwrites it
    }

    if (tid == 0) {
        *n_pairs_out = pair_base;
    }
#else
    GGML_UNUSED_VARS(ids, pairs, n_pairs_out, n_experts, n_tokens, n_expert_used, ids_stride, max_pairs);
    NO_DEVICE_CODE;
#endif
}

static bool ggml_cuda_mmid_compact_fast_enabled() {
    static const bool v = [] {
        const char * s = std::getenv("GGML_HIP_MMID_COMPACT_FAST");
        return s == nullptr || std::atoi(s) != 0;
    }();
    return v;
}

void ggml_cuda_launch_mmid_compact_pairs(
        const int32_t * ids, mmid_compact_pair * pairs, uint32_t * n_pairs,
        const int n_experts, const int n_tokens, const int n_expert_used, const int ids_stride, const int max_pairs,
        cudaStream_t stream) {
    GGML_ASSERT(n_experts > 0 && n_experts <= MMID_COMPACT_MAX_EXPERTS);
    GGML_ASSERT(n_tokens > 0 && n_tokens <= MMID_COMPACT_MAX_TOKENS);
    GGML_ASSERT(n_expert_used > 0 && n_expert_used <= 65535);
    GGML_ASSERT(max_pairs > 0 && max_pairs <= MMID_COMPACT_HARD_MAX_PAIRS);
    const dim3 grid(1, 1, 1);
    if (ggml_cuda_mmid_compact_fast_enabled() && n_experts <= 512 && n_tokens <= 32 && n_expert_used <= 255) {
        mmid_compact_pairs_kernel_v2<<<grid, dim3(256, 1, 1), 0, stream>>>(
            ids, pairs, n_pairs, n_experts, n_tokens, n_expert_used, ids_stride, max_pairs);
        return;
    }
    const dim3 block(64, 1, 1);
    mmid_compact_pairs_kernel<<<grid, block, 0, stream>>>(
        ids, pairs, n_pairs, n_experts, n_tokens, n_expert_used, ids_stride, max_pairs);
}

bool ggml_cuda_mmid_compact_get_pairs(
        ggml_backend_cuda_context & ctx, const ggml_tensor * ids,
        const int n_experts, const int n_tokens, const int n_expert_used, const int ids_stride,
        ggml_cuda_pool_alloc<char> & fallback, cudaStream_t stream,
        const mmid_compact_pair ** pairs_out, const uint32_t ** n_pairs_out, int * max_pairs_out) {
    if (n_experts <= 0 || n_experts > MMID_COMPACT_MAX_EXPERTS || n_tokens <= 0 || n_tokens > MMID_COMPACT_MAX_TOKENS ||
            n_expert_used <= 0 || n_expert_used > 65535) {
        return false;
    }
    const int max_pairs = mmid_compact_max_pairs(n_experts, n_tokens, n_expert_used);
    if (max_pairs <= 0 || max_pairs > MMID_COMPACT_HARD_MAX_PAIRS) {
        return false;
    }

    void * buf = ctx.mmid_compact_buf;
    bool using_persistent = (buf != nullptr);
    if (!using_persistent) {
        bool capturing = false;
#ifdef USE_CUDA_GRAPH
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
        capturing = cap != cudaStreamCaptureStatusNone;
#endif
        if (!capturing) {
            if (cudaMalloc(&ctx.mmid_compact_buf, MMID_COMPACT_PERSISTENT_BYTES) == cudaSuccess) {
                buf = ctx.mmid_compact_buf;
                using_persistent = true;
            } else {
                (void) cudaGetLastError();
                ctx.mmid_compact_buf = nullptr;
            }
        }
        if (buf == nullptr) {
            buf = fallback.alloc(MMID_COMPACT_PERSISTENT_BYTES);
        }
    }

    mmid_compact_pair * pairs_ptr   = reinterpret_cast<mmid_compact_pair *>(buf);
    uint32_t          * n_pairs_ptr = reinterpret_cast<uint32_t *>(
        reinterpret_cast<char *>(buf) + static_cast<size_t>(MMID_COMPACT_HARD_MAX_PAIRS) * sizeof(mmid_compact_pair));

    const bool cache_hit = using_persistent &&
        ctx.mmid_compact_key        == ids &&
        ctx.mmid_compact_data       == ids->data &&
        ctx.mmid_compact_strm       == stream &&
        ctx.mmid_compact_epoch      == ctx.graph_compute_epoch &&
        ctx.mmid_compact_n_experts  == n_experts &&
        ctx.mmid_compact_n_tokens   == n_tokens &&
        ctx.mmid_compact_n_used     == n_expert_used &&
        ctx.mmid_compact_ids_stride == ids_stride &&
        ctx.mmid_compact_max_pairs  == max_pairs;

    if (!cache_hit) {
        ggml_cuda_launch_mmid_compact_pairs(
            (const int32_t *) ids->data, pairs_ptr, n_pairs_ptr,
            n_experts, n_tokens, n_expert_used, ids_stride, max_pairs, stream);
        if (using_persistent) {
            ctx.mmid_compact_key        = ids;
            ctx.mmid_compact_data       = ids->data;
            ctx.mmid_compact_strm       = stream;
            ctx.mmid_compact_epoch      = ctx.graph_compute_epoch;
            ctx.mmid_compact_n_experts  = n_experts;
            ctx.mmid_compact_n_tokens   = n_tokens;
            ctx.mmid_compact_n_used     = n_expert_used;
            ctx.mmid_compact_ids_stride = ids_stride;
            ctx.mmid_compact_max_pairs  = max_pairs;
        }
    }
    *pairs_out     = pairs_ptr;
    *n_pairs_out   = n_pairs_ptr;
    *max_pairs_out = max_pairs;
    return true;
}
