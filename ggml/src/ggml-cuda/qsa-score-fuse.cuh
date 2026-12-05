#pragma once

// WAVE 28D (GGML_HIP_QSA_SCORE_FUSE, default ON; =0 disables): fused QSA lightning-indexer scoring for qwen4exp
// (src/models/qwen4exp.cpp build_qsa_top_k, 1 <= n_tps <= 8, blk_bias path). Replaces the 13-node chain
//
//   MUL_MAT(pooled_K[128,B,S], Q[128,H,S]) -> RESHAPE -> UNARY(RELU) -> PERMUTE -> CONT -> SUM_ROWS -> RESHAPE
//   -> ADD(blk_bias[B,1,S]) -> RESHAPE -> GET_ROWS(cell_blk[n_kv,S]) -> RESHAPE -> RESHAPE(mask_f32) -> ADD
//
// (8 kernel launches) by 2 launches:
//   k1 qsa_score_blk: one 32-lane half-wave per block row; pooled_K streamed once with float4 loads, Q held in VGPRs,
//                     4 head dots -> ReLU -> ((h0+h1)+h2)+h3 -> + bias -> pool scratch [B,S] (no [H,B] HBM round-trip)
//   k2 qsa_score_expand: out[c,s] = scratch[cell_blk[c,s], s] + mask[c,s]
// A single launch is not used: cell->block is an arbitrary map and recomputing the dot per cell costs r x the work.
//
// Numerics: ReLU, head-sum order, bias add and mask add are identical to the unfused ops. The 128-term dot uses a
// different summation order than mul_mat (lane-partial + xor butterfly), so scores differ in the last ulp(s);
// not bit-exact vs the unfused graph -> gate on top_k-set agreement / KLD vs A/A floor before promotion.

#include "common.cuh"

#if defined(GGML_USE_HIP)

#define QSA_SF_D   128   // idx_dim
#define QSA_SF_H   4     // n_idx_h
#define QSA_SF_WG  256   // 8 rows per WG (2 per wave64)

static __global__ void __launch_bounds__(QSA_SF_WG)
qsa_score_blk_kernel(const float * __restrict__ K, const float * __restrict__ Q, const float * __restrict__ bias,
                     float * __restrict__ scr, const int B, const int T,
                     const int64_t k_s1, const int64_t k_s2,          // pooled_K row/stream strides (floats)
                     const int64_t q_s1, const int64_t q_s2,          // Q head/stream strides (floats)
                     const int64_t b_s1, const int64_t b_s2) {                            // bias stream stride (floats)
    const int s    = blockIdx.y;
    const int t    = blockIdx.z;
    const int lane = threadIdx.x & 31;                                // 32 lanes x float4 = 128 floats
    const int b    = blockIdx.x*(QSA_SF_WG/32) + (threadIdx.x >> 5);

    float4 q[QSA_SF_H];
#pragma unroll
    for (int h = 0; h < QSA_SF_H; ++h) {
        q[h] = reinterpret_cast<const float4 *>(Q + s*q_s2 + (t*QSA_SF_H + h)*q_s1)[lane];
    }
    if (b >= B) {
        return;    // half-wave uniform; no barriers below
    }
    const float4 k = reinterpret_cast<const float4 *>(K + s*k_s2 + (int64_t) b*k_s1)[lane];

    float d[QSA_SF_H];
#pragma unroll
    for (int h = 0; h < QSA_SF_H; ++h) {
        d[h] = k.x*q[h].x + k.y*q[h].y + k.z*q[h].z + k.w*q[h].w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            d[h] += __shfl_xor(d[h], off, 32);
        }
    }
    if (lane == 0) {
        float acc = fmaxf(d[0], 0.0f);
#pragma unroll
        for (int h = 1; h < QSA_SF_H; ++h) {
            acc = __fadd_rn(acc, fmaxf(d[h], 0.0f));
        }
        scr[((int64_t) s*T + t)*B + b] = __fadd_rn(acc, bias[s*b_s2 + t*b_s1 + b]);
    }
}

static __global__ void __launch_bounds__(256)
qsa_score_expand_kernel(const float * __restrict__ scr, const int32_t * __restrict__ cell_blk,
                        const float * __restrict__ mask, float * __restrict__ dst, const int B, const int n_kv,
                        const int T, const int64_t cb_s1, const int64_t m_s1, const int64_t m_s2,
                        const int64_t d_s1, const int64_t d_s2) {
    const int s = blockIdx.y;
    const int t = blockIdx.z;
    const int c = blockIdx.x*256 + threadIdx.x;
    if (c >= n_kv) {
        return;
    }
    const int32_t blk = cell_blk[s*cb_s1 + c];
    dst[s*d_s2 + t*d_s1 + c] = __fadd_rn(scr[((int64_t) s*T + t)*B + blk], mask[s*m_s2 + t*m_s1 + c]);
}

// Graph-side matcher. Returns extra nodes consumed, or 0 if the chain does not match.
static int ggml_cuda_try_qsa_score_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
                                         const ggml_tensor * key = nullptr, bool check_only = false) {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_QSA_SCORE_FUSE");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!on || i + 13 > cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    ggml_tensor ** n = cgraph->nodes + i;
    const ggml_tensor * Q = n[0]->src[1];
    const int64_t T = Q->ne[1]/QSA_SF_H;
    if (T < 1 || T > 8 || Q->ne[1] != T*QSA_SF_H) {
        return 0;
    }
    const bool batched = T > 1;
    const int N = batched ? 15 : 13;
    const int gi = batched ? 10 : 9;
    const int mi = N - 2;
    if (i + N > cgraph->n_nodes) {
        return 0;
    }
    int idxs[14];
    ggml_op ops[14];
    const ggml_op prefix[] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_PERMUTE,
        GGML_OP_CONT, GGML_OP_SUM_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD };
    const ggml_op single[] = { GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE };
    const ggml_op batch[] = { GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_PERMUTE, GGML_OP_CONT };
    for (int j = 0; j < N - 2; ++j) {
        idxs[j] = i + j;
        ops[j] = j < 8 ? prefix[j] : (batched ? batch[j - 8] : single[j - 8]);
    }
    idxs[N - 2] = i + N - 1;
    ops[N - 2] = GGML_OP_ADD;
    const int outs[] = { i + N - 1 };
    if (n[mi]->op != GGML_OP_RESHAPE || (n[mi]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i + mi) != 1 ||
        !ggml_can_fuse_subgraph_ext(cgraph, idxs, N - 1, ops, outs, 1)) {
        return 0;
    }
    ggml_tensor * mm = n[0], * relu = n[2], * add_b = n[7], * gr = n[gi], * mrs = n[mi], * out = n[N - 1];
    // exact data-flow chain (no side inputs other than K, Q, bias, cell_blk, mask)
    if (n[1]->src[0] != mm || relu->src[0] != n[1] || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU ||
        n[3]->src[0] != relu || n[4]->src[0] != n[3] || n[5]->src[0] != n[4] || n[6]->src[0] != n[5] ||
        add_b->src[0] != n[6] || out->src[0] != n[mi - 1] || out->src[1] != mrs) {
        return 0;
    }
    for (int j = 8; j < mi; ++j) {
        if (n[j]->src[0] != n[j - 1]) {
            return 0;
        }
    }
    const auto swap01 = [](const ggml_tensor * p) {
        const int32_t axes[] = { 1, 0, 2, 3 };
        return memcmp(p->op_params, axes, sizeof(axes)) == 0;
    };
    if (!swap01(n[3]) || (batched && (!swap01(n[8]) || !swap01(n[11])))) {
        return 0;
    }
    const ggml_tensor * K = key ? key : mm->src[0], * bias = add_b->src[1], * cb = gr->src[1], * M = mrs->src[0];
    const int64_t B = K->ne[1], S = K->ne[2], n_kv = out->ne[0];
    if (K->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
        M->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || cb->type != GGML_TYPE_I32 ||
        K->ne[0] != QSA_SF_D || Q->ne[0] != QSA_SF_D || Q->ne[2] != S ||
        K->ne[3] != 1 || Q->ne[3] != 1 || B > INT_MAX || n_kv > INT_MAX || S > 65535 ||
        n[1]->ne[0] != B || n[1]->ne[1] != QSA_SF_H || n[1]->ne[2] != T || n[1]->ne[3] != S ||
        bias->ne[0] != B || bias->ne[1] != T || bias->ne[2] != S || bias->ne[3] != 1 ||
        bias->nb[0] != sizeof(float) || bias->nb[1] % sizeof(float) ||
        cb->ne[0] != n_kv || cb->ne[1] != S || cb->ne[2] != 1 || cb->ne[3] != 1 || cb->nb[0] != sizeof(int32_t) ||
        gr->ne[0] != T || gr->ne[1] != n_kv || gr->ne[2] != S || gr->ne[3] != 1 ||
        out->ne[1] != T || out->ne[2] != S || out->ne[3] != 1 || !ggml_is_contiguous(out) ||
        mrs->ne[0] != n_kv || mrs->ne[1] != T || mrs->ne[2] != S || mrs->ne[3] != 1 ||
        mrs->nb[0] != sizeof(float) || mrs->nb[1] % sizeof(float) ||
        K->nb[0] != sizeof(float) || Q->nb[0] != sizeof(float) ||
        K->nb[1] % 16 || K->nb[2] % 16 || Q->nb[1] % 16 || Q->nb[2] % 16 ||
        (uintptr_t) K->data % 16 || (uintptr_t) Q->data % 16 ||
        bias->nb[2] % sizeof(float) || cb->nb[1] % sizeof(int32_t) || mrs->nb[2] % sizeof(float)) {
        return 0;
    }
    // out may only alias an input as an exact same-index alias (mask), never K/Q/bias/cell_blk
    const auto overlaps = [&](const ggml_tensor * t) {
        const uintptr_t a0 = (uintptr_t) out->data, a1 = a0 + ggml_nbytes(out);
        const uintptr_t b0 = (uintptr_t) t->data,   b1 = b0 + ggml_nbytes(t);
        return a0 < b1 && b0 < a1;
    };
    if (overlaps(K) || overlaps(Q) || overlaps(bias) || overlaps(cb) ||
        (overlaps(mrs) && (mrs->data != out->data || mrs->nb[1] != out->nb[1] || mrs->nb[2] != out->nb[2]))) {
        return 0;
    }
    if (B == 0 || n_kv == 0) {
        return 0;
    }

    if (check_only) {
        return N - 1;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> scr(ctx.pool(), B*T*S);

    const dim3 g1((B + QSA_SF_WG/32 - 1)/(QSA_SF_WG/32), S, T);
    qsa_score_blk_kernel<<<g1, QSA_SF_WG, 0, stream>>>(
        (const float *) K->data, (const float *) Q->data, (const float *) bias->data, scr.get(), (int) B, (int) T,
        K->nb[1]/4, K->nb[2]/4, Q->nb[1]/4, Q->nb[2]/4, bias->nb[1]/4, bias->nb[2]/4);
    const dim3 g2((n_kv + 255)/256, S, T);
    qsa_score_expand_kernel<<<g2, 256, 0, stream>>>(
        scr.get(), (const int32_t *) cb->data, (const float *) mrs->data, (float *) out->data, (int) B, (int) n_kv,
        (int) T, cb->nb[1]/4, mrs->nb[1]/4, mrs->nb[2]/4, out->nb[1]/4, out->nb[2]/4);
    CUDA_CHECK(cudaGetLastError());
    return N - 1;
}
#endif // GGML_USE_HIP
