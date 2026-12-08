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

// W36C2 (GGML_HIP_QSA_SCORE_FUSE_ALIAS, default ON, 0 disables): accept out overlapping K or Q. k1 reads all of K, Q and writes
// only pool scratch; k2 writes out and reads neither; both run on one in-order stream. bias, cell_blk and mask rules
// are unchanged.
// WAVE 37D (GGML_HIP_QSA_FUSE_W37D, qsa-indexer-fuse-plan.h): bit 1 lets out overlap bias (only k1 reads it) or cell_blk
// (k2 then reads a pool copy); bit 2 accepts the F16 -> F32 mask CPY inside the chain and runs it between k1 and k2.
// GGML_HIP_QSA_SCORE_FUSE_DEBUG (default OFF): print match / reject reason once per (layer, T, S, reason).

#include "common.cuh"
#include "cpy.cuh"
#include "qsa-indexer-fuse-plan.h"

#include <mutex>
#include <set>
#include <string>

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

static void qsa_score_fuse_log(const ggml_cgraph * cgraph, int i, const char * status) {
    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * Q = n[0]->src[1];
    // only indexer-shaped chains: MUL_MAT(128-wide) -> RESHAPE -> RELU
    if (i + 2 >= cgraph->n_nodes || Q->ne[0] != QSA_SF_D || n[1]->src[0] != n[0] || n[2]->op != GGML_OP_UNARY ||
        n[2]->src[0] != n[1] || ggml_get_unary_op(n[2]) != GGML_UNARY_OP_RELU) {
        return;
    }
    // n[6] is "indexer_score-<il>"
    const char * name = i + 6 < cgraph->n_nodes ? n[6]->name : n[0]->name;
    char line[256];
    snprintf(line, sizeof(line), "%s T=%d S=%d: %s", name, (int) (Q->ne[1]/QSA_SF_H), (int) Q->ne[2], status);
    static std::mutex mtx;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lock(mtx);
    if (seen.insert(line).second) {
        GGML_LOG_WARN("qsa_score_fuse: %s\n", line);
    }
}

// Graph-side matcher. Returns extra nodes consumed, or 0 if the chain does not match.
static int ggml_cuda_try_qsa_score_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
                                         const ggml_tensor * key = nullptr, bool check_only = false) {
    static const bool on = [] {
        const char * e = getenv("GGML_HIP_QSA_SCORE_FUSE");
        return e == nullptr || atoi(e) != 0;
    }();
    static const bool alias_ok = [] {
        const char * e = getenv("GGML_HIP_QSA_SCORE_FUSE_ALIAS");
        return e == nullptr || atoi(e) != 0;
    }();
    static const bool debug = [] {
        const char * e = getenv("GGML_HIP_QSA_SCORE_FUSE_DEBUG");
        return e != nullptr && atoi(e) != 0;
    }();
    if (!on || cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    // planner probes (check_only) are silent; the eval-time call reports
    const auto reject = [&](const char * why) {
        if (debug && !check_only) {
            qsa_score_fuse_log(cgraph, i, (std::string("reject: ") + why).c_str());
        }
        return 0;
    };
    if (i + 13 > cgraph->n_nodes) {
        return reject("chain exceeds node bound");
    }
    ggml_tensor ** n = cgraph->nodes + i;
    const ggml_tensor * Q = n[0]->src[1];
    const int64_t T = Q->ne[1]/QSA_SF_H;
    if (T < 1 || T > 8 || Q->ne[1] != T*QSA_SF_H) {
        return reject("T outside 1..8");
    }
    const bool batched = T > 1;
    int N = batched ? 15 : 13;
    const int gi = batched ? 10 : 9;
    const int base_mi = N - 2;      // the nodes before the mask tail
    int mi = base_mi;               // the mask RESHAPE
    if (i + N > cgraph->n_nodes) {
        return reject("chain exceeds node bound");
    }
    ggml_tensor * cast = nullptr;
    if ((ggml_qsa_w37d() & 2) && n[base_mi]->op == GGML_OP_CPY) {
        cast = n[base_mi];
        mi = base_mi + 1;
        N += 1;
        if (i + N > cgraph->n_nodes) {
            return reject("chain exceeds node bound");
        }
    }
    int idxs[14];
    ggml_op ops[14];
    const ggml_op prefix[] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_PERMUTE,
        GGML_OP_CONT, GGML_OP_SUM_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD };
    const ggml_op single[] = { GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE };
    const ggml_op batch[] = { GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_PERMUTE, GGML_OP_CONT };
    for (int j = 0; j < base_mi; ++j) {
        idxs[j] = i + j;
        ops[j] = j < 8 ? prefix[j] : (batched ? batch[j - 8] : single[j - 8]);
    }
    idxs[base_mi] = i + N - 1;
    ops[base_mi] = GGML_OP_ADD;
    const int outs[] = { i + N - 1 };
    if (n[mi]->op != GGML_OP_RESHAPE) {
        return reject((std::string("mask node is ") + ggml_op_name(n[mi]->op) + ", not RESHAPE").c_str());
    }
    if ((n[mi]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i + mi) != 1 ||
        !ggml_can_fuse_subgraph_ext(cgraph, idxs, base_mi + 1, ops, outs, 1)) {
        return reject("can_fuse_subgraph (op order / external use / output flag)");
    }
    ggml_tensor * mm = n[0], * relu = n[2], * add_b = n[7], * gr = n[gi], * mrs = n[mi], * out = n[N - 1];
    // exact data-flow chain (no side inputs other than K, Q, bias, cell_blk, mask)
    if (n[1]->src[0] != mm || relu->src[0] != n[1] || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU ||
        n[3]->src[0] != relu || n[4]->src[0] != n[3] || n[5]->src[0] != n[4] || n[6]->src[0] != n[5] ||
        add_b->src[0] != n[6] || out->src[0] != n[base_mi - 1] || out->src[1] != mrs) {
        return reject("data flow");
    }
    for (int j = 8; j < base_mi; ++j) {
        if (n[j]->src[0] != n[j - 1]) {
            return reject("data flow after bias add");
        }
    }
    const auto swap01 = [](const ggml_tensor * p) {
        const int32_t axes[] = { 1, 0, 2, 3 };
        return memcmp(p->op_params, axes, sizeof(axes)) == 0;
    };
    if (!swap01(n[3]) || (batched && (!swap01(n[8]) || !swap01(n[11])))) {
        return reject("permute axes");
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
        return reject("type / shape / stride / alignment");
    }
    if (cast && !ggml_qsa_idxfuse_detail::mask_cast(cast, mrs, n, N)) {
        return reject("mask cast");
    }
    // out may only alias an input as an exact same-index alias (mask), never bias/cell_blk unless W37D, nor K/Q unless W36C2
    const auto overlaps = [&](const ggml_tensor * t) {
        const uintptr_t a0 = (uintptr_t) out->data, a1 = a0 + ggml_nbytes(out);
        const uintptr_t b0 = (uintptr_t) t->data,   b1 = b0 + ggml_nbytes(t);
        return a0 < b1 && b0 < a1;
    };
    const bool kq_alias = overlaps(K) || overlaps(Q);
    const bool late_ok  = (ggml_qsa_w37d() & 1) != 0;
    const bool cb_alias = overlaps(cb);
    if ((!alias_ok && kq_alias) || (!late_ok && (overlaps(bias) || cb_alias)) ||
        (overlaps(mrs) && (mrs->data != out->data || mrs->nb[1] != out->nb[1] || mrs->nb[2] != out->nb[2]))) {
        return reject((std::string("out overlaps") + (overlaps(K) ? " K" : "") + (overlaps(Q) ? " Q" : "") +
            (overlaps(bias) ? " bias" : "") + (overlaps(cb) ? " cell_blk" : "") + (overlaps(mrs) ? " mask" : "")).c_str());
    }
    // K and Q are read by k1 only, so the cast may overwrite them
    if (cast) {
        using ggml_qsa_idxfuse_detail::overlap;
        const size_t nc = ggml_nbytes(cast);
        if (overlap(cast->data, nc, bias) || overlap(cast->data, nc, cb) || overlap(cast->data, nc, cast->src[0]) ||
            overlap(cast->data, nc, out)) {
            return reject("mask cast overlaps bias / cell_blk / source / out");
        }
    }
    if (B == 0 || n_kv == 0) {
        return reject("empty");
    }

    if (check_only) {
        return N - 1;
    }
    if (debug) {
        qsa_score_fuse_log(cgraph, i, kq_alias ? "match (out aliases K/Q)" : "match");
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> scr(ctx.pool(), B*T*S);

    const dim3 g1((B + QSA_SF_WG/32 - 1)/(QSA_SF_WG/32), S, T);
    qsa_score_blk_kernel<<<g1, QSA_SF_WG, 0, stream>>>(
        (const float *) K->data, (const float *) Q->data, (const float *) bias->data, scr.get(), (int) B, (int) T,
        K->nb[1]/4, K->nb[2]/4, Q->nb[1]/4, Q->nb[2]/4, bias->nb[1]/4, bias->nb[2]/4);
    ggml_cuda_pool_alloc<char> cb_tmp(ctx.pool());
    const int32_t * cb_data = (const int32_t *) cb->data;
    if (cb_alias) { // the whole span, so the strides stay valid
        cb_tmp.alloc(ggml_nbytes(cb));
        CUDA_CHECK(cudaMemcpyAsync(cb_tmp.get(), cb->data, ggml_nbytes(cb), cudaMemcpyDeviceToDevice, stream));
        cb_data = (const int32_t *) cb_tmp.get();
    }
    if (cast) {
        ggml_cuda_cpy(ctx, cast->src[0], cast->src[1]);
    }
    const dim3 g2((n_kv + 255)/256, S, T);
    qsa_score_expand_kernel<<<g2, 256, 0, stream>>>(
        scr.get(), cb_data, (const float *) mrs->data, (float *) out->data, (int) B, (int) n_kv,
        (int) T, cb->nb[1]/4, mrs->nb[1]/4, mrs->nb[2]/4, out->nb[1]/4, out->nb[2]/4);
    CUDA_CHECK(cudaGetLastError());
    return N - 1;
}
#endif // GGML_USE_HIP
