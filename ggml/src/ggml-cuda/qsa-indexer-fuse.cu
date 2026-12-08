#include "qsa-indexer-fuse.cuh"
#include "qsa-indexer-fuse-plan.h"
#include "cpy.cuh"

#include <atomic>
#include <cstdlib>

#if defined(GGML_USE_HIP)

#define QSA_IDXFUSE_WG 256

// 4 waves x 512 blocks of one query row
template <bool has_bias>
static __global__ void __launch_bounds__(QSA_IDXFUSE_WG)
k_qsa_idxfuse_reduce(const float * __restrict__ x, const float * __restrict__ bias, float * __restrict__ dst, const int B) {
    const int b = blockIdx.x*(8*QSA_IDXFUSE_WG) + (threadIdx.x >> 6)*512 + (threadIdx.x & 63)*4;
    if (b < B) {
        qsa_idxfuse_reduce_item(x, has_bias ? bias : nullptr, dst, B, blockIdx.y, b);
    }
}

template <bool from_x>
static __global__ void __launch_bounds__(QSA_IDXFUSE_WG)
k_qsa_idxfuse_expand(const float * x, const float * bias, const int32_t * cells, const float * mask, float * dst,
                     const int B, const int L, const int T) {
    const int c = blockIdx.x*QSA_IDXFUSE_WG + threadIdx.x;
    if (c < L) {
        qsa_idxfuse_expand_item<from_x>(x, bias, cells, mask, dst, B, L, T, blockIdx.z, (int64_t) blockIdx.y*4, c);
    }
}

static __global__ void __launch_bounds__(QSA_IDXFUSE_WG)
k_qsa_idxfuse_copy(const float * __restrict__ src, float * __restrict__ dst, const int64_t n) {
    const int64_t i = ((int64_t) blockIdx.x*QSA_IDXFUSE_WG + threadIdx.x)*4;
    if (i + 4 <= n) {
        *(qsa_idxfuse_f4 *) (dst + i) = *(const qsa_idxfuse_f4 *) (src + i);
        return;
    }
    for (int64_t k = i; k < n; ++k) {
        dst[k] = src[k];
    }
}

static void qsa_idxfuse_reduce(const ggml_qsa_idxfuse_plan & p, float * dst, cudaStream_t stream) {
    const dim3 grid((p.B + 8*QSA_IDXFUSE_WG - 1)/(8*QSA_IDXFUSE_WG), p.T*p.S);
    const float * x = (const float *) p.x->data;
    if (p.bias) {
        k_qsa_idxfuse_reduce<true><<<grid, QSA_IDXFUSE_WG, 0, stream>>>(x, (const float *) p.bias->data, dst, (int) p.B);
    } else {
        k_qsa_idxfuse_reduce<false><<<grid, QSA_IDXFUSE_WG, 0, stream>>>(x, nullptr, dst, (int) p.B);
    }
}

int ggml_cuda_try_qsa_indexer_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int mode = [] {
        const char * e = getenv("GGML_HIP_QSA_IDXFUSE_W33X");
        return e ? atoi(e) : 2; // Wave 33X: default ON mode=2 (=0 disables)
    }();
    if (mode <= 0) {
        return 0;
    }
    ggml_qsa_idxfuse_plan p = ggml_qsa_idxfuse_match(cgraph, i, mode, (ggml_qsa_w37d() & 4) != 0);
    if (p.n_nodes == 0) {
        return 0;
    }
    if (ggml_cuda_top_k_w34c_mode() >= 2) {
        p = ggml_qsa_idxfuse_match_topk(cgraph, i, p);
    }
    if (p.topk) {
        static std::atomic<bool> logged_topk;
        if (!logged_topk.exchange(true)) {
            GGML_LOG_INFO("%s: GGML_HIP_QSA_W34C expand+top_k engaged (B=%lld T=%lld S=%lld L=%lld k=%lld)\n", __func__,
                (long long) p.B, (long long) p.T, (long long) p.S, (long long) p.L, (long long) p.topk->ne[0]);
        }
        qsa_idxfuse_reduce(p, p.scratch, ctx.stream());
        if (p.cast) {
            ggml_cuda_cpy(ctx, p.cast->src[0], p.cast->src[1]);
        }
        ggml_cuda_top_k_w34c_fused(p, ctx.stream());
        return p.n_nodes - 1;
    }

    // one line per route, so that an A/B arm can show that the fusion fired
    static std::atomic<bool> logged[4];
    if (!logged[2*p.expand + (p.scratch != nullptr)].exchange(true)) {
        GGML_LOG_INFO("%s: GGML_HIP_QSA_IDXFUSE_W33X %s/%s engaged (B=%lld T=%lld S=%lld L=%lld)\n", __func__,
            p.expand ? "expand" : "reduce", p.scratch ? "staged" : "direct",
            (long long) p.B, (long long) p.T, (long long) p.S, (long long) p.L);
    }

    cudaStream_t stream  = ctx.stream();
    float *      dst     = (float *) p.dst->data;
    float *      scratch = p.scratch;

    if (scratch || !p.expand) {
        qsa_idxfuse_reduce(p, scratch ? scratch : dst, stream);
    }
    if (p.cast) { // after the reduce: the CPY may overwrite x
        ggml_cuda_cpy(ctx, p.cast->src[0], p.cast->src[1]);
    }
    if (p.expand) {
        const dim3 grid((p.L + QSA_IDXFUSE_WG - 1)/QSA_IDXFUSE_WG, (p.T + 3)/4, p.S);
        const int32_t * cells = (const int32_t *) p.cells->data;
        const float *   mask  = (const float *) p.mask->data;
        if (scratch) {
            k_qsa_idxfuse_expand<false><<<grid, QSA_IDXFUSE_WG, 0, stream>>>(
                scratch, nullptr, cells, mask, dst, (int) p.B, (int) p.L, (int) p.T);
        } else {
            k_qsa_idxfuse_expand<true><<<grid, QSA_IDXFUSE_WG, 0, stream>>>(
                (const float *) p.x->data, (const float *) p.bias->data, cells, mask, dst, (int) p.B, (int) p.L, (int) p.T);
        }
    } else if (scratch) {
        const int64_t n = p.B*p.T*p.S;
        k_qsa_idxfuse_copy<<<(n + 4*QSA_IDXFUSE_WG - 1)/(4*QSA_IDXFUSE_WG), QSA_IDXFUSE_WG, 0, stream>>>(scratch, dst, n);
    }
    CUDA_CHECK(cudaGetLastError());
    return p.n_nodes - 1;
}

#else

int ggml_cuda_try_qsa_indexer_fuse(ggml_backend_cuda_context &, const ggml_cgraph *, int) {
    return 0;
}

#endif // GGML_USE_HIP
