// Travelling test for GGML_CPU_FA_SPARSE_TOPK (constant O(n_top_k) CPU FlashAttention consuming src[5]=top_k_3d).
// Compares sparse path (GGML_CPU_FA_SPARSE_TOPK=1) vs dense reference (GGML_CPU_FA_SPARSE_TOPK=0) across
// Q38FN-like GQA shapes (DK=DV=256, n_head=24, n_head_kv=2, n_kv=8192, n_top_k=2051), N=1 (split-topk) & N=5,
// F16 & Q8_0 KV caches, causal -INF entries inside top_k_3d, with/without sinks, across nth=1, 8, 48.
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

extern "C" void ggml_cpu_set_fa_sparse_topk(int on);

static int run_case(int64_t DK, int64_t DV, int64_t n_head, int64_t n_head_kv, int64_t n_kv,
                    int64_t n_top_k, int64_t N, ggml_type kv_type, bool use_sinks, int nth) {
    const size_t mem = (size_t) (n_kv * (DK + DV) * n_head_kv * 6 + N * n_kv * 8 + 128 * 1024 * 1024);
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, N, n_head, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type,       DK, n_kv, n_head_kv, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_type,       DV, n_kv, n_head_kv, 1);
    ggml_tensor * base_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, N, 1, 1);
    ggml_tensor * mask      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, N, 1, 1);
    ggml_tensor * tk        = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_top_k, N, 1, 1);
    ggml_tensor * sinks     = use_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head) : nullptr;

    std::mt19937 rng(42 + (uint32_t) N * 17 + (uint32_t) kv_type * 31 + (use_sinks ? 7 : 0));
    std::uniform_real_distribution<float> u(-0.4f, 0.4f);

    auto fill_f = [&](float * p, size_t n) { for (size_t i = 0; i < n; ++i) p[i] = u(rng); };
    fill_f((float *) q->data, ggml_nelements(q));
    if (sinks) fill_f((float *) sinks->data, ggml_nelements(sinks));

    auto fill_kv = [&](ggml_tensor * t) {
        std::vector<float> tmp(ggml_nelements(t));
        fill_f(tmp.data(), tmp.size());
        if (kv_type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(tmp.data(), (ggml_fp16_t *) t->data, tmp.size());
        } else {
            ggml_quantize_chunk(kv_type, tmp.data(), t->data, 0, ggml_nrows(t), t->ne[0], nullptr);
        }
    };
    fill_kv(k);
    fill_kv(v);

    // Base causal mask: last 32 cells masked to -INF for row 0, fewer for later rows
    ggml_fp16_t * bm = (ggml_fp16_t *) base_mask->data;
    ggml_fp16_t * km = (ggml_fp16_t *) mask->data;
    int32_t     * td = (int32_t *) tk->data;
    const ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);

    std::vector<int32_t> perm(n_kv);
    std::iota(perm.begin(), perm.end(), 0);
    for (int64_t r = 0; r < N; ++r) {
        const int64_t causal_end = n_kv - 32 + r * 4;
        for (int64_t c = 0; c < n_kv; ++c) {
            bm[r * n_kv + c] = (c < causal_end) ? h_zero : h_ninf;
            km[r * n_kv + c] = h_ninf;
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t t = 0; t < n_top_k; ++t) {
            const int32_t ic = perm[t];
            td[r * n_top_k + t] = ic;
            km[r * n_kv + ic] = bm[r * n_kv + ic];
        }
    }

    const float scale = 1.0f / std::sqrt((float) DK);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    if (sinks) ggml_flash_attn_ext_add_sinks(out, sinks);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    out->src[5] = tk;
    out->src[6] = base_mask;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_cpu_set_fa_sparse_topk(0);
    if (ggml_graph_compute_with_ctx(ctx, gf, nth) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL dense compute\n");
        ggml_free(ctx);
        return 1;
    }
    const size_t n_out = ggml_nelements(out);
    std::vector<float> ref(n_out);
    memcpy(ref.data(), out->data, n_out * sizeof(float));

    memset(out->data, 0, n_out * sizeof(float));
    ggml_cpu_set_fa_sparse_topk(1);
    if (ggml_graph_compute_with_ctx(ctx, gf, nth) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL sparse compute\n");
        ggml_free(ctx);
        return 1;
    }
    const float * got = (const float *) out->data;
    double max_err = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        if (!std::isfinite(got[i])) {
            fprintf(stderr, "FAIL non-finite at %zu\n", i);
            ggml_free(ctx);
            return 1;
        }
        max_err = std::max(max_err, (double) std::fabs(got[i] - ref[i]));
    }
    const bool ok = max_err < 2e-4;
    printf("  fa-sparse-topk D=%lld H=%lld/%lld kv=%lld tk=%lld N=%lld type=%s sinks=%d nth=%d: max_err=%.2e %s\n",
           (long long) DK, (long long) n_head, (long long) n_head_kv, (long long) n_kv, (long long) n_top_k,
           (long long) N, ggml_type_name(kv_type), (int) use_sinks, nth, max_err, ok ? "OK" : "FAIL");
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int main() {
    setenv("GGML_FA_VKQ_F32", "1", 1); // ensure dense reference also accumulates in FP32
    int bad = 0;
    for (int nth : {1, 8, 48}) {
        bad += run_case(256, 256, 24, 2, 8192, 2051, 1, GGML_TYPE_F16,  false, nth);
        bad += run_case(256, 256, 24, 2, 8192, 2051, 5, GGML_TYPE_F16,  false, nth);
        bad += run_case(256, 256, 24, 2, 8192, 2051, 1, GGML_TYPE_F16,  true,  nth);
        bad += run_case(256, 256, 24, 2, 8192, 2051, 5, GGML_TYPE_Q8_0, false, nth);
    }
    printf("%s\n", bad ? "FAILED" : "ALL OK");
    return bad ? 1 : 0;
}
