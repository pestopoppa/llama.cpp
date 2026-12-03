#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

enum { HIT_SILU, HIT_ADD_SILU, HIT_INPLACE, ALIAS_REJECT, MISS, VEC4, SCALAR, N_STATS };
using stats_fn = void (*)(uint64_t *);
enum placement { SEPARATE, INPLACE, CROSS_THREAD };

static bool run_case(ggml_backend_dev_t dev, stats_fn stats, int nr, int nc, int nt, int ns,
                     bool bias_on, bool unaligned, placement where) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) return false;
    ggml_init_params params = { 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    const int cols = nc - 1 + nt;
    ggml_tensor * storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols * nr * ns + (unaligned ? 1 : 0));
    ggml_tensor * x = ggml_view_3d(ctx, storage, cols, nr, ns, cols * sizeof(float),
                                   cols * nr * sizeof(float), unaligned ? sizeof(float) : 0);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, nr);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nr);
    ggml_tensor * conv = ggml_ssm_conv(ctx, x, w);
    ggml_tensor * y = ggml_silu(ctx, bias_on ? ggml_add(ctx, conv, b) : conv);
    ggml_set_output(y);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); ggml_backend_free(backend); return false; }
    std::vector<float> xv(cols * nr * ns), wv(nc * nr), bv(nr);
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = float(int(i * 17 % 97) - 48) / 53.0f;
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = float(int(i * 11 % 71) - 35) / 67.0f;
    for (int i = 0; i < nr; ++i) bv[i] = float(i % 19 - 9) / 31.0f;
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
    ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(float));
    ggml_backend_tensor_set(b, bv.data(), 0, bv.size() * sizeof(float));
    if (where != SEPARATE) {
        y->data = x->data;
        y->buffer = x->buffer;
        if (where == INPLACE) {
            y->data = (char *) x->data + sizeof(float);
            y->nb[0] = x->nb[1];
            y->nb[1] = sizeof(float);
            y->nb[2] = x->nb[2];
            y->nb[3] = y->nb[2] * ns;
        }
    }
    uint64_t before[N_STATS], after[N_STATS];
    stats(before);
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    stats(after);
    if (ok) {
        std::vector<float> result(ggml_nbytes(y) / sizeof(float));
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        for (int s = 0; s < ns; ++s) for (int t = 0; t < nt; ++t) for (int c = 0; c < nr; ++c) {
            float sum = 0;
            for (int j = 0; j < nc; ++j) sum += xv[(s * nr + c) * cols + t + j] * wv[c * nc + j];
            if (bias_on) sum += bv[c];
            const float ref = sum / (1.0f + std::exp(-sum));
            const size_t idx = (s * y->nb[2] + t * y->nb[1] + c * y->nb[0]) / sizeof(float);
            if (!std::isfinite(result[idx]) || std::fabs(result[idx] - ref) > 2e-6f * (1.0f + std::fabs(ref))) ok = false;
        }
    }
    if (where == CROSS_THREAD) {
        ok &= after[ALIAS_REJECT] > before[ALIAS_REJECT] && after[MISS] > before[MISS];
    } else {
        const int hit = bias_on ? HIT_ADD_SILU : HIT_SILU;
        ok &= after[hit] > before[hit];
        if (where == INPLACE) ok &= after[HIT_INPLACE] > before[HIT_INPLACE];
        const int path = where == SEPARATE && !unaligned && nc == 4 && nt == 1 ? VEC4 : SCALAR;
        ok &= after[path] > before[path];
    }
    if (!ok) std::fprintf(stderr, "FAIL nr=%d nc=%d nt=%d ns=%d bias=%d unaligned=%d placement=%d\n",
                          nr, nc, nt, ns, bias_on, unaligned, int(where));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return ok;
}

int main() {
    setenv("GGML_HIP_SSM_CONV_FUSION_STATS", "1", 1);
    setenv("GGML_HIP_SSM_CONV_VEC4", "1", 1);
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) { std::fprintf(stderr, "No GPU backend\n"); return 1; }
    auto stats = reinterpret_cast<stats_fn>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_ssm_conv_fusion_stats"));
    if (!stats) { std::fprintf(stderr, "SSM convolution stats unavailable\n"); return 1; }
    bool ok = true;
    for (int nr : { 256, 512, 2048 }) for (int ns : { 1, 2 }) for (int nt = 1; nt <= 4; ++nt)
        for (bool bias : { false, true })
            ok &= run_case(dev, stats, nr, 4, nt, ns, bias, false, SEPARATE);
    for (int ns : { 1, 2 }) for (int nc : { 3, 4 }) for (int nt : { 1, 4 }) {
        ok &= run_case(dev, stats, 256, nc, nt, ns, false, true, SEPARATE);
        ok &= run_case(dev, stats, 256, nc, nt, ns, true, false, INPLACE);
        ok &= run_case(dev, stats, 256, nc, nt, ns, false, false, CROSS_THREAD);
    }
    for (int nr : { 1152, 2304, 10240 }) for (int ns : { 1, 2 }) {
        ok &= run_case(dev, stats, nr, 4, 1, ns, false, false, SEPARATE);
        ok &= run_case(dev, stats, nr, 4, 4, ns, false, false, SEPARATE);
    }
    ok &= run_case(dev, stats, 256, 4, 33, 2, false, false, SEPARATE);
    return ok ? 0 : 1;
}
