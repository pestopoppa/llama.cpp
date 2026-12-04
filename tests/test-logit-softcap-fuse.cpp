#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

enum test_mode {
    plain,
    inplace_chain,
    inplace_scale,
    partial_input,
    partial_intermediate,
    first_bias,
    second_bias,
    tanh_not_computed,
    first_not_computed,
    last_not_computed,
    first_output,
    tanh_output,
    first_consumer,
    tanh_consumer,
    use_ref,
    mode_count,
};

struct result { std::vector<float> out, later; bool fused; };
static result run(int nc, int nr, int nth, int mode, float a, float b, bool reference) {
    ggml_init_params ip = { 8u << 20, nullptr, false };
    auto * ctx = ggml_init(ip);
    auto * graph = ggml_new_graph(ctx);
    auto * storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nc*nr + 32);
    auto * x = ggml_view_2d(ctx, storage, nc, nr, nc*sizeof(float), 0);
    float * data = (float *) storage->data;
    for (int i = 0; i < nc*nr + 32; ++i) {
        const float special[] = { NAN, INFINITY, -INFINITY, 0.0f, -0.0f, 1.e-7f, -1.e-7f, 1.e30f, -1.e30f };
        data[i] = i%17 < 9 ? special[i%17] : (i%37 - 18)*0.125f;
    }
    auto * s1 = mode == inplace_chain || mode == inplace_scale ? ggml_scale_inplace(ctx, x, a) : ggml_scale_bias(ctx, x, a, mode == first_bias ? .25f : 0.f);
    auto * th = mode == inplace_chain ? ggml_tanh_inplace(ctx, s1) : ggml_tanh(ctx, s1);
    auto * s2 = mode == inplace_chain ? ggml_scale_inplace(ctx, th, b) : ggml_scale_bias(ctx, th, b, mode == second_bias ? .25f : 0.f);
    if (mode == partial_input) { s1->data = data + 1; s2->data = data; }
    if (mode == partial_intermediate) {
        s1->data = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nc*nr + 32)->data;
        th->data = (float *) s1->data + 1;
    }
    if (mode == tanh_not_computed) { th->flags &= ~GGML_TENSOR_FLAG_COMPUTE; }
    if (mode == first_not_computed) { s1->flags &= ~GGML_TENSOR_FLAG_COMPUTE; }
    if (mode == last_not_computed) { s2->flags &= ~GGML_TENSOR_FLAG_COMPUTE; }
    if (mode == first_output) { ggml_set_output(s1); }
    if (mode == tanh_output) { ggml_set_output(th); }
    // Missing COMPUTE nodes still have defined storage.
    if (mode != inplace_chain && mode != inplace_scale && mode != partial_input) {
        for (int i = 0; i < nc*nr; ++i) ((float *) s1->data)[i] = -12345.f;
    }
    if (mode == tanh_not_computed) for (int i = 0; i < nc*nr; ++i) ((float *) th->data)[i] = .25f;
    if (mode == last_not_computed) for (int i = 0; i < nc*nr; ++i) ((float *) s2->data)[i] = .5f;
    if (reference) { ggml_set_output(s1); ggml_set_output(th); }
    ggml_set_output(s2);
    ggml_build_forward_expand(graph, s2);
    ggml_tensor * extra = nullptr;
    if (mode == first_consumer || mode == tanh_consumer) {
        extra = ggml_scale(ctx, mode == first_consumer ? s1 : th, 2.f);
    } else if (mode == inplace_chain || mode == inplace_scale || mode == partial_input) {
        extra = ggml_scale(ctx, x, 2.f);
    }
    if (extra) ggml_build_forward_expand(graph, extra);
    auto tpp = ggml_threadpool_params_default(nth);
    auto * tp = ggml_threadpool_new(&tpp);
    auto plan = ggml_graph_plan(graph, nth, tp);
    if (mode == use_ref) plan.use_ref = true;
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) std::abort();
    result r;
    r.out.assign((float *) s2->data, (float *) s2->data + nc*nr);
    if (extra) r.later.assign((float *) extra->data, (float *) extra->data + nc*nr);
    r.fused = (mode == plain || mode == use_ref || mode == first_output || mode == tanh_output ||
               mode == first_consumer || mode == tanh_consumer) && ((float *) s1->data)[0] == -12345.f;
    ggml_threadpool_free(tp);
    ggml_free(ctx);
    return r;
}
static bool equal(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;
        if (memcmp(&a[i], &b[i], sizeof(float))) return false;
    }
    return true;
}
int main() {
    int cases = 0, fused = 0;
    const float factors[] = { 1.f/30, -1.f/30, 0.f, -0.f, INFINITY, -INFINITY, NAN };
    for (int nc : {1, 15, 16, 17, 31, 33, 257, 4097})
    for (int nr : {1, 3})
    for (int nth : {1, 4})
    for (int mode = 0; mode < mode_count; ++mode)
    for (int f = 0; f < (mode == plain ? 14 : 1); ++f) {
        const float a = factors[f%7], b = f < 7 ? 30.f : factors[f%7];
        const auto got = run(nc, nr, nth, mode, a, b, false);
        const auto ref = run(nc, nr, nth, mode, a, b, true);
        if (!equal(got.out, ref.out) || !equal(got.later, ref.later) || (got.fused && mode != plain)) {
            fprintf(stderr, "FAIL nc=%d nr=%d nth=%d mode=%d f=%d\n", nc,nr,nth,mode,f);
            return 1;
        }
        ++cases; fused += got.fused;
    }
    printf("PASS %d cases, %d fused witnesses\n", cases, fused);
    return fused == 0 ? 1 : 0;
}
