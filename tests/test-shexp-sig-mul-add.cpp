#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" long long ggml_cpu_bcast_sigmoid_mul_add_count(int add);

static std::vector<float> run(int e, int t, int nth, bool inplace, bool reverse_mul, bool reverse_add, bool add, bool reference, long long & hits) {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, e, t);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, e, t);
    ggml_tensor * z = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, t);
    ggml_tensor * sig = ggml_sigmoid(ctx, z);
    if (reference) ggml_set_output(sig);
    ggml_tensor * mul = inplace && !add ? ggml_mul_inplace(ctx, a, sig) : ggml_mul(ctx, a, sig);
    ggml_tensor * out = mul;
    if (add) {
        out = inplace ? ggml_add_inplace(ctx, b, mul) : ggml_add(ctx, b, mul);
        if (reverse_add) std::swap(out->src[0], out->src[1]);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    if (reverse_mul && !reference) std::swap(mul->src[0], mul->src[1]);
    if (ggml_graph_plan(graph, nth, nullptr).n_threads != nth) std::abort();
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, be);
    std::vector<float> av(e*t), bv(e*t), zv(t);
    for (int i = 0; i < e*t; ++i) { av[i] = float((i*37)%997 - 498)/137.0f; bv[i] = float((i*53)%991 - 495)/173.0f; }
    for (int i = 0; i < t; ++i) zv[i] = float(i - 7)/3.0f;
    ggml_backend_tensor_set(a, av.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));
    ggml_backend_tensor_set(z, zv.data(), 0, ggml_nbytes(z));
    const long long before = ggml_cpu_bcast_sigmoid_mul_add_count(add);
    if (ggml_backend_graph_compute(be, graph) != GGML_STATUS_SUCCESS) std::abort();
    hits = ggml_cpu_bcast_sigmoid_mul_add_count(add) - before;
    std::vector<float> result(e*t);
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(be);
    return result;
}

int main() {
    setenv("GGML_CPU_GDN_DT_SIGMOID_FUSE", "0", 1);
    setenv("GGML_CPU_BCAST_SIGMOID_MUL_ADD_FUSE", "1", 1);
    size_t differences = 0, cases = 0, failures = 0;
    float max_diff = 0;
    for (int e : {2048, 2560}) for (int t : {1, 3, 4, 16}) for (int nth : {1, 8, 48})
    for (int inplace : {0, 1}) for (int rm : {0, 1}) for (int ra : {0, 1}) for (int add : {0, 1}) {
        long long hr = 0, hf = 0;
        auto ref = run(e, t, nth, inplace, rm, ra, add, true, hr);
        auto got = run(e, t, nth, inplace, rm, ra, add, false, hf);
        size_t diff = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            diff += std::memcmp(&ref[i], &got[i], sizeof(float)) != 0;
            max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
        }
        differences += diff; ++cases;
        if (diff || hr != 0 || hf != 1) {
            ++failures;
            std::fprintf(stderr, "FAIL e=%d t=%d nth=%d inplace=%d mul_order=%d add_order=%d add=%d diff=%zu hits=%lld/%lld\n", e,t,nth,inplace,rm,ra,add,diff,hr,hf);
        }
    }
    std::printf("cases=%zu failures=%zu differing_values=%zu max_diff=%.9g\n", cases, failures, differences, max_diff);
    return failures ? 1 : 0;
}
