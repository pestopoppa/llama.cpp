#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    const bool down = argc > 1 && std::string(argv[1]) == "down";
    const bool edges = argc > 2 && std::string(argv[2]) == "edges";
    const bool zipf = argc > 2 && std::string(argv[2]) == "zipf";
    const int repeats = argc > 3 ? std::max(3, atoi(argv[3])) : 7;
    const bool small = argc > 4 && std::string(argv[4]) != "full";
    const bool ragged = argc > 4 && std::string(argv[4]) == "ragged";
    const int K = small ? 512 : down ? 2304 : 5120;
    const int N = small ? (ragged ? 260 : 256) : down ? 5120 : 2304;
    const int E = small ? 32 : 384, U = 6, T = small ? 128 : 512;
    ggml_context * ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    if (!ctx) return 2;
    std::vector<void *> allocations;
    auto allocate = [&](ggml_tensor * t) {
        void * p = nullptr;
        if (posix_memalign(&p, 64, ggml_nbytes(t)) != 0) std::abort();
        allocations.push_back(p);
        t->data = p;
    };
    std::mt19937 rng(4012);
    std::normal_distribution<float> normal(0, 1.0f);
    auto weight = [&]() {
        auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, K, N, E);
        allocate(w);
        std::vector<float> f((size_t) K * N);
        for (auto & x : f) x = 0.02f * normal(rng);
        ggml_quantize_chunk(w->type, f.data(), w->data, 0, N, K, nullptr);
        for (int e = 1; e < E; ++e) {
            char * dst = (char *) w->data + e * w->nb[2];
            const size_t split = (size_t) (e % N) * w->nb[1];
            memcpy(dst, (char *) w->data + split, w->nb[2] - split);
            memcpy(dst + w->nb[2] - split, w->data, split);
        }
        return w;
    };
    auto * wu = weight();
    auto * wg = down ? nullptr : weight();
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, down ? U : 1, T);
    allocate(x);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = normal(rng);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
    allocate(ids);
    std::vector<double> probabilities(E, 1);
    if (zipf) for (int e = 0; e < E; ++e) probabilities[e] = 1.0 / std::pow(e + 1, 0.8);
    std::discrete_distribution<int> pick(probabilities.begin(), probabilities.end());
    std::vector<int> counts(E);
    for (int t = 0; t < T; ++t) {
        int32_t * row = (int32_t *) ids->data + t * U;
        for (int u = 0; u < U; ++u) {
            do { row[u] = pick(rng); } while (std::find(row, row + u, row[u]) != row + u);
            ++counts[row[u]];
        }
    }
    if (edges) {
        std::fill_n((int32_t *) ids->data, U * T, -1);
        std::fill(counts.begin(), counts.end(), 0);
        int offset = 0, expert = 0;
        for (int count : {1, 7, 8, 9, 11, 12, 15, 16, 23, 24, 31, 32, 63, 64, 65, 127}) {
            for (int i = 0; i < count && offset < U * T; ++i) {
                ((int32_t *) ids->data)[offset++] = expert;
                ++counts[expert];
            }
            ++expert;
        }
        ((int32_t *) ids->data)[U * T - 1] = E;
    }
    std::vector<int64_t> route_counts(E), route_rows((size_t) E * U * T);
    std::vector<int> order(E);
    const auto routing_start = std::chrono::steady_clock::now();
    for (int repeat = 0; repeat < 200; ++repeat) {
        std::fill(route_counts.begin(), route_counts.end(), 0);
        for (int i = 0; i < U * T; ++i) {
            const int expert = ((int32_t *) ids->data)[i];
            if (expert >= 0 && expert < E) route_rows[(size_t) expert * U * T + route_counts[expert]++] = i;
        }
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return route_counts[a] > route_counts[b]; });
    }
    printf("routing_histogram_sort_us=%.3f busiest=%d first_row=%lld\n",
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - routing_start).count() / 200,
            order[0], (long long) route_rows[(size_t) order[0] * U * T]);
    auto * up = ggml_mul_mat_id(ctx, wu, x, ids);
    auto * out = down ? up : ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, wg, x, ids), up);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) allocate(ggml_graph_node(graph, i));
    auto backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 4);
    auto plan = ggml_backend_graph_plan_create(backend, graph);
    if (!plan) return 2;
    auto compute = [&]() {
        const auto start = std::chrono::steady_clock::now();
        if (ggml_backend_graph_plan_compute(backend, plan) != GGML_STATUS_SUCCESS) std::abort();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    setenv("GGML_IQK_MXFP4_FUSE_UPGATE_PP_TUNE", "0", 1);
    compute();
    std::vector<float> reference((float *) out->data, (float *) out->data + ggml_nelements(out));
    double max_err = 0;
    auto parity = [&]() {
        for (size_t i = 0; i < reference.size(); ++i) {
            const float v = ((float *) out->data)[i];
            if (!std::isfinite(v)) std::abort();
            max_err = std::max(max_err, std::fabs((double) v - reference[i]));
        }
        if (max_err > 1e-4) { fprintf(stderr, "FAIL max_err=%g\n", max_err); std::exit(1); }
    };
    printf("%s K=%d N=%d E=%d T=%d top=%d distribution=%s active=%zu max_count=%d threads=4\n",
            down ? "down" : "upgate", K, N, E, T, U, edges ? "edges/invalid/duplicates" : zipf ? "zipf(0.8)" : "uniform/Poisson",
            counts.size() - std::count(counts.begin(), counts.end(), 0), *std::max_element(counts.begin(), counts.end()));
    std::vector<double> before, after;
    for (int r = 0; r < repeats; ++r) {
        for (int j = 0; j < 2; ++j) {
            const bool enabled = (r + j) % 2;
            setenv("GGML_IQK_MXFP4_FUSE_UPGATE_PP_TUNE", enabled ? "1" : "0", 1);
            (enabled ? after : before).push_back(compute());
            parity();
        }
    }
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    printf("before_ms=%.3f after_ms=%.3f speedup=%.4f max_err=%.9g\n",
            before[repeats / 2], after[repeats / 2], before[repeats / 2] / after[repeats / 2], max_err);
    fflush(stdout);
    ggml_backend_graph_plan_free(backend, plan);
    ggml_backend_free(backend);
    ggml_free(ctx);
    for (void * p : allocations) free(p);
    return 0;
}
