#ifdef NDEBUG
#undef NDEBUG
#endif

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "llama-cpu-prof-span.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

struct witness {
    std::array<int64_t, 4> earliest{};
    int actual = 0;
};

static void add(struct ggml_tensor * dst, const struct ggml_tensor * a, const struct ggml_tensor * b,
                int ith, int nth, void * userdata) {
    auto & timing = *static_cast<witness *>(userdata);
    timing.earliest.at(ith) = ggml_time_us();
    if (ith == 0) {
        timing.actual = nth;
    }
    auto * output = static_cast<float *>(dst->data);
    const auto * left = static_cast<const float *>(a->data);
    const auto * right = static_cast<const float *>(b->data);
    for (int64_t i = ith; i < dst->ne[0]; i += nth) {
        output[i] = left[i] + right[i];
    }
}

static void one_case(const char * tag, int size, size_t offset, bool share, char padding, bool malformed) {
    auto * ctx = ggml_init({1 << 20, nullptr, false});
    assert(ctx);
    auto * first = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    auto * other = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    ggml_set_name(first, "base");
    ggml_set_name(other, "base");
    for (int i = 0; i < 16; ++i) {
        static_cast<float *>(first->data)[i] = static_cast<float>(i);
        static_cast<float *>(other->data)[i] = static_cast<float>(i);
    }
    auto * left = ggml_view_1d(ctx, first, size, 0);
    auto * right = ggml_view_1d(ctx, share ? first : other, size, offset);
    ggml_set_name(left, "input-view");
    ggml_set_name(right, "input-view");
    std::memset(right->name + 11, padding, sizeof(right->name) - 11);
    if (malformed) {
        std::memset(right->name, 'Y', sizeof(right->name));
    }

    witness timing;
    auto * sum = ggml_map_custom2(ctx, left, right, add, GGML_N_TASKS_MAX, &timing);
    ggml_set_name(sum, "toy-sum");
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    auto graph_view = ggml_graph_view(graph, graph->n_nodes - 1, graph->n_nodes);
    // The two view inputs and their common or distinct backing tensors are external edges.
    assert(graph_view.n_nodes == 1 && graph_view.nodes[0] == sum);
    {
        llama_cpu_prof_span<true> server("toy_target_verify", ctx, size, size);
        llama_cpu_prof_span<false> caller("toy_graph_compute", ctx, size, 1);
        assert(ggml_graph_compute_with_ctx(ctx, &graph_view, 4) == GGML_STATUS_SUCCESS);
    }

    auto * values = static_cast<const float *>(sum->data);
    for (int i = 0; i < size; ++i) {
        assert(values[i] == static_cast<float>(2 * i + offset / sizeof(float)));
    }
    std::printf("%s\t%d\t%d\t%.1f\t%.1f", tag, timing.actual, size, values[0], values[size - 1]);
    for (int i = 0; i < timing.actual; ++i) {
        assert(timing.earliest[i] > 0);
        std::printf("\t%lld", (long long) timing.earliest[i]);
    }
    std::putchar('\n');
    ggml_free(ctx);
}

static bool pause_for_wall(void *) {
    const auto start = ggml_time_us();
    while (ggml_time_us() < start + 100) {
    }
    return false;
}

static void solo_group() {
    auto * ctx = ggml_init({1 << 20, nullptr, false});
    assert(ctx);
    auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    for (int i = 0; i < 8; ++i) {
        static_cast<float *>(input->data)[i] = static_cast<float>(i);
    }
    auto * first = ggml_add(ctx, input, input);
    auto * second = ggml_scale(ctx, first, 2.f);
    witness timing;
    auto * sum = ggml_map_custom2(ctx, second, input, add, GGML_N_TASKS_MAX, &timing);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    assert(graph->n_nodes == 3 && graph->nodes[0] == first && graph->nodes[1] == second);
    auto plan = ggml_graph_plan(graph, 4, nullptr);
    plan.abort_callback = pause_for_wall;
    assert(plan.work_size == 0);
    assert(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    std::printf("%d", timing.actual);
    for (int i = 0; i < 8; ++i) {
        assert(static_cast<float *>(sum->data)[i] == static_cast<float>(5 * i));
        std::printf("\t%.1f", static_cast<float *>(sum->data)[i]);
    }
    std::putchar('\n');
    ggml_free(ctx);
}

static void scratch_cap() {
    auto * ctx = ggml_init({64 << 20, nullptr, false});
    assert(ctx);
    auto * value = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    auto * graph = ggml_new_graph_custom(ctx, 32768, false);
    for (int i = 0; i < 22000; ++i) {
        ggml_build_forward_expand(graph, ggml_add(ctx, value, value));
    }
    assert(graph->n_nodes == 22000);
    assert(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS);
    ggml_free(ctx);
}

int main() {
    ggml_time_init();
    ggml_cpu_init();
    Dl_info cpu{};
    assert(dladdr(reinterpret_cast<void *>(ggml_graph_compute), &cpu));
    std::fprintf(stderr, "cpu_dso=%s\n", cpu.dli_fname);
    if (std::getenv("TOY_SOLO")) {
        solo_group();
    } else if (std::getenv("TOY_CAP")) {
        scratch_cap();
    } else if (std::getenv("TOY_UNTERMINATED")) {
        one_case("malformed", 8, 0, true, 'X', true);
    } else {
        one_case("repeat1", 8, 0, true, 'X', false);
        one_case("repeat2", 8, 0, true, 'Y', false);
        one_case("external_offset", 8, sizeof(float), true, 'X', false);
        one_case("external_alias", 8, 0, false, 'X', false);
        one_case("shape", 4, 0, true, 'X', false);
    }
}
