#include "llama-moer-extract.h"

#include <cmath>
#include <cstdlib>

static void set_extract_mode(const char * mode) {
#ifdef _WIN32
    GGML_ASSERT(_putenv_s("LLAMA_MOER_EXTRACT", mode) == 0);
#else
    GGML_ASSERT((mode[0] ? setenv("LLAMA_MOER_EXTRACT", mode, 1) : unsetenv("LLAMA_MOER_EXTRACT")) == 0);
#endif
}

int main() {
    set_extract_mode("");
    GGML_ASSERT(!llama_moer_extract::create_from_env(1));

    set_extract_mode("prefill");
    auto prefill = llama_moer_extract::create_from_env(1);
    GGML_ASSERT(prefill && prefill->enabled_for(true) && !prefill->enabled_for(false));

    set_extract_mode("1");
    auto extract = llama_moer_extract::create_from_env(1);
    GGML_ASSERT(extract && extract->enabled_for(true) && extract->enabled_for(false));

    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, false);
    ggml_context * ctx = ggml_init({ ggml_graph_overhead() + 3 * ggml_tensor_overhead(), nullptr, true });
    GGML_ASSERT(ctx && sched);

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
    ggml_set_input(input);
    ggml_tensor * logits = ggml_scale(ctx, input, 2.0f);
    ggml_set_name(logits, "ffn_moe_logits-0");
    extract->mark_output(logits, "ffn_moe_logits", 0);
    GGML_ASSERT(logits->flags & GGML_TENSOR_FLAG_OUTPUT);

    ggml_tensor * biased = ggml_scale(ctx, logits, 3.0f);
    ggml_set_name(biased, "ffn_moe_logits_biased-0");
    extract->mark_output(biased, "ffn_moe_logits_biased", 0);
    GGML_ASSERT(!(biased->flags & GGML_TENSOR_FLAG_OUTPUT));

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, biased);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    const float values[] = { 1.0f, -1.0f, 0.0f, 0.0f };
    ggml_backend_tensor_set(input, values, 0, sizeof(values));
    GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched, graph) == GGML_STATUS_SUCCESS);
    extract->on_graph_done(graph, sched, true);

    GGML_ASSERT(extract->last.size() == 2 && extract->mean.size() == 2);
    GGML_ASSERT(extract->last[0] == 0.0f && extract->last[1] == 0.0f);
    GGML_ASSERT(extract->mean[0] == 1.0f && extract->mean[1] == -1.0f);
    GGML_ASSERT(std::abs(extract->entropy[0] - std::log(2.0f)) < 1e-6f);
    GGML_ASSERT(extract->topk_mass[0] == 1.0f);

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}
