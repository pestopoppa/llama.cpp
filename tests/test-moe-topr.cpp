#include "llama-moe-topr.h"

#include <array>
#include <cmath>

static int passed = 0;
#define CHECK(expr) do { GGML_ASSERT(expr); ++passed; } while (0)

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    GGML_ASSERT(_putenv_s(name, value) == 0);
#else
    GGML_ASSERT((*value ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
}

static void test_dispatch(bool threshold) {
    constexpr int width = 256;
    constexpr int routes = 3;
    constexpr int tokens = 2;
    const std::array<float, 6> weights = { 0.125f, 0.5f, 0.5f, 0.25f, 0.125f, 0.375f };
    const std::array<int32_t, 6> ids = { 2, 0, 1, 1, 2, 0 };
    const std::array<bool, 6> use_high = { false, true, threshold, threshold, false, true };
    const auto & config = llama_moe_topr::get_config();

    ggml_context * weight_ctx = ggml_init({ ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * original = ggml_new_tensor_3d(weight_ctx, GGML_TYPE_Q8_0, width, 1, routes);
    auto buffer = ggml_backend_alloc_ctx_tensors_from_buft(weight_ctx, ggml_backend_cpu_buffer_type());
    GGML_ASSERT(buffer);
    std::array<float, width * routes> rows;
    for (size_t i = 0; i < rows.size(); ++i) {
        rows[i] = float((i * 13 + i / width * 7) % 31) / 16.0f - 1.0f;
    }
    ggml_quantize_chunk(GGML_TYPE_Q8_0, rows.data(), original->data, 0, routes, width, nullptr);

    llama_moe_topr::prepare({ original }, 2);
    auto * high = llama_moe_topr::get(original, config.high);
    auto * low = llama_moe_topr::get(original, config.low);
    CHECK(high && high->type == config.high);
    CHECK(low && low->type == config.low);
    CHECK((config.high == GGML_TYPE_Q8_0 ? high : low) == original);
    llama_moe_topr::prepare({ original }, 2);
    CHECK(llama_moe_topr::get(original, config.high) == high && llama_moe_topr::get(original, config.low) == low);

    ggml_context * ctx = ggml_init({ 2 * 1024 * 1024, nullptr, false });
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, routes, tokens);
    auto * selected = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, routes, tokens);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 1, tokens);
    std::memcpy(w->data, weights.data(), sizeof(weights));
    std::memcpy(selected->data, ids.data(), sizeof(ids));
    std::fill_n(ggml_get_data_f32(input), width, 1.0f);
    std::fill_n(ggml_get_data_f32(input) + width, width, -0.5f);

    auto * split = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, routes, tokens, 2,
            &w, 1, llama_moe_topr::split_op, 1, nullptr);
    auto * high_mask = ggml_view_3d(ctx, split, 1, routes, tokens, split->nb[1], split->nb[2], 0);
    auto * low_mask = ggml_view_3d(ctx, split, 1, routes, tokens, split->nb[1], split->nb[2], split->nb[3]);
    auto * high_result = ggml_mul_mat_id(ctx, high, input, selected);
    auto * low_result = ggml_mul_mat_id(ctx, low, input, selected);
    auto * result = ggml_add(ctx, ggml_mul(ctx, high_result, high_mask), ggml_mul(ctx, low_result, low_mask));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    CHECK(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS);

    bool quant_outputs_differ = false;
    for (size_t i = 0; i < weights.size(); ++i) {
        const float h = ggml_get_data_f32(high_mask)[i];
        const float l = ggml_get_data_f32(low_mask)[i];
        CHECK(h == (use_high[i] ? weights[i] : 0.0f));
        CHECK(l == (use_high[i] ? 0.0f : weights[i]));
        CHECK(h + l == weights[i]);
        const float hi = ggml_get_data_f32(high_result)[i];
        const float lo = ggml_get_data_f32(low_result)[i];
        const float expected = weights[i] * (use_high[i] ? hi : lo);
        CHECK(std::fabs(ggml_get_data_f32(result)[i] - expected) < 1e-5f);
        quant_outputs_differ |= std::fabs(hi - lo) > 1e-5f;
    }
    CHECK(quant_outputs_differ);
    ggml_free(ctx);
    ggml_backend_buffer_free(buffer);
    ggml_free(weight_ctx);
}

int main(int argc, char ** argv) {
    const bool rank = argc == 2 && std::strcmp(argv[1], "rank") == 0;
    const bool threshold = argc == 2 && std::strcmp(argv[1], "threshold") == 0;
    GGML_ASSERT(argc == 1 || rank || threshold);
    const bool enabled = rank || threshold;
    set_env("LLAMA_MOE_TOPR_PROBE", enabled ? "1" : "");
    set_env("LLAMA_MOE_TOPR_R", rank ? "1" : threshold ? "-1" : "");
    set_env("LLAMA_MOE_TOPR_THRESH", enabled ? "0.25" : "");
    set_env("LLAMA_MOE_TOPR_HIGH", rank ? "q8_0" : threshold ? "q4_k" : "");
    set_env("LLAMA_MOE_TOPR_LOW", rank ? "q2_k" : threshold ? "q8_0" : "");
    const auto & config = llama_moe_topr::get_config();
    CHECK(config.on == enabled);
    CHECK(config.r == (rank ? 1 : threshold ? -1 : 0));
    CHECK(config.thresh == (enabled ? 0.25f : 0.15f));
    CHECK(config.high == (threshold ? GGML_TYPE_Q4_K : GGML_TYPE_Q8_0));
    CHECK(config.low == (threshold ? GGML_TYPE_Q8_0 : GGML_TYPE_Q2_K));
    if (enabled) {
        test_dispatch(threshold);
    }
    std::printf("test-moe-topr %s: %d passed, 0 failed\n", argc == 2 ? argv[1] : "defaults", passed);
}
