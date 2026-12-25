#include "../src/models/models.h"
#include "chat.h"
#include <nlohmann/json.hpp>

void test_muse_glimmer_phasea_vision();
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <tuple>

static void check(bool ok, const char * what) {
    if (!ok) { throw std::runtime_error(what); }
}

static void test_loader() {
    for (auto capacities : std::vector<std::vector<float>>{{}, {10}, {10, 30}, {0, 20, 0, 20}}) {
        llama_model_normalize_device_splits(capacities);
        if (capacities.empty()) { continue; }
        check(capacities.back() == 1.0f, "split endpoint");
        for (int layer = 0; layer < 100; ++layer) {
            auto it = std::upper_bound(capacities.begin(), capacities.end(), layer / 100.0f);
            check(it != capacities.end(), "bounded device index");
        }
        if (capacities.size() == 2) { check(capacities[0] == 0.25f, "capacity weighting"); }
    }
    // These are free capacities; exhausted devices may still report positive total memory.
    for (auto capacities : std::vector<std::vector<float>>{{0}, {0, 0}, {-1, 2},
             {std::numeric_limits<float>::quiet_NaN()}, {std::numeric_limits<float>::infinity()}}) {
        bool rejected = false;
        try { llama_model_normalize_device_splits(capacities); }
        catch (const std::runtime_error &) { rejected = true; }
        check(rejected, "invalid capacity must fail before upper_bound");
    }
    llama_model_muse_glimmer target(llama_model_default_params());
    target.arch = LLM_ARCH_MUSE_GLIMMER;
    llama_model_dflash draft(llama_model_default_params());
    draft.arch = LLM_ARCH_DFLASH;
    check(llama_model_rope_type(&target) == LLAMA_ROPE_TYPE_NORM, "target RoPE");
    check(llama_model_rope_type(&draft) == LLAMA_ROPE_TYPE_NEOX, "draft RoPE");
}

static void test_chat() {
    std::ifstream input("models/templates/muse-glimmer.jinja");
    check(input.good(), "chat template fixture");
    const std::string source((std::istreambuf_iterator<char>(input)), {});
    auto templates = common_chat_templates_init(nullptr, source);
    common_chat_templates_inputs request;
    common_chat_msg user;
    user.role = "user"; user.content = "Check Paris.";
    request.messages = {user};
    request.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    request.tools = {{"weather", "Check weather", R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})"}};
    const auto params = common_chat_templates_apply(templates.get(), request);
    common_peg_arena arena;
    arena.load(params.parser);
    const std::string call = "<atem:function_calls>\n<atem:invoke name=\"weather\">\n"
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const auto parsed = common_chat_peg_parse(arena,
        " to=user<|message|>Checking.<|eom|><|start|>assistant to=weather<|message|>" + call,
        false, common_chat_parser_params(params));
    check(parsed.content == "Checking.", "EOM content boundary");
    check(parsed.tool_calls.size() == 1 && parsed.tool_calls[0].name == "weather", "EOM trailing call");
    check(nlohmann::ordered_json::parse(parsed.tool_calls[0].arguments)["city"] == "Paris", "typed tool arguments");
}

int main() {
    try {
        ggml_backend_load_all();
        test_loader();
        test_muse_glimmer_phasea_vision();
        test_chat();
        std::cout << "Muse Glimmer Phase A regressions passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
