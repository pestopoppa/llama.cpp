// V141-DRAFTPORT-QWEN4-BRIDGE: pure-CPU parity test vs scripts/colab_prep/draftport_bridge.py
// plus metadata-only (no_alloc) inspection of the real DraftPort GGUFs. Zero GPU, zero tensor alloc.
#include "../common/speculative-draftport-bridge.h"
#include "gguf.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
using namespace draftport;
using P = std::vector<std::pair<int,int>>;
using V = std::vector<int>;

static void test_align() {
    auto r = align_tokens_by_char_end({{0,3},{3,5},{5,5},{5,8},{8,8}}, {{0,2},{2,5},{5,8},{8,9}});
    CHECK(r.pairs == (P{{1,1},{3,2}}));
    CHECK(r.unmatched_src == (V{0,2,4}) && r.unmatched_tgt == (V{0,3}));
    CHECK(std::fabs(r.src_match_rate - 0.4) < 1e-12 && std::fabs(r.tgt_match_rate - 0.5) < 1e-12);
    auto e = align_tokens_by_char_end({}, {});
    CHECK(e.pairs.empty() && e.src_match_rate == 0.0 && e.tgt_match_rate == 0.0);

    std::vector<message> sm = {{{{0,2},{2,5}}, {{0,1},{1,2}}}, {{{0,4}}, {{0,1}}}};
    std::vector<message> tm = {{{{0,5}}, {{0,3}}}, {{{0,1},{1,4}}, {{0,2},{2,3}}}};
    std::vector<std::vector<double>> f = {{1,2},{3,4},{0,0},{0,0},{5,6},{0,0}};
    auto c = align_chat_messages_with_template_means(sm, tm, &f);
    CHECK(c.pairs == (P{{1,0},{3,1},{4,3},{5,5}}));
    CHECK(c.unmatched_src == (V{0,2}) && c.unmatched_tgt == (V{0,2,3,4}));
    CHECK(c.template_mean_features.size() == 1 && c.template_mean_features.count(0));
    CHECK(c.template_mean_features[0] == (std::vector<double>{2.0, 3.0}));
    CHECK(std::fabs(c.src_match_rate - 2.0/3.0) < 1e-12 && std::fabs(c.tgt_match_rate - 2.0/3.0) < 1e-12);
    bool thrown = false;
    try { align_chat_messages_with_template_means(sm, {}, nullptr); } catch (const std::invalid_argument &) { thrown = true; }
    CHECK(thrown);
}

static void test_residual() {
    CHECK(residual_distribution({.5,.25,.25}, 0) == (std::vector<double>{0.0, 0.5, 0.5}));
    CHECK(residual_distribution({1.0,0.0,0.0}, 0) == (std::vector<double>{1.0, 0.0, 0.0}));      // one-hot guard
    CHECK(residual_distribution({0.0,1.0 - 1e-13,1e-13}, 1) == (std::vector<double>{0.0, 1.0, 0.0}));
    auto q = residual_distribution({0.1,0.2,0.7}, 2);
    CHECK(q[2] == 0.0 && std::fabs(q[0] + q[1] - 1.0) < 1e-12);
}

static void test_geometry() {
    auto g = validate_cross_width_fc(10240, 2560, 5, 2560, 2560);
    CHECK(g.cross_width && g.per_layer == 2048 && g.has_bias);
    auto s = validate_cross_width_fc(12800, 2560, 5, 2560, 0);
    CHECK(!s.cross_width && s.per_layer == 2560 && !s.has_bias);
    int n = 0;
    try { validate_cross_width_fc(10241, 2560, 5, 2560, 0); } catch (const std::runtime_error &) { ++n; }
    try { validate_cross_width_fc(10240, 2048, 5, 2560, 0); } catch (const std::runtime_error &) { ++n; }
    try { validate_cross_width_fc(10240, 2560, 5, 2560, 7); } catch (const std::runtime_error &) { ++n; }
    CHECK(n == 3);
}

static void test_gguf(const char * path) {
    ggml_context * mctx = nullptr;
    gguf_init_params ip = { /*no_alloc=*/ true, /*ctx=*/ &mctx }; // metadata-only: tensors have no data
    gguf_context * gc = gguf_init_from_file(path, ip);
    if (!gc) { std::fprintf(stderr, "SKIP (missing) %s\n", path); return; }
    ggml_tensor * fw = ggml_get_tensor(mctx, "fc.weight");
    ggml_tensor * fb = ggml_get_tensor(mctx, "fc.bias");
    CHECK(fw && fw->data == nullptr);
    CHECK(fw && fw->ne[0] == 10240 && fw->ne[1] == 2560);
    CHECK(fb && fb->ne[0] == 2560); // both pilot exports carry fc.bias (nobias = zero bias, affine = fitted)
    const int64_t kl = gguf_find_key(gc, "dflash.target_layers");
    const int64_t ke = gguf_find_key(gc, "dflash.embedding_length");
    CHECK(kl >= 0 && ke >= 0);
    if (fw && kl >= 0 && ke >= 0) {
        const int64_t nl = (int64_t) gguf_get_arr_n(gc, kl);
        const int64_t ne = (int64_t) gguf_get_val_u32(gc, ke);
        CHECK(nl == 5 && ne == 2560);
        auto g = validate_cross_width_fc(fw->ne[0], fw->ne[1], nl, ne, fb ? fb->ne[0] : 0);
        CHECK(g.cross_width && g.per_layer == 2048 && g.has_bias);
    }
    gguf_free(gc);
    ggml_free(mctx);
}

int main() {
    test_align(); test_residual(); test_geometry();
    unsetenv("LLAMA_DRAFTPORT_BRIDGE");
    CHECK(!bridge_enabled());
    setenv("LLAMA_DRAFTPORT_BRIDGE", "0", 1); CHECK(!bridge_enabled());
    setenv("LLAMA_DRAFTPORT_BRIDGE", "1", 1); CHECK(bridge_enabled());
    unsetenv("LLAMA_DRAFTPORT_BRIDGE");
    const char * d = "/mnt/raid0/llm/tmp/colab_results/draftport_qwen4_pilot/";
    for (const char * n : {"draftport-qwen3-4b-df2-to-qwen4-35b-nobias-bf16.gguf", "draftport-qwen3-4b-df2-to-qwen4-35b-affine-bf16.gguf"}) {
        test_gguf((std::string(d) + n).c_str());
    }
    std::printf(g_fail ? "FAILED %d\n" : "OK\n", g_fail);
    return g_fail ? 1 : 0;
}
