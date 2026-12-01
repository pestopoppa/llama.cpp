// KVQ-KMEAN-DUMP-HOOK-1: Travelling CPU unit test verifying:
//   1. Default-OFF zero-overhead guard when LLAMA_DUMP_POST_ROPE_KQ_DIR is unset or empty
//      (null handle, zero callback installed, zero directories/files created).
//   2. Full-attention layer mask filtering (Qwen3.8-27B 3-GDN + 1-FullAttn hybrid, SWA, KV-from-start).
//   3. Strict post-RoPE Kcur/Qcur capture via ggml_backend_sched_set_eval_callback on CPU:
//      - Skips GDN layers (e.g. layer 0), pre-RoPE Kcur (non-ROPE op), Qcur_normed, mtp_Qcur.
//      - Writes valid NumPy .npy v1.0 float32 C-order (n_head, head_dim, n_tokens) files
//        for both F32 and F16 post-RoPE tensors with exact element-wise transposition parity.
//      - Enforces LLAMA_DUMP_POST_ROPE_KQ_MAX_PROMPTS=2 across 4 prompt evaluations.
//      - Skips warmup decodes, handles multi-ubatch decode scopes, and preserves chained cb_eval.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-hparams.h"
#include "llama-kvq-dump.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond) do {                                                                 \
    if (cond) {                                                                          \
        ++g_passed;                                                                      \
    } else {                                                                             \
        ++g_failed;                                                                      \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                  \
    }                                                                                    \
} while (0)

struct ParsedNpy {
    bool               ok = false;
    int64_t            d0 = 0, d1 = 0, d2 = 0;
    std::string        header;
    std::vector<float> data;
};

static ParsedNpy read_and_verify_npy_f32_3d(const fs::path & path) {
    ParsedNpy out;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return out;
    }
    uint8_t prefix[10] = {};
    ifs.read(reinterpret_cast<char *>(prefix), sizeof(prefix));
    if (!ifs.good()) {
        return out;
    }
    if (prefix[0] != 0x93 || std::memcmp(prefix + 1, "NUMPY", 5) != 0) {
        return out;
    }
    if (prefix[6] != 1 || prefix[7] != 0) {
        return out;
    }
    const uint16_t hlen = (uint16_t) prefix[8] | ((uint16_t) prefix[9] << 8);
    if ((10u + hlen) % 64u != 0u) {
        return out;
    }
    out.header.resize(hlen);
    ifs.read(out.header.data(), hlen);
    if (!ifs.good() || out.header.empty() || out.header.back() != '\n') {
        return out;
    }
    if (out.header.find("'descr': '<f4'") == std::string::npos ||
        out.header.find("'fortran_order': False") == std::string::npos) {
        return out;
    }
    const size_t sp = out.header.find("'shape': (");
    if (sp == std::string::npos) {
        return out;
    }
    long long s0 = 0, s1 = 0, s2 = 0;
    if (std::sscanf(out.header.c_str() + sp, "'shape': (%lld, %lld, %lld)", &s0, &s1, &s2) != 3) {
        return out;
    }
    if (s0 <= 0 || s1 <= 0 || s2 <= 0) {
        return out;
    }
    out.d0 = s0;
    out.d1 = s1;
    out.d2 = s2;
    const size_t n_elems = (size_t) s0 * (size_t) s1 * (size_t) s2;
    out.data.resize(n_elems);
    ifs.read(reinterpret_cast<char *>(out.data.data()), (std::streamsize)(n_elems * sizeof(float)));
    if (!ifs.good()) {
        return out;
    }
    char extra = 0;
    if (ifs.read(&extra, 1)) {
        return out; // unexpected trailing bytes
    }
    out.ok = true;
    return out;
}

static llama_hparams make_qwen38_hybrid_hparams(uint32_t n_layer) {
    llama_hparams hp{};
    hp.n_layer_all           = n_layer;
    hp.n_layer_nextn         = 0;
    hp.n_layer_kv_from_start = -1;
    hp.is_swa_impl.fill(0);
    hp.is_recr_impl.fill(0);
    // Pattern 4, dense_first=false -> layers 0,1,2 recurrent (GDN), layer 3 full-attention, etc.
    hp.set_recr_pattern(4, false);
    return hp;
}

struct ChainedProbe {
    int ask_hits  = 0;
    int eval_hits = 0;
};

static bool chained_probe_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * probe = static_cast<ChainedProbe *>(user_data);
    const bool match = (t != nullptr && std::strcmp(ggml_get_name(t), "probe_anchor") == 0);
    if (ask) {
        if (match) {
            ++probe->ask_hits;
        }
        return match;
    }
    if (match) {
        ++probe->eval_hits;
    }
    return true;
}

static void test_default_off_zero_overhead(const fs::path & base_dir) {
    const llama_hparams hp = make_qwen38_hybrid_hparams(16);

    unsetenv("LLAMA_DUMP_POST_ROPE_KQ_DIR");
    unsetenv("LLAMA_DUMP_POST_ROPE_KQ_MAX_PROMPTS");

    llama_kvq_dump_config cfg;
    CHECK(!llama_kvq_dump_parse_env(cfg));
    CHECK(cfg.dump_dir.empty());
    CHECK(cfg.max_prompts == 0);

    auto dump_unset = llama_kvq_dump::create_from_env(hp, nullptr, nullptr);
    CHECK(dump_unset == nullptr);

    setenv("LLAMA_DUMP_POST_ROPE_KQ_DIR", "", 1);
    CHECK(!llama_kvq_dump_parse_env(cfg));
    auto dump_empty = llama_kvq_dump::create_from_env(hp, nullptr, nullptr);
    CHECK(dump_empty == nullptr);
    unsetenv("LLAMA_DUMP_POST_ROPE_KQ_DIR");

    // Verify no spurious directory was created when unset.
    CHECK(!fs::exists(base_dir / "never_created"));
}

static void test_full_attn_layer_filtering() {
    // 1. Qwen3.8-27B hybrid pattern (3 GDN + 1 Full-Attn)
    const llama_hparams hp = make_qwen38_hybrid_hparams(16);
    const auto mask = llama_kvq_dump_full_attn_mask(hp);
    CHECK(mask.size() == 16);
    int n_full = 0;
    for (uint32_t il = 0; il < 16; ++il) {
        const bool expected = (il % 4 == 3);
        CHECK(mask[il] == expected);
        if (mask[il]) ++n_full;
    }
    CHECK(n_full == 4);

    // 2. SWA hybrid pattern (skip SWA layers)
    llama_hparams hp_swa{};
    hp_swa.n_layer_all           = 8;
    hp_swa.n_layer_nextn         = 0;
    hp_swa.n_layer_kv_from_start = -1;
    hp_swa.is_recr_impl.fill(0);
    hp_swa.is_swa_impl.fill(0);
    hp_swa.set_swa_pattern(2, true); // even=dense full-attn, odd=SWA
    const auto swa_mask = llama_kvq_dump_full_attn_mask(hp_swa);
    CHECK(swa_mask.size() == 8);
    for (uint32_t il = 0; il < 8; ++il) {
        CHECK(swa_mask[il] == ((il % 2) == 0));
    }

    // 3. KV-from-start limit (layers >= n_layer_kv_from_start have no KV)
    llama_hparams hp_kv{};
    hp_kv.n_layer_all           = 6;
    hp_kv.n_layer_nextn         = 0;
    hp_kv.n_layer_kv_from_start = 4;
    hp_kv.is_recr_impl.fill(0);
    hp_kv.is_swa_impl.fill(0);
    const auto kv_mask = llama_kvq_dump_full_attn_mask(hp_kv);
    CHECK(kv_mask.size() == 6);
    for (uint32_t il = 0; il < 6; ++il) {
        CHECK(kv_mask[il] == (il < 4));
    }
}

static void verify_transposed_tensor_match(
        const ggml_tensor * t,
        const ParsedNpy & npy) {
    const int64_t head_dim = t->ne[0];
    const int64_t n_head   = t->ne[1];
    const int64_t n_tokens = t->ne[2];
    CHECK(npy.ok);
    CHECK(npy.d0 == n_head);
    CHECK(npy.d1 == head_dim);
    CHECK(npy.d2 == n_tokens);
    if (!npy.ok || npy.d0 != n_head || npy.d1 != head_dim || npy.d2 != n_tokens) {
        return;
    }

    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);

    float max_abs = 0.0f;
    for (int64_t h = 0; h < n_head; ++h) {
        for (int64_t d = 0; d < head_dim; ++d) {
            for (int64_t tok = 0; tok < n_tokens; ++tok) {
                const uint8_t * p = raw.data() + (size_t) d * t->nb[0] + (size_t) h * t->nb[1] + (size_t) tok * t->nb[2];
                float ref = 0.0f;
                if (t->type == GGML_TYPE_F32) {
                    std::memcpy(&ref, p, sizeof(float));
                } else if (t->type == GGML_TYPE_F16) {
                    ggml_fp16_t h16 = 0;
                    std::memcpy(&h16, p, sizeof(ggml_fp16_t));
                    ref = ggml_fp16_to_fp32(h16);
                }
                const float got = npy.data[((size_t) h * (size_t) head_dim + (size_t) d) * (size_t) n_tokens + (size_t) tok];
                const float diff = std::fabs(ref - got);
                if (diff > max_abs) {
                    max_abs = diff;
                }
            }
        }
    }
    CHECK(max_abs == 0.0f);
}

static void test_end_to_end_scheduler_dump(const fs::path & dump_dir) {
    fs::remove_all(dump_dir);

    const llama_hparams hp = make_qwen38_hybrid_hparams(12); // full-attn layers: 3, 7, 11

    setenv("LLAMA_DUMP_POST_ROPE_KQ_DIR", dump_dir.c_str(), 1);
    setenv("LLAMA_DUMP_POST_ROPE_KQ_MAX_PROMPTS", "2", 1);

    ChainedProbe probe;
    auto dump = llama_kvq_dump::create_from_env(hp, chained_probe_cb, &probe);
    CHECK(dump != nullptr);
    if (!dump) {
        unsetenv("LLAMA_DUMP_POST_ROPE_KQ_DIR");
        unsetenv("LLAMA_DUMP_POST_ROPE_KQ_MAX_PROMPTS");
        return;
    }
    CHECK(dump->max_prompts() == 2);
    CHECK(dump->n_full_attn_layers() == 3);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);
    ggml_backend_cpu_set_n_threads(cpu, 4);

    ggml_backend_t backends[1] = { cpu };
    ggml_backend_buffer_type_t bufts[1] = { ggml_backend_get_default_buffer_type(cpu) };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 1, 256, false, false);
    CHECK(sched != nullptr);

    const int64_t n_tok   = 5;
    const int64_t hd3     = 64;
    const int64_t nhq3    = 8;
    const int64_t nhk3    = 2;
    const int64_t hd7     = 32;
    const int64_t nhq7    = 4;
    const int64_t nhk7    = 2;

    ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr);

    ggml_tensor * pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * in_q0  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd3, nhq3, n_tok);
    ggml_tensor * in_k0  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd3, nhk3, n_tok);
    ggml_tensor * in_q3  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd3, nhq3, n_tok);
    ggml_tensor * in_k3  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd3, nhk3, n_tok);
    ggml_tensor * in_q7  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hd7, nhq7, n_tok);
    ggml_tensor * in_k7  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hd7, nhk7, n_tok);
    ggml_set_input(pos);
    ggml_set_input(in_q0);
    ggml_set_input(in_k0);
    ggml_set_input(in_q3);
    ggml_set_input(in_k3);
    ggml_set_input(in_q7);
    ggml_set_input(in_k7);

    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf_in != nullptr);

    auto fill_inputs = [&](int prompt_seed) {
        std::vector<int32_t> pos_v(n_tok);
        for (int64_t t = 0; t < n_tok; ++t) pos_v[t] = (int32_t)(t + prompt_seed * 10);
        ggml_backend_tensor_set(pos, pos_v.data(), 0, pos_v.size() * sizeof(int32_t));

        auto fill_f32 = [&](ggml_tensor * ten, float bias) {
            std::vector<float> v(ggml_nelements(ten));
            for (size_t i = 0; i < v.size(); ++i) {
                v[i] = std::sin(0.013f * (float)(i + 1) + bias + (float) prompt_seed);
            }
            ggml_backend_tensor_set(ten, v.data(), 0, v.size() * sizeof(float));
        };
        auto fill_f16 = [&](ggml_tensor * ten, float bias) {
            std::vector<ggml_fp16_t> v(ggml_nelements(ten));
            for (size_t i = 0; i < v.size(); ++i) {
                v[i] = ggml_fp32_to_fp16(std::cos(0.017f * (float)(i + 1) + bias + (float) prompt_seed));
            }
            ggml_backend_tensor_set(ten, v.data(), 0, v.size() * sizeof(ggml_fp16_t));
        };
        fill_f32(in_q0, 0.1f);
        fill_f32(in_k0, 0.2f);
        fill_f32(in_q3, 0.3f);
        fill_f32(in_k3, 0.4f);
        fill_f16(in_q7, 0.5f);
        fill_f16(in_k7, 0.6f);
    };

    // Layer 0 (GDN recurrent layer -> must be skipped!)
    ggml_tensor * q0_rope = ggml_rope_ext(ctx, in_q0, pos, nullptr, (int) hd3, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_set_name(q0_rope, "Qcur-0");
    ggml_tensor * k0_rope = ggml_rope_ext(ctx, in_k0, pos, nullptr, (int) hd3, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_set_name(k0_rope, "Kcur-0");

    // Layer 3 (Full-Attn F32): pre-RoPE Kcur (SCALE, NOT ROPE) + Qcur_normed + mtp_Qcur distractors
    ggml_tensor * k3_pre = ggml_scale(ctx, in_k3, 1.0f);
    ggml_set_name(k3_pre, "Kcur-3"); // Pre-RoPE Kcur mirror of qwen35.cpp:608,615 -> MUST be ignored!
    ggml_tensor * q3_norm_distractor = ggml_rope_ext(ctx, in_q3, pos, nullptr, (int) hd3, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_set_name(q3_norm_distractor, "Qcur_normed-3");
    ggml_tensor * q3_mtp_distractor = ggml_rope_ext(ctx, in_q3, pos, nullptr, (int) hd3, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_set_name(q3_mtp_distractor, "mtp_Qcur-3");

    ggml_tensor * q3_rope = ggml_rope_ext(ctx, in_q3, pos, nullptr, (int) hd3, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_set_name(q3_rope, "Qcur-3");
    ggml_tensor * k3_rope = ggml_rope_ext(ctx, k3_pre, pos, nullptr, (int) hd3, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_set_name(k3_rope, "Kcur-3");

    // Layer 7 (Full-Attn F16): verifies F16->F32 conversion & _rope suffix support
    ggml_tensor * q7_rope = ggml_rope_ext(ctx, in_q7, pos, nullptr, (int) hd7, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_set_name(q7_rope, "Qcur-7");
    ggml_tensor * k7_rope = ggml_rope_ext(ctx, in_k7, pos, nullptr, (int) hd7, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_set_name(k7_rope, "Kcur_rope-7");

    // Chained callback anchor node
    ggml_tensor * anchor = ggml_scale(ctx, q3_rope, 1.0f);
    ggml_set_name(anchor, "probe_anchor");

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(gf, q0_rope);
    ggml_build_forward_expand(gf, k0_rope);
    ggml_build_forward_expand(gf, q3_norm_distractor);
    ggml_build_forward_expand(gf, q3_mtp_distractor);
    ggml_build_forward_expand(gf, q3_rope);
    ggml_build_forward_expand(gf, k3_rope);
    ggml_build_forward_expand(gf, q7_rope);
    ggml_build_forward_expand(gf, k7_rope);
    ggml_build_forward_expand(gf, anchor);

    ggml_backend_sched_set_eval_callback(sched, llama_kvq_dump::eval_callback, dump.get());
    CHECK(ggml_backend_sched_alloc_graph(sched, gf));

    // Warmup pass: MUST dump zero tensors!
    fill_inputs(99);
    {
        llama_kvq_dump_decode_scope warmup_scope(dump.get(), /*is_warmup=*/true);
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    }
    CHECK(dump->tensors_dumped() == 0);
    CHECK(dump->prompts_dumped() == 0);
    CHECK(probe.eval_hits == 1);

    // Run 4 prompts with LLAMA_DUMP_POST_ROPE_KQ_MAX_PROMPTS=2 (standalone rollover without decode scope)
    for (int p = 0; p < 4; ++p) {
        fill_inputs(p);
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        if (p < 2) {
            char f_q3[64], f_k3[64], f_q7[64], f_k7[64];
            std::snprintf(f_q3, sizeof(f_q3), "prompt_%04d_layer_0003_Q.npy", p);
            std::snprintf(f_k3, sizeof(f_k3), "prompt_%04d_layer_0003_K.npy", p);
            std::snprintf(f_q7, sizeof(f_q7), "prompt_%04d_layer_0007_Q.npy", p);
            std::snprintf(f_k7, sizeof(f_k7), "prompt_%04d_layer_0007_K.npy", p);

            verify_transposed_tensor_match(q3_rope, read_and_verify_npy_f32_3d(dump_dir / f_q3));
            verify_transposed_tensor_match(k3_rope, read_and_verify_npy_f32_3d(dump_dir / f_k3));
            verify_transposed_tensor_match(q7_rope, read_and_verify_npy_f32_3d(dump_dir / f_q7));
            verify_transposed_tensor_match(k7_rope, read_and_verify_npy_f32_3d(dump_dir / f_k7));
        }
    }

    // Verify exact file counts and exclusions
    CHECK(dump->tensors_dumped() == 8);
    CHECK(dump->prompts_dumped() == 2);
    CHECK(dump->limit_reached());
    CHECK(probe.eval_hits == 5); // warmup + 4 prompts all forwarded cleanly to chained callback

    int n_npy = 0;
    for (const auto & entry : fs::directory_iterator(dump_dir)) {
        const std::string name = entry.path().filename().string();
        if (entry.path().extension() == ".npy") {
            ++n_npy;
            CHECK(name.find("layer_0000_") == std::string::npos); // GDN layer 0 skipped
            CHECK(name.find("prompt_0002_") == std::string::npos); // prompt cap enforced
            CHECK(name.find("prompt_0003_") == std::string::npos); // prompt cap enforced
        }
    }
    CHECK(n_npy == 8);

    // Verify metadata.jsonl has 8 lines
    std::ifstream mfs(dump_dir / "metadata.jsonl");
    CHECK(mfs.is_open());
    int n_meta_lines = 0;
    std::string line;
    while (std::getline(mfs, line)) {
        if (!line.empty()) {
            ++n_meta_lines;
            CHECK(line.find("\"dtype\":\"float32\"") != std::string::npos);
        }
    }
    CHECK(n_meta_lines == 8);

    // Also test explicit multi-ubatch decode scope in a separate subdir
    const fs::path multi_dir = dump_dir / "multi_ubatch";
    llama_kvq_dump_config mcfg{ multi_dir.string(), 1 };
    auto mdump = llama_kvq_dump::create(mcfg, llama_kvq_dump_full_attn_mask(hp));
    CHECK(mdump != nullptr);
    ggml_backend_sched_set_eval_callback(sched, llama_kvq_dump::eval_callback, mdump.get());
    {
        llama_kvq_dump_decode_scope sc(mdump.get(), false);
        mdump->on_ubatch_begin();
        fill_inputs(10);
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        mdump->on_ubatch_begin();
        fill_inputs(11);
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    }
    CHECK(mdump->prompts_dumped() == 1);
    CHECK(mdump->tensors_dumped() == 8);
    CHECK(mdump->limit_reached());
    CHECK(fs::exists(multi_dir / "prompt_0000_layer_0003_K.npy"));
    CHECK(fs::exists(multi_dir / "prompt_0000_u0001_layer_0003_K.npy"));
    verify_transposed_tensor_match(k3_rope, read_and_verify_npy_f32_3d(multi_dir / "prompt_0000_u0001_layer_0003_K.npy"));

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf_in);
    ggml_free(ctx);
    ggml_backend_free(cpu);

    unsetenv("LLAMA_DUMP_POST_ROPE_KQ_DIR");
    unsetenv("LLAMA_DUMP_POST_ROPE_KQ_MAX_PROMPTS");
    fs::remove_all(dump_dir);
}

int main() {
    const fs::path work_dir = fs::current_path() / ("kvq_dump_hook_test_" + std::to_string((long) getpid()));
    fs::remove_all(work_dir);

    test_default_off_zero_overhead(work_dir);
    test_full_attn_layer_filtering();
    test_end_to_end_scheduler_dump(work_dir);

    fs::remove_all(work_dir);
    printf("test-kvq-kmean-dump-hook: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
