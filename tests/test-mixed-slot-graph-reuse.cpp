#include "../src/models/models.h"
#include "../src/llama-adapter.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-model-loader.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

struct probe_graph : llama_model_qwen4exp::graph {
    probe_graph(const llama_model & model, const llm_graph_params & p) : graph(model, p, no_build_t{}) {}
    using graph::build_qsa_top_k;
    using graph::build_ple;
};

struct fixture {
    llama_model_qwen4exp model{llama_model_default_params()};
    ggml_context_ptr weights;
    ggml_backend_buffer_ptr weight_buffer;
    std::unique_ptr<llama_memory_hybrid_idx> mem;
    ggml_backend_ptr cpu{ggml_backend_cpu_init()};
    llama_adapter_loras loras;
    llm_graph_result result{8192};
    ggml_backend_buffer_ptr graph_buffer;
    ggml_tensor * top = nullptr;
    ggml_tensor * ple = nullptr;
    ggml_tensor * keys = nullptr;
    ggml_tensor * pooled = nullptr;
    ggml_tensor * scores = nullptr;
    uint32_t np;
    uint32_t reused = 0;
    bool cached;

    fixture(uint32_t np, bool cached, uint32_t rollback) : np(np), cached(cached) {
        ggml_backend_cpu_set_n_threads(cpu.get(), 1);
        auto & hp = model.hparams;
        model.arch = LLM_ARCH_QWEN4EXP;
        hp.n_layer_all = 1;
        hp.n_embd = 32;
        hp.n_ctx_train = 1024;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = hp.n_embd_head_v_full = 32;
        hp.n_rot_full = 32;
        hp.rope_type = LLAMA_ROPE_TYPE_MROPE;
        hp.f_norm_rms_eps = 1e-5f;
        hp.ssm_d_conv = 2;
        hp.ssm_d_inner = hp.ssm_d_state = hp.ssm_n_group = 1;
        hp.indexer_head_size = 32;
        hp.indexer_n_head = 1;
        hp.indexer_top_k = 32;
        hp.dsv4_compress_ratios[0] = 4;
        hp.dsv4_hc_mult = 1;
        hp.ple_n_heads = 1;
        hp.is_ple_impl.set(0);
        hp.ple_ngram_size = 2;
        hp.ple_heads_per_ngram = 1;
        hp.ple_head_dim = 32;
        hp.ple_conv_kernel = 2;
        hp.ple_head_vocab_sizes[0] = 64;
        hp.ple_eos_token_id = 63;
        model.layers.resize(1);

        gguf_context_ptr meta{gguf_init_empty()};
        gguf_set_val_str(meta.get(), "general.architecture", "qwen4exp");
        gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
        gguf_set_val_u32(meta.get(), "qwen4exp.vocab_size", 64);
        std::vector<std::string> splits;
        llama_model_loader loader(meta.get(), nullptr, nullptr, "", splits, nullptr,
                false, false, false, true, false, nullptr, nullptr);
        model.vocab.load(loader, LLM_KV(LLM_ARCH_QWEN4EXP));

        weights.reset(ggml_init({1u << 20, nullptr, true}));
        auto tensor = [&](int64_t a, int64_t b = 1, int64_t c = 1) {
            return ggml_new_tensor_3d(weights.get(), GGML_TYPE_F32, a, b, c);
        };
        model.tok_embd = tensor(32, 64);
        model.per_layer_tok_embd = tensor(32, 64);
        auto & l = model.layers[0];
        l.index_k_proj = tensor(32, 32);
        l.index_q_proj = tensor(32, 32);
        l.index_k_norm = tensor(32);
        l.index_q_norm = tensor(32);
        l.ple_key = tensor(32, 32);
        l.ple_value = tensor(32, 32);
        l.ple_norm_key = tensor(32);
        l.ple_norm_query = tensor(32);
        l.ple_norm_conv = tensor(32);
        l.ple_conv1d = tensor(2, 1, 32);
        weight_buffer.reset(ggml_backend_alloc_ctx_tensors(weights.get(), cpu.get()));
        CHECK(weight_buffer);
        for (auto * t = ggml_get_first_tensor(weights.get()); t; t = ggml_get_next_tensor(weights.get(), t)) {
            std::vector<float> data(ggml_nelements(t));
            for (size_t i = 0; i < data.size(); ++i) { data[i] = float(int(i % 23) - 11)/32; }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
        for (auto * t : {l.index_k_norm, l.index_q_norm, l.ple_norm_key, l.ple_norm_query, l.ple_norm_conv}) {
            std::vector<float> data(32, 1.0f);
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
        setenv("LLAMA_QSA_IDXK_CACHE", cached ? "1" : "0", 1);
        mem.reset(new llama_memory_hybrid_idx(model, GGML_TYPE_F32, GGML_TYPE_F32, false,
                1024, 256, 0, LLAMA_SWA_TYPE_NONE, GGML_TYPE_F32, GGML_TYPE_F32,
                np, np, rollback, false, false, false,
                [](int32_t) { return true; }, [](int32_t) { return true; }, [](int32_t) { return true; }));
        CHECK(bool(mem->get_idxk()) == cached);
        mem->clear(true);
    }

    llama_memory_context_ptr batch(const std::vector<llama_seq_id> & slots, uint32_t count, llama_pos start) {
        llama_batch b = llama_batch_init(slots.size()*count, 0, 1);
        for (auto s : slots) {
            for (uint32_t t = 0; t < count; ++t) {
                const int i = b.n_tokens++;
                b.token[i] = (s + t + start) % 61;
                b.pos[i] = start + t;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = s;
                b.logits[i] = true;
            }
        }
        llama_batch_allocr alloc(1);
        CHECK(alloc.init(b, model.vocab, nullptr, 32, np, false));
        auto ctx = mem->init_batch(alloc, std::max<uint32_t>(2048, b.n_tokens + 1), false);
        llama_batch_free(b);
        CHECK(ctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
        return ctx;
    }

    void seed() {
        std::vector<llama_seq_id> all(np);
        std::iota(all.begin(), all.end(), 0);
        auto ctx = batch(all, 600, 0);
        CHECK(ctx->apply());
        CHECK(!ctx->next());
        // Distinct stream data exposes accidental use of the missing slot's cache.
        for (auto * cache : {mem->get_mem_attn(), mem->get_mem_idx()}) {
            auto * t = cache->get_k_storage(0);
            std::vector<float> data(ggml_nelements(t));
            for (size_t i = 0; i < data.size(); ++i) { data[i] = float((i/32 + 7*(i/(32*1024))) % 101)/64; }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }

    std::vector<uint8_t> step(const std::vector<llama_seq_id> & slots, llama_pos pos, bool expect_reuse) {
        auto owner = batch(slots, 1, pos);
        CHECK(owner->apply());
        auto * ctx = static_cast<llama_memory_hybrid_idx_context *>(owner.get());
        const auto & ub = ctx->get_ubatch();
        CHECK(ub.n_tokens == slots.size());
        CHECK(ctx->get_n_stream() == slots.size());
        const auto & plan = ctx->get_idxk_plan(4);
        if (cached) {
            CHECK(plan.on);
            CHECK(plan.streams == std::vector<uint32_t>(slots.begin(), slots.end()));
            if (expect_reuse) { CHECK(plan.c > 0); }
        }
        llm_graph_params p{};
        p.arch = model.arch;
        p.hparams = model.hparams;
        p.cparams.n_ctx = 1024*np;
        p.cparams.n_seq_max = np;
        p.cparams.n_rs_seq = mem->get_mem_recr()->n_rs_seq;
        p.cparams.causal_attn = true;
        p.cparams.rope_freq_base = 10000;
        p.cparams.rope_freq_scale = p.cparams.yarn_attn_factor = 1;
        p.cparams.n_ctx_orig_yarn = 1024;
        p.ubatch = ub;
        p.mctx = ctx;
        p.loras = &loras;
        p.n_outputs = ub.n_tokens;
        p.res = &result;
        p.cb = [this](const llama_ubatch &, ggml_tensor * t, const char * name, int) {
            if (std::strcmp(name, "indexer_k") == 0) { pooled = t; }
            if (std::strcmp(name, "indexer_score") == 0) { scores = t; }
        };
        const bool reuse = result.can_reuse(p);
        if (expect_reuse && !reuse) {
            std::fprintf(stderr, "reuse miss pos=%d cached=%d n=%u streams=%u c=%u n_rs=%u head=%u zero=%d identity=%d\n",
                    pos, cached, ub.n_tokens, ctx->get_n_stream(), plan.c, ctx->get_recr()->get_n_rs(),
                    ctx->get_recr()->get_head(), ctx->get_recr()->get_rs_z(), ctx->get_recr()->s_copy_is_identity(ub.n_seqs));
            for (size_t i = 0; i < result.inputs.size(); ++i) {
                std::fprintf(stderr, "input %zu reuse=%d\n", i, result.inputs[i]->can_reuse(p));
            }
        }
        if (expect_reuse) { CHECK(reuse); ++reused; }
        if (!reuse) {
            graph_buffer.reset();
            result.reset();
            probe_graph g(model, p);
            auto * x = g.build_inp_embd(model.tok_embd);
            auto * inp = g.build_inp_mem_hybrid();
            auto * positions = g.build_inp_pos();
            ggml_build_forward_expand(g.gf, g.build_inp_out_ids());
            int sections[4] = {8, 8, 8, 8};
            top = g.build_qsa_top_k(ctx, x, positions, inp->get_attn()->self_kq_mask, sections, 0);
            ple = g.build_ple(inp->get_recr(), ctx, ggml_reshape_3d(g.ctx0, x, 32, 1, ub.n_tokens), 0);
            keys = ggml_cont(g.ctx0, ctx->get_attn()->get_k(g.ctx0, 0));
            ggml_build_forward_expand(g.gf, top);
            ggml_build_forward_expand(g.gf, ple);
            ggml_build_forward_expand(g.gf, keys);
            graph_buffer.reset(ggml_backend_alloc_ctx_tensors(g.ctx0, cpu.get()));
            CHECK(graph_buffer);
            CHECK(result.inputs.size() == 6);
        }
        result.set_inputs(&ub);
        if (cached && expect_reuse && pos == 605 && llama_qsa_incr_input_enabled()) {
            ggml_context_ptr probe{ggml_init({1u << 20, nullptr, true})};
            const auto nk = ctx->get_idx()->get_n_kv();
            const auto ns = ctx->get_n_stream();
            const auto nb = (nk + 3)/4;
            auto * cb = ggml_new_tensor_2d(probe.get(), GGML_TYPE_I32, nk, ns);
            auto * bc = ggml_new_tensor_2d(probe.get(), GGML_TYPE_I32, 4*nb, ns);
            auto * bp = ggml_new_tensor_1d(probe.get(), GGML_TYPE_I32, 4*(nb - plan.c)*ns);
            auto * bias = ggml_new_tensor_3d(probe.get(), GGML_TYPE_F32, nb, 1, ns);
            for (auto * t : {cb, bc, bp, bias}) {
                ggml_backend_tensor_set_input_dirty(t, 0, ggml_nbytes(t));
            }
            ggml_backend_buffer_ptr buffer{ggml_backend_alloc_ctx_tensors(probe.get(), cpu.get())};
            CHECK(buffer);
            llama_memory_hybrid_idx_context::qsa_input_state state;
            ctx->set_input_qsa(cb, bc, bp, bias, &ub, 4, true, plan.c, &state);
            CHECK(state.n == 1);
            CHECK(state.seqs == slots);
        }
        CHECK(ggml_backend_graph_compute(cpu.get(), result.get_gf()) == GGML_STATUS_SUCCESS);
        CHECK(pooled && scores);
        std::vector<uint8_t> bytes;
        for (auto * t : {top, ple, pooled, scores}) {
            const size_t offset = bytes.size();
            bytes.resize(offset + ggml_nbytes(t));
            ggml_backend_tensor_get(t, bytes.data() + offset, 0, ggml_nbytes(t));
        }
        const auto * storage = mem->get_mem_attn()->get_k_storage(0);
        const size_t stream_bytes = ggml_nbytes(keys)/slots.size();
        std::vector<uint8_t> selected(ggml_nbytes(keys)), reference(stream_bytes);
        ggml_backend_tensor_get(keys, selected.data(), 0, selected.size());
        for (size_t s = 0; s < slots.size(); ++s) {
            ggml_backend_tensor_get(storage, reference.data(), slots[s]*storage->nb[2], stream_bytes);
            CHECK(std::memcmp(selected.data() + s*stream_bytes, reference.data(), stream_bytes) == 0);
        }
        CHECK(!ctx->next());
        return bytes;
    }
};

static void test_split_churn(fixture & f) {
    std::vector<llama_seq_id> slots(f.np);
    std::iota(slots.begin(), slots.end(), 0);
    slots.erase(slots.begin() + (f.np == 4 ? 2 : 3));
    llama_batch b = llama_batch_init(slots.size(), 0, 1);
    for (auto s : slots) {
        const int i = b.n_tokens++;
        b.token[i] = 1; b.pos[i] = 600;
        b.n_seq_id[i] = 1; b.seq_id[i][0] = s; b.logits[i] = true;
    }
    llama_batch_allocr alloc(1);
    CHECK(alloc.init(b, f.model.vocab, nullptr, 32, f.np, false));
    llm_graph_params previous{};
    unsigned misses = 0;
    for (int step = 0; step < 45; ++step) {
        alloc.split_reset();
        for (int part = 0; part < 2; ++part) {
            llm_graph_params next{};
            next.ubatch = alloc.split_equal(2048, true, 0);
            next.n_outputs = next.ubatch.n_tokens;
            CHECK(next.ubatch.n_tokens == (f.np == 4 ? (part ? 1u : 2u) : (part ? 4u : 3u)));
            CHECK(!previous.allow_reuse(next));
            ++misses;
            previous = next;
        }
        CHECK(alloc.split_equal(2048, true, 0).n_tokens == 0);
    }
    llama_batch_free(b);
    CHECK(misses == 90);
    std::printf("PASS baseline %u-of-%u: 90/90 allow_reuse misses over 45 split decode steps\n", f.np - 1, f.np);
}

static void test_cache_views(fixture & f) {
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (bool transposed : {false, true}) {
            llama_kv_cache kv(f.model, f.model.hparams, type, type, transposed, false, false,
                    1024, f.np, 256, 0, LLAMA_SWA_TYPE_NONE, nullptr,
                    [](int32_t) { return true; }, nullptr, nullptr);
            llama_kv_cache::slot_info info{};
            info.s0 = 0; info.s1 = f.np - 1;
            for (uint32_t s = 0; s < f.np; ++s) {
                if (s == (f.np == 4 ? 2u : 3u)) { continue; }
                info.strm.push_back(s);
                info.idxs.push_back({0});
            }
            ggml_context_ptr ctx{ggml_init({1u << 20, nullptr, true})};
            llama_kv_cache_context full(&kv);
            auto * all_k = full.get_k(ctx.get(), 0);
            auto * all_v = full.get_v(ctx.get(), 0);
            for (auto * t : {all_k, all_v}) {
                std::vector<uint8_t> data(ggml_nbytes(t));
                for (size_t i = 0; i < data.size(); ++i) { data[i] = (13*i + 17*(i/t->nb[3])) % 251; }
                ggml_backend_tensor_set(t, data.data(), 0, data.size());
            }
            auto * k = ggml_cont(ctx.get(), kv.get_k(ctx.get(), 0, 768, info));
            auto * v = ggml_cont(ctx.get(), kv.get_v(ctx.get(), 0, 768, info));
            auto * graph = ggml_new_graph_custom(ctx.get(), 256, false);
            ggml_build_forward_expand(graph, k);
            ggml_build_forward_expand(graph, v);
            ggml_backend_buffer_ptr buffer{ggml_backend_alloc_ctx_tensors(ctx.get(), f.cpu.get())};
            CHECK(buffer);
            CHECK(ggml_backend_graph_compute(f.cpu.get(), graph) == GGML_STATUS_SUCCESS);
            for (auto * packed : {k, v}) {
                for (size_t s = 0; s < info.n_stream(); ++s) {
                    llama_kv_cache::slot_info single{};
                    single.s0 = single.s1 = info.strm[s];
                    single.strm = {info.strm[s]}; single.idxs = {{0}};
                    auto * ref = packed == k ? kv.get_k(ctx.get(), 0, 768, single) : kv.get_v(ctx.get(), 0, 768, single);
                    const auto * dst = (const uint8_t *) packed->data + s*packed->nb[3];
                    const auto * src = (const uint8_t *) ref->data;
                    const size_t row = ggml_row_size(ref->type, ref->ne[0]);
                    for (int64_t j = 0; j < ref->ne[2]; ++j) {
                        for (int64_t i = 0; i < ref->ne[1]; ++i) {
                            CHECK(std::memcmp(dst + j*packed->nb[2] + i*packed->nb[1],
                                    src + j*ref->nb[2] + i*ref->nb[1], row) == 0);
                        }
                    }
                }
            }
        }
    }
    std::printf("PASS %u-of-%u K/V byte parity: F32/F16/Q8_0, both V layouts, padded stream strides\n", f.np - 1, f.np);
}

int main() {
    for (uint32_t np : {4u, 8u}) {
        for (uint32_t rollback : {0u, 2u}) {
            fixture cache(np, true, rollback), full(np, false, rollback);
            cache.seed(); full.seed();
            if (rollback == 0) {
                test_split_churn(cache);
                test_cache_views(cache);
            } else {
                std::vector<llama_seq_id> sparse(np);
                std::iota(sparse.begin(), sparse.end(), 0);
                auto snapshots = cache.batch(sparse, 2, 600);
                CHECK(snapshots->apply());
                CHECK(!snapshots->next());
                sparse.erase(sparse.begin() + (np == 4 ? 2 : 3));
                auto guarded = cache.batch(sparse, 1, 602);
                CHECK(guarded->get_ubatch().n_tokens == (np == 4 ? 2u : 3u));
                std::puts("PASS inactive rollback snapshot guard retains sequential splitting");
                cache.mem->clear(true);
                cache.seed();
            }
            std::vector<llama_seq_id> slots(np);
            std::iota(slots.begin(), slots.end(), 0);
            for (int step = 0; step < 3; ++step) {
                CHECK(cache.step(slots, 600 + step, step == 2) == full.step(slots, 600 + step, step == 2));
            }
            slots.erase(slots.begin() + (np == 4 ? 2 : 3));
            for (int step = 0; step < 47; ++step) {
                CHECK(cache.step(slots, 603 + step, step > 1) == full.step(slots, 603 + step, step > 1));
            }
            CHECK(cache.reused == 46);
            std::printf("PASS %u-of-%u rollback=%u: 45 steady reuses, idxk hits, bitwise full-recompute parity\n", np - 1, np, rollback);
        }
    }
}
