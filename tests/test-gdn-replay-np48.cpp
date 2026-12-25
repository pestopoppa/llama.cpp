// CPU replay vs full recurrent snapshots, including the memory and convolution graphs.
#include "models/models.h"
#include "llama-io.h"
#include "llama-adapter.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model-loader.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

constexpr uint32_t W = 8, KV_SIZE = 2048;
constexpr int64_t D = 128, H = 2, C = 4*D;
using outputs = std::map<llama_seq_id, std::vector<uint8_t>>;

struct writer : llama_io_write_i {
    std::vector<uint8_t> bytes;
    void write(const void * src, size_t n) override {
        const auto * p = static_cast<const uint8_t *>(src);
        bytes.insert(bytes.end(), p, p + n);
    }
    void write_tensor(ggml_tensor * t, size_t offset, size_t n) override {
        const size_t start = bytes.size();
        bytes.resize(start + n);
        ggml_backend_tensor_get(t, bytes.data() + start, offset, n);
    }
    size_t n_bytes() override { return bytes.size(); }
};

struct reader : llama_io_read_i {
    const std::vector<uint8_t> & bytes;
    size_t offset = 0;
    explicit reader(const std::vector<uint8_t> & bytes) : bytes(bytes) {}
    void read(void * dst, size_t n) override {
        if (n > bytes.size() - offset) { throw std::runtime_error("short checkpoint"); }
        std::memcpy(dst, bytes.data() + offset, n);
        offset += n;
    }
    void read_tensor(ggml_tensor * t, size_t start, size_t n) override {
        if (n > bytes.size() - offset) { throw std::runtime_error("short tensor"); }
        ggml_backend_tensor_set(t, bytes.data() + offset, start, n);
        offset += n;
    }
    size_t n_bytes() override { return offset; }
};

struct probe_graph : llama_model_qwen4exp::graph {
    probe_graph(const llama_model & model, const llm_graph_params & p) : graph(model, p, no_build_t{}) {}
    using graph::build_conv_state_at;
    using graph::build_ple;
};

struct fixture {
    llama_model_qwen4exp model{llama_model_default_params()};
    ggml_backend_ptr cpu{ggml_backend_cpu_init()};
    ggml_context_ptr weights;
    ggml_backend_buffer_ptr weight_buffer;
    llama_adapter_loras loras;
    std::unique_ptr<llama_memory_hybrid> mem;
    uint32_t np;
    bool replay;
    bool ple;
    uint32_t max_group = 0;
    uint32_t n_parts = 0;

    fixture(uint32_t np, llm_arch arch, bool replay, bool unified) :
        np(np), replay(replay), ple(arch == LLM_ARCH_QWEN4EXP) {
        CHECK(cpu);
        ggml_backend_cpu_set_n_threads(cpu.get(), 1);
        model.arch = arch;
        auto & hp = model.hparams;
        hp.n_layer_all = 2;
        hp.n_embd = 32;
        hp.n_ctx_train = KV_SIZE;
        hp.f_norm_rms_eps = 1e-5f;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = hp.n_embd_head_v_full = 32;
        hp.ssm_d_state = D;
        hp.ssm_d_inner = H*D;
        hp.ssm_dt_rank = H;
        hp.ssm_n_group = 1;
        hp.ssm_d_conv = 4;
        hp.is_recr_impl.fill(0);
        hp.is_recr_impl[0] = 1;
        hp.is_recr_impl[1] = 1;
        if (ple) {
            hp.dsv4_hc_mult = 1;
            hp.ple_n_heads = 2;
            hp.ple_heads_per_ngram = 1;
            hp.ple_head_dim = 16;
            hp.ple_eos_token_id = 63;
            hp.ple_head_vocab_sizes[0] = hp.ple_head_vocab_sizes[1] = 64;
            hp.ple_head_offsets[1] = 64;
            hp.ple_layer_multipliers[0] = 3;
            hp.ple_layer_multipliers[1] = 5;
            hp.ple_layer_multipliers[2] = 7;
            hp.ple_conv_kernel = 3;
            hp.ple_ngram_size = 3;
            hp.is_ple_impl.set(0);
            hp.is_ple_impl.set(1);
            hp.indexer_head_size = 32;
        }
        model.layers.resize(2);
        if (ple) {
            weights.reset(ggml_init({1u << 20, nullptr, true}));
            CHECK(weights);
            auto tensor = [&](int64_t a, int64_t b = 1, int64_t c = 1) {
                return ggml_new_tensor_3d(weights.get(), GGML_TYPE_F32, a, b, c);
            };
            model.per_layer_tok_embd = tensor(16, 128);
            for (auto & layer : model.layers) {
                layer.ple_key = tensor(32, 32);
                layer.ple_value = tensor(32, 32);
                layer.ple_norm_key = tensor(32);
                layer.ple_norm_query = tensor(32);
                layer.ple_norm_conv = tensor(32);
                layer.ple_conv1d = tensor(3, 1, 32);
            }
            weight_buffer.reset(ggml_backend_alloc_ctx_tensors(weights.get(), cpu.get()));
            CHECK(weight_buffer);
            for (auto * t = ggml_get_first_tensor(weights.get()); t; t = ggml_get_next_tensor(weights.get(), t)) {
                std::vector<float> data(ggml_nelements(t));
                for (size_t j = 0; j < data.size(); ++j) { data[j] = float(int((37*j + 11) % 101) - 50)/127; }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            }
            for (auto & layer : model.layers) {
                for (auto * t : {layer.ple_norm_key, layer.ple_norm_query, layer.ple_norm_conv}) {
                    std::vector<float> data(32, 1.0f);
                    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
                }
            }
        }
        const std::string name = llm_arch_name(arch);
        gguf_context_ptr meta{gguf_init_empty()};
        gguf_set_val_str(meta.get(), "general.architecture", name.c_str());
        gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
        gguf_set_val_u32(meta.get(), (name + ".vocab_size").c_str(), 64);
        std::vector<std::string> splits;
        llama_model_loader loader(meta.get(), nullptr, nullptr, "", splits, nullptr,
                false, false, false, true, false, nullptr, nullptr);
        model.vocab.load(loader, LLM_KV(arch));
        const auto all = [](int32_t) { return true; };
        // One spare ID lets a new sequence reuse an evicted cell while np-1 slots remain live.
        if (ple) {
            mem.reset(new llama_memory_hybrid_idx(model, GGML_TYPE_F32, GGML_TYPE_F32, false,
                    KV_SIZE, 32, 0, LLAMA_SWA_TYPE_NONE, GGML_TYPE_F32, GGML_TYPE_F32,
                    np + 1, np + 1, W, replay, false, unified, all, all, all));
        } else {
            mem.reset(new llama_memory_hybrid(model, GGML_TYPE_F32, GGML_TYPE_F32, false,
                    KV_SIZE, 32, 0, LLAMA_SWA_TYPE_NONE, GGML_TYPE_F32, GGML_TYPE_F32,
                    np + 1, np + 1, W, replay, false, unified, all, all));
        }
        mem->clear(true);
    }

    llama_memory_recurrent & rs() { return *mem->get_mem_recr(); }
    llama_pos pos(llama_seq_id s) { return mem->seq_pos_max(s); }
    int32_t tail(llama_seq_id s) { return rs().cells[s].tail; }

    std::vector<uint8_t> save(llama_seq_id s = -1) {
        writer w;
        mem->state_write(w, s);
        return w.bytes;
    }
    void load(const std::vector<uint8_t> & bytes, llama_seq_id s = -1) {
        reader r(bytes);
        mem->state_read(r, s);
        CHECK(r.n_bytes() == bytes.size());
    }

    void compute(llama_memory_hybrid_context * ctx, uint32_t salt, outputs & out) {
        const auto & ub = ctx->get_ubatch();
        const auto * rc = ctx->get_recr();
        max_group = std::max(max_group, ub.n_seqs);
        llm_graph_result result{8192};
        llm_graph_params p{};
        p.arch = model.arch;
        p.hparams = model.hparams;
        p.cparams.n_ctx = KV_SIZE*(np + 1);
        p.cparams.n_seq_max = np + 1;
        p.cparams.n_rs_seq = W;
        p.cparams.rs_replay = replay;
        p.cparams.causal_attn = true;
        p.loras = &loras;
        p.ubatch = ub;
        p.mctx = ctx;
        p.res = &result;
        p.n_outputs = ub.n_tokens;
        p.cb = [](const llama_ubatch &, ggml_tensor *, const char *, int) {};
        probe_graph g(model, p);
        auto * inp = g.build_inp_mem_hybrid()->get_recr();
        struct input { ggml_tensor * t; uint32_t tag; };
        std::vector<input> inputs;
        std::vector<ggml_tensor *> observed;
        auto observe = [&](ggml_tensor * t) {
            t = ggml_cont(g.ctx0, ggml_reshape_2d(g.ctx0, t, ggml_nelements(t)/ub.n_seqs, ub.n_seqs));
            ggml_set_output(t);
            ggml_build_forward_expand(g.gf, t);
            observed.push_back(t);
        };
        for (int il = 0; il < 2; ++il) {
            auto * x = ggml_new_tensor_3d(g.ctx0, GGML_TYPE_F32, C, ub.n_seq_tokens, ub.n_seqs);
            inputs.push_back({x, uint32_t(10*il)});
            ggml_tensor * padded = ple ? g.build_conv_state_at(inp, rc->get_r_l(il), x, 3, C, il) :
                                        g.build_conv_state(inp, rc->get_r_l(il), x, 4, C, il);
            observe(padded);
            auto * kernel = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, 4, C);
            inputs.push_back({kernel, 100});
            auto * mix = ggml_silu(g.ctx0, g.build_ssm_conv(padded, kernel));
            const size_t head = D*sizeof(float), row = C*sizeof(float);
            auto * q = ggml_view_4d(g.ctx0, mix, D, 1, ub.n_seq_tokens, ub.n_seqs,
                    head, row, row*ub.n_seq_tokens, 0);
            auto * k = ggml_view_4d(g.ctx0, mix, D, 1, ub.n_seq_tokens, ub.n_seqs,
                    head, row, row*ub.n_seq_tokens, head);
            auto * v = ggml_view_4d(g.ctx0, mix, D, H, ub.n_seq_tokens, ub.n_seqs,
                    head, row, row*ub.n_seq_tokens, 2*head);
            q = ggml_l2_norm(g.ctx0, q, 1e-5f);
            k = ggml_l2_norm(g.ctx0, k, 1e-5f);
            auto * gate = ggml_new_tensor_4d(g.ctx0, GGML_TYPE_F32, 1, H, ub.n_seq_tokens, ub.n_seqs);
            auto * beta = ggml_dup_tensor(g.ctx0, gate);
            inputs.push_back({gate, 101});
            inputs.push_back({beta, 102});
            auto * state = g.build_rs(inp, rc->get_s_l(il), D*D*H, ub.n_seqs);
            state = ggml_reshape_4d(g.ctx0, state, D, D, H, ub.n_seqs);
            observe(g.build_recurrent_attn(inp, rc->get_s_l(il), q, k, v, gate, beta, state, il));
            if (ple) {
                auto * hidden = ggml_new_tensor_3d(g.ctx0, GGML_TYPE_F32, 32, 1, ub.n_tokens);
                inputs.push_back({hidden, uint32_t(10*il + 1)});
                observe(g.build_ple(inp, static_cast<llama_memory_hybrid_idx_context *>(ctx), hidden, il));
            }
        }
        ggml_backend_buffer_ptr buffer{ggml_backend_alloc_ctx_tensors(g.ctx0, cpu.get())};
        CHECK(buffer);
        result.set_inputs(&ub);
        for (const auto & in : inputs) {
            std::vector<float> data(ggml_nelements(in.t));
            for (size_t j = 0; j < data.size(); ++j) {
                if (in.tag >= 100) {
                    data[j] = in.tag == 100 ? float(j % 4 + 1)/7 : in.tag == 101 ? -0.12345f : 0.45678f;
                } else {
                    const size_t token = j/in.t->ne[0];
                    const uint32_t hash = 7919u*(ub.seq_id[token][0] + 1) + 104729u*(ub.pos[token] + 1) +
                                          1543u*(j % in.t->ne[0]) + 31u*salt + 17u*in.tag;
                    data[j] = float(int(hash % 2001) - 1000)/10003;
                }
            }
            ggml_backend_tensor_set(in.t, data.data(), 0, ggml_nbytes(in.t));
        }
        CHECK(ggml_backend_graph_compute(cpu.get(), result.get_gf()) == GGML_STATUS_SUCCESS);
        for (uint32_t s = 0; s < ub.n_seqs; ++s) {
            auto & bytes = out[ub.seq_id[s*ub.n_seq_tokens][0]];
            for (auto * t : observed) {
                const size_t start = bytes.size();
                bytes.resize(start + t->nb[1]);
                ggml_backend_tensor_get(t, bytes.data() + start, s*t->nb[1], t->nb[1]);
            }
        }
    }

    outputs step(const std::vector<llama_seq_id> & slots, const std::vector<uint32_t> & widths,
                 uint32_t salt, uint32_t capacity = 256, bool force_group = false) {
        const uint32_t total = std::accumulate(widths.begin(), widths.end(), 0u);
        CHECK(total > 0 && slots.size() == widths.size());
        llama_batch b = llama_batch_init(total, 0, 1);
        for (size_t s = 0; s < slots.size(); ++s) {
            const llama_pos start = pos(slots[s]) + 1;
            for (uint32_t t = 0; t < widths[s]; ++t) {
                const int i = b.n_tokens++;
                b.token[i] = (start + t) % 11 == 0 ? 63 : (slots[s] + start + t + salt) % 61;
                b.pos[i] = start + t;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = slots[s];
                b.logits[i] = true;
            }
        }
        llama_batch_allocr alloc(1);
        CHECK(alloc.init(b, model.vocab, nullptr, 32, np + 1, false));
        llama_memory_context_ptr owner;
        if (force_group) {
            auto ub = alloc.split_equal(capacity, false, W + 1);
            CHECK(ub.n_tokens == total && rs().prepare({ub}));
            auto attn = mem->get_mem_attn()->prepare({ub});
            CHECK(!attn.empty());
            if (ple) {
                auto idx = attn;
                owner.reset(new llama_memory_hybrid_idx_context(static_cast<llama_memory_hybrid_idx *>(mem.get()),
                        std::move(attn), std::move(idx), {ub}));
            } else {
                owner.reset(new llama_memory_hybrid_context(mem.get(), std::move(attn), {ub}));
            }
        } else {
            owner = mem->init_batch(alloc, capacity, false);
        }
        llama_batch_free(b);
        CHECK(owner->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
        outputs out;
        n_parts = 0;
        do {
            CHECK(owner->apply());
            compute(static_cast<llama_memory_hybrid_context *>(owner.get()), salt, out);
            ++n_parts;
        } while (owner->next());
        return out;
    }
    outputs step(const std::vector<llama_seq_id> & slots, uint32_t width, uint32_t salt,
                 uint32_t capacity = 256, bool force_group = false) {
        return step(slots, std::vector<uint32_t>(slots.size(), width), salt, capacity, force_group);
    }
};

static void check_committed(fixture & snap, fixture & rep, const std::vector<llama_seq_id> & slots) {
    for (auto s : slots) {
        CHECK(rep.rs().cells[rep.tail(s)].rs_pend == 0);
        for (int il = 0; il < 2; ++il) {
            auto * a = snap.rs().s_l[il];
            auto * b = rep.rs().s_l[il];
            std::vector<uint8_t> sa(a->nb[1]), sb(b->nb[1]);
            ggml_backend_tensor_get(a, sa.data(), snap.tail(s)*a->nb[1], sa.size());
            ggml_backend_tensor_get(b, sb.data(), rep.tail(s)*b->nb[1], sb.size());
            CHECK(sa == sb);
            for (int kind = 0; kind < (rep.ple ? 2 : 1); ++kind) {
                a = kind ? snap.rs().p_l[il] : snap.rs().r_l[il];
                b = kind ? rep.rs().p_l[il] : rep.rs().r_l[il];
                const int64_t window = kind ? 6 : 3, channels = kind ? 32 : C;
                std::vector<float> ra(a->ne[0]), rb(b->ne[0]);
                ggml_backend_tensor_get(a, ra.data(), snap.tail(s)*a->nb[1], a->nb[1]);
                ggml_backend_tensor_get(b, rb.data(), rep.tail(s)*b->nb[1], b->nb[1]);
                for (int64_t ch = 0; ch < channels; ++ch) {
                    for (int64_t t = 0; t < window; ++t) {
                        CHECK(std::memcmp(&ra[ch*window + t], &rb[t*channels + ch], sizeof(float)) == 0);
                    }
                }
            }
        }
    }
}

static void run(uint32_t np, llm_arch arch, bool unified) {
    fixture snap(np, arch, false, unified), rep(np, arch, true, unified);
    std::vector<llama_seq_id> slots(np);
    std::iota(slots.begin(), slots.end(), 0);
    CHECK(snap.step(slots, 17, 0) == rep.step(slots, 17, 0));
    for (uint32_t round = 0; round <= W; ++round) {
        std::vector<llama_pos> starts;
        for (auto s : slots) { starts.push_back(snap.pos(s) + 1); }
        CHECK(snap.step(slots, W + 1, 10 + round) == rep.step(slots, W + 1, 10 + round));
        const uint32_t accepts[] = {5, 0, 3, 7, 8, 1, 6, 2};
        for (uint32_t s = 0; s < np; ++s) {
            const uint32_t accepted = (accepts[s] + round) % (W + 1);
            if (accepted == W) { continue; }
            // accepted draft tokens plus the already sampled token: zero draft acceptance still keeps one.
            const llama_pos cut = starts[s] + accepted + 1;
            CHECK(snap.mem->seq_rm(s, cut, -1));
            CHECK(rep.mem->seq_rm(s, cut, -1));
            CHECK(rep.rs().cells[rep.tail(s)].rs_pend == accepted + 1);
            CHECK(!snap.mem->seq_rm(s, cut - 1, -1));
            CHECK(!rep.mem->seq_rm(s, cut - 1, -1));
        }
        if (round == 0) {
            fixture snap_copy(np, arch, false, unified), rep_copy(np, arch, true, unified);
            snap_copy.load(snap.save());
            rep_copy.load(rep.save());
            for (auto s : slots) {
                CHECK(rep_copy.pos(s) == rep.pos(s));
                CHECK(rep_copy.rs().cells[rep_copy.tail(s)].rs_pend == rep.rs().cells[rep.tail(s)].rs_pend);
                CHECK(rep_copy.rs().cells[rep_copy.tail(s)].rs_max == 0);
            }
            const auto a = snap.step(slots, W + 1, 30);
            CHECK(a == rep.step(slots, W + 1, 30));
            CHECK(a == snap_copy.step(slots, W + 1, 30));
            CHECK(a == rep_copy.step(slots, W + 1, 30));
            // Save a still-pending sequence and restore it over a changed destination.
            const auto ss = snap.save(1), sr = rep.save(1);
            CHECK(snap.step({1}, 2, 31) == rep.step({1}, 2, 31));
            snap.load(ss, 1);
            rep.load(sr, 1);
            snap.load(ss, np);
            rep.load(sr, np);
            CHECK(snap.step({llama_seq_id(np)}, 1, 32) == rep.step({llama_seq_id(np)}, 1, 32));
            CHECK(snap.mem->seq_rm(np, -1, -1));
            CHECK(rep.mem->seq_rm(np, -1, -1));
        }
    }
    CHECK(snap.max_group >= np && rep.max_group >= np);
    // Releasing a retained context must disable rollback without discarding its pending prefix.
    for (auto s : slots) {
        snap.mem->seq_clear_rollback(s);
        rep.mem->seq_clear_rollback(s);
    }
    CHECK(snap.step(slots, W + 1, 40) == rep.step(slots, W + 1, 40));
    // Move an inactive pending cell through the extra-row gather, then roll it back.
    // snap runs force_group=false so cell 2 keeps its snapshot planes for line 409; rep runs force_group=true (n_seqs=2).
    // For qwen4exp PLE, n_seqs=1 vs n_seqs=2 changes ggml_mul_mat M=1/M=2 FMA reduction by <= 2e-7 while GDN/conv stay bit-exact.
    const int32_t old_tail = rep.tail(2);
    const auto out_s41 = snap.step({1, llama_seq_id(np - 1)}, 1, 41);
    const auto out_r41 = rep.step({1, llama_seq_id(np - 1)}, 1, 41, 256, true);
    if (!snap.ple) {
        CHECK(out_s41 == out_r41);
    } else {
        CHECK(out_s41.size() == out_r41.size());
        for (const auto & kv : out_s41) {
            const auto & a = kv.second;
            const auto & b = out_r41.at(kv.first);
            CHECK(a.size() == b.size());
            const size_t n_f = a.size() / sizeof(float);
            const size_t per_layer = n_f / 2;
            const size_t ple_floats = 32;
            for (size_t i = 0; i < n_f; ++i) {
                const bool is_ple = (i % per_layer) >= (per_layer - ple_floats);
                float fa = 0.0f, fb = 0.0f;
                std::memcpy(&fa, a.data() + i * sizeof(float), sizeof(float));
                std::memcpy(&fb, b.data() + i * sizeof(float), sizeof(float));
                if (!is_ple) {
                    CHECK(std::memcmp(&fa, &fb, sizeof(float)) == 0);
                } else {
                    CHECK(std::fabs(fa - fb) <= 5e-7f);
                }
            }
        }
    }
    CHECK(rep.tail(2) != old_tail);
    const llama_pos cut = snap.pos(2) - 1;
    CHECK(snap.mem->seq_rm(2, cut, -1));
    CHECK(rep.mem->seq_rm(2, cut, -1));
    CHECK(snap.step({2}, W + 1, 42) == rep.step({2}, W + 1, 42));
    // Copy-on-write includes pending logs; a shared cell must refuse partial rollback.
    CHECK(snap.mem->seq_rm(np - 1, -1, -1));
    CHECK(rep.mem->seq_rm(np - 1, -1, -1));
    snap.mem->seq_cp(2, np - 1, -1, -1);
    rep.mem->seq_cp(2, np - 1, -1, -1);
    CHECK(!snap.mem->seq_rm(2, snap.pos(2), -1));
    CHECK(!rep.mem->seq_rm(2, rep.pos(2), -1));
    CHECK(snap.step({llama_seq_id(np - 1)}, W + 1, 43) == rep.step({llama_seq_id(np - 1)}, W + 1, 43));
    CHECK(snap.step({2}, W + 1, 44) == rep.step({2}, W + 1, 44));
    // Eviction and a distinct sequence ID reusing the same physical cell.
    const int32_t freed = rep.tail(1);
    CHECK(snap.mem->seq_rm(1, -1, -1));
    CHECK(rep.mem->seq_rm(1, -1, -1));
    CHECK(snap.step({llama_seq_id(np)}, 1, 45) == rep.step({llama_seq_id(np)}, 1, 45));
    CHECK(rep.tail(np) == freed);
    CHECK(rep.rs().cells[rep.tail(np)].rs_pend == 0);
    // Chunked prefill first consumes old pending inputs; an oversized final ubatch commits everything.
    CHECK(snap.step({0}, 96, 46, 32) == rep.step({0}, 96, 46, 32));
    CHECK(rep.n_parts > 1);
    CHECK(rep.rs().cells[rep.tail(0)].rs_pend == 0);
    CHECK(snap.step({0}, 1, 47) == rep.step({0}, 1, 47));
    CHECK(snap.step({0}, 100, 48, 32) == rep.step({0}, 100, 48, 32));
    CHECK(rep.n_parts > 1);
    CHECK(rep.rs().cells[rep.tail(0)].rs_pend == W + 1);
    CHECK(snap.step({0}, 1, 49) == rep.step({0}, 1, 49));
    CHECK(rep.rs().cells[rep.tail(0)].rs_pend == 0);
    slots[1] = np;
    CHECK(snap.step(slots, 1, 50) == rep.step(slots, 1, 50));
    check_committed(snap, rep, slots);
    std::printf("PASS %s np=%u unified=%d: mixed acceptance, checkpoint, release, move, COW, reuse, prefill%s\n",
            llm_arch_name(arch), np, int(unified), rep.ple ? ", PLE history" : "");
}

static void single_slot_ple() {
    fixture snap(1, LLM_ARCH_QWEN4EXP, false, false), rep(1, LLM_ARCH_QWEN4EXP, true, false);
    CHECK(snap.step({0}, 17, 0) == rep.step({0}, 17, 0));
    for (uint32_t accepted = 0; accepted <= W; ++accepted) {
        const llama_pos start = snap.pos(0) + 1;
        CHECK(snap.step({0}, W + 1, accepted + 1) == rep.step({0}, W + 1, accepted + 1));
        if (accepted < W) {
            CHECK(snap.mem->seq_rm(0, start + accepted + 1, -1));
            CHECK(rep.mem->seq_rm(0, start + accepted + 1, -1));
        }
        snap.load(snap.save(0), 0);
        rep.load(rep.save(0), 0);
    }
    CHECK(snap.step({0}, 1, 20) == rep.step({0}, 1, 20));
    check_committed(snap, rep, {0});
    std::printf("PASS qwen4exp np=1: PLE/GDN snapshot parity across all draft acceptance lengths\n");
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

int main() {
    // Keep both arms on the same batching and exact checkpoint codec.
    set_env("LLAMA_HYBRID_MIXED_SLOT_PACK", "0");
    set_env("LLAMA_RS_STABLE_HEAD", "1");
    set_env("LLAMA_GDN_DELTALOG", "0");
    set_env("LLAMA_RS_CKPT_COMP", "off");
    set_env("LLAMA_QSA_IDXK_CACHE", "0");
    single_slot_ple();
    for (auto arch : {LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE, LLM_ARCH_QWEN4EXP}) {
        for (uint32_t np : {4u, 8u}) {
            for (bool unified : {false, true}) { run(np, arch, unified); }
        }
    }
    return 0;
}
