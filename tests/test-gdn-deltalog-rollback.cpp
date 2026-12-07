// [GDN-DELTALOG] LLAMA_GDN_DELTALOG=1 (final state + rank-1 factor log, forward replay on rollback) against the stock
// in-place snapshots (LLAMA_GDN_SNAP_INPLACE=1). All comparisons are bitwise.
//   1. op:    attention, final state and every rollback position, incl. decay 0 and 1, raw gates, shared k heads
//   2. bytes: cache bytes written by one verify step, counted in the cache itself
//   3. model: synthetic Qwen3.5 driven through llama_decode / seq_rm / tree_accept / state save + load / seq_snap
//   4. bench: 36 layers x 48 heads x 128x128, T = 4, 8 threads (informational; skipped with --no-bench)

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-arch.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static int    n_pass = 0;
static int    n_fail = 0;
static double g_max_diff = 0.0;

static void check(bool ok, const std::string & what) {
    (ok ? n_pass : n_fail)++;
    if (!ok) {
        printf("  FAIL %s\n", what.c_str());
    }
}

// bitwise comparison, tracks the largest absolute difference
static bool same(const float * a, const float * b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        g_max_diff = std::isnan(d) ? INFINITY : std::max(g_max_diff, d);
    }
    return memcmp(a, b, n*sizeof(float)) == 0;
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static std::mt19937 rng(20261207);

static void fill(ggml_tensor * t, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    float * p = (float *) t->data;
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        p[i] = d(rng);
    }
}

static void set_hdr(ggml_tensor * cache, int64_t row, int mode, int n_rep, int src, int dst, int bank_rd, int cap) {
    const llama_gdn_deltalog_hdr hdr = { LLAMA_GDN_DELTALOG_MAGIC, mode, n_rep, src, dst, bank_rd, 1 - bank_rd, cap };
    memcpy((char *) cache->data + row*cache->nb[1], &hdr, sizeof(hdr));
}

struct inputs {
    ggml_tensor * q, * k, * v, * g, * b, * a, * dt;
};

enum gate_kind { GATE_NORMAL, GATE_ZERO, GATE_ONE, GATE_MIXED, GATE_RAW };

static inputs make_inputs(ggml_context * ctx, int64_t S, int64_t H, int64_t Hk, int64_t T, gate_kind kind) {
    inputs in {};
    in.q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, Hk, T); fill(in.q, -1.0f, 1.0f);
    in.k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, Hk, T); fill(in.k, -0.2f, 0.2f);
    in.v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H,  T); fill(in.v, -1.0f, 1.0f);
    in.g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H,  T); fill(in.g, -0.5f, -0.01f);
    in.b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H,  T); fill(in.b, 0.1f, 0.9f);
    float * g = (float *) in.g->data;
    for (int64_t i = 0; i < H*T; ++i) {
        // the op takes log(decay): -inf is decay 0, 0 is decay 1
        if (kind == GATE_ZERO || (kind == GATE_MIXED && i % 3 == 0)) { g[i] = -INFINITY; }
        if (kind == GATE_ONE  || (kind == GATE_MIXED && i % 3 == 1)) { g[i] = 0.0f; }
    }
    if (kind == GATE_RAW) {
        in.a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H); fill(in.a, -2.0f, -0.5f);
        in.dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H); fill(in.dt, -1.0f, 1.0f);
    }
    return in;
}

static ggml_tensor * make_op(ggml_context * ctx, const inputs & in, ggml_tensor * cache, int state_slot, int64_t K, int64_t log_row) {
    const int64_t S = in.v->ne[0], H = in.v->ne[1], T = in.v->ne[2];
    ggml_tensor * s  = ggml_view_3d(ctx, cache, S, S, H, S*sizeof(float), S*S*sizeof(float), state_slot*cache->nb[1]);
    ggml_tensor * op = ggml_gated_delta_net(ctx, in.q, in.k, in.v, in.g, in.b, s, K);
    if (in.a) {
        ggml_gated_delta_net_set_raw_gates(op, in.a, in.dt);
    }
    ggml_gated_delta_net_set_snap_dst(op, ggml_view_3d(ctx, cache, cache->ne[0], 1, std::min({ T, K, cache->ne[1] }), cache->nb[1], cache->nb[1], 0));
    op->op_params[5] = (int32_t) log_row;
    return op;
}

static void run(ggml_context * ctx, ggml_tensor * op, int nth) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);
    ggml_graph_compute_with_ctx(ctx, gf, nth);
}

static const float * slot(const ggml_tensor * cache, int64_t i) {
    return (const float *) ((const char *) cache->data + i*cache->nb[1]);
}

static void op_case(int64_t S, int64_t H, int64_t Hk, int64_t T, gate_kind kind, int nth) {
    const int64_t K = T, D = S*S*H, n_attn = S*H*T;
    for (int keep = 1; keep <= T; ++keep) { // tokens kept, rollback position k = keep - 1
        const std::string name = "op S=" + std::to_string(S) + " H=" + std::to_string(H) + "/" + std::to_string(Hk) + " T=" + std::to_string(T) +
            " gate=" + std::to_string(kind) + " nth=" + std::to_string(nth) + " k=" + std::to_string(keep - 1);

        ggml_context_ptr ctx_p { ggml_init({ (size_t) (64 + 10*(K + 2)*D*sizeof(float)/1024/1024)*1024*1024, nullptr, false }) };
        ggml_context * ctx = ctx_p.get();

        const inputs in0 = make_inputs(ctx, S, H, Hk, T, kind);
        const inputs in1 = make_inputs(ctx, S, H, Hk, T, kind);

        ggml_tensor * ref = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, K);
        ggml_tensor * dl  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, K + 1);
        fill(ref, -0.1f, 0.1f);
        memcpy(dl->data, ref->data, ggml_nbytes(ref));
        const std::vector<float> s_in(slot(ref, 0), slot(ref, 0) + D);

        // first verify step
        ggml_tensor * r0 = make_op(ctx, in0, ref, 0, K, 0);
        run(ctx, r0, nth);
        set_hdr(dl, K, 1, 0, 0, 1, 0, (int) K);
        ggml_tensor * d0 = make_op(ctx, in0, dl, 0, K, K);
        run(ctx, d0, nth);

        check(same((float *) r0->data, (float *) d0->data, n_attn), name + " attn");
        check(same(slot(ref, 0), slot(dl, 1), D), name + " final state");
        check(same(s_in.data(), slot(dl, 0), D), name + " input state preserved");

        // standalone replay into another slot
        const int64_t back = T - keep;
        if (K > 2) {
            set_hdr(dl, K, 2, keep, 0, 2, 1, (int) K);
            run(ctx, make_op(ctx, in0, dl, 0, K, K), nth);
            check(same(slot(ref, back), slot(dl, 2), D), name + " replay");
            check(same(s_in.data(), slot(dl, 0), D), name + " replay leaves its source");
        }

        // second verify step from the rolled back state: the op does the replay
        ggml_tensor * r1 = make_op(ctx, in1, ref, (int) back, K, 0);
        const std::vector<float> s_k(slot(ref, back), slot(ref, back) + D);
        run(ctx, r1, nth);
        const int src = keep == T ? 1 : 0;
        set_hdr(dl, K, 1, keep == T ? 0 : keep, src, 1 - src, 1, (int) K);
        ggml_tensor * d1 = make_op(ctx, in1, dl, 0, K, K);
        run(ctx, d1, nth);

        check(same(s_k.data(), slot(dl, src), D), name + " committed state S_k");
        check(same((float *) r1->data, (float *) d1->data, n_attn), name + " next attn");
        check(same(slot(ref, 0), slot(dl, 1 - src), D), name + " next final state");
    }
}

static void test_op() {
    for (gate_kind kind : { GATE_NORMAL, GATE_ZERO, GATE_ONE, GATE_MIXED, GATE_RAW }) {
        op_case(128, 48, 48, 4, kind, 8); // the Q38FN layer
        op_case( 32,  6,  3, 5, kind, 8); // shared k heads, more threads than heads
        op_case( 64,  5,  5, 2, kind, 3);
        op_case( 28,  6,  6, 4, kind, 4); // generic path (S % 16 != 0)
    }
}

// ---- bytes --------------------------------------------------------------------------------------------------------

static void test_bytes() {
    const int64_t S = 128, H = 48, T = 4, K = 4, D = S*S*H, n_layer = 36;
    size_t written[2];
    size_t log_bytes = 0;
    for (int dl = 0; dl < 2; ++dl) {
        ggml_context_ptr ctx { ggml_init({ 256u*1024*1024, nullptr, false }) };
        const inputs in = make_inputs(ctx.get(), S, H, H, T, GATE_NORMAL);
        ggml_tensor * cache = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, D, K + 1);
        fill(cache, 5.0f, 6.0f); // no state or factor of the step gets a value in this range at the same place
        fill(ggml_view_1d(ctx.get(), cache, D, 0), -0.1f, 0.1f);
        if (dl) {
            set_hdr(cache, K, 1, 0, 0, 1, 0, (int) K);
        }
        const std::vector<float> before((float *) cache->data, (float *) cache->data + ggml_nelements(cache));
        run(ctx.get(), make_op(ctx.get(), in, cache, 0, K, dl ? K : 0), 8);
        size_t n = 0, n_log = 0;
        for (int64_t i = 0; i < ggml_nelements(cache); ++i) {
            if (memcmp(&before[i], (float *) cache->data + i, sizeof(float)) != 0) {
                n++;
                n_log += i >= K*D;
            }
        }
        written[dl] = n*sizeof(float)*n_layer;
        if (dl) {
            log_bytes = n_log*sizeof(float)*n_layer;
        }
    }
    const double mib = 1024.0*1024.0;
    printf("bytes: 36 layers, T=4: stock %.1f MiB, deltalog %.1f MiB (log %.2f MiB), %.1f%% fewer cache bytes written; log is %.1fx smaller than the snapshots\n",
            written[0]/mib, written[1]/mib, log_bytes/mib, 100.0*(1.0 - (double) written[1]/written[0]), (double) written[0]/log_bytes);
    check(log_bytes == (size_t) (n_layer*H*T*(1 + 2*S))*sizeof(float), "log size");
    check((double) written[1] < 0.28*written[0], "write reduction");
}

// ---- model --------------------------------------------------------------------------------------------------------

static void init_tensor_data(ggml_tensor * tensor, void * userdata) {
    std::mt19937 gen(*(const size_t *) userdata ^ std::hash<std::string>{}(tensor->name));
    const bool is_norm = std::strstr(tensor->name, "norm") != nullptr;
    std::normal_distribution<float> dis(is_norm ? 1.0f : 0.0f, is_norm ? 0.02f : 0.20f);
    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(ne);
        for (auto & x : tmp) { x = dis(gen); }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ASSERT(tensor->type == GGML_TYPE_F16);
        std::vector<ggml_fp16_t> tmp(ne);
        for (auto & x : tmp) { x = ggml_fp32_to_fp16(dis(gen)); }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    }
}

static const int n_vocab = 64;

static llama_model_ptr make_model() {
    gguf_context_ptr gctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN35, gctx.get());

    const uint32_t n_embd = 64, n_head = 2, hd = n_embd/n_head;
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_QWEN35));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(n_vocab));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(4096));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(4));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,     uint32_t(2));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,     std::vector<uint32_t>({ hd/4, hd/4, hd/4, hd/4 }));
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,             uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,              n_embd);
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,              hd);
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,          n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,             uint32_t(2));

    ggml_backend_dev_t devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    llama_model_params mparams = llama_model_default_params();
    mparams.devices           = devs;
    mparams.progress_callback = [](float, void *) { return true; };

    size_t seed = 20261207;
    return llama_model_ptr(llama_model_init_from_user(gctx.get(), init_tensor_data, &seed, mparams));
}

static llama_context_ptr make_ctx(llama_model * model, bool deltalog, uint32_t n_rs_seq, uint32_t n_seq_max = 1) {
    set_env("LLAMA_GDN_DELTALOG", deltalog ? "1" : "0");
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 4096;
    cparams.n_batch         = 64;
    cparams.n_ubatch        = 32;
    cparams.n_seq_max       = n_seq_max;
    cparams.n_rs_seq        = n_rs_seq;
    cparams.n_threads       = 4;
    cparams.n_threads_batch = 4;
    return llama_context_ptr(llama_init_from_model(model, cparams));
}

static uint32_t deltalog_row(llama_context * ctx) {
    auto * mem = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
    GGML_ASSERT(mem);
    return mem->get_mem_recr()->dl.row;
}

// parents: 0 = plain batch, 1 = chain tree, 2 = branching tree (two children of column 0)
static bool decode(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos p0, int tree, std::vector<float> & logits) {
    const int n = (int) toks.size();
    llama_batch b = llama_batch_init(n, 0, 1);
    std::vector<int32_t> parent(n);
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        parent[i]      = tree == 2 && i == 2 ? 0 : i - 1;
        b.token[i]     = toks[i];
        b.pos[i]       = parent[i] < 0 ? p0 : b.pos[parent[i]] + 1;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = 1;
    }
    int32_t * org = b.parent;
    if (tree) {
        b.parent = parent.data();
    }
    const bool ok = llama_decode(ctx, b) == 0;
    b.parent = org;
    llama_batch_free(b);
    logits.clear();
    for (int i = 0; i < n && ok; ++i) {
        const float * l = llama_get_logits_ith(ctx, i);
        logits.insert(logits.end(), l, l + n_vocab);
    }
    return ok;
}

static std::vector<uint8_t> save(llama_context * ctx) {
    std::vector<uint8_t> data(llama_state_seq_get_size(ctx, 0));
    data.resize(llama_state_seq_get_data(ctx, data.data(), data.size(), 0));
    return data;
}

static void test_model(llama_model * model, uint32_t n_rs_seq, bool trees) {
    const std::string name = "model n_rs_seq=" + std::to_string(n_rs_seq) + (trees ? " trees" : "");
    llama_context_ptr ctx[2] = { make_ctx(model, false, n_rs_seq), make_ctx(model, true, n_rs_seq) };
    if (!ctx[0] || !ctx[1]) {
        check(false, name + " context");
        return;
    }
    check(deltalog_row(ctx[0].get()) == 0 && deltalog_row(ctx[1].get()) > 0, name + " deltalog active in one context only");

    const int K = (int) n_rs_seq + 1;
    llama_pos pos = 0;
    std::vector<float>   logits[2];
    std::vector<uint8_t> ckpt;
    llama_pos            ckpt_pos = -1;

    int n_full = 0, n_back[8] = {}, n_save = 0, n_load = 0, n_snap = 0, n_long = 0, n_branch = 0, n_clear = 0;
    bool ok = true;

    for (int step = 0; step < 400 && ok; ++step) {
        const std::string at = name + " step " + std::to_string(step);

        int n = step % 37 == 0 ? K + 1 + (int) (rng() % 40) : 1 + (int) (rng() % K);
        int tree = trees && n <= K ? (int) (rng() % 3) : 0;
        if (tree == 2 && n < 3) {
            tree = 1;
        }
        n_long   += n > K;
        n_branch += tree == 2;

        std::vector<llama_token> toks(n);
        for (auto & t : toks) { t = (llama_token) (rng() % n_vocab); }
        for (int i = 0; i < 2; ++i) {
            ok = ok && decode(ctx[i].get(), toks, pos, tree, logits[i]);
        }
        check(ok, at + " decode");
        if (!ok) { break; }
        ok = same(logits[0].data(), logits[1].data(), logits[0].size());
        check(ok, at + " logits");

        int keep = n;
        if (tree == 2) {
            // commit the path to a random column (a chain tree is split as an ordinary ubatch and commits with seq_rm)
            const int c = (int) (rng() % n);
            std::vector<int32_t> cols;
            for (int x = c; x >= 0; x = x == 2 ? 0 : x - 1) { cols.insert(cols.begin(), x); }
            const bool a = llama_memory_tree_accept(llama_get_memory(ctx[0].get()), 0, cols.data(), (int32_t) cols.size());
            const bool b = llama_memory_tree_accept(llama_get_memory(ctx[1].get()), 0, cols.data(), (int32_t) cols.size());
            check(a && b, at + " tree_accept");
            keep = (int) cols.size();
            n_full += c == n - 1;
            n_back[std::min(n - 1 - c, 7)]++;
        } else if (n <= K) {
            // checkpoint of an earlier token of this ubatch
            if (n > 1 && rng() % 4 == 0) {
                const int back = 1 + (int) (rng() % (n - 1));
                std::vector<uint8_t> s[2];
                bool began[2];
                for (int i = 0; i < 2; ++i) {
                    llama_memory_t mem = llama_get_memory(ctx[i].get());
                    began[i] = llama_memory_seq_snap_begin(mem, 0, back);
                    if (began[i]) {
                        s[i] = save(ctx[i].get());
                        llama_memory_seq_snap_end(mem, 0);
                    }
                }
                // with two slots there is no room to rebuild a snapshot: refusing is allowed, a wrong one is not
                check(began[0] && (began[1] || K == 2), at + " snap_begin");
                if (began[0] && began[1]) {
                    check(s[0] == s[1], at + " snap state");
                    n_snap++;
                }
            }
            const int back = (int) (rng() % n);
            if (back > 0) {
                const bool a = llama_memory_seq_rm(llama_get_memory(ctx[0].get()), 0, pos + n - back, -1);
                const bool b = llama_memory_seq_rm(llama_get_memory(ctx[1].get()), 0, pos + n - back, -1);
                check(a && b, at + " seq_rm");
                keep = n - back;
            }
            n_full += back == 0;
            n_back[std::min(back, 7)]++;
        }
        pos += keep;

        if (rng() % 8 == 0) {
            const auto a = save(ctx[0].get());
            const auto b = save(ctx[1].get());
            check(a == b, at + " saved state");
            ckpt     = b;
            ckpt_pos = pos;
            n_save++;
        } else if (ckpt_pos >= 0 && rng() % 16 == 0) {
            for (auto & c : ctx) {
                ok = ok && llama_state_seq_set_data(c.get(), ckpt.data(), ckpt.size(), 0) == ckpt.size();
            }
            check(ok, at + " load");
            pos = ckpt_pos;
            n_load++;
        }
        if (step % 97 == 96) {
            for (auto & c : ctx) {
                if (n_clear % 2) {
                    llama_memory_clear(llama_get_memory(c.get()), false);
                } else {
                    llama_memory_seq_rm(llama_get_memory(c.get()), 0, -1, -1);
                }
            }
            pos = 0;
            n_clear++;
        }
    }
    printf("%s: full accept %d, rollback by 1/2/3/4: %d/%d/%d/%d, long %d, branching %d, save %d, load %d, snap %d, clear %d\n",
            name.c_str(), n_full, n_back[1], n_back[2], n_back[3], n_back[4], n_long, n_branch, n_save, n_load, n_snap, n_clear);
}

// ---- bench --------------------------------------------------------------------------------------------------------

static void bench() {
    const int64_t S = 128, H = 48, T = 4, K = 4, D = S*S*H;
    const int n_layer = 36, nth = 8, n_iter = 40;

    ggml_context_ptr ctx_p { ggml_init({ (size_t) 2200*1024*1024, nullptr, false }) };
    ggml_context * ctx = ctx_p.get();
    GGML_ASSERT(ctx);

    std::vector<ggml_tensor *> cache[2];
    ggml_cgraph * gf[2]; // same inputs, 0 = stock, 1 = deltalog
    ggml_cgraph * gf_back[4] = {}; // stock, reading the state from rollback slot i
    const inputs in = make_inputs(ctx, S, H, H, T, GATE_NORMAL);
    for (int a = 0; a < 2; ++a) {
        gf[a] = ggml_new_graph(ctx);
        for (int il = 0; il < n_layer; ++il) {
            cache[a].push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, a ? 3 : K));
            fill(cache[a].back(), -0.1f, 0.1f);
        }
    }
    // the results are only used for their attention part: share one buffer, as the graph allocator would
    ggml_tensor * out = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S*H*T + K*D);
    ggml_set_no_alloc(ctx, true);
    const auto add = [&](ggml_cgraph * g, ggml_tensor * c, int state_slot, int64_t row) {
        ggml_tensor * op = make_op(ctx, in, c, state_slot, K, 0);
        op->data = out->data;
        op->op_params[5] = (int32_t) row;
        ggml_build_forward_expand(g, op);
    };
    for (int il = 0; il < n_layer; ++il) {
        add(gf[0], cache[0][il], 0, 0);
        add(gf[1], cache[1][il], 0, 2);
    }
    gf_back[0] = gf[0];
    for (int r = 1; r < 4; ++r) {
        gf_back[r] = ggml_new_graph(ctx);
        for (int il = 0; il < n_layer; ++il) {
            add(gf_back[r], cache[0][il], r, 0);
        }
    }

    ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
    ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    std::vector<uint8_t> work;
    const auto compute = [&](ggml_cgraph * g) {
        ggml_cplan plan = ggml_graph_plan(g, nth, tp);
        if (work.size() < plan.work_size) { work.resize(plan.work_size); }
        plan.work_data = work.data();
        const auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute(g, &plan);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    int live = 0, bank = 0;
    const auto compute_dl = [&](int back) { // back: tokens rejected from the previous step
        const int src = back ? 1 - live : live;
        const auto t0 = std::chrono::steady_clock::now();
        for (ggml_tensor * c : cache[1]) {
            set_hdr(c, 2, 1, back ? (int) T - back : 0, src, 1 - src, bank, (int) K);
        }
        const double t_hdr = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        live = 1 - src;
        bank = 1 - bank;
        return t_hdr + compute(gf[1]);
    };
    const auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; };

    compute(gf[0]); compute_dl(0);
    printf("bench: 36 x 48 x 128x128, T=4, %dT, ABBA, median (min) ms per step\n", nth);
    for (int back = 0; back < 4; ++back) {
        std::vector<double> t[2];
        for (int i = 0; i < n_iter; ++i) {
            t[0].push_back(compute(gf_back[back]));
            t[1].push_back(compute_dl(back));
            t[1].push_back(compute_dl(back));
            t[0].push_back(compute(gf_back[back]));
        }
        printf("  after %s: stock %.3f (%.3f)  deltalog %.3f (%.3f)  speedup %.3fx (min/min %.3fx)\n",
                back == 0 ? "full accept (k=3)  " : back == 1 ? "rollback to k=2    " : back == 2 ? "rollback to k=1    " : "rollback to k=0    ",
                median(t[0]), *std::min_element(t[0].begin(), t[0].end()), median(t[1]), *std::min_element(t[1].begin(), t[1].end()),
                median(t[0])/median(t[1]), *std::min_element(t[0].begin(), t[0].end()) / *std::min_element(t[1].begin(), t[1].end()));
    }
    ggml_threadpool_free(tp);
}

int main(int argc, char ** argv) {
    set_env("LLAMA_GDN_SNAP_INPLACE", "1");
    ggml_backend_load_all();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); }
    }, nullptr);

    test_op();
    printf("op: %d passed, %d failed, max_abs_diff = %g\n", n_pass, n_fail, g_max_diff);

    test_bytes();

    {
        llama_model_ptr model = make_model();
        if (!model) {
            check(false, "model");
        } else {
            for (uint32_t n_rs_seq : { 1, 3, 4 }) {
                test_model(model.get(), n_rs_seq, false);
                test_model(model.get(), n_rs_seq, true);
            }
            // several sequences: falls back to full snapshots
            llama_context_ptr ctx = make_ctx(model.get(), true, 3, 2);
            check(ctx && deltalog_row(ctx.get()) == 0, "fallback with n_seq_max = 2");
        }
    }

    if (!(argc > 1 && strcmp(argv[1], "--no-bench") == 0)) {
        bench();
    }

    printf("%s: %d passed, %d failed, max_abs_diff = %g\n", n_fail ? "FAIL" : "PASS", n_pass, n_fail, g_max_diff);
    return n_fail ? 1 : 0;
}
