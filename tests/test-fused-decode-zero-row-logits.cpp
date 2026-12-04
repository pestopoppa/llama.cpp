// FUSED-DECODE-ZERO-ROW-LOGITS negative control.
//
// Part 1: llama_fused_decode_prev_logits_ok() on null / unallocated / zero-row /
//         wrong-width / valid host / (if a GPU exists) device-resident t_logits.
// Part 2: a real llama_decode sequence that leaves a 0-row t_logits behind and
//         then decodes single tokens, run with GGML_FUSED_DECODE_ON=1 and with
//         GGML_FUSED_DECODE_OFF=1; it must not crash and the logits must match.
//
// usage: test-fused-decode-zero-row-logits [model.gguf] [--ngl N] [--tol X]
//   --ngl 0 = CPU, --ngl 99 = offload to the first GPU (e.g. MI210 ROCm0)

#include "llama.h"
#include "llama-ext.h"
#include "llama-fused-guard.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_fails = 0;

static void check(const char * name, bool got, bool want) {
    if (got != want) {
        fprintf(stderr, "FAIL predicate %s: got %d want %d\n", name, got, want);
        g_fails++;
    } else {
        printf("ok   predicate %s\n", name);
    }
}

// tensor metadata only (no_alloc), data placed in an explicit backend buffer
static void test_predicate(int ngl) {
    const int64_t n_vocab = 1000;

    check("null", llama_fused_decode_prev_logits_ok(nullptr, n_vocab), false);

    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, 0); // zero-output ubatch
    ggml_tensor * t1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, 1);
    ggml_tensor * t4 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, 4);

    check("unallocated 1 row", llama_fused_decode_prev_logits_ok(t1, n_vocab), false);

    // host (CPU) buffer: valid shapes accepted, zero rows / wrong width rejected
    ggml_backend_buffer_t hb = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (!hb) {
        fprintf(stderr, "FAIL could not allocate host buffer\n");
        g_fails++;
    } else {
        check("host 0 rows", llama_fused_decode_prev_logits_ok(t0, n_vocab), false);
        check("host 1 row", llama_fused_decode_prev_logits_ok(t1, n_vocab), true);
        check("host 4 rows", llama_fused_decode_prev_logits_ok(t4, n_vocab), true);
        check("host wrong width", llama_fused_decode_prev_logits_ok(t1, n_vocab + 1), false);
        // a 0-row tensor whose data pointer is non-null must still be rejected
        ggml_tensor fake0 = *t0;
        fake0.data = t1->data;
        check("host 0 rows non-null data", llama_fused_decode_prev_logits_ok(&fake0, n_vocab), false);
        ggml_backend_buffer_free(hb);
    }
    ggml_free(ctx);

    // device buffer: data is a device address, the fused memcpy cannot use it
    if (ngl > 0) {
        ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!gpu) {
            printf("skip predicate device 1 row (no GPU device)\n");
            return;
        }
        ggml_context * gctx = ggml_init(ip);
        ggml_tensor * g1 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_vocab, 1);
        ggml_backend_buffer_t gb =
            ggml_backend_alloc_ctx_tensors_from_buft(gctx, ggml_backend_dev_buffer_type(gpu));
        if (!gb) {
            fprintf(stderr, "FAIL could not allocate device buffer on %s\n", ggml_backend_dev_name(gpu));
            g_fails++;
        } else {
            const bool host = ggml_backend_buffer_is_host(gb);
            // a GPU whose buffers are host-visible (UMA) is legitimately accepted
            check(host ? "device(host-visible) 1 row" : "device 1 row",
                  llama_fused_decode_prev_logits_ok(g1, n_vocab), host);
            ggml_tensor view = *g1;
            view.view_src = g1;
            view.buffer = nullptr;
            check("device view 1 row", llama_fused_decode_prev_logits_ok(&view, n_vocab), host);
            ggml_backend_buffer_free(gb);
        }
        ggml_free(gctx);
    }
}

struct run_out {
    bool                            ok = false;
    std::vector<std::vector<float>> logits; // one vector per logits=1 decode
    int64_t                         n_fused = 0;
};

static bool decode_tokens(llama_context * lctx, const std::vector<llama_token> & toks, int32_t pos0, bool last_logits,
                          int32_t n_vocab, std::vector<std::vector<float>> & out, const char * step) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); i++) {
        b.token[i]     = toks[i];
        b.pos[i]       = pos0 + (int32_t) i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = (last_logits && i + 1 == toks.size()) ? 1 : 0;
    }
    b.n_tokens = (int32_t) toks.size();
    const int32_t rc = llama_decode(lctx, b);
    llama_batch_free(b);
    if (rc != 0) {
        fprintf(stderr, "FAIL %s: llama_decode rc=%d\n", step, rc);
        return false;
    }
    if (last_logits) {
        const float * l = llama_get_logits_ith(lctx, -1);
        if (!l) {
            fprintf(stderr, "FAIL %s: no logits\n", step);
            return false;
        }
        out.emplace_back(l, l + n_vocab);
    }
    return true;
}

// the negative-control sequence; every logits=0 step leaves a 0-row t_logits
static run_out run(llama_model * model, const std::vector<llama_token> & prompt, bool fused_on) {
    if (fused_on) {
        unsetenv("GGML_FUSED_DECODE_OFF");
        setenv("GGML_FUSED_DECODE_ON", "1", 1);
    } else {
        unsetenv("GGML_FUSED_DECODE_ON");
        setenv("GGML_FUSED_DECODE_OFF", "1", 1);
    }
    run_out r;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 256;
    cp.n_batch   = 64;
    cp.n_ubatch  = 64;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.no_perf   = true;
    llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) {
        fprintf(stderr, "FAIL could not create context\n");
        return r;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const llama_token t_a = prompt[0], t_b = prompt[1 % prompt.size()];
    int32_t pos = 0;
    bool ok = true;
    auto & L = r.logits;
    const char * m = fused_on ? "ON" : "OFF";
    char s[96];

    // 1. prefill, logits=0 -> t_logits has ne[1]==0
    snprintf(s, sizeof s, "[%s] prefill logits=0", m);
    ok = ok && decode_tokens(lctx, prompt, pos, false, n_vocab, L, s); pos += (int32_t) prompt.size();
    // 2. single token, logits=1, right after the 0-row graph (the original abort)
    snprintf(s, sizeof s, "[%s] decode after 0-row", m);
    ok = ok && decode_tokens(lctx, {t_a}, pos++, true, n_vocab, L, s);
    // 3. single token logits=0 (0-row again, n_tokens==1 so the fused gate is reached)
    snprintf(s, sizeof s, "[%s] single logits=0", m);
    ok = ok && decode_tokens(lctx, {t_b}, pos++, false, n_vocab, L, s);
    // 4. single token logits=1 after a single-token 0-row step
    snprintf(s, sizeof s, "[%s] decode after single 0-row", m);
    ok = ok && decode_tokens(lctx, {t_a}, pos++, true, n_vocab, L, s);
    // 5. two consecutive logits=1 steps (prev t_logits is a valid 1-row tensor)
    snprintf(s, sizeof s, "[%s] decode after 1-row", m);
    ok = ok && decode_tokens(lctx, {t_b}, pos++, true, n_vocab, L, s);
    // 6. multi-token logits=0 chunk then logits=1
    snprintf(s, sizeof s, "[%s] chunk logits=0", m);
    ok = ok && decode_tokens(lctx, prompt, pos, false, n_vocab, L, s); pos += (int32_t) prompt.size();
    snprintf(s, sizeof s, "[%s] decode after chunk 0-row", m);
    ok = ok && decode_tokens(lctx, {t_b}, pos++, true, n_vocab, L, s);

    r.n_fused = llama_n_fused_decode(lctx);
    llama_free(lctx);

    // 7. fresh context whose very first decode is a single logits=1 token
    //    (no previous graph at all -> res->get_logits() is null)
    llama_context * lctx2 = llama_init_from_model(model, cp);
    if (!lctx2) {
        fprintf(stderr, "FAIL could not create second context\n");
        return r;
    }
    snprintf(s, sizeof s, "[%s] first decode, no prev graph", m);
    ok = ok && decode_tokens(lctx2, {t_a}, 0, true, n_vocab, L, s);
    r.n_fused += llama_n_fused_decode(lctx2);
    llama_free(lctx2);

    r.ok = ok;
    return r;
}

int main(int argc, char ** argv) {
    std::string model_path = "/mnt/raid0/llm/models/test-fixtures/kpf623-qwen3-dense-11e2886d547833ac.gguf";
    int ngl = 0;
    double tol = 1e-3; // used only if the fused path actually served a step
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ngl") && i + 1 < argc) {
            ngl = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--tol") && i + 1 < argc) {
            tol = atof(argv[++i]);
        } else {
            model_path = argv[i];
        }
    }

    ggml_backend_load_all();
    llama_backend_init();

    printf("== predicate (ngl=%d)\n", ngl);
    test_predicate(ngl);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "FAIL could not load model %s\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    // Deterministic token IDs straight from n_vocab: no dependency on tokenizer
    // initialization (synthetic fixture GGUFs may lack a BPE tokenizer).
    const int32_t n_vocab_tok = llama_vocab_n_tokens(vocab);
    if (n_vocab_tok < 2) {
        fprintf(stderr, "FAIL n_vocab=%d too small\n", n_vocab_tok);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    std::vector<llama_token> prompt;
    const llama_token bos = llama_vocab_bos(vocab);
    if (bos >= 0 && bos < n_vocab_tok) {
        prompt.push_back(bos);
    }
    for (int32_t i = 1; (int32_t) prompt.size() < 10; ++i) {
        prompt.push_back((llama_token) (i % n_vocab_tok));
    }
    const int32_t n = (int32_t) prompt.size();

    printf("== llama_decode negative control (%s, ngl=%d, %d prompt tokens)\n", model_path.c_str(), ngl, n);
    const run_out off = run(model, prompt, false);
    const run_out on  = run(model, prompt, true);
    unsetenv("GGML_FUSED_DECODE_ON");
    unsetenv("GGML_FUSED_DECODE_OFF");

    if (!off.ok || !on.ok) {
        g_fails++;
    } else if (off.logits.size() != on.logits.size()) {
        fprintf(stderr, "FAIL logits step count ON=%zu OFF=%zu\n", on.logits.size(), off.logits.size());
        g_fails++;
    } else {
        if (off.n_fused != 0) {
            fprintf(stderr, "FAIL GGML_FUSED_DECODE_OFF=1 run served %lld steps on the fused path\n", (long long) off.n_fused);
            g_fails++;
        }
        // graph vs graph must be bit-exact; fused vs graph within --tol
        const bool exact = on.n_fused == 0;
        printf("fused steps: ON=%lld OFF=%lld -> %s compare\n", (long long) on.n_fused, (long long) off.n_fused,
               exact ? "exact" : "tolerance");
        for (size_t k = 0; k < on.logits.size(); k++) {
            const auto & a = on.logits[k];
            const auto & b = off.logits[k];
            double max_diff = 0.0;
            size_t am_a = 0, am_b = 0;
            bool finite = true;
            for (size_t i = 0; i < a.size(); i++) {
                finite = finite && std::isfinite(a[i]) && std::isfinite(b[i]);
                max_diff = std::fmax(max_diff, std::fabs((double) a[i] - (double) b[i]));
                if (a[i] > a[am_a]) am_a = i;
                if (b[i] > b[am_b]) am_b = i;
            }
            const bool pass = finite && am_a == am_b && (exact ? max_diff == 0.0 : max_diff <= tol);
            printf("%s step %zu: max|ON-OFF|=%.3g argmax ON=%zu OFF=%zu%s\n", pass ? "ok  " : "FAIL", k, max_diff,
                   am_a, am_b, finite ? "" : " NON-FINITE");
            g_fails += pass ? 0 : 1;
        }
    }

    llama_model_free(model);
    llama_backend_free();

    printf(g_fails == 0 ? "PASS\n" : "FAIL (%d)\n", g_fails);
    return g_fails == 0 ? 0 : 1;
}
