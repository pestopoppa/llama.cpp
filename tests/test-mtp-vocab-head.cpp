// Q38FN-GEMV2 DRAFTVOCAB (src/llama-mtp-vocab-ops.h): MTP draft head restricted to a token subset.
//  For Q6_K and Q8_0 heads, n = 1 and n = 5 columns, a random K-of-V subset (plus K = V):
//   - every kept row's logit is BIT-EQUAL to the full head's logit (same ggml_mul_mat kernel, rows copied verbatim),
//     compared against the full head at the same n,
//   - every other row is -inf,
//   - when the full head's argmax is in the subset, the subset head picks the same token.
//  Then the real LLAMA_MTP_DRAFT_VOCAB_CTX path (llama_mtp_vocab_get / reset_ctx / add_ctx): static, anchor and
//  context rows bit-equal to the full head, everything else -inf, across reset, ring eviction and clear.
// Usage: test-mtp-vocab-head [n_threads]

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama.h"

#include "../src/llama-mtp-vocab.h"
#include "../src/llama-mtp-vocab-ops.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_nth = 4;

static int run(ggml_type type, int64_t d, int64_t V, int64_t K, int64_t n, unsigned seed, bool context = false) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    ggml_init_params ip = { (size_t) 512 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::vector<float> wf(d * V), hf(d * n);
    for (auto & x : wf) x = nd(rng);
    for (auto & x : hf) x = nd(rng);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, type, d, V);
    ggml_quantize_chunk(type, wf.data(), w->data, 0, V, d, nullptr);
    ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n);
    std::memcpy(h->data, hf.data(), hf.size() * sizeof(float));

    std::vector<int32_t> all(V);
    for (int64_t i = 0; i < V; ++i) all[i] = (int32_t) i;
    std::shuffle(all.begin(), all.end(), rng);
    std::vector<int32_t> ids(all.begin(), all.begin() + K);
    std::sort(ids.begin(), ids.end());

    const int64_t extra = context ? 4 : 0;
    ggml_tensor * ws = ggml_new_tensor_2d(ctx, type, d, K + extra);
    const size_t rs = ggml_row_size(type, d);
    for (int64_t j = 0; j < K; ++j) {
        std::memcpy((char *) ws->data + j * ws->nb[1], (const char *) w->data + ids[j] * w->nb[1], rs);
    }
    ggml_tensor * ix = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, K + extra);
    std::memcpy(ix->data, ids.data(), K * sizeof(int32_t));
    if (context) {
        int32_t * indices = (int32_t *) ix->data;
        for (int64_t j = 0; j < extra; ++j) {
            indices[K + j] = j < 2 ? all[K + j] : -1;
            std::memset((char *) ws->data + (K + j) * ws->nb[1], 0, rs);
            if (indices[K + j] >= 0) {
                std::memcpy((char *) ws->data + (K + j) * ws->nb[1],
                            (const char *) w->data + indices[K + j] * w->nb[1], rs);
                ids.push_back(indices[K + j]);
            }
        }
    }

    ggml_tensor * full = ggml_mul_mat(ctx, w, h);
    ggml_tensor * sub  = mtp_vocab::build_head(ctx, ws, ix, h, V);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, full);
    ggml_build_forward_expand(gf, sub);
    if (ggml_graph_compute_with_ctx(ctx, gf, g_nth) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "compute failed\n");
        return 1;
    }
    std::vector<char> keep(V, 0);
    for (int32_t i : ids) keep[i] = 1;
    int64_t bad = 0, argmax_checked = 0;
    for (int64_t c = 0; c < n; ++c) {
        const float * f = (const float *) ((char *) full->data + c * full->nb[1]);
        const float * s = (const float *) ((char *) sub->data + c * sub->nb[1]);
        int64_t af = 0, as = 0;
        for (int64_t v = 0; v < V; ++v) {
            if (keep[v]) {
                if (std::memcmp(&f[v], &s[v], sizeof(float)) != 0) ++bad;
            } else if (!(std::isinf(s[v]) && s[v] < 0)) {
                ++bad;
            }
            if (f[v] > f[af]) af = v;
            if (s[v] > s[as]) as = v;
        }
        if (keep[af]) {
            ++argmax_checked;
            if (as != af) ++bad;
        }
    }
    printf("  %-5s d=%lld V=%lld K=%lld n=%lld: %s (bad=%lld, argmax-in-subset cols=%lld)\n", ggml_type_name(type),
           (long long) d, (long long) V, (long long) K, (long long) n, bad ? "FAIL" : "OK", (long long) bad,
           (long long) argmax_checked);
    ggml_free(ctx);
    return bad ? 1 : 0;
}

#ifndef _WIN32 // llama_mtp_vocab_get is internal (not exported from a Windows DLL)
// the library builds its sub-head once per process, so this runs on a single head
static int run_ctx_api() {
    const int64_t d = 512, V = 4096, K = 700, C = 4, n = 5;
    const char * path = "test-mtp-vocab-head.ids";
    FILE * fp = fopen(path, "w");
    if (!fp) return 1;
    for (int64_t i = 0; i < K; ++i) fprintf(fp, "%lld\n", (long long) i); // static ids = [0, K)
    fclose(fp);
    setenv("LLAMA_MTP_DRAFT_VOCAB", path, 1);
    setenv("LLAMA_MTP_DRAFT_VOCAB_CTX", "4", 1);
    unsetenv("LLAMA_MTP_DRAFT_VOCAB_K");

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> wf(d * V), hf(d * n);
    for (auto & x : wf) x = nd(rng);
    for (auto & x : hf) x = nd(rng);

    ggml_context * wctx = ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, d, V);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
    if (!buf) return 1;
    ggml_quantize_chunk(w->type, wf.data(), w->data, 0, V, d, nullptr);

    // cold first request: calls made before the sub-head is built are applied by the build
    const std::vector<llama_token> cold = { 1500, 1501, 1502 };
    const llama_token cold_add = 1503;
    llama_mtp_vocab_reset_ctx(cold.data(), (int32_t) cold.size());
    llama_mtp_vocab_add_ctx(&cold_add, 1);

    const llama_mtp_vocab * voc = llama_mtp_vocab_get(w);
    remove(path);
    if (!voc || voc->idx->ne[0] != K + C || voc->w_sub->ne[1] != K + C) {
        printf("  ctx api: FAIL (not active)\n");
        return 1;
    }

    ggml_context * ctx = ggml_init({ (size_t) 64 * 1024 * 1024, nullptr, false });
    ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n);
    std::memcpy(h->data, hf.data(), hf.size() * sizeof(float));
    ggml_tensor * full = ggml_mul_mat(ctx, w, h);
    ggml_tensor * sub  = mtp_vocab::build_head(ctx, voc->w_sub, voc->idx, h, V);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, full);
    ggml_build_forward_expand(gf, sub);

    // the same graph is recomputed after each update, as with graph reuse
    int fails = 0;
    auto check = [&](const char * name, const std::vector<int32_t> & dyn) {
        const int32_t * ix = (const int32_t *) voc->idx->data;
        int64_t bad = 0;
        for (int64_t j = 0; j < C; ++j) {
            if (ix[K + j] != (j < (int64_t) dyn.size() ? dyn[j] : -1)) ++bad;
        }
        if (ggml_graph_compute_with_ctx(ctx, gf, g_nth) != GGML_STATUS_SUCCESS) ++bad;
        std::vector<char> keep(V, 0);
        for (int64_t v = 0; v < K; ++v) keep[v] = 1;
        for (int32_t t : dyn) if (t >= 0) keep[t] = 1;
        for (int64_t c = 0; c < n; ++c) {
            const float * f = (const float *) ((char *) full->data + c * full->nb[1]);
            const float * s = (const float *) ((char *) sub->data + c * sub->nb[1]);
            for (int64_t v = 0; v < V; ++v) {
                if (keep[v] ? std::memcmp(&f[v], &s[v], sizeof(float)) != 0 : !(std::isinf(s[v]) && s[v] < 0)) ++bad;
            }
        }
        printf("  ctx api %-12s: %s (bad=%lld)\n", name, bad ? "FAIL" : "OK", (long long) bad);
        fails += bad ? 1 : 0;
    };

    check("cold", { 1500, 1501, 1502, 1503 });
    const std::vector<llama_token> prompt = { 1000, 1001, 5, 1002, 1003, 1002, -1, (llama_token) V, 1004 };
    llama_mtp_vocab_reset_ctx(prompt.data(), (int32_t) prompt.size());
    check("reset", { 1000, 1003, 1002, 1004 }); // oldest first
    const std::vector<llama_token> add = { 5, 1000, 1004, 2000, 2001, 2002, 2003 };
    llama_mtp_vocab_add_ctx(add.data(), (int32_t) add.size());
    check("ring", { 1000, 2003, 2001, 2002 }); // anchor kept, ring wrapped
    llama_mtp_vocab_reset_ctx(prompt.data(), 2);
    check("partial", { 1000, 1001 });
    const std::vector<llama_token> more = { 2000, 2001, 2002 };
    llama_mtp_vocab_add_ctx(more.data(), (int32_t) more.size());
    check("fill-evict", { 1000, 2002, 2000, 2001 }); // empty slots first, then the oldest
    llama_mtp_vocab_reset_ctx(nullptr, 0);
    check("clear", {});
    const llama_token again = 2000;
    llama_mtp_vocab_add_ctx(&again, 1);
    check("add-after", { -1, 2000 });

    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(wctx);
    return fails ? 1 : 0;
}
#endif

int main(int argc, char ** argv) {
    if (argc > 1) g_nth = std::max(1, atoi(argv[1]));
    int fails = 0;
    for (ggml_type t : { GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        for (int64_t n : { 1, 5 }) {
            fails += run(t, 512, 4096, 700, n, 1234u + (unsigned) n);
            fails += run(t, 512, 4096, 700, n, 4321u + (unsigned) n, true);
            fails += run(t, 512, 4096, 4096, n, 99u + (unsigned) n);
        }
    }
#ifndef _WIN32
    fails += run_ctx_api();
#endif
    printf("%s\n", fails ? "FAILED" : "ALL OK");
    return fails ? 1 : 0;
}
