// compact MTP draft logits [K, n] vs the padded [n_vocab, n] graph: argmax, backend top-k and materialized logits
#include "../src/llama-graph.h"

#include "ggml-cpu.h"
#include "llama.h"

#include <cstdio>
#include <random>
#include <vector>

#undef NDEBUG
#include <cassert>

int main() {
    const int64_t V = 248320, E = 64;
    const int     k = 10;

    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 4);

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    int    n_checks = 0;
    int    n_fail   = 0;
    double max_diff = 0.0;

    auto check = [&](bool ok, const char * what) {
        n_checks++;
        if (!ok) { n_fail++; printf("FAIL: %s\n", what); }
    };
    auto diff = [&](const std::vector<float> & a, const std::vector<float> & b) {
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) { max_diff = std::max(max_diff, (double) std::fabs(a[i] - b[i])); }
        }
        return memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
    };

    for (int64_t K : {65536, 32768}) {
        for (int64_t n : {1, 4}) {
            ggml_init_params ip = { 16*1024*1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);

            ggml_tensor * head = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, K);
            ggml_tensor * h    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, n);
            ggml_tensor * lc   = ggml_mul_mat(ctx, head, h);

            ggml_tensor * pad  = ggml_pad(ctx, lc, (int) (V - K), 0, 0, 0);
            ggml_tensor * tail = ggml_cont(ctx, ggml_view_2d(ctx, pad, V - K, n, pad->nb[1], K*pad->nb[0]));
            ggml_tensor * full = ggml_concat(ctx, lc, ggml_scale_bias(ctx, tail, 0.0f, -INFINITY), 0);

            ggml_tensor * am_c = ggml_argmax(ctx, lc);
            ggml_tensor * am_f = ggml_argmax(ctx, full);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            std::vector<ggml_tensor *> ids, vals;
            for (ggml_tensor * t : {lc, full}) {
                for (int64_t r = 0; r < n; ++r) {
                    ggml_tensor * row = ggml_view_1d(ctx, t, t->ne[0], r*t->nb[1]);
                    ggml_tensor * top = ggml_top_k(ctx, row, k);
                    ggml_tensor * val = ggml_get_rows(ctx, ggml_reshape_2d(ctx, row, 1, row->ne[0]), top);
                    ids.push_back(top);
                    vals.push_back(val);
                    ggml_set_output(top);
                    ggml_set_output(val);
                    ggml_build_forward_expand(gf, val);
                }
            }
            for (ggml_tensor * t : {lc, full, am_c, am_f}) {
                ggml_set_output(t);
                ggml_build_forward_expand(gf, t);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            assert(buf);

            for (ggml_tensor * t : {head, h}) {
                std::vector<float> d(ggml_nelements(t));
                for (auto & x : d) { x = dist(rng); }
                ggml_backend_tensor_set(t, d.data(), 0, ggml_nbytes(t));
            }
            assert(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<int32_t> a(n), b(n);
            ggml_backend_tensor_get(am_c, a.data(), 0, n*sizeof(int32_t));
            ggml_backend_tensor_get(am_f, b.data(), 0, n*sizeof(int32_t));
            check(a == b, "argmax");

            for (int64_t r = 0; r < n; ++r) {
                std::vector<int32_t> i0(k), i1(k);
                std::vector<float>   v0(k), v1(k);
                ggml_backend_tensor_get(ids[r],      i0.data(), 0, k*sizeof(int32_t));
                ggml_backend_tensor_get(ids[n + r],  i1.data(), 0, k*sizeof(int32_t));
                ggml_backend_tensor_get(vals[r],     v0.data(), 0, k*sizeof(float));
                ggml_backend_tensor_get(vals[n + r], v1.data(), 0, k*sizeof(float));
                check(i0 == i1, "top_k ids");
                check(diff(v0, v1), "top_k values");
            }

            // NaN prefill catches any entry left unwritten
            std::vector<float> m(n*V, NAN), ref(n*V);
            llama_logits_get_rows(backend, lc, m.data(), n, V);
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_get(full, ref.data(), 0, ref.size()*sizeof(float));
            check(diff(m, ref), "materialized logits");

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }

    // gate: only top-k backend sampler chains may see compact logits
    llama_sampler * top  = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler * temp = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(top,  llama_sampler_init_top_k(10));
    llama_sampler_chain_add(temp, llama_sampler_init_temp(0.5f));
    unsetenv("LLAMA_MTP_VOCAB_TOP_COMPACT");
    check( llama_mtp_vocab_top_compact_ok({}),            "gate: no samplers");
    check( llama_mtp_vocab_top_compact_ok({{0, top}}),    "gate: top-k");
    check(!llama_mtp_vocab_top_compact_ok({{0, temp}}),   "gate: other sampler");
    setenv("LLAMA_MTP_VOCAB_TOP_COMPACT", "0", 1);
    check(!llama_mtp_vocab_top_compact_ok({}),            "gate: env off");
    llama_sampler_free(top);
    llama_sampler_free(temp);

    ggml_backend_free(backend);
    printf("checks=%d failed=%d max_diff=%g\n", n_checks, n_fail, max_diff);
    return n_fail != 0;
}
