// DSPARK-ANCHOR-STRIDED-VIEW-1: get_rows over a strided 1D id view must equal get_rows over ggml_cont_1d ids,
// and the strided graph must contain no GGML_OP_CONT node.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    const int64_t n_embd = 16, n_vocab = 32, block = 8, nb = 5, n_tokens = block * nb;
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_tensor * tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);

    ggml_tensor * ref_ids = ggml_cont_1d(ctx, ggml_view_2d(ctx, tok, 1, nb, block * tok->nb[0], 0), nb);
    ggml_tensor * ref     = ggml_get_rows(ctx, emb, ref_ids);

    ggml_tensor * ids = ggml_view_1d(ctx, tok, nb, 0);
    ids->nb[0] = block * tok->nb[0];
    ids->nb[1] = ids->nb[2] = ids->nb[3] = nb * ids->nb[0];
    ggml_tensor * got = ggml_get_rows(ctx, emb, ids);

    if (got->ne[0] != ref->ne[0] || got->ne[1] != ref->ne[1] || got->ne[2] != ref->ne[2]) { printf("FAIL shape\n"); return 1; }
    if (ggml_is_contiguous(ids) || got->src[1]->op == GGML_OP_CONT) { printf("FAIL not a strided view\n"); return 1; }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, got);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (ggml_graph_node(gf, i)->op == GGML_OP_CONT) { printf("FAIL cont in strided graph\n"); return 1; }
    }
    ggml_build_forward_expand(gf, ref);

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    std::vector<float> e(n_embd * n_vocab);
    for (size_t i = 0; i < e.size(); ++i) e[i] = (float) i * 0.37f - 5.f;
    std::vector<int32_t> t(n_tokens);
    for (int i = 0; i < n_tokens; ++i) t[i] = (i * 7 + 3) % n_vocab;
    ggml_backend_tensor_set(emb, e.data(), 0, ggml_nbytes(emb));
    ggml_backend_tensor_set(tok, t.data(), 0, ggml_nbytes(tok));
    ggml_backend_graph_compute(be, gf);

    std::vector<float> a(n_embd * nb), b(n_embd * nb);
    ggml_backend_tensor_get(got, a.data(), 0, ggml_nbytes(got));
    ggml_backend_tensor_get(ref, b.data(), 0, ggml_nbytes(ref));
    if (memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) { printf("FAIL values\n"); return 1; }

    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    printf("OK\n");
    return 0;
}
