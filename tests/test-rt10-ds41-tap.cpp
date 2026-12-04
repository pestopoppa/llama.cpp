#include "../tools/moe-trace/moe-trace-tap.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#define RT10_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

int main() {
    ggml_init_params p = { 1u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 2);
    ggml_tensor * topk = ggml_argsort_top_k(ctx, scores, 3);
    ggml_set_name(topk, "ffn_moe_topk-1");
    ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 4);
    ggml_tensor * tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    ggml_tensor * hash = ggml_get_rows(ctx, table, tokens);
    ggml_set_name(hash, "ffn_moe_topk-0");
    ggml_tensor * mtp = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 2);
    ggml_set_name(mtp, "ffn_moe_topk-2");
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, hash);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    const int32_t sorted[] = {7, 4, 2, 0, 1, 3, 5, 6, 6, 3, 1, 0, 2, 4, 5, 7};
    const int32_t hashed[] = {0, 7, 3, 5, 1, 6};
    ggml_backend_tensor_set(topk->view_src, sorted, 0, sizeof(sorted));
    const int32_t table_data[] = {0, 7, 3, 2, 4, 1, 5, 1, 6, 3, 2, 0};
    const int32_t token_data[] = {0, 2};
    ggml_backend_tensor_set(table, table_data, 0, sizeof(table_data));
    ggml_backend_tensor_set(tokens, token_data, 0, sizeof(token_data));
    RT10_CHECK(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS);
    int32_t actual[6];
    ggml_backend_tensor_get(hash, actual, 0, sizeof(actual));
    RT10_CHECK(std::equal(actual, actual + 6, hashed));
    moe_trace::tap_state st;
    st.model_n_layer = 2;
    st.model_n_expert_fallback = 8;
    RT10_CHECK(hash->op == GGML_OP_GET_ROWS && hash->type == GGML_TYPE_I32);
    RT10_CHECK(moe_trace::moe_trace_cb(topk, true, &st));
    RT10_CHECK(moe_trace::moe_trace_cb(topk, false, &st));
    RT10_CHECK(moe_trace::moe_trace_cb(hash, false, &st));
    RT10_CHECK(!moe_trace::moe_trace_cb(mtp, true, &st));
    RT10_CHECK(moe_trace::moe_trace_cb(mtp, false, &st));
    RT10_CHECK(st.fatal.empty() && st.cur.size() == 2);
    std::vector<moe_trace::layer_info> layers;
    bool known = false;
    moe_trace::assembled_forward out;
    moe_trace::guard_stats gs;
    std::string msg;
    RT10_CHECK(moe_trace::assemble_forward(st.cur, 2, false, false, layers, known, out, gs, msg) == moe_trace::RC_DONE);
    const std::vector<int16_t> expected = {0, 7, 3, 7, 4, 2, 5, 1, 6, 6, 3, 1};
    RT10_CHECK(out.ids == expected);
    ggml_set_name(mtp, "ffn_moe_topk-9999999999999999999999999");
    RT10_CHECK(!moe_trace::moe_trace_cb(mtp, true, &st));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::puts("test-rt10-ds41-tap: all checks passed");
    return 0;
}
