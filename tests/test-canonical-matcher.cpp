#include "ggml-canonical-match.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
const ggml_op ops[] = {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_SQR, GGML_OP_SQRT};

struct fixture {
    ggml_context * ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
    ggml_cgraph * graph;
    ggml_tensor * input;
    ggml_tensor * nodes[5];
    ggml_tensor * view = nullptr;
    ggml_canonical_match_opts opts = {};
    ggml_canonical_match_result result = {};

    explicit fixture(int view_kind = 0, int64_t width = 128) {
        CHECK(ctx);
        graph = ggml_new_graph_custom(ctx, 256, false);
        input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 2);
        nodes[0] = ggml_rms_norm(ctx, input, 1e-5f);
        nodes[1] = ggml_mul(ctx, nodes[0], input);
        ggml_tensor * middle = nodes[1];
        if (view_kind) {
            view = ggml_view_2d(ctx, middle, width, 2, middle->nb[1], 0);
            if (view_kind == 2) { view->view_offs = sizeof(float); }
            if (view_kind == 3) { view->nb[1] += sizeof(float); }
            middle = view;
        }
        nodes[2] = ggml_add(ctx, middle, input);
        nodes[3] = ggml_sqr(ctx, nodes[2]);
        nodes[4] = ggml_sqrt(ctx, nodes[3]);
        ggml_build_forward_expand(graph, nodes[4]);
    }
    ~fixture() { ggml_free(ctx); }
    bool match(const int * outputs = nullptr, int n_outputs = 0) {
        return ggml_match_canonical_subgraph(graph, 0, ops, 5, outputs, n_outputs, &opts, &result);
    }
    void fails(int reason) {
        CHECK(!match());
        CHECK(!result.matched);
        if (result.fail_reason != reason) {
            std::fprintf(stderr, "expected %s, got %s\n", ggml_canonical_fail_reason_str(reason),
                         ggml_canonical_fail_reason_str(result.fail_reason));
            std::abort();
        }
    }
};
}

int main() {
    {
        fixture f;
        CHECK(f.match());
        CHECK(f.result.n_ops == 5 && f.result.span_nodes == 5 && f.result.n_views_peeled == 0);
        for (int i = 0; i < 5; ++i) { CHECK(f.result.node_idxs[i] == i); }
    }
    {
        fixture f(1);
        CHECK(f.match());
        CHECK(f.result.span_nodes == 6 && f.result.n_views_peeled == 1);
        for (int i = 0; i < 5; ++i) { CHECK(f.result.node_idxs[i] == i + (i >= 2)); }
        CHECK(ggml_peel_transparent_views(f.view) == f.nodes[1]);
        f.view->op = GGML_OP_RESHAPE;
        CHECK(f.match());
        f.view->type = GGML_TYPE_F16;
        f.fails(GGML_CANONICAL_NON_TRANSPARENT_VIEW);
        f.view->type = GGML_TYPE_F32;
        --f.view->ne[0];
        f.fails(GGML_CANONICAL_NON_TRANSPARENT_VIEW);
    }
    { fixture f(2); f.fails(GGML_CANONICAL_NON_TRANSPARENT_VIEW); }
    { fixture f(3); f.fails(GGML_CANONICAL_NON_TRANSPARENT_VIEW); }
    for (int kind : {0, 1}) {
        fixture f(kind);
        ggml_build_forward_expand(f.graph, ggml_sqr(f.ctx, kind ? f.view : f.nodes[1]));
        f.fails(GGML_CANONICAL_EXTERNAL_CONSUMER_ESCAPE);
        const int outputs[] = {1, 4};
        CHECK(f.match(outputs, 2));
    }
    {
        fixture f;
        auto * alias = ggml_view_tensor(f.ctx, f.nodes[1]);
        ggml_build_forward_expand(f.graph, ggml_sqr(f.ctx, alias));
        f.fails(GGML_CANONICAL_EXTERNAL_CONSUMER_ESCAPE);
    }
    {
        fixture f;
        f.nodes[1]->flags |= GGML_TENSOR_FLAG_OUTPUT;
        f.fails(GGML_CANONICAL_EXTERNAL_CONSUMER_ESCAPE);
    }
    {
        fixture f;
        char memory[4096] = {};
        f.input->data = memory;
        f.nodes[4]->data = memory + sizeof(float);
        f.fails(GGML_CANONICAL_ALIAS_VIOLATION);
        f.opts.allow_inplace = true;
        CHECK(f.match());
        f.opts.allow_inplace = false;
        f.nodes[4]->data = nullptr;
        f.input->data = nullptr;
        f.nodes[4]->view_src = f.input;
        f.fails(GGML_CANONICAL_ALIAS_VIOLATION);
        f.opts.allow_inplace = true;
        CHECK(f.match());
    }
    {
        fixture f;
        f.opts.required_ne0_align = 128;
        f.opts.require_contiguous_io = true;
        CHECK(f.match());
        f.opts.require_identity_copy = true;
        f.fails(GGML_CANONICAL_GRAPH_LIFETIME_UNSAFE);
        f.opts.identity_copy_proven = true;
        CHECK(f.match());
        f.input->nb[1] += sizeof(float);
        f.fails(GGML_CANONICAL_STRIDE_OR_ALIGN_VIOLATION);
    }
    {
        fixture f(0, 64);
        f.opts.required_ne0_align = 128;
        f.fails(GGML_CANONICAL_STRIDE_OR_ALIGN_VIOLATION);
    }
    {
        fixture f;
        f.nodes[2]->src[0] = f.input;
        f.fails(GGML_CANONICAL_OP_MISMATCH);
        CHECK(!ggml_match_canonical_subgraph(f.graph, -1, ops, 5, nullptr, 0, nullptr, &f.result));
        CHECK(!ggml_match_canonical_subgraph(f.graph, 0, ops, 33, nullptr, 0, nullptr, &f.result));
    }
    {
        fixture f;
        ggml_tensor * t = f.input;
        for (int i = 0; i < 17; ++i) { t = ggml_view_2d(f.ctx, t, t->ne[0], t->ne[1], t->nb[1], 0); t->view_src = i ? t->src[0] : f.input; }
        CHECK(ggml_is_transparent_view_op(ggml_peel_transparent_views(t)));
        t->view_src = t;
        CHECK(ggml_peel_transparent_views(t) == t);
    }
    {
        fixture f;
        ggml_graph_clear(f.graph);
        for (int i = 0; i < GGML_CANONICAL_MAX_SPAN; ++i) {
            ggml_graph_add_node(f.graph, ggml_view_2d(f.ctx, f.input, 128, 2, f.input->nb[1], 0));
        }
        ggml_graph_add_node(f.graph, f.nodes[0]);
        f.fails(GGML_CANONICAL_SPAN_EXCEEDED);
    }
    {
        fixture f;
        ggml_graph_clear(f.graph);
        auto * gate_view = ggml_view_2d(f.ctx, f.input, 128, 2, f.input->nb[1], 0);
        auto * gate = ggml_cont(f.ctx, gate_view);
        auto * activated = ggml_sqr(f.ctx, gate);
        auto * output = ggml_mul(f.ctx, f.nodes[1], activated);
        ggml_build_forward_expand(f.graph, output);
        const ggml_op branch_ops[] = {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_CONT, GGML_OP_SQR, GGML_OP_MUL};
        CHECK(ggml_match_canonical_subgraph(f.graph, 0, branch_ops, 5, nullptr, 0, &f.opts, &f.result));
        CHECK(f.result.n_views_peeled == 1 && f.result.span_nodes == 6);
        for (int i = 0; i < 5; ++i) { CHECK(f.result.node_idxs[i] == i + (i >= 2)); }
    }
    CHECK(!ggml_is_transparent_view_op(nullptr));
    CHECK(ggml_peel_transparent_views(nullptr) == nullptr);
    CHECK(std::strcmp(ggml_canonical_fail_reason_str(-1), "UNKNOWN") == 0);
    std::puts("test-canonical-matcher: all cases passed");
    return 0;
}
