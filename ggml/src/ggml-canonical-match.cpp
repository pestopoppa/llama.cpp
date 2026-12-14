#include "ggml-canonical-match.h"

#include <cstdint>
#include <vector>

bool ggml_is_transparent_view_op(const ggml_tensor * t) {
    return t && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) && t->view_src &&
        t->view_offs == 0 && t->type == t->view_src->type &&
        ggml_nelements(t) == ggml_nelements(t->view_src) &&
        ggml_is_contiguous(t) && ggml_is_contiguous(t->view_src);
}

const ggml_tensor * ggml_peel_transparent_views(const ggml_tensor * t) {
    for (int i = 0; i < 16 && ggml_is_transparent_view_op(t); ++i) {
        t = t->view_src;
    }
    return t;
}

const char * ggml_canonical_fail_reason_str(int reason) {
    static const char * const names[] = {
        "OK", "OP_MISMATCH", "NON_TRANSPARENT_VIEW", "EXTERNAL_CONSUMER_ESCAPE",
        "ALIAS_VIOLATION", "STRIDE_OR_ALIGN_VIOLATION", "GRAPH_LIFETIME_UNSAFE", "SPAN_EXCEEDED",
    };
    return reason >= 0 && reason < 8 ? names[reason] : "UNKNOWN";
}

namespace {
struct storage_range {
    const ggml_tensor * root;
    size_t offset;
    bool valid;
};

storage_range storage(const ggml_tensor * t) {
    size_t offset = 0;
    for (int i = 0; t->view_src; ++i) {
        if (i == GGML_CANONICAL_MAX_SPAN || t->view_offs > SIZE_MAX - offset) {
            return {t, 0, false};
        }
        offset += t->view_offs;
        t = t->view_src;
    }
    return {t, offset, true};
}

bool overlap(uintptr_t a, size_t an, uintptr_t b, size_t bn) {
    return a <= b ? b - a < an : a - b < bn;
}

bool aliases(const ggml_tensor * a, const ggml_tensor * b) {
    const auto sa = storage(a);
    const auto sb = storage(b);
    if (!sa.valid || !sb.valid) {
        return true;
    }
    if (sa.root == sb.root && overlap(sa.offset, ggml_nbytes(a), sb.offset, ggml_nbytes(b))) {
        return true;
    }
    const void * ad = a->data ? a->data : sa.root->data;
    const void * bd = b->data ? b->data : sb.root->data;
    if (!ad || !bd) { return false; }
    const uintptr_t ap = reinterpret_cast<uintptr_t>(ad);
    const uintptr_t bp = reinterpret_cast<uintptr_t>(bd);
    const size_t ao = a->data ? 0 : sa.offset;
    const size_t bo = b->data ? 0 : sb.offset;
    if (ao > UINTPTR_MAX - ap || bo > UINTPTR_MAX - bp) { return true; }
    return overlap(ap + ao, ggml_nbytes(a), bp + bo, ggml_nbytes(b));
}

bool references(const ggml_tensor * src, const ggml_tensor * target) {
    for (int i = 0; src; ++i) {
        if (src == target) { return true; }
        if (src->op != GGML_OP_VIEW && src->op != GGML_OP_RESHAPE && src->op != GGML_OP_NONE) {
            return false;
        }
        if (i == GGML_CANONICAL_MAX_SPAN) { return true; }
        src = src->view_src;
    }
    return false;
}
}

bool ggml_match_canonical_subgraph(const ggml_cgraph * graph, int start, const ggml_op * ops, int count,
        const int * outputs, int n_outputs, const ggml_canonical_match_opts * options,
        ggml_canonical_match_result * out) {
    if (!out) {
        return false;
    }
    *out = {};
    auto fail = [&](int reason) { out->fail_reason = reason; return false; };
    if (!graph || !ops || count <= 0 || count > GGML_CANONICAL_MAX_OPS ||
            start < 0 || start >= ggml_graph_n_nodes(const_cast<ggml_cgraph *>(graph)) || (outputs && n_outputs <= 0)) {
        return fail(GGML_CANONICAL_OP_MISMATCH);
    }
    const int n_nodes = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(graph));
    ggml_tensor * const * nodes = ggml_graph_nodes(const_cast<ggml_cgraph *>(graph));
    bool is_output[GGML_CANONICAL_MAX_OPS] = {};
    if (!outputs) {
        is_output[count - 1] = true;
    } else {
        for (int i = 0; i < n_outputs; ++i) {
            if (outputs[i] < 0 || outputs[i] >= count) {
                return fail(GGML_CANONICAL_OP_MISMATCH);
            }
            is_output[outputs[i]] = true;
        }
    }
    const ggml_canonical_match_opts defaults = {};
    const auto & opts = options ? *options : defaults;
    int end = start;
    while (out->n_ops < count) {
        if (end - start == GGML_CANONICAL_MAX_SPAN) {
            return fail(GGML_CANONICAL_SPAN_EXCEEDED);
        }
        if (end == n_nodes) {
            return fail(GGML_CANONICAL_OP_MISMATCH);
        }
        const auto * t = nodes[end++];
        out->span_nodes = end - start;
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) {
            if (!ggml_is_transparent_view_op(t) ||
                    ggml_is_transparent_view_op(ggml_peel_transparent_views(t))) {
                return fail(GGML_CANONICAL_NON_TRANSPARENT_VIEW);
            }
            ++out->n_views_peeled;
        } else {
            if (t->op != ops[out->n_ops] || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                return fail(GGML_CANONICAL_OP_MISMATCH);
            }
            out->node_idxs[out->n_ops++] = end - 1;
        }
    }
    auto position = [&](const ggml_tensor * t) {
        for (int i = 0; i < count; ++i) {
            if (nodes[out->node_idxs[i]] == t) { return i; }
        }
        return -1;
    };
    auto inside = [&](const ggml_tensor * t) {
        for (int i = start; i < end; ++i) {
            if (nodes[i] == t) { return true; }
        }
        return false;
    };
    bool edges[GGML_CANONICAL_MAX_OPS][GGML_CANONICAL_MAX_OPS] = {};
    std::vector<const ggml_tensor *> inputs;
    for (int i = start; i < end; ++i) {
        const auto * t = nodes[i];
        const int p = position(ggml_peel_transparent_views(t));
        const bool exported = p >= 0 && is_output[p];
        if (!exported && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return fail(GGML_CANONICAL_EXTERNAL_CONSUMER_ESCAPE);
        }
        for (int j = 0; !exported && j < n_nodes; ++j) {
            if (j >= start && j < end) { continue; }
            const auto * consumer = nodes[j];
            if (consumer->view_src == t) { return fail(GGML_CANONICAL_EXTERNAL_CONSUMER_ESCAPE); }
            for (const auto * src : consumer->src) {
                if (references(src, t)) { return fail(GGML_CANONICAL_EXTERNAL_CONSUMER_ESCAPE); }
            }
        }
        for (const auto * src : t->src) {
            if (!src) { continue; }
            const auto * root = ggml_peel_transparent_views(src);
            if (ggml_is_transparent_view_op(root)) { return fail(GGML_CANONICAL_NON_TRANSPARENT_VIEW); }
            const int q = position(root);
            const int dest = position(t);
            if (q >= 0) {
                if (!inside(src) || out->node_idxs[q] >= i) { return fail(GGML_CANONICAL_OP_MISMATCH); }
                if (dest >= 0) { edges[q][dest] = edges[dest][q] = true; }
            } else {
                inputs.push_back(src);
                inputs.push_back(root);
            }
        }
    }
    bool reached[GGML_CANONICAL_MAX_OPS] = {true};
    for (int pass = 0; pass < count; ++pass) {
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < count; ++j) { reached[j] |= reached[i] && edges[i][j]; }
        }
    }
    for (int i = 0; i < count; ++i) {
        if (!reached[i]) { return fail(GGML_CANONICAL_OP_MISMATCH); }
        const auto * t = nodes[out->node_idxs[i]];
        if (opts.required_ne0_align < 0 || (opts.required_ne0_align && t->ne[0] % opts.required_ne0_align)) {
            return fail(GGML_CANONICAL_STRIDE_OR_ALIGN_VIOLATION);
        }
        if (!is_output[i]) { continue; }
        if (opts.require_contiguous_io && !ggml_is_contiguous(t)) {
            return fail(GGML_CANONICAL_STRIDE_OR_ALIGN_VIOLATION);
        }
        for (const auto * input : inputs) {
            if (!opts.allow_inplace && aliases(t, input)) { return fail(GGML_CANONICAL_ALIAS_VIOLATION); }
        }
    }
    for (const auto * input : inputs) {
        if ((opts.require_contiguous_io && !ggml_is_contiguous(input)) ||
                (opts.required_ne0_align > 0 && input->ne[0] % opts.required_ne0_align)) {
            return fail(GGML_CANONICAL_STRIDE_OR_ALIGN_VIOLATION);
        }
    }
    if (opts.require_identity_copy && !opts.identity_copy_proven) {
        return fail(GGML_CANONICAL_GRAPH_LIFETIME_UNSAFE);
    }
    out->matched = true;
    return true;
}
