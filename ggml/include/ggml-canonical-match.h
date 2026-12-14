#ifndef GGML_CANONICAL_MATCH_H
#define GGML_CANONICAL_MATCH_H

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_CANONICAL_MAX_OPS 32
#define GGML_CANONICAL_MAX_SPAN 64

enum ggml_canonical_fail_reason {
    GGML_CANONICAL_OK = 0,
    GGML_CANONICAL_OP_MISMATCH,
    GGML_CANONICAL_NON_TRANSPARENT_VIEW,
    GGML_CANONICAL_EXTERNAL_CONSUMER_ESCAPE,
    GGML_CANONICAL_ALIAS_VIOLATION,
    GGML_CANONICAL_STRIDE_OR_ALIGN_VIOLATION,
    GGML_CANONICAL_GRAPH_LIFETIME_UNSAFE,
    GGML_CANONICAL_SPAN_EXCEEDED,
};

struct ggml_canonical_match_result {
    bool matched;
    int n_ops;
    int node_idxs[GGML_CANONICAL_MAX_OPS];
    int span_nodes;
    int n_views_peeled;
    int fail_reason;
};

struct ggml_canonical_match_opts {
    bool allow_inplace;
    int64_t required_ne0_align;
    bool require_contiguous_io;
    bool require_identity_copy;
    bool identity_copy_proven;
};

GGML_API bool ggml_is_transparent_view_op(const struct ggml_tensor * t);
GGML_API const struct ggml_tensor * ggml_peel_transparent_views(const struct ggml_tensor * t);
GGML_API const char * ggml_canonical_fail_reason_str(int reason);
// Output positions index the requested ops; NULL selects the last op.
GGML_API bool ggml_match_canonical_subgraph(
        const struct ggml_cgraph * cgraph, int start_idx,
        const enum ggml_op * ops, int n_ops,
        const int * output_op_positions, int n_outputs,
        const struct ggml_canonical_match_opts * opts,
        struct ggml_canonical_match_result * out);

#ifdef __cplusplus
}
#endif
#endif
