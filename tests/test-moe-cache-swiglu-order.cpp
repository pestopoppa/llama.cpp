// graph-order test: ggml_build_forward_order keeps {MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU} consecutive
#include <algorithm>
#include <cstdlib>
#include "ggml.h"
#include "ggml-impl.h"

#include <cstdio>
#include <vector>

static int find(const ggml_cgraph * g, const ggml_tensor * t) {
    for (int i = 0; i < g->n_nodes; i++) if (g->nodes[i] == t) return i;
    return -1;
}

static bool run(bool ordered) {
    ggml_init_params ip = { 16*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * bank = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 8, 8);
    ggml_tensor * vg   = ggml_view_3d(ctx, bank, 16, 8, 8, bank->nb[1], bank->nb[2], 0);
    ggml_tensor * vu   = ggml_view_3d(ctx, bank, 16, 8, 8, bank->nb[1], bank->nb[2], 0);
    ggml_tensor * b    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 1, 4);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 4);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, vu, b, ids);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, vg, b, ids);
    ggml_tensor * glu  = ggml_swiglu_split(ctx, gate, up);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    if (ordered) {
        ggml_build_forward_order(gf, vg);
        ggml_build_forward_order(gf, vu);
    }
    ggml_build_forward_expand(gf, glu);

    int ig = find(gf, gate), iu = find(gf, up), il = find(gf, glu);
    bool consec = ig >= 0 && iu >= 0 && il >= 0 && std::abs(ig - iu) == 1 && il == std::max(ig, iu) + 1;
    bool fuse = false;
    if (consec) {
        const ggml_op ops[2] = { GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
        const int a[2] = { ig, il }, c[2] = { iu, il };
        fuse = ggml_can_fuse_ext(gf, a, ops, 2) && ggml_can_fuse_ext(gf, c, ops, 2);
    }
    printf("ordered=%d gate=%d up=%d glu=%d consecutive=%d fusable=%d\n", ordered, ig, iu, il, consec, fuse);
    ggml_free(ctx);
    return consec && fuse;
}

int main() {
    bool old_ok = run(false);
    bool new_ok = run(true);
    if (old_ok) { printf("FAIL: old order unexpectedly fusable\n"); return 1; }
    if (!new_ok) { printf("FAIL: ordered graph not fusable\n"); return 1; }
    printf("PASS\n");
    return 0;
}
