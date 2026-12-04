// Host-only (no CUDA/HIP, no compute) check that the DFLASH2 conv / selector-lattice matchers in ak-fused.cuh accept
// the exact graphs built by src/models/dflash.cpp build_dflash2_conv (fast path) and build_post_sampling (selector
// pins on), with zero rejections. Graphs are built in a no_alloc context: only structure is inspected.
#define AK_DF2_HOST_ONLY 1
#include "../ggml/src/ggml-cuda/ak-fused.cuh"

#include <cstdio>
#include <cstring>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static ggml_context * mk_ctx() {
    ggml_init_params ip = { (size_t) 256 * 1024 * 1024, nullptr, true };
    return ggml_init(ip);
}

// mirror of build_dflash2_conv (ak_fast branch), including the producer pins
static ggml_tensor * conv(ggml_context * ctx0, ggml_cgraph * gf, ggml_tensor * hidden, ggml_tensor * dynamic,
                          ggml_tensor * base, int side, int64_t n_blocks, int64_t K, int64_t group_size) {
    const int64_t hidden_size = hidden->ne[0], n_tokens = hidden->ne[1], n_groups = hidden_size / group_size;
    const int64_t block_size = n_tokens / n_blocks;
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    ggml_build_forward_expand(gf, hidden);
    ggml_build_forward_expand(gf, dynamic);
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, K, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, K, n_tokens, coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
    ggml_tensor * c4 = ggml_reshape_4d(ctx0, ggml_cont(ctx0, coeffs_side), 1, n_groups, K, n_tokens);
    ggml_tensor * w  = ggml_repeat_4d(ctx0, c4, group_size, n_groups, K, n_tokens);
    ggml_tensor * base_side = ggml_view_4d(ctx0, base, group_size, n_groups, K, 1,
            ggml_row_size(base->type, group_size), base->nb[1], base->nb[2], side * base->nb[2]);
    w = ggml_add(ctx0, w, base_side);
    ggml_tensor * padded = K > 1 ? ggml_pad_ext(ctx0, blocks, 0, 0, (int) K - 1, 0, 0, 0, 0, 0) : blocks;
    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < K; ++tap) {
        ggml_tensor * w_tap = ggml_view_3d(ctx0, w, hidden_size, block_size, n_blocks, w->nb[3], w->nb[3] * block_size, tap * w->nb[2]);
        ggml_tensor * values = ggml_view_3d(ctx0, padded, hidden_size, block_size, n_blocks, padded->nb[1], padded->nb[2], (K - 1 - tap) * padded->nb[1]);
        ggml_tensor * term = ggml_mul(ctx0, w_tap, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return ggml_reshape_2d(ctx0, result, hidden_size, n_tokens);
}

static void test_conv(int64_t n_blocks, int64_t block_size) {
    const int64_t hidden = 5120, K = 2, group = 16, n_tokens = n_blocks * block_size, n_groups = hidden / group;
    ggml_context * ctx = mk_ctx();
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8192, false);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tokens);
    ggml_tensor * wdyn  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hidden, n_groups * K * 2);
    ggml_tensor * wo    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hidden, hidden);
    ggml_tensor * base  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, K, 2);
    ggml_tensor * dyn   = ggml_mul_mat(ctx, wdyn, x);
    // side 0 on the residual input, side 1 on a freshly produced (matmul+add) branch output, like the layer does
    ggml_tensor * c0 = conv(ctx, gf, x, dyn, base, 0, n_blocks, K, group);
    ggml_tensor * y  = ggml_add(ctx, ggml_mul_mat(ctx, wo, c0), x);
    ggml_tensor * c1 = conv(ctx, gf, y, dyn, base, 1, n_blocks, K, group);
    ggml_tensor * out = ggml_add(ctx, c1, y);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    int matched = 0, rejected = 0, sides[2] = {0, 0};
    const ggml_tensor * want_dst[2] = { c0->src[0], c1->src[0] };
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (gf->nodes[i]->op != GGML_OP_CONT) continue;
        ak_df2_conv_match m;
        if (ak_df2_conv_match_at(gf, i, m)) {
            matched++;
            CHECK(m.hidden == hidden && m.K == K && m.group_size == group && m.block_size == block_size &&
                  m.n_blocks == n_blocks && m.n_tokens == n_tokens, "conv params");
            for (int s = 0; s < 2; ++s) if (m.dst == want_dst[s]) sides[s]++;
            i = m.end;
        } else if (strcmp(m.why, "node is not an F32 CONT") && strcmp(m.why, "CONT src is not a 3d F32 tensor") &&
                   strcmp(m.why, "K out of range / CONT shape")) {
            rejected++;
            fprintf(stderr, "  conv reject at node %d (%s): %s\n", i, gf->nodes[i]->name, m.why);
        }
    }
    printf("conv  n_blocks=%lld block_size=%lld: matched %d/2 (side0 %d side1 %d), rejected %d\n",
           (long long) n_blocks, (long long) block_size, matched, sides[0], sides[1], rejected);
    CHECK(matched == 2 && sides[0] == 1 && sides[1] == 1 && rejected == 0, "conv nb=%lld bs=%lld", (long long) n_blocks, (long long) block_size);
    ggml_free(ctx);
}

// mirror of build_post_sampling (selector branch, GGML_CUDA_AK_DF2_SELECTOR_FUSE=1 pins, no dev-select tail)
static void test_sel(int64_t n_blocks, ggml_type tab_type) {
    const int64_t top_k = 16, rank = 256, n_embd = 5120, n_vocab = 4096, tokens_per_block = 8;
    const int64_t n_tokens = n_blocks * tokens_per_block;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, 8);
    ggml_context * ctx0 = mk_ctx();
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 8192, false);
    ggml_tensor * x       = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * lm      = ggml_new_tensor_2d(ctx0, GGML_TYPE_Q8_0, n_embd, n_vocab);
    ggml_tensor * sel_hid = ggml_new_tensor_2d(ctx0, GGML_TYPE_Q8_0, n_embd, rank);
    ggml_tensor * t_next  = ggml_new_tensor_2d(ctx0, tab_type, rank, n_vocab);
    ggml_tensor * t_prev  = ggml_new_tensor_2d(ctx0, tab_type, rank, n_vocab);
    ggml_tensor * tokens  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(tokens);
    ggml_tensor * t_embd   = ggml_rms_norm(ctx0, x, 1e-6f);
    ggml_tensor * t_logits = ggml_mul_mat(ctx0, lm, t_embd);
    ggml_build_forward_expand(gf, t_embd);
    ggml_build_forward_expand(gf, t_logits);

    ggml_tensor * candidates = ggml_top_k(ctx0, t_logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, t_logits, 1, t_logits->ne[0], n_tokens);
    ggml_tensor * unary = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    std::vector<ggml_tensor *> candidate_ids(block_size), unary_logits(block_size);
    for (int64_t pos = 1; pos < block_size; ++pos) {
        candidate_ids[pos] = ggml_cont_2d(ctx0, ggml_view_2d(ctx0, candidates, top_k, n_blocks,
                tokens_per_block * candidates->nb[1], pos * candidates->nb[1]), top_k, n_blocks);
        unary_logits[pos] = ggml_cont_2d(ctx0, ggml_view_2d(ctx0, unary, top_k, n_blocks,
                tokens_per_block * unary->nb[1], pos * unary->nb[1]), top_k, n_blocks);
    }
    ggml_tensor * hidden = ggml_mul_mat(ctx0, sel_hid, t_embd);
    ggml_tensor * anchor_ids = ggml_cont_1d(ctx0, ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
    ggml_build_forward_expand(gf, candidates);
    ggml_build_forward_expand(gf, unary);
    ggml_build_forward_expand(gf, hidden);
    ggml_build_forward_expand(gf, anchor_ids);

    ggml_tensor * packed = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);
    for (int64_t pos = 1; pos < block_size; ++pos) {
        ggml_tensor * ids = candidate_ids[pos];
        ggml_tensor * un  = unary_logits[pos];
        ggml_tensor * successor = ggml_get_rows(ctx0, t_next, ggml_reshape_1d(ctx0, ids, top_k * n_blocks));
        successor = ggml_reshape_3d(ctx0, successor, rank, top_k, n_blocks);
        ggml_tensor * hidden_pos = ggml_cont(ctx0, ggml_view_2d(ctx0, hidden, rank, n_blocks,
                tokens_per_block * hidden->nb[1], pos * hidden->nb[1]));
        hidden_pos = ggml_reshape_3d(ctx0, hidden_pos, rank, 1, n_blocks);
        ggml_tensor * predecessor;
        if (pos == 1) {
            predecessor = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, t_prev, anchor_ids), rank, 1, n_blocks);
        } else {
            predecessor = ggml_get_rows(ctx0, t_prev, ggml_reshape_1d(ctx0, candidate_ids[pos - 1], top_k * n_blocks));
            predecessor = ggml_reshape_3d(ctx0, predecessor, rank, top_k, n_blocks);
        }
        ggml_tensor * conditioned = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, hidden_pos, predecessor));
        ggml_tensor * scores = ggml_mul_mat(ctx0, successor, conditioned);
        if (pos == 1) scores = ggml_repeat_4d(ctx0, scores, top_k, top_k, n_blocks, 1);
        ggml_tensor * unary_3d = ggml_reshape_3d(ctx0, un, top_k, 1, n_blocks);
        scores = ggml_add(ctx0, scores, ggml_repeat(ctx0, unary_3d, scores));
        ggml_tensor * row = ggml_concat(ctx0, ggml_cast(ctx0, ids, GGML_TYPE_F32),
                ggml_reshape_2d(ctx0, scores, top_k * top_k, n_blocks), 0);
        row = ggml_pad(ctx0, row, n_embd - row->ne[0], 0, 0, 0);
        row = ggml_reshape_3d(ctx0, row, n_embd, 1, n_blocks);
        packed = ggml_concat(ctx0, packed, row, 1);
    }
    ggml_tensor * last = packed;
    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    ggml_set_output(packed);
    ggml_build_forward_expand(gf, packed);

    int matched = 0, rejected = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (gf->nodes[i]->op != GGML_OP_FILL) continue;
        ak_df2_sel_match m;
        if (ak_df2_sel_match_at(gf, i, m)) {
            matched++;
            CHECK(m.P == block_size - 1 && m.K == top_k && m.R == rank && m.NB == n_blocks && m.E == n_embd &&
                  m.dst == last && m.next == t_next && m.prev == t_prev, "sel params");
            i = m.end;
        } else {
            rejected++;
            fprintf(stderr, "  sel reject at node %d: %s\n", i, m.why);
        }
    }
    printf("sel   n_blocks=%lld block_size=%lld table=%s: matched %d/1, rejected %d\n",
           (long long) n_blocks, (long long) block_size, ggml_type_name(tab_type), matched, rejected);
    CHECK(matched == 1 && rejected == 0, "sel nb=%lld", (long long) n_blocks);
    ggml_free(ctx0);
}

int main() {
    for (int64_t nb : {1, 4}) for (int64_t bs : {1, 8}) test_conv(nb, bs);
    for (int64_t nb : {1, 4}) for (ggml_type t : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) test_sel(nb, t);
    printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
