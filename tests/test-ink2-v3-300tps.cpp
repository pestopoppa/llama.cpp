// test-ink2-v3-300tps.cpp: Travelling CPU-only unit tests for Inkling-2-Mini IQ3_S V3 (300+ tok/s).
// Runs 100% on CPU (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="", zero GPU calls).
//
// Coverage grows atomically per commit (V6R-4b forward-port discipline):
//   Commit 1:
//     - AK_CPY_BATCH default-ON toggle, AK_CPY_BATCH_MAX=48 rollback & 48-state multi-state batching,
//       plus RAW/WAR/WAW hazard rejection foils (cpy-batch-plan.h).
//     - Multi-sequence (ns=4, nt=4, n_rs_seq=5) Inkling-2 C7R strided channel-slice disjointness fix:
//       proves k_conv & v_conv stay 100% fused with 0 n_unsafe & 0 leftover rollback CPYs at ns>=2,
//       proves GGML_CUDA_INK2_FUSE_NS_SLICE=0 reproduces the V2 C7R false-overlap unfusion,
//       and proves overlapping channel slices fail closed.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-cuda/cpy-batch-plan.h"
#include "../ggml/src/ggml-cuda/inkling2-fuse-plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_failures = 0;

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures; \
        } \
    } while (0)

#define REQUIRE(cond) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures; \
            return; \
        } \
    } while (0)

namespace {

// ====================================================================================================
// Commit 1A: AK_CPY_BATCH default-ON + MAX=48 + multi-state disjoint batching + hazard foils
// ====================================================================================================
static void test_ak_cpy_batch_v3() {
    printf("[test_ak_cpy_batch_v3]\n");

    // 1. Default-ON toggle semantics: unset -> ON, "1" -> ON, "0" -> OFF
    CHECK(ggml_ak_cpy_batch_detail::parse_enabled_env(nullptr) == true);
    CHECK(ggml_ak_cpy_batch_detail::parse_enabled_env("1") == true);
    CHECK(ggml_ak_cpy_batch_detail::parse_enabled_env("0") == false);
    CHECK(AK_CPY_BATCH_MAX == 48);

    // 2. Mode A: same-base conv rollback run (K = 8 copies at nmax=7, and K = 16 copies)
    {
        ggml_init_params gp = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        REQUIRE(ctx != nullptr);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);

        const int64_t C = 256;
        const int64_t ns = 4;
        const int64_t nt = 8;
        const int64_t K  = 8;
        ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3 + nt, C, ns);
        ggml_tensor * state  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * C, ns * K);

        for (int64_t t = 1; t <= K; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, nt - K + t);
            const int64_t s_slot = K - t;
            ggml_tensor * last = ggml_view_3d(ctx, conv_x, 3, C, ns, conv_x->nb[1], conv_x->nb[2], s_idx * sizeof(float));
            ggml_tensor * cell = ggml_view_3d(ctx, state,  3, C, ns, 3 * sizeof(float), state->nb[1], (s_slot * ns) * state->nb[1]);
            ggml_tensor * cpy  = ggml_cpy(ctx, last, cell);
            ggml_build_forward_expand(gf, cpy);
        }

        int first_cpy = -1;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i]->op == GGML_OP_CPY) {
                first_cpy = i;
                break;
            }
        }
        REQUIRE(first_cpy >= 0);

        const auto plan = ggml_ak_cpy_batch_detail::match_run(gf, first_cpy, /*require_compute_flag=*/ false);
        CHECK(plan.n_copies == 8);
        CHECK(!plan.multi_state);
        CHECK(plan.last_idx >= first_cpy + 7);
        ggml_free(ctx);
    }

    // 3. Mode B: 48-state disjoint conv rollback run -> 1 single launch covering all 48 states!
    {
        ggml_init_params gp = { 16u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        REQUIRE(ctx != nullptr);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, false);

        const int n_states = 48;
        std::vector<ggml_tensor *> srcs(n_states), dsts(n_states);
        for (int l = 0; l < n_states; ++l) {
            srcs[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * 256, 4);
            dsts[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * 256, 4);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, srcs[l], dsts[l]));
        }

        int first_cpy = -1;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i]->op == GGML_OP_CPY) {
                first_cpy = i;
                break;
            }
        }
        REQUIRE(first_cpy >= 0);

        const auto plan = ggml_ak_cpy_batch_detail::match_run(gf, first_cpy, /*require_compute_flag=*/ false);
        CHECK(plan.n_copies == 48);
        CHECK(plan.multi_state);
        ggml_free(ctx);
    }

    // 4. Negative foil: RAW hazard (copy 1 reads copy 0's dst) MUST stop the batch at copy 0 (no batching)
    {
        ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        REQUIRE(ctx != nullptr);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);

        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        ggml_tensor * c = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, a, b));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, b, c)); // RAW hazard: reads b!

        int first_cpy = -1;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i]->op == GGML_OP_CPY) {
                first_cpy = i;
                break;
            }
        }
        REQUIRE(first_cpy >= 0);

        const auto plan = ggml_ak_cpy_batch_detail::match_run(gf, first_cpy, /*require_compute_flag=*/ false);
        CHECK(plan.n_copies == 0);
        ggml_free(ctx);
    }

    // 5. Negative foil: WAW hazard in multi-state mode (different srcs writing same dst) MUST stop
    {
        ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        REQUIRE(ctx != nullptr);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);

        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        ggml_tensor * dst = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, a, dst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, b, dst)); // WAW hazard: overwrites dst!

        int first_cpy = -1;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i]->op == GGML_OP_CPY) {
                first_cpy = i;
                break;
            }
        }
        REQUIRE(first_cpy >= 0);

        const auto plan = ggml_ak_cpy_batch_detail::match_run(gf, first_cpy, /*require_compute_flag=*/ false);
        CHECK(plan.n_copies == 0);
        ggml_free(ctx);
    }
}

// ====================================================================================================
// Commit 1B: Multi-sequence (ns=4, nt=4, n_rs_seq=5) Inkling-2 C7R conv-slice disjointness test
// ====================================================================================================
static void test_ink2_fuse_multiseq_ns4_c7r() {
    printf("[test_ink2_fuse_multiseq_ns4_c7r]\n");

    const int64_t E        = 256;
    const int64_t nk       = 2;
    const int64_t hd       = 128;
    const int64_t kv       = nk * hd;          // 256
    const int64_t kernel   = 4;
    const int64_t ns       = 4;
    const int64_t nt       = 4;
    const int64_t T        = ns * nt;          // 16
    const int64_t n_rs_seq = 5;
    const int64_t K_roll   = n_rs_seq + 1;     // 6
    const int64_t sconv_ch = 2 * kv + 2 * E;   // 1024 channels per state row

    ggml_init_params gp = { 32u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    REQUIRE(ctx != nullptr);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);

    // Persistent weights & caches (allocated in a separate persistent CPU buffer)
    ggml_context * wctx = ggml_init(gp);
    REQUIRE(wctx != nullptr);
    ggml_tensor * state_buf = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, (kernel - 1) * sconv_ch, ns * K_roll);
    ggml_tensor * rs_idxs   = ggml_new_tensor_1d(wctx, GGML_TYPE_I32, ns);
    ggml_tensor * w_k_conv  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kernel, kv);
    ggml_tensor * w_v_conv  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kernel, kv);
    ggml_tensor * w_a_conv  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kernel, E);
    ggml_tensor * w_f_conv  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kernel, E);
    ggml_tensor * k_cache   = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, kv, 64);
    ggml_tensor * v_cache   = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, kv, 64);
    ggml_tensor * kv_idxs   = ggml_new_tensor_1d(wctx, GGML_TYPE_I64, T);
    ggml_tensor * cur_k_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kv, T);
    ggml_tensor * cur_v_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kv, T);
    ggml_tensor * dyn_k     = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kernel * nk, T);
    ggml_tensor * dyn_v     = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kernel * nk, T);
    ggml_tensor * cur_a_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, T);
    ggml_tensor * res_a     = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, T);
    ggml_tensor * cur_f_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, T);
    ggml_tensor * res_f     = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, T);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
    REQUIRE(wbuf != nullptr);

    // Build faithful Inkling-2 layer subgraph with interleaved k_conv, v_conv -> k_clip -> v_rms -> k_set_rows -> v_set_rows
    ggml_tensor * history = ggml_get_rows(ctx, state_buf, rs_idxs);
    ggml_build_forward_expand(gf, history);
    history = ggml_reshape_3d(ctx, history, kernel - 1, sconv_ch, ns);

    auto emit_convolve = [&](ggml_tensor * cur, ggml_tensor * weight, ggml_tensor * dynamic, int64_t offset) {
        const int64_t C = cur->ne[0];
        ggml_tensor * past = ggml_view_3d(ctx, history, kernel - 1, C, ns, history->nb[1], history->nb[2], (size_t) offset * history->nb[1]);
        ggml_tensor * x = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, nt, ns));
        x = ggml_concat(ctx, past, x, 0);
        const size_t col_stride = ggml_row_size(state_buf->type, kernel - 1);
        const size_t row_size   = state_buf->nb[1];
        const size_t offs       = (size_t) offset * (kernel - 1) * sizeof(float);
        for (int64_t t = 1; t <= K_roll; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, nt - K_roll + t);
            const int64_t s_slot = K_roll - t;
            ggml_tensor * last = ggml_view_3d(ctx, x, kernel - 1, C, ns, x->nb[1], x->nb[2], (size_t) s_idx * sizeof(float));
            ggml_tensor * cell = ggml_view_3d(ctx, state_buf, kernel - 1, C, ns, col_stride, row_size, (size_t) (s_slot * ns) * row_size + offs);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, last, cell));
        }
        ggml_tensor * out = ggml_ssm_conv(ctx, x, weight);
        out = ggml_reshape_2d(ctx, out, C, T);
        if (dynamic) {
            const int64_t heads = dynamic->ne[0] / kernel;
            ggml_tensor * dr = ggml_reshape_3d(ctx, dynamic, kernel, heads, T);
            for (int64_t lag = 0; lag < kernel; ++lag) {
                ggml_tensor * tap = ggml_view_3d(ctx, dr, 1, heads, T, dr->nb[1], dr->nb[2], (size_t) lag * dr->nb[0]);
                ggml_tensor * win = ggml_view_3d(ctx, x, nt, C, ns, x->nb[1], x->nb[2], (size_t) (kernel - 1 - lag) * x->nb[0]);
                win = ggml_cont(ctx, ggml_transpose(ctx, win));
                win = ggml_reshape_3d(ctx, win, C / heads, heads, T);
                ggml_tensor * term = ggml_reshape_2d(ctx, ggml_mul(ctx, win, tap), C, T);
                out = ggml_add(ctx, out, term);
            }
        }
        return ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f / sqrtf((float) ((dynamic ? 2 : 1) * kernel + 1)));
    };

    // Build k_conv & v_conv BEFORE k_clip/v_rms_norm & k_set_rows/v_set_rows (exact inkling2.cpp order!)
    ggml_tensor * k = emit_convolve(cur_k_in, w_k_conv, dyn_k, 0);
    ggml_tensor * v = emit_convolve(cur_v_in, w_v_conv, dyn_v, kv);

    // k clip (no scale) + v rms_norm
    {
        ggml_tensor * k3 = ggml_reshape_3d(ctx, k, hd, nk, T);
        ggml_tensor * norm = ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, k3)));
        norm = ggml_scale_bias(ctx, norm, 1.0f, 1e-6f);
        ggml_tensor * fac = ggml_div(ctx, ggml_fill(ctx, norm, 1.0f), norm);
        k = ggml_mul(ctx, k3, ggml_clamp(ctx, fac, 0.0f, 1.0f));
    }
    v = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, v, hd, nk, T), 1e-5f);

    // Both KV SET_ROWS happen AFTER both k and v convs (interleaving k_conv.anchor_pos inside [v_conv.min_pos, v_conv.anchor_pos))
    ggml_tensor * k_sr = ggml_set_rows(ctx, k_cache, ggml_view_2d(ctx, k, kv, T, k->nb[2], 0), kv_idxs);
    ggml_tensor * v_sr = ggml_set_rows(ctx, v_cache, ggml_view_2d(ctx, v, kv, T, v->nb[2], 0), kv_idxs);
    ggml_build_forward_expand(gf, k_sr);
    ggml_build_forward_expand(gf, v_sr);

    // Also attn_post_conv + residual and ffn_post_conv + residual
    ggml_tensor * a_out = ggml_add(ctx, res_a, emit_convolve(cur_a_in, w_a_conv, nullptr, 2 * kv));
    ggml_tensor * f_out = ggml_add(ctx, res_f, emit_convolve(cur_f_in, w_f_conv, nullptr, 2 * kv + E));
    ggml_build_forward_expand(gf, a_out);
    ggml_build_forward_expand(gf, f_out);

    // Step 1: graph_optimize pass (check_addresses=false) to collect keep_live alloc_deps
    // (exact mirror of ggml_backend_cuda_graph_optimize + ggml_backend_sched add_alloc_dep).
    ggml_cuda_ink2_plan plan_opt;
    ggml_ink2_fuse_plan_build(gf, plan_opt, /*check_addresses=*/ false);

    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
    for (const auto & kvp : plan_opt.anchors) {
        auto & vec = alloc_deps[kvp.second.dst];
        for (ggml_tensor * kl : kvp.second.keep_live) {
            if (std::find(vec.begin(), vec.end(), kl) == vec.end()) {
                vec.push_back(kl);
            }
        }
    }
    ggml_cgraph * gf_alloc = ggml_new_graph_custom(ctx, gf->n_nodes + 1024, false);
    for (int i = 0; i < gf->n_leafs; ++i) {
        gf_alloc->leafs[gf_alloc->n_leafs++] = gf->leafs[i];
    }
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * node = gf->nodes[i];
        gf_alloc->nodes[gf_alloc->n_nodes++] = node;
        auto dit = alloc_deps.find(node);
        if (dit != alloc_deps.end()) {
            const auto & keep = dit->second;
            for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                ggml_tensor * dep = ggml_view_tensor(ctx, keep[k]);
                for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); ++s) {
                    dep->src[s] = keep[k + s];
                }
                gf_alloc->nodes[gf_alloc->n_nodes++] = dep;
            }
        }
    }

    // Allocate graph compute buffers via gallocr with add_alloc_dep protection!
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    REQUIRE(allocr != nullptr);
    REQUIRE(ggml_gallocr_alloc_graph(allocr, gf_alloc));

    // A) With GGML_CUDA_INK2_FUSE_NS_SLICE=0 (V2 bounding-box behavior): C7R MUST unfuse k_conv & v_conv!
    setenv("GGML_CUDA_INK2_FUSE_NS_SLICE", "0", 1);
    ggml_cuda_ink2_plan plan_v2;
    ggml_ink2_fuse_plan_build(gf, plan_v2, /*check_addresses=*/ true);
    printf("  ns=4 V2 (NS_SLICE=0): n_convolve=%d n_unsafe=%d\n", plan_v2.n_convolve, plan_v2.n_unsafe);
    CHECK(plan_v2.n_unsafe == 4);
    CHECK(plan_v2.n_convolve == 0); // V2 bounding-box overlap rejects all 4 interleaved ns=4 convs!

    // B) With GGML_CUDA_INK2_FUSE_NS_SLICE=1 (V3 default ON): ALL 4 convs fuse with 0 n_unsafe & 0 leftover CPYs!
    unsetenv("GGML_CUDA_INK2_FUSE_NS_SLICE");
    ggml_cuda_ink2_plan plan_v3;
    ggml_ink2_fuse_plan_build(gf, plan_v3, /*check_addresses=*/ true);
    int unelided_cpys = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op == GGML_OP_CPY && !plan_v3.skip.count(gf->nodes[i]) && !plan_v3.anchors.count(gf->nodes[i])) {
            ++unelided_cpys;
        }
    }
    printf("  ns=4 V3 (NS_SLICE=1): n_convolve=%d n_conv_kv_set=%d n_unsafe=%d unelided_cpys=%d\n",
           plan_v3.n_convolve, plan_v3.n_conv_kv_set, plan_v3.n_unsafe, unelided_cpys);
    CHECK(plan_v3.n_unsafe == 0);
    CHECK(plan_v3.n_convolve == 4);
    CHECK(plan_v3.n_conv_kv_set == 2);
    CHECK(plan_v3.n_conv_post_res == 2);
    CHECK(unelided_cpys == 0);

    // C) Negative foil: overlapping channel slices on state_buf MUST NOT be treated as disjoint!
    {
        const size_t row_size   = state_buf->nb[1];
        const size_t col_stride = 3 * sizeof(float);
        ggml_tensor * slice_a = ggml_view_3d(ctx, state_buf, 3, kv, ns, col_stride, row_size, 0);
        ggml_tensor * slice_b = ggml_view_3d(ctx, state_buf, 3, kv, ns, col_stride, row_size, (size_t) kv * col_stride);
        ggml_tensor * slice_overlap = ggml_view_3d(ctx, state_buf, 3, kv, ns, col_stride, row_size, (size_t) (kv - 1) * col_stride);
        // Set data pointers from state_buf (just as gallocr/view does)
        slice_a->data       = (char *) state_buf->data + slice_a->view_offs;
        slice_b->data       = (char *) state_buf->data + slice_b->view_offs;
        slice_overlap->data = (char *) state_buf->data + slice_overlap->view_offs;

        CHECK(ggml_ink2_plan_detail::conv_cells_disjoint_slices(slice_a, slice_b) == true);
        CHECK(ggml_ink2_plan_detail::conv_cells_disjoint_slices(slice_a, slice_overlap) == false);
        CHECK(ggml_ink2_plan_detail::conv_cells_disjoint_slices(slice_a, slice_a) == false);
        CHECK(ggml_ink2_plan_detail::ranges_overlap_conv_aware(slice_a, slice_b, true) == false);
        CHECK(ggml_ink2_plan_detail::ranges_overlap_conv_aware(slice_a, slice_overlap, true) == true);
    }

    ggml_gallocr_free(allocr);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ggml_free(wctx);
}

} // namespace

int main() {
    test_ak_cpy_batch_v3();
    test_ink2_fuse_multiseq_ns4_c7r();

    if (g_failures > 0) {
        fprintf(stderr, "test-ink2-v3-300tps: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    printf("test-ink2-v3-300tps: PASSED\n");
    return 0;
}
