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

//   Commit 2:
//     - Batched multi-slot Inkling-2 DSpark process() (LLAMA_DSPARK_BATCH_SLOTS=1 unified, =2 peel, =0 serial):
//       proves 100% bit-exact greedy draft token parity across np=4 with unequal accepted lengths, rollbacks,
//       and non-contiguous active slots ({0, 2, 3}), plus verifies dspark_f_rnn decode count drops 4 -> 1!

#include "common.h"
#include "speculative.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-arch.h"
#include "llama-ext.h"
#include "llama-model-saver.h"

#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-cuda/cpy-batch-plan.h"
#include "../ggml/src/ggml-cuda/inkling2-fuse-plan.h"
#include "../ggml/src/ggml-cuda/mmid-compact-plan.h"
#include "../ggml/src/ggml-cuda/mmid-graph-cap.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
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

// ============================================================================
// Synthetic Inkling-2-Loop + Projected Inkling-2 DSpark CPU test harness
// ============================================================================

struct file_closer {
    void operator()(FILE * f) const {
        if (f != nullptr) {
            std::fclose(f);
        }
    }
};
using unique_file = std::unique_ptr<FILE, file_closer>;

static void silent_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR && text != nullptr) {
        fprintf(stderr, "%s", text);
    }
}

struct synth_ink2_cfg {
    uint32_t n_layer             = 6;    // 2 + 2*2 + 2 = 8 logical visits (fast CPU multi-slot testing!)
    uint32_t loop_start          = 2;
    uint32_t loop_end            = 4;
    uint32_t loop_count          = 2;
    uint32_t loop_gate_rank      = 8;
    uint32_t n_embd              = 64;
    uint32_t n_head              = 4;
    uint32_t n_head_kv           = 2;
    uint32_t n_relative          = 4;
    uint32_t n_relative_extent   = 16;
    uint32_t n_swa               = 16;
    uint32_t n_shortconv_l_cache = 4;
    uint32_t attn_res_block_size = 1;
    uint32_t n_expert            = 4;
    uint32_t n_expert_used       = 2;
    uint32_t n_ff_exp            = 32;
    uint32_t n_vocab_unpadded    = 64;
    uint32_t n_vocab_padded      = 66;
    uint32_t n_ctx_train         = 256;
};

struct synth_dspark_cfg {
    uint32_t n_layer            = 3;
    uint32_t n_embd             = 64;
    uint32_t n_ff               = 128;
    uint32_t n_head             = 4;
    uint32_t n_head_kv          = 2;
    uint32_t n_vocab            = 64;
    uint32_t rank               = 16;
    uint32_t n_swa              = 33;
    uint32_t block_size         = 8;
    uint32_t n_ctx_train        = 256;
    std::vector<int32_t> target_layers = { 1, 3, 5, 8 };
};

static bool write_synth_ink2(FILE * file, const synth_ink2_cfg & cfg) {
    gguf_context_ptr gctx_meta(gguf_init_empty());
    if (!gctx_meta) {
        return false;
    }
    const uint32_t hd = cfg.n_embd / cfg.n_head;
    const llm_arch arch = LLM_ARCH_INKLING2_LOOP;

    llama_model_saver ms(arch, gctx_meta.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(arch));
    ms.add_kv(LLM_KV_GENERAL_NAME,                 "synthetic-inkling2-v3-test");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               cfg.n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             cfg.n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  cfg.n_layer);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         cfg.n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      cfg.n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         hd);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       hd);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,    cfg.n_relative);
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,    cfg.n_relative_extent);
    ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,            1.0f);
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,      1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,    uint32_t(8192));
    ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,    0.1f);
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,          cfg.attn_res_block_size);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,            cfg.n_shortconv_l_cache);
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   cfg.n_vocab_padded);
    ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,          cfg.n_vocab_unpadded);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,         0.2f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA,  0.3f);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                 cfg.n_expert);
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,            cfg.n_expert_used);
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,   cfg.n_ff_exp);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,         8.0f);
    ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,      30.0f);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,     cfg.n_swa);
    ms.add_kv(LLM_KV_LOOP_START,                   cfg.loop_start);
    ms.add_kv(LLM_KV_LOOP_END,                     cfg.loop_end);
    ms.add_kv(LLM_KV_LOOP_COUNT,                   cfg.loop_count);
    ms.add_kv(LLM_KV_LOOP_GATE_RANK,               cfg.loop_gate_rank);
    ms.add_kv(LLM_KV_LOOP_VARYING,                 false);

    std::vector<uint8_t> swa_pattern(cfg.n_layer);
    for (uint32_t il = 0; il < cfg.n_layer; ++il) {
        swa_pattern[il] = (il % 2 == 0) ? 1 : 0;
    }
    gguf_set_arr_data(gctx_meta.get(), LLM_KV(arch)(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(),
            GGUF_TYPE_BOOL, swa_pattern.data(), swa_pattern.size());

    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "gpt2");
    ms.add_kv(LLM_KV_TOKENIZER_PRE,   "inkling2");
    std::vector<std::string> tokens(cfg.n_vocab_unpadded);
    for (uint32_t i = 0; i < cfg.n_vocab_unpadded; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
    ms.add_kv(LLM_KV_TOKENIZER_MERGES, std::vector<std::string>{"tok_0 tok_1"});

    ggml_init_params gparams = { 48u * 1024u * 1024u, nullptr, false };
    ggml_context_ptr gctx(ggml_init(gparams));
    if (!gctx) {
        return false;
    }

    std::mt19937 rng(20261201);
    std::uniform_real_distribution<float> dist(-0.09f, 0.09f);

    auto add_tensor_nd = [&](const std::string & name, const std::vector<int64_t> & ne) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1)      t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, ne[0]);
        else if (ne.size() == 2) t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, ne[0], ne[1]);
        else                     t = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());

        const bool is_norm = name.find("norm") != std::string::npos || name.find("_clip.") != std::string::npos;
        const bool is_conv = name.find("_conv.weight") != std::string::npos;
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = is_norm ? 1.0f : (is_conv ? (0.25f + dist(rng)) : dist(rng));
        }
        gguf_add_tensor(gctx_meta.get(), t);
    };

    const LLM_TN tn(arch);
    const int64_t n_embd   = cfg.n_embd;
    const int64_t nh       = cfg.n_head;
    const int64_t nk       = cfg.n_head_kv;
    const int64_t n_hd     = hd;
    const int64_t nr       = cfg.n_relative;
    const int64_t kernel   = cfg.n_shortconv_l_cache;
    const int64_t n_expert = cfg.n_expert;
    const int64_t n_ff_exp = cfg.n_ff_exp;

    add_tensor_nd(tn(LLM_TENSOR_TOKEN_EMBD,       "weight").str(),    {n_embd, (int64_t) cfg.n_vocab_padded});
    add_tensor_nd(tn(LLM_TENSOR_TOKEN_EMBD_NORM,  "weight", 0).str(), {n_embd});
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT,           "weight").str(),    {n_embd, (int64_t) cfg.n_vocab_padded});
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT_NORM,      "weight").str(),    {n_embd});
    add_tensor_nd(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight").str(),    {n_embd});

    for (uint32_t i = 0; i < cfg.n_layer; ++i) {
        const bool swa = swa_pattern[i] != 0;
        const int64_t extent = swa ? cfg.n_swa : cfg.n_relative_extent;
        const int il = (int) i;

        add_tensor_nd(tn(LLM_TENSOR_ATTN_Q,         "weight", il).str(), {n_embd, nh*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_K,         "weight", il).str(), {n_embd, nk*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_V,         "weight", il).str(), {n_embd, nk*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_OUT,       "weight", il).str(), {nh*n_hd, n_embd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_GATE,      "weight", il).str(), {n_embd, nh*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_REL,       "weight", il).str(), {n_embd, nh*nr});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_REL_BIAS,  "weight", il).str(), {nr, extent});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", il).str(), {n_hd, nh});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_REL_CLIP,  "weight", il).str(), {nr, nh});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", il).str(), {n_embd, nh});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", il).str(), {kernel, nk*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", il).str(), {kernel, nk*n_hd});
        add_tensor_nd(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", il).str(), {kernel, n_embd});
        add_tensor_nd(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", il).str(), {kernel, n_embd});

        if (swa) {
            add_tensor_nd(tn(LLM_TENSOR_ATTN_NORM, "weight", il).str(), {n_embd});
        } else {
            add_tensor_nd(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", il).str(), {n_embd});
            add_tensor_nd(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", il).str(), {n_embd});
            add_tensor_nd(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", il).str(), {n_embd});
            add_tensor_nd(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", il).str(), {n_embd, kernel*nk});
            add_tensor_nd(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", il).str(), {n_embd, kernel*nk});
        }

        if (i > 0) {
            add_tensor_nd(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", il).str(), {n_embd, swa ? 1 : 3});
        }
        add_tensor_nd(tn(LLM_TENSOR_FFN_RES_QUERY,    "weight", il).str(), {n_embd});
        add_tensor_nd(tn(LLM_TENSOR_FFN_NORM,         "weight", il).str(), {n_embd});
        add_tensor_nd(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", il).str(), {n_embd, n_expert});
        add_tensor_nd(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   il).str(), {n_expert});
        add_tensor_nd(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", il).str(), {n_embd, 2*n_ff_exp, n_expert});
        add_tensor_nd(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", il).str(), {n_ff_exp, n_embd, n_expert});

        if (i >= cfg.loop_start && i < cfg.loop_end && cfg.loop_gate_rank > 0) {
            const int64_t rank = cfg.loop_gate_rank;
            add_tensor_nd(tn(LLM_TENSOR_LOOP_MSG_QUERY,       "weight", il).str(), {n_embd, 4});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_Q_CTRL_DOWN,     "weight", il).str(), {2*n_embd, rank});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_Q_CTRL_GAIN,     "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_Q_CTRL_FORGET,   "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_K_CTRL_DOWN,     "weight", il).str(), {2*n_embd, rank});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_K_CTRL_GAIN,     "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_K_CTRL_FORGET,   "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_V_CTRL_DOWN,     "weight", il).str(), {2*n_embd, rank});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_V_CTRL_GAIN,     "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_V_CTRL_FORGET,   "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_FFN_CTRL_DOWN,   "weight", il).str(), {2*n_embd, rank});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_FFN_CTRL_GAIN,   "weight", il).str(), {rank, n_embd});
            add_tensor_nd(tn(LLM_TENSOR_LOOP_FFN_CTRL_FORGET, "weight", il).str(), {rank, n_embd});
        }
    }

    if (!gguf_write_to_file_ptr(gctx_meta.get(), file, false)) {
        return false;
    }
    std::fflush(file);
    std::rewind(file);
    return true;
}

static bool write_synth_dspark(FILE * file, const synth_dspark_cfg & cfg) {
    gguf_context_ptr gctx_meta(gguf_init_empty());
    if (!gctx_meta) {
        return false;
    }
    const uint32_t hd = cfg.n_embd / cfg.n_head;
    const llm_arch arch = LLM_ARCH_DFLASH;
    const LLM_KV kv(arch);

    llama_model_saver ms(arch, gctx_meta.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(arch));
    ms.add_kv(LLM_KV_GENERAL_NAME,                  "synthetic-dspark-v3-test");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                cfg.n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              cfg.n_embd);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           cfg.n_ff);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                   cfg.n_layer);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          cfg.n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       cfg.n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,          hd);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,        hd);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,          hd);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                1000000.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,      cfg.n_swa);
    ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,       30.0f);
    ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,             cfg.block_size);
    ms.add_kv(LLM_KV_DFLASH_SAMPLE_FROM_ANCHOR,     false);
    ms.add_kv(LLM_KV_DFLASH_HAS_CONFIDENCE_HEAD,    false);
    ms.add_kv(LLM_KV_DFLASH_HAS_MARKOV_CONTEXT,     true);
    ms.add_kv(LLM_KV_TOKENIZER_MASK_ID,             uint32_t(0));

    std::vector<uint8_t> swa_pattern = { 1, 0, 1 };
    swa_pattern.resize(cfg.n_layer, 0);
    gguf_set_arr_data(gctx_meta.get(), kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(),
            GGUF_TYPE_BOOL, swa_pattern.data(), swa_pattern.size());
    gguf_set_arr_data(gctx_meta.get(), kv(LLM_KV_TARGET_LAYERS).c_str(),
            GGUF_TYPE_INT32, cfg.target_layers.data(), cfg.target_layers.size());

    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "gpt2");
    ms.add_kv(LLM_KV_TOKENIZER_PRE,   "inkling2");
    std::vector<std::string> tokens(cfg.n_vocab);
    for (uint32_t i = 0; i < cfg.n_vocab; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
    ms.add_kv(LLM_KV_TOKENIZER_MERGES, std::vector<std::string>{"tok_0 tok_1"});

    ggml_init_params gparams = { 32u * 1024u * 1024u, nullptr, false };
    ggml_context_ptr gctx(ggml_init(gparams));
    if (!gctx) {
        return false;
    }

    std::mt19937 rng(67890);
    std::uniform_real_distribution<float> dist(-0.09f, 0.09f);

    auto add_f32 = [&](const std::string & name, const std::vector<int64_t> & ne, bool is_mix = false) {
        ggml_tensor * t = ne.size() == 1
            ? ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, ne[0])
            : ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());
        const bool is_norm = name.find("norm") != std::string::npos;
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = is_mix ? (1.0f / (float) n) : (is_norm ? 1.0f : dist(rng));
        }
        gguf_add_tensor(gctx_meta.get(), t);
    };

    const LLM_TN tn(arch);
    const int64_t d       = cfg.n_embd;
    const int64_t r       = cfg.rank;
    const int64_t v       = cfg.n_vocab;
    const int64_t ntarget = (int64_t) cfg.target_layers.size();

    {
        const int64_t n_slots = (int64_t) cfg.block_size - 1;
        ggml_tensor * t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_Q8_0, d, n_slots);
        ggml_set_name(t, tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight").str().c_str());
        std::vector<float> tmp((size_t) (d * n_slots));
        for (auto & x : tmp) x = dist(rng);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), t->data, 0, n_slots, d, nullptr);
        gguf_add_tensor(gctx_meta.get(), t);
    }

    add_f32(tn(LLM_TENSOR_TOKEN_EMBD_NORM,        "weight", 0).str(), {d});
    add_f32(tn(LLM_TENSOR_OUTPUT_NORM,            "weight").str(),    {d});
    add_f32(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_MIX,  "weight").str(),    {ntarget}, true);
    add_f32(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_NORM, "weight").str(),    {d});
    add_f32(tn(LLM_TENSOR_DSPARK_MARKOV_W1,       "weight").str(),    {r, v});
    add_f32(tn(LLM_TENSOR_DSPARK_MARKOV_W2,       "weight").str(),    {r, v});
    add_f32(tn(LLM_TENSOR_DSPARK_MARKOV_W2,       "bias").str(),      {v});
    add_f32(tn(LLM_TENSOR_DSPARK_JOINT_PROJ,      "weight").str(),    {2 * r + 2 * d, 3 * r});
    add_f32(tn(LLM_TENSOR_DSPARK_JOINT_PROJ,      "bias").str(),      {3 * r});

    const int64_t q_dim  = (int64_t) hd * cfg.n_head;
    const int64_t kv_dim = (int64_t) hd * cfg.n_head_kv;
    for (uint32_t i = 0; i < cfg.n_layer; ++i) {
        const int il = (int) i;
        add_f32(tn(LLM_TENSOR_ATTN_NORM,       "weight", il).str(), {d});
        add_f32(tn(LLM_TENSOR_FFN_NORM,        "weight", il).str(), {d});
        add_f32(tn(LLM_TENSOR_DFLASH_CTX_MIX,  "weight", il).str(), {ntarget}, true);
        add_f32(tn(LLM_TENSOR_DFLASH_CTX_NORM, "weight", il).str(), {d});
        add_f32(tn(LLM_TENSOR_ATTN_Q,          "weight", il).str(), {d, q_dim});
        add_f32(tn(LLM_TENSOR_ATTN_K,          "weight", il).str(), {d, kv_dim});
        add_f32(tn(LLM_TENSOR_ATTN_V,          "weight", il).str(), {d, kv_dim});
        add_f32(tn(LLM_TENSOR_ATTN_OUT,        "weight", il).str(), {q_dim, d});
        add_f32(tn(LLM_TENSOR_ATTN_K_CTX,      "weight", il).str(), {d, kv_dim});
        add_f32(tn(LLM_TENSOR_ATTN_V_CTX,      "weight", il).str(), {d, kv_dim});
        add_f32(tn(LLM_TENSOR_ATTN_Q_NORM,     "weight", il).str(), {hd});
        add_f32(tn(LLM_TENSOR_ATTN_K_NORM,     "weight", il).str(), {hd});
        add_f32(tn(LLM_TENSOR_ATTN_K_CTX_NORM, "weight", il).str(), {hd});
        add_f32(tn(LLM_TENSOR_FFN_GATE,        "weight", il).str(), {d, (int64_t) cfg.n_ff});
        add_f32(tn(LLM_TENSOR_FFN_UP,          "weight", il).str(), {d, (int64_t) cfg.n_ff});
        add_f32(tn(LLM_TENSOR_FFN_DOWN,        "weight", il).str(), {(int64_t) cfg.n_ff, d});
    }

    if (!gguf_write_to_file_ptr(gctx_meta.get(), file, false)) {
        return false;
    }
    std::fflush(file);
    std::rewind(file);
    return true;
}

static llama_model_ptr load_cpu_model_ptr(FILE * f) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };
    llama_model_params mparams = llama_model_default_params();
    mparams.use_mmap = false;
    mparams.devices  = devs;
    return llama_model_ptr(llama_model_load_from_file_ptr(f, mparams));
}

struct dspark_cb_stats {
    int     n_f_rnn_evals   = 0;
    int     n_result_output = 0;
    int     n_result_argmax = 0;
    int64_t lm_head_rows    = -1;
    int64_t argmax_len      = -1;
};

static bool dspark_cb_eval(ggml_tensor * t, bool ask, void * ud) {
    if (!ask && t != nullptr && ud != nullptr) {
        auto * st = static_cast<dspark_cb_stats *>(ud);
        const char * name = ggml_get_name(t);
        if (name != nullptr) {
            if (std::strcmp(name, "dspark_f_rnn") == 0) {
                st->n_f_rnn_evals++;
            } else if (std::strcmp(name, "result_output") == 0) {
                st->n_result_output++;
            } else if (std::strcmp(name, "result_argmax") == 0) {
                st->n_result_argmax++;
                st->argmax_len = t->ne[0];
            } else if (std::strcmp(name, "dspark_lm_head_inp") == 0) {
                st->lm_head_rows = t->ne[1];
            }
        }
    }
    return true;
}

static void test_dspark_batched_multislot_parity(llama_model * m_tgt, llama_model * m_dft) {
    printf("[test_dspark_batched_multislot_parity]\n");
    const uint32_t np = 4;
    const int32_t  n_draft_max = 5;

    struct run_out {
        std::vector<std::vector<llama_tokens>> drafts_by_round; // [round][seq]
        int n_f_rnn_r0 = 0;
        int n_f_rnn_r1 = 0;
        int n_f_rnn_r2 = 0;
    };

    auto run_scenario = [&](int batch_mode, bool dft_kv_unified) -> run_out {
        run_out out;
        if (batch_mode < 0) {
            unsetenv("LLAMA_DSPARK_BATCH_SLOTS");
        } else {
            char mode_buf[8];
            snprintf(mode_buf, sizeof(mode_buf), "%d", batch_mode);
            setenv("LLAMA_DSPARK_BATCH_SLOTS", mode_buf, 1);
        }

        dspark_cb_stats cb_st;

        llama_context_params cp_tgt = llama_context_default_params();
        cp_tgt.n_ctx         = 512;
        cp_tgt.n_batch       = 256;
        cp_tgt.n_ubatch      = 256;
        cp_tgt.n_seq_max     = np;
        cp_tgt.n_outputs_max = 256;
        cp_tgt.n_rs_seq      = 7;
        cp_tgt.n_threads     = 2;
        cp_tgt.n_threads_batch = 2;
        cp_tgt.kv_unified    = true;
        llama_context_ptr ctx_tgt(llama_init_from_model(m_tgt, cp_tgt));
        if (!ctx_tgt) {
            CHECK(false && "ctx_tgt init failed");
            return out;
        }

        llama_context_params cp_dft = llama_context_default_params();
        cp_dft.n_ctx             = 512;
        cp_dft.n_batch           = 256;
        cp_dft.n_ubatch          = 256;
        cp_dft.n_seq_max         = np;
        cp_dft.n_outputs_max     = 256;
        cp_dft.n_rs_seq          = 0;
        cp_dft.n_threads         = 2;
        cp_dft.n_threads_batch   = 2;
        cp_dft.kv_unified        = dft_kv_unified;
        cp_dft.ctx_other         = ctx_tgt.get();
        cp_dft.cb_eval           = dspark_cb_eval;
        cp_dft.cb_eval_user_data = &cb_st;
        llama_context_ptr ctx_dft(llama_init_from_model(m_dft, cp_dft));
        if (!ctx_dft) {
            CHECK(false && "ctx_dft init failed");
            return out;
        }

        common_params_speculative sparams;
        sparams.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        sparams.draft.ctx_tgt = ctx_tgt.get();
        sparams.draft.ctx_dft = ctx_dft.get();
        sparams.draft.n_max   = n_draft_max;
        sparams.draft.n_min   = 1;
        sparams.draft.p_min   = 0.0f;

        common_speculative * spec = common_speculative_init(sparams, np);
        if (!spec) {
            CHECK(false && "common_speculative_init failed");
            return out;
        }

        // Round 0: prefill 4 slots with DIFFERENT prompt lengths [4, 6, 3, 5]!
        const std::vector<llama_tokens> prompts = {
            { 3, 11, 27, 42 },
            { 5, 19, 31, 7, 53, 14 },
            { 9, 22, 48 },
            { 2, 17, 33, 61, 8 },
        };
        std::vector<llama_pos>   n_past(np, 0);
        std::vector<llama_token> last_tok(np, 1);

        {
            llama_batch b = llama_batch_init(64, 0, 1);
            for (uint32_t s = 0; s < np; ++s) {
                for (size_t i = 0; i < prompts[s].size(); ++i) {
                    common_batch_add(b, prompts[s][i], (llama_pos) i, { (llama_seq_id) s }, i + 1 == prompts[s].size());
                }
                n_past[s]   = (llama_pos) prompts[s].size();
                last_tok[s] = prompts[s].back();
            }
            CHECK(llama_decode(ctx_tgt.get(), b) == 0);
            cb_st.n_f_rnn_evals = 0;
            CHECK(common_speculative_process(spec, b));
            out.n_f_rnn_r0 = cb_st.n_f_rnn_evals;
            llama_batch_free(b);
        }

        auto do_draft = [&](const std::vector<bool> & active) {
            std::vector<llama_tokens> results(np);
            for (uint32_t s = 0; s < np; ++s) {
                auto & dp   = common_speculative_get_draft_params(spec, (llama_seq_id) s);
                dp.drafting = active[s];
                dp.id_last  = last_tok[s];
                dp.n_past   = n_past[s];
                dp.n_max    = n_draft_max;
                dp.result   = &results[s];
            }
            common_speculative_draft(spec);
            out.drafts_by_round.push_back(results);
            return results;
        };

        auto d0 = do_draft({ true, true, true, true });

        // Round 1: verify all 4 slots with UNEVEN accepted lengths [3, 1, 5, 2] + partial rollback!
        const int32_t keep_r1[4] = { 3, 1, 5, 2 };
        {
            llama_batch b = llama_batch_init(64, 0, 1);
            for (uint32_t s = 0; s < np; ++s) {
                // Anchor + all drafted tokens fed to target, then roll back unaccepted suffix
                const int32_t k = keep_r1[s];
                for (int32_t i = 0; i < k; ++i) {
                    const llama_token tok = (i < (int32_t) d0[s].size()) ? d0[s][i] : (llama_token) (10 + s + i);
                    common_batch_add(b, tok, n_past[s] + i, { (llama_seq_id) s }, i + 1 == k);
                    last_tok[s] = tok;
                }
                n_past[s] += k;
            }
            CHECK(llama_decode(ctx_tgt.get(), b) == 0);
            cb_st.n_f_rnn_evals = 0;
            CHECK(common_speculative_process(spec, b));
            out.n_f_rnn_r1 = cb_st.n_f_rnn_evals;
            llama_batch_free(b);
        }

        // Simulate rollback of 1 token on seq 0 & seq 2 (still covered by f_rnn ring!)
        llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, n_past[0] - 1, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, n_past[0] - 1, -1);
        n_past[0] -= 1;
        llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 2, n_past[2] - 2, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 2, n_past[2] - 2, -1);
        n_past[2] -= 2;

        auto d1 = do_draft({ true, true, true, true });

        // Round 2: non-contiguous surviving slots {0, 2, 3} (slot 1 idle/finished!) with equal counts [2, 0, 2, 2]
        {
            llama_batch b = llama_batch_init(64, 0, 1);
            const uint32_t active_s[3] = { 0, 2, 3 };
            for (uint32_t idx = 0; idx < 3; ++idx) {
                const uint32_t s = active_s[idx];
                for (int32_t i = 0; i < 2; ++i) {
                    const llama_token tok = (i < (int32_t) d1[s].size()) ? d1[s][i] : (llama_token) (20 + s + i);
                    common_batch_add(b, tok, n_past[s] + i, { (llama_seq_id) s }, i == 1);
                    last_tok[s] = tok;
                }
                n_past[s] += 2;
            }
            CHECK(llama_decode(ctx_tgt.get(), b) == 0);
            cb_st.n_f_rnn_evals = 0;
            CHECK(common_speculative_process(spec, b));
            out.n_f_rnn_r2 = cb_st.n_f_rnn_evals;
            llama_batch_free(b);
        }

        do_draft({ true, false, true, true });

        common_speculative_free(spec);
        unsetenv("LLAMA_DSPARK_BATCH_SLOTS");
        return out;
    };

    const run_out ref_default  = run_scenario(-1, /*dft_kv_unified=*/ true);
    const run_out ref_serial_u = run_scenario(0,  /*dft_kv_unified=*/ true);
    const run_out v3_uni       = run_scenario(1,  /*dft_kv_unified=*/ true);
    const run_out ref_serial_s = run_scenario(0,  /*dft_kv_unified=*/ false);
    const run_out v3_peel      = run_scenario(2,  /*dft_kv_unified=*/ false);

    printf("  default(unset) f_rnn evals: r0=%d r1=%d r2=%d | serial(u=1): r0=%d r1=%d r2=%d | v3_uni(u=1): r0=%d r1=%d r2=%d\n",
           ref_default.n_f_rnn_r0,  ref_default.n_f_rnn_r1,  ref_default.n_f_rnn_r2,
           ref_serial_u.n_f_rnn_r0, ref_serial_u.n_f_rnn_r1, ref_serial_u.n_f_rnn_r2,
           v3_uni.n_f_rnn_r0,       v3_uni.n_f_rnn_r1,       v3_uni.n_f_rnn_r2);
    printf("  serial(u=0) f_rnn evals: r0=%d r1=%d r2=%d | v3_peel(u=0): r0=%d r1=%d r2=%d\n",
           ref_serial_s.n_f_rnn_r0, ref_serial_s.n_f_rnn_r1, ref_serial_s.n_f_rnn_r2,
           v3_peel.n_f_rnn_r0,      v3_peel.n_f_rnn_r1,      v3_peel.n_f_rnn_r2);

    // INK2-DSPARK-BATCH-DEFAULT-OFF: unset LLAMA_DSPARK_BATCH_SLOTS MUST default to serial (mode 0)
    CHECK(ref_default.n_f_rnn_r0 == 4);
    CHECK(ref_default.n_f_rnn_r1 == 4);
    CHECK(ref_default.n_f_rnn_r2 == 3);
    // Verify decode-count collapse when explicitly opted in: serial does 4,4,3 while v3_uni does 1,1,1!
    CHECK(ref_serial_u.n_f_rnn_r0 == 4);
    CHECK(ref_serial_u.n_f_rnn_r1 == 4);
    CHECK(ref_serial_u.n_f_rnn_r2 == 3);
    CHECK(v3_uni.n_f_rnn_r0 == 1);
    CHECK(v3_uni.n_f_rnn_r1 == 1);
    CHECK(v3_uni.n_f_rnn_r2 == 1);
    // Non-unified mode=2 uses split_seq inside ONE llama_decode + ONE synchronize: never more ubatches than serial!
    CHECK(v3_peel.n_f_rnn_r0 == 4);
    CHECK(v3_peel.n_f_rnn_r1 == 4);
    CHECK(v3_peel.n_f_rnn_r2 == 3);

    // Verify 100% BIT-EXACT draft token parity across EVERY round and EVERY slot!
    REQUIRE(ref_default.drafts_by_round.size() == 3);
    REQUIRE(ref_serial_u.drafts_by_round.size() == 3);
    REQUIRE(v3_uni.drafts_by_round.size() == 3);
    REQUIRE(ref_serial_s.drafts_by_round.size() == 3);
    REQUIRE(v3_peel.drafts_by_round.size() == 3);
    for (size_t r = 0; r < 3; ++r) {
        for (uint32_t s = 0; s < np; ++s) {
            CHECK(ref_default.drafts_by_round[r][s] == ref_serial_u.drafts_by_round[r][s]);
            CHECK(v3_uni.drafts_by_round[r][s]  == ref_serial_u.drafts_by_round[r][s]);
            CHECK(v3_peel.drafts_by_round[r][s] == ref_serial_s.drafts_by_round[r][s]);
            CHECK(v3_uni.drafts_by_round[r][s]  == ref_serial_s.drafts_by_round[r][s]);
            if (r < 2 || s != 1) {
                CHECK((int32_t) v3_uni.drafts_by_round[r][s].size() == n_draft_max);
            }
        }
    }
}

static void test_dspark_targeted_lm_head_and_dev_argmax(llama_model * m_tgt, llama_model * m_dft) {
    printf("[test_dspark_targeted_lm_head_and_dev_argmax]\n");

    struct draft_probe {
        std::vector<llama_tokens> drafts;
        int     n_result_output = 0;
        int     n_result_argmax = 0;
        int64_t lm_head_rows    = -1;
        int64_t argmax_len      = -1;
    };

    auto run_case = [&](uint32_t np, const std::vector<int32_t> & per_slot_nmax, int dev_argmax_flag) -> draft_probe {
        draft_probe out;
        out.drafts.resize(np);

        setenv("LLAMA_DSPARK_DEV_ARGMAX", dev_argmax_flag ? "1" : "0", 1);
        setenv("LLAMA_DSPARK_BATCH_SLOTS", "1", 1);

        dspark_cb_stats cb_st;

        llama_context_params cp_tgt = llama_context_default_params();
        cp_tgt.n_ctx           = 512;
        cp_tgt.n_batch         = 256;
        cp_tgt.n_ubatch        = 256;
        cp_tgt.n_seq_max       = np;
        cp_tgt.n_outputs_max   = 256;
        cp_tgt.n_rs_seq        = 7;
        cp_tgt.n_threads       = 2;
        cp_tgt.n_threads_batch = 2;
        cp_tgt.kv_unified      = true;
        llama_context_ptr ctx_tgt(llama_init_from_model(m_tgt, cp_tgt));
        if (!ctx_tgt) {
            CHECK(false && "ctx_tgt init failed");
            return out;
        }

        llama_context_params cp_dft = llama_context_default_params();
        cp_dft.n_ctx             = 512;
        cp_dft.n_batch           = 256;
        cp_dft.n_ubatch          = 256;
        cp_dft.n_seq_max         = np;
        cp_dft.n_outputs_max     = 256;
        cp_dft.n_rs_seq          = 0;
        cp_dft.n_threads         = 2;
        cp_dft.n_threads_batch   = 2;
        cp_dft.kv_unified        = true;
        cp_dft.ctx_other         = ctx_tgt.get();
        cp_dft.cb_eval           = dspark_cb_eval;
        cp_dft.cb_eval_user_data = &cb_st;
        llama_context_ptr ctx_dft(llama_init_from_model(m_dft, cp_dft));
        if (!ctx_dft) {
            CHECK(false && "ctx_dft init failed");
            return out;
        }

        common_params_speculative sparams;
        sparams.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        sparams.draft.ctx_tgt = ctx_tgt.get();
        sparams.draft.ctx_dft = ctx_dft.get();
        sparams.draft.n_max   = 7;
        sparams.draft.n_min   = 1;
        sparams.draft.p_min   = 0.0f;

        common_speculative * spec = common_speculative_init(sparams, np);
        if (!spec) {
            CHECK(false && "common_speculative_init failed");
            return out;
        }

        const std::vector<llama_tokens> prompts = {
            { 4, 15, 29, 44, 11 },
            { 6, 21, 37, 9 },
            { 12, 33, 51, 18, 2, 40 },
            { 7, 19, 25, 58, 31 },
        };
        std::vector<llama_pos>   n_past(np, 0);
        std::vector<llama_token> last_tok(np, 1);

        {
            llama_batch b = llama_batch_init(64, 0, 1);
            for (uint32_t s = 0; s < np; ++s) {
                for (size_t i = 0; i < prompts[s].size(); ++i) {
                    common_batch_add(b, prompts[s][i], (llama_pos) i, { (llama_seq_id) s }, i + 1 == prompts[s].size());
                }
                n_past[s]   = (llama_pos) prompts[s].size();
                last_tok[s] = prompts[s].back();
            }
            CHECK(llama_decode(ctx_tgt.get(), b) == 0);
            CHECK(common_speculative_process(spec, b));
            llama_batch_free(b);
        }

        // Reset probe right before draft_inkling2_dspark()
        cb_st = dspark_cb_stats{};
        for (uint32_t s = 0; s < np; ++s) {
            auto & dp   = common_speculative_get_draft_params(spec, (llama_seq_id) s);
            dp.drafting = true;
            dp.id_last  = last_tok[s];
            dp.n_past   = n_past[s];
            dp.n_max    = per_slot_nmax[s];
            dp.result   = &out.drafts[s];
        }
        common_speculative_draft(spec);

        out.n_result_output = cb_st.n_result_output;
        out.n_result_argmax = cb_st.n_result_argmax;
        out.lm_head_rows    = cb_st.lm_head_rows;
        out.argmax_len      = cb_st.argmax_len;

        common_speculative_free(spec);
        unsetenv("LLAMA_DSPARK_DEV_ARGMAX");
        unsetenv("LLAMA_DSPARK_BATCH_SLOTS");
        return out;
    };

    // A) np=1 sweep over nmax = 1, 2, 3, 5, 7
    const int32_t np1_cases[] = { 1, 2, 3, 5, 7 };
    for (int32_t k : np1_cases) {
        const draft_probe p0 = run_case(1, { k }, 0);
        const draft_probe p1 = run_case(1, { k }, 1);
        printf("  np=1 nmax=%d: V2 lm_rows=%lld out=%d | V3 lm_rows=%lld out=%d am=%d(len=%lld)\n",
               k, (long long) p0.lm_head_rows, p0.n_result_output,
               (long long) p1.lm_head_rows, p1.n_result_output, p1.n_result_argmax, (long long) p1.argmax_len);
        CHECK(p0.lm_head_rows == 8);
        CHECK(p0.n_result_output == 1);
        CHECK(p1.lm_head_rows == k);
        CHECK(p1.n_result_output == 0);
        CHECK(p1.n_result_argmax == 1);
        CHECK(p1.argmax_len == k);
        CHECK(p1.drafts[0] == p0.drafts[0]);
        CHECK((int32_t) p1.drafts[0].size() == k);
    }

    // B) np=4 uniform (nmax=3, nmax=5) and mixed ({2, 5, 1, 3} -> max_draft=5)
    const std::vector<std::vector<int32_t>> np4_cases = {
        { 3, 3, 3, 3 },
        { 5, 5, 5, 5 },
        { 2, 5, 1, 3 },
    };
    for (const auto & nm : np4_cases) {
        const int32_t max_k = *std::max_element(nm.begin(), nm.end());
        const draft_probe p0 = run_case(4, nm, 0);
        const draft_probe p1 = run_case(4, nm, 1);
        printf("  np=4 max_k=%d: V2 lm_rows=%lld out=%d | V3 lm_rows=%lld out=%d am=%d(len=%lld)\n",
               max_k, (long long) p0.lm_head_rows, p0.n_result_output,
               (long long) p1.lm_head_rows, p1.n_result_output, p1.n_result_argmax, (long long) p1.argmax_len);
        CHECK(p0.lm_head_rows == 32);
        CHECK(p0.n_result_output == 1);
        CHECK(p1.lm_head_rows == (int64_t) max_k * 4);
        CHECK(p1.n_result_output == 0);
        CHECK(p1.n_result_argmax == 1);
        CHECK(p1.argmax_len == (int64_t) max_k * 4);
        for (uint32_t s = 0; s < 4; ++s) {
            CHECK(p1.drafts[s] == p0.drafts[s]);
            CHECK((int32_t) p1.drafts[s].size() == nm[s]);
        }
    }
}

static void test_mmid_hip_graph_cap_v3() {
    printf("[test_mmid_hip_graph_cap_v3]\n");
    using namespace ggml_cuda_mmid_graph_detail;

    CHECK(parse_hip_graph_mmid_max_ne2_env(nullptr) == 64);
    CHECK(parse_hip_graph_mmid_max_ne2_env("")      == 64);
    CHECK(parse_hip_graph_mmid_max_ne2_env("16")    == 16);
    CHECK(parse_hip_graph_mmid_max_ne2_env("32")    == 32);
    CHECK(parse_hip_graph_mmid_max_ne2_env("128")   == 128);
    CHECK(parse_hip_graph_mmid_max_ne2_env("512")   == 128); // hard clamp
    CHECK(parse_hip_graph_mmid_max_ne2_env("-5")    == 0);

    // Default cap = 64: IQ3_S / Q4_K / Q8_0 routed to MMVQ (<=16) or MMQ (17..64) are graph-safe!
    for (int ne2 : { 1, 8, 16, 17, 24, 32, 48, 64 }) {
        CHECK(mmid_is_graph_compatible(GGML_TYPE_IQ3_S, GGML_TYPE_F32, GGML_TYPE_F32, ne2, 16, true, 64) == true);
        CHECK(mmid_is_graph_compatible(GGML_TYPE_Q4_K,  GGML_TYPE_F32, GGML_TYPE_F32, ne2, 16, true, 64) == true);
    }
    // Prefill ne2=65 exceeds default cap -> ungraphed
    CHECK(mmid_is_graph_compatible(GGML_TYPE_IQ3_S, GGML_TYPE_F32, GGML_TYPE_F32, 65, 16, true, 64) == false);

    // Revert cap = 16 matches V2 exact boundary
    CHECK(mmid_is_graph_compatible(GGML_TYPE_IQ3_S, GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, true, 16) == true);
    CHECK(mmid_is_graph_compatible(GGML_TYPE_IQ3_S, GGML_TYPE_F32, GGML_TYPE_F32, 17, 16, true, 16) == false);
    CHECK(mmid_is_graph_compatible(GGML_TYPE_IQ3_S, GGML_TYPE_F32, GGML_TYPE_F32, 24, 16, true, 16) == false);

    // Fail-closed foils: CUBLAS_MMID (mmq_supported=false), non-quantized F16/BF16/F32, non-F32 src1/dst
    CHECK(mmid_is_graph_compatible(GGML_TYPE_IQ1_M, GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, false, 64) == true);
    CHECK(mmid_is_graph_compatible(GGML_TYPE_IQ1_M, GGML_TYPE_F32, GGML_TYPE_F32, 17, 16, false, 64) == false);
    CHECK(mmid_is_graph_compatible(GGML_TYPE_F16,   GGML_TYPE_F32, GGML_TYPE_F32,  8, 16, true,  64) == false);
    CHECK(mmid_is_graph_compatible(GGML_TYPE_BF16,  GGML_TYPE_F32, GGML_TYPE_F32, 24, 16, true,  64) == false);
    CHECK(mmid_is_graph_compatible(GGML_TYPE_IQ3_S, GGML_TYPE_F16, GGML_TYPE_F32, 24, 16, true,  64) == false);
}

static void test_hybrid_iswa_slot_drain_stability(llama_model * m_tgt) {
    printf("[test_hybrid_iswa_slot_drain_stability]\n");

    const uint32_t np = 4;
    const int32_t  n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m_tgt));

    struct drain_out {
        int ubatches_r1 = 0; // first {0, 2} decode after slot 1 release
        int ubatches_r2 = 0; // second {0, 2} decode (steady state!)
        std::vector<float> logits_s0;
        std::vector<float> logits_s2;
        std::vector<float> logits_s1_resume; // exact state preservation of swapped idle slot 1!
    };

    auto run_drain = [&](int compact_idle_flag, bool release_slot1) -> drain_out {
        drain_out out;
        setenv("LLAMA_HYBRID_RS_COMPACT_IDLE", compact_idle_flag ? "1" : "0", 1);

        dspark_cb_stats cb_st;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx             = 512;
        cp.n_batch           = 256;
        cp.n_ubatch          = 256;
        cp.n_seq_max         = np;
        cp.n_outputs_max     = 256;
        cp.n_rs_seq          = 4;
        cp.n_threads         = 2;
        cp.n_threads_batch   = 2;
        cp.kv_unified        = true;
        cp.cb_eval           = dspark_cb_eval;
        cp.cb_eval_user_data = &cb_st;
        llama_context_ptr ctx(llama_init_from_model(m_tgt, cp));
        if (!ctx) {
            CHECK(false && "ctx init failed");
            return out;
        }
        llama_memory_t mem = llama_get_memory(ctx.get());

        // Prefill all 4 slots with 5 tokens (= n_rs_seq + 1) -> all have rs_max = 4
        {
            llama_batch b = llama_batch_init(64, 0, 1);
            for (llama_seq_id s = 0; s < (llama_seq_id) np; ++s) {
                for (llama_pos p = 0; p < 5; ++p) {
                    common_batch_add(b, (llama_token) (1 + s * 7 + p), p, { s }, p == 4);
                }
            }
            CHECK(llama_decode(ctx.get(), b) == 0);
            llama_batch_free(b);
        }

        // Simulate slot 1 finishing (rollback 1 rejected draft token, then release!) and slot 3 cleared
        if (release_slot1) {
            CHECK(llama_memory_seq_rm(mem, 1, 4, -1)); // pending rollback rs_idx[1] = 1 -> committed pos = 3!
            llama_memory_seq_clear_rollback(mem, 1);   // server_slot::release()
            CHECK(llama_memory_seq_rm(mem, 3, -1, -1));
        }

        // Round 1 on non-contiguous surviving slots {0, 2} (equal 4 tokens each)
        {
            llama_batch b = llama_batch_init(32, 0, 1);
            for (llama_pos p = 5; p < 9; ++p) common_batch_add(b, (llama_token) (10 + p), p, { 0 }, p == 8);
            for (llama_pos p = 5; p < 9; ++p) common_batch_add(b, (llama_token) (30 + p), p, { 2 }, p == 8);
            cb_st = dspark_cb_stats{};
            CHECK(llama_decode(ctx.get(), b) == 0);
            out.ubatches_r1 = cb_st.n_result_output;
            llama_batch_free(b);
        }

        // Round 2 on {0, 2} (steady state)
        {
            llama_batch b = llama_batch_init(32, 0, 1);
            for (llama_pos p = 9; p < 13; ++p) common_batch_add(b, (llama_token) (15 + p), p, { 0 }, p == 12);
            for (llama_pos p = 9; p < 13; ++p) common_batch_add(b, (llama_token) (35 + p), p, { 2 }, p == 12);
            cb_st = dspark_cb_stats{};
            CHECK(llama_decode(ctx.get(), b) == 0);
            out.ubatches_r2 = cb_st.n_result_output;
            const float * l0 = llama_get_logits_ith(ctx.get(), 3);
            const float * l2 = llama_get_logits_ith(ctx.get(), 7);
            out.logits_s0.assign(l0, l0 + n_vocab);
            out.logits_s2.assign(l2, l2 + n_vocab);
            llama_batch_free(b);
        }

        if (!release_slot1) {
            // Paused live slot 1 MUST still roll back cleanly (C8-NP4-GARBAGE guard!)
            CHECK(llama_memory_seq_rm(mem, 1, 2, -1));
            CHECK(llama_memory_seq_pos_max(mem, 1) == 1);
        } else {
            // Idle swapped slot 1 MUST preserve its exact rolled-back committed state at pos=3!
            CHECK(llama_memory_seq_pos_max(mem, 1) == 3);
            llama_batch b = llama_batch_init(4, 0, 1);
            common_batch_add(b, 47, 4, { 1 }, true);
            CHECK(llama_decode(ctx.get(), b) == 0);
            const float * l1 = llama_get_logits_ith(ctx.get(), 0);
            out.logits_s1_resume.assign(l1, l1 + n_vocab);
            llama_batch_free(b);
        }

        unsetenv("LLAMA_HYBRID_RS_COMPACT_IDLE");
        return out;
    };

    // 1) Paused live slot 1 (NOT released): MUST stay split (2 ubatches) even with COMPACT_IDLE=1!
    const drain_out paused = run_drain(1, /*release_slot1=*/ false);
    printf("  paused live slot 1 {0,2}: ubatches r1=%d r2=%d\n", paused.ubatches_r1, paused.ubatches_r2);
    CHECK(paused.ubatches_r1 == 2);
    CHECK(paused.ubatches_r2 == 2);

    // 2) Released idle slot 1: COMPACT_IDLE=0 splits (2, 2); COMPACT_IDLE=1 merges into (1, 1) with exact logits!
    const drain_out v2_ref = run_drain(0, /*release_slot1=*/ true);
    const drain_out v3_opt = run_drain(1, /*release_slot1=*/ true);
    printf("  released idle slot 1 {0,2}: V2 ubatches=(%d,%d) | V3 ubatches=(%d,%d)\n",
           v2_ref.ubatches_r1, v2_ref.ubatches_r2, v3_opt.ubatches_r1, v3_opt.ubatches_r2);
    CHECK(v2_ref.ubatches_r1 == 2);
    CHECK(v2_ref.ubatches_r2 == 2);
    CHECK(v3_opt.ubatches_r1 == 1);
    CHECK(v3_opt.ubatches_r2 == 1);

    auto max_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float m = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
        return m;
    };
    const float d0 = max_diff(v2_ref.logits_s0, v3_opt.logits_s0);
    const float d2 = max_diff(v2_ref.logits_s2, v3_opt.logits_s2);
    const float d1 = max_diff(v2_ref.logits_s1_resume, v3_opt.logits_s1_resume);
    printf("  slot-drain logit parity max_abs_diff: s0=%.2e s2=%.2e s1_swapped_resume=%.2e\n", d0, d2, d1);
    CHECK(d0 < 1e-5f);
    CHECK(d2 < 1e-5f);
    CHECK(d1 < 1e-5f);
}

static void test_ctrl_apply_par_and_iq2s_bit_exact() {
    printf("[test_ctrl_apply_par_and_iq2s_bit_exact]\n");

    // 1) Simulate k_ink2_ctrl_apply_batched (WAVE=64, NWARPS=4, RPW=4, T_TILE=8, R=64)
    //    parallel-lane lane=(dt*RPW + i) bijection vs V2 serial lane-0 scalar reference!
    constexpr int WAVE   = 64;
    constexpr int NWARPS = 4;
    constexpr int RPW    = 4;
    constexpr int T_TILE = 8;
    constexpr int R      = 64;

    std::mt19937 rng(20261205);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    for (int E : { 64, 67, 131 }) {
        for (int T : { 1, 5, 8, 17, 24 }) {
            const int cs = E + 11;
            const int ms = E + 7;
            std::vector<float> cur((size_t) T * cs), msg((size_t) T * ms);
            std::vector<float> wg((size_t) E * R), wf((size_t) E * R), g((size_t) T * R);
            for (auto & x : cur) x = dist(rng);
            for (auto & x : msg) x = dist(rng);
            for (auto & x : wg)  x = dist(rng);
            for (auto & x : wf)  x = dist(rng);
            for (auto & x : g)   x = dist(rng);

            std::vector<float> ref((size_t) T * E, -999.0f);
            std::vector<float> par((size_t) T * E, -999.0f);

            // Reference: exact V2 lane-by-lane reduction order
            for (int t = 0; t < T; ++t) {
                for (int e = 0; e < E; ++e) {
                    float g_sum = 0.0f, f_sum = 0.0f;
                    for (int lane = 0; lane < WAVE; ++lane) {
                        const float gl = g[(size_t) t * R + lane];
                        g_sum += wg[(size_t) e * R + lane] * gl;
                        f_sum += wf[(size_t) e * R + lane] * gl;
                    }
                    const float gain   = std::tanh(g_sum);
                    const float forget = std::tanh(f_sum);
                    const float cv     = cur[(size_t) t * cs + e];
                    const float mv     = msg[(size_t) t * ms + e];
                    ref[(size_t) t * E + e] = (cv - forget * cv) + gain * mv;
                }
            }

            // V3 parallel-lane kernel model: 100% bit-identical to ref!
            const int n_bx = (E + NWARPS * RPW - 1) / (NWARPS * RPW);
            const int n_bz = (T + T_TILE - 1) / T_TILE;
            for (int bz = 0; bz < n_bz; ++bz) {
                const int t0 = bz * T_TILE;
                const int nt = std::min(T_TILE, T - t0);
                for (int bx = 0; bx < n_bx; ++bx) {
                    for (int wy = 0; wy < NWARPS; ++wy) {
                        const int row0 = (bx * NWARPS + wy) * RPW;
                        if (row0 >= E) continue;
                        float my_g[WAVE] = {};
                        float my_f[WAVE] = {};
                        for (int i = 0; i < RPW; ++i) {
                            const int e = row0 + i;
                            if (e < E) {
                                for (int dt = 0; dt < nt; ++dt) {
                                    float g_sum = 0.0f, f_sum = 0.0f;
                                    for (int lane = 0; lane < WAVE; ++lane) {
                                        const float gl = g[(size_t) (t0 + dt) * R + lane];
                                        g_sum += wg[(size_t) e * R + lane] * gl;
                                        f_sum += wf[(size_t) e * R + lane] * gl;
                                    }
                                    const int target_lane = dt * RPW + i;
                                    CHECK(target_lane >= 0 && target_lane < WAVE);
                                    my_g[target_lane] = g_sum;
                                    my_f[target_lane] = f_sum;
                                }
                            }
                        }
                        for (int lane = 0; lane < WAVE; ++lane) {
                            const int i_out  = lane % RPW;
                            const int dt_out = lane / RPW;
                            if (dt_out < nt && row0 + i_out < E) {
                                const int   e_out  = row0 + i_out;
                                const int   t_abs  = t0 + dt_out;
                                const float gain   = std::tanh(my_g[lane]);
                                const float forget = std::tanh(my_f[lane]);
                                const float cv     = cur[(size_t) t_abs * cs + e_out];
                                const float mv     = msg[(size_t) t_abs * ms + e_out];
                                par[(size_t) t_abs * E + e_out] = (cv - forget * cv) + gain * mv;
                            }
                        }
                    }
                }
            }

            CHECK(std::memcmp(ref.data(), par.data(), ref.size() * sizeof(float)) == 0);
        }
    }

    // 2) Verify IQ2_S shift-extract q_byte & hoisted scale math matches byte-array indexing identically
    for (uint32_t sample = 0; sample < 256; ++sample) {
        const uint32_t qs_packed = 0x13579BDFu ^ (sample * 0x01010101u);
        const uint8_t * qs_ptr = reinterpret_cast<const uint8_t *>(&qs_packed);
        const uint32_t qh = sample;
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t idx_ref = qs_ptr[l0 / 2] | ((qh << (8 - l0)) & 0x300u);
            const uint32_t idx_v3  = ((qs_packed >> (4 * l0)) & 0xFFu) | ((qh << (8 - l0)) & 0x300u);
            CHECK(idx_ref == idx_v3);
        }
        const uint8_t sc = (uint8_t) sample;
        CHECK((int)(sc & 0x0F) == (int)(sample & 0x0F));
        CHECK((int)(sc >> 4)   == (int)(sample >> 4));
    }
}

static void test_mmid_compact_wpr_v3() {
    printf("[test_mmid_compact_wpr_v3]\n");
    using namespace ggml_mmid_compact_detail;

    // 1) Env parsing & contract invariants
    CHECK(MMID_COMPACT_LDS_BYTES == 2048);
    CHECK(sizeof(mmid_compact_pair) == 32);
    CHECK(MMID_COMPACT_HARD_MAX_PAIRS == 4096);
    CHECK(parse_compact_wpr_mode_env(nullptr) == 1);
    CHECK(parse_compact_wpr_mode_env("")      == 1);
    CHECK(parse_compact_wpr_mode_env("1")     == 1);
    CHECK(parse_compact_wpr_mode_env("2")     == 2);
    CHECK(parse_compact_wpr_mode_env("9")     == 2);
    CHECK(parse_compact_wpr_mode_env("0")     == 0);
    CHECK(parse_compact_wpr_mode_env("-1")    == 0);

    // 2) Eligibility across all 12 supported types, mode=1/2/0, batch bounds, alignment & expert limits
    const ggml_type supported[] = {
        GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_0,    GGML_TYPE_MXFP4,
        GGML_TYPE_IQ3_S,  GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_XXS,
        GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,   GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K,    GGML_TYPE_Q5_K,
    };
    for (ggml_type t : supported) {
        const int64_t qk = ggml_blck_size(t);
        const int64_t ne00 = (qk == 32) ? 1152 : 2304; // Inkling-2-Mini exact K shapes
        CHECK(mmid_compact_wpr_type_supported(t) == true);
        CHECK(compact_wpr_plan_applies(t, ne00, 64,  8, 1) == false);
        CHECK(compact_wpr_plan_applies(t, ne00, 64,  9, 1) == true);
        CHECK(compact_wpr_plan_applies(t, ne00, 64, 24, 1) == true);
        CHECK(compact_wpr_plan_applies(t, ne00, 64, 32, 1) == true);
        CHECK(compact_wpr_plan_applies(t, ne00, 64, 33, 1) == false);
        CHECK(compact_wpr_plan_applies(t, ne00, 64,  3, 2) == false);
        CHECK(compact_wpr_plan_applies(t, ne00, 64,  4, 2) == true);
        CHECK(compact_wpr_plan_applies(t, ne00, 64,  8, 2) == true);
        CHECK(compact_wpr_plan_applies(t, ne00, 64, 24, 0) == false);
        CHECK(compact_wpr_plan_applies(t, ne00 + 1, 64, 24, 1) == false); // unaligned K
        CHECK(compact_wpr_plan_applies(t, ne00, 512, 32, 1) == true);
        CHECK(compact_wpr_plan_applies(t, ne00, 513, 32, 1) == false);    // >512 experts
        CHECK(compact_wpr_plan_applies(t, ne00,  32, 16, 1) == true);     // 32 experts n<=16 stays WPR
        CHECK(compact_wpr_plan_applies(t, ne00,  32, 32, 1) == false);    // 32 experts n>16 -> MFMA MMQ_MMID
    }
    for (ggml_type bad : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_M }) {
        CHECK(mmid_compact_wpr_type_supported(bad) == false);
        CHECK(compact_wpr_plan_applies(bad, 2304, 64, 24, 1) == false);
    }

    // 3) Exhaustive bijection + ordering + bound + reuse audit of mmid_compact_pairs_host_ref
    struct compact_case {
        int n_experts;
        int n_tokens;
        int n_used;
        int ids_stride;
        int pattern; // 0=random distinct, 1=all-shared hot-spot, 2=skewed power-law
    };
    const compact_case cases[] = {
        {  64,  4,  8,  8, 0 },
        {  64,  8,  8,  8, 0 },
        {  64,  9,  8, 64, 0 }, // strided view of 64-col argsort
        {  64, 16,  8,  8, 2 },
        {  64, 24,  8, 64, 0 }, // Inkling-2-Mini np=4 nmax=5 (B=24)
        {  64, 32,  8,  8, 0 }, // Inkling-2-Mini np=4 nmax=7 (B=32)
        {  64, 32,  8,  8, 1 }, // worst-case full overlap (all 32 tokens pick same 8 experts)
        { 128, 24,  8, 16, 2 },
        { 512, 32, 10, 16, 0 }, // max-capacity 512 experts
        { 512, 32,  8, 16, 1 },
    };

    uint64_t rng = 0x5EED1234CAFEBEEFull;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(rng >> 32);
    };

    for (const auto & tc : cases) {
        std::vector<int32_t> ids((size_t) tc.n_tokens * tc.ids_stride, -1);
        std::vector<int32_t> perm(tc.n_experts);
        for (int e = 0; e < tc.n_experts; ++e) perm[e] = e;

        for (int t = 0; t < tc.n_tokens; ++t) {
            if (tc.pattern == 1) {
                for (int s = 0; s < tc.n_used; ++s) {
                    ids[(size_t) t * tc.ids_stride + s] = (s * 7) % tc.n_experts;
                }
            } else {
                const int pool = (tc.pattern == 2) ? std::min(tc.n_experts, tc.n_used * 3) : tc.n_experts;
                for (int s = 0; s < tc.n_used; ++s) {
                    const int j = s + (int) (next_u32() % (uint32_t) (pool - s));
                    std::swap(perm[s], perm[j]);
                    ids[(size_t) t * tc.ids_stride + s] = perm[s];
                }
            }
        }

        const int max_pairs = mmid_compact_max_pairs(tc.n_experts, tc.n_tokens, tc.n_used);
        CHECK(max_pairs > 0 && max_pairs <= MMID_COMPACT_HARD_MAX_PAIRS);
        std::vector<mmid_compact_pair> pairs(max_pairs);
        const uint32_t active = mmid_compact_pairs_host_ref(
            ids.data(), pairs.data(), tc.n_experts, tc.n_tokens, tc.n_used, tc.ids_stride, max_pairs);
        CHECK(active > 0u && active <= static_cast<uint32_t>(max_pairs));

        std::vector<int> seen((size_t) tc.n_tokens * tc.n_used, 0);
        int prev_expert = -1;
        int prev_tok    = -1;
        for (uint32_t p = 0; p < active; ++p) {
            const auto & pr = pairs[p];
            CHECK(pr.expert_id >= 0 && pr.expert_id < tc.n_experts);
            CHECK(pr.count >= 1u && pr.count <= static_cast<uint32_t>(MMID_COMPACT_GROUP_MAX));
            CHECK(mmid_compact_host_popcnt32(pr.token_mask) == pr.count);
            CHECK(pr.expert_id >= prev_expert);
            if (pr.expert_id > prev_expert) {
                prev_tok = -1;
            }
            for (uint32_t k = 0; k < pr.count; ++k) {
                const uint32_t tok  = mmid_compact_entry_token(pr.entries[k]);
                const uint32_t slot = mmid_compact_entry_slot(pr.entries[k]);
                CHECK(tok < static_cast<uint32_t>(tc.n_tokens));
                CHECK(slot < static_cast<uint32_t>(tc.n_used));
                CHECK((int) tok > prev_tok);
                prev_tok = (int) tok;
                CHECK((pr.token_mask & (1u << tok)) != 0u);
                CHECK(ids[(size_t) tok * tc.ids_stride + slot] == pr.expert_id);
                seen[(size_t) tok * tc.n_used + slot] += 1;
            }
            prev_expert = pr.expert_id;
        }
        for (uint32_t p = active; p < static_cast<uint32_t>(max_pairs); ++p) {
            CHECK(pairs[p].expert_id == -1 && pairs[p].count == 0u && pairs[p].token_mask == 0u);
        }
        for (int v : seen) {
            CHECK(v == 1);
        }
        if (tc.n_experts == 64 && tc.n_tokens == 24 && tc.pattern == 0) {
            printf("  Ink2 B=24 top-8 E=64: raw_evals=%d -> compacted_pairs=%u (max_pairs=%d, %.2fx weight reuse)\n",
                   tc.n_tokens * tc.n_used, active, max_pairs,
                   (double) (tc.n_tokens * tc.n_used) / (double) active);
            CHECK(active < static_cast<uint32_t>(tc.n_tokens * tc.n_used));
        }
    }

    // 4) Exact FP32 packed-tail compact WPR host model parity (both vdr4 rem=4 [36 blks] & qk256 rem=1 [9 blks],
    //    both nchannels_y=1 [gate_up] and nchannels_y=n_used [down], plus odd nrows_x=19 tail bounds!)
    for (int mode = 0; mode < 2; ++mode) {
        const int n_blocks    = (mode == 0) ? 36 : 9;  // vdr4 K=1152 (32+4) vs qk256 K=2304 (8+1)
        const int tail_rem    = (mode == 0) ? 4  : 1;
        const int kbx_full    = n_blocks - tail_rem;
        const int n_experts   = 16;
        const int n_tokens    = 24;
        const int n_used      = 4;
        const int nchannels_y = (mode == 0) ? n_used : 1; // down vs gate_up
        const int nrows_x     = 19; // intentionally not a multiple of 8 or 16!

        std::vector<int32_t> ids((size_t) n_tokens * n_used);
        std::vector<int32_t> perm(n_experts);
        for (int e = 0; e < n_experts; ++e) perm[e] = e;
        for (int t = 0; t < n_tokens; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int j = s + (int) (next_u32() % (uint32_t) (n_experts - s));
                std::swap(perm[s], perm[j]);
                ids[(size_t) t * n_used + s] = perm[s];
            }
        }

        // Per-block dot contributions: w[e, r, b] * x[tok, cy, b]
        std::vector<float> w((size_t) n_experts * nrows_x * n_blocks);
        std::vector<float> x((size_t) n_tokens * nchannels_y * n_blocks);
        for (size_t i = 0; i < w.size(); ++i) w[i] = 0.05f * std::sin(0.13f * (float) (i + 1));
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.07f * std::cos(0.17f * (float) (i + 3));

        std::vector<float> dst_ref((size_t) n_tokens * n_used * nrows_x, -999.0f);
        std::vector<float> dst_cmp((size_t) n_tokens * n_used * nrows_x, -999.0f);

        for (int t = 0; t < n_tokens; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int e  = ids[(size_t) t * n_used + s];
                const int cy = s % nchannels_y;
                for (int r = 0; r < nrows_x; ++r) {
                    float acc = 0.0f;
                    for (int b = 0; b < n_blocks; ++b) {
                        acc += w[((size_t) e * nrows_x + r) * n_blocks + b] *
                               x[((size_t) t * nchannels_y + cy) * n_blocks + b];
                    }
                    dst_ref[((size_t) t * n_used + s) * nrows_x + r] = acc;
                }
            }
        }

        const int max_pairs = mmid_compact_max_pairs(n_experts, n_tokens, n_used);
        std::vector<mmid_compact_pair> pairs(max_pairs);
        const uint32_t active = mmid_compact_pairs_host_ref(
            ids.data(), pairs.data(), n_experts, n_tokens, n_used, n_used, max_pairs);

        for (uint32_t p = 0; p < active; ++p) {
            const auto & pr = pairs[p];
            for (int r = 0; r < nrows_x; ++r) {
                float main_acc[MMID_COMPACT_GROUP_MAX] = {};
                float tail_acc[MMID_COMPACT_GROUP_MAX] = {};
                for (int b = 0; b < kbx_full; ++b) {
                    const float wb = w[((size_t) pr.expert_id * nrows_x + r) * n_blocks + b];
                    for (uint32_t g = 0; g < pr.count; ++g) {
                        const uint32_t tok  = mmid_compact_entry_token(pr.entries[g]);
                        const uint32_t slot = mmid_compact_entry_slot(pr.entries[g]);
                        const uint32_t cy   = slot % static_cast<uint32_t>(nchannels_y);
                        main_acc[g] += wb * x[((size_t) tok * nchannels_y + cy) * n_blocks + b];
                    }
                }
                for (int b = kbx_full; b < n_blocks; ++b) {
                    const float wb = w[((size_t) pr.expert_id * nrows_x + r) * n_blocks + b];
                    for (uint32_t g = 0; g < pr.count; ++g) {
                        const uint32_t tok  = mmid_compact_entry_token(pr.entries[g]);
                        const uint32_t slot = mmid_compact_entry_slot(pr.entries[g]);
                        const uint32_t cy   = slot % static_cast<uint32_t>(nchannels_y);
                        tail_acc[g] += wb * x[((size_t) tok * nchannels_y + cy) * n_blocks + b];
                    }
                }
                for (uint32_t g = 0; g < pr.count; ++g) {
                    const uint32_t tok  = mmid_compact_entry_token(pr.entries[g]);
                    const uint32_t slot = mmid_compact_entry_slot(pr.entries[g]);
                    dst_cmp[((size_t) tok * n_used + slot) * nrows_x + r] = main_acc[g] + tail_acc[g];
                }
            }
        }

        float max_diff = 0.0f;
        for (size_t i = 0; i < dst_ref.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(dst_ref[i] - dst_cmp[i]));
        }
        printf("  packed-tail compact model (%s, nrows=%d, cy=%d): max_abs_diff=%.2e\n",
               mode == 0 ? "vdr4 rem=4" : "qk256 rem=1", nrows_x, nchannels_y, max_diff);
        CHECK(max_diff < 1e-6f);
    }
}

} // namespace

int main() {
    llama_log_set(silent_log_cb, nullptr);
    llama_backend_init();

    test_ak_cpy_batch_v3();
    test_ink2_fuse_multiseq_ns4_c7r();
    test_mmid_hip_graph_cap_v3();
    test_ctrl_apply_par_and_iq2s_bit_exact();
    test_mmid_compact_wpr_v3();

    synth_ink2_cfg   tcfg;
    synth_dspark_cfg dcfg;
    unique_file ft(std::tmpfile());
    unique_file fd(std::tmpfile());
    if (!ft || !write_synth_ink2(ft.get(), tcfg) || !fd || !write_synth_dspark(fd.get(), dcfg)) {
        fprintf(stderr, "FAIL: synthetic GGUF creation failed\n");
        llama_backend_free();
        return 1;
    }
    llama_model_ptr m_tgt = load_cpu_model_ptr(ft.get());
    llama_model_ptr m_dft = load_cpu_model_ptr(fd.get());
    if (!m_tgt || !m_dft) {
        fprintf(stderr, "FAIL: synthetic model load failed\n");
        llama_backend_free();
        return 1;
    }

    test_dspark_batched_multislot_parity(m_tgt.get(), m_dft.get());
    test_dspark_targeted_lm_head_and_dev_argmax(m_tgt.get(), m_dft.get());
    test_hybrid_iswa_slot_drain_stability(m_tgt.get());

    llama_backend_free();

    if (g_failures > 0) {
        fprintf(stderr, "test-ink2-v3-300tps: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    printf("test-ink2-v3-300tps: PASSED\n");
    return 0;
}
