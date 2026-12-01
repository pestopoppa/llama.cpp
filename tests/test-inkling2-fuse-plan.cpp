// test-inkling2-fuse-plan.cpp: CPU-only host planner, C7R buffer-lifetime guard,
// exact scalar mathematical equivalence, and full 48-visit Inkling-2-Loop GPU launch-count audit
// for EVL-02 INK2-FUSE (ggml/src/ggml-cuda/inkling2-fuse-plan.h).
// Runs 100% on CPU (zero GPU calls).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-cuda/inkling2-fuse-plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_set>
#include <vector>

namespace {

static bool is_noop(const ggml_tensor * n) {
    return !n || n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW ||
           n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE;
}

// Replicate src/models/inkling2.cpp graph builders faithfully for exact pattern verification.
struct ink2_graph_builder {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;

    int64_t E          = 256;
    int64_t nh         = 4;
    int64_t nk         = 2;
    int64_t hd         = 128;
    int64_t nr         = 16;
    int64_t extent     = 32;
    int64_t n_kv       = 32;
    int64_t kernel     = 4;
    int64_t gate_rank  = 64;
    int64_t n_expert   = 16;
    int64_t n_exp_used = 4;
    int64_t n_ff_exp   = 128;
    int64_t block_size = 6;
    int64_t n_tokens   = 1;
    int64_t n_rs_seq   = 0;
    ggml_type kv_type  = GGML_TYPE_F16;
    bool commit1_opt   = true;

    float rms_eps   = 1e-6f;
    float qk_clip   = 22.6274166f;
    float rel_clip  = 8.0f;
    float situ_beta = 4.0f;
    float situ_lb   = 25.0f;
    float exp_scale = 8.0f;
    float exp_eps   = 1e-20f;

    ggml_tensor * zero_sinks = nullptr;

    ggml_tensor * clip(ggml_tensor * cur, ggml_tensor * scale, float thr) {
        if (scale) {
            cur = ggml_mul(ctx, cur, scale);
        }
        auto * norm = ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, cur)));
        norm = ggml_scale_bias(ctx, norm, 1.0f, 1e-6f);
        auto * factor = ggml_div(ctx, ggml_fill(ctx, norm, thr), norm);
        return ggml_mul(ctx, cur, ggml_clamp(ctx, factor, 0.0f, 1.0f));
    }

    ggml_tensor * mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
        auto * states = ggml_reshape_3d(ctx, cur, E, 1, n_tokens);
        for (auto * b : blocks) {
            states = ggml_concat(ctx, ggml_reshape_3d(ctx, b, E, 1, n_tokens), states, 1);
        }
        states = ggml_rms_norm(ctx, states, 1e-6f);
        ggml_tensor * q = query->type == GGML_TYPE_F32 ? query : ggml_cast(ctx, query, GGML_TYPE_F32);
        auto * queries = ggml_reshape_3d(ctx, ggml_repeat_4d(ctx, q, E, q->ne[1], n_tokens, 1), E, q->ne[1], n_tokens);
        auto * scores = ggml_mul_mat(ctx, states, queries);
        scores = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / sqrtf((float) E), 0.0f);
        return ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, states)), scores);
    }

    void build_conv_state_store(ggml_tensor * s, ggml_tensor * conv_x, int64_t n_cols, size_t offs, int64_t mem_size) {
        const int64_t n        = conv_x->ne[0] - n_cols;
        const int64_t channels = conv_x->ne[1];
        const int64_t n_seqs   = conv_x->ne[2];
        const size_t  row_size = s->nb[1];
        const size_t  col_str  = ggml_row_size(s->type, n_cols);
        if (n_rs_seq == 0) {
            auto * last = ggml_view_3d(ctx, conv_x, n_cols, channels, n_seqs, conv_x->nb[1], conv_x->nb[2], ggml_row_size(conv_x->type, n));
            auto * cell = ggml_view_3d(ctx, s, n_cols, channels, n_seqs, col_str, row_size, offs);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, last, cell));
            return;
        }
        const int64_t K = n_rs_seq + 1;
        for (int64_t t = 1; t <= K; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, n - K + t);
            const int64_t s_slot = K - t;
            auto * last = ggml_view_3d(ctx, conv_x, n_cols, channels, n_seqs, conv_x->nb[1], conv_x->nb[2], ggml_row_size(conv_x->type, s_idx));
            auto * cell = ggml_view_3d(ctx, s, n_cols, channels, n_seqs, col_str, row_size, (s_slot * mem_size) * row_size + offs);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, last, cell));
        }
    }

    ggml_tensor * convolve(
            ggml_tensor * cur, ggml_tensor * weight, ggml_tensor * dynamic,
            ggml_tensor * state, ggml_tensor * history, int64_t offset, int64_t mem_size) {
        const int64_t C  = cur->ne[0];
        const int64_t nt = n_tokens;
        const int64_t ns = 1;
        auto * past = ggml_view_3d(ctx, history, kernel - 1, C, ns, history->nb[1], history->nb[2], offset * history->nb[1]);
        auto * x = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, nt, ns));
        x = ggml_concat(ctx, past, x, 0);
        build_conv_state_store(state, x, kernel - 1, offset * (kernel - 1) * ggml_element_size(state), mem_size);
        auto * out = ggml_ssm_conv(ctx, x, weight);
        out = ggml_reshape_2d(ctx, out, C, n_tokens);
        if (dynamic) {
            const int64_t heads = dynamic->ne[0] / kernel;
            dynamic = ggml_reshape_3d(ctx, dynamic, kernel, heads, n_tokens);
            for (int64_t lag = 0; lag < kernel; ++lag) {
                auto * tap = ggml_view_3d(ctx, dynamic, 1, heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag * dynamic->nb[0]);
                auto * win = ggml_view_3d(ctx, x, nt, C, ns, x->nb[1], x->nb[2], (kernel - 1 - lag) * x->nb[0]);
                win = ggml_cont(ctx, ggml_transpose(ctx, win));
                win = ggml_reshape_3d(ctx, win, C / heads, heads, n_tokens);
                auto * term = ggml_reshape_2d(ctx, ggml_mul(ctx, win, tap), C, n_tokens);
                out = ggml_add(ctx, out, term);
            }
        }
        return ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f / sqrtf((float) ((dynamic ? 2 : 1) * kernel + 1)));
    }

    ggml_tensor * control(ggml_tensor * cur, ggml_tensor * msg, ggml_tensor * wd, ggml_tensor * wg, ggml_tensor * wf) {
        auto * gate   = ggml_concat(ctx, ggml_rms_norm(ctx, cur, 1e-6f), ggml_rms_norm(ctx, msg, 1e-6f), 0);
        gate          = ggml_mul_mat(ctx, wd, gate);
        auto * gain   = ggml_tanh(ctx, ggml_mul_mat(ctx, wg, gate));
        auto * forget = ggml_tanh(ctx, ggml_mul_mat(ctx, wf, gate));
        return ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, forget, cur)), ggml_mul(ctx, gain, msg));
    }

    ggml_tensor * build_norm(ggml_tensor * cur, ggml_tensor * gamma) {
        cur = ggml_rms_norm(ctx, cur, rms_eps);
        return ggml_mul(ctx, cur, gamma);
    }

    ggml_tensor * build_moe_situ(
            ggml_tensor * cur, ggml_tensor * w_router, ggml_tensor * exp_b,
            ggml_tensor * w_gu, ggml_tensor * w_down) {
        // Matches build_moe_ffn with SIGMOID + norm(eps=1e-20) + scale(8.0) + LLM_FFN_SITU + weighted reduction
        auto * logits = ggml_mul_mat(ctx, w_router, cur);
        auto * probs  = ggml_sigmoid(ctx, logits);
        auto * sel    = ggml_add(ctx, probs, exp_b);
        auto * ids    = ggml_view_2d(ctx, ggml_argsort_top_k(ctx, sel, (int) n_exp_used), n_exp_used, n_tokens,
                                     sizeof(int32_t) * n_exp_used, 0);
        auto * wts    = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), ids);
        wts = ggml_reshape_2d(ctx, wts, n_exp_used, n_tokens);
        auto * wsum = ggml_sum_rows(ctx, wts);
        wsum = ggml_scale_bias(ctx, wsum, 1.0f, exp_eps);
        wts  = ggml_div(ctx, wts, wsum);
        wts  = ggml_reshape_3d(ctx, wts, 1, n_exp_used, n_tokens);
        wts  = ggml_scale(ctx, wts, exp_scale);
        ggml_build_forward_expand(gf, wts);

        auto * cur3 = ggml_reshape_3d(ctx, cur, E, 1, n_tokens);
        auto * gu   = ggml_mul_mat_id(ctx, w_gu, cur3, ids);
        auto * g_v  = ggml_view_3d(ctx, gu, n_ff_exp, n_exp_used, n_tokens, gu->nb[1], gu->nb[2], 0);
        auto * u_v  = ggml_view_3d(ctx, gu, n_ff_exp, n_exp_used, n_tokens, gu->nb[1], gu->nb[2], n_ff_exp * gu->nb[0]);
        auto * g_c  = ggml_cont(ctx, g_v);
        auto * u_c  = ggml_cont(ctx, u_v);
        auto * g_sc = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, g_c, 1.0f / situ_beta)), situ_beta);
        auto * act  = ggml_mul(ctx, g_sc, ggml_sigmoid(ctx, g_c));
        auto * u_sc = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, u_c, 1.0f / situ_lb)), situ_lb);
        auto * par  = ggml_mul(ctx, act, u_sc);

        auto * exp_out = ggml_mul_mat_id(ctx, w_down, par, ids);
        auto * weighted = ggml_mul(ctx, exp_out, wts);
        ggml_tensor * sum = ggml_view_2d(ctx, weighted, E, n_tokens, weighted->nb[2], 0);
        for (int64_t e = 1; e < n_exp_used; ++e) {
            sum = ggml_add(ctx, sum, ggml_view_2d(ctx, weighted, E, n_tokens, weighted->nb[2], e * weighted->nb[1]));
        }
        return sum;
    }
};

// Count GPU kernel launches simulating ggml-cuda execution (both pre-ink2-fuse and post-ink2-fuse).
// Models existing ggml-cuda fusions (topk-moe with Commit 1 norm_eps+scale, rms_norm+mul, moe_weighted_reduction)
// plus our Commit 2 ink2_plan (counting 2 launches for CONTROL/CONTROL_3X, 1 launch for all other anchors).
struct launch_counts {
    int raw_compute_nodes     = 0;
    int std_fused_launches    = 0; // without ink2_plan (Commit 1 + std ggml-cuda fusions)
    int ink2_fused_launches   = 0; // with Commit 1 + Commit 2 ink2_plan + std ggml-cuda fusions
    int ink2_anchors_launches = 0;
    int ink2_elided_compute   = 0;
};

static launch_counts count_launches(const ggml_cgraph * gf, const ggml_cuda_ink2_plan & plan, bool with_commit1_topk) {
    launch_counts lc{};
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (!is_noop(gf->nodes[i]) && ggml_nelements(gf->nodes[i]) > 0) {
            lc.raw_compute_nodes++;
        }
    }
    auto count_pass = [&](bool apply_ink2) -> int {
        int launches = 0;
        for (int i = 0; i < gf->n_nodes; ++i) {
            const ggml_tensor * n = gf->nodes[i];
            if (is_noop(n)) continue;
            if (apply_ink2) {
                if (plan.skip.count(n)) {
                    lc.ink2_elided_compute++;
                    continue;
                }
                auto it = plan.anchors.find(n);
                if (it != plan.anchors.end()) {
                    const int k_launches = (it->second.kind == INK2_FUSE_CONTROL || it->second.kind == INK2_FUSE_CONTROL_3X) ? 2 : 1;
                    launches += k_launches;
                    lc.ink2_anchors_launches += k_launches;
                    continue;
                }
            }
            // Model standard ggml-cuda fusions that run on remaining un-elided nodes:
            // 1. RMS_NORM + MUL(gamma) -> 1 launch
            if (n->op == GGML_OP_RMS_NORM && i + 1 < gf->n_nodes &&
                gf->nodes[i + 1]->op == GGML_OP_MUL &&
                (!apply_ink2 || (!plan.skip.count(gf->nodes[i + 1]) && !plan.anchors.count(gf->nodes[i + 1]))) &&
                (gf->nodes[i + 1]->src[0] == n || gf->nodes[i + 1]->src[1] == n)) {
                launches += 1;
                i += 1;
                continue;
            }
            // 2. topk-moe fusion: SIGMOID + ADD + TOP_K + [VIEW] + [RESHAPE] + GET_ROWS + [RESHAPE] + SUM_ROWS + SCALE(eps) + DIV + SCALE(8.0)
            if (with_commit1_topk && n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SIGMOID) {
                int j = i + 1;
                while (j < gf->n_nodes && is_noop(gf->nodes[j])) j++;
                if (j < gf->n_nodes && gf->nodes[j]->op == GGML_OP_ADD) { j++; }
                while (j < gf->n_nodes && is_noop(gf->nodes[j])) j++;
                if (j < gf->n_nodes && gf->nodes[j]->op == GGML_OP_ARGSORT) {
                    j++;
                    while (j < gf->n_nodes && is_noop(gf->nodes[j])) j++;
                    if (j < gf->n_nodes && gf->nodes[j]->op == GGML_OP_GET_ROWS) {
                        j++;
                        while (j < gf->n_nodes && is_noop(gf->nodes[j])) j++;
                        if (j + 2 < gf->n_nodes &&
                            gf->nodes[j + 0]->op == GGML_OP_SUM_ROWS &&
                            gf->nodes[j + 1]->op == GGML_OP_SCALE &&
                            gf->nodes[j + 2]->op == GGML_OP_DIV) {
                            j += 3;
                            while (j < gf->n_nodes && is_noop(gf->nodes[j])) j++;
                            if (j < gf->n_nodes && gf->nodes[j]->op == GGML_OP_SCALE) {
                                launches += 1;
                                i = j;
                                continue;
                            }
                        }
                    }
                }
            }
            // 3. MoE weighted reduction: MUL(exp_out, wts) + (n_exp_used-1)x ADD -> 1 launch (Commit 1 min_tokens=1)
            if (n->op == GGML_OP_MUL && n->ne[1] >= 2 && n->src[1] && n->src[1]->ne[0] == 1 && n->src[1]->ne[1] == n->ne[1]) {
                int j = i + 1;
                int adds = 0;
                while (j < gf->n_nodes) {
                    if (is_noop(gf->nodes[j])) { j++; continue; }
                    if (gf->nodes[j]->op == GGML_OP_ADD && adds < (int) n->ne[1] - 1) { adds++; j++; continue; }
                    break;
                }
                if (adds == (int) n->ne[1] - 1) {
                    launches += 1;
                    i = j - 1;
                    continue;
                }
            }
            // Default: 1 launch (skip 0-element no-ops like build_rs zeroed state_zero / empty states_extra)
            if (ggml_nelements(n) == 0) {
                continue;
            }
            launches += 1;
        }
        return launches;
    };
    lc.std_fused_launches  = count_pass(false);
    lc.ink2_fused_launches = count_pass(true);
    return lc;
}

// ====================================================================================================
// Test 1: Full 48-visit Inkling-2-Loop graph launch-count & planner test (n_tokens=1 and n_tokens=8)
// ====================================================================================================
static bool test_full_48_visit_graph(int64_t n_tokens, int64_t n_rs_seq, ggml_type kv_type, int expected_max_launches) {
    printf("[test_48_visit] n_tokens=%lld n_rs_seq=%lld kv_type=%s ...\n",
           (long long) n_tokens, (long long) n_rs_seq, ggml_type_name(kv_type));

    const size_t ctx_size = 256ull * 1024 * 1024;
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params ip = { ctx_size, mem.data(), /*no_alloc=*/true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;

    ink2_graph_builder b;
    b.ctx      = ctx;
    b.gf       = ggml_new_graph_custom(ctx, 65536, false);
    b.n_tokens = n_tokens;
    b.n_rs_seq = n_rs_seq;
    b.kv_type  = kv_type;

    const int64_t E  = b.E;
    const int64_t nh = b.nh;
    const int64_t nk = b.nk;
    const int64_t hd = b.hd;
    const int64_t kv = nk * hd;
    const int64_t nr = b.nr;
    const int64_t sconv_ch = 2 * kv + 2 * E;
    const int64_t rs_rows  = std::max<int64_t>(1, n_rs_seq + 1);

    // Physical weights (shared across loop passes, matching Inkling-2-Mini 24 phys -> 48 logical)
    auto * w_norm    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
    auto * w_q       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, nh * hd);
    auto * w_k       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, kv);
    auto * w_v       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, kv);
    auto * w_o       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nh * hd, E);
    auto * w_gate    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, nh * hd);
    auto * w_rel     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, nh * nr);
    auto * w_rel_b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nr, b.extent);
    auto * w_q_clip  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hd, nh);
    auto * w_r_clip  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nr, nh);
    auto * w_sink    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, nh);
    auto * w_k_conv  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, b.kernel, kv);
    auto * w_v_conv  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, b.kernel, kv);
    auto * w_kc_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, b.kernel * nk);
    auto * w_vc_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, b.kernel * nk);
    auto * w_ap_conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, b.kernel, E);
    auto * w_fp_conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, b.kernel, E);
    auto * w_ar_q1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, 1);
    auto * w_ar_q3   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, 3);
    auto * w_fr_q    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
    auto * w_router  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, b.n_expert);
    auto * w_exp_b   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, b.n_expert);
    auto * w_gu      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, 2 * b.n_ff_exp, b.n_expert);
    auto * w_down    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, b.n_ff_exp, E, b.n_expert);
    auto * w_msg_q   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, 4);
    auto * w_cd      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * E, b.gate_rank);
    auto * w_cg      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, b.gate_rank, E);
    auto * w_cf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, b.gate_rank, E);
    auto * w_out     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, 512);

    auto * inp_embd  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, n_tokens);
    auto * tau       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, n_tokens);
    auto * dist_swa  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, b.n_kv, n_tokens);
    auto * dist_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, b.n_kv, n_tokens);
    auto * kq_mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, b.n_kv, n_tokens, 1, 1);
    auto * kv_idxs   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    auto * rs_main   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    // 48 logical layer slots: each gets its own KV cache and recurrent state buffer
    std::vector<ggml_tensor *> rs_states(48), k_caches(48), v_caches(48);
    for (int il = 0; il < 48; ++il) {
        rs_states[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (b.kernel - 1) * sconv_ch, rs_rows);
        k_caches[il]  = ggml_new_tensor_2d(ctx, kv_type, kv, b.n_kv);
        v_caches[il]  = ggml_new_tensor_2d(ctx, kv_type, kv, b.n_kv);
    }

    auto build_visit = [&](int il, int ip_idx, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks, ggml_tensor * messages) -> ggml_tensor * {
        const bool swa = ((ip_idx % 6) != 5);
        auto message = [&](int c) {
            auto * v = ggml_view_2d(ctx, messages, E, n_tokens, messages->nb[2], c * messages->nb[1]);
            return ggml_is_contiguous(v) ? v : ggml_cont(ctx, v);
        };
        auto * state  = rs_states[il];
        auto * states = ggml_reshape_2d(ctx, state, (b.kernel - 1) * sconv_ch, state->ne[1]);
        auto * gr     = ggml_get_rows(ctx, states, rs_main);
        ggml_build_forward_expand(b.gf, gr);
        auto * history = ggml_reshape_3d(ctx, gr, b.kernel - 1, sconv_ch, 1);

        auto * residual = cur;
        ggml_tensor * inputs[3] = { cur, cur, cur };
        if (ip_idx > 0) {
            auto * mixed = b.mix(blocks, cur, swa ? w_ar_q1 : w_ar_q3);
            if (swa) {
                auto * v = ggml_view_2d(ctx, mixed, E, n_tokens, mixed->nb[2], 0);
                inputs[0] = inputs[1] = inputs[2] = ggml_is_contiguous(v) ? v : ggml_cont(ctx, v);
            } else {
                for (int j = 0; j < 3; ++j) {
                    auto * v = ggml_view_2d(ctx, mixed, E, n_tokens, mixed->nb[2], j * mixed->nb[1]);
                    inputs[j] = ggml_is_contiguous(v) ? v : ggml_cont(ctx, v);
                }
            }
        }
        if (messages) {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = b.control(inputs[j], message(j), w_cd, w_cg, w_cf);
                ggml_build_forward_expand(b.gf, inputs[j]);
            }
        }
        if (swa && messages) {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = b.build_norm(inputs[j], w_norm);
                ggml_build_forward_expand(b.gf, inputs[j]);
            }
        } else if (swa) {
            inputs[0] = b.build_norm(inputs[0], w_norm);
            inputs[1] = inputs[2] = inputs[0];
        } else {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = b.build_norm(inputs[j], w_norm);
                ggml_build_forward_expand(b.gf, inputs[j]);
            }
        }

        auto * q = ggml_mul_mat(ctx, w_q, inputs[0]);
        auto * k = b.convolve(ggml_mul_mat(ctx, w_k, inputs[1]), w_k_conv,
                              swa ? nullptr : ggml_mul_mat(ctx, w_kc_proj, inputs[1]), state, history, 0, 1);
        auto * v = b.convolve(ggml_mul_mat(ctx, w_v, inputs[2]), w_v_conv,
                              swa ? nullptr : ggml_mul_mat(ctx, w_vc_proj, inputs[2]), state, history, kv, 1);
        auto * r = ggml_mul_mat(ctx, w_rel, inputs[0]);

        q = b.clip(ggml_reshape_3d(ctx, q, hd, nh, n_tokens), w_q_clip, b.qk_clip);
        k = b.clip(ggml_reshape_3d(ctx, k, hd, nk, n_tokens), nullptr, b.qk_clip);
        v = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, v, hd, nk, n_tokens), b.rms_eps);
        r = b.clip(ggml_reshape_3d(ctx, r, nr, nh, n_tokens), w_r_clip, b.rel_clip);
        if (!swa) {
            q = ggml_mul(ctx, q, tau);
            r = ggml_mul(ctx, r, tau);
        }

        auto * sinks = ggml_mul_mat(ctx, w_sink, inputs[0]);
        auto * table = ggml_mul_mat(ctx, ggml_pad(ctx, w_rel_b, 0, 1, 0, 0), r);
        table = ggml_sub(ctx, table, ggml_reshape_3d(ctx, sinks, 1, nh, n_tokens));
        table = ggml_cont(ctx, ggml_permute(ctx, table, 1, 0, 2, 3));
        auto * bias = ggml_get_rows(ctx, table, swa ? dist_swa : dist_full);
        bias = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, bias, nh, b.n_kv, n_tokens, 1), 2, 0, 1, 3));
        auto * mask_f32 = ggml_cast(ctx, kq_mask, GGML_TYPE_F32);
        auto * fa_mask  = ggml_cast(ctx, ggml_add(ctx, bias, mask_f32), GGML_TYPE_F16);
        if (!b.zero_sinks) {
            b.zero_sinks = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh), 0.0f);
        }

        // KV cache SET_ROWS + FA
        auto * k_2d = ggml_view_2d(ctx, k, kv, n_tokens, k->nb[2], 0);
        auto * v_2d = ggml_view_2d(ctx, v, kv, n_tokens, v->nb[2], 0);
        auto * k_sr = ggml_set_rows(ctx, k_caches[il], k_2d, kv_idxs);
        auto * v_sr = ggml_set_rows(ctx, v_caches[il], v_2d, kv_idxs);
        ggml_build_forward_expand(b.gf, k_sr);
        ggml_build_forward_expand(b.gf, v_sr);

        auto * q_fa = ggml_permute(ctx, q, 0, 2, 1, 3);
        auto * k_fa = ggml_permute(ctx, ggml_reshape_3d(ctx, k_caches[il], hd, nk, b.n_kv), 0, 2, 1, 3);
        auto * v_fa = ggml_permute(ctx, ggml_reshape_3d(ctx, v_caches[il], hd, nk, b.n_kv), 0, 2, 1, 3);
        auto * fa   = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, fa_mask, 1.0f / sqrtf((float) hd), 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(fa, b.zero_sinks);
        cur = ggml_reshape_2d(ctx, fa, nh * hd, n_tokens);

        cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_gate, inputs[0])));
        cur = b.convolve(ggml_mul_mat(ctx, w_o, cur), w_ap_conv, nullptr, state, history, 2 * kv, 1);
        if ((uint32_t) ip_idx % b.block_size == 0) {
            blocks.push_back(residual);
        } else {
            cur = ggml_add(ctx, residual, cur);
        }

        residual = cur;
        cur = ggml_reshape_2d(ctx, b.mix(blocks, cur, w_fr_q), E, n_tokens);
        if (messages) {
            cur = b.control(cur, message(3), w_cd, w_cg, w_cf);
        }
        cur = b.build_norm(cur, w_norm);
        cur = b.build_moe_situ(cur, w_router, w_exp_b, w_gu, w_down);
        cur = b.convolve(cur, w_fp_conv, nullptr, state, history, 2 * kv + E, 1);
        cur = ggml_add(ctx, residual, cur);
        return cur;
    };

    // Build exact 24 phys -> 48 logical visit topology (prelude 0..5, 3x loop 6..17, postlude 18..23)
    ggml_tensor * cur = b.build_norm(inp_embd, w_norm);
    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < 6; ++il) {
        cur = build_visit(il, il, cur, blocks, nullptr);
    }
    ggml_tensor * prelude = cur;
    const auto prelude_blocks = blocks;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur      = prelude;
            blocks   = prelude_blocks;
        }
        for (int ip_idx = 6; ip_idx < 18; ++ip_idx) {
            const int il = (pass == 0) ? ip_idx : (24 + (pass - 1) * 12 + (ip_idx - 6));
            if (pass == 0) {
                cur = build_visit(il, ip_idx, cur, blocks, nullptr);
            } else {
                cur = build_visit(il, ip_idx, cur, blocks, b.mix(bank, bank_out, w_msg_q));
            }
        }
    }
    for (int il = 18; il < 24; ++il) {
        cur = build_visit(il, il, cur, blocks, nullptr);
    }
    cur = ggml_reshape_2d(ctx, b.mix(blocks, cur, w_fr_q), E, n_tokens);
    cur = b.build_norm(cur, w_norm);
    cur = ggml_mul_mat(ctx, w_out, cur);
    cur = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f / 30.0f)), 30.0f);
    ggml_set_output(cur);
    ggml_build_forward_expand(b.gf, cur);

    // Phase A: check_addresses=false (graph_optimize pass)
    ggml_cuda_ink2_plan plan_opt;
    ggml_ink2_fuse_plan_build(b.gf, plan_opt, /*check_addresses=*/false);

    // Phase B: assign disjoint simulated GPU addresses (simulating add_alloc_dep-protected gallocr)
    // and run check_addresses=true to verify 0 false positives in C7R guard!
    uintptr_t fake_addr = 0x10000000ull;
    auto assign_addr = [&](ggml_tensor * t) {
        if (!t || t->data != nullptr) return;
        if (t->view_src != nullptr) {
            if (t->view_src->data == nullptr) {
                t->view_src->data = (void *) fake_addr;
                fake_addr += (ggml_nbytes(t->view_src) + 255) & ~size_t(255);
            }
            t->data = (uint8_t *) t->view_src->data + t->view_offs;
        } else {
            t->data = (void *) fake_addr;
            fake_addr += (ggml_nbytes(t) + 255) & ~size_t(255);
        }
    };
    for (int i = 0; i < b.gf->n_leafs; ++i) assign_addr(b.gf->leafs[i]);
    for (int i = 0; i < b.gf->n_nodes; ++i) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) assign_addr(b.gf->nodes[i]->src[s]);
        assign_addr(b.gf->nodes[i]);
    }

    ggml_cuda_ink2_plan plan_run;
    ggml_ink2_fuse_plan_build(b.gf, plan_run, /*check_addresses=*/true);

    const launch_counts lc = count_launches(b.gf, plan_run, /*with_commit1_topk=*/true);
    // Print per-op histogram of remaining un-elided non-anchor ops for auditing
    std::unordered_map<int, int> rem_ops;
    for (int i = 0; i < b.gf->n_nodes; ++i) {
        const ggml_tensor * n = b.gf->nodes[i];
        if (is_noop(n) || ggml_nelements(n) == 0 || plan_run.skip.count(n) || plan_run.anchors.count(n)) continue;
        rem_ops[(int) n->op]++;
    }
    printf("  raw_compute=%d | after_commit1_std=%d | after_commit2_ink2=%d (elided=%d, anchors=%zu, anchor_launches=%d, unsafe=%d)\n",
           lc.raw_compute_nodes, lc.std_fused_launches, lc.ink2_fused_launches,
           lc.ink2_elided_compute, plan_run.anchors.size(), lc.ink2_anchors_launches, plan_run.n_unsafe);
    printf("  breakdown: situ=%d clip=%d rel_bias=%d(r_clip=%d) conv=%d(res=%d,clip=%d,norm=%d,kv=%d,rs_elided=%d) mix=%d(norm=%d) ctrl=%d ctrl3x=%d rn3x=%d\n",
           plan_run.n_situ, plan_run.n_clip, plan_run.n_rel_bias, plan_run.n_rb_r_clip,
           plan_run.n_convolve, plan_run.n_conv_post_res, plan_run.n_conv_post_clip,
           plan_run.n_conv_post_norm, plan_run.n_conv_kv_set, plan_run.n_conv_rs_elided,
           plan_run.n_mix, plan_run.n_mix_norm_fused,
           plan_run.n_control, plan_run.n_control_3x, plan_run.n_rms_norm_3x);
    printf("  rem_non_anchor_ops:");
    for (const auto & kvp : rem_ops) printf(" %s=%d", ggml_op_name((ggml_op) kvp.first), kvp.second);
    printf("\n");

    bool ok = true;
    if (plan_run.n_unsafe != 0) {
        fprintf(stderr, "FAIL: expected n_unsafe==0 on disjoint addresses, got %d\n", plan_run.n_unsafe);
        ok = false;
    }
    if (plan_opt.anchors.size() != plan_run.anchors.size()) {
        fprintf(stderr, "FAIL: plan_opt (%zu) != plan_run (%zu)\n", plan_opt.anchors.size(), plan_run.anchors.size());
        ok = false;
    }
    if (plan_run.n_situ != 48 || plan_run.n_rel_bias != 48 || plan_run.n_rb_r_clip != 48 ||
        plan_run.n_convolve != 192 || plan_run.n_conv_post_clip != 48 || plan_run.n_conv_post_norm != 48 ||
        plan_run.n_conv_rs_elided != 48 || plan_run.n_clip != 48 ||
        plan_run.n_mix != 120 || plan_run.n_control != 24 || plan_run.n_control_3x != 24 ||
        plan_run.n_rms_norm_3x != 24) {
        fprintf(stderr, "FAIL: unexpected anchor counts for 48-visit Inkling-2-Loop!\n");
        ok = false;
    }
    if (kv_type == GGML_TYPE_F16 && plan_run.n_conv_kv_set != 96) {
        fprintf(stderr, "FAIL: expected 96 KV SET_ROWS fused on F16 KV, got %d\n", plan_run.n_conv_kv_set);
        ok = false;
    }
    if (kv_type == GGML_TYPE_Q8_0 && plan_run.n_conv_kv_set != 0) {
        fprintf(stderr, "FAIL: expected 0 KV SET_ROWS fused on Q8_0 KV, got %d\n", plan_run.n_conv_kv_set);
        ok = false;
    }
    if (lc.ink2_fused_launches > expected_max_launches) {
        fprintf(stderr, "FAIL: post-fusion launches %d > budget %d\n", lc.ink2_fused_launches, expected_max_launches);
        ok = false;
    }

    // Phase C: C7R negative test — intentionally alias an intervening writer onto an anchor's input!
    // Find a SITU anchor and alias its gate input buffer onto an un-elided node strictly between min_pos and anchor_pos?
    // Even cleaner: alias a REL_BIAS anchor's dst onto its rb_sinks input -> must be rejected by Rule B!
    for (const auto & kvp : plan_run.anchors) {
        if (kvp.second.kind == INK2_FUSE_REL_BIAS_FA_MASK) {
            const_cast<ggml_tensor *>(kvp.second.dst)->data = kvp.second.rb_sinks->data;
            break;
        }
    }
    ggml_cuda_ink2_plan plan_bad;
    ggml_ink2_fuse_plan_build(b.gf, plan_bad, /*check_addresses=*/true);
    if (plan_bad.n_unsafe < 1 || plan_bad.n_rel_bias != 47) {
        fprintf(stderr, "FAIL: C7R negative test did not reject aliased REL_BIAS anchor (n_unsafe=%d, n_rel_bias=%d)\n",
                plan_bad.n_unsafe, plan_bad.n_rel_bias);
        ok = false;
    }

    ggml_free(ctx);
    return ok;
}

// ====================================================================================================
// Test 2: Exact numerical parity of CPU ggml unfused ops vs our fused HIP kernel scalar formulas!
// ====================================================================================================
static bool test_numerical_parity(int64_t n_tokens, int64_t n_rs_seq) {
    printf("[test_parity] n_tokens=%lld n_rs_seq=%lld ...\n", (long long) n_tokens, (long long) n_rs_seq);

    const size_t ctx_size = 64ull * 1024 * 1024;
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params ip = { ctx_size, mem.data(), /*no_alloc=*/true };
    ggml_context * ctx = ggml_init(ip);
    ggml_init_params ip_leaf = { 8ull * 1024 * 1024, nullptr, /*no_alloc=*/true };
    ggml_context * ctx_leaf = ggml_init(ip_leaf);
    if (!ctx || !ctx_leaf) return false;

    ink2_graph_builder b;
    b.ctx = ctx;
    b.gf  = ggml_new_graph_custom(ctx, 4096, false);
    b.E   = 64;
    b.nh  = 2;
    b.nk  = 2;
    b.hd  = 64;
    b.nr  = 16;
    b.extent = 16;
    b.n_kv   = 16;
    b.gate_rank = 16;
    b.n_tokens  = n_tokens;
    b.n_rs_seq  = n_rs_seq;

    const int64_t E = b.E, nh = b.nh, nk = b.nk, hd = b.hd, kv = nk * hd, nr = b.nr;
    const int64_t rs_rows = std::max<int64_t>(1, n_rs_seq + 1);

    // Create leaf inputs in ctx_leaf and allocate them on CPU BEFORE building/allocating the graph!
    auto * x0       = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, n_tokens);
    auto * x1       = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, n_tokens);
    auto * x2       = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, n_tokens);
    auto * q_mix    = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, 3);
    auto * g0       = ggml_new_tensor_1d(ctx_leaf, GGML_TYPE_F32, E);
    auto * g1       = ggml_new_tensor_1d(ctx_leaf, GGML_TYPE_F32, E);
    auto * g2       = ggml_new_tensor_1d(ctx_leaf, GGML_TYPE_F32, E);
    auto * wd       = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, 2 * E, b.gate_rank);
    auto * wg       = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, b.gate_rank, E);
    auto * wf       = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, b.gate_rank, E);
    auto * q_in     = ggml_new_tensor_3d(ctx_leaf, GGML_TYPE_F32, hd, nh, n_tokens);
    auto * q_scale  = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, hd, nh);
    auto * tau      = ggml_new_tensor_3d(ctx_leaf, GGML_TYPE_F32, 1, 1, n_tokens);
    auto * r_in     = ggml_new_tensor_3d(ctx_leaf, GGML_TYPE_F32, nr, nh, n_tokens);
    auto * r_scale  = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, nr, nh);
    auto * rel_b    = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, nr, b.extent);
    auto * sinks    = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, nh, n_tokens);
    auto * dists    = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_I32, b.n_kv, n_tokens);
    auto * kq_mask  = ggml_new_tensor_4d(ctx_leaf, GGML_TYPE_F16, b.n_kv, n_tokens, 1, 1);
    auto * conv_in  = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, kv, n_tokens);
    auto * conv_w   = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, b.kernel, kv);
    auto * conv_dyn = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, b.kernel * nk, n_tokens);
    auto * rs_state = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, (b.kernel - 1) * kv, rs_rows);
    auto * rs_main  = ggml_new_tensor_1d(ctx_leaf, GGML_TYPE_I32, 1);
    auto * gu_in    = ggml_new_tensor_3d(ctx_leaf, GGML_TYPE_F32, 2 * 32, 4, n_tokens);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_t leaf_buf = ggml_backend_alloc_ctx_tensors(ctx_leaf, cpu);

    std::vector<ggml_tensor *> leafs = {
        x0, x1, x2, q_mix, g0, g1, g2, wd, wg, wf, q_in, q_scale, tau,
        r_in, r_scale, rel_b, sinks, dists, kq_mask, conv_in, conv_w, conv_dyn,
        rs_state, rs_main, gu_in
    };
    std::mt19937 rng(42 + (uint32_t) n_tokens);
    std::uniform_real_distribution<float> dist_f(-1.5f, 1.5f);
    for (ggml_tensor * lf : leafs) {
        if (lf->type == GGML_TYPE_F32) {
            float * p = (float *) lf->data;
            for (int64_t k = 0; k < ggml_nelements(lf); ++k) p[k] = dist_f(rng);
        }
    }
    {
        float * pt = (float *) tau->data;
        for (int64_t t = 0; t < n_tokens; ++t) pt[t] = 1.0f + 0.1f * (float) t;
        int32_t * pd = (int32_t *) dists->data;
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t k = 0; k < b.n_kv; ++k) {
                pd[t * b.n_kv + k] = (k == b.n_kv - 1) ? (int32_t) b.extent : (int32_t) ((k + t) % b.extent);
            }
        }
        ggml_fp16_t * pm = (ggml_fp16_t *) kq_mask->data;
        for (int64_t k = 0; k < ggml_nelements(kq_mask); ++k) {
            pm[k] = ggml_fp32_to_fp16((k % 5 == 0) ? -1e4f : 0.0f);
        }
        ((int32_t *) rs_main->data)[0] = 0;
    }

    // 1. MIX(Q=3) + 3x(RMS_NORM+MUL)
    auto * mixed = b.mix({ x0, x1 }, x2, q_mix);
    ggml_tensor * mix_n[3];
    ggml_tensor * gammas[3] = { g0, g1, g2 };
    for (int j = 0; j < 3; ++j) {
        auto * v = ggml_view_2d(ctx, mixed, E, n_tokens, mixed->nb[2], j * mixed->nb[1]);
        auto * vc = ggml_is_contiguous(v) ? v : ggml_cont(ctx, v);
        mix_n[j] = b.build_norm(vc, gammas[j]);
        ggml_set_output(mix_n[j]);
        ggml_build_forward_expand(b.gf, mix_n[j]);
    }

    // 2. CONTROL
    auto * ctrl_out = b.control(x0, x1, wd, wg, wf);
    ggml_set_output(ctrl_out);
    ggml_build_forward_expand(b.gf, ctrl_out);

    // 3. CLIP + * tau
    auto * clip_out = ggml_mul(ctx, b.clip(q_in, q_scale, b.qk_clip), tau);
    ggml_set_output(clip_out);
    ggml_build_forward_expand(b.gf, clip_out);

    // 4. REL_BIAS_FA_MASK + absorbed r_clip + * tau
    auto * r_cl = ggml_mul(ctx, b.clip(r_in, r_scale, b.rel_clip), tau);
    auto * tbl  = ggml_sub(ctx, ggml_mul_mat(ctx, ggml_pad(ctx, rel_b, 0, 1, 0, 0), r_cl),
                           ggml_reshape_3d(ctx, sinks, 1, nh, n_tokens));
    tbl = ggml_cont(ctx, ggml_permute(ctx, tbl, 1, 0, 2, 3));
    auto * bias = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_get_rows(ctx, tbl, dists), nh, b.n_kv, n_tokens, 1), 2, 0, 1, 3));
    auto * fa_mask = ggml_cast(ctx, ggml_add(ctx, bias, ggml_cast(ctx, kq_mask, GGML_TYPE_F32)), GGML_TYPE_F16);
    ggml_set_output(fa_mask);
    ggml_build_forward_expand(b.gf, fa_mask);

    // 5. CONVOLVE (dynamic 4-lag) + CLIP(k) + rollback slots
    auto * st_2d = ggml_reshape_2d(ctx, rs_state, (b.kernel - 1) * kv, rs_rows);
    auto * gr_st = ggml_get_rows(ctx, st_2d, rs_main);
    ggml_build_forward_expand(b.gf, gr_st);
    auto * hist = ggml_reshape_3d(ctx, gr_st, b.kernel - 1, kv, 1);
    auto * c_out = b.convolve(conv_in, conv_w, conv_dyn, rs_state, hist, 0, 1);
    auto * k_out = b.clip(ggml_reshape_3d(ctx, c_out, hd, nk, n_tokens), nullptr, b.qk_clip);
    ggml_set_output(k_out);
    ggml_build_forward_expand(b.gf, k_out);

    // 6. SITU
    auto * gv = ggml_cont(ctx, ggml_view_3d(ctx, gu_in, 32, 4, n_tokens, gu_in->nb[1], gu_in->nb[2], 0));
    auto * uv = ggml_cont(ctx, ggml_view_3d(ctx, gu_in, 32, 4, n_tokens, gu_in->nb[1], gu_in->nb[2], 32 * gu_in->nb[0]));
    auto * g_sc = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gv, 1.0f / b.situ_beta)), b.situ_beta);
    auto * u_sc = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, uv, 1.0f / b.situ_lb)), b.situ_lb);
    auto * situ_out = ggml_mul(ctx, ggml_mul(ctx, g_sc, ggml_sigmoid(ctx, gv)), u_sc);
    ggml_set_output(situ_out);
    ggml_build_forward_expand(b.gf, situ_out);

    // Verify planner matches ALL 6 patterns!
    ggml_cuda_ink2_plan plan;
    ggml_ink2_fuse_plan_build(b.gf, plan, /*check_addresses=*/false);
    if (plan.n_mix != 1 || plan.n_mix_norm_fused != 3 || plan.n_control != 1 ||
        plan.n_clip != 1 || plan.n_rel_bias != 1 || plan.n_rb_r_clip != 1 ||
        plan.n_convolve != 1 || plan.n_conv_post_clip != 1 || plan.n_situ != 1) {
        fprintf(stderr, "FAIL: parity graph planner mismatch: mix=%d(n=%d) ctrl=%d clip=%d rb=%d(rc=%d) conv=%d(cp=%d) situ=%d\n",
                plan.n_mix, plan.n_mix_norm_fused, plan.n_control, plan.n_clip,
                plan.n_rel_bias, plan.n_rb_r_clip, plan.n_convolve, plan.n_conv_post_clip, plan.n_situ);
        ggml_free(ctx);
        return false;
    }

    // Allocate & run unfused graph on CPU backend!
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_gallocr_alloc_graph(allocr, b.gf);

    // Save initial rs_state row 0 before CPU compute overwrites rs_state!
    std::vector<float> rs_init((b.kernel - 1) * kv);
    std::memcpy(rs_init.data(), rs_state->data, rs_init.size() * sizeof(float));

    ggml_backend_graph_compute(cpu, b.gf);

    auto check_max_diff = [](const char * name, const float * a, const float * ref, int64_t n, float tol) -> bool {
        float md = 0.0f;
        for (int64_t i = 0; i < n; ++i) md = std::max(md, std::fabs(a[i] - ref[i]));
        if (md > tol || !std::isfinite(md)) {
            fprintf(stderr, "FAIL [%s]: max_abs_diff=%g > tol=%g\n", name, md, tol);
            return false;
        }
        printf("  PASS %-22s max_abs_diff=%.3e (tol=%.1e)\n", name, md, tol);
        return true;
    };

    bool ok = true;

    // Verify 1: SITU
    {
        std::vector<float> ref(ggml_nelements(situ_out));
        const float * gu_p = (const float *) gu_in->data;
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t e = 0; e < 4; ++e) {
                for (int64_t i = 0; i < 32; ++i) {
                    const float g = gu_p[(t * 4 + e) * 64 + i];
                    const float u = gu_p[(t * 4 + e) * 64 + 32 + i];
                    const float act = (b.situ_beta * std::tanh(g / b.situ_beta)) * (1.0f / (1.0f + std::exp(-g)));
                    const float uv  = b.situ_lb * std::tanh(u / b.situ_lb);
                    ref[(t * 4 + e) * 32 + i] = act * uv;
                }
            }
        }
        ok &= check_max_diff("SITU", (const float *) situ_out->data, ref.data(), (int64_t) ref.size(), 1e-5f);
    }

    // Verify 2: CLIP + * tau
    {
        std::vector<float> ref(ggml_nelements(clip_out));
        const float * qi = (const float *) q_in->data;
        const float * qs = (const float *) q_scale->data;
        const float * tp = (const float *) tau->data;
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t h = 0; h < nh; ++h) {
                float sq = 0.0f;
                for (int64_t i = 0; i < hd; ++i) {
                    float v = qi[(t * nh + h) * hd + i] * qs[h * hd + i];
                    sq += v * v;
                }
                float fac = std::min(1.0f, std::max(0.0f, b.qk_clip / (std::sqrt(sq) + 1e-6f))) * tp[t];
                for (int64_t i = 0; i < hd; ++i) {
                    ref[(t * nh + h) * hd + i] = qi[(t * nh + h) * hd + i] * qs[h * hd + i] * fac;
                }
            }
        }
        ok &= check_max_diff("CLIP+tau", (const float *) clip_out->data, ref.data(), (int64_t) ref.size(), 1e-5f);
    }

    // Verify 3: REL_BIAS_FA_MASK + r_clip + tau
    {
        std::vector<float> got(ggml_nelements(fa_mask)), ref(ggml_nelements(fa_mask));
        const ggml_fp16_t * fg = (const ggml_fp16_t *) fa_mask->data;
        for (int64_t i = 0; i < (int64_t) got.size(); ++i) got[i] = ggml_fp16_to_fp32(fg[i]);
        const float * ri = (const float *) r_in->data;
        const float * rs = (const float *) r_scale->data;
        const float * tp = (const float *) tau->data;
        const float * rb = (const float *) rel_b->data;
        const float * sk = (const float *) sinks->data;
        const int32_t * dp = (const int32_t *) dists->data;
        const ggml_fp16_t * mp = (const ggml_fp16_t *) kq_mask->data;
        for (int64_t h = 0; h < nh; ++h) {
            for (int64_t t = 0; t < n_tokens; ++t) {
                std::vector<float> rv(nr);
                float sq = 0.0f;
                for (int64_t i = 0; i < nr; ++i) {
                    rv[i] = ri[(t * nh + h) * nr + i] * rs[h * nr + i];
                    sq += rv[i] * rv[i];
                }
                float fac = std::min(1.0f, std::max(0.0f, b.rel_clip / (std::sqrt(sq) + 1e-6f))) * tp[t];
                for (int64_t i = 0; i < nr; ++i) rv[i] *= fac;
                for (int64_t k = 0; k < b.n_kv; ++k) {
                    int d = dp[t * b.n_kv + k];
                    float dot = 0.0f;
                    if (d >= 0 && d < b.extent) {
                        for (int64_t i = 0; i < nr; ++i) dot += rb[d * nr + i] * rv[i];
                    }
                    float mv = ggml_fp16_to_fp32(mp[t * b.n_kv + k]);
                    float out = (dot - sk[t * nh + h]) + mv;
                    ref[(h * n_tokens + t) * b.n_kv + k] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(out));
                }
            }
        }
        ok &= check_max_diff("REL_BIAS_FA_MASK", got.data(), ref.data(), (int64_t) ref.size(), 5e-3f);
    }

    // Verify 4: CONVOLVE (dynamic 4-lag) + CLIP(k) + ALL rollback slots!
    {
        std::vector<float> ref_k(ggml_nelements(k_out));
        const int64_t n_roll = n_rs_seq + 1;
        std::vector<float> ref_rs(n_roll * (b.kernel - 1) * kv, 0.0f);
        const float * ci = (const float *) conv_in->data;
        const float * cw = (const float *) conv_w->data;
        const float * cd = (const float *) conv_dyn->data;
        const float cscale = 1.0f / std::sqrt((float) (2 * b.kernel + 1));

        for (int64_t h = 0; h < nk; ++h) {
            std::vector<float> s0(hd), s1(hd), s2(hd);
            for (int64_t i = 0; i < hd; ++i) {
                int64_t c = h * hd + i;
                s0[i] = rs_init[c * 3 + 0];
                s1[i] = rs_init[c * 3 + 1];
                s2[i] = rs_init[c * 3 + 2];
                for (int64_t slot = n_tokens; slot < n_roll; ++slot) {
                    ref_rs[slot * 3 * kv + c * 3 + 0] = s0[i];
                    ref_rs[slot * 3 * kv + c * 3 + 1] = s1[i];
                    ref_rs[slot * 3 * kv + c * 3 + 2] = s2[i];
                }
            }
            for (int64_t t = 0; t < n_tokens; ++t) {
                std::vector<float> vals(hd);
                float sq = 0.0f;
                const float * dt = cd + (t * nk + h) * 4;
                for (int64_t i = 0; i < hd; ++i) {
                    int64_t c = h * hd + i;
                    float s3 = ci[t * kv + c];
                    float y = s0[i] * cw[c * 4 + 0] + s1[i] * cw[c * 4 + 1] + s2[i] * cw[c * 4 + 2] + s3 * cw[c * 4 + 3];
                    y += dt[0] * s3 + dt[1] * s2[i] + dt[2] * s1[i] + dt[3] * s0[i];
                    vals[i] = (s3 + y) * cscale;
                    sq += vals[i] * vals[i];
                    int64_t slot = n_tokens - (t + 1);
                    if (slot >= 0 && slot < n_roll) {
                        ref_rs[slot * 3 * kv + c * 3 + 0] = s1[i];
                        ref_rs[slot * 3 * kv + c * 3 + 1] = s2[i];
                        ref_rs[slot * 3 * kv + c * 3 + 2] = s3;
                    }
                    s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = s3;
                }
                float fac = std::min(1.0f, std::max(0.0f, b.qk_clip / (std::sqrt(sq) + 1e-6f)));
                for (int64_t i = 0; i < hd; ++i) {
                    ref_k[(t * nk + h) * hd + i] = vals[i] * fac;
                }
            }
        }
        ok &= check_max_diff("CONVOLVE+dyn+CLIP", (const float *) k_out->data, ref_k.data(), (int64_t) ref_k.size(), 1e-5f);
        ok &= check_max_diff("CONVOLVE_rollback", (const float *) rs_state->data, ref_rs.data(), (int64_t) ref_rs.size(), 1e-6f);
    }

    // Verify 5: MIX(Q=3) + 3x(RMS_NORM+MUL)
    {
        const float * sts[3] = { (const float *) x1->data, (const float *) x0->data, (const float *) x2->data };
        const float * qp = (const float *) q_mix->data;
        const float * gms[3] = { (const float *) g0->data, (const float *) g1->data, (const float *) g2->data };
        const float sm_scale = 1.0f / std::sqrt((float) E);
        for (int q = 0; q < 3; ++q) {
            std::vector<float> ref(E * n_tokens);
            for (int64_t t = 0; t < n_tokens; ++t) {
                float r_m[3], w_m[3];
                for (int m = 0; m < 3; ++m) {
                    float sq = 0.0f, dot = 0.0f;
                    for (int64_t e = 0; e < E; ++e) {
                        float v = sts[m][t * E + e];
                        sq += v * v;
                        dot += v * qp[q * E + e];
                    }
                    r_m[m] = 1.0f / std::sqrt(sq / (float) E + 1e-6f);
                    w_m[m] = r_m[m] * dot * sm_scale;
                }
                float mx = std::max({ w_m[0], w_m[1], w_m[2] });
                float sm = 0.0f;
                for (int m = 0; m < 3; ++m) { w_m[m] = std::exp(w_m[m] - mx); sm += w_m[m]; }
                for (int m = 0; m < 3; ++m) w_m[m] = (w_m[m] / sm) * r_m[m];
                float nsq = 0.0f;
                for (int64_t e = 0; e < E; ++e) {
                    float acc = 0.0f;
                    for (int m = 0; m < 3; ++m) acc += sts[m][t * E + e] * w_m[m];
                    ref[t * E + e] = acc;
                    nsq += acc * acc;
                }
                float inv_r = 1.0f / std::sqrt(nsq / (float) E + b.rms_eps);
                for (int64_t e = 0; e < E; ++e) ref[t * E + e] *= inv_r * gms[q][e];
            }
            char lbl[32];
            snprintf(lbl, sizeof(lbl), "MIX+3xNORM[%d]", q);
            ok &= check_max_diff(lbl, (const float *) mix_n[q]->data, ref.data(), (int64_t) ref.size(), 1e-5f);
        }
    }

    // Verify 6: CONTROL
    {
        std::vector<float> ref(E * n_tokens);
        const float * cp = (const float *) x0->data;
        const float * mp = (const float *) x1->data;
        const float * wdp = (const float *) wd->data;
        const float * wgp = (const float *) wg->data;
        const float * wfp = (const float *) wf->data;
        for (int64_t t = 0; t < n_tokens; ++t) {
            float sc = 0.0f, sm = 0.0f;
            for (int64_t e = 0; e < E; ++e) {
                sc += cp[t * E + e] * cp[t * E + e];
                sm += mp[t * E + e] * mp[t * E + e];
            }
            float rc = 1.0f / std::sqrt(sc / (float) E + 1e-6f);
            float rm = 1.0f / std::sqrt(sm / (float) E + 1e-6f);
            std::vector<float> gate(b.gate_rank, 0.0f);
            for (int64_t r = 0; r < b.gate_rank; ++r) {
                float dc = 0.0f, dm = 0.0f;
                for (int64_t e = 0; e < E; ++e) {
                    dc += wdp[r * 2 * E + e] * cp[t * E + e];
                    dm += wdp[r * 2 * E + E + e] * mp[t * E + e];
                }
                gate[r] = rc * dc + rm * dm;
            }
            for (int64_t e = 0; e < E; ++e) {
                float gs = 0.0f, fs = 0.0f;
                for (int64_t r = 0; r < b.gate_rank; ++r) {
                    gs += wgp[e * b.gate_rank + r] * gate[r];
                    fs += wfp[e * b.gate_rank + r] * gate[r];
                }
                float cv = cp[t * E + e], mv = mp[t * E + e];
                ref[t * E + e] = (cv - std::tanh(fs) * cv) + std::tanh(gs) * mv;
            }
        }
        ok &= check_max_diff("CONTROL", (const float *) ctrl_out->data, ref.data(), (int64_t) ref.size(), 2e-5f);
    }

    ggml_gallocr_free(allocr);
    ggml_backend_buffer_free(leaf_buf);
    ggml_backend_free(cpu);
    ggml_free(ctx_leaf);
    ggml_free(ctx);
    return ok;
}

// ====================================================================================================
// Test 3: DSpark tap-materialization, real ggml_gallocr + add_alloc_dep C7R safety, and exact
// numerical parity for Inkling-2-Mini 48-visit taps [5, 23, 41, 48] with GGML_CUDA_INK2_FUSE=1!
// ====================================================================================================
static bool test_dspark_taps_materialization(int64_t n_tokens, int64_t n_rs_seq, ggml_type kv_type) {
    printf("[test_dspark_taps] n_tokens=%lld n_rs_seq=%lld kv_type=%s ...\n",
           (long long) n_tokens, (long long) n_rs_seq, ggml_type_name(kv_type));

    const size_t ctx_size = 256ull * 1024 * 1024;
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params ip = { ctx_size, mem.data(), /*no_alloc=*/true };
    ggml_context * ctx = ggml_init(ip);
    ggml_init_params ip_leaf = { 32ull * 1024 * 1024, nullptr, /*no_alloc=*/true };
    ggml_context * ctx_leaf = ggml_init(ip_leaf);
    if (!ctx || !ctx_leaf) return false;

    ink2_graph_builder b;
    b.ctx        = ctx;
    b.gf         = ggml_new_graph_custom(ctx, 65536, false);
    b.E          = 64;
    b.nh         = 2;
    b.nk         = 2;
    b.hd         = 64;
    b.nr         = 16;
    b.extent     = 16;
    b.n_kv       = 16;
    b.gate_rank  = 16;
    b.n_expert   = 8;
    b.n_exp_used = 2;
    b.n_ff_exp   = 32;
    b.n_tokens   = n_tokens;
    b.n_rs_seq   = n_rs_seq;
    b.kv_type    = kv_type;

    const int64_t E  = b.E;
    const int64_t nh = b.nh;
    const int64_t nk = b.nk;
    const int64_t hd = b.hd;
    const int64_t kv = nk * hd;
    const int64_t nr = b.nr;
    const int64_t sconv_ch = 2 * kv + 2 * E;
    const int64_t rs_rows  = std::max<int64_t>(1, n_rs_seq + 1);

    // Leaf weights & persistent caches allocated in ctx_leaf on CPU backend
    auto * w_norm    = ggml_new_tensor_1d(ctx_leaf, GGML_TYPE_F32, E);
    auto * w_q       = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, nh * hd);
    auto * w_k       = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, kv);
    auto * w_v       = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, kv);
    auto * w_o       = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, nh * hd, E);
    auto * w_gate    = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, nh * hd);
    auto * w_rel     = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, nh * nr);
    auto * w_rel_b   = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, nr, b.extent);
    auto * w_q_clip  = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, hd, nh);
    auto * w_r_clip  = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, nr, nh);
    auto * w_sink    = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, nh);
    auto * w_k_conv  = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, b.kernel, kv);
    auto * w_v_conv  = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, b.kernel, kv);
    auto * w_kc_proj = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, b.kernel * nk);
    auto * w_vc_proj = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, b.kernel * nk);
    auto * w_ap_conv = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, b.kernel, E);
    auto * w_fp_conv = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, b.kernel, E);
    auto * w_ar_q1   = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, 1);
    auto * w_ar_q3   = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, 3);
    auto * w_fr_q    = ggml_new_tensor_1d(ctx_leaf, GGML_TYPE_F32, E);
    auto * w_router  = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, b.n_expert);
    auto * w_exp_b   = ggml_new_tensor_1d(ctx_leaf, GGML_TYPE_F32, b.n_expert);
    auto * w_gu      = ggml_new_tensor_3d(ctx_leaf, GGML_TYPE_F32, E, 2 * b.n_ff_exp, b.n_expert);
    auto * w_down    = ggml_new_tensor_3d(ctx_leaf, GGML_TYPE_F32, b.n_ff_exp, E, b.n_expert);
    auto * w_msg_q   = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, 4);
    auto * w_cd      = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, 2 * E, b.gate_rank);
    auto * w_cg      = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, b.gate_rank, E);
    auto * w_cf      = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, b.gate_rank, E);
    auto * w_out     = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, 128);

    auto * inp_embd  = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, E, n_tokens);
    auto * tau       = ggml_new_tensor_3d(ctx_leaf, GGML_TYPE_F32, 1, 1, n_tokens);
    auto * dist_swa  = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_I32, b.n_kv, n_tokens);
    auto * dist_full = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_I32, b.n_kv, n_tokens);
    auto * kq_mask   = ggml_new_tensor_4d(ctx_leaf, GGML_TYPE_F16, b.n_kv, n_tokens, 1, 1);
    auto * kv_idxs   = ggml_new_tensor_1d(ctx_leaf, GGML_TYPE_I64, n_tokens);
    auto * rs_main   = ggml_new_tensor_1d(ctx_leaf, GGML_TYPE_I32, 1);
    auto * out_ids   = ggml_new_tensor_1d(ctx_leaf, GGML_TYPE_I32, 1);

    std::vector<ggml_tensor *> rs_states(48), k_caches(48), v_caches(48);
    for (int il = 0; il < 48; ++il) {
        rs_states[il] = ggml_new_tensor_2d(ctx_leaf, GGML_TYPE_F32, (b.kernel - 1) * sconv_ch, rs_rows);
        k_caches[il]  = ggml_new_tensor_2d(ctx_leaf, kv_type, kv, b.n_kv);
        v_caches[il]  = ggml_new_tensor_2d(ctx_leaf, kv_type, kv, b.n_kv);
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_t leaf_buf = ggml_backend_alloc_ctx_tensors(ctx_leaf, cpu);

    // Initialize weights & inputs with bounded small random floats so 48 visits stay well-conditioned
    std::mt19937 rng(12345u + (uint32_t) n_tokens);
    std::uniform_real_distribution<float> w_dist(-0.08f, 0.08f);
    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_leaf); t != nullptr; t = ggml_get_next_tensor(ctx_leaf, t)) {
        if (t->type == GGML_TYPE_F32) {
            float * p = (float *) t->data;
            const bool is_norm = (t == w_norm);
            const bool is_inp  = (t == inp_embd);
            for (int64_t k = 0; k < ggml_nelements(t); ++k) {
                p[k] = is_norm ? 1.0f : (is_inp ? x_dist(rng) : w_dist(rng));
            }
        } else {
            std::memset(t->data, 0, ggml_nbytes(t));
        }
    }
    for (int64_t t = 0; t < n_tokens; ++t) {
        ((float *) tau->data)[t] = 1.0f + 0.05f * (float) t;
        ((int64_t *) kv_idxs->data)[t] = t;
        for (int64_t k = 0; k < b.n_kv; ++k) {
            ((int32_t *) dist_swa->data)[t * b.n_kv + k]  = (k <= t) ? (int32_t) (t - k) : (int32_t) b.extent;
            ((int32_t *) dist_full->data)[t * b.n_kv + k] = (k <= t) ? (int32_t) (t - k) : (int32_t) b.extent;
            ((ggml_fp16_t *) kq_mask->data)[t * b.n_kv + k] = ggml_fp32_to_fp16((k <= t) ? 0.0f : -1e4f);
        }
    }
    ((int32_t *) rs_main->data)[0] = 0;
    ((int32_t *) out_ids->data)[0] = (int32_t) (n_tokens - 1);

    // Save initial rs_state slices for exact fused-formula comparison at tap layers (4, 28, 46)
    std::vector<std::vector<float>> rs_init(48);
    for (int il = 0; il < 48; ++il) {
        rs_init[il].resize((size_t) (b.kernel - 1) * sconv_ch);
        std::memcpy(rs_init[il].data(), rs_states[il]->data, rs_init[il].size() * sizeof(float));
    }

    auto build_visit = [&](int il, int ip_idx, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks, ggml_tensor * messages) -> ggml_tensor * {
        const bool swa = ((ip_idx % 6) != 5);
        auto message = [&](int c) {
            auto * v = ggml_view_2d(ctx, messages, E, n_tokens, messages->nb[2], c * messages->nb[1]);
            return ggml_is_contiguous(v) ? v : ggml_cont(ctx, v);
        };
        auto * state  = rs_states[il];
        auto * states = ggml_reshape_2d(ctx, state, (b.kernel - 1) * sconv_ch, state->ne[1]);
        auto * gr     = ggml_get_rows(ctx, states, rs_main);
        ggml_build_forward_expand(b.gf, gr);
        auto * history = ggml_reshape_3d(ctx, gr, b.kernel - 1, sconv_ch, 1);

        auto * residual = cur;
        ggml_tensor * inputs[3] = { cur, cur, cur };
        if (ip_idx > 0) {
            auto * mixed = b.mix(blocks, cur, swa ? w_ar_q1 : w_ar_q3);
            if (swa) {
                auto * v = ggml_view_2d(ctx, mixed, E, n_tokens, mixed->nb[2], 0);
                inputs[0] = inputs[1] = inputs[2] = ggml_is_contiguous(v) ? v : ggml_cont(ctx, v);
            } else {
                for (int j = 0; j < 3; ++j) {
                    auto * v = ggml_view_2d(ctx, mixed, E, n_tokens, mixed->nb[2], j * mixed->nb[1]);
                    inputs[j] = ggml_is_contiguous(v) ? v : ggml_cont(ctx, v);
                }
            }
        }
        if (messages) {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = b.control(inputs[j], message(j), w_cd, w_cg, w_cf);
                ggml_build_forward_expand(b.gf, inputs[j]);
            }
        }
        if (swa && messages) {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = b.build_norm(inputs[j], w_norm);
                ggml_build_forward_expand(b.gf, inputs[j]);
            }
        } else if (swa) {
            inputs[0] = b.build_norm(inputs[0], w_norm);
            inputs[1] = inputs[2] = inputs[0];
        } else {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = b.build_norm(inputs[j], w_norm);
                ggml_build_forward_expand(b.gf, inputs[j]);
            }
        }

        auto * q = ggml_mul_mat(ctx, w_q, inputs[0]);
        auto * k = b.convolve(ggml_mul_mat(ctx, w_k, inputs[1]), w_k_conv,
                              swa ? nullptr : ggml_mul_mat(ctx, w_kc_proj, inputs[1]), state, history, 0, 1);
        auto * v = b.convolve(ggml_mul_mat(ctx, w_v, inputs[2]), w_v_conv,
                              swa ? nullptr : ggml_mul_mat(ctx, w_vc_proj, inputs[2]), state, history, kv, 1);
        auto * r = ggml_mul_mat(ctx, w_rel, inputs[0]);

        q = b.clip(ggml_reshape_3d(ctx, q, hd, nh, n_tokens), w_q_clip, b.qk_clip);
        k = b.clip(ggml_reshape_3d(ctx, k, hd, nk, n_tokens), nullptr, b.qk_clip);
        v = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, v, hd, nk, n_tokens), b.rms_eps);
        r = b.clip(ggml_reshape_3d(ctx, r, nr, nh, n_tokens), w_r_clip, b.rel_clip);
        if (!swa) {
            q = ggml_mul(ctx, q, tau);
            r = ggml_mul(ctx, r, tau);
        }

        auto * sinks = ggml_mul_mat(ctx, w_sink, inputs[0]);
        auto * table = ggml_mul_mat(ctx, ggml_pad(ctx, w_rel_b, 0, 1, 0, 0), r);
        table = ggml_sub(ctx, table, ggml_reshape_3d(ctx, sinks, 1, nh, n_tokens));
        table = ggml_cont(ctx, ggml_permute(ctx, table, 1, 0, 2, 3));
        auto * bias = ggml_get_rows(ctx, table, swa ? dist_swa : dist_full);
        bias = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, bias, nh, b.n_kv, n_tokens, 1), 2, 0, 1, 3));
        auto * mask_f32 = ggml_cast(ctx, kq_mask, GGML_TYPE_F32);
        auto * fa_mask  = ggml_cast(ctx, ggml_add(ctx, bias, mask_f32), GGML_TYPE_F16);
        if (!b.zero_sinks) {
            b.zero_sinks = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh), 0.0f);
        }

        auto * k_2d = ggml_view_2d(ctx, k, kv, n_tokens, k->nb[2], 0);
        auto * v_2d = ggml_view_2d(ctx, v, kv, n_tokens, v->nb[2], 0);
        auto * k_sr = ggml_set_rows(ctx, k_caches[il], k_2d, kv_idxs);
        auto * v_sr = ggml_set_rows(ctx, v_caches[il], v_2d, kv_idxs);
        ggml_build_forward_expand(b.gf, k_sr);
        ggml_build_forward_expand(b.gf, v_sr);

        auto * q_fa = ggml_permute(ctx, q, 0, 2, 1, 3);
        auto * k_fa = ggml_permute(ctx, ggml_reshape_3d(ctx, k_caches[il], hd, nk, b.n_kv), 0, 2, 1, 3);
        auto * v_fa = ggml_permute(ctx, ggml_reshape_3d(ctx, v_caches[il], hd, nk, b.n_kv), 0, 2, 1, 3);
        auto * fa   = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, fa_mask, 1.0f / sqrtf((float) hd), 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(fa, b.zero_sinks);
        cur = ggml_reshape_2d(ctx, fa, nh * hd, n_tokens);

        cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_gate, inputs[0])));
        cur = b.convolve(ggml_mul_mat(ctx, w_o, cur), w_ap_conv, nullptr, state, history, 2 * kv, 1);
        if ((uint32_t) ip_idx % b.block_size == 0) {
            blocks.push_back(residual);
        } else {
            cur = ggml_add(ctx, residual, cur);
        }

        residual = cur;
        cur = ggml_reshape_2d(ctx, b.mix(blocks, cur, w_fr_q), E, n_tokens);
        if (messages) {
            cur = b.control(cur, message(3), w_cd, w_cg, w_cf);
        }
        cur = b.build_norm(cur, w_norm);
        cur = b.build_moe_situ(cur, w_router, w_exp_b, w_gu, w_down);
        cur = b.convolve(cur, w_fp_conv, nullptr, state, history, 2 * kv + E, 1);
        cur = ggml_add(ctx, residual, cur);
        return cur;
    };

    // Exact replica of src/models/inkling2-loop.cpp visit recording (0..48) with DSpark taps [5, 23, 41, 48]
    const std::array<int, 4> dspark_taps = { 5, 23, 41, 48 };
    auto is_tap = [&](int v) {
        return std::find(dspark_taps.begin(), dspark_taps.end(), v) != dspark_taps.end();
    };
    std::vector<ggml_tensor *> t_layer_inp(49, nullptr);

    ggml_tensor * cur = b.build_norm(inp_embd, w_norm);
    std::vector<ggml_tensor *> blocks;
    int visit = 0;
    for (int il = 0; il < 6; ++il) {
        t_layer_inp[visit] = cur;
        if (is_tap(visit)) ggml_build_forward_expand(b.gf, cur);
        ++visit;
        cur = build_visit(il, il, cur, blocks, nullptr);
    }
    ggml_tensor * prelude = cur;
    const auto prelude_blocks = blocks;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur      = prelude;
            blocks   = prelude_blocks;
        }
        for (int ip_idx = 6; ip_idx < 18; ++ip_idx) {
            const int il = (pass == 0) ? ip_idx : (24 + (pass - 1) * 12 + (ip_idx - 6));
            t_layer_inp[visit] = cur;
            if (is_tap(visit)) ggml_build_forward_expand(b.gf, cur);
            ++visit;
            if (pass == 0) {
                cur = build_visit(il, ip_idx, cur, blocks, nullptr);
            } else {
                cur = build_visit(il, ip_idx, cur, blocks, b.mix(bank, bank_out, w_msg_q));
            }
        }
    }
    for (int il = 18; il < 24; ++il) {
        t_layer_inp[visit] = cur;
        if (is_tap(visit)) ggml_build_forward_expand(b.gf, cur);
        ++visit;
        cur = build_visit(il, il, cur, blocks, nullptr);
    }
    if (visit != 48) {
        fprintf(stderr, "FAIL: expected 48 visits, got %d\n", visit);
        return false;
    }

    // Exact replica of build_output(): output mix + output_norm -> t_layer_inp[48] -> get_rows(out_ids) -> lm_head
    cur = ggml_reshape_2d(ctx, b.mix(blocks, cur, w_fr_q), E, n_tokens);
    cur = b.build_norm(cur, w_norm);
    t_layer_inp[48] = cur;
    ggml_build_forward_expand(b.gf, cur);

    // Mark all 4 DSpark taps as GGML_TENSOR_FLAG_OUTPUT (exact replica of llm_graph_result::set_outputs)
    for (int v : dspark_taps) {
        ggml_set_output(t_layer_inp[v]);
    }

    ggml_tensor * embd = ggml_get_rows(ctx, cur, out_ids);
    ggml_tensor * logits = ggml_mul_mat(ctx, w_out, embd);
    logits = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, logits, 1.0f / 30.0f)), 30.0f);
    ggml_set_output(logits);
    ggml_build_forward_expand(b.gf, logits);

    // Step 1: Graph-optimize pass (check_addresses=false) to collect keep_live alloc_deps
    ggml_cuda_ink2_plan plan_opt;
    ggml_ink2_fuse_plan_build(b.gf, plan_opt, /*check_addresses=*/false);

    // Step 2: Build allocation graph with exact ggml_backend_sched add_alloc_dep GGML_OP_NONE nodes
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
    for (const auto & kvp : plan_opt.anchors) {
        auto & vec = alloc_deps[kvp.second.dst];
        for (ggml_tensor * kl : kvp.second.keep_live) {
            if (std::find(vec.begin(), vec.end(), kl) == vec.end()) {
                vec.push_back(kl);
            }
        }
    }
    ggml_cgraph * gf_alloc = ggml_new_graph_custom(ctx, b.gf->n_nodes + 16384, false);
    for (int i = 0; i < b.gf->n_leafs; ++i) {
        gf_alloc->leafs[gf_alloc->n_leafs++] = b.gf->leafs[i];
    }
    for (int i = 0; i < b.gf->n_nodes; ++i) {
        ggml_tensor * node = b.gf->nodes[i];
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

    // Allocate the ENTIRE 48-visit graph with REAL ggml_gallocr!
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (!ggml_gallocr_alloc_graph(allocr, gf_alloc)) {
        fprintf(stderr, "FAIL: real ggml_gallocr_alloc_graph failed on 48-visit DSpark graph\n");
        return false;
    }

    // Step 3: Run planner with check_addresses=true against REAL ggml_gallocr addresses!
    ggml_cuda_ink2_plan plan_run;
    ggml_ink2_fuse_plan_build(b.gf, plan_run, /*check_addresses=*/true);

    bool ok = true;
    if (plan_run.n_unsafe != 0) {
        fprintf(stderr, "FAIL: real ggml_gallocr C7R check rejected %d anchor(s)!\n", plan_run.n_unsafe);
        for (const auto & kvp : plan_opt.anchors) {
            if (!plan_run.anchors.count(kvp.first)) {
                const auto & a = kvp.second;
                fprintf(stderr, "  REJECTED kind=%d dst=%p(%s) min_pos=%d anchor_pos=%d\n",
                        (int) a.kind, (const void *) a.dst, ggml_op_name(a.dst->op), a.min_pos, a.anchor_pos);
            }
        }
        ok = false;
    }
    if (plan_opt.anchors.size() != plan_run.anchors.size()) {
        fprintf(stderr, "FAIL: real ggml_gallocr plan_opt (%zu) != plan_run (%zu)\n",
                plan_opt.anchors.size(), plan_run.anchors.size());
        ok = false;
    }

    // Step 4: Verify ALL 4 DSpark taps [5, 23, 41, 48] are NEVER elided, ALWAYS materialized as
    // fused anchor dsts, pairwise disjoint, and NEVER overwritten by any subsequent node!
    std::unordered_map<const ggml_tensor *, int> node_pos;
    for (int i = 0; i < b.gf->n_nodes; ++i) node_pos[b.gf->nodes[i]] = i;

    for (int v : dspark_taps) {
        const ggml_tensor * tap = t_layer_inp[v];
        if (!tap || !tap->data || (tap->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            fprintf(stderr, "FAIL: tap[%d] missing data or GGML_TENSOR_FLAG_OUTPUT\n", v);
            ok = false;
            continue;
        }
        if (plan_run.skip.count(tap)) {
            fprintf(stderr, "FAIL: tap[%d] was ELIDED into plan_run.skip!\n", v);
            ok = false;
            continue;
        }
        auto ait = plan_run.anchors.find(tap);
        if (ait == plan_run.anchors.end()) {
            fprintf(stderr, "FAIL: tap[%d] not found as surviving fused anchor dst!\n", v);
            ok = false;
            continue;
        }
        const auto & an = ait->second;
        if (v == 48) {
            if (an.kind != INK2_FUSE_MIX || !an.mix_has_norm || an.mix_n_norm_outs != 1 || an.mix_norm_dst[0] != tap) {
                fprintf(stderr, "FAIL: tap[48] expected INK2_FUSE_MIX+norm(1) writing tap[48], got kind=%d\n", (int) an.kind);
                ok = false;
            }
        } else {
            if (an.kind != INK2_FUSE_CONVOLVE || an.conv_post != INK2_CONV_POST_ADD_RES || an.dst != tap) {
                fprintf(stderr, "FAIL: tap[%d] expected INK2_FUSE_CONVOLVE+ADD_RES writing tap[%d], got kind=%d post=%d\n",
                        v, v, (int) an.kind, (int) an.conv_post);
                ok = false;
            }
        }
        // Prove ZERO subsequent node in the entire 48-visit graph overwrites tap->data!
        const int tap_p = node_pos.at(tap);
        for (int p = tap_p + 1; p < b.gf->n_nodes; ++p) {
            const ggml_tensor * n = b.gf->nodes[p];
            if (!n || is_noop(n) || plan_run.skip.count(n)) continue;
            auto pit = plan_run.anchors.find(n);
            if (pit != plan_run.anchors.end()) {
                if (ggml_ink2_plan_detail::ranges_overlap(pit->second.dst, tap)) {
                    fprintf(stderr, "FAIL: anchor at node %d overwrites tap[%d]!\n", p, v);
                    ok = false;
                }
                for (const ggml_tensor * ew : pit->second.extra_writes) {
                    if (ggml_ink2_plan_detail::ranges_overlap(ew, tap)) {
                        fprintf(stderr, "FAIL: anchor extra_write at node %d overwrites tap[%d]!\n", p, v);
                        ok = false;
                    }
                }
            } else {
                const ggml_tensor * w = (n->op == GGML_OP_CPY && n->src[1] && n->src[1] != n) ? n->src[1] : n;
                if (ggml_ink2_plan_detail::ranges_overlap(w, tap)) {
                    fprintf(stderr, "FAIL: un-elided node %d (%s) overwrites tap[%d]!\n", p, ggml_op_name(n->op), v);
                    ok = false;
                }
            }
        }
    }
    for (size_t a = 0; a < dspark_taps.size(); ++a) {
        for (size_t c = a + 1; c < dspark_taps.size(); ++c) {
            if (ggml_ink2_plan_detail::ranges_overlap(t_layer_inp[dspark_taps[a]], t_layer_inp[dspark_taps[c]])) {
                fprintf(stderr, "FAIL: tap[%d] and tap[%d] buffers overlap!\n", dspark_taps[a], dspark_taps[c]);
                ok = false;
            }
        }
    }

    // Step 5: Also verify exact numerical equivalence on ALL 4 taps [5, 23, 41, 48] by running the
    // full 48-visit graph on CPU and checking the fused scalar kernel formulas at each tap anchor!
    // (Mark the direct inputs of our 4 tap anchors as OUTPUT so ggml_gallocr preserves them for inspection.)
    std::vector<const ggml_tensor *> tap_anchor_inputs;
    for (int v : dspark_taps) {
        auto ait = plan_run.anchors.find(t_layer_inp[v]);
        if (ait == plan_run.anchors.end()) continue;
        const auto & an = ait->second;
        if (an.kind == INK2_FUSE_CONVOLVE) {
            tap_anchor_inputs.push_back(an.conv_cur);
            tap_anchor_inputs.push_back(an.conv_res);
        } else if (an.kind == INK2_FUSE_MIX) {
            for (int m = 0; m < an.mix_M; ++m) tap_anchor_inputs.push_back(an.mix_states[m]);
        }
    }
    // Re-allocate with tap anchor inputs pinned so we can verify exact fused formula vs CPU tap output.
    // Free `allocr` first and clear buffer/data on graph compute tensors (leaving ctx_leaf intact!).
    ggml_gallocr_free(allocr);
    allocr = nullptr;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        t->buffer = nullptr;
        t->data   = nullptr;
    }
    for (const ggml_tensor * tin : tap_anchor_inputs) {
        if (tin) ggml_set_output(const_cast<ggml_tensor *>(tin));
    }
    ggml_gallocr_t allocr_val = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (!ggml_gallocr_alloc_graph(allocr_val, gf_alloc)) {
        fprintf(stderr, "FAIL: allocr_val failed\n");
        return false;
    }
    ggml_backend_graph_compute(cpu, b.gf);

    // Map tap visit -> physical/logical slot il whose ffn_post_conv produced it:
    // visit 5 -> il 4; visit 23 -> pass 1 ip=10 -> il = 24 + 0*12 + (10-6) = 28;
    // visit 41 -> pass 2 ip=16 -> il = 24 + 1*12 + (16-6) = 46.
    const std::unordered_map<int, int> tap_conv_il = { { 5, 4 }, { 23, 28 }, { 41, 46 } };
    for (int v : dspark_taps) {
        const ggml_tensor * tap = t_layer_inp[v];
        const auto & an = plan_run.anchors.at(tap);
        std::vector<float> ref(E * n_tokens, 0.0f);
        if (an.kind == INK2_FUSE_CONVOLVE) {
            const int il = tap_conv_il.at(v);
            const float * ci = (const float *) an.conv_cur->data;
            const float * cw = (const float *) an.conv_weight->data;
            const float * rs = (const float *) an.conv_res->data;
            const int64_t off_f = (2 * kv + E) * 3;
            for (int64_t c = 0; c < E; ++c) {
                float s0 = rs_init[il][off_f + c * 3 + 0];
                float s1 = rs_init[il][off_f + c * 3 + 1];
                float s2 = rs_init[il][off_f + c * 3 + 2];
                const float w0 = cw[c * 4 + 0], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const float s3 = ci[t * E + c];
                    const float y  = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
                    ref[t * E + c] = (s3 + y) * an.conv_scale + rs[t * E + c];
                    s0 = s1; s1 = s2; s2 = s3;
                }
            }
        } else {
            // tap[48]: INK2_FUSE_MIX (Q=1, has_norm=true)
            const int M = an.mix_M;
            const float * qp = (const float *) an.mix_query->data;
            const float * gp = (const float *) an.mix_norm_gamma[0]->data;
            for (int64_t t = 0; t < n_tokens; ++t) {
                std::vector<float> r_m(M), w_m(M);
                for (int m = 0; m < M; ++m) {
                    const float * xm = (const float *) an.mix_states[m]->data + t * E;
                    float sq = 0.0f, dot = 0.0f;
                    for (int64_t e = 0; e < E; ++e) {
                        sq  += xm[e] * xm[e];
                        dot += xm[e] * qp[e];
                    }
                    r_m[m] = 1.0f / std::sqrt(sq / (float) E + an.mix_rms_eps);
                    w_m[m] = r_m[m] * dot * an.mix_sm_scale;
                }
                float mx = *std::max_element(w_m.begin(), w_m.end());
                float sm = 0.0f;
                for (int m = 0; m < M; ++m) { w_m[m] = std::exp(w_m[m] - mx); sm += w_m[m]; }
                for (int m = 0; m < M; ++m) w_m[m] = (w_m[m] / sm) * r_m[m];
                float nsq = 0.0f;
                for (int64_t e = 0; e < E; ++e) {
                    float acc = 0.0f;
                    for (int m = 0; m < M; ++m) {
                        acc += ((const float *) an.mix_states[m]->data)[t * E + e] * w_m[m];
                    }
                    ref[t * E + e] = acc;
                    nsq += acc * acc;
                }
                const float inv_r = 1.0f / std::sqrt(nsq / (float) E + an.mix_norm_eps);
                for (int64_t e = 0; e < E; ++e) ref[t * E + e] *= inv_r * gp[e];
            }
        }
        float md = 0.0f;
        const float * got = (const float *) tap->data;
        for (int64_t i = 0; i < E * n_tokens; ++i) {
            if (!std::isfinite(got[i])) {
                fprintf(stderr, "FAIL: tap[%d] contains non-finite value at idx=%lld\n", v, (long long) i);
                ok = false;
                break;
            }
            md = std::max(md, std::fabs(got[i] - ref[i]));
        }
        if (md > 1e-5f) {
            fprintf(stderr, "FAIL: tap[%d] fused-vs-CPU max_abs_diff=%g > 1e-5\n", v, md);
            ok = false;
        } else {
            printf("  PASS tap[%2d] (%s) materialized, 0-clobber, max_abs_diff=%.3e\n",
                   v, an.kind == INK2_FUSE_MIX ? "INK2_FUSE_MIX+norm" : "INK2_FUSE_CONVOLVE+res", md);
        }
    }

    // Step 6: Negative guard check — if an internal node inside CONVOLVE (scale_n of tap[5]) or
    // inside MIX (mm2 of tap[48]) is flagged OUTPUT, verify_chain_closed MUST keep it un-elided!
    {
        const ggml_tensor * tap5_scale = t_layer_inp[5]->src[1]; // ffn_post_conv scale_n
        const ggml_tensor * tap48_rn   = t_layer_inp[48]->src[0]; // output_norm RMS_NORM
        ggml_set_output(const_cast<ggml_tensor *>(tap5_scale));
        ggml_set_output(const_cast<ggml_tensor *>(tap48_rn));
        ggml_cuda_ink2_plan plan_guard;
        ggml_ink2_fuse_plan_build(b.gf, plan_guard, /*check_addresses=*/false);
        if (plan_guard.skip.count(tap5_scale) || plan_guard.skip.count(tap48_rn)) {
            fprintf(stderr, "FAIL: OUTPUT-flagged internal node was elided into plan_guard.skip!\n");
            ok = false;
        }
        for (int v : dspark_taps) {
            if (plan_guard.skip.count(t_layer_inp[v])) {
                fprintf(stderr, "FAIL: tap[%d] elided in plan_guard!\n", v);
                ok = false;
            }
        }
        printf("  PASS internal OUTPUT-flag guard (0 elided outputs)\n");
    }

    ggml_gallocr_free(allocr_val);
    if (allocr) ggml_gallocr_free(allocr);
    ggml_backend_buffer_free(leaf_buf);
    ggml_backend_free(cpu);
    ggml_free(ctx_leaf);
    ggml_free(ctx);
    return ok;
}

// ====================================================================================================
// Test 4: Exact Inkling-2-Mini (E=2304, 48 visits) split-input copy lifetime & Pass 6 C7R guard test!
// Models ggml_backend_sched_split_graph host->GPU split-input copies (GGML_OP_NONE, flags == 0,
// 128-byte HIP alignment, allocated at split start & freed by ggml_gallocr after last original consumer).
// Verifies BOTH:
//   (a) Normal path (add_alloc_dep enabled): 0 clobbers, 0 self-aliases, 48/48 direct RS elisions survive;
//   (b) Negative fail-closed path (omit_rs_alloc_dep=true): gallocr overwrites ROCm0#s_copy_main#0 in visit 47
//       and Pass 6 MUST catch it, fall back to conv_past (rs_elided == 47), and still yield 0 clobbers!
// ====================================================================================================
static bool test_split_input_copy_lifetime_and_pass6_guard(
        int64_t n_tokens, int64_t n_kv, int64_t n_rs_seq, ggml_type kv_type, bool omit_rs_alloc_dep) {
    printf("[test_split_input] n_tokens=%lld n_kv=%lld n_rs_seq=%lld kv_type=%s omit_rs_dep=%d ...\n",
           (long long) n_tokens, (long long) n_kv, (long long) n_rs_seq,
           ggml_type_name(kv_type), (int) omit_rs_alloc_dep);

    const size_t ctx_size = 256ull * 1024 * 1024;
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params ip = { ctx_size, mem.data(), /*no_alloc=*/true };
    ggml_context * ctx = ggml_init(ip);
    ggml_init_params ip_w = { 32ull * 1024 * 1024, nullptr, /*no_alloc=*/true };
    ggml_context * ctx_w = ggml_init(ip_w);
    if (!ctx || !ctx_w) return false;

    ink2_graph_builder b;
    b.ctx        = ctx;
    b.gf         = ggml_new_graph_custom(ctx, 65536, false);
    b.E          = 2304;
    b.nh         = 24;
    b.nk         = 8;
    b.hd         = 128;
    b.nr         = 16;
    b.extent     = 1024;
    b.n_kv       = n_kv;
    b.gate_rank  = 64;
    b.n_expert   = 128;
    b.n_exp_used = 8;
    b.n_ff_exp   = 1152;
    b.n_tokens   = n_tokens;
    b.n_rs_seq   = n_rs_seq;
    b.kv_type    = kv_type;

    const int64_t E = b.E, nh = b.nh, nk = b.nk, hd = b.hd, kv = nk * hd, nr = b.nr;
    const int64_t sconv_ch = 2 * kv + 2 * E;
    const int64_t rs_rows  = std::max<int64_t>(1, n_rs_seq + 1);
    const bool use_chunked_full = (n_tokens > 32);

    // Pre-allocated weights & persistent caches (non-null data, NOT managed by gallocr)
    auto * w_norm    = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, E);
    auto * w_q       = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, nh * hd);
    auto * w_k       = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, kv);
    auto * w_v       = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, kv);
    auto * w_o       = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, nh * hd, E);
    auto * w_gate    = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, nh * hd);
    auto * w_rel     = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, nh * nr);
    auto * w_rel_b   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, nr, b.extent);
    auto * w_q_clip  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, hd, nh);
    auto * w_r_clip  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, nr, nh);
    auto * w_sink    = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, nh);
    auto * w_k_conv  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, b.kernel, kv);
    auto * w_v_conv  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, b.kernel, kv);
    auto * w_kc_proj = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, b.kernel * nk);
    auto * w_vc_proj = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, b.kernel * nk);
    auto * w_ap_conv = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, b.kernel, E);
    auto * w_fp_conv = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, b.kernel, E);
    auto * w_ar_q1   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, 1);
    auto * w_ar_q3   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, 3);
    auto * w_fr_q    = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, E);
    auto * w_router  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, b.n_expert);
    auto * w_exp_b   = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, b.n_expert);
    auto * w_gu      = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, E, 2 * b.n_ff_exp, b.n_expert);
    auto * w_down    = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, b.n_ff_exp, E, b.n_expert);
    auto * w_msg_q   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, 4);
    auto * w_cd      = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, 2 * E, b.gate_rank);
    auto * w_cg      = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, b.gate_rank, E);
    auto * w_cf      = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, b.gate_rank, E);
    auto * w_out     = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, 201024);
    auto * w_embd    = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, 201024);

    std::vector<ggml_tensor *> rs_states(48), k_caches(48), v_caches(48);
    for (int il = 0; il < 48; ++il) {
        rs_states[il] = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, (b.kernel - 1) * sconv_ch, rs_rows);
        k_caches[il]  = ggml_new_tensor_2d(ctx_w, kv_type, kv, b.n_kv);
        v_caches[il]  = ggml_new_tensor_2d(ctx_w, kv_type, kv, b.n_kv);
    }
    uintptr_t w_addr = 0x700000000000ull;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_w); t != nullptr; t = ggml_get_next_tensor(ctx_w, t)) {
        t->data = (void *) w_addr;
        w_addr += (ggml_nbytes(t) + 4095) & ~size_t(4095);
    }

    // Split-input copies in exact Inkling-2-Mini first-use order (GGML_OP_NONE, flags == 0, buffer == NULL!)
    auto make_split_copy = [&](ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, const char * name) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);
        ggml_set_name(t, name);
        return t;
    };
    auto * inp_tokens   = make_split_copy(GGML_TYPE_I32, n_tokens, 1, 1, 1, "ROCm0#inp_tokens#0");
    auto * inp_pos      = make_split_copy(GGML_TYPE_I32, n_tokens, 1, 1, 1, "ROCm0#inp_pos#0");
    auto * rs_main      = make_split_copy(GGML_TYPE_I32, 1, 1, 1, 1, "ROCm0#s_copy_main#0");
    auto * dist_swa     = make_split_copy(GGML_TYPE_I32, n_kv, n_tokens, 1, 1, "ROCm0#dist_swa#0");
    auto * kq_mask_swa  = make_split_copy(GGML_TYPE_F16, n_kv, n_tokens, 1, 1, "ROCm0#kq_mask_swa#0");
    auto * k_idxs_swa   = make_split_copy(GGML_TYPE_I64, n_tokens, 1, 1, 1, "ROCm0#k_idxs_swa#0");
    auto * dist_full    = make_split_copy(GGML_TYPE_I32, n_kv, n_tokens, 1, 1, "ROCm0#dist_full#0");
    auto * kq_mask_full = make_split_copy(GGML_TYPE_F16, n_kv, n_tokens, 1, 1, "ROCm0#kq_mask_full#0");
    auto * k_idxs_full  = make_split_copy(GGML_TYPE_I64, n_tokens, 1, 1, 1, "ROCm0#k_idxs_full#0");
    auto * out_ids      = make_split_copy(GGML_TYPE_I32, 1, 1, 1, 1, "ROCm0#inp_out_ids#0");
    auto * self_rows    = make_split_copy(GGML_TYPE_I32, n_tokens, 1, 1, 1, "ROCm0#attn_inp_rows#0");
    std::vector<ggml_tensor *> split_copies = {
        inp_tokens, inp_pos, rs_main, dist_swa, kq_mask_swa, k_idxs_swa,
        dist_full, kq_mask_full, k_idxs_full, out_ids
    };
    if (use_chunked_full) split_copies.push_back(self_rows);

    ggml_tensor * cur = b.build_norm(ggml_get_rows(ctx, w_embd, inp_tokens), w_norm);
    ggml_tensor * tau = ggml_scale_bias(ctx, ggml_cast(ctx, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx, ggml_clamp(ctx, ggml_scale(ctx, tau, 1.0f / 8192.0f), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx, ggml_scale_bias(ctx, tau, 0.1f, 1.0f), 1, 1, n_tokens);
    ggml_build_forward_expand(b.gf, tau);

    ggml_tensor * last_gr = nullptr;
    auto build_visit = [&](int il, int ip_idx, ggml_tensor * c_in, std::vector<ggml_tensor *> & blocks, ggml_tensor * messages) -> ggml_tensor * {
        const bool swa = ((ip_idx % 6) != 5);
        auto message = [&](int c) {
            auto * v = ggml_view_2d(ctx, messages, E, n_tokens, messages->nb[2], c * messages->nb[1]);
            return ggml_is_contiguous(v) ? v : ggml_cont(ctx, v);
        };
        auto * state  = rs_states[il];
        auto * states = ggml_reshape_2d(ctx, state, (b.kernel - 1) * sconv_ch, state->ne[1]);
        auto * state_zero = ggml_view_1d(ctx, states, (b.kernel - 1) * sconv_ch, 0);
        ggml_build_forward_expand(b.gf, ggml_scale_inplace(ctx, state_zero, 0));
        auto * gr = ggml_get_rows(ctx, states, rs_main);
        ggml_build_forward_expand(b.gf, gr);
        last_gr = gr;
        auto * history = ggml_reshape_3d(ctx, gr, b.kernel - 1, sconv_ch, 1);

        auto * residual = c_in;
        ggml_tensor * inputs[3] = { c_in, c_in, c_in };
        if (ip_idx > 0) {
            auto * mixed = b.mix(blocks, c_in, swa ? w_ar_q1 : w_ar_q3);
            if (swa) {
                auto * v = ggml_view_2d(ctx, mixed, E, n_tokens, mixed->nb[2], 0);
                inputs[0] = inputs[1] = inputs[2] = ggml_is_contiguous(v) ? v : ggml_cont(ctx, v);
            } else {
                for (int j = 0; j < 3; ++j) {
                    auto * v = ggml_view_2d(ctx, mixed, E, n_tokens, mixed->nb[2], j * mixed->nb[1]);
                    inputs[j] = ggml_is_contiguous(v) ? v : ggml_cont(ctx, v);
                }
            }
        }
        if (messages) {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = b.control(inputs[j], message(j), w_cd, w_cg, w_cf);
                ggml_build_forward_expand(b.gf, inputs[j]);
            }
        }
        if (swa && messages) {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = b.build_norm(inputs[j], w_norm);
                ggml_build_forward_expand(b.gf, inputs[j]);
            }
        } else if (swa) {
            inputs[0] = b.build_norm(inputs[0], w_norm);
            inputs[1] = inputs[2] = inputs[0];
        } else {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = b.build_norm(inputs[j], w_norm);
                ggml_build_forward_expand(b.gf, inputs[j]);
            }
        }

        auto * q = ggml_mul_mat(ctx, w_q, inputs[0]);
        auto * k = b.convolve(ggml_mul_mat(ctx, w_k, inputs[1]), w_k_conv,
                              swa ? nullptr : ggml_mul_mat(ctx, w_kc_proj, inputs[1]), state, history, 0, 1);
        auto * v = b.convolve(ggml_mul_mat(ctx, w_v, inputs[2]), w_v_conv,
                              swa ? nullptr : ggml_mul_mat(ctx, w_vc_proj, inputs[2]), state, history, kv, 1);
        auto * r = ggml_mul_mat(ctx, w_rel, inputs[0]);

        q = b.clip(ggml_reshape_3d(ctx, q, hd, nh, n_tokens), w_q_clip, b.qk_clip);
        k = b.clip(ggml_reshape_3d(ctx, k, hd, nk, n_tokens), nullptr, b.qk_clip);
        v = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, v, hd, nk, n_tokens), b.rms_eps);
        r = b.clip(ggml_reshape_3d(ctx, r, nr, nh, n_tokens), w_r_clip, b.rel_clip);
        if (!swa) {
            q = ggml_mul(ctx, q, tau);
            r = ggml_mul(ctx, r, tau);
        }

        auto * sinks = ggml_mul_mat(ctx, w_sink, inputs[0]);
        auto * table = ggml_mul_mat(ctx, ggml_pad(ctx, w_rel_b, 0, 1, 0, 0), r);
        table = ggml_sub(ctx, table, ggml_reshape_3d(ctx, sinks, 1, nh, n_tokens));
        table = ggml_cont(ctx, ggml_permute(ctx, table, 1, 0, 2, 3));

        ggml_tensor * mask = swa ? kq_mask_swa : kq_mask_full;
        ggml_tensor * dist = swa ? dist_swa : dist_full;
        ggml_tensor * fa_mask = nullptr;
        if (!use_chunked_full || swa) {
            auto * bias = ggml_get_rows(ctx, table, dist);
            bias = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, bias, nh, b.n_kv, n_tokens, 1), 2, 0, 1, 3));
            fa_mask = ggml_cast(ctx, ggml_add(ctx, bias, ggml_cast(ctx, mask, GGML_TYPE_F32)), GGML_TYPE_F16);
        } else {
            const int64_t n_rows = std::max<int64_t>(32, (n_tokens + 31) / 32);
            ggml_tensor * rel_pos = ggml_cont(ctx, dist);
            fa_mask = ggml_repeat_4d(ctx, mask, b.n_kv, n_tokens, nh, 1);
            for (int64_t i0 = 0; i0 < n_tokens; i0 += n_rows) {
                const int64_t n = std::min(n_rows, n_tokens - i0);
                auto * bc = ggml_view_4d(ctx, table, nh, table->ne[1], n, 1, table->nb[1], table->nb[2], n_tokens * table->nb[2], i0 * table->nb[2]);
                auto * pc = ggml_view_3d(ctx, rel_pos, b.n_kv, n, 1, rel_pos->nb[1], n_tokens * rel_pos->nb[1], i0 * rel_pos->nb[1]);
                auto * mc = ggml_view_4d(ctx, mask, b.n_kv, n, 1, 1, mask->nb[1], mask->nb[2], mask->nb[3], i0 * mask->nb[1]);
                auto * cb = ggml_add(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_get_rows(ctx, bc, pc), 2, 0, 1, 3)), ggml_cast(ctx, mc, GGML_TYPE_F32));
                fa_mask = ggml_set_rows(ctx, fa_mask, cb, ggml_view_1d(ctx, self_rows, n, i0 * ggml_element_size(self_rows)));
                ggml_build_forward_expand(b.gf, fa_mask);
            }
        }
        if (!b.zero_sinks) b.zero_sinks = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh), 0.0f);

        auto * k_sr = ggml_set_rows(ctx, k_caches[il], ggml_view_2d(ctx, k, kv, n_tokens, k->nb[2], 0), swa ? k_idxs_swa : k_idxs_full);
        auto * v_sr = ggml_set_rows(ctx, v_caches[il], ggml_view_2d(ctx, v, kv, n_tokens, v->nb[2], 0), swa ? k_idxs_swa : k_idxs_full);
        ggml_build_forward_expand(b.gf, k_sr);
        ggml_build_forward_expand(b.gf, v_sr);

        auto * fa = ggml_flash_attn_ext(ctx,
            ggml_permute(ctx, q, 0, 2, 1, 3),
            ggml_permute(ctx, ggml_reshape_3d(ctx, k_caches[il], hd, nk, b.n_kv), 0, 2, 1, 3),
            ggml_permute(ctx, ggml_reshape_3d(ctx, v_caches[il], hd, nk, b.n_kv), 0, 2, 1, 3),
            fa_mask, 1.0f / sqrtf((float) hd), 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(fa, b.zero_sinks);
        auto * co = ggml_reshape_2d(ctx, fa, nh * hd, n_tokens);
        co = ggml_mul(ctx, co, ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_gate, inputs[0])));
        co = b.convolve(ggml_mul_mat(ctx, w_o, co), w_ap_conv, nullptr, state, history, 2 * kv, 1);
        if ((uint32_t) ip_idx % b.block_size == 0) {
            blocks.push_back(residual);
        } else {
            co = ggml_add(ctx, residual, co);
        }

        residual = co;
        co = ggml_reshape_2d(ctx, b.mix(blocks, co, w_fr_q), E, n_tokens);
        if (messages) co = b.control(co, message(3), w_cd, w_cg, w_cf);
        co = b.build_norm(co, w_norm);
        co = b.build_moe_situ(co, w_router, w_exp_b, w_gu, w_down);
        co = b.convolve(co, w_fp_conv, nullptr, state, history, 2 * kv + E, 1);
        co = ggml_add(ctx, residual, co);
        return co;
    };

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < 6; ++il) cur = build_visit(il, il, cur, blocks, nullptr);
    ggml_tensor * prelude = cur;
    const auto prelude_blocks = blocks;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur      = prelude;
            blocks   = prelude_blocks;
        }
        for (int ip_idx = 6; ip_idx < 18; ++ip_idx) {
            const int il = (pass == 0) ? ip_idx : (24 + (pass - 1) * 12 + (ip_idx - 6));
            cur = (pass == 0) ? build_visit(il, ip_idx, cur, blocks, nullptr)
                              : build_visit(il, ip_idx, cur, blocks, b.mix(bank, bank_out, w_msg_q));
        }
    }
    for (int il = 18; il < 24; ++il) cur = build_visit(il, il, cur, blocks, nullptr);
    cur = b.build_norm(ggml_reshape_2d(ctx, b.mix(blocks, cur, w_fr_q), E, n_tokens), w_norm);
    cur = ggml_get_rows(ctx, cur, out_ids);
    cur = ggml_mul_mat(ctx, w_out, cur);
    cur = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f / 30.0f)), 30.0f);
    ggml_set_output(cur);
    ggml_build_forward_expand(b.gf, cur);

    // Phase A: graph_optimize (check_addresses=false)
    ggml_cuda_ink2_plan plan_opt;
    ggml_ink2_fuse_plan_build(b.gf, plan_opt, /*check_addresses=*/false);

    // Verify split-input copy rs_main IS present in keep_live of fused convolves!
    bool ok = true;
    int rs_kl_count = 0;
    for (const auto & kvp : plan_opt.anchors) {
        if (kvp.second.kind == INK2_FUSE_CONVOLVE) {
            for (ggml_tensor * kl : kvp.second.keep_live) {
                if (kl == rs_main) rs_kl_count++;
            }
        }
    }
    if (rs_kl_count != 192) {
        fprintf(stderr, "FAIL: expected rs_main in keep_live of all 192 CONVOLVEs, got %d\n", rs_kl_count);
        ok = false;
    }

    // Build allocation graph mirroring ggml_backend_sched_alloc_graph + ggml_backend_cuda_graph_optimize
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
    for (const auto & kvp : plan_opt.anchors) {
        auto & vec = alloc_deps[kvp.second.dst];
        for (ggml_tensor * kl : kvp.second.keep_live) {
            if (omit_rs_alloc_dep && kl == rs_main) continue;
            if (kl != nullptr && kl->buffer == nullptr && kl->data == nullptr &&
                (kl->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0 &&
                std::find(vec.begin(), vec.end(), kl) == vec.end()) {
                vec.push_back(kl);
            }
        }
        for (const ggml_tensor * ew : kvp.second.extra_writes) {
            if (ew != nullptr && ew->view_src == nullptr && ew->buffer == nullptr && ew->data == nullptr &&
                (ew->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0) {
                ggml_tensor * ewm = const_cast<ggml_tensor *>(ew);
                if (std::find(vec.begin(), vec.end(), ewm) == vec.end()) vec.push_back(ewm);
            }
        }
    }
    ggml_cgraph * gf_alloc = ggml_new_graph_custom(ctx, b.gf->n_nodes + 32768, false);
    for (ggml_tensor * sc : split_copies) {
        gf_alloc->nodes[gf_alloc->n_nodes++] = sc;
    }
    for (int i = 0; i < b.gf->n_nodes; ++i) {
        ggml_tensor * node = b.gf->nodes[i];
        gf_alloc->nodes[gf_alloc->n_nodes++] = node;
        auto dit = alloc_deps.find(node);
        if (dit != alloc_deps.end()) {
            const auto & keep = dit->second;
            for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                ggml_tensor * dep = ggml_view_tensor(ctx, keep[k]);
                for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); ++s) dep->src[s] = keep[k + s];
                gf_alloc->nodes[gf_alloc->n_nodes++] = dep;
            }
        }
    }

    // Use exact HIP 128-byte alignment (ggml_backend_cuda_buffer_type_get_alignment == 128)
    static ggml_backend_buffer_type hip_align_buft;
    static ggml_backend_buffer_type_i hip_align_iface;
    hip_align_buft = *ggml_backend_cpu_buffer_type();
    hip_align_iface = hip_align_buft.iface;
    hip_align_iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return 128; };
    hip_align_buft.iface = hip_align_iface;

    ggml_gallocr_t allocr = ggml_gallocr_new(&hip_align_buft);
    if (!ggml_gallocr_alloc_graph(allocr, gf_alloc)) {
        fprintf(stderr, "FAIL: ggml_gallocr_alloc_graph failed\n");
        ok = false;
    }

    // Phase B: graph_compute (check_addresses=true)
    ggml_cuda_ink2_plan plan_run;
    ggml_ink2_fuse_plan_build(b.gf, plan_run, /*check_addresses=*/true);

    // Exhaustive ground-truth memory hazard audit across every executed node & fused anchor!
    std::unordered_map<const ggml_tensor *, int> actual_prod_pos;
    for (int i = 0; i < b.gf->n_nodes; ++i) {
        const ggml_tensor * n = b.gf->nodes[i];
        if (!n) continue;
        auto ait = plan_run.anchors.find(n);
        if (ait != plan_run.anchors.end()) {
            actual_prod_pos[ait->second.dst] = i;
            for (const ggml_tensor * ew : ait->second.extra_writes) actual_prod_pos[ew] = i;
        } else if (!plan_run.skip.count(n) && !is_noop(n)) {
            actual_prod_pos[n] = i;
        }
    }

    struct write_ev { int pos; const ggml_tensor * t; };
    std::vector<write_ev> writes;
    int n_clobbers = 0;
    int n_self_alias = 0;
    for (int i = 0; i < b.gf->n_nodes; ++i) {
        const ggml_tensor * n = b.gf->nodes[i];
        if (!n || is_noop(n) || ggml_nelements(n) == 0 || plan_run.skip.count(n)) continue;
        auto ait = plan_run.anchors.find(n);
        if (ait != plan_run.anchors.end()) {
            const auto & an = ait->second;
            std::vector<const ggml_tensor *> reads;
            auto add_r = [&](const ggml_tensor * t) { if (t) reads.push_back(t); };
            switch (an.kind) {
                case INK2_FUSE_SITU: add_r(an.situ_gate); add_r(an.situ_up); break;
                case INK2_FUSE_CLIP: add_r(an.clip_in); add_r(an.clip_scale); add_r(an.clip_tau); break;
                case INK2_FUSE_REL_BIAS_FA_MASK:
                    add_r(an.rb_rel_bias); add_r(an.rb_r); add_r(an.rb_sinks);
                    add_r(an.rb_distances); add_r(an.rb_mask);
                    add_r(an.rb_r_scale); add_r(an.rb_r_tau); break;
                case INK2_FUSE_CONVOLVE:
                    add_r(an.conv_cur);
                    if (an.conv_rs_get_rows) { add_r(an.conv_state_buf); add_r(an.conv_rs_idxs); }
                    else { add_r(an.conv_past); }
                    add_r(an.conv_weight); add_r(an.conv_dynamic);
                    add_r(an.conv_res); add_r(an.conv_kv_idxs); break;
                case INK2_FUSE_MIX:
                    for (int m = 0; m < an.mix_M; ++m) add_r(an.mix_states[m]);
                    add_r(an.mix_query);
                    if (an.mix_has_norm) for (int j = 0; j < an.mix_n_norm_outs; ++j) add_r(an.mix_norm_gamma[j]);
                    break;
                case INK2_FUSE_CONTROL:
                case INK2_FUSE_CONTROL_3X:
                    for (int c = 0; c < an.ctrl_count; ++c) {
                        add_r(an.ctrl[c].cur); add_r(an.ctrl[c].msg);
                        add_r(an.ctrl[c].w_down); add_r(an.ctrl[c].w_gain); add_r(an.ctrl[c].w_forget);
                    } break;
                case INK2_FUSE_RMS_NORM_3X:
                    for (int j = 0; j < 3; ++j) { add_r(an.rn3_x[j]); add_r(an.rn3_gamma[j]); }
                    break;
                default: break;
            }
            for (const ggml_tensor * t : reads) {
                const ggml_tensor * root = t;
                while (root->view_src) root = root->view_src;
                const int ppos = actual_prod_pos.count(root) ? actual_prod_pos[root] : -1;
                for (const auto & we : writes) {
                    if (we.pos <= ppos) continue;
                    if (ggml_ink2_plan_detail::ranges_overlap(we.t, t)) {
                        if (an.kind == INK2_FUSE_CONVOLVE && t == an.conv_state_buf) continue;
                        fprintf(stderr, "FAIL: CLOBBER at anchor pos=%d kind=%d input=%s overwritten by pos=%d!\n",
                                i, (int) an.kind, t->name, we.pos);
                        n_clobbers++;
                        break;
                    }
                }
                if (ggml_ink2_plan_detail::ranges_overlap(an.dst, t)) {
                    if (!(an.kind == INK2_FUSE_CLIP && t == an.clip_in && an.dst->data == t->data)) {
                        fprintf(stderr, "FAIL: SELF-ALIAS at anchor pos=%d kind=%d input=%s!\n", i, (int) an.kind, t->name);
                        n_self_alias++;
                    }
                }
            }
            writes.push_back({ i, an.dst });
            for (const ggml_tensor * ew : an.extra_writes) writes.push_back({ i, ew });
        } else {
            const ggml_tensor * w = (n->op == GGML_OP_CPY && n->src[1] && n->src[1] != n) ? n->src[1] : n;
            writes.push_back({ i, w });
        }
    }

    if (n_clobbers != 0 || n_self_alias != 0) {
        ok = false;
    }
    if (!omit_rs_alloc_dep) {
        if (plan_run.n_unsafe != 0 || plan_run.n_conv_rs_elided != 48 ||
            plan_run.anchors.size() != plan_opt.anchors.size()) {
            fprintf(stderr, "FAIL: normal split-input path expected unsafe=0 rs_elided=48 anchors=%zu, got unsafe=%d rs_elided=%d anchors=%zu\n",
                    plan_opt.anchors.size(), plan_run.n_unsafe, plan_run.n_conv_rs_elided, plan_run.anchors.size());
            ok = false;
        }
    } else {
        // Negative fail-closed test: without add_alloc_dep on rs_main, gallocr overwrites rs_main in visit 47
        // and Pass 6 MUST catch it, leaving visit 47's last_gr un-elided (rs_elided == 47) with 0 clobbers!
        if (plan_run.n_conv_rs_elided != 47 || plan_run.skip.count(last_gr) != 0) {
            fprintf(stderr, "FAIL: fail-closed Pass 6 guard expected rs_elided=47 and last_gr un-elided, got rs_elided=%d last_gr_skipped=%zu\n",
                    plan_run.n_conv_rs_elided, plan_run.skip.count(last_gr));
            ok = false;
        }
    }
    printf("  %s anchors=%zu unsafe=%d rs_elided=%d clobbers=%d self_alias=%d\n",
           ok ? "PASS" : "FAIL", plan_run.anchors.size(), plan_run.n_unsafe,
           plan_run.n_conv_rs_elided, n_clobbers, n_self_alias);

    ggml_gallocr_free(allocr);
    ggml_free(ctx_w);
    ggml_free(ctx);
    return ok;
}

// CPU math & scheduling-bijection parity tests for:
// 1. INK2-MMVQ-CDNA2-MOE-PACKED-WPR-V2 (vdr4 half-wave + rem=4 tail, qk256 rem=1 tail, iq2_xxs shift-extract)
// 2. k_ink2_mix (512T wave-parallel Phase 1 + float4 single-pass reg-norm Phase 2) & k_ink2_ctrl T-tiled kernels
static bool test_packed_wpr_moe_and_vec_dot_parity() {
    printf("[test_packed_wpr_moe_and_vec_dot_parity]\n");
    std::mt19937 rng(20261201u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool ok = true;

    // 1a. Verify iq2_xxs register byte extraction (q2 >> (4*k0)) & 0xFFu == aux8[k0/2] across 10k random words.
    for (int i = 0; i < 10000; ++i) {
        const uint32_t q2 = rng();
        uint8_t aux8[4];
        std::memcpy(aux8, &q2, 4);
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint32_t got = (q2 >> (4 * k0)) & 0xFFu;
            const uint32_t ref = aux8[k0 / 2];
            if (got != ref) {
                fprintf(stderr, "FAIL: iq2_xxs byte extract mismatch q2=0x%08x k0=%d got=%u ref=%u\n", q2, k0, got, ref);
                return false;
            }
        }
    }

    // 1b. Verify mul_mat_vec_q_lowquant_wpr_moe_vdr4 exact (row, block) bijection & dot parity for K=1024, 1152, 2176.
    for (const int K : { 1024, 1152, 2176 }) {
        const int blocks = K / 32;
        const int rem    = blocks % 32;
        const int kfull  = blocks - rem;
        for (const int nrows : { 18, 64, 2304 }) {
            const int n_ctas = (nrows + 15) / 16;
            std::vector<int> visits((size_t) nrows * blocks, 0);
            std::vector<float> mat((size_t) nrows * blocks);
            std::vector<float> vec((size_t) blocks);
            for (float & v : mat) v = dist(rng);
            for (float & v : vec) v = dist(rng);
            std::vector<float> out((size_t) nrows, -999.0f);

            for (int bx = 0; bx < n_ctas; ++bx) {
                const int row_cta = 16 * bx;
                float s_tail[16] = { 0.0f };
                if (rem == 4) {
                    for (int lane = 0; lane < 64; ++lane) {
                        const int r_tail = lane >> 2;
                        const int sub4   = lane & 3;
                        const int kbx_t  = kfull + sub4;
                        if (row_cta + r_tail < nrows) {
                            visits[(size_t) (row_cta + r_tail) * blocks + kbx_t]++;
                            s_tail[r_tail] += mat[(size_t) (row_cta + r_tail) * blocks + kbx_t] * vec[kbx_t];
                        }
                    }
                }
                for (int warp = 0; warp < 4; ++warp) {
                    float sum01[2] = { 0.0f, 0.0f };
                    float sum23[2] = { 0.0f, 0.0f };
                    for (int lane = 0; lane < 64; ++lane) {
                        const int half  = lane >> 5;
                        const int sub32 = lane & 31;
                        const int r01   = row_cta + 4 * warp + half;
                        const int r23   = row_cta + 4 * warp + 2 + half;
                        if (r01 < nrows) {
                            for (int kbx = sub32; kbx < kfull; kbx += 32) {
                                visits[(size_t) r01 * blocks + kbx]++;
                                sum01[half] += mat[(size_t) r01 * blocks + kbx] * vec[kbx];
                                if (r23 < nrows) {
                                    visits[(size_t) r23 * blocks + kbx]++;
                                    sum23[half] += mat[(size_t) r23 * blocks + kbx] * vec[kbx];
                                }
                            }
                        }
                    }
                    for (int half = 0; half < 2; ++half) {
                        const int r01 = row_cta + 4 * warp + half;
                        const int r23 = row_cta + 4 * warp + 2 + half;
                        const float t01 = (rem == 4) ? s_tail[4 * warp + half] : 0.0f;
                        const float t23 = (rem == 4) ? s_tail[4 * warp + 2 + half] : 0.0f;
                        if (r01 < nrows) out[r01] = sum01[half] + t01;
                        if (r23 < nrows) out[r23] = sum23[half] + t23;
                    }
                }
            }
            float max_err = 0.0f;
            for (int r = 0; r < nrows; ++r) {
                double ref = 0.0;
                for (int b = 0; b < blocks; ++b) {
                    if (visits[(size_t) r * blocks + b] != 1) {
                        fprintf(stderr, "FAIL: vdr4 visit count != 1 (K=%d nrows=%d r=%d b=%d got=%d)\n",
                                K, nrows, r, b, visits[(size_t) r * blocks + b]);
                        return false;
                    }
                    ref += (double) mat[(size_t) r * blocks + b] * (double) vec[b];
                }
                max_err = std::max(max_err, std::fabs(out[r] - (float) ref));
            }
            if (max_err > 1e-4f) {
                fprintf(stderr, "FAIL: vdr4 parity K=%d nrows=%d max_err=%g\n", K, nrows, max_err);
                ok = false;
            }
        }
    }

    // 1c. Verify mul_mat_vec_q_lowquant_wpr_moe_qk256 exact (row, block, sub) bijection & parity for
    // both lpb=8 (IQ1_S/IQ2_*/IQ3_*/IQ4_XS, bpi=8) and lpb=16 (Q4_K/Q5_K, bpi=4) at K=2048, 2304, 4352.
    for (const int lpb : { 8, 16 }) {
        const int bpi = 64 / lpb;
        for (const int K : { 2048, 2304, 4352 }) {
            const int blocks = K / 256;
            const int rem    = blocks % bpi;
            const int kfull  = blocks - rem;
            for (const int nwarps : { 4, 8 }) {
                const int rpb = nwarps * 2;
                for (const int nrows : { 18, 64, 2304 }) {
                    const int n_ctas = (nrows + rpb - 1) / rpb;
                    std::vector<int> visits((size_t) nrows * blocks * lpb, 0);
                    std::vector<float> mat((size_t) nrows * blocks * lpb);
                    std::vector<float> vec((size_t) blocks * lpb);
                    for (float & v : mat) v = dist(rng);
                    for (float & v : vec) v = dist(rng);
                    std::vector<float> out((size_t) nrows, -999.0f);

                    for (int bx = 0; bx < n_ctas; ++bx) {
                        const int row_cta = rpb * bx;
                        std::vector<float> s_tail((size_t) rpb, 0.0f);
                        if (rem == 1) {
                            const int tail_warps = rpb / bpi;
                            for (int warp = 0; warp < tail_warps; ++warp) {
                                for (int lane = 0; lane < 64; ++lane) {
                                    const int r_tail = warp * bpi + (lane / lpb);
                                    const int sub    = lane & (lpb - 1);
                                    if (row_cta + r_tail < nrows) {
                                        const size_t idx = ((size_t) (row_cta + r_tail) * blocks + kfull) * lpb + sub;
                                        visits[idx]++;
                                        s_tail[r_tail] += mat[idx] * vec[(size_t) kfull * lpb + sub];
                                    }
                                }
                            }
                        }
                        for (int warp = 0; warp < nwarps; ++warp) {
                            const int row0 = row_cta + 2 * warp;
                            float s0 = 0.0f, s1 = 0.0f;
                            if (row0 < nrows) {
                                for (int lane = 0; lane < 64; ++lane) {
                                    const int kbx0 = lane / lpb;
                                    const int sub  = lane & (lpb - 1);
                                    for (int kbx = kbx0; kbx < kfull; kbx += bpi) {
                                        const size_t i0 = ((size_t) (row0 + 0) * blocks + kbx) * lpb + sub;
                                        const size_t i1 = ((size_t) (row0 + 1) * blocks + kbx) * lpb + sub;
                                        visits[i0]++;
                                        visits[i1]++;
                                        s0 += mat[i0] * vec[(size_t) kbx * lpb + sub];
                                        s1 += mat[i1] * vec[(size_t) kbx * lpb + sub];
                                    }
                                }
                                const float t0 = (rem == 1) ? s_tail[2 * warp + 0] : 0.0f;
                                const float t1 = (rem == 1) ? s_tail[2 * warp + 1] : 0.0f;
                                out[row0 + 0] = s0 + t0;
                                out[row0 + 1] = s1 + t1;
                            }
                        }
                    }
                    float max_err = 0.0f;
                    for (int r = 0; r < nrows; ++r) {
                        double ref = 0.0;
                        for (int b = 0; b < blocks * lpb; ++b) {
                            const size_t idx = (size_t) r * blocks * lpb + b;
                            if (visits[idx] != 1) {
                                fprintf(stderr, "FAIL: qk256 visit != 1 (lpb=%d K=%d nw=%d nrows=%d r=%d b=%d got=%d)\n",
                                        lpb, K, nwarps, nrows, r, b, visits[idx]);
                                return false;
                            }
                            ref += (double) mat[idx] * (double) vec[b];
                        }
                        max_err = std::max(max_err, std::fabs(out[r] - (float) ref));
                    }
                    if (max_err > 1e-4f) {
                        fprintf(stderr, "FAIL: qk256 parity lpb=%d K=%d nw=%d nrows=%d max_err=%g\n",
                                lpb, K, nwarps, nrows, max_err);
                        ok = false;
                    }
                }
            }
        }
    }

    // 2. Verify k_ink2_mix wave-parallel Phase 1 wpm partition covers all M in 1..8 cleanly for NWARPS=8 and 16.
    for (const int nwarps : { 8, 16 }) {
        for (int M = 1; M <= 8; ++M) {
            const int wpm = (M <= 1) ? nwarps : ((M <= 2) ? (nwarps / 2) : ((M <= 4) ? (nwarps / 4) : (nwarps / 8)));
            std::vector<int> m_waves(M, 0);
            for (int w = 0; w < nwarps; ++w) {
                const int m_self = w / wpm;
                const int sub_w  = w % wpm;
                if (m_self < M) {
                    if (sub_w < 0 || sub_w >= wpm) {
                        fprintf(stderr, "FAIL: k_ink2_mix sub_w OOB nwarps=%d M=%d w=%d\n", nwarps, M, w);
                        return false;
                    }
                    m_waves[m_self]++;
                }
            }
            for (int m = 0; m < M; ++m) {
                if (m_waves[m] != wpm) {
                    fprintf(stderr, "FAIL: k_ink2_mix m_waves[%d]=%d != wpm=%d (nwarps=%d M=%d)\n",
                            m, m_waves[m], wpm, nwarps, M);
                    return false;
                }
            }
        }
    }

    printf("  %s (iq2_xxs shift-extract + vdr4/qk256 packed-tail bijections + k_ink2_mix wave partition)\n",
           ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok &= test_full_48_visit_graph(1, 0, GGML_TYPE_F16,  1600);
    ok &= test_full_48_visit_graph(8, 7, GGML_TYPE_F16,  1600);
    ok &= test_full_48_visit_graph(1, 0, GGML_TYPE_Q8_0, 1700);
    ok &= test_full_48_visit_graph(8, 7, GGML_TYPE_Q8_0, 1700);
    ok &= test_numerical_parity(1, 0);
    ok &= test_numerical_parity(8, 7);
    ok &= test_numerical_parity(1, 7); // n_roll=8 > nt=1 edge case!
    ok &= test_dspark_taps_materialization(1, 7, GGML_TYPE_F16);
    ok &= test_dspark_taps_materialization(8, 7, GGML_TYPE_F16);
    ok &= test_dspark_taps_materialization(8, 7, GGML_TYPE_Q8_0);
    // Split-input copy (ROCm0#s_copy_main#0 / dist / kq_mask / k_idxs) lifetime + Pass 6 C7R fail-closed tests
    ok &= test_split_input_copy_lifetime_and_pass6_guard(1,   256, 0, GGML_TYPE_Q8_0, /*omit_rs_alloc_dep=*/false);
    ok &= test_split_input_copy_lifetime_and_pass6_guard(1,   32,  0, GGML_TYPE_F16,  /*omit_rs_alloc_dep=*/false);
    ok &= test_split_input_copy_lifetime_and_pass6_guard(8,   256, 7, GGML_TYPE_Q8_0, /*omit_rs_alloc_dep=*/false);
    ok &= test_split_input_copy_lifetime_and_pass6_guard(512, 512, 0, GGML_TYPE_Q8_0, /*omit_rs_alloc_dep=*/false);
    ok &= test_split_input_copy_lifetime_and_pass6_guard(1,   256, 0, GGML_TYPE_Q8_0, /*omit_rs_alloc_dep=*/true);
    ok &= test_split_input_copy_lifetime_and_pass6_guard(8,   256, 7, GGML_TYPE_Q8_0, /*omit_rs_alloc_dep=*/true);
    ok &= test_packed_wpr_moe_and_vec_dot_parity();

    if (!ok) {
        fprintf(stderr, "test-inkling2-fuse-plan: FAILED\n");
        return 1;
    }
    printf("test-inkling2-fuse-plan: ALL PASSED\n");
    return 0;
}
