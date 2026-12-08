// test-gdn-sublayer-plan.cpp: CPU-only host planner, C7R buffer-lifetime guard, and scalar equivalence
// unit test for C26-GDN-SUBLAYER (ggml/src/ggml-cuda/gdn-sublayer-plan.h).
// Runs 100% on CPU (zero GPU calls).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifndef GGML_GDN_SUBLAYER_PLAN_ONLY
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-model.h"
#endif

#include "../ggml/src/ggml-cuda/gdn-sublayer-plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <numeric>
#include <vector>

namespace {

static float f32_silu(float x) { return x / (1.0f + std::exp(-x)); }
static float f32_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static float f32_softplus(float x) { return (x > 20.0f) ? x : std::log(1.0f + std::exp(x)); }

struct sublayer_case {
    int64_t   S_v          = 128;
    int64_t   H_k          = 16;
    int64_t   H_v          = 48;
    int64_t   T            = 1;
    int64_t   B            = 1;
    int       K_state      = 1;
    int       K_conv       = 1;
    ggml_type state_type   = GGML_TYPE_F32;
    bool      sigmoid_z    = false;
    bool      padded_gates = false;
    bool      snap_inplace = false;
    bool      with_intervening = true;
    bool      inplace_conv = false;
    bool      inplace_state = false;
    bool      add_extra_ci_consumer = false;
};

struct built_graph {
    ggml_context * ctx   = nullptr;
    ggml_cgraph  * gf    = nullptr;
    ggml_tensor  * anchor = nullptr;
    ggml_tensor  * conv_st = nullptr;
    ggml_tensor  * qkv_mixed = nullptr;
    ggml_tensor  * conv_w = nullptr;
    ggml_tensor  * alpha_in = nullptr;
    ggml_tensor  * dt = nullptr;
    ggml_tensor  * a = nullptr;
    ggml_tensor  * beta_in = nullptr;
    ggml_tensor  * state_in = nullptr;
    ggml_tensor  * norm_w = nullptr;
    ggml_tensor  * z_in = nullptr;
    ggml_tensor  * conv_cache = nullptr;
    ggml_tensor  * ssm_cache = nullptr;
    ggml_tensor  * dummy_mid = nullptr;
    ggml_tensor  * extra_consumer = nullptr;
    int64_t        mem_size = 4;
    int64_t        kv_head  = 0;
};

// Build an exact qwen35.cpp / delta-net-base.cpp GDN sub-layer graph
static built_graph build_qwen35_sublayer(const sublayer_case & cfg) {
    built_graph g;
    const int64_t d_conv = 4;
    const int64_t nk     = d_conv - 1;
    const int64_t C      = 2 * cfg.H_k * cfg.S_v + cfg.H_v * cfg.S_v;
    const int64_t D      = cfg.S_v * cfg.S_v * cfg.H_v;
    g.mem_size           = std::max<int64_t>(cfg.B + 2, 4);
    g.kv_head            = 0;

    const size_t ctx_size = 256 * ggml_tensor_overhead() + ggml_graph_overhead();
    ggml_init_params ip = { ctx_size, nullptr, true };
    g.ctx = ggml_init(ip);
    g.gf  = ggml_new_graph(g.ctx);

    const int64_t pad = cfg.padded_gates ? 4 : 0;

    // Leaf inputs (representing weights & cache buffers)
    ggml_tensor * leaf_conv_st = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, nk * C, cfg.B);
    ggml_tensor * leaf_qkv     = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, C, cfg.T * cfg.B);
    ggml_tensor * leaf_alpha   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, cfg.H_v + pad, cfg.T * cfg.B);
    ggml_tensor * leaf_beta    = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, cfg.H_v + pad, cfg.T * cfg.B);
    ggml_tensor * leaf_state   = ggml_new_tensor_2d(g.ctx, cfg.state_type, D, cfg.B);
    ggml_tensor * leaf_z       = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, cfg.S_v * cfg.H_v + pad, cfg.T * cfg.B);

    g.conv_w   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d_conv, C);
    g.dt       = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, cfg.H_v);
    g.a        = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, cfg.H_v);
    g.norm_w   = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, cfg.S_v);
    g.conv_cache = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, nk * C, g.mem_size * std::max(cfg.K_conv, 1));
    g.ssm_cache  = ggml_new_tensor_2d(g.ctx, cfg.state_type, D, g.mem_size * std::max(cfg.K_state, 1));

    // Dynamic producers mimicking MUL_MAT / build_rs outputs (so gallocr manages their lifetimes)
    g.qkv_mixed = ggml_scale(g.ctx, leaf_qkv, 1.0f);
    ggml_tensor * qkv_3d = ggml_reshape_3d(g.ctx, g.qkv_mixed, C, cfg.T, cfg.B);

    g.z_in = ggml_scale(g.ctx, leaf_z, 1.0f);
    ggml_build_forward_expand(g.gf, g.z_in);

    g.beta_in = ggml_scale(g.ctx, leaf_beta, 1.0f);
    ggml_tensor * beta_4d  = ggml_view_4d(g.ctx, g.beta_in, 1, cfg.H_v, cfg.T, cfg.B,
            sizeof(float), g.beta_in->nb[1], g.beta_in->nb[1] * cfg.T, 0);
    ggml_tensor * beta_sig = ggml_sigmoid(g.ctx, beta_4d);

    g.alpha_in = ggml_scale(g.ctx, leaf_alpha, 1.0f);
    ggml_tensor * alpha_3d = ggml_view_3d(g.ctx, g.alpha_in, cfg.H_v, cfg.T, cfg.B,
            g.alpha_in->nb[1], g.alpha_in->nb[1] * cfg.T, 0);
    ggml_tensor * alpha_b  = ggml_add(g.ctx, alpha_3d, g.dt);
    ggml_tensor * alpha_sp = ggml_softplus(g.ctx, alpha_b);
    ggml_tensor * gate     = ggml_mul(g.ctx, alpha_sp, g.a);
    gate = ggml_reshape_4d(g.ctx, gate, 1, cfg.H_v, cfg.T, cfg.B);

    // Conv state gather + concat + K_conv rollback CPYs
    ggml_tensor * conv_st_src = cfg.inplace_conv
        ? ggml_view_2d(g.ctx, g.conv_cache, nk * C, cfg.B, g.conv_cache->nb[1], 0)
        : ggml_scale(g.ctx, leaf_conv_st, 1.0f);
    g.conv_st = ggml_reshape_3d(g.ctx, conv_st_src, nk, C, cfg.B);
    ggml_tensor * qkv_t = ggml_transpose(g.ctx, qkv_3d);
    ggml_tensor * conv_input = ggml_concat(g.ctx, g.conv_st, qkv_t, 0);

    const size_t conv_row_sz = ggml_row_size(GGML_TYPE_F32, nk * C);
    for (int t = 1; t <= cfg.K_conv; ++t) {
        const int64_t s_idx  = std::max<int64_t>(0, conv_input->ne[0] - nk - cfg.K_conv + t);
        const int64_t s_slot = cfg.K_conv - t;
        ggml_tensor * last = ggml_view_3d(g.ctx, conv_input, nk, C, cfg.B,
                conv_input->nb[1], conv_input->nb[2], ggml_row_size(GGML_TYPE_F32, s_idx));
        ggml_tensor * upd = ggml_view_2d(g.ctx, g.conv_cache, nk * C, cfg.B,
                g.conv_cache->nb[1], (s_slot * g.mem_size + g.kv_head) * conv_row_sz);
        ggml_build_forward_expand(g.gf, ggml_cpy(g.ctx, last, upd));
    }

    if (cfg.add_extra_ci_consumer) {
        g.extra_consumer = ggml_scale(g.ctx, conv_input, 0.5f);
        ggml_build_forward_expand(g.gf, g.extra_consumer);
    }

    // Intervening node mimicking build_rs(ssm_states_all) between conv_cpy and GDN
    if (cfg.with_intervening) {
        ggml_tensor * tmp = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 64);
        g.dummy_mid = ggml_scale(g.ctx, tmp, 2.0f);
        ggml_build_forward_expand(g.gf, g.dummy_mid);
    }

    ggml_tensor * state_src = cfg.inplace_state
        ? ggml_view_2d(g.ctx, g.ssm_cache, D, cfg.B, g.ssm_cache->nb[1], 0)
        : (cfg.state_type == GGML_TYPE_F32 ? ggml_scale(g.ctx, leaf_state, 1.0f) : leaf_state);
    g.state_in = ggml_reshape_4d(g.ctx, state_src, cfg.S_v, cfg.S_v, cfg.H_v, cfg.B);

    ggml_tensor * conv_raw  = ggml_ssm_conv(g.ctx, conv_input, g.conv_w);
    ggml_tensor * conv_silu = ggml_silu(g.ctx, conv_raw);

    const size_t nb1_qkv = ggml_row_size(GGML_TYPE_F32, C);
    ggml_tensor * q_conv = ggml_view_4d(g.ctx, conv_silu, cfg.S_v, cfg.H_k, cfg.T, cfg.B,
            ggml_row_size(GGML_TYPE_F32, cfg.S_v), nb1_qkv, nb1_qkv * cfg.T, 0);
    ggml_tensor * k_conv = ggml_view_4d(g.ctx, conv_silu, cfg.S_v, cfg.H_k, cfg.T, cfg.B,
            ggml_row_size(GGML_TYPE_F32, cfg.S_v), nb1_qkv, nb1_qkv * cfg.T,
            ggml_row_size(GGML_TYPE_F32, cfg.S_v * cfg.H_k));
    ggml_tensor * v_conv = ggml_view_4d(g.ctx, conv_silu, cfg.S_v, cfg.H_v, cfg.T, cfg.B,
            ggml_row_size(GGML_TYPE_F32, cfg.S_v), nb1_qkv, nb1_qkv * cfg.T,
            ggml_row_size(GGML_TYPE_F32, 2 * cfg.S_v * cfg.H_k));

    q_conv = ggml_l2_norm(g.ctx, q_conv, 1e-6f);
    k_conv = ggml_l2_norm(g.ctx, k_conv, 1e-6f);

    ggml_tensor * gdn_out = ggml_gated_delta_net(g.ctx, q_conv, k_conv, v_conv, gate, beta_sig, g.state_in, cfg.K_state);
    ggml_tensor * output  = ggml_view_4d(g.ctx, gdn_out, cfg.S_v, cfg.H_v, cfg.T, cfg.B,
            ggml_row_size(gdn_out->type, cfg.S_v),
            ggml_row_size(gdn_out->type, cfg.S_v * cfg.H_v),
            ggml_row_size(gdn_out->type, cfg.S_v * cfg.H_v * cfg.T), 0);

    const size_t esz          = ggml_type_size(cfg.state_type);
    const size_t ssm_row_sz   = (size_t) D * esz;
    const size_t out_bytes    = ggml_row_size(gdn_out->type, cfg.S_v * cfg.H_v * cfg.T * cfg.B);
    const int64_t n_written   = std::min<int64_t>(cfg.T, cfg.K_state);

    if (cfg.K_state == 1) {
        ggml_tensor * new_state = ggml_view_4d(g.ctx, gdn_out, cfg.S_v, cfg.S_v, cfg.H_v, cfg.B,
                ggml_row_size(gdn_out->type, cfg.S_v),
                ggml_row_size(gdn_out->type, cfg.S_v * cfg.S_v),
                ggml_row_size(gdn_out->type, cfg.S_v * cfg.S_v * cfg.H_v),
                out_bytes);
        ggml_tensor * sdst = ggml_view_2d(g.ctx, g.ssm_cache, D, cfg.B, g.ssm_cache->nb[1], g.kv_head * ssm_row_sz);
        ggml_build_forward_expand(g.gf, ggml_cpy(g.ctx, new_state, sdst));
    } else {
        ggml_tensor * src = ggml_view_3d(g.ctx, gdn_out, D, cfg.B, n_written,
                ggml_row_size(gdn_out->type, D),
                ggml_row_size(gdn_out->type, D * cfg.B),
                out_bytes);
        ggml_tensor * dst = ggml_view_3d(g.ctx, g.ssm_cache, D, cfg.B, n_written,
                g.ssm_cache->nb[1], (size_t) g.mem_size * ssm_row_sz, (size_t) g.kv_head * ssm_row_sz);
        if (cfg.snap_inplace && cfg.state_type == GGML_TYPE_F32) {
            ggml_gated_delta_net_set_snap_dst(gdn_out, dst);
            ggml_build_forward_expand(g.gf, gdn_out);
        } else {
            ggml_build_forward_expand(g.gf, ggml_cpy(g.ctx, src, dst));
        }
    }

    if (output->type != GGML_TYPE_F32) {
        output = ggml_cast(g.ctx, output, GGML_TYPE_F32);
    }

    ggml_tensor * z_4d   = ggml_view_4d(g.ctx, g.z_in, cfg.S_v, cfg.H_v, cfg.T, cfg.B,
            cfg.S_v * sizeof(float), g.z_in->nb[1], g.z_in->nb[1] * cfg.T, 0);
    ggml_tensor * rms    = ggml_rms_norm(g.ctx, output, 1e-6f);
    ggml_tensor * nw     = ggml_mul(g.ctx, rms, g.norm_w);
    ggml_tensor * sl     = cfg.sigmoid_z ? ggml_sigmoid(g.ctx, z_4d) : ggml_silu(g.ctx, z_4d);
    g.anchor             = ggml_mul(g.ctx, nw, sl);
    ggml_set_output(g.anchor);
    ggml_build_forward_expand(g.gf, g.anchor);

    return g;
}

// Scalar CPU mirror of gdn_sublayer_cuda using ONLY the anchor descriptor extracted by the planner
static void run_scalar_mirror(const ggml_cuda_gdn_sublayer_anchor & an) {
    const int64_t S = an.S_v, H_k = an.H_k, H_v = an.H_v, C = an.C, T = an.T, B = an.B;
    const int64_t st_s1 = an.conv_idx ? 3 : (int64_t) (an.conv_st->nb[1] / sizeof(float));
    const int64_t st_s2 = (int64_t) (an.conv_st->nb[an.conv_idx ? 1 : 2] / sizeof(float));
    const int64_t qkv_s0 = (int64_t) (an.qkv_t->nb[0] / sizeof(float));
    const int64_t qkv_s1 = (int64_t) (an.qkv_t->nb[1] / sizeof(float));
    const int64_t qkv_s2 = (int64_t) (an.qkv_t->nb[2] / sizeof(float));
    const int64_t w_s1   = (int64_t) (an.conv_w->nb[1] / sizeof(float));
    const int64_t z_s1   = (int64_t) (an.z_in->nb[1] / sizeof(float));

    const float * conv_st = (const float *) an.conv_st->data;
    const float * qkv     = (const float *) an.qkv_t->data;
    const float * conv_w  = (const float *) an.conv_w->data;
    const float * alpha   = (const float *) an.alpha->data;
    const float * dt      = (const float *) an.dt->data;
    const float * a       = (const float *) an.a->data;
    const float * beta    = (const float *) an.beta->data;
    const float * st_in   = (const float *) an.state_in->data;
    const float * norm_w  = (const float *) an.norm_w->data;
    const float * z_in    = (const float *) an.z_in->data;
    float *       dst     = (float *) an.dst->data;
    float *       st_dst  = (float *) ((char *) an.state_dst->data + an.state_dst_off);

    // Snapshot conv_st first (simulating register hi0..2 before atomicInc writeback)
    std::vector<float> hi_copy((size_t) B * C * 3);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t ch = 0; ch < C; ++ch) {
            for (int j = 0; j < 3; ++j) {
                hi_copy[(b * C + ch) * 3 + j] = conv_st[(an.conv_idx ? ((const int32_t *) an.conv_idx->data)[b] : b) * st_s2 + ch * st_s1 + j];
            }
        }
    }

    // 1. Conv + SiLU + conv_state writeback
    std::vector<float> conv_y((size_t) B * T * C);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t ch = 0; ch < C; ++ch) {
            float x0 = hi_copy[(b * C + ch) * 3 + 0];
            float x1 = hi_copy[(b * C + ch) * 3 + 1];
            float x2 = hi_copy[(b * C + ch) * 3 + 2];
            const float * wp = conv_w + ch * w_s1;
            for (int64_t t = 0; t < T; ++t) {
                const float x3 = qkv[b * qkv_s2 + ch * qkv_s1 + t * qkv_s0];
                const float sum = x0 * wp[0] + x1 * wp[1] + x2 * wp[2] + x3 * wp[3];
                conv_y[(b * T + t) * C + ch] = f32_silu(sum);
                x0 = x1; x1 = x2; x2 = x3;
            }
            for (int k = 0; k < an.K_conv; ++k) {
                float * cd = (float *) an.conv_dst[k]->data + b * an.conv_dst_s1[k] + ch * 3;
                for (int j = 0; j < 3; ++j) {
                    const int idx = an.conv_sidx[k] + j;
                    if (idx < 3) cd[j] = hi_copy[(b * C + ch) * 3 + idx];
                    else         cd[j] = qkv[b * qkv_s2 + ch * qkv_s1 + (idx - 3) * qkv_s0];
                }
            }
        }
    }

    // 2. Per-head recurrence + gated RMSNorm
    const float scale = 1.0f / std::sqrt((float) S);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t hv = 0; hv < H_v; ++hv) {
            const int64_t hk = hv % H_k;
            const int64_t sh = (b * H_v + hv) * S * S;
            const int64_t read_row = an.state_idx ? ((const int32_t *) an.state_idx->data)[b] : b;
            const int64_t read_stride = an.state_idx ? an.state_in->nb[1] / sizeof(float) : H_v * S * S;
            const int64_t read_head = read_row * read_stride + hv * S * S;
            std::vector<float> state(st_in + read_head, st_in + read_head + S * S);

            for (int64_t t = 0; t < T; ++t) {
                std::vector<float> q(S), k(S), v(S);
                float qss = 0.0f, kss = 0.0f;
                for (int64_t i = 0; i < S; ++i) {
                    q[i] = conv_y[(b * T + t) * C + an.q_off + hk * S + i];
                    k[i] = conv_y[(b * T + t) * C + an.k_off + hk * S + i];
                    v[i] = conv_y[(b * T + t) * C + an.v_off + hv * S + i];
                    qss += q[i] * q[i];
                    kss += k[i] * k[i];
                }
                const float qr = 1.0f / std::sqrt(std::max(qss, an.eps_q * an.eps_q));
                const float kr = 1.0f / std::sqrt(std::max(kss, an.eps_k * an.eps_k));
                for (int64_t i = 0; i < S; ++i) { q[i] *= qr; k[i] *= kr; }

                const int64_t ai = hv + (t * an.alpha->nb[1] + b * an.alpha->nb[2]) / sizeof(float);
                const int64_t bi = (hv * an.beta->nb[1] + t * an.beta->nb[2] + b * an.beta->nb[3]) / sizeof(float);
                const float eg   = std::exp(f32_softplus(alpha[ai] + dt[hv]) * a[hv]);
                const float bv   = f32_sigmoid(beta[bi]);

                std::vector<float> o(S);
                float oss = 0.0f;
                for (int64_t c = 0; c < S; ++c) {
                    float sk = 0.0f, sq = 0.0f;
                    for (int64_t r = 0; r < S; ++r) {
                        sk += state[c * S + r] * k[r];
                        sq += state[c * S + r] * q[r];
                    }
                    float kq = 0.0f;
                    for (int64_t r = 0; r < S; ++r) kq += k[r] * q[r];
                    const float delta = (v[c] - eg * sk) * bv;
                    o[c] = (eg * sq + delta * kq) * scale;
                    oss += o[c] * o[c];
                    for (int64_t r = 0; r < S; ++r) {
                        state[c * S + r] = eg * state[c * S + r] + delta * k[r];
                    }
                }
                const float rsc = 1.0f / std::sqrt(oss / (float) S + an.eps_rms);
                const int64_t row = (b * T + t) * H_v + hv;
                for (int64_t c = 0; c < S; ++c) {
                    const float z = z_in[(b * an.z_in->nb[3] + t * an.z_in->nb[2]) / sizeof(float) + hv * z_s1 + c];
                    dst[row * S + c] = (an.z_sigmoid ? f32_sigmoid(z) : f32_silu(z)) * (rsc * o[c] * norm_w[c]);
                }

                const int slot = (int) (T - 1 - t);
                if (an.K_state > 1 && slot < an.K_state) {
                    float * out_p = st_dst + (int64_t) slot * an.state_slot_stride + sh;
                    std::memcpy(out_p, state.data(), (size_t) S * S * sizeof(float));
                }
            }
            if (an.K_state == 1) {
                std::memcpy(st_dst + sh, state.data(), (size_t) S * S * sizeof(float));
            }
        }
    }
}

static bool test_case_equivalence(const char * label, const sublayer_case & cfg, int expect_ops) {
    built_graph g = build_qwen35_sublayer(cfg);

    // 1. Pre-allocation plan (as in graph_optimize)
    ggml_cuda_gdn_sublayer_plan opt_plan;
    ggml_gdn_sublayer_plan_build(g.gf, opt_plan, /*check_addresses=*/false);
    if (opt_plan.anchors.size() != 1) {
        fprintf(stderr, "FAIL [%s]: opt_plan matched %zu anchors (expected 1)\n", label, opt_plan.anchors.size());
        ggml_free(g.ctx);
        return false;
    }
    const auto & an_opt = opt_plan.anchors.at(g.anchor);
    if (an_opt.ops_fused != expect_ops) {
        fprintf(stderr, "FAIL [%s]: ops_fused=%d (expected %d)\n", label, an_opt.ops_fused, expect_ops);
        ggml_free(g.ctx);
        return false;
    }

    // Allocate all tensors separately on CPU backend (mimicking add_alloc_dep live buffers)
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx, cpu);

    // Populate random deterministic inputs
    std::mt19937 rng(42 + (unsigned) cfg.T * 17 + (unsigned) cfg.K_state * 31);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    auto fill_f32 = [&](ggml_tensor * t, float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        float * p = (float *) t->data;
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) p[i] = d(rng);
    };
    for (int i = 0; i < g.gf->n_leafs; ++i) {
        ggml_tensor * lf = g.gf->leafs[i];
        if (lf->type == GGML_TYPE_F32) {
            fill_f32(lf, -0.3f, 0.3f);
        } else if (lf->type == GGML_TYPE_BF16) {
            uint16_t * p = (uint16_t *) lf->data;
            for (int64_t j = 0; j < ggml_nelements(lf); ++j) {
                float v = dist(rng);
                uint32_t u; std::memcpy(&u, &v, 4);
                p[j] = (uint16_t) (u >> 16);
            }
        }
    }
    fill_f32(g.a, -1.2f, -0.2f);
    fill_f32(g.dt, -0.2f, 0.2f);
    fill_f32(g.norm_w, 0.5f, 1.5f);

    // 2. Post-allocation plan with C7R address verification
    ggml_cuda_gdn_sublayer_plan run_plan;
    ggml_gdn_sublayer_plan_build(g.gf, run_plan, /*check_addresses=*/true);
    if (run_plan.anchors.size() != 1 || run_plan.n_unsafe != 0) {
        fprintf(stderr, "FAIL [%s]: run_plan anchors=%zu n_unsafe=%d last_fail=%d\n",
                label, run_plan.anchors.size(), run_plan.n_unsafe, run_plan.last_fail);
        ggml_backend_buffer_free(buf);
        ggml_backend_free(cpu);
        ggml_free(g.ctx);
        return false;
    }

    // 3. For F32 cases, verify scalar CPU mirror matches unfused ggml CPU backend execution!
    if (cfg.state_type == GGML_TYPE_F32) {
        // Save initial caches before unfused run
        std::vector<float> conv_init(ggml_nelements(g.conv_cache));
        std::vector<float> ssm_init(ggml_nelements(g.ssm_cache));
        std::memcpy(conv_init.data(), g.conv_cache->data, ggml_nbytes(g.conv_cache));
        std::memcpy(ssm_init.data(), g.ssm_cache->data, ggml_nbytes(g.ssm_cache));

        // Run unfused CPU graph
        ggml_backend_graph_compute(cpu, g.gf);
        std::vector<float> ref_o(ggml_nelements(g.anchor));
        std::vector<float> ref_conv(ggml_nelements(g.conv_cache));
        std::vector<float> ref_ssm(ggml_nelements(g.ssm_cache));
        std::memcpy(ref_o.data(), g.anchor->data, ggml_nbytes(g.anchor));
        std::memcpy(ref_conv.data(), g.conv_cache->data, ggml_nbytes(g.conv_cache));
        std::memcpy(ref_ssm.data(), g.ssm_cache->data, ggml_nbytes(g.ssm_cache));

        // Restore caches and zero output, then run ONLY non-skipped nodes + scalar mirror at anchor!
        std::memcpy(g.conv_cache->data, conv_init.data(), ggml_nbytes(g.conv_cache));
        std::memcpy(g.ssm_cache->data, ssm_init.data(), ggml_nbytes(g.ssm_cache));
        std::memset(g.anchor->data, 0, ggml_nbytes(g.anchor));

        // Recompute non-skipped producer nodes (scale ops) via unfused single-op subgraphs or direct copy
        // (Actually all non-skipped scale producers already hold their exact outputs from the unfused pass,
        // and we didn't overwrite them! Just run the scalar mirror!)
        run_scalar_mirror(run_plan.anchors.at(g.anchor));

        auto max_abs = [](const std::vector<float> & a, const float * b) {
            float m = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
            return m;
        };
        const float o_err    = max_abs(ref_o, (const float *) g.anchor->data);
        const float conv_err = max_abs(ref_conv, (const float *) g.conv_cache->data);
        const float ssm_err  = max_abs(ref_ssm, (const float *) g.ssm_cache->data);
        if (o_err > 1e-5f || conv_err > 1e-6f || ssm_err > 1e-5f) {
            fprintf(stderr, "FAIL [%s]: scalar mirror mismatch: o_err=%.3e conv_err=%.3e ssm_err=%.3e\n",
                    label, o_err, conv_err, ssm_err);
            ggml_backend_buffer_free(buf);
            ggml_backend_free(cpu);
            ggml_free(g.ctx);
            return false;
        }
        printf("PASS [%s]: ops_fused=%d keep_live=%zu o_err=%.2e ssm_err=%.2e conv_err=%.2e\n",
               label, an_opt.ops_fused, an_opt.keep_live.size(), o_err, ssm_err, conv_err);
    } else {
        printf("PASS [%s]: ops_fused=%d keep_live=%zu state_type=BF16\n",
               label, an_opt.ops_fused, an_opt.keep_live.size());
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_free(cpu);
    ggml_free(g.ctx);
    return true;
}

static bool test_hazards() {
    // Hazard 1: T = 17 (> GDN_SUBLAYER_TMAX) -> unmatched
    {
        sublayer_case cfg;
        cfg.S_v = 64; cfg.H_k = 2; cfg.H_v = 4; cfg.T = 17; cfg.B = 1;
        built_graph g = build_qwen35_sublayer(cfg);
        ggml_cuda_gdn_sublayer_plan plan;
        ggml_gdn_sublayer_plan_build(g.gf, plan, false);
        if (!plan.anchors.empty()) {
            fprintf(stderr, "FAIL [hazard T=17]: unexpectedly matched\n");
            ggml_free(g.ctx);
            return false;
        }
        ggml_free(g.ctx);
        printf("PASS [hazard T=17]: cleanly unmatched\n");
    }

    // Hazard 2: extra consumer on conv_input -> unmatched
    {
        sublayer_case cfg;
        cfg.S_v = 64; cfg.H_k = 2; cfg.H_v = 4; cfg.T = 4; cfg.B = 1;
        cfg.add_extra_ci_consumer = true;
        built_graph g = build_qwen35_sublayer(cfg);
        ggml_cuda_gdn_sublayer_plan plan;
        ggml_gdn_sublayer_plan_build(g.gf, plan, false);
        if (!plan.anchors.empty()) {
            fprintf(stderr, "FAIL [hazard extra conv_input consumer]: unexpectedly matched\n");
            ggml_free(g.ctx);
            return false;
        }
        ggml_free(g.ctx);
        printf("PASS [hazard extra conv_input consumer]: cleanly unmatched\n");
    }

    // Hazards 3..6: C7R planted address-overlap & alignment hazards
    auto run_c7r_hazard = [](const char * name, int mode, int expect_fail) -> bool {
        sublayer_case cfg;
        cfg.S_v = 64; cfg.H_k = 2; cfg.H_v = 4; cfg.T = 4; cfg.B = 1; cfg.K_conv = 1; cfg.K_state = 1;
        built_graph g = build_qwen35_sublayer(cfg);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx, cpu);

        if (mode == 1) {
            // Intervening node dummy_mid overwrites qkv_mixed buffer
            g.dummy_mid->data = g.qkv_mixed->data;
        } else if (mode == 2) {
            // anchor dst aliases z_in
            g.anchor->data = g.z_in->data;
        } else if (mode == 3) {
            // conv_dst[0] overlaps qkv_mixed (only conv_st is allowed to alias conv_dst)
            for (int i = 0; i < g.gf->n_nodes; ++i) {
                ggml_tensor * n = g.gf->nodes[i];
                if (n->op == GGML_OP_CPY && n->src[1] && n->src[1]->view_src == g.conv_cache) {
                    n->src[1]->data = g.qkv_mixed->data;
                    break;
                }
            }
        } else if (mode == 4) {
            // state_in misaligned (+4 bytes, violates 16-byte float4 alignment)
            g.state_in->data = (char *) g.state_in->data + 4;
        } else if (mode == 5) {
            // Intervening node dummy_mid reads conv_dst[0] between conv_cpy and anchor
            g.dummy_mid->src[0]->data = g.conv_cache->data;
        }

        ggml_cuda_gdn_sublayer_plan plan;
        ggml_gdn_sublayer_plan_build(g.gf, plan, /*check_addresses=*/true);
        const bool ok = plan.anchors.empty() && plan.n_unsafe == 1 && plan.last_fail == expect_fail;
        if (!ok) {
            fprintf(stderr, "FAIL [%s]: anchors=%zu n_unsafe=%d last_fail=%d (expected fail=%d)\n",
                    name, plan.anchors.size(), plan.n_unsafe, plan.last_fail, expect_fail);
        } else {
            printf("PASS [%s]: C7R rejected with rc=%d\n", name, plan.last_fail);
        }
        ggml_backend_buffer_free(buf);
        ggml_backend_free(cpu);
        ggml_free(g.ctx);
        return ok;
    };

    if (!run_c7r_hazard("hazard C7R mid overwrites qkv", 1, 71)) return false;
    if (!run_c7r_hazard("hazard C7R dst overlaps z_in",  2, 19)) return false;
    if (!run_c7r_hazard("hazard C7R conv_dst overlaps qkv", 3, 51)) return false;
    if (!run_c7r_hazard("hazard C7R state_in misaligned", 4, 2)) return false;
    if (!run_c7r_hazard("hazard C7R mid reads conv_dst", 5, 83)) return false;

    return true;
}

// Wave 21A (S1-GDN-READ-GETROWS-ELIDE): verify read-side GET_ROWS elision for B == 1,
// non-elision for B > 1, and graceful rollback of ONLY GET_ROWS elision when an intervening
// states_extra CPY writes into the state cache between GET_ROWS and anchor.
static bool test_read_getrows_elision() {
    auto run_gr_case = [](const char * name, int64_t B, int K_state, int K_conv,
                          bool with_extra_write, bool expect_conv_elided, bool expect_state_elided,
                          bool promise = false, int64_t head = 0, int64_t tokens = 4,
                          int index_shift = 0, bool extra_overlap = false,
                          ggml_type state_type = GGML_TYPE_F32, bool sigmoid_z = false) -> bool {
        const int64_t S_v = 64, H_k = 2, H_v = 4, T = tokens;
        const int64_t d_conv = 4, nk = 3;
        const int64_t C = 2 * H_k * S_v + H_v * S_v;
        const int64_t D = S_v * S_v * H_v;
        const int64_t mem_size = std::max<int64_t>(B + 4, 6);

        const size_t ctx_size = 256 * ggml_tensor_overhead() + ggml_graph_overhead();
        ggml_init_params ip = { ctx_size, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph(ctx);

        ggml_tensor * leaf_qkv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T * B);
        ggml_tensor * leaf_alpha = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H_v, T * B);
        ggml_tensor * leaf_beta  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H_v, T * B);
        ggml_tensor * leaf_z     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S_v * H_v, T * B);
        ggml_tensor * conv_w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, C);
        ggml_tensor * dt         = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_v);
        ggml_tensor * a          = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_v);
        ggml_tensor * norm_w     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S_v);
        ggml_tensor * conv_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nk * C, mem_size * K_conv);
        ggml_tensor * ssm_cache  = ggml_new_tensor_2d(ctx, state_type, D, mem_size * K_state);
        ggml_tensor * s_copy     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B + 1);
        ggml_tensor * s_copy_m   = ggml_view_1d(ctx, s_copy, B, 0);
        ggml_tensor * s_copy_e   = ggml_view_1d(ctx, s_copy, 1, (size_t) B * sizeof(int32_t));

        ggml_tensor * qkv_mixed = ggml_scale(ctx, leaf_qkv, 1.0f);
        ggml_tensor * qkv_3d    = ggml_reshape_3d(ctx, qkv_mixed, C, T, B);
        ggml_tensor * z_in      = ggml_scale(ctx, leaf_z, 1.0f);
        ggml_build_forward_expand(gf, z_in);

        ggml_tensor * beta_sig  = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, ggml_scale(ctx, leaf_beta, 1.0f), 1, H_v, T, B));
        ggml_tensor * gate      = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, ggml_reshape_3d(ctx, ggml_scale(ctx, leaf_alpha, 1.0f), H_v, T, B), dt)), a), 1, H_v, T, B);

        // Read-side GET_ROWS exactly as build_rs() constructs them
        ggml_tensor * conv_2d = ggml_reshape_2d(ctx, conv_cache, nk * C, conv_cache->ne[1]);
        ggml_tensor * conv_gr = ggml_get_rows(ctx, conv_2d, s_copy_m);
        if (promise) ggml_get_rows_set_identity(conv_gr, head + index_shift);
        ggml_build_forward_expand(gf, conv_gr);
        if (with_extra_write) {
            ggml_tensor * extra = ggml_get_rows(ctx, conv_2d, s_copy_e);
            ggml_tensor * edst  = ggml_view_2d(ctx, conv_cache, nk * C, 1, conv_cache->nb[1], (size_t) (extra_overlap ? head : head + B) * conv_cache->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, extra, edst));
        }
        ggml_tensor * conv_st = ggml_reshape_3d(ctx, conv_gr, nk, C, B);
        ggml_tensor * conv_in = ggml_concat(ctx, conv_st, ggml_transpose(ctx, qkv_3d), 0);

        const size_t conv_row_sz = ggml_row_size(GGML_TYPE_F32, nk * C);
        for (int t = 1; t <= K_conv; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, conv_in->ne[0] - nk - K_conv + t);
            const int64_t s_slot = K_conv - t;
            ggml_tensor * last = ggml_view_3d(ctx, conv_in, nk, C, B,
                    conv_in->nb[1], conv_in->nb[2], ggml_row_size(GGML_TYPE_F32, s_idx));
            ggml_tensor * upd = ggml_view_2d(ctx, conv_cache, nk * C, B,
                    conv_cache->nb[1], (size_t) (s_slot * mem_size + head) * conv_row_sz);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, last, upd));
        }

        ggml_tensor * ssm_2d   = ggml_reshape_2d(ctx, ssm_cache, D, ssm_cache->ne[1]);
        ggml_tensor * state_gr = ggml_get_rows_keep_type(ctx, ssm_2d, s_copy_m);
        if (promise) ggml_get_rows_set_identity(state_gr, head + index_shift);
        ggml_build_forward_expand(gf, state_gr);
        ggml_tensor * state_in = ggml_reshape_4d(ctx, state_gr, S_v, S_v, H_v, B);

        ggml_tensor * conv_silu = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, conv_w));
        const size_t nb1_qkv = ggml_row_size(GGML_TYPE_F32, C);
        ggml_tensor * q_conv = ggml_l2_norm(ctx, ggml_view_4d(ctx, conv_silu, S_v, H_k, T, B, ggml_row_size(GGML_TYPE_F32, S_v), nb1_qkv, nb1_qkv * T, 0), 1e-6f);
        ggml_tensor * k_conv = ggml_l2_norm(ctx, ggml_view_4d(ctx, conv_silu, S_v, H_k, T, B, ggml_row_size(GGML_TYPE_F32, S_v), nb1_qkv, nb1_qkv * T, ggml_row_size(GGML_TYPE_F32, S_v * H_k)), 1e-6f);
        ggml_tensor * v_conv = ggml_view_4d(ctx, conv_silu, S_v, H_v, T, B, ggml_row_size(GGML_TYPE_F32, S_v), nb1_qkv, nb1_qkv * T, ggml_row_size(GGML_TYPE_F32, 2 * S_v * H_k));

        ggml_tensor * gdn_out = ggml_gated_delta_net(ctx, q_conv, k_conv, v_conv, gate, beta_sig, state_in, K_state);
        ggml_tensor * output  = ggml_view_4d(ctx, gdn_out, S_v, H_v, T, B,
                ggml_row_size(state_type, S_v), ggml_row_size(state_type, S_v * H_v), ggml_row_size(state_type, S_v * H_v * T), 0);
        const size_t out_bytes = ggml_row_size(state_type, S_v * H_v * T * B);
        const int64_t n_written = std::min<int64_t>(T, K_state);
        ggml_tensor * sv = (K_state > 1)
            ? ggml_view_3d(ctx, gdn_out, D, B, n_written, ggml_row_size(state_type, D), ggml_row_size(state_type, D * B), out_bytes)
            : ggml_view_2d(ctx, gdn_out, D, B, ggml_row_size(state_type, D), out_bytes);
        ggml_tensor * sd = (K_state > 1)
            ? ggml_view_3d(ctx, ssm_cache, D, B, n_written, ssm_cache->nb[1], (size_t) mem_size * ssm_cache->nb[1], (size_t) head * ssm_cache->nb[1])
            : ggml_view_2d(ctx, ssm_cache, D, B, ssm_cache->nb[1], (size_t) head * ssm_cache->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, sv, sd));

        if (state_type != GGML_TYPE_F32) output = ggml_cast(ctx, output, GGML_TYPE_F32);
        ggml_tensor * rms    = ggml_rms_norm(ctx, output, 1e-6f);
        ggml_tensor * nw     = ggml_mul(ctx, rms, norm_w);
        ggml_tensor * z_4d   = ggml_reshape_4d(ctx, z_in, S_v, H_v, T, B);
        ggml_tensor * anchor = ggml_mul(ctx, nw, sigmoid_z ? ggml_sigmoid(ctx, z_4d) : ggml_silu(ctx, z_4d));
        ggml_build_forward_expand(gf, anchor);

        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);

        auto * ids = (int32_t *) s_copy->data;
        for (int64_t i = 0; i < B; ++i) ids[i] = head + index_shift + i;
        ids[B] = 0;

        ggml_cuda_gdn_sublayer_plan plan;
        ggml_gdn_sublayer_plan_build(gf, plan, /*check_addresses=*/true);

        bool ok = (plan.anchors.size() == 1 && plan.anchors.count(anchor) == 1 && plan.n_unsafe == 0);
        if (ok) {
            const auto & an = plan.anchors.at(anchor);
            const bool got_conv  = (an.conv_idx != nullptr && plan.skip.count(conv_gr) == 1);
            const bool got_state = (an.state_idx != nullptr && plan.skip.count(state_gr) == 1);
            if (B > 1 && got_conv && got_state && state_type == GGML_TYPE_F32) {
                std::mt19937 rng(31 + (unsigned) B * 17 + (unsigned) T);
                std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
                for (int i = 0; i < gf->n_leafs; ++i) {
                    ggml_tensor * leaf = gf->leafs[i];
                    if (leaf->type == GGML_TYPE_F32) {
                        for (int64_t j = 0; j < ggml_nelements(leaf); ++j) ((float *) leaf->data)[j] = dist(rng);
                    }
                }
                auto snapshot = [](const ggml_tensor * t) {
                    const auto * p = (const unsigned char *) t->data;
                    return std::vector<unsigned char>(p, p + ggml_nbytes(t));
                };
                const auto initial_conv = snapshot(conv_cache);
                const auto initial_state = snapshot(ssm_cache);
                ggml_backend_graph_compute(cpu, gf);
                auto restore = [&] {
                    std::memcpy(conv_cache->data, initial_conv.data(), initial_conv.size());
                    std::memcpy(ssm_cache->data, initial_state.data(), initial_state.size());
                };
                restore();
                // CPU conv forwarding may leave the elided GET_ROWS storage uninitialized.
                for (int64_t b = 0; b < B; ++b) {
                    std::memcpy((char *) conv_gr->data + b * conv_gr->nb[1],
                                (char *) conv_cache->data + ids[b] * conv_cache->nb[1], conv_gr->nb[1]);
                    std::memcpy((char *) state_gr->data + b * state_gr->nb[1],
                                (char *) ssm_cache->data + ids[b] * ssm_cache->nb[1], state_gr->nb[1]);
                }
                auto gathered = an;
                gathered.conv_st = an.conv_st_orig;
                gathered.conv_idx = nullptr;
                gathered.state_in = an.state_in_orig;
                gathered.state_idx = nullptr;
                run_scalar_mirror(gathered);
                const auto ref_out = snapshot(anchor);
                const auto ref_conv = snapshot(conv_cache);
                const auto ref_state = snapshot(ssm_cache);
                restore();
                run_scalar_mirror(an);
                if (ref_out != snapshot(anchor) || ref_conv != snapshot(conv_cache) || ref_state != snapshot(ssm_cache)) {
                    fprintf(stderr, "FAIL [%s]: indexed/gathered scalar outputs differ bitwise\n", name);
                    ok = false;
                }
            }
            if (got_conv != expect_conv_elided || got_state != expect_state_elided) {
                fprintf(stderr, "FAIL [%s]: got_conv=%d (exp %d) got_state=%d (exp %d)\n",
                        name, got_conv, expect_conv_elided, got_state, expect_state_elided);
                ok = false;
            } else {
                printf("PASS [%s]: anchor fused, conv_gr_elided=%d state_gr_elided=%d ops_fused=%d\n",
                       name, got_conv, got_state, an.ops_fused);
            }
        } else {
            fprintf(stderr, "FAIL [%s]: anchors=%zu n_unsafe=%d last_fail=%d\n",
                    name, plan.anchors.size(), plan.n_unsafe, plan.last_fail);
        }

        ggml_backend_buffer_free(buf);
        ggml_backend_free(cpu);
        ggml_free(ctx);
        return ok;
    };

    bool ok = true;
    ok &= run_gr_case("W21A B1_K1_elide_both",       1, 1, 1, false, true,  true);
    ok &= run_gr_case("W21A B1_K4_elide_both",       1, 4, 4, false, true,  true);
    ok &= run_gr_case("W21A B2_no_elide_safe",       2, 1, 1, false, false, false);
    ok &= run_gr_case("W21A B1_extra_write_rollback",1, 1, 1, true,  false, true);
    for (int64_t B = 2; B <= 8; ++B) {
        for (int64_t T : {1, 2}) {
            for (int K : {1, 4}) {
                ok &= run_gr_case("W31J_identity", B, K, K, false, true, true, true, 1, T);
                ok &= run_gr_case("W31J_identity_extra_disjoint", B, K, K, true, true, true, true, 1, T);
                ok &= run_gr_case("W31J_unproven", B, K, K, false, false, false, false, 1, T);
                ok &= run_gr_case("W31J_shifted_cross_alias", B, K, K, false, false, false, true, 0, T, 1);
                ok &= run_gr_case("W31J_extra_overwrites_read", B, K, K, true, false, true, true, 1, T, 0, true);
                ok &= run_gr_case("W31J_identity_BF16", B, K, K, false, true, true, true, 1, T, 0, false, GGML_TYPE_BF16);
                if (B * T <= 8 && ggml_q4_wave3b_enabled()) {
                    ok &= run_gr_case("W31J_sigmoid_z", B, K, K, false, true, true, true, 1, T, 0, false, GGML_TYPE_F32, true);
                }
            }
        }
        setenv("GGML_HIP_GDN_INPLACE_BATCH_W31J", "0", 1);
        ok &= run_gr_case("W31J_disabled", B, 1, 1, false, false, false, true, 1, 1);
        unsetenv("GGML_HIP_GDN_INPLACE_BATCH_W31J");
    }
    if (ggml_q4_wave3b_enabled()) {
        setenv("GGML_HIP_GDN_SIGMOID_T32", "1", 1);
        for (auto bt : {std::array<int, 2>{4, 3}, {8, 3}, {4, 8}}) {
            ok &= run_gr_case("sigmoid_t32_identity_rollback", bt[0], 16, 16, false, true, true,
                              true, 1, bt[1], 0, false, GGML_TYPE_F32, true);
            ok &= run_gr_case("sigmoid_t32_cross_alias_fallback", bt[0], 16, 16, false, false, false,
                              true, 0, bt[1], 1, false, GGML_TYPE_F32, true);
        }
        unsetenv("GGML_HIP_GDN_SIGMOID_T32");
    }
    return ok;
}

static bool test_sigmoid_t32() {
    bool ok = true;
    auto matches = [&](const char * label, const sublayer_case & cfg, bool expected, int fail = 0) {
        built_graph g = build_qwen35_sublayer(cfg);
        ggml_backend_t cpu = fail ? ggml_backend_cpu_init() : nullptr;
        ggml_backend_buffer_t buf = fail ? ggml_backend_alloc_ctx_tensors(g.ctx, cpu) : nullptr;
        ggml_cuda_gdn_sublayer_plan plan;
        ggml_gdn_sublayer_plan_build(g.gf, plan, fail != 0);
        const bool pass = (plan.anchors.count(g.anchor) == (expected ? 1u : 0u)) &&
                          (!fail || (plan.n_unsafe == 1 && plan.last_fail == fail));
        printf("%s [%s]: B=%lld T=%lld K=%d expected_match=%d\n", pass ? "PASS" : "FAIL",
               label, (long long) cfg.B, (long long) cfg.T, cfg.K_state, expected);
        ok &= pass;
        if (buf) ggml_backend_buffer_free(buf);
        if (cpu) ggml_backend_free(cpu);
        ggml_free(g.ctx);
    };
    setenv("GGML_HIP_Q4_REUSE_FUSE", "1", 1);
    setenv("GGML_HIP_Q4_WAVE3B", "1", 1);
    if (!ggml_q4_wave3b_enabled()) {
        sublayer_case c;
        c.S_v = 128; c.H_k = 2; c.H_v = 4; c.B = 4; c.T = 3; c.sigmoid_z = true;
        unsetenv("GGML_HIP_GDN_SIGMOID_T32");
        matches("sigmoid_t32_non_hip_unmatched", c, false);
        unsetenv("GGML_HIP_Q4_WAVE3B");
        unsetenv("GGML_HIP_Q4_REUSE_FUSE");
        return ok;
    }
    for (auto bt : {std::array<int, 2>{4, 3}, {8, 3}, {4, 8}, {2, 16}}) {
        sublayer_case c;
        c.S_v = 128; c.H_k = 2; c.H_v = 4;
        c.B = bt[0]; c.T = bt[1]; c.sigmoid_z = true;
        unsetenv("GGML_HIP_GDN_SIGMOID_T32");
        matches("sigmoid_t32_default_on", c, true);
        setenv("GGML_HIP_GDN_SIGMOID_T32", "0", 1);
        matches("sigmoid_t32_off", c, false);
        setenv("GGML_HIP_GDN_SIGMOID_T32", "2", 1);
        matches("sigmoid_t32_requires_one", c, false);
        setenv("GGML_HIP_GDN_SIGMOID_T32", "1", 1);
        ok &= test_case_equivalence("sigmoid_t32", c, 16);
        c.padded_gates = true;
        ok &= test_case_equivalence("sigmoid_t32_padded", c, 16);
        c.inplace_conv = c.inplace_state = true;
        ok &= test_case_equivalence("sigmoid_t32_alias_K1", c, 16);
        c.K_state = c.K_conv = 16;
        matches("sigmoid_t32_unproven_state_alias_rejected", c, false, 37);
        c.inplace_state = false;
        ok &= test_case_equivalence("sigmoid_t32_rollback_K16", c, 31);
        c.snap_inplace = true;
        ok &= test_case_equivalence("sigmoid_t32_snap_K16", c, 30);
        c.K_state = 17;
        matches("sigmoid_t32_K17_rejected", c, false);
    }
    sublayer_case c;
    c.S_v = 64; c.H_k = 2; c.H_v = 4; c.sigmoid_z = true;
    c.B = 3; c.T = 11;
    matches("sigmoid_t32_total33_rejected", c, false);
    c.B = 1; c.T = 17;
    matches("sigmoid_t32_T17_rejected", c, false);
    c.B = 9; c.T = 1;
    matches("sigmoid_t32_B9_rejected", c, false);
    c.B = 4; c.T = 8;
    setenv("GGML_HIP_Q4_WAVE3B", "0", 1);
    matches("sigmoid_t32_wave3b_off", c, false);
    setenv("GGML_HIP_Q4_WAVE3B", "1", 1);
    unsetenv("GGML_HIP_GDN_SIGMOID_T32");
    c.B = 4; c.T = 2;
    matches("sigmoid_legacy_total8", c, true);
    c.sigmoid_z = false; c.B = 8; c.T = 16;
    matches("silu_B8_T16_unchanged", c, true);
    return ok;
}

#ifndef GGML_GDN_SUBLAYER_PLAN_ONLY
static bool test_inplace_host_contract() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN35, llama_model_default_params()));
    model->hparams = {};
    llama_memory_recurrent mem(*model, GGML_TYPE_F32, GGML_TYPE_F32, false, 32, 32, 3, false, {});
    mem.head = 3;
    llama_memory_recurrent_context mctx(&mem, std::vector<llama_ubatch>{});
    llama_memory_recurrent_context full(&mem);
    ggml_tensor copy{}, main{}, extra{};
    llm_graph_input_rs input(&mctx);
    input.s_copy = &copy;
    input.s_copy_main = &main;
    input.s_copy_extra = &extra;
    input.head = mem.head;
    input.rs_z = mem.rs_z;
    llm_graph_params params{};
    params.mctx = &mctx;
    size_t permutations = 0;
    auto require = [](bool cond, const char * label) {
        if (!cond) fprintf(stderr, "FAIL [W31J_host_%s]\n", label);
        return cond;
    };
    for (uint32_t B = 1; B <= 8; ++B) {
        mem.n = B;
        copy.ne[0] = main.ne[0] = B;
        extra.ne[0] = 0;
        params.ubatch.n_seqs = B;
        for (uint32_t b = 0; b < B; ++b) {
            mem.cells[mem.head + b].src0 = mem.head + b;
            mem.cells[mem.head + b].seq_id = { (llama_seq_id) b };
        }
#if defined(GGML_USE_HIP)
        const bool eligible = B >= 2;
#else
        const bool eligible = false;
#endif
        input.copy_identity = eligible;
        if (!require(mctx.s_copy_is_identity(B) && !full.s_copy_is_identity(B), "identity")) return false;
        if (!require(input.can_inplace_batch(&mctx, B) == eligible && input.can_reuse(params), "reuse")) return false;
        std::vector<uint32_t> perm(B);
        std::iota(perm.begin(), perm.end(), 0);
        do {
            for (uint32_t b = 0; b < B; ++b) mem.cells[mem.head + b].src0 = mem.head + perm[b];
            const bool identity = std::is_sorted(perm.begin(), perm.end());
            if (!require(mctx.s_copy_is_identity(B) == identity, "permutation")) return false;
            if (!require(input.can_reuse(params) == (!eligible || identity), "permutation_reuse")) return false;
            ++permutations;
        } while (std::next_permutation(perm.begin(), perm.end()));
        for (uint32_t b = 0; b < B; ++b) mem.cells[mem.head + b].src0 = mem.head + b;
        for (uint32_t b = 0; b < B; ++b) {
            mem.rs_idx[b] = 1;
            if (!require(!mctx.s_copy_is_identity(B) && mem.rs_idx[b] == 1, "rollback_nonmutating")) return false;
            if (!require(input.can_reuse(params) == !eligible, "rollback_reuse")) return false;
            if (!require(mctx.s_copy(b) == (int32_t) (mem.size + mem.head + b) && mem.rs_idx[b] == 0, "rollback_consumed")) return false;
            for (uint32_t j = 0; j < B; ++j) {
                if (j == b) continue;
                mem.cells[mem.head + b].src0 = mem.head + j;
                if (!require(!mctx.s_copy_is_identity(B) && input.can_reuse(params) == !eligible, "fork")) return false;
            }
            mem.cells[mem.head + b].src0 = mem.head + b;
        }
        mem.cells[mem.head].src0 = 0;
        if (!require(!mctx.s_copy_is_identity(B), "disjoint_conservative")) return false;
        mem.cells[mem.head].src0 = mem.head;
        mem.cells[mem.head].seq_id.insert(31);
        mem.rs_idx[31] = 1;
        if (!require(!mctx.s_copy_is_identity(B), "shared_rollback")) return false;
        mem.rs_idx[31] = 0;
        mem.cells[mem.head].seq_id.erase(31);
        mem.rs_replay = true;
        if (!require(!input.can_inplace_batch(&mctx, B), "replay_excluded")) return false;
        mem.rs_replay = false;
        setenv("GGML_HIP_GDN_INPLACE_BATCH_W31J", "0", 1);
        if (!require(!input.can_inplace_batch(&mctx, B) && input.can_reuse(params) == !eligible, "disable_reuse")) return false;
        unsetenv("GGML_HIP_GDN_INPLACE_BATCH_W31J");
        input.copy_identity = false;
        if (!require(input.can_reuse(params) == !eligible, "upgrade_rebuild")) return false;
        for (bool unified : {false, true}) {
            params.cparams.kv_unified = unified;
            input.copy_identity = eligible;
            if (!require(input.can_reuse(params), "kv_unified")) return false;
        }
    }
    if (!require(!mctx.s_copy_is_identity(0) && !mctx.s_copy_is_identity(33), "bounds")) return false;
    printf("PASS [W31J_host_contract]: %zu permutations, B=1..8, forks, rollback, replay, graph reuse, kv_unified\n", permutations);
    return true;
}

#endif

} // namespace

int main() {
    unsetenv("GGML_HIP_GDN_INPLACE_BATCH_W31J");
    setenv("GGML_HIP_GDN_ELIDE_GETROWS", "1", 1);
    setenv("GGML_HIP_GDN_ELIDE_BATCH", "1", 1);
    bool ok = true;

    // 1. Qwen3.8-27B decode (S_v=128, H_k=16, H_v=48, T=1, K=1) — compact H_k=4, H_v=12 for fast scalar mirror,
    //    plus full 27B geometry (H_k=16, H_v=48) plan check!
    {
        sublayer_case c;
        c.S_v = 128; c.H_k = 4; c.H_v = 12; c.T = 1; c.B = 1; c.K_state = 1; c.K_conv = 1;
        ok &= test_case_equivalence("decode_T1_K1_F32", c, 16);
    }
    {
        sublayer_case c;
        c.S_v = 128; c.H_k = 16; c.H_v = 48; c.T = 1; c.B = 1; c.K_state = 1; c.K_conv = 1;
        ok &= test_case_equivalence("27B_decode_T1_K1_F32", c, 16);
    }
    // 2. DFlash2 verify (T=8, K=8, B=1 and T=7, K=8, B=2)
    {
        sublayer_case c;
        c.S_v = 128; c.H_k = 4; c.H_v = 12; c.T = 8; c.B = 1; c.K_state = 8; c.K_conv = 8;
        ok &= test_case_equivalence("dflash2_T8_K8_B1_F32", c, 23);
    }
    {
        sublayer_case c;
        c.S_v = 128; c.H_k = 2; c.H_v = 6; c.T = 7; c.B = 2; c.K_state = 8; c.K_conv = 8;
        ok &= test_case_equivalence("dflash2_T7_K8_B2_F32", c, 23);
    }
    // 3. T=16 multi-chunk (chunk 0 + chunk 1)
    {
        sublayer_case c;
        c.S_v = 64; c.H_k = 2; c.H_v = 6; c.T = 16; c.B = 1; c.K_state = 1; c.K_conv = 1;
        ok &= test_case_equivalence("multichunk_T16_Sv64_F32", c, 16);
    }
    // 4. In-place conv_st & state_in aliases (allowed!)
    {
        sublayer_case c;
        c.S_v = 64; c.H_k = 2; c.H_v = 6; c.T = 4; c.B = 1; c.K_state = 1; c.K_conv = 1;
        c.inplace_conv = true; c.inplace_state = true;
        ok &= test_case_equivalence("inplace_conv_and_state_T4_K1", c, 16);
    }
    // 5. snap_inplace (gdn->src[7])
    {
        sublayer_case c;
        c.S_v = 64; c.H_k = 2; c.H_v = 6; c.T = 8; c.B = 1; c.K_state = 8; c.K_conv = 8;
        c.snap_inplace = true;
        ok &= test_case_equivalence("snap_inplace_T8_K8_F32", c, 22);
    }
    // 6. BF16 state + ggml_cast
    {
        sublayer_case c;
        c.S_v = 128; c.H_k = 16; c.H_v = 48; c.T = 8; c.B = 1; c.K_state = 8; c.K_conv = 8;
        c.state_type = GGML_TYPE_BF16;
        ok &= test_case_equivalence("27B_dflash2_T8_K8_BF16", c, 24);
    }
    // 7. Hazards + Wave 21A read-side GET_ROWS elision
    ok &= test_sigmoid_t32();
    ok &= test_hazards();
    ok &= test_read_getrows_elision();
#ifndef GGML_GDN_SUBLAYER_PLAN_ONLY
    ok &= test_inplace_host_contract();
#endif

    if (!ok) {
        fprintf(stderr, "test-gdn-sublayer-plan: FAILED\n");
        return 1;
    }
    printf("test-gdn-sublayer-plan: ALL PASSED\n");
    return 0;
}
