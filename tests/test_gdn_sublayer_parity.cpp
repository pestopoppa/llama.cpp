// test_gdn_sublayer_parity.cpp: Standalone parity, determinism, HIP-graph replay, add_alloc_dep scheduler,
// and isolated sub-layer op-latency benchmark for C26-GDN-SUBLAYER (Arm 1 of C26-GDN-SUBLAYER-AND-MFMA-SMOKE).
//
// Compares GGML_HIP_GDN_SUBLAYER=1 vs GGML_HIP_GDN_SUBLAYER=0 on the full 10-op / 16..24-node Qwen3.5/3.8 GDN
// decode/verify sub-layer:
//   CONCAT + K_conv*CPY + SSM_CONV + SILU + L2_NORM(Q,K) + ADD+SOFTPLUS+MUL + SIGMOID + GDN + state_cpy
//   + RMS_NORM + MUL(ssm_norm) + SILU(z) + MUL
//
// Matrix:
//   - Qwen3.8-27B (H_k=16, H_v=48, S_v=128, d_conv=4), n_tokens in {1, 4, 7, 8, 16}
//   - Both normal (g in [-1.8, -0.05]) and weak-erasure (g in [-0.0025, -0.0002]) regimes
//   - K=1 (decode) and K=8 (DFlash2 verify, B=1 CTAS=2 & B=2 CTAS=1)
//   - In-place conv_dst[0] == conv_st (atomicInc last-reader race check)
//   - BF16 state + ggml_cast
//   - S_v=64 (CTAS=1 wave64 single-wave RMSNorm path)
//   - ggml_backend_sched + graph_optimize add_alloc_dep dynamic-buffer lifetime check
//
// Usage:
//   LD_LIBRARY_PATH=<build>/bin:$LD_LIBRARY_PATH <build>/bin/test_gdn_sublayer_parity [--reps N] [--warmup N]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

typedef uint64_t (*n_calls_fn)();

static ggml_backend_t g_gpu = nullptr;
static ggml_backend_t g_cpu = nullptr;
static n_calls_fn     g_sublayer_calls = nullptr;
static int            g_warmup = 5;
static int            g_reps   = 40;

static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(float));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

static uint64_t fnv1a64(const void * data, size_t nbytes) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static double l2_rel_err(const std::vector<float> & cand, const std::vector<float> & ref) {
    if (cand.size() != ref.size()) return 1e9;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) cand[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

static double median_ms(std::vector<double> & v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct host_inputs {
    std::vector<float> conv_st;
    std::vector<float> qkv;
    std::vector<float> conv_w;
    std::vector<float> alpha;
    std::vector<float> dt;
    std::vector<float> a;
    std::vector<float> beta;
    std::vector<char>  state_in;
    std::vector<float> norm_w;
    std::vector<float> z_in;
    std::vector<float> conv_cache_init;
    std::vector<char>  ssm_cache_init;
};

struct case_cfg {
    const char * name;
    int64_t      S_v;
    int64_t      H_k;
    int64_t      H_v;
    int64_t      T;
    int64_t      B;
    int          K;
    bool         weak_erasure;
    ggml_type    state_type;
    bool         inplace_conv;
    bool         use_sched;
    int          ctas_override; // 0 = auto, 1 or 2 = force
};

static host_inputs make_inputs(const case_cfg & cfg, int64_t mem_size, uint32_t seed) {
    host_inputs in;
    const int64_t nk  = 3;
    const int64_t C   = 2 * cfg.H_k * cfg.S_v + cfg.H_v * cfg.S_v;
    const int64_t D   = cfg.S_v * cfg.S_v * cfg.H_v;
    const size_t  esz = ggml_type_size(cfg.state_type);

    std::mt19937 rng(seed);
    auto gen_f32 = [&](std::vector<float> & v, int64_t n, float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        v.resize((size_t) n);
        for (int64_t i = 0; i < n; ++i) v[i] = dist(rng);
    };

    gen_f32(in.conv_st, nk * C * cfg.B, -0.35f, 0.35f);
    gen_f32(in.qkv,     C * cfg.T * cfg.B, -0.35f, 0.35f);
    gen_f32(in.conv_w,  4 * C, -0.5f, 0.5f);
    if (cfg.weak_erasure) {
        // g = softplus(alpha + dt) * a in [-0.0025, -0.0002] -> exp(g) ~ 0.9975..0.9998
        gen_f32(in.alpha, cfg.H_v * cfg.T * cfg.B, -3.0f, -2.0f);
        gen_f32(in.dt,    cfg.H_v, -0.05f, 0.05f);
        gen_f32(in.a,     cfg.H_v, -0.02f, -0.005f);
    } else {
        // g in [-1.8, -0.05] -> exp(g) ~ 0.16..0.95
        gen_f32(in.alpha, cfg.H_v * cfg.T * cfg.B, -1.0f, 1.0f);
        gen_f32(in.dt,    cfg.H_v, -0.3f, 0.3f);
        gen_f32(in.a,     cfg.H_v, -1.2f, -0.25f);
    }
    gen_f32(in.beta,   cfg.H_v * cfg.T * cfg.B, -1.5f, 1.5f);
    gen_f32(in.norm_w, cfg.S_v, 0.5f, 1.5f);
    gen_f32(in.z_in,   cfg.S_v * cfg.H_v * cfg.T * cfg.B, -1.5f, 1.5f);

    std::uniform_real_distribution<float> sdist(-0.25f, 0.25f);
    in.state_in.resize((size_t) D * (size_t) cfg.B * esz);
    if (cfg.state_type == GGML_TYPE_F32) {
        float * p = (float *) in.state_in.data();
        for (int64_t i = 0; i < D * cfg.B; ++i) p[i] = sdist(rng);
    } else {
        uint16_t * p = (uint16_t *) in.state_in.data();
        for (int64_t i = 0; i < D * cfg.B; ++i) p[i] = f32_to_bf16(sdist(rng));
    }

    in.conv_cache_init.assign((size_t) (nk * C * mem_size * cfg.K), 0.0f);
    if (cfg.inplace_conv) {
        // Seed slot 0 (which conv_st aliases!) with in.conv_st
        std::memcpy(in.conv_cache_init.data(), in.conv_st.data(), in.conv_st.size() * sizeof(float));
    }
    in.ssm_cache_init.assign((size_t) D * (size_t) (mem_size * cfg.K) * esz, 0);
    return in;
}

struct run_outputs {
    std::vector<float> o;
    std::vector<float> s_slots;    // flattened written slots [n_written, B, D]
    std::vector<float> conv_slots; // flattened written slots [K, B, 3*C]
    bool               det_ok = false;
    uint64_t           calls_adv = 0;
    double             med_ms = 0.0;
};

static std::vector<float> read_state_slots(ggml_tensor * ssm_cache, int64_t D, int64_t B, int64_t mem_size, int64_t n_written) {
    const size_t esz = ggml_type_size(ssm_cache->type);
    const size_t slot_bytes = (size_t) D * (size_t) B * esz;
    std::vector<float> out((size_t) (n_written * B * D));
    std::vector<char> tmp(slot_bytes);
    for (int64_t sl = 0; sl < n_written; ++sl) {
        const size_t off = (size_t) (sl * mem_size) * (size_t) D * esz;
        ggml_backend_tensor_get(ssm_cache, tmp.data(), off, slot_bytes);
        if (ssm_cache->type == GGML_TYPE_F32) {
            std::memcpy(out.data() + sl * B * D, tmp.data(), slot_bytes);
        } else {
            const uint16_t * h = (const uint16_t *) tmp.data();
            for (int64_t i = 0; i < B * D; ++i) out[sl * B * D + i] = bf16_to_f32(h[i]);
        }
    }
    return out;
}

static std::vector<float> read_conv_slots(ggml_tensor * conv_cache, int64_t row_cnt, int64_t B, int64_t mem_size, int K) {
    const size_t slot_bytes = (size_t) row_cnt * (size_t) B * sizeof(float);
    std::vector<float> out((size_t) (K * B * row_cnt));
    for (int sl = 0; sl < K; ++sl) {
        const size_t off = (size_t) (sl * mem_size) * (size_t) row_cnt * sizeof(float);
        ggml_backend_tensor_get(conv_cache, out.data() + (size_t) sl * B * row_cnt, off, slot_bytes);
    }
    return out;
}

static run_outputs execute_mode(const case_cfg & cfg, const host_inputs & in, int64_t mem_size, bool fused, bool check_det, bool bench) {
    setenv("GGML_HIP_GDN_SUBLAYER", fused ? "1" : "0", 1);
    if (fused && (cfg.ctas_override == 1 || cfg.ctas_override == 2)) {
        char buf[4];
        snprintf(buf, sizeof(buf), "%d", cfg.ctas_override);
        setenv("GGML_HIP_GDN_SUBLAYER_CTAS", buf, 1);
    } else {
        unsetenv("GGML_HIP_GDN_SUBLAYER_CTAS");
    }

    const int64_t nk        = 3;
    const int64_t C         = 2 * cfg.H_k * cfg.S_v + cfg.H_v * cfg.S_v;
    const int64_t D         = cfg.S_v * cfg.S_v * cfg.H_v;
    const int64_t row_cnt   = nk * C;
    const int64_t n_written = std::min<int64_t>(cfg.T, cfg.K);
    const size_t  esz       = ggml_type_size(cfg.state_type);

    ggml_init_params ip_w = { 32 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w  = ggml_init(ip_w);

    ggml_tensor * t_conv_st    = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, nk, C, cfg.B);
    ggml_tensor * t_qkv_mixed  = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, C, cfg.T, cfg.B);
    ggml_tensor * t_conv_w     = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, 4, C);
    ggml_tensor * t_alpha      = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, cfg.H_v, cfg.T, cfg.B);
    ggml_tensor * t_dt         = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, cfg.H_v);
    ggml_tensor * t_a          = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, cfg.H_v);
    ggml_tensor * t_beta       = ggml_new_tensor_4d(ctx_w, GGML_TYPE_F32, 1, cfg.H_v, cfg.T, cfg.B);
    ggml_tensor * t_state_in   = ggml_new_tensor_4d(ctx_w, cfg.state_type, cfg.S_v, cfg.S_v, cfg.H_v, cfg.B);
    ggml_tensor * t_norm_w     = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, cfg.S_v);
    ggml_tensor * t_z_in       = ggml_new_tensor_4d(ctx_w, GGML_TYPE_F32, cfg.S_v, cfg.H_v, cfg.T, cfg.B);
    ggml_tensor * t_conv_cache = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, row_cnt, mem_size * cfg.K);
    ggml_tensor * t_ssm_cache  = ggml_new_tensor_2d(ctx_w, cfg.state_type, D, mem_size * cfg.K);
    ggml_tensor * t_dummy_in   = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, 128);

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, g_gpu);
    ggml_backend_tensor_set(t_conv_st,    in.conv_st.data(),         0, ggml_nbytes(t_conv_st));
    ggml_backend_tensor_set(t_qkv_mixed,  in.qkv.data(),             0, ggml_nbytes(t_qkv_mixed));
    ggml_backend_tensor_set(t_conv_w,     in.conv_w.data(),          0, ggml_nbytes(t_conv_w));
    ggml_backend_tensor_set(t_alpha,      in.alpha.data(),           0, ggml_nbytes(t_alpha));
    ggml_backend_tensor_set(t_dt,         in.dt.data(),              0, ggml_nbytes(t_dt));
    ggml_backend_tensor_set(t_a,          in.a.data(),               0, ggml_nbytes(t_a));
    ggml_backend_tensor_set(t_beta,       in.beta.data(),            0, ggml_nbytes(t_beta));
    ggml_backend_tensor_set(t_state_in,   in.state_in.data(),        0, ggml_nbytes(t_state_in));
    ggml_backend_tensor_set(t_norm_w,     in.norm_w.data(),          0, ggml_nbytes(t_norm_w));
    ggml_backend_tensor_set(t_z_in,       in.z_in.data(),            0, ggml_nbytes(t_z_in));
    ggml_backend_tensor_set(t_conv_cache, in.conv_cache_init.data(), 0, ggml_nbytes(t_conv_cache));
    ggml_backend_tensor_set(t_ssm_cache,  in.ssm_cache_init.data(),  0, ggml_nbytes(t_ssm_cache));
    std::vector<float> dummy_v(128, 1.0f);
    ggml_backend_tensor_set(t_dummy_in, dummy_v.data(), 0, ggml_nbytes(t_dummy_in));

    // Build compute graph (identical op topology to src/models/qwen35.cpp)
    ggml_init_params ip_g = { 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_g  = ggml_init(ip_g);
    ggml_cgraph  * gf     = ggml_new_graph(ctx_g);

    ggml_tensor * qkv_src   = cfg.use_sched ? ggml_scale(ctx_g, t_qkv_mixed, 1.0f) : t_qkv_mixed;
    ggml_tensor * z_src     = cfg.use_sched ? ggml_scale(ctx_g, t_z_in,      1.0f) : t_z_in;
    ggml_tensor * beta_src  = cfg.use_sched ? ggml_scale(ctx_g, t_beta,      1.0f) : t_beta;
    ggml_tensor * alpha_src = cfg.use_sched ? ggml_scale(ctx_g, t_alpha,     1.0f) : t_alpha;
    ggml_tensor * st_src    = (cfg.use_sched && cfg.state_type == GGML_TYPE_F32) ? ggml_scale(ctx_g, t_state_in, 1.0f) : t_state_in;
    ggml_tensor * cst_src   = nullptr;
    if (cfg.inplace_conv) {
        ggml_tensor * cview = ggml_view_2d(ctx_g, t_conv_cache, row_cnt, cfg.B, t_conv_cache->nb[1], 0);
        cst_src = ggml_reshape_3d(ctx_g, cview, nk, C, cfg.B);
    } else if (cfg.use_sched) {
        cst_src = ggml_scale(ctx_g, t_conv_st, 1.0f);
    } else {
        cst_src = t_conv_st;
    }

    if (cfg.use_sched) {
        ggml_build_forward_expand(gf, z_src);
    }

    ggml_tensor * beta_sig = ggml_sigmoid(ctx_g, beta_src);
    ggml_tensor * alpha_b  = ggml_add(ctx_g, alpha_src, t_dt);
    ggml_tensor * alpha_sp = ggml_softplus(ctx_g, alpha_b);
    ggml_tensor * gate     = ggml_mul(ctx_g, alpha_sp, t_a);
    gate = ggml_reshape_4d(ctx_g, gate, 1, cfg.H_v, cfg.T, cfg.B);

    ggml_tensor * qkv_t      = ggml_transpose(ctx_g, qkv_src);
    ggml_tensor * conv_input = ggml_concat(ctx_g, cst_src, qkv_t, 0);

    const size_t conv_row_sz = ggml_row_size(GGML_TYPE_F32, row_cnt);
    for (int t = 1; t <= cfg.K; ++t) {
        const int64_t s_idx  = std::max<int64_t>(0, conv_input->ne[0] - nk - cfg.K + t);
        const int64_t s_slot = cfg.K - t;
        ggml_tensor * last = ggml_view_3d(ctx_g, conv_input, nk, C, cfg.B,
                conv_input->nb[1], conv_input->nb[2], ggml_row_size(GGML_TYPE_F32, s_idx));
        ggml_tensor * upd = ggml_view_2d(ctx_g, t_conv_cache, row_cnt, cfg.B,
                t_conv_cache->nb[1], (size_t) (s_slot * mem_size) * conv_row_sz);
        ggml_build_forward_expand(gf, ggml_cpy(ctx_g, last, upd));
    }

    if (cfg.use_sched) {
        // Intervening compute node between conv_cpy and GDN (stresses gallocr lifetime!)
        ggml_tensor * mid = ggml_scale(ctx_g, t_dummy_in, 2.0f);
        ggml_build_forward_expand(gf, mid);
    }

    ggml_tensor * conv_raw  = ggml_ssm_conv(ctx_g, conv_input, t_conv_w);
    ggml_tensor * conv_silu = ggml_silu(ctx_g, conv_raw);

    const size_t nb1_qkv = ggml_row_size(GGML_TYPE_F32, C);
    ggml_tensor * q_conv = ggml_view_4d(ctx_g, conv_silu, cfg.S_v, cfg.H_k, cfg.T, cfg.B,
            ggml_row_size(GGML_TYPE_F32, cfg.S_v), nb1_qkv, nb1_qkv * cfg.T, 0);
    ggml_tensor * k_conv = ggml_view_4d(ctx_g, conv_silu, cfg.S_v, cfg.H_k, cfg.T, cfg.B,
            ggml_row_size(GGML_TYPE_F32, cfg.S_v), nb1_qkv, nb1_qkv * cfg.T,
            ggml_row_size(GGML_TYPE_F32, cfg.S_v * cfg.H_k));
    ggml_tensor * v_conv = ggml_view_4d(ctx_g, conv_silu, cfg.S_v, cfg.H_v, cfg.T, cfg.B,
            ggml_row_size(GGML_TYPE_F32, cfg.S_v), nb1_qkv, nb1_qkv * cfg.T,
            ggml_row_size(GGML_TYPE_F32, 2 * cfg.S_v * cfg.H_k));

    q_conv = ggml_l2_norm(ctx_g, q_conv, 1e-6f);
    k_conv = ggml_l2_norm(ctx_g, k_conv, 1e-6f);

    ggml_tensor * gdn_out = ggml_gated_delta_net(ctx_g, q_conv, k_conv, v_conv, gate, beta_sig, st_src, cfg.K);
    ggml_tensor * output  = ggml_view_4d(ctx_g, gdn_out, cfg.S_v, cfg.H_v, cfg.T, cfg.B,
            ggml_row_size(gdn_out->type, cfg.S_v),
            ggml_row_size(gdn_out->type, cfg.S_v * cfg.H_v),
            ggml_row_size(gdn_out->type, cfg.S_v * cfg.H_v * cfg.T), 0);

    const size_t ssm_row_sz = (size_t) D * esz;
    const size_t out_bytes  = ggml_row_size(gdn_out->type, cfg.S_v * cfg.H_v * cfg.T * cfg.B);
    if (cfg.K == 1) {
        ggml_tensor * new_state = ggml_view_4d(ctx_g, gdn_out, cfg.S_v, cfg.S_v, cfg.H_v, cfg.B,
                ggml_row_size(gdn_out->type, cfg.S_v),
                ggml_row_size(gdn_out->type, cfg.S_v * cfg.S_v),
                ggml_row_size(gdn_out->type, cfg.S_v * cfg.S_v * cfg.H_v),
                out_bytes);
        ggml_tensor * sdst = ggml_view_2d(ctx_g, t_ssm_cache, D, cfg.B, t_ssm_cache->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx_g, new_state, sdst));
    } else {
        ggml_tensor * src = ggml_view_3d(ctx_g, gdn_out, D, cfg.B, n_written,
                ggml_row_size(gdn_out->type, D),
                ggml_row_size(gdn_out->type, D * cfg.B),
                out_bytes);
        ggml_tensor * dst = ggml_view_3d(ctx_g, t_ssm_cache, D, cfg.B, n_written,
                t_ssm_cache->nb[1], (size_t) mem_size * ssm_row_sz, 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx_g, src, dst));
    }

    if (output->type != GGML_TYPE_F32) {
        output = ggml_cast(ctx_g, output, GGML_TYPE_F32);
    }

    ggml_tensor * rms    = ggml_rms_norm(ctx_g, output, 1e-6f);
    ggml_tensor * nw     = ggml_mul(ctx_g, rms, t_norm_w);
    ggml_tensor * sl     = ggml_silu(ctx_g, z_src);
    ggml_tensor * anchor = ggml_mul(ctx_g, nw, sl);
    ggml_set_output(anchor);
    ggml_build_forward_expand(gf, anchor);

    ggml_backend_buffer_t buf_g = nullptr;
    ggml_backend_sched_t  sched = nullptr;
    if (cfg.use_sched) {
        ggml_backend_t backends[2] = { g_gpu, g_cpu };
        sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            fprintf(stderr, "FATAL: ggml_backend_sched_alloc_graph failed for %s\n", cfg.name);
            std::exit(2);
        }
    } else {
        buf_g = ggml_backend_alloc_ctx_tensors(ctx_g, g_gpu);
    }

    auto run_once = [&]() {
        if (cfg.inplace_conv) {
            ggml_backend_tensor_set(t_conv_cache, in.conv_cache_init.data(), 0, ggml_nbytes(t_conv_cache));
        }
        if (cfg.use_sched) {
            ggml_backend_sched_graph_compute(sched, gf);
        } else {
            ggml_backend_graph_compute(g_gpu, gf);
        }
        ggml_backend_synchronize(g_gpu);
    };

    run_outputs res;
    const uint64_t c0 = g_sublayer_calls ? g_sublayer_calls() : 0;

    // Run 5 times when checking determinism (covers direct warmup #1, HIP graph capture #2, replays #3..5!)
    const int n_det = check_det ? 5 : 1;
    uint64_t h_o0 = 0, h_s0 = 0, h_c0 = 0;
    res.det_ok = true;
    for (int r = 0; r < n_det; ++r) {
        run_once();
        std::vector<float> cur_o(ggml_nelements(anchor));
        ggml_backend_tensor_get(anchor, cur_o.data(), 0, ggml_nbytes(anchor));
        std::vector<float> cur_s = read_state_slots(t_ssm_cache, D, cfg.B, mem_size, n_written);
        std::vector<float> cur_c = read_conv_slots(t_conv_cache, row_cnt, cfg.B, mem_size, cfg.K);

        const uint64_t ho = fnv1a64(cur_o.data(), cur_o.size() * sizeof(float));
        const uint64_t hs = fnv1a64(cur_s.data(), cur_s.size() * sizeof(float));
        const uint64_t hc = fnv1a64(cur_c.data(), cur_c.size() * sizeof(float));
        if (r == 0) {
            res.o          = std::move(cur_o);
            res.s_slots    = std::move(cur_s);
            res.conv_slots = std::move(cur_c);
            h_o0 = ho; h_s0 = hs; h_c0 = hc;
        } else if (ho != h_o0 || hs != h_s0 || hc != h_c0) {
            res.det_ok = false;
        }
    }

    const uint64_t c1 = g_sublayer_calls ? g_sublayer_calls() : 0;
    res.calls_adv = c1 - c0;

    // Isolated op-latency benchmark (with HIP graphs warmed up!)
    if (bench && !cfg.inplace_conv && !cfg.use_sched) {
        for (int w = 0; w < g_warmup; ++w) {
            ggml_backend_graph_compute(g_gpu, gf);
        }
        ggml_backend_synchronize(g_gpu);

        std::vector<double> samples;
        samples.reserve(g_reps);
        for (int r = 0; r < g_reps; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(g_gpu, gf);
            ggml_backend_synchronize(g_gpu);
            const auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        res.med_ms = median_ms(samples);
    }

    if (sched) ggml_backend_sched_free(sched);
    if (buf_g) ggml_backend_buffer_free(buf_g);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return res;
}

} // namespace

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            g_reps = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            g_warmup = std::atoi(argv[++i]);
        }
    }

    ggml_backend_load_all();
    const char * bname = getenv("GDN_SUBLAYER_BACKEND");
    g_gpu = ggml_backend_init_by_name(bname && bname[0] ? bname : "ROCm0", nullptr);
    if (!g_gpu) {
        fprintf(stderr, "ERROR: backend %s not available\n", bname && bname[0] ? bname : "ROCm0");
        return 1;
    }
    g_cpu = ggml_backend_cpu_init();

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(g_gpu));
    g_sublayer_calls = (n_calls_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gdn_sublayer_n_calls");
    if (!g_sublayer_calls) {
        fprintf(stderr, "ERROR: ggml_backend_cuda_gdn_sublayer_n_calls proc missing from backend registry\n");
        return 1;
    }

    const std::vector<case_cfg> cases = {
        // Core Qwen3.8-27B parity + isolated latency matrix: n_tokens in {1, 4, 7, 8, 16} x {normal, weak-erasure}
        { "27B_T1_K1_norm",      128, 16, 48,  1, 1, 1, false, GGML_TYPE_F32,  false, false, 0 },
        { "27B_T1_K1_weak",      128, 16, 48,  1, 1, 1, true,  GGML_TYPE_F32,  false, false, 0 },
        { "27B_T4_K1_norm",      128, 16, 48,  4, 1, 1, false, GGML_TYPE_F32,  false, false, 0 },
        { "27B_T4_K1_weak",      128, 16, 48,  4, 1, 1, true,  GGML_TYPE_F32,  false, false, 0 },
        { "27B_T7_K1_norm",      128, 16, 48,  7, 1, 1, false, GGML_TYPE_F32,  false, false, 0 },
        { "27B_T7_K1_weak",      128, 16, 48,  7, 1, 1, true,  GGML_TYPE_F32,  false, false, 0 },
        { "27B_T8_K1_norm",      128, 16, 48,  8, 1, 1, false, GGML_TYPE_F32,  false, false, 0 },
        { "27B_T8_K1_weak",      128, 16, 48,  8, 1, 1, true,  GGML_TYPE_F32,  false, false, 0 },
        { "27B_T16_K1_norm",     128, 16, 48, 16, 1, 1, false, GGML_TYPE_F32,  false, false, 0 },
        { "27B_T16_K1_weak",     128, 16, 48, 16, 1, 1, true,  GGML_TYPE_F32,  false, false, 0 },
        // Explicit CTAS=1 check at B=1 + DFlash2 K=8 verify (B=1 CTAS=2 & B=2 CTAS=1)
        { "27B_T8_K1_ctas1",     128, 16, 48,  8, 1, 1, false, GGML_TYPE_F32,  false, false, 1 },
        { "27B_T7_K8_B1_norm",   128, 16, 48,  7, 1, 8, false, GGML_TYPE_F32,  false, false, 0 },
        { "27B_T8_K8_B1_norm",   128, 16, 48,  8, 1, 8, false, GGML_TYPE_F32,  false, false, 0 },
        { "27B_T8_K8_B1_weak",   128, 16, 48,  8, 1, 8, true,  GGML_TYPE_F32,  false, false, 0 },
        { "27B_T8_K8_B2_norm",   128, 16, 48,  8, 2, 8, false, GGML_TYPE_F32,  false, false, 0 },
        { "27B_T16_K8_B1_norm",  128, 16, 48, 16, 1, 8, false, GGML_TYPE_F32,  false, false, 0 },
        // BF16 recurrent state + ggml_cast
        { "27B_T8_K8_BF16_norm", 128, 16, 48,  8, 1, 8, false, GGML_TYPE_BF16, false, false, 0 },
        { "27B_T8_K8_BF16_weak", 128, 16, 48,  8, 1, 8, true,  GGML_TYPE_BF16, false, false, 0 },
        // S_v=64 single-wave RMSNorm path
        { "Sv64_T8_K1_norm",      64,  8, 24,  8, 1, 1, false, GGML_TYPE_F32,  false, false, 0 },
        // In-place conv_dst[0] == conv_st (atomicInc race check)
        { "27B_T1_inplace_conv", 128, 16, 48,  1, 1, 1, false, GGML_TYPE_F32,  true,  false, 0 },
        { "27B_T8_inplace_conv", 128, 16, 48,  8, 1, 1, false, GGML_TYPE_F32,  true,  false, 0 },
        // Scheduler + graph_optimize add_alloc_dep dynamic-root lifetime check
        { "27B_T8_K8_sched_dep", 128, 16, 48,  8, 1, 8, false, GGML_TYPE_F32,  false, true,  0 },
    };

    printf("C26-GDN-SUBLAYER parity & isolated op-latency test (backend=%s, warmup=%d, reps=%d)\n",
           ggml_backend_name(g_gpu), g_warmup, g_reps);
    printf("%-22s %3s %2s %2s %-5s %10s %10s %10s %4s %5s %8s %8s %7s %s\n",
           "case", "T", "B", "K", "reg", "O_rel", "S_rel", "conv_rel", "det", "calls",
           "base_ms", "fuse_ms", "speedup", "status");
    printf("-----------------------------------------------------------------------------------------------------------------------\n");

    int failures = 0;
    uint32_t seed = 20261201u;
    for (const auto & cfg : cases) {
        const int64_t mem_size = std::max<int64_t>(cfg.B + 2, 4);
        const host_inputs in = make_inputs(cfg, mem_size, seed++);

        const bool do_bench = !cfg.inplace_conv && !cfg.use_sched;
        const run_outputs ref  = execute_mode(cfg, in, mem_size, /*fused=*/false, /*check_det=*/false, do_bench);
        const run_outputs cand = execute_mode(cfg, in, mem_size, /*fused=*/true,  /*check_det=*/true,  do_bench);

        const double o_rel = l2_rel_err(cand.o, ref.o);
        const double s_rel = l2_rel_err(cand.s_slots, ref.s_slots);
        const double c_rel = l2_rel_err(cand.conv_slots, ref.conv_slots);
        const double spd   = (do_bench && cand.med_ms > 0.0) ? (ref.med_ms / cand.med_ms) : 0.0;

        const double tol_o = (cfg.state_type == GGML_TYPE_F32) ? 1e-5 : 1e-2;
        const double tol_s = (cfg.state_type == GGML_TYPE_F32) ? 1e-5 : 1e-2;
        const double tol_c = 1e-6;

        const bool ok = (o_rel <= tol_o) && (s_rel <= tol_s) && (c_rel <= tol_c) &&
                        cand.det_ok && (cand.calls_adv >= 1);
        if (!ok) {
            failures++;
        }

        printf("%-22s %3lld %2lld %2d %-5s %10.2e %10.2e %10.2e %4s %5llu %8.4f %8.4f %6.2fx %s\n",
               cfg.name, (long long) cfg.T, (long long) cfg.B, cfg.K,
               cfg.weak_erasure ? "weak" : "norm",
               o_rel, s_rel, c_rel,
               cand.det_ok ? "OK" : "FAIL",
               (unsigned long long) cand.calls_adv,
               ref.med_ms, cand.med_ms, spd,
               ok ? "PASS" : "FAIL");
        fflush(stdout);
    }

    printf("-----------------------------------------------------------------------------------------------------------------------\n");
    printf("SUMMARY: %zu/%zu cases PASSED -> %s\n",
           cases.size() - (size_t) failures, cases.size(), failures == 0 ? "PASS" : "FAIL");

    ggml_backend_free(g_cpu);
    ggml_backend_free(g_gpu);
    return failures == 0 ? 0 : 1;
}
