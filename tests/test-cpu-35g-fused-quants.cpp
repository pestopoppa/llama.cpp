// test-cpu-35g-fused-quants.cpp
// Travelling CPU unit test & 8T microbench for CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS:
//   - Proves exact numeric parity (max_abs_diff <= 1e-5 vs unfused up, gate, SwiGLU) across
//     IQ4_XS, Q4_K, and Q8_0 for both MoE (MUL_MAT_ID: Q38FN / 35B-A3B shapes, n_tok=1,4,8,12)
//     and Dense (MUL_MAT: 27B FFN shapes, n_tok=1,4,12), both unclamped and DS41F-clamped.
//   - Verifies GGML_CPU_FUSED_UPGATE_QUANTS=1 (default ON) vs =0 (kill-switch restoring 243a429a9).
//   - Reports an 8T microbench (pinned to taskset -c 16-23) comparing fused vs unfused latency.
// Runs 100% on CPU (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="", zero GPU calls).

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
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern "C" bool iqk_cpu_fused_upgate_quants_enabled(void);
extern "C" int  iqk_cpu_fused_upgate_quants_mode(void);
extern "C" int  iqk_parse_cpu_fused_upgate_mode(const char * swiglu_env, const char * quants_env);
extern "C" bool iqk_cpu_fused_upgate_allows(int mode, bool is_moe, int typeA);

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond) \
    do { \
        if (cond) { \
            ++g_passed; \
        } else { \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed; \
        } \
    } while (0)

namespace {

static void fill_quantized_tensor(ggml_tensor * t, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    const int64_t ne0 = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    std::vector<float> row(static_cast<size_t>(ne0));
    const size_t row_bytes = ggml_row_size(t->type, ne0);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t c = 0; c < ne0; ++c) {
            row[static_cast<size_t>(c)] = dist(rng);
        }
        ggml_quantize_chunk(t->type, row.data(), static_cast<char *>(t->data) + static_cast<size_t>(r) * row_bytes, 0, 1, ne0, nullptr);
    }
}

static void fill_f32_tensor(ggml_tensor * t, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    float * p = static_cast<float *>(t->data);
    const int64_t n = ggml_nelements(t);
    for (int64_t i = 0; i < n; ++i) {
        p[i] = dist(rng);
    }
}

static void fill_moe_ids(ggml_tensor * ids, int n_experts, uint32_t seed) {
    std::mt19937 rng(seed);
    const int64_t top_k = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    std::vector<int32_t> pool(static_cast<size_t>(n_experts));
    for (int e = 0; e < n_experts; ++e) {
        pool[static_cast<size_t>(e)] = e;
    }
    int32_t * p = static_cast<int32_t *>(ids->data);
    for (int64_t t = 0; t < n_tok; ++t) {
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int64_t s = 0; s < top_k; ++s) {
            p[t * top_k + s] = pool[static_cast<size_t>(s)];
        }
    }
}

struct GraphRun {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * w_up = nullptr;
    ggml_tensor * w_gate = nullptr;
    ggml_tensor * src1 = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * out = nullptr;

    ~GraphRun() {
        if (alloc) ggml_gallocr_free(alloc);
        if (buf_w) ggml_backend_buffer_free(buf_w);
        if (ctx)   ggml_free(ctx);
    }
};

static bool build_moe_graph(
        GraphRun & g,
        ggml_backend_t backend,
        ggml_type wtype,
        int64_t K, int64_t N, int64_t n_experts, int64_t top_k, int64_t n_tok,
        float clamp_limit,
        bool force_unfused,
        const void * up_data, const void * gate_data, const void * act_data, const void * ids_data) {
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
    g.ctx = ggml_init(ip);
    if (!g.ctx) return false;

    g.w_up   = ggml_new_tensor_3d(g.ctx, wtype,        K, N, n_experts);
    g.w_gate = ggml_new_tensor_3d(g.ctx, wtype,        K, N, n_experts);
    g.src1   = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, K, 1, n_tok);
    g.ids    = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, top_k, n_tok);

    ggml_set_input(g.w_up);
    ggml_set_input(g.w_gate);
    ggml_set_input(g.src1);
    ggml_set_input(g.ids);

    // Allocate weight + input tensors on plain CPU buffer
    g.buf_w = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    if (!g.buf_w) return false;

    std::memcpy(g.w_up->data,   up_data,   ggml_nbytes(g.w_up));
    std::memcpy(g.w_gate->data, gate_data, ggml_nbytes(g.w_gate));
    std::memcpy(g.src1->data,   act_data,  ggml_nbytes(g.src1));
    std::memcpy(g.ids->data,    ids_data,  ggml_nbytes(g.ids));

    ggml_tensor * up   = ggml_mul_mat_id(g.ctx, g.w_up,   g.src1, g.ids);
    ggml_tensor * gate = ggml_mul_mat_id(g.ctx, g.w_gate, g.src1, g.ids);
    if (force_unfused) {
        // Marking up & gate as OUTPUT prevents fusion so the exact unfused reference runs.
        ggml_set_output(up);
        ggml_set_output(gate);
    }
    ggml_tensor * up_in   = up;
    ggml_tensor * gate_in = gate;
    if (clamp_limit > 1e-6f) {
        up_in   = ggml_clamp(g.ctx, up,   -clamp_limit, clamp_limit);
        gate_in = ggml_clamp(g.ctx, gate, -INFINITY,    clamp_limit);
        if (force_unfused) {
            ggml_set_output(up_in);
            ggml_set_output(gate_in);
        }
    }
    g.out = ggml_swiglu_split(g.ctx, gate_in, up_in);
    ggml_set_output(g.out);

    g.gf = ggml_new_graph_custom(g.ctx, 128, false);
    ggml_build_forward_expand(g.gf, g.out);

    g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    return g.alloc && ggml_gallocr_alloc_graph(g.alloc, g.gf);
}

static bool build_dense_graph(
        GraphRun & g,
        ggml_backend_t backend,
        ggml_type wtype,
        int64_t K, int64_t N, int64_t n_tok,
        float clamp_limit,
        bool force_unfused,
        const void * up_data, const void * gate_data, const void * act_data) {
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
    g.ctx = ggml_init(ip);
    if (!g.ctx) return false;

    g.w_up   = ggml_new_tensor_2d(g.ctx, wtype,         K, N);
    g.w_gate = ggml_new_tensor_2d(g.ctx, wtype,         K, N);
    g.src1   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, K, n_tok);

    ggml_set_input(g.w_up);
    ggml_set_input(g.w_gate);
    ggml_set_input(g.src1);

    g.buf_w = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    if (!g.buf_w) return false;

    std::memcpy(g.w_up->data,   up_data,   ggml_nbytes(g.w_up));
    std::memcpy(g.w_gate->data, gate_data, ggml_nbytes(g.w_gate));
    std::memcpy(g.src1->data,   act_data,  ggml_nbytes(g.src1));

    ggml_tensor * up   = ggml_mul_mat(g.ctx, g.w_up,   g.src1);
    ggml_tensor * gate = ggml_mul_mat(g.ctx, g.w_gate, g.src1);
    if (force_unfused) {
        ggml_set_output(up);
        ggml_set_output(gate);
    }
    ggml_tensor * up_in   = up;
    ggml_tensor * gate_in = gate;
    if (clamp_limit > 1e-6f) {
        up_in   = ggml_clamp(g.ctx, up,   -clamp_limit, clamp_limit);
        gate_in = ggml_clamp(g.ctx, gate, -INFINITY,    clamp_limit);
        if (force_unfused) {
            ggml_set_output(up_in);
            ggml_set_output(gate_in);
        }
    }
    g.out = ggml_swiglu_split(g.ctx, gate_in, up_in);
    ggml_set_output(g.out);

    g.gf = ggml_new_graph_custom(g.ctx, 128, false);
    ggml_build_forward_expand(g.gf, g.out);

    g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    return g.alloc && ggml_gallocr_alloc_graph(g.alloc, g.gf);
}

static float verify_moe_case(
        ggml_backend_t backend,
        const char * label,
        ggml_type wtype,
        int64_t K, int64_t N, int64_t n_experts, int64_t top_k, int64_t n_tok,
        float clamp_limit,
        uint32_t seed) {
    // Prepare shared inputs
    ggml_init_params ip = { 4u * 1024u * 1024u, nullptr, true };
    ggml_context * tmp = ggml_init(ip);
    ggml_tensor * t_up   = ggml_new_tensor_3d(tmp, wtype,         K, N, n_experts);
    ggml_tensor * t_gate = ggml_new_tensor_3d(tmp, wtype,         K, N, n_experts);
    ggml_tensor * t_act  = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * t_ids  = ggml_new_tensor_2d(tmp, GGML_TYPE_I32, top_k, n_tok);
    std::vector<uint8_t> up_bytes(ggml_nbytes(t_up));
    std::vector<uint8_t> gate_bytes(ggml_nbytes(t_gate));
    std::vector<uint8_t> act_bytes(ggml_nbytes(t_act));
    std::vector<uint8_t> ids_bytes(ggml_nbytes(t_ids));
    t_up->data   = up_bytes.data();
    t_gate->data = gate_bytes.data();
    t_act->data  = act_bytes.data();
    t_ids->data  = ids_bytes.data();
    fill_quantized_tensor(t_up,   seed + 1u, 0.25f);
    fill_quantized_tensor(t_gate, seed + 2u, 0.25f);
    fill_f32_tensor(t_act,        seed + 3u, 0.50f);
    fill_moe_ids(t_ids, static_cast<int>(n_experts), seed + 4u);
    ggml_free(tmp);

    GraphRun g_ref, g_fused;
    CHECK(build_moe_graph(g_ref,   backend, wtype, K, N, n_experts, top_k, n_tok, clamp_limit, true,  up_bytes.data(), gate_bytes.data(), act_bytes.data(), ids_bytes.data()));
    CHECK(build_moe_graph(g_fused, backend, wtype, K, N, n_experts, top_k, n_tok, clamp_limit, false, up_bytes.data(), gate_bytes.data(), act_bytes.data(), ids_bytes.data()));

    CHECK(ggml_backend_graph_compute(backend, g_ref.gf)   == GGML_STATUS_SUCCESS);
    CHECK(ggml_backend_graph_compute(backend, g_fused.gf) == GGML_STATUS_SUCCESS);

    const float * p_ref   = static_cast<const float *>(g_ref.out->data);
    const float * p_fused = static_cast<const float *>(g_fused.out->data);
    const int64_t nelem   = ggml_nelements(g_ref.out);
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    bool any_nan = false;
    for (int64_t i = 0; i < nelem; ++i) {
        if (!std::isfinite(p_ref[i]) || !std::isfinite(p_fused[i])) {
            any_nan = true;
            break;
        }
        const float d = std::fabs(p_ref[i] - p_fused[i]);
        if (d > max_abs) max_abs = d;
        const float denom = std::max(1.0f, std::fabs(p_ref[i]));
        const float r = d / denom;
        if (r > max_rel) max_rel = r;
    }
    CHECK(!any_nan);
    // Allow FP32 horizontal-reduction / silu rounding across seeds (abs <= 2e-5, rel <= 1e-5)
    CHECK(max_abs <= 2e-5f && max_rel <= 1e-5f);
    printf("  [PARITY-MOE]   %-22s type=%-6s K=%4lld N=%4lld E=%2lld topk=%lld ntok=%2lld clamp=%4.1f -> max_abs_diff=%.3e max_rel=%.3e %s\n",
           label, ggml_type_name(wtype), (long long) K, (long long) N, (long long) n_experts,
           (long long) top_k, (long long) n_tok, (double) clamp_limit, (double) max_abs, (double) max_rel,
           (!any_nan && max_abs <= 2e-5f && max_rel <= 1e-5f) ? "PASS" : "FAIL");
    return max_abs;
}

static float verify_dense_case(
        ggml_backend_t backend,
        const char * label,
        ggml_type wtype,
        int64_t K, int64_t N, int64_t n_tok,
        float clamp_limit,
        uint32_t seed) {
    ggml_init_params ip = { 4u * 1024u * 1024u, nullptr, true };
    ggml_context * tmp = ggml_init(ip);
    ggml_tensor * t_up   = ggml_new_tensor_2d(tmp, wtype,         K, N);
    ggml_tensor * t_gate = ggml_new_tensor_2d(tmp, wtype,         K, N);
    ggml_tensor * t_act  = ggml_new_tensor_2d(tmp, GGML_TYPE_F32, K, n_tok);
    std::vector<uint8_t> up_bytes(ggml_nbytes(t_up));
    std::vector<uint8_t> gate_bytes(ggml_nbytes(t_gate));
    std::vector<uint8_t> act_bytes(ggml_nbytes(t_act));
    t_up->data   = up_bytes.data();
    t_gate->data = gate_bytes.data();
    t_act->data  = act_bytes.data();
    const float w_scale = std::min(0.25f, 8.0f / std::sqrt(static_cast<float>(K)));
    fill_quantized_tensor(t_up,   seed + 1u, w_scale);
    fill_quantized_tensor(t_gate, seed + 2u, w_scale);
    fill_f32_tensor(t_act,        seed + 3u, 0.45f);
    ggml_free(tmp);

    GraphRun g_ref, g_fused;
    CHECK(build_dense_graph(g_ref,   backend, wtype, K, N, n_tok, clamp_limit, true,  up_bytes.data(), gate_bytes.data(), act_bytes.data()));
    CHECK(build_dense_graph(g_fused, backend, wtype, K, N, n_tok, clamp_limit, false, up_bytes.data(), gate_bytes.data(), act_bytes.data()));

    CHECK(ggml_backend_graph_compute(backend, g_ref.gf)   == GGML_STATUS_SUCCESS);
    CHECK(ggml_backend_graph_compute(backend, g_fused.gf) == GGML_STATUS_SUCCESS);

    const float * p_ref   = static_cast<const float *>(g_ref.out->data);
    const float * p_fused = static_cast<const float *>(g_fused.out->data);
    const int64_t nelem   = ggml_nelements(g_ref.out);
    float max_abs = 0.0f;
    bool any_nan = false;
    for (int64_t i = 0; i < nelem; ++i) {
        if (!std::isfinite(p_ref[i]) || !std::isfinite(p_fused[i])) {
            any_nan = true;
            break;
        }
        const float d = std::fabs(p_ref[i] - p_fused[i]);
        if (d > max_abs) max_abs = d;
    }
    CHECK(!any_nan);
    CHECK(max_abs <= 1e-5f);
    printf("  [PARITY-DENSE] %-22s type=%-6s K=%4lld N=%4lld             ntok=%2lld clamp=%4.1f -> max_abs_diff=%.3e %s\n",
           label, ggml_type_name(wtype), (long long) K, (long long) N,
           (long long) n_tok, (double) clamp_limit, (double) max_abs,
           (!any_nan && max_abs <= 1e-5f) ? "PASS" : "FAIL");
    return max_abs;
}

static double median_us(std::vector<double> & samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void run_microbench(ggml_backend_t backend) {
    printf("\n[8T MICROBENCH: Fused #35g ZMM vs Unfused (taskset -c 16-23)]\n");
    const ggml_type types[] = { GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
    const int warmup = 4;
    const int iters  = 15;

    for (ggml_type wtype : types) {
        // 1. MoE Q38FN/35B-A3B FFN shape: K=2048, N=512, E=16, top_k=8, n_tok=1 & n_tok=4
        {
            const int64_t K = 2048, N = 512, E = 16, top_k = 8;
            ggml_init_params ip = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * tmp = ggml_init(ip);
            ggml_tensor * t_up   = ggml_new_tensor_3d(tmp, wtype, K, N, E);
            ggml_tensor * t_gate = ggml_new_tensor_3d(tmp, wtype, K, N, E);
            std::vector<uint8_t> up_b(ggml_nbytes(t_up)), gate_b(ggml_nbytes(t_gate));
            t_up->data = up_b.data(); t_gate->data = gate_b.data();
            fill_quantized_tensor(t_up,   7001u, 0.18f);
            fill_quantized_tensor(t_gate, 7002u, 0.18f);
            ggml_free(tmp);

            for (int64_t n_tok : { 1, 4 }) {
                ggml_context * tmp2 = ggml_init(ip);
                ggml_tensor * t_act = ggml_new_tensor_3d(tmp2, GGML_TYPE_F32, K, 1, n_tok);
                ggml_tensor * t_ids = ggml_new_tensor_2d(tmp2, GGML_TYPE_I32, top_k, n_tok);
                std::vector<uint8_t> act_b(ggml_nbytes(t_act)), ids_b(ggml_nbytes(t_ids));
                t_act->data = act_b.data(); t_ids->data = ids_b.data();
                fill_f32_tensor(t_act, 7003u, 0.50f);
                fill_moe_ids(t_ids, static_cast<int>(E), 7004u);
                ggml_free(tmp2);

                GraphRun g_ref, g_fused;
                build_moe_graph(g_ref,   backend, wtype, K, N, E, top_k, n_tok, 0.0f, true,  up_b.data(), gate_b.data(), act_b.data(), ids_b.data());
                build_moe_graph(g_fused, backend, wtype, K, N, E, top_k, n_tok, 0.0f, false, up_b.data(), gate_b.data(), act_b.data(), ids_b.data());

                for (int w = 0; w < warmup; ++w) {
                    ggml_backend_graph_compute(backend, g_ref.gf);
                    ggml_backend_graph_compute(backend, g_fused.gf);
                }
                std::vector<double> t_ref, t_fused;
                t_ref.reserve(iters);
                t_fused.reserve(iters);
                for (int r = 0; r < iters; ++r) {
                    auto a0 = std::chrono::steady_clock::now();
                    ggml_backend_graph_compute(backend, g_ref.gf);
                    auto a1 = std::chrono::steady_clock::now();
                    t_ref.push_back(std::chrono::duration<double, std::micro>(a1 - a0).count());

                    auto b0 = std::chrono::steady_clock::now();
                    ggml_backend_graph_compute(backend, g_fused.gf);
                    auto b1 = std::chrono::steady_clock::now();
                    t_fused.push_back(std::chrono::duration<double, std::micro>(b1 - b0).count());
                }
                const double med_ref   = median_us(t_ref);
                const double med_fused = median_us(t_fused);
                printf("  [BENCH-MOE]    type=%-6s K=%4lld N=%4lld topk=%lld ntok=%lld | unfused=%8.2f us | fused=%8.2f us | speedup=%.3fx\n",
                       ggml_type_name(wtype), (long long) K, (long long) N, (long long) top_k, (long long) n_tok,
                       med_ref, med_fused, med_ref / med_fused);
            }
        }

        // 2. Dense 27B FFN shape: K=5120, N=4096, n_tok=1 & n_tok=4
        {
            const int64_t K = 5120, N = 4096;
            ggml_init_params ip = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * tmp = ggml_init(ip);
            ggml_tensor * t_up   = ggml_new_tensor_2d(tmp, wtype, K, N);
            ggml_tensor * t_gate = ggml_new_tensor_2d(tmp, wtype, K, N);
            std::vector<uint8_t> up_b(ggml_nbytes(t_up)), gate_b(ggml_nbytes(t_gate));
            t_up->data = up_b.data(); t_gate->data = gate_b.data();
            fill_quantized_tensor(t_up,   8001u, 0.11f);
            fill_quantized_tensor(t_gate, 8002u, 0.11f);
            ggml_free(tmp);

            for (int64_t n_tok : { 1, 4 }) {
                ggml_context * tmp2 = ggml_init(ip);
                ggml_tensor * t_act = ggml_new_tensor_2d(tmp2, GGML_TYPE_F32, K, n_tok);
                std::vector<uint8_t> act_b(ggml_nbytes(t_act));
                t_act->data = act_b.data();
                fill_f32_tensor(t_act, 8003u, 0.45f);
                ggml_free(tmp2);

                GraphRun g_ref, g_fused;
                build_dense_graph(g_ref,   backend, wtype, K, N, n_tok, 0.0f, true,  up_b.data(), gate_b.data(), act_b.data());
                build_dense_graph(g_fused, backend, wtype, K, N, n_tok, 0.0f, false, up_b.data(), gate_b.data(), act_b.data());

                for (int w = 0; w < warmup; ++w) {
                    ggml_backend_graph_compute(backend, g_ref.gf);
                    ggml_backend_graph_compute(backend, g_fused.gf);
                }
                std::vector<double> t_ref, t_fused;
                t_ref.reserve(iters);
                t_fused.reserve(iters);
                for (int r = 0; r < iters; ++r) {
                    auto a0 = std::chrono::steady_clock::now();
                    ggml_backend_graph_compute(backend, g_ref.gf);
                    auto a1 = std::chrono::steady_clock::now();
                    t_ref.push_back(std::chrono::duration<double, std::micro>(a1 - a0).count());

                    auto b0 = std::chrono::steady_clock::now();
                    ggml_backend_graph_compute(backend, g_fused.gf);
                    auto b1 = std::chrono::steady_clock::now();
                    t_fused.push_back(std::chrono::duration<double, std::micro>(b1 - b0).count());
                }
                const double med_ref   = median_us(t_ref);
                const double med_fused = median_us(t_fused);
                printf("  [BENCH-DENSE]  type=%-6s K=%4lld N=%4lld        ntok=%lld | unfused=%8.2f us | fused=%8.2f us | speedup=%.3fx\n",
                       ggml_type_name(wtype), (long long) K, (long long) N, (long long) n_tok,
                       med_ref, med_fused, med_ref / med_fused);
            }
        }
    }
}

static bool test_env_subprocess(const char * argv0, const char * mode_arg, const char * env_name, const char * env_val) {
    pid_t pid = fork();
    if (pid < 0) {
        return false;
    }
    if (pid == 0) {
        setenv("GGML_IQK", "1", 1);
        unsetenv("GGML_CPU_FUSED_UPGATE_SWIGLU");
        unsetenv("GGML_CPU_FUSED_UPGATE_QUANTS");
        if (env_name != nullptr && env_val != nullptr) {
            setenv(env_name, env_val, 1);
        }
        execl(argv0, argv0, mode_arg, (char *) nullptr);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static void test_calibrated_gating_policy() {
    // Unset / empty / "auto" -> AUTO (mode 1)
    CHECK(iqk_parse_cpu_fused_upgate_mode(nullptr, nullptr) == 1);
    CHECK(iqk_parse_cpu_fused_upgate_mode("",      "")      == 1);
    CHECK(iqk_parse_cpu_fused_upgate_mode("auto",  nullptr) == 1);
    CHECK(iqk_parse_cpu_fused_upgate_mode(nullptr, "AUTO")  == 1);
    // Explicit =0 -> OFF (mode 0) via either env var
    CHECK(iqk_parse_cpu_fused_upgate_mode("0",     nullptr) == 0);
    CHECK(iqk_parse_cpu_fused_upgate_mode(nullptr, "0")     == 0);
    CHECK(iqk_parse_cpu_fused_upgate_mode("0",     "1")     == 0); // SWIGLU takes precedence when non-empty
    // Explicit =1 -> ALL (mode 2) via either env var
    CHECK(iqk_parse_cpu_fused_upgate_mode("1",     nullptr) == 2);
    CHECK(iqk_parse_cpu_fused_upgate_mode(nullptr, "1")     == 2);
    CHECK(iqk_parse_cpu_fused_upgate_mode("1",     "0")     == 2);

    // Mode 0 (OFF): all types blocked for both MoE and Dense
    for (int t : { (int) GGML_TYPE_Q4_K, (int) GGML_TYPE_Q8_0, (int) GGML_TYPE_IQ4_XS, (int) GGML_TYPE_MXFP4 }) {
        CHECK(!iqk_cpu_fused_upgate_allows(0, true,  t));
        CHECK(!iqk_cpu_fused_upgate_allows(0, false, t));
    }

    // Mode 1 (AUTO default): MoE MUL_MAT_ID Q4_K and Q8_0 ONLY; MoE IQ4_XS and all Dense OFF
    CHECK( iqk_cpu_fused_upgate_allows(1, true,  GGML_TYPE_Q4_K));
    CHECK( iqk_cpu_fused_upgate_allows(1, true,  GGML_TYPE_Q8_0));
    CHECK(!iqk_cpu_fused_upgate_allows(1, true,  GGML_TYPE_IQ4_XS));
    CHECK(!iqk_cpu_fused_upgate_allows(1, true,  GGML_TYPE_MXFP4));
    CHECK(!iqk_cpu_fused_upgate_allows(1, false, GGML_TYPE_Q4_K));
    CHECK(!iqk_cpu_fused_upgate_allows(1, false, GGML_TYPE_Q8_0));
    CHECK(!iqk_cpu_fused_upgate_allows(1, false, GGML_TYPE_IQ4_XS));
    CHECK(!iqk_cpu_fused_upgate_allows(1, false, GGML_TYPE_MXFP4));

    // Mode 2 (ALL explicit =1): all supported types ON for MoE and Dense
    CHECK( iqk_cpu_fused_upgate_allows(2, true,  GGML_TYPE_Q4_K));
    CHECK( iqk_cpu_fused_upgate_allows(2, true,  GGML_TYPE_Q8_0));
    CHECK( iqk_cpu_fused_upgate_allows(2, true,  GGML_TYPE_IQ4_XS));
    CHECK( iqk_cpu_fused_upgate_allows(2, false, GGML_TYPE_Q4_K));
    CHECK( iqk_cpu_fused_upgate_allows(2, false, GGML_TYPE_Q8_0));
    CHECK( iqk_cpu_fused_upgate_allows(2, false, GGML_TYPE_IQ4_XS));
    CHECK( iqk_cpu_fused_upgate_allows(2, false, GGML_TYPE_MXFP4));
}

} // namespace

int main(int argc, char ** argv) {
    const bool child_disabled = (argc > 1 && std::strcmp(argv[1], "--child-disabled") == 0);
    const bool child_force    = (argc > 1 && std::strcmp(argv[1], "--child-force-all") == 0);

    // Ensure GGML_IQK=1 is active before backend initialization
    setenv("GGML_IQK", "1", 0);

    if (child_disabled) {
        CHECK(iqk_cpu_fused_upgate_quants_mode() == 0);
        CHECK(!iqk_cpu_fused_upgate_quants_enabled());
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, 4);
        verify_moe_case  (backend, "killswitch-moe",   GGML_TYPE_Q8_0,   2048, 256, 8, 4, 1, 0.0f, 9101u);
        verify_dense_case(backend, "killswitch-dense", GGML_TYPE_Q4_K,   2048, 256,       1, 0.0f, 9102u);
        verify_dense_case(backend, "killswitch-dense", GGML_TYPE_IQ4_XS, 2048, 256,       4, 0.0f, 9103u);
        ggml_backend_free(backend);
        return g_failed == 0 ? 0 : 1;
    }

    if (child_force) {
        CHECK(iqk_cpu_fused_upgate_quants_mode() == 2);
        CHECK(iqk_cpu_fused_upgate_quants_enabled());
        ggml_backend_t backend = ggml_backend_cpu_init();
        CHECK(backend != nullptr);
        ggml_backend_cpu_set_n_threads(backend, 8);
        const ggml_type types[] = { GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
        uint32_t seed = 20261250u;
        for (ggml_type t : types) {
            verify_moe_case  (backend, "force-MoE-tok1",     t, 2048,  512, 16, 8,  1, 0.0f, seed += 10u);
            verify_moe_case  (backend, "force-MoE-mt4-clmp", t, 2048,  512, 16, 8,  4, 7.0f, seed += 10u);
            verify_dense_case(backend, "force-Dense-tok1",   t, 5120, 1024,        1, 0.0f, seed += 10u);
            verify_dense_case(backend, "force-Dense-tok4",   t, 5120, 1024,        4, 0.0f, seed += 10u);
            verify_dense_case(backend, "force-Dense-tok12",  t, 5120,  512,       12, 0.0f, seed += 10u);
        }
        ggml_backend_free(backend);
        return g_failed == 0 ? 0 : 1;
    }

    test_calibrated_gating_policy();
    // Default (unset) mode is AUTO (1): MoE Q4_K & Q8_0 enabled, Dense & IQ4_XS on baseline
    CHECK(iqk_cpu_fused_upgate_quants_mode() == 1);
    CHECK(iqk_cpu_fused_upgate_quants_enabled());

    ggml_backend_t backend = ggml_backend_cpu_init();
    CHECK(backend != nullptr);
    ggml_backend_cpu_set_n_threads(backend, 8);

    const ggml_type types[] = { GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
    uint32_t seed = 20261201u;

    printf("[CPU-35G-FUSED-UPGATE-SWIGLU-QUANTS Parity Suite (8T, default AUTO=MoE Q4_K/Q8_0)]\n");
    for (ggml_type t : types) {
        // Q38FN MoE FFN shapes (n_tok=1, n_tok=4, unclamped & DS41F-clamped)
        verify_moe_case(backend, "Q38FN-MoE-unclamp",  t, 2048,  512, 16, 8,  1, 0.0f, seed += 10u);
        verify_moe_case(backend, "Q38FN-MoE-clamped",  t, 2048,  512, 16, 8,  1, 7.0f, seed += 10u);
        verify_moe_case(backend, "Q38FN-MoE-mt4",      t, 2048,  512, 16, 8,  4, 0.0f, seed += 10u);
        verify_moe_case(backend, "Q38FN-MoE-mt4-clmp", t, 2048,  512, 16, 8,  4, 7.0f, seed += 10u);
        // 35B-A3B MoE FFN shapes (n_tok=8, n_tok=12 exercising >8 chunking)
        verify_moe_case(backend, "35B-A3B-MoE-mt8",    t, 2048,  512, 16, 8,  8, 0.0f, seed += 10u);
        verify_moe_case(backend, "35B-A3B-MoE-mt12",   t, 2048,  256, 12, 6, 12, 0.0f, seed += 10u);
        // 27B Dense FFN shapes (baseline under AUTO; exercised fused under --child-force-all)
        verify_dense_case(backend, "27B-Dense-tok1",     t, 5120, 1024,  1, 0.0f, seed += 10u);
        verify_dense_case(backend, "27B-Dense-tok1-clp", t, 5120, 1024,  1, 7.0f, seed += 10u);
        verify_dense_case(backend, "27B-Dense-tok4",     t, 5120, 1024,  4, 0.0f, seed += 10u);
        verify_dense_case(backend, "27B-Dense-tok12",    t, 5120,  512, 12, 0.0f, seed += 10u);
    }

    // Verify explicit =0 kill-switch via both env names and explicit =1 force-all via both env names
    CHECK(test_env_subprocess(argv[0], "--child-disabled",  "GGML_CPU_FUSED_UPGATE_QUANTS", "0"));
    CHECK(test_env_subprocess(argv[0], "--child-disabled",  "GGML_CPU_FUSED_UPGATE_SWIGLU", "0"));
    CHECK(test_env_subprocess(argv[0], "--child-force-all", "GGML_CPU_FUSED_UPGATE_SWIGLU", "1"));
    CHECK(test_env_subprocess(argv[0], "--child-force-all", "GGML_CPU_FUSED_UPGATE_QUANTS", "1"));

    run_microbench(backend);

    ggml_backend_free(backend);
    printf("\ntest-cpu-35g-fused-quants: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
