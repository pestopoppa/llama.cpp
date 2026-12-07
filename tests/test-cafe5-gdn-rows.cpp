#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

#define CAFE5_CHECK(x) do { if (!(x)) { std::fprintf(stderr, "check failed: %s (%s:%d)\n", #x, __FILE__, __LINE__); std::exit(1); } } while (0)

struct totals { long long cases = 0; long long strided = 0; double max_abs_diff = 0.0; };
static totals g_totals;

// Raw-gates op vs. the unfused graph sigmoid(beta), ssm_a * softplus(alpha + ssm_dt), required bit-identical.
// strided: beta and alpha are the two halves of one [2*H, T] tensor, viewed as qwen4exp views its merged projection.
static void run(int tokens, int snapshots, int H, int n_threads, bool strided) {
    constexpr int S = 128;
    ggml_init_params ip = { 256*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    CAFE5_CHECK(ctx != nullptr);
    auto tensor = [&](int a, int b, int c, int d) { return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c, d); };
    std::mt19937 gen(817 + tokens + snapshots + H);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto fill = [&](ggml_tensor * t, float scale) {
        float * p = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = scale * dist(gen);
    };
    ggml_tensor * q = tensor(S, H, tokens, 1);
    ggml_tensor * k = tensor(S, H, tokens, 1);
    ggml_tensor * v = tensor(S, H, tokens, 1);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * state0 = tensor(S, S, H, 1);
    ggml_tensor * state1 = tensor(S, S, H, 1);
    fill(q, 0.1f); fill(k, 0.1f); fill(v, 0.5f); fill(dt, 1.0f); fill(state0, 0.1f);
    for (int i = 0; i < H; ++i) static_cast<float *>(a->data)[i] = -0.1f - 0.5f * std::abs(dist(gen));
    std::memcpy(state1->data, state0->data, ggml_nbytes(state0));

    ggml_tensor * alpha;
    ggml_tensor * beta;
    ggml_tensor * raw;
    if (strided) {
        ggml_tensor * ba = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*H, tokens);
        fill(ba, 4.0f);
        beta  = ggml_view_4d(ctx, ba, 1, H, tokens, 1, ggml_element_size(ba), ba->nb[1], ba->nb[1]*tokens, 0);
        alpha = ggml_view_3d(ctx, ba, H, tokens, 1, ba->nb[1], ba->nb[1]*tokens, ggml_row_size(ba->type, H));
        raw   = ggml_view_4d(ctx, alpha, 1, H, tokens, 1, ggml_element_size(alpha), alpha->nb[1], alpha->nb[2], 0);
        CAFE5_CHECK(tokens == 1 || (!ggml_is_contiguous(beta) && !ggml_is_contiguous(raw)));
    } else {
        alpha = tensor(H, tokens, 1, 1);
        beta  = tensor(1, H, tokens, 1);
        fill(alpha, 4.0f); fill(beta, 3.0f);
        raw   = ggml_reshape_4d(ctx, alpha, 1, H, tokens, 1);
    }
    ggml_tensor * gate = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a), 1, H, tokens, 1);
    ggml_tensor * baseline = ggml_gated_delta_net(ctx, q, k, v, gate, ggml_sigmoid(ctx, beta), state0, snapshots);
    ggml_tensor * fused = ggml_gated_delta_net(ctx, q, k, v, raw, beta, state1, snapshots);
    ggml_gated_delta_net_set_raw_gates(fused, a, dt);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, baseline);
    ggml_build_forward_expand(graph, fused);
    const int64_t output_n = (int64_t) S * H * tokens;
    const int64_t state_n  = (int64_t) S * S * H;
    const int64_t total_n  = output_n + state_n * std::min(tokens, snapshots); // only these slots are written
    for (int step = 0; step < 2; ++step) {
        CAFE5_CHECK(ggml_graph_compute_with_ctx(ctx, graph, n_threads) == GGML_STATUS_SUCCESS);
        const float * ref = static_cast<float *>(baseline->data);
        const float * got = static_cast<float *>(fused->data);
        float diff = 0;
        for (int64_t i = 0; i < total_n; ++i) {
            CAFE5_CHECK(std::isfinite(ref[i]) && std::isfinite(got[i]));
            diff = std::max(diff, std::abs(ref[i] - got[i]));
        }
        g_totals.max_abs_diff = std::max(g_totals.max_abs_diff, (double) diff);
        if (std::memcmp(ref, got, total_n * sizeof(float)) != 0) {
            std::fprintf(stderr, "MISMATCH tokens=%d snapshots=%d H=%d threads=%d strided=%d step=%d max_abs_diff=%g\n",
                    tokens, snapshots, H, n_threads, strided, step, diff);
            std::exit(1);
        }
        std::memcpy(state0->data, ref + output_n, state_n * sizeof(float));
        std::memcpy(state1->data, got + output_n, state_n * sizeof(float));
    }
    g_totals.cases++;
    g_totals.strided += strided && tokens > 1;
    ggml_free(ctx);
}

// P4/P5 rollback: 5-token verify with K=5, accept 3 tokens (slot 2), continue 4 tokens from it.
static void run_rollback() {
    constexpr int S = 128, H = 48, T1 = 5, K = 5, SLOT = 2, T2 = 4, NT = 4;
    ggml_init_params ip = { 256*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    CAFE5_CHECK(ctx != nullptr);
    auto tensor = [&](int a, int b, int c, int d) { return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c, d); };
    std::mt19937 gen(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto fill = [&](ggml_tensor * t, float scale) {
        float * p = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = scale * dist(gen);
    };
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    fill(dt, 1.0f);
    for (int i = 0; i < H; ++i) static_cast<float *>(a->data)[i] = -0.1f - 0.5f * std::abs(dist(gen));
    const int64_t state_n = (int64_t) S * S * H;
    ggml_tensor * st[2] = { tensor(S, S, H, 1), tensor(S, S, H, 1) };
    fill(st[0], 0.1f);
    std::memcpy(st[1]->data, st[0]->data, ggml_nbytes(st[0]));
    // returns {baseline, fused} results for one pass
    auto pass = [&](int tokens, int snaps, ggml_tensor * s0, ggml_tensor * s1, ggml_tensor ** out) {
        ggml_tensor * q = tensor(S, H, tokens, 1), * k = tensor(S, H, tokens, 1), * v = tensor(S, H, tokens, 1);
        ggml_tensor * alpha = tensor(H, tokens, 1, 1), * beta = tensor(1, H, tokens, 1);
        fill(q, 0.1f); fill(k, 0.1f); fill(v, 0.5f); fill(alpha, 4.0f); fill(beta, 3.0f);
        ggml_tensor * gate = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a), 1, H, tokens, 1);
        ggml_tensor * raw = ggml_reshape_4d(ctx, alpha, 1, H, tokens, 1);
        out[0] = ggml_gated_delta_net(ctx, q, k, v, gate, ggml_sigmoid(ctx, beta), s0, snaps);
        out[1] = ggml_gated_delta_net(ctx, q, k, v, raw, beta, s1, snaps);
        ggml_gated_delta_net_set_raw_gates(out[1], a, dt);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out[0]);
        ggml_build_forward_expand(graph, out[1]);
        CAFE5_CHECK(ggml_graph_compute_with_ctx(ctx, graph, NT) == GGML_STATUS_SUCCESS);
    };
    auto compare = [&](const char * tag, const float * ref, const float * got, int64_t n_out, int64_t off_state) {
        float out_diff = 0, state_diff = 0;
        for (int64_t i = 0; i < n_out; ++i) { CAFE5_CHECK(std::isfinite(ref[i]) && std::isfinite(got[i])); out_diff = std::max(out_diff, std::abs(ref[i] - got[i])); }
        for (int64_t i = 0; i < state_n; ++i) { CAFE5_CHECK(std::isfinite(ref[off_state+i]) && std::isfinite(got[off_state+i])); state_diff = std::max(state_diff, std::abs(ref[off_state+i] - got[off_state+i])); }
        std::printf("rollback %s output=%g state=%g\n", tag, out_diff, state_diff);
        CAFE5_CHECK(out_diff == 0.0f && state_diff == 0.0f);
    };
    ggml_tensor * verify[2];
    pass(T1, K, st[0], st[1], verify);
    const int64_t out1 = (int64_t) S * H * T1;
    const int64_t slot_off = out1 + SLOT * state_n;
    compare("verify", static_cast<float *>(verify[0]->data), static_cast<float *>(verify[1]->data), out1, slot_off);
    ggml_tensor * rs[2] = { tensor(S, S, H, 1), tensor(S, S, H, 1) };
    for (int j = 0; j < 2; ++j) std::memcpy(rs[j]->data, static_cast<float *>(verify[j]->data) + slot_off, state_n * sizeof(float));
    ggml_tensor * cont[2];
    pass(T2, 1, rs[0], rs[1], cont);
    const int64_t out2 = (int64_t) S * H * T2;
    compare("continue", static_cast<float *>(cont[0]->data), static_cast<float *>(cont[1]->data), out2, out2);
    ggml_free(ctx);
}

int main() {
    // each mode pins one GDN kernel (knobs are cached per process, hence fork) or one unfused softplus implementation
    struct mode { const char * name; std::vector<std::pair<const char *, const char *>> env; };
    const char * RT = "GGML_CPU_GDN_ROW_TILE", * CS = "GGML_CPU_GDN_COL_SHARD_AVX512", * CK = "GGML_CPU_GDN_CHUNK_OPT";
    const char * SP = "GGML_CPU_SOFTPLUS_LOG_AVX512", * SE = "GGML_CPU_FUSE_EXPF_AVX512";
    const std::vector<mode> modes = {
        { "one_chunk",              { {RT, "0"}, {CS, "0"}, {CK, "0"} } },
        { "rowtile_avx512",         { {RT, "2"}, {CS, "0"}, {CK, "0"} } },
        { "colshard_avx512",        { {CS, "1"}, {CK, "0"} } },
        { "chunk_avx512",           { {RT, "0"}, {CS, "0"}, {CK, "1"} } },
        { "defaults",               {} },
        { "softplus_opt31",         { {SP, "0"} } },
        { "softplus_libm",          { {SP, "0"}, {SE, "0"} } },
        { "no_gate_fuse",           { {"GGML_CPU_GDN_GATE_FUSE", "0"} } },
        { "no_tiny_solo",           { {"GGML_TINY_SOLO", "0"} } },
        { "no_tiny_solo_verify",    { {"GGML_CPU_TINY_SOLO_VERIFY", "0"} } },
        { "vec_sigmoid",            { {"GGML_VEC_SIGMOID", "1"} } },
    };
    long long n_ok = 0;
    for (const auto & m : modes) {
        std::fflush(stdout);
        const pid_t child = fork();
        CAFE5_CHECK(child >= 0);
        if (child == 0) {
            for (const auto & e : m.env) CAFE5_CHECK(setenv(e.first, e.second, 1) == 0);
            for (bool strided : { false, true }) {
                for (int n_threads : { 1, 8 }) {
                    // H = 36 has a 4-head tail after the 16-lane blocks, T = 5..9 crosses the tiny_solo row bounds
                    for (int H : { 16, 36, 48 }) {
                        for (int tokens : { 1, 3, 4, 5, 6, 8, 9 }) {
                            run(tokens, 1, H, n_threads, strided);
                            if (tokens > 1) run(tokens, tokens, H, n_threads, strided);
                        }
                    }
                    run(24,  1, 36, n_threads, strided);
                    run(64,  1, 48, n_threads, strided);
                    run(100, 1, 36, n_threads, strided);
                }
            }
            run_rollback();
            std::printf("%-20s cases=%lld (strided T>1: %lld) + rollback, max_abs_diff=%g OK\n",
                    m.name, g_totals.cases, g_totals.strided, g_totals.max_abs_diff);
            std::exit(0);
        }
        int status = 0;
        CAFE5_CHECK(waitpid(child, &status, 0) == child);
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            n_ok++;
        } else {
            std::fprintf(stderr, "%s FAILED\n", m.name);
        }
    }
    std::printf("%lld/%zu modes passed\n", n_ok, modes.size());
    return n_ok == (long long) modes.size() ? 0 : 1;
}
