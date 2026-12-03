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

#define CAFE5_CHECK(x) do { if (!(x)) { std::fprintf(stderr, "check failed: %s (%s:%d)\n", #x, __FILE__, __LINE__); std::exit(1); } } while (0)

static void run(int tokens, int snapshots, int H = 16, int n_threads = 8, bool exact = false) {
    constexpr int S = 128;
    ggml_init_params ip = { 256*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    CAFE5_CHECK(ctx != nullptr);
    auto tensor = [&](int a, int b, int c, int d) { return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c, d); };
    ggml_tensor * q = tensor(S, H, tokens, 1);
    ggml_tensor * k = tensor(S, H, tokens, 1);
    ggml_tensor * v = tensor(S, H, tokens, 1);
    ggml_tensor * alpha = tensor(H, tokens, 1, 1);
    ggml_tensor * beta = tensor(1, H, tokens, 1);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * state0 = tensor(S, S, H, 1);
    ggml_tensor * state1 = tensor(S, S, H, 1);
    std::mt19937 gen(817 + tokens + snapshots + H);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto fill = [&](ggml_tensor * t, float scale) {
        float * p = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = scale * dist(gen);
    };
    fill(q, 0.1f); fill(k, 0.1f); fill(v, 0.5f); fill(alpha, 4.0f); fill(beta, 3.0f);
    fill(dt, 1.0f); fill(state0, 0.1f);
    for (int i = 0; i < H; ++i) static_cast<float *>(a->data)[i] = -0.1f - 0.5f * std::abs(dist(gen));
    std::memcpy(state1->data, state0->data, ggml_nbytes(state0));
    ggml_tensor * gate = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a), 1, H, tokens, 1);
    ggml_tensor * raw = ggml_reshape_4d(ctx, alpha, 1, H, tokens, 1);
    ggml_tensor * baseline = ggml_gated_delta_net(ctx, q, k, v, gate, ggml_sigmoid(ctx, beta), state0, snapshots);
    ggml_tensor * fused = ggml_gated_delta_net(ctx, q, k, v, raw, beta, state1, snapshots);
    ggml_gated_delta_net_set_raw_gates(fused, a, dt);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, baseline);
    ggml_build_forward_expand(graph, fused);
    const int64_t output_n = S * H * tokens;
    const int64_t state_n = S * S * H;
    for (int step = 0; step < 2; ++step) {
        CAFE5_CHECK(ggml_graph_compute_with_ctx(ctx, graph, n_threads) == GGML_STATUS_SUCCESS);
        const float * ref = static_cast<float *>(baseline->data);
        const float * got = static_cast<float *>(fused->data);
        float out_diff = 0, state_diff = 0;
        for (int64_t i = 0; i < output_n; ++i) { CAFE5_CHECK(std::isfinite(ref[i]) && std::isfinite(got[i])); out_diff = std::max(out_diff, std::abs(ref[i] - got[i])); }
        for (int64_t i = 0; i < state_n; ++i) { CAFE5_CHECK(std::isfinite(ref[output_n+i]) && std::isfinite(got[output_n+i])); state_diff = std::max(state_diff, std::abs(ref[output_n+i] - got[output_n+i])); }
        std::printf("tokens=%d snapshots=%d H=%d threads=%d step=%d output=%g state=%g\n", tokens, snapshots, H, n_threads, step, out_diff, state_diff);
        if (exact) CAFE5_CHECK(out_diff == 0.0f && state_diff == 0.0f);
        else CAFE5_CHECK(out_diff < 1e-5f && state_diff < 1e-5f);
        std::memcpy(state0->data, ref + output_n, state_n * sizeof(float));
        std::memcpy(state1->data, got + output_n, state_n * sizeof(float));
    }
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
    for (const char * mode : { "0", "2" }) {
        const pid_t child = fork();
        CAFE5_CHECK(child >= 0);
        if (child == 0) {
            CAFE5_CHECK(setenv("GGML_CPU_GDN_ROW_TILE", mode, 1) == 0);
            run(1, 1);
            run(5, 1);
            run(5, 5);
            run(24, 1, 48, 4, true);
            run(64, 1, 48, 4, true);
            run_rollback();
            std::exit(0);
        }
        int status = 0;
        CAFE5_CHECK(waitpid(child, &status, 0) == child);
        CAFE5_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
}
