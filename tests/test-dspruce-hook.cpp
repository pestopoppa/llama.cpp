// COLAB-DSPRUCE-CORRECTION-HEAD-PILOT-1: pure-CPU tests for the opt-in DSpruce correction head.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "llama-ext.h"
#include "llama-dspruce.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static const char * REAL = "/mnt/raid0/llm/models/colab-staging/dspruce-p2/dspruce-head-Q8_0.gguf";

// run the ggml CPU graph of the head on feat/pred [H, nb]; returns deltas[j] flattened [M * nb]
static std::vector<std::vector<float>> run_graph(const llama_dspruce_host & h, const std::vector<std::vector<float>> & feat,
        const std::vector<std::vector<float>> & pred, int nb) {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t bt = ggml_backend_get_default_buffer_type(be);
    llama_dspruce_head * head = llama_dspruce_head_create(h, bt);
    const int64_t H = head->H;
    ggml_init_params ip = { 1024 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> f, p;
    for (size_t j = 0; j < feat.size(); ++j) {
        f.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, nb));
        p.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, nb));
    }
    auto d = llama_dspruce_build_deltas(ctx, *head, f, p);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    for (auto * t : d) { ggml_build_forward_expand(gf, t); }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    for (size_t j = 0; j < feat.size(); ++j) {
        ggml_backend_tensor_set(f[j], feat[j].data(), 0, ggml_nbytes(f[j]));
        ggml_backend_tensor_set(p[j], pred[j].data(), 0, ggml_nbytes(p[j]));
    }
    ggml_backend_graph_compute(be, gf);
    std::vector<std::vector<float>> out;
    for (auto * t : d) {
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        out.push_back(std::move(v));
    }
    ggml_backend_buffer_free(buf); ggml_free(ctx); llama_dspruce_head_free(head); ggml_backend_free(be);
    return out;
}

static std::vector<double> deq(ggml_type t, const std::vector<uint8_t> & raw, size_t n) {
    std::vector<float> f(n);
    if (t == GGML_TYPE_F32) { memcpy(f.data(), raw.data(), n * 4); } else { ggml_get_type_traits(t)->to_float(raw.data(), f.data(), (int64_t) n); }
    return std::vector<double>(f.begin(), f.end());
}

// independent FP64 reference (per block column)
static std::vector<std::vector<double>> ref_fp64(const llama_dspruce_host & h, const std::vector<float> & x_cols_unused,
        const std::vector<std::vector<float>> & feat, const std::vector<std::vector<float>> & pred, int b) {
    (void) x_cols_unused;
    const int64_t H = h.H2 / 2, R = h.R, M = h.M;
    auto win = deq(h.w_in_type, h.w_in, (size_t) (h.H2 * R)), wout = deq(h.w_out_type, h.w_out, (size_t) (R * M));
    std::vector<double> s(R, 0.0);
    std::vector<std::vector<double>> out;
    for (size_t j = 0; j < feat.size(); ++j) {
        std::vector<double> z(R);
        for (int64_t r = 0; r < R; ++r) {
            double a = h.b_in[r];
            for (int64_t i = 0; i < H; ++i) { a += win[r * h.H2 + i] * feat[j][b * H + i]; }
            for (int64_t i = 0; i < H; ++i) { a += win[r * h.H2 + H + i] * pred[j][b * H + i]; }
            z[r] = std::tanh(a);
        }
        for (int64_t r = 0; r < R; ++r) {
            const double g = 1.0 / (1.0 + std::exp(-(double) h.gate[r]));
            s[r] = (j == 0 ? 0.0 : g * s[r]) + (1.0 - g) * z[r];
        }
        std::vector<double> dl(M);
        for (int64_t m = 0; m < M; ++m) { double a = 0; for (int64_t r = 0; r < R; ++r) { a += wout[m * R + r] * s[r]; } dl[m] = a; }
        out.push_back(std::move(dl));
    }
    return out;
}

static void write_synth(const char * path, const char * arch, int H, int R, int M, bool zero_out) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_u32(g, "dspruce.shortlist", M);
    gguf_set_val_u32(g, "dspruce.rank", R);
    gguf_set_val_u32(g, "dspruce.teacher_bins", 513);
    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, false };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * ts[4] = { ggml_new_tensor_1d(c, GGML_TYPE_F32, R), ggml_new_tensor_1d(c, GGML_TYPE_F32, R),
        ggml_new_tensor_2d(c, GGML_TYPE_F32, 2 * H, R), ggml_new_tensor_2d(c, GGML_TYPE_F32, R, M) };
    const char * nm[4] = { "gate", "input.bias", "input.weight", "output.weight" };
    std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 0.3f);
    for (int i = 0; i < 4; ++i) {
        ggml_set_name(ts[i], nm[i]);
        float * d = (float *) ts[i]->data;
        for (int64_t k = 0; k < ggml_nelements(ts[i]); ++k) { d[k] = (i == 3 && zero_out) ? 0.0f : nd(rng); }
        gguf_add_tensor(g, ts[i]);
    }
    gguf_write_to_file(g, path, false);
    gguf_free(g); ggml_free(c);
}

int main() {
    setenv("LLAMA_DSPRUCE_HEAD", "", 1);
    // 1. default OFF
    unsetenv("LLAMA_DSPRUCE_HEAD");
    CHECK(!llama_dspruce_is_active());
    CHECK(llama_dspruce_shortlist_size() == 0);
    setenv("LLAMA_DSPRUCE_HEAD", "", 1);
    CHECK(!llama_dspruce_is_active());
    unsetenv("LLAMA_DSPRUCE_HEAD");

    // 2. real staged GGUF + FP64 parity
    double max_diff = 0.0;
    {
        std::string err;
        const auto * h = llama_dspruce_load_host(REAL, 2048, err);
        if (!h) { fprintf(stderr, "real load failed: %s\n", err.c_str()); return 1; }
        CHECK(h->M == 128 && h->R == 256 && h->H2 == 4096 && h->teacher_bins == 513);
        const int L = 7, nb = 2, H = 2048;
        std::mt19937 rng(1234); std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<std::vector<float>> feat(L, std::vector<float>((size_t) H * nb)), pred = feat;
        for (int j = 0; j < L; ++j) for (size_t i = 0; i < feat[j].size(); ++i) { feat[j][i] = nd(rng); pred[j][i] = nd(rng); }
        auto got = run_graph(*h, feat, pred, nb);
        for (int b = 0; b < nb; ++b) {
            auto ref = ref_fp64(*h, {}, feat, pred, b);
            for (int j = 0; j < L; ++j) for (int m = 0; m < 128; ++m) {
                max_diff = std::max(max_diff, std::fabs(ref[j][m] - (double) got[j][(size_t) b * 128 + m]));
            }
        }
        printf("real GGUF parity max|diff| = %.3e (M=%lld R=%lld H=%d)\n", max_diff, (long long) h->M, (long long) h->R, H);
        CHECK(max_diff <= 1e-5);
    }

    // 3. zero-correction recovery
    {
        const int H = 8, R = 16, M = 8, K = 4, E = M + K + 1, L = 7;
        write_synth("/tmp/dspruce-zero.gguf", "dspruce", H, R, M, true);
        std::string err;
        const auto * h = llama_dspruce_load_host("/tmp/dspruce-zero.gguf", H, err);
        CHECK(h != nullptr);
        std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<std::vector<float>> feat(L, std::vector<float>(H)), pred = feat;
        for (int j = 0; j < L; ++j) for (int i = 0; i < H; ++i) { feat[j][i] = nd(rng); pred[j][i] = nd(rng); }
        auto got = run_graph(*h, feat, pred, 1);
        bool exact = true;
        for (auto & v : got) for (float x : v) { exact = exact && x == 0.0f; }
        CHECK(exact);
        std::mt19937 r2(3);
        for (int step = 0; step < L; ++step) {
            std::vector<float> row(2 * K + 2 * E + M + 7, 0.0f);
            std::vector<int> ids(E); for (int i = 0; i < E; ++i) { ids[i] = 100 + i * 3; }
            std::vector<float> un(E); for (int i = 0; i < E; ++i) { un[i] = 10.0f - i * 0.5f + (i == 2 ? 0.5f : 0.f); } // tie id[1],id[2]-> ids sorted
            for (int c = 0; c < K; ++c) { row[c] = (float) ids[c]; row[K + c] = un[c]; }
            for (int i = 0; i < E; ++i) { row[2 * K + i] = (float) ids[i]; row[2 * K + E + i] = un[i]; }
            for (int i = 0; i < M; ++i) { row[2 * K + 2 * E + i] = got[step][i]; }
            // independent argmax, ties -> smaller id
            int best = 0; for (int i = 1; i < E; ++i) { if (un[i] > un[best] || (un[i] == un[best] && ids[i] < ids[best])) { best = i; } }
            llama_dspruce_pick pk; std::mt19937 rng2(1);
            CHECK(llama_dspruce_select_row(row.data(), K, M, 0.0f, 0.0f, rng2, pk));
            CHECK(pk.token == ids[best]);
        }
    }

    // 4. scatter + stable tie-break + off-shortlist recovery
    {
        const int K = 2, M = 4, E = M + K + 1;
        std::vector<float> row(2 * K + 2 * E + M, 0.0f);
        const int ids[E] = { 50, 40, 30, 20, 10, 5, 7 };
        const float un[E] = { 9, 8, 7, 6, 5, 4, 3 };
        row[0] = 40; row[1] = 7;        // candidates; 7 is the lowest ext entry (present)
        row[K + 0] = 9.5f; row[K + 1] = 8.5f; // selector scores replace unary: 40 -> 9.5, 7 -> 8.5
        for (int i = 0; i < E; ++i) { row[2 * K + i] = (float) ids[i]; row[2 * K + E + i] = un[i]; }
        std::mt19937 r(1); llama_dspruce_pick pk;
        // sorted: 40(9.5) 50(9) 7(8.5) 30(7) 20(6) 10(5) 5(4); zero delta -> 40
        CHECK(llama_dspruce_select_row(row.data(), K, M, 0.0f, 0.0f, r, pk) && pk.token == 40);
        // tie: make 50's value 9.5 too -> smaller id (40) wins; swap so smaller id is later in input
        row[2 * K + E + 0] = 9.5f; // id 50 ties 40 at 9.5; stable+smaller-id => 40
        CHECK(llama_dspruce_select_row(row.data(), K, M, 0.0f, 0.0f, r, pk) && pk.token == 40);
        // strongly negative delta on top-M -> best off-shortlist (entry M == 5th sorted = id 20) wins
        for (int i = 0; i < M; ++i) { row[2 * K + 2 * E + i] = -100.0f; }
        CHECK(llama_dspruce_select_row(row.data(), K, M, 0.0f, 0.0f, r, pk) && pk.token == 20);
        // T>0: probabilities over M entries, p_min gate
        CHECK(llama_dspruce_select_row(row.data(), K, M, 1.0f, 0.0f, r, pk) && pk.dist_ids.size() == (size_t) M);
        float s = 0; for (float p : pk.dist_probs) { s += p; } CHECK(std::fabs(s - 1.0f) < 1e-5f);
        CHECK(!llama_dspruce_select_row(row.data(), K, M, 0.0f, 2.0f, r, pk));
    }

    // 5. fail-closed
    {
        std::string err;
        CHECK(llama_dspruce_load_host("/nonexistent/dspruce.gguf", 0, err) == nullptr && !err.empty());
        write_synth("/tmp/dspruce-wrongarch.gguf", "llama", 8, 16, 8, false);
        err.clear();
        CHECK(llama_dspruce_load_host("/tmp/dspruce-wrongarch.gguf", 0, err) == nullptr && !err.empty());
        err.clear();
        CHECK(llama_dspruce_load_host(REAL, 4096, err) == nullptr && !err.empty());
        printf("fail-closed errors ok (last: %s)\n", err.c_str());
    }
    printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
