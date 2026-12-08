// BOUNDED-GLP-PROTOTYPE: CPU checks for the default-off qwen4exp rank-1 HC projection

#include "llama-qwen4-glp.h"

#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

static const int64_t  N_EMBD = 2048, HC = 4, DIM = N_EMBD*HC, NT = 3;
static const uint32_t N_LAYER = 40;

static int n_pass = 0, n_fail = 0;

static void check(bool ok, const char * what) {
    (ok ? n_pass : n_fail)++;
    if (!ok) {
        printf("FAIL: %s\n", what);
    }
}

template <typename F> static bool throws(F && f) {
    try { f(); } catch (const std::runtime_error &) { return true; }
    return false;
}

static double dot(const float * a, const float * b) {
    double s = 0.0;
    for (int64_t i = 0; i < DIM; ++i) {
        s += (double) a[i] * b[i];
    }
    return s;
}

static void test_synth() {
    bool unit = true, same = true, differ = true;
    for (uint32_t il = 0; il < N_LAYER; ++il) {
        const auto u = llama_qwen4_glp_synth_dir(7, il, DIM);
        unit   &= (int64_t) u.size() == DIM && std::fabs(std::sqrt(dot(u.data(), u.data())) - 1.0) <= 1e-6;
        same   &= u == llama_qwen4_glp_synth_dir(7, il, DIM);
        differ &= u != llama_qwen4_glp_synth_dir(8, il, DIM) && u != llama_qwen4_glp_synth_dir(7, il + 1, DIM);
    }
    check(unit,   "synthetic directions are unit norm");
    check(same,   "synthetic directions are deterministic");
    check(differ, "seed and layer change the direction");
}

struct rec { uint32_t layer; std::vector<float> u; };

static std::string make_file(uint32_t dim, const std::vector<rec> & recs) {
    std::string s = "Q4GLPV01";
    const uint32_t count = recs.size();
    s.append((const char *) &dim, 4).append((const char *) &count, 4);
    for (const auto & r : recs) {
        s.append((const char *) &r.layer, 4).append((const char *) r.u.data(), r.u.size()*sizeof(float));
    }
    return s;
}

static void test_loader() {
    check(llama_qwen4_glp_sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256(abc)");
    const char * two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"; // two blocks
    check(llama_qwen4_glp_sha256_hex(two, strlen(two)) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "sha256(two blocks)");

    char path[] = "/tmp/glp-test-XXXXXX";
    const int fd = mkstemp(path);
    check(fd >= 0, "mkstemp");
    close(fd);

    auto load = [&](const std::string & bytes, const std::string & sha) {
        std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
        return llama_qwen4_glp_load(path, sha, DIM, N_LAYER);
    };
    auto rejects = [&](const std::string & bytes) {
        return throws([&] { load(bytes, llama_qwen4_glp_sha256_hex(bytes.data(), bytes.size())); });
    };

    const auto u = llama_qwen4_glp_synth_dir(1, 1, DIM);
    const std::string good = make_file(DIM, {{1, u}, {39, u}});
    const std::string sha  = llama_qwen4_glp_sha256_hex(good.data(), good.size());

    const auto m = load(good, sha);
    check(m.size() == 2 && m.at(1) == u && m.at(39) == u, "valid file loads unchanged");

    auto scaled = [&](float k) { auto v = u; for (auto & e : v) { e *= k; } return v; };
    const std::string near = make_file(DIM, {{1, scaled(1.00005f)}});
    check(load(near, llama_qwen4_glp_sha256_hex(near.data(), near.size())).at(1) == scaled(1.00005f),
            "norm within 1e-4 accepted and not renormalized");
    check(rejects(make_file(DIM, {{1, scaled(1.001f)}})), "norm too large rejected");
    check(rejects(make_file(DIM, {{1, scaled(0.999f)}})), "norm too small rejected");
    auto nan = u;
    nan[5] = NAN;
    check(rejects(make_file(DIM, {{1, nan}})), "NaN rejected");
    check(rejects(make_file(N_EMBD, {{1, llama_qwen4_glp_synth_dir(1, 1, N_EMBD)}})), "wrong dimension rejected");
    check(rejects(make_file(DIM, {{N_LAYER, u}})), "layer out of range rejected");
    check(rejects(make_file(DIM, {{1, u}, {1, u}})), "duplicate layer rejected");
    check(rejects(make_file(DIM, {})), "empty file rejected");
    check(rejects(good.substr(0, good.size() - 4)), "truncated file rejected");
    check(rejects(good + "x"), "trailing bytes rejected");
    check(rejects("Q4GLPV02" + good.substr(8)), "bad magic rejected");

    std::string bad_sha = sha;
    bad_sha[0] = bad_sha[0] == '0' ? '1' : '0';
    check(throws([&] { load(good, bad_sha); }), "bad SHA-256 rejected");
    check(throws([&] { load(good, ""); }), "missing SHA-256 rejected");

    unlink(path);
}

static void set_env(const char * alpha, const char * seed, const char * file = nullptr) {
    auto set = [](const char * k, const char * v) { v ? setenv(k, v, 1) : unsetenv(k); };
    set("LLAMA_QWEN4_GLP_ALPHA",      alpha);
    set("LLAMA_QWEN4_GLP_SYNTH_SEED", seed);
    set("LLAMA_QWEN4_GLP_VEC_FILE",   file);
    set("LLAMA_QWEN4_GLP_VEC_SHA256", nullptr);
}

static void test_config() {
    auto off = [](const char * a, const char * s) { set_env(a, s); return !llama_qwen4_glp_config_from_env().active(); };
    check(off(nullptr, nullptr), "unset => off");
    check(off(nullptr, "42"),    "seed without alpha => off");
    check(off("0", "42"),        "alpha=0 with seed => off");
    check(off("0.0", nullptr),   "alpha=0 => off");

    set_env("0.5", "42");
    const auto c = llama_qwen4_glp_config_from_env();
    check(c.active() && c.alpha == 0.5f && c.seed == 42, "alpha+seed => on");

    auto bad = [](const char * a, const char * s, const char * f) {
        set_env(a, s, f);
        return throws([] { llama_qwen4_glp_config_from_env(); });
    };
    check(bad("abc", "1", nullptr),  "garbage alpha rejected");
    check(bad("nan", "1", nullptr),  "NaN alpha rejected");
    check(bad("1", nullptr, nullptr), "alpha without direction source rejected");
    check(bad("1", "-3", nullptr),   "negative seed rejected");
    check(bad("1", "1", "/x"),       "seed and file together rejected");
    check(bad("1", nullptr, "/x"),   "file without SHA-256 rejected");
    set_env(nullptr, nullptr);
}

struct result { std::vector<float> once, twice; bool no_nodes; };

static result run(const std::vector<float> & x, const std::vector<float> & u, float alpha) {
    ggml_init_params params = { 16*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_EMBD, HC, NT);
    ggml_tensor * tu = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, DIM);
    memcpy(tx->data, x.data(), ggml_nbytes(tx));
    memcpy(tu->data, u.data(), ggml_nbytes(tu));

    ggml_tensor * p1 = llama_qwen4_glp_project(ctx, tx, tu, alpha);
    ggml_tensor * p2 = llama_qwen4_glp_project(ctx, p1, tu, alpha);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, p2);
    const bool no_nodes = p1 == tx && p2 == tx && ggml_graph_n_nodes(gf) == 0;
    if (ggml_graph_compute_with_ctx(ctx, gf, 4) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("compute failed");
    }
    check(ggml_are_same_shape(p1, tx), "output keeps [2048, 4, n_tokens]");

    auto copy = [](ggml_tensor * t) {
        const float * d = (const float *) t->data;
        return std::vector<float>(d, d + ggml_nelements(t));
    };
    result r = { copy(p1), copy(p2), no_nodes };
    ggml_free(ctx);
    return r;
}

static void test_projection() {
    const auto u = llama_qwen4_glp_synth_dir(3, 5, DIM);

    // unit-scale values plus a distinct non-zero component along u per token
    std::vector<float> x;
    for (int64_t t = 0; t < NT; ++t) {
        const auto r = llama_qwen4_glp_synth_dir(100 + t, 0, DIM);
        for (int64_t i = 0; i < DIM; ++i) {
            x.push_back(r[i]*std::sqrt((float) DIM) + (2.0f - 3.0f*t)*u[i]);
        }
    }

    const result r0 = run(x, u, 0.0f);
    double max_diff = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        max_diff = std::max(max_diff, (double) std::fabs(r0.once[i] - x[i]));
    }
    check(r0.no_nodes, "alpha=0 adds no graph nodes");
    check(max_diff == 0.0 && memcmp(r0.once.data(), x.data(), x.size()*sizeof(float)) == 0, "alpha=0 bit identity");

    const result r1 = run(x, u, 1.0f);
    const result rh = run(x, u, 0.5f);

    double orth = 0.0, idem = 0.0, perp = 0.0, half = 0.0;
    for (int64_t t = 0; t < NT; ++t) {
        const float * xt = x.data() + t*DIM;
        const float * y  = r1.once.data() + t*DIM;
        const double cx = dot(xt, u.data());
        const double cy = dot(y,  u.data());
        const double uu = dot(u.data(), u.data());

        orth = std::max(orth, std::fabs(cy));
        half = std::max(half, std::fabs(dot(rh.once.data() + t*DIM, u.data()) - 0.5*cx));

        double nx = 0.0, ny = 0.0;
        for (int64_t i = 0; i < DIM; ++i) {
            const double a = xt[i] - cx/uu*u[i];
            const double b = y[i]  - cy/uu*u[i];
            nx += a*a;
            ny += b*b;
            idem = std::max(idem, (double) std::fabs(r1.twice[t*DIM + i] - y[i]));
        }
        perp = std::max(perp, std::fabs(std::sqrt(nx) - std::sqrt(ny)));
    }
    printf("orth=%.3g idem=%.3g perp_norm=%.3g half=%.3g\n", orth, idem, perp, half);
    check(orth < 1e-5, "alpha=1 orthogonality");
    check(idem < 1e-5, "alpha=1 idempotence");
    check(perp < 1e-5, "alpha=1 preserves orthogonal norm");
    check(half < 1e-5, "alpha=0.5 halves the component");
}

int main() {
    test_synth();
    test_loader();
    test_config();
    test_projection();
    printf("test-qwen4-glp-proj: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
