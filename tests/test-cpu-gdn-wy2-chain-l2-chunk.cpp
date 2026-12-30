#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

struct errors {
    float out = 0, state = 0;
    int passed = 0, total = 0;
};

enum class route { defaults, one_chunk, rowtile, colshard, chunk, wy2, prefill };

// Dispatch switches are cached on first use. Only the children start worker threads.
static std::vector<float> run(ggml_cgraph * graph, ggml_tensor * dst, route mode, int cs = 0, int nv = 0, bool bench = false) {
    const size_t bytes = ggml_nbytes(dst);
    float * data = (float *) mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    GGML_ASSERT(data != MAP_FAILED);
    const pid_t pid = fork();
    GGML_ASSERT(pid >= 0);
    if (pid == 0) {
        auto knob = [](const char * name, int n) {
            char buf[16];
            snprintf(buf, sizeof(buf), "%d", n);
            GGML_ASSERT(setenv(name, buf, 1) == 0);
        };
        knob("GGML_CPU_GDN_WY2", mode == route::wy2);
        knob("GGML_CPU_GDN_CHUNK_SIZE", cs);
        knob("GGML_CPU_GDN_DV_SPLIT", nv);
        knob("GGML_CPU_GDN_COL_SHARD_AVX512", mode == route::colshard || mode == route::wy2 || mode == route::prefill);
        knob("GGML_CPU_GDN_CHUNK_OPT", mode == route::chunk || mode == route::prefill);
        knob("GGML_CPU_GDN_CHUNK_CS", 32);
        knob("GGML_CPU_GDN_ROW_TILE", mode == route::one_chunk ? 0 : mode == route::rowtile ? 2 : 1);
        if (mode == route::defaults) {
            for (const char * name : {"GGML_CPU_GDN_WY2", "GGML_CPU_GDN_CHUNK_SIZE", "GGML_CPU_GDN_DV_SPLIT",
                                      "GGML_CPU_GDN_COL_SHARD_AVX512", "GGML_CPU_GDN_CHUNK_OPT",
                                      "GGML_CPU_GDN_CHUNK_CS", "GGML_CPU_GDN_ROW_TILE"}) {
                unsetenv(name);
            }
        }
        dst->data = data;
        std::fill_n(data, ggml_nelements(dst), NAN);
        ggml_cplan plan = ggml_graph_plan(graph, 8, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        auto compute = [&] { GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS); };
        compute();
        if (bench) {
            const int iters = cs ? 10 : 50;
            const int64_t start = ggml_time_us();
            for (int i = 0; i < iters; ++i) {
                compute();
            }
            const double us = (ggml_time_us() - start) / double(iters);
            printf("Node-1 parity-stage only, NOT Cool-48T ABBA | 8T D=128 H=16 B=1 T=%lld WY2=%d CS=%d NV=%d %.2f us/call\n",
                   (long long) dst->src[2]->ne[2], mode == route::wy2, cs, nv, us);
            fflush(stdout);
        }
        _exit(0);
    }
    int status;
    GGML_ASSERT(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    std::vector<float> result(data, data + ggml_nelements(dst));
    munmap(data, bytes);
    return result;
}

// Independent scalar one_chunk recurrence. Slot zero is the most recent state.
static std::vector<float> oracle(ggml_tensor * dst, int D, int H, int T, int B, int K) {
    const int nout = D*H*T*B, nstate = D*D*H*B;
    std::vector<float> ref(nout + K*nstate);
    const auto src = [&](int i) { return (const float *) dst->src[i]->data; };
    const float scale = 1.0f / sqrtf(float(D));
    std::vector<float> state(src(5), src(5) + nstate);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int t = 0; t < T; ++t) {
                const int r = (b*T + t)*H + h;
                const int qk = (b*T + t)*(H/2) + h % (H/2);
                const float * q = src(0) + qk*D;
                const float * k = src(1) + qk*D;
                const bool raw = dst->src[8] != nullptr;
                const float gate = raw ? src(8)[h]*log1pf(expf(src(3)[r] + src(9)[h])) : src(3)[r];
                const float beta = raw ? 1.0f/(1.0f + expf(-src(4)[r])) : src(4)[r];
                const float decay = expf(gate);
                for (int j = 0; j < D; ++j) {
                    const int off = ((b*H + h)*D + j)*D;
                    float * row = state.data() + off;
                    float dot = 0, y = 0;
                    for (int i = 0; i < D; ++i) {
                        row[i] *= decay;
                        dot += row[i]*k[i];
                    }
                    const float delta = (src(2)[r*D + j] - dot)*beta;
                    for (int i = 0; i < D; ++i) {
                        row[i] += delta*k[i];
                        y += row[i]*q[i];
                    }
                    ref[r*D + j] = scale*y;
                    const int slot = T - 1 - t;
                    if (slot < K) {
                        std::copy_n(row, D, ref.data() + nout + slot*nstate + off);
                    }
                }
            }
        }
    }
    return ref;
}

static void check_case(int D, int H, int T, int B, int K, bool bench, errors & wy2, errors (&chunk)[2][3], bool raw = false) {
    const int nout = D*H*T*B, nstate = D*D*H*B;
    const size_t bytes = sizeof(float) * (4*nout + (K + 1)*nstate) + ggml_graph_overhead() + 16*ggml_tensor_overhead();
    ggml_context * ctx = ggml_init({bytes, nullptr, false});
    auto tensor = [&](int d, int h) { return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h, T, B); };
    ggml_tensor * q = tensor(D, H/2), * k = tensor(D, H/2), * v = tensor(D, H);
    ggml_tensor * g = tensor(1, H), * beta = tensor(1, H);
    ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, D, H, B);
    std::mt19937 rng(31*D + 7*H + 113*T + B);
    std::uniform_real_distribution<float> u(-1, 1);
    for (ggml_tensor * x : { q, k, v, state }) {
        float * data = (float *) x->data;
        for (int r = 0; r < ggml_nelements(x)/D; ++r) {
            float norm = 0;
            for (int i = 0; i < D; ++i) {
                data[i] = u(rng);
                norm += data[i]*data[i];
            }
            const float factor = x == state ? 0.25f : x == v ? (r % 2 ? 2.5f : 0.3f) :
                                 (x == q ? 1.0f + 0.5f*u(rng) : 1.0f) / sqrtf(norm);
            for (int i = 0; i < D; ++i) {
                data[i] *= factor;
            }
            data += D;
        }
    }
    for (int r = 0; r < H*T*B; ++r) {
        const float strength[] = { 1e-6f, 0.05f, 0.5f, 4.0f };
        ((float *) g->data)[r] = -strength[r%4]*(1.0f + 0.5f*u(rng));
        ((float *) beta->data)[r] = 0.5f*(1.0f + u(rng));
    }
    ggml_tensor * dst;
    if (K == T) {
        ggml_tensor * parent = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, T, B);
        for (int i = 0; i < T*B; ++i) {
            ((int32_t *) parent->data)[i] = i%T - 1;
        }
        dst = ggml_gated_delta_net_tree(ctx, q, k, v, g, beta, state, parent);
    } else {
        dst = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, K);
    }
    if (raw) {
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        for (int h = 0; h < H; ++h) {
            ((float *) a->data)[h] = -0.5f + 0.4f*u(rng);
            ((float *) dt->data)[h] = u(rng);
        }
        ggml_gated_delta_net_set_raw_gates(dst, a, dt);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    std::vector<std::vector<float>> refs;
    refs.push_back(oracle(dst, D, H, T, B, K));
    refs.push_back(run(graph, dst, route::one_chunk));
    const auto defaults = run(graph, dst, route::defaults);
    GGML_ASSERT(memcmp(defaults.data(), refs[1].data(), ggml_nbytes(dst)) == 0);
    refs.push_back(run(graph, dst, route::rowtile));
    if (K == 1) {
        refs.push_back(run(graph, dst, route::colshard));
        if (T >= 64) {
            refs.push_back(run(graph, dst, route::chunk));
        }
    }
    std::vector<float> unsplit;
    auto check = [&](errors & stats, int cs, int nv) {
        const auto result = run(graph, dst, cs ? route::prefill : route::wy2, cs, nv, bench);
        if (nv == 1) {
            if (cs == 64 && T > 32) {
                GGML_ASSERT(result != unsplit);
            }
            unsplit = result;
        } else if (nv > 1) {
            GGML_ASSERT(result == unsplit);
        }
        float out = 0, st = 0;
        for (const auto & ref : refs) {
            for (size_t i = 0; i < result.size(); ++i) {
                const float diff = fabsf(result[i] - ref[i]);
                float & peak = i < size_t(nout) ? out : st;
                peak = std::isfinite(diff) ? std::max(peak, diff) : INFINITY;
            }
        }
        stats.out = std::max(stats.out, out);
        stats.state = std::max(stats.state, st);
        ++stats.total;
        // A silent fallback to the bit-identical serial/rowtile kernels must fail.
        if (out <= 1e-4f && st <= 1e-4f && result != refs[1]) {
            ++stats.passed;
        } else {
            fprintf(stderr, "FAIL D=%d H=%d T=%d B=%d K=%d CS=%d NV=%d out=%g state=%g fallback=%d\n",
                    D, H, T, B, K, cs, nv, out, st, result == refs[1]);
        }
    };
    if (T < 32) {
        check(wy2, 0, 0);
    } else {
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 3; ++j) {
                check(chunk[i][j], 32 << i, 1 << j);
            }
        }
    }
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (!ggml_cpu_has_avx512()) {
        puts("SKIP: requires AVX-512 CPU backend");
        return 77;
    }
    ggml_cpu_init();
    const bool bench = argc == 2 && strcmp(argv[1], "--bench-node1") == 0;
    errors wy2, chunk[2][3];
    for (int D : {64, 128}) for (int H : {4, 16}) for (int B : {1, 2}) {
        const bool time_shape = bench && D == 128 && H == 16 && B == 1;
        for (int T : {2, 3, 4, 5, 8}) {
            check_case(D, H, T, B, 1, time_shape && T == 5, wy2, chunk);
            check_case(D, H, T, B, T, false, wy2, chunk);
        }
        for (int T : {32, 48, 64, 96, 128, 256}) {
            check_case(D, H, T, B, 1, time_shape && T == 128, wy2, chunk);
        }
    }
    // Partial last chunk with scalar and vectorized raw gate preprocessing.
    errors raw_chunk[2][3];
    for (int H : {4, 16}) {
        check_case(128, H, 97, 2, 1, false, wy2, raw_chunk, true);
    }
    auto report = [](const errors & e) {
        printf("%d/%d passed max_abs out=%.9g state=%.9g\n", e.passed, e.total, e.out, e.state);
        return e.passed == e.total;
    };
    printf("WY2 ");
    bool ok = report(wy2);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            printf("CS=%d NV=%d ", 32 << i, 1 << j);
            ok &= report(chunk[i][j]);
        }
    }
    errors raw;
    for (const auto & sizes : raw_chunk) {
        for (const auto & e : sizes) {
            raw.out = std::max(raw.out, e.out);
            raw.state = std::max(raw.state, e.state);
            raw.passed += e.passed;
            raw.total += e.total;
        }
    }
    printf("Raw gates ");
    ok &= report(raw);
    return ok ? 0 : 1;
}
