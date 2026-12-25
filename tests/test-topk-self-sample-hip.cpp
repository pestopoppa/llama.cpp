#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

static uint32_t key(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    if (u == 0xff800000u) return 0;
    return u >> 31 ? ~u + (u > 0xff800000u) : u | 0x80000000u;
}

static void fill(float * x, int n, int k, int pattern) {
    const int samples = std::min(512, std::max(256, 16 * n / k));
    for (int i = 0; i < n; ++i) {
        const float noise = float((uint32_t(i) * 2654435761u) >> 9) / 8388608;
        const bool sampled = (i / 8) % (n / samples) == 1;
        switch (pattern) {
            case  0: x[i] = noise; break;
            case  1: x[i] = i < 8 ? 100 + noise : noise; break;
            case  2: x[i] = float(i % 37); break;
            case  3: x[i] = float((i / 97) % 17); break;
            case  4: x[i] = float(i); break;
            case  5: x[i] = float(-i); break;
            case  6: x[i] = 4; break;
            case  7: x[i] = i < k / 2 ? noise : -INFINITY; break;
            case  8: x[i] = i == n - 1 ? INFINITY : noise; break;
            case  9: x[i] = i == n - 1 ? NAN : noise; break;
            case 10: x[i] = -INFINITY; break;
            case 11: x[i] = sampled ? noise : 2 + noise; break; // overflow
            case 12: x[i] = sampled ? 2 + noise : noise; break; // both floors underfill
            case 13: x[i] = sampled ? noise : noise - 0.75f * k / n; break;
            case 14: x[i] = i % 2 ? -0.0f : 0.0f; break;
            case 15: x[i] = i < n / 2 ? noise : -INFINITY; break;
            default: x[i] = float((i / 4) % 71); break;
        }
    }
}

static bool run(ggml_backend_t backend, int n, int k, int rows, bool sorted, bool bench, double & log_ratio) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    ggml_tensor * y = ggml_top_k(ctx, x, k);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    std::vector<float> data(n * rows);
    std::vector<int> result[2];
    std::vector<int> ref(n);
    auto compute = [&]() {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    };
    bool ok = true;
    for (int p = 0; p < (bench ? 2 : 17) && ok; ++p) {
        fill(data.data(), n, k, p);
        for (int r = 1; r < rows; ++r) {
            std::copy_n(data.data(), n, data.data() + r * n);
        }
        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
        for (int arm : { 0, 1 }) {
            setenv("GGML_HIP_TOPK_SELF_SAMPLE", arm ? "1" : "0", 1);
            result[arm].assign(rows * k, -1);
            ggml_backend_tensor_set(y, result[arm].data(), 0, ggml_nbytes(y));
            compute();
            ggml_backend_tensor_get(y, result[arm].data(), 0, ggml_nbytes(y));
        }
        std::iota(ref.begin(), ref.end(), 0);
        auto better = [&](int a, int b) {
            const uint32_t ka = key(data[a]), kb = key(data[b]);
            return ka == kb ? a < b : ka > kb;
        };
        std::partial_sort(ref.begin(), ref.begin() + k, ref.end(), better);
        for (int r = 0; r < rows && ok; ++r) {
            for (auto & arm : result) {
                auto first = arm.begin() + r * k;
                if (sorted) ok &= std::is_sorted(first, first + k);
                std::sort(first, first + k);
                ok &= first[0] >= 0 && first[k - 1] < n && std::adjacent_find(first, first + k) == first + k;
                if (!ok) break;
                std::sort(first, first + k, better);
                for (int j = 0; j < k; ++j) {
                    ok &= (sorted || rows > 32) ? first[j] == ref[j] : key(data[first[j]]) == key(data[ref[j]]);
                }
            }
            if (!ok) fprintf(stderr, "FAIL N=%d K=%d rows=%d row=%d pattern=%d\n", n, k, rows, r, p);
        }
        if (bench && ok) {
            std::vector<double> us[2];
            for (int round = 0; round < 9; ++round) {
                for (int arm : { round % 2, 1 - round % 2 }) {
                    setenv("GGML_HIP_TOPK_SELF_SAMPLE", arm ? "1" : "0", 1);
                    for (int j = 0; j < 10; ++j) compute();
                    ggml_backend_synchronize(backend);
                    const auto start = std::chrono::steady_clock::now();
                    for (int j = 0; j < 50; ++j) compute();
                    ggml_backend_synchronize(backend);
                    const auto dt = std::chrono::steady_clock::now() - start;
                    us[arm].push_back(std::chrono::duration<double, std::micro>(dt).count() / 50);
                }
            }
            for (auto & times : us) std::sort(times.begin(), times.end());
            const double ratio = us[1][4] / us[0][4];
            log_ratio += std::log(ratio);
            printf("N=%d K=%d rows=%d pattern=%d off=%.3f us on=%.3f us reduction=%.2f%%\n",
                   n, k, rows, p, us[0][4], us[1][4], 100 * (1 - ratio));
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    const bool bench = argc == 2 && !strcmp(argv[1], "--bench");
    const bool sorted = !(argc == 2 && !strcmp(argv[1], "--unsorted"));
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    setenv("GGML_HIP_GRAPHS", "0", 1);
    setenv("GGML_HIP_QSA_TOPK_SORT", sorted ? "1" : "0", 1);
    setenv("GGML_HIP_TOPK_CAND", "1", 1);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev || !strstr(ggml_backend_dev_description(dev), "MI210")) {
        fprintf(stderr, "Requires MI210\n");
        return 77;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend);
    bool ok = true;
    double log_ratio = 0;
    int cases = 0;
    for (int n : { 16384, 32768, 65536, 131072, 262144 }) {
        for (int k : { 512, 2048 }) {
            if (bench) {
                for (int rows : { 33, 64, 128 }) {
                    ok &= run(backend, n, k, rows, sorted, true, log_ratio);
                    cases += 2;
                }
            } else {
                for (int rows : { 1, 33 }) {
                    ok &= run(backend, n, k, rows, sorted, false, log_ratio);
                }
            }
        }
    }
    ggml_backend_free(backend);
    if (bench && ok) {
        const double reduction = 1 - std::exp(log_ratio / cases);
        printf("Geometric mean latency reduction %.2f%% (gate >= 5%%)\n", 100 * reduction);
        ok &= reduction >= 0.05;
    }
    return ok ? 0 : 1;
}
