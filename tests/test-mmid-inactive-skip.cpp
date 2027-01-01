#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static void set_skip(const char * value) {
#ifdef _WIN32
    _putenv_s("GGML_CPU_MMID_SKIP_INACTIVE", value ? value : "");
#else
    if (value) {
        setenv("GGML_CPU_MMID_SKIP_INACTIVE", value, 1);
    } else {
        unsetenv("GGML_CPU_MMID_SKIP_INACTIVE");
    }
#endif
}

static int parity, poison, masked, untouched;

static void check_shape(ggml_type type, int tokens, int rows, int threads, bool bench) {
    constexpr int k = 512, m = 64, experts = 16, routes = 8;
    auto * ctx = ggml_init({ 8*1024*1024, nullptr, false });
    auto * w = ggml_new_tensor_3d(ctx, type, k, m, experts);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, rows, tokens);
    auto * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, routes + 1, tokens);
    auto * ids = ggml_view_2d(ctx, storage, routes, tokens, storage->nb[1], 0);
    auto * y = ggml_mul_mat_id(ctx, w, x, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto plan = ggml_graph_plan(graph, threads, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();

    std::vector<float> weights(k*m*experts);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = (int((i*37 + i/71) % 251) - 125)/128.f;
    }
    GGML_ASSERT(ggml_quantize_chunk(type, weights.data(), w->data, 0, m*experts, k, nullptr) == ggml_nbytes(w));
    const char * iqk = getenv("GGML_IQK");
    const bool native = iqk && strcmp(iqk, "0") == 0;
    const size_t row_bytes = ggml_row_size(ggml_get_type_traits_cpu(type)->vec_dot_type, k);
    auto check_native = [&](const std::vector<bool> & used, bool skip) {
        if (!native) {
            return;
        }
        // Batch1 has a private activation block per worker.
        const int copies = tokens == 1 ? plan.n_threads : 1;
        GGML_ASSERT(copies*used.size()*row_bytes <= work.size());
        for (size_t r = 0; r < copies*used.size(); ++r) {
            auto begin = work.begin() + r*row_bytes;
            const bool clean = std::all_of(begin, begin + row_bytes, [](uint8_t v) { return v == 0xa5; });
            GGML_ASSERT(clean == (skip && !used[r % used.size()]));
        }
    };
    auto * input = static_cast<float *>(x->data);
    auto * output = static_cast<float *>(y->data);
    std::vector<float> ref(ggml_nelements(y));
    auto compute = [&]() {
        GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    };
    auto run = [&](const char * value) {
        set_skip(value);
        std::fill(work.begin(), work.end(), 0xa5);
        memset(output, 0xff, ggml_nbytes(y));
        compute();
    };

    for (int mask : { 0, 4, 7, 8, 9 }) {
        std::vector<bool> used(rows*tokens);
        std::vector<bool> valid(routes*tokens);
        for (int t = 0; t < tokens; ++t) {
            auto * id = reinterpret_cast<int32_t *>(static_cast<char *>(ids->data) + t*ids->nb[1]);
            for (int i = 0; i < routes; ++i) {
                const int slot = (i + t) % routes;
                id[i] = slot < mask ? -1 : (i + 3*t) % experts;
                if (mask == 9) {
                    // Mix fully masked tokens, repeated experts and late valid routes.
                    id[i] = t % 3 == 1 || i < 6 ? experts + i : 2;
                }
                valid[t*routes + i] = id[i] >= 0 && id[i] < experts;
                if (valid[t*routes + i]) {
                    used[t*rows + i%rows] = true;
                }
            }
        }
        for (int i = 0; i < k*rows*tokens; ++i) {
            input[i] = ((i*13 + i/17) % 127 - 63)/64.f;
        }
        run("0");
        check_native(used, false);
        memcpy(ref.data(), output, ggml_nbytes(y));
        run("1");
        check_native(used, true);
        GGML_ASSERT(memcmp(ref.data(), output, ggml_nbytes(y)) == 0);
        ++parity;
        if (mask == 8) {
            // Both planners put quantized activations first in the work buffer.
            const bool skipped = std::all_of(work.begin(), work.begin() + k, [](uint8_t v) { return v == 0xa5; });
            GGML_ASSERT(skipped);
            untouched += skipped;
            ++masked;
        }
        for (int r = 0; r < rows*tokens; ++r) {
            if (!used[r]) {
                std::fill_n(input + r*k, k, std::numeric_limits<float>::quiet_NaN());
            }
        }
        run(nullptr);
        check_native(used, true);
        GGML_ASSERT(memcmp(ref.data(), output, ggml_nbytes(y)) == 0);
        for (int i = 0; i < m*routes*tokens; ++i) {
            uint32_t bits;
            memcpy(&bits, output + i, sizeof(bits));
            GGML_ASSERT((bits & 0x7f800000u) != 0x7f800000u);
            GGML_ASSERT(valid[i/m] || bits == 0);
        }
        if (std::find(used.begin(), used.end(), false) != used.end()) {
            ++poison;
        }
        if (bench && mask == 7) {
            std::fill_n(input, k*rows*tokens, 0.25f);
            for (const char * mode : { "0", "1", "1", "0" }) {
                set_skip(mode);
                compute();
                const auto start = ggml_time_us();
                for (int i = 0; i < 50; ++i) {
                    compute();
                }
                printf("%s tokens=%d rows=%d skip=%s %.2f us/op\n", ggml_type_name(type),
                       tokens, rows, mode, (ggml_time_us() - start)/50.0);
            }
        }
    }
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    const bool bench = argc == 2 && strcmp(argv[1], "--bench-48t") == 0;
    if (argc != 1 && !bench) {
        return 2;
    }
    ggml_cpu_init();
    for (auto type : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4 }) {
        for (int tokens : { 1, 4, 16, 64 }) {
            for (int rows : { 1, 2, 8 }) {
                check_shape(type, tokens, rows, bench ? 48 : 8, bench);
            }
        }
    }
    const char * iqk = getenv("GGML_IQK");
    printf("GGML_IQK=%s parity=%d poison=%d masked_scratch_untouched=%d/%d\n", iqk ? iqk : "default", parity, poison, untouched, masked);
}
