#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

struct route_count {
    int direct = 0;
    int cublas = 0;
    int captured = 0;
    int packed_small = 0;
};

static void count_route(ggml_log_level, const char * text, void * data) {
    auto & count = *static_cast<route_count *>(data);
    count.direct += strstr(text, "GGML_CUDA_MUL_MAT_ROUTE route=CUBLAS_I8PC_F16_DIRECT ") != nullptr;
    count.cublas += strstr(text, "GGML_CUDA_MUL_MAT_ROUTE route=CUBLAS ") != nullptr;
    count.captured += strstr(text, "GGML_HIP_I8PC_F16_DIRECT_CAPTURE ") != nullptr;
    count.packed_small += strstr(text, "GGML_CUDA_MUL_MAT_ROUTE route=Q8_MF_INPLACE ") != nullptr;
    fputs(text, stderr);
}

struct test_case {
    int k;
    int n;
    bool eligible;
    bool weight_view = false;
    bool activation_view = false;
    bool fp32 = false;
    bool partial_rewrite = false;
};

static void run_case(ggml_backend_t backend, FILE * out, const test_case & c, bool expect_direct,
        bool graphs, route_count & count) {
    const int m = 128;
    auto * ctx = ggml_init({16*ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true});
    GGML_ASSERT(ctx);
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, c.k, m);
    auto * activation = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.n);
    auto * a = c.weight_view ? ggml_view_2d(ctx, weights, c.k, m, weights->nb[1], 0) : weights;
    auto * b = c.activation_view ? ggml_view_2d(ctx, activation, c.k, c.n, activation->nb[1], 0) : activation;
    auto * result = ggml_mul_mat(ctx, a, b);
    if (c.fp32) {
        ggml_mul_mat_set_prec(result, GGML_PREC_F32);
    }
    ggml_set_name(weights, "stage_test_weights");
    ggml_set_name(result, "stage_test_result");
    auto * graph = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(graph, result);
    auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> weight_values(c.k*m);
    std::vector<float> activation_values(c.k*c.n);
    for (size_t i = 0; i < weight_values.size(); ++i) {
        weight_values[i] = (int(i % 59) - 29) * (1 + int(i/32 % 19)) * 0.001953125f;
    }
    for (size_t i = 0; i < activation_values.size(); ++i) {
        activation_values[i] = (int(i % 83) - 41) * 0.00390625f;
    }
    std::vector<uint8_t> original(ggml_nbytes(weights));
    std::vector<uint8_t> packed_readback(original.size());
    GGML_ASSERT(ggml_quantize_chunk(GGML_TYPE_Q8_0, weight_values.data(), original.data(), 0, m, c.k, nullptr) ==
                original.size());
    const size_t half_upload = (m/2) * weights->nb[1];
    ggml_backend_tensor_set(weights, original.data(), 0, half_upload);
    ggml_backend_tensor_set(weights, original.data() + half_upload, half_upload, original.size() - half_upload);
    ggml_backend_tensor_get(weights, packed_readback.data(), 0, packed_readback.size());
    GGML_ASSERT(original != packed_readback);
    if (c.partial_rewrite) {
        ggml_backend_tensor_set(weights, original.data() + weights->nb[1], weights->nb[1], weights->nb[1]);
    }
    ggml_backend_tensor_set(activation, activation_values.data(), 0, ggml_nbytes(activation));

    count = {};
    std::vector<float> values(m*c.n);
    std::vector<float> first(values.size());
    std::vector<float> replay(values.size());
    for (int rep = 0; rep < (graphs ? 4 : 2); ++rep) {
        if (rep == 2) {
            for (float & value : activation_values) {
                value *= -0.5f;
            }
            ggml_backend_tensor_set(activation, activation_values.data(), 0, ggml_nbytes(activation));
        }
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(result, values.data(), 0, ggml_nbytes(result));
        if (rep == 0) {
            first = values;
        } else if (rep == 1) {
            GGML_ASSERT(memcmp(first.data(), values.data(), ggml_nbytes(result)) == 0);
        } else if (rep == 2) {
            GGML_ASSERT(memcmp(first.data(), values.data(), ggml_nbytes(result)) != 0);
            replay = values;
        } else {
            GGML_ASSERT(memcmp(replay.data(), values.data(), ggml_nbytes(result)) == 0);
        }
        for (float value : values) {
            GGML_ASSERT(std::isfinite(value));
        }
    }
    GGML_ASSERT(count.direct == (expect_direct ? 2 : 0));
    GGML_ASSERT(count.captured == (graphs && expect_direct ? 1 : 0));
    if ((c.eligible && !expect_direct) || c.n == 2048) {
        GGML_ASSERT(count.cublas == 2);
    }
    if (c.n == 4 || c.n == 16) {
        GGML_ASSERT(count.packed_small == 2);
    }
    if (graphs) {
        GGML_ASSERT(fwrite(first.data(), 1, ggml_nbytes(result), out) == ggml_nbytes(result));
    }
    GGML_ASSERT(fwrite(values.data(), 1, ggml_nbytes(result), out) == ggml_nbytes(result));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 3);
    route_count count;
    ggml_log_set(count_route, &count);
    const bool graphs = strcmp(argv[1], "graphs-on") == 0 || strcmp(argv[1], "graphs-off") == 0;
    const bool expect = strcmp(argv[1], "on") == 0 || strcmp(argv[1], "graphs-on") == 0;
    FILE * out = fopen(argv[2], "wb");
    GGML_ASSERT(out);
    auto * backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    const test_case cases[] = {
        {5120, 256, true}, {6144, 508, true}, {17408, 512, true},
        {5120, 4, false}, {5120, 16, false}, {5120, 17, false}, {5120, 128, false},
        {5120, 129, false}, {5120, 2048, false},
        {5120, 256, false, true},
        {5120, 256, false, false, true},
        {5120, 256, false, false, false, true},
        {5120, 256, false, false, false, false, true},
    };
    for (const auto & c : cases) {
        if (graphs && !c.eligible) {
            continue;
        }
        run_case(backend, out, c, expect && c.eligible, graphs, count);
    }
    GGML_ASSERT(fclose(out) == 0);
    ggml_backend_free(backend);
    puts("I8PC F16 direct route checks passed");
    return 0;
}
