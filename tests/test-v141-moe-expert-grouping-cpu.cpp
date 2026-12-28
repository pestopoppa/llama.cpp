#include "ggml-cpu.h"
#include "ggml-lever-registry.h"
#include "ggml-moe-route-group.h"
#include "llama-batch.h"
#include "llama-moe-topr.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>

static constexpr auto grouping_lever = GGML_LEVER_ENV_GGML_MOE_EXPERT_GROUPING;
static constexpr const char * grouping_env = "GGML_MOE_EXPERT_GROUPING";

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    GGML_ASSERT(_putenv_s(name, value) == 0);
#else
    GGML_ASSERT((*value ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
}

static void set_grouping(const char * value) {
    set_env(grouping_env, value);
    ggml_lever_registry_reset_for_test("");
    GGML_ASSERT(ggml_lever_enabled(grouping_lever) == (std::strcmp(value, "1") == 0));
}

static void check_fired(const std::filesystem::path & path, unsigned count) {
    GGML_ASSERT(ggml_lever_registry_write_witness_json(path.string().c_str()) == 0);
    std::ifstream file(path);
    const std::string json { std::istreambuf_iterator<char>(file), {} };
    const auto key = json.find(ggml_lever_key(grouping_lever));
    GGML_ASSERT(key != std::string::npos);
    const auto end = json.find('}', key);
    const auto fired = json.find("\"fired_count\":" + std::to_string(count) + ",", key);
    GGML_ASSERT(fired < end);
}

static int route_id(int row, int rank, int ranks, int experts, bool duplicates) {
    return duplicates ? (row + rank % 2) % 3 : (row * ranks + rank) % experts;
}

static void test_routes() {
    for (int rows : { 1, 2, 3, 4, 8, 16 }) {
        for (int experts : { 8, 64, 128, 384 }) {
            for (int ranks : { 2, 6, 8 }) {
                for (bool duplicates : { false, true }) {
                    const int stride = ranks + 3;
                    std::vector<int32_t> ids(rows * stride, -99);
                    std::vector<ggml_type> precision(rows * ranks);
                    for (int row = 0; row < rows; ++row) {
                        for (int rank = 0; rank < ranks; ++rank) {
                            ids[row * stride + rank] = route_id(row, rank, ranks, experts, duplicates);
                            precision[row * ranks + rank] = (row + rank) % 3 == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q2_K;
                        }
                    }
                    if (duplicates) {
                        ids[0] = -1;
                        ids[1] = experts;
                    }

                    ggml_moe_route_group group;
                    ggml_moe_route_group_build(&group, rows, ranks, experts, ids.data(),
                            stride * sizeof(int32_t), GGML_TYPE_F32, precision.data());
                    GGML_ASSERT(group.expert_offsets[0] == 0);
                    GGML_ASSERT(group.expert_offsets[experts] == rows * ranks - (duplicates ? 2 : 0));
                    std::vector<bool> seen(rows * ranks);
                    for (int expert = 0; expert < experts; ++expert) {
                        GGML_ASSERT(group.expert_offsets[expert] <= group.expert_offsets[expert + 1]);
                        int previous = -1;
                        for (int pos = group.expert_offsets[expert]; pos < group.expert_offsets[expert + 1]; ++pos) {
                            const int row = group.grouped_rows[pos];
                            const int rank = group.grouped_ranks[pos];
                            GGML_ASSERT(row < rows && rank < ranks);
                            const int route = row * ranks + rank;
                            GGML_ASSERT(route > previous && !seen[route]);
                            GGML_ASSERT(ids[row * stride + rank] == expert);
                            GGML_ASSERT(group.scatter_index[route] == pos);
                            GGML_ASSERT(group.grouped_precision[pos] == precision[route]);
                            previous = route;
                            seen[route] = true;
                        }
                    }
                    for (int route = 0; route < rows * ranks; ++route) {
                        GGML_ASSERT(seen[route] == (!duplicates || route >= 2));
                        GGML_ASSERT(seen[route] || group.scatter_index[route] == -1);
                    }
                }
            }
        }
    }
}

static void test_batch_threads() {
    for (uint32_t rows : { 1, 2, 3, 4, 8, 16, 17 }) {
        llama_ubatch batch {};
        batch.n_tokens = rows;
        for (uint32_t seqs : { 1u, rows, rows + 2 }) {
            batch.n_seqs_unq = seqs;
            batch.n_seq_tokens_total = std::max(rows, seqs);
            GGML_ASSERT(batch.needs_batch_threads() == (rows > seqs));
            // A shared token may contribute multiple sequence-token pairs.
            batch.n_seq_tokens_total = seqs + 1;
            GGML_ASSERT(batch.needs_batch_threads());
        }
    }
}

static void fill_values(std::vector<float> & values, uint32_t state) {
    for (float & v : values) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        v = float(state >> 24) / 128.0f - 1.0f;
    }
}

static void fill_weights(ggml_tensor * weights) {
    std::vector<float> values(ggml_nelements(weights));
    fill_values(values, 0x27463b1u);
    const size_t bytes = ggml_quantize_chunk(weights->type, values.data(), weights->data,
            0, ggml_nrows(weights), weights->ne[0], nullptr);
    GGML_ASSERT(bytes == ggml_nbytes(weights));
}

struct matmul_case {
    ggml_context * ctx;
    ggml_tensor * ids;
    ggml_tensor * input;
    ggml_tensor * weights;
    ggml_tensor * output;
    ggml_cgraph * graph;

    matmul_case(ggml_type type, int rows, bool duplicates, int width = 512, int cols = 73) {
        const int experts = 32;
        const int ranks = 6;
        const size_t weights_size = ggml_row_size(type, width) * cols * experts;
        ctx = ggml_init({ weights_size + 2 * 1024 * 1024, nullptr, false });
        GGML_ASSERT(ctx);
        weights = ggml_new_tensor_3d(ctx, type, width, cols, experts);
        fill_weights(weights);

        const int input_ranks = duplicates ? 1 : ranks;
        input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, input_ranks, rows);
        std::vector<float> values(ggml_nelements(input));
        fill_values(values, 0xabbc987u);
        std::memcpy(input->data, values.data(), ggml_nbytes(input));

        ggml_tensor * padded_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, experts, rows);
        ids = ggml_view_2d(ctx, padded_ids, ranks, rows, padded_ids->nb[1], 0);
        for (int row = 0; row < rows; ++row) {
            for (int rank = 0; rank < ranks; ++rank) {
                ggml_set_i32_nd(ids, rank, row, 0, 0, route_id(row, rank, ranks, experts, duplicates));
            }
        }
        if (duplicates) {
            ggml_set_i32_nd(ids, 0, 0, 0, 0, -1);
            ggml_set_i32_nd(ids, 1, rows - 1, 0, 0, experts);
        }
        output = ggml_mul_mat_id(ctx, weights, input, ids);
        graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, output);
    }

    ~matmul_case() { ggml_free(ctx); }
};

static void test_eligibility() {
    for (int rows : { 1, 2, 3, 4, 8, 16, 17 }) {
        matmul_case test(GGML_TYPE_F32, rows, false);
        GGML_ASSERT(!ggml_moe_route_group_eligible(false, test.output, GGML_TYPE_F32));
        GGML_ASSERT(ggml_moe_route_group_eligible(true, test.output, GGML_TYPE_F32) == (rows >= 3 && rows <= 16));
    }
    matmul_case test(GGML_TYPE_F32, 3, false);
    ++test.input->nb[1];
    GGML_ASSERT(!ggml_moe_route_group_eligible(true, test.output, GGML_TYPE_F32));
    --test.input->nb[1];
    ++test.ids->nb[1];
    GGML_ASSERT(!ggml_moe_route_group_eligible(true, test.output, GGML_TYPE_F32));
    --test.ids->nb[1];
    ++test.output->ne[2];
    GGML_ASSERT(!ggml_moe_route_group_eligible(true, test.output, GGML_TYPE_F32));
    --test.output->ne[2];
    test.weights->type = GGML_TYPE_F16;
    GGML_ASSERT(!ggml_moe_route_group_eligible(true, test.output, GGML_TYPE_F16));
}

static void compare(ggml_tensor * output, const std::vector<float> & before,
        float & max_error, size_t & argmax_matches) {
    const auto * after = ggml_get_data_f32(output);
    for (size_t i = 0; i < before.size(); ++i) {
        GGML_ASSERT(std::isfinite(before[i]) && std::isfinite(after[i]));
        max_error = std::max(max_error, std::fabs(before[i] - after[i]));
    }
    const int64_t cols = output->ne[0];
    for (size_t i = 0; i < before.size(); i += cols) {
        const auto * baseline = before.data() + i;
        const auto * grouped = after + i;
        GGML_ASSERT(std::max_element(baseline, baseline + cols) - baseline ==
                    std::max_element(grouped, grouped + cols) - grouped);
        ++argmax_matches;
    }
}

static void test_cpu(const std::filesystem::path & witness, bool iqk) {
    float max_error = 0;
    size_t argmax_matches = 0;
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_F32 }) {
        for (int rows : { 1, 2, 3, 4, 8, 16, 17 }) {
            for (bool duplicates : { false, true }) {
                matmul_case test(type, rows, duplicates, 512, iqk ? 96 : 73);
                set_grouping("0");
                GGML_ASSERT(ggml_graph_compute_with_ctx(test.ctx, test.graph, 2) == GGML_STATUS_SUCCESS);
                const float * data = ggml_get_data_f32(test.output);
                const std::vector<float> before(data, data + ggml_nelements(test.output));
                check_fired(witness, 0);
                set_grouping("1");
                std::fill_n(ggml_get_data_f32(test.output), before.size(), NAN);
                GGML_ASSERT(ggml_graph_compute_with_ctx(test.ctx, test.graph, 2) == GGML_STATUS_SUCCESS);
                check_fired(witness, rows >= 3 && rows <= 16 ? 1 : 0);
                compare(test.output, before, max_error, argmax_matches);
                if (duplicates) {
                    const auto * after = ggml_get_data_f32(test.output);
                    const auto last_inactive = (rows - 1) * test.output->ne[1] * test.output->ne[0] + test.output->ne[0];
                    for (int64_t col = 0; col < test.output->ne[0]; ++col) {
                        GGML_ASSERT(after[col] == 0 && after[last_inactive + col] == 0);
                    }
                }
            }
        }
    }
    GGML_ASSERT(max_error <= 1e-4f);
    std::printf("MUL_MAT_ID IQK=%d max_abs_err=%g, greedy argmax=%zu/%zu\n",
            iqk, max_error, argmax_matches, argmax_matches);
}

static void test_topr(const std::filesystem::path & witness) {
    set_env("LLAMA_MOE_TOPR_PROBE", "1");
    set_env("LLAMA_MOE_TOPR_R", "2");
    set_env("LLAMA_MOE_TOPR_HIGH", "q8_0");
    set_env("LLAMA_MOE_TOPR_LOW", "q2_k");
    matmul_case test(GGML_TYPE_Q8_0, 4, true);
    const auto & config = llama_moe_topr::get_config();
    auto * low_weights = ggml_new_tensor_3d(test.ctx, config.low,
            test.weights->ne[0], test.weights->ne[1], test.weights->ne[2]);
    fill_weights(low_weights);
    auto * low_output = ggml_mul_mat_id(test.ctx, low_weights, test.input, test.ids);
    const int ranks = test.ids->ne[0];
    const int rows = test.ids->ne[1];
    auto * weights = ggml_new_tensor_3d(test.ctx, GGML_TYPE_F32, 1, ranks, rows);
    for (int row = 0; row < rows; ++row) {
        for (int rank = 0; rank < ranks; ++rank) {
            ggml_set_f32_nd(weights, 0, rank, row, 0, ((row + rank) % ranks + 1) / 32.0f);
        }
    }
    auto * split = ggml_custom_4d(test.ctx, GGML_TYPE_F32, 1, ranks, rows, 2,
            &weights, 1, llama_moe_topr::split_op, 1, nullptr);
    auto * high_mask = ggml_view_3d(test.ctx, split, 1, ranks, rows, split->nb[1], split->nb[2], 0);
    auto * low_mask = ggml_view_3d(test.ctx, split, 1, ranks, rows, split->nb[1], split->nb[2], split->nb[3]);
    auto * result = ggml_add(test.ctx, ggml_mul(test.ctx, test.output, high_mask),
            ggml_mul(test.ctx, low_output, low_mask));
    ggml_build_forward_expand(test.graph, result);

    set_grouping("0");
    GGML_ASSERT(ggml_graph_compute_with_ctx(test.ctx, test.graph, 2) == GGML_STATUS_SUCCESS);
    const float * data = ggml_get_data_f32(result);
    const std::vector<float> before(data, data + ggml_nelements(result));
    set_grouping("1");
    GGML_ASSERT(ggml_graph_compute_with_ctx(test.ctx, test.graph, 2) == GGML_STATUS_SUCCESS);
    check_fired(witness, 2);
    float max_error = 0;
    size_t argmax_matches = 0;
    compare(result, before, max_error, argmax_matches);
    GGML_ASSERT(max_error <= 1e-4f);
}

static void bench(int threads, int iterations, const char * enabled) {
    set_grouping(enabled);
    matmul_case test(GGML_TYPE_Q4_K, 8, true, 2048, 256);
    auto pool_params = ggml_threadpool_params_default(threads);
    auto * pool = ggml_threadpool_new(&pool_params);
    GGML_ASSERT(pool);
    auto plan = ggml_graph_plan(test.graph, threads, pool);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    GGML_ASSERT(ggml_graph_compute(test.graph, &plan) == GGML_STATUS_SUCCESS);
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        GGML_ASSERT(ggml_graph_compute(test.graph, &plan) == GGML_STATUS_SUCCESS);
    }
    const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
    std::printf("grouping=%s threads=%d iterations=%d Q4_K B=8 K=6 %.1f us/op\n",
            enabled, threads, iterations, elapsed.count() / iterations);
    ggml_threadpool_free(pool);
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        GGML_ASSERT(argc <= 5);
        if (!std::getenv("GGML_IQK")) {
            set_env("GGML_IQK", "0");
        }
        const int threads = argc > 2 ? std::atoi(argv[2]) : 2;
        const int iterations = argc > 3 ? std::atoi(argv[3]) : 4;
        GGML_ASSERT(threads > 0 && threads <= GGML_MAX_N_THREADS && iterations > 0);
        if (argc == 5) {
            GGML_ASSERT(std::strcmp(argv[4], "0") == 0 || std::strcmp(argv[4], "1") == 0);
            bench(threads, iterations, argv[4]);
        } else {
            bench(threads, iterations, "0");
            bench(threads, iterations, "1");
        }
        return 0;
    }

    const bool iqk = argc == 2 && std::strcmp(argv[1], "--iqk") == 0;
    GGML_ASSERT(argc == 1 || iqk);
    set_env("GGML_IQK", iqk ? "1" : "0");
    set_env("GGML_IQK_Q8_0", iqk ? "1" : "0");
    set_grouping("");
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto witness = std::filesystem::temp_directory_path() / ("moe-expert-grouping-" + std::to_string(stamp) + ".json");
    test_eligibility();
    test_cpu(witness, iqk);
    test_topr(witness);
    std::filesystem::remove(witness);
    for (const char * state : { "0", "1" }) {
        set_grouping(state);
        test_routes();
        test_batch_threads();
    }
    std::puts("test-v141-moe-expert-grouping-cpu PASS");
}
