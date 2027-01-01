#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu/ops.h"
#include "ggml-cpu/quants.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const char * csr = "GGML_CPU_MMID_CSR";
static const char * steal = "GGML_CPU_MMID_WORKSTEAL";
static const char * vnni4 = "GGML_CPU_Q8_0_VNNI4";
static int maps, schedules, dots, fallbacks;

static void toggle(const char * name, bool on) {
#ifdef _WIN32
    GGML_ASSERT(_putenv_s(name, on ? "1" : "0") == 0);
#else
    GGML_ASSERT(setenv(name, on ? "1" : "0", 1) == 0);
#endif
}

static void fill(ggml_tensor * t) {
    std::vector<float> data(ggml_nelements(t));
    uint32_t seed = 123 + t->ne[1];
    for (float & v : data) {
        seed = 1664525u*seed + 1013904223u;
        v = (int(seed >> 16) - 32768)/32768.f;
    }
    if (t->type == GGML_TYPE_F32) {
        memcpy(t->data, data.data(), ggml_nbytes(t));
    } else {
        GGML_ASSERT(ggml_quantize_chunk(t->type, data.data(), t->data, 0, ggml_nrows(t), t->ne[0], nullptr) == ggml_nbytes(t));
    }
}

static void compute(ggml_cgraph * graph, ggml_cplan & plan, ggml_tensor * out, std::vector<uint8_t> & work) {
    work.assign(plan.work_size + 64, 0xa5);
    plan.work_data = work.data();
    memset(out->data, 0xff, ggml_nbytes(out));
    GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(std::all_of(work.begin() + plan.work_size, work.end(), [](uint8_t v) { return v == 0xa5; }));
}

static void abba(ggml_cgraph * graph, ggml_tensor * out, const char * name) {
    std::vector<uint8_t> ref(ggml_nbytes(out)), work;
    bool first = true;
    for (bool on : { false, true, true, false }) {
        toggle(name, on);
        auto plan = ggml_graph_plan(graph, 48, nullptr);
        compute(graph, plan, out, work);
        if (first) {
            memcpy(ref.data(), out->data, ref.size());
            first = false;
        }
        const int64_t start = ggml_time_us();
        for (int i = 0; i < 50; ++i) {
            GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
        }
        const double us = (ggml_time_us() - start)/50.0;
        GGML_ASSERT(memcmp(ref.data(), out->data, ref.size()) == 0);
        printf("%s=%d 48T %.2f us/op\n", name, int(on), us);
    }
}

static void check_mmid(ggml_type type, int experts, int tokens, bool bench) {
    constexpr int k = 256, rows = 64, routes = 6, inputs = 2;
    auto * ctx = ggml_init({ 16*1024*1024, nullptr, false });
    auto * w = ggml_new_tensor_3d(ctx, type, k, rows, experts);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, inputs, tokens);
    auto * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, routes + 1, tokens);
    auto * ids = ggml_view_2d(ctx, storage, routes, tokens, storage->nb[1], 0);
    auto * out = ggml_mul_mat_id(ctx, w, x, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    fill(w);
    fill(x);

    std::vector<std::vector<int32_t>> expected(experts);
    std::vector<bool> active;
    for (int t = 0; t < tokens; ++t) {
        auto * id = reinterpret_cast<int32_t *>(static_cast<char *>(ids->data) + t*ids->nb[1]);
        for (int i = 0; i < routes; ++i) {
            id[i] = t%11 == 10 || i == 3 ? -1 : i == 4 && t%2 == 0 ? experts : i < 3 ? 0 : (t*37 + i)%experts;
            active.push_back(id[i] >= 0 && id[i] < experts);
            if (active.back()) {
                expected[id[i]].push_back(i);
                expected[id[i]].push_back(t);
            }
        }
    }

    std::vector<uint8_t> ref(ggml_nbytes(out)), work;
    const size_t act = ggml_row_size(ggml_get_type_traits_cpu(type)->vec_dot_type, ggml_nelements(x));
    const size_t table = size_t(routes)*tokens*2*sizeof(int32_t);
    for (int nth : { 1, 4, 8 }) {
        toggle(steal, false);
        toggle(csr, false);
        auto dense = ggml_graph_plan(graph, nth, nullptr);
        const size_t common = act*(tokens == 1 ? nth : 1) + (experts + 3)*sizeof(int64_t) +
                              (experts + 1 + nth)*CACHE_LINE_SIZE;
        GGML_ASSERT(dense.work_size == common + experts*table);
        compute(graph, dense, out, work);
        memcpy(ref.data(), out->data, ref.size());
        for (int i = 0; i < rows*routes*tokens; ++i) {
            uint32_t bits;
            memcpy(&bits, ref.data() + i*sizeof(float), sizeof(bits));
            GGML_ASSERT((bits & 0x7f800000u) != 0x7f800000u);
            GGML_ASSERT(active[i/rows] || bits == 0);
        }

        toggle(csr, true);
        auto compact = ggml_graph_plan(graph, nth, nullptr);
        GGML_ASSERT(compact.work_size == common + table + sizeof(int64_t));
        GGML_ASSERT(compact.work_size < dense.work_size);
        compute(graph, compact, out, work);
        GGML_ASSERT(memcmp(ref.data(), out->data, ref.size()) == 0);
        ++maps;
        if (tokens > 1) {
            // Validate stable order directly, including empty experts and repeated IDs.
            const auto * offsets = reinterpret_cast<const int64_t *>(work.data() + act);
            const auto * entries = reinterpret_cast<const int32_t *>(offsets + experts + 1);
            GGML_ASSERT(offsets[0] == 0);
            for (int a = 0; a < experts; ++a) {
                GGML_ASSERT(offsets[a + 1] == offsets[a] + int64_t(expected[a].size()/2));
                GGML_ASSERT(std::equal(expected[a].begin(), expected[a].end(), entries + 2*offsets[a]));
            }
        }
        if (tokens == 512 && nth == 8) {
            printf("384x6x512 Q4_K K=256 inputs=2 8T workspace dense=%zu csr=%zu saved=%zu row tables=%zu/%zu\n",
                    dense.work_size, compact.work_size, dense.work_size - compact.work_size, experts*table, table);
            toggle(csr, false);
            compute(graph, compact, out, work);
            GGML_ASSERT(memcmp(ref.data(), out->data, ref.size()) == 0);
        }
        toggle(steal, true);
        for (bool use_csr : { false, true }) {
            toggle(csr, use_csr);
            compute(graph, use_csr ? compact : dense, out, work);
            GGML_ASSERT(memcmp(ref.data(), out->data, ref.size()) == 0);
            ++schedules;
        }
    }
    if (bench) {
        toggle(steal, false);
        abba(graph, out, csr);
        toggle(csr, true);
        abba(graph, out, steal);
    }
    ggml_free(ctx);
}

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
static void check_gemv(int k, int rows, bool bench) {
    auto * ctx = ggml_init({ 8*1024*1024, nullptr, false });
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, rows);
    auto * x = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, k);
    auto * out = ggml_mul_mat(ctx, w, x);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    fill(w);
    fill(x);
    auto * weights = static_cast<block_q8_0 *>(w->data);
    auto * y = static_cast<block_q8_0 *>(x->data);
    const int nb = k/QK8_0;
    const auto vec_dot = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot;
    std::vector<float> ref(rows);
    std::vector<uint8_t> work;
    for (int nth : { 1, 4, 8 }) {
        auto plan = ggml_graph_plan(graph, nth, nullptr);
        auto check = [&](bool edge) {
            for (int r = 0; r < rows; ++r) {
                vec_dot(k, &ref[r], 0, weights + r*nb, 0, y, 0, 1);
            }
            if (nth == 1) {
                float group[4] = { -1, -2, -3, -4 };
                const float sentinel[4] = { -1, -2, -3, -4 };
                const bool ok = ggml_vec_dot_q8_0_q8_0_4row_vnni512(k, group, weights, w->nb[1], y);
                GGML_ASSERT(ok == !edge);
                GGML_ASSERT(memcmp(group, edge ? sentinel : ref.data(), sizeof(group)) == 0);
                fallbacks += edge;
            }
            for (bool on : { false, true }) {
                toggle(vnni4, on);
                compute(graph, plan, out, work);
                GGML_ASSERT(memcmp(ref.data(), out->data, ggml_nbytes(out)) == 0);
            }
            ++dots;
        };
        check(false);
        for (int ib : { 0, 1, nb - 1 }) {
            for (int r = -1; r < 4; ++r) {
                int8_t & q = (r < 0 ? y : weights + r*nb)[ib].qs[31];
                const int8_t saved = q;
                q = INT8_MIN;
                check(true);
                q = saved;
            }
        }
    }
    if (bench) {
        abba(graph, out, vnni4);
    }
    ggml_free(ctx);
}

// Exercise private and shared activation conversion, including the existing wide ZMM route.
static void check_f32_input(int k, int rows) {
    auto * ctx = ggml_init({ 8*1024*1024, nullptr, false });
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, rows);
    auto * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    auto * out = ggml_mul_mat(ctx, w, x);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    fill(w);
    fill(x);
    std::vector<uint8_t> ref(ggml_nbytes(out)), work;
    for (int nth : { 1, 4, 8 }) {
        auto plan = ggml_graph_plan(graph, nth, nullptr);
        toggle(vnni4, false);
        compute(graph, plan, out, work);
        memcpy(ref.data(), out->data, ref.size());
        toggle(vnni4, true);
        compute(graph, plan, out, work);
        GGML_ASSERT(memcmp(ref.data(), out->data, ref.size()) == 0);
    }
    ggml_free(ctx);
}
#endif

int main(int argc, char ** argv) {
    const bool bench = argc == 2 && strcmp(argv[1], "--bench-48t") == 0;
    if (argc != 1 && !bench) {
        return 2;
    }
    toggle("GGML_IQK", false);
    ggml_cpu_init();
    for (auto type : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4 }) {
        for (int experts : { 16, 64, 384 }) {
            for (int tokens : { 1, 4, 16, 64 }) {
                check_mmid(type, experts, tokens, false);
            }
        }
    }
    check_mmid(GGML_TYPE_Q4_K, 384, 512, bench);
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    if (ggml_cpu_has_avx512_vnni()) {
        for (int rows = 20; rows <= 23; ++rows) {
            for (int k : { 224, 1024, 2048, 5120 }) {
                check_gemv(k, rows, false);
            }
        }
        check_f32_input(1024, 23);
        check_f32_input(5120, 23);
        check_f32_input(1024, 1024);
        if (bench) {
            check_gemv(5120, 512, true);
        }
    }
#endif
    printf("bitwise parity CSR=%d WORKSTEAL=%d VNNI4=%d INT8_MIN rejections=%d\n", maps, schedules, dots, fallbacks);
}
