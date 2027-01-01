#include "common.h"
#include "speculative-tundra-width.h"
#include "../src/llama-dflash-arena.h"
#include "../src/llama-graph.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "testing.h"

#include <cmath>

int main() {
    testing t;
    t.test("draft block boundaries", [](testing & s) {
        s.assert_true(llama_dflash_is_block(1, 1, 8));
        s.assert_true(llama_dflash_is_block(16, 2, 8));
        s.assert_true(llama_dflash_is_block(12, 2, 8));
        s.assert_true(!llama_dflash_is_block(15, 2, 8));
        s.assert_true(!llama_dflash_is_block(18, 2, 8));
        s.assert_true(!llama_dflash_is_block(1, 0, 8));
        s.assert_true(!llama_dflash_is_block(0, 1, 8));
        s.assert_true(!llama_dflash_is_block(1, 1, 0));
    });
    t.test("draft defaults", [](testing & s) {
        common_params_speculative params;
        s.assert_true(!params.spec_draft_full_block);
        s.assert_true(params.spec_draft_adaptive == "none");
    });
    t.test("graph accounting", [](testing & s) {
        llama_dflash_arena_stats stats;
        stats.record(true, false);
        stats.record(true, true);
        stats.record(false, false);
        stats.record(false, true);
        stats.record(false, true);
        s.assert_true(stats.inject.calls == 2 && stats.inject.reuses == 1 && stats.inject.rebuilds == 1);
        s.assert_true(stats.draft.calls == 3 && stats.draft.reuses == 2 && stats.draft.rebuilds == 1);
    });
    t.test("dual arena policy", [](testing & s) {
        s.assert_equal(8u, llama_dflash_dual_arena_slots(true, nullptr, false, false, false, 1));
        s.assert_equal(8u, llama_dflash_dual_arena_slots(true, nullptr, false, false, false, 2)); // [ROCm0, CPU]
        s.assert_equal(8u, llama_dflash_dual_arena_slots(true, "1", false, false, false, 1));
        s.assert_equal(4u, llama_dflash_dual_arena_slots(true, "4", false, false, false, 1));
        s.assert_equal(16u, llama_dflash_dual_arena_slots(true, "99", false, false, false, 1));
        s.assert_equal(1u, llama_dflash_dual_arena_slots(true, "0", false, false, false, 1));
        s.assert_equal(1u, llama_dflash_dual_arena_slots(true, nullptr, true, false, false, 1));   // graph reuse disabled
        s.assert_equal(1u, llama_dflash_dual_arena_slots(true, nullptr, false, true, false, 1));   // pipeline parallel
        s.assert_equal(1u, llama_dflash_dual_arena_slots(true, nullptr, false, false, true, 1));   // explicit OPT-146 slots win
        s.assert_equal(1u, llama_dflash_dual_arena_slots(true, nullptr, false, false, false, 3));  // multi-GPU
        s.assert_equal(1u, llama_dflash_dual_arena_slots(false, nullptr, false, false, false, 1)); // non-DFlash untouched
        s.assert_equal(1u, llama_dflash_dual_arena_slots(false, "1", false, false, false, 1));
    });
    t.test("equal-sized DFlash inputs", [](testing & s) {
        llama_token tokens[8] = {};
        float embd[8] = {};
        llm_graph_params p{};
        p.arch = LLM_ARCH_DFLASH;
        p.ubatch.n_tokens = p.ubatch.n_seq_tokens = 8;
        p.ubatch.n_seqs = p.ubatch.n_seqs_unq = 1;
        for (int i = 0; i < 4; ++i) {
            p.ubatch.token = (i & 1) ? tokens : nullptr;
            p.ubatch.embd  = (i & 2) ? embd : nullptr;
            auto q = p;
            for (int j = 0; j < 4; ++j) {
                q.ubatch.token = (j & 1) ? tokens : nullptr;
                q.ubatch.embd  = (j & 2) ? embd : nullptr;
                s.assert_equal(i == j, p.allow_reuse(q));
            }
        }
        ggml_tensor device_rows{};
        p.ubatch.token = nullptr;
        auto q = p;
        q.cparams.dflash_dev_inject = &device_rows;
        s.assert_true(!p.allow_reuse(q));
        p = q;
        q.cparams.dflash_dev_inject_offset = 8;
        s.assert_true(!p.allow_reuse(q));
    });
    t.test("shared two-backend GET_ROWS", [](testing & s) {
        // Force a real split input copy with two CPU backends and distinct buffer types.
        ggml_backend_ptr host(ggml_backend_cpu_init());
        ggml_backend_device dev = *host->device;
        ggml_backend_buffer_type buft = *ggml_backend_cpu_buffer_type();
        ggml_backend_ptr device(ggml_backend_cpu_init());
        buft.device = device->device = &dev;
        dev.iface.supports_buft = [](ggml_backend_dev_t d, ggml_backend_buffer_type_t b) { return b->device == d; };
        device->iface.graph_optimize = [](ggml_backend_t, ggml_cgraph * g, ggml_backend_graph_optimize_params * p) {
            // A second split of the same graph would overwrite the index copy with scratch.
            auto * node = ggml_graph_node(g, 0);
            p->add_scratch(p->user_data, 64, node, node);
        };
        ggml_backend_t backends[] = { device.get(), host.get() };
        ggml_backend_buffer_type_t bufts[] = { &buft, ggml_backend_cpu_buffer_type() };
        ggml_backend_sched_ptr a(ggml_backend_sched_new(backends, bufts, 2, 64, false, false));
        ggml_backend_sched_ptr b(ggml_backend_sched_new(backends, bufts, 2, 64, false, false));
        ggml_context_ptr ctx(ggml_init({ 32*ggml_tensor_overhead() + 3*ggml_graph_overhead_custom(64, false), nullptr, true }));
        auto * table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1, 2);
        ggml_backend_buffer_ptr weights(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), &buft));
        ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const float values[] = { 7, 42 };
        ggml_backend_tensor_set(table, values, 0, sizeof(values));

        auto build = [&](ggml_backend_sched_t sched, int n) {
            ggml_backend_sched_reset(sched);
            auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n);
            ggml_set_input(ids);
            auto * rows = ggml_get_rows(ctx.get(), table, ids);
            auto * gf = ggml_new_graph_custom(ctx.get(), 64, false);
            ggml_build_forward_expand(gf, rows);
            const bool valid = s.assert_true(ggml_backend_sched_alloc_graph(sched, gf)) &&
                               s.assert_true(rows->src[1] != ids) &&
                               s.assert_equal(GGML_TYPE_I32, rows->src[1]->type);
            return [=, &s](int id) {
                if (!valid || !s.assert_true(!ggml_backend_sched_buffers_stale(sched))) {
                    return;
                }
                std::vector<int32_t> input(n, id);
                ggml_backend_tensor_set(ids, input.data(), 0, ggml_nbytes(ids));
                s.assert_equal(GGML_STATUS_SUCCESS, ggml_backend_sched_graph_compute(sched, gf));
                std::vector<float> result(n);
                ggml_backend_tensor_get(rows, result.data(), 0, ggml_nbytes(rows));
                s.assert_true(result == std::vector<float>(n, values[id]));
            };
        };
        build(a.get(), 8)(1);
        s.assert_true(ggml_backend_sched_share_buffers(b.get(), a.get()));
        auto large = build(b.get(), 512);
        large(1);
        s.assert_true(ggml_backend_sched_buffers_stale(a.get()));
        auto small = build(a.get(), 8);
        small(0);
        large(0);
        small(1);
    });
    t.test("Tundra replay", [](testing & s) {
        using namespace common_tundra;
        Est est;
        s.assert_true(std::abs(expected_tokens(est.p, 7) - 2.4580096) < 1e-12);
        s.assert_true(std::abs(verify_ms(7) - 46.12) < 1e-12);
        s.assert_true(draft_ms(0) == 0 && std::abs(draft_ms(7) - 4.05) < 1e-12);
        s.assert_equal(3, tundra_width(est.p));
        s.assert_equal(5, tundra_width(est.p, 5));
        s.assert_equal(3, tundra_width(est.p, 5, 0.0));
        est.update(7, 2);
        s.assert_true(std::abs(est.p[0] - 0.66) < 1e-12 && std::abs(est.p[1] - 0.66) < 1e-12);
        s.assert_true(std::abs(est.p[2] - 0.51) < 1e-12 && est.p[3] == 0.6);
        est.p.fill(0.9);
        s.assert_equal(7, tundra_width(est.p));
        s.assert_equal(4, tundra_width(est.p, -1, 6.0, 4));
        est.p.fill(0.9 * (1.0 - 0.402));
        s.assert_equal(3, tundra_width(est.p, 7));
        est.p.fill(0.1);
        s.assert_equal(0, tundra_width(est.p, 7));
    });
    return t.summary();
}
