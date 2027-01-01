#include "common.h"
#include "speculative-tundra-width.h"
#include "../src/llama-dflash-arena.h"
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
