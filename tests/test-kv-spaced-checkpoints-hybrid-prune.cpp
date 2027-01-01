#include "../tools/server/server-ckpt-policy.h"

#include <algorithm>
#include <cstdio>
#include <utility>
#include <vector>

static int failures = 0;

static void check(const char * name, bool pass) {
    if (!pass) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++failures;
    }
}

static std::vector<int64_t> checkpoint_policy_positions(
        const std::vector<server_checkpoint_candidate> & candidates,
        int32_t max_checkpoints,
        int32_t min_step,
        bool preserve_tail = false) {
    const auto selected = server_checkpoint_select(candidates, max_checkpoints, min_step, preserve_tail);
    std::vector<int64_t> result;
    for (const size_t i : selected) {
        result.push_back(candidates[i].n_tokens);
    }
    return result;
}

static void test_server_checkpoint_policy() {
    { // empty and capacity
        check("empty", server_checkpoint_select({}, 4, 100, false).empty());
        const std::vector<server_checkpoint_candidate> candidates = {
            { 0, 1, false },
            { 100, 1, false },
        };
        check("cap1", checkpoint_policy_positions(candidates, 1, 100) == std::vector<int64_t>({ 100 }));
        check("cap2", checkpoint_policy_positions(candidates, 2, 100) == std::vector<int64_t>({ 0, 100 }));
    }

    { // spacing boundaries
        const std::vector<server_checkpoint_candidate> exact = {
            { 0, 1, false },
            { 32768, 1, false },
            { 65536, 1, false },
        };
        check("exact step", checkpoint_policy_positions(exact, 32, 32768) == std::vector<int64_t>({ 0, 32768, 65536 }));

        const std::vector<server_checkpoint_candidate> close = {
            { 0, 1, false },
            { 32767, 1, false },
            { 65534, 1, false },
            { 98301, 1, false },
        };
        check("close checkpoints thinned", checkpoint_policy_positions(close, 32, 32768) == std::vector<int64_t>({ 0, 65534, 98301 }));
    }

    { // dense tail cluster
        const std::vector<server_checkpoint_candidate> candidates = {
            { 0, 1, false },
            { 32768, 1, false },
            { 65536, 1, false },
            { 65600, 1, false },
            { 65604, 1, false },
            { 65608, 1, false },
        };
        const auto positions = checkpoint_policy_positions(candidates, 4, 32768, true);
        check("bounded", positions.size() <= 4);
        check("oldest anchor", !positions.empty() && positions.front() == 0);
        check("newest anchor", !positions.empty() && positions.back() == 65608);
        check("spread retained", std::find(positions.begin(), positions.end(), 32768) != positions.end());
        check("tail thinned", std::count_if(positions.begin(), positions.end(), [](int64_t pos) { return pos >= 65600; }) <= 2);
    }

    { // short session
        const std::vector<server_checkpoint_candidate> candidates = {
            { 0, 1, false },
            { 100, 1, false },
            { 200, 1, false },
            { 300, 1, false },
            { 400, 1, false },
        };
        const auto positions = checkpoint_policy_positions(candidates, 4, 1000);
        check("short session bounded", positions.size() == 4);
        check("short session oldest", positions.front() == 0);
        check("short session newest", positions.back() == 400);
        check("short session not collapsed", positions.size() > 2);
    }

    { // midpoint coverage
        std::vector<server_checkpoint_candidate> candidates;
        for (int64_t pos = 0; pos <= 32000; pos += 1000) {
            candidates.push_back({ pos, 1, false });
        }
        candidates.push_back({ 32900, 2, false });
        candidates.push_back({ 32932, 2, false });
        const auto positions = checkpoint_policy_positions(candidates, 32, 32768, true);
        check("midpoint bounded", positions.size() <= 32);
        check("midpoint oldest", positions.front() == 0);
        check("midpoint newest", positions.back() == 32932);
        check("midpoint retained", std::any_of(positions.begin(), positions.end(), [](int64_t pos) { return pos > 1000 && pos < 32000; }));
    }

    { // user priority
        const std::vector<server_checkpoint_candidate> candidates = {
            { 0, 1, false },
            { 1000, 1, false },
            { 1100, 1, true },
            { 2000, 1, false },
            { 3000, 1, false },
        };
        check("user checkpoint retained", checkpoint_policy_positions(candidates, 3, 1000) == std::vector<int64_t>({ 0, 1100, 3000 }));
    }

    { // long session
        std::vector<server_checkpoint_candidate> candidates;
        for (int turn = 1; turn <= 100; ++turn) {
            const int task = turn;
            const int64_t pos = (int64_t) turn * 1000;
            const auto apply = [&](bool preserve_tail) {
                const auto selected = server_checkpoint_select(candidates, 32, 32768, preserve_tail);
                std::vector<server_checkpoint_candidate> next;
                for (const size_t i : selected) {
                    next.push_back(candidates[i]);
                }
                candidates = std::move(next);
            };

            candidates.push_back({ pos, task, true });
            apply(false);
            candidates.push_back({ pos + 100, task, false });
            apply(true);
            candidates.push_back({ pos + 104, task, false });
            apply(true);
        }

        std::vector<int64_t> positions;
        for (const auto & ckpt : candidates) {
            positions.push_back(ckpt.n_tokens);
        }
        check("bounded long session", positions.size() <= 32);
        check("oldest long session", !positions.empty() && positions.front() == 1000);
        check("newest long session", !positions.empty() && positions.back() == 100104);
        check("early spread", std::any_of(positions.begin(), positions.end(), [](int64_t pos) { return pos >= 30000 && pos <= 40000; }));
        check("middle spread", std::any_of(positions.begin(), positions.end(), [](int64_t pos) { return pos >= 60000 && pos <= 70000; }));
    }
}

// #36351: build the primary thread, grow a divergent branch, then return to the primary prefix.
static void test_hybrid_branch_trace(int32_t branch_point) {
    constexpr int32_t k = 1024;
    constexpr int32_t capacity = 8;
    constexpr int32_t min_step = 16 * k;
    std::vector<server_ckpt_meta> checkpoints;

    const auto create = [&](int32_t n_tokens, int task, bool is_user) {
        server_ckpt_new next;
        next.n_tokens = n_tokens;
        next.pos_max = n_tokens - 1;
        next.id_task = task;
        next.is_user = is_user;
        const auto plan = server_ckpt_plan_create(checkpoints, next, min_step, capacity);
        check("trace inserts an unpinned checkpoint", plan.action == SERVER_CKPT_INSERT);
        server_ckpt_apply_erase(checkpoints, plan.erase);
        checkpoints.insert(plan.insert_front ? checkpoints.begin() : checkpoints.end(),
                { n_tokens, next.pos_max, next.pos_max, task, false, false, is_user });
        check("trace stays within capacity", checkpoints.size() <= capacity);
    };

    // Phase 1: a primary thread with user-message anchors at 16K and 32K.
    for (int32_t pos = 2 * k; pos <= 32 * k; pos += 2 * k) {
        create(pos, pos / (2 * k), pos == 16 * k || pos == 32 * k);
    }

    // Phase 2: rewind to the fork point and append 24K over six side-branch tasks.
    check("fork requires exact restore",
            server_ckpt_need_restore(true, 32 * k, branch_point, true, branch_point));
    const int fork = server_ckpt_select(checkpoints, true, branch_point, branch_point, true, branch_point);
    if (fork < 0 || checkpoints[fork].n_tokens != branch_point) {
        check("primary anchor available at fork", false);
        return;
    }
    checkpoints.erase(std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto & c) {
        return server_ckpt_invalidated(c, true, branch_point, branch_point);
    }), checkpoints.end());
    for (int32_t delta = k; delta <= 24 * k; delta += k) {
        create(branch_point + delta, 17 + (delta - 1) / (4 * k), delta % (8 * k) == k);
    }

    // Phase 3: return to the original prefix, then evaluate the remaining primary tokens.
    const int32_t n_prompt = branch_point + branch_point / 4;
    const int32_t live_pos = branch_point + 24 * k - 1;
    check("return requires exact restore",
            server_ckpt_need_restore(true, live_pos, branch_point, true, branch_point));
    const int selected = server_ckpt_select(checkpoints, true, branch_point, branch_point, true, branch_point);
    if (selected < 0) {
        check("return has a usable checkpoint", false);
        return;
    }
    const auto & restored = checkpoints[selected];
    const int32_t pos_next = server_ckpt_restore_pos_next(restored, true, branch_point);
    const int64_t reused = server_ckpt_restore_n_past(restored, pos_next);
    check("primary user anchor survives the side branch", restored.n_tokens == branch_point && restored.is_user);
    check("return reuses at least 75% of prompt tokens", 4 * reused >= 3 * n_prompt);
}

int main() {
    test_server_checkpoint_policy();
    test_hybrid_branch_trace(16 * 1024);
    test_hybrid_branch_trace(32 * 1024);
    if (failures == 0) {
        std::puts("checkpoint policy and 16K/32K branching traces passed");
    }
    return failures == 0 ? 0 : 1;
}
