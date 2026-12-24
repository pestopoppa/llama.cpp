#include "graph-capture.h"

#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using action = ggml_cuda_graph_capture::action;
    for (uint64_t count = 0; count <= 4; ++count) {
        ggml_cuda_graph_capture state;
        CHECK(state.decide(true, false, false, true) == action::eager);
        CHECK(!state.ready && state.replays == 0);
        CHECK(state.decide(false, false, false, true) == action::capture);
        state.launched(true);
        CHECK(state.ready && state.replays == 0);

        auto fast = state;
        for (uint64_t i = 1; i <= count; ++i) {
            CHECK(state.decide(false, false, true, true) == action::replay);
            CHECK(state.replays == i - 1);
            state.launched(false);
            fast.launched(false); // Fast return bypasses decide().
            CHECK(state.replays == i && fast.replays == i && fast.ready);
        }

        auto disabled = state;
        CHECK(disabled.decide(true, false, true, false) == action::eager);
        CHECK(disabled.replays == 0 && !disabled.ready);
        auto missing = state;
        CHECK(missing.decide(false, false, false, true) == action::eager);
        CHECK(missing.replays == 0 && !missing.ready);
        auto invalid = state;
        CHECK(invalid.decide(true, true, true, true) == action::eager);
        CHECK(invalid.replays == 0 && !invalid.ready);
        CHECK(invalid.decide(false, false, false, true) == action::capture);

        const auto expected = count >= 3 ? action::capture : action::eager;
        CHECK(state.decide(true, false, true, true) == expected);
        CHECK(fast.decide(true, false, true, true) == expected);
        CHECK(state.replays == 0 && fast.replays == 0);
        CHECK(state.decide(true, false, state.ready, true) == action::eager);
    }
    std::puts("PASS: cold start, capture, 0-4 replays, fast return, direct capture, invalidation and fallback");
}
