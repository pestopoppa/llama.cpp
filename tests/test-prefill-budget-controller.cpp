#include "../tools/server/server-prefill-budget.h"

#include <cmath>
#include <cstdlib>

int main() {
    server_prefill_budget_state s;
    s.on_iter(15, 0, 0, 100);
    s.on_iter(120, 1, 1, 100);
    if (std::abs(s.pb_ms_per_tok - 0.15) > 1e-10 || s.compute_budget(2048, 0, 128, 150)) {
        return EXIT_FAILURE;
    }
    s.on_iter(50, 1, 1, 0);
    s.on_iter(70, 1, 1, 0);
    if (s.pb_decode_ms != 55 || s.pb_n_iter != 2 || s.compute_budget(2048, 1, 128, 150) != 128) {
        return EXIT_FAILURE;
    }
    for (int i = 0; i < 200; ++i) {
        const int n = s.compute_budget(2048, 1, 0, 150);
        if (n != 633) {
            return EXIT_FAILURE;
        }
        s.on_iter(55 + 0.15 * n, 8, 1, n);
    }
    const double clean = s.pb_ms_per_tok;
    for (double ms : { 50.0, 55.0, 57.0 }) {
        s.on_iter(ms, 8, 1, 128);
    }
    if (s.pb_ms_per_tok != clean || s.compute_budget(2048, 1, 0, 1) != 64) {
        return EXIT_FAILURE;
    }
    server_prefill_budget_state cold;
    cold.on_iter(150, 8, 1, 500);
    return cold.compute_budget(2048, 1, 0, 1) == 64 ? EXIT_SUCCESS : EXIT_FAILURE;
}
