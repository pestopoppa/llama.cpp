#undef NDEBUG // asserts are the test; keep them in Release
#include "tools/server/server-swa-reuse.h"
#include <cassert>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstdio>
int main() {
    const std::vector<int> snapshot{11,12,13,14};
    const std::vector<int> old{11,12,13,14,15};
    const std::vector<int> same{11,12,13,14,16};
    const std::vector<int> wrong{11,99,13,14};
    const std::vector<int> shortv{11,12};
    assert(server_swa_prefix_matches(snapshot, old, same, 4));
    assert(server_swa_prefix_matches(snapshot, old, same, 1));
    assert(!server_swa_prefix_matches(snapshot, old, wrong, 4));
    assert(!server_swa_prefix_matches(snapshot, wrong, same, 4));
    assert(!server_swa_prefix_matches(snapshot, old, same, 5));
    assert(!server_swa_prefix_matches(snapshot, old, shortv, 3));
    assert(!server_swa_prefix_matches(snapshot, old, same, 0));
    server_swa_reuse_gates gates{true,true,true,true,true,true,true,true,true,true,true};
    assert(server_swa_reuse_allowed(gates));
    bool server_swa_reuse_gates::* fields[] = {
        &server_swa_reuse_gates::standard_window, &server_swa_reuse_gates::shift_disabled,
        &server_swa_reuse_gates::no_draft_or_speculation, &server_swa_reuse_gates::text_only,
        &server_swa_reuse_gates::no_adapters, &server_swa_reuse_gates::unshared_task,
        &server_swa_reuse_gates::no_chunk_reuse, &server_swa_reuse_gates::unit_positions,
        &server_swa_reuse_gates::nonempty_prior, &server_swa_reuse_gates::matching_provenance,
        &server_swa_reuse_gates::native_coverage_and_removal,
    };
    for (auto field : fields) {
        gates.*field = false;
        assert(!server_swa_reuse_allowed(gates));
        gates.*field = true;
    }
    // Position bound alone accepts the later multimodal checkpoint although it
    // contains 8 tokens beyond the four-token shared prefix. Search must skip
    // it before loading and retain the earlier valid checkpoint.
    struct checkpoint { int pos_max; int64_t n_tokens; };
    const std::vector<checkpoint> checkpoints{{1, 4}, {3, 12}};
    const int pos_next = 3;
    const int64_t n_prefix = 4;
    auto selected = std::find_if(checkpoints.rbegin(), checkpoints.rend(), [&](const checkpoint & c) {
        return server_checkpoint_within_prefix(c.pos_max, pos_next, c.n_tokens, n_prefix);
    });
    assert(selected != checkpoints.rend() && selected->n_tokens == 4);
    assert(!server_checkpoint_within_prefix(3, 3, int64_t(12), n_prefix));
    assert(!server_checkpoint_within_prefix(4, 3, int64_t(4), n_prefix));
    assert(!server_checkpoint_within_prefix(1, 3, int64_t(-1), n_prefix));
    assert(server_checkpoint_within_prefix(3, 3, int64_t(4), n_prefix));
    // Chunk reuse can extend n_past after shifting a later matching chunk over
    // an unrelated gap. An old checkpoint in that gap must still be rejected
    // against the original shared prefix, while the prefix checkpoint survives.
    const std::vector<checkpoint> chunk_checkpoints{{3, 3}, {7, 7}};
    const int64_t original_prefix = 3;
    const int64_t after_chunk_reuse = 8;
    assert(server_checkpoint_within_prefix(7, 8, int64_t(7), after_chunk_reuse));
    assert(!server_checkpoint_within_prefix(7, 8, int64_t(7), original_prefix));
    auto chunk_selected = std::find_if(chunk_checkpoints.rbegin(), chunk_checkpoints.rend(), [&](const checkpoint & c) {
        return server_checkpoint_within_prefix(c.pos_max, 8, c.n_tokens, original_prefix);
    });
    assert(chunk_selected != chunk_checkpoints.rend() && chunk_selected->n_tokens == 3);
    puts("CH-18.b provenance and fail-closed gate controls passed");
}
