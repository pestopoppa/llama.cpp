// K31(a): Expected-Attention position compaction - survivor selection and renumbering
#include "llama-kv-compress.h"
#include "llama-kv-cells.h"

#include <cstdio>
#include <cstdlib>
#include <random>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } n_checks++; } while (0)

static int n_checks = 0;

// run plan + apply on real KV cells; the token stored at position p is 1000 + p
static void run(const std::vector<llama_pos> & positions, const std::vector<float> & scores, float ratio, int n_sink, int n_recent) {
    const llama_pos n_pos = positions.back() + 1;

    llama_kv_cells cells;
    cells.resize(n_pos);
    std::vector<int> token(n_pos, -1);
    for (const llama_pos p : positions) {
        cells.pos_set(p, p);
        cells.seq_add(p, 0);
        token[p] = 1000 + p;
    }

    const auto kept = llama_kv_compress_plan(positions, scores, ratio, n_sink, n_recent);

    const int n    = (int) positions.size();
    const int head = std::min(std::max(n_sink, 0), n);
    const int tail = std::min(std::max(n_recent, 1), n - head);

    CHECK(std::is_sorted(kept.begin(), kept.end()));
    for (int i = 0; i < head; i++) CHECK(kept[i] == positions[i]);
    for (int i = 0; i < tail; i++) CHECK(kept[kept.size() - 1 - i] == positions[n - 1 - i]);
    const int n_evict = std::max(0, std::min((int) ((n - head) * ratio), n - head - tail));
    CHECK((int) kept.size() == n - n_evict);

    // every evicted middle entry scores no higher than every kept middle entry
    float max_evicted = -1e30f, min_kept = 1e30f;
    for (int i = head; i < n - tail; i++) {
        if (std::binary_search(kept.begin(), kept.end(), positions[i])) min_kept = std::min(min_kept, scores[i]);
        else max_evicted = std::max(max_evicted, scores[i]);
    }
    CHECK(max_evicted <= min_kept);

    llama_kv_compress_apply(n_pos, kept,
        [&](llama_pos p0, llama_pos p1) {
            for (uint32_t i = 0; i < cells.size(); i++) {
                if (cells.seq_has(i, 0) && cells.pos_get(i) >= p0 && cells.pos_get(i) < p1) cells.seq_rm(i, 0);
            }
        },
        [&](llama_pos p0, llama_pos p1, llama_pos d) {
            for (uint32_t i = 0; i < cells.size(); i++) {
                if (cells.seq_has(i, 0) && cells.pos_get(i) >= p0 && cells.pos_get(i) < p1) cells.pos_add(i, d);
            }
        });

    std::vector<int> after(kept.size(), -1);
    int n_used = 0;
    for (uint32_t i = 0; i < cells.size(); i++) {
        if (!cells.seq_has(i, 0)) continue;
        const llama_pos p = cells.pos_get(i);
        CHECK(p >= 0 && p < (llama_pos) kept.size() && after[p] == -1);
        after[p] = token[i];
        n_used++;
    }
    CHECK(n_used == (int) kept.size());
    CHECK(cells.seq_pos_max(0) == (llama_pos) kept.size() - 1);
    for (size_t i = 0; i < kept.size(); i++) CHECK(after[i] == 1000 + kept[i]);
}

int main() {
    // default params stay in gapped mode
    CHECK(!llama_kv_compress_params().compact_positions);

    // the lowest score on the last token: it must survive (S8-c)
    {
        const std::vector<llama_pos> pos = {0, 1, 2, 3, 4, 5, 6, 7};
        const std::vector<float>     s   = {9, 9, 1, 5, 2, 6, 3, 0};
        const auto kept = llama_kv_compress_plan(pos, s, 0.5f, 2, 0);
        CHECK((kept == std::vector<llama_pos>{0, 1, 3, 5, 7}));
        run(pos, s, 0.5f, 2, 0);
    }

    std::mt19937 rng(31);
    for (int it = 0; it < 2000; it++) {
        std::vector<llama_pos> pos;
        const int n_max = 1 + rng() % 120;
        const bool gaps = it % 2; // input already gapped by an earlier evict-only pass
        for (int p = 0; p < n_max; p++) {
            if (!gaps || rng() % 4) pos.push_back(p);
        }
        if (pos.empty()) pos.push_back(0);
        std::vector<float> s;
        for (size_t i = 0; i < pos.size(); i++) s.push_back((float) (rng() % 50));
        run(pos, s, (rng() % 101) / 100.0f, rng() % 12, rng() % 6);
    }

    printf("test-k31-ea-server-reclaim: %d checks PASS\n", n_checks);
    return 0;
}
