// KVC-GDN-SCORER-REPLAY-1: CPU-only checks of the keep-list / external-score planner and the partial-rotary RoPE helpers.
#include "../src/llama-kv-compress.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

static std::vector<llama_pos> iota_pos(int n, int start = 0, int step = 1) {
    std::vector<llama_pos> p(n);
    for (int i = 0; i < n; i++) p[i] = start + i * step;
    return p;
}

int main() {
    std::string err;
    std::vector<llama_pos> kept;
    const auto pos = iota_pos(40);
    std::vector<float> sc(40);
    for (int i = 0; i < 40; i++) sc[i] = (float) ((i * 7) % 13) + 0.01f * i;

    // (a) empty keep list == stock plan
    CHECK(llama_kv_compress_plan_from_keep_list(pos, sc, {}, 0.5f, 4, 1, kept, err));
    CHECK(kept == llama_kv_compress_plan(pos, sc, 0.5f, 4, 1));

    // (b) explicit keep list: exact retained set = keep + sinks + tail, exact complement evicted
    const std::vector<int32_t> keep = {5, 6, 20, 33};
    CHECK(llama_kv_compress_plan_from_keep_list(pos, {}, keep, 0.5f, 2, 3, kept, err));
    const std::vector<llama_pos> want = {0, 1, 5, 6, 20, 33, 37, 38, 39};
    CHECK(kept == want);
    // gapped (non-contiguous) occupied positions work, unknown position fails closed
    const auto gp = iota_pos(10, 0, 3);
    CHECK(llama_kv_compress_plan_from_keep_list(gp, {}, {3, 9}, 0.5f, 0, 0, kept, err));
    CHECK((kept == std::vector<llama_pos>{3, 9}));
    CHECK(!llama_kv_compress_plan_from_keep_list(gp, {}, {4}, 0.5f, 0, 0, kept, err));

    // (c) external scores: evicted set == bottom-k of a (score, index) sorted reference, ties -> lower index evicted
    std::vector<float> ties(30);
    for (int i = 0; i < 30; i++) ties[i] = (float) (i % 3);
    const auto pos30 = iota_pos(30);
    CHECK(llama_kv_compress_plan_from_keep_list(pos30, ties, {}, 0.4f, 2, 1, kept, err));
    std::vector<int> cand;
    for (int i = 2; i < 29; i++) cand.push_back(i);
    std::sort(cand.begin(), cand.end(), [&](int a, int b) { return ties[a] != ties[b] ? ties[a] < ties[b] : a < b; });
    const int n_ev = (int) ((30 - 2) * 0.4f);
    std::vector<bool> ev(30, false);
    for (int i = 0; i < n_ev; i++) ev[cand[i]] = true;
    std::vector<llama_pos> ref;
    for (int i = 0; i < 30; i++) if (!ev[i]) ref.push_back(i);
    CHECK(kept == ref);
    std::vector<llama_pos> kept2;
    CHECK(llama_kv_compress_plan_from_keep_list(pos30, ties, {}, 0.4f, 2, 1, kept2, err) && kept2 == kept); // deterministic

    // (d) invalid inputs fail closed and leave `kept` untouched
    kept = {123};
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, std::vector<float>(29, 1.f), {}, 0.5f, 0, 1, kept, err));
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, std::vector<float>(31, 1.f), {}, 0.5f, 0, 1, kept, err));
    std::vector<float> bad(30, 1.f); bad[3] = NAN;
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, bad, {}, 0.5f, 0, 1, kept, err));
    bad[3] = INFINITY;
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, bad, {}, 0.5f, 0, 1, kept, err));
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, {}, {-1, 4}, 0.5f, 0, 1, kept, err));
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, {}, {4, 30}, 0.5f, 0, 1, kept, err));
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, {}, {9, 4}, 0.5f, 0, 1, kept, err));
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, {}, {4, 4}, 0.5f, 0, 1, kept, err));
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, ties, {}, 1.5f, 0, 1, kept, err));
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, ties, {}, NAN, 0, 1, kept, err));
    CHECK(!llama_kv_compress_plan_from_keep_list(pos30, {}, {}, 0.5f, 0, 1, kept, err));
    CHECK((kept == std::vector<llama_pos>{123}));
    CHECK(llama_kv_compress_plan_from_keep_list({}, {}, {}, 0.5f, 4, 1, kept, err) == false);
    CHECK(llama_kv_compress_plan_from_keep_list({}, std::vector<float>{}, {1}, 0.5f, 4, 1, kept, err) == false);

    // (e) partial rotary d_rot=64 / d_head=256: forward then inverse round-trips; tail passes through untouched
    const int d_head = 256, d_rot = 64;
    std::vector<float> x(d_head), y(d_head), z(d_head);
    for (int i = 0; i < d_head; i++) x[i] = std::sin(0.37f * i) + 0.1f * i / d_head;
    float max_err = 0.f;
    for (int p : {0, 1, 17, 1000, 32768, 262143}) {
        llama_kv_compress_rope_forward(y.data(), x.data(), d_head, d_rot, 1.0e7f, p);
        llama_kv_compress_rope_inverse(z.data(), y.data(), d_head, d_rot, 1.0e7f, p);
        for (int i = 0; i < d_head; i++) max_err = std::max(max_err, std::fabs(z[i] - x[i]));
        for (int i = d_rot; i < d_head; i++) CHECK(y[i] == x[i]);
        if (p > 0) { // the rotated part really changed
            float d = 0; for (int i = 0; i < d_rot; i++) d += std::fabs(y[i] - x[i]);
            CHECK(d > 1e-3f);
        }
    }
    printf("rope round-trip max err %.3g\n", max_err);
    CHECK(max_err < 1e-5f);

    printf("test-kv-compress-keeplist: OK\n");
    return 0;
}
