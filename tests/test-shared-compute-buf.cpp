// DF2-DRAFT-SHARED-COMPUTE-BUF-1: parent (target) / child (draft) scheduler compute-buffer sharing.
// Emulates the llama_context reuse protocol: a graph is reused (no rebuild/alloc) unless the scheduler
// reports its shared buffers as stale (generation bumped by a sharer's grow) -> can_reuse is forced false.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } else { printf("  ok: %s\n", #c); } } while (0)

struct side {
    ggml_backend_sched_t sched = nullptr;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * a = nullptr, * b = nullptr, * out = nullptr;
    int64_t n = 0;
    int n_build = 0, n_reuse = 0, n_stale = 0;

    void build(int64_t n_) {
        if (ctx) ggml_free(ctx);
        ggml_init_params ip = { ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        n = n_;
        a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n); ggml_set_input(a);
        b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n); ggml_set_input(b);
        ggml_tensor * c = ggml_mul(ctx, a, b);
        ggml_tensor * d = ggml_add(ctx, c, a);
        ggml_tensor * e = ggml_sqr(ctx, d);
        ggml_tensor * f = ggml_add(ctx, e, ggml_scale(ctx, c, 0.25f));
        out = ggml_scale(ctx, f, 0.5f); ggml_set_output(out);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_sched_reset(sched);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
        n_build++;
    }

    // one "ubatch": reuse the previous graph if the size matches and the buffers are not stale
    std::vector<float> run(int64_t n_, int seed) {
        const bool stale = ggml_backend_sched_buffers_stale(sched);
        if (stale) n_stale++;
        if (gf && n == n_ && !stale) { n_reuse++; } else { build(n_); }
        std::vector<float> va(n), vb(n), r(n);
        for (int64_t i = 0; i < n; i++) { va[i] = 0.001f*(float)((i*7 + seed) % 997) - 0.3f; vb[i] = 0.002f*(float)((i*13 + 3*seed) % 503) - 0.5f; }
        ggml_backend_tensor_set(a, va.data(), 0, n*sizeof(float));
        ggml_backend_tensor_set(b, vb.data(), 0, n*sizeof(float));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, r.data(), 0, n*sizeof(float));
        return r;
    }
    ~side() { if (ctx) ggml_free(ctx); }
};

static size_t buf_size(ggml_backend_sched_t s, ggml_backend_t be) { return ggml_backend_sched_get_buffer_size(s, be); }

struct step { int who; int64_t n; int seed; }; // who: 0 parent, 1 child

static std::vector<std::vector<float>> run_seq(bool share, ggml_backend_t be_p, ggml_backend_t be_c, const std::vector<step> & seq,
                                               size_t & bytes, side & P, side & C, bool verbose_checks) {
    P.sched = ggml_backend_sched_new(&be_p, nullptr, 1, 2048, false, false);
    C.sched = ggml_backend_sched_new(&be_c, nullptr, 1, 2048, false, false);
    std::vector<std::vector<float>> outs;
    // parent allocates first (target context is created before the draft)
    outs.push_back(P.run(seq[0].n, seq[0].seed));
    if (share) {
        CHECK(ggml_backend_sched_share_buffers(C.sched, P.sched));
        CHECK(ggml_backend_sched_buffers_shared(P.sched) && ggml_backend_sched_buffers_shared(C.sched));
        CHECK(!ggml_backend_sched_share_buffers(C.sched, P.sched)); // double attach refused
    }
    size_t peak = 0;
    for (size_t i = 1; i < seq.size(); i++) {
        side & S = seq[i].who == 0 ? P : C;
        const uint64_t g0 = ggml_backend_sched_buffers_generation(P.sched);
        const bool p_stale_before = ggml_backend_sched_buffers_stale(P.sched);
        outs.push_back(S.run(seq[i].n, seq[i].seed));
        if (share && verbose_checks && seq[i].who == 1 && ggml_backend_sched_buffers_generation(P.sched) != g0) {
            printf("  child grew the shared buffer at step %zu (gen %llu -> %llu)\n", i,
                   (unsigned long long) g0, (unsigned long long) ggml_backend_sched_buffers_generation(P.sched));
            CHECK(!p_stale_before);
            CHECK(ggml_backend_sched_buffers_stale(P.sched));  // parent's can_reuse must now be forced false
            CHECK(!ggml_backend_sched_buffers_stale(C.sched));
        }
        size_t cur = share ? buf_size(P.sched, be_p) : buf_size(P.sched, be_p) + buf_size(C.sched, be_c);
        if (cur > peak) peak = cur;
    }
    bytes = peak;
    return outs;
}

int main() {
    ggml_backend_t be_p = ggml_backend_cpu_init();
    ggml_backend_t be_c = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be_p, 2);
    ggml_backend_cpu_set_n_threads(be_c, 2);

    // interleaved parent -> child -> parent; the child grows past the parent at step 4 (generation bump)
    const std::vector<step> seq = {
        {0, 4096, 1}, {1, 1024, 2}, {0, 4096, 3}, {1, 1024, 4}, {1, 8192, 5}, {0, 4096, 6},
        {1, 8192, 7}, {0, 4096, 8}, {0, 4096, 9}, {1, 1024, 10}, {0, 4096, 11},
    };

    printf("[1] LLAMA_SHARE_COMPUTE_BUFFERS=0 (private buffers)\n");
    size_t bytes_off = 0, bytes_on = 0;
    std::vector<std::vector<float>> off, on;
    {
        side P, C;
        off = run_seq(false, be_p, be_c, seq, bytes_off, P, C, false);
        CHECK(!ggml_backend_sched_buffers_shared(P.sched) && !ggml_backend_sched_buffers_stale(P.sched));
        CHECK(ggml_backend_sched_buffers_generation(P.sched) == 0);
        ggml_backend_sched_free(P.sched); ggml_backend_sched_free(C.sched);
    }
    printf("[2] LLAMA_SHARE_COMPUTE_BUFFERS=1 (shared parent/child pool)\n");
    {
        side P, C;
        on = run_seq(true, be_p, be_c, seq, bytes_on, P, C, true);
        printf("  parent: builds=%d reuses=%d stale-forced=%d | child: builds=%d reuses=%d stale-forced=%d\n",
               P.n_build, P.n_reuse, P.n_stale, C.n_build, C.n_reuse, C.n_stale);
        CHECK(P.n_stale >= 1);   // generation invalidation hit the parent's graph reuse
        CHECK(P.n_reuse >= 1);   // reuse still works when nothing was grown
        CHECK(buf_size(P.sched, be_p) == buf_size(C.sched, be_c)); // one physical buffer
        // free order: child after parent (refcounted pool), then a fresh private sched still works
        ggml_backend_sched_free(P.sched);
        std::vector<float> r = C.run(1024, 99);
        CHECK(r.size() == 1024);
        ggml_backend_sched_free(C.sched);
    }

    printf("[3] bit-exact parity across %zu interleaved steps\n", seq.size());
    bool same = off.size() == on.size();
    for (size_t i = 0; same && i < off.size(); i++) {
        same = off[i].size() == on[i].size() && memcmp(off[i].data(), on[i].data(), off[i].size()*sizeof(float)) == 0;
        if (!same) fprintf(stderr, "  mismatch at step %zu\n", i);
    }
    CHECK(same);

    printf("[4] compute-buffer bytes: private peak = %zu, shared peak = %zu, saved = %zu (%.1f%%)\n",
           bytes_off, bytes_on, bytes_off - bytes_on, 100.0*(double)(bytes_off - bytes_on)/(double)bytes_off);
    CHECK(bytes_on < bytes_off);

    printf("[5] C API gate\n");
    CHECK(!llama_attach_shared_compute_buffers(nullptr, nullptr));

    printf("[6] duplicate-buft shared-pool attach, grow, and teardown\n");
    {
        // Two backends sharing the same CPU buffer type alias pool->buffers[0] == pool->buffers[1].
        // Exercise both pre-allocated dst teardown inside share_buffers() and final pool teardown.
        ggml_backend_t bes[2] = { be_p, be_c };
        ggml_backend_buffer_type_t bufts[2] = {
            ggml_backend_get_default_buffer_type(be_p),
            ggml_backend_get_default_buffer_type(be_c),
        };
        side A, B, C;
        A.sched = ggml_backend_sched_new(bes, bufts, 2, 2048, false, false);
        B.sched = ggml_backend_sched_new(bes, bufts, 2, 2048, false, false);
        C.sched = ggml_backend_sched_new(bes, bufts, 2, 2048, false, false);
        // Pre-allocate both A and B privately so share_buffers() frees B's aliased duplicate-buft slots.
        auto ra = A.run(1024, 1);
        auto rb0 = B.run(512, 2);
        CHECK(ra.size() == 1024 && rb0.size() == 512);
        CHECK(ggml_backend_sched_share_buffers(B.sched, A.sched));
        CHECK(ggml_backend_sched_share_buffers(C.sched, A.sched));
        // Grow shared pool through C, then run A and B and free all three in non-creation order.
        auto rc = C.run(4096, 3);
        auto ra2 = A.run(1024, 4);
        auto rb2 = B.run(2048, 5);
        CHECK(rc.size() == 4096 && ra2.size() == 1024 && rb2.size() == 2048);
        CHECK(buf_size(A.sched, be_p) > 0 && buf_size(A.sched, be_c) == 0);
        ggml_backend_sched_free(B.sched);
        ggml_backend_sched_free(A.sched);
        ggml_backend_sched_free(C.sched);
    }

    ggml_backend_free(be_p);
    ggml_backend_free(be_c);
    printf(n_fail == 0 ? "ALL PASS\n" : "FAILED (%d)\n", n_fail);
    return n_fail == 0 ? 0 : 1;
}
