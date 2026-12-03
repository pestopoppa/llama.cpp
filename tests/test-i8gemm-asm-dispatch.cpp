// Wave 32A: CPU checks for the gfx90a AITER i8gemm asm dispatch (ggml/src/ggml-cuda/i8gemm-asm-gfx90a.cuh):
//   (a) BpreShuffle(16,16) map == shuffle_weight(layout=(16,16)) reshape/permute, bijective, and the GPU repack's
//       chunk decode is its inverse (16-byte chunks read contiguously from q8pc_off);
//   (b) heuristic tile + splitK selector on 27B / A3B / Q38FN shapes;
//   (c) kernarg blob = 208 bytes with asm_gemm_a8w8.cu field offsets.
#define GGML_I8GEMM_ASM_HOST_ONLY
#include "../ggml/src/ggml-cuda/i8gemm-asm-gfx90a.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ggml_i8gemm_asm;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// torch: x.view(N/16, 16, K/32, 2, 16).permute(0, 2, 3, 1, 4).contiguous() -> flat index of element (n, k)
static int64_t torch_shuffle_ref(int64_t n, int64_t k, int64_t N, int64_t K) {
    const int64_t src_idx[5] = { n / 16, n % 16, k / 32, (k % 32) / 16, k % 16 };
    const int64_t src_shape[5] = { N / 16, 16, K / 32, 2, 16 };
    const int perm[5] = { 0, 2, 3, 1, 4 };
    int64_t off = 0;
    for (int d = 0; d < 5; ++d) {
        off = off * src_shape[perm[d]] + src_idx[perm[d]];
    }
    return off;
}

static void test_layout(int64_t N, int64_t K) {
    const int64_t total = N * K;
    std::vector<bool> hit(total, false), hit_src(total, false);
    int64_t bad = 0;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            const int64_t o = bshuf_off(n, k, K);
            if (o < 0 || o >= total || hit[o] || o != torch_shuffle_ref(n, k, N, K)) { ++bad; continue; }
            hit[o] = true;
            const int64_t s = q8pc_off(n, k, (int) (K / 256));
            if (s < 0 || s >= total || hit_src[s]) { ++bad; continue; }
            hit_src[s] = true;
        }
    }
    CHECK(bad == 0);
    // GPU repack decode: chunk c -> (n, k0); its 16 bytes must be bshuf_off(n, k0 .. k0+15) and q8pc-contiguous
    const int64_t KB = K / 32;
    for (int64_t c = 0; c < total / 16; ++c) {
        const int64_t b = c >> 5;
        const int     j = (int) (c & 31);
        const int64_t n = (b / KB) * 16 + (j & 15);
        const int64_t k = (b % KB) * 32 + (j >> 4) * 16;
        if (bshuf_off(n, k, K) != c * 16 || bshuf_off(n, k + 15, K) != c * 16 + 15 ||
            q8pc_off(n, k + 15, (int) (K / 256)) != q8pc_off(n, k, (int) (K / 256)) + 15) { ++bad; break; }
    }
    CHECK(bad == 0);
    printf("layout N=%lld K=%lld: %s\n", (long long) N, (long long) K, bad ? "FAIL" : "ok");
}

static void test_selector() {
    const int num_cu = 104;  // MI210
    struct shape { const char * tag; int N, K; };
    const shape shapes[] = {
        { "27B qkv",   10240, 5120 }, { "27B o", 5120, 6144 }, { "27B gate/up", 17408, 5120 },
        { "27B down",  5120, 17408 }, { "A3B attn", 4096, 2048 }, { "A3B o", 2048, 4096 },
        { "Q38FN up",  6144, 5120 },  { "Q38FN down", 5120, 6144 },
    };
    const int ms[] = { 16, 32, 64, 128, 512, 2048 };
    for (const shape & s : shapes) {
        for (int M : ms) {
            const selection sel = select(M, s.N, s.K, num_cu, 0);
            CHECK(sel.idx >= 0 && sel.idx < N_CFGS);
            if (sel.idx < 0) continue;
            const cfg & c = k_cfgs[sel.idx];
            CHECK(s.N % c.tile_n == 0);
            CHECK(sel.splitk >= 1 && sel.splitk <= 16 && (c.splitk || sel.splitk == 1));
            const int kps = (s.K + sel.splitk - 1) / sel.splitk, kpsa = (kps + 127) / 128 * 128;
            CHECK(s.K % kpsa == 0 || s.K / kpsa == sel.splitk - 1);
            printf("sel %-11s N=%5d K=%5d M=%4d -> %-7s ks=%d grid=(%d,%d)\n", s.tag, s.N, s.K, M, c.name, sel.splitk,
                   s.N / c.tile_n * sel.splitk, (M + c.tile_m - 1) / c.tile_m);
        }
    }
    // hand-derived: M=16 N=K=5120 on 104 CUs -> last min-round candidate is 16x128 with ks=2 (80 workgroups)
    const selection h = select(16, 5120, 5120, num_cu, 0);
    CHECK(h.idx == 8 && h.splitk == 2);
    // forced splitK drops 112x256 and keeps ks; misaligned forced ks is rejected (K=5120, ks=16 -> 384-wide splits -> 14)
    const selection f = select(64, 5120, 5120, num_cu, 4);
    CHECK(f.idx >= 1 && f.splitk == 4);
    CHECK(select(64, 5120, 5120, num_cu, 16).idx == -1);
    CHECK(select(64, 5120 + 64, 5120, num_cu, 0).idx == -1);  // N % 128 != 0
    // PPL A/B record (2026-12-02): at M=512 the heuristic ("heur") puts every 27B shape except N=6144 on the non-splitK
    // 112x256 tile, while FORCE_SPLITK=1 ("sk1") drops 112x256 and runs ALL of them on 160x128 with ks=1 (the
    // PKADDBF16CAS split-K epilogue is never executed in either arm). heur vs sk1 PPL is therefore a 112x256 vs 160x128
    // tile difference, not a split-K one.
    const int n512[] = { 5120, 8192, 10240, 12288, 17408, 34816 };
    for (int N : n512) {
        const selection hh = select(512, N, 5120, num_cu, 0), ss = select(512, N, 5120, num_cu, 1);
        CHECK(hh.idx == 0 && hh.splitk == 1);
        CHECK(ss.idx == 4 && ss.splitk == 1);
    }
    CHECK(select(512, 5120, 17408, num_cu, 0).idx == 0 && select(512, 5120, 17408, num_cu, 1).idx == 4);
    CHECK(select(512, 6144, 5120, num_cu, 0).idx == 4 && select(512, 6144, 5120, num_cu, 1).idx == 4);
}

static void test_kargs() {
    CHECK(sizeof(kargs) == 208);
    CHECK(offsetof(kargs, ptr_c) == 0);   CHECK(offsetof(kargs, ptr_a) == 16);  CHECK(offsetof(kargs, ptr_b) == 32);
    CHECK(offsetof(kargs, ptr_sa) == 48); CHECK(offsetof(kargs, ptr_sb) == 64); CHECK(offsetof(kargs, ptr_bias) == 80);
    CHECK(offsetof(kargs, m) == 96);      CHECK(offsetof(kargs, n) == 112);     CHECK(offsetof(kargs, k) == 128);
    CHECK(offsetof(kargs, lda) == 144);   CHECK(offsetof(kargs, ldb) == 160);   CHECK(offsetof(kargs, ldc) == 176);
    CHECK(offsetof(kargs, ks) == 192);
}

int main() {
    test_kargs();
    test_layout(256, 512);
    test_layout(5120, 6144);
    test_layout(17408, 5120);
    test_layout(5120, 17408);
    test_selector();
    printf("%s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
