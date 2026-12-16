// CPU-TINYBLAS-N67-TAIL-1: llamafile_sgemm / tinyBLAS_Q0_AVX column-tail fold parity.
//  (a) bit-exact: GGML_TINYBLAS_TAIL_FOLD=0 vs =1 (two child runs with --dump, memcmp)
//  (b) accuracy: vs scalar FP32 reference on dequantized operands (rel err < 1e-4)
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "llamafile/sgemm.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static const ggml_type kTypes[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_IQ4_NL };
static const int kN[]  = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16 };
static const int kM[]  = { 1, 3, 4, 5, 7, 16, 64, 259 };
static const int kK[]  = { 32, 64, 96, 160, 256 };
static const int kNT[] = { 1, 4, 8 };

struct stats { long cases = 0, sgemm = 0, declined = 0, ref_fail = 0; };

// runs every case, appends all outputs to `out`; checks vs reference
static bool run_all(std::vector<float> & out, stats & st) {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    for (ggml_type t : kTypes) {
        const auto * tt = ggml_get_type_traits(t);
        const auto * t8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
        for (int k : kK) for (int m : kM) for (int n : kN) {
            std::vector<float> af((size_t)m * k), bf((size_t)n * k);
            for (auto & v : af) v = U(rng);
            for (auto & v : bf) v = U(rng);
            std::vector<uint8_t> aq(ggml_row_size(t, k) * m), bq(ggml_row_size(GGML_TYPE_Q8_0, k) * n);
            ggml_quantize_chunk(t, af.data(), aq.data(), 0, m, k, nullptr);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, bf.data(), bq.data(), 0, n, k, nullptr);
            std::vector<float> ad((size_t)m * k), bd((size_t)n * k);
            for (int i = 0; i < m; ++i) tt->to_float(aq.data() + i * ggml_row_size(t, k), ad.data() + (size_t)i * k, k);
            for (int j = 0; j < n; ++j) t8->to_float(bq.data() + j * ggml_row_size(GGML_TYPE_Q8_0, k), bd.data() + (size_t)j * k, k);
            const int kb = k / 32;
            for (int nt : kNT) {
                ++st.cases;
                std::vector<float> C((size_t)m * n, NAN);
                std::vector<char> ok(nt, 0);
                std::vector<std::thread> th;
                for (int ith = 0; ith < nt; ++ith) th.emplace_back([&, ith] {
                    ggml_compute_params p = {};
                    p.ith = ith; p.nth = nt;
                    ok[ith] = llamafile_sgemm(&p, m, n, kb, aq.data(), kb, bq.data(), kb, C.data(), m,
                                              t, GGML_TYPE_Q8_0, GGML_TYPE_F32);
                });
                for (auto & x : th) x.join();
                if (!ok[0]) {
                    if (n != 1) { fprintf(stderr, "FAIL: llamafile_sgemm declined %s m=%d n=%d k=%d\n", ggml_type_name(t), m, n, k); return false; }
                    ++st.declined; continue; // n == 1 decode path: never tinyBLAS (by design)
                }
                ++st.sgemm;
                for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
                    double s = 0, sa = 0;
                    for (int l = 0; l < k; ++l) { double p = (double)ad[(size_t)i*k+l] * bd[(size_t)j*k+l]; s += p; sa += fabs(p); }
                    const double err = fabs((double)C[(size_t)j*m+i] - s) / (sa > 0 ? sa : 1.0);
                    if (!(err < 1e-4)) {
                        if (st.ref_fail++ < 10) fprintf(stderr, "REF FAIL %s m=%d n=%d k=%d nt=%d (%d,%d) got %g want %g\n",
                                                        ggml_type_name(t), m, n, k, nt, i, j, C[(size_t)j*m+i], s);
                    }
                }
                out.insert(out.end(), C.begin(), C.end());
            }
        }
    }
    return st.ref_fail == 0;
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    if (argc == 3 && strcmp(argv[1], "--dump") == 0) {
        std::vector<float> out; stats st;
        const bool ok = run_all(out, st);
        FILE * f = fopen(argv[2], "wb");
        if (!f) return 2;
        fwrite(out.data(), sizeof(float), out.size(), f); fclose(f);
        printf("  [TAIL_FOLD=%s] cases=%ld sgemm=%ld declined(n=1)=%ld ref_fail=%ld floats=%zu\n",
               getenv("GGML_TINYBLAS_TAIL_FOLD") ? getenv("GGML_TINYBLAS_TAIL_FOLD") : "unset", st.cases, st.sgemm, st.declined, st.ref_fail, out.size());
        return ok ? 0 : 1;
    }
    const std::string self = argv[0];
    const std::string f0 = "tinyblas-n67-fold0.bin", f1 = "tinyblas-n67-fold1.bin";
    int r0 = system(("GGML_TINYBLAS_TAIL_FOLD=0 '" + self + "' --dump " + f0).c_str());
    int r1 = system(("GGML_TINYBLAS_TAIL_FOLD=1 '" + self + "' --dump " + f1).c_str());
    if (r0 != 0 || r1 != 0) { fprintf(stderr, "FAIL: child run (fold0=%d fold1=%d)\n", r0, r1); return 1; }
    auto rd = [](const std::string & p) { std::vector<char> v; FILE * f = fopen(p.c_str(), "rb"); if (!f) return v;
        fseek(f, 0, SEEK_END); v.resize(ftell(f)); fseek(f, 0, SEEK_SET); if (fread(v.data(), 1, v.size(), f) != v.size()) v.clear(); fclose(f); return v; };
    auto a = rd(f0), b = rd(f1);
    remove(f0.c_str()); remove(f1.c_str());
    long diff = 0;
    if (a.size() != b.size() || a.empty()) { fprintf(stderr, "FAIL: dump size %zu vs %zu\n", a.size(), b.size()); return 1; }
    for (size_t i = 0; i < a.size(); i += 4) diff += memcmp(&a[i], &b[i], 4) != 0;
    printf("bit-exact TAIL_FOLD=0 vs 1: %zu floats, %ld differ, memcmp=%d\n", a.size() / 4, diff, memcmp(a.data(), b.data(), a.size()));
    if (diff) { printf("FAIL\n"); return 1; }
    printf("PASS\n");
    return 0;
}
