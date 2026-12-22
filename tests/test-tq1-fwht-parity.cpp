// CPU parity: packed TQ1_0 folded weights (W_f = W H D) with explicit-post activation (D H x)
// vs F32 / BF16 references; 1024-pt normalized FWHT; negative controls (H D x, missing transform).
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void host_fwht(float * v, int n) {
    for (int h = 1; h < n; h *= 2)
        for (int i = 0; i < n; i += 2 * h)
            for (int j = i; j < i + h; j++) { float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
    const float s = 1.0f / sqrtf((float) n);
    for (int i = 0; i < n; i++) v[i] *= s;
}

// y[m] = A(type ta, m x k) * x(k), executed by the ggml CPU backend. hadamard: A is the F32 Hadamard matrix hint.
static std::vector<float> ggml_mm(ggml_type ta, const void * a, int64_t m, int64_t k, const float * x, bool hadamard) {
    ggml_init_params ip = { 64u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * A = ggml_new_tensor_2d(ctx, ta, k, m);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * Y = ggml_mul_mat(ctx, A, X);
    if (hadamard) ggml_mul_mat_set_hint(Y, GGML_HINT_SRC0_IS_HADAMARD);
    memcpy(A->data, a, ggml_nbytes(A));
    memcpy(X->data, x, ggml_nbytes(X));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    std::vector<float> y(m);
    memcpy(y.data(), Y->data, m * sizeof(float));
    ggml_free(ctx);
    return y;
}

static double rel_err(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); i++) { num += (a[i] - b[i]) * (a[i] - b[i]); den += (double) b[i] * b[i]; }
    return sqrt(num / den);
}

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); fails++; } } while (0)

int main() {
    const int n = 1024, m = 64;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> W(m * n), x(n), d(n);
    for (auto & v : W) v = nd(rng);
    for (auto & v : x) v = nd(rng);
    for (auto & v : d) v = (rng() & 1) ? 1.f : -1.f;

    // 1) ggml FWHT(1024) via hadamard hint vs host normalized FWHT
    {
        std::vector<float> Hm((size_t) n * n);
        for (int r = 0; r < n; r++) for (int i = 0; i < n; i++)
            Hm[(size_t) r * n + i] = (__builtin_popcount(r & i) & 1 ? -1.f : 1.f) / sqrtf((float) n);
        auto y  = ggml_mm(GGML_TYPE_F32, Hm.data(), n, n, x.data(), true);
        std::vector<float> ref = x; host_fwht(ref.data(), n);
        double e = rel_err(y, ref);
        printf("fwht1024 ggml vs host rel_err=%.3e\n", e);
        CHECK(e < 1e-5, "fwht1024 mismatch");
        host_fwht(ref.data(), n); // H H = I
        double e2 = rel_err(ref, x);
        CHECK(e2 < 1e-5, "H*H != I (%.3e)", e2);
    }

    // 2) folded weights W_f = W H D (row-wise), quantize to TQ1_0
    std::vector<float> Wf = W;
    for (int r = 0; r < m; r++) { host_fwht(&Wf[(size_t) r * n], n); for (int i = 0; i < n; i++) Wf[(size_t) r * n + i] *= d[i]; }
    const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_TQ1_0);
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_TQ1_0, n) * m);
    ggml_quantize_chunk(GGML_TYPE_TQ1_0, Wf.data(), q.data(), 0, m, n, nullptr);
    std::vector<float> Wdq(m * n);
    for (int r = 0; r < m; r++) tt->to_float(q.data() + r * ggml_row_size(GGML_TYPE_TQ1_0, n), &Wdq[(size_t) r * n], n);

    // activations
    std::vector<float> hx = x; host_fwht(hx.data(), n);
    std::vector<float> xpost(n), xwrong(n);                 // explicit-post: D H x ; wrong: H D x
    for (int i = 0; i < n; i++) { xpost[i] = d[i] * hx[i]; xwrong[i] = d[i] * x[i]; }
    host_fwht(xwrong.data(), n);

    auto y_true = ggml_mm(GGML_TYPE_F32, W.data(), m, n, x.data(), false);
    auto y_f32  = ggml_mm(GGML_TYPE_F32, Wdq.data(), m, n, xpost.data(), false);   // dequantized F32 reference
    std::vector<ggml_bf16_t> Wbf(m * n);
    for (int i = 0; i < m * n; i++) Wbf[i] = ggml_fp32_to_bf16(Wdq[i]);
    std::vector<float> Wbf_f(m * n); for (int i = 0; i < m * n; i++) Wbf_f[i] = ggml_bf16_to_fp32(Wbf[i]);
    auto y_bf   = ggml_mm(GGML_TYPE_F32, Wbf_f.data(), m, n, xpost.data(), false);
    auto y_tq1  = ggml_mm(GGML_TYPE_TQ1_0, q.data(), m, n, xpost.data(), false);   // packed TQ1_0 CPU dot
    auto y_wrong= ggml_mm(GGML_TYPE_TQ1_0, q.data(), m, n, xwrong.data(), false);
    auto y_nohad= ggml_mm(GGML_TYPE_TQ1_0, q.data(), m, n, x.data(), false);

    double e_tq_f32 = rel_err(y_tq1, y_f32), e_bf_f32 = rel_err(y_bf, y_f32);
    double e_tq_true = rel_err(y_tq1, y_true), e_wrong = rel_err(y_wrong, y_true), e_nohad = rel_err(y_nohad, y_true);
    printf("packed TQ1_0 vs dequant-F32 : %.3e (activations Q8_K-quantized)\n", e_tq_f32);
    printf("BF16-expanded vs dequant-F32: %.3e\n", e_bf_f32);
    printf("TQ1_0 vs true W x (quant err): %.3e\n", e_tq_true);
    printf("neg ctl H D x: %.3e   neg ctl no-transform: %.3e\n", e_wrong, e_nohad);
    CHECK(e_tq_f32 < 2e-2, "packed TQ1_0 dot diverges from dequant F32");
    CHECK(e_bf_f32 < 1e-2, "BF16 expansion diverges");
    CHECK(e_tq_true < 0.95, "TQ1_0 vs true too large");
    CHECK(e_wrong > 1.5 * e_tq_true, "wrong-order negative control not detected");
    CHECK(e_nohad > 1.5 * e_tq_true, "missing-transform negative control not detected");

    printf(fails ? "FAILED\n" : "PASSED\n");
    return fails ? 1 : 0;
}
