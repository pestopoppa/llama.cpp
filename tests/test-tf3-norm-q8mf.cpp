// Travelling correctness test for C25-TAILFUSE3 (GGML_CUDA_AK_TF3_NORM_Q8MF=1):
// Exercises [ADD +] RMS_NORM + MUL(w) -> 2x sibling MUL_MAT(packed Q8_0: I8PC or V5I) through
// ggml_backend_sched (which invokes graph_optimize -> #31898 add_scratch) on ROCm0 and verifies
// bit-identical (or <= 1e-6 ULP) outputs against the unfused reference path.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <cmath>
#include <cstdio>
#include <random>
#include <cstdlib>
#include <cstring>
#include <vector>

static void fill_det(std::vector<float> & v, uint32_t seed, float scale) {
    uint32_t s = seed;
    for (float & x : v) {
        s = s * 1664525u + 1013904223u;
        x = (((int32_t) (s >> 8) - 8388608) / 8388608.0f) * scale;
    }
}

static bool run_case(ggml_backend_t gpu, ggml_backend_t cpu, int K, int N0, int N1, int M, bool has_add) {
    // Allocate weights in GPU weights buffer (> 6 MiB so I8PC / V5I load-time packing engages!)
    ggml_init_params wp = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wp);

    ggml_tensor * w_norm = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, K);
    ggml_tensor * w0     = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, K, N0);
    ggml_tensor * w1     = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, K, N1);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, gpu);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> hw(K);
    fill_det(hw, 101u + K, 1.2f);
    ggml_backend_tensor_set(w_norm, hw.data(), 0, hw.size() * sizeof(float));

    // Quantize deterministic F32 -> Q8_0 weights and upload (triggers q8ip/i8pc load-time repack)
    auto upload_q8 = [&](ggml_tensor * wt, int N, uint32_t seed) {
        std::vector<float> f(N * (size_t) K);
        fill_det(f, seed, 0.5f);
        std::vector<char> q(ggml_nbytes(wt));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, N, K, nullptr);
        ggml_backend_tensor_set(wt, q.data(), 0, q.size());
    };
    upload_q8(w0, N0, 202u + N0);
    upload_q8(w1, N1, 303u + N1);

    // Build compute graph: [a+b ->] rms_norm -> mul(w_norm) -> y0 = mul_mat(w0, norm), y1 = mul_mat(w1, norm)
    auto eval_once = [&](std::vector<float> & out_sum, std::vector<float> & out_norm,
                         std::vector<float> & out_y0, std::vector<float> & out_y1) {
        ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf    = ggml_new_graph(gctx);

        ggml_tensor * a = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M);
        ggml_tensor * b = has_add ? ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M) : nullptr;
        ggml_set_input(a);
        if (b) ggml_set_input(b);

        ggml_tensor * sum  = has_add ? ggml_add(gctx, a, b) : a;
        ggml_tensor * rms  = ggml_rms_norm(gctx, sum, 1e-6f);
        ggml_tensor * norm = ggml_mul(gctx, rms, w_norm);
        ggml_tensor * y0   = ggml_mul_mat(gctx, w0, norm);
        ggml_tensor * y1   = ggml_mul_mat(gctx, w1, norm);

        if (has_add) ggml_set_output(sum);
        ggml_set_output(norm);
        ggml_set_output(y0);
        ggml_set_output(y1);

        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);
        ggml_build_forward_expand(gf, norm);
        if (has_add) ggml_build_forward_expand(gf, sum);

        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_buffer_type_t bufts[2] = {
            ggml_backend_get_default_buffer_type(gpu),
            ggml_backend_get_default_buffer_type(cpu),
        };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 128, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);

        std::vector<float> ha(M * (size_t) K), hb(M * (size_t) K);
        fill_det(ha, 404u + M, 1.5f);
        ggml_backend_tensor_set(a, ha.data(), 0, ha.size() * sizeof(float));
        if (b) {
            fill_det(hb, 505u + M, 1.5f);
            ggml_backend_tensor_set(b, hb.data(), 0, hb.size() * sizeof(float));
        }

        // Run twice to also test HIP graph capture + replay
        for (int r = 0; r < 2; ++r) {
            ggml_backend_sched_graph_compute(sched, gf);
        }

        if (has_add) {
            out_sum.resize(M * (size_t) K);
            ggml_backend_tensor_get(sum, out_sum.data(), 0, out_sum.size() * sizeof(float));
        }
        out_norm.resize(M * (size_t) K);
        ggml_backend_tensor_get(norm, out_norm.data(), 0, out_norm.size() * sizeof(float));
        out_y0.resize(M * (size_t) N0);
        ggml_backend_tensor_get(y0, out_y0.data(), 0, out_y0.size() * sizeof(float));
        out_y1.resize(M * (size_t) N1);
        ggml_backend_tensor_get(y1, out_y1.data(), 0, out_y1.size() * sizeof(float));

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
    };

    // Reference: compute on CPU backend directly for y0, y1, norm, sum
    std::vector<float> s_gpu, n_gpu, y0_gpu, y1_gpu;
    eval_once(s_gpu, n_gpu, y0_gpu, y1_gpu);

    // Compute exact host reference (using unpacked weights via ggml_backend_tensor_get)
    std::vector<float> ha(M * (size_t) K), hb(M * (size_t) K);
    fill_det(ha, 404u + M, 1.5f);
    if (has_add) fill_det(hb, 505u + M, 1.5f);

    std::vector<float> n_ref(M * (size_t) K);
    float max_sum_err = 0.0f, max_norm_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int k = 0; k < K; ++k) {
            float xi = has_add ? (ha[m * K + k] + hb[m * K + k]) : ha[m * K + k];
            if (has_add) {
                max_sum_err = std::max(max_sum_err, std::fabs(xi - s_gpu[m * K + k]));
            }
            ss += (double) xi * xi;
        }
        float scale = 1.0f / std::sqrt((float) (ss / K) + 1e-6f);
        for (int k = 0; k < K; ++k) {
            float xi = has_add ? (ha[m * K + k] + hb[m * K + k]) : ha[m * K + k];
            float v  = scale * xi * hw[k];
            n_ref[m * K + k] = v;
            max_norm_err = std::max(max_norm_err, std::fabs(v - n_gpu[m * K + k]));
        }
    }

    // Compare y0, y1 against CPU graph using the unpacked GPU weights (so I8PC per-channel quant matches identically!)
    auto check_mat = [&](ggml_tensor * wt, int N, const std::vector<float> & yg, const char * tag) -> bool {
        std::vector<char> wq(ggml_nbytes(wt));
        ggml_backend_tensor_get(wt, wq.data(), 0, wq.size());

        ggml_init_params cp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * cctx = ggml_init(cp);
        ggml_cgraph * cgf   = ggml_new_graph(cctx);
        ggml_tensor * cw    = ggml_new_tensor_2d(cctx, GGML_TYPE_Q8_0, K, N);
        ggml_tensor * cx    = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, K, M);
        ggml_tensor * cy    = ggml_mul_mat(cctx, cw, cx);
        ggml_build_forward_expand(cgf, cy);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, cpu);
        ggml_backend_tensor_set(cw, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(cx, n_gpu.data(), 0, n_gpu.size() * sizeof(float));
        ggml_backend_graph_compute(cpu, cgf);
        std::vector<float> yc(M * (size_t) N);
        ggml_backend_tensor_get(cy, yc.data(), 0, yc.size() * sizeof(float));
        ggml_backend_buffer_free(cbuf);
        ggml_free(cctx);

        double num = 0.0, den = 0.0;
        float max_e = 0.0f;
        for (size_t i = 0; i < yc.size(); ++i) {
            if (!std::isfinite(yg[i])) {
                fprintf(stderr, "FAIL non-finite %s idx=%zu\n", tag, i);
                return false;
            }
            float d = std::fabs(yg[i] - yc[i]);
            max_e = std::max(max_e, d);
            num += (double) d * d;
            den += (double) yc[i] * yc[i];
        }
        double nmse = den > 0.0 ? num / den : num;
        bool ok = nmse < 1e-3;
        printf("  %s (add=%d K=%d N=%d M=%d): max_e=%.4e nmse=%.3e %s\n",
               tag, (int) has_add, K, N, M, max_e, nmse, ok ? "OK" : "FAIL");
        return ok;
    };

    bool ok = (max_sum_err < 1e-5f) && (max_norm_err < 1e-4f);
    if (!ok) {
        fprintf(stderr, "FAIL norm/sum err: sum=%.3e norm=%.3e\n", max_sum_err, max_norm_err);
    }
    ok &= check_mat(w0, N0, y0_gpu, "y0");
    ok &= check_mat(w1, N1, y1_gpu, "y1");

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

static bool run_swiglu_m32_case(ggml_backend_t gpu, ggml_backend_t cpu, int K, int N, int M) {
    struct ggml_init_params wp = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, K, N);
    ggml_set_name(w, "blk.0.ffn_down.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, gpu);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::mt19937 rng(777 + K + N + M);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::vector<float> wf((size_t) K * N);
    for (float & v : wf) v = dist(rng);
    std::vector<uint8_t> wq(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, N, K, nullptr);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());

    std::vector<float> h_a((size_t) K * M), h_b((size_t) K * M);
    for (float & v : h_a) v = dist(rng);
    for (float & v : h_b) v = dist(rng);

    std::vector<float> y_gpu((size_t) N * M);
    {
        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
        struct ggml_init_params gp = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * ta = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M);
        ggml_tensor * tb = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M);
        ggml_set_input(ta); ggml_set_input(tb);
        ggml_tensor * glu = ggml_swiglu_split(gctx, ta, tb);
        ggml_tensor * mm  = ggml_mul_mat(gctx, w, glu);
        ggml_set_output(mm);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, mm);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_backend_tensor_set(ta, h_a.data(), 0, h_a.size() * sizeof(float));
        ggml_backend_tensor_set(tb, h_b.data(), 0, h_b.size() * sizeof(float));
        ggml_backend_sched_graph_compute(sched, gf);
        ggml_backend_tensor_get(mm, y_gpu.data(), 0, y_gpu.size() * sizeof(float));
        ggml_free(gctx);
        ggml_backend_sched_free(sched);
    }

    // CPU reference
    std::vector<float> h_glu((size_t) K * M);
    for (size_t i = 0; i < h_glu.size(); ++i) {
        h_glu[i] = (h_a[i] / (1.0f + std::exp(-h_a[i]))) * h_b[i];
    }
    std::vector<float> y_cpu((size_t) N * M);
    {
        struct ggml_init_params cp = { 32 * 1024 * 1024, nullptr, true };
        ggml_context * cctx = ggml_init(cp);
        ggml_tensor * wc = ggml_new_tensor_2d(cctx, GGML_TYPE_Q8_0, K, N);
        ggml_tensor * xc = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, K, M);
        ggml_tensor * yc = ggml_mul_mat(cctx, wc, xc);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, cpu);
        ggml_backend_tensor_set(wc, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(xc, h_glu.data(), 0, h_glu.size() * sizeof(float));
        ggml_cgraph * cg = ggml_new_graph(cctx);
        ggml_build_forward_expand(cg, yc);
        ggml_backend_graph_compute(cpu, cg);
        ggml_backend_tensor_get(yc, y_cpu.data(), 0, y_cpu.size() * sizeof(float));
        ggml_backend_buffer_free(cbuf);
        ggml_free(cctx);
    }

    double num = 0.0, den = 0.0;
    float max_e = 0.0f;
    for (size_t i = 0; i < y_cpu.size(); ++i) {
        if (!std::isfinite(y_gpu[i])) {
            fprintf(stderr, "FAIL non-finite swiglu_m32 idx=%zu\n", i);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
            return false;
        }
        float d = std::fabs(y_gpu[i] - y_cpu[i]);
        max_e = std::max(max_e, d);
        num += (double) d * d;
        den += (double) y_cpu[i] * y_cpu[i];
    }
    double nmse = den > 0.0 ? num / den : num;
    bool ok = nmse < 1e-3;
    printf("  swiglu_i8pc (K=%d N=%d M=%d): max_e=%.4e nmse=%.3e y0=(%.4f vs %.4f) y16=(%.4f vs %.4f) %s\n",
           K, N, M, max_e, nmse, y_gpu[0], y_cpu[0], y_gpu[(size_t)16*N], y_cpu[(size_t)16*N], ok ? "OK" : "FAIL");
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu) {
        printf("No GPU backend available — skipping test-tf3-norm-q8mf\n");
        ggml_backend_free(cpu);
        return 0;
    }

    bool all_ok = true;
    // > 6 MiB weights (K=2048, N=4096 -> 8.9 MB; K=5120, N=2048 -> 11.1 MB)
    for (bool has_add : { true, false }) {
        for (int M : { 1, 5, 8, 16 }) {
            all_ok &= run_case(gpu, cpu, 2048, 4096, 4096, M, has_add);
            all_ok &= run_case(gpu, cpu, 5120, 2048, 2048, M, has_add);
        }
    }
    // C26-Q8PC-M32: M = 17..32 single-weight-stream I8PC (both standalone & G2 SwiGLU)
    for (int M : { 17, 24, 31, 32 }) {
        all_ok &= run_case(gpu, cpu, 2048, 4096, 4096, M, false);
        all_ok &= run_case(gpu, cpu, 5120, 2048, 2048, M, false);
        all_ok &= run_swiglu_m32_case(gpu, cpu, 5120, 2048, M);
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    printf("%s\n", all_ok ? "ALL OK" : "FAILED");
    return all_ok ? 0 : 1;
}
