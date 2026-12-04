// EXL3 CPU vs ROCm0 numerical parity (fail-closed). Exit 0 only if every case PASSes.
// Dense MUL_MAT (src2 = svh, src3 = suh) and MUL_MAT_ID (src3 = svh, src4 = suh),
// EXL3_4 / EXL3M_4, K = N = 256, M in {1, 4, 32, 64}. Threshold: rel_l2 <= 3e-3.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const int    KD = 256, ND = 256, E = 4, NU = 2;
static const double THRESH = 3e-3;

static uint16_t f2h(float f) { return ggml_fp32_to_fp16(f); }

struct Inputs {
    std::vector<uint8_t>  w;
    std::vector<uint16_t> suh, svh;
    std::vector<float>    x;
    std::vector<int32_t>  ids;
};

// Build graph on a no_alloc ctx, allocate on backend, upload, compute, download.
static bool run(ggml_backend_t be, ggml_type type, bool moe, int M, const Inputs & in, std::vector<float> & y) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int ne = moe ? E : 1;
    ggml_tensor * w   = ggml_new_tensor_3d(ctx, type, KD, ND, ne);
    ggml_tensor * suh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, KD, ne);
    ggml_tensor * svh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ND, ne);
    ggml_tensor * x = nullptr, * ids = nullptr, * out = nullptr;
    if (!moe) {
        w   = ggml_new_tensor_2d(ctx, type, KD, ND);
        suh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, KD);
        svh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, ND);
        x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KD, M);
        out = ggml_mul_mat(ctx, w, x);
        out->src[2] = svh;
        out->src[3] = suh;
    } else {
        x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, KD, NU, M);
        ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NU, M);
        out = ggml_mul_mat_id(ctx, w, x, ids);
        out->src[3] = svh;
        out->src[4] = suh;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { ggml_free(ctx); return false; }
    if (!ggml_backend_supports_op(be, out)) {
        std::printf("  backend %s does not support op\n", ggml_backend_name(be));
        ggml_backend_buffer_free(buf); ggml_free(ctx); return false;
    }
    if (in.w.size() < ggml_nbytes(w)) { ggml_backend_buffer_free(buf); ggml_free(ctx); return false; }
    ggml_backend_tensor_set(w,   in.w.data(),   0, ggml_nbytes(w));
    ggml_backend_tensor_set(suh, in.suh.data(), 0, ggml_nbytes(suh));
    ggml_backend_tensor_set(svh, in.svh.data(), 0, ggml_nbytes(svh));
    ggml_backend_tensor_set(x,   in.x.data(),   0, ggml_nbytes(x));
    if (ids) ggml_backend_tensor_set(ids, in.ids.data(), 0, ggml_nbytes(ids));
    const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    y.resize(ggml_nelements(out));
    if (ok) ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

extern "C" void ggml_cpu_exl3_set_gemv_max_rows(int rows);

int main() {
    // Compare ROCm0 against CPU's exact F32 EXL3 reference (not CPU's small-M Q8 GEMV approximation).
    ggml_cpu_exl3_set_gemv_max_rows(0);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t gpu = nullptr;
    if (ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0")) gpu = ggml_backend_dev_init(dev, nullptr);
    if (!cpu || !gpu) { std::printf("FAIL: backend init (cpu=%p ROCm0=%p)\n", (void *) cpu, (void *) gpu); return 2; }
    ggml_backend_cpu_set_n_threads(cpu, 8);

    int n_fail = 0, n_case = 0;
    for (ggml_type type : { GGML_TYPE_EXL3_4, GGML_TYPE_EXL3M_4 }) {
        for (bool moe : { false, true }) {
            for (int M : { 1, 4, 32, 64 }) {
                std::mt19937 rng(1234u + 97u * M + (moe ? 7u : 0u) + unsigned(type));
                std::uniform_real_distribution<float> ud(0.5f, 1.5f);
                std::normal_distribution<float> nd(0.f, 1.f);
                Inputs in;
                const int ne = moe ? E : 1;
                // EXL3 trellis decodes any bit pattern: random payload is a valid tensor.
                in.w.resize(ggml_row_size(type, KD) * ND * ne + 64);
                for (auto & b : in.w) b = uint8_t(rng());
                for (int i = 0; i < KD * ne; ++i) in.suh.push_back(f2h((rng() & 1 ? -1.f : 1.f) * 0.012f * ud(rng)));
                for (int i = 0; i < ND * ne; ++i) in.svh.push_back(f2h((rng() & 1 ? -1.f : 1.f) * ud(rng)));
                in.x.resize(size_t(KD) * (moe ? NU : 1) * M);
                for (auto & v : in.x) v = nd(rng);
                if (moe) for (int t = 0; t < M; ++t) for (int u = 0; u < NU; ++u) in.ids.push_back((t + u * 3) % E);

                std::vector<float> yc, yg;
                const bool okc = run(cpu, type, moe, M, in, yc);
                const bool okg = run(gpu, type, moe, M, in, yg);
                double max_abs = 0, num = 0, den = 0;
                bool finite = okc && okg && yc.size() == yg.size() && !yc.empty();
                if (finite) {
                    for (size_t i = 0; i < yc.size(); ++i) {
                        if (!std::isfinite(yc[i]) || !std::isfinite(yg[i])) { finite = false; break; }
                        const double d = double(yg[i]) - yc[i];
                        max_abs = std::max(max_abs, std::fabs(d));
                        num += d * d; den += double(yc[i]) * yc[i];
                    }
                }
                const double rl2 = (finite && den > 0) ? std::sqrt(num / den) : INFINITY;
                const bool pass = finite && den > 0 && rl2 <= THRESH;
                n_case++; n_fail += !pass;
                std::printf("%-8s %-11s M=%-3d max_abs=%.6e rel_l2=%.6e %s\n", ggml_type_name(type),
                            moe ? "MUL_MAT_ID" : "MUL_MAT", M, max_abs, rl2, pass ? "PASS" : "FAIL");
            }
        }
    }
    std::printf("SUMMARY cases=%d fail=%d %s\n", n_case, n_fail, n_fail ? "FAIL" : "PASS");
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return n_fail ? 1 : 0;
}
