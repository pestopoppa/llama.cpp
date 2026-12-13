// EXL3 CPU vs ROCm0 numerical parity (fail-closed). Exit 0 only if every case PASSes.
// Dense MUL_MAT (src2 = svh, src3 = suh) and MUL_MAT_ID (src3 = svh, src4 = suh),
// Both codebooks, native/band8 layouts, optional SVH and oracle-only formats.
// K = N = 256. Thresholds: CPU rel_l2 <= 3e-3, GPU oracle rel_rms <= 5e-4.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static const int    KD = 256, ND = 256, E = 4, NU = 2;
static const double THRESH = 3e-3;
static const double FUSED_THRESH = 2e-5;
static const double ORACLE_THRESH = 5e-4;

static uint16_t f2h(float f) { return ggml_fp32_to_fp16(f); }

struct Inputs {
    std::vector<uint8_t>  w;
    std::vector<uint16_t> suh, svh;
    std::vector<float>    x;
    std::vector<int32_t>  ids;
};

// Build graph on a no_alloc ctx, allocate on backend, upload, compute, download.
static bool run(ggml_backend_t be, ggml_type type, bool moe, int M, bool native, bool has_svh, int nhw, int window, const Inputs & in, std::vector<float> & y, int experts = E, int topk = NU) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int ne = moe ? experts : 1;
    const int channels = M == 1 || M >= 128 ? 1 : topk;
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
        x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, KD, channels, M);
        ggml_tensor * ids_storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, topk + 1, M);
        ids = ggml_view_2d(ctx, ids_storage, topk, M, ids_storage->nb[1], 0);
        out = ggml_mul_mat_id(ctx, w, x, ids);
        out->src[3] = svh;
        out->src[4] = suh;
    }
    if (native || !has_svh || nhw || window != 16) {
        const uint32_t bits = nhw ? nhw : 16 * ggml_exl3_bits(type);
        out->op_params[2] = int32_t((bits << 16) | (uint32_t(window) << 8) | ggml_exl3_codebook(type) |
                                    (native ? 1u << 25 : 0) | (has_svh ? 0 : 1u << 24));
    }
    if (!has_svh) out->src[moe ? 3 : 2] = nullptr;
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
    std::vector<float> poison(ggml_nelements(out), NAN);
    ggml_backend_tensor_set(out, poison.data(), 0, ggml_nbytes(out));
    const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    y.resize(ggml_nelements(out));
    if (ok) ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

extern "C" void ggml_cpu_exl3_set_gemv_max_rows(int rows);

int main() {
    // Changing dispatch between identical graphs requires independent launches.
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    unsetenv("GGML_HIP_EXL3_ORACLE");
    setenv("GGML_HIP_EXL3_MOE_SMALL32", "1", 1);
    // Compare ROCm0 against CPU's exact F32 EXL3 reference (not CPU's small-M Q8 GEMV approximation).
    ggml_cpu_exl3_set_gemv_max_rows(0);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t gpu = nullptr;
    if (ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0")) gpu = ggml_backend_dev_init(dev, nullptr);
    if (!cpu || !gpu) { std::printf("FAIL: backend init (cpu=%p ROCm0=%p)\n", (void *) cpu, (void *) gpu); return 2; }
    ggml_backend_cpu_set_n_threads(cpu, 2);

    int n_fail = 0, n_case = 0;
    for (bool wide_moe : { false, true })
    for (bool native : {false, true}) for (bool has_svh : {false, true})
    for (ggml_type type : { GGML_TYPE_EXL3_2, GGML_TYPE_EXL3M_2, GGML_TYPE_EXL3_3, GGML_TYPE_EXL3M_3,
                           GGML_TYPE_EXL3_4, GGML_TYPE_EXL3M_4, GGML_TYPE_EXL3_5, GGML_TYPE_EXL3M_5,
                           GGML_TYPE_EXL3_6, GGML_TYPE_EXL3M_6 }) {
        for (bool moe : { false, true }) {
            if (wide_moe && (!moe || ggml_exl3_bits(type) < 3 || ggml_exl3_bits(type) > 5)) continue;
            const int experts = wide_moe ? 128 : E, topk = wide_moe ? 8 : NU;
            for (int M : { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 32, 33, 45, 63, 64, 65, 128, 512, 2048 }) {
                if (wide_moe && M != 1 && M != 4 && M != 8 && M != 16 && M != 24 && M != 32) continue;
                // Exercise fractional-width/window fallback once per format/layout.
                const int nhw = M == 3 && ggml_exl3_bits(type) == 3 ? 40 : 0;
                const int window = nhw ? 14 : 16;
                std::mt19937 rng(1234u + 97u * M + (moe ? 7u : 0u) + unsigned(type));
                std::uniform_real_distribution<float> ud(0.5f, 1.5f);
                std::normal_distribution<float> nd(0.f, 1.f);
                Inputs in;
                const int ne = moe ? experts : 1;
                // EXL3 trellis decodes any bit pattern: random payload is a valid tensor.
                in.w.resize(ggml_row_size(type, KD) * ND * ne + 64);
                for (auto & b : in.w) b = uint8_t(rng());
                for (int i = 0; i < KD * ne; ++i) in.suh.push_back(f2h((rng() & 1 ? -1.f : 1.f) * 0.012f * ud(rng)));
                for (int i = 0; i < ND * ne; ++i) in.svh.push_back(f2h((rng() & 1 ? -1.f : 1.f) * ud(rng)));
                const int channels = M == 1 || M >= 128 ? 1 : topk;
                in.x.resize(size_t(KD) * (moe ? channels : 1) * M);
                for (auto & v : in.x) v = nd(rng);
                if (moe) for (int t = 0; t < M; ++t) {
                    for (int u = 0; u < topk; ++u) {
                        in.ids.push_back(wide_moe ? (t * topk + u) % experts :
                                         t % 11 == 10 ? -1 : (t + (t % 3 ? u * 3 : 0)) % experts);
                    }
                    in.ids.push_back(-1); // padding exercises a non-contiguous ID row stride
                }

                std::vector<float> yc, yg, yo, ya;
                const bool okc = run(cpu, type, moe, M, native, has_svh, nhw, window, in, yc, experts, topk);
                setenv("GGML_HIP_EXL3_FAST", "0", 1);
                const bool oko = run(gpu, type, moe, M, native, has_svh, nhw, window, in, yo, experts, topk);
                setenv("GGML_HIP_EXL3_FAST", "1", 1);
                const bool okg = run(gpu, type, moe, M, native, has_svh, nhw, window, in, yg, experts, topk);
                const bool ablate = wide_moe && M > 16;
                bool oka = true;
                if (ablate) {
                    setenv("GGML_HIP_EXL3_MOE_SMALL32", "0", 1);
                    oka = run(gpu, type, moe, M, native, has_svh, nhw, window, in, ya, experts, topk);
                    setenv("GGML_HIP_EXL3_MOE_SMALL32", "1", 1);
                }
                double max_abs = 0, num = 0, den = 0, oracle_num = 0, oracle_den = 0;
                double ablate_num = 0, ablate_oracle_num = 0;
                bool finite = okc && okg && oko && oka && yc.size() == yg.size() && yo.size() == yg.size() &&
                              (!ablate || ya.size() == yg.size()) && !yc.empty();
                if (finite) {
                    for (size_t i = 0; i < yc.size(); ++i) {
                        if (!std::isfinite(yc[i]) || !std::isfinite(yg[i]) || !std::isfinite(yo[i])) { finite = false; break; }
                        const double d = double(yg[i]) - yc[i];
                        max_abs = std::max(max_abs, std::fabs(d));
                        num += d * d; den += double(yc[i]) * yc[i];
                        const double od = double(yg[i]) - yo[i];
                        oracle_num += od * od; oracle_den += double(yo[i]) * yo[i];
                        if (ablate) {
                            if (!std::isfinite(ya[i])) { finite = false; break; }
                            const double ad = double(ya[i]) - yc[i], ao = double(ya[i]) - yo[i];
                            ablate_num += ad * ad; ablate_oracle_num += ao * ao;
                        }
                    }
                }
                const double rl2 = (finite && den > 0) ? std::sqrt(num / den) : INFINITY;
                const double oracle_rms = (finite && oracle_den > 0) ? std::sqrt(oracle_num / oracle_den) : INFINITY;
                const double ablate_rl2 = (finite && den > 0) ? std::sqrt(ablate_num / den) : INFINITY;
                const double ablate_oracle_rms = (finite && oracle_den > 0) ? std::sqrt(ablate_oracle_num / oracle_den) : INFINITY;
                const double cpu_thresh = moe && (M <= 16 || wide_moe) && !nhw ? FUSED_THRESH : THRESH;
                const bool pass = finite && den > 0 && rl2 <= cpu_thresh && oracle_rms <= ORACLE_THRESH &&
                                  ablate_rl2 <= THRESH && ablate_oracle_rms <= ORACLE_THRESH;
                n_case++; n_fail += !pass;
                std::printf("%-8s %-11s M=%-3d E=%d topk=%d native=%d svh=%d nhw=%d window=%d max_abs=%.6e rel_l2=%.6e oracle_rel_rms=%.6e ablate=%d ablate_oracle_rel_rms=%.6e %s\n", ggml_type_name(type),
                            moe ? "MUL_MAT_ID" : "MUL_MAT", M, ne, moe ? topk : 1, native, has_svh, nhw, window,
                            max_abs, rl2, oracle_rms, ablate, ablate_oracle_rms, pass ? "PASS" : "FAIL");
            }
        }
    }
    std::printf("SUMMARY cases=%d fail=%d %s\n", n_case, n_fail, n_fail ? "FAIL" : "PASS");
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return n_fail ? 1 : 0;
}
