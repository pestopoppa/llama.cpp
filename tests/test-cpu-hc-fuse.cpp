// [C25-CPU-HC-FUSE] Travelling unit test for GGML_CPU_HC_FUSE=1.
// Verifies all 4 hyper-connection seam patterns (HC_FUSE_COMBINE, HC_FUSE_MIX_TAIL,
// HC_FUSE_RMS_GAMMA, HC_FUSE_SCALE_SILU) on CPU across T=1, 5, 16 and nth=1, 8, 48
// against unfused reference (GGML_CPU_HC_FUSE=0).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> run_hc_graph(int64_t E, int64_t H, int64_t T, int nth, bool fused, long long * hits_out) {
    ggml_cpu_set_hc_fuse(fused ? 1 : 0);

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nth);

    ggml_init_params ip = { 128 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * res    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, H, T);
    ggml_tensor * bo     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, 1, T);
    ggml_tensor * inj    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
    ggml_tensor * gam    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H * E);
    ggml_tensor * gate_u = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H * E, T);
    ggml_tensor * silu_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);

    // 1. HC_FUSE_COMBINE: res + repeat(bo, res) * reshape(scale2(sigmoid(scale1(inj))))
    ggml_tensor * s1  = ggml_scale_bias(ctx, inj, 0.75f, -0.25f);
    ggml_tensor * sg  = ggml_sigmoid(ctx, s1);
    ggml_tensor * s2  = ggml_scale_bias(ctx, sg, 2.0f, 0.1f);
    ggml_tensor * wr  = ggml_reshape_3d(ctx, s2, 1, H, T);
    ggml_tensor * rep = ggml_repeat(ctx, bo, res);
    ggml_tensor * mul = ggml_mul(ctx, rep, wr);
    ggml_tensor * comb = ggml_add(ctx, res, mul);

    // 2. HC_FUSE_RMS_GAMMA: mul(reshape(rms_norm(comb)), gam)
    ggml_tensor * rms = ggml_rms_norm(ctx, comb, 1e-6f);
    ggml_tensor * rs  = ggml_reshape_2d(ctx, rms, H * E, T);
    ggml_tensor * xn  = ggml_mul(ctx, rs, gam);

    // 3. HC_FUSE_MIX_TAIL: mean_d1(reshape(mul(xn, sigmoid(gate_u))))
    ggml_tensor * sig_u = ggml_sigmoid(ctx, gate_u);
    ggml_tensor * gated = ggml_mul(ctx, xn, sig_u);
    ggml_tensor * rg    = ggml_reshape_3d(ctx, gated, E, H, T);
    ggml_tensor * mixed = ggml_mean_d1(ctx, rg);
    ggml_tensor * m2d   = ggml_reshape_2d(ctx, mixed, E, T);

    // 4. HC_FUSE_SCALE_SILU: silu(scale(silu_x))
    ggml_tensor * sx  = ggml_scale_bias(ctx, silu_x, 1.25f, -0.15f);
    ggml_tensor * act = ggml_silu(ctx, sx);

    ggml_tensor * out = ggml_add(ctx, m2d, act);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    std::mt19937 rng(12345 + (unsigned) (E * 7 + H * 31 + T * 101));
    std::normal_distribution<float> nd(0.0f, 0.8f);
    auto fill = [&](ggml_tensor * t) {
        std::vector<float> v((size_t) ggml_nelements(t));
        for (auto & x : v) x = nd(rng);
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    };
    fill(res); fill(bo); fill(inj); fill(gam); fill(gate_u); fill(silu_x);

    const long long h0 = ggml_cpu_hc_fuse_count();
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: graph compute failed\n");
        exit(2);
    }
    *hits_out = ggml_cpu_hc_fuse_count() - h0;

    std::vector<float> ret((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, ret.data(), 0, ggml_nbytes(out));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return ret;
}

int main() {
    int fails = 0;
    for (int64_t T : { 1, 5, 16 }) {
        for (int nth : { 1, 8, 48 }) {
            long long h_off = 0, h_on = 0;
            const auto ref = run_hc_graph(2560, 4, T, nth, false, &h_off);
            const auto got = run_hc_graph(2560, 4, T, nth, true,  &h_on);
            float max_err = 0.0f;
            size_t bitdiff = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const float e = fabsf(ref[i] - got[i]);
                if (e > max_err) max_err = e;
                if (memcmp(&ref[i], &got[i], sizeof(float)) != 0) bitdiff++;
            }
            const bool ok = (h_off == 0) && (h_on == 4) && (max_err <= 2e-6f);
            printf("hc-fuse-cpu E=2560 H=4 T=%-2lld nth=%-2d hits=%lld/%lld max_err=%.3e bitdiff=%zu %s\n",
                   (long long) T, nth, h_off, h_on, max_err, bitdiff, ok ? "OK" : "FAIL");
            if (!ok) fails++;
        }
    }
    printf("%s\n", fails == 0 ? "ALL OK" : "FAIL");
    return fails == 0 ? 0 : 1;
}
