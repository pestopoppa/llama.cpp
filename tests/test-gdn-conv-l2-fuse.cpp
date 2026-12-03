// [W13-B] fused SSM_CONV->SILU->VIEW(q)->L2(q)->VIEW(k)->L2(k): fused pass == unfused graph compute.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gdn-conv-l2-fuse.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int run_case(int T, int S, int nth) {
    const int nr = 10240, d_conv = 4, D = 128, Hq = 16, Hk = 16;
    const int qk = (Hq + Hk)*D;
    ggml_init_params ip = { 128u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * sx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_conv - 1 + T, nr, S);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, nr);
    srand(1234 + T);
    for (int64_t i = 0; i < ggml_nelements(sx); ++i) ((float *) sx->data)[i] = 4.0f*rand()/RAND_MAX - 2.0f;
    for (int64_t i = 0; i < ggml_nelements(w);  ++i) ((float *) w->data)[i]  = rand()/(float) RAND_MAX - 0.5f;

    ggml_tensor * conv = ggml_ssm_conv(ctx, sx, w);
    ggml_tensor * silu = ggml_silu(ctx, conv);
    const size_t nb1 = nr*sizeof(float);
    ggml_tensor * vq = ggml_view_4d(ctx, silu, D, Hq, T, S, D*sizeof(float), nb1, nb1*T, 0);
    ggml_tensor * vk = ggml_view_4d(ctx, silu, D, Hk, T, S, D*sizeof(float), nb1, nb1*T, (size_t) Hq*D*sizeof(float));
    ggml_tensor * vv = ggml_view_4d(ctx, silu, D, 48, T, S, D*sizeof(float), nb1, nb1*T, (size_t) qk*sizeof(float));
    ggml_tensor * lq = ggml_l2_norm(ctx, vq, 1e-6f);
    ggml_tensor * lk = ggml_l2_norm(ctx, vk, 1e-6f);
    ggml_tensor * sv = ggml_cont(ctx, vv);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, lq);
    ggml_build_forward_expand(gf, lk);
    ggml_build_forward_expand(gf, sv);
    if (gf->n_nodes < 6 || gf->nodes[0] != conv || gf->nodes[5] != lk) { fprintf(stderr, "node order unexpected\n"); return 1; }

    ggml_cpu_set_gdn_conv_l2_fuse(0); // reference = unfused graph compute
    ggml_graph_compute_with_ctx(ctx, gf, nth);
    const size_t nq = ggml_nelements(lq);
    std::vector<float> rq((float *) lq->data, (float *) lq->data + nq), rk((float *) lk->data, (float *) lk->data + nq);
    std::vector<float> rv((float *) sv->data, (float *) sv->data + ggml_nelements(sv));

    for (int64_t i = 0; i < ggml_nelements(lq); ++i) { ((float *) lq->data)[i] = NAN; ((float *) lk->data)[i] = NAN; }
    for (int64_t i = 0; i < ggml_nelements(silu); ++i) ((float *) silu->data)[i] = NAN;
    for (int64_t i = 0; i < ggml_nelements(sv); ++i) ((float *) sv->data)[i] = NAN;

    ggml_cpu_set_gdn_conv_l2_fuse(1);
    ggml_graph_compute_with_ctx(ctx, gf, nth);
    double dq = 0, dk = 0, dv = 0;
    for (size_t i = 0; i < nq; ++i) {
        dq = fmax(dq, fabs(((float *) lq->data)[i] - rq[i]) + (std::isnan(((float *) lq->data)[i]) ? 1e9 : 0));
        dk = fmax(dk, fabs(((float *) lk->data)[i] - rk[i]) + (std::isnan(((float *) lk->data)[i]) ? 1e9 : 0));
    }
    for (size_t i = 0; i < rv.size(); ++i) {
        const float f = ((float *) sv->data)[i];
        dv = fmax(dv, fabs(f - rv[i]) + (std::isnan(f) ? 1e9 : 0));
    }
    printf("T=%2d S=%d nth=%d  max|dq|=%.3g max|dk|=%.3g max|dv|=%.3g\n", T, S, nth, dq, dk, dv);
    ggml_free(ctx);
    return (dq < 1e-6 && dk < 1e-6 && dv < 1e-6) ? 0 : 1;
}

int main() {
    int rc = 0;
    for (int T : {1, 5, 16}) {
        rc |= run_case(T, 1, 7);
        rc |= run_case(T, 2, 48);
    }
    printf(rc == 0 ? "PASS\n" : "FAIL\n");
    return rc;
}
