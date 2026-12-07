// [W13-B] fused SSM_CONV->SILU->VIEW(q)->L2(q)->VIEW(k)->L2(k): fused pass == unfused graph compute.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gdn-conv-l2-fuse.h"
#include "ggml-impl.h"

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


static int run_two(int nr, int T, int nth, int mode) {
    // Direct/gathered rows, transposed/contiguous current input, kill switch,
    // extra consumers, rollback, output buffers, no writeback, and staging aliases.
    const int D = 128, H = 16, qk = 2*D*H;
    ggml_context * ctx = ggml_init({128u*1024*1024, nullptr, false});
    auto * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3*nr, 3);
    auto * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    *(int32_t *) idx->data = 1;
    auto * row = ggml_view_2d(ctx, cache, 3*nr, 1, cache->nb[1], cache->nb[1]);
    auto * old = mode == 1 || mode == 2 ? ggml_get_rows(ctx, cache, idx) : row;
    old = ggml_reshape_3d(ctx, old, 3, nr, 1);
    auto * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nr, T);
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, nr);
    srand(778 + T);
    for (auto * x : {cache, cur, w}) {
        for (int64_t j = 0; j < ggml_nelements(x); ++j) ((float *) x->data)[j] = 4.0f*rand()/RAND_MAX - 2.0f;
    }
    std::vector<float> initial((float *) cache->data, (float *) cache->data + ggml_nelements(cache));
    std::vector<float> initial_cur((float *) cur->data, (float *) cur->data + ggml_nelements(cur));
    auto * current = ggml_transpose(ctx, cur);
    if (mode == 2) current = ggml_cont(ctx, current);
    auto * cat = ggml_concat(ctx, old, current, 0);
    auto * tail = ggml_view_3d(ctx, cat, 3, nr, 1, cat->nb[1], cat->nb[2], T*sizeof(float));
    auto * cont = ggml_cont(ctx, tail);
    auto * copy = ggml_cpy(ctx, cont, row);
    auto * conv = ggml_ssm_conv(ctx, cat, w);
    auto * silu = ggml_silu(ctx, conv);
    size_t nb = nr*sizeof(float);
    auto * vq = ggml_view_4d(ctx, silu, D, H, T, 1, D*sizeof(float), nb, nb*T, 0);
    auto * vk = ggml_view_4d(ctx, silu, D, H, T, 1, D*sizeof(float), nb, nb*T, D*H*sizeof(float));
    auto * vv = ggml_view_4d(ctx, silu, D, (nr-qk)/D, T, 1, D*sizeof(float), nb, nb*T, qk*sizeof(float));
    auto * q = ggml_l2_norm(ctx, vq, 1e-6f);
    auto * k = ggml_l2_norm(ctx, vk, 1e-6f);
    auto * v = ggml_cont(ctx, vv);
    if (mode == 6) ggml_set_output(cat);
    if (mode == 12) ggml_set_output(cont);
    auto * gf = ggml_new_graph(ctx);
    if (mode != 7) ggml_build_forward_expand(gf, copy);
    if (mode == 4) ggml_build_forward_expand(gf, ggml_cont(ctx, cat));
    if (mode == 9) ggml_build_forward_expand(gf, ggml_scale(ctx, cont, 2.0f));
    if (mode == 10) ggml_build_forward_expand(gf, ggml_cont(ctx, tail));
    if (mode == 14) ggml_build_forward_expand(gf, ggml_scale(ctx, row, 2.0f));
    if (mode == 5) {
        auto * dst = ggml_view_2d(ctx, cache, 3*nr, 1, cache->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cont(ctx, tail), dst));
    }
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, v);
    if (mode == 15 || mode == 16) {
        auto * alias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        alias->data = mode == 15 ? cat->data : cont->data;
        ggml_build_forward_expand(gf, ggml_scale(ctx, alias, 2.0f));
    }
    if (mode == 8) q->data = cat->data;
    if (mode == 11) q->data = cur->data;
    if (mode == 13) q->data = row->data;
    setenv("GGML_CPU_GDN_CONV_2SRC", "0", 1);
    ggml_cpu_set_gdn_conv_l2_fuse(0);
    if (ggml_graph_compute_with_ctx(ctx, gf, nth) != GGML_STATUS_SUCCESS) return 1;
    std::vector<std::vector<float>> ref;
    for (auto * x : {q, k, v, cache}) ref.emplace_back((float *) x->data, (float *) x->data + ggml_nelements(x));
    for (auto * x : {cat, cont, conv, silu, q, k, v}) {
        for (int64_t j = 0; j < ggml_nelements(x); ++j) ((float *) x->data)[j] = NAN;
    }
    memcpy(cache->data, initial.data(), initial.size()*sizeof(float));
    memcpy(cur->data, initial_cur.data(), initial_cur.size()*sizeof(float));
    setenv("GGML_CPU_GDN_CONV_2SRC", mode == 3 ? "0" : "1", 1);
    ggml_cpu_set_gdn_conv_l2_fuse(1);
    // Inspect the plan as well as numerics: a silently unfused graph cannot pass.
    ggml_cpu_gdn_conv_2src_setup(gf, 1);
    const bool planned = (cat->flags & GGML_CPU_TFLAG_CONV_SKIP) != 0;
    const bool expected = mode == 0 || mode == 1 || mode == 2 || mode == 7 || mode == 8;
    if (planned != expected) { fprintf(stderr, "unexpected plan nr=%d T=%d mode=%d planned=%d\n", nr,T,mode,planned); return 1; }
    ggml_cpu_gdn_conv_2src_setup(gf, 0);
    if (ggml_graph_compute_with_ctx(ctx, gf, nth) != GGML_STATUS_SUCCESS) return 1;
    double err[4] = {};
    int j = 0, rc = 0;
    for (auto * x : {q, k, v, cache}) {
        if (memcmp(x->data, ref[j].data(), ref[j].size()*sizeof(float))) rc = 1;
        for (size_t i = 0; i < ref[j].size(); ++i) {
            float f = ((float *) x->data)[i];
            err[j] = std::isfinite(f) ? fmax(err[j], fabs(f-ref[j][i])) : INFINITY;
        }
        ++j;
    }
    if (cat->flags & GGML_CPU_TFLAG_CONV_SKIP) rc = 1;
    if (expected && !std::isnan(((float *) cat->data)[ggml_nelements(cat)-1])) rc = 1;
    printf("2src nr=%d T=%d nth=%d mode=%d max_abs_err q=%.9g k=%.9g v=%.9g state=%.9g %s\n",
           nr,T,nth,mode,err[0],err[1],err[2],err[3],rc ? "FAIL" : "PASS");
    ggml_free(ctx);
    return rc;
}

int main() {
    int rc = 0, count = 0;
    for (int nr : {8192, 10240}) for (int T : {1, 3, 4}) for (int nth : {1, 8}) {
        for (int mode = 0; mode < 17; ++mode) { rc |= run_two(nr,T,nth,mode); ++count; }
    }
    for (int nr : {8192, 10240}) { rc |= run_two(nr, 3, 7, 0); ++count; }
    unsetenv("GGML_CPU_GDN_CONV_2SRC");
    for (int T : {1, 5, 16}) {
        rc |= run_case(T, 1, 7); ++count;
        rc |= run_case(T, 2, 48); ++count;
    }
    printf("%s cases=%d\n", rc == 0 ? "PASS" : "FAIL", count);
    return rc;
}
