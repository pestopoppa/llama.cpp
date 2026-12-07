// GGML_CPU_HC_FUSE on the qwen4exp build_hc_mix + build_hc_combine subgraphs, old (split down/inject,
// 1D gamma) and new (merged down_inject, 2D gamma) topology, against the unfused graph.
// Buffers come from ggml_gallocr so the planner's aliasing checks see real memory reuse.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static const int64_t H    = 4;
static const int64_t N_LO = 64;

enum pattern { FULL, COMBINE, MIX_TAIL, RMS_GAMMA, SCALE_SILU };
static const char * pattern_name[] = { "FULL", "COMBINE", "MIX_TAIL", "RMS_GAMMA", "SCALE_SILU" };

struct result {
    std::vector<float> out;
    long long          hits;
};

static result run(pattern pat, bool merged, int64_t E, int64_t T, int nth, bool fused) {
    ggml_cpu_set_hc_fuse(fused ? 1 : 0);

    ggml_init_params ip = { 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(ip);  // weights and inputs
    ggml_context * ctx  = ggml_init(ip);  // graph

    std::vector<ggml_tensor *> leafs;
    auto leaf = [&](int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor * t = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_input(t);
        leafs.push_back(t);
        return t;
    };
    auto leaf2 = [&](int64_t n0, int64_t n1) {
        ggml_tensor * t = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n0, n1);
        ggml_set_input(t);
        leafs.push_back(t);
        return t;
    };

    ggml_cgraph * gf = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> outs;
    auto output = [&](ggml_tensor * t) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
        outs.push_back(t);
    };

    const float inv_h = 1.0f / (float) H;

    auto norm = [&](ggml_tensor * x) {
        ggml_tensor * r = ggml_rms_norm(ctx, x, 1e-6f);
        ggml_tensor * xn = merged
            ? ggml_mul(ctx, r, leaf2(E, H))
            : ggml_mul(ctx, ggml_reshape_2d(ctx, r, H * E, T), ggml_new_tensor_1d(wctx, GGML_TYPE_F32, H * E));
        if (!merged) {
            ggml_set_input(xn->src[1]);
            leafs.push_back(xn->src[1]);
        }
        return ggml_reshape_2d(ctx, xn, H * E, T);
    };
    auto gate_mean = [&](ggml_tensor * xn, ggml_tensor * u) {
        ggml_tensor * gated = ggml_mul(ctx, xn, ggml_sigmoid(ctx, u));
        ggml_tensor * mixed = ggml_mean_d1(ctx, ggml_reshape_3d(ctx, gated, E, H, T));
        return ggml_reshape_2d(ctx, mixed, E, T);
    };
    // returns lo (post SILU); *inject gets the [H, T] scatter weights
    auto down = [&](ggml_tensor * xn, ggml_tensor ** inject) {
        if (merged) {
            ggml_tensor * li = ggml_scale(ctx, ggml_mul_mat(ctx, leaf2(H * E, N_LO + H), xn), inv_h);
            ggml_tensor * lo = ggml_view_2d(ctx, li, N_LO, T, li->nb[1], 0);
            *inject = ggml_view_2d(ctx, li, H, T, li->nb[1], ggml_row_size(li->type, N_LO));
            return ggml_silu(ctx, lo);
        }
        ggml_tensor * lo = ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, leaf2(H * E, N_LO), xn), inv_h));
        *inject = ggml_mul_mat(ctx, leaf2(H * E, H), xn);
        return lo;
    };
    auto combine = [&](ggml_tensor * res, ggml_tensor * block_out, ggml_tensor * inject) {
        ggml_tensor * w = ggml_sigmoid(ctx, merged ? inject : ggml_scale(ctx, inject, inv_h));
        w = ggml_reshape_3d(ctx, ggml_scale(ctx, w, 2.0f), 1, H, T);
        ggml_tensor * b = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, block_out, E, 1, T), E, H, T, 1);
        return ggml_add(ctx, res, ggml_mul(ctx, b, w));
    };

    if (pat == FULL) {
        // two mix + block + combine seams, as in one layer (attn, ffn)
        ggml_tensor * res = ggml_cont(ctx, leaf(E, H, T));
        for (int seam = 0; seam < 2; ++seam) {
            ggml_tensor * inject = nullptr;
            ggml_tensor * xn = norm(res);
            ggml_tensor * lo = down(xn, &inject);
            // narrow up-projection weight keeps the gate logits small
            ggml_tensor * mixed = gate_mean(xn, ggml_mul_mat(ctx, leaf2(N_LO, H * E), lo));
            ggml_build_forward_expand(gf, mixed);
            ggml_tensor * block = ggml_mul(ctx, mixed, leaf2(E, 1));
            res = combine(res, block, inject);
        }
        output(res);
    } else {
        // one pattern alone; the planner only looks at graphs holding a MEAN_D1, so add an unfusable one
        output(ggml_mean_d1(ctx, leaf(16, H, 1)));
        if (pat == COMBINE) {
            ggml_tensor * inject;
            if (merged) {
                ggml_tensor * li = ggml_scale(ctx, leaf2(N_LO + H, T), inv_h);
                inject = ggml_view_2d(ctx, li, H, T, li->nb[1], ggml_row_size(li->type, N_LO));
            } else {
                inject = leaf2(H, T);
            }
            output(combine(leaf(E, H, T), leaf2(E, T), inject));
        } else if (pat == MIX_TAIL) {
            output(gate_mean(leaf2(H * E, T), leaf2(H * E, T)));
        } else if (pat == RMS_GAMMA) {
            output(norm(leaf(E, H, T)));
        } else if (merged) {
            ggml_tensor * li = ggml_scale(ctx, leaf2(N_LO + H, T), inv_h);
            output(ggml_silu(ctx, ggml_view_2d(ctx, li, N_LO, T, li->nb[1], 0)));
            // the second user of the shared SCALE must still see scaled values
            output(ggml_cont(ctx, ggml_view_2d(ctx, li, H, T, li->nb[1], ggml_row_size(li->type, N_LO))));
        } else {
            output(ggml_silu(ctx, ggml_scale(ctx, leaf2(N_LO, T), inv_h)));
        }
    }

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nth);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!wbuf || !ggml_gallocr_alloc_graph(galloc, gf)) {
        fprintf(stderr, "FAIL: alloc\n");
        exit(2);
    }

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    for (ggml_tensor * t : leafs) {
        std::vector<float> v((size_t) ggml_nelements(t));
        // weights of wide matmuls are scaled down so activations stay O(1)
        const float k = t->ne[0] >= N_LO && t->ne[1] >= H && t->ne[0] != E ? 1.0f / sqrtf((float) t->ne[0]) : 1.0f;
        for (auto & x : v) x = k * nd(rng);
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }

    const long long h0 = ggml_cpu_hc_fuse_count();
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: compute\n");
        exit(2);
    }

    result r;
    r.hits = ggml_cpu_hc_fuse_count() - h0;
    for (ggml_tensor * t : outs) {
        const size_t off = r.out.size();
        r.out.resize(off + (size_t) ggml_nelements(t));
        ggml_backend_tensor_get(t, r.out.data() + off, 0, ggml_nbytes(t));
    }

    ggml_gallocr_free(galloc);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ggml_free(wctx);
    ggml_backend_free(be);
    return r;
}

int main() {
    int   fails     = 0;
    float worst_all = 0.0f;
    for (bool merged : { false, true }) {
        for (pattern pat : { FULL, COMBINE, MIX_TAIL, RMS_GAMMA, SCALE_SILU }) {
            long long hmin = 1000, hmax = 0;
            float worst = 0.0f;
            for (int64_t E : { 2048, 2560 }) {
                for (int64_t T : { 1, 2, 4, 8 }) {
                    for (int nth : { 1, 8, 48 }) {
                        const result ref = run(pat, merged, E, T, nth, false);
                        const result got = run(pat, merged, E, T, nth, true);
                        float err = ref.out.size() == got.out.size() ? 0.0f : INFINITY;
                        for (size_t i = 0; i < ref.out.size() && i < got.out.size(); ++i) {
                            const float e = fabsf(ref.out[i] - got.out[i]);
                            err = std::isnan(e) ? INFINITY : std::max(err, e);
                        }
                        hmin  = std::min(hmin, got.hits);
                        hmax  = std::max(hmax, got.hits);
                        worst = std::max(worst, err);
                        // every seam must fire: 2 seams x 4 patterns in the layer graph
                        const long long want = pat == FULL ? 8 : 1;
                        if (ref.hits != 0 || got.hits != want || !(err < 1e-5f)) {
                            printf("FAIL %s %s E=%d T=%d nth=%d hits=%lld/%lld err=%.3e\n", merged ? "new" : "old",
                                   pattern_name[pat], (int) E, (int) T, nth, ref.hits, got.hits, err);
                            fails++;
                        }
                    }
                }
            }
            printf("%s %-10s hits=%lld..%lld max_err=%.3e\n", merged ? "new" : "old", pattern_name[pat], hmin, hmax, worst);
            worst_all = std::max(worst_all, worst);
        }
    }
    printf("%s max_err=%.3e fails=%d\n", fails == 0 ? "ALL OK" : "FAIL", worst_all, fails);
    return fails == 0 ? 0 : 1;
}
