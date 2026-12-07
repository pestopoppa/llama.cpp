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
#include <cstring>
#include <random>
#include <vector>

extern "C" long long ggml_cpu_hc_fuse_barrier_count(void);
extern "C" long long ggml_cpu_hc_fuse_unsafe_count(void);

extern "C" void ggml_cpu_set_hc_fuse_merged_scale_silu(int on);
extern "C" int  ggml_cpu_hc_fuse_last_skip_count(void);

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

// Forced aliasing: tensor memory is placed by hand so that dst reuses one of the anchor's inputs.
enum alias_case {
    MIX_XN_S0, MIX_XN_S3, MIX_U_S1, MIX_XN_OFF16,
    COMB_RES, COMB_BO_S0, COMB_BO_S2, COMB_BO_OFF16, COMB_INJ, COMB_INJ_BO_S1,
    N_ALIAS
};
static const char * alias_name[] = {
    "MIX_TAIL dst=xn[s0]", "MIX_TAIL dst=xn[s3]", "MIX_TAIL dst=u[s1]", "MIX_TAIL dst=xn+16",
    "COMBINE dst=res", "COMBINE bo=dst[s0]", "COMBINE bo=dst[s2]", "COMBINE bo=dst+16", "COMBINE inj<dst", "COMBINE inj<dst,bo=dst[s1]",
};

// expected node-internal barriers
static long long alias_barriers(alias_case c, int64_t T) {
    switch (c) {
        case MIX_XN_S0: case MIX_XN_S3: case MIX_U_S1: case COMB_BO_S0: case COMB_BO_S2: return T == 1 ? 0 : 1;
        case COMB_RES: return 0;
        default: return 1;
    }
}

// fused: run with dst aliased, `in` receives the input values as the kernel sees them
// unfused: run with disjoint memory on those same values
static std::vector<float> run_alias(alias_case c, int64_t E, int64_t T, int nth, bool fused, std::vector<std::vector<float>> & in) {
    ggml_cpu_set_hc_fuse(fused ? 1 : 0);

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph(ctx);

    std::vector<std::vector<float>> mem;
    mem.reserve(64);
    const size_t guard = (size_t) (H * E * T) + 64; // room for dst to start before or end after an input
    auto place = [&](ggml_tensor * t) {
        mem.emplace_back((size_t) ggml_nelements(t) + 2 * guard, 0.0f);
        t->data = mem.back().data() + guard;
        return t;
    };

    ggml_tensor * dummy = place(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, H, 1));
    ggml_tensor * dmean = ggml_mean_d1(ctx, dummy);
    ggml_build_forward_expand(gf, dmean);

    const bool mix = c <= MIX_XN_OFF16;
    std::vector<ggml_tensor *> leafs;
    ggml_tensor * out;
    if (mix) {
        ggml_tensor * xn = place(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H * E, T));
        ggml_tensor * u  = place(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H * E, T));
        leafs = { xn, u };
        ggml_tensor * gated = ggml_mul(ctx, xn, ggml_sigmoid(ctx, u));
        out = ggml_mean_d1(ctx, ggml_reshape_3d(ctx, gated, E, H, T));
    } else {
        ggml_tensor * res = place(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, H, T));
        ggml_tensor * bo  = place(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T));
        ggml_tensor * inj = place(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T));
        leafs = { res, bo, inj };
        ggml_tensor * w = ggml_sigmoid(ctx, ggml_scale(ctx, inj, 0.25f));
        w = ggml_reshape_3d(ctx, ggml_scale(ctx, w, 2.0f), 1, H, T);
        ggml_tensor * b = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, bo, E, 1, T), E, H, T, 1);
        out = ggml_add(ctx, res, ggml_mul(ctx, b, w));
    }
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (t->view_src) {
            t->data = (char *) t->view_src->data + t->view_offs;
        } else {
            place(t);
        }
    }

    if (fused) {
        auto f = [](ggml_tensor * t) { return (float *) t->data; };
        switch (c) {
            case MIX_XN_S0:      out->data = f(leafs[0]);          break;
            case MIX_XN_S3:      out->data = f(leafs[0]) + 3 * E;  break;
            case MIX_U_S1:       out->data = f(leafs[1]) + E;      break;
            case MIX_XN_OFF16:   out->data = f(leafs[0]) + 16;     break;
            case COMB_RES:       out->data = f(leafs[0]);          break;
            case COMB_BO_S0:     out->data = f(leafs[1]);          break;
            case COMB_BO_S2:     out->data = f(leafs[1]) - 2 * E;  break;
            case COMB_BO_OFF16:  out->data = f(leafs[1]) - 16;     break;
            case COMB_INJ:       out->data = f(leafs[2]) - E - 8;  break;
            case COMB_INJ_BO_S1: out->data = f(leafs[1]) - E; leafs[2]->data = f(leafs[1]) + 2 * E + 5; break;
            default: break;
        }
    }

    std::mt19937 rng(4321);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    for (size_t l = 0; l < leafs.size(); ++l) {
        float * d = (float *) leafs[l]->data;
        for (int64_t i = 0; i < ggml_nelements(leafs[l]); ++i) {
            d[i] = fused ? nd(rng) : in[l][i];
        }
    }
    for (int64_t i = 0; i < ggml_nelements(dummy); ++i) ((float *) dummy->data)[i] = 1.0f;
    if (fused) {
        in.clear();
        for (ggml_tensor * t : leafs) {
            in.emplace_back((float *) t->data, (float *) t->data + ggml_nelements(t));
        }
    }

    std::vector<uint8_t> work(1);
    ggml_cplan plan = ggml_graph_plan(gf, nth, nullptr);
    work.resize(plan.work_size + 1);
    plan.work_data = work.data();
    if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: compute\n");
        exit(2);
    }
    std::vector<float> r((float *) out->data, (float *) out->data + ggml_nelements(out));
    ggml_free(ctx);
    return r;
}

static float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float err = a.size() == b.size() ? 0.0f : INFINITY;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const float e = fabsf(a[i] - b[i]);
        err = std::isnan(e) ? INFINITY : std::max(err, e);
    }
    return err;
}

// merged SCALE [260,T] -> VIEW [256,T] -> SILU: bit compare of SILU and of all SCALE rows against unfused.
// early_reader puts a reader of the SCALE output before the SILU, which must keep the SCALE in the graph.
static std::vector<float> run_merged(int64_t T, int nth, bool fused, bool early_reader, bool alloc_all_out, long long & hits, int & skipped) {
    const int64_t V = 256, E = V + H;
    ggml_cpu_set_hc_fuse(fused ? 1 : 0);

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_context * ctx  = ggml_init(ip);
    ggml_cgraph  * gf   = ggml_new_graph(ctx);

    ggml_tensor * dummy = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, 16, H, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, T);
    ggml_tensor * dmean = ggml_mean_d1(ctx, dummy);
    ggml_set_output(dmean);
    ggml_build_forward_expand(gf, dmean);

    // DUP gives the SCALE an allocator-managed input, so in-place reuse can happen
    ggml_tensor * li  = ggml_scale(ctx, ggml_dup(ctx, x), 0.25f);
    ggml_tensor * inj = ggml_view_2d(ctx, li, H, T, li->nb[1], ggml_row_size(li->type, V));
    ggml_tensor * early = nullptr;
    if (early_reader) {
        early = ggml_sigmoid(ctx, ggml_cont(ctx, inj));
        ggml_set_output(early);
        ggml_build_forward_expand(gf, early);
    }
    ggml_tensor * silu = ggml_silu(ctx, ggml_view_2d(ctx, li, V, T, li->nb[1], 0));
    ggml_set_output(silu);
    ggml_build_forward_expand(gf, silu);
    ggml_tensor * late = ggml_cont(ctx, inj);
    ggml_set_output(late);
    ggml_build_forward_expand(gf, late);
    if (alloc_all_out) {
        ggml_set_output(li);
    }

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!wbuf || !ggml_gallocr_alloc_graph(galloc, gf)) {
        fprintf(stderr, "FAIL: alloc\n");
        exit(2);
    }
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (ggml_tensor * t : { dummy, x }) {
        std::vector<float> v((size_t) ggml_nelements(t));
        for (auto & f : v) f = nd(rng);
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }

    const long long h0 = ggml_cpu_hc_fuse_count();
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: compute\n");
        exit(2);
    }
    hits = ggml_cpu_hc_fuse_count() - h0;
    skipped = fused ? ggml_cpu_hc_fuse_last_skip_count() : 0;

    std::vector<float> r;
    std::vector<ggml_tensor *> outs = { silu, late };
    if (early) outs.push_back(early);
    if (alloc_all_out) outs.push_back(li);
    for (ggml_tensor * t : outs) {
        const size_t off = r.size();
        r.resize(off + (size_t) ggml_nelements(t));
        ggml_backend_tensor_get(t, r.data() + off, 0, ggml_nbytes(t));
    }

    ggml_gallocr_free(galloc);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ggml_free(wctx);
    ggml_backend_free(be);
    return r;
}

static int test_merged(void) {
    int fails = 0, cases = 0;
    long long diff_words = 0;
    float worst = 0.0f;
    for (int64_t T : { 1, 3, 4, 16, 512 }) {
        for (int nth : { 1, 8, 48 }) {
            for (int variant = 0; variant < 4; ++variant) { // 0 plain, 1 SCALE is output, 2 early reader, 3 env off
                for (int it = 0; it < 4; ++it) {
                    long long hits = 0;
                    int skipped = 0;
                    ggml_cpu_set_hc_fuse_merged_scale_silu(1);
                    const auto ref = run_merged(T, nth, false, variant == 2, variant == 1, hits, skipped);
                    ggml_cpu_set_hc_fuse_merged_scale_silu(variant != 3);
                    const auto got = run_merged(T, nth, true, variant == 2, variant == 1, hits, skipped);
                    const int want_skip = variant < 2 ? 1 : 0;
                    long long d = ref.size() != got.size();
                    for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
                        d += memcmp(&ref[i], &got[i], sizeof(float)) != 0;
                    }
                    worst = std::max(worst, max_diff(ref, got));
                    diff_words += d;
                    cases++;
                    if (d != 0 || hits != 1 || skipped != want_skip) {
                        printf("FAIL merged T=%d nth=%d variant=%d hits=%lld skipped=%d differing=%lld\n",
                               (int) T, nth, variant, hits, skipped, d);
                        fails++;
                    }
                }
            }
        }
    }
    ggml_cpu_set_hc_fuse_merged_scale_silu(1);
    printf("MERGED_SCALE_SILU cases=%d differing_words=%lld max_diff=%.3e fails=%d\n", cases, diff_words, worst, fails);
    return fails;
}

int main() {
    int   fails     = test_merged();
    float worst_all = 0.0f;
    for (bool merged : { false, true }) {
        for (pattern pat : { FULL, COMBINE, MIX_TAIL, RMS_GAMMA, SCALE_SILU }) {
            long long hmin = 1000, hmax = 0;
            float worst = 0.0f;
            for (int64_t E : { 2048, 2560 }) {
                for (int64_t T : { 1, 2, 4, 8 }) {
                    for (int nth : { 1, 8, 48 }) {
                        const result ref = run(pat, merged, E, T, nth, false);
                        const long long u0 = ggml_cpu_hc_fuse_unsafe_count();
                        const long long b0 = ggml_cpu_hc_fuse_barrier_count();
                        const result got = run(pat, merged, E, T, nth, true);
                        const long long unsafe   = ggml_cpu_hc_fuse_unsafe_count() - u0;
                        const long long barriers = ggml_cpu_hc_fuse_barrier_count() - b0;
                        const float err = max_diff(ref.out, got.out);
                        if (unsafe != 0 || (pat == RMS_GAMMA && barriers != 0)) {
                            printf("FAIL %s %s E=%d T=%d nth=%d unsafe_dropped=%lld barriers=%lld\n", merged ? "new" : "old",
                                   pattern_name[pat], (int) E, (int) T, nth, unsafe, barriers);
                            fails++;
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
    for (int ci = 0; ci < N_ALIAS; ++ci) {
        const alias_case c = (alias_case) ci;
        float worst = 0.0f;
        long long unsafe_all = 0;
        long long bar[2] = { 0, 0 };
        for (int64_t E : { 2048, 2560 }) {
            for (int64_t T : { 1, 2 }) {
                for (int nth : { 1, 8, 48 }) {
                    for (int it = 0; it < 4; ++it) { // repeat: ordering bugs are timing dependent
                        std::vector<std::vector<float>> in;
                        const long long h0 = ggml_cpu_hc_fuse_count();
                        const long long u0 = ggml_cpu_hc_fuse_unsafe_count();
                        const long long b0 = ggml_cpu_hc_fuse_barrier_count();
                        const std::vector<float> got = run_alias(c, E, T, nth, true, in);
                        const long long hits     = ggml_cpu_hc_fuse_count() - h0;
                        const long long unsafe   = ggml_cpu_hc_fuse_unsafe_count() - u0;
                        const long long barriers = ggml_cpu_hc_fuse_barrier_count() - b0;
                        const float err = max_diff(run_alias(c, E, T, nth, false, in), got);
                        worst = std::max(worst, err);
                        unsafe_all += unsafe;
                        bar[T - 1] = barriers;
                        if (hits != 1 || unsafe != 0 || barriers != alias_barriers(c, T) || !(err < 1e-5f)) {
                            printf("FAIL %s E=%d T=%d nth=%d hits=%lld unsafe=%lld barriers=%lld err=%.3e\n",
                                   alias_name[c], (int) E, (int) T, nth, hits, unsafe, barriers, err);
                            fails++;
                        }
                    }
                }
            }
        }
        printf("%-28s barriers T1=%lld T2=%lld unsafe_dropped=%lld max_err=%.3e\n", alias_name[c], bar[0], bar[1], unsafe_all, worst);
        worst_all = std::max(worst_all, worst);
    }

    // RMS_GAMMA: whole rows without barrier below 8192, K-split with one barrier from there on
    for (int64_t E : { 2048, 2560, 8192 }) {
        for (int nth : { 1, 8, 48 }) {
            const result ref = run(RMS_GAMMA, true, E, 1, nth, false);
            const long long u0 = ggml_cpu_hc_fuse_unsafe_count();
            const long long b0 = ggml_cpu_hc_fuse_barrier_count();
            const result got = run(RMS_GAMMA, true, E, 1, nth, true);
            const long long unsafe   = ggml_cpu_hc_fuse_unsafe_count() - u0;
            const long long barriers = ggml_cpu_hc_fuse_barrier_count() - b0;
            const float err = max_diff(ref.out, got.out);
            // the K-split path is AVX-512 only
            const bool want_split = ggml_cpu_has_avx512() && E >= 8192 && nth > H;
            printf("RMS_GAMMA E=%d nth=%-2d barriers=%lld unsafe_dropped=%lld max_err=%.3e\n", (int) E, nth, barriers, unsafe, err);
            worst_all = std::max(worst_all, err);
            if (got.hits != 1 || unsafe != 0 || barriers != (want_split ? 1 : 0) || !(err < 1e-5f)) {
                printf("FAIL RMS_GAMMA E=%d nth=%d\n", (int) E, nth);
                fails++;
            }
        }
    }
    printf("%s max_err=%.3e fails=%d\n", fails == 0 ? "ALL OK" : "FAIL", worst_all, fails);
    return fails == 0 ? 0 : 1;
}
