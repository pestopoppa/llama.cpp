// QWEN4-HC-OVERLAP-AND-ALLOC-GUARD-1
//
// (a) ggml_gallocr must never let a node write over bytes of an HC stream value that is still going to be read.
// (b) all-NaN router rows must still yield in-range, distinct expert ids from TOP_K / ARGSORT / topk_moe.
//
// Port ordering (QWEN4-HC-OVERLAP-AND-ALLOC-GUARD-1 rebase hygiene guard):
// Upstream PR #34030 ("ggml-alloc: reuse view parents in place") is a hard prerequisite BEFORE syncing
// upstream PR #33721 ("models: avoid using explicit inplace ops") — #33721 removes explicit _inplace calls
// relying on #34030's automatic view-parent reuse to avoid VRAM/alloc regressions. Apply #34030 BEFORE #33721,
// then re-run this test to verify zero HC row-write alias corruption across 1965..8192-tok ubatch cuts.
// The tree this test was written against (db4588bf2) has neither commit.
//
// Runs on the CPU backend, and on every visible GPU device.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

static int n_pass = 0;
static int n_fail = 0;
static int n_skip = 0;

static void check(bool ok, const std::string & what) {
    ok ? n_pass++ : n_fail++;
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
}

static bool is_view_op(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

// the tensor that produced the value a view reads (src chain, so that views of in-place results resolve correctly)
static const ggml_tensor * producer(const ggml_tensor * t) {
    while (is_view_op(t)) {
        t = t->src[0];
    }
    return t;
}

// number of node writes that clobber a value which is still live, or partially overlap one of their own inputs
static int count_alias_violations(ggml_cgraph * gf) {
    struct value { const ggml_tensor * t; int born; int last; };
    std::vector<value> vals;

    auto find = [&](const ggml_tensor * t) -> int {
        for (size_t i = 0; i < vals.size(); ++i) {
            if (vals[i].t == t) {
                return (int) i;
            }
        }
        vals.push_back({ t, -1, -1 });
        return (int) vals.size() - 1;
    };

    const int n = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n; ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s]) {
                const int v = find(producer(node->src[s]));
                if (!is_view_op(node)) {
                    vals[v].last = i;
                }
            }
        }
        const int v = find(producer(node));
        if (!is_view_op(node)) {
            vals[v].born = i;
        }
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            vals[v].last = n;
        }
    }

    int bad = 0;
    for (const auto & w : vals) {
        if (w.born < 0) {
            continue; // leaf
        }
        const char * wb = (const char *) w.t->data;
        const char * we = wb + ggml_nbytes(w.t);
        for (const auto & p : vals) {
            if (p.t == w.t || p.born >= w.born) {
                continue;
            }
            const char * pb = (const char *) p.t->data;
            const char * pe = pb + ggml_nbytes(p.t);
            if (wb >= pe || pb >= we) {
                continue;
            }
            const bool live    = p.last > w.born;
            const bool partial = p.last == w.born && (pb != wb || !(ggml_are_same_shape(p.t, w.t) && ggml_are_same_stride(p.t, w.t)));
            if (live || partial) {
                bad++;
            }
        }
    }
    return bad;
}

static void fill(ggml_tensor * t, uint32_t seed, float scale) {
    std::vector<float> v(ggml_nelements(t));
    for (auto & x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = scale * ((float) (seed >> 8) / (float) (1u << 24) - 0.5f);
    }
    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
}

static std::vector<float> get_f32(const ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

struct hc_graph {
    ggml_context_ptr ctx;
    ggml_cgraph * gf;
    std::vector<ggml_tensor *> inputs;
    std::vector<ggml_tensor *> outputs;
};

// mirrors qwen4exp build_hc_mix / block / build_hc_combine, with per-stream views held live across the combine
static hc_graph build_hc(int64_t nt) {
    const int64_t E = 64, hc = 4, lr = 16, n_layer = 3;

    hc_graph g;
    g.ctx.reset(ggml_init({ ggml_tensor_overhead()*1024 + ggml_graph_overhead(), nullptr, true }));
    ggml_context * ctx = g.ctx.get();
    g.gf = ggml_new_graph(ctx);

    auto input = [&](ggml_tensor * t) {
        ggml_set_input(t);
        g.inputs.push_back(t);
        return t;
    };
    auto output = [&](ggml_tensor * t) {
        ggml_set_output(t);
        g.outputs.push_back(t);
        ggml_build_forward_expand(g.gf, t);
    };

    ggml_tensor * x0  = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, nt));
    ggml_tensor * res = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x0, E, 1, nt), E, hc, nt, 1);

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * gamma = input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, hc, 1));
        ggml_tensor * down  = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E*hc, lr));
        ggml_tensor * up    = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, lr, E*hc));
        ggml_tensor * inj_w = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E*hc, hc));
        ggml_tensor * blk_w = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, E));

        // a stream view of the incoming residual, read again only after the combine
        ggml_tensor * s_last = ggml_view_3d(ctx, res, E, 1, nt, res->nb[1], res->nb[2], (hc - 1)*res->nb[1]);

        ggml_tensor * xn = ggml_rms_norm(ctx, res, 1e-6f);
        xn = ggml_reshape_2d(ctx, ggml_mul(ctx, xn, gamma), E*hc, nt);

        ggml_tensor * lo     = ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, down, xn), 1.0f/hc));
        ggml_tensor * inject = ggml_mul_mat(ctx, inj_w, xn);
        ggml_tensor * gate   = ggml_sigmoid(ctx, ggml_mul_mat(ctx, up, lo));
        ggml_tensor * mixed  = ggml_mean_d1(ctx, ggml_reshape_3d(ctx, ggml_mul(ctx, xn, gate), E, hc, nt));
        mixed = ggml_reshape_2d(ctx, mixed, E, nt);

        ggml_tensor * block = ggml_mul_mat(ctx, blk_w, mixed);

        ggml_tensor * w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 1.0f/hc)), 2.0f);
        w = ggml_reshape_3d(ctx, w, 1, hc, nt);
        ggml_tensor * b = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, block, E, 1, nt), E, hc, nt, 1);
        res = ggml_add(ctx, res, ggml_mul(ctx, b, w));

        // post-combine: an op on a reshaped parent (the #34030 pattern) plus the late read of the old stream
        ggml_tensor * post = ggml_scale(ctx, ggml_reshape_2d(ctx, res, E*hc, nt), 0.5f);
        post = ggml_reshape_3d(ctx, post, E, hc, nt);
        res  = ggml_add(ctx, post, ggml_repeat(ctx, ggml_cont(ctx, s_last), post));
    }

    ggml_tensor * acc = ggml_cont(ctx, ggml_view_3d(ctx, res, E, 1, nt, res->nb[1], res->nb[2], 0));
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_cont(ctx, ggml_view_3d(ctx, res, E, 1, nt, res->nb[1], res->nb[2], s*res->nb[1])));
    }
    output(ggml_scale(ctx, acc, 1.0f/hc));
    return g;
}

static void test_hc(ggml_backend_t backend) {
    for (int64_t nt : { 1965, 2048, 2222, 4096, 8192 }) {
        const std::string tag = "hc nt=" + std::to_string(nt);

        auto set_inputs = [](hc_graph & g) {
            for (size_t i = 0; i < g.inputs.size(); ++i) {
                fill(g.inputs[i], (uint32_t) i + 1, i == 0 ? 1.0f : 0.25f);
            }
        };

        // reference: every tensor gets its own storage
        hc_graph ref = build_hc(nt);
        ggml_backend_buffer_ptr ref_buf(ggml_backend_alloc_ctx_tensors(ref.ctx.get(), backend));
        set_inputs(ref);
        const bool ref_ok = ref_buf && ggml_backend_graph_compute(backend, ref.gf) == GGML_STATUS_SUCCESS;

        hc_graph g = build_hc(nt);
        ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
        if (!ref_ok || !ggml_gallocr_alloc_graph(galloc.get(), g.gf)) {
            check(false, tag + " allocation / reference compute");
            continue;
        }
        const int bad = count_alias_violations(g.gf);
        check(bad == 0, tag + " live-range alias violations=" + std::to_string(bad));

        set_inputs(g);
        bool same = ggml_backend_graph_compute(backend, g.gf) == GGML_STATUS_SUCCESS;
        const auto a = get_f32(ref.outputs[0]);
        const auto b = get_f32(g.outputs[0]);
        for (size_t i = 0; same && i < a.size(); ++i) {
            same = std::isfinite(a[i]) && std::fabs(a[i] - b[i]) <= 1e-4f*(1.0f + std::fabs(a[i]));
        }
        check(same, tag + " gallocr output matches no-reuse reference");
    }
}

// the checker has to see a real clobber, otherwise a zero count above means nothing
static void test_checker_control(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true }));
    ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 64);
    ggml_set_input(x);
    ggml_tensor * a = ggml_scale(ctx.get(), x, 2.0f);
    ggml_tensor * b = ggml_scale_inplace(ctx.get(), a, 3.0f);
    ggml_tensor * c = ggml_add(ctx.get(), a, b); // reads `a` after it was overwritten
    ggml_set_output(c);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, c);
    ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    check(ggml_gallocr_alloc_graph(galloc.get(), gf) && count_alias_violations(gf) > 0, "negative control: clobber detected");
}

enum route_kind { ROUTE_ARGSORT, ROUTE_TOP_K, ROUTE_MOE };

static void test_nan(ggml_backend_t backend, route_kind kind, int E, int K, int T) {
    const char * names[] = { "argsort_top_k", "top_k", "topk_moe" };
    const std::string tag = std::string(names[kind]) + " E=" + std::to_string(E) + " K=" + std::to_string(K) + " T=" + std::to_string(T);

    ggml_context_ptr ctx_ptr(ggml_init({ ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true }));
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    ggml_set_input(logits);
    ggml_cgraph * gf = ggml_new_graph(ctx);

    ggml_tensor * ids = nullptr;
    ggml_tensor * weights = nullptr;
    if (kind == ROUTE_ARGSORT) {
        ids = ggml_argsort_top_k(ctx, logits, K);
    } else if (kind == ROUTE_TOP_K) {
        ids = ggml_top_k(ctx, logits, K);
    } else {
        // the llama-graph softmax router with weight normalisation (the pattern the GPU backends fuse)
        ggml_tensor * probs = ggml_soft_max(ctx, logits);
        ids     = ggml_argsort_top_k(ctx, probs, K);
        weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, T), ids);
        weights = ggml_reshape_2d(ctx, weights, K, T);
        ggml_tensor * sum = ggml_clamp(ctx, ggml_sum_rows(ctx, weights), 6.103515625e-5f, INFINITY);
        weights = ggml_reshape_3d(ctx, ggml_div(ctx, weights, sum), 1, K, T);
        ggml_set_output(weights);
    }
    ggml_set_output(ids);
    ggml_build_forward_expand(gf, ids);
    if (weights) {
        ggml_build_forward_expand(gf, weights);
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (!is_view_op(node) && !ggml_backend_dev_supports_op(dev, node)) {
            printf("  [SKIP] %s: %s unsupported\n", tag.c_str(), ggml_op_desc(node));
            n_skip++;
            return;
        }
    }

    ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!ggml_gallocr_alloc_graph(galloc.get(), gf)) {
        check(false, tag + " allocation");
        return;
    }

    // pass 0: every row NaN; pass 1: NaN rows interleaved with finite rows whose top-k is known
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<float> in((size_t) E*T, NAN);
        for (int t = 1; pass == 1 && t < T; t += 2) {
            for (int e = 0; e < E; ++e) {
                in[(size_t) t*E + e] = 0.01f*(float) ((e*37 + t) % E); // distinct within a row (37 is coprime to E)
            }
        }
        ggml_backend_tensor_set(logits, in.data(), 0, ggml_nbytes(logits));

        bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        std::vector<int32_t> out((size_t) K*T, -1);
        // argsort_top_k is a view into the full argsort: read row by row
        for (int t = 0; ok && t < T; ++t) {
            ggml_backend_tensor_get(ids, out.data() + (size_t) t*K, t*ids->nb[1], K*sizeof(int32_t));
        }
        const std::vector<float> w = weights ? get_f32(weights) : std::vector<float>();

        for (int t = 0; ok && t < T; ++t) {
            std::set<int32_t> uniq(out.begin() + (size_t) t*K, out.begin() + (size_t) (t + 1)*K);
            ok = (int) uniq.size() == K && *uniq.begin() >= 0 && *uniq.rbegin() < E;
            if (ok && pass == 1 && t % 2 == 1) {
                float sum = 0.0f;
                for (int32_t id : uniq) {
                    ok = ok && (id*37 + t) % E >= E - K;
                }
                for (int k = 0; weights && k < K; ++k) {
                    sum += w[(size_t) t*K + k];
                }
                ok = ok && (!weights || std::fabs(sum - 1.0f) < 1e-4f);
            }
        }
        check(ok, tag + (pass == 0 ? " all-NaN rows" : " NaN + finite rows"));
    }
}

int main() {
    ggml_backend_load_all();

    bool have_cpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_CPU && type != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        printf("== %s ==\n", ggml_backend_dev_name(dev));
        if (!backend) {
            check(false, "backend init");
            continue;
        }
        have_cpu = have_cpu || type == GGML_BACKEND_DEVICE_TYPE_CPU;

        test_checker_control(backend.get());
        test_hc(backend.get());
        for (route_kind kind : { ROUTE_ARGSORT, ROUTE_TOP_K, ROUTE_MOE }) {
            for (int E : { 32, 64, 128, 256, 512 }) {
                for (int K : { 4, 8 }) {
                    for (int T : { 2, 64 }) {
                        test_nan(backend.get(), kind, E, K, T);
                    }
                }
            }
        }
    }
    check(have_cpu, "CPU backend present");

    printf("pass=%d fail=%d skip=%d\n", n_pass, n_fail, n_skip);
    return n_fail == 0 ? 0 : 1;
}
