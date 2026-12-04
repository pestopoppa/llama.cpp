// DS41-B3.1: the Engram gate sign must be +1 at dot == +0.0 (torch.copysign semantics),
// and bit-identical to the old ggml_sgn formulation everywhere dot != 0.
// Builds exactly the gate expression of src/models/deepseek41.cpp (keep in sync).
//
// Part A: the gate expression on hand-picked dots (+0.0, -0.0, +-denormal, +-FLT_EPSILON, the 1e-6
//         clamp edge, NaN, +-inf, ordinary values), against the torch reference, the old ggml_sgn
//         graph and the fused OPT-56 finish (ds41_engram_gate_finish), which must agree bit for bit.
// Part B: the whole build_engram gate+write chain (rms_norm, mul, sum_rows, scale, gate, mask,
//         repeat, add) with zero-key rows, n_embd = 200 (AVX-512 main loop + masked tail), against
//         the fused GGML_OP_CUSTOM node bit for bit, with the zero-key gate equal to the reference.
#include "ggml.h"
#include "ggml-cpu.h"

#include "../src/models/deepseek41-engram-gate.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char * what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        printf("FAIL: %s\n", what);
    }
}

static bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

static float ref_gate(float dot) { // inference/model.py: sigmoid(copysign(sqrt(clamp_min(|dot|,1e-6)), dot))
    if (std::isnan(dot)) {
        return dot; // torch.clamp_min / copysign / sigmoid all propagate NaN
    }
    float m = std::sqrt(std::fmax(std::fabs(dot), 1e-6f));
    return 1.0f / (1.0f + std::exp(-std::copysign(m, dot)));
}

// the exact build_engram gate expression (deepseek41.cpp); fixed == false is the pre-B3.1 ggml_sgn form
static ggml_tensor * gate_expr(ggml_context * ctx, ggml_tensor * dot, bool fixed) {
    ggml_tensor * mag = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, dot), 1e-6f, INFINITY));
    ggml_tensor * sgn = fixed ? ggml_scale_bias(ctx, ggml_step(ctx, ggml_neg(ctx, dot)), -2.0f, 1.0f)
                              : ggml_sgn(ctx, dot);
    return ggml_sigmoid(ctx, ggml_mul(ctx, mag, sgn));
}

static void part_a() {
    const float nan = std::nanf("");
    const float vals[] = {
        +0.0f, -0.0f,
        FLT_TRUE_MIN, -FLT_TRUE_MIN, FLT_MIN, -FLT_MIN, FLT_EPSILON, -FLT_EPSILON,
        1e-9f, -1e-9f, 1e-6f, -1e-6f, std::nextafter(1e-6f, 1.0f), -std::nextafter(1e-6f, 1.0f),
        3e-4f, -3e-4f, 0.5f, -0.5f, 7.25f, -7.25f, 1e3f, -1e3f,
        INFINITY, -INFINITY, nan,
        +0.0f, -0.0f, nan,
    };
    const int n = sizeof(vals) / sizeof(vals[0]);

    for (int nth : { 1, 2 }) {
        // n_vals copies -> > 16 lanes, so the AVX-512 clamp/unary main loops are exercised too
        const int reps = 3;
        ggml_init_params ip = { 16u * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * dot = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n * reps);
        for (int r = 0; r < reps; ++r) {
            memcpy((float *) dot->data + r * n, vals, sizeof(vals));
        }
        ggml_tensor * g_new = gate_expr(ctx, dot, true);
        ggml_tensor * g_old = gate_expr(ctx, dot, false);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, g_new);
        ggml_build_forward_expand(gf, g_old);
        ggml_graph_compute_with_ctx(ctx, gf, nth);

        for (int r = 0; r < reps; ++r) {
            for (int i = 0; i < n; ++i) {
                const float d = vals[i];
                const float a = ((float *) g_new->data)[r * n + i];
                const float b = ((float *) g_old->data)[r * n + i];
                const float f = ds41_engram_gate_finish((double) d, 1.0f, 1.0f); // fused OPT-56 finish
                const float rf = ref_gate(d);
                char what[160];
                snprintf(what, sizeof(what), "nth=%d rep=%d dot=%a new=%a old=%a fused=%a ref=%a", nth, r, d, a, b, f, rf);
                if (r == 0 && nth == 1) {
                    printf("dot=% .9e (%a) new=%.9g old=%.9g fused=%.9g ref=%.9g\n", d, d, a, b, f, rf);
                }
                check(same_bits(a, f), what); // fused finish == graph, bit for bit, at every dot
                if (std::isnan(d)) {
                    // pinned: clamp maps NaN to +inf -> gate 1 (torch would propagate NaN)
                    check(a == 1.0f, what);
                } else if (d == 0.0f) {
                    // +0.0 AND -0.0: sign +1 -> sigmoid(+1e-3), exactly the reference at +0.0
                    // (-0.0 is unreachable at this node, see part B; torch would give sigmoid(-1e-3))
                    check(same_bits(a, ref_gate(+0.0f)), what);
                    check(std::fabs(a - 0.5f) > 2e-4f && a > 0.5f && b == 0.5f, what); // old form was sigmoid(0)
                } else {
                    check(same_bits(a, b), what);                    // bit-identical to ggml_sgn elsewhere
                    check(std::fabs(a - rf) <= 1e-6f, what);         // and the reference
                    check((d > 0.0f) == (a > 0.5f), what);           // sign is right even at denormals
                }
            }
        }
        ggml_free(ctx);
    }
}

// Part B: full gate+write chain vs fused node with zero-key rows.
static void part_b() {
    const int64_t ne = 200, hc = 4, nt = 3;
    const float eps = 1e-6f;
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);

    for (int nth : { 1, 3 }) {
        ggml_init_params ip = { 64u * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * h    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne, hc, nt);
        ggml_tensor * kv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne * (hc + 1), nt);
        ggml_tensor * qw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne, hc);
        ggml_tensor * kw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne, hc);
        ggml_tensor * mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, nt);
        for (ggml_tensor * t : { h, kv, qw, kw }) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                ((float *) t->data)[i] = U(rng);
            }
        }
        // zero-key rows: (s=1,t=0) all +0.0, (s=2,t=1) all -0.0, (s=0,t=2) all +0.0;
        // negative weights so products are -0.0 and the -0.0 sum case is really exercised
        auto zero_key = [&](int64_t s, int64_t t, float z) {
            float * k = (float *) ((char *) kv->data + t * kv->nb[1]) + s * ne;
            for (int64_t i = 0; i < ne; ++i) k[i] = z;
        };
        zero_key(1, 0, +0.0f);
        zero_key(2, 1, -0.0f);
        zero_key(0, 2, +0.0f);
        for (int64_t i = 0; i < ne; ++i) ((float *) qw->data)[2 * ne + i] = -std::fabs(((float *) qw->data)[2 * ne + i]);
        ((float *) mask->data)[0] = 1.0f;
        ((float *) mask->data)[1] = 1.0f;
        ((float *) mask->data)[2] = 1.0f;

        // baseline chain, as build_engram
        ggml_tensor * key = ggml_view_3d(ctx, kv, ne, hc, nt, ne * sizeof(float), kv->nb[1], 0);
        ggml_tensor * val = ggml_view_2d(ctx, kv, ne, nt, kv->nb[1], hc * ne * sizeof(float));
        key = ggml_cont(ctx, key);
        val = ggml_cont(ctx, val);
        ggml_tensor * hn  = ggml_rms_norm(ctx, h, eps);
        ggml_tensor * kn  = ggml_rms_norm(ctx, key, eps);
        ggml_tensor * w   = ggml_mul(ctx, qw, kw);
        ggml_tensor * dot = ggml_sum_rows(ctx, ggml_mul(ctx, ggml_mul(ctx, hn, kn), w));
        dot = ggml_scale(ctx, dot, 1.0f / sqrtf((float) ne));
        ggml_tensor * gate = ggml_mul(ctx, gate_expr(ctx, dot, true), mask);
        ggml_tensor * v   = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, val, ne, 1, nt), ne, hc, nt, 1);
        ggml_tensor * out = ggml_add(ctx, h, ggml_mul(ctx, v, gate));

        ggml_tensor * fused = ds41_engram_gate_fused_build(ctx, h, kv, qw, kw, mask, eps);
        check(fused != nullptr, "fused node builds");
        if (!fused) {
            ggml_free(ctx);
            return;
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_build_forward_expand(gf, fused);
        ggml_graph_compute_with_ctx(ctx, gf, nth);

        const float g_ref0 = ref_gate(+0.0f);
        for (auto st : { std::pair<int64_t,int64_t>{1, 0}, {2, 1}, {0, 2} }) {
            const float d = ((float *) dot->data)[st.first + st.second * hc];
            const float g = ((float *) gate->data)[st.first + st.second * hc];
            char what[160];
            snprintf(what, sizeof(what), "nth=%d zero-key s=%lld t=%lld dot=%a gate=%a ref=%a", nth,
                    (long long) st.first, (long long) st.second, d, g, g_ref0);
            printf("%s\n", what);
            check(d == 0.0f && !std::signbit(d), what); // zero-key row arrives as +0.0, never -0.0
            check(same_bits(g, g_ref0), what);          // gate == reference sigmoid(+1e-3)
        }
        const float * a = (const float *) out->data;
        const float * b = (const float *) fused->data;
        int64_t ndiff = 0;
        for (int64_t i = 0; i < ggml_nelements(out); ++i) {
            ndiff += !same_bits(a[i], b[i]);
        }
        char what[96];
        snprintf(what, sizeof(what), "nth=%d fused vs graph out: %lld/%lld differing bits", nth,
                (long long) ndiff, (long long) ggml_nelements(out));
        printf("%s\n", what);
        check(ndiff == 0, what);
        ggml_free(ctx);
    }
}

int main() {
    part_a();
    part_b();
    printf("RESULT test-dsv41-engram-gate pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
