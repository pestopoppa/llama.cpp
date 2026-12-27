// GGML_CPU_FA_ROW_PREFETCH / head-major KV bit-exactness test (real ggml_flash_attn_ext on CPU).
// Parent mode (no args) re-executes itself per variant (env knobs are cached in statics) and compares dumps.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

struct fa_case { ggml_type t; int D, kvh, gqa, nq, nkv; };

static std::vector<fa_case> make_cases() {
    std::vector<fa_case> v;
    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16 })
    for (int D : { 64, 128, 256 }) for (int kvh : { 2, 4 }) for (int gqa : { 1, 4, 6 })
    for (int nq : { 1, 4, 5 }) for (int nkv : { 64, 256, 1024, 77, 300 })
        v.push_back({ t, D, kvh, gqa, nq, nkv });
    return v;
}

static uint32_t rng_state = 12345;
static float frand() { rng_state = rng_state * 1664525u + 1013904223u; return ((rng_state >> 8) & 0xFFFF) / 32768.0f - 1.0f; }

// fill K/V tensor (logical ne = D, nkv, kvh) from float data [h][t][d], honouring its strides
static void fill_kv(ggml_tensor * x, const std::vector<float> & src, int D, int nkv, int kvh) {
    const ggml_type_traits * tt = ggml_get_type_traits(x->type);
    std::vector<float> tmp(D);
    for (int h = 0; h < kvh; ++h) for (int t = 0; t < nkv; ++t) {
        char * dst = (char *) x->data + t * x->nb[1] + h * x->nb[2];
        const float * s = src.data() + ((size_t) h * nkv + t) * D;
        if (x->type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(s, (ggml_fp16_t *) dst, D);
        else tt->from_float_ref(s, dst, D);
    }
}

static ggml_tensor * make_kv(ggml_context * ctx, ggml_type t, int D, int nkv, int kvh, bool headmajor) {
    if (headmajor) return ggml_new_tensor_3d(ctx, t, D, nkv, kvh);                       // [head][token][D]
    ggml_tensor * a = ggml_new_tensor_3d(ctx, t, D, kvh, nkv);                           // [token][head][D]
    return ggml_permute(ctx, a, 0, 2, 1, 3);
}

static int child(const char * out, bool headmajor) {
    FILE * f = fopen(out, "wb");
    if (!f) return 2;
    for (const fa_case & c : make_cases()) {
        const int nh = c.kvh * c.gqa;
        ggml_init_params ip = { 256u*1024*1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        rng_state = 12345 + c.D + 7*c.kvh + 13*c.gqa + 31*c.nq + 101*c.nkv + 3*c.t;
        std::vector<float> kd((size_t) c.kvh*c.nkv*c.D), vd(kd.size()), qd((size_t) c.D*c.nq*nh);
        for (auto & x : kd) x = frand(); for (auto & x : vd) x = frand(); for (auto & x : qd) x = frand();
        ggml_tensor * K = make_kv(ctx, c.t, c.D, c.nkv, c.kvh, headmajor);
        ggml_tensor * V = make_kv(ctx, c.t, c.D, c.nkv, c.kvh, headmajor);
        if (ggml_is_contiguous(K) == headmajor && !headmajor) { /* token-major view is non-contiguous by design */ }
        fill_kv(K, kd, c.D, c.nkv, c.kvh);
        fill_kv(V, vd, c.D, c.nkv, c.kvh);
        ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.D, c.nq, nh, 1);
        memcpy(Q->data, qd.data(), qd.size()*sizeof(float));
        ggml_tensor * M = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.nkv, GGML_PAD(c.nq, 64));
        for (int r = 0; r < (int) M->ne[1]; ++r) for (int j = 0; j < c.nkv; ++j)
            ((ggml_fp16_t *) M->data)[(size_t) r*c.nkv + j] = ggml_fp32_to_fp16((j > c.nkv - c.nq + r) ? -INFINITY : 0.0f);
        ggml_tensor * O = ggml_flash_attn_ext(ctx, Q, K, V, M, 1.0f/sqrtf((float) c.D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(O, GGML_PREC_F32);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, O);
        ggml_graph_compute_with_ctx(ctx, g, 3);
        fwrite(O->data, sizeof(float), ggml_nelements(O), f);
        ggml_free(ctx);
    }
    fclose(f);
    return 0;
}

static std::vector<float> slurp(const std::string & p) {
    std::vector<float> v; FILE * f = fopen(p.c_str(), "rb"); if (!f) return v;
    float x; while (fread(&x, 4, 1, f) == 1) v.push_back(x);
    fclose(f); return v;
}

static bool run(const std::string & self, const std::string & env, const std::string & out, bool hm) {
    std::string cmd = "env GGML_CPU_FA_GQA_GROUP=1 " + env + " '" + self + "' --child " + out + (hm ? " hm" : " tm");
    return system(cmd.c_str()) == 0;
}

int main(int argc, char ** argv) {
    if (argc >= 4 && !strcmp(argv[1], "--child")) return child(argv[2], !strcmp(argv[3], "hm"));
    const std::string self = argv[0], d = "/tmp/fa_pf_hm_" + std::to_string((long) getpid()) + "_";
    struct V { const char * name; const char * env; bool hm; } vs[] = {
        { "base_tm", "GGML_CPU_FA_ROW_PREFETCH=0", false },
        { "pf_tm",   "GGML_CPU_FA_ROW_PREFETCH=1", false },
        { "pf3_tm",  "GGML_CPU_FA_ROW_PREFETCH=1 GGML_CPU_FA_PF_DIST=3", false },
        { "pf_hm",   "GGML_CPU_FA_ROW_PREFETCH=1", true },
        { "base_hm", "GGML_CPU_FA_ROW_PREFETCH=0", true },
    };
    std::vector<std::vector<float>> r;
    for (auto & v : vs) {
        if (!run(self, v.env, d + v.name, v.hm)) { printf("FAIL: child %s\n", v.name); return 1; }
        r.push_back(slurp(d + v.name)); remove((d + v.name).c_str());
        if (r.back().empty()) { printf("FAIL: empty %s\n", v.name); return 1; }
    }
    const auto cases = make_cases();
    int checks = 0, bad = 0;
    auto cmp = [&](int a, int b, const char * what) {
        size_t off = 0;
        for (const fa_case & c : cases) {
            const size_t n = (size_t) c.D * c.kvh * c.gqa * c.nq;
            float md = 0.0f; bool nanmis = false;
            for (size_t i = 0; i < n; ++i) {
                float x = r[a][off+i], y = r[b][off+i];
                if (std::isnan(x) != std::isnan(y)) nanmis = true; else if (!std::isnan(x)) md = fmaxf(md, fabsf(x - y));
            }
            off += n; ++checks;
            if (md != 0.0f || nanmis) { ++bad; printf("MISMATCH %s t=%d D=%d kvh=%d gqa=%d nq=%d nkv=%d maxdiff=%g\n", what, c.t, c.D, c.kvh, c.gqa, c.nq, c.nkv, md); }
        }
    };
    cmp(0, 1, "prefetch1_vs_0_tm"); cmp(0, 2, "prefetch_dist3_vs_0_tm");
    cmp(0, 3, "headmajor_pf_vs_tokenmajor"); cmp(0, 4, "headmajor_nopf_vs_tokenmajor");
    printf("bit-exact checks: %d, mismatches: %d\n", checks, bad);
    return bad ? 1 : 0;
}
