// KVC-GATESIGHT-FUSED-EXTRACT-1: native GateSight scorer parity (vs python ref) + timing.
#include "../src/llama-kv-compress-gatesight.h"
#include "../src/llama-batch.h"
#include "ggml.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const char * H = "/mnt/raid0/llm/tmp/s1_kvc_gdn_v141_harness";

static std::vector<uint16_t> rd16(const std::string & p) {
    std::vector<uint16_t> v; FILE * f = fopen(p.c_str(), "rb"); if (!f) return v;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    v.resize(n / 2); if (fread(v.data(), 2, v.size(), f) != v.size()) v.clear(); fclose(f); return v;
}
static std::vector<float> rdf(const std::string & p) {
    std::vector<float> v; FILE * f = fopen(p.c_str(), "rb"); if (!f) return v;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    v.resize(n / 4); if (fread(v.data(), 4, v.size(), f) != v.size()) v.clear(); fclose(f); return v;
}

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); g_fail++; } } while (0)

// build a ubatch with per-token (seq,pos); storage owned by caller vectors
struct ub_store {
    std::vector<llama_pos> pos; std::vector<int32_t> nsid; std::vector<llama_seq_id> sid; std::vector<llama_seq_id *> sidp;
    llama_ubatch ub{};
    void build(const std::vector<std::pair<int,int>> & toks, bool equal, uint32_t n_seq_tokens) {
        pos.clear(); nsid.clear(); sid.clear(); sidp.clear();
        for (auto & t : toks) { sid.push_back(t.first); pos.push_back(t.second); nsid.push_back(1); }
        for (size_t i = 0; i < toks.size(); i++) sidp.push_back(&sid[i]);
        ub = llama_ubatch{};
        ub.b_equal_seqs = equal; ub.n_tokens = (uint32_t) toks.size(); ub.n_seq_tokens = n_seq_tokens;
        ub.pos = pos.data(); ub.n_seq_id = nsid.data(); ub.seq_id = sidp.data();
    }
};

static std::vector<std::pair<int,int>> mk(int seq, int n, int p0 = 0) {
    std::vector<std::pair<int,int>> v; for (int i = 0; i < n; i++) v.push_back({seq, p0 + i}); return v;
}

static void unit_tests() {
    // parse_min_capture_tokens
    using C = llama_gatesight_capture;
    CHECK(C::parse_min_capture_tokens(nullptr) == 16);
    CHECK(C::parse_min_capture_tokens("") == 16);
    CHECK(C::parse_min_capture_tokens("abc") == 16);
    CHECK(C::parse_min_capture_tokens("8x") == 16);
    CHECK(C::parse_min_capture_tokens("0") == 0);
    CHECK(C::parse_min_capture_tokens("-5") == 0);
    CHECK(C::parse_min_capture_tokens("32") == 32);

    // on_ubatch_begin gating
    C c; c.cap_tok = 1024;
    ub_store u;
    for (int n : {1, 8, 16, 17, 64, 512}) {
        u.build(mk(0, n), true, n); c.on_ubatch_begin(u.ub);
        CHECK(c.is_ubatch_active() == (n > 16));
        CHECK(c.cur_pos.size() == (c.is_ubatch_active() ? (size_t) n : 0));
    }
    { // np=4 decode, 1 token each
        std::vector<std::pair<int,int>> t; for (int s = 0; s < 4; s++) t.push_back({s, 100});
        u.build(t, true, 1); c.on_ubatch_begin(u.ub); CHECK(!c.is_ubatch_active());
    }
    { // mixed: 64 tokens seq0 + 1 token seq1
        auto t = mk(0, 64); t.push_back({1, 5});
        u.build(t, false, 0); c.on_ubatch_begin(u.ub); CHECK(c.is_ubatch_active());
    }

    // eval_callback ask semantics (model with one linear layer 0, 2 heads)
    {
        C d; d.cap_tok = 64; d.model.n_gdn = 1; d.model.n_heads = 2; d.model.linear_layers = {0};
        d.cur_pos = {0, 1, 2}; d.cur_seq = {0, 0, 0};
        ggml_init_params ip{ 16 * 1024 * 1024, nullptr, true };
        ggml_context * g = ggml_init(ip);
        ggml_tensor * bs = ggml_new_tensor_4d(g, GGML_TYPE_F32, 1, 2, 3, 1); ggml_set_name(bs, "beta_sigmoid-0");
        ggml_tensor * other = ggml_new_tensor_4d(g, GGML_TYPE_F32, 1, 2, 3, 1); ggml_set_name(other, "ffn_out-0");
        d.active_ubatch = true;
        CHECK(!C::eval_callback(other, true, &d));
        CHECK(C::eval_callback(bs, true, &d));
        d.active_ubatch = false;
        CHECK(!C::eval_callback(bs, true, &d));
        ggml_free(g);
    }

    // create_from_env skips draft-like models
    {
        setenv("LLAMA_GATESIGHT_MODEL", (std::string(H) + "/gatesight_qwen38_27b.bin").c_str(), 1);
        auto r = C::create_from_env(256, 5, 0, nullptr, nullptr);
        CHECK(r == nullptr);
        unsetenv("LLAMA_GATESIGHT_MODEL");
    }

    // stale nseen invalidation + partial capture
    {
        C d; d.cap_tok = 64; d.model.n_gdn = 1; d.model.n_heads = 2;
        auto & b = d.bufs[0]; b.data.assign((size_t) 1 * 64 * 2 * 3, 0); b.nseen.assign(64, 7); b.valid.assign(64, 0);
        u.build(mk(0, 1, 10), true, 1); d.on_ubatch_begin(u.ub);   // short decode at pos 10
        CHECK(b.nseen[10] == 0 && b.nseen[9] == 7);
        std::vector<uint8_t> cm; int nc = 0;
        CHECK(d.get_partial(0, 20, cm, nc) != nullptr);
        CHECK(nc == 19 && cm.size() == 20 && !cm[10] && cm[9]);
        CHECK(d.get(0, 20) == nullptr);   // strict get still fails
        // >=50% -> not failing closed at the capture level (needs a real model to score), <50% -> empty
        for (int p = 0; p < 64; p++) b.nseen[p] = p < 9 ? 7 : 0;
        std::vector<uint8_t> out;
        CHECK(llama_gatesight_capture_score(d, 0, 20, 1, nullptr, &out).empty());
        CHECK(llama_gatesight_capture_score(d, 7, 20, 1, nullptr, &out).empty());
    }
}

int main() {
    unit_tests();
    printf("unit tests: %s\n", g_fail ? "FAILED" : "ok");
    if (g_fail) return 1;
    llama_gatesight_model m;
    if (!llama_gatesight_load((std::string(H) + "/gatesight_qwen38_27b.bin").c_str(), m)) { printf("SKIP: model bin missing\n"); return 0; }
    int rc = 0;
    { // real-model partial capture (>=50% succeeds and flags uncaptured tail/generated positions)
        llama_gatesight_capture cap;
        cap.model = m; cap.cap_tok = 128;
        auto & b = cap.bufs[0];
        b.data.assign((size_t) m.n_gdn * cap.cap_tok * m.n_heads * 3, 0);
        b.nseen.assign(cap.cap_tok, 0); b.valid.assign(cap.cap_tok, 0);
        for (int p = 0; p < 96; p++) b.nseen[p] = 7;
        std::vector<uint8_t> cm; double ms = 0.0;
        auto sc = llama_gatesight_capture_score(cap, 0, 100, 4, &ms, &cm);
        if (sc.size() != 100 || cm.size() != 100 || !cm[0] || !cm[95] || cm[96] || cm[99]) {
            printf("FAIL: real-model partial capture test\n"); rc = 1;
        } else {
            bool all_ok = true;
            for (float v : sc) if (!(v >= 0.0f && v <= 1.0f)) all_ok = false;
            printf("partial_capture_real n_tok=100 cap=96/100 all_in_0_1=%d time=%.2f ms\n", (int) all_ok, ms);
            if (!all_ok) rc = 1;
        }
    }
    for (const char * d : {"niah-00", "prefix_8k_niah", "prefix_32k_mixed"}) {
        std::string dir = std::string(H) + "/dumps/" + d;
        auto feats = rd16(dir + "/gdn_feats.bin");
        if (feats.empty()) { printf("SKIP %s\n", d); continue; }
        const int n_tok = (int) (feats.size() / ((size_t) m.n_gdn * m.n_heads * 3));
        auto t0 = std::chrono::steady_clock::now();
        auto s = llama_gatesight_score_global(m, feats.data(), n_tok, true, 8);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        auto ref = rdf(dir + "/ref_gate_scores.bin");
        if (ref.size() == (size_t) n_tok) {
            double mx = 0; for (int i = 0; i < n_tok; i++) mx = std::max(mx, (double) std::fabs(s[i] - ref[i]));
            printf("%s n_tok=%d max_abs_diff=%.3e time=%.1f ms (8 thr)\n", d, n_tok, mx, ms);
            if (!(mx < 1e-4)) { printf("FAIL\n"); rc = 1; }
        } else {
            printf("%s n_tok=%d (no ref) time=%.1f ms (8 thr)\n", d, n_tok, ms);
        }
    }
    return rc;
}
