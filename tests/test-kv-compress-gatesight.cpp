// KVC-GATESIGHT-FUSED-EXTRACT-1: native GateSight scorer parity (vs python ref) + timing.
#include "../src/llama-kv-compress-gatesight.h"

#include <chrono>
#include <cmath>
#include <cstdio>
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

int main() {
    llama_gatesight_model m;
    if (!llama_gatesight_load((std::string(H) + "/gatesight_qwen38_27b.bin").c_str(), m)) { printf("SKIP: model bin missing\n"); return 0; }
    int rc = 0;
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
