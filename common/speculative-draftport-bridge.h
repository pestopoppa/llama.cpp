#pragma once
// V141-DRAFTPORT-QWEN4-BRIDGE: header-only C++17 port of scripts/colab_prep/draftport_bridge.py
// (char-end token alignment, per-message template-mean alignment, one-hot residual verifier math,
// cross-width fc geometry validator). Pure CPU, no llama/ggml dependency.
// Opt-in: LLAMA_DRAFTPORT_BRIDGE (default OFF; lever registry entry env_llama_draftport_bridge).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace draftport {

constexpr double k_eps = 1e-12;

using span_t = std::pair<int64_t, int64_t>; // (start, end) char offsets

struct align_result {
    std::vector<std::pair<int, int>> pairs;
    double src_match_rate = 0.0;
    double tgt_match_rate = 0.0;
    std::vector<int> unmatched_src;
    std::vector<int> unmatched_tgt;
    std::map<int, std::vector<double>> template_mean_features; // chat variant only
};

inline std::map<int64_t, int> first_by_end(const std::vector<span_t> & spans) {
    std::map<int64_t, int> m;
    for (size_t i = 0; i < spans.size(); ++i) {
        const int64_t e = spans[i].second;
        if (e > 0 && m.find(e) == m.end()) {
            m[e] = (int) i;
        }
    }
    return m;
}

// Pair (src_idx, tgt_idx) with equal char end (end > 0); first token per end offset on each side only.
inline align_result align_tokens_by_char_end(const std::vector<span_t> & src, const std::vector<span_t> & tgt) {
    const auto se = first_by_end(src), te = first_by_end(tgt);
    align_result r;
    std::set<int> ps, pt;
    for (const auto & kv : se) {
        auto it = te.find(kv.first);
        if (it != te.end()) {
            r.pairs.emplace_back(kv.second, it->second);
            ps.insert(kv.second);
            pt.insert(it->second);
        }
    }
    std::sort(r.pairs.begin(), r.pairs.end());
    for (size_t i = 0; i < src.size(); ++i) { if (!ps.count((int) i)) r.unmatched_src.push_back((int) i); }
    for (size_t i = 0; i < tgt.size(); ++i) { if (!pt.count((int) i)) r.unmatched_tgt.push_back((int) i); }
    r.src_match_rate = src.empty() ? 0.0 : (double) r.pairs.size() / (double) src.size();
    r.tgt_match_rate = tgt.empty() ? 0.0 : (double) r.pairs.size() / (double) tgt.size();
    return r;
}

struct message {
    std::vector<span_t> spans;          // content tokens, message-local offsets
    std::vector<span_t> template_spans; // role header / separators
};

// src_template_features: flat src index -> vector (may be null = no mean fill).
inline align_result align_chat_messages_with_template_means(
        const std::vector<message> & src, const std::vector<message> & tgt,
        const std::vector<std::vector<double>> * src_template_features = nullptr) {
    if (src.size() != tgt.size()) {
        throw std::invalid_argument("message count mismatch");
    }
    align_result r;
    std::vector<int> un_s, un_t;
    int so = 0, to = 0;
    for (size_t m = 0; m < src.size(); ++m) {
        const auto & st = src[m].template_spans; const auto & tt = tgt[m].template_spans;
        const int ns = (int) st.size(), nt = (int) tt.size();
        if (ns && nt) {
            r.pairs.emplace_back(so + ns - 1, to + nt - 1);
        }
        const align_result a = align_tokens_by_char_end(src[m].spans, tgt[m].spans);
        for (const auto & p : a.pairs) r.pairs.emplace_back(so + ns + p.first, to + nt + p.second);
        for (int i : a.unmatched_src) un_s.push_back(so + ns + i);
        for (int j : a.unmatched_tgt) un_t.push_back(to + nt + j);
        const bool has_pair = ns && nt;
        const int paired = has_pair ? so + ns - 1 : -1;
        if (src_template_features && ns) {
            std::vector<double> mean;
            for (int k = 0; k < ns; ++k) {
                const auto & v = (*src_template_features)[so + k];
                if (mean.empty()) mean.assign(v.size(), 0.0);
                for (size_t c = 0; c < v.size(); ++c) mean[c] += v[c];
            }
            for (auto & x : mean) x /= (double) ns;
            for (int k = 0; k < ns; ++k) { if (so + k != paired) r.template_mean_features[so + k] = mean; }
        }
        for (int k = 0; k < ns; ++k) { if (so + k != paired) un_s.push_back(so + k); }
        // 1-for-1 with python: compares the tgt idx against the SRC paired idx
        for (int k = 0; k < nt; ++k) { if (to + k != paired) un_t.push_back(to + k); }
        so += ns + (int) src[m].spans.size();
        to += nt + (int) tgt[m].spans.size();
    }
    std::sort(r.pairs.begin(), r.pairs.end());
    std::sort(un_s.begin(), un_s.end());
    std::sort(un_t.begin(), un_t.end());
    r.unmatched_src = un_s;
    r.unmatched_tgt = un_t;
    r.src_match_rate = so ? (double) r.pairs.size() / (double) so : 0.0;
    r.tgt_match_rate = to ? (double) r.pairs.size() / (double) to : 0.0;
    return r;
}

// q(v) = 0 at proposal, p(v)/(1-p(proposal)) elsewhere; one-hot on the proposal if 1-p <= 1e-12.
inline std::vector<double> residual_distribution(const std::vector<double> & probs, size_t proposed) {
    if (proposed >= probs.size()) throw std::out_of_range("proposed id");
    const double rest = 1.0 - probs[proposed];
    std::vector<double> q(probs.size(), 0.0);
    if (rest <= k_eps) {
        q[proposed] = 1.0;
        return q;
    }
    for (size_t v = 0; v < probs.size(); ++v) { if (v != proposed) q[v] = probs[v] / rest; }
    return q;
}

struct fc_geometry {
    int64_t fc_in = 0;       // fc.weight->ne[0]
    int64_t n_embd = 0;      // fc.weight->ne[1] (draft hidden)
    int64_t n_layers = 0;    // len(target_layer_ids)
    int64_t per_layer = 0;   // fc_in / n_layers (target hidden)
    bool    cross_width = false;
    bool    has_bias = false;
};

// Validates fc.weight [fc_in, n_embd], target-layer count and optional fc.bias [n_embd].
// Throws std::runtime_error on invalid geometry. cross_width == (fc_in != n_layers * n_embd).
inline fc_geometry validate_cross_width_fc(int64_t fc_ne0, int64_t fc_ne1, int64_t n_layers,
                                           int64_t n_embd, int64_t bias_ne0 /* <=0: absent */) {
    if (n_layers <= 0 || fc_ne0 <= 0 || fc_ne1 <= 0 || n_embd <= 0) throw std::runtime_error("fc geometry: non-positive dim");
    if (fc_ne1 != n_embd) throw std::runtime_error("fc geometry: fc.weight output width != n_embd");
    if (fc_ne0 % n_layers != 0) throw std::runtime_error("fc geometry: fc input width not a multiple of layer count");
    if (bias_ne0 > 0 && bias_ne0 != n_embd) throw std::runtime_error("fc geometry: fc.bias width != n_embd");
    fc_geometry g;
    g.fc_in = fc_ne0; g.n_embd = n_embd; g.n_layers = n_layers; g.per_layer = fc_ne0 / n_layers;
    g.cross_width = fc_ne0 != n_layers * n_embd;
    g.has_bias = bias_ne0 > 0;
    return g;
}

// Opt-in env helper: unset / "" / "0" => off.
inline bool bridge_enabled() {
    const char * v = std::getenv("LLAMA_DRAFTPORT_BRIDGE");
    return v && *v && std::strcmp(v, "0") != 0;
}

} // namespace draftport
