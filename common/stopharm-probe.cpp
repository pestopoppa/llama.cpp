// V15-STOPHARM-IN-SERVER-PROBE-HOOK-1: see stopharm-probe.h
#include "stopharm-probe.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>

using json = nlohmann::json;

bool common_stopharm_mode_parse(const std::string & s, common_stopharm_mode & out) {
    if (s == "off")     { out = COMMON_STOPHARM_OFF;     return true; }
    if (s == "shadow")  { out = COMMON_STOPHARM_SHADOW;  return true; }
    if (s == "enforce") { out = COMMON_STOPHARM_ENFORCE; return true; }
    return false;
}

const char * common_stopharm_mode_name(common_stopharm_mode m) {
    switch (m) {
        case COMMON_STOPHARM_SHADOW:  return "shadow";
        case COMMON_STOPHARM_ENFORCE: return "enforce";
        default:                      return "off";
    }
}

// ------------------------------------------------------------------------------------------------ SHA-256
namespace {
struct sha256_ctx {
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    uint8_t  buf[64];
    size_t   nbuf = 0;
    uint64_t nbits = 0;

    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t) p[4*i] << 24 | (uint32_t) p[4*i+1] << 16 | (uint32_t) p[4*i+2] << 8 | p[4*i+3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * p, size_t n) {
        nbits += (uint64_t) n * 8;
        while (n > 0) {
            const size_t take = std::min(n, 64 - nbuf);
            memcpy(buf + nbuf, p, take);
            nbuf += take; p += take; n -= take;
            if (nbuf == 64) { block(buf); nbuf = 0; }
        }
    }

    std::string final_hex() {
        const uint64_t bits = nbits;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t z = 0;
        while (nbuf != 56) { update(&z, 1); }
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) { len[i] = (uint8_t) (bits >> (56 - 8*i)); }
        update(len, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) { snprintf(out + 8*i, 9, "%08x", h[i]); }
        return std::string(out, 64);
    }
};
} // namespace

std::string common_stopharm_sha256(const void * data, size_t n) {
    sha256_ctx c;
    c.update((const uint8_t *) data, n);
    return c.final_hex();
}

std::string common_stopharm_sha256_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return "";
    }
    sha256_ctx c;
    std::vector<char> buf(1 << 20);
    while (f) {
        f.read(buf.data(), buf.size());
        const std::streamsize got = f.gcount();
        if (got > 0) {
            c.update((const uint8_t *) buf.data(), (size_t) got);
        }
    }
    return c.final_hex();
}

// ------------------------------------------------------------------------------------------------ loaders
bool common_stopharm_load_safetensors(const std::string & path, common_stopharm_probe & probe, std::string & err) try {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    uint8_t lenb[8];
    if (!f.read((char *) lenb, 8)) { err = "short file"; return false; }
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; --i) { hlen = (hlen << 8) | lenb[i]; }   // little endian
    if (hlen == 0 || hlen > (64u << 20)) { err = "bad header length"; return false; }
    std::string hdr(hlen, '\0');
    if (!f.read(hdr.data(), (std::streamsize) hlen)) { err = "short header"; return false; }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    json j;
    try { j = json::parse(hdr); } catch (const std::exception & e) { err = std::string("header json: ") + e.what(); return false; }

    auto get = [&](const char * name, std::vector<int64_t> & shape, std::vector<float> & out) -> bool {
        if (!j.contains(name)) { err = std::string("missing tensor ") + name; return false; }
        const auto & t = j.at(name);
        if (t.value("dtype", "") != "F32") { err = std::string("tensor not F32: ") + name; return false; }
        shape = t.at("shape").get<std::vector<int64_t>>();
        const auto off = t.at("data_offsets").get<std::vector<uint64_t>>();
        int64_t n = 1;
        for (auto s : shape) {
            if (s <= 0 || s > INT32_MAX || (uint64_t) s > data.size() / sizeof(float) / n) {
                err = std::string("invalid shape for ") + name;
                return false;
            }
            n *= s;
        }
        if (off.size() != 2 || off[1] < off[0] || off[1] > data.size() || off[1] - off[0] != (uint64_t) n * 4) {
            err = std::string("bad data_offsets for ") + name; return false;
        }
        out.resize((size_t) n);
        memcpy(out.data(), data.data() + off[0], (size_t) n * 4);   // host is little endian
        return true;
    };

    std::vector<int64_t> s_m, s_s, s_w0, s_b0, s_w2, s_b2, s_w4, s_b4;
    common_stopharm_probe p;
    if (!get("feat_mean", s_m, p.feat_mean) || !get("feat_std", s_s, p.feat_std) ||
        !get("net.0.weight", s_w0, p.w0) || !get("net.0.bias", s_b0, p.b0) ||
        !get("net.2.weight", s_w2, p.w2) || !get("net.2.bias", s_b2, p.b2) ||
        !get("net.4.weight", s_w4, p.w4) || !get("net.4.bias", s_b4, p.b4)) {
        return false;
    }
    if (s_m.size() != 1 || s_s != s_m || s_w0.size() != 2 || s_w0[1] != s_m[0] || s_b0 != std::vector<int64_t>{ s_w0[0] } ||
        s_w2.size() != 2 || s_w2[1] != s_w0[0] || s_b2 != std::vector<int64_t>{ s_w2[0] } ||
        s_w4 != std::vector<int64_t>{ 1, s_w2[0] } || s_b4 != std::vector<int64_t>{ 1 } || s_m[0] <= 6 ||
        s_w0[0] > 1024 || s_w2[0] > 1024) {
        err = "inconsistent tensor shapes";
        return false;
    }
    p.d_in     = (int32_t) s_m[0];
    p.d_hidden = p.d_in - 6;
    p.h1       = (int32_t) s_w0[0];
    p.h2       = (int32_t) s_w2[0];
    if (!std::all_of(p.feat_std.begin(), p.feat_std.end(), [](float v) { return v > 0 && std::isfinite(v); })) {
        err = "invalid feat_std";
        return false;
    }
    probe = std::move(p);
    return true;
} catch (const json::exception & e) {
    err = e.what();
    return false;
}

bool common_stopharm_load_manifest(const std::string & path, common_stopharm_manifest & man, std::string & err) {
    std::ifstream f(path);
    if (!f) { err = "cannot open " + path; return false; }
    json j;
    try { j = json::parse(f); } catch (const std::exception & e) { err = std::string("manifest json: ") + e.what(); return false; }
    try {
        common_stopharm_manifest m;
        m.layer_index    = j.at("layer_index").get<int32_t>();
        m.hidden_size    = j.at("hidden_size").get<int32_t>();
        m.close_suffix   = j.value("close_suffix", std::string("\n</think>\n\nFinal Answer:"));
        m.weights_sha256 = j.value("weights_sha256", std::string());
        m.weights_file   = j.value("weights_file", std::string());
        for (auto it = j.at("thresholds").begin(); it != j.at("thresholds").end(); ++it) {
            const auto & entry = it.value();
            if (!entry.contains("tau") || entry.at("tau").is_null()) {
                continue; // skip uncertified operating points (tau: null)
            }
            m.thresholds.emplace_back(it.key(), entry.at("tau").get<double>());
        }
        man = std::move(m);
    } catch (const std::exception & e) {
        err = std::string("manifest field: ") + e.what();
        return false;
    }
    return true;
}

bool common_stopharm_manifest::tau_for_alpha(const std::string & alpha, double & tau) const {
    for (const auto & kv : thresholds) {
        if (kv.first == alpha) { tau = kv.second; return true; }
    }
    char * end = nullptr;
    const double a = std::strtod(alpha.c_str(), &end);
    if (end == alpha.c_str()) { return false; }
    for (const auto & kv : thresholds) {
        if (std::fabs(std::strtod(kv.first.c_str(), nullptr) - a) < 1e-12) { tau = kv.second; return true; }
    }
    return false;
}

// ------------------------------------------------------------------------------------------------ math
float common_stopharm_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

float common_stopharm_probe::forward_logit(const float * feat) const {
    float x[8192];
    std::vector<float> xv;
    float * xp = x;
    if (d_in > 8192) { xv.resize(d_in); xp = xv.data(); }
    for (int32_t i = 0; i < d_in; ++i) {
        xp[i] = (feat[i] - feat_mean[i]) / feat_std[i];
    }
    float a1[1024], a2[1024];
    for (int32_t o = 0; o < h1 && o < 1024; ++o) {
        const float * w = w0.data() + (size_t) o * d_in;
        double acc = 0.0;
        for (int32_t i = 0; i < d_in; ++i) { acc += (double) w[i] * xp[i]; }
        a1[o] = common_stopharm_gelu((float) (acc + b0[o]));
    }
    for (int32_t o = 0; o < h2 && o < 1024; ++o) {
        const float * w = w2.data() + (size_t) o * h1;
        double acc = 0.0;
        for (int32_t i = 0; i < h1; ++i) { acc += (double) w[i] * a1[i]; }
        a2[o] = common_stopharm_gelu((float) (acc + b2[o]));
    }
    double z = b4[0];
    for (int32_t i = 0; i < h2; ++i) { z += (double) w4[i] * a2[i]; }
    return (float) z;
}

float common_stopharm_probe::forward(const float * feat) const {
    const double z = forward_logit(feat);
    return (float) (1.0 / (1.0 + std::exp(-z)));
}

float common_stopharm_top20_entropy(const float * logits, int32_t n_vocab) {
    const int32_t k = std::min<int32_t>(20, n_vocab);
    if (k <= 0) { return 0.0f; }
    // partial selection of the top-k logits (min-heap of size k)
    std::vector<float> top(logits, logits + k);
    std::make_heap(top.begin(), top.end(), std::greater<float>());
    for (int32_t i = k; i < n_vocab; ++i) {
        if (logits[i] > top.front()) {
            std::pop_heap(top.begin(), top.end(), std::greater<float>());
            top.back() = logits[i];
            std::push_heap(top.begin(), top.end(), std::greater<float>());
        }
    }
    const float mx = *std::max_element(top.begin(), top.end());
    double sum = 0.0;
    for (float v : top) { sum += std::exp((double) v - mx); }
    double ent = 0.0;
    for (float v : top) {
        const double p = std::exp((double) v - mx) / sum;
        ent -= p * std::log(std::max(p, 1e-12));
    }
    return (float) ent;
}

void common_stopharm_features(const float * h, const float * h_prev, int32_t d, int32_t t, int32_t prev_t,
                              float mean_ent8, float * out) {
    double hh = 0.0, dd = 0.0, hd = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        const float dh = h[i] - (h_prev ? h_prev[i] : 0.0f);
        hh += (double) h[i] * h[i];
        dd += (double) dh * dh;
        hd += (double) h[i] * dh;
        out[i] = h[i];
    }
    const float nd  = (float) std::sqrt(dd);
    const float nh  = (float) std::sqrt(hh);
    const float cs  = (nh > 0 && nd > 0) ? (float) ((double) (float) hd / ((double) nh * nd)) : 0.0f;
    const float pos = (float) (t + 1);
    out[d + 0] = pos;
    out[d + 1] = (float) std::log1p((double) pos);
    out[d + 2] = prev_t >= 0 ? (float) (t - prev_t) : pos;
    out[d + 3] = mean_ent8;
    out[d + 4] = nd;
    out[d + 5] = cs;
}

// ------------------------------------------------------------------------------------------------ slot state
bool common_stopharm_text_inside_think(const std::string & text) {
    const size_t o = text.rfind("<think>");
    if (o == std::string::npos) { return false; }
    const size_t c = text.rfind("</think>");
    return c == std::string::npos || c < o;
}

void common_stopharm_slot_state::reset(bool starts_inside_think) {
    *this = common_stopharm_slot_state();
    inside_think = starts_inside_think;
}

float common_stopharm_slot_state::mean_ent8() const {
    if (ent_window.empty()) { return 0.0f; }
    if (ent_window.size() == ENT_WINDOW) {
        const auto & e = ent_window;
        return (((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]))) / ENT_WINDOW;
    }
    float s = 0.0f;
    for (float e : ent_window) { s += e; }
    return s / (float) ent_window.size();
}

void common_stopharm_slot_state::on_token(float entropy, const std::string & piece) {
    t += 1;
    ent_window.push_back(entropy);
    while ((int32_t) ent_window.size() > ENT_WINDOW) { ent_window.pop_front(); }

    if (think_closed) { return; }
    size_t start = think_tail.size();
    think_tail += piece;
    if (!inside_think && common_stopharm_text_inside_think(think_tail)) {
        inside_think = true;
        start = think_tail.rfind("<think>") + 7;
    } else if (start > 0) {
        --start; // include a newline at the end of the previous piece
    }
    if (inside_think) {
        if (think_tail.find("</think>") != std::string::npos) {
            inside_think = false;
            think_closed = true;
            pending_ckpt = -1;
        } else if (think_tail.find("\n\n", start) != std::string::npos) {
            pending_ckpt = t;
        }
    }
    if (think_tail.size() > 7) { think_tail.erase(0, think_tail.size() - 7); }
}

float common_stopharm_slot_state::eval_checkpoint(const common_stopharm_probe & probe, const float * hidden, double tau) {
    const int32_t d = probe.d_hidden;
    std::vector<float> feat((size_t) probe.d_in);
    common_stopharm_features(hidden, prev_ckpt_pos >= 0 ? prev_ckpt_hidden.data() : nullptr, d,
                             pending_ckpt, prev_ckpt_pos, mean_ent8(), feat.data());
    const float p = probe.forward(feat.data());
    prev_ckpt_pos = pending_ckpt;
    prev_ckpt_hidden.assign(hidden, hidden + d);
    last_prob    = p;
    has_new_prob = true;
    n_ckpt      += 1;
    if (!triggered && (double) p <= tau) {
        triggered   = true;
        trigger_pos = pending_ckpt;
    }
    last_triggered = triggered;
    pending_ckpt   = -1;
    return p;
}

int32_t common_stopharm_slot_state::next_suffix_token(common_stopharm_mode mode, const std::vector<int32_t> & suffix) {
    if (mode != COMMON_STOPHARM_ENFORCE || !triggered || suffix_pos >= suffix.size()) {
        return -1;
    }
    // The leading newline of the forced suffix cannot create another checkpoint.
    inside_think = false;
    think_closed = true;
    return suffix[suffix_pos++];
}

// ------------------------------------------------------------------------------------------------ V15P1 helpers
bool common_stopharm_compatible(const common_stopharm_manifest & man, const common_stopharm_probe & probe,
                                int32_t tap_dim, int32_t n_embd, int32_t n_layer) {
    // HF hidden_states[0] is the embedding, block indices start at zero.
    return probe.loaded() && n_embd > 0 && tap_dim > 0 && tap_dim % n_embd == 0 &&
           probe.d_hidden == tap_dim && probe.d_in == (int64_t) tap_dim + 6 &&
           (man.hidden_size == tap_dim || man.hidden_size == n_embd) &&
           man.layer_index >= 1 && man.layer_index <= n_layer;
}

bool common_stopharm_slot_state::begin_step(common_stopharm_mode mode, const common_stopharm_probe & probe, double tau,
                                            const std::vector<int32_t> & suffix, const std::function<const float *()> & hidden,
                                            const float * logits, int32_t n_vocab, common_stopharm_step_event & ev,
                                            int32_t & forced, float & entropy, std::string & err) {
    ev = common_stopharm_step_event();
    forced = -1;
    has_new_prob = false;
    if (!logits || n_vocab <= 0) {
        err = "StopHarm logits unavailable";
        return false;
    }
    if (pending_ckpt >= 0) {
        const float * h = hidden ? hidden() : nullptr;
        if (!h) {
            err = "StopHarm hidden row unavailable";
            return false;
        }
        ev.prob      = eval_checkpoint(probe, h, tau);
        ev.has_prob  = true;
        ev.triggered = triggered;
    }
    forced    = next_suffix_token(mode, suffix);
    entropy   = common_stopharm_top20_entropy(logits, n_vocab);
    ev.forced = forced >= 0;
    return true;
}

bool common_stopharm_walk_verify(common_stopharm_slot_state & sh, common_stopharm_mode mode,
                                 const common_stopharm_probe & probe, double tau, const std::vector<int32_t> & suffix,
                                 std::vector<int32_t> & accepted, size_t first,
                                 std::vector<common_stopharm_step_event> & events,
                                 const std::function<const float *(size_t)> & hidden,
                                 const std::function<const float *(size_t)> & logits, int32_t n_vocab,
                                 const std::function<std::string(int32_t)> & piece,
                                 int32_t & i_forced, std::string & err) {
    i_forced = -1;
    if (first > accepted.size() || events.size() < first) {
        err = "StopHarm verify walk: inconsistent replay prefix";
        return false;
    }
    if (first < accepted.size() && !piece) {
        err = "StopHarm token piece unavailable";
        return false;
    }
    sh.has_new_prob = false;
    events.resize(accepted.size());
    for (size_t i = first; i < accepted.size(); ++i) {
        int32_t forced  = -1;
        float   entropy = 0.0f;
        const bool ok = sh.begin_step(mode, probe, tau, suffix, [&]() { return hidden ? hidden(i) : nullptr; },
                                      logits ? logits(i) : nullptr, n_vocab,
                                      events[i], forced, entropy, err);
        sh.has_new_prob = false;
        if (!ok) {
            return false;
        }
        if (forced >= 0) {
            // the rows after i were verified for a continuation that never happens: cut the block here
            accepted.resize(i + 1);
            events.resize(i + 1);
            accepted[i] = forced;
            i_forced    = (int32_t) i;
            sh.on_token(entropy, piece(forced));
            break;
        }
        sh.on_token(entropy, piece(accepted[i]));
    }
    return true;
}
