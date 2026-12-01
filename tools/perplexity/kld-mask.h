#pragma once

// Per-token masked KLD / EAR support for llama-perplexity --kl-divergence (NARIQ-KLD-MASK-1).
//
// Alignment convention (causal next-token prediction):
//   In chunk c (covering prompt tokens [c * n_ctx, (c + 1) * n_ctx - 1]), llama-perplexity
//   evaluates logits at positions p = first + i (for i in [0, n_ctx - 1 - first), first = n_ctx/2),
//   predicting target token tokens[c * n_ctx + first + i + 1].
//   When a per-token mask aligned to the tokenized prompt positions is provided via --kld-mask /
//   --kl-divergence-mask, step i is included in the masked accumulators iff
//       mask[c * n_ctx + first + i + 1] != 0
//   (i.e. the predicted/target token at position c * n_ctx + first + i + 1 is model-written).
//
// Supported mask file formats (auto-detected, fail-closed):
//   1. Raw uint8 bytes: every byte is 0x00 or 0x01 (one byte per prompt token).
//   2. JSON array:      [0, 1, 1, 0, ...] (integers 0/1 or booleans false/true).
//   3. JSON object:     {"mask": [0, 1, ...], ...} (top-level object with a "mask" array).
//   4. Text 0/1:        compact bitstring ("011010\n") or whitespace/comma-separated '0'/'1'.

#include "kld-ear.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct kl_divergence_result {
    double sum_nll          = 0.0;
    double sum_nll2         = 0.0;
    double sum_nll_base     = 0.0;
    double sum_nll_base2    = 0.0;
    double sum_nll_nll_base = 0.0;
    double sum_kld          = 0.0;
    double sum_kld2         = 0.0;
    double sum_p_diff       = 0.0;
    double sum_p_diff2      = 0.0;
    double sum_p_diff4      = 0.0;
    float  max_p_diff       = 0.0f;
    size_t n_same_top       = 0;
    size_t count            = 0;
    // EAR = sum_v min(p_base, q) (kld-ear.h): full vocabulary, and SLQ's top-10 renormalized variant
    double sum_ear_full     = 0.0;
    double sum_ear_full2    = 0.0;
    double sum_ear_topk     = 0.0;
    double sum_ear_topk2    = 0.0;
};

struct kld_position_metrics {
    float          nll      = 0.0f;
    float          nll_base = 0.0f;
    double         kld      = 0.0;
    kld_ear_values ear;
    float          p_diff   = 0.0f;
    bool           same_top = false;
};

static inline void kld_result_add(kl_divergence_result & dst, const kld_position_metrics & m) {
    dst.sum_nll          += m.nll;
    dst.sum_nll2         += m.nll * m.nll;
    dst.sum_nll_base     += m.nll_base;
    dst.sum_nll_base2    += m.nll_base * m.nll_base;
    dst.sum_nll_nll_base += m.nll * m.nll_base;
    dst.sum_kld          += m.kld;
    dst.sum_kld2         += m.kld * m.kld;
    ++dst.count;
    dst.sum_ear_full     += m.ear.full;
    dst.sum_ear_full2    += m.ear.full * m.ear.full;
    dst.sum_ear_topk     += m.ear.topk;
    dst.sum_ear_topk2    += m.ear.topk * m.ear.topk;
    if (m.same_top) {
        ++dst.n_same_top;
    }
    dst.sum_p_diff       += m.p_diff;
    const double p_diff2  = m.p_diff * m.p_diff;
    dst.sum_p_diff2      += p_diff2;
    dst.sum_p_diff4      += p_diff2 * p_diff2;
    dst.max_p_diff        = std::max(dst.max_p_diff, std::fabs(m.p_diff));
}

static inline void kld_result_merge(kl_divergence_result & dst, const kl_divergence_result & src) {
    dst.sum_nll          += src.sum_nll;
    dst.sum_nll2         += src.sum_nll2;
    dst.sum_nll_base     += src.sum_nll_base;
    dst.sum_nll_base2    += src.sum_nll_base2;
    dst.sum_nll_nll_base += src.sum_nll_nll_base;
    dst.sum_kld          += src.sum_kld;
    dst.sum_kld2         += src.sum_kld2;
    dst.sum_p_diff       += src.sum_p_diff;
    dst.sum_p_diff2      += src.sum_p_diff2;
    dst.sum_p_diff4      += src.sum_p_diff4;
    dst.n_same_top       += src.n_same_top;
    dst.max_p_diff        = std::max(dst.max_p_diff, src.max_p_diff);
    dst.count            += src.count;
    dst.sum_ear_full     += src.sum_ear_full;
    dst.sum_ear_full2    += src.sum_ear_full2;
    dst.sum_ear_topk     += src.sum_ear_topk;
    dst.sum_ear_topk2    += src.sum_ear_topk2;
}

static inline kld_position_metrics kld_eval_position(
        int n_vocab,
        const float * logits,
        const uint16_t * base_log_prob,
        int tok) {
    float max_logit = logits[0];
    int imax = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            imax = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += expf(logits[i] - max_logit);
    }
    const float log_sum_exp = log(sum_exp);
    const float * d = (const float *) base_log_prob;
    const float scale = d[0];
    const float min_log_prob = d[1];
    base_log_prob += 4;

    kld_position_metrics m;
    m.nll      = max_logit + log_sum_exp - logits[tok];
    m.nll_base = -(scale*base_log_prob[tok] + min_log_prob);

    max_logit += log_sum_exp;
    double sum = 0.0;
    int imax_base = -1;
    float p_log_base_max = 0.0f;
    for (int i = 0; i < n_vocab; ++i) {
        const float p_log_base = scale*base_log_prob[i] + min_log_prob;
        if (i == 0 || p_log_base > p_log_base_max) {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if (p_log_base > -16.f) {
            const float p_base = expf(p_log_base);
            sum += p_base * (p_log_base - logits[i] + max_logit);
        }
    }
    m.kld      = sum;
    m.ear      = kld_ear_compute(n_vocab, logits, max_logit, base_log_prob, scale, min_log_prob);
    m.same_top = (imax == imax_base);

    const float p_base = expf(-m.nll_base);
    const float p      = expf(-m.nll);
    m.p_diff           = p - p_base;
    return m;
}

static inline void kld_accumulate_chunk(
        int n_vocab,
        const float * logits,
        const int * tokens,
        int n_token,
        std::vector<std::thread> & workers,
        const uint16_t * base_log_probs,
        kl_divergence_result & kld,
        float * kld_values,
        float * p_diff_values,
        const uint8_t * token_mask = nullptr,
        kl_divergence_result * kld_masked = nullptr) {
    if (n_token <= 0) {
        return;
    }
    const bool use_mask = (token_mask != nullptr && kld_masked != nullptr);
    std::mutex mutex;
    const int nv = 2*((n_vocab + 1)/2) + 4;
    int counter = 0;
    auto compute = [&mutex, &counter, base_log_probs, &kld, kld_masked, token_mask, use_mask,
                    n_vocab, logits, tokens, n_token, nv, kld_values, p_diff_values] () {
        kl_divergence_result local_kld;
        kl_divergence_result local_kld_masked;
        while (true) {
            std::unique_lock<std::mutex> lock(mutex);
            int i = counter++;
            if (i >= n_token) {
                kld_result_merge(kld, local_kld);
                if (use_mask) {
                    kld_result_merge(*kld_masked, local_kld_masked);
                }
                break;
            }
            lock.unlock();
            const kld_position_metrics m = kld_eval_position(
                    n_vocab,
                    logits + size_t(i)*n_vocab,
                    base_log_probs + size_t(i)*nv,
                    tokens[i + 1]);
            kld_result_add(local_kld, m);
            if (use_mask && token_mask[i + 1] != 0) {
                kld_result_add(local_kld_masked, m);
            }
            if (kld_values != nullptr) {
                kld_values[i] = (float) m.kld;
            }
            if (p_diff_values != nullptr) {
                p_diff_values[i] = m.p_diff;
            }
        }
    };
    for (auto & w : workers) {
        w = std::thread(compute);
    }
    compute();
    for (auto & w : workers) {
        w.join();
    }
}

static inline std::pair<double, double> kld_mean_and_uncertainty(double sum, double sum2, size_t count) {
    if (count < 1) {
        return std::make_pair(0.0, 0.0);
    }
    const double f = sum / count;
    double df = sum2 / count - f * f;
    df = df > 0.0 && count > 10 ? sqrt(df / (count - 1)) : 0.0;
    return std::make_pair(f, df);
}

static inline float kld_percentile_sorted(const std::vector<float> & sorted_values, float fraction) {
    if (sorted_values.empty()) {
        return 0.0f;
    }
    if (fraction <= 0.0f) {
        return sorted_values.front();
    }
    if (fraction >= 1.0f) {
        return sorted_values.back();
    }
    float p = fraction * (sorted_values.size() - 1);
    const size_t ip = size_t(p);
    p -= ip;
    return (1.0f - p) * sorted_values[ip] + p * sorted_values[std::min(ip + 1, sorted_values.size() - 1)];
}

namespace kld_mask_detail {

static inline bool is_ascii_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static inline void skip_ws(const std::string & s, size_t & pos) {
    while (pos < s.size() && is_ascii_ws((unsigned char) s[pos])) {
        ++pos;
    }
}

static inline bool is_hex_digit(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static inline bool parse_json_string(const std::string & s, size_t & pos, std::string & out, std::string & err) {
    if (pos >= s.size() || s[pos] != '"') {
        err = "expected '\"' at offset " + std::to_string(pos);
        return false;
    }
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const unsigned char c = (unsigned char) s[pos++];
        if (c == '"') {
            return true;
        }
        if (c < 0x20) {
            err = "unescaped control character in JSON string at offset " + std::to_string(pos - 1);
            return false;
        }
        if (c == '\\') {
            if (pos >= s.size()) {
                err = "unterminated escape sequence in JSON string";
                return false;
            }
            const char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 > s.size()) {
                        err = "truncated \\u escape in JSON string";
                        return false;
                    }
                    for (int k = 0; k < 4; ++k) {
                        if (!is_hex_digit((unsigned char) s[pos + k])) {
                            err = "invalid hex digit in \\u escape at offset " + std::to_string(pos + k);
                            return false;
                        }
                    }
                    pos += 4;
                    out.push_back('?');
                    break;
                default:
                    err = "invalid escape character in JSON string at offset " + std::to_string(pos - 1);
                    return false;
            }
        } else {
            out.push_back((char) c);
        }
    }
    err = "unterminated JSON string";
    return false;
}

static inline bool is_json_delim(const std::string & s, size_t pos) {
    if (pos >= s.size()) {
        return true;
    }
    const unsigned char c = (unsigned char) s[pos];
    return is_ascii_ws(c) || c == ',' || c == ']' || c == '}';
}

static inline bool skip_json_value(const std::string & s, size_t & pos, int depth, std::string & err) {
    if (depth > 64) {
        err = "JSON nesting depth exceeded 64";
        return false;
    }
    skip_ws(s, pos);
    if (pos >= s.size()) {
        err = "unexpected end of JSON input";
        return false;
    }
    const char c = s[pos];
    if (c == '"') {
        std::string tmp;
        return parse_json_string(s, pos, tmp, err);
    }
    if (c == '{') {
        ++pos;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') {
            ++pos;
            return true;
        }
        while (true) {
            std::string key;
            if (!parse_json_string(s, pos, key, err)) {
                return false;
            }
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos] != ':') {
                err = "expected ':' after JSON object key at offset " + std::to_string(pos);
                return false;
            }
            ++pos;
            if (!skip_json_value(s, pos, depth + 1, err)) {
                return false;
            }
            skip_ws(s, pos);
            if (pos >= s.size()) {
                err = "unterminated JSON object";
                return false;
            }
            if (s[pos] == ',') {
                ++pos;
                skip_ws(s, pos);
                continue;
            }
            if (s[pos] == '}') {
                ++pos;
                return true;
            }
            err = "expected ',' or '}' in JSON object at offset " + std::to_string(pos);
            return false;
        }
    }
    if (c == '[') {
        ++pos;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return true;
        }
        while (true) {
            if (!skip_json_value(s, pos, depth + 1, err)) {
                return false;
            }
            skip_ws(s, pos);
            if (pos >= s.size()) {
                err = "unterminated JSON array";
                return false;
            }
            if (s[pos] == ',') {
                ++pos;
                skip_ws(s, pos);
                continue;
            }
            if (s[pos] == ']') {
                ++pos;
                return true;
            }
            err = "expected ',' or ']' in JSON array at offset " + std::to_string(pos);
            return false;
        }
    }
    if (s.compare(pos, 4, "true") == 0 && is_json_delim(s, pos + 4)) {
        pos += 4;
        return true;
    }
    if (s.compare(pos, 5, "false") == 0 && is_json_delim(s, pos + 5)) {
        pos += 5;
        return true;
    }
    if (s.compare(pos, 4, "null") == 0 && is_json_delim(s, pos + 4)) {
        pos += 4;
        return true;
    }
    // JSON number: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (s[pos] == '-') {
            ++pos;
        }
        if (pos >= s.size()) {
            err = "invalid JSON number";
            return false;
        }
        if (s[pos] == '0') {
            ++pos;
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
                ++pos;
            }
        } else {
            err = "invalid JSON number at offset " + std::to_string(pos);
            return false;
        }
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
                err = "invalid fractional JSON number at offset " + std::to_string(pos);
                return false;
            }
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
                ++pos;
            }
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
                ++pos;
            }
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
                err = "invalid exponent in JSON number at offset " + std::to_string(pos);
                return false;
            }
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
                ++pos;
            }
        }
        if (!is_json_delim(s, pos)) {
            err = "unexpected trailing character after JSON number at offset " + std::to_string(pos);
            return false;
        }
        return true;
    }
    err = "unexpected JSON token at offset " + std::to_string(pos);
    return false;
}

static inline bool parse_json_mask_array(
        const std::string & s,
        size_t & pos,
        std::vector<uint8_t> & mask,
        std::string & err) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') {
        err = "expected '[' starting JSON mask array at offset " + std::to_string(pos);
        return false;
    }
    ++pos;
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        err = "JSON mask array is empty";
        return false;
    }
    mask.clear();
    while (true) {
        skip_ws(s, pos);
        if (pos >= s.size()) {
            err = "unterminated JSON mask array";
            return false;
        }
        if ((s[pos] == '0' || s[pos] == '1') && is_json_delim(s, pos + 1)) {
            mask.push_back((uint8_t) (s[pos] - '0'));
            ++pos;
        } else if (s.compare(pos, 4, "true") == 0 && is_json_delim(s, pos + 4)) {
            mask.push_back(1);
            pos += 4;
        } else if (s.compare(pos, 5, "false") == 0 && is_json_delim(s, pos + 5)) {
            mask.push_back(0);
            pos += 5;
        } else {
            err = "invalid JSON mask element at offset " + std::to_string(pos) + " (expected 0, 1, false, or true)";
            return false;
        }
        skip_ws(s, pos);
        if (pos >= s.size()) {
            err = "unterminated JSON mask array";
            return false;
        }
        if (s[pos] == ',') {
            ++pos;
            continue;
        }
        if (s[pos] == ']') {
            ++pos;
            return true;
        }
        err = "expected ',' or ']' in JSON mask array at offset " + std::to_string(pos);
        return false;
    }
}

static inline bool parse_json_mask_object(
        const std::string & s,
        size_t & pos,
        std::vector<uint8_t> & mask,
        std::string & err) {
    if (pos >= s.size() || s[pos] != '{') {
        err = "expected '{' starting JSON object";
        return false;
    }
    ++pos;
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == '}') {
        err = "JSON mask object is missing \"mask\" array";
        return false;
    }
    bool found_mask = false;
    while (true) {
        std::string key;
        if (!parse_json_string(s, pos, key, err)) {
            return false;
        }
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') {
            err = "expected ':' after JSON object key at offset " + std::to_string(pos);
            return false;
        }
        ++pos;
        skip_ws(s, pos);
        if (key == "mask") {
            if (found_mask) {
                err = "duplicate \"mask\" key in JSON mask object";
                return false;
            }
            found_mask = true;
            if (!parse_json_mask_array(s, pos, mask, err)) {
                return false;
            }
        } else {
            if (!skip_json_value(s, pos, 0, err)) {
                return false;
            }
        }
        skip_ws(s, pos);
        if (pos >= s.size()) {
            err = "unterminated JSON mask object";
            return false;
        }
        if (s[pos] == ',') {
            ++pos;
            skip_ws(s, pos);
            continue;
        }
        if (s[pos] == '}') {
            ++pos;
            break;
        }
        err = "expected ',' or '}' in JSON mask object at offset " + std::to_string(pos);
        return false;
    }
    if (!found_mask) {
        err = "JSON mask object is missing \"mask\" array";
        return false;
    }
    return true;
}

} // namespace kld_mask_detail

static inline bool kld_load_mask_bytes(
        const std::string & data,
        std::vector<uint8_t> & mask,
        std::string & err,
        std::string * detected_format = nullptr) {
    mask.clear();
    err.clear();
    if (data.empty()) {
        err = "mask input is empty";
        return false;
    }

    // 1. Raw uint8 byte format: bytes 0x00 and 0x01 never appear in valid JSON or ASCII 0/1 text.
    bool has_raw_bit = false;
    for (unsigned char c : data) {
        if (c == 0x00 || c == 0x01) {
            has_raw_bit = true;
            break;
        }
    }
    if (has_raw_bit) {
        mask.resize(data.size());
        for (size_t i = 0; i < data.size(); ++i) {
            const unsigned char c = (unsigned char) data[i];
            if (c != 0x00 && c != 0x01) {
                char buf[128];
                std::snprintf(buf, sizeof(buf),
                        "invalid byte 0x%02x at offset %zu in raw uint8 mask (expected 0x00 or 0x01)",
                        (unsigned) c, i);
                err = buf;
                mask.clear();
                return false;
            }
            mask[i] = c;
        }
        if (detected_format != nullptr) {
            *detected_format = "raw-bytes";
        }
        return true;
    }

    size_t pos = 0;
    // Optional UTF-8 BOM
    if (data.size() >= 3 &&
        (unsigned char) data[0] == 0xEF &&
        (unsigned char) data[1] == 0xBB &&
        (unsigned char) data[2] == 0xBF) {
        pos = 3;
    }
    kld_mask_detail::skip_ws(data, pos);
    if (pos >= data.size()) {
        err = "mask input contains only whitespace";
        return false;
    }

    // 2. JSON array or object with "mask" array
    if (data[pos] == '[' || data[pos] == '{') {
        const bool is_array = (data[pos] == '[');
        const bool ok = is_array
            ? kld_mask_detail::parse_json_mask_array(data, pos, mask, err)
            : kld_mask_detail::parse_json_mask_object(data, pos, mask, err);
        if (!ok) {
            mask.clear();
            return false;
        }
        kld_mask_detail::skip_ws(data, pos);
        if (pos != data.size()) {
            err = "unexpected trailing data after JSON mask at offset " + std::to_string(pos);
            mask.clear();
            return false;
        }
        if (detected_format != nullptr) {
            *detected_format = is_array ? "json-array" : "json-object";
        }
        return true;
    }

    // 3. Compact or delimited ASCII '0'/'1' text
    mask.reserve(data.size() - pos);
    for (size_t i = pos; i < data.size(); ++i) {
        const unsigned char c = (unsigned char) data[i];
        if (c == '0' || c == '1') {
            mask.push_back((uint8_t) (c - '0'));
        } else if (kld_mask_detail::is_ascii_ws(c) || c == ',') {
            continue;
        } else {
            char buf[128];
            std::snprintf(buf, sizeof(buf),
                    "invalid character 0x%02x at offset %zu in text mask (expected '0', '1', whitespace, or ',')",
                    (unsigned) c, i);
            err = buf;
            mask.clear();
            return false;
        }
    }
    if (mask.empty()) {
        err = "text mask contains no 0/1 entries";
        return false;
    }
    if (detected_format != nullptr) {
        *detected_format = "text";
    }
    return true;
}

static inline bool kld_load_mask_file(
        const std::string & path,
        std::vector<uint8_t> & mask,
        std::string & err,
        std::string * detected_format = nullptr) {
    std::ifstream f(path.c_str(), std::ios::binary);
    if (!f) {
        err = "failed to open mask file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    if (f.bad()) {
        err = "failed reading mask file: " + path;
        return false;
    }
    return kld_load_mask_bytes(ss.str(), mask, err, detected_format);
}

static inline std::string kld_format_masked_summary(
        const kl_divergence_result & masked,
        const kl_divergence_result & unmasked,
        const std::vector<float> & masked_kld_values) {
    std::string out;
    char buf[512];

    const double mask_pct = unmasked.count > 0 ? (100.0 * double(masked.count) / double(unmasked.count)) : 0.0;
    const auto u_kld      = kld_mean_and_uncertainty(unmasked.sum_kld,      unmasked.sum_kld2,      unmasked.count);
    const auto u_log_ppl  = kld_mean_and_uncertainty(unmasked.sum_nll,      unmasked.sum_nll2,      unmasked.count);
    const double u_ppl    = exp(u_log_ppl.first);
    const double u_ppl_se = u_ppl * u_log_ppl.second;
    const auto u_log_bppl = kld_mean_and_uncertainty(unmasked.sum_nll_base, unmasked.sum_nll_base2, unmasked.count);
    const double u_bppl   = exp(u_log_bppl.first);
    const double u_bppl_se = u_bppl * u_log_bppl.second;
    const double u_top    = unmasked.count > 0 ? double(unmasked.n_same_top) / double(unmasked.count) : 0.0;
    const double u_top_se = unmasked.count > 1 ? sqrt(u_top * (1.0 - u_top) / (unmasked.count - 1)) : 0.0;
    const auto u_ear_full = kld_mean_and_uncertainty(unmasked.sum_ear_full, unmasked.sum_ear_full2, unmasked.count);
    const auto u_ear_topk = kld_mean_and_uncertainty(unmasked.sum_ear_topk, unmasked.sum_ear_topk2, unmasked.count);
    const double u_pf     = 1.0 - sqrt(std::max(u_kld.first, 0.0) / 2.0);
    const bool u_pchk     = u_ear_full.first + KLD_EAR_BASE_QUANT_TOL >= u_pf && u_ear_full.first <= 1.0 + KLD_EAR_BASE_QUANT_TOL;

    out += "====== Masked KLD statistics ======\n";
    std::snprintf(buf, sizeof(buf), "Mask positions         : %zu / %zu (%.2f%%)\n",
            masked.count, unmasked.count, mask_pct);
    out += buf;

    if (masked.count == 0) {
        std::snprintf(buf, sizeof(buf),
                "Final masked KLD       :           N/A             |  Final unmasked KLD       : %10.6lf ± %10.6lf\n",
                u_kld.first, u_kld.second);
        out += buf;
        std::snprintf(buf, sizeof(buf),
                "Masked PPL(Q)          :           N/A             |  Unmasked PPL(Q)          : %10.6lf ± %10.6lf\n",
                u_ppl, u_ppl_se);
        out += buf;
        std::snprintf(buf, sizeof(buf),
                "Masked PPL(base)       :           N/A             |  Unmasked PPL(base)       : %10.6lf ± %10.6lf\n",
                u_bppl, u_bppl_se);
        out += buf;
        std::snprintf(buf, sizeof(buf),
                "Masked Same top p      :           N/A             |  Unmasked Same top p      : %6.3lf ± %5.3lf %%\n",
                100.0 * u_top, 100.0 * u_top_se);
        out += buf;
        std::snprintf(buf, sizeof(buf),
                "Masked EAR full vocab  :           N/A             |  Unmasked EAR full vocab  : %10.6lf ± %10.6lf %%\n",
                100.0 * u_ear_full.first, 100.0 * u_ear_full.second);
        out += buf;
        std::snprintf(buf, sizeof(buf),
                "Masked EAR top%d renorm:           N/A             |  Unmasked EAR top%d renorm: %10.6lf ± %10.6lf %%\n",
                KLD_EAR_TOP_K, KLD_EAR_TOP_K, 100.0 * u_ear_topk.first, 100.0 * u_ear_topk.second);
        out += buf;
        return out;
    }

    const auto m_kld      = kld_mean_and_uncertainty(masked.sum_kld,      masked.sum_kld2,      masked.count);
    const auto m_log_ppl  = kld_mean_and_uncertainty(masked.sum_nll,      masked.sum_nll2,      masked.count);
    const double m_ppl    = exp(m_log_ppl.first);
    const double m_ppl_se = m_ppl * m_log_ppl.second;
    const auto m_log_bppl = kld_mean_and_uncertainty(masked.sum_nll_base, masked.sum_nll_base2, masked.count);
    const double m_bppl   = exp(m_log_bppl.first);
    const double m_bppl_se = m_bppl * m_log_bppl.second;
    const double m_top    = double(masked.n_same_top) / double(masked.count);
    const double m_top_se = masked.count > 1 ? sqrt(m_top * (1.0 - m_top) / (masked.count - 1)) : 0.0;
    const auto m_ear_full = kld_mean_and_uncertainty(masked.sum_ear_full, masked.sum_ear_full2, masked.count);
    const auto m_ear_topk = kld_mean_and_uncertainty(masked.sum_ear_topk, masked.sum_ear_topk2, masked.count);
    const double m_pf     = 1.0 - sqrt(std::max(m_kld.first, 0.0) / 2.0);
    const bool m_pchk     = m_ear_full.first + KLD_EAR_BASE_QUANT_TOL >= m_pf && m_ear_full.first <= 1.0 + KLD_EAR_BASE_QUANT_TOL;

    std::snprintf(buf, sizeof(buf),
            "Final masked KLD       : %10.6lf ± %10.6lf  |  Final unmasked KLD       : %10.6lf ± %10.6lf\n",
            m_kld.first, m_kld.second, u_kld.first, u_kld.second);
    out += buf;
    std::snprintf(buf, sizeof(buf),
            "Masked PPL(Q)          : %10.6lf ± %10.6lf  |  Unmasked PPL(Q)          : %10.6lf ± %10.6lf\n",
            m_ppl, m_ppl_se, u_ppl, u_ppl_se);
    out += buf;
    std::snprintf(buf, sizeof(buf),
            "Masked PPL(base)       : %10.6lf ± %10.6lf  |  Unmasked PPL(base)       : %10.6lf ± %10.6lf\n",
            m_bppl, m_bppl_se, u_bppl, u_bppl_se);
    out += buf;
    std::snprintf(buf, sizeof(buf),
            "Masked Same top p      : %6.3lf ± %5.3lf %%         |  Unmasked Same top p      : %6.3lf ± %5.3lf %%\n",
            100.0 * m_top, 100.0 * m_top_se, 100.0 * u_top, 100.0 * u_top_se);
    out += buf;
    std::snprintf(buf, sizeof(buf),
            "Masked EAR full vocab  : %10.6lf ± %10.6lf %% |  Unmasked EAR full vocab  : %10.6lf ± %10.6lf %%\n",
            100.0 * m_ear_full.first, 100.0 * m_ear_full.second, 100.0 * u_ear_full.first, 100.0 * u_ear_full.second);
    out += buf;
    std::snprintf(buf, sizeof(buf),
            "Masked EAR top%d renorm: %10.6lf ± %10.6lf %% |  Unmasked EAR top%d renorm: %10.6lf ± %10.6lf %%\n",
            KLD_EAR_TOP_K, 100.0 * m_ear_topk.first, 100.0 * m_ear_topk.second,
            KLD_EAR_TOP_K, 100.0 * u_ear_topk.first, 100.0 * u_ear_topk.second);
    out += buf;
    std::snprintf(buf, sizeof(buf),
            "Masked EAR Pinsker flr : %10.6lf %%              |  Unmasked EAR Pinsker flr : %10.6lf %%\n",
            100.0 * m_pf, 100.0 * u_pf);
    out += buf;
    std::snprintf(buf, sizeof(buf),
            "Masked EAR Pinsker chk : %-4s                      |  Unmasked EAR Pinsker chk : %s\n",
            m_pchk ? "pass" : "FAIL", u_pchk ? "pass" : "FAIL");
    out += buf;

    if (!masked_kld_values.empty()) {
        std::vector<float> sorted = masked_kld_values;
        std::sort(sorted.begin(), sorted.end());
        const float median = sorted.size() % 2 == 0
            ? 0.5f * (sorted[sorted.size() / 2] + sorted[sorted.size() / 2 - 1])
            : sorted[sorted.size() / 2];
        const float p95 = kld_percentile_sorted(sorted, 0.950f);
        std::snprintf(buf, sizeof(buf),
                "Masked Median KLD      : %10.6f  |  Masked 95.0%% KLD : %10.6f  |  Masked Max KLD : %10.6f\n",
                median, p95, sorted.back());
        out += buf;
    }

    return out;
}
