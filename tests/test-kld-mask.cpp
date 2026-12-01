// Unit test for tools/perplexity/kld-mask.h (per-token masked KLD / EAR for llama-perplexity --kl-divergence).
//
// Checks:
//   1. Mask file loader: raw uint8 bytes, JSON array (ints/bools), JSON object ({"mask": [...]}),
//      compact & delimited ASCII 0/1 text, UTF-8 BOM, and fail-closed rejection on malformed inputs.
//   2. All-ones mask reproduces unmasked KLD, EAR (full & top-K), PPL, p_diff, same_top BIT-EXACT (diff == 0.0),
//      both single-threaded and multi-threaded, and matches the unmasked (nullptr) code path bit-exact.
//   3. Zero-mask row exclusion: drastically altering logits on mask==0 positions changes unmasked KLD/EAR
//      while leaving masked KLD/EAR/NLL/same_top bit-exact unchanged (diff == 0.0).
//   4. Causal target-token alignment: step i (logits at first+i predicting tokens[first+i+1]) uses mask[first+i+1];
//      neighboring steps and context-prefix positions do not leak into masked accumulators.
//   5. All-zeros mask edge case formats cleanly without NaN/Inf.
//   6. Side-by-side formatted summary strings and CLI flags (--kld-mask / --kl-divergence-mask).

#include "arg.h"
#include "common.h"
#include "kld-mask.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        ++n_fail; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
    } \
} while (0)

// Same uint16 base-file encoding as tools/perplexity/perplexity.cpp log_softmax(..., uint16_t *, ...).
static inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

static void encode_base_record(int n_vocab, const float * logits, uint16_t * out_record) {
    float max_logit = logits[0];
    float min_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        max_logit = std::max(max_logit, logits[i]);
        min_logit = std::min(min_logit, logits[i]);
    }
    min_logit = std::max(min_logit, max_logit - 16.0f);
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += expf(logits[i] - max_logit);
    }
    const float log_sum_exp = log(sum_exp);
    const float min_log_prob = min_logit - max_logit - log_sum_exp;
    const float scale = (max_logit - min_logit) / 65535.f;
    float * d = (float *) out_record;
    d[0] = scale;
    d[1] = min_log_prob;
    uint16_t * codes = out_record + 4;
    if (scale != 0.0f) {
        const float inv_scale = 1.0f / scale;
        for (int i = 0; i < n_vocab; ++i) {
            codes[i] = logits[i] > min_logit ? (uint16_t) nearest_int(inv_scale * (logits[i] - min_logit)) : 0;
        }
    } else {
        std::memset(codes, 0, size_t(n_vocab) * sizeof(uint16_t));
    }
}

struct synthetic_kld_fixture {
    int n_ctx   = 64;
    int n_chunk = 5;
    int n_vocab = 256;
    int first   = 32;
    int n_tok   = 31; // n_ctx - 1 - first
    int nv      = 0;

    std::vector<int>      tokens;        // n_chunk * n_ctx
    std::vector<float>    q_logits;      // n_chunk * n_tok * n_vocab
    std::vector<uint16_t> base_records;  // n_chunk * n_tok * nv

    void build(uint32_t seed) {
        first = n_ctx / 2;
        n_tok = n_ctx - 1 - first;
        nv    = 2 * ((n_vocab + 1) / 2) + 4;

        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> tok_dist(0, n_vocab - 1);
        std::normal_distribution<float> base_dist(0.0f, 3.0f);
        std::normal_distribution<float> noise_dist(0.0f, 0.35f);

        tokens.resize(size_t(n_chunk) * n_ctx);
        for (int & t : tokens) {
            t = tok_dist(rng);
        }

        const size_t n_total = size_t(n_chunk) * n_tok;
        q_logits.resize(n_total * n_vocab);
        base_records.assign(n_total * nv, 0);

        std::vector<float> base_row(n_vocab);
        for (size_t r = 0; r < n_total; ++r) {
            for (int v = 0; v < n_vocab; ++v) {
                base_row[v] = base_dist(rng);
                q_logits[r * n_vocab + v] = base_row[v] + noise_dist(rng);
            }
            encode_base_record(n_vocab, base_row.data(), base_records.data() + r * nv);
        }
    }
};

static void test_mask_loader() {
    const std::vector<uint8_t> expected = {0, 1, 1, 0, 1, 0};
    std::vector<uint8_t> got;
    std::string err;
    std::string fmt;

    // Compact text
    CHECK(kld_load_mask_bytes("011010\n", got, err, &fmt) && got == expected && fmt == "text",
            "compact text parse failed: %s (fmt=%s)", err.c_str(), fmt.c_str());

    // Delimited text
    CHECK(kld_load_mask_bytes(" 0 1, 1\t0\r\n1,0 \n", got, err, &fmt) && got == expected && fmt == "text",
            "delimited text parse failed: %s", err.c_str());

    // UTF-8 BOM + text
    CHECK(kld_load_mask_bytes(std::string("\xEF\xBB\xBF") + "011010", got, err, &fmt) && got == expected && fmt == "text",
            "BOM text parse failed: %s", err.c_str());

    // JSON array (mixed ints and booleans)
    CHECK(kld_load_mask_bytes(" [ 0, 1, true, false, 1, 0 ]\n", got, err, &fmt) && got == expected && fmt == "json-array",
            "json-array parse failed: %s (fmt=%s)", err.c_str(), fmt.c_str());

    // JSON object with extra metadata
    const std::string json_obj =
        "{\"model\":\"qwen\\\"test\",\"count\":6,\"frac\":-1.5e+2,\"flags\":[true,false,null],"
        "\"nested\":{\"k\":\"v\\n\"},\"mask\":[0,1,true,false,1,0],\"ok\":true}\n";
    CHECK(kld_load_mask_bytes(json_obj, got, err, &fmt) && got == expected && fmt == "json-object",
            "json-object parse failed: %s (fmt=%s)", err.c_str(), fmt.c_str());

    // Raw uint8 bytes
    std::string raw(expected.begin(), expected.end());
    CHECK(kld_load_mask_bytes(raw, got, err, &fmt) && got == expected && fmt == "raw-bytes",
            "raw-bytes parse failed: %s (fmt=%s)", err.c_str(), fmt.c_str());

    // Single-byte raw masks
    CHECK(kld_load_mask_bytes(std::string(1, '\x00'), got, err, &fmt) && got == std::vector<uint8_t>({0}) && fmt == "raw-bytes",
            "single-byte 0x00 parse failed: %s", err.c_str());
    CHECK(kld_load_mask_bytes(std::string(1, '\x01'), got, err, &fmt) && got == std::vector<uint8_t>({1}) && fmt == "raw-bytes",
            "single-byte 0x01 parse failed: %s", err.c_str());

    // File round-trip via /tmp
    const std::string tmp_path = "/tmp/test-kld-mask-loader.json";
    {
        std::ofstream out(tmp_path, std::ios::binary);
        out << json_obj;
    }
    CHECK(kld_load_mask_file(tmp_path, got, err, &fmt) && got == expected && fmt == "json-object",
            "file loader failed: %s", err.c_str());
    std::remove(tmp_path.c_str());

    // Fail-closed malformed cases
    const std::vector<std::string> bad_inputs = {
        "",
        "   \t\r\n ",
        "01201",
        "hello world",
        std::string("\x00\x01\x02", 3),
        std::string("\x00" "1", 2),
        "[]",
        "[0, 2]",
        "[0, -1]",
        "[0, 10]",
        "[0, 0.5]",
        "[0, \"1\"]",
        "[0, null]",
        "[0, 1,]",
        "[0, 1] trailing",
        "{}",
        "{\"other\": [0, 1]}",
        "{\"mask\": [0, 1], \"mask\": [1, 0]}",
        "{\"mask\": \"0101\"}",
        "{\"mask\": [0, 1]} trailing",
    };
    for (size_t idx = 0; idx < bad_inputs.size(); ++idx) {
        const bool ok = kld_load_mask_bytes(bad_inputs[idx], got, err);
        CHECK(!ok && !err.empty(), "bad_inputs[%zu] unexpectedly succeeded", idx);
    }

    CHECK(!kld_load_mask_file("/tmp/nonexistent-kld-mask-file-20261201.bin", got, err) && !err.empty(),
            "missing file unexpectedly succeeded");
}

static void check_results_bit_exact(const kl_divergence_result & a, const kl_divergence_result & b, const char * label) {
    CHECK(a.count == b.count, "%s: count %zu != %zu", label, a.count, b.count);
    CHECK(a.n_same_top == b.n_same_top, "%s: n_same_top %zu != %zu", label, a.n_same_top, b.n_same_top);
    CHECK(a.sum_kld == b.sum_kld, "%s: sum_kld diff=%.17g", label, a.sum_kld - b.sum_kld);
    CHECK(a.sum_kld2 == b.sum_kld2, "%s: sum_kld2 diff=%.17g", label, a.sum_kld2 - b.sum_kld2);
    CHECK(a.sum_ear_full == b.sum_ear_full, "%s: sum_ear_full diff=%.17g", label, a.sum_ear_full - b.sum_ear_full);
    CHECK(a.sum_ear_full2 == b.sum_ear_full2, "%s: sum_ear_full2 diff=%.17g", label, a.sum_ear_full2 - b.sum_ear_full2);
    CHECK(a.sum_ear_topk == b.sum_ear_topk, "%s: sum_ear_topk diff=%.17g", label, a.sum_ear_topk - b.sum_ear_topk);
    CHECK(a.sum_ear_topk2 == b.sum_ear_topk2, "%s: sum_ear_topk2 diff=%.17g", label, a.sum_ear_topk2 - b.sum_ear_topk2);
    CHECK(a.sum_nll == b.sum_nll, "%s: sum_nll diff=%.17g", label, a.sum_nll - b.sum_nll);
    CHECK(a.sum_nll2 == b.sum_nll2, "%s: sum_nll2 diff=%.17g", label, a.sum_nll2 - b.sum_nll2);
    CHECK(a.sum_nll_base == b.sum_nll_base, "%s: sum_nll_base diff=%.17g", label, a.sum_nll_base - b.sum_nll_base);
    CHECK(a.sum_nll_base2 == b.sum_nll_base2, "%s: sum_nll_base2 diff=%.17g", label, a.sum_nll_base2 - b.sum_nll_base2);
    CHECK(a.sum_nll_nll_base == b.sum_nll_nll_base, "%s: sum_nll_nll_base diff=%.17g", label, a.sum_nll_nll_base - b.sum_nll_nll_base);
    CHECK(a.sum_p_diff == b.sum_p_diff, "%s: sum_p_diff diff=%.17g", label, a.sum_p_diff - b.sum_p_diff);
    CHECK(a.sum_p_diff2 == b.sum_p_diff2, "%s: sum_p_diff2 diff=%.17g", label, a.sum_p_diff2 - b.sum_p_diff2);
    CHECK(a.sum_p_diff4 == b.sum_p_diff4, "%s: sum_p_diff4 diff=%.17g", label, a.sum_p_diff4 - b.sum_p_diff4);
    CHECK(a.max_p_diff == b.max_p_diff, "%s: max_p_diff diff=%.17g", label, (double) (a.max_p_diff - b.max_p_diff));
}

static void run_fixture(
        const synthetic_kld_fixture & fx,
        const std::vector<float> & q_logits,
        const std::vector<uint8_t> * mask,
        size_t n_workers,
        kl_divergence_result & out_unmasked,
        kl_divergence_result * out_masked,
        std::vector<float> & out_kld_vals,
        std::vector<float> * out_masked_kld_vals) {
    out_unmasked = {};
    if (out_masked != nullptr) {
        *out_masked = {};
    }
    const size_t n_total = size_t(fx.n_chunk) * fx.n_tok;
    out_kld_vals.assign(n_total, 0.0f);
    std::vector<float> p_diff_vals(n_total, 0.0f);
    if (out_masked_kld_vals != nullptr) {
        out_masked_kld_vals->clear();
    }

    std::vector<std::thread> workers(n_workers);
    for (int c = 0; c < fx.n_chunk; ++c) {
        const size_t row_off = size_t(c) * fx.n_tok;
        const size_t tok_off = size_t(c) * fx.n_ctx + fx.first;
        const uint8_t * chunk_mask = (mask != nullptr) ? (mask->data() + tok_off) : nullptr;
        kld_accumulate_chunk(
                fx.n_vocab,
                q_logits.data() + row_off * fx.n_vocab,
                fx.tokens.data() + tok_off,
                fx.n_tok,
                workers,
                fx.base_records.data() + row_off * fx.nv,
                out_unmasked,
                out_kld_vals.data() + row_off,
                p_diff_vals.data() + row_off,
                chunk_mask,
                out_masked);
        if (chunk_mask != nullptr && out_masked_kld_vals != nullptr) {
            for (int t = 0; t < fx.n_tok; ++t) {
                if (chunk_mask[t + 1] != 0) {
                    out_masked_kld_vals->push_back(out_kld_vals[row_off + t]);
                }
            }
        }
    }
}

static void test_all_ones_bit_exact(const synthetic_kld_fixture & fx) {
    const std::vector<uint8_t> all_ones(size_t(fx.n_chunk) * fx.n_ctx, 1);

    // 1. Single-threaded: all-ones mask vs unmasked (same pass) AND vs nullptr baseline pass
    kl_divergence_result base_unmasked, st_unmasked, st_masked;
    std::vector<float> base_vals, st_vals, st_mvals;
    run_fixture(fx, fx.q_logits, nullptr,   0, base_unmasked, nullptr,    base_vals, nullptr);
    run_fixture(fx, fx.q_logits, &all_ones, 0, st_unmasked,   &st_masked, st_vals,   &st_mvals);

    CHECK(base_unmasked.count == size_t(fx.n_chunk * fx.n_tok), "unexpected total count %zu", base_unmasked.count);
    check_results_bit_exact(st_unmasked, base_unmasked, "all-ones ST unmasked vs no-mask baseline");
    check_results_bit_exact(st_masked,   st_unmasked,   "all-ones ST masked vs unmasked");
    CHECK(st_mvals == st_vals, "all-ones masked_kld_values vector mismatch");

    const double mean_kld_diff  = (st_masked.sum_kld / st_masked.count) - (st_unmasked.sum_kld / st_unmasked.count);
    const double mean_ear_diff  = (st_masked.sum_ear_full / st_masked.count) - (st_unmasked.sum_ear_full / st_unmasked.count);
    const double mean_eark_diff = (st_masked.sum_ear_topk / st_masked.count) - (st_unmasked.sum_ear_topk / st_unmasked.count);
    CHECK(mean_kld_diff == 0.0,  "all-ones mean KLD diff=%.17g != 0.0", mean_kld_diff);
    CHECK(mean_ear_diff == 0.0,  "all-ones mean EAR full diff=%.17g != 0.0", mean_ear_diff);
    CHECK(mean_eark_diff == 0.0, "all-ones mean EAR topk diff=%.17g != 0.0", mean_eark_diff);

    // Formatted summary for all-ones mask has identical left/right KLD & EAR columns
    const std::string summary = kld_format_masked_summary(st_masked, st_unmasked, st_mvals);
    CHECK(summary.find("Mask positions         : 155 / 155 (100.00%)") != std::string::npos,
            "all-ones summary missing exact position count:\n%s", summary.c_str());
    CHECK(summary.find("Final masked KLD") != std::string::npos &&
          summary.find("Final unmasked KLD") != std::string::npos,
            "summary missing Final masked/unmasked KLD headers:\n%s", summary.c_str());
    CHECK(summary.find("Masked EAR full vocab") != std::string::npos &&
          summary.find("Unmasked EAR full vocab") != std::string::npos,
            "summary missing Masked/Unmasked EAR full vocab:\n%s", summary.c_str());
    CHECK(summary.find("Masked EAR top10 renorm") != std::string::npos &&
          summary.find("Unmasked EAR top10 renorm") != std::string::npos,
            "summary missing Masked/Unmasked EAR top10:\n%s", summary.c_str());

    // Verify masked == unmasked numbers on the formatted side-by-side line
    auto extract_side_by_side = [&](const std::string & prefix_l, const std::string & prefix_r) {
        const size_t pl = summary.find(prefix_l);
        CHECK(pl != std::string::npos, "missing %s", prefix_l.c_str());
        if (pl == std::string::npos) return;
        const size_t nl = summary.find('\n', pl);
        const std::string line = summary.substr(pl, nl - pl);
        const size_t bar = line.find('|');
        CHECK(bar != std::string::npos, "missing '|' in %s", line.c_str());
        const size_t vl = line.find(':');
        const size_t vr = line.find(':', bar);
        auto trim = [](std::string s) {
            while (!s.empty() && s.front() == ' ') s.erase(s.begin());
            while (!s.empty() && s.back()  == ' ') s.pop_back();
            return s;
        };
        const std::string left_val  = trim(line.substr(vl + 1, bar - (vl + 1)));
        const std::string right_val = trim(line.substr(vr + 1));
        CHECK(left_val == right_val, "%s vs %s mismatch: '%s' != '%s'",
                prefix_l.c_str(), prefix_r.c_str(), left_val.c_str(), right_val.c_str());
    };
    extract_side_by_side("Final masked KLD",        "Final unmasked KLD");
    extract_side_by_side("Masked EAR full vocab",   "Unmasked EAR full vocab");
    extract_side_by_side("Masked EAR top10 renorm", "Unmasked EAR top10 renorm");

    // 2. Multi-threaded (3 worker threads + main thread = 4 threads):
    //    local_kld and local_kld_masked accumulate and merge in lockstep -> still BIT-EXACT!
    kl_divergence_result mt_unmasked, mt_masked;
    std::vector<float> mt_vals, mt_mvals;
    run_fixture(fx, fx.q_logits, &all_ones, 3, mt_unmasked, &mt_masked, mt_vals, &mt_mvals);
    check_results_bit_exact(mt_masked, mt_unmasked, "all-ones MT(4T) masked vs unmasked");
}

static void test_zero_mask_exclusion(const synthetic_kld_fixture & fx) {
    // Agent-trace-style alternating spans (user/tool = 0, model-written = 1)
    std::vector<uint8_t> mask(size_t(fx.n_chunk) * fx.n_ctx, 0);
    size_t expected_masked = 0;
    for (int c = 0; c < fx.n_chunk; ++c) {
        for (int p = 0; p < fx.n_ctx; ++p) {
            // Alternate 7-token user spans and 5-token assistant spans, shifted per chunk
            const uint8_t m = ((p + c * 3) % 12) >= 7 ? 1 : 0;
            mask[size_t(c) * fx.n_ctx + p] = m;
            if (p >= fx.first + 1 && m == 1) {
                ++expected_masked;
            }
        }
    }
    CHECK(expected_masked > 0 && expected_masked < size_t(fx.n_chunk * fx.n_tok),
            "bad synthetic partial mask count %zu", expected_masked);

    kl_divergence_result u_orig, m_orig;
    std::vector<float> vals_orig, mvals_orig;
    run_fixture(fx, fx.q_logits, &mask, 0, u_orig, &m_orig, vals_orig, &mvals_orig);
    CHECK(m_orig.count == expected_masked, "masked count %zu != expected %zu", m_orig.count, expected_masked);
    CHECK(mvals_orig.size() == expected_masked, "masked_kld_values size %zu != %zu", mvals_orig.size(), expected_masked);

    // Perturb logits heavily on EVERY scored position where target mask == 0
    std::vector<float> q_perturbed = fx.q_logits;
    size_t n_perturbed_rows = 0;
    for (int c = 0; c < fx.n_chunk; ++c) {
        for (int i = 0; i < fx.n_tok; ++i) {
            const size_t target_idx = size_t(c) * fx.n_ctx + fx.first + i + 1;
            if (mask[target_idx] == 0) {
                ++n_perturbed_rows;
                const size_t row = (size_t(c) * fx.n_tok + i) * fx.n_vocab;
                for (int v = 0; v < fx.n_vocab; ++v) {
                    q_perturbed[row + v] = -q_perturbed[row + v];
                }
                q_perturbed[row + ((i * 17 + 5) % fx.n_vocab)] += 25.0f;
            }
        }
    }
    CHECK(n_perturbed_rows == size_t(fx.n_chunk * fx.n_tok) - expected_masked, "perturbed row count mismatch");

    kl_divergence_result u_pert, m_pert;
    std::vector<float> vals_pert, mvals_pert;
    run_fixture(fx, q_perturbed, &mask, 0, u_pert, &m_pert, vals_pert, &mvals_pert);

    // Masked accumulators MUST be 100% bit-exact invariant (diff == 0.0)!
    check_results_bit_exact(m_pert, m_orig, "zero-mask perturbation masked invariance (ST)");
    CHECK(mvals_pert == mvals_orig, "masked_kld_values changed under mask==0 perturbation");

    // Unmasked accumulators MUST change significantly!
    const double u_kld_before = u_orig.sum_kld / u_orig.count;
    const double u_kld_after  = u_pert.sum_kld / u_pert.count;
    const double u_ear_before = u_orig.sum_ear_full / u_orig.count;
    const double u_ear_after  = u_pert.sum_ear_full / u_pert.count;
    CHECK(std::fabs(u_kld_after - u_kld_before) > 1.0,
            "expected large unmasked KLD change, got %.6f -> %.6f", u_kld_before, u_kld_after);
    CHECK(std::fabs(u_ear_after - u_ear_before) > 0.1,
            "expected large unmasked EAR change, got %.6f -> %.6f", u_ear_before, u_ear_after);

    // Direct manual oracle over ONLY mask==1 positions:
    // - Per-chunk reduction matches m_orig bit-exact (diff == 0.0)
    // - Flat reduction across all chunks matches within 1e-12
    kl_divergence_result oracle_chunked;
    kl_divergence_result oracle_flat;
    for (int c = 0; c < fx.n_chunk; ++c) {
        kl_divergence_result chunk_oracle;
        for (int i = 0; i < fx.n_tok; ++i) {
            const size_t target_idx = size_t(c) * fx.n_ctx + fx.first + i + 1;
            if (mask[target_idx] != 0) {
                const size_t r = size_t(c) * fx.n_tok + i;
                const kld_position_metrics pos_m = kld_eval_position(
                        fx.n_vocab,
                        fx.q_logits.data() + r * fx.n_vocab,
                        fx.base_records.data() + r * fx.nv,
                        fx.tokens[target_idx]);
                kld_result_add(chunk_oracle, pos_m);
                kld_result_add(oracle_flat,  pos_m);
            }
        }
        kld_result_merge(oracle_chunked, chunk_oracle);
    }
    check_results_bit_exact(m_orig, oracle_chunked, "partial mask vs chunked manual oracle");
    CHECK(std::fabs(m_orig.sum_kld - oracle_flat.sum_kld) < 1e-12,
            "partial mask vs flat oracle sum_kld diff=%.17g", m_orig.sum_kld - oracle_flat.sum_kld);
    CHECK(std::fabs(m_orig.sum_ear_full - oracle_flat.sum_ear_full) < 1e-12,
            "partial mask vs flat oracle sum_ear_full diff=%.17g", m_orig.sum_ear_full - oracle_flat.sum_ear_full);
    CHECK(std::fabs(m_orig.sum_ear_topk - oracle_flat.sum_ear_topk) < 1e-12,
            "partial mask vs flat oracle sum_ear_topk diff=%.17g", m_orig.sum_ear_topk - oracle_flat.sum_ear_topk);

    // Multi-threaded zero-mask perturbation invariance
    kl_divergence_result u_pert_mt, m_pert_mt;
    std::vector<float> vals_pert_mt, mvals_pert_mt;
    run_fixture(fx, q_perturbed, &mask, 3, u_pert_mt, &m_pert_mt, vals_pert_mt, &mvals_pert_mt);
    CHECK(m_pert_mt.count == m_orig.count && m_pert_mt.n_same_top == m_orig.n_same_top,
            "MT zero-mask perturbation count/same_top mismatch");
    CHECK(std::fabs(m_pert_mt.sum_kld - m_orig.sum_kld) < 1e-12,
            "MT zero-mask perturbation sum_kld diff=%.17g", m_pert_mt.sum_kld - m_orig.sum_kld);
    CHECK(std::fabs(m_pert_mt.sum_ear_full - m_orig.sum_ear_full) < 1e-12,
            "MT zero-mask perturbation sum_ear_full diff=%.17g", m_pert_mt.sum_ear_full - m_orig.sum_ear_full);
    CHECK(std::fabs(m_pert_mt.sum_ear_topk - m_orig.sum_ear_topk) < 1e-12,
            "MT zero-mask perturbation sum_ear_topk diff=%.17g", m_pert_mt.sum_ear_topk - m_orig.sum_ear_topk);
}

static void test_target_position_alignment() {
    synthetic_kld_fixture fx;
    fx.n_ctx   = 16;
    fx.n_chunk = 1;
    fx.n_vocab = 64;
    fx.build(20261202);
    // first = 8, n_tok = 7; step i predicts target index first + i + 1 in [9 .. 15]

    // Case A: ONLY mask[first + 3] = 1 -> step i = 2 ONLY
    std::vector<uint8_t> mask(fx.n_ctx, 0);
    mask[fx.first + 3] = 1;

    kl_divergence_result u, m;
    std::vector<float> vals, mvals;
    run_fixture(fx, fx.q_logits, &mask, 0, u, &m, vals, &mvals);

    const kld_position_metrics step2 = kld_eval_position(
            fx.n_vocab,
            fx.q_logits.data() + size_t(2) * fx.n_vocab,
            fx.base_records.data() + size_t(2) * fx.nv,
            fx.tokens[fx.first + 3]);
    CHECK(m.count == 1, "alignment: expected count=1, got %zu", m.count);
    CHECK(m.sum_kld == step2.kld, "alignment: sum_kld %.17g != step2 %.17g", m.sum_kld, step2.kld);
    CHECK(m.sum_ear_full == step2.ear.full, "alignment: ear_full mismatch");
    CHECK(m.sum_ear_topk == step2.ear.topk, "alignment: ear_topk mismatch");

    // Perturb neighbors i=1 (target first+2) and i=3 (target first+4) -> masked unchanged
    std::vector<float> q_nbr = fx.q_logits;
    q_nbr[size_t(1) * fx.n_vocab + 0] += 30.0f;
    q_nbr[size_t(3) * fx.n_vocab + 1] += 30.0f;
    kl_divergence_result u_nbr, m_nbr;
    std::vector<float> vals_nbr, mvals_nbr;
    run_fixture(fx, q_nbr, &mask, 0, u_nbr, &m_nbr, vals_nbr, &mvals_nbr);
    check_results_bit_exact(m_nbr, m, "alignment: neighbor perturbation invariance");
    CHECK(u_nbr.sum_kld != u.sum_kld, "alignment: neighbor perturbation should change unmasked KLD");

    // Perturb i=2 -> masked MUST change
    std::vector<float> q_hit = fx.q_logits;
    q_hit[size_t(2) * fx.n_vocab + 0] += 30.0f;
    kl_divergence_result u_hit, m_hit;
    std::vector<float> vals_hit, mvals_hit;
    run_fixture(fx, q_hit, &mask, 0, u_hit, &m_hit, vals_hit, &mvals_hit);
    CHECK(m_hit.sum_kld != m.sum_kld, "alignment: target step i=2 perturbation must change masked KLD");

    // Case B: mask set ONLY in context prefix [0 .. first] -> 0 scored masked positions
    std::vector<uint8_t> prefix_only(fx.n_ctx, 0);
    for (int p = 0; p <= fx.first; ++p) {
        prefix_only[p] = 1;
    }
    kl_divergence_result u_pre, m_pre;
    std::vector<float> vals_pre, mvals_pre;
    run_fixture(fx, fx.q_logits, &prefix_only, 0, u_pre, &m_pre, vals_pre, &mvals_pre);
    CHECK(m_pre.count == 0, "alignment: prefix-only mask should yield 0 masked scored tokens, got %zu", m_pre.count);
}

static void test_all_zeros_edge_case(const synthetic_kld_fixture & fx) {
    const std::vector<uint8_t> all_zeros(size_t(fx.n_chunk) * fx.n_ctx, 0);
    kl_divergence_result u, m;
    std::vector<float> vals, mvals;
    run_fixture(fx, fx.q_logits, &all_zeros, 0, u, &m, vals, &mvals);
    CHECK(m.count == 0, "all-zeros count %zu != 0", m.count);
    CHECK(mvals.empty(), "all-zeros masked_kld_values not empty");

    const std::string summary = kld_format_masked_summary(m, u, mvals);
    CHECK(summary.find("Mask positions         : 0 / 155 (0.00%)") != std::string::npos,
            "all-zeros summary missing 0 / 155:\n%s", summary.c_str());
    CHECK(summary.find("Final masked KLD       :           N/A") != std::string::npos,
            "all-zeros summary missing N/A:\n%s", summary.c_str());
    CHECK(summary.find("nan") == std::string::npos && summary.find("NaN") == std::string::npos &&
          summary.find("inf") == std::string::npos && summary.find("Inf") == std::string::npos,
            "all-zeros summary contains NaN/Inf:\n%s", summary.c_str());
}

static void test_cli_flags() {
    {
        common_params params;
        char arg0[] = "llama-perplexity";
        char arg1[] = "-m";
        char arg2[] = "dummy.gguf";
        char arg3[] = "--kl-divergence";
        char * argv[] = { arg0, arg1, arg2, arg3 };
        CHECK(common_params_parse(4, argv, params, LLAMA_EXAMPLE_PERPLEXITY), "parse without mask failed");
        CHECK(params.kl_divergence && params.kld_mask_file.empty(), "default kld_mask_file should be empty");
    }
    {
        common_params params;
        char arg0[] = "llama-perplexity";
        char arg1[] = "-m";
        char arg2[] = "dummy.gguf";
        char arg3[] = "--kl-divergence";
        char arg4[] = "--kld-mask";
        char arg5[] = "/tmp/mask_a.txt";
        char * argv[] = { arg0, arg1, arg2, arg3, arg4, arg5 };
        CHECK(common_params_parse(6, argv, params, LLAMA_EXAMPLE_PERPLEXITY), "parse --kld-mask failed");
        CHECK(params.kld_mask_file == "/tmp/mask_a.txt", "got '%s'", params.kld_mask_file.c_str());
    }
    {
        common_params params;
        char arg0[] = "llama-perplexity";
        char arg1[] = "-m";
        char arg2[] = "dummy.gguf";
        char arg3[] = "--kl-divergence";
        char arg4[] = "--kl-divergence-mask";
        char arg5[] = "/tmp/mask_b.json";
        char * argv[] = { arg0, arg1, arg2, arg3, arg4, arg5 };
        CHECK(common_params_parse(6, argv, params, LLAMA_EXAMPLE_PERPLEXITY), "parse --kl-divergence-mask failed");
        CHECK(params.kld_mask_file == "/tmp/mask_b.json", "got '%s'", params.kld_mask_file.c_str());
    }
}

int main() {
    test_mask_loader();

    synthetic_kld_fixture fx;
    fx.build(20261201);

    test_all_ones_bit_exact(fx);
    test_zero_mask_exclusion(fx);
    test_target_position_alignment();
    test_all_zeros_edge_case(fx);
    test_cli_flags();

    if (n_fail != 0) {
        fprintf(stderr, "test-kld-mask: %d check(s) failed\n", n_fail);
        return 1;
    }
    printf("test-kld-mask: all checks passed\n");
    return 0;
}
