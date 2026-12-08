// CAFE-4: recurrent-state rollback check for an MTP verify batch.
//
// Three matched trials (target snapshot mode off / observe / fault): prefill, MTP draft, verify [boundary, draft],
// strict partial accept, seq_rm of the rejected suffix, replay of the correction token. The replayed logits are
// compared with cold decodes of the same prefix. The acceptance is capped at half the draft so that there is always
// a rejected suffix: this is not an acceptance-rate measurement.
//
// exit code: 0 PASS, 1 injected fault detected (--fault-inject / --fail-on-fault), 2 UNKNOWN or gate failure

#include "llama.h"
#include "llama-ext.h"
#include "speculative.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct options {
    std::string model;
    std::string prompt = "Explain how a jet engine works in three sentences.";
    std::string draft_mode = "auto"; // auto | mtp | forced
    int  gpu_layers = 0;
    int  threads    = 4;
    int  width      = 3;
    bool fail_on_fault = false;
};

using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

static int top(llama_context * ctx, int n_vocab, int i, int exclude = -1) {
    const float * p = llama_get_logits_ith(ctx, i);
    if (!p) {
        return -1;
    }
    int best = exclude == 0 ? 1 : 0;
    for (int j = 0; j < n_vocab; ++j) {
        if (!std::isfinite(p[j])) {
            return -1;
        }
        if (j != exclude && p[j] > p[best]) {
            best = j;
        }
    }
    return best;
}

// decode on sequence 0 with all outputs; also feed the speculative state if given
static bool decode(llama_context * ctx, const llama_tokens & tokens, int pos, common_speculative * spec = nullptr) {
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    batch.n_tokens = (int32_t) tokens.size();
    for (int i = 0; i < batch.n_tokens; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = pos + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = true;
    }
    const bool ok = !tokens.empty() && llama_decode(ctx, batch) == 0 && (!spec || common_speculative_process(spec, batch));
    llama_batch_free(batch);
    return ok;
}

static bool get_logits(llama_context * ctx, int n_vocab, std::vector<float> & out) {
    const float * p = llama_get_logits_ith(ctx, -1);
    if (!p) {
        return false;
    }
    out.assign(p, p + n_vocab);
    return std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); });
}

static uint64_t fnv1a(const std::vector<float> & values) {
    uint64_t hash = 14695981039346656037ULL;
    for (const float value : values) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (bits >> shift) & 255U;
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float result = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        result = std::max(result, std::fabs(a[i] - b[i]));
    }
    return result;
}

struct observation {
    const char * stage = "init"; // "ok" when the trial completed
    const char * source = "mtp";
    int accepted = 0;
    int sampled  = -1;
    llama_tokens draft;
    llama_tokens prefix;
    uint64_t selected = 0;
    uint64_t faulted  = 0;
    std::vector<float> logits;  // after rollback and replay
    std::vector<float> oracle;  // cold, token by token
    std::vector<float> batched; // cold, prompt + kept batch + correction
};

static llama_context_params context_params(const options & opt) {
    auto cparams = llama_context_default_params();
    cparams.n_ctx           = 512;
    cparams.n_batch         = 128;
    cparams.n_ubatch        = 128;
    cparams.n_threads       = opt.threads;
    cparams.n_threads_batch = opt.threads;
    return cparams;
}

static observation trial(llama_model * model, const options & opt, const llama_tokens & prompt, int mode) {
    observation o;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int width   = opt.width;
    const int n_past  = (int) prompt.size();

#define CHECK(cond, name) do { o.stage = name; if (!(cond)) { return o; } } while (0)

    auto cparams = context_params(opt);
    cparams.n_rs_seq = std::max(8, width + 1);
    context_ptr ctx(llama_init_from_model(model, cparams), llama_free);
    CHECK(ctx && llama_n_rs_seq(ctx.get()) >= cparams.n_rs_seq, "target-context");

    common_params params;
    params.n_ctx    = cparams.n_ctx;
    params.n_batch  = cparams.n_batch;
    params.n_ubatch = cparams.n_ubatch;
    params.cpuparams.n_threads       = opt.threads;
    params.cpuparams_batch.n_threads = opt.threads;
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.speculative.draft.n_max            = width;
    params.speculative.draft.backend_sampling = false;
    params.speculative.draft.cpuparams.n_threads       = opt.threads;
    params.speculative.draft.cpuparams_batch.n_threads = opt.threads;

    auto dft = common_speculative_init_from_params(params, model, ctx.get());
    CHECK(dft && dft->context(), "draft-context");
    // a mutation cannot be attributed to the target if the draft state aliases it
    CHECK(llama_get_memory(dft->context()) != llama_get_memory(ctx.get()), "draft-target-alias");
    params.speculative.draft.ctx_tgt = ctx.get();
    params.speculative.draft.ctx_dft = dft->context();
    common_speculative_ptr spec(common_speculative_init(params.speculative, 1));
    CHECK(spec && common_speculative_need_embd_nextn(spec.get()), "speculative-init");

    CHECK(llama_cafe4_target_configure(ctx.get(), 0), "target-configure");
    CHECK(decode(ctx.get(), prompt, 0, spec.get()), "prompt");
    common_speculative_begin(spec.get(), 0, prompt);
    const int boundary = top(ctx.get(), n_vocab, -1);
    CHECK(boundary >= 0, "boundary");

    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
    dp = {};
    dp.drafting = true;
    dp.n_max    = width;
    dp.n_past   = n_past;
    dp.id_last  = boundary;
    dp.prompt   = &prompt;
    dp.result   = &o.draft;
    common_speculative_draft(spec.get());
    CHECK((int) o.draft.size() <= width, "draft");

    // the draft memory holds the proposed suffix: rewind it before the verify batch (as server-context does)
    CHECK(llama_memory_seq_rm(llama_get_memory(dft->context()), 0, n_past, -1), "draft-rewind");

    // Use the MTP draft if its first token is what a cold greedy target predicts. Otherwise build a draft of
    // `width` tokens: greedy continuation, with the runner-up at position width/2 to force a rejection there.
    if (opt.draft_mode != "mtp") {
        context_ptr probe(llama_init_from_model(model, context_params(opt)), llama_free);
        CHECK(probe && decode(probe.get(), prompt, 0) && decode(probe.get(), { boundary }, n_past), "probe");
        const bool usable = o.draft.size() >= 2 && o.draft[0] == top(probe.get(), n_vocab, -1);
        if (opt.draft_mode == "forced" || !usable) {
            o.source = "forced";
            o.draft.clear();
            for (int i = 0; i < width; ++i) {
                const int best = top(probe.get(), n_vocab, -1);
                const int next = i == width/2 ? top(probe.get(), n_vocab, -1, best) : best;
                CHECK(best >= 0 && next >= 0, "probe-logits");
                o.draft.push_back(next);
                CHECK(decode(probe.get(), { next }, n_past + 1 + i), "probe-decode");
            }
        }
    }
    CHECK(o.draft.size() >= 2, "draft-too-short");

    llama_tokens verify { boundary };
    verify.insert(verify.end(), o.draft.begin(), o.draft.end());
    CHECK(decode(ctx.get(), verify, n_past, spec.get()), "verify");
    int natural = 0;
    while (natural < (int) o.draft.size() && top(ctx.get(), n_vocab, natural) == o.draft[natural]) {
        ++natural;
    }
    o.accepted = std::min(natural, (int) o.draft.size()/2);
    CHECK(o.accepted >= 1 && o.accepted < (int) o.draft.size(), "strict-partial-acceptance");
    o.sampled = top(ctx.get(), n_vocab, o.accepted);
    CHECK(o.sampled >= 0, "correction-logits");

    const int keep = n_past + 1 + o.accepted;
    common_speculative_accept(spec.get(), 0, (uint16_t) o.accepted);
    // the intervention applies to the rollback only
    CHECK(llama_cafe4_target_configure(ctx.get(), mode), "rollback-configure");
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, keep, -1), "target-rollback");
    CHECK(llama_memory_seq_rm(llama_get_memory(dft->context()), 0, keep, -1), "draft-rollback");
    CHECK(decode(ctx.get(), { o.sampled }, keep, spec.get()), "replay");
    CHECK(llama_cafe4_target_counts(ctx.get(), &o.selected, &o.faulted), "counts");
    CHECK(mode == 0 ? (!o.selected && !o.faulted) : (o.selected && (mode == 1 ? !o.faulted : o.faulted > 0)), "mode-counts");
    CHECK(get_logits(ctx.get(), n_vocab, o.logits), "replay-logits");

    o.prefix = prompt;
    o.prefix.push_back(boundary);
    o.prefix.insert(o.prefix.end(), o.draft.begin(), o.draft.begin() + o.accepted);
    o.prefix.push_back(o.sampled);

    context_ptr oracle(llama_init_from_model(model, context_params(opt)), llama_free);
    CHECK(oracle, "oracle-context");
    for (size_t i = 0; i < o.prefix.size(); ++i) {
        CHECK(decode(oracle.get(), { o.prefix[i] }, (int) i), "oracle-decode");
    }
    CHECK(get_logits(oracle.get(), n_vocab, o.oracle), "oracle-logits");

    // the correction is decoded on its own, as in the replay
    context_ptr batched(llama_init_from_model(model, context_params(opt)), llama_free);
    CHECK(batched && decode(batched.get(), prompt, 0), "batched-prompt");
    CHECK(decode(batched.get(), llama_tokens(o.prefix.begin() + n_past, o.prefix.end() - 1), n_past), "batched-kept");
    CHECK(decode(batched.get(), { o.sampled }, keep) && get_logits(batched.get(), n_vocab, o.batched), "batched-correction");
#undef CHECK

    o.stage = "ok";
    return o;
}

static bool parse_int(const char * text, int min, int max, int & out) {
    char * end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end || value < min || value > max) {
        return false;
    }
    out = (int) value;
    return true;
}

static bool parse(int argc, char ** argv, options & opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--fault-inject" || arg == "--fault-injection" || arg == "--fail-on-fault") {
            opt.fail_on_fault = true;
            continue;
        }
        if (++i == argc) {
            return false;
        }
        bool ok = true;
        if      (arg == "-m")             { opt.model = argv[i]; }
        else if (arg == "-p")             { opt.prompt = argv[i]; }
        else if (arg == "-ngl")           { ok = parse_int(argv[i], 0, 999, opt.gpu_layers); }
        else if (arg == "-t")             { ok = parse_int(argv[i], 1, 1024, opt.threads); }
        else if (arg == "--verify-batch") { ok = parse_int(argv[i], 2, 63, opt.width); }
        else if (arg == "--draft-mode")   { opt.draft_mode = argv[i]; ok = opt.draft_mode == "auto" || opt.draft_mode == "mtp" || opt.draft_mode == "forced"; }
        else                              { ok = false; }
        if (!ok) {
            return false;
        }
    }
    return !opt.model.empty();
}

int main(int argc, char ** argv) {
    options opt;
    if (!parse(argc, argv, opt)) {
        std::fprintf(stderr, "usage: %s -m model.gguf [-ngl N] [-t threads] [-p prompt] [--verify-batch d (2..63)] "
                             "[--draft-mode auto|mtp|forced] [--fault-inject | --fail-on-fault]\n", argv[0]);
        return 2;
    }

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = opt.gpu_layers;
    mparams.load_mtp     = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(opt.model.c_str(), mparams), llama_model_free);
    if (!model || llama_model_n_layer_nextn(model.get()) <= 0) {
        std::fprintf(stderr, "UNKNOWN: an MTP model is required\n");
        return 2;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int n = -llama_tokenize(vocab, opt.prompt.c_str(), (int32_t) opt.prompt.size(), nullptr, 0, true, true);
    if (n <= 0 || n > 120) {
        std::fprintf(stderr, "UNKNOWN: the prompt must have 1..120 tokens, got %d\n", n);
        return 2;
    }
    llama_tokens prompt(n);
    llama_tokenize(vocab, opt.prompt.c_str(), (int32_t) opt.prompt.size(), prompt.data(), n, true, true);

    observation obs[3];
    for (int mode = 0; mode < 3; ++mode) {
        obs[mode] = trial(model.get(), opt, prompt, mode);
        if (std::strcmp(obs[mode].stage, "ok") != 0) {
            std::printf("{\"verdict\":\"UNKNOWN\",\"mode\":%d,\"failed_stage\":\"%s\",\"verify_batch\":%d,\"accepted\":%d}\n",
                        mode, obs[mode].stage, opt.width, obs[mode].accepted);
            return 2;
        }
    }
    const observation & off = obs[0], & observe = obs[1], & fault = obs[2];
    if (off.prefix != observe.prefix || off.prefix != fault.prefix || off.draft != observe.draft || off.draft != fault.draft) {
        std::printf("{\"verdict\":\"UNKNOWN\",\"failed_stage\":\"matched-prefix-or-draft\",\"verify_batch\":%d}\n", opt.width);
        return 2;
    }

    const float floor         = std::max(max_abs_diff(off.batched, off.oracle), max_abs_diff(observe.batched, observe.oracle));
    const float floor_eff     = std::max(floor, 1e-4f);
    const float off_observe   = max_abs_diff(off.logits, observe.logits);
    const float off_error     = max_abs_diff(off.logits, off.oracle);
    const float observe_error = max_abs_diff(observe.logits, observe.oracle);
    const float fault_error   = max_abs_diff(fault.logits, fault.oracle);
    const float fault_observe = max_abs_diff(fault.logits, observe.logits);

    const bool nonfault_ok    = off_observe <= 1e-5f && off_error <= 2.0f*floor_eff && observe_error <= 2.0f*floor_eff;
    const bool fault_detected = fault_error >= 10.0f*floor_eff && fault_observe >= 10.0f*floor_eff;
    const bool gates          = nonfault_ok && fault_detected;
    const int  rc             = !gates ? 2 : opt.fail_on_fault ? 1 : 0;

    std::printf("{\"verdict\":\"%s\",\"fault_injected\":%s,\"nonfault_ok\":%s,\"fault_detected\":%s,"
                "\"verify_batch\":%d,\"draft_len\":%zu,\"draft_source\":\"%s\",\"accepted\":%d,"
                "\"floor\":%.9g,\"off_observe\":%.9g,\"off_error\":%.9g,\"observe_error\":%.9g,"
                "\"fault_error\":%.9g,\"fault_observe\":%.9g,\"selected\":%" PRIu64 ",\"faulted\":%" PRIu64 ","
                "\"fnv1a_off\":\"%016" PRIx64 "\",\"fnv1a_observe\":\"%016" PRIx64 "\",\"fnv1a_fault\":\"%016" PRIx64 "\","
                "\"fnv1a_oracle\":\"%016" PRIx64 "\",\"fnv1a_batched\":\"%016" PRIx64 "\"}\n",
                rc == 0 ? "PASS" : "FAIL", opt.fail_on_fault ? "true" : "false", nonfault_ok ? "true" : "false",
                fault_detected ? "true" : "false", opt.width, off.draft.size(), off.source, off.accepted,
                floor, off_observe, off_error, observe_error, fault_error, fault_observe, observe.selected, fault.faulted,
                fnv1a(off.logits), fnv1a(observe.logits), fnv1a(fault.logits), fnv1a(off.oracle), fnv1a(off.batched));

    model.reset();
    llama_backend_free();
    return rc;
}
