#include "arg.h"
#include "server-task.h"
#include "server-spec-replay.h"
#include "stopharm-probe.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static common_stopharm_probe make_probe(int d) {
    common_stopharm_probe p;
    p.d_hidden = d;
    p.d_in = d + 6;
    p.h1 = p.h2 = 1;
    p.feat_mean.resize(p.d_in);
    p.feat_std.assign(p.d_in, 1);
    p.w0.resize(p.d_in);
    p.w0[0] = 1;
    p.w0[d + 3] = 0.1f; // distinguish entropy histories
    p.w2 = p.w4 = { 1 };
    p.b0 = p.b2 = p.b4 = { 0 };
    return p;
}

static int test_compatibility() {
    common_stopharm_manifest m;
    m.hidden_size = 2048;
    m.layer_index = 26;
    auto wide = make_probe(8192);
    CHECK(common_stopharm_compatible(m, wide, 8192, 2048, 40));
    CHECK(!common_stopharm_compatible(m, {}, 8192, 2048, 40));
    CHECK(!common_stopharm_compatible(m, wide, 2048, 2048, 40));
    CHECK(!common_stopharm_compatible(m, make_probe(2048), 8192, 2048, 40));
    CHECK(!common_stopharm_compatible(m, wide, 8192, 2048, 25));
    m.hidden_size = 5120;
    CHECK(!common_stopharm_compatible(m, wide, 8192, 2048, 40));
    m.hidden_size = 8192;
    CHECK(common_stopharm_compatible(m, wide, 8192, 2048, 26));
    CHECK(!common_stopharm_compatible(m, wide, 8192, 0, 40));
    CHECK(!common_stopharm_compatible(m, wide, 8192, 2560, 40));
    m.layer_index = 0;
    CHECK(!common_stopharm_compatible(m, wide, 8192, 2048, 40));

    const std::string root = "/mnt/raid0/llm/artifacts/stopharm_predictor_qwen4_35b_v1/";
    if (std::filesystem::exists(root)) {
        std::string err;
        const auto weights = root + "stopharm_predictor.safetensors";
        CHECK(common_stopharm_load_manifest(root + "stopharm_threshold_manifest.json", m, err));
        CHECK(common_stopharm_load_safetensors(weights, wide, err));
        CHECK(common_stopharm_sha256_file(weights) == m.weights_sha256);
        CHECK(m.hidden_size == 2048 && wide.d_hidden == 8192 && wide.d_in == 8198);
        CHECK(common_stopharm_compatible(m, wide, 8192, 2048, 40));
        CHECK(std::isfinite(wide.forward(wide.feat_mean.data())));
    }
    return 0;
}

static std::string piece(int32_t id) {
    if (id == 1) { return "\n\n"; }
    if (id == 2) { return "\n"; }
    if (id == 3) { return "</think>"; }
    return "x";
}

static bool same_state(const common_stopharm_slot_state & a, const common_stopharm_slot_state & b) {
    return a.t == b.t && a.n_ckpt == b.n_ckpt && a.pending_ckpt == b.pending_ckpt &&
           a.prev_ckpt_pos == b.prev_ckpt_pos && a.prev_ckpt_hidden == b.prev_ckpt_hidden &&
           a.ent_window == b.ent_window && a.triggered == b.triggered && a.trigger_pos == b.trigger_pos &&
           a.last_prob == b.last_prob && a.last_triggered == b.last_triggered &&
           a.suffix_pos == b.suffix_pos && a.think_closed == b.think_closed && a.inside_think == b.inside_think;
}

static int test_verify(common_stopharm_mode mode, int trigger, bool restore, bool pending_on_replay = false) {
    const bool shadow = mode == COMMON_STOPHARM_SHADOW;
    const auto probe = make_probe(1);
    const llama_tokens suffix = { 2, 3, 1, 4 };
    const double tau = 0.6;
    float hidden[32], logits[32][24];
    for (int i = 0; i < 32; ++i) {
        hidden[i] = i == trigger ? -1.0f : 1 + i * 0.1f;
        for (int j = 0; j < 24; ++j) {
            logits[i][j] = (i + 1)*(j - 12)*0.01f;
        }
    }

    common_stopharm_slot_state ref, sh;
    ref.reset(true);
    ref.on_token(0, piece(1)); // checkpoint pending at row zero
    sh = ref;
    std::string err;
    std::vector<common_stopharm_step_event> events;
    llama_tokens expected, emitted;
    int32_t forced = -1;
    size_t base = 0;
    size_t reads = 0;
    auto walk = [&](common_stopharm_slot_state & state, llama_tokens & ids, size_t first) {
        reads = 0;
        return common_stopharm_walk_verify(state, mode, probe, tau, suffix, ids, first, events,
            [&](size_t i) { return i < first ? nullptr : &hidden[base + i]; },
            [&](size_t i) { ++reads; return i < first ? nullptr : logits[base + i]; },
            24, piece, forced, err);
    };
    // Independent single-token oracle, including the previous token's pending checkpoint.
    auto step = [&](int32_t proposed, const common_stopharm_step_event & ev) {
        const size_t row = expected.size();
        const bool pending = ref.pending_ckpt >= 0;
        const float prob = pending ? ref.eval_checkpoint(probe, &hidden[row], tau) : -1;
        CHECK(ev.has_prob == pending && ev.prob == prob && ev.triggered == (pending && ref.triggered));
        const int32_t id = ref.next_suffix_token(mode, suffix);
        CHECK(ev.forced == (id >= 0));
        expected.push_back(id >= 0 ? id : proposed);
        ref.on_token(common_stopharm_top20_entropy(logits[row], 24), piece(expected.back()));
        return 0;
    };

    if (shadow) {
        for (size_t n : { 1, 4, 2, 7, 3 }) {
            llama_tokens block(n, 5);
            block.back() = 1;
            if (n >= 2) { block[n - 2] = 1; }
            if (n >= 3) { block[n/2 - 1] = 1; }
            // Every prefix must agree even if the remaining verify rows are discarded.
            const auto start = sh;
            std::vector<common_stopharm_step_event> prefix;
            for (size_t i = 0; i < n; ++i) {
                sh = start;
                llama_tokens ids(block.begin(), block.begin() + i + 1);
                CHECK(walk(sh, ids, 0) && forced == -1 && events.size() == i + 1 && reads == i + 1);
                CHECK(step(block[i], events[i]) == 0 && same_state(sh, ref));
                for (size_t j = 0; j < i; ++j) {
                    CHECK(events[j].prob == prefix[j].prob && events[j].has_prob == prefix[j].has_prob);
                    CHECK(events[j].triggered == prefix[j].triggered && !events[j].forced);
                }
                prefix.push_back(events[i]);
                CHECK(!sh.has_new_prob && !sh.is_injecting_suffix(mode, suffix.size()));
                CHECK(ids.back() == block[i]);
                if (i == 0 || i == n/2 || i + 1 == n) { CHECK(events[i].has_prob); }
            }
            base += n;
        }
        CHECK(sh.t == 17 && sh.trigger_pos == trigger && sh.pending_ckpt == 17);
        return 0;
    }

    llama_tokens block(5, 5);
    if (trigger > 0) { block[trigger - 1] = 1; }
    llama_tokens ids = block;
    if (pending_on_replay) { ids.resize(trigger); } // target correction ends in a paragraph break
    CHECK(walk(sh, ids, 0));
    CHECK(forced == (pending_on_replay ? -1 : trigger));
    CHECK(ids.size() == (size_t) trigger + !pending_on_replay && events.size() == ids.size());
    CHECK(reads == ids.size());
    CHECK(sh.is_injecting_suffix(mode, suffix.size()) == !pending_on_replay);
    if (!pending_on_replay) { CHECK(ids.back() == suffix.front() && events.back().forced); }

    if (restore) {
        spec_replay_watchdog watchdog;
        const size_t rollback = block.size() - ids.size();
        CHECK(rollback > 0 && !watchdog.on_restore(10));
        const auto prefix = ids;
        const auto before = sh;
        std::vector<int32_t> rows(prefix.size() + 1);
        for (size_t i = 0; i < rows.size(); ++i) { rows[i] = (int32_t) i + 7; }
        llama_tokens reaccepted;
        ids = spec_replay_accept<int32_t>(rows, prefix,
            [&](int32_t row) { return row == rows.back() ? 5 : 99; },
            [&](int32_t id) { reaccepted.push_back(id); });
        CHECK(ids == reaccepted && std::equal(prefix.begin(), prefix.end(), ids.begin()));
        CHECK(walk(sh, ids, prefix.size()) && reads == 1);
        CHECK(forced == (int) prefix.size() && ids.size() == rows.size()); // no second rollback
        CHECK(sh.t == before.t + 1 && sh.n_ckpt == before.n_ckpt + pending_on_replay);
        CHECK(sh.suffix_pos == before.suffix_pos + 1);
        watchdog.on_commit(ids.size());
        CHECK(watchdog.streak == 0 && watchdog.n_trips == 0);
    }
    for (size_t i = 0; i < ids.size(); ++i) { CHECK(step(block[i], events[i]) == 0); }
    emitted = ids;
    CHECK(emitted == expected && same_state(sh, ref));
    CHECK(sh.trigger_pos == trigger && sh.is_injecting_suffix(mode, suffix.size()));
    CHECK(events[trigger].has_prob && events[trigger].triggered && events[trigger].forced);
    if (trigger > 0) { CHECK(events[0].has_prob && !events[0].triggered); }
    while (sh.is_injecting_suffix(mode, suffix.size())) {
        const size_t i = emitted.size();
        CHECK(i < trigger + suffix.size());
        common_stopharm_step_event ev;
        float entropy = 0;
        CHECK(sh.begin_step(mode, probe, tau, suffix, {}, logits[i], 24, ev, forced, entropy, err));
        CHECK(forced == suffix[i - trigger] && step(5, ev) == 0);
        emitted.push_back(forced);
        sh.on_token(entropy, piece(forced));
    }
    CHECK(sh.think_closed && sh.suffix_pos == suffix.size() && emitted == expected);
    base = emitted.size();
    ids = { 6, 7, 8 };
    CHECK(walk(sh, ids, 0) && forced == -1 && ids.size() == 3);
    for (size_t i = 0; i < ids.size(); ++i) { CHECK(step(6 + i, events[i]) == 0); }
    emitted.insert(emitted.end(), ids.begin(), ids.end());
    CHECK(emitted == expected && same_state(sh, ref));
    return 0;
}

static int test_verify_errors() {
    common_stopharm_slot_state sh;
    sh.reset(true);
    sh.on_token(0, piece(1));
    const auto probe = make_probe(1);
    const auto before = sh;
    const float row[] = { 0 };
    std::vector<common_stopharm_step_event> events;
    llama_tokens ids = { 5 };
    int32_t forced = -1;
    std::string err;
    auto get = [&](size_t) { return row; };
    CHECK(!common_stopharm_walk_verify(sh, COMMON_STOPHARM_ENFORCE, probe, 1, { 2 }, ids, 1,
                                       events, get, get, 1, piece, forced, err));
    CHECK(!common_stopharm_walk_verify(sh, COMMON_STOPHARM_ENFORCE, probe, 1, { 2 }, ids, 0,
                                       events, {}, get, 1, piece, forced, err));
    CHECK(!common_stopharm_walk_verify(sh, COMMON_STOPHARM_ENFORCE, probe, 1, { 2 }, ids, 0,
                                       events, get, {}, 1, piece, forced, err));
    CHECK(same_state(sh, before) && forced == -1 && ids[0] == 5);
    return 0;
}

int main() {
    CHECK(test_verify_errors() == 0);
    CHECK(test_compatibility() == 0);
    CHECK(test_verify(COMMON_STOPHARM_SHADOW, 3, false) == 0);
    for (int i : { 0, 2, 4 }) {
        CHECK(test_verify(COMMON_STOPHARM_ENFORCE, i, false) == 0);
        if (i < 4) { CHECK(test_verify(COMMON_STOPHARM_ENFORCE, i, true) == 0); }
    }
    CHECK(test_verify(COMMON_STOPHARM_ENFORCE, 2, true, true) == 0);

    common_params defaults;
    char name[] = "llama-server";
    char * args[] = {name, nullptr};
    CHECK(common_params_parse(1, args, defaults, LLAMA_EXAMPLE_SERVER));
    CHECK(defaults.stopharm_mode == "off" && defaults.stopharm_probe.empty());
    CHECK(defaults.stopharm_alpha == "0.01" && defaults.stopharm_tau < 0);

    task_params request;
    request.parse_stopharm(json::object());
    CHECK(request.stopharm_mode.empty() && request.stopharm_alpha.empty() && request.stopharm_tau == -1.0f);
    request.parse_stopharm({{"stopharm_mode", "shadow"}, {"stopharm_alpha", 0.05}, {"stopharm_tau", 0}});
    CHECK(request.stopharm_mode == "shadow" && request.stopharm_alpha == "0.05" && request.stopharm_tau == 0);
    request.parse_stopharm({{"stopharm_mode", "enforce"}, {"stopharm_alpha", "0.01"}});
    CHECK(request.stopharm_mode == "enforce" && request.stopharm_alpha == "0.01");
    try {
        request.parse_stopharm({{"stopharm_mode", "invalid"}});
        CHECK(false);
    } catch (const std::invalid_argument &) {
    }

    server_task_result_cmpl_partial chunk{};
    chunk.is_updated = true;
    chunk.n_decoded = 2;
    chunk.res_type = TASK_RESPONSE_TYPE_OAI_CHAT;
    CHECK(chunk.to_json().empty());
    chunk.has_stop_harm = true;
    chunk.stop_harm_prob = 0.125f;
    chunk.stop_harm_triggered = true;
    const auto response = chunk.to_json();
    CHECK(response.size() == 1 && response.back().at("stop_harm_prob") == 0.125);
    CHECK(response.back().at("stop_harm_triggered") == true);
    chunk.has_stop_harm = false;
    chunk.n_decoded = 1;
    const auto plain = chunk.to_json();
    CHECK(!plain.back().contains("stop_harm_prob") && !plain.back().contains("stop_harm_triggered"));

    const std::string root = "/mnt/raid0/llm/artifacts/stopharm_predictor_qwen_v1/";
    const auto weights = root + "stopharm_predictor.safetensors";
    common_stopharm_probe probe;
    common_stopharm_manifest manifest;
    std::string err;
    CHECK(common_stopharm_load_safetensors(weights, probe, err));
    CHECK(common_stopharm_load_manifest(root + "stopharm_threshold_manifest.json", manifest, err));
    CHECK(common_stopharm_sha256_file(weights) == manifest.weights_sha256);
    CHECK(common_stopharm_compatible(manifest, probe, 2560, 2560, 36));
    CHECK(probe.d_hidden == manifest.hidden_size && manifest.layer_index == 24);
    CHECK(manifest.close_suffix == "\n</think>\n\nFinal Answer:");
    double tau;
    CHECK(manifest.tau_for_alpha("0.01", tau) && tau == 1.5176944151457179e-09);
    CHECK(manifest.tau_for_alpha("0.02", tau) && tau == 4.155241995264523e-09);
    CHECK(manifest.tau_for_alpha("0.05", tau) && tau == 7.727132539350267e-05);

    char tmp[] = "stopharm-XXXXXX";
    CHECK(mkdtemp(tmp));
    struct cleanup {
        const char * dir;
        ~cleanup() { std::filesystem::remove_all(dir); }
    } guard{tmp};
    const std::string command = "python3 \"" STOPHARM_REFERENCE "\" " + root + " " + tmp;
    CHECK(std::system(command.c_str()) == 0);
    for (int d : {2048, 5120}) {
        const auto base = std::string(tmp) + "/" + std::to_string(d);
        common_stopharm_probe synth;
        common_stopharm_manifest m;
        CHECK(common_stopharm_load_safetensors(base + ".safetensors", synth, err));
        CHECK(common_stopharm_load_manifest(base + ".json", m, err));
        CHECK(synth.d_hidden == d && m.hidden_size == d && m.layer_index == (d == 2048 ? 26 : 42));
        CHECK(common_stopharm_compatible(m, synth, d, d, 64));
        CHECK(synth.forward(synth.feat_mean.data()) == 0.5f);
    }

    common_stopharm_slot_state slot;
    slot.on_token(0, "\n\n");
    CHECK(slot.pending_ckpt == -1);
    slot.on_token(0, "<thi");
    slot.on_token(0, "nk>\n");
    slot.on_token(0, "\n");
    CHECK(slot.pending_ckpt == 3);
    slot.on_token(0, "</think>\n\n");
    CHECK(slot.think_closed && slot.pending_ckpt == -1);
    for (int i = 1; i <= 10; ++i) { slot.on_token(i, "x"); }
    CHECK(slot.mean_ent8() == 6.5f);
    float uniform[37] = {};
    CHECK(std::abs(common_stopharm_top20_entropy(uniform, 37) - std::log(20.0)) < 1e-6);

    std::ifstream rows(std::string(tmp) + "/rows", std::ios::binary);
    std::vector<float> ref(probe.d_in), feat(probe.d_in);
    double max_diff = 0;
    for (int seed = 0; seed < 16; ++seed) {
        slot.reset(true);
        for (int t = 0; t < 32; ++t) {
            float logits[37];
            CHECK(rows.read((char *) logits, sizeof(logits)));
            const bool boundary = t == 3 || t == 14 || t == 31;
            slot.on_token(common_stopharm_top20_entropy(logits, 37), boundary ? "\n\n" : "x");
            CHECK(slot.pending_ckpt == (boundary ? t : -1));
            if (!boundary) { continue; }
            double expected;
            CHECK(rows.read((char *) ref.data(), ref.size() * sizeof(float)));
            CHECK(rows.read((char *) &expected, sizeof(expected)));
            common_stopharm_features(ref.data(), slot.n_ckpt ? slot.prev_ckpt_hidden.data() : nullptr,
                probe.d_hidden, t, slot.prev_ckpt_pos, slot.mean_ent8(), feat.data());
            for (int i = probe.d_hidden; i < probe.d_in; ++i) {
                CHECK(std::abs(feat[i] - ref[i]) < 1e-5f);
            }
            const float p = slot.eval_checkpoint(probe, ref.data(), 1.0);
            CHECK(std::isfinite(p) && std::isfinite(expected));
            max_diff = std::max(max_diff, std::abs(p - expected));
            CHECK(slot.pending_ckpt == -1 && slot.trigger_pos == 3);
        }
        CHECK(slot.n_ckpt == 3);
    }
    CHECK(rows.peek() == EOF);
    printf("D=%d/2048/5120, 16 trajectories, 48 checkpoints, max_abs_diff=%.10g\n", probe.d_hidden, max_diff);
    CHECK(max_diff <= 1e-5);

    const llama_tokens suffix(manifest.close_suffix.begin(), manifest.close_suffix.end());
    CHECK(slot.next_suffix_token(COMMON_STOPHARM_OFF, suffix) == LLAMA_TOKEN_NULL);
    CHECK(slot.next_suffix_token(COMMON_STOPHARM_SHADOW, suffix) == LLAMA_TOKEN_NULL);
    std::string injected;
    for (auto tok : suffix) {
        CHECK(slot.next_suffix_token(COMMON_STOPHARM_ENFORCE, suffix) == tok);
        injected += char(tok);
        slot.on_token(0, std::string(1, char(tok)));
        CHECK(slot.pending_ckpt == -1 && slot.think_closed);
    }
    CHECK(injected == manifest.close_suffix && slot.next_suffix_token(COMMON_STOPHARM_ENFORCE, suffix) == LLAMA_TOKEN_NULL);
    slot.reset(true);
    CHECK(slot.next_suffix_token(COMMON_STOPHARM_ENFORCE, suffix) == LLAMA_TOKEN_NULL);

    using clock = std::chrono::steady_clock;
    std::vector<double> times;
    for (int i = 0; i < 101; ++i) {
        const auto start = clock::now();
        volatile float p = probe.forward(feat.data());
        times.push_back(std::chrono::duration<double, std::milli>(clock::now() - start).count());
        CHECK(std::isfinite(p));
    }
    std::sort(times.begin(), times.end());
    printf("median CPU MLP %.6f ms/step\n", times[times.size()/2]);
    return 0;
}
