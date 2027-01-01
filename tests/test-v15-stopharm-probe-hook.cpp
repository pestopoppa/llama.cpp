#include "arg.h"
#include "server-task.h"
#include "stopharm-probe.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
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
    CHECK(probe.d_hidden == manifest.hidden_size && manifest.layer_index == 24);
    CHECK(manifest.close_suffix == "\n</think>\n\nFinal Answer:");
    double tau;
    CHECK(manifest.tau_for_alpha("0.01", tau) && tau == 1.5176944151457179e-09);
    CHECK(manifest.tau_for_alpha("0.02", tau) && tau == 4.155241995264523e-09);
    CHECK(manifest.tau_for_alpha("0.05", tau) && tau == 7.727132539350267e-05);

    char tmp[] = "/tmp/stopharm-XXXXXX";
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
