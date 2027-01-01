// V15-STOPHARM-IN-SERVER-PROBE-HOOK-1: default-OFF in-server StopHarm MLP probe.
//
// Mirrors scripts/colab_prep/colab_stopharm_predictor_qwen.py (epyc.colab_stopharm_predictor_qwen.v1):
//   features  = [hidden_t (D) | pos, log1p(pos), dist_prev, mean_ent8, ||dh||, cos(h, dh)]
//   x         = (features - feat_mean) / feat_std            (feat_std already includes the +1e-6)
//   P(stop)   = sigmoid(L3(GELU(L2(GELU(L1(x))))))          (GELU = exact erf, nn.GELU() default)
//   entropy_t = entropy of the renormalized top-20 softmax of the logits that sampled token t
//   ckpt      = generated token t (index from generation start) whose piece contains "\n\n" inside <think>
//   hidden_t  = layer `layer_index` hidden (HF hidden_states[layer_index]) of token t as input
//   stop rule = first checkpoint with P <= tau
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

enum common_stopharm_mode {
    COMMON_STOPHARM_OFF     = 0,
    COMMON_STOPHARM_SHADOW  = 1,
    COMMON_STOPHARM_ENFORCE = 2,
};

bool        common_stopharm_mode_parse(const std::string & s, common_stopharm_mode & out);
const char * common_stopharm_mode_name(common_stopharm_mode m);

struct common_stopharm_manifest {
    int32_t     layer_index  = -1;
    int32_t     hidden_size  = 0;
    std::string close_suffix;
    std::string weights_sha256;
    std::string weights_file;
    // alpha key ("0.01", "0.02", "0.05") -> tau
    std::vector<std::pair<std::string, double>> thresholds;

    // exact key match first, then numeric match; returns false if absent
    bool tau_for_alpha(const std::string & alpha, double & tau) const;
};

struct common_stopharm_probe {
    int32_t d_hidden = 0;   // D
    int32_t d_in     = 0;   // D + 6
    int32_t h1       = 0;   // 128
    int32_t h2       = 0;   // 32
    std::vector<float> feat_mean, feat_std;      // [d_in]
    std::vector<float> w0, b0;                   // [h1, d_in], [h1]
    std::vector<float> w2, b2;                   // [h2, h1],   [h2]
    std::vector<float> w4, b4;                   // [1, h2],    [1]

    bool loaded() const { return d_in > 0; }

    // P(stop_harm) in [0, 1] for one un-normalized feature row of size d_in
    float forward(const float * feat) const;
    // same but also returns the pre-sigmoid logit
    float forward_logit(const float * feat) const;
};

// Loads the F32 safetensors file. On error returns false and sets err.
bool common_stopharm_load_safetensors(const std::string & path, common_stopharm_probe & probe, std::string & err);
bool common_stopharm_load_manifest(const std::string & path, common_stopharm_manifest & man, std::string & err);
// lowercase hex SHA-256 of a file ("" on I/O error)
std::string common_stopharm_sha256_file(const std::string & path);
std::string common_stopharm_sha256(const void * data, size_t n);

// entropy (nats) of the renormalized top-20 softmax of `logits` (== softmax over the top-20 logits),
// with the reference's clamp_min(1e-12) inside the log.
float common_stopharm_top20_entropy(const float * logits, int32_t n_vocab);

// causal feature row for checkpoint t (0-based generated-token index)
//   h: hidden at t, h_prev: hidden at previous checkpoint (nullptr if none), prev_t: previous ckpt index or -1
void common_stopharm_features(const float * h, const float * h_prev, int32_t d, int32_t t, int32_t prev_t,
                              float mean_ent8, float * out /* d + 6 */);

// GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
float common_stopharm_gelu(float x);

// ------------------------------------------------------------------------------------------- per-slot state
struct common_stopharm_slot_state {
    static constexpr int32_t ENT_WINDOW = 8;

    bool    inside_think   = false;
    bool    think_closed   = false;
    int32_t t              = -1;    // index of the last generated token (from generation start)
    int32_t prev_ckpt_pos  = -1;
    std::vector<float> prev_ckpt_hidden;   // [D]
    std::deque<float>  ent_window;         // last <= 8 entropies (causal, includes token t)

    // pending checkpoint: token t_pending was a \n\n inside <think>; its hidden arrives with the next decode
    int32_t pending_ckpt   = -1;

    // outputs
    float   last_prob      = -1.0f;        // last evaluated P(stop_harm), -1 = none yet
    bool    has_new_prob   = false;        // set when a checkpoint was evaluated this step
    bool    triggered      = false;        // first checkpoint with P <= tau reached
    int32_t trigger_pos    = -1;
    int32_t n_ckpt         = 0;
    std::string think_tail;                // small rolling text tail for tag detection

    size_t suffix_pos = 0;
    int32_t next_suffix_token(common_stopharm_mode mode, const std::vector<int32_t> & suffix);
    void reset(bool starts_inside_think);

    float mean_ent8() const;

    // Called once per generated token with the entropy of the distribution that sampled it and its piece.
    // Updates think state and marks a pending checkpoint when the piece contains "\n\n" inside <think>.
    void on_token(float entropy, const std::string & piece);

    // Evaluate the pending checkpoint with the hidden of the checkpoint token. Returns the probability.
    // Marks `triggered` if prob <= tau (and not already triggered).
    float eval_checkpoint(const common_stopharm_probe & probe, const float * hidden, double tau);
};

// true if text ends inside an open <think> block (last "<think>" after last "</think>")
bool common_stopharm_text_inside_think(const std::string & text);
