#include "models.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

enum qwen35_euler_mode {
    QWEN35_EULER_MODE_BLOCK = 0, // loop contiguous block [start, end) K times
    QWEN35_EULER_MODE_LAYER = 1, // loop each layer il in [start, end) K times
};

struct qwen35_euler_config {
    bool              enabled       = false;
    int               start         = 0;
    int               end           = 0;
    int               K             = 1;
    qwen35_euler_mode mode          = QWEN35_EULER_MODE_BLOCK;
    std::string       mode_name     = "block";
    float             omega         = 0.0f;
    float             step          = 1.0f;
    bool              custom_step   = false;
    bool              kv_first      = false; // false: "overwrite", true: "first"
    bool              decode_bypass = false;
};

bool parse_strict_int(const std::string & s, int & out) {
    if (s.empty()) {
        return false;
    }
    char * endptr = nullptr;
    const long v = std::strtol(s.c_str(), &endptr, 10);
    if (endptr == s.c_str() || *endptr != '\0' || v < INT_MIN || v > INT_MAX) {
        return false;
    }
    out = (int) v;
    return true;
}

bool parse_strict_float(const std::string & s, float & out) {
    if (s.empty()) {
        return false;
    }
    char * endptr = nullptr;
    const float v = std::strtof(s.c_str(), &endptr);
    if (endptr == s.c_str() || *endptr != '\0' || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

void log_euler_warn_once(const char * msg, const char * env_val) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        fprintf(stderr, "[qwen35-euler-loop] WARNING: %s (LLAMA_QWEN35_EULER_LOOP='%s') -- disabled\n", msg, env_val);
        LLAMA_LOG_WARN("[qwen35-euler-loop] WARNING: %s (LLAMA_QWEN35_EULER_LOOP='%s') -- disabled\n", msg, env_val);
    }
}

qwen35_euler_config get_qwen35_euler_config(int n_layer) {
    qwen35_euler_config cfg;
    const char * env = std::getenv("LLAMA_QWEN35_EULER_LOOP");
    if (env == nullptr || env[0] == '\0' ||
        std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "none") == 0) {
        return cfg;
    }

    // Format: start:end:K[:mode[:omega[:kv_mode]]]
    std::vector<std::string> parts;
    {
        const char * p = env;
        while (true) {
            const char * colon = std::strchr(p, ':');
            if (colon == nullptr) {
                parts.emplace_back(p);
                break;
            }
            parts.emplace_back(p, (size_t) (colon - p));
            p = colon + 1;
        }
    }

    if (parts.size() < 3 || parts.size() > 6) {
        log_euler_warn_once("expected format start:end:K[:mode[:omega[:kv_mode]]]", env);
        return cfg;
    }

    if (!parse_strict_int(parts[0], cfg.start) ||
        !parse_strict_int(parts[1], cfg.end) ||
        !parse_strict_int(parts[2], cfg.K)) {
        log_euler_warn_once("failed to parse start:end:K integers", env);
        return cfg;
    }

    if (cfg.K <= 1) {
        return cfg;
    }
    if (cfg.K > 8) {
        static std::atomic<bool> clamped_warn{false};
        if (!clamped_warn.exchange(true)) {
            fprintf(stderr, "[qwen35-euler-loop] WARNING: K=%d exceeds cap 8, clamping to 8\n", cfg.K);
            LLAMA_LOG_WARN("[qwen35-euler-loop] WARNING: K=%d exceeds cap 8, clamping to 8\n", cfg.K);
        }
        cfg.K = 8;
    }

    if (cfg.start < 0 || cfg.end <= cfg.start || cfg.end > n_layer) {
        log_euler_warn_once("invalid layer range (require 0 <= start < end <= n_layer)", env);
        return cfg;
    }

    if (parts.size() >= 4 && !parts[3].empty()) {
        const std::string & m = parts[3];
        if (m == "block" || m == "block_ema" || m == "ema") {
            cfg.mode      = QWEN35_EULER_MODE_BLOCK;
            cfg.mode_name = m;
        } else if (m == "layer") {
            cfg.mode      = QWEN35_EULER_MODE_LAYER;
            cfg.mode_name = m;
        } else {
            log_euler_warn_once("unknown mode (expected block|layer|block_ema|ema)", env);
            return cfg;
        }
    }

    if (parts.size() >= 5 && !parts[4].empty()) {
        if (!parse_strict_float(parts[4], cfg.omega)) {
            log_euler_warn_once("failed to parse omega float", env);
            return cfg;
        }
    }

    if (parts.size() >= 6 && !parts[5].empty()) {
        const std::string & kv = parts[5];
        if (kv == "overwrite") {
            cfg.kv_first = false;
        } else if (kv == "first") {
            cfg.kv_first = true;
        } else {
            log_euler_warn_once("unknown kv_mode (expected overwrite|first)", env);
            return cfg;
        }
    }

    cfg.step = 1.0f / (float) cfg.K;
    if (const char * step_env = std::getenv("LLAMA_QWEN35_EULER_STEP"); step_env != nullptr && step_env[0] != '\0') {
        float s = 0.0f;
        if (parse_strict_float(step_env, s) && s > 0.0f) {
            cfg.step        = s;
            cfg.custom_step = true;
        } else {
            static std::atomic<bool> step_warn{false};
            if (!step_warn.exchange(true)) {
                fprintf(stderr, "[qwen35-euler-loop] WARNING: invalid LLAMA_QWEN35_EULER_STEP='%s', using 1/K=%.4f\n",
                        step_env, (double) cfg.step);
                LLAMA_LOG_WARN("[qwen35-euler-loop] WARNING: invalid LLAMA_QWEN35_EULER_STEP='%s', using 1/K=%.4f\n",
                        step_env, (double) cfg.step);
            }
        }
    }

    if (const char * bypass_env = std::getenv("LLAMA_QWEN35_EULER_DECODE_BYPASS"); bypass_env != nullptr && bypass_env[0] != '\0') {
        cfg.decode_bypass = (std::atoi(bypass_env) != 0);
    }

    cfg.enabled = true;
    return cfg;
}

void log_qwen35_euler_active_once(const qwen35_euler_config & cfg) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        const char * kv_str = cfg.kv_first ? "first" : "overwrite";
        const int    bypass = cfg.decode_bypass ? 1 : 0;
        if (cfg.custom_step) {
            fprintf(stderr, "[qwen35-euler-loop] ACTIVE: layers=[%d,%d) K=%d mode=%s omega=%.3f kv=%s decode_bypass=%d step=%.4f\n",
                    cfg.start, cfg.end, cfg.K, cfg.mode_name.c_str(), (double) cfg.omega, kv_str, bypass, (double) cfg.step);
            LLAMA_LOG_INFO("[qwen35-euler-loop] ACTIVE: layers=[%d,%d) K=%d mode=%s omega=%.3f kv=%s decode_bypass=%d step=%.4f\n",
                    cfg.start, cfg.end, cfg.K, cfg.mode_name.c_str(), (double) cfg.omega, kv_str, bypass, (double) cfg.step);
        } else {
            fprintf(stderr, "[qwen35-euler-loop] ACTIVE: layers=[%d,%d) K=%d mode=%s omega=%.3f kv=%s decode_bypass=%d\n",
                    cfg.start, cfg.end, cfg.K, cfg.mode_name.c_str(), (double) cfg.omega, kv_str, bypass);
            LLAMA_LOG_INFO("[qwen35-euler-loop] ACTIVE: layers=[%d,%d) K=%d mode=%s omega=%.3f kv=%s decode_bypass=%d\n",
                    cfg.start, cfg.end, cfg.K, cfg.mode_name.c_str(), (double) cfg.omega, kv_str, bypass);
        }
    }
}

// Training-free LoopCD-Hidden (arXiv:2610.02185v1 Eq. 2 + _rms_match):
//   h_cd = h_K + omega * (h_K - h_1)
//   h_cd = h_cd * (rms(h_K) / rms(h_cd))
ggml_tensor * apply_loopcd_hidden(
        ggml_context * ctx0,
        ggml_tensor  * h_1,
        ggml_tensor  * h_K,
        float          omega,
        float          eps) {
    ggml_tensor * diff      = ggml_sub(ctx0, h_K, h_1);
    ggml_tensor * h_cd      = ggml_add(ctx0, h_K, ggml_scale(ctx0, diff, omega));
    ggml_tensor * h_cd_unit = ggml_rms_norm(ctx0, h_cd, eps);
    ggml_tensor * rms_K     = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, h_K)), 1.0f, eps));
    return ggml_mul(ctx0, h_cd_unit, rms_K);
}

} // namespace

struct llama_model_qwen35::graph::euler_gdn_cache {
    ggml_tensor * conv_states = nullptr;
    ggml_tensor * ssm_state   = nullptr;
    ggml_tensor * pk          = nullptr;
    ggml_tensor * pv          = nullptr;
    ggml_tensor * pgb         = nullptr;
};

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const bool mtp_only = (hparams.n_layer_nextn > 0) && (ml.get_weight("blk.0.attn_norm.weight") == nullptr);
    const int trunk_flags = mtp_only ? TENSOR_NOT_REQUIRED : 0;
    // Trunk-only exports may retain the MTP metadata and only some of its tensors.
    const int mtp_flags = ml.load_mtp ? 0 : TENSOR_SKIP | TENSOR_NOT_REQUIRED;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, key_dim * 2 + value_dim }, TENSOR_NOT_REQUIRED);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, TENSOR_NOT_REQUIRED);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen35::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const qwen35_euler_config euler_cfg = get_qwen35_euler_config(n_layer);
    if (euler_cfg.enabled) {
        log_qwen35_euler_active_once(euler_cfg);
    }
    const bool euler_active = euler_cfg.enabled && !(euler_cfg.decode_bypass && n_tokens == 1);

    auto run_layer = [&](int il, ggml_tensor * layer_in, bool write_state, bool write_kv,
                         euler_gdn_cache * gdn_cache, bool allow_last_mask) -> ggml_tensor * {
        // Always overwrite so multi-pass Euler loops capture the final pass (k = K - 1) rather than latching pass 0 (C26-ABI-BUG-1)
        res->t_layer_inp[il] = layer_in;

        ggml_tensor * inpSA = layer_in;

        ggml_tensor * lcur = build_norm(layer_in, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(lcur, "attn_norm", il);

        ggml_build_forward_expand(gf, lcur);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recr(il)) {
            // Linear attention layer (gated delta net)
            lcur = build_layer_attn_linear(inp->get_recr(), lcur, il, write_state, gdn_cache);
        } else {
            // Full attention layer
            lcur = build_layer_attn(inp->get_attn(), lcur, inp_pos, sections, il, write_kv);
        }

        if (allow_last_mask && il == n_layer - 1 && inp_out_ids && cparams.embeddings_nextn_masked) {
            lcur  = ggml_get_rows(ctx0, lcur,  inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        lcur = build_add_act(lcur, inpSA);
        cb(lcur, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = lcur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(lcur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // Dense FFN layer - without residual connection
        lcur = build_layer_ffn(attn_post_norm, il);
        cb(lcur, "ffn_out", il);

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        lcur = build_add_act(lcur, ffn_residual);
        cb(lcur, "post_ffn", il);

        lcur = build_cvec(lcur, il);
        cb(lcur, "l_out", il);

        return lcur;
    };

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    if (!euler_active) {
        for (int il = 0; il < n_layer; ++il) {
            inpL = run_layer(il, inpL, /*write_state=*/true, /*write_kv=*/true, /*gdn_cache=*/nullptr, /*allow_last_mask=*/true);
        }
    } else {
        const float eps_cd = hparams.f_norm_rms_eps > 0.0f ? hparams.f_norm_rms_eps : 1e-6f;
        const auto blend_euler = [&](ggml_tensor * x_in, ggml_tensor * x_out) -> ggml_tensor * {
            if (euler_cfg.step == 1.0f) {
                return x_out;
            }
            return ggml_add(ctx0,
                    ggml_scale(ctx0, x_in,  1.0f - euler_cfg.step),
                    ggml_scale(ctx0, x_out, euler_cfg.step));
        };

        // Pre-loop layers: standard 1-pass execution
        for (int il = 0; il < euler_cfg.start; ++il) {
            inpL = run_layer(il, inpL, /*write_state=*/true, /*write_kv=*/true, /*gdn_cache=*/nullptr, /*allow_last_mask=*/true);
        }

        if (euler_cfg.mode == QWEN35_EULER_MODE_BLOCK) {
            const int n_loop_layers = euler_cfg.end - euler_cfg.start;
            std::vector<euler_gdn_cache> gdn_caches((size_t) n_loop_layers);
            ggml_tensor * h_1 = nullptr;

            for (int k = 0; k < euler_cfg.K; ++k) {
                const bool write_state = (k == euler_cfg.K - 1);
                const bool write_kv    = !euler_cfg.kv_first || (k == 0);

                ggml_tensor * x_in  = inpL;
                ggml_tensor * x_cur = x_in;

                for (int il = euler_cfg.start; il < euler_cfg.end; ++il) {
                    x_cur = run_layer(il, x_cur, write_state, write_kv,
                                      &gdn_caches[(size_t) (il - euler_cfg.start)], /*allow_last_mask=*/false);
                }

                if (k == 0) {
                    h_1 = x_cur;
                }

                inpL = blend_euler(x_in, x_cur);
                cb(inpL, "euler_block_step", euler_cfg.end - 1);
            }

            if (euler_cfg.omega != 0.0f && h_1 != nullptr) {
                inpL = apply_loopcd_hidden(ctx0, h_1, inpL, euler_cfg.omega, eps_cd);
                cb(inpL, "euler_block_loopcd", euler_cfg.end - 1);
            }
        } else {
            for (int il = euler_cfg.start; il < euler_cfg.end; ++il) {
                euler_gdn_cache gdn_cache;
                ggml_tensor * h_1 = nullptr;

                for (int k = 0; k < euler_cfg.K; ++k) {
                    const bool write_state = (k == euler_cfg.K - 1);
                    const bool write_kv    = !euler_cfg.kv_first || (k == 0);

                    ggml_tensor * x_in  = inpL;
                    ggml_tensor * x_out = run_layer(il, x_in, write_state, write_kv,
                                                    &gdn_cache, /*allow_last_mask=*/false);

                    if (k == 0) {
                        h_1 = x_out;
                    }

                    inpL = blend_euler(x_in, x_out);
                    cb(inpL, "euler_layer_step", il);
                }

                if (euler_cfg.omega != 0.0f && h_1 != nullptr) {
                    inpL = apply_loopcd_hidden(ctx0, h_1, inpL, euler_cfg.omega, eps_cd);
                    cb(inpL, "euler_layer_loopcd", il);
                }
            }
        }

        if (euler_cfg.end == n_layer && inp_out_ids && cparams.embeddings_nextn_masked) {
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        // Post-loop layers: standard 1-pass execution
        for (int il = euler_cfg.end; il < n_layer; ++il) {
            inpL = run_layer(il, inpL, /*write_state=*/true, /*write_kv=*/true, /*gdn_cache=*/nullptr, /*allow_last_mask=*/true);
        }
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (!cparams.embeddings_nextn_masked && inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);
    // Expand z while input is L2-hot so MUL_MAT(wqkv_gate) does not sit between RMS_NORM*w and SILU(z) (unlocks TF2 G5).
    ggml_build_forward_expand(gf, z);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return build_mul_act(normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il,
        bool                      write_kv) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    const auto & L = model.layers[il];
    // kv_mode="first" on passes k >= 1: compute fresh Q + gate only, skip K/V projection and KV write
    const bool skip_kv_write = !write_kv && cparams.dca_chunk_size == 0;
    // AK-BW-27B-ATTN-KV-CONCAT arm (b): one MUL_MAT over the zero-copy [wq|wk|wv] view, Q|gate / K / V split as views
    // (bound only under LLAMA_QKV_CONCAT=1; LoRA adapters see wq/wk/wv by identity, so they keep the separate path)
    const bool use_cat = !skip_kv_write && L.wqkv_cat != nullptr && (!hdmd || !hdmd->qkv_folded(L)) && (loras == nullptr || loras->empty());

    ggml_tensor * Qcur_full = nullptr;
    ggml_tensor * Kcur      = nullptr;
    ggml_tensor * Vcur      = nullptr;
    if (skip_kv_write) {
        Qcur_full = build_lora_mm(L.wq, cur, L.wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
        cb(Qcur_full, "Qcur_full", il);
    } else if (use_cat) {
        ggml_tensor * qkv = ggml_mul_mat(ctx0, L.wqkv_cat, cur); // [nq + nk + nv, n_tokens]
        cb(qkv, "wqkv_cat", il);
        const int64_t nq = L.wq->ne[1];
        const int64_t nk = L.wk->ne[1];
        const size_t  es = ggml_element_size(qkv);
        Qcur_full = ggml_view_2d(ctx0, qkv, nq, n_tokens, qkv->nb[1], 0);
        Kcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tokens, es * n_embd_head, qkv->nb[1], es * nq);
        Vcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tokens, es * n_embd_head, qkv->nb[1], es * (nq + nk));
        cb(Qcur_full, "Qcur_full", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    } else {
        Qcur_full = build_lora_mm(L.wq, cur, L.wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
        Kcur = build_lora_mm(L.wk, cur, L.wk_s);
        Vcur = build_lora_mm(L.wv, cur, L.wv_s);
        cb(Qcur_full, "Qcur_full", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    // row stride of Qcur_full: n_embd_head * 2 * n_head elements when separate, the concat row when fused
    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        Qcur_full->nb[1], 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, L.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    if (!skip_kv_write) {
        // Apply K normalization
        if (!use_cat) {
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        }
        Kcur = build_norm(Kcur, L.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        cb(Kcur, "Kcur_normed", il);
    }

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        Qcur_full->nb[1],
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    if (!skip_kv_write && !use_cat) {
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    }

    // the unroped q/k for Dual Chunk Attention (it ropes them itself)
    ggml_tensor * Qraw = Qcur;
    ggml_tensor * Kraw = Kcur;

    // Apply MRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );
    cb(Qcur, "Qcur", il);

    if (!skip_kv_write) {
        Kcur = ggml_rope_multi(
                ctx0, Kcur, inp_pos, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow
                );
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (skip_kv_write) {
        // Attend fresh Q against pass-0 K/V already stored in cache (skip cpy_k / cpy_v).
        if (inp->self_k_rot) {
            Qcur = llama_mul_mat_hadamard(ctx0, Qcur, inp->self_k_rot);
        }
        ggml_build_forward_expand(gf, Qcur);

        const auto * mctx_cur = inp->mctx;
        ggml_tensor * k = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v = mctx_cur->get_v(ctx0, il);

        fa_rows_key      = inp->kv_rows_key;
        fa_rows_n_rows   = inp->kv_rows_n_rows;
        fa_rows_n_slices = inp->kv_rows_n_slices;
        fa_rows_used     = &inp->kv_rows_used;
        cur = build_attn_mha(Qcur, k, v, nullptr, inp->get_kq_mask(), nullptr, nullptr, kq_scale, il);
        fa_rows_key      = 0;
        fa_rows_used     = nullptr;
        cb(cur, "kqv_out", il);

        if (inp->self_v_rot) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot);
        }
    } else if (cparams.dca_chunk_size > 0) {
        cur = build_attn_dca(inp,
                    nullptr, nullptr, nullptr,
                    Qraw, Kraw, Vcur, n_rot, sections, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = build_mul_act(cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il,
        bool                 write_state,
        euler_gdn_cache *    gdn_cache) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    // [V141-BF16-ACT] beta and alpha stay F32: the delta net reads F32 gates
    const ggml_type act_type = ggml_get_compute_type(ctx0);
    ggml_set_compute_type(ctx0, GGML_TYPE_F32);

    ggml_tensor * beta  = build_lora_mm(model.layers[il].ssm_beta,  cur, model.layers[il].ssm_beta_s);
    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    ggml_build_forward_expand(gf, beta);
    ggml_build_forward_expand(gf, alpha);

    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = nullptr;
    ggml_tensor * state      = nullptr;

    if (write_state && gdn_cache == nullptr) {
        conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

        // [TAG_GDN_STATE_BF16] preserve the (optionally BF16) state dtype through the gather so the
        // recurrent state reaches the gated-delta-net op at its stored precision (no bf16->f32 expand).
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs, ggml_get_rows_keep_type);
        state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
        cb(state, "state_predelta", il);
    } else {
        // Euler-loop state isolation: read initial conv & SSM states ONCE on pass 0 (before any
        // writeback) and reuse them unchanged across passes 0..K-1; commit writebacks ONLY on
        // pass K-1 (write_state == true).
        if (cparams.rs_replay) {
            const int64_t n_conv = conv_kernel_size - 1;
            const int64_t n_hist = n_conv + cparams.n_rs_seq + 1;
            GGML_ASSERT(conv_states_all->ne[0] == conv_channels * n_hist);
            GGML_ASSERT(n_conv <= inp->n_conv);

            ggml_tensor * hist = gdn_cache ? gdn_cache->conv_states : nullptr;
            if (hist == nullptr) {
                ggml_tensor * hist_rows = build_rs(inp, conv_states_all, (int32_t) conv_states_all->ne[0], n_seqs);
                hist = ggml_reshape_3d(ctx0, hist_rows, conv_channels, n_hist, n_seqs);
                cb(hist, "conv_hist", il);
                if (gdn_cache) {
                    gdn_cache->conv_states = hist;
                }
            }

            ggml_tensor * win_cols = (n_conv == inp->rep_cols_r->ne[0]) ? inp->rep_cols_r : inp->rep_cols_p;
            GGML_ASSERT(win_cols && win_cols->ne[0] == n_conv);

            ggml_tensor * cols = ggml_concat(ctx0, ggml_get_rows(ctx0, hist, win_cols), qkv_mixed, 1);
            conv_input = ggml_cont(ctx0, ggml_transpose(ctx0, cols));
            cb(conv_input, "conv_input", il);

            if (write_state) {
                const auto    kv_head = mctx_cur->get_head();
                const bool    keep    = n_seq_tokens >= 2 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1;
                const int64_t n_dst   = keep ? n_conv + n_seq_tokens : n_conv;

                ggml_tensor * tail = ggml_view_3d(ctx0, cols, conv_channels, n_dst, n_seqs,
                        cols->nb[1], cols->nb[2], (n_conv + n_seq_tokens - n_dst) * cols->nb[1]);
                ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, conv_channels, n_hist, conv_states_all->ne[1]);
                ggml_tensor * hist_dst = ggml_view_3d(ctx0, hist_all, conv_channels, n_dst, n_seqs,
                        hist_all->nb[1], hist_all->nb[2], kv_head * hist_all->nb[2]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, hist_dst));
            }
        } else {
            ggml_tensor * conv_states = gdn_cache ? gdn_cache->conv_states : nullptr;
            if (conv_states == nullptr) {
                conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
                cb(conv_states, "conv_states", il);
                conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
                cb(conv_states, "conv_states_reshaped", il);
                if (gdn_cache) {
                    gdn_cache->conv_states = conv_states;
                }
            }

            ggml_tensor * qkv_mixed_t = ggml_transpose(ctx0, qkv_mixed);
            cb(qkv_mixed_t, "qkv_mixed_transposed", il);

            conv_input = ggml_concat(ctx0, conv_states, qkv_mixed_t, 0);
            cb(conv_input, "conv_input", il);

            if (write_state) {
                const auto    kv_head   = mctx_cur->get_head();
                const auto    mem_size  = mctx_cur->get_size();
                const int64_t row_count = (conv_kernel_size - 1) * conv_channels;
                const size_t  row_size  = ggml_row_size(conv_states_all->type, row_count);

                if (ubatch.parent) {
                    const int64_t W  = ubatch.n_seq_tokens;
                    const int64_t nk = conv_kernel_size - 1;
                    GGML_ASSERT(W <= (int64_t) cparams.n_rs_seq + 1 && "tree batch wider than the recurrent rollback slots");
                    llm_graph_input_tree * it = build_inp_tree(conv_kernel_size);

                    ggml_tensor * cols = ggml_cont(ctx0, ggml_transpose(ctx0, conv_input));
                    ggml_tensor * win  = ggml_get_rows(ctx0, cols, it->conv_idx);
                    win = ggml_reshape_4d(ctx0, win, conv_channels, nk, W, n_seqs);
                    win = ggml_cont(ctx0, ggml_permute(ctx0, win, 1, 0, 2, 3));
                    cb(win, "conv_state_tree", il);

                    ggml_tensor * src = ggml_reshape_3d(ctx0, win, row_count, W, n_seqs);
                    ggml_tensor * dst = ggml_view_3d(ctx0, conv_states_all, row_count, W, n_seqs,
                            (size_t) mem_size * row_size, conv_states_all->nb[1], (size_t) kv_head * row_size);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
                } else {
                    const int64_t K_rs = (int64_t) cparams.n_rs_seq + 1;
                    for (int64_t t = 1; t <= K_rs; ++t) {
                        const int64_t s_idx  = std::max<int64_t>(0, conv_input->ne[0] - conv_states->ne[0] - K_rs + t);
                        const int64_t s_slot = K_rs - t;

                        ggml_tensor * conv_state_last = ggml_view_3d(ctx0, conv_input,
                                conv_kernel_size - 1, conv_channels, n_seqs,
                                conv_input->nb[1], conv_input->nb[2],
                                ggml_row_size(conv_input->type, s_idx));
                        cb(conv_state_last, "conv_state_last", il);

                        ggml_tensor * conv_state_update = ggml_view_2d(ctx0, conv_states_all,
                                row_count, n_seqs, conv_states_all->nb[1],
                                (s_slot * mem_size + kv_head) * row_size);
                        cb(conv_state_update, "conv_state_update", il);

                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_state_last, conv_state_update));
                    }
                }
            }
        }

        state = gdn_cache ? gdn_cache->ssm_state : nullptr;
        if (state == nullptr) {
            state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs, ggml_get_rows_keep_type);
            state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
            cb(state, "state_predelta", il);
            if (gdn_cache) {
                gdn_cache->ssm_state = state;
            }
        }
    }

    ggml_tensor * conv_output_proper = build_ssm_conv(conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);

    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = ggml_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = ggml_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // if head keys and value keys are different, repeat to force tensors into matching shapes
    // note: need explicit repeat only if we are not using the fused GDN.
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (write_state && (gdn_cache == nullptr || !cparams.rs_replay)) {
        // Standard path (or final Euler pass when !rs_replay): build_recurrent_attn reads `state`
        // (our cached pre-loop state on looped passes) and commits the final state/snapshots.
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else if (cparams.rs_replay) {
        const int64_t n_pend   = (int64_t) cparams.n_rs_seq + 1;
        const int64_t S_k      = k_conv->ne[0];
        const int64_t H_k      = k_conv->ne[1];
        const int64_t S_v      = v_conv->ne[0];
        const int64_t H_v      = v_conv->ne[1];
        const int64_t g0       = gate->ne[0];
        const size_t  row_size = ggml_row_size(ssm_states_all->type, hparams.n_embd_s());

        ggml_tensor * spk  = mctx_cur->get_spk_l(il);
        ggml_tensor * spv  = mctx_cur->get_spv_l(il);
        ggml_tensor * spgb = mctx_cur->get_spgb_l(il);

        ggml_tensor * ck  = ggml_reshape_4d(ctx0, spk,  S_k, H_k,       n_pend, spk->ne[1]);
        ggml_tensor * cv  = ggml_reshape_4d(ctx0, spv,  S_v, H_v,       n_pend, spv->ne[1]);
        ggml_tensor * cgb = ggml_reshape_4d(ctx0, spgb, g0,  H_v, 2 * n_pend,   spgb->ne[1]);

        ggml_tensor * pk  = gdn_cache ? gdn_cache->pk  : nullptr;
        ggml_tensor * pv  = gdn_cache ? gdn_cache->pv  : nullptr;
        ggml_tensor * pgb = gdn_cache ? gdn_cache->pgb : nullptr;
        if (pk == nullptr) {
            const auto gather = [&](ggml_tensor * rows, ggml_tensor * c) {
                return ggml_reshape_4d(ctx0, build_rs(inp, rows, (int32_t) rows->ne[0], n_seqs),
                        c->ne[0], c->ne[1], c->ne[2], n_seqs);
            };
            pk  = gather(spk,  ck);
            pv  = gather(spv,  cv);
            pgb = gather(spgb, cgb);
            if (gdn_cache) {
                gdn_cache->pk  = pk;
                gdn_cache->pv  = pv;
                gdn_cache->pgb = pgb;
            }
        }

        const bool keep = n_seq_tokens >= 2 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1;
        ggml_tensor * result = ggml_gated_delta_net_ext(
                ctx0, q_conv, k_conv, v_conv, gate, beta, state, pk, pv, pgb, inp->rep_n, 1, keep);

        output = ggml_view_4d(ctx0, result, S_v, H_v, n_seq_tokens, n_seqs,
                ggml_row_size(result->type, S_v),
                ggml_row_size(result->type, S_v * H_v),
                ggml_row_size(result->type, S_v * H_v * n_seq_tokens), 0);
        cb(output, "attn_output", il);

        if (write_state) {
            const auto kv_head = mctx_cur->get_head();
            ggml_tensor * state_dst = ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs,
                    ssm_states_all->nb[1], kv_head * row_size);
            ggml_tensor * new_state = ggml_view_2d(ctx0, result, hparams.n_embd_s(), n_seqs,
                    ggml_row_size(result->type, hparams.n_embd_s()),
                    ggml_row_size(result->type, S_v * H_v * n_seq_tokens * n_seqs));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_dst));

            const int64_t n_st = std::min(n_seq_tokens, n_pend);
            const auto store = [&](ggml_tensor * x, ggml_tensor * c, int64_t t0) {
                ggml_tensor * x_st = ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], n_st, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0);
                ggml_tensor * dst  = ggml_view_4d(ctx0, c, x->ne[0], x->ne[1], n_st, n_seqs, c->nb[1], c->nb[2], c->nb[3],
                        kv_head * c->nb[3] + t0 * c->nb[2]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, x_st, dst));
            };
            store(k_conv, ck,  0);
            store(v_conv, cv,  0);
            store(gate,   cgb, 0);
            store(beta,   cgb, n_pend);
        }

        if (output->type != GGML_TYPE_F32) {
            output = ggml_cast(ctx0, output, GGML_TYPE_F32);
        }
    } else {
        // Intermediate Euler sub-step (!write_state): run GDN read-only from pre-loop `state`
        // without emitting any writeback to ssm_states_all.
        if (ubatch.parent) {
            ggml_tensor * gdn_out = ggml_gated_delta_net_tree(
                    ctx0, q_conv, k_conv, v_conv, gate, beta, state, build_inp_tree(hparams.ssm_d_conv)->parent);
            output = ggml_view_4d(ctx0, gdn_out,
                    head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                    ggml_row_size(gdn_out->type, head_v_dim),
                    ggml_row_size(gdn_out->type, head_v_dim * num_v_heads),
                    ggml_row_size(gdn_out->type, head_v_dim * num_v_heads * n_seq_tokens), 0);
        } else {
            auto attn_out = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state, il);
            output = attn_out.first;
        }
        cb(output, "attn_output", il);

        if (output->type != GGML_TYPE_F32) {
            output = ggml_cast(ctx0, output, GGML_TYPE_F32);
        }
    }

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_tokens, n_seqs, n_heads * head_dim]
    ggml_tensor * final_output = ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    cb(final_output, "final_output", il);

    ggml_set_compute_type(ctx0, act_type);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    // Reshape back to original dimensions
    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    cur = build_ffn(cur,
        model.layers[il].ffn_up, NULL, model.layers[il].ffn_up_s,
        model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
        model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35 MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // hparams.n_layer includes both main model layers and MTP layers. The MTP
    // layer is stored immediately after the main layers in model.layers[].
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);

        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd_w); it != hdmd->inv.end()) {
                tok_embd = hdmd->apply(ctx0, tok_embd, it->second, true);
            }
        }
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat, layer.nextn.eh_proj_s);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur, layer.wq_s);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    ggml_tensor * Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    ggml_tensor * Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    // no row of the result is read (e.g. the draft catch-up): only the K/V of this block are used
    if (n_outputs == 0 && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked) && mtp_kv_only_catchup_enabled()) {
        build_attn_kv_store(inp_attn, Kcur, Vcur, il);
        return;
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cur = build_mul_act(cur, gate_sigmoid);
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    cur = build_add_act(cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr, layer.ffn_up_s,
            layer.ffn_gate, nullptr, layer.ffn_gate_s,
            layer.ffn_down, nullptr, layer.ffn_down_s,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = build_add_act(cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    // [V141-BF16-ACT] the logits stay F32: with d2t / the draft top-k the LM head result is scattered before build_out_f32 sees it
    ggml_set_compute_type(ctx0, GGML_TYPE_F32);
    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    cur = build_lora_mm(head_w, cur, head_s);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
