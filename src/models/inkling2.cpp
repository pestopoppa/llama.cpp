#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer());
    hparams.n_ff_exp = 0;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        hparams.n_ff_exp = std::max(hparams.n_ff_exp, hparams.n_ff_exp_arr[il]);
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH,   hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT,   hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,     hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   hparams.f_log_scale_alpha);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);
    ml.get_key(LLM_KV_VOCAB_SIZE,                  hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED,         hparams.n_vocab_unpadded);
    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);
    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    // intake-3216 / upstream commit 1df2d97d45: canonical Inkling-2 log_scaling_n_floor is 8192
    // (stale 128000 silently disables log-N scaling below 128K context)
    if (hparams.n_log_scale_floor != 8192) {
        const char * allow_stale = std::getenv("LLAMA_INKLING2_ALLOW_STALE_FLOOR");
        if (allow_stale != nullptr && allow_stale[0] != '\0' && std::strcmp(allow_stale, "0") != 0) {
            LLAMA_LOG_WARN("%s: inkling2: accepting non-canonical attention.log_scale_floor=%u "
                           "(expected 8192 per upstream fix 1df2d97d45; stale 128000 disables log-N scaling below 128K) "
                           "because LLAMA_INKLING2_ALLOW_STALE_FLOOR=%s is set\n",
                           __func__, hparams.n_log_scale_floor, allow_stale);
        } else {
            throw std::runtime_error(format(
                "inkling2: invalid attention.log_scale_floor=%u; expected 8192 "
                "(upstream fix 1df2d97d45, stale 128000 disables log-N scaling below 128K; "
                "set LLAMA_INKLING2_ALLOW_STALE_FLOOR=1 to override)",
                hparams.n_log_scale_floor));
        }
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta,
                        hparams.situ_linear_beta, hparams.expert_weights_scale, hparams.f_final_logit_softcapping}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }
    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    uint64_t max_channels = 0;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used_il(il) ||
            hparams.n_expert_used_il(il) > hparams.n_expert || !hparams.n_ff_exp_il(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }
        max_channels = std::max<uint64_t>(max_channels, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }
    if (max_channels * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }
    hparams.n_sconv_channels = (uint32_t) max_channels;
    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader & ml) {
    // Fail-closed guard against PR #32187-era 1,260-tensor GGUFs before creating any tensors
    if (ml.get_tensor_meta("blk.0.shortconv_k.weight") != nullptr ||
        ml.get_tensor_meta("blk.0.ffn_res_score.weight") != nullptr ||
        ml.get_tensor_meta("blk.0.ffn_gate_exps.weight") != nullptr) {
        throw std::runtime_error("inkling2: incompatible PR #32187 1,260-tensor GGUF schema; expected merged #32217 1,092-tensor schema");
    }

    LLAMA_LOAD_LOCALS;
    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    tok_embd         = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,       "weight"),    {n_embd, hparams.n_vocab_padded}, 0);
    tok_norm         = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM,  "weight", 0), {n_embd}, 0);
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"),    {n_embd, hparams.n_vocab_padded}, 0);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"),    {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"),    {n_embd}, 0);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & l = layers[i];
        const int64_t nh       = hparams.n_head(i);
        const int64_t nk       = hparams.n_head_kv(i);
        const int64_t hd       = hparams.n_embd_head_k(i);
        const int64_t nr       = hparams.n_relative;
        const int64_t kernel   = hparams.n_shortconv_l_cache;
        const int64_t extent   = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;
        const int64_t n_ff_exp = hparams.n_ff_exp_il(i);

        l.wq             = create_tensor(tn(LLM_TENSOR_ATTN_Q,         "weight", i), {n_embd, nh*hd},  0);
        l.wk             = create_tensor(tn(LLM_TENSOR_ATTN_K,         "weight", i), {n_embd, nk*hd},  0);
        l.wv             = create_tensor(tn(LLM_TENSOR_ATTN_V,         "weight", i), {n_embd, nk*hd},  0);
        l.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), {nh*hd,  n_embd}, 0);
        l.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), {n_embd, nh*hd},  0);
        l.attn_rel       = create_tensor(tn(LLM_TENSOR_ATTN_REL,       "weight", i), {n_embd, nh*nr},  0);
        l.attn_rel_bias  = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS,  "weight", i), {nr,     extent}, 0);
        l.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {hd,     nh},     0);
        l.attn_rel_clip  = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP,  "weight", i), {nr,     nh},     0);
        l.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, nh},     0);
        l.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {kernel, nk*hd},  0);
        l.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {kernel, nk*hd},  0);
        l.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {kernel, n_embd}, 0);
        l.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {kernel, n_embd}, 0);

        if (hparams.is_swa(i)) {
            l.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            l.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd},         0);
            l.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd},         0);
            l.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd},         0);
            l.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, kernel*nk}, 0);
            l.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, kernel*nk}, 0);
        }

        if (i > 0) {
            l.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, 0);
        }
        l.ffn_res_query    = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY,    "weight", i), {n_embd}, 0);
        l.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        l.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

class llm_graph_input_inkling2_pos : public llm_graph_input_i {
public:
    const llama_kv_cache_context * cache[2]    = { nullptr, nullptr };
    ggml_tensor                  * distance[2] = { nullptr, nullptr };
    ggml_tensor                  * kv_idx[2]   = { nullptr, nullptr };
    ggml_tensor                  * kv_mask[2]  = { nullptr, nullptr };
    ggml_tensor                  * self_rows   = nullptr;
    uint32_t                       extent[2]   = { 0, 0 };
    bool                           can_gather  = false;

    bool can_reuse(const llm_graph_params & params) override {
        const auto * memory = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);
        cache[0] = memory->get_attn()->get_base();
        cache[1] = memory->get_attn()->get_swa();
        if (self_rows && self_rows->ne[0] != params.ubatch.n_tokens) {
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (!distance[i] || !distance[i]->buffer) {
                continue;
            }
            const uint32_t n_kv_gather = can_gather ? cache[i]->get_n_kv_pos_gather() : 0;
            const bool want_gather = n_kv_gather > 0;
            const bool have_gather = kv_idx[i] != nullptr;
            if (want_gather != have_gather) {
                return false;
            }
            const uint32_t expected_n_kv = want_gather ? n_kv_gather : cache[i]->get_n_kv();
            if (distance[i]->ne[0] != expected_n_kv || distance[i]->ne[1] != params.ubatch.n_tokens) {
                return false;
            }
            if (want_gather && (kv_idx[i]->ne[0] != expected_n_kv ||
                    kv_mask[i]->ne[0] != expected_n_kv || kv_mask[i]->ne[1] != params.ubatch.n_tokens)) {
                return false;
            }
        }
        return true;
    }

    void set_input(const llama_ubatch * ubatch) override {
        for (int i = 0; i < 2; ++i) {
            if (kv_idx[i] && kv_idx[i]->buffer) {
                cache[i]->set_input_k_idxs_pos_gather(
                        kv_idx[i], kv_mask[i], ubatch,
                        (distance[i] && distance[i]->buffer) ? distance[i] : nullptr,
                        extent[i]);
            } else if (distance[i] && distance[i]->buffer) {
                cache[i]->set_input_relative_pos(distance[i], ubatch, extent[i]);
            }
        }
        if (self_rows && self_rows->buffer) {
            std::vector<int32_t> rows(self_rows->ne[0]);
            std::iota(rows.begin(), rows.end(), 0);
            ggml_backend_tensor_set(self_rows, rows.data(), 0, ggml_nbytes(self_rows));
        }
    }
};

ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }
    auto * norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur)));
    norm = ggml_scale_bias(ctx0, norm, 1.0f, 1e-6f);
    auto * factor = ggml_div(ctx0, ggml_fill(ctx0, norm, threshold), norm);
    return ggml_mul(ctx0, cur, ggml_clamp(ctx0, factor, 0.0f, 1.0f));
}

ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    auto * states = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    for (auto * block : blocks) {
        states = ggml_concat(ctx0, ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens), states, 1);
    }
    states = ggml_rms_norm(ctx0, states, 1e-6f);
    ggml_tensor * q = query->type == GGML_TYPE_F32 ? query : ggml_cast(ctx0, query, GGML_TYPE_F32);
    auto * queries = ggml_reshape_3d(ctx0, ggml_repeat_4d(ctx0, q, n_embd, q->ne[1], n_tokens, 1), n_embd, q->ne[1], n_tokens);
    auto * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf((float) n_embd), 0.0f);
    return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
}

ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur, ggml_tensor * weight, ggml_tensor * dynamic,
        ggml_tensor * state, ggml_tensor * history, llm_graph_input_rs * inp, int64_t offset) {
    const int64_t kernel   = hparams.n_shortconv_l_cache;
    const int64_t channels = cur->ne[0];
    const int64_t nt       = ubatch.n_seq_tokens;
    const int64_t ns       = ubatch.n_seqs;
    auto * past = ggml_view_3d(ctx0, history, kernel - 1, channels, ns, history->nb[1], history->nb[2], offset*history->nb[1]);
    auto * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, channels, nt, ns));
    x = ggml_concat(ctx0, past, x, 0);
    build_conv_state_store(inp, state, x, kernel - 1, offset*(kernel - 1)*ggml_element_size(state));
    auto * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, channels, n_tokens);
    if (dynamic) {
        const int64_t heads = dynamic->ne[0]/kernel;
        dynamic = ggml_reshape_3d(ctx0, dynamic, kernel, heads, n_tokens);
        for (int64_t lag = 0; lag < kernel; ++lag) {
            auto * tap = ggml_view_3d(ctx0, dynamic, 1, heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            auto * window = ggml_view_3d(ctx0, x, nt, channels, ns, x->nb[1], x->nb[2], (kernel - 1 - lag)*x->nb[0]);
            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, channels/heads, heads, n_tokens);
            auto * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), channels, n_tokens);
            out = ggml_add(ctx0, out, term);
        }
    }
    return ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((float) ((dynamic ? 2 : 1)*kernel + 1)));
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    ggml_tensor * gate = ggml_concat(ctx0, ggml_rms_norm(ctx0, cur, 1e-6f), ggml_rms_norm(ctx0, message, 1e-6f), 0);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl], gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    GGML_ASSERT(ubatch.n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == ubatch.n_seq_tokens * ubatch.n_seqs);

    auto * inp       = build_inp_mem_hybrid_iswa();
    attn             = inp->get_attn();
    recr             = inp->get_recr();
    auto * positions = build_inp_pos();
    out_ids          = build_inp_out_ids();

    // SWA-wrap / interleaved-unified GET_ROWS gather path (69437b7):
    // When physical cells are no longer position-contiguous (wrapped SWA ring or interleaved
    // multi-slot unified cache), gather the active cells in position order before attention so
    // the per-head relative bias/mask and K/V views stay bounded by the startup reservation.
    const bool can_gather = cparams.flash_attn && cparams.causal_attn;

    auto rel = std::make_unique<llm_graph_input_inkling2_pos>();
    rel->cache[0]   = attn->mctx->get_base();
    rel->cache[1]   = attn->mctx->get_swa();
    rel->extent[0]  = hparams.n_relative_extent;
    rel->extent[1]  = hparams.n_swa;
    rel->can_gather = can_gather;

    for (int i = 0; i < 2; ++i) {
        const uint32_t n_kv_gather = can_gather ? rel->cache[i]->get_n_kv_pos_gather() : 0;
        const int64_t  n_kv_i      = n_kv_gather > 0 ? (int64_t) n_kv_gather : (int64_t) rel->cache[i]->get_n_kv();
        distances[i] = rel->distance[i] = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv_i, n_tokens);
        ggml_set_input(distances[i]);
        if (n_kv_gather > 0) {
            kv_idx[i]  = rel->kv_idx[i]  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_kv_i);
            kv_mask[i] = rel->kv_mask[i] = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv_i, n_tokens);
            ggml_set_input(kv_idx[i]);
            ggml_set_input(kv_mask[i]);
        }
    }
    self_rows = rel->self_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(self_rows);
    ggml_set_name(self_rows, "attn_inp_rows");
    res->add_input(std::move(rel));

    auto * cur = build_inp_embd(model.tok_embd);
    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, positions, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/(float) hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
    ggml_build_forward_expand(gf, tau);

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(
        int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & l    = model.layers[il];
    const bool    swa = hparams.is_swa(il);
    const int64_t nh  = hparams.n_head(il);
    const int64_t nk  = hparams.n_head_kv(il);
    const int64_t hd  = hparams.n_embd_head_k(il);
    const int64_t kv  = nk*hd;

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        auto * v = ggml_view_2d(ctx0, messages, n_embd, n_tokens, messages->nb[2], ctrl*messages->nb[1]);
        return ggml_is_contiguous(v) ? v : ggml_cont(ctx0, v);
    };

    auto * state   = recr->mctx->get_r_l(il);
    auto * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    auto * residual = cur;
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (l.attn_res_query) {
        auto * mixed = mix(blocks, cur, l.attn_res_query);
        if (swa) {
            auto * v = ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], 0);
            inputs[0] = inputs[1] = inputs[2] = ggml_is_contiguous(v) ? v : ggml_cont(ctx0, v);
        } else {
            for (int j = 0; j < 3; ++j) {
                auto * v = ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], j*mixed->nb[1]);
                inputs[j] = ggml_is_contiguous(v) ? v : ggml_cont(ctx0, v);
            }
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
            ggml_build_forward_expand(gf, inputs[j]);
        }
    }

    if (swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], l.attn_norm, nullptr, LLM_NORM_RMS, il);
            ggml_build_forward_expand(gf, inputs[j]);
        }
    } else if (swa) {
        inputs[0] = build_norm(inputs[0], l.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], l.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], l.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], l.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
        for (int j = 0; j < 3; ++j) {
            ggml_build_forward_expand(gf, inputs[j]);
        }
    }

    auto * q = build_lora_mm(l.wq, inputs[0]);
    auto * k_cur = build_lora_mm(l.wk, inputs[1]);
    auto * v_cur = build_lora_mm(l.wv, inputs[2]);
    // Hoist dynamic conv projections before convolve() so no MUL_MAT interleaves between ssm_conv and scale_n
    auto * k_dyn = swa ? nullptr : build_lora_mm(l.attn_k_conv_proj, inputs[1]);
    auto * v_dyn = swa ? nullptr : build_lora_mm(l.attn_v_conv_proj, inputs[2]);
    if (k_dyn) {
        ggml_build_forward_expand(gf, k_dyn);
    }
    if (v_dyn) {
        ggml_build_forward_expand(gf, v_dyn);
    }
    auto * k = convolve(k_cur, l.attn_k_conv, k_dyn, state, history, recr, 0);
    auto * v = convolve(v_cur, l.attn_v_conv, v_dyn, state, history, recr, kv);
    auto * r = build_lora_mm(l.attn_rel, inputs[0]);
    ggml_tensor * sinks = nullptr;
    if (n_tokens == 1) {
        sinks = build_lora_mm(l.attn_sink_proj, inputs[0]);
        // Keep attn_rel + attn_sink_proj adjacent in M=1 graph order so twin-GEMV fusion pairs them
        ggml_build_forward_expand(gf, r);
        ggml_build_forward_expand(gf, sinks);
    }

    q = clip(ggml_reshape_3d(ctx0, q, hd, nh, n_tokens), l.attn_q_clip, hparams.f_qk_clip);
    k = clip(ggml_reshape_3d(ctx0, k, hd, nk, n_tokens), nullptr, hparams.f_qk_clip);
    v = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, v, hd, nk, n_tokens), hparams.f_norm_rms_eps);
    r = clip(ggml_reshape_3d(ctx0, r, hparams.n_relative, nh, n_tokens), l.attn_rel_clip, hparams.f_relative_clip);
    if (!swa) {
        q = ggml_mul(ctx0, q, tau);
        r = ggml_mul(ctx0, r, tau);
    }

    const bool use_gather = kv_idx[swa] != nullptr;
    const int64_t n_kv = distances[swa]->ne[0];
    auto * mask = use_gather
        ? ggml_reshape_4d(ctx0, kv_mask[swa], n_kv, n_tokens, 1, 1)
        : (swa ? attn->get_kq_mask_swa() : attn->get_kq_mask());
    const int64_t streams = mask->ne[3];
    GGML_ASSERT(n_tokens % streams == 0);
    const int64_t n_tps = n_tokens / streams;

    if (!sinks) {
        sinks = build_lora_mm(l.attn_sink_proj, inputs[0]);
    }
    // project r on the bias table first, then gather by distance: only the gathered bias is n_kv x n_tokens x nh
    auto * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, l.attn_rel_bias, 0, 1, 0, 0), r);
    if (cparams.flash_attn) {
        // exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))).
        table = ggml_sub(ctx0, table, ggml_reshape_3d(ctx0, sinks, 1, nh, n_tokens));
    } else {
        // build_attn scales the bias along with QK; FA adds the mask after scaling QK.
        table = ggml_scale(ctx0, table, sqrtf((float) hd));
    }
    table = ggml_cont(ctx0, ggml_permute(ctx0, table, 1, 0, 2, 3));

    ggml_tensor * bias    = nullptr;
    ggml_tensor * fa_mask = nullptr;
    if (cparams.flash_attn) {
        // PR #32752: the bias of all rows at once is n_kv x n_tokens x nh in F32, which explodes at long context;
        // full-attention layers write the F16 per-head mask in at most 32 query-row chunks.
        const int64_t n_bucket = table->ne[1];
        const int64_t n_rows   = swa ? n_tps : std::max<int64_t>(32, (n_tps + 31) / 32);
        if (n_rows >= n_tps) {
            bias = ggml_get_rows(ctx0, table, distances[swa]);
            bias = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, bias, nh, n_kv, n_tps, streams), 2, 0, 1, 3));
            ggml_tensor * mask_f32 = mask->type == GGML_TYPE_F32 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F32);
            fa_mask = ggml_cast(ctx0, ggml_add(ctx0, bias, mask_f32), GGML_TYPE_F16);
            bias    = nullptr;
        } else {
            // copy input once to device rather than per-chunk
            ggml_tensor * rel_pos  = ggml_cont(ctx0, distances[swa]);
            ggml_tensor * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);
            fa_mask = ggml_repeat_4d(ctx0, mask_f16, n_kv, n_tps, nh, streams);

            for (int64_t i0 = 0; i0 < n_tps; i0 += n_rows) {
                const int64_t n = std::min(n_rows, n_tps - i0);

                ggml_tensor * bias_chunk = ggml_view_4d(ctx0, table, nh, n_bucket, n, streams,
                        table->nb[1], table->nb[2], n_tps * table->nb[2], i0 * table->nb[2]);
                ggml_tensor * pos_chunk  = ggml_view_3d(ctx0, rel_pos, n_kv, n, streams,
                        rel_pos->nb[1], n_tps * rel_pos->nb[1], i0 * rel_pos->nb[1]);
                ggml_tensor * mask_chunk = ggml_view_4d(ctx0, mask, n_kv, n, 1, streams,
                        mask->nb[1], mask->nb[2], mask->nb[3], i0 * mask->nb[1]);

                ggml_tensor * cur_b = ggml_get_rows(ctx0, bias_chunk, pos_chunk);
                cur_b = ggml_cont(ctx0, ggml_permute(ctx0, cur_b, 2, 0, 1, 3));
                cur_b = ggml_add(ctx0, cur_b,
                        mask_chunk->type == GGML_TYPE_F32 ? mask_chunk : ggml_cast(ctx0, mask_chunk, GGML_TYPE_F32));

                fa_mask = ggml_set_rows(ctx0, fa_mask, cur_b,
                        ggml_view_1d(ctx0, self_rows, n, i0 * ggml_element_size(self_rows)));

                ggml_build_forward_expand(gf, fa_mask);
            }
        }
        if (zero_sinks == nullptr || zero_sinks_nh != nh) {
            zero_sinks    = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, nh), 0.0f);
            zero_sinks_nh = nh;
        }
        sinks = zero_sinks;
    } else {
        bias = ggml_get_rows(ctx0, table, distances[swa]);
        bias = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, bias, nh, n_kv, n_tps, streams), 2, 0, 1, 3));
        sinks = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0,
                ggml_reshape_3d(ctx0, sinks, nh, n_tps, streams), 1, 0, 2, 3)), 1, n_tps, nh, streams);
    }

    if (use_gather) {
        const auto * mctx_cur = swa ? attn->mctx->get_swa() : attn->mctx->get_base();
        auto * k_rot = swa ? attn->self_k_rot_swa : attn->self_k_rot;
        auto * v_rot = swa ? attn->self_v_rot_swa : attn->self_v_rot;
        if (k_rot) {
            q = llama_mul_mat_hadamard(ctx0, q, k_rot);
            k = llama_mul_mat_hadamard(ctx0, k, k_rot);
        }
        if (v_rot) {
            v = llama_mul_mat_hadamard(ctx0, v, v_rot);
        }
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, v);
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, swa ? attn->get_k_idxs_swa() : attn->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, swa ? attn->get_v_idxs_swa() : attn->get_v_idxs(), il));

        ggml_tensor * k_all = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v_all = mctx_cur->get_v(ctx0, il);
        GGML_ASSERT(k_all->ne[3] == 1 && v_all->nb[1] <= v_all->nb[2]);

        auto gather_kv = [&](ggml_tensor * t) {
            ggml_tensor * rows = ggml_view_2d(ctx0, t, t->ne[0]*t->ne[1], t->ne[2], t->nb[2], 0);
            ggml_tensor * g    = ggml_get_rows(ctx0, rows, kv_idx[swa]);
            const ggml_type dst_type = (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16)
                ? t->type : GGML_TYPE_F16;
            if (g->type != dst_type) {
                g = ggml_cast(ctx0, g, dst_type);
            }
            return ggml_reshape_4d(ctx0, g, t->ne[0], t->ne[1], n_kv, 1);
        };
        ggml_tensor * k_g = gather_kv(k_all);
        ggml_tensor * v_g = gather_kv(v_all);

        cur = build_attn_mha(q, k_g, v_g, bias, fa_mask, sinks, nullptr, 1.0f/sqrtf((float) hd), il);
        cb(cur, "kqv_out", il);
        if (v_rot) {
            cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
        }
    } else {
        cur = build_attn(attn, nullptr, nullptr, nullptr, q, k, v, bias, sinks, nullptr, 1.0f/sqrtf((float) hd), il, fa_mask);
    }

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, build_lora_mm(l.wqkv_gate, inputs[0])));
    cur = convolve(build_lora_mm(l.wo, cur), l.attn_post_conv, nullptr, state, history, recr, 2*kv);
    cb(cur, "attn_out", il);
    if ((uint32_t) ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(residual);
    } else {
        cur = ggml_add(ctx0, residual, cur);
    }

    residual = cur;
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, l.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    cur = build_moe_ffn(cur, l.ffn_gate_inp, nullptr, nullptr, l.ffn_down_exps, l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used_il(il), LLM_FFN_SITU, true, hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID, il, nullptr, l.ffn_gate_up_exps,
            l.ffn_up_exps_s, l.ffn_gate_exps_s, l.ffn_down_exps_s);
    cur = convolve(cur, l.ffn_post_conv, nullptr, state, history, recr, 2*kv + n_embd);
    cb(cur, "ffn_out", il);
    cur = ggml_add(ctx0, residual, cur);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_layer_inp[n_layer] = cur;
    if (cparams.embeddings_layer_inp[n_layer]) {
        ggml_build_forward_expand(gf, cur);
    }
    if (cparams.embeddings_nextn && !cparams.embeddings_nextn_masked) {
        res->t_h_nextn = cur;
        ggml_build_forward_expand(gf, cur);
    }
    if (out_ids) {
        cur = ggml_get_rows(ctx0, cur, out_ids);
    }
    if (cparams.embeddings_nextn && cparams.embeddings_nextn_masked) {
        res->t_h_nextn = cur;
    }
    res->t_embd = cur;

    if (!cparams.embeddings) {
        cur = build_lora_mm(model.output, cur);
        ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
        const float cap = hparams.f_final_logit_softcapping;
        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
        auto * logits_v = ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0);
        cur = ggml_is_contiguous(logits_v) ? logits_v : ggml_cont(ctx0, logits_v);
        res->t_logits = cur;
        cb(cur, "result_output", -1);
    }

    ggml_build_forward_expand(gf, cur);
}

llama_model_inkling2::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params), model(model) {
    auto * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = cur;
        if (cparams.embeddings_layer_inp[il]) {
            ggml_build_forward_expand(gf, cur);
        }
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
