#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-mtp-svd.h"
#include "llama-mtp-svd-ops.h"
#include "llama-mtp-vocab.h"
#include "llama-mtp-vocab-ops.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstring>
#include <mutex>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

// [V141-BF16-ACT] ported from upstream MIT llama.cpp fa786e7e9 (#33975): with BF16 activations the blocks run in BF16,
// the hc residual/mixer, the gated delta net, the QSA selection, PLE and the logits stay F32
static ggml_tensor * qwen4exp_to_f32(ggml_context * ctx, ggml_tensor * x) {
    return x->type == GGML_TYPE_F32 ? x : ggml_cast(ctx, x, GGML_TYPE_F32);
}

// WAVE 17A: schedule only single-token siblings; backend validates types/layouts.
static bool q8mf_quad_w17a_graph_on() {
#if defined(GGML_USE_HIP)
    const char * v = getenv("GGML_HIP_Q8MF_QUAD_W17A");
    return v == nullptr || atoi(v) != 0;
#else
    return false;
#endif
}

// WAVE 16B: scheduling only; preserve the original graph when disabled.
static bool q8mf_triple_w16b_graph_on() {
#if defined(GGML_USE_HIP)
    const char * v = getenv("GGML_HIP_Q8MF_TRIPLE_W16B");
    return v == nullptr || atoi(v) != 0;
#else
    return false;
#endif
}

// LLAMA_MTP_DRAFT_VOCAB_TOP=<K> (default 0 = off): the MTP draft head scores only token ids [0, K) through a zero-copy
// view of the first K head rows, with -inf elsewhere. Ignored when the file-based LLAMA_MTP_DRAFT_VOCAB is set.
// Returns 0 when off, or when a row view of head_w would be invalid (repacked/AMX layout, EXL3 side tensors).
static int64_t mtp_draft_vocab_top(const ggml_tensor * head_w) {
    const char * file = getenv("LLAMA_MTP_DRAFT_VOCAB");
    const char * top  = getenv("LLAMA_MTP_DRAFT_VOCAB_TOP");
    if ((file && *file) || !top) {
        return 0;
    }
    char * end = nullptr;
    const long long K = strtoll(top, &end, 10);
    if (end == top || *end != '\0' || K <= 0 || K >= head_w->ne[1]) {
        return 0;
    }
    const char * bn = head_w->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(head_w->buffer)) : "";
    if (head_w->extra || ggml_type_is_exl3(head_w->type) || strstr(bn, "REPACK") || strstr(bn, "AMX")) {
        return 0;
    }
    static std::once_flag once;
    std::call_once(once, [&] {
        fprintf(stderr, "[mtp-vocab-top] INFO: LLAMA_MTP_DRAFT_VOCAB_TOP ACTIVE: zero-copy K %lld of vocab %lld (0 MB extra RAM)\n",
                K, (long long) head_w->ne[1]);
    });
    return K;
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    GGML_ASSERT(hparams.ssm_d_conv  > 0 && hparams.ssm_d_inner > 0 && hparams.ssm_d_state > 0 &&
                hparams.ssm_dt_rank > 0 && hparams.ssm_n_group > 0);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    GGML_ASSERT(hparams.dsv4_hc_mult > 0 && hparams.hc_low_rank > 0);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    GGML_ASSERT(hparams.indexer_n_head > 0
             && hparams.indexer_head_size > 0
             && hparams.indexer_top_k > 0);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        GGML_ASSERT(n_ple == 1 && "qwen4exp supports only one PLE layer");
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        GGML_ASSERT(hparams.ple_conv_kernel > 0 && hparams.n_embd_per_layer > 0);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        GGML_ASSERT(full_attn_interval > 0);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break; // Qwen4-35B-A3B (upstream #33626)
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    // a draft-only export declares the full block count but ships the MTP block alone.
    const bool mtp_only    = (hparams.n_layer_nextn > 0) && (ml.get_weight("blk.0.hc_attn_norm.weight") == nullptr);
    const int  trunk_flags = mtp_only ? TENSOR_NOT_REQUIRED : 0;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // no output_norm: this mixer carries it. the MTP head has its own in nextn.hc_head_*.
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape (upstream 41abbfd59)
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target; n_rows is padded, so read it back
    if (hparams.ple_n_heads > 0) {
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        const auto & ple_w = ml.require_weight(ple_name.c_str());
        const int64_t ple_rows = ple_w.tensor->ne[1];

        // sanity check
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if ((int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h] > ple_rows) {
                throw std::runtime_error(format("PLE head %u range exceeds the %" PRId64 " table rows", h, ple_rows));
            }
        }
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
    }

    const int mtp_flags = !ml.load_mtp ? TENSOR_SKIP : 0;

    for (int il = 0; il < (int) hparams.n_layer_all; ++il) {
        auto & layer = layers[il];

        const int flags = il < n_layer ? trunk_flags : mtp_flags;

        const int64_t n_ff_exp   = hparams.n_ff_exp   ? hparams.n_ff_exp   : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes (upstream #31028),
        // else the separate ones (older GGUFs and the synthetic oracle)
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        // dense-FFN variant (upstream #33626)
        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            if (il < n_layer) {
                continue;
            }
        } else {
            layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
            create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

            layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
            layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
            layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
            layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
        }

        if (il < n_layer) {
            continue;
        }

        layer.nextn.enorm   = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,   "weight", il), { n_embd }, flags);
        layer.nextn.hnorm   = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,   "weight", il), { hc_dim }, flags);
        layer.nextn.eh_proj = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", il), { 2 * n_embd, n_embd }, flags);

        layer.nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, flags);
        layer.nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, flags);

        // absent when mtp_use_dedicated_embeddings=false (qwen4exp); the head falls back to the trunk's.
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// Returns the mixed [n_embd, T] stream; `inject` gets the [hc, T] scatter weights.
ggml_tensor * llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        ggml_tensor ** inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // [V141-BF16-ACT] the hc residual and the hc mixer stay F32 (MEAN_D1 and the hc fusions are F32-only on v14.1),
    // only the blocks between hc_mix and hc_combine run in the activation type
    llm_graph_compute_type_scope ct(ctx0, GGML_TYPE_F32);
    x = qwen4exp_to_f32(ctx0, x);

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w). RMS_NORM and MUL are adjacent so the backends fuse them.
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    if (w_down_inject) {
        // merged weight (upstream #31028): one matmul, scale the combined rows, then split
        // lo = the hc_down rows, *inject = the hc_inject rows (already 1/hc scaled; combine skips its scale)
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        if (inject) {
            *inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
            cb(*inject, "hc_inject", il);
        }
        lo = ggml_silu(ctx0, lo);
    } else {
        lo = build_lora_mm(w_down, xn);
        if (inject) {
            // Schedule hc_inject right after hc_down while xn is hot in L1/L2 (enabling sibling quant reuse)
            // and before the block body so its tiny [hc, nt] output cannot alias block_out and block HC_FUSE_COMBINE.
            *inject = build_lora_mm(w_inject, xn);
            cb(*inject, "hc_inject", il);
            ggml_build_forward_expand(gf, *inject);
        }
        lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));
    }
    ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(w_up, lo));
    cb(gate, "hc_gate", il);

    ggml_tensor * gated = ggml_mul(ctx0, xn, gate);
    // collapse the streams by their mean: mean over the hc column dim in one
    // parallel op (no transpose, no copy, same accumulation order as the
    // view+add chain it replaces)
    gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);
    ggml_tensor * mixed = ggml_mean_d1(ctx0, gated);
    mixed = ggml_reshape_2d(ctx0, mixed, n_embd, nt);
    cb(mixed, "hc_mixed", il);

    return mixed;
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il,
        bool          inject_scaled) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // [V141-BF16-ACT] a BF16 block output joins the F32 residual
    block_out = block_out->type == residual->type ? block_out : ggml_cast(ctx0, block_out, residual->type);
    inject    = inject->type    == residual->type ? inject    : ggml_cast(ctx0, inject,    residual->type);

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject_scaled ? inject : ggml_scale(ctx0, inject, 1.0f / (float) hc));
    w = ggml_scale(ctx0, w, 2.0f);
    w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

    ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
    b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

    ggml_tensor * cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    cb(cur, "hc_combine", il);

    return cur;
}

// mean over the hyper-connection streams: [n_embd, hc, n_tokens] -> [n_embd, n_tokens]
// mirrors deepseek4.cpp dsv4_hc_mean so DFlash2 target-hidden taps match the trained 4-stream mean.
static ggml_tensor * qwen4exp_hc_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t hc = x->ne[1];

    ggml_tensor * acc = ggml_view_2d(ctx, x, x->ne[0], x->ne[2], x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, x->ne[0], x->ne[2], x->nb[2], s*x->nb[1]));
    }
    return ggml_scale(ctx, acc, 1.0f/hc);
}

llama_model_qwen4exp::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);

    const bool want_last_layer_inp =
        (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer];

    GGML_ASSERT(!(cparams.layer_inp_attn_mix && want_last_layer_inp) && "attn_mix tap is undefined at n_layer");

    for (int il = 0; il < n_layer; ++il) {
        const bool want_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (want_layer_inp && !cparams.layer_inp_attn_mix) {
            res->t_layer_inp[il] = qwen4exp_hc_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), mctx_hyb, res_hc, il);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                &inject, il);

        ggml_build_forward_expand(gf, cur);

        if (want_layer_inp && cparams.layer_inp_attn_mix) {
            // copy: `cur` is a view (no backend assignment to read back), and keeping it unflagged
            // leaves its name and the HC mix fusion alone
            res->t_layer_inp[il] = ggml_cont(ctx0, cur);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, cur, inp_pos, sections, il);
        }

        // an unmasked MTP or final-layer DFlash export needs every token's row, so defer gather until after export.
        const bool gather_now = (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked) && !want_last_layer_inp;

        if (il == n_layer - 1 && inp_out_ids && gather_now) {
            // everything below is per token, so drop the rows that produce no output
            cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
            inject = ggml_get_rows(ctx0, inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, inject, il, model.layers[il].hc_attn_down_inject != nullptr);

        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                &inject, il);

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, inject, il, model.layers[il].hc_ffn_down_inject != nullptr);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    if (want_last_layer_inp) {
        res->t_layer_inp[n_layer] = qwen4exp_hc_mean(ctx0, res_hc);
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
    }

    // export res_hc itself, never a reshape view: a pure view gets no backend assignment to read back.
    if (cparams.embeddings_nextn) {
        cb(res_hc, "h_nextn", -1);
        res->t_h_nextn = res_hc;

        if ((!cparams.embeddings_nextn_masked || want_last_layer_inp) && inp_out_ids) {
            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }
    } else if (want_last_layer_inp && inp_out_ids) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, nullptr, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for qwen4exp. Attends densely: QSA only prunes context
// past a 2048-token budget, so dense is a numerical superset and drafts are verified regardless.
// TODO: wire up QSA here for long-context draft fidelity.
// [TAG_MTP_DRAFT_WINDOW] LLAMA_MTP_DRAFT_WINDOW / LLAMA_MTP_DRAFT_SINK (default off) mask this head to sink+window cells.
llama_model_qwen4exp::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params) :
    graph(model, params, no_build_t{}) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN4EXP MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN4EXP MTP currently only supports a single MTP block");
    GGML_ASSERT(ubatch.token && "QWEN4EXP MTP requires token input");

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) hc_dim && "QWEN4EXP MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj      && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm        && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm        && "MTP block missing nextn.hnorm");
    GGML_ASSERT(layer.nextn.hc_head_norm && "MTP block missing nextn.hc_head_norm");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto inp = std::make_unique<llm_graph_input_embd_h>(hc_dim);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hc_dim, n_tokens);
    ggml_set_input(inp->embd);

    inp->device_h = cparams.dflash_dev_inject != nullptr;
    if (inp->device_h) {
        inp->h = ggml_view_2d(ctx0, cparams.dflash_dev_inject, hc_dim, n_tokens,
                hc_dim * sizeof(float), cparams.dflash_dev_inject_offset * hc_dim * sizeof(float));
    } else {
        inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hc_dim, n_tokens);
        ggml_set_input(inp->h);
    }
    ggml_set_name(inp->h, "mtp_h_input");

    ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
    ggml_tensor * tok_embd   = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h_in = inp->h;
    ggml_tensor * h_state = ggml_reshape_3d(ctx0, h_in, n_embd, hc, n_tokens);
    cb(h_state, "mtp_h_state", il);

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    // PR #33778 (0a069810) is model-gated (QWEN4-MTP-HNORM-AB-1): global hc*n_embd RMS helps Qwen4-35B-A3B but
    // hurts Qwen3.8-Flash-Next, which needs per-stream n_embd RMS. LLAMA_QWEN4_MTP_HNORM_GLOBAL=1|0|auto overrides.
    const char * hnorm_env = getenv("LLAMA_QWEN4_MTP_HNORM_GLOBAL");
    bool hnorm_global = !(hparams.n_embd == 2560 ||
            model.name.find("3.8")        != std::string::npos ||
            model.name.find("Flash-Next") != std::string::npos);
    if (hnorm_env && std::string(hnorm_env) == "1") {
        hnorm_global = true;
    } else if (hnorm_env && std::string(hnorm_env) == "0") {
        hnorm_global = false;
    }

    static std::once_flag hnorm_log_once;
    std::call_once(hnorm_log_once, [&]() {
        fprintf(stderr, "[qwen4exp-mtp] INFO: hnorm mode=%s (n_embd=%u, n_layer=%u, model=%s)\n",
                hnorm_global ? "global" : "per-stream", hparams.n_embd, hparams.n_layer(), model.name.c_str());
    });

    ggml_tensor * h_norm = hnorm_global
            ? ggml_rms_norm(ctx0, h_in, hparams.f_norm_rms_eps)
            : ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, h_state, hparams.f_norm_rms_eps), hc_dim, n_tokens);
    h_norm = ggml_mul(ctx0, h_norm, layer.nextn.hnorm);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each (PR #33702)
    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0); // [2*n_embd, hc, n_tokens]
    cb(concat, "mtp_concat", il);

    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj,
            ggml_reshape_2d(ctx0, concat, 2 * n_embd, hc * n_tokens),
            layer.nextn.eh_proj_s);
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = build_hc_mix(res_hc,
            layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject,
            &inject, il);
    cb(cur, "mtp_hc_attn_pre", il);

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur, layer.wq_s);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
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
    cb(Qcur, "mtp_Qcur", il);
    cb(Kcur, "mtp_Kcur", il);

    // no row of the result is read (e.g. the draft catch-up): only the K/V of this block are used
    if (n_outputs == 0 && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked) && mtp_kv_only_catchup_enabled()) {
        build_attn_kv_store(inp_attn, Kcur, Vcur, il);
        return;
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    // [TAG_FA_SPLIT_KV_OVERRIDE] LLAMA_MTP_DRAFT_FA_SPLIT_KV (unset/0 = follow GGML_FA_SPLIT_KV, 1 = on,
    // 2 = off): scope the CPU split-KV decode path to the draft head's attention only
    {
        static const int32_t draft_split_kv = [](){
            const char * e = getenv("LLAMA_MTP_DRAFT_FA_SPLIT_KV");
            const int v = e ? atoi(e) : 0;
            return (int32_t) ((v == 1 || v == 2) ? v : 0);
        }();
        fa_split_kv_override = draft_split_kv;
    }
    cur = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    fa_split_kv_override = 0;
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cb(cur, "mtp_attn_gated", il);

    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    if (inp_out_ids) {
        cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
        inject = ggml_get_rows(ctx0, inject, inp_out_ids);

        res_hc = ggml_reshape_2d(ctx0, res_hc, hc_dim, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    res_hc = build_hc_combine(res_hc, cur, inject, il, layer.hc_attn_down_inject != nullptr);
    cb(res_hc, "mtp_hc_attn_post", il);

    cur = build_hc_mix(res_hc,
            layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject,
            &inject, il);
    cb(cur, "mtp_hc_ffn_pre", il);

    cur = build_layer_ffn(cur, il);
    cb(cur, "mtp_ffn_out", il);

    res_hc = build_hc_combine(res_hc, cur, inject, il, layer.hc_ffn_down_inject != nullptr);
    cb(res_hc, "mtp_hc_ffn_post", il);

    // the next draft step re-enters here, so export the wide stream before it is collapsed.
    cb(res_hc, "h_nextn", -1);
    res->t_h_nextn = res_hc;

    cur = build_hc_mix(res_hc,
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, nullptr, -1);
    cb(cur, "mtp_hc_head", -1);

    // no res->t_embd: it is n_embd wide, but the context sizes that buffer by n_embd_out.

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    GGML_ASSERT(head_w && "QWEN4EXP MTP: missing LM head (nextn.shared_head_head or model.output)");

    // DRAFT-HEAD-SVD-CPU: LLAMA_MTP_DRAFT_HEAD_SVD=<factors> swaps the full draft head for a rank-r pre-score plus exact
    // logits on the top-C rows (-inf elsewhere). Draft graph only; the trunk head (graph above) is untouched.
    const llama_mtp_svd * svd = (head_s == nullptr && cur->ne[1] >= 1 && cur->ne[1] <= 4) ? llama_mtp_svd_get(head_w) : nullptr;
    // Q38FN-GEMV2 DRAFTVOCAB: LLAMA_MTP_DRAFT_VOCAB=<id list> scores only a fixed top-K token subset (exact logits on
    // those rows, -inf elsewhere). Draft graph only; verify keeps the full head, so the greedy stream is unchanged.
    const llama_mtp_vocab * dvoc = (!svd && head_s == nullptr) ? llama_mtp_vocab_get(head_w) : nullptr;
    const int64_t top_k = (!svd && !dvoc) ? mtp_draft_vocab_top(head_w) : 0;
    if (svd) {
        cur = mtp_svd::build_head(ctx0, head_w, cur, svd->v, svd->a, svd->C);
    } else if (dvoc) {
        cur = mtp_vocab::build_head(ctx0, dvoc->w_sub, dvoc->idx, cur, head_w->ne[1]);
    } else if (top_k > 0) {
        ggml_tensor * head_sub = ggml_view_2d(ctx0, head_w, head_w->ne[0], top_k, head_w->nb[1], 0);
        ggml_tensor * sub_s = head_s && head_s->ne[0] == head_w->ne[1] ? ggml_view_1d(ctx0, head_s, top_k, 0) : head_s;
        ggml_tensor * lc = build_lora_mm(head_sub, cur, sub_s);
        if (head_w->ne[1] == model.vocab.n_tokens() && llama_mtp_vocab_top_compact_ok(samplers)) {
            cur = lc; // compact logits, the context materializes the -inf tail on download
        } else {
            // the tail is taken from zero padding so that 0*x - inf is well defined
            const int64_t n_rest = head_w->ne[1] - top_k;
            ggml_tensor * pad  = ggml_pad(ctx0, lc, (int) n_rest, 0, 0, 0);
            ggml_tensor * tail = ggml_cont(ctx0, ggml_view_2d(ctx0, pad, n_rest, pad->ne[1], pad->nb[1], top_k * pad->nb[0]));
            cur = ggml_concat(ctx0, lc, ggml_scale_bias(ctx0, tail, 0.0f, -INFINITY), 0);
        }
    } else {
        cur = build_lora_mm(head_w, cur, head_s);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // merged weight (upstream #31028): qkv and z read the same input, one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    if (n_seq_tokens == 1 && n_seqs == 1 && q8mf_quad_w17a_graph_on()) {
        ggml_tensor * main = qkv_mixed;
        while (main->op == GGML_OP_VIEW || main->op == GGML_OP_RESHAPE) {
            main = main->src[0];
        }
        ggml_build_forward_expand(gf, main);
        ggml_build_forward_expand(gf, z);
    }
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA attends to a budget of whole blocks of compress_ratio tokens, plus the incomplete tail
// one mean-pooled indexer key scores each block; set_input resolves the cache layout
class llama_model_qwen4exp::llm_graph_input_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qsa(const llama_memory_hybrid_idx_context * mctx, uint32_t ratio, bool blk_bias) :
        mctx(mctx), ratio(ratio), blk_bias(blk_bias) {}
    virtual ~llm_graph_input_qsa() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        if (cell_blk->buffer != nullptr || blk_cells->buffer != nullptr ||
            blk_pos->buffer != nullptr || bias->buffer != nullptr) {
            mctx->set_input_qsa(cell_blk, blk_cells, blk_pos, bias, ubatch, ratio, blk_bias, idxk_on ? idxk_c : 0, &input_state);
        }

        // [TAG_QSA_IDXK_CACHE] this graph writes rows [idxk_c, n_blocks) of idxk_layers layers
        if (idxk_on) {
            mctx->idxk_mark_written(ratio, idxk_c, idxk_layers);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const int64_t n_kv     = idx->get_n_kv();
        const int64_t n_stream = mctx->get_n_stream();
        const int64_t n_blocks = (n_kv + ratio - 1)/ratio;

        bool res = true;

        res &= params.ubatch.n_tokens % n_stream == 0;

        // [TAG_QSA_IDXK_CACHE] the cached/recomputed split is graph topology
        const auto & plan = mctx->get_idxk_plan(ratio);
        res &= plan.on == idxk_on;
        res &= !idxk_on || (plan.c == idxk_c && plan.streams == idxk_streams);   // the store views bake in c and the streams
        const int64_t n_pb = idxk_on ? n_blocks - (int64_t) idxk_c : n_blocks;

        res &= k_idxs->ne[0]    == params.ubatch.n_tokens;
        res &= cell_blk->ne[0]  == n_kv;
        res &= cell_blk->ne[1]  == n_stream;
        res &= blk_cells->ne[0] == (int64_t) ratio*(llama_qsa_blk_cells_tail() ? n_pb : n_blocks);
        res &= blk_pos->ne[0]   == 4*n_pb*n_stream;
        res &= bias->ne[0]      == (blk_bias ? n_blocks : n_kv);
        res &= bias->ne[1]      == params.ubatch.n_tokens/n_stream;

        return res;
    }

    // per stream: a cell index names a different token in each stream
    ggml_tensor * k_idxs    = nullptr;   // I32 [n_tokens]
    ggml_tensor * cell_blk  = nullptr;   // I32 [n_kv, n_stream]
    ggml_tensor * blk_cells = nullptr;   // I32 [ratio*n_blocks (tail: ratio*(n_blocks - idxk_c)), n_stream]
    ggml_tensor * blk_pos   = nullptr;   // I32 [4*n_blocks*n_stream]
    ggml_tensor * bias      = nullptr;   // F32 [n_blocks or n_kv, n_tokens/n_stream, n_stream]

    llama_memory_hybrid_idx_context::qsa_input_state input_state;
    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t ratio;

    // the per-cell half of the bias is the attention mask, so only the per-block half is uploaded
    const bool blk_bias;

    // [TAG_QSA_IDXK_CACHE] blocks [0, idxk_c) read from the persistent rows, blk_pos holds [idxk_c, n_blocks)
    bool     idxk_on     = false;
    uint32_t idxk_c      = 0;
    std::vector<uint32_t> idxk_streams;
    int32_t  idxk_layers = 0;
};

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_top_k(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        int *                                   sections,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    // [V141-BF16-ACT] the indexer keys, scores and selection are F32: the top-k block choice is discrete
    llm_graph_compute_type_scope ct(ctx0, GGML_TYPE_F32);
    cur = qwen4exp_to_f32(ctx0, cur);

    const int64_t idx_dim  = hparams.indexer_head_size;
    const int64_t n_idx_h  = hparams.indexer_n_head;
    const int64_t r        = hparams.dsv4_compress_ratios[il];
    const int64_t n_kv     = mctx_idx->get_n_kv();

    GGML_ASSERT(r > 0);

    const int64_t n_blocks = (n_kv + r - 1)/r;

    // build_attn_qsa and the KQ mask need the tokens to divide evenly across the streams
    const int64_t n_stream = mctx_hyb->get_n_stream();
    GGML_ASSERT(n_tokens % n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    // only the "which block is visible" half of the bias varies per block
    // the rest is the visible/not test the attention mask already carries, so upload the per-block half only: 1/ratio of the cells
    // alibi writes distances instead of a mask and non-causal keeps future cells, so both opt out
    // the mask also holds an mrope rule for the query's own position, but only 2d image positions can differ there
    const bool blk_bias = kq_mask != nullptr &&
        kq_mask->ne[0] == n_kv && kq_mask->ne[1] == n_tps && kq_mask->ne[3] == n_stream &&
        cparams.causal_attn && !hparams.use_alibi;

    // [TAG_QSA_IDXK_CACHE] decided per ubatch and ratio from the cell layout; off = the graph below as it always was
    const auto & idxk_plan = mctx_hyb->get_idxk_plan((uint32_t) r);
    ggml_tensor * idxk_rows = idxk_plan.on ? mctx_hyb->get_idxk_rows(il) : nullptr;
    GGML_ASSERT(!idxk_plan.on || idxk_rows != nullptr);
    const int64_t idxk_c = idxk_plan.on ? (int64_t) idxk_plan.c : 0;
    const int64_t n_rc   = n_blocks - idxk_c;   // blocks pooled, normed and roped in this graph

    // nothing above depends on the layer, so the layers sharing a ratio share one input set
    llm_graph_input_qsa * inp = nullptr;

    const auto it = qsa_inps.find((uint32_t) r);
    if (it != qsa_inps.end()) {
        inp = it->second;
    } else {
        auto qsa = std::make_unique<llm_graph_input_qsa>(mctx_hyb, (uint32_t) r, blk_bias);

        qsa->k_idxs    = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        qsa->cell_blk  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_stream);
        qsa->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*(llama_qsa_blk_cells_tail() ? n_rc : n_blocks), n_stream);
        qsa->blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_rc*n_stream);
        qsa->bias      = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, blk_bias ? n_blocks : n_kv, n_tps, n_stream);

        ggml_set_input(qsa->cell_blk);
        ggml_set_input(qsa->blk_cells);
        ggml_set_input(qsa->blk_pos);
        ggml_set_input(qsa->bias);
        if (llama_qsa_incr_input_enabled() && blk_bias && n_tokens >= 1 && n_tokens <= 16 &&
            (n_stream == 1 || n_tokens == n_stream) &&
            !ubatch.parent && !ubatch.has_2d_pos()) {
            for (auto * t : { qsa->cell_blk, qsa->blk_cells, qsa->blk_pos, qsa->bias }) {
                ggml_backend_tensor_set_input_dirty(t, 0, ggml_nbytes(t));
            }
        }

        qsa->idxk_on = idxk_plan.on;
        qsa->idxk_c  = (uint32_t) idxk_c;
        qsa->idxk_streams = idxk_plan.streams;

        inp = qsa.get();
        res->add_input(std::move(qsa));
        qsa_inps.emplace((uint32_t) r, inp);
    }

    static const bool short_skip_enabled = [] {
        const char * v = getenv("LLAMA_Q4_QSA_SHORT_SKIP");
        return v == nullptr || atoi(v) != 0;
    }();
    const bool short_skip = short_skip_enabled && n_kv <= (int64_t) hparams.indexer_top_k;

    static const bool wave2b = [] {
        const char * v = getenv("GGML_HIP_Q4_WAVE2B");
        return v == nullptr || atoi(v) != 0;
    }();

    // cached indexer keys are raw: pooling precedes norm and rotation, so apply neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    ggml_tensor * q = nullptr;
    if (!short_skip && wave2b && n_tokens == 1) {
        q = build_lora_mm(model.layers[il].index_q_proj, cur);
        ggml_build_forward_expand(gf, k_raw);
        ggml_build_forward_expand(gf, q);
    }
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    cb(k_raw, "indexer_k_raw", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_raw, inp->k_idxs, il));

    if (short_skip && !inp->idxk_on) {
        return nullptr;
    }

    // one key head, so rows are contiguous. get_k gives [idx_dim, n_head_kv, n_kv, n_stream].
    ggml_tensor * k_all = mctx_idx->get_k(ctx0, il);
    k_all = ggml_view_3d(ctx0, k_all, idx_dim, n_kv, n_stream, k_all->nb[2], k_all->nb[3], 0);

    // gathers per stream: blk_cells row s indexes stream s's own cells
    // [TAG_QSA_IDXK_CACHE] with the cache on, only blocks [idxk_c, n_blocks): the same ops on fewer rows
    // [TAG_W37B_P1] by default the input already holds just those blocks: no per-layer view, so one upload
    ggml_tensor * blk_cells = inp->idxk_on && !llama_qsa_blk_cells_tail() ?
        ggml_view_2d(ctx0, inp->blk_cells, r*n_rc, n_stream, inp->blk_cells->nb[1],
                r*idxk_c*ggml_element_size(inp->blk_cells)) : inp->blk_cells;
    ggml_tensor * members = ggml_get_rows(ctx0, k_all, blk_cells);
    members = ggml_reshape_4d(ctx0, members, idx_dim, r, n_rc, n_stream);

    // mean over the block members; r is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < r; ++i) {
        ggml_tensor * slice = ggml_cont(ctx0,
                ggml_view_3d(ctx0, members, idx_dim, n_rc, n_stream,
                        members->nb[2], members->nb[3], i*members->nb[1]));
        pooled = pooled ? ggml_add(ctx0, pooled, slice) : slice;
    }
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) r);
    cb(pooled, "indexer_k_pooled", il);

    // rope wants [n_dims, n_head, n_tokens]: lay every stream's blocks flat, split after.
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_rc*n_stream);
    pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
    pooled = ggml_rope_multi(ctx0, pooled, inp->blk_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, n_rc, n_stream);

    if (inp->idxk_on) {
        // [TAG_QSA_IDXK_CACHE] write the fresh rows back, then score against rows [0, n_blocks) of the store.
        // the copy is expanded first, so it runs before every reader, as with cpy_k and get_k above
        const bool contiguous = idxk_plan.streams.back() - idxk_plan.streams.front() + 1 == (uint32_t) n_stream;
        if (contiguous) {
            ggml_tensor * dst = ggml_view_3d(ctx0, idxk_rows, idx_dim, n_rc, n_stream,
                    idxk_rows->nb[1], idxk_rows->nb[2],
                    idxk_c*idxk_rows->nb[1] + idxk_plan.streams.front()*idxk_rows->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, pooled, dst));
        } else {
            for (int64_t s = 0; s < n_stream; ++s) {
                ggml_tensor * src = ggml_view_2d(ctx0, pooled, idx_dim, n_rc, pooled->nb[1], s*pooled->nb[2]);
                ggml_tensor * dst = ggml_view_2d(ctx0, idxk_rows, idx_dim, n_rc, idxk_rows->nb[1],
                        idxk_c*idxk_rows->nb[1] + idxk_plan.streams[s]*idxk_rows->nb[2]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
            }
        }
        inp->idxk_layers++;

        if (short_skip) {
            return nullptr;
        }

        if (contiguous) {
            pooled = ggml_view_3d(ctx0, idxk_rows, idx_dim, n_blocks, n_stream,
                    idxk_rows->nb[1], idxk_rows->nb[2], idxk_plan.streams.front()*idxk_rows->nb[2]);
        } else {
            pooled = nullptr;
            for (uint32_t stream : idxk_plan.streams) {
                ggml_tensor * part = ggml_view_3d(ctx0, idxk_rows, idx_dim, n_blocks, 1,
                        idxk_rows->nb[1], idxk_rows->nb[2], stream*idxk_rows->nb[2]);
                pooled = pooled ? ggml_concat(ctx0, pooled, part, 2) : part;
            }
        }
        // a strided src0 can steer mul_mat onto another kernel; keep the dense layout of the full recompute
        if (!ggml_is_contiguous(pooled)) {
            pooled = ggml_cont(ctx0, pooled);
        }
    }
    cb(pooled, "indexer_k", il);

    if (!q) q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    // [TAG_QSA_TOPK_CHUNK] query-chunked indexer: the whole chain from the score GEMM to TOP_K runs per query chunk, so
    // no [n_kv, n_tps] (or [n_blocks, n_idx_h, n_tps]) intermediate is ever sized for the full ubatch.
    // Each chunk builds the exact node sequence of the unchunked graph (W33X expand + W34C top_k match per chunk):
    //   MUL_MAT RESHAPE | RELU PERMUTE CONT SUM_ROWS RESHAPE ADD(bias) PERMUTE CONT GET_ROWS PERMUTE CONT RESHAPE(mask) ADD | TOP_K
    // the chunk's q/bias views and its F16->F32 mask cast are expanded first, so they stay outside that run.
    // LLAMA_QSA_TOPK_CHUNK (default 256, 0 = off), LLAMA_QSA_TOPK_CHUNK_MIN_ELEMS (default 64Mi n_kv*n_tps)
    static const int64_t q_chunk = [] {
        const char * v = getenv("LLAMA_QSA_TOPK_CHUNK");
        return v ? (int64_t) atoll(v) : (int64_t) 256;
    }();
    static const uint64_t chunk_min_elems = [] {
        const char * v = getenv("LLAMA_QSA_TOPK_CHUNK_MIN_ELEMS");
        return v ? (uint64_t) strtoull(v, nullptr, 10) : (64ULL << 20);
    }();
    if (q_chunk > 0 && n_tps > q_chunk && (uint64_t) n_kv * (uint64_t) n_tps > chunk_min_elems) {
        const int64_t width = std::min<int64_t>(n_kv, (int64_t) hparams.indexer_top_k + r - 1);

        ggml_tensor * q3 = ggml_reshape_3d(ctx0, wave2b && ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q),
                idx_dim, n_idx_h*n_tps, n_stream);

        ggml_tensor * top_k = nullptr;
        for (int64_t c = 0; c < n_tps; ) {
            // a short tail joins the previous chunk: every chunk keeps T*S > 32, the W34C top_k shape
            int64_t len = std::min<int64_t>(q_chunk, n_tps - c);
            if (n_tps - c - len < 64) {
                len = n_tps - c;
            }

            ggml_tensor * qc = ggml_view_3d(ctx0, q3, idx_dim, n_idx_h*len, n_stream,
                    q3->nb[1], q3->nb[2], c*n_idx_h*q3->nb[1]);
            if (!ggml_is_contiguous(qc)) {
                qc = ggml_cont(ctx0, qc);
            }
            ggml_build_forward_expand(gf, qc);

            ggml_tensor * bias_c = ggml_view_3d(ctx0, inp->bias, inp->bias->ne[0], len, n_stream,
                    inp->bias->nb[1], inp->bias->nb[2], c*inp->bias->nb[1]);
            if (!ggml_is_contiguous(bias_c)) {
                bias_c = ggml_cont(ctx0, bias_c);
            }
            ggml_build_forward_expand(gf, bias_c);

            ggml_tensor * mask_c = nullptr;
            if (blk_bias) {
                // only this chunk's rows of the mask, cast F16->F32 per chunk (never a full-ubatch F32 mask)
                ggml_tensor * mv = ggml_view_3d(ctx0, kq_mask, n_kv, len, n_stream,
                        kq_mask->nb[1], kq_mask->nb[3], c*kq_mask->nb[1]);
                mask_c = kq_mask->type == GGML_TYPE_F32 ? ggml_cont(ctx0, mv) : ggml_cast(ctx0, mv, GGML_TYPE_F32);
                ggml_build_forward_expand(gf, mask_c);
            }

            ggml_tensor * sc = ggml_mul_mat(ctx0, pooled, qc);
            sc = ggml_reshape_4d(ctx0, sc, n_blocks, n_idx_h, len, n_stream);
            sc = ggml_relu(ctx0, sc);
            sc = ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3));
            sc = ggml_sum_rows(ctx0, sc);
            sc = ggml_reshape_3d(ctx0, sc, n_blocks, len, n_stream);
            cb(sc, "indexer_score", il);
            if (blk_bias) {
                sc = ggml_add(ctx0, sc, bias_c);
            }

            ggml_tensor * ex = ggml_get_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, sc, 1, 0, 2, 3)), inp->cell_blk);
            ex = ggml_cont(ctx0, ggml_permute(ctx0, ex, 1, 0, 2, 3));
            ex = ggml_add(ctx0, ex, blk_bias ? ggml_reshape_3d(ctx0, mask_c, n_kv, len, n_stream) : bias_c);
            cb(ex, "indexer_score_tokens", il);

            ggml_tensor * tk = ggml_top_k(ctx0, ex, width);
            if (!wave2b) tk = ggml_cont(ctx0, tk);
            // expand per chunk so ggml_gallocr frees this chunk's mask_c/sc/ex before the next chunk allocates
            ggml_build_forward_expand(gf, tk);
            top_k = top_k ? ggml_concat(ctx0, top_k, tk, 1) : tk;
            ggml_build_forward_expand(gf, top_k);

            c += len;
        }

        top_k = ggml_reshape_4d(ctx0, top_k, width, n_tps, 1, n_stream);
        cb(top_k, "indexer_top_k", il);
        return top_k;
    }

    // rectify each head dot product before the sum, as in the DeepSeek lightning indexer
    // mul_mat matches ne[2], so the queries of stream s only meet the blocks of stream s
    ggml_tensor * score = ggml_mul_mat(ctx0, pooled,
            ggml_reshape_3d(ctx0, wave2b && ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q),
                    idx_dim, n_idx_h*n_tps, n_stream));
    score = ggml_reshape_4d(ctx0, score, n_blocks, n_idx_h, n_tps, n_stream);
    score = ggml_relu(ctx0, score);
    score = ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3));
    score = ggml_sum_rows(ctx0, score);
    score = ggml_reshape_3d(ctx0, score, n_blocks, n_tps, n_stream);
    cb(score, "indexer_score", il);

    // one value per block, so it is cheaper to bias here than after the cells are expanded
    if (blk_bias) {
        score = ggml_add(ctx0, score, inp->bias);
    }

    // every token of a block gets the block score; the budget is whole blocks, so top-k cuts on a block boundary
    ggml_tensor * expanded;
    if (n_tps == 1) {
        // [n_blocks, 1, n_stream] -> [1, n_blocks, n_stream] is already contiguous (zero-copy reshape)
        ggml_tensor * score_t = ggml_reshape_3d(ctx0, score, 1, n_blocks, n_stream);
        expanded = ggml_get_rows(ctx0, score_t, inp->cell_blk);
        expanded = ggml_reshape_3d(ctx0, expanded, n_kv, 1, n_stream);
    } else {
        expanded = ggml_get_rows(ctx0,
                ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3)), inp->cell_blk);
        expanded = ggml_cont(ctx0, ggml_permute(ctx0, expanded, 1, 0, 2, 3));
    }

    if (blk_bias) {
        // flash attention keeps the mask in f16; hoist the F16->F32 cast once across all QSA layers
        if (qsa_mask_f32 == nullptr) {
            qsa_mask_f32 = kq_mask->type == GGML_TYPE_F32 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
        }
        ggml_tensor * mask = qsa_mask_f32;
        expanded = ggml_add(ctx0, expanded, ggml_reshape_3d(ctx0, mask, n_kv, n_tps, n_stream));
    } else {
        expanded = ggml_add(ctx0, expanded, inp->bias);
    }
    cb(expanded, "indexer_score_tokens", il);

    // the reference returns indexer_top_k + compress_ratio - 1: whole blocks plus the tail
    const int64_t width = std::min<int64_t>(n_kv, (int64_t) hparams.indexer_top_k + r - 1);

    ggml_tensor * top_k = ggml_top_k(ctx0, expanded, width);
    if (!wave2b) top_k = ggml_cont(ctx0, top_k);

    // build_attn_qsa reads [n_top_k, n_batch, 1, n_stream], matching the KQ mask.
    top_k = ggml_reshape_4d(ctx0, top_k, width, n_tps, 1, n_stream);
    cb(top_k, "indexer_top_k", il);

    return top_k;
}

// Dense GQA self-attention restricted to the cells that top_k names.
// The mask build below copies the MLA sparse path in llm_graph_context::build_attn.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             top_k,
        float                     kq_scale,
        int                       il) {
    // [V141-BF16-ACT] the attention reads Q, K and V as F32, as in build_attn_mha
    q_cur = qwen4exp_to_f32(ctx0, q_cur);
    k_cur = qwen4exp_to_f32(ctx0, k_cur);
    v_cur = qwen4exp_to_f32(ctx0, v_cur);

    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_top_k, so top_k is unaffected.
    if (inp->self_k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot);
    }

    if (inp->self_v_rot) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * kq_mask = inp->get_kq_mask();

    ggml_tensor * top_k_3d = nullptr;
    ggml_tensor * kq_mask_top_k = kq_mask;
    // [TAG_QSA_DIRECT_SPARSE] big-prefill GPU layers: the fused qsa-sparse kernel reads only src[5]=top_k and src[6]=base mask,
    // so do not build FILL(-inf)->SET_ROWS->ADD at all (gallocr would reserve a dead [n_kv,n_tps] F16 mask x2).
    // FA gets the base mask as src[3] (== src[6]) and op_params[4]=n_kv_max=width; the CUDA backend aborts if it cannot fuse.
    static const bool direct_on = [] { const char * v = getenv("LLAMA_QSA_DIRECT_SPARSE"); return !v || atoi(v) != 0; }();
    static const uint64_t direct_min = [] {
        const char * v = getenv("LLAMA_QSA_DIRECT_SPARSE_MIN_ELEMS");
        return v ? (uint64_t) strtoull(v, nullptr, 10) : (64ULL << 20);
    }();
    bool direct = false;
    if (top_k && direct_on && cparams.flash_attn && kq_mask && kq_mask->type == GGML_TYPE_F16 && top_k->type == GGML_TYPE_I32 &&
        model.dev_layer(il) && ggml_backend_dev_type(model.dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
        kq_mask->ne[0] >= 8*top_k->ne[0] && top_k->ne[0] < kq_mask->ne[0] &&
        (uint64_t) kq_mask->ne[0] * (uint64_t) top_k->ne[1] > direct_min) {
        direct = true;
        top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);
        // the FA is expanded inside build_attn_mha before src[5] is attached, so pull top_k into the graph here
        ggml_build_forward_expand(gf, top_k_3d);
    } else if (top_k) {
        // prepare new kq mask - starts filled with -INFINITY
        ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

        // reshape KQ mask into tensor with rows of size 1:
        // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
        kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

        // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
        top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

        // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
        // this will be our source of zero values for unmasking top k mask elements
        ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
        zeros = ggml_fill(ctx0, zeros, 0.0f);

        // modify KQ mask by unmasking elements that are in top_k indices
        // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
        kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

        // reshape to restore the original shape of KQ mask:
        // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
        kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

        // combine with the original kq mask
        kq_mask_top_k = ggml_add(ctx0, kq_mask_top_k, kq_mask);

    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, kq_mask_top_k, nullptr, nullptr, kq_scale, il);

    // AK-ASM-H12: hand the top-k indices and the base mask to the FLASH_ATTN_EXT node as extra sources
    // (src[5], src[6]) so a backend that fuses this composition (ggml-cuda qsa-sparse) reads tensors that
    // are kept alive until the FA runs and are copied to its backend by the scheduler. Without the edge the
    // graph allocator may reuse top_k's memory after SET_ROWS, before the FA. Other backends ignore them.
    if (top_k) {
        ggml_tensor * fa = cur;
        while (fa && fa->op != GGML_OP_FLASH_ATTN_EXT &&
               (fa->op == GGML_OP_PERMUTE || fa->op == GGML_OP_RESHAPE || fa->op == GGML_OP_VIEW || fa->op == GGML_OP_CONT)) {
            fa = fa->src[0];
        }
        if (fa && fa->op == GGML_OP_FLASH_ATTN_EXT && fa->src[5] == nullptr && fa->src[6] == nullptr) {
            fa->src[5] = top_k_3d;
            fa->src[6] = kq_mask;
            if (direct) {
                fa->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_N_KV_MAX] = (int32_t) top_k_3d->ne[0];
            }
        }
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = mctx_hyb->get_idx() != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * top_k = qsa ? build_qsa_top_k(mctx_hyb, cur, inp_pos, inp->get_kq_mask(), sections, il) : nullptr;

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);
    if (n_tokens == 1 && q8mf_triple_w16b_graph_on()) {
        ggml_build_forward_expand(gf, Qcur_full);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, Vcur);
    }


#if defined(GGML_USE_HIP)
    const char * q4_env = getenv("GGML_HIP_Q4_REUSE_FUSE");
    if (n_tokens == 1 && (q4_env == nullptr || atoi(q4_env) != 0)) {
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, Vcur);
    }
#endif

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (qsa) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, top_k, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    // [V141-BF16-ACT] the gated delta net (projections, conv, gates, state, gated norm) stays F32, only ssm_out writes the activation type
    const ggml_type act_type_gdn = ggml_get_compute_type(ctx0);
    ggml_set_compute_type(ctx0, GGML_TYPE_F32);
    cur = qwen4exp_to_f32(ctx0, cur);

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta     = nullptr;
    ggml_tensor * alpha_mm = nullptr;
    ggml_tensor * alpha    = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // merged weight (upstream #31028): beta and alpha read the same input, one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);
        if (n_seq_tokens == 1 && n_seqs == 1 && q8mf_triple_w16b_graph_on()) {
            ggml_tensor * main = qkv_mixed;
            while (main->op == GGML_OP_VIEW || main->op == GGML_OP_RESHAPE) {
                main = main->src[0];
            }
            ggml_build_forward_expand(gf, main);
            ggml_build_forward_expand(gf, ba);
        }


        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
    beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);

    // AK-Q38FN-CPU-GDNPROJ-FUSE (GGML_Q38FN_GDNPROJ_FUSE=1, default off): place the four
    // in-projections of `cur` (qkv, gate z, beta, alpha) back to back in the graph so the CPU
    // backend can compute them as one fused single-row pass. Graph order only: same ops, same
    // operands; with the knob off the graph is unchanged.
    static const bool gdnproj_fuse = []() {
        const char * s = getenv("GGML_Q38FN_GDNPROJ_FUSE");
        return s != nullptr && atoi(s) != 0;
    }();
    if (gdnproj_fuse || (!model.layers[il].wqkv_z && n_seq_tokens == 1 && n_seqs == 1 && q8mf_quad_w17a_graph_on())) {
        alpha_mm = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        ggml_tensor * qkv_mm = qkv_mixed->op == GGML_OP_RESHAPE ? qkv_mixed->src[0] : qkv_mixed;
        ggml_build_forward_expand(gf, qkv_mm);
        ggml_build_forward_expand(gf, z);
        ggml_build_forward_expand(gf, beta);
        ggml_build_forward_expand(gf, alpha_mm);
    }

    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);

    // CAFE-5 (LLAMA_CAFE5_RAW_GATES, default ON, =0 disables): the CPU GDN op evaluates sigmoid(beta) and
    // ssm_a * softplus(alpha + ssm_dt) itself. Only the CPU kernel knows raw gates, and the scheduler may offload an op
    // with host weights (ssm_a, ssm_dt) to any GPU the model was given, so the model must have no GPU device at all.
    const char * cafe5_env = getenv("LLAMA_CAFE5_RAW_GATES");
    const bool cafe5 = (cafe5_env == nullptr || strcmp(cafe5_env, "0") != 0) && cparams.n_seq_max == 1 &&
        model.devices.empty() &&
        !cparams.rs_replay && !ubatch.parent && model.dev_layer(il) &&
        ggml_backend_dev_type(model.dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
        model.layers[il].ssm_a->type == GGML_TYPE_F32 && model.layers[il].ssm_dt->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(model.layers[il].ssm_a) && ggml_is_contiguous(model.layers[il].ssm_dt) &&
        (cparams.n_rs_seq > 0 || (n_seq_tokens == 1 ? cparams.fused_gdn_ar : cparams.fused_gdn_ch));
    if (!cafe5) {
        beta = ggml_sigmoid(ctx0, beta);
        cb(beta, "beta_sigmoid", il);
    }

    if (!alpha) {
    alpha = alpha_mm ? alpha_mm
                     : build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(alpha, "alpha", il);

    ggml_tensor * gate = alpha;
    if (!cafe5) {
        ggml_tensor * alpha_biased = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
        ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
        cb(alpha_softplus, "a_softplus", il);
        gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);
        cb(gate, "gate", il);
    }

    // with raw gates, gate is alpha itself: a strided view when beta and alpha come from the merged weight
    gate = ggml_is_contiguous(gate)
        ? ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs)
        : ggml_view_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(gate), gate->nb[1], gate->nb[2], 0);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = build_ssm_conv(conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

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

    // repeat to match shapes when head keys != value keys; unneeded with the fused GDN
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    // separate gate weight: schedule z ahead of the delta net, so its MUL_MAT does not split the output
    // RMS_NORM -> MUL -> gate -> MUL chain that the CPU backend fuses. Graph order only.
    if (!model.layers[il].wqkv_z) {
        ggml_build_forward_expand(gf, z);
    }

    const raw_gate_params raw = { model.layers[il].ssm_a, model.layers[il].ssm_dt };
    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il, cafe5 ? &raw : nullptr);

    // the merged qkvz weight leaves z as a strided view, so view it; the separate weight keeps the plain reshape
    ggml_tensor * z_2d = model.layers[il].wqkv_z
        ? ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0)
        : ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    cb(final_output, "final_output", il);

    ggml_set_compute_type(ctx0, act_type_gdn);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        // dense-FFN variant (upstream #33626)
        GGML_ASSERT(model.layers[il].ffn_up != nullptr && model.layers[il].ffn_down != nullptr);
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL, NULL,
            model.layers[il].ffn_gate, NULL, NULL,
            model.layers[il].ffn_down, NULL, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps,
            model.layers[il].ffn_up_exps_s,
            model.layers[il].ffn_gate_exps_s,
            model.layers[il].ffn_down_exps_s);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        // [V141-BF16-ACT] float experts and experts in host memory write F32, also with BF16 activations
        cur = build_add_act(moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_ple : public llm_graph_input_i {
public:
    llm_graph_input_ple(const llama_model_qwen4exp & pmodel,
                        const llama_kv_cache_context * mctx) : pmodel(pmodel), mctx(mctx) {}
    virtual ~llm_graph_input_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) pmodel.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model_qwen4exp & pmodel;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hp = pmodel.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hp.ple_image_token_id != 0
        ? (llama_token) hp.ple_image_token_id
        : (llama_token) hp.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        return ubatch->token ? ubatch->token[k] : img_tok;
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hp.ple_ngram_size;
    const int64_t n_heads  = hp.ple_n_heads;
    const int64_t per_gram = hp.ple_heads_per_ngram;
    const int64_t eos      = hp.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
            }
        }
    }

    if (getenv("GGML_FUSED_DUMP_GLAYERS") != NULL && n_tokens == 1) {
        fprintf(stderr, "graph ple ctx: n_gram=%lld per_gram=%lld n_heads=%lld tok=%lld prev=[%lld %lld] idx0=%d\n",
                (long long) n_gram, (long long) per_gram, (long long) n_heads,
                (long long) tok_of(0),
                (long long) (prev.size() > 0 ? prev[0] : -99),
                (long long) (prev.size() > 1 ? prev[1] : -99),
                (int) idx[0]);
        FILE * f = fopen("/tmp/qwen4exp-builds/g_ple_rows.bin", "wb");
        if (f) { fwrite(idx.data(), 4, n_heads * n_tokens, f); fclose(f); }
    }
    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // [TAG_RECURRENT_ROLLBACK_SPLITS] keep the last state_cols columns once per rollback slot,
    // slot s ending s tokens earlier so a rollback of s tokens reads a history that never saw them
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t n_slots = (int64_t) cparams.n_rs_seq + 1;

    for (int64_t slot = 0; slot < n_slots; ++slot) {
        const int64_t s_idx = std::max<int64_t>(0, conv_input->ne[0] - state_cols - slot);

        ggml_tensor * tail = ggml_view_3d(ctx0, conv_input,
                state_cols, channels, n_seqs,
                conv_input->nb[1], conv_input->nb[2],
                ggml_row_size(conv_input->type, s_idx));

        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                (slot * mem_size + kv_head) * row_size);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cont(ctx0, tail), dst));
    }

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;
    const int64_t n_heads = hparams.ple_n_heads;

    // [V141-BF16-ACT] PLE runs in F32 (SUM_ROWS, the conv state and the conv take F32)
    llm_graph_compute_type_scope ct(ctx0, GGML_TYPE_F32);
    hidden = qwen4exp_to_f32(ctx0, hidden);

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_ple>(
            static_cast<const llama_model_qwen4exp &>(model), mctx_hyb->get_attn());

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", il);

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);
    if (n_tokens == 1 && q8mf_quad_w17a_graph_on()) {
        ggml_build_forward_expand(gf, key);
        ggml_build_forward_expand(gf, value);
    }

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    // the kernel loads as [kern, 1, hc_dim] via TENSOR_ALLOW_RESHAPE (upstream #33380), so both the
    // 3D ggml-org layout and the legacy 2D [kern, hc_dim] Flash-Next layout map to the same tensor;
    // the channel stride is nb[2] either way.
    ggml_tensor * w = model.layers[il].ple_conv1d;

    static const bool use_im2col = [] {
        const char * e = getenv("LLAMA_QWEN4_PLE_CONV_IM2COL");
        return e != nullptr && atoi(e) != 0;
    }();

    ggml_tensor * conv_out = nullptr;
    if (use_im2col) {
        // upstream #33380 graph: fold the sequence axis into the channel axis so im2col writes the
        // layout the batched matmul needs. Opt-in: summation order differs from the default path.
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im      = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x       = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y       = ggml_mul_mat(ctx0, w, x);
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    } else {
        // default: sum of shifted copies, bit-exact with the pre-#33380 graph
        for (int64_t k = 0; k < kern; ++k) {
            // tap k reads (kern-1-k)*dilation positions back
            const int64_t start = hist - (kern - 1 - k) * dil;

            ggml_tensor * shifted = ggml_cont(ctx0,
                    ggml_transpose(ctx0,
                            ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                                    padded->nb[1], padded->nb[2],
                                    ggml_row_size(padded->type, start))));

            // tap k of each channel: one weight per channel, channels strided by nb[2]
            ggml_tensor * wk = ggml_cont(ctx0,
                    ggml_view_2d(ctx0, w, 1, hc_dim, w->nb[2], k * w->nb[0]));
            // this kernel keeps the file type, so cast it before it multiplies an f32 activation
            wk = ggml_reshape_1d(ctx0, wk, hc_dim);
            if (wk->type != GGML_TYPE_F32) {
                wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
            }

            ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
            conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
        }
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
