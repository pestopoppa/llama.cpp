// Inkling-2 DSpark drafter (PR #32218 / AtomicChat dspark-Inkling-2-Mini).
//
// Supports both the published projected checkpoint format (markov_w2.weight + bias, per-layer
// pre-softmaxed ctx_mix/ctx_norm, markov_ctx_mix/markov_ctx_norm, mask_embd [n_embd, block-1],
// token_embd_norm, n_swa=1025) and the earlier PR #32218 unprojected format (dspark_hidden_out,
// dspark_fuse softmax rows, dspark_norm, blk.%d.dflare_norm, mask_embd [n_embd]).
#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>

void llama_model_dflash::load_hparams_inkling2(llama_model_loader & ml) {
    // Published AtomicChat dspark-Inkling-2-Mini exports markov_w2 over the true unpadded vocabulary
    // and includes the anchor position in dflash.attention.sliding_window (1025 = 1024 + 1).
    const auto * w2 = ml.get_tensor_meta("markov_w2.weight");
    if (w2 != nullptr) {
        if (w2->ne[1] <= 0 || w2->ne[1] > (1 << 24)) {
            throw std::runtime_error("invalid Inkling2 DSpark output vocabulary");
        }
        hparams.n_vocab_padded = hparams.n_vocab_unpadded = (uint32_t) w2->ne[1];
    } else {
        ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
        ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);
    }

    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, hparams.n_layer());

    hparams.dspark_sample_from_anchor  = false;
    hparams.dspark_has_confidence_head = false;
    ml.get_key(LLM_KV_DFLASH_SAMPLE_FROM_ANCHOR,  hparams.dspark_sample_from_anchor,  false);
    ml.get_key(LLM_KV_DFLASH_HAS_CONFIDENCE_HEAD, hparams.dspark_has_confidence_head, false);

    if (hparams.dflash_block_size != 8 || !hparams.n_swa || hparams.n_swa >= (uint32_t) INT32_MAX) {
        throw std::runtime_error("invalid Inkling2 DSpark block size or sliding window");
    }
    if (target_layer_ids.empty() || target_layer_ids.front() < 0 || target_layer_ids.back() > LLAMA_MAX_LAYERS ||
            std::adjacent_find(target_layer_ids.begin(), target_layer_ids.end(), std::greater_equal<int32_t>()) != target_layer_ids.end()) {
        throw std::runtime_error("Inkling2 DSpark target layers must be in range and strictly increasing");
    }
    if (target_layer_ids.size() * (uint64_t) hparams.n_embd > UINT32_MAX) {
        throw std::runtime_error("Inkling2 DSpark target features exceed the input width");
    }
    if (!std::isfinite(hparams.f_norm_rms_eps) || hparams.f_norm_rms_eps <= 0.0f ||
            !std::isfinite(hparams.f_final_logit_softcapping) || hparams.f_final_logit_softcapping <= 0.0f) {
        throw std::runtime_error("invalid Inkling2 DSpark RMS epsilon or logit softcap");
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) != 0 ||
                hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_ff(il) ||
                hparams.n_rot(il) != hparams.n_embd_head_k(il) || hparams.n_rot(il) % 2 != 0) {
            throw std::runtime_error("invalid Inkling2 DSpark attention dimensions");
        }
    }

    // Legacy unprojected format stores the context window without the anchor slot; include the anchor.
    if (w2 == nullptr) {
        hparams.n_swa += 1;
    }
    hparams.swa_type                  = LLAMA_SWA_TYPE_STANDARD;
    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
}

void llama_model_dflash::load_tensors_inkling2(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto * w1_meta = ml.get_tensor_meta("markov_w1.weight");
    if (w1_meta == nullptr) {
        throw std::runtime_error("Inkling2 DSpark requires markov_w1.weight");
    }
    const int64_t rank = w1_meta->ne[0];
    if (rank <= 0 || rank > n_embd) {
        throw std::runtime_error("invalid Inkling2 DSpark recurrent rank");
    }
    if (n_vocab <= 0 || (uint32_t) n_vocab != hparams.n_vocab_unpadded ||
            (uint32_t) n_vocab > hparams.n_vocab_padded || n_vocab > (1 << 24)) {
        throw std::runtime_error("invalid Inkling2 DSpark vocabulary size");
    }

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);

    const bool projected = ml.get_tensor_meta("markov_w2.weight") != nullptr;
    if (projected) {
        dspark_mask_embd   = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD,       "weight"), { n_embd, (int64_t) hparams.dflash_block_size - 1 }, 0);
        tok_norm           = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM,        "weight", 0), { n_embd }, 0);
        dspark_fuse        = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_MIX,  "weight"), { (int64_t) target_layer_ids.size() }, 0);
        dspark_norm        = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_NORM, "weight"), { n_embd }, 0);
        dspark_markov_w2   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2,       "weight"), { rank, n_vocab }, 0);
        dspark_markov_w2_b = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2,       "bias"),   { n_vocab }, 0);
    } else {
        dspark_mask_embd    = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD,  "weight"), { n_embd }, 0);
        dspark_fuse         = create_tensor(tn(LLM_TENSOR_DSPARK_FUSE,       "weight"), { (int64_t) target_layer_ids.size(), n_layer + 1 }, 0);
        dspark_norm         = create_tensor(tn(LLM_TENSOR_DSPARK_NORM,       "weight"), { n_embd }, 0);
        dspark_hidden_out   = create_tensor(tn(LLM_TENSOR_DSPARK_HIDDEN_OUT, "weight"), { rank, n_embd }, 0);
        dspark_hidden_out_b = create_tensor(tn(LLM_TENSOR_DSPARK_HIDDEN_OUT, "bias"),   { n_embd }, 0);
    }

    dspark_markov_w1    = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1,  "weight"), { rank, (int64_t) hparams.n_vocab_padded }, 0);
    dspark_joint_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "weight"), { 2 * rank + 2 * n_embd, 3 * rank }, 0);
    dspark_joint_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "bias"),   { 3 * rank }, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & l = layers[i];
        const int64_t hd = hparams.n_embd_head_k(i);
        const int64_t q  = hd * hparams.n_head(i);
        const int64_t kv = hd * hparams.n_head_kv(i);

        l.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);
        l.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), { n_embd }, 0);
        if (projected) {
            l.dflash_ctx_mix = create_tensor(tn(LLM_TENSOR_DFLASH_CTX_MIX, "weight", i), { (int64_t) target_layer_ids.size() }, 0);
        }
        l.dflare_norm     = create_tensor(tn(projected ? LLM_TENSOR_DFLASH_CTX_NORM : LLM_TENSOR_DFLARE_NORM, "weight", i), { n_embd }, 0);
        l.wq              = create_tensor(tn(LLM_TENSOR_ATTN_Q,           "weight", i), { n_embd, q },  0);
        l.wk              = create_tensor(tn(LLM_TENSOR_ATTN_K,           "weight", i), { n_embd, kv }, 0);
        l.wv              = create_tensor(tn(LLM_TENSOR_ATTN_V,           "weight", i), { n_embd, kv }, 0);
        l.wo              = create_tensor(tn(LLM_TENSOR_ATTN_OUT,         "weight", i), { q, n_embd },  0);
        l.attn_k_ctx      = create_tensor(tn(LLM_TENSOR_ATTN_K_CTX,       "weight", i), { n_embd, kv }, 0);
        l.attn_v_ctx      = create_tensor(tn(LLM_TENSOR_ATTN_V_CTX,       "weight", i), { n_embd, kv }, 0);
        l.attn_q_norm     = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,      "weight", i), { hd }, 0);
        l.attn_k_norm     = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,      "weight", i), { hd }, 0);
        l.attn_k_ctx_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_CTX_NORM,  "weight", i), { hd }, 0);
        l.ffn_gate        = create_tensor(tn(LLM_TENSOR_FFN_GATE,         "weight", i), { n_embd, hparams.n_ff(i) }, 0);
        l.ffn_up          = create_tensor(tn(LLM_TENSOR_FFN_UP,           "weight", i), { n_embd, hparams.n_ff(i) }, 0);
        l.ffn_down        = create_tensor(tn(LLM_TENSOR_FFN_DOWN,         "weight", i), { hparams.n_ff(i), n_embd }, 0);
    }

    LLAMA_LOG_INFO("%s: Inkling2 DSpark drafter loaded (%s format, layers = %d, rank = %lld, vocab = %lld)\n",
            __func__, projected ? "projected markov_w2" : "hidden_out",
            n_layer, (long long) rank, (long long) n_vocab);
}

static ggml_tensor * build_inkling2_head(
        llm_graph_context & g,
        const llama_model & model,
        const llama_model & target,
        ggml_tensor * prev,
        ggml_tensor * & state,
        ggml_tensor * hidden,
        ggml_tensor * base,
        ggml_tensor * context) {
    auto * ctx0 = g.ctx0;
    const int64_t rank = model.dspark_markov_w1->ne[0];

    // Concatenation order matches upstream PR #32218 & AtomicChat weights:
    // [state (R), markov_w1[prev] (R), hidden (D), context (D)] -> joint_proj -> [gate (R), cand (R), latent (R)]
    auto * prev_embd = ggml_get_rows(ctx0, model.dspark_markov_w1, prev);
    auto * joint     = ggml_concat(ctx0, state, prev_embd, 0);
    joint            = ggml_concat(ctx0, joint, ggml_concat(ctx0, hidden, context, 0), 0);
    joint            = ggml_add(ctx0, g.build_lora_mm(model.dspark_joint_proj, joint), model.dspark_joint_proj_b);

    const auto chunk = [&](int64_t j) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, joint, rank, joint->ne[1], joint->nb[1], j * rank * joint->nb[0]));
    };

    auto * gate      = ggml_sigmoid(ctx0, chunk(0));
    auto * candidate = ggml_tanh(ctx0, chunk(1));
    state            = ggml_add(ctx0, candidate, ggml_mul(ctx0, gate, ggml_sub(ctx0, state, candidate)));
    auto * latent    = ggml_tanh(ctx0, chunk(2));

    ggml_tensor * bias = nullptr;
    if (model.dspark_markov_w2 != nullptr) {
        bias = g.build_lora_mm(model.dspark_markov_w2, latent);
    } else {
        auto * correction = ggml_add(ctx0, g.build_lora_mm(model.dspark_hidden_out, latent), model.dspark_hidden_out_b);
        bias = g.build_lora_mm(target.output, correction, target.output_s);
    }
    ggml_mul_mat_set_prec(bias, GGML_PREC_F32);
    if (model.dspark_markov_w2_b != nullptr) {
        bias = ggml_add(ctx0, bias, model.dspark_markov_w2_b);
    }
    if (bias->ne[0] != base->ne[0]) {
        bias = ggml_cont(ctx0, ggml_view_2d(ctx0, bias, base->ne[0], bias->ne[1], bias->nb[1], 0));
    }

    auto * logits   = ggml_add(ctx0, base, bias);
    const float cap = model.hparams.f_final_logit_softcapping;
    return ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, logits, 1.0f / cap)), cap);
}

namespace {
static bool ink2_dspark_dev_argmax_enabled() {
    const char * e = std::getenv("LLAMA_DSPARK_DEV_ARGMAX");
    return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
}

static const char * k_ink2_dspark_v3_graph_marker =
    "dflash-inkling2: INK2-DSPARK-V3 targeted LM-head + in-graph device argmax (LLAMA_DSPARK_DEV_ARGMAX)";

static uint32_t ink2_output_prefix(const llm_graph_params & params) {
    const auto & batch = params.ubatch;
    if (batch.n_seqs_unq == 1 && params.n_outputs > 0 && params.n_outputs < batch.n_tokens && batch.output &&
            std::all_of(batch.output, batch.output + params.n_outputs, [](int8_t flag) { return flag != 0; })) {
        return params.n_outputs;
    }
    return 0;
}

static uint32_t ink2_output_draft_rows(const llm_graph_params & params) {
    const auto & batch = params.ubatch;
    if (!batch.output || batch.n_seqs_unq == 0 || batch.n_tokens % batch.n_seqs_unq != 0) {
        return 0;
    }
    const uint32_t nb    = batch.n_seqs_unq;
    const uint32_t block = batch.n_tokens / nb;
    if (block < 2 || params.n_outputs <= 0 || (uint32_t) params.n_outputs % nb != 0) {
        return 0;
    }
    const uint32_t K = (uint32_t) params.n_outputs / nb;
    if (K == 0 || K >= block) {
        return 0;
    }
    for (uint32_t b = 0; b < nb; ++b) {
        const int8_t * row = batch.output + (size_t) b * block;
        if (row[0] != 0) {
            return 0;
        }
        for (uint32_t i = 1; i <= K; ++i) {
            if (row[i] == 0) {
                return 0;
            }
        }
        for (uint32_t i = K + 1; i < block; ++i) {
            if (row[i] != 0) {
                return 0;
            }
        }
    }
    return K;
}

static bool ink2_want_dev_argmax_only(const llm_graph_params & params, uint32_t dr) {
    return dr > 0 && ink2_dspark_dev_argmax_enabled() && params.samplers.empty();
}

// Mode 1 (KV + f_rnn injection) graph input: optionally writes the tail of f_rnn directly
// into the persistent device ring (cparams.ink2_dev_ring) via ggml_set_rows so Mode 1 needs
// zero D2H copy and zero host sync (DF2-SINGLE-SYNC-RING-1).
class llm_graph_input_inkling2_inject final : public llm_graph_input_embd {
public:
    llm_graph_input_inkling2_inject(
            int64_t width, ggml_tensor * ring_buf, int32_t ring_rows, int64_t n_write)
        : llm_graph_input_embd(width)
        , ring_buf(ring_buf)
        , ring_rows(ring_rows)
        , n_write(n_write) {}

    void set_input(const llama_ubatch * ubatch) override {
        llm_graph_input_embd::set_input(ubatch);
        if (ring_write_idxs != nullptr) {
            GGML_ASSERT(ubatch != nullptr && ubatch->n_seqs_unq == 1);
            GGML_ASSERT(ring_buf != nullptr && ring_rows > 0 && n_write > 0 && n_write <= (int64_t) ubatch->n_tokens);
            const int64_t start = (int64_t) ubatch->n_tokens - n_write;
            std::vector<int64_t> idxs((size_t) n_write);
            for (int64_t i = 0; i < n_write; ++i) {
                const int64_t k      = start + i;
                const int64_t seq_id = (int64_t) ubatch->seq_id[k][0];
                const int64_t pos    = (int64_t) ubatch->pos[k];
                GGML_ASSERT(seq_id >= 0 && pos >= 0);
                const int64_t slot = seq_id * (int64_t) ring_rows + (pos % (int64_t) ring_rows);
                GGML_ASSERT(slot < ring_buf->ne[1]);
                idxs[(size_t) i] = slot;
            }
            ggml_backend_tensor_set(ring_write_idxs, idxs.data(), 0, (size_t) n_write * sizeof(int64_t));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (params.ubatch.embd == nullptr || params.ubatch.token != nullptr) {
            return false;
        }
        const bool want_ring =
            params.cparams.ink2_dev_ring != nullptr &&
            params.cparams.ink2_dev_ring_rows > 0 &&
            params.ubatch.n_seqs_unq == 1;
        if (want_ring != (ring_write_idxs != nullptr)) {
            return false;
        }
        if (want_ring) {
            if (params.cparams.ink2_dev_ring != ring_buf ||
                params.cparams.ink2_dev_ring_rows != ring_rows) {
                return false;
            }
            const int64_t want_write = std::min<int64_t>(params.ubatch.n_tokens, ring_rows);
            if (want_write != n_write) {
                return false;
            }
        }
        return llm_graph_input_embd::can_reuse(params);
    }

    ggml_tensor * ring_write_idxs = nullptr; // I64 [n_write] when dev_ring active
    ggml_tensor * ring_buf        = nullptr;
    const int32_t ring_rows       = 0;
    const int64_t n_write         = 0;
};

// A prefix or targeted draft-slot request stops the recurrent head early and (for Pattern A)
// slices the 200k-vocab LM head to only the K requested draft columns [1..K] per block while
// emitting in-graph device argmax directly without materializing full logits.
class llm_graph_input_inkling2_draft final : public llm_graph_input_embd_h {
public:
    llm_graph_input_inkling2_draft(int64_t width, const llm_graph_params & params)
        : llm_graph_input_embd_h(width)
        , prefix_rows(ink2_output_prefix(params))
        , draft_rows(ink2_output_draft_rows(params))
        , dev_argmax_only(ink2_want_dev_argmax_only(params, draft_rows))
        , n_seqs_unq(params.ubatch.n_seqs_unq) {}

    bool can_reuse(const llm_graph_params & params) override {
        const uint32_t dr = ink2_output_draft_rows(params);
        return params.ubatch.token != nullptr &&
               params.ubatch.embd  != nullptr &&
               n_seqs_unq      == params.ubatch.n_seqs_unq &&
               prefix_rows     == ink2_output_prefix(params) &&
               draft_rows      == dr &&
               dev_argmax_only == ink2_want_dev_argmax_only(params, dr) &&
               llm_graph_input_embd_h::can_reuse(params);
    }

    const uint32_t prefix_rows;
    const uint32_t draft_rows;
    const bool     dev_argmax_only;
    const uint32_t n_seqs_unq;
};

// Mode 2 (draft block) with GPU-resident f_rnn ring: passes ONLY token IDs + 1 int32 ring slot
// index per active block (4 B/slot instead of 8*n_embd*4 B H2D) and reads context via ggml_get_rows.
class llm_graph_input_inkling2_draft_ring final : public llm_graph_input_i {
public:
    explicit llm_graph_input_inkling2_draft_ring(const llm_graph_params & params)
        : cparams(params.cparams)
        , ring_buf(params.cparams.ink2_dev_ring)
        , n_tokens_expected(params.ubatch.n_tokens)
        , prefix_rows(ink2_output_prefix(params))
        , draft_rows(ink2_output_draft_rows(params))
        , dev_argmax_only(ink2_want_dev_argmax_only(params, draft_rows))
        , n_seqs_unq(params.ubatch.n_seqs_unq) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch != nullptr && ubatch->token != nullptr && ubatch->embd == nullptr);
        GGML_ASSERT((int64_t) ubatch->n_tokens == n_tokens_expected);
        GGML_ASSERT(cparams.ink2_dev_ring == ring_buf && cparams.ink2_dev_ring_read_slots != nullptr);

        ggml_backend_tensor_set(tokens, ubatch->token, 0, (size_t) ubatch->n_tokens * sizeof(int32_t));

        const int64_t nb    = ubatch->n_seqs_unq;
        const int64_t block = ubatch->n_tokens / nb;
        GGML_ASSERT(nb == (int64_t) n_seqs_unq && ubatch->n_tokens % nb == 0);

        std::vector<int32_t> idxs((size_t) nb);
        for (int64_t b = 0; b < nb; ++b) {
            const llama_seq_id sid = ubatch->seq_id[b * block][0];
            GGML_ASSERT(sid >= 0 && (uint32_t) sid < cparams.ink2_dev_ring_read_n);
            const int32_t slot = cparams.ink2_dev_ring_read_slots[sid];
            GGML_ASSERT(slot >= 0 && slot < ring_buf->ne[1]);
            idxs[(size_t) b] = slot;
        }
        ggml_backend_tensor_set(read_idxs, idxs.data(), 0, (size_t) nb * sizeof(int32_t));
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (params.ubatch.token == nullptr || params.ubatch.embd != nullptr) {
            return false;
        }
        if (params.cparams.ink2_dev_ring != ring_buf ||
            params.cparams.ink2_dev_ring_read_slots == nullptr ||
            params.cparams.ink2_dev_ring_read_n == 0) {
            return false;
        }
        const uint32_t dr = ink2_output_draft_rows(params);
        return (int64_t) params.ubatch.n_tokens == n_tokens_expected &&
               n_seqs_unq      == params.ubatch.n_seqs_unq &&
               prefix_rows     == ink2_output_prefix(params) &&
               draft_rows      == dr &&
               dev_argmax_only == ink2_want_dev_argmax_only(params, dr);
    }

    ggml_tensor * tokens    = nullptr; // I32 [n_tokens]
    ggml_tensor * read_idxs = nullptr; // I32 [nb]

    const llama_cparams & cparams;
    ggml_tensor * ring_buf = nullptr;
    const int64_t n_tokens_expected;
    const uint32_t prefix_rows;
    const uint32_t draft_rows;
    const bool     dev_argmax_only;
    const uint32_t n_seqs_unq;
};

// Graph-reserve input for token-only dummy ubatches (ubatch.embd == nullptr): never reused for
// real token+embd or dev-ring draft blocks.
class llm_graph_input_inkling2_reserve final : public llm_graph_input_embd {
public:
    explicit llm_graph_input_inkling2_reserve(int64_t width) : llm_graph_input_embd(width) {}

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.token != nullptr &&
               params.ubatch.embd  == nullptr &&
               params.cparams.ink2_dev_ring_read_slots == nullptr &&
               llm_graph_input_embd::can_reuse(params);
    }
};
} // namespace

llama_model_dflash::graph_inkling2::graph_inkling2(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params), model(model) {
    auto * positions = build_inp_pos();
    auto * attn      = build_attn_inp_kv_iswa();

    const int64_t rank    = model.dspark_markov_w1->ne[0];
    const int64_t ntarget = (int64_t) model.target_layer_ids.size();

    const auto mix = [&](ggml_tensor * features, int row, ggml_tensor * norm) {
        auto * x    = ggml_reshape_3d(ctx0, features, n_embd, ntarget, n_tokens);
        auto * taps = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3)); // [ntarget, n_embd, n_tokens]
        ggml_tensor * weights = nullptr;
        if (model.dspark_markov_w2 != nullptr) {
            // Projected checkpoint stores pre-softmaxed convex weights per layer + Markov head.
            weights = row == n_layer ? model.dspark_fuse : model.layers[row].dflash_ctx_mix;
        } else {
            weights = ggml_soft_max(ctx0, ggml_view_1d(ctx0, model.dspark_fuse, ntarget, row * model.dspark_fuse->nb[1]));
        }
        auto * mixed = ggml_sum_rows(ctx0, ggml_mul(ctx0, taps, weights)); // [1, n_embd, n_tokens]
        return build_norm(ggml_reshape_2d(ctx0, mixed, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, row == n_layer ? -1 : row);
    };

    //
    // Mode 1: KV cache injection (embd-only batch, width = n_embd_inp_enc = ntarget * n_embd).
    // Mixes the 4 target visit taps separately for each draft layer's K/V context projection and
    // emits the Markov head's fused context vector f_rnn in res->t_h_nextn (or directly into
    // cparams.ink2_dev_ring on GPU with zero D2H / zero host sync under DF2-SINGLE-SYNC-RING-1).
    //
    if (ubatch.embd && !ubatch.token) {
        const int64_t n_embd_inp   = hparams.n_embd_inp_enc();
        const bool    use_dev_ring = cparams.ink2_dev_ring != nullptr &&
                                     cparams.ink2_dev_ring_rows > 0 &&
                                     ubatch.n_seqs_unq == 1;
        const int64_t n_write      = use_dev_ring ? std::min<int64_t>(n_tokens, cparams.ink2_dev_ring_rows) : 0;
        auto inp = std::make_unique<llm_graph_input_inkling2_inject>(
                n_embd_inp,
                use_dev_ring ? cparams.ink2_dev_ring : nullptr,
                use_dev_ring ? cparams.ink2_dev_ring_rows : 0,
                n_write);
        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, n_tokens);
        ggml_set_input(inp->embd);
        ggml_tensor * ring_write_idxs = nullptr;
        if (use_dev_ring) {
            ring_write_idxs = inp->ring_write_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_write);
            ggml_set_input(ring_write_idxs);
        }
        auto * features = inp->embd;
        cb(features, "inp_target_features", -1);
        res->add_input(std::move(inp));

        for (int il = 0; il < n_layer; ++il) {
            const auto & l   = model.layers[il];
            const int64_t hd = hparams.n_embd_head_k(il);
            const int64_t nk = hparams.n_head_kv(il);

            auto * context = mix(features, il, l.dflare_norm);
            cb(context, "dspark_context", il);

            auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.attn_k_ctx, context), hd, nk, n_tokens);
            auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.attn_v_ctx, context), hd, nk, n_tokens);
            k = build_norm(k, l.attn_k_ctx_norm, nullptr, LLM_NORM_RMS, il);
            k = ggml_rope_ext(
                    ctx0, k, positions, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            cb(k, "Kcur_injected", il);
            cb(v, "Vcur_injected", il);

            const bool   swa   = hparams.is_swa(il);
            const auto * kv    = swa ? attn->mctx->get_swa() : attn->mctx->get_base();
            auto       * k_rot = swa ? attn->self_k_rot_swa  : attn->self_k_rot;
            auto       * v_rot = swa ? attn->self_v_rot_swa  : attn->self_v_rot;
            if (k_rot) {
                k = llama_mul_mat_hadamard(ctx0, k, k_rot);
            }
            if (v_rot) {
                v = llama_mul_mat_hadamard(ctx0, v, v_rot);
            }
            ggml_build_forward_expand(gf, kv->cpy_k(ctx0, k, swa ? attn->get_k_idxs_swa() : attn->get_k_idxs(), il));
            ggml_build_forward_expand(gf, kv->cpy_v(ctx0, v, swa ? attn->get_v_idxs_swa() : attn->get_v_idxs(), il));
        }

        ggml_tensor * f_rnn_out = mix(features, n_layer, model.dspark_norm);
        cb(f_rnn_out, "dspark_f_rnn", -1);
        res->t_embd = f_rnn_out;
        if (use_dev_ring) {
            const int64_t start = n_tokens - n_write;
            ggml_tensor * f_src = (start == 0)
                ? f_rnn_out
                : ggml_view_2d(ctx0, f_rnn_out, n_embd, n_write, f_rnn_out->nb[1], (size_t) start * f_rnn_out->nb[1]);
            ggml_tensor * ring_upd = ggml_set_rows(ctx0, cparams.ink2_dev_ring, f_src, ring_write_idxs);
            ggml_build_forward_expand(gf, ring_upd);
        } else {
            res->t_h_nextn = f_rnn_out;
            ggml_build_forward_expand(gf, res->t_h_nextn);
        }
        return;
    }

    //
    // Mode 2: Draft block decode (token+embd batch, dev-ring token batch, or token-only sched_reserve).
    //
    GGML_ASSERT(cparams.ctx_other != nullptr);
    const auto * target = llama_get_model(cparams.ctx_other);
    GGML_ASSERT(target->tok_embd != nullptr && target->tok_norm != nullptr && target->output != nullptr);
    if ((target->arch != LLM_ARCH_INKLING2 && target->arch != LLM_ARCH_INKLING2_LOOP) ||
            target->hparams.n_embd != hparams.n_embd ||
            (!model.dspark_markov_w2 && target->output->ne[1] != (int64_t) hparams.n_vocab_padded)) {
        throw std::runtime_error("Inkling2 DSpark requires a matching Inkling2 target model");
    }

    const int64_t nb = ubatch.n_seqs_unq;
    GGML_ASSERT(nb > 0 && n_tokens % nb == 0);
    const int64_t block = n_tokens / nb;

    ggml_tensor * tokens       = nullptr;
    ggml_tensor * f_rnn        = nullptr;
    ggml_tensor * ring_context = nullptr;
    uint32_t prefix_rows     = 0;
    uint32_t draft_rows      = 0;
    bool     dev_argmax_only = false;

    const bool use_dev_ring_read =
        ubatch.token != nullptr &&
        ubatch.embd  == nullptr &&
        cparams.ink2_dev_ring != nullptr &&
        cparams.ink2_dev_ring_read_slots != nullptr &&
        cparams.ink2_dev_ring_read_n > 0;

    if (ubatch.embd) {
        auto inp = std::make_unique<llm_graph_input_inkling2_draft>(n_embd, params);
        prefix_rows     = inp->prefix_rows;
        draft_rows      = inp->draft_rows;
        dev_argmax_only = inp->dev_argmax_only;
        tokens = inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);
        f_rnn = inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->h);
        // set_input() writes embd only for token-less batches; aliasing it to h keeps can_reuse() valid
        inp->embd = inp->h;
        res->t_inp_tokens = tokens;
        res->add_input(std::move(inp));
    } else if (use_dev_ring_read) {
        auto inp = std::make_unique<llm_graph_input_inkling2_draft_ring>(params);
        prefix_rows     = inp->prefix_rows;
        draft_rows      = inp->draft_rows;
        dev_argmax_only = inp->dev_argmax_only;
        tokens = inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);
        ggml_tensor * read_idxs = inp->read_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, nb);
        ggml_set_input(read_idxs);
        ring_context = ggml_get_rows(ctx0, cparams.ink2_dev_ring, read_idxs); // [n_embd, nb]
        res->t_inp_tokens = tokens;
        res->add_input(std::move(inp));
    } else {
        auto inp = std::make_unique<llm_graph_input_inkling2_reserve>(n_embd);
        tokens = inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = tokens;
        res->add_input(std::move(inp));
        f_rnn = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens), 0.0f);
    }

    // Anchor ids: strided 1D view over every block-th token (no ggml_cont_1d copy node). GET_ROWS on
    // CPU and CUDA/HIP reads src1 through nb10, so a non-contiguous index tensor is supported.
    auto * ids     = ggml_view_1d(ctx0, tokens, nb, 0);
    ids->nb[0] = block * tokens->nb[0];
    ids->nb[1] = ids->nb[2] = ids->nb[3] = nb * ids->nb[0];
    auto * anchors = ggml_get_rows(ctx0, target->tok_embd, ids);
    anchors = ggml_mul(ctx0,
            ggml_rms_norm(ctx0, anchors, model.tok_norm ? hparams.f_norm_rms_eps : target->hparams.f_norm_rms_eps),
            model.tok_norm ? model.tok_norm : target->tok_norm);

    auto * cur = ggml_reshape_3d(ctx0, anchors, n_embd, 1, nb);
    if (block > (int64_t) hparams.dflash_block_size) {
        // Reservation graph (n_ubatch > block_size): embed all tokens directly.
        cur = ggml_get_rows(ctx0, target->tok_embd, tokens);
    } else if (block > 1) {
        auto * mask = model.dspark_mask_embd;
        if (model.dspark_markov_w2 != nullptr) {
            mask = ggml_view_2d(ctx0, mask, n_embd, block - 1, mask->nb[1], 0);
        }
        auto * mask_f32 = mask->type == GGML_TYPE_F32 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F32);
        auto * masks    = ggml_repeat_4d(ctx0, mask_f32, n_embd, block - 1, nb, 1);
        cur = ggml_concat(ctx0, cur, masks, 1);
    }
    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);
    cb(cur, "inp_dspark_embd", -1);

    // Every draft slot in the block shares the anchor's SWA window so later slots do not drop
    // the oldest context positions on SWA layers (0 and 2).
    attn->block_uniform_swa = true;

    for (int il = 0; il < n_layer; ++il) {
        const auto & l   = model.layers[il];
        const int64_t hd = hparams.n_embd_head_k(il);

        auto * residual = cur;
        cur = build_norm(cur, l.attn_norm, nullptr, LLM_NORM_RMS, il);

        auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, cur), hd, hparams.n_head(il),    n_tokens);
        auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), hd, hparams.n_head_kv(il), n_tokens);
        auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), hd, hparams.n_head_kv(il), n_tokens);

        q = build_norm(q, l.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        k = build_norm(k, l.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        q = ggml_rope_ext(
                ctx0, q, positions, nullptr,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        k = ggml_rope_ext(
                ctx0, k, positions, nullptr,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);

        cur = build_attn(attn, l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f / sqrtf((float) hd), il);
        residual = ggml_add(ctx0, residual, cur);

        cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cur = build_ffn(cur, l.ffn_up, nullptr, nullptr, l.ffn_gate, nullptr, nullptr,
                l.ffn_down, nullptr, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cur = ggml_add(ctx0, residual, cur);
        cb(cur, "dspark_layer", il);
    }

    const bool is_block = is_draft_block(*this);
    cur = output_rows(*this, cur, is_block);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_embd = cur;

    // INK2-V3 Pattern A (LLAMA_DSPARK_DEV_ARGMAX=1 default):
    // When every block requests only draft slots [1..K] (anchor slot 0 and tail slots K+1..block-1
    // excluded), slice `cur` to ONLY those K*nb columns before the 200k-vocab target->output LM head,
    // run only K Markov RNN steps, and emit in-graph device argmax directly into res->t_argmax
    // (skipping res->t_logits materialization/concat/permute/D2H completely when dev_argmax_only).
    if (draft_rows > 0 && block <= (int64_t) hparams.dflash_block_size) {
        const int64_t K = (int64_t) draft_rows;

        auto * cur_3d   = ggml_reshape_3d(ctx0, cur, n_embd, block, nb);
        auto * cur_sel  = ggml_cont(ctx0, ggml_view_3d(ctx0, cur_3d, n_embd, K, nb,
                cur_3d->nb[1], cur_3d->nb[2], cur_3d->nb[1]));
        auto * cur_flat = ggml_reshape_2d(ctx0, cur_sel, n_embd, K * nb);
        cb(cur_flat, "dspark_lm_head_inp", -1);

        auto * base = build_lora_mm(target->output, cur_flat, target->output_s);
        ggml_mul_mat_set_prec(base, GGML_PREC_F32);
        if (base->ne[0] > (int64_t) hparams.n_vocab_unpadded) {
            base = ggml_view_2d(ctx0, base, hparams.n_vocab_unpadded, K * nb, base->nb[1], 0);
        }

        const auto column_sel = [&](ggml_tensor * t, int64_t j) {
            return ggml_cont(ctx0, ggml_view_2d(ctx0, t, t->ne[0], nb, K * t->nb[1], j * t->nb[1]));
        };

        auto * state   = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, nb), 0.0f);
        auto * context = ring_context
            ? ring_context
            : ggml_cont(ctx0, ggml_view_2d(ctx0, f_rnn, f_rnn->ne[0], nb, block * f_rnn->nb[1], 0));
        auto * prev    = ids;

        ggml_tensor * am_2d      = nullptr;
        ggml_tensor * logits_acc = nullptr;
        for (int64_t j = 0; j < K; ++j) {
            auto * col = build_inkling2_head(*this, model, *target, prev, state,
                    column_sel(cur_flat, j), column_sel(base, j), context);
            // DTREE-A guarantees lowest-ID tie-breaking on both CPU and HIP argmax.
            auto * step_am    = ggml_argmax(ctx0, col);
            auto * step_am_2d = ggml_reshape_2d(ctx0, step_am, 1, nb);
            am_2d = (am_2d == nullptr) ? step_am_2d : ggml_concat(ctx0, am_2d, step_am_2d, 0);
            prev  = step_am;
            if (!dev_argmax_only) {
                logits_acc = (logits_acc == nullptr) ? col : ggml_concat(ctx0, logits_acc, col, 1);
            }
        }

        // am_2d has shape [K, nb] contiguous: element (j, b) sits at linear offset b*K + j,
        // matching output_ids for batch.output[b*block + 1 + j] == 1.
        auto * am_1d = ggml_reshape_1d(ctx0, am_2d, K * nb);
        ggml_set_name(am_1d, "result_argmax");
        ggml_set_output(am_1d);
        res->t_argmax = am_1d;
        cb(res->t_argmax, "result_argmax", -1);
        ggml_build_forward_expand(gf, res->t_argmax);

        if (!dev_argmax_only) {
            logits_acc = ggml_reshape_3d(ctx0, logits_acc, logits_acc->ne[0], nb, K);
            logits_acc = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, logits_acc, 0, 2, 1, 3)),
                    logits_acc->ne[0], nb * K);
            res->t_logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits_acc, hparams.n_vocab_unpadded, nb * K,
                    logits_acc->nb[1], 0));
            cb(res->t_logits, "result_output", -1);
            ggml_build_forward_expand(gf, res->t_logits);
        }

        static std::atomic<bool> logged_v3_graph = false;
        if (!logged_v3_graph.exchange(true, std::memory_order_relaxed)) {
            LLAMA_LOG_INFO("%s: %s (nb=%lld, K=%lld/%lld, dev_argmax_only=%d)\n",
                    __func__, k_ink2_dspark_v3_graph_marker,
                    (long long) nb, (long long) K, (long long) block, (int) dev_argmax_only);
        }
        return;
    }

    auto * base = build_lora_mm(target->output, cur, target->output_s);
    cb(cur, "dspark_lm_head_inp", -1);
    ggml_mul_mat_set_prec(base, GGML_PREC_F32);
    if (base->ne[0] > (int64_t) hparams.n_vocab_unpadded) {
        base = ggml_view_2d(ctx0, base, hparams.n_vocab_unpadded, base->ne[1], base->nb[1], 0);
    }

    if (!is_block) {
        res->t_logits = ggml_cont(ctx0, base);
        ggml_build_forward_expand(gf, res->t_logits);
        return;
    }

    auto * state  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, nb), 0.0f);
    auto * logits = ggml_cont(ctx0, ggml_view_2d(ctx0, base, base->ne[0], nb, block * base->nb[1], 0));

    const auto column = [&](ggml_tensor * t, int64_t i) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, t, t->ne[0], nb, block * t->nb[1], i * t->nb[1]));
    };

    auto * context = ring_context ? ring_context : column(f_rnn, 0);
    auto * prev    = ids;

    const int64_t head_rows = prefix_rows ? (int64_t) prefix_rows : block;
    for (int64_t i = 1; i < head_rows; ++i) {
        auto * col = build_inkling2_head(*this, model, *target, prev, state, column(cur, i), column(base, i), context);
        logits = ggml_concat(ctx0, logits, col, 1);
        if (i + 1 < head_rows) {
            // DTREE-A guarantees lowest-ID tie-breaking on both CPU and HIP argmax.
            prev = ggml_argmax(ctx0, col);
        }
    }

    logits = ggml_reshape_3d(ctx0, logits, logits->ne[0], nb, head_rows);
    logits = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, logits, 0, 2, 1, 3)), logits->ne[0], nb * head_rows);
    res->t_logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits, hparams.n_vocab_unpadded, nb * head_rows, logits->nb[1], 0));
    cb(res->t_logits, "result_output", -1);
    ggml_build_forward_expand(gf, res->t_logits);
}
