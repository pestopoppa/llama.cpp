#include "models.h"

#include "llama-impl.h"
#include "llama-ext.h"
#include "llama-dflash-select.h"
#include "llama-dspruce.h"
#include "ggml-c27r6-defaults.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <memory>
#include <array>
#include <map>
#include <mutex>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// ---- DF2-COMPACT-VOCAB-SUBHEAD-1: packed compact lm_head cache ---------------------------------------------------
struct llama_dflash_compact_vocab {
    int64_t k = 0;
    ggml_tensor * w = nullptr;    // [n_embd, K], output->type, rows bit-identical to output rows ids[i]
    ggml_tensor * ids = nullptr;  // I32 [K]
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
};

static const llama_dflash_compact_vocab * llama_dflash_compact_vocab_get(const ggml_tensor * output) {
    static std::mutex mtx;
    static std::map<const ggml_tensor *, llama_dflash_compact_vocab *> cache; // lives for process lifetime
    const char * emap = getenv("LLAMA_DFLASH_COMPACT_VOCAB_MAP");
    const char * ek   = getenv("LLAMA_DFLASH_COMPACT_VOCAB");
    if ((!emap || !*emap) && (!ek || atoll(ek) <= 0)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(output);
    if (it != cache.end()) {
        return it->second;
    }
    const int64_t V = output->ne[1];
    std::vector<int32_t> ids;
    if (emap && *emap) {
        FILE * f = fopen(emap, "r");
        if (!f) { GGML_ABORT("LLAMA_DFLASH_COMPACT_VOCAB_MAP: cannot open %s", emap); }
        std::vector<uint8_t> seen(V, 0);
        long long v;
        while (fscanf(f, "%lld", &v) == 1) {
            if (v < 0 || v >= V) { GGML_ABORT("LLAMA_DFLASH_COMPACT_VOCAB_MAP: id %lld out of range [0,%lld)", v, (long long) V); }
            if (seen[v]) { GGML_ABORT("LLAMA_DFLASH_COMPACT_VOCAB_MAP: duplicate id %lld", v); }
            seen[v] = 1;
            ids.push_back((int32_t) v);
        }
        if (!feof(f)) { GGML_ABORT("LLAMA_DFLASH_COMPACT_VOCAB_MAP: parse error in %s", emap); }
        fclose(f);
    } else {
        const int64_t k = std::min<int64_t>(atoll(ek), V);
        for (int64_t i = 0; i < k; i++) ids.push_back((int32_t) i);
    }
    if (ids.empty() || (int64_t) ids.size() >= V) {
        cache[output] = nullptr; // nothing to gain: full lm_head
        return nullptr;
    }
    switch (output->type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: break;
        default: GGML_ABORT("LLAMA_DFLASH_COMPACT_VOCAB: unsupported lm_head type %s (fail-closed)", ggml_type_name(output->type));
    }
    GGML_ASSERT(output->buffer != nullptr && ggml_is_contiguous(output));
    auto * cv = new llama_dflash_compact_vocab();
    cv->k = (int64_t) ids.size();
    ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
    cv->ctx = ggml_init(ip);
    cv->w   = ggml_new_tensor_2d(cv->ctx, output->type, output->ne[0], cv->k);
    cv->ids = ggml_new_tensor_1d(cv->ctx, GGML_TYPE_I32, cv->k);
    ggml_set_name(cv->w, "dflash_compact_lm_head");
    ggml_set_name(cv->ids, "dflash_compact_ids");
    cv->buf = ggml_backend_alloc_ctx_tensors_from_buft(cv->ctx, ggml_backend_buffer_get_type(output->buffer));
    GGML_ASSERT(cv->buf != nullptr);
    ggml_backend_buffer_set_usage(cv->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t rb = output->nb[1];
    std::vector<uint8_t> packed(rb * cv->k);
    bool contiguous_prefix = true;
    for (int64_t i = 0; i < cv->k; i++) {
        if (ids[i] != i) { contiguous_prefix = false; break; }
    }
    if (contiguous_prefix) {
        // Single bulk transfer for contiguous [0..K) instead of K per-row PCIe D2H calls (>180s on MI210!)
        ggml_backend_tensor_get(output, packed.data(), 0, rb * (size_t) cv->k);
    } else {
        // Single bulk D2H transfer of lm_head + fast host-RAM row gather (<0.1s vs >180s per-row D2H)
        std::vector<uint8_t> full_raw(ggml_nbytes(output));
        ggml_backend_tensor_get(output, full_raw.data(), 0, full_raw.size());
        for (int64_t i = 0; i < cv->k; i++) {
            memcpy(packed.data() + (size_t) i * rb, full_raw.data() + (size_t) ids[i] * rb, rb);
        }
    }
    ggml_backend_tensor_set(cv->w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(cv->ids, ids.data(), 0, ids.size() * sizeof(int32_t));
    fprintf(stderr, "[dflash-compact-vocab] ACTIVE: K=%lld / V=%lld (%s, %s, packed %.1f MiB)\n", (long long) cv->k,
            (long long) V, emap && *emap ? emap : "contiguous", ggml_type_name(output->type), packed.size() / 1048576.0);
    cache[output] = cv;
    return cv;
}


// INF-77 DS41-B13. DeepSeek-V4.1-Flash DSpark ships as its own architecture
// ("deepseek41-dspark", /mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash-DSpark.gguf):
// canonical llama.cpp KV names under that prefix, the port's own deepseek41 per-block tensor
// names, DSpark-only keys under a `dspark.` infix, and token_embd/output carried in the file
// rather than borrowed from the target. It is served by llama_model_dflash because the DSV4
// DSpark graph and the block-parallel speculative driver are already here -- only loading
// differs.
//
// The two structural differences from a DFlash drafter:
//   * there is NO encoder. main_proj/main_norm are per-block-0 tensors and are applied inside
//     the decoder's embd branch (model.py:1130), so the driver feeds the raw concatenated
//     target features straight in instead of doing llama_encode + a second llama_decode.
//   * the Markov/confidence heads use the checkpoint's own names and an [n_embd+rank] 1-D
//     confidence projection.
static void dsv41_dspark_load_hparams(llama_model_loader & ml, llama_hparams & hparams,
        std::vector<int32_t> & target_layer_ids) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,          hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,                hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,             hparams.n_swa);
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,           hparams.n_ff_exp);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,                  hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,                 hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,                  hparams.expert_weights_norm);
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,              hparams.swiglu_clamp_exp, hparams.n_layer_all);
    hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;

    {
        std::string scoring_func;
        if (ml.get_key(LLM_KV_EXPERT_GATING_FUNC, scoring_func, false)) {
            if (scoring_func != "sqrtsoftplus") {
                throw std::runtime_error("deepseek41-dspark: unsupported scoring_func '" + scoring_func + "'");
            }
            hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS;
        } else {
            ml.get_key(LLM_KV_EXPERT_GATING_FUNC, hparams.expert_gating_func);
        }
    }

    // model.py:1034 -- DSparkAttention asserts compress_ratio == 0 on every stage.
    ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, false);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (hparams.dsv4_compress_ratios[il] != 0) {
            throw std::runtime_error("deepseek41-dspark: every stage must have compress_ratio 0");
        }
    }

    // DSpark-only keys, under the `dspark.` infix the converter writes.
    {
        uint32_t block_size = 0;
        ml.get_key(LLM_KV_DSPARK_BLOCK_SIZE, block_size);
        if (block_size == 0) {
            throw std::runtime_error("deepseek41-dspark: dspark.block_size must be > 0");
        }
        hparams.dflash_block_size = block_size;

        uint32_t noise_token_id = 0;
        ml.get_key(LLM_KV_DSPARK_NOISE_TOKEN_ID, noise_token_id);
        if (noise_token_id > (uint32_t) std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error("deepseek41-dspark: dspark.noise_token_id does not fit in int32_t");
        }
        hparams.dflash_noise_token_id = (int32_t) noise_token_id;
    }

    {
        std::vector<int32_t> ids;
        ml.get_arr(LLM_KV_DSPARK_TARGET_LAYER_IDS, ids);
        if (ids.empty()) {
            throw std::runtime_error("deepseek41-dspark: dspark.target_layer_ids is empty");
        }
        target_layer_ids = ids;

        // model.py:1113 -- main_proj is Linear(target_hidden * len(target_layer_ids), dim). The
        // AUTHORITATIVE width is the weight's own input dimension, not len(ids)*n_embd: those two
        // agree only while the drafter and the target share a hidden size, which is a property of
        // this checkpoint and not of the format. Take it from the tensor and derive the implied
        // per-layer target width, so the driver can check a real number instead of a coincidence.
        const struct ggml_tensor * main_proj_meta = ml.get_tensor_meta("blk.0.dspark_main_proj.weight");
        if (main_proj_meta == nullptr) {
            throw std::runtime_error("deepseek41-dspark: blk.0.dspark_main_proj.weight is missing");
        }

        const int64_t n_embd_inp_enc = main_proj_meta->ne[0];
        if (n_embd_inp_enc <= 0 || n_embd_inp_enc > (int64_t) std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("deepseek41-dspark: main_proj input width is out of range");
        }
        if (n_embd_inp_enc % (int64_t) ids.size() != 0) {
            throw std::runtime_error("deepseek41-dspark: main_proj input width " +
                    std::to_string(n_embd_inp_enc) + " is not a multiple of the " +
                    std::to_string(ids.size()) + " target layers");
        }

        hparams.n_embd_inp_enc_impl = (uint32_t) n_embd_inp_enc;

        LLAMA_LOG_INFO("%s: DSpark main_proj: %lld -> %u (%zu target layers x %lld)\n", __func__,
                (long long) n_embd_inp_enc, hparams.n_embd, ids.size(),
                (long long) (n_embd_inp_enc/(int64_t) ids.size()));
    }

    hparams.dspark_v41 = true;

    GGML_ASSERT(hparams.n_swa > 0);
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        hparams.is_swa_impl[il] = true;
    }
    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
}

void llama_model_dflash::load_arch_hparams(llama_model_loader & ml) {
    if (arch == LLM_ARCH_DEEPSEEK41_DSPARK) {
        dsv41_dspark_load_hparams(ml, hparams, target_layer_ids);
        type = LLM_TYPE_UNKNOWN;
        return;
    }


    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LOGIT_SCALE,                  hparams.f_logit_scale, false);
    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,      hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_EMBEDDING_SCALE,              hparams.f_embedding_scale, false);

    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,        hparams.dflash_block_size,       false);
    ml.get_key(LLM_KV_DFLASH_FC_NORM,           hparams.dflash_fc_norm,          false);
    ml.get_key(LLM_KV_DFLASH_CONV_KERNEL_SIZE, hparams.dflash_conv_kernel_size, false);
    ml.get_key(LLM_KV_DFLASH_CONV_GROUP_SIZE,  hparams.dflash_conv_group_size,  false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_RANK,    hparams.dflash_selector_rank,    false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_TOP_K,   hparams.dflash_selector_top_k,   false);
    const bool has_lilicorr = ml.get_key(LLM_KV_LILICORR_HIDDEN_SIZE, hparams.lilicorr_hidden_size, false);
    ml.get_key(LLM_KV_LILICORR_CANDIDATE_TOPK, hparams.lilicorr_candidate_topk, has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_NUM_HEADS,      hparams.lilicorr_num_heads,      has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_NUM_LAYERS,     hparams.lilicorr_layers,         has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_VECTOR_EPS,     hparams.lilicorr_vector_eps,     has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_LOGIT_SCALE,    hparams.lilicorr_logit_scale,    has_lilicorr);
    if (has_lilicorr && (hparams.dflash_block_size < 2 || hparams.lilicorr_hidden_size == 0 ||
            hparams.lilicorr_num_heads == 0 || hparams.lilicorr_hidden_size % hparams.lilicorr_num_heads ||
            hparams.lilicorr_candidate_topk == 0 || hparams.lilicorr_layers == 0 ||
            hparams.dflash_selector_top_k > 0 ||
            (uint64_t) hparams.lilicorr_candidate_topk * (hparams.lilicorr_candidate_topk + 1) > hparams.n_embd)) {
        throw std::runtime_error("invalid LiLiCorr DFlash metadata");
    }

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false)) {
        throw std::runtime_error("DFlash model requires 'target_layers' in GGUF metadata");
    }
    if (target_layer_ids.empty()) {
        throw std::runtime_error("DFlash model requires at least one target layer");
    }

    const bool has_markov = ml.get_tensor_meta("markov_w1.weight") != nullptr;
    hparams.inkling2_dspark = has_markov && (
            ml.get_tensor_meta("dspark_hidden_out.weight") != nullptr ||
            (ml.get_tensor_meta("markov_ctx_mix.weight") != nullptr &&
             ml.get_tensor_meta("blk.0.ctx_mix.weight") != nullptr &&
             ml.get_tensor_meta("markov_w2.bias") != nullptr &&
             ml.get_tensor_meta("token_embd_norm.weight") != nullptr));
    if (hparams.inkling2_dspark) {
        if (hparams.dflash_fc_norm) {
            throw std::runtime_error("Inkling2 DSpark does not support dflash.fc_norm");
        }
        load_hparams_inkling2(ml);
        hparams.n_embd_inp_enc_impl = (uint32_t) target_layer_ids.size() * hparams.n_embd;
        LLAMA_LOG_INFO("%s: Inkling2 DSpark extract_layers = [", __func__);
        for (size_t i = 0; i < target_layer_ids.size(); ++i) {
            LLAMA_LOG_INFO("%d%s", target_layer_ids[i], i + 1 < target_layer_ids.size() ? ", " : "");
        }
        LLAMA_LOG_INFO("] (block_size = %u, n_swa = %u, sample_from_anchor = %s, has_conf = %s)\n",
                hparams.dflash_block_size, hparams.n_swa,
                hparams.dspark_sample_from_anchor ? "true" : "false",
                hparams.dspark_has_confidence_head ? "true" : "false");
        type = LLM_TYPE_UNKNOWN;
        return;
    }

    uint32_t n_embd_tgt = hparams.n_embd;
    const bool has_target_hidden_size = ml.get_key(LLM_KV_TARGET_HIDDEN_SIZE, n_embd_tgt, false);
    if (n_embd_tgt == 0) {
        throw std::runtime_error("DFlash target_hidden_size must be positive");
    }
    if (!has_target_hidden_size) {
        LLAMA_LOG_WARN(
                "%s: missing target_hidden_size; using legacy draft hidden size %u and requiring "
                "the runtime target model to match\n",
                __func__, n_embd_tgt);
    }
    if (target_layer_ids.size() > std::numeric_limits<uint32_t>::max() / n_embd_tgt) {
        throw std::runtime_error("DFlash target feature width overflows uint32_t");
    }
    hparams.n_embd_inp_enc_impl = (uint32_t) target_layer_ids.size() * n_embd_tgt;

    LLAMA_LOG_INFO("%s: DFlash extract_layers = [", __func__);
    for (size_t i = 0; i < target_layer_ids.size(); ++i) {
        LLAMA_LOG_INFO("%d%s", target_layer_ids[i], i + 1 < target_layer_ids.size() ? ", " : "");
    }
    LLAMA_LOG_INFO("]\n");
    LLAMA_LOG_INFO("%s: DFlash target_hidden_size = %u (draft hidden_size = %u)\n",
            __func__, n_embd_tgt, hparams.n_embd);
    if (hparams.dflash_fc_norm) {
        LLAMA_LOG_INFO("%s: DFlash fc_norm = true\n", __func__);
    }

    // DeepSeek-V4 DSpark backbone: stages are full DSV4 blocks, uniform sliding window (the draft KV ring)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult, false);
    if (hparams.dsv4_hc_mult > 0) {
        ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,                hparams.n_lora_q);
        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,             hparams.n_swa);
        ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,           hparams.n_ff_exp);
        ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,                  hparams.n_expert_shared);
        ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,                 hparams.expert_weights_scale);
        ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,                  hparams.expert_weights_norm);
        ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                   hparams.expert_gating_func);
        ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,              hparams.swiglu_clamp_exp, hparams.n_layer_all);
        if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,       hparams.swiglu_clamp_shexp, hparams.n_layer_all, 0)) {
            hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
        }
        ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
        ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
        ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
        ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
        ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS,            hparams.dsv4_compress_ratios, false);

        if (hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
            throw std::runtime_error("DSpark DSV4 draft expects sqrtsoftplus MoE scoring");
        }
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if (hparams.dsv4_compress_ratios[il] != 0) {
                throw std::runtime_error("DSpark DSV4 draft expects uncompressed attention on all stages");
            }
        }

        // DS41-B13. The draft-block filler token: DeepSeek's tokenizer ships no MASK, so
        // dspark_noise_token_id (model.py:131) has to travel as metadata. Optional, because the
        // V4 DSpark drafters on this branch do use llama_vocab_mask().
        {
            uint32_t noise_token_id = 0;
            if (ml.get_key(LLM_KV_DFLASH_NOISE_TOKEN_ID, noise_token_id, false)) {
                if (noise_token_id > (uint32_t) std::numeric_limits<int32_t>::max()) {
                    throw std::runtime_error("DSpark noise_token_id does not fit in int32_t");
                }
                hparams.dflash_noise_token_id = (int32_t) noise_token_id;
            }
        }

        // "" / absent -> the V4 DSpark graph; "v41" -> DeepSeek-V4.1-Flash DSpark (model.py:1100).
        {
            std::string dspark_variant;
            ml.get_key(LLM_KV_DFLASH_DSPARK_VARIANT, dspark_variant, false);
            if (dspark_variant == "v41") {
                hparams.dspark_v41 = true;
            } else if (!dspark_variant.empty() && dspark_variant != "v4") {
                throw std::runtime_error("unsupported dspark_variant '" + dspark_variant + "'");
            }
        }

        if (hparams.dspark_v41) {
            if (hparams.dflash_fc_norm) {
                throw std::runtime_error("DSpark v41 does not support dflash.fc_norm");
            }
            // model.py:1020-1029 -- the in-block mask is built for exactly dspark_block_size
            // positions, and the whole draft is one block, so a block size is mandatory here
            // even though plain DFlash defaults it in the driver.
            if (hparams.dflash_block_size == 0) {
                throw std::runtime_error("DSpark v41 draft requires 'block_size' in GGUF metadata");
            }
            if (hparams.dflash_noise_token_id < 0) {
                throw std::runtime_error("DSpark v41 draft requires 'noise_token_id' in GGUF metadata");
            }
            if (hparams.dflash_selector_top_k != 0) {
                throw std::runtime_error("DSpark v41 draft has no DFlash2 selector head");
            }
        }

        GGML_ASSERT(hparams.n_swa > 0);
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hparams.set_swa_pattern(0);
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            hparams.is_swa_impl[il] = true;
        }
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

        type = LLM_TYPE_UNKNOWN;
        return;
    }

    // optional interleaved sliding-window attention with per-layer pattern array.
    // DFlash has a single rope, so the SWA rope == main rope.
    if (ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false) && hparams.n_swa > 0) {
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, hparams.n_layer());
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    }

    std::string decoder_arch;
    ml.get_key(LLM_KV_DECODER_ARCH, decoder_arch, false);
    decoder_laguna = decoder_arch == "laguna";

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_dflash::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    if (hparams.inkling2_dspark) {
        load_tensors_inkling2(ml);
        return;
    }

    // INF-77 DS41-B13: the DeepSeek-V4.1-Flash DSpark drafter, 83 tensors. The per-block set is
    // byte-identical to the deepseek41 backbone's names, so the creation below is the DSV4 branch
    // further down minus the compressor/indexer/engram tensors, plus the five DSpark-only ones
    // and the two tied-but-carried embeddings.
    if (arch == LLM_ARCH_DEEPSEEK41_DSPARK) {
        const int64_t q_lora_rank     = hparams.n_lora_q;
        const int64_t n_ff_exp        = hparams.n_ff_exp;
        const int64_t n_expert_shared = hparams.n_expert_shared;
        const int64_t n_embd_head     = hparams.n_embd_head_k();
        const int64_t o_groups        = hparams.dsv4_o_group_count;
        const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
        const int64_t hc_mult         = hparams.dsv4_hc_mult;
        const int64_t hc_dim          = hc_mult*n_embd;
        const int64_t hc_mix_dim      = (2 + hc_mult)*hc_mult;
        const int64_t n_embd_inp_enc  = hparams.n_embd_inp_enc();

        // model.py:1212-1213 -- tied to the backbone. The converter carries them byte-identically
        // rather than making the drafter depend on ctx_other, so create them here; the graph then
        // never touches cparams.ctx_other.
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
        output   = create_tensor(tn(LLM_TENSOR_OUTPUT,     "weight"), {n_embd, n_vocab}, 0);

        // NOT the backbone's norm: this is mtp.2.norm, the DSpark stage-2 norm the draft head
        // uses (model.py:1145).
        output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

        // model.py:1113-1114, :1130 -- main_norm(main_proj(main_hidden)), on stage 0 only.
        dspark_main_proj = create_tensor(tn(LLM_TENSOR_DSPARK_MAIN_PROJ, "weight", 0), {n_embd_inp_enc, n_embd}, 0);
        dspark_main_norm = create_tensor(tn(LLM_TENSOR_DSPARK_MAIN_NORM, "weight", 0), {n_embd}, 0);

        // model.py:1079-1097. Shapes match what build_dspark_markov_head already expects, so the
        // V4 DSpark head code is reused unchanged; only the tensor NAMES differ.
        {
            const struct ggml_tensor * meta = ml.get_tensor_meta("dspark_markov_embd.weight");
            if (meta == nullptr) {
                throw std::runtime_error("deepseek41-dspark: dspark_markov_embd.weight is missing");
            }
            const int64_t markov_rank = meta->ne[0];

            dspark_markov_w1 = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_EMBD, "weight"), {markov_rank, n_vocab}, 0);
            dspark_markov_w2 = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_HEAD, "weight"), {markov_rank, n_vocab}, 0);

            // [n_embd + rank], 1-D: ggml_mul_mat against a [n_embd+rank, n_blocks] feature block
            // yields [1, n_blocks], which is what the confidence channel is.
            dspark_conf_proj = create_tensor(tn(LLM_TENSOR_DSPARK_CONFIDENCE_PROJ, "weight"), {n_embd + markov_rank}, 0);

            LLAMA_LOG_INFO("%s: DeepSeek-V4.1 DSpark drafter: block=%u, noise=%d, markov rank=%lld\n",
                    __func__, hparams.dflash_block_size, hparams.dflash_noise_token_id, (long long) markov_rank);
        }

        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
            layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
            layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
            layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
            layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head*n_embd_head}, 0);
            layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
            layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
            layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head*n_embd_head/o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
            layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups*o_lora_rank, n_embd}, 0);

            layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
            layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
            layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
            layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
            layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
            layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
            // the VL router bias rides along; registered so the loader accounts for it
            create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B_VL, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);
            layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);

            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                    n_ff_exp*n_expert_shared}, 0);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp*n_expert_shared, n_embd                   }, 0);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                    n_ff_exp*n_expert_shared}, 0);
        }

        return;
    }

    const int64_t n_embd_inp = hparams.n_embd_inp_enc();

    // DSpark = DFlash + a semi-autoregressive Markov head and Confidence head
    //
    // TODO: only Qwen3-style backbones are supported for now; other backbones (e.g. Gemma4)
    //       need their own conversion path and graph tweaks
    const struct ggml_tensor * markov_meta = ml.get_tensor_meta("markov_w1.weight");
    if (markov_meta) {
        const int64_t dspark_markov_rank = markov_meta->ne[0];

        dspark_markov_w1 = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1, "weight"), { dspark_markov_rank, n_vocab }, 0);
        dspark_markov_w2 = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "weight"), { dspark_markov_rank, n_vocab }, 0);

        dspark_conf_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "weight"), { n_embd + dspark_markov_rank, 1 }, 0);
        dspark_conf_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "bias"),   { 1 },             TENSOR_NOT_REQUIRED);

        LLAMA_LOG_INFO("%s: DFlash with DSpark markov head (rank = %lld)\n", __func__, (long long) dspark_markov_rank);
    }

    const struct ggml_tensor * selector_meta = ml.get_tensor_meta("selector_hidden.weight");
    // DFlash2 local convolution, with or without the candidate selector (LiLiCorr drafters have conv, no selector)
    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (conv_meta && n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }
    if (selector_meta) {
        const int64_t rank = hparams.dflash_selector_rank;
        if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
                hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
            throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
        }
        if (n_embd % hparams.dflash_conv_group_size != 0) {
            throw std::runtime_error("DFlash2 hidden size must be divisible by conv_group_size");
        }
        if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
            throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
        }

        dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
        dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
        dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

        LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
                hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
                hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
    }

    if (hparams.lilicorr_layers > 0) {
        const int64_t hidden = hparams.lilicorr_hidden_size;
        const int64_t top_k  = hparams.lilicorr_candidate_topk;
        const int64_t heads  = hparams.lilicorr_num_heads;
        uint32_t factor = 0, mlp = 0;
        ml.get_key(LLM_KV_LILICORR_FACTOR_DIM,      factor);
        ml.get_key(LLM_KV_LILICORR_MLP_HIDDEN_SIZE, mlp);
        const int64_t slots = hparams.dflash_block_size - 1;
        const int feature_bid = n_layer_all + hparams.lilicorr_layers;
        if (factor == 0 || mlp == 0 || hparams.lilicorr_layers > layers.size()) {
            throw std::runtime_error("invalid LiLiCorr head dimensions");
        }
        if (hidden != n_embd) {
            lilicorr_token_proj         = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "weight"), { n_embd, hidden }, 0);
            lilicorr_token_proj_b       = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "bias"),   { hidden },         0);
            lilicorr_token_proj_s       = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
        }
        lilicorr_pass_hidden_proj       = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "weight"), { n_embd, hidden }, 0);
        lilicorr_pass_hidden_proj_b     = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "bias"),   { hidden },         0);
        lilicorr_pass_hidden_proj_s     = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
        lilicorr_feature_norm           = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", feature_bid), { 5 }, 0);
        lilicorr_feature_norm_b         = create_tensor(tn(LLM_TENSOR_FFN_NORM, "bias",   feature_bid), { 5 }, 0);
        lilicorr_feature_mlp_1          = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", feature_bid), { 5, hidden }, 0);
        lilicorr_feature_mlp_1_b        = create_tensor(tn(LLM_TENSOR_FFN_UP,   "bias",   feature_bid), { hidden },    0);
        lilicorr_feature_mlp_3          = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", feature_bid), { hidden, hidden }, 0);
        lilicorr_feature_mlp_3_b        = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias",   feature_bid), { hidden },         0);
        lilicorr_slot_embedding         = create_tensor(tn(LLM_TENSOR_LILICORR_SLOT_EMBD, "weight"), { hidden, slots }, 0);
        lilicorr_rank_embedding         = create_tensor(tn(LLM_TENSOR_LILICORR_RANK_EMBD, "weight"), { hidden, top_k }, 0);
        lilicorr_attention_bias         = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_BIAS, "bias"), { slots * top_k, slots * top_k, heads }, 0);
        lilicorr_context_proj           = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "weight"), { n_embd, hidden }, 0);
        lilicorr_context_proj_b         = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "bias"),   { hidden },         0);
        lilicorr_context_proj_s         = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
        for (uint32_t i = 0; i < hparams.lilicorr_layers; ++i) {
            const int bid = n_layer_all + i;
            layers[i].lilicorr_attn_norm       = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", bid), { hidden }, 0);
            layers[i].lilicorr_mlp_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", bid), { hidden }, 0);
            layers[i].lilicorr_attn_in_proj    = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_IN_PROJ, "weight", i), { hidden, 3 * hidden }, 0);
            layers[i].lilicorr_attn_in_proj_b  = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_IN_PROJ, "bias",   i), { 3 * hidden },         0);
            layers[i].lilicorr_attn_out_proj   = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", bid), { hidden, hidden }, 0);
            layers[i].lilicorr_attn_out_proj_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias",   bid), { hidden },         0);
            layers[i].lilicorr_attn_out_proj_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "scale",  bid), { 1 }, TENSOR_NOT_REQUIRED);
            layers[i].lilicorr_mlp_0           = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", bid), { hidden, mlp }, 0);
            layers[i].lilicorr_mlp_0_b         = create_tensor(tn(LLM_TENSOR_FFN_UP,   "bias",   bid), { mlp },         0);
            layers[i].lilicorr_mlp_0_s         = create_tensor(tn(LLM_TENSOR_FFN_UP,   "scale",  bid), { 1 }, TENSOR_NOT_REQUIRED);
            layers[i].lilicorr_mlp_2           = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", bid), { mlp, hidden }, 0);
            layers[i].lilicorr_mlp_2_b         = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias",   bid), { hidden },      0);
            layers[i].lilicorr_mlp_2_s         = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "scale",  bid), { 1 }, TENSOR_NOT_REQUIRED);
        }
        lilicorr_output_norm            = create_tensor(tn(LLM_TENSOR_LILICORR_OUTPUT_NORM, "weight"), { hidden }, 0);
        lilicorr_anchor_norm            = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_NORM, "weight"), { hidden }, 0);
        lilicorr_factor_input_proj      = create_tensor(tn(LLM_TENSOR_LILICORR_FACTOR_INPUT_PROJ, "weight"), { 3 * hidden, hidden }, 0);
        lilicorr_factor_input_proj_b    = create_tensor(tn(LLM_TENSOR_LILICORR_FACTOR_INPUT_PROJ, "bias"),   { hidden },             0);
        lilicorr_out_head               = create_tensor(tn(LLM_TENSOR_LILICORR_OUT_HEAD, "weight"), { hidden, factor }, 0);
        lilicorr_out_head_b             = create_tensor(tn(LLM_TENSOR_LILICORR_OUT_HEAD, "bias"),   { factor },         0);
        lilicorr_in_head                = create_tensor(tn(LLM_TENSOR_LILICORR_IN_HEAD, "weight"), { hidden, factor }, 0);
        lilicorr_in_head_b              = create_tensor(tn(LLM_TENSOR_LILICORR_IN_HEAD, "bias"),   { factor },         0);
        lilicorr_anchor_out_head        = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_OUT_HEAD, "weight"), { hidden, factor }, 0);
        lilicorr_anchor_out_head_b      = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_OUT_HEAD, "bias"),   { factor },         0);

        LLAMA_LOG_INFO("%s: DFlash with LiLiCorr head (hidden = %u, top-k = %u, heads = %u, layers = %u, factor = %u, mlp = %u)\n",
                __func__, hparams.lilicorr_hidden_size, hparams.lilicorr_candidate_topk, hparams.lilicorr_num_heads,
                hparams.lilicorr_layers, factor, mlp);
    }

    fc              = create_tensor(tn(LLM_TENSOR_FC,              "weight"), { n_embd_inp, n_embd }, 0);
    fc_s            = create_tensor(tn(LLM_TENSOR_FC,              "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
    output_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), { n_embd }, 0); // encoder hidden_norm (after fc)
    output_norm     = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,    "weight"), { n_embd }, 0); // decoder final norm

    {
        const int64_t n_taps = (int64_t) target_layer_ids.size();
        const int64_t n_feat = n_embd_inp / n_taps;
        const auto aux_norm_tn = tn(LLM_TENSOR_ENC_AUX_NORM, "weight");
        if (decoder_laguna) {
            aux_norm = create_tensor(aux_norm_tn, { n_feat, n_taps }, 0);
        } else if (hparams.dflash_fc_norm) {
            const std::string nm_s = aux_norm_tn.str();
            const char * nm = nm_s.c_str();
            const bool present = ml.files.empty() ? gguf_find_tensor(ml.metadata, nm) >= 0
                                                  : ml.get_tensor_meta(nm) != nullptr;
            if (present) {
                aux_norm = create_tensor(aux_norm_tn, { n_feat, n_taps }, 0);
            }
        }
    }

    if (hparams.dsv4_hc_mult > 0) {
        const int64_t q_lora_rank     = hparams.n_lora_q;
        const int64_t n_ff_exp        = hparams.n_ff_exp;
        const int64_t n_expert_shared = hparams.n_expert_shared;
        const int64_t n_embd_head     = hparams.n_embd_head_k();
        const int64_t o_groups        = hparams.dsv4_o_group_count;
        const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
        const int64_t hc_mult         = hparams.dsv4_hc_mult;
        const int64_t hc_dim          = hc_mult * n_embd;
        const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;

        hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN,    "weight"), {hc_dim, hc_mult}, 0);
        hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE,  "weight"), {hc_mult}, 0);
        hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);

        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
            layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
            layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
            layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
            layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
            layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
            layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
            layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
            layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

            layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
            layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
            layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
            layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
            layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
            layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
            layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);

            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd                    }, 0);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
        }
        return;
    }

    // optional drafter-owned token embedding; when absent the graph shares the target's via ctx_other
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), { n_embd, n_embd_head_k * n_head }, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), { n_embd, n_embd_v_gqa }, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);

        // optional per-head attention sinks (e.g. the Nemotron 3.5 DSpark / LiLiCorr drafters)
        layer.attn_sinks = create_tensor(tn(LLM_TENSOR_ATTN_SINKS, "weight", i), { n_head }, TENSOR_NOT_REQUIRED);

        if (decoder_laguna) {
            const auto gate_name = tn(LLM_TENSOR_ATTN_GATE, "weight", i);
            const ggml_tensor * gate_meta = ml.get_tensor_meta(gate_name.str().c_str());
            if (gate_meta != nullptr) {
                const int64_t n_gate_out = gate_meta->ne[1];
                if (n_gate_out != n_head && n_gate_out != n_embd_head_k * n_head) {
                    GGML_ABORT(
                            "DFlash: unexpected attention gate width %lld at layer %d "
                            "(expected %lld per-head or %lld per-element)",
                            (long long) n_gate_out, i,
                            (long long) n_head,
                            (long long) (n_embd_head_k * n_head));
                }
                layer.wqkv_gate = create_tensor(gate_name, { n_embd, n_gate_out }, 0);
            }
        }

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);

        if (conv_meta) {
            const int64_t kernel = hparams.dflash_conv_kernel_size;
            const int64_t groups = n_embd / hparams.dflash_conv_group_size;
            const int64_t projected = 2 * kernel * groups;
            layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
            layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
            layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
            layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_dflash::build_arch_graph(const llm_graph_params & params) const {
    switch (params.gtype) {
        case LLM_GRAPH_TYPE_ENCODER:
            if (hparams.inkling2_dspark) {
                GGML_ABORT("Inkling2 DSpark injects raw target features via llama_decode and has no encoder graph");
            }
            // deepseek41-dspark's projection is blk.0.dspark_main_proj / blk.0.dspark_main_norm
            // rather than fc / output_norm_enc, so it builds its own encoder graph -- but it IS an
            // encoder graph, because llama_context::encode is the only path whose batch allocator
            // is sized at n_embd_inp_enc().
            if (hparams.dspark_v41) {
                return std::make_unique<graph_dsv41>(*this, params);
            }
            return std::make_unique<graph<true>>(*this, params);
        case LLM_GRAPH_TYPE_DEFAULT:
        case LLM_GRAPH_TYPE_DECODER:
            if (hparams.inkling2_dspark) {
                return std::make_unique<graph_inkling2>(*this, params);
            }
            if (hparams.dsv4_hc_mult > 0) {
                if (hparams.dspark_v41) {
                    return std::make_unique<graph_dsv41>(*this, params);
                }
                return std::make_unique<graph_dsv4>(*this, params);
            }
            return std::make_unique<graph<false>>(*this, params);
        default:
            GGML_ABORT("invalid graph type");
    };
}

template <>
ggml_tensor * llama_model_dflash::graph<true>::build_inp_embd_enc() const {
    auto inp_target = std::make_unique<llm_graph_input_embd>(hparams.n_embd_inp_enc());

    inp_target->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp_enc(), n_tokens);
    ggml_set_input(inp_target->embd);

    ggml_tensor * cur = inp_target->embd;
    cb(cur, "inp_embd", -1);

    res->add_input(std::move(inp_target));

    return cur;
}

// DFlash Encoder: processes target model features through feature fusion layer
template <>
llama_model_dflash::graph<true>::graph(const llama_model & model, const llm_graph_params & params) :
        llm_graph_context(params), model(model) {
    const auto & model_df = static_cast<const llama_model_dflash &>(model);

    ggml_tensor * cur = build_inp_embd_enc();

    if (model_df.aux_norm != nullptr || hparams.dflash_fc_norm) {
        const int64_t n_aux = model_df.aux_norm != nullptr ? model_df.aux_norm->ne[1] : (int64_t) model_df.target_layer_ids.size();
        if (n_aux <= 0 || hparams.n_embd_inp_enc() % n_aux != 0) {
            throw std::runtime_error("DFlash aux_norm count must divide the encoder input width");
        }
        const int64_t n_feat = hparams.n_embd_inp_enc() / n_aux;
        if (model_df.aux_norm != nullptr && model_df.aux_norm->ne[0] != n_feat) {
            throw std::runtime_error("DFlash aux_norm width must equal target_hidden_size");
        }

        cur = ggml_reshape_3d(ctx0, cur, n_feat, n_aux, n_tokens);
        cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps);
        if (model_df.aux_norm != nullptr) {
            cur = ggml_mul(ctx0, cur, model_df.aux_norm);
        }
        cur = ggml_reshape_2d(ctx0, cur, n_feat * n_aux, n_tokens);
        cb(cur, "enc_aux_norm", -1);
    }

    cur = build_lora_mm(model.fc, cur, model.fc_s);
    cb(cur, "fc_out", -1);

    cur = build_norm(cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
    cb(cur, "enc_norm_out", -1);

    ggml_set_output(cur);
    res->t_h_nextn = cur;

    ggml_build_forward_expand(gf, cur);

    // Q8-SERVED-DEV-INJECT-1: keep the encoder output on the device for the KV-inject decode
    if (ggml_tensor * dst = cparams.dflash_dev_inject) {
        GGML_ASSERT(cur->ne[0] == dst->ne[0] && n_tokens <= dst->ne[1]);
        ggml_tensor * view = ggml_view_2d(ctx0, dst, dst->ne[0], n_tokens, dst->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, cur, view));
    }
}

// DSpark (DFlash + Markov & Confidence head): Markov bias on the draft logits, chained per block position
//
// Not static: the DeepSeek-V4.1 DSpark graph in dflash-dspark41.cpp reuses it verbatim, because
// model.py:1145-1155 is the same operator (bias from output_ids[:,i], confidence from the
// pre-norm collapsed hidden state).
void llama_model_dflash_build_dspark_markov_head(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * w2 = model.dspark_markov_w2;
    GGML_ASSERT(w1 && w2 && model.dspark_conf_proj && "DSpark markov/confidence weights not loaded");

    ggml_tensor * base = res->t_logits; // [n_vocab, n_tokens]
    const int64_t n_vocab = base->ne[0];
    const int64_t n_tok   = base->ne[1];

    // deepseek41-dspark writes the block size under `dspark.block_size`, which the loader has
    // already put in hparams; the older DFlash/DSpark GGUFs only have the raw KV string.
    int64_t block_size = (int64_t) g.hparams.dflash_block_size;
    if (block_size <= 0) {
        const auto it = model.gguf_kv.find("dflash.block_size");
        GGML_ASSERT(it != model.gguf_kv.end() && "DSpark draft requires a block size in GGUF metadata");
        block_size = std::stoi(it->second);
    }
    GGML_ASSERT(block_size > 0);

    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tok % n_blocks == 0 && "DSpark markov head requires equal-size blocks");
    // runtime tokens per block in this ubatch (anchor + drafted positions), bounded by training block_size
    const int64_t block_drafts = n_tok / n_blocks;
    if (block_drafts > block_size) {
        return;
    }

    // anchor (committed last) token of every block: token 0 of each block, i.e. a strided view
    const size_t base_stride = (size_t) block_drafts * base->nb[1];

    ggml_tensor * prev = llama_dflash_anchor_ids(ctx0, tokens, n_blocks, block_drafts);

    // confidence head input: predicts per-position acceptance
    ggml_tensor * conf_inp = res->t_embd; // [n_embd, n_tok]

    ggml_tensor * cat      = nullptr;
    ggml_tensor * cat_conf = nullptr;

    // TODO: the in-graph chain is greedy (argmax); sampling params affect only the final
    //       token pick, not the Markov conditioning path
    for (int64_t i = 0; i < block_drafts; ++i) {
        ggml_tensor * w1_prev = ggml_get_rows(ctx0, w1, prev);   // [R, n_blocks]
        ggml_tensor * bias    = ggml_mul_mat(ctx0, w2, w1_prev); // [n_vocab, n_blocks]

        // position i of every block: strided view [n_vocab, n_blocks]
        ggml_tensor * base_i = ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, i*base->nb[1]);
        ggml_tensor * col    = ggml_add(ctx0, base_i, bias);

        cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;

        // conf(i) = sigmoid(conf_proj . [conf_inp(i); markov_w1[prev(i)]] + b)  -- [1, n_blocks]
        ggml_tensor * conf_inp_i = ggml_view_2d(ctx0, conf_inp, conf_inp->ne[0], n_blocks,
                                                (size_t) block_drafts * conf_inp->nb[1], i*conf_inp->nb[1]);
        ggml_tensor * feat = ggml_concat(ctx0, ggml_cont(ctx0, conf_inp_i), w1_prev, 0);
        ggml_tensor * conf = ggml_mul_mat(ctx0, model.dspark_conf_proj, feat);
        if (model.dspark_conf_proj_b) {
            conf = ggml_add(ctx0, conf, model.dspark_conf_proj_b);
        }
        conf = ggml_sigmoid(ctx0, conf);

        cat_conf = cat_conf ? ggml_concat(ctx0, cat_conf, conf, 1) : conf;

        if (i + 1 < block_drafts) {
            prev = ggml_argmax(ctx0, col);
        }
    }

    // cat is position-major; restore ubatch block-major order
    ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, block_drafts);
    out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3)); // [n_vocab, block_drafts, n_blocks]
    out = ggml_reshape_2d(ctx0, out, n_vocab, n_tok);

    {
        ggml_tensor * conf = ggml_reshape_3d(ctx0, cat_conf, 1, n_blocks, block_drafts);
        conf = ggml_cont(ctx0, ggml_permute(ctx0, conf, 0, 2, 1, 3));
        conf = ggml_reshape_2d(ctx0, conf, 1, n_tok);

        // note: broadcast the [1, n_tok] confidences to n_embd-wide rows to be able to reuse `llama_get_embeddings_nextn`
        conf = ggml_repeat(ctx0, conf, res->t_embd);
        res->t_h_nextn = conf;
        ggml_build_forward_expand(g.gf, conf);
    }

    res->t_logits = out;
    ggml_build_forward_expand(g.gf, out);
}

static ggml_tensor * build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;

    // AK-C22-SMALLOP-FUSE-2 C2B (LLAMA_AK_DF2_CONV=1, default ON; =0 disables): the same arithmetic in ~2K + 3 launches instead of
    // ~8K - 1. All K tap weights in one cont + repeat + add ([hidden, K, n_tokens]), the causal shift as views of ONE
    // front-padded copy of the blocks (no per-tap fill + concat), no cont of an already-contiguous input, and no
    // repeat of the base row (broadcast add). Per tap the order of operations is unchanged -- weight = coeff + base,
    // term = weight * values, result = result + term -- so the output is bit-identical to the path below.
    static const bool ak_fast = [] {
        return ggml_c27r6_default_llama_ak_df2_conv(getenv("LLAMA_AK_DF2_CONV"));
    }();
    if (ak_fast) {
        static std::atomic<int> n_built{0};
        if (n_built.fetch_add(1) == 0) {
            LLAMA_LOG_INFO("%s: AK-C22-SMALLOP-FUSE-2 C2B dflash2 conv fast graph built (hidden %lld, K %lld, group %lld, "
                    "n_tokens %lld, n_blocks %lld)\n", __func__, (long long) hidden_size, (long long) kernel_size,
                    (long long) group_size, (long long) n_tokens, (long long) n_blocks);
        }
        if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
            hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
        }
        if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
            dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
        }
        // DFLASH2-DRAFT-FLOOR-FUSE: pin the producers of hidden/dynamic so the conv nodes are contiguous in the graph
        // (CONT, RESHAPE, REPEAT, VIEW, ADD, VIEW, RESHAPE, PAD, ...). Without this the side=1 hidden (attention / FFN
        // output) and its whole producer subgraph is first visited between the weight ADD and the PAD, which breaks
        // the GGML_CUDA_AK_DF2_CONV_FUSE matcher. Only the topological order changes; the arithmetic is identical.
        ggml_build_forward_expand(g.gf, hidden);
        ggml_build_forward_expand(g.gf, dynamic);
        ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
        ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
        ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, kernel_size, n_tokens,
                coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
        // w[gs, ng, K, nt] = repeat(coeff) + base[:, :, side]
        ggml_tensor * c4 = ggml_reshape_4d(ctx0, ggml_cont(ctx0, coeffs_side), 1, n_groups, kernel_size, n_tokens);
        ggml_tensor * w  = ggml_repeat_4d(ctx0, c4, group_size, n_groups, kernel_size, n_tokens);
        ggml_tensor * base_side = ggml_view_4d(ctx0, base, group_size, n_groups, kernel_size, 1,
                ggml_row_size(base->type, group_size), base->nb[1], base->nb[2], side * base->nb[2]);
        w = ggml_add(ctx0, w, base_side);
        // padded[hidden, block + K - 1, n_blocks]: K - 1 zero rows in front of every block
        ggml_tensor * padded = kernel_size > 1 ?
            ggml_pad_ext(ctx0, blocks, 0, 0, (int) kernel_size - 1, 0, 0, 0, 0, 0) : blocks;
        ggml_tensor * result = nullptr;
        for (int64_t tap = 0; tap < kernel_size; ++tap) {
            ggml_tensor * w_tap = ggml_view_3d(ctx0, w, hidden_size, block_size, n_blocks,
                    w->nb[3], w->nb[3] * block_size, tap * w->nb[2]);
            ggml_tensor * values = ggml_view_3d(ctx0, padded, hidden_size, block_size, n_blocks,
                    padded->nb[1], padded->nb[2], (kernel_size - 1 - tap) * padded->nb[1]);
            ggml_tensor * term = ggml_mul(ctx0, w_tap, values);
            result = result ? ggml_add(ctx0, result, term) : term;
        }
        return ggml_reshape_2d(ctx0, result, hidden_size, n_tokens);
    }

    hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * grouped = ggml_reshape_3d(ctx0, hidden, group_size, n_groups, n_tokens);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, kernel_size, n_tokens,
            coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < kernel_size; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * zeros = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, hidden->type, hidden_size, std::min(tap, block_size), n_blocks), 0.0f);
            if (tap < block_size) {
                ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                        blocks->nb[1], blocks->nb[2], 0);
                values = ggml_concat(ctx0, zeros, previous, 1);
            } else {
                values = zeros;
            }
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        ggml_tensor * coeff = ggml_view_2d(ctx0, coeffs_side, n_groups, n_tokens,
                coeffs_side->nb[2], tap * coeffs_side->nb[1]);
        coeff = ggml_cont(ctx0, coeff);
        coeff = ggml_reshape_3d(ctx0, coeff, 1, n_groups, n_tokens);
        coeff = ggml_reshape_2d(ctx0, ggml_repeat(ctx0, coeff, grouped), hidden_size, n_tokens);

        ggml_tensor * base_tap = ggml_view_1d(ctx0, base, hidden_size,
                tap * base->nb[1] + side * base->nb[2]);
        ggml_tensor * weight = ggml_add(ctx0, coeff, ggml_repeat(ctx0, base_tap, hidden));
        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// LiLiCorr lattice head (upstream #30506, verbatim graph): for each draft block, take the top-k candidates
// of every slot's logits, score slot-to-slot transitions with a small biased self-attention stack over
// [token, pass-hidden, rank-feature, slot/rank] node states conditioned on the anchor state, and pack
// [candidate ids | first-slot scores (top_k), transition scores (top_k x top_k)] per row into h_nextn
// (row 0 of each block is padding, row i is slot i-1), the same layout the DFlash2 selector emits.
static void build_lilicorr_scores(const llm_graph_context & g, const llama_model & model,
        ggml_tensor * tok_embd, ggml_tensor * anchors) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t hidden   = hparams.lilicorr_hidden_size;
    const int64_t top_k    = hparams.lilicorr_candidate_topk;
    const int64_t heads    = hparams.lilicorr_num_heads;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    GGML_ASSERT(anchors && tok_embd);

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = hparams.dflash_block_size;
    const int64_t row_used   = top_k + top_k * top_k;
    const int64_t slots  = block_size - 1;
    const int64_t nodes  = slots * top_k;
    const int64_t factor_dim = model.lilicorr_out_head->ne[1];
    GGML_ASSERT(tokens_per_block == block_size);

    ggml_tensor * candidates = ggml_top_k(ctx0, res->t_logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * candidate_logits = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    // Rank features and embeddings require candidates in descending logit order.
    ggml_tensor * order = ggml_argsort(ctx0, candidate_logits, GGML_SORT_ORDER_DESC);
    ggml_tensor * candidate_rows = ggml_reshape_3d(ctx0, candidates, 1, top_k, n_tokens);
    candidates = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, candidate_rows, order), top_k, n_tokens);
    ggml_tensor * prob_rows   = ggml_reshape_3d(ctx0, ggml_soft_max(ctx0, res->t_logits), 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * probs       = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, prob_rows, candidates), top_k, n_tokens);

    ggml_tensor * cand_run  = ggml_reshape_3d(ctx0, candidates, top_k, n_tokens / n_blocks, n_blocks);
    ggml_tensor * probs_run = ggml_reshape_3d(ctx0, probs,      top_k, n_tokens / n_blocks, n_blocks);
    cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_run, top_k, slots, n_blocks,
            cand_run->nb[1], cand_run->nb[2], cand_run->nb[1]));
    probs_run = ggml_cont(ctx0, ggml_view_3d(ctx0, probs_run, top_k, slots, n_blocks,
            probs_run->nb[1], probs_run->nb[2], probs_run->nb[1]));

    ggml_tensor * lp = ggml_log(ctx0, probs_run);
    ggml_tensor * lp_blk = ggml_reshape_3d(ctx0, lp, top_k, slots, n_blocks);
    ggml_tensor * top_lp = ggml_view_3d(ctx0, lp_blk, 1, slots, n_blocks,
            lp_blk->nb[1], lp_blk->nb[2], 0);
    ggml_tensor * relative = ggml_sub(ctx0, lp_blk, top_lp);
    ggml_tensor * feature = ggml_reshape_4d(ctx0, lp_blk, 1, top_k, slots, n_blocks);

    ggml_tensor * rank = ggml_arange(ctx0, 0, top_k, 1);
    rank = ggml_repeat(ctx0, ggml_reshape_3d(ctx0, rank, top_k, 1, 1), lp_blk);
    ggml_tensor * first = ggml_scale_bias(ctx0, ggml_step(ctx0, rank), -1.0f, 1.0f);

    for (ggml_tensor * item : { probs_run, relative,
            ggml_scale(ctx0, rank, top_k == 1 ? 0.0f : 1.0f / (top_k - 1)), first }) {
        feature = ggml_concat(ctx0, feature, ggml_reshape_4d(ctx0, item, 1, top_k, slots, n_blocks), 0);
    }
    feature = ggml_reshape_2d(ctx0, feature, 5, nodes * n_blocks);

    ggml_tensor * embeds = ggml_get_rows(ctx0, tok_embd, ggml_reshape_1d(ctx0, cand_run, nodes * n_blocks));
    ggml_tensor * token_states = n_embd == hidden ? embeds : ggml_add(ctx0, g.build_lora_mm(model.lilicorr_token_proj, embeds, model.lilicorr_token_proj_s), model.lilicorr_token_proj_b);

    ggml_tensor * pass_blk = ggml_reshape_3d(ctx0, res->t_embd, n_embd, block_size, n_blocks);
    ggml_tensor * passes = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, pass_blk, n_embd, slots, n_blocks,
                pass_blk->nb[1], pass_blk->nb[2], pass_blk->nb[1])),
            n_embd, slots * n_blocks);

    ggml_tensor * pass_states = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_pass_hidden_proj, passes, model.lilicorr_pass_hidden_proj_s), model.lilicorr_pass_hidden_proj_b);

    pass_states = ggml_reshape_4d(ctx0, pass_states, hidden, 1, slots, n_blocks);
    pass_states = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, pass_states, hidden, top_k, slots, n_blocks), hidden, nodes * n_blocks);

    ggml_tensor * feature_states = ggml_norm(ctx0, feature, 1.0e-5f);
    feature_states = ggml_add(ctx0, ggml_mul(ctx0, feature_states, model.lilicorr_feature_norm), model.lilicorr_feature_norm_b);
    feature_states = ggml_silu(ctx0, ggml_add(ctx0, g.build_lora_mm(model.lilicorr_feature_mlp_1, feature_states), model.lilicorr_feature_mlp_1_b));
    feature_states = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_feature_mlp_3, feature_states), model.lilicorr_feature_mlp_3_b);

    ggml_tensor * slot = ggml_reshape_4d(ctx0, model.lilicorr_slot_embedding, hidden, 1, slots, 1);
    ggml_tensor * rank_embd = ggml_reshape_4d(ctx0, model.lilicorr_rank_embedding, hidden, top_k, 1, 1);
    ggml_tensor * pos = ggml_add(ctx0, ggml_repeat_4d(ctx0, slot, hidden, top_k, slots, n_blocks), ggml_repeat_4d(ctx0, rank_embd, hidden, top_k, slots, n_blocks));
    pos = ggml_reshape_2d(ctx0, pos, hidden, nodes * n_blocks);

    ggml_tensor * x = ggml_add(ctx0, ggml_add(ctx0, token_states, pass_states), feature_states);
    x = ggml_add(ctx0, x, pos);
    ggml_tensor * anchor_blk = ggml_reshape_3d(ctx0, anchors, n_embd, block_size, n_blocks);
    ggml_tensor * anchor = ggml_reshape_2d(ctx0,
            ggml_cont(ctx0, ggml_view_3d(ctx0, anchor_blk, n_embd, 1, n_blocks,
                    anchor_blk->nb[1], anchor_blk->nb[2], 0)), n_embd, n_blocks);
    ggml_tensor * anchor_state = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_context_proj, anchor, model.lilicorr_context_proj_s), model.lilicorr_context_proj_b);

    const int64_t head_dim = hidden / heads;
    for (uint32_t layer = 0; layer < hparams.lilicorr_layers; ++layer) {
        const auto & weights = model.layers[layer];
        ggml_tensor * attn_input = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), weights.lilicorr_attn_norm);
        ggml_tensor * qkv = ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_attn_in_proj, attn_input), weights.lilicorr_attn_in_proj_b);
        qkv = ggml_reshape_3d(ctx0, qkv, 3 * hidden, nodes, n_blocks);
        ggml_tensor * q = ggml_cont(ctx0, ggml_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], 0));
        ggml_tensor * k = ggml_cont(ctx0, ggml_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], hidden * qkv->nb[0]));
        ggml_tensor * v = ggml_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], 2 * hidden * qkv->nb[0]);
        ggml_tensor * attn = ggml_soft_max_ext(ctx0, ggml_mul_mat(ctx0, k, q), model.lilicorr_attention_bias,
                1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);
        ggml_tensor * joined = ggml_out_prod(ctx0, v, ggml_transpose(ctx0, attn));
        joined = ggml_permute(ctx0, joined, 0, 2, 1, 3);
        ggml_tensor * attn_output = ggml_cont_2d(ctx0, joined, hidden, nodes * n_blocks);
        attn_output = ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_attn_out_proj, attn_output, weights.lilicorr_attn_out_proj_s), weights.lilicorr_attn_out_proj_b);
        x = ggml_add(ctx0, x, attn_output);
        ggml_tensor * mlp = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), weights.lilicorr_mlp_norm);
        mlp = ggml_silu(ctx0, ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_mlp_0, mlp, weights.lilicorr_mlp_0_s), weights.lilicorr_mlp_0_b));
        mlp = ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_mlp_2, mlp, weights.lilicorr_mlp_2_s), weights.lilicorr_mlp_2_b);
        x = ggml_add(ctx0, x, mlp);
    }

    x = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), model.lilicorr_output_norm);
    anchor_state = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchor_state, hparams.f_norm_rms_eps), model.lilicorr_anchor_norm);
    ggml_tensor * anchor_nodes = ggml_reshape_3d(ctx0, anchor_state, hidden, 1, n_blocks);
    anchor_nodes = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, anchor_nodes, hidden, nodes, n_blocks, 1), hidden, nodes * n_blocks);
    ggml_tensor * factor_in = ggml_concat(ctx0, x, anchor_nodes, 0);
    factor_in = ggml_concat(ctx0, factor_in, ggml_mul(ctx0, x, anchor_nodes), 0);
    ggml_tensor * factors = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_factor_input_proj, factor_in), model.lilicorr_factor_input_proj_b);
    factors = ggml_silu(ctx0, factors);

    ggml_tensor * out = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_out_head, factors), model.lilicorr_out_head_b);
    out = ggml_reshape_4d(ctx0, ggml_l2_norm(ctx0, out, hparams.lilicorr_vector_eps), factor_dim, top_k, slots, n_blocks);

    ggml_tensor * in = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_in_head, factors), model.lilicorr_in_head_b);
    in = ggml_reshape_4d(ctx0, ggml_l2_norm(ctx0, in, hparams.lilicorr_vector_eps), factor_dim, top_k, slots, n_blocks);

    ggml_tensor * anchor_out = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_anchor_out_head, anchor_state), model.lilicorr_anchor_out_head_b);
    anchor_out = ggml_l2_norm(ctx0, anchor_out, hparams.lilicorr_vector_eps);
    anchor_out = ggml_reshape_3d(ctx0, anchor_out, factor_dim, 1, n_blocks);

    ggml_tensor * first_in = ggml_cont(ctx0, ggml_view_4d(ctx0, in, factor_dim, top_k, 1, n_blocks,
            in->nb[1], in->nb[2], in->nb[3], 0));
    ggml_tensor * first_score = ggml_scale(ctx0,
            ggml_mul_mat(ctx0, first_in, ggml_reshape_4d(ctx0, anchor_out, factor_dim, 1, 1, n_blocks)),
            hparams.lilicorr_logit_scale);
    ggml_tensor * scores = ggml_pad(ctx0,
            ggml_reshape_3d(ctx0, first_score, top_k, 1, n_blocks), top_k * top_k - top_k, 0, 0, 0);
    if (slots > 1) {
        ggml_tensor * next = ggml_cont(ctx0, ggml_view_4d(ctx0, in, factor_dim, top_k, slots - 1, n_blocks,
                in->nb[1], in->nb[2], in->nb[3], in->nb[2]));
        ggml_tensor * previous = ggml_cont(ctx0, ggml_view_4d(ctx0, out, factor_dim, top_k, slots - 1, n_blocks,
                out->nb[1], out->nb[2], out->nb[3], 0));
        ggml_tensor * score = ggml_scale(ctx0, ggml_mul_mat(ctx0, next, previous), hparams.lilicorr_logit_scale);
        scores = ggml_concat(ctx0, scores,
                ggml_reshape_3d(ctx0, score, top_k * top_k, slots - 1, n_blocks), 1);
    }

    ggml_tensor * row = ggml_concat(ctx0, ggml_cast(ctx0, ggml_reshape_3d(ctx0, cand_run, top_k, slots, n_blocks),
            GGML_TYPE_F32), scores, 0);
    ggml_tensor * packed = ggml_pad_ext(ctx0, row, 0, n_embd - row_used, 1, 0, 0, 0, 0, 0);
    packed = ggml_reshape_2d(ctx0, packed, n_embd, n_tokens);
    g.cb(packed, "lilicorr_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

// DFlash decoder, dual-mode by batch type:
//   * embd batch  -> fused target features: project + inject K/V into the cache.
//   * token batch -> noise-block diffusion: attend over [committed, MASK...] to generate draft tokens
//   * token+embd  -> noise block as above; the embd rows are per-token state (LiLiCorr anchor), the
//                    champion's equivalent of upstream's llama_batch_ext embd_state

// DF2-LAT (speculative-decoding.md DF2-LAT): env-gated lattice dump, LLAMA_DF2_LAT_DUMP=<jsonl path>.
// When unset the graph is unchanged (zero overhead). When set, a CPU custom op passes the packed lattice through
// unchanged and appends one JSON line per drafted block: anchor id, per slot the 16 candidate ids, unary logits,
// full transition scores (unary + pair, [pred][succ] row-major) and the greedy prefix-first chosen ids (same
// rule as the host/device chain: depth 1 reads predecessor 0, argmax ties to the lowest index).
namespace {
struct df2_lat_params { int64_t top_k, block_size, tokens_per_block, n_embd; };

static const char * df2_lat_path() {
    static const char * path = [] {
        const char * p = std::getenv("LLAMA_DF2_LAT_DUMP");
        return (p && *p) ? p : nullptr;
    }();
    return path;
}

static int df2_lat_id(float value) {
    const double v = value;
    return std::isfinite(v) && v >= std::numeric_limits<int>::min() &&
           v <= std::numeric_limits<int>::max() ? static_cast<int>(v) : 0;
}

static void df2_lat_dump_op(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * c,
                            int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    const auto & P = *(const df2_lat_params *) userdata;
    std::memcpy(dst->data, a->data, ggml_nbytes(a));
    const float * lat    = (const float *) a->data;
    const float * unary  = (const float *) b->data;
    const float * anchor = (const float *) c->data;
    const int64_t n_blocks = c->ne[0];
    static std::mutex mtx;
    static std::atomic<int64_t> step{0};
    std::lock_guard<std::mutex> lock(mtx);
    static FILE * f = std::fopen(df2_lat_path(), "a");
    if (!f) {
        return;
    }
    const int64_t K = P.top_k;
    for (int64_t blk = 0; blk < n_blocks; ++blk) {
        std::string s;
        s.reserve(64 * 1024);
        char buf[128];
        snprintf(buf, sizeof(buf), "{\"step\":%lld,\"blk\":%lld,\"anchor\":%d,\"top_k\":%lld,\"slots\":[",
                 (long long) step.fetch_add(1), (long long) blk, df2_lat_id(anchor[blk]), (long long) K);
        s += buf;
        int32_t pred = 0;
        std::string chosen = "[";
        for (int64_t pos = 1; pos < P.block_size; ++pos) {
            const float * row = lat + (blk * P.block_size + pos) * P.n_embd;
            const float * un  = unary + (blk * P.tokens_per_block + pos) * K;
            s += pos > 1 ? ",{\"ids\":[" : "{\"ids\":[";
            for (int64_t k = 0; k < K; ++k) { snprintf(buf, sizeof(buf), k ? ",%d" : "%d", df2_lat_id(row[k])); s += buf; }
            s += "],\"unary\":[";
            for (int64_t k = 0; k < K; ++k) { snprintf(buf, sizeof(buf), k ? ",%.6g" : "%.6g", std::isfinite(un[k]) ? un[k] : 0.0f); s += buf; }
            s += "],\"scores\":[";
            for (int64_t k = 0; k < K * K; ++k) { snprintf(buf, sizeof(buf), k ? ",%.6g" : "%.6g", std::isfinite(row[K + k]) ? row[K + k] : 0.0f); s += buf; }
            s += "]}";
            const float * sc = row + K + pred * K;
            int32_t best = 0;
            for (int32_t k = 1; k < K; ++k) { if (sc[k] > sc[best]) { best = k; } }
            pred = best;
            snprintf(buf, sizeof(buf), pos > 1 ? ",%d" : "%d", df2_lat_id(row[best]));
            chosen += buf;
        }
        s += "],\"chosen\":" + chosen + "]}\n";
        std::fwrite(s.data(), 1, s.size(), f);
    }
    std::fflush(f);
}

static ggml_tensor * df2_lat_maybe_dump(ggml_context * ctx, ggml_tensor * packed, ggml_tensor * unary,
                                        ggml_tensor * anchor_ids, int64_t top_k, int64_t block_size,
                                        int64_t tokens_per_block, int64_t n_embd) {
    if (!df2_lat_path()) {
        return packed;
    }
    static std::mutex mtx;
    static std::map<std::array<int64_t, 4>, std::unique_ptr<df2_lat_params>> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto & slot = cache[{ top_k, block_size, tokens_per_block, n_embd }];
    if (!slot) {
        slot.reset(new df2_lat_params{ top_k, block_size, tokens_per_block, n_embd });
    }
    return ggml_map_custom3(ctx, packed, ggml_cont(ctx, unary), ggml_cast(ctx, anchor_ids, GGML_TYPE_F32),
                            df2_lat_dump_op, 1, slot.get());
}
} // namespace

template <>
llama_model_dflash::graph<false>::graph(const llama_model & model, const llm_graph_params & params) :
        llm_graph_context(params), model(model) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * inp_pos  = build_inp_pos();

    // optional iSWA: pick the matching attention input
    const bool use_iswa = hparams.swa_type != LLAMA_SWA_TYPE_NONE;

    llm_graph_input_attn_kv      * inp_attn      = nullptr;
    llm_graph_input_attn_kv_iswa * inp_attn_iswa = nullptr;
    if (use_iswa) {
        inp_attn_iswa = build_attn_inp_kv_iswa();
    } else {
        inp_attn = build_attn_inp_kv();
    }

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    // KV cache injection (embd-only batch; a token+embd batch is a draft block with state rows)
    if (ubatch.embd && !ubatch.token) {
        ggml_tensor * inp_g = nullptr;
        if (ggml_tensor * src = cparams.dflash_dev_inject) {
            // Q8-SERVED-DEV-INJECT-1 / Q8-SERVED-IDLE-1: read the encoder output straight from the persistent
            // device buffer at the active ubatch row offset; batch.embd only selects this graph (no H2D)
            const int64_t row_off = cparams.dflash_dev_inject_offset;
            GGML_ASSERT(src->ne[0] == n_embd && row_off >= 0 && row_off + n_tokens <= src->ne[1]);
            inp_g = ggml_view_2d(ctx0, src, n_embd, n_tokens, src->nb[1], (size_t) row_off * src->nb[1]);
        } else {
            auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

            inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_input(inp->embd);

            inp_g = inp->embd;
            res->add_input(std::move(inp));
        }
        cb(inp_g, "inp_g_embeddings", -1);

        const auto & model_df = static_cast<const llama_model_dflash &>(model);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * kv_inp = inp_g;
            if (model_df.decoder_laguna) {
                kv_inp = build_norm(inp_g, layer.attn_norm, NULL, LLM_NORM_RMS, il);
                cb(kv_inp, "kv_inp_normed", il);
            }

            ggml_tensor * Kcur = build_lora_mm(layer.wk, kv_inp, layer.wk_s);
            ggml_tensor * Vcur = build_lora_mm(layer.wv, kv_inp, layer.wv_s);

            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            Kcur = ggml_rope_ext(
                    ctx0, Kcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );
            cb(Kcur, "Kcur_injected", il);
            cb(Vcur, "Vcur_injected", il);

            if (use_iswa) {
                // route each layer's K/V to its sub-cache: SWA layers -> sliding cache, full -> dense
                const bool    is_swa = hparams.is_swa(il);
                const auto  * kv     = is_swa ? inp_attn_iswa->mctx->get_swa() : inp_attn_iswa->mctx->get_base();
                ggml_tensor * k_idxs = is_swa ? inp_attn_iswa->get_k_idxs_swa() : inp_attn_iswa->get_k_idxs();
                ggml_tensor * v_idxs = is_swa ? inp_attn_iswa->get_v_idxs_swa() : inp_attn_iswa->get_v_idxs();
                // rotate K/V into the cache's rotated space
                ggml_tensor * k_rot  = is_swa ? inp_attn_iswa->self_k_rot_swa : inp_attn_iswa->self_k_rot;
                ggml_tensor * v_rot  = is_swa ? inp_attn_iswa->self_v_rot_swa : inp_attn_iswa->self_v_rot;
                if (k_rot) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
                }
                if (v_rot) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
                }
                ggml_build_forward_expand(gf, kv->cpy_k(ctx0, Kcur, k_idxs, il));
                ggml_build_forward_expand(gf, kv->cpy_v(ctx0, Vcur, v_idxs, il));
            } else {
                // rotate K/V into the cache's rotated space
                if (inp_attn->self_k_rot) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot);
                }
                if (inp_attn->self_v_rot) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot);
                }
                ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
                ggml_build_forward_expand(gf, inp_attn->mctx->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));
            }
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    // tok_embd from the target model (shared via ctx_other)
    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);

        GGML_ASSERT(model_other->tok_embd != nullptr && "DFlash decoder requires the target model's token embeddings");
        tok_embd = model_other->tok_embd;
    }

    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens);
    res->t_inp_tokens = inp_tokens;

    if (ubatch.embd) {
        // token+embd draft block: the embd rows are per-token state for a draft head
        auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd);
        inp->tokens = inp_tokens;
        inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->h);
        // set_input() writes embd only for token-less batches; aliasing it to h keeps can_reuse() valid
        inp->embd = inp->h;
        inp_state = inp->h;
        res->add_input(std::move(inp));
    } else {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd);
        inp->tokens = inp_tokens;
        res->add_input(std::move(inp));
    }

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    if (hparams.f_embedding_scale != 0.0f) {
        inpL = ggml_scale(ctx0, inpL, hparams.f_embedding_scale);
    }
    cb(inpL, "inp_noise_embd", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * noise_norm = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(noise_norm, "noise_norm", il);

        ggml_tensor * attn_dynamic = nullptr;
        if (layer.dflash_attn_conv_proj) {
            attn_dynamic = build_lora_mm(layer.dflash_attn_conv_proj, noise_norm);
            noise_norm = build_dflash2_conv(*this, noise_norm, attn_dynamic, layer.dflash_attn_conv_base, 0);
            cb(noise_norm, "attn_conv_in", il);
        }

        ggml_tensor * Qcur = build_lora_mm(layer.wq, noise_norm, layer.wq_s);
        ggml_tensor * Kcur = build_lora_mm(layer.wk, noise_norm, layer.wk_s);
        ggml_tensor * Vcur = build_lora_mm(layer.wv, noise_norm, layer.wv_s);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
        Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);

        Qcur = ggml_rope_ext(
                ctx0, Qcur, inp_pos, nullptr,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow
                );
        Kcur = ggml_rope_ext(
                ctx0, Kcur, inp_pos, nullptr,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow
                );
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        const bool gated = layer.wqkv_gate != nullptr;
        ggml_tensor * wo   = gated ? NULL : layer.wo;
        ggml_tensor * wo_s = gated ? NULL : layer.wo_s;

        ggml_tensor * cur = use_iswa
            ? build_attn(inp_attn_iswa, wo, NULL, wo_s, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il)
            : build_attn(inp_attn,      wo, NULL, wo_s, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il);

        if (gated) {
            ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, noise_norm);
            gate = ggml_softplus(ctx0, gate);
            cb(gate, "attn_gate_softplus", il);

            const int64_t n_tok = cur->ne[1];
            if (layer.wqkv_gate->ne[1] == n_head) {
                cur  = ggml_reshape_3d(ctx0, cur,  n_embd_head, n_head, n_tok);
                gate = ggml_reshape_3d(ctx0, gate, 1,           n_head, n_tok);
                cur  = ggml_mul(ctx0, cur, gate);
                cur  = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tok);
            } else {
                cur = ggml_mul(ctx0, cur, gate);
            }
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(layer.wo, cur);
        }

        if (attn_dynamic) {
            cur = build_dflash2_conv(*this, cur, attn_dynamic, layer.dflash_attn_conv_base, 1);
            cb(cur, "attn_conv_out", il);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * ffn_dynamic = nullptr;
        if (layer.dflash_ffn_conv_proj) {
            ffn_dynamic = build_lora_mm(layer.dflash_ffn_conv_proj, cur);
            cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 0);
            cb(cur, "ffn_conv_in", il);
        }

        cur = build_ffn(cur,
                layer.ffn_up,   NULL, layer.ffn_up_s,
                layer.ffn_gate, NULL, layer.ffn_gate_s,
                layer.ffn_down, NULL, layer.ffn_down_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        if (ffn_dynamic) {
            cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 1);
            cb(cur, "ffn_conv_out", il);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    res->t_embd = cur;

    // lm_head from the target model (shared via ctx_other)
    auto * output   = model.output;
    auto * output_s = model.output_s;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->output != nullptr && "DFlash decoder requires the target model's output projection");
        output   = model_other->output;
        output_s = model_other->output_s;
    }

    // DF2-COMPACT-VOCAB-SUBHEAD-1 (default OFF): project onto K selected lm_head rows only, then scatter the K exact
    // compact logits into a full-V row pre-filled with -INF (no bias/offset arithmetic -> bit-exact compact logits).
    // Rows come from LLAMA_DFLASH_COMPACT_VOCAB_MAP=<file of K full-vocab ids> or LLAMA_DFLASH_COMPACT_VOCAB=K
    // (contiguous [0..K)). Rows are raw-byte-packed once per lm_head into a persistent tensor in the same buffer type.
    // Non-drafted ids are never proposed; target verification stays full-vocab/lossless.
    const llama_dflash_compact_vocab * cv = llama_dflash_compact_vocab_get(output);
    auto project = [&](ggml_tensor * rows) {
        if (cv == nullptr) {
            return build_lora_mm(output, rows, output_s);
        }
        ggml_tensor * c = build_lora_mm(cv->w, rows, output_s);              // [K, ...]
        const int64_t n = ggml_nelements(c) / cv->k;
        ggml_tensor * ct = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, c, cv->k, n))); // [n, K]
        ggml_tensor * full = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n, output->ne[1]), -INFINITY);
        full = ggml_set_rows(ctx0, full, ct, cv->ids);                       // [n, V]
        full = ggml_cont(ctx0, ggml_transpose(ctx0, full));                  // [V, n]
        return ggml_reshape_4d(ctx0, full, output->ne[1], c->ne[1], c->ne[2], c->ne[3]);
    };
    cur = project(cur);

    if (hparams.f_logit_scale != 0.0f) {
        cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);
    }
    if (hparams.f_final_logit_softcapping > 0.0f) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);

    // DSpark: bias the draft logits with the Markov head
    if (model.dspark_markov_w1) {
        llama_model_dflash_build_dspark_markov_head(*this, model, inp_tokens);
    }
}


template <bool is_enc>
void llama_model_dflash::graph<is_enc>::build_post_sampling() const {
    if constexpr (is_enc) {
        return;
    }

    // LiLiCorr: the lattice head reads the logits of a token+embd draft block (inp_state = anchor rows)
    if (model.lilicorr_pass_hidden_proj) {
        if (inp_state && res->t_logits) {
            ggml_tensor * tok_embd = model.tok_embd;
            if (tok_embd == nullptr) {
                GGML_ASSERT(cparams.ctx_other != nullptr);
                tok_embd = llama_get_model(cparams.ctx_other)->tok_embd;
            }
            build_lilicorr_scores(*this, model, tok_embd, inp_state);
        }
        return;
    }

    if (!model.dflash_selector_hidden || !res->t_logits) {
        return;
    }

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    ggml_tensor * tokens = res->get_inp_tokens();
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    ggml_tensor * candidates = ggml_top_k(ctx0, res->t_logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * unary = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);

    std::vector<ggml_tensor *> candidate_ids(block_size);
    std::vector<ggml_tensor *> unary_logits(block_size);
    for (int64_t pos = 1; pos < block_size; ++pos) {
        candidate_ids[pos] = ggml_cont_2d(ctx0,
                ggml_view_2d(ctx0, candidates, top_k, n_blocks,
                    tokens_per_block * candidates->nb[1], pos * candidates->nb[1]),
                top_k, n_blocks);
        unary_logits[pos] = ggml_cont_2d(ctx0,
                ggml_view_2d(ctx0, unary, top_k, n_blocks,
                    tokens_per_block * unary->nb[1], pos * unary->nb[1]),
                top_k, n_blocks);
    }

    ggml_tensor * hidden = build_lora_mm(model.dflash_selector_hidden, res->t_embd);

    ggml_tensor * anchor_ids = llama_dflash_anchor_ids(ctx0, tokens, n_blocks, tokens_per_block);

    // GGML_CUDA_AK_DF2_SELECTOR_FUSE=1 (default off): pin the lattice's external inputs (TOP_K, unary GET_ROWS,
    // selector_hidden matmul, anchor ids) so FILL .. last CONCAT is a contiguous node range the HIP backend can
    // replace with one launch. Only the topological order changes; the arithmetic is identical.
    static const bool ak_df2_sel_pin = [] {
        const char * v = getenv("GGML_CUDA_AK_DF2_SELECTOR_FUSE");
        return v != nullptr && atoi(v) != 0;
    }();
    if (ak_df2_sel_pin) {
        ggml_build_forward_expand(gf, candidates);
        ggml_build_forward_expand(gf, unary);
        ggml_build_forward_expand(gf, hidden);
        ggml_build_forward_expand(gf, anchor_ids);
    }

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    for (int64_t pos = 1; pos < block_size; ++pos) {
        ggml_tensor * ids = candidate_ids[pos];
        ggml_tensor * unary = unary_logits[pos];
        ggml_tensor * successor = ggml_get_rows(ctx0, model.dflash_selector_next,
                ggml_reshape_1d(ctx0, ids, top_k * n_blocks));
        successor = ggml_reshape_3d(ctx0, successor, rank, top_k, n_blocks);

        ggml_tensor * hidden_pos = ggml_cont(ctx0, ggml_view_2d(ctx0, hidden, rank, n_blocks,
                tokens_per_block * hidden->nb[1], pos * hidden->nb[1]));
        hidden_pos = ggml_reshape_3d(ctx0, hidden_pos, rank, 1, n_blocks);

        ggml_tensor * predecessor;
        if (pos == 1) {
            predecessor = ggml_get_rows(ctx0, model.dflash_selector_prev, anchor_ids);
            predecessor = ggml_reshape_3d(ctx0, predecessor, rank, 1, n_blocks);
        } else {
            predecessor = ggml_get_rows(ctx0, model.dflash_selector_prev,
                    ggml_reshape_1d(ctx0, candidate_ids[pos - 1], top_k * n_blocks));
            predecessor = ggml_reshape_3d(ctx0, predecessor, rank, top_k, n_blocks);
        }

        ggml_tensor * conditioned = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, hidden_pos, predecessor));
        ggml_tensor * scores = ggml_mul_mat(ctx0, successor, conditioned);
        if (pos == 1) {
            scores = ggml_repeat_4d(ctx0, scores, top_k, top_k, n_blocks, 1);
        }
        ggml_tensor * unary_3d = ggml_reshape_3d(ctx0, unary, top_k, 1, n_blocks);
        scores = ggml_add(ctx0, scores, ggml_repeat(ctx0, unary_3d, scores));

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, ids, GGML_TYPE_F32),
                ggml_reshape_2d(ctx0, scores, top_k * top_k, n_blocks), 0);
        row = ggml_pad(ctx0, row, n_embd - row->ne[0], 0, 0, 0);
        row = ggml_reshape_3d(ctx0, row, n_embd, 1, n_blocks);
        packed = ggml_concat(ctx0, packed, row, 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    packed = df2_lat_maybe_dump(ctx0, packed, unary, anchor_ids, top_k, block_size, tokens_per_block, n_embd);
    cb(packed, "dflash2_lattice", -1);

    // COLAB-DSPRUCE-CORRECTION-HEAD-PILOT-1 (LLAMA_DSPRUCE_HEAD=<gguf>, default OFF -> this block is skipped and the
    // graph is untouched). Picks = incumbent greedy chain; the serial head corrects the top-M shortlist per step.
    // Packed row (pos 1..L; row 0 zero): [cand_ids(K) | sel_scores(K) | ext_ids(E) | ext_unary(E) | delta(M) | pad],
    // E = M+K+1, sel_scores = incumbent selector scores of candidate_ids[pos] given the chosen predecessor.
    if (llama_dspruce_is_active() && block_size > 1) {
        ggml_tensor * tok_embd = model.tok_embd;
        if (tok_embd == nullptr) {
            GGML_ASSERT(cparams.ctx_other != nullptr);
            tok_embd = llama_get_model(cparams.ctx_other)->tok_embd;
        }
        ggml_backend_buffer_t wbuf = model.dflash_selector_next->buffer;
        const llama_dspruce_head * head = llama_dspruce_head_get(
                wbuf ? ggml_backend_buffer_get_type(wbuf) : ggml_backend_cpu_buffer_type(), n_embd);
        GGML_ASSERT(head && tok_embd && tok_embd->ne[0] == n_embd);
        const int64_t L = block_size - 1, M = head->M, E = M + top_k + 1;
        GGML_ASSERT(4 * top_k + 3 * M + 2 <= n_embd);

        ggml_tensor * picks = llama_dflash2_dev_select(ctx0, packed, top_k, block_size, n_blocks); // F32 [L, n_blocks]
        ggml_tensor * ext_cands = ggml_top_k(ctx0, res->t_logits, E);
        ggml_tensor * ext_unary = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, logits_rows, ext_cands), E, n_tokens);

        std::vector<ggml_tensor *> pred_ids(L), feats(L), pred_embs(L);
        for (int64_t j = 0; j < L; ++j) {
            if (j == 0) {
                pred_ids[j] = anchor_ids;
            } else {
                ggml_tensor * pk = ggml_cont(ctx0, ggml_view_2d(ctx0, picks, 1, n_blocks, L * picks->nb[0], (j - 1) * picks->nb[0]));
                pred_ids[j] = ggml_reshape_1d(ctx0, ggml_cast(ctx0, pk, GGML_TYPE_I32), n_blocks);
            }
            feats[j] = ggml_cont(ctx0, ggml_view_2d(ctx0, res->t_embd, n_embd, n_blocks,
                    tokens_per_block * res->t_embd->nb[1], (j + 1) * res->t_embd->nb[1]));
            pred_embs[j] = ggml_get_rows(ctx0, tok_embd, pred_ids[j]); // [H, n_blocks]
        }
        std::vector<ggml_tensor *> deltas = llama_dspruce_build_deltas(ctx0, *head, feats, pred_embs);

        ggml_tensor * dpacked = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);
        for (int64_t pos = 1; pos < block_size; ++pos) {
            const int64_t j = pos - 1;
            ggml_tensor * successor = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, model.dflash_selector_next,
                    ggml_reshape_1d(ctx0, candidate_ids[pos], top_k * n_blocks)), rank, top_k, n_blocks);
            ggml_tensor * hidden_pos = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, hidden, rank, n_blocks,
                    tokens_per_block * hidden->nb[1], pos * hidden->nb[1])), rank, 1, n_blocks);
            ggml_tensor * pred_cb = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids[j]),
                    rank, 1, n_blocks);
            ggml_tensor * sel = ggml_reshape_2d(ctx0, ggml_add(ctx0,
                    ggml_mul_mat(ctx0, successor, ggml_mul(ctx0, pred_cb, hidden_pos)),
                    ggml_reshape_3d(ctx0, unary_logits[pos], top_k, 1, n_blocks)), top_k, n_blocks);
            ggml_tensor * eid = ggml_cont(ctx0, ggml_view_2d(ctx0, ext_cands, E, n_blocks,
                    tokens_per_block * ext_cands->nb[1], pos * ext_cands->nb[1]));
            ggml_tensor * eun = ggml_cont(ctx0, ggml_view_2d(ctx0, ext_unary, E, n_blocks,
                    tokens_per_block * ext_unary->nb[1], pos * ext_unary->nb[1]));
            ggml_tensor * row = ggml_concat(ctx0, ggml_cast(ctx0, candidate_ids[pos], GGML_TYPE_F32), sel, 0);
            row = ggml_concat(ctx0, row, ggml_cast(ctx0, eid, GGML_TYPE_F32), 0);
            row = ggml_concat(ctx0, row, eun, 0);
            row = ggml_concat(ctx0, row, deltas[j], 0);
            row = ggml_pad(ctx0, row, n_embd - row->ne[0], 0, 0, 0);
            dpacked = ggml_concat(ctx0, dpacked, ggml_reshape_3d(ctx0, row, n_embd, 1, n_blocks), 1);
        }
        dpacked = ggml_reshape_2d(ctx0, dpacked, n_embd, block_size * n_blocks);
        cb(dpacked, "dspruce_lattice", -1);
        res->t_h_nextn = dpacked;
        ggml_build_forward_expand(gf, dpacked);
        return;
    }

    // Q8-SERVED-DEV-SELECT-1 / Q8-SERVED-IDLE-1 (LLAMA_DFLASH_DEV_SELECT, default auto=ON when selector is on GPU):
    // run the greedy selector argmax chain on the device as a graph tail and emit only the drafted ids, so the host
    // reads (block_size-1) floats per block instead of the whole lattice. Same rule as the host chain in
    // common/speculative.cpp: depth 1 reads predecessor 0, each depth takes argmax over scores[pred][*] with ties to
    // the LOWEST index (ggml_argmax's DTREE-A rule, matching std::max_element), and the drafted id is
    // candidate_ids[argmax]. Ids are exact in F32 (< 2^24). Controlled per-context via cparams.dflash_dev_select.
    if (cparams.dflash_dev_select && block_size > 1) {
        static std::atomic<bool> logged_dev_select{false};
        if (!logged_dev_select.exchange(true, std::memory_order_relaxed)) {
            LLAMA_LOG_INFO("dflash2_dev_select: Q8-SERVED-IDLE-1 device selector chain active (selector_on_gpu=%d, n_blocks=%lld, block_size=%lld)\n",
                    (int) llama_model_dflash_selector_on_gpu(&model), (long long) n_blocks, (long long) block_size);
        }
        ggml_tensor * chain = llama_dflash2_dev_select(ctx0, packed, top_k, block_size, n_blocks);
        cb(chain, "dflash2_dev_select", -1);
        res->t_h_nextn = chain;
        ggml_build_forward_expand(gf, chain);
        return;
    }

    res->t_h_nextn = packed;
    ggml_build_forward_expand(gf, packed);
}

// DSV4 DSpark decoder, dual-mode by batch type (see the DFlash decoder above):
//   * embd batch  -> project main_x through each stage's wkv and inject K into the ring cache
//   * token batch -> noise block through 3 full DSV4 stages (hc + MLA + MoE), markov + confidence heads
llama_model_dflash::graph_dsv4::graph_dsv4(const llama_model & model, const llm_graph_params & params) :
    llama_model_deepseek4::graph(params) {
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // KV cache injection: fused target features from the encoder
    if (ubatch.embd) {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->embd);

        ggml_tensor * inp_g = inp->embd;
        cb(inp_g, "inp_g_embeddings", -1);

        res->add_input(std::move(inp));

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            // main-track KV: kv_norm(wkv(main_x)) with rope on the trailing dims, same
            // rope parameters as the uncompressed layers in build_attention_impl
            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);

            ggml_tensor * kv_nope = ggml_view_3d(ctx0, kv, n_embd_head_nope, 1, n_tokens,
                    ggml_row_size(kv->type, n_embd_head),
                    ggml_row_size(kv->type, n_embd_head),
                    0);
            ggml_tensor * kv_pe = ggml_view_3d(ctx0, kv, n_embd_head_rope, 1, n_tokens,
                    ggml_row_size(kv->type, n_embd_head),
                    ggml_row_size(kv->type, n_embd_head),
                    ggml_row_size(kv->type, n_embd_head_nope));
            kv_pe = ggml_rope_ext(ctx0, kv_pe, inp_pos, nullptr, n_embd_head_rope, rope_type, 0,
                    freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            kv = ggml_concat(ctx0, kv_nope, kv_pe, 0);
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    // tok_embd from the target model (shared via ctx_other)
    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);

        GGML_ASSERT(model_other->tok_embd != nullptr && "DSpark decoder requires the target model's token embeddings");
        tok_embd = model_other->tok_embd;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    const int64_t hc = hparams.dsv4_hc_mult;
    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        ggml_tensor * post = nullptr;
        ggml_tensor * comb = nullptr;

        ggml_tensor * cur = build_hc_pre(inpL,
                layer.hc_attn_fn,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                &post, &comb, il);
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(model, inp_attn, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        cur = build_hc_pre(inpL,
                layer.hc_ffn_fn,
                layer.hc_ffn_scale,
                layer.hc_ffn_base,
                &post, &comb, il);
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    // confidence head input: the reference scores the pre-norm collapsed hidden state
    res->t_embd = cur;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    // lm_head from the target model (shared via ctx_other)
    auto * output = model.output;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->output != nullptr && "DSpark decoder requires the target model's output projection");
        output = model_other->output;
    }

    cur = build_lora_mm(output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);

    if (model.dspark_markov_w1) {
        llama_model_dflash_build_dspark_markov_head(*this, model, inp_tokens);
    }
}
