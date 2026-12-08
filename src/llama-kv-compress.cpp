#include "llama-kv-compress.h"
#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-impl.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

// ---------------------------------------------------------------------------
// RoPE helpers (inverse + averaged forward)
// ---------------------------------------------------------------------------

static void rope_inverse(float * out, const float * x, int d_head, float theta_base, int pos) {
    const int half = d_head / 2;
    for (int i = 0; i < half; i++) {
        float freq = 1.0f / powf(theta_base, (float)(2 * i) / (float)d_head);
        float angle = (float)pos * freq;
        float cos_a = cosf(angle);
        float sin_a = sinf(angle);
        out[i]        =  x[i] * cos_a + x[i + half] * sin_a;
        out[i + half] = -x[i] * sin_a + x[i + half] * cos_a;
    }
}

static void rope_avg_cos_sin(float * avg_cos, float * avg_sin, int d_head,
                             float theta_base, int pos_start, int n_future) {
    const int half = d_head / 2;
    for (int i = 0; i < half; i++) {
        float sum_cos = 0.0f, sum_sin = 0.0f;
        float freq = 1.0f / powf(theta_base, (float)(2 * i) / (float)d_head);
        for (int p = pos_start; p < pos_start + n_future; p++) {
            float angle = (float)p * freq;
            sum_cos += cosf(angle);
            sum_sin += sinf(angle);
        }
        avg_cos[i] = sum_cos / (float)n_future;
        avg_sin[i] = sum_sin / (float)n_future;
    }
}

static void rope_apply_avg(float * out, const float * x,
                           const float * avg_cos, const float * avg_sin, int d_head) {
    const int half = d_head / 2;
    for (int i = 0; i < half; i++) {
        out[i]        = x[i] * avg_cos[i] - x[i + half] * avg_sin[i];
        out[i + half] = x[i] * avg_sin[i] + x[i + half] * avg_cos[i];
    }
}

// ---------------------------------------------------------------------------
// KV data extraction (any quantized type → f32)
// ---------------------------------------------------------------------------

static void extract_layer_kv_f32(
        llama_kv_cache * kvc,
        int il, int n_kv, int n_kv_heads, int d_head,
        std::vector<float> & k_out,
        std::vector<float> & v_out,
        const int64_t * rows = nullptr,   // cell index of each entry (default: identity)
        uint32_t stream = 0) {

    const int total = n_kv * n_kv_heads * d_head;
    k_out.resize(total);
    v_out.resize(total);

    ggml_tensor * k_tensor = kvc->get_k_layer_raw(il);
    ggml_tensor * v_tensor = kvc->get_v_layer_raw(il);

    const size_t row_size = n_kv_heads * d_head;
    const size_t row_bytes_k = ggml_row_size(k_tensor->type, row_size);
    const size_t row_bytes_v = ggml_row_size(v_tensor->type, row_size);

    std::vector<uint8_t> row_buf(std::max(row_bytes_k, row_bytes_v));

    for (int p = 0; p < n_kv; p++) {
        // K
        ggml_backend_tensor_get(k_tensor, row_buf.data(),
            (rows ? stream * k_tensor->nb[2] + rows[p] * row_bytes_k : p * row_bytes_k), row_bytes_k);
        if (k_tensor->type == GGML_TYPE_F32) {
            memcpy(k_out.data() + p * row_size, row_buf.data(), row_size * sizeof(float));
        } else if (k_tensor->type == GGML_TYPE_F16) {
            const ggml_fp16_t * src = (const ggml_fp16_t *)row_buf.data();
            for (size_t i = 0; i < row_size; i++) {
                k_out[p * row_size + i] = ggml_fp16_to_fp32(src[i]);
            }
        } else {
            ggml_get_type_traits(k_tensor->type)->to_float(
                row_buf.data(), k_out.data() + p * row_size, row_size);
        }

        // V
        ggml_backend_tensor_get(v_tensor, row_buf.data(),
            (rows ? stream * v_tensor->nb[2] + rows[p] * row_bytes_v : p * row_bytes_v), row_bytes_v);
        if (v_tensor->type == GGML_TYPE_F32) {
            memcpy(v_out.data() + p * row_size, row_buf.data(), row_size * sizeof(float));
        } else if (v_tensor->type == GGML_TYPE_F16) {
            const ggml_fp16_t * src = (const ggml_fp16_t *)row_buf.data();
            for (size_t i = 0; i < row_size; i++) {
                v_out[p * row_size + i] = ggml_fp16_to_fp32(src[i]);
            }
        } else {
            ggml_get_type_traits(v_tensor->type)->to_float(
                row_buf.data(), v_out.data() + p * row_size, row_size);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-layer Expected Attention scoring
// ---------------------------------------------------------------------------

static std::vector<float> score_layer(
        const float * k_data, const float * v_data, const int * positions,
        int n_kv, int n_kv_heads, int d_head, float theta_base,
        int n_q_heads, const llama_kv_compress_params & cfg) {

    const int n_active = n_kv - cfg.n_sink;
    if (n_active <= 0) return std::vector<float>(n_kv, 1.0f);

    const int stride_pos  = n_kv_heads * d_head;
    const int stride_head = d_head;

    // Step 1: Reverse-RoPE K → pre-RoPE K, accumulate mean per head
    std::vector<float> mu(n_kv_heads * d_head, 0.0f);
    std::vector<float> k_prerope(n_active * stride_pos);

    for (int p = cfg.n_sink; p < n_kv; p++) {
        int idx = p - cfg.n_sink;
        for (int h = 0; h < n_kv_heads; h++) {
            const float * k_pos = k_data + p * stride_pos + h * stride_head;
            float * k_out = k_prerope.data() + idx * stride_pos + h * stride_head;
            rope_inverse(k_out, k_pos, d_head, theta_base, positions[p]);
            for (int d = 0; d < d_head; d++) {
                mu[h * d_head + d] += k_out[d];
            }
        }
    }
    for (auto & v : mu) v /= (float)n_active;

    // Step 2: Apply averaged forward RoPE to mean
    std::vector<float> avg_cos(d_head / 2), avg_sin(d_head / 2);
    rope_avg_cos_sin(avg_cos.data(), avg_sin.data(), d_head, theta_base, n_kv, cfg.n_future);

    std::vector<float> mu_rotated(n_kv_heads * d_head);
    for (int h = 0; h < n_kv_heads; h++) {
        rope_apply_avg(mu_rotated.data() + h * d_head, mu.data() + h * d_head,
                       avg_cos.data(), avg_sin.data(), d_head);
    }

    // Step 2b: Covariance (optional)
    std::vector<float> cov;
    if (cfg.use_covariance) {
        cov.resize(n_kv_heads * d_head * d_head, 0.0f);
        for (int p = cfg.n_sink; p < n_kv; p++) {
            int idx = p - cfg.n_sink;
            for (int h = 0; h < n_kv_heads; h++) {
                const float * k_pre = k_prerope.data() + idx * stride_pos + h * stride_head;
                const float * mu_h = mu.data() + h * d_head;
                float * cov_h = cov.data() + h * d_head * d_head;
                for (int i = 0; i < d_head; i++) {
                    float di = k_pre[i] - mu_h[i];
                    for (int j = i; j < d_head; j++) {
                        float dj = k_pre[j] - mu_h[j];
                        float v = di * dj;
                        cov_h[i * d_head + j] += v;
                        if (i != j) cov_h[j * d_head + i] += v;
                    }
                }
            }
        }
        for (auto & v : cov) v /= (float)n_active;
    }

    // Step 3: Score each KV position
    const float scale = 1.0f / sqrtf((float)d_head);
    const int n_groups = n_q_heads / n_kv_heads;

    std::vector<float> scores(n_kv, 0.0f);

    for (int p = cfg.n_sink; p < n_kv; p++) {
        float score = 0.0f;
        for (int h = 0; h < n_kv_heads; h++) {
            const float * k_pos = k_data + p * stride_pos + h * stride_head;
            const float * mu_h = mu_rotated.data() + h * d_head;

            float dot = 0.0f;
            for (int d = 0; d < d_head; d++) dot += k_pos[d] * mu_h[d];

            float cov_term = 0.0f;
            if (cfg.use_covariance) {
                const float * cov_h = cov.data() + h * d_head * d_head;
                for (int i = 0; i < d_head; i++) {
                    float ki = k_pos[i];
                    cov_term += ki * ki * cov_h[i * d_head + i];
                    for (int j = i + 1; j < d_head; j++) {
                        cov_term += 2.0f * ki * k_pos[j] * cov_h[i * d_head + j];
                    }
                }
            }

            score += (dot * scale + 0.5f * cov_term / (float)d_head) * (float)n_groups;
        }

        // V-norm weighting
        float v_norm = 0.0f;
        for (int h = 0; h < n_kv_heads; h++) {
            const float * v_pos = v_data + p * stride_pos + h * stride_head;
            for (int d = 0; d < d_head; d++) v_norm += v_pos[d] * v_pos[d];
        }
        scores[p] = score * sqrtf(v_norm + 1e-8f);
    }

    // Protect sink tokens
    float max_score = *std::max_element(scores.begin() + cfg.n_sink, scores.end());
    for (int p = 0; p < cfg.n_sink && p < n_kv; p++) {
        scores[p] = max_score + 1.0f;
    }

    return scores;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

static llama_kv_cache * get_kv_cache(llama_context * ctx) {
    llama_memory_t mem = llama_get_memory(ctx);
    auto * kvc = dynamic_cast<llama_kv_cache *>(mem);
    if (!kvc) {
        auto * hybrid = dynamic_cast<llama_memory_hybrid *>(mem);
        if (hybrid) kvc = hybrid->get_mem_attn();
    }
    if (kvc && kvc->get_head_major()) {
        // extract_layer_kv_f32 reads one [n_embd_gqa] row per cell; the head-major layout has none
        LLAMA_LOG_WARN("%s: KV compression is not supported with LLAMA_KV_HEAD_MAJOR=1\n", __func__);
        return nullptr;
    }
    return kvc;
}

static float get_theta_base(const llama_model * model) {
    char buf[64] = {};
    const char * keys[] = {
        "qwen3.rope.freq_base", "qwen35moe.rope.freq_base",
        "qwen2.rope.freq_base", "llama.rope.freq_base",
        "phi3.rope.freq_base", "gemma.rope.freq_base",
        nullptr
    };
    for (const char ** k = keys; *k; k++) {
        if (llama_model_meta_val_str(model, *k, buf, sizeof(buf)) > 0) {
            return strtof(buf, nullptr);
        }
    }
    return 1000000.0f;  // fallback
}

std::vector<float> llama_kv_compress_score(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_compress_params & params) {

    llama_memory_t mem = llama_get_memory(ctx);
    llama_kv_cache * kvc = get_kv_cache(ctx);
    if (!kvc) return {};

    const llama_model * model = llama_get_model(ctx);
    const int n_layers   = llama_model_n_layer(model);
    const int n_kv_heads = llama_model_n_head_kv(model);
    const int n_q_heads  = llama_model_n_head(model);
    const int d_head     = llama_model_n_embd(model) / n_q_heads;
    const float theta    = get_theta_base(model);

    llama_pos pos_max = llama_memory_seq_pos_max(mem, seq_id);
    if (pos_max < 0) return {};
    const int n_kv = pos_max + 1;

    std::vector<int> positions(n_kv);
    std::iota(positions.begin(), positions.end(), 0);

    // Find attention layers
    std::vector<int> attn_layers;
    for (int il = 0; il < n_layers; il++) {
        if (kvc->has_layer(il)) attn_layers.push_back(il);
    }
    if (attn_layers.empty()) return {};

    // Multi-layer aggregated scoring with optional layer weights
    // If layer_weights is provided, each layer's scores are multiplied by its weight.
    // If empty, uniform weighting (each layer contributes equally).
    const bool has_weights = !params.layer_weights.empty();
    float weight_sum = 0.0f;

    std::vector<float> scores(n_kv, 0.0f);

    for (size_t li = 0; li < attn_layers.size(); li++) {
        int il = attn_layers[li];
        float w = has_weights ? params.layer_weights[std::min(li, params.layer_weights.size() - 1)] : 1.0f;
        weight_sum += w;

        std::vector<float> k_data, v_data;
        extract_layer_kv_f32(kvc, il, n_kv, n_kv_heads, d_head, k_data, v_data);

        auto layer_scores = score_layer(
            k_data.data(), v_data.data(), positions.data(),
            n_kv, n_kv_heads, d_head, theta, n_q_heads, params);

        for (int p = 0; p < n_kv; p++) scores[p] += layer_scores[p] * w;
    }

    if (weight_sum > 0.0f) {
        for (auto & s : scores) s /= weight_sum;
    }

    return scores;
}

int llama_kv_compress_evict(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_compress_params & params) {

    if (params.compact_positions) {
        return llama_kv_compress_evict_compact(ctx, seq_id, params, 1, nullptr);
    }

    auto scores = llama_kv_compress_score(ctx, seq_id, params);
    if (scores.empty()) return -1;

    llama_memory_t mem = llama_get_memory(ctx);
    const int n_kv = (int)scores.size();

    // Find eviction threshold
    std::vector<float> sorted(scores.begin() + params.n_sink, scores.end());
    std::sort(sorted.begin(), sorted.end());
    int n_evict_target = (int)(sorted.size() * params.compression_ratio);
    if (n_evict_target <= 0) return 0;
    float threshold = sorted[std::min(n_evict_target, (int)sorted.size() - 1)];

    // Mark positions for eviction
    std::vector<bool> evict(n_kv, false);
    for (int p = params.n_sink; p < n_kv; p++) {
        if (scores[p] < threshold) {
            evict[p] = true;
        }
    }

    // Bulk eviction: merge consecutive positions into ranges to minimize seq_rm calls.
    // At 50% eviction on 32K context, this reduces ~16K calls to ~8K (alternating keep/evict)
    // and far fewer when eviction is spatially clustered (common — low-importance tokens
    // are often contiguous filler/padding regions).
    int evicted = 0;
    int range_start = -1;

    for (int p = 0; p <= n_kv; p++) {
        bool should_evict = (p < n_kv) && evict[p];
        if (should_evict && range_start < 0) {
            range_start = p;
        } else if (!should_evict && range_start >= 0) {
            // Evict range [range_start, p)
            llama_memory_seq_rm(mem, seq_id, range_start, p);
            evicted += (p - range_start);
            range_start = -1;
        }
    }

    return evicted;
}

const char * llama_kv_compress_compact_unsupported(llama_context * ctx) {
    llama_memory_t mem = llama_get_memory(ctx);
    const llama_model * model = llama_get_model(ctx);

    if (llama_model_is_hybrid(model) || llama_model_is_recurrent(model)) {
        return "recurrent/hybrid memory cannot shift interior positions";
    }
    auto * kvc = dynamic_cast<llama_kv_cache *>(mem);
    if (!kvc || !llama_memory_can_shift(mem)) {
        return "this memory type does not support position shifting";
    }
    if (kvc->get_head_major()) {
        return "not supported with LLAMA_KV_HEAD_MAJOR=1";
    }
    if (ctx->get_cparams().dca_chunk_size > 0) {
        return "not supported with Dual Chunk Attention";
    }
    if (ggml_is_quantized(kvc->type_k())) {
        return "not supported with a quantized K cache";
    }
    return nullptr;
}

int llama_kv_compress_evict_compact(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_compress_params & params,
        int             n_recent,
        std::vector<llama_pos> * kept_positions) {

    if (llama_kv_compress_compact_unsupported(ctx)) {
        return -1;
    }

    // apply any pending K-shift, so that the K data matches the cell positions
    ctx->memory_update(false);
    llama_synchronize(ctx);

    llama_memory_t mem = llama_get_memory(ctx);
    llama_kv_cache * kvc = get_kv_cache(ctx);

    const llama_pos n_pos = llama_memory_seq_pos_max(mem, seq_id) + 1;
    if (n_pos <= 0) {
        return -1;
    }

    // after an eviction the cell index no longer equals the position: map them explicitly
    const auto & cells = kvc->get_cells(seq_id);
    std::vector<int64_t> pos_to_cell(n_pos, -1);
    for (uint32_t i = 0; i < cells.size(); i++) {
        if (!cells.seq_has(i, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(i);
        if (p < 0 || p >= n_pos || pos_to_cell[p] >= 0) {
            return -1;
        }
        // a cell shared with another sequence cannot be re-positioned for this one only
        for (int s = 0; s < LLAMA_MAX_SEQ; s++) {
            if (s != seq_id && kvc->get_seq_stream(s) == kvc->get_seq_stream(seq_id) && cells.seq_has(i, s)) {
                return -1;
            }
        }
        pos_to_cell[p] = i;
    }

    std::vector<llama_pos> positions;
    std::vector<int64_t>   rows;
    for (llama_pos p = 0; p < n_pos; p++) {
        if (pos_to_cell[p] >= 0) {
            positions.push_back(p);
            rows.push_back(pos_to_cell[p]);
        }
    }
    const int n = (int) positions.size();

    const llama_model * model = llama_get_model(ctx);
    const int n_kv_heads = llama_model_n_head_kv(model);
    const int n_q_heads  = llama_model_n_head(model);
    const int d_head     = llama_model_n_embd(model) / n_q_heads;
    const float theta    = get_theta_base(model);

    llama_kv_compress_params score_params = params;
    score_params.n_sink = std::min(std::max(params.n_sink, 0), n);

    std::vector<float> scores(n, 0.0f);
    float weight_sum = 0.0f;
    size_t li = 0;

    for (int il = 0; il < llama_model_n_layer(model); il++) {
        if (!kvc->has_layer(il)) {
            continue;
        }
        const float w = params.layer_weights.empty() ? 1.0f : params.layer_weights[std::min(li, params.layer_weights.size() - 1)];
        li++;
        weight_sum += w;

        std::vector<float> k_data, v_data;
        extract_layer_kv_f32(kvc, il, n, n_kv_heads, d_head, k_data, v_data, rows.data(), kvc->get_seq_stream(seq_id));

        const auto layer_scores = score_layer(k_data.data(), v_data.data(), positions.data(),
                n, n_kv_heads, d_head, theta, n_q_heads, score_params);

        for (int p = 0; p < n; p++) {
            scores[p] += layer_scores[p] * w;
        }
    }
    if (li == 0) {
        return -1;
    }
    if (weight_sum > 0.0f) {
        for (auto & v : scores) {
            v /= weight_sum;
        }
    }

    const auto kept = llama_kv_compress_plan(positions, scores, params.compression_ratio, params.n_sink, n_recent);

    llama_kv_compress_apply(n_pos, kept,
            [&](llama_pos p0, llama_pos p1)              { llama_memory_seq_rm (mem, seq_id, p0, p1); },
            [&](llama_pos p0, llama_pos p1, llama_pos d) { llama_memory_seq_add(mem, seq_id, p0, p1, d); });

    // re-rope the shifted K entries now
    ctx->memory_update(false);
    llama_synchronize(ctx);

    if (kept_positions) {
        *kept_positions = kept;
    }
    return n - (int) kept.size();
}
