#include "llama-kv-compress.h"
#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-impl.h"
#include "llama-kv-compress-gatesight.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// RoPE helpers (inverse + averaged forward)
// ---------------------------------------------------------------------------

// d_rot <= d_head: only the first d_rot dims rotate (partial rotary, e.g. qwen35: 64 of 256); the rest pass through
void llama_kv_compress_rope_inverse(float * out, const float * x, int d_head, int d_rot, float theta_base, int pos) {
    const int half = d_rot / 2;
    for (int i = d_rot; i < d_head; i++) out[i] = x[i];
    for (int i = 0; i < half; i++) {
        float freq = 1.0f / powf(theta_base, (float)(2 * i) / (float)d_rot);
        float angle = (float)pos * freq;
        float cos_a = cosf(angle);
        float sin_a = sinf(angle);
        out[i]        =  x[i] * cos_a + x[i + half] * sin_a;
        out[i + half] = -x[i] * sin_a + x[i + half] * cos_a;
    }
}

void llama_kv_compress_rope_forward(float * out, const float * x, int d_head, int d_rot, float theta_base, int pos) {
    const int half = d_rot / 2;
    for (int i = d_rot; i < d_head; i++) out[i] = x[i];
    for (int i = 0; i < half; i++) {
        float freq = 1.0f / powf(theta_base, (float)(2 * i) / (float)d_rot);
        float angle = (float)pos * freq;
        float cos_a = cosf(angle);
        float sin_a = sinf(angle);
        const float x0 = x[i], x1 = x[i + half];
        out[i]        = x0 * cos_a - x1 * sin_a;
        out[i + half] = x0 * sin_a + x1 * cos_a;
    }
}

static void rope_avg_cos_sin(float * avg_cos, float * avg_sin, int d_rot,
                             float theta_base, int pos_start, int n_future) {
    const int half = d_rot / 2;
    for (int i = 0; i < half; i++) {
        float sum_cos = 0.0f, sum_sin = 0.0f;
        float freq = 1.0f / powf(theta_base, (float)(2 * i) / (float)d_rot);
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
                           const float * avg_cos, const float * avg_sin, int d_head, int d_rot) {
    const int half = d_rot / 2;
    for (int i = d_rot; i < d_head; i++) out[i] = x[i];
    for (int i = 0; i < half; i++) {
        out[i]        = x[i] * avg_cos[i] - x[i + half] * avg_sin[i];
        out[i + half] = x[i] * avg_sin[i] + x[i + half] * avg_cos[i];
    }
}

// per-layer geometry from hparams: hybrid models (qwen35) have a head dim that is NOT n_embd / n_head and rotate only n_rot dims
struct kvc_geom { int n_kv_heads, n_q_heads, d_head, d_rot; };
static bool kvc_layer_geom(const llama_model * model, int il, kvc_geom & g) {
    const llama_hparams & hp = model->hparams;
    g.n_kv_heads = (int) hp.n_head_kv(il);
    g.n_q_heads  = (int) hp.n_head(il);
    g.d_head     = (int) hp.n_embd_head_k(il);
    g.d_rot      = std::min(g.d_head, (int) hp.n_rot(il)) & ~1;
    return g.n_kv_heads > 0 && g.n_q_heads > 0 && g.d_head > 0 && g.d_rot > 0 && (int) hp.n_embd_head_v(il) == g.d_head;
}
static float kvc_theta(const llama_model * model);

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

    if (n_kv <= 0) {
        return;
    }

    int64_t min_row = rows ? rows[0] : 0;
    int64_t max_row = rows ? rows[0] : (int64_t) (n_kv - 1);
    if (rows) {
        for (int p = 1; p < n_kv; p++) {
            if (rows[p] < min_row) min_row = rows[p];
            if (rows[p] > max_row) max_row = rows[p];
        }
    }
    const size_t span_rows = (size_t) (max_row - min_row + 1);
    const size_t base_k = rows ? (size_t) stream * k_tensor->nb[2] : 0;
    const size_t base_v = rows ? (size_t) stream * v_tensor->nb[2] : 0;

    std::vector<uint8_t> k_raw(span_rows * row_bytes_k);
    std::vector<uint8_t> v_raw(span_rows * row_bytes_v);
    ggml_backend_tensor_get(k_tensor, k_raw.data(), base_k + (size_t) min_row * row_bytes_k, span_rows * row_bytes_k);
    ggml_backend_tensor_get(v_tensor, v_raw.data(), base_v + (size_t) min_row * row_bytes_v, span_rows * row_bytes_v);

    for (int p = 0; p < n_kv; p++) {
        const size_t rel = (size_t) ((rows ? rows[p] : (int64_t) p) - min_row);
        const uint8_t * kr = k_raw.data() + rel * row_bytes_k;
        const uint8_t * vr = v_raw.data() + rel * row_bytes_v;

        // K
        if (k_tensor->type == GGML_TYPE_F32) {
            memcpy(k_out.data() + p * row_size, kr, row_size * sizeof(float));
        } else if (k_tensor->type == GGML_TYPE_F16) {
            const ggml_fp16_t * src = (const ggml_fp16_t *) kr;
            for (size_t i = 0; i < row_size; i++) {
                k_out[p * row_size + i] = ggml_fp16_to_fp32(src[i]);
            }
        } else {
            ggml_get_type_traits(k_tensor->type)->to_float(
                kr, k_out.data() + p * row_size, row_size);
        }

        // V
        if (v_tensor->type == GGML_TYPE_F32) {
            memcpy(v_out.data() + p * row_size, vr, row_size * sizeof(float));
        } else if (v_tensor->type == GGML_TYPE_F16) {
            const ggml_fp16_t * src = (const ggml_fp16_t *) vr;
            for (size_t i = 0; i < row_size; i++) {
                v_out[p * row_size + i] = ggml_fp16_to_fp32(src[i]);
            }
        } else {
            ggml_get_type_traits(v_tensor->type)->to_float(
                vr, v_out.data() + p * row_size, row_size);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-layer Expected Attention scoring
// ---------------------------------------------------------------------------

static std::vector<float> score_layer(
        const float * k_data, const float * v_data, const int * positions,
        int n_kv, int n_kv_heads, int d_head, int d_rot, float theta_base,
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
            llama_kv_compress_rope_inverse(k_out, k_pos, d_head, d_rot, theta_base, positions[p]);
            for (int d = 0; d < d_head; d++) {
                mu[h * d_head + d] += k_out[d];
            }
        }
    }
    for (auto & v : mu) v /= (float)n_active;

    // Step 2: Apply averaged forward RoPE to mean
    std::vector<float> avg_cos(d_rot / 2), avg_sin(d_rot / 2);
    rope_avg_cos_sin(avg_cos.data(), avg_sin.data(), d_rot, theta_base, n_kv, cfg.n_future);

    std::vector<float> mu_rotated(n_kv_heads * d_head);
    for (int h = 0; h < n_kv_heads; h++) {
        rope_apply_avg(mu_rotated.data() + h * d_head, mu.data() + h * d_head,
                       avg_cos.data(), avg_sin.data(), d_head, d_rot);
    }

    // Step 2b: Covariance (optional)
    std::vector<float> cov;
    if (cfg.use_covariance) {
        cov.resize(n_kv_heads * d_head * d_head, 0.0f);
        std::vector<float> diff(d_head);
        for (int p = cfg.n_sink; p < n_kv; p++) {
            int idx = p - cfg.n_sink;
            for (int h = 0; h < n_kv_heads; h++) {
                const float * k_pre = k_prerope.data() + idx * stride_pos + h * stride_head;
                const float * mu_h = mu.data() + h * d_head;
                float * cov_h = cov.data() + h * d_head * d_head;
                for (int d = 0; d < d_head; d++) diff[d] = k_pre[d] - mu_h[d];
                for (int i = 0; i < d_head; i++) {
                    const float di = diff[i];
                    float * row = cov_h + i * d_head;
                    for (int j = i; j < d_head; j++) {
                        row[j] += di * diff[j];
                    }
                }
            }
        }
        const float inv_n = 1.0f / (float) n_active;
        for (int h = 0; h < n_kv_heads; h++) {
            float * cov_h = cov.data() + h * d_head * d_head;
            for (int i = 0; i < d_head; i++) {
                cov_h[i * d_head + i] *= inv_n;
                for (int j = i + 1; j < d_head; j++) {
                    const float v = cov_h[i * d_head + j] * inv_n;
                    cov_h[i * d_head + j] = v;
                    cov_h[j * d_head + i] = v;
                }
            }
        }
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
                    const float ki = k_pos[i];
                    const float * row = cov_h + i * d_head;
                    cov_term += ki * ki * row[i];
                    float acc = 0.0f;
                    for (int j = i + 1; j < d_head; j++) {
                        acc += k_pos[j] * row[j];
                    }
                    cov_term += 2.0f * ki * acc;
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

static float kvc_theta(const llama_model * model) {
    // the model's own training base (the GGUF key list above only knows a few arch names; qwen35 fell back to 1e6)
    return model->hparams.rope_freq_base_train > 0.0f ? model->hparams.rope_freq_base_train : get_theta_base(model);
}

std::vector<float> llama_kv_compress_score(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_compress_params & params) {

    llama_memory_t mem = llama_get_memory(ctx);

    if (!params.external_scores.empty()) {
        // injected scores bypass EA: fail closed unless there is exactly one finite score per position
        const llama_pos pmax = llama_memory_seq_pos_max(mem, seq_id);
        if (pmax < 0 || (size_t) (pmax + 1) != params.external_scores.size()) return {};
        for (const float s : params.external_scores) {
            if (!std::isfinite(s)) return {};
        }
        return params.external_scores;
    }

    llama_kv_cache * kvc = get_kv_cache(ctx);
    if (!kvc) return {};

    const llama_model * model = llama_get_model(ctx);
    const int n_layers   = llama_model_n_layer(model);
    const float theta    = kvc_theta(model);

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

    // KVC-GDN-SCORER-REPLAY-1 opt-in dump (only when EA_DUMP_DIR is set; scoring itself is unchanged)
    const char * ea_dump_dir = getenv("EA_DUMP_DIR");
    const bool want_dump = (ea_dump_dir && *ea_dump_dir);
    std::vector<float> dump_ea, dump_kn;
    std::vector<int> dump_ids;
    int dump_nkv = 0;

    struct layer_job {
        int il;
        float w;
        kvc_geom g;
        std::vector<float> k_data, v_data;
        std::vector<float> layer_scores;
        std::vector<float> layer_kn;
    };
    std::vector<layer_job> jobs;
    jobs.reserve(attn_layers.size());
    for (size_t li = 0; li < attn_layers.size(); li++) {
        int il = attn_layers[li];
        float w = has_weights ? params.layer_weights[std::min(li, params.layer_weights.size() - 1)] : 1.0f;
        kvc_geom g;
        if (!kvc_layer_geom(model, il, g)) continue;
        weight_sum += w;
        layer_job job;
        job.il = il;
        job.w = w;
        job.g = g;
        extract_layer_kv_f32(kvc, il, n_kv, g.n_kv_heads, g.d_head, job.k_data, job.v_data);
        jobs.push_back(std::move(job));
    }

    std::vector<std::thread> workers;
    workers.reserve(jobs.size());
    for (auto & job : jobs) {
        workers.emplace_back([&, want_dump]() {
            job.layer_scores = score_layer(
                job.k_data.data(), job.v_data.data(), positions.data(),
                n_kv, job.g.n_kv_heads, job.g.d_head, job.g.d_rot, theta, job.g.n_q_heads, params);
            if (want_dump) {
                job.layer_kn.resize((size_t) n_kv * job.g.n_kv_heads);
                for (int p = 0; p < n_kv; p++) {
                    for (int h = 0; h < job.g.n_kv_heads; h++) {
                        const float * kr = job.k_data.data() + ((size_t) p * job.g.n_kv_heads + h) * job.g.d_head;
                        double acc = 0.0;
                        for (int d = 0; d < job.g.d_head; d++) acc += (double) kr[d] * kr[d];
                        job.layer_kn[(size_t) p * job.g.n_kv_heads + h] = (float) std::sqrt(acc);
                    }
                }
            }
            job.k_data.clear(); job.k_data.shrink_to_fit();
            job.v_data.clear(); job.v_data.shrink_to_fit();
        });
    }
    for (auto & th : workers) th.join();

    for (auto & job : jobs) {
        for (int p = 0; p < n_kv; p++) scores[p] += job.layer_scores[p] * job.w;
        if (want_dump) {
            dump_ids.push_back(job.il);
            dump_nkv = job.g.n_kv_heads;
            dump_ea.insert(dump_ea.end(), job.layer_scores.begin(), job.layer_scores.begin() + n_kv);
            dump_kn.insert(dump_kn.end(), job.layer_kn.begin(), job.layer_kn.end());
        }
    }

    if (weight_sum > 0.0f) {
        for (auto & s : scores) s /= weight_sum;
    }

    if (ea_dump_dir && *ea_dump_dir && !dump_ids.empty()) {
        const std::string d = ea_dump_dir;
        std::ofstream(d + "/ea_per_layer.bin", std::ios::binary).write((const char *) dump_ea.data(), (std::streamsize) (dump_ea.size() * sizeof(float)));
        std::ofstream(d + "/knorm_per_layer.bin", std::ios::binary).write((const char *) dump_kn.data(), (std::streamsize) (dump_kn.size() * sizeof(float)));
        std::ofstream fm(d + "/meta.json");
        fm << "{\"n_attn_layers\": " << dump_ids.size() << ", \"attn_layer_ids\": [";
        for (size_t i = 0; i < dump_ids.size(); i++) fm << (i ? ", " : "") << dump_ids[i];
        fm << "], \"n_tok\": " << n_kv << ", \"n_kv_head\": " << dump_nkv << ", \"dtype\": \"float32\"}\n";
    }

    return scores;
}

// Selection mirrors the L4 heuristic of 81c9ad1ec: first N + last M + evenly strided middle.
static std::vector<bool> select_uniform_l4(int n, float keep_ratio, int keep_first, int keep_last) {
    std::vector<bool> keep(n, false);
    int n_keep = 0;
    for (int i = 0; i < std::min(keep_first, n); i++) { keep[i] = true; n_keep++; }
    for (int i = std::max(keep_first, n - keep_last); i < n; i++) { keep[i] = true; n_keep++; }

    const int target       = std::max(n_keep, (int) (n * keep_ratio));
    const int middle_start = std::min(keep_first, n);
    const int middle_end   = std::max(middle_start, n - keep_last);
    if (middle_end > middle_start && target > n_keep) {
        const int step = std::max(1, (middle_end - middle_start) / (target - n_keep));
        for (int i = middle_start; i < middle_end && n_keep < target; i += step) {
            keep[i] = true;
            n_keep++;
        }
    }
    return keep;
}

int llama_kv_compress_uniform_l4(
        llama_context * ctx,
        llama_seq_id    seq_id,
        float           keep_ratio,
        int             keep_first,
        int             keep_last,
        float           beta,
        int           * n_beta_set) {
    if (n_beta_set) *n_beta_set = 0;
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem || keep_ratio <= 0.0f || keep_ratio > 1.0f) return -1;

    const llama_pos pos_max = llama_memory_seq_pos_max(mem, seq_id);
    if (pos_max < 0) return -1;
    const int n = (int) pos_max + 1;

    const std::vector<bool> keep = select_uniform_l4(n, keep_ratio, keep_first, keep_last);

    int evicted = 0;
    int range_start = -1;
    for (int p = 0; p <= n; p++) {
        const bool should_evict = (p < n) && !keep[p];
        if (should_evict && range_start < 0) {
            range_start = p;
        } else if (!should_evict && range_start >= 0) {
            if (llama_memory_seq_rm(mem, seq_id, range_start, p)) {
                evicted += p - range_start;
            }
            range_start = -1;
        }
    }

    for (int p = 0; p < n; p++) {
        if (keep[p] && llama_memory_set_beta(mem, seq_id, p, beta) && n_beta_set) {
            (*n_beta_set)++;
        }
    }
    return evicted;
}

int llama_kv_compress_evict(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_compress_params & params) {

    if (params.compact_positions) {
        return llama_kv_compress_evict_compact(ctx, seq_id, params, 1, nullptr);
    }

    if (!params.keep_positions.empty()) {
        // explicit keep list (optionally with external scores, which are only length-checked): gapped eviction of the complement
        llama_memory_t mem = llama_get_memory(ctx);
        const llama_pos pmax = llama_memory_seq_pos_max(mem, seq_id);
        if (pmax < 0) return -1;
        if (!params.external_scores.empty() && (size_t) (pmax + 1) != params.external_scores.size()) return -1;
        std::vector<llama_pos> positions(pmax + 1);
        std::iota(positions.begin(), positions.end(), 0);
        std::vector<llama_pos> kept;
        std::string err;
        if (!llama_kv_compress_plan_from_keep_list(positions, params.external_scores, params.keep_positions,
                params.compression_ratio, params.n_sink, 0, kept, err)) {
            LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
            return -1;
        }
        llama_pos next = 0;
        for (const llama_pos p : kept) {
            if (p > next) llama_memory_seq_rm(mem, seq_id, next, p);
            next = p + 1;
        }
        if (next < pmax + 1) llama_memory_seq_rm(mem, seq_id, next, pmax + 1);
        return (int) positions.size() - (int) kept.size();
    }

    auto scores = llama_kv_compress_score(ctx, seq_id, params);
    if (scores.empty()) return -1;

    llama_memory_t mem = llama_get_memory(ctx);
    const int n_kv = (int)scores.size();

    if (!params.external_scores.empty()) {
        // injected scores: exact bottom-k by (score, position), identical to the compact planner; sinks protected
        std::vector<llama_pos> positions(n_kv);
        std::iota(positions.begin(), positions.end(), 0);
        std::vector<llama_pos> kept;
        std::string err;
        if (!llama_kv_compress_plan_from_keep_list(positions, scores, {}, params.compression_ratio, params.n_sink, 0, kept, err)) {
            LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
            return -1;
        }
        llama_pos next = 0;
        for (const llama_pos p : kept) {
            if (p > next) llama_memory_seq_rm(mem, seq_id, next, p);
            next = p + 1;
        }
        if (next < n_kv) llama_memory_seq_rm(mem, seq_id, next, n_kv);
        return n_kv - (int) kept.size();
    }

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
    const float theta = kvc_theta(model);

    std::vector<llama_pos> kept;

    if (!params.external_scores.empty() || !params.keep_positions.empty()) {
        // injected scores / explicit keep list: no EA scoring, fail closed before touching the cache
        std::vector<float> ext;
        if (!params.external_scores.empty()) {
            if ((size_t) n_pos != params.external_scores.size()) {
                return -1;
            }
            for (const llama_pos p : positions) {
                ext.push_back(params.external_scores[p]);
            }
        }
        std::string err;
        if (!llama_kv_compress_plan_from_keep_list(positions, ext, params.keep_positions,
                params.compression_ratio, params.n_sink, n_recent, kept, err)) {
            LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
            return -1;
        }
    } else {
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
        kvc_geom g;
        if (!kvc_layer_geom(model, il, g)) {
            continue;
        }
        li++;
        weight_sum += w;

        std::vector<float> k_data, v_data;
        extract_layer_kv_f32(kvc, il, n, g.n_kv_heads, g.d_head, k_data, v_data, rows.data(), kvc->get_seq_stream(seq_id));

        const auto layer_scores = score_layer(k_data.data(), v_data.data(), positions.data(),
                n, g.n_kv_heads, g.d_head, g.d_rot, theta, g.n_q_heads, score_params);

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

    kept = llama_kv_compress_plan(positions, scores, params.compression_ratio, params.n_sink, n_recent);
    }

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

// ---------------------------------------------------------------------------
// PHOTON/Lux post-prefill KV pooling
// ---------------------------------------------------------------------------

std::vector<double> llama_kv_photon_lexical(const std::vector<std::string> & pieces) {
    std::map<std::string, int> count;
    for (const auto & p : pieces) {
        count[p]++;
    }

    const auto is_up  = [](char c) { return c >= 'A' && c <= 'Z'; };
    const auto is_low = [](char c) { return c >= 'a' && c <= 'z'; };
    const auto is_dig = [](char c) { return c >= '0' && c <= '9'; };

    std::vector<double> out;
    out.reserve(pieces.size());

    for (const auto & piece : pieces) {
        const char * ws = " \t\n\r\f\v";
        const size_t b = piece.find_first_not_of(ws);
        const std::string w = b == std::string::npos ? "" : piece.substr(b, piece.find_last_not_of(ws) - b + 1);

        bool digit = false, under = false, camel = false, upper = false, lower = false, word = false;
        int n_chars = 0;
        for (size_t i = 0; i < w.size(); ++i) {
            const char c = w[i];
            const bool high = (unsigned char) c >= 0x80;
            digit |= is_dig(c);
            under |= c == '_';
            camel |= i > 0 && is_low(w[i - 1]) && is_up(c);
            upper |= is_up(c);
            lower |= is_low(c);
            word  |= is_up(c) || is_low(c) || is_dig(c) || c == '_' || high;
            n_chars += ((unsigned char) c & 0xC0) != 0x80;
        }

        double s = 0.0;
        if (digit) {
            s = 3.0;
        } else if (under || camel || (upper && !lower && n_chars > 2)) {
            s = 2.0;
        }
        if (word) {
            s += 1.0/count[piece];
        }
        out.push_back(s);
    }
    return out;
}

float llama_kv_photon_beta(int cluster_size, const llama_kv_photon_params & params) {
    if (params.rung == LLAMA_KV_PHOTON_C0) {
        return 0.0f;
    }
    const float beta = logf((float) cluster_size);
    return params.rung == LLAMA_KV_PHOTON_C2 && cluster_size > 1 ? beta + params.c2_const_bias : beta;
}

bool llama_kv_photon_make_plan(
        const std::vector<llama_pos> & positions,
        const std::vector<double>    & score,
        const std::vector<bool>      & pinned,
        const llama_kv_photon_params & params,
        llama_kv_photon_plan         & plan,
        std::string                  & err) {
    plan = {};

    const int n = (int) positions.size();
    if (params.chunk_size < 1 || params.sink < 0 || params.local < 1 || !std::isfinite(params.c2_const_bias) ||
        !(params.landmark_frac >= 0.0f && params.landmark_frac <= 1.0f)) {
        err = "bad chunk_size, sink, local, landmark_frac or c2_const_bias";
        return false;
    }
    if ((int) score.size() != n || (!pinned.empty() && (int) pinned.size() != n)) {
        err = "score/pinned length does not match the positions";
        return false;
    }
    const int64_t i1 = (int64_t) n - params.local; // middle = [sink, i1)
    if (i1 <= params.sink) {
        err = "context of " + std::to_string(n) + " cells has no middle for sink=" + std::to_string(params.sink) +
              " local=" + std::to_string(params.local);
        return false;
    }

    // every position of a protected span has to be in the cache, else it cannot be preserved
    std::vector<bool> prot(n, false);
    for (const auto & [p0, p1] : params.protected_spans) {
        if (p0 < 0 || p1 <= p0 || p1 > positions.back() + 1) {
            err = "protected span [" + std::to_string(p0) + ", " + std::to_string(p1) + ") is empty or out of range";
            return false;
        }
        const int a = (int) (std::lower_bound(positions.begin(), positions.end(), p0) - positions.begin());
        const int b = (int) (std::lower_bound(positions.begin(), positions.end(), p1) - positions.begin());
        if (b - a != p1 - p0) {
            err = "protected span [" + std::to_string(p0) + ", " + std::to_string(p1) + ") is not fully cached";
            return false;
        }
        std::fill(prot.begin() + a, prot.begin() + b, true);
    }
    plan.n_protected = (int) std::count(prot.begin(), prot.end(), true);

    std::vector<int> cand;
    for (int i = params.sink; i < (int) i1; ++i) {
        if (!prot[i] && (pinned.empty() || !pinned[i])) {
            cand.push_back(i);
        }
    }

    // nearbyint: round half to even, as Python's round()
    std::vector<int> order = cand;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
    order.resize(std::min(order.size(), (size_t) std::nearbyint((double) params.landmark_frac*(double) cand.size())));
    plan.n_landmarks = (int) order.size();

    std::vector<bool> pool(n, false);
    for (int i : cand)  { pool[i] = true;  }
    for (int i : order) { pool[i] = false; }

    // a pooled cell never spans two windows, nor two sides of a protected row
    const llama_pos start = positions[params.sink];
    llama_pos win_prev    = -1;
    bool      open        = false;
    for (int i = 0; i < n; ++i) {
        if (prot[i]) {
            open = false;
        }
        if (!pool[i]) {
            plan.exact.push_back(i);
            continue;
        }
        const llama_pos win = (positions[i] - start)/params.chunk_size;
        if (!open || win != win_prev) {
            plan.chunks.emplace_back();
            plan.starts.push_back(start + win*params.chunk_size);
        }
        plan.chunks.back().push_back(i);
        win_prev = win;
        open     = true;
    }
    return true;
}

void llama_kv_photon_mean(const float * rows, size_t n_embd, const std::vector<int> & members, float * out) {
    if (members.size() == 1) {
        memcpy(out, rows + members[0]*n_embd, n_embd*sizeof(float));
        return;
    }
    std::fill(out, out + n_embd, 0.0f);
    for (const int r : members) {
        const float * x = rows + r*n_embd;
        for (size_t d = 0; d < n_embd; ++d) {
            out[d] += x[d];
        }
    }
    const float scale = 1.0f/members.size();
    for (size_t d = 0; d < n_embd; ++d) {
        out[d] *= scale;
    }
}

bool llama_kv_photon_residual::init(const llama_kv_photon_tensors & t, int il, char kv, int head_dim_, int chunk_size_, std::string & err) {
    head_dim   = head_dim_;
    chunk_size = chunk_size_;

    const std::string prefix     = std::to_string(il) + "_" + kv + "_";
    const std::string blk_prefix = "blk." + std::to_string(il) + ".kv_compressor." + kv + "_";
    auto find_part = [&](const char * part) {
        auto it = t.find(blk_prefix + part + ".weight");
        if (it == t.end()) {
            it = t.find(prefix + part);
        }
        return it;
    };

    const auto d = find_part("down");
    const auto s = find_part("slot");
    const auto u = find_part("up");
    if (d == t.end() || s == t.end() || u == t.end()) {
        err = "compressor: missing tensor " + prefix + "{down,slot,up}";
        return false;
    }
    const int64_t r = d->second.shape.empty() ? 0 : d->second.shape[0];
    if (r < 1 || r > head_dim ||
        d->second.shape != std::vector<int64_t> { r, head_dim } ||
        s->second.shape != std::vector<int64_t> { chunk_size, r } ||
        u->second.shape != std::vector<int64_t> { head_dim, r }) {
        err = "compressor: bad shape of " + prefix + "{down,slot,up} for head_dim=" + std::to_string(head_dim) +
              " chunk_size=" + std::to_string(chunk_size);
        return false;
    }
    for (const auto * x : { &d->second, &s->second, &u->second }) {
        for (const float v : x->data) {
            if (!std::isfinite(v)) {
                err = "compressor: non-finite value in " + prefix + "*";
                return false;
            }
        }
    }
    rank = (int) r;
    down = d->second.data.data();
    slot = s->second.data.data();
    up   = u->second.data.data();
    return true;
}

void llama_kv_photon_residual::add(const float * rows, size_t n_embd, const std::vector<int> & members, const std::vector<int> & slots, float * out) const {
    GGML_ASSERT(n_embd % head_dim == 0 && members.size() == slots.size());

    std::vector<float> z(rank);
    for (size_t h0 = 0; h0 < n_embd; h0 += head_dim) {
        std::fill(z.begin(), z.end(), 0.0f);
        for (size_t m = 0; m < members.size(); ++m) {
            const float * x = rows + members[m]*n_embd + h0;
            const float * w = slot + slots[m]*rank;
            for (int r = 0; r < rank; ++r) {
                const float * dr = down + r*head_dim;
                float acc[8] = {};
                int d = 0;
                for (; d + 8 <= head_dim; d += 8) {
                    for (int l = 0; l < 8; ++l) {
                        acc[l] += x[d + l]*dr[d + l];
                    }
                }
                float dot = 0.0f;
                for (; d < head_dim; ++d) {
                    dot += x[d]*dr[d];
                }
                for (int l = 0; l < 8; ++l) {
                    dot += acc[l];
                }
                z[r] += dot*w[r];
            }
        }
        for (int d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            for (int r = 0; r < rank; ++r) {
                acc += up[d*rank + r]*z[r];
            }
            out[h0 + d] += acc;
        }
    }
}

namespace {

// just enough JSON for a safetensors header; every helper returns false on malformed input
struct st_parser {
    const char * p;
    const char * end;

    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) { ++p; } }

    bool eat(char c) {
        ws();
        if (p < end && *p == c) {
            ++p;
            return true;
        }
        return false;
    }

    bool str(std::string & out) {
        if (!eat('"')) {
            return false;
        }
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\' && ++p == end) {
                return false;
            }
            out += *p++; // escapes are not decoded: no tensor name we look up has any
        }
        return eat('"');
    }

    bool u64(uint64_t & out) {
        ws();
        if (p >= end || *p < '0' || *p > '9') {
            return false;
        }
        out = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            if (out > (UINT64_MAX >> 8)) {
                return false;
            }
            out = out*10 + (uint64_t) (*p++ - '0');
        }
        return true;
    }

    bool u64_list(std::vector<uint64_t> & out) {
        out.clear();
        if (!eat('[')) {
            return false;
        }
        if (eat(']')) {
            return true;
        }
        do {
            uint64_t v;
            if (!u64(v)) {
                return false;
            }
            out.push_back(v);
        } while (eat(','));
        return eat(']');
    }

    // {"key": <cb>, ...}
    template <typename F> bool object(F cb) {
        if (!eat('{')) {
            return false;
        }
        if (eat('}')) {
            return true;
        }
        do {
            std::string key;
            if (!str(key) || !eat(':') || !cb(key)) {
                return false;
            }
        } while (eat(','));
        return eat('}');
    }
};

} // namespace

bool llama_kv_photon_load_safetensors(const std::string & path, llama_kv_photon_tensors & out, std::string & err) {
    out.clear();

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "compressor: cannot open the file";
        return false;
    }
    const std::streamoff size_s = f.tellg();
    const uint64_t size = size_s < 0 ? 0 : (uint64_t) size_s;
    f.seekg(0);

    uint8_t len[8];
    if (size < 8 || size > (1ull << 32) || !f.read((char *) len, 8)) {
        err = "compressor: not a safetensors file";
        return false;
    }
    uint64_t n_head = 0;
    for (int i = 0; i < 8; ++i) {
        n_head |= (uint64_t) len[i] << (8*i);
    }
    if (n_head > size - 8) {
        err = "compressor: header length exceeds the file";
        return false;
    }
    std::string head(n_head, '\0');
    std::string data(size - 8 - n_head, '\0');
    if (!f.read(&head[0], head.size()) || (!data.empty() && !f.read(&data[0], data.size()))) {
        err = "compressor: short read";
        return false;
    }

    st_parser js = { head.data(), head.data() + head.size() };

    const bool ok = js.object([&](const std::string & name) {
        if (name == "__metadata__") {
            return js.object([&](const std::string &) { std::string v; return js.str(v); });
        }
        std::string dtype;
        std::vector<uint64_t> shape, offs;
        bool has_shape = false;
        if (!js.object([&](const std::string & key) {
                if (key == "dtype")        { return js.str(dtype); }
                if (key == "shape")        { has_shape = true; return js.u64_list(shape); }
                if (key == "data_offsets") { return js.u64_list(offs); }
                return false;
            })) {
            return false;
        }
        const size_t ts = dtype == "F32" ? 4 : dtype == "F16" || dtype == "BF16" ? 2 : 0;
        if (ts == 0 || !has_shape || offs.size() != 2 || offs[0] > offs[1] || offs[1] > data.size()) {
            return false;
        }
        uint64_t ne = 1;
        for (const uint64_t s : shape) {
            if (s == 0 || s > data.size() || ne > data.size()/s) {
                return false;
            }
            ne *= s;
        }
        if (ne*ts != offs[1] - offs[0]) {
            return false;
        }
        llama_kv_photon_tensor t;
        t.shape.assign(shape.begin(), shape.end());
        t.data.resize(ne);
        const char * src = data.data() + offs[0];
        if (ts == 4) {
            memcpy(t.data.data(), src, ne*ts);
        } else {
            std::vector<uint16_t> raw(ne); // the offsets need not be aligned
            memcpy(raw.data(), src, ne*ts);
            if (dtype == "F16") {
                ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), t.data.data(), (int64_t) ne);
            } else {
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) raw.data(), t.data.data(), (int64_t) ne);
            }
        }
        return out.emplace(name, std::move(t)).second;
    });
    js.ws();
    if (!ok || js.p != js.end) {
        out.clear();
        err = "compressor: malformed safetensors header";
        return false;
    }
    return true;
}

static void kv_row_to_f32(ggml_type type, const uint8_t * src, float * dst, size_t n) {
    if (type == GGML_TYPE_F32) {
        memcpy(dst, src, n*sizeof(float));
    } else {
        ggml_get_type_traits(type)->to_float(src, dst, (int64_t) n);
    }
}

int llama_kv_compress_photon_pool(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const llama_kv_photon_params & params,
        llama_kv_photon_result * result,
        std::string            * err_out) {
    std::string err_local;
    std::string & err = err_out ? *err_out : err_local;

    const auto fail = [&](const std::string & why) {
        err = why;
        LLAMA_LOG_ERROR("%s: %s\n", __func__, why.c_str());
        return -1;
    };

    llama_memory_t mem = llama_get_memory(ctx);

    // full-attention rows only: the recurrent half of a hybrid memory is never read or written
    llama_kv_cache * kvc = dynamic_cast<llama_kv_cache *>(mem);
    if (!kvc) {
        if (dynamic_cast<llama_memory_hybrid_idx *>(mem)) {
            return fail("an index cache mirrors the KV cells of this model");
        }
        if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(mem)) {
            kvc = hybrid->get_mem_attn();
        }
    }
    if (!kvc) {
        return fail("unsupported memory type");
    }
    if (params.rung < LLAMA_KV_PHOTON_C0 || params.rung > LLAMA_KV_PHOTON_C3) {
        return fail("unknown rung");
    }
    if (params.rung != LLAMA_KV_PHOTON_C0 && !llama_kv_am_beta_enabled()) {
        return fail("rungs C1-C3 need LLAMA_KV_AM_BETA=1, the bias would be ignored otherwise");
    }
    if (ctx->get_cparams().dca_chunk_size > 0) {
        return fail("not supported with Dual Chunk Attention");
    }

    // apply any pending K-shift, so that the K data matches the cell positions
    ctx->memory_update(false);
    llama_synchronize(ctx);

    if (const char * why = kvc->rewrite_unsupported(seq_id)) {
        return fail(why);
    }

    const auto &   model   = ctx->get_model();
    const auto &   hparams = model.hparams;
    const auto     layers  = kvc->get_layer_ids();
    const uint32_t strm    = kvc->get_seq_stream(seq_id);
    const auto &   cells   = kvc->get_cells(seq_id);

    // rows of the sequence in position order
    std::vector<std::pair<llama_pos, uint32_t>> by_pos;
    std::vector<uint32_t> owned; // cell indices, ascending
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            by_pos.emplace_back(cells.pos_get(i), i);
            owned.push_back(i);
        }
    }
    std::sort(by_pos.begin(), by_pos.end());

    const int n = (int) by_pos.size();
    if (n == 0 || layers.empty()) {
        return fail("the sequence is empty");
    }

    std::vector<llama_pos>   positions(n);
    std::vector<uint32_t>    src(n);
    std::vector<std::string> pieces(n);
    std::vector<bool>        pinned(n, false);
    for (int i = 0; i < n; ++i) {
        positions[i] = by_pos[i].first;
        src[i]       = by_pos[i].second;
        if (i > 0 && positions[i] == positions[i - 1]) {
            return fail("several cells share a position (multimodal input)");
        }
        const llama_kv_cell_ext & ext = cells.ext_get(src[i]);
        pinned[i] = ext.beta != 0.0f; // already pooled
        if (ext.tok >= 0) {
            char buf[256];
            const int len = llama_token_to_piece(llama_model_get_vocab(&model), ext.tok, buf, sizeof(buf), 0, true);
            if (len > 0) {
                pieces[i].assign(buf, len);
            }
        }
    }

    if ((int64_t) params.sink < 0 || params.local < 1 || (int64_t) params.sink + params.local >= n) {
        return fail("context of " + std::to_string(n) + " cells has no middle for sink=" + std::to_string(params.sink) +
                    " local=" + std::to_string(params.local));
    }

    for (const uint32_t il : layers) {
        const size_t n_head_kv = hparams.n_head_kv(il);
        if (n_head_kv == 0 ||
            (size_t) kvc->get_k_layer_raw(il)->ne[0] != n_head_kv*hparams.n_embd_head_k(il) ||
            (size_t) kvc->get_v_layer_raw(il)->ne[0] != n_head_kv*hparams.n_embd_head_v(il)) {
            return fail("layer " + std::to_string(il) + ": unexpected K/V row size");
        }
    }

    // C3: everything is validated before the first write. nextn (MTP) layers have no trained residual.
    llama_kv_photon_tensors tensors;
    std::map<uint32_t, std::pair<llama_kv_photon_residual, llama_kv_photon_residual>> residuals;
    if (params.rung == LLAMA_KV_PHOTON_C3) {
        if (params.compressor_path.empty()) {
            return fail("rung C3 needs compressor_path");
        }
        if (!kvc->has_plain_kv_basis()) {
            return fail("rung C3 needs an unrotated K/V cache without K-mean subtraction");
        }
        if (!llama_kv_photon_load_safetensors(params.compressor_path, tensors, err)) {
            return fail(std::string(err));
        }
        for (const uint32_t il : layers) {
            if (il >= hparams.n_layer()) {
                continue;
            }
            auto & r = residuals[il];
            if (!r.first .init(tensors, il, 'k', hparams.n_embd_head_k(il), params.chunk_size, err) ||
                !r.second.init(tensors, il, 'v', hparams.n_embd_head_v(il), params.chunk_size, err)) {
                return fail(std::string(err));
            }
        }
    }

    // landmark score = lexical + z-score of the head-mean key norm over the middle. The cells are common to all layers,
    // so the z-score is averaged over them (the reference code scores each layer on its own).
    std::vector<double> score = llama_kv_photon_lexical(pieces);
    std::vector<uint8_t> raw;
    {
        const int i1 = n - params.local;
        const std::vector<uint32_t> mid(src.begin() + params.sink, src.begin() + i1);
        std::vector<double> norm(mid.size());
        std::vector<float>  row;
        for (const uint32_t il : layers) {
            const ggml_tensor * k = kvc->get_k_layer_raw(il);
            const size_t n_embd = k->ne[0];
            const size_t n_head = hparams.n_head_kv(il);
            const size_t d_head = n_embd/n_head;
            const size_t bytes  = ggml_row_size(k->type, n_embd);
            kvc->rows_get(k, il, strm, mid, raw);
            row.resize(n_embd);
            double mean = 0.0;
            for (size_t i = 0; i < mid.size(); ++i) {
                kv_row_to_f32(k->type, raw.data() + i*bytes, row.data(), n_embd);
                norm[i] = 0.0;
                for (size_t h = 0; h < n_head; ++h) {
                    float ss = 0.0f;
                    for (size_t d = 0; d < d_head; ++d) {
                        ss += row[h*d_head + d]*row[h*d_head + d];
                    }
                    norm[i] += sqrtf(ss);
                }
                norm[i] /= n_head;
                mean += norm[i];
            }
            mean /= mid.size();
            double var = 0.0;
            for (const double v : norm) {
                var += (v - mean)*(v - mean);
            }
            const double std = sqrt(var/mid.size());
            for (size_t i = 0; i < mid.size(); ++i) {
                const double z = (norm[i] - mean)/(std + 1e-9);
                if (!std::isfinite(z)) {
                    return fail("layer " + std::to_string(il) + ": non-finite keys");
                }
                score[params.sink + i] += z/layers.size();
            }
        }
    }

    llama_kv_photon_plan plan;
    if (!llama_kv_photon_make_plan(positions, score, pinned, params, plan, err)) {
        return fail(std::string(err));
    }

    // surviving cells in position order: the representative of a chunk is its last member
    struct entry {
        int row;
        int chunk; // -1: exact
    };
    std::vector<entry> kept;
    for (const int i : plan.exact) {
        kept.push_back({ i, -1 });
    }
    for (size_t c = 0; c < plan.chunks.size(); ++c) {
        kept.push_back({ plan.chunks[c].back(), (int) c });
    }
    std::sort(kept.begin(), kept.end(), [](const entry & a, const entry & b) { return a.row < b.row; });

    const int n_kept = (int) kept.size();

    std::vector<uint32_t> cell_src(n_kept), cell_dst(owned.begin(), owned.begin() + n_kept);
    std::vector<float>    beta(n_kept);
    std::vector<std::vector<int>> slots(plan.chunks.size());
    llama_kv_photon_result res;
    for (int e = 0; e < n_kept; ++e) {
        cell_src[e] = src[kept[e].row];
        if (kept[e].chunk < 0) {
            beta[e] = cells.ext_get(cell_src[e]).beta;
            continue;
        }
        const auto & members = plan.chunks[kept[e].chunk];
        beta[e] = llama_kv_photon_beta((int) members.size(), params);
        res.n_merged += members.size() > 1;
        for (const int m : members) {
            slots[kept[e].chunk].push_back(positions[m] - plan.starts[kept[e].chunk]);
        }
    }

    for (const uint32_t il : layers) {
        for (const bool is_k : { true, false }) {
            ggml_tensor * t = is_k ? kvc->get_k_layer_raw(il) : kvc->get_v_layer_raw(il);
            const size_t n_embd = t->ne[0];
            const size_t bytes  = ggml_row_size(t->type, n_embd);

            const auto it = residuals.find(il);
            const llama_kv_photon_residual * resid = it == residuals.end() ? nullptr : is_k ? &it->second.first : &it->second.second;

            kvc->rows_get(t, il, strm, src, raw);

            std::vector<uint8_t> out(n_kept*bytes);

            const auto work = [&](int e0, int e1) {
                std::vector<float> rows, pooled(n_embd);
                std::vector<int>   ids;
                for (int e = e0; e < e1; ++e) {
                    uint8_t * dst = out.data() + e*bytes;
                    const std::vector<int> * members = kept[e].chunk < 0 ? nullptr : &plan.chunks[kept[e].chunk];
                    if (!members || (members->size() == 1 && !resid)) {
                        memcpy(dst, raw.data() + kept[e].row*bytes, bytes); // bit-exact
                        continue;
                    }
                    rows.resize(members->size()*n_embd);
                    ids.resize(members->size());
                    for (size_t m = 0; m < members->size(); ++m) {
                        ids[m] = (int) m;
                        kv_row_to_f32(t->type, raw.data() + (*members)[m]*bytes, rows.data() + m*n_embd, n_embd);
                    }
                    llama_kv_photon_mean(rows.data(), n_embd, ids, pooled.data());
                    if (resid) {
                        resid->add(rows.data(), n_embd, ids, slots[kept[e].chunk], pooled.data());
                    }
                    ggml_quantize_chunk(t->type, pooled.data(), dst, 0, 1, (int64_t) n_embd, nullptr);
                }
            };

            const int n_th = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
            std::vector<std::thread> workers;
            for (int w = 1; w < n_th; ++w) {
                workers.emplace_back(work, (int) ((int64_t) n_kept*w/n_th), (int) ((int64_t) n_kept*(w + 1)/n_th));
            }
            work(0, n_kept/n_th);
            for (auto & w : workers) {
                w.join();
            }

            kvc->rows_set(t, il, strm, cell_dst, out);
        }
    }

    kvc->seq_rewrite_cells(seq_id, cell_src, cell_dst, beta);

    res.n_before    = n;
    res.n_after     = n_kept;
    res.n_exact     = (int) plan.exact.size();
    res.n_landmarks = plan.n_landmarks;
    res.n_protected = plan.n_protected;
    res.n_pooled    = (int) plan.chunks.size();
    if (result) {
        *result = res;
    }
    LLAMA_LOG_INFO("%s: seq %d: %d -> %d cells (%d exact, %d pooled) in %d layers, rung C%d\n", __func__,
            seq_id, n, n_kept, res.n_exact, res.n_pooled, (int) layers.size(), (int) params.rung);
    return n - n_kept;
}

llama_photon_params llama_photon_default_params() {
    const llama_kv_photon_params def;
    return {
        /*.chunk_size        =*/ def.chunk_size,
        /*.sink              =*/ def.sink,
        /*.local             =*/ def.local,
        /*.landmark_frac     =*/ def.landmark_frac,
        /*.rung              =*/ def.rung,
        /*.c2_const_bias     =*/ def.c2_const_bias,
        /*.protected_spans   =*/ nullptr,
        /*.n_protected_spans =*/ 0,
        /*.compressor_path   =*/ nullptr,
    };
}

int32_t llama_memory_compact_photon(llama_context * ctx, llama_seq_id seq_id, llama_photon_params p) {
    llama_kv_photon_params params;
    params.chunk_size    = p.chunk_size;
    params.sink          = p.sink;
    params.local         = p.local;
    params.landmark_frac = p.landmark_frac;
    params.rung          = (llama_kv_photon_rung) p.rung;
    params.c2_const_bias = p.c2_const_bias;
    if (p.n_protected_spans > 0 && !p.protected_spans) {
        LLAMA_LOG_ERROR("%s: protected_spans is null\n", __func__);
        return -1;
    }
    for (size_t i = 0; i < p.n_protected_spans; ++i) {
        params.protected_spans.emplace_back(p.protected_spans[2*i], p.protected_spans[2*i + 1]);
    }
    if (p.compressor_path) {
        params.compressor_path = p.compressor_path;
    }
    return llama_kv_compress_photon_pool(ctx, seq_id, params, nullptr, nullptr);
}

bool llama_kv_compress_gatesight_keep(llama_context * ctx, llama_seq_id seq_id, float keep_ratio, int keep_first,
                                      int n_recent, std::vector<int32_t> & keep_positions, double * score_ms) {
    if (!ctx || !ctx->get_gatesight() || !(keep_ratio >= 0.0f && keep_ratio <= 1.0f)) return false;
    const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(ctx), seq_id);
    if (pmax < 0) return false;
    const int n = pmax + 1;
    std::vector<uint8_t> captured;
    std::vector<float> sc = llama_gatesight_capture_score(*ctx->get_gatesight(), seq_id, n, std::max(1, (int) std::thread::hardware_concurrency() / 2), score_ms, &captured);
    if ((int) sc.size() != n || (int) captured.size() != n) return false;
    const int sinks = std::min(std::max(keep_first, 0), n), tail0 = std::max(sinks, n - std::max(n_recent, 0));
    const int budget = std::max(0, (int) std::lround(keep_ratio * n) - sinks - (n - tail0));
    int n_uncap_mid = 0;
    for (int p = sinks; p < tail0; p++) if (!captured[p]) n_uncap_mid++;
    if (n_uncap_mid > budget) return false;
    std::vector<int32_t> mid;
    for (int p = sinks; p < tail0; p++) mid.push_back(p);
    const int k = std::min<int>(budget, (int) mid.size());
    std::partial_sort(mid.begin(), mid.begin() + k, mid.end(), [&](int32_t a, int32_t b) {
        if (captured[a] != captured[b]) return !captured[a];  // uncaptured (generated/tail) positions are always kept first
        if (!captured[a]) return a < b;
        return sc[a] > sc[b] || (sc[a] == sc[b] && a < b);
    });
    mid.resize(k);
    keep_positions.clear();
    for (int p = 0; p < sinks; p++) keep_positions.push_back(p);
    keep_positions.insert(keep_positions.end(), mid.begin(), mid.end());
    for (int p = tail0; p < n; p++) keep_positions.push_back(p);
    std::sort(keep_positions.begin(), keep_positions.end());
    return true;
}

void llama_kv_compress_gatesight_invalidate(llama_context * ctx, llama_seq_id seq_id) {
    if (ctx && ctx->get_gatesight()) ctx->get_gatesight()->clear_seq(seq_id);
}
