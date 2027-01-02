#include "speculative-bifocal.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>

static const float * host_f32(const ggml_tensor * t) {
    if (!t || !t->data || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            (t->buffer && !ggml_backend_buffer_is_host(t->buffer))) {
        throw std::invalid_argument("BIFOCAL requires contiguous CPU F32 tensors");
    }
    return static_cast<const float *>(t->data);
}

common_bifocal::common_bifocal(common_params_bifocal p, int head_dim, int n_kv_heads, double rope_base) :
        params(p), dim(head_dim), heads(n_kv_heads), width(size_t(dim)*heads) {
    if (p.n_near <= 0 || p.n_far < 0 || p.n_far > p.max_far || p.refresh_stride <= 0 || p.n_queries <= 0 ||
            dim <= 0 || dim % 2 || heads <= 0 || !(rope_base > 0) || !std::isfinite(rope_base) ||
            width > keys.max_size()/p.n_near) {
        throw std::invalid_argument("invalid BIFOCAL geometry");
    }
    keys.resize(width*p.n_near);
    values.resize(width*p.n_near);
    for (int i = 0; i < dim/2; ++i) {
        freq.push_back(std::pow(rope_base, -2.0*i/dim));
    }
    if (p.n_far) {
        anchor.resize(size_t(dim)*dim);
        for (int i = 0; i < dim; ++i) {
            anchor[size_t(i)*dim + i] = 1.0f;
        }
    }
}

void common_bifocal::append(const float * k, const float * v) {
    if (!k || !v || past == std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("invalid BIFOCAL write");
    }
    const size_t offset = (past % params.n_near)*width;
    std::copy_n(k, width, keys.data() + offset);
    std::copy_n(v, width, values.data() + offset);
    ++past;
}

void common_bifocal::reset() {
    rollback(0);
}

int32_t common_bifocal::rollback(int32_t end) {
    if (end < 0 || end > past) {
        throw std::invalid_argument("invalid BIFOCAL rollback");
    }
    ranked.clear();
    chronological.clear();
    last_refresh = -1;
    if (past < replay_end || (end < past && past > params.n_near)) {
        // A full ring has overwritten part of the restored window. Replay from its start.
        past = std::max(0, end - params.n_near);
    } else {
        past = end;
    }
    replay_end = end;
    return past;
}

bool common_bifocal::select(int64_t step, const ggml_tensor * mass) {
    if (past < replay_end || step < 0) {
        throw std::invalid_argument("incomplete BIFOCAL replay or invalid step");
    }
    const int32_t limit = past - params.n_near;
    if (params.n_far == 0 || limit <= 0 ||
            (last_refresh >= 0 && step >= last_refresh && step - last_refresh < params.refresh_stride)) {
        return false;
    }
    const float * data = host_f32(mass);
    if (!ggml_is_matrix(mass) || mass->ne[0] < past || mass->ne[1] < 1 || mass->ne[1] > past) {
        throw std::invalid_argument("invalid BIFOCAL target mass");
    }

    // Keep the worst retained candidate at the top. Earlier positions win ties.
    using candidate = std::pair<double, int32_t>;
    std::priority_queue<candidate> heap;
    const int64_t first = std::max<int64_t>(0, mass->ne[1] - params.n_queries);
    for (int32_t pos = 0; pos < limit; ++pos) {
        double sum = 0;
        for (int64_t i = first; i < mass->ne[1]; ++i) {
            const float m = data[i*mass->ne[0] + pos];
            if (!std::isfinite(m) || m < 0) {
                throw std::invalid_argument("invalid BIFOCAL attention weight");
            }
            sum += m;
        }
        candidate c(-sum, pos);
        if (heap.size() < size_t(params.n_far) || c < heap.top()) {
            heap.push(c);
            if (heap.size() > size_t(params.n_far)) {
                heap.pop();
            }
        }
    }
    ranked.resize(heap.size());
    while (!heap.empty()) {
        ranked[heap.size() - 1] = heap.top().second;
        heap.pop();
    }
    chronological = ranked;
    std::sort(chronological.begin(), chronological.end());
    last_refresh = step;
    return true;
}

void common_bifocal::rotate(const float * src, float * dst, int32_t delta) const {
    for (int i = 0; i < dim/2; ++i) {
        const double c = std::cos(delta*freq[i]);
        const double s = std::sin(delta*freq[i]);
        const float x = src[i], y = src[i + dim/2];
        dst[i]         = x*c - y*s;
        dst[i + dim/2] = x*s + y*c;
    }
}

std::vector<float> common_bifocal::attend(const ggml_tensor * q, const ggml_tensor * target_k,
                                         const ggml_tensor * target_v, ggml_tensor * out) const {
    const float * query = host_f32(q);
    host_f32(out);
    if (!past || past < replay_end || !ggml_is_matrix(q) || !ggml_are_same_shape(q, out) || q->ne[0] != dim ||
            q->ne[1] < heads || q->ne[1] % heads) {
        throw std::invalid_argument("invalid BIFOCAL query");
    }
    const int32_t n_near = std::min(past, params.n_near);
    const int32_t n_far = int32_t(chronological.size());
    const int32_t start = past - n_near;
    std::vector<float> gathered(width*n_far);
    const float * tv = nullptr;
    if (n_far) {
        const float * tk = host_f32(target_k);
        tv = host_f32(target_v);
        if (!ggml_is_3d(target_k) || !ggml_are_same_shape(target_k, target_v) ||
                target_k->ne[0] != dim || target_k->ne[1] != heads || target_k->ne[2] <= chronological.back() ||
                anchor.size() != size_t(dim)*dim) {
            throw std::invalid_argument("invalid BIFOCAL target KV or anchor");
        }
        // Shift far keys into the contiguous positions immediately before the near window.
        for (int32_t i = 0; i < n_far; ++i) {
            const int32_t pos = chronological[i];
            for (int h = 0; h < heads; ++h) {
                rotate(tk + pos*width + size_t(h)*dim, gathered.data() + i*width + size_t(h)*dim,
                       start - n_far + i - pos);
            }
        }
    }

    std::vector<float> far_mass(q->ne[1]), q_near(dim), q_far(dim);
    std::vector<double> logits(n_near + n_far), acc(dim);
    const double scale = 1.0/std::sqrt(dim);
    for (int64_t h = 0; h < q->ne[1]; ++h) {
        const size_t offset = (h / (q->ne[1]/heads))*dim;
        const float * src = query + h*dim;
        rotate(src, q_near.data(), past);
        if (n_far) {
            for (int i = 0; i < dim; ++i) {
                q_far[i] = std::inner_product(src, src + dim, anchor.data() + size_t(i)*dim, 0.0);
            }
            rotate(q_far.data(), q_far.data(), past);
        }
        for (int i = 0; i < n_near; ++i) {
            const float * k = keys.data() + ((start + i) % params.n_near)*width + offset;
            logits[i] = scale*std::inner_product(q_near.begin(), q_near.end(), k, 0.0);
        }
        for (int i = 0; i < n_far; ++i) {
            const float * k = gathered.data() + i*width + offset;
            logits[n_near + i] = scale*std::inner_product(q_far.begin(), q_far.end(), k, 0.0);
        }

        const double mx = *std::max_element(logits.begin(), logits.end());
        double sum = 0, distant = 0;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int i = 0; i < n_near + n_far; ++i) {
            const double w = std::exp(logits[i] - mx);
            const float * v;
            if (i < n_near) {
                v = values.data() + ((start + i) % params.n_near)*width + offset;
            } else {
                v = tv + chronological[i - n_near]*width + offset;
                distant += w;
            }
            sum += w;
            for (int j = 0; j < dim; ++j) {
                acc[j] += w*v[j];
            }
        }
        far_mass[h] = distant/sum;
        for (int j = 0; j < dim; ++j) {
            static_cast<float *>(out->data)[h*dim + j] = acc[j]/sum;
        }
    }
    return far_mass;
}

common_bifocal_anchor_residual common_bifocal_anchor_residual::load_gguf(const std::string & path) {
    ggml_context * raw = nullptr;
    gguf_context_ptr file(gguf_init_from_file(path.c_str(), { false, &raw }));
    ggml_context_ptr ctx(raw);
    if (!file || !ctx || gguf_get_version(file.get()) != 3) {
        throw std::runtime_error("invalid BIFOCAL GGUF v3: " + path);
    }
    const auto key = [&](const char * name, gguf_type type) {
        const auto id = gguf_find_key(file.get(), name);
        if (id < 0 || gguf_get_kv_type(file.get(), id) != type) {
            throw std::runtime_error(std::string("missing or invalid GGUF key: ") + name);
        }
        return id;
    };
    const std::string arch = gguf_get_val_str(file.get(), key("general.architecture", GGUF_TYPE_STRING));
    if (arch != "dflash2-bifocal-anchor" && arch != "bifocal") {
        throw std::runtime_error("unexpected BIFOCAL architecture");
    }
    const auto integer = [&](const char * name, uint32_t minimum = 1) {
        const auto v = gguf_get_val_u32(file.get(), key(name, GGUF_TYPE_UINT32));
        if (v < minimum || v > INT32_MAX) {
            throw std::runtime_error(std::string("invalid BIFOCAL dimension: ") + name);
        }
        return (int) v;
    };
    common_bifocal_anchor_residual r;
    if (gguf_find_key(file.get(), "bifocal.version") >= 0) {
        r.version = integer("bifocal.version");
        if (r.version > 2) {
            throw std::runtime_error("unsupported BIFOCAL version");
        }
    }
    r.near_window     = integer("bifocal.near_window");
    r.far_slots       = integer("bifocal.far_slots");
    r.refresh_stride  = integer("bifocal.refresh_stride");
    r.n_kv_heads      = integer("bifocal.n_kv_heads");
    r.group           = integer("bifocal.group");
    r.head_dim        = integer("bifocal.head_dim");
    r.target_layer    = integer("bifocal.target_layer", 0);
    r.attention_scale = gguf_get_val_f32(file.get(), key("bifocal.attention_scale", GGUF_TYPE_FLOAT32));
    if (!std::isfinite(r.attention_scale) || r.attention_scale <= 0 ||
            r.n_kv_heads > INT32_MAX / r.group / r.head_dim) {
        throw std::runtime_error("invalid BIFOCAL attention geometry");
    }

    auto get_bifocal_tensor = [&](const char * legacy_name, const char * short_name) {
        const auto * t = ggml_get_tensor(ctx.get(), legacy_name);
        return t ? t : ggml_get_tensor(ctx.get(), short_name);
    };
    const auto * a = get_bifocal_tensor("bifocal.anchor.k_adapter", "bifocal.k_adapter");
    const auto * w = get_bifocal_tensor("bifocal.anchor.res_out", "bifocal.res_out");
    if (!a || a->type != GGML_TYPE_BF16 || a->ne[0] != r.head_dim || a->ne[1] != r.head_dim ||
            a->ne[2] != r.n_kv_heads || a->ne[3] != 1 ||
            !w || w->type != GGML_TYPE_BF16 || w->ne[0] != r.n_kv_heads * r.group * r.head_dim ||
            w->ne[1] <= 0 || w->ne[1] > INT32_MAX || w->ne[2] != 1 || w->ne[3] != 1) {
        throw std::runtime_error("invalid BIFOCAL anchor tensor type or shape");
    }
    r.hidden = (int) w->ne[1];
    const auto unpack = [](const ggml_tensor * t, std::vector<float> & dst) {
        const auto * data = static_cast<const ggml_bf16_t *>(t->data);
        dst.resize(ggml_nelements(t));
        for (size_t i = 0; i < dst.size(); ++i) {
            dst[i] = ggml_bf16_to_fp32(data[i]);
            if (!std::isfinite(dst[i])) {
                throw std::runtime_error("non-finite BIFOCAL anchor weight");
            }
        }
    };
    if (r.version == 2) {
        if (gguf_find_key(file.get(), "bifocal.res_norm_eps") >= 0) {
            r.res_norm_eps = gguf_get_val_f32(file.get(), key("bifocal.res_norm_eps", GGUF_TYPE_FLOAT32));
            if (!std::isfinite(r.res_norm_eps) || r.res_norm_eps <= 0) {
                throw std::runtime_error("invalid BIFOCAL residual norm epsilon");
            }
        }
        const auto gate = [&](const char * legacy_name, const char * short_name, int min_len, int max_len) {
            const auto * t = get_bifocal_tensor(legacy_name, short_name);
            if (!t || t->type != GGML_TYPE_F32 || !ggml_is_vector(t) || t->ne[0] < min_len || t->ne[0] > max_len) {
                throw std::runtime_error(std::string("invalid BIFOCAL gate: ") + legacy_name);
            }
            const auto * data = static_cast<const float *>(t->data);
            if (!std::all_of(data, data + t->ne[0], [](float x) { return std::isfinite(x); })) {
                throw std::runtime_error(std::string("non-finite BIFOCAL gate: ") + legacy_name);
            }
            return std::vector<float>(data, data + t->ne[0]);
        };
        r.alpha_gate = gate("bifocal.anchor.alpha_gate", "bifocal.alpha_gate", r.hidden, r.hidden);
        r.slot_gate  = gate("bifocal.anchor.slot_gate", "bifocal.slot_gate", 1, 64);
    }
    unpack(a, r.k_adapter);
    unpack(w, r.res_out);
    return r;
}

void common_bifocal_anchor_residual::apply_residual(const float * q, int n_tokens, const float * near_k, int n_near,
        const float * far_k, const float * far_v, int n_far, float * out_hidden) const {
    if (n_tokens <= 0) {
        return;
    }
    if (n_far <= 0) {
        std::fill_n(out_hidden, size_t(n_tokens) * hidden, 0.0f);
        return;
    }
    if (n_near < 0 || !q || (n_near && !near_k) || !far_k || !far_v) {
        throw std::invalid_argument("invalid BIFOCAL attention inputs");
    }
    const size_t d = head_dim;
    const size_t kv = n_kv_heads * d;
    const size_t width = kv * group;
    std::vector<float> fk(n_far * kv), o(width), scores(size_t(n_near) + n_far);
    for (int t = 0; t < n_far; ++t) {
        for (size_t i = 0; i < kv; ++i) {
            const float x = far_k[t * kv + i];
            for (size_t e = 0; e < d; ++e) {
                fk[t * kv + i / d * d + e] += x * k_adapter[i * d + e];
            }
        }
    }
    for (int b = 0; b < n_tokens; ++b) {
        std::fill(o.begin(), o.end(), 0.0f);
        for (size_t h = 0; h < width; h += d) {
            const size_t k = h / d / group * d;
            const float * query = q + b * width + h;
            for (size_t t = 0; t < scores.size(); ++t) {
                const float * key = t < size_t(n_near) ? near_k + t * kv : fk.data() + (t - n_near) * kv;
                scores[t] = attention_scale * std::inner_product(query, query + d, key + k, 0.0f);
            }
            const float peak = *std::max_element(scores.begin(), scores.end());
            float sum = 0.0f;
            for (float s : scores) {
                sum += std::exp(s - peak);
            }
            const float lse = peak + std::log(sum);
            for (int t = 0; t < n_far; ++t) {
                const float weight = std::exp(scores[size_t(n_near) + t] - lse);
                for (size_t e = 0; e < d; ++e) {
                    o[h + e] += weight * far_v[t * kv + k + e];
                }
            }
        }
        for (int m = 0; m < hidden; ++m) {
            out_hidden[size_t(b) * hidden + m] = std::inner_product(o.begin(), o.end(), res_out.data() + m * width, 0.0f);
        }
    }
}

ggml_bifocal_gpu_config common_bifocal_anchor_residual::gpu_config(int n_seq_max) const {
    // Keep headroom for refresh_stride + (refresh_stride - 1) + B verify writes (e.g. stride=32, B=16 -> >=79)
    const int q_ring_cap = std::max(128, 4 * refresh_stride);
    return { version, near_window, far_slots, refresh_stride, n_kv_heads, group, head_dim, hidden,
             int(slot_gate.size()), n_seq_max, q_ring_cap, attention_scale, res_norm_eps, k_adapter.data(), res_out.data(),
             version == 2 ? alpha_gate.data() : nullptr, version == 2 ? slot_gate.data() : nullptr };
}

void common_bifocal_anchor_residual::apply_residual_slots(const float * q, const float * near_k, int n_near,
        const float * far_k, const float * far_v, int n_far, int block_len, float * out_rows) const {
    if (block_len <= 0) {
        return;
    }
    std::vector<float> raw(hidden);
    apply_residual(q, 1, near_k, n_near, far_k, far_v, n_far, raw.data());
    if (version == 1) {
        for (int j = 0; j < block_len; ++j) {
            std::copy_n(raw.data(), hidden, out_rows + size_t(j) * hidden);
        }
        return;
    }
    double sum_sq = 0;
    for (float x : raw) {
        sum_sq += double(x) * double(x);
    }
    const float inv_rms = 1.0f / std::sqrt(float(sum_sq / hidden) + res_norm_eps);
    for (int j = 0; j < block_len; ++j) {
        const float sg = std::tanh(slot_gate[std::min(j, int(slot_gate.size()) - 1)]);
        for (int m = 0; m < hidden; ++m) {
            out_rows[size_t(j) * hidden + m] = raw[m] * inv_rms * std::tanh(alpha_gate[m]) * sg;
        }
    }
}

std::vector<int> common_bifocal_anchor_residual::select_slots(const float * recent, const float * keys, int refresh) const {
    const int far_end = refresh - near_window;
    if (far_end <= 0) {
        return {};
    }
    const size_t kv = size_t(n_kv_heads) * head_dim;
    const int count = std::min(refresh_stride, refresh);
    std::vector<float> mass(far_end), scores(refresh);
    for (int a = 0; a < count; ++a) {
        const int end = refresh - count + a + 1;
        for (int h = 0; h < n_kv_heads * group; ++h) {
            const float * q = recent + (size_t(a) * n_kv_heads * group + h) * head_dim;
            for (int t = 0; t < end; ++t) {
                const float * k = keys + t * kv + (h / group) * head_dim;
                scores[t] = attention_scale * std::inner_product(q, q + head_dim, k, 0.0f);
            }
            const float peak = *std::max_element(scores.begin(), scores.begin() + end);
            double sum = 0;
            for (int t = 0; t < end; ++t) {
                sum += scores[t] = std::exp(scores[t] - peak);
            }
            for (int t = 0; t < std::min(end, far_end); ++t) {
                mass[t] += scores[t] / sum;
            }
        }
    }
    std::vector<int> slots(far_end);
    std::iota(slots.begin(), slots.end(), 0);
    const int n = std::min(far_end, far_slots);
    std::partial_sort(slots.begin(), slots.begin() + n, slots.end(), [&](int a, int b) {
        return mass[a] > mass[b] || (mass[a] == mass[b] && a < b);
    });
    slots.resize(n);
    std::sort(slots.begin(), slots.end());
    return slots;
}

bool common_bifocal_anchor_residual::prepare_slots(llama_context * ctx, llama_seq_id seq, int length, int block_len,
        slot_cache & cache, float * out) const {
    if (block_len <= 0 || !out) {
        return false;
    }
    std::fill_n(out, size_t(block_len) * hidden, 0.0f);
    const int refresh = length - length % refresh_stride;
    if (refresh <= near_window) {
        cache = {};
        return false;
    }
    const size_t kv = size_t(n_kv_heads) * head_dim;
    const size_t width = kv * group;
    const int first = std::max(0, refresh - refresh_stride);
    const bool update = cache.refresh != refresh || length <= cache.length;
    if (update) {
        cache.refresh = -1;
    }
    const int start = update ? 0 : length - near_window;
    const int q_start = update ? first : length - 1;
    std::vector<float> q((length - q_start) * width), k((length - start) * kv);
    if (!llama_bifocal_read_q(ctx, seq, q_start, length, q.data(), q.size()) ||
        !llama_bifocal_read_kv(ctx, seq, start, length, k.data(), nullptr, k.size())) {
        return false;
    }
    if (update) {
        const auto slots = select_slots(q.data(), k.data(), refresh);
        std::vector<float> v((refresh - near_window) * kv);
        if (!llama_bifocal_read_kv(ctx, seq, 0, refresh - near_window, nullptr, v.data(), v.size())) {
            return false;
        }
        cache.k.resize(slots.size() * kv);
        cache.v.resize(slots.size() * kv);
        for (size_t i = 0; i < slots.size(); ++i) {
            std::copy_n(k.data() + slots[i] * kv, kv, cache.k.data() + i * kv);
            std::copy_n(v.data() + slots[i] * kv, kv, cache.v.data() + i * kv);
        }
        cache.refresh = refresh;
    }
    cache.length = length;
    apply_residual_slots(q.data() + q.size() - width, k.data() + k.size() - near_window * kv, near_window,
            cache.k.data(), cache.v.data(), int(cache.k.size() / kv), block_len, out);
    return true;
}
