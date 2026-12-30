#include "speculative-bifocal.h"

#include "ggml-backend.h"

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
