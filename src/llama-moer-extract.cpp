#include "llama-moer-extract.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>

static constexpr char logits_name[] = "ffn_moe_logits";
static constexpr size_t logits_name_len = sizeof(logits_name) - 1;

std::unique_ptr<llama_moer_extract> llama_moer_extract::create_from_env(uint32_t n_layer) {
    const char * mode = std::getenv("LLAMA_MOER_EXTRACT");
    if (!mode || (std::strcmp(mode, "1") != 0 && std::strcmp(mode, "prefill") != 0)) {
        return nullptr;
    }
    auto extract = std::make_unique<llama_moer_extract>();
    extract->prefill_only = std::strcmp(mode, "prefill") == 0;
    extract->seen.resize(n_layer);
    extract->entropy.resize(n_layer);
    extract->topk_mass.resize(n_layer);
    return extract;
}

void llama_moer_extract::mark_output(ggml_tensor * t, const char * name, int il) const {
    if (il < 0 || size_t(il) >= seen.size() || t->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(t) || std::strcmp(name, logits_name) != 0) {
        return;
    }
    ggml_set_output(t);
    if (t->view_src) {
        ggml_set_output(t->view_src);
    }
}

void llama_moer_extract::extract_layer(const ggml_tensor * t, uint32_t il) {
    const uint32_t ne = t->ne[0];
    const uint32_t nt = t->ne[1];
    if (n_expert != ne) {
        n_expert = ne;
        last.resize(seen.size() * ne);
        mean.resize(seen.size() * ne);
        probabilities.resize(ne);
    }

    const float * data = static_cast<const float *>(t->data);
    auto buffer = t->view_src ? t->view_src->buffer : t->buffer;
    if (!ggml_backend_buffer_is_host(buffer)) {
        scratch.resize(size_t(ne) * nt);
        ggml_backend_tensor_get(t, scratch.data(), 0, ggml_nbytes(t));
        data = scratch.data();
    }

    float * m = mean.data() + size_t(il) * ne;
    float * l = last.data() + size_t(il) * ne;
    std::fill_n(m, ne, 0.f);
    for (uint32_t i = 0; i < nt; ++i) {
        for (uint32_t e = 0; e < ne; ++e) {
            m[e] += data[size_t(i) * ne + e];
        }
    }
    for (uint32_t e = 0; e < ne; ++e) {
        m[e] /= nt;
    }
    std::copy_n(data + size_t(nt - 1) * ne, ne, l);

    const double max_logit = *std::max_element(l, l + ne);
    double sum = 0;
    double weighted = 0;
    for (uint32_t e = 0; e < ne; ++e) {
        const double shifted = l[e] - max_logit;
        const double weight = std::exp(shifted);
        probabilities[e] = weight;
        sum += weight;
        if (weight > 0) {
            weighted += weight * shifted;
        }
    }
    const uint32_t k = std::min<uint32_t>(8, ne);
    std::partial_sort(probabilities.begin(), probabilities.begin() + k, probabilities.end(), std::greater<double>());
    double top = 0;
    for (uint32_t i = 0; i < k; ++i) {
        top += probabilities[i];
    }
    entropy[il] = std::log(sum) - weighted / sum;
    topk_mass[il] = top / sum;
}

void llama_moer_extract::on_graph_done(ggml_cgraph * gf, ggml_backend_sched_t sched, bool batched) {
    const int64_t start_us = ggml_time_us();
    bool synchronized = false;
    uint32_t n_tokens = 0;
    std::fill(seen.begin(), seen.end(), 0);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * t = ggml_graph_node(gf, i);
        if (!(t->flags & GGML_TENSOR_FLAG_OUTPUT) || t->type != GGML_TYPE_F32 ||
                std::strncmp(t->name, logits_name, logits_name_len) != 0 || t->name[logits_name_len] != '-') {
            continue;
        }
        const long il = std::strtol(t->name + logits_name_len + 1, nullptr, 10);
        if (il < 0 || size_t(il) >= seen.size()) {
            continue;
        }
        if (!synchronized) {
            ggml_backend_sched_synchronize(sched);
            synchronized = true;
        }
        extract_layer(t, il);
        seen[il] = 1;
        n_tokens = std::max(n_tokens, uint32_t(t->ne[1]));
    }

    if (n_tokens == 0 || logged[batched]) {
        return;
    }
    logged[batched] = true;

    double sq = 0;
    double total_entropy = 0;
    double total_top8 = 0;
    size_t nan = 0;
    unsigned n_layers = 0;
    for (size_t il = 0; il < seen.size(); ++il) {
        if (!seen[il]) {
            continue;
        }
        ++n_layers;
        total_entropy += entropy[il];
        total_top8 += topk_mass[il];
        for (uint32_t e = 0; e < n_expert; ++e) {
            for (float v : { last[il * n_expert + e], mean[il * n_expert + e] }) {
                if (std::isfinite(v)) {
                    sq += double(v) * v;
                } else {
                    ++nan;
                }
            }
        }
    }
    std::fprintf(stderr, "moer_extract: moer_extract_us=%.1f n_layers=%u n_experts=%u n_tokens=%u l2_norm=%.4f nan=%zu mean_entropy=%.4f mean_top8=%.4f sched_splits=%d\n",
            double(ggml_time_us() - start_us), n_layers, n_expert, n_tokens, std::sqrt(sq), nan,
            total_entropy / n_layers, total_top8 / n_layers, ggml_backend_sched_get_n_splits(sched));
}
