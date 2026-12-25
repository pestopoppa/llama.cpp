#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <cstdint>
#include <memory>
#include <vector>

class llama_moer_extract {
public:
    static std::unique_ptr<llama_moer_extract> create_from_env(uint32_t n_layer);

    bool enabled_for(bool batched) const { return batched || !prefill_only; }
    void mark_output(ggml_tensor * t, const char * name, int il) const;
    void on_graph_done(ggml_cgraph * gf, ggml_backend_sched_t sched, bool batched);

    std::vector<float> last, mean;       // [n_layer * n_expert]
    std::vector<float> entropy, topk_mass; // [n_layer]

private:
    void extract_layer(const ggml_tensor * t, uint32_t il);

    uint32_t n_expert = 0;
    bool prefill_only = false;
    bool logged[2] = {};
    std::vector<uint8_t> seen;
    std::vector<float> scratch;
    std::vector<double> probabilities;
};
