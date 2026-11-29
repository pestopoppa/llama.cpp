#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

// Populate the unshared draft context's catch-up batch from target hidden rows.
void common_speculative_mtp_pack_catchup(
        llama_batch & batch, const llama_batch & batch_in, int32_t n_embd, const float * h_tgt,
        const std::vector<std::vector<float>> & pending_h);
