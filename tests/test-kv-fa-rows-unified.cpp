#include "llama-kv-cache.h"
#include "llama-model.h"
#include "speculative.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-cuda/fattn-kv-rows.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

static void test_rows(uint32_t n_kv, bool equal, bool interleaved) {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN35, llama_model_default_params()));
    auto & hp = model->hparams;
    hp = {};
    hp.no_alloc = true;
    hp.n_layer_all = 5;
    hp.n_embd = hp.n_embd_head_k_full = hp.n_embd_head_v_full = 32;
    hp.n_head_arr.fill(1);
    hp.n_head_kv_arr.fill(1);
    hp.is_recr_impl[0] = hp.is_recr_impl[2] = hp.is_recr_impl[4] = true;
    llama_kv_cache kv(*model, hp, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true,
            n_kv, 2, 256, 0, LLAMA_SWA_TYPE_NONE, nullptr,
            [&](uint32_t il) { return !hp.is_recr(il); }, nullptr, nullptr);
    auto & cells = const_cast<llama_kv_cells &>(kv.get_cells(0));
    const uint32_t middle = n_kv == 256 ? 64 : n_kv - 256;
    const std::vector<uint32_t> occupied = {1, 2, middle, middle + 1, middle + 2, n_kv - 2};
    for (size_t j = 0; j < occupied.size(); ++j) {
        cells.pos_set(occupied[j], j < 4 ? 261844 + j : 261900 + j - 4);
        cells.seq_add(occupied[j], j % 2);
    }
    cells.seq_add(occupied[2], 1); // shared prefix cell

    const uint32_t nt = equal ? 46 : 45;
    std::vector<llama_pos> pos(nt);
    std::vector<int32_t> n_seq_id(nt, 1);
    std::vector<llama_seq_id> ids(nt);
    std::vector<llama_seq_id *> seq_id(nt);
    llama_seq_id unique[] = {0, 1};
    for (uint32_t i = 0; i < nt; ++i) {
        ids[i] = interleaved ? i % 2 : i >= 23;
        seq_id[i] = &ids[i];
        pos[i] = 261890 + i % 23;
    }
    llama_ubatch ub = {};
    ub.n_tokens = nt;
    ub.n_seqs_unq = 2;
    ub.n_pos = 1;
    ub.pos = pos.data();
    ub.n_seq_id = n_seq_id.data();
    ub.seq_id = seq_id.data();
    ub.seq_id_unq = unique;

    std::vector<int32_t> rows;
    int64_t R, S;
    CHECK(!kv.get_kv_rows(ub, n_kv, rows, R, S)); // CPU caches retain their dense path

    // Exercise the device-only row producer using a host-owned buffer descriptor, without a device backend.
    ggml_tensor * k = kv.get_k_layer_raw(1);
    ggml_backend_buffer buffer = *k->buffer;
    ggml_backend_buffer_type buft = *buffer.buft;
    buft.iface.is_host = nullptr;
    buffer.buft = &buft;
    ggml_backend_buffer_t saved = k->buffer;
    k->buffer = &buffer;
    CHECK(kv.get_kv_rows(ub, n_kv, rows, R, S));
    CHECK(R == 256 && S == (equal && !interleaved ? 2 : 1));
    CHECK(rows.size() == size_t(R * S));

    ggml_init_params ip = {ggml_tensor_overhead(), nullptr, true};
    ggml_context_ptr mask_ctx(ggml_init(ip));
    ggml_tensor * mask = ggml_new_tensor_2d(mask_ctx.get(), GGML_TYPE_F16, n_kv, nt);
    ggml_backend_buffer_ptr mask_buf(ggml_backend_alloc_ctx_tensors_from_buft(mask_ctx.get(), ggml_backend_cpu_buffer_type()));
    CHECK(mask_buf);
    kv.set_input_kq_mask(mask, &ub, true);
    const auto * mask_data = static_cast<const ggml_fp16_t *>(mask->data);

    // Poison the empty cell aliased by the old in-place loads. Two of five layer payloads are non-finite.
    for (int layer = 0; layer < 5; ++layer) {
        std::vector<float> values(n_kv, 0.0f);
        values[0] = layer == 1 ? std::numeric_limits<float>::quiet_NaN() :
                    layer == 3 ? std::numeric_limits<float>::infinity() : 1.0f;
        for (auto j : occupied) { values[j] = float(j % 17 + 1); }
        for (uint32_t t = 0; t < nt; ++t) {
            const int64_t slice = S == 1 ? 0 : ids[t];
            double sum = 0.0, count = 0.0, ref = 0.0, n_ref = 0.0;
            bool padding = false;
            int32_t prev = -1;
            for (int64_t i = 0; i < R; ++i) {
                const int32_t row = rows[slice * R + i];
                CHECK(row < int32_t(n_kv));
                if (row < 0) {
                    padding = true;
                } else {
                    CHECK(!padding && row > prev && !cells.is_empty(row));
                    prev = row;
                }
                const bool live = row >= 0 && cells.seq_has(row, ids[t]) && cells.pos_get(row) <= pos[t];
                const float mv = row < 0 ? -INFINITY : ggml_fp16_to_fp32(mask_data[size_t(t) * n_kv + row]);
                CHECK((mv == 0.0f) == live);
                const float v = ggml_fattn_kv_row_load(values.data() + std::max(row, 0), row);
                sum += (live ? 1.0f : 0.0f) * v;
                count += live;
            }
            for (auto j : occupied) {
                if (cells.seq_has(j, ids[t]) && cells.pos_get(j) <= pos[t]) {
                    ref += values[j];
                    n_ref += 1.0;
                }
            }
            CHECK(padding && count == n_ref && n_ref > 0);
            CHECK(std::isfinite(sum) && std::abs(sum / count - ref / n_ref) < 1e-12);
        }
        if (layer == 1 || layer == 3) { CHECK(!std::isfinite(0.0f * values[0])); }
    }
    CHECK(rows.back() == -1);
    CHECK(rows[0] == 1);
    const int32_t key = kv.get_fa_rows_key();
    cells.seq_rm(occupied.back(), 1);
    CHECK(kv.get_kv_rows(ub, n_kv, rows, R, S));
    CHECK(kv.get_fa_rows_key() == key);
    CHECK(std::find(rows.begin(), rows.end(), occupied.back()) == rows.end());
    k->buffer = saved;
}

static void test_caps() {
    for (int cap : {0, 1, 3, 7, 20}) {
        for (uint32_t active : {0u, 1u, 2u, 3u, 4u, 5u, 8u}) {
            const int expected = cap > 0 && active >= 4 ? std::min(7, cap) : 7;
            CHECK(common_speculative_dflash_n_max(7, active, cap) == expected);
        }
    }
    CHECK(common_speculative_dflash_n_max(2, 4, 3) == 2);
    CHECK(ggml_fattn_kv_row_load<float>(nullptr, -1) == 0.0f);
    CHECK(ggml_fattn_kv_row_load<uint32_t>(nullptr, -1) == 0);
    const float bad = std::numeric_limits<float>::quiet_NaN();
    CHECK(std::isnan(ggml_fattn_kv_row_load(&bad, 0))); // valid rows are never sanitized
}

int main() {
    test_caps();
    for (uint32_t n_kv : {256u, 512u, 262144u, 268288u}) {
        test_rows(n_kv, false, false); // 45 tokens: one union list for unequal runs
        test_rows(n_kv, true, false);  // two sequence slices
        test_rows(n_kv, true, true);   // interleaved queries require a union
    }
    std::puts("unified KV rows and DFlash2 active-slot caps: OK (CPU only)");
    return 0;
}
