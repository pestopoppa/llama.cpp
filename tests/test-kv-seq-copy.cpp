#include "../src/llama-kv-cache.h"
#include "../src/models/models.h"

#include <cstdio>

int main() {
    llama_model_llama model(llama_model_default_params());
    llama_hparams hparams{};
    llama_kv_cache cache(model, hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                        false, false, true, 16, 4, 1, 0, LLAMA_SWA_TYPE_NONE,
                        nullptr, {}, {}, {});
    auto & cells = const_cast<llama_kv_cells &>(cache.get_cells(0));
    cells.pos_set(0, 0);
    cells.seq_add(0, 0);
    cells.pos_set(1, 1);
    cells.seq_add(1, 2);

    for (int repeat = 0; repeat < 3; ++repeat) {
        cache.seq_cp(0, 1, -1, -1);
        if (cells.seq_n_cells(1) != 1 || cells.get_used() != 2 || cells.seq_has(1, 1)) {
            std::fprintf(stderr, "repeated seq_cp changed sequence membership counts\n");
            return 1;
        }
    }
    cache.seq_rm(1, -1, -1);
    if (cells.seq_n_cells(1) != 0 || cache.seq_pos_min(1) != -1) {
        std::fprintf(stderr, "seq_rm left stale sequence counts\n");
        return 1;
    }
    cache.seq_cp(0, 1, -1, -1);
    cache.seq_keep(1);
    cache.seq_add(1, -1, -1, 4);
    cache.seq_div(1, -1, -1, 2);
    if (cells.seq_n_cells(1) != 1 || cells.get_used() != 1 || cells.pos_get(0) != 2) {
        std::fprintf(stderr, "sequence operations changed cell counts\n");
        return 1;
    }
    cache.clear(false);
    if (cells.seq_n_cells(1) != 0 || cells.get_used() != 0) {
        std::fprintf(stderr, "clear left stale cell counts\n");
        return 1;
    }
    std::puts("test-kv-seq-copy: passed");
    return 0;
}
