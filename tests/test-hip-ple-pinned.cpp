// LLAMA_PLE_PINNED: (a) default-off placement is unchanged, (b) GET_ROWS from ROCm_MappedHost matches HBM bit for bit.
// Everything GPU-related is looked up through the backend registry and skipped without a ROCm device.

#include "../src/llama-hparams.h"
#include "../src/llama-model-loader.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static const int64_t N_EMBD = 128;
static const int64_t N_ROWS = 4096;
static const char *  NAME   = "per_layer_token_embd.weight";

static std::vector<uint8_t> make_table(ggml_type type) {
    std::vector<float> f(N_EMBD*N_ROWS);
    for (size_t i = 0; i < f.size(); i++) {
        f[i] = std::sin(0.37f*(float) i) * (1.0f + (float) (i % 7));
    }
    std::vector<uint8_t> out(ggml_row_size(type, N_EMBD)*N_ROWS);
    if (type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t *) out.data(), f.size());
    } else {
        ggml_quantize_chunk(type, f.data(), out.data(), 0, N_ROWS, N_EMBD, nullptr);
    }
    return out;
}

// runs the real loader on a one-tensor GGUF, checks the loaded bytes and returns the chosen buffer type name
static std::string load_placement(ggml_type type, const char * env, ggml_backend_dev_t gpu, bool * lazy) {
    if (env) {
        setenv("LLAMA_PLE_PINNED", env, 1);
    } else {
        unsetenv("LLAMA_PLE_PINNED");
    }

    const std::string path = std::string("test-hip-ple-pinned-") + ggml_type_name(type) + ".gguf";
    std::vector<uint8_t> data = make_table(type);
    {
        ggml_context_ptr ctx{ggml_init({ggml_tensor_overhead()*2, nullptr, true})};
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), type, N_EMBD, N_ROWS);
        ggml_set_name(t, NAME);
        t->data = data.data();
        gguf_context_ptr g{gguf_init_empty()};
        gguf_set_val_str(g.get(), "general.architecture", "qwen4exp");
        gguf_add_tensor(g.get(), t);
        CHECK(gguf_write_to_file(g.get(), path.c_str(), false));
    }

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu);
    const buft_list_t cpu_list = {{cpu, ggml_backend_dev_buffer_type(cpu)}};
    buft_list_t list = cpu_list;
    if (gpu) {
        list.insert(list.begin(), {gpu, ggml_backend_dev_buffer_type(gpu)});
    }

    std::string name;
    {
        std::vector<std::string> splits;
        llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr, true, false, false, false, false, nullptr, nullptr);
        ml.tensor_read_lazy = LLAMA_TENSOR_READ_LAZY_ON;

        llama_hparams hparams = {};
        ggml_tensor * t = ml.create_tensor(hparams, &cpu_list, &list, &list, nullptr,
                LLM_TN(ml.get_arch())(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), {N_EMBD, N_ROWS},
                llama_model_loader::TENSOR_READ_LAZY);
        CHECK(t && ml.ctx_map.size() == 1);

        ggml_backend_buffer_type_t buft = ml.ctx_map.begin()->first;
        ggml_context * ctx = ml.ctx_map.begin()->second.get();
        name  = ggml_backend_buft_name(buft);
        *lazy = !ml.lazy_tensor_ranges.empty();

        ml.init_mappings(false);
        ggml_backend_buffer_ptr buf{ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)};
        CHECK(buf);
        llama_buf_map bufs;
        bufs.emplace(0, buf.get());
        CHECK(ml.load_all_data(ctx, bufs, nullptr, nullptr, nullptr));

        std::vector<uint8_t> got(data.size());
        ggml_backend_tensor_get(t, got.data(), 0, got.size());
        CHECK(got == data);
    }
    remove(path.c_str());
    return name;
}

static void test_get_rows(ggml_type type, ggml_backend_dev_t gpu, ggml_backend_buffer_type_t mapped) {
    const std::vector<uint8_t> data = make_table(type);
    // all ids fit the half-size views; the views reach the last table row
    std::vector<int32_t> ids = {0, (int32_t) N_ROWS/2 - 1, 7, 7};
    for (int i = 0; i < 252; i++) {
        ids.push_back((i*2654435761u) % (N_ROWS/2));
    }

    ggml_init_params ip = {ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true};
    ggml_context_ptr ctx_map{ggml_init(ip)}, ctx_hbm{ggml_init(ip)}, ctx{ggml_init(ip)};

    // the first tensor gives the mapped table a non-zero offset from the buffer base
    ggml_tensor * pad   = ggml_new_tensor_1d(ctx_map.get(), GGML_TYPE_I32, 100);
    ggml_tensor * t_map = ggml_new_tensor_2d(ctx_map.get(), type, N_EMBD, N_ROWS);
    ggml_tensor * t_hbm = ggml_new_tensor_2d(ctx_hbm.get(), type, N_EMBD, N_ROWS);
    ggml_tensor * rows  = ggml_new_tensor_1d(ctx_hbm.get(), GGML_TYPE_I32, ids.size());

    // ... and the view a non-zero offset from the table
    const size_t half = t_map->nb[1]*(N_ROWS/2);
    ggml_tensor * a = ggml_get_rows(ctx.get(), t_map, rows);
    ggml_tensor * b = ggml_get_rows(ctx.get(), t_hbm, rows);
    ggml_tensor * c = ggml_get_rows(ctx.get(), ggml_view_2d(ctx.get(), t_map, N_EMBD, N_ROWS/2, t_map->nb[1], half), rows);
    ggml_tensor * d = ggml_get_rows(ctx.get(), ggml_view_2d(ctx.get(), t_hbm, N_EMBD, N_ROWS/2, t_hbm->nb[1], half), rows);

    ggml_backend_buffer_ptr buf_map{ggml_backend_alloc_ctx_tensors_from_buft(ctx_map.get(), mapped)};
    CHECK(buf_map);
    CHECK(ggml_backend_buffer_is_host(buf_map.get()));

    ggml_backend_t backend = ggml_backend_dev_init(gpu, nullptr);
    CHECK(backend);
    ggml_backend_buffer_ptr buf_hbm{ggml_backend_alloc_ctx_tensors(ctx_hbm.get(), backend)};
    ggml_backend_buffer_ptr buf_out{ggml_backend_alloc_ctx_tensors(ctx.get(), backend)};
    CHECK(buf_hbm && buf_out);

    ggml_backend_tensor_set(t_map, data.data(), 0, data.size());
    ggml_backend_tensor_set(t_hbm, data.data(), 0, data.size());
    ggml_backend_tensor_set(rows, ids.data(), 0, ggml_nbytes(rows));

    // only GET_ROWS src0 may live in mapped memory
    CHECK(ggml_backend_dev_supports_buft(gpu, mapped));
    CHECK(ggml_backend_dev_supports_op(gpu, a));
    CHECK(ggml_backend_dev_supports_op(gpu, c));
    ggml_tensor * bad_src1 = ggml_get_rows(ctx.get(), t_hbm, ggml_view_1d(ctx.get(), pad, 4, 0));
    CHECK(!ggml_backend_dev_supports_op(gpu, bad_src1));
    if (type == GGML_TYPE_BF16) {
        CHECK(!ggml_backend_dev_supports_op(gpu, ggml_cast(ctx.get(), t_map, GGML_TYPE_F32)));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    for (ggml_tensor * t : {a, b, c, d}) {
        ggml_build_forward_expand(gf, t);
    }
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    auto get = [](ggml_tensor * t) {
        std::vector<uint8_t> v(ggml_nbytes(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size());
        return v;
    };
    CHECK(get(a) == get(b));
    CHECK(get(c) == get(d));
    ggml_backend_free(backend);
    printf("OK   GET_ROWS %s: mapped == HBM (table and offset view)\n", ggml_type_name(type));
}

int main() {
    ggml_backend_dev_t gpu = nullptr;
    ggml_backend_buffer_type_t mapped = nullptr;
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("ROCm");
    if (reg && ggml_backend_reg_dev_count(reg) > 0) {
        gpu = ggml_backend_reg_dev_get(reg, 0);
        auto * fn = (ggml_backend_buffer_type_t (*)(void))
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mapped_host_buffer_type");
        mapped = fn ? fn() : nullptr;
        CHECK(mapped);
    }

    for (ggml_type type : {GGML_TYPE_IQ4_NL, GGML_TYPE_BF16}) {
        bool lazy_unset, lazy_zero, lazy_one;
        const std::string unset = load_placement(type, nullptr, gpu, &lazy_unset);
        const std::string zero  = load_placement(type, "0",     gpu, &lazy_zero);
        const std::string one   = load_placement(type, "1",     gpu, &lazy_one);
        CHECK(unset == zero && lazy_unset == lazy_zero);
        CHECK(unset.find("MappedHost") == std::string::npos);
        if (gpu) {
            CHECK(one == "ROCm_MappedHost" && !lazy_one);
        } else {
            CHECK(one == unset && lazy_one == lazy_unset);
        }
        printf("OK   placement %s: default=%s, LLAMA_PLE_PINNED=1 -> %s\n", ggml_type_name(type), unset.c_str(), one.c_str());
    }

    if (!gpu) {
        printf("SKIP no ROCm device visible: mapped-host GET_ROWS parity not run\n");
        return 0;
    }
    for (ggml_type type : {GGML_TYPE_IQ4_NL, GGML_TYPE_BF16}) {
        test_get_rows(type, gpu, mapped);
    }
    return 0;
}
