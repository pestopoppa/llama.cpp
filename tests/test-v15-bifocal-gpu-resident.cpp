#include "speculative-bifocal.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "llama-model.h"
#include "llama-kv-cache.h"
#include "llama-model-saver.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>

using residual = common_bifocal_anchor_residual;
using floats = std::vector<float>;

static float difference(const floats & a, const floats & b) {
    GGML_ASSERT(a.size() == b.size());
    float error = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        GGML_ASSERT(std::isfinite(a[i] - b[i]));
        error = std::max(error, std::abs(a[i] - b[i]));
    }
    return error;
}

static residual round_trip(const char * arch, int version, bool with_eps) {
    ggml_context_ptr ctx(ggml_init({ 2 << 20, nullptr, false }));
    gguf_context_ptr file(gguf_init_empty());
    gguf_set_val_str(file.get(), "general.architecture", arch);
    gguf_set_val_u32(file.get(), "bifocal.near_window", 8);
    gguf_set_val_u32(file.get(), "bifocal.far_slots", 6);
    gguf_set_val_u32(file.get(), "bifocal.refresh_stride", 4);
    gguf_set_val_u32(file.get(), "bifocal.n_kv_heads", 2);
    gguf_set_val_u32(file.get(), "bifocal.group", 2);
    gguf_set_val_u32(file.get(), "bifocal.head_dim", 256);
    gguf_set_val_u32(file.get(), "bifocal.target_layer", 0);
    gguf_set_val_f32(file.get(), "bifocal.attention_scale", 0.0625f);
    auto * a = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_BF16, 256, 256, 2);
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, 1024, 128);
    ggml_set_name(a, "bifocal.anchor.k_adapter");
    ggml_set_name(w, "bifocal.anchor.res_out");
    std::mt19937 gen(37);
    std::uniform_real_distribution<float> dist(-0.02f, 0.02f);
    for (auto * t : { a, w }) {
        for (int i = 0; i < ggml_nelements(t); ++i) {
            const float x = dist(gen) + (t == a && i % 256 == i / 256 % 256 ? 1.0f : 0.0f);
            static_cast<ggml_bf16_t *>(t->data)[i] = ggml_fp32_to_bf16(x);
        }
        gguf_add_tensor(file.get(), t);
    }
    floats alpha, slot;
    if (version == 2) {
        gguf_set_val_u32(file.get(), "bifocal.version", 2);
        if (with_eps) {
            gguf_set_val_f32(file.get(), "bifocal.res_norm_eps", 3e-6f);
        }
        for (int i = 0; i < 128; ++i) {
            alpha.push_back(0.125f + i / 1024.0f);
        }
        for (int j = 0; j < 16; ++j) {
            slot.push_back((j - 7.5f) * 0.125f);
        }
        for (auto * data : { &alpha, &slot }) {
            auto * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, data->size());
            ggml_set_name(t, data == &alpha ? "bifocal.anchor.alpha_gate" : "bifocal.anchor.slot_gate");
            std::copy(data->begin(), data->end(), ggml_get_data_f32(t));
            gguf_add_tensor(file.get(), t);
        }
    }
    const auto path = (std::filesystem::temp_directory_path() /
            ("bifocal-v2-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    GGML_ASSERT(gguf_write_to_file(file.get(), path.c_str(), false));
    auto r = residual::load_gguf(path);
    std::remove(path.c_str());
    GGML_ASSERT(r.version == version && r.res_norm_eps == (with_eps ? 3e-6f : 1e-6f));
    GGML_ASSERT(r.alpha_gate == alpha && r.slot_gate == slot);
    GGML_ASSERT(r.k_adapter.size() == 2 * 256 * 256 && r.res_out.size() == 128 * 1024);
    return r;
}

struct device {
    ggml_backend_ptr backend;
    const ggml_bifocal_ops * ops = nullptr;

    device() {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU &&
                    ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            auto reg = ggml_backend_dev_backend_reg(dev);
            auto get_ops = (ggml_backend_bifocal_get_ops_t)
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_bifocal_get_ops");
            if (get_ops && (ops = get_ops())) {
                backend.reset(ggml_backend_dev_init(dev, nullptr));
                GGML_ASSERT(backend && ops->debug_get_slots);
                return;
            }
        }
        std::puts("SKIP GPU subtests: no BIFOCAL backend");
    }
};

static void fwht(floats & data, int block) {
    for (size_t i = 0; i < data.size(); i += block) {
        for (int stride = 1; stride < block; stride *= 2) {
            for (int j = 0; j < block; ++j) {
                if (!(j & stride)) {
                    const float x = data[i + j], y = data[i + j + stride];
                    data[i + j] = x + y;
                    data[i + j + stride] = x - y;
                }
            }
        }
        for (int j = 0; j < block; ++j) {
            data[i + j] /= std::sqrt(float(block));
        }
    }
}

// Decode the actual bytes sent to the backend for the independent CPU reference.
static void pack_kv(ggml_tensor * t, floats & data, const std::vector<int32_t> & cells,
                    bool trans, int rotation, bool upload) {
    const size_t width = data.size() / cells.size();
    floats packed(data.size());
    for (size_t p = 0; p < cells.size(); ++p) {
        std::copy_n(data.data() + p * width, width, packed.data() + cells[p] * width);
    }
    if (trans) {
        floats tmp(packed.size());
        for (size_t i = 0; i < packed.size(); ++i) {
            tmp[i % width * cells.size() + i / width] = packed[i];
        }
        packed.swap(tmp);
    }
    if (t->type == GGML_TYPE_F32) {
        if (upload) {
            ggml_backend_tensor_set(t, packed.data(), 0, ggml_nbytes(t));
        }
    } else {
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        GGML_ASSERT(ggml_quantize_chunk(t->type, packed.data(), bytes.data(), 0, t->ne[1], t->ne[0], nullptr) == bytes.size());
        if (upload) {
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        }
        ggml_get_type_traits(t->type)->to_float(bytes.data(), packed.data(), packed.size());
    }
    for (size_t p = 0; p < cells.size(); ++p) {
        for (size_t j = 0; j < width; ++j) {
            data[p * width + j] = packed[trans ? j * cells.size() + cells[p] : cells[p] * width + j];
        }
    }
    if (rotation) {
        fwht(data, rotation);
    }
}

static floats reference(const residual & r, const float * anchor, const floats & k, const floats & v,
                        int length, const std::vector<int> & slots, int block) {
    const int kv = r.n_kv_heads * r.head_dim;
    floats fk, fv;
    for (int pos : slots) {
        fk.insert(fk.end(), k.begin() + pos * kv, k.begin() + (pos + 1) * kv);
        fv.insert(fv.end(), v.begin() + pos * kv, v.begin() + (pos + 1) * kv);
    }
    const float * near = k.data() + (length - r.near_window) * kv;
    floats out(size_t(block) * r.hidden), raw(r.hidden);
    r.apply_residual_slots(anchor, near, r.near_window, fk.data(), fv.data(), slots.size(), block, out.data());
    r.apply_residual(anchor, 1, near, r.near_window, fk.data(), fv.data(), slots.size(), raw.data());
    const double sq = std::inner_product(raw.begin(), raw.end(), raw.begin(), 0.0,
            std::plus<double>(), [](double a, double b) { return a * b; });
    for (int j = 0; j < block; ++j) {
        for (int m = 0; m < r.hidden; ++m) {
            const float x = out[j * r.hidden + m];
            if (r.version == 1) {
                GGML_ASSERT(x == raw[m]);
            } else {
                const double expected = raw[m] / std::sqrt(sq / r.hidden + r.res_norm_eps) *
                        std::tanh(double(r.alpha_gate[m])) * std::tanh(double(r.slot_gate[std::min<int>(j, r.slot_gate.size() - 1)]));
                GGML_ASSERT(std::abs(x - expected) < 1e-6 && (expected != 0 || x == 0));
            }
        }
    }
    return out;
}

struct fixture {
    floats q, k, v;
    std::vector<int> slots;
    floats expected;
    int block = 17;
    bool controlled = false;
};

static void exercise(const device & gpu, const residual & r, fixture f, ggml_type type, bool trans, bool rot) {
    const int kv = r.n_kv_heads * r.head_dim;
    const int width = kv * r.group;
    const int n = int(f.k.size() / kv);
    const int nq = int(f.q.size() / width);
    const int q0 = n - nq;
    const bool parity = !f.expected.empty();
    GGML_ASSERT(f.k.size() == f.v.size() && nq <= 64 && q0 >= 0);
    std::vector<int32_t> cells(n);
    std::iota(cells.begin(), cells.end(), 0);
    std::rotate(cells.begin(), cells.begin() + 5, cells.end());
    ggml_context_ptr ctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
    auto * k = ggml_new_tensor_2d(ctx.get(), type, kv, n);
    auto * v = ggml_new_tensor_2d(ctx.get(), type, trans ? n : kv, trans ? kv : n);
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, r.head_dim, r.n_kv_heads * r.group, nq);
    auto * dst = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, r.hidden, f.block + 2);
    auto backend = gpu.backend.get();
    auto * ops = gpu.ops;
    ggml_backend_buffer_ptr buf;
    const auto cfg = r.gpu_config(1);
    ggml_bifocal_gpu_state * state = nullptr;
    if (backend) {
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        GGML_ASSERT(buf);
        state = ops->create(backend, &cfg);
        GGML_ASSERT(state);
        ggml_backend_tensor_set(q, f.q.data(), 0, ggml_nbytes(q));
    }
    const ggml_bifocal_kv_view view = { k, v, trans, n, rot, rot, r.head_dim, 64 };
    pack_kv(k, f.k, cells, false, rot ? r.head_dim : 0, backend != nullptr);
    pack_kv(v, f.v, cells, trans, rot ? 64 : 0, backend != nullptr);
    std::vector<int32_t> rows(nq), ids(nq), ring(nq);
    std::iota(rows.begin(), rows.end(), 0);
    for (int i = 0; i < nq; ++i) {
        ring[i] = (i + 61) % cfg.q_ring_cap;
    }
    int prev_len = 0, prev_refresh = -1;
    std::vector<int> slots;
    const auto steps = parity ? std::vector<int>{ n } : std::vector<int>{ 8, 16, 19, 20, 16 };
    floats first;
    for (int length : steps) {
        const int refresh = length - length % r.refresh_stride;
        const bool zero = refresh <= r.near_window;
        const bool rollback = length < prev_len;
        const bool update = !zero && (rollback || refresh != prev_refresh);
        const int start = refresh - r.refresh_stride - q0;
        const int anchor = length - 1 - q0;
        if (update) {
            auto next = r.select_slots(f.q.data() + start * width, f.k.data(), refresh);
            if (parity) {
                GGML_ASSERT(next == f.slots);
            } else if (f.controlled) {
                const std::vector<int> initial = { 0, 1, 2, 3, 4, 5 };
                const std::vector<int> updated = { 0, 1, 2, 3, 8, 9 };
                GGML_ASSERT(next == (refresh == 16 ? initial : updated));
            }
            slots = std::move(next);
        }
        const auto expected = reference(r, f.q.data() + anchor * width, f.k, f.v, length, slots, f.block);
        if (parity) {
            const float err = difference(expected, f.expected);
            std::printf("S4 CPU T=%d max_abs_err=%.9g\n", n, err);
            GGML_ASSERT(err <= 1e-5f);
        }
        if (length == 16 && !parity) {
            if (rollback) {
                GGML_ASSERT(expected == first);
            } else {
                first = expected;
            }
        }
        if (backend) {
            if (rollback) {
                ops->reset_seq(state, 0);
                prev_len = 0;
            }
            if (!prev_len) {
                GGML_ASSERT(ops->capture_q_async(state, backend, q, rows.data(), ids.data(), ring.data(), nq));
            }
            if (!zero) {
                GGML_ASSERT(ops->update_cells_async(state, backend, 0, cells.data(), prev_len, length));
            }
            GGML_ASSERT(ops->compute_step_async(state, backend, 0, &view, zero, update, length, refresh,
                    ring.data() + start, update ? r.refresh_stride : 0, ring[anchor], dst, 1, f.block));
            ggml_backend_synchronize(backend);
            floats actual(expected.size());
            ggml_backend_tensor_get(dst, actual.data(), dst->nb[1], actual.size() * sizeof(float));
            const float err = difference(expected, actual);
            std::printf("GPU %s trans=%d rot=%d T=%d max_abs_err=%.9g\n", ggml_type_name(type), trans, rot, length, err);
            GGML_ASSERT(err <= 1e-5f);
            if (parity) {
                GGML_ASSERT(difference(actual, f.expected) <= 1e-5f);
            }
            if (zero || (r.version == 2 && r.alpha_gate.front() == 0.0f)) {
                GGML_ASSERT(std::all_of(actual.begin(), actual.end(), [](float x) { return x == 0.0f; }));
            }
            if (!zero) {
                std::vector<int32_t> selected(r.far_slots);
                const int count = ops->debug_get_slots(state, backend, 0, selected.data(), selected.size());
                GGML_ASSERT(count == int(slots.size()));
                selected.resize(count);
                GGML_ASSERT(selected == slots);
            }
        }
        prev_len = zero ? 0 : length;
        prev_refresh = refresh;
    }
    if (state) {
        ops->destroy(state);
    }
}

static void init_tensor(ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(strstr(t->name, "norm") ? 1.0f : 0.0f, 0.08f);
    std::vector<float> data(ggml_nelements(t));
    for (auto & x : data) {
        x = dist(gen);
    }
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr make_model(llm_arch arch) {
    gguf_context_ptr meta(gguf_init_empty());
    llama_model_saver ms(arch, meta.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, llm_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE, 32u);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL, "no_vocab");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH, 128u);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH, 64u);
    ms.add_kv(LLM_KV_BLOCK_COUNT, 1u);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, 128u);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, 2u);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, 2u);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    if (arch == LLM_ARCH_DFLASH) {
        ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE, 4u);
        ms.add_kv(LLM_KV_TARGET_HIDDEN_SIZE, 64u);
        int32_t layer = 0;
        gguf_set_arr_data(meta.get(), LLM_KV(arch)(LLM_KV_TARGET_LAYERS).c_str(), GGUF_TYPE_INT32, &layer, 1);
    }
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_init_from_user(meta.get(), init_tensor, nullptr, mp));
}

static void test_graph() {
    auto target = make_model(LLM_ARCH_LLAMA);
    auto draft = make_model(LLM_ARCH_DFLASH);
    GGML_ASSERT(target && draft);
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 2;
    llama_context_ptr tgt(llama_init_from_model(target.get(), cp));
    GGML_ASSERT(tgt && llama_bifocal_capture(tgt.get(), 0, 8, 2, 2, 32));
    llama_token tokens[] = {1, 2, 3, 4};
    auto batch = llama_batch_get_one(tokens, 4);
    GGML_ASSERT(llama_decode(tgt.get(), batch) == 0);
    auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(tgt.get()));
    std::vector<int32_t> cells;
    int32_t dirty;
    GGML_ASSERT(kv && kv->read_layer_pos_cells(0, 4, cells, dirty) && dirty == 0);
    GGML_ASSERT(kv->read_layer_pos_cells(0, 4, cells, dirty) && dirty == 4);
    cells[2] = -1;
    GGML_ASSERT(kv->read_layer_pos_cells(0, 4, cells, dirty) && dirty == 2);
    GGML_ASSERT(!kv->read_layer_pos_cells(0, 5, cells, dirty));
    GGML_ASSERT(kv->read_layer_pos_cells(0, 3, cells, dirty) && dirty == 0);
    GGML_ASSERT(kv->read_layer_pos_cells(0, 4, cells, dirty) && dirty == 3);
    std::vector<float> q(256), k(256), v(256);
    GGML_ASSERT(llama_bifocal_read_q(tgt.get(), 0, 0, 4, q.data(), q.size()));
    GGML_ASSERT(llama_bifocal_read_kv(tgt.get(), 0, 0, 4, k.data(), v.data(), k.size()));
    GGML_ASSERT(!llama_bifocal_read_kv(tgt.get(), 0, 0, 5, k.data(), v.data(), k.size()));
    residual small{2, 2, 2, 2, 1, 32, 0, 64, 0.125f, {}, {}, 1, 1e-6f, {}, {}};
    small.k_adapter.resize(2 * 32 * 32);
    small.res_out.resize(64 * 64);
    for (int i = 0; i < 64; ++i) {
        small.k_adapter[i * 32 + i % 32] = 1;
        small.res_out[i * 64 + i] = 1;
    }
    common_bifocal_anchor_residual::slot_cache cache;
    floats actual(64, 1), reference(64);
    GGML_ASSERT(!small.prepare_slots(tgt.get(), 0, 2, 1, cache, actual.data()) && actual == reference);
    GGML_ASSERT(small.prepare_slots(tgt.get(), 0, 4, 1, cache, actual.data()) && cache.refresh == 4);
    small.apply_residual(q.data() + 192, 1, k.data() + 128, 2, k.data(), v.data(), 2, reference.data());
    GGML_ASSERT(actual == reference && std::any_of(actual.begin(), actual.end(), [](float x) { return x != 0; }));
    auto next = llama_batch_get_one(tokens, 1);
    GGML_ASSERT(llama_decode(tgt.get(), next) == 0);
    GGML_ASSERT(kv->read_layer_pos_cells(0, 5, cells, dirty) && dirty == 4);
    GGML_ASSERT(small.prepare_slots(tgt.get(), 0, 5, 1, cache, actual.data()) && cache.refresh == 4);
    GGML_ASSERT(llama_bifocal_read_q(tgt.get(), 0, 4, 5, q.data(), q.size()));
    GGML_ASSERT(llama_bifocal_read_kv(tgt.get(), 0, 3, 5, k.data() + 128, nullptr, 128));
    small.apply_residual(q.data(), 1, k.data() + 128, 2, k.data(), v.data(), 2, reference.data());
    GGML_ASSERT(actual == reference);
    small.version = 2;
    small.alpha_gate.assign(64, 0.25f);
    small.slot_gate = { -0.5f, 0.0f, 0.5f };
    actual.resize(4 * 64);
    reference.resize(4 * 64);
    GGML_ASSERT(small.prepare_slots(tgt.get(), 0, 5, 4, cache, actual.data()));
    small.apply_residual_slots(q.data(), k.data() + 128, 2, k.data(), v.data(), 2, 4, reference.data());
    GGML_ASSERT(actual == reference && std::equal(actual.begin() + 128, actual.begin() + 192, actual.begin() + 192));

    std::vector<float> h;
    cp.cb_eval_user_data = &h;
    cp.cb_eval = [](ggml_tensor * t, bool ask, void * data) {
        if (strcmp(t->name, "result_norm") != 0) {
            return !ask;
        }
        if (!ask) {
            auto & hidden = *static_cast<std::vector<float> *>(data);
            hidden.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, hidden.data(), 0, ggml_nbytes(t));
        }
        return true;
    };
    cp.ctx_other = tgt.get();
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    llama_context_ptr ctx(llama_init_from_model(draft.get(), cp));
    GGML_ASSERT(ctx);
    const auto cfg = small.gpu_config(1);
    GGML_ASSERT(!llama_bifocal_gpu_attach(tgt.get(), ctx.get(), 0, &cfg));
    llama_set_causal_attn(ctx.get(), false);
    int8_t logits[] = {1, 1, 1, 1};
    batch.logits = logits;
    auto run = [&]() {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
        auto * data = llama_get_logits(ctx.get());
        GGML_ASSERT(data);
        return std::vector<float>(data, data + 4 * 32);
    };
    const auto base = run();
    GGML_ASSERT(h.size() == 256 && target->output && target->output->type == GGML_TYPE_F32);
    std::vector<float> head(32 * 64), row(4 * 64), expected(128);
    ggml_backend_tensor_get(target->output, head.data(), 0, head.size() * sizeof(float));
    for (int i = 0; i < 256; ++i) {
        row[i] = 0.01f * (i - 32);
    }
    for (int i = 0; i < 128; ++i) {
        double dot = 0;
        for (int j = 0; j < 64; ++j) {
            dot += (h[i / 32 * 64 + j] + row[i / 32 * 64 + j]) * head[i % 32 * 64 + j];
        }
        expected[i] = dot;
    }
    GGML_ASSERT(llama_set_dflash_bifocal_residual(ctx.get(), row.data(), 4, 64));
    const auto shifted = run();
    GGML_ASSERT(llama_set_dflash_bifocal_residual(ctx.get(), nullptr, 0, 0));
    const auto cleared = run();
    printf("DFlash logits max_abs_diff=%.9g cleared=%.9g\n", difference(shifted, expected), difference(base, cleared));
    GGML_ASSERT(difference(shifted, expected) <= 1e-4f && difference(base, shifted) > 1e-4f);
    GGML_ASSERT(memcmp(base.data(), cleared.data(), base.size() * sizeof(float)) == 0);
}

static void flatten(const nlohmann::json & data, floats & values) {
    if (data.is_array()) {
        for (const auto & item : data) {
            flatten(item, values);
        }
    } else {
        values.push_back(data.get<float>());
    }
}

static void parity_case(const device & gpu, residual & r, const nlohmann::json & data) {
    const int n = data.at("T");
    const int kv = r.n_kv_heads * r.head_dim;
    const int width = kv * r.group;
    GGML_ASSERT(data.at("n_kv") == r.n_kv_heads && data.at("group") == r.group && data.at("d") == r.head_dim);
    GGML_ASSERT(data.at("hidden") == r.hidden && data.at("near") == r.near_window &&
                data.at("refresh_stride") == r.refresh_stride && data.at("scale").get<float>() == r.attention_scale);
    r.far_slots = data.at("far");
    fixture f;
    f.block = data.at("B");
    f.slots = data.at("selected_slots").get<std::vector<int>>();
    flatten(data.at("q_recent"), f.q);
    flatten(data.at("k_all"), f.k);
    flatten(data.at("v_all"), f.v);
    flatten(data.at("alpha025_delta"), f.expected);
    floats anchor;
    flatten(data.at("q_anchor"), anchor);
    GGML_ASSERT(f.block > 0 && n > r.near_window && n % r.refresh_stride == 0 && r.far_slots > 0);
    GGML_ASSERT(f.q.size() == size_t(r.refresh_stride) * width && f.k.size() == size_t(n) * kv &&
                f.v.size() == f.k.size() && f.expected.size() == size_t(f.block) * r.hidden);
    GGML_ASSERT(anchor.size() == size_t(width) && std::equal(anchor.begin(), anchor.end(), f.q.end() - width));
    exercise(gpu, r, std::move(f), GGML_TYPE_F32, false, false);
}

int main() {
    llama_backend_init();
    test_graph();
    {
        const device gpu;
        const auto v1 = round_trip("dflash2-bifocal-anchor", 1, false);
        const auto v2 = round_trip("bifocal", 2, true);
        auto zero = round_trip("dflash2-bifocal-anchor", 2, false);
        std::fill(zero.alpha_gate.begin(), zero.alpha_gate.end(), 0.0f);
        fixture f;
        const int n = 20;
        f.k.resize(n * v2.head_dim * v2.n_kv_heads);
        f.v.resize(f.k.size());
        f.q.resize(f.k.size() * v2.group);
        std::mt19937 gen(991);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto * data : { &f.k, &f.v, &f.q }) {
            std::generate(data->begin(), data->end(), [&]() { return dist(gen); });
        }
        exercise(gpu, v1, f, GGML_TYPE_F16, false, false);
        exercise(gpu, zero, f, GGML_TYPE_F16, false, false);
        for (auto type : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
            exercise(gpu, v2, f, type, false, false);
        }
        exercise(gpu, v2, f, GGML_TYPE_F16, true, true);
        exercise(gpu, v2, f, GGML_TYPE_Q4_0, false, true);
        // The first refresh ties every position. The second keeps four cells and adds two.
        f.controlled = true;
        std::fill(f.k.begin(), f.k.end(), 0.0f);
        std::fill(f.q.begin(), f.q.end(), 0.0f);
        const int kv = v2.n_kv_heads * v2.head_dim;
        std::fill(f.k.begin() + 8 * kv, f.k.begin() + 10 * kv, 0.25f);
        std::fill(f.q.begin() + 16 * kv * v2.group, f.q.end(), 0.25f);
        exercise(gpu, v2, f, GGML_TYPE_F16, false, false);

        const char * json_path = std::getenv("BIFOCAL_V2_PARITY_JSON");
        const char * gguf_path = std::getenv("BIFOCAL_V2_PARITY_GGUF");
        if (json_path && gguf_path) {
            std::ifstream input(json_path);
            GGML_ASSERT(input);
            const auto data = nlohmann::json::parse(input);
            auto r = residual::load_gguf(gguf_path);
            GGML_ASSERT(r.version == 2);
            parity_case(gpu, r, data);
            if (data.contains("production")) {
                parity_case(gpu, r, data.at("production"));
            }
        }
    }
    llama_backend_free();
}
