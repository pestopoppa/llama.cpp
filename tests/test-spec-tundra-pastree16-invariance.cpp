#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "llama-dflash-select.h"
#include "llama-memory-hybrid.h"
#include "speculative-pastree16.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

static uint32_t ordered(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits >> 31 ? ~bits : bits ^ 0x80000000u;
}

struct diff {
    double max_abs = 0;
    uint32_t ulp = 0;

    void compare(float a, float b) {
        CHECK(std::isfinite(a) && std::isfinite(b));
        max_abs = std::max(max_abs, std::abs(double(a) - b));
        ulp = std::max(ulp, std::max(ordered(a), ordered(b)) - std::min(ordered(a), ordered(b)));
    }
};

static void compute(ggml_context * ctx, ggml_tensor * out, bool ref = false) {
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto plan = ggml_graph_plan(graph, 8, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    plan.use_ref = ref;
    CHECK(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
}

static bool widths(bool ref) {
    diff delta[3];
    int cases = 0;
    for (int d : {2048, 4096, 6656, 4099}) {
        std::vector<float> serial(3 * 16 * d);
        auto run = [&](int start, int n, int stride, bool save) {
            ggml_context_ptr ctx(ggml_init({size_t(6*n*d)*sizeof(float) + ggml_graph_overhead() + 16384, nullptr, false}));
            auto * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, d, n);
            auto * b = ggml_dup_tensor(ctx.get(), a);
            for (int j = 0; j < n; ++j) {
                const int r = (start + j*stride) % 16;
                for (int k = 0; k < d; ++k) {
                    const float x = float((k*137 + r*19) % 1021 - 510) / 17;
                    float left = x, right = x * 0.125f;
                    switch (r % 4) {
                        case 0: left = k % 2 ? 0.008f : 0.7f; right = 0; break;
                        case 1: right = -std::nextafter(x, 100.0f); break;
                        case 2: left = (k % 17 - 8)*std::numeric_limits<float>::denorm_min(); right = left; break;
                        case 3: right = k % 3 ? -x : 0.25f; break;
                    }
                    static_cast<float *>(a->data)[j*d+k] = left;
                    static_cast<float *>(b->data)[j*d+k] = right;
                }
            }
            auto * rms = ggml_rms_norm(ctx.get(), a, 1e-6f);
            auto * sum = ggml_add(ctx.get(), a, b);
            auto * fused = ggml_rms_norm(ctx.get(), sum, 1e-6f);
            compute(ctx.get(), ggml_add(ctx.get(), rms, fused), ref);
            ggml_tensor * outputs[] = { rms, sum, fused };
            for (int op = 0; op < 3; ++op) {
                for (int j = 0; j < n; ++j) {
                    const int r = (start + j*stride) % 16;
                    for (int k = 0; k < d; ++k) {
                        float & expected = serial[(op*16+r)*d+k];
                        const float got = static_cast<float *>(outputs[op]->data)[j*d+k];
                        if (save) {
                            expected = got;
                        } else {
                            delta[op].compare(got, expected);
                        }
                    }
                }
            }
        };
        for (int r = 0; r < 16; ++r) {
            run(r, 1, 1, true);
        }
        for (int n = 1; n <= 16; ++n) {
            for (int stride : {1, 7}) {
                run(0, n, stride, false);
                if (n > 8) {
                    run(0, 8, stride, false);
                    run(8, n-8, stride, false);
                }
                ++cases;
            }
        }
    }
    printf("%s widths=1..16 cases=%d RMS/Add/Add-RMS max_abs=%.9g/%.9g/%.9g ULP=%u/%u/%u\n",
           ref ? "reference" : "native", cases, delta[0].max_abs, delta[1].max_abs, delta[2].max_abs,
           delta[0].ulp, delta[1].ulp, delta[2].ulp);
    return !(delta[0].ulp || delta[1].ulp || delta[2].ulp);
}

using tree16 = common_pastree16;
constexpr int vocab = 64;
constexpr int window = 2048;
using scores = std::array<float, vocab>;

static llama_model_ptr model(bool swa) {
    gguf_context_ptr meta(gguf_init_empty());
    auto * g = meta.get();
    const std::string arch = swa ? "muse-glimmer" : "qwen35";
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    gguf_set_val_str(g, "tokenizer.ggml.model", "no_vocab");
    auto u32 = [&](const char * name, uint32_t v) { gguf_set_val_u32(g, (arch + "." + name).c_str(), v); };
    u32("vocab_size", vocab);
    u32("context_length", swa ? window + 256 : 256);
    u32("embedding_length", 64);
    u32("block_count", 2);
    u32("feed_forward_length", 128);
    u32("attention.head_count", 2);
    u32("attention.head_count_kv", 2);
    gguf_set_val_f32(g, (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    if (swa) {
        u32("attention.sliding_window", window);
        u32("attention.sliding_window_pattern", 2);
        gguf_set_val_f32(g, "muse-glimmer.logit_scale", 0.5f);
    } else {
        u32("full_attention_interval", 2);
        u32("ssm.conv_kernel", 4);
        u32("ssm.inner_size", 64);
        u32("ssm.state_size", 32);
        u32("ssm.time_step_rank", 2);
        u32("ssm.group_count", 2);
        const uint32_t rope[] = {8, 8, 8, 8};
        gguf_set_arr_data(g, "qwen35.rope.dimension_sections", GGUF_TYPE_UINT32, rope, 4);
    }
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.progress_callback = [](float, void *) { return true; };
    std::mt19937 rng(31);
    return llama_model_ptr(llama_model_init_from_user(g, [](ggml_tensor * t, void * data) {
        auto & gen = *static_cast<std::mt19937 *>(data);
        CHECK(t->type == GGML_TYPE_F32);
        std::vector<float> v(ggml_nelements(t));
        const float bias = strstr(t->name, "norm") ? 1.0f : 0.0f;
        for (auto & x : v) {
            x = bias + (int(gen() % 257) - 128) / 1024.0f;
        }
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }, &rng, mp));
}

static llama_context_ptr context(llama_model * m, ggml_type type) {
    llama_context_params p = llama_context_default_params();
    p.type_k = p.type_v = type;
    p.n_ctx = llama_model_n_swa(m) + 256;
    p.n_batch = p.n_ubatch = 32;
    p.n_threads = p.n_threads_batch = 8;
    p.n_rs_seq = llama_model_is_hybrid(m) ? 15 : 0;
    p.offload_kqv = false;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(m, p));
    CHECK(ctx);
    llama_set_rowexact(ctx.get(), true);
    auto * mem = llama_get_memory(ctx.get());
    auto check_kv = [type](llama_kv_cache * kv) {
        CHECK(kv && kv->type_k() == type && kv->type_v() == type);
    };
    if (auto * kv = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        check_kv(kv->get_base());
        check_kv(kv->get_swa());
    } else {
        auto * hybrid = dynamic_cast<llama_memory_hybrid *>(mem);
        CHECK(hybrid && llama_n_rs_seq(ctx.get()) == 15);
        check_kv(hybrid->get_mem_attn());
    }
    return ctx;
}

static scores step(llama_context * ctx, llama_token id) {
    CHECK(llama_decode(ctx, llama_batch_get_one(&id, 1)) == 0);
    scores row;
    memcpy(row.data(), llama_get_logits_ith(ctx, 0), sizeof(row));
    CHECK(std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }));
    CHECK(*std::max_element(row.begin(), row.end()) > *std::min_element(row.begin(), row.end()));
    return row;
}

static std::vector<uint8_t> state(llama_context * ctx) {
    std::vector<uint8_t> data(llama_state_seq_get_size(ctx, 0));
    CHECK(!data.empty() && llama_state_seq_get_data(ctx, data.data(), data.size(), 0) == data.size());
    return data;
}

static void parity(llama_model * m, ggml_type type, bool swa) {
    auto tree = context(m, type);
    auto serial = context(m, type);
    auto oracle = context(m, type);
    tree16 layout;
    tree16::columns parents;
    parents[0] = -1;
    for (int i = 1; i < 16; ++i) {
        parents[i] = std::max(0, i - 3);
    }
    CHECK(layout.init(parents));
    CHECK(llama_model_n_swa(m) == (swa ? window : 0));
    const int boundary = swa ? window : 8;
    for (int i = 0; i < boundary - 1; ++i) {
        step(serial.get(), (i + 1) % vocab);
    }
    for (int base : {boundary - 1, boundary, boundary + 1}) {
        const auto prefix = state(serial.get());
        auto restore = [&](llama_context * ctx) {
            llama_memory_clear(llama_get_memory(ctx), true);
            CHECK(llama_state_seq_set_data(ctx, prefix.data(), prefix.size(), 0) == prefix.size());
        };
        const int stop = base == boundary - 1 ? 0 : base == boundary ? 3 : 5;
        llama_token id = 31;
        tree16::tokens ids;
        for (int i = 0; i < 16; ++i) {
            ids[i] = i + 17;
        }
        ids[0] = id;
        for (int depth = 1; depth <= 6; ++depth) {
            const auto row = step(serial.get(), id);
            id = llama_token(std::max_element(row.begin(), row.end()) - row.begin());
            if (depth <= 5) {
                for (int arm = 0; arm < 3; ++arm) {
                    ids[1 + (depth-1)*3 + arm] = (id + arm + (depth > stop)) % vocab;
                }
            }
            if (depth > stop) {
                break;
            }
        }
        const auto accepted = state(serial.get());
        const auto next = step(serial.get(), id);
        for (int perm = 0; perm < 2; ++perm) {
            if (perm) {
                for (int i = 1; i < 16; i += 3) {
                    std::swap(ids[i], ids[i+2]);
                }
            }
            restore(tree.get());
            CHECK(layout.verify(tree.get(), 0, base, ids));
            for (int col = 0; col < 16; ++col) {
                restore(oracle.get());
                tree16::columns path;
                const int n = layout.path(col, path);
                scores expected;
                for (int j = 0; j < n; ++j) {
                    expected = step(oracle.get(), ids[path[j]]);
                }
                const auto * got = llama_get_logits_ith(tree.get(), col);
                if (!got || memcmp(expected.data(), got, sizeof(expected))) {
                    fprintf(stderr, "logits mismatch type=%s base=%d perm=%d col=%d\n",
                            ggml_type_name(type), base, perm, col);
                    std::exit(1);
                }
            }
            llama_token bonus;
            const int leaf = layout.greedy_leaf(tree.get(), ids, bonus);
            CHECK(leaf == (stop ? 1 + (stop-1)*3 + 2*perm : 0) && bonus == id);
            auto * mem = llama_get_memory(tree.get());
            CHECK(!layout.commit(mem, 0, -1));
            CHECK(layout.commit(mem, 0, leaf));
            CHECK(llama_memory_seq_pos_max(mem, 0) == base + stop);
            std::vector<uint8_t> packed;
            CHECK(tree16::compact(tree.get(), 0, packed));
            if (packed != accepted) {
                const auto at = std::mismatch(packed.begin(), packed.end(), accepted.begin(), accepted.end());
                fprintf(stderr, "state mismatch type=%s base=%d perm=%d byte=%zu size=%zu expected=%zu\n",
                        ggml_type_name(type), base, perm, size_t(at.first-packed.begin()), packed.size(), accepted.size());
                std::exit(1);
            }
            CHECK(state(tree.get()) == accepted);
            const auto actual = step(tree.get(), bonus);
            CHECK(memcmp(actual.data(), next.data(), sizeof(next)) == 0);
            CHECK(state(tree.get()) == state(serial.get()));
        }
        restore(serial.get());
        step(serial.get(), (base + 1) % vocab);
    }
    // A chain may be lowered to ordinary decode. Reject its suffix through
    // the same public helper and check that rollback selects the right state.
    for (int i = 0; i < 16; ++i) {
        parents[i] = i - 1;
    }
    CHECK(layout.init(parents));
    llama_memory_clear(llama_get_memory(tree.get()), true);
    llama_memory_clear(llama_get_memory(serial.get()), true);
    tree16::tokens chain;
    for (int i = 0; i < 16; ++i) {
        chain[i] = i + 2;
    }
    CHECK(layout.verify(tree.get(), 0, 0, chain));
    for (int i = 0; i < 6; ++i) {
        step(serial.get(), chain[i]);
    }
    CHECK(layout.commit(llama_get_memory(tree.get()), 0, 5));
    CHECK(state(tree.get()) == state(serial.get()));
    printf("%s %s parity=6/6 chain=1/1 logits=96/96\n", swa ? "SWA-2048" : "hybrid", ggml_type_name(type));
}

static void masks() {
    tree16 layout;
    tree16::columns parents;
    for (int i = 0; i < 16; ++i) {
        parents[i] = i - 1;
    }
    CHECK(layout.init(parents) && layout.ancestor_mask[15] == 0xffff);
    parents[0] = 0;
    CHECK(!layout.init(parents));
    parents[0] = -1;
    for (int bad : {-2, -1, 7, 16}) {
        parents[7] = bad;
        CHECK(!layout.init(parents));
    }
    for (int i = 1; i < 16; ++i) {
        parents[i] = (i - 1) / 2;
    }
    CHECK(layout.init(parents));
    for (int q = 0; q < 16; ++q) {
        int depth = 0;
        for (int k = q; k != 0; k = parents[k]) {
            ++depth;
        }
        CHECK(layout.depth[q] == depth);
        for (int w : {0, 1, 3, 8}) {
            for (int key = -9; key < 16; ++key) {
                bool expected = key < 0 && (!w || depth - key < w);
                int distance = 0;
                for (int k = q; k >= 0 && (!w || distance < w); k = parents[k], ++distance) {
                    expected |= k == key;
                }
                CHECK(layout.visible(q, key, w) == expected);
            }
        }
    }
}

// Reuse the same graph with alternating predecessors, tied scores and independent blocks.
static void selector() {
    constexpr int k = 16, block = 8, stride = k*(k+1), blocks = 2;
    ggml_context_ptr ctx(ggml_init({2*1024*1024, nullptr, false}));
    auto * lattice = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, stride, block*blocks);
    auto * chain = llama_dflash2_dev_select(ctx.get(), lattice, k, block, blocks);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, chain);
    for (int pass = 0; pass < 8; ++pass) {
        float * data = static_cast<float *>(lattice->data);
        std::fill_n(data, ggml_nelements(lattice), 0.0f);
        for (int b = 0; b < blocks; ++b) {
            for (int i = 1; i < block; ++i) {
                float * row = data + (b*block+i)*stride;
                for (int j = 0; j < k; ++j) {
                    row[j] = float((b*block+i)*k+j);
                    row[k + j*k + (pass+b+j+i)%k] = pass % 2 ? 3.0f : 0.0f;
                }
            }
        }
        CHECK(ggml_graph_compute_with_ctx(ctx.get(), graph, 8) == GGML_STATUS_SUCCESS);
        for (int b = 0; b < blocks; ++b) {
            const float * rows = data + b*block*stride;
            int pred = 0;
            for (int i = 1; i < block; ++i) {
                pred = pass % 2 ? (pass+b+pred+i)%k : 0;
                CHECK(static_cast<float *>(chain->data)[b*(block-1)+i-1] == rows[i*stride+pred]);
            }
            auto paths = common_dtree_build_greedy(block-1, k, [&](int j, int prev) {
                return rows + (j+1)*stride + k + prev*k;
            }, tree16::width, false);
            for (auto & path : paths) {
                for (size_t j = 0; j < path.size(); ++j) {
                    path[j] = llama_token(rows[(j+1)*stride + path[j]]);
                }
            }
            tree16 layout;
            tree16::tokens ids;
            CHECK(layout.init(common_dtree_flatten(0, paths), ids));
            CHECK(ids[1] == static_cast<float *>(chain->data)[b*(block-1)]);
            CHECK(layout.depth[15] < block);
        }
    }
    printf("DFlash2 graph replay and tree selection=16/16\n");
}

static void embedding(int d, int vocab_size, size_t row, size_t packed, size_t saved, size_t workspace128) {
    ggml_context_ptr meta(ggml_init({16384, nullptr, true}));
    auto * table = ggml_new_tensor_2d(meta.get(), GGML_TYPE_Q4_K, d, vocab_size);
    auto * bf16 = ggml_new_tensor_2d(meta.get(), GGML_TYPE_BF16, d, vocab_size);
    CHECK(ggml_blck_size(table->type) == 256 && ggml_type_size(table->type) == 144);
    CHECK(table->nb[1] == row && ggml_nbytes(table) == packed);
    CHECK(ggml_nbytes(bf16) - packed == saved);
    for (int n : {1, 16, 128}) {
        auto * ids = ggml_new_tensor_1d(meta.get(), GGML_TYPE_I32, n);
        auto * rows = ggml_get_rows(meta.get(), table, ids);
        CHECK(rows->src[0] == table && rows->type == GGML_TYPE_F32);
        CHECK(ggml_nbytes(rows) == workspace128/128*n && ggml_nbytes(ids) == sizeof(int32_t)*n);
        CHECK(ggml_nbytes(ggml_get_rows(meta.get(), bf16, ids)) == ggml_nbytes(rows));
    }

    // Exercise the real gather on a small packed table, including repeated, out-of-order IDs.
    ggml_context_ptr ctx(ggml_init({4*1024*1024, nullptr, false}));
    auto * sample = ggml_new_tensor_2d(ctx.get(), table->type, d, 17);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 128);
    auto * rows = ggml_get_rows(ctx.get(), sample, ids);
    std::vector<float> input(17*d);
    for (int i = 0; i < 17*d; ++i) {
        input[i] = float(i%101 - 50) / 32;
    }
    CHECK(ggml_quantize_chunk(table->type, input.data(), sample->data, 0, 17, d, nullptr) == 17*row);
    auto * index = static_cast<int32_t *>(ids->data);
    for (int i = 0; i < 128; ++i) {
        index[i] = (16 + 7*i) % 17;
    }
    compute(ctx.get(), rows);
    std::vector<float> expected(d);
    for (int i = 0; i < 128; ++i) {
        ggml_get_type_traits(table->type)->to_float(static_cast<char *>(sample->data) + row*index[i], expected.data(), d);
        CHECK(memcmp(expected.data(), static_cast<float *>(rows->data) + d*i, d*sizeof(float)) == 0);
    }
    printf("Q4_K %dx%d row=%zu packed=%zu saved=%zu read16=%zu F32_ubatch128=%zu + 512 ID bytes\n",
           d, vocab_size, row, packed, saved, 16*row, workspace128);
}

static void accounting() {
    embedding(2048, 248320, 1152, 286064640, 731054080, 1048576);
    embedding(6656, 202048, 3744, 756467712, 1933195264, 3407872);
    CHECK(ggml_row_size(GGML_TYPE_Q8_0, 2048)*248320 == 540344320);

    // Qwen4-35B-A3B: one F32 HC residual, ten attention layers, F16 KV and
    // indexer keys, one F32 pooled key per four cells. Capacity, not peak memory.
    const size_t n = tree16::width;
    const size_t hc = n*4*ggml_row_size(GGML_TYPE_F32, 2048);
    const size_t kv = n*10*2*ggml_row_size(GGML_TYPE_F16, 2*256);
    const size_t idx = n*10*ggml_row_size(GGML_TYPE_F16, 128);
    const size_t pooled = n/4*10*ggml_row_size(GGML_TYPE_F32, 128);
    const size_t bytes = hc + kv + idx + pooled + sizeof(tree16);
    CHECK(sizeof(tree16) == 160 && bytes == 913568);

    // Separate preallocated rollback slots: 30 GDN and conv histories, one PLE history.
    const size_t gdn = 128*4096, conv = 3*(4096 + 2*16*128), ple = 3*3*4*2048;
    const size_t snapshots = (n-1)*(30*(gdn + conv) + ple)*sizeof(float);
    CHECK(snapshots == 992378880);
    printf("Qwen4 tree payload=%zu (%.6f MiB), separate F32 rollback slots=%zu\n", bytes, bytes/1048576.0, snapshots);
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    CHECK(_putenv_s(name, value) == 0);
#else
    CHECK(setenv(name, value, 1) == 0);
#endif
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    set_env("GGML_CPU_RMS_FIXED_ORDER", "1");
    set_env("GGML_CPU_ADD_RMS_NORM_FUSE", "1");
    set_env("GGML_ROWEXACT_N", "16");
    // The serial conv/L2 fusion does not apply to parent-indexed convolution.
    set_env("GGML_CPU_GDN_CONV_L2_FUSE", "0");
    // Split-KV partitions by the live extent of the entire batch. At the SWA
    // boundary that changes the partial reductions for the same logical row.
    set_env("GGML_FA_SPLIT_KV", "0");
    set_env("GGML_CPU_FA_SPLIT_KV", "0");
    llama_log_set([](ggml_log_level level, const char * msg, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(msg, stderr);
        }
    }, nullptr);
    llama_backend_init();
    printf("AVX512=%d fixed_order=1 rowexact=16 split_kv=0 gdn_conv_l2_fuse=0\n", ggml_cpu_has_avx512());
    CHECK(widths(false) && widths(true));
    masks();
    selector();
    accounting();
    for (bool swa : {false, true}) {
        auto m = model(swa);
        CHECK(m);
        for (auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            parity(m.get(), type, swa);
        }
    }
    llama_backend_free();
    printf("PASS\n");
}
