#include "llama-kv-cache.h"
#include "ggml-bifocal-ops.h"
#include "llama-kv-block-observer.h"
#include "llama-kv-rot-plan.h"
#include "llama-kv-prev-tokens.h"
#include "llama-kvq-kmean.h"
#include "llama-kv-oarskv.h"
#include "ggml-oarskv.h"
#include "llama-kv-find-slot-bitmap.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <atomic>
#include <algorithm>
#include <cstdlib>
#include <array>
#include <cassert>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#ifdef __linux__
#include <unistd.h>
#endif

static thread_local bool kpf30_target_scoped = false;

void llama_kpf30_target_scope(bool enabled) {
    kpf30_target_scoped = enabled;
}

static int kv_env(const char * name) {
    const char * value = getenv(name);
    return value ? atoi(value) : 0;
}

static bool kv_seq_rm_fast_enabled() {
    static std::atomic<int> enabled {-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = std::getenv("LLAMA_KV_SEQ_RM_FAST");
        value = (env == nullptr || std::strcmp(env, "0") != 0) ? 1 : 0;
        enabled.store(value, std::memory_order_relaxed);
    }
    return value == 1;
}

// OPT-215: keep recent-cell tracking alive across ring overwrites / seq_rm(-1) and serve
// partial (mid-range) rollbacks from it; falls back to the exact full scan otherwise
static bool kv_fast_rollback_enabled() {
    static std::atomic<int> enabled {-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = std::getenv("LLAMA_KV_FAST_ROLLBACK");
        value = (env == nullptr || std::strcmp(env, "0") != 0) ? 1 : 0;
        enabled.store(value, std::memory_order_relaxed);
    }
    return value == 1;
}

static bool kv_kshift_fast_enabled() {
    static std::atomic<int> enabled {-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = std::getenv("LLAMA_KV_KSHIFT_FAST");
        value = (env == nullptr || std::strcmp(env, "0") != 0) ? 1 : 0;
        enabled.store(value, std::memory_order_relaxed);
    }
    return value == 1;
}

// OPT-284: for a single ubatch, prepare() only needs the find_slot() result on the current state.
// The backup/apply/restore simulation cannot influence it (nothing is placed before the one find_slot),
// and every non-restored simulation side effect (SWA purge, tree_cells, host-mirror marks) is redone
// identically by the real apply_ubatch() of the same (sinfo, ubatch). recent_cells is still cleared.
static bool kv_single_ubatch_plan_enabled() {
    static std::atomic<int> enabled {-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = std::getenv("LLAMA_KV_SINGLE_UBATCH_PLAN");
        value = (env == nullptr || std::strcmp(env, "0") != 0) ? 1 : 0;
        enabled.store(value, std::memory_order_relaxed);
    }
    return value == 1;
}

// OPT-287: write gathered idx/mask/rel_pos directly into host tensors in one fused pass
static bool kv_pos_gather_host_direct_enabled() {
    static std::atomic<int> enabled {-1};
    int value = enabled.load(std::memory_order_relaxed);
    if (value < 0) {
        const char * env = std::getenv("LLAMA_KV_POS_GATHER_HOST_DIRECT");
        value = (env == nullptr || std::strcmp(env, "0") != 0) ? 1 : 0;
        enabled.store(value, std::memory_order_relaxed);
    }
    return value == 1;
}

static bool kv_pos_gather_host_writable(const ggml_tensor * tensor, ggml_type type, int64_t rows, int64_t columns) {
    if (tensor->type != type || tensor->ne[0] != rows || tensor->ne[1] != columns ||
        tensor->ne[2] != 1 || tensor->ne[3] != 1 || !ggml_is_contiguous(tensor) ||
        !tensor->data || !tensor->buffer ||
        (tensor->view_src && tensor->view_src->buffer != tensor->buffer) ||
        !ggml_backend_buffer_is_host(tensor->buffer)) {
        return false;
    }

    const auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
    // Host-backed meta buffers still use synthetic tensor addresses.
    if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META) {
        return false;
    }

    const size_t size = ggml_backend_buffer_get_size(tensor->buffer);
    if (size == 0) {
        return false;
    }
    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(tensor->buffer);
    const uintptr_t data = (uintptr_t) tensor->data;
    return base != 0 && data >= base && data % ggml_type_size(type) == 0 &&
        data - base <= size && ggml_nbytes(tensor) <= size - (data - base);
}

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
        const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
             const char *   name_tag) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_pad(n_pad), n_swa(n_swa), swa_type(swa_type),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    GGML_ASSERT(kv_size % n_pad == 0);

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t((2u*(1 + n_stream) + 2u)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> kmean_ctx_map;
    auto kmean_ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = kmean_ctx_map.find(buft);
        if (it == kmean_ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t((2u*n_layer + 1u)*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            kmean_ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    // RF6-E: opt-in per-head contiguous KV layout (LLAMA_KV_HEAD_MAJOR=1, default 0)
    if (other) {
        // shared layers alias the source cache's tensors -> must use the source layout
        head_major = other->head_major;
    } else if (const char * hm_env = getenv("LLAMA_KV_HEAD_MAJOR"); hm_env && atoi(hm_env) != 0) {
        const char * why = nullptr;
        if (v_trans) {
            why = "V cache is transposed (flash attention off)";
        } else if (n_stream != 1) {
            why = "non-unified KV cache (n_stream > 1)";
        } else if (is_mla) {
            why = "MLA KV cache";
        } else {
            for (uint32_t il = 0; il < hparams.n_layer_all && !why; ++il) {
                if (!hparams.has_kv(il)) {
                    continue;
                }
                if ((uint64_t) hparams.n_embd_head_k(il)*hparams.n_head_kv(il) != hparams.n_embd_k_gqa(il) ||
                    (uint64_t) hparams.n_embd_head_v(il)*hparams.n_head_kv(il) != hparams.n_embd_v_gqa(il)) {
                    why = "n_embd_head*n_head_kv != n_embd_gqa for some layer";
                }
            }
        }
        if (why) {
            LLAMA_LOG_WARN("%s: LLAMA_KV_HEAD_MAJOR=1 ignored: %s\n", __func__, why);
        } else {
            head_major = true;
            LLAMA_LOG_INFO("%s: LLAMA_KV_HEAD_MAJOR=1 per-head contiguous KV cache enabled\n", __func__);
        }
    }

    // KVQ-KMEAN-STATIC-SUB-1: strictly opt-in static per-channel post-RoPE K-mean subtraction (LLAMA_KVQ_KMEAN_FILE).
    // When unset/empty, zero I/O, zero allocations, zero graph changes.
    llama_kvq_kmean_table kmean_tbl;
    bool                  kmean_active = false;
    const float           kmean_eff_softcap = hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f;
    uint32_t              kmean_full_attn_total = 0;
    uint32_t              kmean_layers_applied  = 0;
    uint32_t              kmean_layers_sinks    = 0;
    if (const char * kmean_path = llama_kvq_kmean_env_path(getenv("LLAMA_KVQ_KMEAN_FILE"))) {
        if (is_mla) {
            LLAMA_LOG_WARN("llama_kvq_kmean: disabled for MLA cache (path='%s')\n", kmean_path);
        } else if (kmean_eff_softcap != 0.0f) {
            LLAMA_LOG_WARN("llama_kvq_kmean: disabled for model with logit_softcap=%.4f (softmax shift-invariance requires softcap=0, path='%s')\n",
                    kmean_eff_softcap, kmean_path);
        } else {
            std::string kmean_err;
            if (!llama_kvq_kmean_load_file(kmean_path, kmean_tbl, kmean_err)) {
                LLAMA_LOG_ERROR("llama_kvq_kmean: failed to load '%s': %s (disabled)\n", kmean_path, kmean_err.c_str());
            } else {
                std::vector<uint32_t> fa_layers;
                std::vector<uint32_t> fa_n_head_kv;
                std::vector<uint32_t> fa_head_dim;
                for (uint32_t il = 0; il < n_layer; ++il) {
                    if (!hparams.has_kv(il) || hparams.is_recr(il) || hparams.is_swa(il)) {
                        continue;
                    }
                    if (filter && !filter(il)) {
                        continue;
                    }
                    fa_layers.push_back(il);
                    fa_n_head_kv.push_back(hparams.n_head_kv(il));
                    fa_head_dim.push_back(hparams.n_embd_head_k(il));
                }
                if (fa_layers.empty()) {
                    LLAMA_LOG_DEBUG("llama_kvq_kmean: cache has 0 full-attention layers, skipping '%s'\n", kmean_path);
                } else if (!llama_kvq_kmean_validate_model(
                        kmean_tbl, hparams.n_layer(), hparams.n_layer_all,
                        fa_layers, fa_n_head_kv, fa_head_dim, kmean_err)) {
                    LLAMA_LOG_ERROR("llama_kvq_kmean: dimension mismatch for '%s': %s (disabled)\n",
                            kmean_path, kmean_err.c_str());
                } else {
                    kmean_active = true;
                }
            }
        }
    }

    // V15-OARSKV-PACKED-2P5BIT-KV-1: default off; only a non-empty --kv-oars-mask reaches this
    llama_oarskv_masks oars_masks;
    std::map<uint32_t, std::vector<int32_t>> oars_orders; // il -> order table to upload
    {
        const llama_oarskv_config * oc = llama_oarskv_config_current();
        if (oc && !oc->mask_path.empty() && name_tag[0] == '\0') {
            bool eligible = false;
            std::string err;
            if (!llama_oarskv_load_masks(oc->mask_path, oc->profile, oars_masks, err)) {
                throw std::runtime_error("kv-oars-mask: " + err);
            }
            for (uint32_t il = 0; il < n_layer; ++il) {
                eligible |= hparams.has_kv(il) && (!filter || filter(il)) && oars_masks.layers.count(il) &&
                    hparams.n_embd_head_k(il) == LLAMA_OARSKV_HEAD_DIM && hparams.n_embd_head_v(il) == LLAMA_OARSKV_HEAD_DIM &&
                    oars_masks.layers.at(il).n_head == hparams.n_head_kv(il);
            }
            const char * why = nullptr;
            if (!eligible) {
                why = nullptr; // nothing to pack in this cache
            } else if (other) {
                why = "shared KV cells";
            } else if (n_stream != 1 || n_seq_max != 1) {
                why = "more than one sequence (use -np 1)";
            } else if (v_trans) {
                why = "transposed V cache (enable flash attention)";
            } else if (head_major) {
                why = "LLAMA_KV_HEAD_MAJOR";
            } else if (is_mla) {
                why = "MLA cache";
            } else if (oc->tail == 0 || oc->tail % LLAMA_OARSKV_GROUP != 0) {
                why = "kv-oars-tail must be a positive multiple of 32";
            }
            if (why) {
                throw std::runtime_error(std::string("kv-oars-mask: unsupported configuration: ") + why);
            }
            if (eligible) {
                oars      = true;
                oars_tail = oc->tail;
                oars_ring = std::min(llama_oarskv_ring_rows(oc->tail, oc->n_ubatch),
                                     (kv_size + LLAMA_OARSKV_GROUP - 1)/LLAMA_OARSKV_GROUP*LLAMA_OARSKV_GROUP);
            }
        }
    }

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v ? layer_share.v->data : nullptr);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool oars_layer = oars && oars_masks.layers.count(il) &&
            hparams.n_embd_head_k(il) == LLAMA_OARSKV_HEAD_DIM && hparams.n_embd_head_v(il) == LLAMA_OARSKV_HEAD_DIM &&
            oars_masks.layers.at(il).n_head == hparams.n_head_kv(il) && n_embd_v_gqa > 0;

        if (oars_layer) {
            const uint32_t n_head   = hparams.n_head_kv(il);
            const int64_t  n_groups = (kv_size + LLAMA_OARSKV_GROUP - 1)/LLAMA_OARSKV_GROUP;
            const auto &   mask     = oars_masks.layers.at(il);
            std::vector<int32_t> ord((size_t) LLAMA_OARSKV_ORDER_N*n_head);
            int32_t group_bytes = 0;
            for (uint32_t h = 0; h < n_head; ++h) {
                llama_oarskv_build_order(mask.prot.data() + (size_t) h*LLAMA_OARSKV_HEAD_DIM, group_bytes,
                                         ord.data() + (size_t) h*LLAMA_OARSKV_ORDER_N);
                group_bytes += (int32_t) llama_oarskv_k_head_bytes(ord[(size_t) h*LLAMA_OARSKV_ORDER_N]);
            }
            kv_layer layer { il, nullptr, nullptr, std::vector<ggml_tensor *>(n_stream, nullptr),
                             std::vector<ggml_tensor *>(n_stream, nullptr), nullptr };
            layer.oars_k_pack = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  group_bytes, n_groups);
            layer.oars_v_pack = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  96*n_head, LLAMA_OARSKV_GROUP*n_groups);
            layer.oars_k_ring = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, LLAMA_OARSKV_HEAD_DIM*n_head, oars_ring);
            layer.oars_v_ring = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, LLAMA_OARSKV_HEAD_DIM*n_head, oars_ring);
            ggml_format_name(layer.oars_k_pack, "cache_%soars_kp_l%d", name_tag, il);
            ggml_format_name(layer.oars_v_pack, "cache_%soars_vp_l%d", name_tag, il);
            ggml_format_name(layer.oars_k_ring, "cache_%soars_kr_l%d", name_tag, il);
            ggml_format_name(layer.oars_v_ring, "cache_%soars_vr_l%d", name_tag, il);
            ggml_context * octx = kmean_ctx_for_buft(buft);
            if (!octx) {
                throw std::runtime_error("failed to create ggml context for the oarskv order table");
            }
            layer.oars_order = ggml_new_tensor_2d(octx, GGML_TYPE_I32, LLAMA_OARSKV_ORDER_N, n_head);
            ggml_format_name(layer.oars_order, "cache_%soars_ord_l%d", name_tag, il);
            oars_orders[il] = std::move(ord);

            map_layer_ids[il] = layers.size();
            layers.push_back(std::move(layer));
            continue;
        }

        const bool has_k = true;
        const bool has_v = !is_mla && n_embd_v_gqa > 0;

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        ggml_tensor * k_mean = nullptr;
        if (kmean_active && has_k) {
            const bool is_full_attn = !hparams.is_recr(il) && !hparams.is_swa(il) && hparams.has_kv(il);
            if (is_full_attn && il < kmean_tbl.n_layer) {
                ++kmean_full_attn_total;
                const bool has_sinks = il < model.layers.size() && model.layers[il].attn_sinks != nullptr;
                if (has_sinks) {
                    ++kmean_layers_sinks;
                }
                const bool nonzero = kmean_tbl.layer_has_nonzero(il);
                if (llama_kvq_kmean_layer_eligible(is_full_attn, is_mla, kmean_eff_softcap, has_sinks, nonzero)) {
                    ggml_context * kmean_ctx = kmean_ctx_for_buft(buft);
                    if (!kmean_ctx) {
                        throw std::runtime_error("failed to create persistent ggml context for kvq k_mean");
                    }
                    k_mean = ggml_new_tensor_2d(kmean_ctx, GGML_TYPE_F32, kmean_tbl.head_dim, kmean_tbl.n_head_kv);
                    ggml_format_name(k_mean, "cache_%sk_mean_l%d", name_tag, il);
                    ++kmean_layers_applied;
                }
            }
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, k_stream, v_stream, k_mean });

        if (const auto * lsa_map = llama_lsa_cpu::get_map()) {
            const bool native_qsa = il < (uint32_t) hparams.dsv4_compress_ratios.size() && hparams.dsv4_compress_ratios[il] > 0;
            if (n_stream == 1 && has_k && k && !native_qsa &&
                    llama_lsa_cpu::layer_supported(*lsa_map, (int) il, (int) hparams.n_head(il), (int) hparams.n_head_kv(il), (int) hparams.n_embd_head_k(il))) {
                auto st = std::make_unique<llama_lsa_cpu::layer_state>();
                st->init(*lsa_map, (int) il, kv_size);
                st->ik = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, llama_lsa_cpu::index_dim, kv_size);
                ggml_format_name(st->ik, "cache_%slsa_ik_l%d", name_tag, il);
                lsa_states[(int32_t) il] = std::move(st);
            }
        }
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    // allocate tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf;
        if (hparams.no_alloc) {
            buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                t->buffer = buf; // set dummy buffer for KV cache so that the backend scheduler won't try to allocate it
            }
        } else {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(),
                kv_env("LLAMA_KV_LAZY") >= 1 && buft == ggml_backend_cpu_buffer_type() ?
                ggml_backend_cpu_lazy_buffer_type() : buft); // real buffer
        }
        if (!buf) {
            throw std::runtime_error("failed to allocate buffer for kv cache");
        }

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);

        if (ggml_backend_buffer_get_type(buf) != ggml_backend_cpu_lazy_buffer_type()) {
            ggml_backend_buffer_clear(buf, 0);
        }
        ctxs_bufs.emplace_back(std::move(ctx), buf);
    }

    if (kv_env("LLAMA_KV_LAZY") > 0) {
        const auto usage = get_kv_accounting();
        LLAMA_LOG_INFO("%s: KV reserved = %zu bytes, live cells = %zu bytes\n", __func__, usage.reserved_bytes, usage.live_cell_bytes);
    }

    // Allocate persistent k_mean buffers separately from ctxs_bufs so llama_kv_cache::clear(true)
    // (e.g. post-warmup in common_init_from_params and between chunks in llama-perplexity)
    // never zeroes out static post-RoPE K-mean vectors.
    for (auto & [buft, kctx] : kmean_ctx_map) {
        ggml_backend_buffer_t kbuf;
        if (hparams.no_alloc) {
            kbuf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0);
            for (ggml_tensor * t = ggml_get_first_tensor(kctx.get()); t != nullptr; t = ggml_get_next_tensor(kctx.get(), t)) {
                t->buffer = kbuf;
            }
        } else {
            kbuf = ggml_backend_alloc_ctx_tensors_from_buft(kctx.get(), buft);
        }
        if (!kbuf) {
            throw std::runtime_error("failed to allocate persistent buffer for kvq k_mean");
        }
        ggml_backend_buffer_clear(kbuf, 0);
        kmean_ctxs_bufs.emplace_back(std::move(kctx), kbuf);
    }

    if (oars) {
        size_t bytes = 0;
        for (const auto & layer : layers) {
            if (!layer.oars_order) {
                continue;
            }
            if (!hparams.no_alloc) {
                const auto & ord = oars_orders.at(layer.il);
                ggml_backend_tensor_set(layer.oars_order, ord.data(), 0, ord.size()*sizeof(int32_t));
            }
            bytes += ggml_nbytes(layer.oars_k_pack) + ggml_nbytes(layer.oars_v_pack) +
                     ggml_nbytes(layer.oars_k_ring) + ggml_nbytes(layer.oars_v_ring);
        }
        LLAMA_LOG_INFO("%s: OARSKV packed K/V on %zu layer(s) from %s [%s], exact tail %u, ring %u rows, %.2f MiB\n",
                __func__, oars_orders.size(), oars_masks.path.c_str(), oars_masks.profile.c_str(), oars_tail, oars_ring,
                bytes/1024.0/1024.0);
    }

    if (kmean_active && kmean_layers_applied > 0) {
        if (!hparams.no_alloc) {
            for (const auto & layer : layers) {
                if (layer.k_mean != nullptr && layer.il < kmean_tbl.n_layer) {
                    const float * src = kmean_tbl.layer_data(layer.il);
                    if (src != nullptr) {
                        ggml_backend_tensor_set(layer.k_mean, src, 0, ggml_nbytes(layer.k_mean));
                    }
                }
            }
        }
        LLAMA_LOG_INFO("llama_kvq_kmean: enabled from %s (applied to %u/%u full-attn layers, zero-cost softmax shift-invariance verified: softcap=0 sinks=%s)\n",
                kmean_tbl.source_path.c_str(),
                kmean_layers_applied,
                kmean_full_attn_total,
                kmean_layers_sinks == 0 ? "none" : "skipped-per-layer");
    }

    for (auto it = lsa_states.begin(); it != lsa_states.end(); ) {
        auto & st = *it->second;
        if (hparams.no_alloc || !st.ik->buffer || !ggml_backend_buffer_is_host(st.ik->buffer)) {
            LLAMA_LOG_WARN("%s: LSA-CPU: layer %d index-key cache is not host memory: LSA off for this layer\n", __func__, it->first);
            it = lsa_states.erase(it);
            continue;
        }
        st.cells = &v_cells[0];
        ++it;
    }
    if (!lsa_states.empty()) {
        LLAMA_LOG_INFO("%s: LSA-CPU: index-key cache on %d layers (%.2f MiB)\n", __func__, (int) lsa_states.size(),
                lsa_states.size()*(double) kv_size*llama_lsa_cpu::index_dim*2/1024.0/1024.0);
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        attn_rot_k = other->attn_rot_k;
        attn_rot_v = other->attn_rot_v;
    } else {
        static const char k_kvrot_split_marker[] __attribute__((used)) =
            "LLAMA_ATTN_ROT_SPLIT_KV_V1: independent LLAMA_ATTN_ROT_K / LLAMA_ATTN_ROT_V with LLAMA_ATTN_ROT_DISABLE precedence (M4)";

        const char * env_disable = getenv("LLAMA_ATTN_ROT_DISABLE");
        const char * env_rot_k   = getenv("LLAMA_ATTN_ROT_K");
        const char * env_rot_v   = getenv("LLAMA_ATTN_ROT_V");

        const bool k_eligible =
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for DSA lightning indexers
        const bool force_k_for_dsa =
            (model.arch == LLM_ARCH_DEEPSEEK32 || model.arch == LLM_ARCH_DEEPSEEK4 ||
             model.arch == LLM_ARCH_DEEPSEEK41 || model.arch == LLM_ARCH_GLM_DSA) &&
            hparams.n_embd_head_k_full == hparams.indexer_head_size;

        const bool v_eligible =
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        const llama_attn_rot_decision rot_dec = llama_attn_rot_resolve(
            env_disable, env_rot_k, env_rot_v, k_eligible, v_eligible, force_k_for_dsa);

        if (rot_dec.disable_all) {
            LLAMA_LOG_WARN("%s: attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)\n", __func__);
        } else {
            if (!rot_dec.allow_k_env) {
                LLAMA_LOG_WARN("%s: K attention rotation disabled via LLAMA_ATTN_ROT_K=0 (%s)\n", __func__, k_kvrot_split_marker);
            }
            if (!rot_dec.allow_v_env) {
                LLAMA_LOG_WARN("%s: V attention rotation disabled via LLAMA_ATTN_ROT_V=0 (%s)\n", __func__, k_kvrot_split_marker);
            }
        }

        attn_rot_k = rot_dec.attn_rot_k;
        attn_rot_v = rot_dec.attn_rot_v;
    }

    LLAMA_LOG_INFO("%s: attn_rot_k = %d, n_embd_head_k_all = %d (%s)\n", __func__, attn_rot_k, n_embd_head_k_all, LLAMA_ATTN_ROT_SPLIT_KV_MARKER);
    LLAMA_LOG_INFO("%s: attn_rot_v = %d, n_embd_head_v_all = %d\n", __func__, attn_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    // TODO: in the future, we can make copies in the backend buffers to avoid host -> device transfers
    if (attn_rot_k || attn_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

llama_kv_cache::kv_accounting llama_kv_cache::get_kv_accounting() const {
    kv_accounting result{};
    for (const auto & entry : ctxs_bufs) result.reserved_bytes += ggml_backend_buffer_get_size(entry.second.get());
    for (const auto & layer : layers) {
        for (uint32_t s = 0; s < n_stream; ++s) {
            for (auto * tensor : { layer.k_stream[s], layer.v_stream[s] }) {
                if (tensor && v_cells[s].size()) {
                    result.live_cell_bytes += ggml_nbytes(tensor) / v_cells[s].size() * v_cells[s].get_used();
                }
            }
        }
    }
    return result;
}

// Keep a speculative suffix beyond the visible window. The ordinary cache always
// receives every write, so sealing only changes which rows attention overlays.
static constexpr uint32_t tail_rollback = 64;

void llama_kv_cache::set_exact_tail(uint32_t n) {
    if (layers.empty() || !n) {
        return;
    }
    if (oars) {
        throw std::runtime_error("exact KV tail cannot be combined with the OARSKV packed cache");
    }
    if (other || head_major || hparams.is_mla() || !lsa_states.empty() || (v_trans && exact_type(type_v()))) {
        throw std::runtime_error("exact KV tail requires ordinary row-major attention storage");
    }
    tail_len = std::min(n, get_size());
    const uint32_t capacity = std::min(get_size(), (tail_len + tail_rollback)*(n_seq_max/n_stream));
    tails.resize(n_stream);
    for (auto & ring : tails) {
        ring.slots.resize(capacity);
    }

    // Match the native F16 attention basis, including the rounding point.
    attn_rot_k = attn_rot_v = false;
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> contexts;
    auto allocate = [&](ggml_tensor * base) -> ggml_tensor * {
        if (!base || !exact_type(base->type)) {
            return nullptr;
        }
        auto buft = ggml_backend_buffer_get_type(base->buffer);
        auto & ctx = contexts[buft];
        if (!ctx) {
            ctx.reset(ggml_init({ 2*layers.size()*ggml_tensor_overhead(), nullptr, true }));
            if (!ctx) {
                throw std::runtime_error("failed to create exact KV tail context");
            }
        }
        auto * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, base->ne[0], int64_t(capacity)*n_stream);
        ggml_format_name(t, "%s_tail", base->name);
        return t;
    };
    for (auto & layer : layers) {
        layer.tail_k = allocate(layer.k);
        layer.tail_v = allocate(layer.v);
    }
    for (auto & [buft, ctx] : contexts) {
        auto * buf = hparams.no_alloc ? ggml_backend_buft_alloc_buffer(buft, 0) :
                                      ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft);
        if (!buf) {
            throw std::runtime_error("failed to allocate exact KV tail");
        }
        if (hparams.no_alloc) {
            for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                t->buffer = buf;
            }
        } else {
            ggml_backend_buffer_clear(buf, 0);
        }
        ctxs_bufs.emplace_back(std::move(ctx), buf);
    }
    LLAMA_LOG_INFO("%s: %u visible positions, %u FP16 rows per stream\n", __func__, tail_len, capacity);
}

uint32_t llama_kv_cache::tail_claim(uint32_t stream, uint32_t cell) {
    auto & ring = tails[stream];
    const auto & cells = v_cells[stream];
    const uint32_t capacity = ring.slots.size();
    // Cell reuse can happen at exactly the rejected position.
    for (auto & slot : ring.slots) {
        if (slot.cell == cell) {
            slot.pos = -1;
        }
    }
    for (uint32_t i = 0; i < capacity; ++i) {
        const uint32_t row = ring.next;
        ring.next = (row + 1) % capacity;
        auto & slot = ring.slots[row];
        if (slot.pos >= 0 && !cells.is_empty(slot.cell) && cells.pos_get(slot.cell) == slot.pos) {
            // A unified prefix stays exact until every owner has aged past it.
            bool keep = false;
            for (llama_seq_id seq = 0; seq < LLAMA_MAX_SEQ && !keep; ++seq) {
                keep = cells.seq_has(slot.cell, seq) &&
                       cells.seq_pos_max(seq) - slot.pos < (llama_pos) (tail_len + tail_rollback);
            }
            if (keep) {
                continue;
            }
        }
        slot = {cell, cells.pos_get(cell)};
        return stream*capacity + row;
    }
    return UINT32_MAX;
}

bool llama_kv_cache::tail_advance(const slot_info & sinfo, const llama_ubatch & ubatch) {
    GGML_ASSERT(sinfo.n_stream() == 1 && sinfo.size() == ubatch.n_tokens);
    const uint32_t stream = sinfo.strm[0];
    auto & written = tails[stream].written;
    written.resize(ubatch.n_tokens);
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (v_cells[stream].seq_pos_count(ubatch.seq_id[i][0], ubatch.pos[i]) != 1) {
            LLAMA_LOG_ERROR("%s: exact KV tail requires unique sequence positions\n", __func__);
            return false;
        }
        written[i] = tail_claim(stream, sinfo.idxs[0][i]);
        if (written[i] == UINT32_MAX) {
            LLAMA_LOG_ERROR("%s: exact KV tail exhausted (check sequence count and positions)\n", __func__);
            return false;
        }
    }
    return true;
}

// Pack the ordinary destination, ring destination, gather and scatter indices
// into the existing graph input. No mutable host pointers enter the graph.
void llama_kv_cache::tail_indices(ggml_tensor * dst, const llama_ubatch & ubatch, const slot_info & sinfo) const {
    const uint32_t stream = sinfo.strm[0];
    const auto & cells = v_cells[stream];
    const auto & ring = tails[stream];
    const llama_seq_id seq = ubatch.seq_id[0][0];
    const llama_pos first = cells.seq_pos_max(seq) - (llama_pos) tail_len + 1;
    auto * data = (int32_t *) dst->data;
    const uint32_t nt = ubatch.n_tokens;
    for (uint32_t i = 0; i < nt; ++i) {
        data[i] = stream*get_size() + sinfo.idxs[0][i];
        data[nt + i] = ring.written[i];
    }
    data += 2*nt;
    uint32_t count = 0;
    for (uint32_t i = 0; i < ring.slots.size(); ++i) {
        const auto & slot = ring.slots[i];
        if (slot.pos < 0 || slot.pos < first || !cells.seq_has(slot.cell, seq) || cells.pos_get(slot.cell) != slot.pos) {
            continue;
        }
        GGML_ASSERT(count < tail_len);
        data[count] = stream*ring.slots.size() + i;
        data[tail_len + count++] = slot.cell;
    }
    // Unused writes go to distinct scratch rows outside the attention view.
    const uint32_t n_kv = get_n_kv(sinfo);
    for (; count < tail_len; ++count) {
        data[count] = ring.written[0];
        data[tail_len + count] = n_kv + count;
    }
}

ggml_tensor * llama_kv_cache::tail_view(ggml_context * ctx, int32_t il, bool key, ggml_tensor * base,
                                        ggml_tensor * cur, ggml_tensor * idxs) const {
    const auto & layer = layers[map_layer_ids.at(il)];
    auto * ring = key ? layer.tail_k : layer.tail_v;
    const int64_t width = ring->ne[0];
    const int64_t nt = idxs->ne[0];
    auto * write = ggml_view_1d(ctx, idxs, nt, nt*sizeof(int32_t));
    auto * src = ggml_view_1d(ctx, idxs, tail_len, 2*nt*sizeof(int32_t));
    auto * dst = ggml_view_1d(ctx, idxs, tail_len, (2*nt + tail_len)*sizeof(int32_t));
    if (cur) {
        auto * rows = ggml_view_2d(ctx, cur, width, nt, cur->nb[2], 0);
        ring = ggml_set_rows(ctx, ring, rows, write);
    }
    auto * exact = ggml_get_rows(ctx, ring, src);

    auto * history = ggml_cast(ctx, base, GGML_TYPE_F32);
    history = ggml_reshape_2d(ctx, history, width, base->ne[2]*base->ne[3]);
    history = ggml_pad(ctx, history, 0, tail_len, 0, 0);
    history = ggml_set_rows(ctx, history, exact, dst);
    history = ggml_view_1d(ctx, history, ggml_nelements(base), 0);
    return ggml_reshape_4d(ctx, ggml_cast(ctx, history, GGML_TYPE_F16),
                           base->ne[0], base->ne[1], base->ne[2], base->ne[3]);
}

void llama_kv_cache::set_affine_chunk(uint32_t n) {
    // unified (single stream) and shared by more than one sequence only; otherwise legacy first-fit
    affine.init(n > 0 && n_stream == 1 && n_seq_max > 1 ? n : 0);
}

void llama_kv_cache::clear(bool data) {
    for (auto & ring : tails) {
        std::fill(ring.slots.begin(), ring.slots.end(), tail_slot{});
        ring.written.clear();
        ring.next = 0;
    }
    if (kv_seq_rm_fast_enabled()) {
        recent_cells.clear();
        for (auto * cache = other; cache; cache = cache->other) {
            cache->recent_cells.clear();
        }
    }
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (affine.enabled()) {
        affine.reset_all();
    }

    oars_n_sealed = 0;
    oars_pend_g   = -1;
    oars_pend_n   = 0;

    for (auto & [_, st] : lsa_states) {
        st->invalidate_all();
    }

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            bool cleared = false;
#ifdef __linux__
            if ((kv_env("LLAMA_KV_LAZY") >= 2 || kv_env("LLAMA_KV_RELEASE") >= 1) &&
                ggml_backend_buffer_get_type(buf.get()) == ggml_backend_cpu_lazy_buffer_type()) {
                const size_t size = ggml_backend_buffer_get_size(buf.get());
                const long page = sysconf(_SC_PAGESIZE);
                if (page > 0) {
                    const size_t interior = size / (size_t) page * (size_t) page;
                    if (interior && ggml_backend_cpu_buffer_madvise_dontneed(buf.get(), 0, size) == interior) {
                        memset((char *) ggml_backend_buffer_get_base(buf.get()) + interior, 0, size - interior);
                        cleared = true;
                    }
                }
            }
#endif
            if (!cleared) ggml_backend_buffer_clear(buf.get(), 0);
        }
        if (observer) {
            observer->on_invalidate_all();
        }
    }
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    for (uint32_t s = 0; s < tails.size(); ++s) {
        const auto & cells = v_cells[s];
        for (auto & slot : tails[s].slots) {
            if (slot.pos >= p0 && slot.pos < p1 && (seq_id < 0 ||
                    (cells.seq_has(slot.cell, seq_id) && cells.seq_count(slot.cell) == 1))) {
                slot.pos = -1;
            }
        }
    }

    if (affine.enabled()) {
        const bool all = p0 == 0 && p1 == std::numeric_limits<llama_pos>::max();
        if (seq_id >= 0) {
            all ? affine.reset(seq_id) : affine.rewind(seq_id);
        } else {
            all ? affine.reset_all() : affine.rewind_all();
        }
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        uint32_t new_head = cells.size();

        // Tracked positions are strictly newer than every untracked cell of this sequence.
        if (kv_seq_rm_fast_enabled()) {
            auto recent = recent_cells.find(seq_id);
            if (recent != recent_cells.end() && !recent->second.empty() &&
                    p0 >= recent->second.front().pos && p1 > cells.seq_pos_max(seq_id)) {
                auto & entries = recent->second;
                while (!entries.empty() && entries.back().pos >= p0) {
                    const uint32_t i = entries.back().idx;
                    if (cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id)) {
                        new_head = std::min(new_head, i);
                    }
                    entries.pop_back();
                }
                if (new_head < head) {
                    head = new_head;
                }
                return true;
            }
            // OPT-215: partial rollback (p1 <= pos_max): every cell of seq_id with pos >= front.pos is tracked
            if (kv_fast_rollback_enabled() && recent != recent_cells.end() && !recent->second.empty() &&
                    p0 >= recent->second.front().pos) {
                auto & entries = recent->second;
                bool valid = true;
                for (const auto & e : entries) {
                    if (!cells.seq_has(e.idx, seq_id) || cells.pos_get(e.idx) != e.pos) {
                        valid = false;
                        break;
                    }
                }
                if (valid) {
                    size_t w = 0;
                    for (size_t r = 0; r < entries.size(); ++r) {
                        const auto e = entries[r];
                        if (e.pos >= p0 && e.pos < p1) {
                            if (cells.seq_rm(e.idx, seq_id)) {
                                new_head = std::min(new_head, e.idx);
                            }
                        } else {
                            entries[w++] = e;
                        }
                    }
                    entries.resize(w);
                    if (new_head < head) {
                        head = new_head;
                    }
                    return true;
                }
            }
            recent_cells.clear();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        if (kv_fast_rollback_enabled()) {
            // OPT-215: removed cells simply disappear; surviving tracked entries stay exact
            for (auto & [_, entries] : recent_cells) {
                size_t w = 0;
                for (size_t r = 0; r < entries.size(); ++r) {
                    if (!(entries[r].pos >= p0 && entries[r].pos < p1)) {
                        entries[w++] = entries[r];
                    }
                }
                entries.resize(w);
            }
        } else if (kv_seq_rm_fast_enabled()) {
            recent_cells.clear();
        }
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    if (kv_env("LLAMA_KV_RELEASE") >= 1) {
        for (uint32_t s = 0; s < n_stream; ++s) {
            if (seq_id >= 0 && s != seq_to_stream[seq_id]) continue;
            const auto & cells = v_cells[s];
            const bool empty = cells.get_used() == 0;
            if (!empty && (v_trans || head_major)) continue;
            for (const auto & layer : layers) {
                for (auto * tensor : { layer.k_stream[s], layer.v_stream[s] }) {
                    if (!tensor || !tensor->data || !tensor->buffer) continue;
                    auto * buf = tensor->buffer;
                    if (ggml_backend_buffer_get_type(buf) != ggml_backend_cpu_lazy_buffer_type()) continue;
                    const size_t offset = (char *) tensor->data - (char *) ggml_backend_buffer_get_base(buf);
                    if (empty) {
                        ggml_backend_cpu_buffer_madvise_dontneed(buf, offset, ggml_nbytes(tensor));
                    } else {
                        uint32_t i = 0;
                        while (i < cells.size()) {
                            if (!cells.is_empty(i)) { ++i; continue; }
                            const uint32_t begin = i;
                            while (i < cells.size() && cells.is_empty(i)) ++i;
                            ggml_backend_cpu_buffer_madvise_dontneed(buf, offset + begin*tensor->nb[1], (i - begin)*tensor->nb[1]);
                        }
                    }
                }
            }
        }
    }
    oars_cells_changed();
    return true;
}

// V15-OARSKV: cells were removed; unseal packed groups above the new end and queue a restore of the kept rows of
// the last (partial) group, which the next graph performs before it writes new rows
void llama_kv_cache::oars_cells_changed() {
    if (!oars) {
        return;
    }
    const uint32_t c_hi = v_cells[0].used_max_p1();
    if (c_hi < LLAMA_OARSKV_GROUP*oars_n_sealed) {
        oars_n_sealed = c_hi/LLAMA_OARSKV_GROUP;
        oars_pend_g   = c_hi % LLAMA_OARSKV_GROUP ? (int32_t) oars_n_sealed : -1;
        oars_pend_n   = (int32_t) (c_hi % LLAMA_OARSKV_GROUP);
    } else if (oars_pend_g >= 0) {
        oars_pend_n = std::min<int32_t>(oars_pend_n, (int32_t) c_hi - LLAMA_OARSKV_GROUP*oars_pend_g);
        if (oars_pend_n <= 0) {
            oars_pend_g = -1;
            oars_pend_n = 0;
        }
    }
}

bool llama_kv_cache::is_oars_layer(int32_t il) const {
    if (!oars) {
        return false;
    }
    auto it = map_layer_ids.find(il);
    return it != map_layer_ids.end() && layers[it->second].oars_k_pack != nullptr;
}

// called once per applied ubatch (after the cells were updated)
bool llama_kv_cache::oars_advance(const slot_info & sinfo) {
    if (!oars) {
        return true;
    }
    const uint32_t lim = LLAMA_OARSKV_GROUP*oars_n_sealed;
    for (uint32_t idx : sinfo.idxs[0]) {
        if (idx < lim && !(oars_pend_g >= 0 && idx >= (uint32_t) LLAMA_OARSKV_GROUP*oars_pend_g)) {
            LLAMA_LOG_ERROR("%s: OARSKV: write into packed cell %u (sealed below %u); holes are not supported\n", __func__, idx, lim);
            return false;
        }
    }
    const uint32_t c_hi   = v_cells[0].used_max_p1();
    const uint32_t target = c_hi > oars_tail ? (c_hi - oars_tail)/LLAMA_OARSKV_GROUP : 0;
    const size_t   n_max  = sinfo.idxs[0].size()/LLAMA_OARSKV_GROUP + 2;

    oars_cur_rg = oars_pend_g;
    oars_cur_rn = oars_pend_n;
    oars_pend_g = -1;
    oars_pend_n = 0;

    oars_cur_pack.clear();
    for (uint32_t g = oars_n_sealed; g < target; ++g) {
        oars_cur_pack.push_back((int32_t) g);
    }
    if (oars_cur_pack.size() > n_max || c_hi - LLAMA_OARSKV_GROUP*oars_n_sealed > oars_ring) {
        LLAMA_LOG_ERROR("%s: OARSKV: %zu groups to pack (max %zu), %u live ring rows (ring %u)\n", __func__,
                oars_cur_pack.size(), n_max, c_hi - LLAMA_OARSKV_GROUP*oars_n_sealed, oars_ring);
        return false;
    }
    oars_n_sealed   = std::max(oars_n_sealed, target);
    oars_cur_sealed = (int32_t) oars_n_sealed;
    return true;
}

// I32 [n_tokens, rows]: row 0 cell ids, row 1 ring rows, then read n_sealed, restore (g, n), pack group ids
static int64_t oars_idx_rows(int64_t n_tokens) {
    const int64_t n_ctl = 3 + n_tokens/LLAMA_OARSKV_GROUP + 2;
    return 2 + (n_ctl + n_tokens - 1)/n_tokens;
}

void llama_kv_cache::oars_fill_idxs(ggml_tensor * dst, const slot_info & sinfo) const {
    const int64_t nt = dst->ne[0];
    int32_t * data = (int32_t *) dst->data;
    std::fill(data, data + ggml_nelements(dst), -1);
    for (int64_t i = 0; i < nt; ++i) {
        data[i]      = (int32_t) sinfo.idxs[0][i];
        data[nt + i] = (int32_t) (sinfo.idxs[0][i] % oars_ring);
    }
    int32_t * ctl = data + 2*nt;
    ctl[0] = oars_cur_sealed;
    ctl[1] = oars_cur_rg;
    ctl[2] = oars_cur_rg >= 0 ? oars_cur_rn : 0;
    const size_t n_pack = (size_t) (nt/LLAMA_OARSKV_GROUP + 2);
    GGML_ASSERT(oars_cur_pack.size() <= n_pack);
    for (size_t i = 0; i < oars_cur_pack.size(); ++i) {
        ctl[3 + i] = oars_cur_pack[i];
    }
}

ggml_tensor * llama_kv_cache::oars_cpy(ggml_context * ctx, int32_t il, bool key, ggml_tensor * cur, ggml_tensor * idxs,
                                       ggml_tensor ** ring_out) const {
    const auto & layer = layers[map_layer_ids.at(il)];
    const int64_t nt = idxs->ne[0];
    ggml_tensor * packed = key ? layer.oars_k_pack : layer.oars_v_pack;
    ggml_tensor * ring   = key ? layer.oars_k_ring : layer.oars_v_ring;
    ggml_tensor * order  = key ? layer.oars_order  : nullptr;

    ggml_tensor * ring_idx = ggml_view_1d(ctx, idxs, nt, nt*sizeof(int32_t));
    ggml_tensor * ctl_rst  = ggml_view_1d(ctx, idxs, 2, (2*nt + 1)*sizeof(int32_t));
    ggml_tensor * ctl_pack = ggml_view_1d(ctx, idxs, nt/LLAMA_OARSKV_GROUP + 2, (2*nt + 3)*sizeof(int32_t));

    ring = ggml_oarskv_restore(ctx, ring, packed, ctl_rst, order);
    cur  = ggml_view_2d(ctx, cur, cur->ne[0]*cur->ne[1], cur->ne[2], cur->nb[2], 0);
    ring = ggml_set_rows(ctx, ring, cur, ring_idx);
    *ring_out = ring;
    return ggml_oarskv_pack(ctx, packed, ring, ctl_pack, order);
}

ggml_tensor * llama_kv_cache::oars_get(ggml_context * ctx, int32_t il, bool key, uint32_t n_kv, ggml_tensor * idxs,
                                       ggml_tensor * packed, ggml_tensor * ring) const {
    const auto & layer = layers[map_layer_ids.at(il)];
    if (!packed || !ring) {
        packed = key ? layer.oars_k_pack : layer.oars_v_pack;
        ring   = key ? layer.oars_k_ring : layer.oars_v_ring;
    }
    ggml_tensor * ctl = ggml_view_1d(ctx, idxs, 1, 2*idxs->ne[0]*sizeof(int32_t));
    ggml_tensor * res = ggml_oarskv_read(ctx, packed, ring, ctl, key ? layer.oars_order : nullptr, n_kv);
    // [256, n_head, n_kv] -> [256, n_head, n_kv, 1]
    return ggml_reshape_4d(ctx, res, res->ne[0], res->ne[1], res->ne[2], 1);
}

// [KPF-12] zero-copy share of the attention cells in [p0, p1): adds the dst bit to every src cell in range.
// Only possible when src and dst live in the same stream (unified KV); otherwise returns false, changing nothing.
bool llama_kv_cache::seq_cp_attn(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS] - the owning cache does the copy, like seq_cp
    if (other) {
        return true;
    }

    if (seq_id_src < 0 || (size_t) seq_id_src >= seq_to_stream.size() ||
        seq_id_dst < 0 || (size_t) seq_id_dst >= seq_to_stream.size()) {
        return false;
    }

    if (seq_to_stream[seq_id_src] != seq_to_stream[seq_id_dst]) {
        return false;
    }

    seq_cp(seq_id_src, seq_id_dst, p0, p1);

    return true;
}

// [KPF-16] one pass over every stream's cells
bool llama_kv_cache::cell_stats(int64_t & n_size, int64_t & n_used, int64_t & n_shared,
                                int32_t n_seq, int64_t * seq_private, int64_t * seq_shared) const {
    if (other) {
        // the cells are owned (and counted) by the other cache
        return true;
    }

    n_seq = std::max<int32_t>(0, std::min<int32_t>(n_seq, (int32_t) seq_to_stream.size()));

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        n_size += cells.size();
        n_used += cells.get_used();

        if (cells.get_used() == 0) {
            continue;
        }

        const uint32_t i0 = cells.used_min();
        const uint32_t i1 = cells.used_max_p1();

        for (uint32_t i = i0; i < i1; ++i) {
            if (cells.is_empty(i)) {
                continue;
            }

            const int cnt = cells.seq_count(i);
            if (cnt > 1) {
                n_shared++;
            }

            for (int32_t sq = 0; sq < n_seq; ++sq) {
                if (seq_to_stream[sq] != s || !cells.seq_has(i, sq)) {
                    continue;
                }
                if (cnt > 1) {
                    if (seq_shared) {
                        seq_shared[sq]++;
                    }
                } else {
                    if (seq_private) {
                        seq_private[sq]++;
                    }
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (kv_seq_rm_fast_enabled()) {
        recent_cells.clear();
    }
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src) && !cells.seq_has(i, seq_id_dst)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];
    if (tail_len) {
        tails[s1] = tails[s0];
    }

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    if (kv_seq_rm_fast_enabled()) {
        recent_cells.clear();
    }
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    if (affine.enabled()) {
        affine.keep(seq_id);
    }

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (kv_seq_rm_fast_enabled()) {
        recent_cells.clear();
    }
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    // For MROPE/IMROPE (n_pos_per_embd > 1), seq_add shifts the base text
    // position shared across all position components. The K-shift graph
    // (build_rope_shift) handles MROPE/IMROPE via NEOX-style fallback, so this
    // is safe for text-only inference (Qwen3.5 hybrids). Ported from v5 935e9bbbd.

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    if (tail_len) {
        for (auto & slot : tails[seq_to_stream[seq_id]].slots) {
            if (slot.pos >= 0) {
                slot.pos = cells.is_empty(slot.cell) ? -1 : cells.pos_get(slot.cell);
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (kv_seq_rm_fast_enabled()) {
        recent_cells.clear();
    }
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    // For MROPE/IMROPE: seq_div shifts base text position, same reasoning as
    // seq_add (Qwen3.5 hybrids). Ported from v5 935e9bbbd.

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    // Position compression can merge distinct tokens. Seal the compressed range.
    if (tail_len) {
        for (auto & slot : tails[seq_to_stream[seq_id]].slots) {
            if (slot.pos >= p0 && slot.pos < p1 && cells.seq_has(slot.cell, seq_id)) {
                slot.pos = -1;
            }
        }
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

bool llama_kv_cache::set_beta(llama_seq_id seq_id, llama_pos pos, float beta) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.is_empty(i) || !cells.seq_has(i, seq_id) || cells.pos_get(i) != pos) {
            continue;
        }

        llama_kv_cell_ext ext = cells.ext_get(i);
        ext.beta = beta;
        cells.ext_set(i, ext);
        return true;
    }

    return false; // position not found
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : ctxs_bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (hparams.no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }

    for (const auto & [ctx, buf] : kmean_ctxs_bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (hparams.no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }

    return ret;
}

bool llama_kv_cache::tail_needs_split(const llama_batch & batch) const {
    // All queries share one overlay. A sliding window needs a different view per query.
    if (!tail_len || batch.n_tokens <= 1) {
        return false;
    }
    // A compact SWA cache can wrap while the full-attention prefix is still covered.
    const bool full_ring = n_swa && tail_len == get_size();
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || batch.seq_id[i][0] != batch.seq_id[0][0] ||
                (!full_ring && batch.pos[i] >= (llama_pos) tail_len) || batch.pos[i] != batch.pos[0] + i) {
            return true;
        }
    }
    return false;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    if (n_ubatch > 1 && tail_needs_split(balloc.get_batch())) {
        n_ubatch = 1;
    }
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    if (ubatches.size() == 1 && kv_single_ubatch_plan_enabled()) {
        auto sinfo = find_slot(ubatches[0], false);
        if (kv_seq_rm_fast_enabled()) {
            recent_cells.clear(); // keep the post-prepare state bit-identical to the simulation path
        }
        if (sinfo.empty()) {
            return {};
        }
        res.push_back(std::move(sinfo));
        return res;
    }

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    if (kv_seq_rm_fast_enabled()) {
        recent_cells.clear();
    }
    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    if (kv_seq_rm_fast_enabled() && (do_shift || !sc_info.empty())) {
        recent_cells.clear();
    }
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);
                for (auto * t : {layer.tail_k, layer.tail_v}) {
                    if (t) {
                        const size_t size = ggml_nbytes(t)/n_stream;
                        std::vector<uint8_t> data(size);
                        ggml_backend_tensor_get(t, data.data(), size*ssrc, size);
                        ggml_backend_tensor_set(t, data.data(), size*sdst, size);
                    }
                }

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }

        if (observer) {
            observer->on_invalidate_all();
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }
        if (lctx->get_cparams().dca_chunk_size > 0) {
            // the cache holds K roped at pos mod chunk_len: a delta rotation is wrong across chunk boundaries
            GGML_ABORT("K-shift is not supported with Dual Chunk Attention");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        if (observer) {
            observer->on_invalidate_all();
        }

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        // KPF-32: sequence-affine chunk placement (unified KV, n_seq_max > 1);
        // on failure (fragmented / near capacity) fall through to the unchanged first-fit search below
        if (affine.enabled() && n_stream == 1) {
            bool single = ubatch.n_seqs_unq == 1;
            for (uint32_t i = 0; single && i < n_tokens; ++i) {
                if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != seq_id) {
                    single = false;
                    break;
                }
            }
            if (single && affine.find(cells, seq_id, n_tokens, cont, res.idxs[s])) {
                continue;
            }
            res.idxs[s].clear();

            if (ubatch.n_seqs_unq > 1 && !cont) {
                if (affine.find_multi(cells, ubatch, res.idxs[s])) {
                    continue;
                }
                res.idxs[s].clear();
            }
        }

        // OPT-288: bitmap-accelerated exact circular first-fit (LLAMA_KV_FIND_SLOT_BITMAP=1)
        if (cells.bitmap_on()) {
            if (!llama_kv_find_slot_bitmap(cells, head_cur, n_tokens, cont, n_swa, swa_type, res.idxs[s])) {
                return { };
            }
            continue;
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());
    bool overwritten = false;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                assert(cells.seq_count(idx) == 1);

                const llama_seq_id seq_id = cells.seq_get(idx);
                const llama_pos    pos    = cells.pos_get(idx);

                if (kv_fast_rollback_enabled()) {
                    // OPT-215: drop only the overwritten cell's entry instead of all tracking
                    auto it = recent_cells.find(seq_id);
                    if (it != recent_cells.end()) {
                        auto & entries = it->second;
                        for (size_t r = 0; r < entries.size(); ++r) {
                            if (entries[r].idx == idx) {
                                entries.erase(entries.begin() + r);
                                break;
                            }
                        }
                    }
                } else if (kv_seq_rm_fast_enabled()) {
                    overwritten = true;
                    recent_cells.clear();
                }

                seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                if (ubatch.token) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_image_token_id != 0
                        ? (llama_token) hparams.ple_image_token_id
                        : (llama_token) hparams.ple_eos_token_id;
                }

                cells.ext_set(idx, ext);
            }

            const uint32_t strm = sinfo.strm[s]; // note: the loop below shadows s
            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                const auto seq_id = ubatch.seq_id[i][s];
                if (kv_seq_rm_fast_enabled()) {
                    auto & entries = recent_cells[seq_id];
                    if (ubatch.pos[i] <= cells.seq_pos_max(seq_id)) {
                        entries.clear();
                    } else {
                        if (entries.size() == 64) {
                            entries.erase(entries.begin());
                        }
                        entries.push_back({idx, ubatch.pos[i]});
                    }
                }
                cells.seq_add(idx, seq_id);
                llama_kv_prev_hint_set(prev_hints, seq_id, ubatch.pos[i], strm, idx);
            }
        }
    }

    if (kv_seq_rm_fast_enabled() && overwritten) {
        recent_cells.clear();
    }

    // [AK-DTREE-2] remember the cells of a tree ubatch per seq (tree column order) for tree_accept()
    if (ubatch.parent) {
        std::unordered_map<llama_seq_id, std::vector<std::pair<uint32_t, uint32_t>>> cur;
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
                const uint32_t i = s*sinfo.size() + ii;
                cur[ubatch.seq_id[i][0]].emplace_back(sinfo.strm[s], sinfo.idxs[s][ii]);
            }
        }
        for (auto & kv : cur) {
            tree_cells[kv.first] = std::move(kv.second);
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }

    // HSF-5.P host KV mirror: these cells get new K/V rows in this ubatch (state restores come through here too)
    if (observer) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            observer->on_cells_written(sinfo.strm[s], sinfo.idxs[s].data(), sinfo.idxs[s].size());
        }
    }
}

void llama_kv_cache::get_mirror_tensors(std::vector<ggml_tensor *> & out) const {
    for (const auto & layer : layers) {
        if (layer.k) {
            out.push_back(layer.k);
        }
        if (layer.v) {
            out.push_back(layer.v);
        }
    }
}

bool llama_kv_cache::get_can_shift() const {
    // OARSKV keys are packed post-RoPE: no in-place K-shift
    if (oars) {
        return false;
    }
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    // MROPE/IMROPE (n_pos_per_embd > 1) is supported: build_rope_shift falls
    // back to NEOX-style rotation which correctly shifts all position
    // components (Qwen3.5 hybrids). STEP35 remains excluded above. v5 935e9bbbd.
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k ? layers[0].k->type : GGML_TYPE_F16;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v ? layers[0].v->type : layers[0].k ? layers[0].k->type : GGML_TYPE_F16;
}

ggml_tensor * llama_kv_cache::get_k_layer_raw(int32_t il) const {
    return layers[map_layer_ids.at(il)].k;
}

ggml_tensor * llama_kv_cache::get_v_layer_raw(int32_t il) const {
    return layers[map_layer_ids.at(il)].v;
}

bool llama_kv_cache::has_layer(int32_t il) const {
    return map_layer_ids.count(il) > 0;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

bool llama_kv_cache::seq_has_unique_full_prefix(llama_seq_id seq_id, llama_pos end) const {
    if (other || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() || end <= 0) {
        return false;
    }
    const auto & cells = v_cells[seq_to_stream[seq_id]];
    return !cells.get_has_shift() && cells.seq_pos_covers_unique(seq_id, 0, end);
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

const char * llama_kv_cache::rewrite_unsupported(llama_seq_id seq_id) const {
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return "invalid sequence id";
    }
    if (tail_len) {
        return "exact KV tail";
    }
    if (oars) {
        return "OARSKV packed KV cache";
    }
    if (other || v_cells_impl.use_count() > 1) {
        return "the KV cells are shared with another cache (e.g. an MTP draft context)";
    }
    if (v_trans) {
        return "the V cache is transposed (flash attention is off)";
    }
    if (hparams.is_mla()) {
        return "MLA KV cache";
    }
    if (swa_type != LLAMA_SWA_TYPE_NONE) {
        return "SWA KV cache";
    }
    if (!lsa_states.empty()) {
        return "LSA index-key cache is active";
    }
    if (get_has_shift() || !sc_info.empty()) {
        return "a K-shift or stream copy is pending";
    }
    for (const auto & layer : layers) {
        for (const ggml_tensor * t : { layer.k, layer.v }) {
            if (t == nullptr) {
                return "a layer has no K or V tensor";
            }
            switch (t->type) {
                case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: break;
                default: return "K/V cache type must be f32, f16, bf16, q8_0 or q4_0";
            }
        }
    }
    const auto & cells = v_cells[seq_to_stream[seq_id]];
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id) && cells.seq_count(i) > 1) {
            return "cells are shared with another sequence";
        }
    }
    return nullptr;
}

bool llama_kv_cache::has_plain_kv_basis() const {
    if (oars) {
        return false;
    }
    for (const auto & layer : layers) {
        if (layer.k_mean) {
            return false;
        }
    }
    return !attn_rot_k && !attn_rot_v;
}

void llama_kv_cache::rows_get(const ggml_tensor * t, int32_t il, uint32_t strm, const std::vector<uint32_t> & idxs, std::vector<uint8_t> & out) const {
    const size_t row   = ggml_row_size(t->type, t->ne[0]);
    const size_t n_h   = head_major ? hparams.n_head_kv(il) : 1;
    const size_t row_h = row/n_h;
    const size_t base  = strm*t->nb[2];

    out.resize(idxs.size()*row);
    if (idxs.empty()) {
        return;
    }

    const auto mm = std::minmax_element(idxs.begin(), idxs.end());
    const size_t lo = *mm.first;
    const size_t n  = *mm.second - lo + 1;
    const bool dense = n <= 2*idxs.size(); // one bulk read instead of many small ones

    std::vector<uint8_t> tmp(dense ? n*row_h : row_h);
    for (size_t h = 0; h < n_h; ++h) {
        const size_t slab = base + h*row_h*get_size();
        if (dense) {
            ggml_backend_tensor_get(t, tmp.data(), slab + lo*row_h, n*row_h);
        }
        for (size_t i = 0; i < idxs.size(); ++i) {
            if (dense) {
                memcpy(out.data() + i*row + h*row_h, tmp.data() + (idxs[i] - lo)*row_h, row_h);
            } else {
                ggml_backend_tensor_get(t, out.data() + i*row + h*row_h, slab + idxs[i]*row_h, row_h);
            }
        }
    }
}

void llama_kv_cache::rows_set(ggml_tensor * t, int32_t il, uint32_t strm, const std::vector<uint32_t> & idxs, const std::vector<uint8_t> & in) {
    const size_t row   = ggml_row_size(t->type, t->ne[0]);
    const size_t n_h   = head_major ? hparams.n_head_kv(il) : 1;
    const size_t row_h = row/n_h;
    const size_t base  = strm*t->nb[2];

    GGML_ASSERT(in.size() == idxs.size()*row);

    std::vector<uint8_t> tmp;
    for (size_t h = 0; h < n_h; ++h) {
        const size_t slab = base + h*row_h*get_size();
        for (size_t i = 0; i < idxs.size(); ) {
            size_t j = i + 1;
            while (j < idxs.size() && idxs[j] == idxs[j - 1] + 1) {
                ++j;
            }
            tmp.resize((j - i)*row_h);
            for (size_t r = i; r < j; ++r) {
                memcpy(tmp.data() + (r - i)*row_h, in.data() + r*row + h*row_h, row_h);
            }
            ggml_backend_tensor_set(t, tmp.data(), slab + idxs[i]*row_h, tmp.size());
            i = j;
        }
    }
}

void llama_kv_cache::seq_rewrite_cells(llama_seq_id seq_id, const std::vector<uint32_t> & src, const std::vector<uint32_t> & dst, const std::vector<float> & beta) {
    GGML_ASSERT(src.size() == dst.size() && src.size() == beta.size());

    const uint32_t strm = seq_to_stream.at(seq_id);
    auto & cells = v_cells[strm];

    std::vector<llama_pos>         pos;
    std::vector<llama_kv_cell_ext> ext;
    for (size_t i = 0; i < src.size(); ++i) {
        GGML_ASSERT(cells.seq_has(src[i], seq_id));
        pos.push_back(cells.pos_get(src[i]));
        ext.push_back(cells.ext_get(src[i]));
        ext.back().beta = beta[i];
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            cells.rm(i);
            v_heads[strm] = std::min(v_heads[strm], i);
        }
    }
    for (size_t i = 0; i < dst.size(); ++i) {
        GGML_ASSERT(cells.is_empty(dst[i]));
        cells.pos_set(dst[i], pos[i]);
        cells.ext_set(dst[i], ext[i]);
        cells.seq_add(dst[i], seq_id);
    }

    // everything that remembers where a token used to live
    recent_cells.clear();
    tree_cells.erase(seq_id);
    if (affine.enabled()) {
        affine.rewind(seq_id);
    }
    if (observer) {
        observer->on_invalidate_all();
    }
}

size_t llama_kv_cache::get_slot_pack_scratch_size(const slot_info & sinfo) const {
    if (sinfo.empty() || sinfo.n_stream() == sinfo.s1 - sinfo.s0 + 1) {
        return 0;
    }

    uint32_t n_kv = get_n_kv(sinfo);
    const uint32_t pad = std::max(n_pad, 256u);
    for (const auto & idxs : sinfo.idxs) {
        for (uint32_t idx : idxs) {
            n_kv = std::max(n_kv, std::min(get_size(), GGML_PAD(idx + 1, pad)));
        }
    }

    // Count all run copies and intermediate concat outputs, including the final one.
    size_t stream_copies = sinfo.n_stream();
    for (size_t first = 0; first < sinfo.n_stream();) {
        size_t end = first + 1;
        while (end < sinfo.n_stream() && sinfo.strm[end] == sinfo.strm[end - 1] + 1) {
            ++end;
        }
        if (first > 0) {
            stream_copies += end;
        }
        first = end;
    }

    size_t row_bytes = 0;
    for (const auto & layer : layers) {
        for (const auto * t : {layer.k, layer.v}) {
            if (t) {
                row_bytes = std::max(row_bytes, ggml_nbytes(t)/(size_t(get_size())*n_stream));
            }
        }
    }
    // K and V are live together; take the widest layer rather than summing layers.
    return 2*row_bytes*n_kv*stream_copies;
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad_cur = std::max(n_pad, 256u);

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad_cur, GGML_PAD(cells.used_max_p1(), n_pad_cur))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_pos_contiguous(const slot_info & sinfo, const llama_ubatch & ubatch) const {
    if (sinfo.n_stream() != 1 || ubatch.n_seqs_unq != 1 || ubatch.n_tokens == 0 ||
        ubatch.pos == nullptr || ubatch.n_seq_id == nullptr ||
        ubatch.seq_id == nullptr || ubatch.seq_id[0] == nullptr) {
        return 0;
    }

    const llama_seq_id seq_id = ubatch.seq_id[0][0];
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return 0;
    }

    const uint32_t stream = seq_to_stream[seq_id];
    if (sinfo.strm[0] < 0 || (uint32_t) sinfo.strm[0] != stream || stream >= v_cells.size()) {
        return 0;
    }

    const auto & cells = v_cells[stream];
    const llama_pos pos_max = cells.seq_pos_max(seq_id);

    if (pos_max < 0 || pos_max >= (llama_pos) cells.size()) {
        return 0;
    }

    // the direct contiguous layout aligns Q to the tail of K: the ubatch must be that monotonic tail
    if ((uint32_t) pos_max + 1 < ubatch.n_tokens) {
        return 0;
    }
    const llama_pos pos_start = pos_max + 1 - ubatch.n_tokens;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] != pos_start + (llama_pos) i ||
            ubatch.n_seq_id[i] < 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq_id) {
            return 0;
        }
    }

    for (llama_pos pos = 0; pos <= pos_max; ++pos) {
        if (cells.is_empty(pos) || cells.pos_get(pos) != pos || !cells.seq_has(pos, seq_id)) {
            return 0;
        }
    }

    return pos_max + 1;
}

bool llama_kv_cache::can_pos_gather() const {
    return n_stream == 1 && ((n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) || n_seq_max > 1);
}

bool llama_kv_cache::get_pos_gather_cells(const llama_ubatch & ubatch, std::vector<int32_t> & res) const {
    res.clear();

    if (n_stream != 1 || ubatch.n_seqs_unq != 1 || ubatch.n_tokens == 0 || ubatch.is_pos_2d() ||
        ubatch.pos == nullptr || ubatch.n_seq_id == nullptr ||
        ubatch.seq_id == nullptr || ubatch.seq_id[0] == nullptr) {
        return false;
    }

    const llama_seq_id seq_id = ubatch.seq_id[0][0];
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return false;
    }

    const auto & cells = v_cells[seq_to_stream[seq_id]];
    const llama_pos pos_max = cells.seq_pos_max(seq_id);

    // the gathered layout aligns Q to the tail of K: the ubatch must be that monotonic tail
    if (pos_max < 0 || (uint32_t) pos_max + 1 < ubatch.n_tokens) {
        return false;
    }
    const llama_pos pos_start = pos_max + 1 - ubatch.n_tokens;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] != pos_start + (llama_pos) i ||
            ubatch.n_seq_id[i] < 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq_id) {
            return false;
        }
    }

    // the cells below the window of the first token are masked for every token of the ubatch
    llama_pos p_lo = cells.seq_pos_min(seq_id);
    if (swa_type == LLAMA_SWA_TYPE_STANDARD && n_swa > 0) {
        p_lo = std::max(p_lo, pos_start - (llama_pos) n_swa + 1);
    }
    if (p_lo < 0 || p_lo > pos_start) {
        return false;
    }

    res.assign(pos_max - p_lo + 1, -1);

    for (uint32_t j = 0; j < cells.used_max_p1(); ++j) {
        if (cells.is_empty(j) || !cells.seq_has(j, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(j);
        if (p < p_lo || p > pos_max) {
            continue;
        }
        if (res[p - p_lo] >= 0) {
            return false;
        }
        res[p - p_lo] = (int32_t) j;
    }

    for (const int32_t c : res) {
        if (c < 0) {
            return false;
        }
    }

    return true;
}

uint32_t llama_kv_cache::get_n_kv_pos_gather(const slot_info & sinfo, const llama_ubatch & ubatch) const {
    if (sinfo.n_stream() != 1) {
        return 0;
    }

    std::vector<int32_t> rows;
    if (!get_pos_gather_cells(ubatch, rows)) {
        return 0;
    }

    // padded like n_kv so that the graph shape changes rarely; the padding rows lead and are masked
    return std::min<uint32_t>(get_size(), GGML_PAD((uint32_t) rows.size(), 256u));
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    if (sinfo.n_stream() != sinfo.s1 - sinfo.s0 + 1) {
        ggml_tensor * selected = nullptr;
        for (size_t first = 0; first < sinfo.n_stream();) {
            size_t end = first + 1;
            while (end < sinfo.n_stream() && sinfo.strm[end] == sinfo.strm[end - 1] + 1) {
                ++end;
            }
            slot_info run = sinfo;
            run.s0 = sinfo.strm[first];
            run.s1 = sinfo.strm[end - 1];
            run.strm.assign(sinfo.strm.begin() + first, sinfo.strm.begin() + end);
            run.idxs.assign(sinfo.idxs.begin() + first, sinfo.idxs.begin() + end);
            ggml_tensor * part = get_k(ctx, il, n_kv, run);
            if (ggml_is_quantized(part->type) && !ggml_is_contiguous(part)) {
                part = ggml_cont(ctx, part);
            }
            selected = selected ? ggml_concat(ctx, selected, part, 3) : part;
            first = end;
        }
        return selected;
    }

    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (head_major) {
        // storage is [n_embd_head_k, kv_size, n_head_kv]; expose it as [n_embd_head_k, n_head_kv, n_kv]
        // (nb[1] > nb[2]) so the consumer's permute(0, 2, 1, 3) yields per-head contiguous rows
        GGML_ASSERT(ns == 1 && sinfo.s0 == 0);
        const size_t row = ggml_row_size(k->type, hparams.n_embd_head_k(il));
        return ggml_view_4d(ctx, k,
                hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, 1,
                row*kv_size, // nb[1]: next head
                row,         // nb[2]: next cell
                ggml_nbytes(k),
                0);
    }

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    if (sinfo.n_stream() != sinfo.s1 - sinfo.s0 + 1) {
        ggml_tensor * selected = nullptr;
        for (size_t first = 0; first < sinfo.n_stream();) {
            size_t end = first + 1;
            while (end < sinfo.n_stream() && sinfo.strm[end] == sinfo.strm[end - 1] + 1) {
                ++end;
            }
            slot_info run = sinfo;
            run.s0 = sinfo.strm[first];
            run.s1 = sinfo.strm[end - 1];
            run.strm.assign(sinfo.strm.begin() + first, sinfo.strm.begin() + end);
            run.idxs.assign(sinfo.idxs.begin() + first, sinfo.idxs.begin() + end);
            ggml_tensor * part = get_v(ctx, il, n_kv, run);
            if (ggml_is_quantized(part->type) && !ggml_is_contiguous(part)) {
                part = ggml_cont(ctx, part);
            }
            selected = selected ? ggml_concat(ctx, selected, part, 3) : part;
            first = end;
        }
        return selected;
    }

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (head_major) {
        // see get_k(); note: here v->nb[1] > v->nb[2] although V is NOT transposed
        GGML_ASSERT(!v_trans && ns == 1 && sinfo.s0 == 0);
        const size_t row = ggml_row_size(v->type, hparams.n_embd_head_v(il));
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, 1,
                row*kv_size,
                row,
                ggml_nbytes(v),
                0);
    }

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // QSA skips get_k() for short prompts. Commit the indexer ring on the write path.
    if (layers[ikv].tail_k && !layers[ikv].v) {
        auto * write = ggml_view_1d(ctx, k_idxs, n_tokens, n_tokens*sizeof(int32_t));
        auto * rows = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);
        auto * ring = ggml_set_rows(ctx, layers[ikv].tail_k, rows, write);
        k_cur = ggml_reshape_3d(ctx, ggml_get_rows(ctx, ring, write), n_embd_head, n_head, n_tokens);
        k_idxs = ggml_view_1d(ctx, k_idxs, n_tokens, 0);
    }

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    if (head_major) {
        // dst: [n_embd_head, kv_size, n_head_kv] view of the (single) stream
        // src: [n_embd_head, n_head_kv, n_tokens] -> permute -> [n_embd_head, n_tokens, n_head_kv] (row-contiguous)
        // k_idxs [n_tokens] broadcast over heads -> one fused SET_ROWS, no extra memory
        const int64_t kv_size = get_size();
        GGML_ASSERT(k->ne[2] == 1 && k->ne[0] == n_embd_gqa);
        const size_t row = ggml_row_size(k->type, n_embd_head);
        ggml_tensor * k_hm = ggml_view_3d(ctx, k, n_embd_head, kv_size, n_head, row, row*kv_size, 0);
        return ggml_set_rows(ctx, k_hm, ggml_permute(ctx, k_cur, 0, 2, 1, 3), k_idxs);
    }

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    if (head_major) {
        // see cpy_k()
        const int64_t kv_size = get_size();
        GGML_ASSERT(!v_trans && n_stream == 1 && v->ne[0] == n_embd_gqa);
        const size_t row = ggml_row_size(v->type, n_embd_head);
        ggml_tensor * v_hm = ggml_view_3d(ctx, v, n_embd_head, kv_size, n_head, row, row*kv_size, 0);
        return ggml_set_rows(ctx, v_hm, ggml_permute(ctx, v_cur, 0, 2, 1, 3), v_idxs);
    }

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

static ggml_tensor * build_tail_idxs(ggml_context * ctx, uint32_t n_tokens, uint32_t tail_len) {
    // Keep ne[0] equal to n_tokens for the attention graph reuse checks.
    auto * idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tokens, 2 + (2*tail_len + n_tokens - 1)/n_tokens);
    ggml_set_input(idxs);
    return idxs;
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;
    if (oars) {
        auto * idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tokens, oars_idx_rows(n_tokens));
        ggml_set_input(idxs);
        return idxs;
    }
    if (tail_len && exact_type(type_k())) {
        return build_tail_idxs(ctx, n_tokens, tail_len);
    }

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;
    if (oars) {
        auto * idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tokens, oars_idx_rows(n_tokens));
        ggml_set_input(idxs);
        return idxs;
    }
    if (tail_len && exact_type(type_v())) {
        return build_tail_idxs(ctx, n_tokens, tail_len);
    }

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);

    return v_idxs;
}

ggml_tensor * llama_kv_cache::build_input_k_rot(ggml_context * ctx) const {
    ggml_tensor * res = nullptr;

    if (attn_rot_k) {
        int nrot = 64;

        // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
        // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
        do {
            nrot *= 2;
        } while (n_embd_head_k_all % nrot == 0);
        nrot /= 2;

        res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nrot, nrot);
        ggml_set_input(res);
        ggml_set_name(res, "attn_inp_k_rot");
    }

    return res;
}

ggml_tensor * llama_kv_cache::build_input_v_rot(ggml_context * ctx) const {
    ggml_tensor * res = nullptr;

    if (attn_rot_v) {
        int nrot = 64;
        // using smaller rotation matrices for V seems beneficial
        // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
        //do {
        //    nrot *= 2;
        //} while (hparams.n_embd_head_v() % nrot == 0);
        //nrot /= 2;

        res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nrot, nrot);
        ggml_set_input(res);
        ggml_set_name(res, "attn_inp_v_rot");
    }

    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    if (oars) {
        oars_fill_idxs(dst, sinfo);
        return;
    }
    if (tail_len && dst->type == GGML_TYPE_I32) {
        tail_indices(dst, *ubatch, sinfo);
        return;
    }
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    if (oars) {
        oars_fill_idxs(dst, sinfo);
        return;
    }
    if (tail_len && dst->type == GGML_TYPE_I32) {
        tail_indices(dst, *ubatch, sinfo);
        return;
    }
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        if (kv_kshift_fast_enabled()) {
            int32_t * out = data + s*cells.size();
            const uint32_t n = cells.get_has_shift() ? cells.used_max_p1() : 0;
            if (n > 0) {
                std::memcpy(out, cells.get_shift_data(), n*sizeof(*out));
            }
            std::memset(out + n, 0, (cells.size() - n)*sizeof(*out));
            continue;
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
    if (dst->ne[0] > int64_t(get_size())*n_stream) {
        auto * out = data + int64_t(get_size())*n_stream;
        for (uint32_t s = 0; s < n_stream; ++s) {
            for (const auto & slot : tails[s].slots) {
                *out++ = slot.pos < 0 ? 0 : data[s*get_size() + slot.cell];
            }
        }
    }
}

struct args_set_input_kq_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // every token of a sequence reuses the mask row of its first token (dspark draft blocks)
    bool block_uniform;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const bool am_beta = llama_kv_am_beta_enabled(); // default off: mask_keep stays 0.0f

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                uint32_t j = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        j = idxs[jj];
                    }
                }

                if (cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(j);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + j] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + j] = am_beta ? llama_cast<T>(llama_kv_am_mask_value(cells.ext_get(j), true)) : mask_keep;
                }

                continue;
skip:
                data[idst + j] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_kq_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_kq_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_kq_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, causal, false>(args, data);
    }
}

// OPT-244: LLAMA_KV_FAST_MASK_BUILD=1 (default OFF) -- zero-hashmap, stateless KQ mask builder.
// Per call: a flat int32 view per unique sequence (cell pos when the cell holds the sequence, -1 otherwise -- the
// cells' own pos array when every non-empty cell holds it, else one bitset walk per stream) and the short list of cells near the batch (same cut-off as the stock
// seq_idxs list). Every mask row is then "keep iff lo <= spos[j] <= hi" (causal / standard / chunked / symmetric SWA
// all reduce to one [lo, hi] range), written by an AVX-512 compare+blend; later rows of the same sequence copy the
// previous row and patch only the near-batch cells, exactly like the stock path. Nothing is cached across calls, so
// seq_rm / kshift / defrag / rollback cannot leave stale state. Alibi, M-RoPE 2D (embeddings), >8 sequences, unknown SWA types
// and unsupported SWA window sizes fall back to the stock loop.
static std::atomic<int> g_kv_fast_mask_build{-1};

static bool kv_fast_mask_build_enabled() {
    int v = g_kv_fast_mask_build.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("LLAMA_KV_FAST_MASK_BUILD");
        v = (e == nullptr || std::strcmp(e, "0") != 0) ? 1 : 0;
        g_kv_fast_mask_build.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

static constexpr int KV_FAST_MASK_MAX_SEQ = 8;

static void kv_fast_mask_row_scalar(const int32_t * sp, int64_t j0, int64_t n, int32_t lo, int32_t hi, uint32_t keep, uint32_t drop, size_t ts, void * out) {
    if (ts == 4) {
        auto * o = static_cast<unsigned char *>(out);
        for (int64_t j = j0; j < n; ++j) {
            const uint32_t bits = (sp[j] >= lo && sp[j] <= hi) ? keep : drop;
            std::memcpy(o + j*sizeof(bits), &bits, sizeof(bits));
        }
    } else {
        uint16_t * o = (uint16_t *) out;
        for (int64_t j = j0; j < n; ++j) {
            o[j] = (uint16_t) ((sp[j] >= lo && sp[j] <= hi) ? keep : drop);
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
__attribute__((target("avx512f")))
static void kv_fast_mask_row_avx512(const int32_t * sp, int64_t n, int32_t lo, int32_t hi, uint32_t keep, uint32_t drop, size_t ts, void * out) {
    const __m512i vlo   = _mm512_set1_epi32(lo);
    const __m512i vhi   = _mm512_set1_epi32(hi);
    const __m512i vkeep = _mm512_set1_epi32((int32_t) keep);
    const __m512i vdrop = _mm512_set1_epi32((int32_t) drop);
    int64_t j = 0;
    if (ts == 4) {
        float * o = (float *) out;
        for (; j + 16 <= n; j += 16) {
            const __m512i   p = _mm512_loadu_si512((const void *) (sp + j));
            const __mmask16 k = _mm512_cmpge_epi32_mask(p, vlo) & _mm512_cmple_epi32_mask(p, vhi);
            _mm512_storeu_si512((void *) (o + j), _mm512_mask_blend_epi32(k, vdrop, vkeep));
        }
    } else {
        uint16_t * o = (uint16_t *) out;
        for (; j + 16 <= n; j += 16) {
            const __m512i   p = _mm512_loadu_si512((const void *) (sp + j));
            const __mmask16 k = _mm512_cmpge_epi32_mask(p, vlo) & _mm512_cmple_epi32_mask(p, vhi);
            _mm256_storeu_si256((__m256i *) (o + j), _mm512_cvtepi32_epi16(_mm512_mask_blend_epi32(k, vdrop, vkeep)));
        }
    }
    kv_fast_mask_row_scalar(sp, j, n, lo, hi, keep, drop, ts, out);
}

static bool kv_fast_mask_has_avx512() {
    static const bool has = __builtin_cpu_supports("avx512f");
    return has;
}
#endif

static void kv_fast_mask_row(const int32_t * sp, int64_t n, int32_t lo, int32_t hi, uint32_t keep, uint32_t drop, size_t ts, void * out) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (kv_fast_mask_has_avx512()) {
        kv_fast_mask_row_avx512(sp, n, lo, hi, keep, drop, ts, out);
        return;
    }
#endif
    kv_fast_mask_row_scalar(sp, 0, n, lo, hi, keep, drop, ts, out);
}

// one pass over the cells for up to KV_FAST_MASK_MAX_SEQ sequences: sp[u][j] = pos[j] if cell j holds seq[u], else -1
static void kv_fast_mask_cells(const llama_pos * pos, const std::bitset<LLAMA_MAX_SEQ> * seq, const llama_seq_id * sids, int32_t * const * sp, int n_w, int64_t n) {
    if (n_w == 1) {
        const llama_seq_id sid = sids[0];
        int32_t *          o   = sp[0];
        for (int64_t j = 0; j < n; ++j) {
            const llama_pos p  = pos[j];
            const bool      ok = (p != -1) & (bool) seq[j][sid];
            o[j] = ok ? p : -1;
        }
        return;
    }
    for (int64_t j = 0; j < n; ++j) {
        const llama_pos p = pos[j];
        const auto &    b = seq[j];
        for (int w = 0; w < n_w; ++w) {
            sp[w][j] = (p != -1 && b[sids[w]]) ? p : -1;
        }
    }
}

static void kv_fast_mask_near_scalar(const int32_t * sp, int64_t j0, int64_t n, int32_t nm, std::vector<uint32_t> & nidx, std::vector<int32_t> & npos) {
    for (int64_t j = j0; j < n; ++j) {
        if (sp[j] >= nm) {
            nidx.push_back((uint32_t) j);
            npos.push_back(sp[j]);
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
static void kv_fast_mask_near_avx512(const int32_t * sp, int64_t n, int32_t nm, std::vector<uint32_t> & nidx, std::vector<int32_t> & npos) {
    const __m512i vnm  = _mm512_set1_epi32(nm);
    const __m512i step = _mm512_set1_epi32(16);
    __m512i       vj   = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    int64_t j = 0;
    for (; j + 16 <= n; j += 16, vj = _mm512_add_epi32(vj, step)) {
        const __m512i   p = _mm512_loadu_si512((const void *) (sp + j));
        const __mmask16 k = _mm512_cmpge_epi32_mask(p, vnm);
        if (k) {
            const size_t off = nidx.size();
            const int    c   = __builtin_popcount((unsigned) k);
            nidx.resize(off + c);
            npos.resize(off + c);
            _mm512_mask_compressstoreu_epi32(nidx.data() + off, k, vj);
            _mm512_mask_compressstoreu_epi32(npos.data() + off, k, p);
        }
    }
    kv_fast_mask_near_scalar(sp, j, n, nm, nidx, npos);
}
#endif

static void kv_fast_mask_near(const int32_t * sp, int64_t n, int32_t nm, std::vector<uint32_t> & nidx, std::vector<int32_t> & npos) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (kv_fast_mask_has_avx512()) {
        kv_fast_mask_near_avx512(sp, n, nm, nidx, npos);
        return;
    }
#endif
    kv_fast_mask_near_scalar(sp, 0, n, nm, nidx, npos);
}

// returns false (nothing written) when the case is not covered -> caller runs the stock loop
template<typename T>
static bool set_input_kq_mask_fast(const args_set_input_kq_mask & args, T * data, bool causal) {
    static_assert(sizeof(T) == 2 || sizeof(T) == 4, "unexpected mask type");

    const auto & ubatch = args.ubatch;

    // [TAG_W37B_P2] LLAMA_KV_FAST_MASK_IMROPE (default ON, 0 disables): an M-RoPE text token sits above every cached
    // position of its sequence, so the 2D rule (p0 == p1) only ever meets its own cell. Tree batches have equal-position
    // siblings and pos_holes batches skip the position check: both keep the stock loop.
    static const bool imrope_fast = [] {
        const char * e = getenv("LLAMA_KV_FAST_MASK_IMROPE");
        return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    const bool stock_2d = ubatch->is_pos_2d() &&
        (!imrope_fast || ubatch->has_2d_pos() || ubatch->parent != nullptr || ubatch->pos_holes);

    if (args.hparams.use_alibi || stock_2d) {
        return false;
    }

    const llama_swa_type swa_type = args.swa_type;
    const int64_t        n_swa    = args.n_swa;
    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE: break;
        case LLAMA_SWA_TYPE_STANDARD:
        case LLAMA_SWA_TYPE_CHUNKED:
        case LLAMA_SWA_TYPE_SYMMETRIC:
            if (n_swa == 0 || n_swa > INT32_MAX - 32) {
                return false;
            }
            break;
        default:
            return false;
    }

    const int64_t  n_kv     = args.n_kv;
    const uint32_t n_tokens = ubatch->n_tokens;
    if (n_kv <= 0 || n_tokens == 0 || n_kv > INT32_MAX) {
        return false;
    }

    // unique sequences (by seq_id[i][0], as in the stock loop) + their min batch position and first token
    llama_seq_id useq[KV_FAST_MASK_MAX_SEQ];
    llama_pos    upmin[KV_FAST_MASK_MAX_SEQ];
    uint32_t     ufirst[KV_FAST_MASK_MAX_SEQ];
    int          n_u = 0;

    // token -> unique slot (small ubatches dominate; larger ones reuse a thread-local buffer)
    thread_local std::vector<uint8_t> tok_u;
    tok_u.resize(n_tokens);

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        int u = 0;
        while (u < n_u && useq[u] != seq_id) {
            ++u;
        }
        if (u == n_u) {
            if (n_u == KV_FAST_MASK_MAX_SEQ || seq_id < 0 || seq_id >= LLAMA_MAX_SEQ) {
                return false;
            }
            useq[u]   = seq_id;
            upmin[u]  = ubatch->pos[i];
            ufirst[u] = i;
            ++n_u;
        } else {
            upmin[u] = std::min(upmin[u], ubatch->pos[i]);
        }
        tok_u[i] = (uint8_t) u;
    }

    // per-sequence cell-position view: valid cells hold pos >= 0, everything else -1 (so lo is clamped to >= 0 below).
    // a sequence that every non-empty cell holds (the common single-sequence case) uses the cells' pos array directly
    // and never touches the 32 B/cell seq bitsets; the others share one pass per stream.
    thread_local std::vector<int32_t>  spos;  // [n_u][n_kv] for the walked sequences
    thread_local std::vector<uint32_t> nidx;  // near-batch cells, concatenated per seq
    thread_local std::vector<int32_t>  npos;  // their positions
    spos.resize((size_t) n_u*n_kv);
    nidx.clear();
    npos.clear();

    const int32_t * sp_u[KV_FAST_MASK_MAX_SEQ];
    bool walked[KV_FAST_MASK_MAX_SEQ] = {};

    for (int u = 0; u < n_u; ++u) {
        const auto & cells = args.v_cells.at(args.seq_to_stream[useq[u]]);
        if ((int64_t) cells.size() < n_kv) {
            return false;
        }
        if (cells.seq_n_cells(useq[u]) == cells.get_used()) {
            sp_u[u] = cells.pos_data();
        } else {
            sp_u[u] = nullptr;
        }
    }

    for (int u = 0; u < n_u; ++u) {
        if (sp_u[u] != nullptr || walked[u]) {
            continue;
        }
        const uint32_t strm  = args.seq_to_stream[useq[u]];
        const auto &   cells = args.v_cells.at(strm);
        const int64_t  n_used = std::min<int64_t>(n_kv, cells.used_max_p1());

        llama_seq_id sids[KV_FAST_MASK_MAX_SEQ];
        int32_t *    dst [KV_FAST_MASK_MAX_SEQ];
        int          n_w = 0;
        for (int v = u; v < n_u; ++v) {
            if (sp_u[v] == nullptr && !walked[v] && args.seq_to_stream[useq[v]] == strm) {
                walked[v] = true;
                sids[n_w] = useq[v];
                dst [n_w] = spos.data() + (size_t) v*n_kv;
                sp_u[v]   = dst[n_w];
                ++n_w;
            }
        }
        kv_fast_mask_cells(cells.pos_data(), cells.seq_data(), sids, dst, n_w, n_used);
        for (int w = 0; w < n_w; ++w) {
            std::fill(dst[w] + n_used, dst[w] + n_kv, -1);
        }
    }

    size_t noff[KV_FAST_MASK_MAX_SEQ + 1];

    for (int u = 0; u < n_u; ++u) {
        // stock: record cells with p0 + (n_swa + 32) >= seq_pos_min (valid cells only -> threshold clamped to >= 0)
        const int64_t near_min = (int64_t) upmin[u] - (int64_t) (int32_t) (args.n_swa + 32);
        const int32_t nm       = (int32_t) std::max<int64_t>(near_min, 0);

        noff[u] = nidx.size();
        kv_fast_mask_near(sp_u[u], n_kv, nm, nidx, npos);
    }
    noff[n_u] = nidx.size();

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);
    using mask_bits_t = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    mask_bits_t keep;
    mask_bits_t drop;
    std::memcpy(&keep, &mask_keep, sizeof(T));
    std::memcpy(&drop, &mask_drop, sizeof(T));

    int64_t last_row[KV_FAST_MASK_MAX_SEQ];
    std::fill(last_row, last_row + KV_FAST_MASK_MAX_SEQ, (int64_t) -1);
    llama_pos last_p1[KV_FAST_MASK_MAX_SEQ];

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const int u = tok_u[i];
        const uint32_t iq = args.block_uniform ? ufirst[u] : i;
        const llama_pos p1 = ubatch->pos[iq];

        // keep iff lo <= p0 <= hi; -1 marks cells not holding the sequence
        int64_t lo = 0; // valid cells have pos >= 0; -1 marks cells outside the sequence
        int64_t hi = INT32_MAX;
        if (causal) {
            hi = p1;
        }
        switch (swa_type) {
            case LLAMA_SWA_TYPE_STANDARD:  lo = std::max<int64_t>(lo, (int64_t) p1 - n_swa + 1); break;
            case LLAMA_SWA_TYPE_CHUNKED:   lo = std::max<int64_t>(lo, (int64_t) (p1 / (int32_t) n_swa) * (int32_t) n_swa); break;
            case LLAMA_SWA_TYPE_SYMMETRIC:
                {
                    const int64_t half = (int32_t) n_swa / 2;
                    lo = std::max<int64_t>(lo, (int64_t) p1 - half);
                    hi = std::min<int64_t>(hi, (int64_t) p1 + half);
                } break;
            default: break;
        }
        const int32_t lo32 = (int32_t) lo;
        const int32_t hi32 = (int32_t) std::min<int64_t>(hi, INT32_MAX);

        T * row = data + (uint64_t) n_kv*i;

        if (last_row[u] >= 0) {
            const T * prev = data + (uint64_t) n_kv*last_row[u];
            const size_t nn = noff[u + 1] - noff[u];
            if (last_p1[u] == p1) {
                std::memcpy(row, prev, n_kv*sizeof(T));
                last_row[u] = i;
                continue;
            }
            if ((int64_t) nn*8 < n_kv) {
                // cells outside the near-batch list give the same result for every row of this sequence
                std::memcpy(row, prev, n_kv*sizeof(T));
                for (size_t k = noff[u]; k < noff[u + 1]; ++k) {
                    row[nidx[k]] = (npos[k] >= lo32 && npos[k] <= hi32) ? mask_keep : mask_drop;
                }
                last_row[u] = i;
                last_p1[u]  = p1;
                continue;
            }
        }

        kv_fast_mask_row(sp_u[u], n_kv, lo32, hi32, keep, drop, sizeof(T), row);
        last_row[u] = i;
        last_p1[u]  = p1;
    }

    return true;
}

template<typename T>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data, bool causal_attn) {
    // the fast builder only writes {0, -inf}: per-cell betas (LLAMA_KV_AM_BETA=1) need the stock loop
    if (!llama_kv_am_beta_enabled() && kv_fast_mask_build_enabled() && set_input_kq_mask_fast<T>(args, data, causal_attn)) {
        return;
    }
    if (causal_attn) {
        set_input_kq_mask_impl<T, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, bool block_uniform) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

    GGML_ASSERT(n_tokens%n_stream == 0);

    // n_tps == n_tokens_per_stream
    const int64_t n_tps = n_tokens/n_stream;

    //const int64_t t_start = ggml_time_us();

    const args_set_input_kq_mask args = {
        /*.hparams          =*/ hparams,
        /*.ubatch           =*/ ubatch,
        /*.v_cells          =*/ v_cells,
        /*.seq_to_stream    =*/ seq_to_stream,
        /*.n_swa            =*/ n_swa,
        /*.swa_type         =*/ swa_type,
        /*.n_kv             =*/ n_kv,
        /*.n_stream         =*/ n_stream,
        /*.n_tps            =*/ n_tps,
        /*.block_uniform    =*/ block_uniform,
    };

    if (dst->type == GGML_TYPE_F16) {
        set_input_kq_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
    } else {
        set_input_kq_mask_impl<float>(args, (float *) dst->data, causal_attn);
    }

    // [TAG_MTP_DRAFT_WINDOW] mask cells with sink <= p0 <= p1 - window (exact superset of the dense mask's drops);
    // the CPU FA masked-run skip then turns the dropped cells into saved work.
    if (draft_window > 0) {
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            const llama_pos p1 = ubatch->pos[i];
            const uint64_t idst = n_kv*i;
            for (int64_t j = 0; j < n_kv; ++j) {
                if (cells.is_empty(j)) {
                    continue;
                }
                const llama_pos p0 = cells.pos_get(j);
                if (llama_hparams::is_masked_draft_window_adaptive(draft_window, draft_sink, draft_min_pos, p0, p1)) {
                    if (dst->type == GGML_TYPE_F16) {
                        ((ggml_fp16_t *) dst->data)[idst + j] = ggml_fp32_to_fp16(-INFINITY);
                    } else {
                        ((float *) dst->data)[idst + j] = -INFINITY;
                    }
                }
            }
        }
    }

    // Observation only; the mask and allocation are never modified here.
    const char * observer = std::getenv("LLAMA_KPF30_MIXED_BLOCKS");
    const char * target_only = std::getenv("LLAMA_KPF30_TARGET_ONLY");
    if (observer && std::strcmp(observer, "1") == 0 &&
            (!(target_only && std::strcmp(target_only, "1") == 0) || kpf30_target_scoped)) {
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const auto seq_id = ubatch->seq_id[i][0];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            const auto count = llama_kv_block_observe(size_t(n_kv), [&](size_t j) {
                if (j >= cells.size()) return llama_kv_block_owner::unknown;
                if (cells.is_empty(j)) return llama_kv_block_owner::empty;
                const auto n = cells.seq_count(j);
                if (n == 0) return llama_kv_block_owner::unknown;
                if (n > 1) return llama_kv_block_owner::shared;
                return cells.seq_has(j, seq_id) ? llama_kv_block_owner::current : llama_kv_block_owner::foreign;
            }, [&](size_t j) {
                const size_t idx = size_t(i)*size_t(n_kv) + j;
                const float v = dst->type == GGML_TYPE_F16
                    ? ggml_fp16_to_fp32(static_cast<const ggml_fp16_t *>(dst->data)[idx])
                    : static_cast<const float *>(dst->data)[idx];
                if (std::isfinite(v)) return llama_kv_block_visibility::visible;
                if (std::isinf(v) && v < 0) return llama_kv_block_visibility::masked;
                return llama_kv_block_visibility::invalid;
            });
            LLAMA_LOG_INFO("KPF30 row=%u seq=%d pos=%d n_tokens=%u n_seqs=%u swa=%d causal=%d n_kv=%" PRId64 " blocks=%" PRIu64
                           " live=%" PRIu64 " mixed=%" PRIu64 " unknown=%" PRIu64
                           " live_unknown=%" PRIu64 " invalid_mask=%" PRIu64 "\n",
                           i, int(seq_id), int(ubatch->pos[i]), n_tokens, ubatch->n_seqs_unq, int(swa_type), int(causal_attn),
                           n_kv, count.blocks, count.live, count.mixed,
                           count.unknown, count.live_unknown, count.invalid_mask);
        }
    }

    //const int64_t t_end = ggml_time_us();

    //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
}

bool llama_kv_cache::get_kv_rows(const llama_ubatch & ubatch, uint32_t n_kv, std::vector<int32_t> & rows, int64_t & n_rows, int64_t & n_slices) const {
    rows.clear();
    n_rows   = 0;
    n_slices = 0;

    // C15: row lists exist only for the CUDA/HIP gather; a KV cache in host memory (CPU FA) takes the C14 path untouched
    if (layers.empty() || !layers[0].k || !layers[0].k->buffer || ggml_backend_buffer_is_host(layers[0].k->buffer)) {
        return false;
    }

    const uint32_t n_tokens = ubatch.n_tokens;
    if (n_stream != 1 || v_cells.size() != 1 || n_tokens == 0 || ubatch.n_seqs_unq == 0 || n_kv == 0) {
        return false;
    }

    const auto & cells = v_cells[0];
    GGML_ASSERT(n_kv <= cells.size());

    // equal runs of single-sequence tokens -> one slice per run
    int64_t S = ubatch.n_seqs_unq;
    bool sliced = S > 1 && n_tokens % S == 0;
    const int64_t T = sliced ? n_tokens/S : n_tokens;

    std::vector<llama_seq_id> slice_seq;
    if (sliced) {
        for (int64_t s = 0; s < S && sliced; ++s) {
            const llama_seq_id sid = ubatch.seq_id[s*T][0];
            for (int64_t t = 0; t < T; ++t) {
                const int64_t i = s*T + t;
                if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != sid) {
                    sliced = false;
                    break;
                }
            }
            slice_seq.push_back(sid);
        }
    }
    if (!sliced) {
        S = 1;
    }

    std::vector<std::vector<int32_t>> lists(S);
    for (uint32_t j = 0; j < n_kv; ++j) {
        if (cells.is_empty(j)) {
            continue;
        }
        if (sliced) {
            for (int64_t s = 0; s < S; ++s) {
                if (cells.seq_has(j, slice_seq[s])) {
                    lists[s].push_back((int32_t) j);
                }
            }
        } else {
            for (uint32_t u = 0; u < ubatch.n_seqs_unq; ++u) {
                if (cells.seq_has(j, ubatch.seq_id_unq[u])) {
                    lists[0].push_back((int32_t) j);
                    break;
                }
            }
        }
    }

    size_t n_max = 0;
    for (const auto & l : lists) {
        n_max = std::max(n_max, l.size());
    }

    const int64_t R = GGML_PAD((int64_t) std::max<size_t>(n_max, 1), 256);
    if (R > (int64_t) n_kv) {
        return false;
    }
    if (R == (int64_t) n_kv) {
        if (n_tokens/S <= 1) {
            return false;
        }
        static const bool compact_holes = [] {
            const char * env = std::getenv("LLAMA_KV_FA_ROWS_COMPACT_HOLES");
            return env == nullptr || std::atoi(env) != 0;
        }();
        if (!compact_holes) {
            return false;
        }
        // Removing holes can restore a causal prefix for CK even without reducing the padded size.
        bool has_holes = false;
        for (const auto & l : lists) {
            if (!l.empty() && (size_t) l.back() + 1 > l.size()) {
                has_holes = true;
                break;
            }
        }
        if (!has_holes) {
            return false;
        }
    }

    rows.assign(R*S, -1);
    for (int64_t s = 0; s < S; ++s) {
        std::copy(lists[s].begin(), lists[s].end(), rows.begin() + s*R);
    }

    n_rows   = R;
    n_slices = S;

    return true;
}

int32_t llama_kv_cache::get_fa_rows_key() const {
    // one key per cache for its lifetime: the backend never frees a key's list buffers (captured HIP/CUDA graphs keep
    // their pointers), so a key per graph build would leak; a key per cache bounds the registry by the cache count
    static std::atomic<int32_t> next{0};
    if (fa_rows_key == 0) {
        fa_rows_key = next.fetch_add(1) + 1;
    }
    return fa_rows_key;
}

void llama_kv_cache::set_input_kq_mask_tree(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    GGML_ASSERT(ubatch->parent != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const int64_t  n_kv     = dst->ne[0];
    const uint32_t n_stream = sinfo.n_stream();
    const uint32_t n_tps    = sinfo.size();
    GGML_ASSERT(ubatch->n_tokens == n_stream*n_tps);

    // ancestor-or-self test on ubatch indices (parents always lie in the same seq set)
    auto is_anc = [&](int32_t a, int32_t c) {
        for (int32_t x = c; x >= 0; x = ubatch->parent[x]) {
            if (x == a) {
                return true;
            }
        }
        return false;
    };

    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;
            const llama_seq_id seq_i = ubatch->seq_id[i][0];
            for (uint32_t jj = 0; jj < n_tps; ++jj) {
                const uint32_t a = s*n_tps + jj;
                if (ubatch->seq_id[a][0] != seq_i) {
                    continue; // other sequences' cells are already masked by seq membership
                }
                const int64_t j = sinfo.idxs[s][jj];
                if (j >= n_kv) {
                    continue;
                }
                const bool keep = is_anc((int32_t) a, (int32_t) i);
                if (dst->type == GGML_TYPE_F16) {
                    ((ggml_fp16_t *) dst->data)[n_kv*i + j] = ggml_fp32_to_fp16(keep ? 0.0f : -INFINITY);
                } else {
                    ((float *) dst->data)[n_kv*i + j] = keep ? 0.0f : -INFINITY;
                }
            }
        }
    }
}

bool llama_kv_cache::tree_accept(llama_seq_id seq_id, const int32_t * cols, int32_t n_cols) {
    if (kv_seq_rm_fast_enabled()) {
        recent_cells.clear();
    }
    auto it = tree_cells.find(seq_id);
    if (it == tree_cells.end()) {
        return false;
    }
    const auto & tc = it->second;
    std::vector<bool> keep(tc.size(), false);
    for (int32_t k = 0; k < n_cols; ++k) {
        if (cols[k] < 0 || cols[k] >= (int32_t) tc.size()) {
            return false;
        }
        keep[cols[k]] = true;
    }
    for (size_t c = 0; c < tc.size(); ++c) {
        auto & cells = v_cells[tc[c].first];
        const uint32_t idx = tc[c].second;
        if (keep[c] || cells.is_empty(idx) || !cells.seq_has(idx, seq_id)) {
            continue;
        }
        if (cells.seq_rm(idx, seq_id)) {
            v_heads[tc[c].first] = std::min(v_heads[tc[c].first], idx);
        }
    }
    tree_cells.erase(it);
    return true;
}

void llama_kv_cache::set_input_dca_sel(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t chunk_len) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->ne[3] == 3);
    GGML_ASSERT(chunk_len > 0);

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_tps    = dst->ne[1];
    const int64_t n_stream = dst->ne[2];

    GGML_ASSERT((int64_t) ubatch->n_tokens == n_tps*n_stream);

    float * data = (float *) dst->data;
    std::fill(data, data + ggml_nelements(dst), 0.0f);

    const int64_t slice = n_kv*n_tps*n_stream;

    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const int64_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            const llama_pos p1 = ubatch->pos[i];
            const int64_t   c1 = p1 / (llama_pos) chunk_len;

            float * row = data + n_kv*i;

            for (int64_t j = 0; j < n_kv; ++j) {
                if (cells.is_empty(j) || !cells.seq_has(j, seq_id)) {
                    continue;
                }
                const llama_pos p0 = cells.pos_get(j);
                if (p0 > p1) {
                    continue; // causal: the KQ mask drops it
                }
                const int64_t c0 = p0 / (llama_pos) chunk_len;
                const int64_t kind = c0 == c1 ? 0 : (c0 + 1 == c1 ? 1 : 2);
                row[kind*slice + j] = 1.0f;
            }
        }
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < (int64_t) extent ? (int32_t) distance : (int32_t) extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::set_input_pos_gather(
        ggml_tensor * idx,
        ggml_tensor * mask,
        const llama_ubatch * ubatch,
        ggml_tensor * rel_pos,
        uint32_t extent) const {
    GGML_ASSERT(idx->type == GGML_TYPE_I32 && mask->type == GGML_TYPE_F16);

    if (ubatch->n_tokens >= 4 && kv_pos_gather_host_direct_enabled() &&
        kv_pos_gather_host_writable(idx, GGML_TYPE_I32, idx->ne[0], 1) &&
        kv_pos_gather_host_writable(mask, GGML_TYPE_F16, idx->ne[0], ubatch->n_tokens) &&
        (rel_pos == nullptr || kv_pos_gather_host_writable(rel_pos, GGML_TYPE_I32, idx->ne[0], ubatch->n_tokens))) {
        set_input_pos_gather_host_direct(idx, mask, ubatch, rel_pos, extent);
        return;
    }

    std::vector<int32_t> rows;
    const bool ok = get_pos_gather_cells(*ubatch, rows);
    GGML_ASSERT(ok && "the gathered layout changed between graph build and input");

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_kv     = idx->ne[0];
    const int64_t n_rows   = (int64_t) rows.size();
    const int64_t n_lead   = n_kv - n_rows;

    GGML_ASSERT(n_lead >= 0);
    GGML_ASSERT(mask->ne[0] == n_kv && mask->ne[1] == n_tokens && ggml_is_contiguous(mask));

    std::vector<int32_t> di(n_kv);
    for (int64_t j = 0; j < n_kv; ++j) {
        di[j] = rows[std::max<int64_t>(j - n_lead, 0)];
    }
    ggml_backend_tensor_set(idx, di.data(), 0, ggml_nbytes(idx));

    // row j holds position p_lo + j - n_lead
    const llama_pos p_lo = ubatch->pos[n_tokens - 1] - (llama_pos) (n_rows - 1);

    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);

    std::vector<ggml_fp16_t> dm(n_kv * n_tokens);
    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_pos p1 = ubatch->pos[i];
        for (int64_t j = 0; j < n_kv; ++j) {
            const llama_pos p0 = p_lo + (llama_pos) (j - n_lead);
            const bool masked = j < n_lead || p0 > p1 || llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1);
            dm[i*n_kv + j] = masked ? drop : keep;
        }
    }
    ggml_backend_tensor_set(mask, dm.data(), 0, ggml_nbytes(mask));

    if (rel_pos != nullptr) {
        GGML_ASSERT(rel_pos->type == GGML_TYPE_I32);
        GGML_ASSERT(rel_pos->ne[0] == n_kv && rel_pos->ne[1] == n_tokens);
        std::vector<int32_t> dr(n_kv * n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const llama_pos p1 = ubatch->pos[i];
            for (int64_t j = 0; j < n_kv; ++j) {
                int32_t dist = (int32_t) extent;
                if (j >= n_lead) {
                    const llama_pos p0 = p_lo + (llama_pos) (j - n_lead);
                    const int64_t d = int64_t(p1) - int64_t(p0);
                    if (d >= 0 && d < (int64_t) extent) {
                        dist = (int32_t) d;
                    }
                }
                dr[i*n_kv + j] = dist;
            }
        }
        ggml_backend_tensor_set(rel_pos, dr.data(), 0, ggml_nbytes(rel_pos));
    }
}

void llama_kv_cache::set_input_pos_gather_host_direct(
        ggml_tensor * idx,
        ggml_tensor * mask,
        const llama_ubatch * ubatch,
        ggml_tensor * rel_pos,
        uint32_t extent) const {
    static thread_local std::vector<int32_t> rows;
    const bool ok = get_pos_gather_cells(*ubatch, rows);
    GGML_ASSERT(ok && "the gathered layout changed between graph build and input");

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_kv     = idx->ne[0];
    const int64_t n_rows   = (int64_t) rows.size();
    const int64_t n_lead   = n_kv - n_rows;

    GGML_ASSERT(n_lead >= 0);
    GGML_ASSERT(mask->ne[0] == n_kv && mask->ne[1] == n_tokens);

    int32_t * di = (int32_t *) idx->data;
    std::fill(di, di + n_lead, rows[0]);
    std::memcpy(di + n_lead, rows.data(), n_rows*sizeof(int32_t));

    const llama_pos p_lo = ubatch->pos[n_tokens - 1] - (llama_pos) (n_rows - 1);

    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);

    // the mask keeps an interval of p0 for every supported swa type: [lo, p1]
    const bool interval = swa_type == LLAMA_SWA_TYPE_NONE ||
        (n_swa > 0 && n_swa <= INT32_MAX && (swa_type == LLAMA_SWA_TYPE_STANDARD || swa_type == LLAMA_SWA_TYPE_CHUNKED ||
                       swa_type == LLAMA_SWA_TYPE_SYMMETRIC));

    ggml_fp16_t * dm = (ggml_fp16_t *) mask->data;
    int32_t     * dr = nullptr;
    if (rel_pos != nullptr) {
        GGML_ASSERT(rel_pos->ne[0] == n_kv && rel_pos->ne[1] == n_tokens);
        dr = (int32_t *) rel_pos->data;
    }

    // j index of position p0: j = p0 - p_lo + n_lead
    auto clampj = [&](int64_t j) { return std::min<int64_t>(std::max<int64_t>(j, n_lead), n_kv); };

    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_pos p1 = ubatch->pos[i];
        ggml_fp16_t * mrow = dm + i*n_kv;
        const int64_t j_hi = clampj(int64_t(p1) - p_lo + n_lead + 1); // exclusive, p0 <= p1

        if (interval) {
            int64_t p0_min = INT64_MIN / 2;
            switch (swa_type) {
                case LLAMA_SWA_TYPE_STANDARD:  p0_min = int64_t(p1) - (int64_t) n_swa + 1;             break;
                case LLAMA_SWA_TYPE_CHUNKED:   p0_min = int64_t((p1 / (llama_pos) n_swa) * (llama_pos) n_swa); break;
                case LLAMA_SWA_TYPE_SYMMETRIC: p0_min = int64_t(p1) - (int64_t) ((int32_t) n_swa / 2); break;
                default: break;
            }
            const int64_t j_lo = std::min(clampj(p0_min - p_lo + n_lead), j_hi);
            std::fill(mrow,        mrow + j_lo, drop);
            std::fill(mrow + j_lo, mrow + j_hi, keep);
            std::fill(mrow + j_hi, mrow + n_kv, drop);
        } else {
            for (int64_t j = 0; j < n_kv; ++j) {
                const llama_pos p0 = p_lo + (llama_pos) (j - n_lead);
                const bool masked = j < n_lead || p0 > p1 || llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1);
                mrow[j] = masked ? drop : keep;
            }
        }

        if (dr != nullptr) {
            int32_t * rrow = dr + i*n_kv;
            // d = p1 - p0 in [0, extent) <=> p0 in (p1 - extent, p1]
            const int64_t j_lo = std::min(clampj(int64_t(p1) - (int64_t) extent + 1 - p_lo + n_lead), j_hi);
            std::fill(rrow, rrow + j_lo, (int32_t) extent);
            int32_t d = (int32_t) (int64_t(p1) - (p_lo + (j_lo - n_lead)));
            for (int64_t j = j_lo; j < j_hi; ++j) {
                rrow[j] = d--;
            }
            std::fill(rrow + j_hi, rrow + n_kv, (int32_t) extent);
        }
    }
}

void llama_kv_cache::set_input_k_idxs_pos_gather(
        ggml_tensor * idx,
        ggml_tensor * mask,
        const llama_ubatch * ubatch,
        ggml_tensor * rel_pos,
        uint32_t extent) const {
    set_input_pos_gather(idx, mask, ubatch, rel_pos, extent);
}

void llama_kv_cache::set_input_k_rot(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const auto n_rot = dst->ne[0];
    GGML_ASSERT(attn_rot_hadamard.count(dst->ne[0]));

    memcpy(dst->data, attn_rot_hadamard.at(n_rot).data(), ggml_nbytes(dst));
}

void llama_kv_cache::set_input_v_rot(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const auto n_rot = dst->ne[0];
    GGML_ASSERT(attn_rot_hadamard.count(dst->ne[0]));

    memcpy(dst->data, attn_rot_hadamard.at(n_rot).data(), ggml_nbytes(dst));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE n-gram hash needs the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch
    //       the window below thus covers tokens of this very ubatch as well, which is what we want
    llama_pos p_min = std::numeric_limits<llama_pos>::max();
    llama_pos p_max = std::numeric_limits<llama_pos>::min();

    std::bitset<LLAMA_MAX_SEQ> seqs;

    for (uint32_t i = 0; i < n_tokens; ++i) {
        p_min = std::min(p_min, ubatch.pos[i]);
        p_max = std::max(p_max, ubatch.pos[i]);
    }

    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        seqs.set(ubatch.seq_id_unq[s]);
    }

    const llama_pos w0 = p_min - (llama_pos) n;

    // (seq_id, pos) -> token, for every cell that could be a predecessor of a ubatch token
    std::unordered_map<uint64_t, llama_token> hist;

    const auto key = [](llama_seq_id seq_id, llama_pos pos) {
        return ((uint64_t) seq_id << 32) | (uint32_t) pos;
    };

    // handle M-RoPE gaps: multiple tokens share the same temporal pos
    // TODO @ngxson : improve this in the future
    std::array<std::pair<llama_pos, llama_token>, LLAMA_MAX_SEQ> below;

    // Q38FN-CPU-HOST-DEPTH-1 (default ON, LLAMA_KV_PREV_FAST=0 disables): stops the cell walk once every key the lookup asks for is found.
    // Text ubatches only: an embd ubatch resolves predecessors by ubatch order and can fall into M-RoPE gaps.
    static const bool prev_fast = [] {
        const char * e = getenv("LLAMA_KV_PREV_FAST");
        return (e == nullptr || e[0] == 0) ? true : (atoi(e) != 0);
    }();

    // Wave 31F (default ON, LLAMA_KV_PREV_PROBE=0 disables): validated O(n_tokens*n) direct probe of the cells apply_ubatch()
    // recorded, before any walk. The reverse walk below is still O(n_kv) whenever the newest predecessors are not in the
    // highest cells (np>1 unified cache: a slot whose prompt landed in a low hole; ring wrap), see llama_kv_prev_probe().
    static const bool prev_probe = [] {
        const char * e = getenv("LLAMA_KV_PREV_PROBE");
        return (e == nullptr || e[0] == 0) ? true : (atoi(e) != 0);
    }();

    bool probed = false;
    if (prev_fast && prev_probe && ubatch.token && n <= LLAMA_KV_PREV_HINT_N) {
        std::vector<std::pair<llama_seq_id, llama_pos>> needed_v;
        needed_v.reserve((size_t) n_tokens*n);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            for (uint32_t d = 1; d <= n; ++d) {
                const llama_pos p = ubatch.pos[i] - (llama_pos) d;
                if (p >= 0) {
                    needed_v.emplace_back(ubatch.seq_id[i][0], p);
                }
            }
        }
        const auto & hints = other ? other->prev_hints : prev_hints; // [TAG_KV_CACHE_SHARE_CELLS]: the owner records
        probed = llama_kv_prev_probe(v_cells, n_stream, hints, needed_v, hist);
        if (!probed) {
            hist.clear();
        }
    }

    if (probed) {
        // hist holds every key the lookup asks for; `below` stays unused
        below.fill({ -1, LLAMA_TOKEN_NULL });
    } else if (prev_fast && ubatch.token) {
        std::unordered_set<uint64_t> needed;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            for (uint32_t d = 1; d <= n; ++d) {
                const llama_pos p = ubatch.pos[i] - (llama_pos) d;
                if (p >= 0) {
                    needed.insert(key(ubatch.seq_id[i][0], p));
                }
            }
        }
        llama_kv_prev_collect(v_cells, n_stream, seqs, w0, p_max, &needed, hist, below);
    } else {
        llama_kv_prev_collect(v_cells, n_stream, seqs, w0, p_max, nullptr, hist, below);
    }

    // the token at pos p, or the nearest earlier one when p falls in an M-RoPE gap
    const auto lookup = [&](llama_seq_id seq_id, llama_pos p) -> llama_token {
        for (llama_pos q = p; q >= w0; --q) {
            const auto it = hist.find(key(seq_id, q));
            if (it != hist.end()) {
                return it->second;
            }
        }
        return below[seq_id].second;
    };

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (!ubatch.token) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (!ubatch.token) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = lookup(seq_id, p);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }
    for (const auto & [_, buf] : kmean_ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += layer.k ? ggml_nbytes(layer.k) :
            layer.oars_k_pack ? ggml_nbytes(layer.oars_k_pack) + ggml_nbytes(layer.oars_k_ring) : 0;
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) :
            layer.oars_v_pack ? ggml_nbytes(layer.oars_v_pack) + ggml_nbytes(layer.oars_v_ring) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * cur,
                ggml_tensor * shift,
                ggml_tensor * rot,
                ggml_tensor * factors,
                      float   freq_base,
                      float   freq_scale,
                   uint32_t   il,
                       bool   inplace) const {
    const auto & n_ctx_orig = cparams.n_ctx_orig_yarn;

    const auto & yarn_ext_factor  = cparams.yarn_ext_factor;
    const auto & yarn_beta_fast   = cparams.yarn_beta_fast;
    const auto & yarn_beta_slow   = cparams.yarn_beta_slow;
    // The decode graph stores K = m * R(p*theta) k, where m = attn_factor * (ext_factor != 0 ? 1 + 0.1*ln(1/freq_scale) : 1)
    // is the magnitude factor that rope_yarn() (CPU/CUDA/HIP/SYCL/Vulkan/Metal/OpenCL/...) multiplies into cos/sin.
    // The shift must be a pure rotation: re-applying m scaled K by m on every shift (+d then -d gave m^2 * K).
    // Pass the reciprocal of the factor rope_yarn() folds in itself, so the effective magnitude is exactly 1, and keep
    // ext_factor / beta_fast / beta_slow / freq_scale untouched since they define the rotation angles.
    // freq_scale is the per-layer value (SWA layers may differ), the same one rope_yarn() sees.
    const float yarn_attn_factor = yarn_ext_factor != 0.0f ? 1.0f / (1.0f + 0.1f * logf(1.0f / freq_scale)) : 1.0f;

    const auto & n_rot     = hparams.n_rot(il);
    const auto & rope_type = hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : hparams.rope_type;
    ggml_tensor * tmp;

    if (ggml_is_quantized(cur->type)) {
        // dequantize to f32 -> RoPE -> quantize back
        tmp = ggml_cast(ctx, cur, GGML_TYPE_F32);

        // rotate back (only when K rotation is active; rot == nullptr if LLAMA_ATTN_ROT_K=0 or DISABLE=1)
        if (rot) {
            tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
        }

        tmp = ggml_rope_ext(ctx, tmp,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow);

        // rotate fwd
        if (rot) {
            tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
        }

        tmp = ggml_cpy(ctx, tmp, cur);
    } else {
        // we rotate only the first n_rot dimensions
        tmp = inplace ?
            ggml_rope_ext_inplace(ctx, cur,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow) :
            ggml_rope_ext(ctx, cur,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow);
    }

    return tmp;
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    // note: assumes k_rot^2 == I
    ggml_tensor * k_rot = nullptr;

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift) {
        kv_self->set_input_k_shift(k_shift);
    }

    if (k_rot) {
        kv_self->set_input_k_rot(k_rot);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    const int64_t n_main = int64_t(get_size())*n_stream;
    const int64_t n_tail = tail_len && exact_type(type_k()) ? tails[0].slots.size()*n_stream : 0;
    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_main + n_tail);
    ggml_set_input(inp->k_shift);
    auto * main_shift = n_tail ? ggml_view_1d(ctx, inp->k_shift, n_main, 0) : inp->k_shift;
    auto * tail_shift = n_tail ? ggml_view_1d(ctx, inp->k_shift, n_tail, n_main*sizeof(int32_t)) : nullptr;

    inp->k_rot = build_input_k_rot(ctx);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const int64_t n_head_kv    = hparams.n_head_kv(il);
        const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        const auto n_rot         = hparams.n_rot(il);
        const auto n_embd_head_k = hparams.n_embd_head_k(il);
        const auto n_embd_nope   = hparams.n_lora_kv > 0 ? n_embd_head_k - n_rot : 0;

        const float freq_base_l  = model.get_rope_freq_base (cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);

        // With the attention Hadamard rotation (quantized K) the cache holds H(rope(k)) with H spanning the FULL head, so the
        // shift must dequantize, un-rotate and re-rotate whole heads; a view of the n_rot dims only mixes unrelated rows
        // and also makes the quantized ggml_cpy destination non-contiguous (aborts on CPU). rope still rotates only n_rot dims.
        const bool full_head = inp->k_rot && n_embd_nope == 0 && ggml_is_quantized(layer.k->type);
        const int64_t n_view = full_head ? n_embd_head_k : n_rot;

        ggml_tensor * k = head_major ?
            // [n_view, n_head_kv, kv_size] over the per-head contiguous storage (n_stream == 1)
            ggml_view_3d(ctx, layer.k,
                n_view, n_head_kv, get_size(),
                ggml_row_size(layer.k->type, n_embd_head_k)*get_size(),
                ggml_row_size(layer.k->type, n_embd_head_k),
                ggml_row_size(layer.k->type, n_embd_nope)) :
            ggml_view_3d(ctx, layer.k,
                n_view, n_head_kv, get_size()*n_stream,
                ggml_row_size(layer.k->type, n_embd_head_k),
                ggml_row_size(layer.k->type, n_embd_k_gqa),
                ggml_row_size(layer.k->type, n_embd_nope));

        if (layer.tail_k) {
            auto * tk = ggml_view_3d(ctx, layer.tail_k, n_view, n_head_kv, n_tail,
                    sizeof(ggml_fp16_t)*n_embd_head_k, layer.tail_k->nb[1], sizeof(ggml_fp16_t)*n_embd_nope);
            ggml_build_forward_expand(gf, build_rope_shift(cparams, ctx, tk, tail_shift, nullptr,
                                                        rope_factors, freq_base_l, freq_scale_l, il));
        }
        ggml_tensor * cur = build_rope_shift(cparams, ctx, k, main_shift, inp->k_rot, rope_factors, freq_base_l, freq_scale_l, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

//
// chunk-KV reuse
//

bool llama_kv_cache::chunk_supported(std::string * why) const {
    auto fail = [&](const char * msg) {
        if (why) {
            *why = msg;
        }
        return false;
    };

    if (tail_len) {
        return fail("exact KV tail");
    }
    if (oars) {
        return fail("OARSKV packed KV cache");
    }
    if (other) {
        return fail("cache mirrors another cache");
    }
    if (head_major) {
        return fail("LLAMA_KV_HEAD_MAJOR=1 per-head KV layout");
    }
    if (swa_type != LLAMA_SWA_TYPE_NONE) {
        return fail("sliding-window attention");
    }
    if (!get_can_shift()) {
        return fail("K-shift unsupported for this model");
    }
    if (hparams.rope_type == LLAMA_ROPE_TYPE_NONE) {
        return fail("model has no RoPE (K carries no position)");
    }
    return true;
}

bool llama_kv_cache::chunk_export(llama_io_write_i & io, llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    std::string why;
    if (!chunk_supported(&why)) {
        LLAMA_LOG_WARN("%s: chunk export refused: %s\n", __func__, why.c_str());
        return false;
    }

    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return false;
    }

    const uint32_t strm  = seq_to_stream[seq_id];
    const auto &   cells = v_cells[strm];

    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0) {
        const llama_pos max_pos = cells.seq_pos_max(seq_id);
        if (max_pos == std::numeric_limits<llama_pos>::max()) return false;
        p1 = max_pos + 1;
    }
    if (p1 <= p0 || (uint64_t) (p1 - p0) > cells.size()) {
        return false;
    }

    cell_ranges_t cr { strm, {} };

    uint32_t cell_count = 0;
    uint32_t range_begin = cells.size();

    // every position of [p0, p1) must be present exactly once
    std::vector<bool> seen((size_t) (p1 - p0), false);

    for (uint32_t i = 0; i < cells.size(); ++i) {
        bool add = !cells.is_empty(i) && cells.seq_has(i, seq_id) && cells.pos_in(i, p0, p1);

        if (add) {
            const size_t k = (size_t) (cells.pos_get(i) - p0);
            if (seen[k]) {
                LLAMA_LOG_WARN("%s: chunk export refused: position %d appears twice\n", __func__, (int) cells.pos_get(i));
                return false;
            }
            seen[k] = true;

            ++cell_count;
            if (range_begin == cells.size()) {
                range_begin = i;
            }
        } else if (range_begin != cells.size()) {
            cr.data.emplace_back(range_begin, i);
            range_begin = cells.size();
        }
    }
    if (range_begin != cells.size()) {
        cr.data.emplace_back(range_begin, cells.size());
    }

    if (cell_count != (uint32_t) (p1 - p0)) {
        LLAMA_LOG_WARN("%s: chunk export refused: [%d, %d) holds %u cells, expected %d\n", __func__,
                (int) p0, (int) p1, cell_count, (int) (p1 - p0));
        return false;
    }

    io.write(&p0, sizeof(p0));
    io.write(&p1, sizeof(p1));
    io.write(&cell_count, sizeof(cell_count));

    state_write_meta(io, cr, seq_id);
    state_write_data(io, cr);

    return true;
}

bool llama_kv_cache::chunk_inject(llama_io_read_i & io, llama_seq_id seq_id, llama_pos delta) {
    std::string why;
    if (!chunk_supported(&why)) {
        LLAMA_LOG_WARN("%s: chunk inject refused: %s\n", __func__, why.c_str());
        return false;
    }

    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return false;
    }

    llama_pos p0, p1;
    uint32_t  cell_count;
    io.read(&p0, sizeof(p0));
    io.read(&p1, sizeof(p1));
    io.read(&cell_count, sizeof(cell_count));

    if (p0 < 0 || p1 <= p0 || (int64_t) p1 - p0 != cell_count) {
        LLAMA_LOG_ERROR("%s: malformed chunk header ([%d, %d), %u cells)\n", __func__, (int) p0, (int) p1, cell_count);
        return false;
    }

    const int64_t q0_wide = (int64_t) p0 + delta;
    const int64_t q1_wide = (int64_t) p1 + delta;
    if (q0_wide < 0 || q1_wide > std::numeric_limits<llama_pos>::max()) {
        LLAMA_LOG_ERROR("%s: shifted chunk range is out of bounds\n", __func__);
        return false;
    }
    const llama_pos q0 = (llama_pos) q0_wide;
    const llama_pos q1 = (llama_pos) q1_wide;

    const uint32_t strm = seq_to_stream[seq_id];

    auto & cells = v_cells[strm];

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: chunk of %u cells does not fit a cache of %u\n", __func__, cell_count, cells.size());
        return false;
    }

    // refuse to overlap positions the sequence already holds (checked BEFORE consuming the stream)
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id) && cells.pos_in(i, q0, q1)) {
            LLAMA_LOG_ERROR("%s: chunk range [%d, %d) overlaps position %d already in sequence %d\n", __func__,
                    (int) q0, (int) q1, (int) cells.pos_get(i), (int) seq_id);
            return false;
        }
    }

    llama_batch_allocr balloc(hparams.n_pos_per_embd());

    llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

    ubatch.seq_id_unq[0] = seq_id;

    std::vector<bool> seen(cell_count, false);
    for (uint32_t i = 0; i < cell_count; ++i) {
        llama_pos pos;
        uint32_t  n_seq_id;

        io.read(&pos,      sizeof(pos));
        io.read(&n_seq_id, sizeof(n_seq_id));

        if (n_seq_id != 1 || pos < p0 || pos >= p1 || seen[(size_t) (pos - p0)]) {
            LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
            return false;
        }
        seen[(size_t) (pos - p0)] = true;

        if (has_cell_ext()) {
            llama_kv_cell_ext ext;
            io.read(&ext, LLAMA_KV_CELL_EXT_WIRE_SIZE);

            // like seq_add(), only the base text position moves; the 2D (x, y) positions are text-equal for text chunks
            if (hparams.n_pos_per_embd() > 1) {
                ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
            }

            ubatch.token[i] = ext.tok;
        }

        {
            llama_seq_id src_seq;
            io.read(&src_seq, sizeof(src_seq));
        }

        ubatch.pos[i]      = (llama_pos) ((int64_t) pos + delta);
        ubatch.n_seq_id[i] = n_seq_id;
        ubatch.seq_id[i]   = &seq_id;
    }

    auto sinfo = find_slot(ubatch, false);
    if (sinfo.empty()) {
        LLAMA_LOG_ERROR("%s: failed to find %u available cells in kv cache\n", __func__, cell_count);
        return false;
    }

    // A supported cache is non-SWA; never overwrite a live cell on a failed read.
    for (const uint32_t idx : sinfo.idxs[0]) {
        if (!cells.is_empty(idx)) return false;
    }
    const auto old_cells = cells.cp(sinfo.idxs[0]);
    const auto old_head = v_heads[strm];
    apply_ubatch(sinfo, ubatch);
    if (kv_seq_rm_fast_enabled()) {
        recent_cells.clear();
    }

    GGML_ASSERT(sinfo.n_stream() == 1);
    GGML_ASSERT(sinfo.idxs[0].size() == cell_count);

    bool res = true;
    try {
        res = state_read_data(io, strm, cell_count, sinfo);
    } catch (...) {
        res = false;
    }

    if (!res) {
        cells.set(sinfo.idxs[0], old_cells);
        v_heads[strm] = old_head;
        LLAMA_LOG_ERROR("%s: failed to read chunk data\n", __func__);
        return false;
    }

    // the K just written is rotated for pos - delta: queue the re-rotation for the K-shift graph
    if (delta != 0) {
        for (uint32_t i = 0; i < cell_count; ++i) {
            cells.mark_shift(sinfo.idxs[0][i], delta);
        }
    }

    return true;
}

bool llama_kv_cache::chunk_range_free(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id) && cells.pos_in(i, p0, p1)) {
            return false;
        }
    }

    return true;
}

size_t llama_kv_cache::chunk_read_layer_k_f32(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t il, float * out, size_t capacity) const {
    if (p0 < 0 || p1 <= p0) return 0;
    const size_t n_pos = size_t(p1 - p0);
    size_t offset = 0, needed = 0;
    for (const auto & layer : layers) {
        const size_t width = hparams.n_embd_k_gqa(layer.il);
        if (width == 0 || n_pos > SIZE_MAX / width || offset > SIZE_MAX - n_pos*width) return 0;
        const size_t count = n_pos*width;
        if (layer.il == il) { needed = count; break; }
        offset += count;
    }
    if (!needed || (out && capacity < needed)) return 0;
    const size_t total = chunk_read_f32(seq_id, p0, p1, nullptr, nullptr);
    if (!total || offset > total || needed > total - offset) return 0;
    if (!out) return needed;
    std::vector<float> all(total);
    if (chunk_read_f32(seq_id, p0, p1, all.data(), nullptr) != total) return 0;
    std::copy(all.begin() + offset, all.begin() + offset + needed, out);
    return needed;
}

bool llama_kv_cache::get_layer_device_view(llama_seq_id seq_id, uint32_t il, ggml_bifocal_kv_view & view) const {
    if (tail_len || head_major || oars || get_has_shift() || size_t(seq_id) >= seq_to_stream.size()) {
        return false;
    }
    const auto strm = seq_to_stream[seq_id];
    const auto it = std::find_if(layers.begin(), layers.end(), [il](const kv_layer & l) { return l.il == il; });
    if (it == layers.end() || strm >= it->k_stream.size() || strm >= it->v_stream.size()) {
        return false;
    }
    const auto * k = it->k_stream[strm];
    const auto * v = it->v_stream[strm];
    const auto supported = [](const ggml_tensor * t, bool trans) {
        return t && t->buffer && !ggml_backend_buffer_is_host(t->buffer) && ggml_is_contiguous(t) &&
            (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16 ||
             (!trans && (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0)));
    };
    if (!supported(k, false) || !supported(v, v_trans) || k->ne[0] != v->ne[0] ||
            k->ne[0] != hparams.n_embd_k_gqa(il) || k->ne[1] != v->ne[1] || k->ne[1] != v_cells[strm].size()) {
        return false;
    }
    int32_t block = 64;
    while (attn_rot_k && n_embd_head_k_all % (2 * block) == 0) {
        block *= 2;
    }
    view = { k, v, v_trans, int32_t(k->ne[1]), attn_rot_k, attn_rot_v, block, 64 };
    return true;
}

bool llama_kv_cache::read_layer_pos_cells(llama_seq_id seq_id, llama_pos length,
        std::vector<int32_t> & pos_to_cell, int32_t & dirty_start) const {
    if (size_t(seq_id) >= seq_to_stream.size() || length < 0) {
        return false;
    }
    const auto & cells = v_cells[seq_to_stream[seq_id]];
    if (size_t(length) > cells.size()) {
        return false;
    }
    if (cells.qsa_dense_prefix(seq_id) >= uint32_t(length)) {
        dirty_start = 0;
        if (pos_to_cell.size() <= size_t(length)) {
            while (size_t(dirty_start) < pos_to_cell.size() && pos_to_cell[dirty_start] == dirty_start) {
                ++dirty_start;
            }
        }
        pos_to_cell.resize(length);
        std::iota(pos_to_cell.begin() + dirty_start, pos_to_cell.end(), dirty_start);
        return true;
    }
    std::vector<int32_t> next(length, -1);
    for (uint32_t i = cells.used_min(), end = cells.used_max_p1(); i < end; ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id) && cells.pos_in(i, 0, length)) {
            auto & cell = next[cells.pos_get(i)];
            if (cell >= 0) {
                return false;
            }
            cell = i;
        }
    }
    if (std::find(next.begin(), next.end(), -1) != next.end()) {
        return false;
    }
    dirty_start = 0;
    if (pos_to_cell.size() <= next.size()) {
        dirty_start = std::mismatch(pos_to_cell.begin(), pos_to_cell.end(), next.begin()).second - next.begin();
    }
    pos_to_cell.swap(next);
    return true;
}

size_t llama_kv_cache::read_layer_f32(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t il,
        float * k_out, float * v_out, size_t capacity) const {
    if (tail_len || head_major || oars || get_has_shift() || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() || p0 < 0 || p1 <= p0) {
        return 0;
    }
    const kv_layer * lay = nullptr;
    for (const auto & layer : layers) {
        if (layer.il == il) { lay = &layer; break; }
    }
    if (!lay || (k_out && !lay->k) || (v_out && !lay->v)) {
        return 0;
    }
    const uint32_t strm  = seq_to_stream[seq_id];
    const auto &   cells = v_cells[strm];
    const size_t   n_pos = (size_t) (p1 - p0);
    const size_t   wk    = hparams.n_embd_k_gqa(il);
    const size_t   wv    = hparams.n_embd_v_gqa(il);
    if (n_pos > cells.size() || wk == 0 || wk != wv) {
        return 0;
    }
    const size_t needed = n_pos*wk;
    if ((k_out || v_out) && capacity < needed) {
        return 0;
    }
    if (!k_out && !v_out) {
        return needed;
    }
    std::vector<int64_t> idx(n_pos, -1);
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id) && cells.pos_in(i, p0, p1)) {
            const size_t k = (size_t) (cells.pos_get(i) - p0);
            if (idx[k] >= 0) return 0;
            idx[k] = i;
        }
    }
    for (const int64_t i : idx) {
        if (i < 0) return 0;
    }
    auto to_f32 = [](ggml_type t, const void * src, float * dst, size_t n) {
        if (t == GGML_TYPE_F32) {
            memcpy(dst, src, n*sizeof(float));
        } else if (t == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, dst, (int64_t) n);
        } else if (t == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, (int64_t) n);
        } else {
            const auto * tt = ggml_get_type_traits(t);
            GGML_ASSERT(tt && tt->to_float);
            tt->to_float(src, dst, (int64_t) n);
        }
    };
    // Copy only the occupied cell span [lo, hi] once (one transfer per tensor or per transposed column).
    const int64_t lo = *std::min_element(idx.begin(), idx.end());
    const int64_t hi = *std::max_element(idx.begin(), idx.end());
    const size_t  span = (size_t) (hi - lo + 1);
    auto gather = [&](const ggml_tensor * t, bool trans, size_t width, float * out) {
        if (!trans) {
            const size_t row = ggml_row_size(t->type, width);
            std::vector<uint8_t> buf(span*row);
            ggml_backend_tensor_get(t, buf.data(), (size_t) lo*row, buf.size());
            for (size_t p = 0; p < n_pos; ++p) {
                to_f32(t->type, buf.data() + (size_t) (idx[p] - lo)*row, out + p*width, width);
            }
        } else {
            const size_t el = ggml_type_size(t->type);
            std::vector<uint8_t> buf(span*el);
            for (size_t j = 0; j < width; ++j) {
                ggml_backend_tensor_get(t, buf.data(), ((size_t) lo + j*cells.size())*el, buf.size());
                for (size_t p = 0; p < n_pos; ++p) {
                    to_f32(t->type, buf.data() + (size_t) (idx[p] - lo)*el, out + p*width + j, 1);
                }
            }
        }
    };
    // A normalized Hadamard rotation is its own inverse.
    auto unrotate = [&](float * data, size_t block) {
        const float scale = 1.0f / sqrtf(float(block));
        for (size_t i = 0; i < needed; i += block) {
            for (size_t step = 1; step < block; step *= 2) {
                for (size_t j = i; j < i + block; j += 2 * step) {
                    for (size_t k = j; k < j + step; ++k) {
                        const float x = data[k], y = data[k + step];
                        data[k] = x + y;
                        data[k + step] = x - y;
                    }
                }
            }
            for (size_t j = i; j < i + block; ++j) {
                data[j] *= scale;
            }
        }
    };
    if (k_out) {
        gather(lay->k_stream[strm], false, wk, k_out);
        if (attn_rot_k) {
            size_t block = 64;
            while (n_embd_head_k_all % (2 * block) == 0) {
                block *= 2;
            }
            unrotate(k_out, block);
        }
    }
    if (v_out) {
        if (v_trans && ggml_blck_size(lay->v->type) != 1) return 0;
        gather(lay->v_stream[strm], v_trans, wv, v_out);
        if (attn_rot_v) {
            unrotate(v_out, 64);
        }
    }
    return needed;
}

size_t llama_kv_cache::chunk_read_f32(llama_seq_id seq_id, llama_pos p0, llama_pos p1, float * k_out, float * v_out, size_t * n_v_out) const {
    if (!chunk_supported() || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() || p0 < 0 || p1 <= p0) {
        return 0;
    }

    const uint32_t strm  = seq_to_stream[seq_id];
    const auto &   cells = v_cells[strm];

    const size_t n_pos = (size_t) (p1 - p0);
    if (n_pos > cells.size()) return 0;

    std::vector<int64_t> idx(n_pos, -1);
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id) && cells.pos_in(i, p0, p1)) {
            const size_t pos_idx = (size_t) (cells.pos_get(i) - p0);
            if (idx[pos_idx] >= 0) return 0;
            idx[pos_idx] = i;
        }
    }
    for (size_t k = 0; k < n_pos; ++k) {
        if (idx[k] < 0) {
            return 0;
        }
    }

    auto to_f32 = [](ggml_type t, const void * src, float * dst, size_t n) {
        if (t == GGML_TYPE_F32) {
            memcpy(dst, src, n*sizeof(float));
        } else if (t == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, dst, (int64_t) n);
        } else if (t == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, (int64_t) n);
        } else {
            const auto * tt = ggml_get_type_traits(t);
            GGML_ASSERT(tt && tt->to_float);
            tt->to_float(src, dst, (int64_t) n);
        }
    };

    size_t n_k = 0;
    size_t n_v = 0;

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * k = layer.k_stream[strm];
        auto * v = layer.v_stream[strm];

        const size_t k_row = ggml_row_size(k->type, n_embd_k_gqa);

        std::vector<uint8_t> buf(k_row);
        for (size_t p = 0; p < n_pos; ++p) {
            if (k_out) {
                ggml_backend_tensor_get(k, buf.data(), (size_t) idx[p]*k_row, k_row);
                to_f32(k->type, buf.data(), k_out + n_k, n_embd_k_gqa);
            }
            n_k += n_embd_k_gqa;
        }

        if (v && v_out) {
            if (!v_trans) {
                const size_t v_row = ggml_row_size(v->type, n_embd_v_gqa);
                std::vector<uint8_t> vb(v_row);
                for (size_t p = 0; p < n_pos; ++p) {
                    ggml_backend_tensor_get(v, vb.data(), (size_t) idx[p]*v_row, v_row);
                    to_f32(v->type, vb.data(), v_out + n_v + p*n_embd_v_gqa, n_embd_v_gqa);
                }
            } else {
                const size_t el = ggml_type_size(v->type);
                std::vector<uint8_t> eb(el);
                for (size_t p = 0; p < n_pos; ++p) {
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        ggml_backend_tensor_get(v, eb.data(), ((size_t) idx[p] + (size_t) j*cells.size())*el, el);
                        to_f32(v->type, eb.data(), v_out + n_v + p*n_embd_v_gqa + j, 1);
                    }
                }
            }
        }
        if (v) {
            n_v += n_pos*n_embd_v_gqa;
        }
    }

    if (n_v_out) {
        *n_v_out = n_v;
    }

    return n_k;
}

bool llama_kv_cache::chunk_rope_selfcheck(llama_context * lctx, llama_pos delta, double * nmse_out) {
    std::string why;
    if (!chunk_supported(&why)) {
        LLAMA_LOG_WARN("%s: rope self-check skipped: %s\n", __func__, why.c_str());
        return false;
    }
    if (delta <= 0 || (int64_t) delta + 7*31 > std::numeric_limits<int32_t>::max()) {
        return false;
    }

    constexpr int64_t n_tok = 32;

    struct cfg_t {
        uint32_t il;
        uint32_t n_rot;
        uint32_t n_head_kv;
        float    base;
        float    scale;
        ggml_tensor * factors;
    };

    const auto & cparams = lctx->get_cparams();

    std::vector<cfg_t> cfgs;
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        cfg_t c = {
            il,
            (uint32_t) hparams.n_rot(il),
            (uint32_t) hparams.n_head_kv(il),
            model.get_rope_freq_base (cparams, il),
            model.get_rope_freq_scale(cparams, il),
            model.get_rope_factors(cparams, il),
        };

        bool dup = false;
        for (const auto & o : cfgs) {
            dup = dup || (o.n_rot == c.n_rot && o.n_head_kv == c.n_head_kv && o.base == c.base && o.scale == c.scale && o.factors == c.factors);
        }
        if (!dup) {
            cfgs.push_back(c);
        }
    }

    if (cfgs.empty()) return false;
    auto * sched = lctx->get_sched();

    ggml_backend_sched_reset(sched);

    auto * res = lctx->get_gf_res_reserve();

    res->reset();

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    ggml_tensor * pos_fwd = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * pos_bwd = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_set_input(pos_fwd);
    ggml_set_input(pos_bwd);

    std::vector<ggml_tensor *> xs, ys;
    for (const auto & c : cfgs) {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.n_rot, c.n_head_kv, n_tok);
        ggml_set_input(x);

        ggml_tensor * fwd = build_rope_shift(cparams, ctx, x,   pos_fwd, nullptr, c.factors, c.base, c.scale, c.il, false);
        ggml_tensor * bwd = build_rope_shift(cparams, ctx, fwd, pos_bwd, nullptr, c.factors, c.base, c.scale, c.il, false);

        ggml_set_output(bwd);
        ggml_build_forward_expand(gf, bwd);

        xs.push_back(x);
        ys.push_back(bwd);
    }

    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        LLAMA_LOG_ERROR("%s: failed to allocate compute graph for the rope self-check\n", __func__);
        return false;
    }

    // deterministic, non-trivial K and a spread of angles around delta
    std::vector<int32_t> pf(n_tok), pb(n_tok);
    for (int64_t t = 0; t < n_tok; ++t) {
        pf[t] =  (int32_t) (delta + 7*t);
        pb[t] = -(int32_t) (delta + 7*t);
    }
    ggml_backend_tensor_set(pos_fwd, pf.data(), 0, n_tok*sizeof(int32_t));
    ggml_backend_tensor_set(pos_bwd, pb.data(), 0, n_tok*sizeof(int32_t));

    std::vector<std::vector<float>> in(xs.size());
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (size_t c = 0; c < xs.size(); ++c) {
        in[c].resize(ggml_nelements(xs[c]));
        for (auto & v : in[c]) {
            rng = rng*6364136223846793005ull + 1442695040888963407ull;
            v = (float) ((int32_t) (rng >> 33) % 2001 - 1000) / 500.0f;
        }
        ggml_backend_tensor_set(xs[c], in[c].data(), 0, in[c].size()*sizeof(float));
    }

    if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute the rope self-check\n", __func__);
        return false;
    }
    lctx->synchronize();

    double worst = 0.0;
    for (size_t c = 0; c < xs.size(); ++c) {
        std::vector<float> out(in[c].size());
        ggml_backend_tensor_get(ys[c], out.data(), 0, out.size()*sizeof(float));

        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < out.size(); ++i) {
            const double d = (double) out[i] - (double) in[c][i];
            num += d*d;
            den += (double) in[c][i]*(double) in[c][i];
        }
        const double error = den > 0.0 ? num/den : num;
        if (!std::isfinite(error)) {
            ggml_backend_sched_reset(sched);
            return false;
        }
        worst = std::max(worst, error);
    }

    ggml_backend_sched_reset(sched);

    if (nmse_out) {
        *nmse_out = worst;
    }

    return true;
}

// Save cell ordinals, since a sequence restore can land in different physical cells.
void llama_kv_cache::tail_save(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & ring = tails[cr.strm];
    const auto & cells = v_cells[cr.strm];
    std::map<uint32_t, uint32_t> rows;
    for (uint32_t i = 0; i < ring.slots.size(); ++i) {
        const auto & slot = ring.slots[i];
        if (slot.pos >= 0 && !cells.is_empty(slot.cell) && cells.pos_get(slot.cell) == slot.pos) {
            rows[slot.cell] = cr.strm*ring.slots.size() + i;
        }
    }
    std::vector<std::pair<uint32_t, uint32_t>> selected;
    uint32_t offset = 0;
    for (const auto & [first, end] : cr.data) {
        for (auto it = rows.lower_bound(first); it != rows.end() && it->first < end; ++it) {
            selected.emplace_back(offset + it->first - first, it->second);
        }
        offset += end - first;
    }
    const uint32_t count = selected.size();
    io.write(&count, sizeof(count));
    for (const auto & [ordinal, row] : selected) {
        io.write(&ordinal, sizeof(ordinal));
        for (const auto & layer : layers) {
            for (auto * t : {layer.tail_k, layer.tail_v}) {
                if (t) {
                    io.write_tensor(t, row*t->nb[1], t->nb[1]);
                }
            }
        }
    }
}

void llama_kv_cache::tail_load(llama_io_read_i & io, uint32_t stream, const slot_info & sinfo) {
    uint32_t count;
    io.read(&count, sizeof(count));
    if (count > sinfo.size() || count > tails[stream].slots.size()) {
        throw std::runtime_error("invalid exact KV tail count");
    }
    uint32_t next = 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t ordinal;
        io.read(&ordinal, sizeof(ordinal));
        if (ordinal < next || ordinal >= sinfo.size()) {
            throw std::runtime_error("invalid exact KV tail cell");
        }
        next = ordinal + 1;
        const uint32_t row = tail_claim(stream, sinfo.idxs[0][ordinal]);
        if (row == UINT32_MAX) {
            throw std::runtime_error("exact KV tail exhausted during restore");
        }
        for (const auto & layer : layers) {
            for (auto * t : {layer.tail_k, layer.tail_v}) {
                if (t) {
                    io.read_tensor(t, row*t->nb[1], t->nb[1]);
                }
            }
        }
    }
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_UNUSED(flags);

    // Distinguish the unrotated tail format before modifying any destination cells.
    const uint32_t format = n_stream | (tail_len << 16);
    io.write(&format, sizeof(format));

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // HSF-5.P lag-mode mirror save: only the prefix covered by the recurrent checkpoint (default -1: no cap)
            if (state_write_pos_cap >= 0) {
                add_cell = add_cell && cells.pos_get(i) <= state_write_pos_cap;
            }

            // check the cell is not SWA-masked (respect state_write_pos_cap so capped SWA snapshot matches classic n-4 cut)
            if (add_cell && seq_id != -1) {
                const llama_pos swa_pos_max = state_write_pos_cap >= 0 ? std::min(cells.seq_pos_max(seq_id), state_write_pos_cap) : cells.seq_pos_max(seq_id);
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), swa_pos_max);

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
        if (tail_len) {
            tail_save(io, cr);
        }
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_UNUSED(flags);

    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != (n_stream | (tail_len << 16))) {
        throw std::runtime_error("KV stream count or exact tail length mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    } else {
        seq_rm(seq_id, -1, -1);
    }

    const bool cont = (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0;

    try {
        for (uint32_t s = 0; s < n_stream; ++s) {
            uint32_t cell_count;
            io.read(&cell_count, sizeof(cell_count));

            if (cell_count == 0) {
                // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
                if (sinfos_in && !(*sinfos_in)[s].empty()) {
                    throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
                }
                continue;
            }

            const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

            slot_info sinfo;

            bool res = true;
            res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr, cont);
            res = res && state_read_data(io, strm, cell_count, sinfo);

            if (!res) {
                throw std::runtime_error("failed to restore kv cache");
            }

            if (tail_len) {
                tail_load(io, strm, sinfo);
            }
            if (sinfos_out) {
                (*sinfos_out)[s] = sinfo;
            }
        }
    } catch (...) {
        if (seq_id == -1) {
            clear(true);
        } else {
            seq_rm(seq_id, -1, -1);
        }
        throw;
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, LLAMA_KV_CELL_EXT_WIRE_SIZE);
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

// RF6-E: the session format stays row-per-cell ([n_embd_gqa] per cell, heads interleaved), so a
// head-major cache emits/consumes one [n_embd_head] slice per (cell, head). t is a single-stream view
// whose bytes are laid out as [n_embd_head, kv_size, n_head_kv]. Bulk-transfer one contiguous slab
// per KV head (n_head_kv DMA ops instead of cell_count * n_head_kv) and transpose on host.
void llama_kv_cache::state_write_rows_head_major(llama_io_write_i & io, ggml_tensor * t, uint32_t n_head_kv, uint32_t c0, uint32_t c1) const {
    const size_t count = (size_t) (c1 - c0);
    if (count == 0) {
        return;
    }
    const size_t row_gqa  = ggml_row_size(t->type, t->ne[0]);
    GGML_ASSERT(n_head_kv > 0 && row_gqa % n_head_kv == 0);
    const size_t row_head = row_gqa / n_head_kv;
    const size_t slab     = row_head * get_size();
    const size_t h_bytes  = count * row_head;
    std::vector<uint8_t> heads(n_head_kv * h_bytes);
    for (uint32_t h = 0; h < n_head_kv; ++h) {
        ggml_backend_tensor_get(t, heads.data() + h * h_bytes, h * slab + (size_t) c0 * row_head, h_bytes);
    }
    std::vector<uint8_t> out(count * row_gqa);
    for (size_t i = 0; i < count; ++i) {
        uint8_t * dst_row = out.data() + i * row_gqa;
        for (uint32_t h = 0; h < n_head_kv; ++h) {
            memcpy(dst_row + h * row_head, heads.data() + h * h_bytes + i * row_head, row_head);
        }
    }
    io.write(out.data(), out.size());
}

void llama_kv_cache::state_read_rows_head_major(llama_io_read_i & io, ggml_tensor * t, uint32_t n_head_kv, uint32_t cell_count, const slot_info & sinfo) const {
    if (cell_count == 0) {
        return;
    }
    const size_t row_gqa  = ggml_row_size(t->type, t->ne[0]);
    GGML_ASSERT(n_head_kv > 0 && row_gqa % n_head_kv == 0);
    const size_t row_head = row_gqa / n_head_kv;
    const size_t slab     = row_head * get_size();
    std::vector<uint8_t> in((size_t) cell_count * row_gqa);
    io.read(in.data(), in.size());
    if (sinfo.is_contiguous()) {
        const size_t h_bytes = (size_t) cell_count * row_head;
        std::vector<uint8_t> heads(n_head_kv * h_bytes);
        for (size_t i = 0; i < cell_count; ++i) {
            const uint8_t * src_row = in.data() + i * row_gqa;
            for (uint32_t h = 0; h < n_head_kv; ++h) {
                memcpy(heads.data() + h * h_bytes + i * row_head, src_row + h * row_head, row_head);
            }
        }
        const size_t c0 = (size_t) sinfo.head();
        for (uint32_t h = 0; h < n_head_kv; ++h) {
            ggml_backend_tensor_set(t, heads.data() + h * h_bytes, h * slab + c0 * row_head, h_bytes);
        }
    } else {
        for (uint32_t i = 0; i < cell_count; ++i) {
            const size_t c = (size_t) sinfo.idxs[0][i];
            const uint8_t * src_row = in.data() + (size_t) i * row_gqa;
            for (uint32_t h = 0; h < n_head_kv; ++h) {
                ggml_backend_tensor_set(t, src_row + h * row_head, h * slab + c * row_head, row_head);
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));

#ifdef LLAMA_LB7_PROBES
    // UFH14-LB7.1 probe: the save writes one transfer per contiguous cell range per layer (K and V). Also printed by
    // the size pass (llama_state_seq_get_size), which copies nothing: the parser keys copies on the io_write line.
    {
        size_t lb7p_cells = 0;
        for (const auto & range : cr.data) {
            lb7p_cells += range.second - range.first;
        }
        LLAMA_LOG_INFO("lb7p: kv_write strm=%u n_ranges=%zu cells=%zu n_layer=%u v_trans=%u\n",
                cr.strm, cr.data.size(), lb7p_cells, n_layer, v_trans);
    }
#endif

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            if (head_major) {
                state_write_rows_head_major(io, k, hparams.n_head_kv(il), range.first, range.second);
                continue;
            }
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                if (head_major) {
                    state_write_rows_head_major(io, v, hparams.n_head_kv(il), range.first, range.second);
                    continue;
                }
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in, bool cont) {
    if (kv_seq_rm_fast_enabled()) {
        recent_cells.clear();
    }
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        seq_rm(dest_seq_id, -1, -1);

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache (%u > %u)\n", __func__, cell_count, cells.size());
            return false;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (pos < 0) {
                LLAMA_LOG_ERROR("%s: invalid kv cell position\n", __func__);
                return false;
            }
            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, LLAMA_KV_CELL_EXT_WIRE_SIZE);

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            if (cont) {
                sinfo = find_slot(ubatch, true);
            }
            if (sinfo.empty()) {
                sinfo = find_slot(ubatch, false);
            }
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);
        if (kv_seq_rm_fast_enabled()) {
            recent_cells.clear();
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore
        if (affine.enabled()) {
            affine.reset_all();
        }

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, LLAMA_KV_CELL_EXT_WIRE_SIZE);
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // restored K rows carry no index keys: force-keep every cell until it is rewritten
    for (auto & [_, st] : lsa_states) {
        st->invalidate_all();
    }

    uint32_t v_trans;
    uint32_t n_layer;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (v_trans != (uint32_t) this->v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

#ifdef LLAMA_LB7_PROBES
    // UFH14-LB7.1 probe: which read path this restore takes. contiguous=0 is the per-cell scatter path
    // (one read_tensor per cell per layer for K and V); n_runs = contiguous runs of destination cells.
    {
        size_t lb7p_n_runs = 0;
        if (!sinfo.idxs.empty() && !sinfo.idxs[0].empty()) {
            lb7p_n_runs = 1;
            for (size_t i = 1; i < sinfo.idxs[0].size(); ++i) {
                lb7p_n_runs += sinfo.idxs[0][i] != sinfo.idxs[0][i - 1] + 1 ? 1 : 0;
            }
        }
        LLAMA_LOG_INFO("lb7p: kv_read strm=%u cells=%u contiguous=%d n_runs=%zu n_layer=%u v_trans=%u\n",
                strm, cell_count, (int) sinfo.is_contiguous(), lb7p_n_runs, n_layer, v_trans);
    }
#endif

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        if (cell_count && head_major) {
            state_read_rows_head_major(io, k, hparams.n_head_kv(il), cell_count, sinfo);
        } else if (cell_count) {
            if (sinfo.is_contiguous()) {
                // Fast path: contiguous cells, single memcpy
                io.read_tensor(k, sinfo.head() * k_size_row, cell_count * k_size_row);
            } else {
                // Slow path: scatter to non-contiguous positions
                for (uint32_t i = 0; i < cell_count; ++i) {
                    const size_t dst_offset = sinfo.idxs[0][i] * k_size_row;
                    io.read_tensor(k, dst_offset, k_size_row);
                }
            }
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            if (cell_count && head_major) {
                state_read_rows_head_major(io, v, hparams.n_head_kv(il), cell_count, sinfo);
            } else if (cell_count) {
                if (sinfo.is_contiguous()) {
                    // Fast path: contiguous cells, single memcpy
                    io.read_tensor(v, sinfo.head() * v_size_row, cell_count * v_size_row);
                } else {
                    // Slow path: scatter to non-contiguous positions
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        const size_t dst_offset = sinfo.idxs[0][i] * v_size_row;
                        io.read_tensor(v, dst_offset, v_size_row);
                    }
                }
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            if (cell_count) {
                if (sinfo.is_contiguous()) {
                    // Fast path: contiguous cells
                    const uint32_t h = sinfo.head();
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        const size_t dst_offset = (h + j * cells.size()) * v_size_el;
                        io.read_tensor(v, dst_offset, cell_count * v_size_el);
                    }
                } else {
                    // Slow path: scatter to non-contiguous positions
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        for (uint32_t i = 0; i < cell_count; ++i) {
                            const size_t dst_offset = (sinfo.idxs[0][i] + j * cells.size()) * v_size_el;
                            io.read_tensor(v, dst_offset, v_size_el);
                        }
                    }
                }
            }
        }
    }

    return true;
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    if (kv->get_oarskv() && !kv->oars_advance(sinfos[i_cur])) {
        return false;
    }
    if (kv->get_exact_tail() && !kv->tail_advance(sinfos[i_cur], ubatches[i_cur])) {
        return false;
    }
    n_kv = kv->get_n_kv(sinfos[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_n_kv_pos_contiguous() const {
    if (ubatches.empty() || sinfos.empty() || i_cur >= ubatches.size() || i_cur >= sinfos.size()) {
        // reserve the contiguous path when cells are always single-stream
        if (kv != nullptr && lctx == nullptr && kv->get_n_stream() == 1) {
            return n_kv;
        }
        return 0;
    }

    const uint32_t result = kv->get_n_kv_pos_contiguous(sinfos[i_cur], ubatches[i_cur]);
    return result <= (uint32_t) n_kv ? result : 0;
}

uint32_t llama_kv_cache_context::get_n_kv_pos_gather() const {
    if (ubatches.empty() || sinfos.empty() || i_cur >= ubatches.size() || i_cur >= sinfos.size()) {
        // worst case for graph reservation: wherever the cells can stop being position-contiguous, the gathered path
        // (a superset of the direct one) is what the reserve has to cover
        if (kv != nullptr && lctx == nullptr && kv->can_pos_gather()) {
            return n_kv;
        }
        return 0;
    }

    // a position-contiguous layout takes the direct path without gathering
    if (get_n_kv_pos_contiguous() > 0) {
        return 0;
    }

    return kv->get_n_kv_pos_gather(sinfos[i_cur], ubatches[i_cur]);
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

llama_lsa_cpu::layer_state * llama_kv_cache::get_lsa(int32_t il) const {
    if (lsa_states.empty()) {
        return nullptr;
    }
    auto it = lsa_states.find(il);
    return it == lsa_states.end() ? nullptr : it->second.get();
}

llama_lsa_cpu::layer_state * llama_kv_cache_context::get_lsa(int32_t il) const {
    return kv->get_lsa(il);
}

ggml_tensor * llama_kv_cache::get_k_mean(int32_t il) const {
    auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return nullptr;
    }
    return layers[it->second].k_mean;
}

ggml_tensor * llama_kv_cache_context::get_k_mean(int32_t il) const {
    return kv->get_k_mean(il);
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    if (kv->is_oars_layer(il)) {
        const bool own = oars_k.il == il;
        return kv->oars_get(ctx, il, true, n_kv, oars_k.idxs, own ? oars_k.packed : nullptr, own ? oars_k.ring : nullptr);
    }
    auto * base = kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
    if (kv->get_exact_tail() && kv->exact_type(base->type)) {
        return kv->tail_view(ctx, il, true, base, tail_k.il == il ? tail_k.cur : nullptr, tail_k.idxs);
    }
    return base;
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    if (kv->is_oars_layer(il)) {
        const bool own = oars_v.il == il;
        return kv->oars_get(ctx, il, false, n_kv, oars_v.idxs, own ? oars_v.packed : nullptr, own ? oars_v.ring : nullptr);
    }
    auto * base = kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
    if (kv->get_exact_tail() && kv->exact_type(base->type)) {
        return kv->tail_view(ctx, il, false, base, tail_v.il == il ? tail_v.cur : nullptr, tail_v.idxs);
    }
    return base;
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    if (kv->get_oarskv()) {
        if (kv->is_oars_layer(il)) {
            ggml_tensor * ring = nullptr;
            ggml_tensor * pack = kv->oars_cpy(ctx, il, true, k_cur, k_idxs, &ring);
            oars_k = {il, pack, ring, k_idxs};
            return pack;
        }
        k_idxs = ggml_view_1d(ctx, k_idxs, k_idxs->ne[0], 0);
    }
    if (kv->get_exact_tail() && kv->exact_type(kv->type_k()) && kv->get_v_layer_raw(il)) {
        tail_k = {k_cur, k_idxs, il};
        k_idxs = ggml_view_1d(ctx, k_idxs, k_idxs->ne[0], 0);
    }
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    if (kv->get_oarskv()) {
        if (kv->is_oars_layer(il)) {
            ggml_tensor * ring = nullptr;
            ggml_tensor * pack = kv->oars_cpy(ctx, il, false, v_cur, v_idxs, &ring);
            oars_v = {il, pack, ring, v_idxs};
            return pack;
        }
        v_idxs = ggml_view_1d(ctx, v_idxs, v_idxs->ne[0], 0);
    }
    if (kv->get_exact_tail() && kv->exact_type(kv->type_v())) {
        tail_v = {v_cur, v_idxs, il};
        v_idxs = ggml_view_1d(ctx, v_idxs, v_idxs->ne[0], 0);
    }
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    auto * idxs = kv->build_input_k_idxs(ctx, ubatch);
    if (kv->get_oarskv()) {
        oars_k = {-1, nullptr, nullptr, idxs};
    }
    if (kv->get_exact_tail()) {
        tail_k = {nullptr, idxs, -1};
    }
    return idxs;
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    auto * idxs = kv->build_input_v_idxs(ctx, ubatch);
    if (kv->get_oarskv()) {
        oars_v = {-1, nullptr, nullptr, idxs};
    }
    if (kv->get_exact_tail()) {
        tail_v = {nullptr, idxs, -1};
    }
    return idxs;
}

ggml_tensor * llama_kv_cache_context::build_input_k_rot(ggml_context * ctx) const {
    return kv->build_input_k_rot(ctx);
}

ggml_tensor * llama_kv_cache_context::build_input_v_rot(ggml_context * ctx) const {
    return kv->build_input_v_rot(ctx);
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, bool block_uniform) const {
    kv->set_input_kq_mask(dst, ubatch, causal_attn, block_uniform);
    if (ubatch->parent) {
        kv->set_input_kq_mask_tree(dst, ubatch, sinfos[i_cur]);
    }
}

int32_t llama_kv_cache_context::get_fa_rows_key() const {
    return kv->get_fa_rows_key();
}

bool llama_kv_cache_context::get_kv_rows(const llama_ubatch & ubatch, std::vector<int32_t> & rows, int64_t & n_rows, int64_t & n_slices) const {
    return kv->get_kv_rows(ubatch, n_kv, rows, n_rows, n_slices);
}

void llama_kv_cache_context::set_input_dca_sel(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t chunk_len) const {
    kv->set_input_dca_sel(dst, ubatch, chunk_len);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

void llama_kv_cache_context::set_input_pos_gather(
        ggml_tensor * idx,
        ggml_tensor * mask,
        const llama_ubatch * ubatch,
        ggml_tensor * rel_pos,
        uint32_t extent) const {
    kv->set_input_pos_gather(idx, mask, ubatch, rel_pos, extent);
}

void llama_kv_cache_context::set_input_k_idxs_pos_gather(
        ggml_tensor * idx,
        ggml_tensor * mask,
        const llama_ubatch * ubatch,
        ggml_tensor * rel_pos,
        uint32_t extent) const {
    kv->set_input_k_idxs_pos_gather(idx, mask, ubatch, rel_pos, extent);
}

void llama_kv_cache_context::set_input_k_rot(ggml_tensor * dst) const {
    kv->set_input_k_rot(dst);
}

void llama_kv_cache_context::set_input_v_rot(ggml_tensor * dst) const {
    kv->set_input_v_rot(dst);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}
