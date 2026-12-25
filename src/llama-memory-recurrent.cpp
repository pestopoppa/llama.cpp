#include "llama-memory-recurrent.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-batch.h"
#include "llama-model.h"
#include "llama-ext.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

//
// KPF-DASC recurrent checkpoint compression (host-only, opt-in)
//
// K5: never compress running GDN state. LLAMA_RS_CKPT_COMP is OFF unless explicitly set to bf16|int8 for an offline
// audit, and even then only the resting plane (rollback slot 0, rows [0, size)) may be quantized. Rows read from a
// speculative rollback slot (rs_idx > 0: pending seq_rm / tree_accept, or seq_snap_begin) are stored as raw F32.
//
// With compression on, each S row is framed as { magic, n_bytes, payload }:
//   LLAMA_RS_CKPT_MAGIC     - payload is a llama_rs_ckpt_compress_f32 blob
//   LLAMA_RS_CKPT_MAGIC_RAW - payload is the uncompressed F32 row
// With compression off there is no framing.
//

static constexpr uint32_t LLAMA_RS_CKPT_MAGIC = 0x434B5054u; // "CKPT"
static constexpr uint32_t LLAMA_RS_CKPT_MAGIC_RAW = 0x434B5052u; // "CKPR"
static constexpr size_t   LLAMA_RS_CKPT_HDR   = 20;

llama_rs_ckpt_comp_mode llama_rs_ckpt_comp_from_env() {
    const char * v = std::getenv("LLAMA_RS_CKPT_COMP");
    if (v == nullptr) return LLAMA_RS_CKPT_COMP_OFF;
    if (std::strcmp(v, "bf16") == 0) return LLAMA_RS_CKPT_COMP_BF16;
    if (std::strcmp(v, "int8") == 0) return LLAMA_RS_CKPT_COMP_INT8;
    return LLAMA_RS_CKPT_COMP_OFF;
}

static inline uint16_t llama_rs_f32_to_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64); // quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u); // round-to-nearest-even
    return (uint16_t) (u >> 16);
}

static inline float llama_rs_bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f;
}

bool llama_rs_ckpt_compress_f32(const float * src, size_t n_rows, size_t row_len, llama_rs_ckpt_comp_mode mode, std::vector<uint8_t> & out) {
    out.clear();
    if (src == nullptr || row_len == 0 || n_rows == 0) return false;
    if (mode != LLAMA_RS_CKPT_COMP_BF16 && mode != LLAMA_RS_CKPT_COMP_INT8) return false;
    if (n_rows > UINT32_MAX || row_len > UINT32_MAX) return false;

    const size_t mask_bytes = (n_rows + 7) / 8;
    const size_t row_bytes  = mode == LLAMA_RS_CKPT_COMP_BF16 ? row_len * sizeof(uint16_t) : sizeof(float) + row_len;
    out.assign(LLAMA_RS_CKPT_HDR + mask_bytes, 0);
    out.reserve(LLAMA_RS_CKPT_HDR + mask_bytes + n_rows * row_bytes);

    uint32_t n_nz = 0;
    for (size_t r = 0; r < n_rows; ++r) {
        const float * x = src + r * row_len;
        float amax = 0.0f;
        bool nz = false;
        for (size_t i = 0; i < row_len; ++i) {
            if (x[i] != 0.0f) nz = true; // note: -0.0f compares equal to 0 and is treated as zero
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        if (!nz) continue;
        out[LLAMA_RS_CKPT_HDR + r / 8] |= (uint8_t) (1u << (r % 8));
        ++n_nz;
        const size_t off = out.size();
        out.resize(off + row_bytes);
        uint8_t * p = out.data() + off;
        if (mode == LLAMA_RS_CKPT_COMP_BF16) {
            for (size_t i = 0; i < row_len; ++i) {
                const uint16_t b = llama_rs_f32_to_bf16(x[i]);
                std::memcpy(p + 2 * i, &b, 2);
            }
        } else {
            if (!std::isfinite(amax)) { out.clear(); return false; }
            const float scale = amax / 127.0f;
            const float inv   = scale > 0.0f ? 1.0f / scale : 0.0f;
            std::memcpy(p, &scale, sizeof(float));
            int8_t * q = (int8_t *) (p + sizeof(float));
            for (size_t i = 0; i < row_len; ++i) {
                float v = std::nearbyint(x[i] * inv);
                v = v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v);
                q[i] = (int8_t) v;
            }
        }
    }

    const uint32_t hdr[5] = { LLAMA_RS_CKPT_MAGIC, (uint32_t) mode, (uint32_t) n_rows, (uint32_t) row_len, n_nz };
    std::memcpy(out.data(), hdr, sizeof(hdr));
    return true;
}

bool llama_rs_ckpt_decompress_f32(const uint8_t * data, size_t len, size_t expected_floats, std::vector<float> & out) {
    out.clear();
    if (data == nullptr || len < LLAMA_RS_CKPT_HDR) return false;
    uint32_t hdr[5];
    std::memcpy(hdr, data, sizeof(hdr));
    const uint32_t magic = hdr[0], mode = hdr[1], n_rows = hdr[2], row_len = hdr[3], n_nz = hdr[4];
    if (magic != LLAMA_RS_CKPT_MAGIC) return false;
    if (mode != LLAMA_RS_CKPT_COMP_BF16 && mode != LLAMA_RS_CKPT_COMP_INT8) return false;
    if (n_rows == 0 || row_len == 0 || n_nz > n_rows) return false;
    if ((uint64_t) n_rows * row_len != (uint64_t) expected_floats) return false;

    const size_t mask_bytes = ((size_t) n_rows + 7) / 8;
    const size_t row_bytes  = mode == LLAMA_RS_CKPT_COMP_BF16 ? (size_t) row_len * sizeof(uint16_t) : sizeof(float) + row_len;
    if (len != LLAMA_RS_CKPT_HDR + mask_bytes + (size_t) n_nz * row_bytes) return false;

    const uint8_t * mask = data + LLAMA_RS_CKPT_HDR;
    size_t cnt = 0;
    for (size_t r = 0; r < n_rows; ++r) cnt += (mask[r / 8] >> (r % 8)) & 1u;
    if (cnt != n_nz) return false;
    if ((n_rows % 8) && (mask[mask_bytes - 1] >> (n_rows % 8))) return false; // stray padding bits

    out.assign(expected_floats, 0.0f);
    const uint8_t * p = mask + mask_bytes;
    for (size_t r = 0; r < n_rows; ++r) {
        if (!((mask[r / 8] >> (r % 8)) & 1u)) continue;
        float * y = out.data() + r * row_len;
        if (mode == LLAMA_RS_CKPT_COMP_BF16) {
            for (size_t i = 0; i < row_len; ++i) {
                uint16_t b; std::memcpy(&b, p + 2 * i, 2);
                y[i] = llama_rs_bf16_to_f32(b);
            }
        } else {
            float scale; std::memcpy(&scale, p, sizeof(float));
            if (!std::isfinite(scale)) { out.clear(); return false; }
            const int8_t * q = (const int8_t *) (p + sizeof(float));
            for (size_t i = 0; i < row_len; ++i) y[i] = (float) q[i] * scale;
        }
        p += row_bytes;
    }
    return true;
}

// row split used for S-state compression: 128-wide heads when possible, else one row per cell
static size_t llama_rs_ckpt_row_len(size_t n_floats) {
    return (n_floats % 128 == 0) ? 128 : n_floats;
}

static bool llama_rs_ckpt_applies(const ggml_tensor * t, llama_state_seq_flags flags) {
    return t != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer) &&
           t->type == GGML_TYPE_F32 && t->data != nullptr && !(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
}

//
// [GDN-DELTALOG]
//

// returns false when some consumer of the S rows does not go through the CPU gated_delta_net op with in-place snapshots
static bool llama_gdn_deltalog_supported(const llama_model & model, ggml_type type_s, uint32_t mem_size, uint32_t n_seq_max, uint32_t n_rs_seq, bool rs_replay) {
    const char * env = std::getenv("LLAMA_GDN_DELTALOG");
    if (env == nullptr || std::atoi(env) <= 0) {
        return false;
    }

    const auto & hparams = model.hparams;

    const char * env_snap  = std::getenv("LLAMA_GDN_SNAP_INPLACE");
    const char * env_euler = std::getenv("LLAMA_QWEN35_EULER_LOOP");

    const bool arch_ok = model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_QWEN35 ||
                         model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP;

    bool ok = arch_ok && type_s == GGML_TYPE_F32 && mem_size == 1 && n_seq_max == 1 && !rs_replay &&
        n_rs_seq > 0 && n_rs_seq < 64 &&
        !(env_snap != nullptr && std::atoi(env_snap) <= 0) && env_euler == nullptr && !llama_fused_decode_env_enabled() &&
        llama_rs_ckpt_comp_from_env() == LLAMA_RS_CKPT_COMP_OFF && // [K5] no lossy checkpoints of replayed states
        hparams.ssm_dt_rank > 0 && hparams.ssm_d_inner % hparams.ssm_dt_rank == 0;

    if (ok) {
        const size_t H   = hparams.ssm_dt_rank;
        const size_t S   = hparams.ssm_d_inner/H;
        const size_t cap = n_rs_seq + 1;
        // the log has to fit into one state row
        ok = S*S*H == hparams.n_embd_s() && 16 + 2*cap*H*(16 + 2*S) <= S*S*H;
    }
    if (!ok) {
        LLAMA_LOG_WARN("%s: LLAMA_GDN_DELTALOG is set but not supported by this context, using full snapshots\n", __func__);
    }
    return ok;
}

static bool llama_gdn_deltalog_buft_ok(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return ggml_backend_buft_is_host(buft) && (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU);
}

void llama_memory_recurrent::dl_reset() {
    const uint32_t row = dl.row;
    dl = {};
    dl.row = row;
}

void llama_memory_recurrent::dl_set_hdr(const llama_gdn_deltalog_hdr & hdr) {
    for (ggml_tensor * s : s_l) {
        if (s != nullptr) {
            std::memcpy((char *) s->data + dl.row*s->nb[1], &hdr, sizeof(hdr));
        }
    }
}

void llama_memory_recurrent::dl_rollback(uint32_t n_back) {
    if (dl.row == 0) {
        return;
    }
    if (dl.n_log > 0) {
        GGML_ASSERT(n_back < dl.n_log);
        dl.live  = dl.base;
        dl.n_rep = dl.n_log - n_back;
        dl.n_log = 0;
    } else {
        // the last ubatch wrote regular snapshots
        dl.live = n_back;
    }
}

void llama_memory_recurrent::dl_begin_ubatch(const llama_ubatch & ubatch, bool fresh) {
    if (dl.row == 0) {
        return;
    }
    if (fresh) {
        dl_reset(); // the graph clears slot 0 and starts from it
    }

    const uint32_t n_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(ubatch.n_seqs == 1);

    bool ok = n_tokens <= n_rs_seq + 1;
    for (uint32_t t = 0; ubatch.parent && t < n_tokens && ok; ++t) {
        ok = ubatch.parent[t] == (int32_t) t - 1;
    }

    if (!ok) {
        // long ubatch or branching tree: the regular op reads the slot picked by s_copy() and writes the snapshots
        dl_replay(dl.live, dl.n_rep, rs_idx[0]);
        dl_set_hdr({ LLAMA_GDN_DELTALOG_MAGIC, 0, 0, 0, 0, 0, 1, (int32_t) n_rs_seq + 1 });
        dl_reset();
        return;
    }

    // a single token cannot be rolled back, so it updates the state in place
    const uint32_t dst = n_tokens == 1 ? dl.live : dl.live == 0 ? 1 : 0;

    dl_set_hdr({ LLAMA_GDN_DELTALOG_MAGIC, 1, (int32_t) dl.n_rep, (int32_t) dl.live, (int32_t) dst,
            (int32_t) dl.bank, (int32_t) (1 - dl.bank), (int32_t) n_rs_seq + 1 });

    dl.base  = dl.live;
    dl.live  = dst;
    dl.bank  = 1 - dl.bank;
    dl.n_rep = 0;
    dl.n_log = n_tokens > 1 ? n_tokens : 0;
}

void llama_memory_recurrent::dl_replay(uint32_t src, uint32_t n_rep, uint32_t dst) {
    if (n_rep == 0 && src == dst) {
        return;
    }
    if (!dl_backend) {
        dl_backend.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        GGML_ASSERT(dl_backend);
    }

    dl_set_hdr({ LLAMA_GDN_DELTALOG_MAGIC, 2, (int32_t) n_rep, (int32_t) src, (int32_t) dst,
            (int32_t) dl.bank, (int32_t) (1 - dl.bank), (int32_t) n_rs_seq + 1 });

    const int64_t H = hparams.ssm_dt_rank;
    const int64_t S = hparams.ssm_d_inner/H;

    // one gated_delta_net op per layer in replay-only mode: it touches nothing but the cache rows, so that the same
    // kernel does the replay here and in a decode. The other operands only carry the shapes
    ggml_init_params params = {
        /*.mem_size   =*/ 16*s_l.size()*ggml_tensor_overhead() + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx { ggml_init(params) };
    ggml_cgraph * gf = ggml_new_graph(ctx.get());

    for (ggml_tensor * s : s_l) {
        if (s == nullptr) {
            continue;
        }
        ggml_tensor * x     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, S, H, 1);
        ggml_tensor * g     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, H, 1);
        ggml_tensor * state = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, S, S, H);
        ggml_tensor * op    = ggml_gated_delta_net(ctx.get(), x, x, x, g, g, state, 2);
        for (ggml_tensor * t : { x, g, state, op }) {
            t->data   = s->data;
            t->buffer = s->buffer;
        }
        ggml_gated_delta_net_set_snap_dst(op, ggml_view_3d(ctx.get(), s, s->ne[0], 1, 1, s->nb[1], s->nb[1], 0));
        op->op_params[5] = (int32_t) dl.row;
        ggml_build_forward_expand(gf, op);
    }

    if (ggml_backend_graph_compute(dl_backend.get(), gf) != GGML_STATUS_SUCCESS) {
        GGML_ABORT("[GDN-DELTALOG] replay failed");
    }
}

void llama_memory_recurrent::dl_materialize() {
    if (dl.row > 0 && dl.n_rep > 0) {
        dl_replay(dl.live, dl.n_rep, dl.live);
        dl.n_rep = 0;
    }
}

//
// llama_memory_recurrent
//

llama_memory_recurrent::llama_memory_recurrent(
        const llama_model & model,
                ggml_type   type_r,
                ggml_type   type_s,
                     bool   offload,
                 uint32_t   mem_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
    const layer_filter_cb & filter) : hparams(model.hparams), n_seq_max(n_seq_max) {
    const int32_t n_layer = hparams.n_layer();

    head = 0;
    size = mem_size;
    used = 0;

    this->n_rs_seq  = n_rs_seq;
    this->rs_replay = rs_replay && n_rs_seq > 0;
    rs_idx.assign(n_seq_max, 0);

    bool use_dl = llama_gdn_deltalog_supported(model, type_s, mem_size, n_seq_max, n_rs_seq, this->rs_replay);
    for (int i = 0; i < n_layer && use_dl && offload; i++) {
        use_dl = (filter && !filter(i)) || llama_gdn_deltalog_buft_ok(ggml_backend_dev_buffer_type(model.dev_layer(i)));
    }
    if (use_dl) {
        dl.row = 1 + n_rs_seq;
        LLAMA_LOG_INFO("%s: LLAMA_GDN_DELTALOG = 1 (factor log of %u tokens)\n", __func__, 1 + n_rs_seq);
    }

    cells.clear();
    cells.resize(mem_size);

    // [GDN-KVBUFFER-VERIFY-AND-FOLD-1] opt-in factor-buffer pools (default OFF: nothing is allocated)
    if (llama_gdn_kvbuffer_enabled()) {
        const bool arch_ok = model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_QWEN35 ||
                             model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP;
        const uint32_t H_v = hparams.ssm_dt_rank;
        const uint32_t H_k = hparams.ssm_n_group;
        if (arch_ok && model.devices.empty() && type_s == GGML_TYPE_F32 && H_v > 0 && H_k > 0 && H_v % H_k == 0 && hparams.ssm_d_inner % H_v == 0 &&
            (size_t) hparams.ssm_d_state * hparams.ssm_d_inner == hparams.n_embd_s()) {
            llama_gdn_kvbuffer_dims kd;
            kd.H_k = (int) H_k;
            kd.H_v = (int) H_v;
            kd.dk  = (int) hparams.ssm_d_state;
            kd.dv  = (int) (hparams.ssm_d_inner / H_v);
            kd.W   = (int) std::max<uint32_t>(8, std::min<uint32_t>(64, n_rs_seq + 1));
            kd.m   = llama_gdn_kvbuffer_m_from_env();
            gdn_kvb.resize(n_layer);
            ggml_gated_delta_net_register_kvbuffer_hook(llama_gdn_kvbuffer_cpu_hook);
            size_t bytes = 0;
            for (int il = 0; il < n_layer; ++il) {
                if (hparams.is_recr(il) && !(filter && !filter(il))) {
                    gdn_kvb[il] = std::make_unique<llama_gdn_kvbuffer>(kd, 1);
                    bytes += gdn_kvb[il]->pool_bytes();
                }
            }
            LLAMA_LOG_INFO("%s: LLAMA_GDN_KVBUFFER = 1 (m = %d, W = %d, H_k = %d, H_v = %d, d_k = %d, d_v = %d, avx512 = %d): host pool %.2f MiB\n",
                    __func__, kd.m, kd.W, kd.H_k, kd.H_v, kd.dk, kd.dv, (int) llama_gdn_kvbuffer_has_avx512(), bytes / (1024.0 * 1024.0));
        } else {
            LLAMA_LOG_WARN("%s: LLAMA_GDN_KVBUFFER is set but this model/state type has no GDN state, ignoring\n", __func__);
        }
    }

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
                // r and s per layer, plus the separate PLE conv row where the model has one
                /*.mem_size   =*/ size_t((hparams.ple_conv_state() > 0 ? 6u : 5u)*n_layer*ggml_tensor_overhead()),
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

    r_l.resize(n_layer);
    s_l.resize(n_layer);
    p_l.resize(n_layer);
    spk_l.resize(n_layer);
    spv_l.resize(n_layer);
    spgb_l.resize(n_layer);

    for (int i = 0; i < n_layer; i++) {
        if (filter && !filter(i)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: skipped\n", __func__, i);
            continue;
        }

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(i);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s, layer %3d: dev = %s\n", __func__, i, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for rs cache");
        }

        // rs_replay: r is the conv history [channels, d_conv - 1 + n_pend], the window then the pending columns,
        // and spk, spv, spgb hold the gdn k, v, gate and beta of up to n_pend pending tokens
        const int64_t n_pend   = n_rs_seq + 1;
        const int64_t n_ch     = hparams.n_embd_r() / std::max<int64_t>(1, hparams.ssm_d_conv - 1);
        const int64_t n_embd_r = this->rs_replay ? n_ch*(hparams.ssm_d_conv - 1 + n_pend) : hparams.n_embd_r();

        const uint32_t n_rows = mem_size * (this->rs_replay ? 1 : 1 + n_rs_seq);
        ggml_tensor * r = ggml_new_tensor_2d(ctx, type_r, n_embd_r, n_rows);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(), n_rows + (use_dl ? 1 : 0));
        ggml_format_name(r, "cache_r_l%d", i);
        ggml_format_name(s, "cache_s_l%d", i);
        r_l[i] = r;
        s_l[i] = s;

        if (this->rs_replay) {
            // k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend]: separate rows, so that a split by heads
            // is one axis of each (-sm tensor). The gate is a scalar per head (g0 = 1), or per key dim for KDA (g0 = S_v)
            const bool    kda  = hparams.n_embd_head_kda != 0;
            const int64_t n_k  = kda ? (int64_t) hparams.n_embd_head_kda*hparams.n_head() : (int64_t) hparams.ssm_d_state*hparams.ssm_n_group;
            const int64_t n_v  = kda ? n_k : (int64_t) hparams.ssm_d_inner;
            const int64_t n_gb = kda ? n_k : (int64_t) hparams.ssm_dt_rank;
            // [RS-REPLAY] F32 logs always (the op needs F32, and only F32 logs replay bit-identically), also with a BF16 state
            ggml_tensor * spk  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k*n_pend, mem_size);
            ggml_tensor * spv  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_v*n_pend, mem_size);
            ggml_tensor * spgb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_gb*2*n_pend, mem_size);
            ggml_format_name(spk,  "cache_spk_l%d",  i);
            ggml_format_name(spv,  "cache_spv_l%d",  i);
            ggml_format_name(spgb, "cache_spgb_l%d", i);
            spk_l[i]  = spk;
            spv_l[i]  = spv;
            spgb_l[i] = spgb;
        }

        // the PLE history needs its own row: Meta must mirror it while the delta-net conv state next door stays split
        if (hparams.ple_conv_state() > 0 && hparams.is_ple(i)) {
            // rs_replay: [channels, window + n_pend], like r
            const int64_t n_win_p  = (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size;
            const int64_t n_embd_p = this->rs_replay ? hparams.ple_conv_state()/n_win_p*(n_win_p + n_pend) : hparams.ple_conv_state();

            ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r, n_embd_p, n_rows);
            ggml_format_name(p, "cache_ple_r_l%d", i);
            p_l[i] = p;
        }
    }

    // allocate tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft);
        if (!buf) {
            throw std::runtime_error("failed to allocate buffer for rs cache");
        }
        ggml_backend_buffer_clear(buf, 0);
        LLAMA_LOG_INFO("%s: %10s RS buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
        ctxs_bufs.emplace_back(std::move(ctx), buf);
    }

    {
        const size_t memory_size_r = size_r_bytes();
        const size_t memory_size_s = size_s_bytes();
        const size_t memory_size_p = size_p_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u seqs %2u rs_seq%s), R (%s): %7.2f MiB, S (%s): %7.2f MiB, P (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_r + memory_size_s + memory_size_p) / (1024.0f * 1024.0f), mem_size, n_layer, n_seq_max, n_rs_seq, rs_replay ? " replay" : "",
                ggml_type_name(type_r), (float)memory_size_r / (1024.0f * 1024.0f),
                ggml_type_name(type_s), (float)memory_size_s / (1024.0f * 1024.0f),
                ggml_type_name(type_r), (float)memory_size_p / (1024.0f * 1024.0f));
    }
}

void llama_memory_recurrent::clear(bool data) {
    for (auto & kvb : gdn_kvb) {
        if (kvb) {
            kvb->clear_all();
        }
    }
    for (int32_t i = 0; i < (int32_t) size; ++i) {
        cells[i].pos = -1;
        cells[i].seq_id.clear();
        cells[i].src = -1;
        cells[i].tail = -1;
        cells[i].rs_max = 0;
        cells[i].rs_pend = 0;
        cells[i].rs_rep = 0;
        cells[i].snap_valid = 0;
    }
    snap_active.clear();
    dl_reset();

    head = 0;
    used = 0;

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }

    std::fill(rs_idx.begin(), rs_idx.end(), 0);
}

bool llama_memory_recurrent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    uint32_t new_head = size;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // note: upstream tests (uint32_t) seq_id, which also rejects seq_id < 0; the negative-seq branch below is reachable
    if (seq_id >= 0 && (uint32_t) seq_id >= this->n_seq_max) {
        LLAMA_LOG_ERROR("%s: invalid seq_id (%d) - larger than n_seq_max (%d)\n", __func__, seq_id, this->n_seq_max);
        return false;
    }

    const bool rm_all = p0 == 0 && p1 == std::numeric_limits<llama_pos>::max();
    if (rm_all) {
        set_rs_idx(seq_id, 0);
    }

    // models like Mamba or RWKV can't have a state partially erased at the end
    // of the sequence because their state isn't preserved for previous tokens
    if (seq_id >= (int64_t) size) {
        // could be fatal
        return false;
    }
    if (0 <= seq_id) {
        int32_t & tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];

            // partial rollback via per-token snapshot index (bounded by the snapshots of the last ubatch)
            if (0 < p0 && p0 <= cell.pos && p1 > cell.pos) {
                // a cell shared by several sequences cannot move back for only one of them
                if (cell.seq_id.size() > 1) {
                    n_rs_refused++;
                    return false;
                }
                // the filter kept no layer (e.g. an MTP draft context), so only the position moves back
                if (is_empty()) {
                    cell.pos = p0 - 1;
                    return true;
                }
                const llama_pos rollback = cell.pos - (p0 - 1);
                // pending rollback is single-use
                const bool pending = rs_idx[seq_id] != 0;
                if (!pending && rollback >= 1 && rollback <= (llama_pos) cell.rs_max) {
                    if (rs_replay) {
                        // the next ubatch replays only the kept pending tokens
                        cell.rs_pend -= rollback;
                        cell.rs_max = 0;
                    } else {
                        set_rs_idx(seq_id, (uint32_t) rollback);
                        dl_rollback((uint32_t) rollback);
                    }
                    cell.pos = p0 - 1;
                    return true;
                }
                n_rs_refused++;
                return false;
            }
            // invalidate tails which will be cleared
            if (p0 <= cell.pos && cell.pos < p1) {
                tail_id = -1;
            }
        }
    } else {
        // seq_id is negative, then the range should include everything or nothing
        if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
            //printf("[DEBUG] inside `llama_memory_recurrent::seq_rm`: `seq_id` is negative, so returning false\n");
            return false;
        }
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].pos >= p0 && cells[i].pos < p1) {
            if (seq_id < 0) {
                cells[i].seq_id.clear();
            } else if (cells[i].has_seq_id(seq_id)) {
                cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cells[i].pos >= 0) {
                    used--;
                }
                cells[i].pos = -1;
                cells[i].src = -1;
                if (new_head == size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }

    return true;
}

void llama_memory_recurrent::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id_dst < size && (uint32_t) seq_id_src < size) {
        auto & tail_src = cells[seq_id_src];
        auto & tail_dst = cells[seq_id_dst];
        if (tail_dst.tail >= 0) {
            // clear destination seq_id if it wasn't empty
            auto & cell_dst = cells[tail_dst.tail];

            cell_dst.seq_id.erase(seq_id_dst);
            tail_dst.tail = -1;
            if (cell_dst.seq_id.empty()) {
                cell_dst.pos = -1;
                cell_dst.src = -1;
                used -= 1;
            }
        }
        if (tail_src.tail >= 0) {
            auto & cell_src = cells[tail_src.tail];

            cell_src.seq_id.insert(seq_id_dst);
            tail_dst.tail = tail_src.tail;
        }

        // AK-DTREE-1: a pending partial rollback of src (rs_idx set by seq_rm, consumed by the next graph's
        // s_copy) is part of src's logical state. The copy must read the same snapshot row, otherwise dst
        // continues from src's un-rolled-back state. s_copy picks the rollback index of the cell's owner, so dst
        // carries src's index; each is consumed when its own cell is next gathered.
        if (n_rs_seq > 0 && (size_t) seq_id_src < rs_idx.size() && (size_t) seq_id_dst < rs_idx.size()) {
            rs_idx[seq_id_dst] = tail_src.tail >= 0 ? rs_idx[seq_id_src] : 0;
        }
    }
}

void llama_memory_recurrent::seq_keep(llama_seq_id seq_id) {
    uint32_t new_head = size;

    for (uint32_t i = 0; i < size; ++i) {
        if ((llama_seq_id) i != seq_id) {
            cells[i].tail = -1;
        }

        if (!cells[i].has_seq_id(seq_id)) {
            if (cells[i].pos >= 0) {
                used--;
            }

            cells[i].pos = -1;
            cells[i].src = -1;
            cells[i].seq_id.clear();

            if (new_head == size){
                new_head = i;
            }
        } else {
            cells[i].seq_id.clear();
            cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }
}

void llama_memory_recurrent::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (shift == 0) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be shifted
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos += shift;
            }
        }
    }
}

void llama_memory_recurrent::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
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

    // for Mamba-like or RWKV models, only the pos needs to be changed
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos /= d;
            }
        }
    }
}

llama_pos llama_memory_recurrent::seq_pos_min(llama_seq_id seq_id) const {
    llama_pos result = std::numeric_limits<llama_pos>::max();

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::min(result, cells[i].pos);
        }
    }

    if (result == std::numeric_limits<llama_pos>::max()) {
        result = -1;
    }

    return result;
}

llama_pos llama_memory_recurrent::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos result = -1;

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cells[i].pos);
        }
    }

    return result;
}

bool llama_memory_recurrent::tree_accept(llama_seq_id seq_id, const int32_t * cols, int32_t n_cols) {
    if (seq_id < 0 || (uint32_t) seq_id >= size || n_cols < 1) {
        return false;
    }
    auto it = tree_pos.find(seq_id);
    if (it == tree_pos.end()) {
        return false;
    }
    const int32_t W = (int32_t) it->second.size();
    const int32_t c = cols[n_cols - 1];
    const int32_t tail_id = cells[seq_id].tail;
    if (c < 0 || c >= W || tail_id < 0) {
        return false;
    }
    auto & cell = cells[tail_id];
    if (cell.seq_id.size() > 1) {
        return false;
    }
    const uint32_t slot = (uint32_t) (W - 1 - c);   // ggml_gated_delta_net_tree: slot W-1-c = state after column c
    if (slot > cell.rs_max) {
        return false;
    }
    if (slot > 0) {
        set_rs_idx(seq_id, slot);
        dl_rollback(slot);
    }
    cell.pos = it->second[c];
    tree_pos.erase(it);
    return true;
}

bool llama_memory_recurrent::seq_snap_begin(llama_seq_id seq_id, uint32_t n_back) {
    // rs_replay keeps no per-token snapshot slots (one row per cell): nothing to expose
    if (rs_replay || n_rs_seq == 0 || n_back == 0 || n_back > n_rs_seq || seq_id < 0 || (uint32_t) seq_id >= size ||
        (uint32_t) seq_id >= n_seq_max || snap_active.count(seq_id)) {
        return false;
    }
    const int32_t tail_id = cells[seq_id].tail;
    if (tail_id < 0) {
        return false;
    }
    auto & cell = cells[tail_id];
    if (cell.seq_id.size() != 1 || rs_idx[seq_id] != 0 || n_back > cell.snap_valid ||
        cell.pos < (llama_pos) n_back || cell.src != tail_id) {
        return false;
    }
    if (dl.row > 0) {
        if (dl.n_log > 0) {
            // rebuild the snapshot in a slot that holds neither the live state nor the input state of its log
            uint32_t slot = 0;
            while (slot == dl.live || slot == dl.base) {
                slot++;
            }
            if (slot > n_rs_seq) {
                return false;
            }
            dl_replay(dl.base, dl.n_log - n_back, slot);
            dl.snap = (int32_t) slot;
        } else {
            dl.snap = (int32_t) n_back;
        }
    }
    snap_active[seq_id] = { tail_id, cell.pos };
    set_rs_idx(seq_id, n_back);
    cell.pos -= (llama_pos) n_back;
    return true;
}

void llama_memory_recurrent::seq_snap_end(llama_seq_id seq_id) {
    auto it = snap_active.find(seq_id);
    if (it == snap_active.end()) {
        return;
    }
    cells[it->second.cell_id].pos = it->second.pos;
    set_rs_idx(seq_id, 0);
    snap_active.erase(it);
    dl.snap = -1;
}

void llama_memory_recurrent::set_rs_idx(llama_seq_id seq_id, uint32_t idx) {
    if (seq_id < 0) {
        std::fill(rs_idx.begin(), rs_idx.end(), 0);
        return;
    }

    assert(n_seq_max == rs_idx.size());

    GGML_ASSERT((uint32_t) seq_id < n_seq_max);
    GGML_ASSERT(idx <= n_rs_seq);

    rs_idx[seq_id] = idx;
}

void llama_memory_recurrent::seq_clear_rollback(llama_seq_id seq_id) {
    if (seq_id < 0 || (uint32_t) seq_id >= size) {
        return;
    }
    const int32_t tail_id = cells[seq_id].tail;
    if (tail_id >= 0 && (uint32_t) tail_id < size && cells[tail_id].seq_id.size() == 1) {
        cells[tail_id].rs_max  = 0;
        cells[tail_id].rs_pend = 0;
    }
}

bool llama_memory_recurrent::needs_sequential_rs_split(const llama_batch_allocr & balloc) const {
    if (n_rs_seq == 0) {
        return false;
    }

    const llama_batch & b = balloc.get_batch();
    std::vector<int32_t> active_counts(n_seq_max, 0);
    for (int32_t i = 0; i < b.n_tokens; ++i) {
        const int32_t ns = b.n_seq_id ? b.n_seq_id[i] : 1;
        if (ns != 1) {
            return true;
        }
        const llama_seq_id s = (b.seq_id && b.seq_id[i]) ? b.seq_id[i][0] : 0;
        if (s < 0 || (uint32_t) s >= n_seq_max) {
            return true;
        }
        active_counts[s]++;
    }

    // Active sequences must have equal token counts so an earlier ubatch cannot finish one
    // sequence (leaving it with live rs_max > 0) before a later ubatch swaps its cell.
    int32_t common_count = -1;
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        if (active_counts[s] == 0) {
            continue;
        }
        if (common_count < 0) {
            common_count = active_counts[s];
        } else if (active_counts[s] != common_count) {
            return true;
        }
    }

    // Any cell holding an inactive sequence with live rollback snapshots must NOT be swapped.
    for (uint32_t i = 0; i < size; ++i) {
        const auto & cell = cells[i];
        if (cell.is_empty() || (cell.rs_max == 0 && cell.rs_pend == 0)) {
            continue;
        }
        for (const llama_seq_id s : cell.seq_id) {
            if (s < 0 || (uint32_t) s >= n_seq_max || active_counts[s] == 0) {
                return true;
            }
        }
    }

    return false;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [_, buf] : ctxs_bufs) {
        ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
    }
    return ret;
}

llama_memory_context_ptr llama_memory_recurrent::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // TODO: non-sequential equal split can be done if using unified KV cache
                //       for simplicity, we always use sequential equal split for now
                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                ubatch = balloc.split_equal(n_ubatch, true, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        if (!prepare(ubatches)) {
            break;
        }

        return std::make_unique<llama_memory_recurrent_context>(this, std::move(ubatches));
    } while (false);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_recurrent::init_full() {
    return std::make_unique<llama_memory_recurrent_context>(this);
}

llama_memory_context_ptr llama_memory_recurrent::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

// LLAMA_RS_STABLE_HEAD=1 enables stable owned-cell lookup and single-ubatch preparation.
static bool llama_rs_stable_head_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = std::getenv("LLAMA_RS_STABLE_HEAD");
        v = (e == nullptr || std::strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

bool llama_memory_recurrent::prepare(const std::vector<llama_ubatch> & ubatches) {
    if (llama_rs_stable_head_enabled() && ubatches.size() == 1) {
        const auto & ubatch = ubatches.front();
        bool owned = !ubatch.parent && ubatch.equal_seqs() && ubatch.n_seqs > 0 && ubatch.n_seq_tokens > 0;
        for (uint32_t s = 0; s < ubatch.n_seqs && owned; ++s) {
            const uint32_t i = s*ubatch.n_seq_tokens;
            if (ubatch.n_seq_id[i] != 1) {
                owned = false;
                break;
            }
            const llama_seq_id seq_id = ubatch.seq_id[i][0];
            if (seq_id < 0 || (uint32_t) seq_id >= size) {
                owned = false;
                break;
            }
            const int32_t tail = cells[seq_id].tail;
            owned = tail >= 0 && (uint32_t) tail < size &&
                    cells[tail].seq_id.size() == 1 && cells[tail].has_seq_id(seq_id);
            for (uint32_t t = 0; t < s && owned; ++t) {
                owned = ubatch.seq_id[t*ubatch.n_seq_tokens][0] != seq_id;
            }
        }
        // Distinct owners need no allocation; gathering them cannot fail.
        if (owned) {
            return true;
        }
    }

    // simply remember the full state because it is very small for this type of cache
    // TODO: optimize
    auto org_cells = cells;
    auto org_used = used;
    auto org_head = head;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        if (!find_slot(ubatch)) {
            success = false;
            break;
        }
    }

    // restore the original state
    cells = std::move(org_cells);
    used = org_used;
    head = org_head;

    return success;
}

bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch) {
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;
    const uint32_t n_seqs       = ubatch.n_seqs;

    bool stable_owned = false;
    if (llama_rs_stable_head_enabled() && n_seqs == 1 && n_seq_tokens > 0 && ubatch.n_seq_id[0] == 1) {
        const llama_seq_id seq_id = ubatch.seq_id[0][0];
        if (seq_id >= 0 && (uint32_t) seq_id < size) {
            const int32_t tail = cells[seq_id].tail;
            stable_owned = tail >= 0 && (uint32_t) tail < size &&
                    cells[tail].seq_id.size() == 1 && cells[tail].has_seq_id(seq_id);
        }
    }

    // if we have enough unused cells before the current head ->
    //   better to start searching from the beginning of the cache, hoping to fill it
    if (!stable_owned && head > used + 2*n_seqs) {
        head = 0;
    }

    // For recurrent state architectures (like Mamba or RWKV),
    // each cache cell can store the state for a whole sequence.
    // A slot should be always be contiguous.

    // can only process batches with an equal number of new tokens in each sequence
    GGML_ASSERT(ubatch.equal_seqs());

    int32_t min = size - 1;
    int32_t max = 0;

    // everything should fit if all seq_ids are smaller than the max
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens; // first token of sequence set s
        const uint32_t n_seq_id = ubatch.n_seq_id[i];

        for (uint32_t j = 0; j < n_seq_id; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];

            if (seq_id < 0 || (uint32_t) seq_id >= size) {
                // too big seq_id
                // TODO: would it be possible to resize the cache instead?
                LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%u Try using a bigger --parallel value\n", __func__, seq_id, n_seq_max);
                return false;
            }
            if (j > 0) {
                auto & seq = cells[seq_id];
                if (seq.tail >= 0) {
                    auto & cell = cells[seq.tail];
                    // clear cells from seq_ids that become shared
                    // (should not normally happen, but let's handle it anyway)
                    cell.seq_id.erase(seq_id);
                    seq.tail = -1;
                    if (cell.seq_id.empty()) {
                        cell.pos = -1;
                        cell.src = -1;
                        used -= 1;
                    }
                }
            }
        }
    }

#ifndef NDEBUG
    {
        std::vector<int32_t> tails_verif;
        tails_verif.assign(size, -1);
        for (uint32_t i = 0; i < size; ++i) {
            auto & cell = cells[i];
            for (llama_seq_id seq_id : cell.seq_id) {
                if (tails_verif[seq_id] != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails_verif[seq_id]);
                }
                tails_verif[seq_id] = i;
            }
        }
        for (uint32_t i = 0; i < size; ++i) {
            if (tails_verif[i] != cells[i].tail) {
                LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cells[i].tail, tails_verif[i]);
            }
        }
    }
#endif

    // find next empty cell
    uint32_t next_empty_cell = head;

    for (uint32_t i = 0; !stable_owned && i < size; ++i) {
        if (next_empty_cell >= size) { next_empty_cell -= size; }
        auto & cell = cells[next_empty_cell];
        if (cell.is_empty()) { break; }
        next_empty_cell += 1;
    }

    // find usable cell range
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        auto & seq_meta = cells[seq_id];
        bool has_cell = false;
        if (seq_meta.tail >= 0) {
            auto & cell = cells[seq_meta.tail];
            GGML_ASSERT(cell.has_seq_id(seq_id));
            // does this seq_id "own" the cell?
            if (cell.seq_id.size() == 1) { has_cell = true; }
        }
        if (!has_cell) {
            auto & empty_cell = cells[next_empty_cell];
            GGML_ASSERT(empty_cell.is_empty());
            // copy old tail into the empty cell
            if (seq_meta.tail >= 0) {
                auto & orig_cell = cells[seq_meta.tail];
                empty_cell.pos = orig_cell.pos;
                empty_cell.src = orig_cell.src;
                empty_cell.rs_pend = orig_cell.rs_pend;
                orig_cell.seq_id.erase(seq_id);
                empty_cell.seq_id.insert(seq_id); // will be overwritten
                GGML_ASSERT(!orig_cell.is_empty()); // has at least one remaining seq_id
            }
            seq_meta.tail = next_empty_cell;
            // find next empty cell
            if (s + 1 < n_seqs) {
                for (uint32_t j = 0; j < size; ++j) {
                    next_empty_cell += 1;
                    if (next_empty_cell >= size) { next_empty_cell -= size; }
                    auto & cell = cells[next_empty_cell];
                    if (cell.is_empty()) { break; }
                }
            }
        }
        if (min > seq_meta.tail) { min = seq_meta.tail; }
        if (max < seq_meta.tail) { max = seq_meta.tail; }
    }

    // gather and re-order
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const int32_t dst_id = s + min;
        const int32_t src_id = cells[ubatch.seq_id[i][0]].tail;
        if (dst_id != src_id) {
            auto & dst_cell = cells[dst_id];
            auto & src_cell = cells[src_id];

            std::swap(dst_cell.pos, src_cell.pos);
            std::swap(dst_cell.src, src_cell.src);
            std::swap(dst_cell.rs_max, src_cell.rs_max);
            std::swap(dst_cell.rs_pend, src_cell.rs_pend);
            std::swap(dst_cell.seq_id, src_cell.seq_id);
            // the cell moved out only gets its final state copied, its rollback snapshots stay behind
            if (!rs_replay) {
                src_cell.rs_max = 0;
            }

            // the rollback snapshots stay in the rows of the old cell (the extra-state copy of build_rs()
            // moves group 0 only), so neither sequence can roll back. Sequences of this ubatch get a new bound
            // below. Without this the bound stays with the row and describes some other sequence.
            dst_cell.rs_max = 0;
            src_cell.rs_max = 0;
            dst_cell.snap_valid = 0;
            src_cell.snap_valid = 0;

            // swap tails
            for (uint32_t j = 0; j < size; ++j) {
                int32_t & tail = cells[j].tail;
                if (tail == src_id) {
                    tail = dst_id;
                } else if (tail == dst_id) {
                    tail = src_id;
                }
            }
        }
    }

    // update the pos of the used seqs
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_pos last_pos = ubatch.pos[i + n_seq_tokens - 1];
        const int32_t cell_id = s + min;
        auto & cell = cells[cell_id];

        if (ubatch.parent) {
            // [AK-DTREE-2] tree ubatch: each column's state lands in its own rollback slot; tree_accept() picks one
            GGML_ASSERT(n_seq_tokens <= n_rs_seq + 1 && "tree batch wider than the recurrent rollback slots (raise n_rs_seq)");
            GGML_ASSERT(!rs_replay && "[RS-REPLAY] tree ubatches need snapshot slots: unset LLAMA_RS_REPLAY for tree verify");
            auto & tp = tree_pos[ubatch.seq_id[i][0]];
            tp.assign(ubatch.pos + i, ubatch.pos + i + n_seq_tokens);
        } else if (cell.pos >= 0 && last_pos != cell.pos + (llama_pos) n_seq_tokens) {
            // What should happen when the pos backtracks or skips a value?
            // Clearing the state mid-batch would require special-casing which isn't done.
            LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                __func__, last_pos, cell.pos, ubatch.seq_id[i][0], n_seq_tokens);
        }
        cell.pos = last_pos;
        cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0;
        if (rs_replay) {
            // replay what the last ubatch left pending, then keep this ubatch pending if it can be rolled back
            cell.rs_rep  = cell.src >= 0 ? cell.rs_pend : 0;
            cell.rs_pend = cell.rs_max > 0 ? n_seq_tokens : 0;
        }
        // tree ubatches write one slot per column, not the last min(n, K) states of one path
        cell.snap_valid = ubatch.parent ? 0 : std::min<uint32_t>(n_seq_tokens, n_rs_seq + 1) - 1;
        cell.seq_id.clear();
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];
            cell.seq_id.insert(seq_id);
            cells[seq_id].tail = cell_id;
        }
    }

    // Find first cell without src refs, to use as the zero-ed state
    {
        // TODO: bake-in src refcounts in the cell metadata
        std::vector<int32_t> refcounts(size, 0);
        for (size_t i = 0; i < size; ++i) {
            const int32_t src = cells[i].src;
            if (src >= 0) {
                refcounts[src] += 1;
            }
        }

        rs_z = -1;
        for (int i = min; i <= max; ++i) {
            if (refcounts[i] == 0) {
                rs_z = i;
                break;
            }
        }

        for (int i = min; i <= max; ++i) {
            if (cells[i].src < 0) {
                GGML_ASSERT(rs_z >= 0);
                cells[i].src0 = rs_z;
            } else {
                // Stage the source ids for all used cells to allow correct seq_* behavior
                // and still make these values available when setting the inputs
                cells[i].src0 = cells[i].src;
            }
            cells[i].src = i; // avoid moving or clearing twice
        }
    }

    // allow getting the range of used cells, from head to head + n
    head = min;
    n    = max - min + 1;
    used = std::count_if(cells.begin(), cells.end(),
        [](const mem_cell & cell){ return !cell.is_empty(); });

    // sanity check
    return n >= n_seqs;
}

bool llama_memory_recurrent::get_can_shift() const {
    // "can shift" means KV-style position shifting (llama_memory_seq_add) is semantically valid, i.e. the
    // cached state for a token range can be moved to another position (context shift, --cache-reuse chunk
    // reuse). Recurrent state is a lossy summary of the whole prefix: seq_add() only rewrites cell.pos and
    // leaves the state stale, so a shift would silently produce wrong outputs. Always false.
    return false;
}

bool llama_memory_recurrent::is_empty() const {
    const bool res = ctxs_bufs.empty();
    assert(!res || total_size() == 0);
    return res;
}

size_t llama_memory_recurrent::total_size() const {
    size_t size = 0;
    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_memory_recurrent::size_r_bytes() const {
    size_t size_r_bytes = 0;

    for (const auto & r : r_l) {
        if (r != nullptr) {
            size_r_bytes += ggml_nbytes(r);
        }
    }


    return size_r_bytes;
}

size_t llama_memory_recurrent::size_s_bytes() const {
    size_t size_s_bytes = 0;

    for (const auto & s : s_l) {
        if (s != nullptr) {
            size_s_bytes += ggml_nbytes(s);
        }
    }

    for (const auto * sp : { &spk_l, &spv_l, &spgb_l }) {
        for (const auto & s : *sp) {
            if (s != nullptr) {
                size_s_bytes += ggml_nbytes(s);
            }
        }
    }

    return size_s_bytes;
}

size_t llama_memory_recurrent::size_p_bytes() const {
    size_t size_p_bytes = 0;

    for (const auto & p : p_l) {
        if (p != nullptr) {
            size_p_bytes += ggml_nbytes(p);
        }
    }

    return size_p_bytes;
}

void llama_memory_recurrent::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    GGML_UNUSED(flags);

    // [GDN-DELTALOG] a pending replay does not change the logical state
    const_cast<llama_memory_recurrent *>(this)->dl_materialize();

    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges; // ranges, from inclusive, to exclusive
    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges_data; // logical source row ranges
    uint32_t cell_count = 0;

    // Count the number of cells with the specified seq_id
    // Find all the ranges of cells with this seq id (or all, when -1)
    uint32_t cell_range_begin = size;
    for (uint32_t i = 0; i < size; ++i) {
        const auto & cell = cells[i];
        if ((seq_id == -1 && !cell.is_empty()) || cell.has_seq_id(seq_id)) {
            ++cell_count;
            uint32_t rs_idx_cur = 0;

            if (n_rs_seq != 0) {
                if (seq_id != -1) {
                    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < rs_idx.size());
                    rs_idx_cur = rs_idx[seq_id];
                } else {
                    bool has_rs_idx = false;
                    for (const llama_seq_id cell_seq_id : cell.seq_id) {
                        GGML_ASSERT(cell_seq_id >= 0 && (size_t) cell_seq_id < rs_idx.size());

                        const uint32_t seq_rs_idx = rs_idx[cell_seq_id];
                        if (!has_rs_idx) {
                            rs_idx_cur = seq_rs_idx;
                            has_rs_idx = true;
                        } else if (rs_idx_cur != seq_rs_idx) {
                            GGML_ABORT("cannot write shared recurrent state with different rollback indices");
                        }
                    }
                }
            }

            const uint32_t cell_id = rs_idx_cur * size + (cell.src >= 0 ? cell.src : (int32_t) i);
            if (cell_ranges_data.empty() || cell_ranges_data.back().second != cell_id) {
                cell_ranges_data.emplace_back(cell_id, cell_id + 1);
            } else {
                cell_ranges_data.back().second++;
            }

            if (cell_range_begin == size) {
                cell_range_begin = i;
            }
        } else {
            if (cell_range_begin != size) {
                cell_ranges.emplace_back(cell_range_begin, i);
                cell_range_begin = size;
            }
        }
    }
    if (cell_range_begin != size) {
        cell_ranges.emplace_back(cell_range_begin, size);
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) && cell_ranges.size() > 1) {
        GGML_ABORT("cannot save/load multiple ranges of cells to/from device memory\n");
    }

    // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
    uint32_t cell_count_check = 0;
    for (const auto & range : cell_ranges) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    cell_count_check = 0;
    for (const auto & range : cell_ranges_data) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    io.write(&cell_count, sizeof(cell_count));

    state_write_meta(io, cell_ranges, seq_id);
    state_write_data(io, cell_ranges_data, flags);
}

void llama_memory_recurrent::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    bool res = true;

    dl_reset(); // the state is read into slot 0

    uint32_t cell_count = 0;

    try {
        io.read(&cell_count, sizeof(cell_count));

        res = res && state_read_meta(io, cell_count, seq_id);
        res = res && state_read_data(io, cell_count, flags);
    } catch (...) {
        res = false;
    }

    if (!res) {
        if (seq_id == -1) {
            clear(true);
        } else {
            seq_rm(seq_id, -1, -1);
        }
        throw std::runtime_error("failed to restore kv cache");
    }

    // [KPF-RS-1] only slot 0 is restored: zero the (unreachable) snapshot slots of the restored cells,
    // so that no bytes of a previous or foreign sequence survive there
    if (n_rs_seq != 0 && !rs_replay && cell_count != 0) {
        const uint32_t c0 = seq_id == -1 ? 0 : head;
        for (const auto * v : { &r_l, &s_l, &p_l }) {
            for (ggml_tensor * t : *v) {
                if (t == nullptr) {
                    continue;
                }
                for (uint32_t k = 1; k <= n_rs_seq; ++k) {
                    ggml_backend_tensor_memset(t, 0, (size_t) (k * size + c0) * t->nb[1], (size_t) cell_count * t->nb[1]);
                }
            }
        }
    }

    if (n_rs_seq != 0) {
        set_rs_idx(seq_id, 0);
    }
}

void llama_memory_recurrent::state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id) const {
    for (const auto & range : cell_ranges) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const auto & cell = cells[i];
            const llama_pos pos      = cell.pos;
            const uint32_t  n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id) {
                for (auto seq_id : cell.seq_id) {
                    io.write(&seq_id, sizeof(seq_id));
                }
            }

            if (rs_replay) {
                io.write(&cell.rs_pend, sizeof(cell.rs_pend));
            }
        }
    }
}

void llama_memory_recurrent::state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_state_seq_flags flags) const {
    const uint32_t s_trans = 0;
    const uint32_t n_layer = hparams.n_layer();

    io.write(&s_trans, sizeof(s_trans));
    io.write(&n_layer, sizeof(n_layer));

    // Iterate and write all the R tensors first, each row is a cell
    // Get whole range at a time
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
        if (r_l[il] == nullptr) continue;

        // Write R tensor type
        const int32_t r_type_i = (int32_t)r_l[il]->type;
        io.write(&r_type_i, sizeof(r_type_i));

        // Write row size of R tensor
        const uint64_t r_size_row = r_l[il]->nb[1];
        io.write(&r_size_row, sizeof(r_size_row));

        // Write each logical cell row range. With pending recurrent rollback,
        // the logical current state may live in a rollback snapshot plane.
        for (const auto & range : cell_ranges) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * r_size_row;
            io.write_tensor(r_l[il], range.first * r_size_row, buf_size);
        }

        // the PLE conv history is a second recurrent row, so it has to travel with the first
        if (p_l[il] != nullptr) {
            const uint64_t p_size_row = p_l[il]->nb[1];
            io.write(&p_size_row, sizeof(p_size_row));

            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                io.write_tensor(p_l[il], range.first * p_size_row, range_size * p_size_row);
            }
        }
    }

    // [GDN-DELTALOG] S has its own slot
    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges_s = cell_ranges;
    if (dl.row > 0 && !cell_ranges_s.empty()) {
        const uint32_t slot = dl.snap >= 0 ? (uint32_t) dl.snap : dl.live;
        cell_ranges_s = { { slot, slot + 1 } };
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write row size of S tensor
            const uint64_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            io.write(&s_size_row, sizeof(s_size_row));

            // Write each logical cell row range. With pending recurrent rollback,
            // the logical current state may live in a rollback snapshot plane.
            const llama_rs_ckpt_comp_mode comp = llama_rs_ckpt_comp_from_env();
            if (comp != LLAMA_RS_CKPT_COMP_OFF && llama_rs_ckpt_applies(s_l[il], flags)) {
                const size_t n_floats = hparams.n_embd_s();
                const size_t row_len  = llama_rs_ckpt_row_len(n_floats);
                std::vector<uint8_t> blob;
                for (const auto & range : cell_ranges_s) {
                    for (uint32_t cell = range.first; cell < range.second; ++cell) {
                        const float * src = (const float *) ((const uint8_t *) s_l[il]->data + (size_t) cell * s_size_row);
                        // K5: row = rs_idx * size + cell, so row >= size is a speculative rollback slot: never quantize it.
                        // Fail safe: a row the codec rejects (e.g. non-finite values with int8) is stored raw as well.
                        const bool is_rollback = cell >= size;
                        if (is_rollback || !llama_rs_ckpt_compress_f32(src, n_floats / row_len, row_len, comp, blob)) {
                            const uint32_t magic     = LLAMA_RS_CKPT_MAGIC_RAW;
                            const uint32_t raw_bytes = (uint32_t) s_size_row;
                            io.write(&magic,     sizeof(magic));
                            io.write(&raw_bytes, sizeof(raw_bytes));
                            io.write_tensor(s_l[il], (size_t) cell * s_size_row, s_size_row);
                            continue;
                        }
                        const uint32_t magic      = LLAMA_RS_CKPT_MAGIC;
                        const uint32_t blob_bytes = (uint32_t) blob.size();
                        io.write(&magic,      sizeof(magic));
                        io.write(&blob_bytes, sizeof(blob_bytes));
                        io.write(blob.data(), blob.size());
                    }
                }
            } else {
                for (const auto & range : cell_ranges_s) {
                    const size_t range_size = range.second - range.first;
                    const size_t buf_size = range_size * s_size_row;
                    io.write_tensor(s_l[il], range.first * s_size_row, buf_size);
                }
            }
        }
    } else {
        // When S tensor is transposed, we also need the element size and get the element ranges from each row
        const uint32_t mem_size = size;
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write element size
            const uint32_t s_size_el = ggml_type_size(s_l[il]->type);
            io.write(&s_size_el, sizeof(s_size_el));

            // Write GQA embedding size
            io.write(&n_embd_s, sizeof(n_embd_s));

            // For each row, we get the element values of each logical cell
            for (uint32_t j = 0; j < n_embd_s; ++j) {
                for (const auto & range : cell_ranges_s) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * mem_size) * s_size_el;
                    const size_t buf_size = range_size * s_size_el;
                    io.write_tensor(s_l[il], src_offset, buf_size);
                }
            }
        }
    }

    // rs_replay pending inputs travel with their cells
    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t == nullptr) continue;

                const uint64_t size_row = t->nb[1];
                io.write(&size_row, sizeof(size_row));

                for (const auto & range : cell_ranges) {
                    io.write_tensor(t, range.first * size_row, (range.second - range.first) * size_row);
                }
            }
        }
    }
}

bool llama_memory_recurrent::state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id) {
    if (dest_seq_id != -1) {
        // single sequence
        seq_rm(dest_seq_id, -1, -1);

        if (cell_count == 0) {
            return true;
        }

        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in recurrent cache (%u > %u)\n", __func__, cell_count, size);
            return false;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        std::vector<uint32_t> rs_pend(cell_count, 0);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (rs_replay) {
                io.read(&rs_pend[i], sizeof(rs_pend[i]));
            }

            ubatch.pos[i] = pos;
        }
        ubatch.n_seq_id[0] = 1;
        ubatch.seq_id[0] = &dest_seq_id;

        if (!find_slot(ubatch)) {
            LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
            return false;
        }

        // DEBUG CHECK: kv.head should be our first cell, kv.head + cell_count - 1 should be our last cell (verify seq_id and pos values)
        // Assume that this is one contiguous block of cells
        GGML_ASSERT(head + cell_count <= size);
        GGML_ASSERT(cells[head].pos == ubatch.pos[0]);
        GGML_ASSERT(cells[head + cell_count - 1].pos == ubatch.pos[cell_count - 1]);
        GGML_ASSERT(cells[head].has_seq_id(dest_seq_id));
        GGML_ASSERT(cells[head + cell_count - 1].has_seq_id(dest_seq_id));

        for (uint32_t i = 0; i < cell_count; ++i) {
            cells[head + i].rs_pend = rs_pend[i];
            cells[head + i].rs_max  = 0;
            cells[head + i].snap_valid = 0; // [KPF-64-SNAPSLOT-COPY]
        }
    } else {
        // whole KV cache restore

        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        clear(true);

        for (uint32_t i = 0; i < cell_count; ++i) {
            auto & cell = cells[i];

            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cell.pos = pos;

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= this->n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, this->n_seq_max);
                    return false;
                }

                cell.seq_id.insert(seq_id);

                int32_t & tail = cells[seq_id].tail;
                if (tail != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tail);
                    return false;
                }
                tail = i;
            }

            if (rs_replay) {
                io.read(&cell.rs_pend, sizeof(cell.rs_pend));
            }
        }

        head = 0;
        used = cell_count;
    }

    for (uint32_t i = 0; i < cell_count; ++i) {
        uint32_t cell_id = head + i;
        // make sure the recurrent states will keep their restored state
        cells[cell_id].src = cell_id;
    }

    return true;
}

bool llama_memory_recurrent::state_read_data(llama_io_read_i & io, uint32_t cell_count, llama_state_seq_flags flags) {
    uint32_t s_trans;
    uint32_t n_layer;
    io.read(&s_trans, sizeof(s_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer());
        return false;
    }
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, size);
        return false;
    }
    if (false != (bool) s_trans) {
        LLAMA_LOG_ERROR("%s: incompatible s transposition\n", __func__);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers
        if (r_l[il] == nullptr) continue;

        // Read type of key
        int32_t r_type_i_ref;
        io.read(&r_type_i_ref, sizeof(r_type_i_ref));
        const int32_t r_type_i = (int32_t) r_l[il]->type;
        if (r_type_i != r_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r type (%d != %d, layer %d)\n", __func__, r_type_i, r_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t r_size_row_ref;
        io.read(&r_size_row_ref, sizeof(r_size_row_ref));
        const size_t r_size_row = r_l[il]->nb[1];
        if (r_size_row != r_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r row size (%zu != %zu, layer %d)\n", __func__, r_size_row, (size_t) r_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            // Read and set the keys for the whole cell range
            io.read_tensor(r_l[il], head * r_size_row, cell_count * r_size_row);
        }

        if (p_l[il] != nullptr) {
            uint64_t p_size_row_ref;
            io.read(&p_size_row_ref, sizeof(p_size_row_ref));
            const size_t p_size_row = p_l[il]->nb[1];
            if (p_size_row != p_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched ple row size (%zu != %zu, layer %d)\n", __func__, p_size_row, (size_t) p_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                io.read_tensor(p_l[il], head * p_size_row, cell_count * p_size_row);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;

            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t s_size_row_ref;
            io.read(&s_size_row_ref, sizeof(s_size_row_ref));
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            if (s_size_row != s_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s row size (%zu != %zu, layer %d)\n", __func__, s_size_row, (size_t) s_size_row_ref, il);
                return false;
            }

            const llama_rs_ckpt_comp_mode comp = llama_rs_ckpt_comp_from_env();
            if (comp != LLAMA_RS_CKPT_COMP_OFF && llama_rs_ckpt_applies(s_l[il], flags)) {
                const size_t n_floats  = hparams.n_embd_s();
                const size_t row_len   = llama_rs_ckpt_row_len(n_floats);
                const size_t max_bytes = LLAMA_RS_CKPT_HDR + (n_floats / row_len + 7) / 8 + (n_floats / row_len) * (sizeof(float) + row_len * sizeof(uint16_t));
                std::vector<uint8_t> blob;
                std::vector<float>   restored;
                for (uint32_t cell = 0; cell < cell_count; ++cell) {
                    uint32_t magic = 0, blob_bytes = 0;
                    io.read(&magic,      sizeof(magic));
                    io.read(&blob_bytes, sizeof(blob_bytes));
                    if (magic == LLAMA_RS_CKPT_MAGIC_RAW) { // K5: rollback-slot row, stored uncompressed
                        if (blob_bytes != s_size_row) {
                            LLAMA_LOG_ERROR("%s: bad raw s checkpoint row (%u bytes instead of %zu, layer %d)\n", __func__, blob_bytes, s_size_row, il);
                            return false;
                        }
                        io.read_tensor(s_l[il], (size_t) (head + cell) * s_size_row, s_size_row);
                        continue;
                    }
                    if (magic != LLAMA_RS_CKPT_MAGIC || blob_bytes < LLAMA_RS_CKPT_HDR || blob_bytes > max_bytes) {
                        LLAMA_LOG_ERROR("%s: bad compressed s checkpoint (magic %08x, %u bytes, layer %d)\n", __func__, magic, blob_bytes, il);
                        return false;
                    }
                    blob.resize(blob_bytes);
                    io.read(blob.data(), blob_bytes);
                    if (!llama_rs_ckpt_decompress_f32(blob.data(), blob.size(), n_floats, restored) ||
                        restored.size() * sizeof(float) != s_size_row) {
                        LLAMA_LOG_ERROR("%s: failed to decompress s checkpoint (cell %u, layer %d)\n", __func__, cell, il);
                        return false;
                    }
                    ggml_backend_tensor_set(s_l[il], restored.data(), (size_t) (head + cell) * s_size_row, s_size_row);
                }
            } else if (cell_count) {
                // Read and set the values for the whole cell range
                io.read_tensor(s_l[il], head * s_size_row, cell_count * s_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t s_size_el_ref;
            io.read(&s_size_el_ref, sizeof(s_size_el_ref));
            const size_t s_size_el = ggml_type_size(s_l[il]->type);
            if (s_size_el != s_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s element size (%zu != %zu, layer %d)\n", __func__, s_size_el, (size_t) s_size_el_ref, il);
                return false;
            }

            // Read state embedding size
            uint32_t n_embd_s_ref;
            io.read(&n_embd_s_ref, sizeof(n_embd_s_ref));
            if (n_embd_s != n_embd_s_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s embedding size (%u != %u, layer %d)\n", __func__, n_embd_s, n_embd_s_ref, il);
                return false;
            }

            if (cell_count) {
                // For each row in the transposed matrix, read the values for the whole cell range
                for (uint32_t j = 0; j < n_embd_s; ++j) {
                    const size_t dst_offset = (head + j * size) * s_size_el;
                    io.read_tensor(s_l[il], dst_offset, cell_count * s_size_el);
                }
            }
        }
    }

    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (t == nullptr) continue;

                uint64_t size_row_ref;
                io.read(&size_row_ref, sizeof(size_row_ref));
                if (size_row_ref != t->nb[1]) {
                    LLAMA_LOG_ERROR("%s: mismatched pending row size (%zu != %zu, layer %d)\n", __func__, t->nb[1], (size_t) size_row_ref, il);
                    return false;
                }

                if (cell_count) {
                    io.read_tensor(t, head * t->nb[1], cell_count * t->nb[1]);
                }
            }
        }
    }

    return true;
}

//
// llama_memory_recurrent_context
//

llama_memory_recurrent_context::llama_memory_recurrent_context(llama_memory_status status) : status(status) {}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), is_full(true) {
}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), ubatches(std::move(ubatches)) {}

llama_memory_recurrent_context::~llama_memory_recurrent_context() = default;

bool llama_memory_recurrent_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_recurrent_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is an update
    if (ubatches.empty()) {
        // recurrent cache never performs updates
        assert(status == LLAMA_MEMORY_STATUS_NO_UPDATE);

        return true;
    }

    const bool fresh = mem->dl.row > 0 && mem->cells[0].src < 0;

    mem->find_slot(ubatches[i_next]);
    mem->dl_begin_ubatch(ubatches[i_next], fresh);

    return true;
}

llama_memory_status llama_memory_recurrent_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_recurrent_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

uint32_t llama_memory_recurrent_context::get_n_rs() const {
    return is_full ? mem->size : mem->n;
}

uint32_t llama_memory_recurrent_context::get_head() const {
    return is_full ? 0 : mem->head;
}

int32_t llama_memory_recurrent_context::get_rs_z() const {
    return is_full ? 0 : mem->rs_z;
}

uint32_t llama_memory_recurrent_context::get_size() const {
    return mem->size;
}

ggml_tensor * llama_memory_recurrent_context::get_r_l(int32_t il) const {
    return mem->r_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_l(int32_t il) const {
    return mem->s_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_p_l(int32_t il) const {
    return mem->p_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spk_l(int32_t il) const {
    return mem->spk_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spv_l(int32_t il) const {
    return mem->spv_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_spgb_l(int32_t il) const {
    return mem->spgb_l[il];
}

bool llama_memory_recurrent_context::get_rs_replay() const {
    return mem->rs_replay;
}

uint32_t llama_memory_recurrent_context::get_rs_rep(int i) const {
    return is_full ? 0 : mem->cells[i + mem->head].rs_rep;
}

bool llama_memory_recurrent_context::s_copy_is_identity(uint32_t n_seqs) const {
    if (!is_full && !ubatches.empty() && ubatches[i_next].rs_no_inplace) {
        // Verify rollback indices vary between steps; keep the gather topology fixed.
        return false;
    }
    if (is_full || n_seqs == 0 || n_seqs > mem->n || mem->head > mem->size ||
        n_seqs > mem->size - mem->head) {
        return false;
    }
    for (uint32_t i = 0; i < n_seqs; ++i) {
        const uint32_t row = mem->head + i;
        const auto & cell = mem->cells[row];
        if (cell.src0 != (int32_t) row) {
            return false;
        }
        if (mem->n_rs_seq > 0) {
            for (llama_seq_id seq : cell.seq_id) {
                if (seq < 0 || (size_t) seq >= mem->rs_idx.size() || mem->rs_idx[seq] != 0) {
                    return false;
                }
            }
        }
    }
    return true;
}

llama_gdn_kvbuffer * llama_memory_recurrent_context::get_gdn_kvbuffer(int32_t il) const {
    return mem->gdn_kvbuffer(il);
}

uint32_t llama_memory_recurrent_context::get_deltalog_row() const {
    return mem->dl.row;
}

int32_t llama_memory_recurrent_context::s_copy(int i) const {
    const uint32_t cell_idx = i + mem->head;
    const int32_t  src0     = mem->cells[cell_idx].src0;

    if (mem->n_rs_seq == 0) {
        return src0;
    }

    uint32_t idx = 0;
    if (!mem->cells[cell_idx].seq_id.empty()) {
        const llama_seq_id seq = *mem->cells[cell_idx].seq_id.begin();
        if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
            idx = mem->rs_idx[seq];
            // CAFE-4 diagnostic: observe (1) or drop (2) a pending rollback; never changes position or KV
            const int cafe4_mode = mem->cafe4_mode.load(std::memory_order_relaxed);
            if (idx != 0 && cafe4_mode != 0) {
                mem->cafe4_selected.fetch_add(1);
                if (cafe4_mode == 2) {
                    idx = 0;
                    mem->cafe4_faulted.fetch_add(1);
                }
            }
            // reset rollback idx
            mem->rs_idx[seq] = 0;
        }
    }
    return (int32_t)(idx * mem->size) + src0;
}
