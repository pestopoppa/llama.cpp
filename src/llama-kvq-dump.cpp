#include "llama-kvq-dump.h"

#include "llama-hparams.h"
#include "llama-impl.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace {

static const char k_kvq_kmean_dump_hook_marker[] __attribute__((used)) =
    "KVQ-KMEAN-DUMP-HOOK-1: opt-in post-RoPE K/Q full-attention .npy dump hook "
    "(LLAMA_DUMP_POST_ROPE_KQ_DIR, LLAMA_DUMP_POST_ROPE_KQ_MAX_PROMPTS)";

static bool parse_nonneg_u32(const char * s, uint32_t & out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    uint64_t v = 0;
    for (const char * p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        v = v * 10u + (uint64_t)(*p - '0');
        if (v > (uint64_t) std::numeric_limits<uint32_t>::max()) {
            return false;
        }
    }
    out = (uint32_t) v;
    return true;
}

static uint64_t make_dump_key(uint32_t layer, char kind) {
    return ((uint64_t) layer << 1) | (kind == 'K' ? 1ull : 0ull);
}

static size_t tensor_required_span_bytes(const ggml_tensor * t) {
    const size_t elem_size = ggml_type_size(t->type);
    if (elem_size == 0) {
        return 0;
    }
    size_t max_off = 0;
    for (int d = 0; d < 4; ++d) {
        if (t->ne[d] <= 0) {
            return 0;
        }
        max_off += (size_t)(t->ne[d] - 1) * t->nb[d];
    }
    return max_off + elem_size;
}

static float decode_scalar(const uint8_t * ptr, ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: {
            float v = 0.0f;
            std::memcpy(&v, ptr, sizeof(float));
            return v;
        }
        case GGML_TYPE_F16: {
            ggml_fp16_t h = 0;
            std::memcpy(&h, ptr, sizeof(ggml_fp16_t));
            return ggml_fp16_to_fp32(h);
        }
        case GGML_TYPE_BF16: {
            ggml_bf16_t b{};
            std::memcpy(&b, ptr, sizeof(ggml_bf16_t));
            return ggml_bf16_to_fp32(b);
        }
        default:
            return 0.0f;
    }
}

static std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
                break;
        }
    }
    return out;
}

} // namespace

bool llama_kvq_dump_parse_env(llama_kvq_dump_config & out) {
    out.dump_dir.clear();
    out.max_prompts = 0;

    const char * dir_env = std::getenv("LLAMA_DUMP_POST_ROPE_KQ_DIR");
    if (dir_env == nullptr || dir_env[0] == '\0') {
        return false;
    }
    out.dump_dir = dir_env;

    const char * max_env = std::getenv("LLAMA_DUMP_POST_ROPE_KQ_MAX_PROMPTS");
    if (max_env != nullptr && max_env[0] != '\0') {
        uint32_t parsed = 0;
        if (parse_nonneg_u32(max_env, parsed)) {
            out.max_prompts = parsed;
        }
    }
    return true;
}

std::vector<bool> llama_kvq_dump_full_attn_mask(const llama_hparams & hparams) {
    const uint32_t n_layer = hparams.n_layer();
    std::vector<bool> mask(n_layer, false);
    for (uint32_t il = 0; il < n_layer; ++il) {
        mask[il] = !hparams.is_recr(il) && !hparams.is_swa(il) && hparams.has_kv(il);
    }
    return mask;
}

llama_kvq_dump_parsed_tensor llama_kvq_dump_match_tensor(
        const ggml_tensor * t,
        const std::vector<bool> & full_attn_mask) {
    llama_kvq_dump_parsed_tensor res;
    if (t == nullptr || t->op != GGML_OP_ROPE) {
        return res;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
        return res;
    }
    if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] <= 0) {
        return res;
    }

    const char * name = ggml_get_name(t);
    if (name == nullptr || name[0] == '\0') {
        return res;
    }

    char         kind = '\0';
    const char * suffix = nullptr;
    if (std::strncmp(name, "Qcur-", 5) == 0) {
        kind   = 'Q';
        suffix = name + 5;
    } else if (std::strncmp(name, "Kcur-", 5) == 0) {
        kind   = 'K';
        suffix = name + 5;
    } else if (std::strncmp(name, "Qcur_rope-", 10) == 0) {
        kind   = 'Q';
        suffix = name + 10;
    } else if (std::strncmp(name, "Kcur_rope-", 10) == 0) {
        kind   = 'K';
        suffix = name + 10;
    } else {
        return res;
    }

    uint32_t layer = 0;
    if (!parse_nonneg_u32(suffix, layer)) {
        return res;
    }
    if ((size_t) layer >= full_attn_mask.size() || !full_attn_mask[layer]) {
        return res;
    }

    res.matched = true;
    res.kind    = kind;
    res.layer   = layer;
    return res;
}

bool llama_kvq_dump_write_npy_f32(
        const std::string & path,
        const float * data,
        int64_t d0, int64_t d1, int64_t d2) {
    if (data == nullptr || d0 <= 0 || d1 <= 0 || d2 <= 0) {
        return false;
    }

    std::ostringstream hdr_ss;
    hdr_ss << "{'descr': '<f4', 'fortran_order': False, 'shape': ("
           << d0 << ", " << d1 << ", " << d2 << "), }";
    std::string header = hdr_ss.str();

    // NumPy .npy v1.0 preamble is 10 bytes (6 magic + 2 version + 2 header_len).
    // Pad header with spaces + trailing '\n' so total header size is a multiple of 64 bytes.
    const size_t preamble = 10;
    const size_t rem      = (preamble + header.size() + 1) % 64;
    const size_t pad      = (rem == 0) ? 0 : (64 - rem);
    header.append(pad, ' ');
    header.push_back('\n');

    if (header.size() > (size_t) std::numeric_limits<uint16_t>::max()) {
        return false;
    }

    const uint16_t hlen = (uint16_t) header.size();
    uint8_t prefix[10] = {
        0x93, 'N', 'U', 'M', 'P', 'Y',
        0x01, 0x00,
        (uint8_t)(hlen & 0xFFu),
        (uint8_t)((hlen >> 8) & 0xFFu),
    };

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    ofs.write(reinterpret_cast<const char *>(prefix), sizeof(prefix));
    ofs.write(header.data(), (std::streamsize) header.size());
    const size_t n_elems = (size_t) d0 * (size_t) d1 * (size_t) d2;
    ofs.write(reinterpret_cast<const char *>(data), (std::streamsize)(n_elems * sizeof(float)));
    ofs.flush();
    return ofs.good();
}

llama_kvq_dump::llama_kvq_dump(
        llama_kvq_dump_config cfg_in,
        std::vector<bool> full_attn_mask_in,
        ggml_backend_sched_eval_callback chained_cb_in,
        void * chained_user_data_in) :
    cfg(std::move(cfg_in)),
    full_attn_mask(std::move(full_attn_mask_in)),
    chained_cb(chained_cb_in),
    chained_user_data(chained_user_data_in) {}

std::unique_ptr<llama_kvq_dump> llama_kvq_dump::create_from_env(
        const llama_hparams & hparams,
        ggml_backend_sched_eval_callback chained_cb,
        void * chained_user_data) {
    llama_kvq_dump_config cfg;
    if (!llama_kvq_dump_parse_env(cfg)) {
        return nullptr;
    }
    return create(std::move(cfg), llama_kvq_dump_full_attn_mask(hparams), chained_cb, chained_user_data);
}

std::unique_ptr<llama_kvq_dump> llama_kvq_dump::create(
        llama_kvq_dump_config cfg,
        std::vector<bool> full_attn_mask,
        ggml_backend_sched_eval_callback chained_cb,
        void * chained_user_data) {
    if (cfg.dump_dir.empty()) {
        return nullptr;
    }
    std::error_code ec;
    std::filesystem::create_directories(cfg.dump_dir, ec);
    if (ec) {
        LLAMA_LOG_ERROR("%s: failed to create LLAMA_DUMP_POST_ROPE_KQ_DIR '%s': %s\n",
                __func__, cfg.dump_dir.c_str(), ec.message().c_str());
        return nullptr;
    }
    auto inst = std::unique_ptr<llama_kvq_dump>(
            new llama_kvq_dump(std::move(cfg), std::move(full_attn_mask), chained_cb, chained_user_data));
    LLAMA_LOG_INFO("%s: enabled post-RoPE K/Q dump hook (%s): dir='%s' full_attn_layers=%zu max_prompts=%u\n",
            __func__, k_kvq_kmean_dump_hook_marker,
            inst->cfg.dump_dir.c_str(), inst->n_full_attn_layers(), inst->cfg.max_prompts);
    return inst;
}

size_t llama_kvq_dump::n_full_attn_layers() const {
    size_t n = 0;
    for (bool b : full_attn_mask) {
        if (b) {
            ++n;
        }
    }
    return n;
}

bool llama_kvq_dump::limit_reached() const {
    return cfg.max_prompts > 0 && prompts_completed >= cfg.max_prompts;
}

uint32_t llama_kvq_dump::prompts_dumped() const {
    uint32_t n = prompts_completed;
    if (!in_decode_scope && wrote_in_ubatch && !limit_reached()) {
        ++n;
    }
    return n;
}

void llama_kvq_dump::begin_decode(bool is_warmup) {
    in_decode_scope     = true;
    skip_current_decode = is_warmup || limit_reached();
    wrote_in_decode     = false;
    wrote_in_ubatch     = false;
    cur_ubatch_idx      = 0;
    seen_keys.clear();
}

void llama_kvq_dump::on_ubatch_begin() {
    if (wrote_in_ubatch) {
        ++cur_ubatch_idx;
        wrote_in_ubatch = false;
        seen_keys.clear();
    }
}

void llama_kvq_dump::end_decode() {
    if (wrote_in_decode) {
        ++prompts_completed;
        ++cur_prompt_idx;
    }
    in_decode_scope     = false;
    skip_current_decode = false;
    wrote_in_decode     = false;
    wrote_in_ubatch     = false;
    cur_ubatch_idx      = 0;
    seen_keys.clear();
}

bool llama_kvq_dump::eval_callback(ggml_tensor * t, bool ask, void * user_data) {
    auto * self = static_cast<llama_kvq_dump *>(user_data);
    return self != nullptr ? self->on_eval(t, ask) : true;
}

bool llama_kvq_dump::on_eval(ggml_tensor * t, bool ask) {
    if (ask) {
        const bool chained_wants = chained_cb ? chained_cb(t, true, chained_user_data) : false;
        last_asked_tensor  = t;
        last_chained_wants = chained_wants;

        bool we_want = false;
        if (!skip_current_decode && !limit_reached()) {
            const auto parsed = llama_kvq_dump_match_tensor(t, full_attn_mask);
            if (parsed.matched) {
                const uint64_t key = make_dump_key(parsed.layer, parsed.kind);
                if (!in_decode_scope && seen_keys.count(key) != 0) {
                    // Standalone scheduler run started a new prompt pass.
                    ++prompts_completed;
                    ++cur_prompt_idx;
                    seen_keys.clear();
                    wrote_in_ubatch = false;
                }
                if (!limit_reached()) {
                    we_want = true;
                }
            }
        }
        return we_want || chained_wants;
    }

    if (!skip_current_decode && !limit_reached()) {
        const auto parsed = llama_kvq_dump_match_tensor(t, full_attn_mask);
        if (parsed.matched) {
            if (dump_tensor(t, parsed)) {
                seen_keys.insert(make_dump_key(parsed.layer, parsed.kind));
                wrote_in_ubatch = true;
                wrote_in_decode = true;
                ++n_tensors_dumped;
            }
        }
    }

    if (chained_cb) {
        const bool call_chained = (t == last_asked_tensor) ? last_chained_wants
                                                           : chained_cb(t, true, chained_user_data);
        if (call_chained && !chained_cb(t, false, chained_user_data)) {
            return false;
        }
    }
    return true;
}

bool llama_kvq_dump::dump_tensor(const ggml_tensor * t, const llama_kvq_dump_parsed_tensor & parsed) {
    const int64_t head_dim = t->ne[0];
    const int64_t n_head   = t->ne[1];
    const int64_t n_tok_d2 = t->ne[2];
    const int64_t n_tok_d3 = t->ne[3];
    const int64_t n_tokens = n_tok_d2 * n_tok_d3;

    const size_t span_bytes = tensor_required_span_bytes(t);
    if (span_bytes == 0) {
        return false;
    }

    const uint8_t * base_ptr = nullptr;
    if (t->buffer != nullptr) {
        raw_buf.resize(span_bytes);
        ggml_backend_tensor_get(t, raw_buf.data(), 0, span_bytes);
        base_ptr = raw_buf.data();
    } else if (t->data != nullptr) {
        base_ptr = static_cast<const uint8_t *>(t->data);
    } else {
        return false;
    }

    // Transpose ggml [head_dim, n_head, n_tokens] -> NumPy float32 C-order (n_head, head_dim, n_tokens).
    const size_t n_elems = (size_t) n_head * (size_t) head_dim * (size_t) n_tokens;
    f32_buf.resize(n_elems);

    for (int64_t h = 0; h < n_head; ++h) {
        const size_t off_h = (size_t) h * t->nb[1];
        for (int64_t d = 0; d < head_dim; ++d) {
            const size_t off_hd = off_h + (size_t) d * t->nb[0];
            float * dst_row = f32_buf.data() + ((size_t) h * (size_t) head_dim + (size_t) d) * (size_t) n_tokens;
            int64_t tok = 0;
            for (int64_t i3 = 0; i3 < n_tok_d3; ++i3) {
                const size_t off_i3 = off_hd + (size_t) i3 * t->nb[3];
                for (int64_t i2 = 0; i2 < n_tok_d2; ++i2) {
                    const uint8_t * p = base_ptr + off_i3 + (size_t) i2 * t->nb[2];
                    dst_row[tok++] = decode_scalar(p, t->type);
                }
            }
        }
    }

    char fname[128];
    if (cur_ubatch_idx == 0) {
        std::snprintf(fname, sizeof(fname), "prompt_%04u_layer_%04u_%c.npy",
                cur_prompt_idx, parsed.layer, parsed.kind);
    } else {
        std::snprintf(fname, sizeof(fname), "prompt_%04u_u%04u_layer_%04u_%c.npy",
                cur_prompt_idx, cur_ubatch_idx, parsed.layer, parsed.kind);
    }

    const std::string full_path = (std::filesystem::path(cfg.dump_dir) / fname).string();
    if (!llama_kvq_dump_write_npy_f32(full_path, f32_buf.data(), n_head, head_dim, n_tokens)) {
        LLAMA_LOG_ERROR("%s: failed to write '%s'\n", __func__, full_path.c_str());
        return false;
    }

    const std::string meta_path = (std::filesystem::path(cfg.dump_dir) / "metadata.jsonl").string();
    std::ofstream mfs(meta_path, std::ios::app);
    if (mfs.is_open()) {
        const char * tname = ggml_get_name(t);
        mfs << "{\"prompt_idx\":" << cur_prompt_idx
            << ",\"ubatch_idx\":" << cur_ubatch_idx
            << ",\"layer\":" << parsed.layer
            << ",\"kind\":\"" << parsed.kind << "\""
            << ",\"file\":\"" << json_escape(fname) << "\""
            << ",\"shape\":[" << n_head << "," << head_dim << "," << n_tokens << "]"
            << ",\"dtype\":\"float32\""
            << ",\"ggml_type\":\"" << ggml_type_name(t->type) << "\""
            << ",\"tensor_name\":\"" << json_escape(tname ? tname : "") << "\"}\n";
    }
    return true;
}
