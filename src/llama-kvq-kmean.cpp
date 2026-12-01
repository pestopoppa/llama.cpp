#include "llama-kvq-kmean.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

static const char k_kvq_kmean_static_sub_marker[] __attribute__((used)) =
    LLAMA_KVQ_KMEAN_WAVE8_MARKER;

static uint32_t read_u32_le(const uint8_t * p) {
    return (uint32_t) p[0]
         | ((uint32_t) p[1] << 8)
         | ((uint32_t) p[2] << 16)
         | ((uint32_t) p[3] << 24);
}

static void write_u32_le(uint8_t * p, uint32_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) ((v >> 8) & 0xffu);
    p[2] = (uint8_t) ((v >> 16) & 0xffu);
    p[3] = (uint8_t) ((v >> 24) & 0xffu);
}

bool llama_kvq_kmean_table::layer_has_nonzero(uint32_t il) const {
    const float * ptr = layer_data(il);
    if (ptr == nullptr) {
        return false;
    }
    const size_t n = layer_elems();
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = (double) ptr[i];
        sum_sq += v * v;
    }
    return sum_sq > 0.0;
}

const char * llama_kvq_kmean_env_path(const char * env_val) {
    if (env_val == nullptr || env_val[0] == '\0') {
        return nullptr;
    }
    return env_val;
}

bool llama_kvq_kmean_load_file(
        const char * path,
        llama_kvq_kmean_table & out,
        std::string & err) {
    out = llama_kvq_kmean_table{};
    err.clear();

    if (path == nullptr || path[0] == '\0') {
        err = "empty path";
        return false;
    }

    FILE * fp = std::fopen(path, "rb");
    if (!fp) {
        err = std::string("cannot open file: ") + path;
        return false;
    }

    uint8_t hdr[LLAMA_KVQ_KMEAN_HEADER_BYTES];
    if (std::fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        std::fclose(fp);
        err = "truncated header (< 20 bytes)";
        return false;
    }

    if (std::memcmp(hdr, LLAMA_KVQ_KMEAN_MAGIC, LLAMA_KVQ_KMEAN_MAGIC_LEN) != 0) {
        std::fclose(fp);
        err = "bad magic (expected 'KMEAN001')";
        return false;
    }

    const uint32_t n_layer   = read_u32_le(hdr + 8);
    const uint32_t n_head_kv = read_u32_le(hdr + 12);
    const uint32_t head_dim  = read_u32_le(hdr + 16);

    if (n_layer == 0 || n_head_kv == 0 || head_dim == 0) {
        std::fclose(fp);
        err = "zero dimension in header";
        return false;
    }

    // Overflow-safe total element & byte count calculation
    const uint64_t n_elems_u64 = (uint64_t) n_layer * (uint64_t) n_head_kv * (uint64_t) head_dim;
    if (n_elems_u64 > (uint64_t) (std::numeric_limits<size_t>::max() / sizeof(float)) ||
        n_elems_u64 > (1ull << 30)) {
        std::fclose(fp);
        err = "unreasonable tensor size in header";
        return false;
    }

    const size_t n_elems = (size_t) n_elems_u64;
    const size_t expected_payload_bytes = n_elems * sizeof(float);
    const size_t expected_file_bytes    = LLAMA_KVQ_KMEAN_HEADER_BYTES + expected_payload_bytes;

    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        err = "fseek(SEEK_END) failed";
        return false;
    }
    const long fsize = std::ftell(fp);
    if (fsize < 0 || (size_t) fsize != expected_file_bytes) {
        std::fclose(fp);
        err = "file size mismatch (got " + std::to_string(fsize) +
              " bytes, expected " + std::to_string(expected_file_bytes) + " bytes)";
        return false;
    }

    if (std::fseek(fp, (long) LLAMA_KVQ_KMEAN_HEADER_BYTES, SEEK_SET) != 0) {
        std::fclose(fp);
        err = "fseek(payload) failed";
        return false;
    }

    std::vector<float> buf(n_elems);
    if (std::fread(buf.data(), sizeof(float), n_elems, fp) != n_elems) {
        std::fclose(fp);
        err = "short read on float32 payload";
        return false;
    }
    std::fclose(fp);

    for (size_t i = 0; i < n_elems; ++i) {
        if (!std::isfinite(buf[i])) {
            err = "non-finite float32 value at index " + std::to_string(i);
            return false;
        }
    }

    out.n_layer     = n_layer;
    out.n_head_kv   = n_head_kv;
    out.head_dim    = head_dim;
    out.data        = std::move(buf);
    out.source_path = path;
    return true;
}

bool llama_kvq_kmean_save_file(
        const char * path,
        uint32_t n_layer,
        uint32_t n_head_kv,
        uint32_t head_dim,
        const float * data,
        std::string & err) {
    err.clear();
    if (path == nullptr || path[0] == '\0' || data == nullptr ||
        n_layer == 0 || n_head_kv == 0 || head_dim == 0) {
        err = "invalid arguments to llama_kvq_kmean_save_file";
        return false;
    }

    const size_t n_elems = (size_t) n_layer * (size_t) n_head_kv * (size_t) head_dim;
    FILE * fp = std::fopen(path, "wb");
    if (!fp) {
        err = std::string("cannot open output file: ") + path;
        return false;
    }

    uint8_t hdr[LLAMA_KVQ_KMEAN_HEADER_BYTES];
    std::memcpy(hdr, LLAMA_KVQ_KMEAN_MAGIC, LLAMA_KVQ_KMEAN_MAGIC_LEN);
    write_u32_le(hdr + 8,  n_layer);
    write_u32_le(hdr + 12, n_head_kv);
    write_u32_le(hdr + 16, head_dim);

    const bool ok =
        std::fwrite(hdr, 1, sizeof(hdr), fp) == sizeof(hdr) &&
        std::fwrite(data, sizeof(float), n_elems, fp) == n_elems;
    std::fclose(fp);
    if (!ok) {
        err = std::string("short write to ") + path;
        return false;
    }
    return true;
}

bool llama_kvq_kmean_validate_model(
        const llama_kvq_kmean_table & tbl,
        uint32_t model_n_layer,
        uint32_t model_n_layer_all,
        const std::vector<uint32_t> & full_attn_layers,
        const std::vector<uint32_t> & full_attn_n_head_kv,
        const std::vector<uint32_t> & full_attn_head_dim,
        std::string & err) {
    err.clear();
    if (full_attn_layers.size() != full_attn_n_head_kv.size() ||
        full_attn_layers.size() != full_attn_head_dim.size()) {
        err = "internal layer metadata vector length mismatch";
        return false;
    }
    if (tbl.n_layer != model_n_layer && tbl.n_layer != model_n_layer_all) {
        err = "n_layer mismatch (file=" + std::to_string(tbl.n_layer) +
              ", model=" + std::to_string(model_n_layer) +
              ", model_all=" + std::to_string(model_n_layer_all) + ")";
        return false;
    }
    for (size_t i = 0; i < full_attn_layers.size(); ++i) {
        const uint32_t il = full_attn_layers[i];
        if (il >= tbl.n_layer) {
            continue; // MTP / auxiliary layer outside trunk table
        }
        if (full_attn_n_head_kv[i] != tbl.n_head_kv) {
            err = "layer " + std::to_string(il) + " n_head_kv mismatch (file=" +
                  std::to_string(tbl.n_head_kv) + ", model=" +
                  std::to_string(full_attn_n_head_kv[i]) + ")";
            return false;
        }
        if (full_attn_head_dim[i] != tbl.head_dim) {
            err = "layer " + std::to_string(il) + " head_dim mismatch (file=" +
                  std::to_string(tbl.head_dim) + ", model=" +
                  std::to_string(full_attn_head_dim[i]) + ")";
            return false;
        }
    }
    return true;
}

bool llama_kvq_kmean_layer_eligible(
        bool is_full_attn,
        bool is_mla,
        float eff_logit_softcap,
        bool has_sinks,
        bool layer_nonzero) {
    if (!is_full_attn || is_mla) {
        return false;
    }
    if (eff_logit_softcap != 0.0f) {
        return false;
    }
    if (has_sinks) {
        return false;
    }
    return layer_nonzero;
}
