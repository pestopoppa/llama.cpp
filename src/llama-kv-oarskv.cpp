#include "llama-kv-oarskv.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

static thread_local const llama_oarskv_config * g_oarskv_cfg = nullptr;

llama_oarskv_config_scope::llama_oarskv_config_scope(const llama_oarskv_config * cfg) : prev(g_oarskv_cfg) {
    g_oarskv_cfg = cfg;
}

llama_oarskv_config_scope::~llama_oarskv_config_scope() {
    g_oarskv_cfg = prev;
}

const llama_oarskv_config * llama_oarskv_config_current() {
    return g_oarskv_cfg;
}

// minimal field extraction from one safetensors header entry: {"dtype":"BOOL","shape":[2,256],"data_offsets":[a,b]}
static bool st_field(const std::string & obj, const char * key, std::string & val) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = obj.find(k);
    if (p == std::string::npos) {
        return false;
    }
    p = obj.find(':', p + k.size());
    if (p == std::string::npos) {
        return false;
    }
    ++p;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) {
        ++p;
    }
    if (p >= obj.size()) {
        return false;
    }
    size_t e;
    if (obj[p] == '"') {
        e = obj.find('"', p + 1);
        if (e == std::string::npos) {
            return false;
        }
        val = obj.substr(p + 1, e - p - 1);
    } else if (obj[p] == '[') {
        e = obj.find(']', p);
        if (e == std::string::npos) {
            return false;
        }
        val = obj.substr(p + 1, e - p - 1);
    } else {
        return false;
    }
    return true;
}

static std::vector<uint64_t> st_ints(const std::string & s) {
    std::vector<uint64_t> res;
    const char * p = s.c_str();
    while (*p) {
        while (*p && (*p < '0' || *p > '9')) {
            ++p;
        }
        if (!*p) {
            break;
        }
        char * end = nullptr;
        res.push_back(strtoull(p, &end, 10));
        p = end;
    }
    return res;
}

bool llama_oarskv_load_masks(const std::string & path, const std::string & profile, llama_oarskv_masks & out, std::string & err) {
    out = {};
    out.path    = path;
    out.profile = profile;

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    uint8_t hb[8];
    if (!f.read((char *) hb, 8)) {
        err = "short file";
        return false;
    }
    uint64_t n_hdr = 0;
    for (int i = 7; i >= 0; --i) {
        n_hdr = (n_hdr << 8) | hb[i];
    }
    if (n_hdr == 0 || n_hdr > (64u << 20)) {
        err = "bad safetensors header size";
        return false;
    }
    std::string hdr(n_hdr, '\0');
    if (!f.read(&hdr[0], (std::streamsize) n_hdr)) {
        err = "short header";
        return false;
    }
    f.seekg(0, std::ios::end);
    const uint64_t file_size = (uint64_t) f.tellg();
    const uint64_t data0     = 8 + n_hdr;

    const std::string pfx = "\"" + profile + ".layer_";
    for (size_t p = hdr.find(pfx); p != std::string::npos; p = hdr.find(pfx, p + 1)) {
        const char * q   = hdr.c_str() + p + pfx.size();
        char       * end = nullptr;
        const unsigned long il = strtoul(q, &end, 10);
        if (end == q || strncmp(end, ".mask\"", 6) != 0) {
            continue;
        }
        const size_t ob = hdr.find('{', (size_t) (end - hdr.c_str()));
        const size_t oe = ob == std::string::npos ? ob : hdr.find('}', ob);
        if (oe == std::string::npos) {
            err = "malformed header entry for layer " + std::to_string(il);
            return false;
        }
        const std::string obj = hdr.substr(ob, oe - ob + 1);
        std::string dtype, shape_s, offs_s;
        if (!st_field(obj, "dtype", dtype) || !st_field(obj, "shape", shape_s) || !st_field(obj, "data_offsets", offs_s)) {
            err = "missing dtype/shape/data_offsets for layer " + std::to_string(il);
            return false;
        }
        if (dtype != "BOOL" && dtype != "U8") {
            err = "mask dtype must be BOOL or U8, got " + dtype;
            return false;
        }
        const auto shape = st_ints(shape_s);
        const auto offs  = st_ints(offs_s);
        if (shape.size() != 2 || shape[1] != LLAMA_OARSKV_HEAD_DIM || shape[0] == 0 || shape[0] > 256 || offs.size() != 2 ||
            offs[1] - offs[0] != shape[0]*shape[1] || data0 + offs[1] > file_size) {
            err = "bad mask shape/offsets for layer " + std::to_string(il);
            return false;
        }
        llama_oarskv_layer_mask m;
        m.n_head = (uint32_t) shape[0];
        m.prot.resize(shape[0]*shape[1]);
        f.clear();
        f.seekg((std::streamoff) (data0 + offs[0]));
        if (!f.read((char *) m.prot.data(), (std::streamsize) m.prot.size())) {
            err = "short mask data for layer " + std::to_string(il);
            return false;
        }
        for (auto & b : m.prot) {
            b = b ? 1 : 0;
        }
        out.layers[(uint32_t) il] = std::move(m);
    }
    if (out.layers.empty()) {
        err = "no tensors named " + profile + ".layer_<il>.mask in " + path;
        return false;
    }
    return true;
}

void llama_oarskv_build_order(const uint8_t * prot, int32_t head_offset, int32_t * ord) {
    int32_t n_prot = 0;
    for (int c = 0; c < LLAMA_OARSKV_HEAD_DIM; ++c) {
        n_prot += prot[c] ? 1 : 0;
    }
    ord[0] = n_prot;
    ord[1] = head_offset;
    int s = 0;
    for (int pass = 0; pass < 2; ++pass) { // ascending unprotected, then ascending protected
        for (int c = 0; c < LLAMA_OARSKV_HEAD_DIM; ++c) {
            if ((prot[c] ? 1 : 0) == pass) {
                ord[2 + s] = c;
                ord[2 + LLAMA_OARSKV_HEAD_DIM + c] = s;
                ++s;
            }
        }
    }
}

size_t llama_oarskv_k_head_bytes(uint32_t n_prot) {
    return (size_t) (LLAMA_OARSKV_HEAD_DIM - n_prot)*8 + (size_t) n_prot*16 + (size_t) LLAMA_OARSKV_HEAD_DIM*4;
}

uint32_t llama_oarskv_ring_rows(uint32_t tail, uint32_t n_ubatch) {
    const uint32_t n = tail + LLAMA_OARSKV_GROUP + n_ubatch;
    return (n + LLAMA_OARSKV_GROUP - 1)/LLAMA_OARSKV_GROUP*LLAMA_OARSKV_GROUP;
}

llama_oarskv_footprint llama_oarskv_layer_footprint(const std::vector<uint32_t> & n_prot, uint32_t kv_size, uint32_t n_ring) {
    llama_oarskv_footprint fp;
    const size_t n_groups = (kv_size + LLAMA_OARSKV_GROUP - 1)/LLAMA_OARSKV_GROUP;
    size_t group_bytes = 0;
    for (uint32_t np : n_prot) {
        group_bytes += llama_oarskv_k_head_bytes(np);
    }
    fp.packed_k = group_bytes*n_groups;
    fp.packed_v = (size_t) 96*n_prot.size()*LLAMA_OARSKV_GROUP*n_groups;
    fp.ring     = (size_t) 2*n_ring*LLAMA_OARSKV_HEAD_DIM*n_prot.size()*sizeof(uint16_t);
    return fp;
}
