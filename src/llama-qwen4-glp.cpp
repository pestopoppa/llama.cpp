#include "llama-qwen4-glp.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

static std::runtime_error glp_error(const std::string & msg) {
    return std::runtime_error("qwen4-glp: " + msg);
}

llama_qwen4_glp_config llama_qwen4_glp_config_from_env() {
    llama_qwen4_glp_config cfg;

    const char * alpha = getenv("LLAMA_QWEN4_GLP_ALPHA");
    if (!alpha || !*alpha) {
        return cfg;
    }

    char * end = nullptr;
    cfg.alpha = std::strtof(alpha, &end);
    if (end == alpha || *end || !std::isfinite(cfg.alpha)) {
        throw glp_error("LLAMA_QWEN4_GLP_ALPHA is not a finite float");
    }
    if (!cfg.active()) {
        return cfg;
    }

    const char * seed = getenv("LLAMA_QWEN4_GLP_SYNTH_SEED");
    const char * file = getenv("LLAMA_QWEN4_GLP_VEC_FILE");
    const char * sha  = getenv("LLAMA_QWEN4_GLP_VEC_SHA256");

    if ((seed != nullptr) == (file != nullptr)) {
        throw glp_error("a non-zero alpha needs exactly one of LLAMA_QWEN4_GLP_SYNTH_SEED / LLAMA_QWEN4_GLP_VEC_FILE");
    }

    if (seed) {
        errno = 0;
        cfg.seed = std::strtoull(seed, &end, 10);
        if (*seed < '0' || *seed > '9' || *end || errno) {
            throw glp_error("LLAMA_QWEN4_GLP_SYNTH_SEED is not an unsigned integer");
        }
    } else {
        if (!*file || !sha || !*sha) {
            throw glp_error("LLAMA_QWEN4_GLP_VEC_FILE requires LLAMA_QWEN4_GLP_VEC_SHA256");
        }
        cfg.vec_file   = file;
        cfg.vec_sha256 = sha;
    }

    return cfg;
}

const llama_qwen4_glp_config & llama_qwen4_glp_get_config() {
    static const llama_qwen4_glp_config cfg = llama_qwen4_glp_config_from_env();
    return cfg;
}

// splitmix64 uniforms in [-1, 1), normalized in double; no libm beyond sqrt, so it is reproducible
std::vector<float> llama_qwen4_glp_synth_dir(uint64_t seed, uint32_t layer, int64_t dim) {
    auto mix = [](uint64_t z) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };

    uint64_t state = mix(mix(seed + 0x9e3779b97f4a7c15ull) + layer);

    std::vector<double> v(dim);
    double ss = 0.0;
    for (auto & e : v) {
        state += 0x9e3779b97f4a7c15ull;
        e = (double) (mix(state) >> 11) * (2.0 / 9007199254740992.0) - 1.0;
        ss += e*e;
    }

    const double inv = 1.0 / std::sqrt(ss);

    std::vector<float> out(dim);
    for (int64_t i = 0; i < dim; ++i) {
        out[i] = (float) (v[i] * inv);
    }
    return out;
}

// FIPS 180-4
std::string llama_qwen4_glp_sha256_hex(const void * data, size_t size) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };

    const uint8_t * p = (const uint8_t *) data;
    std::vector<uint8_t> msg(p, p + size);
    msg.push_back(0x80);
    while (msg.size() % 64 != 56) {
        msg.push_back(0);
    }
    for (int i = 7; i >= 0; --i) {
        msg.push_back((uint8_t) (((uint64_t) size * 8) >> (8*i)));
    }

    auto ror = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };

    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const uint8_t * b = &msg[off + 4*i];
            w[i] = ((uint32_t) b[0] << 24) | ((uint32_t) b[1] << 16) | ((uint32_t) b[2] << 8) | b[3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i-15],  7) ^ ror(w[i-15], 18) ^ (w[i-15] >>  3);
            const uint32_t s1 = ror(w[i- 2], 17) ^ ror(w[i- 2], 19) ^ (w[i- 2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t v[8];
        memcpy(v, h, sizeof(v));
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = v[7] + (ror(v[4], 6) ^ ror(v[4], 11) ^ ror(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
            const uint32_t t2 = (ror(v[0], 2) ^ ror(v[0], 13) ^ ror(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            memmove(v + 1, v, 7*sizeof(v[0]));
            v[4] += t1;
            v[0]  = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) {
            h[i] += v[i];
        }
    }

    char hex[65];
    for (int i = 0; i < 8; ++i) {
        snprintf(hex + 8*i, 9, "%08x", h[i]);
    }
    return hex;
}

std::map<uint32_t, std::vector<float>> llama_qwen4_glp_load(
        const std::string & path, const std::string & sha256_hex, int64_t dim, uint32_t n_layer) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw glp_error("cannot open " + path);
    }
    const std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    // hash and parse the same bytes
    if (llama_qwen4_glp_sha256_hex(buf.data(), buf.size()) != sha256_hex) {
        throw glp_error("SHA-256 mismatch for " + path);
    }

    if (buf.size() < 16 || memcmp(buf.data(), "Q4GLPV01", 8) != 0) {
        throw glp_error("bad magic or truncated header");
    }

    uint32_t file_dim = 0;
    uint32_t count    = 0;
    memcpy(&file_dim, buf.data() +  8, 4);
    memcpy(&count,    buf.data() + 12, 4);

    if (dim <= 0 || file_dim != (uint64_t) dim) {
        throw glp_error("wrong direction width");
    }

    const size_t rec = 4 + (size_t) dim * sizeof(float);
    if (count == 0 || count > n_layer || buf.size() != 16 + count*rec) {
        throw glp_error("bad record count or file size");
    }

    std::map<uint32_t, std::vector<float>> out;
    for (uint32_t i = 0; i < count; ++i) {
        const char * p = buf.data() + 16 + i*rec;

        uint32_t layer = 0;
        memcpy(&layer, p, 4);
        if (layer >= n_layer || out.count(layer)) {
            throw glp_error("layer index out of range or duplicated");
        }

        std::vector<float> u(dim);
        memcpy(u.data(), p + 4, (size_t) dim * sizeof(float));

        double ss = 0.0;
        for (float e : u) {
            ss += (double) e * e;
        }
        if (!(std::fabs(std::sqrt(ss) - 1.0) <= 1e-4)) { // also rejects NaN
            throw glp_error("direction for layer " + std::to_string(layer) + " is not unit norm");
        }

        out[layer] = std::move(u);
    }

    return out;
}

ggml_tensor * llama_qwen4_glp_project(ggml_context * ctx, ggml_tensor * x, ggml_tensor * u, float alpha) {
    if (alpha == 0.0f) {
        return x;
    }

    const int64_t dim = x->ne[0] * x->ne[1];
    const int64_t nt  = x->ne[2];

    GGML_ASSERT(x->ne[3] == 1 && ggml_is_contiguous(x) && ggml_nelements(u) == dim);

    ggml_tensor * x2 = ggml_reshape_2d(ctx, x, dim, nt);
    ggml_tensor * c  = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, u, dim, 1), x2); // [1, nt]
    c = ggml_reshape_3d(ctx, c, 1, 1, nt);

    ggml_tensor * p = ggml_repeat(ctx, ggml_reshape_3d(ctx, u, x->ne[0], x->ne[1], 1), x);
    p = ggml_scale(ctx, ggml_mul(ctx, p, c), alpha);

    return ggml_sub(ctx, x, p);
}
