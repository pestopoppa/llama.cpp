// FlashHead two-stage lm_head gather (V141-FLASHHEAD-QWEN4-GATHER). Header-only, C++17, no deps.
// Stage 1: int8 centroid scoring -> exact top-p clusters.
// Stage 2: gather p*cluster_size lm_head rows, exact f32 dots, argmax.
// Default OFF: enabled only when env GGML_FLASHHEAD_GATHER is set to a non-"0" value.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

namespace flashhead {

inline bool gather_enabled() {
    const char * v = std::getenv("GGML_FLASHHEAD_GATHER");
    return v && *v && std::strcmp(v, "0") != 0;
}

struct FlashHeadIndex {
    int64_t n_clusters = 0;
    int64_t cluster_size = 0;
    int64_t dim = 0;
    int64_t vocab_size = 0; // n_clusters * cluster_size
    const int8_t  * centroids_int8       = nullptr; // [n_clusters, dim]
    const float   * centroid_scales_f32  = nullptr; // [n_clusters]
    const int32_t * cluster_index_i32    = nullptr; // [n_clusters, cluster_size]
    FlashHeadIndex() = default;
    FlashHeadIndex(int64_t nc, int64_t cs, int64_t d, const int8_t * c, const float * s, const int32_t * ci)
        : n_clusters(nc), cluster_size(cs), dim(d), vocab_size(nc * cs),
          centroids_int8(c), centroid_scales_f32(s), cluster_index_i32(ci) {}
};

// True iff every token id in [0, vocab_size) appears exactly once.
inline bool validate_permutation(const FlashHeadIndex & idx) {
    if (idx.vocab_size <= 0 || !idx.cluster_index_i32) return false;
    std::vector<uint8_t> seen((size_t) idx.vocab_size, 0);
    for (int64_t i = 0; i < idx.vocab_size; ++i) {
        const int32_t t = idx.cluster_index_i32[i];
        if (t < 0 || t >= idx.vocab_size || seen[(size_t) t]) return false;
        seen[(size_t) t] = 1;
    }
    return true;
}

// ---- minimal NPY v1/v2 loader (C-order only) ----
struct Npy {
    std::vector<char>    data;
    std::vector<int64_t> shape;
    std::string          descr;
    const char * ptr() const { return data.data(); }
};

inline bool load_npy(const std::string & path, Npy & n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() < 12 || std::memcmp(b.data(), "\x93NUMPY", 6) != 0) return false;
    const int major = b[6];
    size_t hlen, off;
    if (major == 1) { hlen = (uint8_t) b[8] | ((size_t)(uint8_t) b[9] << 8); off = 10; }
    else if (major == 2 || major == 3) {
        hlen = (uint8_t) b[8] | ((size_t)(uint8_t) b[9] << 8) | ((size_t)(uint8_t) b[10] << 16) | ((size_t)(uint8_t) b[11] << 24);
        off = 12;
    } else return false;
    if (off + hlen > b.size()) return false;
    const std::string h(b.data() + off, hlen);
    size_t p = h.find("'descr'");
    if (p == std::string::npos) return false;
    p = h.find('\'', p + 7);
    if (p == std::string::npos) return false;
    size_t q = h.find('\'', p + 1);
    if (q == std::string::npos) return false;
    n.descr = h.substr(p + 1, q - p - 1);
    if (h.find("'fortran_order': False") == std::string::npos) return false;
    p = h.find('(', h.find("'shape'"));
    q = h.find(')', p);
    if (p == std::string::npos || q == std::string::npos) return false;
    const std::string s = h.substr(p + 1, q - p - 1);
    n.shape.clear();
    for (size_t i = 0; i < s.size();) {
        if (s[i] >= '0' && s[i] <= '9') { size_t e; n.shape.push_back(std::stoll(s.substr(i), &e)); i += e; } else ++i;
    }
    n.data.assign(b.begin() + (std::ptrdiff_t)(off + hlen), b.end());
    int64_t cnt = 1;
    for (int64_t d : n.shape) cnt *= d;
    const size_t esz = n.descr == "|i1" ? 1 : 4;
    return n.data.size() == (size_t) cnt * esz;
}

// Owns the three NPY arrays of a centroid bundle directory.
struct LoadedIndex {
    Npy cen, sc, ci;
    FlashHeadIndex idx;
};
inline bool load_index(const std::string & dir, LoadedIndex & L) {
    if (!load_npy(dir + "/centroids_int8.npy", L.cen) || !load_npy(dir + "/centroid_scales_f32.npy", L.sc) ||
        !load_npy(dir + "/cluster_index_i32.npy", L.ci)) return false;
    if (L.cen.descr != "|i1" || L.sc.descr != "<f4" || L.ci.descr != "<i4" || L.cen.shape.size() != 2 ||
        L.ci.shape.size() != 2 || L.sc.shape.size() != 1 || L.cen.shape[0] != L.ci.shape[0] ||
        L.sc.shape[0] != L.cen.shape[0]) return false;
    L.idx = FlashHeadIndex(L.cen.shape[0], L.ci.shape[1], L.cen.shape[1],
                           (const int8_t *) L.cen.ptr(), (const float *) L.sc.ptr(), (const int32_t *) L.ci.ptr());
    return true;
}

inline float dot_i8_f32_scalar(const int8_t * a, const float * h, int64_t n) {
    float s = 0.f;
    for (int64_t i = 0; i < n; ++i) s += (float) a[i] * h[i];
    return s;
}
inline float dot_f32_scalar(const float * a, const float * h, int64_t n) {
    float s = 0.f;
    for (int64_t i = 0; i < n; ++i) s += a[i] * h[i];
    return s;
}

inline float dot_i8_f32(const int8_t * a, const float * h, int64_t n) {
    int64_t i = 0;
    float tail = 0.f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 x = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(a + i))));
        acc = _mm512_fmadd_ps(x, _mm512_loadu_ps(h + i), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(a + i))));
        acc = _mm256_fmadd_ps(x, _mm256_loadu_ps(h + i), acc);
    }
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    l = _mm_add_ps(l, _mm_movehl_ps(l, l));
    l = _mm_add_ss(l, _mm_shuffle_ps(l, l, 1));
    float s = _mm_cvtss_f32(l);
#else
    float s = 0.f;
#endif
    for (; i < n; ++i) tail += (float) a[i] * h[i];
    return s + tail;
}

inline float dot_f32(const float * a, const float * h, int64_t n) {
    int64_t i = 0;
    float tail = 0.f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(h + i), acc);
    float s = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(h + i), acc);
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    l = _mm_add_ps(l, _mm_movehl_ps(l, l));
    l = _mm_add_ss(l, _mm_shuffle_ps(l, l, 1));
    float s = _mm_cvtss_f32(l);
#else
    float s = 0.f;
#endif
    for (; i < n; ++i) tail += a[i] * h[i];
    return s + tail;
}

// score[c] = scale[c] * dot(centroid[c], hidden) for all clusters.
inline void stage1_scores(const FlashHeadIndex & idx, const float * hidden, float * scores, bool simd = true) {
    for (int64_t c = 0; c < idx.n_clusters; ++c) {
        const int8_t * row = idx.centroids_int8 + c * idx.dim;
        const float d = simd ? dot_i8_f32(row, hidden, idx.dim) : dot_i8_f32_scalar(row, hidden, idx.dim);
        scores[c] = idx.centroid_scales_f32[c] * d;
    }
}

// Exact top-p clusters from precomputed scores; higher score first, ties -> lower cluster id.
inline int64_t stage1_topk_from_scores(const FlashHeadIndex & idx, const float * sc, int64_t top_p,
                                       int32_t * out_ids, float * out_scores) {
    std::vector<int32_t> ids((size_t) idx.n_clusters);
    for (int64_t i = 0; i < idx.n_clusters; ++i) ids[(size_t) i] = (int32_t) i;
    auto better = [&](int32_t a, int32_t b) { return sc[a] > sc[b] || (sc[a] == sc[b] && a < b); };
    const int64_t p = std::min<int64_t>(top_p, idx.n_clusters);
    if (p < idx.n_clusters) std::nth_element(ids.begin(), ids.begin() + p, ids.end(), better);
    std::sort(ids.begin(), ids.begin() + p, better);
    for (int64_t i = 0; i < p; ++i) {
        out_ids[i] = ids[(size_t) i];
        if (out_scores) out_scores[i] = sc[ids[(size_t) i]];
    }
    return p;
}

inline int64_t stage1_topk(const FlashHeadIndex & idx, const float * hidden, int64_t top_p,
                           int32_t * out_ids, float * out_scores, bool simd = true) {
    std::vector<float> sc((size_t) idx.n_clusters);
    stage1_scores(idx, hidden, sc.data(), simd);
    return stage1_topk_from_scores(idx, sc.data(), top_p, out_ids, out_scores);
}

// Exact dots over gathered rows. Optional sparse outputs (each top_p*cluster_size long).
// Tie-break: higher logit, lower token id.
inline std::pair<int32_t, float> stage2_gather_argmax(const FlashHeadIndex & idx, const float * lm_head_f32,
                                                      const float * hidden, const int32_t * top_ids, int64_t top_p,
                                                      int32_t * out_tokens = nullptr, float * out_logits = nullptr,
                                                      bool simd = true) {
    int32_t best_t = -1;
    float best_l = 0.f;
    int64_t k = 0;
    for (int64_t i = 0; i < top_p; ++i) {
        const int32_t * toks = idx.cluster_index_i32 + (int64_t) top_ids[i] * idx.cluster_size;
        for (int64_t j = 0; j < idx.cluster_size; ++j, ++k) {
            const int32_t t = toks[j];
            const float * row = lm_head_f32 + (int64_t) t * idx.dim;
            const float l = simd ? dot_f32(row, hidden, idx.dim) : dot_f32_scalar(row, hidden, idx.dim);
            if (out_tokens) out_tokens[k] = t;
            if (out_logits) out_logits[k] = l;
            if (best_t < 0 || l > best_l || (l == best_l && t < best_t)) { best_t = t; best_l = l; }
        }
    }
    return {best_t, best_l};
}

} // namespace flashhead
