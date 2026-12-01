// Travelling CPU unit test for INK2-REL-BIAS-FA-MASK-V2-CHUNKED-FUSE (Stage-4 Wave 9):
// Verifies:
//   1. Planner matching on unchunked (n_tps <= 32) and chunked SET_ROWS (n_tps = 64, 512)
//      graphs for both streams = 1 and streams = 4, F16 and F32 masks, and view-wrapped masks.
//   2. Complete elision of repeat_4d, cont(distances), pad, mul_mat, sub, cont(permute), and
//      all N_chunks x {get_rows, cont(permute), cast(mask_chunk), add, set_rows} into a single
//      INK2_FUSE_REL_BIAS_FA_MASK anchor on the final SET_ROWS node (+ Pass 2 r_clip absorption).
//   3. Fail-closed rejection on incomplete chunk coverage or non-contiguous self_rows slices.
//   4. CPU reference parity of the head-shared vectorized v2 kernel formula (aligned uint2/half4
//      path + tail n_kv % 4 != 0 path, mask F16/F32, fuse_r_clip on/off, streams=1 & 4):
//      max_abs_err <= 1e-3 in FP16.

#include "ggml.h"
#include "inkling2-fuse-plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        ++g_pass;                                                            \
    } else {                                                                 \
        ++g_fail;                                                            \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    }                                                                        \
} while (0)

struct rb_graph_bundle {
    ggml_context * ctx       = nullptr;
    ggml_cgraph  * gf        = nullptr;
    ggml_tensor  * fa_mask   = nullptr;
    ggml_tensor  * repeat_4d = nullptr;
    ggml_tensor  * rel_pos   = nullptr;
    ggml_tensor  * pad_n     = nullptr;
    ggml_tensor  * mm_n      = nullptr;
    ggml_tensor  * sub_n     = nullptr;
    ggml_tensor  * table_p   = nullptr;
    std::vector<ggml_tensor *> chunk_grs;
    std::vector<ggml_tensor *> chunk_adds;
    std::vector<ggml_tensor *> chunk_srs;
};

static rb_graph_bundle build_rel_bias_graph(
        int64_t n_kv, int64_t n_tps, int64_t nh, int64_t streams,
        int64_t nr, int64_t extent, bool chunked, int64_t n_rows,
        ggml_type mask_type, bool wrap_mask_view, bool with_r_clip,
        bool drop_last_chunk = false, bool corrupt_self_rows_off = false) {
    rb_graph_bundle b;
    const int64_t T = n_tps * streams;
    const size_t n_chunks_est = chunked ? (size_t) ((n_tps + n_rows - 1) / n_rows) : 1;
    const size_t n_tensors = 128 + n_chunks_est * 24;
    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * n_tensors + ggml_graph_overhead_custom(n_tensors * 2, false),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    b.ctx = ggml_init(params);
    b.gf  = ggml_new_graph_custom(b.ctx, (int) (n_tensors * 2), false);

    ggml_tensor * rel_bias  = ggml_new_tensor_2d(b.ctx, GGML_TYPE_F32, nr, extent);
    ggml_tensor * r_in      = ggml_new_tensor_3d(b.ctx, GGML_TYPE_F32, nr, nh, T);
    ggml_tensor * sinks     = ggml_new_tensor_2d(b.ctx, GGML_TYPE_F32, nh, T);
    ggml_tensor * distances = ggml_new_tensor_2d(b.ctx, GGML_TYPE_I32, n_kv, T);
    ggml_tensor * mask_raw  = wrap_mask_view
        ? ggml_new_tensor_2d(b.ctx, mask_type, n_kv, T)
        : ggml_new_tensor_4d(b.ctx, mask_type, n_kv, n_tps, 1, streams);
    ggml_tensor * mask = wrap_mask_view
        ? ggml_reshape_4d(b.ctx, mask_raw, n_kv, n_tps, 1, streams)
        : mask_raw;

    ggml_tensor * r = r_in;
    if (with_r_clip) {
        ggml_tensor * r_scale = ggml_new_tensor_2d(b.ctx, GGML_TYPE_F32, nr, nh);
        ggml_tensor * r_tau   = ggml_new_tensor_3d(b.ctx, GGML_TYPE_F32, 1, 1, T);
        ggml_tensor * scaled  = ggml_mul(b.ctx, r_in, r_scale);
        ggml_tensor * sq      = ggml_sqr(b.ctx, scaled);
        ggml_tensor * sum_sq  = ggml_sum_rows(b.ctx, sq);
        ggml_tensor * l2      = ggml_sqrt(b.ctx, sum_sq);
        ggml_tensor * denom   = ggml_scale_bias(b.ctx, l2, 1.0f, 1e-6f);
        ggml_tensor * ratio   = ggml_div(b.ctx, ggml_fill(b.ctx, denom, 2.0f), denom);
        ggml_tensor * clamped = ggml_clamp(b.ctx, ratio, 0.0f, 1.0f);
        r = ggml_mul(b.ctx, scaled, clamped);
        r = ggml_mul(b.ctx, r, r_tau);
    }

    b.pad_n   = ggml_pad(b.ctx, rel_bias, 0, 1, 0, 0);
    b.mm_n    = ggml_mul_mat(b.ctx, b.pad_n, r);
    b.sub_n   = ggml_sub(b.ctx, b.mm_n, ggml_reshape_3d(b.ctx, sinks, 1, nh, T));
    b.table_p = ggml_cont(b.ctx, ggml_permute(b.ctx, b.sub_n, 1, 0, 2, 3));

    if (!chunked) {
        ggml_tensor * bias = ggml_get_rows(b.ctx, b.table_p, distances);
        bias = ggml_cont(b.ctx, ggml_permute(b.ctx, ggml_reshape_4d(b.ctx, bias, nh, n_kv, n_tps, streams), 2, 0, 1, 3));
        ggml_tensor * mask_f32 = mask->type == GGML_TYPE_F32 ? mask : ggml_cast(b.ctx, mask, GGML_TYPE_F32);
        b.fa_mask = ggml_cast(b.ctx, ggml_add(b.ctx, bias, mask_f32), GGML_TYPE_F16);
        ggml_build_forward_expand(b.gf, b.fa_mask);
    } else {
        ggml_tensor * self_rows = ggml_new_tensor_1d(b.ctx, GGML_TYPE_I32, T);
        ggml_set_input(self_rows);
        b.rel_pos = ggml_cont(b.ctx, distances);
        ggml_tensor * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(b.ctx, mask, GGML_TYPE_F16);
        b.repeat_4d = ggml_repeat_4d(b.ctx, mask_f16, n_kv, n_tps, nh, streams);
        ggml_tensor * fa_mask = b.repeat_4d;
        const int64_t n_bucket = b.table_p->ne[1];
        const int64_t limit = drop_last_chunk ? std::max<int64_t>(0, n_tps - n_rows) : n_tps;

        for (int64_t i0 = 0; i0 < limit; i0 += n_rows) {
            const int64_t n = std::min(n_rows, n_tps - i0);
            ggml_tensor * bias_chunk = ggml_view_4d(b.ctx, b.table_p, nh, n_bucket, n, streams,
                    b.table_p->nb[1], b.table_p->nb[2], n_tps * b.table_p->nb[2], i0 * b.table_p->nb[2]);
            ggml_tensor * pos_chunk  = ggml_view_3d(b.ctx, b.rel_pos, n_kv, n, streams,
                    b.rel_pos->nb[1], n_tps * b.rel_pos->nb[1], i0 * b.rel_pos->nb[1]);
            ggml_tensor * mask_chunk = ggml_view_4d(b.ctx, mask, n_kv, n, 1, streams,
                    mask->nb[1], mask->nb[2], mask->nb[3], i0 * mask->nb[1]);

            ggml_tensor * cur_gr = ggml_get_rows(b.ctx, bias_chunk, pos_chunk);
            ggml_tensor * cur_b  = ggml_cont(b.ctx, ggml_permute(b.ctx, cur_gr, 2, 0, 1, 3));
            cur_b = ggml_add(b.ctx, cur_b,
                    mask_chunk->type == GGML_TYPE_F32 ? mask_chunk : ggml_cast(b.ctx, mask_chunk, GGML_TYPE_F32));

            const int64_t sr_idx = (corrupt_self_rows_off && i0 > 0) ? (i0 - 1) : i0;
            fa_mask = ggml_set_rows(b.ctx, fa_mask, cur_b,
                    ggml_view_1d(b.ctx, self_rows, n, sr_idx * ggml_element_size(self_rows)));

            b.chunk_grs.push_back(cur_gr);
            b.chunk_adds.push_back(cur_b);
            b.chunk_srs.push_back(fa_mask);
            ggml_build_forward_expand(b.gf, fa_mask);
        }
        b.fa_mask = fa_mask;
    }

    return b;
}

static void test_planner_matching() {
    // 1. Unchunked (n_tps <= 32), streams=1 & streams=2, F16 & F32 masks
    for (int64_t streams : { 1, 2 }) {
        for (ggml_type mtype : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
            auto b = build_rel_bias_graph(256, 16, 24, streams, 16, 1024, false, 32, mtype, false, false);
            ggml_cuda_ink2_plan plan;
            ggml_ink2_fuse_plan_build(b.gf, plan, false);
            CHECK(plan.n_rel_bias == 1, "unchunked rel_bias matched");
            CHECK(plan.anchors.count(b.fa_mask) == 1, "unchunked anchor placed on fa_mask");
            CHECK(plan.skip.count(b.pad_n) == 1 && plan.skip.count(b.mm_n) == 1 &&
                  plan.skip.count(b.sub_n) == 1 && plan.skip.count(b.table_p) == 1,
                  "unchunked elides pad/mm/sub/table_p");
            ggml_free(b.ctx);
        }
    }

    // 2. Chunked (n_tps = 64 and n_tps = 512), streams = 1 and streams = 4, F16 and F32, + view-wrapped mask
    const struct cfg_t {
        int64_t n_kv, n_tps, streams;
        ggml_type mtype;
        bool wrap_view, with_r_clip;
    } cfgs[] = {
        { 1024,  64, 1, GGML_TYPE_F16, false, false },
        { 1024,  64, 4, GGML_TYPE_F16, false, false },
        { 1024,  64, 4, GGML_TYPE_F32, false, false },
        { 1024,  64, 1, GGML_TYPE_F16, true,  true  },
        { 2048, 512, 1, GGML_TYPE_F16, false, true  },
        { 2048, 512, 4, GGML_TYPE_F16, false, false },
    };
    for (const auto & c : cfgs) {
        auto b = build_rel_bias_graph(c.n_kv, c.n_tps, 24, c.streams, 16, 1024, true, 32,
                                      c.mtype, c.wrap_view, c.with_r_clip);
        ggml_cuda_ink2_plan plan;
        ggml_ink2_fuse_plan_build(b.gf, plan, false);
        CHECK(plan.n_rel_bias == 1, "chunked rel_bias matched as single anchor");
        CHECK(plan.anchors.count(b.fa_mask) == 1, "chunked anchor placed on final SET_ROWS");
        CHECK(plan.skip.count(b.repeat_4d) == 1, "chunked elides repeat_4d");
        CHECK(plan.skip.count(b.rel_pos) == 1, "chunked elides cont(distances)");
        CHECK(plan.skip.count(b.pad_n) == 1 && plan.skip.count(b.mm_n) == 1 &&
              plan.skip.count(b.sub_n) == 1 && plan.skip.count(b.table_p) == 1,
              "chunked elides pad/mm/sub/table_p");
        bool all_chunks_elided = true;
        for (size_t i = 0; i < b.chunk_grs.size(); ++i) {
            if (!plan.skip.count(b.chunk_grs[i]) || !plan.skip.count(b.chunk_adds[i])) {
                all_chunks_elided = false;
            }
            if (i + 1 < b.chunk_srs.size() && !plan.skip.count(b.chunk_srs[i])) {
                all_chunks_elided = false;
            }
        }
        CHECK(all_chunks_elided, "chunked elides all N_chunks get_rows/add/intermediate set_rows");
        if (c.with_r_clip) {
            CHECK(plan.n_rb_r_clip == 1, "chunked rel_bias absorbs r_clip via Pass 2");
        }
        ggml_free(b.ctx);
    }

    // 3. Fail-closed: incomplete [0, n_tps) coverage must NOT match
    {
        auto b = build_rel_bias_graph(256, 64, 24, 1, 16, 1024, true, 32, GGML_TYPE_F16, false, false,
                                      /*drop_last_chunk=*/true, false);
        ggml_cuda_ink2_plan plan;
        ggml_ink2_fuse_plan_build(b.gf, plan, false);
        CHECK(plan.n_rel_bias == 0, "incomplete chunk coverage rejected");
        ggml_free(b.ctx);
    }

    // 4. Fail-closed: non-contiguous self_rows slice offset must NOT match
    {
        auto b = build_rel_bias_graph(256, 64, 24, 1, 16, 1024, true, 32, GGML_TYPE_F16, false, false,
                                      false, /*corrupt_self_rows_off=*/true);
        ggml_cuda_ink2_plan plan;
        ggml_ink2_fuse_plan_build(b.gf, plan, false);
        CHECK(plan.n_rel_bias == 0, "non-contiguous self_rows offset rejected");
        ggml_free(b.ctx);
    }
}

// Host CPU emulator of k_ink2_rel_bias_fa_mask_v2 (exact head-shared vectorized 4-KV loop)
static void emulate_rel_bias_v2(
        const float * rel_bias, const float * r_in, const float * r_scale, const float * r_tau,
        const float * sinks, const int32_t * distances,
        const ggml_fp16_t * mask_f16, const float * mask_f32,
        ggml_fp16_t * fa_mask,
        int nr, int extent, int n_kv, int n_tps, int nh, int streams,
        int64_t mask_s1, int64_t mask_s3, int mask_ne3,
        bool fuse_r_clip, float r_eps, float r_thr, float r_cmin, float r_cmax) {
    const int T = n_tps * streams;
    std::vector<float> s_r((size_t) nh * nr);
    std::vector<float> s_sinks((size_t) nh);

    for (int t = 0; t < T; ++t) {
        if (fuse_r_clip) {
            const float tau_t = r_tau ? r_tau[t] : 1.0f;
            for (int h = 0; h < nh; ++h) {
                float sq = 0.0f;
                for (int k = 0; k < nr; ++k) {
                    float v = r_in[((int64_t) t * nh + h) * nr + k];
                    if (r_scale) v *= r_scale[(int64_t) h * nr + k];
                    s_r[h * nr + k] = v;
                    sq = std::fma(v, v, sq);
                }
                const float fac = std::fmin(std::fmax(r_thr / (std::sqrt(sq) + r_eps), r_cmin), r_cmax) * tau_t;
                for (int k = 0; k < nr; ++k) {
                    s_r[h * nr + k] *= fac;
                }
            }
        } else {
            std::memcpy(s_r.data(), r_in + (int64_t) t * nh * nr, (size_t) nh * nr * sizeof(float));
        }
        for (int h = 0; h < nh; ++h) {
            s_sinks[h] = sinks[(int64_t) t * nh + h];
        }

        const int t_ps   = t % n_tps;
        const int s      = t / n_tps;
        const int ms_idx = (mask_ne3 > 1) ? s : 0;

        for (int kv0 = 0; kv0 < n_kv; kv0 += 4) {
            int d[4]   = { -1, -1, -1, -1 };
            float m[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int j = 0; j < 4 && kv0 + j < n_kv; ++j) {
                d[j] = distances[(int64_t) t * n_kv + kv0 + j];
                const int64_t m_off = (int64_t) ms_idx * mask_s3 + (int64_t) t_ps * mask_s1 + kv0 + j;
                m[j] = mask_f16 ? ggml_fp16_to_fp32(mask_f16[m_off]) : mask_f32[m_off];
            }
            for (int h = 0; h < nh; ++h) {
                const float * r_h = s_r.data() + h * nr;
                const float sink  = s_sinks[h];
                for (int j = 0; j < 4 && kv0 + j < n_kv; ++j) {
                    float dot = 0.0f;
                    if (d[j] >= 0 && d[j] < extent) {
                        const float * brow = rel_bias + (int64_t) d[j] * nr;
                        for (int k = 0; k < nr; ++k) {
                            dot = std::fma(brow[k], r_h[k], dot);
                        }
                    }
                    const int64_t out_off = (((int64_t) s * nh + h) * n_tps + t_ps) * n_kv + kv0 + j;
                    fa_mask[out_off] = ggml_fp32_to_fp16((dot - sink) + m[j]);
                }
            }
        }
    }
}

static void test_v2_cpu_reference_parity() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_f(-0.5f, 0.5f);
    std::uniform_int_distribution<int32_t> dist_d(-1, 64);

    const int nh = 24, nr = 16, extent = 64;
    const struct shape_t {
        int n_kv, n_tps, streams;
        bool mask_f16, fuse_r_clip;
    } shapes[] = {
        { 128, 8, 1, true,  false }, // aligned n_kv % 4 == 0, F16 mask
        { 131, 6, 4, true,  true  }, // tail n_kv % 4 == 3, streams=4, r_clip
        {  65, 4, 2, false, true  }, // tail n_kv % 4 == 1, F32 mask, r_clip
    };

    for (const auto & sh : shapes) {
        const int T = sh.n_tps * sh.streams;
        std::vector<float> rel_bias((size_t) extent * nr);
        std::vector<float> r_in((size_t) T * nh * nr);
        std::vector<float> r_scale((size_t) nh * nr);
        std::vector<float> r_tau((size_t) T);
        std::vector<float> sinks((size_t) T * nh);
        std::vector<int32_t> distances((size_t) T * sh.n_kv);
        std::vector<float> mask_f32((size_t) sh.streams * sh.n_tps * sh.n_kv);
        std::vector<ggml_fp16_t> mask_f16((size_t) sh.streams * sh.n_tps * sh.n_kv);

        for (float & v : rel_bias) v = dist_f(rng);
        for (float & v : r_in)     v = dist_f(rng);
        for (float & v : r_scale)  v = 0.5f + std::fabs(dist_f(rng));
        for (float & v : r_tau)    v = 0.8f + 0.4f * std::fabs(dist_f(rng));
        for (float & v : sinks)    v = dist_f(rng);
        for (int32_t & d : distances) d = dist_d(rng);
        for (size_t i = 0; i < mask_f32.size(); ++i) {
            mask_f32[i] = (i % 17 == 0) ? -1000.0f : 0.0f;
            mask_f16[i] = ggml_fp32_to_fp16(mask_f32[i]);
        }

        const size_t out_n = (size_t) sh.streams * nh * sh.n_tps * sh.n_kv;
        std::vector<ggml_fp16_t> out_v2(out_n);
        emulate_rel_bias_v2(
            rel_bias.data(), r_in.data(),
            sh.fuse_r_clip ? r_scale.data() : nullptr,
            sh.fuse_r_clip ? r_tau.data() : nullptr,
            sinks.data(), distances.data(),
            sh.mask_f16 ? mask_f16.data() : nullptr,
            sh.mask_f16 ? nullptr : mask_f32.data(),
            out_v2.data(),
            nr, extent, sh.n_kv, sh.n_tps, nh, sh.streams,
            sh.n_kv, (int64_t) sh.n_tps * sh.n_kv, sh.streams,
            sh.fuse_r_clip, 1e-6f, 2.0f, 0.0f, 1.0f);

        // Scalar unfused reference (exact FP64 accumulation -> FP16)
        float max_abs_err = 0.0f;
        for (int s = 0; s < sh.streams; ++s) {
            for (int t_ps = 0; t_ps < sh.n_tps; ++t_ps) {
                const int t = s * sh.n_tps + t_ps;
                for (int h = 0; h < nh; ++h) {
                    std::vector<double> r_eff(nr);
                    double sq = 0.0;
                    for (int k = 0; k < nr; ++k) {
                        double v = r_in[((int64_t) t * nh + h) * nr + k];
                        if (sh.fuse_r_clip) {
                            v *= r_scale[(int64_t) h * nr + k];
                            sq += v * v;
                        }
                        r_eff[k] = v;
                    }
                    if (sh.fuse_r_clip) {
                        const double fac = std::min(std::max(2.0 / (std::sqrt(sq) + 1e-6), 0.0), 1.0) * r_tau[t];
                        for (int k = 0; k < nr; ++k) r_eff[k] *= fac;
                    }
                    const double sink = sinks[(int64_t) t * nh + h];
                    for (int kv = 0; kv < sh.n_kv; ++kv) {
                        const int d = distances[(int64_t) t * sh.n_kv + kv];
                        double dot = 0.0;
                        if (d >= 0 && d < extent) {
                            for (int k = 0; k < nr; ++k) {
                                dot += (double) rel_bias[(int64_t) d * nr + k] * r_eff[k];
                            }
                        }
                        const int64_t m_off = ((int64_t) s * sh.n_tps + t_ps) * sh.n_kv + kv;
                        const double m_val = sh.mask_f16 ? (double) ggml_fp16_to_fp32(mask_f16[m_off]) : (double) mask_f32[m_off];
                        const float ref_f16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16((float) ((dot - sink) + m_val)));
                        const int64_t out_off = (((int64_t) s * nh + h) * sh.n_tps + t_ps) * sh.n_kv + kv;
                        const float got_f16 = ggml_fp16_to_fp32(out_v2[out_off]);
                        max_abs_err = std::max(max_abs_err, std::fabs(got_f16 - ref_f16));
                    }
                }
            }
        }
        CHECK(max_abs_err <= 1e-3f, "v2 head-shared vectorized parity max_abs_err <= 1e-3 in FP16");
    }
}

int main() {
    test_planner_matching();
    test_v2_cpu_reference_parity();
    std::printf("test-ink2-rel-bias-v2: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
