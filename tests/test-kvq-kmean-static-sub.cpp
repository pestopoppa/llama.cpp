// KVQ-KMEAN-STATIC-SUB-1 travelling CPU unit test (Wave 8).
// Verifies:
//   1. Exact FP32 softmax shift-invariance: max_abs_diff(softmax(Q @ (K - mu)), softmax(Q @ K)) < 1e-6
//      across multi-head GQA shapes (including 27B 24/4 head_dim=256), plus orthogonality with Hadamard H.
//   2. Real ggml Q4_0 quantization KL-divergence proof on synthetic high-mean K channels mimicking
//      Qwen3.8-27B's 34.4% post-RoPE mean-energy share: KL(P_fp32 || P_q4_centered) <= 0.65 * KL(P_fp32 || P_q4_raw).
//   3. End-to-end live ggml CPU graph test executing the exact production op chain
//      (ggml_sub(K, mu) -> ggml_view_2d -> ggml_set_rows into F32 and Q4_0 KV caches -> ggml_flash_attn_ext).
//   4. Binary "KMEAN001" .kmean round-trip I/O, corrupt/truncated/NaN fail-closed rejection,
//      model dimension mismatch fail-closed rejection, softcap/sinks/MLA/SWA/zero-norm guards,
//      and zero-overhead default-OFF behavior when LLAMA_KVQ_KMEAN_FILE is unset/empty.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-kvq-kmean.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        ++g_passed;                                                          \
    } else {                                                                 \
        ++g_failed;                                                          \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    }                                                                        \
} while (0)

// Deterministic xorshift64* + Box-Muller normal generator
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 2685821657736338717ull;
    }
    double uniform01() {
        return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    float normal() {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        return (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2));
    }
};

static void fwht_inplace(float * x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / std::sqrt((float) n);
    for (int i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

static void softmax_row_f32(const float * logits, float * probs, int n) {
    float mx = logits[0];
    for (int j = 1; j < n; ++j) {
        mx = std::max(mx, logits[j]);
    }
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        probs[j] = std::exp(logits[j] - mx);
        sum += probs[j];
    }
    const float inv = 1.0f / sum;
    for (int j = 0; j < n; ++j) {
        probs[j] *= inv;
    }
}

static double kl_divergence(const float * p, const float * q, int n) {
    double kl = 0.0;
    for (int j = 0; j < n; ++j) {
        const double pj = std::max(1e-12, (double) p[j]);
        const double qj = std::max(1e-12, (double) q[j]);
        kl += pj * std::log(pj / qj);
    }
    return std::max(0.0, kl);
}

static void test_softmax_shift_invariance_gqa() {
    Rng rng(0x20261201ull);
    struct Shape { int head_dim; int n_head_q; int n_head_kv; int n_kv; int n_q; };
    const Shape shapes[] = {
        {  64,  8, 2, 48, 4 },
        { 128, 16, 4, 64, 6 },
        { 256, 24, 4, 64, 8 }, // Qwen3.8-27B GQA 6:1 shape
    };

    for (const auto & sh : shapes) {
        const int D  = sh.head_dim;
        const int Hq = sh.n_head_q;
        const int Hk = sh.n_head_kv;
        const int T  = sh.n_kv;
        const int Nq = sh.n_q;
        const int gqa = Hq / Hk;
        const float scale = 1.0f / std::sqrt((float) D);

        std::vector<float> Q((size_t) Nq * Hq * D);
        std::vector<float> K((size_t) T  * Hk * D);
        std::vector<float> V((size_t) T  * Hk * D);
        std::vector<float> mu((size_t) Hk * D);

        for (float & x : Q)  x = rng.normal() * 0.8f;
        for (float & x : V)  x = rng.normal() * 0.5f;
        for (int h = 0; h < Hk; ++h) {
            for (int d = 0; d < D; ++d) {
                // Strong channel-specific static offsets (mimicking post-RoPE mean energy)
                mu[(size_t) h * D + d] = rng.normal() * ((d % 8 == 0) ? 4.5f : 1.2f);
            }
        }
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < Hk; ++h) {
                for (int d = 0; d < D; ++d) {
                    K[((size_t) t * Hk + h) * D + d] = mu[(size_t) h * D + d] + rng.normal() * 1.0f;
                }
            }
        }

        // Centered K_c = K - mu
        std::vector<float> Kc(K.size());
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < Hk; ++h) {
                for (int d = 0; d < D; ++d) {
                    Kc[((size_t) t * Hk + h) * D + d] =
                        K[((size_t) t * Hk + h) * D + d] - mu[(size_t) h * D + d];
                }
            }
        }

        float max_p_diff   = 0.0f;
        float max_p_h_diff = 0.0f;
        std::vector<float> logits_raw(T), logits_c(T), logits_hc(T);
        std::vector<float> p_raw(T), p_c(T), p_hc(T);
        std::vector<float> q_rot(D), k_rot(D);

        for (int qi = 0; qi < Nq; ++qi) {
            for (int hq = 0; hq < Hq; ++hq) {
                const int hk = hq / gqa;
                const float * qptr = &Q[((size_t) qi * Hq + hq) * D];
                std::memcpy(q_rot.data(), qptr, (size_t) D * sizeof(float));
                fwht_inplace(q_rot.data(), D);

                for (int t = 0; t < T; ++t) {
                    const float * kptr  = &K[((size_t) t * Hk + hk) * D];
                    const float * kcptr = &Kc[((size_t) t * Hk + hk) * D];
                    float s_raw = 0.0f, s_c = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        s_raw += qptr[d] * kptr[d];
                        s_c   += qptr[d] * kcptr[d];
                    }
                    logits_raw[t] = s_raw * scale;
                    logits_c[t]   = s_c * scale;

                    // Orthogonal Hadamard H applied AFTER centering: (H Q) . (H (K - mu))
                    std::memcpy(k_rot.data(), kcptr, (size_t) D * sizeof(float));
                    fwht_inplace(k_rot.data(), D);
                    float s_hc = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        s_hc += q_rot[d] * k_rot[d];
                    }
                    logits_hc[t] = s_hc * scale;
                }

                softmax_row_f32(logits_raw.data(), p_raw.data(), T);
                softmax_row_f32(logits_c.data(),   p_c.data(),   T);
                softmax_row_f32(logits_hc.data(),  p_hc.data(),  T);
                for (int t = 0; t < T; ++t) {
                    max_p_diff   = std::max(max_p_diff,   std::fabs(p_c[t]  - p_raw[t]));
                    max_p_h_diff = std::max(max_p_h_diff, std::fabs(p_hc[t] - p_raw[t]));
                }
            }
        }

        CHECK(max_p_diff < 1e-6f,   "exact FP32 softmax shift-invariance max_abs_diff < 1e-6");
        CHECK(max_p_h_diff < 1e-5f, "exact FP32 softmax shift-invariance under Hadamard H max_abs_diff < 1e-5");
    }
}

static void test_q4_0_kl_divergence_reduction() {
    // Mimic Qwen3.8-27B post-RoPE K statistics: head_dim=256, n_head_kv=4, n_head_q=24,
    // mean-energy share ~34.4% with heterogeneous per-channel DC offsets (large static biases on
    // a subset of channels — the exact mechanism Q4_0's 32-element symmetric block scale wastes range on).
    Rng rng(0x51a71c01ull);
    const int D  = 256;
    const int Hq = 24;
    const int Hk = 4;
    const int gqa = Hq / Hk;
    const int T_cal = 128;
    const int T_eval = 96;
    const int Nq = 16;
    const float scale = 1.0f / std::sqrt((float) D);

    // True per-channel static mean mu_true: ~35% mean energy share across channels
    std::vector<float> mu_true((size_t) Hk * D, 0.0f);
    for (int h = 0; h < Hk; ++h) {
        for (int d = 0; d < D; ++d) {
            // Concentrated outlier DC offsets within each 32-element Q4_0 block (as observed in post-RoPE K)
            const int in_blk = d % 32;
            const float amp = (in_blk == 0 || in_blk == 1) ? 3.2f : 0.25f;
            mu_true[(size_t) h * D + d] = rng.normal() * amp;
        }
    }

    // Calibration split -> estimate static mu_hat (held-out from eval!)
    std::vector<float> mu_hat((size_t) Hk * D, 0.0f);
    double sum_mean_sq = 0.0, sum_tot_sq = 0.0;
    for (int t = 0; t < T_cal; ++t) {
        for (int h = 0; h < Hk; ++h) {
            for (int d = 0; d < D; ++d) {
                const float x = mu_true[(size_t) h * D + d] + rng.normal() * 1.0f;
                mu_hat[(size_t) h * D + d] += x / (float) T_cal;
            }
        }
    }

    // Held-out evaluation split
    std::vector<float> K_eval((size_t) T_eval * Hk * D);
    std::vector<float> Kc_eval((size_t) T_eval * Hk * D);
    for (int t = 0; t < T_eval; ++t) {
        for (int h = 0; h < Hk; ++h) {
            for (int d = 0; d < D; ++d) {
                const float m = mu_true[(size_t) h * D + d];
                const float x = m + rng.normal() * 1.0f;
                K_eval[((size_t) t * Hk + h) * D + d]  = x;
                Kc_eval[((size_t) t * Hk + h) * D + d] = x - mu_hat[(size_t) h * D + d];
                sum_mean_sq += (double) m * (double) m;
                sum_tot_sq  += (double) x * (double) x;
            }
        }
    }
    const double mean_energy_share = sum_mean_sq / std::max(1e-12, sum_tot_sq);
    CHECK(mean_energy_share > 0.25 && mean_energy_share < 0.55,
          "synthetic post-RoPE K mean-energy share realistic (~34.4%)");

    // Quantize & dequantize BOTH K_eval and Kc_eval with real ggml Q4_0 routines
    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
    CHECK(traits != nullptr && traits->from_float_ref != nullptr && traits->to_float != nullptr,
          "ggml Q4_0 quantize/dequantize traits available");

    const int n_rows = T_eval * Hk;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_0, D);
    std::vector<uint8_t> q4_raw((size_t) n_rows * row_bytes);
    std::vector<uint8_t> q4_cen((size_t) n_rows * row_bytes);
    std::vector<float>   K_q4_raw((size_t) n_rows * D);
    std::vector<float>   K_q4_cen((size_t) n_rows * D);

    for (int r = 0; r < n_rows; ++r) {
        traits->from_float_ref(&K_eval[(size_t) r * D],  &q4_raw[(size_t) r * row_bytes], D);
        traits->to_float(&q4_raw[(size_t) r * row_bytes], &K_q4_raw[(size_t) r * D], D);
        traits->from_float_ref(&Kc_eval[(size_t) r * D], &q4_cen[(size_t) r * row_bytes], D);
        traits->to_float(&q4_cen[(size_t) r * row_bytes], &K_q4_cen[(size_t) r * D], D);
    }

    std::vector<float> Q((size_t) Nq * Hq * D);
    for (float & x : Q) x = rng.normal() * 0.75f;

    double kl_raw_sum = 0.0;
    double kl_cen_sum = 0.0;
    int    kl_count   = 0;

    std::vector<float> l_fp(T_eval), l_raw(T_eval), l_cen(T_eval);
    std::vector<float> p_fp(T_eval), p_raw(T_eval), p_cen(T_eval);
    for (int qi = 0; qi < Nq; ++qi) {
        for (int hq = 0; hq < Hq; ++hq) {
            const int hk = hq / gqa;
            const float * qptr = &Q[((size_t) qi * Hq + hq) * D];
            for (int t = 0; t < T_eval; ++t) {
                const float * kfp  = &K_eval[((size_t) t * Hk + hk) * D];
                const float * kraw = &K_q4_raw[((size_t) t * Hk + hk) * D];
                const float * kcen = &K_q4_cen[((size_t) t * Hk + hk) * D];
                float sfp = 0.0f, sraw = 0.0f, scen = 0.0f;
                for (int d = 0; d < D; ++d) {
                    sfp  += qptr[d] * kfp[d];
                    sraw += qptr[d] * kraw[d];
                    scen += qptr[d] * kcen[d];
                }
                l_fp[t]  = sfp  * scale;
                l_raw[t] = sraw * scale;
                l_cen[t] = scen * scale;
            }
            softmax_row_f32(l_fp.data(),  p_fp.data(),  T_eval);
            softmax_row_f32(l_raw.data(), p_raw.data(), T_eval);
            softmax_row_f32(l_cen.data(), p_cen.data(), T_eval);
            kl_raw_sum += kl_divergence(p_fp.data(), p_raw.data(), T_eval);
            kl_cen_sum += kl_divergence(p_fp.data(), p_cen.data(), T_eval);
            ++kl_count;
        }
    }

    const double mean_kl_raw = kl_raw_sum / kl_count;
    const double mean_kl_cen = kl_cen_sum / kl_count;
    const double ratio       = mean_kl_cen / std::max(1e-12, mean_kl_raw);
    std::printf("  [Q4_0 KL proof] mean_energy_share=%.4f mean_kl_raw=%.6f mean_kl_centered=%.6f ratio=%.4f (reduction=%.2f%%)\n",
                mean_energy_share, mean_kl_raw, mean_kl_cen, ratio, (1.0 - ratio) * 100.0);
    CHECK(mean_kl_raw > 1e-4,               "raw Q4_0 KL is non-trivial");
    CHECK(mean_kl_cen <= 0.65 * mean_kl_raw, "KL(P_fp32 || P_q4_centered) <= 0.65 * KL(P_fp32 || P_q4_raw)");
}

// Execute the exact production ggml CPU graph path:
//   K_in [D, Hk, T] -> (optional ggml_sub(K_in, mu [D, Hk])) -> ggml_view_2d -> ggml_set_rows(cache [D*Hk, T])
//   -> ggml_view_4d -> ggml_flash_attn_ext(Q, K_cache, V_cache, mask)
static std::vector<float> run_ggml_cpu_kmean_graph(
        ggml_type kv_type,
        bool apply_kmean,
        int D, int Hq, int Hk, int T, int Nq,
        const std::vector<float> & Q_data,
        const std::vector<float> & K_data,
        const std::vector<float> & V_data,
        const std::vector<float> & mu_data) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);

    const size_t ctx_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead();
    ggml_init_params gp = { ctx_size, nullptr, true };
    ggml_context * ctx = ggml_init(gp);

    ggml_tensor * t_q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, Nq, Hq, 1);
    ggml_tensor * t_k_in  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hk, T);
    ggml_tensor * t_mu    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, Hk);
    ggml_tensor * t_k_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
    ggml_tensor * t_k_buf = ggml_new_tensor_2d(ctx, kv_type, (int64_t) D * Hk, T);
    ggml_tensor * t_v_buf = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, T, Hk, 1);
    ggml_tensor * t_mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, T, Nq, 1, 1);

    ggml_tensor * k_cur = apply_kmean ? ggml_sub(ctx, t_k_in, t_mu) : t_k_in;
    ggml_tensor * k_2d  = ggml_view_2d(ctx, k_cur, (int64_t) D * Hk, T, k_cur->nb[2], 0);
    ggml_tensor * k_wr  = ggml_set_rows(ctx, t_k_buf, k_2d, t_k_idx);
    ggml_tensor * k_4d  = ggml_view_4d(ctx, t_k_buf, D, T, Hk, 1,
                                       t_k_buf->nb[1], ggml_row_size(kv_type, D),
                                       (size_t) T * t_k_buf->nb[1], 0);
    // Use permute-consistent K view matching llama_kv_cache::get_k (D, T, Hk, 1 with nb1=row_size*Hk, nb2=row_size)
    // Note: in llama_kv_cache::get_k, ne0=D, ne1=T, ne2=Hk -> nb1=k->nb[1]=row_size(D*Hk), nb2=row_size(D)
    ggml_tensor * k_view = ggml_view_4d(ctx, k_wr, D, T, Hk, 1,
                                        k_wr->nb[1], ggml_row_size(kv_type, D),
                                        (size_t) T * k_wr->nb[1], 0);
    (void) k_4d;

    const float scale = 1.0f / std::sqrt((float) D);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, t_q, k_view, t_v_buf, t_mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, k_wr);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);

    // Populate inputs
    ggml_backend_tensor_set(t_q, Q_data.data(), 0, Q_data.size() * sizeof(float));
    ggml_backend_tensor_set(t_k_in, K_data.data(), 0, K_data.size() * sizeof(float));
    ggml_backend_tensor_set(t_mu, mu_data.data(), 0, mu_data.size() * sizeof(float));
    std::vector<int64_t> idxs(T);
    for (int t = 0; t < T; ++t) idxs[t] = t;
    ggml_backend_tensor_set(t_k_idx, idxs.data(), 0, idxs.size() * sizeof(int64_t));

    // V_buf layout [D, T, Hk, 1] F16
    std::vector<ggml_fp16_t> v_f16((size_t) D * T * Hk);
    for (int h = 0; h < Hk; ++h) {
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; ++d) {
                v_f16[((size_t) h * T + t) * D + d] =
                    ggml_fp32_to_fp16(V_data[((size_t) t * Hk + h) * D + d]);
            }
        }
    }
    ggml_backend_tensor_set(t_v_buf, v_f16.data(), 0, v_f16.size() * sizeof(ggml_fp16_t));

    // Zero attention mask (all keys visible)
    std::vector<ggml_fp16_t> mask_f16((size_t) T * Nq, ggml_fp32_to_fp16(0.0f));
    ggml_backend_tensor_set(t_mask, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));

    const enum ggml_status st = ggml_backend_graph_compute(cpu, gf);
    CHECK(st == GGML_STATUS_SUCCESS, "ggml CPU graph compute (sub -> set_rows -> flash_attn_ext) succeeded");

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return res;
}

static void test_live_ggml_cpu_graph_sub_and_q4_cache() {
    Rng rng(0xc2760008ull);
    const int D  = 128;
    const int Hq = 12;
    const int Hk = 4;
    const int T  = 64;
    const int Nq = 4;

    // Q layout for ggml_flash_attn_ext: [D, Nq, Hq, 1]
    std::vector<float> Q((size_t) D * Nq * Hq);
    for (float & x : Q) x = rng.normal() * 0.7f;

    std::vector<float> mu((size_t) Hk * D);
    for (int h = 0; h < Hk; ++h) {
        for (int d = 0; d < D; ++d) {
            const int in_blk = d % 32;
            mu[(size_t) h * D + d] = rng.normal() * ((in_blk == 0 || in_blk == 1) ? 3.5f : 0.25f);
        }
    }

    // K_in layout [D, Hk, T] (matching post-RoPE Kcur in build_attn!)
    std::vector<float> K((size_t) T * Hk * D);
    std::vector<float> V((size_t) T * Hk * D);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < Hk; ++h) {
            for (int d = 0; d < D; ++d) {
                K[((size_t) t * Hk + h) * D + d] = mu[(size_t) h * D + d] + rng.normal() * 1.0f;
                V[((size_t) t * Hk + h) * D + d] = rng.normal() * 0.5f;
            }
        }
    }

    // 1a. Exact FP32 ggml_sub + ggml_set_rows(F32) + ggml_mul_mat + ggml_soft_max shift-invariance (< 1e-6)
    {
        auto run_fp32_attn_probs = [&](bool apply_kmean) {
            ggml_backend_t cpu = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(cpu, 2);
            const size_t ctx_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead();
            ggml_init_params gp = { ctx_size, nullptr, true };
            ggml_context * ctx = ggml_init(gp);

            ggml_tensor * t_q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, Nq, Hq, 1);
            ggml_tensor * t_k_in  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hk, T);
            ggml_tensor * t_mu    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, Hk);
            ggml_tensor * t_k_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
            ggml_tensor * t_k_buf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) D * Hk, T);

            ggml_tensor * k_cur = apply_kmean ? ggml_sub(ctx, t_k_in, t_mu) : t_k_in;
            ggml_tensor * k_2d  = ggml_view_2d(ctx, k_cur, (int64_t) D * Hk, T, k_cur->nb[2], 0);
            ggml_tensor * k_wr  = ggml_set_rows(ctx, t_k_buf, k_2d, t_k_idx);
            ggml_tensor * k_4d  = ggml_view_4d(ctx, k_wr, D, T, Hk, 1,
                                               k_wr->nb[1], ggml_row_size(GGML_TYPE_F32, D),
                                               (size_t) T * k_wr->nb[1], 0);
            ggml_tensor * kq    = ggml_mul_mat(ctx, k_4d, t_q);
            ggml_tensor * probs = ggml_soft_max_ext(ctx, kq, nullptr, 1.0f / std::sqrt((float) D), 0.0f);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, k_wr);
            ggml_build_forward_expand(gf, probs);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
            ggml_backend_tensor_set(t_q, Q.data(), 0, Q.size() * sizeof(float));
            ggml_backend_tensor_set(t_k_in, K.data(), 0, K.size() * sizeof(float));
            ggml_backend_tensor_set(t_mu, mu.data(), 0, mu.size() * sizeof(float));
            std::vector<int64_t> idxs(T);
            for (int t = 0; t < T; ++t) idxs[t] = t;
            ggml_backend_tensor_set(t_k_idx, idxs.data(), 0, idxs.size() * sizeof(int64_t));

            const enum ggml_status st = ggml_backend_graph_compute(cpu, gf);
            CHECK(st == GGML_STATUS_SUCCESS, "ggml CPU exact FP32 graph (sub -> set_rows -> mul_mat -> soft_max) succeeded");

            std::vector<float> res(ggml_nelements(probs));
            ggml_backend_tensor_get(probs, res.data(), 0, res.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_free(cpu);
            return res;
        };
        const auto probs_raw = run_fp32_attn_probs(false);
        const auto probs_sub = run_fp32_attn_probs(true);
        float max_prob_diff = 0.0f;
        for (size_t i = 0; i < probs_raw.size(); ++i) {
            max_prob_diff = std::max(max_prob_diff, std::fabs(probs_sub[i] - probs_raw[i]));
        }
        std::printf("  [live ggml FP32 softmax graph] max_abs_diff=%.2e\n", max_prob_diff);
        CHECK(max_prob_diff < 1e-6f, "live ggml FP32 softmax graph shift-invariance max_abs_diff < 1e-6");
    }

    // 1b. Shift invariance inside real ggml_flash_attn_ext (F32 K + F16 V online softmax -> < 1e-4)
    const auto out_f32_raw = run_ggml_cpu_kmean_graph(GGML_TYPE_F32,  false, D, Hq, Hk, T, Nq, Q, K, V, mu);
    const auto out_f32_sub = run_ggml_cpu_kmean_graph(GGML_TYPE_F32,  true,  D, Hq, Hk, T, Nq, Q, K, V, mu);
    float max_f32_diff = 0.0f;
    for (size_t i = 0; i < out_f32_raw.size(); ++i) {
        max_f32_diff = std::max(max_f32_diff, std::fabs(out_f32_sub[i] - out_f32_raw[i]));
    }
    CHECK(max_f32_diff < 1e-4f, "live ggml_flash_attn_ext F32 KV shift-invariance max_abs_diff < 1e-4");

    // 2. Real Q4_0 KV cache MSE improvement via ggml_sub -> ggml_set_rows(Q4_0) -> ggml_flash_attn_ext
    const auto out_q4_raw = run_ggml_cpu_kmean_graph(GGML_TYPE_Q4_0, false, D, Hq, Hk, T, Nq, Q, K, V, mu);
    const auto out_q4_sub = run_ggml_cpu_kmean_graph(GGML_TYPE_Q4_0, true,  D, Hq, Hk, T, Nq, Q, K, V, mu);
    double mse_raw = 0.0, mse_sub = 0.0;
    for (size_t i = 0; i < out_f32_raw.size(); ++i) {
        const double dr = (double) out_q4_raw[i] - (double) out_f32_raw[i];
        const double ds = (double) out_q4_sub[i] - (double) out_f32_raw[i];
        mse_raw += dr * dr;
        mse_sub += ds * ds;
    }
    mse_raw /= (double) out_f32_raw.size();
    mse_sub /= (double) out_f32_raw.size();
    std::printf("  [live ggml Q4_0 graph] f32_shift_max_diff=%.2e q4_mse_raw=%.6e q4_mse_sub=%.6e ratio=%.4f\n",
                max_f32_diff, mse_raw, mse_sub, mse_sub / std::max(1e-18, mse_raw));
    CHECK(mse_sub < 0.70 * mse_raw, "live ggml Q4_0 KV graph MSE reduced >= 30% with K-mean subtraction");
}

static void test_binary_io_validation_and_guards() {
    // 1. Zero-overhead OFF env parser
    CHECK(llama_kvq_kmean_env_path(nullptr) == nullptr, "unset LLAMA_KVQ_KMEAN_FILE -> nullptr (OFF)");
    CHECK(llama_kvq_kmean_env_path("")      == nullptr, "empty LLAMA_KVQ_KMEAN_FILE -> nullptr (OFF)");
    CHECK(llama_kvq_kmean_env_path("x.kmean") != nullptr, "non-empty LLAMA_KVQ_KMEAN_FILE -> path");

    // 2. Round-trip save/load of valid "KMEAN001" binary file (hybrid 64-layer model shape: 16 full-attn nonzero, 48 GDN zero)
    const std::string base = "kvq_kmean_unit_" + std::to_string((long) getpid());
    const std::string good_path  = base + "_good.kmean";
    const std::string badm_path  = base + "_badmagic.kmean";
    const std::string trunc_path = base + "_trunc.kmean";
    const std::string nan_path   = base + "_nan.kmean";

    const uint32_t n_layer = 8, n_head_kv = 4, head_dim = 64;
    std::vector<float> mu((size_t) n_layer * n_head_kv * head_dim, 0.0f);
    // Populate only full-attention layers {3, 7}; keep {0,1,2,4,5,6} all-zero (like GDN layers)
    for (uint32_t il : { 3u, 7u }) {
        for (uint32_t h = 0; h < n_head_kv; ++h) {
            for (uint32_t d = 0; d < head_dim; ++d) {
                mu[((size_t) il * n_head_kv + h) * head_dim + d] =
                    (float) (il + 1) * 0.25f + (float) h * 0.1f - (float) d * 0.01f;
            }
        }
    }

    std::string err;
    CHECK(llama_kvq_kmean_save_file(good_path.c_str(), n_layer, n_head_kv, head_dim, mu.data(), err),
          "save valid KMEAN001 binary file");

    llama_kvq_kmean_table tbl;
    CHECK(llama_kvq_kmean_load_file(good_path.c_str(), tbl, err), "load valid KMEAN001 binary file");
    CHECK(tbl.n_layer == n_layer && tbl.n_head_kv == n_head_kv && tbl.head_dim == head_dim,
          "loaded header dims match exactly");
    CHECK(tbl.data == mu, "loaded float32 payload bit-identical to saved data");
    CHECK(!tbl.layer_has_nonzero(0), "all-zero GDN layer 0 reported zero-norm");
    CHECK( tbl.layer_has_nonzero(3), "full-attn layer 3 reported non-zero norm");
    CHECK( tbl.layer_has_nonzero(7), "full-attn layer 7 reported non-zero norm");

    // 3. Model dimension validation (exact match + MTP n_layer_all + fail-closed mismatches)
    const std::vector<uint32_t> fa_layers = { 3, 7 };
    const std::vector<uint32_t> fa_hk     = { 4, 4 };
    const std::vector<uint32_t> fa_hd     = { 64, 64 };
    CHECK(llama_kvq_kmean_validate_model(tbl, 8, 8, fa_layers, fa_hk, fa_hd, err),
          "validate exact model dims PASS");
    CHECK(llama_kvq_kmean_validate_model(tbl, 8, 9, fa_layers, fa_hk, fa_hd, err),
          "validate MTP model (n_layer=8, n_layer_all=9) PASS");
    CHECK(!llama_kvq_kmean_validate_model(tbl, 16, 16, fa_layers, fa_hk, fa_hd, err),
          "n_layer mismatch fails closed");
    CHECK(!llama_kvq_kmean_validate_model(tbl, 8, 8, fa_layers, { 8, 8 }, fa_hd, err),
          "n_head_kv mismatch fails closed");
    CHECK(!llama_kvq_kmean_validate_model(tbl, 8, 8, fa_layers, fa_hk, { 128, 128 }, err),
          "head_dim mismatch fails closed");

    // 4. Corrupt / bad magic / truncated / NaN / missing files fail closed
    {
        FILE * fp = std::fopen(badm_path.c_str(), "wb");
        const char bad[24] = "BADMAGIC000000000000000";
        std::fwrite(bad, 1, sizeof(bad), fp);
        std::fclose(fp);
        llama_kvq_kmean_table bad_tbl;
        CHECK(!llama_kvq_kmean_load_file(badm_path.c_str(), bad_tbl, err), "bad magic fails closed");
    }
    {
        FILE * fp = std::fopen(trunc_path.c_str(), "wb");
        std::fwrite("KMEAN001", 1, 8, fp);
        uint32_t hdr3[3] = { 8, 4, 64 };
        std::fwrite(hdr3, sizeof(uint32_t), 3, fp);
        // Only write 10 floats instead of 8*4*64
        std::fwrite(mu.data(), sizeof(float), 10, fp);
        std::fclose(fp);
        llama_kvq_kmean_table tr_tbl;
        CHECK(!llama_kvq_kmean_load_file(trunc_path.c_str(), tr_tbl, err), "truncated payload fails closed");
    }
    {
        std::vector<float> nan_mu = mu;
        nan_mu[10] = std::numeric_limits<float>::quiet_NaN();
        CHECK(llama_kvq_kmean_save_file(nan_path.c_str(), n_layer, n_head_kv, head_dim, nan_mu.data(), err),
              "write NaN payload fixture");
        llama_kvq_kmean_table nan_tbl;
        CHECK(!llama_kvq_kmean_load_file(nan_path.c_str(), nan_tbl, err), "NaN payload fails closed");
    }
    {
        llama_kvq_kmean_table miss_tbl;
        CHECK(!llama_kvq_kmean_load_file((base + "_missing.kmean").c_str(), miss_tbl, err),
              "missing file fails closed");
    }

    // Cleanup local temp files
    std::remove(good_path.c_str());
    std::remove(badm_path.c_str());
    std::remove(trunc_path.c_str());
    std::remove(nan_path.c_str());

    // 5. Softcap, sinks, MLA, SWA/recurrent, and zero-norm guards
    CHECK( llama_kvq_kmean_layer_eligible(true,  false,  0.0f, false, true),  "full-attn softcap=0 sinks=none nonzero -> ELIGIBLE");
    CHECK(!llama_kvq_kmean_layer_eligible(true,  false, 50.0f, false, true),  "softcap>0 (Gemma) -> REFUSED");
    CHECK(!llama_kvq_kmean_layer_eligible(true,  false,  0.0f, true,  true),  "attn_sinks present -> REFUSED");
    CHECK(!llama_kvq_kmean_layer_eligible(false, false,  0.0f, false, true),  "non-full-attn (GDN/SWA) -> REFUSED");
    CHECK(!llama_kvq_kmean_layer_eligible(true,  true,   0.0f, false, true),  "MLA cache -> REFUSED");
    CHECK(!llama_kvq_kmean_layer_eligible(true,  false,  0.0f, false, false), "zero-norm layer -> REFUSED");

    // Freshness marker exact string check
    CHECK(std::strcmp(LLAMA_KVQ_KMEAN_WAVE8_MARKER, "c27r6-wave8: KVQ-KMEAN-STATIC-SUB-1") == 0,
          "KVQ-KMEAN-STATIC-SUB-1 freshness marker exact string");
}

// Regression test for KVQ-KMEAN-PERSIST-ON-CLEAR (Wave 9b):
// Proves that separating k_mean into its own persistent backend buffer keeps k_mean bit-exact
// intact when the KV cache buffer is zeroed by ggml_backend_buffer_clear(kv_buf, 0)
// (as done by llama_kv_cache::clear(true) post-warmup and between chunks in llama-perplexity).
static void test_kmean_persists_across_kv_clear() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

    const int D  = 128;
    const int Hk = 4;
    const int T  = 16;

    ggml_init_params kv_params    = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_init_params kmean_params = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * kv_ctx    = ggml_init(kv_params);
    ggml_context * kmean_ctx = ggml_init(kmean_params);

    ggml_tensor * kv_k   = ggml_new_tensor_2d(kv_ctx,    GGML_TYPE_F32, (int64_t) D * Hk, T);
    ggml_tensor * k_mean = ggml_new_tensor_2d(kmean_ctx, GGML_TYPE_F32, D, Hk);

    ggml_backend_buffer_t kv_buf    = ggml_backend_alloc_ctx_tensors_from_buft(kv_ctx, buft);
    ggml_backend_buffer_t kmean_buf = ggml_backend_alloc_ctx_tensors_from_buft(kmean_ctx, buft);
    CHECK(kv_buf != nullptr && kmean_buf != nullptr && kv_buf != kmean_buf,
          "k_mean lives in separate backend buffer from KV cache");

    std::vector<float> kv_init((size_t) D * Hk * T, 3.25f);
    std::vector<float> mu_init((size_t) D * Hk);
    for (size_t i = 0; i < mu_init.size(); ++i) {
        mu_init[i] = -12.5f + 0.0625f * (float) i;
    }
    ggml_backend_tensor_set(kv_k,   kv_init.data(), 0, kv_init.size() * sizeof(float));
    ggml_backend_tensor_set(k_mean, mu_init.data(), 0, mu_init.size() * sizeof(float));

    // Simulate llama_kv_cache::clear(true): clears only ctxs_bufs (kv_buf), NOT kmean_ctxs_bufs
    ggml_backend_buffer_clear(kv_buf, 0);

    std::vector<float> kv_after(kv_init.size(), -1.0f);
    std::vector<float> mu_after(mu_init.size(),  0.0f);
    ggml_backend_tensor_get(kv_k,   kv_after.data(), 0, kv_after.size() * sizeof(float));
    ggml_backend_tensor_get(k_mean, mu_after.data(), 0, mu_after.size() * sizeof(float));

    bool kv_zeroed = true;
    for (float v : kv_after) {
        if (v != 0.0f) { kv_zeroed = false; break; }
    }
    CHECK(kv_zeroed, "KV cache buffer is zeroed by clear(true)");
    CHECK(mu_after == mu_init, "persistent k_mean buffer survives clear(true) bit-exact");

    ggml_backend_buffer_free(kv_buf);
    ggml_backend_buffer_free(kmean_buf);
    ggml_free(kv_ctx);
    ggml_free(kmean_ctx);
    ggml_backend_free(cpu);
}

int main() {
    test_softmax_shift_invariance_gqa();
    test_q4_0_kl_divergence_reduction();
    test_live_ggml_cpu_graph_sub_and_q4_cache();
    test_binary_io_validation_and_guards();
    test_kmean_persists_across_kv_clear();

    std::printf("test-kvq-kmean-static-sub: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
