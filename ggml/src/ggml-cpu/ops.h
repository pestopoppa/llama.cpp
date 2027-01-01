#pragma once

#include "ggml.h"

//
// cache line
//

#if defined(__GCC_DESTRUCTIVE_SIZE)
#define CACHE_LINE_SIZE __GCC_DESTRUCTIVE_SIZE
#elif defined(__cpp_lib_hardware_interference_size)
#define CACHE_LINE_SIZE std::hardware_destructive_interference_size
#else
#if defined(__POWER9_VECTOR__)
#define CACHE_LINE_SIZE 128
#elif defined(__VXE__) || defined(__VXE2__)
#define CACHE_LINE_SIZE 256
#else
#define CACHE_LINE_SIZE 64
#endif
#endif

static const size_t CACHE_LINE_SIZE_F32 = CACHE_LINE_SIZE/sizeof(float);

// Work buffer size for im2col operations in CONV2D
#define GGML_IM2COL_WORK_SIZE (16 * 1024 * 1024)

#ifdef __cplusplus
extern "C" {
#endif

bool ggml_cpu_mamba2_fuse_enabled(void);
void ggml_compute_forward_mamba2_tail(const struct ggml_compute_params * params,
        struct ggml_tensor * mul, struct ggml_tensor * add, struct ggml_tensor * gate,
        struct ggml_tensor * rms, struct ggml_tensor * out);
void ggml_compute_forward_mamba2_conv(const struct ggml_compute_params * params,
        struct ggml_tensor * conv, const struct ggml_tensor * bias, struct ggml_tensor * out);
void ggml_compute_forward_dup(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_add(const struct ggml_compute_params * params, struct ggml_tensor * dst);
// OPT-207: dst = (a + b) + c, all F32 contiguous same shape, exact left-to-right order (bit-exact vs 2 ADDs)
void ggml_compute_forward_add3_f32_fused(const struct ggml_compute_params * params, struct ggml_tensor * dst,
        const struct ggml_tensor * a, const struct ggml_tensor * b, const struct ggml_tensor * c);
void ggml_compute_forward_add_id(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_add1(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_acc(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_sum(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_sum_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_cumsum(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_mean(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_mean_d1(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_moe_topk_norm(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_argmax(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_count_equal(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_repeat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_repeat_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_concat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_silu_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_norm(const struct ggml_compute_params * params, struct ggml_tensor * dst);
bool ggml_cpu_hc_mixes_norm_fuse_enabled(void);
bool ggml_cpu_scale_split_eligible(const struct ggml_tensor * dst);
void ggml_compute_forward_hc_mixes_norm_fused(const struct ggml_compute_params * params, const struct ggml_tensor * norm, struct ggml_tensor * dst);
void ggml_compute_forward_rms_norm(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rms_norm_mul_fused(const struct ggml_compute_params * params, struct ggml_tensor * dst_rms_norm, struct ggml_tensor * dst_mul);
void ggml_compute_forward_rms_norm_mul_silu_mul_fused(const struct ggml_compute_params * params, struct ggml_tensor * dst_rms_norm, struct ggml_tensor * dst_mul_w, const struct ggml_tensor * gate_z, struct ggml_tensor * dst_mul_g);
void ggml_compute_forward_post_silu_clamp_glu_fused(const struct ggml_compute_params * params, const struct ggml_tensor * up, const struct ggml_tensor * gate, float umin, float umax, float gmin, float gmax, struct ggml_tensor * dst); // OPT-297
// OPT-304: dst = a * sigmoid(z); z row-strided (nb0 == sizeof(float)), a/dst contiguous, same nelements (logical order)
void ggml_compute_forward_sigmoid_mul_strided_f32(const struct ggml_compute_params * params, const struct ggml_tensor * z, const struct ggml_tensor * a, struct ggml_tensor * dst);
void ggml_compute_forward_rms_norm_mul_sigmoid_mul_fused(const struct ggml_compute_params * params, struct ggml_tensor * dst_rms_norm, struct ggml_tensor * dst_mul_w, const struct ggml_tensor * gate_z, struct ggml_tensor * dst_mul_g);
void ggml_compute_forward_add_rms_norm_mul_fused(const struct ggml_compute_params * params, struct ggml_tensor * dst_add, struct ggml_tensor * dst_rms_norm, struct ggml_tensor * dst_mul);
void ggml_compute_forward_ink2_clip_fused(const struct ggml_compute_params * params, const struct ggml_tensor * src_x, const struct ggml_tensor * src_scale, struct ggml_tensor * dst, float scale_s, float scale_b, float thr, float cmin, float cmax);
void ggml_compute_forward_ink2_situ_fused(const struct ggml_compute_params * params, const struct ggml_tensor * view_g, const struct ggml_tensor * view_u, struct ggml_tensor * dst, float inv_b, float b, float inv_lb, float lb);
void ggml_compute_forward_rms_norm_concat2_fused(const struct ggml_compute_params * params, const struct ggml_tensor * rms0, const struct ggml_tensor * rms1, struct ggml_tensor * dst);
void ggml_compute_forward_ink2_tanh_mul_addsub_fused(const struct ggml_compute_params * params, const struct ggml_tensor * raw, const struct ggml_tensor * x, const struct ggml_tensor * acc_src, struct ggml_tensor * dst, int is_sub);
void ggml_compute_forward_add_scale_fused(const struct ggml_compute_params * params, const struct ggml_tensor * a, const struct ggml_tensor * b, struct ggml_tensor * dst, float s, float bias);
void ggml_compute_forward_ink2_dynconv_fused(const struct ggml_compute_params * params, const struct ggml_tensor * out0, const struct ggml_tensor * cur, const struct ggml_tensor * const * wins, const struct ggml_tensor * const * taps, int n_lags, struct ggml_tensor * dst, float s);
void ggml_compute_forward_ink2_relbias_mask_fused(const struct ggml_compute_params * params, const struct ggml_tensor * table, const struct ggml_tensor * idx, const struct ggml_tensor * mask, struct ggml_tensor * dst);
void ggml_compute_forward_concat_dim1_rms_norm_fused(const struct ggml_compute_params * params, const struct ggml_tensor * const * srcs, int n_srcs, struct ggml_tensor * dst, float eps);
void ggml_compute_forward_gdn_gate_fused(const struct ggml_compute_params * params, const struct ggml_tensor * src_a, const struct ggml_tensor * src_b, const struct ggml_tensor * src_w, struct ggml_tensor * dst);
void ggml_compute_forward_block8_maxpool_fused(const struct ggml_compute_params * params, const struct ggml_tensor * src, struct ggml_tensor * dst);
void ggml_compute_forward_gdn_conv_scatter_fused(const struct ggml_compute_params * params, const struct ggml_tensor * conv_input, int64_t state_cols, const size_t * src_offs, struct ggml_tensor * const * dsts, int n_slots);
void ggml_compute_forward_shexp_gate_add_fused(const struct ggml_compute_params * params, const struct ggml_tensor * src_z, const struct ggml_tensor * src_a, const struct ggml_tensor * src_b, struct ggml_tensor * dst);
void ggml_compute_forward_qsa_idxk_pool_fused(const struct ggml_compute_params * params, const struct ggml_tensor * members, struct ggml_tensor * dst, int r, float scale);
void ggml_compute_forward_ds41_moe_route_fused(const struct ggml_compute_params * params, const struct ggml_tensor * logits, const struct ggml_tensor * bias, struct ggml_tensor * ids_dst, struct ggml_tensor * w_dst, int clamp_mode, float clamp_min, float clamp_max, float eps_scale, float w_scale);
void ggml_compute_forward_rms_norm_mul_rope_fused(const struct ggml_compute_params * params, const struct ggml_tensor * rms, const struct ggml_tensor * mul, struct ggml_tensor * rope);
void ggml_compute_forward_moe_softmax_topk_fused(const struct ggml_compute_params * params, struct ggml_tensor * srt, struct ggml_tensor * ids, struct ggml_tensor * w_dst);
void ggml_compute_forward_moe_sigmoid_route_fused(const struct ggml_compute_params * params, const struct ggml_tensor * logits, const struct ggml_tensor * bias, struct ggml_tensor * ids_dst, struct ggml_tensor * w_dst, int norm_mode, float clamp_min, float clamp_max, float eps_scale, float w_scale);
void ggml_compute_forward_rope_concat_fused(const struct ggml_compute_params * params, const struct ggml_tensor * rope_node, const struct ggml_tensor * nope_src, struct ggml_tensor * concat_dst, int forward);
void ggml_compute_forward_rope_set_rows_fused(const struct ggml_compute_params * params, const struct ggml_tensor * rope, struct ggml_tensor * sr, int uniq);
void ggml_compute_forward_rope_concat_set_rows_fused(const struct ggml_compute_params * params, const struct ggml_tensor * rope_node, const struct ggml_tensor * nope_src, const struct ggml_tensor * concat_shape, struct ggml_tensor * set_rows_dst, const struct ggml_tensor * idxs, int forward);
void ggml_compute_forward_rms_norm_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_group_norm(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_l2_norm(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_out_prod(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_scale(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_logit_softcap_fused(const struct ggml_compute_params * params, const struct ggml_tensor * src, struct ggml_tensor * dst, float inv_cap, float cap);
void ggml_compute_forward_set(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_cpy(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_cont(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_get_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_get_rows_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_set_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_diag(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_diag_mask_inf(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_diag_mask_zero(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_soft_max(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_soft_max_ext_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rope(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rope_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_clamp(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_conv_transpose_1d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_im2col(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_im2col_back_f32(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_im2col_3d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_col2im_1d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_conv_2d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_conv_3d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_conv_transpose_2d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_conv_2d_dw(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_pool_1d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_pool_2d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_pool_2d_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_upscale(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_pad(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_pad_reflect_1d(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_roll(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_arange(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_timestep_embedding(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_argsort(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_top_k(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_leaky_relu(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tri(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_fill(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_flash_attn_ext(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_flash_attn_back(
        const struct ggml_compute_params * params,
        const bool masked,
        struct ggml_tensor * dst);
void ggml_compute_forward_ssm_conv(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_ssm_scan(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_win_part(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_win_unpart(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_unary(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_glu(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_get_rel_pos(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_add_rel_pos(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rwkv_wkv6(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_rwkv_wkv7(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_solve_tri(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_gla(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_gated_delta_net(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_lightning_indexer(const struct ggml_compute_params * params, struct ggml_tensor * dst);
int  ggml_cpu_lid_topk_fused_enabled(void);
void ggml_compute_forward_lid_topk_fused(const struct ggml_compute_params * params, struct ggml_tensor * lid, struct ggml_tensor * topk, struct ggml_tensor * out);
#define GGML_CSA2_SOFTPOOL_MAX_RATIO 512
int  ggml_cpu_csa2_softpool_enabled(void);
void ggml_compute_forward_csa2_softpool(const struct ggml_compute_params * params, const struct ggml_tensor * sv, const struct ggml_tensor * kvv, struct ggml_tensor * dst, int sum_nth, int stage);
void ggml_compute_forward_dsv4_hc_comb(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_dsv4_hc_pre(const struct ggml_compute_params * params, struct ggml_tensor * dst);
int  ggml_cpu_hc_pre_norm_fuse_enabled(void);
void ggml_compute_forward_gelu_mul_fused(const struct ggml_compute_params * params, struct ggml_tensor * gelu, struct ggml_tensor * mul);
void ggml_compute_forward_dsv4_hc_pre_rms_norm_mul_fused(const struct ggml_compute_params * params, struct ggml_tensor * hc_pre, struct ggml_tensor * rms, struct ggml_tensor * mul);
void ggml_compute_forward_dsv4_hc_post_add(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_dsv4_hc_post(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_gather_rows_e4m3_e8m0(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_oarskv(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_map_custom1(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_map_custom2(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_map_custom3(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_custom(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_cross_entropy_loss(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_cross_entropy_loss_back(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_opt_step_adamw(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_fwht(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_opt_step_sgd(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef GGML_IQK_FLASH_ATTENTION
// AKX-ALL-LB4.5: the iqk flash-attention runtime switch (see ggml-cpu.h); exported only through
// the CPU backend's get_proc_address
void     ggml_cpu_iqk_fa_set_enabled(bool enabled);
bool     ggml_cpu_iqk_fa_get_enabled(void);
uint64_t ggml_cpu_iqk_fa_n_calls(void);
#endif
#ifdef __cplusplus
}
#endif
