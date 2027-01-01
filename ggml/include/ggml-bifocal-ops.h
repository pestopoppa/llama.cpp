#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// V15-BIFOCAL-GPU-RESIDENT: 100% GPU-resident BIFOCAL v1/v2 anchor-residual engine.
// Obtained via ggml_backend_reg_get_proc_address(reg, "ggml_backend_bifocal_get_ops").
// All Q capture, KV reads, far-slot selection, incremental far-K projection, joint attention,
// res_out projection, and v2 bounded residual scatter run asynchronously on the backend's
// active HIP/CUDA stream with ZERO host-device synchronization and ZERO GPU->CPU KV/Q copies.

struct ggml_bifocal_gpu_state;

struct ggml_bifocal_gpu_config {
    int32_t version;         // 1 (v1 raw broadcast) or 2 (v2 unit RMSNorm * tanh(alpha_gate) * tanh(slot_gate[j]))
    int32_t near_window;     // e.g. 2048
    int32_t far_slots;       // e.g. 496
    int32_t refresh_stride;  // e.g. 4
    int32_t n_kv_heads;      // e.g. 2
    int32_t group;           // e.g. 8 (n_q_heads = n_kv_heads * group = 16)
    int32_t head_dim;        // e.g. 256
    int32_t hidden;          // e.g. 2048
    int32_t max_slots_gate;  // e.g. 16 (length of slot_gate; 0 for version==1)
    int32_t n_seq_max;       // e.g. 1..8
    int32_t q_ring_cap;      // ring capacity per seq for captured post-RoPE Q rows (e.g. 64)
    float   attention_scale; // e.g. 0.0625 (1/sqrt(256))
    float   res_norm_eps;    // e.g. 1e-6 (for version==2 unit RMSNorm)

    // Host F32 weights uploaded ONCE to GPU at create():
    //   k_adapter  : [n_kv_heads * head_dim * head_dim] (layout [h][d_in][e_out], e_out contiguous)
    //   res_out    : [hidden * n_kv_heads * group * head_dim] (layout [m][w], w contiguous)
    //   alpha_gate : [hidden] (NULL if version == 1)
    //   slot_gate  : [max_slots_gate] (NULL if version == 1)
    const float * k_adapter;
    const float * res_out;
    const float * alpha_gate;
    const float * slot_gate;
};

// Device-side view of one target QSA layer's KV cache stream.
struct ggml_bifocal_kv_view {
    const struct ggml_tensor * k_tensor; // [n_embd_k_gqa, n_cells] on device (F16, BF16, F32, Q8_0, Q4_0)
    const struct ggml_tensor * v_tensor; // [n_embd_v_gqa, n_cells] or transposed [n_cells, n_embd_v_gqa]
    bool    v_trans;                     // true => v_tensor is transposed [n_cells, width] (unquantized F16/BF16/F32)
    int32_t n_cells;                     // total cells in this KV stream
    bool    attn_rot_k;                  // Hadamard FWHT rotation active on K
    bool    attn_rot_v;                  // Hadamard FWHT rotation active on V
    int32_t rot_block_k;                 // FWHT block size for K (e.g. 64, 128, 256)
    int32_t rot_block_v;                 // FWHT block size for V (e.g. 64)
};

struct ggml_bifocal_ops {
    // Allocate persistent GPU weights + per-seq Q ring + incremental far-K projection cache + scratch.
    struct ggml_bifocal_gpu_state * (*create)(ggml_backend_t backend, const struct ggml_bifocal_gpu_config * cfg);
    void (*destroy)(struct ggml_bifocal_gpu_state * state);

    // Clear per-sequence cached slots / Q ring / cell table (on seq reset or rollback).
    void (*reset_seq)(struct ggml_bifocal_gpu_state * state, int32_t seq_id);

    // Async GPU->GPU scatter of post-RoPE Q rows from target graph tensor `q_tensor` into d_q_ring[seq].
    // `q_tensor` is contiguous F32 with shape [head_dim, n_q_heads, n_tokens] (row width = n_q_heads * head_dim).
    // Copies row `src_rows[i]` into `(seq_ids[i], ring_slots[i])` for i in 0..n_entries-1 on `backend`'s stream.
    // ZERO host sync.
    bool (*capture_q_async)(
            struct ggml_bifocal_gpu_state * state,
            ggml_backend_t backend,
            const struct ggml_tensor * q_tensor,
            const int32_t * src_rows,
            const int32_t * seq_ids,
            const int32_t * ring_slots,
            int32_t n_entries);

    // Incrementally upload dirty suffix `host_cells[dirty_start .. length)` to GPU d_pos_to_cell[seq_id].
    // Uses async H2D copy (staging into pinned host ring so host_cells can be freed immediately).
    // ZERO host sync.
    bool (*update_cells_async)(
            struct ggml_bifocal_gpu_state * state,
            ggml_backend_t backend,
            int32_t seq_id,
            const int32_t * host_cells,
            int32_t dirty_start,
            int32_t length);

    // Execute one 100% GPU-resident BIFOCAL step for `seq_id` on `backend`'s stream (ZERO host sync):
    //   - If `zero_only`: asynchronously zeroes `block_len` rows at `dst_token_offset` in `dst_res`.
    //   - Otherwise:
    //     1) If `do_refresh`: runs GPU causal softmax mass select_slots over [0..refresh) using
    //        `recent_q_slots[0..recent_count-1]` in d_q_ring[seq_id], selects top-min(far_end, far_slots)
    //        in [0..refresh - near_window) with tie-break (smaller pos wins), sorts ascending, and
    //        projects ONLY newly selected/uncached far-K cells through k_adapter into GPU d_fk_cache[seq_id].
    //     2) Runs GPU joint near+far online-softmax attention using anchor Q at `anchor_q_slot`,
    //        near K from kv->k_tensor[pos in length-near_window .. length-1], far K from d_fk_cache[seq_id],
    //        far V from kv->v_tensor[d_far_cells[seq_id]], projects o @ res_out^T -> raw[hidden],
    //        and scatters `block_len` rows into GPU `dst_res` starting at token row `dst_token_offset`:
    //          version==2: normed = raw * rsqrt(mean(raw^2) + res_norm_eps);
    //                      dst[j, m] = normed[m] * tanh(alpha_gate[m]) * tanh(slot_gate[min(j, max_slots_gate-1)])
    //          version==1: dst[j, m] = raw[m]
    bool (*compute_step_async)(
            struct ggml_bifocal_gpu_state * state,
            ggml_backend_t backend,
            int32_t seq_id,
            const struct ggml_bifocal_kv_view * kv,
            bool    zero_only,
            bool    do_refresh,
            int32_t length,
            int32_t refresh,
            const int32_t * recent_q_slots,
            int32_t recent_count,
            int32_t anchor_q_slot,
            struct ggml_tensor * dst_res,
            int32_t dst_token_offset,
            int32_t block_len);

    // Optional test/diagnostic helper: synchronize and read back last selected far slots for seq_id (returns count).
    int32_t (*debug_get_slots)(
            struct ggml_bifocal_gpu_state * state,
            ggml_backend_t backend,
            int32_t seq_id,
            int32_t * out_slots,
            int32_t capacity);
};

typedef const struct ggml_bifocal_ops * (*ggml_backend_bifocal_get_ops_t)(void);

#ifdef __cplusplus
}
#endif
