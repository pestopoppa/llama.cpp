#pragma once

#include "llama.h"

#include "llama-impl.h"
#include "llama-arch.h"
#include "llama-hparams.h"
#include "llama-mmap.h"

#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

// EXL3 companion metadata & packed op_params[2] contract (EXL3-5 / Sushi-3bpw k=3, mcg, w14, svh).
// Shared bit-exact layout with ggml/src/ggml-cpu/exl3.{h,cpp}:
//   op_params[0] = GGML_PREC, op_params[1] = GGML_HINT, op_params[2] = EXL3 packed config:
//     bits  0.. 7: codebook       (0 = mul1, 1 = mcg)
//     bits  8..15: window         (8..16; 14 for Sushi-3bpw, NOT 15; 16 default)
//     bits 16..23: n_halfwords    (even in [32, 64] or legacy 16*k in [16, 128]; 48 = k=3)
//     bit      24: flag_no_svh    (0 = svh present, 1 = out_scales == "none")
//     bit      25: flag_native    (0 = band8-v1, 1 = native-v1)
#ifndef LLAMA_EXL3_SPEC_DEFINED
#define LLAMA_EXL3_SPEC_DEFINED
static constexpr int      LLAMA_EXL3_OP_PARAM_IDX = 2;
static constexpr uint32_t LLAMA_EXL3_FLAG_NO_SVH  = 1u << 24;
static constexpr uint32_t LLAMA_EXL3_FLAG_NATIVE  = 1u << 25;

struct llama_exl3_tensor_meta {
    ggml_tensor * suh           = nullptr;
    ggml_tensor * svh           = nullptr;
    uint16_t      n_halfwords   = 0;     // 32..64 even, or 16*k (48 = k=3)
    uint8_t       codebook      = 0;     // 0 = mul1, 1 = mcg
    uint8_t       window        = 16;    // 8..16 (14 for Sushi-3bpw, NOT 15)
    bool          has_svh       = true;  // true = "svh", false = "none"
    bool          layout_native = false; // false = "band8-v1", true = "native-v1"
};

struct llama_exl3_file_meta {
    bool        checked       = false;
    bool        layout_native = false; // false = "band8-v1", true = "native-v1"
    int         codebook      = -1;    // -1 = unspecified, 0 = mul1, 1 = mcg
    uint16_t    n_halfwords   = 0;     // 0 = derive 16*bits per tensor
    uint8_t     window        = 16;    // 8..16 (14 for Sushi-3bpw)
    bool        has_svh       = true;  // "svh" (default) vs "none"
    std::string layout;
    std::string imatrix_sha256;
};

static inline bool llama_exl3_valid_n_halfwords(uint32_t n_hw) {
    return (n_hw >= 32u && n_hw <= 64u && (n_hw % 2u == 0u)) ||
           (n_hw >= 16u && n_hw <= 128u && (n_hw % 16u == 0u));
}

static inline bool llama_exl3_valid_window(uint32_t window) {
    return window >= 8u && window <= 16u;
}

static inline int32_t llama_exl3_pack_op_param(
        uint16_t n_halfwords, uint8_t window, uint8_t codebook,
        bool has_svh = true, bool layout_native = false) {
    const uint32_t packed =
        ((uint32_t(n_halfwords) & 0xFFu) << 16) |
        ((uint32_t(window)      & 0xFFu) <<  8) |
        ((uint32_t(codebook)    & 0xFFu)      ) |
        (has_svh       ? 0u : LLAMA_EXL3_FLAG_NO_SVH) |
        (layout_native ? LLAMA_EXL3_FLAG_NATIVE : 0u);
    return static_cast<int32_t>(packed);
}
#endif

// Parse & fail-closed validate EXL3 GGUF metadata keys:
//   exl3.layout ("band8-v1" | "native-v1"), exl3.codebook ("mul1" | "mcg"),
//   exl3.window (8..16, default 16; 14 for Sushi-3bpw), exl3.n_halfwords (32..64 even or 16*k),
//   exl3.out_scales ("svh" | "none", default "svh"), optional exl3.imatrix_sha256 (64 lowercase hex).
LLAMA_API llama_exl3_file_meta llama_exl3_parse_gguf_meta(const struct gguf_context * ctx);

// Parse & fail-closed validate EXL3 companion metadata from a safetensors header JSON's
// "__metadata__" object (supports compact keys {"k","codebook","window","out_scales","layout",
// "n_halfwords","imatrix_sha256"} and "exl3.*"-prefixed keys).
LLAMA_API llama_exl3_file_meta llama_exl3_parse_safetensors_meta(
    const std::string & header_json,
    uint16_t            tensor_n_halfwords = 0);

// Enforce that paired gate/up EXL3 weights share identical (n_halfwords, codebook, window, has_svh).
// Throws std::runtime_error containing "Exl3GateUpRateMismatch" on mismatch.
LLAMA_API void llama_exl3_validate_gate_up_pair(
    const char *                   gate_name,
    const llama_exl3_tensor_meta & gate_meta,
    const char *                   up_name,
    const llama_exl3_tensor_meta & up_meta);

using llama_buf_map = std::unordered_map<uint32_t, ggml_backend_buffer_t>;

// lists of buffer types used for each layer
using buft_list_t = std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_type_t>>;

enum llama_fver {
    GGUF_FILE_VERSION_V1 = 1,
    GGUF_FILE_VERSION_V2 = 2,
    GGUF_FILE_VERSION_V3 = 3,
};

const char * llama_file_version_name(llama_fver version);

struct llama_model_loader {
    // Holds information on a model weight
    struct llama_tensor_weight {
        uint16_t  idx; // source file index
        size_t   offs; // tensor data offset in the original file

        ggml_tensor * tensor;

        llama_tensor_weight(const llama_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, ggml_tensor * tensor) : idx(idx), tensor(tensor) {
            const int tensor_idx = gguf_find_tensor(gguf_ctx,  ggml_get_name(tensor));
            if (tensor_idx < 0) {
                throw std::runtime_error(format("tensor '%s' not found in the model", ggml_get_name(tensor)));
            }

            offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
            if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ggml_get_name(tensor)));
            }
        }
    };

    // custom comparator to sort weights more nicely by layer
    struct weight_name_comparer {
        bool operator()(const std::string & a, const std::string & b) const {
            int a_layer = -1;
            int b_layer = -1;
            sscanf(a.c_str(), "blk.%d.", &a_layer);
            sscanf(b.c_str(), "blk.%d.", &b_layer);
            if (a_layer != b_layer) {
                return a_layer < b_layer;
            }
            return a < b;
        }
    };

    static const int TENSOR_NOT_REQUIRED    = 1 << 0;
    static const int TENSOR_DUPLICATED      = 1 << 1;
    static const int TENSOR_SKIP            = 1 << 2;
    static const int TENSOR_SKIP_IF_VIRTUAL = 1 << 3;
    static const int TENSOR_ALLOW_RESHAPE   = 1 << 4;
    static const int TENSOR_READ_LAZY       = 1 << 5; // read rows on demand instead of loading whole tensor; requires mmap for now

    int n_kv      = 0;
    int n_tensors = 0;
    int n_created = 0;

    // EXL3 weight -> companion metadata {suh, svh, n_halfwords, codebook, window, has_svh, layout},
    // created next to the weight (same context / buffer type).
    std::unordered_map<const ggml_tensor *, llama_exl3_tensor_meta> exl3_aux;
    llama_exl3_file_meta exl3_file_meta;
    std::unordered_map<std::string, std::pair<std::string, llama_exl3_tensor_meta>> exl3_gate_up_pairs;
    void create_exl3_aux(ggml_context * ctx, ggml_tensor * w);
    void skip_exl3_aux(const ggml_tensor * w_meta);

    uint64_t n_elements = 0;
    size_t   n_bytes    = 0;

    bool use_mmap = false;
    bool use_direct_io = false;
    bool check_tensors;
    bool no_alloc;
    bool load_mtp;

    // set by the caller before the create_tensor() calls
    enum llama_tensor_read_lazy tensor_read_lazy = LLAMA_TENSOR_READ_LAZY_OFF;

    // parallel reader for !use_mmap loads into host buffers (llama_model_params::n_load_threads):
    // 0 = auto, 1 = single-threaded path. Callers other than llama_model_load keep the old path.
    int32_t n_load_threads = 1;

    // target model a draft head borrows token_embd / output / output_norm from
    const struct llama_model * model_shared = nullptr;

    // cached nextn_shared_target_tensors, -1 until first read
    int shared_target_tensors = -1;

    llama_files files;
    llama_ftype ftype;
    llama_fver  fver;

    llama_mmaps mappings;

    // byte ranges of TENSOR_READ_LAZY tensors, per file index
    std::map<uint32_t, llama_mmap::ranges> lazy_tensor_ranges;

    std::map<std::string, llama_tensor_weight, weight_name_comparer> weights_map;
    std::unordered_map<std::string, llama_model_kv_override> kv_overrides;
    const llama_model_tensor_buft_override * tensor_buft_overrides;

    gguf_context_ptr metadata_ptr;
    struct gguf_context * metadata; // either metadata_ptr.get() or externally set
    llama_model_set_tensor_data_t set_tensor_data;
    void * set_tensor_data_ud;
    std::vector<ggml_context_ptr> contexts;

    std::string arch_name;
    LLM_KV      llm_kv    = LLM_KV(LLM_ARCH_UNKNOWN);

    size_t size_done = 0;
    size_t size_data = 0;
    std::vector<std::pair<size_t, size_t>> mmaps_used;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // track tensors that had to be moved for debugging:
    size_t n_tensors_moved = 0;
    std::string first_tensor_moved_name;
    std::string first_tensor_moved_type_name;
    ggml_backend_buffer_type_t first_moved_from_buft = nullptr;
    ggml_backend_buffer_type_t first_moved_to_buft = nullptr;

    llama_model_loader(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits, // optional, only need if the split does not follow naming scheme
        FILE * file,
        bool use_mmap,
        bool use_direct_io,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(const std::string & key, T & result, bool required = true);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_arr(const std::string & key, std::vector<T> & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required = true);

    template<typename T>
    bool get_arr(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_key(const std::string & key, T & result, bool required = true);

    template<typename T>
    bool get_key(enum llm_kv kid, T & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required = true);

    template<typename T>
    bool get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required = true);

    bool get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required = true);

    // resolve an llm_kv to the key name actually present in this file: the canonical
    // "<arch>.<field>" name, or the arch's raw-HF alias (llm_arch_kv_alias) when only that one is
    // in the file. Every enum-keyed getter below goes through this.
    std::string kv_name(enum llm_kv kid) const;

    std::string get_arch_name() const;

    enum llm_arch get_arch() const;

    const llama_tensor_weight * get_weight(const char * name) const;

    const llama_tensor_weight & require_weight(const char * name) const;

    struct ggml_tensor * get_tensor_meta(const char * name) const;

    struct ggml_tensor * require_tensor_meta(const std::string & name) const;

    const struct ggml_tensor * check_tensor_dims(
            const std::string & name,
            const std::vector<int64_t> & ne,
            bool required,
            bool allow_reshape) const;

    struct ggml_tensor * create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // token_embd/output/output_norm taken from the target. null unless the file declares the flag.
    struct ggml_tensor * borrow_shared_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne);

    void done_getting_tensors(bool partial = false) const;

    void init_mappings(bool prefetch = true, llama_mlocks * mlock_mmaps = nullptr);

    void get_mapping_range(size_t * first, size_t * last, void ** addr, int idx, ggml_context * ctx) const;

    // for backwards compatibility, does not support ggml-backend
    void load_data_for(struct ggml_tensor * cur) const;

    // parallel pread of the host-buffer tensors of ctx (see llama-model-loader.cpp); returns false
    // if cancelled by progress_callback, fills `loaded` with the tensors it read
    bool load_all_data_parallel(
            struct ggml_context * ctx,
            std::unordered_set<const ggml_tensor *> & loaded,
            size_t & bytes_loaded,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

    // Returns false if cancelled by progress_callback
    bool load_all_data(
            struct ggml_context * ctx,
            llama_buf_map & bufs,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

    std::string ftype_name() const;

    void print_info() const;
};
