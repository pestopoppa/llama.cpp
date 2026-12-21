#include "llama-model-loader.h"
#include "llama-model.h"

#include "ggml-alloc.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-hparams.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <unordered_set>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <future>
#include <regex>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }

    return "unknown";
}

#define LLAMA_FTYPE_PREFIX "(guessed) "

const char * llama_ftype_name(llama_ftype ftype) {
    static constexpr size_t guessed_prefix_len = sizeof(LLAMA_FTYPE_PREFIX) - 1;
    const char * name;
    switch ((enum llama_ftype) (ftype & ~LLAMA_FTYPE_GUESSED)) {
        case LLAMA_FTYPE_ALL_F32:          name = LLAMA_FTYPE_PREFIX "all F32"; break;
        case LLAMA_FTYPE_MOSTLY_F16:       name = LLAMA_FTYPE_PREFIX "F16"; break;
        case LLAMA_FTYPE_MOSTLY_BF16:      name = LLAMA_FTYPE_PREFIX "BF16"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0:      name = LLAMA_FTYPE_PREFIX "Q1_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_0:      name = LLAMA_FTYPE_PREFIX "Q4_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_1:      name = LLAMA_FTYPE_PREFIX "Q4_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0:      name = LLAMA_FTYPE_PREFIX "Q5_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_1:      name = LLAMA_FTYPE_PREFIX "Q5_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0:      name = LLAMA_FTYPE_PREFIX "Q8_0"; break;
        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: name = LLAMA_FTYPE_PREFIX "MXFP4 MoE"; break;
        case LLAMA_FTYPE_MOSTLY_NVFP4:     name = LLAMA_FTYPE_PREFIX "NVFP4"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K:      name = LLAMA_FTYPE_PREFIX "Q2_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:    name = LLAMA_FTYPE_PREFIX "Q2_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:    name = LLAMA_FTYPE_PREFIX "Q3_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:    name = LLAMA_FTYPE_PREFIX "Q3_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:    name = LLAMA_FTYPE_PREFIX "Q3_K - Large"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:    name = LLAMA_FTYPE_PREFIX "Q4_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:    name = LLAMA_FTYPE_PREFIX "Q4_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:    name = LLAMA_FTYPE_PREFIX "Q5_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:    name = LLAMA_FTYPE_PREFIX "Q5_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q6_K:      name = LLAMA_FTYPE_PREFIX "Q6_K"; break;
        case LLAMA_FTYPE_MOSTLY_TQ1_0:     name = LLAMA_FTYPE_PREFIX "TQ1_0 - 1.69 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_TQ2_0:     name = LLAMA_FTYPE_PREFIX "TQ2_0 - 2.06 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS:   name = LLAMA_FTYPE_PREFIX "IQ2_XXS - 2.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:    name = LLAMA_FTYPE_PREFIX "IQ2_XS - 2.3125 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:     name = LLAMA_FTYPE_PREFIX "IQ2_S - 2.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:     name = LLAMA_FTYPE_PREFIX "IQ2_M - 2.7 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:    name = LLAMA_FTYPE_PREFIX "IQ3_XS - 3.3 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS:   name = LLAMA_FTYPE_PREFIX "IQ3_XXS - 3.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:     name = LLAMA_FTYPE_PREFIX "IQ1_S - 1.5625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:     name = LLAMA_FTYPE_PREFIX "IQ1_M - 1.75 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:    name = LLAMA_FTYPE_PREFIX "IQ4_NL - 4.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:    name = LLAMA_FTYPE_PREFIX "IQ4_XS - 4.25 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:     name = LLAMA_FTYPE_PREFIX "IQ3_S - 3.4375 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_M:     name = LLAMA_FTYPE_PREFIX "IQ3_S mix - 3.66 bpw"; break;
        default:                           name = LLAMA_FTYPE_PREFIX "unknown, may not work"; break;
    }
    return (ftype & LLAMA_FTYPE_GUESSED) ? name : name + guessed_prefix_len;
}

#undef LLAMA_FTYPE_PREFIX

// return a list of splits for a given path
// for example, given "<name>-00002-of-00004.gguf", returns list of all 4 splits
static std::vector<std::string> llama_get_list_splits(const std::string & path, const int idx, const int n_split) {
    std::vector<std::string> paths;
    std::string split_prefix;
    std::vector<char> buf(llama_path_max(), 0);

    {
        int ret = llama_split_prefix(buf.data(), buf.size(), path.c_str(), idx, n_split);
        if (!ret) {
            throw std::runtime_error(format("invalid split file name: %s", path.c_str()));
        }
        split_prefix = std::string(buf.data(), ret);
    }

    if (split_prefix.empty()) {
        throw std::runtime_error(format("invalid split file: %s", path.c_str()));
    }

    for (int idx = 0; idx < n_split; ++idx) {
        int ret = llama_split_path(buf.data(), buf.size(), split_prefix.c_str(), idx, n_split);
        paths.push_back(std::string(buf.data(), ret));
    }

    return paths;
}

namespace GGUFMeta {
    template <typename T, gguf_type gt_, T (*gfun)(const gguf_context *, const int64_t)>
    struct GKV_Base_Type {
        static constexpr gguf_type gt = gt_;

        static T getter(const gguf_context * ctx, const int kid) {
            return gfun(ctx, kid);
        }
    };

    template<typename T> struct GKV_Base;

    template<> struct GKV_Base<bool        >: GKV_Base_Type<bool,         GGUF_TYPE_BOOL,    gguf_get_val_bool> {};
    template<> struct GKV_Base<uint8_t     >: GKV_Base_Type<uint8_t,      GGUF_TYPE_UINT8,   gguf_get_val_u8  > {};
    template<> struct GKV_Base<uint16_t    >: GKV_Base_Type<uint16_t,     GGUF_TYPE_UINT16,  gguf_get_val_u16 > {};
    template<> struct GKV_Base<uint32_t    >: GKV_Base_Type<uint32_t,     GGUF_TYPE_UINT32,  gguf_get_val_u32 > {};
    template<> struct GKV_Base<uint64_t    >: GKV_Base_Type<uint64_t,     GGUF_TYPE_UINT64,  gguf_get_val_u64 > {};
    template<> struct GKV_Base<int8_t      >: GKV_Base_Type<int8_t,       GGUF_TYPE_INT8,    gguf_get_val_i8  > {};
    template<> struct GKV_Base<int16_t     >: GKV_Base_Type<int16_t,      GGUF_TYPE_INT16,   gguf_get_val_i16 > {};
    template<> struct GKV_Base<int32_t     >: GKV_Base_Type<int32_t,      GGUF_TYPE_INT32,   gguf_get_val_i32 > {};
    template<> struct GKV_Base<int64_t     >: GKV_Base_Type<int64_t,      GGUF_TYPE_INT64,   gguf_get_val_i64 > {};
    template<> struct GKV_Base<float       >: GKV_Base_Type<float,        GGUF_TYPE_FLOAT32, gguf_get_val_f32 > {};
    template<> struct GKV_Base<double      >: GKV_Base_Type<double,       GGUF_TYPE_FLOAT64, gguf_get_val_f64 > {};
    template<> struct GKV_Base<const char *>: GKV_Base_Type<const char *, GGUF_TYPE_STRING,  gguf_get_val_str > {};

    template<> struct GKV_Base<std::string> {
        static constexpr gguf_type gt = GGUF_TYPE_STRING;

        static std::string getter(const gguf_context * ctx, const int kid) {
            return gguf_get_val_str(ctx, kid);
        }
    };

    struct ArrayInfo {
        const gguf_type gt;
        const size_t length;
        const void * data;
    };

    template<> struct GKV_Base<ArrayInfo> {
        public:
        static constexpr gguf_type gt = GGUF_TYPE_ARRAY;
        static ArrayInfo getter(const gguf_context *ctx, const int k) {
            const enum gguf_type arr_type = gguf_get_arr_type(ctx, k);
            return ArrayInfo {
                arr_type,
                gguf_get_arr_n(ctx, k),
                arr_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx, k),
            };
        }
    };

    template<typename T>
    class GKV : public GKV_Base<T> {
        GKV() = delete;

        public:
        static T get_kv(const gguf_context * ctx, const int k) {
            const enum gguf_type kt = gguf_get_kv_type(ctx, k);

            if (kt != GKV::gt) {
                throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
                    gguf_get_key(ctx, k), gguf_type_name(kt), gguf_type_name(GKV::gt)));
            }
            return GKV::getter(ctx, k);
        }

        static const char * override_type_to_str(const llama_model_kv_override_type ty) {
            switch (ty) {
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
                case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
                case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
            }
            return "unknown";
        }

        static bool validate_override(const llama_model_kv_override_type expected_type, const struct llama_model_kv_override * ovrd) {
            if (!ovrd) { return false; }
            if (ovrd->tag == expected_type) {
                LLAMA_LOG_INFO("%s: Using metadata override (%5s) '%s' = ",
                    __func__, override_type_to_str(ovrd->tag), ovrd->key);
                switch (ovrd->tag) {
                    case LLAMA_KV_OVERRIDE_TYPE_BOOL:  {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_bool ? "true" : "false");
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_INT:   {
                        LLAMA_LOG_INFO("%" PRId64 "\n", ovrd->val_i64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                        LLAMA_LOG_INFO("%.6f\n", ovrd->val_f64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_STR: {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_str);
                    } break;
                    default:
                        // Shouldn't be possible to end up here, but just in case...
                        throw std::runtime_error(
                            format("Unsupported attempt to override %s type for metadata key %s\n",
                                override_type_to_str(ovrd->tag), ovrd->key));
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
                __func__, ovrd->key, override_type_to_str(expected_type), override_type_to_str(ovrd->tag));
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, bool>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_BOOL, ovrd)) {
                target = ovrd->val_bool;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<!std::is_same<OT, bool>::value && std::is_integral<OT>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_INT, ovrd)) {
                target = ovrd->val_i64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_floating_point<OT>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_FLOAT, ovrd)) {
                target = ovrd->val_f64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, std::string>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_STR, ovrd)) {
                target = ovrd->val_str;
                return true;
            }
            return false;
        }

        static bool set(const gguf_context * ctx, const int k, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            if (try_override<T>(target, ovrd)) {
                return true;
            }
            if (k < 0) { return false; }
            target = get_kv(ctx, k);
            return true;
        }

        static bool set(const gguf_context * ctx, const char * key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, gguf_find_key(ctx, key), target, ovrd);
        }

        static bool set(const gguf_context * ctx, const std::string & key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, key.c_str(), target, ovrd);
        }
    };
}

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(const std::string & key, T & result, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);


        result = arr_info.length;
        return true;
    }

    std::string llama_model_loader::kv_name(enum llm_kv kid) const {
        const std::string canonical = llm_kv(kid);

        // an override is keyed by the canonical name and applies even to a key absent from the file
        if (gguf_find_key(metadata, canonical.c_str()) >= 0 || kv_overrides.count(canonical) > 0) {
            return canonical;
        }

        const char * alias_fmt = llm_arch_kv_alias(llm_kv.arch, kid);
        if (alias_fmt == nullptr) {
            return canonical;
        }

        std::string alias = ::format(alias_fmt, arch_name.c_str());
        if (llm_kv.suffix != nullptr) {
            alias += ".";
            alias += llm_kv.suffix;
        }

        return gguf_find_key(metadata, alias.c_str()) >= 0 ? alias : canonical;
    }

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(enum llm_kv kid, T & result, bool required) {
        return get_arr_n(kv_name(kid), result, required);
    }

    template bool llama_model_loader::get_arr_n(enum llm_kv kid, uint32_t & result, bool required);
    template std::enable_if<std::is_integral<uint32_t>::value, bool>::type
    llama_model_loader::get_arr_n<uint32_t>(const std::string & key, uint32_t & result, bool required);

    template<typename T>
    bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);
            result.clear();

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result.emplace_back(value);
            }
        } else {
            result.resize(arr_info.length);
            result.assign((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length);
        }

        return true;
    }

    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_BOOL:
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if (arr_info.length > N_MAX) {
            throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr_info.length, key.c_str(), (uint32_t) N_MAX));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result[i] = value;
            }
        } else {
            if (arr_info.gt == GGUF_TYPE_BOOL) {
                const int8_t * values = (const int8_t *) arr_info.data;
                std::transform(values, values + arr_info.length, result.begin(), [](int8_t x) {
                    return static_cast<T>(x != 0);
                });
            } else {
                std::copy((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length, result.begin());
            }
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_arr(enum llm_kv kid, T & result, bool required) {
        return get_arr(kv_name(kid), result, required);
    }

    template bool llama_model_loader::get_arr<std::vector<std::string>>(enum llm_kv kid, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<int32_t, 512>>(enum llm_kv kid, std::array<int32_t, 512> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<int32_t>>(enum llm_kv kid, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, std::array<uint32_t, LLAMA_MAX_LAYERS> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint32_t>>(enum llm_kv kid, std::vector<uint32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint64_t>>(enum llm_kv kid, std::vector<uint64_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_HEADS>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_HEADS> & result, bool required);

    template<typename T>
    bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
        auto it = kv_overrides.find(key);

        const struct llama_model_kv_override * override =
            it != kv_overrides.end() ? &it->second : nullptr;

        const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

        if (required && !found) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }

        return found;
    }

    template<typename T>
    bool llama_model_loader::get_key(enum llm_kv kid, T & result, bool required) {
        return get_key(kv_name(kid), result, required);
    }

    template bool llama_model_loader::get_key<bool>       (enum llm_kv kid, bool & result,        bool required);
    template bool llama_model_loader::get_key<float>      (enum llm_kv kid, float & result,       bool required);
    template bool llama_model_loader::get_key<uint32_t>   (enum llm_kv kid, uint32_t & result,    bool required);
    template bool llama_model_loader::get_key<int32_t>    (enum llm_kv kid, int32_t & result,     bool required);
    template bool llama_model_loader::get_key<std::string>(enum llm_kv kid, std::string & result, bool required);

    template<>
    bool llama_model_loader::get_key(enum llm_kv kid, enum llama_pooling_type & result, bool required) {
        uint32_t tmp;
        const bool found = get_key(kid, tmp, required);
        if (found) {
            result = (enum llama_pooling_type) tmp;
        } else {
            result = LLAMA_POOLING_TYPE_UNSPECIFIED;
        }
        return found;
    }

    // get array of n <= N_MAX elements, or a single element repeated n times
    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        if (n > N_MAX) {
            throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", n, (uint32_t) N_MAX, key.c_str()));
        }

        if (gguf_get_kv_type(metadata, kid) == GGUF_TYPE_ARRAY) {
            struct GGUFMeta::ArrayInfo arr_info =
                GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);

            if (n != arr_info.length) {
                throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) arr_info.length));
            }

            // Expert routing counts may be stored as signed INT32 (Nemotron Bolt).
            // Check each value before converting; get_arr() copies same-width
            // signed/unsigned arrays without checking their numeric values.
            if constexpr (std::is_same<T, uint32_t>::value) {
                if (key == kv_name(LLM_KV_EXPERT_USED_COUNT)) {
                    if (arr_info.gt != GGUF_TYPE_INT32 && arr_info.gt != GGUF_TYPE_UINT32) {
                        throw std::runtime_error(format("key %s has unsupported expert count array type %s",
                            key.c_str(), gguf_type_name(arr_info.gt)));
                    }
                    for (uint32_t i = 0; i < n; ++i) {
                        const int64_t value = arr_info.gt == GGUF_TYPE_INT32
                            ? static_cast<int64_t>(static_cast<const int32_t *>(arr_info.data)[i])
                            : static_cast<int64_t>(static_cast<const uint32_t *>(arr_info.data)[i]);
                        if (value < 0 || value > LLAMA_MAX_EXPERTS) {
                            throw std::runtime_error(format("key %s has out-of-range expert count at layer %u: %" PRId64,
                                key.c_str(), i, value));
                        }
                        result[i] = static_cast<uint32_t>(value);
                    }
                    return true;
                }
            }

            return get_arr(key, result, required);
        }

        T value;

        bool ok = get_key(key, value, required);
        if (!ok) {
            return false;
        }

        for (uint32_t i = 0; i < n; i++) {
            result[i] = value;
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required) {
        return get_key_or_arr(kv_name(kid), result, n, required);
    }

    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
        const std::string key = kv_name(kid);

        const int id = gguf_find_key(metadata, key.c_str());

        if (id < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        // throw and error if type is an array
        if (gguf_get_kv_type(metadata, id) == GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
            }
            return false;
        }

        return get_key(key, result, required);
    }

    // TODO: this is not very clever - figure out something better
    template bool llama_model_loader::get_key_or_arr<std::array<int,      4>>  (enum llm_kv kid, std::array<int,      4>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>(enum llm_kv kid, std::array<uint32_t, 512> & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<float,    512>>(enum llm_kv kid, std::array<float,    512> & result, uint32_t n, bool required);


llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        bool use_mmap,
        bool use_direct_io,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {
    int trace = 0;
    if (getenv("LLAMA_TRACE")) {
        trace = atoi(getenv("LLAMA_TRACE"));
    }

    if (param_overrides_p != nullptr) {
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            kv_overrides.insert({std::string(p->key), *p});
        }
    }

    tensor_buft_overrides = param_tensor_buft_overrides_p;

    if (!fname.empty()) {
        // Load the main GGUF
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from %s", __func__, fname.c_str()));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        contexts.emplace_back(ctx);

        if (use_mmap && use_direct_io) {
            if (files.back()->has_direct_io()) {
                LLAMA_LOG_WARN("%s: direct I/O is enabled, disabling mmap\n", __func__);
                use_mmap = false;
            } else {
                LLAMA_LOG_WARN("%s: direct I/O is not available, using mmap\n", __func__);
                use_direct_io = false;

                // reopen file using std::fopen for mmap
                files.pop_back();
                files.emplace_back(new llama_file(fname.c_str(), "rb", false));
            }
        }

        // Save tensors data offset of the main file.
        // For subsidiary files, `meta` tensor data offset must not be used,
        // so we build a unified tensors index for weights.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
        auto paths = splits;
        uint16_t n_split = 0;
        size_t n_backbone = 1;
        const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);
        get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

        if (n_split > 1) {
            uint16_t idx = 0;
            get_key(kv_split_no, idx);
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            std::vector<char> prefix(llama_path_max(), 0);
            if (paths.empty() || llama_split_prefix(prefix.data(), prefix.size(), fname.c_str(), idx, n_split)) {
                auto backbone = llama_get_list_splits(fname, idx, n_split);
                auto file_name = [](const std::string & path) {
                    return path.substr(path.find_last_of("/\\") + 1);
                };
                std::vector<std::string> extras;
                for (const auto & path : paths) {
                    auto it = std::find_if(backbone.begin(), backbone.end(), [&](const std::string & b) {
                        return file_name(b) == file_name(path);
                    });
                    if (it != backbone.end()) {
                        *it = path; // given path wins, splits can be in different dirs
                    } else {
                        extras.push_back(path);
                    }
                }
                paths = std::move(backbone);
                paths.insert(paths.end(), extras.begin(), extras.end());
            } else if (paths.size() != n_split) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", paths.size(), n_split));
            }
            n_backbone = n_split;
        } else if (paths.empty()) {
            paths.push_back(fname);
        }

        if (paths.size() > UINT16_MAX) {
            throw std::runtime_error("too many model files");
        }
        const bool has_extras = paths.size() > n_backbone;

        // special case for PLE-only GGUFs: no need to follow the exact split numbering (allow flexibility)
        // ref: https://github.com/ggml-org/llama.cpp/pull/31185
        auto is_ple_only = [](const gguf_context * ctx) {
            return gguf_get_n_tensors(ctx) == 1 && std::strcmp(gguf_get_tensor_name(ctx, 0), "per_layer_token_embd.weight") == 0;
        };
        bool skip_shard_order_validation = false;
        for (size_t idx = n_backbone; idx < paths.size(); idx++) {
            struct gguf_init_params probe_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ nullptr,
            };
            gguf_context_ptr probe { gguf_init_from_file(paths[idx].c_str(), probe_params) };
            skip_shard_order_validation |= probe && is_ple_only(probe.get());
        }

        size_t n_skipped = 0;
        size_t n_backbone_files = 1;
        int n_backbone_tensors = gguf_get_n_tensors(metadata);
        for (size_t idx = 1; idx < paths.size(); idx++) {
            const char * fname_split = paths[idx].c_str();
            if (skip_shard_order_validation && idx < n_backbone) {
                FILE * f = ggml_fopen(fname_split, "rb");
                if (f == nullptr) {
                    LLAMA_LOG_INFO("%s: GGUF split %s not found, assuming it only holds the per-layer embedding table\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                fclose(f);
            }
            ctx = nullptr; // still owned by contexts, not set by gguf on failure
            struct gguf_init_params split_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ &ctx,
            };
            gguf_context_ptr ctx_gguf { gguf_init_from_file(fname_split, split_params) };
            ggml_context_ptr ctx_ptr(ctx);
            if (!ctx_gguf) {
                throw std::runtime_error(format("%s: failed to load GGUF split from %s", __func__, fname_split));
            }

            bool allow_override_tensor = false;
            if (idx < n_backbone) {
                const int kid = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str());
                if (kid < 0) {
                    throw std::runtime_error(format("missing key %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_UINT16) {
                    throw std::runtime_error(format("invalid type for %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                const uint16_t idx_gguf = gguf_get_val_u16(ctx_gguf.get(), kid);
                if (idx_gguf != idx) {
                    throw std::runtime_error(format("invalid split file idx: %d (file: %s), expected %zu", idx_gguf, fname_split, idx));
                }
                if (skip_shard_order_validation && is_ple_only(ctx_gguf.get())) {
                    LLAMA_LOG_INFO("%s: skipping GGUF split %s, per-layer embedding table given separately\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                n_backbone_tensors += gguf_get_n_tensors(ctx_gguf.get());
            } else {
                // an external PLE table replaces the one in the model, if any
                allow_override_tensor = is_ple_only(ctx_gguf.get());
                const bool numbered = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_COUNT).c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str()) >= 0;
                LLAMA_LOG_INFO("%s: appended extra GGUF shard %s%s\n", __func__, fname_split,
                    numbered ? " (declared split numbering ignored)" : "");
            }

            files.emplace_back(new llama_file(fname_split, "rb", use_direct_io));
            contexts.emplace_back(std::move(ctx_ptr));
            if (idx < n_backbone) {
                n_backbone_files = files.size();
            }

            // skipped splits are not in files, so idx != file index
            const uint16_t file_idx = files.size() - 1;
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                const std::string tensor_name = cur->name;
                auto it = weights_map.find(tensor_name);
                if (it != weights_map.end()) {
                    // only override tensors of the model, not of another extra shard
                    if (!allow_override_tensor || it->second.idx >= n_backbone_files) {
                        throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                    }
                    LLAMA_LOG_INFO("%s: tensor '%s' overridden by %s\n", __func__, tensor_name.c_str(), fname_split);
                    n_elements -= ggml_nelements(it->second.tensor);
                    n_bytes    -= ggml_nbytes(it->second.tensor);
                    weights_map.erase(it);
                }
                n_elements += ggml_nelements(cur);
                n_bytes    += ggml_nbytes(cur);
                weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), file_idx, ctx_gguf.get(), cur));
            }
        }

        if (n_skipped > 0) {
            // the external table can only replace one tensor of the numbered set
            int declared_tensors = 0;
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors);
            if (n_skipped != 1 || n_backbone_tensors + 1 != declared_tensors) {
                throw std::runtime_error(format("incomplete model: %zu split(s) skipped, %d of %d tensors found in the split files", n_skipped, n_backbone_tensors, declared_tensors));
            }
        }
        if (n_split > 1 || has_extras) {
            int declared_tensors = gguf_get_n_tensors(metadata);
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors, n_split > 1 && !has_extras);
            if (declared_tensors != (int) weights_map.size()) {
                if (n_split > 1 && !has_extras) {
                    throw std::runtime_error(format("corrupted model: %d tensors expected but %zu found", declared_tensors, weights_map.size()));
                }
                LLAMA_LOG_INFO("%s: using %zu registered tensors instead of %d declared tensors\n", __func__, weights_map.size(), declared_tensors);
            }
        }
        if (files.size() > 1) {
            LLAMA_LOG_INFO("%s: additional %zu GGUFs metadata loaded.\n", __func__, files.size() - 1);
        }
    } else if (file != nullptr) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file_ptr(file, params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from file pointer", __func__));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(file));
        contexts.emplace_back(ctx);

        // Save tensors data offset info of the main file.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
    } else {
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));
    }

    n_kv      = gguf_get_n_kv(metadata);
    n_tensors = weights_map.size();

    fver = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.empty() ? "(file*)" : fname.c_str(), llama_file_version_name(fver));

    // determine file type based on the number of tensors for each quantization and print meta data
    // TODO: make optional
    {
        std::map<enum ggml_type, uint32_t> n_type;

        uint32_t n_type_max = 0;
        enum ggml_type type_max = GGML_TYPE_F32;

        for (const auto & it : weights_map) {
            const llama_tensor_weight & w = it.second;
            const ggml_tensor * tensor = w.tensor;

            enum ggml_type type = tensor->type;

            n_type[type]++;

            if (n_type_max < n_type[type]) {
                n_type_max = n_type[type];
                type_max   = type;
            }

            if (trace > 0) {
                const uint16_t sid = w.idx;
                LLAMA_LOG_INFO("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", __func__,
                        sid, ggml_get_name(tensor), ggml_type_name(type), llama_format_tensor_shape(tensor).c_str(),
                        ggml_nbytes(tensor)/1024.0f/1024.0f);
            }
        }

        switch (type_max) {
            case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
            case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
            case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
            case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
            case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
            case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
            case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
            case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
            case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
            case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
            case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
            case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
            case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
            case GGML_TYPE_TQ1_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ1_0;   break;
            case GGML_TYPE_TQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ2_0;   break;
            case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
            case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
            case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_S;   break;
            case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
            case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
            case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
            case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
            case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
            case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
            case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
            case GGML_TYPE_Q1_0:    ftype = LLAMA_FTYPE_MOSTLY_Q1_0;    break;
            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;
            default:
                {
                    LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                    ftype = LLAMA_FTYPE_ALL_F32;
                } break;
        }

        // this is a way to mark that we have "guessed" the file type
        ftype = (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);

        {
            uint32_t ftype_val = 0;
            if (get_key(LLM_KV_GENERAL_FILE_TYPE, ftype_val, false)) {
                ftype = (llama_ftype) ftype_val;
            }
        }

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

        for (int i = 0; i < n_kv; i++) {
            const char * name           = gguf_get_key(metadata, i);
            const enum gguf_type type   = gguf_get_kv_type(metadata, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(metadata, i)), gguf_get_arr_n(metadata, i))
                : gguf_type_name(type);

            std::string value          = gguf_kv_to_str(metadata, i);
            const size_t MAX_VALUE_LEN = 40;
            if (value.size() > MAX_VALUE_LEN) {
                value = format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str());
            }
            replace_all(value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), value.c_str());
        }

        // print type counts
        for (auto & kv : n_type) {
            if (kv.second == 0) {
                continue;
            }

            LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
        }
    }

    if (!llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        use_mmap = false;
    }

    this->use_mmap = use_mmap;
    this->use_direct_io = use_direct_io;
    this->check_tensors = check_tensors;
    this->no_alloc = no_alloc;
    this->load_mtp = load_mtp;
}

std::string llama_model_loader::get_arch_name() const {
    return arch_name;
}

enum llm_arch llama_model_loader::get_arch() const {
    return llm_kv.arch;
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    auto pos = weights_map.find(name);
    if (pos != weights_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const auto * weight = get_weight(name);
    if (!weight) {
        return nullptr;
    }
    return weight->tensor;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const std::string & name) const {
    struct ggml_tensor * tensor = get_tensor_meta(name.c_str());
    if (!tensor) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }
    return tensor;
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(
        const std::string & name,
        const std::vector<int64_t> & ne,
        bool required,
        bool allow_reshape) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());

    if (cur == NULL) {
        if (!required) {
            return NULL;
        }
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }

    bool is_ok = true;

    if (allow_reshape) {
        // check total number of elements only
        const int64_t ncur = ggml_nelements(cur);
        int64_t nexp = 1;
        for (size_t i = 0; i < ne.size(); ++i) {
            nexp *= ne[i];
        }
        if (ncur != nexp) {
            is_ok = false;
        }
    } else {
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if ((i < ne.size() && ne[i] != cur->ne[i]) || (i >= ne.size() && cur->ne[i] != 1)) {
                is_ok = false;
                break;
            }
        }
    }

    if (!is_ok) {
        throw std::runtime_error(
                format("%s: tensor '%s' has wrong shape; expected %s, got %s",
                    __func__, name.c_str(),
                    llama_format_tensor_shape(ne).c_str(),
                    llama_format_tensor_shape(cur).c_str()));
    }

    return cur;
}

// checks if the weight tensor can be used with the specified buffer type and device
static bool weight_buft_supported(const llama_hparams & hparams, ggml_tensor * w, ggml_op op, ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev) {
    GGML_ASSERT(w != nullptr);

    if (op == GGML_OP_NONE) {
        return true;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error(format("failed to create ggml context"));
    }
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * op_tensor = nullptr;

    switch (op) {
        case GGML_OP_GET_ROWS:
            {
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_get_rows(ctx, w, b);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], 512, w->ne[2], w->ne[3]);
                op_tensor = ggml_mul_mat(ctx, w, b);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                const int n_expert_used = hparams.n_expert_used;
                GGML_ASSERT(n_expert_used > 0);
                ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_expert_used, 512);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 512);
                op_tensor = ggml_mul_mat_id(ctx, w, b, ids);
            } break;
        case GGML_OP_ADD:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_add(ctx, a, w);
            } break;
        case GGML_OP_ADD_ID:
            {
                const int n_expert_used = hparams.n_expert_used;
                GGML_ASSERT(n_expert_used > 0);
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_expert_used, 512);
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 512);
                op_tensor = ggml_add_id(ctx, a, w, c);
            } break;
        case GGML_OP_MUL:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_mul(ctx, a, w);
            } break;
        case GGML_OP_DIV:
            {
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w->ne[0]);
                op_tensor = ggml_div(ctx, a, w);
            } break;
        case GGML_OP_ROPE:
            {
                const int n_embd_head = hparams.n_embd_head_v();
                const int n_head = hparams.n_head();
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_head, n_head, 512);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_rope_ext(
                    ctx, a, b, w,
                    0, 0, 0, 0, 0,
                    0, 0, 0, 0
                );

            } break;
        case GGML_OP_SSM_CONV:
            {
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0] - 1 + n_seq_tokens, w->ne[1], n_seqs);
                op_tensor = ggml_ssm_conv(ctx, conv_x, w);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                // w is ssm_a, which is used to distinguish Mamba-1 and Mamba-2
                const int64_t d_state      = w->ne[0] == 1 ? hparams.ssm_d_state : w->ne[0];
                const int64_t n_head       = w->ne[1];
                const int64_t head_dim     = hparams.ssm_d_inner / n_head;
                const int64_t n_group      = hparams.ssm_n_group ? hparams.ssm_n_group : 1;
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, n_seqs);
                ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * C   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                op_tensor = ggml_ssm_scan(ctx, s, x, dt, w, B, C, ids, /*K=*/1);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                // FIXME
                const int64_t S = 123;
                const int64_t H = 123;
                const int64_t n_tokens = 123;
                const int64_t n_seqs = 123;
                ggml_tensor  * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * tf = w;
                ggml_tensor  * td = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, n_seqs, S, H);
                op_tensor = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, state);
            } break;
        case GGML_OP_IM2COL:
            {
                const int n_embd_inp = hparams.n_embd_inp();
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd_inp, w->ne[1], 1, 1);
                op_tensor = ggml_im2col(ctx, w, b, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            } break;
        case GGML_OP_SCALE:
            {
                op_tensor = ggml_scale(ctx, w, 1.0f);
            } break;
        default:
            GGML_ABORT("%s: missing test for op %s for tensor %s", __func__, ggml_op_name(op), w->name);
    }

    // create a temporary dummy buffer for the weight so that supports_op can check the buffer type
    GGML_ASSERT(w->buffer == nullptr);
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);
    ggml_backend_buffer_free(w->buffer);
    w->buffer = nullptr;

    return op_supported;
}

// find the first buffer type in the list that can use the tensor
static ggml_backend_buffer_type_t select_weight_buft(const llama_hparams & hparams, ggml_tensor * tensor, ggml_op op, const buft_list_t * buft_list) {
    GGML_ASSERT(!buft_list->empty());
    for (const auto & cur : *buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (weight_buft_supported(hparams, tensor, op, cur_buft, cur_dev)) {
            return cur_buft;
        }
    }

    return nullptr;
}

// LLAMA_PLE_PINNED=1 (default off): the GPU backend's mapped-host buft, or nullptr.
// Looked up through the backend registry so libllama does not link the GPU backend.
static ggml_backend_buffer_type_t llama_ple_pinned_buft(const buft_list_t * buft_list) {
    const char * env = getenv("LLAMA_PLE_PINNED");
    if (!env || strcmp(env, "1") != 0 || !buft_list) {
        return nullptr;
    }
    for (const auto & cur : *buft_list) {
        if (!cur.first || ggml_backend_buft_is_host(cur.second)) {
            continue;
        }
        auto * reg = ggml_backend_dev_backend_reg(cur.first);
        if (!reg) {
            continue; // the meta device of LLAMA_SPLIT_MODE_TENSOR
        }
        auto * get_buft = (ggml_backend_buffer_type_t (*)(void))
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mapped_host_buffer_type");
        ggml_backend_buffer_type_t buft = get_buft ? get_buft() : nullptr;
        if (buft && ggml_backend_dev_supports_buft(cur.first, buft)) {
            return buft;
        }
    }
    LLAMA_LOG_WARN("llama_model_loader: LLAMA_PLE_PINNED=1 ignored: no offload device with a mapped host buffer type\n");
    return nullptr;
}

// declared in llama-model.h, which this file does not include
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);

struct ggml_tensor * llama_model_loader::borrow_shared_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne) {
    // checked first so no other tensor in any model pays a metadata lookup
    if (tn.tensor != LLM_TENSOR_TOKEN_EMBD && tn.tensor != LLM_TENSOR_OUTPUT && tn.tensor != LLM_TENSOR_OUTPUT_NORM) {
        return nullptr;
    }

    if (shared_target_tensors < 0) {
        bool shared = false;
        get_key(LLM_KV_NEXTN_SHARED_TARGET_TENSORS, shared, false);
        shared_target_tensors = shared ? 1 : 0;
    }
    if (shared_target_tensors == 0) {
        return nullptr;
    }

    const std::string name = tn.str();
    if (get_weight(name.c_str()) != nullptr) {
        return nullptr;
    }

    if (model_shared == nullptr) {
        throw std::runtime_error(format("%s: this model is a draft head without its own '%s'; "
                    "load it as a draft of its target model, not on its own", __func__, name.c_str()));
    }

    ggml_tensor * src = nullptr;
    for (const auto & [n, t] : llama_internal_get_tensor_map(model_shared)) {
        if (n == name) {
            src = t;
            break;
        }
    }
    if (src == nullptr) {
        throw std::runtime_error(format("%s: draft needs tensor '%s' from the target, which does not have it",
                    __func__, name.c_str()));
    }

    // used directly, so the shapes must agree exactly
    size_t dim = 0;
    for (const int64_t n : ne) {
        if (dim >= GGML_MAX_DIMS || src->ne[dim] != n) {
            throw std::runtime_error(format("%s: draft and target disagree on '%s': target has %s, draft wants %s",
                        __func__, name.c_str(), llama_format_tensor_shape(src).c_str(), llama_format_tensor_shape(ne).c_str()));
        }
        dim++;
    }
    for (; dim < GGML_MAX_DIMS; dim++) {
        if (src->ne[dim] != 1) {
            throw std::runtime_error(format("%s: draft and target disagree on '%s': target has %s, draft wants %s",
                        __func__, name.c_str(), llama_format_tensor_shape(src).c_str(), llama_format_tensor_shape(ne).c_str()));
        }
    }

    LLAMA_LOG_INFO("%s: tensor %s taken from the target model\n", __func__, name.c_str());

    // an EXL3 tensor brings its Hadamard vectors & companion metadata along (the draft's graph attaches them)
    if (ggml_type_is_exl3(src->type)) {
        const auto it_meta = model_shared->exl3_meta.find(src);
        if (it_meta != model_shared->exl3_meta.end()) {
            exl3_aux[src] = it_meta->second;
        } else {
            const auto it = model_shared->exl3_aux.find(src);
            if (it == model_shared->exl3_aux.end()) {
                throw std::runtime_error(format("%s: target's EXL3 tensor '%s' has no suh/svh", __func__, name.c_str()));
            }
            exl3_aux[src] = {
                it->second.suh,
                it->second.svh,
                uint16_t(ggml_exl3_bits(src->type) * 16),
                uint8_t(ggml_exl3_codebook(src->type)),
                16u,
                it->second.svh != nullptr,
                false,
            };
        }
    }

    // not counted in n_created/size_data: not in this file, neither allocated nor freed here
    return src;
}

struct ggml_tensor * llama_model_loader::create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // one ggml context per buffer type
            int max_n_tensors = n_tensors;
            max_n_tensors += 1;                   // duplicated output tensor
            max_n_tensors += hparams.n_layer()*2; // duplicated rope freq tensors
            if (files.empty()) {
                max_n_tensors += hparams.n_layer()*256; // this should be well above what any model actually uses
            }
            const size_t ctx_size = ggml_tensor_overhead()*max_n_tensors;

            ggml_init_params params = {
                /*.mem_size   =*/ ctx_size,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error(format("failed to create ggml context"));
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }
        return it->second.get();
    };

    bool is_ple_pinned = false;

    auto buft_for_tensor = [&](ggml_tensor * t_meta) -> ggml_backend_buffer_type_t {
        if (!t_meta) {
            if (flags & TENSOR_NOT_REQUIRED) {
                return nullptr;
            }
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }

        // some models use the token embedding tensor as the output, but since these are used in different layers and with different ops
        // the tensor is duplicated
        // to handle this, we check if the tensor is duplicated, and if so, we assume that it is being loaded as the output tensor
        llm_tensor tn_tensor = tn.tensor;
        if (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & TENSOR_DUPLICATED)) {
            tn_tensor = LLM_TENSOR_OUTPUT;
        }

        llm_tensor_info info;
        try {
            info = llm_tensor_info_for(tn_tensor);
        } catch (const std::out_of_range & e) {
            throw std::runtime_error(format("missing tensor info mapping for %s", tn.str().c_str()));
        }

        // skip unused tensors
        if (info.op == GGML_OP_NONE || (flags & TENSOR_SKIP)) {
            const size_t nbytes = ggml_nbytes(t_meta);
            LLAMA_LOG_WARN("model has unused tensor %s (size = %zu bytes) -- ignoring\n", tn.str().c_str(), nbytes);

            size_data -= nbytes;
            n_created++;
            if (ggml_type_is_exl3(t_meta->type)) {
                skip_exl3_aux(t_meta);
            }

            return nullptr;
        }

        // tensors with "bias" suffix are always used with GGML_OP_ADD or GGML_OP_ADD_ID
        ggml_op op;
        bool bias = tn.suffix != nullptr && strcmp(tn.suffix, "bias") == 0;
        if (bias) {
            if (info.op == GGML_OP_MUL_MAT_ID) {
                op = GGML_OP_ADD_ID;
            } else {
                op = GGML_OP_ADD;
            }
        } else {
            op = info.op;
        }

        // sanity checks
        if (info.layer == LLM_TENSOR_LAYER_INPUT || info.layer == LLM_TENSOR_LAYER_OUTPUT) {
            if (tn.bid != -1) {
                GGML_ABORT("input/output layer tensor %s used with a layer number", tn.str().c_str());
            }
        } else {
            if (tn.bid == -1) {
                GGML_ABORT("repeating layer tensor %s used without a layer number", tn.str().c_str());
            }
        }

        // select the buffer type for this tensor
        const buft_list_t * buft_list;
        switch (info.layer) {
            case LLM_TENSOR_LAYER_INPUT:
                buft_list = buft_list_input;
                break;
            case LLM_TENSOR_LAYER_OUTPUT:
                buft_list = buft_list_output;
                break;
            case LLM_TENSOR_LAYER_REPEATING:
                GGML_ASSERT(buft_list_layer != nullptr);
                buft_list = buft_list_layer;
                break;
            default:
                GGML_ABORT("invalid layer %d for tensor %s", info.layer, tn.str().c_str());
        }

        ggml_backend_buffer_type_t buft = nullptr;

        // check overrides
        if (tensor_buft_overrides) {
            std::string tensor_name = tn.str();
            for (const auto * overrides = tensor_buft_overrides; overrides->pattern != nullptr; ++overrides) {
                std::regex pattern(overrides->pattern);
                if (std::regex_search(tensor_name, pattern)) {
                    if (overrides->buft == ggml_backend_cpu_buffer_type()) {
                        // when overriding to a CPU buffer, consider the extra buffer types
                        buft = select_weight_buft(hparams, t_meta, op, buft_list_cpu);
                        if (use_mmap) {
                            static std::once_flag once;
                            std::call_once(once, [] {
                                LLAMA_LOG_WARN("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --no-mmap for better performance\n");
                            });
                        }
                    } else {
                        buft = overrides->buft;
                    }

                    LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
                            tensor_name.c_str(),
                            ggml_nbytes(t_meta) / 1024 / 1024, ggml_type_name(t_meta->type),
                            ggml_backend_buft_name(buft));
                    break;
                }
            }
        }

        // takes precedence over the HBM auto-offload below; explicit tensor overrides still win.
        // The mapped buft is not any device's host buft, so the mmap rewrite below leaves it alone.
        if (!buft && tn.tensor == LLM_TENSOR_PER_LAYER_TOKEN_EMBD && tn.str() == "per_layer_token_embd.weight" &&
                (t_meta->type == GGML_TYPE_IQ4_NL || t_meta->type == GGML_TYPE_BF16)) {
            buft = llama_ple_pinned_buft(buft_list_output);
            if (buft) {
                is_ple_pinned = true;
                LLAMA_LOG_INFO("llama_model_loader: LLAMA_PLE_PINNED=1: placing %s (%zu MiB %s) in %s (pinned host memory, copied eagerly)\n",
                        tn.str().c_str(), ggml_nbytes(t_meta) / 1024 / 1024, ggml_type_name(t_meta->type),
                        ggml_backend_buft_name(buft));
            }
        }

        if (!buft && tn.tensor == LLM_TENSOR_PER_LAYER_TOKEN_EMBD && t_meta->type == GGML_TYPE_IQ4_NL) {
            const char * ple_gpu_env = getenv("LLAMA_PLE_GPU");
            const bool allow_ple_gpu = !ple_gpu_env || strcmp(ple_gpu_env, "0") != 0;
            if (allow_ple_gpu) {
                size_t total_model_bytes = 0;
                for (const auto & kv : weights_map) {
                    if (kv.second.tensor) {
                        total_model_bytes += ggml_nbytes(kv.second.tensor);
                    }
                }
                constexpr size_t kv_headroom_bytes = 8ull * 1024 * 1024 * 1024;
                if (buft_list_output) {
                    for (const auto & cur : *buft_list_output) {
                        ggml_backend_dev_t cur_dev = cur.first;
                        ggml_backend_buffer_type_t cand = cur.second;
                        if (ggml_backend_buft_is_host(cand) || !weight_buft_supported(hparams, t_meta, op, cand, cur_dev)) {
                            continue;
                        }
                        if (cur_dev) {
                            size_t free_mem = 0, total_mem = 0;
                            ggml_backend_dev_memory(cur_dev, &free_mem, &total_mem);
                            if (free_mem >= total_model_bytes + kv_headroom_bytes) {
                                buft = cand;
                                LLAMA_LOG_INFO("llama_model_loader: auto-offloading %s (%zu MiB IQ4_NL) to %s (free VRAM %zu MiB >= model %zu MiB + 8192 MiB)\n",
                                        tn.str().c_str(), ggml_nbytes(t_meta) / 1024 / 1024,
                                        ggml_backend_buft_name(buft), free_mem / 1024 / 1024, total_model_bytes / 1024 / 1024);
                                break;
                            }
                        }
                    }
                }
            }
            if (!buft) {
                buft = select_weight_buft(hparams, t_meta, op, buft_list_cpu);
            }
        }

        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, op, buft_list);
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }

        // avoid using a host buffer when using mmap
        auto * buft_dev = ggml_backend_buft_get_device(buft);
        if (use_mmap && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev)) {
            auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu_dev) {
                throw std::runtime_error("no CPU backend found");
            }
            buft = ggml_backend_dev_buffer_type(cpu_dev);
        }

        if (buft != buft_list->front().second) {
            if (n_tensors_moved == 0) {
                first_tensor_moved_name = t_meta->name;
                first_tensor_moved_type_name = ggml_type_name(t_meta->type);
                first_moved_from_buft = buft_list->front().second;
                first_moved_to_buft   = buft;
            }
            n_tensors_moved++;
        }

        return buft;
    };

    if (files.empty()) {
        if (flags & TENSOR_SKIP_IF_VIRTUAL) {
            return nullptr;
        }
        ggml_type type = GGML_TYPE_F32;
        const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
        if (tid != -1) {
            type = gguf_get_tensor_type(metadata, tid);
        }

        // for tensors that are not required some of the dimensions can be invalid:
        if (flags & TENSOR_NOT_REQUIRED) {
            for (size_t dim = 0; dim < ne.size(); dim++) {
                if (ne.begin()[dim] <= 0) {
                    return nullptr;
                }
            }
        }

        ggml_tensor t_meta;
        memset(&t_meta, 0, sizeof(ggml_tensor));
        t_meta.type = type;
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            GGML_ASSERT(t_meta.ne[dim] >= 1);
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.nb[dim-1]*t_meta.ne[dim-1];
            }
            GGML_ASSERT(t_meta.nb[dim] >= 1);
        }
        ggml_set_name(&t_meta, tn.str().c_str());

        ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
        GGML_ASSERT(buft != nullptr);
        ggml_context * ctx = ctx_for_buft(buft);
        ggml_tensor * ret = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(ret, tn.str().c_str());
        return ret;
    }

    // must precede check_tensor_dims, and must win over the arch fallback that ties output to token_embd
    if (ggml_tensor * shared = borrow_shared_tensor(tn, ne)) {
        return shared;
    }

    LLAMA_LOG_DEBUG("%s: loading tensor %s\n", __func__, tn.str().c_str());
    const struct ggml_tensor * cur = check_tensor_dims(tn.str(), ne, !(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);
    if (cur == NULL) {
        return NULL;
    }

    ggml_tensor t_meta = *cur;
    if (flags & TENSOR_ALLOW_RESHAPE) {
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(t_meta.type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(t_meta.type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.ne[dim-1]*t_meta.nb[dim-1];
            }
        }
    }

    GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur));

    ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
    if (buft == nullptr) {
        return nullptr;
    }

    if ((flags & TENSOR_READ_LAZY) && use_mmap && !is_ple_pinned && ggml_backend_buft_is_host(buft) && tensor_read_lazy != LLAMA_TENSOR_READ_LAZY_OFF) {
        // in auto mode, small tensors are cheap enough to keep resident
        constexpr size_t auto_lazy_min_size = 4ull * 1024 * 1024 * 1024;
        if (tensor_read_lazy == LLAMA_TENSOR_READ_LAZY_ON || ggml_nbytes(cur) > auto_lazy_min_size) {
            const auto & w = require_weight(tn.str().c_str());
            lazy_tensor_ranges[w.idx].emplace_back(w.offs, w.offs + ggml_nbytes(cur));

            LLAMA_LOG_INFO("%s: tensor %s (size = %zu MiB) lazy read enabled\n",
                    __func__, tn.str().c_str(), ggml_nbytes(cur)/1024/1024);
        }
    }

    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one
    if (flags & TENSOR_DUPLICATED) {
        ggml_tensor * t = ggml_get_tensor(ctx, tn.str().c_str());
        if (t) {
            return t;
        }
    }

    const bool duplicated = flags & TENSOR_DUPLICATED;

    struct ggml_tensor * tensor = ggml_dup_tensor(ctx, &t_meta);
    ggml_set_name(tensor, ggml_get_name(&t_meta));

    if (duplicated) {
        size_data += ggml_nbytes(&t_meta);
    } else {
        n_created++;
        if (ggml_type_is_exl3(tensor->type)) {
            create_exl3_aux(ctx, tensor);
        }
    }

    return tensor;
}

static std::string llama_exl3_base_name(const char * weight_name) {
    std::string base = weight_name;
    const std::string w = ".weight";
    if (base.size() > w.size() && base.compare(base.size() - w.size(), w.size(), w) == 0) {
        base.resize(base.size() - w.size());
    }
    return base;
}

static std::string llama_exl3_aux_name(const char * weight_name, const char * suffix) {
    return llama_exl3_base_name(weight_name) + "." + suffix;
}

static bool llama_exl3_valid_sha256_hex(const std::string & s) {
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

static int llama_exl3_parse_codebook_str(const std::string & s, const char * key) {
    if (s == "mul1") {
        return 0;
    }
    if (s == "mcg") {
        return 1;
    }
    throw std::runtime_error(format("EXL3 %s='%s' unsupported (expected 'mul1' or 'mcg')", key, s.c_str()));
}

static bool llama_exl3_parse_out_scales_str(const std::string & s, const char * key) {
    if (s == "svh") {
        return true;
    }
    if (s == "none") {
        return false;
    }
    throw std::runtime_error(format("EXL3 %s='%s' unsupported (expected 'svh' or 'none')", key, s.c_str()));
}

static bool llama_exl3_parse_layout_str(const std::string & s, const char * key) {
    if (s == "band8-v1") {
        return false;
    }
    if (s == "native-v1") {
        return true;
    }
    throw std::runtime_error(format("EXL3 %s='%s' unsupported (expected 'band8-v1' or 'native-v1')", key, s.c_str()));
}

static bool llama_exl3_read_gguf_u32(const struct gguf_context * ctx, const char * key, uint32_t & out) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) {
        return false;
    }
    switch (gguf_get_kv_type(ctx, kid)) {
        case GGUF_TYPE_UINT8:  out = gguf_get_val_u8(ctx, kid);  return true;
        case GGUF_TYPE_UINT16: out = gguf_get_val_u16(ctx, kid); return true;
        case GGUF_TYPE_UINT32: out = gguf_get_val_u32(ctx, kid); return true;
        case GGUF_TYPE_INT8: {
            const int8_t v = gguf_get_val_i8(ctx, kid);
            if (v < 0) throw std::runtime_error(format("EXL3 %s=%d must be non-negative", key, int(v)));
            out = uint32_t(v);
            return true;
        }
        case GGUF_TYPE_INT16: {
            const int16_t v = gguf_get_val_i16(ctx, kid);
            if (v < 0) throw std::runtime_error(format("EXL3 %s=%d must be non-negative", key, int(v)));
            out = uint32_t(v);
            return true;
        }
        case GGUF_TYPE_INT32: {
            const int32_t v = gguf_get_val_i32(ctx, kid);
            if (v < 0) throw std::runtime_error(format("EXL3 %s=%" PRId32 " must be non-negative", key, v));
            out = uint32_t(v);
            return true;
        }
        case GGUF_TYPE_UINT64: {
            const uint64_t v = gguf_get_val_u64(ctx, kid);
            if (v > 0xFFFFFFFFull) throw std::runtime_error(format("EXL3 %s=%" PRIu64 " out of uint32 range", key, v));
            out = uint32_t(v);
            return true;
        }
        case GGUF_TYPE_INT64: {
            const int64_t v = gguf_get_val_i64(ctx, kid);
            if (v < 0 || v > 0xFFFFFFFFll) throw std::runtime_error(format("EXL3 %s=%" PRId64 " out of uint32 range", key, v));
            out = uint32_t(v);
            return true;
        }
        default:
            throw std::runtime_error(format("EXL3 %s has non-integer GGUF KV type", key));
    }
}

static bool llama_exl3_read_gguf_str(const struct gguf_context * ctx, const char * key, std::string & out) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) {
        return false;
    }
    if (gguf_get_kv_type(ctx, kid) != GGUF_TYPE_STRING) {
        throw std::runtime_error(format("EXL3 %s must be a GGUF string", key));
    }
    out = gguf_get_val_str(ctx, kid);
    return true;
}

llama_exl3_file_meta llama_exl3_parse_gguf_meta(const struct gguf_context * ctx) {
    if (!ctx) {
        throw std::runtime_error("EXL3 metadata parse: null gguf_context");
    }
    llama_exl3_file_meta meta{};

    // exl3.layout (required: "band8-v1" | "native-v1")
    std::string layout;
    if (!llama_exl3_read_gguf_str(ctx, "exl3.layout", layout)) {
        throw std::runtime_error("EXL3 metadata missing required key 'exl3.layout' (expected 'band8-v1' or 'native-v1')");
    }
    meta.layout_native = llama_exl3_parse_layout_str(layout, "exl3.layout");
    meta.layout        = layout;

    // exl3.codebook (optional; if present: "mul1" | "mcg")
    std::string cb_str;
    if (llama_exl3_read_gguf_str(ctx, "exl3.codebook", cb_str)) {
        meta.codebook = llama_exl3_parse_codebook_str(cb_str, "exl3.codebook");
    }

    // exl3.window (optional, default 16; fail-closed if < 8 || > 16; Sushi-3bpw = 14, NOT 15)
    uint32_t win = 16;
    if (llama_exl3_read_gguf_u32(ctx, "exl3.window", win)) {
        if (!llama_exl3_valid_window(win)) {
            throw std::runtime_error(format("EXL3 exl3.window=%u out of range [8, 16]", win));
        }
        meta.window = static_cast<uint8_t>(win);
    }

    // exl3.n_halfwords (optional, default 0 -> derive 16*bits per tensor; fail-closed if invalid)
    uint32_t n_hw = 0;
    if (llama_exl3_read_gguf_u32(ctx, "exl3.n_halfwords", n_hw)) {
        if (!llama_exl3_valid_n_halfwords(n_hw)) {
            throw std::runtime_error(format("EXL3 exl3.n_halfwords=%u invalid (expected even in [32, 64] or 16*k in [16, 128])", n_hw));
        }
        meta.n_halfwords = static_cast<uint16_t>(n_hw);
    }

    // exl3.out_scales (optional, default "svh"; "svh" | "none")
    std::string out_scales;
    if (llama_exl3_read_gguf_str(ctx, "exl3.out_scales", out_scales)) {
        meta.has_svh = llama_exl3_parse_out_scales_str(out_scales, "exl3.out_scales");
    }

    // exl3.imatrix_sha256 (optional provenance: 64 lowercase hex chars if non-empty)
    std::string imatrix;
    if (llama_exl3_read_gguf_str(ctx, "exl3.imatrix_sha256", imatrix) && !imatrix.empty()) {
        if (!llama_exl3_valid_sha256_hex(imatrix)) {
            throw std::runtime_error(format("EXL3 exl3.imatrix_sha256='%s' is not a valid 64-char lowercase SHA-256 hex digest", imatrix.c_str()));
        }
        meta.imatrix_sha256 = imatrix;
    }

    meta.checked = true;
    return meta;
}

static bool llama_exl3_parse_u32_strict(const std::string & s, uint32_t & out) {
    if (s.empty()) {
        return false;
    }
    uint64_t val = 0;
    for (char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
        val = val * 10u + uint64_t(c - '0');
        if (val > 0xFFFFFFFFull) {
            return false;
        }
    }
    out = static_cast<uint32_t>(val);
    return true;
}

static bool llama_exl3_parse_k_str(const std::string & s, uint16_t & out_nhw) {
    if (s.empty()) {
        return false;
    }
    char * end = nullptr;
    const double k = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(k) || k <= 0.0) {
        return false;
    }
    const double raw = k * 16.0;
    const double rnd = std::round(raw);
    if (std::fabs(raw - rnd) > 1e-6 || rnd < 16.0 || rnd > 128.0) {
        return false;
    }
    const uint32_t nhw = static_cast<uint32_t>(rnd);
    if (!llama_exl3_valid_n_halfwords(nhw)) {
        return false;
    }
    out_nhw = static_cast<uint16_t>(nhw);
    return true;
}

llama_exl3_file_meta llama_exl3_parse_safetensors_meta(
        const std::string & header_json,
        uint16_t            tensor_n_halfwords) {
    struct JsonScanner {
        const std::string & s;
        size_t p = 0;
        void ws() {
            while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) {
                ++p;
            }
        }
        char peek() {
            ws();
            if (p >= s.size()) {
                throw std::runtime_error("EXL3 safetensors header: unexpected JSON EOF");
            }
            return s[p];
        }
        void expect(char ch) {
            if (peek() != ch) {
                throw std::runtime_error(format("EXL3 safetensors header: expected '%c'", ch));
            }
            ++p;
        }
        std::string str() {
            expect('"');
            std::string out;
            while (p < s.size() && s[p] != '"') {
                if (s[p] == '\\') {
                    ++p;
                    if (p >= s.size()) {
                        throw std::runtime_error("EXL3 safetensors header: truncated JSON string escape");
                    }
                    out.push_back(s[p++]);
                } else {
                    out.push_back(s[p++]);
                }
            }
            expect('"');
            return out;
        }
        void skip_value() {
            const char c = peek();
            if (c == '"') {
                str();
            } else if (c == '{') {
                expect('{');
                if (peek() != '}') {
                    for (;;) {
                        str();
                        expect(':');
                        skip_value();
                        if (peek() == ',') {
                            expect(',');
                            continue;
                        }
                        break;
                    }
                }
                expect('}');
            } else if (c == '[') {
                expect('[');
                if (peek() != ']') {
                    for (;;) {
                        skip_value();
                        if (peek() == ',') {
                            expect(',');
                            continue;
                        }
                        break;
                    }
                }
                expect(']');
            } else {
                const size_t start = p;
                while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
                       !std::isspace(static_cast<unsigned char>(s[p]))) {
                    ++p;
                }
                if (p == start) {
                    throw std::runtime_error("EXL3 safetensors header: invalid JSON token");
                }
            }
        }
    };

    std::map<std::string, std::string> md;
    JsonScanner sc { header_json, 0 };
    sc.expect('{');
    if (sc.peek() != '}') {
        for (;;) {
            const std::string key = sc.str();
            sc.expect(':');
            if (key == "__metadata__") {
                sc.expect('{');
                if (sc.peek() != '}') {
                    for (;;) {
                        const std::string mk = sc.str();
                        sc.expect(':');
                        const std::string mv = sc.str();
                        md[mk] = mv;
                        if (sc.peek() == ',') {
                            sc.expect(',');
                            continue;
                        }
                        break;
                    }
                }
                sc.expect('}');
            } else {
                sc.skip_value();
            }
            if (sc.peek() == ',') {
                sc.expect(',');
                continue;
            }
            break;
        }
    }
    sc.expect('}');

    llama_exl3_file_meta meta{};
    meta.layout        = "native-v1";
    meta.layout_native = true;
    meta.codebook      = 0; // safetensors EXL3 fixtures default to mul1 when __metadata__.codebook is omitted
    meta.window        = 16;
    meta.has_svh       = true;

    auto find_md = [&](const char * short_key, const char * prefixed_key, std::string & val) -> bool {
        auto it = md.find(prefixed_key);
        if (it != md.end()) {
            val = it->second;
            return true;
        }
        it = md.find(short_key);
        if (it != md.end()) {
            val = it->second;
            return true;
        }
        return false;
    };

    std::string val;
    if (find_md("layout", "exl3.layout", val)) {
        meta.layout_native = llama_exl3_parse_layout_str(val, "safetensors.__metadata__.layout");
        meta.layout        = val;
    }
    if (find_md("codebook", "exl3.codebook", val)) {
        meta.codebook = llama_exl3_parse_codebook_str(val, "safetensors.__metadata__.codebook");
    }
    if (find_md("window", "exl3.window", val)) {
        uint32_t win = 0;
        if (!llama_exl3_parse_u32_strict(val, win) || !llama_exl3_valid_window(win)) {
            throw std::runtime_error(format("EXL3 safetensors __metadata__.window='%s' invalid (expected integer in [8, 16])", val.c_str()));
        }
        meta.window = static_cast<uint8_t>(win);
    }
    uint16_t nhw_from_key = 0;
    if (find_md("n_halfwords", "exl3.n_halfwords", val)) {
        uint32_t nhw = 0;
        if (!llama_exl3_parse_u32_strict(val, nhw) || !llama_exl3_valid_n_halfwords(nhw)) {
            throw std::runtime_error(format("EXL3 safetensors __metadata__.n_halfwords='%s' invalid", val.c_str()));
        }
        nhw_from_key = static_cast<uint16_t>(nhw);
    }
    if (find_md("k", "exl3.k", val)) {
        uint16_t nhw_from_k = 0;
        if (!llama_exl3_parse_k_str(val, nhw_from_k)) {
            throw std::runtime_error(format("EXL3 safetensors __metadata__.k='%s' invalid", val.c_str()));
        }
        if (nhw_from_key != 0 && nhw_from_key != nhw_from_k) {
            throw std::runtime_error(format("EXL3 safetensors __metadata__ k='%s' (n_hw=%u) conflicts with n_halfwords=%u",
                                            val.c_str(), unsigned(nhw_from_k), unsigned(nhw_from_key)));
        }
        nhw_from_key = nhw_from_k;
    }
    if (tensor_n_halfwords != 0) {
        if (!llama_exl3_valid_n_halfwords(tensor_n_halfwords)) {
            throw std::runtime_error(format("EXL3 safetensors trellis n_halfwords=%u invalid", unsigned(tensor_n_halfwords)));
        }
        if (nhw_from_key != 0 && nhw_from_key != tensor_n_halfwords) {
            throw std::runtime_error(format("EXL3 safetensors __metadata__ n_halfwords=%u conflicts with trellis shape n_halfwords=%u",
                                            unsigned(nhw_from_key), unsigned(tensor_n_halfwords)));
        }
        meta.n_halfwords = tensor_n_halfwords;
    } else {
        meta.n_halfwords = nhw_from_key;
    }
    if (find_md("out_scales", "exl3.out_scales", val)) {
        meta.has_svh = llama_exl3_parse_out_scales_str(val, "safetensors.__metadata__.out_scales");
    }
    if (find_md("imatrix_sha256", "exl3.imatrix_sha256", val) && !val.empty()) {
        if (!llama_exl3_valid_sha256_hex(val)) {
            throw std::runtime_error(format("EXL3 safetensors __metadata__.imatrix_sha256='%s' invalid", val.c_str()));
        }
        meta.imatrix_sha256 = val;
    }

    meta.checked = true;
    return meta;
}

void llama_exl3_validate_gate_up_pair(
        const char *                   gate_name,
        const llama_exl3_tensor_meta & gate_meta,
        const char *                   up_name,
        const llama_exl3_tensor_meta & up_meta) {
    if (gate_meta.n_halfwords != up_meta.n_halfwords ||
        gate_meta.codebook    != up_meta.codebook    ||
        gate_meta.window      != up_meta.window      ||
        gate_meta.has_svh     != up_meta.has_svh) {
        throw std::runtime_error(format(
            "Exl3GateUpRateMismatch: '%s' (n_halfwords=%u, codebook=%u, window=%u, has_svh=%d) "
            "vs '%s' (n_halfwords=%u, codebook=%u, window=%u, has_svh=%d)",
            gate_name, unsigned(gate_meta.n_halfwords), unsigned(gate_meta.codebook), unsigned(gate_meta.window), int(gate_meta.has_svh),
            up_name,   unsigned(up_meta.n_halfwords),   unsigned(up_meta.codebook),   unsigned(up_meta.window),   int(up_meta.has_svh)));
    }
}

static std::string llama_exl3_gate_up_pair_key(const std::string & base) {
    auto match_suffix = [&](const char * suffix, const char * kind, std::string & out) -> bool {
        const size_t slen = std::strlen(suffix);
        if (base == suffix) {
            out = std::string(kind) + ":";
            return true;
        }
        if (base.size() > slen && base[base.size() - slen - 1] == '.' &&
            base.compare(base.size() - slen, slen, suffix) == 0) {
            out = std::string(kind) + ":" + base.substr(0, base.size() - slen - 1);
            return true;
        }
        return false;
    };
    std::string key;
    if (match_suffix("ffn_gate_exps", "exps", key) || match_suffix("ffn_up_exps", "exps", key) ||
        match_suffix("ffn_gate", "dense", key)     || match_suffix("ffn_up", "dense", key)) {
        return key;
    }
    return {};
}

void llama_model_loader::create_exl3_aux(ggml_context * ctx, ggml_tensor * w) {
    if (!exl3_file_meta.checked) {
        // The trellis byte order and companion decode parameters are file-level properties
        // (EXL3-CPU-DESIGN.md s.1; EXL3-5 / Sushi-3bpw k=3, mcg, w14, svh).
        exl3_file_meta = llama_exl3_parse_gguf_meta(metadata);
    }
    if (w->ne[0] % 128 || w->ne[1] % 128 || w->ne[3] != 1) {
        throw std::runtime_error(format("EXL3 tensor %s: dims [%" PRId64 ", %" PRId64 "] not multiples of 128", w->name, w->ne[0], w->ne[1]));
    }

    const std::string base = llama_exl3_base_name(w->name);
    const int type_bits    = ggml_exl3_bits(w->type);
    const int type_cb      = ggml_exl3_codebook(w->type);

    // Resolve per-tensor overrides if present, else fall back to validated file-level metadata.
    int resolved_cb = exl3_file_meta.codebook;
    std::string tmp_str;
    const std::string k_cb = base + ".exl3.codebook";
    if (llama_exl3_read_gguf_str(metadata, k_cb.c_str(), tmp_str)) {
        resolved_cb = llama_exl3_parse_codebook_str(tmp_str, k_cb.c_str());
    }
    if (resolved_cb >= 0 && resolved_cb != type_cb) {
        throw std::runtime_error(format("EXL3 tensor %s: metadata codebook=%s conflicts with tensor type %s",
                                        w->name, resolved_cb ? "mcg" : "mul1", ggml_type_name(w->type)));
    }
    const uint8_t final_cb = static_cast<uint8_t>(type_cb);

    uint8_t final_win = exl3_file_meta.window;
    uint32_t tmp_u32 = 0;
    const std::string k_win = base + ".exl3.window";
    if (llama_exl3_read_gguf_u32(metadata, k_win.c_str(), tmp_u32)) {
        if (!llama_exl3_valid_window(tmp_u32)) {
            throw std::runtime_error(format("EXL3 tensor %s: %s=%u out of range [8, 16]", w->name, k_win.c_str(), tmp_u32));
        }
        final_win = static_cast<uint8_t>(tmp_u32);
    }

    uint16_t final_nhw = exl3_file_meta.n_halfwords;
    const std::string k_nhw = base + ".exl3.n_halfwords";
    if (llama_exl3_read_gguf_u32(metadata, k_nhw.c_str(), tmp_u32)) {
        if (!llama_exl3_valid_n_halfwords(tmp_u32)) {
            throw std::runtime_error(format("EXL3 tensor %s: %s=%u invalid", w->name, k_nhw.c_str(), tmp_u32));
        }
        final_nhw = static_cast<uint16_t>(tmp_u32);
    }
    if (final_nhw == 0) {
        final_nhw = static_cast<uint16_t>(type_bits * 16);
    }
    if (!llama_exl3_valid_n_halfwords(final_nhw) || int((final_nhw + 15u) / 16u) != type_bits) {
        throw std::runtime_error(format("EXL3 tensor %s: n_halfwords=%u incompatible with tensor type %s (bits=%d)",
                                        w->name, unsigned(final_nhw), ggml_type_name(w->type), type_bits));
    }

    bool final_has_svh = exl3_file_meta.has_svh;
    const std::string k_os = base + ".exl3.out_scales";
    if (llama_exl3_read_gguf_str(metadata, k_os.c_str(), tmp_str)) {
        final_has_svh = llama_exl3_parse_out_scales_str(tmp_str, k_os.c_str());
    }

    auto load_aux_vec = [&](const char * suffix, int64_t width) -> ggml_tensor * {
        const std::string name = llama_exl3_aux_name(w->name, suffix);
        const ggml_tensor * meta = get_tensor_meta(name.c_str());
        if (!meta) {
            throw std::runtime_error(format("EXL3 tensor %s has no %s", w->name, name.c_str()));
        }
        if (meta->type != GGML_TYPE_F16 || meta->ne[0] != width || meta->ne[1] != w->ne[2] || meta->ne[2] != 1 || meta->ne[3] != 1) {
            throw std::runtime_error(format("EXL3 aux %s: expected f16 [%" PRId64 ", %" PRId64 "]", name.c_str(), width, w->ne[2]));
        }
        ggml_tensor * t = ggml_dup_tensor(ctx, meta);
        ggml_set_name(t, name.c_str());
        n_created++;
        return t;
    };

    ggml_tensor * suh = load_aux_vec("exl3_suh", w->ne[0]);
    ggml_tensor * svh = nullptr;
    if (final_has_svh) {
        svh = load_aux_vec("exl3_svh", w->ne[1]);
    } else {
        const std::string svh_name = llama_exl3_aux_name(w->name, "exl3_svh");
        if (get_tensor_meta(svh_name.c_str()) != nullptr) {
            throw std::runtime_error(format("EXL3 tensor %s has unexpected %s while out_scales='none'", w->name, svh_name.c_str()));
        }
    }

    const llama_exl3_tensor_meta tmeta {
        suh,
        svh,
        final_nhw,
        final_cb,
        final_win,
        final_has_svh,
        exl3_file_meta.layout_native,
    };

    // Enforce paired gate/up EXL3 weights share identical (n_halfwords, codebook, window, has_svh).
    const std::string pair_key = llama_exl3_gate_up_pair_key(base);
    if (!pair_key.empty()) {
        const auto it = exl3_gate_up_pairs.find(pair_key);
        if (it != exl3_gate_up_pairs.end()) {
            llama_exl3_validate_gate_up_pair(it->second.first.c_str(), it->second.second, w->name, tmeta);
        } else {
            exl3_gate_up_pairs.emplace(pair_key, std::make_pair(std::string(w->name), tmeta));
        }
    }

    exl3_aux[w] = tmeta;
    w->op_params[LLAMA_EXL3_OP_PARAM_IDX] = llama_exl3_pack_op_param(
        final_nhw, final_win, final_cb, final_has_svh, exl3_file_meta.layout_native);
}

void llama_model_loader::skip_exl3_aux(const ggml_tensor * w_meta) {
    for (const char * suffix : { "exl3_suh", "exl3_svh" }) {
        const std::string name = llama_exl3_aux_name(w_meta->name, suffix);
        if (const ggml_tensor * meta = get_tensor_meta(name.c_str())) {
            size_data -= ggml_nbytes(meta);
            n_created++;
        }
    }
}

void llama_model_loader::done_getting_tensors(bool partial) const {
    if (n_created > n_tensors) {
        throw std::runtime_error(format("%s: too many tensors created; expected %d, got %d", __func__, n_tensors, n_created));
    }
    if (n_created < n_tensors) {
        if (!partial) {
            throw std::runtime_error(format("%s: wrong number of tensors; expected %d, got %d", __func__, n_tensors, n_created));
        }
        LLAMA_LOG_INFO("%s: partial load — used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n",
                __func__, n_created, n_tensors);
    }
    if (n_tensors_moved > 0) {
        LLAMA_LOG_DEBUG("%s: tensor '%s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n",
            __func__, first_tensor_moved_name.c_str(), first_tensor_moved_type_name.c_str(), n_tensors_moved - 1,
            ggml_backend_buft_name(first_moved_from_buft), ggml_backend_buft_name(first_moved_to_buft));
    }
}

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps) {
    if (use_mmap) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        for (uint32_t idx = 0; idx < files.size(); idx++) {
            const auto & file = files[idx];

            bool is_numa = false;

            auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (dev) {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                auto * is_numa_fn = (decltype(ggml_is_numa) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_is_numa");
                if (is_numa_fn) {
                    is_numa = is_numa_fn();
                }
            }

            const auto it_lazy = lazy_tensor_ranges.find(idx);
            static const llama_mmap::ranges no_lazy_ranges;

            std::unique_ptr<llama_mmap> mapping = std::make_unique<llama_mmap>(file.get(), prefetch ? -1 : 0, is_numa,
                    it_lazy != lazy_tensor_ranges.end() ? it_lazy->second : no_lazy_ranges);
            mmaps_used.emplace_back(mapping->size(), 0);
            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }
            mappings.emplace_back(std::move(mapping));
        }
    }

    // compute the total size of all tensors for progress reporting
    for (const auto & it : weights_map) {
        size_data += ggml_nbytes(it.second.tensor);
    }
}

void llama_model_loader::get_mapping_range(size_t * first, size_t * last, void ** addr, int idx, ggml_context * ctx) const {
    GGML_ASSERT(!mappings.empty());
    const auto & mapping = mappings.at(idx);

    *first = mapping->size();
    *last  = 0;
    *addr = mapping->addr();
    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        const auto * weight = get_weight(ggml_get_name(tensor));
        if (!weight || weight->idx != idx) {
            continue;
        }
        *first = std::min(*first, weight->offs);
        *last  = std::max(*last,  weight->offs + ggml_nbytes(tensor));
    }
}

void llama_model_loader::load_data_for(struct ggml_tensor * cur) const {
    const auto & w = require_weight(ggml_get_name(cur));

    if (use_mmap) {
        const auto & mapping = mappings.at(w.idx);
        if (cur->data == nullptr) {
            cur->data = (uint8_t *)mapping->addr() + w.offs;
        } else {
            memcpy(cur->data, (uint8_t *)mapping->addr() + w.offs, ggml_nbytes(cur));
        }
    } else {
        GGML_ASSERT(cur->data != nullptr);
        GGML_ASSERT(w.idx < files.size());
        const auto & file = files.at(w.idx);
        file->seek(w.offs, SEEK_SET);
        file->read_raw(cur->data, ggml_nbytes(cur));
    }

    if (check_tensors && !ggml_validate_row_data(cur->type, cur->data, ggml_nbytes(cur))) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
    }
}

// ---------------------------------------------------------------------------------------------
// Parallel tensor reader (fast CPU model loading, 2026-09-25)
//
// Without mmap, every tensor destined for a host (CPU) buffer used to be read with one
// seek + fread on the loading thread. On a big CPU model that is ~2 GB/s: one core doing the
// page-cache copy plus first-touch page faults of the destination. This reads those tensors
// concurrently instead: the host-buffer tensors are cut into <= 64 MiB byte ranges, ordered by
// file offset, and N workers pread() them, each through its own descriptor (own readahead state).
//
// The workers are an OpenMP team from the CPU backend (ggml_cpu_parallel_run), not std::threads:
// with OMP_PROC_BIND set, libgomp binds the initial thread to ONE place at startup, and threads
// spawned with std::thread from it inherit that single-CPU mask -- N readers would share one core.
// An OpenMP team is spread over the places of the process envelope (taskset/numactl --physcpubind).
//
// Page placement: the destination buffers are already allocated (ggml_aligned_malloc applied its
// madvise at allocation time); the readers only first-touch them. Under numactl --interleave the
// task memory policy is inherited by every thread, so pages interleave no matter which thread
// faults them in -- the placement is the policy's, as with the single reader.
//
// Tensors in non-host buffers (GPU, CPU_REPACK) keep the sequential path below, which also keeps
// the repack's own OpenMP parallel-for un-nested. Direct I/O keeps the sequential path.
// n_load_threads: 0 = auto (min(32, OpenMP default team)), 1 = the old single-threaded path.
// ---------------------------------------------------------------------------------------------
namespace {

struct llama_par_chunk {
    ggml_tensor * tensor;
    uint32_t      file_idx;
    size_t        file_offs;
    size_t        dst_offs;
    size_t        len;
};

struct llama_par_read_ctx {
    std::vector<llama_par_chunk> chunks;
    std::vector<std::string>     paths;      // per file; "" -> use the shared descriptor
    std::vector<int>             shared_fds; // per file
    std::atomic<size_t>          next  {0};
    std::atomic<size_t>          bytes {0};
    std::atomic<bool>            abort {false};
    std::atomic<int>             n_workers {0};
    std::mutex                   err_mtx;
    std::string                  err;
    bool                         cancelled = false; // written by thread 0 only

    llama_progress_callback progress_callback = nullptr;
    void *                  progress_callback_user_data = nullptr;
    size_t                  size_base = 0;
    size_t                  size_data = 1;

    void fail(const std::string & msg) {
        std::lock_guard<std::mutex> lock(err_mtx);
        if (err.empty()) {
            err = msg;
        }
        abort = true;
    }
};

#ifndef _WIN32
static bool llama_nommap_fadvise_dontneed() {
#if defined(__linux__)
    static const bool on = [] { const char * e = getenv("LLAMA_NOMMAP_FADVISE_DONTNEED"); return !(e && strcmp(e, "0") == 0); }();
    return on;
#else
    return false;
#endif
}

static void llama_par_read_worker(int ith, int nth, void * user_data) {
    auto & c = *(llama_par_read_ctx *) user_data;
    GGML_UNUSED(nth);
    c.n_workers++;

    std::vector<int>  fds(c.paths.size(), -1);
    std::vector<bool> own(c.paths.size(), false);

    while (!c.abort.load(std::memory_order_relaxed)) {
        const size_t i = c.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= c.chunks.size()) {
            break;
        }
        const llama_par_chunk & ch = c.chunks[i];

        int fd = fds[ch.file_idx];
        if (fd == -1) {
            if (!c.paths[ch.file_idx].empty()) {
                fd = ::open(c.paths[ch.file_idx].c_str(), O_RDONLY | O_CLOEXEC);
                own[ch.file_idx] = fd != -1;
            }
            if (fd == -1) {
                fd = c.shared_fds[ch.file_idx]; // pread is thread-safe on a shared descriptor
            }
            fds[ch.file_idx] = fd;
        }

        char * dst = (char *) ch.tensor->data + ch.dst_offs;
        size_t done = 0;
        while (done < ch.len) {
            const ssize_t ret = ::pread(fd, dst + done, ch.len - done, (off_t) (ch.file_offs + done));
            if (ret < 0) {
                if (errno == EINTR) {
                    continue;
                }
                c.fail(format("read error on tensor '%s': %s", ggml_get_name(ch.tensor), strerror(errno)));
                break;
            }
            if (ret == 0) {
                c.fail(format("unexpectedly reached end of file reading tensor '%s'", ggml_get_name(ch.tensor)));
                break;
            }
            done += (size_t) ret;
        }
        if (done < ch.len) {
            break;
        }
#if defined(__linux__)
        if (llama_nommap_fadvise_dontneed()) {
            posix_fadvise(fd, (off_t) ch.file_offs, (off_t) ch.len, POSIX_FADV_DONTNEED);
        }
#endif

        const size_t total = c.bytes.fetch_add(ch.len, std::memory_order_relaxed) + ch.len;

        // thread 0 is the calling thread in both the OpenMP and the std::thread team, so the
        // progress callback keeps running on the thread that always ran it
        if (ith == 0 && c.progress_callback) {
            if (!c.progress_callback((float) (c.size_base + total) / c.size_data, c.progress_callback_user_data)) {
                c.cancelled = true;
                c.abort     = true;
            }
        }
    }

    for (size_t f = 0; f < fds.size(); f++) {
        if (own[f]) {
            ::close(fds[f]);
        }
    }
}
#endif

static int llama_resolve_load_threads(int32_t requested) {
    int n = requested;
    if (n == 0) {
        // library-level override, so callers that do not go through common (llama-bench, bindings)
        // can also select the old path or a fixed count
        if (const char * env = getenv("LLAMA_ARG_LOAD_THREADS")) {
            n = std::max(0, atoi(env));
        }
    }
    return n == 0 ? -32 : n; // auto: min(32, OpenMP default team) -- see ggml_cpu_parallel_run
}

} // namespace

// Reads every host-buffer tensor of ctx concurrently. Returns false only if cancelled by the
// progress callback; throws on a read error. Fills `loaded` with the tensors it read.
bool llama_model_loader::load_all_data_parallel(
        struct ggml_context * ctx,
        std::unordered_set<const ggml_tensor *> & loaded,
        size_t & bytes_loaded,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    bytes_loaded = 0;
#ifdef _WIN32
    GGML_UNUSED(ctx); GGML_UNUSED(loaded); GGML_UNUSED(progress_callback); GGML_UNUSED(progress_callback_user_data);
    return true;
#else
    if (use_mmap || n_load_threads == 1) {
        return true;
    }
    for (const auto & file : files) {
        if (file->has_direct_io()) {
            return true;
        }
    }

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto * cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
    auto * parallel_run = cpu_reg ? (decltype(ggml_cpu_parallel_run) *)
        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_parallel_run") : nullptr;
    if (!parallel_run) {
        return true;
    }

    constexpr size_t chunk_max = 64u * 1024 * 1024;

    llama_par_read_ctx c;
    std::vector<ggml_tensor *> tensors;
    size_t total = 0;
    for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != nullptr; cur = ggml_get_next_tensor(ctx, cur)) {
        const auto * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr || cur->data == nullptr || cur->buffer == nullptr ||
            !ggml_backend_buffer_is_host(cur->buffer)) {
            continue;
        }
        const size_t n_size = ggml_nbytes(cur);
        for (size_t off = 0; off < n_size; off += chunk_max) {
            c.chunks.push_back({ cur, (uint32_t) weight->idx, weight->offs + off, off, std::min(chunk_max, n_size - off) });
        }
        tensors.push_back(cur);
        total += n_size;
    }

    // not worth a team for a handful of small tensors
    if (total < 256u * 1024 * 1024 || c.chunks.size() < 2) {
        return true;
    }

    std::sort(c.chunks.begin(), c.chunks.end(), [](const llama_par_chunk & a, const llama_par_chunk & b) {
        return a.file_idx != b.file_idx ? a.file_idx < b.file_idx : a.file_offs < b.file_offs;
    });

    for (const auto & file : files) {
        c.paths.push_back(file->path());
        c.shared_fds.push_back(file->file_id());
    }
    c.progress_callback           = progress_callback;
    c.progress_callback_user_data = progress_callback_user_data;
    c.size_base                   = size_done;
    c.size_data                   = std::max<size_t>(size_data, 1);

    const int n_req = llama_resolve_load_threads(n_load_threads);
    const int64_t t_start_us = ggml_time_us();
    parallel_run(n_req, llama_par_read_worker, &c);
    const int64_t t_us = std::max<int64_t>(ggml_time_us() - t_start_us, 1);

    if (!c.err.empty()) {
        throw std::runtime_error(c.err);
    }
    if (c.cancelled) {
        return false;
    }
    GGML_ASSERT(c.bytes == total);

    LLAMA_LOG_INFO("%s: read %zu tensors (%.2f GiB) with %d threads in %.2f s (%.2f GiB/s)\n", __func__,
        tensors.size(), total / 1024.0 / 1024.0 / 1024.0, c.n_workers.load(), t_us / 1e6,
        total / 1024.0 / 1024.0 / 1024.0 / (t_us / 1e6));

    loaded.insert(tensors.begin(), tensors.end());
    bytes_loaded = total;
    return true;
#endif
}

bool llama_model_loader::load_all_data(
        struct ggml_context * ctx,
        llama_buf_map & bufs,
        llama_mlocks * lmlocks,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    if (files.empty()) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            set_tensor_data(t, set_tensor_data_ud);
        }
        return true;
    }
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    std::vector<no_init<uint8_t>> read_buf;
    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;

    // host-buffer tensors read concurrently up front (no-op for mmap, direct I/O, n_load_threads=1)
    std::unordered_set<const ggml_tensor *> preloaded;
    {
        size_t bytes_preloaded = 0;
        if (!load_all_data_parallel(ctx, preloaded, bytes_preloaded, progress_callback, progress_callback_user_data)) {
            return false;
        }
        size_done += bytes_preloaded; // accounted up front so reported progress stays monotonic
    }

    // 4 staging buffers for async uploads, each sized 1MB seems to be a good default for single NVMe drives.
    // NVMe raid configurations might require more / larger buffers.
    constexpr size_t n_buffers = 4;

    size_t alignment = 1;
    for (const auto & file : files) {
        alignment = std::max(file->read_alignment(), alignment);
    }

    // Buffer size: balance between memory usage and I/O efficiency
    // 64MB works well for NVMe drives
    const size_t buffer_size = alignment != 1 ? 64 * 1024 * 1024 + 2 * alignment : 1 * 1024 * 1024;

    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<ggml_backend_event_t> events;
    std::vector<void *> host_ptrs;
    size_t buffer_idx = 0; // buffer to use for async loads
    ggml_backend_t upload_backend = [&](const char * func) -> ggml_backend_t {
        if (use_mmap || check_tensors) {
            return nullptr;
        }
        // When not using mmaped io use async uploads from pinned memory to GPU memory.
        // First determine if the backend supports the necessary features for async uploads.
        auto * buf = bufs.count(0) ? bufs.at(0) : nullptr;
        if (!buf) {
            LLAMA_LOG_DEBUG("%s: no buffer found for async uploads\n", func);
            return nullptr;
        }

        auto * buft = ggml_backend_buffer_get_type(buf);
        auto * dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            LLAMA_LOG_DEBUG("%s: no device found for buffer type %s for async uploads\n", func,
                ggml_backend_buft_name(buft));
            return nullptr;
        }

        if (buft != ggml_backend_dev_buffer_type(dev)) {
            LLAMA_LOG_DEBUG("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", func,
                ggml_backend_buft_name(buft), ggml_backend_dev_name(dev));
            return nullptr;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
            LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        // If the backend is supported, create pinned memory buffers and events for synchronisation.
        for (size_t idx = 0; idx < n_buffers; ++idx) {
            auto * buf = ggml_backend_buft_alloc_buffer(host_buft, buffer_size);

            if (!buf) {
                LLAMA_LOG_DEBUG("%s: failed to allocate host buffer for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            host_buffers.emplace_back(buf);
            host_ptrs.emplace_back(ggml_backend_buffer_get_base(buf));

            auto * event = ggml_backend_event_new(dev);
            if (!event) {
                LLAMA_LOG_DEBUG("%s: failed to create event for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            events.emplace_back(event);
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        return backend;
    }(__func__);

    if (upload_backend) {
        LLAMA_LOG_DEBUG("%s: using async uploads for device %s, buffer type %s, backend %s\n", __func__,
            ggml_backend_dev_name(ggml_backend_get_device(upload_backend)),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(bufs.at(0))),
            ggml_backend_name(upload_backend));
    }

    for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
        const auto * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr) {
            // this can happen with split experts models
            continue;
        }

        const bool is_preloaded = !preloaded.empty() && preloaded.count(cur) > 0;

        if (progress_callback && !is_preloaded) {
            if (!progress_callback((float) size_done / size_data, progress_callback_user_data)) {
                return false;
            }
        }

        size_t n_size = ggml_nbytes(cur);

        if (use_mmap) {
            const auto & mapping = mappings.at(weight->idx);
            ggml_backend_buffer_t buf_mmap = nullptr;
            if (bufs.count(weight->idx)) {
                buf_mmap = bufs.at(weight->idx);
            }
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

            if (check_tensors) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                    return std::make_pair(cur, ggml_validate_row_data(cur->type, data, n_size));
                }));
            }

            GGML_ASSERT(buf_mmap || cur->data); // either we have a buffer to allocate the tensor in, or it is already allocated
            if (buf_mmap && cur->data == nullptr) {
                ggml_backend_tensor_alloc(buf_mmap, cur, data);
                if (lmlocks) {
                    const auto & lmlock = lmlocks->at(weight->idx);
                    lmlock->grow_to(weight->offs + n_size);
                }

                auto & mmap_used = mmaps_used[weight->idx];
                mmap_used.first  = std::min(mmap_used.first,  weight->offs);
                mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
            } else {
                ggml_backend_tensor_set(cur, data, 0, n_size);
            }
        } else {
            const auto & file = files.at(weight->idx);

            if (ggml_backend_buffer_is_host(cur->buffer)) {
                if (!is_preloaded) {
                    file->seek(weight->offs, SEEK_SET);
                    file->read_raw(cur->data, n_size);
#if defined(__linux__)
                    if (llama_nommap_fadvise_dontneed()) {
                        posix_fadvise(file->file_id(), (off_t) weight->offs, (off_t) n_size, POSIX_FADV_DONTNEED);
                    }
#endif
                }
                if (check_tensors) {
                    validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                        return std::make_pair(cur, ggml_validate_row_data(cur->type, cur->data, n_size));
                    }));
                }
            } else {
                // If upload_backend is valid load the tensor in chunks to pinned memory and upload the buffers asynchronously to the GPU.
                if (upload_backend) {
                    size_t offset = weight->offs;
                    alignment = file->read_alignment();
                    size_t aligned_offset = offset & ~(alignment - 1);
                    size_t offset_from_alignment = offset - aligned_offset;
                    file->seek(aligned_offset, SEEK_SET);

                    // Calculate aligned read boundaries
                    size_t read_start = aligned_offset;
                    size_t read_end = (offset + n_size + alignment - 1) & ~(alignment - 1);

                    size_t bytes_read = 0;
                    size_t data_read = 0;  // Actual tensor data copied (excluding padding)

                    while (bytes_read < read_end - read_start) {
                        size_t read_size = std::min<size_t>(buffer_size, read_end - read_start - bytes_read);

                        // Align the destination pointer within the pinned buffer
                        uintptr_t ptr_dest_aligned = (reinterpret_cast<uintptr_t>(host_ptrs[buffer_idx]) + alignment - 1) & ~(alignment - 1);

                        // Wait for previous upload to complete before reusing buffer
                        ggml_backend_event_synchronize(events[buffer_idx]);

                        // Read aligned chunk from file
                        file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);

                        // Calculate actual data portion (excluding alignment padding)
                        uintptr_t ptr_data = ptr_dest_aligned;
                        size_t data_to_copy = read_size;

                        // Skip alignment padding at start of first chunk
                        if (bytes_read == 0) {
                            ptr_data += offset_from_alignment;
                            data_to_copy -= offset_from_alignment;
                        }

                        // Trim alignment padding at end of last chunk
                        if (aligned_offset + bytes_read + read_size > offset + n_size) {
                            data_to_copy -= (read_end - (offset + n_size));
                        }

                        // Async upload actual data to GPU
                        ggml_backend_tensor_set_async(upload_backend, cur,
                                                      reinterpret_cast<void *>(ptr_data), data_read, data_to_copy);
                        ggml_backend_event_record(events[buffer_idx], upload_backend);

                        data_read += data_to_copy;
                        bytes_read += read_size;

                        ++buffer_idx;
                        buffer_idx %= n_buffers;
                    }
                } else {
                    read_buf.resize(n_size);
                    file->seek(weight->offs, SEEK_SET);
                    file->read_raw(read_buf.data(), n_size);
                    ggml_backend_tensor_set(cur, read_buf.data(), 0, n_size);
                    if (check_tensors && !ggml_validate_row_data(cur->type, read_buf.data(), n_size)) {
                        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                    }
                }
            }
        }

        if (!is_preloaded) {
            size_done += n_size;
        }
    }

    // free temporary resources used for async uploads
    for (auto * event : events) {
        ggml_backend_event_synchronize(event);
        ggml_backend_event_free(event);
    }
    for (auto * buf : host_buffers) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_free(upload_backend);

    // check validation results
    bool validation_failed = false;
    for (auto & future : validation_result) {
        auto result = future.get();
        if (!result.second) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(result.first));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // check if this is the last call and do final cleanup
    if (size_done >= size_data) {
        // unmap offloaded tensors and metadata
        if (use_mmap) {
            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                const auto & mmap_used = mmaps_used.at(idx);
                auto & mapping = mappings.at(idx);
                mapping->unmap_fragment(0, mmap_used.first);
                if (mmap_used.second != 0) {
                    mapping->unmap_fragment(mmap_used.second, mapping->size());
                }
            }
        }
        if (progress_callback) {
            // Even though the model is done loading, we still honor
            // cancellation since we need to free allocations.
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}

std::string llama_model_loader::ftype_name() const {
    return llama_ftype_name(ftype);
}

void llama_model_loader::print_info() const {
    LLAMA_LOG_INFO("%s: file format = %s\n", __func__, llama_file_version_name(fver));
    LLAMA_LOG_INFO("%s: file type   = %s\n", __func__, llama_ftype_name(ftype));
    if (n_bytes < GiB) {
        LLAMA_LOG_INFO("%s: file size   = %.2f MiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0,        n_bytes*8.0/n_elements);
    } else {
        LLAMA_LOG_INFO("%s: file size   = %.2f GiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0/1024.0, n_bytes*8.0/n_elements);
    }
}
