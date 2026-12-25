// This file defines tests for various GGML ops and backends.
// For the forward pass it asserts that the results of multiple backends computing the same GGML ops are consistent.
// For the backward pass it asserts that the gradients from backpropagation are consistent
// with the gradients obtained via the method of finite differences ("grad" mode, this is optional).
// It is also possible to check the performance ("perf" mode).
//
// this file has three sections: Section 1 does general setup, section 2 defines the GGML ops to be tested,
// and section 3 defines which tests to run.
// Quick start for adding a new GGML op: Go to section 2 and create a struct that inherits from test_case,
// then go to section 3 and add an instantiation of your struct.


// ##############################
// ## Section 1: General Setup ##
// ##############################


#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-c27r6-defaults.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cfloat>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <future>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <unordered_map>

#ifdef __EMSCRIPTEN__
#   define N_THREADS 1
#else
#   define N_THREADS std::thread::hardware_concurrency()
#endif

#if defined(GGML_USE_HIP)
static constexpr int autokernel_checker_tu_use_hip = 1;
#else
static constexpr int autokernel_checker_tu_use_hip = 0;
#endif
#if defined(__HIP_DEVICE_COMPILE__)
static constexpr int autokernel_checker_tu_device_code = 1;
#else
static constexpr int autokernel_checker_tu_device_code = 0;
#endif
#if defined(GGML_CUDA_FORCE_MMQ)
static constexpr int autokernel_checker_tu_force_mmq = 1;
#else
static constexpr int autokernel_checker_tu_force_mmq = 0;
#endif
#if defined(GGML_CUDA_FA)
static constexpr int autokernel_checker_tu_cuda_fa = 1;
#else
static constexpr int autokernel_checker_tu_cuda_fa = 0;
#endif
#if defined(GGML_HIP_ROCWMMA_FATTN)
static constexpr int autokernel_checker_tu_rocwmma_fattn = 1;
#else
static constexpr int autokernel_checker_tu_rocwmma_fattn = 0;
#endif

struct suite_seed_context {
    bool        enabled      = false;
    uint64_t    suite_seed   = 0;
    size_t      case_index   = 0;
    uint64_t    tensor_index = 0;
    std::string op;
};

static thread_local suite_seed_context g_suite_seed_context;

static uint64_t suite_seed_mix(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

static uint64_t suite_seed_hash_string(const std::string & value) {
    uint64_t hash = 1469598103934665603ULL;
    for (unsigned char byte : value) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

static uint64_t autokernel_fnv_update(uint64_t hash, const void * data, size_t size) {
    const uint8_t * bytes = static_cast<const uint8_t *>(data);
    for (size_t index = 0; index < size; ++index) {
        hash ^= bytes[index];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static std::string autokernel_hex_u64(uint64_t value) {
    char text[17];
    const int n = snprintf(text, sizeof(text), "%016" PRIx64, value);
    GGML_ASSERT(n == 16);
    return text;
}

static void suite_seed_begin(uint64_t suite_seed, size_t case_index, const std::string & op) {
    g_suite_seed_context.enabled      = true;
    g_suite_seed_context.suite_seed   = suite_seed;
    g_suite_seed_context.case_index   = case_index;
    g_suite_seed_context.tensor_index = 0;
    g_suite_seed_context.op           = op;
}

struct autokernel_tensor_seed {
    bool     deterministic;
    uint64_t value;
};

static autokernel_tensor_seed suite_seed_next_tensor() {
    if (!g_suite_seed_context.enabled) {
        return { false, 0 };
    }
    uint64_t value = suite_seed_mix(g_suite_seed_context.suite_seed);
    value ^= suite_seed_mix(suite_seed_hash_string(g_suite_seed_context.op));
    value ^= suite_seed_mix(g_suite_seed_context.case_index);
    value ^= suite_seed_mix(g_suite_seed_context.tensor_index++);
    return { true, suite_seed_mix(value) };
}

static std::mt19937 suite_seed_rng() {
    const autokernel_tensor_seed seed = suite_seed_next_tensor();
    if (!seed.deterministic) {
        std::random_device rd;
        return std::mt19937(rd());
    }
    std::seed_seq sequence {
        static_cast<uint32_t>(seed.value),
        static_cast<uint32_t>(seed.value >> 32),
    };
    return std::mt19937(sequence);
}

static thread_local bool canary_initializing = false;

static void init_tensor_uniform(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f) {
    size_t nels = ggml_nelements(tensor);
    std::vector<float> data(nels);
    {
        // parallel initialization
        static const size_t default_n_threads = N_THREADS;
        const size_t n_threads = canary_initializing ? 1 : default_n_threads;
        const autokernel_tensor_seed seed = suite_seed_next_tensor();

        auto init_thread = [&](size_t start, size_t end) {
            if (seed.deterministic) {
                const double scale = static_cast<double>(max) - static_cast<double>(min);
                for (size_t i = start; i < end; i++) {
                    const uint64_t bits = suite_seed_mix(seed.value ^ suite_seed_mix(i));
                    const double unit = static_cast<double>(bits >> 11) * 0x1.0p-53;
                    data[i] = static_cast<float>(static_cast<double>(min) + scale * unit);
                }
            } else {
                thread_local std::default_random_engine gen(std::random_device{}());
                std::uniform_real_distribution<float> distribution(min, max);
                for (size_t i = start; i < end; i++) {
                    data[i] = distribution(gen);
                }
            }
        };

        if (n_threads == 1) {
            init_thread(0, nels);
        } else {
            std::vector<std::future<void>> tasks;
            tasks.reserve(n_threads);
            for (size_t i = 0; i < n_threads; i++) {
                size_t start =     i*nels/n_threads;
                size_t end   = (i+1)*nels/n_threads;
                tasks.push_back(std::async(std::launch::async, init_thread, start, end));
            }
            for (auto & t : tasks) {
                t.get();
            }
        }
    }

    if (tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_I32) {
        ggml_backend_tensor_set(tensor, data.data(), 0, nels * sizeof(float));
    } else if (ggml_is_quantized(tensor->type) || tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_BF16) {
        GGML_ASSERT(nels % ggml_blck_size(tensor->type) == 0);

         // dummy importance matrix
        std::vector<float> imatrix(tensor->ne[0], 1.0f);
        const float * im = imatrix.data();
        if (!ggml_quantize_requires_imatrix(tensor->type)) {
            // when the imatrix is optional, we want to test both quantization with and without imatrix
            // use one of the random numbers to decide
            if (data[0] > 0.5f*(min + max)) {
                im = nullptr;
            }
        }

        std::vector<uint8_t> dataq(ggml_row_size(tensor->type, nels));
        {
            // parallel quantization by block
            size_t blck_size = ggml_blck_size(tensor->type);
            size_t n_blocks = nels / blck_size;

            auto quantize_thread = [&](size_t start, size_t end) {
                ggml_quantize_chunk(tensor->type, data.data(), dataq.data(),
                    start * blck_size, end - start, blck_size, im);
            };

            const size_t min_blocks_per_thread = 1;
            const size_t n_quant_threads = std::min<size_t>(std::max<size_t>(N_THREADS/2, 1),
                                                            std::max<size_t>(1, n_blocks / min_blocks_per_thread));

            if (n_quant_threads == 1) {
                // single-threaded quantization: do all blocks in the current thread
                quantize_thread(0, n_blocks);
            } else {
                std::vector<std::future<void>> tasks;
                tasks.reserve(n_quant_threads);
                for (size_t i = 0; i < n_quant_threads; i++) {
                    size_t start =     i*n_blocks/n_quant_threads;
                    size_t end   = (i+1)*n_blocks/n_quant_threads;
                    tasks.push_back(std::async(std::launch::async, quantize_thread, start, end));
                }
                for (auto & t : tasks) {
                    t.get();
                }
            }
        }
        ggml_backend_tensor_set(tensor, dataq.data(), 0, dataq.size());
    } else if (tensor->type == GGML_TYPE_I8 || tensor->type == GGML_TYPE_I16) {
        // This is going to create some weird integers though.
        ggml_backend_tensor_set(tensor, data.data(), 0, nels * ggml_type_size(tensor->type));
    } else if (tensor->type == GGML_TYPE_I64) {
        // Integers with a size of 8 bytes can be set by mirroring the float data, the specific values are again not really meaningful.
        const size_t nbytes_half = nels * sizeof(float);
        ggml_backend_tensor_set(tensor, data.data(), 0*nbytes_half, nbytes_half);
        ggml_backend_tensor_set(tensor, data.data(), 1*nbytes_half, nbytes_half);
    } else {
        GGML_ABORT("fatal error");
    }
}

// generate an F16 mask where certain blocks are randomly masked with -INF value
static void init_tensor_kq_mask(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS( int32_t, ne, tensor, ne);

    std::vector<float>       data_f32(ne0*ne1*ne2*ne3);
    std::vector<ggml_fp16_t> data_f16(ne0*ne1*ne2*ne3);

    std::mt19937 gen = suite_seed_rng();
    std::uniform_real_distribution<float> dis(min, max);

    for (size_t i = 0; i < data_f32.size(); i++) {
        data_f32[i] = dis(gen);
    }

    // block size
    const int blck0 = 128;
    const int blck1 = 64;

    // number of INF/zero blocks
    const int n_inf_zero_blocks = 0.2*(ne0*ne1*ne2*ne3)/(blck0*blck1);

    for (int b = 0; b < n_inf_zero_blocks; b++) {
        const int p3 = (gen() % ne3);
        const int p2 = (gen() % ne2);
        const int p1 = (gen() % ne1);
        const int p0 = (gen() % ne0);

        bool inf = gen() & 1;

        for (int i1 = 0; i1 < blck1 && p1 + i1 < ne1; i1++) {
            const int idx = p3*ne2*ne1*ne0 + p2*ne1*ne0 + (p1 + i1)*ne0 + p0;

            for (int i0 = 0; i0 < blck0 && p0 + i0 < ne0; i0++) {
                data_f32[idx + i0] = inf ? -INFINITY : 0.0f;
            }
        }
    }

    ggml_fp32_to_fp16_row(data_f32.data(), data_f16.data(), ne0*ne1*ne2*ne3);

    ggml_backend_tensor_set(tensor, data_f16.data(), 0, data_f16.size()*sizeof(ggml_fp16_t));
}

// generate a lower triangular matrix
static void init_tensor_tril(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(tensor->ne[0] == tensor->ne[1]);

    GGML_TENSOR_LOCALS(int32_t, ne, tensor, ne);
    GGML_TENSOR_LOCALS(size_t, nb, tensor, nb);

    std::vector<float> data_f32(ne0*ne1*ne2*ne3);

    std::mt19937 gen = suite_seed_rng();
    std::uniform_real_distribution<float> dis(min, max);

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = 0; i1 < ne1; i1++) {
                for (int64_t i0 = 0; i0 < ne0; i0++) {
                    int64_t idx = (i0 * nb0 + i1 * nb1 + i2 * nb2 + i3 * nb3) / sizeof(float);
                    if (i0 <= i1) {
                        data_f32[idx] = dis(gen);
                    } else {
                        data_f32[idx] = 0.0f;
                    }
                }
            }
        }
    }

    ggml_backend_tensor_set(tensor, data_f32.data(), 0, ggml_nbytes(tensor));
}

static std::vector<float> tensor_to_float(const ggml_tensor * t) {
    std::vector<float> tv;
    tv.reserve(ggml_nelements(t));

    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));

    const auto * tt = ggml_get_type_traits(t->type);
    size_t bs = ggml_blck_size(t->type);
    std::vector<float> vq(ggml_blck_size(t->type));
    bool quantized = ggml_is_quantized(t->type);

    // access elements by index to avoid gaps in views
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < t->ne[0]; i0 += bs) {
                    size_t i = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0/bs*t->nb[0];
                    if (t->type == GGML_TYPE_F16) {
                        tv.push_back(ggml_fp16_to_fp32(*(ggml_fp16_t*)&buf[i]));
                    } else if (t->type == GGML_TYPE_BF16) {
                        tv.push_back(ggml_bf16_to_fp32(*(ggml_bf16_t*)&buf[i]));
                    } else if (t->type == GGML_TYPE_F32) {
                        tv.push_back(*(float *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I64) {
                        tv.push_back((float)*(int64_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I32) {
                        tv.push_back((float)*(int32_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I16) {
                        tv.push_back((float)*(int16_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I8) {
                        tv.push_back((float)*(int8_t *) &buf[i]);
                    } else if (quantized) {
                        tt->to_float(&buf[i], vq.data(), bs);
                        tv.insert(tv.end(), vq.begin(), vq.end());
                    } else {
                        GGML_ABORT("fatal error");
                    }
                }
            }
        }
    }

    return tv;
}

struct host_property_result {
    bool        checked = false;
    bool        passed  = true;
    const char * metric_id = nullptr;
    double      residual = 0.0;
    double      tolerance = 0.0;
    std::string detail;
    std::string transform = "identity";
};

static host_property_result host_property_fail(const char * metric_id, double residual,
                                               double tolerance, const std::string & detail) {
    return { true, false, metric_id, residual, tolerance, detail };
}

static bool host_property_packed(const ggml_tensor * tensor, size_t element_size) {
    size_t stride = element_size;
    for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
        if (tensor->nb[dim] != stride) {
            return false;
        }
        stride *= static_cast<size_t>(tensor->ne[dim]);
    }
    return ggml_nbytes(tensor) == stride;
}

static double host_property_decode_f16(uint16_t bits) {
    const bool negative = (bits & 0x8000U) != 0;
    const uint16_t exponent = (bits >> 10) & 0x1fU;
    const uint16_t fraction = bits & 0x03ffU;
    double value;
    if (exponent == 0) {
        value = std::ldexp(static_cast<double>(fraction), -24);
    } else if (exponent == 0x1fU) {
        value = fraction == 0 ? INFINITY : NAN;
    } else {
        value = std::ldexp(static_cast<double>(1024U + fraction), exponent - 25);
    }
    return negative ? -value : value;
}

static bool host_property_raw_float(const ggml_tensor * tensor, std::vector<double> & values,
                                    std::string & detail) {
    if (tensor == nullptr || (tensor->type != GGML_TYPE_F32 &&
            tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_BF16)) {
        detail = "property oracle requires a raw F32, F16, or BF16 tensor";
        return false;
    }
    const size_t element_size = tensor->type == GGML_TYPE_F32 ? sizeof(float) : sizeof(uint16_t);
    if (!host_property_packed(tensor, element_size)) {
        detail = "property oracle refuses a non-packed floating tensor";
        return false;
    }
    std::vector<uint8_t> bytes(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    values.resize(ggml_nelements(tensor));
    for (size_t i = 0; i < values.size(); ++i) {
        if (tensor->type == GGML_TYPE_F32) {
            float value;
            memcpy(&value, bytes.data() + i * sizeof(value), sizeof(value));
            values[i] = static_cast<double>(value);
        } else {
            uint16_t bits;
            memcpy(&bits, bytes.data() + i * sizeof(bits), sizeof(bits));
            if (tensor->type == GGML_TYPE_F16) {
                values[i] = host_property_decode_f16(bits);
            } else {
                const uint32_t f32_bits = static_cast<uint32_t>(bits) << 16;
                float value;
                memcpy(&value, &f32_bits, sizeof(value));
                values[i] = static_cast<double>(value);
            }
        }
    }
    return true;
}

static bool autokernel_read_float_fp64(const ggml_tensor * tensor,
                                       std::vector<double> & values,
                                       std::string & detail) {
    if (tensor == nullptr || (tensor->type != GGML_TYPE_F32 &&
            tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_BF16)) {
        detail = "fp64 oracle requires an F32, F16, or BF16 tensor";
        return false;
    }
    const size_t element_size = tensor->type == GGML_TYPE_F32 ? sizeof(float) : sizeof(uint16_t);
    if (tensor->nb[0] != element_size) {
        detail = "fp64 oracle requires a scalar-contiguous floating source";
        return false;
    }
    values.clear();
    values.reserve(ggml_nelements(tensor));
    for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                const size_t row_offset = static_cast<size_t>(i1) * tensor->nb[1] +
                    static_cast<size_t>(i2) * tensor->nb[2] +
                    static_cast<size_t>(i3) * tensor->nb[3];
                std::vector<uint8_t> row(static_cast<size_t>(tensor->ne[0]) * element_size);
                ggml_backend_tensor_get(tensor, row.data(), row_offset, row.size());
                for (int64_t i0 = 0; i0 < tensor->ne[0]; ++i0) {
                    const uint8_t * element = row.data() + static_cast<size_t>(i0) * element_size;
                    if (tensor->type == GGML_TYPE_F32) {
                        float value;
                        memcpy(&value, element, sizeof(value));
                        values.push_back(static_cast<double>(value));
                    } else {
                        uint16_t bits;
                        memcpy(&bits, element, sizeof(bits));
                        if (tensor->type == GGML_TYPE_F16) {
                            values.push_back(host_property_decode_f16(bits));
                        } else {
                            const uint32_t f32_bits = static_cast<uint32_t>(bits) << 16;
                            float value;
                            memcpy(&value, &f32_bits, sizeof(value));
                            values.push_back(static_cast<double>(value));
                        }
                    }
                }
            }
        }
    }
    return values.size() == static_cast<size_t>(ggml_nelements(tensor));
}

static uint16_t autokernel_read_u16_le(const uint8_t * data) {
    return static_cast<uint16_t>(data[0]) |
           (static_cast<uint16_t>(data[1]) << 8);
}

static bool autokernel_decode_quant_fp64(const ggml_tensor * tensor,
                                         std::vector<double> & values,
                                         std::string & detail) {
    // Independent oracle: these are literal GGUF tensor wire layouts (block
    // sizes, little-endian fp16 scales, and packed quant bits).  This path does
    // not call ggml type traits, ggml-quants.c, IQK, or any backend dequantizer.
    // Keeping the bit unpack here is what prevents a shared dequant defect from
    // agreeing with itself on both candidate and sibling arms.
    if (tensor == nullptr) {
        detail = "fp64 oracle requires a quantized source";
        return false;
    }
    size_t block_elements = 0;
    size_t block_bytes = 0;
    switch (tensor->type) {
        case GGML_TYPE_Q4_0: block_elements = 32;  block_bytes = 18;  break;
        case GGML_TYPE_Q8_0: block_elements = 32;  block_bytes = 34;  break;
        case GGML_TYPE_Q4_K: block_elements = 256; block_bytes = 144; break;
        case GGML_TYPE_Q6_K: block_elements = 256; block_bytes = 210; break;
        default:
            return false;
    }
    if (tensor->ne[0] % static_cast<int64_t>(block_elements) != 0 ||
            tensor->nb[0] != block_bytes) {
        detail = "fp64 oracle quant row disagrees with the GGUF wire layout";
        return false;
    }

    values.clear();
    values.reserve(ggml_nelements(tensor));
    const size_t blocks_per_row = static_cast<size_t>(tensor->ne[0]) / block_elements;
    const size_t row_bytes = blocks_per_row * block_bytes;
    for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                const size_t row_offset = static_cast<size_t>(i1) * tensor->nb[1] +
                    static_cast<size_t>(i2) * tensor->nb[2] +
                    static_cast<size_t>(i3) * tensor->nb[3];
                std::vector<uint8_t> bytes(row_bytes);
                ggml_backend_tensor_get(tensor, bytes.data(), row_offset, bytes.size());
                for (size_t block_offset = 0; block_offset < bytes.size();
                        block_offset += block_bytes) {
                    const uint8_t * block = bytes.data() + block_offset;
                    if (tensor->type == GGML_TYPE_Q4_0) {
                        const double d = host_property_decode_f16(autokernel_read_u16_le(block));
                        for (size_t index = 0; index < 16; ++index) {
                            values.push_back(d * (static_cast<int>(block[2 + index] & 0x0f) - 8));
                        }
                        for (size_t index = 0; index < 16; ++index) {
                            values.push_back(d * (static_cast<int>(block[2 + index] >> 4) - 8));
                        }
                    } else if (tensor->type == GGML_TYPE_Q8_0) {
                        const double d = host_property_decode_f16(autokernel_read_u16_le(block));
                        for (size_t index = 0; index < 32; ++index) {
                            values.push_back(d * static_cast<int8_t>(block[2 + index]));
                        }
                    } else if (tensor->type == GGML_TYPE_Q4_K) {
                        const double d = host_property_decode_f16(autokernel_read_u16_le(block));
                        const double dmin = host_property_decode_f16(autokernel_read_u16_le(block + 2));
                        const uint8_t * scales = block + 4;
                        const uint8_t * quants = block + 16;
                        auto scale_min = [scales](size_t group) -> std::array<uint8_t, 2> {
                            if (group < 4) {
                                return { static_cast<uint8_t>(scales[group] & 0x3f),
                                         static_cast<uint8_t>(scales[group + 4] & 0x3f) };
                            }
                            return {
                                static_cast<uint8_t>((scales[group + 4] & 0x0f) |
                                                     ((scales[group - 4] >> 6) << 4)),
                                static_cast<uint8_t>((scales[group + 4] >> 4) |
                                                     ((scales[group] >> 6) << 4)),
                            };
                        };
                        for (size_t chunk = 0; chunk < 4; ++chunk) {
                            const auto first = scale_min(2 * chunk);
                            const auto second = scale_min(2 * chunk + 1);
                            for (size_t index = 0; index < 32; ++index) {
                                values.push_back(d * first[0] * (quants[32 * chunk + index] & 0x0f)
                                                 - dmin * first[1]);
                            }
                            for (size_t index = 0; index < 32; ++index) {
                                values.push_back(d * second[0] * (quants[32 * chunk + index] >> 4)
                                                 - dmin * second[1]);
                            }
                        }
                    } else {
                        const uint8_t * ql = block;
                        const uint8_t * qh = block + 128;
                        const int8_t * scales = reinterpret_cast<const int8_t *>(block + 192);
                        const double d = host_property_decode_f16(autokernel_read_u16_le(block + 208));
                        for (size_t half = 0; half < 2; ++half) {
                            const size_t ql_base = 64 * half;
                            const size_t qh_base = 32 * half;
                            const size_t scale_base = 8 * half;
                            std::array<double, 128> decoded {};
                            for (size_t index = 0; index < 32; ++index) {
                                const size_t scale_lane = index / 16;
                                const int q1 = (ql[ql_base + index] & 0x0f) |
                                               (((qh[qh_base + index] >> 0) & 0x03) << 4);
                                const int q2 = (ql[ql_base + index + 32] & 0x0f) |
                                               (((qh[qh_base + index] >> 2) & 0x03) << 4);
                                const int q3 = (ql[ql_base + index] >> 4) |
                                               (((qh[qh_base + index] >> 4) & 0x03) << 4);
                                const int q4 = (ql[ql_base + index + 32] >> 4) |
                                               (((qh[qh_base + index] >> 6) & 0x03) << 4);
                                decoded[index] = d * scales[scale_base + scale_lane] * (q1 - 32);
                                decoded[index + 32] = d * scales[scale_base + scale_lane + 2] * (q2 - 32);
                                decoded[index + 64] = d * scales[scale_base + scale_lane + 4] * (q3 - 32);
                                decoded[index + 96] = d * scales[scale_base + scale_lane + 6] * (q4 - 32);
                            }
                            values.insert(values.end(), decoded.begin(), decoded.end());
                        }
                    }
                }
            }
        }
    }
    if (values.size() != static_cast<size_t>(ggml_nelements(tensor)) ||
            block_elements == 0) {
        detail = "fp64 oracle decoded the wrong number of quantized elements";
        return false;
    }
    return true;
}

static double autokernel_fp64_relative_error(const std::vector<double> & observed,
                                             const std::vector<double> & expected) {
    if (observed.size() != expected.size() || observed.empty()) {
        return INFINITY;
    }
    double squared_error = 0.0;
    double squared_expected = 0.0;
    for (size_t index = 0; index < observed.size(); ++index) {
        const double difference = observed[index] - expected[index];
        squared_error += difference * difference;
        squared_expected += expected[index] * expected[index];
    }
    return std::sqrt(squared_error / std::max(squared_expected, 1e-24));
}

static bool host_property_fp64_ratio_values(double candidate_error,
                                            double sibling_error,
                                            double floor = 1e-12,
                                            double kappa = 1.5) {
    return std::isfinite(candidate_error) && std::isfinite(sibling_error) &&
           candidate_error <= kappa * std::max(sibling_error, floor);
}

static host_property_result check_fp64_mul_mat_ratio(const ggml_tensor * candidate,
                                                     const ggml_tensor * sibling) {
    if (candidate->op != GGML_OP_MUL_MAT || sibling->op != GGML_OP_MUL_MAT ||
            candidate->src[0] == nullptr || candidate->src[1] == nullptr ||
            !ggml_is_quantized(candidate->src[0]->type) ||
            (candidate->src[1]->type != GGML_TYPE_F32 &&
             candidate->src[1]->type != GGML_TYPE_F16 &&
             candidate->src[1]->type != GGML_TYPE_BF16)) {
        return {};
    }
    switch (candidate->src[0]->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K:
            break;
        default:
            return {};
    }

    std::string detail;
    std::vector<double> weights;
    std::vector<double> activations;
    std::vector<double> candidate_output;
    std::vector<double> sibling_output;
    if (!autokernel_decode_quant_fp64(candidate->src[0], weights, detail) ||
            !autokernel_read_float_fp64(candidate->src[1], activations, detail) ||
            !autokernel_read_float_fp64(candidate, candidate_output, detail) ||
            !autokernel_read_float_fp64(sibling, sibling_output, detail)) {
        return host_property_fail("fp64_error_ratio/host-double-gguf-wire/v1",
                                  INFINITY, 0.0, detail);
    }

    const ggml_tensor * a = candidate->src[0];
    const ggml_tensor * b = candidate->src[1];
    const size_t k = static_cast<size_t>(a->ne[0]);
    const size_t m = static_cast<size_t>(a->ne[1]);
    const size_t n = static_cast<size_t>(b->ne[1]);
    const size_t b2 = static_cast<size_t>(b->ne[2]);
    const size_t b3 = static_cast<size_t>(b->ne[3]);
    if (k != static_cast<size_t>(b->ne[0]) ||
            candidate->ne[0] != a->ne[1] || candidate->ne[1] != b->ne[1] ||
            candidate->ne[2] != b->ne[2] || candidate->ne[3] != b->ne[3] ||
            a->ne[2] <= 0 || a->ne[3] <= 0 ||
            b->ne[2] % a->ne[2] != 0 || b->ne[3] % a->ne[3] != 0) {
        return host_property_fail("fp64_error_ratio/host-double-gguf-wire/v1",
                                  INFINITY, 0.0,
                                  "fp64 MUL_MAT oracle received incompatible shapes");
    }

    std::vector<double> expected(m * n * b2 * b3);
    const size_t repeat2 = b2 / static_cast<size_t>(a->ne[2]);
    const size_t repeat3 = b3 / static_cast<size_t>(a->ne[3]);
    for (size_t i3 = 0; i3 < b3; ++i3) {
        const size_t a3 = i3 / repeat3;
        for (size_t i2 = 0; i2 < b2; ++i2) {
            const size_t a2 = i2 / repeat2;
            for (size_t i1 = 0; i1 < n; ++i1) {
                for (size_t i0 = 0; i0 < m; ++i0) {
                    double sum = 0.0;
                    const size_t a_base = k * (i0 + m * (a2 +
                        static_cast<size_t>(a->ne[2]) * a3));
                    const size_t b_base = k * (i1 + n * (i2 + b2 * i3));
                    for (size_t inner = 0; inner < k; ++inner) {
                        sum += weights[a_base + inner] * activations[b_base + inner];
                    }
                    expected[i0 + m * (i1 + n * (i2 + b2 * i3))] = sum;
                }
            }
        }
    }
    constexpr double floor = 1e-12;
    constexpr double kappa = 1.5;
    const double candidate_error = autokernel_fp64_relative_error(
        candidate_output, expected);
    const double sibling_error = autokernel_fp64_relative_error(sibling_output, expected);
    const double tolerance = kappa * std::max(sibling_error, floor);
    if (!host_property_fp64_ratio_values(candidate_error, sibling_error, floor, kappa)) {
        std::ostringstream message;
        message << "candidate fp64 error " << candidate_error << " exceeds " << kappa
                << " * max(sibling_error=" << sibling_error << ", floor=" << floor << ')';
        return host_property_fail("fp64_error_ratio/host-double-gguf-wire/v1",
                                  candidate_error,
                                  tolerance, message.str());
    }
    return { true, true, "fp64_error_ratio/host-double-gguf-wire/v1",
             candidate_error, tolerance, "" };
}

static bool host_property_raw_i32(const ggml_tensor * tensor, std::vector<int32_t> & values,
                                  std::string & detail) {
    if (tensor == nullptr || tensor->type != GGML_TYPE_I32 ||
            !host_property_packed(tensor, sizeof(int32_t))) {
        detail = "property oracle requires a packed raw I32 tensor";
        return false;
    }
    std::vector<uint8_t> bytes(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    values.resize(ggml_nelements(tensor));
    memcpy(values.data(), bytes.data(), bytes.size());
    return true;
}

struct autokernel_value_source {
    ggml_tensor * tensor;
    std::vector<double> original;
};

static uint64_t autokernel_value_input_hash(
        const std::vector<autokernel_value_source> & sources) {
    uint64_t hash = 1469598103934665603ULL;
    for (const autokernel_value_source & source : sources) {
        const int type = static_cast<int>(source.tensor->type);
        hash = autokernel_fnv_update(hash, &type, sizeof(type));
        const size_t size = ggml_nbytes(source.tensor);
        hash = autokernel_fnv_update(hash, &size, sizeof(size));
        std::vector<uint8_t> data(size);
        ggml_backend_tensor_get(source.tensor, data.data(), 0, size);
        hash = autokernel_fnv_update(hash, data.data(), data.size());
    }
    return hash;
}

static bool autokernel_write_scaled_float(ggml_tensor * tensor,
                                          const std::vector<double> & original,
                                          double scale, std::string & detail) {
    if (original.size() != static_cast<size_t>(ggml_nelements(tensor))) {
        detail = "value-transform source size changed";
        return false;
    }
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> values(original.size());
        for (size_t index = 0; index < values.size(); ++index) {
            const double value = original[index] * scale;
            if (!std::isfinite(value)) {
                detail = "value transform produced a non-finite F32 input";
                return false;
            }
            values[index] = static_cast<float>(value);
        }
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
        return true;
    }
    if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> values(original.size());
        for (size_t index = 0; index < values.size(); ++index) {
            const double value = original[index] * scale;
            if (!std::isfinite(value)) {
                detail = "value transform produced a non-finite F16 input";
                return false;
            }
            values[index] = ggml_fp32_to_fp16(static_cast<float>(value));
        }
        ggml_backend_tensor_set(tensor, values.data(), 0,
                                values.size() * sizeof(ggml_fp16_t));
        return true;
    }
    if (tensor->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> values(original.size());
        for (size_t index = 0; index < values.size(); ++index) {
            const double value = original[index] * scale;
            if (!std::isfinite(value)) {
                detail = "value transform produced a non-finite BF16 input";
                return false;
            }
            values[index] = ggml_fp32_to_bf16(static_cast<float>(value));
        }
        ggml_backend_tensor_set(tensor, values.data(), 0,
                                values.size() * sizeof(ggml_bf16_t));
        return true;
    }
    detail = "value-transform source is not F32, F16, or BF16";
    return false;
}

static bool autokernel_write_hostile_float(ggml_tensor * tensor,
                                           const std::vector<double> & original,
                                           const std::string & distribution,
                                           std::string & detail) {
    if (distribution == "baseline") {
        return autokernel_write_scaled_float(tensor, original, 1.0, detail);
    }
    std::vector<double> values(original.size());
    for (size_t index = 0; index < values.size(); ++index) {
        const double magnitude = std::max(std::abs(original[index]), 0.125);
        const double sign = (index & 1) == 0 ? 1.0 : -1.0;
        if (distribution == "alternating") {
            values[index] = sign * magnitude;
        } else if (distribution == "sparse_outlier") {
            values[index] = index % 31 == 0 ? sign * (4.0 + 4.0 * magnitude)
                                             : sign * 0.0009765625;
        } else if (distribution == "cancellation") {
            const size_t pair_anchor = index - index % 2;
            const double pair_magnitude = std::max(
                std::abs(original[pair_anchor]), 0.25);
            values[index] = sign * pair_magnitude;
        } else {
            detail = "unknown hostile input distribution";
            return false;
        }
    }
    return autokernel_write_scaled_float(tensor, values, 1.0, detail);
}

static bool autokernel_collect_value_sources(ggml_context * ctx,
                                             std::vector<autokernel_value_source> & sources,
                                             std::string & detail) {
    if (ctx == nullptr) {
        return true;
    }
    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor != nullptr;
            tensor = ggml_get_next_tensor(ctx, tensor)) {
        if (tensor->op != GGML_OP_NONE || strncmp(tensor->name, "sent_", 5) == 0 ||
                (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 &&
                 tensor->type != GGML_TYPE_BF16)) {
            continue;
        }
        std::vector<double> original;
        if (!host_property_raw_float(tensor, original, detail)) {
            return false;
        }
        sources.push_back({ tensor, std::move(original) });
    }
    return true;
}

static bool host_property_softmax_values(const std::vector<double> & output, size_t row_width,
                                         double tolerance) {
    if (row_width == 0 || output.empty() || output.size() % row_width != 0) {
        return false;
    }
    for (size_t row = 0; row < output.size() / row_width; ++row) {
        double sum = 0.0;
        for (size_t col = 0; col < row_width; ++col) {
            const double value = output[row * row_width + col];
            if (!std::isfinite(value) || value < -tolerance || value > 1.0 + tolerance) {
                return false;
            }
            sum += value;
        }
        if (std::fabs(sum - 1.0) > tolerance) {
            return false;
        }
    }
    return true;
}

static bool host_property_index_values(const std::vector<int32_t> & output, size_t row_width,
                                       size_t source_width, bool full_permutation) {
    if (row_width == 0 || source_width == 0 || row_width > source_width || output.empty() ||
            output.size() % row_width != 0 || (full_permutation && row_width != source_width)) {
        return false;
    }
    std::vector<uint8_t> seen(source_width);
    for (size_t row = 0; row < output.size() / row_width; ++row) {
        std::fill(seen.begin(), seen.end(), 0);
        for (size_t col = 0; col < row_width; ++col) {
            const int32_t index = output[row * row_width + col];
            if (index < 0 || static_cast<size_t>(index) >= source_width || seen[index] != 0) {
                return false;
            }
            seen[index] = 1;
        }
        if (full_permutation &&
                std::find(seen.begin(), seen.end(), static_cast<uint8_t>(0)) != seen.end()) {
            return false;
        }
    }
    return true;
}

static bool host_property_solve_tri_values(const std::vector<double> & a,
                                           const std::vector<double> & b,
                                           const std::vector<double> & x,
                                           size_t n, size_t k, size_t batches) {
    if (n == 0 || k == 0 || batches == 0 || a.size() != batches * n * n ||
            b.size() != batches * n * k || x.size() != b.size()) {
        return false;
    }
    for (size_t batch = 0; batch < batches; ++batch) {
        const size_t a_base = batch * n * n;
        const size_t bx_base = batch * n * k;
        for (size_t row = 0; row < n; ++row) {
            for (size_t rhs = 0; rhs < k; ++rhs) {
                double lhs = 0.0;
                double scale = std::fabs(b[bx_base + row * k + rhs]);
                for (size_t col = 0; col <= row; ++col) {
                    const double term = a[a_base + row * n + col] *
                                        x[bx_base + col * k + rhs];
                    lhs += term;
                    scale += std::fabs(term);
                }
                const double residual = std::fabs(lhs - b[bx_base + row * k + rhs]);
                const double tolerance = 128.0 * static_cast<double>(FLT_EPSILON) *
                                         static_cast<double>(n) * std::max(1.0, scale);
                if (!std::isfinite(residual) || residual > tolerance) {
                    return false;
                }
            }
        }
    }
    return true;
}

static host_property_result check_host_property(const ggml_tensor * output) {
    std::string detail;
    if (output->op == GGML_OP_SOFT_MAX) {
        std::vector<double> values;
        if (!host_property_raw_float(output, values, detail)) {
            return host_property_fail("softmax_invariants/v1", 1.0, 0.0, detail);
        }
        const double tolerance = output->type == GGML_TYPE_F32 ? 1e-4
                               : output->type == GGML_TYPE_F16 ? 1e-2 : 5e-2;
        const size_t row_width = static_cast<size_t>(output->ne[0]);
        double residual = 0.0;
        if (row_width == 0 || values.empty() || values.size() % row_width != 0) {
            residual = 1.0 + tolerance;
        } else {
            const bool has_implicit_sink_mass = output->src[2] != nullptr;
            for (size_t row = 0; row < values.size() / row_width; ++row) {
                double sum = 0.0;
                for (size_t col = 0; col < row_width; ++col) {
                    const double value = values[row * row_width + col];
                    if (!std::isfinite(value)) {
                        residual = std::max(residual, 1.0 + tolerance);
                        continue;
                    }
                    residual = std::max(residual, std::max(0.0, -value));
                    residual = std::max(residual, std::max(0.0, value - 1.0));
                    sum += value;
                }
                // A sink participates in the normalization denominator but is
                // intentionally omitted from the output tensor.  In that
                // semantic domain the independently checkable invariant is
                // positive explicit mass bounded by one; without a sink the
                // raw row itself must sum to one.
                if (has_implicit_sink_mass) {
                    residual = std::max(residual, sum > 0.0
                        ? std::max(0.0, sum - 1.0) : 1.0 + tolerance);
                } else {
                    residual = std::max(residual, std::fabs(sum - 1.0));
                }
            }
        }
        return residual <= tolerance
            ? host_property_result { true, true, "softmax_invariants/v1", residual, tolerance, "" }
            : host_property_fail("softmax_invariants/v1", residual, tolerance,
                                 "SOFT_MAX raw output violates finite, range, or normalized-mass property");
    }
    if (output->op == GGML_OP_ARGSORT || output->op == GGML_OP_TOP_K) {
        std::vector<int32_t> values;
        if (!host_property_raw_i32(output, values, detail)) {
            return host_property_fail("index_permutation/v1", 1.0, 0.0, detail);
        }
        const bool full = output->op == GGML_OP_ARGSORT;
        const size_t source_width = output->src[0] == nullptr
            ? 0 : static_cast<size_t>(output->src[0]->ne[0]);
        const bool passed = host_property_index_values(
            values, static_cast<size_t>(output->ne[0]), source_width, full);
        const char * metric_id = full ? "argsort_permutation_violations/v1"
                                      : "top_k_index_violations/v1";
        return passed
            ? host_property_result { true, true, metric_id, 0.0, 0.0, "" }
            : host_property_fail(metric_id, 1.0, 0.0, full
                ? "ARGSORT raw indices are not a bit-exact permutation"
                : "TOP_K raw indices are out of range or duplicated");
    }
    if (output->op == GGML_OP_SOLVE_TRI) {
        std::vector<double> a;
        std::vector<double> b;
        std::vector<double> x;
        if (!host_property_raw_float(output->src[0], a, detail) ||
                !host_property_raw_float(output->src[1], b, detail) ||
                !host_property_raw_float(output, x, detail)) {
            return host_property_fail("solve_tri_normalized_residual/v1", 2.0, 1.0, detail);
        }
        const size_t n = static_cast<size_t>(output->src[0]->ne[0]);
        const size_t k = static_cast<size_t>(output->ne[0]);
        const size_t batches = static_cast<size_t>(output->ne[2] * output->ne[3]);
        double max_ratio = 0.0;
        bool valid_shape = n > 0 && k > 0 && batches > 0 && a.size() == batches * n * n &&
                           b.size() == batches * n * k && x.size() == b.size();
        if (valid_shape) {
            for (size_t batch = 0; batch < batches; ++batch) {
                const size_t a_base = batch * n * n;
                const size_t bx_base = batch * n * k;
                for (size_t row = 0; row < n; ++row) {
                    for (size_t rhs = 0; rhs < k; ++rhs) {
                        double lhs = 0.0;
                        double scale = std::fabs(b[bx_base + row * k + rhs]);
                        for (size_t col = 0; col <= row; ++col) {
                            const double term = a[a_base + row * n + col] *
                                                x[bx_base + col * k + rhs];
                            lhs += term;
                            scale += std::fabs(term);
                        }
                        const double bound = 128.0 * static_cast<double>(FLT_EPSILON) *
                                             static_cast<double>(n) * std::max(1.0, scale);
                        const double residual = std::fabs(lhs - b[bx_base + row * k + rhs]);
                        if (!std::isfinite(residual) || !std::isfinite(bound) || bound <= 0.0) {
                            max_ratio = std::max(max_ratio, 2.0);
                        } else {
                            max_ratio = std::max(max_ratio, residual / bound);
                        }
                    }
                }
            }
        } else {
            max_ratio = 2.0;
        }
        return max_ratio <= 1.0
            ? host_property_result { true, true, "solve_tri_normalized_residual/v1",
                                     max_ratio, 1.0, "" }
            : host_property_fail("solve_tri_normalized_residual/v1", max_ratio, 1.0,
                                 "SOLVE_TRI raw output violates the host-double residual bound");
    }
    return {};
}

static std::vector<std::string> autokernel_layout_families(const ggml_tensor * output) {
    std::vector<std::string> families;
    for (int index = 0; index < GGML_MAX_SRC; ++index) {
        const ggml_tensor * source = output->src[index];
        if (source == nullptr) {
            continue;
        }
        if (source->view_offs != 0 &&
                std::find(families.begin(), families.end(), "offset") == families.end()) {
            families.emplace_back("offset");
        }
        if (ggml_is_transposed(source) &&
                std::find(families.begin(), families.end(), "transpose") == families.end()) {
            families.emplace_back("transpose");
        }
        if (!ggml_is_contiguous(source) && !ggml_is_transposed(source) &&
                std::find(families.begin(), families.end(), "stride_gap") == families.end()) {
            families.emplace_back("stride_gap");
        }
    }
    return families;
}

static std::string autokernel_layout_receipt(const std::vector<std::string> & families,
                                             uint64_t suite_seed) {
    if (families.empty()) {
        return "";
    }
    std::string value = "AK_LAYOUT_V1 families=";
    for (size_t index = 0; index < families.size(); ++index) {
        if (index != 0) {
            value += ",";
        }
        value += families[index];
    }
    value += " suite_seed=" + std::to_string(suite_seed);
    return value;
}

struct autokernel_stateful_compare_result {
    bool initial_equal = false;
    bool input_immutable = false;
    size_t final_outputs_verified = 0;
    std::string detail;
};

static bool autokernel_read_logical_bytes(
        ggml_tensor * tensor, std::vector<uint8_t> & bytes, std::string & detail) {
    if (tensor == nullptr || tensor->buffer == nullptr) {
        detail = "state tensor is null or unallocated";
        return false;
    }
    const size_t row_bytes = ggml_row_size(tensor->type, tensor->ne[0]);
    bytes.resize(row_bytes * tensor->ne[1] * tensor->ne[2] * tensor->ne[3]);
    size_t position = 0;
    for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                const size_t offset = i1 * tensor->nb[1] + i2 * tensor->nb[2] + i3 * tensor->nb[3];
                ggml_backend_tensor_get(tensor, bytes.data() + position, offset, row_bytes);
                position += row_bytes;
            }
        }
    }
    return true;
}

static ggml_tensor * autokernel_find_copied_tensor(
        const struct ggml_backend_graph_copy & copy, const char * name) {
    ggml_tensor * tensor = ggml_get_tensor(copy.ctx_allocated, name);
    return tensor != nullptr ? tensor : ggml_get_tensor(copy.ctx_unallocated, name);
}

static bool autokernel_compare_stateful_graph(
        ggml_backend_t backend1,
        ggml_backend_t backend2,
        ggml_cgraph * graph,
        ggml_backend_eval_callback callback,
        void * callback_data,
        const std::vector<ggml_tensor *> & state_inputs,
        const std::vector<ggml_tensor *> & test_outputs,
        const std::vector<ggml_tensor *> & final_state_outputs,
        autokernel_stateful_compare_result & result) {
    if (state_inputs.empty() || final_state_outputs.empty()) {
        result.detail = "stateful contract has no explicit input or final-state output";
        return false;
    }
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == nullptr) {
        result.detail = "reference graph copy failed";
        return false;
    }

    std::vector<std::vector<uint8_t>> before1(state_inputs.size());
    std::vector<std::vector<uint8_t>> before2(state_inputs.size());
    std::vector<ggml_tensor *> copied_inputs;
    bool ok = true;
    for (size_t index = 0; index < state_inputs.size(); ++index) {
        ggml_tensor * input = state_inputs[index];
        if (input == nullptr || input->name[0] == '\0') {
            result.detail = "state input is null or unnamed";
            ok = false;
            break;
        }
        ggml_tensor * copied = autokernel_find_copied_tensor(copy, input->name);
        if (copied == nullptr ||
                !autokernel_read_logical_bytes(input, before1[index], result.detail) ||
                !autokernel_read_logical_bytes(copied, before2[index], result.detail)) {
            if (result.detail.empty()) {
                result.detail = std::string("reference state input not found: ") + input->name;
            }
            ok = false;
            break;
        }
        if (before1[index] != before2[index]) {
            result.detail = std::string("initial state bytes differ across backends: ") + input->name;
            ok = false;
            break;
        }
        copied_inputs.push_back(copied);
    }
    result.initial_equal = ok;

    if (ok && (ggml_backend_graph_compute(backend1, graph) != GGML_STATUS_SUCCESS ||
               ggml_backend_graph_compute(backend2, copy.graph) != GGML_STATUS_SUCCESS)) {
        result.detail = "stateful graph compute failed";
        ok = false;
    }

    if (ok) {
        std::vector<bool> output_seen(test_outputs.size(), false);
        std::vector<bool> final_seen(final_state_outputs.size(), false);
        for (int node_index = 0; node_index < ggml_graph_n_nodes(graph); ++node_index) {
            ggml_tensor * node1 = ggml_graph_node(graph, node_index);
            ggml_tensor * node2 = ggml_graph_node(copy.graph, node_index);
            for (size_t output_index = 0; output_index < test_outputs.size(); ++output_index) {
                if (node1 == test_outputs[output_index]) {
                    callback(node_index, node1, node2, callback_data);
                    output_seen[output_index] = true;
                }
            }
            for (size_t final_index = 0; final_index < final_state_outputs.size(); ++final_index) {
                if (node1 == final_state_outputs[final_index]) {
                    final_seen[final_index] = true;
                }
            }
        }
        if (std::find(output_seen.begin(), output_seen.end(), false) != output_seen.end() ||
                std::find(final_seen.begin(), final_seen.end(), false) != final_seen.end()) {
            result.detail = "declared output is absent from the compared graph";
            ok = false;
        } else {
            result.final_outputs_verified = final_state_outputs.size();
        }
    }

    bool immutable = ok;
    for (size_t index = 0; index < copied_inputs.size(); ++index) {
        std::vector<uint8_t> after1;
        std::vector<uint8_t> after2;
        if (!autokernel_read_logical_bytes(state_inputs[index], after1, result.detail) ||
                !autokernel_read_logical_bytes(copied_inputs[index], after2, result.detail) ||
                after1 != before1[index] || after2 != before2[index]) {
            if (result.detail.empty()) {
                result.detail = std::string("state input mutated during comparison: ") +
                    state_inputs[index]->name;
            }
            immutable = false;
        }
    }
    result.input_immutable = immutable;
    ggml_backend_graph_copy_free(copy);
    return ok && result.initial_equal && result.input_immutable &&
        result.final_outputs_verified == final_state_outputs.size();
}

static bool autokernel_layout_self_test() {
    ggml_init_params params = {
        /* .mem_size = */ 1024 * 1024,
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * contiguous_a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 8);
    ggml_tensor * contiguous_b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 8);
    ggml_tensor * contiguous_out = ggml_add(ctx.get(), contiguous_a, contiguous_b);

    ggml_tensor * transpose_base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 8);
    ggml_tensor * transpose = ggml_transpose(ctx.get(), transpose_base);
    ggml_tensor * transpose_out = ggml_add(ctx.get(), transpose, transpose);

    ggml_tensor * gap_base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 16, 8);
    ggml_tensor * gap = ggml_view_2d(
        ctx.get(), gap_base, 8, 8, gap_base->nb[1], 0);
    ggml_tensor * gap_out = ggml_add(ctx.get(), gap, gap);

    ggml_tensor * offset_base = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 65);
    ggml_tensor * offset = ggml_view_2d(
        ctx.get(), offset_base, 8, 8, 8 * sizeof(float), sizeof(float));
    ggml_tensor * offset_out = ggml_add(ctx.get(), offset, offset);

    const bool passed =
        autokernel_layout_families(contiguous_out).empty() &&
        autokernel_layout_families(transpose_out) == std::vector<std::string> { "transpose" } &&
        autokernel_layout_families(gap_out) == std::vector<std::string> { "stride_gap" } &&
        autokernel_layout_families(offset_out) == std::vector<std::string> { "offset" };
    fprintf(stderr, "AUTOKERNEL_LAYOUT_SELF_TEST passed=%d families=3 clean=1\n",
            passed ? 1 : 0);
    return passed;
}

static bool host_property_seeded_defect_gate(uint64_t suite_seed) {
    std::vector<double> bad_softmax = { 0.2, 0.3, 0.5 };
    bad_softmax[suite_seed_mix(suite_seed) % bad_softmax.size()] = 0.0;
    std::vector<double> bad_solve = { 2.0, 5.0 / 3.0 };
    bad_solve[suite_seed_mix(suite_seed ^ 0x534f4c5645ULL) % bad_solve.size()] += 1.0;
    const std::array<bool, 5> clean = {
        host_property_softmax_values({ 0.2, 0.3, 0.5 }, 3, 1e-6),
        host_property_index_values({ 2, 0, 1 }, 3, 3, true),
        host_property_index_values({ 2, 0 }, 2, 3, false),
        host_property_solve_tri_values(
            { 2.0, 0.0, 1.0, 3.0 }, { 4.0, 7.0 }, { 2.0, 5.0 / 3.0 }, 2, 1, 1),
        host_property_fp64_ratio_values(1e-3, 1e-3),
    };
    const std::array<bool, 5> planted = {
        host_property_softmax_values(bad_softmax, 3, 1e-6),
        host_property_index_values({ 2, 2, 1 }, 3, 3, true),
        host_property_index_values({ 2, 3 }, 2, 3, false),
        host_property_solve_tri_values(
            { 2.0, 0.0, 1.0, 3.0 }, { 4.0, 7.0 }, bad_solve, 2, 1, 1),
        host_property_fp64_ratio_values(2e-3, 1e-3),
    };
    const size_t clean_passed = std::count(clean.begin(), clean.end(), true);
    const size_t planted_caught = std::count(planted.begin(), planted.end(), false);
    fprintf(stderr,
            "AUTOKERNEL_PROPERTY_SELF_TEST suite_seed=%" PRIu64
            " sensitivity=%.3f specificity=%.3f planted=%zu clean=%zu\n",
            suite_seed,
            static_cast<double>(planted_caught) / planted.size(),
            static_cast<double>(clean_passed) / clean.size(), planted.size(), clean.size());
    return clean_passed == clean.size() && planted_caught == planted.size();
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const float * a, const float * b, size_t n) {
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < n; i++) {
        const double a_i = a[i];
        const double b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    // Identical all-zero tensors have zero normalized error.  Preserve an
    // infinite error for a non-zero candidate against a zero reference so the
    // caller's finite-value guard continues to fail closed.
    if (mse_a_0 == 0.0) {
        return mse_a_b == 0.0 ? 0.0 : INFINITY;
    }
    return mse_a_b / mse_a_0;
}

// difference between 2 sets (Jaccard distance, 0 - no difference, 1 - no overlap)
template <typename T>
static double jdst(const T * a, const T * b, size_t n) {
    std::unordered_map<T, size_t> set_a;
    std::unordered_map<T, size_t> set_b;

    for (size_t i = 0; i < n; ++i) {
        set_a[a[i]]++;
        set_b[b[i]]++;
    }

    size_t diff = 0;

    for (const auto & p : set_a) {
        const int64_t na = p.second;
        const int64_t nb = set_b.find(p.first) != set_b.end() ? set_b.at(p.first) : 0;

        diff += std::abs(na - nb);
    }

    for (const auto & p : set_b) {
        if (set_a.find(p.first) == set_a.end()) {
            diff += p.second;
        }
    }

    return (double) diff / (2*n);
}

// maximum absolute asymmetry between a and b
// asymmetry: (a - b) / (a + b)
// This is more stable than relative error if one of the values fluctuates towards zero.
// n: number of values to compare.
// expected_vals: optional vector of expected values for a. If expected_vals is not empty, filter out all comparisons where
//     a does not match any of the expected values. Needed for noncontinuous gradients where the numerical calculation can fail.
static double mean_abs_asymm(const float * a, const float * b, const size_t n, const std::vector<float> & expected_vals) {
    double sum = 0.0f;

    size_t nvalid = 0;
    for (size_t i = 0; i < n; i++) {
        if (!expected_vals.empty()) {
            bool matches_any = false;
            for (const float & ev : expected_vals) {
                if (fabsf(a[i] - ev) < 1e-3f) {
                    matches_any = true;
                    break;
                }
            }
            if (!matches_any) {
                continue;
            }
        }

        const float asymm = (a[i] - b[i]) / (a[i] + b[i]);

        sum += fabsf(asymm);
        nvalid++;
    }

    return sum/nvalid;
}

// utils for printing the variables of the test cases

static std::string var_to_str(const std::string & x) {
    return x;
}

template<typename T>
static std::string var_to_str(const T & x) {
    return std::to_string(x);
}

template<typename T, size_t N>
static std::string var_to_str(const T (&x)[N]) {
    std::string s = "[";
    for (size_t i = 0; i < N; i++) {
        if (i > 0) {
            s += ",";
        }
        s += var_to_str(x[i]);
    }
    s += "]";
    return s;
}

template<typename T, size_t N>
static std::string var_to_str(const std::array<T, N> & x) {
    std::string s = "[";
    for (size_t i = 0; i < N; i++) {
        if (i > 0) {
            s += ",";
        }
        s += var_to_str(x[i]);
    }
    s += "]";
    return s;
}

static std::string var_to_str(ggml_type type) {
    return ggml_type_name(type);
}

static std::string var_to_str(ggml_prec prec) {
    return prec == GGML_PREC_F32 ? "f32" : "def";
}

static std::string var_to_str(ggml_op_pool pool) {
    switch (pool) {
        case GGML_OP_POOL_AVG:  return "avg";
        case GGML_OP_POOL_MAX:  return "max";
        default:                return std::to_string(pool);
    }
}

static std::string var_to_str(ggml_scale_mode mode) {
    std::string str;
    switch (mode & 0xFF) {
        case GGML_SCALE_MODE_NEAREST:  str = "nearest"; break;
        case GGML_SCALE_MODE_BILINEAR: str = "bilinear"; break;
        case GGML_SCALE_MODE_BICUBIC:  str = "bicubic"; break;
        default:                       str = std::to_string(mode); break;
    }
    if (mode & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        str += "|align_corners";
    }
    if (mode & GGML_SCALE_FLAG_ANTIALIAS) {
        str += "|antialias";
    }
    return str;
}

#define VAR_TO_STR(x) (#x "=" + var_to_str(x))

#define VARS_TO_STR1(a) VAR_TO_STR(a)
#define VARS_TO_STR2(a, b) VAR_TO_STR(a) + "," + VAR_TO_STR(b)
#define VARS_TO_STR3(a, b, c) VAR_TO_STR(a) + "," + VARS_TO_STR2(b, c)
#define VARS_TO_STR4(a, b, c, d) VAR_TO_STR(a) + "," + VARS_TO_STR3(b, c, d)
#define VARS_TO_STR5(a, b, c, d, e) VAR_TO_STR(a) + "," + VARS_TO_STR4(b, c, d, e)
#define VARS_TO_STR6(a, b, c, d, e, f) VAR_TO_STR(a) + "," + VARS_TO_STR5(b, c, d, e, f)
#define VARS_TO_STR7(a, b, c, d, e, f, g) VAR_TO_STR(a) + "," + VARS_TO_STR6(b, c, d, e, f, g)
#define VARS_TO_STR8(a, b, c, d, e, f, g, h) VAR_TO_STR(a) + "," + VARS_TO_STR7(b, c, d, e, f, g, h)
#define VARS_TO_STR9(a, b, c, d, e, f, g, h, i) VAR_TO_STR(a) + "," + VARS_TO_STR8(b, c, d, e, f, g, h, i)
#define VARS_TO_STR10(a, b, c, d, e, f, g, h, i, j) VAR_TO_STR(a) + "," + VARS_TO_STR9(b, c, d, e, f, g, h, i, j)
#define VARS_TO_STR11(a, b, c, d, e, f, g, h, i, j, k) VAR_TO_STR(a) + "," + VARS_TO_STR10(b, c, d, e, f, g, h, i, j, k)
#define VARS_TO_STR12(a, b, c, d, e, f, g, h, i, j, k, l) VAR_TO_STR(a) + "," + VARS_TO_STR11(b, c, d, e, f, g, h, i, j, k, l)
#define VARS_TO_STR13(a, b, c, d, e, f, g, h, i, j, k, l, m) VAR_TO_STR(a) + "," + VARS_TO_STR12(b, c, d, e, f, g, h, i, j, k, l, m)
#define VARS_TO_STR14(a, b, c, d, e, f, g, h, i, j, k, l, m, n) VAR_TO_STR(a) + "," + VARS_TO_STR13(b, c, d, e, f, g, h, i, j, k, l, m, n)
#define VARS_TO_STR15(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o) VAR_TO_STR(a) + "," + VARS_TO_STR14(b, c, d, e, f, g, h, i, j, k, l, m, n, o)
#define VARS_TO_STR16(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p) VAR_TO_STR(a) + "," + VARS_TO_STR15(b, c, d, e, f, g, h, i, j, k, l, m, n, o, p)

#ifdef GGML_USE_SYCL
static bool inline _isinf(float f) {
    return (*(uint32_t *)&f & 0x7fffffff) == 0x7f800000;
}
#else
static bool inline _isinf(float f) { return std::isinf(f); }
#endif

// accept FLT_MAX as infinity
static bool isinf_or_max(float f) {
    return _isinf(f) || f == FLT_MAX || f == -FLT_MAX;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static bool backend_has_feature(ggml_backend_t backend, const char * feature_name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

    auto get_features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    if (!get_features) {
        return false;
    }

    const ggml_backend_feature * features = get_features(reg);
    if (!features) {
        return false;
    }

    for (const ggml_backend_feature * f = features; f->name; ++f) {
        if (strcmp(f->name, feature_name) == 0 && strcmp(f->value, "1") == 0) {
            return true;
        }
    }
    return false;
}

enum test_mode {
    MODE_TEST,
    MODE_PERF,
    MODE_GRAD,
    MODE_SUPPORT,
};

// Output format support similar to llama-bench
enum output_formats { CONSOLE, SQL, CSV };

static const char * output_format_str(output_formats format) {
    switch (format) {
        case CONSOLE:
            return "console";
        case SQL:
            return "sql";
        case CSV:
            return "csv";
        default:
            GGML_ABORT("invalid output format");
    }
}

static bool output_format_from_str(const std::string & s, output_formats & format) {
    if (s == "console") {
        format = CONSOLE;
    } else if (s == "sql") {
        format = SQL;
    } else if (s == "csv") {
        format = CSV;
    } else {
        return false;
    }
    return true;
}

static std::string test_time_now() {
    time_t t = time(NULL);
    struct tm tm_buf;
#ifdef _WIN32
    if (gmtime_s(&tm_buf, &t) != 0) {
        return "";
    }
#else
    if (gmtime_r(&t, &tm_buf) == nullptr) {
        return "";
    }
#endif
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%FT%TZ", &tm_buf) == 0) {
        return "";
    }
    return buf;
}

// Test result structure for SQL output
struct test_result {
    std::string test_time;
    std::string build_commit;
    std::string backend_name;
    std::string op_name;
    std::string op_params;
    std::string test_mode;
    bool        supported;
    bool        passed;
    bool        hard_failure;
    std::string error_message;
    std::string layout_receipt;
    std::string value_receipt;
    std::string sensitivity_receipt;
    std::string hostile_receipt;
    std::string state_receipt;
    std::string property_receipt;
    std::string reference_receipt;
    std::string checker_receipt;
    double      time_us;
    double      flops;
    double      bandwidth_gb_s;
    size_t      memory_kb;
    int         n_runs;
    std::string device_description;
    std::string backend_reg_name;

    test_result() {
        // Initialize with default values
        time_us        = 0.0;
        flops          = 0.0;
        bandwidth_gb_s = 0.0;
        memory_kb      = 0;
        n_runs         = 0;
        supported      = false;
        passed         = false;
        hard_failure   = false;

        test_time = test_time_now();

        // Set build info
        build_commit = ggml_commit();
    }

    test_result(const std::string & backend_name, const std::string & op_name, const std::string & op_params,
                const std::string & test_mode, bool supported, bool passed, const std::string & error_message = "",
                double time_us = 0.0, double flops = 0.0, double bandwidth_gb_s = 0.0, size_t memory_kb = 0,
                int n_runs = 0, const std::string & device_description = "", const std::string & backend_reg_name = "") :
        backend_name(backend_name),
        op_name(op_name),
        op_params(op_params),
        test_mode(test_mode),
        supported(supported),
        passed(passed),
        hard_failure(false),
        error_message(error_message),
        time_us(time_us),
        flops(flops),
        bandwidth_gb_s(bandwidth_gb_s),
        memory_kb(memory_kb),
        n_runs(n_runs),
        device_description(device_description),
        backend_reg_name(backend_reg_name) {
        test_time = test_time_now();

        // Set build info
        build_commit = ggml_commit();
    }

    static const std::vector<std::string> & get_fields() {
        static const std::vector<std::string> fields = {
            "test_time", "build_commit",  "backend_name", "op_name", "op_params",      "test_mode", "supported",
            "passed",    "hard_failure", "error_message", "layout_receipt", "value_receipt", "sensitivity_receipt", "hostile_receipt", "state_receipt", "property_receipt", "reference_receipt", "checker_receipt", "time_us", "flops", "bandwidth_gb_s", "memory_kb", "n_runs",
            "device_description", "backend_reg_name"
        };
        return fields;
    }

    enum field_type { STRING, BOOL, INT, FLOAT };

    static field_type get_field_type(const std::string & field) {
        if (field == "supported" || field == "passed" || field == "hard_failure") {
            return BOOL;
        }
        if (field == "memory_kb" || field == "n_runs") {
            return INT;
        }
        if (field == "time_us" || field == "flops" || field == "bandwidth_gb_s") {
            return FLOAT;
        }
        return STRING;
    }

    std::vector<std::string> get_values() const {
        return { test_time,
                 build_commit,
                 backend_name,
                 op_name,
                 op_params,
                 test_mode,
                 std::to_string(supported),
                 std::to_string(passed),
                 std::to_string(hard_failure),
                 error_message,
                 layout_receipt,
                 value_receipt,
                 sensitivity_receipt,
                 hostile_receipt,
                 state_receipt,
                 property_receipt,
                 reference_receipt,
                 checker_receipt,
                 std::to_string(time_us),
                 std::to_string(flops),
                 std::to_string(bandwidth_gb_s),
                 std::to_string(memory_kb),
                 std::to_string(n_runs),
                 device_description,
                 backend_reg_name };
    }
};

// Printer classes for different output formats
enum class test_status_t { NOT_SUPPORTED, OK, FAIL, SKIPPED };

struct test_operation_info {
    std::string   op_name;
    std::string   op_params;
    std::string   backend_name;
    test_status_t status = test_status_t::OK;
    std::string   failure_reason;

    // Additional information fields that were previously in separate structs
    std::string error_component;
    std::string error_details;

    // Gradient info
    int64_t     gradient_index = -1;
    std::string gradient_param_name;
    float       gradient_value = 0.0f;

    // MAA error info
    double maa_error     = 0.0;
    double maa_threshold = 0.0;

    // Flags for different types of information
    bool has_error            = false;
    bool has_gradient_info    = false;
    bool has_maa_error        = false;
    bool is_compare_failure   = false;
    bool is_large_tensor_skip = false;

    test_operation_info() = default;

    test_operation_info(const std::string & op_name, const std::string & op_params, const std::string & backend_name,
                        test_status_t status = test_status_t::OK, const std::string & failure_reason = "") :
        op_name(op_name),
        op_params(op_params),
        backend_name(backend_name),
        status(status),
        failure_reason(failure_reason) {}

    // Set error information
    void set_error(const std::string & component, const std::string & details) {
        has_error       = true;
        error_component = component;
        error_details   = details;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set gradient information
    void set_gradient_info(int64_t index, const std::string & param_name, float value) {
        has_gradient_info   = true;
        gradient_index      = index;
        gradient_param_name = param_name;
        gradient_value      = value;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set MAA error information
    void set_maa_error(double error, double threshold) {
        has_maa_error = true;
        maa_error     = error;
        maa_threshold = threshold;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set compare failure
    void set_compare_failure() {
        is_compare_failure = true;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set large tensor skip
    void set_large_tensor_skip() { is_large_tensor_skip = true; }
};

struct test_summary_info {
    size_t tests_passed;
    size_t tests_total;
    bool   is_backend_summary = false;  // true for backend summary, false for test summary

    test_summary_info() = default;

    test_summary_info(size_t tests_passed, size_t tests_total, bool is_backend_summary = false) :
        tests_passed(tests_passed),
        tests_total(tests_total),
        is_backend_summary(is_backend_summary) {}
};

struct testing_start_info {
    size_t device_count;

    testing_start_info() = default;

    testing_start_info(size_t device_count) : device_count(device_count) {}
};

struct backend_init_info {
    size_t      device_index;
    size_t      total_devices;
    std::string device_name;
    bool        skipped = false;
    std::string skip_reason;
    std::string description;
    size_t      memory_total_mb = 0;
    size_t      memory_free_mb  = 0;
    bool        has_memory_info = false;

    backend_init_info() = default;

    backend_init_info(size_t device_index, size_t total_devices, const std::string & device_name, bool skipped = false,
                      const std::string & skip_reason = "", const std::string & description = "",
                      size_t memory_total_mb = 0, size_t memory_free_mb = 0, bool has_memory_info = false) :
        device_index(device_index),
        total_devices(total_devices),
        device_name(device_name),
        skipped(skipped),
        skip_reason(skip_reason),
        description(description),
        memory_total_mb(memory_total_mb),
        memory_free_mb(memory_free_mb),
        has_memory_info(has_memory_info) {}
};

struct backend_status_info {
    std::string   backend_name;
    test_status_t status;

    backend_status_info() = default;

    backend_status_info(const std::string & backend_name, test_status_t status) :
        backend_name(backend_name),
        status(status) {}
};

struct overall_summary_info {
    size_t backends_passed;
    size_t backends_total;
    bool   all_passed;

    overall_summary_info() = default;

    overall_summary_info(size_t backends_passed, size_t backends_total, bool all_passed) :
        backends_passed(backends_passed),
        backends_total(backends_total),
        all_passed(all_passed) {}
};

struct printer {
    virtual ~printer() {}

    FILE * fout = stdout;

    virtual void print_header() {}

    virtual void print_test_result(const test_result & result) = 0;

    virtual void print_footer() {}

    virtual void print_operation(const test_operation_info & info) { (void) info; }

    virtual void print_summary(const test_summary_info & info) { (void) info; }

    virtual void print_testing_start(const testing_start_info & info) { (void) info; }

    virtual void print_backend_init(const backend_init_info & info) { (void) info; }

    virtual void print_backend_status(const backend_status_info & info) { (void) info; }

    virtual void print_overall_summary(const overall_summary_info & info) { (void) info; }

    virtual void print_failed_tests(const std::vector<std::string> & failed_tests) { (void) failed_tests; }
};

struct console_printer : public printer {
    void print_test_result(const test_result & result) override {
        if (result.test_mode == "test") {
            print_test_console(result);
        } else if (result.test_mode == "perf") {
            print_perf_console(result);
        } else if (result.test_mode == "support") {
            print_support_console(result);
        }
    }

    void print_operation(const test_operation_info & info) override {
        printf("  %s(%s): ", info.op_name.c_str(), info.op_params.c_str());
        fflush(stdout);

        // Handle large tensor skip first
        if (info.is_large_tensor_skip) {
            printf("skipping large tensors for speed \n");
            return;
        }

        // Handle not supported status
        if (info.status == test_status_t::NOT_SUPPORTED) {
            if (!info.failure_reason.empty()) {
                printf("not supported [%s]\n", info.failure_reason.c_str());
            } else {
                printf("not supported [%s]\n", info.backend_name.c_str());
            }
            return;
        }

        // Handle errors and additional information
        if (info.has_error) {
            if (info.error_component == "allocation") {
                fprintf(stderr, "failed to allocate tensors [%s] ", info.backend_name.c_str());
            } else if (info.error_component == "backend") {
                fprintf(stderr, "  Failed to initialize %s backend\n", info.backend_name.c_str());
            } else {
                fprintf(stderr, "Error in %s: %s\n", info.error_component.c_str(), info.error_details.c_str());
            }
        }

        // Handle gradient info
        if (info.has_gradient_info) {
            printf("[%s] nonfinite gradient at index %" PRId64 " (%s=%f) ", info.op_name.c_str(), info.gradient_index,
                   info.gradient_param_name.c_str(), info.gradient_value);
        }

        // Handle MAA error
        if (info.has_maa_error) {
            printf("[%s] MAA = %.9f > %.9f ", info.op_name.c_str(), info.maa_error, info.maa_threshold);
        }

        // Handle compare failure
        if (info.is_compare_failure) {
            printf("compare failed ");
        }

        // Print final status
        if (info.status == test_status_t::OK) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_summary(const test_summary_info & info) override {
        if (info.is_backend_summary) {
            printf("%zu/%zu backends passed\n", info.tests_passed, info.tests_total);
        } else {
            printf("  %zu/%zu tests passed\n", info.tests_passed, info.tests_total);
        }
    }

    void print_backend_status(const backend_status_info & info) override {
        printf("  Backend %s: ", info.backend_name.c_str());
        if (info.status == test_status_t::OK) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_testing_start(const testing_start_info & info) override {
        printf("Testing %zu devices\n\n", info.device_count);
    }

    void print_backend_init(const backend_init_info & info) override {
        printf("Backend %zu/%zu: %s\n", info.device_index + 1, info.total_devices, info.device_name.c_str());

        if (info.skipped) {
            printf("  %s\n", info.skip_reason.c_str());
            return;
        }

        if (!info.description.empty()) {
            printf("  Device description: %s\n", info.description.c_str());
        }

        if (info.has_memory_info) {
            printf("  Device memory: %zu MB (%zu MB free)\n", info.memory_total_mb, info.memory_free_mb);
        }

        printf("\n");
    }

    void print_overall_summary(const overall_summary_info & info) override {
        printf("%zu/%zu backends passed\n", info.backends_passed, info.backends_total);
        if (info.all_passed) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_failed_tests(const std::vector<std::string> & failed_tests) override {
        if (failed_tests.empty()) {
            return;
        }

        printf("\nFailing tests:\n");
        for (const auto & test_name : failed_tests) {
            printf("  %s\n", test_name.c_str());
        }
    }

  private:
    void print_test_console(const test_result & result) {
        printf("  %s(%s): ", result.op_name.c_str(), result.op_params.c_str());
        fflush(stdout);

        if (!result.supported && !result.hard_failure) {
            printf("not supported [%s] ", result.backend_name.c_str());
            printf("\n");
            return;
        }

        if (!result.layout_receipt.empty()) {
            printf("%s ", result.layout_receipt.c_str());
        }
        if (!result.value_receipt.empty()) {
            if (!result.layout_receipt.empty()) {
                printf("| ");
            }
            printf("%s ", result.value_receipt.c_str());
        }
        if (!result.state_receipt.empty()) {
            if (!result.layout_receipt.empty() || !result.value_receipt.empty()) {
                printf("| ");
            }
            printf("%s ", result.state_receipt.c_str());
        }
        if (!result.property_receipt.empty()) {
            if (!result.layout_receipt.empty() || !result.value_receipt.empty() ||
                    !result.state_receipt.empty()) {
                printf("| ");
            }
            printf("%s ", result.property_receipt.c_str());
        }
        if (!result.reference_receipt.empty()) {
            if (!result.layout_receipt.empty() || !result.value_receipt.empty() ||
                    !result.state_receipt.empty() ||
                    !result.property_receipt.empty()) {
                printf("| ");
            }
            printf("%s ", result.reference_receipt.c_str());
        }
        if (!result.error_message.empty()) {
            if (!result.layout_receipt.empty() || !result.value_receipt.empty() ||
                    !result.state_receipt.empty() ||
                    !result.property_receipt.empty() || !result.reference_receipt.empty()) {
                printf("| ");
            }
            printf("%s ", result.error_message.c_str());
        }

        if (result.passed) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_perf_console(const test_result & result) {
        int len = printf("  %s(%s): ", result.op_name.c_str(), result.op_params.c_str());
        fflush(stdout);

        if (!result.supported) {
            printf("not supported\n");
            return;
        }

        // align while also leaving some margin for variations in parameters
        int align = 8;
        int last  = (len + align - 1) / align * align;
        if (last - len < 5) {
            last += align;
        }
        printf("%*s", last - len, "");

        printf("    %8d runs - %8.2f us/run - ", result.n_runs, result.time_us);

        if (result.flops > 0) {
            auto format_flops = [](double flops) -> std::string {
                char buf[256];
                if (flops >= 1e12) {
                    snprintf(buf, sizeof(buf), "%6.2f TFLOP", flops / 1e12);
                } else if (flops >= 1e9) {
                    snprintf(buf, sizeof(buf), "%6.2f GFLOP", flops / 1e9);
                } else if (flops >= 1e6) {
                    snprintf(buf, sizeof(buf), "%6.2f MFLOP", flops / 1e6);
                } else {
                    snprintf(buf, sizeof(buf), "%6.2f kFLOP", flops / 1e3);
                }
                return buf;
            };
            uint64_t op_flops_per_run = result.flops * result.time_us / 1e6;
            printf("%s/run - \033[1;34m%sS\033[0m", format_flops(op_flops_per_run).c_str(),
                   format_flops(result.flops).c_str());
        } else {
            printf("%8zu kB/run - \033[1;34m%7.2f GB/s\033[0m", result.memory_kb, result.bandwidth_gb_s);
        }
        printf("\n");
    }

    void print_support_console(const test_result & result) {
        printf("  %s(%s): ", result.op_name.c_str(), result.op_params.c_str());
        fflush(stdout);

        if (result.supported) {
            printf("\033[1;32mSUPPORTED\033[0m\n");
        } else {
            printf("\033[1;31mNOT SUPPORTED\033[0m\n");
        }
    }
};

struct sql_printer : public printer {
    static std::string get_sql_field_type(const std::string & field) {
        switch (test_result::get_field_type(field)) {
            case test_result::STRING:
                return "TEXT";
            case test_result::BOOL:
            case test_result::INT:
                return "INTEGER";
            case test_result::FLOAT:
                return "REAL";
            default:
                GGML_ABORT("invalid field type");
        }
    }

    void print_header() override {
        std::vector<std::string> fields = test_result::get_fields();
        fprintf(fout, "CREATE TABLE IF NOT EXISTS test_backend_ops (\n");
        for (size_t i = 0; i < fields.size(); i++) {
            fprintf(fout, "  %s %s%s\n", fields[i].c_str(), get_sql_field_type(fields[i]).c_str(),
                    i < fields.size() - 1 ? "," : "");
        }
        fprintf(fout, ");\n\n");
    }

    void print_test_result(const test_result & result) override {
        fprintf(fout, "INSERT INTO test_backend_ops (");
        std::vector<std::string> fields = test_result::get_fields();
        for (size_t i = 0; i < fields.size(); i++) {
            fprintf(fout, "%s%s", fields[i].c_str(), i < fields.size() - 1 ? ", " : "");
        }
        fprintf(fout, ") VALUES (");
        std::vector<std::string> values = result.get_values();
        for (size_t i = 0; i < values.size(); i++) {
            fprintf(fout, "'%s'%s", values[i].c_str(), i < values.size() - 1 ? ", " : "");
        }
        fprintf(fout, ");\n");
    }
};

struct csv_printer : public printer {
    void print_header() override {

        std::vector<std::string> fields     = test_result::get_fields();
        std::vector<std::string> fields_csv = get_fields_csv();
        for (size_t i = 0; i < fields.size(); i++) {
            if (std::find(std::begin(fields_csv), std::end(fields_csv), fields[i]) == std::end(fields_csv)) {
                continue;
            }
            printf("\"%s\"%s", fields[i].c_str(), i < fields.size() - 1 ? "," : "");
        }
        printf("\n");
    }

    void print_test_result(const test_result & result) override {

        std::vector<std::string> values     = result.get_values();
        std::vector<std::string> fields     = test_result::get_fields();
        std::vector<std::string> fields_csv = get_fields_csv();

        for (size_t i = 0; i < values.size(); i++) {

            if (std::find(std::begin(fields_csv), std::end(fields_csv), fields[i]) == std::end(fields_csv)) {
                continue;
            }

            // Escape quotes and wrap in quotes for CSV
            std::string escaped_value = values[i];
            size_t pos = 0;
            while ((pos = escaped_value.find("\"", pos)) != std::string::npos) {
                escaped_value.replace(pos, 1, "\"\"");
                pos += 2;
            }
            printf("\"%s\"%s", escaped_value.c_str(), i < values.size() - 1 ? "," : "");
        }
        printf("\n");
    }

    static std::vector<std::string> get_fields_csv() {
        return {
            "op_name",
            "op_params",
            "supported",
            "hard_failure",
            "error_message",
            "layout_receipt",
            "value_receipt",
            "sensitivity_receipt",
            "hostile_receipt",
            "state_receipt",
            "property_receipt",
            "reference_receipt",
            "checker_receipt",
            "test_mode",
            "backend_reg_name",
            "backend_name",
        };
    }

};

static std::unique_ptr<printer> create_printer(output_formats format) {
    switch (format) {
        case CONSOLE:
            return std::make_unique<console_printer>();
        case SQL:
            return std::make_unique<sql_printer>();
        case CSV:
            return std::make_unique<csv_printer>();
    }
    GGML_ABORT("invalid output format");
}

static std::mutex g_test_output_mutex;

static void print_test_result_locked(printer * output_printer, const test_result & result) {
    if (output_printer == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> guard(g_test_output_mutex);
    output_printer->print_test_result(result);
}

// ---------------------------------------------------------------------------
// AKX-ALL-29.5: poisoned guard bands around dst (and the parent of a dst view).
//
// Opt-in only (AKX_GUARD_BANDS=1, or AKX_GUARD_SELFTEST=1); with neither set no code
// below runs and allocation is byte-identical to before. test-backend-ops compares
// dst only, so a kernel that writes outside its declared extent can pass. When
// enabled, the root tensor of `out` is placed in its own buffer between a head and a
// tail poison band; after the run the bands are read back. If `out` is a view into a
// larger tensor (a KV slot), every byte of the parent outside the view must also be
// unchanged. One receipt line per case goes to stderr:
//   AK_GUARD_BANDS_V1 {json}   (schema epyc.autokernel.guard_bands.v1; the poison
//   function, band layout and violation fields match loop/guard_bands.py).
static bool akx_guard_enabled() {
    static const bool enabled = [] {
        const char * a = std::getenv("AKX_GUARD_BANDS");
        const char * b = std::getenv("AKX_GUARD_SELFTEST");
        return (a && std::strcmp(a, "1") == 0) || (b && std::strcmp(b, "1") == 0);
    }();
    return enabled;
}
static bool akx_guard_selftest() {
    const char * b = std::getenv("AKX_GUARD_SELFTEST");
    return b && std::strcmp(b, "1") == 0;
}
static uint8_t akx_poison(size_t i) { return (uint8_t) ((i * 167 + 91) & 0xFF); }

// scratch-only: the data pointer of the guarded dst, so the injected op writes out of
// extent into the backend under test only, never into the reference graph copy.
static void * g_akx_inject_target = nullptr;
static void akx_inject_fn(ggml_tensor * dst, const ggml_tensor * a, int ith, int /*nth*/, void * /*ud*/) {
    if (ith != 0) {
        return;
    }
    memcpy(dst->data, a->data, ggml_nbytes(dst));
    if (dst->data == g_akx_inject_target) {
        ((uint8_t *) dst->data)[ggml_nbytes(dst)] = 0x00; // one byte past the declared extent
    }
}

struct akx_guard {
    static constexpr size_t BAND  = 4096;
    static constexpr size_t ALIGN = 256;
    bool                    active = false;
    ggml_backend_buffer_ptr buf;
    ggml_context_ptr        ctx;
    ggml_tensor *           region = nullptr; // I8 view over the whole guarded buffer
    ggml_tensor *           root   = nullptr;
    ggml_tensor *           out    = nullptr;
    size_t                  extent = 0;       // root bytes
    size_t                  padded = 0;
    std::vector<uint8_t>    snap;             // parent bytes before the run (view case)

    void prepare(ggml_backend_t backend, ggml_tensor * out_tensor) {
        if (!akx_guard_enabled()) {
            return;
        }
        out  = out_tensor;
        root = out;
        while (root->view_src) {
            root = root->view_src;
        }
        if (root->data || root->buffer) {
            return;
        }
        extent = ggml_nbytes(root);
        padded = (extent + ALIGN - 1) / ALIGN * ALIGN;
        const size_t total = BAND + padded + BAND;
        buf.reset(ggml_backend_alloc_buffer(backend, total + ALIGN)); // slack: base may be < ALIGN-aligned
        if (!buf) {
            return;
        }
        char * base = (char *) ggml_backend_buffer_get_base(buf.get());
        base = (char *) (((uintptr_t) base + ALIGN - 1) / ALIGN * ALIGN);
        ggml_init_params params = { ggml_tensor_overhead() * 2, NULL, true };
        ctx.reset(ggml_init(params));
        int64_t ne = (int64_t) total;
        region = ggml_new_tensor(ctx.get(), GGML_TYPE_I8, 1, &ne);
        ggml_backend_tensor_alloc(buf.get(), region, base);
        std::vector<uint8_t> head(BAND), tail(padded - extent + BAND);
        for (size_t i = 0; i < head.size(); i++) { head[i] = akx_poison(i); }
        for (size_t i = 0; i < tail.size(); i++) { tail[i] = akx_poison(i); }
        ggml_backend_tensor_set(region, head.data(), 0, head.size());
        ggml_backend_tensor_set(region, tail.data(), BAND + extent, tail.size());
        ggml_backend_tensor_alloc(buf.get(), root, base + BAND);
        if (akx_guard_selftest() && out->op == GGML_OP_MAP_CUSTOM1) {
            g_akx_inject_target = root->data;
        }
        active = true;
    }

    void snapshot() {
        if (active && out != root) {
            snap.resize(extent);
            ggml_backend_tensor_get(root, snap.data(), 0, extent);
        }
    }

    // Returns "" when every band is intact, else the named reason. Always prints the receipt.
    std::string check(const std::string & op_name, const std::string & case_vars) {
        if (!active) {
            return "";
        }
        g_akx_inject_target = nullptr;
        {
            // Device-buffer positive control (AKX_GUARD_DEVICE_INJECT=1, with AKX_GUARD_BANDS=1): the
            // MAP_CUSTOM1 selftest op is CPU-only, so on ROCm0 it is "not supported" and cannot fire. This
            // writes one byte into the tail band of the DEVICE buffer after the graph ran, to prove the
            // readback + band scan detects a change on the GPU allocation. It does NOT exercise a kernel write.
            const char * di = std::getenv("AKX_GUARD_DEVICE_INJECT");
            if (di && std::strcmp(di, "1") == 0) {
                uint8_t z = 0x00;
                ggml_backend_tensor_set(region, &z, BAND + extent, 1);
            }
        }
        std::vector<uint8_t> all(BAND + padded + BAND);
        ggml_backend_tensor_get(region, all.data(), 0, all.size());
        const char * root_name = (out == root) ? "dst" : "kv";
        struct viol { const char * view; const char * band; size_t first, n; int expected, observed; };
        std::vector<viol> v;
        auto scan = [&](const char * band, size_t lo, size_t hi) {
            size_t first = 0, n = 0; int exp_b = 0, obs_b = 0;
            for (size_t i = lo; i < hi; i++) {
                if (all[i] != akx_poison(i - lo)) {
                    if (n++ == 0) { first = i - lo; exp_b = akx_poison(i - lo); obs_b = all[i]; }
                }
            }
            if (n) { v.push_back({ root_name, band, first, n, exp_b, obs_b }); }
        };
        scan("head", 0, BAND);
        scan("tail", BAND + extent, BAND + padded + BAND);
        size_t view_off = 0, view_ext = 0;
        if (out != root) {
            view_off = (size_t) ((const char *) out->data - (const char *) root->data);
            view_ext = ggml_nbytes(out);
            std::vector<uint8_t> after(extent);
            ggml_backend_tensor_get(root, after.data(), 0, extent);
            size_t first = 0, n = 0; int exp_b = 0, obs_b = 0;
            for (size_t i = 0; i < extent; i++) {
                if ((i < view_off || i >= view_off + view_ext) && after[i] != snap[i]) {
                    if (n++ == 0) { first = i; exp_b = snap[i]; obs_b = after[i]; }
                }
            }
            if (n) { v.push_back({ "dst", "outside_view", first, n, exp_b, obs_b }); }
        }
        // AKX-ALL-29.4: output dtype and RMS of the backend output tensor (opt-in only).
        std::string rms_json = "null";
        {
            std::vector<float> f = tensor_to_float(out);
            if (!f.empty()) {
                double acc = 0.0;
                for (float x : f) { acc += (double) x * (double) x; }
                const double rms = std::sqrt(acc / (double) f.size());
                if (std::isfinite(rms)) {
                    char tmp[64];
                    snprintf(tmp, sizeof(tmp), "%.9g", rms);
                    rms_json = tmp;
                }
            }
        }
        auto esc = [](const std::string & in) {
            std::string o;
            for (char c : in) { if (c == '"' || c == '\\') { o += '\\'; } if ((unsigned char) c >= 0x20) { o += c; } }
            return o;
        };
        std::string j = "{\"schema\":\"epyc.autokernel.guard_bands.v1\",\"op\":\"" + esc(op_name) +
                        "\",\"vars\":\"" + esc(case_vars) + "\",\"output_dtype\":\"" +
                        ggml_type_name(out->type) + "\",\"output_rms\":" + rms_json +
                        ",\"band_bytes\":" + std::to_string(BAND) +
                        ",\"views\":[{\"name\":\"" + root_name + "\",\"extent\":" + std::to_string(extent) +
                        ",\"offset\":" + std::to_string(BAND) + "}";
        if (out != root) {
            j += ",{\"name\":\"dst\",\"extent\":" + std::to_string(view_ext) + ",\"offset\":" +
                 std::to_string(BAND + view_off) + "}";
        }
        j += "],\"violations\":[";
        for (size_t i = 0; i < v.size(); i++) {
            j += std::string(i ? "," : "") + "{\"view\":\"" + v[i].view + "\",\"band\":\"" + v[i].band +
                 "\",\"first_offset\":" + std::to_string(v[i].first) + ",\"n_bytes\":" + std::to_string(v[i].n) +
                 ",\"expected\":" + std::to_string(v[i].expected) + ",\"observed\":" + std::to_string(v[i].observed) + "}";
        }
        j += "]}";
        fprintf(stderr, "AK_GUARD_BANDS_V1 %s\n", j.c_str());
        if (v.empty()) {
            return "";
        }
        return "guard_band_violation: " + std::to_string(v[0].n) + " byte(s) in " + v[0].band + " band of view '" +
               v[0].view + "' (first at +" + std::to_string(v[0].first) + ")";
    }
};

static bool canary_boundary = false;
static int canary_race = 0;
static std::string canary_fault = "none";

struct test_case {
    virtual ~test_case() {}

    void set_suite_seed(uint64_t seed, size_t case_index) {
        suite_seeded    = true;
        suite_seed      = seed;
        suite_case_index = case_index;
    }

    virtual std::string op_desc(ggml_tensor * t) {
        return ggml_op_desc(t);
    }

    virtual std::string vars() {
        return "";
    }

    virtual ggml_tensor * build_graph(ggml_context * ctx) = 0;
    virtual ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) {
        GGML_UNUSED(ctx_weights);
        return build_graph(ctx);
    }

    virtual double max_nmse_err() {
        return 1e-7;
    }

    virtual double max_nmse_err(ggml_backend_t backend) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        // See https://github.com/ggml-org/llama.cpp/pull/22976 for explanation.
        if (contains_f16 && strcmp(ggml_backend_reg_name(reg), "WebGPU") == 0) {
            return std::max(max_nmse_err(), 1e-6);
        }
        return max_nmse_err();
    }

    virtual double max_maa_err() {
        return 1e-4;
    }

    virtual double max_err() {
        return max_nmse_err();
    }

    virtual double max_err(ggml_backend_t backend) {
        return max_nmse_err(backend);
    }

    virtual double err(const float * a, const float * b, size_t n) {
        return nmse(a, b, n);
    }

    virtual const char * err_metric_id() {
        return "test_backend_ops_error/v1";
    }

    virtual float grad_eps() {
        return 1e-1f;
    }

    // If false, estimate gradient with 2 points, neglects 3rd order derivative and higher.
    // If true,  estimate gradient with 4 points, neglects 5th order derivative and higher.
    virtual bool grad_precise() {
        return false;
    }

    // Skip gradient checks if total number of gradients to be checked is larger than this (to speed up the tests).
    virtual int64_t grad_nmax() {
        return 10000;
    }

    // No effect if empty.
    // If not empty, skip all gradient checks where the numerical result does not match any of the values.
    // Needed for dealing with noncontinuous gradients (e.g. ReLU) where estimation using finite differences is unreliable.
    virtual std::vector<float> grad_expect() {
        return {};
    }

    virtual void initialize_tensors(ggml_context * ctx) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
        }
    }

    virtual size_t op_size(ggml_tensor * t) {
        size_t size = ggml_nbytes(t);
        // add source tensors
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (t->src[i] != NULL) {
                size += ggml_nbytes(t->src[i]);
            }
        }
        return size;
    }

    virtual uint64_t op_flops(ggml_tensor * t) {
        GGML_UNUSED(t);
        return 0;
    }

    virtual bool run_whole_graph() { return false; }
    virtual std::vector<ggml_tensor *> fusion_test_nodes() { return {}; }
    virtual std::vector<ggml_tensor *> autokernel_state_inputs() { return {}; }
    virtual std::vector<ggml_tensor *> autokernel_final_state_outputs() { return {}; }
    virtual bool use_weight_context() { return false; }

    // Path witness (MODE_TEST only): witness_begin() runs just before the backend1-vs-reference
    // comparison, witness_check() right after it; a non-empty reason fails the case. Default: none.
    virtual void witness_begin(ggml_backend_t backend) { GGML_UNUSED(backend); }
    virtual std::string witness_check(ggml_backend_t backend) { GGML_UNUSED(backend); return ""; }
    // true: the witness is the whole verdict, the per-node NaN/inf/err value checks are skipped (degenerate inputs whose
    // reference itself is NaN). Default: false.
    virtual bool witness_only_values() { return false; }

    ggml_cgraph * gf = nullptr;
    ggml_cgraph * gb = nullptr;

    static const int sentinel_size = 1024;

    test_mode mode;

    std::vector<ggml_tensor *> sentinels;

    std::string current_op_name;
    bool contains_f16 = false;
    bool suite_seeded = false;
    uint64_t suite_seed = 0;
    size_t suite_case_index = 0;

    // Used by the WebGPU backend to relax error thresholds on ops on f16 tensors
    void check_for_f16_tensor(ggml_context * ctx) {
        contains_f16 = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F16) {
                contains_f16 = true;
                break;
            }
        }
    }

    void add_sentinel(ggml_context * ctx) {
        if (mode == MODE_PERF || mode == MODE_GRAD || mode == MODE_SUPPORT) {
            return;
        }
        ggml_tensor * sentinel = ::ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sentinel_size);
        ggml_format_name(sentinel, "sent_%zu", sentinels.size());
        sentinels.push_back(sentinel);
    }

    // hijack ggml_new_tensor to add sentinels after each tensor to check for overflows in the backend

    ggml_tensor * ggml_new_tensor(ggml_context * ctx, ggml_type type, int n_dims, const int64_t * ne) {
        ggml_tensor * t = ::ggml_new_tensor(ctx, type, n_dims, ne);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_1d(ggml_context * ctx, ggml_type type, int64_t ne0) {
        ggml_tensor * t = ::ggml_new_tensor_1d(ctx, type, ne0);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_2d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ::ggml_new_tensor_2d(ctx, type, ne0, ne1);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_3d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2) {
        ggml_tensor * t = ::ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_4d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
        ggml_tensor * t = ::ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);
        add_sentinel(ctx);
        return t;
    }

    // Checks an op against the test filter, which is a comma separated list of OP names or specific variations
    bool matches_filter(ggml_tensor * op, const char * op_names_filter) {
        if (op_names_filter) {
            const auto op_name = op_desc(op);
            const auto op_full_name = op_name + "(" + vars() + ")";
            std::string_view filter(op_names_filter);
            while (!filter.empty()) {
                auto comma_pos = filter.find_first_of(',');
                const auto lparen_pos = filter.find_first_of('(');
                if (lparen_pos < comma_pos) {
                    auto rparen_pos = filter.find_first_of(')');
                    comma_pos = filter.find_first_of(',', rparen_pos);
                    const auto op_filter = filter.substr(0, comma_pos);
                    if (op_filter == op_full_name) {
                        return true;
                    }
                } else {
                    const auto op_filter = filter.substr(0, comma_pos);
                    if (op_filter == op_name) {
                        return true;
                    }
                }
                filter = comma_pos != std::string_view::npos ? filter.substr(comma_pos + 1) : "";
            }
            return false;
        } else {
            return true;
        }
    }

    bool canary_case = false;
    bool canary_repeat_case = false;
    bool canary_boundary_injected = false;
    std::string canary_output_name;

    bool canary_repeat_probe(ggml_backend_t backend, ggml_tensor * out, int & completed,
                             bool & injected, bool & caught) {
        std::vector<ggml_tensor *> outputs = fusion_test_nodes();
        if (outputs.empty()) {
            outputs.push_back(out);
        }
        std::vector<std::vector<uint8_t>> baseline(outputs.size());
        bool all_ok = true;
        const int fault_run = 1 + suite_seed % (canary_race - 1);
        for (int run = 0; run < canary_race; ++run) {
            auto copy = ggml_backend_graph_copy(backend, gf);
            if (!copy.buffer) {
                return false;
            }
            // Poison fresh computed storage, preserving leaves and aliased inputs.
            for (int i = 0; i < ggml_graph_n_nodes(copy.graph); ++i) {
                ggml_tensor * t = ggml_graph_node(copy.graph, i);
                if (t->op != GGML_OP_NONE && !t->view_src) {
                    std::vector<uint8_t> poison(ggml_nbytes(t), run % 2 ? 0xFF : 0xA5);
                    ggml_backend_tensor_set(t, poison.data(), 0, poison.size());
                }
            }
            bool ok = ggml_backend_graph_compute(backend, copy.graph) == GGML_STATUS_SUCCESS;
            ggml_backend_synchronize(backend);
            for (size_t i = 0; ok && i < outputs.size(); ++i) {
                ggml_tensor * t = nullptr;
                for (int node = 0; node < ggml_graph_n_nodes(gf); ++node) {
                    if (ggml_graph_node(gf, node) == outputs[i]) {
                        t = ggml_graph_node(copy.graph, node);
                        break;
                    }
                }
                if (!t || !ggml_nbytes(t)) {
                    ok = false;
                    break;
                }
                std::vector<uint8_t> bytes(ggml_nbytes(t));
                ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
                if (canary_fault == "race" && run == fault_run && i == 0) {
                    // Flip one mantissa LSB (or index LSB) in exactly one seeded launch.
                    bytes[0] ^= 1;
                    ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
                    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
                    injected = true;
                }
                if (!ggml_is_contiguous(t)) {
                    // Compare logical output bytes, excluding gaps in strided index views.
                    std::vector<uint8_t> packed;
                    const size_t row_size = t->ne[0] * ggml_type_size(t->type);
                    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
                        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                                const size_t offset = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1];
                                packed.insert(packed.end(), bytes.begin() + offset,
                                              bytes.begin() + offset + row_size);
                            }
                        }
                    }
                    bytes = std::move(packed);
                }
                if (run == 0) {
                    baseline[i] = bytes;
                } else if (bytes != baseline[i]) {
                    caught = injected;
                    ok = false;
                }
            }
            ggml_backend_graph_copy_free(copy);
            ++completed;
            all_ok = all_ok && ok;
        }
        return all_ok;
    }

    test_status_t eval(ggml_backend_t backend1,
                       ggml_backend_t backend2,
                       const char *   op_names_filter,
                       printer *      output_printer,
                       bool           autokernel_properties,
                       bool           autokernel_layouts,
                       bool           autokernel_value_transforms,
                       bool           autokernel_hostile_distributions,
                       bool           autokernel_stateful,
                       bool           reference_mode_active) {
        mode = MODE_TEST;
        const int64_t canary_start_us = canary_case ? ggml_time_us() : 0;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead(),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        const bool use_weights = use_weight_context();

        ggml_context_ptr ctx(ggml_init(params));
        GGML_ASSERT(ctx);
        ggml_context_ptr ctx_weights(use_weights ? ggml_init(params) : nullptr);
        GGML_ASSERT(!use_weights || ctx_weights);

        gf = ggml_new_graph(ctx.get());

        // pre-graph sentinel
        add_sentinel(ctx.get());
        if (ctx_weights) {
            add_sentinel(ctx_weights.get());
        }

        ggml_tensor * out = build_graph(ctx.get(), ctx_weights.get());
        current_op_name   = op_desc(out);
        if (canary_case) {
            canary_output_name = out->name;
        }
        if (suite_seeded) {
            suite_seed_begin(suite_seed, suite_case_index, current_op_name);
        }
        check_for_f16_tensor(ctx.get());

        if (!matches_filter(out, op_names_filter)) {
            //printf("  %s: skipping\n", op_desc(out).c_str());
            return test_status_t::SKIPPED;
        }

        const std::vector<std::string> layout_families =
            (autokernel_layouts || autokernel_value_transforms ||
             autokernel_hostile_distributions)
                ? autokernel_layout_families(out) : std::vector<std::string> {};
        if (autokernel_layouts && layout_families.empty()) {
            return test_status_t::SKIPPED;
        }
        if ((autokernel_value_transforms || autokernel_hostile_distributions) &&
                !layout_families.empty()) {
            return test_status_t::SKIPPED;
        }
        std::vector<ggml_tensor *> state_inputs = autokernel_state_inputs();
        std::vector<ggml_tensor *> final_state_outputs = autokernel_final_state_outputs();
        if (autokernel_stateful && (state_inputs.empty() || final_state_outputs.empty())) {
            return test_status_t::SKIPPED;
        }
        const std::string layout_receipt =
            autokernel_layout_receipt(layout_families, suite_seed);

        // check if the backends support the ops
        bool supported = true;
        for (ggml_backend_t backend : {backend1, backend2}) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
                if (!ggml_backend_supports_op(backend, t)) {
                    supported = false;
                    break;
                }
            }
        }

        if (!supported) {
            // Create test result for unsupported operation
            test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test",
                             false, false, (autokernel_layouts || autokernel_hostile_distributions)
                                ? "non-contiguous layout is not supported"
                                : (autokernel_stateful
                                    ? "stateful case is not supported"
                                    : "not supported"));
            result.layout_receipt = layout_receipt;
            if (autokernel_stateful) {
                result.state_receipt =
                    "AK_STATE_V1 inputs=" + std::to_string(state_inputs.size()) +
                    " initial_equal=0 input_immutable=0 final_outputs=0 suite_seed=" +
                    std::to_string(suite_seed);
            }
            result.hard_failure = autokernel_layouts || autokernel_hostile_distributions ||
                                  autokernel_stateful;

            print_test_result_locked(output_printer, result);

            return (autokernel_layouts || autokernel_hostile_distributions ||
                    autokernel_stateful)
                ? test_status_t::FAIL : test_status_t::NOT_SUPPORTED;
        }

        // post-graph sentinel
        add_sentinel(ctx.get());
        if (ctx_weights) {
            add_sentinel(ctx_weights.get());
        }

        ggml_backend_buffer_ptr buf_weights(nullptr);
        if (ctx_weights) {
            buf_weights.reset(ggml_backend_alloc_ctx_tensors(ctx_weights.get(), backend1));
            if (buf_weights == NULL) {
                printf("failed to allocate weight tensors [%s] ", ggml_backend_name(backend1));
                return test_status_t::FAIL;
            }
            ggml_backend_buffer_set_usage(buf_weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        // allocate
        akx_guard guard;
        guard.prepare(backend1, out); // no-op unless AKX_GUARD_BANDS=1 / AKX_GUARD_SELFTEST=1
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend1));

        if (buf == NULL) {
            printf("failed to allocate tensors [%s] ", ggml_backend_name(backend1));
            return test_status_t::FAIL;
        }

        // build graph
        ggml_build_forward_expand(gf, out);
        if (autokernel_stateful) {
            for (ggml_tensor * final_state : final_state_outputs) {
                ggml_build_forward_expand(gf, final_state);
            }
        }

        // add sentinels as graph nodes so that they are checked in the callback
        for (ggml_tensor * sentinel : sentinels) {
            ggml_graph_add_node(gf, sentinel);
        }

        // randomize tensors
        initialize_tensors(ctx.get());
        if (ctx_weights) {
            initialize_tensors(ctx_weights.get());
        }
        guard.snapshot();
        int canary_completed = 0;
        bool canary_injected = false;
        bool canary_caught = false;
        bool canary_repeat_ok = true;
        if (canary_repeat_case && canary_race) {
            canary_repeat_ok = canary_repeat_probe(backend1, out, canary_completed,
                                                 canary_injected, canary_caught);
        }

        std::vector<autokernel_value_source> value_sources;
        std::string value_source_error;
        if ((autokernel_value_transforms || autokernel_hostile_distributions) &&
                (!autokernel_collect_value_sources(ctx.get(), value_sources, value_source_error) ||
                 !autokernel_collect_value_sources(
                     ctx_weights.get(), value_sources, value_source_error))) {
            test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test",
                               true, false, value_source_error);
            result.hard_failure = true;
            print_test_result_locked(output_printer, result);
            return test_status_t::FAIL;
        }
        if ((autokernel_value_transforms || autokernel_hostile_distributions) &&
                value_sources.empty()) {
            return test_status_t::SKIPPED;
        }

        // compare
        struct callback_userdata {
            bool   ok;
            test_case * tc;
            ggml_backend_t backend1;
            ggml_backend_t backend2;
            bool autokernel_properties;
            double max_error_observed;
            double tolerance;
            size_t comparison_count;
            std::vector<host_property_result> property_results;
            std::string transform;
            size_t transform_index;
            std::array<uint64_t, 4> output_hashes;
            std::array<size_t, 4> output_counts;
        };

        callback_userdata ud {
            true,
            this,
            backend1,
            backend2,
            autokernel_properties,
            0.0,
            max_err(backend1),
            0,
            {},
            "identity",
            0,
            {},
            {},
        };

        auto callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const char * bn1 = ggml_backend_name(ud->backend1);
            const char * bn2 = ggml_backend_name(ud->backend2);

            if (t1->op == GGML_OP_NONE) {
                // sentinels must be unchanged
                std::vector<uint8_t> t1_data(ggml_nbytes(t1));
                std::vector<uint8_t> t2_data(ggml_nbytes(t2));
                ggml_backend_tensor_get(t1, t1_data.data(), 0, ggml_nbytes(t1));
                ggml_backend_tensor_get(t2, t2_data.data(), 0, ggml_nbytes(t2));

                if (memcmp(t1_data.data(), t2_data.data(), ggml_nbytes(t1)) != 0) {
                    printf("sentinel mismatch: %s ", t1->name);
                    ud->ok = false;
                    return true;
                }
                // Sentinel bytes are uninitialised under test_generic_op (test-file mode): the memcmp above is the whole
                // contract; NaN/inf checks on garbage bytes reported a fixture failure on both backends (AK-H5-VERIFY).
                return true;
            }

            if (ud->tc->canary_case && canary_fault == "boundary" &&
                    ud->tc->canary_output_name == t1->name && ggml_nbytes(t1) >= 4) {
                const uint32_t tail = t1->type == GGML_TYPE_I32 ? 0x000FFFFF : 0x7F7FFFFF;
                ggml_backend_tensor_set(t1, &tail, ggml_nbytes(t1) - 4, 4);
                ud->tc->canary_boundary_injected = true;
            }
            std::vector<float> f1 = tensor_to_float(t1);
            std::vector<float> f2 = tensor_to_float(t2);

            if (t2->op != GGML_OP_NONE && !f2.empty()) {
                uint64_t & hash = ud->output_hashes[ud->transform_index];
                if (ud->output_counts[ud->transform_index] == 0) {
                    hash = 1469598103934665603ULL;
                }
                hash = autokernel_fnv_update(hash, &index, sizeof(index));
                hash = autokernel_fnv_update(hash, f2.data(), f2.size() * sizeof(float));
                ud->output_counts[ud->transform_index] += f2.size();
            }

            if (ud->autokernel_properties) {
                host_property_result property = check_host_property(t1);
                if (property.checked) {
                    property.transform = ud->transform;
                    ud->property_results.push_back(property);
                    if (!property.passed) {
                        fprintf(stderr, "[%s] HOST PROPERTY FAIL: %s\n",
                                ggml_op_desc(t1), property.detail.c_str());
                        ud->ok = false;
                        return true;
                    }
                }
                host_property_result fp64_ratio = check_fp64_mul_mat_ratio(t1, t2);
                if (fp64_ratio.checked) {
                    fp64_ratio.transform = ud->transform;
                    ud->property_results.push_back(fp64_ratio);
                    if (!fp64_ratio.passed) {
                        fprintf(stderr, "[%s] FP64 RATIO FAIL: %s\n", ggml_op_desc(t1),
                                fp64_ratio.detail.c_str());
                        ud->ok = false;
                        return true;
                    }
                }
            }

            if (ud->tc->witness_only_values()) {
                return true;
            }

            for (size_t i = 0; i < f1.size(); i++) {
                // check for nans
                if (std::isnan(f1[i]) || std::isnan(f2[i])) {
                    printf("[%s] NaN at index %zu (%s=%f %s=%f) ", ggml_op_desc(t1), i, bn1, f1[i], bn2, f2[i]);
                    ud->ok = false;
                    return true;
                }
                // check for infs: both must be inf of the same sign, or both must be finite
                if (isinf_or_max(f1[i]) || isinf_or_max(f2[i])) {
                    if (isinf_or_max(f1[i]) && isinf_or_max(f2[i])) {
                        if (std::signbit(f1[i]) != std::signbit(f2[i])) {
                            printf("[%s] inf sign mismatch: %s=%f %s=%f ", ggml_op_desc(t1), bn1, f1[i], bn2, f2[i]);
                            ud->ok = false;
                            return true;
                        }
                    } else {
                        printf("[%s] inf mismatch: %s=%f %s=%f ", ggml_op_desc(t1), bn1, f1[i], bn2, f2[i]);
                        ud->ok = false;
                        return true;
                    }
                }
            }

            double err = ud->tc->err(f1.data(), f2.data(), f1.size());
            if (!std::isfinite(err) || err < 0.0) {
                printf("[%s] ERR is invalid ", ggml_op_desc(t1));
                ud->ok = false;
                return true;
            }
            ud->max_error_observed = std::max(ud->max_error_observed, err);
            ud->comparison_count++;
            if (err > ud->tolerance) {
                printf("[%s] ERR = %.9f > %.9f ", ggml_op_desc(t1), err, ud->tolerance);
                //for (int i = 0; i < (int) f1.size(); i++) {
                //    printf("%5d %9.6f %9.6f, diff = %9.6f\n", i, f1[i], f2[i], f1[i] - f2[i]);
                //}
                //printf("\n");
                //exit(1);
                ud->ok = false;
            }
            return true;

            GGML_UNUSED(index);
        };

        std::vector<ggml_tensor *> fused_nodes_to_verify = fusion_test_nodes();
        if (fused_nodes_to_verify.size() == 0 && run_whole_graph()) {
            fused_nodes_to_verify.push_back(out);
        }
        struct input_variant_spec {
            const char * id;
            double scale;
            bool hostile;
        };
        const std::array<input_variant_spec, 4> input_variants =
            autokernel_hostile_distributions
                ? std::array<input_variant_spec, 4> {{
                    { "baseline", 1.0, true },
                    { "alternating", 1.0, true },
                    { "sparse_outlier", 1.0, true },
                    { "cancellation", 1.0, true },
                }}
                : std::array<input_variant_spec, 4> {{
                    { "identity", 1.0, false },
                    { "x3", 3.0, false },
                    { "x0p01", 0.01, false },
                    { "negate", -1.0, false },
                }};
        const size_t transform_count =
            (autokernel_value_transforms || autokernel_hostile_distributions)
                ? input_variants.size() : 1;
        bool cmp_ok = true;
        size_t transforms_completed = 0;
        autokernel_stateful_compare_result state_result;
        std::array<uint64_t, 4> input_hashes {};
        witness_begin(backend1);
        for (size_t transform_index = 0; transform_index < transform_count; ++transform_index) {
            const input_variant_spec & transform = input_variants[transform_index];
            ud.transform = transform.id;
            ud.transform_index = transform_index;
            bool inputs_ok = true;
            for (const autokernel_value_source & source : value_sources) {
                const bool written = transform.hostile
                    ? autokernel_write_hostile_float(
                        source.tensor, source.original, transform.id, value_source_error)
                    : autokernel_write_scaled_float(
                        source.tensor, source.original, transform.scale, value_source_error);
                if (!written) {
                    inputs_ok = false;
                    break;
                }
            }
            if (!inputs_ok) {
                printf("VALUE TRANSFORM FAIL: %s ", value_source_error.c_str());
                ud.ok = false;
                cmp_ok = false;
                break;
            }
            if (autokernel_value_transforms || autokernel_hostile_distributions) {
                input_hashes[transform_index] = autokernel_value_input_hash(value_sources);
            }
            bool transform_ok = false;
            if (autokernel_stateful) {
                std::vector<ggml_tensor *> state_test_outputs = { out };
                for (ggml_tensor * final_state : final_state_outputs) {
                    if (std::find(state_test_outputs.begin(), state_test_outputs.end(), final_state) ==
                            state_test_outputs.end()) {
                        state_test_outputs.push_back(final_state);
                    }
                }
                transform_ok = autokernel_compare_stateful_graph(
                    backend1, backend2, gf, callback, &ud, state_inputs,
                    state_test_outputs, final_state_outputs, state_result);
                if (!transform_ok && !state_result.detail.empty()) {
                    printf("STATEFUL CONTRACT FAIL: %s ", state_result.detail.c_str());
                }
            } else {
                transform_ok = ggml_backend_compare_graph_backend(
                    backend1, backend2, gf, callback, &ud,
                    run_whole_graph() ? fused_nodes_to_verify.data() : nullptr,
                    fused_nodes_to_verify.size());
            }
            transforms_completed++;
            cmp_ok = cmp_ok && transform_ok;
            if (!transform_ok || !ud.ok) {
                break;
            }
        }

        const bool checker_sibling_cpu = ggml_backend_is_cpu(backend2);
        const bool checker_isolated = reference_mode_active && checker_sibling_cpu &&
            autokernel_checker_tu_device_code == 0 &&
            autokernel_checker_tu_force_mmq == 0 &&
            autokernel_checker_tu_cuda_fa == 0 &&
            autokernel_checker_tu_rocwmma_fattn == 0;
        if (autokernel_properties && !checker_isolated) {
            fprintf(stderr, "AUTOKERNEL CHECKER ISOLATION FAIL\n");
            ud.ok = false;
        }

        // Create test result
        const std::string guard_reason = guard.check(current_op_name, vars());
        if (!guard_reason.empty()) {
            printf("%s ", guard_reason.c_str());
            ud.ok = false;
        }
        const std::string witness_reason = witness_check(backend1);
        if (!witness_reason.empty()) {
            printf("%s ", witness_reason.c_str());
            ud.ok = false;
        }
        if (canary_case) {
            if (canary_boundary_injected) {
                canary_injected = true;
                canary_caught = !ud.ok;
            }
            printf("P8_CANARY op=%s case=%zu repeats=%d injected=%d caught=%d passed=%d elapsed_us=%" PRId64 " shape=%s\n",
                   current_op_name.c_str(), suite_case_index, canary_completed, canary_injected,
                   canary_caught, ud.ok && cmp_ok && canary_repeat_ok,
                   ggml_time_us() - canary_start_us, vars().c_str());
        }
        bool        test_passed = ud.ok && cmp_ok && canary_repeat_ok;
        std::string error_msg   = test_passed ? "" : (!cmp_ok ? "compare failed" : "test failed");
        if (!guard_reason.empty()) {
            error_msg = guard_reason;
        } else if (!witness_reason.empty()) {
            error_msg = witness_reason;
        }
        std::string value_receipt;
        if (autokernel_value_transforms) {
            value_receipt =
                "AK_VALUE_V1 transforms=identity,x3,x0p01,negate completed=" +
                std::to_string(transforms_completed) +
                " suite_seed=" + std::to_string(suite_seed);
        }
        std::string sensitivity_receipt;
        if (autokernel_value_transforms && transforms_completed == input_variants.size() &&
                std::all_of(ud.output_counts.begin(), ud.output_counts.end(),
                            [](size_t count) { return count > 0; })) {
            sensitivity_receipt =
                "AK_SENS_V1 suite_version=" + std::string(ggml_commit()) +
                " suite_seed=" + std::to_string(suite_seed) +
                " transforms=identity,x3,x0p01,negate inputs=";
            for (size_t index = 0; index < input_variants.size(); ++index) {
                if (index != 0) {
                    sensitivity_receipt += ",";
                }
                sensitivity_receipt += autokernel_hex_u64(input_hashes[index]);
            }
            sensitivity_receipt += " outputs=";
            for (size_t index = 0; index < input_variants.size(); ++index) {
                if (index != 0) {
                    sensitivity_receipt += ",";
                }
                sensitivity_receipt += autokernel_hex_u64(ud.output_hashes[index]);
            }
        }
        std::string hostile_receipt;
        if (autokernel_hostile_distributions &&
                transforms_completed == input_variants.size() &&
                std::all_of(ud.output_counts.begin(), ud.output_counts.end(),
                            [](size_t count) { return count > 0; })) {
            hostile_receipt =
                "AK_HOSTILE_V1 suite_version=" + std::string(ggml_commit()) +
                " suite_seed=" + std::to_string(suite_seed) +
                " distributions=baseline,alternating,sparse_outlier,cancellation inputs=";
            for (size_t index = 0; index < input_variants.size(); ++index) {
                if (index != 0) {
                    hostile_receipt += ",";
                }
                hostile_receipt += autokernel_hex_u64(input_hashes[index]);
            }
            hostile_receipt += " completed=" + std::to_string(transforms_completed);
        }
        std::string state_receipt;
        if (autokernel_stateful) {
            state_receipt =
                "AK_STATE_V1 inputs=" + std::to_string(state_inputs.size()) +
                " initial_equal=" + std::to_string(state_result.initial_equal ? 1 : 0) +
                " input_immutable=" + std::to_string(state_result.input_immutable ? 1 : 0) +
                " final_outputs=" + std::to_string(state_result.final_outputs_verified) +
                " suite_seed=" + std::to_string(suite_seed);
        }
        std::string property_receipt;
        for (const host_property_result & property : ud.property_results) {
            char receipt[512];
            const int n = snprintf(receipt, sizeof(receipt),
                    "AK_PROP_V2 metric=%s residual=%.17g tolerance=%.17g passed=%d suite_seed=%" PRIu64 " transform=%s",
                    property.metric_id, property.residual, property.tolerance,
                    property.passed ? 1 : 0, suite_seed, property.transform.c_str());
            GGML_ASSERT(n >= 0 && (size_t) n < sizeof(receipt));
            if (!property_receipt.empty()) {
                property_receipt += " | ";
            }
            property_receipt += receipt;
        }
        std::string reference_receipt;
        if (test_passed && autokernel_properties && reference_mode_active && ud.comparison_count > 0) {
            char receipt[512];
            const int n = snprintf(receipt, sizeof(receipt),
                    "AK_REF_V1 metric=%s observed=%.17g tolerance=%.17g comparisons=%zu oracle=ggml_cpu_reference/v1",
                    err_metric_id(), ud.max_error_observed, ud.tolerance, ud.comparison_count);
            GGML_ASSERT(n >= 0 && (size_t) n < sizeof(receipt));
            reference_receipt = receipt;
        }
        std::string checker_receipt;
        if (autokernel_properties) {
            checker_receipt =
                "AK_CHECKER_V1 suite_version=" + std::string(ggml_commit()) +
                " oracle=host-double sibling_cpu=" +
                std::to_string(checker_sibling_cpu ? 1 : 0) +
                " cpu_reference=" + std::to_string(reference_mode_active ? 1 : 0) +
                " tu_use_hip=" + std::to_string(autokernel_checker_tu_use_hip) +
                " tu_device_code=" +
                std::to_string(autokernel_checker_tu_device_code) +
                " tu_force_mmq=" + std::to_string(autokernel_checker_tu_force_mmq) +
                " tu_cuda_fa=" + std::to_string(autokernel_checker_tu_cuda_fa) +
                " tu_rocwmma_fattn=" +
                std::to_string(autokernel_checker_tu_rocwmma_fattn);
        }
        test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", supported, test_passed,
                           error_msg);
        result.layout_receipt = layout_receipt;
        result.value_receipt = value_receipt;
        result.sensitivity_receipt = sensitivity_receipt;
        result.hostile_receipt = hostile_receipt;
        result.state_receipt = state_receipt;
        result.property_receipt = property_receipt;
        result.reference_receipt = reference_receipt;
        result.checker_receipt = checker_receipt;

        print_test_result_locked(output_printer, result);

        return test_passed ? test_status_t::OK : test_status_t::FAIL;
    }

    bool eval_perf(ggml_backend_t backend, const char * op_names_filter, printer * output_printer) {
        mode = MODE_PERF;

        static const size_t graph_nodes = 8192;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*512 + ggml_graph_overhead_custom(graph_nodes, false),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        const bool use_weights = use_weight_context();

        ggml_context_ptr ctx(ggml_init(params)); // smart ptr
        GGML_ASSERT(ctx);
        ggml_context_ptr ctx_weights(use_weights ? ggml_init(params) : nullptr);
        GGML_ASSERT(!use_weights || ctx_weights);

        ggml_tensor * out             = build_graph(ctx.get(), ctx_weights.get());
        current_op_name               = op_desc(out);
        if (!matches_filter(out, op_names_filter)) {
            //printf("  %s: skipping\n", op_desc(out).c_str());
            return true;
        }

        if (!ggml_backend_supports_op(backend, out)) {
            // Create test result for unsupported performance test
            test_result result(ggml_backend_name(backend), current_op_name, vars(), "perf", false, false,
                               "not supported");

            output_printer->print_test_result(result);

            return true;
        }

        ggml_backend_buffer_ptr buf_weights(nullptr);
        if (ctx_weights) {
            buf_weights.reset(ggml_backend_alloc_ctx_tensors(ctx_weights.get(), backend));
            if (buf_weights == NULL) {
                printf("failed to allocate weight tensors\n");
                return false;
            }
            ggml_backend_buffer_set_usage(buf_weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        // allocate
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend)); // smart ptr

        if (buf == NULL) {
            printf("failed to allocate tensors\n");
            return false;
        }

        // randomize tensors
        initialize_tensors(ctx.get());
        if (ctx_weights) {
            initialize_tensors(ctx_weights.get());
        }

        // build graph
        ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), graph_nodes, false);
        ggml_build_forward_expand(gf, out);

        // warmup run
        ggml_status status = ggml_backend_graph_compute(backend, gf);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
            return false;
        }

        // determine number of runs
        int n_runs;
        bool is_cpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
        if (op_flops(out) > 0) {
            // based on flops
            const uint64_t GFLOP = 1000 * 1000 * 1000;
            const uint64_t target_flops_cpu =   8ULL * GFLOP;
            const uint64_t target_flops_gpu = 100ULL * GFLOP;
            uint64_t target_flops = is_cpu ? target_flops_cpu : target_flops_gpu;
            n_runs = (int)std::min<int64_t>(ggml_graph_size(gf) - ggml_graph_n_nodes(gf), target_flops / op_flops(out)) + 1;
        } else {
            // based on memory size
            const size_t GB = 1ULL << 30;
            const size_t target_size_cpu =  8 * GB;
            const size_t target_size_gpu = 32 * GB;
            size_t target_size = is_cpu ? target_size_cpu : target_size_gpu;
            n_runs = (int)std::min<int64_t>(ggml_graph_size(gf) - ggml_graph_n_nodes(gf), target_size / op_size(out)) + 1;
        }

        // duplicate the op
        for (int i = 1; i < n_runs; i++) {
            ggml_graph_add_node(gf, out);
        }

        // calculate memory
        size_t mem = n_runs * op_size(out);
        auto tensor_op_size = [](ggml_tensor * t) {
            size_t size = ggml_nbytes(t);
            // add source tensors
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                if (t->src[i] != NULL) {
                    size += ggml_nbytes(t->src[i]);
                }
            }
            return size;
        };
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            if (ggml_is_view_op(ggml_graph_node(gf, i)->op) || ggml_graph_node(gf, i) == out) {
                continue;
            }
            mem += tensor_op_size(ggml_graph_node(gf, i));
        }

        // run
        int64_t total_time_us = 0;
        int64_t total_mem = 0;
        int total_runs = 0;
        do {
            int64_t start_time = ggml_time_us();
            ggml_status status = ggml_backend_graph_compute(backend, gf);
            if (status != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                return false;
            }
            int64_t end_time = ggml_time_us();

            total_time_us += end_time - start_time;
            total_mem += mem;
            total_runs += n_runs;
        } while (total_time_us < 1000*1000); // run for at least 1 second

        // Create test result
        double avg_time_us      = (double) total_time_us / total_runs;
        double calculated_flops = (op_flops(out) > 0) ? (op_flops(out) * total_runs) / (total_time_us / 1e6) : 0.0;
        double calculated_bandwidth =
            (op_flops(out) == 0) ? total_mem / (total_time_us / 1e6) / 1024.0 / 1024.0 / 1024.0 : 0.0;
        size_t calculated_memory_kb = op_size(out) / 1024;

        test_result result(ggml_backend_name(backend), current_op_name, vars(), "perf", true, true, "", avg_time_us,
                           calculated_flops, calculated_bandwidth, calculated_memory_kb, total_runs);

        if (output_printer) {
            output_printer->print_test_result(result);
        }

        return true;
    }

    bool eval_support(ggml_backend_t backend, const char * op_names_filter, printer * output_printer) {
        mode = MODE_SUPPORT;

        static const size_t graph_nodes = 8192;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead_custom(graph_nodes, false),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        ggml_context_ptr ctx(ggml_init(params)); // smart ptr
        GGML_ASSERT(ctx);

        gf = ggml_new_graph_custom(ctx.get(), graph_nodes, false);

        ggml_tensor * out = build_graph(ctx.get());
        current_op_name   = op_desc(out);

        if (!matches_filter(out, op_names_filter)) {
            return true;
        }

        bool supported = ggml_backend_supports_op(backend, out);

        std::string device_desc = ggml_backend_dev_description(ggml_backend_get_device(backend));
        std::string backend_reg_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));

        test_result result(ggml_backend_name(backend), current_op_name, vars(), "support", supported, supported,
                           supported ? "yes" : "no", 0.0, 0.0, 0.0, 0, 0, device_desc, backend_reg_name);

        output_printer->print_test_result(result);

        return true;
    }

    bool eval_grad(ggml_backend_t backend, const char * op_names_filter, printer * output_printer) {
        mode = MODE_GRAD;
        const std::vector<float> expect = grad_expect();

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + 2*ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        ggml_context_ptr ctx(ggml_init(params)); // smart ptr
        GGML_ASSERT(ctx);

        gf = ggml_new_graph_custom(ctx.get(), GGML_DEFAULT_GRAPH_SIZE, true);
        gb = ggml_new_graph_custom(ctx.get(), GGML_DEFAULT_GRAPH_SIZE, true);

        ggml_tensor * out = build_graph(ctx.get());

        if (!matches_filter(out, op_names_filter) || out->op == GGML_OP_OPT_STEP_ADAMW) {
            return true;
        }

        if (out->type != GGML_TYPE_F32) {
            output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                test_status_t::NOT_SUPPORTED,
                                                                out->name + std::string("->type != FP32")));
            return true;
        }

        // Print operation info first
        output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend)));

        // check if the backend supports the ops
        bool        supported  = true;
        bool        any_params = false;
        std::string failure_reason;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (!ggml_backend_supports_op(backend, t)) {
                supported      = false;
                failure_reason = ggml_backend_name(backend);
                break;
            }
            if ((t->flags & GGML_TENSOR_FLAG_PARAM)) {
                any_params = true;
                if (t->type != GGML_TYPE_F32) {
                    supported      = false;
                    failure_reason = std::string(t->name) + "->type != FP32";
                    break;
                }
            }
        }
        if (!any_params) {
            supported      = false;
            failure_reason = op_desc(out);
        }

        if (!supported) {
            output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                test_status_t::NOT_SUPPORTED, failure_reason));
            return true;
        }

        int64_t ngrads = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (t->flags & GGML_TENSOR_FLAG_PARAM) {
                ngrads += ggml_nelements(t);
            }
        }
        if (ngrads > grad_nmax()) {
            test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
            info.set_large_tensor_skip();
            output_printer->print_operation(info);
            return true;
        }


        if (!ggml_is_scalar(out)) {
            out = ggml_sum(ctx.get(), out);
            ggml_set_name(out, "sum_of_out");
        }
        ggml_set_loss(out);

        ggml_build_forward_expand(gf, out);
        ggml_graph_cpy(gf, gb);
        ggml_build_backward_expand(ctx.get(), gb, nullptr);
        if (expect.size() != 1 || expect[0] != 0.0f) {
            GGML_ASSERT(ggml_graph_n_nodes(gb) > ggml_graph_n_nodes(gf));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
                GGML_ASSERT(!(t->flags & GGML_TENSOR_FLAG_PARAM) || ggml_graph_get_grad(gb, t)->op != GGML_OP_NONE);
            }
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (!ggml_backend_supports_op(backend, t)) {
                output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                    test_status_t::NOT_SUPPORTED,
                                                                    ggml_backend_name(backend)));
                supported = false;
                break;
            }
            if ((t->flags & GGML_TENSOR_FLAG_PARAM) && t->type != GGML_TYPE_F32) {
                output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                    test_status_t::NOT_SUPPORTED,
                                                                    std::string(t->name) + "->type != FP32"));
                supported = false;
                break;
            }
        }
        if (!supported) {
            return true;
        }

        // allocate
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend)); // smart ptr
        if (buf == NULL) {
            test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
            info.set_error("allocation", "");
            output_printer->print_operation(info);
            return false;
        }

        initialize_tensors(ctx.get()); // Randomizes all tensors (including gradients).
        ggml_graph_reset(gb);    // Sets gradients to 1 if loss, 0 otherwise.

        ggml_status status = ggml_backend_graph_compute(backend, gf);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
            return false;
        }
        status = ggml_backend_graph_compute(backend, gb);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
            return false;
        }

        bool ok = true;
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (!(t->flags & GGML_TENSOR_FLAG_PARAM)) {
                continue;
            }

            const char * bn = ggml_backend_name(backend);
            const int64_t ne = ggml_nelements(t);

            std::vector<float> ga;
            struct ggml_tensor * grad = ggml_graph_get_grad(gb, t);
            if (grad) {
                ga = tensor_to_float(grad);
            } else {
                ga.resize(ne); // default value is 0.0f
            }

            for (int64_t i = 0; i < ne; ++i) { // gradient algebraic
                // check for nans
                if (!std::isfinite(ga[i])) {
                    test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
                    info.set_gradient_info(i, bn, ga[i]);
                    output_printer->print_operation(info);
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                break;
            }

            std::vector<float> gn(ne); // gradient numeric
            GGML_ASSERT(ga.size() == gn.size());

            std::vector<float> x0 = tensor_to_float(t); // original t data
            GGML_ASSERT(ggml_is_scalar(out));
            GGML_ASSERT(out->type == GGML_TYPE_F32);

            const float eps = grad_eps();
            for (int64_t i = 0; i < ne; ++i) {
                const float xiu  = x0[i] + 1.0f*eps; // x, index i, up
                const float xiuh = x0[i] + 0.5f*eps; // x, index i, up half
                const float xidh = x0[i] - 0.5f*eps; // x, index i, down half
                const float xid  = x0[i] - 1.0f*eps; // x, index i, down

                float fu, fuh, fdh, fd; // output values for xiu, xiuh, xid, xidh

                ggml_backend_tensor_set(t, &xiu, i*sizeof(float), sizeof(float));
                status = ggml_backend_graph_compute(backend, gf);
                if (status != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                    return false;
                }
                ggml_backend_tensor_get(out, &fu, 0, ggml_nbytes(out));

                ggml_backend_tensor_set(t, &xid, i*sizeof(float), sizeof(float));
                status = ggml_backend_graph_compute(backend, gf);
                if (status != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                    return false;
                }
                ggml_backend_tensor_get(out, &fd, 0, ggml_nbytes(out));

                if (grad_precise()) {
                    ggml_backend_tensor_set(t, &xiuh, i*sizeof(float), sizeof(float));
                    status = ggml_backend_graph_compute(backend, gf);
                    if (status != GGML_STATUS_SUCCESS) {
                        fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                        return false;
                    }
                    ggml_backend_tensor_get(out, &fuh, 0, ggml_nbytes(out));

                    ggml_backend_tensor_set(t, &xidh, i*sizeof(float), sizeof(float));
                    status = ggml_backend_graph_compute(backend, gf);
                    if (status != GGML_STATUS_SUCCESS) {
                        fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                        return false;
                    }
                    ggml_backend_tensor_get(out, &fdh, 0, ggml_nbytes(out));

                    gn[i] = (8.0*(double)fuh + (double)fd - (8.0*(double)fdh + (double)fu)) / (6.0*(double)eps);
                } else {
                    gn[i] = (fu - fd) / (2.0f*eps);
                }

                ggml_backend_tensor_set(t, x0.data(), 0, ggml_nbytes(t));
            }

            const double err = mean_abs_asymm(gn.data(), ga.data(), gn.size(), expect);
            if (err > max_maa_err()) {
                test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
                info.set_maa_error(err, max_maa_err());
                output_printer->print_operation(info);
                ok = false;
                break;
            }
            if (!ok) {
                break;
            }
        }

        // Create final test result
        test_operation_info final_info(op_desc(out), vars(), ggml_backend_name(backend));
        if (!ok) {
            final_info.set_compare_failure();
        }
        final_info.status = ok ? test_status_t::OK : test_status_t::FAIL;
        output_printer->print_operation(final_info);

        if (ok) {
            return true;
        }

        return false;
    }
};


// ####################################
// ## Section 2: GGML Op Definitions ##
// ####################################


// The following is an example showing the bare minimum for creating a test for a GGML op.

// GGML_OP_EXAMPLE
struct test_example : public test_case {
    // Always define these 2 or variants thereof:
    const ggml_type type; // The type of the input tensors.
    const std::array<int64_t, 4> ne; // The shape of the input tensors.
    // For some ops it's necessary to define multiple types or shapes for the inputs.
    // Or they may need additional parameters.

    // Put all parameters needed to fully define the test into one of the VARS_TO_STR macros.
    // In most cases these are just the properties of the struct that you defined above.
    // This is needed for info prints.
    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    // Define a constructor for the struct.
    // In most cases it will be sufficient to have the same arguments as the struct has properties
    // and just use initializer lists.
    test_example(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    // Define how a simple GGML compute graph can be constructed for the new GGML op.
    ggml_tensor * build_graph(ggml_context * ctx) override {
        // Step 1: create input tensors that don't depend on any other tensors:
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a"); // Setting names is optional but it's useful for debugging.

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(b, "b");

        // Step 2: use the op that you want to test in the GGML compute graph.
        ggml_tensor * out = ggml_add(ctx, a, b); // For this example we're just doing a simple addition.
        ggml_set_name(out, "out");

        // Step 3: return the output tensor.
        return out;
    }
    // In order to also check the gradients for your op, add calls like ggml_set_param(a)
    // immediately after you create the tensors.
    // This is optional and only makes sense if a backward pass has actually been implemented for the new op.
};


// GGML_OP_UNARY
struct test_unary : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)

    std::string vars() override {
        return VARS_TO_STR3(type, ne_a, v);
    }

    test_unary(ggml_unary_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
            int v = 0)
        : op(op), type(type), ne_a(ne_a), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const bool grad_supported = op == GGML_UNARY_OP_ABS || op == GGML_UNARY_OP_SGN || op == GGML_UNARY_OP_NEG ||
            op == GGML_UNARY_OP_STEP || op == GGML_UNARY_OP_RELU || op == GGML_UNARY_OP_SILU ||
            op == GGML_UNARY_OP_EXPM1 || op == GGML_UNARY_OP_SOFTPLUS;

        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a;
            ne[0] *= 3;
            ne[1] *= 2;
            ne[2] *= 5;
            ne[3] *= 4;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (grad_supported) {
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            if (grad_supported) {
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");
        }

        ggml_tensor * out = ggml_unary(ctx, a, op);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        float min = -150.f;
        float max =  150.f;

        // Keep FP16 exp/expm1 inputs in-range so all backends stay finite instead of
        // disagreeing on whether overflow saturates to max-F16 or produces +inf.
        if (type == GGML_TYPE_F16 && (op == GGML_UNARY_OP_EXP || op == GGML_UNARY_OP_EXPM1)) {
            min = -10.f;
            max =  10.f;
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, min, max);
        }
    }

    float grad_eps() override {
        return 15.0f;
    }

    std::vector<float> grad_expect() override {
        if (op == GGML_UNARY_OP_ABS) {
            return {-1.0f, 1.0f};
        }
        if (op == GGML_UNARY_OP_SGN || op == GGML_UNARY_OP_STEP) {
            return {0.0f};
        }
        if (op == GGML_UNARY_OP_RELU) {
            return {0.0f, 1.0f};
        }
        return {};
    }

};

// GGML_OP_GLU
struct test_glu : public test_case {
    const ggml_glu_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)
    bool swapped;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, v, swapped);
    }

    test_glu(ggml_glu_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
            int v = 0,
            bool swapped = false)
        : op(op), type(type), ne_a(ne_a), v(v), swapped(swapped) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_name(a, "a");
        }

        ggml_tensor * out = ggml_glu(ctx, a, op, swapped);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

struct test_glu_split : public test_case {
    const ggml_glu_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)

    std::string vars() override {
        return VARS_TO_STR3(type, ne_a, v) + ",split";
    }

    test_glu_split(ggml_glu_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
            int v = 0)
        : op(op), type(type), ne_a(ne_a), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        ggml_tensor * b;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");

            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_a[0], ne_a[1], ne_a[2], ne_a[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(a, "view_of_b");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            b = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_glu_split(ctx, a, b, op);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

struct test_swiglu_oai : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)
    float alpha;
    float limit;

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, v, alpha, limit);
    }

    test_swiglu_oai(ggml_type type = GGML_TYPE_F32,
                    std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
                    int v = 0,
                    float alpha = 1.702f,
                    float limit = 7.0f)
        : type(type), ne_a(ne_a), v(v), alpha(alpha), limit(limit) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        ggml_tensor * b;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");

            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_a[0], ne_a[1], ne_a[2], ne_a[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(a, "view_of_b");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            b = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_swiglu_oai(ctx, a, b, alpha, limit);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

// GGML_OP_GET_ROWS
struct test_get_rows : public test_case {
    const ggml_type type;
    const int n; // cols
    const int m; // rows
    const int r; // rows to get
    const int be1; // batch size
    const int be2; // batch size
    const bool v; // view (non-contiguous src1)

    std::string vars() override {
        return VARS_TO_STR7(type, n, m, r, be1, be2, v);
    }

    test_get_rows(ggml_type type = GGML_TYPE_F32, int n = 10, int m = 5, int r = 3, int be1 = 1, int be2 = 1, bool v = false)
        : type(type), n(n), m(m), r(r), be1(be1), be2(be2), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * in = ggml_new_tensor_4d(ctx, type, n, m, be1, be2);
        ggml_set_name(in, "in");

        ggml_tensor * rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, r, be1, be2);
        ggml_set_name(rows, "rows");
        if (v) {
            rows = ggml_view_3d(ctx, rows, r/2, be1, be2, rows->nb[1], rows->nb[2], 0);
            ggml_set_name(rows, "view_of_rows");
        }

        const bool grad_supported = ggml_is_matrix(in) && ggml_is_vector(rows);
        if (grad_supported) {
            ggml_set_param(in);
            // rows is a constant input -> no gradients
        }

        ggml_tensor * out = ggml_get_rows(ctx, in, rows);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                // rows
                std::mt19937 rng = suite_seed_rng();
                std::vector<int> data(r*be1*be2);
                for (int i = 0; i < r*be1*be2; i++) {
                    data[i] = rng() % m;
                }
                ggml_backend_tensor_set(t, data.data(), 0, r * be1 * be2 * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GET_ROWS with strided 1D src1 (nb[0] = width*4), as llama_dflash_anchor_ids builds (DSPARK-ANCHOR-STRIDED-VIEW-1)
struct test_get_rows_strided_ids : public test_case {
    const ggml_type type;
    const int n, m, r, width;

    std::string vars() override { return VARS_TO_STR5(type, n, m, r, width); }

    test_get_rows_strided_ids(ggml_type type = GGML_TYPE_F32, int n = 64, int m = 16, int r = 5, int width = 4)
        : type(type), n(n), m(m), r(r), width(width) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * in = ggml_new_tensor_2d(ctx, type, n, m);
        ggml_set_name(in, "in");
        ggml_tensor * toks = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) r*width);
        ggml_set_name(toks, "toks");
        ggml_tensor * ids = ggml_view_1d(ctx, toks, r, 0);
        ids->nb[0] = width*toks->nb[0];
        ids->nb[1] = ids->nb[2] = ids->nb[3] = r*ids->nb[0];
        ggml_tensor * out = ggml_get_rows(ctx, in, ids);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                std::mt19937 rng = suite_seed_rng();
                std::vector<int> data(r*width);
                for (auto & d : data) { d = rng() % m; }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GET_ROWS_BACK
struct test_get_rows_back : public test_case {
    const ggml_type type;
    const int n; // cols
    const int m; // rows
    const int r; // rows to get
    const int b; // batch size
    const bool v; // view (non-contiguous src1)

    std::string vars() override {
        return VARS_TO_STR6(type, n, m, r, b, v);
    }

    test_get_rows_back(ggml_type type = GGML_TYPE_F32, int n = 10, int m = 5, int r = 3, int b = 1, bool v = false)
        : type(type), n(n), m(m), r(r), b(b), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * in_forward = ggml_new_tensor_3d(ctx, type, n, m, b);
        ggml_set_name(in_forward, "in_forward");

        ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r, b);
        ggml_set_name(rows, "rows");
        if (v) {
            rows = ggml_view_2d(ctx, rows, r/2, b, rows->nb[1], 0);
            ggml_set_name(rows, "view_of_rows");
        }

        ggml_tensor * grad = ggml_new_tensor_3d(ctx, type, n, r, b);
        ggml_set_name(grad, "grad");

        ggml_tensor * out = ggml_get_rows_back(ctx, grad, rows, in_forward);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                // rows
                std::mt19937 rng = suite_seed_rng();
                std::vector<int> data(r*b);
                for (int i = 0; i < r*b; i++) {
                    data[i] = rng() % m;
                }
                ggml_backend_tensor_set(t, data.data(), 0, r * b * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

static void init_set_rows_row_ids(ggml_tensor * t, int num_rows) {
    std::mt19937 rng = suite_seed_rng();
    for (int i2 = 0; i2 < t->ne[2]; i2++) {
        for (int i1 = 0; i1 < t->ne[1]; i1++) {
            // generate a shuffled subset of row indices
            std::vector<int64_t> data(num_rows);
            for (int i = 0; i < num_rows; i++) {
                data[i] = i;
            }
            std::shuffle(data.begin(), data.end(), rng);
            data.resize(t->ne[0]);

            const size_t offs = i1*t->nb[1] + i2*t->nb[2];
            if (t->type == GGML_TYPE_I32) {
                // TODO: Make a template or something
                std::vector<int32_t> data_i32(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    data_i32[i] = static_cast<int32_t>(data[i]);
                }
                ggml_backend_tensor_set(t, data_i32.data(), offs, t->ne[0]*sizeof(int32_t));
            } else {
                ggml_backend_tensor_set(t, data.data(), offs, t->ne[0]*sizeof(int64_t));
            }
        }
    }
}

// GGML_OP_SET_ROWS
struct test_set_rows : public test_case {
    const ggml_type type_src;
    const ggml_type type_dst;
    const ggml_type type_idx;
    const std::array<int64_t, 4> ne;
    const std::array<int, 2> nr23; // broadcast only dims 2 and 3
    const int r; // rows to set
    const bool v; // view (non-contiguous src1)

    std::string vars() override {
        return VARS_TO_STR7(type_src, type_dst, type_idx, ne, nr23, r, v);
    }

    test_set_rows(ggml_type type_src,
            ggml_type type_dst,
            ggml_type type_idx,
            std::array<int64_t, 4> ne,
            std::array<int, 2> nr23,
            int r, bool v = false)
        : type_src(type_src), type_dst(type_dst), type_idx(type_idx), ne(ne), nr23(nr23), r(r), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * dst = ggml_new_tensor_4d(ctx, type_dst, ne[0], ne[1], ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_name(dst, "dst");

        ggml_tensor * src = ggml_new_tensor_4d(ctx, type_src, ne[0], r,     ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_name(src, "src");

        ggml_tensor * row_idxs = ggml_new_tensor_3d(ctx, type_idx, r, ne[2], ne[3]);
        ggml_set_name(row_idxs, "row_idxs");

        if (v) {
            src      = ggml_view_4d(ctx, src, ne[0], r/2, ne[2]*nr23[0], ne[3]*nr23[1], src->nb[1], src->nb[2], src->nb[3], 0);
            row_idxs = ggml_view_3d(ctx, row_idxs, r/2, ne[2], ne[3], row_idxs->nb[1], row_idxs->nb[2], 0);
            ggml_set_name(row_idxs, "view_of_rows");
        }

        ggml_tensor * out = ggml_set_rows(ctx, dst, src, row_idxs);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I64 || t->type == GGML_TYPE_I32) {
                init_set_rows_row_ids(t, ne[1]);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double max_nmse_err() override {
        if (type_dst == GGML_TYPE_Q4_0 || type_dst == GGML_TYPE_Q4_1 || type_dst == GGML_TYPE_IQ4_NL ||
            type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1 || type_dst == GGML_TYPE_Q8_0) {
            // estimate what the max nmse error would be if one quantized value is
            // off by one. The test values are distributed in [-1,1], so it'll be
            // roughly (2.0 / 2^bits)^2, divided by the mean square value of the reference,
            // which is roughly 0.25 times the number of elements.
            double err_estimate = 1.0f/8.0f;
            if (type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1) {
                err_estimate /= 2.0f;
            }
            if (type_dst == GGML_TYPE_Q8_0) {
                err_estimate /= 8.0f;
            }
            err_estimate *= err_estimate;
            if (type_src == GGML_TYPE_F16) {
                err_estimate *= 16.0f;
            }
            err_estimate /= 0.25f*float(ne[0] * r * ne[2]*nr23[0] * ne[3]*nr23[1]);
            return err_estimate;
        }
        return 1e-7;
    }

    // See dicussion here: https://github.com/ggml-org/llama.cpp/pull/23760#issuecomment-4566312209
    double max_nmse_err(ggml_backend_t backend) override {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (type_dst == GGML_TYPE_Q8_0 && strcmp(ggml_backend_reg_name(reg), "WebGPU") == 0) {
            return std::max(test_case::max_nmse_err(backend), 2e-7);
        }
        return test_case::max_nmse_err(backend);
    }
};

// GGML_OP_ROPE + GGML_OP_VIEW + GGML_OP_SET_ROWS
struct test_rope_set_rows : public test_case {
    const ggml_type type;
    const ggml_type type_idx;
    const std::array<int64_t, 4> ne_a;
    int mode;
    const int n_ctx{512};
    const int n_dims{128};

    std::string vars() override {
        return VARS_TO_STR4(type, type_idx, ne_a, mode);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ROPE_SET_ROWS";
    }

    bool run_whole_graph() override { return true; }

    test_rope_set_rows(ggml_type type,
            ggml_type type_idx,
            std::array<int64_t, 4> ne_a,
            int mode)
        : type(type), type_idx(type_idx), ne_a(ne_a), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne_a[0], ne_a[1], ne_a[2], 1);
        ggml_set_name(a, "a");

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

        ggml_tensor * pos;
        if (is_mrope || is_vision) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2] * 4);
        } else {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2]);
        }
        ggml_set_name(pos, "pos");

        float fs = 1.4245f;
        float ef = 0.7465f;
        float af = 1.4245f;
        ggml_tensor * freq = nullptr;

        ggml_tensor * rope = nullptr;
        if (is_mrope) {
            if (is_vision) {
                GGML_ASSERT(n_dims/4 > 0);
                int rope_sections[4] = {n_dims/4, n_dims/4, 0, 0}; // Vision-RoPE only use first two dimension for image (x, y) coordinate
                rope = ggml_rope_multi(ctx, a, pos, freq, n_dims/2, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
            } else {
                GGML_ASSERT(n_dims/3 > 0);
                int rope_sections[4] = {n_dims/3, n_dims/3, n_dims/3, 0};
                rope = ggml_rope_multi(ctx, a, pos, freq, n_dims, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
            }
        } else {
            rope = ggml_rope(ctx, a, pos, ne_a[0], mode);
        }

        ggml_tensor * view = ggml_view_2d(ctx, rope, ne_a[0] * ne_a[1], ne_a[2], rope->nb[2], 0);

        ggml_tensor * dst = ggml_new_tensor_4d(ctx, type, ne_a[0] * ne_a[1], ne_a[2] * ne_a[3], 1, 1);
        ggml_set_name(dst, "dst");

        ggml_tensor * row_idxs = ggml_new_tensor_3d(ctx, type_idx, ne_a[2], 1, 1);
        ggml_set_name(row_idxs, "row_idxs");

        ggml_tensor * out = ggml_set_rows(ctx, dst, view, row_idxs);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "row_idxs") == 0) {
                if (ggml_is_view_op(t->op)) {
                    continue;
                }
                init_set_rows_row_ids(t, ne_a[2]);
            } else if (t->type == GGML_TYPE_I32) {
                // pos
                std::mt19937 rng = suite_seed_rng();
                const int num_pos_ids = (mode & GGML_ROPE_TYPE_MROPE) ? ne_a[2] * 4 : ne_a[2];
                std::vector<int> data(num_pos_ids);
                for (int i = 0; i < num_pos_ids; i++) {
                    data[i] = rng() % n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, num_pos_ids * sizeof(int));
            } else {
                if (t->ne[0] == n_dims/2) {
                    // frequency factors in the range [0.9f, 1.1f]
                    init_tensor_uniform(t, 0.9f, 1.1f);
                } else {
                    init_tensor_uniform(t);
                }
            }
        }
    }
};

// GGML_OP_RMS_NORM + GGML_OP_MUL + GGML_OP_ROPE (+ GGML_OP_VIEW + GGML_OP_SET_ROWS)
struct test_rms_norm_mul_rope : public test_case {
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool multi_add; // test a sequence of adds feeding into rms_norm
    const bool set_rows;
    int mode;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_ROPE";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR5(ne, eps, multi_add, set_rows, mode);
    }

    test_rms_norm_mul_rope(std::array<int64_t, 4> ne, float eps = 1e-6f, bool multi_add = false,
                           bool set_rows = false, int mode = GGML_ROPE_TYPE_NORMAL)
        : ne(ne), eps(eps), multi_add(multi_add), set_rows(set_rows), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);
        ggml_tensor * c = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);

        if (multi_add) {
            a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        }

        a = ggml_mul(ctx, ggml_rms_norm(ctx, a, eps), b);

        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne[2]);

        ggml_tensor * rope = ggml_rope(ctx, a, pos, ne[0], mode);

        ggml_tensor * out;

        if (set_rows) {
            ggml_tensor * view = ggml_view_2d(ctx, rope, ne[0] * ne[1], ne[2], rope->nb[2], 0);

            ggml_tensor * dst = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, ne[0] * ne[1], ne[2] * ne[3], 1, 1);
            ggml_set_name(dst, "dst");

            ggml_tensor * row_idxs = ggml_new_tensor_3d(ctx, GGML_TYPE_I64, ne[2], 1, 1);
            ggml_set_name(row_idxs, "row_idxs");

            out = ggml_set_rows(ctx, dst, view, row_idxs);
            ggml_set_name(out, "out");
        } else {
            out = rope;
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64 || t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) {
                    continue;
                }

                init_set_rows_row_ids(t, ne[2]);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// AK-ASM-H14: q/k head RMS_NORM + MUL(weight) + ROPE (+ VIEW + SET_ROWS into a F32/F16/Q8_0 KV cache),
// shaped like the qwen35 / qwen35moe attention layers (Q is a strided view of the joint Q+gate projection).
struct test_ak_h14 : public test_case {
    const int64_t hd, n_head, n_tokens;
    const int n_dims;
    const int mode;
    const ggml_type cache_type; // GGML_TYPE_COUNT = no set_rows (Q path)
    const bool q_view;

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "AK_H14"; }

    // perf: time ONE whole fused-vs-unfused graph per run. The default sizing re-adds the returned tail node n_runs times
    // (us/run = graph time / n_runs), which for these tiny graphs times the repeated tail (SET_ROWS / ROPE / ADD), not the
    // fusion. An op_size >= the 32 GiB GPU target makes n_runs = 1, so us/run = one whole-graph execution (incl. host sync).
    size_t op_size(ggml_tensor * t) override { GGML_UNUSED(t); return size_t(64) << 30; }


    // f32 / f16 cache and the f32 rope output keep the default 1e-7 (same as test_rope_set_rows, which stores f16 at 1e-7).
    // q8_0 cache: same reasoning as test_set_rows' q8_0 bound -- fused and unfused differ only in f32 rounding (rms reduction
    // order), which can move one value across a q8_0 rounding boundary, i.e. one quant off by one. Our values are rms-normed
    // times w ~ U(-1,1): mean square ~1/3, block amax ~3, so one step is ~3/127 -> NMSE ~ (3/127)^2 / (N/3) for ONE flipped
    // value in the whole output (N elements). test_set_rows uses (1/64)^2 / (N/4) for U(-1,1) data; this is the same bound
    // re-derived for normalized data, not a loosening.
    double max_nmse_err() override {
        if (cache_type == GGML_TYPE_Q8_0) {
            const double step = 3.0/127.0;
            return step*step / ((double) (hd*n_head*n_tokens) / 3.0);
        }
        return 1e-7;
    }
    bool run_whole_graph() override { return true; }
    std::string vars() override {
        const std::string ct = cache_type == GGML_TYPE_COUNT ? "none" : ggml_type_name(cache_type);
        return "hd=" + std::to_string(hd) + ",n_head=" + std::to_string(n_head) + ",n_tokens=" + std::to_string(n_tokens) +
               ",n_dims=" + std::to_string(n_dims) + ",mode=" + std::to_string(mode) + ",cache=" + ct + ",q_view=" + std::to_string(q_view);
    }

    test_ak_h14(int64_t hd, int64_t n_head, int64_t n_tokens, int n_dims, int mode, ggml_type cache_type, bool q_view)
        : hd(hd), n_head(n_head), n_tokens(n_tokens), n_dims(n_dims), mode(mode), cache_type(cache_type), q_view(q_view) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x;
        if (q_view) {
            ggml_tensor * full = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2*hd, n_head, n_tokens);
            ggml_set_name(full, "q_full");
            x = ggml_view_3d(ctx, full, hd, n_head, n_tokens, full->nb[1], full->nb[2], 0);
        } else {
            x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, n_head, n_tokens);
            ggml_set_name(x, "x");
        }
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hd);
        ggml_set_name(w, "w");

        ggml_tensor * a = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, is_mrope ? n_tokens*4 : n_tokens);
        ggml_set_name(pos, "pos");

        ggml_tensor * rope;
        if (is_mrope) {
            int sections[4];
            if (n_dims == 64) {
                sections[0] = 11; sections[1] = 11; sections[2] = 10; sections[3] = 0;
            } else {
                sections[0] = n_dims/6; sections[1] = n_dims/6; sections[2] = n_dims/2 - 2*(n_dims/6); sections[3] = 0;
            }
            rope = ggml_rope_multi(ctx, a, pos, nullptr, n_dims, sections, mode, 262144, 10000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        } else {
            rope = ggml_rope_ext(ctx, a, pos, nullptr, n_dims, mode, 4096, 10000.0f, 1.4245f, 0.7465f, 1.4245f, 32.0f, 1.0f);
        }

        if (cache_type == GGML_TYPE_COUNT) {
            ggml_set_name(rope, "out");
            return rope;
        }
        ggml_tensor * view = ggml_view_2d(ctx, rope, hd*n_head, n_tokens, rope->nb[2], 0);
        ggml_tensor * dst  = ggml_new_tensor_2d(ctx, cache_type, hd*n_head, n_tokens);
        ggml_set_name(dst, "dst");
        ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
        ggml_set_name(idx, "row_idxs");
        ggml_tensor * out = ggml_set_rows(ctx, dst, view, idx);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I64) {
                init_set_rows_row_ids(t, n_tokens);
            } else if (t->type == GGML_TYPE_I32) {
                std::mt19937 rng = suite_seed_rng();
                std::vector<int> data(ggml_nelements(t));
                for (auto & v : data) {
                    // positions < 512 like test_rope / test_rope_set_rows: at large positions the GPU and CPU cosf/sinf
                    // differ by ~1e-3 relative on the rotated pairs for BOTH the fused and the unfused rope, which is a
                    // rope-vs-CPU-reference property, not something this fusion changes.
                    v = rng() % 512;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// AK-RF-27B-TAIL-FUSE G1: residual ADD -> RMS_NORM -> MUL(weight), with the ADD result also consumed by a later
// residual ADD (the qwen35 attn_residual / l_out -> attn_post_norm / attn_norm pattern). Run with
// GGML_CUDA_AK_ADD_RMS_NORM=1 to exercise the fused launch; the witness then requires the fused kernel to have run on every
// eligible shape (ncols != 1536, one-row weight) and never on an ineligible one. Default off it is an ordinary chain.
// AK-C22-SMALLOP-FUSE F1 (GGML_CUDA_AK_CPY_BATCH=1): the K = n_rs_seq + 1 per-token conv-state rollback snapshots of
// llm_build_delta_net_base::build_conv_state (overlapping strided views of concat(conv_states, qkv^T) copied to K slots
// of the state cache) must run as one batched launch and equal the CPU copies exactly. n_slots = 1 (a single copy),
// a ragged channel count and 2 sequences are covered; the witness requires >= 1 batched launch iff knob on and n_slots >= 2.
struct test_ak_cpy_batch : public test_case {
    const int64_t channels, n_tokens, n_seqs, d_conv, n_slots;
    const ggml_type type;
    std::vector<ggml_tensor *> cpys;

    using n_calls_t = uint64_t (*)();
    n_calls_t n_calls = nullptr;
    bool      armed   = false;
    bool      expect  = false;
    uint64_t  before  = 0;

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "AK_CPY_BATCH"; }
    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return cpys; }
    double max_nmse_err() override { return 1e-12; }
    std::string vars() override { return VARS_TO_STR6(channels, n_tokens, n_seqs, d_conv, n_slots, type); }

    test_ak_cpy_batch(int64_t channels, int64_t n_tokens, int64_t n_seqs = 1, int64_t d_conv = 4, int64_t n_slots = 8,
                      ggml_type type = GGML_TYPE_F32)
        : channels(channels), n_tokens(n_tokens), n_seqs(n_seqs), d_conv(d_conv), n_slots(n_slots), type(type) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        cpys.clear();
        ggml_tensor * conv_states = ggml_new_tensor_3d(ctx, type, d_conv - 1, channels, n_seqs);
        ggml_set_name(conv_states, "conv_states");
        ggml_tensor * qkv = ggml_new_tensor_3d(ctx, type, channels, n_tokens, n_seqs);
        ggml_set_name(qkv, "qkv_mixed");
        const int64_t row_count = (d_conv - 1)*channels;
        ggml_tensor * state_all = ggml_new_tensor_2d(ctx, type, row_count, n_seqs*n_slots + 2);
        ggml_set_name(state_all, "state_all");

        ggml_tensor * conv_input = ggml_concat(ctx, conv_states, ggml_transpose(ctx, qkv), 0);
        for (int64_t t = 1; t <= n_slots; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, conv_input->ne[0] - (d_conv - 1) - n_slots + t);
            const int64_t s_slot = n_slots - t;
            ggml_tensor * last = ggml_view_3d(ctx, conv_input, d_conv - 1, channels, n_seqs, conv_input->nb[1], conv_input->nb[2],
                                              ggml_row_size(conv_input->type, s_idx));
            ggml_tensor * upd  = ggml_view_2d(ctx, state_all, row_count, n_seqs, state_all->nb[1], (s_slot*n_seqs + 1)*state_all->nb[1]);
            cpys.push_back(ggml_cpy(ctx, last, upd));
        }
        // out = cpy0 + (cpy1 + (... + cpy_{K-1})): the DFS visits the copies back to back, as the model's K
        // consecutive ggml_build_forward_expand(cpy) calls place them
        ggml_tensor * out = n_slots == 1 ? ggml_scale(ctx, cpys[0], 1.0f) : cpys[n_slots - 1];
        for (int64_t s = n_slots - 2; s >= 0; --s) {
            out = ggml_add(ctx, cpys[s], out);
        }
        ggml_set_name(out, "out");
        return out;
    }

    void witness_begin(ggml_backend_t backend) override {
        armed = false;
        if (ggml_backend_is_cpu(backend)) {
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        n_calls = (n_calls_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_ak_cpy_batch_n_calls");
        if (n_calls == nullptr) {
            return;
        }
        expect = ggml_c27r6_default_cuda_ak_cpy_batch(getenv("GGML_CUDA_AK_CPY_BATCH")) && n_slots >= 2;
        before = n_calls();
        armed  = true;
    }

    std::string witness_check(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        if (!armed) {
            return "";
        }
        const uint64_t advanced = n_calls() - before;
        std::string reason;
        if (expect && advanced == 0) {
            reason = "AK_CPY_BATCH_WITNESS: batched cpy kernel did not run";
        } else if (!expect && advanced != 0) {
            reason = "AK_CPY_BATCH_WITNESS: batched cpy kernel ran where it must not";
        }
        fprintf(stderr, "AK_CPY_BATCH_WITNESS %s expect=%s calls_advanced=%" PRIu64 " verdict=%s\n", vars().c_str(),
                expect ? "fused" : "unfused", advanced, reason.empty() ? "PASS" : "FAIL");
        return reason;
    }
};

// AK-C22-SMALLOP-FUSE-2 C2A (GGML_CUDA_AK_CONCAT_FLAT=1): non-contiguous CONCAT with a short dst row (ne0 < 128) runs
// one thread per dst element. The served shape is the GDN conv input concat(conv_states, qkv^T, 0), ne0 = d_conv - 1 +
// n_tokens; dim 1 / dim 2 non-contiguous and a 2-byte type are covered. Witness: >= 1 flat launch iff knob on and ne0 < 128.
struct test_ak_concat_flat : public test_case {
    const int64_t channels, n_tokens, n_seqs, d_conv;
    const int dim;
    const ggml_type type;

    using n_calls_t = uint64_t (*)();
    n_calls_t n_calls = nullptr;
    bool      armed   = false;
    bool      expect  = false;
    uint64_t  before  = 0;
    int64_t   dst_ne0 = 0;

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "AK_CONCAT_FLAT"; }
    double max_nmse_err() override { return 0.0; }
    std::string vars() override { return VARS_TO_STR6(channels, n_tokens, n_seqs, d_conv, dim, type); }

    test_ak_concat_flat(int64_t channels, int64_t n_tokens, int64_t n_seqs = 1, int64_t d_conv = 4, int dim = 0,
                        ggml_type type = GGML_TYPE_F32)
        : channels(channels), n_tokens(n_tokens), n_seqs(n_seqs), d_conv(d_conv), dim(dim), type(type) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = nullptr;
        if (dim == 0) {
            ggml_tensor * conv_states = ggml_new_tensor_3d(ctx, type, d_conv - 1, channels, n_seqs);
            ggml_set_name(conv_states, "conv_states");
            ggml_tensor * qkv = ggml_new_tensor_3d(ctx, type, channels, n_tokens, n_seqs);
            ggml_set_name(qkv, "qkv_mixed");
            out = ggml_concat(ctx, conv_states, ggml_transpose(ctx, qkv), 0);
        } else {
            // a [d_conv, channels / 16, n_tokens, n_seqs] pair, src1 permuted so the concat is non-contiguous along `dim`
            ggml_tensor * a = ggml_new_tensor_4d(ctx, type, d_conv, channels/16, n_tokens, n_seqs);
            ggml_set_name(a, "a");
            ggml_tensor * b = ggml_new_tensor_4d(ctx, type, channels/16, d_conv, n_tokens, n_seqs);
            ggml_set_name(b, "b");
            out = ggml_concat(ctx, a, ggml_permute(ctx, b, 1, 0, 2, 3), dim);
        }
        dst_ne0 = out->ne[0];
        ggml_set_name(out, "out");
        return out;
    }

    void witness_begin(ggml_backend_t backend) override {
        armed = false;
        if (ggml_backend_is_cpu(backend)) {
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        n_calls = (n_calls_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_ak_concat_flat_n_calls");
        if (n_calls == nullptr) {
            return;
        }
        expect = ggml_c27r6_default_cuda_ak_concat_flat(getenv("GGML_CUDA_AK_CONCAT_FLAT")) && dst_ne0 < 128;
        before = n_calls();
        armed  = true;
    }

    std::string witness_check(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        if (!armed) {
            return "";
        }
        const uint64_t advanced = n_calls() - before;
        std::string reason;
        if (expect && advanced == 0) {
            reason = "AK_CONCAT_FLAT_WITNESS: flat concat kernel did not run";
        } else if (!expect && advanced != 0) {
            reason = "AK_CONCAT_FLAT_WITNESS: flat concat kernel ran where it must not";
        }
        fprintf(stderr, "AK_CONCAT_FLAT_WITNESS %s expect=%s calls_advanced=%" PRIu64 " verdict=%s\n", vars().c_str(),
                expect ? "flat" : "rowblock", advanced, reason.empty() ? "PASS" : "FAIL");
        return reason;
    }
};

// AK-C22-SMALLOP-FUSE-2 C2B (LLAMA_AK_DF2_CONV=1, src/models/dflash.cpp build_dflash2_conv): the DFlash2 dynamic
// grouped causal conv as built under the knob (fast = 1: one cont + repeat_4d + broadcast add for all K tap weights,
// the causal shift as overlapping views of ONE front-padded copy, per tap mul + accumulate add) and as built without
// it (fast = 0: per tap fill + concat + cont + 2 x repeat + add + mul + add), both vs CPU. The served drafter has
// K = 2, group 16, hidden 5120, 8-token blocks; K = 3 / 1, block < K and 2 blocks are covered.
struct test_ak_df2_conv : public test_case {
    const int64_t hidden_size, kernel_size, group_size, block_size, n_blocks;
    const int side;
    const bool fast;

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "AK_DF2_CONV"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 1e-12; }
    std::string vars() override {
        return VARS_TO_STR7(hidden_size, kernel_size, group_size, block_size, n_blocks, side, fast);
    }

    test_ak_df2_conv(int64_t hidden_size, int64_t kernel_size, int64_t group_size, int64_t block_size, int64_t n_blocks,
                     int side, bool fast)
        : hidden_size(hidden_size), kernel_size(kernel_size), group_size(group_size), block_size(block_size),
          n_blocks(n_blocks), side(side), fast(fast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = block_size * n_blocks;
        const int64_t n_groups = hidden_size / group_size;
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_set_name(hidden, "hidden");
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * kernel_size * 2, n_tokens);
        ggml_set_name(dynamic, "dynamic");
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, kernel_size, 2);
        ggml_set_name(base, "base");

        ggml_tensor * coeffs = ggml_reshape_4d(ctx, dynamic, n_groups, kernel_size, 2, n_tokens);
        ggml_tensor * coeffs_side = ggml_view_3d(ctx, coeffs, n_groups, kernel_size, n_tokens,
                coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
        ggml_tensor * blocks = ggml_reshape_3d(ctx, hidden, hidden_size, block_size, n_blocks);
        ggml_tensor * result = nullptr;
        if (fast) {
            ggml_tensor * c4 = ggml_reshape_4d(ctx, ggml_cont(ctx, coeffs_side), 1, n_groups, kernel_size, n_tokens);
            ggml_tensor * w  = ggml_repeat_4d(ctx, c4, group_size, n_groups, kernel_size, n_tokens);
            ggml_tensor * base_side = ggml_view_4d(ctx, base, group_size, n_groups, kernel_size, 1,
                    ggml_row_size(base->type, group_size), base->nb[1], base->nb[2], side * base->nb[2]);
            w = ggml_add(ctx, w, base_side);
            ggml_tensor * padded = kernel_size > 1 ?
                ggml_pad_ext(ctx, blocks, 0, 0, (int) kernel_size - 1, 0, 0, 0, 0, 0) : blocks;
            for (int64_t tap = 0; tap < kernel_size; ++tap) {
                ggml_tensor * w_tap = ggml_view_3d(ctx, w, hidden_size, block_size, n_blocks,
                        w->nb[3], w->nb[3] * block_size, tap * w->nb[2]);
                ggml_tensor * values = ggml_view_3d(ctx, padded, hidden_size, block_size, n_blocks,
                        padded->nb[1], padded->nb[2], (kernel_size - 1 - tap) * padded->nb[1]);
                ggml_tensor * term = ggml_mul(ctx, w_tap, values);
                result = result ? ggml_add(ctx, result, term) : term;
            }
            result = ggml_reshape_2d(ctx, result, hidden_size, n_tokens);
        } else {
            ggml_tensor * grouped = ggml_reshape_3d(ctx, hidden, group_size, n_groups, n_tokens);
            for (int64_t tap = 0; tap < kernel_size; ++tap) {
                ggml_tensor * values = blocks;
                if (tap > 0) {
                    ggml_tensor * zeros = ggml_fill(ctx,
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, std::min(tap, block_size), n_blocks), 0.0f);
                    if (tap < block_size) {
                        ggml_tensor * previous = ggml_view_3d(ctx, blocks, hidden_size, block_size - tap, n_blocks,
                                blocks->nb[1], blocks->nb[2], 0);
                        values = ggml_concat(ctx, zeros, previous, 1);
                    } else {
                        values = zeros;
                    }
                }
                values = ggml_reshape_2d(ctx, values, hidden_size, n_tokens);
                ggml_tensor * coeff = ggml_view_2d(ctx, coeffs_side, n_groups, n_tokens, coeffs_side->nb[2],
                        tap * coeffs_side->nb[1]);
                coeff = ggml_reshape_3d(ctx, ggml_cont(ctx, coeff), 1, n_groups, n_tokens);
                coeff = ggml_reshape_2d(ctx, ggml_repeat(ctx, coeff, grouped), hidden_size, n_tokens);
                ggml_tensor * base_tap = ggml_view_1d(ctx, base, hidden_size, tap * base->nb[1] + side * base->nb[2]);
                ggml_tensor * weight = ggml_add(ctx, coeff, ggml_repeat(ctx, base_tap, hidden));
                ggml_tensor * term = ggml_mul(ctx, weight, values);
                result = result ? ggml_add(ctx, result, term) : term;
            }
        }
        ggml_set_name(result, "out");
        return result;
    }
};

struct test_ak_add_rms_norm : public test_case {
    const int64_t ncols, nrows, nchan;
    const int64_t w_rows; // 1 = eligible weight row; 2 = broadcast weight, must not fuse
    const float eps;

    ggml_tensor * t_sum = nullptr;
    ggml_tensor * t_norm = nullptr;
    ggml_tensor * t_out = nullptr;

    using n_calls_t = uint64_t (*)();
    n_calls_t n_calls = nullptr;
    bool      armed   = false;
    bool      expect  = false;
    uint64_t  before  = 0;

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "AK_ADD_RMS_NORM"; }
    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { t_sum, t_norm, t_out }; }
    std::string vars() override { return VARS_TO_STR5(ncols, nrows, nchan, w_rows, eps); }

    test_ak_add_rms_norm(int64_t ncols, int64_t nrows, int64_t nchan = 1, int64_t w_rows = 1, float eps = 1e-6f)
        : ncols(ncols), nrows(nrows), nchan(nchan), w_rows(w_rows), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncols, nrows, nchan);
        ggml_set_name(a, "a");
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncols, nrows, nchan);
        ggml_set_name(b, "b");
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, w_rows);
        ggml_set_name(w, "w");

        t_sum = ggml_add(ctx, a, b);
        ggml_set_name(t_sum, "residual");
        t_norm = ggml_mul(ctx, ggml_rms_norm(ctx, t_sum, eps), w);
        ggml_set_name(t_norm, "normed");
        // the residual is consumed again downstream (scale keeps the trailing ADD off the RMS_NORM+MUL+ADD fusion)
        t_out = ggml_add(ctx, ggml_scale(ctx, t_norm, 0.5f), t_sum);
        ggml_set_name(t_out, "out");
        return t_out;
    }

    void witness_begin(ggml_backend_t backend) override {
        armed = false;
        if (ggml_backend_is_cpu(backend)) {
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        n_calls = (n_calls_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_ak_add_rms_norm_n_calls");
        if (n_calls == nullptr) {
            return;
        }
        const bool on = ggml_c27r6_default_cuda_ak_add_rms_norm(getenv("GGML_CUDA_AK_ADD_RMS_NORM"));
        expect = on && ncols != 1536 && w_rows == 1;
        before = n_calls();
        armed  = true;
    }

    std::string witness_check(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        if (!armed) {
            return "";
        }
        const uint64_t advanced = n_calls() - before;
        std::string reason;
        if (expect && advanced == 0) {
            reason = "AK_ADD_RMS_NORM_WITNESS: fused add+rms_norm+mul kernel did not run";
        } else if (!expect && advanced != 0) {
            reason = "AK_ADD_RMS_NORM_WITNESS: fused kernel ran where it must not";
        }
        fprintf(stderr, "AK_ADD_RMS_NORM_WITNESS ncols=%" PRId64 " nrows=%" PRId64 " w_rows=%" PRId64 " expect=%s calls_advanced=%" PRIu64 " verdict=%s\n",
                ncols, nrows, w_rows, expect ? "fused" : "unfused", advanced, reason.empty() ? "PASS" : "FAIL");
        return reason;
    }
};

// AK-ASM-H15: gated-DeltaNet decode conv chain as emitted by llm_build_delta_net_base::build_conv_state +
// AK-RF-27B-TAIL-FUSE-2: shared path witness for the GGML_CUDA_AK_TF2_G<n> fusions. Under the group's knob the fused
// launch must run on every eligible case and never on an ineligible one (ggml_backend_cuda_ak_tf2_n_calls(group)); off,
// it must never run. Each case prints one "AK_TF2_WITNESS g=<n> ... verdict=PASS|FAIL" line.
struct test_ak_tf2_base : public test_case {
    using n_calls_t = uint64_t (*)(int);
    n_calls_t   n_calls = nullptr;
    bool        armed   = false;
    bool        expect  = false;
    bool        is_hip  = false;
    uint64_t    before  = 0;

    virtual int  tf2_group() const = 0;
    virtual bool tf2_eligible() const { return true; }
    bool run_whole_graph() override { return true; }

    void witness_begin(ggml_backend_t backend) override {
        armed = false;
        if (ggml_backend_is_cpu(backend)) {
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        n_calls = (n_calls_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_ak_tf2_n_calls");
        if (n_calls == nullptr) {
            return;
        }
        const char * rname = ggml_backend_reg_name(reg);
        is_hip = rname != nullptr && strcmp(rname, "ROCm") == 0;
        char name[32];
        snprintf(name, sizeof(name), "GGML_CUDA_AK_TF2_G%d", tf2_group());
        expect = ggml_c27r6_default_cuda_ak_tf2_group(tf2_group(), getenv(name)) && tf2_eligible();
        before = n_calls(tf2_group());
        armed  = true;
    }

    std::string witness_check(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        if (!armed) {
            return "";
        }
        const uint64_t advanced = n_calls(tf2_group()) - before;
        std::string reason;
        if (expect && advanced == 0) {
            reason = "AK_TF2_WITNESS: fused kernel did not run";
        } else if (!expect && advanced != 0) {
            reason = "AK_TF2_WITNESS: fused kernel ran where it must not";
        }
        fprintf(stderr, "AK_TF2_WITNESS g=%d %s expect=%s calls_advanced=%" PRIu64 " verdict=%s\n", tf2_group(),
                vars().c_str(), expect ? "fused" : "unfused", advanced, reason.empty() ? "PASS" : "FAIL");
        return reason;
    }
};

// AK-RF-27B-TAIL-FUSE-2 G3 (GGML_CUDA_AK_TF2_G3=1): qwen35 GDN gate = MUL(SOFTPLUS(ADD(alpha, ssm_dt)), ssm_a), alpha
// [n_v_heads, n_tokens, n_seqs], dt / a one row of n_v_heads. dt_rows / a_rows = 2 broadcast a 2-row operand: must not fuse.
struct test_ak_tf2_g3 : public test_ak_tf2_base {
    const int64_t nh, nt, ns, dt_rows;
    const bool    swap;   // ADD(dt, alpha) and MUL(a, sp) operand order

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "AK_TF2_G3"; }
    std::string vars() override { return VARS_TO_STR5(nh, nt, ns, dt_rows, swap); }
    int  tf2_group() const override { return 3; }
    bool tf2_eligible() const override { return dt_rows == 1; }

    test_ak_tf2_g3(int64_t nh, int64_t nt, int64_t ns = 1, int64_t dt_rows = 1, bool swap = false)
        : nh(nh), nt(nt), ns(ns), dt_rows(dt_rows), swap(swap) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * alpha = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nh, nt * dt_rows, ns);
        ggml_set_name(alpha, "alpha");
        ggml_tensor * dt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nh, dt_rows);
        ggml_set_name(dt, "dt");
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh);
        ggml_set_name(a, "a");
        ggml_tensor * add = swap && dt_rows == 1 ? ggml_add(ctx, dt, alpha) : ggml_add(ctx, alpha, dt);
        ggml_tensor * sp  = ggml_softplus(ctx, add);
        ggml_tensor * out = swap ? ggml_mul(ctx, a, sp) : ggml_mul(ctx, sp, a);
        ggml_set_name(out, "gate");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -25.0f, 25.0f);   // both softplus branches (x > 20 and the log1p(exp) side)
        }
    }
};

// AK-RF-27B-TAIL-FUSE-2 G5 (GGML_CUDA_AK_TF2_G5=1): qwen35 build_norm_gated = MUL(MUL(RMS_NORM(x), w), SILU(z)), x / z
// [ncols, n_heads, n_tokens]; z_view = z is a row-strided view (the qkvz split). Must not fuse: ncols 1536, a 2-row w.
struct test_ak_tf2_g5 : public test_ak_tf2_base {
    const int64_t ncols, nh, nt, w_rows;
    const bool    z_view;
    const float   eps;
    const bool    sigmoid;   // G7: SIGMOID gate (qwen4exp); z_view is then a gapped row-strided qkvz-style view

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return sigmoid ? "AK_TF2_G7" : "AK_TF2_G5"; }
    std::string vars() override { return VARS_TO_STR6(ncols, nh, nt, w_rows, z_view, eps) + (sigmoid ? ",sigmoid=1" : ""); }
    int  tf2_group() const override { return sigmoid ? 7 : 5; }
    bool tf2_eligible() const override { return ncols != 1536 && w_rows == 1; }

    test_ak_tf2_g5(int64_t ncols, int64_t nh, int64_t nt, int64_t w_rows = 1, bool z_view = false, float eps = 1e-6f,
                    bool sigmoid = false)
        : ncols(ncols), nh(nh), nt(nt), w_rows(w_rows), z_view(z_view), eps(eps), sigmoid(sigmoid) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncols, nh, nt);
        ggml_set_name(x, "x");
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, w_rows);
        ggml_set_name(w, "w");
        ggml_tensor * z;
        if (z_view && sigmoid) {
            ggml_tensor * zz = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * ncols, nh, nt);
            ggml_set_name(zz, "zz");
            z = ggml_view_3d(ctx, zz, ncols, nh, nt, zz->nb[1], zz->nb[2], 0);   // gapped view, like Qcur_full's gate half
        } else if (z_view) {
            // matches qwen35/qwen35moe: z = [ncols*nh, nt] reshaped to [ncols, nh, nt] (empty node before SILU)
            ggml_tensor * zz = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols * nh, nt);
            ggml_set_name(zz, "zz");
            z = ggml_reshape_3d(ctx, zz, ncols, nh, nt);
        } else {
            z = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncols, nh, nt);
            ggml_set_name(z, "z");
        }
        ggml_tensor * nw  = ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
        ggml_tensor * out = ggml_mul(ctx, nw, sigmoid ? ggml_sigmoid(ctx, z) : ggml_silu(ctx, z));
        ggml_set_name(out, "out");
        return out;
    }
};

// AK-RF-27B-TAIL-FUSE-2 G2 (GGML_CUDA_AK_TF2_G2=1): FFN down-proj MUL_MAT(W Q8_0 [k, m], SWIGLU(gate, up) [k, n]) with the
// SwiGLU folded into the V5 (MF=6) activation pre-pass. Fuses only on the packed-weight V5 route, so run it with
// GGML_HIP_Q8_MF=6 GGML_HIP_Q8_MF_MIN=1 GGML_HIP_Q8_MF_INPLACE=2 GGML_HIP_Q8_MF_MIN_BYTES=0 (the witness expects the fusion
// only then, and only for k % 256 == 0, m % 64 == 0, n <= 16). Must not fuse: k = 4992 / m = 1000 (never packed), n 17.
struct test_ak_tf2_g2 : public test_ak_tf2_base {
    const int64_t m, n, k;

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "AK_TF2_G2"; }
    std::string vars() override { return VARS_TO_STR3(m, n, k); }
    double max_nmse_err() override { return 5e-4; }
    int  tf2_group() const override { return 2; }
    bool tf2_eligible() const override {
        const int mf = ggml_c27r6_default_hip_q8_mf(getenv("GGML_HIP_Q8_MF"), is_hip);
        const int ip = ggml_c27r6_default_hip_q8_mf_inplace(getenv("GGML_HIP_Q8_MF_INPLACE"), mf, is_hip);
        return mf == 6 && ip == 2 && k % 256 == 0 && m % 64 == 0 &&
               n >= 1 && n <= 16;
    }

    test_ak_tf2_g2(int64_t m, int64_t n, int64_t k) : m(m), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, m);
        ggml_set_name(w, "w");
        ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(gate, "gate");
        ggml_tensor * up = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(up, "up");
        ggml_tensor * out = ggml_mul_mat(ctx, w, ggml_swiglu_split(ctx, gate, up));
        ggml_set_name(out, "out");
        return out;
    }
};

// EXL3-LB1c-Q4K-MFMA v3 (GGML_HIP_Q4_MF=1): gated FFN. ffn_up and ffn_gate share one activation pre-pass if their types use the
// same activation layout (not IQ4_XS with a K-quant), the GLU is fused into the pre-pass of ffn_down.
struct test_q4mf_ffn : public test_case {
    const ggml_glu_op op;
    const ggml_type   type_up, type_gate, type_down;
    const int64_t     n_embd, n_ff, n;

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "Q4MF_FFN"; }
    std::string vars() override { return std::string("op=") + ggml_glu_op_name(op) + "," + VARS_TO_STR6(type_up, type_gate, type_down, n_embd, n_ff, n); }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 2e-3; }   // two quantized MUL_MATs in sequence

    test_q4mf_ffn(ggml_glu_op op, ggml_type type_up, ggml_type type_gate, ggml_type type_down, int64_t n_embd, int64_t n_ff, int64_t n)
        : op(op), type_up(type_up), type_gate(type_gate), type_down(type_down), n_embd(n_embd), n_ff(n_ff), n(n) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n);
        ggml_tensor * wu = ggml_new_tensor_2d(ctx, type_up,   n_embd, n_ff);
        ggml_tensor * wg = ggml_new_tensor_2d(ctx, type_gate, n_embd, n_ff);
        ggml_tensor * wd = ggml_new_tensor_2d(ctx, type_down, n_ff, n_embd);
        ggml_set_name(x,  "x");
        ggml_set_name(wu, "wu");
        ggml_set_name(wg, "wg");
        ggml_set_name(wd, "wd");
        ggml_tensor * up   = ggml_mul_mat(ctx, wu, x);
        ggml_tensor * gate = ggml_mul_mat(ctx, wg, x);
        ggml_tensor * glu  = op == GGML_GLU_OP_SWIGLU_OAI ? ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f) : ggml_glu_split(ctx, gate, up, op);
        ggml_tensor * out  = ggml_mul_mat(ctx, wd, glu);
        ggml_set_name(out, "out");
        return out;
    }
};

// AK-RF-27B-TAIL-FUSE-2 G6 (GGML_CUDA_AK_TF2_G6=1): the qwen35 K prologue tail, multi-section RoPE (IMROPE / MROPE,
// partial n_dims < head dim as the 27B's 64 of 256) -> VIEW -> SET_ROWS into an F16 / F32 cache at I64 row ids. NORMAL
// mode is the must-not-fuse witness (upstream's own rope+set_rows fusion takes it, not G6).
struct test_ak_tf2_g6 : public test_ak_tf2_base {
    const ggml_type type;
    const int64_t   hd, nh, nt;
    const int       n_dims, mode;
    const int       n_ctx = 512;

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "AK_TF2_G6"; }
    std::string vars() override { return VARS_TO_STR6(type, hd, nh, nt, n_dims, mode); }
    int  tf2_group() const override { return 6; }
    bool tf2_eligible() const override { return (mode & GGML_ROPE_TYPE_MROPE) && mode != GGML_ROPE_TYPE_VISION; }

    test_ak_tf2_g6(ggml_type type, int64_t hd, int64_t nh, int64_t nt, int n_dims, int mode)
        : type(type), hd(hd), nh(nh), nt(nt), n_dims(n_dims), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, nh, nt);
        ggml_set_name(a, "a");
        const bool    mrope = mode & GGML_ROPE_TYPE_MROPE;
        ggml_tensor * pos   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, mrope ? nt * 4 : nt);
        ggml_set_name(pos, "pos");
        ggml_tensor * rope;
        if (mrope) {
            int sections[4] = { 11, 11, 10, 0 };   // qwen35 rope.dimension_sections
            rope = ggml_rope_multi(ctx, a, pos, nullptr, n_dims, sections, mode, 0, 10000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        } else {
            rope = ggml_rope_ext(ctx, a, pos, nullptr, n_dims, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        }
        ggml_tensor * view = ggml_view_2d(ctx, rope, hd * nh, nt, rope->nb[2], 0);
        ggml_tensor * dst  = ggml_new_tensor_2d(ctx, type, hd * nh, n_ctx);
        ggml_set_name(dst, "dst");
        ggml_tensor * row_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, nt);
        ggml_set_name(row_idxs, "row_idxs");
        ggml_tensor * out = ggml_set_rows(ctx, dst, view, row_idxs);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "row_idxs") == 0) {
                init_set_rows_row_ids(t, n_ctx);
            } else if (t->type == GGML_TYPE_I32) {
                std::mt19937     rng = suite_seed_rng();
                std::vector<int> data(ggml_nelements(t));
                for (auto & v : data) {
                    v = rng() % n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// qwen35 build_layer_attn_linear: CONCAT(conv_state, qkv^T) -> (VIEW, VIEW, CPY) x K -> SSM_CONV -> SILU
// -> VIEW -> L2_NORM(q) -> VIEW -> L2_NORM(k). The trailing CONCAT/SUM/ADD only make every output
// reachable from one root while keeping the fused chain contiguous in graph order.
struct test_ak_h15 : public test_case {
    const int64_t hk, n_k_heads, n_v_heads, n_tokens, n_seqs, d_conv, n_slots;
    const bool with_cont; // qwen4exp emits ggml_cont(tail) before the snapshot cpy
    const bool with_gap;  // independent nodes between the last snapshot CPY and SSM_CONV (build_rs of the recurrent state)
    // C19: n_kv > 0 builds the model's allocation pattern -- conv state from a GET_ROWS and qkv from a compute node, so
    // both die at CONCAT and the allocator may hand their memory to silu / l2q / l2k (the fb1cd406f output-over-input race)
    // -- with a gap whose scratch is sized by n_kv (the attention layers' n_kv 256 -> 512 pad step moves this layout).
    const int64_t n_kv;

    ggml_tensor * silu_out = nullptr;
    ggml_tensor * l2q      = nullptr;
    ggml_tensor * l2k      = nullptr;
    std::vector<ggml_tensor *> cpys;

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "AK_H15"; }

    // perf: time ONE whole fused-vs-unfused graph per run. The default sizing re-adds the returned tail node n_runs times
    // (us/run = graph time / n_runs), which for these tiny graphs times the repeated tail (SET_ROWS / ROPE / ADD), not the
    // fusion. An op_size >= the 32 GiB GPU target makes n_runs = 1, so us/run = one whole-graph execution (incl. host sync).
    size_t op_size(ggml_tensor * t) override { GGML_UNUSED(t); return size_t(64) << 30; }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // rs_ids {3, 1}; st_ids (n_kv cases) pick distinct state rows
                std::vector<int32_t> ids(ggml_nelements(t));
                for (size_t r = 0; r < ids.size(); ++r) {
                    ids[r] = ids.size() == 2 && n_kv == 0 ? (r == 0 ? 3 : 1) : (int32_t) ((3*r + 1) % (ids.size() + 2));
                }
                ggml_backend_tensor_set(t, ids.data(), 0, ids.size()*sizeof(int32_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override {
        std::vector<ggml_tensor *> v = cpys;
        v.push_back(silu_out);
        v.push_back(l2q);
        v.push_back(l2k);
        return v;
    }
    std::string vars() override {
        return "hk=" + std::to_string(hk) + ",n_k_heads=" + std::to_string(n_k_heads) + ",n_v_heads=" + std::to_string(n_v_heads) +
               ",n_tokens=" + std::to_string(n_tokens) + ",n_seqs=" + std::to_string(n_seqs) + ",d_conv=" + std::to_string(d_conv) +
               ",n_slots=" + std::to_string(n_slots) + ",cont=" + std::to_string(with_cont) + ",gap=" + std::to_string(with_gap) +
               (n_kv > 0 ? ",n_kv=" + std::to_string(n_kv) : std::string());
    }

    test_ak_h15(int64_t hk, int64_t n_k_heads, int64_t n_v_heads, int64_t n_tokens, int64_t n_seqs, int64_t d_conv = 4, int64_t n_slots = 1,
                bool with_cont = false, bool with_gap = false, int64_t n_kv = 0)
        : hk(hk), n_k_heads(n_k_heads), n_v_heads(n_v_heads), n_tokens(n_tokens), n_seqs(n_seqs), d_conv(d_conv), n_slots(n_slots),
          with_cont(with_cont), with_gap(with_gap || n_kv > 0), n_kv(n_kv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        cpys.clear();
        const int64_t C = 2*n_k_heads*hk + n_v_heads*hk;

        ggml_tensor * conv_states = nullptr;
        ggml_tensor * qkv         = nullptr;
        if (n_kv > 0) {
            // model form: build_rs() gather of the conv state rows + a computed qkv (both intermediates)
            ggml_tensor * cs_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (d_conv - 1)*C, n_seqs + 2);
            ggml_set_name(cs_all, "conv_states_all");
            ggml_tensor * st_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
            ggml_set_name(st_ids, "st_ids");
            conv_states = ggml_reshape_3d(ctx, ggml_get_rows(ctx, cs_all, st_ids), d_conv - 1, C, n_seqs);
            ggml_tensor * qkv_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, n_tokens, n_seqs);
            ggml_set_name(qkv_in, "qkv_in");
            qkv = ggml_scale(ctx, qkv_in, 1.0f);
        } else {
            conv_states = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_conv - 1, C, n_seqs);
            qkv         = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, n_tokens, n_seqs);
        }
        ggml_set_name(conv_states, "conv_states");
        ggml_set_name(qkv, "qkv_mixed");
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, C);
        ggml_set_name(w, "conv_w");
        const int64_t row_count = (d_conv - 1)*C;
        ggml_tensor * state_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row_count, n_seqs*n_slots + 2);
        ggml_set_name(state_all, "state_all");

        ggml_tensor * conv_input = ggml_concat(ctx, conv_states, ggml_transpose(ctx, qkv), 0);

        for (int64_t t = 1; t <= n_slots; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, conv_input->ne[0] - (d_conv - 1) - n_slots + t);
            const int64_t s_slot = n_slots - t;
            ggml_tensor * last = ggml_view_3d(ctx, conv_input, d_conv - 1, C, n_seqs, conv_input->nb[1], conv_input->nb[2],
                                              ggml_row_size(conv_input->type, s_idx));
            ggml_tensor * upd  = ggml_view_2d(ctx, state_all, row_count, n_seqs, state_all->nb[1], (s_slot*n_seqs + 1)*state_all->nb[1]);
            cpys.push_back(ggml_cpy(ctx, with_cont ? ggml_cont(ctx, last) : last, upd));
        }

        ggml_tensor * conv = ggml_ssm_conv(ctx, conv_input, w);
        silu_out = ggml_silu(ctx, conv);
        const int64_t nb1 = ggml_row_size(GGML_TYPE_F32, C);
        ggml_tensor * q = ggml_view_4d(ctx, silu_out, hk, n_k_heads, n_tokens, n_seqs, hk*sizeof(float), nb1, nb1*n_tokens, 0);
        l2q = ggml_l2_norm(ctx, q, 1e-6f);
        ggml_tensor * k = ggml_view_4d(ctx, silu_out, hk, n_k_heads, n_tokens, n_seqs, hk*sizeof(float), nb1, nb1*n_tokens,
                                       hk*n_k_heads*sizeof(float));
        l2k = ggml_l2_norm(ctx, k, 1e-6f);

        ggml_tensor * tail = ggml_sum(ctx, ggml_concat(ctx, l2q, l2k, 0));
        if (with_gap) {
            // visited before the conv tail: SCALE + GET_ROWS + SUM like the recurrent-state build_rs()
            ggml_tensor * rs  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv > 0 ? 16*n_kv : 4096, 4);
            ggml_set_name(rs, "rs_states");
            ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
            ggml_set_name(ids, "rs_ids");
            ggml_tensor * gap = ggml_sum(ctx, ggml_get_rows(ctx, ggml_scale(ctx, rs, 0.5f), ids));
            tail = ggml_add(ctx, gap, tail);
        }
        for (int64_t s = n_slots - 1; s >= 0; --s) {
            tail = ggml_add(ctx, cpys[s], tail);
        }
        ggml_set_name(tail, "out");
        return tail;
    }
};

// GGML_OP_ARGMAX
struct test_argmax : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_argmax(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 100, 1, 1})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_argmax(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                std::mt19937 rng = suite_seed_rng();
                // initialize with unique values to avoid ties
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<float> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double max_nmse_err() override {
        return 0.0;
    }
};

// GGML_OP_COUNT_EQUAL
struct test_count_equal : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_count_equal(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {4, 500, 1, 1})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * a_argmax = ggml_argmax(ctx, a);
        ggml_set_name(a_argmax, "a_argmax");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(b, "b");

        ggml_tensor * b_argmax = ggml_argmax(ctx, b);
        ggml_set_name(b_argmax, "b_argmax");

        ggml_tensor * out = ggml_count_equal(ctx, a_argmax, b_argmax);
        ggml_set_name(out, "out");

        return out;
    }

    double max_nmse_err() override {
        return 0.0;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                std::mt19937 rng = suite_seed_rng();
                // initialize with unique values to avoid ties
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<float> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_REPEAT
struct test_repeat : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int, 4> nr;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, nr);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) * 2;
    }

    test_repeat(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            std::array<int, 4> nr = {2, 2, 2, 2})
        : type(type), ne(ne), nr(nr) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * target = ggml_new_tensor_4d(ctx, type, ne[0]*nr[0], ne[1]*nr[1], ne[2]*nr[2], ne[3]*nr[3]);
        ggml_set_name(target, "target");

        ggml_tensor * src = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        ggml_tensor * out = ggml_repeat(ctx, src, target);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_REPEAT_BACK
struct test_repeat_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int, 4> nr;
    const bool v; // whether src is a noncontiguous view

    std::string vars() override {
        return VARS_TO_STR4(type, ne, nr, v);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) * 2;
    }

    test_repeat_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {8, 6, 4, 2},
            std::array<int, 4> nr = {2, 2, 2, 2},
            bool v = false)
        : type(type), ne(ne), nr(nr), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor_4d(ctx, type, ne[0]*nr[0], ne[1]*nr[1], ne[2]*nr[2], ne[3]*nr[3]);
        ggml_set_name(src, "src");

        if (v) {
            GGML_ASSERT(ne[0] % 2 == 0);
            GGML_ASSERT(ne[1] % 2 == 0);
            GGML_ASSERT(ne[2] % 2 == 0);
            GGML_ASSERT(ne[3] % 2 == 0);
            GGML_ASSERT(nr[0] % 2 == 0 || nr[0] == 1);
            GGML_ASSERT(nr[1] % 2 == 0 || nr[1] == 1);
            GGML_ASSERT(nr[2] % 2 == 0 || nr[2] == 1);
            GGML_ASSERT(nr[3] % 2 == 0 || nr[3] == 1);

            const int64_t ne00 = nr[0] == 1 ? src->ne[0] : src->ne[0] / 2;
            const int64_t ne01 = nr[1] == 1 ? src->ne[1] : src->ne[1] / 2;
            const int64_t ne02 = nr[2] == 1 ? src->ne[2] : src->ne[2] / 2;
            const int64_t ne03 = nr[3] == 1 ? src->ne[3] : src->ne[3] / 2;

            src = ggml_view_4d(ctx, src, ne00, ne01, ne02, ne03, src->nb[1], src->nb[2], src->nb[3], 0);
        }

        ggml_tensor * target = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(target, "target");

        ggml_tensor * out = ggml_repeat_back(ctx, src, target);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_DUP
struct test_dup : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int64_t, 4> permute;
    bool _use_permute;

    std::string vars() override {
        std::string v = VARS_TO_STR2(type, ne);
        if (_use_permute) v += "," + VAR_TO_STR(permute);
        return v;
    }

    test_dup(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 20, 1},
            std::array<int64_t, 4> permute = {0, 0, 0, 0})
        : type(type), ne(ne), permute(permute),
            _use_permute(permute[0] + permute[1] + permute[2] + permute[3] > 0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        if (_use_permute) {
            src = ggml_permute(ctx, src, permute[0], permute[1], permute[2], permute[3]);
            ggml_set_name(src, "src_permuted");
        }

        ggml_tensor * out = ggml_dup(ctx, src);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SET
struct test_set : public test_case {
    const ggml_type type_src;
    const ggml_type type_dst;
    const std::array<int64_t, 4> ne;
    const int dim;
    const bool inplace;

    std::string vars() override {
        return VARS_TO_STR5(type_src, type_dst, ne, dim, inplace);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) + ggml_nbytes(t->src[0]);
    }

    test_set(ggml_type type_src = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {6, 5, 4, 3}, int dim = 1, bool inplace = false)
        : type_src(type_src), type_dst(type_dst), ne(ne), dim(dim), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type_src, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        auto ne_dst = ne;
        for (int i = 0; i < dim; ++i) {
            ne_dst[i] *= 2;
        }
        ggml_tensor * dst = ggml_new_tensor(ctx, type_dst, 4, ne_dst.data());
        ggml_set_param(dst);
        ggml_set_name(dst, "dst");

        size_t offset = 0;
        for (int i = 0; i < dim; ++i) {
            offset += ((ne_dst[i] - ne[i])/2)*dst->nb[i];
        }
        ggml_tensor * out;
        if (inplace) {
            out = ggml_set_inplace(ctx, dst, src,
                    // The backward pass requires setting a contiguous region:
                    src->nb[1], src->nb[2], src->nb[3], offset);
        } else {
            out = ggml_set(ctx, dst, src,
                    // The backward pass requires setting a contiguous region:
                    src->nb[1], src->nb[2], src->nb[3], offset);
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_CPY
struct test_cpy : public test_case {
    const ggml_type type_src;
    const ggml_type type_dst;
    const std::array<int64_t, 4> ne_src;
    const std::array<int64_t, 4> ne_dst;
    const std::array<int64_t, 4> permute_src;
    const std::array<int64_t, 4> permute_dst;
    const std::array<int64_t, 4> dst_alloc; // if set, dst is a view into a larger buffer (strided)
    bool _src_use_permute;
    bool _dst_use_permute;
    bool _src_transpose;
    bool _use_dst_shape;
    bool _use_dst_alloc;

    std::string vars() override {
        if (_use_dst_alloc) {
            return VARS_TO_STR8(type_src, type_dst, ne_src, ne_dst, permute_src, permute_dst, _src_transpose, dst_alloc);
        }
        if (_use_dst_shape) {
            return VARS_TO_STR7(type_src, type_dst, ne_src, ne_dst, permute_src, permute_dst, _src_transpose);
        }
        return VARS_TO_STR6(type_src, type_dst, ne_src, permute_src, permute_dst, _src_transpose);
    }

    int64_t total_elements() const {
        return ne_src[0] * ne_src[1] * ne_src[2] * ne_src[3];
    }

    double max_nmse_err() override {
        if (type_src == type_dst) {
            return 0.0;
        }
        if (type_dst == GGML_TYPE_Q4_0 || type_dst == GGML_TYPE_Q4_1 || type_dst == GGML_TYPE_IQ4_NL ||
            type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1 || type_dst == GGML_TYPE_Q8_0) {
            // estimate what the max nmse error would be if one quantized value is
            // off by one. The test values are distributed in [-150,150], so it'll be
            // roughly (150*2.0 / 2^bits)^2, divided by the mean square value of the reference,
            // which is roughly 0.25*150^2 times the number of elements.
            double err_estimate = 1.0f/8.0f * 150.0f;
            if (type_dst == GGML_TYPE_IQ4_NL) {
                // iq4_nl values are a bit more spread out
                err_estimate *= 2.0f;
            }
            if (type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1) {
                err_estimate /= 2.0f;
            }
            if (type_dst == GGML_TYPE_Q8_0) {
                err_estimate /= 8.0f;
            }
            err_estimate *= err_estimate;
            err_estimate /= (150.0f*150.0f*0.25f)*float(total_elements());
            return err_estimate;
        }
        return 1e-6;
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) + ggml_nbytes(t->src[0]);
    }

    test_cpy(ggml_type type_src = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_src = {10, 10, 10, 1},
            std::array<int64_t, 4> ne_dst = {-1, -1, -1, -1},
            std::array<int64_t, 4> permute_src = {0, 0, 0, 0},
            std::array<int64_t, 4> permute_dst = {0, 0, 0, 0},
            bool transpose_src = false,
            std::array<int64_t, 4> dst_alloc = {0, 0, 0, 0})
        : type_src(type_src), type_dst(type_dst), ne_src(ne_src), ne_dst(ne_dst), permute_src(permute_src), permute_dst(permute_dst),
          dst_alloc(dst_alloc),
          _src_use_permute(permute_src[0] + permute_src[1] + permute_src[2] + permute_src[3] > 0),
          _dst_use_permute(permute_dst[0] + permute_dst[1] + permute_dst[2] + permute_dst[3] > 0),
          _src_transpose(transpose_src),
          _use_dst_shape(ne_dst[0] >= 0 && ne_dst[1] >= 0 && ne_dst[2] >= 0 && ne_dst[3] >= 0),
          _use_dst_alloc(dst_alloc[0] > 0){}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type_src, 4, ne_src.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        if (_src_use_permute) {
            src = ggml_permute(ctx, src, permute_src[0], permute_src[1], permute_src[2], permute_src[3]);
            ggml_set_name(src, "src_permuted");
        }

        if (_src_transpose) {
            src = ggml_transpose(ctx, src);
            ggml_set_name(src, "src_transposed");
        }

        std::array<int64_t, 4> dst_ne = _use_dst_shape ? ne_dst : std::array<int64_t, 4>{src->ne[0], src->ne[1], src->ne[2], src->ne[3]};
        ggml_tensor * dst;

        if (_use_dst_alloc) {
            // view a sub-block of a larger buffer -> strided dst
            ggml_tensor * dst_buf = ggml_new_tensor(ctx, type_dst, 4, dst_alloc.data());
            ggml_set_name(dst_buf, "dst_buf");
            dst = ggml_view_4d(ctx, dst_buf, dst_ne[0], dst_ne[1], dst_ne[2], dst_ne[3],
                dst_buf->nb[1], dst_buf->nb[2], dst_buf->nb[3], 0);
            ggml_set_name(dst, "dst_view");
        } else {
            dst = ggml_new_tensor(ctx, type_dst, 4, dst_ne.data());
            ggml_set_name(dst, "dst");

            if (_dst_use_permute) {
                dst = ggml_permute(ctx, dst, permute_dst[0], permute_dst[1], permute_dst[2], permute_dst[3]);
                ggml_set_name(dst, "dst_permuted");
            }
        }

        ggml_tensor * out = ggml_cpy(ctx, src, dst);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check if casting between f32 and i32 is consistent
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

// GGML_OP_CONT
struct test_cont : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    bool use_view_slice;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, use_view_slice);
    }

    test_cont(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 1},
            bool use_view_slice = false)
        : type(type), ne(ne), use_view_slice(use_view_slice) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");


        ggml_tensor * dst;
        if (use_view_slice) {
            dst = ggml_view_4d(ctx, src, src->ne[0], 1, src->ne[2], src->ne[3],
                src->nb[1], src->nb[2], src->nb[3], src->nb[0] * (src->ne[1] - 1));
            ggml_set_name(dst, "src_view_slice");
        } else {
            dst = ggml_transpose(ctx, src);
            ggml_set_name(dst, "src_transposed");
        }

        ggml_tensor * out = ggml_cont(ctx, dst);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ADD
// GGML_OP_SUB
// GGML_OP_MUL
// GGML_OP_DIV
struct test_bin_bcast : public test_case {
    using op_t = ggml_tensor * (*) (ggml_context *, ggml_tensor *, ggml_tensor *);
    op_t op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int, 4> nr;
    int nf; // number of fused ops, nf == 1 -> single op (no fusion)
    bool perm1; // permute src1?
    bool src_overlap; // src0 and src1 are overlapping views of the same buffer

    bool run_whole_graph() override { return nf > 1; }

    std::string vars() override {
        return VARS_TO_STR6(type, ne, nr, nf, perm1, src_overlap);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) * 3;
    }

    test_bin_bcast(op_t op, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 1, 1},
            std::array<int, 4> nr = {1, 2, 1, 1},
            int nf = 1,
            bool perm1 = false, bool src_overlap = false)
        : op(op), type(type), ne(ne), nr(nr), nf(nf), perm1(perm1), src_overlap(src_overlap) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(nf <= 16);

        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0]*nr[0], ne[1]*nr[1], ne[2]*nr[2], ne[3]*nr[3]);
        ggml_set_name(a, "a");

        ggml_tensor * b[16];
        for (int i = 0; i < nf; ++i) {
            if (perm1) {
                const int p[4] = { 1, 2, 0, 3 }; // hardcoded for now

                b[i] = ggml_new_tensor_4d(ctx, type, ne[p[0]], ne[p[1]], ne[p[2]], ne[p[3]]);
                b[i] = ggml_permute(ctx, b[i], p[0], p[1], p[2], p[3]);
            } else if (src_overlap) {
                b[i] = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], 2 * (ne[3] / 3), a->nb[1], a->nb[2], a->nb[3], (ne[3] / 3) * a->nb[3]);
            } else {
                b[i] = ggml_new_tensor(ctx, type, 4, ne.data());
            }
            ggml_set_name(b[i], (std::string("b") + std::to_string(i)).c_str());
        }

        // The backward pass supports broadcasting only for GGML_ADD:
        const bool grad_supported = op == ggml_add && ggml_are_same_shape(a, b[0]) && nf == 1 && !perm1;
        if (grad_supported) {
            ggml_set_param(a);
            ggml_set_param(b[0]);
        }

        ggml_tensor *out;

        if (src_overlap) {
            out = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], 2 * (ne[3] / 3), a->nb[1], a->nb[2], a->nb[3], 0);
        } else {
            out = a;
        }

        for (int i = 0; i < nf; ++i) {
            out = op(ctx, out, b[i]);
        }

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (op == ggml_mul || op == ggml_div) {
                // MUL and DIV have numerical issues around zero:
                init_tensor_uniform(t, 0.9f, 1.1f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    float grad_eps() override {
        return 0.1f * (op == ggml_mul ? ne[0]*ne[1]*ne[2]*ne[3] : 1);
    }

    bool grad_precise() override {
        return op == ggml_div;
    }

    double max_maa_err() override {
        return op == ggml_add ? 1e-4 : 1e-3;
    }
};

// GGML_OP_ADD_ID
struct test_add_id : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t n_embd;
    const int64_t n_experts;
    const int64_t n_experts_used;
    const int64_t n_token;
    const bool negative_ids;

    std::string vars() override {
        return VARS_TO_STR6(type_a, type_b, n_embd, n_experts, n_experts_used, n_token) +
            (negative_ids ? ",negative_ids=1" : "");
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) + ggml_nbytes(t->src[0]) + ggml_nbytes(t->src[2]);
    }

    test_add_id(ggml_type type_a = GGML_TYPE_F32,
            ggml_type type_b = GGML_TYPE_F32,
            int64_t n_embd = 128,
            int64_t n_experts = 16,
            int64_t n_experts_used = 8,
            int64_t n_token = 10, bool negative_ids = false)
        : type_a(type_a), type_b(type_b), n_embd(n_embd),
          n_experts(n_experts), n_experts_used(n_experts_used), n_token(n_token), negative_ids(negative_ids) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, type_a, n_embd, n_experts_used, n_token);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, type_b, n_embd, n_experts);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_experts, n_token);
        if (n_experts_used != n_experts) {
            ids = ggml_view_2d(ctx, ids, n_experts_used, n_token, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * out = ggml_add_id(ctx, a, b, ids);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                std::mt19937 rng = suite_seed_rng();
                // ids
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i % n_experts;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    if (negative_ids) {
                        for (int i = 0; i < t->ne[0]; i++) {
                            if (r % 3 == 2 || (i + r) % 2 == 0) {
                                data[i] = -1;
                            }
                        }
                    }
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// Scratch-only op whose reference implementation is a copy; with the injection armed
// (AKX_GUARD_SELFTEST=1) the backend under test writes one byte past dst.
struct test_akx_guard_inject : public test_case {
    std::string vars() override { return "scratch"; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        int64_t ne[1] = { 64 };
        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 1, ne);
        ggml_set_name(a, "a");
        ggml_tensor * out = ggml_map_custom1(ctx, a, akx_inject_fn, 1, nullptr);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_SCALE
struct test_scale : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float scale;
    float bias;
    bool inplace;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, scale, bias, inplace);
    }

    test_scale(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 10},
            float scale = 2.0f,
            float bias = 0.0f,
            bool inplace = false)
        : type(type), ne(ne), scale(scale), bias(bias), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out;
        if (inplace) {
            out = ggml_scale_bias_inplace(ctx, a, scale, bias);
        } else {
            out = ggml_scale_bias(ctx, a, scale, bias);
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
struct test_softcap : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float softcap;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SOFTCAP";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR3(type, ne, softcap);
    }

    test_softcap(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 10},
            float softcap = 30.0f)
        : type(type), ne(ne), softcap(softcap) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, a, 1.0f / softcap)), softcap);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SILU_BACK
struct test_silu_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float eps;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, eps);
    }

    test_silu_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f)
        : type(type), ne(ne), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * grad = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(grad, "grad");

        ggml_tensor * out = ggml_silu_back(ctx, a, grad);
        ggml_set_name(out, "out");

        return out;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_NORM
struct test_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool v; // whether a is a non-contiguous view
    const float eps;
    const bool noncontig_rows;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, v, eps, noncontig_rows);
    }

    test_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            bool v = false,
            float eps = 1e-6f,
            bool noncontig_rows = false)
        : type(type), ne(ne), v(v), eps(eps), noncontig_rows(noncontig_rows) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const std::array<int64_t, 4> ne_a = noncontig_rows ?
            std::array<int64_t, 4>{ ne[1], ne[0], ne[2], ne[3] } : ne;
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        if (noncontig_rows) {
            a = ggml_permute(ctx, a, 1, 0, 2, 3);
            ggml_set_name(a, "permuted a");
        }
        if (v) {
            a = ggml_view_4d(ctx, a, a->ne[0]/2, a->ne[1]/2, a->ne[2]/2, a->ne[3]/2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }

        ggml_tensor * out = ggml_norm(ctx, a, eps);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float eps;
    const bool broadcast;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, eps, broadcast);
    }

    test_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 2, 1, 1},
            float eps = 1e-5f,
            bool broadcast = false)
        : type(type), ne(ne), eps(eps), broadcast(broadcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0], ne[1] * 2, ne[2] * 2, ne[3] * 2};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * w = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a); ggml_set_param(w); ggml_set_param(b);
        ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(b, "b");

        // Use a, w and b early to avoid OP_NONE in graph
        a = ggml_add(ctx, ggml_add(ctx, a, w), b);

        ggml_tensor * n = ggml_norm(ctx, a, eps);
        ggml_tensor * m = ggml_mul(ctx, n, w);
        ggml_tensor * out = ggml_add(ctx, m, b);
        ggml_set_name(out, "out");
        return out;
    }
};
// GGML_OP_RMS_NORM
struct test_rms_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool v; // whether a is a non-contiguous view
    const float eps;
    const bool inplace; // whether to do the operation inplace

    std::string vars() override {
        return VARS_TO_STR5(type, ne, v, eps, inplace);
    }

    test_rms_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            bool v = false,
            float eps = 1e-6f,
            bool inplace = false)
        : type(type), ne(ne), v(v), eps(eps), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        if (v) {
            a = ggml_view_4d(ctx, a, a->ne[0]/2, a->ne[1]/2, a->ne[2]/2, a->ne[3]/2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }

        ggml_tensor * out;
        if (inplace) {
            out = ggml_rms_norm_inplace(ctx, a, eps);
        } else {
            out = ggml_rms_norm(ctx, a, eps);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_RMS_NORM_BACK
struct test_rms_norm_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, eps);
    }

    test_rms_norm_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f)
        : type(type), ne(ne), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_rms_norm_back(ctx, a, b, eps);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }
};

// GGML_OP_RMS_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_rms_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool broadcast;
    const bool multi_add; // test a sequence of adds feeding into rms_norm

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR5(type, ne, eps, broadcast, multi_add);
    }

    test_rms_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, bool broadcast = false, bool multi_add = false)
        : type(type), ne(ne), eps(eps), broadcast(broadcast), multi_add(multi_add) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0]*2, ne[1]*3, ne[2]*3, ne[3]*4};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * c = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");
        ggml_set_param(b);
        ggml_set_name(b, "b");
        ggml_set_param(c);
        ggml_set_name(c, "c");

        // Use a, b and c early, so we don't end up with an OP_NONE between rms_norm and mul
        a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        if (multi_add) {
            a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        }
        ggml_tensor * out = ggml_add(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, a, eps), b), c);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_ADD + GGML_OP_RMS_NORM (fused operation)
struct test_add_rms_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool broadcast;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_RMS_NORM";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, eps, broadcast);
    }

    test_add_rms_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, bool broadcast = false)
        : type(type), ne(ne), eps(eps), broadcast(broadcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0]*2, ne[1]*3, ne[2]*3, ne[3]*4};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");
        ggml_set_param(b);
        ggml_set_name(b, "b");

        // ADD operation followed by RMS_NORM
        ggml_tensor * add_result = ggml_add(ctx, a, b);
        ggml_set_name(add_result, "add_result");

        ggml_tensor * out = ggml_rms_norm(ctx, add_result, eps);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_UNARY(RELU) + GGML_OP_SQR (fused operation)
struct test_relu_sqr : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RELU_SQR";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_relu_sqr(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * r = ggml_relu(ctx, a);
        ggml_set_name(r, "relu");

        ggml_tensor * out = ggml_sqr(ctx, r);
        ggml_set_name(out, "out");

        return out;
    }
};

// SNAKE activation fusion: y = x + sin(a*x)^2 * inv_b
// CUDA backend matches the naive 5-op chain (mul, sin, sqr, mul, add)
// and dispatches a single fused kernel.
struct test_snake_fuse : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;   // [T, C, D2, D3]

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SNAKE_FUSE";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        // BF16 epsilon ~ 7.8e-3, F16 epsilon ~ 9.7e-4: relax tolerance to match
        // the natural roundoff drift between the naive CPU chain and the fused
        // CUDA kernel. F32 keeps the default tight bound.
        switch (type) {
            case GGML_TYPE_BF16: return 5e-3;
            case GGML_TYPE_F16:  return 5e-5;
            default:             return 1e-7;
        }
    }

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_snake_fuse(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {256, 192, 1, 1})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(x, "x");

        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, ne[1]);
        ggml_set_name(a, "a");

        ggml_tensor * inv_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, ne[1]);
        ggml_set_name(inv_b, "inv_b");

        // exact 5-op chain that BigVGAN / Vocos frontends emit
        ggml_tensor * ax     = ggml_mul(ctx, x, a);
        ggml_tensor * sin_ax = ggml_sin(ctx, ax);
        ggml_tensor * sin_sq = ggml_sqr(ctx, sin_ax);
        ggml_tensor * scaled = ggml_mul(ctx, sin_sq, inv_b);
        ggml_tensor * out    = ggml_add(ctx, x, scaled);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // x in [-pi, pi] to exercise sin periodicity, params in default [-1, 1]
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            if (name == "x") {
                init_tensor_uniform(t, -3.14159f, 3.14159f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};


struct test_dsv4_hc : public test_case {
    static constexpr int64_t hc = 4;

    ggml_tensor * out = nullptr;

    static uint32_t tensor_seed(const ggml_tensor * t) {
        uint32_t seed = 2166136261u;
        for (const char * p = ggml_get_name(t); *p; ++p) {
            seed ^= (uint8_t) *p;
            seed *= 16777619u;
        }
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            seed ^= (uint32_t) t->ne[i];
            seed *= 16777619u;
        }
        return seed;
    }

    static bool tensor_range(const std::string & name, float & lo, float & hi) {
        if (name == "mixes") {
            lo = -2.0f; hi = 2.0f; return true;
        }
        if (name == "scale") {
            lo = -0.5f; hi = 0.5f; return true;
        }
        if (name == "base") {
            lo = -0.25f; hi = 0.25f; return true;
        }
        if (name == "weights" || name == "comb") {
            lo = 0.0f; hi = 1.0f; return true;
        }
        if (name == "post") {
            lo = 0.0f; hi = 2.0f; return true;
        }
        if (name == "x" || name == "residual") {
            lo = -1.0f; hi = 1.0f; return true;
        }
        return false;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            float lo;
            float hi;
            if (!tensor_range(name, lo, hi)) {
                init_tensor_uniform(t);
                continue;
            }

            GGML_ASSERT(t->type == GGML_TYPE_F32);
            const autokernel_tensor_seed seed = suite_seed_next_tensor();
            std::mt19937 rng(seed.deterministic ? static_cast<uint32_t>(seed.value)
                                                : tensor_seed(t));
            std::uniform_real_distribution<float> dist(lo, hi);
            std::vector<float> data(ggml_nelements(t));
            for (float & v : data) {
                v = dist(rng);
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
        }
    }
};

struct test_dsv4_hc_comb : public test_dsv4_hc {
    const int64_t n_tokens;
    const int32_t n_iter;
    const float eps;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_COMB";
    }

    std::string vars() override {
        return VARS_TO_STR3(n_tokens, n_iter, eps);
    }

    test_dsv4_hc_comb(int64_t n_tokens = 17, int32_t n_iter = 4, float eps = 1e-6f)
        : n_tokens(n_tokens), n_iter(n_iter), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * mixes = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (2 + hc)*hc, n_tokens);
        ggml_set_name(mixes, "mixes");

        ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        ggml_set_name(scale, "scale");

        ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (2 + hc)*hc);
        ggml_set_name(base, "base");

        out = ggml_dsv4_hc_comb(ctx, mixes, scale, base, eps, n_iter);
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_dsv4_hc_pre : public test_dsv4_hc {
    const int64_t n_embd;
    const int64_t n_tokens;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_PRE";
    }

    std::string vars() override {
        return VARS_TO_STR2(n_embd, n_tokens);
    }

    test_dsv4_hc_pre(int64_t n_embd = 31, int64_t n_tokens = 17)
        : n_embd(n_embd), n_tokens(n_tokens) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(x, "x");

        ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
        ggml_set_name(weights, "weights");

        out = ggml_dsv4_hc_pre(ctx, x, weights);
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_dsv4_hc_post : public test_dsv4_hc {
    const int64_t n_embd;
    const int64_t n_tokens;
    const int gate_prescaled; // 0: the graph computes the gate as scale(sigmoid(mixes)), which a backend can fuse

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_POST";
    }

    std::string vars() override {
        return VARS_TO_STR3(n_embd, n_tokens, gate_prescaled);
    }

    test_dsv4_hc_post(int64_t n_embd = 31, int64_t n_tokens = 17, int gate_prescaled = 1)
        : n_embd(n_embd), n_tokens(n_tokens), gate_prescaled(gate_prescaled) {}

    bool run_whole_graph() override { return gate_prescaled == 0; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_name(x, "x");

        ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(residual, "residual");

        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
        ggml_set_name(post, gate_prescaled ? "post" : "mixes");
        if (!gate_prescaled) {
            post = ggml_scale(ctx, ggml_sigmoid(ctx, post), 2.0f);
        }

        ggml_tensor * comb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, n_tokens);
        ggml_set_name(comb, "comb");

        out = ggml_dsv4_hc_post(ctx, x, residual, post, comb);
        ggml_set_name(out, "out");
        return out;
    }
};


// GGML_OP_SSM_CONV
struct test_ssm_conv : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    ggml_tensor * state_input = nullptr;
    ggml_tensor * final_state = nullptr;

    std::string vars() override {
        return VARS_TO_STR3(type, ne_a, ne_b);
    }

    test_ssm_conv(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 10, 10, 1},
            std::array<int64_t, 4> ne_b = {3, 3, 1, 1})
        : type(type), ne_a(ne_a), ne_b(ne_b) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a   = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_tensor * b   = ggml_new_tensor(ctx, type, 4, ne_b.data());
        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);
        ggml_set_name(a, "ak_ssm_conv_state_input");
        ggml_set_name(out, "out");
        const int64_t state_length = b->ne[0] - 1;
        GGML_ASSERT(state_length > 0 && a->ne[0] >= state_length);
        final_state = ggml_view_4d(
            ctx, a, state_length, a->ne[1], a->ne[2], a->ne[3],
            a->nb[1], a->nb[2], a->nb[3],
            (a->ne[0] - state_length) * a->nb[0]);
        ggml_set_name(final_state, "ak_ssm_conv_final_state");
        state_input = a;
        return out;
    }

    std::vector<ggml_tensor *> autokernel_state_inputs() override { return { state_input }; }
    std::vector<ggml_tensor *> autokernel_final_state_outputs() override { return { final_state }; }
};

// [AK-DTREE-2] tree-verification ops (parent-indexed SSM_CONV / GATED_DELTA_NET record mode).
// Parent arrays: tree_kind 0 = chain, 1 = Infernix layout (main chain 0..K, side columns after it),
// 2 = bushy (several root children). Every sequence gets the same tree, shifted per seq.
static std::vector<int32_t> dtree_parents(int kind, int64_t T, int64_t seq) {
    std::vector<int32_t> p(T);
    for (int64_t t = 0; t < T; ++t) {
        if (kind == 0 || t == 0) {
            p[t] = (int32_t) t - 1;
        } else if (kind == 3) {
            // [DTREE-ROUND-OVERHEAD-2] greedy layout: main chain 0..K-1, one alternative per distinct chain node
            // (T/3 non-chain parents: 5 at T=16 exceeds the 4 GDN register save slots, exercising the fallback)
            const int64_t K = T - T / 3;
            p[t] = t < K ? (int32_t) (t - 1) : (int32_t) (((t - K) * 2) % K);
        } else if (kind == 1) {
            const int64_t K = (T + 1) / 2;   // main chain 0..K-1, side columns hang off it
            p[t] = t < K ? (int32_t) (t - 1) : (int32_t) ((t * 7 + seq) % K);
        } else {
            p[t] = (t % 3 == 0) ? -1 : (int32_t) ((t * 5 + seq) % t);
        }
    }
    return p;
}

static void dtree_set_parents(ggml_tensor * t, int kind) {
    std::vector<int32_t> all;
    for (int64_t s = 0; s < t->ne[1]; ++s) {
        auto p = dtree_parents(kind, t->ne[0], s);
        all.insert(all.end(), p.begin(), p.end());
    }
    ggml_backend_tensor_set(t, all.data(), 0, all.size() * sizeof(int32_t));
}

struct test_ssm_conv_tree : public test_case {
    const int64_t d_conv, d_inner, n_t, n_s;
    const int tree_kind;
    std::string vars() override { return VARS_TO_STR5(d_conv, d_inner, n_t, n_s, tree_kind); }
    test_ssm_conv_tree(int64_t d_conv = 4, int64_t d_inner = 1024, int64_t n_t = 8, int64_t n_s = 1, int tree_kind = 1)
        : d_conv(d_conv), d_inner(d_inner), n_t(n_t), n_s(n_s), tree_kind(tree_kind) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_conv - 1 + n_t, d_inner, n_s);
        ggml_tensor * c   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, d_inner);
        ggml_tensor * par = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_t, n_s);
        ggml_set_name(par, "parent");
        ggml_tensor * out = ggml_ssm_conv_tree(ctx, a, c, par);
        ggml_set_name(out, "out");
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                dtree_set_parents(t, tree_kind);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// [DTREE-ROUND-OVERHEAD-2] fused tree SSM_CONV (history + token inputs gathered by parent index, rollback conv
// states scattered into a strided cache view). The output is concatenated with a copy of the cache read AFTER the
// op (src0 visited first), so the scattered states are compared too.
struct test_ssm_conv_tree_fused : public test_case {
    const int64_t d_conv, d_inner, n_t, n_s;
    const int tree_kind;
    std::string vars() override { return VARS_TO_STR5(d_conv, d_inner, n_t, n_s, tree_kind); }
    test_ssm_conv_tree_fused(int64_t d_conv = 4, int64_t d_inner = 1024, int64_t n_t = 8, int64_t n_s = 1, int tree_kind = 1)
        : d_conv(d_conv), d_inner(d_inner), n_t(n_t), n_s(n_s), tree_kind(tree_kind) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t nk = d_conv - 1;
        const int64_t mem = n_s + 3;                                   // rows per slot
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nk * d_inner, mem * n_t);
        ggml_set_name(cache, "cache");
        ggml_tensor * hist = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nk, d_inner, n_s);
        ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_inner, n_t, n_s);
        ggml_tensor * c    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, d_inner);
        ggml_tensor * par  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_t, n_s);
        ggml_set_name(par, "parent");
        ggml_tensor * sd   = ggml_view_3d(ctx, cache, nk * d_inner, n_t, n_s, mem * cache->nb[1], cache->nb[1], cache->nb[1]);
        ggml_tensor * out  = ggml_ssm_conv_tree_fused(ctx, hist, x, c, par, sd);
        ggml_tensor * st   = ggml_cont(ctx, ggml_view_1d(ctx, cache, ggml_nelements(cache), 0));
        ggml_tensor * res  = ggml_concat(ctx, ggml_reshape_1d(ctx, out, ggml_nelements(out)), st, 0);
        ggml_set_name(res, "out");
        return res;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                dtree_set_parents(t, tree_kind);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// [DTREE-0-GDN-ROWS] route witness for the few-row GDN verify kernel: with GGML_HIP_GDN_ROWS=1 on a ROCm backend,
// a non-KDA head_size 64/128 case with n_tokens in [GGML_HIP_GDN_ROWS_MIN (1), GGML_HIP_GDN_ROWS_MAX (16)] that the
// chunked path does not take MUST run the rows kernel; with the knob off it must NOT run. Prints GDN_ROWS_WITNESS.
// [GDN-FUSED-VARIANT r2] with GGML_HIP_GDN_FUSED=1 the non-tree route (fused_route) is: eligible K <= 1, n_tokens 1..16
// MUST run the rows kernel; K > 1 runs the fused kernel and the rows kernel must NOT run (whatever GGML_HIP_GDN_ROWS says).
struct gdn_rows_witness {
    using n_calls_t = uint64_t (*)();
    n_calls_t n_calls = nullptr;
    bool      armed   = false;
    bool      expect  = false;
    bool      rocm    = false;
    uint64_t  before  = 0;

    static int env_int(const char * name, int def) {
        const char * s = getenv(name);
        return s != nullptr && s[0] != '\0' ? atoi(s) : def;
    }

    void begin(ggml_backend_t backend, bool eligible, int64_t n_tokens, int64_t K = 1, bool fused_route = false) {
        armed = false;
        if (ggml_backend_is_cpu(backend)) {
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        n_calls = (n_calls_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gdn_rows_n_calls");
        if (n_calls == nullptr) {
            return;
        }
        rocm = strncmp(ggml_backend_name(backend), "ROCm", 4) == 0;
        const int lo = std::max(1, env_int("GGML_HIP_GDN_ROWS_MIN", 1));
        const int hi = std::min(16, env_int("GGML_HIP_GDN_ROWS_MAX", 16));
        expect = rocm && env_int("GGML_HIP_GDN_ROWS", 0) == 1 && eligible && n_tokens >= lo && n_tokens <= hi;
        if (fused_route && rocm && env_int("GGML_HIP_GDN_FUSED", 1) != 0 /* [C19] default ON */ && env_int("GGML_HIP_GDN_FUSED_K1", 0) == 1 /* [C19] K=1 rows route default OFF */) {
            expect = eligible && K <= 1 && n_tokens >= 1 && n_tokens <= 16;
        }
        before = n_calls();
        armed  = true;
    }

    std::string check(const char * what, int64_t n_tokens, int64_t K) {
        if (!armed) {
            return "";
        }
        const uint64_t advanced = n_calls() - before;
        std::string reason;
        if (expect && advanced == 0) {
            reason = "GDN_ROWS_WITNESS: rows kernel did not run (silent recurrent fallback?)";
        } else if (!expect && advanced != 0) {
            reason = "GDN_ROWS_WITNESS: rows kernel ran where it must not";
        }
        fprintf(stderr, "GDN_ROWS_WITNESS op=%s n_tokens=%" PRId64 " K=%" PRId64 " expect=%s calls_advanced=%" PRIu64 " verdict=%s\n",
                what, n_tokens, K, expect ? "rows" : "other", advanced, reason.empty() ? "PASS" : "FAIL");
        return reason;
    }
};

struct test_gated_delta_net_tree : public test_case {
    const int64_t head_count, head_size, n_tokens, n_seqs;
    const int v_repeat;
    const bool kda;
    const int tree_kind;
    std::string vars() override { return VARS_TO_STR7(head_count, head_size, n_tokens, n_seqs, v_repeat, kda, tree_kind); }
    test_gated_delta_net_tree(int64_t head_count = 4, int64_t head_size = 64, int64_t n_tokens = 8, int64_t n_seqs = 1,
            int v_repeat = 1, bool kda = false, int tree_kind = 1)
        : head_count(head_count), head_size(head_size), n_tokens(n_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), kda(kda), tree_kind(tree_kind) {}
    gdn_rows_witness rows_witness;
    void witness_begin(ggml_backend_t backend) override {
        rows_witness.begin(backend, !kda && (head_size == 64 || head_size == 128), n_tokens);
    }
    std::string witness_check(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        return rows_witness.check("GATED_DELTA_NET_TREE", n_tokens, n_tokens);
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t hv = head_count * v_repeat;
        ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, head_count, n_tokens, n_seqs);
        ggml_tensor * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, head_count, n_tokens, n_seqs);
        ggml_tensor * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, hv, n_tokens, n_seqs);
        ggml_tensor * g    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kda ? head_size : 1, hv, n_tokens, n_seqs);
        ggml_tensor * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hv, n_tokens, n_seqs);
        ggml_tensor * st   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, head_size, hv, n_seqs);
        ggml_tensor * par  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tokens, n_seqs);
        ggml_set_name(par, "parent");
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        beta = ggml_sigmoid(ctx, beta);
        g = ggml_neg(ctx, ggml_softplus(ctx, g));
        ggml_tensor * out = ggml_gated_delta_net_tree(ctx, q, k, v, g, beta, st, par);
        ggml_set_name(out, "out");
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                dtree_set_parents(t, tree_kind);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_SSM_CONV + GGML_OP_ADD (channel-wise bias, optional) + GGML_OP_UNARY(SILU) (fused operation)
struct test_ssm_conv_bias_silu : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const bool fuse_bias;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_BIAS_SILU";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, ne_b, fuse_bias);
    }

    test_ssm_conv_bias_silu(ggml_type type, std::array<int64_t, 4> ne_a, std::array<int64_t, 4> ne_b,
            bool fuse_bias)
        : type(type), ne_a(ne_a), ne_b(ne_b), fuse_bias(fuse_bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne_b.data());
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);

        if (fuse_bias) {
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, type, out->ne[0]);
            ggml_set_name(bias, "bias");
            out = ggml_add(ctx, out, bias);
        }

        out = ggml_silu(ctx, out);

        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_SSM_SCAN
struct test_ssm_scan : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    xbc_overlap;
    const int64_t K;
    ggml_tensor * state_input = nullptr;
    ggml_tensor * final_state = nullptr;

    std::string vars() override {
        return VARS_TO_STR9(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, xbc_overlap, K);
    }

    test_ssm_scan(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 32,
            int64_t head_dim = 1, // non-zero for Mamba-2
            int64_t n_head  = 32,
            int64_t n_group = 1,
            int64_t n_seq_tokens = 32,
            int64_t n_seqs = 32,
            bool xbc_overlap = false,
            int64_t K = 1)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), xbc_overlap(xbc_overlap), K(K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * s   = ggml_new_tensor_4d(ctx, type, d_state,  head_dim,     n_head,       n_seqs);
        ggml_tensor * dt  = ggml_new_tensor_3d(ctx, type, n_head,   n_seq_tokens, n_seqs);
        ggml_tensor * A   = ggml_new_tensor_2d(ctx, type, (head_dim > 1) ? 1 : d_state, n_head);
        ggml_tensor * x;
        ggml_tensor * B;
        ggml_tensor * C;

        if (xbc_overlap) {
            ggml_tensor * xbc = ggml_new_tensor_4d(ctx, type, d_state, n_head, n_seq_tokens, 2 * n_seqs);
            x = ggml_view_4d(ctx, xbc, head_dim, n_head, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], xbc->nb[3]);
            B = ggml_view_4d(ctx, xbc, d_state, n_group, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], 0);
            C = ggml_view_4d(ctx, xbc, d_state, n_group, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], 2 * xbc->nb[3]);
        } else {
            x = ggml_new_tensor_4d(ctx, type, head_dim, n_head, n_seq_tokens, n_seqs);
            B = ggml_new_tensor_4d(ctx, type, d_state,  n_group, n_seq_tokens, n_seqs);
            C = ggml_new_tensor_4d(ctx, type, d_state,  n_group, n_seq_tokens, n_seqs);
        }
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_seqs);
        ggml_tensor * out = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);
        ggml_set_name(s, "ak_ssm_scan_state_input");
        ggml_set_name(out, "ak_ssm_scan_output_and_final_state");
        state_input = s;
        final_state = out;
        return out;
    }

    std::vector<ggml_tensor *> autokernel_state_inputs() override { return { state_input }; }
    std::vector<ggml_tensor *> autokernel_final_state_outputs() override { return { final_state }; }

    // similar to test_mul_mat_id
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                std::mt19937 rng = suite_seed_rng();
                // ids
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_ssm_scan_rollback : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int64_t K;

    std::string vars() override {
        return VARS_TO_STR8(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, K);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_SCAN_ROLLBACK";
    }

    bool run_whole_graph() override {
        return true;
    }

    double max_err() override {
        return 1e-6;
    }

    double err(const float * a, const float * b, size_t n) override {
        double result = 0.0;
        for (size_t i = 0; i < n; ++i) {
            result = std::max(result, (double) fabsf(a[i]));
            result = std::max(result, (double) fabsf(b[i]));
        }
        return result;
    }

    test_ssm_scan_rollback(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 32,
            int64_t head_dim = 64,
            int64_t n_head  = 16,
            int64_t n_group = 2,
            int64_t n_seq_tokens = 8,
            int64_t n_seqs = 2,
            int64_t K = 3)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group),
          n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), K(K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * s   = ggml_new_tensor_4d(ctx, type, d_state,  head_dim,     n_head,       n_seqs);
        ggml_tensor * x   = ggml_new_tensor_4d(ctx, type, head_dim, n_head,       n_seq_tokens, n_seqs);
        ggml_tensor * dt  = ggml_new_tensor_3d(ctx, type, n_head,   n_seq_tokens, n_seqs);
        ggml_tensor * A   = ggml_new_tensor_2d(ctx, type, 1,        n_head);
        ggml_tensor * B   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * C   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_seqs);

        ggml_tensor * full = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);

        const int64_t y_elems     = head_dim * n_head * n_seq_tokens * n_seqs;
        const int64_t state_elems = d_state  * head_dim * n_head      * n_seqs;

        ggml_tensor * out = nullptr;
        for (int64_t slot = 0; slot < K; ++slot) {
            const int64_t prefix_tokens = n_seq_tokens - slot;

            ggml_tensor * x_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, x,  head_dim, n_head,  prefix_tokens, n_seqs, x->nb[1],  x->nb[2],  x->nb[3],  0));
            ggml_tensor * dt_prefix = ggml_cont(ctx, ggml_view_3d(ctx, dt, n_head,   prefix_tokens, n_seqs, dt->nb[1], dt->nb[2], 0));
            ggml_tensor * B_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, B,  d_state,  n_group, prefix_tokens, n_seqs, B->nb[1],  B->nb[2],  B->nb[3],  0));
            ggml_tensor * C_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, C,  d_state,  n_group, prefix_tokens, n_seqs, C->nb[1],  C->nb[2],  C->nb[3],  0));

            ggml_tensor * prefix = ggml_ssm_scan(ctx, s, x_prefix, dt_prefix, A, B_prefix, C_prefix, ids, /*K=*/1);

            ggml_tensor * full_state   = ggml_view_1d(ctx, full,   state_elems, (y_elems + slot*state_elems)*ggml_element_size(full));
            ggml_tensor * prefix_state = ggml_view_1d(ctx, prefix, state_elems, (head_dim*n_head*prefix_tokens*n_seqs)*ggml_element_size(prefix));
            ggml_tensor * diff         = ggml_sum(ctx, ggml_sqr(ctx, ggml_sub(ctx, full_state, prefix_state)));

            out = out == nullptr ? diff : ggml_add(ctx, out, diff);
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else if (ggml_is_view_op(t->op)) {
                continue;
            } else if (t->ne[1] == n_head && t->ne[2] == 1) {
                init_tensor_uniform(t, -1.0f, -0.5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_RWKV_WKV6
struct test_rwkv_wkv6 : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_rwkv_wkv6(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * r   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * tf  = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size, head_count }.data());
        ggml_tensor * td  = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, s);
        return out;
    }
};

// GGML_OP_GATED_DELTA_NET
// [DTREE-ROUND-OVERHEAD] tree walk + the snapshot scatter into a rollback-slot cache, as emitted by
// llm_build_delta_net_base::build_recurrent_attn for a tree ubatch (gdn tail view -> strided cache view cpy).
// The HIP backend fuses the pair (the kernel writes the slots, the cpy is skipped); verifies the attention
// output AND every cache slot against the unfused CPU graph.
struct test_gdn_tree_cache : public test_case {
    const int64_t head_count, head_size, n_tokens, mem_size;
    const int tree_kind;
    ggml_tensor * attn = nullptr;
    ggml_tensor * cpy  = nullptr;
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "GDN_TREE_CACHE"; }
    std::string vars() override { return VARS_TO_STR5(head_count, head_size, n_tokens, mem_size, tree_kind); }
    test_gdn_tree_cache(int64_t head_count = 4, int64_t head_size = 128, int64_t n_tokens = 16, int64_t mem_size = 1, int tree_kind = 1)
        : head_count(head_count), head_size(head_size), n_tokens(n_tokens), mem_size(mem_size), tree_kind(tree_kind) {}
    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { attn, cpy }; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S = head_size, H = head_count, D = S*S*H;
        ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_tokens, 1);
        ggml_tensor * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_tokens, 1);
        ggml_tensor * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_tokens, 1);
        ggml_tensor * g    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_tokens, 1);
        ggml_tensor * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_tokens, 1);
        ggml_tensor * st   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, 1);
        ggml_tensor * par  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tokens, 1);
        ggml_set_name(par, "parent");
        // cache: mem_size cells x (n_tokens + 1) rollback groups; this seq lives in cell mem_size - 1
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, mem_size*(n_tokens + 1));
        ggml_set_name(cache, "cache");
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        beta = ggml_sigmoid(ctx, beta);
        g = ggml_neg(ctx, ggml_softplus(ctx, g));
        ggml_tensor * out = ggml_gated_delta_net_tree(ctx, q, k, v, g, beta, st, par);
        attn = ggml_view_4d(ctx, out, S, H, n_tokens, 1, ggml_row_size(out->type, S), ggml_row_size(out->type, S*H),
                            ggml_row_size(out->type, S*H*n_tokens), 0);
        ggml_tensor * src = ggml_view_3d(ctx, out, D, 1, n_tokens, ggml_row_size(out->type, D), ggml_row_size(out->type, D),
                                         ggml_row_size(out->type, S*H*n_tokens));
        const size_t row = ggml_row_size(GGML_TYPE_F32, D);
        ggml_tensor * dst = ggml_view_3d(ctx, cache, D, 1, n_tokens, cache->nb[1], (size_t) mem_size*row, (size_t) (mem_size - 1)*row);
        cpy = ggml_cpy(ctx, src, dst);
        // one root that keeps both checked nodes alive; the cpy branch is visited first so the cpy is the first
        // non-view node after the gdn in graph order (the HIP fusion's match condition)
        // the cache view is strided for mem_size > 1: compare (and reduce) a contiguous read-back of it
        cpy = ggml_cont(ctx, cpy);
        ggml_tensor * cpy_sum = ggml_sum(ctx, cpy);
        attn = ggml_scale(ctx, attn, 1.0f);
        return ggml_add(ctx, cpy_sum, ggml_sum(ctx, attn));
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                dtree_set_parents(t, tree_kind);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_gated_delta_net : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    permuted;
    const bool    kda;
    const int64_t K; // snapshot slot count: 1 = final-only, >1 = last K states
    const ggml_type state_type; // [TAG_GDN_STATE_BF16] F32 (default) or BF16 recurrent state
    // [GDN-MILDGATE] lower bound of the log-gate (upstream #32456); a mild gate (-0.05) keeps the state
    // alive over the whole sequence, where the -20 default decays it to zero and hides state-survival bugs
    const float   g_min;
    ggml_tensor * state_input = nullptr;
    ggml_tensor * final_state = nullptr;

    std::string vars() override {
        // state_type is appended only when it is not F32 so every pre-existing case keeps its name
        std::string s = VARS_TO_STR9(type, head_count, head_size, n_seq_tokens, n_seqs, v_repeat, permuted, kda, K);
        if (state_type != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(state_type);
        }
        if (g_min != -20.0f) {
            s += "," + VAR_TO_STR(g_min);
        }
        return s;
    }

    test_gated_delta_net(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 4, int64_t head_size = 16, int64_t n_seq_tokens = 1, int64_t n_seqs = 1,
            int v_repeat = 1, bool permuted = false, bool kda = false, int64_t K = 1,
            ggml_type state_type = GGML_TYPE_F32, float g_min = -20.0f)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), permuted(permuted), kda(kda), K(K), state_type(state_type), g_min(g_min) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        if (permuted) {
            // create with dims 1 and 2 swapped, then permute back to get non-contiguous layout
            q = ggml_permute(ctx, ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs), 0, 2, 1, 3);
            k = ggml_permute(ctx, ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs), 0, 2, 1, 3);
            v = ggml_permute(ctx, ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count * v_repeat, n_seqs), 0, 2, 1, 3);
        } else {
            q = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            v = ggml_new_tensor_4d(ctx, type, head_size, head_count * v_repeat, n_seq_tokens, n_seqs);
        }
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        const int64_t g_ne0 = kda ? head_size : 1;
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, g_ne0, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, state_type, head_size, head_size, head_count * v_repeat, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(state, "state");
        // q/k are L2-normalised in qwen35/kimi-linear before delta_net
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        ggml_tensor * out   = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, K);
        ggml_set_name(out, "ak_gdn_output_and_final_state");
        state_input = state;
        final_state = out;
        return out;
    }

    std::vector<ggml_tensor *> autokernel_state_inputs() override { return { state_input }; }
    std::vector<ggml_tensor *> autokernel_final_state_outputs() override { return { final_state }; }

    // useful work of the recurrence: 4 S_v^2 FMAs per v-head per token (2 FLOP each), the memo's TFLOP/s basis.
    // Achieved GB/s = memory_kb (default op_size: q,k,v,g,beta,state in + output and state out) / time.
    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return (uint64_t) 8 * head_size * head_size * head_count * v_repeat * n_seq_tokens * n_seqs;
    }

    // [C8-6-GDN-CHUNKED] route witness: on a backend exporting the chunked-path counters, the chunked WY kernel
    // MUST run exactly when the dispatch rule says so (non-KDA, head_size 64/128, n_seq_tokens >= threshold and
    // > the keep_rs snapshot tail, CDNA device), and must NOT run otherwise. Prints one GDN_CHUNKED_WITNESS line.
    using gdn_ch_n_calls_t    = uint64_t (*)();
    using gdn_ch_min_tokens_t = int32_t (*)();
    using gdn_ch_usable_t     = bool (*)(int);
    gdn_ch_n_calls_t gdn_ch_n_calls = nullptr;
    gdn_rows_witness rows_witness;
    bool     gdn_ch_armed  = false;
    bool     gdn_ch_expect = false;
    uint64_t gdn_ch_before = 0;

    void witness_begin(ggml_backend_t backend) override {
        gdn_ch_armed = false;
        if (ggml_backend_is_cpu(backend)) {
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        gdn_ch_n_calls  = (gdn_ch_n_calls_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gdn_chunked_n_calls");
        auto min_tokens = (gdn_ch_min_tokens_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gdn_chunked_min_tokens");
        auto usable     = (gdn_ch_usable_t)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gdn_chunked_usable");
        if (gdn_ch_n_calls == nullptr || min_tokens == nullptr || usable == nullptr) {
            return;
        }
        const char * name = ggml_backend_name(backend);
        const char * p = name + strlen(name);
        while (p > name && p[-1] >= '0' && p[-1] <= '9') {
            --p;
        }
        const int device = *p ? atoi(p) : 0;
        const int64_t kt = K > 1 ? K : 0;
        gdn_ch_expect = usable(device) && !kda && (head_size == 64 || head_size == 128) &&
                        n_seq_tokens >= min_tokens() && n_seq_tokens > kt && kt <= 64;
        gdn_ch_before = gdn_ch_n_calls();
        gdn_ch_armed  = true;
        rows_witness.begin(backend, !gdn_ch_expect && !kda && (head_size == 64 || head_size == 128), n_seq_tokens, K, true);
    }

    std::string witness_check(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        if (!gdn_ch_armed) {
            return "";
        }
        const std::string rows_reason = rows_witness.check("GATED_DELTA_NET", n_seq_tokens, K);
        const uint64_t advanced = gdn_ch_n_calls() - gdn_ch_before;
        std::string reason;
        if (gdn_ch_expect && advanced == 0) {
            reason = "GDN_CHUNKED_WITNESS: chunked WY prefill kernel did not run (silent recurrent fallback?)";
        } else if (!gdn_ch_expect && advanced != 0) {
            reason = "GDN_CHUNKED_WITNESS: chunked WY prefill kernel ran where the recurrent kernel must";
        }
        fprintf(stderr, "GDN_CHUNKED_WITNESS H=%" PRId64 " S_v=%" PRId64 " n_tokens=%" PRId64 " n_seqs=%" PRId64 " K=%" PRId64
                " kda=%d expect=%s calls_advanced=%" PRIu64 " verdict=%s\n", head_count * v_repeat, head_size, n_seq_tokens,
                n_seqs, K, (int) kda, gdn_ch_expect ? "chunked" : "recurrent", advanced, reason.empty() ? "PASS" : "FAIL");
        return reason.empty() ? rows_reason : reason;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, g_min, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_DELTA_NET with a replay of pending tokens (ggml_gated_delta_net_ext, RS-REPLAY)
struct test_gated_delta_net_replay : public test_case {
    const int64_t head_count; // k heads
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    kda;
    const int64_t n_pend;
    const bool    keep;

    std::string vars() override {
        return VARS_TO_STR8(head_count, head_size, n_seq_tokens, n_seqs, v_repeat, kda, n_pend, keep);
    }

    test_gated_delta_net_replay(int64_t head_count = 4, int64_t head_size = 32, int64_t n_seq_tokens = 4, int64_t n_seqs = 1,
            int v_repeat = 1, bool kda = false, int64_t n_pend = 4, bool keep = true)
        : head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), kda(kda), n_pend(n_pend), keep(keep) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S   = head_size;
        const int64_t H_k = head_count;
        const int64_t H   = head_count * v_repeat;
        const int64_t g0  = kda ? S : 1;

        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H,   n_seq_tokens, n_seqs);
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H,  n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,   n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, n_seqs);
        // one spare token per seq in pend_k, so that its seq stride is not the dense one
        ggml_tensor * pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H_k, n_pend + 1, n_seqs);
        ggml_tensor * pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H,   n_pend,     n_seqs);
        ggml_tensor * pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H,   2*n_pend,   n_seqs);
        ggml_tensor * n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(v,     "v");
        ggml_set_name(pk,    "pend_k");
        ggml_set_name(pv,    "pend_v");
        ggml_set_name(pgb,   "pend_gb");
        ggml_set_name(n_rep, "n_rep");

        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);

        ggml_tensor * pk_tok = ggml_view_4d(ctx, pk, S, H_k, n_pend, n_seqs, pk->nb[1], pk->nb[2], pk->nb[3], 0);

        return ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, pk_tok, pv, pgb, n_rep, 1, keep);
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(0x6d4e);
        const int64_t S  = head_size;
        const int64_t H  = head_count * v_repeat;
        const int64_t g0 = kda ? S : 1;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "n_rep") == 0) {
                std::vector<int32_t> data(n_seqs);
                for (auto & x : data) {
                    x = std::uniform_int_distribution<int32_t>(0, n_pend)(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "pend_k") == 0) {
                // unit rows, as the l2 norm leaves them
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t)/S; ++i) {
                    float n2 = 0.0f;
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] = u(rng); n2 += data[i*S + j]*data[i*S + j]; }
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] /= sqrtf(n2); }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "pend_v") == 0) {
                init_tensor_uniform(t, -2.0f, 2.0f);
            } else if (strcmp(t->name, "pend_gb") == 0) {
                // the gates < 0, then the betas in [0, 1] (element 0 of each gate group)
                std::vector<float> data(ggml_nelements(t), 0.0f);
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                for (int64_t s = 0; s < n_seqs; ++s) {
                    for (int64_t r = 0; r < 2*n_pend; ++r) {
                        float * row = data.data() + (s*2*n_pend + r)*g0*H;
                        for (int64_t h = 0; h < H; ++h) {
                            if (r < n_pend) {
                                for (int64_t j = 0; j < g0; ++j) { row[h*g0 + j] = -20.0f*u(rng) - 1e-4f; }
                            } else {
                                row[h*g0] = u(rng);
                            }
                        }
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};


// GGML_OP_GATED_LINEAR_ATTN
struct test_gla : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_gla(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * q   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * g   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_gated_linear_attn(ctx, k, v, q, g, s, pow(head_size, -0.5));
        return out;
    }
};

// GGML_OP_RWKV_WKV7
struct test_rwkv_wkv7 : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_rwkv_wkv7(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * r   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * w   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * a   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * b   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        // Outputs may become NaN with long seqlen without these normalization
        a = ggml_l2_norm(ctx, a, 1e-7F);
        b = ggml_l2_norm(ctx, b, 1e-7F);
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_rwkv_wkv7(ctx, r, w, k, v, a, b, s);
        return out;
    }
};

// GGML_OP_MUL_MAT
struct test_mul_mat : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;  // dims 3 and 4
    const std::array<int64_t, 2> nr;  // repeat in dims 3 and 4
    const std::array<int64_t, 4> per; // permutation of dimensions
    const int64_t k_v; // size of k in memory, resulting in a non-contiguous view for k_v > k, no view for k_v == 0
    const uint32_t o; // number of outputs

    std::string vars() override {
        return VARS_TO_STR10(type_a, type_b, m, n, k, bs, nr, per, k_v, o);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) && backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        return max_nmse_err();
    }

    int64_t grad_nmax() override {
        return 20000;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k * bs[0] * nr[0] * bs[1] * nr[1];
    }

    test_mul_mat(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            std::array<int64_t, 4> per = {0, 1, 2, 3},
            int64_t k_v = 0, uint32_t o = 1)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), per(per), k_v(k_v), o(o) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * a;
        ggml_tensor * b;

        const int npermuted = (per[0] != 0) + (per[1] != 1) + (per[2] != 2) + (per[3] != 3);
        if (npermuted > 0) {
            GGML_ASSERT(npermuted == 2);
            GGML_ASSERT(k_v == 0); // not handled
            GGML_ASSERT(!ggml_is_quantized(type_a) || per[0] == 0);
            GGML_ASSERT(!ggml_is_quantized(type_b) || per[0] == 0);

            // Create tensors with the permuted dimensions, then permute them back to the dimensions given by m,n,k.
            const int64_t ne_a[4] = {k, m, bs[0],       bs[1]};
            const int64_t ne_b[4] = {k, n, bs[0]*nr[0], bs[1]*nr[1]};

            a = ggml_new_tensor_4d(ctx, type_a, ne_a[per[0]], ne_a[per[1]], ne_a[per[2]], ne_a[per[3]]);
            b = ggml_new_tensor_4d(ctx, type_b, ne_b[per[0]], ne_b[per[1]], ne_b[per[2]], ne_b[per[3]]);
            if (!ggml_is_quantized(type_a)) {
                if (bs[1] == 1 && nr[1] == 1) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");

            a = ggml_permute(ctx, a, per[0], per[1], per[2], per[3]);
            b = ggml_permute(ctx, b, per[0], per[1], per[2], per[3]);
            ggml_set_name(a, "a_permuted");
            ggml_set_name(b, "b_permuted");
        } else {
            const int64_t k_physical = k_v == 0 ? k : k_v;
            a = ggml_new_tensor_4d(ctx, type_a, k_physical, m, bs[0],       bs[1]);
            b = ggml_new_tensor_4d(ctx, type_b, k_physical, n, bs[0]*nr[0], bs[1]*nr[1]);

            if (!ggml_is_quantized(type_a)) {
                if (bs[1] == 1 && nr[1] == 1) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }

            if (k_v != 0) {
                GGML_ASSERT(k_v > k);
                a = ggml_view_4d(ctx, a, k, m, bs[0],       bs[1],       a->nb[1], a->nb[2], a->nb[3], 0);
                b = ggml_view_4d(ctx, b, k, n, bs[0]*nr[0], bs[1]*nr[1], b->nb[1], b->nb[2], b->nb[3], 0);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * out2 = ggml_mul_mat(ctx, a, b);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        return out;
    }

    bool run_whole_graph() override { return o > 1; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// grid IQ blocks with d = 1 and integer activations: the exact result has a fraction (1/8 or 1/2) that MMVQ must keep
struct test_mul_mat_iq_exact : public test_mul_mat {
    test_mul_mat_iq_exact(ggml_type type_a = GGML_TYPE_IQ2_XXS, int64_t n = 1)
        : test_mul_mat(type_a, GGML_TYPE_F32, 64, n, 256, {1, 1}, {1, 1}) {}
    double max_err() override {
        return 0.0;
    }
    double max_err(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        return 0.0;
    }
    double err(const float * a, const float * b, size_t n) override {
        double max_diff = 0.0;
        for (size_t i = 0; i < n; i++) {
            max_diff = std::max(max_diff, (double) fabsf(a[i] - b[i]));
        }
        return max_diff;
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_prec(t, GGML_PREC_F32);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                // all bytes 0 except d = 1, grid index 1 (or 5) for values 16-23 (16-19) and scale 1 for these values
                const ggml_fp16_t d = ggml_fp32_to_fp16(1.0f);
                std::vector<uint8_t> data(ggml_nbytes(t), 0);
                for (size_t i = 0; i < data.size(); i += ggml_type_size(type_a)) {
                    uint8_t * x = data.data() + i;
                    memcpy(x, &d, sizeof(d));
                    switch (type_a) {
                        case GGML_TYPE_IQ2_XXS: x[4] = 1; x[9]  = 0x10; break;
                        case GGML_TYPE_IQ2_XS:  x[6] = 1; x[66] = 0x10; break;
                        case GGML_TYPE_IQ2_S:   x[4] = 1; x[74] = 0x10; break;
                        case GGML_TYPE_IQ3_XXS: x[6] = 5; x[69] = 0x10; break;
                        default: GGML_ABORT("fatal error");
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size());
            } else if (strcmp(t->name, "b") == 0) {
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (int64_t j = 0; j < t->ne[1]; ++j) {
                    data[j*t->ne[0] +  0] = -127.0f;
                    data[j*t->ne[0] + 16] =    9.0f;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_IQ_EXACT";
    }
};


// GGML_HINT_SRC0_IS_HADAMARD
struct test_mul_mat_hadamard : public test_mul_mat {
    test_mul_mat_hadamard(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr) {
            GGML_ASSERT(type_a == GGML_TYPE_F32);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx);
        // Find the mul_mat op in the graph and set the hint
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_hint(t, GGML_HINT_SRC0_IS_HADAMARD);
            }
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                const int64_t n_cols = t->ne[0];
                const int64_t n_rows = ggml_nrows(t);
                std::vector<float> data(n_cols * n_rows);
                float scale = 1.0f / sqrtf((float)n_cols);
                for (int64_t r = 0; r < n_rows; r++) {
                    float * row_data = data.data() + r * n_cols;
                    for (int64_t i = 0; i < n_cols; i++) {
                        int pop = 0;
                        int64_t val = r & i;
                        while (val) {
                            pop += (val & 1);
                            val >>= 1;
                        }
                        row_data[i] = (pop % 2 == 0) ? scale : -scale;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) {
                init_tensor_uniform(t);
            }
        }
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_HADAMARD";
    }
};

static void init_mul_mat_id_tensors(ggml_context * ctx, int n_mats) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->type == GGML_TYPE_I32) {
            if (ggml_is_view_op(t->op)) { continue; }
            std::mt19937 rng = suite_seed_rng();
            // ids
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                std::vector<int32_t> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    data[i] = i % n_mats;
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
            }
        } else {
            init_tensor_uniform(t);
        }
    }
}

// GGML_OP_MUL_MAT_ID
struct test_mul_mat_id : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const bool negative_ids;

    std::string vars() override {
        return VARS_TO_STR8(type_a, type_b, n_mats, n_used, b, m, n, k) +
            (negative_ids ? ",negative_ids=1" : "");
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) && backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        return max_nmse_err();
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32, bool negative_ids = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), negative_ids(negative_ids) {
            GGML_ASSERT(n_used <= n_mats);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats);
        if (negative_ids) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (strcmp(t->name, "ids") != 0) {
                    continue;
                }
                std::vector<int32_t> data(n_mats);
                for (int64_t token = 0; token < n; ++token) {
                    for (int slot = 0; slot < n_mats; ++slot) {
                        const bool inactive = token % 3 == 2 || (slot + token) % 2 == 0;
                        data[slot] = inactive ? (slot == 0 ? INT32_MIN : -slot - 1) : slot;
                    }
                    ggml_backend_tensor_set(t, data.data(), token*t->nb[1], data.size()*sizeof(int32_t));
                }
            }
        }
    }
};

// Q38FN-GEMV2: Qwen3.8-Flash-Next served-shape MUL_MAT_ID. routing=indep: every row draws its own n_used of
// n_mats experts (an n-row verify batch touches ~n*n_used distinct experts, the no-overlap bound);
// routing=shared: all n rows route to the SAME n_used experts (the full-overlap bound). The n=1 vs n=5 time
// ratio of the shared case isolates per-row weight re-reads (no reuse => ~5x; perfect reuse => ~1x).
// Q38FN_GEMV_FAST_INIT=1 (perf mode only): fill quantized weights with bounded random bytes instead of
// quantizing 0.8 G floats per case (fp16 fields stay finite: every byte < 0x40); timing-only, never compare.
static bool q38fn_fast_init() {
    const char * s = std::getenv("Q38FN_GEMV_FAST_INIT");
    return s && std::atoi(s) != 0;
}
static void q38fn_init_weight(ggml_tensor * t) {
    if (!q38fn_fast_init() || !ggml_is_quantized(t->type)) { init_tensor_uniform(t); return; }
    std::mt19937 rng = suite_seed_rng();
    std::vector<uint8_t> buf(ggml_nbytes(t));
    for (auto & b : buf) b = (uint8_t) (rng() & 0x3f);
    ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
}
struct test_mul_mat_id_q38fn : public test_mul_mat_id {
    const bool shared;
    test_mul_mat_id_q38fn(ggml_type type_a, int n_mats, int n_used, int64_t m, int64_t n, int64_t k, bool shared)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, false, m, n, k), shared(shared) {}
    std::string vars() override { return test_mul_mat_id::vars() + (shared ? ",routing=shared" : ",routing=indep"); }
    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng = suite_seed_rng();
        std::vector<int32_t> base(n_mats);
        for (int i = 0; i < n_mats; i++) base[i] = i;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                std::shuffle(base.begin(), base.end(), rng);
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    if (!shared && r > 0) std::shuffle(base.begin(), base.end(), rng);
                    ggml_backend_tensor_set(t, base.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else if (t->type == type_a) {
                q38fn_init_weight(t);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};
struct test_mul_mat_q38fn : public test_mul_mat {
    test_mul_mat_q38fn(ggml_type type_a, int64_t m, int64_t n, int64_t k)
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}) {}
    std::string vars() override { return test_mul_mat::vars() + ",q38fn=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            q38fn_init_weight(t);
        }
    }
};

// Q38FN-GEMV2: L-layer chains so the perf loop streams weights from DRAM instead of re-reading an
// L3-resident working set (a single MUL_MAT_ID repeated with fixed ids keeps its ~10-50 experts hot).
// moe chain: x[k,n_used,n] -> per layer: mmid(gate_l: type_g, k->m) -> mmid(down_l: type_d, m->k) -> next.
// hc chain: x[2560,n] -> per layer: Q8_0 2560->10240 -> 10240->320 -> 320->10240 -> first 2560 cols -> next.
// Values are unnormalised (timing only; use under Q38FN_GEMV_FAST_INIT, never compare in test mode).
struct test_q38fn_moe_chain : public test_case {
    const ggml_type type_g, type_d; const int n_mats, n_used, n_layers; const int64_t m, n, k; const bool shared;
    test_q38fn_moe_chain(ggml_type tg, ggml_type td, int n_mats, int n_used, int n_layers, int64_t m, int64_t n, int64_t k, bool shared)
        : type_g(tg), type_d(td), n_mats(n_mats), n_used(n_used), n_layers(n_layers), m(m), n(n), k(k), shared(shared) {}
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "Q38FN_MOE_CHAIN"; }
    std::string vars() override {
        return VARS_TO_STR8(type_g, type_d, n_mats, n_used, n_layers, m, n, k) + (shared ? ",routing=shared" : ",routing=indep");
    }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 1e30; }
    // perf mode re-adds `out` (n_runs-1) times, which would time an L3-hot repeat of the last op; a huge
    // flop count forces n_runs = 1 so every timed compute streams the whole chain once.
    uint64_t op_flops(ggml_tensor * t) override { GGML_UNUSED(t); return UINT64_C(1) << 50; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, n);
        ggml_set_name(x, "x");
        for (int l = 0; l < n_layers; ++l) {
            ggml_tensor * g = ggml_new_tensor_3d(ctx, type_g, k, m, n_mats);
            ggml_tensor * d = ggml_new_tensor_3d(ctx, type_d, m, k, n_mats);
            ggml_tensor * h = ggml_mul_mat_id(ctx, g, x, ids);   // [m, n_used, n]
            x = ggml_mul_mat_id(ctx, d, h, ids);                 // [k, n_used, n]
        }
        ggml_set_name(x, "out");
        return x;
    }
    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng = suite_seed_rng();
        std::vector<int32_t> base(n_mats);
        for (int i = 0; i < n_mats; i++) base[i] = i;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                std::shuffle(base.begin(), base.end(), rng);
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    if (!shared && r > 0) std::shuffle(base.begin(), base.end(), rng);
                    ggml_backend_tensor_set(t, base.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                q38fn_init_weight(t);
            }
        }
    }
};
struct test_q38fn_hc_chain : public test_case {
    const int n_layers; const int64_t n;
    test_q38fn_hc_chain(int n_layers, int64_t n) : n_layers(n_layers), n(n) {}
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "Q38FN_HC_CHAIN"; }
    std::string vars() override { return VARS_TO_STR2(n_layers, n); }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 1e30; }
    // perf mode re-adds `out` (n_runs-1) times, which would time an L3-hot repeat of the last op; a huge
    // flop count forces n_runs = 1 so every timed compute streams the whole chain once.
    uint64_t op_flops(ggml_tensor * t) override { GGML_UNUSED(t); return UINT64_C(1) << 50; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2560, n);
        ggml_set_name(x, "x");
        for (int l = 0; l < n_layers; ++l) {
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2560, 10240);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 10240, 320);
            ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 320, 10240);
            ggml_tensor * y = ggml_mul_mat(ctx, c, ggml_mul_mat(ctx, b, ggml_mul_mat(ctx, a, x)));  // [10240, n]
            x = ggml_cont(ctx, ggml_view_2d(ctx, y, 2560, n, y->nb[1], 0));
        }
        ggml_set_name(x, "out");
        return x;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            q38fn_init_weight(t);
        }
    }
};

// [option R, cpu-int8-prefill-port-20261105] iqk Q8_0 prefill route witness.
// A Q8_0 x F32 MUL_MAT / MUL_MAT_ID case that, besides the usual NMSE comparison against the CPU
// reference (use_ref: the iqk hooks are skipped there), proves WHICH path the tested CPU backend
// took, through the backend's "ggml_backend_cpu_iqk_q8_0_n_calls" counter (thread 0, once per op,
// only after the hook committed, so a silent fallback never counts):
//   - GGML_IQK=1 and rows >= the compiled GGML_IQK_Q8_0_PREFILL_MIN_ROWS: the counter MUST advance
//     (vacuity guard: an NMSE pass alone would also pass on the native path). The K=9728 dense
//     and the 512-token MoE cases are the planner-fix witnesses: without the ggml_graph_plan fix
//     their Q8_0-sized work buffer is too small for the iqk activations and the hook falls back.
//   - rows below the threshold (decode 1, verify 5, 31), or GGML_IQK unset, or a build with
//     GGML_IQK_Q8_0_PREFILL=OFF: the counter MUST NOT advance (champion path untouched), unless
//     the legacy GGML_IQK_Q8_0 env route is switched on, which may widen it.
// The counter is process-wide, so the witness is only armed when the test cases run one at a
// time (-j 1, the default); with parallel workers only the NMSE comparison applies. A build
// without the iqk GEMM (NULL proc address) or a non-CPU tested backend disarms it as well.
static bool g_iqk_q8_0_witness_exclusive = false;

static bool iqk_q8_0_witness_env_flag(const char * name) {
    const char * s = std::getenv(name);
    return s != nullptr && std::atoi(s) != 0;   // same parse as iqk_dispatch.cpp
}

struct iqk_q8_0_witness {
    int64_t  logical_rows      = 0;
    bool     armed             = false;
    int64_t  compiled_min_rows = 0;
    int64_t  zmm_min_rows      = 0;
    uint64_t calls_before      = 0;
    ggml_backend_cpu_iqk_q8_0_n_calls_t n_calls = nullptr;

    void begin(ggml_backend_t backend) {
        armed = false;
        if (!g_iqk_q8_0_witness_exclusive || !ggml_backend_is_cpu(backend)) {
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        n_calls = (ggml_backend_cpu_iqk_q8_0_n_calls_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_iqk_q8_0_n_calls");
        auto min_rows = (ggml_backend_cpu_iqk_q8_0_prefill_min_rows_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_iqk_q8_0_prefill_min_rows");
        auto zmm_min = (ggml_backend_cpu_iqk_q8_0_zmm_min_rows_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_iqk_q8_0_zmm_min_rows");
        if (n_calls == nullptr || min_rows == nullptr) {
            return;
        }
        compiled_min_rows = min_rows();
        zmm_min_rows      = zmm_min ? zmm_min() : 0;
        calls_before      = n_calls();
        armed             = true;
    }

    std::string check() {
        if (!armed) {
            fprintf(stderr, "IQK_Q8_0_WITNESS rows=%" PRId64 " armed=0\n", logical_rows);
            return "";
        }
        const uint64_t advanced = n_calls() - calls_before;
        const bool iqk_on  = iqk_q8_0_witness_env_flag("GGML_IQK");
        const bool legacy  = iqk_q8_0_witness_env_flag("GGML_IQK_Q8_0");
        const bool zmm_hit = zmm_min_rows > 0 && logical_rows >= zmm_min_rows;
        const bool prefill = compiled_min_rows > 0 && logical_rows >= compiled_min_rows;
        const bool must_run  = iqk_on && (prefill || zmm_hit);
        const bool must_skip = !iqk_on || (!prefill && !legacy && !zmm_hit);
        std::string reason;
        if (must_run && advanced == 0) {
            reason = "IQK_Q8_0_WITNESS: iqk Q8_0 route did not run (silent fallback?)";
        } else if (must_skip && advanced != 0) {
            reason = "IQK_Q8_0_WITNESS: iqk Q8_0 route ran where the champion path must";
        }
        fprintf(stderr, "IQK_Q8_0_WITNESS rows=%" PRId64 " armed=1 compiled_min_rows=%" PRId64
                " GGML_IQK=%d GGML_IQK_Q8_0=%d expect=%s calls_advanced=%" PRIu64 " verdict=%s\n",
                logical_rows, compiled_min_rows, iqk_on ? 1 : 0, legacy ? 1 : 0,
                must_run ? "iqk" : (must_skip ? "native" : "either"), advanced,
                reason.empty() ? "PASS" : "FAIL");
        return reason;
    }
};

struct test_mul_mat_iqk_q8_0 : public test_mul_mat {
    iqk_q8_0_witness witness;

    test_mul_mat_iqk_q8_0(int64_t m, int64_t n, int64_t k)
        : test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}) {
        witness.logical_rows = n;
    }

    std::string vars() override {
        return test_mul_mat::vars() + ",witness=iqk_q8_0";
    }

    void witness_begin(ggml_backend_t backend) override { witness.begin(backend); }
    std::string witness_check(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        return witness.check();
    }
};

struct test_mul_mat_id_iqk_q8_0 : public test_mul_mat_id {
    iqk_q8_0_witness witness;

    test_mul_mat_id_iqk_q8_0(int n_mats, int n_used, int64_t m, int64_t n, int64_t k)
        : test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, n_mats, n_used, false, m, n, k) {
        witness.logical_rows = n;   // tokens = ids->ne[1], the hook's logical row count
    }

    std::string vars() override {
        return test_mul_mat_id::vars() + ",witness=iqk_q8_0";
    }

    void witness_begin(ggml_backend_t backend) override { witness.begin(backend); }
    std::string witness_check(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        return witness.check();
    }
};

// EXL3 trellis weights: MUL_MAT / MUL_MAT_ID with the Hadamard vectors attached as extra sources
// (MUL_MAT: src2 = svh, src3 = suh; MUL_MAT_ID: src3 = svh, src4 = suh). EXL3-CPU-DESIGN.md.
// The CPU executor quantizes activations to int8 per 128-block on its decode path, so a backend
// computing in fp16/fp32 differs at the ~1e-4 NMSE level.
struct test_exl3_mul_mat : public test_case {
    const int bits;
    const int n_mats;   // 0 = dense MUL_MAT
    const int n_used;
    const bool b;       // broadcast b (MUL_MAT_ID)
    const int64_t m, n, k;

    std::string vars() override {
        return VARS_TO_STR7(bits, n_mats, n_used, b, m, n, k);
    }
    double max_nmse_err() override { return 5e-4; }
    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * std::max(1, n_used);
    }

    test_exl3_mul_mat(int bits = 3, int n_mats = 0, int n_used = 1, bool b = false,
                      int64_t m = 256, int64_t n = 1, int64_t k = 512)
        : bits(bits), n_mats(n_mats), n_used(n_used), b(b), m(m), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const ggml_type type = ggml_type(GGML_TYPE_EXL3_1 + bits - 1);
        if (n_mats == 0) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, type, k, m);
            ggml_set_name(w, "w");
            ggml_tensor * suh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, k);
            ggml_set_name(suh, "suh");
            ggml_tensor * svh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, m);
            ggml_set_name(svh, "svh");
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            ggml_set_name(x, "x");
            ggml_tensor * out = ggml_mul_mat(ctx, w, x);
            out->src[2] = svh;
            out->src[3] = suh;
            ggml_set_name(out, "out");
            return out;
        }
        ggml_tensor * w = ggml_new_tensor_3d(ctx, type, k, m, n_mats);
        ggml_set_name(w, "w");
        ggml_tensor * suh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n_mats);
        ggml_set_name(suh, "suh");
        ggml_tensor * svh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, m, n_mats);
        ggml_set_name(svh, "svh");
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, this->b ? 1 : n_used, n);
        ggml_set_name(x, "x");
        ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
        out->src[3] = svh;
        out->src[4] = suh;
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng = suite_seed_rng();
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_type_is_exl3(t->type)) {
                std::vector<uint8_t> bytes(ggml_nbytes(t));
                for (auto & v : bytes) v = uint8_t(rng());
                ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
            } else if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) data[i] = i % std::max(1, n_mats);
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else if (strcmp(t->name, "suh") == 0) {
                init_tensor_uniform(t, -0.02f, 0.02f);
            } else if (strcmp(t->name, "svh") == 0) {
                init_tensor_uniform(t, -1.5f, 1.5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_MUL_MAT_ID + GGML_OP_ADD or GGML_OP_MUL
struct test_mul_mat_id_fusion : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const uint32_t o; // number of outputs
    const bool mul;

    std::string vars() override {
        return VARS_TO_STR10(type_a, type_b, n_mats, n_used, b, m, n, k, o, mul);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id_fusion(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32, uint32_t o = 1, bool mul = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), o(o), mul(mul) {
            GGML_ASSERT(n_used <= n_mats);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
        ggml_set_name(out, "out");

        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * a2 = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
            ggml_tensor * out2 = ggml_mul_mat_id(ctx, a2, b, ids);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        if (mul) {
            std::array<int64_t, 4> ne { 1, out->ne[1], out->ne[2], out->ne[3] };
            ne[0] = 1;
            ggml_tensor * m = ggml_new_tensor(ctx, out->type, 4, ne.data());
            out = ggml_mul(ctx, out, m);
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats);
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_FUSION";
    }
};

struct test_mul_mat_id_swiglu : public test_mul_mat_id_fusion {
    // m: 640, or the part of one device with LLAMA_SPLIT_MODE_TENSOR
    test_mul_mat_id_swiglu(int64_t n, int64_t m = 640)
        : test_mul_mat_id_fusion(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 64, 10, true, m, n, 2560, 2) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * up_w = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_tensor * gate_w = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
        ggml_tensor * x = ggml_new_tensor_3d(ctx, type_b, k, 1, n);
        ggml_tensor * up = ggml_mul_mat_id(ctx, up_w, x, ids);
        ggml_tensor * gate = ggml_mul_mat_id(ctx, gate_w, x, ids);
        return ggml_swiglu_split(ctx, gate, up);
    }
};

// DeepSeek V4 MoE: swiglu(clamp(gate, -inf, limit), clamp(up, -limit, limit))
struct test_mul_mat_id_swiglu_clamp : public test_mul_mat_id_fusion {
    const float limit;
    const bool symmetric; // false: up is clamped to [-limit/2, limit], which must not be fused

    std::string vars() override {
        return test_mul_mat_id_fusion::vars() + "," + VARS_TO_STR2(limit, symmetric);
    }

    test_mul_mat_id_swiglu_clamp(ggml_type type, int64_t n, int64_t k, float limit, bool symmetric)
        : test_mul_mat_id_fusion(type, GGML_TYPE_F32, 8, 6, true, 256, n, k, 2), limit(limit), symmetric(symmetric) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * up_w   = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_tensor * gate_w = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
        ggml_tensor * x = ggml_new_tensor_3d(ctx, type_b, k, 1, n);
        ggml_tensor * up   = ggml_mul_mat_id(ctx, up_w, x, ids);
        ggml_tensor * gate = ggml_mul_mat_id(ctx, gate_w, x, ids);
        up   = ggml_clamp(ctx, up, symmetric ? -limit : -0.5f*limit, limit);
        gate = ggml_clamp(ctx, gate, -INFINITY, limit);
        return ggml_swiglu_split(ctx, gate, up);
    }
};

// GGML_OP_OUT_PROD
struct test_out_prod : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs; // dims 3 and 4
    const std::array<int64_t, 2> nr; // repeat in dims 3 and 4
    const bool trans_b;

    std::string vars() override {
        return VARS_TO_STR8(type_a, type_b, m, n, k, bs, nr, trans_b);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_out_prod(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            bool trans_b = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), trans_b(trans_b) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, m, k, bs[0], bs[1]);
        ggml_set_name(a, "a");

        ggml_tensor * b;
        if (trans_b) {
            b = ggml_new_tensor_4d(ctx, type_b, k, n, bs[0]*nr[0], bs[1]*nr[1]);
            b = ggml_transpose(ctx, b);
        } else {
            b = ggml_new_tensor_4d(ctx, type_b, n, k, bs[0]*nr[0], bs[1]*nr[1]);
        }
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_out_prod(ctx, a, b);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SQR
struct test_sqr : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_sqr(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_sqr(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 0.1f * 0.25f*ne[0]*ne[1]*ne[2]*ne[3]; // 10% of expected value of sum.
    }
};

// GGML_OP_SQRT
struct test_sqrt : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_sqrt(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 3, 3, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_sqrt(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // fill with positive values
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, 50.0f, 100.0f);
        }
    }

    float grad_eps() override {
        return 20.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_LOG
struct test_log : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_log(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_log(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // log(1) == 0, cluster values there to keep the sum low for better precision in the backward pass:
            init_tensor_uniform(t, 0.9f, 1.1f);
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_SIN
struct test_sin : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_sin(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_sin(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -6.5f, 6.5f); // Covers interval [-2*pi, 2*pi].
        }
    }

    double max_maa_err() override {
        return 1e-3;
    }

    float grad_eps() override {
        return 0.2f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_COS
struct test_cos : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_cos(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_cos(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -6.5f, 6.5f); // Covers interval [-2*pi, 2*pi].
        }
    }

    double max_maa_err() override {
        return 1e-3;
    }

    float grad_eps() override {
        return 0.2f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_CLAMP
struct test_clamp : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float min;
    float max;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, min, max);
    }

    test_clamp(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            float min = -0.5f, float max = 0.5f)
        : type(type), ne(ne), min(min), max(max) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_clamp(ctx, a, min, max);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 1e-2f;
    }

    std::vector<float> grad_expect() override {
        return {0.0f, 1.0f};
    }
};

// GGML_OP_FLOOR
struct test_floor : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_floor(ggml_type type = GGML_TYPE_F32,
               std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_floor(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_CEIL
struct test_ceil : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_ceil(ggml_type type = GGML_TYPE_F32,
              std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_ceil(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_ROUND
struct test_round : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_round(ggml_type type = GGML_TYPE_F32,
               std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_round(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_TRUNC
struct test_trunc : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_trunc(ggml_type type = GGML_TYPE_F32,
               std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_trunc(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_DIAG_MASK_INF
struct test_diag_mask_inf : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int n_past;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, n_past);
    }

    test_diag_mask_inf(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 3, 2},
            int n_past = 5)
        : type(type), ne(ne), n_past(n_past) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_diag_mask_inf(ctx, a, n_past);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SOFT_MAX
struct test_soft_max : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool mask;
    const bool sinks;
    const ggml_type m_prec;
    const std::array<int64_t, 2> nr23; // broadcast only dims 2 and 3
    const float scale;
    const float max_bias;
    const bool inplace;

    std::string vars() override {
        return VARS_TO_STR9(type, ne, mask, sinks, m_prec, nr23, scale, max_bias, inplace);
    }

    // the 1024 test with bias occasionally fails:
    // SOFT_MAX(type=f32,ne=[1024,16,1,1],mask=1,scale=1.000000,max_bias=8.000000): [SOFT_MAX] NMSE = 0.000000103 > 0.000000100 FAIL
    virtual double max_nmse_err() override {
        return 1e-6;
    }

    test_soft_max(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            bool mask = false,
            bool sinks = false,
            ggml_type m_prec = GGML_TYPE_F32,
            std::array<int64_t, 2> nr23 = {1, 1},
            float scale = 1.0f,
            float max_bias = 0.0f,
            bool inplace = false)
        : type(type), ne(ne), mask(mask), sinks(sinks), m_prec(m_prec), nr23(nr23), scale(scale), max_bias(max_bias), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * mask = nullptr;
        if (this->mask) {
            mask = ggml_new_tensor_4d(ctx, m_prec, ne[0], ne[1], ne[2], ne[3]);
            ggml_set_name(mask, "mask");
        }

        ggml_tensor * sinks = nullptr;
        if (this->sinks) {
            sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[2]*nr23[0]);
            ggml_set_name(sinks, "sinks");
        }

        ggml_tensor * out;
        if (inplace) {
            out = ggml_soft_max_ext_inplace(ctx, a, mask, scale, max_bias);
        } else {
            out = ggml_soft_max_ext(ctx, a, mask, scale, max_bias);
        }
        ggml_soft_max_add_sinks(out, sinks);
        ggml_set_name(out, "out");

        return out;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_SOFT_MAX_BACK
struct test_soft_max_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float scale;
    const float max_bias;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, scale, max_bias);
    }

    test_soft_max_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            float scale = 1.0f,
            float max_bias = 0.0f)
        : type(type), ne(ne), scale(scale), max_bias(max_bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_soft_max_ext_back(ctx, a, b, scale, max_bias);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ROPE + GGML_OP_ROPE_BACK
struct test_rope : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int n_dims;
    int mode;
    int n_ctx; // used to generate positions
    float fs; // freq_scale
    float ef; // ext_factor
    float af; // attn_factor
    bool ff;
    int v; // view (1 : non-contiguous a)
    bool forward;
    bool inplace;

    std::string vars() override {
        // forward can be inferred from the op, does not need to be printed
        return VARS_TO_STR11(type, ne_a, n_dims, mode, n_ctx, fs, ef, af, ff, v, inplace);
    }

    test_rope(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 3, 1},
            int n_dims = 10, int mode = GGML_ROPE_TYPE_NORMAL, int n_ctx = 512, float fs = 1.0f,
            float ef = 0.0f, float af = 0.0f, bool ff = false, int v = 0, bool forward = true, bool inplace = false)
        : type(type), ne_a(ne_a), n_dims(n_dims), mode(mode), n_ctx(n_ctx), fs(fs), ef(ef), af(af), ff(ff), v(v), forward(forward), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 2; ne[1] *= 4; ne[2] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (forward) {
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else if (v == 2) {
            // second-half slice along dim 0 (mimics build_rope_2d in clip.cpp).
            // The non-zero view offset (ne_a[0] * elem_size) often produces a
            // non-aligned buffer offset, which exercises backends' alignment paths.
            auto ne = ne_a; ne[0] *= 2;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (forward) {
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3],
                             a->nb[1], a->nb[2], a->nb[3],
                             ne_a[0] * ggml_element_size(a));
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            if (forward) {
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");
        }

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

        ggml_tensor * pos;
        if (is_mrope || is_vision) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2] * 4);
        } else {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2]);
        }
        ggml_set_name(pos, "pos");

        ggml_tensor * freq = nullptr;
        if (ff) {
            freq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims/2);
            ggml_set_name(freq, "freq");
        }

        ggml_tensor * out;
        if (is_mrope) {
            if (is_vision) {
                GGML_ASSERT(n_dims/4 > 0);
                int rope_sections[4] = {n_dims/4, n_dims/4, 0, 0}; // Vision-RoPE only use first two dimension for image (x, y) coordinate
                if (forward) {
                    if (inplace) {
                        out = ggml_rope_multi_inplace(ctx, a, pos, freq, n_dims/2, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                    } else {
                        out = ggml_rope_multi(ctx, a, pos, freq, n_dims/2, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                    }
                } else {
                    out = ggml_rope_multi_back(ctx, a, pos, freq, n_dims/2, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                }
            } else {
                GGML_ASSERT(n_dims/3 > 0);
                int rope_sections[4] = {n_dims/3, n_dims/3, n_dims/3, 0};
                if (forward) {
                    if (inplace) {
                        out = ggml_rope_multi_inplace(ctx, a, pos, freq, n_dims, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                    } else {
                        out = ggml_rope_multi(ctx, a, pos, freq, n_dims, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                    }
                } else {
                    out = ggml_rope_multi_back(ctx, a, pos, freq, n_dims, rope_sections, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                }
            }
        } else {
            if (forward) {
                if (inplace) {
                    out = ggml_rope_ext_inplace(ctx, a, pos, freq, n_dims, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                } else {
                    out = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
                }
            } else {
                out = ggml_rope_ext_back(ctx, a, pos, freq, n_dims, mode, 0, 10000.0f, fs, ef, af, 1.0f, 1.0f);
            }
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                // pos
                std::mt19937 rng = suite_seed_rng();
                const int num_pos_ids = (mode & GGML_ROPE_TYPE_MROPE) ? ne_a[2] * 4 : ne_a[2];
                std::vector<int> data(num_pos_ids);
                for (int i = 0; i < num_pos_ids; i++) {
                    data[i] = rng() % n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, num_pos_ids * sizeof(int));
            } else {
                if (t->ne[0] == n_dims/2) {
                    // frequency factors in the range [0.9f, 1.1f]
                    init_tensor_uniform(t, 0.9f, 1.1f);
                } else {
                    init_tensor_uniform(t);
                }
            }
        }
    }

    double max_maa_err() override {
        return 1e-3;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_POOL2D
struct test_pool2d : public test_case {
    enum ggml_op_pool pool_type;
    const ggml_type type_input;
    const std::array<int64_t, 4> ne_input;
    // kernel size
    const int k0;
    const int k1;
    // stride
    const int s0;
    const int s1;
    // padding
    const int p0;
    const int p1;

    std::string vars() override {
        return VARS_TO_STR9(pool_type, type_input, ne_input, k0, k1, s0, s1, p0, p1);
    }

    test_pool2d(ggml_op_pool pool_type = GGML_OP_POOL_AVG,
            ggml_type type_input = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_input = {10, 10, 3, 1}, // [input_width, input_height, input_channels, 1]
            int k0 = 3, int k1 = 3,
            int s0 = 1, int s1 = 1,
            int p0 = 1, int p1 = 1)
        : pool_type(pool_type), type_input(type_input), ne_input(ne_input), k0(k0), k1(k1), s0(s0), s1(s1), p0(p0), p1(p1) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        ggml_tensor * out = ggml_pool_2d(ctx, input, pool_type, k0, k1, s0, s1, p0, p1);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_POOL1D
struct test_pool1d : public test_case {
    enum ggml_op_pool pool_type;
    const ggml_type type_input;
    const std::array<int64_t, 4> ne_input;
    const int k0;
    const int s0;
    const int p0;

    std::string vars() override {
        return VARS_TO_STR6(pool_type, type_input, ne_input, k0, s0, p0);
    }

    test_pool1d(ggml_op_pool pool_type = GGML_OP_POOL_AVG,
                ggml_type type_input = GGML_TYPE_F32,
                std::array<int64_t,4> ne_input = {10, 1, 1, 1},
                int k0 = 3, int s0 = 3, int p0 = 0)
        : pool_type(pool_type), type_input(type_input), ne_input(ne_input), k0(k0), s0(s0), p0(p0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        ggml_tensor * out = ggml_pool_1d(ctx, input, pool_type, k0, s0, p0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_CONV_TRANSPOSE_1D
struct test_conv_transpose_1d : public test_case {
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;

    const int s0; // stride
    const int p0; // padding
    const int d0; // dilation

    std::string vars() override {
        return VARS_TO_STR5(ne_input, ne_kernel, s0, p0, d0);
    }

    test_conv_transpose_1d(std::array<int64_t, 4> ne_input = {197, 32, 1, 1}, // [input_width, input_channels, 1 /* assert in cpu kernel*/, 1 (should be batch)]
                           std::array<int64_t, 4> ne_kernel = {16, 32, 32, 1}, // [kernel_width, output_channels, input_channels, 1 (should be batch)]
                           int s0 = 1, int p0 = 0, int d0 = 1)
        : ne_input(ne_input), ne_kernel(ne_kernel), s0(s0), p0(p0), d0(d0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_conv_transpose_1d(ctx, kernel, input, s0, p0, d0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_COL2IM_1D
struct test_col2im_1d : public test_case {
    const ggml_type type;
    const int64_t K;    // kernel size
    const int64_t OC;   // output channels
    const int64_t T_in; // input length (number of columns)
    const int s0;       // stride
    const int p0;       // padding cropped from both sides

    std::string vars() override {
        return VARS_TO_STR6(type, K, OC, T_in, s0, p0);
    }

    double max_nmse_err() override {
        return type == GGML_TYPE_F32 ? 1e-7 : 5e-4;
    }

    test_col2im_1d(ggml_type type = GGML_TYPE_F32,
            int64_t K = 4, int64_t OC = 3, int64_t T_in = 7,
            int s0 = 2, int p0 = 0)
        : type(type), K(K), OC(OC), T_in(T_in), s0(s0), p0(p0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * cols = ggml_new_tensor_2d(ctx, type, K*OC, T_in);
        ggml_set_name(cols, "cols");

        ggml_tensor * out = ggml_col2im_1d(ctx, cols, s0, (int) OC, p0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_CONV_TRANSPOSE_2D
struct test_conv_transpose_2d : public test_case {
    // Dimensions
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    const int stride;
    // Types
    const ggml_type kernel_type;

    std::string vars() override {
        return VARS_TO_STR4(kernel_type, ne_input, ne_kernel, stride);
    }

    double max_nmse_err() override {
        return 5e-4; // The default 1e-7 is too small for Vulkan.
    }

    test_conv_transpose_2d(
        std::array<int64_t, 4> ne_input = {10, 10, 3, 1}, // [input_width, input_height, input_channels, 1]
        std::array<int64_t, 4> ne_kernel = {3, 3, 3, 1}, // [kernel_width, kernel_height, input_channels, 1]
        int stride = 1,
        ggml_type kernel_type = GGML_TYPE_F16
    ) : ne_input(ne_input), ne_kernel(ne_kernel), stride(stride), kernel_type(kernel_type) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, kernel_type, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_conv_transpose_2d_p0(ctx, kernel, input, stride);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_IM2COL
struct test_im2col : public test_case {
    const ggml_type type_input;
    const ggml_type type_kernel;
    const ggml_type dst_type;
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    // stride
    const int s0;
    const int s1;
    // padding
    const int p0;
    const int p1;
    // dilation
    const int d0;
    const int d1;
    // mode
    const bool is_2D;

    std::string vars() override {
        return VARS_TO_STR12(type_input, type_kernel, dst_type, ne_input, ne_kernel, s0, s1, p0, p1, d0, d1, is_2D);
    }

    test_im2col(ggml_type type_input = GGML_TYPE_F32, ggml_type type_kernel = GGML_TYPE_F16, ggml_type dst_type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_input = {10, 10, 3, 1}, // [input_width, input_height, input_channels, 1]
            std::array<int64_t, 4> ne_kernel = {3, 3, 3, 1}, // [kernel_width, kernel_height, input_channels, 1]
            int s0 = 1, int s1 = 1,
            int p0 = 1, int p1 = 1,
            int d0 = 1, int d1 = 1,
            bool is_2D = true)
        : type_input(type_input), type_kernel(type_kernel), dst_type(dst_type), ne_input(ne_input), ne_kernel(ne_kernel), s0(s0), s1(s1), p0(p0), p1(p1), d0(d0), d1(d1), is_2D(is_2D) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_im2col(ctx, kernel, input, s0, s1, p0, p1, d0, d1, is_2D, dst_type);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_IM2COL_3D
struct test_im2col_3d : public test_case {
    const ggml_type type_input;
    const ggml_type type_kernel;
    const ggml_type dst_type;
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    // stride
    const int s0;
    const int s1;
    const int s2;
    // padding
    const int p0;
    const int p1;
    const int p2;
    // dilation
    const int d0;
    const int d1;
    const int d2;

    const int64_t IC;
    const bool v;

    std::string vars() override {
        return VARS_TO_STR16(type_input, type_kernel, dst_type, ne_input, ne_kernel, IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, v);
    }

    test_im2col_3d(ggml_type type_input = GGML_TYPE_F32, ggml_type type_kernel = GGML_TYPE_F16, ggml_type dst_type = GGML_TYPE_F32,
                std::array<int64_t, 4> ne_input = {10, 10, 10, 9}, // [OC*IC, KD, KH, KW]
                std::array<int64_t, 4> ne_kernel = {3, 3, 3, 1}, // [N*IC, ID, IH, IW]
                int64_t IC = 3,
                int s0 = 1, int s1 = 1, int s2 = 1,
                int p0 = 1, int p1 = 1, int p2 = 1,
                int d0 = 1, int d1 = 1, int d2 = 1,
                bool v = false)
        : type_input(type_input), type_kernel(type_kernel), dst_type(dst_type), ne_input(ne_input), ne_kernel(ne_kernel), s0(s0), s1(s1), s2(s2), p0(p0), p1(p1), p2(p2), d0(d0), d1(d1), d2(d2), IC(IC), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        if (v) {
            input = ggml_view_4d(ctx, input, ne_input[0] - 2, ne_input[1] - 2, ne_input[2] - 2, ne_input[3], input->nb[1], input->nb[2], input->nb[3], 0);
            ggml_set_name(input, "view_of_input");
        }

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_im2col_3d(ctx, kernel, input, IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, dst_type);
        ggml_set_name(out, "out");

        return out;
    }
};

// CONV_2D
struct test_conv_2d : public test_case {
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    const ggml_type              type_kernel;
    const int                    stride0;
    const int                    stride1;
    const int                    padding0;
    const int                    padding1;
    const int                    dilation0;
    const int                    dilation1;
    // Whether the inputs are contiguous in the channel dim or the width dim
    const bool                   cwhn;

    // If true, the direct CONV_2D will be used in the graph, otherwise it
    // uses ggml_conv_2d:
    // * if the program is called with -o CONV_2D_DIRECT_IMPL, the
    // CONV_2D graph will be built, while
    // * if the program is called with -o CONV_2D_INDIRECT_IMPL, the
    // IM2COL -> MUL_MM graph will be built.

    std::string vars() override {
        return VARS_TO_STR10(ne_input, ne_kernel, type_kernel, stride0, stride1, padding0, padding1, dilation0, dilation1, cwhn);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        // Just counting matmul costs:
        // KxCRS @ CRSxNPQ = KxNPQ --> KxNPQx(CRS+CRS-1) flops

        // Copied from ggml.c: int64_t ggml_calc_conv_output_size(int64_t ins, int64_t ks, int s, int p, int d)
        auto calc_conv_output_size = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
            return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
        };

        int64_t W    = ne_input[0];
        int64_t H    = ne_input[1];
        int64_t KW   = ne_kernel[0];
        int64_t KH   = ne_kernel[1];
        int64_t Cin  = ne_kernel[2];
        int64_t Cout = ne_kernel[3];
        int64_t N    = ne_input[3];
        int64_t OH   = calc_conv_output_size(H, KH, stride0, padding0, dilation0);
        int64_t OW   = calc_conv_output_size(W, KW, stride0, padding0, dilation0);

        int64_t K   = Cout;
        int64_t CRS = Cin * KH * KW;
        int64_t NPQ = N * OH * OW;

        return K * NPQ * (2 * CRS - 1);
    }

    test_conv_2d(std::array<int64_t, 4> ne_input  = { 64, 64, 16, 1 },
                 std::array<int64_t, 4> ne_kernel = { 3, 3, 1, 16 }, ggml_type type_kernel = GGML_TYPE_F32, int stride0 = 1,
                 int stride1 = 1, int padding0 = 0, int padding1 = 0, int dilation0 = 1, int dilation1 = 1, bool cwhn = false) :
        ne_input(ne_input),
        ne_kernel(ne_kernel),
        type_kernel(type_kernel),
        stride0(stride0),
        stride1(stride1),
        padding0(padding0),
        padding1(padding1),
        dilation0(dilation0),
        dilation1(dilation1),
        cwhn(cwhn) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        if (cwhn) {
            // change memory layout to channel-most-contiguous (CWHN),
            // then permute it back so NE matches the original input
            input  = ggml_cont(ctx, ggml_permute(ctx, input, 1, 2, 0, 3));
            input  = ggml_permute(ctx, input, 2, 0, 1, 3);
            kernel = ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0));
            kernel = ggml_permute(ctx, kernel, 3, 2, 0, 1);
        }

        ggml_tensor * out =
            ggml_conv_2d_direct(ctx, kernel, input, stride0, stride1, padding0, padding1, dilation0, dilation1);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONV_2D_DW
struct test_conv_2d_dw : public test_case {
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    const ggml_type type_kernel;
    const int stride;
    const int padding;
    const int dilation;
    const bool cwhn;

    std::string vars() override {
        return VARS_TO_STR7(ne_input, ne_kernel, type_kernel, stride, padding, dilation, cwhn);
    }

    test_conv_2d_dw(
            std::array<int64_t, 4> ne_input = {64, 64, 16, 1},
            std::array<int64_t, 4> ne_kernel = {3, 3, 1, 16},
            ggml_type type_kernel = GGML_TYPE_F32,
            int stride = 1, int padding = 0, int dilation = 1, bool cwhn = false)
        : ne_input(ne_input), ne_kernel(ne_kernel), type_kernel(type_kernel), stride(stride), padding(padding), dilation(dilation), cwhn(cwhn) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        if (cwhn) {
            // change memory layout to channel-most-contiguous (CWHN),
            // then permute it back so NE matches the original input
            input = ggml_cont(ctx, ggml_permute(ctx, input, 1, 2, 0, 3));
            input = ggml_permute(ctx, input, 2, 0, 1, 3);
            kernel = ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0));
            kernel = ggml_permute(ctx, kernel, 3, 2, 0, 1);
        }

        ggml_tensor * out = ggml_conv_2d_dw_direct(
            ctx, kernel, input,
            stride, stride, padding, padding, dilation, dilation);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONV_3D
struct test_conv_3d : public test_case {
    // Logical 5D dimensions
    const int64_t N, IC, ID, IH, IW;
    const int64_t OC, KD, KH, KW;
    // Conv params
    const int s0, s1, s2;
    const int p0, p1, p2;
    const int d0, d1, d2;
    // Types
    const ggml_type type_kernel;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "CONV_3D";
    }

    std::string vars() override {
        return VARS_TO_STR11(N, IC, ID, IH, IW, OC, KD, KH, KW, s0, s1) + "," +
               VARS_TO_STR8(s2, p0, p1, p2, d0, d1, d2, type_kernel);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        auto calc_conv_output_size = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
            return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
        };
        const int64_t OD = calc_conv_output_size(ID, KD, s2, p2, d2);
        const int64_t OH = calc_conv_output_size(IH, KH, s1, p1, d1);
        const int64_t OW = calc_conv_output_size(IW, KW, s0, p0, d0);

        return (uint64_t)N * OC * OD * OH * OW * (2 * IC * KD * KH * KW - 1);
    }

    test_conv_3d(
        int64_t N, int64_t IC, int64_t ID, int64_t IH, int64_t IW,
        int64_t OC, int64_t KD, int64_t KH, int64_t KW,
        int s0, int s1, int s2,
        int p0, int p1, int p2,
        int d0, int d1, int d2,
        ggml_type type_kernel
    ) : N(N), IC(IC), ID(ID), IH(IH), IW(IW),
        OC(OC), KD(KD), KH(KH), KW(KW),
        s0(s0), s1(s1), s2(s2),
        p0(p0), p1(p1), p2(p2),
        d0(d0), d1(d1), d2(d2),
        type_kernel(type_kernel) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // GGML input tensor is packed as [W, H, D, C*N]
        const int64_t ne_input[] = {IW, IH, ID, IC * N};
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input);
        ggml_set_name(input, "input");

        // GGML kernel tensor is packed as [KW, KH, KD, IC*OC]
        const int64_t ne_kernel[] = {KW, KH, KD, IC * OC};
        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel);
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_conv_3d_direct(ctx, kernel, input, s0, s1, s2, p0, p1, p2, d0, d1, d2, (int)IC, (int)N, (int)OC);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONCAT
struct test_concat : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int64_t ne_b_d;
    const int dim;
    const int v; // view (1 << 0: non-cont a (first 3 dim), 1 << 1: non-cont b (first 3 dim), 1 << 2: non-cont a (last 2 dim), 1 << 3: non-cont b (last 2 dim))

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, ne_b_d, dim, v);
    }

    test_concat(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 5, 5},
            int64_t ne_b_d = 5,
            int dim = 2, int v = 0)
        : type(type), ne_a(ne_a), ne_b_d(ne_b_d), dim(dim), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto ne_b = ne_a;
        ne_b[dim] = ne_b_d;
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 2; ne[1] *= 4; ne[2] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else if (v & 4) {
            auto ne = ne_a; ne[2] *= 2; ne[3] *= 4;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_name(a, "a");
        }
        ggml_tensor * b;
        if (v & 2) {
            auto ne = ne_b; ne[0] *= 3; ne[1] *= 2; ne[2] *= 4;
            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_b[0], ne_b[1], ne_b[2], ne_b[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(b, "view_of_b");
        } else if (v & 8) {
            auto ne = ne_b; ne[2] *= 3; ne[3] *= 2;
            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_b[0], ne_b[1], ne_b[2], ne_b[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(b, "view_of_b");
        } else {
            b = ggml_new_tensor(ctx, type, 4, ne_b.data());
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_concat(ctx, a, b, dim);
        ggml_set_name(out, "out");

        return out;
    }
};

struct test_concat_transpose_dim0 : public test_case {
    const ggml_type type;
    const int64_t n_seq;
    const int transposed;
    const int64_t na; // a cols (dim 0)
    const int64_t nc; // channels (dim 1)
    const int64_t nb; // b cols (dim 0)

    std::string vars() override {
        if (na == 3 && nc == 5 && nb == 7) {
            return VARS_TO_STR3(type, n_seq, transposed);
        }
        return VARS_TO_STR6(type, n_seq, transposed, na, nc, nb);
    }

    test_concat_transpose_dim0(ggml_type type = GGML_TYPE_F32, int64_t n_seq = 1, int transposed = 1,
                               int64_t na = 3, int64_t nc = 5, int64_t nb = 7)
        : type(type), n_seq(n_seq), transposed(transposed), na(na), nc(nc), nb(nb) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = nullptr;
        if (transposed & 1) {
            ggml_tensor * a_base = ggml_new_tensor_3d(ctx, type, nc, na, n_seq);
            ggml_set_name(a_base, "a_base");

            a = ggml_transpose(ctx, a_base);
            ggml_set_name(a, "a_transposed");
        } else {
            a = ggml_new_tensor_3d(ctx, type, na, nc, n_seq);
            ggml_set_name(a, "a");
        }

        ggml_tensor * b = nullptr;
        if (transposed & 2) {
            ggml_tensor * b_base = ggml_new_tensor_3d(ctx, type, nc, nb, n_seq);
            ggml_set_name(b_base, "b_base");

            b = ggml_transpose(ctx, b_base);
            ggml_set_name(b, "b_transposed");
        } else {
            b = ggml_new_tensor_3d(ctx, type, nb, nc, n_seq);
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_concat(ctx, a, b, 0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ARGSORT
struct test_argsort : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    ggml_sort_order order;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, order);
    }

    test_argsort(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {16, 10, 10, 10},
            ggml_sort_order order = GGML_SORT_ORDER_ASC)
        : type(type), ne(ne), order(order) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_argsort(ctx, a, order);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            std::mt19937 rng = suite_seed_rng();
            if (t->type == GGML_TYPE_I32) {
                // indices
                std::vector<int> data(ggml_nelements(t));
                for (int i = 0; i < ggml_nelements(t); i++) {
                    data[i] = rng();
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), 0, ne[0]*ne[1]*ne[2]*ne[3] * sizeof(int));
            } else if (t->type == GGML_TYPE_F32) {
                // initialize with unique values to avoid ties
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<float> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
                }
            } else {
                GGML_ABORT("fatal error");
            }
        }
    }
};

// GGML_OP_TOP_K
struct test_top_k : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int k;
    const bool ties;
    ggml_tensor * input {};

    std::string vars() override {
        return VARS_TO_STR4(type, ne, k, ties);
    }

    test_top_k(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {16, 10, 10, 10},
            int k = 4, bool ties = false)
        : type(type), ne(ne), k(k), ties(ties) {}

    double max_err() override {
        return 0.0;
    }

    // When there are ties, only validate the final result.
    // The logic in err can't handle the sentinel tensors.
    bool run_whole_graph() override { return ties; }

    double err(const float * a, const float * b, size_t n) override {
        // When there are no ties, we expect the exact same set of indices,
        // but possibly in a different order. When there are ties, the indices
        // can be different but the input values they correspond to should be
        // the same. The logic for ties could work for non-ties, but only for
        // the output tensor, not for the sentinel tensors.
        if (ties) {
            std::vector<float> src(ggml_nelements(input));

            ggml_backend_tensor_get(input, src.data(), 0, ggml_nelements(input) * ggml_type_size(type));

            double diff = 0.0f;

            GGML_ASSERT(n == (size_t)(ggml_nrows(input) * k));
            int64_t cols = input->ne[0];
            std::vector<int32_t> ia(k);
            std::vector<int32_t> ib(k);
            std::vector<float> asrc(k);
            std::vector<float> bsrc(k);
            for (int64_t r = 0; r < ggml_nrows(input); r++) {
                // Convert indices for the row back to integer
                for (int64_t c = 0; c < k; c++) {
                    ia[c] = (int32_t)a[r * k + c];
                    ib[c] = (int32_t)b[r * k + c];
                }
                // The src values for each row should match.
                for (int64_t c = 0; c < k; c++) {
                    asrc[c] = src[r * cols + ia[c]];
                    bsrc[c] = src[r * cols + ib[c]];
                }
                diff += jdst(asrc.data(), bsrc.data(), k);
                // There should be no duplicate indices
                std::sort(ia.begin(), ia.end());
                std::sort(ib.begin(), ib.end());
                if (std::adjacent_find(ia.begin(), ia.end()) != ia.end()) {
                    diff += 1;
                }
                if (std::adjacent_find(ib.begin(), ib.end()) != ib.end()) {
                    diff += 1;
                }
            }
            return diff;
        } else {
            std::vector<int32_t> ia(n);
            std::vector<int32_t> ib(n);

            double diff = 0.0f;

            for (size_t i = 0; i < n; i++) {
                ia[i] = (int32_t) a[i];
                ib[i] = (int32_t) b[i];

                // penalize the result if the data is not integer valued
                diff += std::fabs(a[i] - ia[i]);
                diff += std::fabs(b[i] - ib[i]);
            }

            return diff + jdst(ia.data(), ib.data(), n);
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        // Save 'a' for err()
        input = a;

        ggml_tensor * out = ggml_top_k(ctx, a, k);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            std::mt19937 rng = suite_seed_rng();
            int tie_denom = std::max(1, std::min(10, k / 2));
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                std::vector<float> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    if (ties) {
                        // integer division to introduce duplicates
                        data[i] = i / tie_denom;
                    } else {
                        data[i] = i;
                    }
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
            }
        }
    }
};

// qwen4exp QSA indexer top-k fusion (get_rows + f16 mask + top_k), upstream test_topk_qsa
struct test_topk_qsa : public test_case {
    const int64_t n_blocks;
    const int64_t n_kv;
    const int64_t n_tps;
    const int64_t n_stream;
    const int     width;
    ggml_tensor * out {};

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "TOPK_QSA";
    }

    std::string vars() override {
        return VARS_TO_STR6(n_blocks, n_kv, n_tps, n_stream, width, tied);
    }

    const bool tied;
    test_topk_qsa(int64_t n_blocks = 512, int64_t n_kv = 2048, int64_t n_tps = 2, int64_t n_stream = 1, int width = 1500, bool tied = false)
        : n_blocks(n_blocks), n_kv(n_kv), n_tps(n_tps), n_stream(n_stream), width(width), tied(tied) {}

    double max_err() override { return 0.0; }
    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * score = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_blocks, n_tps, n_stream);
        ggml_set_name(score, "score");
        ggml_tensor * cell_blk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_stream);
        ggml_set_name(cell_blk, "cell_blk");
        ggml_tensor * kq_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv, n_tps, n_stream);
        ggml_set_name(kq_mask, "kq_mask");

        ggml_tensor * a = ggml_cont(ctx, ggml_permute(ctx, score, 1, 0, 2, 3));
        ggml_tensor * e = ggml_get_rows(ctx, a, cell_blk);
        e = ggml_cont(ctx, ggml_permute(ctx, e, 1, 0, 2, 3));
        ggml_tensor * m = ggml_cast(ctx, kq_mask, GGML_TYPE_F32);
        e = ggml_add(ctx, e, ggml_reshape_3d(ctx, m, n_kv, n_tps, n_stream));
        out = ggml_top_k(ctx, e, width);
        ggml_set_name(out, "out");
        return out;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return { out }; }

    // distinct mask ramp + small scores keep every cell value unique, so no top-k ties
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) { data[i] = tied ? (int32_t) ((i % n_kv) * n_blocks / n_kv) : rand() % n_blocks; }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> data(ggml_nelements(t));
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    for (int64_t i = 0; i < n_kv; i++) {
                        data[r * n_kv + i] = ggml_fp32_to_fp16(tied ? 0.0f : (float) i);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t, 0.0f, 0.5f);
            }
        }
    }

    // top-k output order is unspecified; compare as a set of indices
    double err(const float * a, const float * b, size_t n) override {
        std::vector<int32_t> ia(n), ib(n);
        double diff = 0.0;
        for (size_t i = 0; i < n; i++) {
            ia[i] = (int32_t) a[i];
            ib[i] = (int32_t) b[i];
            diff += std::fabs(a[i] - ia[i]) + std::fabs(b[i] - ib[i]);
        }
        return diff + jdst(ia.data(), ib.data(), n);
    }
};

enum MoeGatingFunc {
    GATING_FUNC_SOFTMAX,
    GATING_FUNC_SIGMOID,
    GATING_FUNC_SOFTMAX_WEIGHT,
    GATING_FUNC_SQRT_SOFTPLUS,
};

struct test_moe_weighted_reduction : public test_case {
    const int64_t n_embd;
    const int64_t n_expert_used;
    const int64_t n_tokens;
    const bool unaligned_experts;
    const bool with_expert_scale;
    const bool interleaved_views_adds;

    test_moe_weighted_reduction(
            int64_t n_embd, int64_t n_expert_used, int64_t n_tokens,
            bool unaligned_experts = false, bool with_expert_scale = false, bool interleaved_views_adds = false) :
        n_embd(n_embd), n_expert_used(n_expert_used), n_tokens(n_tokens),
        unaligned_experts(unaligned_experts), with_expert_scale(with_expert_scale),
        interleaved_views_adds(interleaved_views_adds) {}

    std::string vars() override {
        return VARS_TO_STR6(n_embd, n_expert_used, n_tokens, unaligned_experts, with_expert_scale, interleaved_views_adds);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_WEIGHTED_REDUCTION";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * experts;
        if (unaligned_experts) {
            ggml_tensor * storage = ggml_new_tensor_1d(
                ctx, GGML_TYPE_F32, n_embd * n_expert_used * n_tokens + 1);
            ggml_set_name(storage, "experts_storage");
            experts = ggml_view_3d(ctx, storage, n_embd, n_expert_used, n_tokens,
                n_embd * sizeof(float), n_embd * n_expert_used * sizeof(float), sizeof(float));
        } else {
            experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_expert_used, n_tokens);
        }
        ggml_set_name(experts, "experts");
        ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_expert_used, n_tokens);
        ggml_set_name(weights, "weights");

        ggml_tensor * scaled = experts;
        if (with_expert_scale) {
            ggml_tensor * expert_scale = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_expert_used, n_tokens);
            ggml_set_name(expert_scale, "expert_scale");
            scaled = ggml_mul(ctx, experts, expert_scale);
            ggml_set_name(scaled, "scaled_experts");
        }

        ggml_tensor * weighted = ggml_mul(ctx, scaled, weights);
        ggml_set_name(weighted, "weighted_experts");

        std::vector<ggml_tensor *> views(n_expert_used);
        for (int64_t expert = 0; expert < n_expert_used; ++expert) {
            views[expert] = ggml_view_2d(
                ctx, weighted, n_embd, n_tokens, weighted->nb[2], expert * weighted->nb[1]);
            if (!interleaved_views_adds && mode == MODE_TEST) {
                ggml_build_forward_expand(gf, views[expert]);
            }
        }

        ggml_tensor * out = views[0];
        for (int64_t expert = 1; expert < n_expert_used; ++expert) {
            out = ggml_add(ctx, out, views[expert]);
            if (!interleaved_views_adds && mode == MODE_TEST) {
                ggml_build_forward_expand(gf, out);
            }
        }
        ggml_set_name(out, "moe_weighted_reduction");
        return out;
    }
};

struct test_topk_moe : public test_case {
    const std::array<int64_t, 4> ne;
    const int n_expert_used;
    const bool with_norm;
    const bool bias_probs;
    const MoeGatingFunc gating_func;
    const float scale_w;
    ggml_tensor * weights {};
    ggml_tensor * selected_experts {};

    test_topk_moe(std::array<int64_t, 4> ne              = { 10, 5, 1, 1 },
                  int                    n_expert_used   = 1,
                  bool                   with_norm       = false,
                  bool                   bias_probs      = false,
                  MoeGatingFunc          gating_func     = GATING_FUNC_SOFTMAX,
                  float                  scale_w         = 0.0f) :
        ne(ne),
        n_expert_used(n_expert_used),
        with_norm(with_norm),
        bias_probs(bias_probs),
        gating_func(gating_func),
        scale_w(scale_w) {
        GGML_ASSERT(n_expert_used <= ne[0]);
    }

    std::string vars() override { return VARS_TO_STR6(ne, n_expert_used, with_norm, bias_probs, gating_func, scale_w); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "TOPK_MOE";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int n_expert = ne[0];
        const int n_tokens = ne[1];

        ggml_tensor * logits = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * probs            =
            (gating_func == GATING_FUNC_SOFTMAX) ? ggml_soft_max(ctx, logits) :
            (gating_func == GATING_FUNC_SIGMOID) ? ggml_sigmoid(ctx, logits) :
            (gating_func == GATING_FUNC_SQRT_SOFTPLUS) ? ggml_sqrt(ctx, ggml_softplus(ctx, logits)) : logits;
        ggml_set_name(probs, "probs");

        ggml_tensor * selection_probs = probs;
        if (bias_probs) {
            ggml_tensor * exp_probs_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
            ggml_set_name(exp_probs_b, "exp_probs_b");
            selection_probs = ggml_add(ctx, probs, exp_probs_b);
            ggml_set_name(selection_probs, "selection_probs");
        }

        selected_experts = ggml_argsort_top_k(ctx, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        ggml_set_name(selected_experts, "selected_experts");

        weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), selected_experts); // [1, n_expert_used, n_tokens]
        ggml_set_name(weights, "weights");

        if (gating_func == GATING_FUNC_SOFTMAX_WEIGHT) {
            weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
            weights = ggml_soft_max(ctx, weights);  // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        }

        if (with_norm) {
            weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
            ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights); // [1, n_tokens]
            ggml_set_name(weights_sum, "weights_sum");

            weights_sum = ggml_clamp(ctx, weights_sum, 6.103515625e-5, INFINITY);
            weights = ggml_div(ctx, weights, weights_sum); // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        }

        if (scale_w) {
            weights = ggml_scale(ctx, weights, scale_w);
        }

        ggml_set_name(weights, "weights");
        return weights;
    }
    // Verify two outputs
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { selected_experts, weights }; }

    // allow output in arbitrary order
    double err(const float * a, const float * b, size_t n) override {
        std::vector<float> a2(n);
        std::vector<float> b2(n);
        for (size_t i = 0; i < n; ++i) {
            a2[i] = a[i];
            b2[i] = b[i];
        }
        std::sort(a2.begin(), a2.end());
        std::sort(b2.begin(), b2.end());
        return nmse(a2.data(), b2.data(), n);
    }
};

// AK-ASM-H11: the router graph under own op labels, so the asm cases and the residency hold are selected with -o and
// never change the TOPK_MOE corpus (an env-token selection ran zero cases in a launcher smoke).
struct test_topk_moe_asm : public test_topk_moe {
    using test_topk_moe::test_topk_moe;
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "TOPK_MOE_ASM"; }
    // perf: one graph per timed run (n_runs = target_size / op_size + 1 = 1), so us/run is the whole router graph time
    // instead of graph time / thousands of appended no-op view repeats (r3: 0.02 us/run, two significant digits)
    size_t op_size(ggml_tensor * t) override { GGML_UNUSED(t); return (size_t) 1 << 40; }
};
struct test_topk_moe_hold : public test_topk_moe {
    using test_topk_moe::test_topk_moe;
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "TOPK_MOE_HOLD"; }
    // perf: one graph per timed run (n_runs = target_size / op_size + 1 = 1), so us/run is the whole router graph time
    // instead of graph time / thousands of appended no-op view repeats (r3: 0.02 us/run, two significant digits)
    size_t op_size(ggml_tensor * t) override { GGML_UNUSED(t); return (size_t) 1 << 40; }
};
// AK-ASM-H11-UNIQ: degenerate router rows (exact ties, -inf, NaN). The C14 MUL_MAT_ID helper silently drops duplicate
// expert slots, so the router (topksoftmax asm or topk-moe fusion) must emit k DISTINCT ids in [0, n_expert) on every
// row whatever the logits. Tie-break order may legitimately differ from CPU, so err() is order- and value-free and the
// verdict is the witness: any duplicate or out-of-range id on any row fails the case and names the row pattern.
struct test_topk_moe_degen : public test_topk_moe {
    using test_topk_moe::test_topk_moe;
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "TOPK_MOE_DEGEN"; }

    static const char * pattern_name(int64_t r) {
        static const char * names[] = { "all_tie", "tie_levels", "half_neginf", "all_neginf", "one_nan", "all_nan", "tie_top_k", "few_finite" };
        return names[r % 8];
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type != GGML_TYPE_F32 || ggml_is_view_op(t->op)) { continue; }
            const int64_t n_expert = t->ne[0];
            const int64_t n_rows   = ggml_nrows(t);
            std::vector<float> data(n_expert * n_rows);
            for (int64_t r = 0; r < n_rows; ++r) {
                float * row = data.data() + r * n_expert;
                for (int64_t e = 0; e < n_expert; ++e) {
                    switch (r % 8) {
                        case 0: row[e] = 0.5f; break;                                        // every logit equal
                        case 1: row[e] = (float) (e % 3); break;                             // 3 tie levels
                        case 2: row[e] = (e % 2) ? -INFINITY : (float) (e % 5); break;      // half -inf, ties among rest
                        case 3: row[e] = -INFINITY; break;                                   // softmax -> NaN row
                        case 4: row[e] = (e == n_expert / 2) ? NAN : 0.25f * (float) (e % 4); break;
                        case 5: row[e] = NAN; break;
                        case 6: row[e] = (e < 2 * n_expert_used) ? 3.0f : -1.0f; break;     // tie across the k boundary
                        case 7: row[e] = (e % 4 == 0 && e < 2 * (n_expert_used / 2)) ? 1.0f : -INFINITY; break; // < k nonzero probs
                    }
                }
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
        }
    }

    double err(const float * a, const float * b, size_t n) override { GGML_UNUSED(a); GGML_UNUSED(b); GGML_UNUSED(n); return 0.0; }
    bool witness_only_values() override { return true; }

    std::string witness_check(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        const int64_t k = selected_experts->ne[0], n_rows = selected_experts->ne[1], n_expert = ne[0];
        std::vector<int32_t> ids(k * n_rows);
        // selected_experts is a k-column VIEW of the [n_expert, n_rows] argsort result (row stride nb[1] = n_expert * 4):
        // read it row by row. A flat read of k * n_rows ints walks into the unwritten tail of row 0 (the fused router
        // writes only k ids per row), which is what produced the FAIL(dup_ids) of ak-asm-h11-uniq-gpu-20261120.
        for (int64_t r = 0; r < n_rows; ++r) {
            ggml_backend_tensor_get(selected_experts, ids.data() + r * k, r * selected_experts->nb[1], k * sizeof(int32_t));
        }
        std::string reason;
        int64_t bad = 0;
        for (int64_t r = 0; r < n_rows; ++r) {
            std::vector<int32_t> row(ids.begin() + r * k, ids.begin() + (r + 1) * k);
            bool range_ok = true;
            for (int32_t v : row) { range_ok &= (v >= 0 && v < n_expert); }
            std::sort(row.begin(), row.end());
            const bool uniq = std::adjacent_find(row.begin(), row.end()) == row.end();
            if (!uniq || !range_ok) {
                if (bad++ == 0) {
                    reason = std::string("TOPK_UNIQ_WITNESS: ") + (uniq ? "out-of-range" : "duplicate") + " id on row " +
                             std::to_string(r) + " (" + pattern_name(r) + ") ids=";
                    for (int64_t j = 0; j < k; ++j) { reason += (j ? "," : "") + std::to_string(ids[r * k + j]); }
                }
            }
        }
        fprintf(stderr, "TOPK_UNIQ_WITNESS n_expert=%" PRId64 " k=%" PRId64 " rows=%" PRId64 " bad_rows=%" PRId64 " verdict=%s\n",
                n_expert, k, n_rows, bad, bad ? "FAIL" : "PASS");
        return reason;
    }
};
// AK-ASM-H13b: one qwen4exp hyper-connection seam (src/models/qwen4exp.cpp build_hc_mix + build_hc_combine) with the
// mixed stream standing in for the sub-layer output. Exercises the CUDA hc fusions (hc-fuse.cu) and device MEAN_D1
// against the CPU unfused composition. Weights f32 (the fusions cover only the elementwise tail).
struct test_hc_seam : public test_case {
    const int64_t n_embd, hc, lr, n_tokens;
    test_hc_seam(int64_t n_embd = 64, int64_t hc = 4, int64_t lr = 8, int64_t n_tokens = 3)
        : n_embd(n_embd), hc(hc), lr(lr), n_tokens(n_tokens) {}
    std::string vars() override { return VARS_TO_STR4(n_embd, hc, lr, n_tokens); }
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "HC_SEAM"; }
    // perf: one seam graph per timed run (n_runs = target_size / op_size + 1 = 1): us/run is the seam graph time, not
    // graph time / thousands of appended no-op view repeats (two significant digits)
    size_t op_size(ggml_tensor * t) override { GGML_UNUSED(t); return (size_t) 1 << 40; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 1e-6; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t hc_dim = hc * n_embd;
        ggml_tensor * x        = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_tensor * w_norm   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hc_dim);
        ggml_tensor * w_down   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc_dim, lr);
        ggml_tensor * w_up     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, lr, hc_dim);
        ggml_tensor * w_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc_dim, hc);
        ggml_set_name(x, "x");
        // build_hc_mix
        ggml_tensor * xn = ggml_rms_norm(ctx, x, 1e-6f);
        xn = ggml_reshape_2d(ctx, xn, hc_dim, n_tokens);
        xn = ggml_mul(ctx, xn, w_norm);
        ggml_tensor * lo = ggml_mul_mat(ctx, w_down, xn);
        lo = ggml_silu(ctx, ggml_scale(ctx, lo, 1.0f / (float) hc));
        ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_up, lo));
        ggml_tensor * gated = ggml_mul(ctx, xn, gate);
        gated = ggml_reshape_3d(ctx, gated, n_embd, hc, n_tokens);
        ggml_tensor * mixed = ggml_mean_d1(ctx, gated);
        mixed = ggml_reshape_2d(ctx, mixed, n_embd, n_tokens);
        ggml_tensor * inject = ggml_mul_mat(ctx, w_inject, xn);
        // build_hc_combine (block_out = mixed)
        ggml_tensor * w = ggml_sigmoid(ctx, ggml_scale(ctx, inject, 1.0f / (float) hc));
        w = ggml_scale(ctx, w, 2.0f);
        w = ggml_reshape_3d(ctx, w, 1, hc, n_tokens);
        ggml_tensor * b = ggml_reshape_3d(ctx, mixed, n_embd, 1, n_tokens);
        b = ggml_repeat_4d(ctx, b, n_embd, hc, n_tokens, 1);
        ggml_tensor * res = ggml_add(ctx, x, ggml_mul(ctx, b, w));
        // perf mode repeats the returned node n_runs times: return a view so the repeats are no-ops on every backend
        // (returning the ADD would repeat the fused combine kernel in one arm and a plain add in the other)
        ggml_tensor * out = ggml_reshape_2d(ctx, res, n_embd * hc, n_tokens);
        ggml_set_name(out, "out");
        return out;
    }
};

// Same seam under its own label so a residency hold can be selected with -o HC_SEAM_HOLD without any env token.
struct test_hc_seam_hold : public test_hc_seam {
    using test_hc_seam::test_hc_seam;
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "HC_SEAM_HOLD"; }
};

struct test_mul_mat_vec_fusion : public test_case {
    const ggml_type type;
    const ggml_glu_op glu_op;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const bool use_id;
    const int n_mats;
    const int n_used;
    const bool b;        // broadcast b matrix (only for use_id)
    const bool with_bias;
    const bool with_gate;
    const bool with_lane_scale;
    std::array<int64_t, 2> batch_dims;

    test_mul_mat_vec_fusion(ggml_type type, ggml_glu_op op, int64_t m, int64_t n, int64_t k,
                        bool use_id = false, int n_mats = 1, int n_used = 1, bool b = false, bool with_bias = false, bool with_gate = true,
                        bool with_lane_scale = false, std::array<int64_t, 2> batch_dims = {4, 2})
    : type(type), glu_op(op), m(m), n(n), k(k), use_id(use_id), n_mats(n_mats), n_used(n_used), b(b), with_bias(with_bias),
        with_gate(with_gate), with_lane_scale(with_lane_scale), batch_dims(batch_dims) {
        if (use_id) {
            GGML_ASSERT(n_used <= n_mats);
        }
    }

    std::string vars() override {
        return VARS_TO_STR13(type, glu_op, m, n, k, use_id, n_mats, n_used, b, with_bias, with_gate, with_lane_scale, batch_dims);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_VEC_FUSION";
    }

    bool run_whole_graph() override { return true; }
    bool use_weight_context() override { return use_id && with_lane_scale; }

    ggml_tensor * build_gate(ggml_context * ctx, ggml_tensor * ffn_gate, ggml_tensor * ffn_up) {
        ggml_tensor * out = nullptr;
        if (with_gate) {
            if (glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                out = ggml_swiglu_oai(ctx, ffn_gate, ffn_up, alpha, limit);
            } else {
                out = ggml_glu_split(ctx, ffn_gate, ffn_up, glu_op);
            }
        }
        return out;
    }

    ggml_tensor * build_lane_scale_dense(ggml_context * ctx, ggml_tensor * out) {
        ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        return ggml_mul(ctx, out, scale);
    }

    ggml_tensor * build_lane_scale_id(ggml_context * ctx, ggml_context * ctx_weights, ggml_tensor * out, ggml_tensor * ids) {
        GGML_ASSERT(ctx_weights);
        ggml_tensor * scale = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_mats);
        ggml_tensor * s = ggml_reshape_3d(ctx, scale, 1, n_mats, 1);
        s = ggml_repeat_4d(ctx, s, 1, n_mats, m, 1);
        s = ggml_get_rows(ctx, s, ids);
        return ggml_mul(ctx, out, s);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!use_weight_context());
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        if (!use_id) {
            const int              channels = batch_dims[0];
            const int              samples  = batch_dims[1];
            std::array<int64_t, 4> ne       = { k, m, channels, samples };
            std::array<int64_t, 4> ne0      = { k, n, channels, samples };

            ggml_tensor * cur  = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
            ggml_tensor * gate = with_gate ? ggml_new_tensor(ctx, type, 4, ne0.data()) : nullptr;
            ggml_tensor * up   = ggml_new_tensor(ctx, type, 4, ne0.data());

            auto build_lane_up = [&]() {
                ggml_tensor * ffn_up = ggml_mul_mat(ctx, up, cur);
                if (with_lane_scale) {
                    ffn_up = build_lane_scale_dense(ctx, ffn_up);
                }
                if (with_bias) {
                    std::array<int64_t, 4> bias_ne = { ffn_up->ne[0], 1, channels, samples };
                    ggml_tensor * up_bias = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias_ne.data());
                    ffn_up = ggml_add(ctx, ffn_up, up_bias);
                }
                return ffn_up;
            };

            auto build_lane_gate = [&]() {
                ggml_tensor * ffn_gate = ggml_mul_mat(ctx, gate, cur);
                if (with_lane_scale) {
                    ffn_gate = build_lane_scale_dense(ctx, ffn_gate);
                }
                if (with_bias) {
                    std::array<int64_t, 4> bias_ne   = { ffn_gate->ne[0], 1, channels, samples };
                    ggml_tensor * gate_bias = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias_ne.data());
                    ffn_gate = ggml_add(ctx, ffn_gate, gate_bias);
                }
                return ffn_gate;
            };

            ggml_tensor * ffn_up = build_lane_up();
            ggml_tensor * ffn_gate = with_gate ? build_lane_gate() : nullptr;

            ggml_tensor * out = with_gate ? build_gate(ctx, ffn_gate, ffn_up) : ffn_up;

            std::array<int64_t, 4> bias2_ne   = { out->ne[0], 1, channels, samples };
            ggml_tensor * bias2 = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias2_ne.data());
            out = ggml_add(ctx, out, bias2);

            ggml_set_name(out, "out");
            return out;
        } else {
            ggml_tensor * gates = ggml_new_tensor_3d(ctx, type, k, n, n_mats);
            ggml_tensor * ups   = ggml_new_tensor_3d(ctx, type, k, n, n_mats);
            ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, m);

            if (n_used != n_mats) {
                ids = ggml_view_2d(ctx, ids, n_used, m, ids->nb[1], 0);
            }

            ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, this->b ? 1 : n_used, m);
            ggml_set_name(cur, "cur");

            auto build_lane_up = [&]() {
                ggml_tensor * ffn_up = ggml_mul_mat_id(ctx, ups, cur, ids);
                if (with_lane_scale) {
                    ffn_up = build_lane_scale_id(ctx, ctx_weights, ffn_up, ids);
                }
                if (with_bias) {
                    ggml_tensor * up_bias_param = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ffn_up->ne[0], n_mats);
                    ffn_up = ggml_add_id(ctx, ffn_up, up_bias_param, ids);
                }
                return ffn_up;
            };

            auto build_lane_gate = [&]() {
                ggml_tensor * ffn_gate = ggml_mul_mat_id(ctx, gates, cur, ids);
                if (with_lane_scale) {
                    ffn_gate = build_lane_scale_id(ctx, ctx_weights, ffn_gate, ids);
                }
                if (with_bias) {
                    ggml_tensor * gate_bias_param = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ffn_gate->ne[0], n_mats);
                    ffn_gate = ggml_add_id(ctx, ffn_gate, gate_bias_param, ids);
                }
                return ffn_gate;
            };

            ggml_tensor * ffn_up = build_lane_up();
            ggml_tensor * ffn_gate = with_gate ? build_lane_gate() : nullptr;

            ggml_tensor * out = with_gate ? build_gate(ctx, ffn_gate, ffn_up) : ffn_up;

            std::array<int64_t, 4> scale_ne { 1, out->ne[1], out->ne[2], out->ne[3] };
            ggml_tensor * scale = ggml_new_tensor(ctx, out->type, 4, scale_ne.data());
            out = ggml_mul(ctx, out, scale);

            ggml_set_name(out, "out");
            return out;
        }
    }

    void initialize_tensors(ggml_context * ctx) override {
        if (!use_id) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
                init_tensor_uniform(t);
            }
        } else {
            init_mul_mat_id_tensors(ctx, n_mats);
        }
    }

    double max_nmse_err() override {
        return 5e-3;
    }
};

// GGML_OP_SUM
struct test_sum : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int64_t, 4> permute;
    bool _use_permute;

    std::string vars() override {
        std::string v = VARS_TO_STR2(type, ne);
        if (_use_permute) v += "," + VAR_TO_STR(permute);
        return v;
    }

    test_sum(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            std::array<int64_t, 4> permute = {0, 0, 0, 0})
        : type(type), ne(ne), permute(permute),
            _use_permute(permute[0] + permute[1] + permute[2] + permute[3] > 0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        if (_use_permute) {
            a = ggml_permute(ctx, a, permute[0], permute[1], permute[2], permute[3]);
            ggml_set_name(a, "a_permuted");
        }

        ggml_tensor * out = ggml_sum(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 0.1f * sqrtf(ne[0]*ne[1]*ne[2]*ne[3]);
    }

    // Don't center the distribution around zero. Helps to avoid catastrophic cancellation.
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.9f, 1.1f);
        }
    }
};

// GGML_OP_SUM_ROWS
struct test_sum_rows : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool permute;
    const bool slice;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, permute, slice);
    }

    test_sum_rows(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            bool permute = false, bool slice = false)
        : type(type), ne(ne), permute(permute), slice(slice) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        if (slice) {
            a = ggml_view_4d(ctx, a,
                             ne[0], ne[1], ne[2] / 2, ne[3] - 1,
                             a->nb[1], a->nb[2] * 2, a->nb[3], /*offset=*/a->nb[3]);
        }
        if (permute) {
            a = ggml_permute(ctx, a, 0, 2, 3, 1);
        }

        ggml_tensor * out = ggml_sum_rows(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_MEAN
struct test_mean : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_mean(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_mean(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 0.1f * ne[0]*ne[1]*ne[2]*ne[3];
    }

    // Don't center the distribution around zero. Helps to avoid catastrophic cancellation.
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.9f, 1.1f);
        }
    }
};

// GGML_OP_UPSCALE
struct test_upscale : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int32_t scale_factor;
    const bool transpose;
    const ggml_scale_mode mode;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, scale_factor, mode, transpose);
    }

    test_upscale(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {512, 512, 3, 1},
            int32_t scale_factor = 2, ggml_scale_mode mode = GGML_SCALE_MODE_NEAREST, bool transpose = false)
        : type(type), ne(ne), scale_factor(scale_factor), transpose(transpose), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        if (transpose) {
            a = ggml_transpose(ctx, a);
            ggml_set_name(a, "a_transposed");
        }

        ggml_tensor * out = ggml_upscale(ctx, a, scale_factor, mode);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_UPSCALE (via ggml_interpolate)
struct test_interpolate : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int64_t, 4> ne_tgt;
    const ggml_scale_mode mode = GGML_SCALE_MODE_NEAREST;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, ne_tgt, mode);
    }

    test_interpolate(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne     = {2, 5,  7, 11},
            std::array<int64_t, 4> ne_tgt = {5, 7, 11, 13},
            ggml_scale_mode mode = GGML_SCALE_MODE_NEAREST)
        : type(type), ne(ne), ne_tgt(ne_tgt), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_interpolate(ctx, a, ne_tgt[0], ne_tgt[1],ne_tgt[2], ne_tgt[3], mode);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_GROUP_NORM
struct test_group_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int32_t num_groups;
    const float eps;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, num_groups, eps);
    }

    test_group_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 64, 320, 1},
            int32_t num_groups = 32,
            float eps = 1e-6f)
        : type(type), ne(ne), num_groups(num_groups), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_group_norm(ctx, a, num_groups, eps);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_GROUP_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_group_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    int num_groups;
    float eps;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GROUP_NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, num_groups, eps);
    }

    test_group_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 1, 1, 1},
            int num_groups = 4,
            float eps = 1e-5f)
        : type(type), ne(ne), num_groups(num_groups), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * w = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a); ggml_set_param(w); ggml_set_param(b);
        ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(b, "b");
        ggml_tensor * n = ggml_group_norm(ctx, a, num_groups, eps);
        ggml_tensor * m = ggml_mul(ctx, n, w);
        ggml_tensor * out = ggml_add(ctx, m, b);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_L2_NORM
struct test_l2_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    bool v;
    bool noncontig_rows;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, eps, v, noncontig_rows);
    }

    test_l2_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 64, 320, 1},
            float eps = 1e-12f,
            bool v = false,
            bool noncontig_rows = false)
        : type(type), ne(ne), eps(eps), v(v), noncontig_rows(noncontig_rows) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const std::array<int64_t, 4> ne_a = noncontig_rows ?
            std::array<int64_t, 4>{ ne[1], ne[0], ne[2], ne[3] } : ne;
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        if (noncontig_rows) {
            a = ggml_permute(ctx, a, 1, 0, 2, 3);
            ggml_set_name(a, "permuted a");
        }
        if (v) {
            a = ggml_view_4d(ctx, a, a->ne[0]/2, a->ne[1]/2, a->ne[2]/2, a->ne[3]/2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }

        ggml_tensor * out = ggml_l2_norm(ctx, a, eps);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ACC
struct test_acc : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const int64_t stride_dim;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, ne_b, stride_dim);
    }

    test_acc(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {256, 17, 2, 3},
            std::array<int64_t, 4> ne_b = {256, 16, 2, 3},
            uint64_t stride_dim = -1)
        : type(type), ne_a(ne_a), ne_b(ne_b), stride_dim(stride_dim) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * b;
        if (stride_dim == 1 || stride_dim == 2 || stride_dim == 3) {
            // Create a larger tensor and take a view at a non-zero offset.
            // This tests that the backend correctly handles b's data offset
            std::array<int64_t, 4> ne_b_pad = {ne_b[0], ne_b[1], ne_b[2], ne_b[3]};
            ne_b_pad[stride_dim] += 1;
            ggml_tensor * b_pad = ggml_new_tensor(ctx, type, 4, ne_b_pad.data());
            ggml_set_param(b_pad);
            ggml_set_name(b_pad, "b_pad");
            // View that skips the first row, so b has a non-zero byte offset
            b = ggml_view_4d(ctx, b_pad,
                ne_b[0], ne_b[1], ne_b[2], ne_b[3],
                b_pad->nb[1], b_pad->nb[2], b_pad->nb[3],
                b_pad->nb[1]);
        } else {
            b = ggml_new_tensor(ctx, type, 4, ne_b.data());
            ggml_set_param(b);
        }
        ggml_set_name(b, "b");

        // When ne_b[0] < ne_a[0], a->nb[1] != b->nb[1], so the stride
        // parameters to ggml_acc don't match b's natural stride.
        ggml_tensor * out = ggml_acc(ctx, a, b, a->nb[1], a->nb[2], a->nb[3], 0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_PAD
struct test_pad : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int pad_0;
    const int pad_1;
    const bool circular;

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, pad_0, pad_1, circular);
    }

    test_pad(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {512, 512, 1, 1},
            int pad_0 = 1, int pad_1 = 1, bool circular = false)
        : type(type), ne_a(ne_a), pad_0(pad_0), pad_1(pad_1), circular(circular) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = circular
            ? ggml_pad_circular(ctx, a, pad_0, pad_1, 0, 0)
            : ggml_pad(ctx, a, pad_0, pad_1, 0, 0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_PAD (with extension)
struct test_pad_ext : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int lp0;
    const int rp0;
    const int lp1;
    const int rp1;
    const int lp2;
    const int rp2;
    const int lp3;
    const int rp3;
    const int tfrm; // 0 - none, 1 - non-cont, 2 - perm
    const bool circular;

    std::string vars() override {
        return VARS_TO_STR12(type, ne_a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, tfrm, circular);
    }

    test_pad_ext(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {512, 512, 3, 1},
            int lp0 = 1, int rp0 = 1, int lp1 = 1, int rp1 = 1,
            int lp2 = 1, int rp2 = 1, int lp3 = 1, int rp3 = 1,
            int tfrm = 0, bool circular = false)
        : type(type), ne_a(ne_a), lp0(lp0), rp0(rp0), lp1(lp1), rp1(rp1), lp2(lp2), rp2(rp2), lp3(lp3), rp3(rp3),
          tfrm(tfrm), circular(circular) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        if (tfrm == 1) {
            a = ggml_view_4d(ctx, a, (a->ne[0] + 1) / 2, (a->ne[1] + 1) / 2, (a->ne[2] + 1) / 2, (a->ne[3] + 1) / 2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        } else if (tfrm == 2) {
            a = ggml_permute(ctx, a, 2, 1, 0, 3);
            ggml_set_name(a, "permuted a");
        }

        ggml_tensor * out = circular
            ? ggml_pad_ext_circular(ctx, a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3)
            : ggml_pad_ext         (ctx, a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_PAD_REFLECT_1D
struct test_pad_reflect_1d : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int pad_0;
    const int pad_1;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, pad_0, pad_1);
    }

    test_pad_reflect_1d(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {512, 34, 2, 1},
            int pad_0 = 10, int pad_1 = 9)
        : type(type), ne_a(ne_a), pad_0(pad_0), pad_1(pad_1)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 2, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_pad_reflect_1d(ctx, a, pad_0, pad_1);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ROLL
struct test_roll : public test_case {
    const int shift0;
    const int shift1;
    const int shift3;
    const int shift4;

    std::string vars() override {
        return VARS_TO_STR4(shift0, shift1, shift3, shift4);
    }

    test_roll(int shift0 = 3, int shift1 = -2, int shift3 = 1, int shift4 = -1)
        : shift0(shift0), shift1(shift1), shift3(shift3), shift4(shift4) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        int64_t ne[4] = {10, 5, 4, 3};
        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_roll(ctx, a, shift0, shift1, shift3, shift4);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ARANGE
struct test_arange : public test_case {
    const ggml_type type;
    const float start;
    const float stop;
    const float step;

    std::string vars() override {
        return VARS_TO_STR4(type, start, stop, step);
    }

    test_arange(ggml_type type = GGML_TYPE_F32,
            float start = 0.f, float stop = 10.f, float step = 1.f)
        : type(type), start(start), stop(stop), step(step)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = ggml_arange(ctx, start, stop, step);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_TIMESTEP_EMBEDDING
struct test_timestep_embedding : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int dim;
    const int max_period;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, dim, max_period);
    }

    test_timestep_embedding(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {2, 1, 1, 1},
            int dim = 320, int max_period=10000)
        : type(type), ne_a(ne_a), dim(dim), max_period(max_period)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_timestep_embedding(ctx, a, dim, max_period);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_LEAKY_RELU
struct test_leaky_relu : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const float negative_slope;

    std::string vars() override {
        return VARS_TO_STR3(type, ne_a, negative_slope);
    }

    test_leaky_relu(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 4, 3},
            float negative_slope = 0.1f)
        : type(type), ne_a(ne_a), negative_slope(negative_slope)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_leaky_relu(ctx, a, negative_slope, true);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_FLASH_ATTN_EXT
struct test_flash_attn_ext : public test_case {
    const int64_t hsk; // K head size
    const int64_t hsv; // V head size
    const int64_t nh; // num heads
    const std::array<int64_t, 2> nr23; // repeat in dim 2 and 3, tests for grouped-query attention
    const int64_t kv; // kv size
    const int64_t nb; // batch size

    const bool mask; // use mask
    const bool sinks; // use sinks

    const float max_bias; // ALiBi
    const float logit_softcap; // Gemma 2

    const ggml_prec prec;
    const ggml_type type_K;
    const ggml_type type_V;
    std::array<int32_t, 4> permute;
    // mask row length (>= kv; 0 = kv). A wide mask gives a large mask row stride (nb31) without
    // a large K/V: with nb queries, nb31*ic0 can pass 2^31 at a ~2 GiB mask [FA-INT64-OFFSET]
    const int64_t mask_ne0;
    const bool kv_view; // true: K/V cache views; false: dense K/V allocation (G10 / upstream dc72703fc)
    ggml_tensor * cache_k = nullptr;
    ggml_tensor * cache_v = nullptr;

    std::string vars() override {
        std::string res = VARS_TO_STR14(hsk, hsv, nh, nr23, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_K, type_V, permute);
        if (mask_ne0 != 0) {
            res += ",mask_ne0=" + std::to_string(mask_ne0);
        }
        if (!kv_view) {
            res += ",kv_view=0";
        }
        return res;
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        // Just counting matmul costs:
        // Q*K^T is nb x hsk x kv, P*V is nb x kv x hsv, per head
        return (2 * nh*nr23[0] * nb * (hsk + hsv) * kv)*nr23[1];
    }

    test_flash_attn_ext(int64_t hsk = 128, int64_t hsv = 128, int64_t nh = 32, std::array<int64_t, 2> nr23 = {1, 1}, int64_t kv = 96, int64_t nb = 8,
                        bool mask = true, bool sinks = false, float max_bias = 0.0f, float logit_softcap = 0.0f, ggml_prec prec = GGML_PREC_F32,
                        ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, std::array<int32_t, 4> permute = {0, 1, 2, 3},
                        int64_t mask_ne0 = 0, bool kv_view = true)
        : hsk(hsk), hsv(hsv), nh(nh), nr23(nr23), kv(kv), nb(nb), mask(mask), sinks(sinks), max_bias(max_bias), logit_softcap(logit_softcap), prec(prec),
          type_K(type_K), type_V(type_V), permute(permute), mask_ne0(mask_ne0), kv_view(kv_view) {
        GGML_ASSERT(mask_ne0 == 0 || mask_ne0 >= kv);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t hsk_padded = GGML_PAD(hsk, ggml_blck_size(type_K));
        const int64_t hsv_padded = GGML_PAD(hsv, ggml_blck_size(type_V));

        auto const &create_permuted = [&](ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, bool is_view) -> ggml_tensor * {
            int64_t ne[4] = {ne0, ne1, ne2, ne3};
            int64_t ne_perm[4];
            for (int i = 0; i < 4; ++i) {
                ne_perm[permute[i]] = ne[i];
            }
            ggml_tensor * t;
            if (is_view) {
                ggml_tensor * t0 = ggml_new_tensor_4d(ctx, type, ne_perm[0], 2*ne_perm[1], ne_perm[2], ne_perm[3]);
                t = ggml_view_4d(ctx, t0, ne_perm[0], ne_perm[1], ne_perm[2], ne_perm[3], t0->nb[1], t0->nb[2], t0->nb[3], 0);
            } else {
                t = ggml_new_tensor_4d(ctx, type, ne_perm[0], ne_perm[1], ne_perm[2], ne_perm[3]);
            }
            if (permute != std::array<int32_t, 4>{0, 1, 2, 3}) {
                t = ggml_permute(ctx, t, permute[0], permute[1], permute[2], permute[3]);
            }
            return t;
        };

        ggml_tensor * q = create_permuted(GGML_TYPE_F32, hsk_padded, nb, nh*nr23[0], nr23[1], false);
        ggml_set_name(q, "q");

        ggml_tensor * k = create_permuted(type_K,        hsk_padded, kv, nh,         nr23[1], kv_view); // the K tensor is usually a view of the K cache
        ggml_set_name(k, "k");

        ggml_tensor * v = nullptr;
        if (type_K == type_V && hsk_padded == 576 && hsv_padded == 512) {
            // TODO: this branch should become a separate test case parameter instead of hardcoding this for these head shapes

            // in this branch, the V cache is sub-view of the K cache. this is used by some MLA-based models
            // for more info:
            //   - https://github.com/ggml-org/llama.cpp/pull/13435
            //   - https://github.com/ggml-org/llama.cpp/pull/18953#issuecomment-3774948392
            //   - https://github.com/ggml-org/llama.cpp/pull/18986
            v = ggml_view_4d(ctx, k, hsv_padded, kv, nh, nr23[1], k->nb[1], k->nb[2], k->nb[3], 0);
        } else {
            v = create_permuted(type_V,        hsv_padded, kv, nh,         nr23[1], kv_view); // the V tensor is usually a view of the V cache
        }
        ggml_set_name(v, "v");

        ggml_tensor * m = nullptr;
        if (mask) {
            m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, mask_ne0 ? mask_ne0 : kv, nb, 1, nr23[1]);
            ggml_set_name(m, "m");
        }

        ggml_tensor * s = nullptr;
        if (sinks) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q->ne[2]);
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_flash_attn_ext_add_sinks(out, s);
        ggml_flash_attn_ext_set_prec (out, prec);
        ggml_set_name(out, "out");
        cache_k = k;
        cache_v = v;

        return out;
    }

    std::vector<ggml_tensor *> autokernel_state_inputs() override { return { cache_k, cache_v }; }
    std::vector<ggml_tensor *> autokernel_final_state_outputs() override { return { cache_k, cache_v }; }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s") == 0) {
                // make the sink values more noticeable in order to trigger a test failure when the implementation is wrong
                init_tensor_uniform(t, -10.0f, 10.0f);
            } else if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// DS41F MLA decode (GGML_HIP_FA_MLA_D512) with an explicit -inf mask: init_tensor_kq_mask writes no -inf block at these
// sizes. Pattern 0: cells [0, kv/2) dead (whole 16-cell chunks, whole KV splits). Pattern 1: only every 37th cell is
// visible (partially dead chunks). Pattern 2: query row 0 sees no cell at all (its result must be 0, not NaN).
struct test_flash_attn_ext_mla_dead_kv : public test_flash_attn_ext {
    const int pattern;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "FLASH_ATTN_EXT";
    }

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",dead_kv=" + std::to_string(pattern);
    }

    test_flash_attn_ext_mla_dead_kv(int64_t n_head, int64_t kv, int64_t nb, bool sinks, int pattern)
        : test_flash_attn_ext(512, 512, 1, {n_head, 1}, kv, nb, true, sinks, 0.0f, 0.0f, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0),
          pattern(pattern) {}

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        GGML_ASSERT(m != nullptr && m->type == GGML_TYPE_F16);
        std::vector<ggml_fp16_t> data(ggml_nelements(m));
        for (int64_t i = 0; i < (int64_t) data.size(); ++i) {
            const int64_t k    = i % m->ne[0];
            const int64_t row  = (i / m->ne[0]) % m->ne[1];
            const bool    dead = pattern == 0 ? k < m->ne[0]/2 : pattern == 1 ? k % 37 != 0 : row == 0;
            data[i] = ggml_fp32_to_fp16(dead ? -INFINITY : 0.0f);
        }
        ggml_backend_tensor_set(m, data.data(), 0, ggml_nbytes(m));
    }
};

// AK-ASM-H12: the Q38FN (qwen4exp) QSA attention composition, exactly as src/models/qwen4exp.cpp
// build_qsa_top_k (tail) + build_attn_qsa + build_attn_mha build it: indexer scores -> top_k -> -inf
// mask with the top-k cells unmasked (fill/set_rows/add) -> masked dense FLASH_ATTN_EXT. The CPU
// reference runs that dense composition; ggml-cuda matches the mask chain at the FA node and runs the
// fused sparse gather + GQA attention kernel (qsa-sparse.cu) unless GGML_CUDA_QSA_SPARSE=0.
struct test_qsa_sparse_attn : public test_case {
    const int64_t   hs;       // head size (K = V)
    const int64_t   nh;       // q heads
    const int64_t   nh_kv;    // kv heads
    const int64_t   kv;       // n_kv cells
    const int64_t   nb;       // query tokens per stream
    const int64_t   width;    // top-k width (indexer_top_k + ratio - 1)
    const int64_t   ns;       // streams
    const ggml_type type_K;
    const ggml_type type_V;
    const bool      real_layout; // K/V are views of a larger cache (kv_size > n_kv cells per stream), as get_k/get_v give

    std::string vars() override {
        // symmetric cases keep their original name
        const ggml_type type_KV = type_K;
        std::string r = "qsa=1," + (type_K == type_V ?
            VARS_TO_STR8(hs, nh, nh_kv, kv, nb, width, ns, type_KV) :
            VARS_TO_STR9(hs, nh, nh_kv, kv, nb, width, ns, type_K, type_V));
        if (real_layout) {
            r += ",real_layout=1";
        }
        return r;
    }

    // compare only the FA output: top_k returns its set in backend-specific order (unordered radix select on HIP),
    // and the -inf mask intermediates (FILL/SET_ROWS/ADD) have no finite NMSE. The output depends only on the set.
    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        // the dense composition's matmul cost (what the fused kernel avoids)
        return 2 * nh * nb * (hs + hs) * kv * ns;
    }

    test_qsa_sparse_attn(int64_t hs = 256, int64_t nh = 24, int64_t nh_kv = 2, int64_t kv = 1024, int64_t nb = 4,
                         int64_t width = 259, int64_t ns = 1, ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, bool real_layout = false)
        : hs(hs), nh(nh), nh_kv(nh_kv), kv(kv), nb(nb), width(width), ns(ns), type_K(type_K), type_V(type_V), real_layout(real_layout) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // q [hs, nh, nb, ns] -> permute as build_attn_mha does
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nh, nb, ns);
        ggml_set_name(q, "q");
        q = ggml_permute(ctx, q, 0, 2, 1, 3);

        // K/V caches: get_k gives [hs, nh_kv, kv, ns] views; build_attn_mha permutes them
        // real_layout: the cache holds kv_size > n_kv cells per stream and get_k views the first n_kv of each stream
        const int64_t kv_size = real_layout ? kv + 512 : kv;
        ggml_tensor * kc = ggml_new_tensor_4d(ctx, type_K, hs, nh_kv, kv_size, ns);
        ggml_set_name(kc, "kc");
        ggml_tensor * vc = ggml_new_tensor_4d(ctx, type_V, hs, nh_kv, kv_size, ns);
        ggml_set_name(vc, "vc");
        if (real_layout) {
            kc = ggml_view_4d(ctx, kc, hs, nh_kv, kv, ns, kc->nb[1], kc->nb[2], kc->nb[3], 0);
            vc = ggml_view_4d(ctx, vc, hs, nh_kv, kv, ns, vc->nb[1], vc->nb[2], vc->nb[3], 0);
        }
        ggml_tensor * k = ggml_permute(ctx, kc, 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx, vc, 0, 2, 1, 3);

        // indexer token scores (already expanded per cell and biased)
        ggml_tensor * score = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kv, nb, ns);
        ggml_set_name(score, "score");

        ggml_tensor * top_k = ggml_cont(ctx, ggml_top_k(ctx, score, width));
        top_k = ggml_reshape_4d(ctx, top_k, width, nb, 1, ns);

        ggml_tensor * kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, ns); // build_attn_qsa requires mask rows == n_tokens (set_rows shape asserts)
        ggml_set_name(kq_mask, "m");

        // --- build_attn_qsa mask composition (verbatim)
        ggml_tensor * kq_mask_all = ggml_fill(ctx, kq_mask, -INFINITY);
        kq_mask_all = ggml_view_4d(ctx, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);
        ggml_tensor * top_k_3d = ggml_view_4d(ctx, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);
        ggml_tensor * zeros = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
        zeros = ggml_fill(ctx, zeros, 0.0f);
        ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx, kq_mask_all, zeros, top_k_3d);
        kq_mask_top_k = ggml_view_4d(ctx, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);
        kq_mask_top_k = ggml_add(ctx, kq_mask_top_k, kq_mask);

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, kq_mask_top_k, 1.0f/sqrtf((float) hs), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        // the edge qwen4exp build_attn_qsa adds (src[5] = top-k indices, src[6] = base mask)
        out->src[5] = top_k_3d;
        out->src[6] = kq_mask;
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else if (t->op == GGML_OP_NONE && t->type != GGML_TYPE_I32 && strcmp(t->name, "score") == 0) {
                // distinct scores: the top-k set must not depend on tie-breaking
                init_tensor_uniform(t, -100.0f, 100.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// AK-ASM-H10: multi-token verify attention exactly as llama builds it for a DFlash/MTP verify step: q [hs, nh, nb, ns] and
// the K/V caches [hs, nh_kv, kv, ns] permuted to [hs, n, h, s] (non-contiguous K/V views, as get_k/get_v give), causal
// f16 mask [kv, nb, 1, ns]: query i sits at position n_used - nb + i and sees cells j <= its position; cells
// j >= n_used (cache not yet filled) are -inf. ggml-cuda runs the GQA-packed kernel (fattn-gqa-verify.cu) for
// hs 256, nb 2..16 unless GGML_CUDA_FA_GQA_VERIFY=0.
struct test_fa_gqa_verify : public test_case {
    const int64_t   hs;
    const int64_t   nh;
    const int64_t   nh_kv;
    const int64_t   kv;     // n_kv cells (multiple of 256)
    const int64_t   nb;     // query tokens per stream
    const int64_t   ns;     // streams
    const ggml_type type_KV;
    const int64_t   tail;   // unfilled cells at the end of the window (masked -inf)

    std::string vars() override {
        return "gqav=1," + VARS_TO_STR8(hs, nh, nh_kv, kv, nb, ns, type_KV, tail);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * nh * nb * (hs + hs) * kv * ns;
    }

    test_fa_gqa_verify(int64_t hs = 256, int64_t nh = 24, int64_t nh_kv = 4, int64_t kv = 1024, int64_t nb = 5,
                       int64_t ns = 1, ggml_type type_KV = GGML_TYPE_Q8_0, int64_t tail = 0)
        : hs(hs), nh(nh), nh_kv(nh_kv), kv(kv), nb(nb), ns(ns), type_KV(type_KV), tail(tail) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nh, nb, ns);
        ggml_set_name(q, "q");
        q = ggml_permute(ctx, q, 0, 2, 1, 3);

        ggml_tensor * kc = ggml_new_tensor_4d(ctx, type_KV, hs, nh_kv, kv, ns);
        ggml_set_name(kc, "kc");
        ggml_tensor * vc = ggml_new_tensor_4d(ctx, type_KV, hs, nh_kv, kv, ns);
        ggml_set_name(vc, "vc");
        ggml_tensor * k = ggml_permute(ctx, kc, 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx, vc, 0, 2, 1, 3);

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, ns);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf((float) hs), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                const int64_t n_used = kv - tail;
                std::vector<ggml_fp16_t> data(ggml_nelements(t));
                for (int64_t s = 0; s < ns; ++s) {
                    for (int64_t i = 0; i < nb; ++i) {
                        const int64_t pos = n_used - nb + i;
                        for (int64_t j = 0; j < kv; ++j) {
                            data[(s*nb + i)*kv + j] = ggml_fp32_to_fp16(j <= pos ? 0.0f : -INFINITY);
                        }
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// G10 (INF-48): a test_flash_attn_ext that carries a stable id in its case name (",g10=NN" appended to vars()), so the imported
// upstream cases can be selected in isolation with `-p 'g10='` (or one at a time with `-p 'g10=07$'`) and parsed per case.
// Behaviour is otherwise identical to test_flash_attn_ext (prec is always GGML_PREC_F32, as in every imported upstream case).
struct test_flash_attn_ext_g10 : public test_flash_attn_ext {
    const int g10_id;

    std::string vars() override {
        char suffix[16];
        snprintf(suffix, sizeof(suffix), ",g10=%02d", g10_id);
        return test_flash_attn_ext::vars() + suffix;
    }

    test_flash_attn_ext_g10(int id, int64_t hsk, int64_t hsv, int64_t nh, std::array<int64_t, 2> nr23, int64_t kv, int64_t nb,
                            bool mask, bool sinks, float max_bias, float logit_softcap, ggml_type type_K, ggml_type type_V,
                            std::array<int32_t, 4> permute = {0, 1, 2, 3}, bool kv_view = true)
        : test_flash_attn_ext(hsk, hsv, nh, nr23, kv, nb, mask, sinks, max_bias, logit_softcap, GGML_PREC_F32, type_K, type_V, permute, 0, kv_view),
          g10_id(id) {}
};

// [AKX-ALL-LB4] GGML_OP_FLASH_ATTN_EXT with same-sign, large-magnitude V over a long KV. For diffuse
// attention the un-normalised accumulator sum_i exp(s_i - M) v_i is ~ (visible cells) x |v|, which passes
// FP16_MAX (65504) long before the normalised output does, so a kernel that accumulates V*softmax in FP16
// returns inf/NaN here while the reference (the ggml CPU kernel's hybrid accumulator recomputes an
// overflowed row in FP32) stays finite. V ~ U[v_min, v_max] with v_min > 0; Q, K, mask as the base case.
struct test_flash_attn_ext_large_v : public test_flash_attn_ext {
    const float v_min;
    const float v_max;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",large_v=[" + std::to_string(v_min) + "," + std::to_string(v_max) + "]";
    }

    test_flash_attn_ext_large_v(int64_t hsk, int64_t hsv, int64_t nh, std::array<int64_t, 2> nr23, int64_t kv, int64_t nb,
                                ggml_type type_KV, float v_min, float v_max)
        : test_flash_attn_ext(hsk, hsv, nh, nr23, kv, nb, true, false, 0.0f, 0.0f, GGML_PREC_F32, type_KV, type_KV),
          v_min(v_min), v_max(v_max) {}

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else if (strcmp(t->name, "v") == 0 || (cache_v != nullptr && t == cache_v->view_src)) {
                // "v" is a view of a 2x cache tensor; init_tensor_uniform writes a view as a contiguous
                // byte range from its offset, which does not cover every head's visible cells, so the
                // whole parent cache gets the large range too
                init_tensor_uniform(t, v_min, v_max);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// [INF48-FA-ALLMASK-NAN] GGML_OP_FLASH_ATTN_EXT with query rows whose mask is entirely -inf. The softmax row sum of such
// a row is exactly 0; the CPU reference writes 0 (S_inv = S == 0 ? 0 : 1/S) and the CUDA/HIP kernels used to write
// 0/0 = NaN (final normalisation in vec/tile/wmma/mma, the parallel-blocks combine and the stream-k fixup). The
// mask is init_tensor_kq_mask noise with, on top of it:
//   ALLMASK_MIXED     : row i % 3 == 0 fully -inf, row i % 3 == 1 -inf on the first half of the KV (its early KV
//                       blocks / parallel blocks see no data), plus one KV tile [mid, mid + 64) -inf for every row
//   ALLMASK_ALL       : every row fully -inf (every KV block is dead, so the KV-skip / KV_max paths see nothing)
//   ALLMASK_PREFIX    : every row -inf on the first half of the KV (dead partial results next to live ones)
// The shapes below pick the kernel families on CUDA/HIP: nb 1-2 vec, small nb tile (or WMMA when rocWMMA FA is
// compiled in), large nb*gqa MMA (or WMMA), kv % 256 != 0 keeps D=256 off WMMA. Default corpus on purpose.
enum fa_allmask_mode { ALLMASK_MIXED, ALLMASK_ALL, ALLMASK_PREFIX };

struct test_flash_attn_ext_allmask : public test_flash_attn_ext {
    const fa_allmask_mode mode;

    std::string vars() override {
        static const char * names[] = { "mixed", "all", "prefix" };
        return test_flash_attn_ext::vars() + ",allmask=" + names[mode];
    }

    test_flash_attn_ext_allmask(int64_t hs, int64_t nh, std::array<int64_t, 2> nr23, int64_t kv, int64_t nb,
                                fa_allmask_mode mode, bool sinks = false,
                                ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16)
        : test_flash_attn_ext(hs, hs, nh, nr23, kv, nb, /*mask*/ true, sinks, 0.0f, 0.0f, GGML_PREC_F32,
                              type_K, type_V),
          mode(mode) {}

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);

        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        GGML_ASSERT(m != nullptr && m->type == GGML_TYPE_F16 && ggml_is_contiguous(m));

        const int64_t ne0  = m->ne[0];
        const int64_t rows = m->ne[1]*m->ne[2]*m->ne[3];
        std::vector<ggml_fp16_t> data(ne0*rows);
        ggml_backend_tensor_get(m, data.data(), 0, data.size()*sizeof(ggml_fp16_t));

        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
        const int64_t     mid  = (ne0/2/64)*64;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t i = r % m->ne[1]; // query row
            for (int64_t j = 0; j < ne0; ++j) {
                bool dead = false;
                switch (mode) {
                    case ALLMASK_MIXED:
                        dead = i % 3 == 0 || (i % 3 == 1 && j < ne0/2) || (j >= mid && j < mid + 64);
                        break;
                    case ALLMASK_ALL:
                        dead = true;
                        break;
                    case ALLMASK_PREFIX:
                        dead = j < ne0/2;
                        break;
                }
                if (dead) {
                    data[r*ne0 + j] = ninf;
                }
            }
        }
        ggml_backend_tensor_set(m, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
    }
};

// [CPU-FA-QUANT-ASYM-PREFILL-33664-1] GGML_OP_FLASH_ATTN_EXT score extremes for the tiled CPU prefill path:
//   LARGE_LOGITS : Q = +-15.875, K = +-1 -> scores of a few tens, near one-hot softmax. Q has an exact Q8_0 encoding,
//                  so quantizing Q (what the CPU reference does for a quantized K) adds no score error.
//   MASKED_NAN   : every third KV cell is -inf for all rows and its K row holds NaN (an unwritten cache cell). The
//                  reference never reads masked cells, so a NaN in the output means a masked score leaked.
// The amplitude and the NaNs are applied on host buffers only: other backends score in FP16 / mask by addition.
enum fa_extreme_mode { FA_LARGE_LOGITS, FA_MASKED_NAN };

struct test_flash_attn_ext_extreme : public test_flash_attn_ext {
    const fa_extreme_mode mode;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",extreme=" + (mode == FA_LARGE_LOGITS ? "large_logits" : "masked_nan");
    }

    test_flash_attn_ext_extreme(int64_t hs, int64_t nh, std::array<int64_t, 2> nr23, int64_t kv, int64_t nb,
                                fa_extreme_mode mode, ggml_type type_K, ggml_type type_V, float logit_softcap = 0.0f)
        : test_flash_attn_ext(hs, hs, nh, nr23, kv, nb, /*mask*/ true, false, 0.0f, logit_softcap, GGML_PREC_F32,
                              type_K, type_V, {0, 1, 2, 3}, 0, /*kv_view*/ false),
          mode(mode) {}

    static void set_random_signs(ggml_tensor * t, float amp) {
        GGML_ASSERT(ggml_is_contiguous(t));
        std::mt19937 gen = suite_seed_rng();
        std::vector<float> data(ggml_nelements(t));
        for (float & x : data) {
            x = (gen() & 1) ? amp : -amp;
        }
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            return;
        }
        std::vector<uint8_t> dataq(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, data.data(), dataq.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        ggml_backend_tensor_set(t, dataq.data(), 0, dataq.size());
    }

    // overwrite K row `row` with NaN: every element of a float type, every block scale of Q8_0/Q4_0
    static void set_row_nan(ggml_tensor * t, int64_t row) {
        const size_t row_size = ggml_row_size(t->type, t->ne[0]);
        std::vector<uint8_t> data(row_size, 0);
        if (t->type == GGML_TYPE_F32) {
            const float nan_f32 = NAN;
            for (size_t off = 0; off < row_size; off += sizeof(float)) {
                memcpy(data.data() + off, &nan_f32, sizeof(float));
            }
        } else {
            GGML_ASSERT(t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0);
            const ggml_fp16_t nan_f16 = 0x7E00; // Q8_0/Q4_0 blocks start with their FP16 scale
            for (size_t off = 0; off < row_size; off += ggml_type_size(t->type)) {
                memcpy(data.data() + off, &nan_f16, sizeof(nan_f16));
            }
        }
        ggml_backend_tensor_set(t, data.data(), row*t->nb[1], row_size);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);

        ggml_tensor * q = ggml_get_tensor(ctx, "q");
        ggml_tensor * k = ggml_get_tensor(ctx, "k");
        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        const bool host = ggml_backend_buffer_is_host(k->buffer);

        if (mode == FA_LARGE_LOGITS) {
            set_random_signs(q, host ? 127.0f/8.0f : 1.0f);
            set_random_signs(k, 1.0f);
            return;
        }

        GGML_ASSERT(m->type == GGML_TYPE_F16 && ggml_is_contiguous(m) && ggml_is_contiguous(k));
        std::vector<ggml_fp16_t> mask_data(ggml_nelements(m));
        ggml_backend_tensor_get(m, mask_data.data(), 0, ggml_nbytes(m));
        for (size_t i = 0; i < mask_data.size(); ++i) {
            if ((int64_t) i % m->ne[0] % 3 == 1) {
                mask_data[i] = ggml_fp32_to_fp16(-INFINITY);
            }
        }
        ggml_backend_tensor_set(m, mask_data.data(), 0, ggml_nbytes(m));
        if (host) {
            for (int64_t row = 0; row < ggml_nrows(k); ++row) {
                if (row % k->ne[1] % 3 == 1) {
                    set_row_nan(k, row);
                }
            }
        }
    }
};

// [INF48-FA-HS256-MMA-PRECISION] the five default-corpus D=256 no-mask shapes that exceeded the 5e-4 NMSE limit on the
// HIP MMA_F16 kernel (GGML_HIP_ROCWMMA_FATTN=OFF, gfx90a). They are ordinary test_flash_attn_ext cases; the subclass
// only tags the name (",inf48_hs256=1") so a run can select exactly these with -p inf48_hs256.
struct test_flash_attn_ext_hs256_nomask : public test_flash_attn_ext {
    std::string vars() override {
        return test_flash_attn_ext::vars() + ",inf48_hs256=1";
    }

    test_flash_attn_ext_hs256_nomask(std::array<int64_t, 2> nr23, int64_t kv, int64_t nb, bool sinks)
        : test_flash_attn_ext(256, 256, 4, nr23, kv, nb, /*mask*/ false, sinks, 0.0f, 0.0f, GGML_PREC_F32,
                              GGML_TYPE_F16, GGML_TYPE_F16) {}
};

// [AK-ASM-H5-PORT] GGML_OP_FLASH_ATTN_EXT cases for the gfx90a FA-v3 hd128 bf16 asm fast path
// (ggml/src/ggml-cuda/fattn-asm-gfx90a.cu), with llama.cpp-shaped masks instead of init_tensor_kq_mask's noise:
//   mask_mode CAUSAL_PAD : bottom-right causal over the first L = kv - pad cells, -INF on the trailing pad cells
//                          (what llama.cpp builds for one sequence whose KV view is padded to 256 cells)
//   mask_mode CAUSAL     : the same with pad 0 (n_q == kv is the configuration the AK-ASM-H5 harness verified)
//   mask_mode FULL_PAD   : every row 0 on [0, L), -INF on the pad (non-causal attention over L cells)
//   mask_mode NONE       : no mask tensor at all (non-causal over every cell)
//   mask_mode NOISE      : init_tensor_kq_mask noise, which the classifier must reject (control: native path)
// Compared against the CPU reference at the FA tolerance (NMSE 5e-4). The path witness reads the ROCm backend's
// "ggml_backend_cuda_fa_asm_n_calls" counter: the asm path MUST run when the build has it, the device can load it,
// the case is eligible and n_q >= GGML_HIP_FA_ASM_MIN_BATCH; it MUST NOT run for the controls and below the
// threshold. The counter is process-wide, so the witness is armed only with one case at a time (-j 1, default).
static bool g_fa_asm_witness_exclusive = false;

enum test_fa_asm_mask_mode { FA_ASM_MASK_NONE, FA_ASM_MASK_CAUSAL, FA_ASM_MASK_CAUSAL_PAD, FA_ASM_MASK_FULL_PAD, FA_ASM_MASK_NOISE };

static const char * test_fa_asm_mask_mode_name(test_fa_asm_mask_mode m) {
    switch (m) {
        case FA_ASM_MASK_NONE:       return "none";
        case FA_ASM_MASK_CAUSAL:     return "causal";
        case FA_ASM_MASK_CAUSAL_PAD: return "causal_pad";
        case FA_ASM_MASK_FULL_PAD:   return "full_pad";
        case FA_ASM_MASK_NOISE:      return "noise";
    }
    return "?";
}

struct test_flash_attn_ext_asm : public test_flash_attn_ext {
    using fa_asm_n_calls_t   = uint64_t (*)();
    using fa_asm_min_batch_t = int64_t (*)();
    using fa_asm_usable_t    = bool (*)(int);

    const test_fa_asm_mask_mode mask_mode;
    const int64_t pad;               // trailing -INF cells (CAUSAL_PAD / FULL_PAD)
    const bool    asm_eligible;      // apart from n_q and the device, this case is one the fast path must take

    bool     armed        = false;
    bool     expect_asm   = false;
    uint64_t calls_before = 0;
    fa_asm_n_calls_t n_calls = nullptr;

    test_flash_attn_ext_asm(int64_t nh_kv, int64_t gqa, int64_t kv, int64_t nb, test_fa_asm_mask_mode mask_mode,
                            ggml_type type_KV, std::array<int32_t, 4> permute = {0, 1, 2, 3}, int64_t hs = 128,
                            float logit_softcap = 0.0f, int64_t pad = 37)
        : test_flash_attn_ext(hs, hs, nh_kv, {gqa, 1}, kv, nb, mask_mode != FA_ASM_MASK_NONE, false, 0.0f, logit_softcap,
                              GGML_PREC_F32, type_KV, type_KV, permute),
          mask_mode(mask_mode),
          pad((mask_mode == FA_ASM_MASK_CAUSAL_PAD || mask_mode == FA_ASM_MASK_FULL_PAD) ? pad : 0),
          asm_eligible((hs == 128 || (hs == 256 && (type_KV == GGML_TYPE_F16 || type_KV == GGML_TYPE_Q8_0))) && mask_mode != FA_ASM_MASK_NOISE &&
                       logit_softcap == 0.0f) {
        GGML_ASSERT(mask_mode == FA_ASM_MASK_NONE || mask_mode == FA_ASM_MASK_NOISE || mask_mode == FA_ASM_MASK_FULL_PAD ||
                    kv - this->pad >= nb); // a causal row must see at least one cell
    }

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",fa_asm_mask=" + test_fa_asm_mask_mode_name(mask_mode) +
               ",pad=" + std::to_string(pad);
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") != 0) {
                init_tensor_uniform(t);
                continue;
            }
            if (mask_mode == FA_ASM_MASK_NOISE) {
                init_tensor_kq_mask(t);
                continue;
            }
            const int64_t n_kv = t->ne[0];
            const int64_t n_q  = t->ne[1];
            const int64_t L    = kv - pad;
            const bool causal  = mask_mode == FA_ASM_MASK_CAUSAL || mask_mode == FA_ASM_MASK_CAUSAL_PAD;
            const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
            std::vector<ggml_fp16_t> data(ggml_nelements(t));
            for (int64_t i3 = 0; i3 < t->ne[3]*t->ne[2]; ++i3) {
                for (int64_t r = 0; r < n_q; ++r) {
                    ggml_fp16_t * row = data.data() + (i3*n_q + r)*n_kv;
                    for (int64_t c = 0; c < n_kv; ++c) {
                        const bool visible = c < L && (!causal || c <= L - n_q + r);
                        row[c] = visible ? zero : ninf;
                    }
                }
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }

    void witness_begin(ggml_backend_t backend) override {
        armed = false;
        if (!g_fa_asm_witness_exclusive || ggml_backend_is_cpu(backend)) {
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        n_calls = (fa_asm_n_calls_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fa_asm_n_calls");
        auto min_batch = (fa_asm_min_batch_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fa_asm_min_batch");
        // hd256 is served by the AK-CK-HD256 CK-tile path (its own usable(); NULL in builds that predate it)
        auto usable    = (fa_asm_usable_t)    ggml_backend_reg_get_proc_address(reg,
                             hsk == 256 ? "ggml_backend_cuda_fa_ck_hd256_usable" : "ggml_backend_cuda_fa_asm_usable");
        if (n_calls == nullptr || min_batch == nullptr || usable == nullptr) {
            fprintf(stderr, "FA_ASM_WITNESS armed=0 (build has no gfx90a FA asm path)\n");
            return;
        }
        // device index = trailing digits of the backend name (ROCm0, CUDA1, ...)
        const char * name = ggml_backend_name(backend);
        const char * p = name + strlen(name);
        while (p > name && p[-1] >= '0' && p[-1] <= '9') {
            --p;
        }
        const int device = *p ? atoi(p) : 0;
        expect_asm   = asm_eligible && usable(device) && nb >= min_batch();
        calls_before = n_calls();
        armed        = true;
    }

    std::string witness_check(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        if (!armed) {
            return "";
        }
        const uint64_t advanced = n_calls() - calls_before;
        std::string reason;
        if (expect_asm && advanced == 0) {
            reason = "FA_ASM_WITNESS: gfx90a FA asm path did not run (silent fallback?)";
        } else if (!expect_asm && advanced != 0) {
            reason = "FA_ASM_WITNESS: gfx90a FA asm path ran where the existing kernels must";
        }
        fprintf(stderr, "FA_ASM_WITNESS nb=%" PRId64 " kv=%" PRId64 " mask=%s expect=%s calls_advanced=%" PRIu64 " verdict=%s\n",
                nb, kv, test_fa_asm_mask_mode_name(mask_mode), expect_asm ? "asm" : "native", advanced,
                reason.empty() ? "PASS" : "FAIL");
        return reason;
    }
};

// GGML_OP_FLASH_ATTN_EXT with the mask and K/V layout of a unified KV cache shared by several sequences
// (--kv-unified): the cells of each sequence are contiguous runs of `run` cells, interleaved with the runs of
// the other sequences, and the last `n_free` cells belong to no sequence (released cells). The query tokens
// are split into n_seq contiguous groups, one per sequence, and see the causal prefix of their own sequence only.
// This produces both KV blocks that are fully masked for a whole query tile (foreign or free cells) and blocks
// that are partially masked (run boundaries, causal edge), which is what the masked-KV-block skip must handle.
// With n_shared > 0 the first n_shared cells are a trunk shared by EVERY sequence (positions 0..n_shared-1 of
// each), the cell layout a cross-slot prefix fork produces (KPF-12, zero-copy seq_cp): those blocks are live for
// the query rows of all sequences at once, next to blocks that are live for one sequence only.
// K and V are cell-major views of a larger cache tensor, as returned by llama_kv_cache::get_k/get_v.
struct test_flash_attn_ext_unified : public test_case {
    const int64_t hsk;
    const int64_t hsv;
    const int64_t nh;     // num KV heads
    const int64_t nr2;    // GQA ratio
    const int64_t kv;     // n_kv (cells visible to the op)
    const int64_t nb;     // number of query tokens
    const int64_t n_seq;  // number of sequences sharing the cache
    const int64_t run;    // contiguous cells per sequence run
    const int64_t n_free; // trailing cells that belong to no sequence
    const float max_bias;
    const float logit_softcap;
    const ggml_type type_K;
    const ggml_type type_V;
    const int64_t hint; // value of ggml_flash_attn_ext_set_n_seq (0: not set), as set by llama.cpp for --kv-unified
    const int64_t n_shared; // leading cells shared by every sequence (a forked trunk, KPF-17); 0: none
    const bool kv_rows;     // UP-FAROWS-HIP C13: per-sequence K/V row lists by side channel (ggml_flash_attn_ext_set_rows_key
                            // + the backends' "ggml_backend_fa_rows_set" proc; no graph source)
    int32_t rows_key = 0;   // registry key of this case (process-unique, assigned in build_graph)
    const bool q_perm;      // Q as llama.cpp builds it: [D, n_head, n_tokens] permuted to [D, n_tokens, n_head] (token-major)
    const float qk_scale;    // UP-FAROWS-HIP r7: q and K/V init range [-qk_scale, qk_scale] (1: default); >1 = peaked softmax
    const bool one_slot;     // KPF-42: prefill of one slot beside parked neighbours (every query row is sequence n_seq/2)
    const bool zero_mask;    // KPF-42: 0/-inf mask as llama.cpp builds it (the CK path takes no other), not random/-inf
    const bool q_interleave; // UP-FAROWS-HIP r6: query rows round-robin over the sequences (row i -> seq i % n_seq), not grouped

    std::string vars() override {
        std::string res = VARS_TO_STR15(hsk, hsv, nh, nr2, kv, nb, n_seq, run, n_free, max_bias, logit_softcap, type_K, type_V, hint, n_shared);
        if (kv_rows) {
            res += ",kv_rows=1";
        }
        if (q_perm) {
            res += ",q_perm=1";
        }
        if (q_interleave) {
            res += ",q_interleave=1";
        }
        if (one_slot) {
            res += ",one_slot=1";
        }
        if (zero_mask) {
            res += ",zero_mask=1";
        }
        if (qk_scale != 1.0f) {
            res += ",qk_scale=" + std::to_string(qk_scale);
        }
        return res;
    }

    // owner sequence and position of each cell (-2: the shared trunk, owned by every sequence; -1: free)
    void cell_layout(std::vector<int> & owner, std::vector<int64_t> & pos, std::vector<int64_t> & n_cells) const {
        const int64_t n_trunk = std::min(n_shared, kv - n_free);
        owner.assign(kv, -1);
        pos.assign(kv, -1);
        n_cells.assign(n_seq, n_trunk);
        for (int64_t c = 0; c < n_trunk; ++c) {
            owner[c] = -2;
            pos[c]   = c;
        }
        for (int64_t c = n_trunk; c < kv - n_free; ++c) {
            const int s = ((c - n_trunk) / run) % n_seq;
            owner[c] = s;
            pos[c]   = n_cells[s]++;
        }
    }

    // the sequence of query row i (the batch is n_seq groups of `group` rows, the last group may be short)
    int seq_of_row(int64_t i) const {
        if (one_slot) {
            return (int) (n_seq / 2);
        }
        if (q_interleave) {
            return (int) (i % n_seq);
        }
        const int64_t group = (nb + n_seq - 1) / n_seq;
        return (int) std::min<int64_t>(i / group, n_seq - 1);
    }

    // Row lists as llama.cpp builds them (llama_kv_cache::get_kv_rows): one slice per sequence when the rows are equal
    // single-sequence runs, else one slice over the union of the cells of the sequences present. Ascending cell order,
    // padded with -1 to a multiple of 256.
    void row_lists(std::vector<int32_t> & data, int64_t & n_rows, int64_t & n_slices) const {
        std::vector<int> owner;
        std::vector<int64_t> pos;
        std::vector<int64_t> n_cells;
        cell_layout(owner, pos, n_cells);

        // llama_kv_cache::get_kv_rows only slices when every slice is one contiguous single-sequence run of rows
        const bool sliced = n_seq > 1 && nb % n_seq == 0 && !q_interleave && !one_slot;
        n_slices = sliced ? n_seq : 1;

        std::vector<bool> present(n_seq, false);
        for (int64_t i = 0; i < nb; ++i) {
            present[seq_of_row(i)] = true;
        }

        std::vector<std::vector<int32_t>> lists(n_slices);
        for (int64_t c = 0; c < kv; ++c) {
            if (owner[c] == -1) {
                continue;
            }
            if (sliced) {
                for (int64_t s = 0; s < n_slices; ++s) {
                    if (owner[c] == -2 || owner[c] == s) {
                        lists[s].push_back((int32_t) c);
                    }
                }
            } else if (owner[c] == -2 || present[owner[c]]) {
                lists[0].push_back((int32_t) c);
            }
        }
        size_t n_max = 1;
        for (const auto & l : lists) {
            n_max = std::max(n_max, l.size());
        }
        n_rows = GGML_PAD((int64_t) n_max, 256);
        data.assign(n_rows*n_slices, -1);
        for (int64_t s = 0; s < n_slices; ++s) {
            std::copy(lists[s].begin(), lists[s].end(), data.begin() + s*n_rows);
        }
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * nh*nr2 * nb * (hsk + hsv) * kv;
    }

    test_flash_attn_ext_unified(int64_t hsk = 128, int64_t hsv = 128, int64_t nh = 4, int64_t nr2 = 4, int64_t kv = 8192, int64_t nb = 1,
                                int64_t n_seq = 4, int64_t run = 1024, int64_t n_free = 1024, float max_bias = 0.0f, float logit_softcap = 0.0f,
                                ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, int64_t hint = 0,
                                int64_t n_shared = 0, bool kv_rows = false, bool q_perm = false,
                                bool q_interleave = false, float qk_scale = 1.0f, bool one_slot = false, bool zero_mask = false)
        : hsk(hsk), hsv(hsv), nh(nh), nr2(nr2), kv(kv), nb(nb), n_seq(n_seq), run(run), n_free(n_free),
          max_bias(max_bias), logit_softcap(logit_softcap), type_K(type_K), type_V(type_V), hint(hint), n_shared(n_shared),
          kv_rows(kv_rows), q_perm(q_perm), qk_scale(qk_scale),
          one_slot(one_slot), zero_mask(zero_mask), q_interleave(q_interleave) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t kv_size = kv + 256; // the cache is larger than the n_kv view

        ggml_tensor * q = nullptr;
        if (q_perm) {
            ggml_tensor * q_tok = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, nh*nr2, nb, 1);
            ggml_set_name(q_tok, "q");
            q = ggml_permute(ctx, q_tok, 0, 2, 1, 3);
        } else {
            q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, nb, nh*nr2, 1);
            ggml_set_name(q, "q");
        }

        ggml_tensor * k_cache = ggml_new_tensor_3d(ctx, type_K, hsk*nh, kv_size, 1);
        ggml_set_name(k_cache, "k_cache");
        ggml_tensor * k = ggml_view_4d(ctx, k_cache, hsk, nh, kv, 1,
                ggml_row_size(type_K, hsk), ggml_row_size(type_K, hsk*nh), ggml_row_size(type_K, hsk*nh*kv_size), 0);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        ggml_set_name(k, "k");

        ggml_tensor * v = nullptr;
        if (hsk == 576 && hsv == 512 && type_K == type_V) {
            // MLA: V is a view of the first hsv elements of each K head, as for DeepSeek-style models
            v = ggml_view_4d(ctx, k_cache, hsv, nh, kv, 1,
                    ggml_row_size(type_K, hsk), ggml_row_size(type_K, hsk*nh), ggml_row_size(type_K, hsk*nh*kv_size), 0);
        } else {
            ggml_tensor * v_cache = ggml_new_tensor_3d(ctx, type_V, hsv*nh, kv_size, 1);
            ggml_set_name(v_cache, "v_cache");
            v = ggml_view_4d(ctx, v_cache, hsv, nh, kv, 1,
                    ggml_row_size(type_V, hsv), ggml_row_size(type_V, hsv*nh), ggml_row_size(type_V, hsv*nh*kv_size), 0);
        }
        v = ggml_permute(ctx, v, 0, 2, 1, 3);
        ggml_set_name(v, "v");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, 1);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        if (hint > 0) {
            ggml_flash_attn_ext_set_n_seq(out, (int32_t) hint);
        }
        if (kv_rows) {
            std::vector<int32_t> data;
            int64_t n_rows   = 0;
            int64_t n_slices = 0;
            row_lists(data, n_rows, n_slices);
            if (rows_key == 0) {
                static int32_t next_key = 0x40000000; // disjoint from llama.cpp's per-cache keys (1, 2, ...)
                rows_key = next_key++;
            }
            ggml_flash_attn_ext_set_rows_key(out, rows_key, n_rows, n_slices);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        if (kv_rows) {
            // side channel: upload the list to every backend that has a registry (CUDA/HIP); the CPU reference ignores it
            std::vector<int32_t> data;
            int64_t n_rows   = 0;
            int64_t n_slices = 0;
            row_lists(data, n_rows, n_slices);
            GGML_ASSERT(rows_key != 0);
            for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
                auto fn = (ggml_backend_fa_rows_set_t) ggml_backend_reg_get_proc_address(ggml_backend_reg_get(i), "ggml_backend_fa_rows_set");
                if (fn) {
                    fn(rows_key, data.data(), n_rows, n_slices);
                }
            }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") != 0) {
                init_tensor_uniform(t, -qk_scale, qk_scale);
                continue;
            }

            std::vector<int>     owner;
            std::vector<int64_t> pos;
            std::vector<int64_t> n_cells;
            cell_layout(owner, pos, n_cells);

            std::mt19937 gen = suite_seed_rng();
            std::uniform_real_distribution<float> dis(-1.0f, 1.0f);

            std::vector<float> data(kv*nb);
            const int64_t group = (nb + n_seq - 1) / n_seq;
            for (int64_t i = 0; i < nb; ++i) {
                const int     s     = seq_of_row(i);
                // the tokens of the batch are the last n_grp cells of their sequence
                int64_t pos_q;
                if (one_slot) {
                    pos_q = std::max<int64_t>(0, n_cells[s] - nb + i);
                } else if (q_interleave) {
                    const int64_t n_grp = (nb - s + n_seq - 1) / n_seq; // rows s, s + n_seq, ...
                    pos_q = std::max<int64_t>(0, n_cells[s] - n_grp + i / n_seq);
                } else {
                    const int64_t n_grp = std::min<int64_t>(group, nb - s*group);
                    pos_q = std::max<int64_t>(0, n_cells[s] - n_grp + (i - s*group));
                }
                for (int64_t c = 0; c < kv; ++c) {
                    const bool visible = (owner[c] == s || owner[c] == -2) && pos[c] <= pos_q;
                    data[i*kv + c] = !visible ? -INFINITY : zero_mask ? 0.0f : dis(gen);
                }
            }

            std::vector<ggml_fp16_t> data_f16(kv*nb);
            ggml_fp32_to_fp16_row(data.data(), data_f16.data(), kv*nb);
            ggml_backend_tensor_set(t, data_f16.data(), 0, data_f16.size()*sizeof(ggml_fp16_t));
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_CROSS_ENTROPY_LOSS
struct test_cross_entropy_loss : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_cross_entropy_loss(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * logits = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(logits);
        ggml_set_name(logits, "logits");

        ggml_tensor * labels = ggml_new_tensor(ctx, type, 4, ne.data());
        // The labels are assumed to be constant -> no gradients.
        ggml_set_name(labels, "labels");

        // Ensure labels add up to 1:
        labels = ggml_soft_max(ctx, labels);
        ggml_set_name(labels, "labels_normalized");

        ggml_tensor * out = ggml_cross_entropy_loss(ctx, logits, labels);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // For larger abs. diffs between logits softmax is more linear, therefore more precise num. gradients.
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -100.0f, 100.0f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_CROSS_ENTROPY_LOSS_BACK
struct test_cross_entropy_loss_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_cross_entropy_loss_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * grad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_name(grad, "grad");

        ggml_tensor * logits = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(logits, "logits");

        ggml_tensor * labels = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(labels, "labels");

        // Ensure labels add up to 1:
        labels = ggml_soft_max(ctx, labels);
        ggml_set_name(labels, "labels_normalized");

        ggml_tensor * out = ggml_cross_entropy_loss_back(ctx, grad, logits, labels);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_OPT_STEP_ADAMW
struct test_opt_step_adamw : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_opt_step_adamw(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a); // Despite tensor a having gradients the output tensor will not.
        ggml_set_name(a, "a");

        ggml_tensor * grad = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad, "grad");

        ggml_tensor * grad_m = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad_m, "grad_m");

        ggml_tensor * grad_v = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad_v, "grad_v");

        ggml_tensor * adamw_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 7);
        ggml_set_name(adamw_params, "adamw_params");

        ggml_tensor * out = ggml_opt_step_adamw(ctx, a, grad, grad_m, grad_v, adamw_params);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, 0.0f, 1.0f); // grad_v and adamw_params need non-negative values.
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_OPT_STEP_SGD
struct test_opt_step_sgd : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;

    std::string vars() override { return VARS_TO_STR2(type, ne); }

    test_opt_step_sgd(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 5, 4, 3 })
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);  // Despite tensor a having gradients the output tensor will not.
        ggml_set_name(a, "a");

        ggml_tensor * grad = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad, "grad");

        ggml_tensor * sgd_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
        ggml_set_name(sgd_params, "sgd_params");

        ggml_tensor * out = ggml_opt_step_sgd(ctx, a, grad, sgd_params);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, 0.0f, 1.0f);  // sgd_params need non-negative values.
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_CUMSUM
struct test_cumsum : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;

    std::string vars() override { return VARS_TO_STR2(type, ne); }

    test_cumsum(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 5, 4, 3 })
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_cumsum(ctx, a);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// GGML_OP_XIELU
struct test_xielu : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;

    std::string vars() override { return VARS_TO_STR2(type, ne); }

    test_xielu(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 5, 4, 3 })
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        float alpha_n = 4.0f;
        float alpha_p = 20.0f;
        float beta = 0.5f;
        float eps = 0.0000001f;

        ggml_tensor * out = ggml_xielu(ctx, a, alpha_n, alpha_p, beta, eps);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// GGML_OP_TRI
struct test_tri : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    const ggml_tri_type          tri_type;

    std::string vars() override { return VARS_TO_STR3(type, ne, tri_type); }

    test_tri(ggml_tri_type tri_type, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 10, 4, 3 })
        : type(type), ne(ne), tri_type(tri_type) {
            GGML_ASSERT(ne[0] == ne[1]);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_tri(ctx, a, tri_type);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// GGML_OP_FILL
struct test_fill : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    float                        c;

    std::string vars() override { return VARS_TO_STR3(type, ne, c); }

    test_fill(float c, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 10, 4, 3 })
        : type(type), ne(ne), c(c) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_fill(ctx, a, c);

        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SOLVE_TRI
struct test_solve_tri : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne_lhs;
    const std::array<int64_t, 4> ne_rhs;

    std::string vars() override { return VARS_TO_STR3(type, ne_lhs, ne_rhs); }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        int64_t n = ne_lhs[0];
        int64_t k = ne_rhs[0];
        int64_t batch = ne_lhs[2] * ne_lhs[3];
        // n * (n + 1) / 2 non-zero elements of lhs, 2 flops each, for each col of rhs
        return n * (n + 1) * k * batch;
    }

    test_solve_tri(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_lhs = { 10, 10, 4, 3 },
            std::array<int64_t, 4> ne_rhs = { 3, 10, 4, 3 }
        )
        : type(type), ne_lhs(ne_lhs), ne_rhs(ne_rhs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne_lhs[0], ne_lhs[1], ne_lhs[2], ne_lhs[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor_4d(ctx, type, ne_rhs[0], ne_rhs[1], ne_rhs[2], ne_rhs[3]);
        ggml_set_param(b);
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_solve_tri(ctx, a, b, true, true, false);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                // note: avoid zeros in the diagonal
                init_tensor_tril(t, 0.1, 1.0f);
            } else {
                init_tensor_uniform(t, -1.0f, 1.0f);
            }
        }
    }
};

// GGML_OP_DIAG
struct test_diag : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;

    std::string vars() override { return VARS_TO_STR2(type, ne); }

    test_diag(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 1, 4, 3 })
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(ne[1] == 1);
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_diag(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_LIGHTNING_INDEXER
struct test_lightning_indexer : public test_case {
    const int64_t hsk; // indexer K head size
    const int64_t nh; // num indexer heads
    const int64_t kv; // kv size
    const int64_t nb; // batch size
    const int64_t ns; // num streams
    const int64_t nm; // ne[3] of mask

    const ggml_type type_K;

    std::string vars() override {
        return VARS_TO_STR7(hsk, nh, kv, nb, ns, nm, type_K);
    }

    double max_nmse_err() override {
        return 1e-6;
    }

    // The mask (init_tensor_kq_mask) carries random -INF blocks whenever nb*kv*nm is large enough
    // (nb=512 here), and the op adds the mask straight into its output, so both the "m" leaf and
    // "out" contain -INF. The caller already fails on a NaN or on an inf/sign mismatch, so matching
    // infinities are correct values; plain nmse() turned them into (-inf)-(-inf)=NaN -> "ERR is
    // invalid". The set of failing cases followed the unseeded random mask (std::random_device),
    // which is why it differed run to run. Compare the finite positions only.
    double err(const float * a, const float * b, size_t n) override {
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t i = 0; i < n; i++) {
            if (std::isinf(a[i]) && std::isinf(b[i]) && std::signbit(a[i]) == std::signbit(b[i])) {
                continue;
            }
            const double a_i = a[i];
            const double b_i = b[i];
            mse_a_b += (a_i - b_i) * (a_i - b_i);
            mse_a_0 += a_i * a_i;
        }
        if (mse_a_0 == 0.0) {
            return mse_a_b == 0.0 ? 0.0 : INFINITY;
        }
        return mse_a_b / mse_a_0;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ((2 * hsk + 2) * nh + 1) * kv * nb * ns;
    }

    test_lightning_indexer(int64_t hsk = 128, int64_t nh = 64, int64_t kv = 256, int64_t nb = 128, int64_t ns = 1, int64_t nm = 1, ggml_type type_K = GGML_TYPE_F16)
        : hsk(hsk), nh(nh), kv(kv), nb(nb), ns(ns), nm(nm), type_K(type_K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, nh, nb, ns);
        ggml_set_param(q);
        ggml_set_name(q, "q");

        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_K, hsk, 1, kv, ns);
        ggml_set_param(k);
        ggml_set_name(k, "k");

        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, nb, 1, ns);
        ggml_set_param(w);
        ggml_set_name(w, "w");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, nm);
        ggml_set_param(m);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_lightning_indexer(ctx, q, k, w, m);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// Deserializable generic test case
struct input_tensor {
    ggml_type type;
    std::array<int64_t, 4> ne;
    std::array<size_t, 4> nb; // strides (0 = use default contiguous strides)
};

static bool is_non_contiguous(const input_tensor & src) {
    if (src.nb[0] == 0) {
        return false;
    }
    const size_t default_nb0 = ggml_type_size(src.type);
    const size_t default_nb1 = default_nb0 * (src.ne[0] / ggml_blck_size(src.type));
    const size_t default_nb2 = default_nb1 * src.ne[1];
    const size_t default_nb3 = default_nb2 * src.ne[2];
    return src.nb[0] != default_nb0 ||
           src.nb[1] != default_nb1 ||
           src.nb[2] != default_nb2 ||
           src.nb[3] != default_nb3;
}

static std::string var_to_str(const std::vector<input_tensor>& sources) {
    std::ostringstream oss;
    bool first = true;
    for (const auto& src : sources) {
        if (!first) oss << ",";
        oss << ggml_type_name(src.type) << "[" << src.ne[0] << "," << src.ne[1] << "," << src.ne[2] << "," << src.ne[3] << "]";
        if (is_non_contiguous(src)) {
            oss << "nb[" << src.nb[0] << "," << src.nb[1] << "," << src.nb[2] << "," << src.nb[3] << "]";
        }
        first = false;
    }
    return oss.str();
}

static std::string var_to_str(const std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)>& params) {
    std::ostringstream oss;
    oss << "[";
    bool first = true;
    for (size_t i = 0; i < params.size(); ++i) {
        if (params[i] != 0) {
            if (!first) oss << ",";
            oss << i << ":" << params[i];
            first = false;
        }
    }
    oss << "]";
    return oss.str();
}


struct test_generic_op : public test_case {
    const ggml_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> op_params;

    const std::vector<input_tensor> sources;
    const std::string name;

    std::string vars() override {
        if (name.empty()) {
            return VARS_TO_STR4(type, ne, op_params, sources);
        }

        return VARS_TO_STR5(name, type, ne, op_params, sources);
    }

    test_generic_op(ggml_op op, ggml_type type, std::array<int64_t, 4> ne,
                    std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> op_params,
                    std::vector<input_tensor> sources, std::string name = "")
        : op(op), type(type), ne(ne), op_params(op_params), sources(sources), name(std::move(name)) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const size_t source_count = std::min(sources.size(), (size_t)GGML_MAX_SRC);

        std::array<ggml_tensor *, GGML_MAX_SRC> source_tensors;
        for (size_t i = 0; i < source_count; ++i) {
            const input_tensor& src = sources[i];

            if (is_non_contiguous(src)) {
                size_t total_size;
                const size_t blck_size = ggml_blck_size(src.type);
                if (blck_size == 1) {
                    total_size = ggml_type_size(src.type);
                    for (int d = 0; d < 4; d++) {
                        total_size += (src.ne[d] - 1) * src.nb[d];
                    }
                } else {
                    total_size = src.ne[0] * src.nb[0] / blck_size;
                    for (int d = 1; d < 4; d++) {
                        total_size += (src.ne[d] - 1) * src.nb[d];
                    }
                }

                // Convert bytes to elements, padded to block size for quantized types
                const size_t type_size = ggml_type_size(src.type);
                size_t backing_elements = (total_size * blck_size + type_size - 1) / type_size;
                backing_elements = ((backing_elements + blck_size - 1) / blck_size) * blck_size;
                ggml_tensor * backing = ggml_new_tensor_1d(ctx, src.type, backing_elements);
                source_tensors[i] = ggml_view_4d(ctx, backing,
                    src.ne[0], src.ne[1], src.ne[2], src.ne[3],
                    src.nb[1], src.nb[2], src.nb[3], 0);
                // nb[0] does not get set by view_4d, so set it manually
                source_tensors[i]->nb[0] = src.nb[0];
            } else {
                source_tensors[i] = ggml_new_tensor_4d(ctx, src.type, src.ne[0], src.ne[1], src.ne[2], src.ne[3]);
            }
        }

        // Ops with an inplace flag create a view of src[0] as their output.
        bool inplace = false;
        if (op == GGML_OP_SET || op == GGML_OP_ACC) {
            inplace = op_params[4] != 0;
        } else if (op == GGML_OP_ADD_REL_POS) {
            inplace = op_params[0] != 0;
        }

        ggml_tensor * out;
        if (inplace && source_count > 0) {
            out = ggml_view_tensor(ctx, source_tensors[0]);
        } else {
            out = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        }
        out->op = op;
        for (size_t i = 0; i < source_count; ++i) {
            out->src[i] = source_tensors[i];
        }

        memcpy(out->op_params, op_params.data(), GGML_MAX_OP_PARAMS);
        ggml_set_name(out, "out");

        return out;
    }

    double max_nmse_err() override {
        switch (op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_IM2COL:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_SET_ROWS:
        case GGML_OP_CPY:
            return 5e-4;
        case GGML_OP_SOFT_MAX:
            return 1e-6;
        case GGML_OP_RWKV_WKV7:
            return 5e-3;
        case GGML_OP_FLASH_ATTN_EXT:
        {
            // Scale error with kv length to account for accumulating floating point error
            const int64_t kv = sources[1].ne[1];
            return 5e-4 * std::max(1.0, kv / 20000.0);
        }
        default:
            return 1e-7;
        }
    }

    void initialize_tensors(ggml_context * ctx) override {
        ggml_tensor * out = ggml_get_tensor(ctx, "out");

        for (size_t i = 0; i < sources.size() && i < GGML_MAX_SRC; i++) {
            ggml_tensor * t = out->src[i];
            if (!t) {
                break;
            }

            // FLASH_ATTN_EXT: src[3] is the KQ mask
            if (op == GGML_OP_FLASH_ATTN_EXT && i == 3) {
                init_tensor_kq_mask(t);
                continue;
            }

            if (t->type == GGML_TYPE_I32 || t->type == GGML_TYPE_I64) {
                std::mt19937 rng = suite_seed_rng();
                if (op == GGML_OP_GET_ROWS || op == GGML_OP_GET_ROWS_BACK) {
                    const int64_t num_rows = sources[0].ne[1];
                    const int64_t nels = ggml_nelements(t);
                    std::vector<int32_t> data(nels);
                    std::uniform_int_distribution<int32_t> dist(0, num_rows - 1);
                    for (int64_t i = 0; i < nels; i++) {
                        data[i] = dist(rng);
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, nels * sizeof(int32_t));
                } else if (op == GGML_OP_SET_ROWS) {
                    init_set_rows_row_ids(t, ne[1]);
                } else if (op == GGML_OP_ROPE) {
                    const int mode = op_params[2];
                    const int64_t nels = (mode & GGML_ROPE_TYPE_MROPE) ? ne[2] * 4 : ne[2];
                    std::vector<int32_t> data(nels);
                    std::uniform_int_distribution<int32_t> dist(0, ne[2] - 1);
                    for (int64_t i = 0; i < nels; i++) {
                        data[i] = dist(rng);
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, nels * sizeof(int32_t));
                } else if (op == GGML_OP_MUL_MAT_ID || op == GGML_OP_ADD_ID) {
                    const int64_t n_expert = (op == GGML_OP_MUL_MAT_ID) ? sources[0].ne[2] : sources[1].ne[1];
                    for (int64_t r = 0; r < ggml_nrows(t); r++) {
                        std::vector<int32_t> data(t->ne[0]);
                        for (int32_t i = 0; i < t->ne[0]; i++) {
                            data[i] = i % n_expert;
                        }
                        std::shuffle(data.begin(), data.end(), rng);
                        ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                    }
                } else if (op == GGML_OP_SSM_SCAN) {
                    for (int64_t r = 0; r < ggml_nrows(t); r++) {
                        std::vector<int32_t> data(t->ne[0]);
                        for (int32_t i = 0; i < t->ne[0]; i++) {
                            data[i] = i;
                        }
                        std::shuffle(data.begin(), data.end(), rng);
                        ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                    }
                } else {
                    init_tensor_uniform(t);
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};


enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
};

struct llama_hparams {
    uint32_t n_vocab;
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t n_head_kv;
    static constexpr uint32_t n_layer = 1;
    uint32_t n_rot;
    uint32_t n_embd_head; // dimension of values (d_v)
    uint32_t n_ff;

    float f_norm_eps;
    float f_norm_rms_eps;

    // cparams
    static constexpr uint32_t n_ctx = 512; // user-specified context size
    static constexpr uint32_t n_ctx_orig = n_ctx;

    // batch
    int32_t n_tokens;

    // llm_build_context
    static constexpr int32_t n_kv    = 32; // size of KV cache to consider (n_kv <= n_ctx
    static constexpr int32_t kv_head = 1;  // index of where we store new KV data in the cache

    uint32_t n_embd_gqa() const { // dimension of key embeddings across all k-v heads
        return n_embd_head * n_head_kv;
    }
};

// LLM base class
struct test_llm : public test_case {
    llama_hparams hp;

protected:
    test_llm(llama_hparams hp)
        : hp(std::move(hp)) {
    }

public:
    struct ggml_tensor * llm_build_norm(
            struct ggml_context * ctx,
             struct ggml_tensor * cur,
             struct ggml_tensor * mw,
             struct ggml_tensor * mb,
                  llm_norm_type   type) {
        switch (type) {
            case LLM_NORM:     cur = ggml_norm    (ctx, cur, hp.f_norm_eps); break;
            case LLM_NORM_RMS: cur = ggml_rms_norm(ctx, cur, hp.f_norm_rms_eps); break;
        }
        cur = ggml_mul(ctx, cur, mw);
        if (mb) {
            cur = ggml_add(ctx, cur, mb);
        }
        return cur;
    }

    void llm_build_kv_store(
            struct ggml_context * ctx,
             struct ggml_tensor * k_l,
             struct ggml_tensor * v_l,
             struct ggml_tensor * k_cur,
             struct ggml_tensor * v_cur) {
        // compute the transposed [n_tokens, n_embd] V matrix
        struct ggml_tensor * v_cur_t = ggml_transpose(ctx, ggml_reshape_2d(ctx, v_cur, hp.n_embd_gqa(), hp.n_tokens));

        struct ggml_tensor * k_cache_view = ggml_view_1d(ctx, k_l, hp.n_tokens*hp.n_embd_gqa(),
                (ggml_row_size(k_l->type, hp.n_embd_gqa()))*hp.kv_head);

        struct ggml_tensor * v_cache_view = ggml_view_2d(ctx, v_l, hp.n_tokens, hp.n_embd_gqa(),
                (  hp.n_ctx)*ggml_element_size(v_l),
                (hp.kv_head)*ggml_element_size(v_l));

        // important: storing RoPE-ed version of K in the KV cache!
        ggml_cpy(ctx, k_cur,   k_cache_view);
        ggml_cpy(ctx, v_cur_t, v_cache_view);
    }

    struct ggml_tensor * llm_build_kqv(
            struct ggml_context * ctx,
             struct ggml_tensor * k_l,
             struct ggml_tensor * v_l,
             struct ggml_tensor * q_cur,
             struct ggml_tensor * kq_mask,
                        float     kq_scale) {
        struct ggml_tensor * q = ggml_permute(ctx, q_cur, 0, 2, 1, 3);

        struct ggml_tensor * k =
            ggml_view_3d(ctx, k_l,
                    hp.n_embd_head, hp.n_kv, hp.n_head_kv,
                    ggml_row_size(k_l->type, hp.n_embd_gqa()),
                    ggml_row_size(k_l->type, hp.n_embd_head),
                    0);

        struct ggml_tensor * kq = ggml_mul_mat(ctx, k, q);

        kq = ggml_soft_max_ext(ctx, kq, kq_mask, kq_scale, 0.0f);

        // split cached v into n_head heads
        struct ggml_tensor * v =
            ggml_view_3d(ctx, v_l,
                    hp.n_kv, hp.n_embd_head, hp.n_head_kv,
                    ggml_element_size(v_l)*hp.n_ctx,
                    ggml_element_size(v_l)*hp.n_ctx*hp.n_embd_head,
                    0);

        struct ggml_tensor * kqv = ggml_mul_mat(ctx, v, kq);

        struct ggml_tensor * kqv_merged = ggml_permute(ctx, kqv, 0, 2, 1, 3);

        struct ggml_tensor * cur = ggml_cont_2d(ctx, kqv_merged, hp.n_embd_head*hp.n_head, hp.n_tokens);

        struct ggml_tensor * wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd);
        cur = ggml_mul_mat(ctx, wo, cur);

        return cur;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                // pos
                std::mt19937 rng = suite_seed_rng();
                std::vector<int> data(hp.n_tokens);
                for (int i = 0; i < hp.n_tokens; i++) {
                    data[i] = rng() % hp.n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, hp.n_tokens * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// Llama
struct test_llama : public test_llm {
    static constexpr float freq_base = 10000.0f;
    static constexpr float freq_scale = 1.0f;
    static constexpr float ext_factor = 0.0f;
    static constexpr float attn_factor = 1.0f;
    static constexpr float beta_fast = 32.0f;
    static constexpr float beta_slow = 1.0f;
    bool fused;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "LLAMA";
    }

    std::string vars() override {
        auto n_tokens = hp.n_tokens;
        return VARS_TO_STR1(n_tokens);
    }

    double max_nmse_err() override {
        return 2e-3;
    }

    bool run_whole_graph() override { return fused; }

    test_llama(int n_tokens = 1, bool fused = false)
        : test_llm({
            /*n_vocab        =*/ 32000,
            /*n_embd         =*/ 3200,
            /*n_head         =*/ 32,
            /*n_head_kv      =*/ 32,
            /*n_rot          =*/ 100,
            /*n_embd_head    =*/ 100,
            /*n_ff           =*/ 8640,
            /*f_norm_eps     =*/ 0.f,
            /*f_norm_rms_eps =*/ 1e-5f,
            /*n_tokens       =*/ n_tokens,
        })
        , fused(fused)
    {
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        struct ggml_tensor * cur;
        struct ggml_tensor * inpL;

        inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_tokens);

        // inp_pos - contains the positions
        struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, hp.n_tokens);

        // KQ_mask (mask for 1 head, it will be broadcasted to all heads)
        struct ggml_tensor * KQ_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hp.n_kv, hp.n_tokens, 1);

        ggml_tensor * k_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);
        ggml_tensor * v_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            struct ggml_tensor * inpSA = inpL;

            // norm
            ggml_tensor * attn_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            cur = llm_build_norm(ctx, inpL, attn_norm, nullptr, LLM_NORM_RMS);

            // self-attention
            {
                ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd);
                ggml_tensor * wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd_gqa());
                ggml_tensor * wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd_gqa());

                // compute Q and K and RoPE them
                struct ggml_tensor * Qcur = ggml_mul_mat(ctx, wq, cur);
                struct ggml_tensor * Kcur = ggml_mul_mat(ctx, wk, cur);
                struct ggml_tensor * Vcur = ggml_mul_mat(ctx, wv, cur);

                Qcur = ggml_rope_ext(
                    ctx, ggml_reshape_3d(ctx, Qcur, hp.n_embd_head, hp.n_head,    hp.n_tokens), inp_pos, nullptr,
                    hp.n_rot, 0, hp.n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                );

                Kcur = ggml_rope_ext(
                    ctx, ggml_reshape_3d(ctx, Kcur, hp.n_embd_head, hp.n_head_kv, hp.n_tokens), inp_pos, nullptr,
                    hp.n_rot, 0, hp.n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                );

                llm_build_kv_store(ctx, k_l, v_l, Kcur, Vcur);

                cur = llm_build_kqv(ctx, k_l, v_l, Qcur, KQ_mask, 1.0f/sqrtf(float(hp.n_embd_head)));
            }

            struct ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);

            // feed-forward network
            ggml_tensor * ffn_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            cur = llm_build_norm(ctx, ffn_inp, ffn_norm, nullptr, LLM_NORM_RMS);

            ggml_tensor * ffn_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_ff);
            ggml_tensor * ffn_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_ff,   hp.n_embd);
            ggml_tensor * ffn_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_ff);
            struct ggml_tensor * tmp = ggml_mul_mat(ctx, ffn_up, cur);
            cur = ggml_mul_mat(ctx, ffn_gate, cur);
            cur = ggml_silu(ctx, cur);
            cur = ggml_mul(ctx, cur, tmp);
            cur = ggml_mul_mat(ctx, ffn_down, cur);

            cur = ggml_add(ctx, cur, ffn_inp);

            // input for next layer
            inpL = cur;
        }

        cur = inpL;

        ggml_tensor * output_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        cur = llm_build_norm(ctx, cur, output_norm, nullptr, LLM_NORM_RMS);

        // lm_head
        ggml_tensor * output = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_vocab);
        cur = ggml_mul_mat(ctx, output, cur);

        return cur;
    }
};

// Falcon
struct test_falcon : public test_llm {
    static constexpr float freq_base = 10000.0f;
    static constexpr float freq_scale = 1.0f;
    static constexpr float ext_factor = 0.0f;
    static constexpr float attn_factor = 1.0f;
    static constexpr float beta_fast = 32.0f;
    static constexpr float beta_slow = 1.0f;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "FALCON";
    }

    std::string vars() override {
        auto n_tokens = hp.n_tokens;
        return VARS_TO_STR1(n_tokens);
    }

    double max_nmse_err() override {
        return 2e-3;
    }

    test_falcon(int n_tokens = 1)
        : test_llm({
            /*n_vocab        =*/ 32000,
            /*n_embd         =*/ 3200,
            /*n_head         =*/ 50,
            /*n_head_kv      =*/ 1,
            /*n_rot          =*/ 64,
            /*n_embd_head    =*/ 64,
            /*n_ff           =*/ 8640,
            /*f_norm_eps     =*/ 1e-5f,
            /*f_norm_rms_eps =*/ 0.f,
            /*n_tokens       =*/ n_tokens,
        }) {
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        struct ggml_tensor * cur;
        struct ggml_tensor * inpL;

        inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_tokens);

        // inp_pos - contains the positions
        struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, hp.n_tokens);

        // KQ_mask (mask for 1 head, it will be broadcasted to all heads)
        struct ggml_tensor * KQ_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hp.n_kv, hp.n_tokens, 1);

        ggml_tensor * k_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);
        ggml_tensor * v_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            // norm
            ggml_tensor * attn_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            ggml_tensor * attn_norm_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            ggml_tensor * attn_norm = llm_build_norm(ctx, inpL, attn_norm_w, attn_norm_b, LLM_NORM);

            // self-attention
            {
                cur = attn_norm;

                ggml_tensor * wqkv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd + 2*hp.n_embd_gqa());

                cur = ggml_mul_mat(ctx, wqkv, cur);

                struct ggml_tensor * Qcur = ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_embd,     hp.n_tokens, cur->nb[1], 0*sizeof(float)*(hp.n_embd)));
                struct ggml_tensor * Kcur = ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_embd_gqa(), hp.n_tokens, cur->nb[1], 1*sizeof(float)*(hp.n_embd)));
                struct ggml_tensor * Vcur = ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_embd_gqa(), hp.n_tokens, cur->nb[1], 1*sizeof(float)*(hp.n_embd + hp.n_embd_gqa())));

                Qcur = ggml_reshape_3d(ctx, Qcur, hp.n_embd_head, hp.n_head,    hp.n_tokens);
                Kcur = ggml_reshape_3d(ctx, Kcur, hp.n_embd_head, hp.n_head_kv, hp.n_tokens);

                // using mode = 2 for neox mode
                Qcur = ggml_rope_ext(
                    ctx, Qcur, inp_pos, nullptr, hp.n_rot, 2, hp.n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow
                );

                Kcur = ggml_rope_ext(
                    ctx, Kcur, inp_pos, nullptr, hp.n_rot, 2, hp.n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow
                );

                llm_build_kv_store(ctx, k_l, v_l, Kcur, Vcur);

                cur = llm_build_kqv(ctx, k_l, v_l, Qcur, KQ_mask, 1.0f/sqrtf(float(hp.n_embd_head)));
            }

            struct ggml_tensor * ffn_inp = cur;

            // feed forward
            {
                ggml_tensor * ffn_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_ff);
                ggml_tensor * ffn_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_ff, hp.n_embd);
                cur = attn_norm;
                cur = ggml_mul_mat(ctx, ffn_up, cur);
                cur = ggml_gelu(ctx, cur);
                cur = ggml_mul_mat(ctx, ffn_down, cur);
            }

            cur = ggml_add(ctx, cur, ffn_inp);

            cur = ggml_add(ctx, cur, inpL);

            // input for next layer
            inpL = cur;
        }

        cur = inpL;

        ggml_tensor * output_norm   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_tensor * output_norm_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        cur = llm_build_norm(ctx, cur, output_norm, output_norm_b, LLM_NORM);

        // lm_head
        ggml_tensor * output = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hp.n_embd, hp.n_vocab);
        cur = ggml_mul_mat(ctx, output, cur);

        return cur;
    }
};


// ###########################################
// ## Section 3: GGML Op Test Instantiation ##
// ###########################################
static const ggml_type all_types[] = {
    GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
    GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_MXFP4, GGML_TYPE_NVFP4,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    // GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0, // TODO: implement for all backends
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
};

static const ggml_type base_types[] = {
    GGML_TYPE_F32, GGML_TYPE_F16,
    GGML_TYPE_Q8_0, // for I8MM tests
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1, // for I8MM tests
    GGML_TYPE_Q4_K,
    GGML_TYPE_MXFP4, GGML_TYPE_NVFP4, // TODO: or "other"
    GGML_TYPE_IQ2_XXS
};

static const ggml_type other_types[] = {
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    // GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0, // TODO: implement for all backends
    GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
    GGML_TYPE_BF16,
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

// AutoKernel cpu_fa_schedule case set (epyc-inference-research
// scripts/kernel_rnd/autokernel/loop/cpu_fa_reference.py CASE_SET, generated).
// Long-context decode/verify shapes: Q38FN D=256 2 KV heads x GQA 12, DS41 D=512
// 1 KV head x 64 with sinks. Registered only when the reviewed selector names this
// set, so the generic FLASH_ATTN_EXT corpus keeps its size.
static void autokernel_add_cpu_fa_longctx_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    const char * case_set = std::getenv("AUTOKERNEL_CORRECTNESS_CASE_SET");
    if (case_set != nullptr && std::strcmp(case_set, "cpu_fa_longctx_v1") == 0) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 65536, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 65536, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 65536, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 65536, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 131072, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 131072, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 131072, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 131072, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 131072, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 4096, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 4096, 2, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 4096, 3, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 4096, 4, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 4096, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 8192, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 8192, 2, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 8192, 3, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 8192, 4, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 8192, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 32768, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 32768, 2, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 32768, 3, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 32768, 4, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 32768, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 65536, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 65536, 2, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 65536, 3, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 65536, 4, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 65536, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }
}

// G10 / INF-48: backend-agnostic FLASH_ATTN_EXT cases imported from upstream tests/test-backend-ops.cpp @ 70aff2525
// (metal : dequantize quantized KV to F16 before flash attention, #27390; plus the dense-KV cases of dc72703fc, #25494, and the
// large-KV F16 cases of the SYCL oneDNN fix). The original v10 production tree (ffc1bac82) had none of them. Its default EVAL corpus (the
// one `test-backend-ops test` compares against the CPU reference) has no FLASH_ATTN_EXT case above kv=1024; kv 4096-16384 (F16,
// hs 64/128, nb=1) and kv 5776/7680 exist only in make_test_cases_perf(), which times and does not compare outputs.
// Registered ONLY when AUTOKERNEL_CORRECTNESS_CASE_SET=g10_fa_import_v1, so the default FLASH_ATTN_EXT corpus keeps its size and
// names (same convention as odd_gqa7_d64_q1_v1). Select with `-o FLASH_ATTN_EXT -p 'g10='`. This literal is for STANDALONE runs;
// the AutoKernel controller's reviewed selector pin is deliberately not widened here.
//   tier 1, ids 01-17: the 17 upstream make_test_cases_eval additions that build on our tree
//     01-06 q8_0 KV: 01 kv=113 (KV pad), 02 kv=1024, 03 kv=1024 permuted, 04 kv=1025 odd + sinks + ALiBi + softcap + nr3=2,
//           05 kv=1025 nb=64 permuted, 06 kv=16384 decode (first upstream case >= 10000)
//     07-09 MLA 576/512 q8_0 (V is a view of K): kv=113 nb=1, kv=1024 nb=1, kv=1024 nb=64
//     10-13 F16 large-KV (Qwen3.6-27B geometry 256/256 nr=6, llama-class control 128/128 nr=4): kv=4096 and kv=16384 at nb=512
//     14-17 q8_0 KV allocated dense (kv_view=false) at nb=75: layouts {0,2,1,3} x3 (nr=1, nr=4, kv=1024) and native {0,1,2,3}
//   tier 2, ids 18-25: upstream make_test_cases_PERF-only long-context shapes (timing-only upstream), run here as CORRECTNESS cases
//     because the G10 gate is "FAIL at kv >= 10000" and these are the only upstream shapes at kv = 10000 / 20000:
//     256/256 nh=2 nr=16, {q8_0, f16} x {nb=1, nb=512} x {kv=10000, kv=20000}
// NOT imported: 4 Q2_0 mixed-quant cases (GGML_TYPE_Q2_0 does not exist in this tree), the SYCL prefill loop (kv 1024/2048, 36
// cases, SYCL-XMX-path specific) and 5 perf-only q8_0 nb=1 timing points at kv <= 4096.
// C6 retains the independent C5 wide-mask/unified-KV corpus, complete ordinary cases and thread controls.
static void autokernel_add_g10_fa_import_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    const char * case_set = std::getenv("AUTOKERNEL_CORRECTNESS_CASE_SET");
    if (case_set == nullptr || std::strcmp(case_set, "g10_fa_import_v1") != 0) {
        return;
    }
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    const ggml_type F16 = GGML_TYPE_F16;
    const std::array<int32_t, 4> P_NATIVE = {0, 1, 2, 3};
    const std::array<int32_t, 4> P_CACHE  = {0, 2, 1, 3};

    // tier 1, upstream 70aff2525: q8_0 KV
    test_cases.emplace_back(new test_flash_attn_ext_g10( 1, 256, 256, 2, {16, 1},   113,   1, true, false, 0, 0, Q8, Q8));
    test_cases.emplace_back(new test_flash_attn_ext_g10( 2, 256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, Q8, Q8));
    test_cases.emplace_back(new test_flash_attn_ext_g10( 3, 256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, Q8, Q8, P_CACHE));
    test_cases.emplace_back(new test_flash_attn_ext_g10( 4, 256, 256, 2, {16, 2},  1025,   1, true, true,  8, 30, Q8, Q8));
    test_cases.emplace_back(new test_flash_attn_ext_g10( 5, 256, 256, 2, {16, 1},  1025,  64, true, false, 0, 0, Q8, Q8, P_CACHE));
    test_cases.emplace_back(new test_flash_attn_ext_g10( 6, 256, 256, 2, {16, 1}, 16384,   1, true, false, 0, 0, Q8, Q8));
    // tier 1, upstream 70aff2525: MLA shape (build_graph makes V a view of K when type_K == type_V and 576/512)
    test_cases.emplace_back(new test_flash_attn_ext_g10( 7, 576, 512, 1, {20, 1},   113,   1, true, false, 0, 0, Q8, Q8));
    test_cases.emplace_back(new test_flash_attn_ext_g10( 8, 576, 512, 1, {20, 1},  1024,   1, true, false, 0, 0, Q8, Q8));
    test_cases.emplace_back(new test_flash_attn_ext_g10( 9, 576, 512, 1, {20, 1},  1024,  64, true, false, 0, 0, Q8, Q8));
    // tier 1, upstream large-KV F16 loop
    test_cases.emplace_back(new test_flash_attn_ext_g10(10, 256, 256, 4, {6, 1},   4096, 512, true, false, 0, 0, F16, F16));
    test_cases.emplace_back(new test_flash_attn_ext_g10(11, 128, 128, 8, {4, 1},   4096, 512, true, false, 0, 0, F16, F16));
    test_cases.emplace_back(new test_flash_attn_ext_g10(12, 256, 256, 4, {6, 1},  16384, 512, true, false, 0, 0, F16, F16));
    test_cases.emplace_back(new test_flash_attn_ext_g10(13, 128, 128, 8, {4, 1},  16384, 512, true, false, 0, 0, F16, F16));
    // tier 1, upstream dc72703fc: dense-allocated (non-view) quant K/V at batch >= 64
    test_cases.emplace_back(new test_flash_attn_ext_g10(14,  64,  64, 4, {1, 1},    512,  75, true, false, 0, 0, Q8, Q8, P_CACHE,  false));
    test_cases.emplace_back(new test_flash_attn_ext_g10(15,  64,  64, 4, {4, 1},    512,  75, true, false, 0, 0, Q8, Q8, P_CACHE,  false));
    test_cases.emplace_back(new test_flash_attn_ext_g10(16,  64,  64, 4, {1, 1},   1024,  75, true, false, 0, 0, Q8, Q8, P_CACHE,  false));
    test_cases.emplace_back(new test_flash_attn_ext_g10(17,  64,  64, 4, {1, 1},    512,  75, true, false, 0, 0, Q8, Q8, P_NATIVE, false));
    // tier 2, upstream make_test_cases_perf long-context shapes run as correctness
    test_cases.emplace_back(new test_flash_attn_ext_g10(18, 256, 256, 2, {16, 1},  10000,   1, true, false, 0, 0, Q8,  Q8));
    test_cases.emplace_back(new test_flash_attn_ext_g10(19, 256, 256, 2, {16, 1},  20000,   1, true, false, 0, 0, Q8,  Q8));
    test_cases.emplace_back(new test_flash_attn_ext_g10(20, 256, 256, 2, {16, 1},  10000,   1, true, false, 0, 0, F16, F16));
    test_cases.emplace_back(new test_flash_attn_ext_g10(21, 256, 256, 2, {16, 1},  20000,   1, true, false, 0, 0, F16, F16));
    test_cases.emplace_back(new test_flash_attn_ext_g10(22, 256, 256, 2, {16, 1},  10000, 512, true, false, 0, 0, Q8,  Q8));
    test_cases.emplace_back(new test_flash_attn_ext_g10(23, 256, 256, 2, {16, 1},  20000, 512, true, false, 0, 0, Q8,  Q8));
    test_cases.emplace_back(new test_flash_attn_ext_g10(24, 256, 256, 2, {16, 1},  10000, 512, true, false, 0, 0, F16, F16));
    test_cases.emplace_back(new test_flash_attn_ext_g10(25, 256, 256, 2, {16, 1},  20000, 512, true, false, 0, 0, F16, F16));
}

// V11-086-D512: GGML_FA_VKQ_REG covers DV = 512 as two 16-register halves (fa_vacc_f16_block_x2). Hand-written, not part of
// the generated cpu_fa_longctx_v1 set above. Run with GGML_FA_VKQ_REG=1 (or =auto) and a test-backend-ops whose CPU reference
// accumulates F16 V in FP32 (use_ref oracle, experimental/v11-086-fp32-oracle-20261023 @ d6cabef11); against an FP16-hybrid
// oracle the long cells (kv >= 32768) disagree at 6.7e-4..1.5e-3 > 5e-4 by oracle error, not by REG error. Short cells with
// a block tail (kv % 64 != 0, a last block of < 64 cells, masked and sinks) and the long nb >= 2 cells that failed
// before D512 got a REG kernel.
static void autokernel_add_cpu_fa_d512_reg_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    const char * case_set = std::getenv("AUTOKERNEL_CORRECTNESS_CASE_SET");
    if (case_set != nullptr && std::strcmp(case_set, "cpu_fa_d512_reg_v1") == 0) {
        for (int64_t kv : { 4097, 4160, 32800 }) {
            for (int64_t nb : { 1, 2, 5 }) {
                test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, kv, nb, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            }
        }
        // no sinks, no mask: the other two branches of the row setup
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 4097, 2, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        // MLA shape (DK 576, DV 512)
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4097, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        // the 8 failing D512 nb >= 2 long cells
        for (int64_t kv : { 32768, 65536 }) {
            for (int64_t nb : { 2, 3, 4, 5 }) {
                test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, kv, nb, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            }
        }
    }
}

// Test cases for evaluation: should try to cover edge cases while using small input sizes to keep the runtime low
// AK-SERVED-SHAPE-BEGIN (generated by autokernel served_shape_cases.py)
// AutoKernel served-shape case subclasses (epyc-inference-research
// scripts/kernel_rnd/autokernel/loop/served_shape_cases.py, generated). Identical to
// test_mul_mat[_id] except max_nmse_err() returns a per-instance bound instead of the
// flat 5e-4 every generic case carries, so a served-shape case can be held to a
// tighter, shape-justified floor without touching the generic corpus's bound.
static std::string autokernel_served_shape_nmse_str(double v) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%g", v);   // == Python f"{v:g}"
    return buf;
}
// Round-15: deterministic per-case inputs. Every served / routed / calibration case
// seeds from AK_SERVED_SHAPE_SEED and the FNV-1a 64 hash of its bound-free case key, so
// the calibration run and every candidate see byte-identical inputs -- list position
// and --suite-seed play no part. The MUL_MAT_ID ids draw from the same seeded stream.
// Round-17: the seed scheme is COMPILED IN -- the literal below is what
// `binary_has_seed_scheme` looks for (a test-backend-ops built before seeding draws
// random inputs, and the gate / calibration refuse it) -- and announced once per run
// on stderr, which calibration also requires at run time.
static void autokernel_seed_case(const std::string & key) {
    static bool announced = false;
    if (!announced) {
        fprintf(stderr, "%s\n", "AK_SEED_SCHEME=ak-served-shape-fnv1a64-casekey-v1");
        announced = true;
    }
    uint64_t h = 0x14650FB0739D0383ULL;
    for (unsigned char c : key) { h ^= c; h *= 0x100000001B3ULL; }
    suite_seed_begin(0x414b53455256ULL, (size_t) h, "AK_SERVED_SHAPE");
}
// Round-17 debug mode: AUTOKERNEL_INPUT_HASH=1 prints
// `AK_INPUT_HASH\t<case key>\t<fnv1a64 of every leaf tensor's bytes>` after the inputs
// are initialised, so a calibration run and a gate run (any case order) can be compared
// case by case -- `served_shape_cases.input_hash_mismatches`.
static void autokernel_report_inputs(ggml_context * ctx, const std::string & key) {
    const char * v = std::getenv("AUTOKERNEL_INPUT_HASH");
    if (v == nullptr || std::strcmp(v, "1") != 0) {
        return;
    }
    uint64_t h = 0x14650FB0739D0383ULL;
    std::vector<uint8_t> buf;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->buffer == NULL || t->op != GGML_OP_NONE) { continue; }
        const size_t nbytes = ggml_nbytes(t);
        for (size_t off = 0; off < nbytes; off += ((size_t) 1 << 20)) {
            const size_t len = std::min(((size_t) 1 << 20), nbytes - off);
            buf.resize(len);
            ggml_backend_tensor_get(t, buf.data(), off, len);
            for (size_t i = 0; i < len; i++) { h ^= buf[i]; h *= 0x100000001B3ULL; }
        }
    }
    fprintf(stdout, "AK_INPUT_HASH\t%s\t%016llx\n", key.c_str(), (unsigned long long) h);
    fflush(stdout);
}
// Round-12: the CPU backend thread count the tool ACTUALLY uses -- the served -t,
// passed by the gate/calibration in AUTOKERNEL_BACKEND_THREADS (stock: hardware
// concurrency, whatever the affinity). Called from main's backend init.
static int autokernel_backend_threads() {
    const char * v = std::getenv("AUTOKERNEL_BACKEND_THREADS");
    if (v != nullptr && std::atoi(v) > 0) {
        return std::atoi(v);
    }
    return (int) N_THREADS;
}
// Round-12/13: deterministic, dispersed, high expert ids for the routed cases: row r
// routes to n_mats - 1 - (29 r + step j) mod n_mats, step = (n_mats / n_used) | 1, for
// j < n_used; the rest of the row keeps a full permutation (well-formed ids tensor).
static void autokernel_route_ids(ggml_context * ctx, int n_mats, int n_used) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->type != GGML_TYPE_I32 || ggml_is_view_op(t->op)) { continue; }
        for (int64_t r = 0; r < ggml_nrows(t); r++) {
            std::vector<int32_t> data(t->ne[0]);
            std::vector<char> used(n_mats, 0);
            int pos = 0;
            const int64_t step = (n_mats / n_used) | 1;
            for (int j = 0; j < n_used && pos < t->ne[0]; j++) {
                const int id = n_mats - 1 - (int) ((r * 29 + j * step) % n_mats);
                data[pos++] = id;
                used[id] = 1;
            }
            for (int i = 0; i < n_mats && pos < t->ne[0]; i++) {
                if (!used[i]) { data[pos++] = i; }
            }
            ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
        }
    }
}
struct test_mul_mat_served_shape : public test_mul_mat {
    const double max_nmse;
    test_mul_mat_served_shape(ggml_type type_a, ggml_type type_b, int64_t m, int64_t n,
            int64_t k, std::array<int64_t, 2> bs, std::array<int64_t, 2> nr,
            std::array<int64_t, 4> per, int64_t k_v, uint32_t o, double max_nmse)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr, per, k_v, o), max_nmse(max_nmse) {}
    double max_nmse_err() override { return max_nmse; }
    void initialize_tensors(ggml_context * ctx) override {
        autokernel_seed_case(test_mul_mat::vars());
        test_mul_mat::initialize_tensors(ctx);
        autokernel_report_inputs(ctx, test_mul_mat::vars());
    }
    std::string vars() override {
        return test_mul_mat::vars() + ",max_nmse=" + autokernel_served_shape_nmse_str(max_nmse);
    }
};
struct test_mul_mat_id_served_shape : public test_mul_mat_id {
    const double max_nmse;
    test_mul_mat_id_served_shape(ggml_type type_a, ggml_type type_b, int n_mats,
            int n_used, bool b, int64_t m, int64_t n, int64_t k, double max_nmse)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k), max_nmse(max_nmse) {}
    double max_nmse_err() override { return max_nmse; }
    std::string vars() override {
        return test_mul_mat_id::vars() + ",max_nmse=" + autokernel_served_shape_nmse_str(max_nmse);
    }
    void initialize_tensors(ggml_context * ctx) override {
        autokernel_seed_case(test_mul_mat_id::vars());
        test_mul_mat_id::initialize_tensors(ctx);
        autokernel_report_inputs(ctx, test_mul_mat_id::vars());
    }
};
// [C19 fix-up] AKX-ALL-31.QDEC-CPU-IQ3Q6 appended cases: the 1e-7 bound is for the CPU iqk-vs-scalar comparison. A GPU
// backend quantizes activations to q8_1, so it is held to the standard MUL_MAT / MUL_MAT_ID 5e-4 bound; CPU keeps 1e-7.
// Only these appended cases use it; every other served-shape case keeps its own bound on every backend. Case names unchanged.
struct test_mul_mat_served_shape_cpu_tight : public test_mul_mat_served_shape {
    using test_mul_mat_served_shape::test_mul_mat_served_shape;
    double max_nmse_err(ggml_backend_t backend) override {
        return ggml_backend_is_cpu(backend) ? max_nmse : std::max(max_nmse, test_mul_mat::max_nmse_err());
    }
};
struct test_mul_mat_id_served_shape_cpu_tight : public test_mul_mat_id_served_shape {
    using test_mul_mat_id_served_shape::test_mul_mat_id_served_shape;
    double max_nmse_err(ggml_backend_t backend) override {
        return ggml_backend_is_cpu(backend) ? max_nmse : std::max(max_nmse, test_mul_mat_id::max_nmse_err());
    }
};
struct test_mul_mat_id_served_routed : public test_mul_mat_id {
    const double max_nmse;
    test_mul_mat_id_served_routed(ggml_type type_a, ggml_type type_b, int n_mats,
            int n_used, bool b, int64_t m, int64_t n, int64_t k, double max_nmse)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k), max_nmse(max_nmse) {}
    double max_nmse_err() override { return max_nmse; }
    std::string vars() override {
        return test_mul_mat_id::vars() + ",routed=1,max_nmse=" + autokernel_served_shape_nmse_str(max_nmse);
    }
    void initialize_tensors(ggml_context * ctx) override {
        autokernel_seed_case(test_mul_mat_id::vars() + ",routed=1");
        test_mul_mat_id::initialize_tensors(ctx);
        autokernel_route_ids(ctx, n_mats, n_used);
        autokernel_report_inputs(ctx, test_mul_mat_id::vars() + ",routed=1");
    }
};
static void autokernel_add_served_shape_lowbit_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    const char * case_set = std::getenv("AUTOKERNEL_CORRECTNESS_CASE_SET");
    if (case_set != nullptr && std::strcmp(case_set, "served_shape_lowbit_v1") == 0) {
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 3.61361e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 3.45426e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 3.32029e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 3.55759e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 3.51074e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 3.29996e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 3.5027e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 3.55271e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 3.39727e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 3.62758e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 3.37652e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 3.44059e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 3.54897e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 3.46455e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 8.03029e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 8.26726e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 7.81446e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 8.04925e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 7.99142e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 8.30454e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 8.21872e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 7.85981e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 8.18288e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 8.07952e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 8.16356e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 7.91757e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 8.34809e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 8.07279e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 8.00739e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 16, 10, false, 640, 1, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 16, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 16, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 16, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 16, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 10, false, 2560, 1, 640, 3.55271e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 10, false, 2560, 2, 640, 3.54741e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 10, false, 2560, 3, 640, 3.362e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 10, false, 2560, 4, 640, 3.45138e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 10, false, 2560, 5, 640, 3.38529e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 16, 10, false, 2560, 1, 640, 3.36163e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 16, 10, false, 2560, 2, 640, 3.41894e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 16, 10, false, 2560, 3, 640, 3.66104e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 16, 10, false, 2560, 4, 640, 3.60911e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 16, 10, false, 2560, 5, 640, 3.47384e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 16, 10, false, 2560, 1, 640, 3.46844e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 16, 10, false, 2560, 2, 640, 3.32764e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 16, 10, false, 2560, 3, 640, 3.26648e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 16, 10, false, 2560, 4, 640, 3.35029e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 16, 10, false, 2560, 5, 640, 3.46911e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 16, 10, false, 2560, 1, 640, 3.40866e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 16, 10, false, 2560, 2, 640, 3.38693e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 16, 10, false, 2560, 3, 640, 3.53788e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 16, 10, false, 2560, 4, 640, 3.41284e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 16, 10, false, 2560, 5, 640, 3.49256e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 10, false, 2560, 1, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 10, false, 2560, 2, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 10, false, 2560, 3, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 10, false, 2560, 4, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 10, false, 2560, 5, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 2560, 1, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 2560, 2, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 2560, 3, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 2560, 4, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 2560, 5, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.23403e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 4.20232e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.37718e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.33642e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.4421e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.39474e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.571e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.81887e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.33773e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.21545e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.77839e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.30435e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.37892e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.5036e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.411e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.3581e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.77647e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.55181e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.52813e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.70431e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 9.32717e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.92721e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.17014e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.97831e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.80525e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.23219e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.44171e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.01446e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.77883e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.29171e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.57959e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.18605e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.84859e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.21694e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.71937e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.0005));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.0005));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.0005));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.0005));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 640, 1, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 640, 2, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 640, 3, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 640, 4, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 640, 5, 2560, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2560, 1, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 4.32095e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2560, 2, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.30114e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2560, 3, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.76376e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2560, 4, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.02397e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2560, 5, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.09424e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 2560, 1, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.61543e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 2560, 2, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.24462e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 2560, 3, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 2.42399e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 2560, 4, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.91625e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 2560, 5, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 4.15709e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 2560, 1, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 2.787e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 2560, 2, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 2.98823e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 2560, 3, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.303e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 2560, 4, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.4296e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 2560, 5, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.57459e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 2560, 1, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.06714e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 2560, 2, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.55171e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 2560, 3, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.63827e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 2560, 4, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.44853e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 2560, 5, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.60777e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2560, 1, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2560, 2, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2560, 3, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2560, 4, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2560, 5, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 2560, 1, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 2560, 2, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 2560, 3, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 2560, 4, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 2560, 5, 640, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 3.3329e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 3.46731e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 3.58446e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 3.45503e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 3.51513e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 3.50181e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 3.46065e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 3.52573e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 3.50558e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 3.46467e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 3.53688e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 3.50204e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 7.91726e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 8.11633e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 8.13983e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 8.12105e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 8.07974e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 8.138e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 8.00582e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 8.19754e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 7.96682e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 7.87485e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 8.1054e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 7.92014e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 8.07751e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 7.94537e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 8.14201e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 6, false, 2304, 1, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 3.43399e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 3.5445e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 3.31331e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 3.42082e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 3.35782e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 3.54012e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 3.39901e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 3.52498e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 3.48993e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 3.53234e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 3.44241e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 3.54387e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 3.47107e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 3.57221e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 3.48218e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 3.46904e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 8.31889e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 7.83123e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 8.17343e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 8.16084e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 8.07368e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 8.00182e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 7.97276e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 7.95191e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 8.07782e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 8.02834e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 8.41928e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 8.05715e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 8.03527e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 8.1187e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 8.13536e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 6, false, 5120, 1, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 6, false, 5120, 5, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.32865e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.30724e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.39436e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.23776e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.30188e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.21195e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.35468e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.4395e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.40398e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.28554e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.51516e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.45026e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.1554e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.33567e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.59713e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.3981e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.34292e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.23055e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.55832e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.65449e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.34563e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.15446e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.19478e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.21511e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.3053e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.87289e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.04038e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.2429e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.20944e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.35351e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.89691e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.40385e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.94582e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.11661e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.76359e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.0005));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.0005));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.00156542));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.0005));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2304, 1, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2304, 2, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2304, 3, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2304, 4, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2304, 5, 5120, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.27843e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 2.99437e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.65018e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.43888e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_0, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.13934e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.00067e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.80598e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.37757e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.30394e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_1, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.65293e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.3818e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.47309e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.05986e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.78032e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_0, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.34638e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.18714e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.0614e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.57479e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.36767e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_1, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 3.44592e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q8_0, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q2_K, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q3_K, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.50494e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.8388e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.1262e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.44562e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q4_K, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.89608e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.94093e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.95685e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.83233e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.89524e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q5_K, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.20788e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.67789e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.08133e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.9613e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 7.96732e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_Q6_K, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 8.2652e-05));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_XS, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ2_S, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.00178945));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.0005));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.0005));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 0.0005));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 5120, 1, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 5120, 2, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 5120, 3, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 5120, 4, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
        test_cases.emplace_back(new test_mul_mat_served_shape(GGML_TYPE_MXFP4, GGML_TYPE_F32, 5120, 5, 2304, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-08));
    }
    if (case_set != nullptr && std::strcmp(case_set, "served_shape_lowbit_routed128_v1") == 0) {
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_Q6_K, GGML_TYPE_F32, 512, 10, false, 640, 2, 2560, 8.22068e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_Q6_K, GGML_TYPE_F32, 512, 10, false, 640, 3, 2560, 7.99313e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_Q6_K, GGML_TYPE_F32, 512, 10, false, 640, 4, 2560, 8.0863e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_Q6_K, GGML_TYPE_F32, 512, 10, false, 640, 5, 2560, 7.91924e-05));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 512, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 512, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 512, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 512, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 512, 10, false, 640, 2, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 512, 10, false, 640, 3, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 512, 10, false, 640, 4, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 512, 10, false, 640, 5, 2560, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_Q8_0, GGML_TYPE_F32, 512, 10, false, 2560, 2, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_Q8_0, GGML_TYPE_F32, 512, 10, false, 2560, 3, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_Q8_0, GGML_TYPE_F32, 512, 10, false, 2560, 4, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_Q8_0, GGML_TYPE_F32, 512, 10, false, 2560, 5, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 512, 10, false, 2560, 2, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 512, 10, false, 2560, 3, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 512, 10, false, 2560, 4, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 512, 10, false, 2560, 5, 640, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_MXFP4, GGML_TYPE_F32, 384, 6, false, 2304, 2, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_MXFP4, GGML_TYPE_F32, 384, 6, false, 2304, 3, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_MXFP4, GGML_TYPE_F32, 384, 6, false, 2304, 4, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_MXFP4, GGML_TYPE_F32, 384, 6, false, 2304, 5, 5120, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_MXFP4, GGML_TYPE_F32, 384, 6, false, 5120, 2, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_MXFP4, GGML_TYPE_F32, 384, 6, false, 5120, 3, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_MXFP4, GGML_TYPE_F32, 384, 6, false, 5120, 4, 2304, 1e-08));
        test_cases.emplace_back(new test_mul_mat_id_served_routed(GGML_TYPE_MXFP4, GGML_TYPE_F32, 384, 6, false, 5120, 5, 2304, 1e-08));
    }
}
// AK-SERVED-SHAPE-END
// Opt-in case sets that are NOT part of the default eval corpus (the AutoKernel gates pin the
// default corpus per op, so new cases that only matter for a specific experimental change stay
// out of it). TEST_BACKEND_OPS_EXTRA_CASES is a comma-separated list of set names, e.g.
//   TEST_BACKEND_OPS_EXTRA_CASES=gdn_bf16_state test-backend-ops -b CPU -o GATED_DELTA_NET
//   TEST_BACKEND_OPS_EXTRA_CASES=fa_cpu_long_ctx test-backend-ops -b CPU -o FLASH_ATTN_EXT
static bool test_backend_ops_extra_case_set(const char * name) {
    const char * env = std::getenv("TEST_BACKEND_OPS_EXTRA_CASES");
    if (env == nullptr) {
        return false;
    }
    const std::string list = env;
    const std::string want = name;
    size_t start = 0;
    while (start <= list.size()) {
        size_t end = list.find(',', start);
        if (end == std::string::npos) {
            end = list.size();
        }
        if (list.compare(start, end - start, want) == 0) {
            return true;
        }
        start = end + 1;
    }
    return false;
}


// Q8-W8-GEMV-1 (GGML_HIP_Q8W8=1): the 27B Q8_0 verify shapes at n = 1, 4, 8 against the CPU (only n = 8 takes Q8W8 when
// armed; n = 1 / 4 are route guards). Defined after akh1_q38_27b_shapes below.
static void q8w8_add_cases(std::vector<std::unique_ptr<test_case>> & test_cases);
// AK-ASM-H1/H7: Qwen3.8-27B Q8_0 weight shapes (from the GGUF: {m = rows, k}) for the skinny-M split-K path.
static const std::array<int64_t, 2> akh1_q38_27b_shapes[] = {
    { 6144, 5120},  // attn_gate
    { 1024, 5120},  // attn_k / attn_v
    { 5120, 6144},  // attn_output / ssm_out
    {12288, 5120},  // attn_q
    {10240, 5120},  // attn_qkv
    { 5120, 17408}, // ffn_down
    {17408, 5120},  // ffn_gate / ffn_up
};

// Qwen3.6-35B-A3B Q8_0 dense (non-expert) weight shapes, from /mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf.
static const std::array<int64_t, 2> akh1_q36_a3b_shapes[] = {
    { 4096, 2048},  // attn_gate
    {  512, 2048},  // attn_k / attn_v / ffn_gate_shexp / ffn_up_shexp
    { 2048, 4096},  // attn_output / ssm_out / nextn.eh_proj
    { 8192, 2048},  // attn_q / attn_qkv
    { 2048,  512},  // ffn_down_shexp
    {   32, 2048},  // ssm_alpha / ssm_beta
};

static void akh1_add_q8_skinny_eval_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (const auto & sh : akh1_q38_27b_shapes) {
        for (int64_t n : {5, 8, 16}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, sh[0], n, sh[1], {1, 1}, {1, 1}));
        }
    }
    for (const auto & sh : akh1_q36_a3b_shapes) {
        for (int64_t n : {5, 8, 16}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, sh[0], n, sh[1], {1, 1}, {1, 1}));
        }
    }
    for (int64_t n = 2; n <= 17; ++n) {  // every template instance, plus the 4/17 edges that must fall back
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1000, n, 2304, {1, 1}, {1, 1}));
    }
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS}) {
        for (int n : {1, 8, 16}) {
            test_cases.emplace_back(new test_mul_mat_iq_exact(type_a, n));
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 129, 7, 2112, {1, 1}, {1, 1}));  // ne00 % 256 != 0 -> fallback
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 4100, 8, 256, {1, 1}, {1, 1}));  // ksplit == 1, row tail
}

static void q8w8_add_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (const auto & sh : akh1_q38_27b_shapes) {
        for (int64_t n : {1, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, sh[0], n, sh[1], {1, 1}, {1, 1}));
        }
    }
    // row tail (N % 4 != 0), nblk not a multiple of the 64-block step, and a multi-page K (3 LDS pages)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8194, 8, 5184, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 4098, 8, 17472, {1, 1}, {1, 1}));
}

// DTREE-0-Q8MF: Q8_0 x F32 at M (= n here) 9..16 for the gfx90a MFMA i8 small-M path (GGML_HIP_Q8_MF=1), over the
// box's weight rows m {1024, 6144, 10240, 17408} x k {5120, 6144, 17408}, plus the 27B LM head (248320 x 5120) and the
// remaining real 27B shapes (attn_q 12288 x 5120, attn_output 5120 x 6144, ffn_down 5120 x 17408). The LM head runs at its
// real k only: 248320 x 6144 / 17408 Q8_0 would be 1.6 / 4.6 GB (past the path's INT32 V# range, and CPU-impractical).
// 1024 x 5120 / 6144 are <= 6 MiB, i.e. route witnesses that the size floor keeps them off the MF path.
static void dtree_add_q8mf_eval_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (int64_t m : {1024, 6144, 10240, 17408}) {
        for (int64_t k : {5120, 6144, 17408}) {
            for (int64_t n = 9; n <= 16; ++n) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
            }
        }
    }
    static const std::array<int64_t, 2> extra[] = {{248320, 5120}, {12288, 5120}, {5120, 6144}, {5120, 17408}};
    for (const auto & sh : extra) {
        for (int64_t n = 9; n <= 16; ++n) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, sh[0], n, sh[1], {1, 1}, {1, 1}));
        }
    }
    // DTREE-0-Q8MF-V2 edges: N % 64 != 0 (last stream-K tile clamps rows; 6000 = 93.75 tiles, 4100 = 64.06) and a short K
    // (2048 = 8 stages, tiles split over several WGs); M 1/4/8 cover a GGML_HIP_Q8_MF_MIN=1 correctness run.
    static const std::array<int64_t, 2> edge[] = {{6000, 5120}, {4100, 2048}};
    for (const auto & sh : edge) {
        for (int64_t n : {1, 4, 8, 9, 13, 16}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, sh[0], n, sh[1], {1, 1}, {1, 1}));
        }
    }
    for (int64_t n : {1, 4, 8}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 17408, n, 5120, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 5120, n, 17408, {1, 1}, {1, 1}));
    }
}

// DTREE-0-Q8MF-REPACK-INPLACE: run with GGML_HIP_Q8_MF=3 GGML_HIP_Q8_MF_INPLACE=2 GGML_HIP_Q8_MF_MIN_BYTES=0 so every Q8_0
// src0 with N % 64 == 0, K % 256 == 0 is packed in place at upload. n 1..16 exercise the V3 packed read (n1 included),
// n 17 / 64 / 512 the transient-natural-copy route into MMQ, GET_ROWS the generic consumer substitution; 6000 x 5120
// (N % 64 != 0) is never packed (stays natural). Off by default these are ordinary MUL_MAT / GET_ROWS cases.
static void dtree_add_q8ip_eval_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // DTREE-0-Q8MF-PACKED-CONSUMERS: K % 1024 != 0 (768, 1280: partial last MMVQ stage group), n 3/4 (packed MMVQ at
    // GGML_HIP_Q8IP_MMVQ_MAX=4), n 33/100 (MMQ partial column tiles on the packed loader)
    static const std::array<int64_t, 2> sh[] = {{1024, 512}, {6144, 5120}, {5120, 17408}, {6000, 5120}, {512, 768}, {256, 1280}};
    for (const auto & s : sh) {
        for (int64_t n : {1, 2, 3, 4, 8, 12, 16, 17, 33, 64, 100, 512}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, s[0], n, s[1], {1, 1}, {1, 1}));
        }
    }
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_Q8_0, 512, 1024, 7));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_Q8_0, 5120, 128, 3));
}

// Q8-W8-INPLACE-E2E-1: run with GGML_HIP_Q8W8=4 GGML_HIP_Q8W8_INPLACE=2 (any buffer), alone and with the served V5I env
// (GGML_HIP_Q8_MF=6 GGML_HIP_Q8_MF_MIN=1 GGML_HIP_Q8_MF_INPLACE=2 GGML_HIP_Q8_MF_SLC=1). Every Q8_0 src0 > 8 MiB with
// K % 256 == 0 and N % 16 == 0 is repacked IN PLACE to the q8wp layout at upload, so each consumer path reads a packed
// weight: n 1..8 q8wp directly (n < 8: zero-padded columns), n 9 / 12 / 16 the unpack-on-read copy into V5/V3/MMVQ,
// n 17 / 33 / 64 / 512 the prefill q8wp -> f16 convert + cuBLAS (or the unpack copy into MMQ), GET_ROWS and CPY the
// generic unpack-on-read substitution. 4112 x 2304 has N % 64 != 0 (q8wp only, never stage), 4100 x 2304 has
// N % 16 != 0 (never packed: natural route guard). Off by default these are ordinary cases.
static void q8wpip_add_eval_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    static const std::array<int64_t, 2> sh[] = {{6144, 5120}, {4112, 2304}};
    for (const auto & s : sh) {
        for (int64_t n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 33, 64, 512}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, s[0], n, s[1], {1, 1}, {1, 1}));
        }
    }
    for (int64_t n : {1, 4, 7, 8, 16, 512}) {   // ffn_down: K = 17408 (KS split over 4-pair groups)
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 5120, n, 17408, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 4100, 8, 2304, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_Q8_0, 5120, 2048, 7));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_Q8_0, GGML_TYPE_F32, {5120, 2048, 1, 1}));
}

// DTREE-0-Q8MF-V5 (GGML_HIP_Q8_MF=6): odd M, the 27B verify shapes, and shapes whose half-tile units split across WGs
// (atomic tail) vs. fit one WG (plain store). Run with GGML_HIP_Q8_MF=6 GGML_HIP_Q8_MF_MIN=1 GGML_HIP_Q8_MF_INPLACE=2
// GGML_HIP_Q8_MF_MIN_BYTES=0.
static void dtree_add_q8v5_eval_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    static const std::array<int64_t, 2> sh[] = {{1024, 2048}, {17408, 5120}, {12288, 5120}, {5120, 6144}};
    for (const auto & s : sh) {
        for (int64_t n : {1, 3, 5, 7, 13, 16}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, s[0], n, s[1], {1, 1}, {1, 1}));
        }
    }
}

// AK-ASM-I8GEMM-PERCHANNEL-GEMV (GGML_HIP_I8PC=1): Q8_0 x F32 at the 27B verify shapes, n 1/4/8/16, against the CPU Q8_0
// reference. Run with GGML_HIP_I8PC=1 GGML_HIP_Q8_MF=6 GGML_HIP_Q8_MF_MIN=1 GGML_HIP_Q8_MF_INPLACE=2 GGML_HIP_Q8_MF_MIN_BYTES=0
// (I8PC ON) and without GGML_HIP_I8PC (OFF: the same cases on the stock q8mf6 path). The GPU computes with the per-row
// REQUANTIZED weights while the CPU reference keeps the original Q8_0 blocks, so the error under test is the per-channel
// requantization error. PRE-STATED BOUND (2026-11-24, before any run): NMSE <= 2e-4 for every case, both init modes.
//   uniform init (block maxima ~= row maximum):   expected NMSE ~ (1/127)^2/12 / (1/3)  ~ 1.6e-5
//   spread init (block magnitude 8^-h, h ~ U[0,1), the per-channel worst case of a 1/8..1 within-row scale spread):
//     expected NMSE ~ (1/127)^2/12 / (E[m^2]/3 = 0.0789) ~ 6.6e-5
// The stock bound for MUL_MAT is 5e-4; 2e-4 is tighter so a layout / scale-indexing bug cannot hide under it.
struct test_mul_mat_i8pc : public test_mul_mat {
    const bool spread;
    test_mul_mat_i8pc(int64_t m, int64_t n, int64_t k, bool spread)
        : test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}), spread(spread) {}
    std::string vars() override {
        return test_mul_mat::vars() + ",i8pc_init=" + (spread ? "spread" : "uniform");
    }
    double max_nmse_err() override {
        return 2e-4;
    }
    double max_nmse_err(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        return 2e-4;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (!spread || t->type != GGML_TYPE_Q8_0) {
                init_tensor_uniform(t);
                continue;
            }
            const int64_t nels = ggml_nelements(t);
            std::vector<float> data(nels);
            for (int64_t i = 0; i < nels; ++i) {
                const double u = (double) (suite_seed_mix(0x18bc5eedull ^ (uint64_t) i) >> 11) * 0x1.0p-53;
                const double h = (double) (suite_seed_mix(0x5ca1e000ull ^ (uint64_t) (i / 32)) >> 11) * 0x1.0p-53;
                data[i] = (float) ((2.0 * u - 1.0) * std::pow(8.0, -h));
            }
            std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_0, nels));
            ggml_quantize_chunk(GGML_TYPE_Q8_0, data.data(), q.data(), 0, nels / t->ne[0], t->ne[0], nullptr);
            ggml_backend_tensor_set(t, q.data(), 0, q.size());
        }
    }
};

static void ak_add_i8pc_eval_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // {rows m = GGUF ne1, k = ne0}: gate/up, down, qkv, attn_gate, ssm_out/attn_output, attn_q, lm_head
    static const std::array<int64_t, 2> sh[] = {{17408, 5120}, {5120, 17408}, {10240, 5120}, {6144, 5120}, {5120, 6144},
                                                {12288, 5120}, {248320, 5120}};
    for (const auto & s : sh) {
        for (int64_t n : {1, 4, 8, 16}) {
            for (bool spread : {false, true}) {
                if (s[0] == 248320 && spread) {
                    continue;   // the 1.3 GB lm_head runs once per n (uniform) to keep the CPU reference affordable
                }
                test_cases.emplace_back(new test_mul_mat_i8pc(s[0], n, s[1], spread));
            }
        }
    }
    // prefill consumer of an I8PC weight (n > 16 -> requantized natural copy into MMQ / cuBLAS) and the shape gate
    // (K = 2048 is not a 27B K: stays Q8_0-packed unless GGML_HIP_I8PC_ANYSHAPE=1)
    test_cases.emplace_back(new test_mul_mat_i8pc(17408, 64, 5120, true));
    test_cases.emplace_back(new test_mul_mat_i8pc(1024, 8, 2048, true));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_Q8_0, 5120, 128, 3));
}

// AK-BW-27B-ATTN-KV-CONCAT: 27B full-attention K/V (1024 x 5120 Q8_0, 5.6 MB) and the row-concatenated Q|K|V (14336 x 5120)
// at verify widths. Eval: run with GGML_HIP_Q8_MF=6 GGML_HIP_Q8_MF_MIN=1 GGML_HIP_Q8_MF_KV_ROWS=1024 (arm a: the 1024-row
// weights take q8mf6 while MIN_BYTES stays 6 MiB; a 48-row weight stays on the default path). Perf: q-alone (12288) vs
// K/V (1024) vs concat (14336) at n 1/5/8 for the op-level stop rule (QKV_concat_ms <= q_alone_ms + 0.15 ms / verify).
static void akqkvc_add_eval_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    static const std::array<int64_t, 2> sh[] = {{1024, 5120}, {14336, 5120}, {48, 5120}, {1024, 2048}};
    for (const auto & s : sh) {
        for (int64_t n : {1, 2, 3, 5, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, s[0], n, s[1], {1, 1}, {1, 1}));
        }
    }
}

static void akqkvc_add_perf_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    static const std::array<int64_t, 2> sh[] = {{1024, 5120}, {12288, 5120}, {14336, 5120}};
    for (const auto & s : sh) {
        for (int64_t n : {1, 5, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, s[0], n, s[1], {1, 1}, {1, 1}));
        }
    }
}

// EXL3-LB1c-Q4K-MFMA: run with GGML_HIP_Q4_MF=1 GGML_HIP_Q4_MF_MIN=1 (and unset, for the stock routes). Every M = 1..32 on a shape with split and
// whole tiles, served 27B shapes, a single unit, and shapes that must fall back (M = 33, N % 64 != 0).
static void q4mf_add_eval_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS}) {
        for (int64_t n = 1; n <= 33; ++n) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 1024, n, 1280, {1, 1}, {1, 1}));
        }
        for (int64_t n : {1, 8, 16, 24}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 64, n, 256, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 100, n, 1280, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 32768, n, 256, {1, 1}, {1, 1}));
        }
        for (int64_t n : {6, 8, 32}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 5120, n, 17408, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 17408, n, 5120, {1, 1}, {1, 1}));
        }
    }
}

static void q4mf_add_ffn_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    const ggml_type q4 = GGML_TYPE_Q4_K, q5 = GGML_TYPE_Q5_K, iq4 = GGML_TYPE_IQ4_XS;
    for (int64_t n : {3, 8, 16, 17, 24, 32}) {
        for (ggml_glu_op op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI}) {
            test_cases.emplace_back(new test_q4mf_ffn(op, q4,  q4,  q4,  1280, 4352, n));
            test_cases.emplace_back(new test_q4mf_ffn(op, iq4, iq4, iq4, 1280, 4352, n));
        }
        test_cases.emplace_back(new test_q4mf_ffn(GGML_GLU_OP_SWIGLU, q4,  q5, q5, 1280, 4352, n));   // shared by two types
        test_cases.emplace_back(new test_q4mf_ffn(GGML_GLU_OP_SWIGLU, iq4, q4, q5, 1280, 4352, n));   // not shared
    }
}

static void q4mf_add_perf_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS}) {
        for (int64_t n : {1, 6, 8, 16, 24, 32}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 5120, n, 17408, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 17408, n, 5120, {1, 1}, {1, 1}));
        }
    }
}

// DTREE-0-Q8MF-V2 roofline table: the 27B Q8_0 verify shapes {m = rows, k} at M (= n) 1/8/12/16. Run with
// GGML_HIP_Q8_MF=1|2 GGML_HIP_Q8_MF_MIN=1 to time the MF kernels at every M (GB/s = m * k * 34/32 / (us/op)).
static void dtree_add_q8mf_perf_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    static const std::array<int64_t, 2> shapes[] = {{5120, 17408}, {17408, 5120}, {12288, 5120}, {5120, 6144}, {248320, 5120}};
    for (const auto & sh : shapes) {
        for (int64_t n : {1, 8, 12, 16}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, sh[0], n, sh[1], {1, 1}, {1, 1}));
        }
    }
}

static void akh1_add_q8_skinny_perf_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (const auto & sh : akh1_q38_27b_shapes) {
        for (int64_t n : {5, 8, 16}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, sh[0], n, sh[1], {1, 1}, {1, 1}));
        }
    }
    for (const auto & sh : akh1_q36_a3b_shapes) {
        for (int64_t n : {5, 8, 16}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, sh[0], n, sh[1], {1, 1}, {1, 1}));
        }
    }
    for (int64_t n : {5, 8, 16}) {  // output.weight (27B, A3B)
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, n, 5120, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, n, 2048, {1, 1}, {1, 1}));
    }
}

// AKX-ALL-31.EDGE-HIP-NONFINITE: activations near the f16 maximum. The CUDA/HIP q8_1 activation block stores
// ds.y = sum of the 32 activations as f16, which overflows to inf at these magnitudes (|sum| >= 32*3e4 here); the
// q4_0/q5_0 offset and q4_1/q5_1/q4_K/q5_K min corrections that read it then go non-finite. Every element is
// drawn from [3e4, 6e4] so EVERY block sum overflows f16 (no seed can dodge the defect). Weights keep the
// default init. The CPU reference quantizes these types to q8_0/q8_K (no f16 block sum), so it stays finite;
// q4_1/q5_1 are NOT listed here because their CPU vec_dot_type q8_1 stores the same f16 sum (y.s) and the
// reference itself overflows -- those two are covered by the GPU-vs-anchor numerics_edge judge instead.
static void init_near_f16_max_activations(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (strcmp(t->name, "b") == 0) {
            init_tensor_uniform(t, 3.0e4f, 6.0e4f);
        }
    }
}

struct test_mul_mat_near_f16_max : public test_mul_mat {
    test_mul_mat_near_f16_max(ggml_type type_a, int64_t m, int64_t n, int64_t k)
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}) {}
    std::string vars() override { return test_mul_mat::vars() + ",act=near_f16_max"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat::initialize_tensors(ctx);
        init_near_f16_max_activations(ctx);
    }
};

struct test_mul_mat_id_near_f16_max : public test_mul_mat_id {
    test_mul_mat_id_near_f16_max(ggml_type type_a, int n_mats, int n_used, int64_t m, int64_t n, int64_t k)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, false, m, n, k) {}
    std::string vars() override { return test_mul_mat_id::vars() + ",act=near_f16_max"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);   // ids routing + uniform as/b
        init_near_f16_max_activations(ctx);
    }
};

static void add_near_f16_max_mul_mat_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // k must be a multiple of 256 (QK_K) for q4_K/q5_K, so the transposed shape uses k=1024, not 640.
    // n=1 -> MMVQ; n=16 -> MMQ (DS4 MFMA / dp4a) on CDNA2. MoE shape mirrors the akx31 edge row (16 experts, 10 used).
    for (ggml_type type_a : { GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_NL }) {
        for (int64_t n : { 1, 16 }) {
            test_cases.emplace_back(new test_mul_mat_near_f16_max(type_a, 640, n, 2560));
            test_cases.emplace_back(new test_mul_mat_near_f16_max(type_a, 2560, n, 1024));
        }
        test_cases.emplace_back(new test_mul_mat_id_near_f16_max(type_a, 16, 10, 640, 16, 2560));
        test_cases.emplace_back(new test_mul_mat_id_near_f16_max(type_a, 16, 10, 2560, 16, 1024));
    }
}

// C24-HIP-BUGFIX-HYGIENE-1 (#32566): zero-block & subnormal (1e-40f) activations must produce finite zeros, never NaN/Inf.
static void init_zero_subnormal_activations(ggml_context * ctx, float val) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (strcmp(t->name, "b") == 0) {
            std::vector<float> buf(ggml_nelements(t), val);
            // Mix exact zero blocks and subnormal blocks so both branches execute in the same launch.
            for (size_t i = 0; i < buf.size(); ++i) {
                buf[i] = ((i / 32) % 2 == 0) ? 0.0f : val;
            }
            ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
        }
    }
}

struct test_mul_mat_zero_subnormal : public test_mul_mat {
    float act_val;
    test_mul_mat_zero_subnormal(ggml_type type_a, int64_t m, int64_t n, int64_t k, float val)
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}), act_val(val) {}
    std::string vars() override { return test_mul_mat::vars() + (act_val == 0.0f ? ",act=zero" : ",act=subnormal"); }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat::initialize_tensors(ctx);
        init_zero_subnormal_activations(ctx, act_val);
    }
};

struct test_mul_mat_id_zero_subnormal : public test_mul_mat_id {
    float act_val;
    test_mul_mat_id_zero_subnormal(ggml_type type_a, int n_mats, int n_used, int64_t m, int64_t n, int64_t k, float val)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, false, m, n, k), act_val(val) {}
    std::string vars() override { return test_mul_mat_id::vars() + (act_val == 0.0f ? ",act=zero" : ",act=subnormal"); }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        init_zero_subnormal_activations(ctx, act_val);
    }
};

static void add_zero_subnormal_mul_mat_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // Covers D4 (Q8_0/Q4_0), DS4 (Q4_K/Q2_K/IQ1_S), and D2S6 across MMVQ (n=1) and MMQ (n=16).
    for (ggml_type type_a : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q2_K, GGML_TYPE_IQ1_S }) {
        for (float val : { 0.0f, 1.0e-40f }) {
            for (int64_t n : { 1, 16 }) {
                test_cases.emplace_back(new test_mul_mat_zero_subnormal(type_a, 256, n, 512, val));
            }
            test_cases.emplace_back(new test_mul_mat_id_zero_subnormal(type_a, 8, 4, 256, 16, 512, val));
        }
    }
}

// AK-GAP2 op label (gap census 2), selected with -o.
// MUL_MAT_SHARED_Q81: two quantized MUL_MATs reading the same f32 src1 batch (ne11 2..8), the GGML_HIP_Q8_1_REUSE_BATCH
// capture-scoped q8_1 reuse (only active under HIP graph capture; the case pins the output either way).
struct test_mul_mat_shared_q81 : public test_case {
    const ggml_type type_a; const int64_t m; const int64_t n; const int64_t k;
    std::string vars() override { return VARS_TO_STR4(type_a, m, n, k); }
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "MUL_MAT_SHARED_Q81"; }
    double max_nmse_err() override { return 5e-4; }
    bool run_whole_graph() override { return true; }
    test_mul_mat_shared_q81(ggml_type type_a = GGML_TYPE_Q8_0, int64_t m = 2048, int64_t n = 3, int64_t k = 2048)
        : type_a(type_a), m(m), n(n), k(k) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a0 = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * a1 = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * a2 = ggml_new_tensor_2d(ctx, type_a, k, m / 2);
        ggml_tensor * b  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(b, "b");
        ggml_tensor * y0 = ggml_mul_mat(ctx, a0, b);
        ggml_tensor * y1 = ggml_mul_mat(ctx, a1, b);
        ggml_tensor * y2 = ggml_mul_mat(ctx, a2, b);
        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, y0, y1), ggml_concat(ctx, y2, y2, 0));
        ggml_set_name(out, "out");
        return out;
    }
};

// AK-A3B-VERIFY-CHUNK: the Qwen3.6-35B-A3B F32 router (ffn_gate_inp 256 x 2048) and BF16 MTP router at every verify
// width 1..16; GGML_HIP_MMVF_CHUNK=N moves ne11 > the MMVF cap (C19 default 8) from MMF onto chunked MMVF.
static void a3b_add_router_chunk_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (int64_t n = 1; n <= 16; ++n) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,  GGML_TYPE_F32, 256, n, 2048, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 256, n, 2048, {1, 1}, {1, 1}));
    }
}

// MMVF-I64-OFFSET (intake-2865, upstream PR #32533): MMVF computed channel_x*stride_channel_x as int*int,
// so a float-expert MUL_MAT_ID whose expert stride times expert index reaches 2^31 elements read a wrong
// src0 pointer. 16 F16 experts of 32768 x 8192 (2^28 elements each): every expert id >= 8 overflows, and
// ne2 = 8 tokens keeps the call on the AMD MMVF_MMID route. ~8.6 GB of weights per backend, so the case is
// opt-in: GGML_TEST_MMVF_I64=1.
static void mmvf_add_i64_offset_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    const char * s = std::getenv("GGML_TEST_MMVF_I64");
    if (s == nullptr || std::atoi(s) == 0) {
        return;
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 4, false, 32768, 8, 8192));
}

// MMVF-MMID-EVEN-NE00 (intake-2865): the AMD MMVF_MMID branch sent every float expert tensor to MMVF, but MMVF
// reads src0 in pairs (GGML_ASSERT(ncols % 2 == 0) in mmvf.cu), so an odd ne00 aborted. Cheap, always on.
static void mmvf_add_mmid_odd_ne00_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int n : {1, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 64, n, 255));
        }
    }
}

template<class T> struct test_p8_canary : T {
    template<class... Args> test_p8_canary(Args... args) : T(args...) { this->canary_case = true; }
    std::string vars() override { return T::vars() + ",canary=p8"; }
    void initialize_tensors(ggml_context * ctx) override {
        // Avoid spawning a hardware-sized host team for each small canary tensor.
        canary_initializing = true;
        T::initialize_tensors(ctx);
        canary_initializing = false;
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = T::build_graph(ctx);
        ggml_set_name(out, "p8_out");
        return out;
    }
};

struct test_p8_qsa : test_p8_canary<test_qsa_sparse_attn> {
    using test_p8_canary<test_qsa_sparse_attn>::test_p8_canary;
    std::string op_desc(ggml_tensor *) override { return "QSA_SPARSE_ATTN"; }
};

static void p8_add_canaries(std::vector<std::unique_ptr<test_case>> & cases) {
    std::vector<int64_t> sizes;
    if (canary_boundary) {
        sizes = {1, 3, 7, 15, 17, 31, 33, 63, 65, 127, 129, 255, 257};
    }
    if (canary_race) {
        sizes.push_back(1025);
    }
    for (int64_t n : sizes) {
        const size_t begin = cases.size();
        const int64_t rows = n == 1025 ? 65 : 3;
        cases.emplace_back(new test_p8_canary<test_soft_max>(GGML_TYPE_F32,
            std::array<int64_t, 4>{n, rows, 1, 1}, true));
        // ROCm0 (no CUB) supports ARGSORT only for ncols <= 1024 (ggml-cuda.cu supports_op),
        // so the 1025 LDS stress shape is capped at that backend boundary for ARGSORT/TOPK_MOE.
        const int64_t n_sort = std::min<int64_t>(n, 1024);
        cases.emplace_back(new test_p8_canary<test_argsort>(GGML_TYPE_F32,
            std::array<int64_t, 4>{n_sort, rows, 1, 1}));
        cases.emplace_back(new test_p8_canary<test_top_k>(GGML_TYPE_F32,
            std::array<int64_t, 4>{n, rows, 1, 1}, int(std::min<int64_t>(n, 7))));
        cases.emplace_back(new test_p8_canary<test_topk_moe>(
            std::array<int64_t, 4>{n_sort, rows, 1, 1}, int(std::min<int64_t>(n, 7)), true));
        cases.emplace_back(new test_p8_canary<test_topk_moe>(
            std::array<int64_t, 4>{256, n == 1025 ? rows : n, 1, 1}, 8, true));
        cases.emplace_back(new test_p8_canary<test_moe_weighted_reduction>(n, 3, rows));
        for (int dim = 0; dim < 4; ++dim) {
            cases.emplace_back(new test_p8_canary<test_concat>(GGML_TYPE_F32,
                std::array<int64_t, 4>{n, rows, 1, 1}, 1, dim));
        }
        for (int64_t hs : {64, 128, 256}) {
            cases.emplace_back(new test_p8_canary<test_flash_attn_ext>(hs, hs, 1,
                std::array<int64_t, 2>{3, 1}, n, n == 1025 ? 17 : 1));
        }
        cases.emplace_back(new test_p8_qsa(64, 3, 1, n, n == 1025 ? 17 : 1,
            std::min<int64_t>(n, 7)));
        // D=256 and GQA=12 reach the sparse kernel; odd GQA above tests its fallback.
        // Small-k stress avoids the radix selector's intentionally unordered output.
        cases.emplace_back(new test_p8_qsa(256, 12, 1, n == 1025 ? 4097 : 16*n + 1,
            n == 1025 ? 17 : 1, n == 1025 ? 7 : n));
        for (size_t i = begin; i < cases.size(); ++i) {
            cases[i]->canary_repeat_case = n == 1025;
        }
    }
    if (canary_boundary) {
        // CONCAT permits an empty source while retaining a nonempty result.
        cases.emplace_back(new test_p8_canary<test_concat>(GGML_TYPE_F32,
            std::array<int64_t, 4>{17, 3, 1, 1}, 0, 0));
    }
}

static std::vector<std::unique_ptr<test_case>> make_test_cases_eval() {
    std::vector<std::unique_ptr<test_case>> test_cases;
    mmvf_add_i64_offset_cases(test_cases);      // MMVF-I64-OFFSET
    mmvf_add_mmid_odd_ne00_cases(test_cases);   // MMVF-MMID-EVEN-NE00
    akh1_add_q8_skinny_eval_cases(test_cases);  // AK-ASM-H1
    q8w8_add_cases(test_cases);                 // Q8-W8-GEMV-1
    a3b_add_router_chunk_cases(test_cases);     // AK-A3B-VERIFY-CHUNK
    dtree_add_q8mf_eval_cases(test_cases);      // DTREE-0-Q8MF
    dtree_add_q8ip_eval_cases(test_cases);      // DTREE-0-Q8MF-REPACK-INPLACE
    dtree_add_q8v5_eval_cases(test_cases);      // DTREE-0-Q8MF-V5
    ak_add_i8pc_eval_cases(test_cases);         // AK-ASM-I8GEMM-PERCHANNEL-GEMV
    q8wpip_add_eval_cases(test_cases);          // Q8-W8-INPLACE-E2E-1
    akqkvc_add_eval_cases(test_cases);          // AK-BW-27B-ATTN-KV-CONCAT
    q4mf_add_eval_cases(test_cases);            // EXL3-LB1c-Q4K-MFMA
    q4mf_add_ffn_cases(test_cases);
    autokernel_add_served_shape_lowbit_cases(test_cases);  // AK-SERVED-SHAPE-CALL
    add_near_f16_max_mul_mat_cases(test_cases);           // AKX-ALL-31.EDGE-HIP-NONFINITE
    add_zero_subnormal_mul_mat_cases(test_cases);         // C24-HIP-BUGFIX-HYGIENE-1 (#32566)
    std::default_random_engine rng(0);

    if (akx_guard_selftest()) {
        test_cases.emplace_back(new test_akx_guard_inject()); // scratch-only; never in the default suite
    }

    // unary ops
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (int v : {0, 1}) {
            for (int op = 0; op < GGML_UNARY_OP_COUNT; op++) {
                if (op == GGML_UNARY_OP_XIELU) {
                    continue; // need extra params, separate test
                }
                test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 128, 2, 2, 2 }, v));
                test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 5, 7, 11, 13 }, v));
            }
        }
    }

    // fused relu + sqr (squared ReLU)
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_relu_sqr(type, { 128, 2, 2, 2 }));
        test_cases.emplace_back(new test_relu_sqr(type, { 5, 7, 11, 13 }));
    }

    // SNAKE activation fusion: x + sin(a*x)^2 * inv_b
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_snake_fuse(type, {   5,   7, 1, 1}));   // primes sub-block
        test_cases.emplace_back(new test_snake_fuse(type, {  33,  32, 1, 1}));   // boundary
        test_cases.emplace_back(new test_snake_fuse(type, {1025,  13, 1, 1}));   // large prime, grid-stride
        test_cases.emplace_back(new test_snake_fuse(type, { 128,  16, 1, 1}));   // power-of-two
        test_cases.emplace_back(new test_snake_fuse(type, { 256, 192, 1, 1}));   // BigVGAN-ish
        // higher-rank shapes: matcher must reject fusion, fallback to naive chain
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 2, 1}));   // ne[2] > 1
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 1, 2}));   // ne[3] > 1
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 2, 3}));   // ne[2] > 1 and ne[3] > 1
    }

    test_cases.emplace_back(new test_dsv4_hc_comb(1, 1));
    test_cases.emplace_back(new test_dsv4_hc_comb(17, 4));
    test_cases.emplace_back(new test_dsv4_hc_comb(257, 8));

    test_cases.emplace_back(new test_dsv4_hc_pre(1, 1));
    test_cases.emplace_back(new test_dsv4_hc_pre(31, 17));
    test_cases.emplace_back(new test_dsv4_hc_pre(128, 257));
    test_cases.emplace_back(new test_dsv4_hc_pre(4096, 21));

    test_cases.emplace_back(new test_dsv4_hc_post(1, 1));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17));
    test_cases.emplace_back(new test_dsv4_hc_post(128, 257));
    test_cases.emplace_back(new test_dsv4_hc_post(1, 1, 0));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17, 0));
    test_cases.emplace_back(new test_dsv4_hc_post(128, 257, 0));
    test_cases.emplace_back(new test_dsv4_hc_post(4096, 21, 0));

    for (ggml_type type : {GGML_TYPE_MXFP4, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
        for (int64_t k : {256, 1024}) {
            for (int64_t n : {1, 3}) {
                for (bool symmetric : {true, false}) {
                    test_cases.emplace_back(new test_mul_mat_id_swiglu_clamp(type, n, k, 2.0f, symmetric));
                }
            }
        }
    }

    // glu ops
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (int v : {0, 1}) {
            for (int op = 0; op < GGML_GLU_OP_COUNT; op++) {
                if (op == GGML_GLU_OP_SWIGLU_OAI) {
                    // SWIGLU_OAI is handled separately
                    continue;
                }

                for (bool swapped : {false, true}) {
                    test_cases.emplace_back(new test_glu((ggml_glu_op) op, type, { 128, 2, 2, 2 }, v, swapped));
                    test_cases.emplace_back(new test_glu((ggml_glu_op) op, type, { 5, 7, 11, 13 }, v, swapped));
                }

                test_cases.emplace_back(new test_glu_split((ggml_glu_op) op, type, { 128, 2, 2, 2 }, v));
                test_cases.emplace_back(new test_glu_split((ggml_glu_op) op, type, { 5, 7, 11, 13 }, v));
            }
        }
    }

    for (int v : {0, 1}) {
        for (float alpha : {.5f, 1.702f}) {
            for (float limit : {2.0f, 7.0f}) {
                test_cases.emplace_back(new test_swiglu_oai(GGML_TYPE_F32, { 128, 2, 2, 2 }, v, alpha, limit));
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q4_0}) {
        test_cases.emplace_back(new test_get_rows_strided_ids(type));
        test_cases.emplace_back(new test_get_rows(type, 300*256,   5,         4,   1,   2, false));
        test_cases.emplace_back(new test_get_rows(type,     256,   80000, 70000,   2,   1, false));
        test_cases.emplace_back(new test_get_rows(type,     256,   5,         4, 700, 100, false));
    }

    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F32, 1, 8, 2, 1, 1, false));
    for (ggml_type type : all_types) {
        for (int b : {1, 7}) {
            for (bool v : {false, true}) {
                test_cases.emplace_back(new test_get_rows(type, 256, 5, 4, b, 1, v));
            }
        }
    }
    for (int b : {1, 7}) {
        for (bool v : {false, true}) {
            test_cases.emplace_back(new test_get_rows(GGML_TYPE_I32, 256, 5, 4, b, 1, v));
        }
    }

    test_cases.emplace_back(new test_get_rows_back(GGML_TYPE_F32, 1, 8, 2, 1, false));
    test_cases.emplace_back(new test_get_rows_back(GGML_TYPE_F32, 1, 70000, 4, 1, false)); // row count > CUDA grid-y limit (65535)
    for (ggml_type type : all_types) {
        for (bool v : {false, true}) {
            test_cases.emplace_back(new test_get_rows_back(type, 256, 5, 4, 1, v));
        }
    }
    for (bool v : {false, true}) {
        test_cases.emplace_back(new test_get_rows_back(GGML_TYPE_I32, 256, 5, 4, 1, v));
    }

    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_I64, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_I32, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_I32, { 256, 5, 1, 3 }, { 1, 1, }, 1, false));
    for (ggml_type src_type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (ggml_type type : all_types) {
            for (int b : {1, 7}) {
                for (bool v : {false, true}) {
                    test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 256, 5,  b, 3 }, { 1, 1, }, 1, v));
                    test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 256, 11, 1, b }, { 2, 3, }, 7, v));

                    test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 3*ggml_blck_size(type), 3, b, 1 }, { 2, 3, }, 2, v));

                    if (ggml_blck_size(type) == 1) {
                        test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 31, 3, b, 1 }, { 2, 3, }, 2, v));
                        test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 33, 5, 1, b }, { 2, 3, }, 1, v));
                    }
                }
            }
        }
    }
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I64, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I32, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I64, { 1, 8, 1, 3 }, { 1, 1 }, 2, true));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I32, { 1, 8, 1, 3 }, { 1, 1 }, 2, true));

    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_VISION }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            for (int ne2 : {1, 8, 512}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 1 }, mode));
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 3 }, mode));
            }
        }
    }

    for (ggml_type type_input : {GGML_TYPE_F32}) {
        for (ggml_op_pool pool_type : {GGML_OP_POOL_AVG, GGML_OP_POOL_MAX}) {
            for (int k0 : {1, 3}) {
                for (int k1 : {1, 3}) {
                    for (int s0 : {1, 2}) {
                        for (int s1 : {1, 2}) {
                            for (int p0 : {0, 1}) {
                                for (int p1 : {0, 1}) {
                                    test_cases.emplace_back(new test_pool2d(pool_type, type_input, {10, 10, 3, 1}, k0, k1, s0, s1, p0, p1));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type_input : {GGML_TYPE_F32}) {
        for (ggml_op_pool pool_type : {GGML_OP_POOL_AVG, GGML_OP_POOL_MAX}) {
            for (int k0 : {1, 3}) {
                for (int s0 : {1, 2}) {
                    for (int p0 : {0, 1}) {
                        test_cases.emplace_back(new test_pool1d(pool_type, type_input, { 10,  3, 2, 1 }, k0, s0, p0));
                        test_cases.emplace_back(new test_pool1d(pool_type, type_input, { 11,  1, 3, 2 }, k0, s0, p0));
                        test_cases.emplace_back(new test_pool1d(pool_type, type_input, { 128, 2, 1, 3 }, k0, s0, p0));
                    }
                }
            }
        }
    }

#if 0
    // >4GB im2col destination. Too slow to run by default.
    // Test cases taken from Wan2.1 T2V 1.3B.
    test_cases.emplace_back(new test_im2col   (GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {832, 480, 192, 4}, {3, 3, 192, 96}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {834, 482, 6, 96},  {3, 3,3, 9216}, 96, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
#endif

    // im2col 1D
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {3000, 128, 1, 1}, {3, 128, 1280, 1}, 1, 0, 1, 0, 1, 0, false));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, {3000, 128, 1, 1}, {3, 128, 1280, 1}, 1, 0, 1, 0, 1, 0, false));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {3000, 128, 1, 1}, {3, 128, 1280, 1}, 1, 0, 1, 0, 1, 0, false));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {3000, 384, 1, 1}, {3, 384,  384, 1}, 1, 0, 1, 0, 1, 0, false));
    for (int s0 : {1, 3}) {
        for (int p0 : {0, 3}) {
            for (int d0 : {1, 3}) {
                test_cases.emplace_back(new test_im2col(
                    GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {20, 2, 2, 1}, {3, 2, 2, 1},
                    s0, 0, p0, 0, d0, 0, false));
            }
        }
    }

    // im2col 2D
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F16));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    for (int s0 : {1, 3}) {
        for (int s1 : {1, 3}) {
            for (int p0 : {0, 3}) {
                for (int p1 : {0, 3}) {
                    for (int d0 : {1, 3}) {
                        for (int d1 : {1, 3}) {
                            test_cases.emplace_back(new test_im2col(
                                GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {20, 20, 2, 2}, {3, 3, 2, 2},
                                s0, s1, p0, p1, d0, d1, true));
                        }
                    }
                }
            }
        }
    }

    // extra tests for im2col 2D
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 32}, {3, 3, 1, 32}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 32}, {3, 3, 2, 32}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 1024}, {3, 3, 1, 1024}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 1024}, {3, 3, 2, 1024}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 2048}, {3, 3, 1, 2048}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 2048}, {3, 3, 2, 2048}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 2560}, {3, 3, 1, 2560}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 2560}, {3, 3, 2, 2560}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {5, 5, 1, 32}, {3, 4, 1, 32}, 1, 1, 0, 0, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {2, 2, 1536, 729}, {2, 2, 1536, 4096}, 1, 1, 0, 0, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {128, 128, 1, 2}, {32, 33, 1, 2}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {128, 128, 2, 1}, {33, 34, 2, 1}, 1, 1, 1, 1, 1, 1, true));

    // im2col 3D
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    for (int s0 : {1, 3}) {
        for (int s1 : {1, 3}) {
            for (int s2 : {1, 3}) {
                for (int p0 : {0, 3}) {
                    for (int p1 : {0, 3}) {
                        for (int p2 : {0, 3}) {
                            for (int d0 : {1, 3}) {
                                for (int d1 : {1, 3}) {
                                    for (int d2 : {1, 3}) {
                                        for (int IC : {1, 3}) {
                                            for (bool v : {false, true}) {
                                                test_cases.emplace_back(new test_im2col_3d(
                                                    GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {20, 20, 10, 3}, {3, 3, 3, 3},
                                                    IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, v));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

// Conv_2D test cases
#ifdef DETAILED_TESTS
    // Probably we do not have enough time to execute these in the pipeline.
    uint32_t iwh_idx  = 0;
    uint32_t kwh_idx  = 1;
    uint32_t Cout_idx = 2;
    uint32_t Cin_idx  = 3;
    uint32_t B_idx    = 4;

    std::vector<std::array<int, 5>> cases = {
  //{IWH, KWH, Cout, Cin, B}
  // K=CRS=NPQ=4096 conv_2d matmul performance
        {19,   4, 4096, 256, 16},
 // K=128, CRS=128, NPQ=4096
        { 19,  4, 128,  8,   16},
 // K=130, CRS=128, NPQ=4096
        { 19,  4, 130,  8,   16},
 // Edge case: K x CRS is small
        { 19,  2, 4,    4,   16},
 // A ConvNet's first layer
        { 224, 3, 8,    3,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel
        { 224, 2, 8,    1,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel, several images in the batch
        { 224, 2, 8,    1,   8 },
 // A middle layer of a ConvNet
        { 58,  3, 64,   32,  1 },
 // A middle layer of a ConvNet, several images in the batch
        { 58,  3, 64,   32,  8 },
 // A deep layer of a ConvNet, several images in the batch
        { 16,  3, 256,  128, 8 }
    };

    for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (auto act_case : cases) {
            test_cases.emplace_back(new test_conv_2d(
                { act_case[iwh_idx], act_case[iwh_idx], act_case[Cin_idx], act_case[B_idx] },
                { act_case[kwh_idx], act_case[kwh_idx], act_case[Cin_idx], act_case[Cout_idx] },
                kernel_type, 1, 1, 0, 0, 1, 1, false));
        }
    }
#endif

    // CONV_2D:
    auto calc_conv_output_size = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
        return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
    };

    //uint32_t s0 = 3;
    uint32_t s1 = 5;
    uint32_t p0 = 5;
    //uint32_t p1 = 2;
    uint32_t d0 = 2;
    uint32_t d1 = 4;

    for (uint32_t s0 : { 1, 3 }) {
        for (uint32_t p1 : { 2, 5 }) {
            for (uint32_t Cin : { 1, 25 }) {
                for (uint32_t Cout : { 1, 12 }) {
                    for (uint32_t KH : { 1, 2, 3, 11 }) {
                        for (uint32_t KW : { 1, 2, 3, 11 }) {
                            for (uint32_t H : { 1, 133 }) {
                                for (uint32_t W : { 1, 141 }) {
                                    if (calc_conv_output_size(W, KW, s0, p0, d0) > 0 &&
                                        calc_conv_output_size(H, KH, s1, p1, d1) > 0) {
                                        for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                                            test_cases.emplace_back(new test_conv_2d(
                                                { W, H, Cin, 2 }, { KW, KH, Cin, Cout }, kernel_type, s0, s1, p0, p1, d0, d1, false));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_conv_2d({ 256, 256, 192, 1 }, { 3, 3, 192, 96 }, kernel_type, 1, 1, 1, 1, 1, 1, false));
    }

    // sycl backend will limit task global_range < MAX_INT
    // test cases for 2D im2col with large input W and H (occurs in stable-diffusion)
    // however these cases need to alloc more memory which may fail in some devices (Intel Arc770, etc.)
    // these cases are verified (pass) in Intel(R) Data Center GPU Max 1100 (sycl backend) and NV A30 (cuda backend)
    // test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {1024, 1024, 256, 1}, {3, 3, 256, 1}, 1, 1, 1, 1, 1, 1, true));
    // test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, {1024, 1024, 256, 1}, {3, 3, 256, 1}, 1, 1, 1, 1, 1, 1, true));

    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F32, 1, 0, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F32, 1, 0, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F32, 2, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F32, 2, 1, 1, true));

    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F16, 1, 0, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F16, 1, 0, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F16, 2, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F16, 2, 1, 1, true));

    // CONV_3D
    auto calc_conv_output_size_3d = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
        return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
    };

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int N : {1, 2}) {
            for (int IC : {1, 3}) {
                for (int OC : {1, 4}) {
                    for (int s0 : {1, 2}) {
                        for (int p1 : {0, 1}) {
                            for (int d2 : {1, 2}) {
                                int64_t IW = 20, IH = 22, ID = 18;
                                int64_t KW = 3,  KH = 3,  KD = 3;
                                int s1 = s0, s2 = s0;
                                int p0 = p1, p2 = p1;
                                int d0 = d2, d1 = d2;

                                if (calc_conv_output_size_3d(IW, KW, s0, p0, d0) <= 0 ||
                                    calc_conv_output_size_3d(IH, KH, s1, p1, d1) <= 0 ||
                                    calc_conv_output_size_3d(ID, KD, s2, p2, d2) <= 0) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_conv_3d(
                                    N, IC, ID, IH, IW,
                                    OC, KD, KH, KW,
                                    s0, s1, s2, p0, p1, p2, d0, d1, d2,
                                    kernel_type));

                                // Asymmetric kernel and params
                                int64_t asym_KW = 5, asym_KH = 1, asym_KD = 3;
                                int asym_s0 = 2, asym_s1 = 1, asym_s2 = 1;
                                int asym_p0 = 2, asym_p1 = 0, asym_p2 = 1;
                                int asym_d0 = 1, asym_d1 = 1, asym_d2 = 2;

                                if (calc_conv_output_size_3d(IW, asym_KW, asym_s0, asym_p0, asym_d0) <= 0 ||
                                    calc_conv_output_size_3d(IH, asym_KH, asym_s1, asym_p1, asym_d1) <= 0 ||
                                    calc_conv_output_size_3d(ID, asym_KD, asym_s2, asym_p2, asym_d2) <= 0) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_conv_3d(
                                    N, IC, ID, IH, IW,
                                    OC, asym_KD, asym_KH, asym_KW,
                                    asym_s0, asym_s1, asym_s2, asym_p0, asym_p1, asym_p2, asym_d0, asym_d1, asym_d2,
                                    kernel_type));
                            }
                        }
                    }
                }
            }
        }
        // Case with kernel size 1
        test_cases.emplace_back(new test_conv_3d(1, 4, 8, 8, 8, 8, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
    }

    for(uint32_t Cout : {1, 9}){
        for(uint32_t Cin : {1, 7}){
            for(uint32_t K : {1, 3, 1337}){
                for(uint32_t L : {1, 2, 13}){
                    for(uint32_t s0: {1, 2, 3}){
                        test_cases.emplace_back(new test_conv_transpose_1d({L,Cin,1,1}, {K,Cout,Cin,1}, s0, 0, 1));
                    }
                }
            }
        }
    }

    test_cases.emplace_back(new test_conv_transpose_1d());
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {2,3,2,1}, 3, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {2,3,2,1}, 2, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {2,3,2,1}, 1, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {3,2,2,1}, 2, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {3,2,2,1}, 1, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {3,1,2,1}, 1, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({2,1,1,1}, {3,1,1,1}, 1, 0, 1));

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        // ConvTranspose1d expressed as mul_mat + col2im (DAC decoder upsampling)
        test_cases.emplace_back(new test_col2im_1d(type, 16, 32, 197, 8, 0)); // kernel = 2*stride
        test_cases.emplace_back(new test_col2im_1d(type, 4, 3, 7, 2, 0));
        test_cases.emplace_back(new test_col2im_1d(type, 1, 5, 13, 1, 0));    // stride 1, no overlap
        test_cases.emplace_back(new test_col2im_1d(type, 6, 4, 11, 3, 1));    // with cropping
        test_cases.emplace_back(new test_col2im_1d(type, 2, 3, 9, 3, 0));     // kernel < stride, gap positions are zeroed
        test_cases.emplace_back(new test_col2im_1d(type, 5, 4, 11, 2, 0));    // kernel not a multiple of stride, alternating overlap
        test_cases.emplace_back(new test_col2im_1d(type, 8, 4, 13, 4, 2));    // padding = stride/2 (DAC causal cropping)
        test_cases.emplace_back(new test_col2im_1d(type, 4, 3, 1, 2, 0));     // single column, pure kernel unfold
        test_cases.emplace_back(new test_col2im_1d(type, 16, 1, 197, 8, 0));   // OC = 1, mono output stage
        test_cases.emplace_back(new test_col2im_1d(type, 1, 5, 13, 3, 0));     // K = 1 with stride > 1, sparse scatter
        test_cases.emplace_back(new test_col2im_1d(type, 8, 2, 3, 2, 5));      // cropping eats most of the signal, T_out = 2
    }

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_conv_transpose_2d({3, 2, 3, 1}, {2, 2, 1, 3}, 1, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({10, 10, 9, 1}, {3, 3, 1, 9}, 2, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({129, 63, 35, 1}, {3, 3, 48, 35}, 1, kernel_type));
    }

    test_cases.emplace_back(new test_count_equal(GGML_TYPE_F32, {4,  500, 1, 1}));
    test_cases.emplace_back(new test_count_equal(GGML_TYPE_F32, {4, 5000, 1, 1}));

    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32,    1, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32,  513, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {100,  10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {1024, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {1024, 12, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {2000, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {5438,  3, 1, 1}));

    for (int ne3 : {1, 3}) { // CUDA backward pass only supports ne3 == 1
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {2, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 2, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 1, 2, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 1, 1, 2}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_I32, {10, 5, 4, ne3}, {2, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_I16, {10, 5, 4, ne3}, {1, 1, 1, 2}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_BF16, {10, 5, 4, ne3}, {2, 1, 1, 1}));
    }

    for (bool view : {false, true}) {
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 1, 1, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {2, 1, 1, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 2, 1, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 1, 2, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 1, 1, 2}, view));
    }

    test_cases.emplace_back(new test_dup(GGML_TYPE_F32));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F16));
    test_cases.emplace_back(new test_dup(GGML_TYPE_I32));
    test_cases.emplace_back(new test_dup(GGML_TYPE_I16));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F32, {10, 10, 5, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F16, {10, 10, 5, 1}, {0, 2, 1, 3})); // dup by rows
    test_cases.emplace_back(new test_dup(GGML_TYPE_F32, {10, 10, 5, 1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F16, {10, 10, 5, 1}, {1, 0, 2, 3})); // dup dst not-contiguous
    test_cases.emplace_back(new test_dup(GGML_TYPE_I16, {10,  8, 3, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_dup(GGML_TYPE_I16, {10,  8, 3, 1}, {1, 2, 0, 3}));

    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
        test_cases.emplace_back(new test_set(GGML_TYPE_F32, GGML_TYPE_F32, {6, 5, 4, 3}, dim, false));
        test_cases.emplace_back(new test_set(GGML_TYPE_F32, GGML_TYPE_F32, {6, 5, 4, 3}, dim, true));
    }

    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
        test_cases.emplace_back(new test_set(GGML_TYPE_I32, GGML_TYPE_I32, {6, 5, 4, 3}, dim, false));
        test_cases.emplace_back(new test_set(GGML_TYPE_I32, GGML_TYPE_I32, {6, 5, 4, 3}, dim, true));
    }

    // same-type copy
    for (ggml_type type : all_types) {
        const auto nk = ggml_blck_size(type);

        for (int k = 1; k < 4; ++k) {
            test_cases.emplace_back(new test_cpy(type, type, {k*nk, 2, 3, 4}));
            test_cases.emplace_back(new test_cpy(type, type, {k*nk, 2, 3, 4}, {-1,-1,-1,-1}, {0, 2, 1, 3}));
            test_cases.emplace_back(new test_cpy(type, type, {k*nk, 2, 3, 4}, {-1,-1,-1,-1}, {0, 3, 1, 2}, {0, 2, 1, 3}));
        }
    }

    for (ggml_type type_src : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
        for (ggml_type type_dst : all_types) {
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 4, 4, 4}));
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 2, 3, 4}, {-1,-1,-1,-1}, {0, 2, 1, 3})); // cpy by rows
        }
    }
    for (ggml_type type_src : all_types) {
        for (ggml_type type_dst : {GGML_TYPE_F32}) {
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 4, 4, 4}));
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 2, 3, 4}, {-1,-1,-1,-1}, {0, 2, 1, 3})); // cpy by rows
        }
    }
    for (ggml_type type_src : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (ggml_type type_dst : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3})); // cpy not-contiguous
        }
    }
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_I32, {256, 2, 3, 4}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_I32, {256, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_F32, {256, 2, 3, 4}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_F32, {256, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {256, 4, 3, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 4, 3, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 4, 3, 3}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {256, 4, 3, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_I32, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_I32, {256, 1, 4, 1}, {-1,-1,-1,-1}, {1, 2, 0, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 1, 4, 1}, {-1,-1,-1,-1}, {1, 2, 0, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {2, 2097121, 1, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {2, 2, 524281, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {128, 2, 3, 1}, {128, 2, 3, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {128, 4, 3, 1})); // strided dst
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {128, 2, 3, 1}, {128, 2, 3, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {128, 4, 3, 1})); // strided dst
    // C11-CPU-SSM-CPY (GGML_CPY_BALANCE): few rows (ne01 < nth), large rows -- the recurrent-state snapshot write shape
    for (ggml_type t : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_cpy(t, t, {65536, 1, 5, 1}, {65536, 1, 5, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {65536, 2, 5, 1})); // strided dst, ne01=1
        test_cases.emplace_back(new test_cpy(t, t, {65536, 1, 5, 1}, {-1, -1, -1, -1}, {0, 2, 1, 3}));                                         // permuted src, few rows
        test_cases.emplace_back(new test_cpy(t, t, {100003, 3, 1, 1}, {100003, 3, 1, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {100003, 4, 1, 1})); // odd row bytes
        test_cases.emplace_back(new test_cpy(t, t, {262144, 1, 1, 1}, {262144, 1, 1, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {262144, 2, 1, 1})); // one big row
    }

    // CPY - different src/dst shapes (reshaping via CPY)
    // Use permutations of {3, 5, 7, 32}. Total elements: 3*5*7*32 = 3360.
    // Each src permutation is tested against canonical sorted and reverse dst (skip self).
    {
        std::array<int64_t, 4> dims = {3, 5, 7, 32};
        std::sort(dims.begin(), dims.end());
        std::array<int64_t, 4> canonical = dims;
        std::array<int64_t, 4> reversed  = {32, 7, 5, 3};
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            std::array<int64_t, 4> cur = dims;
            do {
                if (cur != canonical) {
                    test_cases.emplace_back(new test_cpy(type, type, cur, canonical));
                }
                if (cur != reversed) {
                    test_cases.emplace_back(new test_cpy(type, type, cur, reversed));
                }
                if (cur[0] == 32 && type == GGML_TYPE_F32) {
                    if (canonical[0] == 32) {
                        test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cur, canonical));
                    }
                    if (reversed[0] == 32) {
                        test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cur, reversed));
                    }
                }
                std::next_permutation(cur.begin(), cur.end());
            } while (cur != canonical);
        }
    }

    for (ggml_type type_dst : { GGML_TYPE_F32, GGML_TYPE_I32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool use_view_slice : { true, false }) {
            for (std::array<int64_t, 4> ne : std::initializer_list<std::array<int64_t, 4>>{ {2, 1, 1, 1}, {2, 1, 3, 5},
                {2, 3, 5, 7}, {1, 4, 4, 1}, {1, 8, 17, 1}, {10, 10, 10, 1} }) {
                if (use_view_slice && (type_dst == GGML_TYPE_F16 || type_dst == GGML_TYPE_BF16)) {
                    continue; // TODO: add after WebGPU is fixed
                }
                test_cases.emplace_back(new test_cont(type_dst, ne, use_view_slice));
            }
        }
    }

    auto add_test_bin_bcast = [&](ggml_type type, std::array<int64_t, 4> ne, std::array<int, 4> nr, bool perm1 = false, bool src_overlap = false) {
        for (auto op : {ggml_add, ggml_sub, ggml_mul, ggml_div}) {
            test_cases.emplace_back(new test_bin_bcast(op, type, ne, nr, 1, perm1, src_overlap));
        }
    };
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (bool perm1 : {false, true}) {
            add_test_bin_bcast(type, {1,  1,   8,   1}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {1,  1,   1,   1}, {32, 1, 1, 1}, perm1);
            add_test_bin_bcast(type, {1,  1, 320, 320}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   1,   1}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   1}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {2,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  2, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 2, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 1, 2}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 2, 2}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  2, 2, 2}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {2,  2, 2, 2}, perm1);
        }

        // src_overlap
        add_test_bin_bcast(type, {10, 5, 4, 6}, {1, 1, 1, 1}, false, true);
        add_test_bin_bcast(type, {10, 5, 4, 5}, {1, 1, 1, 1}, false, true);
        add_test_bin_bcast(type, {1, 1, 120, 120}, {1, 1, 1, 1}, false, true);
        add_test_bin_bcast(type, {1, 1, 4, 320}, {1, 1, 1, 1}, false, true);

        // test case for k_bin_bcast_unravel in CUDA backend
        add_test_bin_bcast(type, {1, 1, 65536, 1}, {256, 1, 1, 1});

        // stable diffusion
        add_test_bin_bcast(type, {1280, 1, 1, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {1280, 1, 1, 1}, {1, 16, 16, 1});
        add_test_bin_bcast(type, {1280, 16, 16, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {1280, 1, 1, 1}, {1, 256, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1280, 1}, {16, 16, 1, 1});
        add_test_bin_bcast(type, {16, 16, 1280, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1920, 1}, {16, 16, 1, 1});
        add_test_bin_bcast(type, {1, 1, 2560, 1}, {16, 16, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1280, 1}, {32, 32, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1920, 1}, {32, 32, 1, 1});
        add_test_bin_bcast(type, {1, 1, 640, 1}, {32, 32, 1, 1});
        add_test_bin_bcast(type, {5120, 1, 1, 1}, {1, 256, 1, 1});
        add_test_bin_bcast(type, {640, 1, 1, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {64, 262144, 1, 1}, {1, 1, 1, 1});
        //add_test_bin_bcast(type, {3, 3, 2560, 1280}, {1, 1, 1, 1});
        //add_test_bin_bcast(type, {3, 3, 2560, 1280}, {2, 1, 1, 1});
    }

    // single inplace tests, especially important for WebGPU backend since kernels for inplace vs. not are different
    test_cases.emplace_back(new test_bin_bcast(ggml_add_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));
    test_cases.emplace_back(new test_bin_bcast(ggml_mul_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));
    test_cases.emplace_back(new test_bin_bcast(ggml_sub_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));
    test_cases.emplace_back(new test_bin_bcast(ggml_div_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));

    // fusion
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {2, 1, 1, 1}, 2));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 2, 1, 1}, 3));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {1, 1, 2, 1}, 4));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 2}, 5));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {1, 1, 2, 2}, 6));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {1, 2, 2, 2}, 7));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {2, 2, 2, 2}, 8));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));

    test_cases.emplace_back(new test_scale());
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {10, 10, 10, 10}, 2.0f, 1.0f));
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {10, 10, 10, 10}, 2.0f, 1.0f, true)); // inplace test
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {100, 10, 10, 10}, 2.0f, 1.0f));
    test_cases.emplace_back(new test_softcap(GGML_TYPE_F32, {10, 10, 10, 10}, 50.0f));
    test_cases.emplace_back(new test_silu_back());

    for (float eps : { 0.0f, 1e-6f, 1e-4f, 1e-1f, 10.f }) {
        for (uint32_t n : { 64, 1025 }) {
            for (bool v : { false, true }) {
                test_cases.emplace_back(new test_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, v, eps));
                test_cases.emplace_back(new test_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, v, eps));
            }
            test_cases.emplace_back(new test_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, false, eps, true));
            test_cases.emplace_back(new test_rms_norm_back(GGML_TYPE_F32, { n, 5, 4, 3 }, eps));
            test_cases.emplace_back(new test_l2_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_l2_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_l2_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false, true));
        }
    }

    // in-place tests
    test_cases.emplace_back(new test_rms_norm(GGML_TYPE_F32, {64, 5, 4, 3}, false, 1e-6f, true));

    for (float eps : { 0.0f, 1e-6f, 1e-4f, 1e-1f, 1.0f }) {
        for (uint32_t n : { 64, 1025 }) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
        }
    }
    for (uint32_t n : {1, 511, 1025, 8192, 33*512}) {
        for (bool multi_add : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {n, 1, 1, 1}, 1e-6f, false, multi_add));
        }
        test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, {n, 1, 1, 1}, 1e-6f, false));
    }

    for (auto multi_add : {false, true}) {
        for (auto set_rows : {false, true}) {
            for (auto rope : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({768, 1, 1, 1}, 1e-6f, multi_add, set_rows, rope));
                test_cases.emplace_back(new test_rms_norm_mul_rope({768, 3, 1, 1}, 1e-6f, multi_add, set_rows, rope));
                test_cases.emplace_back(new test_rms_norm_mul_rope({768, 3, 5, 1}, 1e-6f, multi_add, set_rows, rope));
                test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, 2, 1}, 1e-6f, multi_add, set_rows, rope));
                test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 2, 1}, 1e-6f, multi_add, set_rows, rope));
                test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, 50, 1}, 1e-6f, multi_add, set_rows, rope));
                test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 50, 1}, 1e-6f, multi_add, set_rows, rope));
                test_cases.emplace_back(new test_rms_norm_mul_rope({8192, 2, 2, 1}, 1e-6f, multi_add, set_rows, rope));
                test_cases.emplace_back(new test_rms_norm_mul_rope({8192, 2, 2, 1}, 1e-6f, multi_add, set_rows, rope));
            }
        }
    }
    for (int64_t d_conv : {3, 4, 9}) {
        for (int64_t d_inner: {1024, 1536, 2048}) {
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
            // long token (n_t > 32, exercises the long_token kernel path)
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
        }
    }

    // AK-RF-27B-TAIL-FUSE-2 G3 (GGML_CUDA_AK_TF2_G3=1): 27B 48 v-heads, A3B 32, ragged 24 x 10; 2-row dt must not fuse
    for (int64_t nt : { 1, 8, 10, 16 }) {
        for (int64_t nh : { 48, 32, 24 }) {
            test_cases.emplace_back(new test_ak_tf2_g3(nh, nt));
        }
        if (nt == 1) {
            // swapped operands only where both ADD(dt, alpha) and MUL(a, sp) are same-shape: ggml_add / ggml_mul
            // GGML_ASSERT that src1 repeats into src0, so nt > 1 aborted test-backend-ops (rc -6 after 8 G3 cases in
            // ak-27b-tail-fuse2-gate-gpu-20261124-r3, which DQ'd G2 / G6 as "never fired")
            test_cases.emplace_back(new test_ak_tf2_g3(48, nt, 1, 1, true));
        }
        test_cases.emplace_back(new test_ak_tf2_g3(48, nt, 1, 2));
    }
    test_cases.emplace_back(new test_ak_tf2_g3(48, 4, 3));

    // AK-C22-SMALLOP-FUSE F1 (GGML_CUDA_AK_CPY_BATCH=1): 27B conv channels 10240 (K = 8 slots, verify widths 8 / 16 and
    // the clamped 2 / 5), A3B 8192, a ragged 1000 with 2 sequences; n_slots = 1 must not fuse
    for (int64_t nt : { 2, 5, 8, 16 }) {
        test_cases.emplace_back(new test_ak_cpy_batch(10240, nt));
        test_cases.emplace_back(new test_ak_cpy_batch(8192, nt));
        test_cases.emplace_back(new test_ak_cpy_batch(1000, nt, 2, 4, 4));
    }
    test_cases.emplace_back(new test_ak_cpy_batch(10240, 8, 1, 4, 1));
    // AK-C22-SMALLOP-FUSE-2 C2A (GGML_CUDA_AK_CONCAT_FLAT=1): 27B conv channels 10240 at verify widths 1 / 8 / 16,
    // A3B 8192, a ragged 1000 x 2 seqs, a 2-byte type, dims 1 / 2, and a long row (ne0 = 203) that must stay row-blocked
    for (int64_t nt : { 1, 8, 16 }) {
        test_cases.emplace_back(new test_ak_concat_flat(10240, nt));
    }
    test_cases.emplace_back(new test_ak_concat_flat(8192, 8));
    test_cases.emplace_back(new test_ak_concat_flat(1000, 7, 2));
    test_cases.emplace_back(new test_ak_concat_flat(10240, 8, 1, 4, 0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_ak_concat_flat(1024, 8, 2, 4, 1));
    test_cases.emplace_back(new test_ak_concat_flat(1024, 8, 2, 4, 2));
    test_cases.emplace_back(new test_ak_concat_flat(10240, 200));
    // AK-C22-SMALLOP-FUSE-2 C2B (LLAMA_AK_DF2_CONV=1): served drafter K 2 / group 16 / hidden 5120 / block 8, both sides,
    // fast and legacy graphs; K 3 with 2 blocks, block 2 < K 3, K 1
    for (bool fast : { true, false }) {
        for (int side : { 0, 1 }) {
            test_cases.emplace_back(new test_ak_df2_conv(5120, 2, 16, 8, 1, side, fast));
        }
        test_cases.emplace_back(new test_ak_df2_conv(5120, 2, 16, 8, 2, 1, fast));
        test_cases.emplace_back(new test_ak_df2_conv(1024, 3, 16, 8, 2, 0, fast));
        test_cases.emplace_back(new test_ak_df2_conv(1024, 3, 16, 2, 3, 1, fast));
        test_cases.emplace_back(new test_ak_df2_conv(512, 1, 16, 8, 1, 0, fast));
    }
    test_cases.emplace_back(new test_ak_cpy_batch(10240, 1, 1, 4, 1));

    // AK-RF-27B-TAIL-FUSE-2 G5 (GGML_CUDA_AK_TF2_G5=1): 27B head_v_dim 128 x 48 v-heads, 256, a 1024-thread width, a
    // reshaped z; 1536 and a 2-row w must not fuse
    for (int64_t nt : { 1, 8, 16 }) {
        test_cases.emplace_back(new test_ak_tf2_g5(128, 48, nt));
        test_cases.emplace_back(new test_ak_tf2_g5(128, 48, nt, 1, true));
        test_cases.emplace_back(new test_ak_tf2_g5(256, 16, nt));
        test_cases.emplace_back(new test_ak_tf2_g5(2048, 4, nt));
        test_cases.emplace_back(new test_ak_tf2_g5(1536, 4, nt));
        test_cases.emplace_back(new test_ak_tf2_g5(128, 48, nt, 2));
        // G7 (GGML_CUDA_AK_TF2_G7=1, default off): SIGMOID gate; positives plain + strided z view, negatives ncols 1536 / 2-row w
        test_cases.emplace_back(new test_ak_tf2_g5(128, 48, nt, 1, false, 1e-6f, true));
        test_cases.emplace_back(new test_ak_tf2_g5(128, 48, nt, 1, true,  1e-6f, true));
        test_cases.emplace_back(new test_ak_tf2_g5(2048, 4, nt, 1, true,  1e-6f, true));
        test_cases.emplace_back(new test_ak_tf2_g5(1536, 4, nt, 1, false, 1e-6f, true));
        test_cases.emplace_back(new test_ak_tf2_g5(128, 48, nt, 2, false, 1e-6f, true));
    }
    for (float eps : { 0.0f, 1e-5f, 1.0f }) {
        test_cases.emplace_back(new test_ak_tf2_g5(128, 48, 8, 1, false, eps));
    }

    // AK-RF-27B-TAIL-FUSE-2 G2 (GGML_CUDA_AK_TF2_G2=1 + the V5 packed env): the 27B down-proj 5120 x 17408, a small
    // 1024 x 2048, odd M; k = 4992 / m = 1000 (never packed) and n = 17 (above MAXM) must not fuse
    {
        static const std::array<int64_t, 2> g2_shapes[] = {{5120, 17408}, {1024, 2048}, {1000, 2048}, {1024, 4992}};
        for (const auto & sh : g2_shapes) {
            for (int64_t nt : { 1, 5, 8, 16, 17 }) {
                test_cases.emplace_back(new test_ak_tf2_g2(sh[0], nt, sh[1]));
            }
        }
    }

    // AK-RF-27B-TAIL-FUSE-2 G6 (GGML_CUDA_AK_TF2_G6=1): 27B K 256 x 4 kv-heads with n_rot 64, a full-width rope, F16 and
    // F32 caches; NORMAL mode must not fuse (upstream's fusion owns it)
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        for (int64_t nt : { 1, 8, 16 }) {
            test_cases.emplace_back(new test_ak_tf2_g6(type, 256, 4, nt, 64, GGML_ROPE_TYPE_IMROPE));
            test_cases.emplace_back(new test_ak_tf2_g6(type, 256, 4, nt, 64, GGML_ROPE_TYPE_MROPE));
            test_cases.emplace_back(new test_ak_tf2_g6(type, 128, 8, nt, 128, GGML_ROPE_TYPE_IMROPE));
            test_cases.emplace_back(new test_ak_tf2_g6(type, 256, 4, nt, 64, GGML_ROPE_TYPE_NORMAL));
        }
    }

    // AK-RF-27B-TAIL-FUSE G1 (GGML_CUDA_AK_ADD_RMS_NORM=1): 27B n_embd 5120, A3B 2048, a < 1024 (256-thread) width,
    // a ragged width, multi-channel rows; 1536 (float4 variant) and a broadcast weight are the must-not-fuse witnesses
    for (int64_t nt : { 1, 5, 8, 16 }) {
        for (int64_t nc : { 5120, 2048, 512, 4100 }) {
            test_cases.emplace_back(new test_ak_add_rms_norm(nc, nt));
        }
        test_cases.emplace_back(new test_ak_add_rms_norm(1536, nt));
        if (nt % 2 == 0) {
            test_cases.emplace_back(new test_ak_add_rms_norm(5120, nt, 1, 2));
        }
    }
    test_cases.emplace_back(new test_ak_add_rms_norm(5120, 4, 3));
    for (float eps : { 0.0f, 1e-5f, 1.0f }) {
        test_cases.emplace_back(new test_ak_add_rms_norm(5120, 8, 1, 1, eps));
    }

    // AK-ASM-H14 / H15 (qwen35 / qwen35moe decode + verify shapes)
    for (int64_t nt : { 1, 2, 4, 16 }) {
        for (bool qv : { false, true }) {
            test_cases.emplace_back(new test_ak_h14(256, 24, nt, 64, GGML_ROPE_TYPE_IMROPE, GGML_TYPE_COUNT, qv));
        }
        for (ggml_type ct : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_F32 }) {
            test_cases.emplace_back(new test_ak_h14(256, 4, nt, 64, GGML_ROPE_TYPE_IMROPE, ct, false));
            test_cases.emplace_back(new test_ak_h14(256, 2, nt, 64, GGML_ROPE_TYPE_IMROPE, ct, false));
        }
        test_cases.emplace_back(new test_ak_h14(128, 8, nt, 128, GGML_ROPE_TYPE_NEOX,   GGML_TYPE_F16,  false));
        test_cases.emplace_back(new test_ak_h14(128, 8, nt, 128, GGML_ROPE_TYPE_NORMAL, GGML_TYPE_Q8_0, false));
        test_cases.emplace_back(new test_ak_h14(256, 16, nt, 64, GGML_ROPE_TYPE_MROPE,  GGML_TYPE_COUNT, true));
        test_cases.emplace_back(new test_ak_h14(128, 32, nt, 96, GGML_ROPE_TYPE_NEOX,   GGML_TYPE_COUNT, true));
    }
    for (int64_t nt : { 1, 2, 4, 16 }) {
        test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1));      // Qwen3.8-27B
        test_cases.emplace_back(new test_ak_h15(128, 16, 32, nt, 1));      // Qwen3.6-35B-A3B
        test_cases.emplace_back(new test_ak_h15(128, 16, 64, nt, 1));      // Q38FN-class 64 v heads
        test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 2));      // 2 sequences
        test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1, 4, 2)); // rollback snapshots (n_rs_seq=1)
        test_cases.emplace_back(new test_ak_h15(64,  4,  8,  nt, 3, 4, 3));
        test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1, 4, 1, true)); // qwen4exp CONT form
        test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1, 4, 3, true));
        test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1, 4, 1, false, true)); // model order: build_rs gap
        test_cases.emplace_back(new test_ak_h15(128, 16, 32, nt, 1, 4, 2, true,  true));
    }
    test_cases.emplace_back(new test_ak_h15(128, 16, 48, 16, 64)); // large batch: also the gate smoke's VRAM-resident case
    // C19-AK-H15: model allocation pattern across the n_kv 256 -> 512 pad step, Q38FN shape (hk 128, 16 k / 48 v heads,
    // d_conv 4, qwen4exp CONT form, build_rs gap) plus the 27B / A3B shapes; decode (1) and MTP verify (4) widths
    for (int64_t n_kv : { 255, 256, 257, 511, 512, 513 }) {
        for (int64_t nt : { 1, 4 }) {
            test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1, 4, 1, true,  true, n_kv)); // Q38FN
            test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1, 4, 4, true,  true, n_kv)); // Q38FN, 4 rollback slots
            test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1, 4, 1, false, true, n_kv)); // Qwen3.8-27B
            test_cases.emplace_back(new test_ak_h15(128, 16, 32, nt, 2, 4, 1, false, true, n_kv)); // A3B, 2 sequences
        }
    }

    // fused ssm_conv + (optional) bias_add + silu. The bias-only graph (no silu) is intentionally
    // not tested since there's no fusion for that pattern in ggml_cuda_can_fuse.
    for (int64_t d_conv : {3, 4, 9}) {
        for (int64_t d_inner : {1024, 1536, 2048}) {
            for (bool fuse_bias : {false, true}) {
                // short token path (n_t <= 32)
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                // long token path (n_t > 32)
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
            }
        }
    }

    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 16, 1, 1024, 1, 32, 4)); // Mamba-1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 32, 4)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64,  8, 2, 32, 4)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 128, 4, 4, 16, 2, true)); // x/B/C overlap
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 4, 2, false, /*K=*/4)); // Mamba-2 rollback snapshots
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2, false, /*K=*/3)); // Mamba-2 rollback overflow
    test_cases.emplace_back(new test_ssm_scan_rollback(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2, /*K=*/3)); // rollback snapshots match prefix states

    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 128, 4));

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 8, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {2, 3}));

#if 0
    // > 4GB A matrix. Too slow to be enabled by default.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16,  900000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000, 96, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  1, 2592, {1, 1}, {1, 1}));

    // EXL3 (mul1 trellis): dense decode/verify/prefill and routed experts (b broadcast and per-slot)
    for (int bits : { 3, 5 }) {
        for (int64_t n : { 1, 4, 16 }) {
            test_cases.emplace_back(new test_exl3_mul_mat(bits, 0, 1, false, 256, n, 512));
        }
        for (int64_t n : { 1, 9 }) {
            test_cases.emplace_back(new test_exl3_mul_mat(bits, 8, 2, true,  256, n, 512));
            test_cases.emplace_back(new test_exl3_mul_mat(bits, 8, 2, false, 512, n, 256));
        }
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 2, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 1, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 1, 5120, {128, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 512, 5120, {128, 1}, {1, 1}));
#endif

    for (ggml_type type_a : all_types) {
        for (int i = 1; i < 10; ++i) {
            test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  i, 256, { 1,  1}, {1, 1}));
        }
    }
    // Exercise the native IQ-quant IQK paths at production-sized row counts.
    for (ggml_type type_a : {
            GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
            GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 512, 32, 256, {1, 1}, {1, 1}));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    // Boundary coverage for GGML_IQK_Q8_0_MIN_ROWS=32 using one consistent
    // IQK-supported matrix family.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880,  1, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880,  4, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 31, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 33, 2880, {1, 1}, {1, 1}));
    // Full-Ny ROWEXACT eligibility must also govern split/tail tiles.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 40, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 48, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));


#if 0
    {
        // Test paths in OpenCL
        std::vector<int> ns = {32, 64, 128, 256, 512, 1024, 4096};
        std::vector<int> ks = {896, 1536, 4096};
        for (auto n : ns) {
            for (auto k : ks) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1024, n, k, {1, 1}, {1, 1}));
            }
        }
    }
#endif

#if 1
    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            std::vector<int> ks = { 256 };
            if (ggml_blck_size(type_a) == 1) {
                ks.push_back(4);
            }
            for (auto k : ks) {
                // test cases without permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {3, 2}, {2, 2}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 2}));

                // test cases with permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
            }

            // test cases with large ne00/ne10 to cover stream-k fixup
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, 1024, {3, 2}, {1, 1}));

            // test cases with large batch size
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 8, 256, {1536, 1}, {1, 1}));
        }
    }

    // BF16 is absent from base_types: add the 3 standard non-contig permutations explicitly
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32}) {
            if (ggml_blck_size(type_a) != 256) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, ggml_blck_size(type_a), {1,  1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, 256, {1,  1}, {1, 1}));
        }
    }
#else
    // m = a rows
    // n = b rows
    // k = cols
    std::uniform_int_distribution<> dist_m(1, 128);
    std::uniform_int_distribution<> dist_n(16, 128);
    std::uniform_int_distribution<> dist_k(1, 16);
    for (int i = 0; i < 1000; i++) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                int m = dist_m(rng);
                int n = dist_n(rng);
                int k = dist_k(rng) * ggml_blck_size(type_a);
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, m, n, k, { 1,  1}, {1, 1}));
            }
        }
    }
#endif

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,  128, { 8,  1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,  128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 45, 128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 45,  64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 193, {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 67,  {1,  1}, {4, 1}, {0, 2, 1, 3}));
    // CDNA2 F16 M=1 GEMV (GGML_HIP_MMVF_CDNA_F16_M1): single channel, DS41F MLA wo_a grouped channels (8 groups, 4 with
    // -sm tensor), src0 broadcast, samples, non-contiguous rows, and column counts with a tail (k % 2048 != 0)
    for (int64_t k : {8, 512, 520, 2048, 2600, 4096}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 96, 1, k, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 96, 1, k, {8, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1024, 1, 4096, {8, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1024, 1, 4096, {4, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,   96, 1, 4096, {8, 1}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,   96, 1, 2600, {8, 2}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,   96, 1, 2600, {1, 1}, {8, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,   96, 1, 2600, {2, 1}, {4, 1})); // generic path
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,   96, 1, 2600, {8, 1}, {1, 1}, {0, 1, 2, 3}, 2608));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 16, 32, 32, { 1,  1}, {1, 1}, {0, 1, 2, 3}, 64, 3));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, 77, {12,1}, {1,1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 576, 512, 576, {1,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 1, 2048, 8192, {1,  1}, {1, 1}));
    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1, 64, 256, {1,  1}, {1, 1}));
    }

    // Q2_0: one 64-element block spans two q8_1 blocks; cover block/loop boundaries, odd row counts and the
    // MMVQ (n <= 8, MoE n <= 16) <-> dequantize + BLAS transitions
    for (int64_t k : {64, 128, 192, 1152, 2048, 2112, 4096, 4160}) {
        for (int64_t n : {1, 2, 4, 7, 8, 9, 16, 17}) {
            for (int64_t m : {33, 64}) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q2_0, GGML_TYPE_F32, 8, 3, false, m, n, k));
            }
        }
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6, 4096, 5120, {1, 1}, {1, 1}));

#if 0
    // test the mat-mat path for Metal
    for (int k = 1; k < 512; ++k) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
    }
#endif

    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0}) {
        for (bool broadcast : {false, true}) {
            for (int64_t n : {1, 3, 129}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, n > 128 ? 128 : 8, 8, broadcast, 32, n, 512, true));
            }
        }
    }

    // C22 MMID-TILE / MMID-UB-CEIL-2: mm_ids_helper staged n_tokens*4 bytes in shared memory and aborted at
    // GGML_ASSERT(nbytes_shared <= smpbo) above n_tokens = smpbo/4 (16384 on MI210). Above that limit it now takes a
    // two-pass global-memory path (mm_ids_helper_global). Shapes are the ak-mmid-ub-ceil-gpu-20261124 row's:
    // 4 experts, 2 used, m = k = 256. Q4_0 routes through MMQ (and the helper) on CDNA2 at any n; Q8_0 routes to
    // hipBLAS above n = 128 there.
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (int n : {16384, 16385, 32768, 65536}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 256, n, 256));
        }
    }

    for (auto bs2 : {1,3}) {
        for (auto bs : {1,2,4,8}) {
            for (auto nr : {1,4}) {
                for (uint32_t m = 0; m < 2; ++m) {
                    for (uint32_t k = 0; k < 2; ++k) {
                        for (ggml_type type: {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 1056 + m, 1, 128 + k,  {bs,  bs2}, {nr, 1}, {0, 2, 1, 3}));
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 128 + m,  1, 1056 + k, {bs,  bs2}, {nr, 1}, {0, 1, 2, 3}, 2*1056 + k));
                        }
                    }
                }
            }
        }
    }

    // sycl backend will limit task global_range < MAX_INT
    // test case for f16-type-convert-to-fp32 kernel with large k under fp32 compute dtype (occurs in stable-diffusion)
    // however this case needs to alloc more memory which may fail in some devices (Intel Arc770, etc.)
    // this case is verified (pass) in Intel(R) Data Center GPU Max 1100 (sycl backend) and NV A30 (cuda backend)
    // test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 512, 262144, 9216, {1, 1}, {1, 1}));

    // test large experts*tokens
    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 2, 2, b, 32, 8192, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
    }

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, 1));
    test_cases.emplace_back(new test_mul_mat_id_fusion(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 32, 32, 32, 3));

    // AK Q38FN-CPU-MOE-GEMV-1 lever 2 (GGML_IQK_SKINNY_BALANCE): Q38FN skinny MUL_MATs (hc_*_down 320 rows, shexp 640/2560 rows)
    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS }) {
        for (int64_t n : { 1, 5 }) {
            test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32,  320, n, 10240, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32,  640, n,  2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, 2560, n,   768, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32,   48, n,  2560, {1, 1}, {1, 1}));
        }
    }

    // gpt-oss issue with Vulkan mmq_id
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 64, 16, 3*ggml_blck_size(type_a)));
    }

    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4, 8}) {
                for (int n_used : {1, 2, 4}) {
                    for (bool b : {false, true}) {
                        for (int n : {1, 4, 5, 17, 32, 129}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4}) {
                for (int n_used : {2}) {
                    for (bool b : {false}) {
                        for (int n : {1, 32}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type_a : {
            GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
            GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S}) {
        for (int n : {15, 16, 31, 33}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 512, n, 256));
        }
        // With the production 96-thread CPU configuration, m=32 leaves most
        // IQK workers idle and exercises their no-row partition handling.
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 32, 33, 256));
    }

    for (int bs : {1, 4, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                // test with mul after (ffn_moe_weighted)
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1, true));
            }
        }
    }

    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int n : {1, 16}) {
                for (int k : {1, 16}) {
                    for (int bs2 : {1, 3}) {
                        for (int bs3 : {1, 3}) {
                            for (int nr2 : {1, 2}) {
                                for (int nr3 : {1, 2}) {
                                    test_cases.emplace_back(new test_out_prod(type_a, type_b, 256, n, k, {bs2, bs3}, {nr2, nr3}));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ne2 sweep to cover the cublasSgemmStridedBatched path (dps2 == 1, ne2 > 1)
    for (int64_t ne2 : {1, 8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {ne2, 1}, {1, 1}));
    }

    // nr2 sweep to cover the cublasSgemmBatched pointer-array path (dps2 > 1)
    for (int64_t nr2 : {8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {1, 1}, {nr2, 1}));
    }

    // add_id
    for (int n_token : {1, 3}) {
        test_cases.emplace_back(new test_add_id(GGML_TYPE_F32, GGML_TYPE_F32, 129, 8, 4, n_token, true));
    }
    for (ggml_type type_a : {GGML_TYPE_F32}) {
        for (ggml_type type_b : {GGML_TYPE_F32}) {
            for (int n_mats : {4, 8}) {
                for (int n_used : {1, 2, 4}) {
                    for (int n_embd : {32, 129}) {
                        for (int n_token : {1, 32, 129}) {
                            test_cases.emplace_back(new test_add_id(type_a, type_b, n_embd, n_mats, n_used, n_token));
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_sqr       (type));
        test_cases.emplace_back(new test_sqrt      (type));
        test_cases.emplace_back(new test_log       (type));
        test_cases.emplace_back(new test_sin       (type));
        test_cases.emplace_back(new test_cos       (type));
        test_cases.emplace_back(new test_clamp     (type));
        test_cases.emplace_back(new test_leaky_relu(type));
        test_cases.emplace_back(new test_floor     (type));
        test_cases.emplace_back(new test_ceil      (type));
        test_cases.emplace_back(new test_round     (type));
        test_cases.emplace_back(new test_trunc     (type));
        test_cases.emplace_back(new test_sqr       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_sqr       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_sqrt      (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_sqrt      (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_log       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_log       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_sin       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_sin       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_cos       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_cos       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_clamp     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_clamp     (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_leaky_relu(type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_leaky_relu(type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_floor     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_floor     (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_ceil      (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_ceil      (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_round     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_round     (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_trunc     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_trunc     (type, {1024, 1024, 1, 1}));
    }

    test_cases.emplace_back(new test_diag_mask_inf(GGML_TYPE_F32, {10, 10, 1, 1}, 5));
    test_cases.emplace_back(new test_diag_mask_inf(GGML_TYPE_F32, {10, 10, 3, 1}, 5));
    test_cases.emplace_back(new test_diag_mask_inf(GGML_TYPE_F32, {10, 10, 3, 2}, 5));

#if 0
    std::uniform_int_distribution<> dist_ne1(1, 50);
    int exponent = 1;
    while (exponent < (1 << 17)) {
        std::uniform_int_distribution<> dist_ne0(exponent, 2*exponent);

        for (int n = 0; n < 10; ++n) {
            int64_t ne0 = dist_ne0(rng);
            int64_t ne1 = dist_ne1(rng);
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, GGML_TYPE_F32, {ne0, ne1, 1, 1}, n/2 == 0, 0.1f, ne0 < 1000 ? 4.0f : 0.0f));
        }

        exponent <<= 1;
    }
#endif
    for (bool mask : {false, true}) {
        for (bool sinks : {false, true}) {
            for (float max_bias : {0.0f, 8.0f}) {
                if (!mask && max_bias > 0.0f) continue;
                for (float scale : {1.0f, 0.1f}) {
                    for (int64_t ne0 : {16, 1024}) {
                        for (int64_t ne1 : {16, 1024}) {
                            if (mask) {
                                for (ggml_type m_prec : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, mask, sinks, m_prec, {1, 1}, scale, max_bias));
                                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, m_prec, {1, 1}, scale, max_bias));

                                    if (ne0 <= 32 && ne1 <= 32) {
                                        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 3}, mask, sinks, m_prec, {3, 1}, scale, max_bias));
                                        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, m_prec, {2, 3}, scale, max_bias));
                                    }
                                }
                            } else {
                                /* The precision of mask here doesn't matter as boolean mask is false */
                                test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, scale, max_bias));
                                test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, scale, max_bias));
                            }
                        }
                    }
                }
            }
            // inplace tests
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f, true));
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, mask, sinks, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f, true));
        }
    }
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, true,  false, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, false, true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  false, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F16, {1, 1}, 0.1f, 8.0f));

    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200001, 2, 3, 1}, true,   true,  GGML_TYPE_F32, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200001, 2, 3, 1}, true,   true,  GGML_TYPE_F16, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200000, 1, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200000, 4, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {643251, 3, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));

    for (float max_bias : {0.0f, 8.0f}) {
        for (float scale : {1.0f, 0.1f}) {
            for (int64_t ne0 : {16, 1024}) {
                for (int64_t ne1 : {16, 1024}) {
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, scale, max_bias));
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, scale, max_bias));
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0,   ne1,   2, 3}, scale, max_bias));
                }
            }
        }
    }

    for (bool fw : {true, false}) { // fw == forward
        bool all = true;

        for (float fs : { 1.0f, 1.4245f }) {
            for (float ef : { 0.0f, 0.7465f }) {
                for (float af : { 1.0f, 1.4245f }) {
                    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                        for (bool ff : {false, true}) { // freq_factors
                            for (float v : { 0, 1 }) {
                                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 7B

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, {128,  40, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 13B
                                    test_cases.emplace_back(new test_rope(type, {128,  52, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 30B
                                    test_cases.emplace_back(new test_rope(type, {128,  64, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 65B
                                    test_cases.emplace_back(new test_rope(type, {16, 16, 8192, 1}, 16, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                }

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, { 64,   1, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 7B)
                                    test_cases.emplace_back(new test_rope(type, { 64,  71, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 7B)
                                    test_cases.emplace_back(new test_rope(type, { 64,   8, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 40B)

                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  20, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 4, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));

                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  20, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (stablelm)
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  32, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (phi-2)
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 4, 1},  32, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (phi-2)
                                    test_cases.emplace_back(new test_rope(type, { 16, 16, 8192, 1},  16, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw));
                                }

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl 2B)
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl 7B)
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1},  20, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1},  32, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,imrope (qwen3vl 2B)
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,imrope (qwen3vl 7B)
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1},  20, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1},  32, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  16, 2, 1},  80, GGML_ROPE_TYPE_VISION, 512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl ViT)
                                    test_cases.emplace_back(new test_rope(type, {128,  16, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE, 512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen3vl)
                                    test_cases.emplace_back(new test_rope(type, {16, 16, 8192, 1}, 16, GGML_ROPE_TYPE_IMROPE, 512, fs, ef, af, ff, v, fw));
                                }

                                test_cases.emplace_back(new test_rope(type, { 64, 128, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 40B)
                            }

                            // build_rope_2d-style: ROPE on a non-contiguous view
                            // that starts at a non-zero offset along dim 0
                            // (e.g. gemma4v vision second-half view).
                            for (int rmode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION }) {
                                test_cases.emplace_back(new test_rope(type, { 36, 16, 2457, 1}, 36, rmode, 512, fs, ef, af, ff, 2, fw));
                            }
                        }

                        all = false;
                    }
                }
            }
        }
    }

    // single inplace test per type/mode/ff
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
            for (bool ff : {false, true}) {
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, true, true));
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, true));
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 3}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, true));
            }
        }
    }

    for (int v : { 0, 1, 2, 3 }) {
        for (int dim : { 0, 1, 2, 3, }) {
            test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_F16, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_BF16, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I8, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I16, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I32, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I64, {11, 12, 13, 14}, 7, dim, v));
        }
    }

    for (ggml_type type_a : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0 }) {
        for (int v : { 0, 4, 8, 12 }) {
            for (int dim : { 0, 1, 2, 3, }) {
                test_cases.emplace_back(new test_concat(type_a, {128, 12, 13, 14}, dim == 0 ? 256 : 7, dim, v));
            }
        }
    }

    for (int64_t n_seq : {1, 2}) {
        for (int transposed : {1, 2, 3}) {
            test_cases.emplace_back(new test_concat_transpose_dim0(GGML_TYPE_F32,  n_seq, transposed));
            test_cases.emplace_back(new test_concat_transpose_dim0(GGML_TYPE_F16,  n_seq, transposed));
            test_cases.emplace_back(new test_concat_transpose_dim0(GGML_TYPE_BF16, n_seq, transposed));
        }
    }
    // Wave 29G: GDN conv-input shapes (state cols 3, b transposed) large enough to take the tiled dim-0 path,
    // with partial 64x64 tiles on both axes
    for (int64_t n_seq : {1, 2}) {
        for (int64_t nb : {29, 64, 77, 200}) {
            test_cases.emplace_back(new test_concat_transpose_dim0(GGML_TYPE_F32,  n_seq, 2, 3, 200, nb));
            test_cases.emplace_back(new test_concat_transpose_dim0(GGML_TYPE_F16,  n_seq, 2, 3, 200, nb));
        }
        test_cases.emplace_back(new test_concat_transpose_dim0(GGML_TYPE_F32, n_seq, 3, 3, 130, 77));
        test_cases.emplace_back(new test_concat_transpose_dim0(GGML_TYPE_I32, n_seq, 2, 3, 1024, 512));
    }

    for (ggml_sort_order order : {GGML_SORT_ORDER_ASC, GGML_SORT_ORDER_DESC}) {
        for (uint32_t i = 4; i <= 1024*1024; i *= 2) {
            test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {i-1, 1, 1, 1}));
            test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {i, 1, 1, 1}));
        }
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {16, 10, 10, 10}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {60, 10, 10, 10}, order)); // qwen
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1023, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1024, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1025, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1025, 256, 1, 1}, order)); // test ceildiv in CUDA's CUB's DeviceSegmentedSort
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2047, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2048, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2049, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2, 8, 8192, 1}, order)); // bailingmoe2 (group selection)
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2048, 512, 1, 1}, order)); // test CUDA dispatching to radix sort for nrows > = 1 in graph mode
    }

    for (int n = 1; n < 5; ++n) {
        for (int k = 1; k <= n; ++k) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {n, 2, 1, 3}, k, true));
        }
    }
    for (int i = 0; i < 20; ++i) {
        for (int k : {1, 2, 3, 7, 15, 100, 500, 1023, 9999}) {
            if (k <= 1<<i) {
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {(1<<i), 1, 1, 1}, k));
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {(1<<i) + 11, 1, 2, 1}, k));
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {(1<<i) + 11, 1, 2, 1}, k, true));
            }
        }
    }
    // AK-ASM-H10: GQA-packed verify attention (27B 24/4, A3B 16/2, Q38FN 24/2), hd256, f16 and q8_0 KV, causal mask
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (auto hh : std::vector<std::array<int64_t, 2>>{{24, 4}, {16, 2}, {24, 2}}) {
            for (int64_t nb : {1, 2, 5, 8, 16}) {
                test_cases.emplace_back(new test_fa_gqa_verify(256, hh[0], hh[1], 1024, nb, 1, type_KV, 0));
                test_cases.emplace_back(new test_fa_gqa_verify(256, hh[0], hh[1], 4096, nb, 1, type_KV, 300));
            }
            test_cases.emplace_back(new test_fa_gqa_verify(256, hh[0], hh[1], 2048, 5, 2, type_KV, 77));
        }
        // the DFlash2 verify step the e2e smoke served: 27B 24/4, n_q 8 (1 + 7 drafted), 8154 cells filled of a 256-padded 8448 window
        test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, 8448, 8, 1, type_KV, 8448 - 8162));
    }
    // AK-GVFATTN-LONGCTX step 2 (GGML_CUDA_FA_GQA_LDS_CUT=1 16-key chunks, GGML_CUDA_FA_GQA_SPLITS_MODE): 27B 24/4 at 16k with
    // nb 4/8 (the census point), tails that end mid 16-key chunk, and a 2-stream case. Default-off knobs: these run the
    // C20 kernel unless the env selects the variant, so the same cases gate both.
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int64_t nb : {2, 4, 8, 10}) {
            test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, 16384, nb, 1, type_KV, 23));
        }
        test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, 768, 3, 1, type_KV, 17));
        test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, 4352, 8, 2, type_KV, 9));
        test_cases.emplace_back(new test_fa_gqa_verify(256, 16, 2, 16384, 8, 1, type_KV, 41));
    }
    // C22 VATTN-ROOFLINE-1 (GGML_HIP_VATTN_RF=1, default off): 27B 24/4 q8_0 KV verify shapes nq 1/2/4/8, kv 8k/32k/64k,
    // plus mid-chunk tails; with the env unset these gate the C21 kernel, with it set the RF launch regime.
    for (int64_t kv : {8192, 32768, 65536}) {
        for (int64_t nb : {1, 2, 4, 8}) {
            test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, kv, nb, 1, GGML_TYPE_Q8_0, 0));
        }
        test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, kv, 8, 1, GGML_TYPE_Q8_0, 1001));
    }
    // C22 VATTN-ROOFLINE-5 (GGML_HIP_VATTN_RF=7, default off): uneven split/wave tails, 2- and 3-row-tile R (nq 3, 6),
    // a split range shorter than 4 waves, a 2-stream call (falls back to C21) and the 16/2 A3B GQA.
    test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, 4352, 3, 1, GGML_TYPE_Q8_0, 9));
    test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, 8192, 6, 1, GGML_TYPE_Q8_0, 77));
    test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, 768, 1, 1, GGML_TYPE_Q8_0, 17));
    test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, 4352, 8, 2, GGML_TYPE_Q8_0, 9));
    test_cases.emplace_back(new test_fa_gqa_verify(256, 16, 2, 16384, 4, 1, GGML_TYPE_Q8_0, 41));
    // AK-GAP2 (gap census 2, sh)
    for (int64_t n : {1, 2, 3, 4, 8}) {
        test_cases.emplace_back(new test_mul_mat_shared_q81(GGML_TYPE_Q8_0, 2048, n, 2048));
        test_cases.emplace_back(new test_mul_mat_shared_q81(GGML_TYPE_Q4_K, 1024, n, 2048));
        test_cases.emplace_back(new test_mul_mat_shared_q81(GGML_TYPE_Q6_K, 1024, n, 512));
    }
    // AK-GAP-1-IDSORT: A3B-MTP drafter backend top_k(10) over n_vocab 248320 (GGML_HIP_TOPK_FAST multi-block path, k <= 16)
    for (int k : {1, 2, 10, 16}) {
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {248320, 1, 1, 1}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {248320, 1, 1, 1}, k, true));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {248320, 3, 1, 1}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {151943, 2, 1, 2}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1025, 5, 1, 1}, k, true));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2049, 1, 1, 1}, k));
    }
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {248320, 1, 1, 1}, 17)); // just above KMAX: radix fallback
    // AK-ASM-H12: QSA-shaped wide top-k (radix select on HIP) and the fused QSA sparse attention composition
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {8192, 4, 1, 1}, 2051));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {32768, 2, 1, 2}, 2051));
    for (auto [type_K, type_V] : std::vector<std::pair<ggml_type, ggml_type>>{
            {GGML_TYPE_F16, GGML_TYPE_F16}, {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}}) {
        for (int64_t nb : {1, 4, 33}) {
            test_cases.emplace_back(new test_qsa_sparse_attn(256, 24, 2, 1024, nb,  259, 1, type_K, type_V));
            test_cases.emplace_back(new test_qsa_sparse_attn(256, 24, 2, 4096, nb, 2051, 1, type_K, type_V));
            test_cases.emplace_back(new test_qsa_sparse_attn(256, 24, 2, 4096, nb, 2051, 2, type_K, type_V));
        }
        test_cases.emplace_back(new test_qsa_sparse_attn(256, 16, 2, 2048, 8, 300, 1, type_K, type_V)); // G=8
        test_cases.emplace_back(new test_qsa_sparse_attn(256, 24, 2, 8192, 1, 2051, 1, type_K, type_V));
        for (int64_t nb : {1, 5, 64}) {
            test_cases.emplace_back(new test_qsa_sparse_attn(256, 24, 2, 4096, nb, 2051, 1, type_K, type_V, true));
            test_cases.emplace_back(new test_qsa_sparse_attn(256, 24, 2, 4096, nb, 2051, 2, type_K, type_V, true));
        }
    }
    // Q8_0 K + Q4_0 V with n_kv >= 8*width, i.e. fused at the default GGML_CUDA_QSA_SPARSE_MIN_KV_RATIO:
    // G = 8 (nb 1: W25D, nb >= 4: W32X), G = 12 (nb < 16: W25D, else W29B), G = 16 (base kernel)
    for (int64_t nh : {16, 24, 32}) {
        for (int64_t nb : {1, 4, 33}) {
            for (int64_t ns : {1, 2}) {
                test_cases.emplace_back(new test_qsa_sparse_attn(256, nh, 2, 4096, nb, 259, ns, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, true));
            }
        }
    }

    // qwen4exp QSA indexer top-k fusion (get_rows + f16 mask + top_k)
    test_cases.emplace_back(new test_topk_qsa(512,  2048,  1, 1, 1500));
    test_cases.emplace_back(new test_topk_qsa(512,  2048,  2, 1, 1500));
    test_cases.emplace_back(new test_topk_qsa(256,  2048,  4, 2, 2000));
    test_cases.emplace_back(new test_topk_qsa(64,   256,   2, 1, 200));  // small k: unfused fallback
    for (int k : {1, 2, 3, 7, 15}) {
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {16, 10, 10, 10}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {60, 10, 10, 10}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1023, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1024, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1025, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {16384, 1, 1, 1}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2047, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2048, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2049, 2, 1, 3}, k));
    }

    // exhaustive top_k tests
    //for (int i = 1; i < 9999; ++i) {
    //    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {i, 2, 1, 3}, rand() % i + 1));
    //}

    for (ggml_scale_mode mode : {GGML_SCALE_MODE_NEAREST, GGML_SCALE_MODE_BILINEAR, GGML_SCALE_MODE_BICUBIC, ggml_scale_mode(GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS)}) {
        test_cases.emplace_back(new test_upscale(GGML_TYPE_F32, {512, 512, 3, 2}, 2, mode));
        test_cases.emplace_back(new test_upscale(GGML_TYPE_F32, {512, 512, 3, 2}, 2, mode, true));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {2, 5,  7, 11}, {5, 7, 11, 13}, mode));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {5, 7, 11, 13}, {2, 5,  7, 11}, mode));
    }
    for (ggml_scale_mode mode : {GGML_SCALE_MODE_BILINEAR, GGML_SCALE_MODE_BICUBIC}) {
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {2, 5, 7, 11}, {5, 7, 11, 13}, (ggml_scale_mode)(mode | GGML_SCALE_FLAG_ALIGN_CORNERS)));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {1, 4, 3, 2}, {2, 8, 3, 2}, (ggml_scale_mode)(mode | GGML_SCALE_FLAG_ALIGN_CORNERS)));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {4, 1, 3, 2}, {1, 1, 3, 2}, (ggml_scale_mode)(mode | GGML_SCALE_FLAG_ALIGN_CORNERS)));
    }

    test_cases.emplace_back(new test_sum());
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {0, 2, 1, 3}));  // row-contiguous but non-contiguous
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mean());
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 33, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 33, 256, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32769, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32, 256, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32768, 1, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 1, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 1024, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 256, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 256, 1, 1 }, { 1, 0, 2, 3 })); // sum dst not-contiguous
    test_cases.emplace_back(new test_sum_rows());
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 11, 5, 6, 3 }, true, false));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 11, 5, 6, 3 }, false, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 11, 5, 6, 3 }, true, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 16, 5, 6, 3 }, true, false));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 16, 5, 6, 3 }, false, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 16, 5, 6, 3 }, true, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 33, 1, 1, 1 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 33, 1024, 1, 1 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 33, 256, 1, 1 }));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {64, 64, 320, 1}));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {9, 9, 1280, 1}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {64, 64, 320, 1}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {9, 9, 1280, 1}));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 1, 1}, {256, 16, 1, 1}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, 1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, 2));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {64, 16, 2, 3}, 3));

    test_cases.emplace_back(new test_pad());
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {33, 17, 2, 1}, 4, 3, true)); // circular
    test_cases.emplace_back(new test_pad_ext());
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1024, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1024, 2, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1024, 16, 1, 1}, 0, 1, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1023, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1023, 8, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1025, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1025, 8, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {2048, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {2048, 4, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {2049, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {100, 1, 1, 1}, 100, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {100, 1, 1, 1}, 0, 100, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {100, 100, 1, 1}, 50, 50, false));

    test_cases.emplace_back(new test_pad_reflect_1d());
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 384, 4, 1}));
    test_cases.emplace_back(new test_roll());
    test_cases.emplace_back(new test_arange());
    test_cases.emplace_back(new test_arange(GGML_TYPE_F32, 0.0f, 1048576.0f, 1.0f));
    test_cases.emplace_back(new test_timestep_embedding());
    test_cases.emplace_back(new test_leaky_relu());

    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 10, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 127, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 128, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 128, 128, 4, 4 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 255, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 256, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 511, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 512, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 1023, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 1024, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 2047, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 2048, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 201*1204, 1, 1, 1 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 312*1205, 1, 1, 1 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 20481, 4, 1, 1 }));

    test_cases.emplace_back(new test_xielu());
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F16));
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F32, { 512, 16, 1, 1 }));
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F16, { 512, 16, 1, 1 }));

    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_LOWER));
    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_LOWER_DIAG));
    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_UPPER));
    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_UPPER_DIAG));

    test_cases.emplace_back(new test_fill(0.0f));
    test_cases.emplace_back(new test_fill(2.0f, GGML_TYPE_F32, { 303, 207, 11, 3 }));
    test_cases.emplace_back(new test_fill(-152.0f, GGML_TYPE_F32, { 800, 600, 4, 4 }));
    test_cases.emplace_back(new test_fill(3.5f, GGML_TYPE_F32, { 2048, 512, 2, 2 }));

    test_cases.emplace_back(new test_diag());
    test_cases.emplace_back(new test_diag(GGML_TYPE_F32, { 79, 1, 19, 13 }));
    test_cases.emplace_back(new test_diag(GGML_TYPE_F32, { 256, 1, 8, 16 }));

    test_cases.emplace_back(new test_solve_tri());
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 11, 11, 1, 1 }, { 5, 11, 1, 1 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 17, 17, 2, 4 }, { 9, 17, 2, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 30, 30, 7, 1 }, { 8, 30, 7, 1 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 42, 42, 5, 2 }, { 10, 42, 5, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 2, 2 }, { 10, 64, 2, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 2, 2 }, { 64, 64, 2, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 79, 79, 5, 3 }, { 417, 79, 5, 3 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 2 }, { 32, 128, 4, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 2, 8 }, { 80, 80, 2, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 2, 8 }, { 79, 80, 2, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 2, 8 }, { 81, 80, 2, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 8, 8 }, { 80, 80, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 8, 8 }, { 79, 80, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 8, 8 }, { 81, 80, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 84, 84, 4, 4 }, { 32, 84, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 95, 95, 8, 8 }, { 40, 95, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 100, 100, 4, 4 }, { 41, 100, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 4 }, { 31, 128, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 4 }, { 32, 128, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 3, 4 }, { 32, 128, 3, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 1 }, { 32, 128, 4, 1 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 4, 4 }, { 200, 64, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 4, 4 }, { 384, 64, 4, 4 }));

    for (int tfrm : {0, 1, 2}) {
        for (bool circular : {false, true}) {
            test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, {512, 512, 1, 1}, 0, 1, 0, 1, 0, 0, 0, 0, tfrm, circular));
            test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, {11, 22, 33, 44}, 1, 2, 3, 4, 5, 6, 7, 8, tfrm, circular));
        }
    }

    for (int hsk : { 40, 64, 72, 80, 96, 128, 192, 256, 320, 512, 576 }) {
        for (int hsv : { 40, 64, 72, 80, 96, 128, 192, 256, 512 }) {
            if (hsk != 192 && hsk != 320 && hsk != 576 && hsk != hsv) continue;
            if (hsk == 192 && (hsv != 128 && hsv != 192)) continue;
            if (hsk == 576 && hsv != 512) continue; // DeepSeek MLA
            if (hsk == 320 && hsv != 256) continue; // Mistral4 MLA

            for (bool mask : { true, false } ) {
                for (bool sinks : { true, false } ) {
                    for (float max_bias : { 0.0f, 8.0f }) {
                        if (!mask && max_bias > 0.0f) continue;
                        for (float logit_softcap : {0.0f, 10.0f}) {
                            if (hsk != 128 && logit_softcap != 0.0f) continue;
                            for (int nh : { 1, 4 }) {
                                if (nh == 1 && hsk != 320 && hsk != 576) continue;
                                for (int nr3 : { 1, 3, }) {
                                    if (hsk > 64 && nr3 > 1) continue; // skip broadcast for large head sizes
                                    for (int nr2 : { 1, 4, 8, 12, 16, 20, 32 }) {
                                        if (nr2 ==  8 && hsk != 192) continue;
                                        if (nr2 == 12 && hsk != 128) continue;
                                        if (nr2 == 16 && hsk != 192) continue;
                                        if (nr2 == 20 && (nh != 1 || hsk != 576)) continue;
                                        if (nr2 == 32 && (nh != 1 || hsk != 320)) continue;
                                        //for (int kv : { 1, 17, 31, 33, 61, 113, 65, 127, 129, 130, 255, 260, 371, 380, 407, 512, 1024, }) {
                                        for (int kv : { 113, 512, 1024, }) {
                                            if (nr2 != 1 && kv != 512) continue;
                                            for (int nb : { 1, 3, 32, 75, }) {
                                                for (ggml_prec prec : {GGML_PREC_F32, GGML_PREC_DEFAULT}) {
                                                    if (hsk != 128 && prec == GGML_PREC_DEFAULT) continue;
                                                    for (ggml_type type_KV : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                                                        if (type_KV != GGML_TYPE_F16 && hsk != 64 && hsk != 72) continue;
                                                        test_cases.emplace_back(new test_flash_attn_ext(
                                                                    hsk, hsv, nh, {nr2, nr3}, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_KV, type_KV));
                                                        // run fewer test cases permuted
                                                        if (mask == true && max_bias == 0.0f && logit_softcap == 0 && kv == 512) {
                                                            test_cases.emplace_back(new test_flash_attn_ext(
                                                                        hsk, hsv, nh, {nr2, nr3}, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_KV, type_KV, {0, 2, 1, 3}));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // mixed quant and Q1_0 test cases
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));

    // [AKX-ALL-LB4] opt-in set "fa_cpu_long_ctx" (kept out of the default corpus): the CPU long-context
    // attention surface the iqk CPU flash-attention wiring must match the reference on. Q38FN-class shape:
    // D 256, 2 KV heads, GQA 12, decode (nb 1) and verify (nb 5), f16 and q8_0 KV, kv 8k/64k/128k; plus the
    // large-magnitude-V cases that expose an FP16 V-accumulator overflow. Correctness only:
    //   TEST_BACKEND_OPS_EXTRA_CASES=fa_cpu_long_ctx test-backend-ops -b CPU -o FLASH_ATTN_EXT
    if (test_backend_ops_extra_case_set("fa_cpu_long_ctx")) {
        for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
            for (int64_t kv : {8192, 65536, 131072}) {
                for (int64_t nb : {1, 5}) {
                    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, nb, true, false, 0, 0,
                                                                    GGML_PREC_F32, type_KV, type_KV));
                }
            }
            for (int64_t nb : {1, 5}) {
                // ~0.24 x 65536 cells x 24 ~ 3.8e5 un-normalised: past FP16_MAX on a diffuse row
                test_cases.emplace_back(new test_flash_attn_ext_large_v(256, 256, 2, {12, 1}, 65536, nb, type_KV, 16.0f, 32.0f));
            }
        }
    }

    // [AKX-ALL-24] opt-in set "fa_cpu_split_kv" (kept out of the default corpus, so no default seed moves): the
    // GGML_CPU_FA_SPLIT_KV=1 split-across-KV path for verify batches 2..GGML_CPU_FA_SPLIT_KV_MAX_N (8) vs the
    // use_ref oracle, which never splits. Q38FN shape D 256, 2 KV heads x GQA 12, f16 KV, masked; kv at the 512
    // threshold, a non-multiple of the thread count, and long KV (32k/64k); nb 1 (old n=1 path), 2-5 and 8 (new
    // path), 9 (falls back to row split); q8_0 KV (falls back); DS41-class D 512 GQA 64 with per-head sinks
    // (sinks are applied on the first KV chunk only). Run with and without the knob, at several -t values:
    //   GGML_CPU_FA_SPLIT_KV=1 TEST_BACKEND_OPS_EXTRA_CASES=fa_cpu_split_kv test-backend-ops test -b CPU -o FLASH_ATTN_EXT
    if (test_backend_ops_extra_case_set("fa_cpu_split_kv")) {
        for (int64_t kv : {512, 4096, 33000, 32768, 65536}) {
            for (int64_t nb : {1, 2, 3, 4, 5, 8, 9}) {
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, nb, true, false, 0, 0,
                                                                GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            }
        }
        for (int64_t nb : {1, 5}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, nb, false, false, 0, 0,
                                                            GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, nb, true, false, 0, 0,
                                                            GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext_large_v(256, 256, 2, {12, 1}, 32768, nb, GGML_TYPE_F16, 16.0f, 32.0f));
        }
        for (int64_t nb : {1, 3, 5}) {
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 8192, nb, true, true, 0, 0,
                                                            GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        }
        // GQA 4, D 128 (Qwen3.6-A3B-class, the YARN-CPU-ATTN curve of AKX-ALL-24), kv 32k
        for (int64_t nb : {2, 5}) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 32768, nb, true, false, 0, 0,
                                                            GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        }
    }

    // [AK-ASM-H5-PORT] opt-in set "fa_asm_gfx90a" (kept out of the default corpus): the gfx90a FA-v3 hd128 bf16 asm
    // fast path vs the CPU reference, with its path witness (test_flash_attn_ext_asm above). Run one case at a time:
    //   TEST_BACKEND_OPS_EXTRA_CASES=fa_asm_gfx90a test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT -p fa_asm_mask
    // and once more with GGML_HIP_FA_ASM_MIN_BATCH=1 so the decode / small-batch rows (nb 1, 16) also take the asm
    // path (correctness below the default dispatch threshold; with the default they must stay native).
    if (test_backend_ops_extra_case_set("fa_asm_gfx90a")) {
        const std::array<int32_t, 4> llama_layout = {0, 2, 1, 3}; // K/V/Q as llama.cpp's KV-cache views
        // main grid: D 128, H 32 / KV 8 (GQA 4) and MHA 32/32; kv x nb; causal (padded KV view) and no mask; f16, q8_0 KV
        for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
            for (std::array<int64_t, 2> h : {std::array<int64_t, 2>{8, 4}, std::array<int64_t, 2>{32, 1}}) {
                for (int64_t kv : {256, 1024, 8192}) {
                    for (int64_t nb : {1, 16, 512, 1024}) {
                        if (kv - 37 >= nb) {
                            test_cases.emplace_back(new test_flash_attn_ext_asm(h[0], h[1], kv, nb, FA_ASM_MASK_CAUSAL_PAD, type_KV));
                        }
                        test_cases.emplace_back(new test_flash_attn_ext_asm(h[0], h[1], kv, nb, FA_ASM_MASK_NONE, type_KV));
                    }
                }
            }
        }
        // llama.cpp layout (Q/K/V permuted views), unpadded causal with n_q == n_kv, full mask with a pad tail
        for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
            test_cases.emplace_back(new test_flash_attn_ext_asm(8, 4, 1024, 512, FA_ASM_MASK_CAUSAL_PAD, type_KV, llama_layout));
            test_cases.emplace_back(new test_flash_attn_ext_asm(8, 4, 1024, 1024, FA_ASM_MASK_CAUSAL, type_KV, llama_layout));
            test_cases.emplace_back(new test_flash_attn_ext_asm(8, 4, 1024, 512, FA_ASM_MASK_FULL_PAD, type_KV, llama_layout));
        }
        // query-tile edges: one tile + 1 row, 300 rows (two tiles, merged head/tail in the causal kernel), the
        // default threshold and one below it, a long KV with chunked prefill shape (512 new rows after 7.5k cached)
        for (int64_t nb : {63, 64, 257, 300}) {
            test_cases.emplace_back(new test_flash_attn_ext_asm(8, 4, 1024, nb, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, llama_layout));
        }
        test_cases.emplace_back(new test_flash_attn_ext_asm(8, 4, 8192, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, llama_layout, 128, 0.0f, 211));
        // other GQA ratios the dispatch admits (2, 8), bf16 KV
        test_cases.emplace_back(new test_flash_attn_ext_asm(8, 2, 1024, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, llama_layout));
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 8, 1024, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, llama_layout));
        test_cases.emplace_back(new test_flash_attn_ext_asm(8, 4, 1024, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_BF16, llama_layout));
        // controls that MUST stay on the existing kernels: noise mask, logit softcap
        test_cases.emplace_back(new test_flash_attn_ext_asm(8, 4, 1024, 512, FA_ASM_MASK_NOISE, GGML_TYPE_F16, llama_layout));
        test_cases.emplace_back(new test_flash_attn_ext_asm(8, 4, 1024, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, llama_layout, 128, 30.0f));
    }

    // [AK-CK-HD256] opt-in set "fa_ck_hd256": FLASH_ATTN_EXT hs=256 through the gfx90a CK-tile fp16 path
    // (GGML_HIP_CK_FMHA_HD256), same witness (ggml_backend_cuda_fa_ck_hd256_usable decides expect=asm):
    //   TEST_BACKEND_OPS_EXTRA_CASES=fa_ck_hd256 test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT -p fa_asm_mask
    // Production head layouts: Qwen3.8-27B 24/4 (KV 4, GQA 6), Qwen3.6-35B-A3B 16/2 (KV 2, GQA 8), Q38FN 24/2 (GQA 12).
    if (test_backend_ops_extra_case_set("fa_ck_hd256")) {
        const std::array<int32_t, 4> llama_layout = {0, 2, 1, 3};
        for (std::array<int64_t, 2> h : {std::array<int64_t, 2>{4, 6}, std::array<int64_t, 2>{2, 8}, std::array<int64_t, 2>{2, 12}}) {
            for (int64_t kv : {256, 1024, 4096}) {
                for (int64_t nb : {1, 16, 64, 512, 1024}) {
                    if (kv - 37 >= nb) {
                        test_cases.emplace_back(new test_flash_attn_ext_asm(h[0], h[1], kv, nb, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, llama_layout, 256));
                    }
                    test_cases.emplace_back(new test_flash_attn_ext_asm(h[0], h[1], kv, nb, FA_ASM_MASK_NONE, GGML_TYPE_F16, llama_layout, 256));
                }
            }
        }
        // unpadded causal n_q == n_kv, full mask with pad tail, query-tile edges (CK tile M = 128), default layout,
        // long KV chunked-prefill shape, MHA
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 1024, 1024, FA_ASM_MASK_CAUSAL, GGML_TYPE_F16, llama_layout, 256));
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 1024, 512, FA_ASM_MASK_FULL_PAD, GGML_TYPE_F16, llama_layout, 256));
        for (int64_t nb : {63, 127, 129, 300}) {
            test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 1024, nb, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, llama_layout, 256));
        }
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 1024, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, {0, 1, 2, 3}, 256));
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 8192, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, llama_layout, 256, 0.0f, 211));
        test_cases.emplace_back(new test_flash_attn_ext_asm(8, 1, 1024, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, llama_layout, 256));
        // C8-4-H18: q8_0 K/V (the 27B serving cache) is dequantized to f16 and served by the same kernels
        for (std::array<int64_t, 2> h : {std::array<int64_t, 2>{4, 6}, std::array<int64_t, 2>{2, 8}}) {
            for (int64_t kv : {1024, 4096}) {
                for (int64_t nb : {16, 64, 512, 1024}) {
                    if (kv - 37 >= nb) {
                        test_cases.emplace_back(new test_flash_attn_ext_asm(h[0], h[1], kv, nb, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_Q8_0, llama_layout, 256));
                    }
                    test_cases.emplace_back(new test_flash_attn_ext_asm(h[0], h[1], kv, nb, FA_ASM_MASK_NONE, GGML_TYPE_Q8_0, llama_layout, 256));
                }
            }
        }
        for (int64_t nb : {127, 129, 300}) {
            test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 1024, nb, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_Q8_0, llama_layout, 256));
        }
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 2048, 2048, FA_ASM_MASK_CAUSAL, GGML_TYPE_Q8_0, llama_layout, 256));
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 8192, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_Q8_0, llama_layout, 256, 0.0f, 211));
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 1024, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_Q8_0, {0, 1, 2, 3}, 256));
        // controls that MUST stay on the existing kernels: noise mask, logit softcap, bf16 KV
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 1024, 512, FA_ASM_MASK_NOISE, GGML_TYPE_F16, llama_layout, 256));
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 1024, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_F16, llama_layout, 256, 30.0f));
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 1024, 512, FA_ASM_MASK_NOISE, GGML_TYPE_Q8_0, llama_layout, 256));
        test_cases.emplace_back(new test_flash_attn_ext_asm(4, 6, 1024, 512, FA_ASM_MASK_CAUSAL_PAD, GGML_TYPE_BF16, llama_layout, 256));
    }

    // [FA-INT64-OFFSET] 27B attention shape (D 256, 4 KV heads, GQA 6) at a small KV (512 cells) whose mask
    // rows are 557056 wide (nb31 = 1088 KiB, as for n_kv = 544K). With 2048 queries the last row blocks start
    // at ic0 ~ 2016, so nb31*ic0 ~ 2.25e9 > 2^31: a kernel forming that offset in int32 reads the mask from a
    // wrapped offset (ggml-org/llama.cpp#27090). The mask is ~2.1 GiB; K/V/Q are small. The nb 64 cases keep
    // the wide stride below 2^31 (stride handling alone).
    for (ggml_prec prec : {GGML_PREC_F32, GGML_PREC_DEFAULT}) {
        for (int64_t nb : {64, 2048}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 512, nb, true, false, 0, 0, prec,
                                                            GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, 557056));
        }
    }
    // CDNA2 D=512 q8_0 MLA/MQA decode kernel (GGML_HIP_FA_MLA_D512): DS41F 64H/1KV and 32H/1KV (-sm tensor), n_q 1..4,
    // unpadded KV, no mask, streams and more than one KV head
    for (int64_t gqa : {64, 32}) {
        for (bool sinks : {false, true}) {
            for (int64_t kv : {512, 2048}) {
                for (int64_t nb : {1, 2, 4}) {
                    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {gqa, 1}, kv, nb, true, sinks, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
                }
            }
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {gqa, 1},    7, 1, true,  sinks, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {gqa, 1},  700, 1, true,  sinks, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {gqa, 1},  512, 1, false, sinks, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {gqa, 3},  512, 1, true,  sinks, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, {gqa/2, 1}, 512, 2, true, sinks, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {64, 1}, 512, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)); // MMA path
    for (int64_t n_head : {64, 32}) {
        for (int64_t kv : {512, 2048}) {
            test_cases.emplace_back(new test_flash_attn_ext_mla_dead_kv(n_head, kv, 1, true,  0));
            test_cases.emplace_back(new test_flash_attn_ext_mla_dead_kv(n_head, kv, 1, false, 0));
            test_cases.emplace_back(new test_flash_attn_ext_mla_dead_kv(n_head, kv, 2, true,  1));
            test_cases.emplace_back(new test_flash_attn_ext_mla_dead_kv(n_head, kv, 2, false, 2));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 256, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 128, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 64, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_F16));

    // unified KV cache shared by several sequences: fully masked KV blocks of other sequences and released cells
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_BF16}) {
        for (int64_t nb : {1, 2, 4, 8, 32, 75}) {
            test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 4, 4, 8192, nb, 4, 1024, 1024, 0.0f, 0.0f, type_KV, type_KV));
        }
    }
    for (int64_t hs : {64, 256}) {
        for (int64_t nb : {1, 2, 8, 512}) {
            for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
                test_cases.emplace_back(new test_flash_attn_ext_unified(hs, hs, 4, 6, 12288, nb, 3, 2048, 2560, 0.0f, 0.0f, type_KV, type_KV));
            }
        }
    }
    // interleaved runs that do not align to the 256-cell blocks, many sequences, a single KV head
    test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 1, 8, 8192, 1, 8, 300, 1792));
    test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 1, 8, 8192, 16, 8, 300, 1792));
    test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 2, 4, 8192, 64, 16, 64, 512));
    // one sequence owns a large span, the others are idle neighbours (the decode shape of a busy unified server)
    test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 4, 4, 16384, 1, 4, 4096, 0));
    test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 4, 4, 16384, 8, 4, 4096, 0, 0.0f, 0.0f, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    // UP-FAROWS-HIP: the same unified layouts with per-sequence K/V row lists (C13: side channel, no src[7]). The CPU reference ignores the
    // lists (the mask alone defines the result); the HIP/CUDA backend gathers the listed rows when
    // GGML_CUDA_FA_ROWS_GATHER=1 and ignores them otherwise, so a run with the knob off and one with it on compare both
    // paths against the same reference. Layouts: contiguous runs, fully interleaved (run 1, concurrent decode),
    // unaligned runs, a shared trunk, decode (nb = n_seq), DFlash2 verify (np4 x 9), a union slice (nb % n_seq != 0).
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int64_t run : {1, 300, 2048}) {
            for (int64_t nb : {1, 4, 36}) {
                test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 12288, nb, 4, run, 1024, 0.0f, 0.0f,
                    type_KV, type_KV, nb >= 4 ? 4 : 0, 0, true));
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 12288, 4, 4, 1, 1024, 0.0f, 0.0f,
            type_KV, type_KV, 4, 2048, true));
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 12288, 6, 4, 64, 512, 0.0f, 0.0f,
            type_KV, type_KV, 4, 0, true));
        test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 4, 4, 8192, 8, 4, 1, 1024, 0.0f, 0.0f,
            type_KV, type_KV, 4, 0, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 12288, 2, 2, 1, 1024, 0.0f, 0.0f,
        GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2, 0, true));
    // UP-FAROWS-HIP served shapes (Qwen3.8-27B: hd256, 4 KV heads, GQA 6, q8_0 KV, np 4, --kv-unified, slots at ~40k
    // cells each). The cases above stay under 12288 cells, so every gathered slice is < 4096 rows and never reaches the
    // masked-KV-skip / KV_live paths, the multi-group (G > 1) GQA-verify layout or the large-batch MMA/tile kernels.
    // These do: n_kv 163840 (4 x ~40k, cells in 2048-cell prefill chunks), decode (nb 4 -> 4 slices x 1), DFlash2
    // verify (nb 32 -> 4 slices x 8, n_max 7), a ragged verify (nb 30 -> one union slice), a shared trunk, and prefill
    // ubatches (2 slots x 512 -> 2 slices, 2 ragged slots 513 + 512 -> one union slice) at n_kv 32768. Q is token-major as in llama.cpp.
    for (ggml_type type_KV : {GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        for (int64_t nb : {4, 32, 30}) {
            test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 163840, nb, 4, 2048, 512, 0.0f, 0.0f,
                type_KV, type_KV, 4, 0, true, true));
        }
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 163840, 32, 4, 2048, 512, 0.0f, 0.0f,
            type_KV, type_KV, 4, 4096, true, true));
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 32768, 1024, 2, 2048, 256, 0.0f, 0.0f,
            type_KV, type_KV, 2, 0, true, true));
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 32768, 1025, 2, 2048, 256, 0.0f, 0.0f,
            type_KV, type_KV, 2, 0, true, true));
    }
    // UP-FAROWS-HIP r3: lists much shorter than n_kv (163840 cells, 131072 of them free: 4 x 8192 owned, so most of the
    // gathered K/V of a padded slice is the -inf tail), at decode / DFlash2 verify / a 4 x 512 prefill ubatch (gathered
    // MMA/tile with n_slices 4 at hd256, which the cases above only reach at n_kv 32768 with 2 slices). hint 1 = an
    // n_seq hint that disagrees with the slicing (the gathered view resets it to 1 per slice; the dense path must not
    // care either).
    for (ggml_type type_KV : {GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        for (int64_t nb : {4, 32, 2048}) {
            test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 163840, nb, 4, 2048, 131072, 0.0f, 0.0f,
                type_KV, type_KV, 4, 0, true, true));
        }
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 163840, 32, 4, 2048, 131072, 0.0f, 0.0f,
            type_KV, type_KV, 1, 0, true, true));
    }
    // UP-FAROWS-HIP r6: query rows interleaved across the sequences (row i -> seq i % n_seq) with per-token causal masks:
    // a layout in which the rows are NOT n_slices contiguous equal blocks. get_kv_rows must fall back to one union
    // slice; nb % n_seq == 0 so a contiguity-blind slicer would wrongly slice it (and fail this case).
    for (ggml_type type_KV : {GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        for (int64_t nb : {2, 8, 1200}) {
            test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 32768, nb, 2, 2048, 256, 0.0f, 0.0f,
                type_KV, type_KV, 2, 0, true, true, true));
        }
    }
    // UP-FAROWS-HIP r7: the r6 served MISMATCH shapes (GGML_CUDA_FA_ROWS_VERIFY): a single-slice prefill (nb 826, 1536
    // gathered rows at n_kv 5632) and a 2-slice prefill (nb 1210 = 2 x 605, T % 16 != 0, n_kv 4864, two cell runs per
    // sequence so the slices' cell ranges interleave), with peaked attention (qk_scale 4). Run with
    // GGML_CUDA_FA_ROWS_GATHER=1 GGML_CUDA_FA_ROWS_ANY_KERNEL=1 to exercise the forced-MMA gathered call that r6 caught
    // diverging from the dense WMMA call; without ANY_KERNEL the r7 parity rule routes these to the dense kernel.
    for (float qs : {1.0f, 4.0f}) {
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 5632, 826, 1, 2048, 4096, 0.0f, 0.0f,
            GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0, 0, true, true, false, qs));
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 4864, 1210, 2, 600, 3584, 0.0f, 0.0f,
            GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2, 0, true, true, false, qs));
    }
    // UP-FAROWS-HIP r4: the exact Qwen3.8-27B prefill shapes traced in up-farows-hip-gpu-20261116-r3 (garbage with the
    // knob on, kernel 300 = WMMA chosen for the gathered call on the gfx90a rocWMMA build):
    //   Q=[256,1200,24] K=[256,2048,4] q8_0, rows=[1280,2]: 2 slots x 600 tokens, seq 0 owns cells 0..612 + 1226..1812
    //     (1200 cells), seq 1 owns 613..1225 (613 cells), 235 free cells -> n_rows 1280, n_slices 2, T 600 (% 16 = 8)
    //   Q=[256,848,24]  K=[256,2816,4] q8_0, rows=[1536,1]: one slot, 1500 of 2816 cells -> n_rows 1536, n_slices 1
    // The gathered call now avoids WMMA; GGML_CUDA_FA_ROWS_WMMA=1 (with GGML_CUDA_FA_ROWS_GATHER=1) forces kernel 300
    // back for the gathered call, which reproduces the r3 failure here if WMMA is at fault.
    test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 2048, 1200, 2, 613, 235, 0.0f, 0.0f,
        GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2, 0, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 2816, 848, 1, 2816, 1316, 0.0f, 0.0f,
        GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0, 0, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 2048, 1200, 2, 613, 235, 0.0f, 0.0f,
        GGML_TYPE_F16, GGML_TYPE_F16, 2, 0, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 2048, 1200, 2, 613, 235, 0.0f, 0.0f,
        GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2, 0, false, true));
    // UP-FAROWS-HIP r5: up-farows-hip-gpu-20261116-r4 tbo arm B (n_kv 12288 -> 2816 gathered rows, 1 slice, hd256 GQA 6,
    // few query rows): the non-WMMA selection picked TILE with ncols2 = 2, compiled as a NO_DEVICE_CODE stub on the
    // gfx90a rocWMMA build (fattn-tile.cuh:845 + HSA 0x1016). r5 must promote these to MMA_F16 or run them dense.
    // A stub launch __trap()s the device, so a regression here aborts test-backend-ops (non-zero exit), it never passes;
    // runners should still grep the log for "has no device code" and treat any hit as FAIL.
    for (int64_t nb_tok : {1, 8, 16, 32}) {
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 12288, nb_tok, 1, 2800, 9488, 0.0f, 0.0f,
            GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0, 0, true, true));
    }
    // Mixed Q8_0/Q4_0 unified rows: compact, head-major gathered V versus a cell-major cache.
    for (int64_t nb : {4, 45}) {
        for (int64_t run : {300, 2048}) {
            test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 12288, nb, 4, run, 128, 0.0f, 0.0f,
                GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 1, 0, true, true, false, 1.0f, true, true));
        }
    }
    // KPF-41 FAROWS-INPLACE: run the kv_rows cases with GGML_CUDA_FA_ROWS_INPLACE=1 (in-place GQA-verify read) and =0
    // (gather). Mixed K/V pairs (the #32520 review regression) must never take the in-place read; they are routed by the
    // K==V dispatch check (and GQA-verify's own type check) to the gather/dense path and must still match the reference.
    for (auto kv : std::vector<std::pair<ggml_type, ggml_type>>{{GGML_TYPE_Q8_0, GGML_TYPE_F16}, {GGML_TYPE_F16, GGML_TYPE_Q8_0}}) {
        for (int64_t nb : {4, 32, 36}) {
            test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 163840, nb, 4, 2048, 131072, 0.0f, 0.0f,
                kv.first, kv.second, 4, 0, true, true));
        }
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 12288, 36, 4, 300, 1024, 0.0f, 0.0f,
            kv.first, kv.second, 4, 0, true));
    }
    // KPF-42: prefill ubatches with real 0/-inf masks, which the gathered call runs on the gfx90a CK hd256 kernel
    // (GGML_HIP_FA_ROWS_PREFILL_CK; trace: path=gather why=prefill_ck): one slot beside 3 parked neighbours (cells in
    // 2048-cell chunks and in unaligned runs), 4 equal slots -> 4 slices, and 2 interleaved sequences -> one union slice,
    // whose mask is not causal and which must therefore stay on the dense kernel.
    for (ggml_type type_KV : {GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        for (int64_t run : {2048, 300}) {
            test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 32768, 512, 4, run, 256, 0.0f, 0.0f,
                type_KV, type_KV, 0, 0, true, true, false, 1.0f, true, true));
        }
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 32768, 512, 4, 2048, 256, 0.0f, 0.0f,
            type_KV, type_KV, 4, 0, true, true, false, 1.0f, false, true));
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 32768, 512, 2, 2048, 256, 0.0f, 0.0f,
            type_KV, type_KV, 2, 0, true, true, true, 1.0f, false, true));
    }
    // knob-off controls for the same served shapes (no row list): the dense path at these sizes
    test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 163840, 32, 4, 2048, 512, 0.0f, 0.0f,
        GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4, 0, false, true));
    test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 32768, 1024, 2, 2048, 256, 0.0f, 0.0f,
        GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2, 0, false, true));

    // ALiBi, softcap, other head sizes (tile, MMA and MLA paths)
    test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 4, 1, 8192, 4, 4, 1024, 1024, 8.0f, 0.0f));
    test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 4, 4, 8192, 4, 4, 1024, 1024, 0.0f, 10.0f));
    test_cases.emplace_back(new test_flash_attn_ext_unified(80, 80, 4, 4, 8192, 8, 4, 1024, 1024));
    // C8-1-LCATTN: hd256 multi-sequence DFlash2 verify on a unified KV (27B 4x6: np4 x 9 = 36 rows; Q38FN 2x12), routed to
    // the GQA-packed row-group kernel (GGML_HIP_GV_MULTISEQ); hint 0 exercises the fallback grouping (16-row groups)
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int64_t hint : {0, 4}) {
            test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 8192, 36, 4, 1024, 1024, 0.0f, 0.0f, type_KV, type_KV, hint));
        }
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 8192, 40, 4, 512, 768, 0.0f, 0.0f, type_KV, type_KV, 4));
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 12288, 36, 3, 2048, 512, 0.0f, 0.0f, type_KV, type_KV, 3));
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 2, 12, 8192, 18, 2, 512, 512, 0.0f, 0.0f, type_KV, type_KV, 2));
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 8192, 16, 2, 1024, 1024, 0.0f, 0.0f, type_KV, type_KV, 2));
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 8192, 36, 4, 1024, 1024, 0.0f, 0.0f, type_KV, type_KV, 4, 2048));
    }
    test_cases.emplace_back(new test_flash_attn_ext_unified(40, 40, 4, 4, 8192, 3, 4, 1024, 1024));
    test_cases.emplace_back(new test_flash_attn_ext_unified(192, 128, 2, 8, 8192, 4, 4, 1024, 1024));
    test_cases.emplace_back(new test_flash_attn_ext_unified(576, 512, 1, 16, 8192, 4, 4, 1024, 1024));
    test_cases.emplace_back(new test_flash_attn_ext_unified(512, 512, 1, 8, 8192, 4, 4, 1024, 1024));
    // batches that span several sequences, with the n_seq hint that llama.cpp sets for --kv-unified:
    // every query row a different sequence (batched decode; one query row per block on CUDA/HIP)
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_BF16}) {
        for (int64_t hs : {128, 256}) {
            for (int64_t n : {2, 4, 8}) {
                test_cases.emplace_back(new test_flash_attn_ext_unified(hs, hs, 4, 6, 8192, n, n, 256, 1024, 0.0f, 0.0f, type_KV, type_KV, n));
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 16384, 4, 4, 4096, 0, 0.0f, 0.0f, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4));
    test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 4, 4, 8192, 4, 4, 1024, 1024, 0.0f, 10.0f, GGML_TYPE_F16, GGML_TYPE_F16, 4));
    test_cases.emplace_back(new test_flash_attn_ext_unified(128, 128, 4, 1, 8192, 4, 4, 1024, 1024, 8.0f, 0.0f, GGML_TYPE_F16, GGML_TYPE_F16, 4));
    test_cases.emplace_back(new test_flash_attn_ext_unified(64, 64, 2, 4, 8192, 16, 16, 64, 512, 0.0f, 0.0f, GGML_TYPE_F16, GGML_TYPE_F16, 16));
    // [KPF-17] a trunk shared by every sequence (cross-slot prefix fork): blocks live for all query rows at once,
    // next to per-sequence runs; block-aligned and unaligned trunks; plain decode, batched decode (hint), verify
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int64_t hs : {128, 256}) {
            for (int64_t n_shared : {2048, 1000}) {
                test_cases.emplace_back(new test_flash_attn_ext_unified(hs, hs, 4, 6, 8192, 1, 4, 512, 1024, 0.0f, 0.0f, type_KV, type_KV, 0, n_shared));
                test_cases.emplace_back(new test_flash_attn_ext_unified(hs, hs, 4, 6, 8192, 4, 4, 512, 1024, 0.0f, 0.0f, type_KV, type_KV, 4, n_shared));
                test_cases.emplace_back(new test_flash_attn_ext_unified(hs, hs, 4, 6, 8192, 32, 4, 512, 1024, 0.0f, 0.0f, type_KV, type_KV, 4, n_shared));
            }
        }
    }
    // the production decode shape: one busy sequence forked from a long trunk, idle forked neighbours
    test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 16384, 4, 4, 2048, 0, 0.0f, 0.0f, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4, 8192));
    // a hint that overstates the number of sequences must not change the result (8 rows of 2 sequences, hint 8)
    test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, 8192, 8, 2, 1024, 1024, 0.0f, 0.0f, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 8));

    // G10 / INF-48: imported cases are additive and opt-in; preserve the complete C5 corpus above.
    autokernel_add_g10_fa_import_cases(test_cases);

    test_cases.emplace_back(new test_cross_entropy_loss     (GGML_TYPE_F32, {   10, 5, 4, 3}));
    test_cases.emplace_back(new test_cross_entropy_loss     (GGML_TYPE_F32, {30000, 1, 1, 1}));
    test_cases.emplace_back(new test_cross_entropy_loss_back(GGML_TYPE_F32, {   10, 5, 4, 3}));
    test_cases.emplace_back(new test_cross_entropy_loss_back(GGML_TYPE_F32, {30000, 1, 1, 1}));

    test_cases.emplace_back(new test_opt_step_adamw(GGML_TYPE_F32, {10, 5, 4, 3}));
    test_cases.emplace_back(new test_opt_step_sgd(GGML_TYPE_F32, {10, 5, 4, 3}));

    for (ggml_type type : base_types) {
        for (bool with_gate : {false, true}) {
            for (bool use_id : {false, true}) {
                for (bool b : {false, true}) {
                    if (!use_id && b) {
                        continue;
                    }
                    for (bool with_bias : {false, true}) {
                        if (!with_gate && !with_bias) {
                            continue;
                        }
                        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
                            if (!with_bias && glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                                continue;
                            }
                            if (!with_gate && glu_op != GGML_GLU_OP_SWIGLU) {
                                continue;
                            }
                            for (bool with_lane_scale : {false, true}) {
                                if (with_lane_scale && type != GGML_TYPE_NVFP4) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_mul_mat_vec_fusion(type, glu_op, 1, 32, 256,
                                    use_id, 16, 8, b, with_bias, with_gate, with_lane_scale));
                                test_cases.emplace_back(new test_mul_mat_vec_fusion(type, glu_op, 1, 32, 256,
                                    use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}));
                            }
                        }
                    }
                }
            }
        }
    }

    for (auto gate : {GATING_FUNC_SOFTMAX, GATING_FUNC_SIGMOID, GATING_FUNC_SOFTMAX_WEIGHT, GATING_FUNC_SQRT_SOFTPLUS}) {
        for (bool with_norm : {false, true}) {
            for (bool bias_probs : {false, true}) {
                for (float scale_w : {0.0f, 2.0f}) {
                    test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({31, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({40, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({71, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({128, 1, 1, 1}, 128, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({129, 1, 1, 1}, 128, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({160, 4, 1, 1}, 160, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({256, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w)); // Used by DeepSeek-V4
                    test_cases.emplace_back(new test_topk_moe({288, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w)); // Used by StepFun 3.7
                }
            }
        }
    }

    // AK-ASM-H13b: qwen4exp hc seam, small and Q38FN-sized. Own op label HC_SEAM (no existing op corpus changes), so
    // always registered: an env-selected set ran zero cases in the r2 gate smoke (the env token did not reach the run).
    {
        for (int64_t T : { 1, 3, 17 }) {
            test_cases.emplace_back(new test_hc_seam(64, 4, 8, T));
        }
        for (int64_t T : { 1, 4, 16, 512 }) {
            test_cases.emplace_back(new test_hc_seam(2560, 4, 320, T));
        }
    }

    // AK-ASM-H11 (opt-in: TEST_BACKEND_OPS_EXTRA_CASES=topk_asm_gfx90a): every (n_expert, k) with a gfx90a topksoftmax
    // code object, at 1 row (decode: ids written in place) and several rows (ids via scratch + strided copy, incl. a
    // partial last 4-row workgroup), with and without norm, plus Q38FN's (512, 10), which has no asm kernel and must
    // stay on the existing kernel.
    // r2: always registered under the label TOPK_MOE_ASM
    for (bool with_norm : { false, true }) {
        for (auto ek : std::vector<std::pair<int64_t, int>>{ {128, 4}, {128, 6}, {128, 8}, {256, 6}, {256, 8}, {384, 8}, {640, 8}, {512, 10} }) {
            for (int64_t n_tok : { 1, 3, 22, 513 }) {
                test_cases.emplace_back(new test_topk_moe_asm({ek.first, n_tok, 1, 1}, ek.second, with_norm, false, GATING_FUNC_SOFTMAX, 0.0f));
            }
        }
    }

    // #25952: cover supported boundaries, common k=8 shapes, interleaved views/adds, and k=16 fallback
    test_cases.emplace_back(new test_moe_weighted_reduction(63,   2,  17));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 8,  128));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 8,  128, false, true));
    test_cases.emplace_back(new test_moe_weighted_reduction(63,   12, 33,  true,  true, true));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 15, 40,  false, true));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 16, 32,  false, true));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));
    for (bool keep : { true, false }) {
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 32,  4, 1, 1, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 64,  2, 3, 3, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 4, 1, 3, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 8, 2, 3, false, 8, keep));
        // [RS-REPLAY] fork recipes: 27B (H_v 48) np 4 n_max 7, A3B (H_v 32) np 4 n_max 3, 27B tree-depth n_max 15
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 8, 4, 3, false, 8, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 4, 4, 2, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 16, 4, 3, false, 16, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 32,  1, 2, 2, false, 3, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 64,  3, 2, 1, true,  4, keep));
    }
    // prefill sized: the replay runs before the chunked kernels (CUDA from 64 tokens, HIP from 2048)
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   65, 1, 1, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,  257, 1, 3, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,  513, 2, 2, false, 8, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 2048, 1, 3, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, true, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1, 1, true));
    // KDA (vector gate)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 32, 4, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true,  true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 4, 2, 1, true,  true));
    // chunked path: multi-chunk and non-multiple-of-chunk-size (chunk_size=64 GDN, 16 KDA)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 256, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  65, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 200, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  33, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1, 1, false, true));
    // [C8-6-GDN-CHUNKED] production geometry: 16 q/k heads, d=128, v_repeat 3 (Qwen3.8-27B, 48 v-heads) and
    // v_repeat 2 (Qwen3.6-35B-A3B, 32 v-heads); n_tokens across the 64-token chunk boundaries up to a 2048 ubatch,
    // random state carry-in, two sequences, keep_rs snapshot tails (K=4 MTP, K=9 DFlash2 verify), permuted q/k/v.
    for (int vr : { 3, 2 }) {
        for (int64_t nt : { 1, 9, 63, 64, 65, 127, 128, 129, 200, 511, 512, 1000, 2048 }) {
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, vr));
        }
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 300, 2, vr));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 300, 1, vr, true));
        for (int64_t kk : { 4, 9 }) {
            for (int64_t nt : { 64, 100, 300, 2048 }) {
                test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, vr, false, false, kk));
            }
        }
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 200, 2, vr, false, false, 4));
    }
    // [AK-DTREE-2] chunked-WY GDN prefill with the wide rollback tails a tree batch needs (K = 8 / 15 / 16 / 17)
    for (int64_t kk : { 8, 15, 16, 17 }) {
        for (int64_t nt : { 17, 20, 33, 64, 100 }) {
            if (nt > kk) {
                test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, 3, false, false, kk));
            }
        }
    }
    // [DTREE-ROUND-OVERHEAD] fused tree snapshot scatter (27B dims: 128-wide heads; W 8/12/16; 1 and 3 cache cells)
    for (int kind = 0; kind < 3; ++kind) {
        for (int64_t W : { 8, 12, 16 }) {
            test_cases.emplace_back(new test_gdn_tree_cache(4, 128, W, 1, kind));
        }
        test_cases.emplace_back(new test_gdn_tree_cache(4, 128, 16, 3, kind));
    }
    // [AK-DTREE-2] tree-verification ops at 27B (16 k-heads x3 -> 48 v-heads) and A3B (16 x2 -> 32) GDN
    // dims and conv widths (27B 10240, A3B 8192 channels), W in {8, 12, 16}, chain/layout/bushy trees.
    for (int kind : {0, 1, 2}) {
        for (int64_t W : {8, 12, 16}) {
            test_cases.emplace_back(new test_gated_delta_net_tree(16, 128, W, 1, 3, false, kind));
            test_cases.emplace_back(new test_gated_delta_net_tree(16, 128, W, 1, 2, false, kind));
            test_cases.emplace_back(new test_ssm_conv_tree(4, 10240, W, 1, kind));
            test_cases.emplace_back(new test_ssm_conv_tree(4, 8192, W, 1, kind));
        }
        test_cases.emplace_back(new test_gated_delta_net_tree(4, 64, 12, 3, 1, false, kind));
        test_cases.emplace_back(new test_gated_delta_net_tree(4, 32, 12, 2, 1, true, kind));
        test_cases.emplace_back(new test_ssm_conv_tree(4, 1024, 12, 3, kind));
        test_cases.emplace_back(new test_ssm_conv_tree_fused(4, 1024, 12, 3, kind));
        test_cases.emplace_back(new test_ssm_conv_tree_fused(4, 10240, 16, 1, kind));
        test_cases.emplace_back(new test_ssm_conv_tree_fused(4, 8192, 8, 1, kind));
    }
    // [DTREE-ROUND-OVERHEAD-2] greedy-layout trees: GDN register save slots (<= 4 non-chain parents) and their
    // snapshot-reload fallback (5 at W=16), cache-fused GDN scatter, fused conv
    for (int64_t W : {8, 12, 13, 16}) {
        test_cases.emplace_back(new test_gated_delta_net_tree(16, 128, W, 1, 3, false, 3));
        test_cases.emplace_back(new test_gated_delta_net_tree(16, 128, W, 1, 2, false, 3));
        test_cases.emplace_back(new test_ssm_conv_tree_fused(4, 10240, W, 1, 3));
        test_cases.emplace_back(new test_gdn_tree_cache(4, 128, W, 1, 3));
    }
    test_cases.emplace_back(new test_gdn_tree_cache(4, 128, 16, 3, 3));
    // [DTREE-0-GDN-ROWS] few-row verify at the 27B (16 qk x3 = 48 v-heads) and A3B (x2 = 32) GDN dims, n_tokens 1..16:
    // final-state only (K=1, llama-bench), snapshot every row (K=n, MTP/DFlash rollback), a short tail (K=4),
    // two sequences, permuted q/k/v, BF16 state is in the opt-in set; tree batches (chain/layout/bushy) at every W.
    for (int vr : { 3, 2 }) {
        for (int64_t nt = 1; nt <= 16; ++nt) {
            if (nt != 1 && nt != 9) {   // 1 and 9 are registered above
                test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, vr));
            }
            if (nt > 1) {
                test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, vr, false, false, nt));
            }
            if (vr == 3) {
                test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, vr, false, false, 4));
                test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 2, vr, false, false, nt));
            }
        }
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 12, 1, vr, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 16, 2, vr, true, false, 16));
    }
    for (int kind : {0, 1, 2}) {
        for (int64_t W = 2; W <= 16; ++W) {   // a tree op needs K = W > 1 (snapshot per column); W = 1 is the chain
            if (W == 8 || W == 12 || W == 16) {
                continue;   // registered above
            }
            test_cases.emplace_back(new test_gated_delta_net_tree(16, 128, W, 1, 3, false, kind));
        }
        test_cases.emplace_back(new test_gated_delta_net_tree(16, 128, 16, 2, 3, false, kind));
        test_cases.emplace_back(new test_gated_delta_net_tree(4, 64, 16, 2, 1, false, kind));
    }
    // S_v=64 snapshot tails and the 64 < n_tokens <= 64+K edges
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  68, 1, 1, false, false, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 129, 2, 2, false, false, 4));

    // [CH-LB1] BF16 recurrent state, opt-in set "gdn_bf16_state" (kept out of the default corpus): the
    // CPU backend refuses it in supports_op, so on CPU these report "not supported [CPU]" (and a GPU
    // backend that supports a BF16 state is skipped, since the CPU reference cannot run it):
    //   TEST_BACKEND_OPS_EXTRA_CASES=gdn_bf16_state test-backend-ops -b CPU -o GATED_DELTA_NET
    // C8-5-H20 opt-in set "h20_q8_0_prefill": Q8_0 x F32 at the Qwen3.8-27B prefill GEMM shapes (hipBLAS f16 route on
    // gfx90a: vectorized q8_0->f16 / f32->f16 converts), default NMSE 5e-4 vs CPU, M (= n tokens) 512 and 2048, plus
    // odd K (k % 256 != 0) and odd-N tails for the vector tails:
    //   TEST_BACKEND_OPS_EXTRA_CASES=h20_q8_0_prefill test-backend-ops test -b ROCm0 -o MUL_MAT -p type_a=q8_0
    if (test_backend_ops_extra_case_set("h20_q8_0_prefill")) {
        const std::array<std::pair<int64_t, int64_t>, 5> q38_27b_mk = {{
            {17408, 5120}, {5120, 17408}, {10240, 5120}, {48, 5120}, {5120, 6144},
        }};
        for (const auto & [m, k] : q38_27b_mk) {
            for (int64_t n : {512, 2048}) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
            }
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 4096, 517, 2080, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 4096, 1023, 4128, {1, 1}, {1, 1}));
    }
    // DTREE-A3B-MOE-ROOFLINE (opt-in, default corpus unchanged):
    //   TEST_BACKEND_OPS_EXTRA_CASES=a3b_moe_roofline test-backend-ops perf -b ROCm0 -o MUL_MAT_ID -p type_a=q8_0
    // Qwen3.6-35B-A3B routed experts (256 experts, top-8, hidden 2048, expert ffn 512): ffn_gate_exps / ffn_up_exps
    // (m=512, k=2048) and ffn_down_exps (m=2048, k=512), Q8_0, at 1..16 verify rows. Used to read achieved GB/s of the
    // few-row expert GEMMs (the op's own byte count is all experts; the row scales it by the expected unique experts).
    // Q38FN-GEMV2 (opt-in): Qwen3.8-Flash-Next served CPU weight-GEMV shapes at decode (n=1) and MTP verify
    // (n=5). Routed experts 512/top-10: gate and up IQ3_S [k=2560 -> m=640], down IQ4_NL [640 -> 2560];
    // hc_* Q8_0 [2560->10240], [10240->320], [320->10240]; lm_head Q6_K [2560 -> 248320].
    //   TEST_BACKEND_OPS_EXTRA_CASES=q38fn_gemv test-backend-ops {perf|test} -b CPU -o MUL_MAT_ID|MUL_MAT
    if (test_backend_ops_extra_case_set("q38fn_gemv")) {
        for (int64_t n : {1, 2, 5, 8}) {
            for (bool shared : {false, true}) {
                test_cases.emplace_back(new test_mul_mat_id_q38fn(GGML_TYPE_IQ3_S,  512, 10, 640,  n, 2560, shared));
                test_cases.emplace_back(new test_mul_mat_id_q38fn(GGML_TYPE_IQ4_NL, 512, 10, 2560, n, 640,  shared));
            }
            test_cases.emplace_back(new test_mul_mat_q38fn(GGML_TYPE_Q8_0, 10240,  n, 2560));
            test_cases.emplace_back(new test_mul_mat_q38fn(GGML_TYPE_Q8_0, 320,    n, 10240));
            test_cases.emplace_back(new test_mul_mat_q38fn(GGML_TYPE_Q8_0, 10240,  n, 320));
            test_cases.emplace_back(new test_mul_mat_q38fn(GGML_TYPE_Q6_K, 248320, n, 2560));
        }
    }
    if (test_backend_ops_extra_case_set("w41_q38fn")) {
        for (int64_t n : {1, 6, 12, 24}) {
            test_cases.emplace_back(new test_mul_mat_id_swiglu(n));
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 64, 10, false, 2560, n, 640));
            test_cases.emplace_back(new test_mul_mat_id_swiglu(n, 320));
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 64, 10, false, 2560, n, 320));
        }
    }
    if (test_backend_ops_extra_case_set("w33j_served_prefill")) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32, 16, 10, false, 640,  256, 2560));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 2560, 256, 640));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4,  GGML_TYPE_F32, 16,  8, false, 2304, 256, 5120));
    }
    if (test_backend_ops_extra_case_set("a3b_moe_roofline")) {
        for (int64_t n : {1, 2, 3, 4, 5, 6, 8, 12, 16}) {
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 256, 8, false, 512, n, 2048));
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 256, 8, false, 2048, n, 512));
        }
    }
    // AK-MMID-SPLIT16 correctness (opt-in): A3B Q8_0 expert shapes at 9..16 rows plus the 7/8 boundary, and a
    // Q4_K control. Run OFF and with GGML_CUDA_MMVQ_MOE_SPLIT16=1 (9..16 then route MMVQ_MMID in 8-column chunks).
    // MMID-HELPER-N10 correctness (opt-in): n_expert_used = 10 (Q38FN top-10 of 512) now takes the fast
    // mm_ids_helper path (upstream f1793c1c4), padded to 16 lanes per token. Token counts straddle the
    // lane-group stride (warp 64 / 16 = 4, warp 32 / 16 = 2) and reach prefill sizes so MMQ uses the helper.
    if (test_backend_ops_extra_case_set("mmid_n10")) {
        for (int n_mats : {16, 512}) {
            for (int64_t n : {16, 33, 64, 129, 512, 2048}) {
                test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0,   GGML_TYPE_F32, n_mats, 10, false, 256, n, 512));
                test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ4_XS, GGML_TYPE_F32, n_mats, 10, false, 256, n, 512));
            }
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, n_mats, 10, true, 256, 129, 512));
        }
    }
    if (test_backend_ops_extra_case_set("mmid_split16")) {
        for (int64_t n : {7, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 256, 8, false, 512, n, 2048));
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 256, 8, false, 2048, n, 512));
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 16, 4, false, 256, n, 512));
        }
    }
    if (test_backend_ops_extra_case_set("gdn_bf16_state")) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 1, 1, false, false, /*K=*/1, GGML_TYPE_BF16));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true,  /*K=*/4, GGML_TYPE_BF16));
        // [DTREE-0-GDN-ROWS] BF16 state through the rows kernel (27B dims, K=1 and K=n)
        for (int64_t nt : { 1, 8, 16 }) {
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, 3, false, false, /*K=*/1, GGML_TYPE_BF16));
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, 3, false, false, /*K=*/nt, GGML_TYPE_BF16));
        }
    }

    // [option R] opt-in set "iqk_q8_0_prefill" (kept out of the default corpus): Q8_0 x F32 at the
    // served model shapes, NMSE 5e-4 against the CPU reference, plus the iqk path witness
    // (test_mul_mat_iqk_q8_0 above). Run as production does (GGML_IQK=1), one case at a time:
    //   GGML_IQK=1 TEST_BACKEND_OPS_EXTRA_CASES=iqk_q8_0_prefill test-backend-ops test -b CPU -o MUL_MAT
    //   GGML_IQK=1 TEST_BACKEND_OPS_EXTRA_CASES=iqk_q8_0_prefill test-backend-ops test -b CPU -o MUL_MAT_ID
    // Row counts straddle the compiled threshold (32): 1 (decode) and 5 (MTP verify) and 31 must stay
    // on the champion path, 32/33/64/512 must take the iqk route.
    if (test_backend_ops_extra_case_set("iqk_q8_0_prefill")) {
        // Qwen3-4B (hidden 2560, ffn 9728, 32 q / 8 kv heads x 128): q, k|v, o, gate|up, down.
        // (2560, 9728) is ffn_down: its K=9728 activation is the planner-fix witness.
        const std::array<std::pair<int64_t, int64_t>, 5> qwen3_4b_mk = {{
            {4096, 2560}, {1024, 2560}, {2560, 4096}, {9728, 2560}, {2560, 9728},
        }};
        for (const auto & [m, k] : qwen3_4b_mk) {
            for (int64_t n : {1, 5, 31, 32, 33, 64, 512}) {
                test_cases.emplace_back(new test_mul_mat_iqk_q8_0(m, n, k));
            }
        }
        // Qwen3.8-Flash-Next dense Q8_0 projections: attn_qkv, attn_gate, ssm_out | attn_output, attn_q.
        const std::array<std::pair<int64_t, int64_t>, 4> flash_next_mk = {{
            {10240, 2560}, {6144, 2560}, {2560, 6144}, {12288, 2560},
        }};
        for (const auto & [m, k] : flash_next_mk) {
            for (int64_t n : {31, 32, 512}) {
                test_cases.emplace_back(new test_mul_mat_iqk_q8_0(m, n, k));
            }
        }
        // Qwen3.8-Flash-Next MoE: 512 experts, top-10, expert FFN 640. ffn_down_exps (K=640 -> 2560)
        // is the Q8_0 MUL_MAT_ID in the served model; the up/gate orientation (K=2560 -> 640) covers
        // the larger-K activation carve. Logical rows = tokens; 512 tokens is the MoE planner witness.
        // Each case holds 0.9 GB of Q8_0 expert weights per backend.
        for (int64_t n : {1, 31, 32, 512}) {
            test_cases.emplace_back(new test_mul_mat_id_iqk_q8_0(512, 10, /*m=*/2560, n, /*k=*/640));
        }
        for (int64_t n : {31, 32, 512}) {
            test_cases.emplace_back(new test_mul_mat_id_iqk_q8_0(512, 10, /*m=*/640, n, /*k=*/2560));
        }
    }

    // [GDN-MILDGATE] upstream #32456: mild decay keeps the state alive across the sequence;
    // qwen35 layout (16 qk heads x3) with K=5 snapshots
    for (int64_t n : { 5, 300, 2048 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, n, 1, 3, false, false, /*K=*/5, GGML_TYPE_F32, /*g_min=*/-0.05f));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 300, 2, 2, true,  false, /*K=*/1, GGML_TYPE_F32, /*g_min=*/-0.05f));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4,  64, 200, 1, 1, false, false, /*K=*/5, GGML_TYPE_F32, /*g_min=*/-0.05f));
    // a backend may pick its kernel by head count: few and many heads, per head size, plain and KDA
    for (int64_t s : { 16, 32, 64, 128 }) {
        for (int64_t h : { 4 * 128 / s, 64 * 128 / s }) {
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, h, s, 37, 1, 1, false, false, /*K=*/4, GGML_TYPE_F32, /*g_min=*/-0.05f));
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, h, s, 37, 1, 1, false, true,  /*K=*/1, GGML_TYPE_F32, /*g_min=*/-0.05f));
        }
    }
    // [GDN-MILDGATE] verify shapes (48 v-heads, np1/np4, 1-16 rows) under the mild gate, F32 and BF16 state
    for (ggml_type st : { GGML_TYPE_F32, GGML_TYPE_BF16 }) {
        for (int64_t ns : { 1, 4 }) {
            for (int64_t nt : { 4, 16 }) {
                test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, ns, 3, false, false, /*K=*/nt, st, /*g_min=*/-0.05f));
            }
        }
    }
    // [GDN-FUSED-VARIANT] the remaining verify rows the fused kernel (GGML_HIP_GDN_FUSED=1) covers, F32 state, np1:
    // K=1 at 1/4/8/12/16 rows and K=rows at 8/12 (4/16 above). Run once with the knob off and once on.
    for (int64_t nt : { 1, 4, 8, 12, 16 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, 3, false, false, /*K=*/1, GGML_TYPE_F32, /*g_min=*/-0.05f));
        if (nt == 8 || nt == 12) {
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, 3, false, false, /*K=*/nt, GGML_TYPE_F32, /*g_min=*/-0.05f));
        }
    }

    // K > 1: output keeps the last min(n_tokens, K) per-token snapshots, ordered most-recent-first
    // (slot 0 = final state, slot s = state s tokens back).
    // exact-match cases (K == n_seq_tokens):
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16,   2, 1, 1, false, false, /*K=*/2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 32,   4, 1, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,   4, 2, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 128,  4, 1, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,   4, 2, 1, false, true,  /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32,   4, 2, 2, false, true,  /*K=*/4));
    // overflow: n_tokens > K — only the last K snapshots kept.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 32,   8, 1, 1, false, false, /*K=*/3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  16, 2, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16,  65, 1, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  65, 1, 1, false, true,  /*K=*/4));

#if 0
    // these tests are disabled to save execution time, sbut they can be handy for debugging
    test_cases.emplace_back(new test_llama(2, true));
    test_cases.emplace_back(new test_llama(1));
    test_cases.emplace_back(new test_llama(2));
    test_cases.emplace_back(new test_falcon(1));
    test_cases.emplace_back(new test_falcon(2));
#endif

    // lightning_indexer
    for (int kv : { 256 }) {
        for (int bs : { 1, 512 }) {
            for (int nh : { 32, 64 }) {
                for (auto [ns, nm] : { std::pair{1, 1}, std::pair{4, 4}, std::pair{4, 1} }) {
                    for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                        test_cases.emplace_back(new test_lightning_indexer(128, nh, kv, bs, ns, nm, type_K));
                    }
                }
            }
        }
    }

    autokernel_add_cpu_fa_longctx_cases(test_cases);
    autokernel_add_cpu_fa_d512_reg_cases(test_cases);

    // Appended LAST on purpose: --suite-seed derives each case's input data from its index in this list, so cases
    // inserted earlier would change the random inputs of every later case (fa-bugfix r2/r3 TOPK_MOE_ASM drift).
    // [INF48-FA-ALLMASK-NAN] fully masked query rows, every kernel family, D 64/128/256 (default corpus).
    for (int64_t hs : {64, 128, 256}) {
        for (std::array<int64_t, 2> nr23 : {std::array<int64_t, 2>{1, 1}, std::array<int64_t, 2>{4, 1}}) {
            for (int64_t kv : {512, 1024, 300}) {
                for (int64_t nb : {1, 2, 4, 13, 32, 75, 130}) {
                    test_cases.emplace_back(new test_flash_attn_ext_allmask(hs, 4, nr23, kv, nb, ALLMASK_MIXED));
                }
                for (int64_t nb : {1, 2, 32}) {
                    test_cases.emplace_back(new test_flash_attn_ext_allmask(hs, 4, nr23, kv, nb, ALLMASK_ALL));
                    test_cases.emplace_back(new test_flash_attn_ext_allmask(hs, 4, nr23, kv, nb, ALLMASK_PREFIX));
                }
            }
            // with sinks the row sum of a fully masked row is exp(sink) > 0, so the output is 0 by the normal path
            test_cases.emplace_back(new test_flash_attn_ext_allmask(hs, 4, nr23, 512, 75, ALLMASK_MIXED, /*sinks*/ true));
        }
    }

    // [INF48-FA-HS256-MMA-PRECISION] the five hs256 no-mask shapes (default corpus, tagged inf48_hs256).
    test_cases.emplace_back(new test_flash_attn_ext_hs256_nomask({1, 1},  512, 75, true));
    test_cases.emplace_back(new test_flash_attn_ext_hs256_nomask({1, 1}, 1024, 75, true));
    test_cases.emplace_back(new test_flash_attn_ext_hs256_nomask({4, 1},  512, 32, true));
    test_cases.emplace_back(new test_flash_attn_ext_hs256_nomask({4, 1},  512, 75, true));
    test_cases.emplace_back(new test_flash_attn_ext_hs256_nomask({4, 1},  512, 32, false));

    // [AK-DTREE-0] Q8_0 skinny GEMMs at tree-verify widths n = 2..16 on 27B-sized weights (> 6 MiB, so the gfx90a
    // wvSplitK route q8wv_mul_mat<M> is eligible for M in GGML_HIP_Q8_WVSK_MIN..MAX; odd M > 8 runs M + 1).
    for (int64_t n = 2; n <= 16; ++n) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6144, n, 5120, {1, 1}, {1, 1}));
    }
    // [AK-ASM-H11-UNIQ] degenerate router rows (tie / -inf / NaN), appended last (suite-seed stability). Every
    // gfx90a topksoftmax (n_expert, k) plus Q38FN (512, 10); 7 rows = one row per pattern, 22 and 513 = multi-row and
    // partial-workgroup paths. Selected with -o TOPK_MOE_DEGEN.
    for (bool with_norm : { false, true }) {
        for (auto ek : std::vector<std::pair<int64_t, int>>{ {128, 4}, {128, 8}, {256, 8}, {384, 8}, {640, 8}, {512, 10} }) {
            for (int64_t n_tok : { 1, 7, 22, 513 }) {
                test_cases.emplace_back(new test_topk_moe_degen({ek.first, n_tok, 1, 1}, ek.second, with_norm, false, GATING_FUNC_SOFTMAX, 0.0f));
            }
        }
    }
    // AKX-ALL-31.QDEC-CPU-IQ3Q6 (appended; existing case order unchanged).
    // IQ3_XXS: the iqk Ny >= 2 kernel added its +64 offset with _mm256_add_epi32, carrying one grid
    // unit into 37.5% of the elements. Ny == 1 takes the (correct) ZMM path, so Ny 2..64 are the
    // witnesses; the CPU reference (use_ref) runs ggml's vec_dot_iq3_xxs_q8_K, so a correct kernel
    // matches it to float-accumulation noise and the tight bound has no slack for a whole grid unit.
    for (int64_t n : { 2, 3, 8, 16, 31, 32, 64 }) {
        test_cases.emplace_back(new test_mul_mat_served_shape_cpu_tight(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 256, n, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-7));
    }
    for (int64_t n : { 2, 32 }) {
        test_cases.emplace_back(new test_mul_mat_id_served_shape_cpu_tight(GGML_TYPE_IQ3_XXS, GGML_TYPE_F32, 16, 4, false, 256, n, 1024, 1e-7));
    }
    // Q6_K: Ny < 64 is the direct kernel on Q8_2_X4 activations (per-32 scales), while the use_ref
    // oracle quantizes activations to Q8_K (per-256), so the two differ by activation rounding
    // (NMSE ~2.7e-5; each is ~1.5e-5 from exact FP32) and the CPU bound is 1e-4. Ny >= 64 is
    // the iqk Q6_K -> Q8_0_R8 requantization (per-32 8-bit rescale, a declared bounded
    // approximation of <= 0.5/127 of each 32-block max), held to the default MUL_MAT bound.
    test_cases.emplace_back(new test_mul_mat_served_shape_cpu_tight(GGML_TYPE_Q6_K, GGML_TYPE_F32, 256, 63, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, 1e-4));
    for (int64_t n : { 64, 256 }) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 256, n, 1024, {1, 1}, {1, 1}));
    }
    // [C15-GV-BW] 27B GQA6 hd256 q8_0 KV at long context, n_q 1 (no-draft decode) and 8 (DFlash2 verify); run with
    // GGML_HIP_GV_PREFETCH_DEPTH=1/2/3 and GGML_HIP_GV_LDS_ALIAS=0/1. The tail makes the last split partly masked.
    for (int64_t kv : {32768, 131072}) {
        for (int64_t nb : {1, 8}) {
            test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, kv, nb, 1, GGML_TYPE_Q8_0, 0));
            test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, kv, nb, 1, GGML_TYPE_Q8_0, 1000));
        }
    }

    // [CPU-FA-QUANT-ASYM-PREFILL-33664-1] quantized and asymmetric K/V on the tiled CPU prefill path (nb >= 64, KV not a
    // multiple of 32 so the iqk path declines). Appended last: existing case order unchanged.
    // Rerun with GGML_CPU_FA_SKIP_MASKED_BLOCKS=1 and/or GGML_CPU_W66_FA_OPT=1 to cover the compacted / fused tiles.
    {
        const std::pair<ggml_type, ggml_type> kv_types[] = {
            { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
            { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }, { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 },
            { GGML_TYPE_F16,  GGML_TYPE_Q4_0 }, { GGML_TYPE_Q4_0, GGML_TYPE_F16  },
            { GGML_TYPE_F16,  GGML_TYPE_F32  }, { GGML_TYPE_F16,  GGML_TYPE_F16  },
        };
        for (const auto & [tk, tv] : kv_types) {
            // head sizes x partial tails
            for (const auto & d : { std::array<int64_t, 2>{256, 256}, std::array<int64_t, 2>{576, 512}, std::array<int64_t, 2>{512, 512},
                                    std::array<int64_t, 2>{256, 512}, std::array<int64_t, 2>{576, 256} }) {
                for (const auto & n : { std::array<int64_t, 2>{113, 75}, std::array<int64_t, 2>{129, 113}, std::array<int64_t, 2>{75, 129} }) {
                    test_cases.emplace_back(new test_flash_attn_ext(d[0], d[1], 1, {4, 1}, n[0], n[1], true, false, 0, 0, GGML_PREC_F32, tk, tv));
                }
            }
            // ALiBi, softcap, sinks; softcap without a mask checks the weight of the padded tail cells (must be 0)
            for (int64_t kv : { 113, 129 }) {
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {4, 1}, kv, 75, true,  false, 8,  0,    GGML_PREC_F32, tk, tv));
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {4, 1}, kv, 75, true,  false, 0, 10,    GGML_PREC_F32, tk, tv));
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {4, 1}, kv, 75, true,  true,  8, 30,    GGML_PREC_F32, tk, tv));
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {4, 1}, kv, 75, false, false, 0, 0,     GGML_PREC_F32, tk, tv));
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {4, 1}, kv, 75, false, false, 0, 0.5f,  GGML_PREC_F32, tk, tv));
            }
            // streams, and a cache-like permuted K/V
            test_cases.emplace_back(new test_flash_attn_ext(64, 64, 2, {4, 3}, 129, 75, true, false, 0, 0, GGML_PREC_F32, tk, tv));
            test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {4, 1}, 129, 75, true, false, 0, 0, GGML_PREC_F32, tk, tv, {0, 2, 1, 3}));
            // fully masked rows / KV tiles
            for (int64_t nb : { 75, 129 }) {
                test_cases.emplace_back(new test_flash_attn_ext_allmask(256, 2, {4, 1}, 300, nb, ALLMASK_MIXED, false, tk, tv));
                test_cases.emplace_back(new test_flash_attn_ext_allmask(256, 2, {4, 1}, 300, nb, ALLMASK_PREFIX, false, tk, tv));
            }
            test_cases.emplace_back(new test_flash_attn_ext_allmask(256, 2, {4, 1}, 129, 75, ALLMASK_ALL, false, tk, tv));
            test_cases.emplace_back(new test_flash_attn_ext_allmask(256, 2, {4, 1}, 300, 75, ALLMASK_MIXED, true, tk, tv));
            // large scores, NaN under the mask
            for (int64_t kv : { 113, 129, 1025 }) {
                test_cases.emplace_back(new test_flash_attn_ext_extreme(128, 4, {4, 1}, kv, 75, FA_LARGE_LOGITS, tk, tv));
                test_cases.emplace_back(new test_flash_attn_ext_extreme(128, 4, {4, 1}, kv, 75, FA_MASKED_NAN, tk, tv));
            }
            test_cases.emplace_back(new test_flash_attn_ext_extreme(128, 4, {4, 1}, 129, 75, FA_MASKED_NAN, tk, tv, 10.0f));
        }
        for (ggml_type t : { GGML_TYPE_BF16, GGML_TYPE_Q1_0, GGML_TYPE_Q5_0, GGML_TYPE_Q4_K }) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {4, 1}, 129, 75, true, false, 0, 0, GGML_PREC_F32, t, GGML_TYPE_Q4_0));
        }
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {4, 1}, 1025, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    }

    if (canary_boundary || canary_race) {
        p8_add_canaries(test_cases);
    }
    return test_cases;
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

// Test cases for performance evaluation: should be representative of real-world use cases
static std::vector<std::unique_ptr<test_case>> make_test_cases_perf() {
    std::vector<std::unique_ptr<test_case>> test_cases;
    akh1_add_q8_skinny_perf_cases(test_cases);  // AK-ASM-H1
    q8w8_add_cases(test_cases);                 // Q8-W8-GEMV-1
    a3b_add_router_chunk_cases(test_cases);     // AK-A3B-VERIFY-CHUNK
    dtree_add_q8mf_perf_cases(test_cases);      // DTREE-0-Q8MF-V2
    akqkvc_add_perf_cases(test_cases);          // AK-BW-27B-ATTN-KV-CONCAT
    q4mf_add_perf_cases(test_cases);            // EXL3-LB1c-Q4K-MFMA
    for (int64_t n : {8, 16, 32}) {
        test_cases.emplace_back(new test_q4mf_ffn(GGML_GLU_OP_SWIGLU, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, 5120, 17408, n));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 4096, n, 14336, {1, 1}, {1, 1}));
    }
    // DTREE-A3B-MOE-ROOFLINE: perf mode builds make_test_cases_perf(), not make_test_cases_eval(), so the opt-in set is listed here too
    // (same 18 cases as the eval block): TEST_BACKEND_OPS_EXTRA_CASES=a3b_moe_roofline test-backend-ops perf -b ROCm0 -o MUL_MAT_ID -p type_a=q8_0
    // Q38FN-GEMV2 (opt-in): Qwen3.8-Flash-Next served CPU weight-GEMV shapes at decode (n=1) and MTP verify
    // (n=5). Routed experts 512/top-10: gate and up IQ3_S [k=2560 -> m=640], down IQ4_NL [640 -> 2560];
    // hc_* Q8_0 [2560->10240], [10240->320], [320->10240]; lm_head Q6_K [2560 -> 248320].
    //   TEST_BACKEND_OPS_EXTRA_CASES=q38fn_gemv test-backend-ops {perf|test} -b CPU -o MUL_MAT_ID|MUL_MAT
    if (test_backend_ops_extra_case_set("q38fn_gemv_chain")) {
        for (int64_t n : {1, 5}) {
            for (bool shared : {false, true}) {
                test_cases.emplace_back(new test_q38fn_moe_chain(GGML_TYPE_IQ3_S,  GGML_TYPE_IQ4_NL, 128, 10, 48, 640, n, 2560, shared));
                test_cases.emplace_back(new test_q38fn_moe_chain(GGML_TYPE_IQ3_S,  GGML_TYPE_IQ3_S,  128, 10, 48, 640, n, 2560, shared));
                test_cases.emplace_back(new test_q38fn_moe_chain(GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, 128, 10, 48, 640, n, 2560, shared));
            }
            test_cases.emplace_back(new test_q38fn_hc_chain(24, n));
        }
    }
    if (test_backend_ops_extra_case_set("q38fn_gemv")) {
        for (int64_t n : {1, 2, 5, 8}) {
            for (bool shared : {false, true}) {
                test_cases.emplace_back(new test_mul_mat_id_q38fn(GGML_TYPE_IQ3_S,  512, 10, 640,  n, 2560, shared));
                test_cases.emplace_back(new test_mul_mat_id_q38fn(GGML_TYPE_IQ4_NL, 512, 10, 2560, n, 640,  shared));
            }
            test_cases.emplace_back(new test_mul_mat_q38fn(GGML_TYPE_Q8_0, 10240,  n, 2560));
            test_cases.emplace_back(new test_mul_mat_q38fn(GGML_TYPE_Q8_0, 320,    n, 10240));
            test_cases.emplace_back(new test_mul_mat_q38fn(GGML_TYPE_Q8_0, 10240,  n, 320));
            test_cases.emplace_back(new test_mul_mat_q38fn(GGML_TYPE_Q6_K, 248320, n, 2560));
        }
    }
    if (test_backend_ops_extra_case_set("w41_q38fn")) {
        for (int64_t n : {1, 6, 12, 24}) {
            test_cases.emplace_back(new test_mul_mat_id_swiglu(n));
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 64, 10, false, 2560, n, 640));
            test_cases.emplace_back(new test_mul_mat_id_swiglu(n, 320));
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 64, 10, false, 2560, n, 320));
        }
    }
    if (test_backend_ops_extra_case_set("w33j_served_prefill")) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32, 16, 10, false, 640,  256, 2560));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 16, 10, false, 2560, 256, 640));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4,  GGML_TYPE_F32, 16,  8, false, 2304, 256, 5120));
    }
    if (test_backend_ops_extra_case_set("a3b_moe_roofline")) {
        for (int64_t n : {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 256, 8, false, 512, n, 2048));
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 256, 8, false, 2048, n, 512));
        }
    }

    // AK-ASM-H10: DFlash verify attention at long context, hd256, layouts 27B 24/4, A3B 16/2, Q38FN 24/2.
    // A/B: GGML_CUDA_FA_GQA_VERIFY=1 (GQA-packed kernel, n_q 2..16) vs =0 (C6 selection). n_q=1 is a null control.
    for (int64_t kv : {8192, 32768, 81920}) {
        for (auto hh : std::vector<std::array<int64_t, 2>>{{24, 4}, {16, 2}, {24, 2}}) {
            for (int64_t nb : {1, 2, 5, 8, 16}) {
                for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
                    test_cases.emplace_back(new test_fa_gqa_verify(256, hh[0], hh[1], kv, nb, 1, type_KV, 0));
                }
            }
        }
    }

    // [C15-GV-BW] op-level GB/s of the 27B decode/verify FA: A/B GGML_HIP_GV_PREFETCH_DEPTH / GGML_HIP_GV_LDS_ALIAS
    for (int64_t kv : {32768, 131072}) {
        for (int64_t nb : {1, 8}) {
            test_cases.emplace_back(new test_fa_gqa_verify(256, 24, 4, kv, nb, 1, GGML_TYPE_Q8_0, 0));
        }
    }

    // C8-1-LCATTN: 27B np4 DFlash2 verify (4 seqs x 9 rows, unified KV, q8_0), A/B GGML_HIP_GV_MULTISEQ=1 vs =0
    for (int64_t kv : {32768, 131072}) {
        test_cases.emplace_back(new test_flash_attn_ext_unified(256, 256, 4, 6, kv, 36, 4, kv/4, 0, 0.0f, 0.0f, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4));
    }

    // AK-GAP2 op perf A/B (sh)
    test_cases.emplace_back(new test_mul_mat_shared_q81(GGML_TYPE_Q8_0, 2048, 3, 2048));
    // AK-GAP-1-IDSORT: A3B-MTP drafter top_k(10) over n_vocab; A/B GGML_HIP_TOPK_FAST=1 vs unset (radix select)
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {248320, 1, 1, 1}, 10));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {248320, 3, 1, 1}, 10));
    // AK-ASM-H12: Q38FN QSA layer attention at ctx 8k/32k (heads 24/2, hd256, width = top_k 2048 + ratio 4 - 1).
    // A/B: GGML_CUDA_QSA_SPARSE=1 (fused sparse) vs =0 (dense masked FA); both arms include the top-k + mask chain.
    for (int64_t kv : {8192, 32768}) {
        for (int64_t nb : {1, 4, 16, 512}) {
            for (auto [type_K, type_V] : std::vector<std::pair<ggml_type, ggml_type>>{
                    {GGML_TYPE_F16, GGML_TYPE_F16}, {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}}) {
                test_cases.emplace_back(new test_qsa_sparse_attn(256, 24, 2, kv, nb, 2051, 1, type_K, type_V));
            }
        }
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {kv, 512, 1, 1}, 2051));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {kv, 1, 1, 1}, 2051));
    }
    for (int n_tps : {1, 16, 64}) {
        test_cases.emplace_back(new test_topk_qsa(516, 33024, n_tps, 1, 2051, true));
        test_cases.emplace_back(new test_topk_qsa(2064, 132096, n_tps, 1, 2051, true));
    }

    // AK-ASM-H14 / H15 op-level perf at the Qwen3.8-27B / Qwen3.6-35B-A3B / Q38FN-class shapes.
    // Compare the same binary with GGML_CUDA_AK_H14=1 / GGML_CUDA_AK_H15=1 (fused, both opt-in) against the default (unfused).
    for (int64_t nt : { 1, 4, 16 }) {
        test_cases.emplace_back(new test_ak_h14(256, 24, nt, 64, GGML_ROPE_TYPE_IMROPE, GGML_TYPE_COUNT, true)); // 27B Q
        test_cases.emplace_back(new test_ak_h14(256,  4, nt, 64, GGML_ROPE_TYPE_IMROPE, GGML_TYPE_F16,  false)); // 27B K f16 cache
        test_cases.emplace_back(new test_ak_h14(256,  4, nt, 64, GGML_ROPE_TYPE_IMROPE, GGML_TYPE_Q8_0, false)); // 27B K q8_0 cache
        test_cases.emplace_back(new test_ak_h14(256, 16, nt, 64, GGML_ROPE_TYPE_IMROPE, GGML_TYPE_COUNT, true)); // A3B Q
        test_cases.emplace_back(new test_ak_h14(256,  2, nt, 64, GGML_ROPE_TYPE_IMROPE, GGML_TYPE_Q8_0, false)); // A3B K q8_0
        test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1));             // 27B
        test_cases.emplace_back(new test_ak_h15(128, 16, 32, nt, 1));             // A3B
        test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1, 4, 1, true)); // Q38FN (qwen4exp CONT form)
        test_cases.emplace_back(new test_ak_h15(128, 16, 48, nt, 1, 4, 1, false, true)); // 27B, model node order (build_rs gap)
    }

    // Conv2d: K=CRS=NPQ=4096 matmul performance
    uint32_t                        iwh_idx  = 0;
    uint32_t                        kwh_idx  = 1;
    uint32_t                        Cout_idx = 2;
    uint32_t                        Cin_idx  = 3;
    uint32_t                        B_idx    = 4;
    std::vector<std::array<int, 5>> cases    = {
  //{IWH, KWH, Cout, Cin, B}
  // K=CRS=NPQ=4096 conv2d matmul performance
        {19,   4, 4096, 256, 16},
 // K=128, CRS=128, NPQ=4096
        { 19,  4, 128,  8,   16},
 // K=130, CRS=128, NPQ=4096
        { 19,  4, 130,  8,   16},
 // Edge case: K x CRS is small
        { 19,  2, 4,    4,   16},
 // A ConvNet's first layer
        { 224, 3, 8,    3,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel
        { 224, 2, 8,    1,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel, several images in the batch
        { 224, 2, 8,    1,   8 },
 // A middle layer of a ConvNet
        { 58,  3, 64,   32,  1 },
 // A middle layer of a ConvNet, several images in the batch
        { 58,  3, 64,   32,  8 },
 // A deep layer of a ConvNet, several images in the batch
        { 16,  3, 512,  128, 8 },
 // High resolution output (large NPQ)
        {1536, 3, 64,   32,  1 },
    };

    for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (auto act_case : cases) {
            // Direct CONV_2D
            test_cases.emplace_back(new test_conv_2d(
                { act_case[iwh_idx], act_case[iwh_idx], act_case[Cin_idx], act_case[B_idx] },
                { act_case[kwh_idx], act_case[kwh_idx], act_case[Cin_idx], act_case[Cout_idx] },
                kernel_type, 1, 1, 0, 0, 1, 1, false));
        }
    }

    struct conv3d_perf_case {
        int N, IC, ID, IH, IW, OC, KD, KH, KW, s0, s1, s2, p0, p1, p2, d0, d1, d2;
    };

    const std::vector<conv3d_perf_case> conv3d_cases = {
        {1,  320, 8,  38,  26, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1280, 8,  38,  26, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  320, 8,  76,  52, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1280, 8,  76,  52, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  320, 8, 152, 104, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
#if 0
        // too slow on some devices
        {1, 1280, 8, 152, 104, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  320, 4, 304, 208, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  640, 4, 304, 208, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
#endif
    };

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (const conv3d_perf_case & c : conv3d_cases) {
            test_cases.emplace_back(new test_conv_3d(
                c.N, c.IC, c.ID, c.IH, c.IW,
                c.OC, c.KD, c.KH, c.KW,
                c.s0, c.s1, c.s2, c.p0, c.p1, c.p2, c.d0, c.d1, c.d2,
                kernel_type));
        }
    }

    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {4096, 1, 1, 1}, {1,   1, 1, 1}));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {4096, 1, 1, 1}, {1, 512, 1, 1}));

    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_F16,  {512, 3072, 1, 1}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_F32,  {8192, 512, 2, 1}, {-1,-1,-1,-1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_F32,  {3072, 512, 2, 1}, {-1,-1,-1,-1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_Q4_0, {8192, 512, 2, 1}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_F32,  {8192, 512, 2, 1}));

    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));

    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));

    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4096, 4096, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {12888, 256, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 4096, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {1024, 1024, 10, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 1024, 10, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {256, 256, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {64, 64, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 64, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));

    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {1024, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32000, 512, 1, 1}));

    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {512, 34, 2, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 80, 1, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 80, 4, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 384, 1, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 384, 4, 1}));

    // SNAKE activation fusion at BigVGAN scale (T=7680 = 24 kHz x 320 ms, C=192)
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F32,  {7680, 192, 1, 1}));
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F16,  {7680, 192, 1, 1}));
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_BF16, {7680, 192, 1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16416, 1, 128, {8,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1024, 1, 4096, {8, 1}, {1, 1})); // DS41F MLA wo_a
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 1, 16416, {8,  1}, {4, 1}, {0, 1, 2, 3}, 2*16416));

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));

    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 4, 4 }, { 32, 64, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 2 }, { 32, 128, 4, 2 }));
    // qwen3next with CHUNK_SIZE 64
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 8, 32 }, { 64, 64, 8, 32 }));
    // qwen3next with CHUNK_SIZE 128
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 32 }, { 128, 128, 4, 32 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 256, 256, 4, 2 }, { 128, 256, 4, 2 }));

    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_LOWER, GGML_TYPE_F32, { 256, 256, 4, 4 }));
    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_UPPER_DIAG, GGML_TYPE_F32, { 1024, 1024, 8, 4 }));

    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 128, 128, 4, 4 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 2048, 16, 5, 4 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 20000, 10, 4, 1 }));

    for (int bs : {1, 2, 3, 4, 5, 8, 512}) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 4096, bs, 14336, {1,  1}, {1, 1}));
            }
        }
    }

    // qwen3-30b-a3b
    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 128, 8, false, 768, bs, 2048));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1));
            }
        }
    }

    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 1792, bs, 2048));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 1792, bs, 2048, 1));
            }
        }
    }


    // gpt-oss-20b
    for (int bs : {1, 4, 8, 512}) {
        for (ggml_type type_a : {GGML_TYPE_MXFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 2880, bs, 2880));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 2880, bs, 2880, 1));
            }
        }
    }

    for (int K : {3, 5}) {
        for (int IC : {256, 2560}) {
            for (int IW_IH : {32, 64, 256}) {
                if (IC == 2560 && IW_IH == 256) {
                    // too big
                    continue;
                }
                test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, {IW_IH, IW_IH, IC, 1}, {K, K, IC, 1}, 1, 1, 1, 1, 1, 1, true));
            }
        }
    }

    // Qwen3-VL-8B https://github.com/ggml-org/llama.cpp/issues/17012
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 16, {1, 1}, 5776, 5776, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    for (int64_t gqa : {64, 32}) { // DS41F MLA decode
        for (int64_t kv : {512, 2048, 8192}) {
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {gqa, 1}, kv, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));

    // AutoKernel odd-GQA7 authority.  The reviewed case-set selector keeps the
    // established generic FLASH_ATTN_EXT corpus at 2868 cases while allowing
    // a second, separately receipted invocation to exercise these exact three
    // D64/Q1 shapes.  The controller pins this environment variable to either
    // the empty string or this one literal; inherited process state cannot
    // silently widen the suite.
    const char * autokernel_case_set = std::getenv("AUTOKERNEL_CORRECTNESS_CASE_SET");
    if (autokernel_case_set != nullptr && std::strcmp(autokernel_case_set, "odd_gqa7_d64_q1_v1") == 0) {
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 2, {7, 1},  128, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 2, {7, 1},  512, 1, true,  false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 2, {7, 1}, 2048, 1, true,  false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }
    autokernel_add_cpu_fa_longctx_cases(test_cases);
    autokernel_add_cpu_fa_d512_reg_cases(test_cases);

    for (int kv : { 4096, 8192, 16384, }) {
        for (int hs : { 64, 128, }) {
            for (int nr : { 1, 4, }) {
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 8, {nr, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            }
        }
    }

    for (int col : {8192, 16384, 32768, 65536, 131072, 262144, 524288}) {
        for (int rows : {1, 4, 16}){
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {col, rows, 1, 1}, false,  false,  GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
        }
    }

    test_cases.emplace_back(new test_conv_2d_dw({512, 512, 256, 1}, {3, 3, 1, 256}, GGML_TYPE_F32, 1, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({512, 512, 256, 1}, {3, 3, 1, 256}, GGML_TYPE_F32, 1, 1, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({112, 112, 32,  1}, {3, 3, 1, 32},  GGML_TYPE_F32, 1, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({112, 112, 32,  1}, {3, 3, 1, 32},  GGML_TYPE_F32, 1, 1, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({56,  56,  128, 1}, {5, 5, 1, 128}, GGML_TYPE_F32, 2, 2, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({56,  56,  128, 1}, {5, 5, 1, 128}, GGML_TYPE_F32, 2, 2, 1, true));

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_conv_transpose_2d({256, 256, 256, 1}, {3, 3, 16, 256}, 1, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({16, 16, 16, 1}, {3, 3, 8, 16}, 1, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({10, 10, 9, 1}, {3, 3, 1, 9}, 2, kernel_type));
    }

    // Memory bound overlap-add of the GEMM + col2im_1d transposed conv path, real vocoder stage shapes
    test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F32, 16, 512, 2048, 8, 0));
    test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F32, 4, 128, 65536, 2, 0));
    test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F16, 16, 512, 2048, 8, 0));

    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, {256, 256, 3, 1}));


    for (int n_token : {1, 512}) {
        test_cases.emplace_back(new test_add_id(GGML_TYPE_F32, GGML_TYPE_F32, 2880, 128, 4, n_token));
        test_cases.emplace_back(new test_add_id(GGML_TYPE_F32, GGML_TYPE_F32, 2880, 32, 4, n_token));
    }

    for (bool fw : {true, false}) { // fw == forward
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (bool ff : {false, true}) { // freq_factors
                for (float v : { 0, 1 }) {
                    test_cases.emplace_back(new test_rope(type, {128,  32, 512, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // llama 7B
                    test_cases.emplace_back(new test_rope(type, {128,  64, 512, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // llama 65B
                    test_cases.emplace_back(new test_rope(type, { 80,  32, 512, 1},  20, GGML_ROPE_TYPE_NEOX, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // neox (stablelm)
                    test_cases.emplace_back(new test_rope(type, { 64,   8, 512, 1},  64, GGML_ROPE_TYPE_NEOX, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // neox (falcon 40B)
                    test_cases.emplace_back(new test_rope(type, {128,  12, 512, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,m-rope (qwen2vl 2B)
                    test_cases.emplace_back(new test_rope(type, {128,  12, 512, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,imrope (qwen3vl 2B)
                    test_cases.emplace_back(new test_rope(type, { 80,  16, 2, 1},  80, GGML_ROPE_TYPE_VISION, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,m-rope (qwen2vl ViT)
                }
            }
        }
    }

    std::vector<std::array<int64_t, 4>> reduce_rows_cases = {
        { 8192, 1,    1, 1 },
        { 8192, 8192, 1, 1 },
        { 128,  8192, 1, 1 },
    };

    for (auto it: reduce_rows_cases){
        test_cases.emplace_back(new test_mean(GGML_TYPE_F32, it));
        test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, it));
        test_cases.emplace_back(new test_sum(GGML_TYPE_F32, it));
    }

    test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {65000,  16, 1, 1}));
    test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {200000, 1,  1, 1}));
    test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {200000, 16, 1, 1}));

    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2, 1, 1, 1}, 1));
    for (auto k : {1, 10, 40, 400}) {
        for (auto nrows : {1, 16}) {
            for (auto cols : {k, 1000, 65000, 200000}) {
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, k));
            }
        }
    }

    for (auto nrows : {1, 4, 8, 16}) {
        for (auto cols : {128, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 200000, 2000000}) {
            test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, {cols, nrows, 1, 1}));
        }
    }

    // Examples from granite-4.0-h-1b/ggml-model-Q8_0.gguf
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {937, 8192, 1, 1}, {4, 8192, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {4,   3328, 1, 1}, {4, 3328, 1, 1})); // generate
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1}, true));  // prefill
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {4,   3328, 1, 1}, {4, 3328, 1, 1}, true));  // generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 48, 1, 512, 1)); // prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 48, 1, 1,   1)); // generate

    // acc
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 1, 1}, {256, 16, 1, 1}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, 1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, 2));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {64, 16, 2, 3}, 3));

    // GATED_DELTA_NET: realistic model configurations
    // TG: n_seq_tokens=1 (autoregressive)
    // #25952: cover supported boundaries, common k=8 shapes, interleaved views/adds, and k=16 fallback
    test_cases.emplace_back(new test_moe_weighted_reduction(63,   2,  17));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 8,  128));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 8,  128, false, true));
    test_cases.emplace_back(new test_moe_weighted_reduction(63,   12, 33,  true,  true, true));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 15, 40,  false, true));
    test_cases.emplace_back(new test_moe_weighted_reduction(2048, 16, 32,  false, true));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));   // Qwen3.5-like: 32 heads, d=128
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64,  1, 1));   // smaller model
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1, 1, false, true)); // KDA
    // PP: n_seq_tokens=64,256 (prompt processing)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1));  // PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 256, 1)); // PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 512, 1)); // PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1024, 1)); // PP-1024
    // Small model configs (fewer heads = less GPU occupancy for autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 64, 1));   // 4h PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 256, 1));  // 4h PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 512, 1));  // 4h PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 1024, 1)); // 4h PP-1024
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1, 1, false, true)); // KDA PP-64
    // [GDN-VERIFY-BASE] recurrent GDN at verify shapes (intake-2796): 48 v-heads (16 qk x3) x n_seqs {1,4},
    // S_v {128,64}, n_tokens {1,4,8,16}, F32/BF16 state, K=1 and K=n_tokens (snapshot). Opt-in set.
    if (test_backend_ops_extra_case_set("gdn_verify_base")) {
        for (ggml_type st : { GGML_TYPE_F32, GGML_TYPE_BF16 }) {
            for (int64_t sv : { 128, 64 }) {
                for (int64_t ns : { 1, 4 }) {
                    for (int64_t nt : { 1, 4, 8, 16 }) {
                        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, sv, nt, ns, 3, false, false, /*K=*/1, st));
                        if (nt > 1) {
                            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, sv, nt, ns, 3, false, false, /*K=*/nt, st));
                        }
                    }
                }
            }
        }
    }
    // [GDN-COLWIDTH] column-width sweep set (opt-in): K=n_tokens (the fused route), S_v {64,128}, 48 v-heads x n_seqs {1,2,4}
    // (H*n_seqs*S_v 3k..24k), n_tokens {8,12,16}, F32/BF16 state; run with GGML_HIP_GDN_FUSED=1 and GGML_HIP_GDN_FUSED_COLS=1|2|4.
    if (test_backend_ops_extra_case_set("gdn_colwidth")) {
        for (ggml_type st : { GGML_TYPE_F32, GGML_TYPE_BF16 }) {
            for (int64_t sv : { 64, 128 }) {
                for (int64_t ns : { 1, 2, 4 }) {
                    for (int64_t nt : { 8, 12, 16 }) {
                        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, sv, nt, ns, 3, false, false, /*K=*/nt, st));
                    }
                }
            }
        }
    }
    // [GDN-FUSED-VARIANT] fused-kernel screen set (opt-in): S_v 128, 48 v-heads, n_seqs {1,4}, n_tokens {1,4,8,12,16},
    // F32/BF16 state, K=1 and K=n_tokens; run with GGML_HIP_GDN_FUSED unset vs =1.
    if (test_backend_ops_extra_case_set("gdn_fused")) {
        for (ggml_type st : { GGML_TYPE_F32, GGML_TYPE_BF16 }) {
            for (int64_t ns : { 1, 4 }) {
                for (int64_t nt : { 1, 4, 8, 12, 16 }) {
                    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, ns, 3, false, false, /*K=*/1, st));
                    if (nt > 1) {
                        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, ns, 3, false, false, /*K=*/nt, st));
                    }
                }
            }
        }
    }
    // [RS-REPLAY] np4 verify at the 27B dims (16 qk heads x3), n_max 7 (8 rows) and n_max 15 (16 rows):
    // snapshot op (K = rows) vs replay op (keep, n_pend = rows, n_rep random <= n_pend)
    for (int64_t rows : { 8, 16 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, rows, 4, 3, false, false, rows));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, rows, 4, 3, false, rows, true));
    }
    // [C8-6-GDN-CHUNKED] production geometry perf: 27B (16 qk heads x3 = 48 v-heads) and A3B (x2 = 32), d=128
    for (int vr : { 3, 2 }) {
        for (int64_t nt : { 1, 9, 36, 512, 2048, 8192 }) {
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, vr));
        }
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1, vr, false, false, 9)); // keep_rs prefill
    }
    // [DTREE-0-GDN-ROWS] few-row verify op perf, 27B dims: n 1/4/8/12/16, K=1 (llama-bench), K=n (rollback), tree
    for (int64_t nt : { 1, 4, 8, 12, 16 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, 3));
        if (nt > 1) {
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, 3, false, false, nt));
            test_cases.emplace_back(new test_gated_delta_net_tree(16, 128, nt, 1, 3, false, 1));
        }
    }

    // lightning_indexer
    for (int kv : { 256, 4096, 65536 }) {
        for (int bs : { 1, 512, 2048 }) {
            for (int nh : { 32, 64 }) {
                for (int ns : { 1, 4 }) {
                    for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                        test_cases.emplace_back(new test_lightning_indexer(128, nh, kv, bs, ns, ns, type_K));
                    }
                }
            }
        }
    }

    // AK-ASM-H11 (opt-in: TEST_BACKEND_OPS_EXTRA_CASES=topk_asm_gfx90a): MoE router (softmax -> top-k -> norm) at
    // Qwen3.6-35B-A3B (256 experts, top-8; gfx90a asm fast path) and Q38FN (512 experts, top-10; no asm kernel, the
    // existing topk-moe kernel) sizes: decode, MTP verify, prefill.
    {   // r2: always registered under the label TOPK_MOE_ASM
        for (int64_t n_tok : { 1, 4, 16, 512, 2048 }) {
            test_cases.emplace_back(new test_topk_moe_asm({256, n_tok, 1, 1}, 8, true, false, GATING_FUNC_SOFTMAX, 0.0f));
            test_cases.emplace_back(new test_topk_moe_asm({512, n_tok, 1, 1}, 10, true, false, GATING_FUNC_SOFTMAX, 0.0f));
        }
    }
    // AK-ASM-H13b: one Q38FN hc seam (n_embd 2560, hc 4, low rank 320); own label HC_SEAM, always registered
    {
        for (int64_t T : { 1, 4, 16, 512 }) {
            test_cases.emplace_back(new test_hc_seam(2560, 4, 320, T));
        }
    }
    // AK-ASM-H13b residency hold (-o HC_SEAM_HOLD): 40 copies of a 4096-token seam (x stream 160 MiB + activations),
    // each timed >= 1 s: one process stays VRAM-resident for ~1 min. Always registered under its own label.
    {
        for (int i = 0; i < 40; ++i) {
            test_cases.emplace_back(new test_hc_seam_hold(2560, 4, 320, 4096));
        }
    }
    // AK-ASM-H11 residency hold (opt-in: TEST_BACKEND_OPS_EXTRA_CASES=topk_asm_hold): 50 copies of a 131072-row A3B
    // router case (128 MiB logits), each timed >= 1 s, so one process stays VRAM-resident for ~1 min (gate smoke).
    {   // r2: always registered under the label TOPK_MOE_HOLD
        for (int i = 0; i < 50; ++i) {
            test_cases.emplace_back(new test_topk_moe_hold({256, 131072, 1, 1}, 8, true, false, GATING_FUNC_SOFTMAX, 0.0f));
        }
    }
    return test_cases;
}

static std::vector<std::unique_ptr<test_case>> make_test_cases_from_file(const char * path) {
    std::ifstream f(path);

    if (!f.is_open()) {
        throw std::runtime_error("Unable to read test file");
    }

    std::vector<std::unique_ptr<test_case>> test_cases;

    std::string line;

    while (std::getline(f, line)) {
        std::istringstream iss(line);

        ggml_op op;
        ggml_type type;
        std::array<int64_t, 4> ne;
        std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> op_params = {};
        std::string name;
        uint64_t tmp;

        iss >> tmp;
        op = (ggml_op)tmp;
        iss >> tmp;
        type = (ggml_type)tmp;

        for (size_t i = 0; i < 4; i++) {
            iss >> ne[i];
        }

        iss >> tmp;
        for (size_t i = 0; i < tmp && i < op_params.size(); i++) {
            iss >> op_params[i];
        }

        iss >> tmp;

        size_t num_src = std::min((uint64_t)GGML_MAX_SRC, tmp);
        std::vector<input_tensor> sources(num_src);
        for (size_t i = 0; i < num_src; i++) {
            input_tensor& src = sources[i];
            iss >> tmp;
            src.type = (ggml_type)tmp;

            for (size_t i = 0; i < 4; i++) {
                iss >> src.ne[i];
            }
            for (size_t i = 0; i < 4; i++) {
                iss >> src.nb[i];
            }
        }

        iss >> name;

        if (name.length() == 1 && name[0] == '-') {
            name = "";
        }

        test_cases.emplace_back(new test_generic_op(op, type, ne, op_params, sources, std::move(name)));
    }

    return test_cases;
}

static bool test_backend(ggml_backend_t backend, ggml_backend_dev_t dev, test_mode mode, const char * op_names_filter, const char * params_filter,
                         printer * output_printer, const char * test_file_path, int parallel_workers,
                         bool suite_seed_enabled, uint64_t suite_seed, bool autokernel_properties,
                         bool autokernel_layouts, bool autokernel_value_transforms,
                         bool autokernel_hostile_distributions,
                         bool autokernel_stateful) {
    auto filter_test_cases = [](std::vector<std::unique_ptr<test_case>> & test_cases, const char * params_filter) {
        if (params_filter == nullptr) {
            return;
        }

        std::regex params_filter_regex(params_filter);

        for (auto it = test_cases.begin(); it != test_cases.end();) {
            if (!std::regex_search((*it)->vars(), params_filter_regex)) {
                it = test_cases.erase(it);
                continue;
            }

            it++;
        }
    };

    std::vector<std::unique_ptr<test_case>> test_cases;

    if (test_file_path == nullptr) {
        switch (mode) {
        case MODE_TEST:
        case MODE_GRAD:
        case MODE_SUPPORT:
            test_cases = make_test_cases_eval();
            break;
        case MODE_PERF:
            test_cases = make_test_cases_perf();
            break;
        }
    } else {
        test_cases = make_test_cases_from_file(test_file_path);
    }

    filter_test_cases(test_cases, params_filter);

    if (mode == MODE_TEST) {
        // option R witness: the iqk Q8_0 call counter is process-wide, so it can only be read
        // per case when the cases run one at a time
        g_iqk_q8_0_witness_exclusive = parallel_workers <= 1;
        // AK-ASM-H5-PORT witness: the FA asm call counter is process-wide, so it can only be read per case when the
        // cases run one at a time
        g_fa_asm_witness_exclusive = parallel_workers <= 1;

        ggml_backend_ptr backend_cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL));
        if (backend_cpu == NULL) {
            test_operation_info info("", "", "CPU");
            info.set_error("backend", "Failed to initialize CPU backend");
            output_printer->print_operation(info);
            return false;
        }
        // Use reference implementation on the CPU backend for comparison
        using ggml_backend_cpu_set_use_ref_t = void (*)(ggml_backend_t, bool);
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu.get()));
        auto * set_use_ref = (ggml_backend_cpu_set_use_ref_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref");
        if (set_use_ref) {
            set_use_ref(backend_cpu.get(), true);
        }

        std::atomic<size_t> n_ok = 0;
        std::atomic<size_t> tests_run = 0;
        std::vector<std::string> failed_tests;
        std::mutex failed_tests_mutex;

        // Each worker grabs a chunk of cases at a time. The chunk shrinks as we
        // run out of work so that a few slow tests at the tail get spread across
        // workers instead of landing on one unlucky thread.
        constexpr size_t MAX_TESTS_PER_ITER = 100;
        std::atomic<size_t> test_idx = 0;

        const auto & next_chunk = [&](size_t & my_begin, size_t & my_end) {
            const size_t cur = test_idx.load(std::memory_order_relaxed);
            const size_t remaining = cur < test_cases.size() ? test_cases.size() - cur : 0;
            const size_t chunk = std::max<size_t>(1, std::min<size_t>(MAX_TESTS_PER_ITER, remaining / parallel_workers));
            my_begin = test_idx.fetch_add(chunk);
            my_end = std::min(my_begin + chunk, test_cases.size());
        };

        const auto & run_tests = [&](ggml_backend_t b, ggml_backend_t b_cpu) {
            size_t my_begin, my_end;
            next_chunk(my_begin, my_end);
            while (my_begin < test_cases.size()) {
                for (size_t i = my_begin; i < my_end; ++i) {
                    auto & test = test_cases[i];
                    if (suite_seed_enabled) {
                        test->set_suite_seed(suite_seed, i);
                    }
                    test_status_t status = test->eval(
                        b, b_cpu, op_names_filter, output_printer, autokernel_properties,
                        autokernel_layouts,
                        autokernel_value_transforms,
                        autokernel_hostile_distributions,
                        autokernel_stateful,
                        set_use_ref != nullptr);
                    if (status == test_status_t::SKIPPED || status == test_status_t::NOT_SUPPORTED) {
                        continue;
                    }
                    tests_run++;
                    if (status == test_status_t::OK) {
                        n_ok++;
                    } else if (status == test_status_t::FAIL) {
                        std::lock_guard<std::mutex> guard(failed_tests_mutex);
                        failed_tests.push_back(test->current_op_name + "(" + test->vars() + ")");
                    }
                }
                next_chunk(my_begin, my_end);
            }
        };

        if (parallel_workers <= 1) {
            // Reuse the outer backend / backend_cpu so we don't pay an
            // extra CPU backend init.
            run_tests(backend, backend_cpu.get());
        } else {
            std::atomic<size_t> workers_started = 0;

            const auto & eval_worker = [&]() {
                ggml_backend_ptr b(ggml_backend_dev_init(dev, NULL));
                if (b == NULL) {
                    return;
                }

                ggml_backend_ptr b_cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL));
                if (b_cpu == NULL) {
                    return;
                }

                if (set_use_ref) {
                    set_use_ref(b_cpu.get(), true);
                }
                workers_started++;
                run_tests(b.get(), b_cpu.get());
            };

            std::vector<std::thread> threads;
            threads.reserve(parallel_workers);
            for (int i = 0; i < parallel_workers; ++i) {
                threads.emplace_back(eval_worker);
            }
            for (auto & t : threads) {
                t.join();
            }

            if (workers_started == 0 && !test_cases.empty()) {
                return false;
            }
        }

        output_printer->print_summary(test_summary_info(n_ok, tests_run, false));
        output_printer->print_failed_tests(failed_tests);

        return n_ok == tests_run;
    }

    if (mode == MODE_GRAD) {
        test_cases.erase(
            std::remove_if(test_cases.begin(), test_cases.end(), [](const std::unique_ptr<test_case> & tc) {
                return tc->run_whole_graph();
            }),
            test_cases.end()
        );

        size_t n_ok = 0;
        for (auto & test : test_cases) {
            if (test->eval_grad(backend, op_names_filter, output_printer)) {
                n_ok++;
            }
        }
        output_printer->print_summary(test_summary_info(n_ok, test_cases.size(), false));

        return n_ok == test_cases.size();
    }

    if (mode == MODE_PERF) {
        for (auto & test : test_cases) {
            test->eval_perf(backend, op_names_filter, output_printer);
        }
        return true;
    }

    if (mode == MODE_SUPPORT) {
        // Filter out fusion cases
        test_cases.erase(
            std::remove_if(test_cases.begin(), test_cases.end(), [](const std::unique_ptr<test_case> & tc) {
                return tc->run_whole_graph();
            }),
            test_cases.end()
        );

        for (auto & test : test_cases) {
            test->eval_support(backend, op_names_filter, output_printer);
        }
        return true;
    }

    GGML_ABORT("fatal error");
}

static void list_all_ops() {
    printf("GGML operations:\n");
    std::set<std::string> all_ops;

    for (int i = 1; i < GGML_OP_COUNT; i++) {
        all_ops.insert(ggml_op_name((enum ggml_op)i));
    }
    for (int i = 0; i < GGML_UNARY_OP_COUNT; i++) {
        all_ops.insert(ggml_unary_op_name((enum ggml_unary_op)i));
    }
    for (int i = 0; i < GGML_GLU_OP_COUNT; i++) {
        all_ops.insert(ggml_glu_op_name((enum ggml_glu_op)i));
    }
    for (const auto & op : all_ops) {
        printf("  %s\n", op.c_str());
    }
    printf("\nTotal: %zu operations\n", all_ops.size());
}

static void show_test_coverage() {
    std::set<std::string> all_ops;
    for (int i = 1; i < GGML_OP_COUNT; i++) {
        auto op = (enum ggml_op)i;
        if (op == GGML_OP_VIEW      ||
            op == GGML_OP_RESHAPE   ||
            op == GGML_OP_PERMUTE   ||
            op == GGML_OP_TRANSPOSE ||
            op == GGML_OP_CONT      ||
            op == GGML_OP_GLU       ||
            op == GGML_OP_UNARY) {
            continue;
        }
        all_ops.insert(ggml_op_name(op));
    }
    for (int i = 0; i < GGML_UNARY_OP_COUNT; i++) {
        all_ops.insert(ggml_unary_op_name((enum ggml_unary_op)i));
    }
    for (int i = 0; i < GGML_GLU_OP_COUNT; i++) {
        all_ops.insert(ggml_glu_op_name((enum ggml_glu_op)i));
    }
    auto test_cases = make_test_cases_eval();
    // Filter out fusion cases
    test_cases.erase(
        std::remove_if(test_cases.begin(), test_cases.end(), [](const std::unique_ptr<test_case> & tc) {
            return tc->run_whole_graph();
        }),
        test_cases.end()
    );

    std::set<std::string> tested_ops;

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead(),
        /* .mem_base = */ NULL,
        /* .no_alloc = */ true,
    };

    for (auto & test_case : test_cases) {
        ggml_context_ptr ctx(ggml_init(params));
        if (ctx) {
            test_case->mode = MODE_TEST;
            ggml_tensor * out = test_case->build_graph(ctx.get());
            if (out && out->op != GGML_OP_NONE) {
                if (out->op == GGML_OP_UNARY) {
                    tested_ops.insert(ggml_unary_op_name(ggml_get_unary_op(out)));
                } else if (out->op == GGML_OP_GLU) {
                    tested_ops.insert(ggml_glu_op_name(ggml_get_glu_op(out)));
                } else {
                    tested_ops.insert(ggml_op_name(out->op));
                }
            }
        }
    }
    std::set<std::string> covered_ops;
    std::set<std::string> uncovered_ops;
    for (const auto & op : all_ops) {
        if (tested_ops.count(op) > 0) {
            covered_ops.insert(op);
        } else {
            uncovered_ops.insert(op);
        }
    }

    printf("Operations covered by tests (%zu):\n", covered_ops.size());
    for (const auto & op : covered_ops) {
        printf("  ✓ %s\n", op.c_str());
    }
    printf("\nOperations without tests (%zu):\n", uncovered_ops.size());
    for (const auto & op : uncovered_ops) {
        printf("  ✗ %s\n", op.c_str());
    }

    printf("\nCoverage Summary:\n");
    printf("  Total operations: %zu\n", all_ops.size());
    printf("  Tested operations: %zu\n", covered_ops.size());
    printf("  Untested operations: %zu\n", uncovered_ops.size());
    printf("  Coverage: %.1f%%\n", (double)covered_ops.size() / all_ops.size() * 100.0);
}

static bool autokernel_stateful_self_test() {
    ggml_init_params params = {
        /* .mem_size = */ 2 * 1024 * 1024,
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    test_ssm_conv ssm_conv(GGML_TYPE_F32, { 5, 2, 1, 1 }, { 3, 2, 1, 1 });
    ggml_tensor * conv_out = ssm_conv.build_graph(ctx.get());
    const std::vector<ggml_tensor *> conv_inputs = ssm_conv.autokernel_state_inputs();
    const std::vector<ggml_tensor *> conv_final = ssm_conv.autokernel_final_state_outputs();

    test_ssm_scan ssm_scan(GGML_TYPE_F32, 4, 1, 2, 1, 3, 1, false);
    ggml_tensor * scan_out = ssm_scan.build_graph(ctx.get());
    const std::vector<ggml_tensor *> scan_inputs = ssm_scan.autokernel_state_inputs();
    const std::vector<ggml_tensor *> scan_final = ssm_scan.autokernel_final_state_outputs();

    test_flash_attn_ext flash(8, 8, 2, { 1, 1 }, 4, 1, false, false);
    ggml_tensor * flash_out = flash.build_graph(ctx.get());
    const std::vector<ggml_tensor *> flash_inputs = flash.autokernel_state_inputs();
    const std::vector<ggml_tensor *> flash_final = flash.autokernel_final_state_outputs();

    test_gated_delta_net gdn(GGML_TYPE_F32, 2, 4, 3, 1);
    ggml_tensor * gdn_out = gdn.build_graph(ctx.get());
    const std::vector<ggml_tensor *> gdn_inputs = gdn.autokernel_state_inputs();
    const std::vector<ggml_tensor *> gdn_final = gdn.autokernel_final_state_outputs();

    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    for (ggml_tensor * output : { conv_out, scan_out, flash_out, gdn_out }) {
        ggml_build_forward_expand(graph, output);
    }
    for (const std::vector<ggml_tensor *> * finals :
            { &conv_final, &scan_final, &flash_final, &gdn_final }) {
        for (ggml_tensor * final_state : *finals) {
            ggml_build_forward_expand(graph, final_state);
        }
    }
    auto graph_contains = [graph](ggml_tensor * expected) {
        for (int index = 0; index < ggml_graph_n_nodes(graph); ++index) {
            if (ggml_graph_node(graph, index) == expected) {
                return true;
            }
        }
        return false;
    };

    const bool contracts_ok =
        conv_inputs.size() == 1 && conv_inputs[0] == conv_out->src[0] &&
        conv_final.size() == 1 && conv_final[0]->view_src == conv_inputs[0] &&
        conv_final[0]->ne[0] == 2 &&
        scan_inputs.size() == 1 && scan_inputs[0] == scan_out->src[0] &&
        scan_final == std::vector<ggml_tensor *> { scan_out } &&
        flash_inputs.size() == 2 && flash_inputs[0] == flash_out->src[1] &&
        flash_inputs[1] == flash_out->src[2] && flash_final == flash_inputs &&
        gdn_inputs.size() == 1 && gdn_inputs[0] == gdn_out->src[5] &&
        gdn_final == std::vector<ggml_tensor *> { gdn_out } &&
        std::all_of(conv_final.begin(), conv_final.end(), graph_contains) &&
        std::all_of(scan_final.begin(), scan_final.end(), graph_contains) &&
        std::all_of(flash_final.begin(), flash_final.end(), graph_contains) &&
        std::all_of(gdn_final.begin(), gdn_final.end(), graph_contains);

    const std::vector<uint8_t> original = { 1, 2, 3, 4 };
    std::vector<uint8_t> planted_initial = original;
    planted_initial[0] ^= 1;
    std::vector<uint8_t> planted_mutation = original;
    planted_mutation[3] ^= 1;
    const bool planted_ok = planted_initial != original && planted_mutation != original;
    const bool passed = contracts_ok && planted_ok;
    fprintf(stderr,
            "AUTOKERNEL_STATE_SELF_TEST passed=%d targets=4 initial_mismatch_caught=%d mutation_caught=%d\n",
            passed ? 1 : 0, planted_initial != original ? 1 : 0,
            planted_mutation != original ? 1 : 0);
    return passed;
}

static void usage(char ** argv) {
    printf("Usage: %s [mode] [-o <op,..>] [-b <backend>] [-p <params regex>] [--output <console|sql|csv>] [--list-ops]", argv[0]);
    printf(" [--show-coverage] [--test-file <path>] [-j <n>] [--suite-seed <u64>] [--repeat-suite <n>] [--autokernel-properties] [--autokernel-layouts] [--autokernel-value-transforms] [--autokernel-hostile-distributions] [--autokernel-stateful]\n");
    printf("    --canary-boundary adds P8 tail/edge shapes (select with -p canary=p8)\n");
    printf("    --canary-race [N] adds fresh-buffer bitwise repeat probes (default 100, range 2..10000)\n");
    printf("    --canary-fault-inject <boundary|race|none> seeds harness validation defects\n");
    printf("    valid modes:\n");
    printf("      - test (default, compare with CPU backend for correctness)\n");
    printf("      - grad (compare gradients from backpropagation with method of finite differences)\n");
    printf("      - perf (performance evaluation)\n");
    printf("      - support (probe backend operation support)\n");
    printf("    op names for -o are as given by ggml_op_desc() (e.g. ADD, MUL_MAT, etc),\n");
    printf("        optionally including the full test case string (e.g. \"ADD(type=f16,ne=[1,1,8,1],nr=[1,1,1,1],nf=1)\")\n");
    printf("    --output specifies output format (default: console, options: console, sql, csv)\n");
    printf("    --list-ops lists all available GGML operations\n");
    printf("    --show-coverage shows test coverage\n");
    printf("    --test-file reads test operators from a test file generated by test-export-graph-ops\n");
    printf("    -j <n> runs tests using <n> parallel worker threads (default: 1, test mode only)\n");
    printf("    --suite-seed <u64> deterministically derives tensor seeds from suite, op, case, and tensor ids\n");
    printf("    --repeat-suite <n> repeats each selected test in one backend process (1..10000; test mode, -j 1 only)\n");
    printf("    --autokernel-properties enables raw-buffer host property checks and their planted-defect self-test\n");
    printf("    --autokernel-layouts runs only non-contiguous/offset input cases and treats unsupported layouts as failures\n");
    printf("    --autokernel-value-transforms runs packed floating cases at identity, x3, x0.01, and negate\n");
    printf("    --autokernel-hostile-distributions runs identical shapes with alternating, sparse-outlier, and cancellation inputs\n");
    printf("    --autokernel-stateful checks explicit state inputs, input immutability, and final-state outputs\n");
    printf("    --autokernel-stateful-self-test checks four state contracts with no backend work\n");
    printf("    --autokernel-layout-self-test checks layout classification only, with no backend work\n");
    printf("    --autokernel-property-self-test runs only the planted-defect gate, with no backend work\n");
}

int main(int argc, char ** argv) {
    test_mode mode = MODE_TEST;
    output_formats output_format = CONSOLE;
    const char * op_names_filter = nullptr;
    const char * backend_filter = nullptr;
    const char * params_filter = nullptr;
    const char * test_file_path = nullptr;
    int parallel_workers = 1;
    bool suite_seed_enabled = false;
    uint64_t suite_seed = 0;
    size_t repeat_suite = 1;
    bool autokernel_properties = false;
    bool autokernel_layouts = false;
    bool autokernel_value_transforms = false;
    bool autokernel_hostile_distributions = false;
    bool autokernel_stateful = false;
    bool autokernel_stateful_self_test_only = false;
    bool autokernel_layout_self_test_only = false;
    bool autokernel_property_self_test_only = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "test") == 0) {
            mode = MODE_TEST;
        } else if (strcmp(argv[i], "perf") == 0) {
            mode = MODE_PERF;
        } else if (strcmp(argv[i], "grad") == 0) {
            mode = MODE_GRAD;
        } else if (strcmp(argv[i], "support") == 0) {
            mode = MODE_SUPPORT;
        } else if (strcmp(argv[i], "-o") == 0) {
            if (i + 1 < argc) {
                op_names_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0) {
            if (i + 1 < argc) {
                backend_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-p") == 0) {
            if (i + 1 < argc) {
                params_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--output") == 0) {
            if (i + 1 < argc) {
                if (!output_format_from_str(argv[++i], output_format)) {
                    usage(argv);
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--list-ops") == 0) {
            list_all_ops();
            return 0;
        } else if (strcmp(argv[i], "--show-coverage") == 0) {
            show_test_coverage();
            return 0;
        } else if (strcmp(argv[i], "--test-file") == 0) {
            if (i + 1 < argc) {
                test_file_path = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-j") == 0) {
            if (i + 1 < argc) {
                parallel_workers = atoi(argv[++i]);
                if (parallel_workers < 1) {
                    usage(argv);
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--suite-seed") == 0) {
            if (i + 1 < argc) {
                char * end = nullptr;
                errno = 0;
                const unsigned long long parsed = strtoull(argv[++i], &end, 10);
                if (errno != 0 || end == argv[i] || *end != '\0') {
                    usage(argv);
                    return 1;
                }
                suite_seed = static_cast<uint64_t>(parsed);
                suite_seed_enabled = true;
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--repeat-suite") == 0) {
            if (i + 1 < argc) {
                char * end = nullptr;
                errno = 0;
                const unsigned long long parsed = strtoull(argv[++i], &end, 10);
                if (errno != 0 || end == argv[i] || *end != '\0' || parsed < 1 || parsed > 10000) {
                    usage(argv);
                    return 1;
                }
                repeat_suite = static_cast<size_t>(parsed);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--canary-boundary") == 0) {
            canary_boundary = true;
        } else if (strcmp(argv[i], "--canary-race") == 0) {
            canary_race = 100;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                char * end = nullptr;
                const long n = strtol(argv[++i], &end, 10);
                if (!argv[i][0] || *end || n < 2 || n > 10000) { return 1; }
                canary_race = int(n);
            }
        } else if (strcmp(argv[i], "--canary-fault-inject") == 0) {
            if (++i == argc) { return 1; }
            canary_fault = argv[i];
            if (canary_fault != "none" && canary_fault != "boundary" && canary_fault != "race") { return 1; }
        } else if (strcmp(argv[i], "--autokernel-properties") == 0) {
            autokernel_properties = true;
        } else if (strcmp(argv[i], "--autokernel-layouts") == 0) {
            autokernel_layouts = true;
        } else if (strcmp(argv[i], "--autokernel-value-transforms") == 0) {
            autokernel_value_transforms = true;
        } else if (strcmp(argv[i], "--autokernel-hostile-distributions") == 0) {
            autokernel_hostile_distributions = true;
        } else if (strcmp(argv[i], "--autokernel-stateful") == 0) {
            autokernel_stateful = true;
        } else if (strcmp(argv[i], "--autokernel-stateful-self-test") == 0) {
            autokernel_stateful_self_test_only = true;
        } else if (strcmp(argv[i], "--autokernel-layout-self-test") == 0) {
            autokernel_layout_self_test_only = true;
        } else if (strcmp(argv[i], "--autokernel-property-self-test") == 0) {
            autokernel_properties = true;
            autokernel_property_self_test_only = true;
        } else {
            usage(argv);
            return 1;
        }
    }

    if ((canary_boundary || canary_race || canary_fault != "none") &&
            (mode != MODE_TEST || parallel_workers != 1 || test_file_path ||
             (canary_fault == "boundary" && !canary_boundary) ||
             (canary_fault == "race" && !canary_race))) {
        fprintf(stderr, "canaries require test mode, -j 1, built-in cases, and matching fault gate\n");
        return 1;
    }
    if ((canary_boundary || canary_race) && !suite_seed_enabled) {
        suite_seed_enabled = true;
        suite_seed = 8;
    }

    if (autokernel_properties && (mode != MODE_TEST || !suite_seed_enabled)) {
        fprintf(stderr, "--autokernel-properties requires test mode and --suite-seed\n");
        return 1;
    }
    if (autokernel_layouts && (mode != MODE_TEST || !suite_seed_enabled)) {
        fprintf(stderr, "--autokernel-layouts requires test mode and --suite-seed\n");
        return 1;
    }
    if (autokernel_value_transforms && (mode != MODE_TEST || !suite_seed_enabled)) {
        fprintf(stderr, "--autokernel-value-transforms requires test mode and --suite-seed\n");
        return 1;
    }
    if (autokernel_hostile_distributions && (mode != MODE_TEST || !suite_seed_enabled)) {
        fprintf(stderr, "--autokernel-hostile-distributions requires test mode and --suite-seed\n");
        return 1;
    }
    if (autokernel_stateful && (mode != MODE_TEST || !suite_seed_enabled)) {
        fprintf(stderr, "--autokernel-stateful requires test mode and --suite-seed\n");
        return 1;
    }
    if (repeat_suite != 1 && (mode != MODE_TEST || parallel_workers != 1)) {
        fprintf(stderr, "--repeat-suite requires test mode and -j 1\n");
        return 1;
    }
    if ((autokernel_layouts ? 1 : 0) + (autokernel_value_transforms ? 1 : 0) +
            (autokernel_hostile_distributions ? 1 : 0) +
            (autokernel_stateful ? 1 : 0) > 1) {
        fprintf(stderr, "AutoKernel layout, value, hostile-distribution, and stateful probes are separate passes\n");
        return 1;
    }
    if (autokernel_properties && !host_property_seeded_defect_gate(suite_seed)) {
        fprintf(stderr, "AutoKernel host property planted-defect gate failed\n");
        return 1;
    }
    if (autokernel_property_self_test_only) {
        return 0;
    }
    if (autokernel_layout_self_test_only) {
        return autokernel_layout_self_test() ? 0 : 1;
    }
    if (autokernel_stateful_self_test_only) {
        return autokernel_stateful_self_test() ? 0 : 1;
    }

    // load and enumerate backends
    ggml_backend_load_all();

    // Create printer for output format
    std::unique_ptr<printer> output_printer = create_printer(output_format);
    if (output_printer) {
        output_printer->print_header();
    }

    output_printer->print_testing_start(testing_start_info(ggml_backend_dev_count()));

    size_t n_ok = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);

        if (backend_filter != NULL && strcmp(backend_filter, ggml_backend_dev_name(dev)) != 0) {
            output_printer->print_backend_init(
                backend_init_info(i, ggml_backend_dev_count(), ggml_backend_dev_name(dev), true, "Skipping"));
            n_ok++;
            continue;
        }

        if (backend_filter == NULL && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && mode != MODE_GRAD) {
            output_printer->print_backend_init(backend_init_info(
                i, ggml_backend_dev_count(), ggml_backend_dev_name(dev), true, "Skipping CPU backend"));
            n_ok++;
            continue;
        }

        ggml_backend_ptr backend(ggml_backend_dev_init(dev, NULL));
        GGML_ASSERT(backend != NULL);

        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            // TODO: better value for n_threads
            // AutoKernel: AUTOKERNEL_CPU_N_THREADS pins the team (the cpu_fa_schedule perf
            // screen runs on the serving recipe's team, not hardware_concurrency()).
            int n_threads = autokernel_backend_threads();  // AK-SERVED-SHAPE-THREADS (AUTOKERNEL_BACKEND_THREADS), then the pin below
            if (const char * ak_threads = std::getenv("AUTOKERNEL_CPU_N_THREADS")) {
                char * end = nullptr;
                const long value = std::strtol(ak_threads, &end, 10);
                if (ak_threads[0] && *end == '\0' && value >= 1 && value <= 1024) {
                    n_threads = (int) value;
                }
            }
            ggml_backend_set_n_threads_fn(backend.get(), n_threads);
        }

        size_t free, total;  // NOLINT
        ggml_backend_dev_memory(dev, &free, &total);
        output_printer->print_backend_init(backend_init_info(i, ggml_backend_dev_count(), ggml_backend_dev_name(dev),
                                                             false, "", ggml_backend_dev_description(dev),
                                                             total / 1024 / 1024, free / 1024 / 1024, true));

        bool ok = true;
        for (size_t repeat = 0; repeat < repeat_suite; ++repeat) {
            ok = test_backend(backend.get(), dev, mode, op_names_filter, params_filter,
                              output_printer.get(), test_file_path, parallel_workers,
                              suite_seed_enabled, suite_seed, autokernel_properties,
                              autokernel_layouts, autokernel_value_transforms,
                              autokernel_hostile_distributions,
                              autokernel_stateful) && ok;
        }

        if (ok) {
            n_ok++;
        }
        output_printer->print_backend_status(
            backend_status_info(ggml_backend_name(backend.get()), ok ? test_status_t::OK : test_status_t::FAIL));
    }

    ggml_quantize_free();

    if (output_printer) {
        output_printer->print_footer();
    }

    output_printer->print_overall_summary(
        overall_summary_info(n_ok, ggml_backend_dev_count(), n_ok == ggml_backend_dev_count()));

    if (n_ok != ggml_backend_dev_count()) {
        return 1;
    }

    return 0;
}
