#pragma once

#include "ggml-lever-registry.h"
#include "ggml-quants.h"

#include <array>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

// CPU reference cache for a single sequence and one 256-channel K head.
class llama_kv_sealkv {
public:
    static constexpr size_t head_dim = 256;
    static constexpr size_t default_block_size = 32;
    using row = std::array<float, head_dim>;
    using quant_row = std::array<block_q4_0, head_dim / QK4_0>;

    enum class score_mode { reconstruct, factored };

    explicit llama_kv_sealkv(size_t block_size = default_block_size, bool rotate = false)
        : block_size_(block_size), rotate_(rotate) {
        if (block_size_ == 0) {
            throw std::invalid_argument("SealKV block size must be positive");
        }
    }

    static std::optional<llama_kv_sealkv> from_env(bool rotate) {
        if (!ggml_lever_enabled(GGML_LEVER_ENV_LLAMA_KV_SEALKV_BMS)) {
            return std::nullopt;
        }
        size_t block_size = default_block_size;
        if (const char * value = std::getenv("LLAMA_KV_SEALKV_BLOCK")) {
            const char * end = value + std::strlen(value);
            size_t parsed = 0;
            const auto result = std::from_chars(value, end, parsed);
            if (result.ec == std::errc{} && result.ptr == end && parsed > 0) {
                block_size = parsed;
            }
        }
        return llama_kv_sealkv(block_size, rotate);
    }

    static constexpr double sealed_bytes_per_row(size_t block_size = default_block_size) {
        return sizeof(quant_row) + static_cast<double>(sizeof(mean_row)) / block_size;
    }

    size_t sealed_rows() const { return sealed_.size() * block_size_; }
    size_t tail_rows() const { return tail_.size(); }
    size_t size() const { return sealed_rows() + tail_rows(); }

    // Payload bytes, excluding container bookkeeping and unused capacity.
    size_t payload_bytes() const {
        return sealed_rows() * sizeof(quant_row) + sealed_.size() * sizeof(mean_row) + tail_rows() * sizeof(row);
    }

    // The normalized Sylvester transform used by self_k_rot is its own inverse.
    static void fwht(row & x) {
        for (float & v : x) {
            v *= 1.0f / 16.0f;
        }
        for (size_t stride = 1; stride < head_dim; stride *= 2) {
            for (size_t base = 0; base < head_dim; base += 2 * stride) {
                for (size_t j = base; j < base + stride; ++j) {
                    const float u = x[j];
                    const float v = x[j + stride];
                    x[j] = u + v;
                    x[j + stride] = u - v;
                }
            }
        }
    }

    void append(const row & key) {
        if (tail_.size() < block_size_ - 1) {
            tail_.push_back(key);
            return;
        }

        sealed_block block;
        for (size_t d = 0; d < head_dim; ++d) {
            double sum = key[d];
            for (const row & raw : tail_) {
                sum += raw[d];
            }
            block.mean[d] = ggml_fp32_to_fp16(static_cast<float>(sum / block_size_));
        }
        row mean;
        ggml_fp16_to_fp32_row(block.mean.data(), mean.data(), head_dim);
        block.residuals.resize(block_size_);
        for (size_t t = 0; t < block_size_; ++t) {
            const row & raw = t < tail_.size() ? tail_[t] : key;
            row residual;
            for (size_t d = 0; d < head_dim; ++d) {
                residual[d] = raw[d] - mean[d];
            }
            if (rotate_) {
                fwht(residual);
            }
            quantize_row_q4_0_ref(residual.data(), block.residuals[t].data(), head_dim);
        }
        sealed_.push_back(std::move(block));
        tail_.clear();
    }

    // Evaluate each prefix before appending beyond it. A sealed block cannot
    // serve an older prefix that ends inside the block: its raw keys are gone.
    double score(const row & query, size_t key_index, size_t visible_rows, score_mode mode) const {
        if (visible_rows > size() || key_index >= visible_rows) {
            throw std::out_of_range("SealKV key is outside the visible prefix");
        }
        if (key_index >= sealed_rows()) {
            return dot(query, tail_[key_index - sealed_rows()]);
        }
        const size_t block_index = key_index / block_size_;
        if (block_index >= visible_rows / block_size_) {
            throw std::out_of_range("SealKV mean includes keys outside the visible prefix");
        }

        const sealed_block & block = sealed_[block_index];
        row residual;
        dequantize_row_q4_0(block.residuals[key_index % block_size_].data(), residual.data(), head_dim);
        if (rotate_) {
            fwht(residual);
        }
        row mean;
        ggml_fp16_to_fp32_row(block.mean.data(), mean.data(), head_dim);
        if (mode == score_mode::factored) {
            return dot(query, residual) + dot(query, mean);
        }
        // Distributivity gives q . (r + mu) = q . r + q . mu.
        double result = 0;
        for (size_t d = 0; d < head_dim; ++d) {
            result += query[d] * (static_cast<double>(residual[d]) + mean[d]);
        }
        return result;
    }

private:
    using mean_row = std::array<ggml_fp16_t, head_dim>;

    struct sealed_block {
        mean_row mean;
        std::vector<quant_row> residuals;
    };

    static double dot(const row & a, const row & b) {
        double result = 0;
        for (size_t d = 0; d < head_dim; ++d) {
            result += static_cast<double>(a[d]) * b[d];
        }
        return result;
    }

    size_t block_size_;
    bool rotate_;
    std::vector<sealed_block> sealed_;
    std::vector<row> tail_;
};
