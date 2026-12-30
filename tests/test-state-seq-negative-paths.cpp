#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sys/stat.h>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;
using bytes = std::vector<uint8_t>;

static int checks = 0;
static int failures = 0;

static bool check(bool ok, const char * expr, int line) {
    ++checks;
    if (!ok) {
        ++failures;
        fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
    return ok;
}

#define CHECK(expr) check((expr), #expr, __LINE__)
#define REQUIRE(expr) do { if (!CHECK(expr)) { std::exit(1); } } while (0)

static llama_model_ptr make_model(uint32_t layers, uint32_t embd, uint32_t head_dim) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_u32(meta.get(), "llama.context_length", 256);
    gguf_set_val_u32(meta.get(), "llama.block_count", layers);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", embd);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 128);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count", 2);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv", 2);
    gguf_set_val_u32(meta.get(), "llama.attention.key_length", head_dim);
    gguf_set_val_u32(meta.get(), "llama.attention.value_length", head_dim);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    const char * tokens[] = {"<unk>", "<s>", "</s>", "a", "b", "c"};
    const float scores[] = {0, 0, 0, 0, 0, 0};
    const int32_t types[] = {2, 3, 3, 1, 1, 1};
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", tokens, 6);
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores, 6);
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, 6);

    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr};
    REQUIRE(devices[0] != nullptr);
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = 0;
    auto init_tensor = [](ggml_tensor * t, void *) {
        std::vector<float> data(ggml_nelements(t));
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = 0.01f * (1 + i % 23);
        }
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    };
    return llama_model_ptr(llama_model_init_from_user(meta.get(), init_tensor, nullptr, params));
}

static llama_context_ptr make_context(llama_model * model, ggml_type type_k = GGML_TYPE_F16) {
    auto params = llama_context_default_params();
    params.n_ctx = 256;
    params.n_batch = 32;
    params.n_seq_max = 2;
    params.n_threads = params.n_threads_batch = 1;
    params.kv_unified = true;
    params.type_k = type_k;
    return llama_context_ptr(llama_init_from_model(model, params));
}

static bytes get_state(llama_context * ctx, llama_seq_id seq) {
    bytes state(llama_state_seq_get_size(ctx, seq));
    REQUIRE(!state.empty() && llama_state_seq_get_data(ctx, state.data(), state.size(), seq) == state.size());
    return state;
}

static bytes read_file(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    return bytes(std::istreambuf_iterator<char>(in), {});
}

static void write_file(const fs::path & path, const bytes & data) {
    REQUIRE(std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(data.data()), data.size()).good());
}

static void run(const fs::path & dir) {
    auto model = make_model(1, 64, 32);
    REQUIRE(model != nullptr);
    auto ctx = make_context(model.get());
    REQUIRE(ctx != nullptr);

    constexpr llama_seq_id target = 1;
    const auto empty = get_state(ctx.get(), target);
    llama_token tokens[] = {1, 3, 4};
    REQUIRE(llama_decode(ctx.get(), llama_batch_get_one(tokens, 3)) == 0);
    const auto valid = get_state(ctx.get(), 0);
    const auto state_dir = dir / "states";
    REQUIRE(fs::create_directory(state_dir));
    const auto valid_path = state_dir / "valid.bin";
    const auto invalid_path = state_dir / "invalid.bin";
    const auto saved = llama_state_seq_save_file(ctx.get(), valid_path.c_str(), 0, tokens, 3);
    const auto valid_file = read_file(valid_path);
    REQUIRE(saved == valid_file.size());

    const auto load = [&](const fs::path & path, size_t & count) {
        llama_token out[3] = {};
        const auto n = llama_state_seq_load_file(ctx.get(), path.c_str(), target, out, 3, &count);
        if (n != 0) {
            CHECK(count == 3 && memcmp(out, tokens, sizeof(tokens)) == 0);
        }
        return n;
    };
    size_t count = 0;
    REQUIRE(load(valid_path, count) == saved);
    REQUIRE(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), target) == 2);

    auto memory = llama_get_memory(ctx.get());
    REQUIRE(llama_memory_seq_rm(memory, target, -1, -1));
    llama_token prior_token = 5;
    llama_pos prior_pos = 0;
    int32_t n_seq_id = 1;
    llama_seq_id target_id = target;
    llama_seq_id * ids = &target_id;
    llama_batch prior = {};
    prior.n_tokens = 1;
    prior.token = &prior_token;
    prior.pos = &prior_pos;
    prior.n_seq_id = &n_seq_id;
    prior.seq_id = &ids;
    REQUIRE(llama_decode(ctx.get(), prior) == 0);
    const auto previous = get_state(ctx.get(), target);
    REQUIRE(previous != empty);

    const auto seed_target = [&] {
        REQUIRE(llama_state_seq_set_data(ctx.get(), previous.data(), previous.size(), target) == previous.size());
        REQUIRE(get_state(ctx.get(), target) == previous);
    };
    const auto check_integrity = [&] {
        const auto after = get_state(ctx.get(), target);
        CHECK(after == previous || after == empty);
        CHECK(get_state(ctx.get(), 0) == valid);
    };
    const auto reject_file = [&](const fs::path & path) {
        seed_target();
        size_t untouched = 99;
        CHECK(load(path, untouched) == 0);
        CHECK(untouched == 99);
        check_integrity();
    };
    const auto reject_both = [&](const char * name, const bytes & buf, const bytes & file) {
        fprintf(stderr, "Case: %s\n", name);
        seed_target();
        CHECK(llama_state_seq_set_data(ctx.get(), buf.data(), buf.size(), target) == 0);
        check_integrity();
        write_file(invalid_path, file);
        reject_file(invalid_path);
    };

    // The buffer has magic and source seq ID. The file has magic, version, token
    // count and tokens. Both then encode the same KV payload.
    constexpr size_t buf_header = 2 * sizeof(uint32_t);
    constexpr size_t file_header = 3 * sizeof(uint32_t) + sizeof(tokens);
    REQUIRE(valid.size() - buf_header == valid_file.size() - file_header);
    REQUIRE(memcmp(valid.data() + buf_header, valid_file.data() + file_header, valid.size() - buf_header) == 0);
    reject_both("truncated header", bytes(valid.begin(), valid.begin() + 2),
               bytes(valid_file.begin(), valid_file.begin() + 2));

    // Unified Llama KV: n_stream, cell_count, then (pos, n_seq_id, seq_id)
    // for each token, V transposition, layer count, K type and K row size.
    constexpr size_t first_pos = 2 * sizeof(uint32_t);
    constexpr size_t v_trans = first_pos + 3 * 3 * sizeof(uint32_t);
    constexpr size_t first_tensor = v_trans + 3 * sizeof(uint32_t) + sizeof(uint64_t);
    const auto truncate = [&](const char * name, size_t payload_size) {
        reject_both(name, bytes(valid.begin(), valid.begin() + buf_header + payload_size),
                    bytes(valid_file.begin(), valid_file.begin() + file_header + payload_size));
    };
    truncate("truncated inside K tensor", first_tensor + 1);
    truncate("truncated at EOF", valid.size() - buf_header - 1);

    bytes buf = valid;
    bytes file = valid_file;
    buf.push_back(0x5a);
    file.push_back(0x5a);
    reject_both("trailing byte", buf, file);
    buf = valid;
    file = valid_file;
    buf[0] ^= 0xff;
    file[0] ^= 0xff;
    reject_both("bad magic", buf, file);

    const auto corrupt = [&](const char * name, size_t offset, uint32_t value) {
        buf = valid;
        file = valid_file;
        memcpy(buf.data() + buf_header + offset, &value, sizeof(value));
        memcpy(file.data() + file_header + offset, &value, sizeof(value));
        reject_both(name, buf, file);
    };
    corrupt("bad stream count", 0, 0);
    corrupt("bad cell count", sizeof(uint32_t), UINT32_MAX);
    corrupt("negative cell position", first_pos, UINT32_MAX);
    corrupt("bad V transposition", v_trans, 2);

    for (const auto & mismatch : {
            std::make_tuple("layer count", 2, 64, 32, GGML_TYPE_F16),
            std::make_tuple("head dimension", 1, 64, 16, GGML_TYPE_F16),
            std::make_tuple("embedding width", 1, 96, 48, GGML_TYPE_F16),
            std::make_tuple("KV tensor type", 1, 64, 32, GGML_TYPE_F32)}) {
        const auto & [name, layers, embd, head_dim, type] = mismatch;
        auto other_model = make_model(layers, embd, head_dim);
        REQUIRE(other_model != nullptr);
        auto other = make_context(other_model.get(), type);
        REQUIRE(other != nullptr);
        REQUIRE(llama_decode(other.get(), llama_batch_get_one(tokens, 3)) == 0);
        REQUIRE(llama_state_seq_save_file(other.get(), invalid_path.c_str(), 0, tokens, 3) > 0);
        reject_both(name, get_state(other.get(), 0), read_file(invalid_path));
    }

    fprintf(stderr, "Case: bad file version\n");
    file = valid_file;
    file[sizeof(uint32_t)] ^= 0xff;
    write_file(invalid_path, file);
    reject_file(invalid_path);
    fprintf(stderr, "Case: bad file token count\n");
    file = valid_file;
    const uint32_t bad_token_count = 4;
    memcpy(file.data() + 2 * sizeof(uint32_t), &bad_token_count, sizeof(bad_token_count));
    write_file(invalid_path, file);
    reject_file(invalid_path);

    fs::remove(invalid_path);
    const auto outside_path = dir / "outside.bin";
    write_file(outside_path, valid_file);
    for (const auto & target_path : {valid_path, outside_path}) {
        fprintf(stderr, "Case: symlink to %s\n", target_path.c_str());
        fs::create_symlink(target_path, invalid_path);
        reject_file(invalid_path);
        CHECK(fs::is_symlink(invalid_path) && read_file(target_path) == valid_file);
        fs::remove(invalid_path);
    }
    fprintf(stderr, "Case: FIFO\n");
    REQUIRE(mkfifo(invalid_path.c_str(), 0600) == 0);
    reject_file(invalid_path);
}

int main() {
    char dir[] = "/tmp/state-seq-negative-XXXXXX";
    REQUIRE(mkdtemp(dir) != nullptr);
    llama_backend_init();
    run(dir);
    llama_backend_free();
    fs::remove_all(dir);
    fprintf(stderr, "test-state-seq-negative-paths: %d checks, %d failed\n", checks, failures);
    return failures != 0;
}
