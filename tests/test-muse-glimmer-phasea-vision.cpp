#include "../tools/mtmd/clip-impl.h"
#include "../tools/mtmd/clip-model.h"
#include "../tools/mtmd/mtmd-image.h"
#include "../tools/mtmd/mtmd-video.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <filesystem>
#include <random>

void test_muse_glimmer_phasea_vision();

static void check(bool ok, const char * what) {
    if (!ok) { throw std::runtime_error(what); }
}

static void test_video() {
    const std::vector<std::tuple<int, float, int, int, int>> cases = {
        {1, 30, 1, 0, 0}, {360, 60, 12, 2, 65}, {456, 24, 38, 18, 221},
        {2000, 25, 160, 80, 1005}, {706, 24, 58, 19, 234},
        {344, 30, 22, 15, 245}, {25339, 30, 600, 396, 16750},
    };
    for (const auto & c : cases) {
        const auto cfg = mtmd_video_config_init(MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER, nullptr,
                                               64, 64, std::get<0>(c), std::get<1>(c));
        check(cfg.n_frames == std::get<2>(c), "video sample count");
        const auto indices = mtmd_muse_glimmer_frame_indices(std::get<0>(c), cfg.n_frames);
        check(indices.front() == 0 && indices.back() == std::get<0>(c) - 1, "video endpoints");
        check(indices[std::get<3>(c)] == std::get<4>(c), "video interior index");
        check(std::is_sorted(indices.begin(), indices.end()), "video sample order");
    }
}

struct fixture {
    std::filesystem::path directory;
    std::string path;
    fixture(const char * projector) {
        directory = std::filesystem::temp_directory_path() /
            ("test-muse-glimmer-phasea-" + std::to_string(std::random_device{}()));
        check(std::filesystem::create_directory(directory), "temporary GGUF directory");
        path = (directory / "model.gguf").string();
        gguf_context * file = gguf_init_empty();
        gguf_set_val_bool(file, "clip.has_vision_encoder", true);
        gguf_set_val_str(file, "clip.projector_type", projector);
        for (const auto & kv : std::vector<std::pair<const char *, uint32_t>>{
                 {"clip.vision.embedding_length", 8}, {"clip.vision.feed_forward_length", 16},
                 {"clip.vision.attention.head_count", 2}, {"clip.vision.block_count", 2},
                 {"clip.vision.projection_dim", 8}, {"clip.vision.image_size", 4},
                 {"clip.vision.patch_size", 2}, {"clip.vision.spatial_merge_size", 2}}) {
            gguf_set_val_u32(file, kv.first, kv.second);
        }
        gguf_set_val_f32(file, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
        const float mean[] = {0, 0, 0}, std[] = {1, 1, 1};
        gguf_set_arr_data(file, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
        gguf_set_arr_data(file, "clip.vision.image_std", GGUF_TYPE_FLOAT32, std, 3);
        ggml_context * ctx = ggml_init({1024 * 1024, nullptr, false});
        auto tensor = [&](const std::string & name, std::vector<int64_t> shape, float value = 0) {
            auto * t = ggml_new_tensor(ctx, GGML_TYPE_F32, shape.size(), shape.data());
            ggml_set_name(t, name.c_str());
            std::fill_n((float *) t->data, ggml_nelements(t), value);
            gguf_add_tensor(file, t);
            return t;
        };
        tensor("v.patch_embd.weight", {2, 2, 3, 8}, 1);
        tensor("v.patch_embd.weight.1", {2, 2, 3, 8}, 2);
        auto * pos = tensor("v.position_embd.weight", {8, 4});
        for (int i = 0; i < 32; ++i) { ((float *) pos->data)[i] = (i / 8) % 2 + 10 * (i / 16); }
        for (int layer = 0; layer < 2; ++layer) {
            const std::string p = "v.blk." + std::to_string(layer) + ".";
            for (const auto * name : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
                tensor(p + name + ".weight", {8, 8});
            }
            tensor(p + "ffn_up.weight", {8, 16});
            tensor(p + "ffn_down.weight", {16, 8});
        }
        auto * mm0 = tensor("mm.0.weight", {32, 8});
        auto * mm1 = tensor("mm.1.weight", {8, 8});
        auto * mm2 = tensor("mm.2.weight", {8, 8});
        for (int i = 0; i < 8; ++i) {
            ((float *) mm0->data)[i * 32 + i] = 1;
            ((float *) mm1->data)[i * 8 + i] = 1;
            ((float *) mm2->data)[i * 8 + i] = 1;
        }
        check(gguf_write_to_file(file, path.c_str(), false), "write fixture");
        gguf_free(file);
        ggml_free(ctx);
    }
    ~fixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
        std::filesystem::remove(directory, error);
    }
};

static bool capture(ggml_tensor * t, bool ask, void * data) {
    if (std::string(t->name) != "after_posemb") { return false; }
    if (!ask) {
        auto & values = *static_cast<std::vector<float> *>(data);
        values.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
    }
    return true;
}

static void test_vision(const char * projector, bool video) {
    fixture file(projector);
    std::vector<float> positions;
    clip_context_params params{};
    params.flash_attn_type = CLIP_FLASH_ATTN_TYPE_DISABLED;
    params.cb_eval = capture;
    params.cb_eval_user_data = &positions;
    const auto loaded = clip_init(file.path.c_str(), params);
    check(loaded.ctx_v && !loaded.ctx_a, "load synthetic projector");
    std::unique_ptr<clip_ctx, decltype(&clip_free)> ctx(loaded.ctx_v, clip_free);
    mtmd_image_preprocessor_muse_glimmer preproc(ctx.get());
    clip_image_u8 placeholder;
    placeholder.set_size({160, 80}, true);
    const auto resized = video ? preproc.preprocess_video_frame(placeholder) : preproc.preprocess(placeholder);
    check(resized.entries.size() == 1, "single non-square image");
    const auto size = resized.entries[0].get_size();
    const bool v15 = std::string(projector) == "muse-glimmer-1.5";
    const int expected_width = video && !v15 ? 64 : 160;
    check(size.width == expected_width && size.height == expected_width / 2, "non-square resize orientation");

    clip_image_f32_batch batch;
    batch.is_video = video;
    for (int i = 0; i < (video ? 2 : 1); ++i) {
        clip_image_f32 image;
        image.set_size({16, 8}, false, false);
        image.cpy_buf(std::vector<float>(16 * 8 * 3, i == 0 ? 1.0f : 3.0f));
        batch.entries.push_back(std::move(image));
    }
    const int stride = video && v15 ? 8 : 4;
    check(clip_n_output_tokens_x(ctx.get(), &batch.entries[0], video) == 16 / stride, "token width");
    check(clip_n_output_tokens_y(ctx.get(), &batch.entries[0], video) == 8 / stride, "token height");
    std::vector<float> output((16 / stride) * (8 / stride) * 8);
    check(clip_image_batch_encode(ctx.get(), 1, &batch, output), "CPU vision graph");
    check(output.size() == size_t((16 / stride) * (8 / stride) * 8), "vision output dimensions");
    check(positions.size() == 8 * 8 * 4, "position tensor dimensions");
    const int w = v15 ? 8 : 4, h = v15 ? 4 : 8;
    const float conv = video ? 84.0f : 36.0f;
    for (int i = 0; i < w * h; ++i) {
        const float x = std::max(0.0f, std::min(1.0f, ((i % w) + 0.5f) * 2 / w - 0.5f));
        const float y = std::max(0.0f, std::min(1.0f, ((i / w) + 0.5f) * 2 / h - 0.5f));
        check(std::fabs(positions[i * 8] - (conv + x + 10 * y)) < 1e-4f, "position orientation and temporal slabs");
    }
    const int pf = video && v15 ? 2 : 1;
    const int output_width = 16 / stride;
    auto gelu = [](float x) { return 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f))); };
    for (size_t i = 0; i < output.size(); ++i) {
        const int spatial = (i % 8) % 4;
        const int token = i / 8;
        const int x = ((token % output_width) * 2 + spatial % 2) * pf;
        const int y = ((token / output_width) * 2 + spatial / 2) * pf;
        float expected = 0;
        for (int dy = 0; dy < pf; ++dy) {
            for (int dx = 0; dx < pf; ++dx) {
                expected += positions[((y + dy) * 8 + x + dx) * 8] / (pf * pf);
            }
        }
        expected = gelu(gelu(expected));
        check(std::fabs(output[i] - expected) < 1e-4f, "pool, inverse permutation and pixel shuffle values");
    }
    check(std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); }), "finite vision output");
}

void test_muse_glimmer_phasea_vision() {
    test_video();
    for (const auto * projector : {"muse-glimmer", "muse-glimmer-1.5"}) {
        test_vision(projector, false);
        test_vision(projector, true);
    }
}
