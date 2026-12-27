#include "llama-hidraft.h"

#include <cstdio>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
        std::abort(); \
    } \
} while (false)

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    CHECK(_putenv_s(name, value ? value : "") == 0);
#else
    CHECK((value ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
}

int main() {
    using namespace llama_hidraft;
    static_assert(config::block == 8);
    for (const int t0 : {0, 1000, 2048}) {
        const auto slots = select_slots(nullptr, t0);
        CHECK(slots.size() == static_cast<size_t>(t0));
        for (int slot = 0; slot < t0; ++slot) {
            CHECK(slots[slot] == slot);
        }
    }

    // Expected positions from page_mask with recent=512 and stable score ordering.
    for (const int t0 : {2049, 4096, 4099, 32768}) {
        std::vector<double> scores(t0 + config::block, 0.0);
        const int start = t0 - 512;
        const int needle = (start / 64 - 1) * 64;
        scores[needle + 63] = 1.0;
        std::fill(scores.begin() + start / 64 * 64, scores.end(), 100.0);
        const auto slots = select_slots(scores.data(), t0);
        CHECK(slots.size() == 2048);
        for (int slot = 0; slot < 2048; ++slot) {
            const int pos = slot < 23 * 64 ? slot
                          : slot < 24 * 64 ? needle + slot - 23 * 64
                          : start + slot - 24 * 64;
            CHECK(slots[slot] == pos);
        }
    }

    config cfg;
    cfg.budget = 37;
    cfg.recent = 10;
    cfg.page = 8;
    std::vector<double> scores(61, 0.0);
    scores[40] = 7.0;
    const auto slots = select_slots(scores.data(), 61, cfg);
    CHECK(slots.size() == 37);
    for (int slot = 0; slot < 37; ++slot) {
        CHECK(slots[slot] == (slot < 16 ? slot : slot + 24));
    }

    set_env("LLAMA_HIDRAFT_ENABLE", nullptr);
    set_env("LLAMA_HIDRAFT_BUDGET", "4096");
    set_env("LLAMA_HIDRAFT_RECENT", "1024");
    set_env("LLAMA_HIDRAFT_PAGE", "128");
    cfg = config_from_env();
    CHECK(!cfg.enabled && cfg.budget == 2048 && cfg.recent == 512 && cfg.page == 64);
    set_env("LLAMA_HIDRAFT_ENABLE", "0");
    CHECK(!config_from_env().enabled);
    set_env("LLAMA_HIDRAFT_ENABLE", "1");
    cfg = config_from_env();
    CHECK(cfg.enabled && cfg.budget == 4096 && cfg.recent == 1024 && cfg.page == 128);
    set_env("LLAMA_HIDRAFT_PAGE", "0");
    CHECK(!config_from_env().enabled);
}
