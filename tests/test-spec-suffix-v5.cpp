#include "speculative.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

static size_t passed = 0;

static void check(bool ok, const char * name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        std::exit(1);
    }
    ++passed;
}

static llama_tokens tokens(const std::string & text) {
    return llama_tokens(text.begin(), text.end());
}

static llama_tokens oracle(const llama_tokens & h, int32_t cap, size_t & length, size_t & end) {
    length = end = 0;
    for (size_t e = 0; e + 1 < h.size(); ++e) {
        size_t n = 0;
        while (n <= e && h[e - n] == h[h.size() - 1 - n]) {
            ++n;
        }
        if (n >= length) {
            length = n;
            end = e;
        }
    }
    if (length < 2 || cap <= 0) {
        return {};
    }
    const size_t width = length < 8 ? std::min<size_t>(cap, 2*length) : (size_t) cap;
    const size_t count = std::min(width, h.size() - end - 1);
    return llama_tokens(h.begin() + end + 1, h.begin() + end + 1 + count);
}

static void compare(common_speculative_suffix_v5 & cursor, const llama_tokens & h, int32_t cap = 16) {
    llama_tokens prompt(h.begin(), h.end() - 1);
    cursor.sync(prompt, h.back());
    llama_tokens result;
    cursor.draft(cap, result);
    size_t length, end;
    const auto expected = oracle(h, cap, length, end);
    check(result == expected, "draft matches exhaustive longest/latest oracle");
    check(cursor.match_length() == length, "exact match length");
    if (length > 0) {
        check(cursor.match_end() == end, "exact latest end position");
    }
}

static void set_min_match(const char * value) {
#ifdef _WIN32
    _putenv_s("LLAMA_SPEC_SUFFIX_MIN_MATCH", value ? value : "");
#else
    if (value) {
        setenv("LLAMA_SPEC_SUFFIX_MIN_MATCH", value, 1);
    } else {
        unsetenv("LLAMA_SPEC_SUFFIX_MIN_MATCH");
    }
#endif
}

// Draft through the production path, which applies the configured minimum match.
static llama_tokens production_draft(const llama_tokens & h, int32_t n_max = 32) {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_SUFFIX_V5 };
    params.draft.n_max = n_max;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    llama_tokens prompt(h.begin(), h.end() - 1);
    llama_tokens result;
    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
    dp.prompt = &prompt;
    dp.id_last = h.back();
    dp.n_past = (llama_pos) prompt.size();
    dp.n_max = -1;
    dp.result = &result;
    dp.drafting = true;
    common_speculative_draft(spec.get());
    return result;
}

static void test_min_match_and_width() {
    const std::string filler = "0123456789ABCDEFGHIJKLMNOPQRSTUV";
    // history whose longest repeated suffix is exactly the first n letters of "abcdefghij"
    auto repeat = [&](size_t n) {
        const std::string key = std::string("abcdefghij").substr(0, n);
        return tokens("<" + key + filler + ">" + key);
    };

    set_min_match(nullptr);
    for (size_t n = 2; n <= 10; ++n) {
        const size_t width = n < 4 ? 0 : n < 8 ? 2*n : 32;
        check(production_draft(repeat(n)) == tokens(filler.substr(0, width)), "default minimum and width by match length");
    }
    check(production_draft(repeat(7), 5) == tokens(filler.substr(0, 5)), "n_max bounds a short match");

    for (const char * value : { "2", "3" }) {
        set_min_match(value);
        const size_t n = (size_t) std::atoi(value);
        check(production_draft(repeat(n)) == tokens(filler.substr(0, 2*n)), "env lowers minimum");
    }
    set_min_match("6");
    check(production_draft(repeat(5)).empty(), "env raises minimum");
    for (const char * value : { "1", "0", "-3", "2x", "" }) {
        set_min_match(value);
        check(production_draft(repeat(3)).empty(), "invalid env keeps default");
    }
    set_min_match(nullptr);
}

int main() {
    test_min_match_and_width();

    common_speculative_suffix_v5 cursor;
    llama_tokens result;
    cursor.draft(16, result);
    check(result.empty(), "uninitialized cursor");
    auto history = tokens("turn1: value = old();\nturn2: value = new();\nturn3: value = ");
    compare(cursor, history);
    cursor.draft(16, result);
    check(result == tokens("new();\nturn3: va"), "most recent edit continuation");
    compare(cursor, tokens("abcXYZ"));
    cursor.draft(16, result);
    check(result.empty(), "nonmatching prefix");
    compare(cursor, tokens("abXabYab"));
    cursor.draft(16, result);
    check(result == tokens("Yab"), "latest of equal-length matches");
    compare(cursor, tokens("zabcQbcRzabc"));
    cursor.draft(1, result);
    check(result == tokens("Q"), "longest beats newer shorter match");
    compare(cursor, tokens("abXabYab"), 0);
    compare(cursor, tokens("abXabYab"), -1);
    cursor.draft(16, result, 3);
    check(result.empty(), "minimum match enforced");
    compare(cursor, tokens("abXabYa"));
    cursor.draft(16, result, 1);
    check(result.empty(), "minimum match cannot be below two");
    compare(cursor, tokens("aaaaaa"));
    compare(cursor, tokens("a"));
    compare(cursor, tokens("abababababab"));
    compare(cursor, tokens("abab"));
    compare(cursor, tokens("abac"));
    cursor.reset();
    cursor.draft(16, result);
    check(result.empty(), "reset clears match");

    std::mt19937 rng(1701);
    history.clear();
    for (int i = 0; i < 2500; ++i) {
        if (history.size() > 5 && rng() % 9 == 0) {
            history.resize(1 + rng() % (history.size() - 1));
        }
        if (!history.empty() && rng() % 11 == 0) {
            history[rng() % history.size()] = (llama_token) (rng() % 7);
        }
        history.push_back((llama_token) (rng() % 7));
        compare(cursor, history, (int32_t) (rng() % 19));
    }
    for (int pattern = 0; pattern < 50; ++pattern) {
        history.clear();
        for (int i = 0; i < 120; ++i) {
            history.push_back((llama_token) (rng() % (1 + pattern % 13)));
            compare(cursor, history);
        }
    }

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_SUFFIX_V5 };
    params.draft.n_max = 16;
    check(common_speculative_type_from_name("suffix-v5") == COMMON_SPECULATIVE_TYPE_SUFFIX_V5, "type parser");
    check(common_speculative_type_to_str(params.types[0]) == "suffix-v5", "type name");
    check(std::string(common_speculative_all_types_str()).find("suffix-v5") != std::string::npos, "CLI type list");
    check(common_speculative_n_max(&params) == 16, "configured width");
    common_speculative_ptr spec(common_speculative_init(params, 2));
    check(spec != nullptr, "model-free init");
    check(!common_speculative_need_embd(spec.get()) && !common_speculative_need_embd_nextn(spec.get()), "no target embedding changes");
    auto prompt = tokens("abcdXabcdYab");
    llama_tokens other_prompt = tokens("unique");
    llama_tokens other_result;
    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
    auto & other = common_speculative_get_draft_params(spec.get(), 1);
    dp.prompt = &prompt;
    dp.id_last = 'a';
    dp.n_past = (llama_pos) prompt.size();
    dp.result = &result;
    dp.n_max = 2;
    std::vector<common_speculative_token_dist> dists(1);
    dp.dists = &dists;
    other.prompt = &other_prompt;
    other.id_last = '!';
    other.n_past = (llama_pos) other_prompt.size();
    other.result = &other_result;
    common_speculative_begin(spec.get(), 0, prompt);
    prompt.push_back('c');
    dp.id_last = 'd';
    result.clear();
    dp.drafting = other.drafting = true;
    common_speculative_draft(spec.get());
    check(result == tokens("Ya"), "production width cap and anchor convention");
    check(dists.empty(), "no stale proposal distributions");
    check(other_result.empty(), "sequence isolation");
    common_speculative_accept(spec.get(), 0, 0);
    prompt = tokens("abcdXabcdZabc");
    result.clear();
    dp.drafting = true;
    common_speculative_draft(spec.get());
    check(result == tokens("Za"), "rejection and edited history have no stale continuation");
    result.clear();
    dp.n_max = -1;
    dp.drafting = true;
    common_speculative_draft(spec.get());
    check(result == tokens("Zabcd"), "default per-call budget");
    common_speculative_accept(spec.get(), 0, 1);
    result.clear();
    dp.n_max = 0;
    dp.drafting = true;
    common_speculative_draft(spec.get());
    check(result.empty(), "zero per-call budget");

    const auto line = tokens("void edit() { value = updated(value); return; }\n");
    history.clear();
    for (int i = 0; i < 180; ++i) {
        history.insert(history.end(), line.begin(), line.end());
    }
    llama_tokens bench_prompt(history.begin(), history.end() - 1);
    cursor.sync(bench_prompt, history.back());
    constexpr int repeats = 100000;
    size_t total = 0;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        cursor.draft(16, result);
        total += result.size();
    }
    const double draft_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
    start = std::chrono::steady_clock::now();
    for (int i = 0; i < 2000; ++i) {
        bench_prompt.push_back(history.back());
        history.push_back(line[i % line.size()]);
        cursor.sync(bench_prompt, history.back());
        cursor.draft(16, result);
        total += result.size();
    }
    const double step_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 2000;
    check(total > 0, "benchmark drafts emitted");
    std::printf("%zu/%zu checks passed; draft latency %.3f us; sync+draft latency %.3f us (8K-10K history)\n", passed, passed, draft_us, step_us);
    return 0;
}
