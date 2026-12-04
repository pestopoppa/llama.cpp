#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../src/llama-grammar.h"
#include "../src/llama-vocab.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <thread>

using grammar_ptr = std::unique_ptr<llama_grammar, decltype(&llama_grammar_free_impl)>;

static grammar_ptr make_grammar(const llama_vocab * vocab, const std::string & text, bool reference = false,
                                bool lazy = false, const char ** patterns = nullptr, size_t n_patterns = 0,
                                const llama_token * tokens = nullptr, size_t n_tokens = 0) {
    // An unreachable token rule forces the legacy matcher without changing the language.
    const std::string source = text + (reference ? "\nunused ::= <[1]>\n" : "");
    grammar_ptr result(llama_grammar_init_impl(vocab, source.c_str(), "root", lazy,
                       patterns, n_patterns, tokens, n_tokens), llama_grammar_free_impl);
    assert(result);
    return result;
}

static std::vector<llama_token_data> candidates(const llama_vocab * vocab) {
    std::vector<llama_token_data> result;
    for (uint32_t i = 0; i < vocab->n_tokens(); ++i) {
        result.push_back({llama_token(i), float(i % 17), float(i % 7)});
    }
    return result;
}

static void compare(const llama_grammar & fast, const llama_grammar & reference,
                    const std::vector<llama_token_data> & input, const char * context = "apply") {
    auto a = input;
    auto b = input;
    llama_token_data_array aa = {a.data(), a.size(), -1, false};
    llama_token_data_array bb = {b.data(), b.size(), -1, false};
    llama_grammar_apply_impl(fast, &aa);
    llama_grammar_apply_impl(reference, &bb);
    assert(aa.size == bb.size && aa.selected == bb.selected && aa.sorted == bb.sorted);
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].logit != b[i].logit) {
            fprintf(stderr, "%s: mask mismatch at slot %zu, token %d\n", context, i, a[i].id);
            abort();
        }
        assert(a[i].id == b[i].id && a[i].p == b[i].p);
    }
}

static void add_edge_pieces(const llama_vocab * vocab, bool alternate) {
    std::string long_utf8;
    for (int i = 0; i < 512; ++i) {
        long_utf8 += "\xc3\xa9";
    }
    const std::vector<std::string> pieces = {
        "", std::string(1, '\0'), std::string("a\0b", 3), "\x80", "\xc3", "\xe2\x82", "\xf0\x9f\x98",
        "\xc3\xa9", "\xe2\x82\xac", "\xf0\x9f\x98\x80", "a\xc3", "abc", "abc", "abcd", "abz",
        std::string(512, 'a'), std::string(1024, 'b'), "\xc0\x80", "\xc0\x80x", "\x01", "a\xe2\x82", long_utf8,
    };
    // Override only the decoded-piece cache in this test's private model.
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (!vocab->is_eog(llama_token(i))) {
            const_cast<std::string &>(vocab->token_to_piece(llama_token(i))) = alternate ? "z" + pieces[i] : pieces[i];
        }
    }
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    auto params = llama_model_default_params();
    params.vocab_only = true;
    auto * model = llama_model_load_from_file(argv[1], params);
    auto * other_model = llama_model_load_from_file(argv[1], params);
    assert(model && other_model);
    const auto * vocab = llama_model_get_vocab(model);
    const auto * other_vocab = llama_model_get_vocab(other_model);
    add_edge_pieces(vocab, false);
    add_edge_pieces(other_vocab, true);
    const auto full = candidates(vocab);
    std::mt19937 rng(271);
    size_t checks = 0;
    const std::vector<std::string> grammars = {
            "root ::= [a-z]*", "root ::= \"abc\" | \"abz\" | \"\"", "root ::= .+",
            "root ::= [^a-z]+", "root ::= [\\u00e9\\u20ac\\U0001f600]+",
            "root ::= (\"a\" root)?", "root ::= <[11]> | !<[12]>", "root ::= \"" + std::string(512, 'a') + "\""};
    for (const std::string & text : grammars) {
        auto fast = make_grammar(vocab, text);
        auto ref = make_grammar(vocab, text, true);
        for (int variant = 0; variant < 5; ++variant) {
            auto input = full;
            if (variant > 0) {
                std::shuffle(input.begin(), input.end(), rng);
                input.resize(variant == 1 ? input.size() / 2 : variant == 2 ? input.size() / 3 : 7);
                input.push_back(input.front());
            }
            compare(*fast, *ref, input);
            ++checks;
        }
        auto clone = grammar_ptr(llama_grammar_clone_impl(*fast), llama_grammar_free_impl);
        fast.reset();
        compare(*clone, *ref, full);
        clone->vocab = other_vocab;
        auto other_ref = make_grammar(other_vocab, text, true);
        compare(*clone, *other_ref, candidates(other_vocab), ("vocab replacement: " + text).c_str());
        checks += 2;
        for (const llama_partial_utf8 partial : {llama_partial_utf8{3, 1}, {2, 2}, {0, -1}}) {
            ref->partial_utf8 = partial;
            auto pending = make_grammar(vocab, text);
            pending->partial_utf8 = partial;
            compare(*pending, *ref, full);
            ++checks;
        }
    }
    for (int trigger = 0; trigger < 2; ++trigger) {
        const char * pattern = "(abc)";
        const llama_token token = 11;
        auto fast = make_grammar(vocab, "root ::= [a-z]*", false, true,
                                 trigger ? nullptr : &pattern, trigger ? 0 : 1,
                                 trigger ? &token : nullptr, trigger ? 1 : 0);
        auto ref = make_grammar(vocab, "root ::= [a-z]*", true, true,
                                trigger ? nullptr : &pattern, trigger ? 0 : 1,
                                trigger ? &token : nullptr, trigger ? 1 : 0);
        compare(*fast, *ref, full);
        llama_grammar_accept_impl(*fast, token);
        llama_grammar_accept_impl(*ref, token);
        assert(!fast->awaiting_trigger);
        compare(*fast, *ref, full);
        checks += 2;
    }
    auto fast = make_grammar(vocab, "root ::= [a-z]*");
    auto ref = make_grammar(vocab, "root ::= [a-z]*", true);
    std::atomic<bool> start{false};
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back([&] {
            while (!start.load()) { std::this_thread::yield(); }
            compare(*fast, *ref, full);
            auto clone = grammar_ptr(llama_grammar_clone_impl(*fast), llama_grammar_free_impl);
            compare(*clone, *ref, full);
        });
    }
    start = true;
    for (auto & thread : threads) {
        thread.join();
    }
    fast.reset();
    ref.reset();
    for (const std::string & piece : {std::string("\xc3"), std::string()}) {
        for (uint32_t i = 0; i < vocab->n_tokens(); ++i) {
            if (!vocab->is_eog(llama_token(i))) {
                const_cast<std::string &>(vocab->token_to_piece(llama_token(i))) = piece;
            }
        }
        auto partial_only = make_grammar(vocab, "root ::= .*");
        auto partial_ref = make_grammar(vocab, "root ::= .*", true);
        compare(*partial_only, *partial_ref, full, "empty codepoint index");
        ++checks;
    }
    llama_model_free(other_model);
    llama_model_free(model);
    printf("PASS: %zu differential cases and concurrent apply/clone\n", checks);
}
