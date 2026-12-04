#include "ngram-map.h"

#include <cstdio>
#include <random>

int main() {
    common_ngram_simple_index index;
    const common_ngram_simple_config config{3, 8};
    llama_tokens tokens(256, 1);
    tokens[100] = 4; tokens[101] = 5; tokens[102] = 6; tokens[103] = 77;
    tokens[254] = 4; tokens[255] = 5;
    auto check = [&](llama_token sampled) {
        return common_ngram_simple_draft(config, tokens, sampled) ==
               common_ngram_simple_draft_indexed(config, index, tokens, sampled);
    };
    if (!check(6)) return 1;
    tokens[100] = 9;
    if (!check(6)) return 1;
    tokens[100] = 4;
    if (!check(6)) return 1;

    std::mt19937 rng(123);
    for (int i = 0; i < 12000; ++i) {
        switch (rng() % 8) {
            case 0: tokens.resize(rng() % 300); break;
            case 1: if (!tokens.empty()) tokens[rng() % tokens.size()] = rng() % 8; break;
            case 2: if (tokens.size() > 5) tokens.erase(tokens.begin() + 2, tokens.begin() + 5); break;
            case 3: index.reset(); break;
            default:
                for (unsigned j = 0, n = rng() % 25; j < n; ++j) tokens.push_back(rng() % 8);
        }
        if (!check(rng() % 8)) {
            std::fprintf(stderr, "mismatch at iteration %d\n", i);
            return 1;
        }
    }
    return 0;
}
