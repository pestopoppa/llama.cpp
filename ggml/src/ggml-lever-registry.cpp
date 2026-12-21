#include "ggml-lever-registry.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {
struct lever_info {
    const char * key;
    const char * legacy_env;
    bool default_on;
    const char * substrate;
    const char * depends;
    const char * conflicts;
    bool value_tunable; // DESC "[value] ...": numeric/string knob, never parsed as a boolean alias
};
// constexpr keeps info[] constant-initialized (no static-init-order hazard for early ggml_lever_enabled callers).
constexpr bool is_value_desc(const char * d) {
    return d[0] == '[' && d[1] == 'v' && d[2] == 'a' && d[3] == 'l' && d[4] == 'u' && d[5] == 'e' && d[6] == ']';
}
constexpr lever_info info[] = {
#define GGML_LEVER(ID, KEY, ENV, DEFAULT, SUBSTRATE, DEPENDS, CONFLICTS, DESC) {KEY, ENV, DEFAULT != 0, SUBSTRATE, DEPENDS, CONFLICTS, is_value_desc(DESC)},
#include "ggml-lever-registry.def"
#undef GGML_LEVER
};
struct alignas(64) lever_counters {
    std::atomic<uint64_t> fired{0};
    std::atomic<uint64_t> nodes{0};
};
lever_counters counters[GGML_LEVER_COUNT];
std::atomic<bool> ready{false};
std::mutex init_mutex;
bool enabled[GGML_LEVER_COUNT];
bool conflicts[GGML_LEVER_COUNT][GGML_LEVER_COUNT] = {};
bool exit_registered = false;
// Trivial storage survives static destruction; the exit handler can safely copy it.
char * witness_path = nullptr;

bool valid(ggml_lever_id id) {
    return id >= 0 && id < GGML_LEVER_COUNT;
}
std::string trim(const std::string & s) {
    const size_t first = s.find_first_not_of(" \t\r\n");
    return first == std::string::npos ? "" : s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}
std::vector<std::string> split(const char * csv) {
    std::vector<std::string> result;
    std::istringstream input(csv);
    std::string token;
    while (std::getline(input, token, ',')) {
        result.push_back(trim(token));
    }
    return result;
}
int lookup(const std::string & key) {
    for (int i = 0; i < GGML_LEVER_COUNT; ++i) {
        if (key == info[i].key) {
            return i;
        }
    }
    std::fprintf(stderr, "ggml-lever: unknown key '%s'\n", key.c_str());
    return -1;
}
void dump_at_exit() {
    if (witness_path) {
        ggml_lever_registry_write_witness_json(witness_path);
    }
}
void initialize(const char * override_spec) {
    for (int i = 0; i < GGML_LEVER_COUNT; ++i) {
        enabled[i] = info[i].default_on;
        const char * env = *info[i].legacy_env && !info[i].value_tunable ? std::getenv(info[i].legacy_env) : nullptr;
        if (env) {
            if (!std::strcmp(env, "0") || !std::strcmp(env, "false") || !std::strcmp(env, "off")) {
                enabled[i] = false;
            } else if (!std::strcmp(env, "1") || !std::strcmp(env, "true") || !std::strcmp(env, "on")) {
                enabled[i] = true;
            } else {
                std::fprintf(stderr, "ggml-lever: invalid boolean for %s: '%s'\n", info[i].legacy_env, env);
            }
        }
        std::memset(conflicts[i], 0, sizeof(conflicts[i]));
    }
    const char * spec = override_spec ? override_spec : std::getenv("GGML_LEVER_OVERRIDE");
    int mode = -1;
    for (std::string token : split(spec ? spec : "")) {
        const size_t eq = token.find('=');
        if (eq != std::string::npos) {
            const std::string action = trim(token.substr(0, eq));
            mode = action == "enable" ? 1 : action == "disable" ? 0 : -1;
            if (mode < 0) {
                std::fprintf(stderr, "ggml-lever: invalid action '%s'\n", action.c_str());
            }
            token = trim(token.substr(eq + 1));
        }
        if (mode < 0 || token.empty()) {
            std::fprintf(stderr, "ggml-lever: invalid override token '%s'\n", token.c_str());
            continue;
        }
        const int id = lookup(token);
        if (id >= 0) {
            enabled[id] = mode != 0;
        }
    }
    bool changed;
    do {
        changed = false;
        for (int i = 0; i < GGML_LEVER_COUNT; ++i) {
            if (!enabled[i]) {
                continue;
            }
            for (const std::string & dep : split(info[i].depends)) {
                const int parent = lookup(dep);
                if (parent < 0 || !enabled[parent]) {
                    enabled[i] = false;
                    changed = true;
                }
            }
        }
    } while (changed);
    for (int i = 0; i < GGML_LEVER_COUNT; ++i) {
        if (!enabled[i]) {
            continue;
        }
        for (const std::string & conflict : split(info[i].conflicts)) {
            const int other = lookup(conflict);
            if (other >= 0 && enabled[other] && !conflicts[i][other]) {
                conflicts[i][other] = conflicts[other][i] = true;
                std::fprintf(stderr, "ggml-lever: conflict: %s / %s\n", info[i].key, info[other].key);
            }
        }
    }
    const char * path = std::getenv("GGML_LEVER_WITNESS");
    char * copy = nullptr;
    if (path && *path) {
        copy = static_cast<char *>(std::malloc(std::strlen(path) + 1));
        if (copy) {
            std::strcpy(copy, path);
        }
        if (!exit_registered && std::atexit(dump_at_exit) == 0) {
            exit_registered = true;
        }
    }
    std::free(witness_path);
    witness_path = copy;
    ready.store(true, std::memory_order_release);
}
void ensure_initialized() {
    if (!ready.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(init_mutex);
        if (!ready.load(std::memory_order_relaxed)) {
            initialize(nullptr);
        }
    }
}
std::string quote(const char * value) {
    std::string result = "\"";
    const char hex[] = "0123456789abcdef";
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(value); *p; ++p) {
        if (*p == '"' || *p == '\\') {
            result += '\\';
            result += static_cast<char>(*p);
        } else if (*p < 0x20) {
            result += "\\u00";
            result += hex[*p >> 4];
            result += hex[*p & 15];
        } else {
            result += static_cast<char>(*p);
        }
    }
    return result + '"';
}
} // namespace

bool ggml_lever_enabled(ggml_lever_id id) {
    ensure_initialized();
    return valid(id) && enabled[id];
}
void ggml_lever_record_fire(ggml_lever_id id, uint64_t nodes_elided) {
    if (valid(id)) {
        counters[id].fired.fetch_add(1, std::memory_order_relaxed);
        counters[id].nodes.fetch_add(nodes_elided, std::memory_order_relaxed);
    }
}
void ggml_lever_registry_reset_for_test(const char * override_spec) {
    std::lock_guard<std::mutex> lock(init_mutex);
    ready.store(false, std::memory_order_relaxed);
    for (auto & counter : counters) {
        counter.fired.store(0, std::memory_order_relaxed);
        counter.nodes.store(0, std::memory_order_relaxed);
    }
    initialize(override_spec);
}
size_t ggml_lever_registry_count() {
    return GGML_LEVER_COUNT;
}
const char * ggml_lever_key(ggml_lever_id id) {
    return valid(id) ? info[id].key : nullptr;
}
int ggml_lever_registry_write_witness_json(const char * path_or_stderr) {
    ensure_initialized();
    if (!path_or_stderr || !*path_or_stderr) {
        return -1;
    }
    std::ostringstream out;
    out << "{\"schema\":\"epyc.ggml.lever_witness.v1\",\"levers\":[";
    for (int i = 0; i < GGML_LEVER_COUNT; ++i) {
        if (i) {
            out << ',';
        }
        out << "{\"id\":" << i << ",\"key\":" << quote(info[i].key)
            << ",\"substrate\":" << quote(info[i].substrate)
            << ",\"default_on\":" << (info[i].default_on ? "true" : "false")
            << ",\"enabled\":" << (enabled[i] ? "true" : "false")
            << ",\"fired_count\":" << counters[i].fired.load(std::memory_order_relaxed)
            << ",\"nodes_elided\":" << counters[i].nodes.load(std::memory_order_relaxed)
            << ",\"conflicts_detected\":[";
        bool first = true;
        for (int j = 0; j < GGML_LEVER_COUNT; ++j) {
            if (conflicts[i][j]) {
                if (!first) {
                    out << ',';
                }
                first = false;
                out << quote(info[j].key);
            }
        }
        out << "]}";
    }
    out << "]}\n";
    FILE * file = !std::strcmp(path_or_stderr, "stderr") ? stderr : std::fopen(path_or_stderr, "w");
    if (!file) {
        return -1;
    }
    const std::string json = out.str();
    bool ok = std::fwrite(json.data(), 1, json.size(), file) == json.size();
    if (file == stderr) {
        ok = std::fflush(file) == 0 && ok;
    } else {
        ok = std::fclose(file) == 0 && ok;
    }
    return ok ? 0 : -1;
}
