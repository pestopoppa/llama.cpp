#include "ggml-lever-registry.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static std::atomic<int> passed{0};
#define CHECK(expr) do { if (!(expr)) { throw std::runtime_error(#expr); } ++passed; } while (0)

static void env(const char * key, const char * value) {
#ifdef _WIN32
    CHECK(_putenv_s(key, value ? value : "") == 0);
#else
    CHECK((value ? setenv(key, value, 1) : unsetenv(key)) == 0);
#endif
}

struct metadata {
    ggml_lever_id id;
    const char * key;
    const char * legacy;
    bool default_on;
    const char * substrate;
};
static const metadata table[] = {
#define GGML_LEVER(ID, KEY, ENV, DEFAULT, SUBSTRATE, DEPENDS, CONFLICTS, DESC) {ID, KEY, ENV, DEFAULT != 0, SUBSTRATE},
#include "ggml-lever-registry.def"
#undef GGML_LEVER
};

// Strict reader for the witness schema: checks the entire document, including types.
class witness_reader {
    const std::string & text;
    size_t pos = 0;
public:
    explicit witness_reader(const std::string & value) : text(value) {}
    void literal(const std::string & value) {
        CHECK(text.compare(pos, value.size(), value) == 0);
        pos += value.size();
    }
    void string(const std::string & value) {
        literal("\"" + value + "\"");
    }
    uint64_t number() {
        CHECK(pos < text.size() && text[pos] >= '0' && text[pos] <= '9');
        uint64_t result = 0;
        do {
            result = result * 10 + static_cast<unsigned>(text[pos++] - '0');
        } while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9');
        return result;
    }
    void read(bool has_conflict, uint64_t fired, uint64_t nodes) {
        literal("{\"schema\":\"epyc.ggml.lever_witness.v1\",\"levers\":[");
        for (const metadata & item : table) {
            if (item.id) {
                literal(",");
            }
            literal("{\"id\":");
            CHECK(number() == static_cast<uint64_t>(item.id));
            literal(",\"key\":"); string(item.key);
            literal(",\"substrate\":"); string(item.substrate);
            literal(",\"default_on\":"); literal(item.default_on ? "true" : "false");
            literal(",\"enabled\":"); literal(ggml_lever_enabled(item.id) ? "true" : "false");
            literal(",\"fired_count\":");
            CHECK(number() == (item.id == GGML_LEVER_G1_PIGGYBACK_GEMV ? fired : 0));
            literal(",\"nodes_elided\":");
            CHECK(number() == (item.id == GGML_LEVER_G1_PIGGYBACK_GEMV ? nodes : 0));
            literal(",\"conflicts_detected\":[");
            if (has_conflict && item.id == GGML_LEVER_H1_MOE_OFFLOAD_SPLIT) {
                string("h2_zerocopy_handoff");
            } else if (has_conflict && item.id == GGML_LEVER_H2_ZEROCOPY_HANDOFF) {
                string("h1_moe_offload_split");
            }
            literal("]}");
        }
        literal("]}\n");
        CHECK(pos == text.size());
    }
};

static void check_json(const char * path, bool conflict, uint64_t fired, uint64_t nodes) {
    CHECK(ggml_lever_registry_write_witness_json(path) == 0);
    std::ifstream input(path);
    CHECK(input.good());
    const std::string json((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    witness_reader(json).read(conflict, fired, nodes);
}

int main(int argc, char ** argv) {
    try {
        for (const metadata & item : table) {
            if (*item.legacy) {
                env(item.legacy, nullptr);
            }
        }
        env("GGML_LEVER_OVERRIDE", nullptr);
        env("GGML_LEVER_WITNESS", nullptr);
        if (argc == 3 && std::string(argv[1]) == "--atexit") {
            env("GGML_LEVER_WITNESS", argv[2]);
            ggml_lever_record_fire(GGML_LEVER_G1_PIGGYBACK_GEMV, 7);
            ggml_lever_enabled(GGML_LEVER_G1_PIGGYBACK_GEMV);
            return 0;
        }
        const std::string path = argc == 2 ? argv[1] :
            "test-lever-registry-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json";
        CHECK(ggml_lever_registry_count() == 416);
        CHECK(sizeof(table) / sizeof(table[0]) == 416);
        {
            std::set<std::string> envs;
            for (const metadata & item : table) {
                CHECK(!*item.legacy || envs.insert(item.legacy).second); // one lever per legacy env
                const std::string sub(item.substrate);
                CHECK(sub == "MI210" || sub == "EPYC" || sub == "Hybrid"); // canonical substrates only
            }
        }
        const auto & pagemean = table[GGML_LEVER_ENV_GGML_KV_SEMANTIC_INT4_PAGEMEAN];
        CHECK(std::string(pagemean.key) == "env_ggml_kv_semantic_int4_pagemean");
        CHECK(std::string(pagemean.legacy) == "GGML_KV_SEMANTIC_INT4_PAGEMEAN");
        CHECK(!pagemean.default_on && std::string(pagemean.substrate) == "Hybrid");
        CHECK(std::string(table[GGML_LEVER_ENV_GGML_FLASHHEAD_GATHER].legacy) == "GGML_FLASHHEAD_GATHER" && !table[GGML_LEVER_ENV_GGML_FLASHHEAD_GATHER].default_on);
        // b50185a54 effective defaults (ZERO silent flips): unset legacy env == default_on.
        const struct { ggml_lever_id id; const char * key; const char * legacy; bool on; const char * substrate; } v13p1[] = {
            {GGML_LEVER_C4_NOHUGEPAGE_NUMA,         "c4_nohugepage_numa",         "GGML_NOHUGEPAGE",         true,  "EPYC"},
            {GGML_LEVER_G7_QSA_SPARSE_CACHE,        "g7_qsa_sparse_cache",        "GGML_CUDA_QSA_SPARSE",    true,  "MI210"},
            {GGML_LEVER_G8_EXL3_TRANSFORM_FOLD,     "g8_exl3_transform_fold",     "",                        true,  "MI210"},
            {GGML_LEVER_G9_DISPATCH_FALLBACK_GUARD, "g9_dispatch_fallback_guard", "",                        true,  "MI210"},
            {GGML_LEVER_G10_ROPE_FP64_PRECISION,    "g10_rope_fp64_precision",    "",                        false, "MI210"},
            {GGML_LEVER_G11_MOE_SINGLE_FLIGHT,      "g11_moe_single_flight",      "",                        true,  "MI210"},
            {GGML_LEVER_G12_Q4_MF_INT8_MFMA,        "g12_q4_mf_int8_mfma",        "GGML_HIP_Q4_MF",          true,  "MI210"},
            {GGML_LEVER_G13_PLE_HOST_MAPPED,        "g13_ple_host_mapped",        "LLAMA_PLE_PINNED",        false, "MI210"},
            {GGML_LEVER_H4_MULTIGPU_INTERNAL_AR,    "h4_multigpu_internal_ar",    "",                        true,  "Hybrid"},
            {GGML_LEVER_C5_FA_QUANT_TILED,          "c5_fa_quant_tiled",          "GGML_CPU_FA_QUANT_TILED", true,  "EPYC"},
            {GGML_LEVER_C5_QSA_ELIDE_ASYM,          "c5_qsa_elide_asym",          "",                        true,  "EPYC"},
        };
        for (const auto & v : v13p1) {
            const metadata & m = table[v.id];
            CHECK(m.id == v.id);
            CHECK(std::string(m.key) == v.key && std::string(ggml_lever_key(v.id)) == v.key);
            CHECK(std::string(m.legacy) == v.legacy);
            CHECK(m.default_on == v.on);
            CHECK(std::string(m.substrate) == v.substrate);
        }
        const struct { ggml_lever_id id; const char * key; const char * legacy; } hidraft[] = {
            {GGML_LEVER_ENV_LLAMA_HIDRAFT_ENABLE, "env_llama_hidraft_enable", "LLAMA_HIDRAFT_ENABLE"},
            {GGML_LEVER_ENV_LLAMA_HIDRAFT_BUDGET, "env_llama_hidraft_budget", "LLAMA_HIDRAFT_BUDGET"},
            {GGML_LEVER_ENV_LLAMA_HIDRAFT_RECENT, "env_llama_hidraft_recent", "LLAMA_HIDRAFT_RECENT"},
            {GGML_LEVER_ENV_LLAMA_HIDRAFT_PAGE, "env_llama_hidraft_page", "LLAMA_HIDRAFT_PAGE"},
        };
        for (const auto & v : hidraft) {
            const metadata & m = table[v.id];
            CHECK(m.id == v.id);
            CHECK(std::string(m.key) == v.key && std::string(ggml_lever_key(v.id)) == v.key);
            CHECK(std::string(m.legacy) == v.legacy);
            CHECK(!m.default_on && std::string(m.substrate) == "Hybrid");
        }
        // Stage 4a IDs stay stable; v13.1 families append.
        CHECK(GGML_LEVER_H3_SLOT_UBATCH_MERGE == 22 && GGML_LEVER_G8_EXL3_TRANSFORM_FOLD == 23 && GGML_LEVER_C5_QSA_ELIDE_ASYM == 31);
        std::set<std::string> keys;
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([] {
                for (const metadata & item : table) {
                    CHECK(ggml_lever_enabled(item.id) == item.default_on);
                }
            });
        }
        for (auto & thread : threads) {
            thread.join();
        }
        for (const metadata & item : table) {
            CHECK(keys.insert(ggml_lever_key(item.id)).second);
        }
        CHECK(!ggml_lever_enabled(GGML_LEVER_COUNT));
        CHECK(ggml_lever_key(GGML_LEVER_COUNT) == nullptr);
        ggml_lever_record_fire(GGML_LEVER_COUNT, 99);
        env("GGML_HIP_GDN_SUBLAYER", "0");
        ggml_lever_registry_reset_for_test("");
        CHECK(!ggml_lever_enabled(GGML_LEVER_G1_GDN_SUBLAYER));
        ggml_lever_registry_reset_for_test("enable=g1_gdn_sublayer");
        CHECK(ggml_lever_enabled(GGML_LEVER_G1_GDN_SUBLAYER));
        env("GGML_HIP_GDN_SUBLAYER", nullptr);
        env("GGML_NOHUGEPAGE", "0");
        ggml_lever_registry_reset_for_test("");
        CHECK(!ggml_lever_enabled(GGML_LEVER_C4_NOHUGEPAGE_NUMA));
        env("GGML_NOHUGEPAGE", "1");
        ggml_lever_registry_reset_for_test("");
        CHECK(ggml_lever_enabled(GGML_LEVER_C4_NOHUGEPAGE_NUMA));
        ggml_lever_registry_reset_for_test("disable=c4_nohugepage_numa");
        CHECK(!ggml_lever_enabled(GGML_LEVER_C4_NOHUGEPAGE_NUMA));
        env("GGML_NOHUGEPAGE", nullptr);
        ggml_lever_registry_reset_for_test("disable=g1_piggyback_gemv,enable=g1_piggyback_gemv");
        CHECK(ggml_lever_enabled(GGML_LEVER_G1_PIGGYBACK_GEMV));
        env("GGML_LEVER_OVERRIDE", "disable=g1_piggyback_gemv,g2_occ_tiles,enable=g7_kv_head_major,h3_slot_ubatch_merge");
        ggml_lever_registry_reset_for_test(nullptr);
        CHECK(!ggml_lever_enabled(GGML_LEVER_G1_PIGGYBACK_GEMV));
        CHECK(!ggml_lever_enabled(GGML_LEVER_G2_OCC_TILES));
        CHECK(ggml_lever_enabled(GGML_LEVER_G7_KV_HEAD_MAJOR));
        CHECK(ggml_lever_enabled(GGML_LEVER_H3_SLOT_UBATCH_MERGE));
        env("GGML_LEVER_OVERRIDE", nullptr);
        // Dependency disable propagates to dependents, and only to real dependents.
        ggml_lever_registry_reset_for_test(" enable = g5_inplace_gdn_cache, disable = g1_gdn_sublayer ");
        CHECK(!ggml_lever_enabled(GGML_LEVER_G5_INPLACE_GDN_CACHE));
        CHECK(ggml_lever_enabled(GGML_LEVER_G5_GRAPH_FAST_REUSE));
        ggml_lever_registry_reset_for_test("disable=g3_moe_early_act_stage");
        CHECK(ggml_lever_enabled(GGML_LEVER_G4_BATCHED_T28));
        // v13.1 QSA sparse is default ON and independent of the opt-in head major layout.
        ggml_lever_registry_reset_for_test("disable=g7_kv_head_major");
        CHECK(ggml_lever_enabled(GGML_LEVER_G7_QSA_SPARSE_CACHE));
        ggml_lever_registry_reset_for_test("disable=g7_qsa_sparse_cache");
        CHECK(!ggml_lever_enabled(GGML_LEVER_G7_QSA_SPARSE_CACHE));
        // v13.1 legacy aliases: "0" disables default-ON levers, "1" enables default-OFF ones; overrides win.
        const struct { const char * var; const char * value; ggml_lever_id id; bool expect; } aliases[] = {
            {"GGML_HIP_Q4_MF",          "0", GGML_LEVER_G12_Q4_MF_INT8_MFMA, false},
            {"GGML_CPU_FA_QUANT_TILED", "0", GGML_LEVER_C5_FA_QUANT_TILED,   false},
            {"LLAMA_PLE_PINNED",        "1", GGML_LEVER_G13_PLE_HOST_MAPPED, true},
            {"GGML_CUDA_QSA_SPARSE",    "0", GGML_LEVER_G7_QSA_SPARSE_CACHE, false},
        };
        for (const auto & a : aliases) {
            env(a.var, a.value);
            ggml_lever_registry_reset_for_test("");
            CHECK(ggml_lever_enabled(a.id) == a.expect);
            ggml_lever_registry_reset_for_test((std::string(a.expect ? "disable=" : "enable=") + ggml_lever_key(a.id)).c_str());
            CHECK(ggml_lever_enabled(a.id) == !a.expect);
            env(a.var, nullptr);
        }
        ggml_lever_registry_reset_for_test("enable=g10_rope_fp64_precision,disable=g8_exl3_transform_fold,g9_dispatch_fallback_guard,"
                                           "g11_moe_single_flight,h4_multigpu_internal_ar,c5_qsa_elide_asym");
        CHECK(ggml_lever_enabled(GGML_LEVER_G10_ROPE_FP64_PRECISION));
        CHECK(!ggml_lever_enabled(GGML_LEVER_G8_EXL3_TRANSFORM_FOLD) && !ggml_lever_enabled(GGML_LEVER_G9_DISPATCH_FALLBACK_GUARD));
        CHECK(!ggml_lever_enabled(GGML_LEVER_G11_MOE_SINGLE_FLIGHT) && !ggml_lever_enabled(GGML_LEVER_H4_MULTIGPU_INTERNAL_AR));
        CHECK(!ggml_lever_enabled(GGML_LEVER_C5_QSA_ELIDE_ASYM));
        // V14 sprawl-gate registrations: unset env == b50185a54 call-site default; boolean aliases flip,
        // "[value]" tunables never parse as booleans (numeric values neither flip nor warn).
        const struct { ggml_lever_id id; const char * legacy; bool on; const char * value; bool expect; } v14[] = {
            {GGML_LEVER_ENV_GGML_CPU_SOFTMAX_FUSED,     "GGML_CPU_SOFTMAX_FUSED",     true,  "0",  false},
            {GGML_LEVER_ENV_GGML_HIP_NO_ATOMICS,        "GGML_HIP_NO_ATOMICS",        true,  "0",  false},
            {GGML_LEVER_ENV_LLAMA_KV_AM_BETA,           "LLAMA_KV_AM_BETA",           false, "1",  true},
            {GGML_LEVER_ENV_GGML_IQK_FA_SINKS,          "GGML_IQK_FA_SINKS",          false, "1",  true},
            {GGML_LEVER_ENV_GGML_CPU_SGEMM_STATIC_JOBS, "GGML_CPU_SGEMM_STATIC_JOBS", true,  "0",  false},
            {GGML_LEVER_ENV_GGML_HIP_W33J_Q4K_MIN_T,    "GGML_HIP_W33J_Q4K_MIN_T",    false, "0",  false},
            {GGML_LEVER_ENV_GGML_HIP_Q4_MOE_W39,        "GGML_HIP_Q4_MOE_W39",        true,  "0",  true},
            {GGML_LEVER_ENV_LLAMA_CAFE3_ALPHA,          "LLAMA_CAFE3_ALPHA",          false, "1",  false},
            // V141-GGML-LEVER-REGISTRY-HYGIENE: reconciled defaults, [value] flags, 11 C27R6 HIP winners & post-7c367be77 wrappers
            {GGML_LEVER_ENV_GGML_CPU_FA_SPLIT_KV_FIXED_CHUNKS, "GGML_CPU_FA_SPLIT_KV_FIXED_CHUNKS", true,  "192",   true},
            {GGML_LEVER_ENV_GGML_CPU_GDN_CONV_2SRC,            "GGML_CPU_GDN_CONV_2SRC",            false, "1",     true},
            {GGML_LEVER_ENV_GGML_IQK_Q8_TINYBLAS_MAX_N,        "GGML_IQK_Q8_TINYBLAS_MAX_N",        true,  "0",     true},
            {GGML_LEVER_ENV_LLAMA_DFLASH_COMPACT_VOCAB,        "LLAMA_DFLASH_COMPACT_VOCAB",        false, "32768", false},
            {GGML_LEVER_ENV_GGML_HIP_Q8_M1_OPT,                "GGML_HIP_Q8_M1_OPT",                true,  "0",     false},
            {GGML_LEVER_ENV_GGML_HIP_Q8_MF,                    "GGML_HIP_Q8_MF",                    true,  "6",     true},
            {GGML_LEVER_ENV_GGML_HIP_Q8_M1_BEFORE_MF,          "GGML_HIP_Q8_M1_BEFORE_MF",          true,  "0",     false},
            {GGML_LEVER_ENV_GGML_HIP_Q8_MF_INPLACE,            "GGML_HIP_Q8_MF_INPLACE",            true,  "2",     true},
            {GGML_LEVER_ENV_GGML_HIP_Q8_MF_DET,                "GGML_HIP_Q8_MF_DET",                true,  "0",     false},
            {GGML_LEVER_ENV_GGML_HIP_Q8_SKINNY_DET,            "GGML_HIP_Q8_SKINNY_DET",            true,  "0",     false},
            {GGML_LEVER_ENV_GGML_HIP_Q8IP_NOPACK_GETROWS,      "GGML_HIP_Q8IP_NOPACK_GETROWS",      true,  "0",     false},
            {GGML_LEVER_ENV_GGML_HIP_LOWQUANT_RPB4,            "GGML_HIP_LOWQUANT_RPB4",            true,  "0",     false},
            {GGML_LEVER_ENV_GGML_HIP_MMVF_TINY_K,              "GGML_HIP_MMVF_TINY_K",              true,  "0",     false},
            {GGML_LEVER_ENV_GGML_HIP_TOPK_CAND,                "GGML_HIP_TOPK_CAND",                true,  "0",     false},
            {GGML_LEVER_ENV_GGML_HIP_VATTN_RF,                 "GGML_HIP_VATTN_RF",                 true,  "7",     true},
            {GGML_LEVER_ENV_GGML_CUDA_AK_TF2_G6,               "GGML_CUDA_AK_TF2_G6",               true,  "0",     false},
            {GGML_LEVER_ENV_GGML_HIP_Q4_MOE_W40,               "GGML_HIP_Q4_MOE_W40",               true,  "3",     true},
            {GGML_LEVER_ENV_GGML_HIP_Q38FN_W41,                "GGML_HIP_Q38FN_W41",                true,  "2",     true},
            {GGML_LEVER_ENV_GGML_HIP_QSA_W32X_SPLIT_ROUND,     "GGML_HIP_QSA_W32X_SPLIT_ROUND",     false, "1",     true},
            {GGML_LEVER_ENV_GGML_HIP_QSA_W32X_SPLIT_SIG,       "GGML_HIP_QSA_W32X_SPLIT_SIG",       true,  "0",     false},
            {GGML_LEVER_ENV_GGML_HIP_EXL3_REG_FWHT,     "GGML_HIP_EXL3_REG_FWHT",     true,  "0",  false},
            {GGML_LEVER_ENV_LLAMA_MOE_TOPR_PROBE, "LLAMA_MOE_TOPR_PROBE", false, "1", true},
            {GGML_LEVER_ENV_LLAMA_MOE_TOPR_R, "LLAMA_MOE_TOPR_R", false, "1", false},
            {GGML_LEVER_ENV_LLAMA_MOE_TOPR_THRESH, "LLAMA_MOE_TOPR_THRESH", false, "0.25", false},
            {GGML_LEVER_ENV_LLAMA_MOE_TOPR_HIGH, "LLAMA_MOE_TOPR_HIGH", false, "q4_k", false},
            {GGML_LEVER_ENV_LLAMA_MOE_TOPR_LOW, "LLAMA_MOE_TOPR_LOW", false, "q8_0", false},
        };
        // Dependency propagation: disabling GGML_HIP_Q8_M1_OPT also disables GGML_HIP_Q8_M1_BEFORE_MF.
        env("GGML_HIP_Q8_M1_OPT", "0");
        ggml_lever_registry_reset_for_test("");
        CHECK(!ggml_lever_enabled(GGML_LEVER_ENV_GGML_HIP_Q8_M1_OPT));
        CHECK(!ggml_lever_enabled(GGML_LEVER_ENV_GGML_HIP_Q8_M1_BEFORE_MF));
        env("GGML_HIP_Q8_M1_OPT", nullptr);
        for (const auto & v : v14) {
            CHECK(v.id >= 32 && std::string(table[v.id].legacy) == v.legacy && table[v.id].default_on == v.on);
            CHECK(std::string(ggml_lever_key(v.id)) == std::string("env_") + [](std::string k) {
                for (char & c : k) { c = (char) std::tolower((unsigned char) c); } return k; }(v.legacy));
            ggml_lever_registry_reset_for_test("");
            CHECK(ggml_lever_enabled(v.id) == v.on);
            env(v.legacy, v.value);
            ggml_lever_registry_reset_for_test("");
            CHECK(ggml_lever_enabled(v.id) == v.expect);
            env(v.legacy, nullptr);
        }
        // Subpath legacy variables must not kill an umbrella family; the override does.
        const struct { const char * var; ggml_lever_id id; } umbrella[] = {
            {"GGML_HIP_NORM_ROPE_FUSE",      GGML_LEVER_G1_NORM_ROPE_SETROWS},
            {"GGML_HIP_MOE_T28_W19C",        GGML_LEVER_G4_BATCHED_T28},
            {"GGML_IQK_Q8_0_ZMM",            GGML_LEVER_C1_AVX512_ZMM_REPACK},
            {"GGML_CPU_FUSED_UPGATE_SWIGLU", GGML_LEVER_C3_MOE_UPGATE_FUSE},
            {"GGML_CPU_GDN_GATE_FUSE",       GGML_LEVER_C3_HC_GDN_FUSE},
        };
        for (const auto & u : umbrella) {
            env(u.var, "0");
            ggml_lever_registry_reset_for_test("");
            CHECK(ggml_lever_enabled(u.id));
            ggml_lever_registry_reset_for_test((std::string("disable=") + ggml_lever_key(u.id)).c_str());
            CHECK(!ggml_lever_enabled(u.id));
            env(u.var, nullptr);
        }
        ggml_lever_registry_reset_for_test("enable=unknown_key,bogus=g7_kv_head_major,h3_slot_ubatch_merge,disable=,enable=h1_moe_offload_split,h2_zerocopy_handoff");
        CHECK(!ggml_lever_enabled(GGML_LEVER_G7_KV_HEAD_MAJOR));
        CHECK(!ggml_lever_enabled(GGML_LEVER_H3_SLOT_UBATCH_MERGE));
        check_json(path.c_str(), true, 0, 0);
        ggml_lever_registry_reset_for_test("enable=h1_moe_offload_split,disable=h2_zerocopy_handoff");
        check_json(path.c_str(), false, 0, 0);
        threads.clear();
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([] {
                for (int n = 0; n < 10000; ++n) {
                    ggml_lever_record_fire(GGML_LEVER_G1_PIGGYBACK_GEMV, 3);
                }
            });
        }
        for (auto & thread : threads) {
            thread.join();
        }
        check_json(path.c_str(), false, 80000, 240000);
        CHECK(ggml_lever_registry_write_witness_json(nullptr) == -1);
        CHECK(ggml_lever_registry_write_witness_json("") == -1);
        CHECK(ggml_lever_registry_write_witness_json((path + "/missing").c_str()) == -1);
        CHECK(ggml_lever_registry_write_witness_json("stderr") == 0);
        if (argc != 2) {
            CHECK(std::remove(path.c_str()) == 0);
        }
        ggml_lever_registry_reset_for_test("");
        if (argc != 2) {
            check_json(path.c_str(), false, 0, 0);
            CHECK(std::remove(path.c_str()) == 0);
        }
        std::printf("test-lever-registry: PASS (%d checks)\n", passed.load());
    } catch (const std::exception & error) {
        std::fprintf(stderr, "test-lever-registry: FAIL: %s\n", error.what());
        return 1;
    }
    return 0;
}
