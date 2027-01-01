#include "server-task.h"

#include "build-info.h"
#include "server-chat.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "stopharm-probe.h"
#include "server-common.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using json = nlohmann::ordered_json;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((used))
#endif
static const char k_spec_pit_build_marker[] =
    "server: SPEC-PIT.1 default-off float64 pit_probs (pit_less/pit_tie) + partial-UTF8 token prob recording";

//
// task_params
//

void task_params::parse_stopharm(const json & data) {
    if (data.contains("stopharm_mode")) {
        const auto & mode = data.at("stopharm_mode");
        common_stopharm_mode parsed;
        if (!mode.is_string() || !common_stopharm_mode_parse(mode.get<std::string>(), parsed)) {
            throw std::invalid_argument("stopharm_mode must be off, shadow or enforce");
        }
        stopharm_mode = mode.get<std::string>();
    }
    if (data.contains("stopharm_alpha")) {
        const auto & alpha = data.at("stopharm_alpha");
        if (!alpha.is_string() && !alpha.is_number()) {
            throw std::invalid_argument("stopharm_alpha must be a string or number");
        }
        stopharm_alpha = alpha.is_string() ? alpha.get<std::string>() : alpha.dump();
    }
    if (data.contains("stopharm_tau")) {
        const auto & tau = data.at("stopharm_tau");
        if (!tau.is_number()) {
            throw std::invalid_argument("stopharm_tau must be a number");
        }
        stopharm_tau = tau.get<float>();
    }
}

json task_params::format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const {
    json data = json::array();
    for (const auto & lb : logit_bias) {
        data.push_back(json{
            {"bias", lb.bias},
            {"token", lb.token},
        });
    }
    return data;
}

void task_params::add_phase_sampling(json & data) const {
    if (!sampling.has_phase_temperature()) {
        return;
    }
    data["thinking_temperature"]  = sampling.thinking_temperature;
    data["answer_temperature"]    = sampling.answer_temperature;
    data["think_open_token_ids"]  = sampling.think_open_token_ids;
    data["think_close_token_ids"] = sampling.think_close_token_ids;
    data["prompt_in_think"]       = sampling.prompt_in_think < 0 ? json(nullptr) : json(sampling.prompt_in_think == 1);
}

json task_params::to_json(bool only_metrics) const {
    std::vector<std::string> samplers;
    samplers.reserve(sampling.samplers.size());
    for (const auto & sampler : sampling.samplers) {
        samplers.emplace_back(common_sampler_type_to_str(sampler));
    }

    json lora = json::array();
    for (auto & it : this->lora) {
        lora.push_back({{"id", it.first}, {"scale", it.second}});
    }

    if (only_metrics) {
        json res = {
            {"seed",                      sampling.seed},
            {"temperature",               sampling.temp},
            {"dynatemp_range",            sampling.dynatemp_range},
            {"dynatemp_exponent",         sampling.dynatemp_exponent},
            {"top_k",                     sampling.top_k},
            {"top_p",                     sampling.top_p},
            {"min_p",                     sampling.min_p},
            {"top_n_sigma",               sampling.top_n_sigma},
            {"xtc_probability",           sampling.xtc_probability},
            {"xtc_threshold",             sampling.xtc_threshold},
            {"typical_p",                 sampling.typ_p},
            {"repeat_last_n",             sampling.penalty_last_n},
            {"repeat_penalty",            sampling.penalty_repeat},
            {"presence_penalty",          sampling.penalty_present},
            {"frequency_penalty",         sampling.penalty_freq},
            {"dry_multiplier",            sampling.dry_multiplier},
            {"dry_base",                  sampling.dry_base},
            {"dry_allowed_length",        sampling.dry_allowed_length},
            {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
            {"mirostat",                  sampling.mirostat},
            {"mirostat_tau",              sampling.mirostat_tau},
            {"mirostat_eta",              sampling.mirostat_eta},
            {"max_tokens",                n_predict},
            {"n_predict",                 n_predict}, // TODO: deduplicate?
            {"n_keep",                    n_keep},
            {"n_discard",                 n_discard},
            {"kv_streaming_sink",         kv_streaming_sink},
            {"kv_streaming_window",       kv_streaming_window},
            {"ignore_eos",                sampling.ignore_eos},
            {"stream",                    stream},
            {"n_probs",                   sampling.n_probs},
            {"min_keep",                  sampling.min_keep},
            {"chat_format",               common_chat_format_name(chat_parser_params.format)},
            {"reasoning_format",          common_reasoning_format_name(chat_parser_params.reasoning_format)},
            {"reasoning_in_content",      chat_parser_params.reasoning_in_content},
            {"generation_prompt",         chat_parser_params.generation_prompt},
            {"samplers",                  samplers},
            {"speculative.types",         common_speculative_type_name_str(speculative.types)},
            {"speculative.n_max",         speculative.draft.n_max},
            {"timings_per_token",         timings_per_token},
            {"post_sampling_probs",       post_sampling_probs},
            {"pit_probs",                 pit_probs},
            {"backend_sampling",          sampling.backend_sampling},
            {"rng_poskey",                sampling.rng_poskey},
            {"lora",                      lora},
        };
        add_phase_sampling(res);
        return res;
    }

    auto grammar_triggers = json::array();
    for (const auto & trigger : sampling.grammar_triggers) {
        server_grammar_trigger ct(trigger);
        grammar_triggers.push_back(ct.to_json());
    }

    json res = {
        {"seed",                      sampling.seed},
        {"temperature",               sampling.temp},
        {"dynatemp_range",            sampling.dynatemp_range},
        {"dynatemp_exponent",         sampling.dynatemp_exponent},
        {"top_k",                     sampling.top_k},
        {"top_p",                     sampling.top_p},
        {"min_p",                     sampling.min_p},
        {"top_n_sigma",               sampling.top_n_sigma},
        {"xtc_probability",           sampling.xtc_probability},
        {"xtc_threshold",             sampling.xtc_threshold},
        {"typical_p",                 sampling.typ_p},
        {"repeat_last_n",             sampling.penalty_last_n},
        {"repeat_penalty",            sampling.penalty_repeat},
        {"presence_penalty",          sampling.penalty_present},
        {"frequency_penalty",         sampling.penalty_freq},
        {"dry_multiplier",            sampling.dry_multiplier},
        {"dry_base",                  sampling.dry_base},
        {"dry_allowed_length",        sampling.dry_allowed_length},
        {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
        {"dry_sequence_breakers",     sampling.dry_sequence_breakers},
        {"mirostat",                  sampling.mirostat},
        {"mirostat_tau",              sampling.mirostat_tau},
        {"mirostat_eta",              sampling.mirostat_eta},
        {"stop",                      antiprompt},
        {"max_tokens",                n_predict},
        {"n_predict",                 n_predict}, // TODO: deduplicate?
        {"n_keep",                    n_keep},
        {"n_discard",                 n_discard},
        {"kv_streaming_sink",         kv_streaming_sink},
        {"kv_streaming_window",       kv_streaming_window},
        {"ignore_eos",                sampling.ignore_eos},
        {"stream",                    stream},
        {"logit_bias",                format_logit_bias(sampling.logit_bias)},
        {"n_probs",                   sampling.n_probs},
        {"min_keep",                  sampling.min_keep},
        {"grammar",                   common_grammar_value(sampling.grammar)},
        {"grammar_lazy",              sampling.grammar_lazy},
        {"grammar_triggers",          grammar_triggers},
        {"preserved_tokens",          sampling.preserved_tokens},
        {"chat_format",               common_chat_format_name(chat_parser_params.format)},
        {"reasoning_format",          common_reasoning_format_name(chat_parser_params.reasoning_format)},
        {"reasoning_in_content",      chat_parser_params.reasoning_in_content},
        {"generation_prompt",         chat_parser_params.generation_prompt},
        {"samplers",                  samplers},
        {"speculative.types",         common_speculative_type_name_str(speculative.types)},
        {"speculative.n_max",         speculative.draft.n_max},
        {"timings_per_token",         timings_per_token},
        {"post_sampling_probs",       post_sampling_probs},
        {"pit_probs",                 pit_probs},
        {"backend_sampling",          sampling.backend_sampling},
        {"rng_poskey",                sampling.rng_poskey},
        {"lora",                      lora},
    };
    add_phase_sampling(res);
    return res;
}

//
// task_result_state
//
task_result_state::task_result_state(const common_chat_parser_params & chat_parser_params)
    : chat_parser_params(chat_parser_params)
    , oai_resp_id("resp_" + random_string())
    , oai_resp_reasoning_id("rs_" + random_string())
    , oai_resp_message_id("msg_" + random_string()) {
    if (chat_parser_params.is_continuation && !chat_parser_params.echo) {
        // initialize chat_msg to avoid emitting a delta containing the assistant prefill
        chat_msg = common_chat_parse("", true, chat_parser_params);
        chat_msg_visible = chat_msg;
        chat_msg_visible.tool_calls.clear();
    }
}

common_chat_msg task_result_state::update_chat_msg(
        const std::string & text_added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls) {
    // OPT-245: O(delta) fast path for the pure-content parser (no PEG parser definition => content(rest), no generation
    // prompt): the parse result is exactly {role=assistant, content=generated_text}, so appending the delta and emitting
    // it as the content diff is identical to the full re-parse + compute_diffs. Final (non-partial) parse always runs.
    if (is_partial && !text_added.empty() && server_fast_stream_scan_enabled() &&
            chat_parser_params.parser.empty() && chat_parser_params.generation_prompt.empty() &&
            chat_msg.tool_calls.empty() && chat_msg.reasoning_content.empty() &&
            chat_msg_visible.tool_calls.empty() && chat_msg_visible.reasoning_content.empty() &&
            chat_msg.content.size() == generated_text.size() && chat_msg_visible.content.size() == generated_text.size() &&
            (generated_text.empty() || chat_msg.role == "assistant")) {
        generated_text += text_added;
        chat_msg.role = "assistant";
        chat_msg.content += text_added;
        chat_msg_visible.role = "assistant";
        chat_msg_visible.content += text_added;
        if (!filter_tool_calls) {
            diffs.clear();  // mirror `diffs = std::move(all_diffs)` of the slow path
        }
        common_chat_msg_diff d;
        d.content_delta = text_added;
        diffs.push_back(std::move(d));
        return chat_msg;
    }
    generated_text += text_added;
    auto msg_prv_copy = chat_msg_visible;
    //SRV_DBG("Parsing chat message: %s\n", generated_text.c_str());
    auto new_msg = common_chat_parse(
        generated_text,
        is_partial,
        chat_parser_params);
    if (!new_msg.empty()) {
        new_msg.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
        chat_msg = new_msg;
        // PFXC-TOOLPARSE: buffer tool calls until the final parse (which validates them) succeeds
        common_chat_msg visible = chat_msg;
        if (is_partial) {
            visible.tool_calls.clear();
        }
        auto all_diffs = common_chat_msg_diff::compute_diffs(msg_prv_copy, visible);
        chat_msg_visible = visible;

        if (!filter_tool_calls) {
            diffs = std::move(all_diffs);
        } else {
            for (auto & d : all_diffs) {
                // If this is a new type of delta, flush all currently pending tool call names
                for (size_t i = 0; i < chat_msg_visible.tool_calls.size(); ++i) {
                    if (sent_tool_call_names.count(i) || chat_msg_visible.tool_calls[i].name.empty()) {
                        continue;
                    }
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg_visible.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg_visible.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }

                if (d.tool_call_index == std::string::npos) {
                    diffs.push_back(std::move(d));
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tool_call_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id   = "";
                            diffs.push_back(std::move(d));
                        }
                    } else {
                        // Not sent yet.
                        if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                            d.tool_call_delta.name = chat_msg_visible.tool_calls[i].name;
                            d.tool_call_delta.id   = chat_msg_visible.tool_calls[i].id;
                            diffs.push_back(std::move(d));
                            sent_tool_call_names.insert(i);
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg_visible.tool_calls.size(); ++i) {
                    if (!sent_tool_call_names.count(i) && !chat_msg_visible.tool_calls[i].name.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg_visible.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg_visible.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }
            }
        }
    }
    return chat_msg;
}

//

// result_timings
//

json result_timings::to_json() const {
    json base = {
        {"cache_n",                cache_n},

        {"prompt_n",               prompt_n},
        {"prompt_ms",              prompt_ms},
        {"prompt_per_token_ms",    prompt_per_token_ms},
        {"prompt_per_second",      prompt_per_second},

        {"predicted_n",            predicted_n},
        {"predicted_ms",           predicted_ms},
        {"predicted_per_token_ms", predicted_per_token_ms},
        {"predicted_per_second",   predicted_per_second},
    };

    if (draft_n > 0) {
        base["draft_n"] = draft_n;
        base["draft_n_accepted"] = draft_n_accepted;
        base["draft_rounds"]     = draft_rounds;
        base["draft_nodes"]      = draft_nodes;
        base["tree_rrs_rounds"]  = tree_rrs_rounds;
        base["tree_rrs_noq"]     = tree_rrs_noq;
        base["tree_rrs_alt"]     = tree_rrs_alt;
    }

    if (!kv_reorder.is_null()) {
        base["kv_reorder"] = kv_reorder;
    }

    if (!kv_chunks.is_null()) {
        base["kv_chunks"] = kv_chunks;
    }

    if (phase_enabled) {
        base["phase_sampler"] = {
            {"in_think",    phase_in_think},
            {"transitions", phase_transitions},
            {"temperature", phase_temperature},
        };
    }

    if (fork_enabled) {
        base["n_fork_tokens"] = n_fork_tokens;
        base["fork_src_slot"] = fork_src_slot;
        base["fork_src_kind"] = fork_src_kind;
        base["id_slot"]       = id_slot;
        base["id_task"]       = id_task;
    }

    return base;
}

//
// result_prompt_progress
//
json result_prompt_progress::to_json() const {
    return json {
        {"total",     total},
        {"cache",     cache},
        {"processed", processed},
        {"time_ms",   time_ms},
    };
}

static inline std::string stop_type_to_str(stop_type type) {
    switch (type) {
        case STOP_TYPE_EOS:   return "eos";
        case STOP_TYPE_WORD:  return "word";
        case STOP_TYPE_LIMIT: return "limit";
        default:              return "none";
    }
}

//
// completion_token_output
//

json completion_token_output::to_json(bool post_sampling_probs) const {
    json probs_for_token = json::array();
    for (const auto & p : probs) {
        std::string txt(p.txt);
        txt.resize(validate_utf8(txt));
        probs_for_token.push_back(json {
            {"id",      p.tok},
            {"token",   txt},
            {"bytes",   str_to_bytes(p.txt)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
        });
    }
    return probs_for_token;
}

json completion_token_output::probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs) {
    json out = json::array();
    for (const auto & p : probs) {
        std::string txt(p.text_to_send);
        txt.resize(validate_utf8(txt));
        out.push_back(json {
            {"id",           p.tok},
            {"token",        txt},
            {"bytes",        str_to_bytes(p.text_to_send)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
            {
                post_sampling_probs ? "top_probs" : "top_logprobs",
                p.to_json(post_sampling_probs)
            },
        });
        if (p.pit_less >= 0.0) {
            out.back()["pit_less"] = p.pit_less;
            out.back()["pit_tie"]  = p.pit_tie;
        }
        if (p.has_pit) {
            out.back()["pit_prob"]          = p.pit_prob;
            out.back()["sum_smaller_probs"] = p.sum_smaller_probs;
        }
    }
    return out;
}

float completion_token_output::logarithm(float x) {
    // nlohmann::json converts -inf to null, so we need to prevent that
    return x == 0.0f ? std::numeric_limits<float>::lowest() : std::log(x);
}

std::vector<unsigned char> completion_token_output::str_to_bytes(const std::string & str) {
    std::vector<unsigned char> bytes;
    for (unsigned char c : str) {
        bytes.push_back(c);
    }
    return bytes;
}

//
// server_task_result_cmpl_final
//
json server_task_result_cmpl_final::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return stream ? to_json_oaicompat_chat_stream() : to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return stream ? to_json_oaicompat_resp_stream() : to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return stream ? to_json_anthropic_stream() : to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_final::to_json_non_oaicompat() {
    json res = json {
        {"index",               index},
        {"content",             content},
        {"tokens",              tokens},
        {"id_slot",             id_slot},
        {"stop",                true},
        {"model",               oaicompat_model},
        {"tokens_predicted",    n_decoded},
        {"tokens_evaluated",    n_prompt_tokens},
        {"generation_settings", generation_params.to_json()},
        {"prompt",              prompt},
        {"has_new_line",        has_new_line},
        {"truncated",           truncated},
        {"stop_type",           stop_type_to_str(stop)},
        {"stopping_word",       stopping_word},
        {"tokens_cached",       n_tokens_cached},
        {"timings",             timings.to_json()},
    };
    if (!stream && !probs_output.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs);
    }
    return response_fields.empty() ? res : json_get_nested_values(response_fields, res);
}

json server_task_result_cmpl_final::usage_json_oaicompat() {
    return json {
        {"completion_tokens", n_decoded},
        {"prompt_tokens",     n_prompt_tokens},
        {"total_tokens",      n_decoded + n_prompt_tokens},
        {"prompt_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
    };
}

json server_task_result_cmpl_final::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (!stream && probs_output.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }
    json finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = "stop";
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", finish_reason},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (timings.prompt_n >= 0) {
        res.push_back({"timings", timings.to_json()});
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat() {
    std::string finish_reason = "length";
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content;
    }
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json choice {
        {"finish_reason", finish_reason},
        {"index", index},
        {"message", msg.to_json_oaicompat()},
    };

    if (!stream && probs_output.size() > 0) {
        choice["logprobs"] = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }

    std::time_t t = std::time(0);

    json res = json {
        {"choices",            json::array({choice})},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (timings.prompt_n >= 0) {
        res.push_back({"timings", timings.to_json()});
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat_stream() {
    std::time_t t = std::time(0);
    std::string finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = oaicompat_msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json deltas = json::array();
    for (const auto & diff : oaicompat_msg_diffs) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", server_chat_msg_diff_to_json_oaicompat(diff)},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    }

    deltas.push_back({
        {"choices", json::array({
            json {
                {"finish_reason", finish_reason},
                {"index", index},
                {"delta", json::object()},
            },
        })},
        {"created",            t},
        {"id",                 oaicompat_cmpl_id},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion.chunk"},
    });

    if (include_usage) {
        // OpenAI API spec for chat.completion.chunks specifies an empty `choices` array for the last chunk when including usage
        // https://platform.openai.com/docs/api-reference/chat_streaming/streaming#chat_streaming/streaming-choices
        deltas.push_back({
            {"choices", json::array()},
            {"created",            t},
            {"id",                 oaicompat_cmpl_id},
            {"model",              oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object",             "chat.completion.chunk"},
            {"usage",              usage_json_oaicompat()},
        });
    }

    if (timings.prompt_n >= 0) {
        deltas.back().push_back({"timings", timings.to_json()});
    }

    // extra fields for debugging purposes
    if (verbose && !deltas.empty()) {
        deltas.front()["__verbose"] = to_json_non_oaicompat();
    }

    return deltas;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp() {
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content;
    }

    std::vector<json> output;

    if (msg.reasoning_content != "") {
        output.push_back(json {
            {"id",      "rs_" + random_string()},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            "completed"},
        });
    }

    if (msg.content != "") {
        output.push_back(json {
            {"content", json::array({ json {
                {"type",        "output_text"},
                {"annotations", json::array()},
                {"logprobs",    json::array()},
                {"text",        msg.content},
            }})},
            {"id",     "msg_" + random_string()},
            {"role",   msg.role},
            {"status", "completed"},
            {"type",   "message"},
        });
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        output.push_back(json {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name},
        });
    }

    std::time_t t = std::time(0);
    json res = {
        {"completed_at", t},
        {"created_at",   t},
        {"id",           oai_resp_id},
        {"model",        oaicompat_model},
        {"object",       "response"},
        {"output",       output},
        {"status",       "completed"},
        {"usage",        json {
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };

    // [P2] the non-streamed Responses body had no timings; added only when the fork telemetry is on, so the
    // default response stays byte-identical
    if (timings.fork_enabled && timings.prompt_n >= 0) {
        res.push_back({"timings", timings.to_json()});
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp_stream() {
    std::vector<json> server_sent_events;
    std::vector<json> output;

    if (oaicompat_msg.reasoning_content != "") {
        const json output_item = json {
            {"id",      oai_resp_reasoning_id},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", oaicompat_msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    if (oaicompat_msg.content != "") {
        server_sent_events.push_back(json {
            {"event", "response.output_text.done"},
            {"data", json {
                {"type",    "response.output_text.done"},
                {"item_id", oai_resp_message_id},
                {"text",    oaicompat_msg.content}
            }}
        });

        const json content_part = {
            {"type",        "output_text"},
            {"annotations", json::array()},
            {"logprobs",    json::array()},
            {"text",        oaicompat_msg.content}
        };

        server_sent_events.push_back(json {
            {"event", "response.content_part.done"},
            {"data", json {
                {"type",    "response.content_part.done"},
                {"item_id", oai_resp_message_id},
                {"part",    content_part}
            }}
        });
        const json output_item = {
            {"type",    "message"},
            {"status",  "completed"},
            {"id",      oai_resp_message_id},
            {"content", json::array({content_part})},
            {"role",    "assistant"}
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        const json output_item = {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name}
        };
        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    std::time_t t = std::time(0);
    server_sent_events.push_back(json {
        {"event", "response.completed"},
        {"data", json {
            {"type", "response.completed"},
            {"response", json {
                {"id",         oai_resp_id},
                {"object",     "response"},
                {"created_at", t},
                {"status",     "completed"},
                {"model",      oaicompat_model},
                {"output",     output},
                {"usage",      json {
                    {"input_tokens",  n_prompt_tokens},
                    {"output_tokens", n_decoded},
                    {"total_tokens",  n_decoded + n_prompt_tokens},
                    {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
                }}
            }},
        }}
    });

    if (timings.prompt_n >= 0) {
        server_sent_events.back().at("data").push_back({"timings", timings.to_json()});
    }

    return server_sent_events;
}

json server_task_result_cmpl_final::to_json_oaicompat_asr() {
    json event = json {
        {"type",  "transcript.text.done"},
        {"text",  oaicompat_msg.content},
        {"usage", json {
            {"type",         "tokens"},
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };
    return event;
}

json server_task_result_cmpl_final::to_json_anthropic() {
    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    json content_blocks = json::array();

    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content;
    }

    // thinking block comes first (Anthropic extended thinking format)
    if (!msg.reasoning_content.empty()) {
        content_blocks.push_back({
            {"type", "thinking"},
            {"thinking", msg.reasoning_content},
            {"signature", ""}  // empty signature for local models (no cryptographic verification)
        });
    }

    if (!msg.content.empty()) {
        content_blocks.push_back({
            {"type", "text"},
            {"text", msg.content}
        });
    }

    for (const auto & tool_call : msg.tool_calls) {
        json tool_use_block = {
            {"type", "tool_use"},
            {"id", tool_call.id},
            {"name", tool_call.name}
        };

        try {
            tool_use_block["input"] = json::parse(tool_call.arguments);
        } catch (const std::exception &) {
            tool_use_block["input"] = json::object();
        }

        content_blocks.push_back(tool_use_block);
    }

    json res = {
        {"id", oaicompat_cmpl_id},
        {"type", "message"},
        {"role", "assistant"},
        {"content", content_blocks},
        {"model", oaicompat_model},
        {"stop_reason", stop_reason},
        {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)},
        {"usage", {
            {"cache_read_input_tokens", n_prompt_tokens_cache},
            {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
            {"output_tokens", n_decoded}
        }}
    };

    return res;
}

json server_task_result_cmpl_final::to_json_anthropic_stream() {
    json events = json::array();

    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    bool has_thinking = !oaicompat_msg.reasoning_content.empty();
    bool has_text     = !oaicompat_msg.content.empty();
    size_t num_tool_calls = oaicompat_msg.tool_calls.size();

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    size_t text_block_index     = has_thinking ? 1 : 0;

    bool thinking_block_started = false;
    bool text_block_started     = false;
    std::unordered_set<size_t> tool_calls_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + diff.tool_call_index;

            if (tool_calls_started.find(diff.tool_call_index) == tool_calls_started.end()) {
                const auto & full_tool_call = oaicompat_msg.tool_calls[diff.tool_call_index];

                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", full_tool_call.id},
                            {"name", full_tool_call.name}
                        }}
                    }}
                });
                tool_calls_started.insert(diff.tool_call_index);
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    // close content blocks in order
    if (has_thinking) {
        // Anthropic API requires a signature_delta before closing thinking blocks
        // We use an empty signature since we can't generate a cryptographic signature for local models
        events.push_back({
            {"event", "content_block_delta"},
            {"data", {
                {"type", "content_block_delta"},
                {"index", thinking_block_index},
                {"delta", {
                    {"type", "signature_delta"},
                    {"signature", ""}
                }}
            }}
        });
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", thinking_block_index}
            }}
        });
    }

    if (has_text) {
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", text_block_index}
            }}
        });
    }

    for (size_t i = 0; i < num_tool_calls; i++) {
        size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + i;
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", content_block_index}
            }}
        });
    }

    events.push_back({
        {"event", "message_delta"},
        {"data", {
            {"type", "message_delta"},
            {"delta", {
                {"stop_reason", stop_reason},
                {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)}
            }},
            {"usage", {
                {"output_tokens", n_decoded}
            }}
        }}
    });

    events.push_back({
        {"event", "message_stop"},
        {"data", {
            {"type", "message_stop"}
        }}
    });

    return events;
}

//
// server_task_result_cmpl_partial
//
void server_task_result_cmpl_partial::update(task_result_state & state) {
    is_updated = true;
    if (is_begin) {
        return; // begin marker only flushes headers, skip parsing
    }
    state.update_chat_msg(content, true, oaicompat_msg_diffs);

    // Copy current state for use in to_json_*() (reflects state BEFORE this chunk)
    thinking_block_started = state.thinking_block_started;
    text_block_started     = state.text_block_started;

    oai_resp_created       = state.oai_resp_created;
    oai_resp_id            = state.oai_resp_id;
    oai_resp_reasoning_id  = state.oai_resp_reasoning_id;
    oai_resp_message_id    = state.oai_resp_message_id;
    oai_resp_fc_id         = state.oai_resp_fc_id;

    // track if the accumulated message has any reasoning content
    anthropic_has_reasoning = !state.chat_msg.reasoning_content.empty();

    if (res_type == TASK_RESPONSE_TYPE_OAI_RESP && !state.oai_resp_created && (is_progress || n_decoded == 1)) {
        state.oai_resp_created = true;
    }

    // Pre-compute state updates based on diffs (for next chunk)
    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty() && !state.thinking_block_started) {
            state.thinking_block_started = true;
        }
        if (!diff.content_delta.empty() && !state.text_block_started) {
            state.text_block_started = true;
        }
        if (!diff.tool_call_delta.name.empty()) {
            state.oai_resp_fc_id = diff.tool_call_delta.id;
        }
    }
}

json server_task_result_cmpl_partial::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    if (is_begin) {
        return nullptr; // simply signal to HTTP handler to send the headers and status code
    }
    if (!has_stop_harm) {
        return to_json_dispatch(); // default: schema unchanged
    }
    json res = to_json_dispatch();
    json * tgt = res.is_array() ? (res.empty() ? nullptr : &res.back()) : (res.is_object() ? &res : nullptr);
    if (tgt != nullptr) {
        (*tgt)["stop_harm_prob"]      = stop_harm_prob;
        (*tgt)["stop_harm_triggered"] = stop_harm_triggered;
    }
    return res;
}

json server_task_result_cmpl_partial::to_json_dispatch() {
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_partial::to_json_non_oaicompat() {
    // non-OAI-compat JSON
    json res = json {
        {"index",            index},
        {"content",          content},
        {"tokens",           tokens},
        {"stop",             false},
        {"id_slot",          id_slot},
        {"tokens_predicted", n_decoded},
        {"tokens_evaluated", n_prompt_tokens},
    };
    // populate the timings object when needed (usually for the last response or with timings_per_token enabled)
    if (timings.prompt_n > 0) {
        res.push_back({"timings", timings.to_json()});
    }
    if (is_progress) {
        res.push_back({"prompt_progress", progress.to_json()});
    }
    if (!prob_output.probs.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs);
    }
    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (prob_output.probs.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
        };
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", nullptr},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"id",                 oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (timings.prompt_n >= 0) {
        res.push_back({"timings", timings.to_json()});
    }
    if (is_progress) {
        res.push_back({"prompt_progress", progress.to_json()});
    }

    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat_chat() {
    bool first = n_decoded == 1;
    std::time_t t = std::time(0);
    json choices;

    std::vector<json> deltas;
    auto add_delta = [&](const json & delta) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", delta},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    };
    // We have to send an initial update to conform to openai behavior
    if (first || is_progress) {
        add_delta({
            {"role", "assistant"},
            {"content", nullptr},
        });
    }

    for (const auto & diff : oaicompat_msg_diffs) {
        add_delta(server_chat_msg_diff_to_json_oaicompat(diff));
    }

    if (has_stop_harm && deltas.empty()) {
        add_delta(json::object());
    }
    if (!deltas.empty()) {
        auto & last_json = deltas[deltas.size() - 1];
        GGML_ASSERT(last_json.at("choices").size() >= 1);

        if (prob_output.probs.size() > 0) {
            last_json.at("choices").at(0)["logprobs"] = json {
                {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
            };
        }

        if (timings.prompt_n >= 0) {
            last_json.push_back({"timings", timings.to_json()});
        }
        if (is_progress) {
            last_json.push_back({"prompt_progress", progress.to_json()});
        }
    }

    return deltas;
}

bool server_task_result_cmpl_partial::to_sse_direct(std::string & out) {
    GGML_ASSERT(is_updated && "update() must be called before to_sse_direct()");
    if (is_begin || res_type != TASK_RESPONSE_TYPE_OAI_CHAT || !server_fast_sse_delta_enabled()) {
        return false;
    }
    return to_sse_oaicompat_chat_direct(out);
}

// Byte-identical to format_oai_sse(to_json_oaicompat_chat()) for the ordinary case: not the first chunk,
// no progress, no logprobs, no timings, and every diff is plain content / reasoning text (no tool call).
// Anything else (or invalid UTF-8 needing replacement) returns false -> nlohmann::json fallback.
bool server_task_result_cmpl_partial::to_sse_oaicompat_chat_direct(std::string & out) {
    const bool first = n_decoded == 1;
    if (first || is_progress || has_stop_harm || !prob_output.probs.empty() || timings.prompt_n >= 0 || oaicompat_msg_diffs.empty()) {
        return false;
    }
    size_t need = 0;
    for (const auto & diff : oaicompat_msg_diffs) {
        if (diff.tool_call_index != std::string::npos) {
            return false;
        }
        need += diff.content_delta.size() + diff.reasoning_content_delta.size();
    }

    const std::time_t t = std::time(0);
    const char * fp = llama_build_info();

    // per-event invariant tail: ,"created":T,"id":...,"model":...,"system_fingerprint":...,"object":"chat.completion.chunk"}
    std::string tail;
    tail.reserve(160 + oaicompat_cmpl_id.size() + oaicompat_model.size());
    tail += "}}],\"created\":";
    tail += std::to_string((long long) t);
    tail += ",\"id\":";
    if (!server_json_append_string(tail, oaicompat_cmpl_id.data(), oaicompat_cmpl_id.size())) {
        return false;
    }
    tail += ",\"model\":";
    if (!server_json_append_string(tail, oaicompat_model.data(), oaicompat_model.size())) {
        return false;
    }
    tail += ",\"system_fingerprint\":";
    if (!server_json_append_string(tail, fp, std::strlen(fp))) {
        return false;
    }
    tail += ",\"object\":\"chat.completion.chunk\"}\n\n";

    std::string head = "data: {\"choices\":[{\"finish_reason\":null,\"index\":";
    head += std::to_string(index);
    head += ",\"delta\":{";

    std::string res;
    res.reserve(oaicompat_msg_diffs.size() * (head.size() + tail.size() + 48) + need + need / 8);
    for (const auto & diff : oaicompat_msg_diffs) {
        res += head;
        bool sep = false;
        if (!diff.reasoning_content_delta.empty()) {
            res += "\"reasoning_content\":";
            if (!server_json_append_string(res, diff.reasoning_content_delta.data(), diff.reasoning_content_delta.size())) {
                return false;
            }
            sep = true;
        }
        if (!diff.content_delta.empty()) {
            if (sep) {
                res += ',';
            }
            res += "\"content\":";
            if (!server_json_append_string(res, diff.content_delta.data(), diff.content_delta.size())) {
                return false;
            }
        }
        res += tail;
    }
    out = std::move(res);
    return true;
}

json server_task_result_cmpl_partial::to_json_oaicompat_resp() {
    std::vector<json> events;

    if (!oai_resp_created) {
        events.push_back(json {
            {"event", "response.created"},
            {"data", json {
                {"type", "response.created"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    } else if (is_progress) {
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    }

    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"item", json {
                            {"id",                oai_resp_reasoning_id},
                            {"summary",           json::array()},
                            {"type",              "reasoning"},
                            {"content",           json::array()},
                            {"encrypted_content", ""},
                            {"status",            "in_progress"},
                        }},
                    }},
                });
                thinking_block_started = true;
            }
            events.push_back(json {
                {"event", "response.reasoning_text.delta"},
                {"data", json {
                    {"type",    "response.reasoning_text.delta"},
                    {"delta",   diff.reasoning_content_delta},
                    {"item_id", oai_resp_reasoning_id},
                }},
            });
        }

        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"item", json {
                            {"content", json::array()},
                            {"id",      oai_resp_message_id},
                            {"role",    "assistant"},
                            {"status",  "in_progress"},
                            {"type",    "message"},
                        }},
                    }},
                });
                events.push_back(json {
                    {"event", "response.content_part.added"},
                    {"data", json {
                        {"type",    "response.content_part.added"},
                        {"item_id", oai_resp_message_id},
                        {"part", json {
                            {"type", "output_text"},
                            {"text", ""},
                        }},
                    }},
                });
                text_block_started = true;
            }
            events.push_back(json {
                {"event", "response.output_text.delta"},
                {"data", json {
                    {"type",    "response.output_text.delta"},
                    {"item_id", oai_resp_message_id},
                    {"delta",   diff.content_delta},
                }},
            });
        }

        if (!diff.tool_call_delta.name.empty()) {
            events.push_back(json {
                {"event", "response.output_item.added"},
                {"data", json {
                    {"type",  "response.output_item.added"},
                    {"item", json {
                        {"id",        "fc_" + diff.tool_call_delta.id},
                        {"arguments", ""},
                        {"call_id",   "call_" + diff.tool_call_delta.id},
                        {"name",      diff.tool_call_delta.name},
                        {"type",      "function_call"},
                        {"status",    "in_progress"},
                    }},
                }},
            });
            oai_resp_fc_id = diff.tool_call_delta.id;
        }

        if (!diff.tool_call_delta.arguments.empty()) {
            events.push_back(json {
                {"event", "response.function_call_arguments.delta"},
                {"data", json {
                    {"type",    "response.function_call_arguments.delta"},
                    {"delta",   diff.tool_call_delta.arguments},
                    {"item_id", "fc_" + oai_resp_fc_id},
                }},
            });
        }
    }

    if (!events.empty()) {
        json & data = events.back().at("data");
        if (timings.prompt_n >= 0) {
            data.push_back({"timings", timings.to_json()});
        }
        if (is_progress) {
            data.push_back({"prompt_progress", progress.to_json()});
        }
    }

    return events;
}

json server_task_result_cmpl_partial::to_json_oaicompat_asr() {
    json event = json {
        {"type", "transcript.text.delta"},
        {"delta", content},
    };
    return event;
}

json server_task_result_cmpl_partial::to_json_anthropic() {
    json events = json::array();
    bool first = (n_decoded == 1);
    // use member variables to track block state across streaming calls
    // (anthropic_thinking_block_started, anthropic_text_block_started)

    if (first) {
        events.push_back({
            {"event", "message_start"},
            {"data", {
                {"type", "message_start"},
                {"message", {
                    {"id", oaicompat_cmpl_id},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"content", json::array()},
                    {"model", oaicompat_model},
                    {"stop_reason", nullptr},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"cache_read_input_tokens", n_prompt_tokens_cache},
                        {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
                        {"output_tokens", 0}
                    }}
                }}
            }}
        });
    }

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    // use anthropic_has_reasoning (set in update()) to know if ANY reasoning was generated
    size_t text_block_index     = anthropic_has_reasoning ? 1 : 0;

    // use local copies of streaming state (copied from task_result_state in update())
    // these reflect the state BEFORE this chunk was processed
    bool thinking_started = thinking_block_started;
    bool text_started     = text_block_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            // use anthropic_has_reasoning for thinking block count (persists across calls)
            size_t content_block_index = (anthropic_has_reasoning ? 1 : 0) + (text_started ? 1 : 0) + diff.tool_call_index;

            if (!diff.tool_call_delta.name.empty()) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", diff.tool_call_delta.id},
                            {"name", diff.tool_call_delta.name}
                        }}
                    }}
                });
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    return events;
}

//
// server_task_result_embd
//
json server_task_result_embd::to_json() {
    return res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? to_json_oaicompat()
        : to_json_non_oaicompat();
}

json server_task_result_embd::to_json_non_oaicompat() {
    return json {
        {"index",     index},
        {"embedding", embedding},
    };
}

json server_task_result_embd::to_json_oaicompat() {
    return json {
        {"index",            index},
        {"embedding",        embedding[0]},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_rerank
//
json server_task_result_rerank::to_json() {
    return json {
        {"index",            index},
        {"score",            score},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_error
//
json server_task_result_error::to_json() {
    json res = format_error_response(err_msg, err_type);
    if (err_type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        res["n_prompt_tokens"] = n_prompt_tokens;
        res["n_ctx"]           = n_ctx;
    }
    return res;
}

//
// server_task_result_metrics
//
json server_task_result_metrics::to_json() {
    return json {
        { "idle",                            n_idle_slots },
        { "processing",                      n_processing_slots },
        { "deferred",                        n_tasks_deferred },
        { "t_start",                         t_start },

        { "n_prompt_tokens_processed_total", n_prompt_tokens_processed_total },
        { "t_tokens_generation_total",       t_tokens_generation_total },
        { "n_tokens_predicted_total",        n_tokens_predicted_total },
        { "t_prompt_processing_total",       t_prompt_processing_total },

        { "n_tokens_max",                    n_tokens_max },

        { "n_prompt_tokens_processed",       n_prompt_tokens_processed },
        { "t_prompt_processing",             t_prompt_processing },
        { "n_tokens_predicted",              n_tokens_predicted },
        { "t_tokens_generation",             t_tokens_generation },

        { "n_decode_total",                  n_decode_total },
        { "n_busy_slots_total",              n_busy_slots_total },

        { "slots",                           slots_data },
    };
}

//
// server_task_result_slot_save_load
//
json server_task_result_slot_save_load::to_json() {
    if (is_save) {
        return json {
            { "id_slot",   id_slot },
            { "filename",  filename },
            { "n_saved",   n_tokens },
            { "n_written", n_bytes },
            { "timings", {
                { "save_ms", t_ms }
            }},
        };
    }

    return json {
        { "id_slot",    id_slot },
        { "filename",   filename },
        { "n_restored", n_tokens },
        { "n_read",     n_bytes },
        { "timings", {
            { "restore_ms", t_ms }
        }},
    };
}

//
// server_task_result_slot_erase
//
json server_task_result_slot_erase::to_json() {
    return json {
        { "id_slot",  id_slot },
        { "n_erased", n_erased },
    };
}

//
// server_task_result_slot_compact
//
json server_task_result_slot_compact::to_json() {
    json res = json {
        { "id_slot",                    id_slot },
        { "scorer",                     scorer },
        { "beta",                       beta },
        { "n_beta_set",                 n_beta_set },
        { "am_beta_env",                (getenv("LLAMA_KV_AM_BETA") != nullptr && std::string(getenv("LLAMA_KV_AM_BETA")) == "1") },
        { "n_evicted",                  n_evicted },
        { "keep_ratio",                 keep_ratio },
        { "pos_max_after",              pos_max_after },
        { "compact_positions",          compact_positions },
        { "logical_context_reclaimed",  logical_context_reclaimed },
        { "reclaim_mode",               compact_positions ? "position_compaction" : "evict_only_gapped" },
    };
    if (gatesight_score_ms >= 0.0) {
        res["gatesight_score_ms"] = gatesight_score_ms;
    }
    if (compact_positions) {
        res["prompt_tokens_after"] = kept_positions.size();
        res["kept_positions"]      = kept_positions;
    }
    if (!photon.is_null()) {
        res["photon"]       = photon;
        res["reclaim_mode"] = "photon_pool";
    }
    return res;
}

//
// server_task_result_get_lora
//

json server_task_result_get_lora::to_json() {
    json result = json::array();
    for (size_t i = 0; i < loras.size(); ++i) {
        auto & lora = loras[i];
        json entry = {
            {"id",            i},
            {"path",          lora.info.path},
            {"scale",         lora.info.scale},
            {"task_name",     lora.info.task_name},
            {"prompt_prefix", lora.info.prompt_prefix},
        };
        if (!lora.alora_invocation_tokens.empty()) {
            entry["alora_invocation_string"] = lora.alora_invocation_string;
            entry["alora_invocation_tokens"] = lora.alora_invocation_tokens;
        }
        result.push_back(std::move(entry));
    }
    return result;
}

//
// server_task_result_apply_lora
//

json server_task_result_apply_lora::to_json() {
    return json {{ "success", true }};
}

//
// server_prompt_cache
//

// sums up state bytes, counting each reference-counted buffer once
struct server_state_bytes {
    size_t total = 0;

    void add(const common_state_data & data) {
        if (!data.empty() && seen.insert(data.data()).second) {
            total += data.size();
        }
    }

    void add(const std::list<common_prompt_checkpoint> & checkpoints) {
        for (const auto & ckpt : checkpoints) {
            add(ckpt.data_tgt);
            add(ckpt.data_dft);
            total += ckpt.data_spec.size(); // not shared, each copy of the checkpoint has its own
        }
    }

    void add(const server_prompt_cache_state & state) {
        add(state.data.main);
        add(state.data.drft);
        add(state.prompt.checkpoints);
    }

private:
    std::unordered_set<const uint8_t *> seen;
};

size_t server_prompt_cache_state::size() const {
    server_state_bytes bytes;
    bytes.add(*this);

    return bytes.total;
}

size_t server_prompt_cache::size() const {
    server_state_bytes bytes;

    for (const auto & state : states) {
        bytes.add(state);
    }

    return bytes.total;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

void server_prompt_cache::erase(const server_prompt_cache_state * state) {
    states.remove_if([&](const server_prompt_cache_state & cur) { return &cur == state; });
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::evict(std::list<server_prompt_cache_state>::iterator it) {
    if (on_evict) {
        on_evict(*it);
    }
    if (limit_disk_size != 0 && !disk_dir.empty()) {
        if (!spill_state(it->prompt, it->data.main, it->data.drft)) {
            SRV_WRN("%s", " - failed to spill the evicted prompt cache entry to disk\n");
        }
    }
    return states.erase(it);
}


//
// disk spill (KV-PROMPTCACHE-SAVE-AND-KEEP-RESTORE-1)
//

static const char KVPC_MAGIC[8] = {'K','V','P','C','S','P','L','2'};
static const char KVPC_EOF  [8] = {'K','V','P','C','E','O','F','1'};
static constexpr size_t KVPC_HDR = 8 + 5*sizeof(uint64_t) + sizeof(int32_t);
static constexpr size_t KVPC_CKPT_HDR = sizeof(int64_t) + 3*sizeof(int32_t) + 2 + 3*sizeof(uint64_t);

static size_t kvpc_ckpt_bytes(const std::list<common_prompt_checkpoint> & ckpts) {
    size_t res = 0;
    for (const auto & ck : ckpts) {
        res += KVPC_CKPT_HDR + ck.data_tgt.size() + ck.data_dft.size() + ck.data_spec.size();
    }
    return res;
}

static bool kvpc_write_ckpts(FILE * f, const std::list<common_prompt_checkpoint> & ckpts) {
    for (const auto & ck : ckpts) {
        const int64_t  n_tokens = ck.n_tokens;
        const int32_t  id_task = ck.id_task, pmin = ck.pos_min, pmax = ck.pos_max;
        const uint8_t  flags[2] = { (uint8_t) ck.pinned, (uint8_t) ck.snapslot };
        const uint64_t st = ck.data_tgt.size(), sd = ck.data_dft.size(), ss = ck.data_spec.size();
        if (!(fwrite(&n_tokens, sizeof(n_tokens), 1, f) == 1 && fwrite(&id_task, sizeof(id_task), 1, f) == 1 &&
              fwrite(&pmin, sizeof(pmin), 1, f) == 1 && fwrite(&pmax, sizeof(pmax), 1, f) == 1 &&
              fwrite(flags, 1, 2, f) == 2 && fwrite(&st, sizeof(st), 1, f) == 1 &&
              fwrite(&sd, sizeof(sd), 1, f) == 1 && fwrite(&ss, sizeof(ss), 1, f) == 1 &&
              (st == 0 || fwrite(ck.data_tgt.data(), 1, st, f) == st) &&
              (sd == 0 || fwrite(ck.data_dft.data(), 1, sd, f) == sd) &&
              (ss == 0 || fwrite(ck.data_spec.data(), 1, ss, f) == ss))) {
            return false;
        }
    }
    return true;
}

// reads n_ckpt checkpoints that must consume exactly `budget` bytes; bounds-checks every size against the budget
static bool kvpc_read_ckpts(FILE * f, uint64_t n_ckpt, uint64_t budget, std::list<common_prompt_checkpoint> & out) {
    for (uint64_t i = 0; i < n_ckpt; i++) {
        if (budget < KVPC_CKPT_HDR) {
            return false;
        }
        common_prompt_checkpoint ck;
        int64_t  n_tokens = 0;
        int32_t  id_task = 0, pmin = 0, pmax = 0;
        uint8_t  flags[2] = {0, 0};
        uint64_t st = 0, sd = 0, ss = 0;
        if (!(fread(&n_tokens, sizeof(n_tokens), 1, f) == 1 && fread(&id_task, sizeof(id_task), 1, f) == 1 &&
              fread(&pmin, sizeof(pmin), 1, f) == 1 && fread(&pmax, sizeof(pmax), 1, f) == 1 &&
              fread(flags, 1, 2, f) == 2 && fread(&st, sizeof(st), 1, f) == 1 &&
              fread(&sd, sizeof(sd), 1, f) == 1 && fread(&ss, sizeof(ss), 1, f) == 1)) {
            return false;
        }
        budget -= KVPC_CKPT_HDR;
        if (st > budget || sd > budget - st || ss > budget - st - sd) {
            return false;
        }
        budget -= st + sd + ss;
        ck.n_tokens = n_tokens; ck.id_task = id_task; ck.pos_min = pmin; ck.pos_max = pmax;
        ck.pinned = flags[0] != 0; ck.snapslot = flags[1] != 0;
        if (st > 0) {
            uint8_t * p = ck.data_tgt.resize_for_overwrite(st);
            if (fread(p, 1, st, f) != st) return false;
        }
        if (sd > 0) {
            uint8_t * p = ck.data_dft.resize_for_overwrite(sd);
            if (fread(p, 1, sd, f) != sd) return false;
        }
        if (ss > 0) {
            ck.data_spec.resize(ss);
            if (fread(ck.data_spec.data(), 1, ss, f) != ss) return false;
        }
        out.push_back(std::move(ck));
    }
    return budget == 0;
}

size_t server_prompt_disk_entry::file_bytes() const {
    return KVPC_HDR + size_tgt + size_dft + size_ckpt + sizeof(KVPC_EOF);
}

size_t server_prompt_cache::disk_size() const {
    size_t res = 0;
    for (const auto & e : disk) {
        res += e.file_bytes();
    }
    return res;
}

bool server_prompt_cache::cleanup_orphan_spills(const std::string & dir) {
    if (dir.empty()) {
        return true;
    }

    namespace fs = std::filesystem;
    const auto prefix = fs::path("promptcache-spill-").native();
    size_t count = 0;
    uintmax_t bytes = 0;
    bool ok = true;
    std::error_code scan_error;
    for (fs::directory_iterator it(fs::u8path(dir), scan_error), end; !scan_error && it != end; it.increment(scan_error)) {
        const auto & path = it->path();
        if (path.filename().native().rfind(prefix, 0) != 0 ||
            (path.extension() != ".kvpc" && (path.extension() != ".tmp" || path.stem().extension() != ".kvpc"))) {
            continue;
        }

        std::error_code ec;
        const auto status = it->symlink_status(ec);
        if (!ec && !fs::is_regular_file(status)) {
            continue;
        }
        const auto size = ec ? 0 : it->file_size(ec);
        if (!ec && fs::remove(path, ec)) {
            ++count;
            bytes += size;
        }
        if (ec) {
            SRV_WRN("could not clean up prompt cache spill '%s': %s\n",
                    reinterpret_cast<const char *>(path.u8string().c_str()), ec.message().c_str());
            ok = false;
        }
    }
    if (scan_error) {
        SRV_WRN("could not scan prompt cache spill directory '%s': %s\n", dir.c_str(), scan_error.message().c_str());
        ok = false;
    }
    SRV_INF("removed %zu orphan prompt cache spill files (%ju bytes)\n", count, bytes);
    return ok;
}

bool server_prompt_cache::disk_erase(std::list<server_prompt_disk_entry>::iterator it) {
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(it->path), ec);
    if (ec) {
        SRV_WRN("could not remove prompt cache spill '%s': %s\n", it->path.c_str(), ec.message().c_str());
        return false;
    }
    disk.erase(it);
    return true;
}

bool server_prompt_cache::spill_state(const server_prompt & prompt, const common_state_data & tgt, const common_state_data & dft) {
    if (limit_disk_size == 0 || disk_dir.empty() || prompt.tokens.size() == 0) {
        return false;
    }

    const uint64_t n_tok = prompt.tokens.size();
    const uint64_t s_tgt = tgt.size();
    const uint64_t s_dft = dft.size();
    const int32_t  lue   = prompt.last_user_end;
    const uint64_t s_ck  = kvpc_ckpt_bytes(prompt.checkpoints);
    const uint64_t n_ck  = prompt.checkpoints.size();

    server_prompt_disk_entry e;
    e.last_user_end = lue;
    e.size_tgt      = s_tgt;
    e.size_dft      = s_dft;
    e.size_ckpt     = s_ck;

    if (limit_disk_size != SIZE_MAX) {
        const size_t bytes = e.file_bytes();
        if (bytes > limit_disk_size) {
            return false;
        }
        size_t used = disk_size();
        while (used > limit_disk_size - bytes) {
            const size_t oldest = disk.front().file_bytes();
            if (!disk_erase(disk.begin())) {
                return false;
            }
            used -= oldest;
        }
    }

    static std::atomic<uint64_t> n_spill{0};
    const int64_t now = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();

    std::string dir = disk_dir;
    if (dir.back() != '/') {
        dir += '/';
    }
    const std::string path = dir + "promptcache-spill-" + std::to_string(now) + "-" + std::to_string(n_spill++) + ".kvpc";
    const std::string tmp  = path + ".tmp";

    e.tokens    = prompt.tokens.clone();
    e.path      = path;
    e.last_used = now;
    disk.push_back(std::move(e));

    FILE * f = fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        disk.pop_back();
        return false;
    }

    bool ok = fwrite(KVPC_MAGIC, 1, 8, f) == 8 &&
              fwrite(&n_tok, sizeof(n_tok), 1, f) == 1 &&
              fwrite(&s_tgt, sizeof(s_tgt), 1, f) == 1 &&
              fwrite(&s_dft, sizeof(s_dft), 1, f) == 1 &&
              fwrite(&s_ck,  sizeof(s_ck),  1, f) == 1 &&
              fwrite(&n_ck,  sizeof(n_ck),  1, f) == 1 &&
              fwrite(&lue,   sizeof(lue),   1, f) == 1 &&
              (s_tgt == 0 || fwrite(tgt.data(), 1, s_tgt, f) == s_tgt) &&
              (s_dft == 0 || fwrite(dft.data(), 1, s_dft, f) == s_dft) &&
              kvpc_write_ckpts(f, prompt.checkpoints) &&
              fwrite(KVPC_EOF, 1, 8, f) == 8;
    ok = (fclose(f) == 0) && ok;

    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        if (std::remove(tmp.c_str()) != 0) {
            SRV_WRN("could not remove temporary prompt cache spill '%s', disabling disk spill\n", tmp.c_str());
            limit_disk_size = 0;
        }
        disk.pop_back();
        return false;
    }

    return true;
}

bool server_prompt_cache::read_spill(const server_prompt_disk_entry & e, common_state_data & tgt, common_state_data & dft,
                                    std::list<common_prompt_checkpoint> * ckpts) {
#ifdef _WIN32
    std::error_code ec;
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(e.path, ec))) {
        return false;
    }
    FILE * f = fopen(e.path.c_str(), "rb");
#else
    const int fd = open(e.path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st;
    FILE * f = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) ? fdopen(fd, "rb") : nullptr;
    if (!f) {
        close(fd);
    }
#endif
    if (f == nullptr) {
        return false;
    }

    bool ok = false;
    try {
        char     magic[8];
        uint64_t n_tok = 0, s_tgt = 0, s_dft = 0, s_ck = 0, n_ck = 0;
        int32_t  lue = 0;

        ok = fread(magic, 1, 8, f) == 8 && memcmp(magic, KVPC_MAGIC, 8) == 0 &&
             fread(&n_tok, sizeof(n_tok), 1, f) == 1 &&
             fread(&s_tgt, sizeof(s_tgt), 1, f) == 1 &&
             fread(&s_dft, sizeof(s_dft), 1, f) == 1 &&
             fread(&s_ck,  sizeof(s_ck),  1, f) == 1 &&
             fread(&n_ck,  sizeof(n_ck),  1, f) == 1 &&
             fread(&lue,   sizeof(lue),   1, f) == 1 &&
             n_tok == e.tokens.size() && s_tgt == e.size_tgt && s_dft == e.size_dft && s_ck == e.size_ckpt &&
             lue == e.last_user_end &&
             (n_ck == 0 ? s_ck == 0 : n_ck <= s_ck / KVPC_CKPT_HDR);

        if (ok) {
            // the file must be exactly header + payloads + trailer
            ok = fseek(f, 0, SEEK_END) == 0 && (size_t) ftell(f) == KVPC_HDR + s_tgt + s_dft + s_ck + 8 &&
                 fseek(f, (long) KVPC_HDR, SEEK_SET) == 0;
        }
        if (ok) {
            uint8_t * p_tgt = tgt.resize_for_overwrite(s_tgt);
            ok = s_tgt == 0 || fread(p_tgt, 1, s_tgt, f) == s_tgt;
        }
        if (ok) {
            uint8_t * p_dft = dft.resize_for_overwrite(s_dft);
            ok = s_dft == 0 || fread(p_dft, 1, s_dft, f) == s_dft;
        }
        if (ok) {
            std::list<common_prompt_checkpoint> tmp;
            ok = kvpc_read_ckpts(f, n_ck, s_ck, tmp);
            if (ok && ckpts != nullptr) {
                *ckpts = std::move(tmp);
            }
        }
        if (ok) {
            ok = fread(magic, 1, 8, f) == 8 && memcmp(magic, KVPC_EOF, 8) == 0 &&
                 fgetc(f) == EOF && !ferror(f);
        }
    } catch (const std::bad_alloc &) {
        ok = false;
    }
    fclose(f);

    if (!ok) {
        tgt = {};
        dft = {};
        if (ckpts != nullptr) {
            ckpts->clear();
        }
    }
    return ok;
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::oldest_unprotected(const server_prompt_cache_state * protect) {
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (&*it != protect) {
            return it;
        }
    }
    return states.end();
}

const server_prompt_cache_state * server_prompt_cache::find_restore(const server_prompt & prompt, const server_tokens & tokens_new) const {
    // mirrors the selection in load()
    const int lcp_base = prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = prompt.tokens.size() > 0 ? float(lcp_base) / prompt.tokens.size() : -1.0f;
    float sim_best    = float(lcp_base) / tokens_new.size();

    const server_prompt_cache_state * res = nullptr;

    for (const auto & st : states) {
        const int lcp_cur = st.prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / st.prompt.tokens.size();
        const float sim_cur    = float(lcp_cur) / tokens_new.size();

        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && sim_best < sim_cur) {
            f_keep_best = f_keep_cur;
            sim_best    = sim_cur;
            res         = &st;
        }
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft, const server_prompt_cache_state * protect) {
    spill_requested = false;

    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size()) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }
    for (const auto & e : disk) {
        if ((int) e.tokens.get_common_prefix(prompt.tokens) == (int) prompt.tokens.size()) {
            SRV_TRC("%s", " - prompt is already in the disk cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    server_state_bytes bytes_new;
    bytes_new.total = state_size_tgt + state_size_dft;
    bytes_new.add(prompt.checkpoints);

    const size_t state_size_new = bytes_new.total;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && &*it != protect) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // the cache size with the new entry added: checkpoints that it shares with the cached entries take no extra memory
        const auto size_with_new = [&]() {
            server_state_bytes bytes = bytes_new;
            for (const auto & state : states) {
                bytes.add(state);
            }
            return bytes.total;
        };

        // make room before allocating the new buffers to avoid breaching the limit
        while (!states.empty() && size_with_new() > limit_size) {
            auto victim = oldest_unprotected(protect);
            if (victim == states.end()) {
                // only the protected restore entry is left: the outgoing state cannot fit without evicting it
                if (limit_disk_size != 0 && !disk_dir.empty()) {
                    SRV_WRN("%s", " - no RAM headroom next to the protected restore entry, spilling the outgoing state to disk\n");
                    spill_requested = true;
                } else {
                    SRV_WRN("%s", " - cannot make room without evicting the protected restore entry, skipping save\n");
                }
                return nullptr;
            }

            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    victim->size() / (1024.0 * 1024.0));

            evict(victim);
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize_for_overwrite(state_size_tgt);
        state_data_dft.resize_for_overwrite(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update(protect);

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens        =*/ prompt.tokens.clone(),
            /*.checkpoints   =*/ prompt.checkpoints,
            /*.approx        =*/ false,
            /*.approx_from   =*/ -1,
            /*.last_user_end =*/ prompt.last_user_end,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

int server_prompt_cache::best_lcp(const server_prompt & prompt, const server_tokens & tokens_new) const {
    // mirrors the selection in load()
    const int lcp_base = prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = prompt.tokens.size() > 0 ? float(lcp_base) / prompt.tokens.size() : -1.0f;
    float sim_best    = float(lcp_base) / tokens_new.size();

    int res = -1;

    for (auto it = states.begin(); it != states.end(); ++it) {
        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float sim_cur    = float(lcp_cur) / tokens_new.size();

        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && sim_best < sim_cur) {
            f_keep_best = f_keep_cur;
            sim_best    = sim_cur;

            res = lcp_cur;
        }
    }

    for (const auto & e : disk) {
        const int lcp_cur = e.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / e.tokens.size();
        const float sim_cur    = float(lcp_cur) / tokens_new.size();

        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && sim_best < sim_cur) {
            f_keep_best = f_keep_cur;
            sim_best    = sim_cur;

            res = lcp_cur;
        }
    }

    return res;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot,
                              const server_prompt_cache_state * protect) {
#ifdef LLAMA_LB7_PROBES
    // UFH14-LB7.1 probe: one line per load. scan_us = LCP scan over the cached entries; tgt_us / dft_us wrap the
    // target / draft llama_state_seq_set_data call (the io_read line printed inside each call splits it);
    // free_tgt_us / free_dft_us = releasing each restored host copy (they run in this order: scan, tgt, dft, free_tgt, free_dft).
    const int64_t lb7p_t0      = ggml_time_us();
    const size_t  lb7p_n_states = states.size();
    int64_t lb7p_t_scan = 0, lb7p_tgt_us = 0, lb7p_dft_us = 0, lb7p_free_tgt_us = 0, lb7p_free_dft_us = 0;
    size_t  lb7p_b_tgt = 0, lb7p_b_dft = 0;
    int     lb7p_found = 0, lb7p_n_tok = 0;
    auto lb7p_emit = [&](int ok) {
        SRV_INF("lb7p: load slot=%d t0_us=%lld n_states=%zu found=%d n_tok=%d scan_us=%lld bytes_tgt=%zu tgt_us=%lld free_tgt_us=%lld bytes_dft=%zu dft_us=%lld free_dft_us=%lld total_us=%lld ok=%d\n",
                id_slot, (long long) lb7p_t0, lb7p_n_states, lb7p_found, lb7p_n_tok, (long long) (lb7p_t_scan - lb7p_t0),
                lb7p_b_tgt, (long long) lb7p_tgt_us, (long long) lb7p_free_tgt_us, lb7p_b_dft, (long long) lb7p_dft_us,
                (long long) lb7p_free_dft_us,
                (long long) (ggml_time_us() - lb7p_t0), ok);
    };
#endif
    const int lcp_best = prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = prompt.tokens.size() > 0 ? float(lcp_best) / prompt.tokens.size() : -1.0f; // empty slot: any cache entry wins
    float sim_best    = float(lcp_best) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, sim = %.3f\n", f_keep_best, sim_best);

    auto it_best = states.end();

    // PFXC-A2: best entry rejected only by the f_keep rule, by absolute LCP (copy-load candidate)
    auto it_copy  = states.end();
    int  lcp_copy = std::max(lcp_best, copy_min_lcp > 0 ? copy_min_lcp - 1 : 0);

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float sim_cur    = float(lcp_cur) / tokens_new.size();

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            if (copy_min_lcp > 0 && lcp_cur > lcp_copy) {
                lcp_copy = lcp_cur;
                it_copy  = it;
            }
            continue;
        }

        if (f_keep_best < f_keep_cur && sim_best < sim_cur) {
            f_keep_best = f_keep_cur;
            sim_best    = sim_cur;

            it_best = it;
        }
    }

    // disk-indexed states compete with the RAM ones under the same rule
    auto it_disk = disk.end();
    for (auto it = disk.begin(); it != disk.end(); ++it) {
        const int lcp_cur = it->tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->tokens.size();
        const float sim_cur    = float(lcp_cur) / tokens_new.size();

        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && sim_best < sim_cur) {
            f_keep_best = f_keep_cur;
            sim_best    = sim_cur;

            it_disk = it;
            it_best = states.end();
        }
    }

    if (it_disk != disk.end()) {
        // reload the framed payload into RAM: first make room by evicting (spilling) other non-protected entries
        server_prompt_cache_state loaded;
        loaded.prompt.tokens        = it_disk->tokens.clone();
        loaded.prompt.last_user_end = it_disk->last_user_end;

        if (!read_spill(*it_disk, loaded.data.main, loaded.data.drft, &loaded.prompt.checkpoints)) {
            SRV_ERR(" - corrupt or missing disk cache file '%s', dropping the disk entry\n", it_disk->path.c_str());
            if (!disk_erase(it_disk)) {
                return false;
            }
            return load(prompt, tokens_new, ctx_tgt, ctx_dft, id_slot, protect);
        }

        const size_t need = loaded.size();
        if (limit_size > 0) {
            if (need > limit_size) {
                SRV_WRN(" - disk cache entry (%.3f MiB) exceeds the RAM limit, cannot reload\n", need / (1024.0 * 1024.0));
                return false;
            }
            while (size() + need > limit_size) {
                auto victim = oldest_unprotected(protect);
                if (victim == states.end()) {
                    SRV_WRN("%s", " - no RAM headroom to reload the disk cache entry without evicting the protected entry\n");
                    return false;
                }
                evict(victim);
            }
        }

        // the index entry may have been invalidated by pruning during evict() spills
        it_disk = disk.end();
        for (auto it = disk.begin(); it != disk.end(); ++it) {
            if (it->tokens.get_common_prefix(loaded.prompt.tokens) == loaded.prompt.tokens.size() && it->size_tgt == loaded.data.main.size() &&
                    it->size_dft == loaded.data.drft.size() && it->size_ckpt == kvpc_ckpt_bytes(loaded.prompt.checkpoints) && it->tokens.size() == loaded.prompt.tokens.size()) {
                it_disk = it;
                break;
            }
        }
        if (it_disk != disk.end()) {
            disk_erase(it_disk);
        }

        states.push_back(std::move(loaded));
        it_best = std::prev(states.end());
        SRV_INF(" - reloaded prompt with %d tokens from the disk cache\n", it_best->prompt.n_tokens());
    }

#ifdef LLAMA_LB7_PROBES
    lb7p_t_scan = ggml_time_us();
#endif
    // PFXC-A2: nothing passed the f_keep rule but an entry shares a long absolute prefix (typically the shared
    // system+tools prefix of a new agent task): restore a COPY of its state, leaving the large entry in the cache, so the
    // "don't trash large prompts" intent holds and the new request still reuses the prefix (hybrid memories then roll
    // back to the entry's checkpoint at or before the divergence).
    bool copy_load = false;
    if (it_best == states.end() && it_disk == disk.end() && it_copy != states.end()) {
        it_best   = it_copy;
        copy_load = true;
        SRV_INF(" - copy-loading cached prompt with lcp = %d of %d tokens (f_keep < 0.25)\n", lcp_copy, it_copy->prompt.n_tokens());
    }
    if (it_best != states.end()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, sim = %.3f\n", f_keep_best, sim_best);
#ifdef LLAMA_LB7_PROBES
        lb7p_found = 1;
        lb7p_n_tok = it_best->prompt.n_tokens();
#endif

        {
            auto & data = it_best->data.main;

            const size_t size = data.size();
#ifdef LLAMA_LB7_PROBES
            const int64_t lb7p_ta = ggml_time_us();
#endif
            const size_t n = restore_hook ? restore_hook(false, data) : llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
#ifdef LLAMA_LB7_PROBES
            const int64_t lb7p_tb = ggml_time_us();
            lb7p_b_tgt  = size;
            lb7p_tgt_us = lb7p_tb - lb7p_ta;
#endif
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);
#ifdef LLAMA_LB7_PROBES
                lb7p_emit(0);
#endif

                return false;
            }

            // keep the buffer until the draft is restored too: if that fails, the entry stays in the cache and must remain
            // loadable (an emptied buffer would "restore" 0 of 0 bytes on the next attempt and pass as a success)
        }

        {
            auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft || restore_hook);

                const size_t size = data.size();
#ifdef LLAMA_LB7_PROBES
                const int64_t lb7p_ta = ggml_time_us();
#endif
                const size_t n = restore_hook ? restore_hook(true, data) : llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
#ifdef LLAMA_LB7_PROBES
                const int64_t lb7p_tb = ggml_time_us();
                lb7p_b_dft  = size;
                lb7p_dft_us = lb7p_tb - lb7p_ta;
#endif
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);
#ifdef LLAMA_LB7_PROBES
                    lb7p_emit(0);
#endif

                    return false;
                }
            }
        }

        if (copy_load) {
            prompt = it_best->prompt.clone();
        } else {
            // both contexts are restored - release the host copies
#ifdef LLAMA_LB7_PROBES
            const int64_t lb7p_tc = ggml_time_us();
#endif
            it_best->data.main = {};
#ifdef LLAMA_LB7_PROBES
            const int64_t lb7p_td = ggml_time_us();
            lb7p_free_tgt_us = lb7p_td - lb7p_tc;
#endif
            it_best->data.drft = {};
#ifdef LLAMA_LB7_PROBES
            lb7p_free_dft_us = ggml_time_us() - lb7p_td;
#endif

            prompt = std::move(it_best->prompt);

            states.erase(it_best);
        }
    }
#ifdef LLAMA_LB7_PROBES
    lb7p_emit(1);
#endif

    return true;
}

void server_prompt_cache::update(const server_prompt_cache_state * protect) {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            auto victim = oldest_unprotected(protect);
            if (victim == states.end()) {
                break;
            }
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", victim->size() / (1024.0 * 1024.0));

            evict(victim);
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            auto victim = oldest_unprotected(protect);
            if (victim == states.end()) {
                break;
            }
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, victim->size() / (1024.0 * 1024.0));

            evict(victim);
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}
