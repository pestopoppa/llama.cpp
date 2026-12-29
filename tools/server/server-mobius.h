#pragma once

#include "server-common.h"

bool server_mobius_model(const std::string & path);
json server_mobius_decide(llama_context * ctx, const std::vector<common_adapter_lora_info> & adapters, const json & body);
