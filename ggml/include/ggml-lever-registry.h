#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_lever_id {
#define GGML_LEVER(ENUM_ID, KEY_STR, LEGACY_ENV, DEFAULT_ON, SUBSTRATE, DEPENDS_CSV, CONFLICTS_CSV, DESC) ENUM_ID,
#include "../src/ggml-lever-registry.def"
#undef GGML_LEVER
    GGML_LEVER_COUNT
};

GGML_API bool ggml_lever_enabled(enum ggml_lever_id id);
// Records explicit engagement, independent of the enabled policy. No initialization or allocation.
GGML_API void ggml_lever_record_fire(enum ggml_lever_id id, uint64_t nodes_elided);
// Requires quiescent callers. NULL reads GGML_LEVER_OVERRIDE; "" uses defaults and legacy aliases.
GGML_API void ggml_lever_registry_reset_for_test(const char * override_spec);
// Returns 0 on success, -1 on open/write/close failure. "stderr" leaves stderr open.
// A coherent pair of counters requires quiescent recorders.
GGML_API int ggml_lever_registry_write_witness_json(const char * path_or_stderr);
GGML_API size_t ggml_lever_registry_count(void);
GGML_API const char * ggml_lever_key(enum ggml_lever_id id);

#ifdef __cplusplus
}
#endif
