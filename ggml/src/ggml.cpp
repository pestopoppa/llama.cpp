#include <atomic>

#include "ggml-impl.h"

#include <cstdlib>
#include <exception>

static std::terminate_handler previous_terminate_handler;

GGML_NORETURN static void ggml_uncaught_exception() {
    ggml_print_backtrace();
    if (previous_terminate_handler) {
        previous_terminate_handler();
    }
    abort(); // unreachable unless previous_terminate_handler was nullptr
}

static bool ggml_uncaught_exception_init = []{
    const char * GGML_NO_BACKTRACE = getenv("GGML_NO_BACKTRACE");
    if (GGML_NO_BACKTRACE) {
        return false;
    }
    const auto prev{std::get_terminate()};
    GGML_ASSERT(prev != ggml_uncaught_exception);
    previous_terminate_handler = prev;
    std::set_terminate(ggml_uncaught_exception);
    return true;
}();

static std::atomic<ggml_gdn_kvbuffer_hook_t> g_gdn_kvbuffer_hook{nullptr};

void ggml_gated_delta_net_set_kvbuffer(ggml_tensor * gdn, void * ctx) {
    GGML_ASSERT(gdn->op == GGML_OP_GATED_DELTA_NET && gdn->extra == nullptr);
    gdn->extra = ctx;
}

void ggml_gated_delta_net_register_kvbuffer_hook(ggml_gdn_kvbuffer_hook_t hook) {
    g_gdn_kvbuffer_hook.store(hook, std::memory_order_release);
}

ggml_gdn_kvbuffer_hook_t ggml_gated_delta_net_kvbuffer_hook(const ggml_tensor * gdn) {
    return gdn->extra ? g_gdn_kvbuffer_hook.load(std::memory_order_acquire) : nullptr;
}
