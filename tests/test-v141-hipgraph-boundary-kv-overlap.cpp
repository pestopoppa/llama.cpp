#include "llama-hipgraph-boundary.h"
#include "ggml-lever-registry.h"

#include <string>

using namespace llama_hip;

struct Events {
    std::string log;
    void record_readers()    { log += 'D'; }
    void drain_table()       { log += 'B'; }
    void wait_host(size_t)           { log += 'H'; }
    void last_reader_release(size_t) { log += 'R'; }
    void wait_release(size_t)        { log += 'W'; }
    void wait_table()                { log += 'T'; }
    void device_table_fence()        { log += 'F'; }
    void upload_ready(size_t)        { log += 'U'; }
    void wait_ready(size_t)          { log += 'N'; }
};

namespace defaults {
#define GGML_LEVER(id, key, env, def, substrate, deps, conflicts, desc) constexpr bool id = def;
#include "../ggml/src/ggml-lever-registry.def"
#undef GGML_LEVER
}

int main() {
    static_assert(!defaults::GGML_LEVER_HIP_GRAPH_MOE_BOUNDARY, "graph default");
    static_assert(!defaults::GGML_LEVER_HIP_KV_OVERLAP_FENCE, "KV default");
    int bank[2] = {};
    int map[2] = {};
    SlotPoolState pool(2, bank);
    GGML_ASSERT(pool.bind_map(0, map) && !pool.bind_map(0, bank));
    GGML_ASSERT(pool.phase(0) == SlotPoolState::FREE && pool.begin(0));
    GGML_ASSERT(pool.phase(0) == SlotPoolState::FILLING && !pool.begin(0) && !pool.acquire(0));
    GGML_ASSERT(pool.finish(0, true) && pool.phase(0) == SlotPoolState::FREE);
    GGML_ASSERT(pool.begin(0) && pool.finish(0) && pool.phase(0) == SlotPoolState::VALID);
    GGML_ASSERT(pool.acquire(0) && pool.acquire(0) && pool.release(0) && !pool.begin(0));
    GGML_ASSERT(pool.release(0) && !pool.release(0));
    GGML_ASSERT(pool.anchor(0, true) && !pool.begin(0) && pool.anchor(0, false));
    Events ops;
    {
        EventFenceDomain<Events> domain(ops, 2);
        auto submit = [&](size_t i) {
            domain.submit(i, [&] { ops.log += 'S'; }, [&] { ops.log += 'O'; });
        };
        submit(0);
        GGML_ASSERT(ops.log == "SRWOFUN");
        domain.readers_done();
        submit(1);
        GGML_ASSERT(ops.log == "SRWOFUNDSRWTOFUN");
        ops.log.clear();
        submit(0);
        GGML_ASSERT(ops.log == "HSRWTOFUN" && domain.in_flight() == 2);
        domain.drain_on_cancel();
        GGML_ASSERT(domain.in_flight() == 0 && ops.log == "HSRWTOFUNBHH");
        for (int epoch = 0; epoch < 32; ++epoch) {
            submit(epoch % 2);
            domain.drain_on_relayout();
            GGML_ASSERT(pool.begin(0) && pool.finish(0));
            map[epoch % 2] = epoch;
            GGML_ASSERT(pool.bank == bank && pool.bind_map(0, map));
            GGML_ASSERT(domain.in_flight() == 0 && domain.extra_kv_bytes == 0);
        }
        submit(1);
    }
    GGML_ASSERT(ops.log.back() == 'H');
}
