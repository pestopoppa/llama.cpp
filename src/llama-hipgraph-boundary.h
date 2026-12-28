#pragma once

// Design attribution (MIT): ESPA/LUMI, Copyright (c) 2026 ESPA contributors
// Tundra/Strata, Copyright (c) Niko1221/Strata contributors and Alexey Fateev
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <cstddef>
#include <vector>

namespace llama_hip {

struct SlotPoolState {
    enum Phase { FREE, FILLING, VALID };
    struct Slot {
        Phase phase = FREE;
        size_t refs = 0;
        bool anchor = false;
    };

    explicit SlotPoolState(size_t count, const void * base) : bank(base), slots(count) {}
    bool bind_map(size_t layer, const void * address) {
        if (!address) { return false; }
        if (maps.size() <= layer) { maps.resize(layer + 1); }
        if (!maps[layer]) { maps[layer] = address; }
        return maps[layer] == address;
    }
    bool reclaimable(size_t i) const {
        const Slot & s = slots.at(i);
        return s.phase != FILLING && !s.refs && !s.anchor;
    }
    bool begin(size_t i) {
        if (!reclaimable(i)) { return false; }
        slots[i].phase = FILLING;
        return true;
    }
    bool finish(size_t i, bool cancel = false) {
        if (slots.at(i).phase != FILLING) { return false; }
        slots[i].phase = cancel ? FREE : VALID;
        return true;
    }
    bool acquire(size_t i) {
        if (slots.at(i).phase != VALID) { return false; }
        ++slots[i].refs;
        return true;
    }
    bool release(size_t i) {
        if (!slots.at(i).refs) { return false; }
        --slots[i].refs;
        return true;
    }
    bool anchor(size_t i, bool on) {
        if (slots.at(i).phase != VALID) { return false; }
        slots[i].anchor = on;
        return true;
    }
    Phase phase(size_t i) const { return slots.at(i).phase; }
    const void * const bank;

private:
    std::vector<Slot> slots;
    std::vector<const void *> maps;
};

// The caller holds the ring mutex. Host reuse waits for DMA, device overwrite
// waits for readers, and publication orders all users of the shared table.
template<class Events>
struct EventFenceDomain {
    explicit EventFenceDomain(Events & events, size_t count) : ops(events), busy(count) {}
    EventFenceDomain(const EventFenceDomain &) = delete;
    ~EventFenceDomain() { drain_on_cancel(); }

    template<class Stage, class Upload>
    void submit(size_t i, Stage stage, Upload upload) {
        if (busy.at(i)) {
            ops.wait_host(i);
        } else {
            busy[i] = true;
            ++leases;
        }
        stage();
        ops.last_reader_release(i);
        ops.wait_release(i);
        if (published) { ops.wait_table(); }
        upload();
        ops.device_table_fence();
        published = true;
        ops.upload_ready(i);
        ops.wait_ready(i);
    }
    void readers_done() {
        if (published) { ops.record_readers(); }
    }
    void drain_on_cancel() {
        if (published) { ops.drain_table(); }
        for (size_t i = 0; i < busy.size(); ++i) {
            if (busy[i]) {
                ops.wait_host(i);
                busy[i] = false;
                --leases;
            }
        }
        published = false;
    }
    void drain_on_relayout() { drain_on_cancel(); }
    size_t in_flight() const { return leases; }
    static constexpr size_t extra_kv_bytes = 0;

private:
    Events & ops;
    std::vector<bool> busy;
    size_t leases = 0;
    bool published = false;
};

} // namespace llama_hip
