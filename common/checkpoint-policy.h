#pragma once

#include "common.h"

#include <cstddef>
#include <exception>
#include <limits>

// A restore may already have mutated one of the memories when the other fails.
template<class Load, class Reset>
bool common_checkpoint_try_restore(Load load, Reset reset) {
    bool ok = false;
    try {
        ok = load();
    } catch (const std::exception &) {
        ok = false;
    }
    if (!ok) {
        reset();
    }
    return ok;
}

// Target and draft must restart together if either refuses the cut.
template<class CutTarget, class CutDraft, class Reset>
bool common_checkpoint_try_rollback(CutTarget target, CutDraft draft, Reset reset) {
    if (target() && draft()) {
        return true;
    }
    reset();
    return false;
}

struct common_checkpoint_bytes {
    size_t live = 0;
    size_t retained = 0;
    size_t in_flight = 0;

    static size_t add(size_t a, size_t b) {
        return b > std::numeric_limits<size_t>::max() - a ? std::numeric_limits<size_t>::max() : a + b;
    }

    bool fits(size_t limit) const {
        if (limit == 0) {
            return true;
        }
        return live <= limit && retained <= limit - live && in_flight <= limit - live - retained;
    }
};

// Required anchors may exceed the optional admission budget; no eviction is implied.
inline bool common_checkpoint_admit(size_t limit, const common_checkpoint_bytes & bytes,
                                    bool pinned, bool prefix_anchor, bool snapslot) {
    return pinned || prefix_anchor || snapslot || bytes.fits(limit);
}

inline bool common_checkpoint_required(size_t index, bool pinned, bool snapslot) {
    return index == 0 || pinned || snapslot;
}

// Weak ownership counts erased checkpoints still retained by forks or pending writers.
struct common_checkpoint_allocations {
    struct entry {
        std::weak_ptr<uint8_t[]> owner;
        size_t capacity;
    };
    std::vector<entry> entries;

    void observe(const common_state_data & data) {
        if (!data.capacity()) {
            return;
        }
        const auto owner = data.allocation();
        for (const auto & e : entries) {
            if (!e.owner.owner_before(owner) && !owner.owner_before(e.owner)) {
                return;
            }
        }
        entries.push_back({ owner, data.capacity() });
    }

    size_t allocated() {
        size_t bytes = 0;
        for (auto it = entries.begin(); it != entries.end();) {
            if (it->owner.expired()) {
                it = entries.erase(it);
            } else {
                bytes = common_checkpoint_bytes::add(bytes, it->capacity);
                ++it;
            }
        }
        return bytes;
    }
};
