// SPDX-License-Identifier: MIT
#pragma once

#include <climits>
#include <cstddef>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define MOE_HD __host__ __device__
#else
#define MOE_HD
#endif

namespace moe_overflow {

constexpr unsigned empty = UINT_MAX;

struct slab {
    const unsigned * resident; // immutable expert IDs until all readers finish
    unsigned * winner;         // reset to empty before each reservation pass
    unsigned slots;

    MOE_HD void reserve(unsigned slot, unsigned expert) const {
        if (slot >= slots || expert == empty) {
            return;
        }
        // A genuine hit outranks any competing route for this slot.
        const unsigned priority = resident[slot] == expert ? 0 : expert + 1;
#if defined(__HIP_DEVICE_COMPILE__)
        atomicMin(winner + slot, priority);
#else
        if (priority < winner[slot]) {
            winner[slot] = priority;
        }
#endif
    }

    MOE_HD bool hit(unsigned slot, unsigned expert) const {
        return slot < slots && winner[slot] == 0 && resident[slot] == expert;
    }
};

// Run after reservations complete, once per expert. Both buffers are expert-major.
template<typename T>
struct address_table {
    slab cache;
    const T * vram;
    const T * mapped;
    const T ** addresses;
    size_t stride;
    unsigned experts;

    MOE_HD bool resolve(unsigned expert, unsigned slot) const {
        if (expert >= experts) {
            return false;
        }
        addresses[expert] = cache.hit(slot, expert) ? vram + size_t(slot) * stride :
                                                     mapped + size_t(expert) * stride;
        return true;
    }

    MOE_HD float routed_sum(const unsigned * routes, const float * weights, unsigned count, size_t i) const {
        float sum = 0;
        for (unsigned j = 0; j < count; ++j) {
            sum += weights[j] * addresses[routes[j]][i];
        }
        return sum;
    }
};

#if defined(__HIPCC__)
// Caller first-touches pages on the GPU-local NPS4 node and unregisters after stream completion.
inline hipError_t map_local_slab(void * host, size_t bytes, void ** mapped) {
    hipError_t err = hipHostRegister(host, bytes, hipHostRegisterMapped);
    if (err == hipSuccess) {
        err = hipHostGetDevicePointer(mapped, host, 0);
        if (err != hipSuccess) {
            hipHostUnregister(host);
        }
    }
    return err;
}
#endif

} // namespace moe_overflow
#undef MOE_HD
