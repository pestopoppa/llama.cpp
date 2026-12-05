#pragma once

// OPT-203 (W49-3): env-gated fast host copy for large sequence-state checkpoints
// (recurrent GDN / Mamba-2 s_l + r_l rows, llama_state_seq_get_data / set_data).
//
// LLAMA_RECURRENT_FAST_CHECKPOINT=1 (default OFF): when the host<->host transfers of one
// state_seq_{get,set}_data call total >= LLAMA_FAST_CKPT_MIN_TOTAL (well above the LLC), the
// large chunks are copied with non-temporal (streaming) stores. That skips the read-for-ownership
// of every destination line and the cache pollution of a buffer that is not read again soon.
// The copy is plain loads + stores of the same bytes, so the result is byte-identical to memcpy.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define LLAMA_FAST_CKPT_HAVE_NT 1
#endif

// below this per-call total the data mostly stays cache-resident and regular stores win
static constexpr size_t LLAMA_FAST_CKPT_MIN_TOTAL = 48u << 20;
// per-chunk minimum for streaming stores (small chunks are not worth the sfence / head-tail)
static constexpr size_t LLAMA_FAST_CKPT_MIN_CHUNK = 256u << 10;

static inline bool llama_recurrent_fast_checkpoint_enabled() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = std::getenv("LLAMA_RECURRENT_FAST_CHECKPOINT");
        v = (e == nullptr || strcmp(e, "0") != 0) ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

// byte-identical to memcpy(dst, src, n); the caller issues llama_fast_copy_fence() after a batch
static inline void llama_fast_copy_nt(void * dst, const void * src, size_t n) {
#ifdef LLAMA_FAST_CKPT_HAVE_NT
    uint8_t       * d = (uint8_t *) dst;
    const uint8_t * s = (const uint8_t *) src;

    // align the destination to 16 bytes with a regular copy
    const size_t head = (size_t) ((16 - ((uintptr_t) d & 15)) & 15);
    if (head >= n) {
        memcpy(d, s, n);
        return;
    }
    if (head) {
        memcpy(d, s, head);
        d += head; s += head; n -= head;
    }

    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m128i a = _mm_loadu_si128((const __m128i *) (s + i));
        const __m128i b = _mm_loadu_si128((const __m128i *) (s + i + 16));
        const __m128i c = _mm_loadu_si128((const __m128i *) (s + i + 32));
        const __m128i e = _mm_loadu_si128((const __m128i *) (s + i + 48));
        _mm_stream_si128((__m128i *) (d + i),      a);
        _mm_stream_si128((__m128i *) (d + i + 16), b);
        _mm_stream_si128((__m128i *) (d + i + 32), c);
        _mm_stream_si128((__m128i *) (d + i + 48), e);
    }
    if (i < n) {
        memcpy(d + i, s + i, n - i);
    }
#else
    memcpy(dst, src, n);
#endif
}

static inline void llama_fast_copy_fence() {
#ifdef LLAMA_FAST_CKPT_HAVE_NT
    _mm_sfence();
#endif
}
