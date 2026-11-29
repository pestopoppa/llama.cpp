#ifdef NDEBUG
#undef NDEBUG
#endif

#include "cpu-prof-retain.h"

#include <assert.h>
#include <stdio.h>

static void fill(unsigned char * data, size_t size, uint32_t seed) {
    for (size_t i = 0; i < size; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        data[i] = (unsigned char)seed;
    }
}

static bool matches(const struct ggml_cpu_prof_archive * archive, size_t index,
                    const unsigned char * expected, size_t size) {
    struct ggml_cpu_prof_topology_reader reader;
    unsigned char block[160];
    if (!ggml_cpu_prof_archive_open(archive, index, &reader) || reader.remaining != size) {
        return false;
    }
    for (size_t off = 0; off < size;) {
        const size_t n = size - off < sizeof(block) ? size - off : sizeof(block);
        if (!ggml_cpu_prof_archive_read(&reader, block, n) || memcmp(block, expected + off, n)) {
            return false;
        }
        off += n;
    }
    return ggml_cpu_prof_archive_read(&reader, NULL, 0);
}

static void changing_topology(void) {
    enum { bytes = 1 << 20, versions = 80 };
    unsigned char * data = malloc(bytes);
    unsigned char * old = malloc(bytes);
    assert(data && old);
    struct ggml_cpu_prof_archive archive = { 0 };
    assert(ggml_cpu_prof_archive_init(&archive, (size_t) 64 << 20, 256, bytes));
    fill(data, bytes, 1);
    assert(!ggml_cpu_prof_archive_add(&archive, 1, 2000, data, bytes));
    assert(archive.records[0].kind == GGML_CPU_PROF_RAW);
    for (size_t i = 0; i < versions; ++i) {
        data[i * 800] ^= 191;
        assert(!ggml_cpu_prof_archive_add(&archive, i + 2, 2000, data, bytes));
        assert(archive.records[i + 1].kind == GGML_CPU_PROF_XOR_RLE);
        assert(archive.records[i + 1].basis == 0);
        assert(matches(&archive, i + 1, data, bytes));
        if (!i) {
            memcpy(old, data, bytes);
        }
    }
    assert(archive.used < 2 * bytes);
    assert(!matches(&archive, 1, data, bytes));

    // Admit unrelated standalone shapes of distinct sizes and evict the original raw cache entry.
    for (size_t i = 0; i < GGML_CPU_PROF_BASES; ++i) {
        fill(data, bytes - i, (uint32_t) (10 + i));
        assert(!ggml_cpu_prof_archive_add(&archive, 100 + i, 3000 + (int) i, data, bytes - i));
        assert(matches(&archive, versions + 1 + i, data, bytes - i));
    }
    for (size_t i = 0; i < GGML_CPU_PROF_BASES; ++i) {
        assert(archive.bases[i].bytes && archive.bases[i].record != 0);
    }
    assert(matches(&archive, 1, old, bytes));
    assert(ggml_cpu_prof_archive_match(&archive, 2, 2000, old, bytes) == GGML_CPU_PROF_EQUAL);
    old[9] ^= 1;
    assert(ggml_cpu_prof_archive_match(&archive, 2, 2000, old, bytes) == GGML_CPU_PROF_COLLISION);
    old[9] ^= 1;
    assert(ggml_cpu_prof_archive_match(&archive, 2, 2001, old, bytes) == GGML_CPU_PROF_COLLISION);
    assert(ggml_cpu_prof_archive_match(&archive, 999, 2000, old, bytes) == GGML_CPU_PROF_NEW);
    archive.records[1].basis = 1;
    assert(ggml_cpu_prof_archive_match(&archive, 2, 2000, old, bytes) == GGML_CPU_PROF_INVALID);
    assert(!matches(&archive, 1, old, bytes));

    archive.records[1].basis = 0;
    archive.records[1].size--;
    assert(!matches(&archive, 1, old, bytes));
    archive.records[1].size++;
    assert(matches(&archive, 1, old, bytes));
    free(data);
    free(old);
    ggml_cpu_prof_archive_free(&archive);
}

static void cap_and_bad_streams(void) {
    struct ggml_cpu_prof_archive archive = { 0 };
    unsigned char data[512];
    fill(data, sizeof(data), 99);
    const size_t table = 4 * sizeof(*archive.records);
    assert(ggml_cpu_prof_archive_init(&archive, table + sizeof(data), 4, sizeof(data)));
    assert(!ggml_cpu_prof_archive_add(&archive, 1, 1, data, sizeof(data)));
    assert(archive.used == sizeof(data));
    assert(!strcmp(ggml_cpu_prof_archive_add(&archive, 2, 2, data, sizeof(data)), "retained_topology_cap"));
    assert(archive.count == 1 && matches(&archive, 0, data, sizeof(data)));
    ggml_cpu_prof_archive_free(&archive);

    memset(data, 0, sizeof(data));
    assert(ggml_cpu_prof_archive_init(&archive, table + sizeof(data), 4, sizeof(data)));
    for (size_t i = 0; i < 4; ++i) {
        assert(!ggml_cpu_prof_archive_add(&archive, i, (int) i, data, sizeof(data)));
        assert(archive.records[i].kind == GGML_CPU_PROF_ZERO_RLE);
        assert(matches(&archive, i, data, sizeof(data)));
    }
    assert(!strcmp(ggml_cpu_prof_archive_add(&archive, 5, 5, data, sizeof(data)), "retained_topology_cap"));
    archive.arena[archive.records[1].offset] = 127; // Literal length exceeds the retained input.
    assert(!matches(&archive, 1, data, sizeof(data)));
    archive.records[2].offset = SIZE_MAX;
    assert(!matches(&archive, 2, data, sizeof(data)));
    archive.records[3].size++; // Extra input after valid decoded bytes.
    archive.used++;
    assert(!matches(&archive, 3, data, sizeof(data)));
    ggml_cpu_prof_archive_free(&archive);
}

int main(void) {
    changing_topology();
    cap_and_bad_streams();
    puts("cpu profiler retention round-trip, eviction, malformed and capacity checks passed");
    return 0;
}
