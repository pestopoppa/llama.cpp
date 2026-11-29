#ifndef GGML_CPU_PROF_RETAIN_H
#define GGML_CPU_PROF_RETAIN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define GGML_CPU_PROF_BASES 4

enum ggml_cpu_prof_encoding {
    GGML_CPU_PROF_RAW,
    GGML_CPU_PROF_ZERO_RLE,
    GGML_CPU_PROF_XOR_RLE,
};

struct ggml_cpu_prof_topology {
    uint64_t key;
    int n_nodes;
    enum ggml_cpu_prof_encoding kind;
    size_t raw_size;
    size_t offset;
    size_t size;
    size_t basis;
};

struct ggml_cpu_prof_basis {
    unsigned char * bytes;
    size_t record;
    size_t used;
};

struct ggml_cpu_prof_archive {
    struct ggml_cpu_prof_topology * records;
    unsigned char * arena;
    size_t count, records_cap;
    size_t used, arena_cap;
    size_t basis_tick, basis_size;
    struct ggml_cpu_prof_basis bases[GGML_CPU_PROF_BASES];
};

static void ggml_cpu_prof_archive_free(struct ggml_cpu_prof_archive * archive) {
    for (size_t i = 0; i < GGML_CPU_PROF_BASES; ++i) {
        free(archive->bases[i].bytes);
    }
    free(archive->records);
    free(archive->arena);
    memset(archive, 0, sizeof(*archive));
}

static bool ggml_cpu_prof_archive_init(struct ggml_cpu_prof_archive * archive, size_t budget,
                                       size_t records_cap, size_t basis_size) {
    if (!records_cap || records_cap >= budget / sizeof(*archive->records)) {
        return false;
    }
    archive->arena_cap = budget - records_cap * sizeof(*archive->records);
    archive->records_cap = records_cap;
    archive->basis_size = basis_size;
    archive->records = malloc(records_cap * sizeof(*archive->records));
    archive->arena = malloc(archive->arena_cap);
    if (!archive->records || !archive->arena) {
        ggml_cpu_prof_archive_free(archive);
        return false;
    }
    return true;
}

static unsigned char ggml_cpu_prof_xor(const unsigned char * data, const unsigned char * basis, size_t i) {
    return data[i] ^ (basis ? basis[i] : 0);
}

static bool ggml_cpu_prof_three_zeros(const unsigned char * data, const unsigned char * basis,
                                     size_t pos, size_t size) {
    return size - pos >= 3 && !ggml_cpu_prof_xor(data, basis, pos) &&
        !ggml_cpu_prof_xor(data, basis, pos + 1) && !ggml_cpu_prof_xor(data, basis, pos + 2);
}

// The high bit selects zero runs. Low bits give the length minus one.
static size_t ggml_cpu_prof_rle(const unsigned char * data, const unsigned char * basis,
                               size_t size, unsigned char * out, size_t limit) {
    size_t read = 0, written = 0;
    while (read < size) {
        const bool zeros = ggml_cpu_prof_three_zeros(data, basis, read, size);
        size_t run = 1;
        while (run < 128 && run < size - read) {
            const size_t at = read + run;
            if (zeros ? ggml_cpu_prof_xor(data, basis, at) != 0
                      : ggml_cpu_prof_three_zeros(data, basis, at, size)) {
                break;
            }
            ++run;
        }
        const size_t needed = 1 + (zeros ? 0 : run);
        if (needed > limit - written) {
            return SIZE_MAX;
        }
        if (out) {
            out[written] = (unsigned char)((zeros ? 128 : 0) | (run - 1));
            if (!zeros) {
                for (size_t i = 0; i < run; ++i) {
                    out[written + 1 + i] = ggml_cpu_prof_xor(data, basis, read + i);
                }
            }
        }
        written += needed;
        read += run;
    }
    return written;
}

static const char * ggml_cpu_prof_archive_add(struct ggml_cpu_prof_archive * archive, uint64_t key,
                                             int n_nodes, const unsigned char * data, size_t bytes) {
    if (archive->count == archive->records_cap) {
        return "retained_topology_cap";
    }
    struct ggml_cpu_prof_topology rec = {
        key, n_nodes, GGML_CPU_PROF_RAW, bytes, archive->used, bytes, SIZE_MAX,
    };
    const size_t standalone = ggml_cpu_prof_rle(data, NULL, bytes, NULL, bytes);
    if (standalone < rec.size) {
        rec.kind = GGML_CPU_PROF_ZERO_RLE;
        rec.size = standalone;
    }

    struct ggml_cpu_prof_basis * basis = NULL;
    struct ggml_cpu_prof_basis * oldest = &archive->bases[0];
    for (size_t i = 0; i < GGML_CPU_PROF_BASES; ++i) {
        struct ggml_cpu_prof_basis * candidate = &archive->bases[i];
        if (candidate->used < oldest->used) {
            oldest = candidate;
        }
        if (!candidate->bytes || !rec.size) {
            continue;
        }
        const struct ggml_cpu_prof_topology * base = &archive->records[candidate->record];
        if (base->raw_size == bytes && base->n_nodes == n_nodes) {
            const size_t delta = ggml_cpu_prof_rle(data, candidate->bytes, bytes, NULL, rec.size - 1);
            if (delta < rec.size) {
                rec.kind = GGML_CPU_PROF_XOR_RLE;
                rec.size = delta;
                rec.basis = candidate->record;
                basis = candidate;
            }
        }
    }
    if (rec.size > archive->arena_cap - archive->used) {
        return "retained_topology_cap";
    }
    unsigned char * dst = archive->arena + rec.offset;
    if (rec.kind == GGML_CPU_PROF_RAW) {
        memcpy(dst, data, bytes);
    } else if (ggml_cpu_prof_rle(data, basis ? basis->bytes : NULL, bytes, dst, rec.size) != rec.size) {
        return "topology_encode_invalid";
    }
    const bool cache_standalone = !basis && bytes && bytes <= archive->basis_size;
    if (cache_standalone && !oldest->bytes) {
        oldest->bytes = malloc(archive->basis_size);
        if (!oldest->bytes) {
            return "topology_basis_allocation";
        }
    }

    archive->records[archive->count] = rec;
    if (cache_standalone) {
        memcpy(oldest->bytes, data, bytes);
        oldest->record = archive->count;
        oldest->used = ++archive->basis_tick;
    } else if (basis) {
        basis->used = ++archive->basis_tick;
    }
    archive->count++;
    archive->used += rec.size;
    return NULL;
}

struct ggml_cpu_prof_cursor {
    const unsigned char * next;
    size_t left;
    size_t run;
    bool zeros;
    bool compressed;
};

struct ggml_cpu_prof_topology_reader {
    struct ggml_cpu_prof_cursor data, base;
    size_t remaining;
    bool has_base;
};

static bool ggml_cpu_prof_archive_cursor(const struct ggml_cpu_prof_archive * archive,
                                        const struct ggml_cpu_prof_topology * record,
                                        struct ggml_cpu_prof_cursor * cursor) {
    if (record->offset > archive->used || record->size > archive->used - record->offset ||
        (record->kind == GGML_CPU_PROF_RAW && record->size != record->raw_size)) {
        return false;
    }
    *cursor = (struct ggml_cpu_prof_cursor){
        .next = archive->arena + record->offset,
        .left = record->size,
        .compressed = record->kind != GGML_CPU_PROF_RAW,
    };
    return true;
}

static bool ggml_cpu_prof_archive_open(const struct ggml_cpu_prof_archive * archive, size_t index,
                                      struct ggml_cpu_prof_topology_reader * reader) {
    if (index >= archive->count) {
        return false;
    }
    const struct ggml_cpu_prof_topology * record = &archive->records[index];
    *reader = (struct ggml_cpu_prof_topology_reader){ .remaining = record->raw_size };
    if (!ggml_cpu_prof_archive_cursor(archive, record, &reader->data)) {
        return false;
    }
    switch (record->kind) {
        case GGML_CPU_PROF_RAW:
        case GGML_CPU_PROF_ZERO_RLE:
            return record->basis == SIZE_MAX;
        case GGML_CPU_PROF_XOR_RLE: {
            if (record->basis >= index) {
                return false;
            }
            const struct ggml_cpu_prof_topology * base = &archive->records[record->basis];
            reader->has_base = true;
            return base->basis == SIZE_MAX && base->raw_size == record->raw_size &&
                base->n_nodes == record->n_nodes &&
                (base->kind == GGML_CPU_PROF_RAW || base->kind == GGML_CPU_PROF_ZERO_RLE) &&
                ggml_cpu_prof_archive_cursor(archive, base, &reader->base);
        }
    }
    return false;
}

static bool ggml_cpu_prof_cursor_read(struct ggml_cpu_prof_cursor * cursor, unsigned char * dst,
                                     size_t size, bool xor_into) {
    while (size) {
        if (!cursor->run) {
            if (!cursor->left) {
                return false;
            }
            if (cursor->compressed) {
                const unsigned char header = *cursor->next++;
                cursor->left--;
                cursor->run = (header & 127) + 1;
                cursor->zeros = (header & 128) != 0;
            } else {
                cursor->run = cursor->left;
            }
            if (!cursor->zeros && cursor->run > cursor->left) {
                return false;
            }
        }
        const size_t n = size < cursor->run ? size : cursor->run;
        if (cursor->zeros) {
            if (!xor_into) {
                memset(dst, 0, n);
            }
        } else {
            if (xor_into) {
                for (size_t i = 0; i < n; ++i) {
                    dst[i] ^= cursor->next[i];
                }
            } else {
                memcpy(dst, cursor->next, n);
            }
            cursor->next += n;
            cursor->left -= n;
        }
        cursor->run -= n;
        dst += n;
        size -= n;
    }
    return true;
}

static bool ggml_cpu_prof_archive_read(struct ggml_cpu_prof_topology_reader * reader,
                                      unsigned char * dst, size_t size) {
    if (size > reader->remaining || !ggml_cpu_prof_cursor_read(&reader->data, dst, size, false) ||
        (reader->has_base && !ggml_cpu_prof_cursor_read(&reader->base, dst, size, true))) {
        return false;
    }
    reader->remaining -= size;
    return reader->remaining || (!reader->data.left && !reader->data.run &&
                                 !reader->base.left && !reader->base.run);
}

enum ggml_cpu_prof_match {
    GGML_CPU_PROF_NEW,
    GGML_CPU_PROF_EQUAL,
    GGML_CPU_PROF_COLLISION,
    GGML_CPU_PROF_INVALID,
};

static enum ggml_cpu_prof_match ggml_cpu_prof_archive_match(const struct ggml_cpu_prof_archive * archive,
                                                            uint64_t key, int n_nodes,
                                                            const unsigned char * expected, size_t size) {
    for (size_t i = 0; i < archive->count; ++i) {
        const struct ggml_cpu_prof_topology * record = &archive->records[i];
        if (record->key != key) {
            continue;
        }
        if (record->n_nodes != n_nodes || record->raw_size != size) {
            return GGML_CPU_PROF_COLLISION;
        }
        struct ggml_cpu_prof_topology_reader reader;
        if (!ggml_cpu_prof_archive_open(archive, i, &reader)) {
            return GGML_CPU_PROF_INVALID;
        }
        unsigned char block[256];
        for (size_t off = 0; off < size;) {
            const size_t n = size - off < sizeof(block) ? size - off : sizeof(block);
            if (!ggml_cpu_prof_archive_read(&reader, block, n)) {
                return GGML_CPU_PROF_INVALID;
            }
            if (memcmp(block, expected + off, n)) {
                return GGML_CPU_PROF_COLLISION;
            }
            off += n;
        }
        return ggml_cpu_prof_archive_read(&reader, NULL, 0) ? GGML_CPU_PROF_EQUAL : GGML_CPU_PROF_INVALID;
    }
    return GGML_CPU_PROF_NEW;
}

#endif // GGML_CPU_PROF_RETAIN_H
