#pragma once

// KPF-STAGED-DISK-CONVERSATION-1: two-phase bounded staged disk persistence of a conversation (POSIX only).
//
//   capture : under a slot ownership guard, copy target / checkpoint / draft bytes into a budgeted staged buffer
//   publish : stream it in bounded chunks to "<target>.staged.<nonce>.tmp", yield_cb() between chunks,
//             then fsync + atomic rename() onto <target>; any failure unlinks the temp and leaves <target> alone
//   load    : validate header, identity, bounds and checksums before the caller sees (or applies) any byte
//
// Self-contained on purpose (no llama dependency). CRC32C detects corruption, it does not authenticate.
// Header integers are stored in native byte order.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <exception>
#include <new>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace staged_disk {

static constexpr char     MAGIC[8]    = { 'K', 'P', 'F', 'S', 'T', 'G', 'D', '1' };
static constexpr uint32_t VERSION     = 1;
static constexpr size_t   HEADER_SIZE = 80;
static constexpr size_t   N_SECTIONS  = 3;

enum section_id { SECTION_TARGET = 0, SECTION_CKPT = 1, SECTION_DRAFT = 2 };

enum class status {
    ok, busy, capture_failed, queue_cap, no_space, cancelled, io_error,
    bad_header, bad_version, wrong_model, wrong_geometry, bad_bounds, bad_checksum, unsupported,
};

inline const char * status_str(status s) {
    switch (s) {
        case status::ok:             return "ok";
        case status::busy:           return "slot is owned by another staged operation";
        case status::capture_failed: return "state capture failed";
        case status::queue_cap:      return "staged queue byte cap exceeded";
        case status::no_space:       return "not enough free disk space";
        case status::cancelled:      return "cancelled";
        case status::io_error:       return "I/O error";
        case status::bad_header:     return "invalid header";
        case status::bad_version:    return "unsupported schema version";
        case status::wrong_model:    return "model identity mismatch";
        case status::wrong_geometry: return "context geometry mismatch";
        case status::bad_bounds:     return "invalid section bounds";
        case status::bad_checksum:   return "payload checksum mismatch";
        case status::unsupported:    return "not supported on this platform";
    }
    return "unknown";
}

// CRC32C (Castagnoli), slicing-by-8; pass the previous result to continue a stream
inline uint32_t crc32c(uint32_t crc, const void * data, size_t n) {
    struct tables {
        uint32_t t[8][256];
        tables() {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) {
                    c = (c >> 1) ^ ((c & 1) ? 0x82f63b78u : 0);
                }
                t[0][i] = c;
            }
            for (uint32_t i = 0; i < 256; ++i) {
                for (int s = 1; s < 8; ++s) {
                    t[s][i] = (t[s-1][i] >> 8) ^ t[0][t[s-1][i] & 0xff];
                }
            }
        }
    };
    static const tables T;
    const uint8_t * p = static_cast<const uint8_t *>(data);
    crc = ~crc;
    while (n >= 8) {
        uint32_t lo, hi;
        std::memcpy(&lo, p,     4);
        std::memcpy(&hi, p + 4, 4);
        lo ^= crc;
        crc = T.t[7][lo & 0xff] ^ T.t[6][(lo >> 8) & 0xff] ^ T.t[5][(lo >> 16) & 0xff] ^ T.t[4][lo >> 24] ^
              T.t[3][hi & 0xff] ^ T.t[2][(hi >> 8) & 0xff] ^ T.t[1][(hi >> 16) & 0xff] ^ T.t[0][hi >> 24];
        p += 8;
        n -= 8;
    }
    while (n--) {
        crc = (crc >> 8) ^ T.t[0][(crc ^ *p++) & 0xff];
    }
    return ~crc;
}

// FNV-1a 64, for the model / geometry identity strings
inline uint64_t hash64(const std::string & s) {
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char c : s) {
        h = (h ^ c) * 1099511628211ULL;
    }
    return h;
}

struct identity {
    uint64_t model_id_hash = 0;
    uint64_t geometry_hash = 0;
    int32_t  slot_id       = 0; // informational: restoring into another slot is allowed
    uint64_t generation    = 0; // ownership token of the captured slot content
};

struct config {
    size_t chunk_bytes      = size_t(4)   << 20;
    size_t max_queue_bytes  = size_t(4)   << 30; // staged payload bytes held in RAM at once
    size_t free_floor_bytes = size_t(1)   << 30; // free space that must remain on the volume
    bool   sync_each_chunk  = true;              // bounds each stall to one chunk instead of one large fsync

    std::function<void()> yield_cb;     // called between chunks
    std::function<bool()> cancel;       // true = abandon
    std::function<uint64_t(const std::string & dir)>      free_space; // default: statvfs
    std::function<long(int fd, const void * p, size_t n)> write_fn;   // default: write(2); fault injection
};

// accounting for staged bytes; a lease returns its bytes on destruction
class budget {
public:
    class lease {
    public:
        lease() = default;
        lease(lease && o) noexcept { *this = std::move(o); }
        lease & operator=(lease && o) noexcept {
            if (this != &o) {
                release();
                owner = o.owner; bytes = o.bytes;
                o.owner = nullptr; o.bytes = 0;
            }
            return *this;
        }
        ~lease() { release(); }

        bool resize(budget & b, size_t n, size_t cap) {
            std::lock_guard<std::mutex> lock(b.mutex);
            const size_t others = b.used - (owner ? bytes : 0);
            if (n > cap || others > cap - n) {
                return false;
            }
            b.used = others + n;
            owner  = &b;
            bytes  = n;
            return true;
        }

    private:
        void release() {
            if (owner) {
                std::lock_guard<std::mutex> lock(owner->mutex);
                owner->used -= bytes;
                owner = nullptr;
                bytes = 0;
            }
        }
        budget * owner = nullptr;
        size_t   bytes = 0;
    };

    size_t in_use() const {
        std::lock_guard<std::mutex> lock(mutex);
        return used;
    }

private:
    mutable std::mutex mutex;
    size_t used = 0;
};

// which slots are currently being captured
class ownership {
public:
    class guard {
    public:
        guard(ownership & o, int32_t slot) : o(o), slot(slot) {
            std::lock_guard<std::mutex> lock(o.mutex);
            held = o.slots.insert(slot).second;
        }
        ~guard() {
            if (held) {
                std::lock_guard<std::mutex> lock(o.mutex);
                o.slots.erase(slot);
            }
        }
        guard(const guard &) = delete;
        guard & operator=(const guard &) = delete;
        explicit operator bool() const { return held; }

    private:
        ownership & o;
        int32_t slot;
        bool held = false;
    };

private:
    std::mutex mutex;
    std::set<int32_t> slots;
};

struct snapshot {
    identity id;
    std::vector<uint8_t> sections[N_SECTIONS];
    budget::lease lease;

    size_t size() const { return sections[0].size() + sections[1].size() + sections[2].size(); }
};

#ifndef _WIN32

inline std::string dir_of(const std::string & path) {
    const size_t pos = path.find_last_of('/');
    return pos == std::string::npos ? std::string(".") : pos == 0 ? std::string("/") : path.substr(0, pos);
}

// false when the volume cannot take `need` more bytes and still keep the floor free (or cannot be queried)
inline bool has_space(const config & cfg, const std::string & path, size_t need) {
    const std::string dir = dir_of(path);
    uint64_t avail = 0;
    if (cfg.free_space) {
        avail = cfg.free_space(dir);
    } else {
        struct statvfs st;
        if (statvfs(dir.c_str(), &st) != 0) {
            return false;
        }
        avail = (uint64_t) st.f_bavail * st.f_frsize;
    }
    return avail >= cfg.free_floor_bytes && avail - cfg.free_floor_bytes >= need;
}

// Phase 1. `estimate` is reserved before `fill` allocates anything; the actual size is re-checked afterwards.
inline status capture(const config & cfg, budget & b, ownership & own, const identity & id, const std::string & path,
        size_t estimate, const std::function<bool(snapshot &)> & fill, snapshot & out) {
    ownership::guard guard(own, id.slot_id);
    if (!guard) {
        return status::busy;
    }
    snapshot snap;
    snap.id = id;
    if (!snap.lease.resize(b, estimate, cfg.max_queue_bytes)) {
        return status::queue_cap;
    }
    if (!has_space(cfg, path, HEADER_SIZE + estimate)) {
        return status::no_space;
    }
    try {
        if (!fill(snap)) {
            return status::capture_failed;
        }
    } catch (const std::exception &) {
        return status::capture_failed;
    }
    if (!snap.lease.resize(b, snap.size(), cfg.max_queue_bytes)) {
        return status::queue_cap;
    }
    out = std::move(snap);
    return status::ok;
}

namespace detail {

struct temp_file {
    std::string path;
    int fd = -1;
    bool committed = false;

    ~temp_file() {
        if (fd >= 0) {
            ::close(fd);
            if (!committed) {
                ::unlink(path.c_str());
            }
        }
    }
};

inline void encode_header(uint8_t (&h)[HEADER_SIZE], const identity & id, const uint64_t (&len)[N_SECTIONS], uint32_t payload_crc) {
    size_t off = 0;
    auto put = [&](const void * p, size_t n) { std::memcpy(h + off, p, n); off += n; };
    const uint32_t version  = VERSION;
    const uint32_t hsize    = HEADER_SIZE;
    const uint32_t reserved = 0;
    put(MAGIC, 8);                           //  0
    put(&version, 4);                        //  8
    put(&hsize, 4);                          // 12
    put(&id.model_id_hash, 8);               // 16
    put(&id.geometry_hash, 8);               // 24
    put(&id.slot_id, 4);                     // 32
    put(&reserved, 4);                       // 36
    put(&id.generation, 8);                  // 40
    put(len, 8 * N_SECTIONS);                // 48
    put(&payload_crc, 4);                    // 72
    const uint32_t hcrc = crc32c(0, h, off);
    put(&hcrc, 4);                           // 76
}

inline bool write_all(const config & cfg, int fd, const uint8_t * p, size_t n, int & err) {
    while (n > 0) {
        errno = 0;
        const long w = cfg.write_fn ? cfg.write_fn(fd, p, n) : (long) ::write(fd, p, n);
        if (w < 0 && errno == EINTR) {
            continue;
        }
        if (w <= 0) {
            err = errno ? errno : ENOSPC;
            return false;
        }
        p += w;
        n -= (size_t) w;
    }
    return true;
}

inline status errno_status(int err) {
    return err == ENOSPC || err == EDQUOT || err == EFBIG ? status::no_space : status::io_error;
}

inline status publish(const config & cfg, const snapshot & snap, const std::string & path, size_t & n_written) {
    static std::atomic<uint64_t> counter { 0 };

    temp_file tmp;
    for (int attempt = 0; attempt < 16 && tmp.fd < 0; ++attempt) {
        tmp.path = path + ".staged." + std::to_string(getpid()) + "-" + std::to_string(counter++) + ".tmp";
        tmp.fd = ::open(tmp.path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (tmp.fd < 0 && errno != EEXIST) {
            return errno_status(errno);
        }
    }
    if (tmp.fd < 0) {
        return status::io_error;
    }

    int err = 0;
    uint8_t header[HEADER_SIZE] = { 0 }; // zero magic until the payload is complete
    if (!write_all(cfg, tmp.fd, header, HEADER_SIZE, err)) {
        return errno_status(err);
    }

    const size_t chunk = std::max<size_t>(cfg.chunk_bytes, 1);
    uint64_t len[N_SECTIONS];
    uint32_t crc  = 0;
    size_t   done = 0;
    size_t   sec  = 0; // section / offset cursor: a chunk may span sections
    size_t   off  = 0;
    for (size_t i = 0; i < N_SECTIONS; ++i) {
        len[i] = snap.sections[i].size();
    }
    const size_t total = snap.size();

    while (done < total) {
        if (cfg.cancel && cfg.cancel()) {
            return status::cancelled;
        }
        size_t room = std::min(chunk, total - done);
        if (!has_space(cfg, path, room)) {
            return status::no_space;
        }
        while (room > 0) {
            while (off == snap.sections[sec].size()) {
                sec++;
                off = 0;
            }
            const size_t n = std::min(room, snap.sections[sec].size() - off);
            const uint8_t * p = snap.sections[sec].data() + off;
            crc = crc32c(crc, p, n);
            if (!write_all(cfg, tmp.fd, p, n, err)) {
                return errno_status(err);
            }
            off  += n;
            done += n;
            room -= n;
        }
        if (cfg.sync_each_chunk && ::fdatasync(tmp.fd) != 0) {
            return errno_status(errno);
        }
        if (cfg.yield_cb) {
            cfg.yield_cb();
        }
    }

    encode_header(header, snap.id, len, crc);
    if (::pwrite(tmp.fd, header, HEADER_SIZE, 0) != (ssize_t) HEADER_SIZE || ::fsync(tmp.fd) != 0) {
        return errno_status(errno);
    }
    // last chance: a cancel raised during the final yield / fsync must not replace the committed snapshot
    if (cfg.cancel && cfg.cancel()) {
        return status::cancelled;
    }
    if (::rename(tmp.path.c_str(), path.c_str()) != 0) {
        return errno_status(errno);
    }
    tmp.committed = true;

    // best effort: the rename is already visible, a failure here only weakens power-loss durability
    const int dfd = ::open(dir_of(path).c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void) ::fsync(dfd);
        ::close(dfd);
    }

    n_written = HEADER_SIZE + total;
    return status::ok;
}

inline bool read_all(int fd, uint8_t * p, size_t n) {
    while (n > 0) {
        const ssize_t r = ::read(fd, p, n);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            return false;
        }
        p += r;
        n -= (size_t) r;
    }
    return true;
}

} // namespace detail

// Phase 2. Consumes the snapshot (its buffer and budget lease are released on return). Never throws:
// an exception from a hook becomes io_error after the temp file has been unlinked.
inline status publish(const config & cfg, snapshot && snap, const std::string & path, size_t & n_written) {
    n_written = 0;
    const snapshot local = std::move(snap);
    try {
        return detail::publish(cfg, local, path, n_written);
    } catch (const std::exception &) {
        return status::io_error;
    }
}

// Restore side. `out` is only written on status::ok.
inline status load(const std::string & path, const identity & expect, size_t max_bytes, snapshot & out) {
    struct fd_guard {
        int fd;
        ~fd_guard() { if (fd >= 0) { ::close(fd); } }
    } f { ::open(path.c_str(), O_RDONLY | O_CLOEXEC) };

    struct stat st;
    if (f.fd < 0 || ::fstat(f.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        return status::io_error;
    }
    uint8_t h[HEADER_SIZE];
    if ((uint64_t) st.st_size < HEADER_SIZE || !detail::read_all(f.fd, h, HEADER_SIZE) || std::memcmp(h, MAGIC, 8) != 0) {
        return status::bad_header;
    }
    uint32_t version, hsize, payload_crc, header_crc;
    std::memcpy(&version,     h +  8, 4);
    std::memcpy(&hsize,       h + 12, 4);
    std::memcpy(&payload_crc, h + 72, 4);
    std::memcpy(&header_crc,  h + 76, 4);
    if (version != VERSION) {
        return status::bad_version;
    }
    if (hsize != HEADER_SIZE || header_crc != crc32c(0, h, 76)) {
        return status::bad_header;
    }
    snapshot snap;
    std::memcpy(&snap.id.model_id_hash, h + 16, 8);
    std::memcpy(&snap.id.geometry_hash, h + 24, 8);
    std::memcpy(&snap.id.slot_id,       h + 32, 4);
    std::memcpy(&snap.id.generation,    h + 40, 8);
    if (snap.id.model_id_hash != expect.model_id_hash) {
        return status::wrong_model;
    }
    if (snap.id.geometry_hash != expect.geometry_hash) {
        return status::wrong_geometry;
    }
    uint64_t len[N_SECTIONS];
    std::memcpy(len, h + 48, sizeof(len));
    const uint64_t payload = (uint64_t) st.st_size - HEADER_SIZE;
    uint64_t left = payload;
    for (size_t i = 0; i < N_SECTIONS; ++i) {
        if (len[i] > left) {
            return status::bad_bounds;
        }
        left -= len[i];
    }
    if (left != 0 || payload > max_bytes) {
        return status::bad_bounds;
    }
    uint32_t crc = 0;
    try {
        for (size_t i = 0; i < N_SECTIONS; ++i) {
            snap.sections[i].resize(len[i]);
            if (!detail::read_all(f.fd, snap.sections[i].data(), len[i])) {
                return status::io_error;
            }
            crc = crc32c(crc, snap.sections[i].data(), len[i]);
        }
    } catch (const std::bad_alloc &) {
        return status::io_error;
    }
    if (crc != payload_crc) {
        return status::bad_checksum;
    }
    out = std::move(snap);
    return status::ok;
}

#else // _WIN32

inline status capture(const config &, budget &, ownership &, const identity &, const std::string &,
        size_t, const std::function<bool(snapshot &)> &, snapshot &) { return status::unsupported; }
inline status publish(const config &, snapshot &&, const std::string &, size_t & n) { n = 0; return status::unsupported; }
inline status load(const std::string &, const identity &, size_t, snapshot &) { return status::unsupported; }

#endif

} // namespace staged_disk
