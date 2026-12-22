/* table_copy.cpp -- see table_copy.h. */
#include "table_copy.h"

#include "../rad_internal.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace rad {

int table_copy_check(const uint8_t* src, int64_t n, const uint8_t* buf, std::string* why) {
    if (!why || !src || !buf || n <= 0) return RAD_E_INVAL;
    const int64_t probe = std::min<int64_t>(n, 4096);
    bool same = std::memcmp(buf, src, (size_t)probe) == 0 &&
                std::memcmp(buf + n - probe, src + n - probe, (size_t)probe) == 0;
    for (int64_t o = 0; same && o + 4096 <= n; o += std::max<int64_t>(n / 64, 4096))
        same = std::memcmp(buf + o, src + o, 4096) == 0;
    if (!same) {
        *why = "the copy does not match the container's mapping";
        return RAD_E_IO;
    }
    return RAD_OK;
}

std::vector<TableSpan> table_copy_spans(int64_t n, int nt, int64_t align) {
    std::vector<TableSpan> v;
    if (n <= 0 || nt < 1 || align < 1) return v;
    const int64_t span = ((n + nt - 1) / nt + align - 1) / align * align;
    for (int i = 0; i < nt; ++i) {
        const int64_t lo = (int64_t)i * span, hi = std::min(n, lo + span);
        if (lo >= hi) break;
        v.push_back({lo, hi});
    }
    return v;
}

bool table_copy_keep_cache(int64_t n, int64_t mem_total, const char* env) {
    if (!env || env[0] != '1' || env[1]) return false;
    return mem_total > 0 && n <= mem_total / 2;
}

int64_t table_copy_resident(const uint8_t* src, int64_t n) {
    const long pg = ::sysconf(_SC_PAGESIZE);
    if (!src || n <= 0 || pg <= 0) return -1;
    const uintptr_t a = (uintptr_t)src & ~(uintptr_t)(pg - 1);
    const size_t len = (size_t)n + ((uintptr_t)src - a);
    std::vector<unsigned char> v((len + pg - 1) / pg);
    if (::mincore((void*)a, len, v.data()) != 0) return -1;
    int64_t pages = 0;
    for (unsigned char c : v) pages += c & 1;
    return std::min<int64_t>(n, pages * pg);
}

static int64_t mem_total_bytes() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128];
    long long kb = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemTotal: %lld kB", &kb) == 1) break;
    std::fclose(f);
    return (int64_t)kb * 1024;
}

int table_copy_fill(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    uint8_t* buf, std::string* why, TableCopyStats* stats) {
    if (!why || !src || !buf || n <= 0) return RAD_E_INVAL;
    const int64_t huge = (int64_t)2 << 20;
    const auto t0 = std::chrono::steady_clock::now();

    /* One reader per hardware thread up to 16, each reading its own contiguous span in 64 MiB
     * pieces: a drive serves 16 queued reads at full rate, and spans keep each reader
     * sequential.
     *
     * The container's pages are dropped behind each piece, for the reason RadFile::drop_range
     * gives: a buffered read of more than fits in memory builds reclaim pressure that slows the
     * read itself. RADIANCE_TABLE_KEEP_CACHE=1 keeps them instead when the table fits in memory
     * twice, so the next start of the model may copy part of it from memory rather than reading
     * the drive again. How much is still cached by then depends on the host's other memory use
     * (14-57% of a 47.68 GiB table at the next start, on a 216 GiB host), so it is not the
     * default. */
    const int nt = (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    const int64_t piece = (int64_t)64 << 20;
    const char* env = std::getenv("RADIANCE_TABLE_KEEP_CACHE");
    if (env && *env && std::strcmp(env, "0") != 0 && std::strcmp(env, "1") != 0)
        RAD_WARN("placement: RADIANCE_TABLE_KEEP_CACHE=%s is not 0 or 1; the container's pages "
                 "are dropped", env);
    const int64_t mem_total = mem_total_bytes();
    const bool keep = table_copy_keep_cache(n, mem_total, env);
    if (!keep && env && !std::strcmp(env, "1"))
        RAD_INFO("placement: RADIANCE_TABLE_KEEP_CACHE=1, but the table (%s) does not fit in "
                 "memory twice (MemTotal %s); the container's pages are dropped",
                 humanb(n).c_str(), mem_total > 0 ? humanb(mem_total).c_str() : "unknown");
    const int64_t resident = table_copy_resident(src, n);
    const std::vector<TableSpan> spans = table_copy_spans(n, nt, huge);
    std::atomic<int> err{RAD_OK};
    std::vector<std::thread> rd;
    for (const TableSpan& sp : spans) {
        const int64_t lo = sp.lo, hi = sp.hi;
        rd.emplace_back([&, lo, hi] {
            for (int64_t o = lo; o < hi && err.load() == RAD_OK; o += piece) {
                const int64_t b = std::min(piece, hi - o);
                const int rc = file.read_at(buf + o, b, foff + o);
                if (rc < 0) { err.store(rc); return; }
                if (!keep) file.drop_range(foff + o, b);
            }
        });
    }
    for (std::thread& t : rd) t.join();

    if (err.load() != RAD_OK) {
        *why = fmt("reading the container failed (%s)", rad_strerror(err.load()));
        return RAD_E_IO;
    }
    const int rc = table_copy_check(src, n, buf, why);
    if (stats) {
        stats->threads = (int)spans.size();
        stats->piece = piece;
        stats->resident = resident;
        stats->kept = keep;
        stats->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return rc;
}

int table_copy_make(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    TableCopy* out, std::string* why, TableCopyStats* stats) {
    if (!out || !why || !src || n <= 0) return RAD_E_INVAL;
    *out = TableCopy{};
    const size_t huge = (size_t)2 << 20;
    const size_t sz = ((size_t)n + huge - 1) & ~(huge - 1);
    void* m = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                     -1, 0);
    if (m == MAP_FAILED) {
        *why = fmt("mmap of %s: %s", humanb((int64_t)sz).c_str(), std::strerror(errno));
        return RAD_E_NOMEM;
    }
    (void)::madvise(m, sz, MADV_HUGEPAGE);
    if (::mlock2(m, sz, MLOCK_ONFAULT) != 0) {
        *why = fmt("mlock2 of %s: %s", humanb((int64_t)sz).c_str(), std::strerror(errno));
        ::munmap(m, sz);
        return RAD_E_NOMEM;
    }
    const int rc = table_copy_fill(file, src, n, foff, static_cast<uint8_t*>(m), why, stats);
    if (rc != RAD_OK) {
        ::munlock(m, sz);
        ::munmap(m, sz);
        return rc;
    }
    out->base = m;
    out->bytes = sz;
    return RAD_OK;
}

int table_file_open(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                    const std::string& path, TableCopy* out, bool* filled, std::string* why) {
    if (!out || !filled || !why || !src || n <= 0 || path.empty()) return RAD_E_INVAL;
    *out = TableCopy{};
    *filled = false;
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != n) {
        static std::atomic<uint64_t> g_part_seq{0};
        std::string tmp;
        int fd = -1;
        for (int attempt = 0; attempt < 16; ++attempt) {
            tmp = path + ".part." + std::to_string((long long)::getpid()) + "." +
                  std::to_string((unsigned long long)rad_mono_ns()) + "." +
                  std::to_string((unsigned long long)g_part_seq.fetch_add(1, std::memory_order_relaxed));
            fd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (fd >= 0 || errno != EEXIST) break;
        }
        if (fd < 0) {
            *why = fmt("creating %s: %s", tmp.c_str(), std::strerror(errno));
            return RAD_E_IO;
        }
        void* m = MAP_FAILED;
        if (::ftruncate(fd, (off_t)n) == 0)
            m = ::mmap(nullptr, (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) {
            *why = fmt("sizing %s to %s: %s", tmp.c_str(), humanb(n).c_str(), std::strerror(errno));
            ::close(fd);
            ::unlink(tmp.c_str());
            return RAD_E_IO;
        }
        int rc = table_copy_fill(file, src, n, foff, static_cast<uint8_t*>(m), why);
        if (rc == RAD_OK && (::msync(m, (size_t)n, MS_SYNC) != 0 || ::fsync(fd) != 0)) {
            *why = fmt("writing %s: %s", tmp.c_str(), std::strerror(errno));
            rc = RAD_E_IO;
        }
        ::munmap(m, (size_t)n);
        ::close(fd);
        if (rc == RAD_OK && ::rename(tmp.c_str(), path.c_str()) != 0) {
            *why = fmt("renaming %s: %s", tmp.c_str(), std::strerror(errno));
            rc = RAD_E_IO;
        }
        if (rc != RAD_OK) {
            ::unlink(tmp.c_str());
            return rc;
        }
        *filled = true;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        *why = fmt("opening %s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    struct stat fst{};
    if (::fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) || fst.st_size < n) {
        ::close(fd);
        *why = fmt("verifying %s: not a regular file of at least %s", path.c_str(), humanb(n).c_str());
        return RAD_E_IO;
    }
    void* m = ::mmap(nullptr, (size_t)n, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) {
        *why = fmt("mapping %s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    if (!*filled) {
        const int rc = table_copy_check(src, n, static_cast<const uint8_t*>(m), why);
        if (rc != RAD_OK) {
            ::munmap(m, (size_t)n);
            *why = fmt("%s does not match the container (%s); remove it and it is filled again",
                       path.c_str(), why->c_str());
            return rc;
        }
    }
    *out = TableCopy{ m, (size_t)n };
    return RAD_OK;
}

void table_copy_free(TableCopy* c) {
    if (!c || !c->base) return;
    ::munlock(c->base, c->bytes);
    ::munmap(c->base, c->bytes);
    *c = TableCopy{};
}

}  /* namespace rad */
