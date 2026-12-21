/* table_copy.h -- a container table copied into host memory (--ngram-placement ram): locked memory
 * for the host gather (made here), or pinned memory a card reads (allocated by the caller, filled
 * by table_copy_fill). Both share the read and the check.
 *
 * The locked copy uses huge pages rather than locking the mapping: the mapping costs a fault per
 * 4 KiB page and a TLB walk on nearly every scattered row, while a MADV_HUGEPAGE region covers
 * thousands of rows per page. It is locked on first touch (MLOCK_ONFAULT); filled by parallel
 * positional reads, dropping the container's pages behind so the table is not held twice (unless
 * asked to keep them, table_copy_keep_cache); and
 * checked against the mapping before use, since a wrong offset would silently serve wrong rows.
 * A host kernel reads an address no file backs as plain memory (libavx's table_file). */
#pragma once
#include "radfile.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rad {

struct TableCopy {
    void*  base  = nullptr;
    size_t bytes = 0;       /* the mapping's length: the table rounded up to 2 MiB */
};


/* What table_copy_fill did, for the line the engine logs. */
struct TableCopyStats {
    int     threads  = 0;       /* readers */
    int64_t piece    = 0;       /* bytes one read asks for */
    int64_t resident = -1;      /* bytes of the source in the page cache when the copy began (-1: unknown) */
    bool    kept     = false;   /* the source's pages were left in the page cache */
    double  seconds  = 0;       /* the reads and the check */
};

/* Whether the copy leaves the source's pages in the page cache. `env` is RADIANCE_TABLE_KEEP_CACHE:
 * "1" keeps them when the table fits in memory twice (n <= mem_total / 2; mem_total 0 = unknown:
 * drop); null, "0" or anything else drops them, as a copy always did. */
bool table_copy_keep_cache(int64_t n, int64_t mem_total, const char* env);

/* Bytes of [src, src + n) resident in the page cache (mincore), -1 if the mapping cannot say. */
int64_t table_copy_resident(const uint8_t* src, int64_t n);

/* [0, n) in at most `nt` contiguous spans, every start a multiple of `align`, none empty; they tile
 * [0, n) exactly. table_copy_fill gives one to each reader. */
struct TableSpan { int64_t lo = 0, hi = 0; };
std::vector<TableSpan> table_copy_spans(int64_t n, int nt, int64_t align);

/* table_copy_make's read and check, into caller-allocated [dst, dst + n): pinned memory a card
 * reads in place when a device kernel gathers the table. `stats`, if given, is filled. */
int  table_copy_fill(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                     uint8_t* dst, std::string* why, TableCopyStats* stats = nullptr);

/* Copy [src, src + n) of `file`'s mapping (file offset `foff`) into a new locked region. RAD_OK with
 * `out` filled, or an error with `why` and nothing held. */
int  table_copy_make(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                     TableCopy* out, std::string* why, TableCopyStats* stats = nullptr);

/* The check table_copy_fill ends with, on its own: samples of [buf, buf + n) against [src, src + n)
 * (the first and last 4 KiB and 64 spread between). RAD_OK, or RAD_E_IO with `why`. For a copy
 * another process filled. */
int  table_copy_check(const uint8_t* src, int64_t n, const uint8_t* buf, std::string* why);

/* --ngram-placement disk=DIR: [src, src + n) read from its own file `path` (the table's bytes and
 * nothing else), mapped read-only in `out` (`bytes` = n). A missing file, or one of another size, is
 * filled from the container under `path`.part and renamed, so a file under `path` is complete
 * (`*filled` true); an existing one is checked as table_copy_check checks. The disk gather finds the
 * file behind the mapping and reads it directly. Release with munmap(out->base, out->bytes). */
int  table_file_open(const RadFile& file, const uint8_t* src, int64_t n, int64_t foff,
                     const std::string& path, TableCopy* out, bool* filled, std::string* why);

/* Unlock and unmap; a no-op for a copy never made. */
void table_copy_free(TableCopy* c);

}  /* namespace rad */
