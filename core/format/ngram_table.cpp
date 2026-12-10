/* ngram_table.cpp -- see ngram_table.h. */
#include "ngram_table.h"

#include "lq_ggml_planes.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace rad {

namespace {

/* "160003584 x 128" */
std::string dims(uint32_t rank, const int64_t* shape) {
    std::string s;
    for (uint32_t i = 0; i < rank; ++i) s += fmt("%s%lld", i ? " x " : "", (long long)shape[i]);
    return s.empty() ? std::string("a scalar") : s;
}

/* pread until `n` bytes are in, or an error. */
bool read_full(int fd, uint8_t* dst, int64_t n, int64_t off) {
    while (n > 0) {
        const ssize_t got = ::pread(fd, dst, (size_t)n, (off_t)off);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        dst += got;
        off += got;
        n -= got;
    }
    return true;
}

}  /* namespace */

NgramTable::~NgramTable() {
    release();
    if (fd_ >= 0) ::close(fd_);
}

void NgramTable::release() {
    if (region_) {
        ::munlock(region_, region_bytes_);
        ::munmap(region_, region_bytes_);
    }
    region_ = nullptr;
    region_bytes_ = 0;
    for (const uint8_t*& d : data_) d = nullptr;
    held_ = false;
}

int64_t NgramTable::bytes() const {
    int64_t n = 0;
    for (int k = 0; k < enc_.n_planes; ++k) n += plane_bytes_[k];
    return n;
}

const uint8_t* NgramTable::plane_data(int k) const {
    return held_ && k >= 0 && k < enc_.n_planes ? data_[k] : nullptr;
}

int64_t NgramTable::plane_bytes(int k) const {
    return k >= 0 && k < enc_.n_planes ? plane_bytes_[k] : 0;
}

int NgramTable::open(const std::string& path, const RadFile& container, std::string* why) {
    path_ = path;
    /* The magic first, so a file of another kind is named as such rather than by the GGUF
     * reader's account of its first bytes. */
    {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            *why = fmt("it cannot be opened: %s", std::strerror(errno));
            return RAD_E_IO;
        }
        char m[4] = {};
        const bool got = std::fread(m, 1, 4, f) == 4;
        std::fclose(f);
        if (!got || std::memcmp(m, "GGUF", 4) != 0) {
            *why = "it is not a GGUF file";
            return RAD_E_FORMAT;
        }
    }
    if (g_.open(path.c_str()) != RAD_OK) {
        *why = "its GGUF header cannot be read (the reason is above)";
        return RAD_E_FORMAT;
    }
    /* The table alone: a file of several tensors would have to say which is the table, and one
     * holding a model is served with --model. */
    if (g_.tensors().size() != 1) {
        *why = fmt("it holds %zu tensors; an n-gram table file holds the table and nothing else",
                   g_.tensors().size());
        return RAD_E_FORMAT;
    }
    const GgufTensor& t = g_.tensors()[0];
    tensor_ = t.name;
    ggml_type_ = t.ggml_type;
    const GgufDtype* gd = gguf_dtype(t.ggml_type);
    type_name_ = gd && gd->name ? gd->name : "an unknown type";
    rank_ = t.n_dims;
    for (uint32_t i = 0; i < rank_ && i < RAD_MAX_RANK; ++i) shape_[i] = t.ne[rank_ - 1 - i];
    rad_enc_view(rank_, shape_, &rows_, &cols_);

    /* Only the forms a host gather reads bit for bit (ngram_table.h). */
    const lq::ggml::PlaneKind* pk = nullptr;
    if (gguf_to_rad_dtype(t.ggml_type) == RAD_BF16) {
        enc_ = rad_enc_plain(RAD_BF16);
    } else if (t.ggml_type == (uint32_t)lq::ggml::GGML_TYPE_Q8_0 ||
               t.ggml_type == (uint32_t)lq::ggml::GGML_TYPE_IQ4_NL ||
               t.ggml_type == (uint32_t)lq::ggml::GGML_TYPE_Q4_0) {
        pk = lq::ggml::plane_kind(t.ggml_type);
    }
    if (pk) {
        planes_ = true;
        pk_type_ = (uint32_t)pk->type;
        enc_ = lq::ggml::encoding_of(pk->type);
    }
    if (!pk && enc_.n_planes == 0) {
        *why = fmt("its tensor '%s' is %s; a table is served from its own file as bf16, q8_0, "
                   "iq4_nl or q4_0, the forms the host gathers read bit for bit", tensor_.c_str(),
                   type_name_);
        return RAD_E_DTYPE;
    }
    if (!rad_enc_valid(&enc_) || rank_ < 1 || rank_ > RAD_MAX_RANK || rows_ <= 0 || cols_ <= 0 ||
        !gd || gd->blck <= 0 || cols_ % gd->blck) {
        *why = fmt("its tensor '%s' (%s, %s) cannot be read as a table", tensor_.c_str(),
                   type_name_, dims(rank_, shape_).c_str());
        return RAD_E_FORMAT;
    }
    row_bytes_ = cols_ / gd->blck * (int64_t)gd->block_bytes;
    if (row_bytes_ * rows_ != (int64_t)t.bytes) {
        *why = fmt("its tensor '%s' holds %llu bytes, not %lld rows of %lld", tensor_.c_str(),
                   (unsigned long long)t.bytes, (long long)rows_, (long long)row_bytes_);
        return RAD_E_FORMAT;
    }
    file_off_ = g_.data_off() + t.offset;
    /* Each plane's size as the declaration sizes it (rad_enc_plane_bytes), and a tiled plane's
     * row, since the planes are written a row at a time. Every tiled plane of these types has one
     * row a table row (block rows 1). */
    for (int k = 0; k < enc_.n_planes; ++k) {
        const RadEncPlane& p = enc_.plane[k];
        plane_bytes_[k] = rad_enc_plane_bytes(&p, rows_, cols_);
        if (p.kind == RAD_PLANE_TABLE) continue;
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&p, rows_, cols_, &pr, &pc);
        if (pr != rows_) {
            *why = fmt("its tensor '%s' is %s, whose '%s' plane does not keep one row a table row",
                       tensor_.c_str(), type_name_, p.role);
            return RAD_E_FORMAT;
        }
        plane_row_[k] = rad_enc_row_bytes(p.dtype, pc);
    }

    /* The entry it stands in for: the one of its logical rank and shape. */
    std::vector<std::string> same;
    for (int64_t i = 0; i < container.entry_count(); ++i) {
        const RadFileEntry& e = container.entry(i);
        if (e.rank != rank_) continue;
        bool eq = true;
        for (uint32_t k = 0; eq && k < rank_; ++k) eq = e.shape[k] == shape_[k];
        if (eq) same.push_back(container.str(e.name));
    }
    if (same.empty()) {
        *why = fmt("its tensor '%s' is %s, and no entry of %s has that shape, so there is no table "
                   "for it to replace", tensor_.c_str(), dims(rank_, shape_).c_str(),
                   container.path());
        return RAD_E_NOTFOUND;
    }
    if (same.size() > 1) {
        std::string names;
        for (size_t i = 0; i < same.size() && i < 4; ++i)
            names += fmt("%s'%s'", i ? ", " : "", same[i].c_str());
        if (same.size() > 4) names += ", ...";
        *why = fmt("its tensor '%s' is %s, and %zu entries of %s have that shape (%s), so which it "
                   "replaces is not known", tensor_.c_str(), dims(rank_, shape_).c_str(),
                   same.size(), container.path(), names.c_str());
        return RAD_E_INVAL;
    }
    entry_ = same[0];

    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) {
        *why = fmt("it cannot be opened for reading: %s", std::strerror(errno));
        return RAD_E_IO;
    }
    return RAD_OK;
}

int NgramTable::hold(bool locked, std::string* why) {
    if (held_) return RAD_OK;
    const uint8_t* src = g_.is_open() && !g_.tensors().empty()
                             ? static_cast<const uint8_t*>(g_.tensor_data(g_.tensors()[0]))
                             : nullptr;
    if (!src || fd_ < 0) {
        *why = "the table was not opened";
        return RAD_E_STATE;
    }
    if (!planes() && !locked) {
        data_[0] = src;
        held_ = true;
        return RAD_OK;
    }
    /* One region for every plane, each on its own page. As table_copy_make's copy: huge pages
     * where the kernel can give them, locked on first touch, so the fill locks what it writes and
     * a failed fill leaves nothing locked behind. */
    const size_t page = (size_t)std::max<long>(::sysconf(_SC_PAGESIZE), 4096);
    size_t off[RAD_ENC_MAX_PLANES] = {}, total = 0;
    for (int k = 0; k < enc_.n_planes; ++k) {
        off[k] = total;
        total += ((size_t)plane_bytes_[k] + page - 1) / page * page;
    }
    void* m = ::mmap(nullptr, total, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) {
        *why = fmt("mmap of %s: %s", humanb((int64_t)total).c_str(), std::strerror(errno));
        return RAD_E_NOMEM;
    }
    (void)::madvise(m, total, MADV_HUGEPAGE);
    if (::mlock2(m, total, MLOCK_ONFAULT) != 0) {
        *why = fmt("mlock2 of %s: %s", humanb((int64_t)total).c_str(), std::strerror(errno));
        ::munmap(m, total);
        return RAD_E_NOMEM;
    }
    region_ = m;
    region_bytes_ = total;
    for (int k = 0; k < enc_.n_planes; ++k) data_[k] = static_cast<uint8_t*>(m) + off[k];
    int rc = fill(why);
    if (rc == RAD_OK) rc = check(src, why);
    if (rc != RAD_OK) {
        release();
        return rc;
    }
    held_ = true;
    return RAD_OK;
}

/* Rows in parallel, as table_copy_fill reads a container's table: one reader per hardware thread
 * up to 16, each over its own contiguous span in pieces of about 64 MiB, so each stays sequential
 * and a drive sees 16 reads in flight. A bf16 row is read straight into its place; a block row
 * through the reader's buffer into its planes. */
int NgramTable::fill(std::string* why) {
    const lq::ggml::PlaneKind* pk = planes() ? lq::ggml::plane_kind(pk_type_) : nullptr;
    const int nt = (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    const int64_t piece = std::max<int64_t>(1, ((int64_t)64 << 20) / row_bytes_);
    const int64_t span = (rows_ + nt - 1) / nt;
    std::atomic<int> err{RAD_OK}, err_no{0};
    std::vector<std::thread> rd;
    for (int i = 0; i < nt; ++i) {
        const int64_t lo = (int64_t)i * span, hi = std::min(rows_, lo + span);
        if (lo >= hi) break;
        rd.emplace_back([&, lo, hi] {
            std::vector<uint8_t> buf;
            if (pk) buf.resize((size_t)(std::min(piece, hi - lo) * row_bytes_));
            uint8_t* row[RAD_ENC_MAX_PLANES] = {};
            for (int64_t r0 = lo; r0 < hi && err.load() == RAD_OK; r0 += piece) {
                const int64_t n = std::min(piece, hi - r0);
                const int64_t at = (int64_t)file_off_ + r0 * row_bytes_;
                uint8_t* dst = pk ? buf.data() : const_cast<uint8_t*>(data_[0]) + r0 * row_bytes_;
                if (!read_full(fd_, dst, n * row_bytes_, at)) {
                    err_no.store(errno ? errno : EIO);
                    err.store(RAD_E_IO);
                    return;
                }
                if (pk) {
                    const int64_t nb = cols_ / pk->block;
                    for (int64_t j = 0; j < n; ++j) {
                        for (int k = 0; k < enc_.n_planes; ++k)
                            row[k] = plane_row_[k] ? const_cast<uint8_t*>(data_[k]) +
                                                         (r0 + j) * plane_row_[k]
                                                   : nullptr;
                        pk->unpack(buf.data() + j * row_bytes_, nb, row);
                    }
                }
                (void)::posix_fadvise(fd_, (off_t)at, (off_t)(n * row_bytes_), POSIX_FADV_DONTNEED);
            }
        });
    }
    for (std::thread& t : rd) t.join();
    if (err.load() != RAD_OK) {
        *why = fmt("reading %s failed: %s", path_.c_str(), std::strerror(err_no.load()));
        return RAD_E_IO;
    }
    /* The planes every row shares (IQ4_NL's 16 levels), written once. */
    if (pk) {
        void* shared[RAD_ENC_MAX_PLANES] = {};
        for (int k = 0; k < enc_.n_planes; ++k)
            if (!plane_row_[k]) shared[k] = const_cast<uint8_t*>(data_[k]);
        lq::ggml::write_shared(pk->type, enc_, shared);
    }
    return RAD_OK;
}

/* The first and last rows and 64 between, read again through the mapping and laid out the same
 * way, against what the fill wrote. */
int NgramTable::check(const uint8_t* src, std::string* why) const {
    const lq::ggml::PlaneKind* pk = planes() ? lq::ggml::plane_kind(pk_type_) : nullptr;
    std::vector<std::vector<uint8_t>> want((size_t)enc_.n_planes);
    uint8_t* row[RAD_ENC_MAX_PLANES] = {};
    for (int k = 0; k < enc_.n_planes; ++k) {
        want[(size_t)k].assign((size_t)(plane_row_[k] ? plane_row_[k] : plane_bytes_[k]), 0);
        row[k] = plane_row_[k] ? want[(size_t)k].data() : nullptr;
    }
    std::vector<int64_t> probe = { 0, rows_ - 1 };
    for (int64_t i = 1; i <= 64; ++i) probe.push_back(rows_ * i / 65);
    for (const int64_t r : probe) {
        const uint8_t* blocks = src + r * row_bytes_;
        bool same = true;
        if (!pk) {
            same = std::memcmp(data_[0] + r * row_bytes_, blocks, (size_t)row_bytes_) == 0;
        } else {
            pk->unpack(blocks, cols_ / pk->block, row);
            for (int k = 0; same && k < enc_.n_planes; ++k)
                if (plane_row_[k])
                    same = std::memcmp(data_[k] + r * plane_row_[k], row[k],
                                       (size_t)plane_row_[k]) == 0;
        }
        if (!same) {
            *why = fmt("the table held in memory does not match %s at row %lld", path_.c_str(),
                       (long long)r);
            return RAD_E_IO;
        }
    }
    if (pk) {
        void* shared[RAD_ENC_MAX_PLANES] = {};
        for (int k = 0; k < enc_.n_planes; ++k)
            if (!plane_row_[k]) shared[k] = want[(size_t)k].data();
        lq::ggml::write_shared(pk->type, enc_, shared);
        for (int k = 0; k < enc_.n_planes; ++k)
            if (!plane_row_[k] &&
                std::memcmp(data_[k], want[(size_t)k].data(), (size_t)plane_bytes_[k]) != 0) {
                *why = fmt("the '%s' plane held in memory is not the one %s's type defines",
                           enc_.plane[k].role, type_name_);
                return RAD_E_IO;
            }
    }
    return RAD_OK;
}

}  /* namespace rad */
