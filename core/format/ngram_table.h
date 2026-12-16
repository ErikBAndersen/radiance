/* ngram_table.h -- --ngram-table FILE: a model's n-gram (PLE) embedding table served from a GGUF of
 * its own, in that file's encoding, in place of the container's entry.
 *
 * Such a file (the engram GGUFs published for Qwen4-35B-A3B: one tensor,
 * per_layer_token_embd.weight, ne [128, 160003584], in BF16, Q8_0, Q5_1 or IQ4_NL) holds nothing
 * but the table. It names no container entry, so the one it stands in for is found by shape: the
 * container's only entry of the tensor's logical rank and shape, refused when none or several
 * are. Declare then sees the file's encoding (rad_weight_encoding) and the load publishes the
 * file's bytes, so the container's table is never read.
 *
 * Two forms, chosen by what the host gathers already read bit for bit, so nothing is converted or
 * quantised again:
 *   - BF16 is the plain table, row-major as GGUF stores it: read in place from the file's mapping
 *     (embed_lookup_q's row cache reads its misses from the file directly; a row's span is aligned
 *     there, so the tensor's 32-byte placement does not matter), or copied into locked memory
 *     under --ngram-placement ram;
 *   - Q8_0, IQ4_NL and Q4_0 are llama.cpp blocks that interleave a scale with its codes, which no
 *     gather reads where they lie. They are unpacked once, at load, into the affine planes
 *     rad-convert's GGUF import writes for the same blocks (libquant lq_ggml_planes.h) and
 *     embed_lookup_planes gathers from (ref_test: bit for bit against llama.cpp's dequantisation),
 *     in locked memory. Locked because the gather is a host kernel reading a few rows a token
 *     anywhere in the table: a page it has to fault back in costs a drive read on the step.
 * Every other type is refused at open (F16, F32, Q5_1, the K-quants): no host gather serves them
 * from such a file yet. */
#pragma once
#include "../rad_internal.h"
#include "../text/gguf.h"
#include "radfile.h"

#include <cstdint>
#include <string>

namespace rad {

class NgramTable {
public:
    NgramTable() = default;
    ~NgramTable();
    NgramTable(const NgramTable&) = delete;
    NgramTable& operator=(const NgramTable&) = delete;

    /* Open `path` and find the entry of `container` it stands in for. RAD_OK, or an error with the
     * reason in `why`: not a GGUF file (RAD_E_FORMAT), more or fewer tensors than one
     * (RAD_E_FORMAT), a type with no host gather (RAD_E_DTYPE), no entry of its shape
     * (RAD_E_NOTFOUND), several (RAD_E_INVAL). */
    int open(const std::string& path, const RadFile& container, std::string* why);

    const std::string& path() const { return path_; }
    /* The container entry it stands in for. */
    const std::string& entry() const { return entry_; }
    /* The GGUF tensor's name and type ("per_layer_token_embd.weight", "q8_0"). */
    const std::string& tensor() const { return tensor_; }
    const char*        type_name() const { return type_name_; }
    /* What rad_weight_encoding answers for entry(): plain bf16, or the block type's planes. */
    const RadEncoding& encoding() const { return enc_; }
    uint32_t           rank() const { return rank_; }
    const int64_t*     shape() const { return shape_; }
    /* The block types: unpacked into planes at load, so held in locked memory whatever the
     * placement. False for BF16. */
    bool               planes() const { return planes_; }
    /* The table as the gathers read it: every plane's bytes. */
    int64_t            bytes() const;

    /* Make the planes addressable, once (later calls return at once). BF16 with `locked` false is
     * read in place from the file's mapping; with `locked`, and the block types always, the planes
     * go into a locked region of their own: read from the file in parallel, the file's pages
     * dropped behind the reads so the table is not held twice, and sampled against the mapping
     * before use, since a wrong offset would serve wrong rows without a sound. RAD_OK, or an
     * error with `why` and nothing held. */
    int hold(bool locked, std::string* why);
    bool held() const { return held_; }
    /* In locked memory rather than the file's mapping. */
    bool locked() const { return region_ != nullptr; }
    /* Plane `k` of encoding(), after hold(): its first byte and its bytes. */
    const uint8_t* plane_data(int k) const;
    int64_t        plane_bytes(int k) const;

private:
    int  fill(std::string* why);
    int  check(const uint8_t* src, std::string* why) const;
    void release();

    GgufFile    g_;
    int         fd_ = -1;            /* positional reads for hold(); the mapping is g_'s */
    std::string path_, entry_, tensor_;
    const char* type_name_ = "";
    uint32_t    ggml_type_ = 0;
    bool        planes_ = false;
    uint32_t    pk_type_ = 0;        /* the block type unpacked into planes, when planes_ */
    RadEncoding enc_{};
    uint32_t    rank_ = 0;
    int64_t     shape_[RAD_MAX_RANK] = {0};
    int64_t     rows_ = 0, cols_ = 0;
    int64_t     row_bytes_ = 0;      /* one row in the file: its blocks, or its bf16 values */
    uint64_t    file_off_ = 0;       /* the tensor's first byte in the file */
    int64_t     plane_bytes_[RAD_ENC_MAX_PLANES] = {0};
    int64_t     plane_row_[RAD_ENC_MAX_PLANES] = {0};   /* one row of a tiled plane; 0 for a table */
    const uint8_t* data_[RAD_ENC_MAX_PLANES] = {};
    void*       region_ = nullptr;   /* the locked planes */
    size_t      region_bytes_ = 0;
    bool        held_ = false;
};

}  /* namespace rad */
