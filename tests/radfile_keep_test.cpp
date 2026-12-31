/* radfile_keep_test.cpp -- what the load's page-cache drop keeps, and what it must not.
 *
 * The bug this guards: a container larger than RAM has its blob dropped from the page cache after
 * the load, so the cache is not left full of weight pages nothing reads again. The mapped tier is
 * the exception -- an n-gram table is read through its mapping for the engine's whole life -- and
 * dropping it means every gather after a restart faults the rows back from disk (measured: 1 519
 * vs 1 998 tok/s prefill on a 24k prompt, 103 GiB table). Two things have to be right for the
 * exception to work, and neither is visible from the outside:
 *
 *   1. the drop frees the blob MINUS the kept ranges, page-aligned so a page holding kept bytes is
 *      never dropped (rad_keep_complement);
 *   2. only addresses inside the container become kept ranges: a copy in RAM
 *      (--ngram-placement ram) or a table read from its own file (disk=DIR) is not the blob, and
 *      recording one would keep pages that belong to something else (rad_blob_range).
 *
 * The second is the easier one to get wrong silently: an offset computed from a pointer that is
 * not in the mapping is plausible arithmetic.
 */
#include "rad_test.h"
#include "format/radfile.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kPage = 4096;
constexpr int64_t kTables = 64 * 1024;          /* where the blob starts */
constexpr int64_t kBlob = 1 << 20;              /* one MiB of blob */
constexpr int64_t kSize = kTables + kBlob;      /* the container's size */

using Ranges = std::vector<std::pair<int64_t, int64_t>>;   /* (offset, length) */

Ranges complement(Ranges keep) {
    return rad_keep_complement(kTables, kSize, std::move(keep));
}

/* Total bytes a set of ranges covers, which is what "freed" or "kept" means to a page cache. */
int64_t covered(const Ranges& r) {
    int64_t n = 0;
    for (const auto& x : r) n += x.second;
    return n;
}

}  // namespace

/* ---- the drop's geometry ---------------------------------------------------------------- */

TEST(without_a_keep_list_the_whole_blob_is_dropped) {
    const Ranges freed = complement({});
    CHECK_EQ(freed.size(), size_t(1));
    CHECK_EQ(freed.at(0).first, kTables);
    CHECK_EQ(freed.at(0).second, kBlob);
}

TEST(a_kept_range_splits_the_drop_around_it) {
    const Ranges freed = complement({{kTables + 256 * 1024, 256 * 1024}});
    CHECK_EQ(freed.size(), size_t(2));
    CHECK_EQ(freed.at(0).first, kTables);
    CHECK_EQ(freed.at(0).second, 256 * 1024);
    CHECK_EQ(freed.at(1).first, kTables + 512 * 1024);
    CHECK_EQ(freed.at(1).second, kBlob - 512 * 1024);
    CHECK_EQ(covered(freed), kBlob - 256 * 1024);
}

TEST(a_kept_range_at_the_start_leaves_one_range_behind_it) {
    const Ranges freed = complement({{kTables, 128 * 1024}});
    CHECK_EQ(freed.size(), size_t(1));
    CHECK_EQ(freed.at(0).first, kTables + 128 * 1024);
    CHECK_EQ(freed.at(0).second, kBlob - 128 * 1024);
}

TEST(a_kept_range_at_the_end_leaves_one_range_before_it) {
    const Ranges freed = complement({{kSize - 128 * 1024, 128 * 1024}});
    CHECK_EQ(freed.size(), size_t(1));
    CHECK_EQ(freed.at(0).first, kTables);
    CHECK_EQ(freed.at(0).second, kBlob - 128 * 1024);
}

TEST(a_keep_list_covering_the_blob_drops_nothing) {
    CHECK(complement({{kTables, kBlob}}).empty());
    CHECK(complement({{kTables - kPage, kBlob + 2 * kPage}}).empty());
}

TEST(unsorted_and_overlapping_keep_ranges_are_merged) {
    /* 250..310 KiB and 300..400 KiB merge to one 150 KiB keep; both are page-aligned at the ends
     * after rounding, and the duplicate is the same range a second rank would send. */
    const Ranges freed = complement({
        {kTables + 300 * 1024, 100 * 1024},     /* second */
        {kTables + 250 * 1024, 60 * 1024},      /* overlaps and precedes it */
        {kTables + 250 * 1024, 60 * 1024},      /* the same range again, one per rank */
    });
    CHECK_EQ(freed.size(), size_t(2));
    CHECK_EQ(freed.at(0).first, kTables);
    /* The gap ends at the page boundary below the keep's start: 250 KiB is 62.5 pages, so 62
     * pages (253 952 bytes) are freed and the half page holding kept bytes stays. */
    CHECK_EQ(freed.at(0).second, 253952);
    CHECK_EQ(freed.at(1).first, kTables + 400 * 1024);          /* merged end: 250 + 150 KiB */
    CHECK_EQ(freed.at(1).second, kBlob - 400 * 1024 + 0);
    /* Freed plus kept is the blob, less the 2 KiB page the rounding gave back to the keep. */
    CHECK_EQ(covered(freed), kBlob - 150 * 1024 - 2048);
}

TEST(keep_ranges_outside_the_blob_are_clamped_not_trusted) {
    CHECK_EQ(covered(complement({{0, kTables}})), kBlob);        /* entirely in the tables */
    CHECK_EQ(covered(complement({{kSize, 4096}})), kBlob);       /* past the end */
    CHECK_EQ(covered(complement({{-4096, 4096}})), kBlob);       /* before the mapping */
    CHECK_EQ(covered(complement({{0, 0}})), kBlob);              /* empty */
    /* Half in, half out: only the part inside the blob is kept. */
    CHECK_EQ(covered(complement({{kSize - 8192, 16384}})), kBlob - 8192);
}

TEST(a_gap_never_takes_a_page_that_holds_kept_bytes) {
    /* The kept range starts four bytes into a page; the drop before it must stop at that page's
     * boundary, not one byte before the kept range, or the kept bytes share a dropped page. */
    const Ranges freed = complement({{kTables + 100 * 1024 + 4, 4096}});
    CHECK_EQ(freed.size(), size_t(2));
    CHECK_EQ(freed.at(0).second % kPage, 0);
    CHECK(freed.at(0).first + freed.at(0).second <= kTables + 100 * 1024 + 4);
    CHECK_EQ(freed.at(1).first % kPage, 0);
    CHECK(freed.at(1).first >= kTables + 100 * 1024 + 4 + 4096);
}

TEST(a_container_with_no_blob_has_nothing_to_drop_or_keep) {
    const auto none = rad_keep_complement(8192, 8192, {{8192, 4096}});
    CHECK(none.empty());
}

/* ---- which addresses are the blob -------------------------------------------------------- */

TEST(the_container_covers_its_own_bytes_and_nothing_else) {
    const std::vector<uint8_t> container(4 * kPage);
    const uint8_t* base = container.data();
    const int64_t size = (int64_t)container.size();
    int64_t off = -1, len = -1;

    CHECK(rad_blob_range(base, size, base, 16, &off, &len));
    CHECK_EQ(off, int64_t(0));
    CHECK_EQ(len, int64_t(16));

    CHECK(rad_blob_range(base, size, base + 2 * kPage + 7, 100, &off, &len));
    CHECK_EQ(off, 2 * kPage + 7);
    CHECK_EQ(len, int64_t(100));

    /* Up to and including the last byte. */
    CHECK(rad_blob_range(base, size, base + size - 1, 1, &off, &len));
    CHECK_EQ(off, size - 1);

    /* One byte past the end, or a range that overruns it. */
    CHECK(!rad_blob_range(base, size, base + size, 1, &off, &len));
    CHECK(!rad_blob_range(base, size, base + size - 1, 2, &off, &len));

    /* A copy in RAM (the --ngram-placement ram case) is not the blob. */
    const std::vector<uint8_t> copy(4 * kPage);
    CHECK(!rad_blob_range(base, size, copy.data(), 16, &off, &len));

    /* Degenerate input refuses rather than computing a range from nothing. */
    CHECK(!rad_blob_range(nullptr, size, base, 16, &off, &len));
    CHECK(!rad_blob_range(base, 0, base, 16, &off, &len));
    CHECK(!rad_blob_range(base, size, nullptr, 16, &off, &len));
    CHECK(!rad_blob_range(base, size, base, 0, &off, &len));
    CHECK(!rad_blob_range(base, size, base, -8, &off, &len));
}

TEST(the_recorded_range_is_what_the_drop_is_asked_to_keep) {
    /* End to end on the two helpers alone: map a "table" inside a container, keep it, and check
     * that the freed ranges are its complement. */
    const std::vector<uint8_t> container(kSize);
    const uint8_t* base = container.data();
    const void* table = base + kTables + 4096;
    const int64_t n = 64 * 1024;

    int64_t off = 0, len = 0;
    CHECK(rad_blob_range(base, kSize, table, n, &off, &len));
    const Ranges freed = rad_keep_complement(kTables, kSize, {{off, len}});
    CHECK_EQ(covered(freed), kBlob - n);
    for (const auto& r : freed) {
        CHECK(!(r.first < off + len && off < r.first + r.second));   /* no overlap with the keep */
    }
}

TEST(radfile_close_clears_keep_and_appended_blob_drop_keeps_tail_tables) {
    const std::string dir = radtest::make_tmp_dir("rf_keep");
    const std::string path = dir + "/test.rad";
    std::vector<uint8_t> w0(8192, 0x11), w1(8192, 0x22);
    {
        RadWriter w;
        REQUIRE_EQ(w.begin(path.c_str()), (int)RAD_OK);
        w.set_arch("test");
        w.meta_s("arch", "test");
        RadWriter::Weight wt{};
        wt.name = "w0";
        wt.enc = rad_enc_plain(RAD_BF16);
        wt.rank = 2;
        wt.shape[0] = 64;
        wt.shape[1] = 64;
        const void* p0[1] = { w0.data() };
        CHECK(w.add_weight(wt, p0) >= 0);
        REQUIRE_EQ(w.finish(), (int)RAD_OK);
    }
    /* Append a second tensor so the new metadata/directory tables live at the file's tail,
     * past data_off + data_bytes. */
    {
        RadFile old;
        REQUIRE_EQ(old.open(path.c_str()), (int)RAD_OK);
        const RadFileEntry* e0 = old.find("w0");
        REQUIRE(e0 != nullptr);
        RadWriter w;
        REQUIRE_EQ(w.begin_append(path.c_str(), old), (int)RAD_OK);
        w.set_arch("test");
        w.meta_s("arch", "test");
        RadWriter::Weight wt0{};
        wt0.name = "w0";
        wt0.enc = old.encoding(*e0);
        wt0.rank = e0->rank;
        for (uint32_t d = 0; d < e0->rank; ++d) wt0.shape[d] = e0->shape[d];
        CHECK(w.add_existing(wt0, old, *e0) >= 0);
        RadWriter::Weight wt1{};
        wt1.name = "w1";
        wt1.enc = rad_enc_plain(RAD_BF16);
        wt1.rank = 2;
        wt1.shape[0] = 64;
        wt1.shape[1] = 64;
        const void* p1[1] = { w1.data() };
        CHECK(w.add_weight(wt1, p1) >= 0);
        old.close();
        REQUIRE_EQ(w.finish(), (int)RAD_OK);
    }

    RadFile f;
    REQUIRE_EQ(f.open(path.c_str()), (int)RAD_OK);
    const RadFileEntry* e0 = f.find("w0");
    const RadFileEntry* e1 = f.find("w1");
    REQUIRE(e0 != nullptr && e1 != nullptr);
    CHECK_EQ(f.keep_cached(f.data(*e0), (int64_t)e0->bytes), (int64_t)e0->bytes);
    f.drop_blob_cache();
    /* Tail tables remain readable after drop_blob_cache(). */
    CHECK_EQ(std::string(f.get_s("arch", "")), std::string("test"));
    CHECK(f.find("w1") != nullptr);
    /* close() clears keep_ and re-open works cleanly. */
    f.close();
    REQUIRE_EQ(f.open(path.c_str()), (int)RAD_OK);
    f.drop_blob_cache();
    CHECK(f.find("w0") != nullptr && f.find("w1") != nullptr);
    f.close();
    std::filesystem::remove_all(dir);
}

TEST(radfile_append_double_abort_preserves_existing_container) {
    const std::string dir = radtest::make_tmp_dir("rf_abort2");
    const std::string path = dir + "/keep.rad";
    std::vector<uint8_t> w0(8192, 0x33);
    {
        RadWriter w;
        REQUIRE_EQ(w.begin(path.c_str()), (int)RAD_OK);
        w.set_arch("test");
        RadWriter::Weight wt{};
        wt.name = "w0";
        wt.enc = rad_enc_plain(RAD_BF16);
        wt.rank = 2;
        wt.shape[0] = 64;
        wt.shape[1] = 64;
        const void* p0[1] = { w0.data() };
        CHECK(w.add_weight(wt, p0) >= 0);
        REQUIRE_EQ(w.finish(), (int)RAD_OK);
    }
    {
        RadFile old;
        REQUIRE_EQ(old.open(path.c_str()), (int)RAD_OK);
        RadWriter w;
        REQUIRE_EQ(w.begin_append(path.c_str(), old), (int)RAD_OK);
        old.close();
        /* Simulate finish_append() calling abort() internally, then caller calling abort() again. */
        w.abort();
        w.abort();
    }
    CHECK(std::filesystem::exists(path));
    RadFile f;
    REQUIRE_EQ(f.open(path.c_str()), (int)RAD_OK);
    CHECK(f.find("w0") != nullptr);
    f.close();
    std::filesystem::remove_all(dir);
}

RAD_TEST_MAIN()
