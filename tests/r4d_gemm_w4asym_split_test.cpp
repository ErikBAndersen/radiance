/* Host-only coverage of the asymmetric 4-bit skinny GEMM's block shape at 17 to 32 rows. */
#include "rad_test.h"
#include "../libr4d/r4d_gemm_w4asym_split.h"

/* The k split pick_sk takes for an untuned shape: the largest of its ladder that divides K. */
static int law_sk(long long K) {
    int best = 1;
    for (int s : { 1, 2, 4, 5, 8, 10, 16, 20 })
        if (K % (s * 128ll) == 0) best = s;
    return best;
}
static int point(long long rows, long long N, long long K, bool bf16) {
    const R4dW4AsymSplit s = r4d_w4asym_split(rows, N / 16, K, law_sk(K), bf16);
    return s.mb * 10 + s.npw;
}

TEST(w4asym_split_small_weight_is_read_twice) {
    for (bool bf16 : { false, true })
        for (long long rows = 17; rows <= 32; ++rows)
            for (long long K : { 2560ll, 4096ll, 6656ll }) CHECK_EQ(point(rows, 256, K, bf16), 11);
}

TEST(w4asym_split_wide_block_needs_a_full_card) {
    /* f16: 80 blocks of four N tiles, 128 under 24 rows; bf16: 64 */
    CHECK_EQ(point(32, 5120, 14336, false), 24);
    CHECK_EQ(point(32, 5056, 14336, false), 21);
    CHECK_EQ(point(24, 5120, 14336, false), 24);
    CHECK_EQ(point(23, 5120, 14336, false), 21);
    CHECK_EQ(point(19, 8192, 4096, false), 24);
    CHECK_EQ(point(17, 4096, 6656, true), 24);
    CHECK_EQ(point(32, 4032, 6656, true), 21);
}

TEST(w4asym_split_without_lds_for_four_tiles) {
    /* K = 5120 splits 20 ways: four N tiles would take 80 KiB */
    CHECK_EQ(law_sk(5120), 20);
    for (bool bf16 : { false, true }) {
        CHECK_EQ(point(27, 14336, 5120, bf16), 21);
        CHECK_EQ(point(28, 14336, 5120, bf16), 11);
    }
}

TEST(w4asym_split_is_always_a_launchable_block) {
    int seen = 0;
    for (long long rows = 17; rows <= 32; ++rows)
        for (long long N = 16; N <= 65536; N = N < 512 ? N + 16 : N * 5 / 4 / 16 * 16)
            for (long long K = 128; K <= 28672; K += 128)
                for (bool bf16 : { false, true }) {
                    const int sk = law_sk(K);
                    const R4dW4AsymSplit s = r4d_w4asym_split(rows, N / 16, K, sk, bf16);
                    const bool known = (s.mb == 1 && s.npw == 1) || (s.mb == 2 && (s.npw == 1 || s.npw == 4));
                    if (!known || s.npw * sk * 256 * 4 > 64 * 1024) {
                        CHECK(false);
                        return;
                    }
                    seen |= 1 << (s.mb == 1 ? 0 : s.npw == 1 ? 1 : 2);
                }
    CHECK_EQ(seen, 7);
}

RAD_TEST_MAIN()
