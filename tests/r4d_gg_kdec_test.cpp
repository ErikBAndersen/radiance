/* Host-only check of libr4d/r4d_gg_kdec.h: the word forms of the Q4_K / Q5_K / Q6_K value decoders give
 * the integers the per-byte formulas of the stock decoders (r4d_ds41_ggml.hip's Gg<GG_Q5_K> etc.) give, for
 * every group of a unit. */
#include "rad_test.h"
#include "../libr4d/r4d_gg_kdec.h"

#include <random>

namespace {
uint32_t byte_of(uint32_t w, int i) { return (w >> (8 * i)) & 0xffu; }

std::mt19937 rng(12345);
uint32_t rnd() { return (uint32_t)rng(); }

template <int G>
void check_group(uint32_t wq, uint32_t qh, uint32_t r1, uint32_t r2, uint32_t r3) {
    constexpr bool HI = (G & 1) != 0;
    for (int jp = 0; jp < 2; ++jp) {
        /* The per-byte scale_min_k4 of the stock decoders. */
        const uint32_t qa = byte_of(r1, G), qb = byte_of(r2, G), qc = byte_of(r3, G);
        const uint32_t sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint32_t mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        uint32_t sc4, mn4;
        ggkd::sm4(r1, r2, r3, jp != 0, &sc4, &mn4);
        CHECK_EQ(byte_of(sc4, G), sc);
        CHECK_EQ(byte_of(mn4, G), mn);
        CHECK_EQ((float)byte_of(sc4, G), ggkd::ub<G>(sc4));
        /* Q5_K: the stock decoder's q + (hb << 4), hs = 4 jp + G. */
        const int hs = 4 * jp + G;
        const uint32_t n4 = ggkd::nib<HI>(wq);
        const uint32_t v5 = ggkd::q5(n4, qh, hs);
        for (int t = 0; t < 4; ++t) {
            const uint32_t qlb = byte_of(wq, t);
            const uint32_t q = HI ? (qlb >> 4) : (qlb & 0xFu);
            const uint32_t hb = (byte_of(qh, t) >> hs) & 1u;
            CHECK_EQ(byte_of(v5, t), q + (hb << 4));
            CHECK_EQ(byte_of(n4, t), q);
        }
    }
    /* Q6_K: nib | (2 bits of qh at 2G) << 4, minus 32. */
    const uint32_t n6 = ggkd::nib<(G >= 2)>(wq);
    const uint32_t v6 = ggkd::q6<G>(n6, qh);
    for (int t = 0; t < 4; ++t) {
        const uint32_t qlb = byte_of(wq, t);
        const uint32_t nb = G >= 2 ? (qlb >> 4) : (qlb & 0xFu);
        const uint32_t hb = (byte_of(qh, t) >> (2 * G)) & 3u;
        const int old = (int)(nb | (hb << 4)) - 32;
        const float nw = (t == 0 ? ggkd::ub<0>(v6) : t == 1 ? ggkd::ub<1>(v6) : t == 2 ? ggkd::ub<2>(v6)
                                                                                         : ggkd::ub<3>(v6)) - 32.0f;
        CHECK_EQ(byte_of(v6, t), nb | (hb << 4));
        CHECK_EQ(nw, (float)old);
    }
}
}  // namespace

TEST(kdec_words_match_the_per_byte_formulas) {
    for (int i = 0; i < 20000; ++i) {
        const uint32_t wq = rnd(), qh = rnd(), r1 = rnd(), r2 = rnd(), r3 = rnd();
        check_group<0>(wq, qh, r1, r2, r3);
        check_group<1>(wq, qh, r1, r2, r3);
        check_group<2>(wq, qh, r1, r2, r3);
        check_group<3>(wq, qh, r1, r2, r3);
    }
    /* The extremes. */
    for (uint32_t w : {0u, 0xffffffffu, 0x0f0f0f0fu, 0xf0f0f0f0u, 0x80808080u, 0x01010101u}) {
        for (uint32_t q : {0u, 0xffffffffu, 0xaaaaaaaau, 0x55555555u}) {
            check_group<0>(w, q, w, q, w);
            check_group<1>(w, q, q, w, q);
            check_group<2>(q, w, w, w, q);
            check_group<3>(q, w, q, q, w);
        }
    }
}
RAD_TEST_MAIN()
