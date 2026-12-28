/* cputail_mxfp4_test.cpp -- host tests of the CPU tail's MXFP4 expert kernel (runtime/cputail_mxfp4.h):
 * every e2m1 code, E8M0 exponents at both ends, every E4M3 code, the scalar level against the AVX2
 * level bit for bit, the clamped relu^2 and requantiser against a double-precision evaluation of the
 * card's definition (libr4d/r4d_moe_mxfp4.hip), and a whole expert against a double reference. No card, no model. */
#include "rad_test.h"
#include "runtime/cputail_mxfp4.h"
#include "rad_host_common.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace rad::ctmx;

namespace {

uint64_t g_rng = 0x2545F4914F6CDD1Dull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}

/* A weight matrix N x K with the card's layout; `nib(n, k)` picks each element, `exp(n, b)` each exponent. */
struct Mat {
    std::vector<uint8_t> codes, e8;
    Wt wt;
    template <class FN, class FE>
    Mat(int N, int K, FN nib, FE exp) {
        codes.assign((size_t)N * (size_t)(K / 2), 0);
        e8.assign((size_t)N * (size_t)(K / 32), 0);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                const uint8_t c = (uint8_t)(nib(n, k) & 15);
                uint8_t& b = codes[(size_t)n * (size_t)(K / 2) + (size_t)(k / 2)];
                b = (uint8_t)((k & 1) ? (b | (c << 4)) : (b | c));
            }
            for (int b = 0; b < K / 32; ++b) e8[(size_t)n * (size_t)(K / 32) + (size_t)b] = (uint8_t)exp(n, b);
        }
        wt.codes = codes.data();
        wt.e8m0 = e8.data();
        wt.code_pitch = K / 2;
        wt.scale_pitch = K / 32;
        wt.N = N;
        wt.K = K;
    }
};

/* One activation row: codes and scales, prepared. */
struct Act {
    std::vector<uint8_t> q;
    std::vector<float> sa;
    std::vector<int16_t> lo, hi;
    int nan = 0;
    Act(int K, std::vector<uint8_t> codes, std::vector<float> scales) : q(std::move(codes)), sa(std::move(scales)) {
        lo.resize((size_t)K);
        hi.resize((size_t)K);
        nan = prep_planes(q.data(), K, lo.data(), hi.data());
    }
    Planes planes() const { return Planes{ lo.data(), hi.data(), sa.data() }; }
};

/* The definition, in double: sum over 32-blocks of sa * 2^(e - 127) * sum_k e2m1(w) * e4m3(a). */
double ref_dot(const Mat& m, int n, const Act& a) {
    double acc = 0.0;
    const int K = m.wt.K;
    for (int b = 0; b < K / 32; ++b) {
        double s = 0.0;
        for (int k = b * 32; k < b * 32 + 32; ++k) {
            const uint8_t c = a.q[(size_t)k];
            const double av = ((c & 0x7f) == 0x7f) ? 0.0 : (double)rad_fp8e4m3_to_f32(c);
            s += (double)rad_host::mxfp4_code(m.wt.codes + (int64_t)n * m.wt.code_pitch, k) * av;
        }
        const uint8_t e = m.e8[(size_t)n * (size_t)(K / 32) + (size_t)b];
        const double sc = e == 255 ? std::nan("") : std::ldexp(1.0, (int)e - 127);
        acc += s * sc * (double)a.sa[(size_t)b];
    }
    return acc;
}

std::vector<float> run(int lvl, const Mat& m, const Act& a, int n0 = 0, int n1 = -1) {
    if (n1 < 0) n1 = m.wt.N;
    std::vector<float> out((size_t)(n1 - n0), -777.0f);
    const Planes p = a.planes();
    dot_rows(lvl, m.wt, n0, n1, 1, &p, out.data(), n1 - n0);
    return out;
}

int top() { return detect_level(); }

}  // namespace

/* Every e2m1 code in every position of a block, -0 included, against activations of every sign. */
TEST(mxfp4_every_e2m1_code_including_minus_zero) {
    const int K = 64;
    /* Row n holds code (n % 16) at every even element and code ((n + 5) % 16) at every odd element. */
    Mat m(16, K, [](int n, int k) { return (k & 1) ? (n + 5) % 16 : n; }, [](int, int) { return 127; });
    std::vector<uint8_t> q((size_t)K);
    for (int k = 0; k < K; ++k) q[(size_t)k] = (uint8_t)(rad_f32_to_fp8e4m3((float)((k % 7) - 3) * 0.75f));
    Act a(K, q, std::vector<float>{ 1.0f, 0.5f });
    for (int lvl = 0; lvl <= top(); ++lvl) {
        const std::vector<float> got = run(lvl, m, a);
        for (int n = 0; n < 16; ++n) {
            const double want = ref_dot(m, n, a);
            CHECK(std::fabs((double)got[(size_t)n] - want) <= 1e-6 * std::fabs(want) + 1e-30);
        }
    }
    /* Code 8 (-0) and code 0 (+0) contribute exactly nothing, with any activation. */
    Mat z(2, 32, [](int n, int) { return n == 0 ? 0 : 8; }, [](int, int) { return 200; });
    std::vector<uint8_t> qa(32, 0x7e);
    Act az(32, qa, std::vector<float>{ 1.0f });
    for (int lvl = 0; lvl <= top(); ++lvl) {
        const std::vector<float> got = run(lvl, z, az);
        CHECK_EQ(got[0], 0.0f);
        CHECK_EQ(got[1], 0.0f);
    }
}

/* One element nonzero, so one lane carries the block and the result is the exact product. */
TEST(mxfp4_single_product_is_exact_for_every_e2m1_and_e4m3_code) {
    for (int lvl = 0; lvl <= top(); ++lvl) {
        for (int w = 0; w < 16; ++w) {
            std::vector<uint8_t> q(32, 0);
            Mat m(1, 32, [w](int, int k) { return k == 5 ? w : 0; }, [](int, int) { return 127; });
            for (int c = 0; c < 256; ++c) {
                q[5] = (uint8_t)c;
                Act a(32, q, std::vector<float>{ 1.0f });
                const std::vector<float> got = run(lvl, m, a);
                const bool nan = (c & 0x7f) == 0x7f;
                const double want = nan ? 0.0 : (double)rad_host::mxfp4_elem_to_f32((uint8_t)w) *
                                                    (double)rad_fp8e4m3_to_f32((uint8_t)c);
                CHECK_EQ(a.nan, nan ? 1 : 0);
                CHECK_EQ((double)got[0], want);
            }
        }
    }
}

/* The E4M3 codes at the edges: subnormals (2^-9 steps), the first normal, and the largest finite. */
TEST(mxfp4_e4m3_subnormals_and_max_finite) {
    const int lo_codes[] = { 0x01, 0x02, 0x03, 0x04, 0x07, 0x08, 0x7e, 0x7d, 0x81, 0xfe };
    for (int lvl = 0; lvl <= top(); ++lvl)
        for (int c : lo_codes) {
            std::vector<uint8_t> q(32, (uint8_t)c);
            Mat m(1, 32, [](int, int) { return 7; }, [](int, int) { return 127; });   /* every weight 6.0 */
            Act a(32, q, std::vector<float>{ 1.0f });
            const double want = 32.0 * 6.0 * (double)rad_fp8e4m3_to_f32((uint8_t)c);
            const float got = run(lvl, m, a)[0];
            CHECK(std::fabs((double)got - want) <= 1e-7 * std::fabs(want));
        }
    /* 448 * 6 * 32 lanes-wise stays far below 2^25 in integer units. */
    std::vector<uint8_t> q(32, 0x7e);
    Mat m(1, 32, [](int, int) { return 15; }, [](int, int) { return 127; });         /* every weight -6.0 */
    Act a(32, q, std::vector<float>{ 1.0f });
    for (int lvl = 0; lvl <= top(); ++lvl) CHECK_EQ(run(lvl, m, a)[0], -448.0f * 6.0f * 32.0f);
}

/* E8M0 exponents 0, 1, 253, 254 and the NaN code 255, against the definition. */
TEST(mxfp4_e8m0_exponents_at_both_ends) {
    const int exps[] = { 0, 1, 2, 126, 127, 128, 253, 254, 255 };
    for (int lvl = 0; lvl <= top(); ++lvl)
        for (int e : exps) {
            Mat m(1, 32, [](int, int k) { return k == 3 ? 5 : 0; }, [e](int, int) { return e; });  /* weight 3.0 */
            std::vector<uint8_t> q(32, 0);
            q[3] = (uint8_t)rad_f32_to_fp8e4m3(1.5f);
            /* An activation scale that keeps the product a normal f32 at every exponent: 2^-100 against
             * a large exponent, 2^100 against a small one. */
            const float sa = e >= 127 ? 0x1p-100f : 0x1p100f;
            Act a(32, q, std::vector<float>{ sa });
            const float got = run(lvl, m, a)[0];
            if (e == 255) {
                CHECK(std::isnan(got));
            } else {
                const double want = 3.0 * 1.5 * std::ldexp(1.0, e - 127) * (double)sa;
                CHECK_EQ((double)got, (double)(float)want);
            }
        }
    /* Code 0 is 2^-127, a subnormal f32: the card reads it so (upstream #1426), as does rad_e8m0_to_f32. */
    CHECK_EQ(rad_e8m0_to_f32(0), 0x1p-127f);
    /* A NaN exponent poisons only its block's row, even with all-zero activations (0 * NaN). */
    Mat m(2, 64, [](int, int) { return 2; }, [](int n, int b) { return n == 1 && b == 1 ? 255 : 127; });
    Act a(64, std::vector<uint8_t>(64, 0), std::vector<float>{ 1.0f, 1.0f });
    for (int lvl = 0; lvl <= top(); ++lvl) {
        const std::vector<float> got = run(lvl, m, a);
        CHECK_EQ(got[0], 0.0f);
        CHECK(std::isnan(got[1]));
    }
}

/* Scalar and AVX2 agree bit for bit at real shapes, any row split, any row count. */
TEST(mxfp4_levels_agree_bit_for_bit_at_nemochonk_shapes) {
    if (top() < (int)kAvx2) return;
    const int shapes[][2] = { { 4096, 768 }, { 768, 4096 }, { 37, 96 } };
    for (const auto& sh : shapes) {
        const int N = sh[0], K = sh[1];
        Mat m(N, K, [](int, int) { return (int)(rnd() & 15); },
              [](int, int) { return 118 + (int)(rnd() % 20); });
        std::vector<Act> acts;
        for (int r = 0; r < 7; ++r) {
            std::vector<uint8_t> q((size_t)K);
            for (auto& c : q) c = (uint8_t)(rnd() & 0xff);
            std::vector<float> sa((size_t)(K / 32));
            for (auto& s : sa) s = std::ldexp(1.0f, -8 + (int)(rnd() % 6));
            acts.emplace_back(K, q, sa);
        }
        for (int nr : { 1, 2, 3, 4, 5, 7 }) {
            std::vector<Planes> p;
            for (int r = 0; r < nr; ++r) p.push_back(acts[(size_t)r].planes());
            std::vector<float> a((size_t)nr * (size_t)N), b((size_t)nr * (size_t)N), c((size_t)nr * (size_t)N);
            dot_rows(kScalar, m.wt, 0, N, nr, p.data(), a.data(), N);
            dot_rows(kAvx2, m.wt, 0, N, nr, p.data(), b.data(), N);
            /* a split in the middle, written into the same plane */
            const int mid = N / 2;
            dot_rows(kAvx2, m.wt, 0, mid, nr, p.data(), c.data(), N);
            dot_rows(kAvx2, m.wt, mid, N, nr, p.data(), c.data() + mid, N);
            for (size_t i = 0; i < a.size(); ++i) {
                uint32_t x, y, z;
                std::memcpy(&x, &a[i], 4); std::memcpy(&y, &b[i], 4); std::memcpy(&z, &c[i], 4);
                CHECK(x == y);
                CHECK(y == z);
            }
            /* and each against the double definition */
            if (nr == 1)
                for (int n = 0; n < N; n += 97) {
                    const double want = ref_dot(m, n, acts[0]);
                    CHECK(std::fabs((double)a[(size_t)n] - want) <= 2e-6 * std::fabs(want) + 1e-9);
                }
        }
    }
}

/* The pool's f32 planes give the integer levels' bits: real shapes, a K past one pass of the scale
 * products, odd row ranges (the row pairs' remainder), every E4M3 code (NaN codes and both zeros
 * included), exponents and scales over a wide range, a prep in pieces. */
TEST(mxfp4_f32_planes_agree_bit_for_bit_with_the_integer_levels) {
    if (top() < (int)kAvx2) return;
    const int shapes[][2] = { { 4096, 768 }, { 768, 4096 }, { 37, 96 }, { 5, 32 * 130 }, { 3, 32 } };
    for (const auto& sh : shapes) {
        const int N = sh[0], K = sh[1];
        Mat m(N, K, [](int, int) { return (int)(rnd() & 15); },
              [](int, int) { return (rnd() % 97 == 0) ? (int)(rnd() % 3) : 90 + (int)(rnd() % 70); });
        std::vector<Act> acts;
        std::vector<std::vector<float>> f32p;
        for (int r = 0; r < 7; ++r) {
            std::vector<uint8_t> q((size_t)K);
            for (auto& c : q) c = (uint8_t)(rnd() & 0xff);
            std::vector<float> sa((size_t)(K / 32));
            for (auto& s : sa) s = std::ldexp(1.0f, -30 + (int)(rnd() % 61));
            acts.emplace_back(K, q, sa);
            /* prepared in pieces of 32, 64, 96, .. columns: the layout is local to a 32 */
            std::vector<float> p((size_t)K, -1.0f);
            int nan = 0;
            for (int c0 = 0, step = 32; c0 < K; c0 += step, step += 32) {
                if (c0 + step > K) step = K - c0;
                nan += prep_f32(acts.back().q.data() + c0, step, p.data() + c0);
            }
            CHECK_EQ(nan, acts.back().nan);
            f32p.push_back(std::move(p));
        }
        for (int nr : { 1, 2, 3, 4, 5, 7 }) {
            std::vector<Planes> p;
            std::vector<const float*> fp, fs;
            for (int r = 0; r < nr; ++r) {
                p.push_back(acts[(size_t)r].planes());
                fp.push_back(f32p[(size_t)r].data());
                fs.push_back(acts[(size_t)r].sa.data());
            }
            std::vector<float> a((size_t)nr * (size_t)N), b((size_t)nr * (size_t)N, -777.0f), c((size_t)nr * (size_t)N, -777.0f);
            dot_rows(kScalar, m.wt, 0, N, nr, p.data(), a.data(), N);
            dot_rows_f32(m.wt, 0, N, nr, fp.data(), fs.data(), b.data(), N);
            /* an odd split, written into the same plane */
            const int mid = (N / 2) | 1;
            dot_rows_f32(m.wt, 0, mid, nr, fp.data(), fs.data(), c.data(), N);
            dot_rows_f32(m.wt, mid, N, nr, fp.data(), fs.data(), c.data() + mid, N);
            for (size_t i = 0; i < a.size(); ++i) {
                uint32_t x, y, z;
                std::memcpy(&x, &a[i], 4); std::memcpy(&y, &b[i], 4); std::memcpy(&z, &c[i], 4);
                CHECK(x == y);
                CHECK(y == z);
            }
        }
    }
    /* A NaN exponent and a NaN activation scale poison their rows, as at the integer levels. */
    Mat m(3, 64, [](int, int) { return 2; }, [](int n, int b) { return n == 1 && b == 1 ? 255 : 127; });
    Act a(64, std::vector<uint8_t>(64, 0), std::vector<float>{ 1.0f, 1.0f });
    Act an(64, std::vector<uint8_t>(64, 0x30), std::vector<float>{ 1.0f, std::nanf("") });
    std::vector<float> pa(64), pn(64), got(6, -777.0f);
    (void)prep_f32(a.q.data(), 64, pa.data());
    (void)prep_f32(an.q.data(), 64, pn.data());
    const float* fp[2] = { pa.data(), pn.data() };
    const float* fs[2] = { a.sa.data(), an.sa.data() };
    dot_rows_f32(m.wt, 0, 3, 2, fp, fs, got.data(), 3);
    CHECK_EQ(got[0], 0.0f);
    CHECK(std::isnan(got[1]));
    CHECK_EQ(got[2], 0.0f);
    CHECK(std::isnan(got[3]) && std::isnan(got[4]) && std::isnan(got[5]));
}

/* The block sum is exact at the largest magnitudes: every product at its maximum. */
TEST(mxfp4_block_sum_exact_at_the_largest_products) {
    for (int lvl = 0; lvl <= top(); ++lvl) {
        Mat m(1, 32, [](int, int) { return 7; }, [](int, int) { return 127; });
        Act a(32, std::vector<uint8_t>(32, 0x7e), std::vector<float>{ 1.0f });
        CHECK_EQ(run(lvl, m, a)[0], 448.0f * 6.0f * 32.0f);
        Mat m2(1, 32, [](int, int k) { return (k & 1) ? 15 : 7; }, [](int, int) { return 127; });
        CHECK_EQ(run(lvl, m2, a)[0], 0.0f);
    }
}

/* The clamped relu^2 and the E4M3 requantiser against the card's definition (mx_relu2c_f32 and mx_quant32_from_lds in libr4d/r4d_moe_mxfp4.hip) in double. */
TEST(mxfp4_relu2_clamp_and_requantise_match_the_definition) {
    const float limit = 16.0f;
    const int cols = 4096;
    std::vector<float> h((size_t)cols);
    for (int i = 0; i < cols; ++i) {
        const int cls = (int)(rnd() % 8);
        float v = ((float)(rnd() % 2000001) / 1000000.0f - 1.0f);
        h[(size_t)i] = cls == 0 ? v * 0.01f : cls == 1 ? v * 300.0f : cls == 2 ? 0.0f : v * 20.0f;
    }
    /* whole groups the card sends through its zero-group branch, and one of tiny values */
    for (int i = 0; i < 32; ++i) { h[(size_t)i] = -1.0f * (float)(i + 1); h[(size_t)(64 + i)] = 1e-30f; }
    std::vector<uint8_t> q((size_t)cols);
    std::vector<float> s((size_t)(cols / 32));
    Relu2 p;
    relu2_quant_row(h.data(), cols, p, q.data(), s.data());
    int bad = 0;
    for (int g = 0; g < cols / 32; ++g) {
        double v[32];
        double am = 0;
        for (int i = 0; i < 32; ++i) {
            const double x = h[(size_t)(g * 32 + i)];
            double y = x <= 0 ? 0.0 : (double)rad_bf16_to_f32(rad_f32_to_bf16((float)x));
            double t = limit * std::tanh(y / limit);
            t = (double)rad_bf16_to_f32(rad_f32_to_bf16((float)t));
            v[i] = (double)rad_bf16_to_f32(rad_f32_to_bf16((float)(t * t)));
            am = std::max(am, v[i]);
        }
        double sc = 1.0;
        if (am > 0) {
            sc = 1.0;
            while (sc * 448.0 < am) sc *= 2.0;
            while (sc * 0.5 * 448.0 >= am && sc > 0x1p-126) sc *= 0.5;
        }
        CHECK_EQ((double)s[(size_t)g], sc);
        for (int i = 0; i < 32; ++i) {
            const uint8_t want = am > 0 ? rad_f32_to_fp8e4m3((float)(v[i] / sc)) : 0;
            if (q[(size_t)(g * 32 + i)] != want) ++bad;
        }
    }
    /* The float tanh may land on the other side of a bf16 boundary from the double one; allow a handful. */
    CHECK(bad <= 8);
    /* The zero groups: scale exactly 1, codes 0. */
    CHECK_EQ(s[0], 1.0f);
    for (int i = 0; i < 32; ++i) CHECK_EQ((int)q[(size_t)i], 0);
    /* Order 1e-30 squared underflows bf16 to zero at 16 * tanh(1e-30 / 16)^2: also zero. */
    CHECK_EQ(s[2], 1.0f);
    /* Largest codes: a value that fills the group maps to 448 or just under, never past it. */
    for (int i = 0; i < cols; ++i) CHECK((q[(size_t)i] & 0x7f) != 0x7f);
}

/* A whole expert row against the double composition of the definition. */
TEST(mxfp4_whole_expert_row_matches_the_double_reference) {
    const int N1 = 512, K1 = 128, N2 = 96;
    Mat w1(N1, K1, [](int, int) { return (int)(rnd() & 15); }, [](int, int) { return 124 + (int)(rnd() % 6); });
    Mat w2(N2, N1, [](int, int) { return (int)(rnd() & 15); }, [](int, int) { return 124 + (int)(rnd() % 6); });
    std::vector<uint8_t> q((size_t)K1);
    for (auto& c : q) c = (uint8_t)rad_f32_to_fp8e4m3((float)((int)(rnd() % 4001) - 2000) / 500.0f);
    std::vector<float> sa((size_t)(K1 / 32));
    for (auto& v : sa) v = std::ldexp(1.0f, -2 + (int)(rnd() % 3));
    Act a(K1, q, sa);
    for (int lvl = 0; lvl <= top(); ++lvl) {
        std::vector<float> h((size_t)N1), s((size_t)(N1 / 32));
        std::vector<uint8_t> qq((size_t)N1);
        std::vector<int16_t> lo((size_t)N1), hi((size_t)N1);
        std::vector<uint16_t> out((size_t)N2);
        Relu2 p;
        expert_row(lvl, w1.wt, w2.wt, a.planes(), p, h.data(), qq.data(), s.data(), lo.data(), hi.data(), out.data());
        /* reference: double first dot, the kernel's own relu2/requant (tested above), double second dot */
        std::vector<float> h1((size_t)N1);
        for (int n = 0; n < N1; ++n) h1[(size_t)n] = (float)ref_dot(w1, n, a);
        std::vector<uint8_t> q1((size_t)N1);
        std::vector<float> s1((size_t)(N1 / 32));
        relu2_quant_row(h1.data(), N1, p, q1.data(), s1.data());
        int diff = 0;
        for (int i = 0; i < N1; ++i) diff += q1[(size_t)i] != qq[(size_t)i];
        CHECK(diff <= 2);            /* a flip needs a float sum on the edge of an E4M3 rounding */
        Act a2(N1, q1, s1);
        for (int n = 0; n < N2; ++n) {
            const double want = ref_dot(w2, n, a2);
            const double got = (double)rad_bf16_to_f32(out[(size_t)n]);
            CHECK(std::fabs(got - want) <= 0.02 * std::fabs(want) + 1e-3);   /* a few bf16 ulps incl. a flipped code */
        }
    }
}

/* A pass of several jobs split over T workers gives the bits of expert_row per row, for any T. */
TEST(mxfp4_pass_over_workers_equals_expert_row_for_any_team_size) {
    const int N1 = 256, K1 = 96, N2 = 64;
    Mat wa(N1, K1, [](int, int) { return (int)(rnd() & 15); }, [](int, int) { return 120 + (int)(rnd() % 8); });
    Mat wb(N2, N1, [](int, int) { return (int)(rnd() & 15); }, [](int, int) { return 120 + (int)(rnd() % 8); });
    Mat wc(N1, K1, [](int, int) { return (int)(rnd() & 15); }, [](int, int) { return 120 + (int)(rnd() % 8); });
    Mat wd(N2, N1, [](int, int) { return (int)(rnd() & 15); }, [](int, int) { return 120 + (int)(rnd() % 8); });
    const int ntok = 4;
    std::vector<Act> toks;
    for (int i = 0; i < ntok; ++i) {
        std::vector<uint8_t> q((size_t)K1);
        for (auto& c : q) c = (uint8_t)rad_f32_to_fp8e4m3((float)((int)(rnd() % 2001) - 1000) / 300.0f);
        std::vector<float> sa((size_t)(K1 / 32));
        for (auto& v : sa) v = std::ldexp(1.0f, -3 + (int)(rnd() % 3));
        toks.emplace_back(K1, q, sa);
    }
    std::vector<Planes> act;
    for (const Act& a : toks) act.push_back(a.planes());
    /* jobs: (a, b) on rows 0..0, (c, d) on rows 1..3, (a, b) on rows 4..5 */
    const PassJob jobs[3] = { { wa.wt, wb.wt, 0, 1 }, { wc.wt, wd.wt, 1, 3 }, { wa.wt, wb.wt, 4, 2 } };
    const int32_t tok[6] = { 2, 0, 1, 3, 3, 0 };
    const int rows = 6;
    std::vector<uint16_t> want((size_t)rows * N2);
    for (int lvl = 0; lvl <= top(); ++lvl) {
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < jobs[j].n; ++i) {
                const int row = jobs[j].row0 + i;
                std::vector<float> h((size_t)N1), sc((size_t)(N1 / 32));
                std::vector<uint8_t> qq((size_t)N1);
                std::vector<int16_t> lo((size_t)N1), hi((size_t)N1);
                expert_row(lvl, jobs[j].w1, jobs[j].w2, act[(size_t)tok[row]], Relu2{}, h.data(), qq.data(), sc.data(),
                           lo.data(), hi.data(), &want[(size_t)row * N2]);
            }
        for (int T : { 1, 3, 7, 16 }) {
            Pass p;
            p.n_jobs = 3; p.jobs = jobs; p.tok = tok; p.act = act.data(); p.lvl = lvl; p.ld1 = N1; p.ld2 = N2;
            std::vector<float> h((size_t)rows * N1), s((size_t)rows * (N1 / 32)), o((size_t)rows * N2);
            std::vector<uint8_t> q((size_t)rows * N1);
            std::vector<int16_t> lo((size_t)rows * N1), hi((size_t)rows * N1);
            std::vector<uint16_t> out((size_t)rows * N2, 0xdead);
            p.h = h.data(); p.q = q.data(); p.s = s.data(); p.lo = lo.data(); p.hi = hi.data(); p.o = o.data();
            p.out = out.data(); p.out_ld = N2;
            { std::vector<std::thread> th; for (int t = 0; t < T; ++t) th.emplace_back([&p, t, T] { pass_stage1(p, t, T); }); for (auto& x : th) x.join(); }
            { std::vector<std::thread> th; for (int t = 0; t < T; ++t) th.emplace_back([&p, t, T] { pass_stage2(p, t, T); }); for (auto& x : th) x.join(); }
            CHECK(out == want);
            /* the same through the item form, in a scrambled order */
            std::fill(out.begin(), out.end(), (uint16_t)0xdead);
            for (int j = 2; j >= 0; --j)
                for (int k = pass_items1(jobs[j]) - 1; k >= 0; --k)
                    pass_stage1_item(p, j, k * kItemGroups,
                                     std::min(k * kItemGroups + kItemGroups, jobs[j].w1.N / kGroup));
            for (int j = 0; j < 3; ++j)
                for (int k = pass_items2(jobs[j]) - 1; k >= 0; --k)
                    pass_stage2_item(p, j, k * kItemRows2, std::min(k * kItemRows2 + kItemRows2, jobs[j].w2.N));
            CHECK(out == want);
        }
    }
}

RAD_TEST_MAIN()
