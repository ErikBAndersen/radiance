// r4d_ggml_wm_device_test.cpp -- gemm_nt_ggml and moe_gemm_ggml past the decode bands, where libr4d serves
// them with its WMMA kernel (gg_wm_kernel), over each block type that kernel reads, on the actual card.
//
// Random llama.cpp blocks of each type (their f16 scales held to positive normals) at K = 512: two slabs a
// block for the 256-value types, four 32-value blocks a slab for the others (two of q2_0's 64, one of q1_0's
// 128). The dense GEMM runs at M = 64 (past its 48-row decode band), the grouped one at 160 tokens at top 2,
// 320 sorted rows (past its 288), one slot dropped. Every output is held to a double reference over
// libquant's dequantiser (llama.cpp's formulas): a misread block layout moves a row by a sizable share of its
// l1 norm, while the bound allows the WMMA's f32 sums over offset codes. The grouped rows are also compared
// with the dense GEMM's row for their token and expert, and the count that agree bit for bit is reported.
// q8_0 and q5_1 also run at K = 640 and K = 128, five slabs and one, which the WMMA kernel takes as an odd
// count (its last slab alone); q2_0 and q1_0 (Prism's Bonsai files) at K = 640, where the tiled kernel
// still reads them past the bands. A second test runs the same blocks inside the decode bands (M = 4, 16
// sorted rows), where the types are read by their block decoders.
// Ordinary host CTest skips this; the explicit card entry is the hardware gate. No model weights required.
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "rad_dev_buf.h"
#include "lq_ggml_dequant.h"
#include "lq_ggml_planes.h"
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define ENSURE_OK(expr)                                                                       \
    do { const int rc_ = (expr);                                                              \
         if (rc_ != RAD_OK) throw std::runtime_error(#expr " = " + std::to_string(rc_)); } while (0)

namespace {

/* A block type and where its f16 fields sit in a block (the rest of a block is codes and integer
 * scales, every bit pattern of which is a valid block). */
struct Ty {
    const char* name;
    uint32_t type;
    std::vector<size_t> f16_at;
};

/* One weight [N, K] in the stored form (blocks row after row) and its values by the dequantiser. */
struct Wt {
    int N = 0, K = 0;
    long long rb = 0;
    std::vector<uint8_t> w;
    std::vector<float> v;
    /* sc_mode: 0 the scales positive normal halves 2^-8 .. 2^-7; 1 subnormal halves; 2 any finite half. */
    Wt(const Ty& ty, int N_, int K_, unsigned seed, int sc_mode = 0) : N(N_), K(K_) {
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(ty.type);
        const lq::ggml::DequantFn dq = lq::ggml::dequant_of(ty.type);
        if (!k || !dq) throw std::runtime_error(std::string("no block definition for ") + ty.name);
        const int qk = (int)k->block, bb = (int)k->block_bytes;
        rb = (long long)(K / qk) * bb;
        w.resize((size_t)rb * N);
        std::mt19937 g(seed);
        for (auto& b : w) b = (uint8_t)(g() & 0xffu);
        for (int n = 0; n < N; ++n)
            for (int b = 0; b < K / qk; ++b)
                for (size_t at : ty.f16_at) {   /* a positive normal f16, 2^-8 .. 2^-7 */
                    uint8_t* p = &w[(size_t)n * rb + (size_t)b * bb + at];
                    uint16_t d = (uint16_t)(0x1c00u + g() % 0x0800u);
                    if (sc_mode == 1) d = (uint16_t)(1u + g() % 0x3ffu);
                    if (sc_mode == 2) {
                        d = (uint16_t)(g() & 0xffffu);
                        if (((d >> 10) & 0x1fu) == 0x1fu) d = (uint16_t)(d ^ 0x2000u);   /* no infinity or NaN */
                    }
                    p[0] = (uint8_t)(d & 0xffu);
                    p[1] = (uint8_t)(d >> 8);
                }
        if (ty.type == 29)   /* iq1_m has no d field: its top nibbles are in the scale words; a normal small f16 */
            for (int n = 0; n < N; ++n)
                for (int b = 0; b < K / qk; ++b) {
                    uint8_t& hi = w[(size_t)n * rb + (size_t)b * bb + offsetof(lq::ggml::block_iq1_m, scales) + 7];
                    hi = (uint8_t)((hi & 0x0Fu) | 0x10u);
                }
        v.resize((size_t)N * K);
        for (int n = 0; n < N; ++n) dq(&w[(size_t)n * rb], &v[(size_t)n * K], K);
    }
};

using Dev = RadDevPool;

std::vector<uint16_t> acts(int M, int K, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<uint16_t> x((size_t)M * K);
    for (auto& v : x) v = rad_f32_to_bf16(u(g));
    return x;
}

/* y[m, n] against sum_k x[m, k] w[n, k] in double. The WMMA kernel sums x times the offset codes
 * (128 + q for the K-quants) in f32 and applies the scales and mins per group, so its error is a few
 * hundred f32 ulps of the row's l1 norm at most; 32 K eps l1 allows that, and a misread block (a wrong
 * nibble, scale or min across a group) moves the row by more. Returns the worst |y - r| / l1. */
double held(const Wt& W, const std::vector<uint16_t>& x, int xrow, const uint16_t* y, const char* what) {
    const double eps32 = 1.1982616e-7, outr = 0.008;
    double worst = 0;
    for (int n = 0; n < W.N; ++n) {
        double r = 0, l1 = 0;
        for (int k = 0; k < W.K; ++k) {
            const double t = (double)W.v[(size_t)n * W.K + k] * rad_bf16_to_f32(x[(size_t)xrow * W.K + k]);
            r += t;
            l1 += std::fabs(t);
        }
        const double g = rad_bf16_to_f32(y[n]);
        CHECK(std::isfinite(g));
        if (!std::isfinite(g)) continue;
        worst = std::max(worst, std::fabs(g - r) / (l1 + 1e-30));
        const bool ok = std::fabs(g - r) <= 32.0 * eps32 * W.K * l1 + outr * std::fmax(std::fabs(g), std::fabs(r)) + 1e-30;
        if (!ok) fprintf(stderr, "    %s row %d col %d: got %.6g, want %.6g (l1 %.4g)\n", what, xrow, n, g, r, l1);
        CHECK(ok);
    }
    return worst;
}

/* gemm_nt_ggml at M rows (bf16 out). */
std::vector<uint16_t> gemm(const RadKernelInfo* kg, const Ty& ty, const Wt& W, const std::vector<uint16_t>& x, int M,
                           RadStream s) {
    Dev d;
    void* dw = d.put(W.w.data(), W.w.size(), s);
    void* dx = d.put(x.data(), (size_t)M * W.K * 2, s);
    void* dy = d.put(nullptr, (size_t)M * W.N * 2, s);
    RadTensor t[3] = { rad_tensor_2d(dx, RAD_BF16, M, W.K), rad_tensor_2d(dw, RAD_U8, W.N, W.rb),
                       rad_tensor_2d(dy, RAD_BF16, M, W.N) };
    std::vector<RadParam> p = { RAD_STR("type", ty.name), RAD_INT("M", M), RAD_INT("N", W.N), RAD_INT("K", W.K),
                                RAD_STR("dtype", "bf16") };
    RadArgs a{};
    a.t = t;
    a.n_t = 3;
    a.p = p.data();
    a.n_p = p.size();
    ENSURE_OK(kg->launch(&a, s));
    std::vector<uint16_t> y((size_t)M * W.N);
    ENSURE_OK(rad_memcpy_async(y.data(), dy, y.size() * 2, s));
    ENSURE_OK(rad_stream_sync(s));
    return y;
}

void dense(const RadKernelInfo* kg, const Ty& ty, RadStream s, int M = 64, int K = 512) {
    const int N = 296;   /* a whole 256-row block and a partial one */
    const Wt W(ty, N, K, 0x51u + ty.type);
    const auto x = acts(M, K, 0x61u + ty.type);
    const auto y = gemm(kg, ty, W, x, M, s);
    double worst = 0;
    for (int m = 0; m < M; ++m) worst = std::max(worst, held(W, x, m, &y[(size_t)m * N], "gemm"));
    fprintf(stderr, "    gemm %s M=%d N=%d K=%d: worst |y - ref| / l1 = %.3g\n", ty.name, M, N, K, worst);
}

/* moe_gemm_ggml over ne experts, tok tokens at top 2 (token order), slot `dropped` cut: every routed row
 * held to the reference for its token and expert, the dropped row zeros. */
void grouped(const RadKernelInfo* km, const RadKernelInfo* kg, const Ty& ty, RadStream s, int tok = 160, int K = 512) {
    const int ne = 8, N = 296, top_k = 2, T = tok * top_k, dropped = 3;
    const auto x = acts(tok, K, 0x71u + ty.type);
    std::mt19937 g(9 + ty.type);
    std::vector<std::vector<int>> by(ne);
    for (int t = 0; t < tok; ++t) {
        std::vector<int> p(ne);
        for (int i = 0; i < ne; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), g);
        for (int j = 0; j < top_k; ++j) by[p[j]].push_back(t * top_k + j);
    }
    std::vector<int32_t> sorted, off(ne + 1, 0);
    for (int e = 0; e < ne; ++e) {
        off[e] = (int32_t)sorted.size();
        for (int f : by[e]) sorted.push_back(f);
    }
    off[ne] = (int32_t)sorted.size();
    const auto routed = sorted;
    sorted[dropped] = -1;
    std::vector<Wt> ex;
    std::vector<uint8_t> all;
    for (int e = 0; e < ne; ++e) {
        ex.emplace_back(ty, N, K, 0x900u + 16u * ty.type + (unsigned)e);
        all.insert(all.end(), ex.back().w.begin(), ex.back().w.end());
    }
    const long long rb = ex[0].rb;
    Dev d;
    void* dw = d.put(all.data(), all.size(), s);
    void* dx = d.put(x.data(), x.size() * 2, s);
    void* dso = d.put(sorted.data(), sorted.size() * 4, s);
    void* dof = d.put(off.data(), off.size() * 4, s);
    void* dy = d.put(nullptr, (size_t)T * N * 2, s);
    RadTensor W{};
    W.data = dw;
    W.dtype = RAD_U8;
    W.rank = 3;
    W.shape[0] = ne; W.shape[1] = N; W.shape[2] = rb;
    W.stride[0] = N * rb; W.stride[1] = rb; W.stride[2] = 1;
    RadTensor so{}, of{};
    so.data = dso; so.dtype = RAD_I32; so.rank = 1; so.shape[0] = T; so.stride[0] = 1;
    of.data = dof; of.dtype = RAD_I32; of.rank = 1; of.shape[0] = ne + 1; of.stride[0] = 1;
    RadTensor t[5] = { rad_tensor_2d(dx, RAD_BF16, tok, K), W, so, of, rad_tensor_2d(dy, RAD_BF16, T, N) };
    std::vector<RadParam> p = { RAD_STR("type", ty.name), RAD_INT("N", N), RAD_INT("K", K),
                                RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
                                RAD_STR("a_order", "token"), RAD_STR("dtype", "bf16") };
    RadArgs a{};
    a.t = t;
    a.n_t = 5;
    a.p = p.data();
    a.n_p = p.size();
    REQUIRE_OK(km->launch(&a, s));
    std::vector<uint16_t> y((size_t)T * N);
    REQUIRE_OK(rad_memcpy_async(y.data(), dy, y.size() * 2, s));
    REQUIRE_OK(rad_stream_sync(s));
    double worst = 0;
    int rows = 0, same = 0;
    for (int e = 0; e < ne; ++e) {
        if (off[e + 1] == off[e]) continue;
        const auto ge = gemm(kg, ty, ex[e], x, tok, s);   /* past the band (160 rows) the dense WMMA kernel too */
        for (int i = off[e]; i < off[e + 1]; ++i) {
            const uint16_t* yr = &y[(size_t)i * N];
            if (i == dropped) {
                CHECK(std::all_of(yr, yr + N, [](uint16_t v) { return v == 0; }));
                continue;
            }
            const int tk = routed[i] / top_k;
            worst = std::max(worst, held(ex[e], x, tk, yr, "moe"));
            same += std::memcmp(yr, &ge[(size_t)tk * N], (size_t)N * 2) == 0;
            ++rows;
        }
    }
    fprintf(stderr, "    moe %s N=%d K=%d, %d experts, %d sorted rows: worst |y - ref| / l1 = %.3g; %d of %d rows "
                    "equal the dense GEMM's bit for bit\n", ty.name, N, K, ne, T, worst, same, rows);
}

}  // namespace

TEST(ggml_wm_device_rows_past_the_decode_bands_match_the_dequant) {
    if (!rad_has_device()) SKIP("explicit R9700 card run required");
    KernelPlugin lib;
    lib.open_named_or_throw("libr4d", false);
    RadStreamGuard s;
    /* The types a llama.cpp K-quant file's weights take (a Qwen4 Q5_K_M's experts are q5_K, with q8_0
     * ups and q6_K downs in places; some Q4_K_M files' gates and ups are iq4_xs), and q4_0, its MTP
     * block's. */
    const Ty types[] = {
        { "q8_0", 8,  { 0 } },
        { "q6_K", 14, { 208 } },
        { "q5_K", 13, { 0, 2 } },
        { "q4_0", 2,  { 0 } },
        { "q4_K", 12, { 0, 2 } },   /* a Q4_K_M file's experts */
        { "iq4_xs", 23, { 0 } },    /* QUASAR's and Unsloth's Q4_K_M: most gates and ups */
        { "q2_0", 42, { 0 } },      /* Ternary Bonsai (every code, the unused +2 too) */
        { "q1_0", 41, { 0 } },      /* Bonsai */
        { "q5_1", 7,  { 0, 2 } },   /* Unsloth's Qwen3.8-Flash-Next UD-Q4_K_XL: most down experts */
        { "q5_0", 6,  { 0 } },      /* Swift 1.5 Flash-Next Q4_K_M: down experts where Q4_K was asked */
        { "q4_1", 3,  { 0, 2 } },   /* Q4_1 files and the Q4_K_M mixes' small tensors */
        { "q2_K", 10, { 80, 82 } },
        { "q3_K", 11, { 108 } },
        { "iq2_xs", 17, { 0 } },
        { "iq2_s", 22, { 0 } },
        { "iq3_s", 21, { 0 } },
        { "iq1_m", 29, {} },        /* d in the scale words' top nibbles (Wt sets them) */
    };
    for (const Ty& ty : types) {
        const bool k256 = lq::ggml::plane_kind(ty.type)->block == 256;
        auto* kg = lib.row_or_throw(k256 ? "gemm_nt_ggml_qk256_tiled" : "gemm_nt_ggml_qk32_tiled");
        auto* km = lib.row_or_throw(k256 ? "moe_gemm_ggml_qk256_tiled" : "moe_gemm_ggml_qk32_tiled");
        dense(kg, ty, s);
        grouped(km, kg, ty, s);
        /* Whole blocks, not a multiple of 256: an odd count of 128-value slabs, which the WMMA kernel
         * takes for q8_0 and q5_1 (Flash-Next's down projections are K = 640; K = 128 is a lone slab),
         * and the tiled kernel for q2_0, q1_0 and q5_0 (no WMMA form; Swift 1.5's q5_0 downs). */
        if (ty.type == 42 || ty.type == 41 || ty.type == 7 || ty.type == 8 || ty.type == 6 || ty.type == 3) {
            dense(kg, ty, s, 64, 640);
            grouped(km, kg, ty, s, 160, 640);
        }
        if (ty.type == 7 || ty.type == 8 || ty.type == 3) {
            dense(kg, ty, s, 64, 128);
            grouped(km, kg, ty, s, 160, 128);
        }
    }
}

/* The same blocks inside the decode bands, where every type is read by its block decoder (Gg<T>: the
 * gemv kernel, the grouped GEMM's decode kernel, or the multi-row and bf16 WMMA forms for the types they
 * take): the dense GEMM at M = 4, the grouped one at 8 tokens at top 2 (16 sorted rows), held to the same
 * reference. */
TEST(ggml_device_rows_in_the_decode_bands_match_the_dequant) {
    if (!rad_has_device()) SKIP("explicit R9700 card run required");
    KernelPlugin lib;
    lib.open_named_or_throw("libr4d", false);
    RadStreamGuard s;
    const Ty types[] = {
        { "q8_0", 8,  { 0 } },  { "q6_K", 14, { 208 } }, { "q5_K", 13, { 0, 2 } },
        { "q4_0", 2,  { 0 } },  { "q4_K", 12, { 0, 2 } }, { "iq4_xs", 23, { 0 } },
        { "q2_0", 42, { 0 } },  { "q1_0", 41, { 0 } },    /* Prism's Bonsai files */
        { "q5_1", 7,  { 0, 2 } },                         /* Flash-Next's down experts */
        { "q5_0", 6,  { 0 } },                            /* Swift 1.5 Flash-Next's (Q4_K_M) */
        { "q4_1", 3,  { 0, 2 } },                         { "q2_K", 10, { 80, 82 } },
        { "q3_K", 11, { 108 } },                          { "iq2_xs", 17, { 0 } },
        { "iq2_s", 22, { 0 } },                           { "iq3_s", 21, { 0 } },
        { "iq1_m", 29, {} },
    };
    for (const Ty& ty : types) {
        const bool k256 = lq::ggml::plane_kind(ty.type)->block == 256;
        auto* kg = lib.row_or_throw(k256 ? "gemm_nt_ggml_qk256_gemv" : "gemm_nt_ggml_qk32_gemv");
        auto* km = lib.row_or_throw(k256 ? "moe_gemm_ggml_qk256_gemv" : "moe_gemm_ggml_qk32_gemv");
        dense(kg, ty, s, 4);
        grouped(km, kg, ty, s, 8);
    }
}

/* The K-quants' one-activation-row decode kernel (M = 1) against the eight-row form (M = 2, whose row 0 is the same
 * activation row): every output bit for bit, over scales that are normal (held to the dequantiser as above), subnormal
 * halves (the hardware half conversion must not flush them: held to the dequantiser too) and any finite half (bits
 * only). K = 2048, a partial block of rows. */
TEST(kquant_one_row_decode_equals_the_eight_row_form_bit_for_bit) {
    if (!rad_has_device()) SKIP("explicit R9700 card run required");
    KernelPlugin lib;
    lib.open_named_or_throw("libr4d", false);
    RadStreamGuard s;
    const Ty types[] = { { "q6_K", 14, { 208 } }, { "q5_K", 13, { 0, 2 } }, { "q4_K", 12, { 0, 2 } } };
    auto* kg = lib.row_or_throw("gemm_nt_ggml_qk256_gemv");
    const int N = 296, K = 2048;
    for (const Ty& ty : types)
        for (int mode = 0; mode < 3; ++mode) {
            const Wt W(ty, N, K, 0x2b1u + ty.type + 7u * (unsigned)mode, mode);
            const auto x = acts(2, K, 0x3c1u + ty.type);
            const std::vector<uint16_t> x1(x.begin(), x.begin() + K);
            const auto y1 = gemm(kg, ty, W, x1, 1, s);
            const auto y2 = gemm(kg, ty, W, x, 2, s);
            int diff = 0;
            for (int n = 0; n < N; ++n) diff += y1[(size_t)n] != y2[(size_t)n];
            fprintf(stderr, "    %s scales mode %d: %d of %d outputs differ between M=1 and the row 0 of M=2\n", ty.name, mode, diff, N);
            CHECK_EQ(diff, 0);
            if (mode < 2) held(W, x1, 0, y1.data(), "one-row");
        }
}

/* embed_lookup_planes_bf16 over a table as rad-convert imports llama.cpp's blocks (the codes plane and
 * an f16 scale a 32): Q5_0's i5 codes, five bits that straddle bytes (Swift 1.5 Flash-Next Q4_K_M's
 * n-gram table, 160 values a row), beside Q4_0's i4 and Q8_0's i8. Each gathered row is the
 * dequantiser's values (llama.cpp's formula, in f32) rounded once to bf16; an id outside the
 * vocabulary gives a zero row. A misread code moves a value by a whole step of d, far past the
 * one-ulp bound; the count equal bit for bit is reported. */
TEST(embed_lookup_planes_reads_packed_codes_as_the_dequant) {
    if (!rad_has_device()) SKIP("explicit R9700 card run required");
    KernelPlugin lib;
    lib.open_named_or_throw("libr4d", false);
    RadStreamGuard s;
    auto* ke = lib.row_or_throw("embed_lookup_planes_bf16");
    const Ty types[] = { { "q5_0", 6, { 0 } }, { "q4_0", 2, { 0 } }, { "q8_0", 8, { 0 } } };
    for (const Ty& ty : types) {
        const int V = 37, E = 160, M = 6;
        const Wt W(ty, V, E, 0xE5u + ty.type);
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(ty.type);
        const RadEncoding e = lq::ggml::encoding_of(k->type);
        std::vector<std::vector<uint8_t>> planes((size_t)e.n_planes);
        std::vector<int64_t> prb((size_t)e.n_planes, 0);
        for (int i = 0; i < e.n_planes; ++i) {
            int64_t pr = 0, pc = 0;
            rad_enc_plane_dims(&e.plane[i], V, E, &pr, &pc);
            prb[(size_t)i] = rad_enc_row_bytes(e.plane[i].dtype, pc);
            planes[(size_t)i].assign((size_t)(pr * prb[(size_t)i] + 8), 0);
        }
        std::vector<uint8_t*> row((size_t)e.n_planes);
        for (int r = 0; r < V; ++r) {
            for (int i = 0; i < e.n_planes; ++i) row[(size_t)i] = planes[(size_t)i].data() + r * prb[(size_t)i];
            k->unpack(W.w.data() + (size_t)r * W.rb, E / (int64_t)k->block, row.data());
        }
        const int ic = rad_enc_find(&e, "codes"), is = rad_enc_find(&e, "scale");
        REQUIRE(ic >= 0 && is >= 0 && e.n_planes == 2);
        const int G = (int)e.plane[is].block[1];
        const std::vector<int32_t> ids = { 3, 36, -1, 0, 37, 17 };
        Dev d;
        void* dt = d.put(ids.data(), ids.size() * 4, s);
        void* dc = d.put(planes[(size_t)ic].data(), planes[(size_t)ic].size(), s);
        void* ds = d.put(planes[(size_t)is].data(), planes[(size_t)is].size(), s);
        void* dx = d.put(nullptr, (size_t)M * E * 2, s);
        RadTensor t[5] = { rad_tensor_2d(dt, RAD_I32, 1, M), rad_tensor_2d(dc, e.plane[ic].dtype, V, E),
                           rad_tensor_2d(ds, e.plane[is].dtype, V, E / G), RadTensor{},
                           rad_tensor_2d(dx, RAD_BF16, M, E) };
        std::vector<RadParam> p = { RAD_INT("M", M), RAD_INT("n_embd", E), RAD_INT("n_vocab", V),
                                    RAD_INT("group", G), RAD_STR("dtype", "bf16") };
        RadArgs a{};
        a.t = t;
        a.n_t = 5;
        a.p = p.data();
        a.n_p = p.size();
        ENSURE_OK(ke->launch(&a, s));
        std::vector<uint16_t> y((size_t)M * E);
        ENSURE_OK(rad_memcpy_async(y.data(), dx, y.size() * 2, s));
        ENSURE_OK(rad_stream_sync(s));
        int exact = 0, bad = 0;
        for (int m = 0; m < M; ++m)
            for (int i = 0; i < E; ++i) {
                const int id = ids[(size_t)m];
                const float r = id >= 0 && id < V ? W.v[(size_t)id * E + i] : 0.0f;
                const uint16_t want = rad_f32_to_bf16(r), got = y[(size_t)m * E + i];
                const float g = rad_bf16_to_f32(got);
                exact += got == want;
                if (!(std::fabs(g - r) <= 0x1p-8f * std::fabs(r))) {
                    if (++bad <= 4)
                        fprintf(stderr, "    %s id %d col %d: got %.6g, want %.6g\n", ty.name, id, i, g, r);
                }
            }
        CHECK_EQ(bad, 0);
        fprintf(stderr, "    embed_lookup_planes %s (%s codes): %d of %d values bit for bit, %d outside one bf16 ulp\n",
                ty.name, rad_dtype_name(e.plane[ic].dtype), exact, M * E, bad);
    }
}

RAD_TEST_MAIN()
