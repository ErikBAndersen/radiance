/* cputail_trellis_test.cpp -- the CPU tail's trellis format (RAD_CPU_TAIL_FMT_TRELLIS_GATED) on the
 * host. L0: the gate_up trellis kernel and the w4nl64 down kernel, at every level this host has,
 * against references written from the formats' definitions (not from the kernels): widths 3 to 6, run
 * lengths 128 to 1024 rows with the tail-biting wrap, activations over the whole int8 range. L2 (host
 * harness): the worker pool end to end on a trellis layer. */
#include "rad_test.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "../core/runtime/cputail_state.h"
#include "../kernelcommon/rad_gpu_iqr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace rad;
using namespace rad_gpu_iqr;

namespace {

uint64_t g_seed = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_seed >> 33);
}
float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

/* ---- a trellis weight: random codes, the card's layout, and the answer from the definition ---- */

struct TW {
    int      B = 4, L = 16, lrun = 7;
    int64_t  N = 0, K = 0, nkb = 0;
    uint32_t A = 0, Bc = 0, word = 0;
    std::vector<uint8_t> codes;            /* [N][K] one B-bit code a byte, row-major (the host view) */
    std::vector<uint8_t> w;                /* the stored weight: tiles, then A and B */
    std::vector<uint8_t> s;                /* the stored scales: N f32 row scales, then the blocks' factors */
    std::vector<float>   rs, cf;
};

/* rad_iqr_layout.h's iqr_trellis_tile, the scalar form (lines 283-305), for one tile. */
void pack_tile(const uint8_t* rows /*16 rows, one code a byte, row pitch K*/, int64_t K, int B,
               int64_t nkb, uint8_t* out) {
    for (int64_t kb = 0; kb < nkb; ++kb) {
        uint8_t* u = out + kb * 256 * B;
        std::memset(u, 0, (size_t)(256 * B));
        uint64_t o = 0;
        for (int lane = 0; lane < 32; ++lane)
            for (int e = 0; e < 4; ++e) {
                const int64_t col = kb * 128 + 4 * lane + e;
                for (int q = 0; q < 16; ++q, o += (uint64_t)B) {
                    const uint32_t v = rows[(15 - q) * K + col];
                    for (int b = 0; b < B; ++b)
                        if (v >> b & 1u) u[(o + (uint64_t)b) >> 3] |= (uint8_t)(1u << ((o + (uint64_t)b) & 7u));
                }
            }
    }
}

TW make_tw(int B, int L, int lrun, int64_t N, int64_t K, bool unit_scales) {
    TW t;
    t.B = B; t.L = L; t.lrun = lrun; t.N = N; t.K = K; t.nkb = K / 128;
    Form f;
    f.kind = kTrellisMad; f.bits = (uint32_t)B; f.L = (uint32_t)L; f.lrun = (uint32_t)lrun;
    f.scale = kRowF32;
    t.word = word(f);
    t.codes.resize((size_t)(N * K));
    for (auto& c : t.codes) c = (uint8_t)(rnd() & ((1u << B) - 1u));
    t.A = rnd() | 1u; t.Bc = rnd();
    t.w.assign((size_t)weight_bytes(f, N, K) + 64, 0);
    for (int64_t rt = 0; rt < N / 16; ++rt)
        pack_tile(t.codes.data() + rt * 16 * K, K, B, t.nkb, t.w.data() + rt * t.nkb * unit_bytes(f));
    const uint32_t ab[2] = { t.A, t.Bc };
    std::memcpy(t.w.data() + aux_off(f, N, K), ab, 8);
    t.rs.resize((size_t)N);
    t.cf.resize((size_t)t.nkb);
    for (auto& v : t.rs) v = unit_scales ? 1.0f : 0.001f + 0.002f * (float)(rnd() % 1000u) / 1000.0f;
    for (auto& v : t.cf) v = unit_scales ? 1.0f : 0.5f + (float)(rnd() % 1000u) / 1000.0f;
    t.s.assign((size_t)scale_bytes(f, N, K) + 64, 0);
    std::memcpy(t.s.data(), t.rs.data(), (size_t)N * 4);
    std::memcpy(t.s.data() + cf_off(f, N, K), t.cf.data(), (size_t)t.nkb * 4);
    return t;
}

/* The integer dot of row n with the activations of one block, from the host view's definition: the
 * state of row r is the codes of rows r, r-1, ... (B bits each, the row's lowest) of its run, the
 * run wrapping, masked to L bits (libavx/avx_trellis.cpp's decode, rad_host_trellis.h). */
int32_t ref_dot(const TW& t, int64_t n, int64_t kb, const int8_t* a) {
    const int64_t run = (int64_t)1 << t.lrun, start = n - n % run;
    const int width = (t.L + t.B - 1) / t.B;
    int32_t dot = 0;
    for (int c = 0; c < 128; ++c) {
        uint32_t st = 0;
        for (int j = 0; j < width; ++j) {
            int64_t r = n - j;
            if (r < start) r += run;
            st |= (uint32_t)t.codes[(size_t)(r * t.K + kb * 128 + c)] << (j * t.B);
        }
        st &= (1u << t.L) - 1u;
        const uint32_t h = (st * (t.A & 0xFFFFFFu) + t.Bc) & 0x3F3F3F3Fu;
        const int v = (int)((h & 255u) + ((h >> 8) & 255u) + ((h >> 16) & 255u) + (h >> 24)) - 126;
        dot += v * (int32_t)a[c];
    }
    return dot;
}

struct Acts {
    int nr = 0, ash = 0;
    int64_t K = 0;
    std::vector<int8_t> q;                 /* [nr][K] */
    std::vector<float>  sc;                /* [nr][K/128] */
    std::vector<const int8_t*> aq;
    std::vector<const int32_t*> ab;
    std::vector<const float*> as;
    std::vector<int32_t> bias;
    CtRows rows() {
        aq.clear(); ab.clear(); as.clear();
        for (int r = 0; r < nr; ++r) {
            aq.push_back(q.data() + (size_t)r * K);
            ab.push_back(bias.data());
            as.push_back(sc.data() + (size_t)r * (K / 128));
        }
        return CtRows{ aq.data(), ab.data(), as.data(), nr, ash };
    }
};
Acts make_acts(int nr, int64_t K, int ash, int mode) {
    Acts a;
    a.nr = nr; a.K = K; a.ash = ash;
    a.q.resize((size_t)(nr * K));
    for (auto& c : a.q)
        c = mode == 1 ? (int8_t)-128 : mode == 2 ? (int8_t)127 : (int8_t)((int)(rnd() % 256u) - 128);
    a.sc.resize((size_t)(nr * (K / 128)));
    for (auto& s : a.sc) s = 0.004f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
    a.bias.assign((size_t)(K / 8 + 64), 0);
    return a;
}

/* Runs the format's gate_up kernel at `level` over [n0, n1) and compares with the definition. */
void check_gu(int level, int B, int L, int lrun, int64_t N, int64_t K, int nr, int ash, int mode,
              int64_t n0, int64_t n1, bool unit_scales) {
    const CtKernel* k = ct_find_kernel(RAD_CPU_TAIL_FMT_TRELLIS_GATED, level);
    REQUIRE(k != nullptr);
    TW t = make_tw(B, L, lrun, N, K, unit_scales);
    Acts a = make_acts(nr, K, ash, mode);
    if (unit_scales) std::fill(a.sc.begin(), a.sc.end(), 1.0f);
    CtJob jb{};
    jb.gu = (uint64_t)(uintptr_t)t.w.data();
    jb.gus = (uint64_t)(uintptr_t)t.s.data();
    CtFmtParams fp;
    fp.gu_word = t.word;
    std::vector<float> out((size_t)kCtMaxSlots * kCtChunkMax, -777.0f);
    k->gu(jb, n0, n1, N, K, a.rows(), fp, out.data());
    int bad = 0;
    double worst = 0;
    for (int r = 0; r < nr; ++r)
        for (int64_t n = n0; n < n1; ++n) {
            float acc = 0.f;
            for (int64_t kb = 0; kb < t.nkb; ++kb) {
                const int32_t dot = ref_dot(t, n, kb, a.q.data() + (size_t)r * K + kb * 128);
                acc += (float)dot * (a.sc[(size_t)(r * (K / 128) + (kb >> ash))] * t.cf[(size_t)kb]);
            }
            const float want = acc * t.rs[(size_t)n];
            const float got = out[(size_t)r * kCtChunkMax + (size_t)(n - n0)];
            const double d = std::fabs((double)got - (double)want);
            const double rel = d / std::max(1e-6, std::fabs((double)want));
            worst = std::max(worst, rel);
            const bool exact = unit_scales;           /* integer sums below 2^24: no rounding at all */
            if (exact ? got != want : (d > 1e-5 * std::max(1.0, std::fabs((double)want)) && rel > 1e-5)) ++bad;
        }
    if (bad)
        std::printf("trellis gu level %d B %d L %d run 2^%d nr %d ash %d mode %d: %d bad, worst rel %.3e\n",
                    level, B, L, lrun, nr, ash, mode, bad, worst);
    CHECK_EQ(bad, 0);
}

bool have_avx2() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }

}  // namespace

TEST(the_trellis_gate_up_kernels_match_the_definition_for_every_width_and_run_length) {
    if (!have_avx2()) SKIP("the host has no AVX2 + FMA");
    const int levels[2] = { 3, kCtLvScalar };
    for (int level : levels)
        for (int B = 3; B <= 6; ++B)
            for (int lrun : { 7, 8, 9, 10 }) {
                const int64_t N = (int64_t)1 << (lrun == 7 ? 8 : lrun);   /* two runs of 128; one of the others */
                const int64_t K = level == kCtLvScalar ? 256 : 384;
                check_gu(level, B, 16, lrun, N, K, 1, 0, 0, 0, std::min<int64_t>(N, 128), false);
                /* the last chunk, whose first tile's neighbour is the run's last tile: the wrap */
                check_gu(level, B, 16, lrun, N, K, 3, 1, 0, N - 128, N, false);
            }
}

TEST(the_trellis_gate_up_integer_dot_is_exact_over_the_whole_activation_range) {
    if (!have_avx2()) SKIP("the host has no AVX2 + FMA");
    const int levels[2] = { 3, kCtLvScalar };
    for (int level : levels)
        for (int mode : { 1, 2, 0 })
            for (int nr : { 1, 2, 5 })
                for (int L : { 12, 16 })
                    check_gu(level, 4, L, 7, 256, 256, nr, 0, mode, 128, 256, true);
}

TEST(a_trellis_chunk_of_one_tile_and_a_partial_chunk_are_served) {
    if (!have_avx2()) SKIP("the host has no AVX2 + FMA");
    for (int level : { 3, (int)kCtLvScalar }) {
        check_gu(level, 5, 16, 7, 256, 256, 2, 0, 0, 16, 32, false);
        check_gu(level, 3, 15, 7, 256, 256, 4, 0, 0, 112, 144, false);
    }
}

/* ---- the w4nl64 down weight ---------------------------------------------------------------- */

namespace {

/* The card's int8 levels of the w4nl codebook against int8 activations (libr4d/r4d_args.h kW4nlI8). */
const double kLevel[16] = { 6, 17, 29, 42, 58, 74, 95, 116, -6, -17, -29, -42, -58, -74, -95, -116 };
const double kUnit = (double)(0x1p-13f * 0.18965f);

struct DW {
    int64_t N = 0, K = 0;
    std::vector<uint8_t> canon;   /* [N][K] one code a byte */
    std::vector<uint8_t> w;       /* stored: nibbles shuffled in each dword */
    std::vector<uint8_t> s;       /* [N][K/64] E4M3 */
};
DW make_dw(int64_t N, int64_t K) {
    DW d;
    d.N = N; d.K = K;
    d.canon.resize((size_t)(N * K));
    for (auto& c : d.canon) c = (uint8_t)(rnd() & 15u);
    d.w.assign((size_t)(N * K / 2 + 64), 0);
    /* Stored dword g of a row: byte j holds element 8g + j (low nibble) and 8g + j + 4 (high). */
    for (int64_t n = 0; n < N; ++n)
        for (int64_t g = 0; g < K / 8; ++g)
            for (int j = 0; j < 4; ++j)
                d.w[(size_t)(n * K / 2 + g * 4 + j)] = (uint8_t)(d.canon[(size_t)(n * K + g * 8 + j)] |
                                                          d.canon[(size_t)(n * K + g * 8 + j + 4)] << 4);
    d.s.resize((size_t)(N * K / 64));
    for (auto& e : d.s) {
        do e = (uint8_t)(0x20 + (rnd() % 0x30u)); while (e == 0x7F);   /* 2^-5 to 2^3: a finite scale */
        if (rnd() & 1u) e |= 0x80;
    }
    return d;
}

void check_dn(int level, int64_t N, int64_t K, int nr, int mode, int64_t n0, int64_t n1) {
    const CtKernel* k = ct_find_kernel(RAD_CPU_TAIL_FMT_TRELLIS_GATED, level);
    REQUIRE(k != nullptr);
    DW d = make_dw(N, K);
    Acts a = make_acts(nr, K, 0, mode);
    CtJob jb{};
    jb.dn = (uint64_t)(uintptr_t)d.w.data();
    jb.dns = (uint64_t)(uintptr_t)d.s.data();
    std::vector<float> out((size_t)kCtMaxSlots * kCtChunkMax, -777.0f);
    k->dn(jb, n0, n1, N, K, a.rows(), CtFmtParams{}, out.data());
    int bad = 0;
    double worst = 0;
    for (int r = 0; r < nr; ++r)
        for (int64_t n = n0; n < n1; ++n) {
            double acc = 0;
            for (int64_t g = 0; g < K / 64; ++g) {
                double sub = 0;
                for (int j = 0; j < 64; ++j)
                    sub += kLevel[d.canon[(size_t)(n * K + g * 64 + j)]] * (double)a.q[(size_t)(r * K + g * 64 + j)];
                const double sb = (double)rad_fp8e4m3_to_f32(d.s[(size_t)(n * (K / 64) + g)]) * kUnit;
                acc += sub * (double)a.sc[(size_t)(r * (K / 128) + g / 2)] * sb;
            }
            const double got = out[(size_t)r * kCtChunkMax + (size_t)(n - n0)];
            const double diff = std::fabs(got - acc);
            worst = std::max(worst, diff / std::max(1e-9, std::fabs(acc)));
            if (diff > 1e-4 * std::max(std::fabs(acc), 1e-3)) ++bad;
        }
    if (bad) std::printf("w4nl64 down level %d nr %d mode %d: %d bad, worst rel %.3e\n", level, nr, mode, bad, worst);
    CHECK_EQ(bad, 0);
}

}  // namespace

TEST(the_w4nl64_down_kernels_match_the_codebook_and_every_scale_a_64) {
    if (!have_avx2()) SKIP("the host has no AVX2 + FMA");
    for (int level : { 3, (int)kCtLvScalar })
        for (int mode : { 0, 1, 2 })
            for (int nr : { 1, 3, 6 })
                check_dn(level, 128, 640, nr, mode, 0, 64);
}

TEST(qfn_expert_shapes_gate_up_1280_by_2560_whole_and_down_2560_by_640) {
    if (!have_avx2()) SKIP("the host has no AVX2 + FMA");
    for (int level : { 3, (int)kCtLvScalar })
        for (int64_t n0 = 0; n0 < 1280; n0 += 128)       /* ten runs of 128, each its own chunk */
            check_gu(level, 4, 16, 7, 1280, 2560, 3, 1, 0, n0, n0 + 128, false);
    for (int level : { 3, (int)kCtLvScalar })
        for (int64_t n0 = 0; n0 < 2560; n0 += 64)
            check_dn(level, 2560, 640, 3, 0, n0, n0 + 64);
}

TEST(the_trellis_format_is_found_at_each_level_and_the_int8_format_uses_the_hosts_for_scalar) {
    CHECK(ct_find_kernel(RAD_CPU_TAIL_FMT_TRELLIS_GATED, 3) != nullptr);
    CHECK(ct_find_kernel(RAD_CPU_TAIL_FMT_TRELLIS_GATED, 1) == ct_find_kernel(RAD_CPU_TAIL_FMT_TRELLIS_GATED, 3));
    CHECK(ct_find_kernel(RAD_CPU_TAIL_FMT_TRELLIS_GATED, 2) == ct_find_kernel(RAD_CPU_TAIL_FMT_TRELLIS_GATED, 3));
    CHECK(ct_find_kernel(RAD_CPU_TAIL_FMT_TRELLIS_GATED, kCtLvScalar) != nullptr);
    /* The int8 format has no scalar kernel: a lookup at that level finds the host's best one. */
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        CHECK(ct_find_kernel(RAD_CPU_TAIL_FMT_INT8_GATED, kCtLvScalar) != nullptr);
    CHECK(ct_find_kernel(99, 3) == nullptr);
    const CtFormat* f = ct_find_format(RAD_CPU_TAIL_FMT_TRELLIS_GATED);
    REQUIRE(f != nullptr);
    CHECK(!f->card_fallback);
    CHECK(ct_find_format(RAD_CPU_TAIL_FMT_INT8_GATED)->card_fallback);
    /* QFN's layer is within the limits of a format that has no on-card recompute, where the int8
     * format's fallback tile (512 wide) refuses it. */
    const rad_weight parts[4] = { 1, 2, 3, 4 };
    RadCpuTail d{};
    d.layer = 3; d.rows = 1; d.top_k = 10; d.n_reg = 512; d.a_group = 128;
    d.n_embd = 2560; d.wq[0] = d.wq[1] = 640; d.wmax = 640;
    d.parts = parts;
    CHECK(ct_post_refusal(d, nullptr) == 13);
    d.format = RAD_CPU_TAIL_FMT_TRELLIS_GATED;
    CHECK(ct_post_refusal(d, nullptr) == 0);
    d.format = 77;
    std::string why;
    CHECK(ct_post_refusal(d, &why) == 15);
}

/* ---- the worker pool end to end on a trellis layer (L2 host harness) ------------------------ */

namespace {

struct Pool {
    CtState x;
    std::unique_ptr<CtBox> box{ new CtBox() };
    alignas(64) uint32_t done[16] = {};
    std::vector<uint16_t> plane;
    CtStats st{};
    explicit Pool(int nthr) {
        x.rank = 0; x.nthr = nthr; x.box = box.get(); x.done = done;
        plane.assign((size_t)kCtMaxSlots * kCtMaxEmbd, 0xFFFF);
        x.plane = plane.data(); x.hst = &st;
        x.layers.resize(kCtMaxLayers);
        x.a_q.assign((size_t)kCtMaxRows * kCtMaxEmbd, 0);
        x.a_bias.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 8), 0);
        x.a_sc.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 128), 0.f);
        x.gbuf.assign((size_t)kCtMaxSlots * 2 * kCtMaxFf, 0.f);
        x.q_q.assign((size_t)kCtMaxSlots * kCtMaxFf, 0);
        x.q_bias.assign((size_t)kCtMaxSlots * (kCtMaxFf / 8), 0);
        x.q_sc.assign((size_t)kCtMaxSlots * (kCtMaxFf / 128), 0.f);
        x.last_log_ns = rad_mono_ns();
        x.eng_idle.store(0);
        for (int i = 0; i < nthr; ++i) x.thr.emplace_back([this, i] { ct_worker(x, i); });
    }
    ~Pool() { ct_stop_workers(x); }
    bool wait_done(uint32_t seq, int ms) {
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(done, __ATOMIC_ACQUIRE) != seq)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) return false;
        return true;
    }
};

}  // namespace

TEST(the_pool_serves_a_trellis_layer_with_the_tails_arithmetic) {
    if (!have_avx2()) SKIP("the host has no AVX2 + FMA");
    const int64_t E = 512, fc = 256;                  /* n_embd and the class width; N = 512 gate_up rows */
    const int rows = 3, top_k = 2;
    /* one expert a class; each token takes both */
    TW gu[2] = { make_tw(4, 16, 7, 2 * fc, E, false), make_tw(4, 16, 7, 2 * fc, E, false) };
    DW dn[2] = { make_dw(E, fc), make_dw(E, fc) };
    Pool p(4);
    const int layer = 5;
    CtLayer& L = p.x.layers[(size_t)layer];
    L.format = RAD_CPU_TAIL_FMT_TRELLIS_GATED;
    L.fp.gu_word = gu[0].word;
    L.fp_set = true;
    L.wq[0] = L.wq[1] = fc; L.wmax = fc; L.bound = true; L.n_ok = 2; L.seen = true;
    CtBox* b = p.box.get();
    int row = 0;
    b->n_jobs = 2;
    for (int j = 0; j < 2; ++j) {
        CtJob& o = b->jobs[j];
        o.gu = (uint64_t)(uintptr_t)gu[j].w.data(); o.gus = (uint64_t)(uintptr_t)gu[j].s.data();
        o.dn = (uint64_t)(uintptr_t)dn[j].w.data(); o.dns = (uint64_t)(uintptr_t)dn[j].s.data();
        o.cls = j; o.row0 = row; o.n = rows; o.pad = 0;
        for (int t = 0; t < rows; ++t) b->slot[row++] = t * top_k + j;
    }
    b->rows = rows; b->top_k = top_k; b->layer = layer; b->n_embd = (int32_t)E; b->a_group = 128; b->check = 0;
    Acts a = make_acts(rows, E, 0, 0);
    std::memcpy(b->aq, a.q.data(), a.q.size());
    std::memcpy(b->as, a.sc.data(), a.sc.size() * sizeof(float));
    __atomic_store_n(&b->seq, 1u, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(1, 5000));

    /* The reference: the tail's chain with the formats' definitions. */
    double d2 = 0, r2 = 0;
    row = 0;
    for (int j = 0; j < 2; ++j)
        for (int t = 0; t < rows; ++t, ++row) {
            const int8_t* aq = a.q.data() + (size_t)t * E;
            std::vector<float> g((size_t)(2 * fc));
            for (int64_t n = 0; n < 2 * fc; ++n) {
                float acc = 0.f;
                for (int64_t kb = 0; kb < E / 128; ++kb)
                    acc += (float)ref_dot(gu[j], n, kb, aq + kb * 128) * (a.sc[(size_t)(t * (E / 128) + kb)] * gu[j].cf[(size_t)kb]);
                g[(size_t)n] = bfr(acc * gu[j].rs[(size_t)n]);
            }
            std::vector<float> v((size_t)fc);
            for (int64_t i = 0; i < fc; ++i) v[(size_t)i] = bfr(g[(size_t)i] / (1.0f + std::exp(-g[(size_t)i])) * g[(size_t)(fc + i)]);
            std::vector<int8_t> q((size_t)fc);
            std::vector<float> qs((size_t)(fc / 128));
            for (int64_t bk = 0; bk < fc / 128; ++bk) {
                float* pv = v.data() + bk * 128;
                for (int h = 1; h < 128; h <<= 1)
                    for (int i = 0; i < 128; i += 2 * h)
                        for (int jj = i; jj < i + h; ++jj) { const float l = pv[jj], r = pv[jj + h]; pv[jj] = l + r; pv[jj + h] = l - r; }
                float amax = 0.f;
                for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(pv[i]));
                const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
                for (int i = 0; i < 128; ++i) q[(size_t)(bk * 128 + i)] = (int8_t)std::nearbyint(std::min(127.f, std::max(-127.f, pv[i] * inv)));
                qs[(size_t)bk] = sc;
            }
            for (int64_t n = 0; n < E; ++n) {
                double acc = 0;
                for (int64_t g64 = 0; g64 < fc / 64; ++g64) {
                    double sub = 0;
                    for (int jj = 0; jj < 64; ++jj)
                        sub += kLevel[dn[j].canon[(size_t)(n * fc + g64 * 64 + jj)]] * (double)q[(size_t)(g64 * 64 + jj)];
                    acc += sub * (double)qs[(size_t)(g64 / 2)] * ((double)rad_fp8e4m3_to_f32(dn[j].s[(size_t)(n * (fc / 64) + g64)]) * kUnit);
                }
                const double got = rad_bf16_to_f32(p.plane[(size_t)(row * E + n)]);
                d2 += (got - acc) * (got - acc);
                r2 += acc * acc;
            }
        }
    const double rel = std::sqrt(d2 / std::max(r2, 1e-30));
    std::printf("trellis pool: rel L2 %.3e over %d tail rows\n", rel, row);
    CHECK(rel < 1e-2);
}

/* ---- L3: the kernels' rate at QFN's shapes (RAD_TRELLIS_BENCH=1; run it on node 1 under the bench lock) --- */

#include <atomic>
#include <cstdlib>
#include <sstream>
#include <thread>

TEST(trellis_kernel_rate_at_qfn_shapes_when_asked_for) {
    if (!std::getenv("RAD_TRELLIS_BENCH")) SKIP("set RAD_TRELLIS_BENCH=1 for the rate figures");
    if (!have_avx2()) SKIP("the host has no AVX2 + FMA");
    const int level = std::getenv("RAD_TRELLIS_LEVEL") ? std::atoi(std::getenv("RAD_TRELLIS_LEVEL")) : 3;
    const CtKernel* k = ct_find_kernel(RAD_CPU_TAIL_FMT_TRELLIS_GATED, level);
    REQUIRE(k != nullptr);
    const int64_t fc = 640, E = 2560;
    const int nexp = std::getenv("RAD_TRELLIS_EXPERTS") ? std::atoi(std::getenv("RAD_TRELLIS_EXPERTS")) : 96;
    const int nr = std::getenv("RAD_TRELLIS_ROWS") ? std::atoi(std::getenv("RAD_TRELLIS_ROWS")) : 1;
    TW g0 = make_tw(4, 16, 7, 2 * fc, E, false);
    DW d0 = make_dw(E, fc);
    struct Ex { std::vector<uint8_t> gu, gus, dn, dns; };
    std::vector<Ex> ex((size_t)nexp);
    for (auto& e : ex) {                               /* distinct addresses, same bytes */
        e.gu = g0.w; e.gus = g0.s; e.dn = d0.w; e.dns = d0.s;
    }
    Acts ag = make_acts(nr, E, 0, 0), ad = make_acts(nr, fc, 0, 0);
    CtFmtParams fp;
    fp.gu_word = g0.word;
    const double bytes_gu = (double)(g0.w.size() - 64 + g0.s.size() - 64), bytes_dn = (double)(d0.w.size() - 64 + d0.s.size());
    std::vector<int> tl;
    {
        std::stringstream ss(std::getenv("RAD_TRELLIS_THREADS") ? std::getenv("RAD_TRELLIS_THREADS") : "1,8,16,20");
        std::string tok;
        while (std::getline(ss, tok, ',')) tl.push_back(std::atoi(tok.c_str()));
    }
    for (int what = 0; what < 3; ++what)               /* 0 gate_up, 1 down, 2 both */
        for (int T : tl) {
            double best = 1e30;
            for (int rep = 0; rep < 4; ++rep) {
                std::atomic<int> next{ 0 };
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<std::thread> th;
                for (int t = 0; t < T; ++t)
                    th.emplace_back([&] {
                        std::vector<float> out((size_t)nr * kCtChunkMax);
                        CtRows ra = ag.rows(), rd = ad.rows();
                        for (;;) {
                            const int i = next.fetch_add(1);
                            if (i >= nexp) break;
                            CtJob jb{};
                            jb.gu = (uint64_t)(uintptr_t)ex[(size_t)i].gu.data();
                            jb.gus = (uint64_t)(uintptr_t)ex[(size_t)i].gus.data();
                            jb.dn = (uint64_t)(uintptr_t)ex[(size_t)i].dn.data();
                            jb.dns = (uint64_t)(uintptr_t)ex[(size_t)i].dns.data();
                            if (what != 1)
                                for (int64_t n = 0; n < 2 * fc; n += 128)
                                    k->gu(jb, n, std::min<int64_t>(n + 128, 2 * fc), 2 * fc, E, ra, fp, out.data());
                            if (what != 0)
                                for (int64_t n = 0; n < E; n += 64)
                                    k->dn(jb, n, std::min<int64_t>(n + 64, E), E, fc, rd, fp, out.data());
                        }
                    });
                for (auto& t : th) t.join();
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (rep > 0) best = std::min(best, s);   /* the first pass warms the pages */
            }
            const double bytes = (what != 1 ? bytes_gu : 0) + (what != 0 ? bytes_dn : 0);
            std::printf("BENCH level %d %s threads %2d rows %d: %.3f ms/expert-pass %.1f us an expert, %.2f GB/s of weights\n",
                        level, what == 0 ? "gate_up" : what == 1 ? "down   " : "both   ", T, nr,
                        best * 1e3, best / nexp * 1e6 * T, bytes * nexp / best * 1e-9);
        }
}

RAD_TEST_MAIN()
