/* quant_algo_test.cpp -- libquant's calibrated algorithms (GPTQ act order, AWQ, AutoRound,
 * ParoQuant), each against round-to-nearest on the same grid.
 *
 * The metric is what they all minimise: the layer's output error, the quadratic form
 * sum_r (w_hat_r - w_r) H (w_hat_r - w_r)^T, where H is the Gram of a synthetic input whose
 * channels are as uneven as a real layer's (a few carry most of the energy; neighbours
 * correlate). The weight is decoded through the core's decoder, so a transform or column scale
 * the reader fails to undo shows up as an error of order one. Each algorithm also runs at one and
 * four threads and must produce the same bytes, since its output is a file.
 */
#include "quant_fixture.h"

#include <dlfcn.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

using namespace rad;
using namespace qfix;

namespace {

constexpr int64_t kR = 64, kC = 256, kT = 4096;

/* The input: per-channel energy spread over two decades, a few channels ten times the rest, and
 * each channel mixed with its neighbours. */
std::vector<float> gram() {
    const std::vector<float> z = draw(kT * kC, 101);
    std::vector<float> amp((size_t)kC);
    for (int64_t c = 0; c < kC; ++c)
        amp[(size_t)c] = (float)std::pow(10.0, (double)((c * 37) % kC) / kC * 2.0) *
                         ((c % 31 == 3) ? 10.0f : 1.0f);
    std::vector<float> x((size_t)(kT * kC));
    for (int64_t t = 0; t < kT; ++t)
        for (int64_t c = 0; c < kC; ++c) {
            const float* zr = &z[(size_t)(t * kC)];
            const float v = zr[c] + 0.5f * zr[(c + 1) % kC] + 0.25f * zr[(c + 7) % kC];
            x[(size_t)(t * kC + c)] = v * amp[(size_t)c];
        }
    std::vector<double> h((size_t)(kC * kC), 0.0);
    for (int64_t t = 0; t < kT; ++t)
        for (int64_t i = 0; i < kC; ++i) {
            const double xi = x[(size_t)(t * kC + i)];
            for (int64_t j = 0; j < kC; ++j) h[(size_t)(i * kC + j)] += xi * x[(size_t)(t * kC + j)];
        }
    std::vector<float> hf(h.size());
    for (size_t i = 0; i < h.size(); ++i) hf[i] = (float)h[i];
    return hf;
}

const std::vector<float>& H() {
    static const std::vector<float> h = gram();
    return h;
}

/* A calibration directory holding kName's Gram, made once and removed at exit. */
const std::string& calib_dir() {
    static const struct Dir {
        TempDir t{ "rad_quant_algo" };
        std::string d, gram;
        Dir() {
            d = t.path;
            gram = d + "/gram.r0.blk.2.attn_q.bin";
            write_gram(gram, kC, kT, H());
        }
    } dir;
    return dir.d;
}

/* Byte-identical results: as many planes, each equal. */
bool same_planes(const Quantised& a, const Quantised& b) {
    if (a.enc.n_planes != b.enc.n_planes) return false;
    for (int i = 0; i < a.enc.n_planes; ++i)
        if (a.planes[(size_t)i] != b.planes[(size_t)i]) return false;
    return true;
}

double out_err(const std::vector<float>& w, const std::vector<float>& d) {
    double e = 0.0;
    const std::vector<float>& h = H();
    for (int64_t r = 0; r < kR; ++r)
        for (int64_t i = 0; i < kC; ++i) {
            const double di = (double)d[(size_t)(r * kC + i)] - w[(size_t)(r * kC + i)];
            if (di == 0.0) continue;
            double hi = 0.0;
            for (int64_t j = 0; j < kC; ++j)
                hi += (double)h[(size_t)(i * kC + j)] *
                      ((double)d[(size_t)(r * kC + j)] - w[(size_t)(r * kC + j)]);
            e += di * hi;
        }
    return e;
}

const std::vector<float>& weight() {
    static const std::vector<float> w = draw(kR * kC, 102, 6.0f);
    return w;
}

const char* kName = "blk.2.attn_q.weight";

/* The thread count of the OpenMP runtime the plugin loaded, so a run can be repeated at another. */
void threads(int n) {
    using Fn = void (*)(int);
    if (Fn f = (Fn)dlsym(RTLD_DEFAULT, "omp_set_num_threads")) f(n);
}

/* rtn, then the algorithm, on the same grid; the algorithm decoded, its output error below rtn's
 * by `margin`, and its bytes the same at one thread and at four. */
void beats_rtn(const char* algo, Opts grid, Opts extra, double margin, const char* want_enc) {
    const std::vector<float>& w = weight();
    Quantised r = quantise(quantizer("rtn"), grid, kName, kR, kC, w);
    REQUIRE_EQ(r.status, RAD_OK);
    Opts o = grid;
    for (size_t i = 0; i < extra.p.size(); ++i) {
        if (extra.p[i].kind == RAD_P_STR) o.s(extra.keys[i].c_str(), extra.vals[i].c_str());
        else if (extra.p[i].kind == RAD_P_INT) o.i(extra.keys[i].c_str(), extra.p[i].ival);
        else o.f(extra.keys[i].c_str(), extra.p[i].dval);
    }
    o.s("calib", calib_dir().c_str());
    threads(1);
    Quantised a = quantise(quantizer(algo), o, kName, kR, kC, w);
    threads(4);
    Quantised b = quantise(quantizer(algo), o, kName, kR, kC, w);
    REQUIRE_EQ(a.status, RAD_OK);
    REQUIRE_EQ(b.status, RAD_OK);
    if (want_enc) CHECK_EQ(enc_name(a.enc), std::string(want_enc));
    CHECK(same_planes(a, b));
    const std::vector<float> dr = decode(r, kR, kC), da = decode(a, kR, kC);
    REQUIRE(!da.empty());
    const double er = out_err(w, dr), ea = out_err(w, da);
    std::fprintf(stderr, "    %s: output error %.4g of rtn's, weight error %.4f (rtn %.4f)\n",
                 algo, ea / er, rel_err(w, da), rel_err(w, dr));
    CHECK(ea < er * margin);
}

}  /* namespace */

TEST(the_calibrated_quantisers_are_in_the_registry) {
    NEED_LIBQUANT();
    for (const char* q : { "awq", "autoround", "paroquant", "cast" }) CHECK(quantizer(q) != nullptr);
}

TEST(gptq_act_order_stores_the_permutation_it_quantised_in) {
    NEED_LIBQUANT();
    const std::vector<float>& w = weight();
    Opts o;
    o.s("codes", "i4").i("group", 32).s("scale", "f16").i("act_order", 1)
     .s("calib", calib_dir().c_str());
    Quantised q = quantise(quantizer("gptq"), o, kName, kR, kC, w);
    REQUIRE_EQ(q.status, RAD_OK);
    CHECK_EQ(enc_name(q.enc), std::string("i4*f16[1x32]/perm"));
    /* the permutation is the columns by descending Hessian diagonal */
    std::vector<int32_t> perm((size_t)kC);
    std::memcpy(perm.data(), q.planes[2].data(), (size_t)kC * 4);
    int bad = 0;
    for (int64_t j = 1; j < kC; ++j)
        bad += H()[(size_t)(perm[(size_t)j - 1] * (kC + 1))] < H()[(size_t)(perm[(size_t)j] * (kC + 1))];
    CHECK_EQ(bad, 0);
    Opts n;
    n.s("codes", "i4").i("group", 32).s("scale", "f16").s("calib", calib_dir().c_str());
    Opts m;
    m.s("codes", "i4").i("group", 32).s("scale", "f16");
    Quantised g = quantise(quantizer("gptq"), n, kName, kR, kC, w);
    Quantised r = quantise(quantizer("rtn"), m, kName, kR, kC, w);
    const double ea = out_err(w, decode(q, kR, kC)), eg = out_err(w, decode(g, kR, kC));
    const double er = out_err(w, decode(r, kR, kC));
    std::fprintf(stderr, "    output error of rtn's: gptq %.4f, gptq act order %.4f\n", eg / er,
                 ea / er);
    CHECK(ea < er * 0.8);
}

/* The width-n Hadamard over each n-block of a row, unnormalised: libquant's own butterflies, in
 * its order, so a file this writes is the bytes libquant would make of the model-domain one. */
void fwht_rows(std::vector<double>& h, int64_t k, int64_t n) {
    for (int64_t r = 0; r < k; ++r) {
        double* v = h.data() + r * k;
        for (int64_t b0 = 0; b0 < k; b0 += n)
            for (int64_t s = 1; s < n; s *= 2)
                for (int64_t i = b0; i < b0 + n; i += 2 * s)
                    for (int64_t j = i; j < i + s; ++j) {
                        const double x = v[j], y = v[j + s];
                        v[j] = x + y;
                        v[j + s] = x - y;
                    }
    }
}

TEST(a_hessian_is_brought_into_the_domain_its_grid_quantises_in) {
    /* The same Gram as the model's input (domain 0, a bf16 model's tap) and rotated by the
     * width-128 Hadamard (domain 128, a rotated container's tap). A rotated grid must quantise
     * byte-identically against either file, since the reader rotates the first exactly as the
     * second was rotated; an unrotated grid against the rotated file is checked below. */
    NEED_LIBQUANT();
    const std::vector<float>& hf = H();
    std::vector<double> h(hf.begin(), hf.end());
    fwht_rows(h, kC, 128);
    std::vector<double> t((size_t)(kC * kC));
    for (int64_t r = 0; r < kC; ++r)
        for (int64_t c = 0; c < kC; ++c) t[(size_t)(c * kC + r)] = h[(size_t)(r * kC + c)];
    fwht_rows(t, kC, 128);
    std::vector<float> rot((size_t)(kC * kC));
    for (int64_t r = 0; r < kC; ++r)
        for (int64_t c = 0; c < kC; ++c) rot[(size_t)(r * kC + c)] = (float)t[(size_t)(c * kC + r)];

    const TempDir td("rad_quant_dom");
    const std::string dm = td.path;
    REQUIRE(write_gram(dm + "/gram.r0.blk.2.attn_q.bin", kC, kT, rot, 128));

    auto run = [&](const std::string& dir, bool rotated) {
        Opts o;
        o.s("codes", "i4").i("group", 128).s("scale", "f16").s("calib", dir.c_str());
        if (rotated) o.s("transform", "fwht128");
        return quantise(quantizer("gptq"), o, kName, kR, kC, weight());
    };
    const Quantised a = run(calib_dir(), true), b = run(dm, true);
    REQUIRE_EQ(a.status, RAD_OK);
    REQUIRE_EQ(b.status, RAD_OK);
    CHECK(same_planes(a, b));

    /* The way back: a rotated file read for an unrotated grid is the model's Gram up to the
     * rounding of a rotation there and back, so the two results are nearly equal. */
    const Quantised c = run(calib_dir(), false), d = run(dm, false);
    REQUIRE_EQ(c.status, RAD_OK);
    REQUIRE_EQ(d.status, RAD_OK);
    const double ec = out_err(weight(), decode(c, kR, kC)), ed = out_err(weight(), decode(d, kR, kC));
    std::fprintf(stderr, "    unrotated grid: model-domain %.6g, back from rotated %.6g\n", ec, ed);
    CHECK(std::fabs(ec - ed) <= 1e-3 * ec);
}

TEST(a_weight_the_calib_dir_lacks_is_counted_for_the_tool) {
    /* A calib dir without this weight's stem: the fit still rounds to nearest, as it always has
     * and with the same bytes, but the plugin remembers the miss per weight so rad-convert can
     * total them at the end of the run (rad_quant.h, RadQuantCalibMissesFn). The per-stem stderr
     * line alone hides in a multi-hour log; this is what puts the tale in the container. */
    NEED_LIBQUANT();
    void* lib = dlopen((home() + "/quantizers/libquant.so").c_str(), RTLD_NOLOAD | RTLD_NOW);
    REQUIRE(lib != nullptr);
    const auto fn = (RadQuantCalibMissesFn)dlsym(lib, "rad_quant_calib_misses");
    REQUIRE(fn != nullptr);

    int got = 0;
    const int before = fn(nullptr, 0, &got);
    REQUIRE(before >= 0);

    Opts o;
    o.s("codes", "i4").i("group", 128).s("scale", "f16").s("calib", calib_dir().c_str());
    const Quantised q = quantise(quantizer("gptq"), o, "blk.9.attn_q.weight", kR, kC, weight());
    REQUIRE_EQ(q.status, RAD_OK);

    CHECK_EQ(fn(nullptr, 0, &got), before + 1);
    const char* nm[64] = {};
    fn(nm, 64, &got);
    bool listed = false;
    for (int i = 0; i < got; ++i)
        if (std::strcmp(nm[i], "blk.9.attn_q.weight") == 0) listed = true;
    CHECK(listed);
}

TEST(an_expert_reads_its_own_hessian_before_its_layers) {
    /* A layer's pooled Gram and one expert's own (the pooled one with its channels reversed). An
     * expert with its own file quantises exactly as against that Gram alone, whatever rank wrote
     * it. An expert with no own file, or one whose file has fewer rows than libquant trusts,
     * quantises exactly as against the pooled Gram. The two results must differ, or the test
     * would prove nothing. */
    NEED_LIBQUANT();
    const std::vector<float>& pool = H();
    std::vector<float> own((size_t)(kC * kC));
    for (int64_t i = 0; i < kC; ++i)
        for (int64_t j = 0; j < kC; ++j)
            own[(size_t)(i * kC + j)] = pool[(size_t)((kC - 1 - i) * kC + (kC - 1 - j))];

    const TempDir t1("rad_quant_exp"), t2("rad_quant_own"), t3("rad_quant_pool");
    const std::string both = t1.path, only_own = t2.path, only_pool = t3.path;
    const std::vector<std::string> files = {
        both + "/gram.r0.blk.2.ffn_down_exps.bin", both + "/gram.r1.blk.2.ffn_down_exps.7.bin",
        both + "/gram.r0.blk.2.ffn_down_exps.9.bin", only_own + "/gram.r0.blk.2.ffn_down_exps.bin",
        only_pool + "/gram.r0.blk.2.ffn_down_exps.bin" };
    REQUIRE(write_gram(files[0], kC, kT, pool));
    /* libquant's lq::kOwnRowsPerK: the rows an own Gram needs, in units of K */
    constexpr int64_t kOwnRowsPerK = 4;
    REQUIRE(write_gram(files[1], kC, kOwnRowsPerK * kC, own));
    REQUIRE(write_gram(files[2], kC, kOwnRowsPerK * kC - 1, own));
    REQUIRE(write_gram(files[3], kC, kT, own));
    REQUIRE(write_gram(files[4], kC, kT, pool));

    auto run = [&](const std::string& dir, const char* name) -> Quantised {
        Opts o;
        o.s("codes", "i4").i("group", 32).s("scale", "f16").s("calib", dir.c_str());
        Quantised q = quantise(quantizer("gptq"), o, name, kR, kC, weight());
        CHECK_EQ(q.status, RAD_OK);
        return q;
    };
    const char* e7 = "blk.2.ffn_down_exps.7.weight";
    const char* e9 = "blk.2.ffn_down_exps.9.weight";
    const char* e11 = "blk.2.ffn_down_exps.11.weight";
    CHECK(same_planes(run(both, e7), run(only_own, e7)));
    CHECK(!same_planes(run(both, e7), run(only_pool, e7)));
    CHECK(same_planes(run(both, e9), run(only_pool, e9)));
    CHECK(same_planes(run(both, e11), run(only_pool, e11)));
}

TEST(a_vocabulary_heads_width_class_reads_the_heads_hessian) {
    /* A calibration run records the lm_head's input as `output`; the vocabulary-weighted head's
     * classes (output.k3, output.k4, ...) are rows of that one weight and quantise against it, as
     * a weight named `output` does. With no Gram at all GPTQ rounds to nearest, which differs. */
    NEED_LIBQUANT();
    const TempDir t("rad_quant_vhead"), e("rad_quant_novhead");
    REQUIRE(write_gram(t.path + "/gram.r0.output.bin", kC, kT, H()));
    auto run = [&](const std::string& dir, const char* name) -> Quantised {
        Opts o;
        o.s("codes", "i4").i("group", 32).s("scale", "f16").s("calib", dir.c_str());
        Quantised q = quantise(quantizer("gptq"), o, name, kR, kC, weight());
        CHECK_EQ(q.status, RAD_OK);
        return q;
    };
    CHECK(same_planes(run(t.path, "output.k4.weight"), run(t.path, "output.weight")));
    CHECK(!same_planes(run(t.path, "output.k4.weight"), run(e.path, "output.k4.weight")));
}

TEST(gptq_through_lapack_matches_the_loops) {
    /* Where OpenBLAS was found the factorisations go through LAPACK; RAD_LQ_LAPACK=0 takes the
     * single-threaded loops, the reference. The same Gram in two directories (the factor cache is
     * keyed by directory), one run each way: the output error agrees to rounding. Codes may
     * differ where error feedback lands on a rounding boundary. Without OpenBLAS both runs take
     * the loops and agree trivially. */
    NEED_LIBQUANT();
    const TempDir fast_dir("rad_quant_lapack"), loop_dir("rad_quant_loops");
    REQUIRE(write_gram(fast_dir.path + "/gram.r0.blk.2.attn_q.bin", kC, kT, H()));
    REQUIRE(write_gram(loop_dir.path + "/gram.r0.blk.2.attn_q.bin", kC, kT, H()));
    auto run = [&](const std::string& dir) {
        Opts o;
        o.s("codes", "i4").i("group", 32).s("scale", "f16").s("calib", dir.c_str());
        return quantise(quantizer("gptq"), o, kName, kR, kC, weight());
    };
    const Quantised fast = run(fast_dir.path);
    setenv("RAD_LQ_LAPACK", "0", 1);
    const Quantised loops = run(loop_dir.path);
    unsetenv("RAD_LQ_LAPACK");
    REQUIRE_EQ(fast.status, RAD_OK);
    REQUIRE_EQ(loops.status, RAD_OK);
    const double ef = out_err(weight(), decode(fast, kR, kC));
    const double el = out_err(weight(), decode(loops, kR, kC));
    std::fprintf(stderr, "    LAPACK %.9g, loops %.9g\n", ef, el);
    CHECK(std::fabs(ef - el) <= 1e-6 * el);
}

TEST(a_column_split_hessian_is_assembled_from_its_rank_parts) {
    /* Under tensor parallelism a down projection's tap sees one rank's K / 2 input columns, and each
     * rank writes the Gram of its own as `<stem>.part`. GPTQ against the two parts must quantise
     * exactly as against one whole file holding them block diagonally (the cross-rank products
     * zero, never formed). Parts that do not cover K are reported and the weight is rounded to
     * nearest, as with no calibration at all. */
    NEED_LIBQUANT();
    const std::vector<float>& h = H();
    const int64_t k2 = kC / 2;
    std::vector<float> p0((size_t)(k2 * k2)), p1((size_t)(k2 * k2)), whole((size_t)(kC * kC), 0.0f);
    for (int64_t i = 0; i < k2; ++i)
        for (int64_t j = 0; j < k2; ++j) {
            p0[(size_t)(i * k2 + j)] = h[(size_t)(i * kC + j)];
            p1[(size_t)(i * k2 + j)] = h[(size_t)((k2 + i) * kC + k2 + j)];
            whole[(size_t)(i * kC + j)] = p0[(size_t)(i * k2 + j)];
            whole[(size_t)((k2 + i) * kC + k2 + j)] = p1[(size_t)(i * k2 + j)];
        }
    const TempDir tp("rad_quant_parts"), tw("rad_quant_whole"), ts("rad_quant_short"),
                  tn("rad_quant_none");
    REQUIRE(write_gram(tp.path + "/gram.r0.blk.2.ffn_down.part.bin", k2, kT, p0));
    REQUIRE(write_gram(tp.path + "/gram.r1.blk.2.ffn_down.part.bin", k2, kT, p1));
    REQUIRE(write_gram(tw.path + "/gram.r0.blk.2.ffn_down.bin", kC, kT, whole));
    REQUIRE(write_gram(ts.path + "/gram.r0.blk.2.ffn_down.part.bin", k2, kT, p0));

    auto run = [&](const std::string& dir) -> Quantised {
        Opts o;
        o.s("codes", "i4").i("group", 32).s("scale", "f16").s("calib", dir.c_str());
        Quantised q = quantise(quantizer("gptq"), o, "blk.2.ffn_down.weight", kR, kC, weight());
        CHECK_EQ(q.status, RAD_OK);
        return q;
    };
    const Quantised parts = run(tp.path), one = run(tw.path), short_ = run(ts.path), none = run(tn.path);
    CHECK(same_planes(parts, one));
    CHECK(!same_planes(parts, none));
    CHECK(same_planes(short_, none));
}

TEST(awq_scales_the_columns_the_input_says_matter) {
    NEED_LIBQUANT();
    Opts g, x;
    g.s("codes", "i4").i("group", 64).s("scale", "f16");
    beats_rtn("awq", g, x, 0.9, "i4*f16[1x64]*f16[*x1]");
    /* asymmetric, and over a codebook */
    Opts g2, g3;
    g2.s("codes", "u3").s("zero", "u4").i("group", 64).s("scale", "f16");
    beats_rtn("awq", g2, x, 0.95, nullptr);
    g3.s("table", "nf4").i("group", 64).s("scale", "bf16");
    beats_rtn("awq", g3, x, 0.95, nullptr);
}

TEST(autoround_descends_below_round_to_nearest) {
    NEED_LIBQUANT();
    Opts g, x, g2;
    g.s("codes", "i4").i("group", 32).s("scale", "f16");
    x.i("iters", 60);
    beats_rtn("autoround", g, x, 0.8, "i4*f16[1x32]");
    g2.s("codes", "u2").s("zero", "u4").i("group", 64).s("scale", "f16");
    beats_rtn("autoround", g2, x, 0.9, nullptr);
}

TEST(paroquant_learns_a_rotation_the_reader_undoes) {
    NEED_LIBQUANT();
    Opts g, x;
    g.s("codes", "u4").s("zero", "u4").i("group", 128).s("scale", "f16");
    x.i("steps", 60).i("iters", 40).i("sample_rows", 32);
    beats_rtn("paroquant", g, x, 0.85, "u4*f16[1x128]-u4[1x128]/givens");
    /* the rotation alone, stage two off, is already below rounding to nearest */
    Opts x1;
    x1.i("steps", 60).i("iters", 0).i("sample_rows", 32);
    beats_rtn("paroquant", g, x1, 0.95, nullptr);
    /* the pairs: every stage a perfect matching inside each 128-channel group */
    Opts ident = g;
    ident.i("steps", 0).i("iters", 0);
    Quantised q = quantise(quantizer("paroquant"), ident, kName, kR, kC, weight());
    REQUIRE_EQ(q.status, RAD_OK);
    const int32_t* p = (const int32_t*)q.planes[4].data();
    int bad = 0;
    for (int s = 0; s < 8; ++s) {
        std::vector<int> seen((size_t)kC, 0);
        for (int64_t k = 0; k < kC; k += 2) {
            const int32_t a = p[s * kC + k], b = p[s * kC + k + 1];
            bad += a / 128 != b / 128 || a == b;
            ++seen[(size_t)a];
            ++seen[(size_t)b];
        }
        for (int v : seen) bad += v != 1;
    }
    CHECK_EQ(bad, 0);
}

/* A calibration file GPTQ cannot use is reported on stderr, by path and reason, and skipped; with
 * nothing usable the weight is rounded to nearest, byte for byte, and that is said too. The report
 * is the only sign of it in an hours-long conversion, so each reason is pinned: a file that is not
 * a Gram, one of another width, one cut short, domains that cannot both tile K, and a Hessian that
 * is not positive definite even damped. */
TEST(an_unusable_calibration_file_is_reported_and_gptq_rounds_to_nearest) {
    NEED_LIBQUANT();
    const int64_t R = 8, C = 128;
    const char* name = "blk.6.attn_k.weight";
    const std::vector<float> w = draw(R * C, 61, 4.0f);
    std::vector<float> spd((size_t)(C * C), 0.0f), neg((size_t)(C * C), 0.0f);
    for (int64_t i = 0; i < C; ++i) {
        spd[(size_t)(i * C + i)] = 2.0f;
        if (i + 1 < C) spd[(size_t)(i * C + i + 1)] = spd[(size_t)((i + 1) * C + i)] = 0.5f;
        neg[(size_t)(i * C + i)] = -1.0f;
    }
    Opts ro;
    ro.s("codes", "i4").i("group", 32).s("scale", "bf16");
    const Quantised rtn = quantise(quantizer("rtn"), ro, name, R, C, w);
    REQUIRE_EQ(rtn.status, RAD_OK);

    struct Bad {
        const char* what;
        const char* says;
        std::function<bool(const std::string&)> write;
    };
    const std::string file = "/gram.r0.blk.6.attn_k.bin";
    const Bad cases[] = {
        { "not a Gram", "is not a RADGRAM2 file", [&](const std::string& d) {
              FILE* f = std::fopen((d + file).c_str(), "wb");
              if (!f) return false;
              const char junk[64] = "RADGRAM1";
              std::fwrite(junk, 1, sizeof junk, f);
              return std::fclose(f) == 0; } },
        { "another width", "holds a 64-wide Hessian and this weight's K is 128",
          [&](const std::string& d) {
              return write_gram(d + file, 64, 100, std::vector<float>(64 * 64, 1.0f)); } },
        { "cut short", "is short", [&](const std::string& d) {
              if (!write_gram(d + file, C, 100, spd)) return false;
              return ::truncate((d + file).c_str(), 32 + 4 * C * C / 2) == 0; } },
        { "a domain that cannot tile K", "do not both tile K=128", [&](const std::string& d) {
              return write_gram(d + file, C, 100, spd, 96); } },
        { "not positive definite", "not positive definite even damped", [&](const std::string& d) {
              return write_gram(d + file, C, 100, neg); } },
    };
    for (const Bad& b : cases) {
        const TempDir dir("rad_quant_badcalib");
        REQUIRE(b.write(dir.path));
        Opts go;
        go.s("codes", "i4").i("group", 32).s("scale", "bf16").s("calib", dir.path.c_str());
        Quantised g;
        const std::string log = stderr_of([&] { g = quantise(quantizer("gptq"), go, name, R, C, w); });
        REQUIRE_EQ(g.status, RAD_OK);
        const bool said = has(log, b.says) && has(log, "rounding it to nearest");
        if (!said) std::fprintf(stderr, "    %s: %s", b.what, log.c_str());
        CHECK(said);
        CHECK(same_planes(g, rtn));
    }

    /* A usable file in the same place does move codes, so the equality above is the fallback's. */
    const TempDir dir("rad_quant_goodcalib");
    REQUIRE(write_gram(dir.path + file, C, 100, spd));
    Opts go;
    go.s("codes", "i4").i("group", 32).s("scale", "bf16").s("calib", dir.path.c_str());
    Quantised g;
    (void)stderr_of([&] { g = quantise(quantizer("gptq"), go, name, R, C, w); });
    REQUIRE_EQ(g.status, RAD_OK);
    CHECK(!same_planes(g, rtn));
}

TEST(a_calibrated_quantiser_refuses_a_grid_it_cannot_serve) {
    NEED_LIBQUANT();
    RadQuantWeight qw{};
    qw.name = kName;
    qw.rank = 2; qw.shape[0] = kR; qw.shape[1] = kC; qw.rows = kR; qw.cols = kC;
    RadEncoding e;
    auto refused = [&](const char* q, Opts o) {
        return quantizer(q)->encoding(o.data(), o.n(), &qw, &e) != RAD_OK;
    };
    { Opts o; o.s("codes", "i4").s("transform", "fwht128");              CHECK(refused("awq", o)); }
    { Opts o; o.s("codes", "fp4_e2m1").i("group", 32);                   CHECK(refused("autoround", o)); }
    { Opts o; o.s("codes", "i4").s("block", "128x128");                  CHECK(refused("autoround", o)); }
    { Opts o; o.s("codes", "i4").s("transform", "fwht128");              CHECK(refused("paroquant", o)); }
    { Opts o; o.s("codes", "i4").i("rot_group", 96);                     CHECK(refused("paroquant", o)); }
    { Opts o; o.s("codes", "i4").i("act_order", 1).s("transform", "fwht128"); CHECK(refused("gptq", o)); }
}

/* calib_rows recognizes TP-split .part.bin per-expert Grams (taking min rows across parts, not
 * summing duplicate TP rows) and ignores wrong-width own Grams so they fall back to the pooled
 * layer Gram instead of RTN. */
TEST(calib_rows_handles_tp_expert_parts_and_mismatched_width) {
    NEED_LIBQUANT();
    const std::vector<float>& pool = H();
    const int64_t k2 = kC / 2;
    std::vector<float> p0((size_t)(k2 * k2)), p1((size_t)(k2 * k2));
    std::vector<float> own_bd((size_t)(kC * kC), 0.0f);
    for (int64_t i = 0; i < k2; ++i)
        for (int64_t j = 0; j < k2; ++j) {
            /* Reversed channels inside each TP half so own_bd differs from pool. */
            p0[(size_t)(i * k2 + j)] = pool[(size_t)((kC - 1 - i) * kC + (kC - 1 - j))];
            p1[(size_t)(i * k2 + j)] = pool[(size_t)((k2 - 1 - i) * kC + (k2 - 1 - j))];
            own_bd[(size_t)(i * kC + j)] = p0[(size_t)(i * k2 + j)];
            own_bd[(size_t)((k2 + i) * kC + k2 + j)] = p1[(size_t)(i * k2 + j)];
        }
    constexpr int64_t kOwnRowsPerK = 4;
    const TempDir td_both("rad_tp_exp_both"), td_own("rad_tp_exp_own"),
                  td_pool("rad_tp_exp_pool"), td_none("rad_tp_exp_none");
    REQUIRE(write_gram(td_both.path + "/gram.r0.blk.5.ffn_down_exps.bin", kC, kT, pool));
    REQUIRE(write_gram(td_own.path + "/gram.r0.blk.5.ffn_down_exps.bin", kC, kT, own_bd));
    REQUIRE(write_gram(td_pool.path + "/gram.r0.blk.5.ffn_down_exps.bin", kC, kT, pool));
    /* Expert 5: TP-split .part.bin with >= kOwnRowsPerK * K rows per rank -> uses own parts. */
    REQUIRE(write_gram(td_both.path + "/gram.r0.blk.5.ffn_down_exps.5.part.bin",
                       k2, kOwnRowsPerK * kC, p0));
    REQUIRE(write_gram(td_both.path + "/gram.r1.blk.5.ffn_down_exps.5.part.bin",
                       k2, kOwnRowsPerK * kC, p1));
    /* Expert 6: TP-split .part.bin with < kOwnRowsPerK * K rows per rank -> falls back to pool. */
    REQUIRE(write_gram(td_both.path + "/gram.r0.blk.5.ffn_down_exps.6.part.bin",
                       k2, kOwnRowsPerK * kC - 1, p0));
    REQUIRE(write_gram(td_both.path + "/gram.r1.blk.5.ffn_down_exps.6.part.bin",
                       k2, kOwnRowsPerK * kC - 1, p1));
    /* Expert 8: monolithic own file with wrong width (k2 != kC) -> ignored, falls back to pool. */
    REQUIRE(write_gram(td_both.path + "/gram.r0.blk.5.ffn_down_exps.8.bin", k2, kT * 10, p0));

    auto run = [&](const std::string& dir, const char* name) {
        Opts o;
        o.s("codes", "i4").i("group", 32).s("scale", "f16").s("calib", dir.c_str());
        Quantised q;
        (void)stderr_of([&] { q = quantise(quantizer("gptq"), o, name, kR, kC, weight()); });
        CHECK_EQ(q.status, RAD_OK);
        return q;
    };
    const char* e5 = "blk.5.ffn_down_exps.5.weight";
    const char* e6 = "blk.5.ffn_down_exps.6.weight";
    const char* e8 = "blk.5.ffn_down_exps.8.weight";
    CHECK(same_planes(run(td_both.path, e5), run(td_own.path, e5)));
    CHECK(!same_planes(run(td_both.path, e5), run(td_pool.path, e5)));
    CHECK(same_planes(run(td_both.path, e6), run(td_pool.path, e6)));
    CHECK(same_planes(run(td_both.path, e8), run(td_pool.path, e8)));
    CHECK(!same_planes(run(td_both.path, e8), run(td_none.path, e8)));
}

/* gptq_rescale_rows avoids Inf/NaN overflow on tiny denominators, and gptq_refine computes
 * ad[i] = dg[i] - d accurately for negative diagonals while guarding dg[j] <= 0. */
TEST(gptq_rescale_and_refine_handle_degenerate_hessians) {
    NEED_LIBQUANT();
    const int64_t R = 8, C = 64;
    const std::vector<float> w = draw(R * C, 131, 4.0f);

    /* Zero Hessian with damp=0 falls back cleanly without dividing by zero or emitting NaN. */
    {
        const TempDir td("rad_gptq_zero_h");
        std::vector<float> zh((size_t)(C * C), 0.0f);
        REQUIRE(write_gram(td.path + "/gram.r0.blk.1.attn_q.bin", C, 64, zh));
        Opts o;
        o.s("codes", "i4").s("block", "1x*").s("scale", "f32").s("calib", td.path.c_str())
         .f("damp", 0.0).i("cd", 2).i("rescale", 1);
        Quantised q;
        (void)stderr_of([&] { q = quantise(quantizer("gptq"), o, "blk.1.attn_q.weight", R, C, w); });
        REQUIRE_EQ(q.status, RAD_OK);
        const std::vector<float> d = decode(q, R, C);
        REQUIRE_EQ(d.size(), w.size());
        for (float v : d) CHECK(std::isfinite(v));
    }

    /* Indefinite diagonal Hessian whose damped Cholesky succeeds (so gptq_rescale_rows runs),
     * engineered so w H w^T is tiny positive while w H x^T is large positive: a = num/den
     * overflows b.s * a in f32 unless gptq_rescale_rows guards the updated scale. */
    {
        const TempDir td("rad_gptq_rescale_ovf");
        std::vector<float> h((size_t)(C * C), 0.0f);
        h[0] = -2.0f;
        h[(size_t)(1 * C + 1)] = 1.0f;
        h[(size_t)(2 * C + 2)] = 49.0f + 0x1p-12f;
        for (int64_t i = 3; i < C; ++i) h[(size_t)(i * C + i)] = 1.0f;
        REQUIRE(write_gram(td.path + "/gram.r0.blk.1.attn_o.bin", C, 256, h));
        std::vector<float> big((size_t)C, 0.0f);
        big[0] = 7.0f * 0x1p116f;
        big[1] = 7.0f * 0x1p116f;
        big[2] = 1.4f * 0x1p116f;
        Opts o;
        o.s("codes", "i4").s("block", "1x*").s("scale", "f32").s("calib", td.path.c_str())
         .i("rescale", 1);
        Quantised q;
        (void)stderr_of([&] { q = quantise(quantizer("gptq"), o, "blk.1.attn_o.weight", 1, C, big); });
        REQUIRE_EQ(q.status, RAD_OK);
        const std::vector<float> d = decode(q, 1, C);
        REQUIRE_EQ(d.size(), big.size());
        for (float v : d) CHECK(std::isfinite(v));
        CHECK_EQ(d[0], 7.0f * 0x1p116f);
    }

    /* Negative diagonal entry on column 0 coupled with column 1 in a Hessian whose damped form
     * is SPD: gptq_refine must add ad[0] = target - d (not target) so the damped objective is
     * non-increasing under coordinate descent. */
    {
        const TempDir td("rad_gptq_neg_diag");
        std::vector<float> h((size_t)(C * C), 0.0f);
        for (int64_t i = 0; i < C; ++i) {
            h[(size_t)(i * C + i)] = i == 0 ? -2.0f : 4.0f;
            if (i + 1 < C)
                h[(size_t)(i * C + i + 1)] = h[(size_t)((i + 1) * C + i)] = 0.5f;
        }
        REQUIRE(write_gram(td.path + "/gram.r0.blk.1.attn_k.bin", C, 256, h));
        Opts o0, o3;
        o0.s("codes", "i4").s("block", "1x*").s("scale", "f32").s("calib", td.path.c_str()).i("cd", 0);
        o3.s("codes", "i4").s("block", "1x*").s("scale", "f32").s("calib", td.path.c_str()).i("cd", 3);
        Quantised q0, q3;
        (void)stderr_of([&] {
            q0 = quantise(quantizer("gptq"), o0, "blk.1.attn_k.weight", R, C, w);
            q3 = quantise(quantizer("gptq"), o3, "blk.1.attn_k.weight", R, C, w);
        });
        REQUIRE_EQ(q0.status, RAD_OK);
        REQUIRE_EQ(q3.status, RAD_OK);
        const std::vector<float> d0 = decode(q0, R, C), d3 = decode(q3, R, C);
        REQUIRE_EQ(d0.size(), w.size());
        REQUIRE_EQ(d3.size(), w.size());
        for (float v : d3) CHECK(std::isfinite(v));
        /* Exact damped Hessian H_damped matching gptq_factor / gptq_refine. */
        double tr = 0.0;
        for (int64_t i = 0; i < C; ++i) tr += h[(size_t)(i * C + i)];
        const double mean = tr / (double)C, lam = 0.01 * mean;
        std::vector<double> hd((size_t)(C * C));
        for (size_t i = 0; i < hd.size(); ++i) hd[i] = h[i];
        for (int64_t i = 0; i < C; ++i)
            hd[(size_t)(i * C + i)] = (h[(size_t)(i * C + i)] > 0.0f ? (double)h[(size_t)(i * C + i)] : mean) + lam;
        auto damped_loss = [&](const std::vector<float>& d) {
            double total = 0.0;
            for (int64_t r = 0; r < R; ++r)
                for (int64_t i = 0; i < C; ++i) {
                    const double ei = (double)d[(size_t)(r * C + i)] - w[(size_t)(r * C + i)];
                    for (int64_t j = 0; j < C; ++j)
                        total += ei * hd[(size_t)(i * C + j)] *
                                 ((double)d[(size_t)(r * C + j)] - w[(size_t)(r * C + j)]);
                }
            return total;
        };
        CHECK(damped_loss(d3) <= damped_loss(d0) + 1e-6);
    }
}

/* Null weight names, invalid lr in paroquant/autoround, NaN Hessian resilience in autoround,
 * and AWQ level-2/extreme-magnitude stability. */
TEST(calibrated_quantisers_guard_null_names_invalid_lr_nan_and_lv2) {
    NEED_LIBQUANT();
    const int64_t R = 8, C = 64;
    const std::vector<float> w = draw(R * C, 141, 4.0f);
    const TempDir empty("rad_null_name_empty");

    /* Null w->name must not dereference nullptr in stderr logs or calib miss tracking. */
    for (const char* algo : { "gptq", "awq", "autoround", "paroquant" }) {
        Opts o;
        o.s("codes", "i4").i("group", 32).s("scale", "f16").s("calib", empty.path.c_str());
        if (std::strcmp(algo, "autoround") == 0) o.i("iters", 2);
        if (std::strcmp(algo, "paroquant") == 0) o.i("steps", 2).i("iters", 0).i("rot_group", 32);
        Quantised q;
        (void)stderr_of([&] { q = quantise(quantizer(algo), o, nullptr, R, C, w); });
        CHECK_EQ(q.status, RAD_OK);
    }

    /* ParoQuant rejects non-positive/non-finite lr; AutoRound rejects negative/non-finite lr. */
    const RadQuantWeight qw = weight_of("blk.0.attn_q.weight", R, C);
    RadEncoding e{};
    for (double bad_lr : { 0.0, -0.05, (double)NAN, (double)INFINITY }) {
        Opts o;
        o.s("codes", "i4").i("group", 32).i("rot_group", 32).f("lr", bad_lr);
        int st = RAD_OK;
        (void)stderr_of([&] { st = quantizer("paroquant")->encoding(o.data(), o.n(), &qw, &e); });
        CHECK_EQ(st, (int)RAD_E_INVAL);
    }
    for (double bad_lr : { -0.01, (double)NAN, (double)INFINITY }) {
        Opts o;
        o.s("codes", "i4").i("group", 32).f("lr", bad_lr);
        int st = RAD_OK;
        (void)stderr_of([&] { st = quantizer("autoround")->encoding(o.data(), o.n(), &qw, &e); });
        CHECK_EQ(st, (int)RAD_E_INVAL);
    }

    /* AutoRound with a NaN Hessian must not poison best[r] and still writes finite RTN codes. */
    {
        const TempDir td("rad_ar_nan");
        std::vector<float> nh((size_t)(C * C), NAN);
        REQUIRE(write_gram(td.path + "/gram.r0.blk.7.attn_v.bin", C, 64, nh));
        Opts o;
        o.s("codes", "i4").i("group", 32).s("scale", "f16").i("iters", 4)
         .s("calib", td.path.c_str());
        Quantised q;
        (void)stderr_of([&] { q = quantise(quantizer("autoround"), o, "blk.7.attn_v.weight", R, C, w); });
        REQUIRE_EQ(q.status, RAD_OK);
        const std::vector<float> d = decode(q, R, C);
        REQUIRE_EQ(d.size(), w.size());
        for (float v : d) CHECK(std::isfinite(v));
    }

    /* AWQ with scale2 (br2 > br) and large diagonal entries (checking sqrt(mx)*sqrt(mn) & lv2 clip). */
    {
        const TempDir td("rad_awq_lv2");
        std::vector<float> h((size_t)(C * C), 0.0f);
        for (int64_t i = 0; i < C; ++i) h[(size_t)(i * C + i)] = (i % 8 == 0) ? 1e30f : 1e20f;
        REQUIRE(write_gram(td.path + "/gram.r0.blk.7.ffn_up.bin", C, 64, h));
        Opts o;
        o.s("codes", "i4").i("group", 32).s("scale", "u6").s("scale2", "f16").s("block2", "2x64")
         .s("calib", td.path.c_str());
        Quantised q;
        (void)stderr_of([&] { q = quantise(quantizer("awq"), o, "blk.7.ffn_up.weight", R, C, w); });
        REQUIRE_EQ(q.status, RAD_OK);
        const std::vector<float> d = decode(q, R, C);
        REQUIRE_EQ(d.size(), w.size());
        for (float v : d) CHECK(std::isfinite(v));
    }
}

/* ParoQuant's block-diagonal transformed_hessian, precomputed trig, and per-thread ys stay
 * thread-count deterministic and beat RTN; GramCache per-slot locking safely loads and rotates
 * distinct layers concurrently. */
TEST(paroquant_opt_determinism_and_concurrent_gram_cache) {
    NEED_LIBQUANT();
    /* ParoQuant with multiple rotation groups (gr=64 across K=256 -> 4 independent groups). */
    {
        Opts o1, o2;
        o1.s("codes", "u4").s("zero", "u4").i("group", 64).s("scale", "f16")
          .i("rot_group", 64).i("stages", 4).i("steps", 12).i("iters", 10).i("sample_rows", 32)
          .s("calib", calib_dir().c_str());
        o2 = o1;
        threads(1);
        Quantised a;
        (void)stderr_of([&] { a = quantise(quantizer("paroquant"), o1, kName, kR, kC, weight()); });
        threads(4);
        Quantised b;
        (void)stderr_of([&] { b = quantise(quantizer("paroquant"), o2, kName, kR, kC, weight()); });
        REQUIRE_EQ(a.status, RAD_OK);
        REQUIRE_EQ(b.status, RAD_OK);
        CHECK(same_planes(a, b));
        const std::vector<float> da = decode(a, kR, kC);
        REQUIRE_EQ(da.size(), weight().size());
        Opts ro;
        ro.s("codes", "u4").s("zero", "u4").i("group", 64).s("scale", "f16");
        const Quantised r = quantise(quantizer("rtn"), ro, kName, kR, kC, weight());
        REQUIRE_EQ(r.status, RAD_OK);
        CHECK(out_err(weight(), da) < out_err(weight(), decode(r, kR, kC)));
    }

    /* Concurrent GramCache loading + fwht128 rotation across 4 distinct layers from 4 threads. */
    const int64_t R = 8, C = 128;
    const std::vector<float> w = draw(R * C, 151, 4.0f);
    const TempDir td("rad_gram_concurrent");
    std::vector<std::vector<float>> hs(4);
    for (int l = 0; l < 4; ++l) {
        hs[(size_t)l].assign((size_t)(C * C), 0.0f);
        for (int64_t i = 0; i < C; ++i) {
            hs[(size_t)l][(size_t)(i * C + i)] = 2.0f + 0.5f * (float)l + (float)(i % 7);
            if (i + 1 < C)
                hs[(size_t)l][(size_t)(i * C + i + 1)] = hs[(size_t)l][(size_t)((i + 1) * C + i)] = 0.25f;
        }
        REQUIRE(write_gram(td.path + "/gram.r0.blk." + std::to_string(l) + ".attn_q.bin", C, 256,
                           hs[(size_t)l]));
    }
    auto run_layer = [&](int l) {
        Opts o;
        o.s("codes", "i4").i("group", 128).s("scale", "bf16").s("transform", "fwht128")
         .i("iters", 4).s("calib", td.path.c_str());
        const std::string nm = "blk." + std::to_string(l) + ".attn_q.weight";
        return quantise(quantizer("autoround"), o, nm.c_str(), R, C, w);
    };
    /* Serial reference first (on a fresh dir so concurrent run populates its own cache slots). */
    const TempDir td_par("rad_gram_concurrent_par");
    for (int l = 0; l < 4; ++l)
        REQUIRE(write_gram(td_par.path + "/gram.r0.blk." + std::to_string(l) + ".attn_q.bin",
                           C, 256, hs[(size_t)l]));
    std::vector<Quantised> ref(4), got(4);
    for (int l = 0; l < 4; ++l) ref[(size_t)l] = run_layer(l);
    std::vector<std::thread> workers;
    for (int l = 0; l < 4; ++l) {
        workers.emplace_back([&, l]() {
            Opts o;
            o.s("codes", "i4").i("group", 128).s("scale", "bf16").s("transform", "fwht128")
             .i("iters", 4).s("calib", td_par.path.c_str());
            const std::string nm = "blk." + std::to_string(l) + ".attn_q.weight";
            got[(size_t)l] = quantise(quantizer("autoround"), o, nm.c_str(), R, C, w);
        });
    }
    for (auto& th : workers) th.join();
    for (int l = 0; l < 4; ++l) {
        REQUIRE_EQ(ref[(size_t)l].status, RAD_OK);
        REQUIRE_EQ(got[(size_t)l].status, RAD_OK);
        CHECK(same_planes(ref[(size_t)l], got[(size_t)l]));
    }
}

/* ---- a weight's own input rows (rad_quant.h, RadQuantCalibRowsFn) ---- */

namespace {

/* `n` rows of the input H() is the Gram of, from another draw: what a fit has not seen. */
std::vector<float> input_rows(int64_t n, uint64_t seed) {
    const std::vector<float> z = draw(n * kC, seed);
    std::vector<float> x((size_t)(n * kC));
    for (int64_t t = 0; t < n; ++t)
        for (int64_t c = 0; c < kC; ++c) {
            const float* zr = &z[(size_t)(t * kC)];
            const float amp = (float)std::pow(10.0, (double)((c * 37) % kC) / kC * 2.0) *
                              ((c % 31 == 3) ? 10.0f : 1.0f);
            x[(size_t)(t * kC + c)] = (zr[c] + 0.5f * zr[(c + 1) % kC] + 0.25f * zr[(c + 7) % kC]) * amp;
        }
    return x;
}

RadQuantCalibRowsFn rows_hook() {
    void* lib = dlopen((home() + "/quantizers/libquant.so").c_str(), RTLD_NOLOAD | RTLD_NOW);
    return lib ? (RadQuantCalibRowsFn)dlsym(lib, "rad_quant_calib_rows") : nullptr;
}

}  /* namespace */

TEST(an_expert_fits_to_rows_given_in_memory_even_when_they_are_few) {
    NEED_LIBQUANT();
    const RadQuantCalibRowsFn give = rows_hook();
    REQUIRE(give != nullptr);
    const char* e5 = "blk.6.ffn_down_exps.5.weight";
    const char* e6 = "blk.6.ffn_down_exps.6.weight";
    /* Rotated, as an IQR expert is, and not. */
    for (const char* tf : { "none", "fwht128" }) {
        auto run = [&](const char* algo, const char* name) {
            Opts o;
            o.s("codes", "i4").i("group", 128).s("scale", "f16");
            if (std::strcmp(tf, "none") != 0) o.s("transform", tf);
            if (std::strcmp(algo, "rtn") != 0) o.s("calib", calib_dir().c_str());
            return quantise(quantizer(algo), o, name, kR, kC, weight());
        };
        const Quantised r = run("rtn", e5), before = run("gptq", e5);
        REQUIRE_EQ(r.status, RAD_OK);
        REQUIRE_EQ(before.status, RAD_OK);               /* no Gram: rounded to nearest */
        const double er = out_err(weight(), decode(r, kR, kC));
        double was = 0;
        /* Sixteen rows a channel, one, a quarter: each still beats rounding on the input's true
         * second moment, and more rows never do worse. */
        for (const int64_t n : { (int64_t)16 * kC, kC, kC / 4 }) {
            const std::vector<float> x = input_rows(n, 900 + (uint64_t)n);
            REQUIRE_EQ(give(e5, kC, n, x.data()), RAD_OK);
            const Quantised a = run("gptq", e5);
            REQUIRE_EQ(a.status, RAD_OK);
            const double ratio = out_err(weight(), decode(a, kR, kC)) / er;
            std::fprintf(stderr, "    %s, %lld rows for %lld channels: output error %.3f of rtn's\n",
                         tf, (long long)n, (long long)kC, ratio);
            CHECK(ratio < 1.0);
            CHECK(ratio >= was);
            was = ratio;
            /* Its neighbour has none of them. */
            CHECK(same_planes(run("gptq", e6), before));
        }
        CHECK_EQ(give(e5, 0, 4, weight().data()), RAD_E_INVAL);
        /* Given rows need no calibration directory. */
        {
            Opts o;
            o.s("codes", "i4").i("group", 128).s("scale", "f16").s("calib", "");
            if (std::strcmp(tf, "none") != 0) o.s("transform", tf);
            const Quantised held = quantise(quantizer("gptq"), o, e5, kR, kC, weight());
            if (held.status == RAD_OK) CHECK(same_planes(held, run("gptq", e5)));
        }
        /* rad-convert's release names no K. */
        CHECK_EQ(give(e5, 0, 0, nullptr), RAD_OK);
        CHECK(same_planes(run("gptq", e5), before));
    }
    const std::vector<float> zero((size_t)(4 * kC), 0.0f);
    CHECK(give(e5, kC, 4, zero.data()) < 0);
}

TEST(a_trellis_expert_with_zero_units_and_its_own_rows_decodes_them_to_nothing) {
    NEED_LIBQUANT();
    const RadQuantCalibRowsFn give = rows_hook();
    REQUIRE(give != nullptr);
    const char* up = "blk.6.ffn_gate_up_exps.5.weight";
    /* The last block of rows is zero units, as --expert-widths fills an expert up. */
    std::vector<float> w = draw(2 * kC * kC, 77);
    const int64_t R = 2 * kC, live = R - 70;
    std::fill(w.begin() + live * kC, w.end(), 0.0f);
    const std::vector<float> x = input_rows(2 * kC, 5);
    REQUIRE_EQ(give(up, kC, 2 * kC, x.data()), RAD_OK);
    Opts o;
    o.s("codes", "u3").i("tcq", 16).s("tcq_code", "mad").i("tcq_rows", 512).s("block", "1x*")
     .s("scale", "f32").s("transform", "fwht128").f("tcq_gain", 1.08).f("damp", 0.01)
     .i("tcq_order", 1).s("calib", calib_dir().c_str());
    const Quantised q = quantise(quantizer("gptq"), o, up, R, kC, w);
    REQUIRE_EQ(q.status, RAD_OK);
    const std::vector<float> d = decode(q, R, kC);
    REQUIRE(!d.empty());
    double z = 0, e = 0, n = 0;
    for (int64_t i = 0; i < R * kC; ++i) {
        const double di = d[(size_t)i], wi = w[(size_t)i];
        REQUIRE(std::isfinite(di));
        if (i >= live * kC) z = std::max(z, std::fabs(di));
        else { e += (di - wi) * (di - wi); n += wi * wi; }
    }
    std::fprintf(stderr, "    live rows' relative error %.3f, largest value in a zero row %.3g\n",
                 std::sqrt(e / n), z);
    CHECK(z < 1e-6);
    CHECK(std::sqrt(e / n) < 0.35);
    CHECK_EQ(give(up, kC, 0, nullptr), RAD_OK);
}

RAD_TEST_MAIN()
