/* logits_refine on the card: libgeneric's int8 row against libref's launch of the same op. The ids
 * and the columns left at -infinity are compared exactly, the scores within 1e-3 of the row's
 * largest: a plain row, rows whose masks admit much, little, one and no column, scores that tie by
 * the hundred, zeros of both signs, NaNs and infinities among them, slices of unequal length, and
 * the softcap. A row past the last one must come back untouched. Pass libgeneric.so and libref.so;
 * exits 77 with no card. */
#include "rad_abi.h"
#include "rad_encoding.h"
#include "rad_plugin.h"
#include "rad_sample.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::pstr;
using rad_devtest::tens;

struct Case {
    const char* name;
    int M, V, K, R;
    int levels;      /* distinct coarse scores; 0 draws them from a normal distribution */
    bool specials;   /* NaN, both infinities and both zeros among them */
    bool masked;
    double cap;
};

int fails = 0;

void check(bool ok, const char* name, const char* what, double value = 0.0) {
    std::printf("  %s %s: %s %g\n", ok ? "ok  " : "FAIL", name, what, value);
    fails += !ok;
}

/* Row 0 admits half the vocabulary, row 1 one column in 97, row 2 a single column, row 3 none; row 4
 * carries no mask flag and row 5 no mask row, and both read every column. */
bool admits(int row, int i, int V) {
    switch (row) {
        case 0: return (i * 2654435761u >> 16) & 1u;
        case 1: return i % 97 == 5;
        case 2: return i == V - 3;
        default: return false;
    }
}

void run(const Case& c, const KernelPlugin& gen, const KernelPlugin& ref) {
    const RadKernelInfo* rr = ref.row("ref_logits_refine");
    const RadKernelInfo* rd = gen.row("logits_refine_i8");
    if (!rr || !rd) { check(false, c.name, "rows present"); return; }
    std::mt19937 rng(11u + (unsigned)c.V + (unsigned)c.R);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int nkb = c.K / 128;

    std::vector<int8_t> codes((size_t)c.V * c.K);
    for (auto& q : codes) q = (int8_t)((int)(rng() % 255) - 127);
    std::vector<uint16_t> scale((size_t)c.V * nkb);
    for (auto& s : scale) s = rad_f32_to_bf16(1e-3f * (0.5f + (float)(rng() % 1000) / 1000.f));
    std::vector<float> dense(codes.size());
    for (size_t i = 0; i < dense.size(); ++i)
        dense[i] = (float)codes[i] * rad_bf16_to_f32(scale[i / c.K * nkb + i % c.K / 128]);

    std::vector<uint16_t> x((size_t)c.M * c.K), coarse((size_t)c.M * c.V);
    for (auto& v : x) v = rad_f32_to_bf16(nd(rng));
    for (auto& v : coarse)
        v = rad_f32_to_bf16(c.levels ? (float)((int)(rng() % (unsigned)c.levels) - c.levels / 2) : 4.f * nd(rng));
    if (c.specials) {
        const uint16_t odd[] = { 0x7fc0, 0xffc0, 0x7f80, 0xff80, 0x0000, 0x8000 };
        for (size_t i = 0; i < coarse.size(); i += 1 + rng() % 40) coarse[i] = odd[rng() % 6];
    }

    std::vector<RadSampleParams> sp((size_t)c.M);
    std::memset((void*)sp.data(), 0, sp.size() * sizeof(RadSampleParams));
    const int words = c.V / 32, mask_rows = 4;
    std::vector<int32_t> bits((size_t)mask_rows * words, 0);
    for (int m = 0; m < c.M; ++m) {
        sp[m].flags = m == 4 ? 0u : RAD_SP_MASK;
        sp[m].mask_row = m == 5 ? -1 : m % mask_rows;
    }
    for (int r = 0; r < mask_rows; ++r)
        for (int i = 0; i < c.V; ++i)
            if (admits(r, i, c.V)) bits[(size_t)r * words + i / 32] |= (int32_t)(1u << (i % 32));

    std::vector<RadParam> ps = { pint("M", c.M), pint("R", c.R), pint("n_vocab", c.V),
                                 pint("n_embd", c.K), pstr("dtype", "bf16") };
    if (c.cap > 0.0) ps.push_back(pf64("cap", c.cap));

    const RadEncoding enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    const int sel[] = { 0, 1 };
    const RadTensor planes[] = { tens(codes.data(), RAD_I8, { c.V, c.K }),
                                 tens(scale.data(), RAD_BF16, { c.V, nkb }) };
    RadLayout lay{};
    if (rd->layout(ps.data(), (int)ps.size(), 1, &enc, sel, planes, 2, &lay) != RAD_OK) {
        check(false, c.name, "layout"); return;
    }
    std::vector<uint8_t> packed((size_t)lay.bytes);
    if (rd->relayout(ps.data(), (int)ps.size(), 1, &enc, sel, planes, 2, packed.data(), lay.bytes) != RAD_OK) {
        check(false, c.name, "relayout"); return;
    }

    auto launch = [&](const RadKernelInfo* k, void* px, RadTensor w, void* pc, void* pp, void* pb,
                      void* pi, void* pl) {
        const RadTensor t[] = {
            tens(px, RAD_BF16, { c.M, c.K }), w, tens(pc, RAD_BF16, { c.M, c.V }),
            c.masked ? tens(pp, RAD_U32, { c.M, (int64_t)(sizeof(RadSampleParams) / 4) }) : RadTensor{},
            c.masked ? tens(pb, RAD_I32, { mask_rows, words }) : RadTensor{},
            tens(pi, RAD_I32, { c.M, c.R }), tens(pl, RAD_F32, { c.M, c.V }) };
        RadArgs a{};
        a.t = t; a.n_t = 7; a.p = ps.data(); a.n_p = (int)ps.size();
        return k->launch(&a, nullptr);
    };
    const std::vector<int32_t> id0((size_t)(c.M + 1) * c.R, -7);
    const std::vector<float> lg0((size_t)(c.M + 1) * c.V, 12345.f);
    std::vector<int32_t> id = id0;
    std::vector<float> lg = lg0;
    check(launch(rr, x.data(), tens(dense.data(), RAD_F32, { c.V, c.K }), coarse.data(), sp.data(),
                 bits.data(), id.data(), lg.data()) == RAD_OK, c.name, "libref launch");
    Device<uint16_t> dx(x), dc(coarse);
    Device<uint8_t> dw(packed);
    Device<RadSampleParams> dp(sp);
    Device<int32_t> db(bits), di(id0);
    Device<float> dl(lg0);
    check(launch(rd, dx.p, tens(dw.p, lay.dtype, { c.V, c.K }), dc.p, dp.p, db.p, di.p, dl.p) == RAD_OK,
          c.name, "libgeneric launch");
    hipcheck(hipDeviceSynchronize(), "sync");
    const std::vector<int32_t> gi = di.get();
    const std::vector<float> gl = dl.get();

    size_t bad_id = 0, bad_col = 0, chosen = 0;
    double worst = 0.0;
    for (size_t i = 0; i < id.size(); ++i) bad_id += id[i] != gi[i];
    for (int m = 0; m <= c.M; ++m) {
        double top = 1e-6;
        for (int i = 0; i < c.V; ++i) {
            const float r = lg[(size_t)m * c.V + i];
            if (std::isfinite(r)) top = std::max(top, (double)std::fabs(r));
        }
        for (int i = 0; i < c.V; ++i) {
            const float r = lg[(size_t)m * c.V + i], g = gl[(size_t)m * c.V + i];
            if (!std::isfinite(r) || !std::isfinite(g)) { bad_col += !(r == g); continue; }
            chosen += m < c.M;
            worst = std::max(worst, std::fabs((double)r - g) / top);
        }
    }
    check(bad_id == 0, c.name, "ids that differ", (double)bad_id);
    check(bad_col == 0, c.name, "columns finite in one and not the other", (double)bad_col);
    check(worst < 1e-3, c.name, "largest difference of a score", worst);
    std::printf("       %zu columns scored in %d rows\n", chosen, c.M);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s libgeneric.so libref.so\n", argv[0]); return 2; }
    if (const int skip = rad_devtest::require_hip_device()) return skip;
    KernelPlugin gen, ref;
    if (!gen.open(argv[1], false) || !ref.open(argv[2], false)) {
        std::fprintf(stderr, "dlopen: %s\n", dlerror());
        return 1;
    }
    const Case cases[] = {
        { "plain", 5, 4096, 512, 64, 0, false, false, 0.0 },
        { "slices of unequal length", 3, 64 * 19, 512, 128, 0, false, false, 0.0 },
        { "more candidates than columns", 2, 64 * 11, 1024, 1024, 0, false, false, 0.0 },
        { "softcap", 4, 8192, 1536, 512, 0, false, false, 20.0 },
        { "ties", 9, 16384, 512, 512, 7, false, false, 0.0 },
        { "all tied", 2, 16384, 512, 256, 1, false, false, 0.0 },
        { "NaN, infinities and zeros", 6, 8192, 512, 256, 5, true, false, 0.0 },
        { "masks", 8, 32768 + 192, 512, 512, 0, false, true, 0.0 },
        { "masks, ties and odd scores", 8, 32768 + 192, 512, 1024, 9, true, true, 20.0 },
        { "a wide step", 70, 4096, 512, 512, 0, false, true, 0.0 },
    };
    for (const Case& c : cases) run(c, gen, ref);
    std::printf("%s: %d failure(s)\n", fails ? "FAIL" : "ok", fails);
    return fails ? 1 : 0;
}
