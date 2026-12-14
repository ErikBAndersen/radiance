/* had_rotate on the card: a device library's row (libr4d's had_rotate_bf16, or libgeneric's when
 * its path is given instead) against libref's ref_had_rotate, bit for bit. Both widen the bf16
 * input, multiply by the signs (exact), run the butterflies at ascending strides in f32, multiply by
 * the same f32 1/sqrt(block), apply the signs (inverse) and round once, so every output bit agrees.
 *
 * Cases: blocks 128 to 1024 (512 and 1024 are the Ternary Bonsai files'), forward and inverse, with
 * and without signs, a pitched input, in place, and more rows than one workgroup's eight waves hold.
 * And the input a rotated ssm_out is issued over: the gated delta net's per-head output
 * [M, heads, head_v] read whole as [M, n] (the 2B's [M, 16, 128], the 27B's [M, 48, 128]), dense,
 * with its rows pitched, and in place; libref computes those rows from the [M, n] view at the same
 * pitch. Until libr4d read rows over trailing axes (libr4d/r4d_had_rotate.h), its launch refused
 * every one of these, and Ternary-Bonsai-2-2B served no step.
 * Build with hipcc; pass the device library's path and libref.so. Exits 77 with no card, or when the
 * library has no had_rotate row (libhalo). */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using Fn = int (*)(const RadArgs*, RadStream);

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::launch;
using rad_devtest::pint;
using rad_devtest::pstr;
using rad_devtest::require_hip_device;
using rad_devtest::tens;

struct Case {
    const char* name;
    int64_t     block, n, M, P;   /* P: the input's row pitch, n or more */
    int         inverse;
    bool        signs, inplace;
    /* Above 0: the card reads x (and y, in place) as [M, heads, n / heads], rows P apart. */
    int64_t     heads = 0;
};

uint32_t lcg(uint32_t& s) { return s = s * 1664525u + 1013904223u; }

int run_case(Fn dev, Fn ref, const Case& c) {
    uint32_t seed = 0x4ad0f00du ^ (uint32_t)(c.block * 131 + c.n + c.M);
    std::vector<uint16_t> xh((size_t)(c.M * c.P), 0);
    for (int64_t r = 0; r < c.M; ++r)
        for (int64_t k = 0; k < c.n; ++k) {
            const float v = (float)(int32_t)(lcg(seed) >> 8) / (float)(1 << 21) +
                            (k % 89 == 0 ? 6.0f : 0.0f);
            xh[(size_t)(r * c.P + k)] = rad_f32_to_bf16(v);
        }
    std::vector<int8_t> sh((size_t)c.n);
    for (int8_t& s : sh) s = (lcg(seed) >> 31) ? -1 : 1;
    const std::vector<RadParam> ps = { pint("M", c.M), pint("n", c.n), pint("block", c.block),
                                       pint("inverse", c.inverse), pstr("dtype", "bf16") };

    /* libref on the host */
    std::vector<uint16_t> want = c.inplace ? xh : std::vector<uint16_t>((size_t)(c.M * c.n), 0);
    {
        std::vector<uint16_t> xin = xh;
        const RadTensor xt = tens(c.inplace ? want.data() : xin.data(), RAD_BF16, { c.M, c.n },
                                  { c.P, 1 });
        const RadTensor st = c.signs ? tens(sh.data(), RAD_I8, { 1, c.n }) : RadTensor{};
        const RadTensor yt = c.inplace ? xt : tens(want.data(), RAD_BF16, { c.M, c.n });
        const int rc = launch(ref, { xt, st, yt }, { ps[0], ps[1], ps[2], ps[3], ps[4] });
        if (rc != RAD_OK) {
            std::printf("  %-52s libref refused (%d)\n", c.name, rc);
            return 1;
        }
    }
    /* the card */
    Device<uint16_t> dx(xh), dy(std::vector<uint16_t>((size_t)(c.M * c.n), 0xABCD));
    Device<int8_t> ds(sh);
    const int64_t hd = c.heads > 0 ? c.n / c.heads : 0;
    const RadTensor xt = c.heads > 0
        ? tens(dx.p, RAD_BF16, { c.M, c.heads, hd }, { c.P, hd, 1 })
        : tens(dx.p, RAD_BF16, { c.M, c.n }, { c.P, 1 });
    const RadTensor st = c.signs ? tens(ds.p, RAD_I8, { 1, c.n }) : RadTensor{};
    const RadTensor yt = c.inplace ? xt : tens(dy.p, RAD_BF16, { c.M, c.n });
    const int rc = launch(dev, { xt, st, yt }, { ps[0], ps[1], ps[2], ps[3], ps[4] });
    hipcheck(hipDeviceSynchronize(), "sync");
    if (rc != RAD_OK) {
        std::printf("  %-52s launch %d\n", c.name, rc);
        return 1;
    }
    const std::vector<uint16_t> got = c.inplace ? dx.get() : dy.get();
    int64_t bad = 0;
    for (size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i];
    std::printf("  %-52s %s (%lld of %zu differ)\n", c.name, bad ? "FAIL" : "PASS",
                (long long)bad, want.size());
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <libr4d.so|libgeneric.so> libref.so\n", argv[0]);
        return 2;
    }
    if (int skip = require_hip_device(argv[1])) return skip;
    KernelPlugin dev, ref;
    if (!rad_devtest::open_r4d_and_ref(dev, ref, argv[1], argv[2])) return 1;
    const RadKernelInfo* dk = dev.row("had_rotate_bf16");
    const RadKernelInfo* rk = ref.row("ref_had_rotate");
    if (!dk || !dk->launch) {
        std::printf("%s has no had_rotate row: skipped\n", argv[1]);
        return 77;
    }
    if (!rk || !rk->launch) {
        std::fprintf(stderr, "libref has no ref_had_rotate row\n");
        return 1;
    }

    const std::vector<Case> cases = {
        { "block 512, 2B's 2048 wide, forward, signs", 512, 2048, 7, 2048, 0, true, false },
        { "block 512, 2B's 6144 wide (ffn_down), inverse, signs", 512, 6144, 3, 6144, 1, true,
          false },
        { "block 1024, 27B's 5120 wide, forward, signs", 1024, 5120, 5, 5120, 0, true, false },
        { "block 1024, 27B's 17408 wide, forward, signs", 1024, 17408, 2, 17408, 0, true, false },
        { "block 1024, inverse, no signs", 1024, 6144, 4, 6144, 1, false, false },
        { "block 512, pitched input, forward", 512, 2048, 9, 2112, 0, true, false },
        { "block 512, the embedding's inverse in place", 512, 2048, 6, 2048, 1, true, true },
        { "block 1024, in place, pitched, forward", 1024, 5120, 3, 5248, 0, true, true },
        { "block 128, forward, signs", 128, 1024, 33, 1024, 0, true, false },
        { "block 256, inverse, signs", 256, 2048, 17, 2048, 1, true, false },
        { "block 512, 300 rows (a prefill band)", 512, 2048, 300, 2048, 0, true, false },
        /* a rotated ssm_out's input: the delta net's per-head output read whole */
        { "block 512, 2B ssm_out: x [76, 16, 128], a prompt", 512, 2048, 76, 2048, 0, true,
          false, 16 },
        { "block 512, 2B ssm_out: x [1, 16, 128], a decode row", 512, 2048, 1, 2048, 0, true,
          false, 16 },
        { "block 1024, 27B ssm_out: x [9, 48, 128]", 1024, 6144, 9, 6144, 0, true, false, 48 },
        { "block 512, x [33, 16, 128], rows pitched", 512, 2048, 33, 2112, 0, true, false, 16 },
        { "block 512, in place over [7, 16, 128], rows pitched", 512, 2048, 7, 2176, 1, true,
          true, 16 },
    };
    int fails = 0;
    std::printf("had_rotate on the card (%s) against libref:\n", argv[1]);
    for (const Case& c : cases) fails += run_case(dk->launch, rk->launch, c);
    std::printf("had_rotate on the card: %d failure(s)\n", fails);
    return fails ? 1 : 0;
}
