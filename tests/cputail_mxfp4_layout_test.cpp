/* cputail_mxfp4_layout_test.cpp -- what the engine's pool holds for NemoChonk's MXFP4 expert weights, and that the CPU tail
 * reads it as it is. The loader (core/engine_load.cpp, StagedWeight::run) lays a weight out with the resolved kernel's
 * layout hook; libr4d's moe_gemm_q mxfp4a8 hook (kernelcommon/rad_gpu_layout.h rad_layout_moe_mxfp4) answers
 * RAD_E_UNSUPPORTED for a canonical e2m1 / E8M0 plane of the right shape, which is the ABI's "stored as it is": the pool
 * holds the container's plane bytes. This test calls that hook on the real planes of a NemoChonk container, then feeds the
 * same bytes to the MXFP4 format's bind_part and runs the kernel on them against a double-precision reference.
 * Set RAD_MXFP4_REAL_MODEL (the .rad) and RAD_MXFP4_REAL_PLANES (the `rad-info --planes` listing). */
#include "quant_fixture.h"
#include "r4d_plugin.h"
#include "rad_host_common.h"
#include "../core/rad_core.h"
#include "../core/runtime/cputail_state.h"
#include "../core/runtime/cputail_mxfp4.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <random>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

using namespace rad;
using namespace qfix;

namespace {

struct Plane { long long off = 0, n = 0; };

/* A plane [rows][cols elements] as the loader hands it to a layout hook. */
RadTensor tensor(uint8_t* data, uint32_t dtype, int64_t rows, int64_t cols) {
    RadTensor t{};
    t.data = data; t.dtype = dtype; t.rank = 2;
    t.shape[0] = rows; t.shape[1] = cols; t.stride[0] = cols; t.stride[1] = 1;
    return t;
}

/* The hook's answer for one plane of one projection: operand 2 (codes) / 3 (scale), or 6 / 7 for class 1 (N_odd, K_odd). */
int hook(int operand, int64_t N, int64_t K, uint8_t* data, bool scale) {
    const RadEncoding enc = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    Opts kp;
    kp.i("N", N).i("K", K).i("N_odd", N).i("K_odd", K).s("dtype", "mxfp4a8");
    const int i = rad_enc_find(&enc, scale ? "scale" : "codes");
    const RadTensor t = scale ? tensor(data, RAD_E8M0, N, K / 32) : tensor(data, RAD_FP4E2M1, N, K);
    RadLayout L{};
    return r4d_rad_layout_moe_mxfp4(kp.data(), kp.n(), operand, &enc, &i, &t, 1, &L);
}

double ref_dot(const ctmx::Wt& w, int n, const uint8_t* q, const float* sa) {
    double acc = 0;
    for (int b = 0; b < w.K / 32; ++b) {
        double s = 0;
        for (int k = b * 32; k < b * 32 + 32; ++k) {
            const uint8_t c = q[k];
            const double av = ((c & 0x7f) == 0x7f) ? 0.0 : (double)rad_fp8e4m3_to_f32(c);
            s += (double)rad_host::mxfp4_code(w.codes + (int64_t)n * w.code_pitch, k) * av;
        }
        const uint8_t e = w.e8m0[(size_t)n * (size_t)(w.K / 32) + (size_t)b];
        acc += s * (e == 255 ? std::nan("") : std::ldexp(1.0, (int)e - 127)) * (double)sa[b];
    }
    return acc;
}

}  // namespace

TEST(the_pool_holds_the_containers_mxfp4_planes_and_the_tail_reads_them_as_they_are) {
    const char* model = std::getenv("RAD_MXFP4_REAL_MODEL");
    const char* planes = std::getenv("RAD_MXFP4_REAL_PLANES");
    if (!model || !planes) SKIP("set RAD_MXFP4_REAL_MODEL and RAD_MXFP4_REAL_PLANES");
    const int64_t E = 768, FC = 4096, kW1 = FC * E / 2, kS1 = FC * E / 32;
    /* name -> [codes, scale] of each projection, in the listing's order */
    std::map<std::string, std::vector<Plane>> gu, dn;
    if (FILE* f = std::fopen(planes, "r")) {
        long long off, n; char name[256];
        while (std::fscanf(f, "%lld %lld %255s", &off, &n, name) == 3) {
            const std::string s(name);
            const size_t p = s.find(".ffn_gate_up_exps."), q = s.find(".ffn_down_exps.");
            if (p != std::string::npos) gu[s.substr(0, p) + "." + s.substr(p + 18, s.find(".weight", p) - p - 18)].push_back({ off, n });
            else if (q != std::string::npos) dn[s.substr(0, q) + "." + s.substr(q + 15, s.find(".weight", q) - q - 15)].push_back({ off, n });
        }
        std::fclose(f);
    }
    REQUIRE(!gu.empty());
    std::set<int> layers;
    for (auto& kv : gu) { int l = -1; if (std::sscanf(kv.first.c_str(), "blk.%d.", &l) == 1) layers.insert(l); }
    REQUIRE(layers.size() >= 4);
    std::vector<int> lv(layers.begin(), layers.end());
    const int pick_layers[4] = { lv.front(), lv[lv.size() / 3], lv[2 * lv.size() / 3], lv.back() };
    const CtFormat* cf = ct_find_format(RAD_CPU_TAIL_FMT_MXFP4_RELU2);
    REQUIRE(cf != nullptr);
    const int fd = ::open(model, O_RDONLY);
    REQUIRE(fd >= 0);
    std::mt19937_64 rng(7);
    int n_exp = 0;
    long diffs = 0, tot = 0, lvl_diffs = 0, big = 0;
    double worst1 = 0;
    for (int layer : pick_layers) {
        std::vector<std::string> keys;
        for (auto& kv : gu) { int l = -1; if (std::sscanf(kv.first.c_str(), "blk.%d.", &l) == 1 && l == layer) keys.push_back(kv.first); }
        REQUIRE(!keys.empty());
        for (int i = 0; i < 6; ++i) {
            const std::string& key = keys[rng() % keys.size()];
            const auto& g = gu[key];
            const auto& d = dn[key];
            REQUIRE(g.size() == 2 && d.size() == 2);
            CHECK_EQ(g[0].n, kW1); CHECK_EQ(g[1].n, kS1); CHECK_EQ(d[0].n, kW1); CHECK_EQ(d[1].n, kS1);
            std::vector<uint8_t> w1(kW1), s1(kS1), w2(kW1), s2(kS1);
            REQUIRE(::pread(fd, w1.data(), kW1, g[0].off) == (ssize_t)kW1);
            REQUIRE(::pread(fd, s1.data(), kS1, g[1].off) == (ssize_t)kS1);
            REQUIRE(::pread(fd, w2.data(), kW1, d[0].off) == (ssize_t)kW1);
            REQUIRE(::pread(fd, s2.data(), kS1, d[1].off) == (ssize_t)kS1);
            /* 1. the layout hook: stored as it is (E_UNSUPPORTED), for the gate_up and the down planes, class 0 and class 1's operands */
            CHECK_EQ(hook(2, FC, E, w1.data(), false), RAD_E_UNSUPPORTED);
            CHECK_EQ(hook(3, FC, E, s1.data(), true), RAD_E_UNSUPPORTED);
            CHECK_EQ(hook(6, FC, E, w1.data(), false), RAD_E_UNSUPPORTED);
            CHECK_EQ(hook(7, FC, E, s1.data(), true), RAD_E_UNSUPPORTED);
            CHECK_EQ(hook(2, E, FC, w2.data(), false), RAD_E_UNSUPPORTED);
            CHECK_EQ(hook(3, E, FC, s2.data(), true), RAD_E_UNSUPPORTED);
            /* 2. the pool holds those bytes: bind_part on a weight stored as read */
            for (int k = 0; k < 4; ++k) {
                WeightInfo wi;
                wi.decl.dtype = (k == 0 || k == 2) ? RAD_FP4E2M1 : RAD_E8M0;
                wi.stored_bytes = (k == 0 || k == 2) ? kW1 : kS1;
                std::string why;
                CHECK_EQ(cf->bind_part(wi, k, FC, E, nullptr, &why), 0);
            }
            /* 3. the kernel on those bytes against the double reference, both levels */
            ctmx::Wt a{ w1.data(), s1.data(), E / 2, E / 32, (int)FC, (int)E }, b{ w2.data(), s2.data(), FC / 2, FC / 32, (int)E, (int)FC };
            std::vector<float> v(E); std::normal_distribution<float> nd(0.f, 1.5f);
            for (auto& x : v) x = rad_bf16_to_f32(rad_f32_to_bf16(nd(rng)));
            std::vector<uint8_t> q(E); std::vector<float> sa(E / 32);
            ctmx::quant_row(v.data(), (int)E, q.data(), sa.data());
            std::vector<int16_t> lo(E), hi(E);
            ctmx::prep_planes(q.data(), (int)E, lo.data(), hi.data());
            const ctmx::Planes act{ lo.data(), hi.data(), sa.data() };
            std::vector<uint16_t> out[2];
            for (int lvl = 0; lvl <= ctmx::kAvx2; ++lvl) {
                std::vector<float> h(FC), sc(FC / 32);
                std::vector<uint8_t> qq(FC); std::vector<int16_t> l2(FC), h2(FC);
                out[lvl].assign(E, 0);
                ctmx::expert_row(lvl, a, b, act, ctmx::Relu2{}, h.data(), qq.data(), sc.data(), l2.data(), h2.data(), out[lvl].data());
            }
            lvl_diffs += out[0] != out[1];
            std::vector<float> h1(FC);
            for (int n = 0; n < FC; ++n) {
                const double r = ref_dot(a, n, q.data(), sa.data());
                h1[n] = (float)r;
            }
            std::vector<uint8_t> q1(FC); std::vector<float> s1v(FC / 32);
            ctmx::relu2_quant_row(h1.data(), (int)FC, ctmx::Relu2{}, q1.data(), s1v.data());
            for (int n = 0; n < E; ++n, ++tot) {
                const float want = rad_bf16_to_f32(rad_f32_to_bf16((float)ref_dot(b, n, q1.data(), s1v.data())));
                const double got = rad_bf16_to_f32(out[1][n]);
                diffs += got != want;
                /* the reference rounds its first projection from double, the kernel adds in f32: a bf16 output may land one step away */
                if (std::fabs(got - want) > std::ldexp(std::fabs(want), -7) + 1e-30) ++big;
            }
            ++n_exp;
        }
    }
    ::close(fd);
    std::printf("mxfp4 pool layout: %d experts from layers %d %d %d %d: hook = stored as it is, bind_part ok, scalar vs avx2 differ %ld, "
                "%ld of %ld bf16 outputs are one step from the double reference, %ld further\n", n_exp, pick_layers[0], pick_layers[1], pick_layers[2],
                pick_layers[3], lvl_diffs, diffs, tot, big);
    (void)worst1;
    CHECK_EQ(lvl_diffs, 0);
    CHECK_EQ(big, 0);                    /* nothing more than one bf16 step off */
    CHECK(diffs * 1000 <= tot);          /* and under 0.1% that far */
}
