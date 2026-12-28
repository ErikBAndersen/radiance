/* qfn_real_bytes_test.cpp -- the CPU tail's trellis format on QFN's own expert bytes. Off unless
 * RAD_QFN_REAL names the container (and RAD_QFN_HOME a build's radiance_home with kernels/ and
 * quantizers/), so the unit run is unchanged.
 *
 * Each sampled expert's planes are read from the .rad exactly as the loader hands them to a layout
 * hook (core/engine_load.cpp, StagedWeight::run: pt[k] = plane k of the file, then
 * ki->relayout(...) writes the bytes that go to the card or the host pool). The same hook, libr4d's
 * own (loaded from the plugin), produces the pool bytes here, so the tail's kernels read what the
 * pool holds. References:
 *   - libavx's and libref's gemm_nt_q (the trellis row) on the same planes in their joined host form,
 *     same activations: with unit scales and small activations every sum is an integer below 2^24 and
 *     the three must agree bit for bit; with the real scales they agree to float rounding;
 *   - libquant's decoder (the weight back in its logical basis) for gate_up, the core's decoder for
 *     the w4nl64 down weight, summed in double against the activation rotated back.
 */
#include "rad_test.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "rad_planes.h"
#include "rad_quant.h"
#include "rad_encoding.h"
#include "rad_core.h"
#include "format/radfile.h"
#include "format/encoding.h"
#include "../core/runtime/cputail_state.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace rad;

namespace {

uint64_t g_seed = 0x2545F4914F6CDD1Dull;
uint32_t rnd() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_seed >> 33);
}

RadParam pint(const char* k, long long v) {
    RadParam p;
    std::memset(&p, 0, sizeof p);
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}
RadParam pstr(const char* k, const char* v) {
    RadParam p;
    std::memset(&p, 0, sizeof p);
    p.key = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}

struct Plug {
    void* h = nullptr;
    int (*count)() = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;
    bool open(const std::string& path) {
        h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            std::printf("dlopen %s: %s\n", path.c_str(), dlerror());
            return false;
        }
        count = (int (*)())dlsym(h, "rad_kernel_count");
        at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        return count && at;
    }
    const RadKernelInfo* row(const char* op, const char* name = nullptr) const {
        for (int i = 0, n = count(); i < n; ++i) {
            const RadKernelInfo* k = at(i);
            if (k && k->op && std::strcmp(k->op, op) == 0 && (!name || (k->name && !std::strcmp(k->name, name))))
                return k;
        }
        return nullptr;
    }
};

/* One file entry's planes as the loader hands them to a hook. */
struct Ent {
    const RadFileEntry* e = nullptr;
    RadEncoding enc{};
    std::vector<const uint8_t*> data;      /* plane k, in the encoding's order */
    std::vector<int64_t> rows, cols;
    std::vector<std::vector<uint8_t>> own; /* a plane the test edited */
    int64_t N = 0, K = 0;
    int find(const char* role) const { return rad_enc_find(&enc, role); }
    bool load(const RadFile& f, const std::string& name) {
        e = f.find(name);
        if (!e) return false;
        enc = f.encoding(*e);
        N = e->shape[0];
        K = e->shape[1];
        for (int k = 0; k < enc.n_planes; ++k) {
            int64_t r = 0, c = 0;
            rad_enc_plane_dims(&enc.plane[k], N, K, &r, &c);
            const RadFilePlane& p = f.plane(*e, k);
            if ((int64_t)p.bytes != r * rad_enc_row_bytes(enc.plane[k].dtype, c)) return false;
            rows.push_back(r);
            cols.push_back(c);
            data.push_back(f.base() + p.offset);
        }
        return true;
    }
    std::vector<RadTensor> tensors(const std::vector<int>& sel) const {
        std::vector<RadTensor> t;
        for (int i : sel) {
            RadTensor x;
            std::memset(&x, 0, sizeof x);
            x.data = const_cast<uint8_t*>(data[(size_t)i]);
            x.dtype = enc.plane[i].dtype;
            x.rank = 2;
            x.shape[0] = rows[(size_t)i];
            x.shape[1] = cols[(size_t)i];
            rad_tensor_pack(&x);
            t.push_back(x);
        }
        return t;
    }
    /* Replace plane i by a copy the test may edit. */
    uint8_t* edit(int i, int64_t bytes) {
        own.emplace_back(data[(size_t)i], data[(size_t)i] + bytes);
        data[(size_t)i] = own.back().data();
        return own.back().data();
    }
};

/* The bytes a row's layout hook stores for planes `sel` of operand `opd`. */
bool store(const RadKernelInfo* k, const std::vector<RadParam>& p, int opd, const Ent& en,
           const std::vector<int>& sel, std::vector<uint8_t>* out, RadLayout* lay, std::string* why) {
    std::vector<RadTensor> t = en.tensors(sel);
    std::memset(lay, 0, sizeof *lay);
    const int rc = k->layout ? k->layout(p.data(), (int)p.size(), opd, &en.enc, sel.data(), t.data(), (int)sel.size(), lay)
                             : RAD_E_UNSUPPORTED;
    if (rc < 0) {
        *why = std::string("layout answered ") + std::to_string(rc);
        return false;
    }
    out->assign((size_t)lay->bytes, 0xA5);
    const int rr = k->relayout(p.data(), (int)p.size(), opd, &en.enc, sel.data(), t.data(), (int)sel.size(),
                               out->data(), lay->bytes);
    if (rr < 0) {
        *why = std::string("relayout answered ") + std::to_string(rr);
        return false;
    }
    return true;
}

bool ends_with(const char* s, const char* suf) {
    const size_t a = std::strlen(s), b = std::strlen(suf);
    return a >= b && !std::strcmp(s + a - b, suf);
}

struct Err {
    double rel = 0, maxabs = 0;
    int64_t bad = 0;
};
Err compare(const float* got, const float* want, int64_t n) {
    double num = 0, den = 0;
    Err e;
    for (int64_t i = 0; i < n; ++i) {
        const double d = (double)got[i] - (double)want[i];
        num += d * d;
        den += (double)want[i] * (double)want[i];
        e.maxabs = std::max(e.maxabs, std::fabs(d));
        if (got[i] != want[i]) ++e.bad;
    }
    e.rel = std::sqrt(num / std::max(den, 1e-300));
    return e;
}

struct Act {
    int M = 0;
    int64_t K = 0;
    std::vector<int8_t> q;
    std::vector<float> sc;
    std::vector<const int8_t*> aq;
    std::vector<const int32_t*> ab;
    std::vector<const float*> as;
    std::vector<int32_t> bias;
    void make(int m, int64_t k, int range, float scale0) {
        M = m;
        K = k;
        q.resize((size_t)(m * k));
        for (auto& c : q) c = (int8_t)((int)(rnd() % (uint32_t)(2 * range + 1)) - range);
        sc.resize((size_t)(m * (k / 128)));
        for (auto& s : sc) s = scale0 > 0 ? scale0 : 0.004f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
        bias.assign((size_t)(k / 8 + 64), 0);
    }
    CtRows rows() {
        aq.clear(); ab.clear(); as.clear();
        for (int r = 0; r < M; ++r) {
            aq.push_back(q.data() + (size_t)r * K);
            ab.push_back(bias.data());
            as.push_back(sc.data() + (size_t)r * (K / 128));
        }
        return CtRows{ aq.data(), ab.data(), as.data(), M, 0 };
    }
};

RadTensor dense(const void* d, uint32_t dt, int64_t r, int64_t c) {
    RadTensor x;
    std::memset(&x, 0, sizeof x);
    x.data = const_cast<void*>(d);
    x.dtype = dt;
    x.rank = 2;
    x.shape[0] = r;
    x.shape[1] = c;
    rad_tensor_pack(&x);
    return x;
}

/* gemm_nt_q i8a8h of a trellis weight over `en`'s planes, through `lib`'s own joined form. */
bool host_gemm(const Plug& lib, const Ent& en, Act& a, std::vector<float>* y, std::string* why) {
    const RadKernelInfo* k = lib.row("gemm_nt_q");
    if (!k || !k->launch) {
        *why = "no gemm_nt_q row";
        return false;
    }
    const int64_t N = en.N, K = en.K;
    std::vector<RadParam> p = { pint("M", a.M), pint("N", N), pint("K", K), pint("group", 128), pstr("dtype", "i8a8h") };
    const std::vector<int> selw = { en.find("codes"), en.find("trellis"), en.find("trellis.mad") };
    const std::vector<int> sels = { en.find("scale"), en.find("scale.col") };
    std::vector<uint8_t> bw, bs;
    RadLayout lw{}, ls{};
    if (!store(k, p, 2, en, selw, &bw, &lw, why)) { *why = "weight: " + *why; return false; }
    if (!store(k, p, 3, en, sels, &bs, &ls, why)) { *why = "scale: " + *why; return false; }
    y->assign((size_t)(a.M * N), -777.0f);
    RadTensor t[5] = { dense(a.q.data(), RAD_I8, a.M, K), dense(a.sc.data(), RAD_F32, a.M, K / 128),
                       dense(bw.data(), lw.dtype, N, K), dense(bs.data(), ls.dtype, N, K),
                       dense(y->data(), RAD_F32, a.M, N) };
    RadArgs args{};
    args.t = t;
    args.n_t = 5;
    args.p = p.data();
    args.n_p = (int)p.size();
    args.kv_used_max_h = -1;
    const int rc = k->launch(&args, nullptr);
    if (rc != RAD_OK) {
        *why = "launch answered " + std::to_string(rc);
        return false;
    }
    return true;
}

}  // namespace

TEST(qfn_experts_from_the_container_through_the_cpu_tail_kernels) {
    const char* path = std::getenv("RAD_QFN_REAL");
    const char* home = std::getenv("RAD_QFN_HOME");
    if (!path || !home) SKIP("set RAD_QFN_REAL and RAD_QFN_HOME to run on QFN's own bytes");
    RadFile f;
    REQUIRE(f.open(path) >= 0);
    const std::string H = home;
    Plug r4d, avx, ref;
    REQUIRE(r4d.open(H + "/kernels/libr4d.so"));
    REQUIRE(avx.open(H + "/kernels/libavx.so"));
    REQUIRE(ref.open(H + "/kernels/libref.so"));
    void* qh = dlopen((H + "/quantizers/libquant.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    REQUIRE(qh != nullptr);
    auto qcount = (int (*)())dlsym(qh, "rad_quant_count");
    auto qat = (const RadQuantizerInfo* (*)(int))dlsym(qh, "rad_quant_at");
    REQUIRE(qcount && qat);
    const RadKernelInfo* rgu = r4d.row("moe_gemm_q", "moe_gemm_iqr");
    const RadKernelInfo* rdn = r4d.row("moe_gemm_q", "moe_gemm_w4a8i8");
    REQUIRE(rgu && rdn);

    /* the layers that carry trellis experts */
    std::vector<int> layers;
    for (int l = 0; l < 128; ++l) {
        Ent probe;
        if (probe.load(f, "blk." + std::to_string(l) + ".ffn_gate_up_exps.0.weight") && rad_enc_is(&probe.enc, "trellis"))
            layers.push_back(l);
    }
    std::printf("trellis layers: %zu (first %d, last %d)\n", layers.size(), layers.empty() ? -1 : layers.front(),
                layers.empty() ? -1 : layers.back());
    REQUIRE(layers.size() >= 3);
    std::vector<int> pick = { layers.front(), layers[layers.size() / 4], layers[layers.size() / 2],
                              layers[3 * layers.size() / 4], layers.back() };
    const int experts[] = { 0, 1, 2, 3, 100, 255, 300, 511 };

    const int64_t fc = 640, E = 2560;
    const int fmt = RAD_CPU_TAIL_FMT_TRELLIS_GATED;
    const CtFormat* cf = ct_trellis_format(fmt);
    REQUIRE(cf != nullptr);
    int nexp = 0, nbad = 0;
    double worst_unit = 0, worst_avx = 0, worst_ref = 0, worst_dec = 0, worst_dn = 0, worst_dn_vs_exact = 0;
    double cal_gu = 0, cal_dn = 0;

    for (int layer : pick)
        for (int ex : experts) {
            const std::string base = "blk." + std::to_string(layer);
            Ent gu, dn;
            if (!gu.load(f, base + ".ffn_gate_up_exps." + std::to_string(ex) + ".weight") ||
                !dn.load(f, base + ".ffn_down_exps." + std::to_string(ex) + ".weight") || !rad_enc_is(&gu.enc, "trellis") ||
                !rad_enc_is(&dn.enc, "affine")) {
                std::printf("layer %d expert %d: not a trellis + w4nl64 pair (skipped)\n", layer, ex);
                continue;
            }
            REQUIRE(gu.N == 2 * fc && gu.K == E && dn.N == E && dn.K == fc);
            ++nexp;

            /* ---- the pool's bytes for gate_up: libr4d's own relayout of the file's planes ---- */
            const std::vector<RadParam> pg = { pint("N", gu.N), pint("K", gu.K), pint("group", 128), pstr("dtype", "i8a8h") };
            const std::vector<int> selw = { gu.find("codes"), gu.find("trellis"), gu.find("trellis.mad") };
            const std::vector<int> sels = { gu.find("scale"), gu.find("scale.col") };
            auto card_gu = [&](const Ent& en, std::vector<uint8_t>* w, std::vector<uint8_t>* s, RadLayout* lw, RadLayout* ls) {
                std::string why;
                int ow = -1, os = -1;
                for (int opd = 0; opd < 8 && (ow < 0 || os < 0); ++opd) {
                    std::vector<uint8_t> tmp;
                    RadLayout l{};
                    if (ow < 0 && store(rgu, pg, opd, en, selw, &tmp, &l, &why) && l.tag && ends_with(l.tag, ".iqr.w")) {
                        ow = opd; *w = tmp; *lw = l;
                    }
                    if (os < 0 && store(rgu, pg, opd, en, sels, &tmp, &l, &why) && l.tag && ends_with(l.tag, ".iqr.s")) {
                        os = opd; *s = tmp; *ls = l;
                    }
                }
                return ow >= 0 && os >= 0;
            };
            std::vector<uint8_t> cw, cs;
            RadLayout lw{}, ls{};
            REQUIRE(card_gu(gu, &cw, &cs, &lw, &ls));
            /* the format's own acceptance of exactly those layouts */
            CtFmtParams fp;
            std::string why;
            {
                WeightInfo wi;
                wi.stored_dtype = lw.dtype; wi.layout_tag = lw.tag; wi.stored_bytes = lw.bytes;
                CHECK_EQ(cf->bind_part(wi, 0, fc, E, &fp, &why), 0);
                WeightInfo ws;
                ws.stored_dtype = ls.dtype; ws.layout_tag = ls.tag; ws.stored_bytes = ls.bytes;
                CHECK_EQ(cf->bind_part(ws, 1, fc, E, &fp, &why), 0);
            }

            /* ---- gate_up, exact: unit scales and small activations, every sum an integer < 2^24 ---- */
            {
                Ent u = gu;                                 /* copies of the planes with 1.0 scales */
                const int isc = u.find("scale"), icf = u.find("scale.col");
                float* rs = (float*)u.edit(isc, u.N * 4);
                float* cf1 = (float*)u.edit(icf, (u.K / 128) * 4);
                for (int64_t i = 0; i < u.N; ++i) rs[i] = 1.0f;
                for (int64_t i = 0; i < u.K / 128; ++i) cf1[i] = 1.0f;
                std::vector<uint8_t> uw, us;
                RadLayout luw{}, lus{};
                REQUIRE(card_gu(u, &uw, &us, &luw, &lus));
                Act a;
                a.make(3, u.K, 31, 1.0f);
                std::vector<float> ya, yr;
                std::string w1;
                REQUIRE(host_gemm(avx, u, a, &ya, &w1));
                REQUIRE(host_gemm(ref, u, a, &yr, &w1));
                for (int level : { 3, (int)kCtLvScalar }) {
                    const CtKernel* k = ct_find_kernel(fmt, level);
                    REQUIRE(k != nullptr);
                    CtJob jb{};
                    jb.gu = (uint64_t)(uintptr_t)uw.data();
                    jb.gus = (uint64_t)(uintptr_t)us.data();
                    std::vector<float> got((size_t)(3 * u.N), 0.f), out((size_t)kCtMaxSlots * kCtChunkMax);
                    for (int64_t n0 = 0; n0 < u.N; n0 += 128) {
                        k->gu(jb, n0, n0 + 128, u.N, u.K, a.rows(), fp, out.data());
                        for (int r = 0; r < 3; ++r)
                            for (int64_t n = n0; n < n0 + 128; ++n) got[(size_t)(r * u.N + n)] = out[(size_t)r * kCtChunkMax + (size_t)(n - n0)];
                    }
                    const Err ea = compare(got.data(), ya.data(), 3 * u.N), er = compare(got.data(), yr.data(), 3 * u.N);
                    worst_unit = std::max(worst_unit, (double)(ea.bad + er.bad));
                    if (ea.bad || er.bad)
                        std::printf("layer %d expert %d level %d unit scales: %lld differ from libavx, %lld from libref (max abs %.3g / %.3g)\n",
                                    layer, ex, level, (long long)ea.bad, (long long)er.bad, ea.maxabs, er.maxabs);
                    CHECK_EQ(ea.bad, 0);
                    CHECK_EQ(er.bad, 0);
                }
            }

            /* ---- gate_up with the real scales and activations ---- */
            Act a;
            a.make(3, gu.K, 127, 0.f);
            std::vector<float> ya, yr;
            REQUIRE(host_gemm(avx, gu, a, &ya, &why));
            REQUIRE(host_gemm(ref, gu, a, &yr, &why));
            std::vector<float> mine[2];
            int li = 0;
            for (int level : { 3, (int)kCtLvScalar }) {
                const CtKernel* k = ct_find_kernel(fmt, level);
                CtJob jb{};
                jb.gu = (uint64_t)(uintptr_t)cw.data();
                jb.gus = (uint64_t)(uintptr_t)cs.data();
                mine[li].assign((size_t)(3 * gu.N), 0.f);
                std::vector<float> out((size_t)kCtMaxSlots * kCtChunkMax);
                for (int64_t n0 = 0; n0 < gu.N; n0 += 128) {
                    k->gu(jb, n0, n0 + 128, gu.N, gu.K, a.rows(), fp, out.data());
                    for (int r = 0; r < 3; ++r)
                        for (int64_t n = n0; n < n0 + 128; ++n) mine[li][(size_t)(r * gu.N + n)] = out[(size_t)r * kCtChunkMax + (size_t)(n - n0)];
                }
                const Err ea = compare(mine[li].data(), ya.data(), 3 * gu.N), er = compare(mine[li].data(), yr.data(), 3 * gu.N);
                worst_avx = std::max(worst_avx, ea.rel);
                worst_ref = std::max(worst_ref, er.rel);
                if (ea.rel > 1e-5 || er.rel > 1e-5) {
                    std::printf("layer %d expert %d level %d: rel L2 %.3g vs libavx, %.3g vs libref\n", layer, ex, level, ea.rel, er.rel);
                    ++nbad;
                }
                ++li;
            }
            /* libquant's decode of the weight, in its logical basis: y = W_log . (H x_rot) * c */
            {
                std::vector<const void*> planes;
                for (auto* d : gu.data) planes.push_back(d);
                std::vector<float> W((size_t)(gu.N * gu.K), 0.f);
                RadQuantWeight qw{};
                qw.rows = gu.N; qw.cols = gu.K; qw.layer = layer; qw.expert = ex;
                int rc = RAD_E_UNSUPPORTED;
                for (int i = 0; i < qcount() && rc == RAD_E_UNSUPPORTED; ++i)
                    if (qat(i)->decode) rc = qat(i)->decode(&gu.enc, &qw, planes.data(), 0, gu.N, W.data());
                REQUIRE_EQ(rc, RAD_OK);
                /* x rotated back: dequantised int8 activations, one 128-block Hadamard each */
                std::vector<double> best(3);
                const double cands[3] = { 1.0, 1.0 / std::sqrt(128.0), 1.0 / 128.0 };
                int bi = -1;
                double berr = 1e300;
                std::vector<float> ydec[3];
                for (int c = 0; c < 3; ++c) {
                    std::vector<float> xl((size_t)(3 * gu.K));
                    for (int r = 0; r < 3; ++r)
                        for (int64_t kb = 0; kb < gu.K / 128; ++kb) {
                            float v[128];
                            for (int j = 0; j < 128; ++j) v[j] = (float)a.q[(size_t)(r * gu.K + kb * 128 + j)] * a.sc[(size_t)(r * (gu.K / 128) + kb)];
                            fwht_inplace(v, 128);
                            for (int j = 0; j < 128; ++j) xl[(size_t)(r * gu.K + kb * 128 + j)] = (float)(v[j] * cands[c]);
                        }
                    ydec[c].assign((size_t)(3 * gu.N), 0.f);
                    for (int r = 0; r < 3; ++r)
                        for (int64_t n = 0; n < gu.N; ++n) {
                            double s = 0;
                            for (int64_t k = 0; k < gu.K; ++k) s += (double)W[(size_t)(n * gu.K + k)] * (double)xl[(size_t)(r * gu.K + k)];
                            ydec[c][(size_t)(r * gu.N + n)] = (float)s;
                        }
                    const Err e = compare(ydec[c].data(), mine[0].data(), 3 * gu.N);
                    if (e.rel < berr) { berr = e.rel; bi = c; }
                }
                if (cal_gu == 0) { cal_gu = (double)bi + 1; std::printf("gate_up: libquant decode matches with activation scale candidate %d (1, 1/sqrt(128), 1/128), rel L2 %.3g\n", bi, berr); }
                CHECK_EQ((double)bi + 1, cal_gu);
                worst_dec = std::max(worst_dec, berr);
                if (berr > 2e-3) { std::printf("layer %d expert %d: libquant decode rel L2 %.3g\n", layer, ex, berr); ++nbad; }
            }

            /* ---- down: libr4d's pool bytes for the codebook weight, int8 levels, against the core's decode ---- */
            {
                const std::vector<RadParam> pd = { pint("N", dn.N), pint("K", dn.K), pint("group", 128), pstr("dtype", "w4nl64a8i8h") };
                const int ic = dn.find("codes"), isc = dn.find("scale"), is1 = dn.find("scale.1"), it = dn.find("table");
                std::vector<uint8_t> dw, ds;
                RadLayout ldw{}, lds{};
                bool gw = false, gs = false;
                const std::vector<std::vector<int>> wsels = { { ic }, { ic, it }, { ic, is1, it }, { ic, isc, is1, it } };
                const std::vector<std::vector<int>> ssels = { { isc }, { isc, is1 }, { isc, is1, it }, { isc, it } };
                for (int opd = 0; opd < 8 && !(gw && gs); ++opd) {
                    for (const auto& sl : wsels) {
                        std::vector<uint8_t> tmp; RadLayout l{}; std::string w2;
                        if (!gw && store(rdn, pd, opd, dn, sl, &tmp, &l, &w2) && l.tag && ends_with(l.tag, "moew4nh64.w")) { gw = true; dw = tmp; ldw = l; }
                    }
                    for (const auto& sl : ssels) {
                        std::vector<uint8_t> tmp; RadLayout l{}; std::string w2;
                        if (!gs && store(rdn, pd, opd, dn, sl, &tmp, &l, &w2) && l.tag && ends_with(l.tag, "moew4nh64.s")) { gs = true; ds = tmp; lds = l; }
                    }
                }
                REQUIRE(gw && gs);
                WeightInfo wi;
                wi.stored_dtype = ldw.dtype; wi.layout_tag = ldw.tag; wi.stored_bytes = ldw.bytes;
                CHECK_EQ(cf->bind_part(wi, 2, fc, E, &fp, &why), 0);
                WeightInfo ws;
                ws.stored_dtype = lds.dtype; ws.layout_tag = lds.tag; ws.stored_bytes = lds.bytes;
                CHECK_EQ(cf->bind_part(ws, 3, fc, E, &fp, &why), 0);

                Act ad;
                ad.make(3, dn.K, 127, 0.f);
                EncodedView v;
                std::vector<const void*> dpl(dn.data.begin(), dn.data.end());
                enc_view(dn.enc, dn.N, dn.K, dpl.data(), &v);
                std::vector<float> W((size_t)(dn.N * dn.K));
                std::string w3;
                REQUIRE_EQ(enc_decode_rows(v, 0, dn.N, W.data(), &w3), RAD_OK);
                const double cands[3] = { 1.0, 1.0 / std::sqrt(128.0), 1.0 / 128.0 };
                for (int level : { 3, (int)kCtLvScalar }) {
                    const CtKernel* k = ct_find_kernel(fmt, level);
                    CtJob jb{};
                    jb.dn = (uint64_t)(uintptr_t)dw.data();
                    jb.dns = (uint64_t)(uintptr_t)ds.data();
                    std::vector<float> got((size_t)(3 * dn.N), 0.f), out((size_t)kCtMaxSlots * kCtChunkMax);
                    for (int64_t n0 = 0; n0 < dn.N; n0 += 64) {
                        k->dn(jb, n0, n0 + 64, dn.N, dn.K, ad.rows(), fp, out.data());
                        for (int r = 0; r < 3; ++r)
                            for (int64_t n = n0; n < n0 + 64; ++n) got[(size_t)(r * dn.N + n)] = out[(size_t)r * kCtChunkMax + (size_t)(n - n0)];
                    }
                    int bi = -1; double berr = 1e300;
                    for (int c = 0; c < 3; ++c) {
                        std::vector<float> yd((size_t)(3 * dn.N), 0.f);
                        for (int r = 0; r < 3; ++r) {
                            std::vector<float> xl((size_t)dn.K);
                            for (int64_t kb = 0; kb < dn.K / 128; ++kb) {
                                float vv[128];
                                for (int j = 0; j < 128; ++j) vv[j] = (float)ad.q[(size_t)(r * dn.K + kb * 128 + j)] * ad.sc[(size_t)(r * (dn.K / 128) + kb)];
                                fwht_inplace(vv, 128);
                                for (int j = 0; j < 128; ++j) xl[(size_t)(kb * 128 + j)] = (float)(vv[j] * cands[c]);
                            }
                            for (int64_t n = 0; n < dn.N; ++n) {
                                double s = 0;
                                for (int64_t kk = 0; kk < dn.K; ++kk) s += (double)W[(size_t)(n * dn.K + kk)] * (double)xl[(size_t)kk];
                                yd[(size_t)(r * dn.N + n)] = (float)s;
                            }
                        }
                        const Err e = compare(got.data(), yd.data(), 3 * dn.N);
                        if (e.rel < berr) { berr = e.rel; bi = c; }
                    }
                    if (cal_dn == 0) { cal_dn = (double)bi + 1; std::printf("down: core decode matches with activation scale candidate %d, rel L2 %.3g\n", bi, berr); }
                    CHECK_EQ((double)bi + 1, cal_dn);
                    worst_dn = std::max(worst_dn, berr);
                    if (berr > 6e-3) { std::printf("layer %d expert %d down level %d: rel L2 vs the exact table %.3g\n", layer, ex, level, berr); ++nbad; }
                }
            }
        }
    std::printf("%d experts from %zu layers checked. gate_up unit-scale mismatches (libavx+libref, summed): %.0f; real scales: worst rel L2 vs libavx %.3g, vs libref %.3g, vs libquant decode %.3g; down vs core decode %.3g\n",
                nexp, pick.size(), worst_unit, worst_avx, worst_ref, worst_dec, worst_dn);
    REQUIRE(nexp >= 24);
    CHECK_EQ(nbad, 0);
    (void)worst_dn_vs_exact;
}

RAD_TEST_MAIN()
