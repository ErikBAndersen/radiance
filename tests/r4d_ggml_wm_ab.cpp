/* r4d_ggml_wm_ab -- moe_gemm_ggml and gemm_nt_ggml past the decode bands at Qwen3.8-Flash-Next's prefill
 * shapes: each library's error against a double reference over libquant's dequantiser, the two libraries'
 * outputs against each other, and the time a call. A card bench, run by hand (not a ctest entry).
 *
 *   r4d_ggml_wm_ab <libr4d.so> [<baseline libr4d.so>] [case-name substring]
 *
 * The first library is the one under test; a second (say one without the WMMA form for a type) runs the
 * same operands, and its outputs are compared with the first's: bf16 values equal, within 1 ulp, the most
 * ulps apart. Every case holds both to the reference on a sample of rows (up to 6 experts x 16 rows, all
 * N columns): max |y - ref|, max |y - ref| / l1 (r4d_ggml_wm_device_test's measure: l1 = sum |w x| over
 * the dot), and the relative rms ||y - ref|| / ||ref||. The outputs are bf16, so either library's error is
 * at least the output rounding (~2^-9 relative).
 *
 * Cases (blocks random but for their f16 fields, held to llama.cpp-like scales: d a positive normal in
 * [2^-8, 2^-7), q5_1's m near -16 d, q4_K's dmin like d; activations uniform in [-1, 1]):
 *   moe <type> K N R: 512 experts, R sorted rows each on 32768 / R of them (a_order sorted, the down
 *     projection's), R = 64, 256, 1024, 4096: q5_1 and q8_0 at K = 640, N = 2560 (the down experts);
 *     q4_K at K = 2560, N = 1280 (the gate/up experts, the WMMA kernel's even-count path); q5_1 at
 *     K = 2560 (its even-count path).
 *   moe8k <type>: an 8192-token step at top 10 over 512 experts, a skewed routing (Gumbel top-10 over
 *     weights 1 / (e + 8)), 81920 sorted rows.
 *   dense q8_0 K = 640, N = 2560 at M = 1024, 4096, 8192 (the shared expert's down projection); q5_1 at
 *     M = 4096.
 *   dec <type> K N: a decode step's routed experts on the gemv row (Qwen4-35B-A3B UD-Q4_K_XL: one token at
 *     top 8 over 256 experts; gate|up q4_K / q5_K at K = 2048, N = 1024; down q6_K / q5_K at K = 512,
 *     N = 2048), timed over 32 routings with no expert shared (dec_case).
 *   ddec q8_0 K N: the same model's Q8_0 trunk at one token (out_proj / o_proj [2048, 4096], an in_proj-sized
 *     [8192, 2048], [2048, 2048]), timed through 16 matrices (ddec_case).
 * Timing: 3 warm-up calls, then 20 calls each between two events; the median and the minimum a call. It is
 * the op's time on an otherwise idle card, not a claim about a serve step.
 */
#include <chrono>
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "rad_dev_buf.h"
#include "lq_ggml_dequant.h"
#include "lq_ggml_planes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#define OK(expr)                                                                              \
    do { const int rc_ = (expr);                                                              \
         if (rc_ != RAD_OK) throw std::runtime_error(#expr " = " + std::to_string(rc_)); } while (0)

struct Lib {
    KernelPlugin p;
    const RadKernelInfo *moe32 = nullptr, *moe256 = nullptr, *gemm32 = nullptr, *moe32g = nullptr, *moe256g = nullptr;
    std::string path;
    explicit Lib(const char* f) : path(f) {
        p.open_or_throw(f, false);
        moe32 = p.row_or_throw("moe_gemm_ggml_qk32_tiled");
        moe256 = p.row_or_throw("moe_gemm_ggml_qk256_tiled");
        gemm32 = p.row_or_throw("gemm_nt_ggml_qk32_tiled");
        moe32g = p.row_or_throw("moe_gemm_ggml_qk32_gemv");
        moe256g = p.row_or_throw("moe_gemm_ggml_qk256_gemv");
    }
};

uint64_t splitmix(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

/* ne experts of [N, K] blocks of one type, back to back, random but for the f16 fields. */
struct Weights {
    const char* name;
    uint32_t type;
    int ne, N, K, qk, bb;
    long long rb;
    std::vector<uint8_t> w;
    Weights(const char* nm, uint32_t ty, int ne_, int N_, int K_, uint64_t seed)
        : name(nm), type(ty), ne(ne_), N(N_), K(K_) {
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(ty);
        if (!k) throw std::runtime_error(std::string("no block definition for ") + nm);
        qk = (int)k->block;
        bb = (int)k->block_bytes;
        rb = (long long)(K / qk) * bb;
        w.resize((size_t)rb * N * ne);
        uint64_t s = seed;
        for (size_t i = 0; i + 8 <= w.size(); i += 8) {
            const uint64_t v = splitmix(s);
            std::memcpy(&w[i], &v, 8);
        }
        const size_t nb = w.size() / (size_t)bb;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = &w[b * (size_t)bb];
            const uint16_t d = (uint16_t)(0x1c00u + splitmix(s) % 0x0800u);   /* [2^-8, 2^-7) */
            std::memcpy(p + (ty == 14 ? 208 : 0), &d, 2);   /* q6_K keeps its d last */
            if (ty == 7) {   /* q5_1: m = -16 d, give or take 2% */
                const uint16_t m = (uint16_t)(0x8000u | (uint16_t)(d + 0x1000u + splitmix(s) % 41u - 20u));
                std::memcpy(p + 2, &m, 2);
            } else if (ty == 12 || ty == 13) {   /* q4_K, q5_K: dmin */
                const uint16_t dm = (uint16_t)(0x1c00u + splitmix(s) % 0x0800u);
                std::memcpy(p + 2, &dm, 2);
            }
        }
    }
    const uint8_t* expert(int e) const { return &w[(size_t)e * N * rb]; }
    /* expert e's values, [N, K] */
    std::vector<float> values(int e) const {
        std::vector<float> v((size_t)N * K);
        const lq::ggml::DequantFn dq = lq::ggml::dequant_of(type);
        for (int n = 0; n < N; ++n) dq(expert(e) + (size_t)n * rb, &v[(size_t)n * K], K);
        return v;
    }
};

std::vector<uint16_t> acts(long long rows, int K, uint64_t seed) {
    std::vector<uint16_t> x((size_t)rows * K);
    uint64_t s = seed;
    for (auto& v : x) v = rad_f32_to_bf16((float)((double)(splitmix(s) >> 11) * 0x1.0p-53 * 2.0 - 1.0));
    return x;
}

double bf(uint16_t v) { return rad_bf16_to_f32(v); }
int ulps(uint16_t a, uint16_t b) {   /* bf16 ulps apart (same-sign magnitudes as integers) */
    auto key = [](uint16_t v) { return (v & 0x8000) ? -(int)(v & 0x7fff) : (int)v; };
    return std::abs(key(a) - key(b));
}

struct Err { double max_abs = 0, max_l1 = 0, se = 0, sr = 0; bool finite = true; };

/* A routed case's rows for the reference check: (sorted row, expert, activation row). */
struct Probe { int row, e, xrow; };

Err check(const Weights& W, const std::vector<uint16_t>& x, const std::vector<uint16_t>& y, int N,
          const std::vector<Probe>& probes) {
    Err r;
    int cur = -1;
    std::vector<float> v;
    for (const Probe& p : probes) {
        if (p.e != cur) { v = W.values(p.e); cur = p.e; }
        const uint16_t* xr = &x[(size_t)p.xrow * W.K];
        for (int n = 0; n < N; ++n) {
            double ref = 0, l1 = 0;
            const float* wr = &v[(size_t)n * W.K];
            for (int k = 0; k < W.K; ++k) {
                const double t = (double)wr[k] * bf(xr[k]);
                ref += t;
                l1 += std::fabs(t);
            }
            const double g = bf(y[(size_t)p.row * N + n]);
            if (!std::isfinite(g)) { r.finite = false; continue; }
            const double e = std::fabs(g - ref);
            r.max_abs = std::max(r.max_abs, e);
            r.max_l1 = std::max(r.max_l1, e / (l1 + 1e-30));
            r.se += e * e;
            r.sr += ref * ref;
        }
    }
    return r;
}

struct Timed { double med = -1, mn = -1; };

template <class F>
Timed time_calls(F&& call, RadStream s) {
    /* Host clock around each call + a stream sync: rad_event_elapsed_ms returned 0 for every pair on the AQL
     * backend (out-20261215-150406), so device events are not used. The sync adds launch latency (tens of us)
     * to every sample; the comparison between the two libraries carries the same overhead. */
    for (int i = 0; i < 3; ++i) OK(call());
    OK(rad_stream_sync(s));
    std::vector<double> ms(20);
    for (int i = 0; i < 20; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        OK(call());
        OK(rad_stream_sync(s));
        ms[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    std::sort(ms.begin(), ms.end());
    return { (ms[9] + ms[10]) / 2, ms[0] };
}

struct Run { std::vector<uint16_t> y; Timed t; int rc = RAD_OK; };

void report(const char* label, const std::vector<std::string>& libs, const std::vector<Run>& runs,
            const std::vector<Err>& errs, double flop) {
    for (size_t i = 0; i < runs.size(); ++i) {
        if (runs[i].rc != RAD_OK) {
            std::printf("%-34s lib%zu  launch rc %d\n", label, i, runs[i].rc);
            continue;
        }
        const Err& e = errs[i];
        std::printf("%-34s lib%zu  %9.3f ms (min %9.3f)  %7.2f TFLOP/s  max|err| %.3g  max err/l1 %.3g  rel rms %.3g%s\n",
                    label, i, runs[i].t.med, runs[i].t.mn, flop / (runs[i].t.med * 1e-3) / 1e12, e.max_abs, e.max_l1,
                    std::sqrt(e.se / (e.sr + 1e-300)), e.finite ? "" : "  NON-FINITE");
    }
    if (runs.size() == 2 && runs[0].rc == RAD_OK && runs[1].rc == RAD_OK) {
        size_t eq = 0, le1 = 0;
        int worst = 0;
        for (size_t i = 0; i < runs[0].y.size(); ++i) {
            const int u = ulps(runs[0].y[i], runs[1].y[i]);
            eq += u == 0;
            le1 += u <= 1;
            worst = std::max(worst, u);
        }
        const double n = (double)runs[0].y.size();
        std::printf("%-34s lib0 vs lib1: %.4f equal, %.4f within 1 ulp, at most %d ulps; time lib1 / lib0 %.2fx\n",
                    label, eq / n, le1 / n, worst, runs[1].t.med / runs[0].t.med);
    }
    (void)libs;
    std::fflush(stdout);
}

/* moe_gemm_ggml over W's experts: off/sorted as given (a_order sorted: row i reads x row i). */
void moe_case(const char* label, std::vector<Lib*>& libs, const Weights& W, const std::vector<int32_t>& off,
              RadStream s) {
    const int ne = W.ne, N = W.N, K = W.K;
    const long long T = off[ne];
    std::vector<int32_t> sorted((size_t)T);
    for (long long i = 0; i < T; ++i) sorted[(size_t)i] = (int32_t)i;
    const auto x = acts(T, K, 0x5151u + (uint64_t)T * 7 + W.type);
    RadDevPool d;
    void* dw = d.put(W.w.data(), W.w.size(), s);
    void* dx = d.put(x.data(), x.size() * 2, s);
    void* dso = d.put(sorted.data(), sorted.size() * 4, s);
    void* dof = d.put(off.data(), off.size() * 4, s);
    void* dy = d.put(nullptr, (size_t)T * N * 2, s);
    RadTensor Wt{};
    Wt.data = dw; Wt.dtype = RAD_U8; Wt.rank = 3;
    Wt.shape[0] = ne; Wt.shape[1] = N; Wt.shape[2] = W.rb;
    Wt.stride[0] = N * W.rb; Wt.stride[1] = W.rb; Wt.stride[2] = 1;
    RadTensor so{}, of{};
    so.data = dso; so.dtype = RAD_I32; so.rank = 1; so.shape[0] = T; so.stride[0] = 1;
    of.data = dof; of.dtype = RAD_I32; of.rank = 1; of.shape[0] = ne + 1; of.stride[0] = 1;
    RadTensor t[5] = { rad_tensor_2d(dx, RAD_BF16, T, K), Wt, so, of, rad_tensor_2d(dy, RAD_BF16, T, N) };
    std::vector<RadParam> p = { RAD_STR("type", W.name), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("n_expert", ne),
                                RAD_INT("top_k", 10), RAD_STR("a_order", "sorted"), RAD_STR("dtype", "bf16") };
    RadArgs a{};
    a.t = t; a.n_t = 5; a.p = p.data(); a.n_p = p.size();
    /* probes: up to 6 experts with rows (first, last, the most loaded, three between), 16 rows each spread
     * over the expert's run */
    std::vector<int> live;
    for (int e = 0; e < ne; ++e)
        if (off[e + 1] > off[e]) live.push_back(e);
    std::vector<int> pick;
    if (!live.empty()) {
        int big = live[0];
        for (int e : live) if (off[e + 1] - off[e] > off[big + 1] - off[big]) big = e;
        const size_t L = live.size();
        for (size_t i : { (size_t)0, L / 4, L / 2, (3 * L) / 4, L - 1 }) pick.push_back(live[std::min(i, L - 1)]);
        pick.push_back(big);
        std::sort(pick.begin(), pick.end());
        pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
    }
    std::vector<Probe> probes;
    for (int e : pick) {
        const int n = off[e + 1] - off[e];
        for (int j = 0; j < 16 && j < n; ++j) {
            const int r = off[e] + (int)((long long)j * (n - 1) / 15);
            probes.push_back({ r, e, r });
        }
    }
    std::vector<Run> runs;
    std::vector<Err> errs;
    std::vector<std::string> names;
    for (Lib* L : libs) {
        const RadKernelInfo* k = W.qk == 256 ? L->moe256 : L->moe32;
        Run r;
        OK(rad_memset_async(dy, 0, T * N * 2, s));
        r.rc = k->launch(&a, s);
        if (r.rc == RAD_OK) {
            r.y.resize((size_t)T * N);
            OK(rad_memcpy_async(r.y.data(), dy, (int64_t)r.y.size() * 2, s));
            OK(rad_stream_sync(s));
            r.t = time_calls([&] { return k->launch(&a, s); }, s);
            errs.push_back(check(W, x, r.y, N, probes));
        } else {
            errs.push_back({});
        }
        runs.push_back(std::move(r));
        names.push_back(L->path);
    }
    report(label, names, runs, errs, 2.0 * (double)T * N * K);
}

/* A decode step's routed experts (Qwen4-35B-A3B: one token at top 8 over 256 experts, the gemv row): gate_up
 * reads the token's one row (a_order token), down the 8 activated rows (a_order sorted). Routing g of G = ne /
 * top_k takes experts g, g + G, ..., none shared, and the timed loop walks all G, so each call streams its 8
 * experts' weights from DRAM (G x 8 experts are past the card's 64 MiB cache). A call's time is a loop of
 * reps x G back-to-back launches over the host clock, the median of 5 loops: the launches' overhead is in it,
 * the same for both libraries. The outputs of all G routings are compared. */
void dec_case(const char* label, std::vector<Lib*>& libs, const Weights& W, bool token_order, int top_k,
              RadStream s) {
    const int ne = W.ne, N = W.N, K = W.K, G = ne / top_k, T = top_k, xr = token_order ? 1 : T;
    const auto x = acts(xr, K, 0xdec0u + W.type + (uint64_t)K);
    std::vector<int32_t> sorted((size_t)T);
    for (int i = 0; i < T; ++i) sorted[(size_t)i] = i;   /* one token: sorted row i is slot i */
    RadDevPool d;
    void* dw = d.put(W.w.data(), W.w.size(), s);
    void* dx = d.put(x.data(), x.size() * 2, s);
    void* dso = d.put(sorted.data(), sorted.size() * 4, s);
    void* dy = d.put(nullptr, (size_t)T * N * 2, s);
    std::vector<std::vector<int32_t>> offs((size_t)G);
    std::vector<void*> dof((size_t)G);
    for (int g = 0; g < G; ++g) {
        std::vector<int32_t>& off = offs[(size_t)g];
        off.assign((size_t)ne + 1, 0);
        int32_t at = 0;
        for (int e = 0; e < ne; ++e) {
            off[(size_t)e] = at;
            if (e % G == g) ++at;
        }
        off[(size_t)ne] = at;
        dof[(size_t)g] = d.put(off.data(), off.size() * 4, s);
    }
    RadTensor Wt{};
    Wt.data = dw; Wt.dtype = RAD_U8; Wt.rank = 3;
    Wt.shape[0] = ne; Wt.shape[1] = N; Wt.shape[2] = W.rb;
    Wt.stride[0] = N * W.rb; Wt.stride[1] = W.rb; Wt.stride[2] = 1;
    RadTensor so{};
    so.data = dso; so.dtype = RAD_I32; so.rank = 1; so.shape[0] = T; so.stride[0] = 1;
    std::vector<std::array<RadTensor, 5>> ts((size_t)G);
    for (int g = 0; g < G; ++g) {
        RadTensor of{};
        of.data = dof[(size_t)g]; of.dtype = RAD_I32; of.rank = 1; of.shape[0] = ne + 1; of.stride[0] = 1;
        ts[(size_t)g] = { rad_tensor_2d(dx, RAD_BF16, xr, K), Wt, so, of, rad_tensor_2d(dy, RAD_BF16, T, N) };
    }
    std::vector<RadParam> p = { RAD_STR("type", W.name), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("n_expert", ne),
                                RAD_INT("top_k", top_k), RAD_STR("a_order", token_order ? "token" : "sorted"),
                                RAD_STR("dtype", "bf16") };
    std::vector<RadArgs> as((size_t)G);
    for (int g = 0; g < G; ++g) {
        as[(size_t)g].t = ts[(size_t)g].data(); as[(size_t)g].n_t = 5;
        as[(size_t)g].p = p.data(); as[(size_t)g].n_p = p.size();
    }
    std::vector<Probe> probes;   /* routings 0 and G / 2, every row */
    for (int g : { 0, G / 2 })
        for (int i = 0; i < T; ++i) probes.push_back({ g * T + i, g + i * G, token_order ? 0 : i });
    std::vector<Run> runs;
    std::vector<Err> errs;
    std::vector<std::string> names;
    for (Lib* L : libs) {
        const RadKernelInfo* k = W.qk == 256 ? L->moe256g : L->moe32g;
        Run r;
        r.y.resize((size_t)G * T * N);
        for (int g = 0; g < G && r.rc == RAD_OK; ++g) {
            OK(rad_memset_async(dy, 0, (int64_t)T * N * 2, s));
            r.rc = k->launch(&as[(size_t)g], s);
            if (r.rc == RAD_OK) OK(rad_memcpy_async(&r.y[(size_t)g * T * N], dy, (int64_t)T * N * 2, s));
            OK(rad_stream_sync(s));
        }
        if (r.rc == RAD_OK) {
            const int reps = 10;
            auto loop = [&]() -> int {
                for (int i = 0; i < reps; ++i)
                    for (int g = 0; g < G; ++g) {
                        const int rc = k->launch(&as[(size_t)g], s);
                        if (rc != RAD_OK) return rc;
                    }
                return RAD_OK;
            };
            OK(loop());
            OK(rad_stream_sync(s));
            std::vector<double> ms(5);
            for (double& m : ms) {
                const auto t0 = std::chrono::steady_clock::now();
                OK(loop());
                OK(rad_stream_sync(s));
                m = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (reps * G);
            }
            std::sort(ms.begin(), ms.end());
            r.t = { ms[2], ms[0] };
            errs.push_back(check(W, x, r.y, N, probes));
        } else {
            errs.push_back({});
        }
        runs.push_back(std::move(r));
        names.push_back(L->path);
    }
    report(label, names, runs, errs, 2.0 * (double)T * N * K);
}

void dense_case(const char* label, std::vector<Lib*>& libs, const Weights& W, int M, RadStream s) {
    const int N = W.N, K = W.K;
    const auto x = acts(M, K, 0xd0d0u + (uint64_t)M * 3 + W.type);
    RadDevPool d;
    void* dw = d.put(W.expert(0), (size_t)N * W.rb, s);
    void* dx = d.put(x.data(), x.size() * 2, s);
    void* dy = d.put(nullptr, (size_t)M * N * 2, s);
    RadTensor t[3] = { rad_tensor_2d(dx, RAD_BF16, M, K), rad_tensor_2d(dw, RAD_U8, N, W.rb),
                       rad_tensor_2d(dy, RAD_BF16, M, N) };
    std::vector<RadParam> p = { RAD_STR("type", W.name), RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                                RAD_STR("dtype", "bf16") };
    RadArgs a{};
    a.t = t; a.n_t = 3; a.p = p.data(); a.n_p = p.size();
    std::vector<Probe> probes;
    for (int j = 0; j < 64; ++j) {
        const int r = (int)((long long)j * (M - 1) / 63);
        probes.push_back({ r, 0, r });
    }
    std::vector<Run> runs;
    std::vector<Err> errs;
    std::vector<std::string> names;
    for (Lib* L : libs) {
        Run r;
        OK(rad_memset_async(dy, 0, (int64_t)M * N * 2, s));
        r.rc = L->gemm32->launch(&a, s);
        if (r.rc == RAD_OK) {
            r.y.resize((size_t)M * N);
            OK(rad_memcpy_async(r.y.data(), dy, (int64_t)r.y.size() * 2, s));
            OK(rad_stream_sync(s));
            r.t = time_calls([&] { return L->gemm32->launch(&a, s); }, s);
            errs.push_back(check(W, x, r.y, N, probes));
        } else {
            errs.push_back({});
        }
        runs.push_back(std::move(r));
        names.push_back(L->path);
    }
    report(label, names, runs, errs, 2.0 * (double)M * N * K);
}

/* One-token GEMV through G distinct weight matrices (W's experts), so the timed loop streams them from memory
 * as a decode step does (G x the matrix is past the last-level cache), not from cache. */
void ddec_case(const char* label, std::vector<Lib*>& libs, const Weights& W, RadStream s) {
    const int G = W.ne, N = W.N, K = W.K;
    const auto x = acts(1, K, 0xdd0du + W.type + (uint64_t)K);
    RadDevPool d;
    void* dw = d.put(W.w.data(), W.w.size(), s);
    void* dx = d.put(x.data(), x.size() * 2, s);
    void* dy = d.put(nullptr, (size_t)N * 2, s);
    std::vector<std::array<RadTensor, 3>> ts((size_t)G);
    for (int g = 0; g < G; ++g)
        ts[(size_t)g] = { rad_tensor_2d(dx, RAD_BF16, 1, K),
                          rad_tensor_2d((uint8_t*)dw + (size_t)g * N * W.rb, RAD_U8, N, W.rb),
                          rad_tensor_2d(dy, RAD_BF16, 1, N) };
    std::vector<RadParam> p = { RAD_STR("type", W.name), RAD_INT("M", 1), RAD_INT("N", N), RAD_INT("K", K),
                                RAD_STR("dtype", "bf16") };
    std::vector<RadArgs> as((size_t)G);
    for (int g = 0; g < G; ++g) {
        as[(size_t)g].t = ts[(size_t)g].data(); as[(size_t)g].n_t = 3;
        as[(size_t)g].p = p.data(); as[(size_t)g].n_p = p.size();
    }
    std::vector<Probe> probes;   /* matrices 0 and G / 2, row 0 of the output (y is [G][N]) */
    for (int g : { 0, G / 2 }) probes.push_back({ g, g, 0 });
    std::vector<Run> runs;
    std::vector<Err> errs;
    std::vector<std::string> names;
    for (Lib* L : libs) {
        Run r;
        r.y.resize((size_t)G * N);
        for (int g = 0; g < G && r.rc == RAD_OK; ++g) {
            OK(rad_memset_async(dy, 0, (int64_t)N * 2, s));
            r.rc = L->gemm32->launch(&as[(size_t)g], s);
            if (r.rc == RAD_OK) OK(rad_memcpy_async(&r.y[(size_t)g * N], dy, (int64_t)N * 2, s));
            OK(rad_stream_sync(s));
        }
        if (r.rc == RAD_OK) {
            const int reps = 10;
            auto loop = [&]() -> int {
                for (int i = 0; i < reps; ++i)
                    for (int g = 0; g < G; ++g) {
                        const int rc = L->gemm32->launch(&as[(size_t)g], s);
                        if (rc != RAD_OK) return rc;
                    }
                return RAD_OK;
            };
            OK(loop());
            OK(rad_stream_sync(s));
            std::vector<double> ms(5);
            for (double& m : ms) {
                const auto t0 = std::chrono::steady_clock::now();
                OK(loop());
                OK(rad_stream_sync(s));
                m = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (reps * G);
            }
            std::sort(ms.begin(), ms.end());
            r.t = { ms[2], ms[0] };
            errs.push_back(check(W, x, r.y, N, probes));
        } else {
            errs.push_back({});
        }
        runs.push_back(std::move(r));
        names.push_back(L->path);
    }
    report(label, names, runs, errs, 2.0 * (double)N * K);
}

/* R rows on each of 32768 / R experts spread over ne. */
std::vector<int32_t> uniform_off(int ne, int R) {
    const int live = std::min(ne, 32768 / R), stride = ne / live;
    std::vector<int32_t> off(ne + 1, 0);
    int32_t at = 0;
    for (int e = 0; e < ne; ++e) {
        off[e] = at;
        if (e % stride == 0 && e / stride < live) at += R;
    }
    off[ne] = at;
    return off;
}

/* tokens x top_k rows over ne experts: each token's top_k distinct experts by Gumbel top-k over log
 * weights 1 / (e' + 8), e' a fixed shuffle of the experts (skewed, as a real router's loads are). */
std::vector<int32_t> skewed_off(int ne, int tokens, int top_k, uint64_t seed) {
    uint64_t s = seed;
    std::vector<int> perm(ne);
    for (int e = 0; e < ne; ++e) perm[e] = e;
    for (int e = ne - 1; e > 0; --e) std::swap(perm[e], perm[(int)(splitmix(s) % (uint64_t)(e + 1))]);
    std::vector<double> lw(ne);
    for (int e = 0; e < ne; ++e) lw[perm[e]] = -std::log((double)e + 8.0);
    std::vector<long long> cnt(ne, 0);
    std::vector<std::pair<double, int>> key(ne);
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < ne; ++e) {
            const double u = ((double)(splitmix(s) >> 11) + 0.5) * 0x1.0p-53;
            key[e] = { lw[e] - std::log(-std::log(u)), e };
        }
        std::partial_sort(key.begin(), key.begin() + top_k, key.end(), std::greater<>());
        for (int j = 0; j < top_k; ++j) ++cnt[key[j].second];
    }
    std::vector<int32_t> off(ne + 1, 0);
    for (int e = 0; e < ne; ++e) off[e + 1] = off[e] + (int32_t)cnt[e];
    return off;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <libr4d.so> [<baseline libr4d.so>] [case-name substring]\n", argv[0]);
        return 2;
    }
    std::string only;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.size() > 3 && a.compare(a.size() - 3, 3, ".so") == 0) paths.push_back(a);
        else only = a;
    }
    try {
        std::vector<std::unique_ptr<Lib>> own;
        std::vector<Lib*> libs;
        for (const auto& p : paths) {
            own.emplace_back(new Lib(p.c_str()));
            libs.push_back(own.back().get());
        }
        for (size_t i = 0; i < libs.size(); ++i) std::printf("lib%zu = %s\n", i, libs[i]->path.c_str());
        std::fflush(stdout);
        /* the libraries load (and have their rows) before the card is asked for */
        if (!rad_has_device()) {
            std::fprintf(stderr, "r4d_ggml_wm_ab: no device\n");
            return 77;
        }
        RadStreamGuard s;
        auto want = [&](const std::string& n) { return only.empty() || n.find(only) != std::string::npos; };
        char label[96];
        struct MoeTy { const char* name; uint32_t type; int N, K; };
        const MoeTy moes[] = { { "q5_1", 7, 2560, 640 }, { "q8_0", 8, 2560, 640 }, { "q4_K", 12, 1280, 2560 },
                               { "q5_1", 7, 1280, 2560 } };
        for (const MoeTy& m : moes) {
            /* the type's cases (label, routing), then its weights once if any is wanted */
            std::vector<std::pair<std::string, std::vector<int32_t>>> cases;
            for (int R : { 64, 256, 1024, 4096 }) {
                if (m.K == 2560 && m.type == 7 && R != 256) continue;   /* q5_1's even path: one point */
                std::snprintf(label, sizeof label, "moe %s K=%d N=%d R=%d", m.name, m.K, m.N, R);
                if (want(label)) cases.emplace_back(label, uniform_off(512, R));
            }
            if (m.K == 640 || m.type == 12) {
                std::snprintf(label, sizeof label, "moe8k %s K=%d N=%d", m.name, m.K, m.N);
                if (want(label)) cases.emplace_back(label, skewed_off(512, 8192, 10, 0x8c8cu));
            }
            if (cases.empty()) continue;
            const Weights W(m.name, m.type, 512, m.N, m.K, 0x77u + m.type * 131u + (uint64_t)m.K);
            for (const auto& c : cases) moe_case(c.first.c_str(), libs, W, c.second, s);
        }
        /* Qwen4-35B-A3B UD-Q4_K_XL's decode experts: gate|up [1024, 2048] q4_K (24 layers) or q5_K (16), down
         * [2048, 512] q6_K (24) or q5_K (16). Two of the layer's 256 experts' weights in each table. */
        struct DecTy { const char* name; uint32_t type; int N, K; bool tok; };
        const DecTy decs[] = { { "q4_K", 12, 1024, 2048, true }, { "q5_K", 13, 1024, 2048, true },
                               { "q6_K", 14, 2048, 512, false }, { "q5_K", 13, 2048, 512, false } };
        for (const DecTy& dt : decs) {
            std::snprintf(label, sizeof label, "dec %s K=%d N=%d", dt.name, dt.K, dt.N);
            if (!want(label)) continue;
            const Weights W(dt.name, dt.type, 256, dt.N, dt.K, 0x4e4u + dt.type * 17u + (uint64_t)dt.K);
            dec_case(label, libs, W, dt.tok, 8, s);
        }
        /* Qwen4-35B-A3B's Q8_0 trunk at decode (one token): the GDN layers' out_proj and the attention o_proj
         * [2048, 4096], and an in_proj-sized [8192, 2048]; 16 matrices a case (past the cache). */
        struct DdTy { int N, K; };
        for (const DdTy& dd : { DdTy{ 2048, 4096 }, DdTy{ 8192, 2048 }, DdTy{ 2048, 2048 } }) {
            std::snprintf(label, sizeof label, "ddec q8_0 K=%d N=%d", dd.K, dd.N);
            if (!want(label)) continue;
            const Weights W("q8_0", 8, 16, dd.N, dd.K, 0xdd1u + (uint64_t)dd.K * 7u + (uint64_t)dd.N);
            ddec_case(label, libs, W, s);
        }
        struct DenseTy { const char* name; uint32_t type; int M; };
        const DenseTy dens[] = { { "q8_0", 8, 1024 }, { "q8_0", 8, 4096 }, { "q8_0", 8, 8192 }, { "q5_1", 7, 4096 } };
        for (const DenseTy& dt : dens) {
            std::snprintf(label, sizeof label, "dense %s K=640 N=2560 M=%d", dt.name, dt.M);
            if (!want(label)) continue;
            const Weights W(dt.name, dt.type, 1, 2560, 640, 0x99u + dt.type);
            dense_case(label, libs, W, dt.M, s);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "r4d_ggml_wm_ab: %s\n", e.what());
        return 1;
    }
    return 0;
}
