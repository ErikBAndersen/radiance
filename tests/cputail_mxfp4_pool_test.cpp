/* cputail_mxfp4_pool_test.cpp -- the CPU tail's worker pool on a NemoChonk-shaped MXFP4 layer (host, no
 * card): the format's table entries, the post's limits for it, and ct_worker end to end against the
 * kernel's own whole-expert reference (runtime/cputail_mxfp4.h). The int8 and trellis forms' tests
 * are cputail_test and cputail_trellis_test; this runs the same pool with the third format. */
#include "rad_test.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "../core/rad_core.h"
#include "../core/runtime/cputail_state.h"
#include "../core/runtime/cputail_mxfp4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace rad;

namespace {

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
bool have_avx2() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }

struct Ex {
    std::vector<uint8_t> w1, s1, w2, s2;   /* gate_up [fc][E/2], [fc][E/32]; down [E][fc/2], [E][fc/32] */
    ctmx::Wt a, b;
    Ex(int64_t E, int64_t fc) {
        w1.resize((size_t)(fc * E / 2)); s1.resize((size_t)(fc * E / 32));
        w2.resize((size_t)(E * fc / 2)); s2.resize((size_t)(E * fc / 32));
        for (auto& v : w1) v = (uint8_t)rnd();
        for (auto& v : w2) v = (uint8_t)rnd();
        for (auto& v : s1) v = (uint8_t)(118 + rnd() % 6);
        for (auto& v : s2) v = (uint8_t)(118 + rnd() % 6);
        a = ctmx::Wt{ w1.data(), s1.data(), E / 2, E / 32, (int)fc, (int)E };
        b = ctmx::Wt{ w2.data(), s2.data(), fc / 2, fc / 32, (int)E, (int)fc };
    }
};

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
        /* what Ctx::ct_open allocates */
        x.a_q.assign((size_t)kCtMaxRows * kCtMaxEmbd * kCtActMulMax, 0);
        x.a_bias.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 8), 0);
        x.a_sc.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 32), 0.f);
        x.gbuf.assign((size_t)kCtMaxSlots * kCtWideFf, 0.f);
        x.q_q.assign((size_t)kCtMaxSlots * kCtWideFf * kCtActMulMax, 0);
        x.q_bias.assign((size_t)kCtMaxSlots * (kCtWideFf / 8), 0);
        x.q_sc.assign((size_t)kCtMaxSlots * (kCtWideFf / 32), 0.f);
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

TEST(the_mxfp4_format_is_found_and_has_the_limits_nemochonk_needs) {
    const CtFormat* f = ct_find_format(RAD_CPU_TAIL_FMT_MXFP4_RELU2);
    REQUIRE(f != nullptr);
    CHECK(!f->card_fallback);
    CHECK_EQ(f->a_group, 32);
    CHECK_EQ(f->gu_mult, 1);
    CHECK(ct_find_kernel(RAD_CPU_TAIL_FMT_MXFP4_RELU2, 3) != nullptr);
    CHECK(ct_find_kernel(RAD_CPU_TAIL_FMT_MXFP4_RELU2, 1) == ct_find_kernel(RAD_CPU_TAIL_FMT_MXFP4_RELU2, 3));
    CHECK(ct_find_kernel(RAD_CPU_TAIL_FMT_MXFP4_RELU2, kCtLvScalar) != nullptr);
    /* the other formats still resolve to their own */
    CHECK(ct_find_format(RAD_CPU_TAIL_FMT_INT8_GATED) != f);
    const rad_weight parts[4] = { 1, 2, 3, 4 };
    RadCpuTail d{};
    d.layer = 3; d.rows = 1; d.top_k = 10; d.n_reg = 512; d.a_group = 32;
    d.n_embd = 768; d.wq[0] = d.wq[1] = 4096; d.wmax = 4096;
    d.parts = parts;
    d.format = RAD_CPU_TAIL_FMT_MXFP4_RELU2;
    CHECK_EQ(ct_post_refusal(d, nullptr), 0);
    d.a_group = 128;
    CHECK_EQ(ct_post_refusal(d, nullptr), 7);      /* the format reads 32 only */
    d.a_group = 32;
    d.format = RAD_CPU_TAIL_FMT_INT8_GATED;
    CHECK_EQ(ct_post_refusal(d, nullptr), 7);      /* and the int8 form 128 or 256 only */
    d.a_group = 128;
    CHECK_EQ(ct_post_refusal(d, nullptr), 9);      /* 4096 is past the int8 form's kCtMaxFf */
}

/* A layer posted with class widths its experts are not stored at -- one MXFP4 cohort narrower than the
 * layer's width, which per-cohort expert widths make possible -- is not read at the posted width: the
 * format's bind compares each part's stored bytes with that width (ct_bind passes the class width),
 * and the expert stays on the card. A layer with no expert left is not posted
 * (a_layer_bound_with_no_servable_expert_is_not_posted in cputail_test). */
TEST(an_mxfp4_expert_stored_narrower_than_the_posted_width_stays_on_the_card) {
    const CtFormat* f = ct_find_format(RAD_CPU_TAIL_FMT_MXFP4_RELU2);
    REQUIRE(f != nullptr && f->bind_part != nullptr);
    const int64_t E = 768, wide = 4096, narrow = 3072;
    auto part = [&](int k, int64_t w) {
        WeightInfo wi;
        const bool codes = (k == 0 || k == 2);
        wi.decl.dtype = codes ? RAD_FP4E2M1 : RAD_E8M0;
        wi.stored_bytes = codes ? w * E / 2 : w * E / 32;   /* e2m1 nibbles; one E8M0 per 32 */
        return wi;
    };
    for (int k = 0; k < 4; ++k) {
        CtFmtParams fp;
        std::string why;
        CHECK_EQ(f->bind_part(part(k, wide), k, wide, E, &fp, &why), 0);
        CHECK_EQ(f->bind_part(part(k, narrow), k, narrow, E, &fp, &why), 0);
        CHECK_EQ(f->bind_part(part(k, narrow), k, wide, E, &fp, &why), 4);
        CHECK(why.find("bytes, the CPU reads") != std::string::npos);
    }
}

namespace {
/* One layer of `ex.size()` experts of `fc` columns, each routed from `rows` tokens, through a pool of
 * `nthr` workers. */
long run_layer(std::vector<std::unique_ptr<Ex>>& ex, int nthr, int rows, long* total, int64_t fc = 4096) {
    const int64_t E = 768;
    const int nex = (int)ex.size(), top_k = nex;
    long diff = 0, tot = 0;
    {
        Pool p(nthr);
        const int layer = 9;
        CtLayer& L = p.x.layers[(size_t)layer];
        L.format = RAD_CPU_TAIL_FMT_MXFP4_RELU2;
        L.wq[0] = L.wq[1] = fc; L.wmax = fc; L.bound = true; L.n_ok = nex; L.seen = true;
        CtBox* b = p.box.get();
        std::memset((void*)b, 0, sizeof(CtBox));
        int row = 0;
        b->n_jobs = nex;
        for (int j = 0; j < nex; ++j) {
            CtJob& o = b->jobs[j];
            o.gu = (uint64_t)(uintptr_t)ex[(size_t)j]->w1.data(); o.gus = (uint64_t)(uintptr_t)ex[(size_t)j]->s1.data();
            o.dn = (uint64_t)(uintptr_t)ex[(size_t)j]->w2.data(); o.dns = (uint64_t)(uintptr_t)ex[(size_t)j]->s2.data();
            o.cls = j; o.row0 = row; o.n = rows; o.pad = 0;
            for (int t = 0; t < rows; ++t) b->slot[row++] = t * top_k + j;
        }
        b->rows = rows; b->top_k = top_k; b->layer = layer; b->n_embd = (int32_t)E; b->a_group = 32; b->check = 0;
        std::vector<float> asc((size_t)rows * (E / 32));
        for (int t = 0; t < rows; ++t) {
            for (int64_t k = 0; k < E; ++k)
                b->aq[(size_t)t * E + k] = (int8_t)rad_f32_to_fp8e4m3((float)((int)(rnd() % 2001) - 1000) / 250.0f);
            for (int64_t g = 0; g < E / 32; ++g) asc[(size_t)(t * (E / 32) + g)] = std::ldexp(1.0f, -4 + (int)(rnd() % 3));
        }
        std::memcpy(b->as, asc.data(), asc.size() * sizeof(float));
        __atomic_store_n(&b->seq, 1u, __ATOMIC_RELEASE);
        if (!p.wait_done(1, 20000)) { *total = 1; return -1; }

        row = 0;
        for (int j = 0; j < nex; ++j)
            for (int t = 0; t < rows; ++t, ++row) {
                std::vector<int16_t> alo((size_t)E), ahi((size_t)E);
                ctmx::prep_planes((const uint8_t*)b->aq + (size_t)t * E, (int)E, alo.data(), ahi.data());
                const ctmx::Planes a{ alo.data(), ahi.data(), asc.data() + (size_t)t * (E / 32) };
                std::vector<float> h((size_t)fc), sc((size_t)(fc / 32));
                std::vector<uint8_t> q((size_t)fc);
                std::vector<int16_t> lo((size_t)fc), hi((size_t)fc);
                std::vector<uint16_t> want((size_t)E);
                ctmx::expert_row(ctmx::kAvx2, ex[(size_t)j]->a, ex[(size_t)j]->b, a, ctmx::Relu2{}, h.data(), q.data(),
                                 sc.data(), lo.data(), hi.data(), want.data());
                for (int64_t n = 0; n < E; ++n, ++tot) diff += want[(size_t)n] != p.plane[(size_t)(row * E + n)];
            }
    }
    *total = tot;
    return diff;
}
}  // namespace

/* The epilogue by columns (CtFormat::epi_part, epi_chunk of them an item) leaves what the whole row's
 * steps leave, the second projection's prepared row and its scales, at every kernel level: full width,
 * widths that are not whole items, and values that are negative, past the clamp or NaN. */
TEST(the_mxfp4_epilogue_by_columns_writes_the_whole_rows_bytes) {
    const CtFormat* f = ct_find_format(RAD_CPU_TAIL_FMT_MXFP4_RELU2);
    REQUIRE(f != nullptr && f->epi_part != nullptr && f->epi_chunk > 0);
    CHECK_EQ(f->epi_chunk % 128, 0);
    const int ffw = kCtWideFf, rows = 2;
    std::vector<int> levels{ kCtLvScalar };
    if (have_avx2()) levels.push_back(3);
    for (int lv : levels) {
        CtState x;
        x.kern = ct_find_kernel(RAD_CPU_TAIL_FMT_MXFP4_RELU2, lv);
        REQUIRE(x.kern != nullptr);
        CHECK_EQ(x.kern->level, lv);
        x.g_str = ffw; x.q_str = ffw * 4; x.q_sc_str = ffw / 32;
        x.gbuf.assign((size_t)rows * ffw, 0.f);
        for (float& v : x.gbuf) v = (float)((int)(rnd() % 4001) - 2000) / 64.0f;   /* -31.25 .. 31.25 */
        x.gbuf[(size_t)ffw + 77] = __builtin_nanf("");
        for (int64_t fc : { (int64_t)4096, (int64_t)3968, (int64_t)384, (int64_t)128 }) {
            x.q_q.assign((size_t)rows * ffw * 4, 0x55);
            x.q_sc.assign((size_t)rows * (ffw / 32), -1.f);
            for (int ti = 0; ti < rows; ++ti) {
                for (int64_t c0 = 0; c0 < fc; c0 += f->epi_chunk)
                    f->epi_part(x, ti, fc, c0, std::min<int64_t>(c0 + f->epi_chunk, fc));
                std::vector<uint8_t> q((size_t)fc);
                std::vector<float> sc((size_t)(fc / 32));
                std::vector<int8_t> row((size_t)fc * 4);
                ctmx::relu2_quant_row(x.gbuf.data() + (size_t)ti * ffw, (int)fc, ctmx::Relu2{}, q.data(), sc.data());
                x.kern->prep((const int8_t*)q.data(), (int)fc, row.data(), nullptr);
                CHECK_EQ(std::memcmp(x.q_q.data() + (size_t)ti * x.q_str, row.data(), row.size()), 0);
                CHECK_EQ(std::memcmp(x.q_sc.data() + (size_t)ti * x.q_sc_str, sc.data(), sc.size() * sizeof(float)), 0);
            }
        }
    }
}

TEST(the_pool_serves_an_mxfp4_layer_as_the_kernels_whole_expert_reference) {
    if (!have_avx2()) SKIP("the host has no AVX2 + FMA");
    std::vector<std::unique_ptr<Ex>> ex;
    for (int i = 0; i < 2; ++i) ex.emplace_back(new Ex(768, 4096));
    for (int nthr : { 1, 4, 7 }) {
        long tot = 0;
        const long diff = run_layer(ex, nthr, 3, &tot);
        std::printf("mxfp4 pool, %d threads: %ld of %ld bf16 outputs differ from the whole-expert reference\n", nthr, diff, tot);
        CHECK_EQ(diff, 0);
    }
    /* A pruned layer's width (moe.expert_hidden_dim_per_layer), not whole epilogue items. */
    std::vector<std::unique_ptr<Ex>> pr;
    for (int i = 0; i < 2; ++i) pr.emplace_back(new Ex(768, 2176));
    long tot = 0;
    CHECK_EQ(run_layer(pr, 4, 2, &tot, 2176), 0);
    CHECK_EQ(tot, 2 * 2 * 768);
}

/* The same on NemoChonk's own expert bytes: RAD_MXFP4_REAL_MODEL = the .rad, RAD_MXFP4_REAL_PLANES = the
 * `rad-info --planes` listing of it. */
TEST(the_pool_serves_real_nemochonk_experts_when_asked_for) {
    const char* model = std::getenv("RAD_MXFP4_REAL_MODEL");
    const char* planes = std::getenv("RAD_MXFP4_REAL_PLANES");
    if (!model || !planes) SKIP("set RAD_MXFP4_REAL_MODEL and RAD_MXFP4_REAL_PLANES");
    if (!have_avx2()) SKIP("the host has no AVX2 + FMA");
    const int64_t kW1 = 1572864, kExp = 3342336;
    std::map<std::string, long long> m;
    if (FILE* f = std::fopen(planes, "r")) {
        long long off, n; char name[256];
        while (std::fscanf(f, "%lld %lld %255s", &off, &n, name) == 3) {
            std::string nm(name);
            const size_t p = nm.find(".ffn_gate_up_exps.");
            if (p == std::string::npos || n != kW1) continue;
            const size_t q = nm.find(".weight", p);
            m[nm.substr(0, p) + "." + nm.substr(p + 18, q - p - 18)] = off;
        }
        std::fclose(f);
    }
    REQUIRE(!m.empty());
    const int fd = ::open(model, O_RDONLY);
    REQUIRE(fd >= 0);
    std::vector<std::string> keys;
    for (auto& kv : m) keys.push_back(kv.first);
    long all = 0, bad = 0;
    for (int layer = 0; layer < 6; ++layer) {
        std::vector<std::unique_ptr<Ex>> ex;
        for (int i = 0; i < 3; ++i) {
            std::unique_ptr<Ex> e(new Ex(768, 4096));
            std::vector<uint8_t> raw((size_t)kExp);
            REQUIRE(::pread(fd, raw.data(), (size_t)kExp, m[keys[rnd() % keys.size()]]) == (ssize_t)kExp);
            std::memcpy(e->w1.data(), raw.data(), e->w1.size());
            std::memcpy(e->s1.data(), raw.data() + kW1, e->s1.size());
            const size_t o2 = (size_t)kW1 + e->s1.size();
            std::memcpy(e->w2.data(), raw.data() + o2, e->w2.size());
            std::memcpy(e->s2.data(), raw.data() + o2 + e->w2.size(), e->s2.size());
            ex.push_back(std::move(e));
        }
        long tot = 0;
        bad += run_layer(ex, 7, 1 + layer % 3, &tot);
        all += tot;
    }
    ::close(fd);
    std::printf("real NemoChonk experts through the pool: %ld of %ld bf16 outputs differ from the whole-expert reference\n", bad, all);
    CHECK_EQ(bad, 0);
}

/* An E4M3 NaN code in one token's activation is counted, and that token's outputs are NaN (as the card's matrix unit makes
 * them); the other tokens' outputs are untouched. */
TEST(a_nan_activation_code_is_counted_and_carried_into_the_outputs) {
    if (!have_avx2()) SKIP("the host has no AVX2 + FMA");
    const int64_t E = 768, fc = 4096;
    const int rows = 2;
    std::unique_ptr<Ex> ex(new Ex(E, fc));
    Pool p(3);
    const int layer = 4;
    CtLayer& L = p.x.layers[(size_t)layer];
    L.format = RAD_CPU_TAIL_FMT_MXFP4_RELU2;
    L.wq[0] = L.wq[1] = fc; L.wmax = fc; L.bound = true; L.n_ok = 1; L.seen = true;
    CtBox* b = p.box.get();
    std::memset((void*)b, 0, sizeof(CtBox));
    b->n_jobs = 1;
    CtJob& o = b->jobs[0];
    o.gu = (uint64_t)(uintptr_t)ex->w1.data(); o.gus = (uint64_t)(uintptr_t)ex->s1.data();
    o.dn = (uint64_t)(uintptr_t)ex->w2.data(); o.dns = (uint64_t)(uintptr_t)ex->s2.data();
    o.cls = 0; o.row0 = 0; o.n = rows;
    for (int t = 0; t < rows; ++t) b->slot[t] = t * 1;
    b->rows = rows; b->top_k = 1; b->layer = layer; b->n_embd = (int32_t)E; b->a_group = 32;
    for (int t = 0; t < rows; ++t) {
        for (int64_t k = 0; k < E; ++k)
            b->aq[(size_t)t * E + k] = (int8_t)rad_f32_to_fp8e4m3((float)((int)(rnd() % 2001) - 1000) / 250.0f);
        for (int64_t g = 0; g < E / 32; ++g) b->as[(size_t)(t * (E / 32) + g)] = 0.0625f;
    }
    b->aq[(size_t)1 * E + 100] = (int8_t)0x7f;      /* token 1, group 3 */
    __atomic_store_n(&b->seq, 1u, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(1, 20000));
    CHECK_EQ(p.x.nan_codes, (uint64_t)1);
    int nan0 = 0, nan1 = 0;
    for (int64_t n = 0; n < E; ++n) {
        nan0 += std::isnan(rad_bf16_to_f32(p.plane[(size_t)(0 * E + n)]));
        nan1 += std::isnan(rad_bf16_to_f32(p.plane[(size_t)(1 * E + n)]));
    }
    CHECK_EQ(nan0, 0);
    CHECK_EQ(nan1, (int)E);
}
