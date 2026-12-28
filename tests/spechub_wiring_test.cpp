/* spechub_wiring_test.cpp -- what the loader and the reference gate see of the spechub plugin.
 *
 * The device rows must be production rows and the host rows reference rows; were the whole
 * library marked reference, the reference gate would refuse the coupled ops at bringup. The check
 * loads the real DSO as the loader does (dlopen and the exported symbols) and asserts the domain
 * and the reference answer per row. A host build has only the reference rows and must stay
 * classified as such.
 */
#include "rad_test.h"

#include "rad_abi.h"
#include "plugin_loader.h"
#include "../plugin/spechub/rad_mtp_traversal.h"

#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

struct Plugin {
    KernelPlugin plug;
    const RadPluginInfo* (*info)() = nullptr;
    int (*reference)() = nullptr;
    int (*kern_ref)(int) = nullptr;

    bool open(const char* path) {
        if (!plug.open(path, false)) return false;
        info      = plug.sym<const RadPluginInfo* (*)()>("rad_plugin_info");
        reference = plug.sym<int (*)()>("rad_plugin_reference");
        kern_ref  = plug.sym<int (*)(int)>("rad_kernel_reference");
        return info && reference;
    }
    int count() const { return plug.count(); }
    const RadKernelInfo* at(int i) const { return plug.at(i); }
};

/* The rule rad_reference_ops applies, over the rows as the loader would classify them: an op is on
 * the reference when no row for it is a non-reference row. */
std::vector<std::string> reference_only_ops(const Plugin& p, const std::vector<int>& is_ref) {
    std::map<std::string, bool> has_real;
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* k = p.at(i);
        if (!k) continue;
        bool& real = has_real[k->op];
        real = real || !is_ref[(size_t)i];
    }
    std::vector<std::string> out;
    for (const auto& kv : has_real)
        if (!kv.second) out.push_back(kv.first);
    return out;
}

}  /* namespace */

TEST(spechub_wiring_the_device_rows_are_production_and_the_oracle_rows_are_reference) {
    Plugin p;
    REQUIRE(p.open(RAD_SPECHUB_LIB));

    CHECK_EQ(p.info()->kind, (int)RAD_PLUGIN_KERNEL);
    CHECK_EQ(std::string(p.info()->name), std::string("spechub"));

    /* The per-row answer must exist: without it the loader falls back to the library answer, which
     * is what mis-classified the device rows. */
    REQUIRE(p.kern_ref != nullptr);
    /* And the library as a whole is NOT a reference library -- otherwise the loader sorts it below
     * the kernel libraries it serves beside and every row inherits the flag. */
    CHECK_EQ(p.reference(), 0);

    std::vector<int> is_ref;
    int dev = 0, host = 0;
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* k = p.at(i);
        REQUIRE(k != nullptr);
        const int r = p.kern_ref(i);
        is_ref.push_back(r);
        if (k->domain == RAD_DOMAIN_DEVICE) {
            ++dev;
            /* A device row is a kernel, never a reference: this is the line that decides whether a
             * coupled run may start at all. */
            CHECK_EQ(r, 0);
            CHECK(std::string(k->name).rfind("ref_", 0) != 0);
        } else {
            ++host;
            CHECK_EQ(k->domain, (int)RAD_DOMAIN_HOST);
            /* The host oracle beside it keeps its reference status. */
            CHECK_EQ(r, 1);
            CHECK(std::string(k->name).rfind("ref_", 0) == 0);
        }
    }
    CHECK_EQ(dev + host, p.count());
#ifdef RAD_SPECHUB_WITH_DEVICE
    CHECK_EQ(dev, 4);
    CHECK_EQ(host, 4);
#else
    CHECK_EQ(dev, 0);
    CHECK_EQ(host, 4);
#endif

    /* Every op must have at least one production row on a device build. This is the property the
     * gate reads: with it, the coupling is servable without --debug-accept-reference-kernels. */
    const std::vector<std::string> refonly = reference_only_ops(p, is_ref);
#ifdef RAD_SPECHUB_WITH_DEVICE
    CHECK_EQ(refonly.size(), (size_t)0);
#else
    /* No card: every op is oracle-only, and the gate must still see them as such. */
    CHECK_EQ(refonly.size(), (size_t)4);
#endif
}

TEST(spechub_rows_declare_constraints_and_arg_readers_guard_aliasing_and_alignment) {
    Plugin p;
    REQUIRE(p.open(RAD_SPECHUB_LIB));

    const RadKernelInfo* trav_ref = nullptr;
    const RadKernelInfo* df_ref = nullptr;
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* k = p.at(i);
        REQUIRE(k != nullptr);
        CHECK(k->constraints != nullptr && k->n_constraints > 0);
        if (k->shape) CHECK(std::string(k->shape).find("max_rounds<=8") == std::string::npos);
        if (k->domain == RAD_DOMAIN_HOST && std::strcmp(k->op, "mtp_trav_verify") == 0) trav_ref = k;
        if (k->domain == RAD_DOMAIN_HOST && std::strcmp(k->op, "dflash_couple_propose") == 0) df_ref = k;
    }
    REQUIRE(trav_ref != nullptr && trav_ref->launch != nullptr);
    REQUIRE(df_ref != nullptr && df_ref->launch != nullptr);

    /* 1. mtp_trav_verify rejects topo aliasing token. */
    {
        constexpr int64_t M = 2, nc = 4, vocab = 16;
        alignas(16) int32_t  idx[M * nc] = { 0, 1, 2, 3, 0, 1, 2, 3 };
        alignas(16) float    val[M * nc] = {};
        alignas(16) uint32_t params[M * 24] = {};
        alignas(16) uint32_t state[M * RAD_MTP_COUPLE_STATE_WORDS] = {};
        alignas(16) int32_t  tok_and_topo[M * 2] = { -1, 0, 0, 1 };
        RadTensor ts[6] = {};
        ts[0] = { idx, RAD_I32, 2, { M, nc }, { nc, 1 } };
        ts[1] = { val, RAD_F32, 2, { M, nc }, { nc, 1 } };
        ts[2] = { params, RAD_U32, 2, { M, 24 }, { 24, 1 } };
        ts[3] = { state, RAD_U32, 2, { M, RAD_MTP_COUPLE_STATE_WORDS }, { RAD_MTP_COUPLE_STATE_WORDS, 1 } };
        ts[4] = { tok_and_topo, RAD_I32, 1, { M }, { 1 } };
        ts[5] = { tok_and_topo, RAD_I32, 2, { M, 2 }, { 2, 1 } };
        const RadParam ps[] = { RAD_INT("M", M), RAD_INT("n_cand", nc), RAD_INT("n_vocab", vocab) };
        RadArgs a{};
        a.t = ts; a.n_t = 6; a.p = ps; a.n_p = 3;
        CHECK_EQ(trav_ref->launch(&a, nullptr), (int)RAD_E_INVAL);
    }

    /* 2. dflash_couple_propose rejects anchor_stride > INT32_MAX, misaligned succ at R = 256,
     * and aliased writable tokens / state operands. */
    {
        constexpr int64_t M = 1, steps = 2, K = 4, R = 256, vocab = 8;
        std::vector<int32_t>  cand((size_t)(M * steps * K), 0);
        std::vector<float>    unary((size_t)(M * steps * K), 0.0f);
        std::vector<int32_t>  anchor(4, 0);
        std::vector<uint16_t> pred((size_t)(vocab * R), 0);
        std::vector<uint16_t> succ_storage((size_t)(vocab * R + 16), 0);
        std::vector<int32_t>  card(M, 0);
        alignas(16) uint32_t  draw[RAD_MTP_COUPLE_DRAW_WORDS] = {};
        std::vector<int32_t>  tokens((size_t)(M * steps), 0);
        alignas(16) uint32_t  state[steps * M * RAD_MTP_COUPLE_STATE_WORDS] = {};

        auto make_tensors = [&](uint16_t* succ_ptr, void* tok_ptr) {
            std::vector<RadTensor> ts(10);
            ts[0] = { cand.data(), RAD_I32, 2, { M * steps, K }, { K, 1 } };
            ts[1] = { unary.data(), RAD_F32, 2, { M * steps, K }, { K, 1 } };
            ts[2] = {}; /* optional hp absent */
            ts[3] = { anchor.data(), RAD_I32, 1, { 4 }, { 1 } };
            ts[4] = { pred.data(), RAD_BF16, 2, { vocab, R }, { R, 1 } };
            ts[5] = { succ_ptr, RAD_BF16, 2, { vocab, R }, { R, 1 } };
            ts[6] = { card.data(), RAD_I32, 1, { M }, { 1 } };
            ts[7] = { draw, RAD_U32, 2, { M, RAD_MTP_COUPLE_DRAW_WORDS }, { RAD_MTP_COUPLE_DRAW_WORDS, 1 } };
            ts[8] = { tok_ptr, RAD_I32, 2, { M, steps }, { steps, 1 } };
            ts[9] = { state, RAD_U32, 3, { steps, M, RAD_MTP_COUPLE_STATE_WORDS },
                      { M * RAD_MTP_COUPLE_STATE_WORDS, RAD_MTP_COUPLE_STATE_WORDS, 1 } };
            return ts;
        };

        /* anchor_stride > INT32_MAX */
        {
            auto ts = make_tensors(succ_storage.data(), tokens.data());
            const RadParam ps[] = { RAD_INT("M", M), RAD_INT("steps", steps), RAD_INT("top_k", K),
                                    RAD_INT("rank", R), RAD_INT("n_vocab", vocab),
                                    RAD_INT("anchor_stride", (int64_t)INT32_MAX + 1),
                                    RAD_INT("max_rounds", steps) };
            RadArgs a{}; a.t = ts.data(); a.n_t = 10; a.p = ps; a.n_p = 7;
            CHECK_EQ(df_ref->launch(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        }
        /* Misaligned succ (offset by 1 uint16_t = 2 bytes) at R == 256 */
        {
            uint16_t* aligned = succ_storage.data();
            while (((uintptr_t)aligned & 15) != 0) ++aligned;
            auto ts = make_tensors(aligned + 1, tokens.data());
            const RadParam ps[] = { RAD_INT("M", M), RAD_INT("steps", steps), RAD_INT("top_k", K),
                                    RAD_INT("rank", R), RAD_INT("n_vocab", vocab),
                                    RAD_INT("anchor_stride", 1), RAD_INT("max_rounds", steps) };
            RadArgs a{}; a.t = ts.data(); a.n_t = 10; a.p = ps; a.n_p = 7;
            CHECK_EQ(df_ref->launch(&a, nullptr), (int)RAD_E_INVAL);
        }
        /* Writable tokens aliasing state */
        {
            uint16_t* aligned = succ_storage.data();
            while (((uintptr_t)aligned & 15) != 0) ++aligned;
            auto ts = make_tensors(aligned, state);
            const RadParam ps[] = { RAD_INT("M", M), RAD_INT("steps", steps), RAD_INT("top_k", K),
                                    RAD_INT("rank", R), RAD_INT("n_vocab", vocab),
                                    RAD_INT("anchor_stride", 1), RAD_INT("max_rounds", steps) };
            RadArgs a{}; a.t = ts.data(); a.n_t = 10; a.p = ps; a.n_p = 7;
            CHECK_EQ(df_ref->launch(&a, nullptr), (int)RAD_E_INVAL);
        }
    }

    /* 3. rad_mtp_trav_walk_tree guards zero rad_mtp_trav_try_norm on a RheoSampling node
     * without producing Inf/NaN. */
    {
        RadTravTree tr{};
        tr.n = 2;
        tr.ok[0] = 1; tr.nk[0] = 1; tr.nt[0] = 1; tr.tail[0] = 0; tr.ci[0] = 0;
        for (int k = 0; k < 8; ++k) { tr.child[0][k] = -1; tr.ids[0][k] = -1; }
        tr.child[0][0] = 1; tr.ids[0][0] = 5;
        tr.qr[0][0] = 1.0; /* tail qr[0][1..7] == 0 -> rad_mtp_trav_try_norm == 0.0 */
        tr.m[0][0] = 0.4; tr.moff[0] = 0.6;
        tr.ok[1] = 1; tr.nk[1] = 0; tr.nt[1] = -1;
        for (int k = 0; k < 8; ++k) { tr.child[1][k] = -1; tr.ids[1][k] = -1; }
        tr.moff[1] = 1.0;
        int path[RAD_MTP_TRAV_MAX_DEPTH + 1] = {};
        int n_path = 0;
        RadMtpTravOpt opt{};
        opt.accept_at = 2; /* reject leaf 1, update root 0 with norm == 0, accept root 0 */
        CHECK(rad_mtp_trav_walk_tree(tr, 42, 0, path, &n_path, opt));
        CHECK_EQ(n_path, 1);
        CHECK_EQ(path[0], 0);
        CHECK(std::isfinite(tr.p[0]));
        CHECK(std::isfinite(tr.moff[0]));
        for (int k = 0; k < 8; ++k) CHECK(std::isfinite(tr.m[0][k]));
    }
}

RAD_TEST_MAIN()
