/* nemotronh_test.cpp -- Nemotron-3.5-Bolt's plugin (nemotronh) with its LiLiCorr drafter, declared
 * and stepped against the recording builder of arch_fakes.h.
 *
 * The metadata is a nine-block cut of the released config, as rad-info --meta prints a container
 * converted from it (the vision tower's keys left out): every block kind, one attention block, and
 * the drafter with 32 query heads over 2 KV heads of 128. The plain `nemotron_h` MoE
 * (Nemotron-Labs-Cascade-3-30B-A3B) is a seven-block cut of its own config, at the end. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"

#include <iterator>

/* ==================================================================== the plugin under test */
#include "../arch/nemotronh/nemotronh.cpp"

namespace {

const char* const k_nemo[][2] = {
    { "tie_word_embeddings", "0" },
    { "attention_bias", "0" },
    { "block_configs.1.moe_intermediate_size", "2048" },
    { "block_configs.1.n_routed_experts", "240" },
    { "block_configs.1.num_experts_per_tok", "9" },
    { "block_configs.3.moe_intermediate_size", "1536" },
    { "block_configs.3.n_routed_experts", "240" },
    { "block_configs.3.num_experts_per_tok", "9" },
    { "block_configs.5.moe_intermediate_size", "2048" },
    { "block_configs.5.n_routed_experts", "240" },
    { "block_configs.5.num_experts_per_tok", "9" },
    { "block_configs.8.moe_intermediate_size", "2304" },
    { "block_configs.8.n_routed_experts", "304" },
    { "block_configs.8.num_experts_per_tok", "9" },
    { "conv_kernel", "4" },
    { "hidden_act", "relu2" },
    { "layers_block_type", "mamba moe mamba moe mamba moe mamba attention moe" },
    { "mamba_head_dim", "64" },
    { "mamba_hidden_act", "silu" },
    { "mamba_num_heads", "128" },
    { "mamba_proj_bias", "0" },
    { "mlp_bias", "0" },
    { "mlp_hidden_act", "relu2" },
    { "moe_latent_size", "1024" },
    { "moe_shared_expert_intermediate_size", "5376" },
    { "n_group", "1" },
    { "n_groups", "8" },
    { "n_shared_experts", "1" },
    { "norm_topk_prob", "1" },
    { "num_nextn_predict_layers", "0" },
    { "residual_in_fp32", "0" },
    { "routed_scaling_factor", "5" },
    { "scoring_func", "sigmoid" },
    { "ssm_state_size", "128" },
    { "topk_group", "1" },
    { "use_bias", "0" },
    { "use_conv_bias", "1" },
    { "draft.architectures", "LiLiCorrDraftModel" },
    { "draft.attention_sink_bias", "1" },
    { "draft.block_size", "8" },
    { "draft.dflash_config.attention_sink_bias", "1" },
    { "draft.dflash_config.causal", "0" },
    { "draft.dflash_config.conv_group_size", "16" },
    { "draft.dflash_config.conv_kernel_size", "2" },
    { "draft.dflash_config.lilicorr_candidate_topk", "8" },
    { "draft.dflash_config.lilicorr_enabled", "1" },
    { "draft.dflash_config.lilicorr_factor_dim", "1024" },
    { "draft.dflash_config.lilicorr_hidden_size", "1024" },
    { "draft.dflash_config.lilicorr_logit_scale", "8" },
    { "draft.dflash_config.lilicorr_mlp_ratio", "2" },
    { "draft.dflash_config.lilicorr_num_heads", "8" },
    { "draft.dflash_config.lilicorr_num_layers", "2" },
    { "draft.dflash_config.lilicorr_vector_eps", "0.0001" },
    { "draft.dflash_config.mask_token_id", "990" },
    { "draft.dflash_config.projector_type", "lilicorr" },
    { "draft.dflash_config.swa_window_size", "1024" },
    { "draft.dflash_config.target_layer_ids", "[1,2,3,5,6,8]" },
    { "draft.dflash_config.use_swa", "1" },
    { "draft.head_dim", "128" },
    { "draft.hidden_size", "4096" },
    { "draft.intermediate_size", "12288" },
    { "draft.layer_types", "sliding_attention sliding_attention sliding_attention "
                           "sliding_attention sliding_attention" },
    { "draft.num_attention_heads", "32" },
    { "draft.num_hidden_layers", "5" },
    { "draft.num_key_value_heads", "2" },
    { "draft.rms_norm_eps", "9.9999999999999995e-07" },
    { "draft.rope_theta", "10000" },
    { "draft.sliding_window", "1024" },
    { "draft.use_sliding_window", "1" },
    { "draft.vocab_size", "131072" },
};

struct Nemo {
    std::vector<const char*> keys, vals;
    Nemo() {
        for (const auto& kv : k_nemo) {
            keys.push_back(kv[0]);
            vals.push_back(kv[1]);
        }
    }
    RadModelMeta meta() const {
        RadModelMeta m{};
        m.arch_id     = "nemotronh";
        m.name        = "test-nemotron-3.5-bolt-c9";
        m.quant       = "";
        m.n_layers    = 9;
        m.n_embd      = 4096;
        m.n_head      = 32;
        m.n_head_kv   = 2;
        m.head_dim    = 128;
        m.n_ff        = 2688;
        m.n_vocab     = 131072;
        m.n_ctx_train = 262144;
        m.rms_eps     = 1e-5f;
        m.rope_theta  = 10000.0f;
        m.rope_scale  = 1.0f;
        m.n_kv        = (int)keys.size();
        m.kv_key      = keys.data();
        m.kv_val      = vals.data();
        return m;
    }
};

/* The weights as the 2.0 recipe stores them: the drafter's linears rotated int8 with a bf16 scale
 * per (row, 128 of K), as the DFlash2 recipes do; every trunk linear int8 at 128, unrotated; the
 * routed experts w4nl64; dt's rows of in_proj bf16 (32 a rank at four ranks, no whole scale block).
 * The drafter's keys come first: the fake answers the first key a name contains. */
void nemo_encs(RadBuilder& b) {
    RadEncoding r8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(r8.transform, "fwht128");
    RadEncoding nl = rad_enc_affine(RAD_U4, RAD_F8E4M3, 1, 64);
    rad_enc_add_plane(&nl, "scale.1", RAD_F32, 0, 0);
    rad_enc_add_table(&nl, "table", RAD_F32, 1, 16);
    rad_enc_copy_str(nl.transform, "fwht128");
    b.encs = { { "dflash.fc.", r8 }, { "dflash.blk.", r8 }, { "ssm_dt", rad_enc_plain(RAD_BF16) },
               { "_exps", nl }, { "blk.", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) } };
}

/* The IQ8R recipe's forms: every trunk linear IQ8R (int8 codes with a u8 scale per (row, 256 of K)
 * under a bf16 one a row, each 128 of K rotated), the routed experts and the drafter's linears
 * rotated int8 at 128, dt's rows bf16. */
void iq8r_encs(RadBuilder& b) {
    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    RadEncoding r8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(r8.transform, "fwht128");
    b.encs = { { "dflash.fc.", r8 }, { "dflash.blk.", r8 }, { "ssm_dt", rad_enc_plain(RAD_BF16) },
               { "_exps", r8 }, { "blk.", iq8r } };
}

/* NVIDIA's 2-bit release as its recipe stores it: the routed and the shared experts IQ2_XXS, the
 * latent projections, the attention's and the head Q8_0, all llama.cpp's blocks as the release
 * holds them; the Mamba projections IQ8R (the release's NVFP4 is not served), dt's rows bf16; the
 * drafter's linears rotated int8. `odd`, when set, answers first: a key for one weight stored
 * otherwise. */
void two_bit_encs(RadBuilder& b, const char* odd = nullptr, const RadEncoding* odd_enc = nullptr) {
    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    RadEncoding r8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(r8.transform, "fwht128");
    const RadEncoding iq2 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_IQ2_XXS);
    const RadEncoding q8 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);
    b.encs = { { "dflash.fc.", r8 }, { "dflash.blk.", r8 }, { "ssm_dt", rad_enc_plain(RAD_BF16) },
               { "_exps", iq2 }, { "shexp", iq2 }, { "ffn_latent", q8 }, { "attn_", q8 },
               { "output.weight", q8 }, { "blk.", iq8r } };
    if (odd) b.encs.insert(b.encs.begin(), { odd, *odd_enc });
}

int buf_named(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.bufs.size(); ++i)
        if (b.bufs[i].name == name) return (int)(i + 1);
    return 0;
}
bool noted(const RadBuilder& b, const char* text) {
    for (const auto& n : b.notes)
        if (n.find(text) != std::string::npos) return true;
    return false;
}
rad_kvgroup kv_named(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.kv_groups.size(); ++i)
        if (b.kv_groups[i].name == name) return (rad_kvgroup)(i + 1);
    return 0;
}

RadBuildCtx nemo_ctx(int rank, int world) {
    RadBuildCtx c = build_ctx(rank, world);
    c.max_spec = 7;   /* LiLiCorr's trained block of 8 */
    return c;
}

}  // namespace

/* drafter_geom keeps refusing fewer KV heads than ranks unless the drafter block reads k and v at
 * kv_off; with `kv_repl_ok` it replicates them as geom_from does the target's: one head a rank,
 * ranks {0, 1} on head 0 and {2, 3} on head 1. The target's own kv_off is not inherited. */
TEST(drafter_geom_replicates_kv_heads_only_when_the_block_asks) {
    using namespace rad::arch;
    Nemo f;
    const RadModelMeta meta = f.meta();
    for (int world : { 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            const RadBuildCtx ctx = nemo_ctx(rank, world);
            Geom t{};
            REQUIRE_EQ(geom_from(t, &meta, &ctx, "bf16", RAD_BF16), RAD_OK);
            Geom dg{};
            if (world == 4) {
                CHECK_EQ(t.kv_off, (int64_t)(rank / 2) * 128);   /* the target replicates too */
                CHECK_EQ(drafter_geom(dg, t, &meta, "LiLiCorr"), (int)RAD_E_INVAL);
            }
            REQUIRE_EQ(drafter_geom(dg, t, &meta, "LiLiCorr", true), RAD_OK);
            CHECK_EQ(dg.n_head, 32 / world);
            CHECK_EQ(dg.n_head_kv, 1);
            CHECK_EQ(dg.n_head_kv_all, 2);
            CHECK_EQ(dg.gqa(), 32 / world);
            CHECK_EQ(dg.kv_off, world == 4 ? (int64_t)(rank / 2) * 128 : (int64_t)0);
        }
}

/* The drafter at two and four ranks. Each rank keeps one KV head in `kv_draft`; at four its k and v
 * are the rows of its replicated head, [kv_off, kv_off + 128) of the 256-row projection (codes, and
 * the scale plane in 128-row blocks), and q stays an even share. The sinked attention then runs 8
 * query heads over that head (gqa 8, a libr4d row of its own) where two ranks run 16 (gqa 16). At
 * two ranks nothing is spanned: the even shard is the head. */
TEST(lilicorr_replicates_its_two_kv_heads_at_four_ranks) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    for (int world : { 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            nemo_encs(b);
            const RadBuildCtx ctx = nemo_ctx(rank, world);
            REQUIRE_EQ(nemotronh::declare(&b, &meta, &ctx), RAD_OK);
            CHECK(nemotronh::models[rank]->have_df);
            const rad_kvgroup kvd = kv_named(b, "kv_draft");
            REQUIRE(kvd != 0);
            CHECK_EQ(b.kv_groups[kvd - 1].d.n_head_kv, 1);
            CHECK_EQ(b.kv_groups[kvd - 1].d.head_dim, 128);
            CHECK_EQ(b.bufs[buf_named(b, "df_q") - 1].d.shape[1], (int64_t)(32 / world) * 128);
            CHECK_EQ(b.bufs[buf_named(b, "df_k") - 1].d.shape[1], (int64_t)128);
            CHECK_EQ(b.bufs[buf_named(b, "df_cv") - 1].d.shape[1], (int64_t)128);
            int sinks = 0;
            for (const auto& o : b.ops)
                if (o.op == "attn_paged_sink") {
                    CHECK_EQ(pint(&o, "gqa"), 32 / world);
                    CHECK_EQ(pint(&o, "n_head"), 32 / world);
                    CHECK_EQ(pint(&o, "head_dim"), 128);
                    ++sinks;
                }
            CHECK_EQ(sinks, 5);
            const int64_t kv0 = (rank / 2) * 128;
            for (int l = 0; l < 5; ++l) {
                for (const char* kv : { "attn_k", "attn_v" }) {
                    const std::string base = "dflash.blk." + std::to_string(l) + "." + kv;
                    const RecWeight* w = find_w(b, base + ".weight");
                    const RecWeight* s = find_w(b, base + ".scale");
                    REQUIRE(w != nullptr && s != nullptr);
                    CHECK_EQ(w->d.shape[0], 128);
                    CHECK_EQ(w->span_set, world == 4);
                    CHECK_EQ(s->span_set, world == 4);
                    if (world == 4) {
                        CHECK_EQ(w->span_lo, kv0);
                        CHECK_EQ(w->span_hi, kv0 + 128);
                        CHECK_EQ(s->span_lo, kv0);
                        CHECK_EQ(s->span_hi, kv0 + 128);
                    }
                }
                const RecWeight* q =
                    find_w(b, "dflash.blk." + std::to_string(l) + ".attn_q.weight");
                REQUIRE(q != nullptr);
                CHECK(!q->span_set);
                CHECK_EQ(q->d.shape[0], (int64_t)(32 / world) * 128);
            }
            /* the target's attention replicates its two heads the same way */
            const rad_kvgroup kva = kv_named(b, "kv_attn");
            REQUIRE(kva != 0);
            CHECK_EQ(b.kv_groups[kva - 1].d.n_head_kv, 1);
            CHECK(noted(b, world == 4 ? "kv (replicated) x 128" : "/ 1 kv x 128"));
        }
}

/* A speculative step at four ranks: the trunk's verify of two sequences, the drafter's context pass
 * over its rows and its query pass, each without a step failure and lint-clean. */
TEST(nemotronh_tp4_steps_lint_clean_with_the_lilicorr_drafter) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    for (int rank : { 0, 3 }) {
        RadBuilder b;
        nemo_encs(b);
        const RadBuildCtx ctx = nemo_ctx(rank, 4);
        REQUIRE_EQ(nemotronh::declare(&b, &meta, &ctx), RAD_OK);
        auto trunk = kit(b, { 8, 8 }, {});
        auto cpass = context_pass(b, *trunk);
        auto qpass = query_pass(b, 2, 8, 7);
        std::vector<int32_t> anchors = { 7, 15 };   /* each sequence's last committed row */
        qpass->b.anchor_rows = anchors.data();
        auto v = run_passes(b, nemotronh::step, { trunk.get(), cpass.get(), qpass.get() }, rank, 4);
        CHECK_PASSES(b, v);
        /* the drafter ran: its five layers' sinked attention and its keys into the cache */
        const std::vector<std::string> q = issued_ops(b, *v[2]);
        CHECK_EQ(count_issued(q, "attn_paged_sink"), 5);
        CHECK_EQ(count_issued(q, "qkv_norm_rope_kv_store"), 5);
        CHECK_EQ(count_issued(issued_ops(b, *v[1]), "qkv_norm_rope_kv_store"), 5);
    }
}

/* The 2.0 recipe's drafter is rotated int8, and its backbone reads int8 codes: the five pairs its
 * linears read (the taps, fc's output, the convolution's output, the attention and the feed-forward
 * product) are int8 with an f32 scale per 128 of K, every GEMM over a `dflash.` weight runs at
 * i8a8h, and no E4M3 quantiser writes a drafter buffer, at one, two and four ranks. Before, the
 * backbone declared E4M3 pairs and a rotated int8 fc was refused at declare. */
TEST(a_rotated_int8_lilicorr_backbone_reads_int8_codes) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    for (int world : { 1, 2, 4 }) {
        RadBuilder b;
        nemo_encs(b);
        const RadBuildCtx ctx = nemo_ctx(world - 1, world);
        REQUIRE_EQ(nemotronh::declare(&b, &meta, &ctx), RAD_OK);
        for (const char* q : { "df_srcq", "df_cq", "df_h2q", "df_atq", "df_ffq" }) {
            const int i = buf_named(b, q);
            REQUIRE(i != 0);
            CHECK_EQ((int)b.bufs[(size_t)i - 1].d.dtype, (int)RAD_I8);
        }
        const int cq = buf_named(b, "df_cq"), cs = buf_named(b, "df_cs");
        REQUIRE(cq != 0 && cs != 0);
        CHECK_EQ(b.bufs[(size_t)cs - 1].d.shape[1], b.bufs[(size_t)cq - 1].d.shape[1] / 128);
        int fp8q = 0, gemms = 0, i8a8h = 0;
        for (const RecOp& o : b.ops) {
            if (o.op == "quant_act_fp8" || o.op == "had_quant_act_fp8")
                for (rad_buf wb : o.writes)
                    fp8q += b.bufs[(size_t)wb - 1].name.rfind("df_", 0) == 0;
            if (o.op != "gemm_nt_q") continue;
            bool df = false;
            for (rad_weight wt : o.w)
                df |= b.weights[(size_t)wt - 1].name.find("dflash.") != std::string::npos;
            if (!df) continue;
            ++gemms;
            for (const RecParam& q : o.p)
                if (q.key == "dtype") i8a8h += q.sval == "i8a8h";
        }
        CHECK_EQ(fp8q, 0);
        CHECK(gemms > 0);
        CHECK_EQ(i8a8h, gemms);
    }
}

/* An IQ8R trunk keeps one scale a 256 columns, and the shared expert's down projection reads its
 * rank's slice along K, so every slice is whole 256-column groups: Bolt's 5376 is 21 of them, 11
 * and 10 at two ranks, 6, 5, 5 and 5 at four. Every rank declares, the slices cover the expert
 * once, and a speculative step at two ranks is lint-clean. Sliced in 128-column blocks, two ranks
 * held 2688 columns each and the down projection was refused. */
TEST(an_iq8r_trunk_slices_the_shared_expert_in_whole_256_column_groups) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    for (int world : { 1, 2, 4 }) {
        int64_t total = 0;
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            iq8r_encs(b);
            const RadBuildCtx ctx = nemo_ctx(rank, world);
            REQUIRE_EQ(nemotronh::declare(&b, &meta, &ctx), RAD_OK);
            const int up = buf_named(b, "shared_up");
            REQUIRE(up != 0);
            const int64_t w = b.bufs[(size_t)up - 1].d.shape[1];
            CHECK_EQ(w % 256, (int64_t)0);
            total += w;
            if (world != 2) continue;
            auto trunk = kit(b, { 8, 8 }, {});
            auto cpass = context_pass(b, *trunk);
            auto qpass = query_pass(b, 2, 8, 7);
            std::vector<int32_t> anchors = { 7, 15 };   /* each sequence's last committed row */
            qpass->b.anchor_rows = anchors.data();
            auto v = run_passes(b, nemotronh::step, { trunk.get(), cpass.get(), qpass.get() }, rank,
                                world);
            CHECK_PASSES(b, v);
        }
        CHECK_EQ(total, (int64_t)5376);
    }
}

/* NVIDIA's 2-bit release keeps llama.cpp's blocks, and they are served as stored on an IQ8R trunk,
 * at one and two ranks. In the cut's four MoE blocks the routed experts run two moe_gemm_ggml at
 * iq2_xxs each, whole on their rank and against the bf16 latent (no quantiser between); the shared
 * expert's two projections run gemm_nt_ggml at iq2_xxs, the latent's two and the attention's two at
 * q8_0; the head and the drafter's candidates run logits_gemm_ggml at q8_0 over a head declared at
 * its codes. No other grouped GEMM and no plain head is declared, and nothing is quantised to
 * E4M3. The shared expert's slices are whole 256-value blocks and cover it once. A speculative
 * step is lint-clean on every rank. */
TEST(the_two_bit_release_serves_its_llama_cpp_blocks_as_stored) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    for (int world : { 1, 2 }) {
        int64_t total = 0;
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            two_bit_encs(b);
            const RadBuildCtx ctx = nemo_ctx(rank, world);
            REQUIRE_EQ(nemotronh::declare(&b, &meta, &ctx), RAD_OK);
            int moe_iq2 = 0, moe_other = 0, lin_iq2 = 0, lin_q8 = 0, head_q8 = 0, head_plain = 0;
            int fp8q = 0;
            for (const RecOp& o : b.ops) {
                std::string type;
                for (const RecParam& q : o.p)
                    if (q.key == "type") type = q.sval;
                if (o.op == "moe_gemm_ggml") (type == "iq2_xxs" ? moe_iq2 : moe_other) += 1;
                else if (o.op.rfind("moe_gemm", 0) == 0) ++moe_other;
                if (o.op == "gemm_nt_ggml") {
                    lin_iq2 += type == "iq2_xxs";
                    lin_q8 += type == "q8_0";
                }
                if (o.op == "logits_gemm_ggml") head_q8 += type == "q8_0";
                head_plain += o.op == "logits_gemm";
                fp8q += o.op == "quant_act_fp8" || o.op == "had_quant_act_fp8";
            }
            CHECK_EQ(moe_iq2, 8);
            CHECK_EQ(moe_other, 0);
            CHECK_EQ(lin_iq2, 8);
            CHECK_EQ(lin_q8, 10);
            CHECK_EQ(head_q8, 2);
            CHECK_EQ(head_plain, 0);
            CHECK_EQ(fp8q, 0);
            for (const RecWeight& w : b.weights)
                if (w.name == "output.weight") CHECK_EQ((int)w.d.dtype, (int)RAD_I8);
            const int up = buf_named(b, "shared_up");
            REQUIRE(up != 0);
            const int64_t sw = b.bufs[(size_t)up - 1].d.shape[1];
            CHECK_EQ(sw % 256, (int64_t)0);
            total += sw;
            auto trunk = kit(b, { 8, 8 }, {});
            auto cpass = context_pass(b, *trunk);
            auto qpass = query_pass(b, 2, 8, 7);
            std::vector<int32_t> anchors = { 7, 15 };   /* each sequence's last committed row */
            qpass->b.anchor_rows = anchors.data();
            auto v = run_passes(b, nemotronh::step, { trunk.get(), cpass.get(), qpass.get() }, rank,
                                world);
            CHECK_PASSES(b, v);
        }
        CHECK_EQ(total, (int64_t)5376);
    }
}

/* One table of experts takes one block type a projection: a layer whose expert 7 stores its down
 * projection Q8_0 among IQ2_XXS ones is refused with RAD_E_DTYPE, not served at the first expert's
 * type. */
TEST(a_layer_of_block_experts_of_two_types_is_refused) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    RadBuilder b;
    const RadEncoding q8 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);
    two_bit_encs(b, "blk.1.ffn_down_exps.7.", &q8);
    const RadBuildCtx ctx = nemo_ctx(0, 1);
    CHECK_EQ(nemotronh::declare(&b, &meta, &ctx), RAD_E_DTYPE);
}

/* The engine's arena levels declare again at a smaller max_tok (RadBuildCtx::shape_probe) and
 * must get the real declare's graph: the same ops with the same fixed parameters, only ranged row
 * counts and buffer rows smaller. The drafter's split fc gathers its message as a range; a fixed
 * numel there left every level unplanned, and sixteen sequences short of the lent arena. */
TEST(nemotronh_sizing_declares_match_the_real_graph_at_every_arena_level) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    for (int world : { 2, 4 })
        for (int64_t R : { 256, 1024 }) {
            RadBuildCtx c = nemo_ctx(1, world);
            c.max_tok = 4096;
            c.max_seqs = 16;
            RadBuilder full;
            nemo_encs(full);
            REQUIRE_EQ(nemotronh::declare(&full, &meta, &c), RAD_OK);
            RadBuildCtx p = c;
            p.max_tok = R;
            p.shape_probe = 1;
            RadBuilder small;
            nemo_encs(small);
            REQUIRE_EQ(nemotronh::declare(&small, &meta, &p), RAD_OK);
            REQUIRE_EQ(small.ops.size(), full.ops.size());
            int differ = 0;
            for (size_t i = 0; i < full.ops.size(); ++i) {
                if (small.ops[i].op != full.ops[i].op) {
                    ++differ;
                    continue;
                }
                REQUIRE_EQ(small.ops[i].p.size(), full.ops[i].p.size());
                for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
                    const RecParam& a = full.ops[i].p[k];
                    const RecParam& q = small.ops[i].p[k];
                    if (a.kind == RAD_P_RANGE) continue;
                    if (a.ival != q.ival || a.sval != q.sval || a.dval != q.dval) {
                        fprintf(stderr, "    world %d R %lld: op %zu '%s' param '%s': %lld real, "
                                        "%lld small\n", world, (long long)R, i,
                                full.ops[i].op.c_str(), a.key.c_str(), a.ival, q.ival);
                        ++differ;
                    }
                }
            }
            CHECK_EQ(differ, 0);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                CHECK_EQ(small.bufs[i].name, full.bufs[i].name);
                for (uint32_t d = 1; d < full.bufs[i].d.rank; ++d)
                    CHECK_EQ(small.bufs[i].d.shape[d], full.bufs[i].d.shape[d]);
            }
        }
}

/* The probe states LiLiCorr's fixed depth, the trained block less its anchor: what --tp 4 serves
 * with `--num-speculative-tokens 7`. */
TEST(nemotronh_probe_names_lilicorrs_depth) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    RadArchProbe pr{};
    REQUIRE_EQ(nemotronh::probe(&meta, &pr), RAD_OK);
    CHECK_EQ(pr.draft_depth, 7);
    CHECK_EQ(pr.draft_depth_fixed, 1);
    CHECK_EQ(pr.chain_pays, (int)RAD_CHAIN_DECODE);    /* faster writing, slower reading */
}

/* An int8 trunk: with the trunk linears stored int8 (a bf16 scale a [1 x 128]) and the routed
 * experts w4nl64, every block linear of Bolt's nine-block cut runs at i8a8 behind a quant_act_i8g of
 * its own over the bf16 plane, and no linear stays block fp8. The bf16 rows of dt in in_proj run as
 * a plain GEMM, one a Mamba block. The deployment declares no drafter, so no LiLiCorr linear is
 * counted. */
void int8_trunk_encs(RadBuilder& b) {
    RadEncoding nl = rad_enc_affine(RAD_U4, RAD_F8E4M3, 1, 64);
    rad_enc_add_plane(&nl, "scale.1", RAD_F32, 0, 0);
    rad_enc_add_table(&nl, "table", RAD_F32, 1, 16);
    rad_enc_copy_str(nl.transform, "fwht128");
    b.encs = { { "ssm_dt", rad_enc_plain(RAD_BF16) }, { "_exps", nl },
               { "blk.", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) } };
}

TEST(an_int8_trunk_runs_every_block_linear_at_i8a8) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    for (int world : { 1, 2, 4 }) {
        RadBuilder b;
        int8_trunk_encs(b);
        const RadBuildCtx ctx = build_ctx(world - 1, world);
        REQUIRE_EQ(nemotronh::declare(&b, &meta, &ctx), RAD_OK);
        int i8a8 = 0, fp8a8 = 0, q8 = 0, plain = 0, dt = 0;
        for (const RecOp& o : b.ops) {
            if (o.op == "quant_act_i8g") ++q8;
            if (o.op == "gemm_nt") {
                ++plain;
                for (rad_weight wt : o.w)
                    dt += b.weights[(size_t)wt - 1].name.find("ssm_dt") != std::string::npos;
            }
            if (o.op != "gemm_nt_q") continue;
            for (const RecParam& q : o.p) {
                if (q.key != "dtype") continue;
                i8a8 += q.sval == "i8a8";
                fp8a8 += q.sval == "fp8a8";
            }
        }
        /* four Mamba blocks of three linears, the attention's two, and for each of the four MoE
         * blocks the shared expert's two and the latent's two */
        CHECK_EQ(i8a8, 30);
        CHECK_EQ(q8, 30);
        CHECK_EQ(fp8a8, 0);
        CHECK_EQ(plain, 4);
        CHECK_EQ(dt, 4);
    }
}

/* The routed arm of w4nl64 experts reads rotated int8 codes: in each of Bolt's four MoE blocks the
 * rotated copy of the latent and the relu^2 product are written by had_quant_act_i8g, and both
 * grouped GEMMs run at w4nl64a8i8h, at one, two and four ranks. No op is had_quant_act_fp8, which
 * this build's kernels do not declare. */
TEST(the_routed_arm_reads_rotated_int8_codes) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    for (int world : { 1, 2, 4 }) {
        RadBuilder b;
        int8_trunk_encs(b);
        const RadBuildCtx ctx = build_ctx(world - 1, world);
        REQUIRE_EQ(nemotronh::declare(&b, &meta, &ctx), RAD_OK);
        int hq_i8 = 0, hq_fp8 = 0, gemm_i8 = 0, gemm_other = 0;
        for (const RecOp& o : b.ops) {
            if (o.op == "had_quant_act_i8g") ++hq_i8;
            if (o.op == "had_quant_act_fp8") ++hq_fp8;
            if (o.op.rfind("moe_gemm_q", 0) != 0) continue;
            for (const RecParam& q : o.p)
                if (q.key == "dtype") (q.sval == "w4nl64a8i8h" ? gemm_i8 : gemm_other) += 1;
        }
        CHECK_EQ(hq_i8, 8);
        CHECK_EQ(hq_fp8, 0);
        CHECK_EQ(gemm_i8, 8);
        CHECK_EQ(gemm_other, 0);
    }
}

/* An int8 trunk quantises no activation to E4M3 that no op reads: in Bolt's nine-block cut, with its
 * latent, at one, two and four ranks, no quant_act_fp8 is declared or issued, and the out
 * projections' inputs and the shared expert's product have no E4M3 plane. The relu^2 product is
 * written once, in bf16. The block norms' E4M3 codes remain (rmsnorm_quant_fp8 has no unrotated
 * int8 form), and the latent's plane is declared for MoeQ's prepared input but not written. */
TEST(an_int8_trunk_quantises_nothing_to_e4m3_that_no_op_reads) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    for (int world : { 1, 2, 4 }) {
        RadBuilder b;
        int8_trunk_encs(b);
        const RadBuildCtx ctx = build_ctx(world - 1, world);
        REQUIRE_EQ(nemotronh::declare(&b, &meta, &ctx), RAD_OK);
        int fp8q = 0, relu = 0;
        for (const RecOp& o : b.ops) {
            fp8q += o.op == "quant_act_fp8";
            relu += o.op == "act_mul";
        }
        CHECK_EQ(fp8q, 0);
        CHECK(relu > 0);
        for (const char* n : { "attn_out.q", "ssm_out.q", "shared_ff.q" })
            CHECK_EQ(buf_named(b, n), 0);
        auto trunk = kit(b, { 1, 1 }, { 8 });
        auto v = run_passes(b, nemotronh::step, { trunk.get() }, world - 1, world);
        CHECK_PASSES(b, v);
        CHECK_EQ(count_issued(issued_ops(b, *v[0]), "quant_act_fp8"), 0);
    }
}

TEST(nemotronh_probe_guards_enc_merge_overflow) {
    const RadModelMeta empty{};
    MetaKV ok(empty);
    ok.set("vision_config.model_type", "radio")
      .set("vision_config.num_hidden_layers", "2")
      .set("downsample_ratio", "0.5");
    RadArchProbe p{};
    REQUIRE_EQ(nemotronh::probe(ok.meta(), &p), RAD_OK);
    CHECK_EQ(p.enc_merge, 4);

    for (const char* bad : { "0", "-0.5", "1e-12", "1e-300" }) {
        MetaKV ov(empty);
        ov.set("vision_config.model_type", "radio")
          .set("vision_config.num_hidden_layers", "2")
          .set("downsample_ratio", bad);
        RadArchProbe q{};
        REQUIRE_EQ(nemotronh::probe(ov.meta(), &q), RAD_OK);
        CHECK_EQ(q.enc_merge, 0);
    }
}

/* ==================================================================== plain nemotron_h (Cascade-3) */
namespace {

/* Nemotron-Labs-Cascade-3-30B-A3B (`model_type: nemotron_h`, Nemotron-3-Nano's geometry), its
 * config.json's keys as the checkpoint reader flattens them, cut to seven blocks of every kind:
 * the block order from `hybrid_override_pattern` (no `layers_block_type`), no latent, no
 * `scoring_func`, 128 experts of 1856 at the model width, 64 Mamba heads in 8 groups. */
const char* const k_cascade[][2] = {
    { "model_type", "nemotron_h" },
    { "architectures", "NemotronHForCausalLM" },
    { "attention_bias", "0" },
    { "conv_kernel", "4" },
    { "hybrid_override_pattern", "MEMEM*E" },
    { "mamba_head_dim", "64" },
    { "mamba_hidden_act", "silu" },
    { "mamba_num_heads", "64" },
    { "mamba_proj_bias", "0" },
    { "mlp_bias", "0" },
    { "mlp_hidden_act", "relu2" },
    { "moe_intermediate_size", "1856" },
    { "moe_shared_expert_intermediate_size", "3712" },
    { "n_group", "1" },
    { "n_groups", "8" },
    { "n_routed_experts", "128" },
    { "n_shared_experts", "1" },
    { "norm_topk_prob", "1" },
    { "num_experts_per_tok", "6" },
    { "residual_in_fp32", "0" },
    { "routed_scaling_factor", "2.5" },
    { "ssm_state_size", "128" },
    { "tie_word_embeddings", "0" },
    { "topk_group", "1" },
    { "use_bias", "0" },
    { "use_conv_bias", "1" },
};

RadModelMeta cascade_base() {
    RadModelMeta m{};
    m.arch_id     = "nemotronh";
    m.name        = "test-cascade-3-30b-a3b-c7";
    m.quant       = "";
    m.n_layers    = 7;
    m.n_embd      = 2688;
    m.n_head      = 32;
    m.n_head_kv   = 2;
    m.head_dim    = 128;
    m.n_ff        = 1856;
    m.n_vocab     = 131072;
    m.n_ctx_train = 1048576;
    m.rms_eps     = 1e-5f;
    m.rope_theta  = 10000.0f;
    m.rope_scale  = 1.0f;
    return m;
}

struct Cascade : MetaKV {
    Cascade() : MetaKV(cascade_base()) {
        for (const auto& kv : k_cascade) set(kv[0], kv[1]);
    }
};

/* The 4-bit recipe's forms (data/recipes/cascade3-30b-a3b-w4nl64-rtn.recipe): the routed experts
 * w4nl64, every trunk linear rotated int8 at 128 (2688 is no whole number of IQ8R's 256), dt's
 * rows bf16. */
void cascade_w4_encs(RadBuilder& b) {
    RadEncoding nl = rad_enc_affine(RAD_U4, RAD_F8E4M3, 1, 64);
    rad_enc_add_plane(&nl, "scale.1", RAD_F32, 0, 0);
    rad_enc_add_table(&nl, "table", RAD_F32, 1, 16);
    rad_enc_copy_str(nl.transform, "fwht128");
    RadEncoding r8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(r8.transform, "fwht128");
    b.encs = { { "ssm_dt", rad_enc_plain(RAD_BF16) }, { "_exps", nl }, { "blk.", r8 } };
}

/* The bf16 reference: every weight as the checkpoint holds it. */
void cascade_bf16_encs(RadBuilder& b) {
    b.encs = { { "blk.", rad_enc_plain(RAD_BF16) } };
}

int count_ops(const RadBuilder& b, const char* op, const char* key = nullptr, long long v = 0) {
    int n = 0;
    for (const RecOp& o : b.ops)
        if (o.op == op && (!key || pint(&o, key) == v)) ++n;
    return n;
}

}  // namespace

/* Cascade-3's cut declares at one rank on the 4-bit recipe's forms: the block order comes from
 * hybrid_override_pattern (3 Mamba-2, 3 MoE, 1 attention), the gated norm runs over groups of 512
 * (4096 / 8), the routed arm is MoeQ at the model width with no latent projection, its experts
 * served at 1920 from name maps that zero-pad the checkpoint's 1856 (up_proj's rows, down_proj's
 * columns), the checkpoint names carry no `language_model.` prefix, and a decode, a prefill and a
 * verify step are lint-clean. */
TEST(a_plain_nemotron_h_moe_declares_with_padded_experts) {
    Cascade f;
    RadBuilder b;
    cascade_w4_encs(b);
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 3;   /* prompt-lookup drafting: the Mamba-2 verify pass */
    REQUIRE_EQ(nemotronh::declare(&b, f.meta(), &ctx), RAD_OK);
    const auto& s = nemotronh::models[0]->s;
    REQUIRE_EQ((int)s.kind.size(), 7);
    CHECK_EQ(s.norm_group, (int64_t)512);
    CHECK_EQ(s.ff_served[1], (int64_t)1920);
    CHECK_EQ(std::string(s.lm), std::string(""));
    CHECK_EQ(count_ops(b, "rmsnorm", "n", 512), 3);
    CHECK_EQ(count_ops(b, "rmsnorm", "n", 1024), 0);
    CHECK_EQ(count_ops(b, "ssd_update", "heads", 64), 6);   /* prefill and verify a block */
    /* no latent: no fc1/fc2 and no latent plane */
    for (const RecWeight& w : b.weights) CHECK(w.name.find("ffn_latent") == std::string::npos);
    CHECK_EQ(buf_named(b, "latent"), 0);
    /* both grouped GEMMs at the padded width, against the model width */
    int up = 0, down = 0;
    for (const RecOp& o : b.ops) {
        if (o.op.rfind("moe_gemm_q", 0) != 0) continue;
        if (pint(&o, "N") == 1920 && pint(&o, "K") == 2688) ++up;
        if (pint(&o, "N") == 2688 && pint(&o, "K") == 1920) ++down;
    }
    CHECK_EQ(up, 3);
    CHECK_EQ(down, 3);
    /* the pad maps: rows of up, columns of down, from the unprefixed names */
    const RecMap* gu = find_map(b, "blk.1.ffn_gate_up_exps.5.weight");
    const RecMap* dn = find_map(b, "blk.1.ffn_down_exps.5.weight");
    REQUIRE(gu != nullptr && dn != nullptr);
    CHECK_EQ(gu->mode, (int)RAD_MAP_PAD);
    CHECK_EQ(gu->concat_dim, 0);
    CHECK_EQ(gu->src_rows[0], (int64_t)1920);
    CHECK_EQ(gu->src[0], std::string("backbone.layers.1.mixer.experts.5.up_proj.weight"));
    CHECK_EQ(dn->mode, (int)RAD_MAP_PAD);
    CHECK_EQ(dn->concat_dim, 1);
    CHECK_EQ(dn->src_rows[0], (int64_t)1920);
    CHECK_EQ(dn->src[0], std::string("backbone.layers.1.mixer.experts.5.down_proj.weight"));
    const RecMap* emb = find_map(b, "token_embd.weight");
    const RecMap* head = find_map(b, "output.weight");
    REQUIRE(emb != nullptr && head != nullptr);
    CHECK_EQ(emb->src[0], std::string("backbone.embeddings.weight"));
    CHECK_EQ(head->src[0], std::string("lm_head.weight"));
    /* the shared expert's 3712 columns, whole */
    const int sup = buf_named(b, "shared_up");
    REQUIRE(sup != 0);
    CHECK_EQ(b.bufs[(size_t)sup - 1].d.shape[1], (int64_t)3712);
    CHECK(noted(b, "plain MoE"));
    CHECK(noted(b, "1856 wide zero-padded to 1920"));
    auto dec = kit(b, { 1, 1 }, {});
    auto pre = kit(b, {}, { 8 });
    auto ver = kit(b, { 4, 4 }, {});
    auto v = run_passes(b, nemotronh::step, { dec.get(), pre.get(), ver.get() }, 0, 1);
    CHECK_PASSES(b, v);
}

/* The bf16 reference container (every weight as the checkpoint holds it) declares at one rank:
 * the routed experts run as plain bf16 grouped GEMMs, still at the padded width. */
TEST(a_plain_nemotron_h_moe_declares_its_bf16_reference) {
    Cascade f;
    RadBuilder b;
    cascade_bf16_encs(b);
    const RadBuildCtx ctx = build_ctx(0, 1);
    REQUIRE_EQ(nemotronh::declare(&b, f.meta(), &ctx), RAD_OK);
    int bf16 = 0, quant = 0;
    for (const RecOp& o : b.ops) {
        if (o.op == "moe_gemm") ++bf16;
        else if (o.op.rfind("moe_gemm", 0) == 0) ++quant;
    }
    CHECK_EQ(bf16, 6);
    CHECK_EQ(quant, 0);
    auto pre = kit(b, {}, { 8 });
    auto v = run_passes(b, nemotronh::step, { pre.get() }, 0, 1);
    CHECK_PASSES(b, v);
}

/* Ranks: 1920 is fifteen 128-column blocks. At four ranks each expert is sliced by number mod 4
 * (4, 4, 4, 3 blocks) and every rank's step is lint-clean; at two ranks there is no even split,
 * so the 4-bit container is refused by name, while bf16 experts are served whole per rank. */
TEST(a_plain_nemotron_h_moe_splits_its_experts_at_four_ranks_not_two) {
    Cascade f;
    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b;
        cascade_w4_encs(b);
        const RadBuildCtx ctx = build_ctx(rank, 4);
        REQUIRE_EQ(nemotronh::declare(&b, f.meta(), &ctx), RAD_OK);
        auto trunk = kit(b, { 1, 1 }, { 8 });
        auto v = run_passes(b, nemotronh::step, { trunk.get() }, rank, 4);
        CHECK_PASSES(b, v);
    }
    {
        RadBuilder b;
        cascade_w4_encs(b);
        const RadBuildCtx ctx = build_ctx(0, 2);
        CHECK_EQ(nemotronh::declare(&b, f.meta(), &ctx), (int)RAD_E_UNSUPPORTED);
    }
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        cascade_bf16_encs(b);
        const RadBuildCtx ctx = build_ctx(rank, 2);
        REQUIRE_EQ(nemotronh::declare(&b, f.meta(), &ctx), RAD_OK);
        CHECK(noted(b, "whole per rank"));
    }
}

/* Without a latent the shared expert runs before the routed arm (the gather writes the routed sum
 * over its input), so it is declared before it too: the buffer plan sizes lifetimes over the
 * declared order, and declared after the router the shared output would look dead while the
 * router writes its own buffers (the split projection's partials, the row-split IDs and weights)
 * between the shared expert and the join. Prefill steps that take those paths at two and four
 * ranks are lint-clean on every rank. */
TEST(a_plain_nemotron_h_moe_keeps_the_shared_output_live_across_the_router) {
    Cascade f;
    struct W { int world; void (*enc)(RadBuilder&); };
    for (const W& w : { W{ 4, cascade_w4_encs }, W{ 2, cascade_bf16_encs } })
        for (int rank = 0; rank < w.world; ++rank) {
            RadBuilder b;
            w.enc(b);
            RadBuildCtx ctx = build_ctx(rank, w.world);
            ctx.max_tok = 4096;
            REQUIRE_EQ(nemotronh::declare(&b, f.meta(), &ctx), RAD_OK);
            REQUIRE(buf_named(b, "shared_out") != 0);
            REQUIRE(buf_named(b, "blk.1.glm_router.row_ids") != 0);
            auto part = kit(b, {}, { 512 });
            auto rows = kit(b, {}, { 2048 });
            auto mixed = kit(b, { 1, 1 }, { 2000 }, 3000);
            for (const Kit* k : { part.get(), rows.get(), mixed.get() }) {
                auto v = run_passes(b, nemotronh::step, { k }, rank, w.world);
                CHECK_PASSES(b, v);
            }
        }
}

/* The gated norm's group is the Mamba inner width over n_groups, never a constant: the same cut
 * with 4 groups norms over 1024. */
TEST(the_gated_norm_group_follows_n_groups) {
    Cascade f;
    f.set("n_groups", "4");
    RadBuilder b;
    cascade_w4_encs(b);
    const RadBuildCtx ctx = build_ctx(0, 1);
    REQUIRE_EQ(nemotronh::declare(&b, f.meta(), &ctx), RAD_OK);
    CHECK_EQ(count_ops(b, "rmsnorm", "n", 1024), 3);
    CHECK_EQ(count_ops(b, "rmsnorm", "n", 512), 0);
}

/* What the plugin does not serve is refused by name, not served wrongly: a dense MLP block (`-`)
 * or an unknown letter in the pattern, a pattern of the wrong length, groups that do not divide
 * the heads, a softmax router, grouped routing, a latent that is no whole number of 128-column
 * blocks, and a clamped dt. */
TEST(a_plain_nemotron_h_variant_it_does_not_serve_is_refused) {
    const struct {
        const char* key;
        const char* val;
    } bad[] = {
        { "hybrid_override_pattern", "MEM-M*E" },
        { "hybrid_override_pattern", "MEMXM*E" },
        { "hybrid_override_pattern", "MEMEM*" },
        { "n_groups", "6" },
        { "scoring_func", "softmax" },
        { "n_group", "2" },
        { "moe_latent_size", "1000" },
        { "time_step_limit", "[0.0, 0.1]" },
    };
    for (const auto& x : bad) {
        Cascade f;
        f.set(x.key, x.val);
        RadBuilder b;
        cascade_w4_encs(b);
        const RadBuildCtx ctx = build_ctx(0, 1);
        const int rc = nemotronh::declare(&b, f.meta(), &ctx);
        if (rc == RAD_OK) fprintf(stderr, "    %s = %s was served\n", x.key, x.val);
        CHECK_EQ(rc, (int)RAD_E_UNSUPPORTED);
    }
}

/* Bolt keeps its prefix: a meta without model_type nemotron_h (the omni wrapper's) names the
 * checkpoint's tensors under `language_model.`, its experts are not padded, and its gated norm
 * still runs over groups of 1024 (8192 / 8): eight rows a token in each of the four Mamba blocks.
 * (LiLiCorr's own norms are 1024 wide too, at one row a token.) */
TEST(bolt_keeps_its_language_model_prefix) {
    Nemo f;
    const RadModelMeta meta = f.meta();
    RadBuilder b;
    nemo_encs(b);
    const RadBuildCtx ctx = nemo_ctx(0, 1);
    REQUIRE_EQ(nemotronh::declare(&b, &meta, &ctx), RAD_OK);
    const RecMap* emb = find_map(b, "token_embd.weight");
    REQUIRE(emb != nullptr);
    CHECK_EQ(emb->src[0], std::string("language_model.backbone.embeddings.weight"));
    for (const RecMap& m : b.maps) CHECK(m.mode != (int)RAD_MAP_PAD);
    int gated = 0;
    for (const RecOp& o : b.ops) {
        const RecParam* m = param(&o, "M");
        if (o.op == "rmsnorm" && pint(&o, "n") == 1024 && m && m->ihi == 8 * ctx.max_tok) ++gated;
    }
    CHECK_EQ(gated, 4);
}

/* ==================================================================== nemotron_h_moe from a GGUF */
namespace {

/* llama.cpp's Q5_K_M of Cascade-3 as rad-convert imports it (core/format/checkpoint.cpp spells it
 * as the release): the K-quant widths that are no whole 256-blocks fall back, so the token table,
 * in_proj, q, k, the routed and shared up projections are Q5_1; the head, the routed and shared
 * down projections Q8_0; out_proj and o_proj (4096 wide) Q5_K; `v_q8` stores v Q8_0 beside Q5_1
 * q and k, as two of its six attention layers do. Vectors stay plain. */
void cascade_q5km_encs(RadBuilder& b, bool v_q8) {
    using namespace lq::ggml;
    const RadEncoding q51 = encoding_of(GGML_TYPE_Q5_1), q8 = encoding_of(GGML_TYPE_Q8_0),
                      q5k = encoding_of(GGML_TYPE_Q5_K);
    b.encs = { { "token_embd", q51 },    { "output.weight", q8 },   { "attn_output", q5k },
               { "ssm_out", q5k },       { "attn_v", v_q8 ? q8 : q51 }, { "attn_q", q51 },
               { "attn_k", q51 },        { "attn_qkv", q51 },       { "ssm_in", q51 },
               { "ssm_dt.weight", q51 }, { "ffn_down", q8 },        { "_exps", q51 },
               { "_shexp", q51 },        { "blk.", rad_enc_plain(RAD_F32) } };
    b.encs_after_map = true;   /* as rad-convert: a name with no map yet has no encoding */
}

const char* op_type(const RecOp& o) {
    for (const RecParam& q : o.p)
        if (q.key == "type") return q.sval.c_str();
    return "";
}

}  // namespace

/* Cascade-3 from llama.cpp's Q5_K_M GGUF declares every weight at the block type it is stored as:
 * the token table gathered by embed_lookup_ggml, the head by logits_gemm_ggml, the Mamba-2,
 * attention and shared projections by gemm_nt_ggml, the routed experts by moe_gemm_ggml at the
 * padded 1920. An attention layer whose q, k and v are one type keeps the fused projection; one
 * whose v is Q8_0 beside Q5_1 q and k projects them apart into their own planes. Every step is
 * lint-clean at one rank and at two. */
TEST(a_nemotron_h_moe_gguf_serves_its_llama_cpp_blocks_as_stored) {
    for (bool v_q8 : { false, true })
        for (int world : { 1, 2 })
            for (int rank = 0; rank < world; ++rank) {
                Cascade f;
                f.m.quant = "gguf_ftype_17";
                RadBuilder b;
                cascade_q5km_encs(b, v_q8);
                RadBuildCtx ctx = build_ctx(rank, world);
                ctx.max_spec = 3;
                const int rc = nemotronh::declare(&b, f.meta(), &ctx);
                if (rc != RAD_OK) fprintf(stderr, "    v_q8 %d tp%d r%d: rc %d\n", v_q8, world, rank, rc);
                REQUIRE_EQ(rc, RAD_OK);
                int embed = 0, head = 0, moe_up = 0, moe_down = 0, qkv = 0, q = 0, k = 0, v = 0;
                int other_moe = 0, plain_lin = 0;
                const int64_t qd = 4096 / world, kvd = 256 / world;
                for (const RecOp& o : b.ops) {
                    const std::string t = op_type(o);
                    if (o.op == "embed_lookup_ggml") embed += t == "q5_1";
                    if (o.op == "logits_gemm_ggml") head += t == "q8_0";
                    if (o.op == "moe_gemm_ggml") {
                        moe_up += t == "q5_1" && pint(&o, "N") == 1920 && pint(&o, "K") == 2688;
                        moe_down += t == "q8_0" && pint(&o, "N") == 2688 && pint(&o, "K") == 1920;
                    } else if (o.op.rfind("moe_gemm", 0) == 0) {
                        ++other_moe;
                    }
                    const std::string wn =
                        o.w.empty() ? std::string() : b.weights[(size_t)o.w[0] - 1].name;
                    if (o.op == "gemm_nt_ggml" && wn.find("blk.5.attn_") == 0) {
                        qkv += wn == "blk.5.attn_qkv.weight" && t == "q5_1" &&
                               pint(&o, "N") == qd + 2 * kvd;
                        q += wn == "blk.5.attn_q.weight" && t == "q5_1" && pint(&o, "N") == qd;
                        k += wn == "blk.5.attn_k.weight" && t == "q5_1" && pint(&o, "N") == kvd;
                        v += wn == "blk.5.attn_v.weight" && pint(&o, "N") == kvd &&
                             t == (v_q8 ? std::string("q8_0") : std::string("q5_1"));
                    }
                    plain_lin += o.op == "gemm_nt" || o.op == "embed_lookup" || o.op == "logits_gemm";
                }
                CHECK_EQ(embed, 1);
                CHECK_EQ(head, 1);
                CHECK_EQ(moe_up, 3);
                CHECK_EQ(moe_down, 3);
                CHECK_EQ(other_moe, 0);
                CHECK_EQ(plain_lin, 0);
                if (v_q8) {
                    CHECK_EQ(qkv, 0);
                    CHECK_EQ(q, 1);
                    CHECK_EQ(k, 1);
                    CHECK_EQ(v, 1);
                    CHECK(buf_named(b, "attn_v") != 0);
                } else {
                    CHECK_EQ(qkv, 1);
                    CHECK_EQ(q + k + v, 0);
                    CHECK_EQ(buf_named(b, "attn_v"), 0);
                }
                const RadEncoding q51 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q5_1);
                for (const RecWeight& w : b.weights)
                    if (w.name == "token_embd.weight")
                        CHECK_EQ((int)w.d.dtype, (int)rad::arch::ggml_codes_dtype(q51));
                auto dec = kit(b, { 1, 1 }, {});
                auto pre = kit(b, {}, { 8 });
                auto ver = kit(b, { 4, 4 }, {});
                auto vv = run_passes(b, nemotronh::step, { dec.get(), pre.get(), ver.get() }, rank,
                                     world);
                CHECK_PASSES(b, vv);
            }
}

/* Only a GGUF's attention layers are probed for split projections: a release's container (quant
 * "") declares no q, k or v map of its own, so its graph is the one it had. And the LiLiCorr
 * drafter, which embeds from the trunk's table as bf16 rows, is refused over a table stored as
 * llama.cpp blocks. */
TEST(only_a_gguf_probes_split_attention_and_a_block_table_refuses_the_drafter) {
    {
        Cascade f;
        RadBuilder b;
        cascade_w4_encs(b);
        const RadBuildCtx ctx = build_ctx(0, 1);
        REQUIRE_EQ(nemotronh::declare(&b, f.meta(), &ctx), RAD_OK);
        CHECK(find_map(b, "blk.5.attn_q.weight") == nullptr);
        CHECK(find_map(b, "blk.5.attn_qkv.weight") != nullptr);
    }
    {
        Nemo f;
        const RadModelMeta meta = f.meta();
        RadBuilder b;
        nemo_encs(b);
        b.encs.insert(b.encs.begin(), { "token_embd", lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0) });
        const RadBuildCtx ctx = nemo_ctx(0, 1);
        CHECK_EQ(nemotronh::declare(&b, &meta, &ctx), (int)RAD_E_UNSUPPORTED);
    }
}

/* data/recipes/cascade3-30b-a3b-w4nl64-rtn-i8head.recipe: the w4nl64-rtn forms with the head as
 * int8 codes under a bf16 scale a (row, 128 of K), unrotated. The head is declared at its codes'
 * dtype and stays one logits_gemm over output.weight, which the planner serves from the head's
 * encoding (libr4d's logits_gemm_i8, the host's joined head); with that one dtype put back, the
 * graph is the bf16 head's. Lint-clean at decode, prefill and verify. */
TEST(cascade_with_an_int8_head_declares_the_same_graph_around_it) {
    Cascade f;
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 3;
    uint64_t bf16_head = 0;
    {
        RadBuilder base;
        cascade_w4_encs(base);
        REQUIRE_EQ(nemotronh::declare(&base, f.meta(), &ctx), RAD_OK);
        bf16_head = graph_hash(base);
    }
    RadBuilder b;
    cascade_w4_encs(b);
    /* Last, so "blk.*.attn_output.weight" keeps the trunk's form (the fake takes the first key a
     * name contains). */
    b.encs.push_back({ "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) });
    REQUIRE_EQ(nemotronh::declare(&b, f.meta(), &ctx), RAD_OK);
    int head_decls = 0;
    for (RecWeight& w : b.weights)
        if (w.name == "output.weight") {
            ++head_decls;
            CHECK_EQ((int)w.d.dtype, (int)RAD_I8);
        }
    CHECK_EQ(head_decls, 1);
    {
        RadBuilder same = b;
        for (RecWeight& w : same.weights)
            if (w.name == "output.weight") w.d.dtype = RAD_BF16;
        CHECK_EQ(graph_hash(same), bf16_head);
    }
    int heads = 0;
    for (const RecOp& o : b.ops)
        if (o.op == "logits_gemm") {
            REQUIRE(!o.w.empty());
            heads += b.weights[(size_t)o.w[0] - 1].name == "output.weight";
        }
    CHECK_EQ(heads, 1);
    CHECK_EQ(count_ops(b, "logits_gemm_ggml"), 0);
    auto dec = kit(b, { 1, 1 }, {});
    auto pre = kit(b, {}, { 8 });
    auto ver = kit(b, { 4, 4 }, {});
    auto vv = run_passes(b, nemotronh::step, { dec.get(), pre.get(), ver.get() }, 0, 1);
    CHECK_PASSES(b, vv);
}

/* A rotated int8 trunk quantises each block input once (Model::trunk_rot). On Cascade-3's 4-bit
 * recipe, where the kernels declare rmsnorm_had_quant_i8g, each of the cut's seven block norms
 * writes the rotated int8 pair itself and no op quantises `normed` again: in_z, in_xbc, q|k|v, the
 * shared expert's up projection and the routed gate_up all read normed.q8. Where the fused form is
 * not declared (the CPU kernels), the Mamba and MoE norms write bf16 and one had_quant_act_i8g
 * writes the pair for all their readers, and the attention block's q|k|v quantises its own. Either
 * way the block input has no E4M3 plane and the routed arm no rotated copy, and a decode, a
 * prefill and a verify step are lint-clean. Bolt (a latent, a plain int8 trunk) keeps its E4M3
 * norms. */
TEST(a_rotated_int8_trunk_quantises_each_block_input_once) {
    Cascade f;
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 3;
    for (int fused : { 1, 0 }) {
        RadBuilder b;
        cascade_w4_encs(b);
        if (!fused) b.undeclared.insert("rmsnorm_had_quant_i8g");
        REQUIRE_EQ(nemotronh::declare(&b, f.meta(), &ctx), RAD_OK);
        CHECK(buf_named(b, "normed.q8") != 0);
        CHECK_EQ(buf_named(b, "normed.q"), 0);
        CHECK_EQ(buf_named(b, "normed.s"), 0);
        int rot_copies = 0;
        for (const RecBuf& x : b.bufs) rot_copies += x.name.find("normed_rot") != std::string::npos;
        CHECK_EQ(rot_copies, 0);
        CHECK_EQ(count_ops(b, "rmsnorm_quant_fp8"), 0);
        CHECK_EQ(count_ops(b, "rmsnorm_had_quant_i8g"), fused ? 7 : 0);
        auto dec = kit(b, { 1, 1 }, {});
        auto pre = kit(b, {}, { 8 });
        auto ver = kit(b, { 4, 4 }, {});
        auto vv = run_passes(b, nemotronh::step, { dec.get(), pre.get(), ver.get() }, 0, 1);
        CHECK_PASSES(b, vv);
        for (const auto& c : vv) {
            auto buf = [&](const RadOperand& d) {
                return d.kind == RAD_OPK_BUF && d.handle && d.handle <= b.bufs.size()
                           ? b.bufs[d.handle - 1].name
                           : std::string();
            };
            int requant = 0, norms = 0, readers = 0;
            for (const RecIssue& r : c->issues) {
                const RecOp* o = b.op_of(r.op);
                REQUIRE(o);
                if (o->op == "had_quant_act_i8g" && !r.opd.empty() && buf(r.opd[0]) == "normed")
                    ++requant;
                norms += o->op == "rmsnorm_had_quant_i8g";
                if (o->op != "gemm_nt_q" && o->op != "moe_gemm_q") continue;
                for (const RadOperand& d : r.opd)
                    if (buf(d) == "normed.q8") { ++readers; break; }
            }
            /* two per Mamba block, two per MoE block, the attention's q|k|v */
            CHECK_EQ(readers, 3 * 2 + 3 * 2 + 1);
            CHECK_EQ(norms, fused ? 7 : 0);
            CHECK_EQ(requant, fused ? 0 : 3 + 3 + 1);
        }
    }
    Nemo bolt;
    const RadModelMeta meta = bolt.meta();
    RadBuilder b;
    int8_trunk_encs(b);
    const RadBuildCtx bctx = build_ctx(0, 1);
    REQUIRE_EQ(nemotronh::declare(&b, &meta, &bctx), RAD_OK);
    CHECK(buf_named(b, "normed.q") != 0);
    CHECK(count_ops(b, "rmsnorm_quant_fp8") > 0);
    CHECK_EQ(count_ops(b, "rmsnorm_had_quant_i8g"), 0);
}

RAD_TEST_MAIN()
