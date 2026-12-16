/* qwen3 -- Qwen3 dense text generation from a llama.cpp GGUF, served from its blocks as stored.
 *
 * ============================== WHAT IT SERVES ==============================
 *
 * A llama.cpp GGUF of architecture `qwen3` (conversion/qwen.py, Qwen3Model): the dense Qwen3
 * models and their derivatives, prism-ml's 1-bit Bonsai (every linear and the token table Q1_0,
 * file type 40) among them. The graph is llama.cpp's src/models/qwen3.cpp:
 *
 *   x = token_embd[ids]
 *   each layer   h = rmsnorm(x) * attn_norm;   q | k | v = h . attn_q | attn_k | attn_v
 *                q = rope(rmsnorm_head(q) * attn_q_norm);   k = rope(rmsnorm_head(k) * attn_k_norm)
 *                x += attention(q, k, v) . attn_output
 *                h = rmsnorm(x) * ffn_norm;   x += (silu(h . ffn_gate) * (h . ffn_up)) . ffn_down
 *   logits = (rmsnorm(x) * output_norm) . output        (token_embd where the file has none)
 *
 * Every layer is full attention, grouped-query; the rotary is NeoX over the whole head, and the
 * norms are plain RMS norms (the gains as stored, wadd 0). There is no bias, no output gate and no
 * draft head. arch/llama_fp8 is the same graph without the head norms, arch/qwen3vl the same text
 * tower behind a vision tower and M-RoPE, arch/qwen3_embed a pooled Qwen3; none of them reads a
 * GGUF's blocks, and this source leaves them as they are.
 *
 * ============================== WHAT THE READER STATES ==============================
 *
 * core/format/checkpoint.cpp (meta_from_gguf, the qwen3 case) marks the file `gguf_source`, refuses
 * keys and values of two widths, a rotary narrower than the head and an attention bias (llama.cpp's
 * graph would run all three differently), and states:
 *   - tie_word_embeddings: 1 where the file has no output.weight, so the head is the token table,
 *     as llama.cpp's loader makes it;
 *   - gguf_fused_qkv: 1 where every layer is one attn_qkv (the converter's --fuse-qkv), which is
 *     then read whole as the fused projection;
 *   - the rotary scaling, as the config's rope_scaling: Bonsai's YaRN (factor 4 over 8192) is
 *     static, at every position, as llama.cpp applies it, and yarn_from reads it (rad_arch.h).
 *
 * ============================== HOW THE BLOCKS ARE READ ==============================
 *
 * The selection key is the file type (the claims at the end); each weight is served by the
 * encoding it is stored in. A linear in a GGUF block type is LinearQ's ggml branch (gemm_nt_ggml
 * over the bf16 activation); the token table and the head in one are read by embed_lookup_ggml and
 * logits_gemm_ggml, a bf16 one by embed_lookup and logits_gemm. Nothing reads an E4M3 or int8 code
 * pair, so the activations are their bf16 planes alone: the norms are plain `rmsnorm`, the SwiGLU
 * product `silu_mul` into the bf16 plane.
 *
 * Not served: an embedding or reranking GGUF of this architecture (qwen3.pooling_type, refused by
 * name), Qwen3 MoE (llama.cpp's qwen3moe, another architecture), and speculation. A llama.cpp float
 * file (file type 0, 1 or 32) carries no quantisation descriptor, so the key ("qwen3", "") selects
 * arch/qwen3_embed, which refuses it.
 */
#include <cstring>
#include <vector>

#include <arch/rad_arch.h>
#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_mlp_q.h>

namespace qwen3 {

using namespace rad::arch;

struct Layer {
    AttnQ attn;
    MlpQ  mlp;
};

struct Model {
    Names   nm{""};
    Geom    g{};
    int64_t n_rot = 0;
    bool    tied = false;
    bool    fused_qkv = false;

    rad_kvgroup kv_full = 0;

    rad_buf b_x = 0, b_hout = 0, b_logits = 0;
    rad_buf b_qkv = 0, b_q = 0, b_k = 0, b_gate_up = 0;
    ActQ    a_h{}, a_attn{}, a_ffn{};

    rad_weight w_tok = 0, w_out_norm = 0, w_lm_head = 0;
    /* The GGUF block type the token table and the head are stored in (ggml_type_of), read by
     * embed_lookup_ggml and logits_gemm_ggml; null for a bf16 one. */
    const char* tok_ggml = nullptr;
    const char* head_ggml = nullptr;
    rad_op op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_gather = 0, op_logits = 0;

    std::vector<Layer> layers;
};

static Model g_model[MAX_SLOTS];

/* The selection key is the file type, but a checkpoint routed here by `--arch` is checked anyway,
 * so a plugin handed the wrong one says which half disagrees rather than fail at a name map. */
static int check_format(const RadModelMeta* meta) {
    const char* q = meta->quant ? meta->quant : "";
    if (std::strncmp(q, "gguf_ftype_", 11) != 0 || !rad_meta_geti(meta, "gguf_source", 0)) {
        fprintf(stderr, "radiance: qwen3 serves a llama.cpp GGUF from its blocks, and this "
                        "checkpoint declares quantisation '%s'%s\n",
                q, rad_meta_geti(meta, "gguf_source", 0) ? "" : " and is not a GGUF");
        return RAD_E_UNSUPPORTED;
    }
    if (meta->n_expert > 0) {
        fprintf(stderr, "radiance: qwen3 has no routed feed-forward and this checkpoint declares "
                        "%lld experts (llama.cpp's Qwen3 MoE is qwen3moe)\n",
                (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }
    if (const char* p = rad_meta_gets(meta, "qwen3.pooling_type", nullptr)) {
        fprintf(stderr, "radiance: qwen3: this GGUF states qwen3.pooling_type %s, an embedding or "
                        "reranking model; this plugin generates text\n", p);
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* A vocabulary edge's stored form: its GGUF block type in `*ggml` (null for bf16), and the weight
 * declared at its codes' dtype, row-sharded with the vocabulary. A block's values run along
 * n_embd, so a row is whole blocks and the vocabulary's row split is unchanged. */
static rad_weight decl_vocab_edge(RadBuilder* b, const Geom& g, const char* name,
                                  const char** ggml) {
    RadEncoding e{};
    int64_t blk = 0;
    *ggml = weight_enc(b, name, &e) ? ggml_type_of(e, &blk) : nullptr;
    /* An F16 or F32 file's table: stored bf16 by a cast rule rad-convert names in its plan (the
     * loader would round an f32 one silently, and does not read an f16 one). */
    if (!*ggml && weight_enc(b, name, &e) && rad_enc_is(&e, "plain") && e.n_planes == 1 &&
        (e.plane[0].dtype == RAD_F16 || e.plane[0].dtype == RAD_F32)) {
        rad_decl_dtype_wanted(b, name, RAD_BF16);
        return 0;
    }
    if (*ggml && g.n_embd % blk) {
        fprintf(stderr, "radiance: qwen3: %s is GGUF %s, whose blocks do not divide n_embd %lld\n",
                name, *ggml, (long long)g.n_embd);
        return 0;
    }
    return decl_w(b, name, *ggml ? ggml_codes_dtype(e) : (uint32_t)RAD_BF16,
                  {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(check_format(meta));
    /* "bf16" is the activation dtype: everything but the block GEMMs' weights runs at it. */
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));

    Geom&  g  = m.g;
    Names& nm = m.nm;
    m.tied      = rad_meta_geti(meta, "tie_word_embeddings", 0) != 0;
    m.fused_qkv = rad_meta_geti(meta, "gguf_fused_qkv", 0) != 0;

    /* The whole head rotates (the reader refuses a narrower rope.dimension_count), NeoX-style
     * (AttnQ's mode), with YaRN where the file names it. */
    m.n_rot = g.head_dim;
    if (m.n_rot <= 0 || (m.n_rot & 1)) {
        fprintf(stderr, "radiance: qwen3: head_dim %lld is not an even rotary width\n",
                (long long)g.head_dim);
        return RAD_E_INVAL;
    }
    RAD_ARCH_TRY(yarn_from(g, meta, "", m.n_rot));

    /* ---- the KV cache. One group: every layer is full attention. */
    RadKVGroupDecl fd{};
    fd.kind      = RAD_KV_FULL;
    fd.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
    fd.n_head_kv = g.n_head_kv;
    fd.head_dim  = g.head_dim;
    m.kv_full = rad_decl_kv_group(b, nm.f("kv_attn"), &fd);
    if (!m.kv_full) return RAD_E_INVAL;
    g.kv_dtype = rad_dtype_name(fd.dtype);

    /* ---- activations: bf16 planes only (no code pair is read by any linear). */
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
    m.b_x       = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.a_h.x     = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_qkv     = decl_b(b, nm.f("attn_qkv"), g.act_dtype, {g.max_tok, q_dim + 2 * kv_dim});
    m.b_q       = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, q_dim});
    m.b_k       = decl_b(b, nm.f("attn_k"),   g.act_dtype, {g.max_tok, kv_dim});
    m.a_attn.x  = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, q_dim});
    m.b_gate_up = decl_b(b, nm.f("gate_up"),  g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.a_ffn.x   = decl_b(b, nm.f("ffn"),      g.act_dtype, {g.max_tok, g.n_ff});
    m.b_hout    = decl_b(b, nm.f("h_out"),    g.act_dtype, {g.max_logit_rows, g.n_embd});
    m.b_logits  = decl_b(b, nm.f("logits"),   RAD_F32,     {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- the vocabulary edges. The name maps come first: they are how the checkpoint is asked
     * for each weight's encoding. A tied head reads the token table. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("token_embd.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("output_norm.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"),
                          nm.ckpt(m.tied ? "token_embd.weight" : "output.weight")));
    m.w_tok = decl_vocab_edge(b, g, nm.f("token_embd.weight"), &m.tok_ggml);
    m.w_lm_head = decl_vocab_edge(b, g, nm.f("output.weight"), &m.head_ggml);
    if (!m.w_tok || !m.w_lm_head) return RAD_E_INVAL;
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());

    m.op_embed = m.tok_ggml
        ? rw(b, RAD_OP(b, "embed_lookup_ggml",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                            RAD_INT("n_vocab", g.n_vocab), RAD_STR("type", m.tok_ggml),
                            RAD_STR("dtype", g.dtype), RAD_INT("vocab_offset", g.vocab_off)),
                 RAD_WEIGHTS(m.w_tok)),
             {}, {m.b_x})
        : rw(b, RAD_OP(b, "embed_lookup",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                            RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                            RAD_INT("vocab_offset", g.vocab_off)),
                 RAD_WEIGHTS(m.w_tok)),
             {}, {m.b_x});
    /* Always exact: each token's embedding comes from one rank and the others contribute zero. */
    if (g.world > 1) m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);

    AttnQ::Wire aw{};
    aw.x = m.b_x; aw.h = m.a_h; aw.qkv = m.b_qkv; aw.q = m.b_q; aw.k = m.b_k; aw.attn = m.a_attn;
    MlpQ::Wire mw{};
    mw.x = m.b_x; mw.h = m.a_h; mw.gate_up = m.b_gate_up; mw.ffn = m.a_ffn;

    m.layers.resize((size_t)g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        const long long ll = (long long)l;

        /* q | k | v as one projection: the three tensors' rows in order, or a fused file's
         * attn_qkv read whole (mapped here, so AttnQ does not map the three). */
        AttnQ::Src as{};
        as.norm   = nm.ckpt("blk.%lld.attn_norm.weight", ll);
        as.q      = nm.ckpt("blk.%lld.attn_q.weight", ll);
        as.k      = nm.ckpt("blk.%lld.attn_k.weight", ll);
        as.v      = nm.ckpt("blk.%lld.attn_v.weight", ll);
        as.o      = nm.ckpt("blk.%lld.attn_output.weight", ll);
        as.q_norm = nm.ckpt("blk.%lld.attn_q_norm.weight", ll);
        as.k_norm = nm.ckpt("blk.%lld.attn_k_norm.weight", ll);
        if (m.fused_qkv)
            RAD_ARCH_TRY(lay.attn.qkv.probe(b, nm, g, nm.f("blk.%lld.attn_qkv", ll),
                                            { nm.ckpt("blk.%lld.attn_qkv.weight", ll) }));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_full));
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv_full, m.n_rot, aw, as,
                                      false, true, kArNone, false));

        MlpQ::Src ms{};
        ms.norm = nm.ckpt("blk.%lld.ffn_norm.weight", ll);
        ms.gate = nm.ckpt("blk.%lld.ffn_gate.weight", ll);
        ms.up   = nm.ckpt("blk.%lld.ffn_up.weight", ll);
        ms.down = nm.ckpt("blk.%lld.ffn_down.weight", ll);
        /* The product in its bf16 plane, which the down projection reads. */
        lay.mlp.gq_ffn.silu_only = true;
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms, false, true, kArNone, false));
    }

    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.a_h.x});
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {m.a_h.x}, {m.b_hout});
    m.op_logits = m.head_ggml
        ? rw(b, RAD_OP(b, "logits_gemm_ggml",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                            RAD_INT("n_embd", g.n_embd), RAD_STR("type", m.head_ggml),
                            RAD_STR("dtype", g.dtype)),
                 RAD_WEIGHTS(m.w_lm_head)),
             {m.b_hout}, {m.b_logits})
        : rw(b, RAD_OP(b, "logits_gemm",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                            RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                 RAD_WEIGHTS(m.w_lm_head)),
             {m.b_hout}, {m.b_logits});

    rad_note(b, "Qwen3 from a llama.cpp GGUF, rank %d/%d: %lld full-attention layers, n_head=%lld "
                "n_head_kv=%lld head_dim=%lld, per-head q/k norms, NeoX rotary over the whole "
                "head%s, n_ff=%lld, vocab=[%lld,%lld)",
             g.rank, g.world, (long long)g.n_layer, (long long)g.n_head, (long long)g.n_head_kv,
             (long long)g.head_dim, g.yarn.factor != 0.0f ? " with static YaRN" : "",
             (long long)g.n_ff, (long long)g.vocab_off, (long long)(g.vocab_off + g.n_vocab));
    rad_note(b, "every linear read from the file's blocks by gemm_nt_ggml%s; the token table %s, "
                "the head %s%s; norms as stored (wadd 0)",
             m.fused_qkv ? " (q|k|v the file's fused attn_qkv)" : "",
             m.tok_ggml ? m.tok_ggml : "bf16", m.head_ggml ? m.head_ggml : "bf16",
             m.tied ? " (tied: the token table)" : "");
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    if (batch->draft_pass) {
        rad_step_fail(c, "qwen3 has no drafter");
        return;
    }
    const int64_t T = batch->n_tok;
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    if (m.op_embed_ar)
        RAD_ISSUE_N(c, m.op_embed_ar, T * m.g.n_embd, brows(m.b_x, T), RAD_NONE);
    for (const Layer& lay : m.layers) {
        lay.attn.step(c, batch);
        lay.mlp.step(c, batch);
    }
    RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.a_h.x, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.a_h.x, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out, brows(m.b_hout, batch->n_out),
                    RAD_W(m.w_lm_head), brows(m.b_logits, batch->n_out));
    }
}

/* No draft head: a GGUF of this architecture carries none. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth = 0;
    return RAD_OK;
}

}  /* namespace qwen3 */

#ifndef RAD_ARCH_NO_EXPORTS
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(qwen3)
/* general.file_type names only the quantiser's base type; each weight is served by the encoding
 * it is stored in. 40 is Q1_0 (prism-ml's Bonsai); 7, 15, 17 and 18 are llama.cpp's Q8_0, Q4_K_M,
 * Q5_K_M and Q6_K, and 41 is Q2_0, whose block types the ggml ops read as well. */
RAD_ARCH_PLUGIN_CLAIMS(qwen3, "0.1.0",
                       "Qwen3 dense text generation from a llama.cpp GGUF, its blocks as stored "
                       "(prism-ml's 1-bit Bonsai among them)",
                       { "qwen3", "gguf_ftype_40", RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "qwen3", "gguf_ftype_7",  RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "qwen3", "gguf_ftype_15", RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "qwen3", "gguf_ftype_17", RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "qwen3", "gguf_ftype_18", RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "qwen3", "gguf_ftype_41", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
#endif
