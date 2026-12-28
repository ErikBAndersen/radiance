/* clef.cpp -- Cloudflare's clef and clef-flash decision models (BF16, block FP8, and rotated int8
 * w8a8 in one multi-claim plugin): the Qwen3.5 trunk with ClefHead on the card
 * (arch/clef/rad_block_clef.h), served on /v1/systemone. */
#define RAD_ARCH_NO_EXPORTS 1
#include "../qwen35_bf16/qwen35_bf16.cpp"
#define QWEN35_NS      qwen35_clef_fp8
#define QWEN35_ARCH_ID "clef"
#include "../qwen35_fp8/qwen35_fp8.cpp"
#undef QWEN35_MOE
#undef QWEN35_W8A8
#undef QWEN35_NS
#undef QWEN35_ARCH_ID
#define QWEN35_W8A8    1
#define QWEN35_NS      qwen35_clef_w8a8
#define QWEN35_ARCH_ID "clef"
#include "../qwen35_fp8/qwen35_fp8.cpp"
#undef RAD_ARCH_NO_EXPORTS

#include "rad_block_clef.h"

#include <cstdio>
#include <cstring>

namespace clef {

using namespace rad::arch;

enum Variant { VAR_BF16 = 0, VAR_FP8 = 1, VAR_W8A8 = 2 };

static ClefHead g_head[MAX_SLOTS];
static int      g_variant[MAX_SLOTS];

static int pick(const RadModelMeta* meta) {
    if (meta && meta->quant) {
        if (std::strcmp(meta->quant, "fp8_e4m3") == 0)     return VAR_FP8;
        if (std::strcmp(meta->quant, "w8a8_fwht128") == 0) return VAR_W8A8;
    }
    return VAR_BF16;
}

template <class ModelT, class DeclareFn>
static int declare_one(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                       int slot, ClefHead& h, ModelT* models, DeclareFn&& decl_trunk) {
    RAD_ARCH_TRY(decl_trunk(b, meta, ctx));
    ModelT& m = models[slot];
    m.op_logits_fill = clef_logits_fill(b, m.g, m.b_logits);
    if (!m.op_logits_fill) return RAD_E_INVAL;
    return h.declare(b, meta, ctx, m.nm, m.g, m.a_h.x, m.b_logits, m.w_lm_head, m.kv_full,
                     (int)m.g.n_layer + 256);
}

template <class ModelT, class StepFn>
static void step_one(RadCtx* c, const RadBatch* batch, int slot, ClefHead& h, ModelT* models,
                     StepFn&& step_trunk) {
    step_trunk(c, batch);
    if (batch->enc || batch->draft_pass != 0) return;
    ModelT& m = models[slot];
    h.step_tokens(c, batch, m.a_h.x);
    if (batch->n_out > 0) h.step_heads(c, batch, m.b_logits, m.w_lm_head);
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    const int slot = rad_build_slot(ctx);
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS)
        return RAD_E_INVAL;
    if (!ClefHead::present(meta)) {
        std::fprintf(stderr, "radiance: clef serves a container converted with "
                             "--set decision.type=clef and the head added (--add "
                             "joint_head.safetensors); this one declares no decision model\n");
        return RAD_E_INVAL;
    }
    const int v = pick(meta);
    g_variant[slot] = v;
    ClefHead& h = g_head[slot];
    h = ClefHead{};
    if (v == VAR_FP8)
        return declare_one(b, meta, ctx, slot, h, qwen35_clef_fp8::g_model, qwen35_clef_fp8::declare);
    if (v == VAR_W8A8)
        return declare_one(b, meta, ctx, slot, h, qwen35_clef_w8a8::g_model, qwen35_clef_w8a8::declare);
    return declare_one(b, meta, ctx, slot, h, qwen35_bf16::g_model, qwen35_bf16::declare);
}

static void step(RadCtx* c, const RadBatch* batch) {
    const int slot = rad_slot(c);
    ClefHead& h = g_head[slot];
    if (g_variant[slot] == VAR_FP8) {
        step_one(c, batch, slot, h, qwen35_clef_fp8::g_model, qwen35_clef_fp8::step);
        return;
    }
    if (g_variant[slot] == VAR_W8A8) {
        step_one(c, batch, slot, h, qwen35_clef_w8a8::g_model, qwen35_clef_w8a8::step);
        return;
    }
    step_one(c, batch, slot, h, qwen35_bf16::g_model, qwen35_bf16::step);
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    switch (pick(meta)) {
    case VAR_FP8:  RAD_ARCH_TRY(qwen35_clef_fp8::probe(meta, out)); break;
    case VAR_W8A8: RAD_ARCH_TRY(qwen35_clef_w8a8::probe(meta, out)); break;
    default:       RAD_ARCH_TRY(qwen35_bf16::probe(meta, out)); break;
    }
    /* A decision model runs no drafter, tree verify, or control vectors. */
    out->draft_depth = 0;
    out->draft_depth_fixed = 0;
    out->tree_pays = 0;
    out->control_vector_ok = 0;
    return RAD_OK;
}

}  /* namespace clef */

RAD_ARCH_PROBE(clef)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN_CLAIMS(clef, "0.1.0",
                       "Cloudflare's clef / clef-flash (9B, 27B): Qwen3.5 trunk "
                       "(bf16, fp8, or w8a8 fwht128) with the joint schema head on the card "
                       "for /v1/systemone",
                       { "clef", "",             0,                         0 },
                       { "clef", "fp8_e4m3",     0,                         0 },
                       { "clef", "w8a8_fwht128", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
