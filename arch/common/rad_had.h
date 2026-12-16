/* rad_had.h -- prism-ml's Walsh-Hadamard basis, served by rotating the activation (the Ternary
 * Bonsai GGUFs; abi/rad_encoding.h "hadN", docs/OPS.md `had_rotate`).
 *
 * A weight stored rotated holds W_f = W . D . H: D the +-1 signs of its input width (its encoding's
 * TABLE "t.signs"), H the orthonormal Sylvester Hadamard over `block` columns (512 in the v2
 * files, 1024 in v1). H H = I and D D = I, so W x = W_f (H (D x)): its linear reads the stored
 * planes as they are, over its input rotated by had_rotate -- the signs first, then H. A table
 * whose rows are stored so (the token embedding; llama.cpp's inverse_weight_names) holds
 * z = h . D . H for the row h, the same v = w . T, so a row looked up from it is rotated back,
 * h = D (H z): had_rotate with `inverse` after the lookup. A tied head (v2: the token embedding is
 * the head) reads that table as a linear: had_rotate on the hidden rows before logits_gemm_ggml.
 *
 * llama.cpp (a9d27ac69, #29600): src/llama-model.cpp load_hparams_hadamard / load_tensors_hadamard
 * (the metadata, the H and sign tensors), src/llama-graph.cpp build_hadamard_input (signs, then H,
 * before every folded matmul) and build_inp_embd's build_tok (H, then the signs, after the lookup),
 * src/llama-impl.h llama_mul_mat_hadamard (H as a [block x block] matmul).
 *
 * The rotation is a launch of its own for now, one a linear (q, k and v each rotate the same input);
 * folding it into the op that produces each input comes later. Refused, each with its reason:
 *   - tensor parallelism (world > 1): a rotation block would straddle a slice of the input, and the
 *     sign table has no slice of its own (llama.cpp refuses LLAMA_SPLIT_MODE_TENSOR, 28148b5f0);
 *   - a column-sliced input (a linear reading part of a wider row), for the same reason;
 *   - a runtime LoRA adapter on a rotated weight: its delta would meet the rotated input;
 *   - a calibration run (RADIANCE_CALIB_DIR): the Hessian tap would see the unrotated input of a
 *     weight that is not in that basis.
 */
#pragma once
#include "rad_arch.h"
#include "rad_ggml.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace rad::arch {

/* The block N of a weight stored as GGUF blocks under "hadN" (rad_ggml.h ggml_type_of), 0 for one
 * that is not rotated or not GGUF blocks. */
inline int64_t had_block_of(const RadEncoding& e) {
    int64_t n = 0;
    return ggml_type_of(e, nullptr, &n) ? n : 0;
}

/* A rotated weight's own planes, as a view's `planes`: every role but the transform's tables, in
 * order ("codes,scale"), the selection the GGUF block ops' layouts check (gg_check). Interned in
 * `nm`. */
inline const char* had_type_planes(Names& nm, const RadEncoding& e) {
    char buf[RAD_ENC_MAX_PLANES * (RAD_ENC_STR + 1) + 1] = { 0 };
    size_t at = 0;
    for (int i = 0; i < e.n_planes && i < RAD_ENC_MAX_PLANES; ++i) {
        if (!std::strncmp(e.plane[i].role, "t.", 2)) continue;
        const int w = std::snprintf(buf + at, sizeof buf - at, "%s%.*s", at ? "," : "",
                                    (int)RAD_ENC_STR, e.plane[i].role);
        if (w > 0) at += (size_t)w;
    }
    return nm.ckpt("%s", buf);
}

/* RAD_OK when a weight stored rotated (`block` wide) can be served in this build of the model;
 * otherwise the refusal, said once with its reason. `src` are its checkpoint names (for the LoRA
 * check), `col` whether its input is a column slice of a wider row. */
inline int had_refuse(RadBuilder* b, const Geom& g, const char* weight, int64_t block,
                      std::initializer_list<const char*> src, bool col) {
    const char* why = nullptr;
    if (g.world > 1)
        why = "whose rotation blocks and sign table have no tensor-parallel slice; serve it with "
              "world_size 1 (llama.cpp refuses -sm tensor for it too)";
    else if (col)
        why = "and this linear reads its input as a column slice of a wider row, which a rotation "
              "block would straddle";
    else if (calib_dir())
        why = "and a calibration run (RADIANCE_CALIB_DIR) would tap its input outside that basis; "
              "calibrate a model that is not stored rotated";
    for (const char* s : src)
        if (!why && s && rad_lora_source_targeted(b, s))
            why = "and a runtime LoRA adapter targets it, whose delta would read the rotated input; "
                  "merge the adapter into a checkpoint that is not stored rotated";
    if (!why) return RAD_OK;
    fprintf(stderr, "radiance: '%s' is stored in a Walsh-Hadamard basis (had%lld), %s\n", weight,
            (long long)block, why);
    return RAD_E_UNSUPPORTED;
}

/* For a plugin whose model holds a rotated weight, once at declare: the build context's own
 * refusals, which a linear cannot see -- a calibration run asked for through RadBuildCtx::calib_dir
 * (rad_calib_full.h), and more than one rank. `model` names it in the message. */
inline int had_refuse_build(const RadBuildCtx* ctx, const char* model) {
    const char* why = nullptr;
    if (ctx && ctx->calib_dir && *ctx->calib_dir)
        why = "a calibration run would tap its activations outside that basis";
    else if (ctx && ctx->world_size > 1)
        why = "its rotation blocks and sign tables have no tensor-parallel slice; serve it with "
              "world_size 1";
    if (!why) return RAD_OK;
    fprintf(stderr, "radiance: %s stores weights in a Walsh-Hadamard basis, and %s\n", model, why);
    return RAD_E_UNSUPPORTED;
}

/* One had_rotate: rows of an activation [rows, K] by the transform of the weight stored as
 * `weight`, its sign table (when the encoding has one) declared as a view of that weight. */
struct HadRotate {
    rad_weight signs = 0;     /* the weight's "t.signs", i8 [1, K]; 0 without one (all +1) */
    rad_op     op = 0;
    rad_buf    y = 0;         /* the rotated rows: a buffer of its own [max_rows, K], or x */
    int64_t    K = 0, block = 0;
    bool       inverse = false;
    bool       in_place = false;

    /* Declares the rotation for the weight `weight` (its declared name, encoding `e`: GGUF blocks
     * under "hadN") over `x` [max_rows, K] at g.dtype. Into `out` when given (`out` == `x` rotates
     * in place, as the embedding's inverse does), else into a buffer of its own named `name` (a
     * declared name, already scoped). The sign view is named `name`.signs. */
    int declare(RadBuilder* b, Names& nm, const Geom& g, const char* name, const char* weight,
                const RadEncoding& e, int64_t k, int64_t max_rows, bool inv, int access,
                RadWeightGroup grp, rad_buf x, rad_buf out = 0) {
        block = had_block_of(e);
        K = k;
        inverse = inv;
        if (block <= 0 || K <= 0 || K % block || max_rows <= 0 || !x) {
            fprintf(stderr, "radiance: '%s' is not GGUF blocks under a Walsh-Hadamard transform "
                            "whose block divides its %lld columns\n", weight, (long long)K);
            return RAD_E_INVAL;
        }
        const RadEncPlane* sp = rad_enc_plane(&e, "t.signs");
        if (sp && sp->extent[1] != K) {
            fprintf(stderr, "radiance: '%s' has %lld signs for %lld columns\n", weight,
                    (long long)sp->extent[1], (long long)K);
            return RAD_E_SHAPE;
        }
        signs = sp ? decl_view(b, nm.ckpt("%s.signs", name), weight, "t.signs", RAD_I8, { 1, K },
                               access, RAD_SHARD_NONE, grp)
                   : 0;
        if (sp && !signs) return RAD_E_INVAL;
        return declare_op(b, g, name, max_rows, x, out);
    }

    /* The rotation `src` declares (its sign view, block, width and direction) over another `x`,
     * for a second reader of the same weight: a draft head's lookup from the trunk's table, or its
     * logits through the trunk's head. The weight's sign view is not declared again. Into `out`
     * when given (in place when it is `x`), else a buffer of its own named `name`. Declares nothing
     * (op 0) where `src` declared nothing. */
    int declare_as(RadBuilder* b, const Geom& g, const HadRotate& src, const char* name,
                   int64_t max_rows, rad_buf x, rad_buf out = 0) {
        *this = HadRotate{};
        if (!src.op) return RAD_OK;
        signs = src.signs;
        K = src.K;
        block = src.block;
        inverse = src.inverse;
        if (max_rows <= 0 || !x) return RAD_E_INVAL;
        return declare_op(b, g, name, max_rows, x, out);
    }

    /* The had_rotate op over `x` with the fields set (signs, K, block, inverse): into `out` when
     * given, else a buffer of its own named `name`. */
    int declare_op(RadBuilder* b, const Geom& g, const char* name, int64_t max_rows, rad_buf x,
                   rad_buf out) {
        in_place = out && out == x;
        const uint32_t dt = rad_dtype_parse(g.dtype);
        y = out ? out : decl_b(b, name, dt == RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt,
                               { max_rows, K });
        if (!y) return RAD_E_INVAL;
        const RadParam ps[] = { RAD_RANGE("M", 1, max_rows), RAD_INT("n", K),
                                RAD_INT("block", block), RAD_INT("inverse", inverse ? 1 : 0),
                                RAD_STR("dtype", g.dtype) };
        const rad_weight ws[] = { signs };
        op = rw(b, rad_decl_op(b, "had_rotate", ps, (int)(sizeof ps / sizeof ps[0]),
                               signs ? ws : nullptr, signs ? 1 : 0),
                { x }, { y });
        return op ? RAD_OK : RAD_E_INVAL;
    }

    /* Rows [r0, r0 + rows) of `x`: into the same rows when in place, else into rows [0, rows) of
     * the buffer of its own (which lives only until the reader that follows). */
    void step(RadCtx* c, rad_buf x, int64_t r0, int64_t rows) const {
        if (!op || rows <= 0) return;
        RAD_ISSUE_N(c, op, rows, brow_slice(x, r0, rows, K),
                    signs ? RAD_W(signs) : RAD_NONE,
                    brow_slice(y, in_place ? r0 : 0, rows, K));
    }
};

/* ================================================================== the vocabulary edges
 *
 * For a model plugin (the qwen35 GGUF path) whose token table or head may be stored rotated. Each
 * reads the weight's encoding, so the same code serves a file that is not rotated: had_block_of
 * gives 0 and nothing is declared. */

/* Declares a vocabulary weight stored as GGUF blocks (`name`, encoding `e`, [n_vocab, n_embd]) as
 * the view embed_lookup_ggml and logits_gemm_ggml read: its type's planes, without a sign table a
 * "hadN" one carries (a plain decl_w would select that table too, and the ops' layouts refuse it).
 * Every other encoding is declared as decl_w declares it, with `dtype`. */
inline rad_weight had_decl_vocab(RadBuilder* b, Names& nm, const char* name, const RadEncoding& e,
                                 uint32_t dtype, std::initializer_list<int64_t> shape, int access,
                                 int shard, RadWeightGroup grp) {
    if (had_block_of(e) <= 0) return decl_w(b, name, dtype, shape, access, shard, grp);
    return decl_view(b, name, nullptr, had_type_planes(nm, e), ggml_codes_dtype(e), shape,
                     access, shard, grp);
}

/* After embed_lookup_ggml from a table stored rotated (`table`, its encoding `e`): had_rotate
 * with `inverse` over the looked-up rows `x` [max_rows, n_embd] in place, h = D (H z). Declares
 * nothing (op 0) for a table that is not rotated. Declare after the lookup; issue with
 * had_embed_step after it (and after any all-reduce of its rows). */
inline int had_embed_declare(RadBuilder* b, Names& nm, const Geom& g, const char* table,
                             const RadEncoding& e, int64_t max_rows, rad_buf x, HadRotate* out) {
    *out = HadRotate{};
    const int64_t n = had_block_of(e);
    if (n <= 0) return RAD_OK;
    RAD_ARCH_TRY(had_refuse(b, g, table, n, {}, false));
    return out->declare(b, nm, g, nm.ckpt("%s.had_inv", table), table, e, g.n_embd, max_rows, true,
                        RAD_ACCESS_VOCAB, grp_model(), x, x);
}
inline void had_embed_step(RadCtx* c, const HadRotate& h, rad_buf x, int64_t rows) {
    h.step(c, x, 0, rows);
}

/* Before logits_gemm_ggml over a head stored rotated (`head`, its encoding `e`: v1's output.weight,
 * or v2's token table read as the tied head): had_rotate over the hidden rows `hidden`
 * [max_rows, n_embd] into a buffer of its own, out->y, which logits_gemm_ggml reads in place of
 * `hidden`. Declares nothing (op 0, out->y = hidden) for a head that is not rotated. Declare the
 * rotation before the logits op; issue with had_head_step just before it. */
inline int had_head_declare(RadBuilder* b, Names& nm, const Geom& g, const char* head,
                            const RadEncoding& e, int64_t max_rows, rad_buf hidden,
                            HadRotate* out) {
    *out = HadRotate{};
    out->y = hidden;
    const int64_t n = had_block_of(e);
    if (n <= 0) return RAD_OK;
    RAD_ARCH_TRY(had_refuse(b, g, head, n, {}, false));
    return out->declare(b, nm, g, nm.ckpt("%s.had_x", head), head, e, g.n_embd, max_rows, false,
                        RAD_ACCESS_VOCAB, grp_model(), hidden);
}
inline void had_head_step(RadCtx* c, const HadRotate& h, rad_buf hidden, int64_t rows) {
    h.step(c, hidden, 0, rows);
}

}  // namespace rad::arch
