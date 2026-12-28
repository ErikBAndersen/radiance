/* ben2 -- BEN2 Base (PramaLLC/BEN2): a picture to the matte of its subject, with the hair and fine
 * edges U^2-Net loses. An image filter (abi/rad_builder.h, rad_declare_image_filter) that reads the
 * picture whole: the core resizes it to `side` x `side` (RAD_FILTER_INPUT_RESIZE), one pass writes
 * the matte, and the core stretches it to 0..1 and resizes it back
 * (RAD_FILTER_OUTPUT_MASK_STRETCH), as BEN2's postprocess_image does.
 *
 * ============================== THE MODEL ==============================
 *
 * As rad-convert's importer writes it (core/format/checkpoint.cpp, open_ben2), under ben2.:
 *
 *   views      the picture's four quadrants and the whole of it at half size, five views of
 *              side / 2, run through the encoder and the decoder as one batch, in that order
 *   backbone   Swin (12 x 12 windows in the release): 4 x 4 patches and a LayerNorm (f0), then four
 *              stages of blocks, each stage's output LayerNormed (f1..f4), patches merged between
 *   output1..5 a 3x3 convolution of f0..f4 to `dim` channels, InstanceNorm, GELU ("cbr")
 *   mclm       (multifieldcrossatt) at the coarsest level: the whole view attends over the
 *              quadrants joined and pooled three ways, then each quadrant over its part of that
 *   mcrm       (dec_blk4..1) at each level above: the quadrants gated by the whole view's saliency,
 *              each attending over its part of the whole view pooled three ways, then the quadrants
 *              joined and added back to the whole view; a cbr (conv4..1) after each
 *   head       the quadrants joined plus the whole view, insmask_head, then two nearest x2
 *              upsamplings with a cbr, each over the sum with `shallow` (a 3x3 convolution of the
 *              picture) resized, and a 3x3 convolution to the matte's logit
 *
 * The sideout heads are training-only and not converted.
 *
 * ============================== THE PASS ==============================
 *
 * A batch is one dense bf16 buffer, a view after a view, channels innermost. Swin's padding to whole
 * windows is explicit: the padded tokens are keys and values of the softmax there. InstanceNorm is
 * group_norm at a group a channel, `dim` channels an op (the device kernel takes 256 groups). An
 * average pool by 2 is resize_bilinear to half the size, which samples between the pixels.
 *
 * The declaration walks the network once and records each op with its operands, in order; a pass
 * replays the list.
 */
#include <arch/rad_arch.h>

#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace ben2 {

using namespace rad::arch;

enum { kStages = 4, kQuads = 4, kViews = 5, kInts = 256, kGnStats = 2 + 3 * 1024 };

/* An operand: a dense view `off` elements into a buffer, a strided slice of a buffer at its declared
 * width, the pass's pixels, a weight, or none. */
struct Opd {
    enum Kind { Dense, Slice, Pixels, Weight, None } kind = None;
    rad_buf    b = 0;
    rad_weight w = 0;
    uint32_t   dt = RAD_BF16;
    int64_t    off = 0, rows = 0, cols = 0;
};
struct Call {
    rad_op           op = 0;
    int64_t          n = 0;
    std::vector<Opd> o;
};

struct Model {
    Names   nm{""};
    int64_t side = 1024, embed = 128, window = 12, dim = 128, head = 384;
    int64_t depth[kStages] = {}, heads[kStages] = {};
    rad_buf b_out = 0;
    std::vector<Call> calls;
};

static Model g_model[RAD_MAX_SLOTS];

/* ================================================================== operands */
static Opd view(Opd::Kind kind, rad_buf b, int64_t off, int64_t rows, int64_t cols,
                uint32_t dt = RAD_BF16) {
    Opd o;
    o.kind = kind;
    o.b = b;
    o.dt = dt;
    o.off = off;
    o.rows = rows;
    o.cols = cols;
    return o;
}
static Opd dense(rad_buf b, int64_t off, int64_t rows, int64_t cols) {
    return view(Opd::Dense, b, off, rows, cols);
}
static Opd slice(rad_buf b, int64_t off, int64_t rows, int64_t cols) {
    return view(Opd::Slice, b, off, rows, cols);
}
static Opd wgt(rad_weight w) {
    Opd o;
    o.kind = Opd::Weight;
    o.w = w;
    return o;
}
static Opd none() { return Opd{}; }

/* ================================================================== declare */
/* The network's ops, declared and recorded. A handle the core refuses clears `ok`; the core has
 * said why. */
struct Net {
    RadBuilder* b;
    Model&      m;
    bool        ok = true;
    int         n_buf = 0;
    rad_buf     ints = 0, stats = 0;
    int64_t     n_ints = 0;
    std::map<std::string, rad_weight>           weights;
    std::map<std::vector<int64_t>, int64_t>     tables;

    Net(RadBuilder* b_, Model& m_) : b(b_), m(m_) {
        ints = decl_b(b, m.nm.f("ints"), RAD_I32, { kInts }, RAD_BUF_PERSIST);
        stats = decl_b(b, m.nm.f("gn_stats"), RAD_F32, { m.dim * kGnStats });
    }
    rad_buf buf(int64_t rows, int64_t cols) {
        return decl_b(b, m.nm.f("t%d", n_buf++), RAD_BF16, { rows, cols });
    }
    rad_weight weight(const std::string& name, std::initializer_list<int64_t> shape,
                      uint32_t dt = RAD_BF16) {
        rad_weight& w = weights[name];
        if (!w)
            w = wcopy(b, m.nm.f("ben2.%s", name.c_str()), m.nm.ckpt("ben2.%s", name.c_str()), dt,
                      shape, 0);
        ok = ok && w;
        return w;
    }
    /* `op` over `n` rows, its output last (group_norm's statistics, before it, are written too).
     * Issued again right after, it must name the same buffers. */
    void emit(rad_op op, int64_t n, std::vector<Opd> o) {
        ok = ok && op;
        if (!op) return;
        if (m.calls.empty() || m.calls.back().op != op) {
            std::vector<rad_buf> in, out{ o.back().b };
            for (size_t i = 0; i + 1 < o.size(); ++i)
                if (o[i].b) (o[i].b == stats ? out : in).push_back(o[i].b);
            rad_op_reads(b, op, in.data(), (int)in.size());
            rad_op_writes(b, op, out.data(), (int)out.size());
        }
        m.calls.push_back(Call{ op, n, std::move(o) });
    }

    /* A constant i32 table (a resize's geometry, an attention's row bounds), written once a pass
     * by int_affine as mul 0, add the value. */
    Opd table(const std::vector<int64_t>& v) {
        const auto [it, fresh] = tables.emplace(v, n_ints);
        const int64_t n = (int64_t)v.size();
        const Opd o = view(Opd::Slice, ints, it->second, n, 0, RAD_I32);
        if (!fresh) return o;
        n_ints += n;
        ok = ok && n_ints <= kInts;
        std::string src, mul, add;
        for (size_t j = 0; j < v.size(); ++j) {
            if (j) { src += ' '; mul += ' '; add += ' '; }
            src += "-1";
            mul += "0";
            add += std::to_string(v[j]);
        }
        emit(RAD_OP(b, "int_affine",
                    RAD_PARAMS(RAD_RANGE("M", 1, n), RAD_STR("src", src.c_str()),
                               RAD_STR("mul", mul.c_str()), RAD_STR("add", add.c_str())),
                    RAD_NOWEIGHTS),
             n, { o, o });
        return o;
    }

    rad_op rows_params(const char* op, int64_t rows, int64_t n) {
        return RAD_OP(b, op, RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                        RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS);
    }
    rad_op copy_op(int64_t rows, int64_t n) {
        return RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                            RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                      RAD_NOWEIGHTS);
    }
    /* Four views of h x h x c, `step` elements apart from `off` in `v`, to or from the quadrants of
     * the 2h x 2h image `im` (a buffer declared an image row a row). */
    void quads(rad_buf im, rad_buf v, int64_t off, int64_t step, int64_t h, int64_t c, bool join) {
        const rad_op op = copy_op(h, h * c);
        for (int64_t q = 0; q < kQuads; ++q) {
            const Opd part = slice(im, (q / 2) * h * 2 * h * c + (q % 2) * h * c, h, h * c);
            const Opd whole = dense(v, off + q * step, h, h * c);
            if (join) emit(op, h, { whole, part });
            else      emit(op, h, { part, whole });
        }
    }
    /* `t` images of h x h x c resized to H a side: torch's bilinear, align_corners False. */
    void resize(Opd x, Opd y, int64_t t, int64_t h, int64_t H, int64_t c) {
        const Opd g = table({ t, h, h, H, H });
        emit(rows_params("resize_bilinear", t * H * H, c), t * H * H, { x, g, y });
    }
    void add(int64_t rows, int64_t n, Opd x, Opd z, Opd y) {
        emit(rows_params("add", rows, n), rows, { x, z, y });
    }
    void lin(const std::string& name, int64_t rows, int64_t N, int64_t K, const char* act, Opd x,
             Opd y, Opd res = none()) {
        const rad_weight w = weight(name + ".weight", { N, K }), bias = weight(name + ".bias", { N });
        emit(RAD_OP(b, "gemm_nt_bias",
                    RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                               RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                    RAD_WEIGHTS(w, bias)),
             rows, { x, wgt(w), wgt(bias), res, y });
    }
    void norm(const std::string& name, int64_t rows, int64_t n, Opd x, Opd y) {
        const rad_weight w = weight(name + ".weight", { n }), bias = weight(name + ".bias", { n });
        emit(RAD_OP(b, "layernorm",
                    RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", 1e-5),
                               RAD_STR("dtype", "bf16")),
                    RAD_WEIGHTS(w, bias)),
             rows, { x, wgt(w), wgt(bias), y });
    }
    /* A k x k convolution of `t` views of h x h (read upsampled `up` times, nearest) from `x`,
     * `x_off` elements in, into `y`. */
    void conv(const std::string& name, int64_t t, int64_t h, int64_t cin, int64_t cout, int64_t k,
              int64_t up, rad_buf x, int64_t x_off, rad_buf y) {
        const int64_t H = h * up;
        const rad_weight w = weight(name + ".weight", { cout, cin, k, k });
        const rad_weight bias = weight(name + ".bias", { cout });
        const rad_op op = RAD_OP(b, "conv2d_nhwc",
                                 RAD_PARAMS(RAD_RANGE("M", 1, H * H), RAD_INT("cin", cin),
                                            RAD_INT("cout", cout), RAD_INT("k", k),
                                            RAD_INT("stride", 1), RAD_STR("pad", "same"),
                                            RAD_INT("up", up), RAD_STR("dtype", "bf16")),
                                 RAD_WEIGHTS(w, bias));
        for (int64_t v = 0; v < t; ++v)
            emit(op, H * H, { dense(x, x_off + v * h * h * cin, h, h * cin), wgt(w), wgt(bias),
                              dense(y, v * H * H * cout, H, H * cout) });
    }
    /* InstanceNorm (no affine) and GELU, in place, over `t` views of `rows` rows of `n`. */
    void inorm_gelu(rad_buf x, int64_t t, int64_t rows, int64_t n) {
        const int64_t C = m.dim;
        const rad_weight one = weight("in.weight", { C }), zero = weight("in.bias", { C });
        const rad_op op = RAD_OP(b, "group_norm",
                                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", C),
                                            RAD_INT("groups", C), RAD_F64("eps", 1e-5),
                                            RAD_STR("act", "none"), RAD_STR("dtype", "bf16")),
                                 RAD_WEIGHTS(one, zero));
        const Opd st = view(Opd::Slice, stats, 0, 0, 0, RAD_F32);
        for (int64_t v = 0; v < t; ++v)
            for (int64_t c = 0; c < n; c += C) {
                const Opd s = slice(x, v * rows * n + c, rows, C);
                emit(op, rows, { s, wgt(one), wgt(zero), none(), st, s });
            }
        emit(rows_params("gelu", t * rows, n), t * rows, { dense(x, 0, t * rows, n),
                                                           dense(x, 0, t * rows, n) });
    }
    /* make_cbr: `t` views of h x h x cin to `cout` channels at h * up a side. */
    rad_buf cbr(const std::string& name, int64_t t, int64_t h, int64_t cin, int64_t cout,
                int64_t up, rad_buf x) {
        const int64_t P = h * up * h * up;
        const rad_buf y = buf(t * P, cout);
        conv(name, t, h, cin, cout, 3, up, x, 0, y);
        inorm_gelu(y, t, P, cout);
        return y;
    }
    /* torch's MultiheadAttention at one head: nq queries over nk rows; y = res + out_proj(...). */
    void attend(const std::string& name, int64_t nq, int64_t nk, Opd q, Opd k, Opd v, Opd res,
                Opd y) {
        const int64_t C = m.dim;
        const Opd Q = dense(buf(nq, C), 0, nq, C), K = dense(buf(nk, C), 0, nk, C);
        const Opd V = dense(buf(nk, C), 0, nk, C), O = dense(buf(nq, C), 0, nq, C);
        lin(name + ".q", nq, C, C, "none", q, Q);
        lin(name + ".k", nk, C, C, "none", k, K);
        lin(name + ".v", nk, C, C, "none", v, V);
        const Opd cu_q = table({ 0, nq }), cu_k = table({ 0, nk });
        emit(RAD_OP(b, "attn_cross",
                    RAD_PARAMS(RAD_RANGE("M", 1, nq), RAD_INT("head_dim", C), RAD_INT("gqa", 1),
                               RAD_INT("causal", 0), RAD_STR("dtype", "bf16"),
                               RAD_F64("scale", 1.0 / std::sqrt((double)C))),
                    RAD_NOWEIGHTS),
             nq, { Q, K, V, cu_q, cu_k, O });
        lin(name + ".out_proj", nq, C, C, "none", O, y, res);
    }
    /* y = norm2(h + fc_out(gelu(fc_in(h)))), h = norm1(x), over `rows` rows. */
    void feed_forward(const std::string& name, const char* fc_in, const char* fc_out, int64_t rows,
                      Opd x, Opd y) {
        const int64_t C = m.dim;
        const Opd h = dense(buf(rows, C), 0, rows, C), f = dense(buf(rows, 2 * C), 0, rows, 2 * C);
        norm(name + ".norm1", rows, C, x, h);
        lin(name + fc_in, rows, 2 * C, C, "gelu", h, f);
        lin(name + fc_out, rows, C, 2 * C, "none", f, h, h);
        norm(name + ".norm2", rows, C, h, y);
    }
    /* y = x + the position table `name`, over rows * dim elements. */
    Opd place(const char* name, int64_t rows, Opd x) {
        const int64_t n = rows * m.dim;
        const rad_buf y = buf(rows, m.dim);
        const rad_weight t = weight("pos." + std::to_string(m.side) + "." + name, { 1, n });
        x.rows = 1;
        x.cols = n;
        emit(RAD_OP(b, "table_add",
                    RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", n), RAD_INT("L", 1),
                               RAD_STR("dtype", "bf16")),
                    RAD_WEIGHTS(t)),
             1, { x, wgt(t), dense(y, 0, 1, n) });
        return dense(y, 0, rows, m.dim);
    }

    /* One Swin block over the batch `x`, five views of s x s x C, in place. */
    void swin(const std::string& name, rad_buf x, int64_t s, int64_t C, int64_t heads, bool shift) {
        const int64_t W = m.window, S = (s + W - 1) / W * W, P = s * s, PS = S * S;
        const Opd X = dense(x, 0, kViews * P, C);
        const rad_buf n = buf(kViews * P, C), pad = buf(kViews * S, S * C);
        norm(name + ".norm1", kViews * P, C, X, dense(n, 0, kViews * P, C));
        emit(RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, kViews * S), RAD_INT("n", S * C),
                                          RAD_STR("dtype", "bf16")),
                    RAD_NOWEIGHTS),
             kViews * S, { dense(pad, 0, kViews * S, S * C) });
        rad_op op = copy_op(s, s * C);
        for (int64_t v = 0; v < kViews; ++v)
            emit(op, s, { dense(n, v * P * C, s, s * C), slice(pad, v * PS * C, s, s * C) });
        const rad_buf qkv = buf(kViews * PS, 3 * C), att = buf(kViews * S, S * C);
        lin(name + ".attn.qkv", kViews * PS, 3 * C, C, "none", dense(pad, 0, kViews * PS, C),
            dense(qkv, 0, kViews * PS, 3 * C));
        const rad_weight rpb = weight(name + ".attn.rpb", { (2 * W - 1) * (2 * W - 1), heads },
                                      RAD_F32);
        /* Unshifted windows never cross a view's edge, so the batch runs as one tall image. */
        const int64_t t = shift ? kViews : 1, rows = shift ? PS : kViews * PS;
        op = RAD_OP(b, "attn_swin",
                    RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", C / heads),
                               RAD_INT("n_head", heads), RAD_INT("width", S), RAD_INT("win_h", W),
                               RAD_INT("win_w", W), RAD_INT("shift_h", shift ? W / 2 : 0),
                               RAD_INT("shift_w", shift ? W / 2 : 0),
                               RAD_F64("scale", 1.0 / std::sqrt((double)(C / heads))),
                               RAD_STR("dtype", "bf16")),
                    RAD_WEIGHTS(rpb));
        for (int64_t v = 0; v < t; ++v) {
            const int64_t at = v * rows * 3 * C;
            emit(op, rows, { slice(qkv, at, rows, C), slice(qkv, at + C, rows, C),
                             slice(qkv, at + 2 * C, rows, C), wgt(rpb),
                             dense(att, v * rows * C, rows, C) });
        }
        op = copy_op(s, s * C);
        for (int64_t v = 0; v < kViews; ++v)
            emit(op, s, { slice(att, v * PS * C, s, s * C), dense(n, v * P * C, s, s * C) });
        lin(name + ".attn.proj", kViews * P, C, C, "none", dense(n, 0, kViews * P, C), X, X);
        const rad_buf n2 = buf(kViews * P, C), h = buf(kViews * P, 4 * C);
        norm(name + ".norm2", kViews * P, C, X, dense(n2, 0, kViews * P, C));
        lin(name + ".mlp.fc1", kViews * P, 4 * C, C, "gelu", dense(n2, 0, kViews * P, C),
            dense(h, 0, kViews * P, 4 * C));
        lin(name + ".mlp.fc2", kViews * P, C, 4 * C, "none", dense(h, 0, kViews * P, 4 * C), X, X);
    }

    /* The picture's five views through the encoder: f[0..4]. */
    void backbone(rad_buf xn, rad_buf* f) {
        const int64_t S = m.side, hs = S / 2, s0 = S / 8;
        /* The whole view, over eight channels: resize_bilinear's device kernel takes whole groups
         * of eight. */
        const rad_buf x8 = buf(S * S, 8), g8 = buf(hs * hs, 8), g3 = buf(hs * hs, 3);
        emit(RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, S * S), RAD_INT("n", 8),
                                          RAD_STR("dtype", "bf16")),
                    RAD_NOWEIGHTS),
             S * S, { dense(x8, 0, S * S, 8) });
        emit(copy_op(S * S, 3), S * S, { dense(xn, 0, S * S, 3), slice(x8, 0, S * S, 3) });
        resize(dense(x8, 0, S * S, 8), dense(g8, 0, hs * hs, 8), 1, S, hs, 8);
        emit(copy_op(hs * hs, 3), hs * hs, { slice(g8, 0, hs * hs, 3), dense(g3, 0, hs * hs, 3) });
        /* The 4 x 4 patch convolution, as space to depth and a GEMM. */
        const int64_t P0 = s0 * s0;
        const rad_buf pe = buf(kViews * P0, 48);
        auto unshuffle = [&](int64_t rows, int64_t C, int64_t r) {
            return RAD_OP(b, "pixel_unshuffle",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("C", C), RAD_INT("r", r),
                                     RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS);
        };
        rad_op op = unshuffle(P0, 3, 4);
        for (int64_t q = 0; q < kQuads; ++q)
            emit(op, P0, { slice(xn, (q / 2) * hs * S * 3 + (q % 2) * hs * 3, hs, hs * 3),
                           dense(pe, q * P0 * 48, s0, s0 * 48) });
        emit(unshuffle(P0, 3, 4), P0, { dense(g3, 0, hs, hs * 3),
                                        dense(pe, kQuads * P0 * 48, s0, s0 * 48) });
        int64_t s = s0, C = m.embed;
        const rad_buf e = buf(kViews * P0, C);
        f[0] = buf(kViews * P0, C);
        lin("backbone.patch_embed.proj", kViews * P0, C, 48, "none", dense(pe, 0, kViews * P0, 48),
            dense(e, 0, kViews * P0, C));
        norm("backbone.patch_embed.norm", kViews * P0, C, dense(e, 0, kViews * P0, C),
             dense(f[0], 0, kViews * P0, C));
        rad_buf x = buf(kViews * P0, C);
        emit(copy_op(kViews * P0, C), kViews * P0, { dense(f[0], 0, kViews * P0, C),
                                                     dense(x, 0, kViews * P0, C) });
        for (int i = 0; i < kStages; ++i) {
            const std::string L = "backbone.layers." + std::to_string(i);
            const int64_t R = kViews * s * s;
            for (int64_t j = 0; j < m.depth[i]; ++j)
                swin(L + ".blocks." + std::to_string(j), x, s, C, m.heads[i], j % 2 == 1);
            f[i + 1] = buf(R, C);
            norm("backbone.norm" + std::to_string(i), R, C, dense(x, 0, R, C),
                 dense(f[i + 1], 0, R, C));
            if (i + 1 == kStages) break;
            /* Patch merging; the importer put its weights in pixel_unshuffle's channel order. */
            const int64_t h = s / 2, P = h * h;
            const rad_buf u = buf(kViews * P, 4 * C), un = buf(kViews * P, 4 * C);
            const rad_buf y = buf(kViews * P, 2 * C);
            op = unshuffle(P, C, 2);
            for (int64_t v = 0; v < kViews; ++v)
                emit(op, P, { dense(x, v * s * s * C, s, s * C),
                              dense(u, v * P * 4 * C, h, h * 4 * C) });
            norm(L + ".downsample.norm", kViews * P, 4 * C, dense(u, 0, kViews * P, 4 * C),
                 dense(un, 0, kViews * P, 4 * C));
            lin(L + ".downsample.reduction", kViews * P, 2 * C, 4 * C, "none",
                dense(un, 0, kViews * P, 4 * C), dense(y, 0, kViews * P, 2 * C));
            x = y;
            s = h;
            C *= 2;
        }
    }

    /* MCLM over the batch `x`, five views of h x h: the refreshed batch. */
    rad_buf mclm(rad_buf x, int64_t h) {
        const std::string name = "multifieldcrossatt";
        const int64_t C = m.dim, P = h * h, h2 = h / 2, h4 = h / 4, h8 = h / 8;
        const int64_t at4 = P, at8 = P + h4 * h4, nk = at8 + h8 * h8;
        const rad_buf im = buf(2 * h, 2 * h * C), kv = buf(nk, C), mid = buf(h2 * h2, C);
        quads(im, x, 0, P * C, h, C, true);
        /* The joined quadrants pooled to h, h / 4 and h / 8 a side. */
        resize(dense(im, 0, 4 * P, C), dense(kv, 0, P, C), 1, 2 * h, h, C);
        resize(dense(kv, 0, P, C), dense(mid, 0, h2 * h2, C), 1, h, h2, C);
        resize(dense(mid, 0, h2 * h2, C), dense(kv, at4 * C, h4 * h4, C), 1, h2, h4, C);
        resize(dense(kv, at4 * C, h4 * h4, C), dense(kv, at8 * C, h8 * h8, C), 1, h4, h8, C);
        const Opd g = dense(x, kQuads * P * C, P, C), KV = dense(kv, 0, nk, C);
        const Opd ga = dense(buf(P, C), 0, P, C);
        const Opd q = place("q", P, g), k = place("k", nk, KV);
        attend(name + ".attention.0", P, nk, q, k, KV, g, ga);
        const rad_buf gi = buf(h, h * C), gq = buf(P, C), y = buf(kViews * P, C);
        feed_forward(name, ".linear1", ".linear2", P, ga, dense(gi, 0, P, C));
        quads(gi, gq, 0, h2 * h2 * C, h2, C, false);
        const rad_buf la = buf(kQuads * P, C);
        for (int64_t i = 0; i < kQuads; ++i) {
            const Opd l = dense(x, i * P * C, P, C);
            const Opd part = dense(gq, i * h2 * h2 * C, h2 * h2, C);
            attend(name + ".attention." + std::to_string(i + 1), P, h2 * h2, l, part, part, l,
                   dense(la, i * P * C, P, C));
        }
        feed_forward(name, ".linear3", ".linear4", kQuads * P, dense(la, 0, kQuads * P, C),
                     dense(y, 0, kQuads * P, C));
        emit(copy_op(P, C), P, { dense(gi, 0, P, C), dense(y, kQuads * P * C, P, C) });
        return y;
    }

    /* MCRM over the batch `x`, five views of h x h, in place. */
    void mcrm(const std::string& name, rad_buf x, int64_t h) {
        const int64_t C = m.dim, P = h * h, R = kQuads * P;
        const Opd g = dense(x, R * C, P, C);
        /* The whole view's saliency at twice its size, a quadrant a view; its sigmoid gates them. */
        const rad_buf sal = buf(2 * h, 2 * h), sq = buf(R, 1), loc = buf(R, C);
        conv(name + ".sal_conv", 1, h, C, 1, 1, 2, x, R * C, sal);
        quads(sal, sq, 0, P, h, 1, false);
        emit(RAD_OP(b, "scale_rows",
                    RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", C), RAD_STR("act", "sigmoid"),
                               RAD_STR("dtype", "bf16")),
                    RAD_NOWEIGHTS),
             R, { dense(x, 0, R, C), dense(sq, 0, R, 1), none(), dense(loc, 0, R, C) });
        /* Its quadrants, h / 2 a side, pooled to h / 2, h / 4 and h / 8. */
        const int64_t nk = (h / 2) * (h / 2) + (h / 4) * (h / 4) + (h / 8) * (h / 8);
        const rad_buf kv = buf(kQuads * nk, C);
        rad_buf im = buf(h, h * C);
        emit(copy_op(P, C), P, { g, dense(im, 0, P, C) });
        int64_t at = 0;
        for (int64_t s = h;; s /= 2) {
            quads(im, kv, at * C, nk * C, s / 2, C, false);
            at += (s / 2) * (s / 2);
            if (s == h / 4) break;
            const rad_buf half = buf(s / 2, s / 2 * C);
            resize(dense(im, 0, s * s, C), dense(half, 0, s * s / 4, C), 1, s, s / 2, C);
            im = half;
        }
        const rad_buf a = buf(R, C);
        for (int64_t i = 0; i < kQuads; ++i) {
            const Opd q = dense(loc, i * P * C, P, C), k = dense(kv, i * nk * C, nk, C);
            attend(name + ".attention." + std::to_string(i), P, nk, q, k, k, q,
                   dense(a, i * P * C, P, C));
        }
        feed_forward(name, ".linear3", ".linear4", R, dense(a, 0, R, C), dense(x, 0, R, C));
        /* The quadrants joined, every other pixel of them (torch's nearest) onto the whole view. */
        const rad_buf big = buf(2 * h, 2 * h * C), nd = buf(P, C);
        quads(big, x, 0, P * C, h, C, true);
        emit(RAD_OP(b, "im2col_nhwc",
                    RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("cin", C), RAD_INT("k", 1),
                               RAD_INT("stride", 2), RAD_STR("pad", "same"), RAD_INT("up", 1),
                               RAD_STR("dtype", "bf16")),
                    RAD_NOWEIGHTS),
             P, { dense(big, 0, 2 * h, 2 * h * C), dense(nd, 0, P, C) });
        add(P, C, g, dense(nd, 0, P, C), g);
    }

    /* x += `z`, `t` images of h x h, resized to H a side. */
    void add_resized(rad_buf x, Opd z, int64_t t, int64_t h, int64_t H) {
        const int64_t R = t * H * H, C = m.dim;
        const Opd X = dense(x, 0, R, C), r = dense(buf(R, C), 0, R, C);
        resize(z, r, t, h, H, C);
        add(R, C, X, r, X);
    }

    void run(rad_buf xn) {
        const int64_t S = m.side, C = m.dim;
        rad_buf f[kStages + 1] = {};
        backbone(xn, f);
        /* The decoder: level l is f[l - 1]'s. */
        rad_buf e = 0;
        int64_t below = 0;
        for (int l = kStages + 1; l >= 1; --l) {
            const int64_t h = l == 1 ? S / 8 : S / 8 >> (l - 2);
            const int64_t cin = l == 1 ? m.embed : m.embed << (l - 2);
            const rad_buf x = cbr("output" + std::to_string(l) + ".0", kViews, h, cin, C, 1,
                                  f[l - 1]);
            if (l == kStages + 1) {
                e = mclm(x, h);
            } else {
                add_resized(x, dense(e, 0, kViews * below * below, C), kViews, below, h);
                mcrm("dec_blk" + std::to_string(l), x, h);
                e = cbr("conv" + std::to_string(l) + ".0", kViews, h, C, C, 1, x);
            }
            below = h;
        }
        const int64_t h = S / 8, q = S / 4, hs = S / 2;
        const rad_buf shallow = buf(S * S, C), im = buf(q, q * C), y = buf(q * q, C);
        conv("shallow.0", 1, S, 3, C, 3, 1, xn, 0, shallow);
        quads(im, e, 0, h * h * C, h, C, true);
        add_resized(im, dense(e, kQuads * h * h * C, h * h, C), 1, h, q);
        rad_buf t = cbr("insmask_head.0", 1, q, C, m.head, 1, im);
        t = cbr("insmask_head.3", 1, q, m.head, m.head, 1, t);
        conv("insmask_head.6", 1, q, m.head, C, 3, 1, t, 0, y);
        const Opd sh = dense(shallow, 0, S * S, C);
        add_resized(y, sh, 1, S, q);
        t = cbr("upsample1.0", 1, q, C, C, 2, y);
        add_resized(t, sh, 1, S, hs);
        t = cbr("upsample2.0", 1, hs, C, C, 2, t);
        const rad_buf d = buf(S * S, 1);
        conv("output.0", 1, S, C, 1, 3, 1, t, 0, d);
        emit(rows_params("sigmoid", S * S, 1), S * S,
             { dense(d, 0, S * S, 1), view(Opd::Dense, m.b_out, 0, S * S, 1, RAD_F32) });
    }
};

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || rad_build_slot(ctx) >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: ben2 runs on one card (--tp 1)\n");
        return RAD_E_UNSUPPORTED;
    }
    m.side = rad_meta_geti(meta, "ben2.side", 1024);
    m.embed = rad_meta_geti(meta, "ben2.embed", 0);
    m.window = rad_meta_geti(meta, "ben2.window", 0);
    m.dim = rad_meta_geti(meta, "ben2.dim", 0);
    m.head = rad_meta_geti(meta, "ben2.head", 0);
    bool ok = (m.side == 512 || m.side == 1024) && m.embed > 0 && m.embed % 8 == 0 &&
              m.window > 1 && m.dim > 0 && m.dim % 8 == 0 && m.dim <= 256 && m.head > 0 &&
              m.head % m.dim == 0;
    for (int i = 0; i < kStages; ++i) {
        char k[64];
        std::snprintf(k, sizeof k, "ben2.depth.%d", i);
        m.depth[i] = rad_meta_geti(meta, k, 0);
        std::snprintf(k, sizeof k, "ben2.heads.%d", i);
        m.heads[i] = rad_meta_geti(meta, k, 0);
        ok = ok && m.depth[i] > 0 && m.heads[i] > 0 && (m.embed << i) % m.heads[i] == 0;
    }
    if (!ok) {
        fprintf(stderr, "radiance: ben2: the container's geometry is not a BEN2 this plugin serves "
                        "(a side of 512 or 1024, a Swin encoder of four stages, a decoder of at "
                        "most 256 channels); convert the checkpoint with rad-convert\n");
        return RAD_E_UNSUPPORTED;
    }
    const int64_t S = m.side, P = S * S;
    m.b_out = decl_b(b, m.nm.f("image_out"), RAD_F32, { P, 1 }, RAD_BUF_PERSIST);
    Net net(b, m);
    /* ImageNet normalisation: (x - mean) / std as x / std - mean / std, in f32, rounded once. */
    const double mean[3] = { 0.485, 0.456, 0.406 }, sd[3] = { 0.229, 0.224, 0.225 };
    char mul[96], add[96];
    std::snprintf(mul, sizeof mul, "%.9g %.9g %.9g", 1.0 / sd[0], 1.0 / sd[1], 1.0 / sd[2]);
    std::snprintf(add, sizeof add, "%.9g %.9g %.9g", -mean[0] / sd[0], -mean[1] / sd[1],
                  -mean[2] / sd[2]);
    const rad_buf xn = net.buf(S, S * 3);
    net.emit(RAD_OP(b, "chan_affine",
                    RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", 3), RAD_STR("mul", mul),
                               RAD_STR("add", add), RAD_STR("mode", "fma"), RAD_STR("dtype", "f32"),
                               RAD_INT("round", 0)),
                    RAD_NOWEIGHTS),
             P, { view(Opd::Pixels, 0, 0, P, 3, RAD_F32), dense(xn, 0, P, 3) });
    net.run(xn);
    if (!net.ok) return RAD_E_INVAL;

    RadImageFilterDecl d{};
    const char* nmeta = rad_meta_gets(meta, "general.name", "");
    d.name = *nmeta ? nmeta : "ben2";
    d.scale = 1;
    d.tile = (int32_t)S;
    d.input = RAD_FILTER_INPUT_RESIZE;
    d.output = RAD_FILTER_OUTPUT_MASK_STRETCH;
    d.image_out = m.b_out;
    RAD_ARCH_TRY(rad_declare_image_filter(b, &d));
    rad_note(b, "BEN2: a %lldx%lld matte, Swin of %lld channels at %lldx%lld windows, a decoder of "
                "%lld, %zu ops a pass", (long long)S, (long long)S, (long long)m.embed,
             (long long)m.window, (long long)m.window, (long long)m.dim, m.calls.size());
    return RAD_OK;
}

/* ================================================================== the pass */
static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const RadFilterBatch* F = batch->filt_b;
    if (batch->gen != RAD_GEN_PASS_FILTER || !F) {
        rad_step_fail(c, "ben2 is an image filter and runs filter passes only");
        return;
    }
    if (F->tile != m.side || F->scale != 1) {
        rad_step_fail(c, "ben2: a filter pass of another size than declared");
        return;
    }
    std::vector<RadOperand> o;
    for (const Call& k : m.calls) {
        o.clear();
        for (const Opd& p : k.o) {
            RadOperand r = RAD_NONE;
            switch (p.kind) {
            case Opd::Dense:  r = RAD_P_T2(rad_buf_ptr(c, p.b), p.dt, p.rows, p.cols); break;
            case Opd::Slice:  r = RAD_B(p.b); r.rows = p.rows; r.cols = p.cols; break;
            case Opd::Pixels: r = RAD_P_T2(F->pixels, p.dt, p.rows, p.cols); break;
            case Opd::Weight: r = RAD_W(p.w); break;
            case Opd::None:   break;
            }
            r.offset = p.off;
            o.push_back(r);
        }
        rad_issue(c, k.op, o.data(), (int)o.size(), k.n);
    }
}

/* ================================================================== the probe */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    const int64_t s = rad_meta_geti(meta, "ben2.side", 1024);
    out->gen_rows = s * s;
    out->gen_filter = 1;
    return RAD_OK;
}

}  /* namespace ben2 */

RAD_ARCH_PROBE(ben2)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(ben2, "ben2", "", "0.1.0",
                "BEN2 Base: the matte of a picture's subject, hair and fine edges kept; bf16")
