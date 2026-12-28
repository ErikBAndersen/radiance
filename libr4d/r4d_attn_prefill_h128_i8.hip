// r4d_attn_prefill_h128_i8.hip -- paged attention over the int8 cache for prompt-sized launches at
// head_dim 128, on the matrix cores: a full layer's and a sliding window's (Muse Glimmer 1.5: 32 query
// heads over 2). It computes what r4d_attn_prefill_kernel (h128, int8 cache) and attn_wmma_kernel
// (h128, int8 cache) compute, operation for operation, so the output bits are theirs:
//
//                full layer (WIN 0)                       window (WIN 1)
//   Q.K          f16, the scale folded into Q, K = code   bf16 over the codes, then K's scale and the
//                times its scale at staging               softmax scale on the f32 score
//   softmax      against a reference max, rescaled when   against the running max of every 16 keys
//                a row outgrows it by 14 octaves
//   P            f16 rounded to zero, its sum by dot2     f16 rounded to nearest, summed, then V's scale
//   V            f16, code times its scale at staging     f16 codes
//
// A row's result depends on its own scores in key order, 16 keys at a time, never on which rows share
// the workgroup or on how many keys are staged together. Those are free, and here they are chosen for
// what bounds these kernels on gfx1201:
//
//   LDS     A 16-bit WMMA takes 16 clocks a SIMD and reads a 512-byte fragment; LDS serves 64 bytes a
//           clock per CU (isa/README.md), just what two SIMDs of such WMMAs ask for. RB > 1 gives a wave
//           several blocks of 16 query rows, and each fragment of K and V read serves all of them.
//   VALU    It issues serially with the WMMAs. A tile wholly visible to every row of the workgroup skips
//           the mask; the tile's fragments sit at constant offsets; a cache address is one 24-bit
//           multiply-add, since a lane always stages the same page of a tile.
//   Stalls  Everything a tile needs from the card's memory is asked for a tile ahead, and its block-table
//           entries two tiles ahead, so no wave waits for memory between the barriers.
//
// SEG is a decode or verify step of a full layer: what r4d_attn_decode_kernel (h128, int8 cache) computes
// for one of the segments it cuts the keys into, partials for the merge (r4d_attn_splitkv_combine*). Five
// to sixteen query positions make 80 to 256 rows on eight waves, one or two blocks of rows a wave. That
// kernel widens K from the cache in every wave; here a workgroup widens it once.
//
// The cache row is 260 bytes: 128 codes of K, 128 of V, K's scale and V's scale in f16.
#include "r4d_attn_prefill_h128_i8.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_dt16.h"
#include "r4d_emit.h"

#include <algorithm>

namespace r4d_i8p {

constexpr int HD = 128, NKC = HD / 16, ROWB = 2 * HD + 4;
constexpr int KSTRB = 2 * HD + 16;               // bytes a key's row of the K tile, 32 banks to a fragment
constexpr int waves(int seg) { return seg ? 8 : 16; }   // a workgroup's

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef DT16<1>::frag frag_h;                    // 8 f16
typedef v8s frag_b;                              // 8 bf16

template <class T> __device__ __forceinline__ T from_u4(uint4 u) {
    union { uint32_t w[4]; T f; } x;
    x.w[0] = u.x; x.w[1] = u.y; x.w[2] = u.z; x.w[3] = u.w;
    return x.f;
}

// ---- f16 / f32 mixes in one instruction where C needs a conversion beside the operation. Each value
// is the one the plain expression in the fallback gives (a product of two f16 is exact in f32).
// (f16)a low, (f16)b high, a and b >= 0
__device__ __forceinline__ uint32_t pk_rne(float a, float b) {
    uint32_t r;
#if defined(__GFX12__)
    asm("v_fma_mixlo_f16 %0, %1, 1.0, 0" : "=v"(r) : "v"(a));
    asm("v_fma_mixhi_f16 %0, %1, 1.0, 0" : "+v"(r) : "v"(b));
#else
    r = __builtin_bit_cast(uint32_t, (h2){ (_Float16)a, (_Float16)b });
#endif
    return r;
}
// s + low, then + high
__device__ __forceinline__ float add2_h(float s, uint32_t p) {
#if defined(__GFX12__)
    asm("v_fma_mix_f32 %0, %1, 1.0, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(s) : "v"(p));
    asm("v_fma_mix_f32 %0, %1, 1.0, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(s) : "v"(p));
#else
    const h2 h = __builtin_bit_cast(h2, p);
    s = s + (float)h[0]; s = s + (float)h[1];
#endif
    return s;
}
// x times the f16 in sc's low half, in f32 (a zero product's sign may differ: no reader keeps it)
__device__ __forceinline__ float mul_lo(float x, uint32_t sc) {
#if defined(__GFX12__)
    float r;
    asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]" : "=v"(r) : "v"(x), "v"(sc));
    return r;
#else
    return x * (float)__builtin_bit_cast(h2, sc)[0];
#endif
}
// the f16 pair p times the f16 in the high halves of s0 and s1, each rounded once; p >= 0
__device__ __forceinline__ uint32_t mul_hi2(uint32_t p, uint32_t s0, uint32_t s1) {
#if defined(__GFX12__)
    uint32_t r;
    asm("v_fma_mixlo_f16 %0, %1, %2, 0 op_sel:[0,1,0] op_sel_hi:[1,1,0]" : "=&v"(r) : "v"(p), "v"(s0));
    asm("v_fma_mixhi_f16 %0, %1, %2, 0 op_sel:[1,1,0] op_sel_hi:[1,1,0]" : "+v"(r) : "v"(p), "v"(s1));
    return r;
#else
    const h2 h = __builtin_bit_cast(h2, p);
    return __builtin_bit_cast(uint32_t, (h2){ (_Float16)((float)h[0] * (float)__builtin_bit_cast(h2, s0)[1]),
                                              (_Float16)((float)h[1] * (float)__builtin_bit_cast(h2, s1)[1]) });
#endif
}

// f32 -> bf16 bits, to nearest even; WIN keeps a NaN quiet, as the windowed kernel's store does.
template <int WIN> __device__ __forceinline__ uint32_t bf16_pair(float a, float b) {
    auto one = [](float f) -> uint32_t {
        uint32_t u = __builtin_bit_cast(uint32_t, f);
        if (WIN && (u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
        return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    };
    return (one(a) & 0xffffu) | (one(b) << 16);
}

__device__ __forceinline__ float max8(const float (&s)[8]) {
    float m = s[0];
#pragma unroll
    for (int e = 1; e < 8; ++e) m = fmaxf(m, s[e]);
    return m;
}

// The segments of a SEG launch and where their partials go: r4d_attn_decode_kernel's layout, O / l in f16,
// then a row's reference max, then its l. `total_q`: the query rows of all sequences.
struct Seg {
    void* scratch;
    int   splits, total_q;
};

// RB blocks of 16 query rows a wave.
template <int WIN, int RB, int SEG>
__device__ __forceinline__ void attn_body(const R4dI8PrefillArgs& a, const Seg& sg) {
    static_assert(!SEG || !WIN, "a segment is a full layer's");
    constexpr int NW = waves(SEG), NTHR = NW * 32;
    constexpr int TILE = SEG ? 32 : 64, NB = TILE / 16;   // keys staged at once, and their pages of 16
    constexpr int VSTRB = 2 * TILE + 16;         // bytes a dim's row of the V tile
    constexpr int KPASS = TILE * 16 / NTHR;      // K items are (key, 8 dims), V items (key pair, 8 dims)
    constexpr int GRP = RB == 1 ? 4 : 2;         // fragments read at once; two blocks leave registers for two
    __shared__ __attribute__((aligned(16))) unsigned char sK[TILE * KSTRB];
    __shared__ __attribute__((aligned(16))) unsigned char sV[HD * VSTRB];
    __shared__ __attribute__((aligned(16))) uint32_t sS[WIN ? TILE : 4];   // K's scale low, V's high

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    __builtin_assume(tid >= 0 && tid < NTHR);
    const int c = lane & 15, h = lane >> 4;
    const int qb = blockIdx.x, kvh = blockIdx.y, seq = blockIdx.z;
    const int ctx = a.seqused[seq];
    if (!WIN && ctx <= 0) return;
    const int qoff = r4d_q_off(a.cu, seq, a.q_len), qlen = r4d_q_len(a.cu, seq, a.q_len);
    const int pfirst = SEG ? 0 : qb * a.bq;      // SEG: every query position is here, blockIdx.x the segment
    if (pfirst >= qlen) return;
    const int plast = min(pfirst + a.bq, qlen) - 1;
    // The decode kernel's segments: the context's 16-key tiles in runs of equal length.
    const int ntl = (ctx + 15) >> 4, tps = SEG ? (ntl + sg.splits - 1) / sg.splits : 0;
    const int t_lo = SEG ? qb * tps : 0, t_hi = SEG ? min(t_lo + tps, ntl) : 0;
    if (SEG && t_lo >= ntl) return;

    // ---- the keys this workgroup walks: kfirst (a page's first) .. kend - 1
    const int qbase = ctx - qlen + pfirst, qlast = ctx - qlen + plast;
    const int kend = SEG ? min(t_hi * 16, ctx) : max(0, min(min(a.causal ? qlast + 1 : ctx, ctx), a.max_blocks * 16));
    const int kfirst = SEG ? t_lo * 16 : WIN ? max(0, qbase - a.window + 1) & ~15 : 0;
    const int nmt = kend > kfirst ? (kend - kfirst + 15) >> 4 : 0;
    const int pg0 = kfirst >> 4, pglast = (kend - 1) >> 4;
    // A tile between these is visible to every row.
    const int klo_all = WIN ? qlast - a.window + 1 : 0, khi_all = a.causal ? qbase : ctx - 1;

    const float kds = a.kdes ? a.kdes[seq * a.kv_heads + kvh] : 1.0f;
    const float vds = a.vdes ? a.vdes[seq * a.kv_heads + kvh] : 1.0f;
    const float mul = WIN ? a.scale * kds : a.scale * kds * 1.44269504089f;

    // ---- the lane's query rows, one of each block
    bool live[RB];
    frag_h qh[WIN ? 1 : RB][NKC];
    frag_b qw[WIN ? RB : 1][NKC];
#pragma unroll
    for (int b = 0; b < RB; ++b) {
        const int row = (wave * RB + b) * 16 + c;
        const int qpos = pfirst + (row >> a.gqa_sh), hi = row & ((1 << a.gqa_sh) - 1);
        live[b] = qpos < qlen;
        const uint16_t* qp = a.q + (long long)(qoff + (live[b] ? qpos : qlen - 1)) * a.q_rs +
                             (long long)((kvh << a.gqa_sh) + hi) * a.q_hs + 8 * h;
#pragma unroll
        for (int t = 0; t < NKC; ++t) {
            const uint4 w = *(const uint4*)(qp + 16 * t);
            if constexpr (WIN) {
                qw[b][t] = from_u4<frag_b>(live[b] ? w : make_uint4(0u, 0u, 0u, 0u));
            } else {
                auto cv = [&](uint32_t x) {
                    return DT16<1>::pk(__builtin_bit_cast(float, x << 16) * mul,
                                       __builtin_bit_cast(float, x & 0xffff0000u) * mul);
                };
                qh[b][t] = from_u4<frag_h>(make_uint4(cv(w.x), cv(w.y), cv(w.z), cv(w.w)));
            }
        }
    }

    // The last key a block's row sees. Only masked tiles ask: the copy keeps it from being held in a
    // register through the others.
    auto last_key = [&](int b) -> int {
        int t = tid;
#if defined(__GFX12__)
        asm("" : "+v"(t));
#endif
        return a.causal ? qbase + ((((t >> 5) * RB + b) * 16 + (t & 15)) >> a.gqa_sh) : ctx - 1;
    };

    // ---- row state. Full: `off` is minus the reference max, `thr` the score that moves it (+inf on a
    // dead row). Window: `off` is unused, `thr` is the running max.
    v8f acc[RB][NKC];
    float off[RB], thr[RB], l[RB];
#pragma unroll
    for (int b = 0; b < RB; ++b) {
#pragma unroll
        for (int t = 0; t < NKC; ++t) acc[b][t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
        l[b] = 0.0f;
        off[b] = 3.0e38f;
        thr[b] = WIN ? -__builtin_inff() : live[b] ? -3.0e38f + DT16<1>::GROW : __builtin_inff();
    }

    // ---- what a thread stages. Lane bits 3 (and 4) are the page within the tile, for K and V alike, so
    // one block-table entry serves the thread and every wave sees all the tile's pages.
    const int ps = (lane >> 3) & (NB - 1);
    const int kch = (lane & 7) | (SEG ? lane >> 4 : wave & 1) << 3;
    auto ksub = [&](int p) { return SEG ? wave + p * NW : (wave + p * NW) >> 1; };
    const int vo = SEG ? (lane >> 4) + 2 * wave : wave;          // V's eight dims 8 vo ..
    const bool dov = vo < 16;
    const int vp = lane & 7;                                     // the key pair within the page
    const unsigned char* base = a.kv + (long long)kvh * a.kv_sh;

    auto page = [&](int ti) -> int { return a.bt[seq * a.bt_rs + min(pg0 + ti * NB + ps, pglast)]; };
    uint2 kc[KPASS];                             // a tile ahead: K's codes and scale(s), V's codes and scales
    uint32_t ks[KPASS], vs0 = 0, vs1 = 0;
    uint2 vc0 = make_uint2(0u, 0u), vc1 = vc0;
    auto fetch = [&](int blk) {
        const unsigned bo = ((unsigned)max(blk, 0) & 0xffffffu) * (a.kv_sb & 0xffffffu);   // v_mad_u32_u24
#pragma unroll
        for (int p = 0; p < KPASS; ++p) {
            const unsigned kr = ksub(p) * ROWB;
            kc[p] = *(const uint2*)(base + (unsigned)(bo + (kr + kch * 8)));
            ks[p] = WIN ? *(const uint32_t*)(base + (unsigned)(bo + (kr + 2 * HD)))
                        : (uint32_t)*(const uint16_t*)(base + (unsigned)(bo + (kr + 2 * HD)));
        }
        if (dov) {
            const unsigned char* v = base + (unsigned)(bo + (2 * vp * ROWB + HD + vo * 8));
            vc0 = *(const uint2*)v;
            vc1 = *(const uint2*)(v + ROWB);
            if constexpr (!WIN) {
                const unsigned char* s = base + (unsigned)(bo + (2 * vp * ROWB + 2 * HD + 2));
                vs0 = *(const uint16_t*)s;
                vs1 = *(const uint16_t*)(s + ROWB);
            }
        }
    };

    // ---- widening. ^ 0x80 makes a code offset binary u; 0x6400 | u is the f16 1024 + u, so less 1152 it
    // is the code, exactly. perm takes bytes 0-3 from its second operand, 4-7 from its first.
    const h2 bias = { (_Float16)1152.0f, (_Float16)1152.0f };
    auto perm = [](uint32_t hi4, uint32_t lo4, uint32_t sel) { return __builtin_amdgcn_perm(hi4, lo4, sel); };
    auto storeK = [&](int k0, bool edge, int blk) {
#pragma unroll
        for (int p = 0; p < KPASS; ++p) {
            const int key = ps * 16 + ksub(p);
            const uint32_t u0 = kc[p].x ^ 0x80808080u, u1 = kc[p].y ^ 0x80808080u;
            uint32_t w[4];
            if constexpr (WIN) {
                float f[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) f[e] = (float)(((e < 4 ? u0 : u1) >> (8 * (e & 3))) & 0xffu) - 128.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    w[i] = perm(__builtin_bit_cast(uint32_t, f[2 * i + 1]), __builtin_bit_cast(uint32_t, f[2 * i]),
                                0x07060302u);
                if (kch == 0) sS[key] = ks[p];
            } else {
                // A missing page's keys, and slots past the context, count nothing: their scale may be
                // anything, so it is zeroed (their scores are masked below).
                uint32_t s = ks[p];
                if (edge && (blk < 0 || k0 + key >= ctx)) s = 0;
                const h2 s2 = __builtin_bit_cast(h2, s | (s << 16));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t x = perm(0x64646464u, i < 2 ? u0 : u1, i & 1 ? 0x04030402u : 0x04010400u);
                    w[i] = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, x) - bias) * s2);
                }
            }
            *(uint4*)(sK + key * KSTRB + kch * 16) = make_uint4(w[0], w[1], w[2], w[3]);
        }
    };
    auto storeV = [&](int k0, bool edge, int blk) {
        if (!dov) return;
        const int kp = ps * 8 + vp;
        uint32_t s0 = vs0, s1 = vs1;
        if (!WIN && edge) {
            if (blk < 0 || k0 + 2 * kp >= ctx) s0 = 0;
            if (blk < 0 || k0 + 2 * kp + 1 >= ctx) s1 = 0;
        }
        const h2 s2 = __builtin_bit_cast(h2, s0 | (s1 << 16));
        unsigned char* dst = sV + (vo * 8) * VSTRB + kp * 4;
#pragma unroll
        for (int g = 0; g < 2; ++g) {            // dims 4 g .. 4 g + 3
            const uint32_t x0 = (g ? vc0.y : vc0.x) ^ 0x80808080u, x1 = (g ? vc1.y : vc1.x) ^ 0x80808080u;
#pragma unroll
            for (int i = 0; i < 2; ++i) {        // both keys' dims 2 i and 2 i + 1, interleaved
                const uint32_t y = perm(x1, x0, i ? 0x07030602u : 0x05010400u);
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    h2 v = __builtin_bit_cast(h2, perm(0x64646464u, y, e ? 0x04030402u : 0x04010400u)) - bias;
                    if (!WIN) v = v * s2;
                    *(uint32_t*)(dst + (4 * g + 2 * i + e) * VSTRB) = __builtin_bit_cast(uint32_t, v);
                }
            }
        }
    };

    const unsigned char* const krow = sK + c * KSTRB + h * 16;
    const unsigned char* const vrow = sV + c * VSTRB + h * 16;
    const uint32_t* const srow = sS + 8 * h;

    const int ntiles = (nmt + NB - 1) / NB;
    int blk0 = 0, blk1 = 0;
    if (ntiles > 0) {
        blk0 = page(0);
        if (ntiles > 1) blk1 = page(1);
        fetch(blk0);
    }
    for (int ti = 0; ti < ntiles; ++ti) {
        const int k0 = kfirst + ti * TILE, left = nmt - ti * NB;
        const uint32_t miss = __builtin_amdgcn_ballot_w32(blk0 < 0);     // bit 8 p: page p of the tile
        const bool edge = miss != 0 || k0 + TILE > ctx;
        const bool masked = edge || k0 < klo_all || k0 + TILE - 1 > khi_all;
        lds_barrier();                           // the previous tile's fragments are read
        storeK(k0, edge, blk0);
        storeV(k0, edge, blk0);
        lds_barrier();
        blk0 = blk1;
        if (ti + 1 < ntiles) fetch(blk0);
        if (ti + 2 < ntiles) blk1 = page(ti + 2);

#pragma unroll
        for (int mt = 0; mt < NB; ++mt) {
            if (mt >= left) break;
            // ---- S^T = K.Q^T, a fragment of K read once for the wave's RB blocks
            v8f s[RB];
#pragma unroll
            for (int b = 0; b < RB; ++b) s[b] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int g = 0; g < NKC; g += GRP) {
                uint4 kb[GRP];
#pragma unroll
                for (int j = 0; j < GRP; ++j) kb[j] = *(const uint4*)(krow + mt * 16 * KSTRB + (g + j) * 32);
                sched_barrier();
#pragma unroll
                for (int j = 0; j < GRP; ++j)
#pragma unroll
                    for (int b = 0; b < RB; ++b)
                        if constexpr (WIN)
                            s[b] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(from_u4<frag_b>(kb[j]), qw[b][g + j], s[b]);
                        else
                            s[b] = DT16<1>::wmma(from_u4<frag_h>(kb[j]), qh[b][g + j], s[b]);
            }

            // ---- the softmax of each block's row: eight keys here, eight in lane ^ 16
            uint32_t pw[RB][4], sc4[WIN ? 8 : 1];
            if constexpr (WIN) {
                const uint4 s0 = *(const uint4*)(srow + mt * 16), s1 = *(const uint4*)(srow + mt * 16 + 4);
                sc4[0] = s0.x; sc4[1] = s0.y; sc4[2] = s0.z; sc4[3] = s0.w;
                sc4[4] = s1.x; sc4[5] = s1.y; sc4[6] = s1.z; sc4[7] = s1.w;
            }
#pragma unroll
            for (int b = 0; b < RB; ++b) {
                float x[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) x[e] = WIN ? mul_lo(s[b][e], sc4[WIN ? e : 0]) * mul : s[b][e];
                if (masked) {
                    const bool gone = (miss >> (8 * mt)) & 1u;
                    const int rel = last_key(b) - (k0 + mt * 16 + 8 * h);    // the row's last visible key, from here
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        bool vis = !gone && e <= rel;
                        if (WIN) vis = vis && live[b] && e > rel - a.window;
                        x[e] = vis ? x[e] : -__builtin_inff();
                    }
                }
                float mx = max8(x);
                mx = fmaxf(mx, swap16(mx));
                if constexpr (WIN) {
                    // -inf while no key is visible: 0 stands in, every P is then exp2(-inf) = 0
                    const float m1 = fmaxf(thr[b], mx);
                    const float mn = masked && m1 == -__builtin_inff() ? 0.0f : m1;
                    const float corr = masked && m1 == -__builtin_inff() ? 1.0f : ex2(thr[b] - mn);
                    float ps1 = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t p2 = pk_rne(ex2(x[2 * i] - mn), ex2(x[2 * i + 1] - mn));
                        ps1 = add2_h(ps1, p2);
                        uint32_t v2 = mul_hi2(p2, sc4[WIN ? 2 * i : 0], sc4[WIN ? 2 * i + 1 : 0]);
                        // a masked key's scale is whatever its slot holds: its zero stays zero
                        if (masked) v2 = ((p2 & 0xffffu) ? v2 & 0xffffu : 0u) | ((p2 >> 16) ? v2 & 0xffff0000u : 0u);
                        pw[b][i] = v2;
                    }
                    l[b] = l[b] * corr + ps1;
                    thr[b] = m1;
                    if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
                        for (int t = 0; t < NKC; ++t) acc[b][t] *= corr;
                    }
                } else {
                    // Rows move their reference on their own scores only; the others scale by one. SEG: the
                    // sixteen rows of a query position move together, as they do in the decode kernel, and
                    // the threshold is not kept in a register (two blocks a wave use them all).
                    const float lim = SEG ? DT16<1>::GROW - off[b] : thr[b];
                    if (__builtin_expect(__builtin_amdgcn_ballot_w32(mx > lim) != 0, 0)) {
                        const float mref = -off[b];
                        const float mnew = SEG ? fmaxf(fmaxf(mref, mx), -3.0e38f) : mx > thr[b] ? mx : mref;
                        const float alpha = ex2(mref - mnew);
#pragma unroll
                        for (int t = 0; t < NKC; ++t) acc[b][t] *= alpha;
                        l[b] *= alpha;
                        off[b] = 0.0f - mnew;
                        thr[b] = live[b] ? mnew + DT16<1>::GROW : __builtin_inff();
                    }
                    const v2hf one = { (__fp16)1.0f, (__fp16)1.0f };
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        pw[b][i] = DT16<1>::pk(ex2(x[2 * i] + off[b]), ex2(x[2 * i + 1] + off[b]));
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        l[b] = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2hf, pw[b][i]), one, l[b], false);
                }
            }

            // ---- O^T += V^T.P^T, a fragment of V read once for the RB blocks
#pragma unroll
            for (int g = 0; g < NKC; g += GRP) {
                uint4 vb[GRP];
#pragma unroll
                for (int j = 0; j < GRP; ++j) vb[j] = *(const uint4*)(vrow + mt * 32 + (g + j) * 16 * VSTRB);
                sched_barrier();
#pragma unroll
                for (int j = 0; j < GRP; ++j)
#pragma unroll
                    for (int b = 0; b < RB; ++b)
                        acc[b][g + j] = DT16<1>::wmma(from_u4<frag_h>(vb[j]),
                            from_u4<frag_h>(make_uint4(pw[b][0], pw[b][1], pw[b][2], pw[b][3])), acc[b][g + j]);
            }
        }
    }

    // ---- out: a row's denominator is its two lanes' sums
#pragma unroll
    for (int b = 0; b < RB; ++b) {
        const float lt = l[b] + swap16_fi(l[b]);
        if (!live[b]) continue;
        const int row = (wave * RB + b) * 16 + c;
        if constexpr (SEG) {
            const int    qh   = a.kv_heads << a.gqa_sh;
            const size_t idx  = (size_t)((qoff + (row >> a.gqa_sh)) * qh + (kvh << a.gqa_sh) +
                                         (row & ((1 << a.gqa_sh) - 1))) * sg.splits + qb;
            const size_t nrow = (size_t)sg.total_q * qh * sg.splits;
            uint16_t* so = (uint16_t*)sg.scratch;
            float*    sm = (float*)(so + nrow * HD);
            const float inv = lt > 0.0f ? 1.0f / lt : 0.0f;
#pragma unroll
            for (int t = 0; t < NKC; ++t) {
                const v8f o = acc[b][t];
                *(uint4*)(so + idx * HD + 16 * t + 8 * h) =
                    make_uint4(DT16<1>::pk(o[0] * inv, o[1] * inv), DT16<1>::pk(o[2] * inv, o[3] * inv),
                               DT16<1>::pk(o[4] * inv, o[5] * inv), DT16<1>::pk(o[6] * inv, o[7] * inv));
            }
            if (h == 0) { sm[idx] = -off[b]; sm[nrow + idx] = lt; }
            continue;
        }
        const float inv = lt > 0.0f ? vds / lt : 0.0f;
        uint16_t* op = a.out + (long long)(qoff + pfirst + (row >> a.gqa_sh)) * a.o_rs +
                       (long long)((kvh << a.gqa_sh) + (row & ((1 << a.gqa_sh) - 1))) * a.o_hs + 8 * h;
#pragma unroll
        for (int t = 0; t < NKC; ++t) {
            const v8f o = acc[b][t];
            *(uint4*)(op + 16 * t) = make_uint4(bf16_pair<WIN>(o[0] * inv, o[1] * inv), bf16_pair<WIN>(o[2] * inv, o[3] * inv),
                                                bf16_pair<WIN>(o[4] * inv, o[5] * inv), bf16_pair<WIN>(o[6] * inv, o[7] * inv));
        }
    }
}

template <int WIN, int RB>
__global__ __launch_bounds__(waves(0) * 32) R4D_WAVES(RB == 1 ? 8 : 4)
void attn_kernel(const R4dI8PrefillArgs a) {
    attn_body<WIN, RB, 0>(a, Seg{});
}
// A segment, plain and chained (r4d_chain.h).
template <int RB>
__global__ __launch_bounds__(waves(1) * 32) R4D_WAVES(RB == 1 ? 8 : 4)
void attn_seg_kernel(const R4dI8PrefillArgs a, const Seg sg) {
    attn_body<0, RB, 1>(a, sg);
}
template <int RB>
__global__ __launch_bounds__(waves(1) * 32) R4D_WAVES(RB == 1 ? 8 : 4)
void r4dchain_attn_seg(const R4dI8PrefillArgs a, const Seg sg) {
    r4d_chain_wait_vec();
    attn_body<0, RB, 1>(a, sg);
    r4d_chain_done();
}

// The kernel for a full layer: 0 the caller's (384 rows a workgroup), 1 256 rows, 2 512 rows.
// One workgroup of the caller's or of the 512-row kernel fits on a WGP, two of the 256-row one. The weights are
// the time a key of one round over the WGPs, measured on an R9700; a round costs the same however few
// workgroups it has, so what a launch leaves over in its last round decides. Workgroups are counted as
// rad_prefill_splits_law counts them: a shorter sequence's grid places past its end exit at once.
static int full_kernel(const R4dI8PrefillArgs& p, long long rows, int wgps) {
    const long long w = wgps > 0 ? wgps : 32, n = p.n_seq;
    const auto groups = [&](long long bq) {
        return p.kv_heads * std::min(n * ((p.q_len + bq - 1) / bq), (rows + (bq - 1) * n) / bq);
    };
    const auto rounds = [](long long g, long long per) { return (g + per - 1) / per; };
    const long long g256 = groups(256 >> p.gqa_sh), rest = g256 % (2 * w);
    const long long t384 = 66 * rounds(groups(384 >> p.gqa_sh), w), t512 = 78 * rounds(groups(512 >> p.gqa_sh), w);
    const long long t256 = 78 * (g256 / (2 * w)) + (rest == 0 ? 0 : rest <= w ? 44 : 78);
    if (t384 < std::min(t256, t512)) return 0;
    return t512 <= t256 ? 2 : 1;
}

template <int WIN, int RB> static int launch(R4dI8PrefillArgs p, hipStream_t s) {
    p.bq = (RB * waves(0) * 16) >> p.gqa_sh;
    hipLaunchKernelGGL((attn_kernel<WIN, RB>), dim3((p.q_len + p.bq - 1) / p.bq, p.kv_heads, p.n_seq),
                       dim3(waves(0) * 32), 0, s, p);
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : -100 - (int)e;
}

template <int RB> static int launch_seg(const R4dI8PrefillArgs& p, const Seg& sg, bool chain, RadStream s) {
    const dim3 grid(sg.splits, p.kv_heads, p.n_seq), block(waves(1) * 32);
    return chain ? R4D_EMIT(s, (r4dchain_attn_seg<RB>), grid, block, 0, p, sg)
                 : R4D_EMIT(s, (attn_seg_kernel<RB>), grid, block, 0, p, sg);
}

// One 32-bit offset reaches every block, by a 24-bit multiply.
static bool offsets_fit(long long kv_sb, long long n_blocks) {
    return kv_sb > 0 && kv_sb < (1 << 24) && n_blocks < (1 << 24) && kv_sb * n_blocks <= 0xffffffffll;
}

}  // namespace r4d_i8p

int r4d_attn_prefill_h128_i8_launch(R4dI8PrefillArgs p, long long rows, long long kv_sb, long long n_blocks,
                                    int wgps, hipStream_t s) {
    using namespace r4d_i8p;
    if (!offsets_fit(kv_sb, n_blocks)) return 1;
    if (p.gqa_sh < 0 || p.gqa_sh > 4 || (p.window > 0 && !p.causal)) return 1;
    if (((uintptr_t)p.q | (uintptr_t)p.out) % 16 || (p.q_rs | p.q_hs | p.o_rs | p.o_hs) % 8) return 1;
    p.kv_sb = (unsigned)kv_sb;
    if (p.window > 0) return launch<1, 1>(p, s);
    const int k = full_kernel(p, rows, wgps);
    return k == 0 ? 1 : k == 1 ? launch<0, 1>(p, s) : launch<0, 2>(p, s);
}

int r4d_attn_decode_h128_i8_launch(R4dI8PrefillArgs p, void* scratch, int splits, int total_q, bool chain,
                                   long long kv_sb, long long n_blocks, void* stream) {
    using namespace r4d_i8p;
    const int rows = p.q_len << p.gqa_sh;
    if (rows <= 64 || rows > 256 || p.gqa_sh != 4 || p.window > 0 || !scratch || splits < 1) return 1;
    if (!offsets_fit(kv_sb, n_blocks)) return 1;
    if (((uintptr_t)p.q | (uintptr_t)scratch) % 16 || (p.q_rs | p.q_hs) % 8) return 1;
    p.kv_sb = (unsigned)kv_sb;
    p.bq = 256 >> p.gqa_sh;
    const Seg sg{ scratch, splits, total_q };
    return rows <= 128 ? launch_seg<1>(p, sg, chain, stream) : launch_seg<2>(p, sg, chain, stream);
}
