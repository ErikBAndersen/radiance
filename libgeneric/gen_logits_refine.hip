// gen_logits_refine.hip - logits_refine: exact logits of the best candidates of a coarse head.
//
// The int8 output layer reads the whole head for every sampled row (Muse-Glimmer: 1.27 GiB, 2.2 ms
// of a step), though the sampler only ever draws from a row's best candidates. Here a coarse (2-bit)
// copy of the head has scored the vocabulary first; this op takes each row's R best coarse scores
// among the tokens its mask allows, computes those exactly against the int8 head as logits_gemm_i8
// stores it, and writes them into the row of `logits`, every other column -infinity.
//
// Two launches. Choosing: the row is cut into 8 interleaved slices of 64 columns, one block a slice,
// and each slice gives its R/8 best columns. The union always holds the row's best R/8 and, since
// neighbouring ids fall into different slices, nearly the whole best R. (score, lower id) is one
// 32-bit key without ties, so counting passes of eight bits find the slice's R/8-th best key exactly
// and the choice depends neither on the other rows of the step nor on the order of the waves.
// Scoring: one wave a candidate.
#include "gen_common.h"
#include "gen_chain.h"
#include "gen_softcap.h"
#include "rad_sample.h"
#include <hip/hip_bf16.h>
#include <cstdint>

namespace {
constexpr uint32_t kT = 512, kW = 32, kNW = kT / kW, kS = 8, kMaxR = 1024;

// Order-preserving 16-bit image of a bf16; 0, which no score has, for a NaN.
__device__ __forceinline__ uint32_t rf_key(uint32_t v) {
    if ((v & 0x7fffu) > 0x7f80u) return 0u;
    if (!(v & 0x7fffu)) return 0x8000u;
    return (v & 0x8000u) ? (~v & 0xffffu) : (v | 0x8000u);
}

// A slice's loads of eight columns: its load l is word l % 8 of its piece l / 8.
__device__ __forceinline__ uint32_t rf_at(uint32_t l, uint32_t sl) {
    return ((l >> 3) * kS + sl) * 8u + (l & 7u);
}
// f(key, id) for every column of the slice that may be chosen. The key is the score above the
// column's place in the slice, counted down: a larger key is a better score, or the same score at a
// lower id. `bits` is the row's mask, a set bit an allowed column, or null.
template <class F>
__device__ __forceinline__ void rf_scan(const uint4* __restrict__ r, const uint8_t* __restrict__ bits,
                                        uint32_t sl, uint32_t n, F&& f) {
    auto one = [&](const uint4 v, uint32_t ok, uint32_t l) {
        const uint32_t w[4] = { v.x, v.y, v.z, v.w }, id = 8 * rf_at(l, sl);
#pragma unroll
        for (uint32_t c = 0; c < 8; ++c) {
            const uint32_t k = rf_key(c & 1 ? w[c >> 1] >> 16 : w[c >> 1] & 0xffffu);
            if (k && ((ok >> c) & 1u)) f((k << 16) | (0xffffu - (8 * l + c)), id + c);
        }
    };
    auto allow = [&](uint32_t l) { return bits ? (uint32_t)bits[rf_at(l, sl)] : 0xffu; };
    uint32_t l = threadIdx.x;
    for (; l + 3 * kT < n; l += 4 * kT) {
        uint4 v[4];
        uint32_t ok[4];
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) {
            v[u] = r[rf_at(l + u * kT, sl)];
            ok[u] = allow(l + u * kT);
        }
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) one(v[u], ok[u], l + u * kT);
    }
    for (; l < n; l += kT) one(r[rf_at(l, sl)], allow(l), l);
}

template <class CH>
__global__ __launch_bounds__(kT) void logits_refine_pick(
    const unsigned short* __restrict__ C, const RadSampleParams* __restrict__ P,
    const uint32_t* __restrict__ B, int* __restrict__ ID, float* __restrict__ L, uint32_t R,
    uint32_t V, int mask_rows) {
    if constexpr (CH::on) gen_chain_wait();
    __shared__ uint32_t ph[4][256], suf[256], wt[8], cut, before, fill;
    __shared__ int ids[kMaxR / kS];
    __shared__ uint32_t rank[kMaxR / kS];
    const uint32_t t = threadIdx.x, wave = t / kW, m = blockIdx.x / kS, sl = blockIdx.x % kS;
    const uint32_t r0 = R / kS, n = (V / 64 + kS - 1 - sl) / kS * 8u;
    const int lane = (int)(t & (kW - 1));
    const uint4* const row = (const uint4*)(C + (size_t)m * V);
    float4* const out = (float4*)(L + (size_t)m * V);
    const uint8_t* bits = nullptr;
    if (P && B && (P[m].flags & RAD_SP_MASK) && P[m].mask_row >= 0 && P[m].mask_row < mask_rows)
        bits = (const uint8_t*)(B + (size_t)P[m].mask_row * (V / 32));
    for (uint32_t l = t; l < n; l += kT) {
        const uint32_t j = 2 * rf_at(l, sl);
        out[j] = out[j + 1] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    }
    // The key of the slice's R/8-th best column, eight bits a pass; 0 when no more than R/8 may be
    // chosen. The last two passes only part columns of equal score.
    uint32_t T = 0, pre = 0, left = r0;
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (uint32_t b = t; b < 4 * 256; b += kT) ((uint32_t*)ph)[b] = 0;
        gen_lds_barrier();
        rf_scan(row, bits, sl, n, [&](uint32_t k, uint32_t) {
            const uint32_t q = k >> sh;
            if ((q >> 8) == pre) atomicAdd(&ph[wave >> 2][q & 0xffu], 1u);
        });
        gen_lds_barrier();
        uint32_t x = 0;
        if (t < 256) {
            x = gen_wave_suffix_u32(ph[0][t] + ph[1][t] + ph[2][t] + ph[3][t], lane);
            if (lane == 0) wt[wave] = x;
        }
        gen_lds_barrier();
        if (t < 256) {
            for (uint32_t w = wave + 1; w < 8; ++w) x += wt[w];
            suf[t] = x;
        }
        if (t == 0) { cut = 256; before = 0; }
        gen_lds_barrier();
        // The smallest bin whose running count from the top still fits; it exists once.
        if (t < 256 && suf[t] <= left && (t == 0 || suf[t - 1] > left)) { cut = t; before = suf[t]; }
        gen_lds_barrier();
        const uint32_t b = cut, bf = before;
        gen_lds_barrier();
        if (b == 0) break;                      // only in the first pass: every column fits
        pre = (pre << 8) | (b - 1);
        left -= bf;
        if (!left) { T = (pre + 1) << sh; break; }
    }
    if (t == 0) fill = 0;
    if (t < r0) { ids[t] = -1; rank[t] = 0; }
    gen_lds_barrier();
    rf_scan(row, bits, sl, n, [&](uint32_t k, uint32_t i) {
        if (k >= T) ids[atomicAdd(&fill, 1u)] = (int)i;
    });
    gen_lds_barrier();
    // Ascending ids: a column's place is the number of chosen columns below it.
    const uint32_t i = t % (kMaxR / kS), part = kMaxR / kS / 4, j0 = t / (kMaxR / kS) * part;
    if (i < fill) {
        uint32_t below = 0;
        for (uint32_t j = j0; j < j0 + part && j < fill; ++j) below += ids[j] < ids[i];
        atomicAdd(&rank[i], below);
    }
    gen_lds_barrier();
    if (t < r0) ID[(size_t)m * R + sl * r0 + (t < fill ? rank[t] : t)] = ids[t];
    if constexpr (CH::on) gen_chain_done();
}

// One candidate a wave, 16 waves a block; the sum is logit_rerank's tree over an int8 row.
constexpr int kU = 6;
template <class CH>
__global__ __launch_bounds__(512) void logits_refine_score(
    const unsigned short* __restrict__ X, const int* __restrict__ ID,
    const unsigned char* __restrict__ W, float* __restrict__ L, uint32_t n, uint32_t R, uint32_t V,
    float cap, float inv_cap, long K, long w_ld) {
    if constexpr (CH::on) gen_chain_wait();
    const int lane = threadIdx.x & (kW - 1);
    const uint32_t j = blockIdx.x * 16u + threadIdx.x / kW;
    const int gid = j < n ? ID[j] : -1;
    if (gid >= 0) {
        const uint32_t m = j / R;
        const unsigned short* const xr = X + (size_t)m * K;
        const unsigned char* const wr = W + (size_t)gid * w_ld;
        const unsigned short* const sr = (const unsigned short*)(wr + K);
        float acc = 0.0f;
        for (long kb = 0; kb < K; kb += 512L * kU) {
            const long g0 = kb >> 7, ng = (K - kb) >> 7;
            const uint32_t sl = (lane < 4 * kU && lane < ng) ? (uint32_t)sr[g0 + lane] : 0u;
            uint4 cw[kU], x0[kU], x1[kU];
#pragma unroll
            for (int u = 0; u < kU; ++u) {
                const long k = kb + 512L * u + 16L * lane;
                if (kb + 512L * u < K) {
                    cw[u] = *(const uint4*)(wr + k);
                    x0[u] = *(const uint4*)(xr + k);
                    x1[u] = *(const uint4*)(xr + k + 8);
                }
            }
#pragma unroll
            for (int u = 0; u < kU; ++u) {
                if (kb + 512L * u >= K) break;
                const uint32_t c[4] = { cw[u].x, cw[u].y, cw[u].z, cw[u].w };
                const uint32_t x[8] = { x0[u].x, x0[u].y, x0[u].z, x0[u].w,
                                        x1[u].x, x1[u].y, x1[u].z, x1[u].w };
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    p0 = fmaf((float)((int)(c[d] << 24) >> 24), bf16w_lo(x[2 * d]), p0);
                    p1 = fmaf((float)((int)(c[d] << 16) >> 24), bf16w_hi(x[2 * d]), p1);
                    p2 = fmaf((float)((int)(c[d] << 8) >> 24), bf16w_lo(x[2 * d + 1]), p2);
                    p3 = fmaf((float)((int)c[d] >> 24), bf16w_hi(x[2 * d + 1]), p3);
                }
                const uint32_t s = (uint32_t)__shfl((int)sl, (lane >> 3) + 4 * u, 32);
                acc = fmaf((p0 + p1) + (p2 + p3), gen_bscale(s), acc);
            }
        }
        acc = gen_wave_sum32(acc);
        if (cap > 0.0f) acc = cap * softcap_fast_tanh(acc * inv_cap);
        if (lane == 0) L[(size_t)m * V + gid] = acc;
    }
    if constexpr (CH::on) gen_chain_done();
}
}  // namespace

extern "C" int gen_rad_logits_refine_i8(const RadArgs* a, RadStream s) {
    const RadTensor *x = gen_opt(a, 0), *w = gen_opt(a, 1), *c = gen_opt(a, 2), *p = gen_opt(a, 3),
                    *b = gen_opt(a, 4), *id = gen_opt(a, 5), *y = gen_opt(a, 6);
    if (!x || !w || !c || !id || !y || (b && !p)) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_I8 || c->dtype != RAD_BF16 || id->dtype != RAD_I32 ||
        y->dtype != RAD_F32 || (b && b->dtype != RAD_I32 && b->dtype != RAD_U32))
        return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(x) || !gen_contig(c) || !gen_contig(id) || !gen_contig(y) || !gen_contig(w) ||
        (p && !gen_contig(p)) || (b && !gen_contig(b)))
        return GEN_NO(RAD_E_STRIDE);
    const long long K = gen_geti_or(a, "n_embd", 0), V = gen_geti_or(a, "n_vocab", 0),
                    R = gen_geti_or(a, "R", 0), M = x->shape[0];
    if (M < 1 || R < 1 || R > (long long)kMaxR || R % kS || K < 512 || K % 512 ||
        V < 64 * kS || V % 64 || V > 65536 * kS)
        return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(x) < M * K || gen_numel(c) < M * V || gen_numel(id) < M * R || gen_numel(y) < M * V ||
        (p && gen_numel(p) * 4 < M * (long long)sizeof(RadSampleParams)))
        return GEN_NO(RAD_E_SHAPE);
    const float cap = (float)gen_getf(a, "cap", 0.0);
    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    const int rc = GEN_EMIT(s, ch ? logits_refine_pick<r4dchain> : logits_refine_pick<GenUnchained>,
                            dim3((unsigned)(M * kS)), dim3(kT), 0, (const unsigned short*)gen_addr(c),
                            (const RadSampleParams*)(p ? gen_addr(p) : 0),
                            (const uint32_t*)(b ? gen_addr(b) : 0), (int*)gen_addr(id),
                            (float*)gen_addr(y), (uint32_t)R, (uint32_t)V,
                            b ? (int)(gen_numel(b) / (V / 32)) : 0);
    if (rc) return rc;
    return GEN_EMIT(s, ch ? logits_refine_score<r4dchain> : logits_refine_score<GenUnchained>,
                    dim3((unsigned)((M * R + 15) / 16)), dim3(512), 0,
                    (const unsigned short*)gen_addr(x), (const int*)gen_addr(id),
                    (const unsigned char*)gen_addr(w), (float*)gen_addr(y), (uint32_t)(M * R),
                    (uint32_t)R, (uint32_t)V, cap, cap > 0.0f ? 1.0f / cap : 0.0f, (long)K,
                    (long)gen_lm_row_bytes((int64_t)K));
}
