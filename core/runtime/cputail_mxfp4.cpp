/* cputail_mxfp4.cpp -- see cputail_mxfp4.h. Baseline-compiled with per-function targets: nothing
 * above x86-64 runs before the level check. */
#include "cputail_mxfp4.h"

#include "rad_plugin.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#define CTMX_X86 1
#endif

namespace rad {
namespace ctmx {

namespace {

/* ---- tables ------------------------------------------------------------------------------- */

/* The e2m1 value doubled, by nibble: {0, .5, 1, 1.5, 2, 3, 4, 6} x 2 with the sign in bit 3
 * (nibble 8 is -0, which reads as 0). */
const int8_t kFp4x2[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

struct Tables {
    float   e8m0[256];      /* rad_e8m0_to_f32: 2^(e-127), code 0 = 2^-127, 255 = NaN */
    int32_t e4m3u[256];     /* the E4M3 value in units of 2^-10 (an integer below 2^19); NaN codes 0 */
    Tables() {
        for (int e = 0; e < 256; ++e) e8m0[e] = rad_e8m0_to_f32((uint8_t)e);
        for (int c = 0; c < 256; ++c) {
            const int ex = (c >> 3) & 15, m = c & 7;
            int32_t v;
            if (ex == 15 && m == 7) v = 0;                  /* NaN */
            else v = ex == 0 ? 2 * m : (8 + m) << ex;       /* subnormal m * 2^-9; normal (8 + m) * 2^(ex - 10) */
            e4m3u[c] = (c & 0x80) ? -v : v;
        }
    }
};
const Tables& tab() {
    static const Tables t;
    return t;
}

constexpr float kUnit = 0x1p-11f;   /* activation 2^-10 times the doubled weight */

/* The fold of eight f32 lanes both levels use: lane i + lane i+4, then 0+2 and 1+3, then those. */
inline float fold8(const float* a) {
    const float t0 = a[0] + a[4], t1 = a[1] + a[5], t2 = a[2] + a[6], t3 = a[3] + a[7];
    const float u0 = t0 + t2, u1 = t1 + t3;
    return u0 + u1;
}

/* ---- scalar level: the reference, in the AVX2 level's lane order -------------------------- */

void dot_scalar(const Wt& w, int n0, int n1, int nr, const Planes* a, float* out, int ld) {
    const Tables& T = tab();
    const int nb = w.K / kGroup;
    for (int n = n0; n < n1; ++n) {
        const uint8_t* row = w.codes + (int64_t)n * w.code_pitch;
        const uint8_t* sc = w.e8m0 + (int64_t)n * w.scale_pitch;
        for (int r = 0; r < nr; ++r) {
            float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int b = 0; b < nb; ++b) {
                int8_t wv[32];
                for (int j = 0; j < 16; ++j) {
                    wv[2 * j] = kFp4x2[row[b * 16 + j] & 15];
                    wv[2 * j + 1] = kFp4x2[row[b * 16 + j] >> 4];
                }
                const int16_t* lo = a[r].lo + b * 32;
                const int16_t* hi = a[r].hi + b * 32;
                const float S = a[r].sa[b] * T.e8m0[sc[b]];
                for (int j = 0; j < 8; ++j) {
                    const int32_t l = lo[2 * j] * wv[2 * j] + lo[2 * j + 1] * wv[2 * j + 1] +
                                      lo[16 + 2 * j] * wv[16 + 2 * j] +
                                      lo[17 + 2 * j] * wv[17 + 2 * j];
                    const int32_t h = hi[2 * j] * wv[2 * j] + hi[2 * j + 1] * wv[2 * j + 1] +
                                      hi[16 + 2 * j] * wv[16 + 2 * j] +
                                      hi[17 + 2 * j] * wv[17 + 2 * j];
                    const int32_t s = (int32_t)((uint32_t)h << 8) + l;
                    acc[j] = std::fmaf((float)s * kUnit, S, acc[j]);
                }
            }
            out[(int64_t)r * ld + (n - n0)] = fold8(acc);
        }
    }
}

#ifdef CTMX_X86
/* ---- AVX2 level ---------------------------------------------------------------------------- */

__attribute__((target("avx2,fma"))) inline void fp4_to_i16(const uint8_t* p, __m256i& w0,
                                                           __m256i& w1) {
    const __m128i lut = _mm_loadu_si128((const __m128i*)kFp4x2);
    const __m128i b = _mm_loadu_si128((const __m128i*)p), mk = _mm_set1_epi8(0x0f);
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(b, mk));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b, 4), mk));
    w0 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(lo, hi));    /* elements 0..15 in k order */
    w1 = _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(lo, hi));    /* elements 16..31 */
}

template <int NR>
__attribute__((target("avx2,fma"))) void dot_avx2_t(const Wt& w, int n0, int n1, const Planes* a,
                                                    float* out, int ld) {
    const float* e8 = tab().e8m0;
    const int nb = w.K / kGroup;
    const __m256 unit = _mm256_set1_ps(kUnit);
    for (int n = n0; n < n1; ++n) {
        const uint8_t* row = w.codes + (int64_t)n * w.code_pitch;
        const uint8_t* sc = w.e8m0 + (int64_t)n * w.scale_pitch;
        if (n + 8 < n1) _mm_prefetch((const char*)(row + 8 * w.code_pitch), _MM_HINT_T0);
        __m256 acc[NR];
        for (int r = 0; r < NR; ++r) acc[r] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            __m256i w0, w1;
            fp4_to_i16(row + b * 16, w0, w1);
            const float es = e8[sc[b]];
            for (int r = 0; r < NR; ++r) {
                const int16_t* lo = a[r].lo + b * 32;
                const int16_t* hi = a[r].hi + b * 32;
                const __m256i l = _mm256_add_epi32(
                    _mm256_madd_epi16(w0, _mm256_loadu_si256((const __m256i*)lo)),
                    _mm256_madd_epi16(w1, _mm256_loadu_si256((const __m256i*)(lo + 16))));
                const __m256i h = _mm256_add_epi32(
                    _mm256_madd_epi16(w0, _mm256_loadu_si256((const __m256i*)hi)),
                    _mm256_madd_epi16(w1, _mm256_loadu_si256((const __m256i*)(hi + 16))));
                const __m256i s = _mm256_add_epi32(_mm256_slli_epi32(h, 8), l);
                const __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(s), unit);
                acc[r] = _mm256_fmadd_ps(f, _mm256_set1_ps(a[r].sa[b] * es), acc[r]);
            }
        }
        for (int r = 0; r < NR; ++r) {
            /* lane i + lane i+4, then 0+2 and 1+3, then those: fold8 */
            const __m128 t = _mm_add_ps(_mm256_castps256_ps128(acc[r]),
                                        _mm256_extractf128_ps(acc[r], 1));
            const __m128 u = _mm_add_ps(t, _mm_movehl_ps(t, t));
            out[(int64_t)r * ld + (n - n0)] =
                _mm_cvtss_f32(_mm_add_ss(u, _mm_movehdup_ps(u)));
        }
    }
}

void dot_avx2(const Wt& w, int n0, int n1, int nr, const Planes* a, float* out, int ld) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_avx2_t<4>(w, n0, n1, a + r, out + (int64_t)r * ld, ld);
    switch (nr - r) {
        case 3: dot_avx2_t<3>(w, n0, n1, a + r, out + (int64_t)r * ld, ld); break;
        case 2: dot_avx2_t<2>(w, n0, n1, a + r, out + (int64_t)r * ld, ld); break;
        case 1: dot_avx2_t<1>(w, n0, n1, a + r, out + (int64_t)r * ld, ld); break;
        default: break;
    }
}
#endif  /* CTMX_X86 */

std::atomic<int> g_level{ -1 };

}  // namespace

/* ---- levels -------------------------------------------------------------------------------- */

int detect_level() {
    static const int lvl = [] {
#ifdef CTMX_X86
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return (int)kAvx2;
#endif
        return (int)kScalar;
    }();
    return lvl;
}

int level() {
    const int l = g_level.load(std::memory_order_relaxed);
    return l < 0 ? detect_level() : l;
}

int force_level(int lvl) {
    const int top = detect_level();
    if (lvl > top) lvl = top;
    if (lvl < 0) lvl = 0;
    g_level.store(lvl, std::memory_order_relaxed);
    return lvl;
}

const char* level_name(int lvl) { return lvl == kAvx2 ? "avx2" : lvl == kScalar ? "scalar" : "?"; }

/* ---- the pieces ---------------------------------------------------------------------------- */

int prep_planes(const uint8_t* q, int K, int16_t* lo, int16_t* hi) {
    const int32_t* u = tab().e4m3u;
    int nan = 0;
    for (int k = 0; k < K; ++k) {
        const uint8_t c = q[k];
        nan += ((c & 0x7f) == 0x7f);
        const int32_t v = u[c];
        hi[k] = (int16_t)(v >> 8);          /* arithmetic: floor */
        lo[k] = (int16_t)(v & 255);
    }
    return nan;
}

void dot_rows(int lvl, const Wt& w, int n0, int n1, int nr, const Planes* a, float* out, int ld) {
    if (nr <= 0 || n1 <= n0) return;
#ifdef CTMX_X86
    if (lvl >= kAvx2 && detect_level() >= kAvx2) {
        dot_avx2(w, n0, n1, nr, a, out, ld);
        return;
    }
#endif
    dot_scalar(w, n0, n1, nr, a, out, ld);
}

namespace {

/* The card's activation (libr4d/r4d_moe_mxfp4.hip mx_relu2c_f32 and r4d_nemochonk_elem_bf16.hip):
 * relu, bf16, limit * tanh(v / limit), bf16 when `round`, square, bf16. */
inline float bf16r(float x) { return rad_bf16_to_f32(rad_f32_to_bf16(x)); }

inline float relu2c(float y, float limit, float neg_k, float small_thr, int round) {
    const float yp = (y <= 0.0f) ? 0.0f : y;       /* NaN passes through */
    const float v = bf16r(yp);
    float t;
    if (v < small_thr) {
        t = v;
    } else {
        const float e = std::exp2(v * neg_k);
        t = std::fma(-limit, e, limit) / (1.0f + e);
    }
    if (round) t = bf16r(t);
    return bf16r(t * t);
}

}  // namespace

namespace {

/* One group of 32 values to a power-of-two scale and E4M3 codes (libr4d/r4d_moe_mxfp4.hip
 * mx_quant32_from_lds): scale = the power of two at or above amax / 448 (1 for an all-zero group),
 * codes = e4m3(v / scale) clamped at 448; the reciprocal of a power of two is exact. */
inline void quant_group(const float* v, uint8_t* q, float* s) {
    /* A NaN in the group stays NaN: scale NaN and every code S1111111 (the card's NaN stays NaN too,
     * K8.md 3.3), so the second projection's outputs for the row are NaN rather than a quiet number. */
    for (int i = 0; i < kGroup; ++i)
        if (v[i] != v[i]) {
            *s = __builtin_nanf("");
            std::memset(q, 0x7f, kGroup);
            return;
        }
    float am = 0.0f;
    for (int i = 0; i < kGroup; ++i) {
        const float m = std::fabs(v[i]);
        if (m > am) am = m;                          /* NaN never wins, as fmaxf */
    }
    float sc = 1.0f;
    if (am > 0.0f) {
        float raw = am * (1.0f / 448.0f);
        if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
        uint32_t bits;
        std::memcpy(&bits, &raw, 4);
        if (bits > 0x7f000000u) bits = 0x7f000000u;
        bits = (bits + 0x7fffffu) & 0x7f800000u;
        std::memcpy(&sc, &bits, 4);
    }
    *s = sc;
    uint32_t sb;
    std::memcpy(&sb, &sc, 4);
    const uint32_t ib = sb == 0x7f000000u ? 0x00400000u : (0x7f000000u - sb);
    float isc;
    std::memcpy(&isc, &ib, 4);
    for (int i = 0; i < kGroup; ++i) {
        float c = v[i] * isc;
        c = c > 448.0f ? 448.0f : (c < -448.0f ? -448.0f : c);
        q[i] = rad_f32_to_fp8e4m3(c);
    }
}

}  // namespace

void quant_row(const float* v, int cols, uint8_t* q, float* s) {
    for (int g = 0; g < cols / kGroup; ++g) quant_group(v + g * kGroup, q + g * kGroup, s + g);
}

void relu2_quant_row(const float* h, int cols, const Relu2& p, uint8_t* q, float* s) {
    const float limit = p.limit;
    const float neg_k = -2.8853900817779268147f / limit;   /* -2 log2(e) / limit */
    const float small_thr = 0.004f * limit;
    for (int g = 0; g < cols / kGroup; ++g) {
        float v[kGroup];
        for (int i = 0; i < kGroup; ++i)
            v[i] = relu2c(h[g * kGroup + i], limit, neg_k, small_thr, p.round);
        quant_group(v, q + g * kGroup, s + g);
    }
}

namespace {
inline double e2m1_double(unsigned nib) {
    static const double v[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const double m = v[nib & 7u];
    return (nib & 8u) ? -m : m;
}
/* x to bf16 by round to nearest even on the double itself (no float step in between). */
inline uint16_t bf16_exact(double x) {
    if (x != x) return 0x7fc0;
    if (x == 0.0) return std::signbit(x) ? 0x8000 : 0;
    int e = 0;
    const double m = std::frexp(std::fabs(x), &e);          /* [0.5, 1) */
    const double r = std::nearbyint(std::ldexp(m, 8));      /* 8 significant bits, ties to even */
    const float f = (float)std::ldexp(r, e - 8);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint16_t h = (uint16_t)(u >> 16);
    return x < 0 ? (uint16_t)(h | 0x8000u) : h;
}
/* sum over K of the weights of row n times the decoded activation, one E8M0 and one scale per 32. */
double dot_double(const Wt& w, int n, const double* a, const float* sa) {
    double acc = 0.0;
    const uint8_t* c = w.codes + (int64_t)n * w.code_pitch;
    const uint8_t* e = w.e8m0 + (int64_t)n * w.scale_pitch;
    for (int g = 0; g < w.K / kGroup; ++g) {
        double s = 0.0;
        for (int j = 0; j < kGroup; ++j) {
            const int k = g * kGroup + j;
            const unsigned nib = (k & 1) ? (c[k >> 1] >> 4) : (c[k >> 1] & 15u);
            s += e2m1_double(nib) * a[k];
        }
        acc += s * std::ldexp(1.0, (int)e[g] - 127) * (double)sa[g];
    }
    return acc;
}
}  // namespace

void exact_expert_row(const Wt& w1, const Wt& w2, const uint8_t* aq, const float* sa, const Relu2& p,
                      uint16_t* out) {
    std::vector<double> a((size_t)w1.K), hq((size_t)w2.K);
    for (int k = 0; k < w1.K; ++k) a[(size_t)k] = (double)rad_fp8e4m3_to_f32(aq[k]);
    std::vector<float> h((size_t)w1.N), sq((size_t)w1.N / kGroup);
    std::vector<uint8_t> q((size_t)w1.N);
    for (int n = 0; n < w1.N; ++n)
        h[(size_t)n] = rad_bf16_to_f32(bf16_exact(dot_double(w1, n, a.data(), sa)));
    relu2_quant_row(h.data(), w1.N, p, q.data(), sq.data());
    for (int k = 0; k < w2.K; ++k) hq[(size_t)k] = (double)rad_fp8e4m3_to_f32(q[(size_t)k]);
    for (int n = 0; n < w2.N; ++n) out[n] = bf16_exact(dot_double(w2, n, hq.data(), sq.data()));
}

void to_bf16(const float* x, int n, uint16_t* out) {
    for (int i = 0; i < n; ++i) out[i] = rad_f32_to_bf16(x[i]);
}

void expert_row(int lvl, const Wt& w1, const Wt& w2, const Planes& a, const Relu2& p,
                float* scratch_h, uint8_t* scratch_q, float* scratch_s, int16_t* scratch_lo,
                int16_t* scratch_hi, uint16_t* out) {
    dot_rows(lvl, w1, 0, w1.N, 1, &a, scratch_h, w1.N);
    relu2_quant_row(scratch_h, w1.N, p, scratch_q, scratch_s);
    (void)prep_planes(scratch_q, w1.N, scratch_lo, scratch_hi);
    const Planes b{ scratch_lo, scratch_hi, scratch_s };
    /* The second projection's f32 rows reuse scratch_h's front (N2 <= N1). */
    dot_rows(lvl, w2, 0, w2.N, 1, &b, scratch_h, w2.N);
    to_bf16(scratch_h, w2.N, out);
}

void pass_stage1_item(const Pass& p, int j, int g0, int g1) {
    const PassJob& job = p.jobs[j];
    if (g1 <= g0) return;
    const int nr = job.n < kMaxRows ? job.n : kMaxRows;       /* the tail's pass bound: n <= kMaxRows */
    Planes in[kMaxRows];
    for (int i = 0; i < nr; ++i) in[i] = p.act[p.tok[job.row0 + i]];
    dot_rows(p.lvl, job.w1, g0 * kGroup, g1 * kGroup, nr, in, p.h + (int64_t)job.row0 * p.ld1 + g0 * kGroup,
             (int)p.ld1);
    for (int i = 0; i < nr; ++i) {
        const int64_t row = job.row0 + i;
        const int c0 = g0 * kGroup, cn = (g1 - g0) * kGroup;
        relu2_quant_row(p.h + row * p.ld1 + c0, cn, p.relu2, p.q + row * p.ld1 + c0,
                        p.s + row * (p.ld1 / kGroup) + g0);
        (void)prep_planes(p.q + row * p.ld1 + c0, cn, p.lo + row * p.ld1 + c0, p.hi + row * p.ld1 + c0);
    }
}

void pass_stage2_item(const Pass& p, int j, int m0, int m1) {
    const PassJob& job = p.jobs[j];
    if (m1 <= m0) return;
    const int nr = job.n < kMaxRows ? job.n : kMaxRows;
    Planes in[kMaxRows];
    for (int i = 0; i < nr; ++i) {
        const int64_t row = job.row0 + i;
        in[i] = Planes{ p.lo + row * p.ld1, p.hi + row * p.ld1, p.s + row * (p.ld1 / kGroup) };
    }
    dot_rows(p.lvl, job.w2, m0, m1, nr, in, p.o + (int64_t)job.row0 * p.ld2 + m0, (int)p.ld2);
    for (int i = 0; i < nr; ++i) {
        const int64_t row = job.row0 + i;
        to_bf16(p.o + row * p.ld2 + m0, m1 - m0, p.out + row * p.out_ld + m0);
    }
}

void pass_stage1(const Pass& p, int t, int T) {
    for (int j = 0; j < p.n_jobs; ++j) {
        const int G = p.jobs[j].w1.N / kGroup;
        pass_stage1_item(p, j, (int)((int64_t)t * G / T), (int)((int64_t)(t + 1) * G / T));
    }
}

void pass_stage2(const Pass& p, int t, int T) {
    for (int j = 0; j < p.n_jobs; ++j) {
        const int N = p.jobs[j].w2.N;
        pass_stage2_item(p, j, (int)((int64_t)t * N / T), (int)((int64_t)(t + 1) * N / T));
    }
}

}  // namespace ctmx
}  // namespace rad
