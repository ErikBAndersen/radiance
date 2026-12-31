// r4d_gemm_wpa8i8_tiled.hip - r4d_gemm_w4a8i8_tiled / r4d_gemm_w5a8i8_tiled: the 4- and 5-bit asymmetric
// weight x int8 activation GEMM for prefill row counts, gfx1201.  C[M,N] = A[M,K] @ dequant(Wq)[N,K]^T with
//
//     dequant(Wq)[n][k] = scale[n][k/128] * (code[n][k] - zero[n][k/128]),   code in 0..15 or 0..31
//
// (ParoQuant's int4 (z-lab) and int5, after the activation is rotated by givens_dense_quant) in
// 16x16x16 int8 WMMA, which issues at the fp8 rate. The f16 skinny kernel for these weights
// (r4d_gemm_w5a16_nt_m64) is capped by the f16 matrix instruction at about 75 TF/s. Arrangement as in
// r4d_gemm_mxfp4a8_tiled.hip:
//
//   * a 256 x 64 tile (4 x 2 waves, 4 x 2 fragments each); the activation is re-tiled by
//     r4d_mxfp4a8_tile_a into fragment order (one 16 x 16 fragment = 256 bytes) in the op's scratch and
//     read straight into registers; the weight slab is staged through LDS;
//   * a slab is one scale group (128 of K = 8 WMMA steps): the int32 accumulators restart each slab and
//     are folded into the float total as slab * (a_scale[row][g] * w_scale[col][g]), since the weight
//     scale varies by column;
//   * a partitioned weight (pb1/pb2) is one launch per part over windows of the planes.
//
// Why int8, not fp8: (code - zero) is -15..15 (int4) or -31..31 (int5), exact in int8, so staging is a
// byte-wise subtract; e4m3's three mantissa bits stop at 16. The activation is int8 with one scale per
// (row, 128 of K): after rotation a group is flat, so 127 uniform levels beat e4m3's relative 2^-4 for
// nearly every element (perplexity equals the f16 path's). Accumulators are exact int32: a slab is 128
// products of at most 31 * 127.
//
// The weight words a thread stages (the nibbles, the fifth bits, the zero word) are loaded a slab ahead,
// into registers, right after the staging barrier, so their DRAM round trip runs under the slab's WMMAs
// instead of in front of the next unpack (as r4d_gemm_mxfp4a8_tiled.hip does). The slab's weight scales
// are loaded after the WMMAs, just before the fold: held from the top of the slab next to the words, a
// 256 x 64 tile needs 240+ VGPRs (spills, and 5 waves a SIMD instead of 6); loaded late it stays at 6
// waves without spills. Same fold, same WMMA order: bit for bit.
//
// Staging: for a code byte c (0..31) and zero z (0..31), (c | 0x80) - z = 128 + (c - z) never drops
// below 97 or borrows across bytes, and XOR 0x80 gives the two's complement byte of (c - z). Three ALU
// ops per dword of four weights.
//
// Weight blob as r4d_gemm_w5a16_nt_m64's (BITS 5): the nibble plane (w4's fragment order), then the
// fifth bits, one dword per (n-tile, 64 of K, lane): byte s = k step s, bit e = element e. BITS 4 is the
// nibble plane alone. The scale operand is the f16 kernel's dword plane [N/16][K/128][16]: f16 scale
// low, -(1024 + zero) high.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_common.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

#define R4D_WPT_PAD   8         // LDS row pad: 16 lanes reading rows 136 B apart
#define R4D_WPT_LBK   128       // one scale group a slab
#define R4D_WPT_GSM   4         // arm 0: row blocks walked together per column block

// Tile arms (the row's `arm` axis): TM x TN fragments a wave, WM x WN waves a block. Arm 0 is the
// prefill tile (256 x 64, eight waves), a kernel of its own (r4d_gemm_wpa8i8_prompt_kernel). A prefill
// chunk fills it; a decode step of 32..256 rows does not: its time is the weight's trip through the
// block, flat in M, and a 256-row block over 128 rows computes half padding. The smaller arms cut BM to
// the batch and BN with it, multiplying the blocks a narrow N gets (N / 64 = 80 at N = 5120 is a third
// of the card). Each arm needs 2 * TN % WM == 0 (the weight slab splits evenly over the block's threads).
#define WPT_ARMS(X) \
  X(1, 4, 2, 2, 4) X(2, 4, 2, 2, 2) X(3, 4, 1, 2, 2) \
  X(4, 2, 2, 2, 4) X(5, 2, 2, 2, 2) X(6, 2, 1, 2, 2) X(7, 2, 2, 1, 4) X(8, 2, 1, 1, 2)

typedef int      wpt_v2i  __attribute__((ext_vector_type(2)));
typedef int      wpt_v8i  __attribute__((ext_vector_type(8)));
typedef unsigned wpt_u4   __attribute__((ext_vector_type(4)));

// 4 bits -> bit 4 of each byte: the fifth bits of four elements, in the position above their nibbles
static __device__ __forceinline__ unsigned wpt_spread16(unsigned n) {
  return ((n * 0x00204081u) & 0x01010101u) << 4;
}

// four code bytes (0..31) and the zero point in every byte -> the four bytes of (code - zero), signed
static __device__ __forceinline__ unsigned wpt_sub_zero(unsigned codes4, unsigned zz) {
  return ((codes4 | 0x80808080u) - zz) ^ 0x80808080u;
}

template <int BITS, int TM, int TN, int WM, int WN>
__global__ __launch_bounds__(WM * WN * 32) void r4d_gemm_wpa8i8_tiled_kernel(
    const unsigned char* __restrict__ AT, const float* __restrict__ As,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Whi, const unsigned* __restrict__ Wsz,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int as_rs, int ldc) {
  constexpr int NTHR = WM * WN * 32, BMF = WM * TM * 16;
  constexpr int LBK = R4D_WPT_LBK, NS = LBK / 16, STR = LBK + R4D_WPT_PAD, BNF = WN * TN * 16;
  constexpr int NTILES_T = BNF / 16, TOT_SLOTS = NTILES_T * NS * 32;
  // A thread stages one lane's 16 bytes of a 64-wide k block (four k steps of one weight row, as the
  // plane is laid out: dword (t, kb, lane, s)), so a slab of two blocks is TOT_SLOTS / 4 reads.
  constexpr int NW = TOT_SLOTS / 4 / NTHR;
  static_assert(NW * NTHR * 4 == TOT_SLOTS, "the W tile must split evenly over the block");
  __shared__ unsigned char sW[BNF * STR];

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave / WN, wn = wave % WN;
  const int col = lane & 15, kb8 = (lane >> 4) * 8;
  const int m0 = blockIdx.y * BMF, n0 = blockIdx.x * BNF;
  const int ksteps = K / 16, kpb = K / 64, Mt = (M + 15) >> 4, nsz = K / 128;
  const int ntile_last = N / 16 - 1;

  const unsigned char* abase[TM];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    int mt = (m0 >> 4) + wm * TM + i;
    mt = mt < Mt - 1 ? mt : Mt - 1;
    abase[i] = AT + (size_t)__builtin_amdgcn_readfirstlane(mt) * (size_t)ksteps * 256;
  }
  const unsigned int aoff = (unsigned int)lane * 8;

  // The activation scales this lane folds with: one per M fragment, at the row its accumulators hold.
  const float* __restrict__ arow[TM];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    int m = m0 + wm * TM * 16 + i * 16 + col;
    m = m < M ? m : M - 1;
    arow[i] = As + (size_t)m * as_rs;
  }

  // The W reads this thread makes, fixed across slabs: lane `wl` of n-tile `wt` (clamped to the last
  // real tile), 64-wide k block `wkb` of the slab, staged to the LDS row `wrow` at half `whalf`.
  int wrow[NW], wkb[NW], whalf[NW], wt[NW], wlane[NW];
#pragma unroll
  for (int it = 0; it < NW; ++it) {
    const int idx = it * NTHR + tid;
    wlane[it] = idx & 31;
    wkb[it] = (idx >> 5) & 1;
    const int ntl = (idx >> 5) >> 1;
    wrow[it] = ntl * 16 + (wlane[it] & 15);
    whalf[it] = wlane[it] >> 4;
    const int t = (n0 >> 4) + ntl;
    wt[it] = t < ntile_last ? t : ntile_last;
  }

  float tot[TM][TN][8];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) tot[i][j][e] = 0.f;

  // The slab's weight words, loaded a slab ahead (the first one here).
  wpt_u4 wvn[NW];
  unsigned hbn[NW], szn[NW];
  auto wload = [&](int k0_, int g_) {
#pragma unroll
    for (int it = 0; it < NW; ++it) {
      const size_t blk = (size_t)wt[it] * kpb + k0_ / 64 + wkb[it];
      wvn[it] = *(const wpt_u4*)&Wq[blk * 128 + wlane[it] * 4];
      if constexpr (BITS == 5) hbn[it] = Whi[blk * 32 + wlane[it]];   // byte s: the fifth bits of k step s
      szn[it] = Wsz[((size_t)wt[it] * nsz + g_) * 16 + (wlane[it] & 15)];
    }
  };
  wload(0, 0);

  for (int k0 = 0, g = 0; k0 < K; k0 += LBK, ++g) {
    // A fragments for the slab, one clause, consumed only at the WMMAs.
    wpt_v2i af[TM][NS];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int st = 0; st < NS; ++st)
        af[i][st] = *(const wpt_v2i*)(abase[i] +
                                      (aoff + (unsigned int)(k0 * 16) + (unsigned int)(st * 256)));
    // The activation scales of this slab, issued ahead of the staging that hides their latency.
    float sa[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) sa[i] = arow[i][g];
    // W slab -> LDS as int8 (code - zero), by true k.  A dword's element e is nibble 2e (e < 4) or
    // 2(e-4)+1, and k = 8*(e>>2) + 4*(lane>>4) + (e&3): a lane writes its elements 0..3 at
    // k = 4*(lane>>4) and 4..7 at +8, and the WMMA reads eight consecutive bytes.
#pragma unroll
    for (int it = 0; it < NW; ++it) {
      const wpt_u4 wv = wvn[it];
      const unsigned hb4 = BITS == 5 ? hbn[it] : 0u;
      const unsigned zz = ((szn[it] >> 16) & 0x1Fu) * 0x01010101u;   // high half is -(1024 + zero) in f16
#pragma unroll
      for (int s_ = 0; s_ < 4; ++s_) {
        const unsigned w = wv[s_];
        unsigned cl = w & 0x0F0F0F0Fu, ch = (w >> 4) & 0x0F0F0F0Fu;      // elements 0..3, 4..7
        if constexpr (BITS == 5) {
          const unsigned hb = (hb4 >> (8 * s_)) & 0xFFu;
          cl |= wpt_spread16(hb & 15u);
          ch |= wpt_spread16(hb >> 4);
        }
        unsigned char* d = &sW[wrow[it] * STR + (wkb[it] * 4 + s_) * 16 + whalf[it] * 4];
        *(unsigned*)d = wpt_sub_zero(cl, zz);
        *(unsigned*)(d + 8) = wpt_sub_zero(ch, zz);
      }
    }
    lds_barrier();
    if (k0 + LBK < K) wload(k0 + LBK, g + 1);   // the next slab's weight flies across this slab's WMMAs

    wpt_v8i gacc[TM][TN];
#pragma unroll
    for (int step = 0; step < NS; ++step) {
      const int kk = step * 16 + kb8;
      wpt_v2i wf[TN];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const unsigned char* p = &sW[(wn * TN * 16 + j * 16 + col) * STR + kk];
        wf[j][0] = *(const int*)p; wf[j][1] = *(const int*)(p + 4);
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          gacc[i][j] = step == 0
              ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, wf[j], true, af[i][step], (wpt_v8i)(0), false)
              : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, wf[j], true, af[i][step], gacc[i][j], false);
    }
    // The weight scales of this slab, loaded only now: held from the top of the slab they would not fit
    // next to the words held ahead.
    float ws[TN][8];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int t = (n0 + wn * TN * 16 + j * 16) >> 4;
      t = t < ntile_last ? t : ntile_last;
      const wpt_u4* p = (const wpt_u4*)(Wsz + ((size_t)t * nsz + g) * 16 + kb8);
      const wpt_u4 v0 = p[0], v1 = p[1];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        ws[j][e]     = __half2float(__ushort_as_half((unsigned short)(v0[e] & 0xFFFFu)));
        ws[j][4 + e] = __half2float(__ushort_as_half((unsigned short)(v1[e] & 0xFFFFu)));
      }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) tot[i][j][e] = fmaf((float)gacc[i][j][e], sa[i] * ws[j][e], tot[i][j][e]);
    lds_barrier();
  }

#pragma unroll
  for (int j = 0; j < TN; ++j) {
    const int nb = n0 + wn * TN * 16 + j * 16 + kb8;
    if (nb >= N) continue;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int m = m0 + wm * TM * 16 + i * 16 + col;
      if (m >= M) continue;
      union { __hip_bfloat16 h[8]; wpt_u4 v; } o;
#pragma unroll
      for (int e = 0; e < 8; ++e) o.h[e] = (__hip_bfloat16)tot[i][j][e];
      *(wpt_u4*)(C + (size_t)m * ldc + nb) = o.v;
    }
  }
}

static bool wpa8i8_arm_ok(int arm) {
#define X(id, tm, tn, wm, wn) if (arm == id) return true;
  WPT_ARMS(X)
#undef X
  return false;
}

template <int BITS>
static void wpa8i8_launch(long at, long ascale, long wq, long whi, long wsz, long c, int M, int K, int N,
                          int as_rs, long stream, int ldc, int arm) {
  if (M < 1) throw std::runtime_error("r4d gemm_wpa8i8_tiled: M must be >= 1");
  if (N < 16 || N % 16) throw std::runtime_error("r4d gemm_wpa8i8_tiled: N must be a multiple of 16");
  if (K % R4D_WPT_LBK) throw std::runtime_error("r4d gemm_wpa8i8_tiled: K must be a multiple of 128");
  if (!wpa8i8_arm_ok(arm)) throw std::runtime_error("r4d gemm_wpa8i8_tiled: no such tile arm");
  hipStream_t st = (hipStream_t)stream;
#define X(id, tm, tn, wm, wn)                                                                         \
  if (arm == id) {                                                                                     \
    static_assert((2 * tn) % wm == 0, "arm " #id ": the weight slab must split over the block");       \
    const int bnf = wn * tn * 16, bmf = wm * tm * 16;                                                  \
    dim3 grid((N + bnf - 1) / bnf, (M + bmf - 1) / bmf), block(wm * wn * 32);                          \
    hipLaunchKernelGGL((r4d_gemm_wpa8i8_tiled_kernel<BITS, tm, tn, wm, wn>), grid, block, 0, st,       \
                       (const unsigned char*)at, (const float*)ascale, (const unsigned*)wq,            \
                       (const unsigned*)whi, (const unsigned*)wsz, (__hip_bfloat16*)c, M, K, N, as_rs, \
                       ldc);                                                                            \
  }
  WPT_ARMS(X)
#undef X
}

// ---- the prompt tile ----------------------------------------------------------------------------
// Arm 0, 256 x 64: the kernel above at (4, 2, 4, 2) in WMMA order and fold, so the same bits, with less
// around the matrix work. The card runs this loop at its power limit, so every instruction and every
// register bank conflict saved is speed.
//
//   * The int32 accumulator starts a slab at the bits of the float 1 / (2 pi), an inline constant. Its
//     last place there is 2^-26, so the bits read as a float are start + sum * 2^-26 while the sum stays
//     within -2292099 .. 6096508 (here at most 128 * 63 * 128), and one subtraction gives sum * 2^-26
//     exactly. The re-tiled activation scale carries the 2^26. The fold is v_sub, v_mul, v_fmac, each of
//     which pairs (v_dual_*); v_cvt_f32_i32 and v_fma_mix_f32 have no dual-issue form on gfx1201.
//   * A staged weight byte is code - zero + 2^BITS, unsigned, so the unpack is and / shift / add with no
//     borrow to guard. What that adds to a sum is 2^BITS * (the row's activation codes of the slab); the
//     re-tile sums those and folds them into the value the fold subtracts.
//   * The re-tile also writes the weight's scales as f32 and its zero points as bytes ready to add, once
//     a call instead of once a row block.
//   * Two K steps of activation are one 16-byte load, and three pairs of steps are in flight, not the whole
//     slab: 219 VGPRs, six waves a SIMD.
//   * A global address is a wave-uniform base plus a 32-bit lane offset, not a 64-bit pointer a lane.
//   * The grid is walked R4D_WPT_GSM row blocks at a time per column block, so the blocks that share
//     weight run together and the weight is read from memory once a group instead of once a row block.
//
// The op's scratch, one part at a time: the activation [M/16][K/128][4 pairs of steps][32 lanes][16 B],
// its scales [M/16][K/128][16] x (scale * 2^26, start + row sum), the weight's scales and then its zeros
// [N/16][K/128][16] x 4 B.
constexpr int   kWptStart = 0x3E22F983;
constexpr float kWptUp = 67108864.0f;      // 2^26

static long long wpa8i8_a_bytes(long long M, long long K) { return (M + 15) / 16 * 16 * K; }
static long long wpa8i8_as_bytes(long long M, long long K) { return (M + 15) / 16 * 16 * (K / R4D_WPT_LBK) * 8; }
static long long wpa8i8_ws_bytes(long long N, long long K) { return (N + 15) / 16 * 16 * (K / R4D_WPT_LBK) * 8; }

// The first a_blocks blocks: one activation fragment row x one slab each. The others: the weight's planes.
// Rows past M are zero and repeat the last row's scale.
template <int BITS>
__global__ __launch_bounds__(256) void r4d_wpa8i8_retile_kernel(
    const unsigned char* __restrict__ A, const float* __restrict__ As, const unsigned char* __restrict__ Wsz,
    unsigned char* __restrict__ AT, float* __restrict__ AsT, unsigned char* __restrict__ WsT, int M, int K, int N,
    int lda, int as_rs, unsigned a_blocks) {
  const int nsz = K / R4D_WPT_LBK, tid = threadIdx.x;
  if (blockIdx.x >= a_blocks) {
    const size_t o = (size_t)(blockIdx.x - a_blocks) * 1024 + tid * 4, n = (size_t)N * nsz;
    if (o >= n) return;
    const wpt_u4 v = *(const wpt_u4*)(Wsz + o * 4);
    wpt_u4 s, z;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      s[e] = (unsigned)__float_as_int(__half2float(__ushort_as_half((unsigned short)(v[e] & 0xFFFFu))));
      z[e] = ((1u << BITS) - ((v[e] >> 16) & 0x1Fu)) * 0x01010101u;
    }
    *(wpt_u4*)(WsT + o * 4) = s;
    *(wpt_u4*)(WsT + (n + o) * 4) = z;
    return;
  }
  const int mt = (int)blockIdx.x / nsz, g = (int)blockIdx.x % nsz;
  const int lane = tid & 31, st = tid >> 5, col = lane & 15, r = mt * 16 + col;
  __shared__ int sum[16];
  if (tid < 16) sum[tid] = 0;
  lds_barrier();
  wpt_v2i v = { 0, 0 };
  if (r < M) {      // dwords 0 and 2 for the low half, 1 and 3 for the high one, as the weight is staged
    const unsigned char* const p = A + (size_t)r * lda + g * R4D_WPT_LBK + st * 16 + (lane >> 4) * 4;
    v[0] = *(const int*)p;
    v[1] = *(const int*)(p + 8);
  }
  *(wpt_v2i*)(AT + (size_t)blockIdx.x * 2048 + (st >> 1) * 512 + lane * 16 + (st & 1) * 8) = v;
  atomicAdd(&sum[col], __builtin_amdgcn_sudot4(true, v[0], true, 0x01010101, 0, false) +
                       __builtin_amdgcn_sudot4(true, v[1], true, 0x01010101, 0, false));
  lds_barrier();
  if (tid < 16)
    *(float2*)(AsT + (size_t)blockIdx.x * 32 + tid * 2) = make_float2(
        As[(size_t)(r < M ? r : M - 1) * as_rs + g] * kWptUp, __int_as_float(kWptStart + (sum[tid] << BITS)));
}

// A load at a wave-uniform base plus a 32-bit byte offset, the form a global load addresses directly.
// The slab's part of the offset is added in 32 bits too: as a 64-bit sum the compiler carries a pointer
// a lane round the K loop, two adds and a wait on the carry for every load.
template <class T>
static __device__ __forceinline__ const T* wpt_at(const unsigned char* base, unsigned off) {
  return (const T*)(base + (size_t)off);
}

template <int BITS, bool CUT>
__global__ __launch_bounds__(256) void r4d_gemm_wpa8i8_prompt_kernel(
    const unsigned char* __restrict__ AT, const unsigned char* __restrict__ AsT, const unsigned char* __restrict__ Wq,
    const unsigned char* __restrict__ Whi, const unsigned char* __restrict__ WsT, __hip_bfloat16* __restrict__ C, int M,
    int K, int N, int ldc) {
  constexpr int TM = 4, TN = 2, WM = 4, WN = 2, GSM = R4D_WPT_GSM;
  constexpr int LBK = R4D_WPT_LBK, NS = LBK / 16, STR = LBK + R4D_WPT_PAD, BMF = WM * TM * 16, BNF = WN * TN * 16;
  constexpr int NPAIR = 3;      // pairs of K steps of activation in flight
  __shared__ unsigned char sW[BNF * STR];

  const unsigned tid = threadIdx.x, lane = tid & 31, col = lane & 15, half = lane >> 4;
  const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5));
  const int wm = wave / WN, wn = wave % WN;
  const int nb_ = gridDim.x, lin = blockIdx.y * nb_ + blockIdx.x;
  const int first = lin / (GSM * nb_) * GSM, r = lin - first * nb_;
  const int gm = min((int)gridDim.y - first, GSM);
  const int by = __builtin_amdgcn_readfirstlane(first + r % gm);
  const int bx = __builtin_amdgcn_readfirstlane(r / gm);
  const int m0 = by * BMF, n0 = bx * BNF;
  const int ksteps = K / 16, kpb = K / 64, Mt = (M + 15) >> 4, nsz = K / LBK;
  const int nt0 = n0 >> 4, ntile_last = N / 16 - 1;

  const unsigned char *abase[TM], *sbase[TM], *wbase[TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int mt = min((m0 >> 4) + wm * TM + i, Mt - 1);
    abase[i] = AT + (size_t)mt * (size_t)ksteps * 256;
    sbase[i] = AsT + (size_t)mt * (size_t)nsz * 128;
  }
#pragma unroll
  for (int j = 0; j < TN; ++j)
    wbase[j] = WsT + (size_t)(nt0 + min(wn * TN + j, ntile_last - nt0)) * nsz * 64;

  // The wave's share of the staging: 64 of the slab's 128 K (wkb) for one n-tile (ntl).
  const int wkb = wave & 1, ntl = wave >> 1, tw = nt0 + min(ntl, ntile_last - nt0);
  const unsigned char* const wq = Wq + ((size_t)tw * kpb + wkb) * 512;
  const unsigned char* const wh = Whi + ((size_t)tw * kpb + wkb) * 128;
  const unsigned char* const wz = WsT + (size_t)N * nsz * 4 + (size_t)tw * nsz * 64;
  unsigned char* const dst = sW + (ntl * 16 + col) * STR + wkb * 64 + half * 8;
  const unsigned char* const src = sW + (wn * TN * 16 + col) * STR + half * 8;

  float tot[TM][TN][8];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) tot[i][j][e] = 0.f;

  wpt_u4 wv;
  unsigned hb = 0, zo;
  // A slab past the last re-reads the last: an unconditional load needs no path merge, where the
  // compiler would have to wait for every load in flight.
  auto wload = [&](int g_) {
    const int g = min(g_, nsz - 1);
    wv = *wpt_at<wpt_u4>(wq, (unsigned)g * 1024 + lane * 16);
    if constexpr (BITS == 5) hb = *wpt_at<unsigned>(wh, (unsigned)g * 256 + lane * 4);
    zo = *wpt_at<unsigned>(wz, (unsigned)g * 64 + col * 4);
  };
  auto stage = [&]() {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      unsigned cl = wv[s] & 0x0F0F0F0Fu, ch = (wv[s] >> 4) & 0x0F0F0F0Fu;
      if constexpr (BITS == 5) {
        const unsigned h = (hb >> (8 * s)) & 0xFFu;
        cl |= wpt_spread16(h & 15u);
        ch |= wpt_spread16(h >> 4);
      }
      *(wpt_v2i*)(dst + s * 16) = (wpt_v2i){ (int)(cl + zo), (int)(ch + zo) };
    }
  };
  wload(0);

  // The last row block is seldom full: a prompt ends anywhere, and a step of several sequences brings
  // 65 to 255 rows. A wave whose rows all lie past M has nothing to store, so it does not multiply. It
  // still stages its share of the weight slab for the others and takes every barrier they take. The
  // test is the same for the whole wave (wm comes from the wave's number). A batch without such a wave
  // takes the kernel without this path, whose K loop the compiler schedules 1 to 2 % faster.
  if (CUT && m0 + wm * TM * 16 >= M) {
    for (int g = 0; g < nsz; ++g) {
      stage();
      lds_barrier();
      wload(g + 1);
      lds_barrier();
    }
    return;
  }

  for (int g = 0; g < nsz; ++g) {
    unsigned lo = lane * 16;
    asm("" : "+v"(lo));      // keeps the slab's offset in the scalar base: no 64-bit add a lane and load
    wpt_u4 af[NPAIR][TM];
    auto aload = [&](int q) {
#pragma unroll
      for (int i = 0; i < TM; ++i) af[q % NPAIR][i] = *wpt_at<wpt_u4>(abase[i] + (size_t)g * 2048 + q * 512, lo);
    };
#pragma unroll
    for (int q = 0; q < NPAIR; ++q) aload(q);
    float2 sa[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) sa[i] = *wpt_at<float2>(sbase[i], (unsigned)g * 128 + col * 8);
    stage();
    lds_barrier();
    wload(g + 1);

    wpt_v8i gacc[TM][TN];
#pragma unroll
    for (int step = 0; step < NS; ++step) {
      wpt_v2i wf[TN];
#pragma unroll
      for (int j = 0; j < TN; ++j) wf[j] = *(const wpt_v2i*)(src + j * 16 * STR + step * 16);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        const wpt_u4 q = af[(step >> 1) % NPAIR][i];
        const wpt_v2i a = (step & 1) ? (wpt_v2i){ (int)q[2], (int)q[3] } : (wpt_v2i){ (int)q[0], (int)q[1] };
#pragma unroll
        for (int j = 0; j < TN; ++j)
          gacc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
              false, wf[j], true, a, step == 0 ? (wpt_v8i)(kWptStart) : gacc[i][j], false);
      }
      if ((step & 1) && (step >> 1) + NPAIR < NS / 2) aload((step >> 1) + NPAIR);
    }
    float ws[TN][8];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const wpt_u4* p = wpt_at<wpt_u4>(wbase[j], (unsigned)g * 64 + half * 32);
      const wpt_u4 v0 = p[0], v1 = p[1];
#pragma unroll
      for (int e = 0; e < 8; ++e) ws[j][e] = __int_as_float((int)(e < 4 ? v0[e] : v1[e - 4]));
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        float f[8], p[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) f[e] = __int_as_float(gacc[i][j][e]) - sa[i].y;
#pragma unroll
        for (int e = 0; e < 8; ++e) p[e] = sa[i].x * ws[j][e];
#pragma unroll
        for (int e = 0; e < 8; ++e) tot[i][j][e] = __builtin_fmaf(f[e], p[e], tot[i][j][e]);
      }
    lds_barrier();
  }

#pragma unroll
  for (int j = 0; j < TN; ++j) {
    const int nb = n0 + wn * TN * 16 + j * 16 + (int)half * 8;
    if (nb >= N) continue;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int m = m0 + wm * TM * 16 + i * 16 + (int)col;
      if (m >= M) continue;
      union { __hip_bfloat16 h[8]; wpt_u4 v; } o;
#pragma unroll
      for (int e = 0; e < 8; ++e) o.h[e] = (__hip_bfloat16)tot[i][j][e];
      *(wpt_u4*)(C + (size_t)m * ldc + nb) = o.v;
    }
  }
}

template <int BITS>
static void wpa8i8_prompt_launch(long a, long ascale, long at, long wq, long whi, long wsz, long c, int M,
                                 int K, int N, int lda, int as_rs, long stream, int ldc) {
  if (M < 1 || N < 16 || N % 16 || K % R4D_WPT_LBK)
    throw std::runtime_error("r4d gemm_wpa8i8_tiled: M >= 1, N a multiple of 16, K a multiple of 128");
  hipStream_t st = (hipStream_t)stream;
  const int nsz = K / R4D_WPT_LBK;
  const long ast = at + (long)wpa8i8_a_bytes(M, K), wst = ast + (long)wpa8i8_as_bytes(M, K);
  const unsigned ab = (unsigned)((M + 15) / 16 * nsz), sb = (unsigned)(((long long)N * nsz + 1023) / 1024);
  hipLaunchKernelGGL((r4d_wpa8i8_retile_kernel<BITS>), dim3(ab + sb), dim3(256), 0, st, (const unsigned char*)a,
                     (const float*)ascale, (const unsigned char*)wsz, (unsigned char*)at, (float*)ast,
                     (unsigned char*)wst, M, K, N, lda, as_rs, ab);
  // A wave holds 64 rows: a last block of 1 to 192 rows leaves whole waves without a row.
  const int last = M % 256;
  const auto run = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, dim3((N + 63) / 64, (M + 255) / 256), dim3(256), 0, st, (const unsigned char*)at,
                       (const unsigned char*)ast, (const unsigned char*)wq, (const unsigned char*)whi,
                       (const unsigned char*)wst, (__hip_bfloat16*)c, M, K, N, ldc);
  };
  if (last >= 1 && last <= 192)
    run(r4d_gemm_wpa8i8_prompt_kernel<BITS, true>);
  else
    run(r4d_gemm_wpa8i8_prompt_kernel<BITS, false>);
}

static long long wpa8i8_prompt_bytes(long long M, long long N, long long K) {
  return wpa8i8_a_bytes(M, K) + wpa8i8_as_bytes(M, K) + wpa8i8_ws_bytes(N, K);
}

// The op's scratch: arm 0's, above, which holds the other arms' re-tiled activation too.
extern "C" int64_t r4d_rad_gemm_wpa8i8_tiled_scratch(const RadArgs* a) {
    return (int64_t)wpa8i8_prompt_bytes(r4d_geti_or(a, "M", 0), r4d_geti_or(a, "N", 0), r4d_geti_or(a, "K", 0));
}

// ============================================================== the plugin ABI entry points
// The row-major int8 activation is re-tiled into the op's scratch (one part at a time) and the GEMM
// reads it there, as in mxfp4a8_tiled, including one launch per part of a partitioned weight.
template <int BITS>
static int wpa8i8_dispatch(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1, /*parts=*/1);
    if (rc != RAD_OK) return rc;
    if (g.N < 16 || g.N % 16) return R4D_NO(RAD_E_SHAPE);
    if (!g.ascale) return R4D_NO(RAD_E_INVAL);
    MxParts mp;
    rc = mx_parts(a, &g, &mp);
    if (rc != RAD_OK) return rc;
    if (g.K % R4D_WPT_LBK) return R4D_NO(RAD_E_SHAPE);
    int as_group = 0, as_rs = 1;
    rc = mx_ascale_grid(g, &as_group, &as_rs, mp.n);
    if (rc != RAD_OK) return rc;
    if (as_group != 128) return R4D_NO(RAD_E_SHAPE);       // one scale a (row, 128): the slab
    R4dWpaCfg cfg;
    r4d_cfg_wpa8i8(a, &cfg);
    const bool prompt = cfg.arm == 0;
    if (!prompt && !wpa8i8_arm_ok(cfg.arm)) return R4D_NO(RAD_E_INVAL);
    const long long slab = prompt ? wpa8i8_prompt_bytes(g.M, g.N, g.K)
                                  : r4d_mxfp4a8_tile_a_bytes((int)g.M, (int)g.K);
    if (!a->scratch || a->scratch_bytes < slab) return R4D_NO(RAD_E_INVAL);
    const long long kb = g.K / 128;
    const long at = (long)(uintptr_t)a->scratch;
    for (int p = 0; p < mp.n; ++p) {
        const long long n0 = mp.n0[p], np = mp.n1[p] - mp.n0[p];
        if (prompt) {
            R4D_TRY("gemm_wpa8i8_tiled",
                wpa8i8_prompt_launch<BITS>(r4d_addr(g.a) + p * g.K, r4d_addr(g.ascale) + p * kb * 4, at,
                                    r4d_addr(g.b) + n0 * g.K / 2,
                                    BITS == 5 ? r4d_addr(g.b) + g.N * g.K / 2 + n0 * g.K / 8 : 0L,
                                    r4d_addr(g.bscale) + (n0 / 16) * kb * 16 * 4,
                                    r4d_addr(g.y) + n0 * 2, (int)g.M, (int)g.K, (int)np,
                                    (int)(mp.lda ? mp.lda : g.K), as_rs, (long)(uintptr_t)s, (int)g.N));
            continue;
        }
        R4D_TRY("gemm_wpa8i8_tiled",
            r4d_mxfp4a8_tile_a(r4d_addr(g.a) + p * g.K, at, (int)g.M, (int)g.K, (long)(uintptr_t)s,
                               (int)(mp.lda ? mp.lda : g.K));
            wpa8i8_launch<BITS>(at, r4d_addr(g.ascale) + p * kb * 4,
                                r4d_addr(g.b) + n0 * g.K / 2,
                                BITS == 5 ? r4d_addr(g.b) + g.N * g.K / 2 + n0 * g.K / 8 : 0L,
                                r4d_addr(g.bscale) + (n0 / 16) * kb * 16 * 4,
                                r4d_addr(g.y) + n0 * 2, (int)g.M, (int)g.K, (int)np, as_rs,
                                (long)(uintptr_t)s, (int)g.N, cfg.arm));
    }
    return RAD_OK;
}

extern "C" int r4d_rad_gemm_w4a8i8_tiled(const RadArgs* a, RadStream s) { return wpa8i8_dispatch<4>(a, s); }
extern "C" int r4d_rad_gemm_w5a8i8_tiled(const RadArgs* a, RadStream s) { return wpa8i8_dispatch<5>(a, s); }
