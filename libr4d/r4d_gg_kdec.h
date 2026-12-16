/* r4d_gg_kdec.h -- the K-quant (Q4_K, Q5_K, Q6_K) value decoders of r4d_ds41_ggml.hip in word form.
 *
 * Four 8-bit values travel in one 32-bit word: the nibbles, the high bits and the group scales of a
 * unit are put together with a few 32-bit operations a word, then each value is read out with one
 * v_cvt_f32_ubyte. Every function gives the integer (so the float) the per-byte form gave: the
 * float arithmetic after it, and so every output bit, is unchanged. tests/gg_kdec_test.cpp checks
 * each against the per-byte formulas of the stock decoders over random words, on the host.
 *
 * Header only, plain C++ (host and device).
 */
#ifndef R4D_GG_KDEC_H
#define R4D_GG_KDEC_H

#include <cstdint>

#if defined(__HIPCC__)
#define GG_KD __host__ __device__ __forceinline__
#else
#define GG_KD inline
#endif

namespace ggkd {

/* The compiler would fold a mask of w followed by a byte read back into a bit-field extract a value (two
 * operations each); with OP an empty asm on the word keeps the mask once a word and one convert a value. The
 * word then lives until its values are read, which costs registers where a kernel keeps many rows' sums
 * (the eight-row gemv kernel at Q4_K): that one asks for OP = false. */
template <bool OP>
GG_KD uint32_t opaque(uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (OP) __asm__("" : "+v"(w));
#endif
    return w;
}

/* Byte I of w as a float: v_cvt_f32_ubyte<I> (the compiler selects it from this form). */
template <int I>
GG_KD float ub(uint32_t w) { return (float)((w >> (8 * I)) & 0xffu); }

/* Byte I of w, minus 32, as a float (Q6_K): the convert and the subtract, not an integer subtract and a convert
 * (three operations with the byte read). Both are exact for a byte 0..63. */
template <int I, bool OP = false>
GG_KD float ubm32(uint32_t w) {
    float f = ub<I>(w);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (OP) __asm__("" : "+v"(f));
#endif
    return f - 32.0f;
}

/* The low (HI = false) or high nibble of each byte of w. */
template <bool HI, bool OP = false>
GG_KD uint32_t nib(uint32_t w) { return opaque<OP>((w >> (HI ? 4 : 0)) & 0x0F0F0F0Fu); }

/* Q5_K: the four 5-bit values nib | 16 * bit of each byte of qh. `hs` (0..7) is the qh bit
 * a unit's group reads (2j + hi): bit hs + 8 i of the word goes to bit 4 + 8 i by a rotate. */
template <bool OP = false>
GG_KD uint32_t q5(uint32_t nibs, uint32_t qhw, int hs) {
    const uint32_t r = (uint32_t)(hs - 4) & 31u;
    const uint32_t rot = (qhw >> r) | (qhw << ((32u - r) & 31u));
    return opaque<OP>((rot & 0x10101010u) | nibs);
}

/* Q6_K: the four 6-bit values nib | 4 * (2 bits of each byte of qh at bit 2G). */
template <int G, bool OP = false>
GG_KD uint32_t q6(uint32_t nibs, uint32_t qhw) {
    if constexpr (G < 3) return opaque<OP>(((qhw << (4 - 2 * G)) & 0x30303030u) | nibs);
    else return opaque<OP>(((qhw >> 2) & 0x30303030u) | nibs);
}

/* Q4_K / Q5_K scale_min_k4 of the unit's four groups at once: byte G of sc4 / mn4 is the 6-bit
 * scale / min of group G. r1, r2, r3: the dwords 1..3 of the block's scales (q[0..3], q[4..7],
 * q[8..11]); jp 0: groups 0..3 of the block (q[G] & 63, q[G + 4] & 63), jp 1: groups 4..7. */
template <bool OP = false>
GG_KD void sm4(uint32_t r1, uint32_t r2, uint32_t r3, bool jp, uint32_t* sc4, uint32_t* mn4) {
    const uint32_t m = jp ? 0x0F0F0F0Fu : 0x3F3F3F3Fu;
    const uint32_t a = jp ? r3 : r1;
    const uint32_t b = jp ? (r3 >> 4) : r2;
    const uint32_t ha = jp ? ((r1 >> 2) & 0x30303030u) : 0u;
    const uint32_t hb = jp ? ((r2 >> 2) & 0x30303030u) : 0u;
    *sc4 = opaque<OP>((a & m) | ha);
    *mn4 = opaque<OP>((b & m) | hb);
}

}  // namespace ggkd

#endif
