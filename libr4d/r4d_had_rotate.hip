// r4d_had_rotate.hip -- had_rotate (docs/OPS.md): each row's `block`-wide groups by the orthonormal
// Walsh-Hadamard transform, the signs before it, or with `inverse` after it. The input of a linear
// stored in prism-ml's Walsh-Hadamard basis (abi/rad_encoding.h "hadN": Ternary Bonsai's GGUFs,
// block 512 or 1024), and a row looked up from a table stored so (the token embedding).
//
// One wave a (row, group): r4d_fwht_wave<block> holds block/32 contiguous values a lane in
// registers (16 at 512, 32 at 1024), the in-lane stages plain arithmetic and the five cross-lane
// ones DPP exchanges, no LDS and no barrier. Eight waves a workgroup, each on its own (row, group).
// A wave reads its group before its first exchange and writes it after its last, so y may be x.
//
// libref's ref_had_rotate bit for bit: the bf16 input widened, times its sign (exact), the
// butterflies at ascending strides in f32 (the pairing of libref's fwht), one multiply by the f32
// 1/sqrt(block) the host computes as libref does, the sign (inverse), and one round to bf16 (RNE,
// a NaN quieted, as rad_f32_to_bf16). No product feeds a sum through an FMA that could differ: a
// sign product is exact, and the unit is built -ffp-contract=off besides.
//
// A standalone launch for now: fusing the rotation into the norm, the SiLU product or the gated
// norm that produces each input removes it (milestone 3).
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_plugin.h"

#include <climits>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kHrThreads = 256;              // eight waves a workgroup
constexpr int kHrWaves = kHrThreads / 32;

__device__ __forceinline__ float hr_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// rad_f32_to_bf16 (abi/rad_plugin.h): round to nearest even, a NaN quieted rather than rounded.
__device__ __forceinline__ uint16_t hr_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template <int BLK>
__global__ __launch_bounds__(kHrThreads) void r4d_had_rotate_kernel(
    const uint16_t* x, long long x_ld, const int8_t* __restrict__ sg, uint16_t* y, long long y_ld,
    int nblk, long long tasks, float scale, int inverse) {
    constexpr int VPL = BLK / 32;
    const long long task = (long long)blockIdx.x * kHrWaves + (threadIdx.x >> 5);
    if (task >= tasks) return;               // a whole wave leaves together
    const int lane = (int)(threadIdx.x & 31);
    const long long row = task / nblk;
    const int col0 = (int)(task % nblk) * BLK + lane * VPL;
    const uint16_t* xr = x + row * x_ld + col0;
    float v[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        v[j] = hr_bf(xr[j]);
        if (sg && !inverse) v[j] = v[j] * (float)sg[col0 + j];
    }
    r4d_fwht_wave<BLK>(v, lane);
    uint16_t* yr = y + row * y_ld + col0;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        float o = v[j] * scale;
        if (sg && inverse) o = o * (float)sg[col0 + j];
        yr[j] = hr_bf16(o);
    }
}

// A row pitch in elements for an [rows..., n] operand whose last dimension is dense, or -1.
long long hr_pitch(const RadTensor& t, long long n, long long* rows) {
    if (t.rank < 1 || n <= 0) return -1;
    const long long nel = (long long)rad_tensor_numel(&t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t.rank == 1) return t.stride[0] == 1 ? n : -1;
    if (t.shape[t.rank - 1] != n || t.stride[t.rank - 1] != 1) return -1;
    if (t.rank == 2) return t.stride[0];
    long long acc = t.stride[t.rank - 2];
    for (int i = (int)t.rank - 2; i >= 0; --i) {
        if (t.shape[i] != 1 && t.stride[i] != acc) return -1;
        acc *= t.shape[i];
    }
    return t.stride[t.rank - 2];
}

}  // namespace

// Operands: x, signs (optional), y. `block` 128, 256, 512 or 1024 dividing n; x and y bf16 with any
// row pitch (y may be x), the signs i8 [1, n] or [n], dense.
extern "C" int r4d_rad_had_rotate(const RadArgs* a, RadStream stream) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* sg = rad_arg_in(a, 1);
    const RadTensor* y = rad_arg_in(a, 2);
    if (!x || !y) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (sg && sg->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), blk = r4d_geti_or(a, "block", 0);
    const long long inv = r4d_geti_or(a, "inverse", 0);
    if (blk != 128 && blk != 256 && blk != 512 && blk != 1024) return R4D_NO(RAD_E_SHAPE);
    if (n <= 0 || n % blk || n > INT_MAX) return R4D_NO(RAD_E_SHAPE);
    if (inv != 0 && inv != 1) return R4D_NO(RAD_E_INVAL);
    long long rx = 0, ry = 0;
    const long long x_ld = hr_pitch(*x, n, &rx), y_ld = hr_pitch(*y, n, &ry);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry) return R4D_NO(RAD_E_SHAPE);
    long long sr = 0;
    if (sg && (rad_tensor_numel(sg) != n || hr_pitch(*sg, n, &sr) < 0)) return R4D_NO(RAD_E_SHAPE);
    const int nblk = (int)(n / blk);
    const long long tasks = ry * nblk;
    const long long wgs = (tasks + kHrWaves - 1) / kHrWaves;
    if (wgs > INT_MAX) return R4D_NO(RAD_E_SHAPE);
    const float scale = (float)(1.0 / std::sqrt((double)blk));
    const int8_t* sp = sg ? (const int8_t*)sg->data : nullptr;
    const dim3 grid((unsigned)wgs), block(kHrThreads);
#define R4D_HR(B)                                                                                  \
    R4D_EMIT(stream, r4d_had_rotate_kernel<B>, grid, block, 0, (const uint16_t*)x->data, x_ld, sp, \
             (uint16_t*)y->data, y_ld, nblk, tasks, scale, (int)inv)
    int rc;
    switch (blk) {
        case 128: rc = R4D_HR(128); break;
        case 256: rc = R4D_HR(256); break;
        case 512: rc = R4D_HR(512); break;
        default:  rc = R4D_HR(1024); break;
    }
#undef R4D_HR
    return rc == RAD_OK ? RAD_OK : R4D_NO(rc);
}
