/* gen_softcap.h -- the final-logit softcap's tanh, shared by logit_softcap and logits_refine so that
 * a logit either of them caps has the same bits. */
#pragma once

#include "gen_common.h"

/* Fast branchless tanh(z): <= 2e-6 rel error across all finite floats, exact +-1 at +-inf,
 * NaN preserved. Uses 2-FMA Taylor near zero and exp2f(-2*log2(e)*|z|) elsewhere. */
static __device__ __forceinline__ float softcap_fast_tanh(float z) {
    if (z != z) return z;
    const float az = fabsf(z);
    float t;
    if (az < 0.0625f) {
        const float z2 = z * z;
        t = az * fmaf(z2, fmaf(z2, 0.13333334f, -0.33333334f), 1.0f);
    } else {
#if __has_builtin(__builtin_amdgcn_exp2f)
        const float e = __builtin_amdgcn_exp2f(-2.8853900817779268f * az);
#else
        const float e = exp2f(-2.8853900817779268f * az);
#endif
        t = (1.0f - e) / (1.0f + e);
    }
    return copysignf(t, z);
}
