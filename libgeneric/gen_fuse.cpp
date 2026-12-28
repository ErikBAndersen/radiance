/* gen_fuse.cpp -- libgeneric RadFuseFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_fuse.h. */

#include "gen_plugin.h"
#include "rad_plugin.h"

#define RAD_FUSE_PFX      gen
#define RAD_FUSE_UPFX     GEN
#define RAD_FUSE_IS_R4D   0
#define RAD_FUSE_AR_ONLY  0
#define RAD_FUSE_GEN_ONLY 1

#include "rad_gpu_fuse.h"

/* rmsnorm_add_rmsnorm -- rmsnorm(x; w_post) at `post_eps` (`eps` where absent), add into the residual,
 * rmsnorm(residual; w).
 *
 * Operands: [0] x  [1] residual  [2] w_post  [3] w  [4] y
 *
 * No temporaries: y holds the branch's norm until the last step writes it. */
extern "C" int gen_fuse_rmsnorm_add_rmsnorm(const RadParam* p, int n_p, uint64_t present, int step,
                                            RadFuseStep* out) {
    (void)present;
    if (!out) return RAD_E_INVAL;
    switch (step) {
    case 0: {
        Step s(out, "rmsnorm");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n")
         .pf64("eps", rad_param_getf(p, n_p, "post_eps", rad_param_getf(p, n_p, "eps", 1e-6)))
         .mirror(p, n_p, "dtype").mirror_opt(p, n_p, "wadd");
        return s.wire({ 0, 2, 4 });
    }
    case 1: {
        Step s(out, "add");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "dtype");
        return s.wire({ 1, 4, 1 });
    }
    case 2: {
        Step s(out, "rmsnorm");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "eps").mirror(p, n_p, "dtype")
         .mirror_opt(p, n_p, "wadd");
        return s.wire({ 1, 3, 4 });
    }
    default:
        return RAD_E_NOTFOUND;
    }
}
