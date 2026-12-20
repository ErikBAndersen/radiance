/* cputail_trellis.cpp -- the CPU tail's kernels for RAD_CPU_TAIL_FMT_TRELLIS_GATED (QFN: IQR-V4
 * trellis gate_up, w4nl64 codebook down). See cputail_state.h's format interface. */
#include "cputail_state.h"

namespace rad {

const CtKernel* ct_trellis_kernels(int* n) {
    *n = 0;
    return nullptr;
}

const CtFormat* ct_trellis_format(int) { return nullptr; }

}  // namespace rad
