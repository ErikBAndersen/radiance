/* rad_cpu_isa.h -- RADIANCE_CPU_ISA, the one cap on the host instruction-set level that every CPU
 * dispatcher reads: the core's util/simd, libavx, libr4d's host helpers and the CPU tail.
 *
 * Each of those picks the best level the CPU and OS support at first use. The cap can only lower
 * that level; it exists so a newer machine can run an older machine's code path (tests, bug
 * reports) and so a host with an unwanted wide unit can be held at AVX2.
 *
 *   RADIANCE_CPU_ISA = scalar | sse4 | avx | avx2 | avx512     (case-insensitive; unset = no cap)
 *
 * Levels are numbered as util/simd.h: 0 scalar, 1 sse4, 2 avx, 3 avx2, 4 avx512. A dispatcher with
 * fewer levels maps the cap onto its own (libavx has no sse4 level: sse4 caps it at scalar). A
 * value that is not one of the names is logged once per library and ignored; it never changes a
 * level. The cap does not touch explicit test overrides (force_level, avx_isa_force), which are
 * clamped to what the CPU can execute only.
 *
 * Every function is a pure header function so a plugin needs no core symbol; each shared object
 * keeps its own copy of the cached value. */
#ifndef RAD_CPU_ISA_H
#define RAD_CPU_ISA_H

#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RAD_ISA_SCALAR = 0,
    RAD_ISA_SSE4   = 1,
    RAD_ISA_AVX    = 2,
    RAD_ISA_AVX2   = 3,
    RAD_ISA_AVX512 = 4,
    RAD_ISA_NOCAP  = RAD_ISA_AVX512    /* the highest level: a cap here lowers nothing */
};

static inline const char* rad_cpu_isa_name(int level) {
    switch (level) {
        case RAD_ISA_SCALAR: return "scalar";
        case RAD_ISA_SSE4:   return "sse4";
        case RAD_ISA_AVX:    return "avx";
        case RAD_ISA_AVX2:   return "avx2";
        case RAD_ISA_AVX512: return "avx512";
        default:             return "?";
    }
}

/* The level a name stands for, or -1. Compares ASCII case-insensitively. */
static inline int rad_cpu_isa_parse(const char* s) {
    if (!s) return -1;
    for (int lvl = RAD_ISA_SCALAR; lvl <= RAD_ISA_AVX512; ++lvl) {
        const char* n = rad_cpu_isa_name(lvl);
        const char* p = s;
        while (*n && *p && (*p | 0x20) == *n) { ++p; ++n; }
        if (!*n && !*p) return lvl;
    }
    return -1;
}

/* min(detected, cap): a cap never raises a level. */
static inline int rad_cpu_isa_clamp(int detected, int cap) {
    return detected < cap ? detected : cap;
}

/* The cap from RADIANCE_CPU_ISA, RAD_ISA_NOCAP when unset, empty or not a level name. `who` names
 * the library in the one line logged for an unknown value. Read once; racing first calls compute
 * the same value. */
static inline int rad_cpu_isa_cap(const char* who) {
    static int cached = -1;
    int c = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (c >= 0) return c;
    const char* v = getenv("RADIANCE_CPU_ISA");
    c = RAD_ISA_NOCAP;
    if (v && *v) {
        const int p = rad_cpu_isa_parse(v);
        if (p >= 0) c = p;
        else fprintf(stderr, "radiance: %s: RADIANCE_CPU_ISA=%s is not one of scalar, sse4, avx, "
                             "avx2, avx512; no cap applied\n", who ? who : "cpu isa", v);
    }
    __atomic_store_n(&cached, c, __ATOMIC_RELAXED);
    return c;
}

/* The one startup line of a dispatcher: what it picked, from what the CPU offers and the cap.
 * Printed to stderr, once per call site's flag (the caller passes its own `once` word). */
static inline void rad_cpu_isa_report(int* once, const char* who, const char* picked,
                                      const char* detected, int cap) {
    if (__atomic_exchange_n(once, 1, __ATOMIC_RELAXED)) return;
    if (cap < RAD_ISA_NOCAP)
        fprintf(stderr, "radiance: cpu isa: %s %s (CPU offers %s; RADIANCE_CPU_ISA caps at %s)\n",
                who, picked, detected, rad_cpu_isa_name(cap));
    else
        fprintf(stderr, "radiance: cpu isa: %s %s (CPU offers %s)\n", who, picked, detected);
}

#ifdef __cplusplus
}
#endif
#endif
