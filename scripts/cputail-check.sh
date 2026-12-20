#!/bin/bash
# cputail-check.sh -- CPU-only correctness check of the CPU tail. No card, no ROCm, no model needed.
#
# Builds the host backend (-DRAD_WITH_HIP=OFF) and runs the CPU-tail host tests:
#   cputail_test                 int8 kernels, worker pool, plain-AVX2 / VNNI / AVX-512 levels
#   cputail_trellis_test         IQR-V4 trellis gate_up and w4nl64 down at QFN's shapes
#   cputail_mxfp4_test           MXFP4 kernel, scalar and AVX2
#   cputail_mxfp4_pool_test      the worker pool on an MXFP4 layer
#   cputail_mxfp4_layout_test    MXFP4 against the card's layout and the reference
#   format_test, relayout_iqr_test, place_test   neighbours that need no card
# then runs the CPU-tail tests again with RADIANCE_CPU_TAIL_ISA=avx2-plain (the level for hosts
# without VNNI) when the host has AVX2 and FMA and would pick a higher level, and the trellis and
# MXFP4 tests at the scalar reference level. Two tests skip themselves unless a real NemoChonk or
# QFN container is named (RAD_MXFP4_REAL_MODEL/_PLANES, RAD_QFN_REAL/_HOME); a skip is not a pass. It ends with ONE summary line to paste into a report.
#
# Needs: Linux x86-64, git checkout of this branch, cmake >= 3.25, make or ninja, g++ or clang++
# with C++20 (g++ 14 and 15 and ROCm's clang are known to build it), python3, about 8 GB of disk
# and 16 GB of RAM for the link steps. The first build takes a while (see the printed times).
#
# usage: scripts/cputail-check.sh [-b BUILD_DIR] [-j JOBS] [-c CPULIST]
#   -b  build directory (default: build-cputail in the source tree)
#   -j  parallel jobs (default: all CPUs, or the CPUs in -c)
#   -c  pin the build and the tests to these CPUs, e.g. 20-39,60-79 (needs taskset)
# env: CC, CXX choose the compiler; CMAKE_ARGS adds cmake arguments.
set -u
SRC=$(cd "$(dirname "$0")/.." && pwd)
BUILD=$SRC/build-cputail; JOBS=""; CPUS=""
while getopts "b:j:c:" o; do case $o in b) BUILD=$(realpath -m "$OPTARG");; j) JOBS=$OPTARG;; c) CPUS=$OPTARG;; *) exit 2;; esac; done
PIN=""
if [ -n "$CPUS" ]; then command -v taskset > /dev/null || { echo "cputail-check: -c needs taskset" >&2; exit 2; }; PIN="taskset -c $CPUS"; fi
if [ -z "$JOBS" ]; then JOBS=$($PIN nproc 2> /dev/null || nproc); fi
LOG=$BUILD/cputail-check.log
mkdir -p "$BUILD" || exit 2
: > "$LOG"
say(){ echo "cputail-check: $*" | tee -a "$LOG"; }

# 1. CPU and the level the tail would pick (same order as the engine: AVX-512 VNNI, AVX-VNNI, plain AVX2)
MODEL=$(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: *//; s/  */ /g')
FL=" $(grep -m1 '^flags' /proc/cpuinfo | sed 's/.*: *//') "
has(){ case "$FL" in *" $1 "*) return 0;; esac; return 1; }
if has avx512f && has avx512bw && has avx512_vnni; then ISA=avx512
elif has avx2 && has fma && has avx_vnni; then ISA=avx2-vnni
elif has avx2 && has fma; then ISA=avx2-plain
else ISA=none; fi
say "cpu: $MODEL; isa level: $ISA; source $SRC; build $BUILD; jobs $JOBS${CPUS:+; cpus $CPUS}"
[ "$ISA" = none ] && say "no AVX2+FMA: the tail stays off on this host; only the scalar tests are meaningful"

# 2. configure and build only what the tests need
GEN="Unix Makefiles"; command -v ninja > /dev/null && GEN=Ninja
T0=$(date +%s)
# shellcheck disable=SC2086
if ! $PIN cmake -S "$SRC" -B "$BUILD" -G "$GEN" -DRAD_WITH_HIP=OFF -DCMAKE_BUILD_TYPE=Release ${CMAKE_ARGS:-} >> "$LOG" 2>&1; then
  say "FAILED: cmake configure (see $LOG)"; tail -15 "$LOG"; exit 1; fi
say "configured in $(( $(date +%s) - T0 )) s ($GEN)"
T1=$(date +%s)
if ! $PIN cmake --build "$BUILD" -j "$JOBS" --target rad_suite_core rad_suite_format rad_suite_r4d_host >> "$LOG" 2>&1; then
  say "FAILED: build (see $LOG)"; grep -m5 -E 'error|Error' "$LOG"; exit 1; fi
BT=$(( $(date +%s) - T1 ))
say "built in $BT s"

# 3. run the tests (ctest names are the test names; each runs once per pass)
RE='^(cputail_test|cputail_trellis_test|cputail_mxfp4_test|cputail_mxfp4_pool_test|cputail_mxfp4_layout_test|qfn_real_bytes_test|format_test|relayout_iqr_test|place_test)$'
P=0; F=0; N=0; SK=0
SCALAR_RE='^(cputail_trellis_test|cputail_mxfp4_test|cputail_mxfp4_pool_test)$'
runpass(){ # runpass <label> <regex> [env VAR=VAL ...]
  local lab=$1 re=$2; shift 2
  rm -f "$BUILD/Testing/Temporary/LastTest.log"
  env "$@" $PIN ctest --test-dir "$BUILD" -R "$re" -j 4 --no-tests=error --output-on-failure > "$BUILD/ctest-$lab.txt" 2>&1
  local line; line=$(grep -E 'tests passed' "$BUILD/ctest-$lab.txt")
  local t f sk; t=$(echo "$line" | sed -E 's/.*out of ([0-9]+).*/\1/'); f=$(echo "$line" | sed -E 's/.* ([0-9]+) tests failed.*/\1/')
  [ -n "$t" ] || { t=0; f=1; line="no ctest summary"; }
  sk=$(grep -c '\*\*\*Skipped' "$BUILD/ctest-$lab.txt")
  N=$((N + t)); F=$((F + f)); SK=$((SK + sk)); P=$((P + t - f - sk))
  say "pass $lab: $line ($sk skipped)"
  grep -E '^[0-9]+/[0-9]+ Test' "$BUILD/ctest-$lab.txt" | sed 's/^/  /' | tee -a "$LOG" > /dev/null
  [ "$f" -gt 0 ] && grep -E 'Failed|\*\*\*' "$BUILD/ctest-$lab.txt" | head -10 | tee -a "$LOG"
  CHECKS=$(grep -h -E '^[0-9]+ check\(s\) over' "$BUILD/Testing/Temporary/LastTest.log" 2> /dev/null | awk '{s+=$1} END {print s+0}')
  say "pass $lab: $CHECKS checks counted in the tests' own summaries"
}
T2=$(date +%s)
runpass default "$RE"
# the plain AVX2 level on a host that would pick a higher one (a host at the plain level has just run it)
[ "$ISA" != none ] && [ "$ISA" != avx2-plain ] && has avx2 && has fma && runpass avx2-plain "$RE" RADIANCE_CPU_TAIL_ISA=avx2-plain
# the scalar reference level exists for the trellis and MXFP4 kernels only (the int8 form has none)
runpass scalar "$SCALAR_RE" RADIANCE_CPU_TAIL_ISA=scalar
RT=$(( $(date +%s) - T2 ))

SUM="cputail-check: cpu '$MODEL' isa=$ISA tests $P passed $F failed $SK skipped of $N runs (build ${BT}s, run ${RT}s, $(git -C "$SRC" rev-parse --short HEAD 2> /dev/null || echo nogit))"
echo "$SUM" | tee -a "$LOG"
[ "$F" -eq 0 ] && [ "$N" -gt 0 ]
