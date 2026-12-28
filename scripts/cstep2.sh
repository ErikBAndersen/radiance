#!/bin/sh
# Steady-state decode step time at each concurrency, against a running server.
#
# ignore_eos fixes every sequence's length so none retires mid-window. The script waits until
# exactly C are running, samples the counters over a window in the middle and re-checks the count
# at the end; a window with fewer than C sequences at either edge measures no single concurrency.
# Model-agnostic; P= picks the port.
P=${P:-8100}
U="http://127.0.0.1:$P"
LEVELS="${LEVELS:-1 2 3 4 5 6 8}"
MT=${MT:-900}
WIN=${WIN:-6}
Q="Write a complete, heavily commented Go implementation of a generic LRU cache with a fixed capacity, O(1) get and put, a doubly linked list, a mutex for concurrent use, table-driven tests for every method, and a long prose explanation of every design decision you made."

PIDS=""
cleanup() {
  for pid in $PIDS; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

auth_curl() {
  if [ -n "${RADIANCE_API_KEY:-}" ]; then
    curl -H "Authorization: Bearer $RADIANCE_API_KEY" "$@"
  else
    curl "$@"
  fi
}

scrape() { auth_curl -s -m 10 "$U/metrics"; }
metric_from() {
  printf '%s\n' "$1" | awk -v k="$2" '
    !/^#/ && index($0, k) == 1 {
      c = substr($0, length(k) + 1, 1)
      if (c == " " || c == "{") { sum += $NF; found = 1 }
    }
    END { if (found) printf "%.17g\n", sum; else print "" }'
}
m() { _s=$(scrape); metric_from "$_s" "$1"; }
waitidle() {
  i=0
  while [ $i -lt 240 ]; do
    _r=$(m 'vllm:num_requests_running')
    [ -n "$_r" ] && awk -v r="$_r" 'BEGIN { exit !(r + 0 == 0) }' && return 0
    i=$((i+1)); sleep 1
  done
  return 1
}

printf '%-4s %9s %9s %10s %10s %9s\n' C steps tok tok/step ms/step accept%
for C in $LEVELS; do
  waitidle || { echo "C=$C busy"; continue; }
  PIDS=""
  i=0
  while [ $i -lt "$C" ]; do
    i=$((i+1))
    auth_curl -s -m 600 -o /dev/null "$U/v1/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"q\",\"prompt\":\"Request slot $i: $Q\",\"max_tokens\":$MT,\"temperature\":0,\"ignore_eos\":true}" &
    PIDS="$PIDS $!"
  done
  # ramp: wait until exactly C are running
  j=0; while [ $j -lt 120 ]; do [ "$(m 'vllm:num_requests_running')" = "$C" ] && break; j=$((j+1)); sleep 0.5; done
  sleep 3                                     # let the ramp's ragged edge pass
  [ "$(m 'vllm:num_requests_running')" = "$C" ] || { echo "C=$C never reached"; wait; PIDS=""; continue; }
  snap0=$(scrape); T0=$(date +%s.%N)
  s0=$(metric_from "$snap0" 'radiance:engine_steps_decode_total')
  d0=$(metric_from "$snap0" 'radiance:decode_tokens_total')
  r0=$(metric_from "$snap0" 'radiance:draft_tokens_total')
  a0=$(metric_from "$snap0" 'radiance:draft_accepted_total')
  p0=$(metric_from "$snap0" 'radiance:prefill_tokens_total')
  sleep "$WIN"
  snap1=$(scrape); T1=$(date +%s.%N)
  s1=$(metric_from "$snap1" 'radiance:engine_steps_decode_total')
  d1=$(metric_from "$snap1" 'radiance:decode_tokens_total')
  r1=$(metric_from "$snap1" 'radiance:draft_tokens_total')
  a1=$(metric_from "$snap1" 'radiance:draft_accepted_total')
  p1=$(metric_from "$snap1" 'radiance:prefill_tokens_total')
  run=$(metric_from "$snap1" 'vllm:num_requests_running')
  awk -v C="$C" -v s0="${s0:-0}" -v s1="${s1:-0}" -v d0="${d0:-0}" -v d1="${d1:-0}" \
      -v r0="${r0:-0}" -v r1="${r1:-0}" -v a0="${a0:-0}" -v a1="${a1:-0}" \
      -v p0="${p0:-0}" -v p1="${p1:-0}" -v t0="$T0" -v t1="$T1" -v run="${run:-?}" 'BEGIN{
    ds = s1 - s0; dd = d1 - d0; dr = r1 - r0; da = a1 - a0; dp = p1 - p0
    tag = (run+0!=C? "  <- count moved to " run : "") (dp>0? "  <- prefill " dp " in window" : "")
    if (ds<=0) { printf "%-4s %9s\n", C, "NO-STEPS"; exit }
    printf "%-4s %9.0f %9.0f %10.3f %10.2f %9.1f%s\n", C, ds, dd, dd/ds, 1000*(t1-t0)/ds, (dr>0?100.0*da/dr:0), tag
  }'
  wait
  PIDS=""
done
