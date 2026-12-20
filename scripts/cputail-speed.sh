#!/bin/bash
# cputail-speed.sh -- for card owners: decode speed with the CPU tail off and on, one comparison line.
#
# Starts the server twice from the YAML you name (tail off, then tail on; a fresh server each time),
# sends one discarded warm-up request, then 6 short greedy decodes (3 prompts x 2) and one decode
# behind a ~16K-token prompt. Decode speed is (tokens - 1) / (time of the last streamed chunk - time
# of the first), so prefill is not in it. Prints one line, for example:
#   cputail-speed: model qwen4: short decode 25.2 -> 106.6 tok/s (+323%); after a 16012-token prompt 19.2 -> 85.3 tok/s (+344%); tail on: 95147 layers, merge timeouts 0
#
# The YAML must use placement: expert_tiered with a host pool, and a model whose routed experts the
# tail serves (see docs/CPU-TAIL.md and docs/CPU-TAIL-RELEASE.md). The script does not edit it.
# It uses the card, so stop other servers first. n=1 per arm: repeat it, and read a gain of a few
# percent as noise.
#
# usage: scripts/cputail-speed.sh -c radiance.yaml [-m MODEL_ID] [-p PORT] [-r] [-i IMAGE] [-v MOUNT]... [-C CPULIST] [-n THREADS] [-0 CPU0]
#   -c  server YAML (required). Its server.port is used unless -p is given.
#   -m  model id as the server lists it (default: the first id from /v1/models)
#   -p  port (default: from the YAML, else 8080)
#   -r  also set RADIANCE_CPU_TAIL_RESCUE=1 (needed for MXFP4 and trellis experts; read the caveats)
#   -i  run the server in this docker image instead of the `radiance` binary on PATH
#   -v  extra docker -v mount, repeatable (the model directory; the YAML is mounted for you)
#   -C  CPUs the server may use (docker --cpuset-cpus, or taskset); default all
#   -n  RADIANCE_CPU_TAIL_THREADS for the on run (default: the engine's)
#   -0  RADIANCE_CPU_TAIL_CPU0 for the on run (default: the engine places by the card's NUMA node)
# env: RADIANCE_API_KEY is used if set, else a random one is made (it is never printed).
#      RADIANCE_SPEED_WAIT (seconds to wait for a server, default 2400).
set -u
CFG=""; MID=""; PORT=""; RESCUE=0; IMG=""; MOUNTS=(); CPUS=""; NTHR=""; CPU0=""
while getopts "c:m:p:ri:v:C:n:0:" o; do case $o in
  c) CFG=$(realpath "$OPTARG");; m) MID=$OPTARG;; p) PORT=$OPTARG;; r) RESCUE=1;; i) IMG=$OPTARG;;
  v) MOUNTS+=(-v "$OPTARG");; C) CPUS=$OPTARG;; n) NTHR=$OPTARG;; 0) CPU0=$OPTARG;; *) exit 2;; esac; done
[ -n "$CFG" ] && [ -r "$CFG" ] || { echo "cputail-speed: -c radiance.yaml is required" >&2; exit 2; }
command -v python3 > /dev/null && command -v curl > /dev/null || { echo "cputail-speed: needs python3 and curl" >&2; exit 2; }
[ -n "$PORT" ] || PORT=$(awk '/^ *port:/ {print $2; exit}' "$CFG"); PORT=${PORT:-8080}
if [ -z "${RADIANCE_API_KEY:-}" ]; then RADIANCE_API_KEY=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'); fi
export RADIANCE_API_KEY
WAIT=${RADIANCE_SPEED_WAIT:-2400}
W=$(mktemp -d); trap 'cleanup' EXIT
CN="cputail-speed-$$"; SPID=""
cleanup(){ trap - EXIT; stop_server; rm -rf "$W"; }
stop_server(){ # stop_server [tag]: stops the server we started; with a tag, saves its log (with the shutdown stats line) as $W/<tag>.log
  if [ -n "$IMG" ]; then
    docker stop -t 90 "$CN" > /dev/null 2>&1
    [ -n "${1:-}" ] && docker logs "$CN" > "$W/$1.log" 2>&1
    docker rm -f "$CN" > /dev/null 2>&1
  elif [ -n "$SPID" ]; then
    kill "$SPID" 2> /dev/null; for _ in $(seq 90); do kill -0 "$SPID" 2> /dev/null || break; sleep 1; done; kill -9 "$SPID" 2> /dev/null
    [ -n "${1:-}" ] && cp "$W/$1.server.log" "$W/$1.log"
  fi
  SPID=""; sleep 5
}
RU=http://127.0.0.1:$PORT
hdr=(-H "Authorization: Bearer $RADIANCE_API_KEY")

cat > "$W/client.py" <<'PYEOF'
import json, os, sys, time, urllib.request
url, mid, out = sys.argv[1], sys.argv[2], sys.argv[3]
key = os.environ["RADIANCE_API_KEY"]
SHORT = ["Write a detailed essay on how a hash table resizes, with examples in C.",
         "Explain, step by step, how a B-tree handles insertion and node splits.",
         "Describe the history of the Roman aqueducts and how they were engineered."]
def ask(prompt, n):
    body = {"model": mid, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    rq = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    tf = tl = None; chunks = 0; usage = None
    with urllib.request.urlopen(rq, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            j = json.loads(d)
            if j.get("usage"): usage = j["usage"]
            for c in j.get("choices") or []:
                dl = c.get("delta") or {}
                if (dl.get("content") or "") + (dl.get("reasoning_content") or ""):
                    now = time.time(); tf = tf or now; tl = now; chunks += 1
    n = (usage or {}).get("completion_tokens", chunks)
    return {"tokens": n, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "tps": (n - 1) / (tl - tf) if tf and tl and tl > tf and n > 1 else 0.0}
runs = [ask(p, 320) for _ in range(2) for p in SHORT]
unit = "The quick brown fox jumps over the lazy dog while the committee reviews appendix %d of the maintenance manual. "
lg = ask("".join(unit % i for i in range(1, 760)) + "\nIn one paragraph, what is this text about?", 256)
sh = sorted(r["tps"] for r in runs)
json.dump({"short": sh[len(sh) // 2], "long": lg["tps"], "long_prompt": lg["prompt_tokens"], "runs": sh}, open(out, "w"))
PYEOF

start_server(){ # start_server <tag> [env VAR=VAL ...]; 0 when up
  local tag=$1; shift; local envs=("$@") t0; t0=$(date +%s)
  if [ -n "$IMG" ]; then
    local e=(); for v in "${envs[@]}"; do e+=(-e "$v"); done
    local pin=(); [ -n "$CPUS" ] && pin=(--cpuset-cpus "$CPUS")
    timeout -k 20 120 docker run -d --init --name "$CN" --network host "${pin[@]}" \
      --device /dev/kfd --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" --group-add "$(getent group video | cut -d: -f3)" \
      --security-opt seccomp=unconfined --ulimit memlock=-1 -e RADIANCE_API_KEY "${e[@]}" \
      -v "$CFG":/etc/radiance/radiance.yaml:ro "${MOUNTS[@]}" "$IMG" --config /etc/radiance/radiance.yaml > /dev/null 2> "$W/$tag.run.err" \
      || { echo "cputail-speed: docker run failed: $(tail -1 "$W/$tag.run.err")" >&2; docker rm -f "$CN" > /dev/null 2>&1; return 1; }
  else
    local pin=(); [ -n "$CPUS" ] && command -v taskset > /dev/null && pin=(taskset -c "$CPUS")
    env "${envs[@]}" "${pin[@]}" radiance --config "$CFG" > "$W/$tag.server.log" 2>&1 &
    SPID=$!
  fi
  until curl -sf -m 10 "${hdr[@]}" "$RU/v1/models" > "$W/models.json" 2> /dev/null; do
    if [ $(( $(date +%s) - t0 )) -ge "$WAIT" ]; then echo "cputail-speed: $tag: no server after ${WAIT}s" >&2; return 1; fi
    if [ -n "$IMG" ]; then [ "$(docker inspect -f '{{.State.Status}}' "$CN" 2> /dev/null)" = running ] || { echo "cputail-speed: $tag: server exited" >&2; docker logs "$CN" 2>&1 | tail -5 >&2; return 1; }
    else kill -0 "$SPID" 2> /dev/null || { echo "cputail-speed: $tag: server exited" >&2; tail -5 "$W/$tag.server.log" >&2; return 1; }; fi
    sleep 3; done
  [ -n "$MID" ] || MID=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["data"][0]["id"])' "$W/models.json")
  # one request is discarded: the first one after a start runs slower (and is what makes the tail bind)
  curl -s -m 900 -o /dev/null "${hdr[@]}" -H 'Content-Type: application/json' "$RU/v1/chat/completions" \
    -d "{\"model\":\"$MID\",\"messages\":[{\"role\":\"user\",\"content\":\"Warm-up: count from one to twenty in words.\"}],\"max_tokens\":96,\"temperature\":0}"
  return 0
}

# arm 1: off. The tail variables are cleared so a stale one in your shell cannot turn it on.
OFFENV=(RADIANCE_CPU_TAIL=0)
ONENV=(RADIANCE_CPU_TAIL=1); [ "$RESCUE" = 1 ] && ONENV+=(RADIANCE_CPU_TAIL_RESCUE=1)
[ -n "$NTHR" ] && ONENV+=(RADIANCE_CPU_TAIL_THREADS="$NTHR"); [ -n "$CPU0" ] && ONENV+=(RADIANCE_CPU_TAIL_CPU0="$CPU0")
for arm in off on; do
  if [ $arm = off ]; then start_server off "${OFFENV[@]}" || exit 1; else start_server on "${ONENV[@]}" || exit 1; fi
  echo "cputail-speed: $arm arm running (model $MID)" >&2
  timeout -k 20 3000 python3 -I "$W/client.py" "$RU" "$MID" "$W/$arm.json" || { echo "cputail-speed: $arm: the client failed" >&2; exit 1; }
  stop_server $arm
done

TAIL=$(grep -E 'cpu tail: [0-9]+ layers' "$W/on.log" | tail -1 | sed -E 's/.*(cpu tail: [0-9]+ layers[^;]*).*(merge timeouts [0-9]+).*/\1, \2/' | cut -c1-160)
if ! grep -q -E 'cpu tail: [0-9]+ workers started' "$W/on.log"; then
  echo "cputail-speed: WARNING the tail did not start in the on arm; first lines about it:" >&2
  grep -i -E 'cpu tail' "$W/on.log" | head -5 | cut -c1-240 >&2
fi
python3 -I - "$W/off.json" "$W/on.json" "$MID" "${TAIL:-no tail stats line}" <<'PYEOF'
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
def g(x, y): return "%.1f -> %.1f tok/s (%+.0f%%)" % (x, y, 100.0 * (y / x - 1)) if x > 0 else "%.1f -> %.1f tok/s" % (x, y)
print("cputail-speed: model %s: short decode %s; after a %s-token prompt %s; tail on: %s" % (
    sys.argv[3], g(a["short"], b["short"]), a["long_prompt"], g(a["long"], b["long"]), sys.argv[4]))
PYEOF
