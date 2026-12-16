# GGUF models on Radiance

This fork loads llama.cpp GGUF files directly. One `rad-convert` command turns a GGUF of a supported
architecture into a Radiance `.rad` container, with no recipe, and the card serves the GGUF's own
block types (Q4_K, IQ4_XS, ...) with native kernels. Everything else is upstream Radiance 2.9.0;
fixes that are not GGUF-specific go upstream as pull requests.

Written for an AMD Radeon AI PRO R9700 (RDNA4, `gfx1201`, 32 GB). Configuration keys mentioned here
are documented in [`GUIDE.md`](GUIDE.md); the tools in [`TOOLS.md`](TOOLS.md).

There is no prebuilt image of this fork. Build it from source, on branch `gguf-onramp`, as the
[README](../README.md)'s *Build from Source* section describes:

```sh
./build.sh                                                 # build for the attached GPUs + fast tests
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # or cross-compile for the R9700
```

`stilldeadcode/radiance` images are upstream and do not read GGUF.

## 1. What works

Block types served on the card with native kernels (GPU-tested, no recipe):

| Family | Types |
|---|---|
| legacy | Q4_0, Q5_0, Q5_1, Q8_0 |
| k-quants | Q4_K, Q5_K, Q6_K, and Q4_K_M files (whose fused weights mix types: served part by part) |
| i-quants | IQ1_S, IQ2_XXS, IQ3_XXS, IQ4_NL, IQ4_XS |
| ternary/binary | Q1_0 (Bonsai) |

On branch `gguf-quants`, CPU-tested bit-exact against llama.cpp, GPU tests pending: Q4_1, Q2_K,
Q3_K, IQ2_XS, IQ2_S, IQ3_S, IQ1_M, and the Q2_K / Q3_K_M / IQ1_M / IQ2_M / IQ3_M / IQ3_XS mixes.
These merge into `gguf-onramp` once they pass. Not served yet: TQ1_0, TQ2_0.

Architectures GPU-tested on an R9700: Qwen3 (Bonsai), Qwen4-35B-A3B and its fine-tunes,
Qwen3.8-Flash-Next. The Qwen3.5/3.6, Llama, Nemotron-H, GLM-5.x and DeepSeek V4.1 plugins read GGUF too,
but are not yet tested here.

A dense Qwen3 GGUF repacks without requantisation: every linear and the token table are imported as
their block type's planes, bit for bit, and the norms stay f32 as stored. Not served: an embedding
or reranking GGUF (`qwen3.pooling_type`, refused by name), Qwen3 MoE (`qwen3moe`), and speculation.
A llama.cpp float file (file type 0, 1 or 32) carries no quantisation descriptor and is not claimed.

## 2. Convert

One command, no recipe:

```sh
build/bin/rad-convert Bonsai-1.7B-Q1_0.gguf --max-ctx 32768 -o bonsai-1.7b-q10.rad
```

`--max-ctx` only bounds the check declare runs at; the weights do not depend on it, and serving
sets its own `max-model-len`.

### Split files

Give the first file; the other parts are found next to it:

```sh
build/bin/rad-convert Qwen4-35B-A3B-Q5_K_M-00001-of-00002.gguf -o qwen4-q5km.rad
```

A later part is refused with the first file's name:

```
Qwen4-35B-A3B-Q5_K_M-00002-of-00002.gguf is part 00002 of a 2-file GGUF split: give its first
file, Qwen4-35B-A3B-Q5_K_M-00001-of-00002.gguf, and the others are read with it
```

### Reading the plan

Before writing anything, `rad-convert` prints a plan. Log lines start with `I` (info), `W` (warn)
or `E` (error).

The summary line counts three kinds of weight:

```
I plan     <N> weight(s): <Q> quantised by the recipe, <K> kept as the checkpoint holds them, <I> imported from its packed codes
```

- **Exact.** GGUF block tensors are the "imported from its packed codes" count: their bytes become
  the container's planes, unchanged. Plain tensors (the f32 norms) are "kept as the checkpoint
  holds them". Both are exact.
- **Re-quantised.** The "quantised by the recipe" count. Without `--recipe` or `--quant` it is 0:
  a plain convert re-quantises nothing. A recipe is only needed to override.
- **Cast.** A block type no kernel reads — small tensors the graph reads in bf16 by design
  (Qwen4-Exp's `ssm_ab`, the hyper-connection mixers, an MTP fc) — gets a cast rule added for you,
  to the dtype the op declares (f32 or f16 if so, else bf16). Each added rule is logged and
  recorded in the container's recipe:
  ```
  I auto-cast <pattern> -> <dtype> (<N> weight(s)): no kernel reads <what>
  ```
  `--no-auto-cast` refuses instead of casting.
- **"By part".** A Q4_K_M file fuses some weights out of parts of different block types. Each part
  is stored and served on its own, one GEMM a part:
  ```
  radiance: 'blk.0.attn_qkv.weight' is GGUF q8_0, q8_0, q4_0 by part: a GEMM a part
  ```
  The fused whole then appears as
  ```
  I 'blk.0.attn_qkv.weight' was asked about and not declared, so it is not written (...)
  ```
  That pair of lines is normal, not an error.

`--plan-only` prints the plan and writes nothing.

### A refusal, and what to do

The converter refuses, by tensor name, anything it cannot serve. It exits non-zero with one
`E` line per weight, each naming the tensor and the reason:

```
E   '<tensor>': <reason>
```

If no cast would serve the refused weights it stops with:

```
E declare refused the weights above, and none is a GGUF block tensor a cast would serve
```

or, when ops have no kernel at all:

```
E <N> op(s) resolved to no kernel in any domain at --kv-cache-dtype bf16, so nothing can read the weights they take:
E     <op>
```

What to do:

1. Read the tensor name and reason, and check the block type and architecture against section 1.
   A type listed there as CPU-tested only is not served on this branch yet.
2. Run with `--plan-only` to see the plan without writing.
3. A recipe can override the plan (`--recipe`, `--quant`; syntax in [`TOOLS.md`](TOOLS.md)).
4. If it still refuses, report it (section 8).

## 3. Serve

A minimal `radiance.yaml` for a converted model:

```yaml
server:
  port: 8000
models:
  bonsai-1.7b:
    model: /models/bonsai-1.7b-q10.rad
```

From a build tree:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check   # validate and print the resolved config
build/bin/radiance --config radiance.yaml
```

A request:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"bonsai-1.7b","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

The config the Bonsai measurements ran with (a converted Q4_K_M GGUF):

```yaml
server:
  host: 127.0.0.1
  port: 8000
  api-key-env: RADIANCE_API_KEY
memory:
  gpu-headroom-mib: 768
  host-headroom-mib: 16384
scheduler:
  load-timeout: 900s
models:
  qwen4:
    model: /models/bonx/bonsai17-Q4_K_M-mix.rad
    tp: 1
    kv-cache-dtype: bf16
    max-num-seqs: 4
    max-model-len: 16384
```

Docker: there is no prebuilt image of this fork, and upstream `stilldeadcode/radiance` images do
not read GGUF — build this branch and run its binaries. Standalone `docker run` flags and custom
image targets (`docker/build.sh`) are in [`DOCKER.md`](DOCKER.md); serving several models behind
one port is in [`MULTIMODEL.md`](MULTIMODEL.md).

## 4. Compare with llama.cpp on the same file

The idea: one GGUF, two servers, greedy decoding, the same prompts. `rad-convert` the file once and
serve the `.rad` with Radiance; serve the GGUF itself with `llama-server`. Settings used for the
measurements in section 5: Radiance with `kv-cache-dtype: bf16` (i8 for the native IQ4R-V4 arm),
llama.cpp with flash attention on, f16 KV and one parallel slot; arms ran with no drafter and
with each engine's MTP head. Both speak the OpenAI HTTP API, so the same client
works against either.

```sh
# Radiance: radiance.yaml points at the converted .rad
build/bin/radiance --config radiance.yaml                        # serves on :8000

# llama.cpp, on the GGUF itself
llama-server -m /path/to/Bonsai-1.7B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8086 -ngl 99 -fa on -ctk f16 -ctv f16 -np 1 -c 16384
```

Send the same prompts to both with the samplers off (temperature 0) and compare the tokens and the
decode speed.

Section 5 collects the measurements taken this way on 2026-12-16.

## 5. Speed and accuracy

Measured 2026-12-16 on one R9700 (32 GB). Radiance is this branch, `gguf-onramp`, on upstream 2.9.0.
llama.cpp ran its HIP backend and, for the three-engine and Qwen4 tables, its Vulkan backend on the
host with Mesa RADV. Greedy decoding, one sequence, one server at a time. Top-1 is the greedy next
token equal to llama.cpp HIP's at 40 positions of the same file; KL is the divergence of the
next-token distribution from llama.cpp HIP's at those positions.

### Bonsai-1.7B against llama.cpp HIP: 27 block types

One GGUF per block type, converted with no recipe, served by Radiance and by llama.cpp HIP.
Decode tok/s: R is Radiance, L is llama.cpp HIP.

| Type | top-1 | KL median | decode tok/s R | decode tok/s L |
|---|---|---|---|---|
| IQ1_M | 40/40 | 0.00021 | 199.9 | 230.5 |
| IQ1_M-mix | 40/40 | 0.00035 | 210.3 | 216.5 |
| IQ1_S | 39/40 | 0.00029 | 241.0 | 215.7 |
| IQ2_M-mix | 39/40 | 0.00026 | 226.6 | 203.1 |
| IQ2_S | 38/40 | 0.00037 | 218.0 | 202.1 |
| IQ2_XS | 38/40 | 0.00037 | 218.1 | 198.0 |
| IQ2_XXS | 40/40 | 0.00033 | 286.1 | 200.1 |
| IQ3_M-mix | 40/40 | 0.00040 | 214.0 | 209.2 |
| IQ3_S | 40/40 | 0.00031 | 220.1 | 205.6 |
| IQ3_XS-mix | 40/40 | 0.00038 | 217.0 | 200.9 |
| IQ3_XXS | 40/40 | 0.00037 | 219.7 | 211.9 |
| IQ4_NL | 39/40 | 0.00027 | 251.0 | 235.2 |
| IQ4_XS | 40/40 | 0.00031 | 250.3 | 229.8 |
| Q1_0 | 40/40 | 0.00040 | 260.6 | 239.1 |
| Q2_K | 39/40 | 0.00058 | 233.0 | 236.9 |
| Q2_K-mix | 39/40 | 0.00028 | 226.2 | 210.6 |
| Q3_K | 40/40 | 0.00035 | 229.0 | 212.7 |
| Q3_K_M-mix | 39/40 | 0.00027 | 219.1 | 223.5 |
| Q4_0 | 40/40 | 0.00025 | 253.8 | 241.9 |
| Q4_1 | 39/40 | 0.00043 | 244.8 | 234.6 |
| Q4_K | 40/40 | 0.00029 | 227.3 | 230.0 |
| Q4_K_M-mix | 40/40 | 0.00025 | 217.6 | 222.1 |
| Q5_0 | 39/40 | 0.00035 | 228.3 | 223.3 |
| Q5_1 | 39/40 | 0.00030 | 229.7 | 217.8 |
| Q5_K | 40/40 | 0.00040 | 198.8 | 219.9 |
| Q6_K | 40/40 | 0.00038 | 201.9 | 211.7 |
| Q8_0 | 40/40 | 0.00034 | 189.8 | 184.2 |

Radiance decodes faster on 19 of the 27 types. llama.cpp HIP decodes IQ1_M, IQ1_M-mix, Q2_K,
Q3_K_M-mix, Q4_K, Q4_K_M-mix, Q5_K and Q6_K faster.

### Bonsai-1.7B on three engines: six types

The same model on Radiance, llama.cpp HIP and llama.cpp Vulkan; short decode, 16K decode and 16K
prefill in tok/s. Top-1 is against the HIP arm of the same file, which is the reference. These and
the 27-type run above are independent measurements, so a type's top-1 can differ by one position
between the two tables (Q4_0 is 40/40 above, 39/40 here).

| Type | Engine | short decode | 16K decode | 16K prefill | top-1 |
|---|---|---|---|---|---|
| IQ4_XS | Radiance | 248.9 | 143.2 | 13181.0 | 40/40 |
| IQ4_XS | llama.cpp HIP | 231.5 | 133.9 | 5916.2 | ref |
| IQ4_XS | llama.cpp Vulkan | 216.8 | 147.4 | 4956.3 | 40/40 |
| Q4_0 | Radiance | 255.5 | 143.4 | 12750.5 | 39/40 |
| Q4_0 | llama.cpp HIP | 242.0 | 138.2 | 5997.0 | ref |
| Q4_0 | llama.cpp Vulkan | 225.2 | 148.4 | 4820.9 | 39/40 |
| Q4_K | Radiance | 229.1 | 135.6 | 12516.7 | 39/40 |
| Q4_K | llama.cpp HIP | 229.3 | 134.8 | 5708.5 | ref |
| Q4_K | llama.cpp Vulkan | 226.4 | 148.8 | 4983.6 | 40/40 |
| Q5_K | Radiance | 200.2 | 125.0 | 12261.1 | 39/40 |
| Q5_K | llama.cpp HIP | 219.1 | 131.2 | 5702.7 | ref |
| Q5_K | llama.cpp Vulkan | 213.7 | 143.0 | 4790.2 | 39/40 |
| Q6_K | Radiance | 202.0 | 125.2 | 11940.5 | 40/40 |
| Q6_K | llama.cpp HIP | 211.3 | 126.1 | 4741.0 | ref |
| Q6_K | llama.cpp Vulkan | 183.5 | 132.4 | 4610.5 | 40/40 |
| Q8_0 | Radiance | 189.7 | 122.8 | 12842.0 | 40/40 |
| Q8_0 | llama.cpp HIP | 184.1 | 117.5 | 5961.4 | ref |
| Q8_0 | llama.cpp Vulkan | 173.4 | 122.7 | 4922.7 | 39/40 |

On short decode Radiance is fastest on IQ4_XS, Q4_0 and Q8_0, and llama.cpp HIP on Q4_K, Q5_K and
Q6_K. At 16K decode llama.cpp Vulkan is fastest on five of the six (Q8_0 is a tie: Radiance 122.8, Vulkan 122.7), with Radiance ahead of HIP on four
(IQ4_XS, Q4_0, Q4_K, Q8_0). On 16K prefill Radiance is fastest on all six, at more than twice
llama.cpp HIP.

### Qwen4-35B-A3B UD-Q4_K_XL

The UD-Q4_K_XL GGUF served by Radiance and by llama.cpp, with no drafter and with MTP; Radiance's
native IQ4R-V4 container on stock Radiance 2.9.0 is listed for reference (it ran an i8 KV cache,
the GGUF arms a bf16 one). tok/s; top-1 against llama.cpp HIP on the same GGUF (the HIP row is the
reference), measured on the no-drafter arms.

| Engine | Drafter | short decode | 16K decode | 16K prefill | top-1 |
|---|---|---|---|---|---|
| Radiance | none | 100.5 | 98.6 | 6478.5 | 37/40 |
| Radiance | MTP 2 | 124.8 | 128.5 | 6497.0 | - |
| llama.cpp HIP | none | 61.6 | 56.9 | 3024.4 | ref |
| llama.cpp HIP | MTP 2 | 84.4 | 79.3 | 2927.8 | - |
| llama.cpp HIP | MTP 3 | 79.5 | 81.5 | 2945.2 | - |
| llama.cpp Vulkan | none | 73.3 | 69.7 | 2333.2 | 36/40 |
| llama.cpp Vulkan | MTP 2 | 70.5 | 67.2 | 2535.2 | - |
| llama.cpp Vulkan | MTP 3 | 67.1 | 72.0 | 2571.8 | - |
| Radiance (native IQ4R-V4) | MTP 2 | 223.2 | 218.7 | 9195.7 | - |
| Radiance (native IQ4R-V4) | MTP 3 | 202.0 | 203.9 | 9215.0 | - |

Radiance's GGUF arm is ahead of both llama.cpp backends on short decode, 16K decode and prefill,
with and without MTP. For llama.cpp Vulkan, MTP gains little: its no-drafter arm is its fastest
short decode (73.3), and at 16K its MTP 3 (72.0) is a few tok/s over its no-drafter arm (69.7)
while its MTP 2 (67.2) is under it. The native IQ4R-V4 container decodes faster than the GGUF
conversion (223.2 against 124.8 tok/s, both with MTP 2) and prefills faster too (9195.7 against
6497.0).

### How it was measured

The three-engine and Qwen4 tables: one R9700, one server at a time, every arm discarding a
warm-up, then run without a drafter and with each engine's MTP setting. Short decode is
speed-probe.py — 256 tokens from a short prompt, median of 3 runs after 2 warm-ups. The 16K
numbers are lp16k.py — a fresh random-word prompt of about 16K tokens per run, so no prefix
cache can hit, streamed; prefill is prompt tokens divided by the time to first token, and 16K
decode is the speed after it. Top-1 is xeng.py, greedy decoding with the samplers off, against
llama.cpp HIP serving the same file, on the Bonsai arms and the no-drafter Qwen4 GGUF arms.
llama.cpp for these runs is built at 3a4d304 (2026-12-09, with built-in MTP): the HIP build, and
the Vulkan build run on the host with Mesa RADV, pinned to `radeon_icd.json`, taskset to the same
CPUs. KV cache: f16 in llama.cpp, bf16 in Radiance for the GGUF arms, i8 for the native IQ4R-V4
arm. The 27-type table above is the same comparison against llama.cpp HIP: top-1 and KL at 40
positions, and the greedy text of 16 prompts.

Greedy text matching: across those 16 prompts, Radiance's greedy text is identical to llama.cpp
HIP's on 5 to 12 of them, depending on block type. That is expected between engines, not a sign
of a wrong conversion: they sum floats in a different order, so a near-tie at one position can
fall either way, and once the texts differ they stay apart. Top-1 and KL, which compare the
distributions at each position, are the agreement numbers to read.

## 6. Large models (MoE bigger than the card)

`placement: expert_tiered` spills a model's routed experts into pinned host RAM and migrates hot
experts into VRAM dynamically. The pool's size is `host-pool-mib`, split evenly across TP ranks.
The `amdgpu` driver limits total pinned memory to roughly `RAM - RAM/64 - 1.5 GiB`. Use
`expert-profile` and `expert-pin-top` to keep the hottest decode experts resident in VRAM. For a
model larger than VRAM plus RAM, `weights-disk-tier: true` streams cold weights from disk. KV
pressure drops with `kv-cache-dtype: i8` (about half the KV VRAM), and on hybrid models lowering
`max-num-seqs` (for example to 8) frees the per-sequence recurrent state's VRAM.

```yaml
models:
  flash-next:
    model: /models/qwen3.8-flash-next-ud-q4_k_xl.rad
    placement: expert_tiered
    host-pool-mib: <MiB of pinned host RAM>   # total, split evenly across ranks
    kv-cache-dtype: i8
    max-num-seqs: 8
```

Measured, Qwen3.8-Flash-Next UD-Q4_K_XL (larger than the card, experts partly in host memory):
Radiance decodes at about 35 tok/s (44 with its MTP head) against llama.cpp's best setting at 19.7
(28.8), about 1.6x; llama.cpp reads the prompt about 1.4x faster.

## 7. Known limits and pitfalls

- TQ1_0 and TQ2_0 are not served yet.
- Q4_1, Q2_K, Q3_K, IQ2_XS, IQ2_S, IQ3_S, IQ1_M and the `_M`/`_XS` mixes are CPU-tested only
  (branch `gguf-quants`), not in a release.
- Q2_K, Q3_K_M-mix, Q4_K, Q4_K_M-mix, Q5_K, Q6_K, IQ1_M and IQ1_M-mix decode slower than llama.cpp HIP
  today; the other 19 measured types decode faster (section 5).
- `draft-suffix-max` on 2.9.0: with `draft-suffix: on`, every value from 16 up to the allowed 32
  changes greedy output on Qwen4 — wrong from the first line, deterministic. 15 and below give the
  same text as `draft-suffix` off. Keep it at 15 or less. This is an upstream bug, not
  GGUF-specific; fixed by upstream PR #1319, not yet merged.
- The Qwen3.5/3.6, Llama, Nemotron-H, GLM-5.x and DeepSeek V4.1 plugins read GGUF but are untested here.
- A dense Qwen3 GGUF carries no drafter, embedding/reranking GGUFs and `qwen3moe` are refused, and
  float GGUFs (file type 0, 1, 32) are not claimed (section 1).
- No prebuilt Docker image of this fork; upstream images do not read GGUF.

## 8. Reporting a problem

Include:

- the whole `rad-convert` output, plan lines especially:
  ```sh
  build/bin/rad-convert model.gguf -o model.rad > convert.log 2>&1
  ```
- the server log (the foreground output, or `docker logs <container>`);
- the GGUF's file name and its block type(s), as the plan names them (`rad-info -v model.rad`
  lists every tensor and its encoding);
- the branch and commit you built, and the commands you ran.
