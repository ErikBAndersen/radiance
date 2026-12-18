# GGUF models on Radiance

This fork loads llama.cpp GGUF files directly. One `rad-convert` command turns a GGUF of a supported
architecture into a Radiance `.rad` container, with no recipe, and the card serves the GGUF's own
block types (Q4_K, IQ4_XS, ...) with native kernels. Everything else is upstream Radiance 2.10.1
(plus the upstream fixes the README lists, accepted for the next release); fixes that are not GGUF-specific go upstream as pull requests.

Written for an AMD Radeon AI PRO R9700 (RDNA4, `gfx1201`, 32 GB). Configuration keys mentioned here
are documented in [`GUIDE.md`](GUIDE.md); the tools in [`TOOLS.md`](TOOLS.md).

There is no prebuilt image of this fork. Build it from source, on branch `gguf-onramp`, as the
[README](../README.md)'s *Build from Source* section describes:

```sh
./build.sh                                                 # build for the attached GPUs + fast tests
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # or cross-compile for the R9700
```

`stilldeadcode/radiance` images are upstream and do not read GGUF.

## One command: rad-serve

`tools/rad-serve` runs the whole sequence — convert, write a yaml for one R9700, serve — so the
common case needs no hand-written file:

```sh
tools/rad-serve /models/Bonsai-1.7B-Q4_K_M.gguf
```

It finds rad-convert and radiance in `$RADIANCE_BIN_DIR`, else the repo's `build/bin`, else `PATH`,
and says which it uses; with a build tree it also sets `RADIANCE_HOME` to its `radiance_home`
unless one is set already. It converts to `~/.cache/radiance-gguf/NAME.rad` (`--out DIR` to move it)
only when that container is missing, older than the GGUF, or unfinished beside a journal; the
conversion log is kept next to it as `NAME.convert.log`, and a failed conversion prints rad-convert's
`E` lines and exits with its code. NAME, the name the model is served under, is the GGUF's file name
without a `-00001-of-0000N` split suffix and without `.gguf`, in lower case (`--name` to set it).
A split is given by its first file; a later part is refused with the first file's name, as
rad-convert refuses it (section 2). Then it writes `NAME.yaml` and runs
`radiance --config NAME.yaml`.

Presets for one R9700 (32 GB), printed with their reasons before the server starts. Every one can
be overridden on the command line:

| yaml key | preset | flag |
|---|---|---|
| `tp` | `1` | — (one card) |
| `kv-cache-dtype` | `i8` | `--kv bf16` |
| `max-num-seqs` | `4` | `--seqs N` |
| `max-model-len` | `32768` | `--ctx N` |
| `server.port` | `8000` | `--port N` |

When the converted container is larger than about 28 GiB, the yaml also gets
`placement: expert_tiered` with `host-pool-mib` set to the container's size minus 24 GiB, rounded
up to 1 GiB (`--host-pool-mib N` overrides the pool); the `amdgpu` driver caps total pinned memory,
so check it against the machine's RAM (section 5). Everything after `--` goes to radiance, for
example `-- --check` validates the file, and `--dry-run` prints the yaml and the commands without
converting or serving:

```
$ tools/rad-serve --dry-run /models/Bonsai-1.7B-Q4_K_M.gguf
rad-serve: rad-convert /radiance/build/bin/rad-convert (repo build/bin)
rad-serve: radiance /radiance/build/bin/radiance (repo build/bin)
rad-serve: RADIANCE_HOME /radiance/build/radiance_home (the build tree's)
rad-serve: model bonsai-1.7b-q4_k_m (the GGUF's file name, lower case)
rad-serve: port 8000 (--port to change)
rad-serve: tp 1 (one R9700)
rad-serve: kv-cache-dtype i8 (R9700 preset; --kv bf16 to change)
rad-serve: max-num-seqs 4 (R9700 preset; --seqs to change)
rad-serve: max-model-len 32768 (--ctx to change)
rad-serve: model file /home/you/.cache/radiance-gguf/bonsai-1.7b-q4_k_m.rad
rad-serve: placement auto (the GGUF (an estimate: the container keeps its blocks unchanged) 1.0 GiB,
under the about-28 GiB mark where an R9700 spills its routed experts to host RAM; --host-pool-mib
forces expert_tiered)
--- /home/you/.cache/radiance-gguf/bonsai-1.7b-q4_k_m.yaml (not written: --dry-run)
server:
  port: 8000
models:
  bonsai-1.7b-q4_k_m:
    model: /home/you/.cache/radiance-gguf/bonsai-1.7b-q4_k_m.rad
    tp: 1
    kv-cache-dtype: i8
    max-num-seqs: 4
    max-model-len: 32768
--- commands
/radiance/build/bin/rad-convert /models/Bonsai-1.7B-Q4_K_M.gguf -o /home/you/.cache/radiance-gguf/bonsai-1.7b-q4_k_m.rad   # log: /home/you/.cache/radiance-gguf/bonsai-1.7b-q4_k_m.convert.log
/radiance/build/bin/radiance --config /home/you/.cache/radiance-gguf/bonsai-1.7b-q4_k_m.yaml
```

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
4. If it still refuses, report it (section 7).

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
measurements below: Radiance with `kv-cache-dtype: bf16` and no drafter; llama.cpp with flash
attention on, f16 KV and one parallel slot. Both speak the OpenAI HTTP API, so the same client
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

Measured on one R9700, llama.cpp HIP b9fcf77a4: Bonsai-1.7B, one GGUF per block type, converted
with no recipe. Top-1 is the greedy next token equal to llama.cpp's at 40 positions.

| Type | top-1 | decode tok/s Radiance | llama.cpp |
|---|---|---|---|
| IQ1_S | 39/40 | 241.0 | 215.7 |
| IQ2_XXS | 40/40 | 286.1 | 200.1 |
| IQ3_XXS | 40/40 | 219.7 | 211.9 |
| IQ4_NL | 39/40 | 251.0 | 235.2 |
| IQ4_XS | 40/40 | 250.3 | 229.8 |
| Q1_0 | 40/40 | 260.6 | 239.1 |
| Q4_0 | 40/40 | 253.8 | 241.9 |
| Q4_K | 40/40 | 227.3 | 230.0 |
| Q4_K_M | 40/40 | 217.6 | 222.1 |
| Q5_0 | 39/40 | 228.3 | 223.3 |
| Q5_1 | 39/40 | 229.7 | 217.8 |
| Q5_K | 40/40 | 198.8 | 219.9 |
| Q6_K | 40/40 | 201.9 | 211.7 |
| Q8_0 | 40/40 | 189.8 | 184.2 |

Radiance decodes faster than llama.cpp HIP on 10 of the 14; Q4_K, Q4_K_M, Q5_K and Q6_K are still slower and are
being worked on. A 1.7B model's decode is partly launch overhead, so these figures say more about
correctness than about speed. llama.cpp's Vulkan backend is often faster than its HIP backend on
RDNA4 for MoE decode; a comparison against Vulkan on the same files is next.

## 5. Large models (MoE bigger than the card)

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

## 6. Known limits and pitfalls

- TQ1_0 and TQ2_0 are not served yet.
- Q4_1, Q2_K, Q3_K, IQ2_XS, IQ2_S, IQ3_S, IQ1_M and the `_M`/`_XS` mixes are CPU-tested only
  (branch `gguf-quants`), not in a release.
- Q4_K, Q4_K_M, Q5_K and Q6_K decode slower than llama.cpp HIP today; the other ten measured types
  decode faster (section 4).
- `draft-suffix-max` on 2.9.0: with `draft-suffix: on`, every value from 16 up to the allowed 32
  changes greedy output on Qwen4 — wrong from the first line, deterministic. 15 and below give the
  same text as `draft-suffix` off. Keep it at 15 or less. This is an upstream bug, not
  GGUF-specific; fixed by upstream PR #1319, not yet merged.
- The Qwen3.5/3.6, Llama, Nemotron-H, GLM-5.x and DeepSeek V4.1 plugins read GGUF but are untested here.
- A dense Qwen3 GGUF carries no drafter, embedding/reranking GGUFs and `qwen3moe` are refused, and
  float GGUFs (file type 0, 1, 32) are not claimed (section 1).
- No prebuilt Docker image of this fork; upstream images do not read GGUF.

## 7. Reporting a problem

Include:

- the whole `rad-convert` output, plan lines especially:
  ```sh
  build/bin/rad-convert model.gguf -o model.rad > convert.log 2>&1
  ```
- the server log (the foreground output, or `docker logs <container>`);
- the GGUF's file name and its block type(s), as the plan names them (`rad-info -v model.rad`
  lists every tensor and its encoding);
- the branch and commit you built, and the commands you ran.
