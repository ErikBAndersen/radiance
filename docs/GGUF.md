# GGUF models on Radiance

This fork loads llama.cpp GGUF files directly. One `rad-convert` command turns a GGUF of a supported
architecture into a Radiance `.rad` container, with no recipe, and the card serves the GGUF's own
block types (Q4_K, IQ4_XS, ...) with native kernels. Everything else is upstream Radiance 2.12.1;
fixes that are not GGUF-specific go upstream as pull requests.

Stock Radiance 2.12.1 converts GGUFs too, into its own encodings with a recipe (the `rad-convert`
section of [`TOOLS.md`](TOOLS.md)). This guide is about serving a GGUF's blocks as the file holds
them, which this fork does, and which radiance-gguf-pack does as plugins for stock Radiance (Llama,
Mistral and Qwen3 dense so far; exact serving is moving there).

Written for an AMD Radeon AI PRO R9700 (RDNA4, `gfx1201`, 32 GB). Configuration keys mentioned here
are documented in [`GUIDE.md`](GUIDE.md); the tools in [`TOOLS.md`](TOOLS.md).

There is no prebuilt image of this fork. Build it from source, on branch `gguf-2.12.1`, as the
[README](../README.md)'s *Build from Source* section describes:

```sh
./build.sh                                                 # build for the attached GPUs + fast tests
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # or cross-compile for the R9700
```

`stilldeadcode/radiance` images are upstream and do not include this fork's GGUF serving.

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

Block types served on the card with native kernels (no recipe):

| Family | Types |
|---|---|
| legacy | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 |
| k-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |
| i-quants | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
| ternary/binary | Q1_0, Q2_0 (Prism's Bonsai files) |

llama.cpp's mixed files (Q2_K, Q3_K_M, Q4_K_M, IQ2_M, ...) are served tensor by tensor; a fused
weight whose parts mix types is served part by part. TQ1_0 and TQ2_0 are written as Q2_0 planes,
exactly (tested on the host only). MXFP4 and NVFP4 have no kernel here: they are dequantised and
cast to the dtype the op declares, and the plan says so. The per-type card tests
(`r4d_ggml_wm_device_test`) last ran on the 2.9.0-based branches.

Architectures served from a GGUF on an R9700: Qwen3 (Bonsai-1.7B), Qwen3.5 (Ternary-Bonsai-2.5-27B),
Qwen4-35B-A3B and its fine-tunes, Qwen3.8-Flash-Next. The GLM-5.3-Flash GGUF converts (checked on
the host) but has not been served here; the Llama, Nemotron-H and DeepSeek V4.1 plugins read GGUF
too, but are not tested here.

A dense Qwen3 GGUF repacks without requantisation: every linear and the token table are imported as
their block type's planes, bit for bit, and the norms stay f32 as stored. Not served: an embedding
or reranking GGUF (`qwen3.pooling_type`, refused by name), Qwen3 MoE (`qwen3moe`), and speculation.
A llama.cpp float file (file type 0, 1 or 32) states its file type like a quantised one, so the
plugin that serves its architecture's GGUFs picks it up.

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

The summary line counts the weights by what happens to them:

```
I plan     <N> weight(s): <Q> quantised by the recipe, <C> cast by the recipe (to <dtypes>), <K> kept as the checkpoint holds them, <I> imported from its packed codes
```

The cast count appears only when there is a cast. A second line counts a GGUF's weights alone:

```
I plan     weights: <E> exact as the file holds them, <R> re-encoded exactly, <C> cast (<X> of them exact), <Q> re-quantised by the recipe
```

- **Exact.** GGUF block tensors are the "imported from its packed codes" count: their bytes become
  the container's planes, unchanged. Plain tensors (the f32 norms) are "kept as the checkpoint
  holds them". Both are exact.
- **Re-quantised.** The "quantised by the recipe" count. Without `--recipe` or `--quant` it is 0:
  a plain convert re-quantises nothing. A recipe is only needed to override.
- **Cast.** A block type no kernel reads — small tensors the graph reads in bf16 by design
  (Qwen4-Exp's `ssm_ab`, the hyper-connection mixers, an MTP fc) — gets a cast rule added for you,
  to the dtype the op declares (f32 or f16 if so, else bf16). These rules are counted as "cast by
  the recipe" (2.12.0 counts cast rules apart from quantisers). Each added rule is logged and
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
README's Bonsai measurements: Radiance with `kv-cache-dtype: bf16` and no drafter; llama.cpp with
flash attention on, f16 KV and one parallel slot. Both speak the OpenAI HTTP API, so the same
client works against either.

```sh
# Radiance: radiance.yaml points at the converted .rad
build/bin/radiance --config radiance.yaml                        # serves on :8000

# llama.cpp, on the GGUF itself
llama-server -m /path/to/Bonsai-1.7B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8086 -ngl 99 -fa on -ctk f16 -ctv f16 -np 1 -c 16384
```

Send the same prompts to both with the samplers off (temperature 0) and compare the tokens and the
decode speed.

The [README](../README.md#results) has the measurements: Qwen4-35B-A3B UD-Q4_K_XL in llama.cpp HIP,
llama.cpp Vulkan and Radiance, scored against a CPU F32 run of the same GGUF; Bonsai-1.7B with one
GGUF per block type; and two models larger than the card. Each result names the branch it was
measured on.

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

Measured on the 2.9.0-based branch `gguf-flashnext` (2026-12-14 and 2026-12-15), Qwen3.8-Flash-Next
UD-Q4_K_XL, larger than the card: Radiance decodes at about 35 tok/s (44.1 with MTP 2), llama.cpp
HIP at 21.3 (28.8 with MTP 2), the best of the three expert placements tried. On three prompts of
about 4.5K tokens, Radiance prefilled 279 / 305 tok/s, 546 / 530 with `--prefill-stage-min auto`
and `max-num-batched-tokens: 8192`, `prefill-span: 4`; llama.cpp 367 / 374.

## 6. Known limits and pitfalls

- This branch (2.12.1) is built and host-tested but has not yet been run on a card; the
  measurements in the README come from the earlier branches they name.
- 2.12.0's GGUF reader splits a Qwen4 file's fused projections (`attn_qkv_gate`, `ssm_beta_alpha`,
  `hc_*_down_inject`) into separate tensors. A container holds its weights under the plugin's own
  names whichever spelling it was converted from, so containers from earlier branches should load
  unchanged; that is not yet checked on a card.
- Every part of a split GGUF must be on disk (2.11.0's split reader, #1355), even when `--add`
  supplies the only tensor a missing part holds, as an external n-gram table can for a Qwen4 file
  whose last part is its table. Earlier branches only warned.
- On Bonsai-1.7B, IQ1_M, Q2_K, Q4_K, Q5_K, Q6_K and the IQ1_M, Q3_K_M and Q4_K_M mixes decoded
  slower than llama.cpp HIP; the other 19 measured files decoded faster (README).
- TQ1_0 and TQ2_0 are converted to Q2_0 and tested on the host only.
- The Llama, Nemotron-H and DeepSeek V4.1 plugins read GGUF but are untested here; the GLM-5.3-Flash
  GGUF converts but has not been served.
- A dense Qwen3 GGUF carries no drafter, and embedding/reranking GGUFs and `qwen3moe` are refused
  (section 1).
- No prebuilt Docker image of this fork; upstream images do not include its GGUF serving.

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
