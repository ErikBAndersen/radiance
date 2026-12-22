# Radiance + GGUF: llama.cpp GGUF blocks served as stored (Radiance 2.12.1, R9700 / RDNA4)

This is a fork of [Radiance](https://codeberg.org/StillDeadcode/radiance), an inference server for AMD GPUs. This
branch, `gguf-2.12.1`, is upstream Radiance 2.12.1 plus two things:

- **Exact GGUF serving.** `rad-convert` turns a llama.cpp GGUF into a Radiance container with no recipe and keeps
  every block tensor as the file holds it (Q4_K, Q6_K, IQ4_XS, Q1_0, ...). The card serves those blocks with kernels
  that decode each value by llama.cpp's own formula, so a model runs at the quality of its GGUF, and a fine-tune can
  run the day its GGUF appears.
- **One file, several engines.** Since the weights are the same bytes, Radiance and llama.cpp (HIP or Vulkan) can be
  compared on the same GGUF: speed, and each engine's KL divergence from the same reference.

Status of this branch: built and host-tested on 2.12.1; not yet run on a card. The results below come from the
earlier branches named with each one. 2.12.1 changed only the core (scheduler, engine, paging, fleet), none of the
GGUF code; every commit of `gguf-2.12.0` applied to it unchanged.

## Converting a GGUF with stock Radiance

You do not need this fork to convert a GGUF. Stock Radiance reads GGUFs: since 2.11.0 a split GGUF given by its
first part, and since 2.12.0 current llama.cpp Qwen4-35B-A3B files (fused projections, MTP block, K-quant
`ssm_out`, n-gram table), SentencePiece vocabularies, and the file's sampling defaults. 2.12.0 also dequantises
q2_K, q3_K, iq2_xs, iq2_s, iq3_s, iq4_xs and iq1_m blocks, so a recipe can re-quantise them to Radiance's own
encodings. Use stock `rad-convert` with a recipe ([docs/TOOLS.md](docs/TOOLS.md), `data/recipes/*gguf*`), and
measure the result with `--kld-record` / `--kld-ref`. A few stock plugins also serve GGUF experts or GGUF variants
of their models ([docs/ARCHITECTURES.md](docs/ARCHITECTURES.md)).

Much of that converter work came from this fork through issue
[#1420](https://codeberg.org/StillDeadcode/radiance/issues/1420) (list below). The maintainer welcomes changes that
turn a GGUF into a stock container, and out-of-tree architecture and kernel plugins are the supported path for
other formats.

Where this is going: the converter work in this branch goes upstream as more converter-only changes, and exact
GGUF serving moves into [radiance-gguf-pack](https://codeberg.org/ErikBAndersen/radiance-gguf-pack), out-of-tree
plugins for an unmodified stock image. The pack serves Llama, Mistral and Qwen3 dense GGUFs today; its release is
for Radiance 2.10.1. This fork should then shrink to stock Radiance plus the few core changes the pack still needs.
Until then, this branch is the release that has all of it.

## Results

One Radeon AI PRO R9700 (32 GB, power cap 240 W) in a host with two Xeon E5-2698 v4. Each result names the branch
it was measured on. None has been measured on 2.12.0 or 2.12.1 yet.

### Qwen4-35B-A3B UD-Q4_K_XL: one GGUF in every engine

Measured 2026-12-17; Radiance rows on the 2.10.1-based branch. The file is unsloth's UD-Q4_K_XL GGUF. Quality is
the KL divergence of each engine's next-token distribution from a CPU F32 run of the same GGUF, at 2,400 positions
of code, agent, chat, prose and non-English text (lower is better). Decode is one request, greedy, measured twice.

| engine, same GGUF | decode tok/s | prefill 16K tok/s | KL vs the F32 run [95%] | top-1 agreement |
|---|---|---|---|---|
| llama.cpp HIP (1f48d0c2d), bf16 KV | 55.3 / 62.6 | 3131 / 3190 | 0.0529 [0.0380, 0.0701] | 93.7 % |
| llama.cpp HIP, f16 KV | 62.5 / 62.5 | 3181 / 3140 | not measured | |
| llama.cpp Vulkan (3a4d30417), bf16 KV | 70.6 / 85.8 | 2052 / 2168 | 0.0461 [0.0328, 0.0618] | 93.9 % |
| llama.cpp Vulkan, f16 KV | 80.7 / 87.0 | 2895 / 3003 | not measured | |
| Radiance exact, defaults | 107.9 / 107.7 | 7123 / 7115 | 0.0511 [0.0392, 0.0645] | 93.4 % |
| Radiance exact, `RADIANCE_GGML_CHAIN=1 R4D_ATTN_GQ_CHAIN=1` | 122.4 / 122.4 | 7134 / 7133 | as the row above | |

- Radiance's KL is 0.965 times llama.cpp HIP's [0.801, 1.172]: parity.
- The two environment variables are off by default. That row was measured in a later session, on the 2.10.1-based
  branch `up2101-q4exact-speed`. Its commits are on this branch, and its last one is upstream as #1362. Against the
  same F32 run, its greedy decode steps are as close as the default row's (KL difference +0.0004 [-0.0057, +0.0069]
  over 789 steps).
- With each engine's own MTP head and 2 draft tokens: Radiance exact 113.8 tok/s, llama.cpp HIP 70.6 / 68.5,
  llama.cpp Vulkan 66.2 / 63.5.
- On the 2.11.0-based branch (2026-12-19), the same container decoded at 109.1 tok/s and prefilled 16K tokens at
  7123 tok/s with defaults. All 2,400 positions matched the 2.10.1 run (KL between them 0, top-1 agreement 100 %).
- Converted to Radiance's own encodings instead (2.10.1 base image): re-quantising this GGUF decodes at 144.5 tok/s
  at 2.4 times the KL, and IQ4R-V4 converted from the BF16 release decodes at 157.6 tok/s at 1.8 times the KL.

### Bonsai-1.7B: one GGUF per block type

Measured 2026-12-15 and 2026-12-16 on the 2.9.0-based branches `gguf-onramp` and `gguf-quants`, against llama.cpp
HIP b9fcf77a4 with flash attention. Top-1 counts the positions, of 40, where Radiance's greedy next token equals
llama.cpp's. "(mix)" is llama.cpp's mixed-type file of that name.

| Type | top-1 | decode tok/s Radiance | llama.cpp |
|---|---|---|---|
| IQ1_S | 39/40 | 241.0 | 215.7 |
| IQ1_M | 40/40 | 199.9 | 230.5 |
| IQ1_M (mix) | 40/40 | 210.3 | 216.5 |
| IQ2_XXS | 40/40 | 286.1 | 200.1 |
| IQ2_XS | 38/40 | 218.1 | 198.0 |
| IQ2_S | 38/40 | 218.0 | 202.1 |
| IQ2_M (mix) | 39/40 | 226.6 | 203.1 |
| IQ3_XXS | 40/40 | 219.7 | 211.9 |
| IQ3_XS (mix) | 40/40 | 217.0 | 200.9 |
| IQ3_S | 40/40 | 220.1 | 205.6 |
| IQ3_M (mix) | 40/40 | 214.0 | 209.2 |
| IQ4_NL | 39/40 | 251.0 | 235.2 |
| IQ4_XS | 40/40 | 250.3 | 229.8 |
| Q1_0 | 40/40 | 260.6 | 239.1 |
| Q2_K | 39/40 | 233.0 | 236.9 |
| Q2_K (mix) | 39/40 | 226.2 | 210.6 |
| Q3_K | 40/40 | 229.0 | 212.7 |
| Q3_K_M (mix) | 39/40 | 219.1 | 223.5 |
| Q4_0 | 40/40 | 253.8 | 241.9 |
| Q4_1 | 39/40 | 244.8 | 234.6 |
| Q4_K | 40/40 | 227.3 | 230.0 |
| Q4_K_M (mix) | 40/40 | 217.6 | 222.1 |
| Q5_0 | 39/40 | 228.3 | 223.3 |
| Q5_1 | 39/40 | 229.7 | 217.8 |
| Q5_K | 40/40 | 198.8 | 219.9 |
| Q6_K | 40/40 | 201.9 | 211.7 |
| Q8_0 | 40/40 | 189.8 | 184.2 |

Radiance decodes faster than llama.cpp HIP on 19 of the 27 files. It is slower on IQ1_M, Q2_K, Q4_K, Q5_K, Q6_K and
the IQ1_M, Q3_K_M and Q4_K_M mixes. A 1.7B model's decode is partly launch overhead, so these figures say more about
correctness than about speed. Later K-quant decode changes on this branch have not been measured on these files.

### Larger models

- **Qwen3.8-Flash-Next UD-Q4_K_XL**, larger than the card, routed experts partly in host memory
  (`expert_tiered`). Measured 2026-12-14 and 2026-12-15 on the 2.9.0-based branch `gguf-flashnext`, against
  llama.cpp HIP.
  - Decode: Radiance about 35 tok/s, 44.1 with MTP 2. llama.cpp's best of the three expert placements tried:
    21.3 tok/s, 28.8 with MTP 2.
  - Prefill, three prompts of about 4.5K tokens:
    - Radiance without `--prefill-stage-min`: 279 / 305 tok/s.
    - Radiance with this branch's `--prefill-stage-min auto` and a wider prefill span (`max-num-batched-tokens:
      8192`, `prefill-span: 4`): 546 / 530 tok/s.
    - llama.cpp: 367 / 374 tok/s.
- **Ternary-Bonsai-2.5-27B** (Q2_0 weights in Prism's Walsh-Hadamard basis, with an MTP head), served from the stock
  GGUF. Measured 2026-12-14 on the 2.9.0-based branches `gguf-bonsai-m1q3b` and, for MTP, `gguf-bonsai27-mtp`, against
  llama.cpp HIP on the same file.
  - Agreement: top-1 199/200, KL 0.00017 [0.00013, 0.00023].
  - Prefill: Radiance 1450-1452 tok/s, llama.cpp 1005-1012.
  - Decode: Radiance 29.6 tok/s, llama.cpp 44.3-44.4. With MTP 2: Radiance 45.4, llama.cpp 74.8.
  - Draft acceptance at 2 tokens: Radiance 0.698, llama.cpp 0.690.

## Upstream contributions

Changes from this work that upstream Radiance accepted, by the release they shipped in: one line per pull request,
with what it measured where that applies.

**2.12.0**

- [#1551](https://codeberg.org/StillDeadcode/radiance/pulls/1551) CPU tail: plain AVX2 level and NUMA-aware worker
  placement (8-bit Qwen4 25 -> 107 tok/s on an AVX2 Xeon + R9700).
- [#1542](https://codeberg.org/StillDeadcode/radiance/pulls/1542) libquant: AVX2 form of the trellis (TCQ) search
  step, 12x faster on hosts without AVX-512.
- The GGUF converter series from issue [#1420](https://codeberg.org/StillDeadcode/radiance/issues/1420):
  - [#1547](https://codeberg.org/StillDeadcode/radiance/pulls/1547) text: read tokenizer.ggml.pre = qwen4 from a
    GGUF.
  - [#1553](https://codeberg.org/StillDeadcode/radiance/pulls/1553) format: read current llama.cpp Qwen4-35B-A3B
    GGUFs (fused projections, MTP block, K-quant ssm_out, n-gram divisor).
  - [#1555](https://codeberg.org/StillDeadcode/radiance/pulls/1555) format: a GGUF's general.sampling.* becomes the
    container's sampling defaults.
  - [#1556](https://codeberg.org/StillDeadcode/radiance/pulls/1556) docs: measure a conversion with kld-record and
    kld-ref.
  - [#1557](https://codeberg.org/StillDeadcode/radiance/pulls/1557) rad-convert: name the GGUF metadata keys nothing
    read.
  - [#1558](https://codeberg.org/StillDeadcode/radiance/pulls/1558) rad-convert: count a recipe's cast rules apart
    from its quantisers.
  - [#1559](https://codeberg.org/StillDeadcode/radiance/pulls/1559) text: merge a SentencePiece GGUF's pieces by
    their scores.
  - [#1560](https://codeberg.org/StillDeadcode/radiance/pulls/1560) libquant: dequantise q2_K, q3_K, iq2_xs, iq2_s,
    iq3_s, iq4_xs and iq1_m.

**2.11.0**

- [#1355](https://codeberg.org/StillDeadcode/radiance/pulls/1355) format: read every part of a GGUF split given its
  first.
- [#1391](https://codeberg.org/StillDeadcode/radiance/pulls/1391) arch: serve Llama 3's rotary scaling (rope_type
  llama3) in llama_fp8.
- [#1400](https://codeberg.org/StillDeadcode/radiance/pulls/1400) arch/llama_fp8: serve model_type mistral.
- [#1403](https://codeberg.org/StillDeadcode/radiance/pulls/1403) rad-convert: write a tied head and its embedding
  table once.
- [#1351](https://codeberg.org/StillDeadcode/radiance/pulls/1351) place: enter a staged layer at its first issued
  op, not only its declared first. This fixed 2.10.1's nondeterministic output and the token loops of issue
  [#1342](https://codeberg.org/StillDeadcode/radiance/issues/1342).
- [#1352](https://codeberg.org/StillDeadcode/radiance/pulls/1352) runtime: prefetch experts whose weights are in two
  ops' tables (Qwen4-35B-A3B IQ8R decode +7.6 %).
- [#1362](https://codeberg.org/StillDeadcode/radiance/pulls/1362) libr4d: hc_write_read reads with hc_read's form
  rule. This fixed issue [#1344](https://codeberg.org/StillDeadcode/radiance/issues/1344): about 5 % of decode
  with MTP 2 on gfx1201.
- [#1319](https://codeberg.org/StillDeadcode/radiance/pulls/1319) sched: cut a chain draft to the rows a
  gated-delta-net anchor state keeps. This fixed the corrupted Qwen4 output at `draft-suffix-max` 16 or more.
- [#1388](https://codeberg.org/StillDeadcode/radiance/pulls/1388) qwen4exp_fp8: normalise the MTP entry's wide
  hidden row flat, not per stream (Qwen4-35B-A3B: +3.2 % tokens per step). 2.12.0 returns to the grouped norm: per
  issue [#1469](https://codeberg.org/StillDeadcode/radiance/issues/1469), the flat norm lowers MTP acceptance on
  Qwen3.8-Flash-Next.
- [#1338](https://codeberg.org/StillDeadcode/radiance/pulls/1338), gostar's fix for 2.10.1's fused routed gate_up:
  co-credited for a test case and card results.
- Issue [#1345](https://codeberg.org/StillDeadcode/radiance/issues/1345) (the shipped recipe did not reproduce the
  Qwen4-35B-A3B IQ4R-V4 container) was fixed.

**2.10.0**

- [#1290](https://codeberg.org/StillDeadcode/radiance/pulls/1290) tests: skip the image and video cases that need a
  media codec.
- [#1291](https://codeberg.org/StillDeadcode/radiance/pulls/1291) gen_config: name the generation_config.json fields
  the sampler does not read.
- [#1296](https://codeberg.org/StillDeadcode/radiance/pulls/1296) libr4d: attn_dense covers a segment longer than
  max_seqlen (from issue [#1124](https://codeberg.org/StillDeadcode/radiance/issues/1124)).

**Open**

- [#1552](https://codeberg.org/StillDeadcode/radiance/pulls/1552) WIP: CPU tail formats MXFP4 and IQR-V4 trellis
  (NemoChonk +63-92 % decode on one R9700).
- [#1561](https://codeberg.org/StillDeadcode/radiance/pulls/1561) engine: choose the prefill chunk from host-tiered
  expert traffic, with optional resume checkpoints inside it (NemoChonk-Nano-95B, one R9700: 32K prefill 1100 ->
  3700 tok/s).
- [#1493](https://codeberg.org/StillDeadcode/radiance/pulls/1493) Pin the n-gram table's host copy alongside its read
  (Qwen3.8-Flash-Next's 47.68 GiB table on one R9700: cold copy 96-102 s -> 41-42 s).
- [#1609](https://codeberg.org/StillDeadcode/radiance/pulls/1609) WIP: arch/nemotronh: Nemotron-Labs-Cascade-3-30B-A3B
  (plain Nemotron-H MoE).
- [#1624](https://codeberg.org/StillDeadcode/radiance/pulls/1624) server: bind the listener with SO_REUSEADDR, not
  httplib's SO_REUSEPORT.

Earlier pull requests that served GGUF blocks in mainline were closed without merging: #1099, #1137-#1140,
#1214-#1217, #1229-#1232, #1241 and #1267-#1271. The maintainer prefers Radiance's own encodings (IQR-V4, KTQ) for
serving and is not adding more GGUF serving paths for now. Their work is on this branch, and parts of it reached
2.12.0 through the converter series above.

## Convert and serve a GGUF

    rad-convert Qwen4-35B-A3B-Q5_K_M-00001-of-00002.gguf -o qwen4-q5km.rad

- Or run `tools/rad-serve MODEL.gguf`: it converts, writes the yaml with R9700 presets, and serves, in one
  command.
- A split GGUF is read from its first file; the other parts are found next to it.
- No recipe: tensors keep their GGUF block type. The plan printed before writing says, per tensor, whether it is
  kept exact, cast (for example a block type a kernel does not read, to bf16) or re-quantised. The converter refuses
  by tensor name anything it cannot serve. A recipe is only needed to override.
- Serve the `.rad` as any Radiance model (see Quick Start below).
- The full guide (plan lines, refusals, serving, large MoE models, known limits): [docs/GGUF.md](docs/GGUF.md).

There is no prebuilt image of this fork yet: build it from source as in [Build from Source](#build-from-source)
below, on this branch. `stilldeadcode/radiance` images are upstream and do not include this fork's GGUF serving.

## Block types

Served on the card from the GGUF's own blocks, with no recipe:

| Family | Types |
|---|---|
| legacy | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 |
| k-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |
| i-quants | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
| ternary/binary | Q1_0, Q2_0 (Prism's Bonsai files) |

- llama.cpp's mixed files (Q2_K, Q3_K_M, Q4_K_M, IQ2_M, ...) are served tensor by tensor. A fused weight whose parts
  mix types is served part by part.
- TQ1_0 and TQ2_0 are written as Q2_0 exactly (tested on the host only).
- MXFP4 and NVFP4 have no kernel here. They are dequantised and cast to the dtype the op declares (bf16 unless it
  asks for f16 or f32), and the plan says so.
- The per-type card tests (`r4d_ggml_wm_device_test`) and the Bonsai table ran on the 2.9.0-based branches. Neither
  has been re-run since.

Architectures served from a GGUF on an R9700:

- Qwen3 (Bonsai-1.7B);
- Qwen3.5 (Ternary-Bonsai-2.5-27B);
- Qwen4-35B-A3B and its fine-tunes;
- Qwen3.8-Flash-Next.

The GLM-5.3-Flash GGUF converts (checked on the host); it has not been served here. The Llama, Nemotron-H and
DeepSeek V4.1 plugins read GGUF too, but are not tested here.

## Branches

- `gguf-2.12.1` (this branch): the GGUF work on Radiance 2.12.1.
- `gguf-2.12.0`, `gguf-2.11.0`, `gguf-2.10.1`, `gguf-onramp` (2.9.0): the same work on earlier releases. They are kept as they were
  measured and are no longer updated.
- `cputail-2.11.0`: the CPU-tail work, released as `cputail-2.11.0-r0.1.0`. Its base is in 2.12.0 (#1551); the
  formats are open as #1552.
- `up*-*`, `pr-*`, `pr1420-*`: one change each, cut from an upstream release and offered upstream.

---

*Upstream Radiance README:*

# radiance

An inference server for AMD GPUs written in C++20 and HIP. It serves language and vision-language models, embeddings, rerankers, speech recognition, text-to-speech, music, image, video and 3D generation behind one process and one port.

Its HTTP and WebSocket API speaks OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/realtime`), Anthropic (`/v1/messages`), vLLM (`/v1/rerank`, `/v1/classify`, `/metrics`, `/tokenize`) and llama-server (`/completion`, `/infill`, `/props`). Architectures, kernel libraries and quantisers are `.so` plugins using a stable C ABI ([`docs/PLUGIN.md`](docs/PLUGIN.md)).

**Hardware support:**
- **AMD RDNA4** (`gfx1200`, `gfx1201`, `gfx12-generic`): `libr4d` and `plugin/glm` (EXL3-V3 plugins are maintained out of tree).
- **AMD RDNA3** (`gfx110x`, `gfx11-generic`): `libr3d`.
- **AMD RDNA2** (`gfx1030`..`gfx1036`, `gfx10-3-generic`): `libr2d` (wave32 VALU; the family has no matrix cores).
- **AMD RDNA3.5** (Strix Point `gfx1150`, Strix Halo `gfx1151`, `gfx1152`): `libhalo` (WMMA), with `libr3d` behind it.
- **AMD Vega 20** (`gfx906`, Instinct MI50/MI60, Radeon VII): `libv20`, built with `-DRAD_GPU_TARGETS=gfx906`.
- **AMD CDNA1** (`gfx908`, Instinct MI100): `libcdna`, built with `-DRAD_GPU_TARGETS=gfx908`.
- **Shared GPU fallback**: `libgeneric` supplies hardware-neutral HIP kernels behind every GPU kernel library.
- **CPU (x86-64)**: `libavx` (AVX-512 / AVX2+FMA / AVX / scalar) serves every model without a GPU.

Support development on [Patreon](https://patreon.com/StillDeadCode). Release notes and changelogs are published at [radiance.stilldeadco.de/changelog](https://radiance.stilldeadco.de/changelog/).

---

## Quick Start (Docker)

The host needs Docker and an `amdgpu` kernel driver supporting ROCm 10.1 (no host ROCm install required). Enable **Above 4G Decoding** and **Resizable BAR** in firmware for full performance.

The [`stilldeadcode/radiance`](https://hub.docker.com/r/stilldeadcode/radiance) image bundles kernels for `gfx1201`, `gfx12-generic`, `gfx11-generic`, `gfx1150` and `gfx1151`:

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy/compose ~/radiance-compose && cd ~/radiance-compose
cp .env.example .env                 # set RADIANCE_MODELS, RADIANCE_API_KEY, device GIDs
docker compose -f tp2.yaml up -d     # tp1.yaml for 1 card, tp2.yaml for 2, tp4.yaml for 4
```

Each compose file serves multiple models behind one port, loading and swapping them on demand ([`docs/MULTIMODEL.md`](docs/MULTIMODEL.md)). Edit the matching `tp*.radiance.yaml` to keep only the models you have. See [`docs/DOCKER.md`](docs/DOCKER.md) for standalone `docker run` and custom `docker/build.sh` targets.

Send a request or open the web dashboard at `http://localhost:8000/`:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-2b-iq8r","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Build from Source

Requires Linux, git, CMake 3.21+, Ninja, and C++20 (tested with the `clang` shipped in ROCm 10.1; ROCm 7.2 is also supported; set `ROCM_PATH` if not `/opt/rocm`).

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
./build.sh                                                 # build for attached GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific targets
```

To install, set `-DCMAKE_INSTALL_PREFIX=/opt/radiance` at initial configure time and run `cmake --install build`. (The compiled-in plugin search path comes from that prefix; from a build tree, set `RADIANCE_HOME=$PWD/build/radiance_home`.)

Create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000
models:
  minicpm5-2b-iq8r:
    model: StillDeadcode/minicpm5-2b-iq8r   # local .rad, HF checkpoint dir, or HF repo id
```

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml
```

> Migrating from pre-2.0 CLI flags? Run `rad-yaml --model x.rad --tp 2 > radiance.yaml` to convert them.

---

## Supported Models

Radiance serves self-contained `.rad` containers (weights, tokenizer, chat template, and optional drafter/vision tower) as well as unquantised Hugging Face checkpoints directly. Ready-to-run containers and recipes are listed below; full architecture details live in [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md).

### Text & Multimodal LLMs

| Family | Notable Models & Modalities | Pre-built Containers / Conversion |
|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 / 4** | Qwen4-35B-A3B MoE (vision, DFlash2/MTP), Qwen3.8-27B (vision, DFlash2), Maincode Matilda Quokka 1 40B, Qwen3.6-35B-A3B MoE (MTP), Qwen3.8-Flash-Next MoE (vision, MTP), Qwen3-VL 32B | [Qwen4-35B-A3B IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) · [Qwen4-35B-A3B IQ6R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-df2) · [Qwen4-35B-A3B IQ5R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2) · [Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) · [Flash-Next IQ5R BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-iq5r-v4-u5-w5-bf16ple) · [Flash-Next U4/W6NL BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-u4-w6-bf16ple) · [Flash-Next Q5 W5DN64 BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-radiance-q5-w5dn64-bf16ple) · [27B IQ8R](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash) · [27B IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) · [Hemmingway-1.5 (27B fine-tune) IQ4R-S + MTP](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) · [35B-A3B IQ8R](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) |
| **Gemma 3 & 4** | Gemma 4 12B / 26B-A4B MoE / 31B (vision, audio on E2B/E4B, DFlash2/MTP), TranslateGemma 27B | [31B EXL3-V3](https://huggingface.co/keptn/gemma4-31b-exl3) · [12B EXL3-V3](https://huggingface.co/keptn/gemma4-12b-exl3) · [TranslateGemma 27B](https://huggingface.co/StillDeadcode/translategemma-27b-i8) · [MedGemma 2 26B-A4B i8 TP2](https://huggingface.co/FrancyPantz/medgemma-2-26b-a4b-it-radiance-i8) |
| **GLM-5.3 / DeepSeek-V4.1 / ERNIE-5.5** | GLM-5.3-Flash (vision, MTP), DeepSeek-V4.1-Flash (vision, DSpark), ERNIE-5.5-Flash-Preview (DSpark) | [GLM-5.3 IQR-V4](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) · [GLM-5.3 IQR-V4 + MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) · [DeepSeek-V4.1-1017](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad) · [DeepSeek-V4.1-1214 IQ2_XXS + Vision + DSpark](https://huggingface.co/AustinM731/deepseek-v4.1-flash-1214-iq2xxs-vision-dspark) · [DeepSeek-V4.1-1214 uncensored (IQ2_XXS/IQ3_XXS + Vision + DSpark)](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance) · [ERNIE-5.5 native + DSpark](https://huggingface.co/gostar77/ERNIE-5.5-Flash-Preview-radiance) · [ERNIE-5.5 IQ8R + DSpark](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance) · `rad-convert` |
| **OpenAI GPT-OSS** | GPT-OSS 120B MoE (128E top-4), GPT-OSS 20B MoE (32E top-4), Harmony reasoning & tool calls | [120B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) · [20B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-20b-iq4r-v4) · `tools/gptoss_prep.py` + `rad-convert` |
| **Nemotron / Ling / Inkling / Flint** | Nemotron-3.5-Bolt 74B-A9B & E4B, Ling-3.0-tiny, Inkling 2 Mini (vision, DFlash2), Recursive Flint (DFlash2) | [Inkling 2 Mini IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) · [Bolt-E4B EXL3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) · [Flint IQ8R](https://huggingface.co/StillDeadcode/flint-iq8r) · [Ling-3.0-tiny](https://huggingface.co/StillDeadcode/ling-3.0-tiny-iq8r) |
| **MiniCPM / Spark / Muse / LFM / Hy / Raon** | MiniCPM5-2B (DSpark), Spark X2.6 4B (DSpark), Meta Muse Glimmer 30B (vision/video, DFlash2), LFM2/LFM3, Hy-Memory-30B-A3B, Hy4-Flash (vision, DFlash2/MTP), KRAFTON Raon-1 mini 30B-A4B (DFlash2) | [MiniCPM5-2B IQ8R](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) · [Muse Glimmer IQ8R](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) · [Muse Glimmer IQ4R-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-v4-radiance) · [Muse Glimmer IQ4R-S-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-s-v4-radiance) · [Spark X2.6](https://huggingface.co/gostar77/spark-x2.6-4b-radiance) · [Hy-Memory](https://huggingface.co/gostar77/hy-memory-30b-a3b-radiance) · `rad-convert` |
| **OCR & Decision** | Unlimited-OCR, Cloudflare Clef (27B / Flash), Convai Laya, akivet Mica, Liquid AI D1, Qwen3.5 readout models (GLiDE, Meteor, Adjudex, pplx-decider), hindsight-ai hs-decide-1-flash | [Unlimited-OCR](https://huggingface.co/Aijuus/unlimited-ocr-bf16) · Clef (w8a8) · Laya (bf16) · Mica (w8a8) · D1 (w8a8) · hs-decide-1-flash (bf16, `--set decision.type=hsdecide`) · `rad-convert` |

### Image, Video, Audio & 3D Generation

| Modality | Models | Pre-built Containers / Conversion |
|---|---|---|
| **Image** (`/v1/images/*`) | Qwen-Image 2.1 / Turbo, Qwen-Image-Edit-2511, MOSS-Image, Krea 2 Raw / Turbo, FLUX.3 [klein], FLUX.2 [klein], MiniMax-H3-Image, SDXL & finetunes, Anima, Z-Image / Turbo | [Qwen-Image 2.1](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) · [Turbo](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-turbo-iq8r) · [Krea 2 Turbo](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) · [FLUX.3](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) · `data/recipes/minimax-h3-image-i8.recipe` |
| **Image Upscalers** (`/v1/images/edits`) | ESRGAN, RealPLKSR, DAT, Kandinsky ImageSR 2.0 & Flash, SeedVR2 3B (clips too, through `/v1/videos`) | `rad-convert` (`data/recipes/*{esrgan,realplksr,dat,kandinsky-imagesr,seedvr2}*.recipe`) |
| **Subject Masks** (`/v1/images/mask`) | U^2-Net (u2netp, u2net), IS-Net | `rad-convert` (`data/recipes/u2net-bf16.recipe`) |
| **Video** (`/v1/videos`) | MiniMax-H3 / FastH3 (stereo audio), LTX-2.5 (stereo audio), Wan 2.2 TI2V-5B, FlashVSR+ (upscaling) | [MiniMax-H3](https://huggingface.co/StillDeadcode/minimax-h3-i8) · [FastH3](https://huggingface.co/StillDeadcode/fasth3-8-step-v2-i8) · [LTX-2.5 Distilled](https://huggingface.co/StillDeadcode/radiance-ltx-2.5-distilled-iq8r) |
| **Speech & Music** (`/v1/audio/speech`) | Breeze-TTS-2 (streaming + WS), Fish Audio drama-3, Ming-3.0-TTS 0.5B (streaming, voice design, zero-shot cloning), MiniMax-Music3 (44.1 kHz stereo) | [Breeze-TTS-2](https://huggingface.co/StillDeadcode/radiance-breeze-tts2-bf16) · [Music3](https://huggingface.co/StillDeadcode/minimax-music3-bf16) · [Ming-3.0-TTS 0.5B](https://huggingface.co/gostar77/ming-3.0-tts-0.5b-bf16-radiance) · `data/recipes/drama3-i8.recipe` · `data/recipes/ming3-tts-bf16.recipe` |
| **3D Shape** (`/generate`) | Hunyuan3D-2 | `rad-convert` |

### Embeddings, Rerankers & Speech Recognition

| Task | Models | Source |
|---|---|---|
| **Embeddings** (`/v1/embeddings`) | EmbeddingGemma 2 (text/image/video/audio), Qwen3-Embedding (0.6B/4B/8B), Nemotron-3.5-Embed (1B/8B), nomic-embed-text-v2-moe, ModernBERT | Serve HF checkpoints directly or `rad-convert` |
| **Rerankers** (`/v1/rerank`) | Qwen3-Reranker (0.6B/4B/8B), Nemotron-3.5-Rerank 8B, ModernBERT cross-encoders | Serve HF checkpoints directly; a ModernBERT classifier is declared one with `rad-convert --set retrieval.type=rerank` |
| **ASR** (`/v1/audio/transcriptions`, `/v1/realtime`) | Qwen3-ASR 1.7B (30 languages, live WebSocket), Cohere Transcribe 2 (14 languages, word timestamps)| [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) · [Cohere Transcribe 2 BF16](https://huggingface.co/KharanHF/cohere-transcribe-2.0-radiance) |
| **Forced alignment** (`/v1/audio/align`, `timestamp_granularities` on speech) | Qwen3-ForcedAligner 0.6B (word times, 11 languages) | [Qwen/Qwen3-ForcedAligner-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf) |

> **Format note:** Legacy block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers from 1.x are refused at startup; use BF16, IQ8R, IQR-V4, EXL3-V3 or GGUF containers instead.

---

## Convert a Checkpoint

`rad-convert` packs a Hugging Face or GGUF checkpoint into a `.rad` container using recipes from `data/recipes/` (use `scripts/hfget.sh <org/repo> <dir>` to download):

```sh
# Pack as-is (BF16)
build/bin/rad-convert /srv/models/hf/XHToken-Spark-X2.6-4B -o spark-x2.6-4b-bf16.rad --max-ctx 4096

# Quantise with a recipe and bundle a drafter
build/bin/rad-convert /srv/models/hf/google/gemma-4-31B-it -o gemma4-31b-q8-df.rad \
  --recipe data/recipes/gemma4-31b-dense-bf16-q8-df.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  --draft-model /srv/models/hf/z-lab/gemma-4-31B-it-DFlash

# Inside Docker (recipes live in /opt/radiance/share/radiance/recipes/)
docker run --rm -v /srv/models:/models --entrypoint rad-convert stilldeadcode/radiance ...
```

See [`docs/TOOLS.md`](docs/TOOLS.md) for all `rad-convert`, `rad-sidecar`, `rad-info`, `rad-kbench` and `rad-tune` options.

---

## Test

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests (~5 min)
ctest --preset gpu    # GPU tests (require exclusive access to cards)
ctest --preset full   # host + gpu + out-of-tree plugin rebuild (oot)
```

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, memory/TP/context/speculation tuning, HTTP & WS API reference, operations |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Multi-model fleet serving, parking/eviction, pools, hot reload |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker image, compose files, `docker run` flags, custom builds |
| [`docs/PREPARING_YOUR_RIG.md`](docs/PREPARING_YOUR_RIG.md) | Bare-metal setup guide for a multi-GPU AMD Linux host |
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-sidecar`, `rad-yaml`, etc.) and recipe syntax |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and per-family notes |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | Writing kernel, architecture and quantiser `.so` plugins (ABI 51) |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | Contributor guide, layout and build conventions |
| [`docs/OPS.md`](docs/OPS.md) | Machine-checked op schema contract between arch plugins and kernel libraries |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Kernel libraries and running `rad-kbench` verification/benchmarks |
| [`docs/DIAGNOSE.md`](docs/DIAGNOSE.md) | Built-in `diagnose` self-measurement and `--autodiagnose` verification modes |
| [`docs/DISAGG.md`](docs/DISAGG.md), [`docs/CPU-TAIL.md`](docs/CPU-TAIL.md) | Disaggregated prefill/decode pools and CPU-tail expert execution |
| [`docs/QWEN4-35B.md`](docs/QWEN4-35B.md) | Qwen4-35B-A3B conversion, calibration, DFlash2 and serving guide |
| [`docs/IQR.md`](docs/IQR.md), [`docs/MOE-W4.md`](docs/MOE-W4.md) | Low-bit quantisation formats (IQR-V1..V4, W4/W5/W6 MoE experts) |
| [`docs/KV-STREAMING.md`](docs/KV-STREAMING.md), [`docs/QSA.md`](docs/QSA.md), [`docs/YARN.md`](docs/YARN.md) | Long-context subsystems (host-streamed KV, QSA, YaRN) |
| [`docs/TP3.md`](docs/TP3.md), [`docs/LORA-ROTATED.md`](docs/LORA-ROTATED.md) | Arbitrary-world-size tensor parallelism (TP3/TP4) and rotated-trunk LoRA |
| [`spec.md`](spec.md) | Engine architecture specification |

---

## License

[Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights retain their respective upstream licenses. The Docker image includes third-party libraries under their own licenses (listed in `/usr/share/doc/THIRD-PARTY` inside the image).
