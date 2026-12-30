# Radiance at home: what this work is about, and why

This is my copy of [Radiance](https://codeberg.org/StillDeadcode/radiance), an open-source server that runs AI models on AMD graphics cards. The code on this branch is Radiance 2.14.0, unchanged, because most of what I wrote for it is now part of Radiance itself. This page tells how that came about. [What to use for what](#what-to-use-for-what) is further down, and [every pull request](docs/CONTRIBUTIONS.md) has a page of its own.

## Why

I want an AI coding assistant that is good enough for real work and runs at home, on my own hardware, without a cloud. For that I have two AMD Radeon AI PRO R9700 cards in a workstation with processors from 2016.

Of the engines I tried, I chose Radiance. It is open source, it has code written for exactly these cards, and it was already fast.

There is a second reason. For many years I maintained BusyBox and Buildroot. Other people do that now, and I still get to use them. I would like the same here. The better Radiance becomes, the more people will use it and improve it, and all of us get a better engine, including those who want to run models at home but have no time to work on one.

## How it went

I did this work by directing AI coding agents. I chose what to work on, and what they wrote was tested on my own machine, and timed where it was about speed, before it was sent.

**It began with a file format.** New open models appear as GGUF, the file format of llama.cpp, often on the day they are released, in many sizes and fine-tuned variants. Radiance has a format of its own, laid out for the card. I wanted Radiance to read a GGUF for two reasons: to try a model the day it comes out, and to run the very same file in two engines. If the weights and the card are the same, any difference in speed or in the answer belongs to the engine.

**The first answer was no.** From 10 to 14 December I sent 19 pull requests that taught Radiance to serve GGUF files as they are. All 19 were declined. The maintainer prefers Radiance's own formats, and on these cards they are indeed faster.

**So I asked what would help.** I wrote down nine smaller things ([#1420](https://codeberg.org/StillDeadcode/radiance/issues/1420)). All of them were about *converting* a GGUF into Radiance's own format, not about serving it. Two days later the answer was that small, well-tested pull requests for the converter are welcome.

**The reworked version went in.** All nine are in Radiance today, and more followed. Its converter now reads GGUF files of Llama 3, Mistral 7B, Gemma 3, Qwen 3.5 to 3.8, Qwen4 and Muse Glimmer. Of the 19 ideas that were declined, 14 came back whole or in part, as converter work or along with a new model. The result is better than what I first offered: you start from the file you can get, and end with the format that runs fastest.

**The rest became a plugin.** Some people still want a GGUF served exactly as it is, and so do I when I compare engines. Radiance supports plugins for exactly such cases, so this part now lives in [radiance-gguf-pack](https://codeberg.org/ErikBAndersen/radiance-gguf-pack), which works with the unmodified release. The fork needed no engine code of its own any more.

**Then it became mostly about speed.** I ran the Cascade-3 model in both engines, each with its own file, and compared them step by step. Radiance read prompts nearly twice as fast, but it wrote a little slower: 121 tokens a second against llama.cpp's 127 (HIP). The comparison showed why. Radiance's output layer read twice as much data as it had to, and some numbers were converted twice. With both fixed it writes 137 ([#1609](https://codeberg.org/StillDeadcode/radiance/pulls/1609)). I have worked that way since: measure each step, find where the card waits or does something twice, and fix that.

## Some of the work, in plain words

**A model too big for the card.** NemoChonk-Nano has 95 billion parameters. On one 32 GB card, most of it has to stay in the computer's main memory, and fetching the parts for every word is slow. Radiance could already let the processor compute some of them where they lie, on newer processors and in one number format. I brought that to older processors (Qwen4 35B: 25 to 107 tokens a second, [#1551](https://codeberg.org/StillDeadcode/radiance/pulls/1551)) and to the format NemoChonk comes in (67 to 98 tokens a second, [#1552](https://codeberg.org/StillDeadcode/radiance/pulls/1552)). The gain is largest on an older machine like mine. Another user with a newer one measured 6 to 9 %.

**Small jobs that kept the card waiting.** After each small job a graphics card pauses briefly before the next. Muse Glimmer's 4-bit layers used two jobs where one is enough. Joining them made it write 8 % faster for one user and 15 % for four, with every word the same ([#1760](https://codeberg.org/StillDeadcode/radiance/pulls/1760)).

**The right tool for the size.** With two users at once, the same model fell between two of the card's programs: too much work for the small one, too little for the big one. A version for that size cut each step from 65 to 52 milliseconds ([#1801](https://codeberg.org/StillDeadcode/radiance/pulls/1801)).

**An assistant that stopped after 400 tool calls.** For every tool result, Muse Glimmer's chat template searched the whole conversation again. Long sessions became slow, and then every request was refused. Preparing a request with 350 tool calls now takes 0.4 seconds instead of 8.4, and one with 3,200 still works ([#1804](https://codeberg.org/StillDeadcode/radiance/pulls/1804)).

**Answers that went wrong at random.** With some models the card could start computing before the last weights had arrived. The program did wait for them, but at a step that was planned and then never run. Answers changed from one run to the next, or repeated without end. Now it waits at the first step that really runs ([#1351](https://codeberg.org/StillDeadcode/radiance/pulls/1351)).

**A 27-billion-parameter model in 7.4 GiB.** Ternary Bonsai 2.5 stores each weight as -1, 0 or +1 times a scale. Radiance now serves those weights exactly as the GGUF holds them, at 52 tokens a second, against 44 for llama.cpp (HIP) with the same file ([#1747](https://codeberg.org/StillDeadcode/radiance/pulls/1747)).

**Problems that say so.** Twelve of the accepted changes make a silent problem visible: a full disk during a conversion, a damaged weight, a setting that has no effect, a card that was reset.

## Where it stands

| pull requests to Radiance, 10 to 29 December 2026 | |
|---|---|
| accepted, and in releases 2.11 to 2.14 | 61 |
| open, waiting for review | 28 |
| declined (19 of them the first GGUF series) | 22 |
| replaced by a newer copy of my own | 3 |

Most of the open ones are about speed. The largest makes Muse Glimmer write 62 to 76 % faster when four or eight requests come in together ([#1871](https://codeberg.org/StillDeadcode/radiance/pulls/1871)). [The full list](docs/CONTRIBUTIONS.md) has every one, with what became of the declined ones.

Radiance is StillDeadcode's project, and many people work on it. The engine, its formats and most of its kernels are theirs. llama.cpp made the comparison possible, and other users tested some of these changes on machines I do not have.

*All speeds were measured on one R9700 in a PCIe 3.0 slot of a machine with two Xeon E5-2698 v4. Each is one change's own before and after, on the release it was written for, so they cannot be added up.*

## What to use for what

| you want to | use |
|---|---|
| run a model as fast as the card allows | stock Radiance and a native container made from the BF16 release ([docs/IQR.md](docs/IQR.md)) |
| turn a GGUF into a native container: llama, Gemma 3, Qwen3.5 to 3.8, Qwen4-35B-A3B, Muse Glimmer | stock `rad-convert` with a recipe ([docs/TOOLS.md](docs/TOOLS.md)) |
| serve a GGUF's own blocks, not re-quantised: llama (Llama 3.x, Mistral), Qwen3 dense, Qwen4-35B-A3B | the stock image plus [radiance-gguf-pack](https://codeberg.org/ErikBAndersen/radiance-gguf-pack), mounted as a plugin directory |
| the same for Prism's Ternary Bonsai 2 and 2.5 | stock Radiance 2.14.0, one card |
| the same for other Qwen3.5 files | the old full fork, branch [`gguf-2.12.1`](https://codeberg.org/ErikBAndersen/radiance/src/branch/gguf-2.12.1) |

The plugin pack's release for Radiance 2.14.0 is [2.14.0-r0.1.0](https://codeberg.org/ErikBAndersen/radiance-gguf-pack/releases/tag/2.14.0-r0.1.0). Measured on 29 December 2026 on the official image, one request at a time, against the faster of llama.cpp's HIP and Vulkan backends with the same file: Qwen4-35B-A3B UD-Q4_K_XL writes 121 tokens a second against 77, Mistral-7B Q4_K_M 115 against 111, Llama-3.2-1B Q4_K_M 444 against 350. A 16K prompt is read 1.45 to 2.3 times as fast. One case is slower: after a 16K prompt Llama-3.2-1B writes 82 against 261, because Radiance has no writing kernel for attention heads 64 wide.

One limit today: Radiance 2.14.0 refuses GGUF files written by llama.cpp's tools since 15 December 2026. The fix is offered upstream ([#1854](https://codeberg.org/StillDeadcode/radiance/pulls/1854)).

[docs/GGUF.md](docs/GGUF.md) has the details of the GGUF part: what upstream took, what only the old fork does, and the branches.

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
cp -r radiance/deploy ~/radiance-deploy && cd ~/radiance-deploy/compose
cp .env.example .env && chmod 600 .env
```

In `.env`, set `RADIANCE_API_KEY` to a random string of your own (`openssl rand -hex 32`), `RADIANCE_MODELS` to the absolute path of your models directory, and `RADIANCE_UID`, `RADIANCE_GID`, `RENDER_GID` and `VIDEO_GID` as the comment there shows; Compose refuses to start without a key or the two device groups. Put a first model in that directory (here `~/models/rad`) and start the server:

```sh
mkdir -p ~/models/rad
curl -L -C - -o ~/models/rad/minicpm5-2b-iq8r.rad \
  https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r/resolve/main/minicpm5-2b-iq8r.rad   # 3.3 GB
docker compose -f tp2.yaml up -d     # tp1.yaml for 1 card, tp2.yaml for 2, tp4.yaml for 4
```

Each compose file serves multiple models behind one port, loading and swapping them on demand ([`docs/MULTIMODEL.md`](docs/MULTIMODEL.md)). Edit the matching `tp*.radiance.yaml` to keep only the models you have. See [`docs/DOCKER.md`](docs/DOCKER.md) for standalone `docker run` and custom `docker/build.sh` targets.

Send a request, or open the web dashboard at `http://localhost:8000/`. `model` is an entry's name under `models:` in the `tp*.radiance.yaml`, not the container's file name; `minicpm5-2b` is in every one but `tp4.radiance.yaml`:

```sh
KEY=$(grep ^RADIANCE_API_KEY= .env | cut -d= -f2-)
curl -s localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-2b","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Build from Source

Requires Linux, git, CMake 3.21+ (3.25+ for the `ctest --preset` commands [below](#test)), Ninja, and C++20 (tested with the `clang` shipped in ROCm 10.1; ROCm 7.2 is also supported; set `ROCM_PATH` if not `/opt/rocm`).

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
./build.sh                                                 # build for attached GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific targets
```

> **Kernel speed:** with ROCm 10.1's stock compiler (LLVM 24) a source build compiles its device kernels with VOPD pairing off, so they can run slower than the Docker image's. See the [ROCm 10.1 note](docs/GUIDE.md#from-source) before comparing timings.

To install, set `-DCMAKE_INSTALL_PREFIX=/opt/radiance` at initial configure time and run `cmake --install build`. (The compiled-in plugin search path comes from that prefix; from a build tree, set `RADIANCE_HOME=$PWD/build/radiance_home`.)

Create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000
models:
  minicpm5-2b-iq8r:
    model: StillDeadcode/minicpm5-2b-iq8r   # local .rad, HF checkpoint dir, or HF repo id (fetched with curl and jq)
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
| **OCR & Decision** | Unlimited-OCR, Cloudflare Clef (27B / Flash), [Clef-2](https://huggingface.co/Cloudflare/clef-2) (35B-A3B), Convai Laya, akivet Mica, Liquid AI D1, Qwen3.5 readout models (GLiDE, Meteor, Adjudex, pplx-decider), hindsight-ai hs-decide-1-flash | [Unlimited-OCR](https://huggingface.co/Aijuus/unlimited-ocr-bf16) · Clef (w8a8) · Laya (bf16) · Mica (w8a8) · D1 (w8a8) · hs-decide-1-flash (bf16, `--set decision.type=hsdecide`) · `rad-convert` |

### Image, Video, Audio & 3D Generation

| Modality | Models | Pre-built Containers / Conversion |
|---|---|---|
| **Image** (`/v1/images/*`) | Qwen-Image 2.1 / Turbo, Qwen-Image-Edit-2511, MOSS-Image, Krea 2 Raw / Turbo, FLUX.3 [klein], FLUX.2 [klein], MiniMax-H3-Image, SDXL & finetunes, Anima, Z-Image / Turbo | [Qwen-Image 2.1](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) · [Turbo](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-turbo-iq8r) · [Krea 2 Turbo](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) · [FLUX.3](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) · `data/recipes/minimax-h3-image-i8.recipe` |
| **Image Upscalers** (`/v1/images/edits`) | ESRGAN, RealPLKSR, DAT, Kandinsky ImageSR 2.0 & Flash, SeedVR2 3B & 7B (clips too, through `/v1/videos`) | `rad-convert` (`data/recipes/*{esrgan,realplksr,dat,kandinsky-imagesr,seedvr2}*.recipe`) |
| **Subject Masks** (`/v1/images/mask`) | U^2-Net (u2netp, u2net), IS-Net, BEN2 | `rad-convert` (`data/recipes/u2net-bf16.recipe`, `ben2-bf16.recipe`) |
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
