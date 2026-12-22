# Qwen4-35B-A3B conversion

The BF16 [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb) declares `qwen4_moe`. Its 40-layer graph uses the `qwen4exp` plugin with 256 routed experts, top-8 routing, a hidden width of 2048 and an expert width of 512. The converter reads the BPE vocabulary and chat template from the release’s `tokenizer-compat/` directory.

Qwen’s Python encoder distinguishes literal user text from protocol markers. For example, asking it to quote `<|im_start|>` yields different input IDs from tokenizing the rendered Jinja string. The official compatibility tokenizer and Python encoder produced identical IDs on 143 ordinary raw strings and 64 sampled chat documents in a CPU check. See [Qwen’s tokenizer compatibility notes](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/README-tokenizer.md#compatibility).

From a Radiance build with libr4d and libquant, export the BF16 reference with the native MTP block:

```sh
export RADIANCE_HOME="$PWD/build/radiance_home"
build/bin/rad-convert "$CHECKPOINT" --cpu --max-spec 3 \
    --kernels libr4d:libavx:libref -o qwen4-35b-a3b-bf16.rad
```

The [IQR-V4 recipe](../data/recipes/qwen4-35b-a3b-iqr-v4.recipe) uses four-bit trellis codes for routed gate/up projections and the W4NL codebook for their down projections. The MTP layer is block 40. The HC up projection uses 64-column groups, and the PLE table uses the scalar from Qwen’s [35B FP8 release](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/7e689cc8aa1658cac9c3186dacd502852f312385).

Collect BF16-domain Grams from the same checkpoint. The [calibration script](../scripts/experiments/qwen4_35b_calibrate.py) uses the eager Transformers model, observes both expert projections and replays the checkpoint’s MTP block with the next token supplied by the corpus. It checks the number of captured routed rows in each layer. It accepts a chat Parquet file with a `messages` column, such as [HuggingFaceH4/no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots/tree/e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b). Run it with PyTorch, transformers 5.26.0, safetensors and pyarrow. Choose a fresh result directory.

```sh
python scripts/experiments/qwen4_35b_calibrate.py "$CHECKPOINT" "$CHAT_PARQUET" "$RESULTS" \
    --sequences 32 --length 256 --batch-size 2 --threads 16
```

Add `--device cuda` to calibrate on one ROCm GPU. The script places one decoder layer on the card at a time, keeps the PLE embedding table in host RAM and collects the draft activations on the same card. It computes the held-out reference logits with the original BF16 Transformers model on CPU in either mode. With a small GDN/QSA/PLE/MTP fixture, streaming and full residency on the same R9700 produced 13 byte-identical Gram files and identical expert energies over 128 tokens.

This example uses 8,192 trunk tokens and 8,160 adjacent teacher-forced pairs for MTP. A down projection gets its own Gram when it saw at least 2,048 routed rows. Other experts use their layer’s pooled Gram. Increase the corpus to give more experts their own Gram. The collector also writes the measured pre-down activation energy per expert and one held-out BF16 logit vector. To protect selected expert pairs, put their BF16 cast rules in a separate recipe and pass it ahead of the base recipe. Check the conversion log for missing-Gram or round-to-nearest fallbacks.

```sh
export CALIB="$(realpath "$RESULTS/bf16-grams")"
build/bin/rad-convert "$CHECKPOINT" --cpu --max-spec 3 \
    --kernels libr4d:libavx:libref --kv-cache-dtype i8 \
    --recipe data/recipes/qwen4-35b-a3b-iqr-v4-protected.recipe \
    --recipe data/recipes/qwen4-35b-a3b-iqr-v4.recipe \
    -o qwen4-35b-a3b-iqr-v4.rad
```

The [BF16 protection overlay](../data/recipes/qwen4-35b-a3b-iqr-v4-protected.recipe) used for the local export keeps ten routed experts from five layers in BF16. These five pairs accounted for 32.81–47.38% of the measured pre-down energy in their respective layers. Sixty-six expert down projections reached the 2,048-row threshold for individual Grams across the 40 trunk layers and one MTP layer. The remaining ones used pooled Grams.

The model has eight query heads per KV head and uses four-token QSA pages. The RDNA4 kernel catalogue provides this combination for BF16 and int8 KV caches. With `--max-ctx 4096 --max-tok 128 --max-spec 3 --plan-only`, both cache types resolve offline. The base recipe plans 22,149 logical weights, including 21,353 assigned a quantization rule, and estimates 39.14 GiB before expert protection. For GPU packing, replace `--cpu` with `--gpus 0` for one visible GPU or `--gpus 0,1` for two. This enables the trellis quantizer on those GPUs. Host-only quantizers still run on CPU. The 1,024 × 2,048 gate/up matrix of expert 0 in layer 0 was also checked with the Gram from 8,192 real calibration tokens. The CPU and R9700 produced identical bytes in all five planes. With OpenBLAS enabled at build time, one conversion including Hessian factorization took 7.24 seconds on CPU and 1.58 seconds on the R9700. The eight GQA8 kernel entries passed the device numerical checks for prefill, decode and both fused gate variants. See [MoE calibration](MOE-W4.md#calibration) for the Gram file format and per-expert down-projection fallback.

## Validated 35B export

The exported RAD2 file with the protection overlay contains 22,149 logical weights in 42,168,680,448 bytes (39.27 GiB). The PLE n-gram table accounts for 19.07 GiB and all routed expert projections, including MTP, account for 16.25 GiB. All 20,992 routed projections matched their expected plane layouts. The 333 vision tensors and the 20 protected expert projections matched the BF16 container byte for byte. The SHA-256 of the local export was `d8cf7e224461c9fca8ec0bb732eef5b2ecfcd43029670290712ce89ff39e57e0`.

Eight short passages in English, Chinese, code, arithmetic and JSON provided 217 next-token positions on identical input IDs. The Radiance comparisons used BF16 KV and disabled drafting. KL is measured from the reference distribution to the candidate.

| Reference | Candidate | Top-1 matches | Mean KL |
|---|---|---:|---:|
| Transformers BF16 on CPU | Radiance BF16 on CPU | 199/217 | 0.02402 |
| Transformers BF16 on CPU | Radiance IQR-V4 on R9700 | 193/217 | 0.03972 |
| Radiance BF16 on CPU | Radiance IQR-V4 on R9700 | 192/217 | 0.03887 |

These measurements cover short-text numerical agreement across the listed backends. In a separate TP1 generation check using int8 KV and three speculative tokens, the converted model completed `The capital of France is` starting with `Paris.` and accepted 6 of 18 proposed draft tokens over a 12-token reply. The same instance identified two 256 × 256 solid-color images as red and blue.

## Data-free IQ8R & DFlash2 drafter

For a calibration-free rotated-int8 export (54.19 GiB with vision and PLE table), use the [IQ8R recipe](../data/recipes/qwen4-35b-a3b-iq8r.recipe). RadixArk’s [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter can be bundled during conversion or merged into an existing `.rad` container with `--reuse`:

```sh
build/bin/rad-convert "$CHECKPOINT" --reuse qwen4-35b-a3b-iq8r.rad \
    --recipe data/recipes/qwen4-35b-a3b-iq8r.recipe \
    --draft-model /srv/models/hf/RadixArk/Qwen4-35B-A3B-Dflash2 \
    -o qwen4-35b-a3b-iq8r-df2.rad
```

A pre-built container is published at [StillDeadcode/qwen4-35b-a3b-iq8r-rtn](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn).

## Self-calibrated IQ5R & IQ6R with a BF16 PLE table

[IQ5R](../data/recipes/qwen4-35b-a3b-iq5r-df2.recipe) and [IQ6R](../data/recipes/qwen4-35b-a3b-iq6r-df2.recipe)
quantise the routed experts as 5- or 6-bit trellis codes (GPTQ with one Gram a down-projection expert).
They keep the PLE n-gram table, router and hyper-connections in BF16, and bundle the DFlash2 drafter.
The Grams were recorded on the BF16 model over its own replies to public prompts, and are published at
[gostar77/qwen4-35b-a3b-hessians](https://huggingface.co/gostar77/qwen4-35b-a3b-hessians). IQ6R also
keeps 38 high-energy experts in BF16. Built containers:
[gostar77/qwen4-35b-a3b-iq5r-df2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2) (63.31 GiB) and
[gostar77/qwen4-35b-a3b-iq6r-df2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-df2) (67.19 GiB).

The measurements below are KL against the BF16 container on 223 held-out documents (651,762
positions, radiance 2.6.0). "Stable" positions are those the int8-KV control moves by less than 0.01.

| Candidate | Mean KL | Median KL | Top-1 | Stable-position mean KL |
|---|---:|---:|---:|---:|
| IQ6R | 0.1566 | 0.00403 | 91.15 % | 0.01386 |
| IQ5R | 0.1648 | 0.00470 | 90.75 % | 0.01495 |
| IQ8R (data-free) | 0.1689 | 0.00448 | 90.77 % | 0.01443 |
| BF16 weights, int8 KV | 0.1366 | 0.00309 | 91.95 % | 0.00146 |

Over long sequences the model amplifies any perturbation. BF16 weights with only the KV cache in int8
already reach a mean KL of 0.137, so compare quants by median, tail, top-1 or stable-position KL
rather than mean KL alone. Measured per band of four layers, expert sensitivity differs by less than
4×, so uniform widths beat whole-bit mixed allocations at the same size.

## A llama.cpp GGUF as it is

A current llama.cpp Qwen4 GGUF (arch `qwen4exp`: Qwen4-35B-A3B and its fine-tunes) repacks into a
container without requantisation. The [native recipe](../data/recipes/qwen4exp-gguf-native.recipe)
has no rule that names a block tensor. Every q8_0, q4_K, q5_K, q6_K and q4_0 weight is imported as
its type's planes, bit for bit, and served by the ggml kernels. Experts whose gate and up are different
block types, which are layers 0–9 in the Q4_K_M and Q5_K_M files, are served as two weights. The GGUF's own n-gram
table is used, or another one through `--add`. An added table replaces one the file holds, as llama.cpp's
loader does for an external table; the log names both. Some files keep their table in a type the reader
does not import (LeanQwen-35B-A3B's Q4_K_M holds it as Q5_0), and are repacked with the release's own table this way:

```sh
build/bin/rad-convert Qwen4-35B-A3B-Q5_K_M-00001-of-00002.gguf \
    --add Qwen4-35B-A3B-engram-Q8_0.gguf_file \
    --recipe data/recipes/qwen4exp-gguf-native.recipe --max-ctx 262144 -o qwen4-35b-a3b-q5km.rad
```

`--max-ctx` bounds the QSA score plane. Without it, declare sizes the plane for the GGUF's 1M
context and refuses it. One step is lossy: the hyper-connection mixing matrices and inject weights
(q8_0 in the trunk, q4_0 in the MTP block) and the MTP head's two entry matrices (the halves of
its q4_0 `nextn.eh_proj`) are widened to bf16, at a mean relative error of about 1.5e-3 and 8e-4.
A Q4_K_M file (q4_K experts, with q6_K ups and some q6_K downs, around a q8_0 trunk) repacks the
same way, into 42.2 GiB of weights against Q5_K_M's 46.5 GiB.

llama.cpp stores the delta net's value heads in a tiled order, which the reader regroups into the
order the kernels read by moving whole rows and blocks. Where a layer's `ssm_out` is q4_K, q5_K
or q6_K (lmstudio's and mradermacher's Q4_K_M to Q6_K files, for example; Unsloth's keep it q8_0)
its columns cannot be moved that way, since each 256-value block spans two 128-wide heads. The
reader keeps such a tensor as stored under the name `ssm_tiled_out`, and the delta net puts the
gated norm's output into the file's order (`unit_transpose`, one small copy per layer and step)
before the projection. The weight stays bit for bit, and no recipe rule is needed for it.

The measurements in this section were made on the fork's 2.9.0-based branches and have not been
repeated on 2.12.0 or 2.12.1.

The file's MTP block (layer 40, q4_0 in these files) is the container's draft head, served from its
blocks as the trunk is. On one R9700 with fine-tune B, bf16 KV and one sequence, decode goes from
96–98 tok/s without speculation to 128–130 with `num-speculative-tokens: 2` (67% of drafted tokens
accepted) and 118–121 with 3; prefill is unchanged at about 6,300 tok/s. Greedy output is the same
with and without speculation.

We compared the same files on one R9700: two Q5_K_M fine-tunes with the Q8_0 n-gram table, full-precision
KV on both engines, no speculation, raw `/v1/completions` on identical input IDs, and the top-20
logprobs at 40 passages. Radiance agrees with llama.cpp's HIP backend about as closely as
llama.cpp's HIP and Vulkan backends agree with each other:

| Pair | Top-1 matches | Median KL | Mean KL |
|---|---:|---:|---:|
| llama.cpp HIP vs llama.cpp Vulkan (the floor) | 35/40 | 0.0137 | 0.0251 |
| Radiance vs llama.cpp HIP, fine-tune A | 35/40 | 0.0163 | 0.0380 |
| Radiance vs llama.cpp HIP, fine-tune B | 37/40 | 0.0132 | 0.0216 |
| Radiance vs llama.cpp HIP, fine-tune B, Q4_K_M | 34/40 | 0.0134 | 0.0450 |

For fine-tune A, the per-token NLL over 5,000 positions of five documents was 1.7073 on Radiance,
1.7036 on llama.cpp HIP and 1.7042 on Vulkan. The paired difference from HIP was +0.0038 ± 0.0062
(95%).

The Q4_K_M row compares Radiance with llama.cpp on fine-tune B's Q4_K_M file. For scale, llama.cpp's
own Q4_K_M and Q5_K_M of that fine-tune differ by a median KL of 0.0271. The Q4_K_M container decodes at
about 100 tok/s without speculation and 136 with `num-speculative-tokens: 2` (69% of drafts accepted),
and prefills at about 6,300 tok/s.

## Calibrated community builds

GPTQ-calibrated containers built with this pipeline, with the MTP block and vision encoder kept:

- [davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4)
- [davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4)
- [davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R)

On one R9700 at tp 1, the IQ4R-V4 build decoded fastest with MTP depth 2. Mean decode over a BetterBench quick run, in tokens per second:

| `num-speculative-tokens` | 0 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Decode (tok/s) | 138 | 215 | 204 | 192 | 173 |

Set `num-speculative-tokens: 2` for this model rather than leaving it at `auto`.
