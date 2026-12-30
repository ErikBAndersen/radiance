# GGUF files: stock Radiance, the plugin pack, and the old fork

This page belongs to a repository that is upstream Radiance 2.14.0 (commit 9de96b5f) plus documentation. It says where each part of the former GGUF fork went.

## Convert a GGUF with stock Radiance

Stock `rad-convert` reads a GGUF, or a split given by its first part, and a recipe re-quantises its tensors to the encodings Radiance serves fastest ([TOOLS.md](TOOLS.md), `data/recipes/*gguf*`). `--kld-record` and `--kld-ref` measure what the conversion cost. If the BF16 release exists, it is the better source: a GGUF has already been rounded once. A few stock plugins also serve GGUF blocks of their own models ([ARCHITECTURES.md](ARCHITECTURES.md)); most do not, so their GGUFs need a recipe or a cast rule.

Since 2.14.0 stock reads llama, Gemma 3, dense Qwen3.5 to 3.8 and Muse Glimmer GGUFs under the names of the release each was converted from, so the recipes for that release apply.

One limit of 2.14.0: files that `llama-quantize` or `gguf-split` wrote since 15 December 2026 (llama.cpp 70c67e1cf) state four dimensions for every tensor, and `rad-convert` refuses those shapes. A fix is offered upstream ([#1854](https://codeberg.org/StillDeadcode/radiance/pulls/1854)). The pack's converter script takes such files for the models it serves.

## Serve a GGUF as stored: the plugin pack

[radiance-gguf-pack](https://codeberg.org/ErikBAndersen/radiance-gguf-pack) ([mirror](https://github.com/ErikBAndersen/radiance-gguf-pack)) is a directory of plugins for the unmodified stock image. The file's blocks are written into the `.rad` container and served block for block. Plugins are the route upstream documents for other formats ([PLUGIN.md](PLUGIN.md)).

| GGUF | the pack |
|---|---|
| llama (Llama 3.x, Mistral), Qwen3 dense, Qwen4-35B-A3B and its fine-tunes | release [2.14.0-r0.1.0](https://codeberg.org/ErikBAndersen/radiance-gguf-pack/releases/tag/2.14.0-r0.1.0), for Radiance 2.14.0 |
| llama, Qwen3 dense | release [2.10.1-r0.1.0](https://codeberg.org/ErikBAndersen/radiance-gguf-pack/releases/tag/2.10.1-r0.1.0), for Radiance 2.10.1 |
| Muse Glimmer, Gemma 3 | not in the pack. Stock 2.14.0 converts these files |
| Prism's Ternary Bonsai 2 and 2.5 | not in the pack. Stock 2.14.0 serves their two-bit blocks as stored |
| other Qwen3.5 files, GLM-5.3-Flash | not in the pack; the full fork has them |

Each pack release is for one Radiance release. The block types, the measurements and the limits are in its README.

## What upstream accepted

**In 2.14.0** (2026-12-28):

- [#1746](https://codeberg.org/StillDeadcode/radiance/pulls/1746): llama and gemma3 GGUFs convert for the stock plugins.
- [#1726](https://codeberg.org/StillDeadcode/radiance/pulls/1726): dense Qwen3.5, 3.6 and 3.8 GGUFs convert for the stock plugin.
- [#1805](https://codeberg.org/StillDeadcode/radiance/pulls/1805): Muse Glimmer 1.5 GGUFs convert, with two recipes.
- [#1747](https://codeberg.org/StillDeadcode/radiance/pulls/1747): Ternary Bonsai 2 and 2.5 served at two bits, in Prism's Walsh-Hadamard basis.
- [#1742](https://codeberg.org/StillDeadcode/radiance/pulls/1742): a DFlash2 drafter beside a GGUF target, and a recipe for Qwen4-35B-A3B GGUFs.
- [#1744](https://codeberg.org/StillDeadcode/radiance/pulls/1744): `rad-convert` decodes tq1_0, tq2_0, mxfp4 and q1_0 blocks (and q2_0, with #1747).
- [#1609](https://codeberg.org/StillDeadcode/radiance/pulls/1609): Nemotron-Labs-Cascade-3-30B-A3B, from its release or from its GGUF.
- [#1784](https://codeberg.org/StillDeadcode/radiance/pulls/1784), [#1786](https://codeberg.org/StillDeadcode/radiance/pulls/1786), [#1787](https://codeberg.org/StillDeadcode/radiance/pulls/1787), [#1788](https://codeberg.org/StillDeadcode/radiance/pulls/1788): `rad-convert` keeps finished weights when the disk fills, fails when the output cannot be synced, and names tensors it did not read, weights that hold NaN, and trellis runs no card reads.

**In 2.12.0** (issue [#1420](https://codeberg.org/StillDeadcode/radiance/issues/1420)):

- [#1553](https://codeberg.org/StillDeadcode/radiance/pulls/1553): current llama.cpp Qwen4-35B-A3B GGUFs. [#1547](https://codeberg.org/StillDeadcode/radiance/pulls/1547): their pre-tokenizer.
- [#1555](https://codeberg.org/StillDeadcode/radiance/pulls/1555): a GGUF's `general.sampling.*` becomes the container's sampling defaults.
- [#1559](https://codeberg.org/StillDeadcode/radiance/pulls/1559): a SentencePiece GGUF's pieces are merged by their scores.
- [#1560](https://codeberg.org/StillDeadcode/radiance/pulls/1560): q2_K, q3_K, iq2_xs, iq2_s, iq3_s, iq4_xs and iq1_m blocks are dequantised.
- [#1556](https://codeberg.org/StillDeadcode/radiance/pulls/1556), [#1557](https://codeberg.org/StillDeadcode/radiance/pulls/1557), [#1558](https://codeberg.org/StillDeadcode/radiance/pulls/1558): how to measure a conversion; metadata keys nothing read are named; casts are counted apart from quantisers.

**In 2.11.0:**

- [#1355](https://codeberg.org/StillDeadcode/radiance/pulls/1355): a GGUF split is read from its first part.
- [#1391](https://codeberg.org/StillDeadcode/radiance/pulls/1391), [#1400](https://codeberg.org/StillDeadcode/radiance/pulls/1400): Llama 3's rotary scaling and `mistral` checkpoints in `llama_fp8`.
- [#1403](https://codeberg.org/StillDeadcode/radiance/pulls/1403): a tied head and its embedding table are written once.

## What only the full fork does

The full fork (last published on Radiance 2.12.1) has these, and neither stock 2.14.0 nor the pack does:

- **Exact serving of Qwen3.5 GGUFs other than the Ternary Bonsai ones**, and of GLM-5.3-Flash GGUFs, which were converted and checked on the host but never served. Stock 2.14.0 converts Qwen3.5 files to its own encodings instead.
- **Conversion with no recipe and no wrapper.** `rad-convert MODEL.gguf -o MODEL.rad` keeps what a kernel reads and casts the rest, with a plan line for each tensor. With the pack, `tools/gguf-exact-convert.py` does this for the files it serves.
- **`tools/rad-serve MODEL.gguf`**, which converts and serves in one command. The pack has `examples/serve-docker.sh`.
- **`rad-convert --add` of an MTP-only GGUF** beside a Qwen4 GGUF. The pack takes a separate n-gram table (`--table`) and an MTP block that is in the file.
- **`--prefill-stage-min` and `RADIANCE_HOST_COARSE_MIN_MIB`**, for models larger than the card whose experts are partly in host memory.
- **About 3 % of chained Qwen4 decode**: 121.6 tok/s against the pack's 118.5 (2026-12-23, on 2.13.0, one server each), because the fork also chains two of stock's own kernels. Unchained the two are equal.

The full fork does not serve llama-family GGUFs. The pack does.

## Branches

- `gguf-min-214` (this one): Radiance 2.14.0 and this documentation. `gguf-min-213` is the same on 2.13.0.
- [`gguf-2.12.1`](https://codeberg.org/ErikBAndersen/radiance/src/branch/gguf-2.12.1): the last published full fork. It is built from source; there is no image of it.
- [`gguf-2.11.0`](https://codeberg.org/ErikBAndersen/radiance/src/branch/gguf-2.11.0), [`gguf-2.10.1`](https://codeberg.org/ErikBAndersen/radiance/src/branch/gguf-2.10.1) and [`gguf-onramp`](https://codeberg.org/ErikBAndersen/radiance/src/branch/gguf-onramp) (2.9.0): the same work on earlier releases, kept as they were measured. Their READMEs hold the results by model and block type.
- `pr-*`, `up*-*`: one change each, cut from an upstream release and offered upstream.
