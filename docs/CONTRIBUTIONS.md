# Every pull request, and what became of it

This is the complete list of what I have sent to [Radiance](https://codeberg.org/StillDeadcode/radiance) since 10 December 2026, as it stood on 29 December. The [front page](../README.md) tells the story behind it.

| | |
|---|---|
| **Accepted, and in a release** | 61 |
| **Open**, waiting for review | 28 |
| **Declined** | 22 |
| **Replaced** by a newer copy of my own | 3 |
| **Sent in all** | 114 |

Of the accepted code, 96 % is word for word in Radiance 2.14.0; [the figures](#the-accepted-code-in-radiance-2140) are at the end.

The maintainer merges accepted work by hand, so an accepted pull request shows as "closed" on Codeberg, not as "merged". Codeberg shows the project's pages only to signed-in users at the moment. The titles are the pull requests' own. The figures in them were measured on my machine, each against the release it was written for, so they do not add up.

## Accepted

The ones below #1700, except #1552, #1609 and #1657, are in Radiance 2.11.0 to 2.13.0. The rest came with 2.14.0 on 28 December 2026.

### GGUF files and new models (19)

- [#1355](https://codeberg.org/StillDeadcode/radiance/pulls/1355) format: read every part of a GGUF split given its first
- [#1391](https://codeberg.org/StillDeadcode/radiance/pulls/1391) arch: serve Llama 3's rotary scaling (rope_type llama3) in llama_fp8
- [#1400](https://codeberg.org/StillDeadcode/radiance/pulls/1400) arch/llama_fp8: serve model_type mistral
- [#1403](https://codeberg.org/StillDeadcode/radiance/pulls/1403) rad-convert: write a tied head and its embedding table once
- [#1547](https://codeberg.org/StillDeadcode/radiance/pulls/1547) text: read tokenizer.ggml.pre = qwen4 from a GGUF
- [#1553](https://codeberg.org/StillDeadcode/radiance/pulls/1553) format: read current llama.cpp Qwen4-35B-A3B GGUFs (fused projections, MTP block, K-quant ssm_out, n-gram divisor)
- [#1555](https://codeberg.org/StillDeadcode/radiance/pulls/1555) format: a GGUF's general.sampling.\* becomes the container's sampling defaults
- [#1556](https://codeberg.org/StillDeadcode/radiance/pulls/1556) docs: measure a conversion with kld-record and kld-ref
- [#1557](https://codeberg.org/StillDeadcode/radiance/pulls/1557) rad-convert: name the GGUF metadata keys nothing read
- [#1558](https://codeberg.org/StillDeadcode/radiance/pulls/1558) rad-convert: count a recipe's cast rules apart from its quantisers
- [#1559](https://codeberg.org/StillDeadcode/radiance/pulls/1559) text: merge a SentencePiece GGUF's pieces by their scores
- [#1560](https://codeberg.org/StillDeadcode/radiance/pulls/1560) libquant: dequantise q2_K, q3_K, iq2_xs, iq2_s, iq3_s, iq4_xs and iq1_m
- [#1609](https://codeberg.org/StillDeadcode/radiance/pulls/1609) Cascade-3 30B on one R9700: 136 tok/s, 1.9x llama.cpp's prefill, and its GGUF served as stored
- [#1726](https://codeberg.org/StillDeadcode/radiance/pulls/1726) rad-convert: dense Qwen3.5 / 3.6 / 3.8 GGUFs become stock containers, MTP included
- [#1742](https://codeberg.org/StillDeadcode/radiance/pulls/1742) rad-convert: --draft-model works with a GGUF target (DFlash2 for containers made from a GGUF)
- [#1744](https://codeberg.org/StillDeadcode/radiance/pulls/1744) rad-convert: decode four more GGUF block types (tq1_0, tq2_0, mxfp4, q1_0)
- [#1746](https://codeberg.org/StillDeadcode/radiance/pulls/1746) rad-convert: Llama 3, Mistral 7B and Gemma 3 GGUFs become stock containers (#1420 item 8)
- [#1747](https://codeberg.org/StillDeadcode/radiance/pulls/1747) Ternary Bonsai 2.5 27B on one R9700: 7.4 GiB, 52 tok/s, 80 to 114 with MTP
- [#1805](https://codeberg.org/StillDeadcode/radiance/pulls/1805) rad-convert: Meta's Muse Glimmer 1.5 INT4 GGUF becomes a stock museglimmer container

### Speed (10)

- [#1352](https://codeberg.org/StillDeadcode/radiance/pulls/1352) runtime: prefetch experts whose weights are in two ops' tables
- [#1542](https://codeberg.org/StillDeadcode/radiance/pulls/1542) libquant: AVX2 form of the trellis (TCQ) search step, 12x faster on hosts without AVX-512
- [#1551](https://codeberg.org/StillDeadcode/radiance/pulls/1551) CPU tail: plain AVX2 level and NUMA-aware worker placement (8-bit Qwen4 25 -> 107 tok/s on an AVX2 Xeon + R9700)
- [#1552](https://codeberg.org/StillDeadcode/radiance/pulls/1552) CPU tail: serve MXFP4 and IQR-V4 trellis experts, opt-in (NemoChonk +46-56% decode on one R9700 over PCIe 3.0)
- [#1657](https://codeberg.org/StillDeadcode/radiance/pulls/1657) libr4d: windowed decode rows for Muse Glimmer's sliding layers (about 10% less GPU time per DFlash2 verify cycle)
- [#1760](https://codeberg.org/StillDeadcode/radiance/pulls/1760) Muse Glimmer 30B in 4 bits decodes 8% faster at one request and 15% at four, same tokens: one chained launch a linear instead of a cast and a GEMM
- [#1782](https://codeberg.org/StillDeadcode/radiance/pulls/1782) NemoChonk: decode steps use the one-pass top-2048 selection (128K tokens: 94 to 35 µs a selection, same output)
- [#1785](https://codeberg.org/StillDeadcode/radiance/pulls/1785) mistrallarge5: post NemoChonk's experts to the CPU tail earlier (decode steps 7 to 10 % shorter on one R9700)
- [#1801](https://codeberg.org/StillDeadcode/radiance/pulls/1801) libr4d: asymmetric 4-bit decode at 17 to 32 rows, a step 20% shorter at two requests (Muse Glimmer 1.5, one R9700)
- [#1823](https://codeberg.org/StillDeadcode/radiance/pulls/1823) sched: resume the next turn at the end of the reply on Muse Glimmer and other sliding-window models

### Wrong or lost output, and servers that misbehave (10)

- [#1296](https://codeberg.org/StillDeadcode/radiance/pulls/1296) libr4d: attn_dense covers a segment longer than max_seqlen
- [#1319](https://codeberg.org/StillDeadcode/radiance/pulls/1319) sched: cut a chain draft to the rows a gated-delta-net anchor state keeps
- [#1351](https://codeberg.org/StillDeadcode/radiance/pulls/1351) place: enter a staged layer at its first issued op, not only its declared first
- [#1362](https://codeberg.org/StillDeadcode/radiance/pulls/1362) libr4d: hc_write_read reads with hc_read's form rule
- [#1388](https://codeberg.org/StillDeadcode/radiance/pulls/1388) qwen4exp_fp8: normalise the MTP entry's wide hidden row flat, not per stream
- [#1624](https://codeberg.org/StillDeadcode/radiance/pulls/1624) server: bind the listener with SO_REUSEADDR, not httplib's SO_REUSEPORT
- [#1756](https://codeberg.org/StillDeadcode/radiance/pulls/1756) server: wait for the connections an old server left on the port
- [#1757](https://codeberg.org/StillDeadcode/radiance/pulls/1757) CPU tail: keep layers with a clamped SwiGLU on the card
- [#1758](https://codeberg.org/StillDeadcode/radiance/pulls/1758) Qwen4 IQ8R: correct output on a CPU-only engine, and no more false op oracle mismatches
- [#1794](https://codeberg.org/StillDeadcode/radiance/pulls/1794) draft-coupling: neighbouring seeds draw independent draft streams

### Chat, tools and agents (5)

- [#1767](https://codeberg.org/StillDeadcode/radiance/pulls/1767) Muse Glimmer: text the model writes on a tool channel reaches the client instead of vanishing
- [#1783](https://codeberg.org/StillDeadcode/radiance/pulls/1783) sched: a reply whose end token is the last one max_tokens allows is a stop, not a cut
- [#1804](https://codeberg.org/StillDeadcode/radiance/pulls/1804) chat: long agent conversations with Muse Glimmer no longer fail with HTTP 400, and render up to 20 times faster
- [#1821](https://codeberg.org/StillDeadcode/radiance/pulls/1821) server: a request to turn thinking off gets the lowest level where the template has no off (Muse Glimmer)
- [#1822](https://codeberg.org/StillDeadcode/radiance/pulls/1822) Tools for models that write a call as a JSON object: Llama 3, Hermes

### Problems that now say so, instead of passing silently (12)

- [#1291](https://codeberg.org/StillDeadcode/radiance/pulls/1291) gen_config: name the generation_config.json fields the sampler does not read
- [#1772](https://codeberg.org/StillDeadcode/radiance/pulls/1772) qwen4exp: a Qwen4 config this plugin cannot serve is refused by name (QSA ratio, two n-gram layers, dense)
- [#1784](https://codeberg.org/StillDeadcode/radiance/pulls/1784) rad-convert: a full disk no longer loses the finished weights
- [#1786](https://codeberg.org/StillDeadcode/radiance/pulls/1786) rad-convert: name a dropped bias, and a quantised weight that holds NaN
- [#1787](https://codeberg.org/StillDeadcode/radiance/pulls/1787) rad-convert: say at planning time when no card can read a trellis run
- [#1788](https://codeberg.org/StillDeadcode/radiance/pulls/1788) rad-convert: a failed sync of the output fails the run
- [#1789](https://codeberg.org/StillDeadcode/radiance/pulls/1789) autodiagnose: the op oracle no longer passes a kernel that writes Inf, or a run that compared nothing
- [#1790](https://codeberg.org/StillDeadcode/radiance/pulls/1790) media: size flags that do nothing on Muse Glimmer and Pixtral are refused, and Pixtral pictures fit a smaller encoder pass
- [#1791](https://codeberg.org/StillDeadcode/radiance/pulls/1791) qwen4exp: load Qwen4 configs saved by Transformers, with their MTP head, and say what is not used
- [#1792](https://codeberg.org/StillDeadcode/radiance/pulls/1792) gated delta net: refuse a head ratio without a kernel at load, by name
- [#1793](https://codeberg.org/StillDeadcode/radiance/pulls/1793) sched: say at startup when --prefill-tail-64 cannot act
- [#1820](https://codeberg.org/StillDeadcode/radiance/pulls/1820) device: after a card reset, report what was running and exit 70, as for a memory fault

### Documentation and tests (5)

- [#1290](https://codeberg.org/StillDeadcode/radiance/pulls/1290) tests: skip the image and video cases that need a media codec
- [#1709](https://codeberg.org/StillDeadcode/radiance/pulls/1709) docs: how to get a longer prefill chunk on linear-state models (NemoChonk on one card: 1,000 -> 3,300 tok/s on a 31K prompt)
- [#1768](https://codeberg.org/StillDeadcode/radiance/pulls/1768) docs: a Quick Start that works as written, and the CMake and VOPD facts of a source build
- [#1769](https://codeberg.org/StillDeadcode/radiance/pulls/1769) r4d_selftest: name the rows no smoke case covers, and check the table without a card
- [#1803](https://codeberg.org/StillDeadcode/radiance/pulls/1803) kld: count the sure positions a conversion overturns

## Open

### Speed (21)

- [#1710](https://codeberg.org/StillDeadcode/radiance/pulls/1710) libr4d: lossless coded all-reduce for two cards without peer-to-peer (NemoChonk reads prompts 25-28% faster on 2x R9700)
- [#1711](https://codeberg.org/StillDeadcode/radiance/pulls/1711) libr4d: 4-bit (w4a8) Muse Glimmer on two cards (does not start today, decode step 35 -> 23.5 ms against one R9700)
- [#1844](https://codeberg.org/StillDeadcode/radiance/pulls/1844) libr4d: Muse Glimmer 1.5 30B at 4 bits reads prompts 5.5 % faster on an R9700 (cheaper int4 x int8 product)
- [#1845](https://codeberg.org/StillDeadcode/radiance/pulls/1845) mover: use the DMA queue on every card of a tensor-parallel run (NemoChonk on two R9700 no longer starts at little more than half speed)
- [#1846](https://codeberg.org/StillDeadcode/radiance/pulls/1846) museglimmer: a prompt chunk's two gated products write the next linear's int8 pair
- [#1847](https://codeberg.org/StillDeadcode/radiance/pulls/1847) libr4d: Muse Glimmer 1.5 reads long prompts up to 8 % faster on an R9700 (int8 cache, same output)
- [#1848](https://codeberg.org/StillDeadcode/radiance/pulls/1848) libr4d: Muse Glimmer 1.5 30B at 4 bits writes 31 % faster with eight requests on an R9700 (the prompt kernel skips rows that do not exist)
- [#1852](https://codeberg.org/StillDeadcode/radiance/pulls/1852) libr4d: NemoChonk-Nano's decode steps are 3.9 % shorter on one R9700 with #1552's CPU tail (its wide int8 and expert products chain, same output)
- [#1853](https://codeberg.org/StillDeadcode/radiance/pulls/1853) nemotronh: Cascade 3 writes 21 % faster on one R9700 (142 to 172 tokens a second, same output)
- [#1865](https://codeberg.org/StillDeadcode/radiance/pulls/1865) libgeneric: two small kernels wait on the card in fewer waves, Muse Glimmer's writing step 4.5 % shorter
- [#1866](https://codeberg.org/StillDeadcode/radiance/pulls/1866) qwen4exp: read the next weights early on one card too when drafting, Qwen4-35B-A3B writes 3 % faster
- [#1871](https://codeberg.org/StillDeadcode/radiance/pulls/1871) Muse Glimmer 1.5 30B at 4 bits writes 62 to 76 % faster with four or eight requests on an R9700 (steps of 33 to 64 rows take the prompt kernel)
- [#1875](https://codeberg.org/StillDeadcode/radiance/pulls/1875) Qwen4 35B: 3 % shorter writing steps with eight requests (the hyper-connection read keeps its fast form to 64 rows)
- [#1892](https://codeberg.org/StillDeadcode/radiance/pulls/1892) Qwen4 35B 4.7 %, Muse Glimmer 3.5 % shorter writing steps: the output layer is read through the drafter's 2-bit head first
- [#1910](https://codeberg.org/StillDeadcode/radiance/pulls/1910) libr4d: Muse Glimmer 1.5 writes up to 7.5 % faster at long contexts on an R9700 (int8 cache, same output)
- [#1911](https://codeberg.org/StillDeadcode/radiance/pulls/1911) museglimmer: read the next weight ahead while a writing step's small kernels run (Glimmer: 3.5 % less time per step)
- [#1912](https://codeberg.org/StillDeadcode/radiance/pulls/1912) museglimmer: one launch for the norm, add and norm between two linears of a writing step (Glimmer: 1.8 % less time per step)
- [#1914](https://codeberg.org/StillDeadcode/radiance/pulls/1914) expert prefetch: count only copies that arrived, so it pauses when it doesn't pay (NemoChonk Nano on one R9700: 26 % less time per step)
- [#1917](https://codeberg.org/StillDeadcode/radiance/pulls/1917) mistrallarge5: take the tail checkpoint inside the prefill step (NemoChonk Nano on one R9700: follow-up turns start 11 % sooner)
- [#1944](https://codeberg.org/StillDeadcode/radiance/pulls/1944) libr4d: two requests to Muse Glimmer 1.5 30B at 4 bits write 10 % faster on an R9700 (steps of 17 to 32 rows read 8-bit rows)
- [#1945](https://codeberg.org/StillDeadcode/radiance/pulls/1945) museglimmer: Muse Glimmer 1.5 30B at 4 bits reads prompts 1 % faster on an R9700 (one launch for a chunk's norm, add, norm and quantiser)

### GGUF files and the converter (6)

- [#1854](https://codeberg.org/StillDeadcode/radiance/pulls/1854) gguf: convert files from a current llama-quantize (Qwen4 and Ling 3.0 GGUFs were refused)
- [#1860](https://codeberg.org/StillDeadcode/radiance/pulls/1860) qwen4exp: accept GGUFs of every file type the converter can decode, not only Q4_K_M
- [#1861](https://codeberg.org/StillDeadcode/radiance/pulls/1861) rad-convert: rule=absmax with one scale for a whole weight streams, so Qwen4's n-gram table needs no measured scale
- [#1862](https://codeberg.org/StillDeadcode/radiance/pulls/1862) rad-convert: warn when a weight was written far from the checkpoint
- [#1863](https://codeberg.org/StillDeadcode/radiance/pulls/1863) rad-convert: say at planning time when a server on a card could not start with the container
- [#1903](https://codeberg.org/StillDeadcode/radiance/pulls/1903) gguf: a Llama or Mistral GGUF that states a sliding window converts (a gap in my #1746)

### Chat (1)

- [#1859](https://codeberg.org/StillDeadcode/radiance/pulls/1859) chat: a conversation keeps the date it started on, so Muse Glimmer's chats stay cached past midnight

## Declined, and what became of the idea

The first 19 were one series, sent from 10 to 14 December: serve a GGUF's own blocks in the main project. The maintainer prefers Radiance's own formats there. Fourteen of them came back, whole or in part, as converter work or with a new model. The other five are in the pack only. "The pack" is [radiance-gguf-pack](https://codeberg.org/ErikBAndersen/radiance-gguf-pack), plugins for the unmodified release.

| pull request | where the idea is now |
|---|---|
| [#1099](https://codeberg.org/StillDeadcode/radiance/pulls/1099) --ngram-table FILE: serve a model's n-gram (PLE) table from a GGUF of its own (BF16, Q8_0, IQ4_NL, Q4_0) | the pack (`--table`) |
| [#1137](https://codeberg.org/StillDeadcode/radiance/pulls/1137) text: read tokenizer.ggml.pre = qwen4, with llama.cpp's ignore_merges | [#1547](https://codeberg.org/StillDeadcode/radiance/pulls/1547) |
| [#1138](https://codeberg.org/StillDeadcode/radiance/pulls/1138) libr4d: gemm_nt_ggml reads [rows..., K] and writes [rows..., N], as the other GEMMs do | the pack |
| [#1139](https://codeberg.org/StillDeadcode/radiance/pulls/1139) libr4d: q8_0, q6_K and q5_K experts take gg_wm_kernel at prefill | the pack |
| [#1140](https://codeberg.org/StillDeadcode/radiance/pulls/1140) qwen4exp: serve a llama.cpp Qwen4 GGUF as it is (repacked bit for bit) | converting such a file: [#1553](https://codeberg.org/StillDeadcode/radiance/pulls/1553); serving it as stored: the pack |
| [#1214](https://codeberg.org/StillDeadcode/radiance/pulls/1214) qwen4exp: serve a llama.cpp Qwen4 GGUF's MTP block as the draft head (q4_0 in the GGUF kernels) | [#1553](https://codeberg.org/StillDeadcode/radiance/pulls/1553); the pack |
| [#1215](https://codeberg.org/StillDeadcode/radiance/pulls/1215) libr4d: q4_K in the GGUF block family (llama.cpp Q4_K_M files) | the q4_K kernel came in with [#1609](https://codeberg.org/StillDeadcode/radiance/pulls/1609); the pack |
| [#1216](https://codeberg.org/StillDeadcode/radiance/pulls/1216) recipes: cast a GGUF's ssm_ab to bf16 in qwen4exp-gguf-native | the recipe in [#1742](https://codeberg.org/StillDeadcode/radiance/pulls/1742); the pack |
| [#1217](https://codeberg.org/StillDeadcode/radiance/pulls/1217) format: import a GGUF's IQ4_NL tensors as their planes (Unsloth UD-Q4_K_XL token table) | the pack |
| [#1229](https://codeberg.org/StillDeadcode/radiance/pulls/1229) qwen4exp: serve a GGUF's K-quant ssm_out in llama.cpp's head order (Q4_K_M .. Q6_K files) | [#1553](https://codeberg.org/StillDeadcode/radiance/pulls/1553); the pack |
| [#1230](https://codeberg.org/StillDeadcode/radiance/pulls/1230) libr4d: iq4_xs in the GGUF block family (Q4_K_M files with IQ4_XS experts) | converting: [#1560](https://codeberg.org/StillDeadcode/radiance/pulls/1560); the pack |
| [#1231](https://codeberg.org/StillDeadcode/radiance/pulls/1231) format: an n-gram table added beside a GGUF replaces the one the GGUF holds (as llama.cpp's loader does) | the pack (`--table`) |
| [#1232](https://codeberg.org/StillDeadcode/radiance/pulls/1232) recipes: cast a GGUF's QSA indexer projection to bf16 in qwen4exp-gguf-native (LeanQwen files) | the recipe in [#1742](https://codeberg.org/StillDeadcode/radiance/pulls/1742); the pack |
| [#1241](https://codeberg.org/StillDeadcode/radiance/pulls/1241) format: serve a GGUF's general.sampling.\* as its sampling defaults, and name the input nothing reads | [#1555](https://codeberg.org/StillDeadcode/radiance/pulls/1555) and [#1557](https://codeberg.org/StillDeadcode/radiance/pulls/1557) |
| [#1267](https://codeberg.org/StillDeadcode/radiance/pulls/1267) libr4d: q2_0 and q1_0 in the GGUF block family (Prism's Bonsai files) | two bits: [#1747](https://codeberg.org/StillDeadcode/radiance/pulls/1747); one bit, converting: [#1744](https://codeberg.org/StillDeadcode/radiance/pulls/1744) |
| [#1268](https://codeberg.org/StillDeadcode/radiance/pulls/1268) arch/qwen3: serve a llama.cpp Qwen3 GGUF as it is stored (Bonsai-1.7B, Q1_0) | converting: [#1744](https://codeberg.org/StillDeadcode/radiance/pulls/1744) |
| [#1269](https://codeberg.org/StillDeadcode/radiance/pulls/1269) libr4d: q2_0 and q1_0 in the WMMA kernel (Bonsai prefill) | two bits: [#1747](https://codeberg.org/StillDeadcode/radiance/pulls/1747) |
| [#1270](https://codeberg.org/StillDeadcode/radiance/pulls/1270) format, arch: serve a GGUF stored in Prism's Walsh-Hadamard basis (a had_rotate op and a per-weight hadN transform, Ternary Bonsai files) | [#1747](https://codeberg.org/StillDeadcode/radiance/pulls/1747) |
| [#1271](https://codeberg.org/StillDeadcode/radiance/pulls/1271) qwen35_fp8: serve a llama.cpp Qwen3.5 GGUF as it is stored (Ternary-Bonsai-2-2B: Q2_0 in a Hadamard basis) | [#1747](https://codeberg.org/StillDeadcode/radiance/pulls/1747) |
| [#1493](https://codeberg.org/StillDeadcode/radiance/pulls/1493) Pin the n-gram table's host copy alongside its read (QFN's 47.68 GiB table on one R9700: cold copy 96-102 s -> 41-42 s) | nothing: the maintainer wants host memory managed in one place |
| [#1561](https://codeberg.org/StillDeadcode/radiance/pulls/1561) engine: choose the prefill chunk from host-tiered expert traffic, with optional resume checkpoints inside it (NemoChonk-Nano-95B, one R9700: 32K prefill 1200 -> 3900 tok/s) | nothing: the maintainer wants to keep that part of the scheduler simple; [#1709](https://codeberg.org/StillDeadcode/radiance/pulls/1709) documents the setting to use instead |
| [#1781](https://codeberg.org/StillDeadcode/radiance/pulls/1781) sched: keep Muse Glimmer's checkpoints from a long cold prefill | nothing needed: upstream had already fixed the cause in a shorter way |

## Replaced by a newer copy

- [#1743](https://codeberg.org/StillDeadcode/radiance/pulls/1743) by [#1803](https://codeberg.org/StillDeadcode/radiance/pulls/1803) (accepted)
- [#1745](https://codeberg.org/StillDeadcode/radiance/pulls/1745) by [#1804](https://codeberg.org/StillDeadcode/radiance/pulls/1804) (accepted)
- [#1748](https://codeberg.org/StillDeadcode/radiance/pulls/1748) by [#1805](https://codeberg.org/StillDeadcode/radiance/pulls/1805) (accepted)

## A neighbouring project

[semcode](https://github.com/facebookexperimental/semcode) indexes source code so that AI coding agents can look up functions, callers and types. Four pull requests are merged: it reads HIP and CUDA sources as C++ ([#215](https://github.com/facebookexperimental/semcode/pull/215)), records a GPU kernel launch as a call to that kernel ([#217](https://github.com/facebookexperimental/semcode/pull/217)), reads a header as C++ when it uses C++ ([#222](https://github.com/facebookexperimental/semcode/pull/222)), and says what was searched when it finds nothing ([#216](https://github.com/facebookexperimental/semcode/pull/216)). Five more, #227 to #231, add C# and are open.

## The accepted code in Radiance 2.14.0

The 61 accepted pull requests added about 17,500 lines, counting each line once, and 96 % of them are word for word in Radiance 2.14.0. Nearly half of them are tests. Radiance's releases are single commits, so its history does not show who wrote which part; its [NOTICE](../NOTICE) lists the contributors. The original commits, with author and date, are in this repository's branches.

How it was counted: the lines each pull request added to the version it was last brought up to date with, leaving out lines shorter than 12 characters, and only as far as version 2.14.0 (commit 9de96b5f) has more of the same line in the same file than there was before. Some pull requests build on another one of mine and contain its lines too, so the rows below add up to more than the total. Where a row falls short, later work changed those lines again.

| pull request | lines added | in 2.14.0 |
|---|---|---|
| [#1290](https://codeberg.org/StillDeadcode/radiance/pulls/1290) | 10 | 10 |
| [#1291](https://codeberg.org/StillDeadcode/radiance/pulls/1291) | 107 | 107 |
| [#1296](https://codeberg.org/StillDeadcode/radiance/pulls/1296) | 202 | 41 |
| [#1319](https://codeberg.org/StillDeadcode/radiance/pulls/1319) | 48 | 36 |
| [#1351](https://codeberg.org/StillDeadcode/radiance/pulls/1351) | 63 | 58 |
| [#1352](https://codeberg.org/StillDeadcode/radiance/pulls/1352) | 180 | 178 |
| [#1355](https://codeberg.org/StillDeadcode/radiance/pulls/1355) | 248 | 245 |
| [#1362](https://codeberg.org/StillDeadcode/radiance/pulls/1362) | 69 | 67 |
| [#1388](https://codeberg.org/StillDeadcode/radiance/pulls/1388) | 14 | 0 |
| [#1391](https://codeberg.org/StillDeadcode/radiance/pulls/1391) | 97 | 93 |
| [#1400](https://codeberg.org/StillDeadcode/radiance/pulls/1400) | 60 | 59 |
| [#1403](https://codeberg.org/StillDeadcode/radiance/pulls/1403) | 219 | 215 |
| [#1542](https://codeberg.org/StillDeadcode/radiance/pulls/1542) | 142 | 123 |
| [#1547](https://codeberg.org/StillDeadcode/radiance/pulls/1547) | 20 | 20 |
| [#1551](https://codeberg.org/StillDeadcode/radiance/pulls/1551) | 652 | 612 |
| [#1552](https://codeberg.org/StillDeadcode/radiance/pulls/1552) | 3,532 | 3,486 |
| [#1553](https://codeberg.org/StillDeadcode/radiance/pulls/1553) | 370 | 357 |
| [#1555](https://codeberg.org/StillDeadcode/radiance/pulls/1555) | 122 | 122 |
| [#1556](https://codeberg.org/StillDeadcode/radiance/pulls/1556) | 19 | 18 |
| [#1557](https://codeberg.org/StillDeadcode/radiance/pulls/1557) | 88 | 88 |
| [#1558](https://codeberg.org/StillDeadcode/radiance/pulls/1558) | 48 | 47 |
| [#1559](https://codeberg.org/StillDeadcode/radiance/pulls/1559) | 128 | 119 |
| [#1560](https://codeberg.org/StillDeadcode/radiance/pulls/1560) | 246 | 240 |
| [#1609](https://codeberg.org/StillDeadcode/radiance/pulls/1609) | 2,348 | 2,295 |
| [#1624](https://codeberg.org/StillDeadcode/radiance/pulls/1624) | 63 | 57 |
| [#1657](https://codeberg.org/StillDeadcode/radiance/pulls/1657) | 344 | 281 |
| [#1709](https://codeberg.org/StillDeadcode/radiance/pulls/1709) | 4 | 3 |
| [#1726](https://codeberg.org/StillDeadcode/radiance/pulls/1726) | 354 | 348 |
| [#1742](https://codeberg.org/StillDeadcode/radiance/pulls/1742) | 153 | 153 |
| [#1744](https://codeberg.org/StillDeadcode/radiance/pulls/1744) | 102 | 101 |
| [#1746](https://codeberg.org/StillDeadcode/radiance/pulls/1746) | 916 | 915 |
| [#1747](https://codeberg.org/StillDeadcode/radiance/pulls/1747) | 1,968 | 1,940 |
| [#1756](https://codeberg.org/StillDeadcode/radiance/pulls/1756) | 217 | 209 |
| [#1757](https://codeberg.org/StillDeadcode/radiance/pulls/1757) | 49 | 30 |
| [#1758](https://codeberg.org/StillDeadcode/radiance/pulls/1758) | 69 | 67 |
| [#1760](https://codeberg.org/StillDeadcode/radiance/pulls/1760) | 366 | 362 |
| [#1767](https://codeberg.org/StillDeadcode/radiance/pulls/1767) | 139 | 137 |
| [#1768](https://codeberg.org/StillDeadcode/radiance/pulls/1768) | 35 | 30 |
| [#1769](https://codeberg.org/StillDeadcode/radiance/pulls/1769) | 69 | 68 |
| [#1772](https://codeberg.org/StillDeadcode/radiance/pulls/1772) | 151 | 150 |
| [#1782](https://codeberg.org/StillDeadcode/radiance/pulls/1782) | 30 | 29 |
| [#1783](https://codeberg.org/StillDeadcode/radiance/pulls/1783) | 41 | 39 |
| [#1784](https://codeberg.org/StillDeadcode/radiance/pulls/1784) | 89 | 81 |
| [#1785](https://codeberg.org/StillDeadcode/radiance/pulls/1785) | 3,986 | 3,904 |
| [#1786](https://codeberg.org/StillDeadcode/radiance/pulls/1786) | 94 | 90 |
| [#1787](https://codeberg.org/StillDeadcode/radiance/pulls/1787) | 108 | 108 |
| [#1788](https://codeberg.org/StillDeadcode/radiance/pulls/1788) | 15 | 10 |
| [#1789](https://codeberg.org/StillDeadcode/radiance/pulls/1789) | 180 | 177 |
| [#1790](https://codeberg.org/StillDeadcode/radiance/pulls/1790) | 182 | 171 |
| [#1791](https://codeberg.org/StillDeadcode/radiance/pulls/1791) | 242 | 228 |
| [#1792](https://codeberg.org/StillDeadcode/radiance/pulls/1792) | 76 | 65 |
| [#1793](https://codeberg.org/StillDeadcode/radiance/pulls/1793) | 71 | 71 |
| [#1794](https://codeberg.org/StillDeadcode/radiance/pulls/1794) | 52 | 52 |
| [#1801](https://codeberg.org/StillDeadcode/radiance/pulls/1801) | 143 | 143 |
| [#1803](https://codeberg.org/StillDeadcode/radiance/pulls/1803) | 151 | 146 |
| [#1804](https://codeberg.org/StillDeadcode/radiance/pulls/1804) | 171 | 171 |
| [#1805](https://codeberg.org/StillDeadcode/radiance/pulls/1805) | 513 | 507 |
| [#1820](https://codeberg.org/StillDeadcode/radiance/pulls/1820) | 157 | 156 |
| [#1821](https://codeberg.org/StillDeadcode/radiance/pulls/1821) | 242 | 220 |
| [#1822](https://codeberg.org/StillDeadcode/radiance/pulls/1822) | 668 | 647 |
| [#1823](https://codeberg.org/StillDeadcode/radiance/pulls/1823) | 544 | 543 |
