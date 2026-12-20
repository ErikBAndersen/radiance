# CPU tail, fork release cputail-2.11.0-r0.1.0

An early release of work in progress, so that others can test it, find what is wrong and finish what
is not done. Branch `cputail-2.11.0` is Radiance v2.11.0 plus the changes listed below. It has been
run on one host only. Read "Caveats" before relying on any number here.

## What it adds over v2.11.0's CPU tail

v2.11.0's tail (`docs/CPU-TAIL.md`) computes host-pool experts of int8 rotated MoE layers on the CPU
while the card computes the experts in VRAM, and needs AVX-512 VNNI or AVX-VNNI. This branch adds:

- A plain AVX2 level (AVX2 and FMA only). It runs on Xeons before Cascade Lake and on AMD Zen 1 to 3.
  It widens both int8 operands to 16 bits, so it is exact over the full [-128, 127] range, and does
  more work per byte than the VNNI levels. `RADIANCE_CPU_TAIL_ISA=avx2-plain` forces it on a host that
  has more.
- Worker placement on the NUMA node of the card (read from sysfs), inside the process's allowed CPUs,
  one thread per physical core first. A worker that cannot be pinned says so.
- Refusal reasons: a layer the tail does not serve says why, once per rank (for example
  `layer 0 stays on the card: wmax 640 > kCtFbFf 512`), and a layer where no expert can be served is not
  posted at all. A weight listed in two tables (the fused gate_up op) is read through the first table
  made. A layer whose gather reads the sort's inverse is served.
- A format table, so the tail serves more than one expert format:
  - OCP MXFP4 ungated relu^2 experts, as the checkpoint stores them (NemoChonk).
  - IQR-V4 trellis gate_up with w4nl64 down, read in the card's own tile layout (QFN).
- `RADIANCE_CPU_TAIL_STATIC=1`: keeps the tail under `--deterministic` with a static plan, so the set
  of experts the CPU takes is the same every run. Two tail runs agree with each other, not with a run
  without the tail.
- Also in the tree, not ours: the knobs commit (c5cfc059), the non-gfx908 subset of upstream PR #1484
  (4ac53e8c), one hunk of #1416 (9beac2aa), and our open PR #1493 (f16522ec, keep the container's pages
  when the n-gram table fits in memory twice). `git log --oneline 127f1647..cputail-2.11.0` lists
  everything.

## How to turn it on

Serve with `placement: expert_tiered` and an explicit `host-pool-mib`, so the routed experts that do
not fit in VRAM sit in the pinned host pool. Then set, in the server's environment:

    RADIANCE_CPU_TAIL=1            # all forms
    RADIANCE_CPU_TAIL_RESCUE=1     # also needed for MXFP4 and trellis experts (see Caveats)

Nothing else is needed. At startup each rank logs one line, `cpu tail: ... workers started at layer N`
and `workers on CPUs ... (node 0 of the card)`; at shutdown a stats line with the layers served, the
experts and bytes a second taken by the CPU and `merge timeouts`. If the tail does not engage, the log
says why (`stays on the card: ...`). Optional: `RADIANCE_CPU_TAIL_THREADS` (default 7 a rank; our runs
used 16), `RADIANCE_CPU_TAIL_CPU0`, `RADIANCE_CPU_TAIL_CHECK=1` (the card computes the same rows and the
merge compares them; slower). All knobs are in `docs/CPU-TAIL.md`.

Models the tail serves in this tree:

- NemoChonk-Nano-95B-A7B-Preview, any of the three recipes in `data/recipes/nemochonk-nano-*.recipe`:
  they all leave the routed experts as Mistral's MXFP4 bytes. We measured `nemochonk-nano-iq8r-head`
  (int8 trunk and head, MXFP4 experts). Convert as in `docs/ARCHITECTURES.md` (tekken to
  `tokenizer.json`, then `rad-convert ... --recipe data/recipes/nemochonk-nano-iq8r-head.recipe --set
  quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128`; the recipe's header has the
  whole command). About 60 GB output, CPU only.
- Any model whose routed experts are int8 rotated (`rtn codes=i8 group=128 scale=bf16
  transform=fwht128`), such as `data/recipes/q36-35b-a3b-iq8r.recipe` (our 8-bit Qwen4 is that form).
- QFN (Qwen3.8-Flash-Next at IQR-V4): trellis experts, rescue mode.

## Measured

Host (all numbers): one R9700 (gfx1201, 240 W cap), 2x Xeon E5-2698 v4 (Broadwell, AVX2, no AVX-512),
DDR4-2133 (14 DIMMs), Ubuntu 26.04. The card sits on PCIe Gen3 x16 (root port 8.0 GT/s); DMA copies to
the card run at about 12.5-13 GB/s; a kernel reading host memory in place gets about 12.3 GB/s from
hipHostMalloc memory but only about 4.5 GB/s from memory pinned the way Radiance's pool is (mmap + THP +
hipHostRegister, fine-grained) (measured 2026-12-14 on this host).
`--tp 1`, one sequence, MTP depth 2, greedy, decode speed = (tokens - 1) / (last chunk - first chunk) of a
streamed reply. "Short" is the median of the short prompts, "16K" is one decode after a prompt of about 16,000
tokens. n = 1 boot per arm unless stated. Tail workers: 16 on node-0 CPUs 4-19, the pool on the card's node 0
(the QFN "node 1" arm: `RADIANCE_PINNED_NUMA_NODE=1`, workers on node-1 CPUs 20-35). Every tail-on run set
`RADIANCE_CPU_TAIL=1`, `RADIANCE_CPU_TAIL_THREADS=16` and `RADIANCE_CPU_TAIL_CPU0`; NemoChonk and QFN also `RADIANCE_CPU_TAIL_RESCUE=1`.

| model, experts | tail off -> on, short | off -> on, after 16K | build | source |
|---|---|---|---|---|
| NemoChonk-Nano 95B-A7B, MXFP4, 64 GiB pool | 66.9 -> 108.7 tok/s (+63%) | 54.2 -> 104.2 (+92%) | tailB-a634f00b | avx2-xeon/B/q2/SUMMARY.md |
| Qwen4-35B-A3B Unbound 1.3, int8 (IQ8R), 56 GiB pool | 25.2 -> 106.6 (4.2x; off twice: 25.0, 25.2) | 19.2 -> 85.3 (4.4x) | stage2-1af45c29 (= this tree) | avx2-xeon/S2/SUMMARY.md |
| QFN, IQR-V4 trellis, 56 GiB pool | 46.6 -> 50.8 and 47.1 -> 52.4 (+9%, +11%; pool on node 1: 46.4 -> 52.6, +13%) | not measured | tailA-ea9b128d | avx2-xeon/A/card2/summary.txt |

The last two columns name the image each row ran on and our run notes for it (the notes are not in this repo; ask in an issue).

Notes on the table:

- NemoChonk: 2.36 host experts a layer went to the CPU at 315 us a layer and 24.3 GB/s, no merge
  timeouts. Qwen4 8-bit: 4.57 experts a layer, 286 us, 51.8 GB/s, no timeouts. The off arm is slow because
  about half of that model's weights (26 of 54 GiB) live in the host pool and the card reads them over the
  link; a model that fits in VRAM gains nothing.
- QFN: median of 9 greedy runs of 192 tokens per arm (not the short/16K probe of the other two rows), two off/on
  pairs with the pool on the card's node and one with the pool on node 1. The first runs of every arm are slow. Under `--deterministic` with
  `RADIANCE_CPU_TAIL_STATIC=1` the same model went 11.9 -> 20.2 tok/s (one pair), but
  `--deterministic` alone costs 4x there. The gain is far below the +36% or more that a model of the link
  and the CPU's rate predicted (A/REPORT.md); we have not found why.
- Only the 8-bit Qwen4 numbers were taken on this exact tree (the image is named for 1af45c29). NemoChonk and
  QFN ran on earlier builds of the same series. The static-mode arm on 8-bit Qwen4 failed to start (a configuration error on our side) and is not measured; the static
  QFN pair above is the only static measurement.

Correctness, all with `RADIANCE_CPU_TAIL_CHECK=1` (the card computes the same rows; relative L2 against
the card's rows):

- NemoChonk (MXFP4): 52,560 rows, rel L2 1.4e-5, max abs 0.125 (B/q2/SUMMARY.md). Against an exact
  double-precision reference over 29 layers the CPU rows are closer than the card's rows at the median (rel L2 6.2e-9
  against 5.4e-8, 8.7x), though per layer (by rel L2) 14 of the 29 are identical on both sides, the CPU is closer in 9 and the card in 6; both have the same worst value,
  one bf16 step (B/q3/SUMMARY.md). The difference to the card includes the card's own order of accumulation,
  so it is not CPU error alone.
- 8-bit Qwen4 (int8): 199,704 rows, rel L2 2.75e-4 at shutdown (2.6e-4 over the run), max abs 3.9e-2; our own bound
  was 3e-4 (S2c/SUMMARY-run1.md). That is 18x NemoChonk's gap. We read the code and found both sides
  w8a8 with the same activation codes and epilogue, and a host test with synthetic weights that gives 2.7e-5
  not 2.7e-4. The gap is unexplained; it may be a real accuracy loss, or the card's own order.
- Host tests, no card: `scripts/cputail-check.sh` (below).

Greedy output with the tail on is not the same text as with it off. On NemoChonk 9 of 9 runs (3 prompts x 3 repeats, 192 tokens) diverged
from the off arm (first divergence at token 33 to 180, 5 of 9 at a near tie, top-2 gap < 0.05).
On 8-bit Qwen4, 9 of 9 diverged
(first at token 28 to 45), 5 at a near tie; two off boots were identical. We have not run an accuracy benchmark with the tail on.

## Caveats

- One host. Everything above is a Broadwell Xeon with DDR4 and a Gen3 link. The tail wins where the card's
  zero-copy reads of host memory are slow relative to what the CPU gets from its own DRAM. Upstream measured
  its tail on a Ryzen 9 9950X with DDR5 and 2x PCIe 5.0 x8 (`docs/CPU-TAIL.md`, "Measured upstream") and
  found that capping the CPU's jobs per layer did not beat sending all of them to the CPU; there the CPU has a
  large margin over the link. On Gen4 or Gen5 hosts expect a smaller gain, possibly a loss. Measure with
  fresh boots per arm.
- MXFP4 and trellis run only in rescue mode. Upstream's int8 path has an on-card recompute: a late CPU costs
  the layer's time and the card recomputes the rows. These two forms have none (the merge's fallback tile is
  2560 x 512, NemoChonk's experts are 4096 wide, and no kernel rebuilds trellis rows). In rescue mode a
  late merge waits up to `RADIANCE_CPU_TAIL_RESCUE_MS` (5000 at most), and a CPU later than that stalls the
  request, which the stall watchdog can fail. Do not run it on a host with a busy CPU you cannot spare. This
  breaks upstream's "a late CPU never fails a request" rule, which is why this is not a pull request yet.
- The 8-bit accuracy question above is open.
- `RADIANCE_CPU_TAIL_ISA=scalar`: the int8 form has no scalar level, so it runs the host's best level and the log says so
  once (it used to crash `cputail_test`). An unknown value, or a level the host lacks, is logged as well; the former uses
  the best level, the latter leaves the tail off. `cputail_test` passes under `scalar` (host build, see the commit).
- Greedy output differs from tail-off output (above), and which experts are host-resident follows the heat
  engine, so it can vary between boots unless `RADIANCE_CPU_TAIL_STATIC=1` with `--deterministic`.
- The tail needs the pinned pool to be readable by the CPU at its host address, a layer at most 2560 x 512 per
  rank for the int8 form, and 16 tokens or fewer in the pass (decode, verify, draft).

## Help wanted

- An on-card fallback for MXFP4 and for trellis rows, so that a late CPU is recomputed on the card, as for
  int8. This is what upstream needs before it can take either form (either a fallback in the
  merge kernel, or a re-issue of the late rows). We would like to ask the maintainer which form they would accept.
- Numbers from other hosts: Zen 1 to 4 (plain AVX2 level), AVX-512 hosts (`RADIANCE_CPU_TAIL_ISA=avx2-plain`
  forces the plain level there, for a comparison), Gen4 and Gen5 links, DDR5.
- The 8-bit accuracy gap: a run with a task benchmark, tail off against on.
- More models with MXFP4 experts, and other expert formats that fit the format table
  (`core/runtime/cputail_state.h`, `CtFormat`).

## Help in 5 minutes, no card

    git clone https://codeberg.org/ErikBAndersen/radiance && cd radiance && git checkout cputail-2.11.0
    scripts/cputail-check.sh            # builds the host backend, runs the CPU-tail tests, prints one line

It needs cmake 3.25+, make or ninja, a C++20 compiler (g++ 14 or 15, or ROCm's clang), python3, about 8 GB of
disk and 16 GB of RAM; no GPU and no model. On our E5-2698 v4 the build takes 5 to 7 minutes on 20 CPUs (291 s in a first attempt, 398 s in the recorded run) and the tests 11 s. It checks
the integer kernels exactly, the trellis kernels at QFN's expert shapes, the MXFP4 kernel against its layout and
reference, and the worker pool. Paste its last line into an issue; it names your CPU and the level the tail picked.

## Help with a card

    scripts/cputail-speed.sh -c your-radiance.yaml -r

starts the server twice from your YAML (tail off, then on), discards a warm-up, and prints one line: decode
tok/s on short prompts and after a long prompt, and the tail's own statistics. Use a model with experts in the
host pool. Add `-i IMAGE -v /path/to/models:/models:ro` to run it in a container. It needs `-r` for MXFP4 and
trellis models. Run it more than once, and add the host (CPU, RAM speed, PCIe link, card) to your report.

## Reporting

Upstream PRs (open, for review):

- #1551, plain AVX2 level and NUMA-aware placement (the int8 form): https://codeberg.org/StillDeadcode/radiance/pulls/1551
- #1552, WIP: MXFP4 and IQR-V4 trellis formats, rescue mode: https://codeberg.org/StillDeadcode/radiance/pulls/1552

Issues on the fork: https://codeberg.org/ErikBAndersen/radiance/issues (mirror: https://github.com/ErikBAndersen/radiance).
Tag: `cputail-2.11.0-r0.1.0`. Upstream is https://codeberg.org/StillDeadcode/radiance; this fork is not
an upstream release and upstream does not support it.
