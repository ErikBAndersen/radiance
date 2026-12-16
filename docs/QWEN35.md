# Qwen3.5 / 3.6 / 3.8 dense from a llama.cpp GGUF

## A llama.cpp GGUF as it is

A llama.cpp GGUF of the dense architecture (arch `qwen35`: Qwen3.5, 3.6 and 3.8 dense, and prism-ml's
Ternary Bonsai 2 and 2.5) repacks into a container without requantisation and is served by `qwen35_fp8`.
The [native recipe](../data/recipes/qwen35-gguf-native.recipe) has no rule that names a block tensor.
Every weight is imported as its type's planes, bit for bit, and read by the ggml kernels:
`gemm_nt_ggml` for the linears, `embed_lookup_ggml` and `logits_gemm_ggml` for the token table and the
head. The plugin claims GGUF file types 7, 15, 17, 18 and 41 (Q8_0, Q4_K_M, Q5_K_M, Q6_K and Q2_0).
A file type names only the quantiser's base type; each weight is served by the type it is stored in.

```sh
build/bin/rad-convert Ternary-Bonsai-2-2B-Q2_0.gguf \
    --recipe data/recipes/qwen35-gguf-native.recipe --max-ctx 65536 -o bonsai-2-2b.rad
```

`--max-ctx` bounds what declare sizes for the file's 262,144-token context. The reader and the plugin
read the file as llama.cpp does:

- **Names.** llama.cpp's spellings (`blk.N.attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`,
  `attn_q`, `ffn_gate`, `token_embd`, ...). A newer file's fused `attn_qkv_gate` and
  `ssm_beta_alpha` are read whole and as row views. A file without `output.weight` (the 2B and
  smaller) ties the head to the token table.
- **Norms.** llama.cpp's converter has already added the one to every norm but the delta net's
  `ssm_norm`, so the plugin reads the gains as stored.
- **The delta net.** The converter stores the value heads in ggml's tiled order. The reader
  regroups them into the order the kernels pair, by moving whole rows and blocks; nothing moves
  where there is one value head a key head, as in the 2B. Where `ssm_out`'s blocks span two
  128-wide heads (q4_K, q5_K, q6_K) it is kept in the file's order under the name `ssm_tiled_out`,
  and the gated norm's output is put in that order before the projection, as for Qwen4-Exp
  ([`QWEN4-35B.md`](QWEN4-35B.md)). `A_log` is derived from the file's `ssm_a = -exp(A_log)`. The
  recipe reads the a|b projection as bf16: the Bonsai files keep it F32, and llama-quantize
  quantises it in a stock file.
- **The schedule.** A file that states its layers (`recurrent_layers`) is checked against
  `full_attention_interval`, by which the plugin builds the trunk.
- **The MTP block.** It follows the trunk (`nextn_predict_layers`, blk.64 of Bonsai 2.5 27B) and is
  left out of it. It is the draft head, as an HF checkpoint's `mtp.*` head is, when the deployment
  speculates (`num-speculative-tokens`): `nextn.eh_proj` is its fc, `nextn.enorm`, `nextn.hnorm` and
  `nextn.shared_head_norm` its three norms, and the block's `attn_*` and `ffn_*` its layer, each
  read as stored. It shares the trunk's token table and head as the trunk reads them, rotations
  included in a Hadamard-folded file (below). rad-convert carries it at its default `--max-spec`.

The pre-tokenizer `qwen35` is the release's own; on 62 files (about 754,000 tokens) the ids equal
llama.cpp's `llama-tokenize` on the Bonsai 2B's vocabulary.

### Hadamard-folded files (Ternary Bonsai)

prism-ml's Ternary Bonsai files store every trunk linear folded into a Walsh-Hadamard basis
(`prism.hadamard.*`, llama.cpp a9d27ac69): `W.D.H`, with D a sign vector per input width and H the
normalised block transform (512 wide in version 2, 1024 in version 1). The linear then reads its input
rotated by signs and H, a transform its encoding carries. Two more things follow from the fold:

- **The vocabulary edges.** The token table's rows are stored rotated (`inverse_weight_names`), so
  each looked-up row is rotated back. The head is rotated where the file folds `output.weight`
  (version 1, the 27B) or ties it to the rotated token table (version 2, the 2B), and its input is
  rotated forward. The plugin issues both as `had_rotate` launches, the inverse in place after
  the lookup and the forward one into a buffer the head reads. The reader names both edges and
  their block, and a container whose weights do not carry the transform it names is refused
  rather than served unrotated. A model stored rotated is served at one rank, without a
  calibration run.
- **`ssm_out`.** A folded weight's columns cannot be moved, so the converter leaves a folded
  `ssm_out` in the release's grouped order and says so (`gdn_v_grouped`). The reader keeps it as
  stored, and regroups the rows of the layer's other tensors as usual, since the rotation runs
  along the input. A folded `ssm_out` with more value heads than key heads that the file does not
  call grouped is refused.
