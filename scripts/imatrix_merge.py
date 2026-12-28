#!/usr/bin/env python3
"""imatrix_merge.py -- add the fused gate_up entries an HF release needs to an imatrix.

DeepSeek-V4.1's release stores routed experts per expert and its shared expert as separate gate/up
weights, so the release's own imatrix (llama.cpp's collector output, run on the original checkpoint)
holds `<stem>.ffn_gate_exps` and `<stem>.ffn_up_exps`. Radiance's recipe fuses them
(`ffn_gate_up_exps.*`, `ffn_gate_up_shexp`), and the quantiser looks the importance up by the fused
name. This tool reads the imatrix, sums the two halves (the fused weight's input columns are the
gate's and the up's: llama.cpp sums them for fused tensors too), and writes a new imatrix with those
entries added. Everything else is carried through unchanged.

usage: python3 scripts/imatrix_merge.py IMATRIX OUT
"""
import os
import sys
import tempfile
import numpy as np
import gguf


def load(path):
    r = gguf.GGUFReader(path)
    tensors = {}
    for t in r.tensors:
        tensors[t.name] = np.array(t.data, dtype=np.float32, copy=True) if t.tensor_type == 0 else None
    return r, tensors


def base_parts(name):
    if name.endswith(".in_sum2"):
        return name[:-8]
    if name.endswith(".counts"):
        return name[:-7]
    return None


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python3 scripts/imatrix_merge.py IMATRIX OUT")
    im, out = sys.argv[1], sys.argv[2]
    r, tensors = load(im)
    if any(v is None for v in tensors.values()):
        sys.exit("every imatrix tensor must be f32")
    pairs = {}
    for name in tensors:
        base = base_parts(name)
        if not base or not base.endswith(".weight"):
            continue
        stem_name = base[: -len(".weight")]
        for suf, key in ((".ffn_gate_exps", "gate"), (".ffn_up_exps", "up"),
                         (".ffn_gate_shexp", "gate_sh"), (".ffn_up_shexp", "up_sh")):
            if stem_name.endswith(suf):
                stem = stem_name[: -len(suf)]
                pairs.setdefault(stem, {})[key] = base
    added = {}
    for stem, p in pairs.items():
        for g_key, u_key, fused_mid in (("gate", "up", "ffn_gate_up_exps"),
                                        ("gate_sh", "up_sh", "ffn_gate_up_shexp")):
            if g_key not in p or u_key not in p:
                continue
            g2_k, u2_k = p[g_key] + ".in_sum2", p[u_key] + ".in_sum2"
            gc_k, uc_k = p[g_key] + ".counts", p[u_key] + ".counts"
            for req in (g2_k, u2_k, gc_k, uc_k):
                if req not in tensors:
                    sys.exit(f"{stem}: missing tensor {req}")
            g2, u2 = tensors[g2_k], tensors[u2_k]
            gc, uc = tensors[gc_k], tensors[uc_k]
            if g2.shape != u2.shape:
                sys.exit(f"{stem}: {fused_mid} in_sum2 shape mismatch {g2.shape} != {u2.shape}")
            if gc.shape != uc.shape:
                sys.exit(f"{stem}: {fused_mid} counts shape mismatch {gc.shape} != {uc.shape}")
            added[f"{stem}.{fused_mid}.weight.in_sum2"] = g2 + u2
            added[f"{stem}.{fused_mid}.weight.counts"] = gc + uc
    merged = dict(tensors)
    merged.update(added)
    n_layers = len({k.split(".")[1] for k in pairs if len(k.split(".")) > 1})
    out_dir = os.path.dirname(os.path.abspath(out)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".imatrix-merge-", suffix=".tmp", dir=out_dir)
    os.close(fd)
    try:
        w = gguf.GGUFWriter(tmp_path, "imatrix")
        w.add_int32("imatrix.version", 2)
        for name, v in merged.items():
            w.add_tensor(name, v, raw_shape=v.shape, raw_dtype=gguf.GGMLQuantizationType.F32)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        os.replace(tmp_path, out)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    print(f"{out}: {len(tensors)} carried, {len(added)} fused gate_up entries for {n_layers} layers")


if __name__ == "__main__":
    main()
