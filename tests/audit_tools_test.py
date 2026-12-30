#!/usr/bin/env python3
"""Offline unit tests for repository audit scripts, ops/deploy configs, and tools/pad_tp.py."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AuditToolsTest(unittest.TestCase):
    def test_gpu_kernel_audit_rule4_catches_vector_and_ptr_float_sort(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp) / "libr4d"
            kdir.mkdir()
            (kdir / "cases.hip").write_text(
                "#include <algorithm>\n#include <vector>\n"
                "void bad_vec() {\n"
                "    std::vector<float> vals = {1.0f, 2.0f};\n"
                "    std::sort(vals.begin(), vals.end());\n"
                "}\n"
                "void bad_ptr(float* buf, int n) {\n"
                "    std::sort(buf, buf + n);\n"
                "}\n"
                "void ok_double() {\n"
                "    std::vector<double> d = {1.0, 2.0};\n"
                "    std::sort(d.begin(), d.end());\n"
                "}\n"
                "void ok_cmp() {\n"
                "    std::vector<float> vals = {1.0f, 2.0f};\n"
                "    std::sort(vals.begin(), vals.end(), [](float a, float b) { return a < b; });\n"
                "}\n"
            )
            r = subprocess.run(
                [sys.executable, str(ROOT / "tests" / "gpu_kernel_audit.py"), tmp],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            out = r.stdout + r.stderr
            self.assertIn("`vals`", out)
            self.assertIn("`buf`", out)
            self.assertNotIn("`d`", out)
            # Only the two 2-arg float sorts should fail (not ok_cmp).
            self.assertEqual(out.count("2-arg std::sort on float container"), 2, out)

    def test_chain_scalar_audit_compile_failure_and_unique_paths(self):
        csa = _load_module("chain_scalar_audit", ROOT / "tests" / "chain_scalar_audit.py")
        with tempfile.TemporaryDirectory() as tmp:
            p1 = csa.asm_path(tmp, "/repo/libr4d/foo.hip")
            p2 = csa.asm_path(tmp, "/repo/core/device/foo.hip")
            self.assertNotEqual(p1, p2)

            bd = Path(tmp) / "build"
            out = Path(tmp) / "out"
            src = Path(tmp) / "libr4d" / "broken.hip"
            bd.mkdir()
            src.parent.mkdir()
            src.write_text("// stub\n")
            cc = [{"directory": str(bd), "file": str(src), "command": "/bin/false -c " + str(src)}]
            (bd / "compile_commands.json").write_text(json.dumps(cc))
            r = subprocess.run(
                [sys.executable, str(ROOT / "tests" / "chain_scalar_audit.py"),
                 str(bd), str(out), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("failed to compile", r.stderr)

    def test_page_rules_jsx_and_independent_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "dashboard" / "src" / "pages" / "performance.tsx"
            bits = Path(tmp) / "dashboard" / "src" / "components" / "bits.tsx"
            page.parent.mkdir(parents=True)
            bits.parent.mkdir(parents=True)
            clean_page = (
                'const step = { id: "step", lines: [] };\n'
                'const prefill = { id: "prefill", x: col("prefill"), y: one("prefill") };\n'
                'export const Tile = ({ v }: { v: string }) => <span>{v}</span>;\n'
            )
            page.write_text(clean_page)
            bits.write_text('export const Bit = ({ v }: { v: string }) => <span>{v}</span>;\n')

            ok = subprocess.run(
                ["sh", str(ROOT / "tests" / "page_rules.sh"), tmp],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

            page.write_text(
                clean_page
                + 'export const Bad1 = ({ v }: { v: string }) => <span className="truncate">{v}</span>;\n'
                + 'export const Bad2 = () => <div className="min-h-4 truncate">d</div>;\n'
            )
            bad = subprocess.run(
                ["sh", str(ROOT / "tests" / "page_rules.sh"), tmp],
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad.returncode, 1, bad.stdout + bad.stderr)
            self.assertIn("truncates the headline figure", bad.stdout)
            self.assertIn("truncates its detail line", bad.stdout)

    def test_expert_stats_report_emits_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "stats.json"
            out = Path(tmp) / "report.json"
            inp.write_text(json.dumps({
                "format": "radiance-expert-stats/1",
                "model": "tiny",
                "arch": "qwen",
                "tp": 1,
                "final": True,
                "uptime_s": 60.0,
                "n_layers": 1,
                "n_trunk_layers": 1,
                "layer_experts": [4],
                "top_k": [2],
                "tokens": {"prefill": 10, "decode": 0, "mixed": 0, "draft": 0},
                "steps": {"prefill": 1, "decode": 0, "mixed": 0, "draft": 0},
                "selections": {"prefill": [20], "decode": [0], "mixed": [0], "draft": [0]},
                "observed_tokens": {"prefill": [10], "decode": [0], "mixed": [0], "draft": [0]},
                "counts": {
                    "prefill": [[10, 5, 3, 2]],
                    "decode": [[0, 0, 0, 0]],
                    "mixed": [[0, 0, 0, 0]],
                    "draft": [[0, 0, 0, 0]],
                },
            }))
            r = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "expert_stats_report.py"),
                 str(inp), "--json", str(out)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertNotIn("nan", r.stdout.lower())

            def reject_constant(c):
                raise ValueError(f"non-standard JSON constant: {c}")

            parsed = json.loads(out.read_text(), parse_constant=reject_constant)
            self.assertIn("layers", parsed)
            self.assertIsNone(parsed["layers"][0]["tvd"])
            self.assertIsNone(parsed["verdict"]["mean_tvd"])

    def test_stampgaps_handles_degenerate_zero_wall(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "st.csv"
            csv_path.write_text(
                "pass,seq,queue,kernel,ordered,chained,start_ns,end_ns,play,records\n"
                "0,0,0,k0,0,0,100,100,1,2\n"
                "0,1,0,k1,1,0,100,100,1,2\n"
            )
            r = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "stampgaps.py"), str(csv_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_grafana_dashboard_invariants(self):
        dash = json.loads((ROOT / "deploy" / "grafana" / "radiance.json").read_text())
        by_id = {}
        for p in dash.get("panels", []):
            if "id" in p:
                by_id[p["id"]] = p
            for sub in p.get("panels", []):
                if "id" in sub:
                    by_id[sub["id"]] = sub

        # tok/s panels must never SI-scale via "short".
        for pid in (4, 5, 15, 16):
            unit = by_id[pid]["fieldConfig"]["defaults"].get("unit")
            self.assertEqual(unit, "none", f"panel {pid} unit={unit!r}")

        # Prefix cache hit rate uses queries_total denominator with > 0 guard.
        for pid in (8, 37):
            exprs = " ".join(t.get("expr", "") for t in by_id[pid].get("targets", []))
            self.assertIn("vllm:prefix_cache_queries_total", exprs)
            self.assertIn("> 0", exprs)

        # Panel 43 is requests/s, not a percentage.
        self.assertEqual(by_id[43]["fieldConfig"]["defaults"].get("unit"), "ops")
        # Panel 21 uses a single grouped query rather than 16 individual position targets.
        self.assertEqual(len(by_id[21].get("targets", [])), 1)

    def test_unified_128_no_priority_trap(self):
        text = (ROOT / "deploy" / "compose" / "unified-128.radiance.yaml").read_text()
        self.assertNotIn("priority: 10", text)

    def test_pad_tp_plan_tensor_and_tower_exclusion(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        pad_tp = _load_module("pad_tp", ROOT / "tools" / "pad_tp.py")
        qmap = pad_tp.head_map(4, 2, 8, 4)
        kmap = [0, 1, -1, -1]
        kw = dict(
            n_head=4, n_kv=2, n_head2=8, n_kv2=4, hd=16, qmap=qmap, kmap=kmap,
            n_ff=64, n_ff2=96, n_ffe=64, n_ffe2=96,
            gk=2, gv=4, gkd=8, gvd=8, gk2=4, gv2=8,
        )
        cases = [
            ("model.layers.0.self_attn.q_proj.weight", (64, 32), "q"),
            ("model.layers.0.self_attn.q_proj.weight", (128, 32), "q"),
            ("model.layers.0.self_attn.k_proj.weight", (32, 32), "kv"),
            ("model.layers.0.self_attn.v_proj.bias", (32,), "kv"),
            ("model.layers.0.self_attn.o_proj.weight", (32, 64), "o"),
            ("model.layers.0.mlp.gate_proj.weight", (64, 32), "ff"),
            ("model.layers.0.mlp.down_proj.weight", (32, 64), "ff"),
            ("model.layers.0.experts.gate_up_proj", (4, 128, 32), "moe_gu"),
            ("model.layers.0.experts.down_proj", (4, 32, 64), "moe_d"),
            ("model.layers.0.moe.experts.0.gate_proj.weight", (64, 32), "moe_gu"),
            ("model.layers.0.moe.experts.0.down_proj.weight", (32, 64), "moe_d"),
            ("model.layers.0.moe.experts.0.down_proj.weight_scale_inv", (32, 2), "moe_d"),
            ("model.layers.0.linear_attn.in_proj_qkvz.weight", (96, 32), "gdn"),
            ("model.layers.0.linear_attn.in_proj_qkv.weight", (64, 32), "gdn"),
            ("model.layers.0.linear_attn.in_proj_z.weight", (32, 32), "gdn"),
            ("model.layers.0.linear_attn.in_proj_ba.weight", (8, 32), "gdn"),
            ("model.layers.0.linear_attn.in_proj_a.weight", (4, 32), "gdn"),
            ("model.layers.0.linear_attn.conv1d.weight", (64, 1, 4), "gdn"),
            ("model.layers.0.linear_attn.A_log", (4,), "gdn"),
            ("model.layers.0.linear_attn.out_proj.weight", (32, 32), "gdn"),
        ]
        for name, src_shape, want_kind in cases:
            kind, out_shape, tf = pad_tp.plan_tensor(name, src_shape, **kw)
            self.assertEqual(kind, want_kind, name)
            self.assertIsNotNone(tf, name)
            actual = tf(np.zeros(src_shape, dtype=np.uint8)).shape
            self.assertEqual(out_shape, actual, f"{name}: planned {out_shape} != actual {actual}")

        # Vision/audio towers and shared_experts scale must not be padded.
        for skip_name, shape in [
            ("model.visual.blocks.0.self_attn.q_proj.weight", (64, 32)),
            ("vision_tower.layers.0.mlp.gate_proj.weight", (64, 32)),
            ("audio_tower.layers.0.self_attn.o_proj.weight", (32, 64)),
            ("model.layers.0.moe.shared_experts.down_proj.weight_scale_inv", (32, 2)),
        ]:
            kind, out_shape, tf = pad_tp.plan_tensor(skip_name, shape, **kw)
            self.assertIsNone(kind, skip_name)
            self.assertIsNone(tf, skip_name)
            self.assertEqual(out_shape, shape, skip_name)

    def test_engram_tables_handles_null_text_config(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        with tempfile.TemporaryDirectory() as tmp:
            rel = Path(tmp) / "rel"
            rel.mkdir()
            (rel / "config.json").write_text(json.dumps({
                "text_config": None,
                "vocab_size": 2,
                "engram_layer_ids": [1],
                "engram_max_ngram_size": 2,
                "engram_n_heads": 2,
                "engram_vocab_size": 5,
                "engram_num_embeddings": [12],
                "engram_compressed_vocab_size": 2,
            }))
            (rel / "tokenizer.json").write_text(json.dumps({
                "model": {"vocab": {"a": 0, "b": 1}},
                "added_tokens": [],
            }))
            out = Path(tmp) / "engram.safetensors"
            r = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "engram_tables.py"), str(rel), str(out)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
