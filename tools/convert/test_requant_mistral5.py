"""Tests for requant_mistral5.py: a synthetic mini Mistral 5 release is converted to a pack (convert.py --checkpoint), then
convert.py --requant-dense-q6k PACK [--dense-iq4-nl] rewrites its MXFP8 projections and its BF16 token embedding; the new
blocks, the tensors and sections left alone, the metadata and the refusals are checked.

    python3 -m unittest discover -s tools/convert -p 'test_requant_mistral5.py'"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_mistral5 as M  # noqa: E402
import requant_mistral5 as R  # noqa: E402
import test_checkpoint_mistral5 as T  # noqa: E402
from ggufq import dequantize  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402


def base_params() -> dict:
    """The mini release with every projection's rows whole 256-value blocks."""
    prm = T.params()
    prm.update({"dim": 256, "hidden_dim": 256})
    prm["moe"] = {**prm["moe"], "expert_hidden_dim": 256}
    prm["gdp"] = {**prm["gdp"], "n_qk_heads": 4, "n_v_heads": 4}
    return prm


def requant(src: pathlib.Path, out: pathlib.Path, *extra: str):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--requant-dense-q6k", str(src), "--out", str(out),
                           "--workers", "2", *extra], capture_output=True, text=True, check=False)


class Mxfp8Values(unittest.TestCase):
    def test_source_ranges(self):
        for name in ("output", "mtp.eh_proj", "token_embd"):
            for off, size in ((-1, 1), (0, -1), (1, 132), (0.5, 1), (None, 132)):
                with self.subTest(name=name, off=off, size=size), self.assertRaisesRegex(R.S.ConvertError, "tensor range"):
                    R.Plan({name: {"type_id": R.MXFP8, "offset": off, "bytes": size}}, "q6_k", 132)

    def test_values_are_the_converters_blocks(self):
        rng = np.random.default_rng(1)
        x = (rng.standard_normal((16, 256)) * 0.03).astype(np.float32)
        raw = M.mxfp8_scaled(x, None)
        v = R.mxfp8_values(np.frombuffer(raw, np.uint8)).reshape(16, 256)
        scales = np.ldexp(np.float32(1), np.frombuffer(raw, np.uint8).reshape(-1, 132)[:, :4].astype(np.int32) - 127)
        self.assertEqual(M.mxfp8_scaled(v, scales.reshape(16, 8).astype(np.float32)), raw)   # exact under the blocks' own scales
        self.assertLess(float(np.abs(v - x).max()), float(np.abs(x).max()) / 16)


@needs_regex
class Mistral5Requant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        root = pathlib.Path(cls.td.name)
        T.make_release(root / "release", np.random.default_rng(5), base_params())
        cls.base = root / "base.basalt"
        p = T.convert(root / "release", cls.base)
        assert p.returncode == 0, p.stderr
        cls.outs = {"q6_k": root / "q6k.basalt", "iq4_nl": root / "iq4nl.basalt"}
        cls.procs = {"q6_k": requant(cls.base, cls.outs["q6_k"]),
                     "iq4_nl": requant(cls.base, cls.outs["iq4_nl"], "--dense-iq4-nl")}

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def tmp(self) -> pathlib.Path:
        d = pathlib.Path(tempfile.mkdtemp(dir=self.td.name))
        self.addCleanup(shutil.rmtree, d, True)
        return d

    def refused(self, proc, text):
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn(text, proc.stderr + proc.stdout)

    def packs(self, form):
        base, out = ModelFile(str(self.base)), ModelFile(str(self.outs[form]))
        return base, json.loads(base.read("meta")), out, json.loads(out.read("meta"))

    @staticmethod
    def form_of(form, name):
        """The form --dense-iq4-nl gives a tensor: IQ4_NL for the listed projections, Q6_K for the others."""
        return form if form == "q6_k" or name.rsplit(".", 1)[-1] in ("gdp_in", "attn_qkv", "idx_q", "ffn_up", "ffn_down",
                                                                     "eh_proj") else "q6_k"

    def test_iq4_nl_keeps_the_writers_q6_k(self):
        _, _, _, om = self.packs("iq4_nl")
        t = om["tensors"]
        self.assertEqual([t[n]["type"] for n in ("blk.0.gdp_in", "blk.1.attn_qkv", "blk.1.idx_q", "blk.5.ffn_up", "mtp.eh_proj")],
                         ["IQ4_NL"] * 5)
        self.assertEqual([t[n]["type"] for n in ("blk.0.gdp_out", "blk.1.attn_out", "blk.1.shexp_up", "blk.1.shexp_down")],
                         ["Q6_K"] * 4)

    def test_converts(self):
        for form, p in self.procs.items():
            self.assertEqual(p.returncode, 0, f"{form}: {p.stderr}")

    def test_other_sections_are_the_packs(self):
        for form in self.outs:
            base, _, out, _ = self.packs(form)
            self.assertEqual(base.names(), out.names())
            for name in base.names():
                if name not in ("gguf", "meta"):
                    self.assertEqual(out.read(name), base.read(name), f"{form}: {name}")
                    self.assertTrue(out.verify(name))
            self.assertTrue(out.verify("gguf"))

    def test_tensor_table(self):
        for form in R.FORMS:
            base, bm, out, om = self.packs(form)
            bt, ot = bm["tensors"], om["tensors"]
            self.assertEqual(sorted(bt), sorted(ot))
            proj = R.targets(bt)
            self.assertIn("blk.0.gdp_in", proj)
            self.assertIn("mtp.eh_proj", proj)
            self.assertNotIn("output", proj)
            want = proj + [R.EMBEDDING]
            bg, og = base.read("gguf"), out.read("gguf")
            spans = []
            for n, e in ot.items():
                self.assertEqual(e["offset"] % M.TENSOR_ALIGN, 0, n)
                self.assertEqual(e["shape"], bt[n]["shape"], n)
                spans.append((e["offset"], e["offset"] + e["bytes"]))
                if n == R.EMBEDDING:
                    K, rows = e["shape"]
                    self.assertEqual((e["type"], e["type_id"], e["how"]), ("Q6_K", 14, "q6_k_from_bf16"))
                    self.assertEqual(e["bytes"], K // 256 * 210 * rows)
                elif n in want:
                    K, rows = e["shape"]
                    f = self.form_of(form, n)
                    type_name, type_id, block, block_bytes = R.FORMS[f][:4]
                    self.assertEqual((e["type"], e["type_id"], e["how"]), (type_name, type_id, f"{f}_from_mxfp8"), n)
                    self.assertEqual(e["bytes"], K // block * block_bytes * rows, n)
                    self.assertEqual(om["dense_requant"]["forms"][n], type_name, n)
                else:
                    self.assertEqual({k: v for k, v in e.items() if k != "offset"},
                                     {k: v for k, v in bt[n].items() if k != "offset"}, n)
                    self.assertEqual(og[e["offset"]:e["offset"] + e["bytes"]],
                                     bg[bt[n]["offset"]:bt[n]["offset"] + bt[n]["bytes"]], n)
            spans.sort()
            for (_, end), (start, _) in zip(spans, spans[1:]):
                self.assertLessEqual(end, start)
            self.assertEqual(ot["output"]["type"], "MXFP8")
            self.assertEqual(ot["blk.1.moe_router"]["type"], "BF16")

    def test_blocks_are_the_codecs_of_the_mxfp8_values(self):
        bound = {"q6_k": 0.03, "iq4_nl": 0.15}
        for form in R.FORMS:
            base, bm, out, om = self.packs(form)
            bg, og = base.read("gguf"), out.read("gguf")
            for n in R.targets(bm["tensors"]):
                f = self.form_of(form, n)
                codec, qtype = R.FORMS[f][4:]
                b, o = bm["tensors"][n], om["tensors"][n]
                x = R.mxfp8_values(np.frombuffer(bg[b["offset"]:b["offset"] + b["bytes"]], np.uint8))
                got = og[o["offset"]:o["offset"] + o["bytes"]]
                self.assertEqual(got, codec(x), f"{form}: {n}")
                y = dequantize(np.frombuffer(got, np.uint8), qtype).reshape(-1)
                rel = float(np.sqrt(np.sum((y - x) ** 2) / np.sum(x ** 2)))
                self.assertLess(rel, bound[f], f"{form}: {n}")
                self.assertAlmostEqual(om["dense_requant"]["relative_rms_distance"][n], rel, places=4)
            b, o = bm["tensors"][R.EMBEDDING], om["tensors"][R.EMBEDDING]   # the embedding: Q6_K of the BF16 values
            x = R._bf16_to_f32(np.frombuffer(bg[b["offset"]:b["offset"] + b["bytes"]], "<u2"))
            got = og[o["offset"]:o["offset"] + o["bytes"]]
            self.assertEqual(got, R.q6_k(x), form)
            y = dequantize(np.frombuffer(got, np.uint8), R.FORMS["q6_k"][5]).reshape(-1)
            self.assertLess(float(np.sqrt(np.sum((y - x) ** 2) / np.sum(x ** 2))), 0.03, form)

    def test_meta_records_the_requantization(self):
        for form in self.outs:
            _, bm, _, om = self.packs(form)
            rec = om["dense_requant"]
            self.assertEqual(rec["to"], R.FORMS[form][0])
            self.assertEqual(rec["from"]["path"], self.base.name)
            self.assertEqual(rec["tensors"], R.targets(bm["tensors"]))
            self.assertEqual(rec["kept_mxfp8"], ["output"])
            self.assertEqual(rec["embedding"]["to"], "Q6_K")
            self.assertIn(R.EMBEDDING, rec["relative_rms_distance"])
            self.assertEqual(om["gguf_kv"], bm["gguf_kv"])
            self.assertTrue(om["name"].endswith(f"{R.FORMS[form][0]} projections, Q6_K embedding"))

    def test_refusals(self):
        d = self.tmp()
        self.refused(requant(self.outs["q6_k"], d / "again.basalt"), "has no MXFP8 projection to requantize")
        self.refused(requant(self.base, self.outs["q6_k"]), "exists (use --force to overwrite)")
        self.refused(requant(self.base, d / "ck.basalt", "--checkpoint", str(d)), "requantized from its own MXFP8 values")
        p = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(d), "--out", str(d / "x.basalt"),
                            "--dense-iq4-nl"], capture_output=True, text=True, check=False)
        self.refused(p, "--dense-iq4-nl goes with --requant-dense-q6k")


if __name__ == "__main__":
    unittest.main()
