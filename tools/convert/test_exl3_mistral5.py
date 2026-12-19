"""Tests for exl3_mistral5.py: a synthetic mini Mistral 5 release is converted to a base pack (convert.py --checkpoint),
then a synthetic EXL3 checkpoint of its routed experts (the MoE layers and the MTP block's, gateless w1 / w2) is converted
with convert.py --sections-from BASE --exl3 DIR; the experts' blobs, the layout, the copied sections and the refusals are
checked.

    python3 -m unittest discover -s tools/convert -p 'test_exl3_mistral5.py'"""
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

import exl3 as X  # noqa: E402
import exl3_mistral5 as M5  # noqa: E402
import test_checkpoint_mistral5 as T  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex, write_safetensors  # noqa: E402

LAT, FF = 128, 256          # whole 128-value Hadamard blocks
K2 = [(6, 8), (4, 4), (6, 6)]   # half-bits (up, down) of the two MoE layers and the MTP block's


def base_params() -> dict:
    prm = T.params()
    prm["moe"] = {**prm["moe"], "expert_latent_dim": LAT, "expert_hidden_dim": FF}
    return prm


def exl3_config(prm: dict) -> dict:
    moe = prm["moe"]
    return {"text_config": {"hybrid_layer_pattern": prm["hybrid_layer_pattern"], "hidden_size": prm["dim"],
                            "vocab_size": prm["vocab_size"], "num_attention_heads": prm["n_heads"],
                            "moe_num_experts": moe["num_experts"], "moe_num_experts_per_tok": moe["num_experts_per_tok"],
                            "moe_expert_hidden_dim": moe["expert_hidden_dim"], "moe_expert_latent_dim": moe["expert_latent_dim"],
                            "squared_relu_tanh_clamp_scale": prm["squared_relu_tanh_clamp_scale"],
                            "ffn_type": "squared_relu", "mtp_num_hidden_layers": 1, "mtp_is_moe": True},
            "quantization_config": {"quant_method": "exl3", "bits": 3.12, "codebook": "mul1", "mtp_bits": 3}}


def make_exl3(d: pathlib.Path, prm: dict, k2=K2, drop=(), extra=None, config=None, mtp=True, svh_value=None):
    """The EXL3 checkpoint's expert tensors; returns (layer prefix -> expert -> role -> (trellis, suh, svh))."""
    rng = np.random.default_rng(3)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(config or exl3_config(prm)))
    prefixes = [f"model.language_model.layers.{L}.ffn.experts." for L in M5.moe_decoder_layers(prm["hybrid_layer_pattern"])]
    if mtp:
        prefixes.append("mtp.layers.0.ffn.experts.")
    t, arrays = {}, {}
    for li, pre in enumerate(prefixes):
        for e in range(prm["moe"]["num_experts"]):
            for r, (k, n), kk in (("w1", (LAT, FF), k2[li][0]), ("w2", (FF, LAT), k2[li][1])):
                p = f"{pre}{e}.{r}."
                tr = rng.integers(0, 65536, size=(k // 16, n // 16, 8 * kk), dtype=np.uint16)
                suh = (rng.standard_normal(k) * 0.02).astype("<f2")
                svh = rng.standard_normal(n).astype("<f2")
                if svh_value is not None and (li, e, r) == svh_value[0]:
                    svh[1] = svh_value[1]
                arrays[(li, e, r)] = (tr, suh, svh)
                t[p + "trellis"] = ("I16", tr.shape, tr.tobytes())
                t[p + "suh"] = ("F16", suh.shape, suh.tobytes())
                t[p + "svh"] = ("F16", svh.shape, svh.tobytes())
                t[p + "mul1"] = ("I32", (), np.array(X.MUL1_MULT, dtype="<u4").tobytes())
    t["model.language_model.layers.0.mixer.q_proj.suh"] = ("F16", (4,), np.zeros(4, "<f2").tobytes())   # not read
    for k in drop:
        del t[k]
    t.update(extra or {})
    names = list(t)
    half = len(names) // 2
    write_safetensors(d / "model-00001-of-00002.safetensors", {k: t[k] for k in names[:half]})
    write_safetensors(d / "model-00002-of-00002.safetensors", {k: t[k] for k in names[half:]})
    return arrays


def convert(base: pathlib.Path, ck: pathlib.Path, out: pathlib.Path, *extra: str):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--sections-from", str(base), "--exl3", str(ck),
                           "--out", str(out), "--workers", "2", *extra], capture_output=True, text=True, check=False)


def blob_of(arrays, li, e) -> bytes:
    tr, vec = [], []
    for r in M5.ROLES:
        t, suh, svh = arrays[(li, e, r)]
        tr.append(np.ascontiguousarray(t.transpose(1, 0, 2)).tobytes())
        vec += [suh.tobytes(), svh.tobytes()]
    return b"".join(tr + vec)


class DecoderLayers(unittest.TestCase):
    def test_a_decoder_layer_is_a_mixer(self):
        self.assertEqual(M5.moe_decoder_layers("M*EME-"), [1, 2])
        real = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        self.assertEqual(M5.moe_decoder_layers(real), [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24,
                                                       25, 27, 28, 29, 30, 32, 33, 34, 36, 37])


@needs_regex
class Mistral5Exl3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        root = pathlib.Path(cls.td.name)
        cls.prm = base_params()
        T.make_release(root / "release", np.random.default_rng(5), cls.prm)
        cls.base = root / "base.basalt"
        p = T.convert(root / "release", cls.base)
        assert p.returncode == 0, p.stderr
        cls.ck = root / "exl3"
        cls.arrays = make_exl3(cls.ck, cls.prm)
        cls.out = root / "exl3.basalt"
        cls.proc = convert(cls.base, cls.ck, cls.out)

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

    def test_converts(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)

    def test_layout_and_blobs(self):
        pack = ModelFile(str(self.out))
        lines = [x for x in pack.read("experts.layout").decode().splitlines() if not x.startswith("#")]
        self.assertTrue(pack.read("experts.layout").decode().startswith("# experts v6:"))
        n_exp = self.prm["moe"]["num_experts"]
        off = 0
        for li, (line, (u, d)) in enumerate(zip(lines, K2)):
            blob = LAT * FF * u // 16 + FF * LAT * d // 16 + 4 * (LAT + FF)
            self.assertEqual(line, f"{li} {160 + u} {160 + d} {off} {blob}")
            for e in range(n_exp):
                got = pack.read("experts")[off + e * blob:off + (e + 1) * blob]
                self.assertEqual(got, blob_of(self.arrays, li, e), f"layer {li} expert {e}")
            off += blob * n_exp
        self.assertEqual(len(lines), 3)
        self.assertEqual(pack.section("experts")[1], off)

    def test_every_other_section_is_the_bases(self):
        base, pack = ModelFile(str(self.base)), ModelFile(str(self.out))
        self.assertEqual(pack.names(), base.names())
        for n in base.names():
            if n not in M5.COPIED_NOT:
                self.assertEqual(pack.sections[n][2], base.sections[n][2], n)
                self.assertEqual(pack.read(n), base.read(n), n)

    def test_meta(self):
        base = json.loads(ModelFile(str(self.base)).read("meta"))
        meta = json.loads(ModelFile(str(self.out)).read("meta"))
        self.assertEqual(meta["arch"], "mistral5")
        self.assertEqual((meta["gguf_kv"], meta["tensors"]), (base["gguf_kv"], base["tensors"]))
        self.assertNotIn("checkpoint", meta)
        self.assertEqual(meta["exl3"]["experts"]["bits_per_weight_up/down"], {"3/4": [0], "2/2": [1], "3/3": [2]})
        self.assertEqual([s["path"] for s in meta["sources"]],
                         ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
        self.assertIn("EXL3-3.12bpw", meta["name"])

    def test_refuses_a_missing_tensor(self):
        d = self.tmp()
        make_exl3(d / "ck", self.prm, drop=("mtp.layers.0.ffn.experts.1.w2.svh",))
        self.refused(convert(self.base, d / "ck", d / "o.basalt"), "the checkpoint has no mtp.layers.0.ffn.experts.1.w2.svh")

    def test_refuses_no_mtp_experts_when_the_base_has_them(self):
        d = self.tmp()
        make_exl3(d / "ck", self.prm, mtp=False)
        self.refused(convert(self.base, d / "ck", d / "o.basalt"), "the checkpoint has no mtp.layers.0.ffn.experts.0.w1.")

    def test_refuses_two_bitrates_in_a_layer(self):
        d = self.tmp()
        tr = np.zeros((LAT // 16, FF // 16, 8 * 6), np.uint16)
        make_exl3(d / "ck", self.prm, extra={"model.language_model.layers.2.ffn.experts.3.w1.trellis":
                                             ("I16", tr.shape, tr.tobytes())})
        self.refused(convert(self.base, d / "ck", d / "o.basalt"), "one bitrate per layer is required")

    def test_refuses_an_unexpected_expert_tensor(self):
        d = self.tmp()
        extra = {"model.language_model.layers.0.ffn.experts.0.w1.suh": ("F16", (LAT,), np.zeros(LAT, "<f2").tobytes()),
                 "model.language_model.layers.1.ffn.experts.9.w3.suh": ("F16", (LAT,), np.zeros(LAT, "<f2").tobytes())}
        for k, v in extra.items():
            make_exl3(d / k, self.prm, extra={k: v})
            self.refused(convert(self.base, d / k, d / "o.basalt"), f"unexpected expert tensor {k}")

    def test_refuses_another_model(self):
        d = self.tmp()
        cfg = exl3_config(self.prm)
        cfg["text_config"]["moe_num_experts_per_tok"] = 3
        make_exl3(d / "ck", self.prm, config=cfg)
        self.refused(convert(self.base, d / "ck", d / "o.basalt"), "mistral5.expert_used_count is 3")

    def test_refuses_a_scale_past_fp16(self):
        d = self.tmp()
        make_exl3(d / "ck", self.prm, svh_value=((1, 2, "w2"), 60000.0))
        self.refused(convert(self.base, d / "ck", d / "o.basalt"), "layer 1 expert 2 down (w2)")

    def test_refuses_options_that_do_not_apply(self):
        d = self.tmp()
        for opt in ("--dense-q8-0", "--ngram-from-base"):
            self.refused(convert(self.base, self.ck, d / "o.basalt", opt), "a mistral5 BASE keeps its own")
        self.assertFalse((d / "o.basalt").exists())

    def test_refuses_a_corrupt_base(self):
        d = self.tmp()
        bad = d / "base.basalt"
        shutil.copy(self.base, bad)
        off, size = ModelFile(str(bad)).section("gguf")
        with open(bad, "r+b") as f:
            f.seek(off + size // 2)
            b = f.read(1)
            f.seek(off + size // 2)
            f.write(bytes([b[0] ^ 1]))
        self.refused(convert(bad, self.ck, d / "o.basalt"), "section gguf: the copy's SHA-256 differs")
        self.assertFalse((d / "o.basalt").exists())
        self.assertFalse((d / "o.basalt.partial").exists())


if __name__ == "__main__":
    unittest.main()
