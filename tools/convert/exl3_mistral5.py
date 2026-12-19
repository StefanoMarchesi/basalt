"""A mistral5 pack whose routed experts come from an EXL3 checkpoint of Mistral 5 Nano (ExLlamaV3's safetensors), for
tools/convert/convert.py --sections-from BASE.basalt --exl3 DIR when BASE is a mistral5 pack.

  experts          per MoE layer (the MTP block's last), n_expert blobs of
                   [up trellis | down trellis | suh_u svh_u suh_d svh_d]: no gate; the trellis words as stored, tiles
                   reordered output-major (exl3_checkpoint.py), the four fp16 vectors unchanged
  experts.layout   v6: one `layer gu_type d_type offset blob_bytes` line per expert layer, the types 160 + 2 K
  meta             BASE's, with the checkpoint as the experts' source
  everything else  BASE's sections byte for byte (the gguf tensors, tokenizer and vision stay BASE's forms)

The checkpoint names the experts by its decoder layer (one per mixer of the layer pattern):
model.language_model.layers.{L}.ffn.experts.{E}.w1 (up, latent -> hidden) and .w2 (down, hidden -> latent), and the MTP
block's mtp.layers.0.ffn.experts.{E}.w1 / w2.  Every expert of a layer must share the up bitrate and the down bitrate.
Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import re
import time
from pathlib import Path

import exl3_checkpoint as E
import model_sections as S
from convert_job import Job, die, fingerprint
from model_file import ModelFile, ModelWriter

ARCH = "mistral5"
ROLES = ("w1", "w2")   # up, down
EXPERT = re.compile(r"(?:model\.language_model\.layers\.(\d+)|mtp\.layers\.(\d+))\.ffn\.experts\.(\d+)\.(\w+)\.(\w+)")
COPIED_NOT = ("experts", "experts.layout", "meta")


def moe_decoder_layers(pattern: str) -> list[int]:
    """The checkpoint's decoder layer of each MoE layer: a decoder layer is a mixer (M or *), MoE when E follows it."""
    out, mixer = [], 0
    for i, c in enumerate(pattern):
        if c in "M*":
            if i + 1 < len(pattern) and pattern[i + 1] == "E":
                out.append(mixer)
            mixer += 1
    return out


def check_base(ck: E.Exl3Checkpoint, kv: dict) -> None:
    """The checkpoint's config.json must say what BASE's metadata says on every key the pack is run with: the pack
    keeps BASE's metadata whole."""
    tc = ck.text
    try:
        want = {"layer_pattern": tc["hybrid_layer_pattern"], "embedding_length": int(tc["hidden_size"]),
                "vocab_size": int(tc["vocab_size"]), "attention.head_count": int(tc["num_attention_heads"]),
                "expert_count": int(tc["moe_num_experts"]), "expert_used_count": int(tc["moe_num_experts_per_tok"]),
                "expert_feed_forward_length": int(tc["moe_expert_hidden_dim"]),
                "expert_latent_length": int(tc["moe_expert_latent_dim"]),
                "activation_clamp": float(tc["squared_relu_tanh_clamp_scale"])}
    except (KeyError, TypeError, ValueError) as err:
        raise S.ConvertError(f"{ck.dir / 'config.json'}: cannot read the settings to check the base pack against: "
                             f"{err!r}") from None
    if tc.get("ffn_type") != "squared_relu":
        raise S.ConvertError(f"{ck.dir / 'config.json'}: ffn_type is {tc.get('ffn_type')!r}, expected 'squared_relu'")
    for k, v in want.items():
        if kv.get(f"{ARCH}.{k}") != v:
            raise S.ConvertError(f"{ARCH}.{k} is {v!r} in the checkpoint's config.json and {kv.get(f'{ARCH}.{k}')!r} "
                                 "in the base pack; it is not a pack of this model")


class Experts:
    """The `experts` section of a mistral5 EXL3 checkpoint and its `experts.layout`; `mtp`: BASE has the MTP block's
    expert layer, so the checkpoint must have it too."""

    def __init__(self, ck: E.Exl3Checkpoint, mtp: bool):
        tc = ck.text
        self.n_expert = int(tc["moe_num_experts"])
        lat, ff = int(tc["moe_expert_latent_dim"]), int(tc["moe_expert_hidden_dim"])
        if lat % 128 or ff % 128:
            raise S.ConvertError(f"expert widths {lat} x {ff} are not whole 128-value Hadamard blocks")
        self.lat, self.ff = lat, ff
        decoder = moe_decoder_layers(tc["hybrid_layer_pattern"])
        self.prefixes = [f"model.language_model.layers.{L}.ffn.experts." for L in decoder]
        if mtp:
            self.prefixes.append("mtp.layers.0.ffn.experts.")
        known = set(self.prefixes)
        for k in ck.t:
            if ".ffn.experts." not in k:
                continue
            m = EXPERT.fullmatch(k)
            if (not m or k[:k.index(".ffn.experts.") + len(".ffn.experts.")] not in known
                    or int(m.group(3)) >= self.n_expert or m.group(4) not in ROLES or m.group(5) not in E.PARTS):
                raise S.ConvertError(f"unexpected expert tensor {k} (the pack has {len(self.prefixes)} expert layers of "
                                     f"{self.n_expert} experts, w1 / w2 as mul1 trellis, suh and svh"
                                     + ("" if mtp else "; the base pack has no MTP expert layer") + ")")
        dims = {"w1": (lat, ff), "w2": (ff, lat)}   # inputs, outputs
        self.vec_bytes = 4 * (lat + ff)
        self.entries, self.layout, self.k2 = [], [], []
        offset = 0
        for l, pre in enumerate(self.prefixes):
            layer, k2s = [], None
            for e in range(self.n_expert):
                ex, got = [], []
                for r in ROLES:
                    p = f"{pre}{e}.{r}."
                    k, n = dims[r]
                    for part in E.PARTS:
                        if p + part not in ck.t:
                            raise S.ConvertError(f"the checkpoint has no {p}{part}" + (
                                " (only the mul1 codebook is read)" if part == "mul1" else ""))
                    tp, to, tdt, tshape, _ = ck.t[p + "trellis"]
                    if tdt != "I16" or len(tshape) != 3 or tshape[:2] != [k // 16, n // 16]:
                        raise S.ConvertError(f"{p}trellis is {tdt} {tshape}, expected I16 [{k // 16}, {n // 16}, 16 K]")
                    try:
                        got.append(E.X.k2_of_words(tshape[2]))
                    except E.X.Exl3Error as err:
                        raise S.ConvertError(f"{p}trellis: {err}") from None
                    vs = []
                    for part, n_v in (("suh", k), ("svh", n)):
                        vp, vo, vdt, vshape, _ = ck.t[p + part]
                        if vdt != "F16" or vshape != [n_v]:
                            raise S.ConvertError(f"{p}{part} is {vdt} {vshape}, expected F16 [{n_v}]")
                        vs.append((vp, vo, n_v))
                    ex.append(((tp, to, tshape), vs[0], vs[1]))
                if k2s is None:
                    k2s = tuple(got)
                elif k2s != tuple(got):
                    raise S.ConvertError(f"expert layer {l} ({pre}): expert {e} is {got[0] / 2} / {got[1] / 2} bpw "
                                         f"(up / down), expert 0 {k2s[0] / 2} / {k2s[1] / 2}; one bitrate per layer is "
                                         "required")
                layer.append(ex)
            blob = lat * ff * k2s[0] // 16 + ff * lat * k2s[1] // 16 + self.vec_bytes
            self.entries.append(layer)
            self.k2.append(k2s)
            self.layout.append((l, E.TYPE_BASE + k2s[0], E.TYPE_BASE + k2s[1], offset, blob))
            offset += blob * self.n_expert
        self.total = offset
        E.check_range(self.entries, ("up (w1)", "down (w2)"))

    def layout_text(self) -> bytes:
        head = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {self.n_expert}, total {self.total}; "
                "blob [up | down | suh_u svh_u suh_d svh_d], no gate; EXL3 mul1, type 160 + 2 K)\n")
        return (head + "".join("%d %d %d %d %d\n" % x for x in self.layout)).encode("utf-8")

    def chunks(self, pool, group: int = 32, depth: int = 32):
        jobs = (layer[s:s + group] for layer in self.entries for s in range(0, self.n_expert, group))
        for b in S.bounded_imap(pool, E._expert_job, jobs, depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b

    def bitrates(self) -> dict:
        """bits per weight (up/down) -> expert layers, for the pack's metadata."""
        out = {}
        for l, (u, d) in enumerate(self.k2):
            out.setdefault(f"{u / 2:g}/{d / 2:g}", []).append(l)
        return out


def build(a, base: ModelFile, base_meta: dict) -> None:
    """The pack: BASE with its experts, experts.layout and meta replaced (convert.py --sections-from --exl3)."""
    out, src = Path(a.out), Path(a.sections_from)
    if a.dense_q8_0 or a.ngram_from_base or a.chat_template:
        die("a mistral5 BASE keeps its own dense tensors, tokenizer and chat template: --exl3 takes only "
            "--sections-from, --out, --name, --workers and --force with it")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    kv = dict(base_meta.get("gguf_kv", {}))
    old = [x for x in base.read("experts.layout").decode("utf-8").splitlines() if x.strip() and not x.startswith("#")]
    n_moe = kv.get(f"{ARCH}.layer_pattern", "").count("E")
    mtp = len(old) == n_moe + 1
    try:
        ck = E.Exl3Checkpoint(a.exl3)
        check_base(ck, kv)
        if len(old) not in (n_moe, n_moe + 1):
            raise S.ConvertError(f"{src} lists {len(old)} expert layers for {n_moe} MoE layers")
        experts = Experts(ck, mtp)
    except S.ConvertError as e:
        die(str(e))
    partial = Path(str(out) + ".partial")
    partial.unlink(missing_ok=True)
    w = ModelWriter(str(partial))
    job = Job(w)
    copied = [n for n in base.names() if n not in COPIED_NOT]
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for name in base.names():
                if name == "experts":
                    job.chunks("experts", experts.chunks(pool))
                    job.bytes("experts.layout", experts.layout_text())
                elif name not in COPIED_NOT:
                    off, size = base.section(name)
                    job.file(name, src, off, size)
            if w.entries[[e[0] for e in w.entries].index("experts")][2] != experts.total:
                die("the experts section is not the size its layout says")
            for name, _, _, digest in w.entries:
                if name in copied and digest != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            meta = {k: v for k, v in base_meta.items() if k not in ("checkpoint", "exl3", "sections_from")}
            if a.name:
                kv["general.name"] = a.name
            meta["gguf_kv"] = kv
            meta["name"] = a.name or f"{base_meta.get('name') or kv.get('general.name') or ARCH}, EXL3-" \
                                     f"{ck.quant.get('bits', '?')}bpw experts"
            meta["sources"] = [{"path": p.name, "size": p.stat().st_size,
                                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards]
            meta["exl3"] = {
                "dir": Path(a.exl3).name,
                "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                "quantization_config": {k: v for k, v in ck.quant.items() if not isinstance(v, (dict, list))},
                "experts": {"format": "exl3 mul1, gateless", "source": "w1 (up) / w2 (down): trellis (int16 tiles), "
                            "suh, svh (fp16)", "repack": "trellis words unchanged, tiles reordered output-major; "
                            "vectors unchanged", "bits_per_weight_up/down": experts.bitrates()},
                "sections_from": {"path": src.name, "size": src.stat().st_size,
                                  "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src),
                                  "copied": copied + ["gguf_kv", "tensors"]}}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    os.replace(partial, out)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
