"""A mistral5 pack with its MXFP8 projections and its token embedding requantized, for tools/convert/convert.py
--requant-dense-q6k PACK.basalt [--dense-iq4-nl] --out OUT.basalt when PACK is a mistral5 pack.

  gguf             PACK's tensors; every MXFP8 projection but the output head rewritten as Q6_K (type 14, 210 bytes per
                   256 values), rounded from the MXFP8 values (E4M3 code times its power-of-two scale, exact in
                   float32): a second rounding of those tensors.  With --dense-iq4-nl the DeltaProduct's in, the
                   attention's qkv, the indexer's queries, the dense MLPs and the MTP input are IQ4_NL (type 20, 18
                   bytes per 32 values); the DeltaProduct's out, the shared experts and the attention's out stay Q6_K.
                   Both are plain nearest rounding: no calibration data is read.  The BF16 token embedding is
                   rewritten as Q6_K, one rounding from BF16.  A row stays a row of
                   whole blocks, as the decode products and the embedding's gather read it.
  meta             PACK's, the tensor table updated, with a dense_requant record (the source pack, the forms, each
                   tensor's relative RMS distance from the values it was rounded from)
  everything else  PACK's sections byte for byte (the experts, their layout, the tokenizer)

The output head stays MXFP8: the engine gathers the draft head's rows from its blocks and packs their 2-bit copy from them.
The other BF16 and the F32 tensors (routers, latent projections, decay and beta projections, the indexer's keys, norms, the
vision tower) stay as they are.  Needs numpy.
"""
from __future__ import annotations

import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

import model_sections as S
from convert_job import Job, die, fingerprint
from ggufq import GGMLQuantizationType, dequantize
from model_file import TENSOR_ALIGN, ModelFile, Stream
from quant_codecs import _bf16_to_f32, fp8_e4m3_table, iq4_nl, q6_k

ARCH = "mistral5"
MXFP8, BF16 = 46, 30
EMBEDDING = "token_embd"           # BF16 rows, rewritten as Q6_K whatever the projections' form
# --dense-iq4-nl: the projections that take IQ4_NL, by the tensor name's last part; the others stay Q6_K
IQ4_NL_ROLES = ("gdp_in", "attn_qkv", "idx_q", "ffn_up", "ffn_down", "eh_proj")
KEPT = ("output",)                 # the head: the draft head's rows and their 2-bit copy are made from its MXFP8 blocks
VALUES_PER_JOB = 1 << 22
# form -> (type name, type id, values a block, bytes a block, the codec, gguf-py's type for reading it back)
FORMS = {"q6_k": ("Q6_K", 14, 256, 210, q6_k, GGMLQuantizationType.Q6_K),
         "iq4_nl": ("IQ4_NL", 20, 32, 18, iq4_nl, GGMLQuantizationType.IQ4_NL)}
_E4M3 = fp8_e4m3_table()


def mxfp8_values(raw: np.ndarray) -> np.ndarray:
    """The float32 values of MXFP8 blocks (type 46: four UE8M0 scales, then 128 E4M3 codes, per 128 values)."""
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 132)
    scale = np.ldexp(np.float32(1.0), b[:, :4].astype(np.int32) - 127).astype(np.float32)
    return (_E4M3[b[:, 4:]].reshape(-1, 4, 32) * scale[:, :, None]).reshape(-1)


def targets(tensors: dict) -> list[str]:
    """The projections a requantization rewrites: the MXFP8 tensors of the gguf section, the head left out."""
    return sorted(n for n, t in tensors.items() if t.get("type_id") == MXFP8 and n not in KEPT)


def source_values(pack: str, off: int, K: int, row0: int, rows: int, type_id: int) -> np.ndarray:
    """Rows [row0, row0 + rows) of an MXFP8 or BF16 tensor of K values a row, as float32."""
    if type_id == BF16:
        return _bf16_to_f32(np.fromfile(pack, dtype="<u2", count=rows * K, offset=off + row0 * K * 2))
    row_b = K // 128 * 132
    return mxfp8_values(np.fromfile(pack, dtype=np.uint8, count=rows * row_b, offset=off + row0 * row_b))


def nbytes(info: dict, form: str) -> int:
    _, _, block, block_bytes, _, _ = FORMS[form]
    return info["shape"][0] // block * block_bytes * info["shape"][1]


def _job(args):
    """One row range of a tensor: its new blocks, and the squared distance and squared size of its values."""
    pack, off, K, row0, rows, type_id, form = args
    x = source_values(pack, off, K, row0, rows, type_id)
    if not np.isfinite(x).all():
        return f"a non-finite value in rows {row0}..{row0 + rows}"
    _, _, _, _, codec, qtype = FORMS[form]
    blob = codec(x)
    y = dequantize(np.frombuffer(blob, dtype=np.uint8), qtype).reshape(-1)
    return blob, float(np.sum((y.astype(np.float64) - x) ** 2)), float(np.sum(x.astype(np.float64) ** 2))


class Plan:
    """The rewritten tensors of a pack and what each costs."""

    def __init__(self, tensors: dict, form: str, gguf_bytes: int):
        # Copied tensors and rewritten rows both read ranges relative to this section.
        for name, info in tensors.items():
            off, size = info.get("offset"), info.get("bytes")
            if type(off) is not int or type(size) is not int or off < 0 or size < 0 or off + size > gguf_bytes:
                raise S.ConvertError(f"{name}: invalid tensor range in the gguf section")
        # tensor -> its new form
        self.form = {n: form if form == "q6_k" or n.rsplit(".", 1)[-1] in IQ4_NL_ROLES else "q6_k" for n in targets(tensors)}
        for n in self.form:
            K = tensors[n]["shape"][0]
            if K % 256 or tensors[n]["bytes"] != K // 128 * 132 * tensors[n]["shape"][1]:
                raise S.ConvertError(f"{n}: not MXFP8 rows of a multiple of 256 values")
        e = tensors.get(EMBEDDING)
        if self.form and e is not None and e.get("type_id") == BF16:
            if e["shape"][0] % 256 or e["bytes"] != 2 * e["shape"][0] * e["shape"][1]:
                raise S.ConvertError(f"{EMBEDDING}: not BF16 rows of a multiple of 256 values")
            self.form[EMBEDDING] = "q6_k"
        self.names = sorted(self.form)
        self.rel_rms = {}

    def chunks(self, name: str, info: dict, pack: str, gguf_off: int, pool, depth: int = 16):
        K, n_rows = info["shape"]
        step = max(1, VALUES_PER_JOB // K)
        jobs = ((pack, gguf_off + info["offset"], K, r, min(step, n_rows - r), info["type_id"], self.form[name])
                for r in range(0, n_rows, step))
        err = ref = 0.0
        for res in S.bounded_imap(pool, _job, jobs, depth):
            if isinstance(res, str):
                raise S.ConvertError(f"{name}: {res}")
            err, ref = err + res[1], ref + res[2]
            yield res[0]
        self.rel_rms[name] = (err / ref) ** 0.5 if ref > 0 else 0.0


def build(a, base: ModelFile, base_meta: dict) -> None:
    """PACK with its MXFP8 projections in `form`; every other section and tensor is copied byte for byte."""
    out, src = Path(a.out), Path(a.requant_dense_q6k)
    form = "iq4_nl" if a.dense_iq4_nl else "q6_k"
    type_name = FORMS[form][0]
    if a.checkpoint:
        die("a mistral5 pack is requantized from its own MXFP8 values: --requant-dense-q6k takes only --dense-iq4-nl, "
            "--out, --workers and --force with it")
    tensors = base_meta["tensors"]
    gguf_off, gguf_bytes = base.section("gguf")
    try:
        plan = Plan(tensors, form, gguf_bytes)
    except S.ConvertError as e:
        die(str(e))
    if not plan.names:
        die(f"{src} has no MXFP8 projection to requantize")
    proj = [n for n in plan.names if n != EMBEDDING]
    order = sorted(tensors, key=lambda n: tensors[n]["offset"])
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for name in base.names():
                if name == "meta":
                    continue
                if name != "gguf":
                    off, size = base.section(name)
                    job.file(name, src, off, size)
                    continue
                t = time.time()
                parts, sizes = [], {}
                for n in order:
                    info = tensors[n]
                    if n in plan.names:
                        sizes[n] = nbytes(info, plan.form[n])
                        parts.append(Stream(sizes[n], plan.chunks(n, info, str(src), gguf_off, pool)))
                    else:
                        sizes[n] = info["bytes"]
                        parts.append((str(src), gguf_off + info["offset"], info["bytes"]))
                offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
                job._report("gguf", w.entries[-1][2], time.time() - t)
            for name, _, _, digest in w.entries:
                if name != "gguf" and digest != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            new = {n: dict(tensors[n]) for n in tensors}
            for n, o in zip(order, offs):
                new[n]["offset"] = o
                if n in plan.names:
                    f = plan.form[n]
                    new[n].update({"type": FORMS[f][0], "type_id": FORMS[f][1], "bytes": sizes[n],
                                   "how": f"{f}_from_{'bf16' if n == EMBEDDING else 'mxfp8'}"})
            meta = dict(base_meta)
            meta["tensors"] = new
            meta["name"] = f"{base_meta.get('name') or ARCH}, {type_name} projections" + \
                           (", Q6_K embedding" if EMBEDDING in plan.form else "")
            meta["dense_requant"] = {
                "from": {"path": src.name, "size": src.stat().st_size,
                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src)},
                "to": type_name, "source": "pack MXFP8 values (two roundings)", "kept_mxfp8": list(KEPT), "tensors": proj,
                "method": "nearest rounding, no calibration", "forms": {n: FORMS[plan.form[n]][0] for n in proj},
                "embedding": {"to": "Q6_K", "source": "pack BF16 values (one rounding)"} if EMBEDDING in plan.form else None,
                "relative_rms_distance": {n: round(plan.rel_rms[n], 6) for n in plan.names}}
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
    S.publish_pack(partial, out, a.force)
    worst = max(plan.rel_rms, key=plan.rel_rms.get)
    n_q6 = sum(plan.form[n] == "q6_k" for n in proj)
    print(f"done: {len(job.rows)} sections, {n_q6} projections to Q6_K, {len(proj) - n_q6} to IQ4_NL"
          f"{', the embedding to Q6_K' if EMBEDDING in plan.form else ''}, {out.stat().st_size / (1 << 30):.3f} GiB, "
          f"largest relative RMS distance {plan.rel_rms[worst]:.4f} ({worst}), {time.time() - job.t0:.1f} s -> {out}")
