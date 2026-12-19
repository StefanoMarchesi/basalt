# Mistral 5 Nano pack

The pack (`Mistral-5-Nano-Preview-MXFP4.basalt`) is built from Mistral's consolidated release alone
([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`, Mistral 5 Ecosystem Open-Weight License): `consolidated-*.safetensors`,
`params.json` and `tekken.json`. The MTP drafter's block is in the release. [checkpoint_mistral5.py](../../tools/convert/checkpoint_mistral5.py)
is what `convert.py --checkpoint` runs on a directory that holds `params.json` and `tekken.json`; `--drafter` and `--head`
do not apply.

The built pack is on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

To convert it yourself:

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --local-dir Mistral-5-Nano-Preview
python3 tools/convert/convert.py --checkpoint Mistral-5-Nano-Preview \
  --out Mistral-5-Nano-Preview-MXFP4.basalt --workers 16
```

`--no-vision` leaves the image encoder out; `--name` sets the name the API reports. The conversion reads the release once,
holds no tensor whole, and takes a few minutes on a machine with enough cores and a fast disk.

## What the file holds

The model has 72 blocks (32 DeltaProduct mixers, 8 sparse attention, 28 MoE and 4 dense MLP) and the MTP block.

| Part | Format |
| --- | --- |
| Routed experts of the 28 MoE layers and the MTP block (512 a layer, top 10, hidden 3,072, expert width 4,096, latent 768) | MXFP4, the release's bits, packed unchanged |
| Sparse attention projections, indexer queries | MXFP8 under the release's own block-32 scales |
| Shared experts, dense MLPs, MTP input projection | MXFP8 under the release's own block-32 scales |
| DeltaProduct mixer projections | MXFP8, the smallest power-of-two scale per 32 values |
| Output head | MXFP8, the smallest power-of-two scale per 32 values (the drafter screens with a 2-bit copy of it made at load; the main model verifies) |
| Token embedding, routers, latent projections, decay and beta projections, indexer keys and head weights | BF16, as stored |
| Norms, short convolutions, decay terms, residual streams' read, write and retain logits, router biases | F32 |
| Vision tower, merger and adapter | BF16, as stored |

## Sections

- `experts`, `experts.layout`: the routed experts of the 28 MoE layers and of the MTP block (last), 512 to a layer, one MXFP4
  (ggml type 39, 17 bytes per 32 values) blob per expert in `[up | down]` order (there is no gate matrix), packed bit for bit
  from the release's E2M1 nibbles and UE8M0 block scales. `experts.layout` has one `layer gu_type d_type offset blob_bytes`
  line per layer after a header line.
- `gguf`: every other tensor under Basalt's `mistral5` names, each in one form (`meta.tensors` gives type, shape, size and how
  it was made):
  - MXFP8 (type 46, four UE8M0 scales then 128 E4M3 codes per 128 values), rounded once from BF16: under the release's
    own block-32 scales for the sparse attention's projections, the indexer's queries, the shared experts, the dense MLPs and
    the MTP input projection (`mxfp8_release`); under the smallest power-of-two scale per 32 values that brings the largest
    magnitude within 448 for the DeltaProduct projections and the output head (`mxfp8_own`).
  - BF16 as stored: the token embedding, the routers, the latent projections, the decay and beta projections, the indexer's
    keys and head weights, and the vision tower, merger and adapter.
  - F32: norms, the short convolutions, decay terms, the residual streams' read, write and retain logits, router biases.
- `tokenizer/*`: the vocabulary, merges, token types and a tokenizer file, from `tekken.json` (the byte-level ranks as
  merges; the 1,000 control tokens first).
- `meta`: the model's settings from `params.json` (`gguf_kv`), the tensor table, the sources (file names, sizes and a
  fingerprint of each shard), the hashes of `params.json` and `tekken.json`, and the license.

There is no `vision/mmproj` section: the image encoder's tensors (`v.*`) are in `gguf`, and the engine stages them from there.
How each tensor rounds and what it costs in quality: [precision](../precision/mistral5.md).

## Verify

```sh
python3 tools/convert/convert.py --verify Mistral-5-Nano-Preview-MXFP4.basalt --checkpoint Mistral-5-Nano-Preview --workers 16
```

reads the pack back against the release it was built from and writes nothing: every section's SHA-256, the sources and the
two JSON files against `meta`, the tensor table against the converter's plan of the release, every expert and every tensor
repeated from the release (the roundings are deterministic) and compared byte for byte, the experts layout, and the
tokenizer sections. It exits 0 when everything agrees. `tools/convert/test_checkpoint_mistral5.py` converts and verifies a
small synthetic release and shows that a flipped byte in any section kind is refused.

## Mistral 5 Nano EXL3 pack

From an ExLlamaV3 checkpoint of the same release: the routed experts of the 28 MoE layers and of the MTP block keep their
trellis words and fp16 `suh` / `svh` vectors; every other section is the MXFP4 pack's, copied byte for byte.

```sh
python3 tools/convert/convert.py --sections-from Mistral-5-Nano-Preview-MXFP4.basalt --exl3 DIR --out Mistral-5-Nano-EXL3.basalt
```

The checkpoint's `config.json` must name the base pack's model (layer pattern, widths, vocabulary size, expert count, top-k,
expert width, latent width and clamp). An expert's blob is `[up | down | suh_u svh_u suh_d svh_d]` (there is no gate
matrix); a layer's up and down each have one bitrate, and `experts.layout` names them as types 160 + 2 K, so one pack may hold
layers of different bitrates. `--dense-q8-0`, `--ngram-from-base` and `--chat-template` are refused for this pack.

What the engine runs from it today:

- One card only: a second card (`--gpu-mode peer`) is refused.
- Decode, the MTP drafter and experts the CPU computes read the EXL3 bytes; their activations are the FP32 rows, not q8_1.
- Prompt chunks stage the layer's complete blobs, including the transform vectors. EXL3 layers use grouped FP32
  inputs and MXFP4 layers use the native W4A8 product. Each layer can have its own up and down offsets.

## Requantized projections and embedding

From a Mistral 5 pack (with MXFP4 or EXL3 experts), a smaller one for a machine short of memory:

```sh
python3 tools/convert/convert.py --requant-dense-q6k PACK.basalt [--dense-iq4-nl] --out OUT.basalt
```

- Every MXFP8 projection but the output head becomes Q6_K (type 14, 210 bytes per 256 values), rounded from the MXFP8 values:
  a second rounding of those tensors.
- With `--dense-iq4-nl`, the DeltaProduct's in projection, the attention's qkv, the indexer's queries, the dense MLPs and the
  MTP input become IQ4_NL (type 20, 18 bytes per 32 values) instead; the DeltaProduct's out projection, the shared experts
  and the attention's out projection stay Q6_K.
- Both are nearest rounding, without calibration data: `meta.dense_requant.method` says so.
- The token embedding becomes Q6_K, one rounding from BF16.
- The output head stays MXFP8 (the draft head's rows and their 2-bit copy are made from its blocks); the routers, the latent,
  decay and beta projections, the indexer's keys, the norms, the vision tower and every other section are copied byte for byte.
- `meta.dense_requant` names the source pack and each rewritten tensor's relative RMS distance from the values it was rounded
  from; `--verify` against the release does not apply to such a pack.

The language model's tensors outside the experts take 4.26 GiB as Q6_K and 3.71 GiB with `--dense-iq4-nl`, against
5.79 GiB. Prompt chunks use MMQ for Q6_K and IQ4_NL projections, including the MTP input.
What the rounding costs: [precision](../precision/mistral5.md#requantized-projections-and-embedding).
