# Validating Mistral 5 Nano prompt chunks

Compare the same pack on two local builds. A is the last window-only build for the converted packs
(`3e5ce9960`), B the candidate. The upstream base `dbfcf9de5` is useful for native regression checks only.
Record full revisions, compiler and CUDA versions, card, power limit and SHA256 of each pack and reference.
Keep raw output outside the checkout. Run on an idle test GPU.

## Build and parity

In each revision's own tree, on sm_121 (use 120 for sm_120), run

```sh
cmake -S . -B build-check -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DBASALT_MODELS=mistral5 -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON
cmake --build build-check --target basalt-bench mistral5_pack_test mistral5_dense_parity \
  mistral5_kernels_parity mistral5_sdsa_parity exl3_gateless_gpu_parity
ctest --test-dir build-check -V -R '^(mistral5_(pack_test|dense_parity|kernels_parity|sdsa_parity)|exl3_gateless_gpu_parity)$'
```

Check for skipped tests. Retain the maximum errors against double and windows, shifted rows, split DeltaProduct
state, µs/call and throughput. The chunk checks floor relative-error denominators at 5% of reference RMS. Run the two candidate Mistral parity binaries under `compute-sanitizer --tool memcheck`
as well. The EXL3 test spans two plans with a one-row tail. Dense tests use exactly representable q8 scales
to isolate the product. Real prompt checks must include ordinary scale rounding.

## End to end

Set A and B to the respective directories containing the built binaries. Repeat for the native MXFP8/MXFP4 pack,
MXFP8/EXL3, Q6_K and mixed IQ4_NL/Q6_K. Include both expert formats for the lighter packs where available.
Use a single card for EXL3. Also check a mixed expert layout and a native peer run on suitable hardware.

For each pack choose a fixed expert count CACHE that fits both builds, leaving staging room. Check the actual
main, peer, RAM and file counts in both startup logs. Test full residency where possible and a RAM split without
file spill. Run each case cold in A B B A order in one session, setting BIN to A or B and RUN to a fresh output
path each time. Use SPEC=0 and 4 separately. Repeat with DEPTH=128, 4096, 16384 and 32768, one depth per process.

```sh
nvidia-smi --query-gpu=name,power.limit --format=csv
/usr/bin/time -v -o "$RUN.time" "$BIN/basalt-bench" --engine "$BIN/basalt" --model "$PACK" \
  -p "$DEPTH" -t conv,struct,prose -r 1 --seed 1 --logs "$RUN.logs" -o json \
  -- --gpu 0 --spec "$SPEC" --max-context 65536 --kv fp8 --expert-cache "$CACHE" --diag-tier-frozen \
  > "$RUN.json" 2> "$RUN.stderr"
```

Keep the bench's fixture order and warm-up. Report actual prompt tokens, engine and wall prefill tok/s,
decode ms/window, passes/s, tok/s and draft acceptance. Record maximum RSS from GNU time. For total peak RAM
run each invocation in a fresh cgroup v2 and read its memory.peak before removal. Sample device memory during
the run and, on unified memory, also track system MemAvailable and swap. RSS alone misses device allocations.
Record the platform power mode when the power limit is unavailable. Separate fallback runs from chunk results.
Repeat with reduced headroom to exercise narrower chunks and the logged window fallback, then decode again.

## Correctness

```sh
python3 tools/greedy_identity.py "$A/basalt" "$B/basalt" --model "$PACK" --tokens 300 -- \
  --gpu 0 --spec "$SPEC" --max-context 65536 --expert-cache "$CACHE" --diag-tier-frozen
sha256sum "$REF" "$PACK"
python3 tools/quality_suite/basalt_score.py --engine "$A/basalt" --pack "$PACK" --ref "$REF" --out "$OUT/A" --max-context 34000
python3 tools/quality_suite/basalt_score.py --engine "$B/basalt" --pack "$PACK" --ref "$REF" --out "$OUT/B" --max-context 34000
python3 tools/quality_suite/score.py "$REF" --basalt "$OUT"/A/conv_*.txt --basalt2 "$OUT"/B/conv_*.txt --boot 2000
```

Use a fresh OUT per pack and the [release reference](mistral5.md#reproduce). The offline scorer uses automatic
placement. Check both engine logs for equal tiers before interpreting paired mean KLD, top-1 and PPL ratio
with error bars. Require greedy identity for unchanged paths and investigate any regression beyond paired error.

For exact boundaries use separate greedy fixtures via `--fixtures DIR` with comma-separated IDs in conv.ids,
struct.ids and prose.ids. Repeat valid model tokens to reach each length. Include one extra ID for the decode
anchor. Check prefill lengths 15/16/17, 31/32/33, 319/320/321, 409/410, 16383/16384/16385, 16384 plus
32/33/320/321 and 32769. Confirm actual read sizes in the engine trace since serving can split requests.
Compare the same continuation after a cached prefix and a cold read, and check MTP on and off at equal
placement. The bench scales a fixture body and adds a nonce, so its depth argument does not set exact lengths.
