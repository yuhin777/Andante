# Direct preparation of contiguous index operands

[Operator fixture](operator_input.md) · [Prepared measurement](prepared.md) · [Index ABI](../../../../../doc/sm120/programming-model.md) · [Earlier adapter](convert.py)

[DirectPreparation](direct_layout.py) writes the final query blocks and
appended keys from the BF16 projections in [two packing launches](direct_pack.py).
The native Attention consumer still reads its original query, cache, page
tables and ID layout. This is a preparation microbenchmark for one private
1,024-row suffix. It measures no offloaded index execution or batch speedup.

## Storage

One program packs sixteen D128 vectors. Each 1,152-byte query block contains
1,024 E2M1 value bytes, 64 UE8M0 scale bytes and 16 signed FP32 head weights.
The corresponding 1,088-byte key block omits weights. Block bases retain
128-byte alignment for queries and 32-byte alignment for keys. Query heads
and key IDs increase within a block. Each group of 32 elements has one
scale. Adjacent dimensions occupy the low then high nibble of each byte.
The query program folds in head scaling from the projection, preserving the
BF16 rounding step in CSA and the FP32 product in the other profiles.

| Profile | Index heads | Q bytes including weights | New key count | K bytes including scales | New Main KV |
| --- | ---: | ---: | ---: | ---: | --- |
| CSA | 64 | 4,718,592 | 256 | 17,408 | (1,024 local + 256 compressed) × 584 B |
| GLM | 32 | 2,359,296 | 256 | 17,408 | 1,024 × 528 B |
| ERNIE | 64 | 4,718,592 | 1,024 | 69,632 | 1,024 × 1,152 B |
| Kimi | 32 | 2,359,296 | 1,024 | 69,632 | 1,024 × 1,152 B |
| Mistral | 32 | 2,359,296 | 1,024 | 69,632 | 1,024 × 656 B |
| AX | 64 | 4,718,592 | 1,024 | 69,632 | 1,024 × 656 B |
| Dots BF16 | 64 | 4,718,592 | 1,024 | 69,632 | 1,024 × 1,152 B |

CSA updates separate 64-slot pages in both pools. Each page stores
64 × 576 payload bytes followed by 64 × 8 footer bytes. GLM uses 512 FP8
bytes and four FP32 scales. Mistral and AX add 64 BF16 rotary values.
ERNIE, Kimi and Dots retain 576 BF16 values per token. Appends include
ERNIE's newest 128 keys even though its current remote scan excludes them.
These sizes count logical bytes. Hardware transactions and cache residency
require separate measurements.

## Resident inputs and one-time import

An existing prepared operator provides the hidden rows, parameters and
native consumer allocations. Keep the writer and those allocations alive
for the lifetime of a captured graph. For one private suffix, construct
one writer outside the repeated preparation path.

```python
from direct_layout import DirectPreparation

writer = DirectPreparation(op)
writer.prepare()
query_blocks, key_blocks = writer.query, writer.keys
```

Use the base addresses of these allocations for the canonical reader.
Advance the query address by `(heads // 16) × 1152` bytes per row. Keep
the key base at logical key zero. Publish both operands and the native
KV updates at device scope before admitting a reader. The CUDA test
serializes replay and readback on the same stream. Descriptor transfer,
hardware publication and any inter-stream synchronization require separate
accounting when integrating the reader.

For context L and compression ratio R, the prefix occupies
`68 × (L − 1024) / R` bytes. For the paired fixture the constructor imports
this prefix once from native split storage. Each replay writes only the
aligned suffix. Both layouts coexist in this test to support comparison.
A deployment with a split-only cache must budget prefix conversion before
switching. The import uses two copies with logical reads and writes each
equal to the prefix size. It is outside the recurring probes. The current
constructor starts from a split fixture. It does not bind an arbitrary
external pointer or advance the suffix automatically. Once initialized,
the writer owns the resident history and every replay replaces the same
1,024-row suffix. Reconstructing the writer for every request against the
same prefix would repeat the import. If the prefix cannot stay resident,
measure and charge the import at its actual frequency.

A shared prefix with a native fallback may also require copies
or duplicate writes. The direct path assumes an exclusive append to a
contiguous cache, aligned to 16 keys. Other cases need their own accounting.

## Run

Use an idle reserved SM120 device and the [pinned environment](README.md).
Run the host tests without CUDA. Extend an existing validated bundle in a
new directory, leaving its manifest and sources unchanged.

```bash
src=experiments/level2-sm120/e05-operator/prefill/native
(cd "$src" && python3 -B -m unittest test_direct_layout)
python3 -B "$src/direct_prepare.py" extend "$FROZEN_BUNDLE" "$RUN/direct"
python3 -B "$RUN/direct/direct_prepare.py" run "$RUN/check" \
    --workload csa glm --context 131072 --tier check
```

With no prior bundle, replace the extend command with
`python3 -B "$src/direct_prepare.py" stage "$SGLANG_FILE" "$RUN/direct"`.
The check mode accepts an RTX 5080 or RTX 5090 and emits no timing samples.
For timings use the designated 170-SM RTX 5090. By default each invocation
covers all seven profiles and all four context lengths, one request at a
time. Request zero uses the same seed as the corresponding prepared run.

```bash
for seed in 200000 300000 400000; do
    python3 -B "$RUN/direct/direct_prepare.py" run "$RUN/results" \
        --tier confirm --uuid "$GPU_UUID" --offset "$seed"
done
```

Keep the bundle, command, device information and each
`<offset>/<length>/<workload>/run.json`. Compare its request input and
result digests with the matching original capture before pairing results.
The verifier poisons both layouts, checks every new block against a host
byte oracle and rejects writes to the old split destination. It then
decodes the actual blocked buffers including history into FlashInfer's
split format outside timing. It checks all prepared bytes, selected score
bits, IDs, mapped slots, Attention output and CSA LSE. This readback tests
software equivalence. The zero values of `direct_readback_bytes` and
`direct_repack_bytes` describe only the production writer. A native
fallback performing this readback must pay its cost.

## Interpret the measurements

Capture unmarked CUDA graphs once and warm them before 21 rounds. Rotate
the seven probes so each occupies every position three times. Keep the raw
samples and median paired differences alongside each median.

| Probe | Timed graph |
| --- | --- |
| `native` | Original complete preparation including native query and new KV writes |
| `adapted` | Original preparation and the five historical layout copies in one graph |
| `adapter` | Five standalone copies of prepared Q and appended K |
| `matched_split` | New preparation writing separate native values, scales and weights |
| `direct` | Same new preparation writing the contiguous target blocks |
| `native_main`, `direct_main` | Same mapping and Attention graph after the named preparation |

Both new writers avoid CSA's final Main query copy and the temporary
concatenation of the latent and rotary KV parts in DSA. Compare
`direct − matched_split` to isolate the layout store cost and
`direct − native` to expose the total change in preparation. The paired
`adapted − direct` difference includes both writer and layout changes.
The old adapter reads and writes the sum of Q and appended K once each.
Use measured differences for time. Do not treat the eliminated byte
copies as proof of an equal time saving.

The Main probes start after preparation with already verified IDs.
They test the same native graph at the original addresses, including any
head partition copies in the consumer. Their difference can reflect cache
state and timing noise. It cannot predict interference from a concurrent
index scan. Charge any observed extra preparation cost when reporting a
complete operator. A prepared sparse window can omit the recurring adapter
only when the target blocks already exist at entry. Keep the original
adapter measurements for split inputs and report the assumed layout.
