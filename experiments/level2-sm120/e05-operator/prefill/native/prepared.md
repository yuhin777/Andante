# Native prepared-input batches

This capture provides matched single-stream and pipeline timings plus the
per-request calibration probes for **Prepared-input Sparse Attention Batch
Speedup**. The core Native schedule is the single-stream serial graph.
Keep the pipeline time and the original two-policy minimum separate.
A request owns its 1,024 causal rows and its prefix. Finish all projections,
normalization, RoPE, compression, quantization and cache updates before
submitting the first index graph. Input hashes cover the packed operands
and resident KV. The same private requests feed both native schedules.

```text
ready batch                     start                           end
serial                            | I0 M0 A0 I1 M1 A1 ...        |
producer                          | I0 signal I1 signal ... join |
consumer                          |    wait M0 A0 wait M1 A1 ... |
```

I includes scoring and exact Top-K through ID writeback. M and A include
mapping, layout work required by the consumer, KV gather, attention and
any LSE output. Some consumers use the ordered IDs directly. A stream
event after each index graph gates the corresponding consumer. A final
join on the producer precedes the end event. Count startup, waits, shared
resource contention, fill and drain once. No replacement enters the
batch. Output projection is outside both schedules.

Use elapsed GPU time between events around the full submission of
prewarmed CUDA graphs. Include exposed launch gaps and device waits.
Exclude cold compilation, graph construction, host validation and host
return after the stop event. Clear outputs before checking each schedule.
Verify ordered IDs, maps, outputs, LSE where present and the unchanged
input digest. Capture dispatch outside timing. The optional audit of request zero
uses the earlier selector timing convention for comparison with the
original score oracle. Replay the pinned continuous traces in the
projection after verifying input and winner identity. Check mode exports no
samples.

## Acquire

Use the [pinned SGLang file and CUDA environment](README.md#prepare-the-sources).
Stage on the source host. Transfer the bundle with its manifest and
`prepared-matrix.sh` to the measurement directory on the target.
Choose a fresh directory for every run.

```sh
src=experiments/level2-sm120/e05-operator/prefill/native
python3 -B "$src/prepared.py" stage "$SGLANG_FILE" "$RUN/bundle"
cp "$src/prepared-matrix.sh" "$RUN/"
cd "$RUN"
python3 -B bundle/prepared.py run check --workload csa --context 131072
EXPECTED_UUID="$GPU_UUID" bash prepared-matrix.sh bundle confirmed
```

Use one idle 170-SM RTX 5090 for all confirmations. The matrix fixes
seven profiles, four lengths and three seed offsets before execution.
Use B=4 at 128 Ki and B=8 at 256 Ki, 512 Ki and 1 Mi. Also run B=1 on
request zero. Check ten warm replays per arm before collecting 21
alternating pairs. Use the unmarked serial median at each offset and B
for the matched-schedule comparison. The earlier comparison selected
the lower of the two medians. Preserve that selection under its original
label and record. Pair elapsed times before pooling offsets and report
the single-request results separately.

The separate marked B=1 replay calibrates mapping and attention. Charge
the measured adapter for contiguous index operands to both projections
once per request. It copies prepared bytes without generating a cache.
Keep unmarked native time independent of these probes.

The [earlier operator protocol](protocol.md) measures a different
boundary. In that pipeline later preparations can overlap attention.
Neither subtracting a preparation interval nor starting at the first
index event isolates the prepared batch. Retain those runs for deployment
sensitivity and the replenished windows for throughput diagnosis.
