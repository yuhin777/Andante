# Stock-SM scan interference and native attention

Use this diagnostic to challenge two assumptions behind the eight sensitive
comparisons. Mistral changes direction under high external scan traffic.
Kimi and the two shorter ERNIE cases change direction when high scan traffic
coincides with repeated KV reads. Check both terms on the same physical
board. A Triton program consumes SM, registers, issue slots and memory.
These measurements cannot identify a private DMA's miss rate, compute the
offload speedup, or establish active-request saturation.

## Run

Use the [native setup](README.md). Put the unmodified staged package in
`$RUN/package4/`. Copy `dispatch.py`, `pressure.py`, `pressure_panel.py`, `pressure_ncu.py`,
`test_pressure.py` and `operator_input.py` beside that directory. Expose
one GPU. Use a fresh output location for every invocation.

```sh
cd "$RUN"
python -B test_pressure.py
python -u -B pressure.py --mode check --operator-inputs --output check-pressure
python -u -B pressure.py --mode check --output check-prepared
```

The first GPU command uses the [synthetic operator](operator_input.md)
fixture. The second uses [prepared controls](capture.py). Default coverage
is Mistral and Kimi at 131072, 262144 and 524288 tokens and ERNIE at
131072 and 262144. Select one with `--workload kimi --context 262144`.
Use `--rows 1024` or `--rows 128` to restrict the grid. Both are included
by default. Check mode runs two warmups and two event rounds, verifies
positive finite durations and discards the durations. Add `--save-addresses`
to export little-endian int32 support matrices in this mode.

Only on the designated 170-SM RTX 5090, use its reserved physical UUID.
Match the benchmark seed offset. The default development offset is zero.
The following is a development measurement.

```sh
python -u -B pressure.py --mode measure --uuid "$EXPECTED_UUID" \
  --operator-inputs --offset 0 --output measure-pressure
```

## Matched work

* B = 1 with a 1024-row causal suffix. The operator path prepares the same
  private fixture as benchmark request zero, using seed `20261210 + offset`.
  It validates all selected IDs, retained FP32 score bits, maps and all heads
  before capture. Compare the full grid's `weights_sha256`, `inputs_sha256`,
  `ids_sha256`, `output_sha256` and attention backend with that request.
  The short grid uses the **last 128 rows** of the same tensors. It exercises
  a legal prefill length for the FP8 wrapper. These grids bound neither
  four-row latency nor launch efficiency for arbitrary query counts.
* The consumer graph reads frozen, validated physical indices and performs
  real attention through BF16 output stores. Kimi includes its three
  32-head SGLang passes and layout copies. Mistral uses the packed
  FP8 latent consumer. ERNIE uses the 64-head sink kernel and includes the
  128 local indices. Preparation, selection and mapping are outside the
  interval. The two branches are independent. The checksum never feeds MLA.
* Compare `consumer_kernels` across row counts. These symbols come from a
  separate CUDA profiler replay of the consumer. Preserve repeated names.
  Require three pinned MLA launches per Kimi replay and one per Mistral
  or ERNIE replay, with the expected backend and model-specific symbol.
  The full grid must match the pilot's attention calls including multiplicity.
  An unchanged symbol can still hide a grid or implementation change.
  The driver requires bitwise agreement with the corresponding validated
  output after poisoning and replay. The operator path also verifies full
  input and result digests after each grid.
* The scan adapts `andante/pr56/kimi/panel.py` at Andante `31e2373`
  (SHA-256 `f086cd2cbd8874da7736723da67b628a8e96339b1d346762d1a44348d184e0e5`).
  It keeps eight warps, 512 keys per tile, eight tiles per group per launch,
  separate 64-byte values and four-byte scales, and `.cg` loads. One group
  reads the union of four causal rows. ERNIE excludes the final 128 keys
  of each visible prefix. Independent int64 prefix sums check every
  per-row per-tile checksum modulo 2³². The default persistent grid has
  half as many CTAs as SMs. Override with `--ctas N` to test a separate
  resource-contention condition, keeping N fixed across the locality pair.

## Comparisons and accounting

Each of three traversals has an isolated scan and a joint scan plus
consumer graph. The seventh graph runs the consumer alone. Each sample
uses one unmarked CUDA graph between two events. The joint graph forks
two streams and joins both. This measures joint completion. A separate
timeline is needed to assert simultaneous kernel execution.

| Suffix | Task order | Physical index addresses |
| --- | --- | --- |
| `banded` | Archived group-fastest order within eight key tiles | One shared history |
| `shared` | Tile-fastest order across a group's entire history | One shared history |
| `rotated` | Same tile-fastest order | Group g reads replica `g % 16` |

Compare shared versus rotated to vary locality at fixed logical bytes,
grid size, number of launches and consumer data. Replicas contain identical
bytes. All three arms reserve the same memory. Banded versus shared changes
traversal. Measure mode uses ten warmups per arm and 21 rounds with cyclic
arm order. It stores raw graph microseconds, medians, board telemetry
before and after the series, and support matrices. Pair samples by round.
Report joint time and `joint / max(scan, consumer)` per layout. Report the
short/full ratio separately. A slow joint graph alone does not locate a
memory bottleneck.

Use zero-based byte offsets relative to each array. For history H =
`scan_keys`, replica b and key j below `group_ends[g]`, values start at
`64 * (b * H + j)` and scales at `4 * (b * H + j)`. Sum logical 32-byte
sectors per group, rounding each scale tail separately. The
`full_16_key_block_bytes` field is the design's padded block demand.
The proxy masks the final tail. Keep checksum writes separate.
Each support entry i addresses a KV record at `i * kv_stride`.
The `kv_logical_record_sectors` field counts a whole record per visit
before reuse. The distinct-per-group and repeated-per-pass bytes use the
same 1/3/4 head-pass assumptions as the Mistral/Kimi/ERNIE scenario model.
They are payload estimates. Hardware transactions can include vector
splits, cache effects, metadata, Q, layout copies and output traffic.

## Optional counters

Run separately with normal user permissions. Use a supported Nsight
Compute binary, optionally selected by `--ncu /path/to/ncu`. Start with one
case. Repeat for the other seven on the target only when counters work.

```sh
python -u -B pressure_ncu.py --mode check --operator-inputs \
  --workload mistral --context 131072 --rows 1024 --output check-counters
python -u -B pressure_ncu.py --mode measure --uuid "$EXPECTED_UUID" \
  --operator-inputs --offset 0 --workload kimi --context 262144 \
  --rows 1024 --output counters-kimi-262144
```

All seven arms run by default. To test a subset, use `--arms consumer
scan_shared joint_shared scan_rotated joint_rotated`. Each child checks
the device and inputs, then encloses one warmed graph in an NCU
application range with cache and clock control disabled. Check the
child's input and ID hashes against the unprofiled case. Keep raw CSVs.
`counters.json` reports absolute L2 sector sums, derived L2 bytes at
32 bytes/sector, and DRAM read and write bytes for the whole range.
Compare the isolated terms and joint total separately. Subtracting the
consumer from the joint range cannot isolate the panel's actual traffic.
Record interference from the extra stock-SM work as a limitation.

A missing tool, `ERR_NVGPUCTRPERM` or unusable range metrics leaves explicit
`unsupported` status. Preserve that result and do not impute counters.
Other execution failures are fatal. Successful collection on the RTX 5080
establishes tooling support only for that board and account. Every RTX 5090
timing and hardware traffic claim requires its own target measurements.
