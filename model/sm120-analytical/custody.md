# Independent evaluation and blind custody

The [preregistration](protocol.json) fixes the split and thresholds. The evaluator
pins its SHA-256 and imports no model code. Development reports containing only
available measurements are useful for debugging. They cannot authorize a freeze.
The public manifest contains configuration identities only. Reading it consumes
no validation attempt.

## Operators and controls

- Enumerate the ordinary Cartesian products in batch, rows, context order.
  The context field is in Ki tokens. On blind inputs add the zero-based shape
  ordinal to the seed base. Both locality variants and both software designs
  use the same seed for a shape. The path is resident through 192 Ki tokens,
  sampled above that boundary. Count distinct shapes before expanding variants.
- Keep legacy B0 cases separate from fresh B0/B1 pairs. Force one B1 fallback row
  only on sampled shapes. Four score passes exercise a unique cutoff. Seven passes
  exercise a cutoff tie. Cross the two forced blind seeds with the two pass
  counts at the declared long context and random locality. Ordinary cases never
  force rows. An observed fallback belongs to the ordinary workload.
- The development controls cross tile sizes 16, 64 and 128, depths 1, 2 and 4,
  four and eight warps, random and contiguous access, none/compute/memory
  competitors, intensities 1 and 8 and 16/256 MiB footprints. The blind controls
  use the separate grid in the protocol. An explicit bandwidth comparison needs
  a calibrated link cap or independently characterized background traffic.
  Changing only working-set size does not identify bandwidth sensitivity.
- Each ID hashes the family and its complete axis values. Development has
  16 legacy cases, 64 fresh ordinary cases, 32 forced cases, four shared probes
  and 432 controls. Blind validation has 24 independent ordinary shapes expanded
  to 96 paired cases, four forced cases and 288 controls. These are planned
  records, never a statement of measured coverage.

## Procedure

Run from this model directory. Keep the bundle, registry and result files outside
the source tree. A separate custodian controls the registry, collection path,
trusted receipt and evaluator checkout. Keep a single persistent registry across
revisions. File permissions, backups and a trusted independent audit matter.
A local program cannot prevent a user with write access to the registry from
deleting it, substituting a checkout or bypassing the program to read timings.

```sh
python3 custody.py manifest development
python3 custody.py manifest blind
python3 custody.py audit "$BUNDLE"
python3 custody.py freeze "$BUNDLE" "$REGISTRY"
```

The first two commands print public JSON with hashes. The audit reads only
development observations, predictions, untimed launch metadata, hardware
parameters and the review.
Only a passing audit and a complete untimed blind prediction set can produce
a freeze receipt. Store the printed receipt digest separately under custodian
control. The receipt binds every file under this model directory except Python
bytecode caches, the protocol, parameters, review, development inputs and report,
blind manifest, both launch files and blind predictions. Rebuilds and changes to documentation in
the model directory also invalidate a freeze.

Only after successful freeze may the custodian acquire the blind measurements.
Invoke the following command once, from the identical checkout and bundle.

```sh
python3 custody.py release "$BUNDLE" "$REGISTRY" "$RECEIPT_SHA256" "$BLIND_JSON"
```

Release reruns the development gate and compares every frozen input with the
trusted receipt before reading the blind file. An exclusive, durable spent
marker is created **before** the first blind read. A racing reader loses the
reservation. An interrupted or malformed opening consumes the attempt. The
report identifies the measurement digest and reclassifies the split for all
future work as development. Never delete a spent marker or rerun a spent
family as blind. A subsequent attempt needs independently preregistered, unseen
families and review against prior manifests. A failed numerical gate prints
the full report and returns a nonzero status. Invalid inputs fail closed.

## JSON input contract

Use UTF-8 JSON with unique object keys. Keep all raw repetitions, in microseconds.
Use `custody.manifest(split)` to obtain the records and
`custody.coverage(split, completed_ids)` to inventory incomplete development
work. Duplicate or foreign IDs are errors. The complete formal bundle has the
following files.

- `parameters.json` is the exact [hardware database](hardware.md). Its SHA-256
  covers raw bytes. Every parameter in the independent inventory needs the
  full provenance record and positive ordered bounds.
- `review.json` has `source_sha256`, `protocol_sha256`, `parameters_sha256`,
  `evidence` (nonempty reference to the independent audit), and exhaustive
  arrays `simulator_dependencies` and `workload_corrections`. Both arrays must
  be empty. The reviewer must inspect code, run commands, data origins and
  kernel identities. Include `launches_sha256`, a mapping from `development`
  and `blind` to the respective `custody.checksum(graphs)` values. The audit
  needs only the development entry. Digests check consistency and cannot
  establish that a human attestation is truthful.
- `development-launches.json` and `blind-launches.json` each contain a JSON
  object `graphs` keyed by every operator, legacy and forced configuration
  ID in that split. Each value is the complete ordered, untimed B0 graph
  described below. Shared probes and controls have no entries. The receipt
  also binds the raw bytes of both files.
- `development-predictions.json` and `blind-predictions.json` carry the same
  three binding hashes, plus `split`, `manifest_sha256`, `launches_sha256`
  (the checksum of this split's graph object) and `records`.
  Use the developer-independent hashes printed by the manifest command and
  the byte digest of the supplied parameters. Each record has `id` and
  `times`, a mapping of metric names to finite positive numbers.
- `development-measurements.json` has `split`, `manifest_sha256`, the same
  `launches_sha256` as the predictions for this split, `gpu`
  (NVIDIA GeForce RTX 5090), `sms` (170) and `records`. Each record has `id`
  and `times` with exactly the predicted metric keys and nonempty arrays
  of finite positive values. The separately held blind file follows the same
  schema with its own split and manifest hash.

Operator time keys are `complete`, `index_to_output`, one `stage/<stage>` for each
protocol stage, and `kernel/<family>/<identity>` for every launch in
`custody.launch_roster(config, graphs[config["id"]])`. The returned mapping
has timed identities as keys and fused component names as values. Keep the
independently measured complete interval separate from marked stages.
Predictions also include `first_qk_to_output` as an internal duration and
`comparators` with positive complete times for `ideal_roofline`, `linear_scaling`
and `pr34`. PR #34 may instead supply an object with a nonempty `unsupported`
reason. Observations additionally carry `design`, `path`, `forced_rows`,
`passes` for forced cases and `checks` with all six protocol correctness flags.

Shared and control records use `elapsed`. Observations require `validated` set to
true. For at least one matched uncontended control, add `capped` to both time
maps and a matching `bandwidth` object to both records. Its `method` is
`link_cap` or `independent_traffic`, with positive `Bps` specifying the cap or
background traffic rate. The observation needs an `evidence` reference for
that intervention. Other axes and inputs must stay fixed.

An existing isolated and memory-competitor pair can supply this contrast when
independent traffic has been verified. In this case set `bandwidth` on the
isolated records to `{"method":"paired_memory"}`, omit `capped` and supply the
evidence reference and positive `auxiliary_Bps` from the matched competitor
on the isolated observation. Check its byte count, elapsed span, placement and
overlap. The evaluator uses the existing memory arm exactly once for direction
and retains the ordinary slowdown point. This measures sensitivity to competing
traffic and cannot establish a physical peak-link bandwidth.

## Untimed launch roster

Use the single-stream stock capture from [graph.py](probes/graph.py) with
`full=True`. Each kernel supplies exactly `kernel`, `symbol`, `gx`, `gy`, `gz`,
`threads`, `regs`, `smem` and `local`. Zero fills supply `kernel` equal to
`memset` and `size` in bytes. For historical E1 exports use the same fields
and graph order from [the untimed projection](extract_grids.py), including
fills. A list of GEMMs alone is incomplete. Pair B0 and B1 with the same
stock capture. The reviewer must check the fixture, complete dependency
chain, compiler images and measured launch order against this input before
accepting timing labels. Blind graph capture must avoid timing collection.

The evaluator derives identities independently of the predictor. Unknown,
missing or extra nodes fail validation. All five families must occur across
the split. Each configuration contributes exactly the launches it executes.

- Preparation follows the ordered 23 operations in `PREPARATION`. The
  normalization grid anchors the query count. A multi-slice GEMM requires
  an adjacent cuBLASLt reduction named `<operation>_reduce` or a preceding
  serial semaphore fill of four bytes per spatial tile. A fill has no
  CUPTI kernel interval. Two launches that share a device symbol still
  have separate identities, for example `pack_q` and `pack_k`.
- The indexer includes `rows` and each `resident_i` through the dispatch
  bound, including empty classes. Active classes perform `resident_topk`
  within their score launch. Above 192 Ki tokens each chunk of up to 4096
  rows also launches `sample_j`, `scan_j` and `exact_j`, starting at chunk
  zero. Even an empty EXACT queue has a measured grid. A forced rescan
  includes its finalization inside that grid.
- For chunks with more than 170 rows, `kernel/topk/tau_j` and
  `kernel/topk/finalize_j` are mandatory. Otherwise SAMPLE includes
  threshold selection and SCAN includes finalization. Each kernel point
  lists `fused_components`. These components share the enclosing interval
  and add no separate timing or weight to kernel MAPE.
- B0 mapping launches `count_ids` and `map_batch`. B1 replaces those
  two with one `fused_map` identity (device symbol `fused`). Both end
  with `kernel/attention/attention`. Verify this substitution against
  the measured sequence for the selected design.

The forced intervention must preserve the specified operator launch recipe
and provide the full operator, stage, kernel and functional evidence. The
[isolated EXACT probe](probes/forced.md) covers only one interval. Its
result cannot substitute for a complete record or authorize a freeze.

## Statistics

Each configuration and kernel identity contributes one median. The evaluator
retains all APEs and absolute errors, reports nearest-rank P90, worst cases and
each stage and kernel family separately, and checks all numerical protocol
thresholds. The kernel gate pools every configuration and launch identity
once, regardless of family or component count. Concurrent
slowdown is the ratio of matched competing and isolated medians. Direction
pairs vary one enumerated axis, holding the others fixed within a family and
design. Blind seeds vary by shape as registered. The direction report includes
ratios and marks overlapping median ± 3 MAD intervals as inconclusive. A
predicted tie fails on a significant measurement change. Every direction axis
must have a contrast, and the overall score needs significant pairs. The
B32 engineering runtime target remains a separate paper workload check.
