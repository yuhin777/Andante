# Full B1 development graphs with one forced EXACT row

[full_exact.py](full_exact.py) measures a **modified indexer binary** from
preparation through sparse attention. Use these records only for the
declared development intervention. Exclude them from any gate that requires
a stock binary. They give no estimate of natural fallback frequency.
[forced.py](forced.md) covers the separate, isolated EXACT interval.

## Reproduction

Use the dedicated RTX 5090, pinned FlashInfer checkout, shared fixture and
Python environment in the [probe setup](README.md#native-forced-and-activity-records).
Run from that isolated staging directory, with assertions enabled and a
fresh output directory. No E2 binding patch is needed.

```bash
source sm120-analytical/probes/env.sh
p=sm120-analytical/probes/full_exact.py
python "$p" full-exact --build-only
python "$p" smoke-fused --only b2-q64-h224k-random
python "$p" smoke-standalone --only b2-q256-h224k-random
python "$p" full-exact
```

The driver admits only wholly sampled, single-chunk shapes from the pinned
[development protocol](../protocol.json). Each shape and page layout runs
both four and seven passes. Use `--resume` with the same driver and
environment to skip completed records after verifying the sidecar hashes.
Partial records require a fresh destination. Preserve the command, revision,
environment, clock conditions and output tree with the local run archive.

## Intervention and reference

The driver verifies every indexer source in `csrc`, copies the files into
`full-exact-csrc/` and retains a unified diff in `threshold.patch`. Only
the final store in `tau_row` changes. The last row receives positive infinity
after the sampled radix selection. Every other row keeps its sampled
threshold. The original binding, slots, grid sequence, score computation,
EXACT implementation, PDL mode and compiler options remain in place.
The same store handles the fused SAMPLE tail for at most 170 rows and the
standalone threshold launch for larger batches. No extra device operation
sets the threshold. Compiling the predicate can change instruction counts
or register allocation. The measurements include that cost.

* **Four passes** use the ordinary generated inputs. The unforced queue
  must be empty. EXACT computes three score digits and collects winners.
* **Seven passes** use a separate copy of the hidden matrix for the
  head-weight GEMM alone. Its final input row is zeroed before capture.
  A scoped Python override substitutes this pointer once per preparation.
  The graph retains the projection, scaling and cast launches. This copy
  can change cache reuse. Both the stock and intervened graphs use it.
  The driver compares all weights against ordinary preparation with only
  the last 64 weights cleared. The all-zero scores already overflow the
  stock candidate buffer, so the unforced queue must contain the last row.
  EXACT needs three additional ID digits and must return the largest 512
  visible IDs in ascending order.

The stock operator with separate count and mapping runs the shared
fixture's independent packing, causal top-k, score, page and BF16 attention
checks for each input. The B1 graph must reproduce its weights, IDs, counts,
lengths, physical slots and BF16 output. Both paths also run the untimed
FP32 log-base-two LSE oracle and must agree. The observer retains references
to existing indexer tensors. After eager execution and the verification
replay of each series, it checks the single-row queue, empty secondary
queue, `need_ids` bit, threshold and unaffected rows' counters. The final
row's initial candidate count is inferred to be zero because all scores
are finite. Its counter after collection has a different meaning.

## Evidence boundaries

Each `B1-<shape>-exact{4,7}` stem has five files.

| Suffix | Contents |
| --- | --- |
| `.work.json` | Untimed model inputs including initial counts, forced pass map and physical addresses |
| `.graph.json` | Unforced stock dispatch template with the ordinary count and mapping pair expected by the evaluator |
| `.b1.graph.json` | Actual intervened launch geometry and compiled resources, with one fused mapping launch |
| `.activity.json` | Separate CUPTI kernel durations from nine unmarked graph replays, matched in launch order |
| `.json` | Functional evidence, queue and EXACT state, source and sidecar hashes, environment, clocks and CUDA event series |

The graph comparison checks symbols, grids and thread counts outside the
mapping replacement. Keep both resource records for review. The
`uninstrumented` key follows the shared fixture's naming convention and
means 21 whole-graph samples with external timing and no internal markers.
The binary still contains the intervention. A separate marked graph
supplies 21 stage and index-to-output samples. Each event series warms
independently and verifies regenerated outputs after poisoning. CUPTI
runs separately from event timing. Keep all timing and activity labels
out of prediction and calibration.
