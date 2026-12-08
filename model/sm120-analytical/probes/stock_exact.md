# Full B1 development graphs with stock EXACT dispatch

[stock_exact.py](stock_exact.py) measures two deliberately constructed input
families with the unmodified FlashInfer indexer. Both use the ordinary
threshold calculation and fallback queue. Neither measures the incidence
of fallback in ordinary inputs. Keep these records separate from the
[modified binary](full_exact.md) and [isolated EXACT interval](forced.md).

## Reproduction

Use the dedicated RTX 5090 and the pinned Python, FlashInfer and shared
fixture setup in the [probe guide](README.md#native-forced-and-activity-records).
Run from the isolated staging directory with assertions enabled. The
driver checks the protocol and indexer source hashes. It calls the
standard JIT module without a source patch or custom build.

```bash
source sm120-analytical/probes/env.sh
p=sm120-analytical/probes/stock_exact.py
python "$p" smoke-fused --only b2-q64-h224k-random
python "$p" smoke-standalone --only b2-q256-h224k-random
python "$p" stock-exact
```

The default enumerates every wholly sampled single-chunk shape and layout
in the [fresh development split](../protocol.json), with both paths per
shape. Use `--passes 4` or `--passes 7` for one path. Use `--resume` to
skip successful records with matching driver, environment, configuration,
source and sidecar hashes. Use a new directory for a rejected or partial
record. Archive the command, source revision, environment, clock conditions
and outputs with the local run.

## Stress inputs

Each path starts with a fresh compact fixture and a full stock B0 run.
The original queue must be empty. Both paths keep the original model
parameters, request boundaries, causal lengths, cache append operations,
page layout and indexer launch policy. The driver compares the packed
appended index keys and scales with the original run throughout verification.

* **Four passes.** For the final two-query block, the key range starts on a
  request boundary aligned to 128 keys and spans the full request's keys.
  The driver reproduces the pinned header's `sample_count`, `chunk_of`
  and `tau_row` formulas for that range. With a target of 1,024 candidates,
  the 224K and 320K shapes take 4,096 and 5,120 sample slots respectively.
  Their descending threshold ranks are 74 and 64. In ascending logical ID
  order, take the first 96 historical winners outside the sample and the
  first 96 historical non-winners inside it. Exchange those pairs of
  packed index keys together with their scales in the last request only.
  The permutation preserves the set of index scores but changes which
  IDs carry those scores and which keys the sample sees. It leaves the
  attention KV data in place. Other queries in the same request can also
  change their thresholds and mapped winners. The required result is a
  finite sampled threshold with fewer than 512 candidates and no ID passes.
* **Seven passes.** Use [the projection helper](full_exact.py) to supply a
  separate hidden matrix with a zero final row to the head-weight GEMM
  alone. This can change cache reuse. All other projections use the original
  hidden matrix. The graph keeps the GEMM, scaling and cast. The last row
  must have all-zero scores and threshold, all visible keys must qualify,
  and the largest 512 logical IDs must win in ascending order. The excess
  ties require all three ID passes.

Neither construction consults timing data. The driver requires exactly
the final row in the first queue, an empty secondary queue and the
expected `need_ids` bit. A failed check stops collection and writes
`.rejected.json` with the available queue and construction diagnostics.
There is no search for a different permutation or seed.

## Candidate evidence and verification

Finalization resets the queued row's SCAN counter. The later collection
count is recorded separately as `collected`. An untimed pass dequantizes
the last query and every visible key and uses the shared reference's
ordered FP32 head reduction. The driver checks all sampled scores against
the stock sample scratch in slot order, verifies the sampled rank against
the actual finite threshold, and counts **every visible score greater
than or equal to that threshold**. This reconstruction supplies
`initial_candidates` and the queued entry in the work sidecar. Other rows
retain their original SCAN counters. No reader or extra score pass enters
the measured graph.

After construction, the shared B0 oracle checks packing, arithmetic,
causal selection, mapping, appended data and BF16 attention. B1 must
reproduce the weights, IDs, mapping, counts, output and untimed FP32
log-base-two LSE. The driver rechecks the queue, threshold, counts and
outputs after the separate event and CUPTI series.

Each `B1-<shape>-exact{4,7}` stem contains five JSON records.

| Suffix | Evidence |
| --- | --- |
| `.work.json` | Initial counts, fallback pass map and physical addresses |
| `.graph.json` | Stock B0 dispatch template for the constructed inputs |
| `.b1.graph.json` | Measured B1 launch geometry and compiled resources with fused mapping |
| `.activity.json` | Separate CUPTI kernel intervals and stream IDs from nine unmarked replays |
| `.json` | Input construction, source hashes, candidate evidence, queue state, oracle checks, sidecar hashes, clocks and event series |

The external series times 21 whole graphs without internal markers.
The separate marked series gives 21 complete and stage samples. Both
include preparation through attention. Use event and activity times only
as development labels. The input construction and auxiliary score pass
contribute no measured interval.
