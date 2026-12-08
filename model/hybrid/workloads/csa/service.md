# RTX 5090 software CSA baseline

This model covers one cached-prefill layer at batch 32, 1,024 appended
queries per request, a final length of 128K, 256K or 512K tokens, 64 heads
and Top-512 selection. K denotes 1,024 tokens. The fixture uses seed 713,
a 128-entry sliding window and one compressed Key per four tokens.

Run the [E4 procedure](../../../../experiments/level2-sm120/e04-validation/rtx5090/csa/)
to generate a calibration file, collect functional traces and score the predictions.
All fitted parameters and measurements stay in the experiment run directory.

## What executes

- The [native graph](../../../../experiments/level1-rtx5090/shared-baseline/batch.py)
  runs every query on the RTX 5090. It produces its own projections, compressed
  updates, packed operands, selected IDs, physical page mappings and BF16 outputs.
  Per-request hashes bind this execution to the independently checked E1 reference.
- The `rtx5090-csa` FlashGPU-Sim build executes a cold resident prefix starting
  with prepared tensors. It runs row setup, the two resident score classes, the
  captured Triton count and map kernels, and the registered DSv4 attention image
  in one stream. The score kernel writes the IDs read by the counter and mapper.
  A separate matched pair of attention replays straddles the first 170-CTA wave.
- [The timing model](baseline.py) predicts the entire B32 graph from the untimed
  trace. Its output is a calibrated estimate in equivalent 2,895 MHz core cycles.
  Full-batch preparation and long-history scans use a service model. Only the
  small replays above execute instruction by instruction in FlashGPU-Sim.

## Work and service

[Dispatch](dispatch.py) walks causal two-query blocks. It aligns the Key union
to 128-entry tiles, distinguishes useful scores from padded lanes, accounts
for masked resident grids and emits each 4,096-row long-history chunk.
The native trace checks useful and sampled lane counts and the fallback queues.
A nonempty EXACT queue requires additional rescans. Dispatch can count specified
four- and seven-pass rows, but prediction rejects a nonempty queue until those
passes have an independently calibrated cost.

Default service calibration uses B32 Q2048 E1 records at 32K, 64K, 128K,
256K and 512K. An optional E4 sensitivity check interpolates only the combined
count and map cost between Q768 and Q1280 at a separate seed and contexts.
For each stage, validate the ordered Nsight kernel names, CTA counts and thread
counts. Apportion the stage's median marked duration by each grid's fraction
of the stage's start-to-start intervals. This counts exposed time once when
programmatic dependent launch (PDL) overlaps consecutive activities. Reject
a training EXACT activity longer than 5 microseconds as possible rescan work.
Divide each exposed cost by its work and pool the median rate by operation.
The same rate applies to every target context.

| Operation | Work unit |
| --- | --- |
| Projection, normalization, compression, packing, cache append | Input query, with a fixed residual launch for the split transform |
| Row metadata | CTA |
| Masked resident grid, empty EXACT | Launch |
| Active resident, sample, scan | Padded score lane, separated by implementation |
| Threshold, finalize, count, map | Query row |
| Attention | Wave of up to 170 CTAs, two CTAs per query |

For attention, let `C84` and `C86` be first issue through retirement in the
two checked simulator prefixes. For `W = ceil(2 × batch × rows / 170)` waves
the estimate is `C84 + (W - 1) × (C86 - C84)`. This assumes the incremental
wave cost transfers to a long run and charges the partial final wave in full.
It cannot resolve context-dependent attention cache effects.

## Timing boundaries and limits

The complete graph runs from preparation start through graph completion.
The marked index event precedes row metadata. Its duration through graph
completion is the separate `index_to_output` interval. The service timeline
assigns exposed intervals to consecutive launches. Its internal boundaries
are estimates, including any PDL overlap absorbed by calibration.

The resident probe also observes the first K64 arithmetic start and the last
acknowledged output byte. The model transfers the first active grid's prologue
and the attention retirement tail to the predicted graph. It labels the
sampled route's borrowed prologue `resident_proxy`. These physical edges are
estimates for B32. The CUDA event measurements only validate graph boundaries.
An E5 speedup needs matching endpoints and checks on both designs.

The simulator accepts the programmatic serialization attribute and runs
the stream in order. Only unit cluster dimensions are supported. The CSA
series adapts the SM120 compatibility work from
[`14cf903`](https://github.com/yuhin777/Andante/commit/14cf903e6354e74d28cae31022ebff649bbb0de2).
The patches add reduction, shuffle, signed minimum, bit search, shared-address,
FP32 FMA and block-scaled MMA behavior needed by the pinned images. Explicit
32-bit shared offsets discard a carry left in the register container.
The scalar fused operation can change low bits relative to the published
build. The native schedule reader recognizes the MXF4NVF4 spelling, but
can reject complex control flow. A missing verified SASS schedule precludes
using the resident probe's total as a calibrated native index duration.

This workload-specific model does not predict a different batch size, a
different CUDA library tiling, an active fallback, or a new architecture's
memory contention. Keep its graph estimates separate from hardware measurements,
instruction replay cycles and hypothetical speedups.
