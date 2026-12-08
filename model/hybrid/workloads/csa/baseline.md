# Software comparison and calibration

[The software model](software.py) calls the [CSA launch model](service.md).
It supports the three B32 Q1024 cases in the [study](study.json).
The [experiment](../../../../experiments/level2-sm120/hybrid/csa/software.py)
scores those predictions with the [E4 validator](../../../../experiments/level2-sm120/e04-validation/rtx5090/csa/).
All intervals in the returned arms are integer core cycles. CUDA events
are converted at the common model clock. This conversion preserves elapsed
time and makes no adjustment for board boost or throttling.

## Which software competes with Andante?

B0 uses the original pinned software. B1 keeps the same projections, packing,
compression, cache append, causal software Indexer, count, page translation
and original grid order. The [tuned attention body](../../../../experiments/level2-sm120/e05-operator/andante/native/stock_variants.py)
uses the XOR weight layout, paired conversions and aligned vector query copy.
The [paired driver](../../../../experiments/level2-sm120/e05-operator/andante/native/stock_test.py)
checks the full graph with explicit LSE. Its frozen-ID arm also evaluates
other kernel layouts and CTA orders. The adapter records the fastest tested
variant at each boundary. Only variants timed from preparation through
output qualify for the complete comparison. The choice of `weights_pair_vec`
was made after inspecting earlier measurements. There is no claim of a
global software optimum. The persistent consumer belongs to the separate
matched-schedule comparison.

## Inputs and split

The prediction function `predict(card, traces, controls)` needs only frozen
inputs. The full study first checks the service card against the original
[instruction evidence](../../../../experiments/level2-sm120/hybrid/csa/flashgpu.py).
Its scoring function takes `evaluate(e4_root, loop, marked=None, verified_card=card)`.
All paths below are relative to their respective run directory.

| Input | Role |
| --- | --- |
| E4 `matrix/{e1,profiles}` | Refit the Q2048 stage services at the five calibration lengths. Reserve Q1024 for later checks. |
| E4 `evidence/{joined-complete,fixed-642807-q84,fixed-642807-q86}` | Recompute the first active QK and output offsets and attention wave costs from checked simulator logs. Verify the board profile, identities, launch verdicts and hashes against `calibration.json`. The original E4 fit also checks the raw wave outputs. |
| E4 `traces/` | Validate untimed dispatch work, fallback queues and replay identity. A nonempty EXACT queue fails prediction. |
| E4 `map-matpool/artifacts/data/controls/` | Check the original map rates on seed 1009 at Q768 and Q1280. Reuse those controls only for the supplemental map interpolation. |
| E5 `fair03/artifacts/data/h{128,256,512}/stock.json` | Paired frozen-ID consumer controls, including count, mapping, BF16 output and FP32 LSE. |
| E4 `matpool/artifacts/data/native/` and Q1024 matrix records | Score B0 against two RTX 5090 boards. Check grid order, CTA and thread counts on the archived Nsight profiles. |
| E5 `fair04/artifacts/data/h{128,256,512}/stock.json` | Score B1 and report the paired complete graph medians as external controls. |

The Q2048 fit partitions each marked stage by exposed grid start-to-start
intervals, including dependent-launch overlap once. The simulator supplies
the attention wave increment. See [the work units and formula](service.md#work-and-service).
The complete Q1024 operator and its marked intervals supply no fitted
rates. The B1 software change uses a separate component experiment at the
same query count. For each context `j`, let `d[j]` be the median of paired
tuned minus stock **consumer** event differences. For target `i`, the main
estimate adds the median of `d[j]` over the other two contexts to the B0
attention stage. Count and map are unchanged. Both designs charge the same
preparation exactly once. This is retrospective leave-one-context-out
transfer of an implementation difference. The second board tests reproducibility
on the same workload. Neither test establishes transfer to a new input seed
for the full operator.

The `alternatives` map permits four checks with the same endpoints.

- `paired_local` takes the paired delta at the target context.
- `consumer_local` replaces the entire count-through-output interval with
  its tuned hardware median, matching the scope of the persistent consumer
  calibration. `consumer_cross_context` instead transfers that median from
  the other contexts. In both cases the map cost remains an estimated
  subinterval of the replacement. Event completion proxies the final write.
- `independent_map` changes only count and map using the seed-1009 controls.

## Boundaries and validation

`complete` runs through graph completion. `index_to_output` starts at the
event before row setup and ends at the same point. `final_write` subtracts
the modeled retirement tail from complete. `sparse` further subtracts
preparation and the first-QK offset. A sampled dispatch borrows the resident
prologue. B1 inherits the original output tail for the paired-delta paths.
These internal boundaries are estimates. Use `final_write` and
`final_write - prepare` when comparing with a final-store proxy on P3.

The validation record checks each available complete and index-to-output
interval within ±10% at **each** context. It gives MAPE, maximum absolute
percentage errors and adjacent context ratios. B0 has both CUDA intervals.
The archived B1 pair contains only complete events. Without an additional
marked record, `B1_marked_available` is false and the B1 gate covers complete
only. The separate `b1_index_proxy_us` transfers a measured component delta
to the original marked index interval. It is excluded from acceptance.
To score direct B1 index events, pass a directory with `h{k}/stock.json`
using the full graph schema with the external CUDA event `index_boundary`.
Each marked arm must provide `index_to_output` with 21 corresponding
`samples_ms`, `median_ms` and `mad_ms`. Only the tuned arm's index interval
enters the B1 gate. The original unmarked series remains the complete reference.

Stage diagnostics report signed and absolute errors in microseconds.
For signed residuals `r`, the cancelled duration is
`(sum(abs(r)) - abs(sum(r))) / 2`. Marked stage medians need not sum to the
plain graph median. B1 component cancellation combines the shared original
preparation and Indexer residuals with the tuned frozen-ID consumer residual.
It diagnoses opposing errors across measurements and cannot reconstruct a
single marked graph.

The archived index profile apportions the marked duration using launch
exposure. Row metadata, masked resident launches and empty EXACT launches
are setup. Threshold and finalize are separate selection kernels. The
resident, sample and scan grids fuse score generation and selection work.
Their duration cannot identify the marginal time to select winners. In
particular, a faster or slower bypass with a checksum sink changes instruction
mix and scheduling. Treat a P1 software selector estimate as a separate
counterfactual and vary its service cost. No billing split within a fused
grid enters the B1 prediction.
