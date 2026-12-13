# Cached sparse attention on SM120

The [E4–E8 driver](../../../../experiments/level2-sm120/hybrid/csa/) compares the complete
CSA software graph with Andante using the [board profile](../../hardware/rtx5090.json)
and the [CSA study configuration](study.json).
The scope is cached prefill at batch 32 with 1,024 appended queries per
request, final lengths 128K, 256K and 512K, 64 heads, a 128-token local
window, 4:1 compression and Top-512. Use seed 713. Disable progress feedback.
A nonempty EXACT queue, a changed layout or a different dispatch policy
requires a new validation.

## Prediction and evidence

Use the [framework CLI](../../README.md) on a frozen request for software or
joint prediction. The [adapter](__init__.py) composes software services and,
when supplied, the verified schedules from the [CPU replay](replay/build.sh).
The [experiment](../../../../experiments/level2-sm120/hybrid/csa/) prepares
requests and scores held-out observations separately.

To regenerate instruction calibration and validation evidence, run
`bash tools/flashgpu-sim/build.sh flashgpu-sim "$BUILD"` on Linux using the
[publication prerequisites](../../../../tools/flashgpu-sim/rtx5090/README.md#build-the-publication-runtime).
The [source loader](../../../../tools/flashgpu-sim/rtx5090/release-source.py) verifies the FlashGPU-Sim
publication archive from Zenodo record 21537301. The shared order is
`release.series`, `csa.series`, `timing.series`, `csa-timing.series`, then the
[Andante runtime](../../../../tools/flashgpu-sim/andante-sm120/runtime.patch). Preserve the source,
patch, library, helper and profile hashes. The `andante-sm120` alias selects
this same build. The software-only targets remain available for regression.

Use the same runtime and `sparse-5090` profile for unmarked CSA and marked
Andante kernels. An unmarked image keeps native K64. A marked image binds
the original PTX and cubin through its [manifest](../../../../tools/flashgpu-sim/andante-sm120/manifest.py).
The verifier rejects a native K64 instruction anywhere in the marked PTX
module. The supported consumer uses K16 and K32. Never execute markers on
a real device. [Simulator admission and replay](../../../../tools/flashgpu-sim/andante-sm120/README.md)

| Layer | Inputs | Result and evidence |
| --- | --- | --- |
| Functional | Common prepared tensors, appended cache entries, causal lengths, page lists and packed weights | [Reference and identity checks](functional.md) bind all requests to the same selector, physical slots, BF16 and FP32 LSE digests. |
| Native service | Independent Q2048 graph profiles and short instruction replays | [CSA](service.md) estimates exposed grid time. Untimed Q1024 work determines dispatch. |
| Software alternatives | Paired frozen-ID attention implementations | [B0 and B1](baseline.md) share preparation and software indexing. Full graph medians are for validation and external comparisons. |
| Proposed hardware | [DMA, score and selector controller](../../hardware/andante/scan.h), per-SM placement, actual IDs and native persistent segments | [Joint replay](joint.md) advances finite resources and both memory streams. Its control uses the same consumer without scan traffic. |
| Composition | Timing edges, independent cost bounds, native controls and a matched P2/P3 pair | [Architecture analysis](architecture.py) composes each interval once, checks conservation, and separates design changes from calibration variants. |

The C++ state machine executes controller transitions. Full-size replay
substitutes previously verified winners at publication. Small marked kernels
exercise arithmetic, admission, exact publication, dependent reads and
drain. The model has no full-batch instruction timing claim.

## Shared quantities and timing

One microsecond is 2,895 core cycles. The interconnect clock is also
2,895 MHz. The L2 and memory clocks are 2,317 and 13,801 MHz. Use 170 SMs,
128 L2 partitions with 256 sets, 24 ways and 128-byte lines, and 16 DRAM
channels. The 32-byte sector and four-tick burst yield peak GB/s of
`16 × 32 × 13801 / 4000`. The E3 copy probe constrains sustained service.
The [cache](../../hardware/cache.hpp)
uses these capacities, finite outstanding requests and channel service.
It approximates routing and controller timing. The baseline has memory
and synchronization time inside its calibration. It has no inferred
full-graph hit or merge counters. The persistent graph contains its own
memory time too. Only differential interference enters its corrected trace.

Use one Q2048-derived preparation budget for projection, compression, query
and cache packing and append on every arm. It includes the exposed software
launch gaps. Let P denote preparation, R the sparse launch through graph
retirement, F the first QK offset relative to that launch and A the final
store proxy. All four values refer to the same arm and are in core cycles.

| Output | Definition | Direct observation |
| --- | --- | --- |
| `complete` | P + R | Uninstrumented CUDA graph event on native software |
| `index_to_output` | R | Separate marked native interval when available |
| `sparse` | A − F | Estimated on full workloads |
| `final_write` | P + A | Internal estimate for the original E5 comparison |

For software R contains index, count and map, and attention. Attention
service comes from two independently checked prefixes in the CSA model.
For P2/P3 R contains a single launch, scan admissions, work, exposure,
barriers and the drain. The native persistent segment includes count and
map, synchronization and both head passes. The launch credit is subtracted
before segment scaling. See [wave edges and response subtraction](joint.md).
Report both raw and corrected R and A. Neither trajectory is a measurement
of the proposed processor.

## Comparisons and uncertainty

- **E4** validates the original complete and index-to-output intervals on
  both board campaigns, then checks the tuned complete graph. Optional
  separate marked B1 controls extend the interval check. A proxy never
  substitutes for a hardware verdict. Report context trends, per-stage
  cancellation, bottlenecks and seed-1009 post-preparation transfer.
- **E5** uses B1/P3 as the headline. B1 is the fastest correct complete
  graph in the candidate set. Its tuning delta excludes its own context.
  The raw native B1 median supplies an external denominator.
- **E6** separates B0 → B1 software tuning, the change to a persistent
  serial schedule, exposed scoring plus software selection, streaming
  selection and asynchronous overlap. P2 and P3 rerun arbitration with
  identical service inputs. The remaining matched counterfactuals use
  P2's consumer and release gates. Allocate software work by padded
  K64 groups with carried integer rounding. The 25 producer waves share
  a grid budget, including the partial last wave. Native group relaunch
  overhead and the cache effects of an FP32 buffer are uncertain.
- **E7** compares finite Key slots and measures nominal, serialized and
  stressed queue behavior. Separate hits from miss merges and count only
  forwards as off-chip reads. Two independent software pressure experiments
  constrain the interpretation of contention, without fitting a slowdown.
- **E8** recomputes maxima and break-even scales on the fixed trajectory.
  For memory changes it also reruns the full event system. Equal local
  and equal cross-context calibration of both consumers test asymmetry.
  Native probe transfers are sensitivities. The 512K framed software
  loads introduce extra issue work. Applying the entire cost at shorter
  lengths deliberately ignores their lower traffic. The volume-scaled
  case assumes incremental work proportional to useful Key bytes.

For P1 a single native E1 checksum pass or the dedicated rank-ready time
provides scoring service. A sequential FP32 write costs
`ceil(4 × visible_scores × MHz / (1000 × GB/s))` cycles. The E2 FP32 replay
already includes reads and filtering. Use its service per useful lane for
the dense stream and the additional sample lanes, then add the standalone
threshold and finalizer service. Resident and sampled cases use separate
E1/E2 controls. The 256K sampled estimate transfers the 512K rate.
The split software bridge and P1 pay identical materialization and selection.
Their difference isolates scoring service including admission. The fused
matched B1-to-P1 difference includes unfusing the stream. Report both and
vary write exposure and selector duration. These terms never adjust E5.

## Scope of the design claim

The [persistent-wave design](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/rtx5090.md) reassigns the K64 budget
during scanning. Each SM has four grants per 16 cycles, or 2,048 dense MACs
per cycle. There is no concurrent native K64 budget. Independent K16/K32
service, private bandwidth, SRAM organization, arbitration and clock
closure are design assumptions. Dedicated data totals 105,216 bytes per
SM before metadata and pipeline storage. Charge DMA, the reducer, Top-K,
ports, wiring, any duplicate tensor stages and wave control separately.
The shared-dispatch floor gives a lower bound on extra time if dispatch
cannot be independent. There is no established equal-area or equal-power
mapping. Queue progress is conditional on eventual memory service.
Detailed fabric, TLB, controller, spill and power effects remain open.

The implementation incorporates the controller, runtime and persistent
consumer from [#33](https://github.com/yuhin777/Andante/pull/33) at
`e83acdbe` and CSA from [#34](https://github.com/yuhin777/Andante/pull/34)
at `eec23801`. The independent co-run probe comes from the analytical study
at `6757b70e`. Its data is validation evidence only. No external development
branch is needed for a build or a run.
