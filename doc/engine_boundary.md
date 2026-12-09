# Common Engine Boundary

`execute_dag` (`model/hybrid/sim.py`) is the shared scheduler. It models a DAG
of operator stages whose CTAs share a processor-shared DRAM link, a
processor-shared L2 link and per-SM resource pools. It is deliberately small.
A workload whose cost depends on contention between kernels that are
co-resident on one SM, on per-sector cache and MSHR behaviour, or on
synchronization inside a wave, keeps its own model rather than pushing that
behaviour into the engine. This document records each such boundary, the model
that covers it, and the accuracy evidence for that model.

The shared base underneath both paths is the hardware profile and
`BoardConfig`, the calibration card, the request and prediction protocol in
`core.py`, and the estimators in `services.py`. A specialized model counts as
using the shared base only if it reads those rather than carrying its own
hardware parameters or its own calibration format. `doc/workload_coverage.md`
records which workloads do.

## What the engine does not model

**Two kernels co-resident on one SM.** `after` is a full precedence: a stage
starts only once every stage it names has finished. Two stages that name
nothing do run at the same time, and they draw CTAs from the same per-SM
resource pools, so the engine does model two stages sharing an SM. What it
does not model is the overlap being gated part way through, or a barrier
between the two. CSA's replay-backed arms depend on exactly that: the scan
grid and the consumer grid overlap, the overlap is gated by the replay's
`no_overlap` flag, and waves are separated by barriers. Those arms stay in
`model/hybrid/workloads/csa/architecture.py`. Decided 2026-12-09: they are not
moved onto the engine, because a co-resident-stage construct would change the
engine contract and change what those arms are pinned against.

The accuracy evidence is the replay itself. `architecture.py` does not
resimulate the overlap; it reads the counters from the C++ replay of the
captured schedule and combines them arithmetically, and the golden files pin
that result. The evidence is therefore only as strong as the replay, and it
covers the recorded schedules rather than a prediction of an unrecorded one.

**Per-sector cache and MSHR behaviour.** `cache_sim.py` decides how many bytes
a stage's working set sends to DRAM and how many hit in L2, from the working
set size and the access pattern. It does not model which sectors are resident,
how miss-status holding registers merge requests, or how two stages contend for
those resources. No workload currently needs that to predict. If one does, the
model belongs with the workload unless a second workload needs the same thing.

**Synchronization inside a wave.** A CTA runs to completion on its SM and the
engine only tracks how many CTAs are active. It has no barrier between CTAs in
a wave and no event for one CTA waiting on another. CSA's replay-backed arms
are again the workload that needs this, and the same decision covers it.

## What the engine does model, and where a workload overstates it

**A K-loop software pipeline.** A stage can be split into panels with a bounded
buffer between the producer and the consumer, so panel fetches overlap panel
compute. What it cannot do is give each panel its own operands. The bytes and
the compute are divided evenly across the panels, so a panel is an equal slice
of the whole stage rather than one loop iteration's inputs. GEMM sets one panel
per K step and a double buffer, and its own section in
`doc/workload_coverage.md` states that a panel is not one K step's operands.
Closing that gap means the workload supplying per-panel operands, which the
stage inputs do not carry today. That is workload-side work, and it is not
scheduled until a paper workload needs the K-loop overlap to be real.

**Per-token gather.** DSA gathers one KV entry per selected token, and the
engine does model that. `analyze_access_pattern` derives the line amplification
from the entry size and the board's sector and line sizes, and the L2 link is
scaled by the gather bandwidth only when that amplification exceeds 1.0. The
default 1152-byte entry is an exact multiple of the 128-byte line, so the
amplification is exactly 1.0 and the gather rate stays idle. This is recorded
here so it is not mistaken for a gap: the mechanism is present and exercised,
and it correctly does nothing for the default geometry.

## Accuracy evidence per workload

| Workload | Path | Evidence |
|---|---|---|
| CSA, serial schedule | `baseline.py` through `service.py` | Golden files pin the prediction. The calibration card is CSA's own, not the shared card, so this is not shared-base evidence. |
| CSA, replay-backed arms | `architecture.py`, from the C++ replay | Golden files pin the arithmetic over the replay counters. Evidence covers the recorded schedules only. |
| Copy | one `transfer()` call | Its own calibration range. The card is Copy's own, not the shared card. |
| GEMM | `execute_dag` | Frozen protocol, measured on one RTX 5090, and the threshold is missed. See the round-06 record. The compute floor at the published per-SM tensor rate and 0.85 efficiency exceeds the measured latency on the largest points at every clock the evidence allows. |
| DSA | `execute_dag` | No hardware measurement. The prediction uses the shared base, and nothing validates it against a device. |

## Known inconsistencies in the shared base

These are recorded so a later change can fix them. None is fixed here.

- `sim.py` times every DRAM write on the link it builds from `dram_read_gbs`.
  `dram_write_gbs` is a required calibration key and no code reads it.
  `dram_copy_gbs` is required and no code reads it either. A card that records
  different read and write bandwidths is therefore timed as if they were equal.
- `service.py` and `services.py` are different modules. `service.transfer()`
  converts bytes to cycles from the bandwidth the caller names and adds no
  latency. The engine's DRAM link is processor-shared at `dram_read_gbs` plus
  `dram_latency_cycles`. The same bytes cost different numbers of cycles on the
  two paths, and the two paths also use different clocks: `transfer()` takes
  the profile clock, the link takes `BoardConfig.effective_core_mhz`.
- The string `andante.calibration.v1` appears once, as a label in
  `model/hybrid/workloads/gemm/calibration_synthetic.json`, and no code checks
  it. The shared card is enforced by `validate_calibration_card` checking keys
  and ranges, not by a schema field.
