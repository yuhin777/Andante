# RTX 5090 service-parameter calibration protocol

This protocol turns the [service probes](../probes/) into a frozen board profile for the [SM120 engine](../../../../../model/sm120/engine.md) and then evaluates that profile once against held-out controls. It follows the plan's rule that parameters come only from independent probes. No operator duration, simulator output or target performance counter enters a fit.

## Inputs and splits

- **Probe data:** one collection run of the probe suite on the RTX 5090, from one source revision and one container. The run directory holds the raw outputs, `summary.json` and its checksums.
- **Roster:** the frozen [`roster.json`](../probes/roster.json) marks every configuration as `calibration` or `held_out`. The fitting code reads only `calibration` rows and fails if a `held_out` row reaches a fit. The evaluation code reads `held_out` rows only after the profile is frozen.
- **Admission rules:** the device attributes and admission rules come from the occupancy run and keep their `device_attribute` or `fit` provenance.

## Mirror plans

Each probe configuration gets a mirror plan: an `andante.sm120.plan.v3` that reproduces the probe kernel's grid, block size, compiled register count, shared memory and instruction structure. Mirror generators read only the probe configuration and the compiled kernel attributes recorded by the probe. They never read measured times.

| Probe family | Mirror structure |
|---|---|
| Dependent chains | One warp running `issue` ops on the unit, each after the previous token |
| Independent streams | `chains` independent tokens per warp, repeated in a loop, with the probe's warps per partition |
| Mixed pairs | The probe's interleaving of two units within a warp or across warps |
| Launch and dispatch | Empty or stamped CTAs with the probe's grid sequence and stream order |
| Barriers | Warps arriving at a named barrier with the probe's participant count |
| Pointer chase | One warp issuing dependent `load` ops whose addresses follow an affine stride with the same footprint and line reuse as the probe's chain |
| Copy, read and store streams | `copy_plan`-style grid-stride loops with the probe's vector width, grid and footprint |
| Stride and permutation | Loads at the probe's stride. A permutation the affine form cannot express is marked `unmirrorable` and kept out of fits and gates. |

A mirror that needs an operation the engine rejects is reported as `unsupported` with the operation name. It is never approximated by other operations.

## Metrics

A prediction and a measurement are compared only over the same interval.

- **In-kernel clocks:** use the difference between two loop lengths, or the slope over several, so fixed entry and exit costs cancel. The prediction uses the same difference of engine cycles.
- **Launch and dispatch, measured by host or graph timers:** compare whole intervals in core cycles. The conversion uses the frozen `core_mhz`.
- **Bandwidth:** compare bytes per core cycle over the steady-state interval the probe reports.

Each comparison records the probe ID, metric, unit, measured median and MAD, predicted value and signed relative error.

## Fitting

1. **Clock.** Set `core_mhz` to the sustained clock of the probe's regime. The memory-bound and compute-bound regimes are reported separately. Their difference is a stated uncertainty, not a per-probe correction.
2. **Units and issue.** Read unit latency, interval, count and scope from dependent and independent chains, and `issue_per_partition` and `arbitration` from the warp sweeps and arbitration probes. Mixed pairs decide whether two instruction kinds share a unit.
3. **Launch and barriers.** Fit `grid_launch_cycles`, `cta_launch_cycles`, `cta_dispatch_per_cycle` and `barrier_release_cycles` from the slopes of their probes.
4. **Memory.**
   - The unloaded L2-hit chase constrains `rop_cycles + return_cycles` and the lookup timing.
   - The unloaded DRAM chase constrains `dram_latency_q16`.
   - Saturated DRAM streams constrain `dram_service_q16`.
   - L2-resident streams constrain `sm_sectors_per_cycle` and the L2 clock.
   - The hash and conflict probes choose between `linear` and `xor7`.
5. **Weakly constrained parameters.** Where the probes cannot separate parameters, such as `rop_cycles` from `return_cycles`, or `l2_mshrs`, `l2_lookup_queue` and `sm_queue_sectors`, fix a documented split or value as `assumption`. Then sweep plausible bounds and report how each calibration and held-out prediction moves.

Each fitted value gets `source: fit` and evidence naming the probe IDs and run ID. Engine predictions of calibration probes must pass the plan's primitive gate before the profile is frozen: overall MAPE of at most 10%, and both the compute/launch/barrier subset and the memory subset at most 10% MAPE. Every individual calibration residual above 20% must be recorded in the freeze summary and run record with the unmodeled mechanism it implicates.

## Freeze and blind evaluation

1. **Record the frozen state.** Write the profile and record the SHA-256 of the profile, the engine binary, the mirror generators, the roster and the probe summary in the run record.
2. **Predict blind.** Generate held-out predictions without reading held-out measurements, and seal their hashes.
3. **Join once.** Join predictions with held-out measurements a single time. Report MAPE per probe family and overall, the worst point and every residual.
4. **No revision.** A failing family is reported as failing, with the mechanism it implicates. Fixing it requires a model change in its own PR and a new candidate profile. Under the plan, the inspected held-out split then becomes development data.

## Storage

Probe sources, mirror generators and fitting and evaluation scripts are tracked. Profiles, predictions, residual tables and reports are measured results. They live only in the local run directory under `experiments/level2-sm120/e04-validation/results/<run-id>/`, with a `RUN.md` that follows the [run record](../../../../run-record.md).
