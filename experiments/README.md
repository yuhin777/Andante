# Andante evaluation methodology

The [SRAM-CIM throughput model](../sm120/model/) uses native RTX 5090 preparation and attention times. An asynchronous indexer on each SM scores candidates, selects exact Top-k IDs and joins the other writers before the request enters attention. The [512 Ki comparison](level2-sm120/e07-design-space/README.md#selected-512-ki-comparison) measures baseline agreement and projects throughput. The [E15 replay driver](level4-serving/e15-prefill-sensitivity/) evaluates serving sensitivity.

![GPU workload checks, SRAM-CIM throughput projections, RTL comparisons and serving sensitivity.](evaluation-framework.svg)

## Level 1. Establish the motivations for scoring, selection and overlap

The [CSA experiments](level1-rtx5090/README.md) use the same cached-prefill fixture for all three paired comparisons.

| Architecture change | Measurement |
| --- | --- |
| E1 · Dedicated FP4 scoring | Score every visible key once through the final head reduction. Compare fetching and reusing identical key tiles. |
| E2 · Streaming exact Top-K | Preserve scoring work and bypass selection. Measure repeated scoring, selector acceptance rate and the delay to readable winner IDs. |
| E3 · Asynchronous query-group pipeline | Compare whole-batch, serial-group and overlapped-group execution with attention consuming its own group's IDs. |

A separate suite supplies the RTX 5080 model controls. E1 profiles the full batch, E2 measures contention and E3 collects microarchitecture timings.

## Level 2. Compare SRAM-CIM prefill with the RTX 5090 pipeline

### E4. Check the baseline

Use [native service probes](level2-sm120/e04-validation/native/) to characterize launch and memory behavior. Check the three-stage native estimate against measured RTX 5090 throughput. Record per-input errors and the timing boundaries. Independent [instruction probes](level2-sm120/e04-validation/rtx5090/) supply functional and calibration checks.

### E5. Measure the operator

Use the [native protocol](level2-sm120/e05-operator/prefill/native/protocol.md). Record the start of preparation, first index entry and final output in the same execution. The complete operator starts with preparation. The sparse path starts at index entry. Both end at the last required output. Preserve both intervals for E5 and E12. Use the steady completion rate at the selected concurrency for the E7 denominator.

### E6. Isolate selection and overlap

Use the [matched controls](level2-sm120/e06-ablations/) with the same scores, offsets and native work. Compare serial execution with overlapping independent requests. Vary the cost of each merge while holding admissions fixed.

### E7. Model complete requests

The [v4 scheduler](../sm120/model/runtime/) models scan, writer retirement, one join per request and contention with native work. Report median paired speedups over the three offsets. The [selected comparison](level2-sm120/e07-design-space/README.md#selected-512-ki-comparison) uses 512 Ki contexts at B=8. The [full study](level2-sm120/e07-design-space/README.md#request-throughput) covers five workloads at 128, 256 and 512 Ki.

### E8. Test sensitivity to timing assumptions

Vary [clock, locality and selector assumptions](level2-sm120/e08-sensitivity/). Keep adverse cases and report where the bottleneck changes. Use the resulting operating points to select representative RTL workloads.

## Level 3. Compare Blackwell-style architectures in RTL

The [OpenBPU4 experiment protocol](../doc/openbpu4/folded/experiments.md) defines the [E12](level3-rtl/e12-kernel-performance/README.md) diagnostics and full evaluation. Only the full evaluation supplies the [E13](level3-rtl/e13-ppa/README.md) activity window. Compare each Native cluster with its Folded counterpart on the same complete requests. Keep the one-row IDX studies as historical regressions.

Measure Indexer QK latency and initiation interval, banked SRAM read/write bandwidth, TopK input rate, and time until the final indices are readable. Exercise dispatch queues and arbitration between indexer transfers and KV gathers with a stalled consumer. Report implementation timing and hardware cost together. [Better Call SoL, Fig. 5](https://lca.ece.utexas.edu/pubs/nag_micro26.pdf)

The [single Tensor Core integration](../openbpu4/tools/vortex/README.md) for [Vortex](https://github.com/vortexgpgpu/vortex) provides an independent baseline for [E9](level3-rtl/e09-integration/README.md). RTL measurements of common units can refine the corresponding Level 2 assumptions when precision, throughput, and memory interfaces match. [Virgo RTL methodology](https://people.eecs.berkeley.edu/~ysshao/assets/papers/virgo-asplos2025.pdf)

### RTL verification and implementation cost

| Experiment | Procedure and evidence |
| --- | --- |
| Functional verification | Compare modules with Python or C++ golden models. Exercise barrier phase changes, full queues, read-after-write hazards, backpressure, and concurrent operations in randomized subsystem tests. Check final indices and complete kernel outputs against PyTorch or CUDA. |
| RTL subsystem timing | Under a specified memory service rate, exercise command acceptance, index publication, barrier release, and slot reuse with an available or stalled consumer. Check event order and cycle counts against the subsystem contract. Record queue occupancy, backpressure, and unit utilization to explain E12 timing. |
| Kernel performance | Follow the [finite launch boundaries](../doc/openbpu4/folded/experiments.md#paired-replay). Report cycles and time for the full pair and stage breakdowns with overlap counted once. Use achieved clocks and matched absolute memory service for implementation-time comparisons. |
| ASIC power, performance, and area | Match the process, target clock, SRAM macros, and activity workload. Report total cluster area and incremental area, critical path and maximum frequency, dynamic and leakage power, energy per kernel, throughput/mm², and throughput/W. An SRAM-CIM variant needs macro area, delay, and access energy in addition to synthesized control logic. |
| U250 FPGA prototype | Scale the design to fit while preserving the ratios among indexer throughput, Tensor Core throughput, shared-memory bandwidth, and external bandwidth. Verify results, asynchronous overlap, and cycle counts on the board. Report resource use, post-route frequency, and runtime for both designs. |

When needed, compare serial offload with Native to diagnose scoring and selection, then with mixed execution on the same hardware to isolate overlap. Report the workload shape, hardware scale, and memory service model alongside each result.

## Level 4. Evaluate end-to-end inference serving

### E15. How does faster prefill sparse attention affect TTFT and TPOT?

Target prompts of 128K tokens (131,072) and longer. Use LLMServingSim 2.0 to replay a fixed DeepSeek-style workload with continuous batching and chunked prefill. Use shorter prompts as controls. For each longer point, verify both the model context limit including output tokens and the measured indexer history range. Record the model, request lengths and arrival times, parallel layout, and token budget per iteration. Check that the target profile supports scheduled serving and identifies the prefill work in mixed iterations. Follow the phase breakdown and speedup sweep in PAWS. [LLMServingSim profile contract](https://llmservingsim.ai/docs/profiler/output-bundle) · [PAWS §VI-F, Tables V–VI](https://engineering.purdue.edu/tgrogers/publication/shen-micro-2026/shen-micro-2026.pdf#page=12)

1. **Measure the baseline prefill share.** At 1.00×, sum GPU time attributable to prefill across prefill-only iterations and the prefill portion of mixed iterations. Within that time, measure the sparse attention interval from Indexer QK through TopK and KV gather to attention output. Count overlap within the interval once. Report sparse attention time, total prefill GPU time, and their ratio for each prompt length. Query/KV preparation and compression contribute to the prefill denominator. Report mixed work that the profile cannot attribute separately.
2. **Sweep the prefill sparse attention speedup.** Use the PAWS factors of 1.00×, 1.05×, 1.11×, 1.18×, and 1.25×. For factor *s*, divide the baseline duration of the prefill sparse attention interval by *s*, including its contribution in mixed iterations. Keep decode and all other component timings at baseline. Replay the same requests under the same scheduling policy at each point, allowing batch composition and queueing to respond to the shorter durations.

Plot mean and P99 time to first token (TTFT) and mean time per output token (TPOT) against the assumed speedup. Report absolute latency and percentage change from 1.00×. The curve shows serving sensitivity at the selected load. For a matching workload shape and hardware scale, mark the E5 or E12 sparse-path elapsed-time speedup on the curve and label its source as SM120 simulation or RTL. Check that the measured interval matches the prefill work scaled in the replay, including how overlap with preparation is accounted for.

## Repository layout

Each experiment ID in the inventory links to its experiment directory. Keep workload-specific drivers, configurations, and analysis beside that experiment's README. Reuse an earlier experiment's implementation by linking to it from the consuming run.

| Directory | Contents |
| --- | --- |
| [level1-rtx5090/](level1-rtx5090/) | E1–E3 motivation experiments on scoring, selection and overlap |
| [level1-rtx5080/](level1-rtx5080/) | E1–E3 GPU measurements, held-out cases, and calibration inputs |
| [level2-sm120/](level2-sm120/) | E4–E8 calibration, replay drivers, experiment-specific configurations, sweeps, and analysis |
| [level3-rtl/](level3-rtl/) | E9–E14 integration experiments, verification runs, timing, synthesis, and board comparisons |
| [level4-serving/](level4-serving/) | E15 request scenarios, prefill attribution, and latency curves |

Reusable code belongs to the [SM120](../sm120/README.md) or [OpenBPU4](../openbpu4/README.md) platform. Keep campaign configuration, calibration probes, ablations and analysis here. Preserve the original `<level>/<experiment-id>/results/<run-id>/` path for every local archive. Experiments reference those implementations by revision. Shared [test suites](../openbpu4/test/components.md) and [workload descriptions](../doc/workloads.md) provide verification and workload definitions. For a completed experiment, place a [run record](run-record.md) in its `results/<run-id>/` directory and link the inputs and outputs used. The existing ignored `build/` tree at the repository root can hold local traces, generated RTL, and tool build products.

## Experiment inventory

P0 covers the core architecture and implementation claims. P1 extends the study to sensitivity, a board prototype, and serving. Promote E14 to P0 if the FPGA demonstration becomes a required deliverable.

| ID | Experiment | Platform | Priority |
| --- | --- | --- | --- |
| [CSA E1–E3](level1-rtx5090/README.md) | Scoring, exact selection and asynchronous delivery | SM120 | P0 |
| [Control E1](level1-rtx5080/e01-full-batch/README.md) | Full-batch software baseline profiling | SM120 | P0 |
| [Control E2](level1-rtx5080/e02-contention/README.md) | Resource contention | SM120 | P0 |
| [Control E3](level1-rtx5080/e03-microarchitecture/README.md) | Microarchitecture measurements | SM120 | P0 |
| [E4](level2-sm120/e04-validation/README.md) | Native baseline and hardware probes | RTX 5090 | P0 |
| [E5](level2-sm120/e05-operator/README.md) | Cached-prefill operator measurements | RTX 5090 | P0 |
| [E6](level2-sm120/e06-ablations/README.md) | SM120 model ablations | SRAM-CIM model | P0 |
| [E7](level2-sm120/e07-design-space/README.md) | SM120 design-space exploration | SRAM-CIM model | P0 |
| [E8](level2-sm120/e08-sensitivity/README.md) | SM120 timing sensitivity | SRAM-CIM model | P1 |
| [E9](level3-rtl/e09-integration/README.md) | Baseline and Andante RTL integration | Vortex/Allegro and OpenBPU4 | P0 |
| [E10](level3-rtl/e10-verification/README.md) | Functional verification | Verilator | P0 |
| [E11](level3-rtl/e11-subsystem-timing/README.md) | RTL subsystem timing and backpressure | Verilator | P0 |
| [E12](level3-rtl/e12-kernel-performance/README.md) | RTL kernel performance | Verilator | P0 |
| [E13](level3-rtl/e13-ppa/README.md) | Power, performance, and area | ASIC synthesis and macro models | P0 |
| [E14](level3-rtl/e14-fpga/README.md) | FPGA prototype | Xilinx U250 | P1 |
| [E15](level4-serving/e15-prefill-sensitivity/README.md) | Prefill sparse attention share and TTFT/TPOT sensitivity | LLMServingSim 2.0 | P1 |

## Development order

1. Profile the full-batch software baseline and identify the candidate bottleneck.
2. Verify the RTX 5090 baseline, check the SRAM-CIM replay against RTL and confirm the serving profile supports the target workload.
3. Compare full operators and ablations on the calibrated SM120 model. Use the design-space and sensitivity results to select representative configurations and workloads for RTL.
4. Implement both designs, verify their outputs and subsystem timing, and run the paired kernel and ablation tests in Verilator.
5. Synthesize the RTL and use its resource costs and unit timing to revisit the Level 2 controls and timing assumptions. Evaluate the U250 prototype at the chosen priority.
6. Measure the prefill sparse attention share and sweep its assumed speedup in serving. Add comparable architecture results to the latency curves as they become available.
