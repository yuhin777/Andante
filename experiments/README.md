# Andante evaluation methodology

Andante removes the Tensor Cores' native K64 FP4 dot-product units and reallocates their area budget to a dedicated query-key scoring unit (Indexer QK). Streaming TopK selection and an asynchronous pipeline feed the sparse attention computation. The experiments below test whether these changes shorten DeepSeek-style sparse attention enough to justify their hardware cost and improve inference serving. The sections below define the planned experiments. The [E15 replay driver](level4-serving/e15-prefill-sensitivity/) supports 128K mixed iterations and shorter pure-prefill controls.

![Four evaluation levels. RTX 5080 measurements calibrate an SM120 model. FlashGPU-Sim evaluates Andante extensions to that calibrated baseline. Blackwell-style RTL runs compare implementations. A serving simulation measures the prefill sparse attention share and sweeps its speedup to predict TTFT and TPOT.](evaluation-framework.svg)

## Level 1. Characterize sparse attention on the RTX 5080

### E1. Profile the full-batch software baseline

Run the optimized full-batch software implementation at batches 1 and 32, final contexts of 32K, 64K, 128K, 256K, 512K and 1M, and cached-prefill chunks of 1K and 2K new tokens per request. These factors form 24 configurations (K = 1,024). Report elapsed GPU time from the start of query and KV preparation through the final attention output write. Use Nsight Systems to identify stage boundaries and overlap in the full-batch execution. Report fused stages together when they share a timing boundary. Use Nsight Compute counters to explain the bottleneck.

| Kernel stage | What to measure |
| --- | --- |
| Query and KV preparation | Time spent in projection GEMMs, normalization, and rotary position embedding |
| Compressor, where used | Compute time and bytes read and written to produce compressed KV entries |
| Indexer QK | Scoring time, Tensor Core throughput, and input bandwidth |
| TopK | Time and SIMT instructions spent on selection, sorting, and reductions |
| Sparse attention | KV gather traffic, Tensor Core utilization, and time to the final output write |

### E2. Measure resource contention

Follow the stress-warp approach in PAWS to distinguish issue contention from competition for an execution unit. [PAWS](https://engineering.purdue.edu/tgrogers/publication/shen-micro-2026/shen-micro-2026.pdf)

Use the same 24 configurations for isolated and concurrent production paths. Include the length-specific scoring and selection kernels. Freeze the verified attention input slots before timing to expose independent work. Pair TopK with MMA to test instruction issue pressure, then pair gather with MMA to test shared-memory and cache bandwidth. Record each participant's slowdown and the elapsed time for both to finish. Control CTA placement and resource allocation, and check SM residency before attributing a slowdown to contention within one SM.

### E3. Measure microarchitecture parameters

Build a separate calibration dataset from dependent instruction chains and independent streams. Measure Tensor Core latency and throughput, SIMT instruction latency, shared-memory bandwidth and bank conflicts, cache latency, DRAM bandwidth, and asynchronous copy overhead. Carry the measurements and the conditions under which they were collected into Level 2. Check the long-context selection instruction mix against the calibrated operations. Use measured gather addresses to test the memory model under independent page reads.

## Level 2. Evaluate Andante on an RTX 5080-calibrated SM120 model

Use the same SM120 baseline throughout E4–E8. E4 compares the baseline with physical hardware. E5–E8 predict the effect of reallocating the modeled native K64 FP4 resources to the indexer, then enabling hardware selection and overlap. Document the SM120 resource mapping and its area assumptions. Keep warp scheduling, memory service, and other shared resources fixed except for the resource explicitly varied in a comparison. [FlashGPU-Sim](https://github.com/FlashGPU-Sim/FlashGPU-Sim) · [Upstream validation study](https://arxiv.org/abs/2609.15311)

### E4. Calibrate and test timing

Adapt the `SM120_RTX5090` preset to the RTX 5080 resource counts and calibrate timing with E3 microbenchmarks. Reserve E1 shapes and E2 contention cases for validation. For covered paths, compare hardware and simulator runs with the same inputs, launch configuration, and timing boundaries. Report predicted versus measured cycles, mean absolute percentage error on held-out cases, and whether the model reproduces the observed slowdown under contention.

Pin the simulator revision, kernel, and compiler output. Start with an input that takes the sparse path. Identify the PTX operations actually executed, including operand forms, precision, and synchronization variants. Record substitutions, skipped operations, and generic timing fallbacks. Check the selected IDs, resulting KV addresses, and final attention output against the reference on inputs that produce different winners. If the model covers only a fragment, compare that fragment against the same interval on the RTX 5080 and report its boundary.

### E5. Compare complete operator performance

Compare the optimized full-batch software baseline (B1) with the full modeled Andante extension (P3) on the same inputs. Model Indexer QK service rate, banked SRAM bandwidth, TopK acceptance and publication, finite queues, and contention with attention for memory. Generate KV gather addresses from the indices selected during execution. Check the indices and attention output for each design. For each covered shape, record three timestamps in the same execution of each design: the start of query/KV preparation, the start of Indexer QK for the first query group, and completion of the final attention output write for the batch.

| Measurement in E5 and E12 | Elapsed time | Use |
| --- | --- | --- |
| Complete operator | Start of query/KV preparation to final output write | Primary end-to-end comparison, including preparation and compression where used |
| Sparse path | Start of Indexer QK to the same final output write | Speedup of the scoring, selection, gather, and attention interval used in E15 |

Report both elapsed intervals for B1 and P3 and compute a separate B1/P3 ratio for each. Preserve the timeline when preparation for later groups overlaps the sparse interval. Label E5 results as model predictions.

### E6. Attribute gains to scoring, selection, and overlap

| ID | Configuration | Question |
| --- | --- | --- |
| B0 | Calibrated SM120 baseline, original kernel | How fast is the starting implementation? |
| B1 | Same hardware, optimized software with warp specialization and legal overlap | How fast is the best full-batch software path? Use B1 as the reference for P3. |
| B1 (matched schedule) | Same B1 hardware and software scoring/TopK, run with P1 group boundaries, group order, and scheduling constraints, including cross-group overlap disabled | What is the software time under the schedule used for the scoring ablation? |
| B2 | B1 with additional Tensor Core capacity | Would the same area be better spent on shared compute? |
| B3 | B1 with higher on-chip memory bandwidth | Would extra bandwidth deliver the same benefit? |
| P1 | Native K64 FP4 budget reassigned to Indexer QK, software TopK, cross-group overlap disabled | What is the net effect of moving the FP4 budget to scoring under the matched schedule? |
| P2 | P1 plus streaming TopK | What does hardware selection add with cross-group asynchronous overlap disabled? |
| P3 | Same P2 hardware with cross-group asynchronous overlap enabled | What does overlap across independent query groups add? |

Use the same inputs, precision, selection and tie rules, KV layout, and batch output boundary for every pair. Use the fastest full-batch B1 for the headline B1/P3 result. For attribution on representative shapes, compare matched-schedule B1 with P1 for scoring reallocation, P1 with P2 under that same schedule for streaming TopK, and P2 with P3 on identical hardware for overlap.

P1 through P3 all remove the native K64 FP4 units. Charge any affected work elsewhere in the kernel for execution on the remaining supported paths. For each design, record the resources removed and the area of the indexer, SRAM and peripherals, selector, and control actually present. Compare total SM areas under matched implementation conditions. For B2 and B3, use the net P3 area above B1 as the allowance for extra shared compute or bandwidth. If P3 is the same size or smaller, any positive-area expansion is an over-budget sensitivity point. Report the residual area difference for each control. [Andante SM v1 resource changes](https://github.com/yuhin777/Andante/blob/3ac8268757d1fa94be5d2ded7a093a4ce2863d27/doc/proposals/andante_microarch_brief.md#changes-from-allegro)

### E7. Explore the design space

| Parameter | Candidate values |
| --- | --- |
| Context length (tokens) | 4K, 16K, 32K, 64K, 128K |
| Batch size | 1, 4, 8, 16, 32 |
| TopK | 128, 256, 512, 1,024 |
| Indexer input precision | FP4, FP8, FP16 |
| K64 dot-product units | 32, 64, 128, 256 |
| Indexer SRAM | 16, 32, 64, 128 KB |
| TopK input rate (scores/cycle) | 8, 16, 32, 64 |
| Pipeline buffer depth (entries) | 1, 2, 4, 8 |

Sweep supported workload and hardware combinations in the SM120 model. Record the simulated resource counts and the assumptions for Andante unit timing at each point. Separate precision sweeps from fixed-precision architecture comparisons. For FP4 in particular, report TopK recall against the higher-precision reference and downstream model quality alongside speedup. Look for the point at which faster scoring shifts the bottleneck to selection, gather, or attention.

### E8. Test sensitivity to timing assumptions

Vary uncertain parameters such as sustained indexer input bandwidth and TopK service time around their nominal values. Report where the bottleneck shifts and the range over which P3 retains its gain over B1. Use these results to select configurations for RTL implementation.

## Level 3. Compare Blackwell-style architectures in RTL

Integrate the target operations into Vortex and compare two synthesizable configurations. In the baseline, Vortex supplies SIMT execution, warp scheduling, and the register file. Allegro supplies the Blackwell-style asynchronous Tensor Core subsystem. In the proposed RTL configuration, P3 removes 64 native K64 FP4 dot lanes per Tensor Core (256 per SM) and redirects their budget to an indexer targeting 128 FP4 K64 dot products per SM cycle. BF16/FP16 attention and K32 mixed-format paths remain available. Include the selector, loader, and asynchronous controller in the implemented area. Expose the operations and synchronization needed by the representative kernel through RISC-V instructions or intrinsics. Run RTL development checks on the RTX 5080 host. [Vortex](https://github.com/vortexgpgpu/vortex) · [Virgo RTL methodology](https://people.eecs.berkeley.edu/~ysshao/assets/papers/virgo-asplos2025.pdf)

Measure Indexer QK latency and initiation interval, banked SRAM read/write bandwidth, TopK input rate, and time until the final indices are readable. Exercise dispatch queues and arbitration between indexer transfers and KV gathers with a stalled consumer. Report implementation timing and hardware cost together. [Better Call SoL, Fig. 5](https://lca.ece.utexas.edu/pubs/nag_micro26.pdf)

Use an independent Blackwell-style Vortex/Allegro baseline for the RTL comparison. Exercise the scoring, selection, and overlap ablations on representative shapes and report the implemented resources and clock for each design. RTL measurements of common units can refine the corresponding Level 2 assumptions when precision, throughput, and memory interfaces match.

### RTL verification and implementation cost

| Experiment | Procedure and evidence |
| --- | --- |
| Functional verification | Compare modules with Python or C++ golden models. Exercise barrier phase changes, full queues, read-after-write hazards, backpressure, and concurrent operations in randomized subsystem tests. Check final indices and complete kernel outputs against PyTorch or CUDA. |
| RTL subsystem timing | Under a specified memory service rate, exercise command acceptance, index publication, barrier release, and slot reuse with an available or stalled consumer. Check event order and cycle counts against the subsystem contract. Record queue occupancy, backpressure, and unit utilization to explain E12 timing. |
| Kernel performance | Use the three E5 timestamps in each representative Verilator kernel run. Report complete-operator and sparse-path cycles for both RTL designs, with a separate baseline/Andante speedup for each interval. Convert each duration to time using that design's stated clock. Use achieved frequencies for implementation-time comparisons. |
| ASIC power, performance, and area | Match the process, target clock, SRAM macros, and activity workload. Report total SM area and incremental area, critical path and maximum frequency, dynamic and leakage power, energy per kernel, throughput/mm², and throughput/W. An SRAM-CIM variant needs macro area, delay, and access energy in addition to synthesized control logic. |
| U250 FPGA prototype | Scale the design to fit while preserving the ratios among indexer throughput, Tensor Core throughput, shared-memory bandwidth, and external bandwidth. Verify results, asynchronous overlap, and cycle counts on the board. Report resource use, post-route frequency, and runtime for both designs. |

Attribute speedup to scoring, selection, or overlap using the matched RTL configurations above. Report the workload shape, hardware scale, and memory service model alongside each result.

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
| [level1-rtx5080/](level1-rtx5080/) | E1–E3 GPU measurements, held-out cases, and calibration inputs |
| [level2-sm120/](level2-sm120/) | E4–E8 calibration, replay drivers, experiment-specific configurations, sweeps, and analysis |
| [level3-rtl/](level3-rtl/) | E9–E14 integration experiments, verification runs, timing, synthesis, and board comparisons |
| [level4-serving/](level4-serving/) | E15 request scenarios, prefill attribution, and latency curves |
| [virgo-repro/](virgo-repro/README.md) | Existing Virgo platform reproduction |

The [Level 2 model](../model/README.md) and [Level 3 RTL](../rtl/) live alongside this directory at the repository root. Experiments reference those implementations by revision. Shared [test suites](../test/README.md) and [workload descriptions](../doc/workloads.md) provide verification and workload definitions. Run RTL development verification on the RTX 5080 host. For a completed experiment, place a [run record](run-record.md) under its `results/<run-id>.md` and link the inputs and outputs used. The existing ignored `build/` tree at the repository root can hold local traces, generated RTL, and tool build products.

## Experiment inventory

P0 covers the core architecture and implementation claims. P1 extends the study to sensitivity, a board prototype, and serving. Promote E14 to P0 if the FPGA demonstration becomes a required deliverable.

| ID | Experiment | Platform | Priority |
| --- | --- | --- | --- |
| [E1](level1-rtx5080/e01-full-batch/README.md) | Full-batch software baseline profiling | RTX 5080 | P0 |
| [E2](level1-rtx5080/e02-contention/README.md) | Resource contention | RTX 5080 | P0 |
| [E3](level1-rtx5080/e03-microarchitecture/README.md) | Microarchitecture measurements | RTX 5080 | P0 |
| [E4](level2-sm120/e04-validation/README.md) | SM120 model validation against RTX 5080 measurements | FlashGPU-Sim and RTX 5080 | P0 |
| [E5](level2-sm120/e05-operator/README.md) | Full-operator speedup on the calibrated SM120 baseline | FlashGPU-Sim | P0 |
| [E6](level2-sm120/e06-ablations/README.md) | SM120 model ablations | FlashGPU-Sim | P0 |
| [E7](level2-sm120/e07-design-space/README.md) | SM120 design-space exploration | FlashGPU-Sim | P0 |
| [E8](level2-sm120/e08-sensitivity/README.md) | SM120 timing sensitivity | FlashGPU-Sim | P1 |
| [E9](level3-rtl/e09-integration/README.md) | Baseline and Andante RTL integration | Vortex and Allegro | P0 |
| [E10](level3-rtl/e10-verification/README.md) | Functional verification | Verilator | P0 |
| [E11](level3-rtl/e11-subsystem-timing/README.md) | RTL subsystem timing and backpressure | Verilator | P0 |
| [E12](level3-rtl/e12-kernel-performance/README.md) | RTL kernel performance | Verilator | P0 |
| [E13](level3-rtl/e13-ppa/README.md) | Power, performance, and area | ASIC synthesis and macro models | P0 |
| [E14](level3-rtl/e14-fpga/README.md) | FPGA prototype | Xilinx U250 | P1 |
| [E15](level4-serving/e15-prefill-sensitivity/README.md) | Prefill sparse attention share and TTFT/TPOT sensitivity | LLMServingSim 2.0 | P1 |

## Development order

1. Profile the full-batch software baseline on the RTX 5080 and identify the candidate bottleneck.
2. Validate the SM120 model against the RTX 5080 and start Vortex/Allegro integration in parallel. Check three feasibility questions early: can FlashGPU-Sim execute the target kernel through its data-dependent gather, can a Vortex kernel issue an Allegro operation and observe completion, and can LLMServingSim schedule the target model with a shape-specific profile?
3. Compare full operators and ablations on the calibrated SM120 model. Use the design-space and sensitivity results to select representative configurations and workloads for RTL.
4. Implement both designs, verify their outputs and subsystem timing, and run the paired kernel and ablation tests in Verilator.
5. Synthesize the RTL and use its resource costs and unit timing to revisit the Level 2 controls and timing assumptions. Evaluate the U250 prototype at the chosen priority.
6. Measure the prefill sparse attention share and sweep its assumed speedup in serving. Add comparable architecture results to the latency curves as they become available.
