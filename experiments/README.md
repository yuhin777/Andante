# Andante evaluation methodology

Andante adds a dedicated query-key scoring unit (Indexer QK), streaming TopK selection, and an asynchronous pipeline to a Blackwell-style GPU. The experiments below test whether these additions shorten DeepSeek-style sparse attention enough to justify their hardware cost and improve inference serving. All experiments and sweep points below are planned.

![Four evaluation levels. RTX 5080 measurements calibrate an SM120 model. FlashGPU-Sim evaluates Andante extensions to that calibrated baseline. Blackwell-style RTL runs compare implementations. A serving simulation measures the prefill sparse attention share and sweeps its speedup to predict TTFT and TPOT.](evaluation-framework.svg)

## Level 1. Characterize sparse attention on the RTX 5080

### E1. Profile the full-batch software baseline

Run the optimized full-batch software implementation at each selected context length and batch size. Report elapsed GPU time from the start of query and KV preparation through the final attention output write. Use Nsight Systems to identify stage boundaries and overlap in the full-batch execution. Report fused stages together when they share a timing boundary. Use Nsight Compute counters to explain the bottleneck.

| Kernel stage | What to measure |
| --- | --- |
| Query and KV preparation | Time spent in projection GEMMs, normalization, and rotary position embedding |
| Compressor, where used | Compute time and bytes read and written to produce compressed KV entries |
| Indexer QK | Scoring time, Tensor Core throughput, and input bandwidth |
| TopK | Time and SIMT instructions spent on selection, sorting, and reductions |
| Sparse attention | KV gather traffic, Tensor Core utilization, and time to the final output write |

### E2. Measure resource contention

Follow the stress-warp approach in PAWS to distinguish issue contention from competition for an execution unit. [PAWS](https://engineering.purdue.edu/tgrogers/publication/shen-micro-2026/shen-micro-2026.pdf)

Run Indexer QK and sparse attention separately and concurrently. Pair TopK with MMA to test instruction issue pressure, then pair gather with MMA to test shared-memory and cache bandwidth. Record each participant's slowdown and the elapsed time for both to finish. Control CTA placement and resource allocation, and check SM residency before attributing a slowdown to contention within one SM.

### E3. Measure microarchitecture parameters

Build a separate calibration dataset from dependent instruction chains and independent streams. Measure Tensor Core latency and throughput, SIMT instruction latency, shared-memory bandwidth and bank conflicts, cache latency, DRAM bandwidth, and asynchronous copy overhead. Carry the measurements and the conditions under which they were collected into Level 2.

## Level 2. Evaluate Andante on an RTX 5080-calibrated SM120 model

Use the same SM120 baseline throughout E4–E8. E4 compares the baseline with physical hardware. E5–E8 predict what changes when dedicated scoring, selection, and asynchronous execution are added to that model. Keep warp scheduling, memory service, and other shared resources fixed except for the resource explicitly varied in a comparison. [FlashGPU-Sim](https://github.com/FlashGPU-Sim/FlashGPU-Sim) · [Upstream validation study](https://arxiv.org/abs/2609.15311)

### E4. Calibrate and test timing

Adapt the `SM120_RTX5090` preset to the RTX 5080 resource counts and calibrate timing with E3 microbenchmarks. Reserve E1 shapes and E2 contention cases for validation. For covered paths, compare hardware and simulator runs with the same inputs, launch configuration, and timing boundaries. Report predicted versus measured cycles, mean absolute percentage error on held-out cases, and whether the model reproduces the observed slowdown under contention.

Pin the simulator revision, kernel, and compiler output. Start with an input that takes the sparse path. Identify the PTX operations actually executed, including operand forms, precision, and synchronization variants. Record substitutions, skipped operations, and generic timing fallbacks. Check the selected IDs, resulting KV addresses, and final attention output against the reference on inputs that produce different winners. If the model covers only a fragment, compare that fragment against the same interval on the RTX 5080 and report its boundary.

### E5. Compare complete operator performance

Compare the optimized full-batch software baseline (B1) with the full modeled Andante extension (P3) on the same inputs. Model Indexer QK service rate, banked SRAM bandwidth, TopK acceptance and publication, finite queues, and contention with attention for memory. Generate KV gather addresses from the indices selected during execution. Check the indices and attention output for each design. For each context length and batch size with complete path coverage, report both cycle counts from query and KV preparation through the final output write and the speedup B1 cycles / P3 cycles. Label results for modeled extensions as predictions.

### E6. Attribute gains to scoring, selection, and overlap

| ID | Configuration | Question |
| --- | --- | --- |
| B0 | Calibrated SM120 baseline, original kernel | How fast is the starting implementation? |
| B1 | Same hardware, optimized software with warp specialization and legal overlap | How much can software recover? Use B1 as the primary speedup denominator. |
| B2 | B1 with additional Tensor Core capacity | Would the same area be better spent on shared compute? |
| B3 | B1 with higher on-chip memory bandwidth | Would extra bandwidth deliver the same benefit? |
| P1 | Baseline plus dedicated Indexer QK, software TopK | What does moving scoring off the shared Tensor Cores buy? |
| P2 | P1 plus streaming TopK | What does hardware selection add with cross-group asynchronous overlap disabled? |
| P3 | P2 with the full asynchronous pipeline | What does overlap across independent query groups add? |

Use the same inputs, precision, candidate rules, tie-breaking, KV layout, and output boundary within each comparison. Match P1 and P2 scheduling when isolating TopK. Use Level 3 area estimates to set budgets for B2 and B3 after accounting for differences in unit counts and SRAM organization. Report the area assumptions and residual differences. Check selected indices and attention outputs before reporting whole-kernel speedup, unit utilization, queue stalls, or memory traffic.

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

Integrate the target operations into Vortex and compare two synthesizable configurations. In the baseline, Vortex supplies SIMT execution, warp scheduling, and the register file. Allegro supplies the Blackwell-style asynchronous Tensor Core subsystem. The proposed configuration adds Andante's indexer, selector, and controller. Expose the operations and synchronization needed by the representative kernel through RISC-V instructions or intrinsics. Run RTL development checks on the RTX 5080 host. [Vortex](https://github.com/vortexgpgpu/vortex) · [Virgo RTL methodology](https://people.eecs.berkeley.edu/~ysshao/assets/papers/virgo-asplos2025.pdf)

Measure Indexer QK latency and initiation interval, banked SRAM read/write bandwidth, TopK input rate, and time until the final indices are readable. Exercise dispatch queues and arbitration between indexer transfers and KV gathers with a stalled consumer. Report implementation timing and hardware cost together. [Better Call SoL, Fig. 5](https://lca.ece.utexas.edu/pubs/nag_micro26.pdf)

Use an independent Blackwell-style Vortex/Allegro baseline for the RTL comparison. Exercise the scoring, selection, and overlap ablations on representative shapes and report the implemented resources and clock for each design. RTL measurements of common units can refine the corresponding Level 2 assumptions when precision, throughput, and memory interfaces match.

### RTL verification and implementation cost

| Experiment | Procedure and evidence |
| --- | --- |
| Functional verification | Compare modules with Python or C++ golden models. Exercise barrier phase changes, full queues, read-after-write hazards, backpressure, and concurrent operations in randomized subsystem tests. Check final indices and complete kernel outputs against PyTorch or CUDA. |
| RTL subsystem timing | Under a specified memory service rate, exercise command acceptance, index publication, barrier release, and slot reuse with an available or stalled consumer. Check event order and cycle counts against the subsystem contract. Record queue occupancy, backpressure, and unit utilization to explain E12 timing. |
| Kernel performance | Run representative complete kernels in Verilator. Report cycle speedup as baseline cycles divided by Andante cycles. When clocks differ, also report each design's runtime as cycles divided by its achieved frequency. |
| ASIC power, performance, and area | Match the process, target clock, SRAM macros, and activity workload. Report total SM area and incremental area, critical path and maximum frequency, dynamic and leakage power, energy per kernel, throughput/mm², and throughput/W. An SRAM-CIM variant needs macro area, delay, and access energy in addition to synthesized control logic. |
| U250 FPGA prototype | Scale the design to fit while preserving the ratios among indexer throughput, Tensor Core throughput, shared-memory bandwidth, and external bandwidth. Verify results, asynchronous overlap, and cycle counts on the board. Report resource use, post-route frequency, and runtime for both designs. |

Attribute speedup to scoring, selection, or overlap using the matched RTL configurations above. Report the workload shape, hardware scale, and memory service model alongside each result.

## Level 4. Evaluate end-to-end inference serving

### E15. How does faster prefill sparse attention affect TTFT and TPOT?

Use LLMServingSim 2.0 to replay a fixed long-context DeepSeek-style workload with continuous batching and chunked prefill. Record the model, request lengths and arrival times, parallel layout, and token budget per iteration. Check that the target profile supports scheduled serving and identifies the prefill work in mixed iterations. Follow the phase breakdown and speedup sweep in PAWS. [LLMServingSim profile contract](https://llmservingsim.ai/docs/profiler/output-bundle) · [PAWS §VI-F, Tables V–VI](https://engineering.purdue.edu/tgrogers/publication/shen-micro-2026/shen-micro-2026.pdf#page=12)

1. **Measure the baseline prefill share.** At 1.00×, sum GPU time attributable to prefill across prefill-only iterations and the prefill portion of mixed iterations. Within that time, measure the sparse attention interval from Indexer QK through TopK and KV gather to attention output. Count overlap within the interval once. Report sparse attention time, total prefill GPU time, and their ratio for each prompt length. Query/KV preparation and compression contribute to the prefill denominator. Report mixed work that the profile cannot attribute separately.
2. **Sweep the prefill sparse attention speedup.** Use the PAWS factors of 1.00×, 1.05×, 1.11×, 1.18×, and 1.25×. For factor *s*, divide the baseline duration of the prefill sparse attention interval by *s*, including its contribution in mixed iterations. Keep decode and all other component timings at baseline. Replay the same requests under the same scheduling policy at each point, allowing batch composition and queueing to respond to the shorter durations.

Plot mean and P99 time to first token (TTFT) and mean time per output token (TPOT) against the assumed speedup. Report absolute latency and percentage change from 1.00×. The curve shows serving sensitivity at the selected load. When E5 or E12 yields a speedup for the same operator boundary, workload shape, and hardware scale, mark it separately and label its source as SM120 simulation or RTL.

## Experiment inventory

P0 covers the core architecture and implementation claims. P1 extends the study to sensitivity, a board prototype, and serving. Promote E14 to P0 if the FPGA demonstration becomes a required deliverable.

| ID | Experiment | Platform | Priority |
| --- | --- | --- | --- |
| E1 | Full-batch software baseline profiling | RTX 5080 | P0 |
| E2 | Resource contention | RTX 5080 | P0 |
| E3 | Microarchitecture measurements | RTX 5080 | P0 |
| E4 | SM120 model validation against RTX 5080 measurements | FlashGPU-Sim and RTX 5080 | P0 |
| E5 | Full-operator speedup on the calibrated SM120 baseline | FlashGPU-Sim | P0 |
| E6 | SM120 model ablations | FlashGPU-Sim | P0 |
| E7 | SM120 design-space exploration | FlashGPU-Sim | P0 |
| E8 | SM120 timing sensitivity | FlashGPU-Sim | P1 |
| E9 | Baseline and Andante RTL integration | Vortex and Allegro | P0 |
| E10 | Functional verification | Verilator | P0 |
| E11 | RTL subsystem timing and backpressure | Verilator | P0 |
| E12 | RTL kernel performance | Verilator | P0 |
| E13 | Power, performance, and area | ASIC synthesis and macro models | P0 |
| E14 | FPGA prototype | Xilinx U250 | P1 |
| E15 | Prefill sparse attention share and TTFT/TPOT sensitivity | LLMServingSim 2.0 | P1 |

## Development order

1. Profile the full-batch software baseline on the RTX 5080 and identify the candidate bottleneck.
2. Validate the SM120 model against the RTX 5080 and start Vortex/Allegro integration in parallel. Check three feasibility questions early: can FlashGPU-Sim execute the target kernel through its data-dependent gather, can a Vortex kernel issue an Allegro operation and observe completion, and can LLMServingSim schedule the target model with a shape-specific profile?
3. Compare full operators and ablations on the calibrated SM120 model. Use the design-space and sensitivity results to select representative configurations and workloads for RTL.
4. Implement both designs, verify their outputs and subsystem timing, and run the paired kernel and ablation tests in Verilator.
5. Synthesize the RTL and use its resource costs and unit timing to revisit the Level 2 controls and timing assumptions. Evaluate the U250 prototype at the chosen priority.
6. Measure the prefill sparse attention share and sweep its assumed speedup in serving. Add comparable architecture results to the latency curves as they become available.
