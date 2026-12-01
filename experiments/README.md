# Andante evaluation methodology

Andante adds a dedicated query-key scoring unit (Indexer QK), streaming TopK selection, and an asynchronous pipeline to a Blackwell-style GPU. The experiments below test whether these additions shorten DeepSeek-style sparse attention enough to justify their hardware cost and improve inference serving. All experiments and sweep points below are planned.

![Four evaluation levels. RTX 5080 measurements calibrate an SM120 model. Target-kernel coverage determines the scope of FlashGPU-Sim comparisons. RTL checks timing, and validated kernel latencies feed serving simulations.](evaluation-framework.svg)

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

## Level 2. Compare architectures in FlashGPU-Sim

Use execution-driven simulation so the TopK results produced by a kernel determine its subsequent KV gather addresses. Implement both the functional meaning and timing of each new operation. The upstream simulator includes TMA, TMEM, `tcgen05`, and `mbarrier` support. Its authors report 5.24% mean absolute percentage error (MAPE) in cycles across 131 workload configurations on RTX 5090, H100, and B200. Establish accuracy separately for Andante's kernels and extensions. [FlashGPU-Sim](https://github.com/FlashGPU-Sim/FlashGPU-Sim) · [Validation study](https://arxiv.org/abs/2609.15311)

### E4. Validate the SM120 model on the RTX 5080

Adapt the `SM120_RTX5090` preset to the RTX 5080 resource counts and calibrate its timing with the E3 microbenchmarks. Reserve full-batch kernel shapes from E1 for validation. For each held-out shape, use the same inputs and timing boundaries on hardware and in simulation. Plot predicted against measured cycles, report MAPE, and check whether the model reproduces the observed bottleneck as context length and batch size change. This error estimate applies to the tested RTX 5080 workloads.

### E5. Establish which kernel paths the simulator can evaluate

Pin the simulator revision, target kernel, compiler output, input, and launch configuration for each design. Start with a small input that actually takes the sparse path. Apply the same coverage check to the kernels used for E4 timing validation.

| Check | Evidence to collect |
| --- | --- |
| Executed instructions | Inventory the PTX operations reached on each tested path, including shapes, data types, operand forms, predicates, and synchronization variants. Map each to its functional implementation and timing model. Record skipped operations, substitutions, and generic timing fallbacks explicitly. |
| Functional behavior | Run the same inputs against an independent reference. Compare selected IDs under the kernel's tie rule, the resulting KV addresses, and final attention outputs within the specified numerical tolerance. Vary inputs to exercise different winners and boundary paths. |
| Timing behavior | For SM120 paths, compare held-out execution time and contention trends with the 5080. For the proposed baseline and Andante, use matched-scale RTL runs to compare index visibility, barrier release, traffic and stalls under backpressure (E11), then compare full-kernel cycles where E12 covers the same workload. |

Use the Vortex/Allegro and Andante resource configurations as the points of comparison. Report whole-kernel speedup only for paths with verified functional execution and a timing comparison covering the claimed scope. If a critical instruction or timing dependency is missing, identify it and limit simulation results to the verified fragment. Base representative full-kernel comparisons on E12 when both RTL designs execute the workload correctly. Preserve the scope of that RTL configuration in the result.

Model Indexer QK latency, peak throughput, and initiation interval. Give indexer SRAM a capacity, bank organization, and read/write bandwidth. Model TopK input rate and the delay until final indices are readable. Implement finite dispatch queues, completion, barriers, dependency checks, and arbitration between indexer transfers and KV gathers. A blocked consumer must exert backpressure through this path. Use implementation-derived timing to refine the simulator, as in the SoL evaluation. [Better Call SoL, Fig. 5](https://lca.ece.utexas.edu/pubs/nag_micro26.pdf)

### Architecture comparisons

| ID | Configuration | Question |
| --- | --- | --- |
| B0 | Blackwell-style baseline, original kernel | How fast is the starting implementation? |
| B1 | Same hardware, optimized software with warp specialization and legal overlap | How much can software recover? Use B1 as the primary speedup denominator. |
| B2 | B1 with additional Tensor Core capacity | Would the same area be better spent on shared compute? |
| B3 | B1 with higher on-chip memory bandwidth | Would extra bandwidth deliver the same benefit? |
| P1 | Baseline plus dedicated Indexer QK, software TopK | What does moving scoring off the shared Tensor Cores buy? |
| P2 | P1 plus streaming TopK | What does hardware selection add with cross-group asynchronous overlap disabled? |
| P3 | P2 with the full asynchronous pipeline | What does overlap across independent query groups add? |

Use the same inputs, precision, candidate rules, tie-breaking, KV layout, and output boundary within each comparison. Match P1 and P2 scheduling when isolating TopK. Size B2 and B3 against the incremental area measured for P3 in Level 3 and report any residual area difference. Check selected indices and attention outputs before reporting whole-kernel speedup, unit utilization, queue stalls, or memory traffic.

### Initial design-space sweep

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

Use supported combinations for each workload. Separate precision sweeps from fixed-precision architecture comparisons. For FP4 in particular, report TopK recall against the higher-precision reference and downstream model quality alongside speedup. Look for the point at which faster scoring shifts the bottleneck to selection, gather, or attention.

## Level 3. Implement and evaluate the hardware

Integrate the target operations into Vortex and compare two synthesizable configurations. In the baseline, Vortex supplies SIMT execution, warp scheduling, and the register file. Allegro supplies the Blackwell-style asynchronous Tensor Core subsystem. The proposed configuration adds Andante's indexer, selector, and controller. Expose the operations and synchronization needed by the representative kernel through RISC-V instructions or intrinsics. Run RTL development checks on the RTX 5080 host. [Vortex](https://github.com/vortexgpgpu/vortex) · [Virgo RTL methodology](https://people.eecs.berkeley.edu/~ysshao/assets/papers/virgo-asplos2025.pdf)

| Experiment | Procedure and evidence |
| --- | --- |
| Functional verification | Compare modules with Python or C++ golden models. Exercise barrier phase changes, full queues, read-after-write hazards, backpressure, and concurrent operations in randomized subsystem tests. Check final indices and complete kernel outputs against PyTorch or CUDA. |
| RTL and simulator cross-validation | Run the same small workload with matched warp/core counts, compute rates, SRAM capacity and bandwidth, queue depths, and memory response timing. Compare command completion, index visibility, barrier wait, queue occupancy, utilization, and kernel cycles. Attribute timing differences to shared subsystem behavior or to the distinct front ends. |
| Kernel performance | Run representative complete kernels in Verilator. Report cycle speedup as baseline cycles divided by Andante cycles. When clocks differ, also report each design's runtime as cycles divided by its achieved frequency. |
| ASIC power, performance, and area | Match the process, target clock, SRAM macros, and activity workload. Report total SM area and incremental area, critical path and maximum frequency, dynamic and leakage power, energy per kernel, throughput/mm², and throughput/W. An SRAM-CIM variant needs macro area, delay, and access energy in addition to synthesized control logic. |
| U250 FPGA prototype | Scale the design to fit while preserving the ratios among indexer throughput, Tensor Core throughput, shared-memory bandwidth, and external bandwidth. Verify results, asynchronous overlap, and cycle counts on the board. Report resource use, post-route frequency, and runtime for both designs. |

Use the RTL timing differences to refine Level 2, then check the revised model on held-out workloads or backpressure patterns before exporting latency profiles. Report the remaining error for the shared subsystem and for the whole kernel separately.

## Level 4. Evaluate end-to-end inference serving

Export paired baseline and Andante latencies for complete operator paths supported by E5 and the timing checks in Level 3. Mark uncovered shapes or phases as missing. A fragment timing cannot supply a complete operator profile. Key each pair by model, phase (prefill or decode), batch size, context length, query length or prefill chunk, TopK, precision, and parallel configuration. Time the full interval from Indexer QK through TopK and KV gather to the sparse attention output. Count that interval once so that overlapping stages contribute their actual elapsed time. Use baseline timings for phases outside the implemented optimization.

Feed the profiles into LLMServingSim 2.0. First check whether the target DeepSeek profile supports ordinary scheduled serving or only explicit duration-trace replay. Exercise the model catalog, latency lookup, and KV-cache capacity accounting with a small request. Extend missing support before drawing conclusions about scheduling or saturation. [LLMServingSim 2.0](https://github.com/casys-kaist/LLMServingSim) · [Profile bundle contract](https://llmservingsim.ai/docs/profiler/output-bundle)

| Serving experiment | Paired comparison |
| --- | --- |
| Workload and scheduling | Use identical request streams, memory capacity, continuous batching, chunked prefill, and tensor/expert parallel settings. Change only the affected latency and resource models. |
| Load sweep | Use input lengths of 4K, 16K, 32K, 64K, and 128K tokens and output lengths of 128, 512, and 1,024. Increase the arrival rate from light load to saturation. |
| User latency and capacity | Report time to first token (TTFT), time per output token (TPOT), the request-latency CDF and P99, and throughput. State the service-level objective (SLO) and count requests meeting it per second as goodput. Report energy per token when energy estimates cover the serving workload. |

## Experiment inventory

P0 covers the core architecture and implementation claims. P1 extends the study to sensitivity, a board prototype, and serving. Promote E14 to P0 if the FPGA demonstration becomes a required deliverable.

| ID | Experiment | Platform | Priority |
| --- | --- | --- | --- |
| E1 | Full-batch software baseline profiling | RTX 5080 | P0 |
| E2 | Resource contention | RTX 5080 | P0 |
| E3 | Microarchitecture measurements | RTX 5080 | P0 |
| E4 | SM120 model validation against RTX 5080 measurements | FlashGPU-Sim and RTX 5080 | P0 |
| E5 | Target-kernel coverage and validated performance comparisons | FlashGPU-Sim | P0 |
| E6 | Architecture ablations | FlashGPU-Sim | P0 |
| E7 | Design-space exploration | FlashGPU-Sim | P0 |
| E8 | Sensitivity analysis | FlashGPU-Sim | P1 |
| E9 | Baseline and Andante RTL integration | Vortex and Allegro | P0 |
| E10 | Functional verification | Verilator | P0 |
| E11 | RTL and simulator cross-validation | Verilator and FlashGPU-Sim | P0 |
| E12 | RTL kernel performance | Verilator | P0 |
| E13 | Power, performance, and area | ASIC synthesis and macro models | P0 |
| E14 | FPGA prototype | Xilinx U250 | P1 |
| E15 | End-to-end serving | LLMServingSim 2.0 | P1 |

## Development order

1. Profile the full-batch software baseline on the RTX 5080 and identify the candidate bottleneck.
2. Validate the SM120 model against the RTX 5080 and start Vortex/Allegro integration in parallel. Check three feasibility questions early: can FlashGPU-Sim execute the target kernel through its data-dependent gather, can a Vortex kernel issue an Allegro operation and observe completion, and can LLMServingSim schedule the target model with a shape-specific profile?
3. Explore supported workload paths and Andante configurations in the execution-driven model and choose a design for RTL.
4. Implement that design, verify its outputs, synthesize it, and evaluate the FPGA prototype at the chosen priority.
5. Refine simulator timing and area-matched controls from RTL results. Repeat the comparisons and export the final workload-dependent latency profiles.
6. Run the paired serving experiments across request lengths and offered loads.
