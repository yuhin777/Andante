# Andante-OpenBPU4

**Two queries share a key stream. Four 32-term SRAM slices issue one complete D128 dot per compute clock.** The indexer starts the next key while the previous key finishes reduction. It drains once per 16 keys and selects exact Top-k in private SRAM. Native software prepares the inputs, translates IDs, gathers KV and runs attention.

At the [Blackwell-style OpenBPU4 hardware point](../openbpu4/proposal.md), the two native K64 lanes already supply 128 MXFP4 products per core per clock. The indexer adds another 128. This doubles installed product width and allows independent attention work. Count both paths in the area and power comparison.

Use **one two-core implementation** for [ASIC PPA and FPGA validation](experiments.md). [Andante-SM120](../andante-sm120/README.md) supplies the simulation reference for the algorithm. The hardware port changes the schedule, tile size, descriptor and memory interface.

| Operation | Andante-SM120 simulation | Andante-OpenBPU4 target |
| --- | --- | --- |
| Reuse of a streamed key | Eight adjacent queries | Two adjacent queries |
| Q-resident products | 64 parallel 32-term slices | Four parallel 32-term slices, one issue per D128 dot |
| Score | Two ordered K64 steps and per-row FP32 reduction | Cascaded low/high K64 stages and separate MUL/FMA and ADD pipelines shared by two rows |
| Exact selection | 32-way split, k+512 slots per row | Eight-way split, k+512 slots per row, reserve a whole group before issue |
| Publication | Per-request completion across SMs | Disjoint DDR outputs, one cluster launch join |
| Default cached prefill | 1,024 rows at 128/256/512 Ki tokens | [Targeted V2 diagnostics](experiments.md#fast-iteration), then [full CSA](experiments.md#full-architecture-evaluation) |

The [original five profiles](../openbpu4/sparse-attention.md#jobs-and-causal-bounds) keep their original D128 vectors, head counts, budgets, causal rules and attention consumers. Compare native and offloaded execution at the **same** workload size. Smaller contexts change the fraction selected and cache behavior.

- [E12](experiments.md) defines the workload for each stage. The dots3 diagnostic adds BF16 token attention to [Fast Iteration](experiments.md#fast-iteration). The [historical matrix](experiments.md#workload-matrix) records prior coverage.
- [Datapath](proposal.md) follows one tile through the folded scorer and selector.
- [Programming model](supported_instructions.md) defines submission, ownership and recovery.
- [Storage and service](analysis.md) derives 43.625 KiB per core and the service required to sustain the pipeline.
- [Verification](verification.md) includes executable CPU checks and the remaining hardware gates.

## What runs today

The [baseline build](../../integration/openbpu4/baseline/README.md) defaults to `ENABLE_IDX=0`. Setting `ENABLE_IDX=1` instantiates the [revision 1 RTL](../../rtl/openbpu4/andante/). It scores **one CSA row** with the native K64 lanes and publishes up to 512 IDs in SMEM by a local phase flip. Use its [instruction contract](revision-1.md), [module specifications](rtl_specs/openbpu4_idx_top.md#module-index), [cycle model](model.md) and [BF16 E12 replay](../../experiments/level3-rtl/e12-kernel-performance/csa/) together.

The [superseded revision 2 proposal](https://github.com/yuhin777/Andante/blob/f229cfa36bf5483fc87166c63b4d33ffc11e6034/doc/andante-openbpu4/proposal.md) also borrowed K64 and used SMEM for selection. Its [CPU example](../../test/openbpu4_andante/mxfp4_contract.py) illustrates the input layout and native schedule. The [earlier eight-row port](https://github.com/yuhin777/Andante/blob/7a3e169c5535fdf8aa10e8d3823aa3096fc2a1b1/doc/andante-openbpu4/proposal.md) and this two-row design are proposals. The [E7 behavioral arrays](../../experiments/level2-sm120/e07-design-space/README.md#digital-sram-cim) are component references.
