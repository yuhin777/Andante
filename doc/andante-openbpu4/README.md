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
- [Verification](verification.md) covers CPU checks, Verilator tests, XRT probes and synthesis checks.

## What runs today

The [native build](../../integration/openbpu4/baseline/README.md) defaults both feature parameters to zero. Set `ENABLE_FOLD=1` for [two-row RTL](../../rtl/openbpu4/folded/) and use the [paired E12 replay](../../experiments/level3-rtl/e12-kernel-performance/folded/README.md). Both builds retain the native K16 and corrected K64 paths. The [RTL review](../openbpu4/rtl-review.md) maps each contract to its implementation and tests.

`ENABLE_IDX=1` alone selects the [revision 1 regression](../../rtl/openbpu4/andante/). It scores one CSA row on shared K64 lanes and publishes IDs in SMEM. Keep its [ISA](revision-1.md), [modules](rtl_specs/openbpu4_idx_top.md#module-index), [cycle model](model.md) and [BF16 replay](../../experiments/level3-rtl/e12-kernel-performance/csa/) together.

Revision 2 and the earlier eight-row port are historical proposals. The [E7 behavioral arrays](../../experiments/level2-sm120/e07-design-space/sram-cim/) remain component references. The current design models SRAM with adjacent digital compute. Memory macro characterization, target frequencies and physical resource costs are open.
