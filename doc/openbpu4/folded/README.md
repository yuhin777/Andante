# Andante-OpenBPU4

**Two queries share a key stream. Four 32-term SRAM slices issue one complete D128 dot per compute clock.** The indexer starts the next key while the previous key finishes reduction. It drains once per 16 keys and selects exact Top-k in private SRAM. Native software prepares the inputs, translates IDs, gathers KV and runs attention.

At the [Blackwell-style OpenBPU4 hardware point](../proposal.md), the two native K64 lanes already supply 128 MXFP4 products per core per clock. The indexer and native FP4 MMA share those lanes in the two-core attention profile. Native K16 and K32 can overlap a scan. The hardware reserves the K64 inputs from the edge after group launch through the last rank slot.

Use **one two-core implementation** for [ASIC PPA and FPGA validation](experiments.md). [Andante-SM120](../../sm120/README.md) supplies the simulation reference for the algorithm. The hardware port changes the schedule, tile size, descriptor and memory interface.

| Operation | Andante-SM120 simulation | Andante-OpenBPU4 target |
| --- | --- | --- |
| Reuse of a streamed key | Eight adjacent queries | Two adjacent queries |
| Q-resident products | 64 parallel 32-term slices | Two pairs of 32-term slices with staggered Q reads |
| Score | Two ordered K64 steps and per-row FP32 reduction | Cascaded low/high K64 stages and separate MUL/FMA and ADD pipelines shared by two rows |
| Exact selection | 32-way split, k+512 slots per row | Eight-way split, k+512 slots per row, reserve a whole group before issue |
| Publication | Per-request completion across SMs | Disjoint DDR outputs, one cluster launch join |
| Evaluation scope | 1,024 rows at 128/256/512 Ki tokens | [Paired diagnostics](experiments.md#fast-iteration), [full CSA](experiments.md#full-architecture-evaluation) and [seven stream profiles](experiments.md#extended-evaluation) |

The [seven profiles](../sparse-attention.md#jobs-and-causal-bounds) keep their original D128 vectors, head counts, budgets, causal rules and attention consumers. Compare native and offloaded execution at the **same** workload size. Smaller contexts change the fraction selected and cache behavior.

- [E12](experiments.md) defines the workload for each stage. The dots3 diagnostic adds BF16 token attention to [Fast Iteration](experiments.md#fast-iteration). The [workload matrix](experiments.md#workload-matrix) separates full-head streams from historical index-only coverage.
- [Datapath](proposal.md) follows one tile through the folded scorer and selector.
- [Programming model](supported_instructions.md) defines submission, ownership and recovery.
- [Storage and service](analysis.md) derives 43.625 KiB per core and the service required to sustain the pipeline.
- [Verification](verification.md) covers CPU checks, Verilator tests, XRT interfaces and synthesis checks.

## What runs today

Both images use [the same V2 sources](../../../openbpu4/rtl/files.f) and [attention profile](../workload-contract.md). Native sets `ENABLE_FOLD=0`. Andante sets `ENABLE_FOLD=1` and adds one [two-row engine](../../../openbpu4/rtl/folded/) to each core. The XRT capability is bit 30 at `0x064`. A launch with zero scan rows leaves the engine idle.

The shared design changes the hardware relative to the archived measurements. Use each run’s own revision for any measured result.

Each D32 slice retains its K word and registers four-product sums before independent D16 reductions. Full Q words feed digital logic. The model assumes no arithmetic inside a bitcell. Distinguish the architectural comparison with Native from a circuit comparison with equally optimized nearby digital logic.
