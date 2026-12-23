# Andante-OpenBPU4

**Each core has two Digital SRAM-CIM blocks.** The [FP4 scorer](proposal.md#digital-sram-cim-fp4-scorer) reuses each Q read across two adjacent keys and retains both keys for two rows. The [Top-K selector](proposal.md#digital-sram-cim-top-k-selector) keeps each row’s candidates in private SRAM and exports only the selected IDs. An ordered FP32 reduction connects the two blocks.

```mermaid
flowchart LR
    Q["Resident Q and streamed K"] --> D["Digital SRAM-CIM FP4 Scorer"]
    D -->|"D128 dots"| R["FP32 reduction"]
    R -->|"Rank and ID"| S["Digital SRAM-CIM Top-K Selector"]
    S -->|"IDs in ascending order"| W["ID writer"]
    W --> L["Shared L2 · arbitration before one Tag read"]
    L -->|"Q, keys and metadata"| Q
```

Here Digital SRAM-CIM includes bank-local digital near-memory computing. Both blocks use ordinary SRAM arrays with synchronous full-word reads. Per-bank digital logic operates on the read data. Neither block performs arithmetic in bitcells or on bitlines. Native software prepares inputs, translates IDs, gathers KV and runs attention.

| Digital SRAM-CIM block | Resident state per core | Local computation per bank | Shared computation across banks |
| --- | --- | --- | --- |
| [Scoring SRAM-CIM Bank](../../../openbpu4/rtl/folded/openbpu4_cim_d32.sv) × 4 | Each bank holds 128 × 128-bit Q words | 32 FP4 products, four-product sums, two D16 reductions | Two K64 lanes align and accumulate. The ordered FP32 reducer combines heads into ranks. |
| [Top-K SRAM-CIM Bank](../../../openbpu4/rtl/folded/openbpu4_cim_topk_bank.sv) × 8 | Each bank holds 640 × 51-bit rank and ID records | Select a rank bit, qualify the lane and form high and low mask bits | One eight-input popcount, cutoff decision and stable compaction controller serve both rows. |

At the [Blackwell-style OpenBPU4 hardware point](../proposal.md), the two native K64 lanes already supply 128 MXFP4 products per core per clock. The indexer and native FP4 MMA share those lanes in the two-core attention profile. Native K16 and K32 can overlap a scan. The hardware reserves the K64 inputs from the edge after group launch through the last rank slot.

The [L2 client](../rtl_specs/cache/openbpu4_l2_cache.md#admission-and-synchronous-lookup) uses one request position per core. Input fetch and ID export use that position in disjoint phases. The writer waits for every B response. A subsequent launch may consume the IDs after the cluster drains and publishes success.

Use **one two-core implementation** for [ASIC PPA and FPGA validation](experiments.md). [Andante-SM120](../../sm120/README.md) supplies the simulation reference for the algorithm. The hardware port changes the schedule, tile size, descriptor and memory interface.

| Operation | Andante-SM120 simulation | Andante-OpenBPU4 target |
| --- | --- | --- |
| Reuse of a streamed key | Eight adjacent queries | Two adjacent queries |
| Q-resident products | 64 parallel 32-term slices | Two pairs of 32-term slices with staggered Q reads |
| Score | Two ordered K64 steps and per-row FP32 reduction | Cascaded low/high K64 stages and separate MUL/FMA and ADD pipelines shared by two rows |
| Exact selection | 32-way split, k+512 slots per row | Eight 640 × 51-bit 1RW banks, k+512 slots per row and eight-way radix filtering |
| Publication | Per-request completion across SMs | Disjoint DDR outputs, one cluster launch join |
| Evaluation scope | 1,024 rows at 128/256/512 Ki tokens | [Paired diagnostics](experiments.md#fast-iteration), [full CSA](experiments.md#full-architecture-evaluation) and [seven stream profiles](experiments.md#extended-evaluation) |

The [seven profiles](../sparse-attention.md#jobs-and-causal-bounds) keep their original D128 vectors, head counts, budgets, causal rules and attention consumers. Compare native and offloaded execution at the **same** workload size. Smaller contexts change the fraction selected and cache behavior.

- [E6–E8](experiments.md) define the paired kernel, ASIC and board comparisons. The dots3 diagnostic adds BF16 token attention to [Fast Iteration](experiments.md#fast-iteration). The [workload matrix](experiments.md#workload-matrix) separates full-head streams from historical index-only coverage.
- [Datapath](proposal.md) follows one tile through the folded scorer and selector.
- [Programming model](supported_instructions.md) defines submission, ownership and recovery.
- [Storage and service](analysis.md) derives 43.625 KiB per core and the service required to sustain the pipeline.
- [Verification](verification.md) covers CPU checks, Verilator tests, XRT interfaces and synthesis checks.

## What runs today

Both images use [the same V2 sources](../../../openbpu4/rtl/files.f) and [attention profile](../workload-contract.md). Native sets `ENABLE_FOLD=0`. Andante sets `ENABLE_FOLD=1` and adds one [two-row engine](../../../openbpu4/rtl/folded/) to each core. The XRT capability is bit 30 at `0x064`. A launch with zero scan rows leaves scanning and selection idle. Native FP4 MMA can still use the shared K64 lanes.

Use each run’s own revision for measured results. Changes to candidate word organization affect memory accesses, physical mapping and timing.

Each D32 slice retains a pair of K words and registers four-product sums before independent D16 reductions. Distinguish the architectural comparison with Native from a circuit comparison with equally optimized nearby digital logic.
