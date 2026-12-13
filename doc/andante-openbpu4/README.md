# Andante-OpenBPU4

**The proposed Andante-OpenBPU4 architecture adds one asynchronous indexer to each [OpenBPU4 core](../openbpu4/proposal.md).** It adapts [Andante-SM120](../andante-sm120/README.md) to a two- or four-core RV64 cluster using digital compute-in-memory (SRAM-CIM). Eight neighboring queries share one key stream. One array computes MXFP4 products and partial sums in query SRAM. A second array selects the exact Top-k in candidate SRAM. The native cores still prepare inputs, map the selected IDs, gather KV and run attention.

| Stage | [Blackwell-style baseline](../openbpu4/sparse-attention.md) | [Andante target](proposal.md) |
| --- | --- | --- |
| Scoring | M8N16K64 twice per tile of eight keys and 16 heads, then SIMT reduction | Eight query rows, two heads per row per beat, dedicated K64 alignment and ordered FP32 reduction |
| Selection | A warp merges bounded batches in SMEM | A private 51-bit record array filters, counts and compacts candidates in place |
| Handoff | Consume a local ID list on its owner core | Write disjoint rows of a DDR ID array and join the request once |
| Attention | Native K16, SIMT, TMA and LSU | Same native consumer, optionally alongside the next request's scan |

All [five cached-prefill workloads](../workloads.md) use the same packed operands in both paths. A full request contains 128 eight-row tiles. The proposed implementation stripes them across the cores and uses the cluster launch boundary for completion. It trades flexible SM scheduling for a smaller control interface.

- [Datapath and integration](proposal.md) follow a tile from the descriptor read to the last acknowledged store.
- [Programming model](supported_instructions.md) defines admission, ownership, launch completion and recovery.
- [Storage and service](analysis.md) account for both arrays, selection stops, L2 pressure and relaunch.
- [Verification](verification.md) separates numerical reference checks from the hardware and kernel work still required.

## What runs today

The [baseline build](../../integration/openbpu4/baseline/README.md) defaults to `ENABLE_IDX=0`. Setting `ENABLE_IDX=1` instantiates the [revision 1 RTL](../../rtl/openbpu4/andante/). It scores **one CSA row** with the native K64 lanes and publishes up to 512 IDs in SMEM by a local phase flip. Use its [instruction contract](revision-1.md), [module specifications](rtl_specs/openbpu4_idx_top.md#module-index), [cycle model](model.md) and [BF16 E12 replay](../../experiments/level3-rtl/e12-kernel-performance/csa/) together.

The [superseded revision 2 proposal](https://github.com/yuhin777/Andante/blob/f229cfa36bf5483fc87166c63b4d33ffc11e6034/doc/andante-openbpu4/proposal.md) also borrowed K64 and used SMEM for selection. Its [CPU example](../../test/openbpu4_andante/mxfp4_contract.py) still illustrates the input layout and native schedule. Neither version implements the SRAM-CIM tile interface. The [E7 behavioral arrays](../../experiments/level2-sm120/e07-design-space/README.md#digital-sram-cim) are component references for the port.
