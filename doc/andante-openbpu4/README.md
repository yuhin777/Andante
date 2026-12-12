# Andante on OpenBPU4

**Revision 2 is an architecture target.** One per-core indexer scores a row of the [five MXFP4 cached-prefill workloads](../workloads.md). Native and offloaded execution use the same packed history, ordered scoring contract, logical IDs and attention code. Keep the [Blackwell-style baseline](../openbpu4/proposal.md) intact. Reuse its K64 lanes for the next row while the CTA consumes the current list.

| Start here | Scope |
| --- | --- |
| [Shared software](../openbpu4/sparse-attention.md) | Five causal bounds, byte layout, native M8 and Top-K schedule, mapped attention and output checks |
| [Architecture](proposal.md) | Scoring, selection, storage ownership and backpressure |
| [ISA and runtime](supported_instructions.md) | Version check, descriptor, local phases, two-slot loop and failures |
| [Sizing](analysis.md) | Conditional timing, SRAM and register costs, simpler alternatives |
| [Module contracts](rtl_specs/openbpu4_idx_top.md#revision-2) | Changes to the six IDX modules and their native interfaces |
| [Verification](verification.md) | Executable CPU checks and remaining hardware and kernel gates |

## What runs today

The [checked-in RTL](../../rtl/openbpu4/andante/), [build option](../../integration/openbpu4/baseline/README.md#andante-option), [tests](../../test/openbpu4_andante/) and [E12 replay](../../experiments/level3-rtl/e12-kernel-performance/csa/) implement revision 1. `ENABLE_IDX=1` currently selects that implementation. It accepts a single 64-head CSA row, derives the compressed prefix, keeps 512 IDs and uses a BF16 replay consumer. Its [ABI and software schedule](revision-1.md), [RTL details](rtl_specs/openbpu4_idx_top.md#module-index) and [timing model](model.md) remain specific to those binaries.

Revision 2 replaces that descriptor and selector in a future build. It adds no workload opcode, second tensor array, private winner SRAM or global completion service. A revision 1 replay cannot qualify the new K64 reference, mixed-precision consumers, service bounds or physical implementation.
