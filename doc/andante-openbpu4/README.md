# Andante-OpenBPU4

Andante overlaps sparse-attention **selection for the next job** with **attention for the current job** inside one OpenBPU4 CTA. A per-core Indexer streams MXFP4 Keys, issues two K64 halves per score on the existing dot array, selects exact winners and publishes logical IDs through a local phase barrier. Software gathers BF16 KV through the existing DXA. Each core owns its jobs from submission through output.

The [OpenBPU4 core](../../rtl/openbpu4/baseline/) and [optional IDX modules](../../rtl/openbpu4/andante/) share one build. The [integration contract](rtl_specs/openbpu4_idx_top.md#enable-idx-delta) preserves `ENABLE_IDX=0` as the default. Both configurations use the same pipelined SIMT FPU. The [CSA replays](../../experiments/level3-rtl/e12-kernel-performance/csa/) exercise the production cluster from prepared inputs through all 64 output heads. The [trimmed MSA replays](../../experiments/level3-rtl/e12-kernel-performance/msa/) cover eight attention heads and check BF16 output. Full-scale MSA estimates remain analytical. E14 uses a reduced diagnostic kernel.

| Design question | Reference |
| --- | --- |
| Which operations overlap, and how are resources shared? | [Architecture, dataflow and arithmetic](proposal.md) |
| How does software submit work, wait, map data and consume the list? | [Instruction, descriptor, ownership and kernel schedules](supported_instructions.md) |
| How many lanes, banks, tags and selector engines are needed? | [Sizing, service limits and predicted cycles](analysis.md) |
| How can a reviewer reproduce or change the assumptions? | [Executable cycle formulas](model.md) |
| Which modules change, and what must pass before timing? | [RTL ownership, U250 planning and acceptance](verification.md) |
| Which baseline boundaries need special care? | [Integration issues and minimal witnesses](verification.md#4-baseline-issues-affecting-integration) |
| How does the host distinguish images and read the last CTA, run totals and errors? | [AXI4-Lite register map](rtl_specs/openbpu4_idx_top.md#csr-map) |
| What are the port, timing, and `ENABLE_IDX = 1` integration contracts per module? | [Indexer module specifications and ENABLE_IDX delta](rtl_specs/openbpu4_idx_top.md#module-index) |

## First implementation point

| Per core unless stated | Sim | FPGA |
| --- | ---: | ---: |
| Cores per cluster | 4 | 2 |
| Retained K16 / K64 units | 4 / 4 | 2 / 2 |
| FP32 multiply/FMA lanes + separate adder for CSA | 2 + 1 | 1 + 1 |
| Independent 64 B read tags for the Indexer | 4 | 4 |
| Private operand / winner / incoming rank bytes | 6,784 / 4,096 / 2,048 | 6,784 / 4,096 / 2,048 |
| Reserved existing SMEM for descriptor and lists | 4,224 B | 4,224 B |
| Cluster L2 / shared MSHRs | 256 KiB / 16 | 128 KiB / 16 |

The [SIMT FPU](analysis.md#scalar-service) keeps up to eight warp instructions live per core. Both profiles can start independent FMAs two clocks apart under the shared fetch/execute limit. The U250 divider occupies the input for eight enabled clocks. Native scoring and both BF16 attention paths use this service. The [dedicated CSA reducer](rtl_specs/openbpu4_idx_reduce.md#fp32-pipeline) retains seven-stage FP32 arithmetic at II 1 and earliest group intervals of 648 cycles on Sim and 1,160 on FPGA.

Use the [replay-calibrated CSA comparison](model.md#replay-calibrated-csa-model) for current work. Transposing native K64 operands puts all heads of a Key in one lane. Independent warps read alternate TMEM result banks and reduce while the producer issues more MMA work. A global radix cutoff replaces the earlier repeated merges. Report separately how much time changes with the producer, and how much lookahead hides. The earlier [analytical table](analysis.md#6-fill-steady-state-and-drain) remains a reference for MSA and for understanding the previous CSA assumptions.

Start verification with [E14](verification.md#e14). Check exact scores, IDs, BF16 outputs, transaction counts and fresh CTA state before interpreting overlap counters. A single-job run tests the producer and its dependency. A multi-job CTA is needed to demonstrate the pipeline.
