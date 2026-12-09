# Andante-OpenBPU4

Andante overlaps sparse-attention **selection for the next job** with **attention for the current job** inside one OpenBPU4 CTA. A per-core Indexer streams MXFP4 Keys, issues two K64 halves per score on the existing dot array, selects exact winners and publishes logical IDs through a local phase barrier. Software gathers BF16 KV through the existing DXA. Each core owns its jobs from submission through output.

This proposal targets the [OpenBPU4 baseline](../openbpu4/proposal.md) and [RTL specifications](../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#module-index) from PR #37, with per-module Andante RTL contracts in the [Indexer RTL specifications](rtl_specs/openbpu4_idx_top.md#module-index). It covers MiniMax M3 MSA, DeepSeek V4 Flash CSA and the reduced E14 acceptance fixture. It contains no RTL or measured performance results.

| Design question | Reference |
| --- | --- |
| Which operations overlap, and how are resources shared? | [Architecture, dataflow and arithmetic](proposal.md) |
| How does software submit work, wait, map data and consume the list? | [Instruction, descriptor, ownership and kernel schedules](supported_instructions.md) |
| How many lanes, banks, tags and selector engines are needed? | [Sizing, service limits and predicted cycles](analysis.md) |
| How can a reviewer reproduce or change the assumptions? | [Executable cycle formulas](model.md) |
| Which modules change, and what must pass before timing? | [RTL ownership, U250 planning and acceptance](verification.md) |
| Which baseline boundaries need special care? | [Integration issues and minimal witnesses](verification.md#4-baseline-issues-affecting-integration) |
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

The primary risk is contention on the shared memory path. Each cold line consumes a request and a fill grant. The [128 Ki prefill examples](analysis.md#6-fill-steady-state-and-drain) predict M3 speedups of **1.30× on Sim** and **1.39× on FPGA** against a specified grouped native schedule. The corresponding estimates fall to **1.08× and 1.21×** when native scoring is priced at its cold-read or issue floor with free software selection. Different service assumptions can erase the gain. The proposal includes a slowdown case and explicit controls for a faster native implementation.

Start verification with [E14](verification.md#e14). Check exact scores, IDs, BF16 outputs, transaction counts and fresh CTA state before interpreting overlap counters. A single-job run tests the producer and its dependency. A multi-job CTA is needed to demonstrate the pipeline.
