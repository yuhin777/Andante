# Streaming Indexer

Use [the architecture and timing contract](../streaming.md) for the
two-row Indexer in the Andante build. Native and Andante use the same
[processor manifest](../../../openbpu4/rtl/files.f). Set `ENABLE_FOLD`
to zero for Native and one for Andante.

| Path | Responsibility |
| --- | --- |
| [Core-local control and arithmetic](../../../openbpu4/rtl/folded/) | Validate the descriptor, acquire the shared K64 lanes, compute ordered scores and track publication through the last write response |
| [Streaming datapath](../../../openbpu4/rtl/streaming/) | Fill two key slots using four read tags, update one heap per row and publish the selected IDs in ascending order |
| [Cluster and memory system](../../../openbpu4/rtl/core/) | Order native and Indexer traffic, latch faults and complete or abort the launch |

The [scorer](../../../openbpu4/rtl/folded/openbpu4_fold_score.sv)
issues one D128 dot per clock during each active phase. Each K64 lane
uses two [D32 banks](../../../openbpu4/rtl/folded/openbpu4_cim_d32.sv).
A bank reads Q once for a pair of adjacent keys and reduces four products
locally before forming the signed partial sums. The same lanes serve
native FP4 commands outside the scan.

Start with the [RV64 interface](supported_instructions.md), then check
[batch visibility](../batch.md), [verification](streaming-tests.md) and
[ASIC bindings](../../../openbpu4/asic/README.md). Use the
[release archive](../releases.md) to reconstruct an earlier design.
