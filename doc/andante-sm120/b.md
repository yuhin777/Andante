# Andante B on SM120

B adds a memory-side Indexer and two exact TopK slices to each group of four logical SMs. The original RTX 5090 SM executes the attention consumer, including its KV gathers, matrix multiplies and softmax. Its tensor pipelines, supported precisions, registers and shared memory retain the publication model's capacities and timing. The endpoint competes with SM traffic on the existing interconnect, L2 and DRAM paths.

## Placement and sizing

| Resource | Provision per four SMs | Sharing |
| --- | --- | --- |
| Indexer | One dual-format D128 dot pipeline, up to 16 FP4 or 8 FP8 vector dots per core clock | All four submission slots share the pipeline. These are alternative full-width rates. |
| Index SRAM | 64 KiB, including two 32-record × 144-byte Key tile banks (9 KiB total) | Q and per-head weights use the remaining 55 KiB. Local Q/metadata reads have a 1,152 B/clock budget. Key reads supply up to 144 B/clock with same-cycle broadcast for an identical record. |
| TopK | Two independent slices, each with 96 KiB and a 32 B/clock local port | Each pair of SM slots shares one slice. A slice sorts runs of 32 and merges with retained winners, emitting up to one winner per clock after priming. |
| Domain link | 64 B/clock | Remote-slot Q delivery, cross-pair score records and result delivery share the link. |
| Memory injection | Up to five 32-byte sectors per core clock, at most 32 outstanding per domain | Interconnect credits, L2 and DRAM service can lower the delivered rate. |

The ratio of one Indexer to two TopK slices is a hardware provisioning choice. A slot identifies a row's destination and owning rank slice. It does not dedicate an SM to scoring or selection. Four SMs therefore share 256 KiB of added SRAM in total. The 170-SM preset instantiates 43 domains; two slots are addressable in the final domain.

## Producer and consumer ordering

An ordinary CUDA producer publishes descriptor addresses through global stores. At the producer's completion the endpoint fetches the descriptors and input vectors through the memory hierarchy. The Indexer and rank slices progress independently subject to capacity and port arbitration. The rank owner writes the selected IDs to device memory and waits for their acknowledgments before publishing the row's count and generation. The generation is the consumer's readiness condition for that row.

The asynchronous submission entry allows a consumer to poll one row while another row is still ranking. The fenced entry provides a kernel-stream boundary for a consumer that needs the complete batch. One device-wide submission window can be live at a time. These submission modes use the ordinary CUDA instruction path. The model implements the device interface at the producer-kernel boundary and does not require a PTX extension.

The [model guide](../../model/andante-b/README.md) specifies the descriptor layout, row lifetimes, score formats, tie ordering, cycle accounting, build command and asynchronous completion regression.
