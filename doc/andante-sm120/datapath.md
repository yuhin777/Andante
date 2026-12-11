# SM120 asynchronous indexer hardware specification

The extension gives each SM an asynchronous path from packed FP4 index queries and keys to exact ranked IDs. A ready descriptor covers up to four rows sharing an immutable key stream. For each eligible candidate, each row computes its own D128 head dots, reduces them to a score and retains its own winners. A native warp consumes a previous tile once the final IDs and the required main Q/KV are ready. [Software interface](programming-model.md) · [Shared workloads](../workloads.md)

## Physical resources and ownership

The indexer's dense FP4 peak is fixed at **1.00× the stock SM's native FP4 K64 peak at the same clock**. Index Q/K multiplication uses block-scaled FP4. Scale handling, dot accumulation, head reduction and the stored score each follow the wider arithmetic of the selected workload profile. The SM120 implementation uses a private issue and operand path to the existing FP4 K64 arithmetic during eligible intervals. The same K64 arithmetic is budgeted once across its owners. In native mode, the stock frontend retains the full native K64 service.

| Resource | Indexer operation | Native service during overlap |
| --- | --- | --- |
| Command and operands | A sequencer, one active and one pending descriptor, a private fetch queue, tagged reads, operand buffers and a local accumulator let a scan run after its submitter leaves. | Warps retain their normal issue, register-file ports, CTA shared memory and resident CTA capacity. |
| K64 execution | A dedicated ingress supplies packed operands, scales and private accumulation state to the FP4 datapath. Its results return to the indexer. | Every native tensor operation admitted concurrently must retain its stock issue interval and result-ready latency at the same clock with operands ready. Protect the native input, issue, pipeline stages, accumulator and writeback required by that operation. |
| Scoring and selection | A profile-specific reduction, per-row cutoff/FIFO, winner SRAM, heap updater and result writer run on the index path. | Native warps can format full lists, merge shards, gather or dequantize selected KV, and execute attention. |
| Translation and memory | A separate SM injection queue and reserved return/output credits bound index traffic. | Both paths use the shared translation machinery, fabric, L2 and memory controllers. |

Admission requires a hardware-supported combination of tensor operations and a scheduling interval that guarantees K64 availability, including other resident work. A native K64 operation targeting the same execution slots and a full-rate K64 scan cannot both receive the stock peak. In a graph with unprotected K64 demand, use native execution or a serialized phase. Any implementation promising simultaneous full-rate native K64 and indexing must provision and account for separate arithmetic. Likewise, any shared stage that would reduce native BF16 K16 or FP8 K32 service needs its own port or copy for that combination to qualify. The published SM120 instruction shapes and individual peak rates do not establish the physical independence of these stages. [RTX Blackwell GPU architecture, Appendix A](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47) · [CUTLASS SM120 block-scaled operations](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)

## Dot array and local storage

The RTX 5090 sizing point uses `P = 2,048` dense FP4 MACs per SM clock, where one MAC is one multiply-accumulate. Map the native logical `m16n8k64` packet to 16 row/head operands and eight candidate keys. Its 8,192 MACs correspond to one full packet per four SM clocks in aggregate at peak. D128 takes two K64 contributions at the prescribed accumulation boundaries. This mapping defines work and operand demand. Per-partition issue timing and the physical input wiring require an implementation-specific schedule.

One full packet reads 512 B of packed Q values and 256 B of packed K values before scales, or an average **128 B and 64 B per SM clock** at peak if each vector is delivered once per packet. Bank or latch each side to serve the packet's issue burst and supply the scale metadata separately. Keep queries resident across panels and keys resident across head and row passes. Mask inactive row/head and candidate lanes.

| Initial per-SM allocation | Capacity and admission |
| --- | --- |
| Query store | 16 KiB of packed Q plus 4 KiB for scales and weights. Four rows of 64 D128 heads occupy 16 KiB of FP4 values. Check both allocations independently. |
| Key panels | Two 2 KiB working panels. A panel holds eight D128 keys plus their scales. Complete all uses before overwriting it. |
| Exact winners | Twelve pages of 512 eight-byte `(score, logical ID)` tuples, **48 KiB** total. Reserve `ceil(k/512)` pages per row with positive ordinary budget `k`. Four row contexts allow four Top-512 rows or three Top-2048 rows, subject to the input-store limits. |
| Other state | Command and address metadata, four causal frontiers, 16 pending scores per row, scale/accumulator state, read and return credits, status and export credits. |

These three payload SRAM allocations total **72 KiB/SM**. The total excludes the FIFOs, outstanding-return storage, tags, ECC, banking overhead, routing and result buffers in device memory. It also excludes any duplicated K64 pipeline stages. The storage is a first implementation point. A 32 KiB winner store admits two Top-2048 rows and a 64 KiB one admits four. Each additional Top-2048 row consumes 16 KiB and can reuse the current key only if its query and causal frontier are ready for the same stream.

## Key delivery

A D128 MXFP4 key contains `b = 68` bytes, comprising 64 B of packed values and four scale bytes. Let `H` be the index-head count and `R` the number of ready rows sharing that key. For full tiles, sustaining `P` useful MACs/clock needs `P b / (128 H R)` fresh useful bytes per SM clock at the key panels. At causal or partial group boundaries use the union of the rows' eligible keys and count the actual sector transfers separately.

The first design point targets **8 useful key bytes/SM/clock** after cache and transfer losses, including group scales. At P = 2,048 its peak-compute-to-refill ratio is 256 MACs per useful byte. This port targets the completed attention-row interval. For instance, feeding a full-rate 32-head MXFP4 scan at `R=3` would require `11.33` B/clock. Native attention, selection and per-row reuse determine how much of that peak the workload actually needs. The panel rate includes cache hits. The DRAM requirement depends on misses, sector utilization and the traffic from both paths.

Reserve capacity for multiple panels in flight independently of the two working panels. For a target of `B` useful bytes per clock and a loaded return latency of `L` SM clocks, at least `B × L` useful bytes must be in flight across the requester and fabric to sustain that rate. Track transaction and byte credits as well as return destinations, including scale streams. A lower-latency hit and a DRAM miss can require different credit depths. The two working panels alone do not specify the number of outstanding reads.

## Arithmetic and exact selection

The descriptor selects the scale layout, head order, dot and reduction rounding, stored logit and ID tiebreak. The cached-prefill workloads use E2M1 index values with one UE8M0 scale per 32 features. Match each profile's casts, products, accumulation and final score. [Workload arithmetic](../workloads.md)

For each candidate, apply ReLU to each head's dot product and combine the results with the signed head weights. Follow the specified BF16 or FP32 reduction chains and round to the profile's stored score before ranking. Compare signed stored scores and then logical IDs. The implementation admits only verified arithmetic profiles.

Each row keeps a min-heap whose root is its worst retained tuple. Before fill, insert every eligible tuple. At capacity, compare against a cached cutoff, discard definite losers and recheck shortlisted tuples against the committed root. One writer per row owns its updates. The initial shared port grants one 64-bit winner-SRAM read or write per SM clock, including initialization, update and tuple readback. A rejection at the cutoff costs no heap grant. A replacement at depth `d = floor(log2 k)` can take `3d + 1` grants, up to 34 at `k=2048`. Continually improving ranks can replace the root on every candidate. On FIFO backpressure, retain each pending score exactly once and stall scoring and refill. Drain pending updates before export. The port count is a sizing choice with input-dependent service.

## Shared service and forward progress

Cap outstanding index traffic and reserve return and result-store space before issuing a read. Native demand KV has priority under memory pressure. Bound speculative lookahead and reserve progress for an accepted job on which a consumer depends. The memory policy must account for translation misses, eviction and outstanding bursts across SMs. The compute-isolation requirement applies to tensor service with operands ready. Shared memory service, dispatch and power/frequency effects still enter completed-row throughput. [Scheduling and publication](programming-model.md#submission-and-lifetime)
