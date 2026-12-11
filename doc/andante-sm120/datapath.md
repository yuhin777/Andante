# SM120 asynchronous indexer hardware specification

The proposed SM120 extension adds an autonomous producer to each SM of an RTX 5090-class GPU. The producer accepts a tile descriptor for up to four ready query rows sharing an immutable index-key stream. A candidate is a token, pooled group, compressed entry or block. For every eligible candidate of each row, the producer computes its D128 head dots, reduces them to a stored score and submits the score and logical ID to that row's selector. Rows can share a fetched key while retaining their own query, weights, causal frontier, cutoff and result.

The indexer may scan one ready tile while native warps gather selected KV and execute attention for another. For the same row, the gather waits for its exact consumer-ready list and main KV. The hardware interface ends at result publication. [Submission and publication](programming-model.md#submission-and-lifetime) · [Shared target workloads](../workloads.md)

## Physical resources and ownership

| Stage | Added hardware | Interaction with the native SM |
| --- | --- | --- |
| Admission and fetch | Two descriptor slots, a sequencer, address generator, translation request port, tagged read credits, private return queue and two key panels | One warp or device dispatch submits a tile. The scan bypasses native warp issue, LSU issue and CTA shared memory. Its memory requests still pass through translation, the fabric, L2 and the memory controllers. |
| Dot and reduction | Banked query/scale storage, key broadcast, a dual-format dot array, local accumulation and profile-specific epilogue | The engine sources, issues and retires its own operations. Native FP4, FP8 and BF16 MMA, SIMT pipelines, registers, load/store ports and CTA capacity remain available concurrently. |
| Selection and export | Per-row cutoff and score FIFO, banked winner SRAM, heap updater and output writer with reserved completion credit | A whole-row scan writes compact IDs. A split scan writes scores and global logical IDs. The output writer and native gather share downstream memory service. |
| Native consumer | Original address mapping, KV gather, dequantization and attention kernels | Native warps also perform query preparation, list formatting or shard merging when required by the workload. |

The private sequencer issues tile reads and dot operations from the indexer's operand stores. The SM120 warp register file, CTA shared memory, native tensor issue slots and resident CTA capacity remain available to the native graph. The private storage and dot array are additional per-SM resources. [SM120 baseline resource limits](https://docs.nvidia.com/cuda/blackwell-tuning-guide/)

## Dot array and local storage

A candidate with `H` heads and `Z` key centers requires `128 H Z` MACs per row. The array issues **eight candidates or centers × eight row/head operands** per beat. Each of its 64 lanes consumes 32 FP4 or 16 FP8 feature pairs per issue beat. A full tile provides a design peak of 2,048 FP4 or 1,024 FP8 MACs per SM clock. Each row performs its own dots and ranking even when key reads are shared.

For a full beat, the Q and K sides each supply eight vectors of 32 FP4 values or 16 FP8 values, or 128 B per side before scales. Broadcast each vector along the opposite array dimension. Retain a key panel across row and head passes and retain queries across candidate panels. Bank each operand store by vector and hold the associated scales locally. Two four-head Qwen rows sharing a key can fill the eight row/head lanes. Mask unused lanes and causal tails.

| Per-SM storage at the initial design point | Capacity and limiting case |
| --- | --- |
| Query values and scale/weight records | 16 KiB of packed Q payload and 4 KiB for its scales and weights. Admit a tile only if both byte counts fit. |
| Key panels | Two 2 KiB private panels. A panel holds eight D128 center vectors and their supported scale metadata. Fetch, translate and validate only required locations, including partial pages. Consume all uses before overwrite. |
| Exact winners | Eight pages of 512 eight-byte (score, ID) tuples, 32 KiB in total. Reserve `ceil(k/512)` pages per active row for ordinary budget `k > 0`. Up to four Top-512 rows or two Top-2048 rows can share a scan. |
| Other state | One active descriptor and one pending descriptor, row masks, up to four row contexts, 16 pending scores per row, accumulator and scale latches, memory and output credits, status and generation tags. Size outstanding transactions against latency and available service. |

The private SRAM totals 56 KiB per SM before pipeline state, tags, ECC and banking overhead. Result slots and cross-shard tuples occupy separately allocated device memory. Two 2,048-entry slots for 32-bit IDs occupy 16 KiB there. The runtime retains these buffers until their last reader releases them.

A D128 MXFP4 key contains 64 B of packed values and four scale bytes. A 32-head, single-center row uses 4,096 MACs per candidate. At full FP4 issue, a scan that reuses each key across `R` rows consumes `34/R` new key bytes per SM clock at the panel input. L2 hits can supply this traffic. Requests that miss proceed to the memory controllers.

## Arithmetic and exact selection

The profile binds packed format, scale layout, accumulation boundaries, head and center order, intermediate rounding, stored-score type and tie order. Preserve the specified precision until each rounding point when several beats implement one numerical group. MXFP4 uses E2M1 values with UE8M0 scales per 32 features. M4 NVFP4 uses E2M1 values with E4M3 scales per 16 features and its specified global scale. FP8 profiles carry their own scale metadata. The engine accepts only implemented profiles. [Per-model numerical contracts](../workloads.md)

The epilogue implements weighted ReLU sums, an unweighted ReLU sum and a maximum across heads and centers. Retain the required BF16 or FP32 chains for a weighted profile. Signed weights may make a final score negative. For M4 take the maximum of the valid dots first, apply the positive score scale and round at the end. The maximum ranges over valid centers and lanes only, including when every valid score is negative. A finite FP16 or BF16 logit widens exactly into the selector's FP32 score field. Rank by the declared signed score, normalizing equal signed zeros when required, then the pinned logical-ID tiebreak. The profile fixes admitted finite inputs and exceptional-score policy before offload.

A bounded implementation keeps a min-heap with the worst retained tuple at its root. Before fill, insert each eligible tuple. At capacity, a tuple can displace the root only if it outranks it. The full heap's cutoff can only improve. A cached old cutoff can discard losers early. Recheck every shortlisted tuple against the committed root before updating. Keep one writer per row, and backpressure the reducer and the private fetcher when its FIFO fills. A repeated stall accepts the score once. Drain the last update before export.

The shared updater receives one 64-bit winner-SRAM read **or** write per SM clock. A heap replacement at depth `d = floor(log2 k)` uses up to `3d + 1` grants for child reads, moves and the final write. At `k = 2048` this is up to 34 grants before response latency or arbitration. Cutoff rejections consume no heap grant. A continuously improving stream can replace the root on every candidate. Initialization, updates and tuple readback share the port, and a full row FIFO backpressures scoring.

## Shared service and forward progress

Keep a separate index queue at the SM injection port, cap outstanding index reads and bytes per time window, and reserve return and result-store credits before issuing a read tile. Scan input can bypass the native L1 and use low-allocation streaming policy in L2 where the implementation supports it. Give demand KV and ordinary native traffic priority under pressure. Limit speculative scan distance, then age or reserve service for an accepted job whose output is needed so lookahead cannot starve it. Rate caps apply across active SMs at the shared bottleneck. A priority bit at a single SM cannot undo an outstanding DRAM burst or an L2 eviction.

The fetch sequencer may issue multiple tagged reads for the active descriptor. It can reuse a working panel only after its last dot read. A returned transaction must have reserved destination or return-queue space. The read-credit limit and return queue bound the bytes in flight independently of the two working panels. The runtime may reduce lookahead or choose serialized or native execution when both paths contend for memory service. [Dispatch and progress](programming-model.md#from-ready-rows-to-native-attention)
