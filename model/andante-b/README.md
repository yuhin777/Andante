# Andante B on the RTX 5090 publication model

Build on Linux with the [publication runtime prerequisites](../rtx5090/).

```bash
bash model/build.sh andante-b /absolute/path/to/new-build
```

The build installs a memory-side scoring and exact selection endpoint alongside the publication RTX 5090 pipeline. The profile selects the board clocks and existing cache, interconnect and DRAM configuration. Ordinary CUDA kernels issue all submission and consumer instructions. Native tensor instructions, shared memory, register files, scheduler and LSU service use the publication timing model.

## Submitting and consuming a row

Use the fixed-width, 80-byte [descriptor](mailbox.h). Format all pointer fields as 64-bit simulator device virtual addresses. Allocate distinct result and completion buffers for outstanding rows. Write the descriptor and operands before the end of the submission kernel. For each row, store its descriptor pointer with one ordinary eight-byte global store to `ANDANTE_B_MAILBOX_BASE + 8 * slot`. Slot numbers are logical destination SMs, starting at zero. The 170-SM preset accepts slots 0–169. The producer kernel's physical CTA placement can differ from its destination slot.

Two C-linkage kernel entry names define the device submission boundary. Each launch can publish one batch with at most one nonzero command per slot. At the producer boundary the endpoint samples its doorbell registers and clears them locally. It issues descriptor reads into the memory hierarchy, then fetches the referenced operands after the descriptor returns.

- `andante_b_submit` holds its stream retirement until every result and completion packet in the batch is acknowledged. Launch an ordinary attention consumer on that stream to gather the selected KV.
- `andante_b_enqueue` retires when the endpoint accepts the batch. Other kernels can execute and observe completion independently for each slot. Poll the generation using `ld.global.cg.u32` and load the payload after observing the expected generation. The simulator's functional global memory publishes IDs before updating the completion words. The request, write acknowledgment and polling paths use the ordinary timing model. Keep descriptors, inputs and destinations live until all relevant consumers finish. Order the next producer after consumption of the preceding batch.

The publication model has one device-wide batch doorbell window. Simultaneously submitting a second batch while the first remains live raises an error. During an active batch, rows progress independently across domains and paired slices. The event that acquires commands is producer-kernel completion. Launch latency, regular producer stores, accelerator service and attention kernel work all count toward a full-operator measurement.

| Descriptor field | Interpretation |
| --- | --- |
| `version, family` | ABI version 1 and a family from the header. |
| `candidates, heads, k, group` | Historical IDs from 0 through candidates−1. M3 uses one query head per command and 128 historical tokens per block. CSA uses 64 heads. The other families use one Key per candidate. K is 1–2,048. Zero historical candidates are legal. |
| `q, keys, weights` | Contiguous D128 vector records and contiguous little-endian FP32 per-head weights. M3 omits weights. QSA supplies unit weights in the fixed-width ABI. A first record has offset zero, including when the base address is sector-unaligned. |
| `forced_id` | The mandatory local M3 block ID, or `UINT32_MAX` to omit it. |
| `ids, completion, generation` | Write up to min(K, candidates) 32-bit historical IDs plus the optional forced ID. Then publish two 32-bit words containing the output count and caller's generation. Initialize the previous generation to a different value before reuse. |
| `scores` | Zero for the normal selection path. A nonzero pointer requests one diagnostic FP32 score per candidate. This path captures the score history in host instrumentation and charges the output sector writes before completion. |

For M3 NVFP4, each vector has 64 packed E2M1 bytes (low nibble first), followed by eight E4M3 scales for groups of 16 elements. For CSA MXFP4, the 64 packed bytes precede four UE8M0 scales for groups of 32. QSA and DSA use 128 E4M3 bytes and a little-endian FP32 per-vector scale. An unscaled vector carries 1.0. QSA sums rectified head scores. DSA weights the rectified scores. CSA uses the ordered native-style 64-head epilogue. M3 ranks the maximum token dot for each complete historical block. Software supplies the visible history and adds any QSA partial-block or CSA window gather at the attention consumer.

QSA and DSA publish descending scores with smaller-ID ties. M3 selects smaller-ID ties, publishes the selected historical IDs in ascending order and appends the mandatory local block when present. CSA prefers larger IDs on score ties and publishes the winners in ascending ID order.

## Clock and storage model

Each four-SM domain has one shared scanner, one rank slice per pair of SMs, 64 KiB of index storage and 96 KiB of rank and ID storage per slice. The last domain spans the remaining active SMs. Scoring arbitrates across resident rows every core cycle. The shared dual-format path admits up to 16 FP4 or eight FP8 D128 dots per cycle, subject to 1,152 bytes per cycle of local Q, scale and weight reads. A 144-byte-per-cycle Key port broadcasts an identical physical record to multiple active heads or rows in one cycle. Two banks reserve 32 × 144 bytes each for Key tiles. Exact physical tile address and byte length identify a reusable fill. All four input records fit; tails generate only their visible sectors. Q and weight storage compete for the remaining index capacity.

Rank records and two result slots are reserved per resident row at admission. With a tile of 512 (32 for M3) and declared K, the charge is twice the new tile, twice K retained eight-byte records, and two count/ID slots sized for K plus any M3 forced ID. Each rank slice sorts runs of up to 32 pairs over 15 comparison stages and merges up to 16 new runs with the retained list. The selector budgets one emitted winner per clock after priming. The model serializes the run read, comparison stages and run write while reserving the 32-byte-per-cycle slice port. Ascending-ID publication pays another run sort and merge. The slice charges a local write and read for the result slot. Distinct pair slices can progress concurrently with the domain scanner. The model reports this overlap in core cycles.

Key requests originate at the scanner's SM network node. Descriptor and Q/weight requests and result transfers use the target slot's SM node. Q delivery to the scanner from other slots, eight-byte score records to the other pair, and result delivery from a pair to its other SM share one 64-byte-per-cycle link. Each domain has a 32-sector outstanding DMA limit. Each sector enters the existing interconnect injection queue, uses the publication address decoder and L2/DRAM path, and returns at the existing SM node. A domain may attempt up to five 32-byte sectors per core clock, subject to credits. Sidecar reads bypass the shader L1. Sector writes carry exact byte enables. After all ID and optional score writes acknowledge, the endpoint issues the count/generation write and publishes completion on its acknowledgment.

Simulator output records producer acquisition and release cycles, each slot's admitted and ready cycles, D128 dots, scanned bytes, cycle overlap, allocated capacity high-water marks, link traffic and read/write sector bytes. Use the publication DRAM counters for physical DRAM transfer counts. Repeated L2 hits or partial-sector requests can make the number of requested sector bytes differ from DRAM traffic. The functional dot and rank code evaluates arithmetic and ordering on the host, while clocked arbitration and real memory responses govern progress. Port budgets, sorter timing, routing and storage describe the architecture model. Clock closure, macro area, coherence in physical silicon and energy need independent evidence.

## Mailbox regression

Compile the [CUDA smoke program](mailbox-smoke.cu) using the same CUDA toolkit as the runtime. Run in a staged clock profile and check that `ldd` selects this build's simulator library.

```bash
nvcc -std=c++17 -O2 -lineinfo --cudart shared \
    -gencode 'arch=compute_120a,code=[compute_120a,sm_120a]' \
    model/andante-b/mailbox-smoke.cu -o /tmp/andante-b-mailbox-smoke
cd "$BUILD/simulator"
source setup_environment
cd "$BUILD/sparse-5090"
ldd /tmp/andante-b-mailbox-smoke
OMP_NUM_THREADS=2 /tmp/andante-b-mailbox-smoke
```

The first producer fences two one-candidate rows. The second reuses both slots with a fresh generation and unequal histories. The consumer polls each generation independently, checks IDs and counts, and checks that the short row's consumer observes the long row's preceding generation.
