# Q-stationary digital SRAM-CIM indexer

This alternative to [PR #56](https://github.com/yuhin777/Andante/pull/56) keeps the [SM120 submission interface](programming-model.md) and replaces the per-SM indexer. Build one variant per SM. One snapshot of a query tile supplies a whole prefix scan. A key passes through 16 heads in parallel. Rank SRAM computes a local histogram from selected digits. Only the final logical IDs leave the selector.

This is an architecture target. The [comparison](qcim-comparison.md) gives the service assumptions, area and energy break-even tests and [executable checks](../../experiments/level2-sm120/e07-design-space/README.md). The existing CSA simulator, OpenBPU4 RTL and NVIDIA hardware do not implement this engine.

```mermaid
flowchart TB
    SW["Runtime on an SM"] -->|"aidx.try_submit"| CTRL["Snapshot, validate and reserve"]
    CTRL --> DMA["Tagged DMA with backpressure"]
    L2["L2 and device memory"] --> DMA
    DMA -->|"Once per tile"| Q["32 KiB digital Q SRAM-CIM"]
    DMA --> IN["16 KiB Q metadata and K ring"]
    IN --> K["One 16-key replay buffer"]
    K -->|"One D128 key per clock"| Q
    IN -->|"Scales and weights"| FP["Local K64 alignment, feedback and ordered FP32 reduction"]
    Q --> FP
    FP --> PACER["16 scores in key order"]
    PACER --> RANK["Eight rank planes with local radix counters"]
    RANK --> PACK["Threshold and stable packing"]
    PACK --> RANK
    PACK <--> IDS["32 KiB ID SRAM"]
    IDS --> PUB["Export and device release"]
    PUB --> CTA["Acquire and run native attention"]
```

## Software and ownership

Use the [96 B descriptor, admission results and prepared layouts](programming-model.md#tile-descriptor-and-operation-contract) unchanged. One command reserves the idle indexer on an SM for one tile. The operation is asynchronous to its caller. Inside the SM the two K64 stages, reduction and selector use a synchronous clock. The runtime selects this implementation only for the matched MXFP4 scorer. Unsupported precisions or reduction orders use the native path.

For [cached prefill](../workloads.md#cached-prefill), group adjacent queries from one immutable request and layer. Set `R = 4` for k = 2,048 or `R = 8` for k = 512, pad the last tile in time, and set each exclusive bound V from the visible original-token count n. Use canonical 1,152 B query blocks and 1,088 B key blocks. Mapping a physical block twice retains two distinct logical positions.

| Profile | H | k | R | V | Action after acquiring ascending IDs |
| --- | ---: | ---: | ---: | --- | --- |
| GLM | 32 | 512 | 8 | floor(n/4) | Expand group b into 4b through 4b+3. Append the remaining n mod 4 tokens. Use FP32 index weights and the matched FP8 latent KV consumer. |
| ERNIE | 64 | 2,048 | 4 | max(0,n−128) | Append the disjoint last min(n,128) tokens. Keep BF16 order and one sink. |
| Kimi | 32 | 2,048 | 4 | n | Include the current token in competition. Share one list across 96 BF16 MLA heads. |
| Mistral | 32 | 2,048 | 4 | n | Use the same full index-producing layer and prepared query scaling on both paths. Gather FP8 latent KV. MXFP4 is the matched study profile. |
| DeepSeek CSA | 64 | 512 | 8 | min(prepared entries, floor(n/4)) | One compressed vector per ID. Gather the local 128-token window separately. Use one softmax and sink, BF16 output and FP32 base-2 LSE. |

1. Pack Q after model-specific transforms. Maintain the history in canonical form at append time. Expand pages into the optional 16-key block map. Release-publish immutable inputs, V, map and slot metadata. Charge conversion on every path requiring it.
2. Submit the next tile while native BF16 K16 or FP8 K32 attention consumes the preceding tile. Keep two slots per pipeline. Retry BUSY without transferring ownership. On UNSUPPORTED dispatch the matched fallback. Serialize native FP4 K64 on the same SM. Make producer progress independent of polling consumers.
3. Preserve [completion, cancellation and lifetime](programming-model.md#output-and-completion). Export exactly k signed words per valid row, with `min(V,k)` IDs and −1 padding. Wait for all store visibility acknowledgements, then issue one device-scope release of the generation and status. An acquire of matching success gates ID reads. Skip padding before mapping. Join accepted scans even if the issuer exits. Reuse a slot only after writer retirement and all readers release it.
4. Invalid descriptors fail before acceptance. A live bad mapping, access error or numeric fault aborts the tile. Stop issue, poison local valids, count same-edge acceptances, drain outstanding transactions and discard buffered work. Fault beats cancellation and either beats success at the terminal handoff. Never retry an ambiguous terminal store. Signal independent launch failure. The first new admission is one edge after terminal acknowledgement and quiescence.

## Storage and issue

A frame beginning at B handles group g of 16 logical keys in `F = R × H` clocks. There are `G = ceil(max V / 16)` admitted frames. Issue one key against one block of 16 heads at

```text
block    = r × (H/16) + b
t        = B + 16 × block
issue    = t + i                         i = 0..15
key_id   = 16g + i
head     = 16b + column                  column = 0..15
eligible = r < valid_rows and key_id < V[r]
```

Reserve all slots. Keep eligibility, row, group, block and key tags with the data through both halves and all tail operations. Masked positions cannot raise numeric faults or update scores, ranks or IDs. Empty and padded rows need no Q reads. An all-empty tile skips all input traffic and emits only padding.

### Resident queries

Use **32 KiB of digital compute-in-memory** for values. Organize 16 columns by four 32-dimension slices. Each slice holds 32 addresses of 32 E2M1 nibbles, or 512 B. Address `block` selects one row in each slice. The lower and upper pairs of slices have independent address pipelines. Broadcast one 32-element K subvector across the 16 columns of each active slice. Keep products and reduction local to the column.

During setup route each 32 B Q value sector by block, column and half to two adjacent slices. Write both 16 B halves on the same edge. One 128 B metadata line per block holds 16 sets of four Q scales and 16 signed FP32 weights. Load it using four masked sector writes. Track completion of live sectors before computing. Never program an array while it is computing. Drain the previous tile before switching owners. Stale bits in masked locations are ignored.

The **16 KiB ordinary input SRAM** has 128 single-port lines of 128 B, 32 B write enables and one-cycle reads. Place the metadata lines first and use the remaining whole nine-line slots for the K ring. The [request, return and abort rules](datapath.md#request-and-return-ownership) apply, including two map buffers, a four-sector FIFO, tagged credits, response retention upstream and one receipt bit per committed sector.

| Profiles | F | Used Q values | Metadata | Ring slots d | Reads + sector writes per frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kimi, Mistral | 128 | 8 KiB | 1 KiB | 13 | 8 + 9 + 34 |
| GLM, ERNIE | 256 | 16 KiB | 2 KiB | 12 | 16 + 9 + 34 |
| DeepSeek CSA | 512 | 32 KiB | 4 KiB | 10 | 32 + 9 + 34 |

Preload up to `min(d,G)` slots. At B−32 admit only if slot `g mod d` was complete through B−33 and all downstream slots are reserved. On a miss leave a whole frame idle, retry the same group and keep draining older work. A bubble never advances g. Supply all scheduled tail edges even when no successor arrives.

### Key delivery and first reuse

Use one 8 × 136 B replay buffer, a 136 B pair register and a 64 B scale register. Reads return on the next edge. A simultaneous consume and register overwrite reads the old value unless explicitly forwarded.

| Issue edge | Operation | Capture and use |
| --- | --- | --- |
| t−3 | Read metadata for each live 16-head block | Capture at t−2 in alternating banks. Last even weight is consumed at t+29, before replacement at t+30. |
| B−5 | Read the ninth K line | Take only its first 64 B at B−4. |
| B+2j−2, j = 0…7 | Read pair j from the first eight K lines | At B+2j−1 attach two sets of scales, capture in the pair register and write replay[j]. |
| t+2j−2, t > B | Read replay[j] on its local port | Capture at t+2j−1. No ring access. |
| t+2j and t+2j+1 | Broadcast the even and odd keys | The odd issue sees the old register when the next pair arrives. |

The first block fills replay even if row zero is empty. Metadata requests occupy offset 13 modulo 16, the scale read uses 11 and all pair reads use even offsets. The last ring response arrives at B+13. Release its slot for g+d at B+14. The last replay read of the previous group is at B−4 and its pair is already captured when replay[0] changes at B−1. No second replay bank is required. Serve incoming sectors on all free input edges. Preserve upstream backpressure through bursts. Never assume full rate from average utilization.

## Digital arithmetic

Each accepted clock initiates 16 D128 dots, or 2,048 MXFP4 MACs. The four slices per column give 64 block operations per clock across the two pipeline halves. The design requires bit-parallel issue or equivalent fully pipelined service. Bit-serial execution without enough parallel resources fails this target.

**Circuit boundary.** Store four bits per element. Divide each 512 B slice into 32 parallel stacks, each holding one E2M1 position across the 32 block addresses. Put the product gates at the selected Q cells and local bitlines. Do not export a 16-head Q word to a central multiplier. For exponent field e and fraction bit f, define `m = (e == 0 ? 0 : 2) + f` and `s = max(e−1,0)`. The magnitude times two is `m << s`, drawn from {0,1,2,3,4,6,8,12}. Decode the broadcast K once per position. Form the four one-bit partial products of the two 2-bit significands locally. Shift their unsigned sum with positional weights by `sQ+sK` (0…4) and XOR the signs. Keep the ordered products, sign information including zero, scale codes and exceptional flags available to the native-compatible reduction in the column periphery. A product fits signed 9 bits. The real-value identity for each block with finite scale codes a and c is

```text
P = sum over 32 dimensions of (2q × 2k)
abs(P) <= 32 × 12 × 12 = 4608
block contribution = P × 2^(a+c−256)
```

Use a signed 10-bit scale exponent for the finite range −256…252. A signed 14-bit P is sufficient for the integer sum. This identity alone cannot justify moving a scale or rounding boundary. Preserve the [native fragment and feedback contract](rtx5090.md#k64-grants-and-accumulation). Reduce to a single P before native alignment only where equivalence is proven. Price the native-compatible path in the comparison. Approximate bit dropping and analog accumulation are outside this design.

**K64 timing.** For issue edge u, start dimensions 0…63 at u with +0. Forward the exact FP32 low result directly to dimensions 64…127 at u+5. Delay the high K half with scales by five clocks. Use the delayed block address for high Q and the corresponding metadata bank. Deliver final dots at u+10. Both low and final bits must match dependent native SM120 K64 operations including cancellation. Scale 0xff propagates NaN even with zero multiplicands. Check nonfinite dots before ReLU and propagate nonfinite arithmetic to a fault on eligible lanes.

### Ordered FP32 reduction

Apply the [same rounding and subnormal rules](datapath.md#reduction-and-pacing) as the baseline. For each of eight consecutive head pairs use `z = max(dot,0)`. At u+10 issue eight odd `mul_rn(z_odd,w_odd)`. Align eight even z values for the four-cycle delay and issue eight `fma_rn(z_even,w_even,odd)` at u+14. The eight pair results arrive at T = u+18. Split them into two vectors P0, P1 of four in original head order.

- Four A adders update the four FP32 lanes of key i with P0 at T. For b = 0 initialize from P0, canonicalizing zero as `+0 + P0` would, and delay four cycles on a separate path. Do not overwrite the lanes yet.
- Four B adders consume the A result or initialization by direct forwarding at T+4 and add the delayed P1. Only the B result writes the lanes at T+8. Consecutive blocks revisit a key 16 clocks apart.
- Let n be the pair-result start of the next row, including a dummy slot after the last row or before a bubble. The previous row's last lane write for key i is n−8+i. While the first block bypasses A, use its free slots as follows.

| Edge | A operation or output | Width |
| --- | --- | --- |
| n+1+floor(i/2) | Issue lane 0+1 and lane 2+3 | Two keys per clock |
| n+11+floor(i/4) | Issue sum of the two registered partials | Four keys per clock |
| n+15+floor(i/4) | Capture score after the finite check | Four pacer slots per clock |
| n+16+i×(H/16) | Emit slot i in logical order | One score every two or four clocks |

Read two lane vectors while B can write one. Every previous vector is ready at least one clock before its read and the next write for that key is at n+8+i. With H = 32 the last score leaves at n+46 before the next capture at n+47. Keep one 16-entry pacer. Invalid positions take time but never enter selection. No matrix transpose, changed addition order or second score queue is needed.

## Near-memory exact Top-K

Keep the [seed, run ownership and stable in-place compaction](datapath.md#exact-top-k-with-flat-sram) of PR #56. Canonicalize signed zero and use its monotonic FP32 rank transform. Store the first min(k,V) ranks and IDs directly. Give each row one run of 768 ranks, shorten the first to `768 − r × (768/R)`, and share a single spare for regular closes. Generate incoming IDs from the run base. A final run keeps its buffer. Merge finals in row order after the last regular merge.

### Physical layout

Use an ordinary 32 KiB single-port ID bank with 256 lines of 32 IDs, one-cycle reads and 64 B write enables. Transpose each logical 32-rank line across eight independently enabled 384 × 128-bit SRAM planes. Plane p contains bits `31−4p : 28−4p` of all 32 ranks. Use one synchronous 1P port per plane with 64-bit half-line enables. Only a nonempty slot writes its 16-rank half-line across all planes on the edge after position 15. Only a nonempty seed slot writes a generated ID half-line on the next edge. Mask partial lines on every read.

Winner ranks start at line 0, with k/32 lines per row. The R+1 runs occupy 24 lines each immediately afterwards. The maximum is 376 rank lines and 256 ID lines. Reserve lines 376…383 of each plane for temporary masks. A six-KiB plane can use a 256-line and a 128-line macro with the same logical port. Place the digit comparisons, 16 bin reductions and counters at the banks. Only the selected digits and live masks drive this logic during threshold search.

### Threshold passes

For a merge of k old winners and b new entries visit the old winners then the run, `N = k/32 + ceil(b/32)` lines. Passes p = 0…7 proceed from the most significant digit. Start with need = k.

1. Read digit p every active edge. For p > 0 read digit p−1 alongside it. In passes 0 and 1 start with the valid-lane mask. Later read the prior mask, covering digits 0…p−2. For p > 0 intersect with equality to the **previously chosen** digit p−1. Count digit p for live lanes into sixteen 12-bit bins. This postpones testing the current digit until its winning bin is known.
2. In passes 1…6 save the resulting mask M[p,j] for source line j. In passes 2…7 fetch M[p−1,j]. Store four successive 32-bit masks in one 16 B line. For M[p,j] use
   ```text
   plane = (p + 2 + 2 × floor(j/32)) mod 8
   line  = 376 + floor(j/4) mod 8
   word  = j mod 4
   ```
   Each generation uses at most 22 of 24 lines on three planes. Previous and new generations use opposite parities and both avoid the active digit planes. Pass 1 overwrites every word that a later pass will read. Ignore unused words at the end.
3. Read a packed mask with every fourth issue starting at j = 0. Register the synchronous return for its four consumers, using the first word with the corresponding digit response. Capture each updated word at issue+2. Write the packed line one edge after its fourth or final update. The write samples the previous contents if the next group starts packing on the same edge. Use two 16 B registers for unpack and pack. The final write is at most three active edges after the last issue.
4. Use the eight-edge drain for the pipelined histogram. For example, register the response at +1, live mask and digit at +2, one-hot bin hits at +3, then reduce groups of 4, 16 and 32 lanes at +4, +5 and +6. Register the sixteen 6-bit increments at +7. Accumulate into the counters at +8, reading the latest counts even on consecutive hits in one bin. Walk bins 15 down to 0 over 16 edges, clearing each. Subtract bins strictly smaller than need until one covers it. Freeze the digit, residual need and count for the remainder of the walk. On the last pass the assembled prefix is the exact threshold.

Compact using all eight rank planes in parallel and the original six-edge line schedule, 8-lane packer and read-before-overwrite rule. Skip the first `last_count − need` threshold ties. Retain later ties and all strictly larger ranks. Stable packing preserves ascending IDs, so larger logical IDs win cutoff ties even across runs.

A priority ingress write suspends **all** merge stages, including pending mask writes, counters, packer and addresses. Capture any outstanding synchronous response once, including the mask slice, and consume it once on resume. Keep one logical selector grant per edge even with separate banks. The [original service bound](datapath.md#selector-service-bound) therefore applies if the bank periphery meets the eight-edge drain. Throttle before admission if this bound cannot be guaranteed.
