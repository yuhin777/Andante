# Andante-OpenBPU4 storage and service

These are logical sizes and conditional bounds for the [two-row proposal](proposal.md). The [revision 1 model](model.md) describes a different producer. The [SM120 study](../andante-sm120/sram-cim-ppa.md) has its own scheduler, memory system and degree of parallelism.

## Private storage

| Per indexer | Organization | Bytes |
| --- | --- | ---: |
| Q SRAM-CIM | 1 × 512 words × 128 bits | 8,192 |
| Scales and weights | 128 words × 64 bits | 1,024 |
| Key slots | 2 × 17 lines × 64 B | 2,176 |
| Candidate SRAM-CIM | 8 banks × 544 records × 51 bits | 27,744 |
| Shared branch masks | 2 × 272 groups × 8 bits | 544 |
| **Total** | **38.75 KiB per core** | **39,680** |

Both budgets use the same arrays. Two engines add **77.5 KiB** before physical rounding. Count the descriptor snapshot, reply and key latches, rank registers, accumulators, copy latch, pipelines, counters, 64 B store assembler, L2 ownership and routing separately. Reserve SMEM row 511 (128 B) during submission. A separate request ID array occupies `4 × R × k` bytes in DDR.

The [eight-row design](https://github.com/yuhin777/Andante/blob/7a3e169c5535fdf8aa10e8d3823aa3096fc2a1b1/doc/andante-openbpu4/analysis.md#private-storage) needed 172,416 B per core. Serializing only the heads into two parallel D128 dots still requires 256 products per beat and retains that large candidate store. Reducing the tile to two rows cuts logical storage by about 77% while retaining key reuse. A single row would drop the last sharing opportunity. One 32-term slice matches a scale block and avoids partial block state across multiple issues. The smaller tile can require four scans of a shared prefix for eight rows. Charge that traffic and the longer arithmetic schedule.

## Score production

At [P=2](../openbpu4/proposal.md), a native core issues up to 128 MXFP4 products per clock. For two nonempty rows covering the same 16 keys, [native software](../openbpu4/sparse-attention.md#direct-score-windows) needs at least `2 × (H/4) × 64 = 32H` dot issue edges. This excludes staging, dependencies, TMEM reads, FP32 reduction and selection. The separate indexer issues 32 products per compute clock. Its intended benefit is freeing native resources and limiting area. Any throughput benefit must survive measurement.

### One key

Count edge 0 as the first of four [key-load edges](proposal.md#programming-q-and-streaming-k). Let D be the latency from a Q issue to a usable partial, and A the latency from the second partial's use to a reusable K64 result. Target D=4, A=8 and a K64 initiation interval of two. The [interleaving](proposal.md#scoring) needs A ≤ 8. The first high dot of pair p becomes usable at `b[p] = 4 + 16p + 9 + D + A`.

Use one fully pipelined FP32 leaf with one issue per edge and a dependent result usable eight edges after issue, following the [dedicated leaf timing](rtl_specs/openbpu4_idx_reduce.md#dedicated-fp32-pipelines). Usable means the registered value can be sampled on that edge. For row r use the following schedule.

| Operation | Issue edge | Dependency |
| --- | --- | --- |
| Odd MUL | `b[p]+2r` | Odd dot ready |
| Even FMA | `b[p]+8+2r` | Odd MUL ready, even dot held since `b[p]+4+2r` |
| Lane ADD | `b[p]+17+2r` | FMA ready one edge earlier, same lane reused every 64 edges |
| Lanes 0 + 1 | `u+r` | `u = b[H/2−1]+20` |
| Lanes 2 + 3 | `u+8+r` | Last lane 3 ready by `u+7` |
| Final ADD | `u+16+r` | Both tree results ready |
| Rank transfer | `u+24+r` | One record per edge |

The pair operations occupy distinct residues 0, 2, 8, 10, 1 and 3 modulo 16 relative to b[0]. An ADD at +16 would collide with the next MUL. Reserve two output registers so a stalled first rank and the second result can coexist. Count both scheduled slots even when masked and delay the next key until both complete. No key crosses the decision edge into the next group.

```text
load and slice issue per key = 4 + 8H
next key or group check      = u + 26
F clocks per key             = 4 + 8H + 39 + D + A
group clocks before pauses   = 16F
```

| H | Native dot issue floor per two rows per group | Indexer load and issue per key | F at target latencies | 16F |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1,024 | 260 | 311 | 4,976 |
| 64 | 2,048 | 516 | 567 | 9,072 |

These are proposed service conditions. Reserve both row slots even for a single live row. Useful products per tile are `128H × sum(V)`. If timing forces a different pipeline, reschedule both physical targets together and recheck feedback, lane hazards and rank drain.

## Group stops and merge service

Every group starts with each row at `N ≤ k+112`. At most 16 candidates per row can arrive before both rows drain. The [group check](proposal.md#exact-top-k-and-group-stops) uses the final updated counts. Therefore `N ≤ k+128`, even for all ties and arbitrary refill stalls. Equality at k+112 still permits a group. The final group bypasses the nonfinal pause and merges all rows above k. A speculative second group would invalidate the bound.

Use 12-bit occupancy and total ones counts, a nine-bit split index and ten-bit bank addresses. Pack the two masks as 272 × 16 bits with one read and one delayed write each clock. For a split at e, read records and old masks, form the two new masks and popcount, and consume the count by e+3. Decide the branch at last issue +4. Start the next bit or compaction at +5. Keep the decision independent of any same-edge memory write. Use two clocks per source record during stable compaction, including discarded records.

```text
M(N) = 32 × (ceil(N/8) + 4) + 2N
```

With all ties and another group left, the first merge sees 640 or 2,176 records and costs 3,968 or 13,184 clocks per affected row. A descending stream can avoid every merge. Check both counts in parallel. If a merge is due, start its first split on the following edge and serialize required merges. With no merge, start the next load on the check edge if ready, wait on a missing block, or proceed to export at end. An empty tile goes straight to padding. Count the check, merge service, exposed refill stalls, final export and writer drain once each. Replay actual ranks to price the pauses.

## L2 and completion

Let a count real rows, u count rows with positive bounds and `G = ceil(max(V)/16)`. Count requested bytes before cache effects.

| Transfer | Tile bytes | 64 B lines |
| --- | ---: | ---: |
| Q and metadata | `72 × H × u` | `18 × (H/16) × u` |
| Shared key scan | `1088 × G` | `17 × G` |
| Ordered IDs and padding | `4 × k × a` | `k × a/16` |

Two nonempty rows read 72 or 144 Q lines and write 64 or 256 ID lines. Each Q block takes 64 value writes and 32 metadata writes, plus 18 capture edges and exposed read latency. A native row requests at least `17 × ceil(V[r]/16)` key lines for a full scan. Report L2 requests, coalescing, misses and actual DDR bytes separately.

With one outstanding read, let L be the mean clocks from one K read offer to the earliest next offer, including arbitration, response, commit and reuse. An uninterrupted steady refill needs `17L ≤ 16F` on average. A long stall can still miss a group deadline. At most one lookup or fill uses the [L2 port](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#mshr-coalescing) per edge. Native reads, TMA and stores compete with both engines. Input serialization leaves the independent write tracker available for multiple outstanding stores.

Measure the [complete layer](experiments.md#paired-replay) from preparation through final attention visibility. Charge the slowest core's assigned tiles, issuer retries, skew, host submission, I-RAM preload, B responses, launch drain and relaunch. Count only observed overlap between independent requests.

## Physical comparison

Include isolated read paths, local products and reduction trees, metadata routing, eight simultaneous bit senses, branch masks, population count and stable copy. The [ASIC and FPGA plan](experiments.md#physical-evidence) separates logical capacity, mapped SRAM plus logic, and characterized custom memory. A narrower slice alone cannot establish area, power, timing closure or speedup.
