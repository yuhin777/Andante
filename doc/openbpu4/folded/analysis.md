# Andante-OpenBPU4 storage and service

These are logical sizes and conditional bounds for the [two-row RTL](proposal.md).

## Private storage

| Per indexer | Organization | Bytes |
| --- | --- | ---: |
| Q SRAM-CIM | 4 × 128 words × 128 bits | 8,192 |
| Scales and weights | 128 words × 64 bits | 1,024 |
| Key slots | 2 × 17 lines × 64 B | 2,176 |
| Top-K candidate SRAM-CIM | 8 × 640 words × 51 bits | 32,640 |
| Shared branch masks | 1 × 320 words × 16 bits (two 8-bit masks) | 640 |
| **Total** | **43.625 KiB per core** | **44,672** |

Both budgets use the same arrays. Two engines add **87.25 KiB** before physical rounding. Count the descriptor snapshot, reply and key latches, delayed results and metadata, accumulators, tree registers, pipelines, counters, 64 B store assembler, L2 ownership and routing separately. Reserve SMEM row 511 (128 B) during submission. A separate request ID array occupies `4 × R × k` bytes in DDR.

The [eight-row port](https://github.com/yuhin777/Andante/blob/7a3e169c5535fdf8aa10e8d3823aa3096fc2a1b1/doc/andante-openbpu4/analysis.md#private-storage) needed 172,416 B per core. Two rows retain one shared scan per pair, at the cost of up to four scans for eight adjacent queries. With a fixed product width, more rows improve K reuse but leave the total dot issue count unchanged for identical prefixes.

Compared with the [one-slice proposal](https://github.com/yuhin777/Andante/blob/0368de6af6bd05928552657c6629d2f917bb3b53/doc/andante-openbpu4/analysis.md#private-storage), repartitioning Q adds no logical Q bits. Increasing the reserve from 128 to 512 records adds 4,896 B of records and 96 B of masks per core. The additional compute logic and wiring need separate physical estimates.

## Score production

At [P=2](../proposal.md), each native core issues up to 128 MXFP4 products per clock. For two nonempty rows over 16 keys the [native kernel](../sparse-attention.md#direct-score-windows) needs at least `2 × (H/4) × 64 = 32H` dot issue edges. It also pays for staging, dependencies, TMEM reads, FP32 reduction and software selection. The indexer reuses the same 128 products per core per clock. It pipelines reduction and selection independently and leaves the native D path available. A waiting K64 command can hold up younger MMA commands in issue order.

For W simultaneous products, two complete rows require `2 × 128H / W` compute edges per key. This lower bound excludes loading, pipeline drain, selection and handoff.

| W | H32 | H64 | Interpretation |
| ---: | ---: | ---: | --- |
| 32 | 256 | 512 | One scale block per clock |
| 64 | 128 | 256 | One K64 half per clock |
| **128** | **64** | **128** | One D128 dot per clock, same product width as a native core |
| 256 | 32 | 64 | Two dots per clock, double the native width and more downstream bandwidth |

Use the smallest of these widths that matches the P=2 dot issue floor. Only the 128-product version is the [common hardware target](experiments.md#common-build). Test against a tuned native schedule as well as the simple row kernel.

### One key

Let the first K load be edge 0. Begin issuing 2H heads at step 4. The high key read overlaps the first issues. The load interval inside a group is `I = 4 + 2H`. The [four slices](proposal.md#one-d128-issue) use a one-clock Q read and two consecutive five-clock K64 operations. Nine more clocks align the high result with the original epilogue. These are registered RTL latencies checked by the [score bench](../../../openbpu4/test/folded/score/). Achievable clock frequency requires separate physical timing.

At batch j let `B = 4 + 16j + 1 + 2×5 + 9` be the first high result usable by the epilogue. For lane l and row r take `x = 2l + r`. Let `Z = B[last] = I + 4`. Use a dedicated MUL/FMA pipeline and a separate ADD pipeline. Both accept one operation per edge and supply a registered result for use eight edges later, as checked by the [epilogue tests](../../../openbpu4/test/folded/score/).

| Event | Issue or transfer edge | Dependency |
| --- | --- | --- |
| Odd MUL | `B+x` | Odd dot and weight |
| Even FMA | `B+8+x` | Matching even dot and odd product usable together |
| Lane ADD | `B+16+x` | FMA ready, same lane revisited after 16 clocks |
| Lanes 0 + 1 | `Z+32+r` | Lane 1 usable at `Z+26+r` |
| Lanes 2 + 3 | `Z+34+r` | Lane 3 usable at `Z+30+r` |
| Final ADD | `Z+44+r` | Both saved sums usable by `Z+42+r` |
| Rank slot | `Z+52+r` | One append or local masked completion per edge |

The MUL/FMA pipeline alternates eight multiplies and eight fused operations. A single FP32 pipeline for all work would need 2H multiply or fused operations **plus H+6 additions** per key. Only four issue slots would remain for additions.

At the key boundary the old key's lane ADDs end at `Z+23`. Its tree uses `Z+32..35`. The next key's first lane ADDs use `Z+36..43` and take +0. The old final ADDs at `Z+44..45` read saved partial sums while the next key's first lane results arrive. The new key's second batch of lane ADDs starts at `Z+52` on a different path from rank delivery. Retain each old result until its final read.

### One group

The last rank slot for key t is at `tI + Z + 53` relative to the first load of key zero. Both row slots occupy time even on a partial tile. The selector reserves capacity before issue. The next group decision uses both updated counts on the following edge.

```text
last rank of key 15 = 15I + Z + 53 = 16I + 57
group clocks F      = 16I + 58
```

| H | Native dot issue floor for two rows | Key interval I | Group service F | Mean clocks per key in a group |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1,024 | 68 | 1,146 | 71.625 |
| 64 | 2,048 | 132 | 2,170 | 135.625 |

The 58-clock tail is shorter than I. At most two keys are live in the scorer. It drains once per group, including a short last group. Score service for a tile is `G × F` before selection pauses, stalls, programming and retirement. Useful products per tile are `128H × sum(V)`. A latency or initiation interval change requires a new schedule and shared verification on both targets.

## Group stops and merge service

Before launching a group, require `N ≤ k+496` in each row and exclusive append access to the selector. At most 16 candidates per row can arrive. Therefore `N ≤ k+512` even under all ties. Equality at k+496 still permits a full group. The [drained check](proposal.md#exact-top-k-and-group-stops) processes nonfinal rows strictly above k+496. At end it processes every row above k. Never start another group while any rank is outstanding.

Use 12-bit occupancy and total ones counts, a nine-bit split index and ten-bit bank addresses. Pack the two masks as 320 × 16 bits with one read and one delayed write each clock. For a split at e, read records and old masks, form the two new masks and popcount, and consume the count by e+3. Decide the branch at last issue +4. Start the next bit or compaction at +5. Keep the decision independent of a same-edge memory write. Use two clocks per source record during stable compaction, including discarded records.

```text
M(N) = 32 × (ceil(N/8) + 4) + 2N
```

With all ties, the first full merge sees 1,024 or 2,560 records and costs 6,272 or 15,488 clocks per affected row. After a merge, another full merge needs 32 groups. Two tied rows thus add 392 or 968 clocks per group in steady state, excluding control. With only 128 spare entries these costs would be 992 or 3,296 clocks per group. A descending stream can avoid every merge.

Check both rows together. With no merge, start the next load on the decision edge or as soon as its key slot is ready. A refill miss alone pays no extra decision clock. For a nonfinal merge charge one decision edge, serialize the required merges and wait only for exposed refill delay. Charge a single end decision before terminal merges or export. An empty tile goes straight to padding. Count final export stalls and writer drain separately.

## L2 and completion

Let a count real rows, u count rows with positive bounds and `G = ceil(max(V)/16)`. Count requested bytes before cache effects.

| Transfer | Tile bytes | 64 B lines |
| --- | ---: | ---: |
| Q and metadata | `72 × H × u` | `18 × (H/16) × u` |
| Shared key scan | `1088 × G` | `17 × G` |
| Ordered IDs and padding | `4 × k × a` | `k × a/16` |

Two nonempty rows read 72 or 144 Q lines and write 64 or 256 ID lines. Each Q block takes 64 value writes and 32 metadata writes, plus 18 capture edges and exposed read latency. A native row requests at least `17 × ceil(V[r]/16)` key lines for a full scan. Report L2 requests, coalescing, misses and actual DDR bytes separately.

With one outstanding read, let L be the mean clocks from one K read offer to the earliest next offer, including arbitration, response, commit and reuse. An uninterrupted steady refill needs `17L ≤ F` on average. This allows up to 67.4 clocks per line at H32 or 127.6 at H64. A long stall can still miss a group deadline. In the [CPU service model](../../../openbpu4/test/folded/folded.py), each group occupies the reader for 17L clocks. Its first read waits for both reader availability and release of its slot on a previous edge. Load starts when the fill and all preceding selection work are complete. A group's last scheduled Q issue releases its slot at `start + 16I − 1`. Native reads, TMA and stores compete with both engines.

The [L2 controller](../rtl_specs/cache/openbpu4_l2_cache.md#tag-port-and-installation) can admit one request per clock and resolve a previous one on the same edge. A fill occupies the resolution slot. If a fill installs as an empty slot admits a new request, the Tag port reads the admitted set and defers the installation write. Count the read once at admission and the masked write when the port performs it. The 512 × 196-bit directory contributes 100,352 logical bits once per cluster, outside the two engines. The write tracker supports multiple outstanding ID stores.

Use the [E12 interval](experiments.md#paired-replay) from configuration with resident inputs through final visibility and status. Charge recurring preparation and report one-time history generation separately. Charge the slowest core's assigned tiles, issuer retries, skew, host submission, I-RAM preload, B responses, launch drain and relaunch. Count only observed overlap between independent requests.

## Physical comparison

Each [Top-K selector](proposal.md#digital-sram-cim-top-k-selector) has eight 1RW candidate banks. One radix issue reads eight complete 51-bit words (408 bits) even for a partially occupied group. The digital logic uses one rank bit per eligible lane. A merge of N records therefore reads `8 × 32 × ceil(N/8) + N` words, including the compaction scan, and writes k survivors. The bank read register holds the source between copy edges. Count one additional 51-bit read per live ID issued for export. Padding and blocked cycles issue no reads.

Include the SRAM interfaces, local products and reduction trees, metadata routing, eight rank-bit selectors, branch masks, shared popcount and stable copy logic. The [ASIC and FPGA plan](experiments.md#physical-evidence) separates logical capacity, ASAP7 logic and Modified NeuroSim storage estimates from any characterized memory. Report the frequency and area impact of all four slices and both K64 stages alongside measured speedup.
