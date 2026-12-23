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

### One phase

A phase covers one row and two adjacent keys. Number its first Q issue as edge zero. The interval is `I = 2H`. The group has two setup edges before phase zero. Each new pair [replaces its predecessor](proposal.md#programming-q-and-streaming-k) as the outgoing dot consumes the old registers. The second row uses the same K pair. Each dot traverses one clock of Q read, two five-clock K64 operations and nine alignment clocks. The [score bench](../../../openbpu4/test/folded/score/) checks these latencies. Clock frequency requires separate physical timing.

In batch j, the first high result reaches the epilogue at `B = 16j + 20`. For lane l and key parity p define `x = 2l + (p XOR (l mod 2))`. Let `A = B[last] + 16 = I + 20` be the first lane ADD of the final batch. A dedicated MUL/FMA pipeline and a separate ADD pipeline each accept one operation per edge. Results are registered and usable eight edges later.

| Event | Issue or transfer edge | Dependency |
| --- | --- | --- |
| Odd MUL | `B+x` | Odd dot and weight |
| Even FMA | `B+8+x` | Even dot and rounded odd product |
| Lane ADD | `B+16+x` | FMA ready, same lane revisited after 16 clocks |
| Lanes 0 + 1 | `A+10+(1−p)` | Read lane 0 and take returning lane 1 from `add_q` |
| Lanes 2 + 3 | `A+14+(1−p)` | Read lane 2 and take returning lane 3 from `add_q` |
| Final ADD | `A+24+p` | Read both sums from lanes 0 and 2 |
| Rank slot | `A+32+p` | One append or local masked completion |

The MUL/FMA pipeline alternates eight multiplies and eight fused operations. The ADD pipeline launches eight lane updates per batch, four pair sums and two finals per phase. The last batch issues its lane updates at A through A+7. The next phase starts its lane updates at A+16 through A+23 with +0. During this interval, the old pair sums write lanes 0 and 2 at A+18, A+19, A+22 and A+23. The next phase's first lane 0 updates write at A+24 and A+25, on the same edges that the old finals read those registers. This requires old-value register reads and a bypass from the registered ADD result. Forwarding a combinational adder output would change the dependency and timing.

### One group

The rank slot for key 2a+p and row r is at `2 + (2a+r)I + A + 32 + p` from the first group load. All slots occupy time, including masked ones. The selector checks the updated counts on the following edge.

```text
last rank of key 15 = 2 + 15I + A + 33 = 16I + 55
group clocks F      = 16I + 56
```

| H | Native dot issue floor for two rows | Phase interval I | Group service F | Mean clocks per key in a group |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1,024 | 64 | 1,080 | 67.5 |
| 64 | 2,048 | 128 | 2,104 | 131.5 |

The last rank follows the last dot issue by 54 clocks. At most two phases overlap. Score service is `G × F` for G groups before selection, stalls, programming and retirement. Useful products per tile are `128H × sum(V)`. Compared with four setup clocks per phase and the former 58-clock tail, each group saves 66 clocks. The isolated throughput ceiling over that schedule is 1.0611× at H32 or 1.0314× at H64, conditional on unchanged frequency and ready inputs.

Chaining groups could save at most 56 more clocks per boundary. Even on a long stream, the additional scorer throughput is bounded by `F/(16I)`, or 1.0547× and 1.0273×. At the earliest scale read, the previous phase has retired, but the final phase still owes up to two ranks for row one. A safe reservation then requires `N + pending + 16 ≤ k+512` for **each** row, with pending bounds of zero and two. For row one, starting from k+495 records, two old and sixteen new hits would reach k+513. A chain would also require separate fault and issue ownership and an explicit handoff to a waiting Native K64 operation. Keeping the drained decision bounds the reservation, exposes one Native opportunity per group, and avoids an additional timing path through candidate counts and slot readiness.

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

With one outstanding read, let L be the mean clocks from one K read offer to the earliest next offer, including arbitration, response, commit and reuse. An uninterrupted steady refill needs `17L ≤ F` on average. This allows up to 63.53 clocks per line at H32 or 123.76 at H64. A long stall can still miss a group deadline. In the [CPU service model](../../../openbpu4/test/folded/folded.py), each group occupies the reader for 17L clocks. Its first read waits for both reader availability and release of its slot on a previous edge. Load starts when the fill and all preceding selection work are complete. The last high K capture releases the slot at `start + 14I + 7`. The fetcher may offer its first refill at `start + 14I + 8`. Native reads, TMA and stores compete with both engines.

The [L2 controller](../rtl_specs/cache/openbpu4_l2_cache.md#tag-port-and-installation) can admit one request per clock and resolve a previous one on the same edge. A fill occupies the resolution slot. If a fill installs as an empty slot admits a new request, the Tag port reads the admitted set and defers the installation write. Count the read once at admission and the masked write when the port performs it. The 512 × 196-bit directory contributes 100,352 logical bits once per cluster, outside the two engines. The write tracker supports multiple outstanding ID stores.

Use the [E12 interval](experiments.md#paired-replay) from configuration with resident inputs through final visibility and status. Charge recurring preparation and report one-time history generation separately. Charge the slowest core's assigned tiles, issuer retries, skew, host submission, I-RAM preload, B responses, launch drain and relaunch. Count only observed overlap between independent requests.

## Physical comparison

Each [Top-K selector](proposal.md#digital-sram-cim-top-k-selector) has eight 1RW candidate banks. One radix issue reads eight complete 51-bit words (408 bits) even for a partially occupied group. The digital logic uses one rank bit per eligible lane. A merge of N records therefore reads `8 × 32 × ceil(N/8) + N` words, including the compaction scan, and writes k survivors. The bank read register holds the source between copy edges. Count one additional 51-bit read per live ID issued for export. Padding and blocked cycles issue no reads.

Include the SRAM interfaces, local products and reduction trees, metadata routing, eight rank-bit selectors, branch masks, shared popcount and stable copy logic. The [ASIC and FPGA plan](experiments.md#physical-evidence) separates logical capacity, ASAP7 logic and Modified NeuroSim storage estimates from any characterized memory. Report the frequency and area impact of all four slices and both K64 stages alongside measured speedup.
