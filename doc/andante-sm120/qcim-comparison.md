# SM120 area, timing and energy comparison

Compare the [Q-stationary digital SRAM-CIM design](qcim.md) against the [PR #56 datapath at b3dd274](https://github.com/yuhin777/Andante/blob/b3dd274749df76e06f95f347959d7528f9cc9b23/doc/andante-sm120/datapath.md). Both implement the [same five matched MXFP4 workloads](../workloads.md). The comparison covers one dedicated indexer per SM. Native attention, L2 and DRAM remain shared. Count a completed original row after the consumer finishes. The numbers below follow from capacity, scheduling and access formulas. Physical area, achieved frequency and joules per row require a characterized implementation of both variants.

**Decision.** Keep the 128 KiB budget and one score stream. Spend the extra SRAM periphery on fewer activated rank bits and local query computation. Accept a smaller K prefetch window. There is no peak-rate increase. The trade is attractive only if the macro, replay and wiring costs fit the bounds below **and** the memory system sustains the tighter deadline. Keep the PR #56 design available for comparison.

## Area

| Per SM | PR #56 | Q-stationary |
| --- | ---: | ---: |
| Ordinary input storage | 48 KiB | 16 KiB |
| Digital Q SRAM-CIM | 0 | 32 KiB |
| Selector | 80 KiB flat | 48 KiB rank planes including masks + 32 KiB IDs |
| Total installed array capacity | 128 KiB | 128 KiB |
| Operand registers and replay | 2,730 B | 1,714 B |
| Weighted reduction and pacing | 552 B | 704 B |
| Selector registers | 856 B | 888 B |
| DMA and command | 352 B | 352 B |
| Named local payload outside arrays | 4,490 B | 3,658 B |

The new operand payload is 1,088 B replay + 136 B pair + 64 B scales + 170 B high-half delay + 256 B metadata. Reduction uses 128 B even dots, two 64 B four-cycle pair delays, 256 B lanes, 128 B partials and a 64 B pacer. The selector adds two 16 B mask registers. Count all 32 KiB of Q even when only 8 KiB is live. The 832 B reduction in named payload is a storage difference. Price the actual cells, update ports, delivery wires, pending reads, pipeline registers, receipt masks, tags, credits and control in both designs.

For an area sensitivity use the area of 1 KiB of ordinary SRAM as unit U. Let q price a KiB of **complete** Q compute macro including the local dot periphery and native alignment, p a KiB of banked rank storage including its extra decoders, D the baseline dot logic replaced in that boundary, X other baseline logic and ΔX all remaining changes including the nonuniform cost of ordinary SRAM. Express D, X and ΔX in U. Account for a retained arithmetic unit on both sides, never as removed logic.

```text
A56   = 128 + D + X
Acim  = 48 + 32q + 48p + X + ΔX
win if D − ΔX > 32(q−1) + 48(p−1)
```

For example, q = 2 and p = 1.1 require a net saving above 36.8 U. At q = 3 and p = 1.2 it must exceed 73.6 U. The [gross GB202 storage proxy](analysis.md#gb202-area-reference) would value 128 U near 0.100 mm² per SM and those thresholds near 0.029 and 0.058 mm². These sensitivity points leave the macro density uncharacterized. Include all 192 physical replicas for a die budget. Use the enabled count for throughput. A process-mismatched macro or an approximate MXFP4 mode such as [MIDAS](https://ieeexplore.ieee.org/abstract/document/11534256/) cannot establish this design's cost or bit accuracy.

## Timing and memory service

Both accept one 16-dot vector per clock with five clocks per K64 half and four per FP32 operation. The new K broadcast still carries 544 bits per issue. The critical paths to check include address selection in each Q half, exact product alignment and feedback, weight fanout, A-to-B forwarding, two-key lane reads during B writeback, the four-score capture and the banked histogram update. A clock target alone says nothing about an SRAM-CIM macro's initiation interval.

| F | PR #56 input port | New input port | Old/new d | Old/new refill clocks | Key B/clock |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 115/128 | 51/128 | 34 / 13 | 4,331 / 1,618 | 8.5 |
| 256 | 187/256 | 59/256 | 26 / 12 | 6,635 / 3,026 | 4.25 |
| 512 | 331/512 | 75/512 | 10 / 10 | 5,099 / 5,074 | 2.125 |

Compare `9F/16 + 43` with `F/16 + 43` input accesses. The removed reads carry 64 B/clock of Q values. Both load each K group once per tile. Preload, map traffic, bank activation, local replay and attention contention are separate.

**Latency exposure.** Let s be the first legal slot reuse relative to B, −11 in PR #56 and +14 here. Last eligible write for the replacement is B+dF−33, giving `dF−32−s` clocks inclusive. With minimum issue-to-first-writable latency L and at most one sector write per clock, consecutive uses of a slot need at least `m = ceil((L+34+32+s)/F)` frame intervals. Sustained admitted rate is at most `min(1,d/m)` of peak, even with unlimited credits. At L = 1,800 and F = 128 this caps the new design at 13/15. The old ring alone permits full rate. A cap of one never guarantees full rate. Real traffic also needs issue slots, translations, sector credits, availability on the single port and timely map responses. At mean issue-to-handoff latency Lh, full rate requires at least `ceil(34Lh/F)` sector credits.

The design keeps idle Q slices out of the K ring. Borrowing them would require concurrent compute and sector writes, bank conflict arbitration and a different write-energy budget. At the 1,800-clock stress point, 15 ring slots at F = 128 need at least 1,024 + 15 × 1,152 = 18,304 B of ordinary input SRAM. A larger ring is a distinct area point.

**Tile tail.** For continuous admission, the first lower-key lane initialization of PR #56 is 18 clocks after the first dot issue. Its pacer starts 11 clocks after the next row's initialization. The new pacer starts 16 clocks after the next row's first pair vector. For a nonempty tile, from first issue through the last reserved rank-write slot the final edge offset is

```text
(G + missed frames) × F + 18 + pacer offset + 15 × (H/16) + 1
```

The new schedule adds five clocks once per tile. Both reserve the same worst-case selector drain of 7,020 or 7,260 active edges for k = 512 or 2,048. Include initial programming and priming before the first issue, actual stalls, export, visibility and publication separately. Masks can shorten the useful tail. For a terminal seed slot also allow the following ID write. For a full merge the active-edge count remains `8(N+24) + 6N + 28`. At H = 32 and k = 2,048 a close at e allows spare reuse at e+1,499 before the next close at e+1,504. Adding even one active cycle per pass would exhaust that margin.

## Energy per completed row

Use one 128 B flat private SRAM access as energy unit E for a first-order sensitivity. First count enabled bytes. The two designs transfer identical Q, K and output payloads across the SM boundary for the same tile. Treat identical events as common only when their service and cost match. New Q programming, K replay, bank overhead and local arithmetic need separate charges.

For a merge with N source lines let `P = ceil(N/4)`. The baseline activates `8 × 128N` threshold bytes. The new path reads one plane on pass 0 and two on each remaining pass, or `240N` bytes. Add six reads and six writes of P packed mask lines, `192P` bytes. Compaction reads all ranks and old IDs and writes k pairs in both designs, `128N + 12k` bytes.

| Full 768-entry run | PR #56 threshold | New digits + masks | Common compaction | PR #56 / new total | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| k = 512, N = 40 | 40,960 B | 9,600 + 1,920 B | 11,264 B | 52,224 / 22,784 B | 56.4% |
| k = 2,048, N = 88 | 90,112 B | 21,120 + 4,224 B | 35,840 B | 125,952 / 61,184 B | 51.4% |

These totals exclude ingress and export. There are still eight sequential threshold passes. Fewer enabled bytes do not guarantee proportionally less energy, especially with narrow macros.

The [E7 comparison script](../../experiments/level2-sm120/e07-design-space/qcim/compare.py) sums all tiles of one 1,024-row suffix. Let C count admitted issue clocks, Gt the sum of admitted groups, W the Q value setup bytes and R56, Rnew the respective rank bytes. Each R includes threshold traffic, masks if applicable, a 64 B write per nonempty ingress slot, and compaction rank bytes `128N + 4k`. ID activity is common. Set α and β to the energy per enabled byte relative to flat storage for banked rank accesses and Q programming respectively. Set γ to the incremental cost in E of a 136 B replay read. One group bypasses replay on the first 16 clocks.

```text
headroom in E per issue =
    ((64C + W(1−β) + R56 − α Rnew) / 128 − γ(C − 16Gt)/2) / C
```

The new engine saves energy only if all remaining incremental energy divided by C is below this limit. Include the complete CIM operation minus the displaced digital dot, key and weight delivery, plane steering, histogram logic, changes to ordinary port cost, clocking, leakage during stalls, and any change in shared-system work. Divide the resulting total energy difference by 1,024 for the per-row difference. A limit is neither a percentage nor a prediction of joules. Test at least the neutral storage point (α, β, γ) = (1, 1, 0) and the adverse point (1.5, 2, 0.25). For negative headroom the rest of the design must save energy just to break even.

For an ideal stream of full runs at the neutral point, each 768 new scores saves S = 29,440 B or 64,768 B of rank traffic for k = 512 or 2,048. With 16/H scores per issue the limit becomes `0.5 + S × 16 / (128 × 768 × H)`. This allows about 0.650 E per issue for GLM, 0.665 E for ERNIE, 0.829 E for Kimi and Mistral, and 0.575 E for CSA. The script includes the seed, stagger and finite tails instead of assuming full runs.

## Controls and acceptance

1. Compare PR #56, PR #56 with only the plane selector, Q-stationary with **ordinary** Q SRAM and the same selector, and the proposed complete engine. The ordinary Q control can read 512 B per half once every 16 clocks, with staggered low and high reads and local holding registers. Charge both the wide access and any extra 1 KiB holding cost. This separates the orientation and replay effects from in-array arithmetic.
2. Compare both native K64 results, every live FP32 score, ascending IDs, padding and consumer visits before measuring. Cover late sectors, map aliases, cancellation, illegal scales, priority writes during mask return and final write, spare reuse, stale generations, abort drain and failed publication. Run all attention heads and required LSE against the same matched native consumer.
3. Use matched process, voltage, temperature, memory compilers, placement and routing constraints. Report achieved frequency and worst slack per path, placed area including all replicas and uncore changes, active and idle power, activation traces and leakage. Hold absolute memory latency and bandwidth fixed when clocks differ. Run the [same cached-prefill workload](../workloads.md#cached-prefill) at a common saturated request count. Measure both isolated scan and complete layer, including conversion, submission, attention interference and publication. Report completed rows/s, area and joules per completed row for each profile and length.
