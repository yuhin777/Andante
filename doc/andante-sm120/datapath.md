# SM120 MXFP4 streaming indexer

The [Andante-SM120 indexer](README.md) scans one tile of eight adjacent queries against one shared history. The [submission contract](programming-model.md) fixes the operand bytes, causal masks and completion. The [SRAM-CIM selector](sram-cim.md) closes the scoring pipeline.

## Hardware organization and storage

A frame scores 16 keys for eight rows of H heads. It always takes F = 8H clocks after admission. Each row slot lasts H clocks, including masked lanes and padded rows. All profiles use D128. The budget k is 512 or 2,048 and does not affect frame timing.

| Profile | H | F | Resident queries | Key slots d | Key B/clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| GLM, Kimi, Mistral | 32 | 256 | 18 KiB | 5 | 4.25 |
| DeepSeek CSA, ERNIE | 64 | 512 | 36 KiB | 3 | 2.125 |

Use a 40 KiB input SRAM with one 128 B port and 32 B write enables. Each logical array accepts one read or write per edge. A read issued at edge e returns at e+1. A write or release on e permits a dependent access or reuse on e+1. Concurrent register reads sample the old value unless a bypass is specified. All timings are design targets conditional on the stated service.

## Input DMA, resident queries and key ring

The [device layout](programming-model.md#prepared-inputs) maps directly into the query region. Each 16-head block occupies nine lines, eight for values and one for scales and weights. Allocate `9F/16` lines, including unused rows. Place a circular ring of d nine-line slots immediately after those blocks. Wrap the pointer explicitly at d. Capacity beyond these slots stays unused. One slot reserves 1,152 B for 34 sectors of 32 B each. The unused 64 B are never consumed.

### Request and return ownership

1. Load the live queries, scales and weights once and finish their SRAM writes. For `G = ceil(max V / 16) = 0` skip all operand reads. Otherwise expand groups in increasing logical order. For mapped keys prefetch consecutive blocks of 16 map entries in two 64 B registers. A map register is reusable after its last address is captured. Keep only one base and a sector cursor while expanding a group.
2. Reserve slot `g mod d` before issuing any sector of group `g`. Clear its 34-bit receipt mask. Multiple groups can be in flight. Require a destination and backend credit for each accepted request. Tag replies by scan, destination, group and sector or equivalent unique live state. Hold an offered request stable until acceptance or an explicit abort withdrawal. An acceptance on the abort edge transfers ownership and must drain. A retry cannot advance the cursor twice.
3. A 128 B FIFO accepts four tagged 32 B data replies. Serve these writes on every unreserved edge when nonempty. Map replies use their reserved register halves. When the destination cannot accept a reply, the backend must retain it. Retire each credit exactly once at the matching reply handoff or terminal error. A stale or duplicate reply can neither return credit nor change a live slot. Track transactions buffered locally through their final write or discard.
4. A sector counts as received only on its masked SRAM write. Drain replies independently of new issue, map fetches and CTA polling. The memory system must provide fair service and permit outstanding responses to drain under backpressure. On error follow the [abort protocol](programming-model.md#faults-and-abort).

### Frame admission and reuse

Prime up to `min(d,G)` slots. For a prospective frame beginning on edge `B`, test the next group's complete mask at `B−32` using state through `B−33`. If incomplete, insert an idle frame and retry the same group at the next boundary, `F` cycles later. Keep draining DMA and all earlier reservations. Never compress missed row slots into a later frame.

For a 16-head block starting at dot issue `t`, read metadata at `t−3` and value pair `j = 0..7` at `t+2j−2`. Capture each response one edge later. The block takes nine of 16 port edges. Reserve its slots even for masked rows. Ring staging for an admitted frame uses the nine non-query offsets below, relative to `B−32`.

```text
1, 3, 5, 7, 9, 11, 15, 17, 19
```

The ninth read returns at `B−12`. After capture in key latch `g mod 2`, the ring slot is free for `g+d` on `B−11`. With five-cycle K64 stages the last high-half use by group `g−2` is at most `B−F+4`, before staging starts. Release a latch after its final high-half read. Advances of the group number, row tags, masks and rank destinations all follow admitted frames.

At full service the input port demand per frame is `9F/16 + 9 + 34`, or 187/256 and 331/512. After the query reads and staging, the port has `7F/16 − 9` potential sector-write edges for 34 sectors. These totals bound average utilization. In 16 cycles with nine query reads, 16 offered sectors can leave nine unwritten, five beyond the FIFO. Upstream retention is essential.

Full rate requires every group to meet the mask deadline above, including any map lookup, translation, issue, return and write delay. For a mean issue-to-handoff latency of `L` cycles, at least `ceil(34L/F)` sector credits per SM are necessary at full rate. At F=256 and L=1,024 this gives 136 before bursts and map reads. Budget 160 shared sector credits per indexer. A credit returns after reply handoff and can be used on the following edge. The ring alone cannot hide a shortage of backend credits. The useful key rate `1,088/F` excludes map traffic, setup, output and competition with attention.

For a reused slot, the last write must land by `B+dF−33`. The refill can start at `B−11`, leaving `dF−22` clocks for issue through last write. At 1,024 clocks of fixed response latency, even the first returning sector would miss this deadline with d=4 for H32 or d=2 for H64. Check the specified depths with all 34 returns, finite credits, FIFO stalls and optional map reads. Late groups always take the bubble path.

## Tandem FP4 dot and ordered epilogue

Each of 16 stationary keys owns a low and a high K64 stage. Each stage handles two blocks of 32 products. The array accepts one broadcast query head per cycle, for `16 × 128 = 2,048` MXFP4 MACs. It has private issue, operands and results. Native FP4 K64 work must serialize on this SM. The native K16 and K32 paths retain their scheduler, register and shared-memory service. Both clients still share translation, L2, fabric, DRAM and power.

### Dot and weight timing

For each key and head, use one result element of two dependent native SM120 `mma.sync.aligned.m16n8k64` MXFP4 operations as the numerical reference. The dedicated array computes 16 such dots per clock using E2M1 values, UE8M0 block scales and FP32 accumulators. The low stage covers dimensions 0–63 with C = +0. Feed its FP32 result directly to the high stage for dimensions 64–127. **Match the native low and final bits** under the [K64 fragment and feedback contract](rtx5090.md#k64-grants-and-accumulation). Reassociating the dot or assuming a correctly rounded exact sum for each half can change a cutoff.

Test cancellation with unit query values at dimensions 0, 32, 64 and 96, unit query scales, key values `1, 1.5, −1, 0` there and key scales `1, 2⁻²⁴, 1, 1`. Set all other dimensions to zero. Give this head unit weight and set the other head weights to zero. Use the test key at ID 0. Add k zero-score keys at IDs 1 through k. Compare both stages and the resulting cutoff against native execution.

Each K64 stage has target latency five. Delay the high query half and its two scales by five cycles (170 B). Select low and high key-latch parity independently five clocks apart. A frame switch can have two groups live in the array. Each of the two key latches holds 1,088 B.

Keep one 128 B query pair and two alternating 128 B metadata registers. Each pair broadcasts the odd head and then the even head. The metadata register is ready before the first beat of its block. The last corresponding dot reaches the epilogue at `t+25`. Replacing that metadata bank at `t+30` leaves four intervening edges.

### Reduction and pacing

For one key let `z[x] = max(dot[x], 0)`. For `h = 0..H/8−1` and `l = 0..3` use `x = 8h+2l`. Start each lane at +0 and apply the [FlashInfer reduction order](https://github.com/flashinfer-ai/flashinfer/blob/785218e74a1e70f9a32014d720b5fbac735ee46f/flashinfer/experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh#L2990-L3015).

```text
odd     = mul_rn(z[x+1], w[x+1])
pair    = fma_rn(z[x], w[x], odd)
lane[l] = add_rn(lane[l], pair)
score   = add_rn(add_rn(lane[0], lane[1]), add_rn(lane[2], lane[3]))
```

The epilogue rounds each indicated operation to binary32, nearest with ties to even, preserving subnormals. It uses 16 ReLUs, eight multipliers, eight FMAs and eight adders. Target latency is four clocks for each arithmetic unit. At the odd dot result, multiply keys 0–7, then 8–15 one cycle later. Hold the upper eight odd dots for that cycle. Align the 16 even dots and their scalar weight with the two FMA issues four and five cycles after the odd result. Two alternating even-dot and weight entries suffice with read-old behavior. Lane updates recur every eight clocks.

On the first group of eight heads, initialize the lanes directly from each pair, normalizing a signed zero as `+0 + pair` would. Reuse the eight adders for the previous row. Let `v` be the edge of the first such initialization. The two offsets below correspond to low and high groups of eight keys.

| Edges relative to v | Previous row operation | Dependency |
| --- | --- | --- |
| 0, 1 | Issue `s01 = lane[0] + lane[1]` | Read old lanes before initialization |
| 2, 3 | Issue `s23 = lane[2] + lane[3]` | Forward the last lane 3 update |
| 6, 7 | Issue `s01 + s23` | Hold s01 and forward s23 |
| 10, 11 | Capture low and high scores | One 16-score pacer |

Supply the same finalization slots when the next row is padded, a frame stalls or the scan ends. On eligible lanes check for nonfinite dots **before** ReLU and nonfinite scores before ranking. Reserved scale `0xff` must propagate NaN even with a zero multiplier. Nonfinite weights and nonfinite arithmetic must propagate to a check. Mask numeric faults by row and logical ID throughout.

Starting at `v+11`, emit key positions 0 through 15 at intervals of `H/16` clocks. The last position leaves at `v+41` or `v+71`, before the next low scores arrive at `v+H+10`. Suppress invalid positions without advancing any later slot. Canonicalize either score zero to +0. For a finite FP32 bit pattern, flip the sign bit for nonnegative values and complement every bit for negative values. Larger unsigned ranks win.

## Handoff and physical costs

The [selector](sram-cim.md) collects one 16-score slot and takes a priority rank write on the edge after its final position. Preserve the finalization and pacing slots even for a partial frame. For the last frame ending just before B, the next initialization reference is `v = B+18`. The last possible rank write is `B+30+15H/16`. Include that edge in the tail before budgeting residual merges and output.

| Local payload | Bytes | Components |
| --- | ---: | --- |
| Keys | 2,176 | Two 1,088 B latches |
| Queries | 554 | 128 B pair, two 128 B metadata blocks, 170 B high-half delay |
| Epilogue | 552 | 32 B odd dots, 128 B even dots, 8 B even weights, 256 B lanes, 64 B s01, 64 B pacer |
| Selector | 700 | 64 B ingress, 24 B histogram, 204 B source pairs, 408 B packed ring |
| DMA and command | 352 | Two 64 B map buffers, 128 B reply or export FIFO, 96 B descriptor |

These 4,334 B are additional payloads. Account separately for receipt masks, match and temporary responses, line flags, tags, credits, control and all arithmetic, histogram and packing stages. Test the 544-bit query broadcast, key parity, adder feedback, full-width rank and ID writes, response capture during stalls and the [bank timing conditions](sram-cim-ppa.md). The area proxy for the earlier wave design does not price these structures.
