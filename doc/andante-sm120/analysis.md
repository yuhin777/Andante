# RTX 5090 design analysis for the V4 CSA profile

The analysis below models the fixed V4 CSA design and its finite waves. The [multi-workload evaluation](evaluation.md) derives separate bounds for the independently issued SM120 indexer and specifies its native comparisons.

The 2.407 GHz examples below illustrate bandwidth requirements at a design operating point. The [common RTX 5090 evaluation](../../model/hybrid/workloads/csa/) converts measured event durations at 2.895 GHz and uses the same profile for both arms. Recompute rate examples before comparing operating points.

The [architecture specification](rtx5090.md) defines the service and correctness contracts. This analysis uses binary storage units, decimal link rates and SM cycles. All derived schedules are conditional on their stated service. None measures a modified GPU.

## 1. Bottleneck and hardware choice

Each appended query scores approximately `H/4` compressed IDs at 8,192 MACs per ID. The consumer visits at most 640 entries at 64 heads and 512 dimensions for both QK and weighted values. At 512K these are about 1.074 billion and 41.94 million MACs per query, with different precisions and data reuse. A fourfold increase in history quadruples the leading scan term while leaving the attention cap fixed.

The [native operator](../../experiments/level1-rtx5090/shared-baseline/batch.py#L182-L225) prepares separate Key planes, selects, maps and then consumes IDs. Its whole-batch dependency prevents overlap. Simultaneous tensor contention cannot explain time inside that serial scan. The following tests distinguish mechanisms.

| Mechanism | Evidence to collect on the unmodified SM | Design response and simpler control |
| --- | --- | --- |
| Tensor and FP32 service | Compare the [stock scan](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/flashinfer/experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh#L2201-L2289) with independent MMA chains, then restore fragment loads and the ordered epilogue separately | Fixed K64 issue, local feedback and a streaming reducer. Compare a shared tensor dispatcher with identical arithmetic. |
| Operand delivery and capacity | Check [E1 periodic fetch versus reuse](../../experiments/level1-rtx5090/README.md#e1-scoring-work-grows-with-the-visible-history-at-a-fixed-attention-budget), separately count issued sectors, L2 misses and DRAM bytes. Inspect registers, shared memory and spills. | Reuse a Key over multiple rows. Move operand issue into one DMA and private bank. A second large CTA must fit both register and shared-memory limits. |
| Selection and dependence | Use E2 to retain the same score sink while changing selection. Use E3 to compare serial and two-stream groups with the intact batch. | One exact selector per SM avoids a score spill and rescoring. Keep row order within the tile. Overlap independent tiles only after validating their inputs. |
| Interference | Compare the same placement with disjoint Keys, simultaneous mapping and attention, and the consumer alone | Keep ordinary independent L2 reads. Vary follower delay independently of feedback. Charge stalls and control traffic. |

The native and proposed K64 arithmetic have the same nominal dense ceiling. Count a multiply-add as two operations. Four grants per 16 cycles on 170 SMs at 2.407 GHz yield `2 × 2,048 × 170 × 2.407 / 1,000 = 1,676` TFLOP/s. Benefits require higher sustained issue, less repeated work or overlap. A peak rate cannot identify which resource saturated. The independent paths, phase control, optional peer reports, protected DMA destination and wave protocol are proposed capabilities. Native warp issue, shared memory and memory translation remain in use.

### Tensor competition

Count one warp operation as `16 × 8 × K` MACs. For 640 entries the consumer requires `64 × 640 × (512+64) / 2,048 = 11,520` BF16 K16 grants and `64 × 640 × 448 / 4,096 = 4,480` FP8 K32 grants per query. With four balanced partitions the [dispatch model](../../tools/flashgpu-sim/rtx5090/README.md#instruction-and-shared-memory-timing) charges `(11,520 × 32 + 4,480 × 16)/4 = 110,080` cycles. K32 recovery also requires at least 35,840 cycles, which can overlap other work. Scheduling BF16 separately and spacing every K32 by 32 gives a 128,000-cycle tensor service example before softmax, memory and dependencies.

Let `D = 64 × ceil(H/64)` for the longest full query. Independent dispatch has a resource floor of `max(D, 110,080)` cycles per row in a balanced mixed wave. A single shared dispatcher needs at least `D+110,080`. At 512K these are 524,288 and 634,368 cycles. These counts describe dispatch occupancy only. A redesign exposing only one consumer partition during overlap would need at least 440,320 cycles, already above the scan at 128K and 256K. A shared implementation remains attractive if stalls expose sufficient empty issue slots. Compare both with identical SM counts, frequency, ordering, row grouping and memory service.

## 2. Finite-wave model

Enumerate pairs as in [Section 7](rtx5090.md#7-service-budgets-and-acceptance). Within a wave assign the two positions of pair `i` to ordinals `2(i mod 85)` and its successor. A missing partner skips only the scan. Its SM still consumes any tile it produced in the preceding wave and participates in [wave sync](supported_ptx.md#5-ordering-and-failure). At eight rows each of the 128 tiles per request has `G = ceil(floor((q_last+1)/4)/16)`. The following exact work counts use causal tails. Key traffic counts 32 B sectors for each independent reader including primers, with no cache discount.

| Final tokens per request | Visible scores in B32 | Groups per tile | Sum of wave maxima of `GF`, cycles | Key sector bytes in B32 |
| ---: | ---: | ---: | ---: | ---: |
| 131,072 | 1,069,539,328 | 2,033–2,048 | 26,124,288 | 9,091,481,600 |
| 262,144 | 2,143,281,152 | 4,081–4,096 | 52,338,688 | 18,218,287,104 |
| 524,288 | 4,290,764,800 | 8,177–8,192 | 104,767,488 | 36,471,898,112 |

For a group with `n` valid Keys, charge `2n + ceil(n/8)` sectors. Q setup reads 144 logical 32 B blocks per valid row and writes 152 private blocks or fields (128 values, 16 scales, eight weights). Export writes 2,048 B per row and reads `ceil(min(V,512)/16)` winner lines. Add split-transfer overhead for unaligned bases. A converted cache reads and writes 68 B per converted entry before rounding. Charge conversion once when importing native planes. For a persistent packed cache charge only the append producer in preparation.

For each SM and wave derive the following intervals from a trace or explicit parameters.

1. From the wave origin through descriptor validation, Q setup, the actual start gate, primer acceptance and writes, and alignment to the first staging check, count `U`. Include overlap between the start gate and Q setup only once.
2. For a nonempty scan, count `U + (1+G+J)F + Z + E`. The extra frame stages group zero. `J` counts unsuccessful staging opportunities, including empty-ring waits. Do not add a second hold or retry penalty for the same missed boundary. `Z` runs from the end of the last compute frame through selector drain. `E` ends at fenced completion. For empty scans charge setup and actual export only.
3. Time the preceding tile's consumer from the same origin through its last store, including submission wait, mapping, both passes, panel stalls and any spills. Set absent intervals to zero. Use the maximum across SMs and both paths. Only for pairs with feedback enabled, include the last peer-final observation in that maximum. Add the exposed barrier cost in either mode. Sum all waves, including fill and the consumer-only drain, plus preparation and launch outside those intervals.

For a lower bound on each wave also take the maximum with `ceil(B_mem/β)` and `ceil(B_link/λ)`. Use sustained device-memory and SM-link bytes per SM clock across the GPU. Include all reads and writes for that wave. Separate directional ceilings when links are asymmetric. Apply these bounds to the active intervals too. A maximum of independent floors cannot prove a joint schedule. A timing prediction requires a joint service trace or an explicit stall model. Replaying a joint trace already charges its stalls.

### Traffic sensitivity

In a full mixed wave of equal-length scans, budget 1,088 Key bytes per SM per frame. Distinct cached Key footprints across B32 are 68, 136 and 272 MiB at the three lengths. The active L2 has 96 MiB. Temporal reuse depends on issue distance, intervening consumers, replacement, mapping and outstanding miss merging. A high readiness rate cannot establish a hit ratio.

For a reproducible stress case assume aligned inputs and full groups. Charge each of two KV passes 640 payloads of 576 B and one 32 B scale sector per entry. Query, output and log-sum-exp cost `2 × 64 × 512 × 2 + 64 × 4 = 131,328` B. Assume two ID reads, 640 four-byte page entries, one write and two reads of the 640 mapped slots, seven 32 B count/length transfers and 256 B of sinks. Thus `A = 1,280 × 608 + 131,328 + 4,096 + 2,560 + 7,680 + 224 + 256 = 924,384` B per consumed row. This is a traffic scenario. Account separately for actual gathering, repeated sectors, spills, command and control traffic. A rotary reload adds 163,840 B per row.

At 2.407 GHz and eight rows, the target Key delivery is `170 × 1,088 × 2.407 / 512 = 869.53` GB/s. Four rows double it. To fit all traffic into the longest compute span, add `170 × (A+4,608+2,048) × 2.407 / D` GB/s. The resulting eight-row demands are 3,776.12, 2,322.82 and 1,596.18 GB/s at 128K, 256K and 512K. These are average payload targets. At 512K, if device memory sustains 80% of 1,792 GB/s and every non-Key byte reaches memory, at least 18.70% of Key bytes must avoid memory. At 128K and 256K non-Key traffic alone exceeds that service. Either reuse more data or lengthen the wave. Sweep both reuse fractions and both bandwidths independently.

The example sector schedule needs a shared wave origin and programmable local phase. Without staggering, 170 simultaneous readers can request 170 deposits on one edge. Include fabric buffering or the resulting stalls. A high average rate alone gives no deadline guarantee. The slowest reader and the active attention interval both matter.

### Concurrent service example

Consider only the interior of a full eight-row mixed wave. Reserve the Key arrivals from [Section 7](rtx5090.md#7-service-budgets-and-acceptance) and give each consumer one 32 B transfer every 16 cycles at local offset 3. Key arrivals occur at offsets 7 and 15. With the stated ordinal skew, the combined peak is 23 sectors per cycle (12 Key and 11 consumer), or 1,771.55 GB/s at 2.407 GHz. This is an endpoint schedule conditioned on timely service, irrespective of the cache source.

In this example a consumer uses `924,384/32 = 28,887` transfer slots per query. Each of 20 tiles takes eight slots for mapped indices, 960 for FP8 and scales, then 256 for rotary data. Charge the remaining 4,407 slots outside the tile pipeline for mapping, Q, outputs and control. Issue 144 BF16 and 56 FP8 grants per partition per tile at 32-cycle spacing, for 6,400 cycles. Count time from the first reserved slot in 16-cycle intervals. For `x ≥ 0` additional cycles of dependencies, non-MMA work and synchronization per tile, use `X = 16 × ceil(x/16)` to resume on the slot grid. With two panels, if `6,400+X ≤ 15,360`, math can finish while the other panel receives its next FP8 payload and scales. This frees the rotary registers before the next rotary load. Each pass exposes its last tile.

The resulting service time is `16 × 28,887 + 2 × (6,400+X)` cycles per query, versus `16 × 28,887 + 20 × (6,400+X)` for one panel under the same serialization. At `X = 0` these give 474,992 and 590,192 cycles. The example fits the 512K scan window only with two panels. A shorter context cannot hide this traffic at that consumer rate. Validate bank conflicts, grant dependencies, request lead time, queue limits and control overhead before inferring achievable overlap. Use the full wave model for cold start and drain.

## 3. Hardware cost and alternatives

### Structures and peak paths

The private bank is 742 lines of 1,024 bits with 32 word enables and one access per cycle. The [local data table](rtx5090.md#per-sm-allocation) includes latches, accumulators, selector state, partial sums and the DMA FIFO. At `s+48` partitions 0 and 2 together capture 1,632 operand bytes and 1,024 feedback bytes. At `s+73` they write 1,024 bytes while the reducer reads 64 bytes elsewhere. Stage operands locally and use fixed routes and broadcast. Validate these peaks alongside the 204 B/cycle average.

Budget the descriptor snapshot, six 34-bit receipt masks, eight FIFO tags, group/sector cursors, local 14-bit issue and staging counters, barrier state, arbiters, checked address arithmetic, outstanding backend transactions, phase distribution and abort path separately. For a design supporting feedback, also budget the peer count, final and hold bits, report buffering, comparators and control routing even when disabled at launch. Include the four K64 units or any duplicated internals needed to separate service, the FP32 reducer and final tree, comparison and packing logic, clocking, wiring and pipeline registers. A shared memory backend still needs arbitration and forward progress. Neither extra memory ports nor unlimited request credits are implicit.

### GB202 area reference

Use [NVIDIA's RTX Blackwell white paper, Appendix A and Table 3](https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=46). The 750 mm² GB202 has 192 physical SM sites and 128 MiB physical L2. RTX 5090 enables 170 SMs and 96 MiB. Use enabled resources for throughput and physical replicas for a uniformly extended die.

Normalize the 6,041 × 7,918 [annotated GB202 die photograph](https://kurnal-insights.com/en/dieshot/nvidia-gb2025090/) to 750 mm². Let `p = 750/(6,041 × 7,918)` mm² per pixel. Use approximate half-open border midlines from the upper left.

- The first four SM outlines span x intervals [467,725) and [990,1240) and y intervals [461,756) and [756,1046). The mean `S = p × 508 × 585/4 = 1.165` mm² excludes the shared central strip. Including it gives `p × 773 × 585/4 = 1.773` mm² per half TPC.
- The left 64 MiB L2 region spans [777,2798) × [3130,4749). Its gross area per MiB is `ρ = p × 2,021 × 1,619/64 = 0.802` mm²/MiB. The private bank at that density has `B = ρ × 94,976/2²⁰ = 0.0726` mm² per SM, about 6.23% of the outline or 4.10% of a half TPC. This corresponds to 12.34 mm² for 170 replicas and 13.94 mm² for 192, or 1.86% of the physical die.

These are gross bank proxies. Port width, macro depth and boundaries can move cost in either direction. For a whole-extension sensitivity use `ΔSM = mB + rS` and `Δdie = 192 × ΔSM + U_shared`. The factor `m` varies bank cost. The fraction `r` budgets **all** other per-SM additions. `U_shared` prices uncore changes. For example, `(m,r) = (1,0.10)` gives 0.1891 mm² per SM (+16.23%) and 36.31 mm² (+4.84%) before uncore. At `(2,0.20)` these become 0.3782 mm² (+32.47%) and 72.61 mm² (+9.68%). These are hypothetical budgets, with no preferred value or confidence interval. Do not infer a whole-design area or performance per area from the bank proxy. Replace the factors with matched macros, synthesized datapaths and post-route area, power and achieved clock.

### Decision tests

- Eight rows halve Key delivery versus four. Six physical slots retain the four-row mode under the 1,024-cycle lead-time assumption. A four-slot eight-row-only build saves 2,304 B per SM and reduces the steady refill deadline from 2,560 to 1,536 cycles. Test four, five and six slots at the actual tail latency. Disabling installed slots saves no area.
- A single attention panel saves 30,728 payload bytes but serializes fill and use. Either panel count fits with private winners. Moving 32 KiB of winners into CTA space exceeds the two-panel budget and introduces port competition. Test a one-panel shared-storage build with its real extra accesses.
- A 17-bit internal ID fits this profile. Sixteen 49-bit tuples fit 25 words. A separate 800-bit winner memory could save 7,168 B but adds a distinct macro and packing path. Retain regular 128 B lines until the narrower implementation wins on placed area and cycle time.
- A shared three-line spill region could replace the spare rank slice and save 1,664 B. After a regular close at `e`, at most six half-lines for that row arrive through `e+1,600`. Restore them after the merge with up to twelve selector grants at `e+1,603+4k`, alternating reads and masked writes. The last write is by `e+1,647` and the next possible rank write is at least `e+1,792`. This trades a pointer swap for a timed copy, a data return path and handling a final close in the spill region. Compare the mux and copy cost before changing the single-spare design.
- A single weight image overwrites live blocks. Six rotating 64 B blocks could save 128 B versus parity selection at the cost of modulo-six steering. Two accumulator entries and two Key latches carry simultaneous owners. Removing them requires a replacement schedule.
- Keep peer feedback off by default. First trace the issue distance between paired reads of the same Key sectors. Consider feedback only if increasing distance causes lost L2 reuse, extra device-memory traffic and exposed stalls. Check Key-specific L2 misses, merged requests, DRAM bytes and scan service under concurrent attention. A large footprint or reader skew alone is insufficient.
- If locality limits service, compare feedback off and on with identical B32 pair assignments, SM placement, follower delay, workload and memory conditions. Vary the 32-frame delay separately. One report per 16 full groups covers 17 KiB. The 192-group lead limit before peer final covers 204 KiB, with a 64-group hysteresis interval spanning four reports. Check whether reduced traffic improves total operator time after charging signaling, holds and any exposed peer-final wait.

## 4. Validation contract

Reproduce the intact native graph in [shared-baseline](../../experiments/level1-rtx5090/shared-baseline/sweep.py) with `python sweep.py --batch 32 --rows 1024 --length-k H_K --output DIR` for `H_K = 128, 256, 512` separately. Use the compact fixture, seed 713 and matching input digests. Take 21 uninstrumented samples after [graph warmup](../../experiments/level1-rtx5090/shared-baseline/run.py#L21-L29) without flushing caches between replays. Use separate marked runs for attribution.

For a paired experiment, warm both arms, alternate their order across 21 pairs and report dispersion and paired differences. Match immutable inputs, precision, clocks, cache policy and end points. Check selected IDs before comparing consumers. Report the best verified native control alongside the intact batch. Include common software improvements in both arms. Separate GPU timings, same-model counterfactuals and resource floors. Check all row and slot modes, both panel counts and all three contexts. Reject a speedup claim on mismatch or an unexplained baseline change.

For a rounding discriminator, take 513 visible IDs, unit scales, two active heads, dots 1.5 and 0 for IDs 0…511 and 1.5 and 1 for ID 512. Use weights `1+2⁻²³` and `−2⁻¹⁰⁰`. The correctly rounded FP32 FMA yields `0x3fc00002` for the first 512 and `0x3fc00001` for the last. An FP64 sum followed by FP32 rounding can collapse the distinction and select IDs 1…512. Require 0…511.

Check the native softmax floor with one local entry at position zero. Set one rotary component of Q to `2⁵⁴`, the corresponding K and V to `−2⁵⁴`, all remaining components to zero and the sink to `−2¹¹⁰`. The token dominates the sink in real arithmetic. Its base-2 logit lies below the running maximum floor, so its native weight vanishes. Require zero output and sink-only log-sum-exp.

Replay simultaneous DMA, selector and consumer streams with finite queues, adversarial return order, page faults, delayed control, independent clocks and randomized stalls. Check progress under eventual service and the exact [acceptance criteria](rtx5090.md#acceptance-criteria). Validate arithmetic with native K64 fragments and a fused FP32 oracle. Check occupancy, spills, bank conflicts and achieved routing before treating any service assumption as a result.
