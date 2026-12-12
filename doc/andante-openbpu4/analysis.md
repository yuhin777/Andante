# Revision 2 sizing and service conditions

These are structural counts and conditional bounds for the [proposed architecture](proposal.md). The [revision 1 replay and forecast](model.md) cover a different selector, workload and consumer.

## Score production

For a nonempty row let `G=ceil(V/16)` and `C=H/P`. Each chunk issues 16 low and 16 high beats. The indexer requests `72H + 1088G` bytes through L2, with no history hit credit. Issue uses `32GC` K64 beats, `2HV` useful K64 lanes and `128HV` useful products. All are zero for `V=0`. Padding is real work. A one-row scan of 524,288 keys needs 32,768 key groups, 35,651,584 key bytes and, for H=32, 8,388,608 or 16,777,216 issue clocks at P=4 or 2.

From a group start S the [issue schedule](rtl_specs/openbpu4_idx_issue.md#revision-2) launches first at `S+11` and last at `S+10+32C` without stalls. Its final response arrives five edges later. The [reducer](rtl_specs/openbpu4_idx_reduce.md#revision-2) starts its last chunk at `S+16+32C`, emits rank t at `S+119+32C+t` if live and finishes at `S+135+32C`. The first possible subsequent start is `S+F`, `F=136+32C`.

| H | P | Chunks | Issue edges | F | Fresh key B/clock at that cadence |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4 | 8 | 256 | 392 | 2.776 |
| 32 | 2 | 16 | 512 | 648 | 1.679 |
| 64 | 4 | 16 | 512 | 648 | 1.679 |
| 64 | 2 | 32 | 1,024 | 1,160 | 0.938 |

F is a **minimum spacing**. Every full 32-rank ingress line needs a write and ACK before the next launch can reserve that register. This adds exposed cycles even with immediate grants. Also count setup, cold start, input starvation, native K64 priority, bank pressure, selector stalls, tail and publication. The post-fill key service test is whether all 17 lines of the next group reach their reserved destinations in time. At mean request-to-return latency L, `ceil(17L/F)` live credits are necessary at that cadence. Four credits at F=392 cover at most 92.24 clocks on average. They provide no tail guarantee.

A cold read uses at least two L2 operations, lookup and fill. With one operation per clock, the 64 B port can therefore serve at most 32 B/clock of distinct cold reads before fanout, hits, stores, DXA and arbitration. Four fastest scanners together request about 11.1 B/clock for keys. The shared 16 MSHRs, L2 returns, concurrent attention and DDR service still have to support that trace.

## Merge service

Use [one scalar selector](rtl_specs/openbpu4_idx_select.md#revision-2) and two 2,048-rank runs. Count from the edge after a nonfinal full run's last ingress ACK through its release. There are at most 2,048 old winners and 2,048 new ranks, or 128 source lines of 32 ranks. One SMEM transaction gets four clocks for registered request selection, grant, response and return to dispatch. Count any extra arbitration delay separately. The selector must accept one word per active scalar clock, including repeated digits.

| Step | Worst regular budget in clocks | SMEM transactions |
| --- | ---: | ---: |
| Eight histogram passes, each with a rank read, 32 scalar steps and two pipeline drain clocks per line, then a 16-bin walk and four control clocks | `8 × (128 × (4+32+2) + 16+4) = 39,072` | 1,024 |
| Stable pack, 128 rank and 64 ID reads, 64 rank and 64 ID writes, four extra clocks per source line, two per output pair and 32 for setup and retirement | `4096 + 320×4 + 128×4 + 64×2 + 32 = 6,048` | 320 |
| All 64 ingress writes of the other run | `64 × 4 = 256` | 64 |
| Total | **45,376** | **1,408** |

The alternate run needs 128 groups. Its first start is at least e+1 after close e. Its last full rank cannot arrive before `e+128F−1` and still needs a write ACK. Even at H=32, P=4 the interval `128F = 50,176` leaves 4,800 clocks before that boundary. With at most three additional waiting clocks per transaction the total is 49,600. Four extra on every transaction give 51,008 and lose this sufficient bound. Include any additional pause, restart, pipeline or dispatch cycles in the same margin. A release is usable only on the next edge.

Correctness does not depend on that service. Retain a sealed run behind the one being merged and stop accepting groups when both are owned. A short final can close almost immediately after a full one. At the last ingress ACK at most one earlier and one final merge remain. With immediate service allow twice the regular merge work excluding ingress, plus up to 64 padding writes and final control. An empty prefix takes only the padding path. No finite wall-clock bound follows under arbitrary SMEM stalls.

### Why this run length

For L full lines per run and k=2,048 the same budget for a steady full merge is `23104 + 348L` with `64+L` source lines. The fastest fill lower bound is `784L`. A 1,024-rank run (L=32) needs 34,240 clocks against 25,088. L=53 leaves only four clocks. L=64 is the smallest power of two meeting this model, leaving a six-bit line index (use seven bits to count 64 completed lines) and fixed 8 KiB regions. One reusable run saves 8 KiB of SMEM but serializes each following fill behind the merge. Processing multiple ranks per clock requires resolving concurrent hits on one bin and computing a parallel stable prefix.

## Area and timing choices

| Per core | Target | Qualification |
| --- | --- | --- |
| Existing arithmetic | P K16 and P K64, unchanged ISA and native issue | No second dot array or K32 pipeline. Software bears any required precision emulation. |
| Private operand SRAM | `(72+2×17)×64 = 6,784 B`, 106 × 512 bits 1R1W | Two key slots overlap independent L2 returns. One slot saves 1,088 B logically and serializes refill. Check actual macro granularity. |
| Added FP32 arithmetic | P/2 MUL/FMA lanes and one ADD, II 1, seven stages | A 64-head group needs at least `16×(64+32−4+3)=1,520` operations even with free first initialization. One fewer lane supplies only 1,296 or 1,160 slots at F. |
| Selector | No private W or run SRAM. Use 40 KiB of existing SMEM including the two output slots. | One ingress, two source and two output rows cost 640 B of registers. Sixteen 13-bit bins cost 26 B. Include steering, counters, pending transaction and any skid storage. |
| Remaining SMEM | 24,448 B plus 128 B descriptor | Bounded [consumer stripes](../openbpu4/sparse-attention.md#bounded-panel-schedule) trade extra visits for capacity. |

The revision 1 private arrays hold 6,784 operand bytes plus 4,096 winner and 2,048 rank bytes. Removing the latter saves **6,144 logical SRAM bytes**, while replacing a 128 B export register with five lines adds 512 B of row registers before control. Keep separate budgets for the [issue latches](rtl_specs/openbpu4_idx_issue.md#latches-and-beat), [FP state](rtl_specs/openbpu4_idx_reduce.md#fp32-pipeline), descriptor, L2 tags, return storage, telemetry, arithmetic and wiring. These are payload counts. On FPGA, distributed registers and the 1,024-bit paths could outweigh the saved RAMs.

A separate narrow 2,048 × 51-bit winner store plus two 1,024 × 32-bit runs would add 21,248 B and isolate the selector from SMEM. At one rank per cycle even seven five-bit passes would need `7×(3072+2+32)+3072+2 = 24,816` clocks before extra controls against 25,088. Packing these into unused physical depth of operand RAM would require new arbitration and buffering. The existing issuer can consume 13 consecutive read edges, and a returning 64 B line cannot be dropped. The shared SMEM design keeps operand timing independent of selection.

Keep grant inputs registered. Isolate line selection from scalar comparison, compare from destination count updates, and histogram update from the serial bin walk. No combinational path should run from an SMEM grant through selection to K64 issue, from an FP return to a new launch, or from resolved abort back into its detector. Preserve the baseline's narrow native critical paths as a design goal. Verify routed setup, hold, fanout, power and achieved frequency under matched constraints before claiming a physical saving or timing improvement.

## Comparison

Use [the common capacity and timing boundaries](../openbpu4/sparse-attention.md#capacity-and-comparison). Compare native, enabled-but-idle native, serialized IDX and one-row lookahead. Distinguish a reduction in producer work from elapsed clocks hidden by independent consumers. Report simultaneous K16/IDX transfers, selector and grant stalls and useful completed rows at the measured clock. Do not sum overlapping spans or extrapolate a revision 1 result to the new workload.
