# Sizing the Indexer and predicting operator cycles

**Decision.** Use all existing K64 lanes, one 64 B read plus one 64 B write per cycle in the operand store, two 16-Key slots, one scalar retained selector and one job in flight per core. MSA amortizes one Key scan over up to 32 rows. CSA uses the 64 heads of a single row to fill the lanes. The shared memory system limits short MSA jobs. At long CSA contexts the K64 issue rate limits even a perfectly supplied scanner.

These are three different kinds of numbers.

- **Structural peaks and floors** follow from [the ISA](../openbpu4/supported_instructions.md) and [module specifications](../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#module-index). They exclude unpromised service.
- **Predictions** use the explicit service and software costs in sections 4–7. The [executable arithmetic](model.md) reproduces every scenario. Change the constants to test a different implementation.
- **Measurements** for Andante-OpenBPU4 are pending. Neither [SM120 calibration](../../model/hybrid/workloads/csa/baseline.md) nor historical 32-lane replay time is used as a timing constant.

## 1. Work and issue floors

Let `N` be the core count, `P` the paired dot width, `H` the number of original tokens, `R` the MSA rows in a job, `J` the visible **index** tokens or compressed entries, and `L` the number of attended KV vectors. One beat yields `P` scalar K16 or K64 dots. Count a multiply and add as two operations. The native issuer can choose one format per cycle. With IDX enabled, K16 and IDX K64 have independent issue paths.

| Profile | K16 / K64 dots per core-cycle | Cluster K16 / K64 operations per cycle | Cycles per M8N32, either format | Cycles per 8 × 4 slice |
| --- | ---: | ---: | ---: | ---: |
| Sim | 4 / 4 | 512 / 2,048 | 64 | 8 |
| FPGA | 2 / 2 | 128 / 512 | 128 | 16 |

At 50 MHz the FPGA arithmetic peaks are 6.4 and 25.6 GOP/s respectively. These count useful products only when all lanes and features are live. The [five-edge pipeline](../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#allegro-adaptation) does not require five idle edges per beat. The [native final beat](../openbpu4/rtl_specs/tensor_core/openbpu4_tc_mma_engine.md#edge-timeline) at `e` pushes a D slice at `e+5`, grants it at `e+6`, returns FIFO credit at `e+7`, receives D ACKs at `e+9`, permits head retirement and a covered commit arrival at `e+10` and reuses that full-queue record at `e+11`. A dependent C read granted at `e+10` is usable at `e+13`. M8N32 has seven intervening slices before reusing slice zero. Even M8N16 has three. At `P=4` this leaves at least 24 issue edges. M8N8 has only eight, so extrapolating uninterrupted service to that shape would be unsafe.

### MiniMax M3 MSA

Use [E12 prefill and decode](../../experiments/level3-rtl/e12-kernel-performance/README.md) with one sequence, four KV streams, 16 attention heads per stream, dimension 128, 128-token blocks and up to 16 selected blocks including the forced local block. For the last 128 positions at aligned `H`, `b = H/128−1` and `J=128b=H−128`. Decode has the same `J`. Allocate the entire forced block but mask the causal tail. For the studied lengths `L=2048` issued tokens per row.

```text
Index dots/job        = 2 R J                                      (two K64 halves)
IDX beats/job         = 2 J ceil(R/P)                               (J divisible by 16)
Native beats/job      = 2 J × 8 ceil(R/8) / P                      (M8 padding)
Q lines/job           = 8 ceil(R/8) + ceil(R/16)
Key lines/job         = 17 J/16                                   (64 B values + 4 B scales per token)
Attention dots/row    = 2 × 16 × 2048 × (128/16) = 524,288 K16
Attention KV B/row    = 2048 × 128 × 2 B × 2 planes = 1,048,576 B
```

| Final context | Historical blocks | Groups | Index bytes including Q, R=32 / R=1 | IDX issue edges for R=32, Sim / FPGA | R=1, either |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 Ki | 255 | 2,040 | 2,221,696 / 2,220,096 | 522,240 / 1,044,480 | 65,280 |
| 128 Ki | 1,023 | 8,184 | 8,906,368 / 8,904,768 | 2,095,104 / 4,190,208 | 261,888 |

For example `17 × 8184 + 34 = 139162` cache-line requests at 128 Ki and `R=32`. Attention issues `32 × 524288/P = 4194304 / 8388608` beats (Sim / FPGA), loading 32 MiB of selected KV per job without cross-query reuse. To hide the **useful** scan under just these beats requires `2RJ / (524288R/P) = 0.4995P` K64 lanes at 128 Ki, `0.1245P` at 32 Ki. This gives a compute-only lower target of two and one lanes at 128 Ki. It leaves no room for setup at exact balance and says little about decode. The one-row schedule uses one lane, so the 128 Ki issue time exceeds Sim attention issue and nearly equals FPGA attention issue. Feeding multiple Keys on A would need different packing and feedback scheduling. Even an ideal such issue rate cannot remove the cold Key fetch floor.

### DeepSeek V4 Flash CSA

One row has `J = min(C,floor((q+1)/4))` visible compressed entries. The last row at the tested lengths has `J=H/4`. Use 64 index heads of width 128, 64 attention heads of width 512 and `L=128+512=640`. Prefill uses the exact causal count for each position. Q setup is `64 × (64+4+4) = 4608` B. The [consumer](supported_instructions.md#42-csa-attention) gathers the same 1 KiB vector for QK and PV in four batches.

```text
IDX beats       = 32 ceil(J/16) × (64/P)
Index bytes     = 4608 + 1088 ceil(J/16)
Attention beats = 2 × 64 × 640 × (512/16) / P = 2621440/P
KV read bytes   = 4 × 2 × 640 × 1024 = 5242880
```

| Last row | J | Index bytes | K64 issue Sim / FPGA | Required lanes under ideal K16 issue Sim / FPGA |
| --- | ---: | ---: | ---: | ---: |
| 32 Ki | 8,192 | 561,664 | 262,144 / 524,288 | 1.6 / 0.8 |
| 128 Ki | 32,768 | 2,232,832 | 1,048,576 / 2,097,152 | 6.4 / 3.2 |
| 512 Ki sensitivity | 131,072 | 8,917,504 | 4,194,304 / 8,388,608 | 25.6 / 12.8 |

For example `128 × 32768 / (2621440/4) = 6.4` required lanes. Even perfect overlap of pure math leaves exposed K64 time above `J=20480`. Repacking, softmax and memory lengthen real attention, allowing more overlap. Using the full existing `P` preserves long-context performance without buying another dot array. Reducing width is a valid area sensitivity, especially for Sim at shorter lengths.

## 2. Local throughput and capacity

### Operand delivery

Every accepted beat consumes `P` A halves, a shared B half, scales and feedback. The raw operand path excluding C is `34(P+1)` B/cycle, 170 B Sim or 102 B FPGA. Reuse A from latches for 32 beats, B pairs from the same SRAM word, and scales across the appropriate vectors. Low FP32 write and high FP32 read rates are separately `4P` B/cycle. Keep those accesses out of the operand SRAM.

| Object | Derivation | Size, ports and work |
| --- | --- | --- |
| Maximum resident Q | CSA values, scales, weights `4096+256+256` | 72 rows × 64 B |
| Key double buffer | `2 × (16 × 64 + 16 × 4)` | 34 rows × 64 B |
| Joint operand SRAM | `(72+34) × 64` | 6,784 B, one logical 512-bit bank, 1R1W, 64 B/cycle each way |
| W | `max(32 × 16,512) × 8` | 4,096 B, one 64-bit 1R1W bank, 8 B/cycle each way |
| Incoming ranks | `2 × 256 × 4` | 2,048 B, two regions of one 32-bit 1R1W bank, 4 B/cycle each way |

These **three** logical banks suffice. The parallel primitive slices and separately costed registers are in [U250 planning](verification.md#2-u250-implementation-prediction). No read replication is assumed. The [staggered reads](proposal.md#5-dot-issue-and-reduction) require 16 B-pair reads per chunk plus `P` Q-value reads, one Q-scale read and at most one weight read. This is at most `(16+4+2)/32 = 0.6875` SRAM reads per issue edge on Sim, `20/32 = 0.625` on FPGA, with the Key scale read in setup. A full line reply can arrive on any of those edges. Hence two independent directions, with peak one word per direction and no requirement for two read addresses. The next Key slot hides refill only when refill time fits in the current group. A third slot cannot overcome a sustained bandwidth deficit.

### Reducer and selector

- MSA has `P` simultaneous final dots on every high beat. Use `P` running max comparators. For 32 rows, eight groups per block cost `8 × (16+32 × 32/P) = 2176 / 4224` cycles. Arrival is at most 0.01471 / 0.00758 block maxima per cycle. One retained-list engine at `1/36 = 0.02778` updates/cycle covers both. Even an all-replacement stream fits. A 32-way Top-16 network would be idle most of the time.
- Each CSA chunk produces `16P` head dots in 32 cycles. Pairing needs exactly `16P` multiply/FMA operations and `8P` additions per chunk before the tree. Thus `P/2` II-1 multiplier lanes and one adder cover `P=4,2`. One multiplier at `P=4` would stretch the 32-edge interval to at least 64. The [reduction tail](proposal.md#5-dot-issue-and-reduction) allows successive groups to start 648 / 1,160 cycles apart with operands and sinks ready. Peak sustained demand is 0.02469 / 0.01379 scores/cycle. The stage model budgets 650 / 1,162 cycles per group. Buffer the short one-score/cycle write burst.
- A scalar 16-bin radix merge has capacity `256/7168 = 0.03571` incoming scores/cycle. A 128-entry batch would allow only `8 × 648 = 5184` cycles on Sim. Nine scans of at most 640 entries plus overhead require `8(640+2+16)+640+2 = 5906`. A 256-entry batch is the smallest power of two that fits both rates at this port width. FPGA alone could use 128 entries because eight groups allow 9,280 cycles. Two 128-entry regions still need the same half-BRAM width as two 256-entry regions. Doubling the merge lanes cannot improve the long-run group rate here.

## 3. SMEM and TMEM feasibility

SMEM has 32 word banks, 128 B read and 128 B write on distinct rows, one full-row client per direction. TMEM has 16 banks of 16 B with independent reads and writes. One aligned 8 × 4 transaction uses eight banks, 128 B. Check demand at each client and bank separately. IDX adds one 128 B descriptor read and at most 16 full-row stores per job, **zero** TMEM traffic. Its SMEM priority can delay LSU. Delay publication when a higher-priority grant wins. Numerical examples assume the required grants are available.

| Native work | TC SMEM reads | SMEM delivery or repack | TMEM C / D bytes | Window traffic |
| --- | ---: | --- | ---: | ---: |
| MSA attention, one row and block | `128 × 1280 = 163840` B | 65,536 B DXA, 4,096 B probability stores | `896 × 128 / 1024 × 128` | `48 × 512` B reads |
| CSA attention, one query | `160 × (64 × 768 + 32 × 1280) = 14417920` B | 5 MiB raw DXA plus 5 MiB each of LSU raw reads and packed writes, 80 KiB probabilities | `79616 × 128 / 81920 × 128` | `4 × (304+80) × 512` B |
| Native scoring, 128 Keys per eight Q vectors | `8 × 1280 = 10240` B | Share one 8,704 B index block across all groups | `32 × 128 / 64 × 128` plus scale reads | Eight final windows plus amortized scale stores |

M3 has 64 QK and 64 PV commands per block. Sixteen overwrites need no C. Per `32768/P` issue cycles this gives TC SMEM reads of 20 / 10 B per cycle, DXA writes of 8 / 4, C reads of 14 / 7 and D writes of 16 / 8. Add up to 8 KiB each of running numerator reads and writes per block, scalar scratch and ID loads in the software phase. The probability pair store has stride 32 B across eight lanes, revisiting a bank every four lanes. Allow two grants. Dimension-major numerator accesses hit distinct banks. These extra accesses belong to the softmax budget.

CSA's 160 panel pairs each have 256 QK and 256 PV slices. Omit 8 QK C reads per pair and 256 PV C reads on the first panel of each of four batches. Per ideal issue time, TC SMEM demand is 22 / 11 B per cycle, raw DXA 8 / 4 and D writes 16 / 8. Repacking adds about 8 / 4 B per cycle **in each direction** averaged over ideal issue. A high local burst can still serialize. The schedule explicitly serializes LSU packing with the two commands using the same scratch tile. Stage the next raw panel in the alternate buffer. No concurrent scratch overwrite is assumed.

For native K64 scoring each M8N32 command fetches eight A scale words once and four B scale words per slice. At 16 B per bank word this is `(8+8 × 4) × 16 = 640` B of TMEM reads per command in addition to old C. C takes priority. Schedule scale windows before their waves and price any lost overlap. Averages below the port peak do not waive dependency, same-word or holding-buffer constraints.

<a id="service"></a>

## 4. Cluster bandwidth and service assumptions

A [Cluster L2](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#mshr-coalescing) grant performs one lookup, write, fill or extra reply fanout. A hit needs one grant. A cold primary needs at least two. The AXI bus can transfer a 64 B read beat per edge and has an independent write channel. With `r` read requests, `m` primary misses, `w` write requests and `f` extra fanout grants, use these floors for the interval including drain.

```text
L2 cycles  ≥ r + m + w + f
DDR reads  = 64 m bytes
AXI writes = 64 w bus bytes with WSTRB selecting useful bytes
cold independent read rate ≤ min(1/2, 16/Lm, A, B) lines/edge
IDX rate per core ≤ 4/Li, DXA rate per core ≤ 8/Ld
```

`Lm` spans MSHR allocation through final enqueue and reuse. `Li` and `Ld` measure reserved tag lifetimes through reuse, including a held offer or a DXA paired line awaiting grant. `A` and `B` here are sustainable AR and R transfers/edge. Also check `16/Lw` writes per edge against the 16 write slots, with `Lw` through B. A secondary request uses a lookup and its own reply. Four cores coalescing one shared miss can cost five grants and one AR if replies fan out together, versus eight grants and four ARs for distinct misses. Do not multiply shared bytes by a hit rate twice. Hits without allocation pressure can approach 64 B/edge. Cold reads alone have a **32 B/edge cluster ceiling**, or 1.60 GB/s at 50 MHz versus the 3.20 GB/s port peak. If `Lm=64`, 16 MSHRs cut this to at most 16 B/edge before tag limits.

### Concurrency check

The following table prices Key traffic at the fastest unstalled group cadence (648 / 1,160 cycles for CSA), without Q startup. A full M3 or CSA consumer needs 8 / 4 B per ideal K16 issue edge from L2 for KV. The sum in the last column assumes both stages try to run at their respective unthrottled rates on every core. Compare that simultaneous demand to the cold 32 B/edge ceiling to locate infeasible cases.

| Job | Key B/edge per core `1088/T`, Sim / FPGA | Concurrent cluster demand including attention, Sim / FPGA |
| --- | ---: | ---: |
| MSA 32 rows | 4.00 / 2.06 | 48.00 / 12.12 |
| MSA 8 rows | 13.60 / 7.56 | 86.40 / 23.11 |
| MSA one row | 22.67 / 22.67 | 122.67 / 53.33 |
| CSA one row | 1.68 / 0.94 | 38.72 / 9.88 |

For `H=128 Ki`, one simultaneous MSA 32-row job per core requires at least `2N(139162 + 524288) = 5307600 / 2653800` cold grants for scan and KV. This already exceeds the 4,194,304 Sim attention issue edges. A decode wave's four distinct index streams alone require `2 × 4 × 139137 = 1113096` shared cycles across the request, whether scheduled as one four-core wave or two two-core waves. An all-cold concurrent CSA prefill step at the final-row extent needs `2N(34888+81920) = 934464 / 467232` grants. These examples omit attention Q, translations and output. A same-sequence CSA schedule can benefit from shared Keys. A four-way L2 can also evict a line before another reader arrives. Measure lookup, coalescing, miss and DDR counters separately.

### A constructive reference scenario

Use `n` participating cores. In the studied prefill and MSA decode `n=N`. CSA decode uses `n=1`. Define line spacings `d0=max(4,2n)` for one main client per core and `dx=4n` when both clients run. Price all read lines as independent cold misses, ignoring sharing. Charge output traffic conservatively at the same spacing, with one 32 B store group per write transaction and no combining credit. Round robin provides no fixed service rate.

A feasible read-only interior trace has a lookup on each even edge `e`, AR at `e+1`, R at `e+8`, installation and enqueue at `e+9` and requester transfer at `e+10`. Rotate eligible clients at the indicated spacing. Returned MSHRs get priority on the odd edges. At most five MSHRs are then needed. Even at spacing four a requester can reuse its four tags. For DXA, issue consecutive halves on successive turns. After the second reply grant the assembled 128 B line on the next edge and ACK one later. Four line slots suffice. At spacing four, first half at 0 and second at 4 allow grant at 15 and slot reuse at 16, before the fifth pair at 32. This trace depends on timely offers, disjoint lines, no extra fanout and prompt acceptance. Short read intervals and alternating clients are approximated with a fixed allowance.

Output service assumes 64 B aligned arrays in the [software store order](supported_instructions.md#output). For a write admitted at 0, AW and W at 1 and B at 8, another write to the same line is first eligible at 9. Two adjacent half-line stores at spacing four would violate this assumption. Interleave at least three distinct lines at the minimum spacing before returning to a line. Space the two LSE halves around the BF16 stores. The four-entry L1D buffer can drain one offered group at a time at this cadence, with at most three outstanding writes per core at spacing four. If B takes longer than the reuse interval, charge the same-line stall and any head-of-line blocking at L1D.

Let `D(k,d) = kd + 16` for `k>0` 64 B requests, zero otherwise. The 16-edge allowance covers phase entry, last return, registered handoff and isolated grant/ACK at the stated latencies. Use `max(16,d)` for serialized page and sink lookups through the one-miss L1D. Charge explicit copy setup separately below. Any extra descriptor stalls, fabric conflicts, WBU delays, finite write-buffer stalls or slower DDR must change the service inputs or be added as observed bubbles. A doubled-spacing case appears in section 7. For general modeling increase spacing to cover tag and MSHR lifetimes and extend the tail as well if the last reply no longer fits. There is no finite bound under arbitrary AXI backpressure.

## 5. Stage model

All times below are cycles. Keep `P` fixed for the machine. `W≤P` is the number of useful Indexer lanes, normally `P`. Let `Train(k,L,U)=L+(k−1)max(L,U)+U` describe `k>0` identical double-buffered panels with isolated load `L` and use `U`. It includes the first load and last use. Model zero panels as zero. The corresponding single-buffer cost is `k(L+U)`.

### Asynchronous scan

For `g=ceil(J/16)` groups define `Q` as setup lines, `L=D(17,d)` and `T` as `16+32 ceil(R/W)` for MSA or `138+32(64/W)` for CSA. This CSA budget includes two slack cycles beyond the earliest next start. The [executable estimates](model.md) use the budget throughout. Let the finish time of group `i`, numbered from one, be

```text
E(i) = D(Q,d) + L + T + (i−1) max(L,T)
I_M  = E(g) + 36 R + 36 ceil(R/2)
M(0) = 0
M(k) = max(M(k−1), E(min(16k,g))) + 7168
I_C  = M(ceil(g/16)) + 576
```

The fixed reservation pessimistically prices even a direct append and a short merge. `M(k)` includes any wait for the previous merge. Earlier full merges cannot back up the rank banks at the specified rate. For empty history charge only export. Add a separate 96-edge serialized per-job control allowance for descriptor writes, fence, probe, validation, submission and phase bookkeeping. The reference budget assigns 32 each to descriptor construction/stores, fence plus validation and issue/join overhead. A late wake after the scan is charged as an additional stall if outside this allowance.

At `128 Ki` on Sim, `R=32` gives `T=272`, `D(34,8)=288` and `D(17,8)=152`. Thus `I_M=288+152+8184 × 272+1152+576=2228216`. In mixed service `D(17,16)=288` exceeds 272. The same scan takes `560+8184 × 288+272+1728=2359552`. On FPGA `T=528`, the isolated load is 84 and mixed load 152. Both hide behind compute after startup.

### Matched native scoring

Use the [packed native control](supported_instructions.md#43-matched-native-scoring-control). An aligned window moves four 128 B blocks through a single stage. Assume `LD=40` cycles including 16 register writes, four grant/response rounds and control, and `ST=56` including 16 request/capture pairs, four grants and final ACK. Assume available banks and no WBU pauses. These are service budgets. The four-record MMA queue and the eight commit records remain finite. The model allows command issue during earlier beats, budgets 32 edges per native batch for startup, last ACK, commit and phase control and holds the current buffer until completion.

For MSA set `w=ceil(R/8)`. Load the Q planes once, then stream one block across all groups. For an isolated 64 B scale tail use LSU with the same modeled tail allowance. At the tested spacings the remaining Q lines are enough to cover that one refill.

```text
L_B = D(136,d) + 32
U_B = 32 + 2 ST + 96 + w(2048/P + 8 LD + 128 + 192)
B_M = 96 + D(Q,d) + w(ST+16) + Train(J/128,L_B,U_B) + 36 ceil(R/2)
```

The two planes get 16 setup edges each. B-scale extraction costs 32 vector columns at three edges each. Each group gets one A window plus 16 setup edges, eight native MMAs, eight output windows, 128 vector max steps and a software winner budget of 32 list visits at six edges each. Use lane-parallel rows. The final list store uses the same per-row-line allowance. For Sim at 128 Ki, `L_B=1136`, `U_B=4848`. Hence `B_M=672+1136+1023 × 4848+576=4961888`. FPGA gives `L_B=592`, `U_B=6896` and `B_M=7056312`. Measure alternatives including list maintenance under overlap.

CSA reuses one 128-Key buffer while materializing scores for the two waves. `b=ceil(J/128)` and `m=ceil(J/256)`. Round the last block's **timing charge** up to 136 lines even when masking or local padding removes transfers. Never fetch beyond the validated allocation.

```text
U_C = D(136,d) + 32 + 10 ST + 224 + 2 × 32
      + 16384/P + 64 LD + 1024 + 64 × 8 × 24
B_C = 96 + D(72,d) + b U_C + m × 8 × 7168 + 576
```

Charge eight A and two B scale windows, 128+96 scale preparation edges, two batch boundaries, 64 M8N32 commands, 64 windows and 1,024 vector score stores. Two tokens use four lanes each, with eight head groups and 24 assumed edges per pair/group for loads, ReLU, scalar operations and shuffle/reduction. Software histogram and compaction budget eight edges per hardware scan step, including bin maintenance. This **unmeasured software cost dominates** some ratios. In the 128 Ki Sim final row, `256 × 21952 = 5619712` edges for block processing and `128 × 57344 = 7340032` for selection alone. Section 6 also prices an idealized native index stage with all software overhead removed. A faster selector or a fused native kernel must replace this reference if it wins the sweep.

### Common BF16 attention

All arms pay the same panel traffic, conversion and scalar work at a given service rate. Use the [consumer's exact panel order](supported_instructions.md#4-common-native-path). The following budgets separate issue, windows and software. They are hypotheses for the eight-lane core.

```text
K_M = Train(4, D(128,d)+16, 4096/P+32)
A_M = R × [128 + D(64,d) + 16 × (2 K_M + 48 LD + 256(32+12)) + D(128,d)]
```

Per row allow 128 edges for list and loop setup, 4 KiB of Q and 128 output stores of 32 B. Per selected block use two trains of four 8 KiB panels with 16 commands each. Allow 32 scalar/vector issue edges per token per eight heads for max, exponential, sum, conversion, stores and fence, plus 12 per output dimension per eight heads for partial normalization and online combine. This makes `48 LD + 256 × 44 = 13184` non-panel edges per block. Sim isolated has `K_M=1056+3 × 1056+1056=5280`, hence `A_M/R=381600`. FPGA gives `K_M=8864` and `495520` per row. In mixed service the per-row estimates are 514,208 and 512,672.

```text
L_C  = D(256,d) + 16 × 8
QK   = Train(40, L_C, 8192/P + 32(128+32))
PV   = Train(40, L_C, 8192/P + 16(512+32))
A_C  = 128 + D(644,max(d,16)) + 640 × 8
       + 4 × [D(256,d) + QK + PV + 80(3 LD+ST) + 64 LD + 1280 × 34 + D(514,d)]
```

Charge 640 page lookups (one cold line each as a stress assumption), four sink lines, eight edges per translation and one 128-edge setup. Cache the resulting slot numbers locally. Each raw panel gets 16 copy issues at eight edges each. A QK tile has 16 contiguous 32 B row copies at eight edges each. A PV transpose has 16 tokens × four eight-feature groups at eight edges each, including strided bank replay. Add 32 for each scratch fence and pair of commands through release. Three logit reads, one exponential write and one output read per window are explicit. Allow 34 edges per eight-head token for scalar work including normalization and amortized LSE, plus 512 output and two LSE stores per head batch. Sim isolated QK and PV trains are 288,912 and 432,272 cycles per batch. FPGA gives 369,808 and 513,168. The consumer is sensitive to the transpose schedule. Replacing it requires repricing both arms.

## 6. Fill, steady state and drain

Each core follows the [single-owner schedule](supported_instructions.md#ordering). Use `a=A(d0)` and `ax=A(dx)` for the current attention, `i=I(d0)` and `ix=I(dx)` for the next scan. Model a mixed interval by progressing both at their average mixed rates until the first finishes, then restoring isolated service to the remainder. Round up the final fractional duration.

```text
Pair(a,ax,i,ix) = ix + ceil(a × (ax−ix)/ax)   if ix < ax
                  ax + ceil(i × (ix−ax)/ix)   otherwise

B = sum_j [B_native(j,d0) + A(j,d0)]
S = 96 t + sum_j [I(j,d0) + A(j,d0)]
X = 96 t + I(0,d0) + sum_{j=1..t−1} Pair(A[j−1],Ax[j−1],I[j],Ix[j]) + A(t−1,d0)
```

`t` counts jobs on the core. `B_native` includes its own control. `S` isolates the change of producer. `X` adds overlap. An interval with `ix≤ax` hides scan execution but can still extend attention. The model treats bandwidth use as smooth within a stage. Alternating bursty phases can produce other timings. The fixed-contention sensitivity holds both stages at mixed service for the whole interval, replacing `Pair` by `max(ax,ix)`. Neither approximation is a hardware guarantee. The cluster completes at the maximum across cores in each arm.

```mermaid
flowchart LR
    F["First scan I0"] --> A0["Consume list 0"]
    F --> I1["Scan job 1"]
    A0 & I1 --> J1{"Both done"}
    J1 --> A1["Consume list 1"]
    J1 --> I2["Scan job 2"]
    A1 & I2 --> J2{"Both done"}
    J2 --> D["Final attention A2"]
```

For MSA Sim 128 Ki prefill the isolated native job costs `4961888+12211200`. The next scan in a mixed pair takes 2,359,552 and mixed-rate attention takes 16,454,656. The pair estimate is `2359552 + ceil(12211200 × (16454656−2359552)/16454656) = 12819700`. Four jobs give `X=4 × 96+2228216+3 × 12819700+12211200=52898900`. The matched native estimate is `4 × 17173088=68692352`. A one-job core has zero mixed intervals. FPGA MSA decode has one because a second independent KV stream resides on each core.

### Predicted prepared-path time

All times below are **million core clocks on the critical path**, rounded to three decimals. Each row covers all required heads and positions. `P128` here means the final 128-query prefill, `D1` the final one-query decode. `B/X` compares to the costed native schedule. `F/X` uses an optimistic serial native control with the **entire** index stage replaced by `max(padded native issue, 2n × index lines)`, retaining the same attention. Its memory term assumes distinct cold lines. This tests sensitivity to cheap software. An interleaved or cache-sharing kernel can do better. `S/X` can be computed directly to isolate overlap.

| Workload | Profile | H (Ki) | Jobs/core | First I | Sum of pairs | Last A | B | S | X | B/X | F/X |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MSA P128 | Sim | 32 | 4 | 0.557 | 37.090 | 12.211 | 53.799 | 51.073 | 49.859 | 1.079 | 1.022 |
| MSA P128 | Sim | 128 | 4 | 2.228 | 38.459 | 12.211 | 68.692 | 57.758 | 52.899 | 1.299 | 1.082 |
| MSA P128 | FPGA | 32 | 8 | 1.079 | 111.249 | 15.857 | 140.935 | 135.487 | 128.186 | 1.099 | 1.055 |
| MSA P128 | FPGA | 128 | 8 | 4.323 | 112.009 | 15.857 | 183.304 | 161.439 | 132.189 | 1.387 | 1.213 |
| MSA D1 | Sim | 32 | 1 | 0.310 | 0 | 0.382 | 0.738 | 0.692 | 0.692 | 1.066 | 0.952 |
| MSA D1 | Sim | 128 | 1 | 1.244 | 0 | 0.382 | 1.807 | 1.626 | 1.626 | 1.111 | 0.919 |
| MSA D1 | FPGA | 32 | 2 | 0.172 | 0.506 | 0.496 | 1.964 | 1.334 | 1.173 | 1.674 | 1.290 |
| MSA D1 | FPGA | 128 | 2 | 0.688 | 0.917 | 0.496 | 4.888 | 2.366 | 2.100 | 2.327 | 1.469 |
| CSA P128 | Sim | 32 | 32 | 0.341 | 98.273 | 3.166 | 205.021 | 112.217 | 101.782 | 2.014 | 1.078 |
| CSA P128 | Sim | 128 | 32 | 1.339 | 98.669 | 3.166 | 516.055 | 144.165 | 103.176 | 5.002 | 1.307 |
| CSA P128 | FPGA | 32 | 64 | 0.601 | 239.639 | 3.801 | 465.203 | 281.799 | 244.047 | 1.906 | 1.134 |
| CSA P128 | FPGA | 128 | 64 | 2.386 | 240.243 | 3.801 | 1,130.918 | 396.029 | 246.435 | 4.589 | 1.532 |
| CSA D1 | Sim | 32 | 1 | 0.341 | 0 | 3.145 | 6.351 | 3.486 | 3.486 | 1.822 | 0.977 |
| CSA D1 | Sim | 128 | 1 | 1.339 | 0 | 3.145 | 15.967 | 4.485 | 4.485 | 3.560 | 0.935 |
| CSA D1 | FPGA | 32 | 1 | 0.603 | 0 | 3.801 | 7.269 | 4.404 | 4.404 | 1.651 | 0.982 |
| CSA D1 | FPGA | 128 | 1 | 2.388 | 0 | 3.801 | 17.671 | 6.189 | 6.189 | 2.855 | 0.953 |

The totals include `96t` outside the three stage columns. For CSA D1 only one core has work. The other cores do not create fictitious parallelism. For CSA prefill each core visits its own sequence of causal lengths. At 128 Ki, taking the last position for every job would overprice earlier rows. All tables use the actual counts.

**Interpretation.** MSA prefill is dominated by repeated 1 MiB KV traversals and scalar work. The Sim 128 Ki example gains about 1.09× from overlap alone (`57.758/52.899`). The FPGA example gains 1.22×. The large CSA `B/X` values depend on the software selection budget and materialized scores. At 128 Ki the overlap factors are 1.40× and 1.61×, with the rest attributable to the chosen producer comparison. `F/X<1` on several decode rows is evidence that no decode speedup follows from arithmetic alone. A real baseline search can reverse these comparisons.

<a id="sensitivity"></a>

## 7. Sensitivity and choice of scale

Vary one input at a time at 128 Ki prefill. Values are predicted `X` in million clocks. A narrower producer leaves the physical native arrays untouched. `W=1` is an MSA-only diagnostic since the paired CSA arithmetic needs at least two heads per chunk.

| Variant | Sim MSA | FPGA MSA | Sim CSA | FPGA CSA |
| --- | ---: | ---: | ---: | ---: |
| Reference `W=P` | 52.899 | 132.189 | 103.176 | 246.435 |
| `W=1` | 63.946 | 137.361 | — | — |
| `W=2` | 56.514 | 132.189 | 104.640 | 246.435 |
| One Key slot | 55.865 | 133.168 | 103.721 | 246.712 |
| Twice the request spacing | 72.860 | 137.466 | 107.238 | 248.539 |
| Fixed contention throughout a pair | 63.804 | 135.019 | 103.917 | 246.920 |

- **Width.** Structurally narrowing Sim `W` from four to two saves one FP32 multiply/FMA lane, two max comparators and about `2 × 408 = 816` B of width-dependent register payload. It saves no native dots or principal SRAM width. Masking lanes in a full-width build changes service but saves no area. At 512 Ki CSA prefill the same change increases `X` from 173.837 to 308.041 million cycles. At full width `I_C(dx)` for the last row is 5.334 / 9.528 million against `A_C(dx)` of 3.207 / 3.821 million. The scanner dominates. FPGA at `W=2` is already the smallest paired design. Do not add dots to erase that gap in a matched experiment.
- **Buffer depth and grouping.** Reducing MSA `R` from 32 to 16 to 8 changes `X` to 52.899, 54.348, 59.211 on Sim and 132.189, 130.199, 129.326 on FPGA. Smaller jobs shorten startup and drain at the expense of rereading index Keys. The FPGA prediction slightly favors eight for this workload. Expose `R` in software, keep the 32-row comparison for matched reuse and sweep both arms. Cutting the maximum to 16 saves no operand or winner SRAM because CSA still sets both maxima.
- **Contention.** With no service recovery in the mixed interval, Sim MSA at 32 Ki predicts `53.799/62.133 = 0.866×`. Here even a correct overlap schedule can lose to serial native execution. The release model gives 1.079×. Record client time series before adopting a policy. Software can always use the serialized Indexer arm when overlap harms the consumer.
- **Area versus service.** A single Key slot loses refill overlap without saving a width slice. A second independent scan context would compete for the same K64 beats, result slots and miss capacity. One context and one radix engine meet the stated steady arrivals. Revisit them only if measured stalls show that selection or job transitions dominate.

### Comparison boundary

This model starts with prepared operands and includes modeled submission, staging and output traffic. It excludes projections, compression, packing, page-table construction, host transfers, boot and run-level drain. In [E12](../../experiments/level3-rtl/e12-kernel-performance/README.md) also measure the first-index-dot to last-output-store interval, which excludes part of this model's setup. A complete operator must add arm-specific preparation and updates before reporting a complete speedup. For example common preparation `p` changes `B/X` to `(p+B)/(p+X)`. Record separate time for output visibility and [E14](verification.md#e14) reset-release-to-DDR-drain. Do not extrapolate these ratios to routed frequency or full-model throughput.
