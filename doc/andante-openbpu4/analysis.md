# Sizing the Indexer and predicting operator cycles

**Decision.** Use all existing K64 lanes, one 64 B read plus one 64 B write per cycle in the operand store, two 16-Key slots, one scalar retained selector and one job in flight per core. CSA uses the 64 heads of a single row to fill the lanes. At long CSA contexts the K64 issue rate limits even a perfectly supplied scanner.

These are three different kinds of numbers.

- **Structural peaks and floors** follow from [the ISA](../openbpu4/supported_instructions.md) and [module specifications](../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#module-index). They exclude unpromised service.
- **Predictions** use the explicit service and software costs in sections 4–7. The [executable arithmetic](model.md) reproduces every scenario. Change the constants to test a different implementation.
- **Measurements** of the prepared CSA path come from [full-cluster replays](../../experiments/level3-rtl/e12-kernel-performance/csa/). Upstream preparation and the complete E12 operator remain outside those measurements. The [register-only RTL microbenchmarks](../../experiments/level3-rtl/e12-kernel-performance/simt-fpu/) test FP issue and dependency behavior. Their timing, [SM120 calibration](../../model/hybrid/workloads/csa/baseline.md) and historical 32-lane replay time are excluded from the operator estimates.

### Executable CSA alternative

Use the [replay-calibrated model](model.md#replay-calibrated-csa-model) when assessing the [optimized native kernel](supported_instructions.md#44-executable-csa-schedule). The old CSA rows in sections 5–7 provide a historical reference for the former 128-Key staging and repeated 256-Key merge assumptions. They should not be used as the expected speedup of the executable kernel.

The direct schedule issues 32 M8N32K64 commands for 64 Keys, with a dot issue floor of `8192/P` clocks. Eight eight-Key packets need four windows each. A packet initializes four sums and performs `4 × (16 MAX + 8 MUL + 8 FMA + 8 ADD)` plus three final additions, or 167 warp FP instructions. The four sums preserve the required order. Per block the workers therefore issue 1,336 FP instructions, 512 scalar weight loads, 32 windows and eight score stores. Including just these instructions, 32 MMA requests, eight scale reads, 16 scale moves and one scale window gives a second floor of `2 × 1945 = 3890` clocks at one instruction every two clocks. Use the larger of the two floors. Both omit loop control, packet addressing, joins, uncovered memory latency, scoreboard hazards and the selector. A larger worker count cannot raise the single issue ceiling.

The previous model summed long chains of dot, window, scratch-store and scalar costs. With two D banks the native producer can work on one block while independent workers read and reduce the preceding block. The direct variant removes the intermediate dot stores and quartet shuffles. Its cost includes the once-per-row Q gather, weight loads, the score workspace and a variable number of radix passes. The selector can terminate on an exact prefix or compact to a smaller list. A new score distribution can alter its cost even at fixed length. Use true score-ready, selection, QK, softmax, PV and output events to calibrate both sides. Keep the simultaneous-fire counters as evidence of overlap and count each elapsed edge only once.

## 1. Work and issue floors

Let `N` be the core count, `P` the paired dot width, `H` the number of original tokens, `J` the visible **index** tokens or compressed entries, and `L` the number of attended KV vectors. One beat yields `P` scalar K16 or K64 dots. Count a multiply and add as two operations. The native issuer can choose one format per cycle. With IDX enabled, K16 and IDX K64 have independent issue paths.

| Profile | K16 / K64 dots per core-cycle | Cluster K16 / K64 operations per cycle | Cycles per M8N32, either format | Cycles per 8 × 4 slice |
| --- | ---: | ---: | ---: | ---: |
| Sim | 4 / 4 | 512 / 2,048 | 64 | 8 |
| FPGA | 2 / 2 | 128 / 512 | 128 | 16 |

At 50 MHz the FPGA arithmetic peaks are 6.4 and 25.6 GOP/s respectively. These count useful products only when all lanes and features are live. The [tensor wrapper](../../rtl/openbpu4/baseline/openbpu4_tensor.sv) connects the [shared issue mux and tagged return path](rtl_specs/openbpu4_idx_issue.md#shared-issue-and-independent-returns) when `ENABLE_IDX=1`. A native K64 offer takes that edge. A queued command still waiting for data or D credit leaves the opportunity available. Native K16 and IDX K64 can each accept a beat at the same edge, with separate destinations five edges later. The tables assume **no competing native K64** in the mixed interval. Add one lost issue opportunity per ready IDX candidate blocked by native K64 and recompute exposed stalls. Unbounded native traffic has no finite progress guarantee.

The [five-edge pipeline](../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#allegro-adaptation) does not require five idle edges per beat. For the following native timeline assume fixed fabric returns, all required bank grants, a covered commit already waiting on this last record and no older record blocking retirement. The [native final beat](../openbpu4/rtl_specs/tensor_core/openbpu4_tc_mma_engine.md#edge-timeline) at `e` pushes a D slice at `e+5`, grants it at `e+6`, returns FIFO credit at `e+7`, receives D ACKs at `e+9`, permits head retirement and a covered commit arrival at `e+10` and reuses that full-queue record at `e+11`. The [engine](../../rtl/openbpu4/baseline/openbpu4_tc_mma_engine.sv) matches the last ACK into `engine_done_mask` at `e+9`. The [tracker](../../rtl/openbpu4/baseline/openbpu4_tc_commit_tracker.sv) can clear the record bit that edge even if an older command delays queue reuse. A dependent C read granted at `e+10` returns from the [fixed TMEM path](../../rtl/openbpu4/baseline/openbpu4_tmem_fabric.sv) at `e+12` and feeds issue from the registered slot at `e+13`. M8N32 has seven intervening slices before reusing slice zero. Even M8N16 has three. At `P=4` this leaves at least 24 issue edges. M8N8 has only eight, so extrapolating uninterrupted service to that shape would be unsafe.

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
| W | `512 × 8` | 4,096 B, one 64-bit 1R1W bank, 8 B/cycle each way |
| Incoming ranks | `2 × 256 × 4` | 2,048 B, two regions of one 32-bit 1R1W bank, 4 B/cycle each way |

These **three** logical banks suffice. The parallel primitive slices and separately costed registers are in [U250 planning](verification.md#2-u250-implementation-prediction). No read replication is assumed. The [staggered reads](proposal.md#5-dot-issue-and-reduction) require 16 B-pair reads per chunk plus `P` Q-value reads, one Q-scale read and at most one weight read. This is at most `(16+4+2)/32 = 0.6875` SRAM reads per issue edge on Sim, `20/32 = 0.625` on FPGA, with the Key scale read in setup. A full line reply can arrive on any of those edges. Hence two independent directions, with peak one word per direction and no requirement for two read addresses. The next Key slot hides refill only when refill time fits in the current group. A third slot cannot overcome a sustained bandwidth deficit.

### Reducer and selector

- Each CSA chunk produces `16P` head dots in 32 cycles. Pairing needs exactly `16P` multiply/FMA operations and `8P` additions per chunk before the tree. Thus `P/2` II-1 multiplier lanes and one adder cover `P=4,2`. One multiplier at `P=4` would stretch the 32-edge interval to at least 64. The separate adder is an ADD-only instance with one operand internally fixed to 1.0. The three Sim or two FPGA arithmetic instances expose 1,866 or 1,244 register bits per core before pruning, plus `7 × (6 + 7) = 91` bits for external validity and destination history. The [named payloads](verification.md#2-u250-implementation-prediction) count the shared accumulator once. These figures are source-level predictions. The [seven-stage FP32 leaves](rtl_specs/openbpu4_idx_reduce.md#fp32-pipeline) write results at `s+7`. The first pair is readable at offset 24, the last accumulation by 63, and the tree starts at 63. This retains the rank stream at offsets 103 through 118 and allows successive groups to start 648 / 1,160 cycles apart with operands and sinks ready. Peak sustained demand is 0.02469 / 0.01379 scores/cycle. The stage model budgets 650 / 1,162 cycles per group. Buffer the short one-score/cycle write burst.
- A scalar 16-bin radix merge has capacity `256/7168 = 0.03571` incoming scores/cycle. A 128-entry batch would allow only `8 × 648 = 5184` cycles on Sim. Nine scans of at most 640 entries plus overhead require `8(640+2+16)+640+2 = 5906`. A 256-entry batch is the smallest power of two that fits both rates at this port width. FPGA alone could use 128 entries because eight groups allow 9,280 cycles. Two 128-entry regions still need the same half-BRAM width as two 256-entry regions. Doubling the merge lanes cannot improve the long-run group rate here.

## 3. SMEM and TMEM feasibility

SMEM has 32 word banks, 128 B read and 128 B write on distinct rows, one full-row client per direction. TMEM has 16 banks of 16 B with independent reads and writes. One aligned 8 × 4 transaction uses eight banks, 128 B. Check demand at each client and bank separately. IDX adds one 128 B descriptor read and 16 full-row stores per job, **zero** TMEM traffic. Its SMEM priority can delay LSU. Delay publication when a higher-priority grant wins. Numerical examples assume the required grants are available.

| Native work | TC SMEM reads | SMEM delivery or repack | TMEM C / D bytes | Window traffic |
| --- | ---: | --- | ---: | --- |
| CSA attention, one query | `160 × (64 × 768 + 32 × 1280) = 14417920` B | 5 MiB raw DXA plus 5 MiB each of LSU raw reads and packed writes, 80 KiB probabilities | `79616 × 128 / 81920 × 128` | `4 × (304+80) × 512` B |
| Native scoring, 128 Keys per eight Q vectors | `8 × 1280 = 10240` B | Share one 8,704 B index block across all groups | `32 × 128 / 64 × 128` plus scale reads | Eight final windows plus amortized scale stores |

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

The following table prices Key traffic at the fastest unstalled group cadence (648 / 1,160 cycles for CSA), without Q startup. A full CSA consumer needs 8 / 4 B per ideal K16 issue edge from L2 for KV. The sum in the last column assumes both stages try to run at their respective unthrottled rates on every core. Compare that simultaneous demand to the cold 32 B/edge ceiling to locate infeasible cases.

| Job | Key B/edge per core `1088/T`, Sim / FPGA | Concurrent cluster demand including attention, Sim / FPGA |
| --- | ---: | ---: |
| CSA one row | 1.68 / 0.94 | 38.72 / 9.88 |

An all-cold concurrent CSA prefill step at the final-row extent needs `2N(34888+81920) = 934464 / 467232` grants. This example omits attention Q, translations and output. A same-sequence CSA schedule can benefit from shared Keys. A four-way L2 can also evict a line before another reader arrives. Measure lookup, coalescing, miss and DDR counters separately.

### A constructive reference scenario

Use `n` participating cores. In the studied prefill `n=N`. CSA decode uses `n=1`. Define line spacings `d0=max(4,2n)` for one main client per core and `dx=4n` when both clients run. Price all read lines as independent cold misses, ignoring sharing. Charge output traffic conservatively at the same spacing, with one 32 B store group per write transaction and no combining credit. Round robin provides no fixed service rate.

An illustrative read-only interior trace has a lookup on each even edge `e`, AR at `e+1`, R at `e+8`, installation and enqueue at `e+9` and requester transfer at `e+10`. Rotate eligible clients at the indicated spacing. Returned MSHRs get priority on the odd edges. Five MSHRs cover the steady stream if the selected ways are available. A lookup at edge 0 releases its MSHR at 9 for reuse at 10. Even at spacing four a requester can reuse its four tags. For DXA, issue consecutive halves on successive turns. After the second reply grant the assembled 128 B line on the next edge and ACK one later. Four line slots suffice. At spacing four, first half at 0 and second at 4 allow grant at 15 and slot reuse at 16, before the fifth pair at 32. This trace depends on timely offers, disjoint lines, no extra fanout and prompt acceptance. Short read intervals and alternating clients are approximated with a fixed allowance.

Output service assumes 64 B aligned arrays in the [software store order](supported_instructions.md#output). For a write admitted at 0, AW and W at 1 and B at 8, another write to the same line is first eligible at 9. Two adjacent half-line stores at spacing four would violate this assumption. Interleave at least three distinct lines at the minimum spacing before returning to a line. Space the two LSE halves around the BF16 stores. The four-entry L1D buffer can drain one offered group at a time at this cadence, with at most three outstanding writes per core at spacing four. If B takes longer than the reuse interval, charge the same-line stall and any head-of-line blocking at L1D.

Let `D(k,d) = kd + 16` for `k>0` 64 B requests, zero otherwise. The 16-edge allowance covers phase entry, last return, registered handoff and isolated grant/ACK at the stated latencies. Use `max(16,d)` for serialized page and sink lookups through the one-miss L1D. Charge explicit copy setup separately below. Any extra descriptor stalls, fabric conflicts, WBU delays, finite write-buffer stalls or slower DDR must change the service inputs or be added as observed bubbles. A doubled-spacing case appears in section 7. For general modeling increase spacing to cover tag and MSHR lifetimes and extend the tail as well if the last reply no longer fits. There is no finite bound under arbitrary AXI backpressure.

## 5. Stage model

All times below are cycles. Keep `P` fixed for the machine. `W≤P` is the number of useful Indexer lanes, normally `P`. Let `Train(k,L,U)=L+(k−1)max(L,U)+U` describe `k>0` identical double-buffered panels with isolated load `L` and use `U`. It includes the first load and last use. Model zero panels as zero. The corresponding single-buffer cost is `k(L+U)`.

### Asynchronous scan

For `g=ceil(J/16)` groups define `Q=72` as setup lines, `L=D(17,d)` and `T=138+32(64/W)`. This CSA budget includes two slack cycles beyond the earliest next start. The [executable estimates](model.md) use the budget throughout. Let the finish time of group `i`, numbered from one, be

```text
E(i) = D(Q,d) + L + T + (i−1) max(L,T)
M(0) = 0
M(k) = max(M(k−1), E(min(16k,g))) + 7168
I_C  = M(ceil(g/16)) + 576
```

The fixed reservation pessimistically prices even a direct append and a short merge. `M(k)` includes any wait for the previous merge. Earlier full merges cannot back up the rank banks at the specified rate. For empty history charge only export. Add a separate 96-edge serialized per-job control allowance for descriptor writes, fence, probe, validation, submission and phase bookkeeping. Assign 32 each to descriptor construction and stores, fence plus validation, and issue and join overhead. The last 32 include two edges between selection and export, covering the finish transition after the last CSA merge. A late wake after the scan is charged as an additional stall if outside this allowance.

<a id="scalar-service"></a>

### Warp FP issue and dependencies

The [SIMT FPU](../openbpu4/rtl_specs/simt/openbpu4_simt_fpu.md) has eight live tags per core, shared by all warps and operation classes. The same implementation runs with either value of `ENABLE_IDX`. An active warp instruction processes up to eight lanes. A single active lane still needs a tag and an issue slot. The [dedicated IDX reducer](rtl_specs/openbpu4_idx_reduce.md#fp32-pipeline) has its own fixed seven-stage pipelines at II 1 and consumes no SIMT issue slots or tags.

The [pinned RV64D build](../../integration/openbpu4/baseline/prepare-fpu.sh) uses eight logical lanes in both profiles. Sim has eight PEs per class. FPGA has four FMA, four conversion, four NCP and one DIV/SQRT PE. Each warp instruction occupies the registered input from execute edge `e` until its last batch enters the arithmetic. Each class retains its full arithmetic depth. Two-batch classes omit the private output stage and both profiles use a two-entry registered response buffer. The following table assumes no stalls. A dependent reads the result strictly after accepted writeback, at the first available execute slot.

| Warp instruction | Arithmetic stages | Issue → accepted writeback | Issue → dependent issue | Independent stream ceiling, warp instructions/clock |
| --- | ---: | ---: | ---: | ---: |
| ADD, SUB, MUL, FMA | 12 | 15 | 16 | 1/2 |
| DIV, SQRT on Sim | 32 | 35 | 36 | 8/36 |
| DIV, SQRT on FPGA | 32 | 42 | 44 | 1/8 |
| Conversion, including the RV64 stage | 6 | 9 | 10 | 1/2 |
| Max, compare, raw move (NCP) | 2 | 5 | 6 | 1/2 |

These are **unstalled timing assumptions and structural ceilings**. Each lane pipeline can accept independent work at II 1. Synchronous fetch and execute limit the whole core to **one instruction every two clocks**, shared with integer, LSU and command traffic. The steady rate for `k` independent chains of one class with dependent gap `g` and minimum issue spacing `i` is at most `min(1/i, min(k,8)/g)` on this grid. Use `i=8` for FPGA division and square root and `i=2` otherwise. A shared divide can also delay the next independent FMA. For example on Sim eight divides at 0, 2, …, 14 fill the table. The first writeback at 35 permits the ninth issue at 36, even with a ninth destination. One dependent FMA chain sustains at most 1/16 warp instructions per clock. Eight independent chains can reach 1/2, or four lane FMAs per clock at full mask. Adding warps alone cannot exceed the shared front end. Return collisions, writeback stalls, register and window dependencies, branch/control work and short batches reduce achieved warp throughput. Measure it as accepted FP instructions per elapsed core clock, reporting masks and the code mix.

```mermaid
flowchart LR
    E["FP issue e<br/>reserve tag"] --> V["First batch e+1<br/>FPGA FMA last batch e+2"]
    E --> I["Independent issue e+2<br/>if ready and a tag is free"]
    V --> R["Arithmetic and response buffers"]
    R --> W["FMA writeback e+15<br/>release tag on acceptance"]
    W --> U["Dependent issue or tag reuse<br/>from e+16"]
```

For predictions, interleave `k` independent vector chains in one warp, one operation per chain in each of `r` rounds. Use distinct destinations, reuse a chain's register only after its writeback and drain each batch before switching phases. This simple software schedule leaves opportunities for further interleaving. It requires neither helper warps nor a reorder of any FP sum.

```text
Wave(k,g,r) = (r−1) max(2k,g) + 2(k−1) + g     for 1 ≤ k ≤ 8
A(k,r) = Wave(k,16,r)    Dv(k) = Wave(k,36,1) on Sim
                         Dv(k) = 8(k−1) + 44 on FPGA
C(k,r) = Wave(k,10,r)    N(k,r) = Wave(k,6,r)
```

Omitted `r` means one. An eight-vector divide batch costs 50 cycles on Sim and 100 on FPGA. A single divide costs 36 and 44 respectively. Reprice both native and IDX consumers with their common profile. The first term prices dependent rounds or front-end saturation, whichever limits progress. The last two terms cover final issue and drain. Four independent MUL → MADD → ADD chains take `A(4,3)=54` clocks. Charging twelve full latencies loses their overlap. Pricing at twelve issue slots alone would miss both dependencies and the tail. Add integer, memory and control allowances separately. The [executable model](model.md) compares this schedule with the earlier RTL and historical software prices separately.

### Matched native scoring

Use the [packed native control](supported_instructions.md#43-matched-native-scoring-control). An aligned [window](../../rtl/openbpu4/baseline/openbpu4_tmem_window.sv) uses four 128 B blocks. From acceptance at 0 with all grants and writes available, `LD16` reads at 1, 8, 15 and 22, receives each block two edges later and emits four registers per block through 28. It completes at 29. `ST16` pairs 16 requests and captures with four grants at 9, 18, 27 and 36, then completes with the final ACK at 39. Budget `LD=40` and `ST=56` including software overhead. Allow command admission during earlier beats within the four-record MMA queue and eight commit records. Budget 32 edges per native batch for startup, last ACK, commit and phase control. Hold each panel until completion.

```text
SA = N(2) + 2 × 8 = 24                   SB = 4 [N(8) + 8 × 8] = 336
collapse = N(4) + N(2) + N(1) = 26
```

**CSA reference from PR #45.** Score eight Q groups in two waves using one 128-Key buffer, eight A windows and two B windows. Read 64 result windows into 1,024 vector stores at four cycles each. Pad compute to `b=ceil(J/128)` blocks. Process four independent token pairs together, with four lanes per token. Each of the eight head groups covers one even/odd pair per lane. Batch the eight ReLUs, then interleave the four MUL → MADD → ADD chains, preserving the accumulation order across groups. Allow 24 clocks per token pair and head group for loads, bank replay and control. Two XOR shuffles per pair cross the integer file, with a move each way and one ADD per round. Include one final rank move and 16 clocks per pair for integer shuffles, ranking and stores.

```text
PAIR4 = N(8) + A(4,3) + 4 × 24 = 170
TREE4 = 2 [2 N(4) + A(4)] + N(4) + 4 × 16 = 168
U_C = D(136,d) + 32 + 10 ST + 8 SA + SB + 2 × 32
      + 16384/P + 64 LD + 1024 × 4 + 16 (8 PAIR4 + TREE4)
B_C = 96 + D(72,d) + b U_C + Top512(J) + 576
```

**Native Top-512.** Independently price [eight-lane software radix selection](supported_instructions.md#43-matched-native-scoring-control). Partition live ranks into successive batches of up to 256. For each of the first two batches append its `u` live entries at `16 ceil(u/8)` clocks. For each later batch scan `v=ceil((512+u)/8)` vectors of eight ranks. Budget 32 clocks per vector per digit for prefix testing, nibble extraction and lane-private counter updates, plus 32 per bin for initialization, lane reduction and cutoff choice. Allow 96 clocks per vector for two prefix counts, tie handling and ordered survivor stores. These are unmeasured integer and LSU budgets, independent of the 7,168-edge hardware merge reservation.

```text
Top512(J) = sum of append costs and [8 (32 v + 16 × 32) + 96 v] per cutoff batch
full cutoff batch = 37,888 clocks
```

The last 128 Ki row on Sim costs `256 × 37488 = 9596928` clocks for block processing and `1024 + 126 × 37888 = 4774912` for selection, giving `B_C=14373104` including setup and publication. The [optimistic native sensitivity](#6-fill-steady-state-and-drain) removes both reduction and selection costs. Use a faster validated schedule whenever available.

### Common BF16 attention

Both arms use the [same BF16 QK and PV](supported_instructions.md#4-common-native-path) and the same SIMT software. The [full exponential](../../experiments/level3-rtl/e12-kernel-performance/csa/stable_exp.h) runs on four independent token vectors, including the masked tail. Use two arithmetic steps for the exponent argument, two dependent conversions, two range-reduction FMAs and seven dependent Horner FMAs. Charge the cutoff comparison, two raw moves and 24 integer clocks per vector for predication and gradual underflow. Reload three constants per four-vector batch. Short batches for the running masses and sink have space to keep them resident.

```text
EXP(k) = [N(3) if k=4 else 0] + N(k) + A(k,2) + C(k,2) + A(k,9) + 2 N(k) + 24k
EXP(4) = 356
Logits(L) = (L/8) [A(8) + N(8)] + collapse
          + (L/4) [A(4,2) + EXP(4) + A(1,4)] + (L/8) [N(8) + 8 × 16]
Logits(640) = 89,146
```

`Logits` covers one eight-head group. Pass one scales and updates eight independent maximum streams, then collapses them. Pass two rescales and subtracts the maximum, evaluates four exponentials and **sums them in token order** with one dependent ADD chain. The last term moves and packs probabilities and covers control and stores. CSA stores FP32 exponentials in TMEM, then pays this packing term only once, after its separate normalization pass.

For CSA the sink contributes to the maximum and sum, with no V. The [base-two LSE](supported_instructions.md#42-csa-attention) begins with independent `u−1` and `u+1`. Charge the two divides, square, seven Horner FMAs, scaling, exponent restoration, maximum addition, conversion, bit moves and integer decomposition.

```text
SINK = EXP(1) + 2 A(1) + N(1) + 8 = 284
LSE  = A(2) + 12 A(1) + 2 Dv(1) + C(1) + 2 N(1) + 16 = 320 (Sim) or 336 (FPGA)
L_C  = D(256,d) + 16 × 8
QK   = Train(40, L_C, 8192/P + 32(128+32))
PV   = Train(40, L_C, 8192/P + 16(512+32))
scalar = 2 [Logits(640) + SINK + LSE] + 160 Dv(8) + 128 [N(8) + 8 × 16] = 206,444 (Sim) or 214,476 (FPGA)
A_C  = 128 + D(644,max(d,16)) + 640 × 8
       + 4 × [D(256,d) + QK + PV + 80(3 LD+ST) + 64 LD + scalar + D(514,d)]
```

Charge 640 cold page lookups, four sink lines, eight edges per translation and 128 setup edges. Cache slot numbers locally. Allow 16 copies per raw panel, 16 contiguous 32 B row copies per QK tile and 16 tokens × four eight-feature groups per PV transpose, each at eight edges including bank replay. Add 32 per scratch fence and command pair through release. Per batch include three logit reads, an exponential store and one output read per corresponding window, 1,280 normalizations, 1,024 BF16 output conversions, 512 output stores and two LSE stores. Sim isolated QK and PV trains take 288,912 and 432,272 clocks per batch. FPGA gives 369,808 and 513,168. Total isolated prefill attention per query is 3,817,408 / 4,484,384. Reprice both arms together when the transpose or scalar schedule changes.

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

A one-job core has zero mixed intervals.

### Predicted prepared-path time

The CSA entries below price the pre-optimization reference. Use [measured anchors](model.md#forecast-from-two-measured-waves) for the current native implementation.

All times below are **million core clocks on the critical path**, rounded to three decimals. Each row covers all required heads and positions. `P128` here means the final 128-query prefill, `D1` the final one-query decode. `B/X` compares to the costed native schedule. `F/X` uses an optimistic serial native control with the **entire** index stage replaced by `max(padded native issue, 2n × index lines)`, retaining the same attention. Its memory term assumes distinct cold lines. This tests sensitivity to cheap software. An interleaved or cache-sharing kernel can do better. `S/X` can be computed directly to isolate overlap.

| Workload | Profile | H (Ki) | Jobs/core | First I | Sum of pairs | Last A | B | S | X | B/X | F/X |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CSA P128 | Sim | 32 | 32 | 0.341 | 118.452 | 3.817 | 235.361 | 133.071 | 122.613 | 1.920 | 1.065 |
| CSA P128 | Sim | 128 | 32 | 1.339 | 118.781 | 3.817 | 582.079 | 165.020 | 123.941 | 4.696 | 1.256 |
| CSA P128 | FPGA | 32 | 64 | 0.601 | 282.689 | 4.484 | 527.938 | 325.564 | 287.780 | 1.835 | 1.114 |
| CSA P128 | FPGA | 128 | 64 | 2.386 | 283.201 | 4.484 | 1,265.022 | 439.793 | 290.077 | 4.361 | 1.452 |
| CSA D1 | Sim | 32 | 1 | 0.341 | 0 | 3.797 | 7.300 | 4.138 | 4.138 | 1.764 | 0.981 |
| CSA D1 | Sim | 128 | 1 | 1.339 | 0 | 3.797 | 18.030 | 5.136 | 5.136 | 3.510 | 0.943 |
| CSA D1 | FPGA | 32 | 1 | 0.603 | 0 | 4.484 | 8.250 | 5.088 | 5.088 | 1.622 | 0.984 |
| CSA D1 | FPGA | 128 | 1 | 2.388 | 0 | 4.484 | 19.767 | 6.872 | 6.872 | 2.876 | 0.958 |

The totals include `96t` outside the three stage columns. For CSA D1 only one core has work. The other cores do not create fictitious parallelism. For CSA prefill each core visits its own sequence of causal lengths. At 128 Ki, taking the last position for every job would overprice earlier rows. All tables use the actual counts.

**Interpretation.** Overlap alone (`S/X`) predicts 1.331× / 1.516× for 128 Ki CSA prefill. The larger matched CSA ratios include replacing substantial software reduction and selection work. Several decode rows have `F/X<1`. A faster native kernel can beat these IDX predictions.

### Separating FP service from software changes

At revision `0cdb125` the single outstanding instruction wrote back after 14/34/8/4 clocks for arithmetic, division, conversion and NCP respectively. The owner could only fetch again **after** that writeback, making the single-warp issue gaps 16/36/10/6 even before an independent instruction, a non-FP operation or a fence. The serial model charges the gap for the final FP instruction before entering the next phase. The registered shared output adds one edge to full-width writeback. The scoreboard lets a warp fetch while a result is pending, retaining the unstalled dependent gaps on Sim. The FPGA profile keeps those gaps except for DIV/SQRT, whose shared PE raises the dependent gap to 44.

For 128 Ki prefill hold the revised operation counts, selection, memory service and overlap policy fixed. The `0cdb125` prediction replaces each `Wave(k,g,r)` by `krg` for one active warp. The historical sensitivity instead uses `kr` times the old allowances of 18/38/12/8. Those allowances included estimated overhead and were never measured instruction latencies. Times below are **predicted million clocks**. The table isolates FP service from software changes, including the faster native selector.

| Workload | Profile | Historical B / X times | `0cdb125` B / X times | Pipelined B / X times | B/X `0cdb125` | B/X pipelined |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CSA | Sim | 871.665 / 169.220 | 813.528 / 161.169 | 582.079 / 123.941 | 5.048 | 4.696 |
| CSA | FPGA | 1,842.136 / 378.656 | 1,725.862 / 362.544 | 1,265.022 / 290.077 | 4.760 | 4.361 |

The [original schedule at `0cdb125`](https://github.com/yuhin777/Andante/blob/0cdb1252df38a390150bbdbb1929594cf82acd96/doc/andante-openbpu4/analysis.md#6-fill-steady-state-and-drain) predicted CSA ratios of 5.693× / 5.345× on Sim / FPGA. Comparing those numbers with the last column includes changes to the software schedule and Top-K estimates as well as FP service. Only the last **two** columns isolate the FP change under the revised schedule.

CSA benefits directly from pipelining its native 64-head reduction, while the dedicated IDX arithmetic has unchanged service. A shorter consumer also leaves less time to hide the next scan.

<a id="sensitivity"></a>

## 7. Sensitivity and choice of scale

Vary one input at a time at 128 Ki prefill. Values are predicted `X` in million clocks. A narrower producer leaves the physical native arrays untouched. The paired CSA arithmetic needs at least two heads per chunk.

| Variant | Sim CSA | FPGA CSA |
| --- | ---: | ---: |
| Reference `W=P` | 123.941 | 290.077 |
| `W=2` | 125.334 | 290.077 |
| One Key slot | 124.446 | 290.338 |
| Twice the request spacing | 127.575 | 292.063 |
| Fixed contention throughout a pair | 124.771 | 290.685 |

- **Width.** Narrowing the Sim producer from four lanes to two removes one multiply/FMA pipeline, two max comparators and `2 × 408 = 816` B of named register payload. It saves no native dots or principal SRAM width. At 512 Ki CSA prefill this raises `X` from 174.491 to 308.694 million cycles. With full width the final-row `I_C(dx)` is 5.334 / 9.528 million against `A_C(dx)` of 3.858 / 4.505 million. The scan is exposed, especially on FPGA. Two lanes are the smallest paired design.
- **Contention.** With no service recovery, fixed contention throughout a pair yields `124.771` million cycles on Sim and `290.685` million on FPGA. Record client time series before choosing a policy.
- **Area versus service.** A single Key slot loses refill overlap without saving a width slice. A second scan context would compete for the same K64 beats, result slots and miss capacity. One context and one radix engine meet the stated arrivals. Revisit them if measured stalls show that selection or job transitions dominate.

### Comparison boundary

This model starts with prepared operands and includes modeled submission, staging and output traffic. It excludes projections, compression, packing, page-table construction, host transfers, boot and run-level drain. In [E12](../../experiments/level3-rtl/e12-kernel-performance/README.md) also measure the first-index-dot to last-output-store interval, which excludes part of this model's setup. A complete operator must add arm-specific preparation and updates before reporting a complete speedup. For example common preparation `p` changes `B/X` to `(p+B)/(p+X)`. Record separate time for output visibility and [E14](verification.md#e14) reset-release-to-DDR-drain. Do not extrapolate these ratios to routed frequency or full-model throughput.
