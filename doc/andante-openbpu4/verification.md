# Implementation boundaries and validation

This is a plan for module specifications and later experiments. The [architecture](proposal.md), [software ABI](supported_instructions.md) and [cycle model](analysis.md) describe a proposed machine. Counts below are derived expectations. No RTL build, simulation, kernel replay, placement or board run is claimed.

## 1. RTL ownership

Use one hierarchy with `ENABLE_IDX` and the existing `NUM_CORES`, `DOT_P` and `L2_BYTES`. Baseline elaboration removes the extension and ties the existing IDX offer low. Keep the [baseline module contracts](../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#module-index) as the source for unchanged behavior, and use the [Indexer module index and ENABLE_IDX delta](rtl_specs/openbpu4_idx_top.md#module-index) for the extension modules.

| New module in each enabled core | State and output responsibility |
| --- | --- |
| [openbpu4_idx_ctrl](rtl_specs/openbpu4_idx_ctrl.md) | Local `1,024`-bit probe/job snapshot, descriptor checks, accepted job, group progress, empty bypass, export sequencer and `57`-bit first numeric fault latch. Own the core-local SMEM request and final ACK pulse. |
| [openbpu4_idx_fetch](rtl_specs/openbpu4_idx_fetch.md) | Ordered plane cursor, four tagged word destinations, operand SRAM write, per-slot received counts and tagged L2 client. |
| [openbpu4_idx_issue](rtl_specs/openbpu4_idx_issue.md) | Operand read scheduling, Q and B latches, masks, live scale and weight checks, partials, outstanding dot accounting, stable IDX beat and response routing by returned tag. |
| [openbpu4_idx_reduce](rtl_specs/openbpu4_idx_reduce.md) | Max banks, ping-pong high results, weight snapshots, fused reducer, lane sums, live dot and reduction finite checks and rank production. |
| [openbpu4_idx_select](rtl_specs/openbpu4_idx_select.md) | Ordered block/region queue, retained W, incoming ranks, histograms, cutoff equality count, ID stream and E14 diagnostic words. |

Use the following internal handoffs in addition to the [external channels](proposal.md#4-command-and-data-movement). A ready/valid handoff transfers ownership on fire. Fixed-latency returns use pre-reserved destinations. Each entry below describes a local interface independent of the external L2 tags.

| Producer → consumer | Payload and acceptance | Release |
| --- | --- | --- |
| Router ↔ control | Retain `{wid:3,rd:5,slot:4,dest:1,parity:1}` (`14` bits) in the router probe and pulse `idx_probe_req` after static check. Control holds the sole `1,024`-bit snapshot locally and returns held `{idx_probe_done:1,idx_probe_ok:1}`. | Consume on final decision: success pulses `9`-bit `idx_start` (`{wid:3,slot:4,dest:1,parity:1}`) promoting the snapshot and locking `slot`; failure pulses `1`-bit `idx_probe_abort`. Release regardless of WBU. |
| Control → fetch → issue | Setup with active descriptor. Request `{group:16,slot:1,live:5}` once per group. Expose registered setup/slot ready bits only after all required words land. Issue reads `word[6:0]` and receives 512 bits at grant +1. | Release slot by index on group finish. Never couple response ready to scan progress. |
| Issue ↔ reducer | Check bank availability before the first CSA high offer. On beat 16 fire claim that bank and capture `P` weights. Forward both halves as `{tag:17,mask:P,data:32P}`, deriving the live mask from the returned tag and held group. | Each live MSA high updates its row maximum. Release a CSA bank on its final even-term read for reuse on the next edge. |
| Control/reducer → selector | Reserve 1 to 16 contiguous ranks by `{base_id:32,count:5}` on the CSA group start edge. One rank and valid per edge into the reserved region. For MSA freeze `{block:12,bank:1,rows:6}` on final maximum. | Free the MSA bank after the last row update. Release a CSA region only after compaction drains. |
| Selector → control → SMEM | Stream 32-bit words in result order including fill and diagnostics. Start a row only with space for 32 words. Stop between rows until previous ACK. | Last ACK and locked-slot arrival are one event. No ready path back into the fixed ACK. |

See the [ENABLE_IDX integration delta](rtl_specs/openbpu4_idx_top.md#enable-idx-delta) for module-level integration specifications across existing owners:

| Existing owner | Required change or invariant |
| --- | --- |
| `openbpu4_pkg`, SIMT decoder, ISU and WBU | Feature gate, widened request type, full decode, per-warp held submission and all-lane status. Preserve 42-bit reply, shuffle and native register interlocks. |
| `openbpu4_cmd_router` | With `ENABLE_IDX = 1`, check two arbitration visits, `14`-bit registered probe ownership, `req[w].ready` gating on active probes and held responses, Step 1 reject pulses, final decisions, slot locks, Step 3 rejects and teardown including `dot_empty_i`. With `ENABLE_IDX = 0`, allow baseline request buffering behind a held response and block reselection. |
| `openbpu4_barrier_unit` | Export claimable, parity, lock and the parked IDX waiter's wake pulse. Include locked arrival, gate mutations in the same aggregate, and require `idx_locked == 0` in `bar_drained_o` and `cta_clear` assertions. Preserve other slots and wake history. |
| `openbpu4_smem_fabric` | Full-row descriptor read and export write, work-conserving `TC > DXA > IDX > LSU` port arbitration and registered completion. Extend drained predicate. |
| `openbpu4_tc_dot_array` | Connect `idx_fp4_beat` (`idx_fp4_ready`) and non-stalling `idx_fp4_rsp_valid`/`idx_fp4_rsp`, route `empty_o` to router teardown, keep native beat timing and internal source bit, and forward native K16 and K64 fire pulses for separate accounting. |
| `openbpu4_l2_cache` | Per-core IDX request and reply, source fields in primary and secondary, round robin, line hazards, counters, reset and abort. |
| Async subsystem, core, cluster and U250 wrapper | Instantiate, route ready/valid, widen per-core fault code to `4` bits in the core-fault priority tier, expose latched `57`-bit IDX fault metadata, and extend snapshots and completion predicates. Preserve preload and aperture. |
| MMA engine, commit tracker, DXA, L1D, TMEM fabric and window | No new data ports or scoreboards. Verify native-only wait predicates, final acknowledgements, reservations and same-edge priority at integration. |

## 2. U250 implementation prediction

Use the [E14 platform and clock](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up), `xilinx_u250_gen3x16_xdma_4_1_202210_1` with 50 MHz requested (20 ns), test stalls and trace monitors disabled. Check the installed shell, platform identity and tools before building. [AMD UG1120](https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U250-Gen3x16-XDMA-4_1-Platform) associates DDR[0] with SLR0 and lists 420K LUTs, 840K registers, 668 BRAM tiles and 312 URAM there after the static partition. Place L2 and the single 512-bit AXI master near DDR[0]. Keep each K64 mux, issue latches and reducer near its core. If crossing SLRs, register the elastic read client, account for the extra holding entry and recompute the tag/latency envelope. Preserve the five-edge dot interface locally.

### Incremental storage and arithmetic

Map the three independent synchronous memories to simple dual-port mode. The mapping assumes 512 × 72 per RAMB36E2 and 512 × 36 per RAMB18E2 with ECC off, per [AMD UG573](https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/Simple-Dual-Port-Block-RAM). All estimates exclude routing replication.

| Per core | Payload | Predicted primitive mapping | Limiting dimension |
| --- | ---: | --- | --- |
| Operand SRAM | 6,784 B | 8 RAMB36 | `ceil(512/72)` for simultaneous reads and refills |
| Winner SRAM | 4,096 B | 1 RAMB36 | 512 × 64 |
| Rank SRAM | 2,048 B | 1 RAMB18 | 512 × 32 |
| Total | 12,928 B | 9.5 BRAM tiles equivalent | 19 equivalents for two cores, allow 20 sites if halves cannot pack |

Relative to the baseline's **primary** 112 BRAM equivalents (two cores' SMEM, TMEM and I-RAM only), this predicts 131 primary equivalents including the extension, +17.0%. Explicitly splitting the 512-bit operand store into `7 RAMB36E2 + 1 RAMB18E2` (`540` SDP bits) and pairing that `RAMB18E2` with Rank SRAM packs each core into `9.0` whole `RAMB36` sites (`18` sites across two cores, prediction) while keeping `9.5` equivalents as a conservative inference bound. L1D, L2, register files, buffering and interconnect are outside both figures. The 4,096 B ID ring and 128 B descriptor **consume existing SMEM capacity**. They add no BRAM. No extra URAM, AXI master, K16 or K64 dot unit is budgeted.

An explicit register implementation gives a first-order size estimate. Count `144P` bytes of Q latches, `64P` of low results, `128P + 8P` of high banks and weights, `64P` of odd and fused terms, 192 B of B and scale latches, 256 B each for MSA maxima and CSA sums, 128 B each for snapshot and output row, 64 B for the L2 reply payload and 20 B of histogram counters. This is `408P + 1,044` bytes, **14,880 bits at P=2** and **21,408 at P=4**. This counts named payloads only. Control, tags, FP pipelines, performance counters and replicated output registers add cost. LUTRAM or sharing one mutually exclusive `64 × 32`-bit array between MSA maxima and CSA sums (saving `2,048` FFs/core, `4,096` FFs on FPGA, prediction) can reduce FF usage without altering cycle timing.

Add `P` signed-score comparisons, a scalar rank comparator and histogram decoder, `P/2` FP32 multiply/FMA lanes and one FP32 adder per core. A planning estimate using two partial products per 24 × 24 significand (split one operand into 17 and 7 bits) is `P` DSP multipliers/core, four across FPGA, **if** exponent processing, alignment, fused addition, rounding and the separate adder use logic. IP choices, exact subnormal handling and pipeline retiming can change this. A six-edge RN fused pipeline at II 1 and timing closure of the wide L2 fanout and SMEM priority mux are open implementation checks. Report actual DSP, LUT, FF, BRAM and URAM deltas by hierarchy, per-SLR utilization, routed setup/hold slack and programmed clock. The named payload and multiplier counts cannot establish whole-design fit.

A 256-bit operand port would use four width slices but requires two writes for each arbitrary 64 B reply. It also needs split reads or extra prefetch time during chunk transitions. Do not halve the cost projection while retaining the current schedule. A one-slot Key store saves 1,088 logical bytes without reducing width slices. The [sensitivity](analysis.md#sensitivity) prices the lost refill overlap.

<a id="e14"></a>

## 3. E14 bring-up and oracle

Preserve the [baseline acceptance sequence](../../experiments/level3-rtl/e14-fpga/README.md#synthesizable-instrumentation-acceptance-and-measurement) first. Boot the same 32 KiB I-RAM image on both cores at `0x8000_0000`. Stage 1 runs eight warps then one fresh warp per core. Check hart and lane IDs, thread bases 0..56 by eight, shuffles, zero-mask behavior, SMEM priority, commit and byte barrier wakes without polling, and fresh descriptors, phase zero and empty TMEM validity. Repeat with IDX enabled and idle. Stage 2 runs two sequential one-warp case CTAs/core with `expected_ctas_per_core=2`. Check both shared and distinct inputs, identical local slot numbers, four releases and isolated results.

### Adapt the logical fixture once for both arms

Use [`make_inputs` and `reference`](../../integration/vortex/msa/fixture.hpp) behind [`fixture.cpp`](../../integration/openbpu4/msa/fixture.cpp). Repack in the [8-lane format](supported_instructions.md#planes). At `G = 0x1_0000_0000` lay out the 74,496 B shared pool as follows. For private cases, e.g. use `G + 0x40000 × mhartid` and swap the actual case-0 and case-1 Key payloads at fixed case offsets on core 1. Keep CTA order fixed and generate independent expected records so a cross-core alias changes the answer. Keep constants at `G+0x20000`.

| Offset from pool | Bytes | Layout |
| ---: | ---: | --- |
| 0 | 512 | Two 256 B Q index halves, replicated eight times within each half |
| 512 | 256 | Eight copies of 16 BF16 Q features |
| 768 | 49,152 | Two case planes, each `384 × 64` index bytes by 32 tokens then half |
| 49,920 | 12,288 | BF16 K, three blocks × four panels × 32 tokens × 32 B |
| 62,208 | 12,288 | BF16 V, three blocks × eight panels × 16 feature columns × 32 B |

For case `c` submit mode 2, `qval=pool` and `kval=pool+768+24576c`. Use a single logical Q with all 128 MXFP4 coordinates. Features 16..127 of BF16 Q/K/V are zero. Elide those K16 steps and keep `1/sqrt(128)`. Check the three signed maxima and two IDs before gathering.

| Case | Raw maxima for blocks 0, 1, 2 | Selected IDs |
| --- | --- | --- |
| 0 | 17, 48, −10.75 | 1, 2 |
| 1 | 48, 17, −10.75 | 0, 2 |

Issue four M8N32 QK and eight M8N16 PV commands per selected block. Replicate the BF16 Q and the computed 16-token probability row across physical rows. The output represents one logical head. Follow [the reduced oracle](../../integration/vortex/msa/README.md#attention-arithmetic-and-oracle) including unrounded FP32 exponential sums, BF16 unnormalized probabilities and BF16 normalized block partials. With `w_i = s_i × stable_exp(m_i−max(m_0,m_1))` return `BF16((w_0 y_0 + w_1 y_1)/(w_0 + w_1))`. Check all 16 words bitwise against the precision oracle and report the separate dense maximum absolute error against 0.125. A change of losing block, missed peak or missing scale must fail the appropriate directed check.

Write a 96 B record at `G + 0x800000 + 0x100000 × mhartid + 96c`. Use the [checker field layout](../../integration/openbpu4/msa/check.py). Bytes 0..39 hold ten u32 stage markers 0..9, byte 40 starts three FP32 scores, 52 starts two u32 IDs, 60 holds zero error and 64 starts sixteen BF16 words. Verify every byte strobe exactly once, including shared physical lines at the 96 B stride. Use the per-core stack at workspace +0x10000. Fence global stores before completion. Require the `0x8000_4000` completion loop, no fault, idle cores, drained engines, empty cache transaction queues and all B responses before host readback.

### Expected counts per case per core

| Event | Native E14 | With diagnostic IDX |
| --- | ---: | ---: |
| DXA commands | `1+24+8+16 = 49` | `1+8+16 = 25` |
| DXA bytes / 64 B bursts / 128 B writes | 41,728 / 652 / 326 | 16,640 / 260 / 130 |
| IDX reads / SMEM result writes / phase arrivals | 0 / 0 / 0 | `8+24×16 = 392` / 1 / 1 |
| Native MXFP4 / BF16 MMAs | 24 / 24 | 0 / 24 |
| Native slices / acknowledged 16 B D words | 320 / 2,560 | 128 / 1,024 |
| Native accepted beats, Sim / FPGA | 2,560 / 5,120 | 1,024 / 2,048 |
| IDX K64 accepted beats, either profile | 0 | `24 × 32 = 768` |

Native DXA moves `1 × 768 + 24 × 1024 + 8 × 1024 + 16 × 512` bytes. The Indexer replaces the 512 B MXFP4 Q prefix (leaving one 256 B BF16 Q copy at `pool+512`) and 24 Key panels. Both arms still read **652 input lines** before L2 hits/coalescing, with no DDR score spill. Each M8N32 writes eight slices and each M8N16 four. A slice uses `32/P` native beats and eight D words. The diagnostic scan has one useful lane, no D words and 24 groups of 16 Keys. Its useful work is 768 K64 dots. Peak issue floors for the serial diagnostic dependency are `768+1024 = 1792` Sim and `768+2048 = 2816` FPGA cycles before any fetch, reduction, stalls or control. Never compare these floors to historical replay time.

For the native image preserve two `FENCE.ASYNC.SMEM` after probability stores, one final `FENCE.GMEM`, batch commits, bound bytes 41,728 and zero polls. For IDX add one descriptor fence, bind 16,640 DXA bytes, and require one extra producer wait with zero polls. Exercise native DXA/MMA and MMA/window overlap in both arms. For example, commit and join the first QK panel at columns 0..31 with panel 1 already staged. Start the next DXA into the released buffer and an MMA on panel 1 into columns 32..63. Issue an aligned `LD16` of columns 0..15 while that independent MMA is active. Save the first panel’s values before the next window. Check overlap counters and the corresponding timeline. The single diagnostic job does not require cross-job IDX/K16 overlap. Test that separately with two jobs in one CTA.

## 4. Baseline issues affecting integration

The following are interface gaps or limits at the baseline boundary. The first two are encoding conflicts **if extended without changes**. They do not imply failures of native-only programs. This proposal leaves all baseline files untouched.

| Boundary and smallest witness | Observable risk | Decision for the extended target |
| --- | --- | --- |
| [Router type](../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#router-types). Route function 3, subfunction 0 through `instr[25]` alone. | The router sees function 1, subfunction 0, `BAR_INIT`. For example the descriptor address fails that instruction's slot check. | Full whitelist and 148-bit path at both ends. |
| [L2 waiter identity](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#mshr-coalescing). DXA tag 0 and IDX tag 0 miss on the same core and line. | One `is_dxa` bit cannot distinguish three consumers. A misdirected response can strand a tag or corrupt a line. | Widen both requester kinds. Provide separate reply registers. Preserve returned data through all enqueues. |
| [Dot mux and emptiness](../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#allegro-adaptation). One IDX beat at `l` with no native records, followed by a native wait or CTA close. | Native wait can finish while the response is still due at `l+5`. Using that wait for teardown loses work. A continuous native FP4 stream can also delay the first IDX grant indefinitely. | Native wait remains narrow. Extend close. Specify finite priority traffic. |
| [Barrier reservations](../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation). Take a snapshot with one remaining arrival, then admit a sibling commit while the snapshot is checked. | Reusing the initial count could admit two owners for one arrival. Also, a waiter alone makes a slot unclaimable without prohibiting its native producer. | Recheck on final router arbitration, expose a separate lock per slot and reject mutations through the ACK edge. |
| [SMEM clients](../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration). Grant a TC read and try to publish IDs to the same row, or block `DXA_WR` on `TC_RD`'s row while `IDX_WR` targets another row. | The SRAM forbids same-word `1R + 1W`, and gating `IDX_WR` on `dxa_smem_wr_valid` instead of `dxa_wr_grant` wastes a free write cycle. A last-grant completion would also lead the registered ACK by an edge. | Arbitrate work-conservingly by granted port, defer the entire lower-priority row on a same-row `1R + 1W` conflict, retry and publish on ACK. Software excludes live aliases. |
| [Historical replay](../../integration/openbpu4/msa/README.md) versus [E14](../../experiments/level3-rtl/e14-fpga/README.md). Feed its 3,072 B panel or `0x1002a200` result address to the current core. | Replicated M32/N64 operands give different columns and counts. The result address is outside both current data apertures. | Keep logical inputs and golden record contents. Repack panels and relocate the checker. |
| [L2 arbitration](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#mshr-coalescing). Stream unique cold lines with an unblocked AXI bus. | Every line needs a lookup and a fill. Pricing at 64 B/cycle understates the required shared cycles by at least twofold. | Treat 64 B as port peak. Charge both operations, fanout and latency separately. |

## 5. Verification sequence and falsification criteria

### Functional and interface checks

1. **[E10](../../experiments/level3-rtl/e10-verification/README.md) arithmetic.** Compare each K64 half against the native fixed-point implementation. With everything else zero, let `Q[0]=Q[32]=K[0]=1`, Q scales `[127,103,127,127]`, K scales all 127 and `K[32]=3`. The exact first half is `1+3 × 2^−24`. Native truncation yields `0x3f800001`, a rounded double helper yields `0x3f800002`. Pair it with an earlier block using `K[32]=2`. The native tie retains that earlier block. Check sign, negative maxima, ±0, cancellation, underflow and an invalid scale in a masked tail.
2. **CSA and E10 versioning.** Put dots 3 and 1 on heads 0 and 1 of ID 1, all others zero. Use weights `1+2^−23` and `−(3+2^−21)`. For a one-winner boundary the fused score is `−2^−23` and ID 0 wins. Separate products tie at zero and ID 1 wins. Embed this pair behind 511 strictly larger scores for hardware. Test `V` of 0, 1, 15, 16, 17, 255, 256, 257, 511, 512, 513 and 131,072 including a partial region queued during a merge. All-equal 513 keeps 1..512. Check ascending logical IDs, local and compressed physical slots, sink, BF16 output and LSE. Compare both arms bitwise under the same scalar and TC implementation, then report errors against an independent dense masked reference.
3. **MSA.** Test 1, 2, 3, 4, 7, 8, 16, 31 and 32 rows. Include `q=0,127,128`, exactly 15 and 16 historical blocks, a final block of one visible token and a rejected boundary-crossing job. All-equal scores at `b=16` retain 0..14 and append 16. Poison padding and future local values in negative tests. Compare block loads, maxima, winners and BF16 results before timing.
4. **[E11](../../experiments/level3-rtl/e11-subsystem-timing/README.md) cycle checks.** Randomize WBU, L2, SMEM and native priority independently. Assert held payload stability, one decision and completion per accepted job, no mutation after reject, no unallocated reply, no same-word 1R1W, one SRAM read/write maximum per port, in-order live rank writes, and reserved sinks at `l+5`. Exercise simultaneous native K16 and IDX returns and a stalled high beat during a native K64 burst. Cover final high, next chunk, final lane sum, tree and last rank with no stall and with bubbles.
5. **Ownership and progress.** Mutate a completion slot between probe and decision. Hold a successful status past publication. Try reinitialization, commit, bound copy and explicit arrival on final ACK. Verify old test versus new wait, earlier parked wake before WBU acceptance, two-slot wrap and `END_WARP` with an outstanding orphaned scan. Exercise directed L2 primary/secondary collision, same-edge R and waiter, out-of-order tags, full secondary, MSHR saturation and an eviction during fanout.
6. **Failure and restart.** Test a legal exact-end span, the first illegal aligned end (+64 B), a combined alignment and range failure (+1 B), 64-bit wrap and zero mask. Inject a prefetched Group 1 invalid K scale behind a Group 0 dot overflow (verifying Group 0 wins), nonfinite reduction data, AXI read and write errors, simultaneous core `ERR_IDX_DATA` and L2 AXI faults (verifying core-tier priority) and timeout while parked without a producer. Stall AW and W separately. Check no publication on abort, external drain through B, retained first fault and fresh-launch invalidation after rewriting a cached line at the same address. Run a second CTA without reset and a second launch without platform reset.

### Directed Indexer contract checks

These are acceptance cases for the [module specifications](rtl_specs/openbpu4_idx_top.md#module-index). Run them on both profiles.

| Case | Stimulus and expected observation |
| --- | --- |
| Setup length | Admit CSA with `q0=3`, `C=1` and `rows=1`. Expect 64 Q-value, four Q-scale and four weight lines before fetching the first Key group. Verify head 63 uses the last line of each plane. E14 reads only eight Q-value lines during setup. |
| Input faults | A clean E14 beat raises no fault. For MSA with valid Q and only Key 1's low scale illegal, expect `(lane,field) = (1,1)`. On a shared lane, Q scale precedes K scale, then weight. Ignore masked and stalled candidates. |
| Detection edge | Stall CSA beat 16 behind native K64. Bank ownership and weights stay unchanged. On a clean retry, transfer both exactly once. With an invalid live high scale, expect a fault on `would_fire`, no committed beat, bank claim or prefetch, and no later response for that beat. Include a simultaneous L2 error and independently check a due dot fault. |
| Relaunch | Finish a job with cookie 1, drain and launch again. Before the first new fault, observe zero metadata even if the descriptor payload was retained. Check the winning metadata on detection and after local reset. |
| Disabled ingress | Stall a native `BAR_INIT` reply with an empty request register. With IDX disabled, accept a second request but defer its dispatch. With IDX enabled, defer capture too. |
| MSA feedback and handoff | For `q0=128` and one row, return 0 then +1 for Keys 0 and 1. Update the same FF on the second capture. Expect no block pulse after groups 0 through 6, then one pulse one edge after group 7's final response. Check that the selector reads only the frozen bank. |
| Counter sources | A selected zero-mask IDX rejection increments once even if its response stalls. Check native-only and simultaneous K16/IDX fires, wake with and without a parked waiter, and a single winner credit for a one-Key CSA job across all 16 export rows. |
| Counter range | With `C=131072` and `q0=524287`, each CSA job contributes `2^24` useful lanes. Verify `2^32` at close after 256 jobs in a CTA, or preload the equivalent count before the last job in a unit test. Check that the next CTA starts at zero and run totals retain the full count. |
| L2 bus bytes | Preload both byte counters to `0xffff_ffc0` in a unit test. Transfer an R beat and a partial-strobe W beat together. After drain read `0x1_0000_0000` from each CSR pair. Check that stalled offers and AR, AW and B handshakes add no bytes. |
| Group spacing | With uninterrupted issue, prefetched Keys and sink capacity, check `648` / `1,160` edges between CSA starts. Sixteen Sim groups can close a full region every `10,368` edges. The analytical budget adds two edges per group. |

### Comparison arms

Use the controls in [E12](../../experiments/level3-rtl/e12-kernel-performance/README.md) and [E13](../../experiments/level3-rtl/e13-ppa/README.md) with the OpenBPU4 resource counts. The Vortex study replaces native K64 paths with a shared engine. This design retains them, so equal dot count does not imply equal area. Hold the clock and absolute DDR service constant when attributing a cycle difference to hardware.

| Arm | What changes | What it isolates |
| --- | --- | --- |
| Native independent vs grouped | Vary only rows sharing an index Key stream, keep selection and attention schedule fixed | Saved Key copies and useful M8 occupancy |
| Native matched vs fastest legal | Allow interleaving, alternative software selection, gather issue, cross-row KV reuse and charged CSR construction in the latter | Sensitivity to baseline quality. Use the fastest verified result for final speedup. |
| Materialized scores (P1 analogue) | In a separate model, charge score writes, reads, memory capacity and software selection | Opportunity from streaming Top-K. Revision 1 has no raw-score export opcode. |
| Serialized vs overlapped (P2 and P3 analogues) | Same hardware and input grouping, delay the next submission until the prior consumer finishes or enable the two-slot schedule | Cost and benefit of overlap with contention |
| Recorded IDs | Reuse identical logical lists, maps, physical copies and readiness constraints | Consumer-only diagnosis. Exclude from complete speedup claims. |

For the P1 model, storing one FP32 maximum per row and historical block costs `4 R b` bytes each way (130,944 B at 128 Ki and 32 rows). A CSA row needs `4 J` bytes each way (131,072 B at 128 Ki). Neither fits intact in 64 KiB SMEM. Tile or charge DDR round trips, including launch and synchronization. The matched native schedule instead retains MSA winners online and materializes one CSA head-score block at a time. Compare full-cluster area, throughput per area and energy per query independently. Label an area-matched result only after defining a tolerance and implementing both candidates within it.

### Timing, area and evidence

- In [E12](../../experiments/level3-rtl/e12-kernel-performance/README.md) compare the fastest validated native schedule, matched schedule, serialized Indexer and overlap. Preserve shapes, masks, head coverage, packing, mapping, output format, clock, cache/DDR model, capacity and core count within each pair. Sweep query sharing, interleaved native work, alternative selectors, materialization and selected-KV reuse with charged inversion. Replay frozen IDs only as an isolated consumer control. Measure the latency through the final store, including all preparation for the complete operator.
- Keep native counters and add 64-bit per-core accepted/rejected submissions, IDX request/return bytes, K64 fires and useful lanes, simultaneous K16/IDX fires, groups, completed regions, winner counts, result writes/ACKs and arrivals. Record blocked edges by reason (no tag, miss or reply wait, missing operand, native priority, reducer/selector, SMEM grant, no free Key slot). Capture every applicable reason in the live mask and increment only the highest-priority stall counter. The [hardware stall mask](rtl_specs/openbpu4_idx_top.md#storage-and-counters) reports internal Key-slot pressure. Software measures waiting for a free result destination because hardware cannot see readers. Snapshot per-core counts on successful CTA close and accumulate them through the launch. Keep shared 64-bit L2 counters for primary misses, hits and coalesced requests by source, installs, extra fanouts and AXI bus bytes across CTA changes.
- Timestamp descriptor admission, first and last Key return, first and last accepted dot, each selector close and merge, last grant, last ACK, wake, first panel, last output store and drain. Preserve E14's native first-MMA metric. Add a common first **index** dot to last output store interval and a preparation-to-drain interval for both arms. Report first-job fill, mixed completion intervals and last-job drain separately. Observe actual paired and isolated service, replacing every assumed constant before claiming a speedup.
- In [E13](../../experiments/level3-rtl/e13-ppa/README.md) report additional memories, reducer arithmetic and arbitration separately from reused resources. Compare equal-frequency cycles and achieved-frequency runtime. Run subsequent RTL verification and synthesis on ICT server 32 by default (fall back to the RTX 5080 server only if ICT server 32 cannot be reached, unless another server is explicitly specified). Follow [E14 filing](../../experiments/level3-rtl/e14-fpga/README.md#synthesizable-instrumentation-acceptance-and-measurement) and the [run record](../../experiments/run-record.md) for local evidence. No measured data belongs in this proposal.
