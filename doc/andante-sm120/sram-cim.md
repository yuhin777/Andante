# Exact Top-512 and Top-2048 with SRAM in-memory matching

The [streaming scorer](datapath.md#reduction-and-pacing) emits ranks in increasing logical ID order. The selector retains k winners per row for k = 512 or 2,048 and merges them with bounded runs. It determines the exact cutoff in eight radix-16 passes, using one SRAM-based binary content-addressable memory (BCAM) for prefix membership. An all-tied input has the same merge calendar as a random input.

## Storage and ownership

| Array | Physical interface target | Logical capacity |
| --- | --- | ---: |
| Ranks | Eight individually enabled 872 × 128-bit planes | 109 KiB |
| Winner IDs | Three slices of 512 rows, 256 + 256 + 96 bits per row | 38 KiB |
| Working prefix | One single-port 104 × 160-bit SRAM-BCAM | 2,080 B |

A rank line holds 32 candidates. Plane p stores bits `31−4p : 28−4p` with lane i at `4i +: 4`. Reserve 64 lines per winner row at `64r`, then nine 40-line runs at `512+40s`. Use only the first k/32 lines of each winner row. The fixed stride keeps budget selection out of the address path. Row r starts with run s=r and run 8 is the spare. Winner IDs use the same low nine address bits as their rank lines. Two byte slices and one three-bit slice store each valid 19-bit ID. Run IDs are implicit. Add the lane offset to the run base at full width and mask the tail before narrowing. The largest valid ID is 524,287.

Capture every 16-score slot in one ingress register. On the edge after position 15, write the appropriate half of each enabled plane if the slot has any valid positions. Never overwrite the sibling half. Seed the first min(k,V) winners directly, writing the corresponding ID half on the same edge into the separate ID slices. Empty and short rows bypass merging. Preserve valid counts through [padding and publication](programming-model.md#output-and-completion).

The first run after the seed has capacity `1,280−160r`. All later runs hold 1,280 candidates. At the last write of a full run with more eligible candidates, **seal the run and swap in the spare**. The merge can begin on the following edge. A final run, even when exactly full, keeps its slot until the post-ingress drain. Finish any regular merge first, then process nonempty finals in row order. Never wait for an output store to release the spare.

For b new candidates, visit k/32 old winner lines and then ceil(b/32) sealed lines. This is ascending ID order even after earlier compaction. Each previously discarded candidate already has k better candidates in the observed prefix. The relative line count N ranges from 17 to 56 for Top-512 and from 65 to 104 for Top-2048. Use seven bits for the matching row index, eight for the doubled span and pass position, ten for the rank address and eleven for b.

## In-array operation

Each addressed row holds 32 records of `{live, digit[3:0]}`. The selected row compares each record to `{1, chosen_digit}` in place. A short precharged match line per lane discharges on any mismatch. The live-bit test needs only the invalid branch. Isolate unselected rows and capture the 32 results statically before recovery. The array exposes no record readout on this path. The [functional bank](../../experiments/level2-sm120/e07-design-space/sram-cim/match_bank.sv) specifies the observable behavior. A synthesized register array with external equality gates cannot establish the physical benefit of this circuit.

1. Latch k and b at launch and start with need = k. Pass zero ignores prior contents and seeds every addressed line from its validity mask and top nibble.
2. On passes 1–7 search active lines for the previous chosen digit. A match enables that candidate in the next histogram. Read the next plane only for nonempty matches. On passes 0–6 write the surviving mask and current digits back to the same row.
3. Keep a 104-bit nonempty vector. A miss clears its line even when no replacement is written. Suppress subsequent searches and reads for this line. Otherwise a later equal digit could resurrect stale data. Retain the time slots for all suppressed operations.
4. Count each digit in a 12-bit bin, including the all-tied count of 3,328. Shift bins from 15 down to 0, injecting zero at the low end. Subtract each smaller count from need. At the first covering bin, append its digit, freeze need and save the excess count. Complete all 16 shifts to clear every bin. Repeat with the next nibble.

By induction the participating lanes match the entire chosen prefix. The last excess is the number of earliest threshold ties to discard. Keep all strictly greater ranks and the remaining ties. For example, at k=512 with 513 equal scores, skip ID 0 and return 1 through 512. Stable compaction gives larger IDs cutoff priority and leaves the result in ascending ID order.

## Threshold pipeline

The [controller](../../experiments/level2-sm120/e07-design-space/sram-cim/radix_match.sv) accepts `start && !busy && step` outside synchronous reset. The first issue is on the next active edge. The following offsets are relative to each pass. Use e = 2j for line j.

| Active edge | Action |
| --- | --- |
| e | Search the previous digit or inject pass-zero validity |
| e+1 | Register hits and update the line flag |
| e+2 | Request one current digit plane if nonempty |
| e+3 | Capture 128 bits of digits, the lane mask and the bank address |
| e+4, e+5 | Classify the low and high halves through the same 16 lanes |
| e+5 | Write back the old captured line before the next capture takes effect |
| e+5 through e+8 | Reduce groups of four and sixteen, then add the two increments on consecutive edges |

The single bank searches on even active edges and writes on odd ones. It must sustain back-to-back changes of direction. The final update lands at `2N+6`. Predecode the walk at `2N+9`, then walk at `2N+10 .. 2N+25`. A registered walk enable and a fixed top-bin connection keep the variable bin selector out of the subtract path. Each pass costs `2N+26` active edges.

A priority ingress write clears step. Stop all issues, bank writes, half selections, counters and compaction advances. A pending SRAM return still arrives on the next **physical** edge. Capture it once and consume it once on resume. A bank retains its registered matches until the next search. Hold done and its payload until `done && step`. A simultaneous new launch samples the old completion first. Local reset invalidates pipeline ownership. Pass zero reseeds the next merge. The outer [abort protocol](programming-model.md#faults-and-abort) still owns external transactions.

## Stable compaction

Use separate single-port rank and ID arrays together. For source line j, count from active edge 5j.

| Phase | Source | Storage |
| --- | --- | --- |
| 0 | Issue beat 3 of the previous line, if any | Read all rank planes and the old ID slices together, or generate run IDs |
| 1 | Latch the returning pair of lines | Save any return across a freeze |
| 2, 3 | Issue beats 0 and 1 | No array access |
| 4 | Issue beat 2 | Drain a full packed line into ranks and IDs together, if available |

Each beat processes eight positions. Carry the remaining tie skip and packed length forward in beat order. Append survivors eight active edges after issue, in phases 0 through 3. Bank a 64-pair register ring by packed position modulo eight. At most 31 residual pairs plus 32 incoming pairs are present before phase 4. A full 32-pair write moves 1,632 bits locally. Stability ensures destination index ≤ source index. Both old fields are captured before any possible overwrite. Verify the beat feedback, rotation and write enables in physical implementation.

After the last read period, still issue its beat 3 at 5N. The last possible append lands at `5N+8` and the last write at `5N+9`. Allow `5N+20` edges including drain, then budget eight edges per merge for dispatch and retirement. Retain exactly k pairs. Export only IDs, zero-extending valid lanes and synthesizing signed −1 for padding.

## Selector service bound

A regular close after c post-seed candidates occupies slot `(c/16−1)×8+r`. Successive closes in descending row order are separated by 79 slots, or 87 across wrap. Prefix truncation removes closes. DMA bubbles stretch the gaps. The first close is 80 slots after the last possible seed slot.

```text
A(N) = 8(2N+26) + 5N + 20 + 8 = 21N + 236
finish = A + floor((A−1)/(H−1))
first reuse = close + finish + 1
```

After close e, ingress can preempt once every H clocks. A retiring write on e+finish makes the spare reusable on the following edge.

| H | k | Maximum active edges | Finish | First legal reuse | Earliest next regular close | Margin |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 512 | 1,412 | e+1,457 | e+1,458 | e+2,528 | 1,070 |
| 64 | 512 | 1,412 | e+1,434 | e+1,435 | e+5,056 | 3,621 |
| 32 | 2,048 | 2,420 | e+2,498 | e+2,499 | e+2,528 | 29 |
| 64 | 2,048 | 2,420 | e+2,458 | e+2,459 | e+5,056 | 2,597 |

After the last ingress write allow at most nine merges, or at most 12,708 clocks for k=512 and 21,780 for k=2,048 before export. Reserve future ingress and spare availability before admitting a frame. If service slows beyond this bound, insert whole idle frames before a conflicting close. Never overwrite a sealed run or pause an already committed score slot. [E7 checks](../../experiments/level2-sm120/e07-design-space/README.md#sram-in-memory-top-k) separate threshold RTL from the compaction calendar and full-layer model.
