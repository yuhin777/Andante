# How to evaluate SRAM in-memory Top-K

The [proposal](sram-cim.md) isolates the value of doing equality inside a small SRAM-based BCAM. First check that every implementation produces the same ordered IDs. Then determine whether saved data movement and comparison logic pay for the match lines, extra writes and control at the required service rate. Run the [E7 checks](../../experiments/level2-sm120/e07-design-space/README.md#sram-in-memory-top-k) before comparing designs.

## Controls and attribution

Keep the [original scorer, input ring and arbitration](datapath.md) fixed through all selector comparisons. All variants attempt the same fixed schedule. A skipped line saves activity and still occupies its slot.

| Selector | Working storage and comparison | Current evidence boundary |
| --- | --- | --- |
| Flat | Eight passes over full 128 B rank lines as in [PR #56](datapath.md#exact-top-k-with-flat-sram) | Access and schedule formulas |
| Planes | Read the current and preceding digits, maintain packed prefix masks as in the [earlier plane selector](https://github.com/yuhin777/Andante/blob/d303cc6bc33ed6e700ddd4fef814b956f210f2bd/doc/andante-sm120/qcim.md) | Access formula |
| Gated planes | Add a 16-bit nonempty-bin bitmap for each of 88 lines, or 176 B. Read the next pair of digits only if the preceding chosen bin is present | Access formula with full mask traffic |
| Ordinary SRAM | Four 24 × 160-bit banks. Select the returned row and compare 32 five-bit records externally | Threshold RTL and functional banks |
| SRAM-CIM | Four banks return 32 lane matches directly | Threshold RTL and functional banks |

The last two builds share the line flags, pass controller, validity rules, single-port schedule, histogram and stimulus. Only those two isolate the placement of equality. In the gated control, clear or invalidate the presence record of a skipped line so stale digits cannot resurrect it. Charge its lookup, update and gating. Also evaluate suppressing unused packed mask groups. Keep 24-bit internal IDs in every matched control and show the original 32-bit flat design separately. The earlier Q-stationary scorer is a separate system comparison with different input buffering.

## Accounting per completed merge

Let N be the number of source lines and P = ceil(N/4). Let Lp count lines with at least one valid candidate matching the first p selected digits. L0 = N. Each pass reads one current digit per surviving line. A write on pass p seeds one search on pass p+1, even if that search returns no hits.

```text
D = L0 + ... + L7                         current digit reads
C = L0 + ... + L6                         searches and also writes
F = energy of one 128 B flat read
M = energy of a packed mask read plus write
U = energy of a 160-bit ordinary read plus write
B = energy of a 32-lane search plus 160-bit write

Flat              8 N F
Planes            15 N + 6 P M
Gated planes      2 D − N + 6 P M
Ordinary SRAM     D + C U
SRAM-CIM          D + C B
```

All energies use one 16 B rank-plane read as the unit. The planes control reads one digit on pass zero and two on each later pass. Six mask generations each require P packed writes and P reads. Gated planes read N digits first and two digits per surviving line thereafter. Accumulate P per merge before summing across a row. Count aborts separately since the number of searches and writes can diverge.

For a control with array cost T, the break-even pair cost is `B = (T − D + Δ)/C`. Δ is the control's remaining energy less the proposed design's remaining energy. Include the histogram, bitmap, external comparators, row steering, static response registers, clocks, interconnect and leakage. The [script](../../experiments/level2-sm120/e07-design-space/sram-cim/check.py) sets Δ to zero to expose the memory budget. Its default costs assume equal energy per byte for the conventional arrays. Under those assumptions a full all-tied run has D=8N and C=7N and permits 10/7 units per pair against planes. Neither a byte count nor this limit predicts joules.

Compaction reads 128N rank bytes, writes 4k rank bytes and reads and writes 3k ID bytes each, for 128N+10k bytes. The 32-bit ID baseline costs 128N+12k. Price accesses at the actual bank width, including ingress, export expansion and any different read energy when all planes are on. Account for all arrays, physical rounding, ports and local registers. Against ordinary SRAM, a net area saving requires the total extra area of the four BCAMs plus the difference in routing and buffering to stay below the saving in surrounding placed logic.

## Implementation sequence and decision criteria

1. **Complete the RTL boundary.** Add the admission and run controller, rank and ID SRAMs, stable packer, padding and publisher. Drive real port stalls. Check every rank, ID, mask and padding word against a full numerical sort. Assert read-before-overwrite, no double retirement, exact first legal reuse and one terminal release per generation. Exercise masked and eligible numeric faults, late sectors, reset, cancellation during each stage and stalled completion. Verify both k values and H values with staggered rows, unaligned tails and simultaneous read returns.
2. **Characterize one bank first.** Lay out a five-bit record and a full 24-row × 32-lane bank alongside the ordinary control. Use one PDK and consistent PVT and extraction corners. Include row-select precharge, search drivers, write bitlines, isolation and static outputs. Run DRC, LVS, extracted SPICE, supply and mismatch sweeps. Check full match, a single far-end mismatch, all lanes missing, adjacent searches and writes, stalled outputs, retention and half-selected rows. Sweep input slew, load and hit patterns. Integrate supply current through precharge, evaluation and recovery. Deliver Liberty timing, LEF, functional models and event energies for search, write, idle and leakage.
3. **Close timing at equal service.** Use the same process, constraints, utilization targets, clock uncertainty and placement seeds. Synthesize and route all controls with characterized macros. Inspect the bank output selector and empty-line reduction, digit classification, consecutive histogram updates, bin walk, packer and input fanout. Report post-route area with wires and macros, setup and hold WNS/TNS, achieved frequency and initiation interval. Recompute service if a read, write or turnaround needs extra time. A macro-free cell-area screen cannot establish these quantities.
4. **Measure complete work.** Collect activity over the same active and stalled windows. Charge each macro once via Liberty internal power or calibrated event energies plus leakage. Hold external bandwidth and latency in physical units when clocks differ. Run all [five profiles](../workloads.md#cached-prefill) for the full 1,024-row suffix at 128, 256 and 512 Ki final contexts at a common saturated request count. Include recurring conversion, submission, interference, visibility, mapping, gathers and all required heads and LSE. Report energy per merge, selector energy per row, completed layer rows/s, rows/J and rows/s/mm². Separate one-time preparation.

Advance beyond a bank prototype only if exact outputs, service and timing hold and the strongest ordinary control is worse at the agreed area and throughput budget. Report the break-even boundary if a full-system advantage remains unproven.
