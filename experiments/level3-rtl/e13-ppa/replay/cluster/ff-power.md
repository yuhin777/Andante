# Price DFF internal energy at the capture edge

Use the [ACT-B recipe](actb.md) for commands. This model applies to
the positive-edge `DFFHQNx1_ASAP7_75t_R` on the common, ideal cluster clock.
It requires the settled gate engine's exact per-net integer counters
and its own compiled D-to-QN connections. SAIF alone cannot establish
the sampling contract. Do not apply this identity to arbitrary VCDs,
gated or asynchronous cells, or transitions that include glitches.

## Reconstruction

Index samples immediately before the rising edge. At sample `i`,
`QN[i] = 1 - D[i-1]`. A change of D entering the sample makes D and QN
equal. The first charged sample includes the transition from the last
uncharged sample. For a single FF over C samples, let K be incoming D
transitions, H the number of high D samples and J the number of high QN
samples. The four counts indexed by D then QN are

```text
N11 = (K + H + J - C) / 2       N00 = K - N11
N10 = H - N11                   N01 = J - N11
```

Each equality event has a known direction. In state 00, D just fell and
the capture makes QN rise. In 11, D rose and QN falls. States 01 and 10
hold zero and one. The count of QN transitions delivered in the window
can differ from K by one at a cut. Charge output internal energy on
launch and leave the original pin-load census on delivery. Per FF,
`TC_QN - K` equals the pending transition at entry minus that at exit.
The reducer checks integer feasibility, endpoint parity, and whether
the last step can complete a continuous binary history.

## Prices and phase assumptions

[ff_timing.py](ff_timing.py) rebuilds the graph and uses the same
projector with `--ff-only`. Restricting billed targets preserves each
D cone, fanout pin and SRAM or external load. [OpenSTA](ff_timing.tcl)
reports D rise and fall slews in ps and total QN load in fF. The clock
uses the ideal 20 ps slew on both edges. Reuse these quantities only
for the identical netlist, graph, libraries and electrical setup.

[ff_power.py](ff_power.py) verifies the SEQ library digest and adds
the VDD and VSS entries of each internal group. Clock and QN tables
use the exact 20 ps row. Interpolate D on slew and QN on load. Extend the
outer segment for out-of-grid queries as in the control and report the
affected event counts. Values retain their signs, including negative
data-pin entries. Use fJ per event and multiply by 1e-9 to get µJ.

Associate each rising sample with its **preceding** falling edge.
The settled model places the incoming D change after the previous rise
and before that fall. This is a zero-delay convention. Only the rising
sample is observed. With C↑ and C↓ the conditional clock tables, D↑ and
D↓ conditioned on the clock level, and Q↑ and Q↓ the CLK-to-QN tables,
the primary FF internal energy in fJ is

```text
sum_s Ns * (C↑[s] + C↓[s])
+ N00 * (D↓[high] + Q↑) + N11 * (D↑[high] + Q↓)
```

For an incoming D change **after** the fall, that fall sees the previous
D, the complement of QN. Charge `J*C↓[01] + (C-J)*C↓[10]` for all falls
and use D arcs conditioned on low. The rise and QN terms stay fixed.
Taking the smaller and larger *combined* fall-plus-D cost independently
for each direction on every FF gives a single-change interval. Use opposite
ends for the two designs to bound a ratio. These limits exclude multiple
transitions in one tick, glitches, delay-dependent waveforms and changed
activity on other logic. A physical arrival-time claim needs additional
timing evidence.

## Matched control and receipts

For the control, reproduce the pinned OpenSTA result using each FF's
individual product duties, both clock edges, average direction costs
and delivered QN transitions. For instance the control counts
`H*J/C` occurrences of state 11. Multiplying module averages would lose
spatial information as well. Reconcile the raw internal total with all
scope charges before replacing it. Check this control against **each
original FF scope**. Verify D pin switching against the actual capacitance
and D transitions at pricing and again per scope at comparison. A cluster
sum alone cannot detect a transfer between owners. The corrected bill
replaces the entire FF internal term exactly once. The original FF
leakage, other cells, clock pins, receiver switching and SRAM accounting
remain unchanged. Internal QN energy excludes receiver switching.

Keep the following outputs with the original raw prices and measurements.

- `timing.json` binds the technology, projection partitions, netlist,
  graph and extracted files. `flops.tsv.gz` maps QN, D and scope IDs.
  `timing.tsv.gz` holds QN ID, D rise and fall slew, and QN load.
- `ff.json` preserves counts, arc sums, phase sensitivity, the original
  price and the independent control for each scope. Its `saif_sha256`
  identifies the **raw energy.json** containing the SAIF part receipts.
  With `--detail`, `edges.tsv.gz` retains per-FF counts and energy.
- The new `energy.json` binds the FF audit by digest. The comparator
  requires the same model across designs and the same timing extraction
  within an arm. The historical archive test selects raw controls explicitly.

Use `python3 -B -m unittest check_ff` for exhaustive small-history tests.
Set `SEQ_LIB` to the pinned library path for the pricing and evidence test.
Check that the held-state mix as well as update counts explain signed
differences. A change in the stored state can lower a cell's energy even
with no transition inside the observed interval. Keep signed differences
at every level of aggregation.
