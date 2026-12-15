# Exact D32 digital controls

These experiments isolate the arithmetic immediately after one [Folded Q read](../../../../../../rtl/openbpu4/folded/openbpu4_fold_score.sv). They do not modify production or specify a custom memory technology. Use the persistent-key experiment to compare architectures. Its captured modes include the original parent key register. The smaller initial experiment begins at the per-issue key input. Avoid comparing areas across those two boundaries.

## Arithmetic and timing contract

A live read accepts 32 pairs of E2M1 nibbles, low nibble first. Let a nibble be `{s,e[1:0],f}`. Its signed magnitude in half units is `{e != 0,f} << max(e-1,0)`, negated if s. All 16 codes are finite, including both signed zeros. Products in quarter units range from −144 to +144. Each signed quad fits 11 bits and each signed D16 sum fits 13. Products, quads and the two separate partials register on edges 1, 2 and 3 following a synchronous read on edge 0. The initiation interval is one. The output active bit is true if any product is nonzero, even if both signed sums cancel. Never merge the halves before independent downstream magnitude alignment.

The scorer retains masking, owner tags, both scale bytes, the 10-bit signed exponent sum minus 254 and the fault logic. A live 0xFF scale faults independently of zero data. Weight exceptions, low and high K64 steps, truncation, FMA order and rank stay in the original parent. No per-nibble NaN code or new rounding mode exists here.

| Name | Arithmetic |
|---|---|
| c12 | Extract the production product from the pinned source and keep its signed reduction |
| factored | Multiply two 2-bit significands, apply the sign in five bits, widen and shift by the two exponent offsets |
| three | Select zero or a 1×, 2× or 3× K significand from the Q significand |
| defer | Form a 9-bit ones-complement term and add its sign correction at quad reduction. Detect negative zero before computing active |
| mask | Drive a per-lane read enable from read and nonzero K magnitude. Force disabled products to zero even if the bank retains stale data |
| pp | Replace only significand partial-product generation by an external interface. Retain sign, exponent and digital arithmetic |
| 3k | Store three extra bits per lane for the reusable 3× K significand. Reuse K bit zero as its LSB |

At final issue edge E the production controller returns to step 0. At E+1 the old key is still available to the product register. The earliest next update to the low half is step 1 on E+2, followed by the high half. The held variants use this lifetime. Keep the key through E+1, including any subsequent controller modifications. Changing any of those edges requires reevaluation. Cancellation discards ownership. No extra K replay, queue or delay is introduced.

## Raw partial-product interface

For a two-bit significand define H = OR of both exponent bits and L = fraction bit. Before the synchronous read each lane commands two active-high steering wires `read & {KH,KL}`. The proposed array must return seven digital bits per lane in this order from high to low.

```
Qsign  Qe1  Qe0  QH·KH  QH·KL  QL·KH  QL·KL
```

A whole suppressed K lane may retain stale values. Within a live nonzero K lane, a disabled steering rail must yield exact zero on its two PP outputs. The receiver owns any polarity restoration. QH must equal one when either or both exponent bits are high. A duplicated hidden bit costs extra storage, write decoding and bitlines. In the binary backend the two cross products produce carry c by AND. The unsigned significand product is `{c, HH xor c, HL xor LH, LL}`. Carry implies HH because the inputs are valid AND products. The digital cut requires this relationship. Any proposed in-array circuit must independently prove it.

The ordinary read returns 128 wires. The PP cut returns 224, including 96 sign and exponent bits. Neither the masked assist nor the PP memory is synthesized here. Charge the array, writing and read controls, precharge, receivers, restoration, sideband delivery, isolation, clocking and wiring once. The digital reports include steering logic and a common load proxy. Remove proxy overlap if an integrated model prices these wires. The matched controls count the parent 128-bit K word once. Address generation, the key memory, half-word select, scale metadata, ownership and post-partial units remain common. A complete replacement requires rerunning the enclosing hierarchy.

## Reproduction

Define W as the checkout root, E13 as the absolute main E13 results path, R as a fresh local experiment directory and TRACES as the sibling workload results. Run from this directory. The local steps need Python 3.11+, Verilator and Icarus. The frozen C12 helper bundle and previously retained TT library views are required by staging and offline audit.

~~~sh
python3 -B verify.py "$W" "$TRACES/tokens.hex" "$R/verification"
python3 -B held.py verify "$W" "$R/held-verification"
python3 -B line_counts.py "$TRACES" "$R/line-counts.json"
python3 -B screen.py stage "$E13" "$R/ordinary"
python3 -B held.py stage "$E13" "$R/held"
~~~

The first bench replays workload tokens and test vectors through all cuts against a table oracle and an extracted synchronous C12 slice. It checks early lane controls, invalid scales, signed zeros, arbitrary finite inputs and active cancellation. The second bench uses the real step counter, key line selector, synchronous response and production query slice with both head counts and partial groups. It checks every live output and the last issue of every key. The benches test these arithmetic boundaries only.

Run each stage in a separate reserved RTX 5080 ORFS job, with `reports` as retained output. The initial command is `python3 -B screen.py run`. The held command is `python3 -B held_run.py run`. After fetching each verified result bundle alongside the original stage under its name with the suffix `.reports`, check locally.

~~~sh
python3 -B audit.py "$E13" "$R/ordinary" "$R/ordinary-audit.json"
python3 -B audit.py "$E13" "$R/held" "$R/held-audit.json" --held
~~~

Both screens reuse the sealed C12 mapping, DFF library, fast ABC pass and reversible local fanout-eight tree. Timing is RVT TT 0.70 V, 25 °C with ideal wires, 3333 ps core period, 20 ps clock and input transitions, 50 ps setup uncertainty, 100 ps external max delays and 3.898 fF output load. The response max arrival is the pinned ordinary Q model. The response min arrival uses zero for conservative interface screening. The PP cut uses the same max arrival solely as a reference. The setup deadline is that reference plus the measured worst response slack. Subtracting the period difference gives a sensitivity at shorter clocks, assuming identical paths, slews and constraints. Audit the actual driver and receiver waveforms before assigning a cycle time. Evaluate closed-loop control arrival and memory timing jointly. Electrical checks do not guarantee interpolation coverage in every lookup table.

The line counter uses each workload's all-code pair histogram and reconciles slice activity, skipped lanes and signed zeros. Conditional enable counts assume independent gating. Asserted outputs and double exponent pulldown opportunities are logical counts. They carry no assumed energy or analog sensing cost.
