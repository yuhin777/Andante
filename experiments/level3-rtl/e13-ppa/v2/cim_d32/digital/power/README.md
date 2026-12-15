# Optional held-key D32 gate activity screen

Compare the mapped held_mask and held_pp arithmetic from the preceding timing experiment. Both use 532 clocked bits and the same arithmetic pipeline. These are settled-state estimates for dedicated active issue windows. Macro energy, glitches, clock distribution, routing, bank restores, workload weighting and whole-chip inference are outside this screen.

## Reproduction

Use a fresh stage under the main E13 result directory. E13_RESULTS is the absolute path to that directory, ending in `e13-ppa/results`. Keep the preceding D32 matched job, the workload token file and the frozen TT Liberty views in their original archive locations. Use Python 3.11 or later.

~~~sh
D="$E13_RESULTS/20261215-v2-cim-d32/digital"
S="$D/power/ob4-cim-d32-pwr-1215a"
python3 -B power.py stage "$E13_RESULTS" "$S"
~~~

The local step evaluates the saved gate functions and checks both signed D16 outputs, active and the steering bits against live inputs. It creates the SAIF, constraints, source histories and lock file. Run `python3 -B power.py run` from the staged directory in a reserved RTX 5080 job using the same pinned ORFS image as the preceding held experiment. Retain reports and fetch the verified result as `$S.reports`. Run the offline audit from this source directory.

~~~sh
python3 -B reconcile.py "$E13_RESULTS" "$S" "$D/power/reconciled-drivers.json"
~~~

The audit regenerates the source histories, checks every SAIF pin, all mapped cells, register ownership, the period, the graph and the technology. It reproduces each mapped driver's switching charge from the larger of the summed rising and summed falling pin loads, the external output loads and that driver's transition count. Cell internal and leakage power come from OpenSTA and remain model dependent.

## Activity window

Use the first physical key only from each request and core of the archived CSA and dots3 fixtures. Exclude final keys and the exhaustive test tail. Each workload has 16 independent D32 streams, four slices times two requests times two cores. For each window, prepare K once, retain it and replay 128 real operand responses in order. Verify every live result after three clocks and include edges 3 through 127 in activity. The outputs then correspond to responses 0 through 124. The final three flush edges verify the outstanding results and are excluded from energy. Stable K allows holding the key and all read commands constant throughout each measured window. A zero K magnitude forces the entire response lane to zero for both arms. For every nonzero K the PP arm keeps Q sign and both exponent bits and returns all four steered partial products.

A bit-parallel simulation updates all 16 streams independently. The aggregate SAIF sums the 125 samples and 124 within-stream transitions in each stream. There are no invented boundary transitions. The duration uses 2,000 cycles at 3,333 ps. This averages power over the sampled windows, without preserving inter-pin correlation or estimating a K turnover event. The 128-bit key input needs no switching charge in the sample. The emitted SAIF includes every non-clock primary input and every mapped output pin including the inverted DFF output. Clocks come from the ideal timing model.

## Ownership

- `gate_pj` contains the reported cell internal, switching and leakage subtotal per D32 cycle, including the 3.898 fF proxy on every output pin. `owners_pj` partitions that same subtotal by the key, product, quad plus active and output flops, the exclusive steering cone, steering logic shared with a register cone and other logic.
- `charged_gate_pj` adds the ideal input clock load once. The cell report includes clock-related internal power but has no driver for the external clock net. Use this total if the circuit model drives the actual response receivers.
- `charged_directional_pj` also includes a top-level response estimate from the larger summed edge load. `charged_with_response_pj` uses the sum of each receiving pin's scalar capacitance instead. Both assume full swing and one half CV² per edge. These are alternative ledgers. Never add the response twice.
- `output_included_pj` gives the charged output switching subset. Steady steering has zero transitions here, even though its output load and cell leakage are present. Explicitly price activation, discharge, K changes and actual wires in a complete read-path comparison.

This evidence screens arithmetic only. A differential smaller than the omitted electrical and activity effects is not evidence of a system-level advantage.
