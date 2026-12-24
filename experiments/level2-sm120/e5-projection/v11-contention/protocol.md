# V11 contention closure registration

Keep a1ab2bd0 and its validation outputs immutable. The new acceptance
budget is a mean absolute percentage error of 10 to 15 percent on
latency. Report wall, both arms and tails separately for each placement.
The budget is not a worst-case guarantee. Keep all command offsets and
failures. No objective rewards a higher architecture speedup.

## Independent GPU panel

Seven shapes at a new offset (400000), fan 2/8/128, 8 or 64 scanner CTAs
of a fixed 128 warps. Compare normal shared SMs with explicit 8+76 and
64+20 partitions. Use separate I and A solos in every partition. Also
compare a matching compute-only scanner. Check the actual partition
masks separately with CUDA probes, active intervals and timed starts.
Disjoint execution excludes shared SM slots. It does not exclude clock,
power, work queue, NoC or cache effects. Do not call this pure DRAM delay.

Use only single-arm release pilots, I/A/compute solo times, the reduced
SM A solo for the corresponding geometry, frozen port rates, prior
auxiliary estimates, the 400000 maps and earlier 300000 solo A kernel
edges. The latter identify a hypothesis for late CTA admission. No
concurrent measurements condition any forecast. Original simultaneous
and shoulder starts are separate from prior training evidence.

* Independent clocks give the no-interference baseline.
* M5 keeps the original aggregate hard grants and shared cache. Admission
  waits until the end of an in-progress A kernel for an I release in
  shared mode only. Add this wait inside the I event interval.
* The SM alternative also caps A progress by min(1, A full duration /
  reduced-partition A solo) while I is active. Recompute both demands for
  actual overlap and propagate new clocks through the cache replay.
  This assumes one occupied SM per requested CTA during the mixed phase.
  It is an explicit proxy hypothesis, not part of the dedicated model.
* The dual alternative additionally models pre-saturation pressure.
  On each link, multiply the two clients' offered fractions at their
  individually feasible rates. Independent busy slots imply this product
  as the collision probability. Test half a service quantum per collision
  (symmetric tie) at the more exposed link. The slower of this constraint
  and the hard grant wins. No delay when the other client has no traffic.
  Also test the two links individually and one whole service quantum.
  These are sensitivity assumptions with no fit to concurrent times.
* Report the paired effects of shared SMs and disjoint placement for
  both real and no-K scans. Compare slowdown ratios relative to the same
  solo. Use the wall of a fixed simultaneous release relative to perfect
  overlap and a signed K-on versus K-off contrast. Interactions and
  differences in scanner durations prevent exact additive attribution.
  Do not promote the more complex model on wall MAPE alone. Require
  improvement over scheduler-only on disjoint wall and each arm, also
  report shape-paired bootstrap differences and small-sample uncertainty.

## Architectural robustness

Replay all 84 prepared B8 offsets with independent data for 170 SMs and
170 dedicated Indexers. No CUDA CTA reservation or dispatch penalty is
transferred. Compare unmodified V11, the two-link alternative, either
link, doubled pressure, and losses of 10%, 15% and 30% of both progress
rates only during mixed service. Include either arm alone at 15%.
The traffic stress branch keeps K fills at least 5%, with 5% extra
external demand for both readers during overlap. Test this jointly with
a 15% progress loss separately. Preserve all feedback, queue, export and
drain edges and dispatch. Reconcile every original duration before using
a trial. Also test a systematic whole-interval underestimate relative to
truth, treating 10% and 15% as scenarios, not statistical intervals.
Pair by offset, use the median per shape and geometric mean over shapes.
Report against serial Native, comparable fastest available Native, and
Andante Serial. Separate the architecture question from V10 vs V11
model preference.
