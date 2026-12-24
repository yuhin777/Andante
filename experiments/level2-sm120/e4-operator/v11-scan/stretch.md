# Post hoc cadence check

The registered scan's recorded half gates lagged the requested issue
schedule. Preserve every original observation. This separate diagnostic
repeats the same twenty cases with four times the cycles between half
groups and four times the second cohort's programmed delay. Keep both
requested values of P and all five lag fractions. Output `lag_cycles`
reflects the stretched delay. One prior value of `8*P` becomes `32*P`
for both the gate spacing and the lateness test. A GPU still groups the
sixteen value sectors together and fetches scale with two lanes. It
cannot force four cycles between each pair of successive sectors. No
inference about the original hardware frequency follows from this test.

The [derivation script](stretch.py) verifies the original source hashes
before generating a fresh directory. It changes the programmed delay,
half-group schedule and the corresponding verification thresholds.
The compiler invocation, seeds, trajectory, device setup, counters,
repetition counts and reporting are unchanged. The [primary acquisition
protocol](protocol.md) still defines these details.

```bash
python3 -B stretch.py paced
(cd paced && bash run.sh)
python3 -B paced/reduce.py paced/output "$new_summary"
python3 -B gating.py "$original_summary" "$new_summary" "$report/gates.csv"
```

[gating.py](gating.py) reports both series in both tests. For each
42-CTA cohort it divides the observed SM-cycle span from first to last
gate by the intended number of inter-gate intervals. A rate percentage
is the target cycles per half divided by the observed cycles per half
times 100. This is the envelope across all CTAs using local clocks with
nominally aligned origins. Cross-cohort overlap instead uses device
global time and excludes the final reduction. Report both observed and
intended overlap, including any failure to separate the cohorts.
These measurements diagnose whether nominal start times were plausible.
Keep the original scoring independent of them.
