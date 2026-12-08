# Warp loop transition experiment

The [Development control kernel](probes/controls.cu) traverses a group of
tiles using an inner loop over 32-lane stripes. It exits this loop, executes
a source-level warp synchronization and starts the next group. Two layouts
can perform equal numbers of loads and FMAs yet exit the inner loop different
numbers of times. A latency floor expressed only in stripes aliases them.

## Independent intervention

[The probe](probes/dependency.cu) uses one warp in each of 170 CTAs. A
52 KiB reservation limits residency to one CTA per SM. Each launch checks
the occupancy query, absence of local allocation, placement on distinct SMs
and all lane sums. The index for step `k`, block `b` and lane `l` is
`32 (170 k + b) + l`. Data are small exact integers. The input term
`(170 k + b) mod 8` visits all four residues of parity `b mod 2` per four
steps. Each sum must equal `steps × (4 + l + (b mod 2))`. Maximum sums
remain below the FP32 exact integer limit.

Each runtime group spans one, three or six steps. Holding the total step
count fixed preserves the per-lane address sequence and operation count.
The register arm synthesizes values locally. The two load arms use
cache-global scalar reads of 31.875 MiB and 510 MiB per launch. These sizes
bracket device L2 capacity. Actual hit fractions require counters. The arm
with register operands has no timed data loads from the input buffer.
Three warm-up rotations precede thirteen recorded rotations per arm.
Device cycle and global timers bracket the loops, excluding host launch
and result stores. Each record contains the upper median across SMs,
the maximum cycles and a clock diagnostic. Keep the SASS with the raw
results to check branch placement, predicate lowering and any compiler
elision of the synchronization. A group transition covers loop control,
address setup and any synchronization left by the compiler. It cannot
identify an isolated barrier instruction latency.

For span `s` let `y(s)` be the median warp cycles divided by the fixed
step count in one repetition. The hypothesis is `y(s) = a + g/s`.
The paired differential cancels fixed per-stripe work and launch-invariant
timer overhead.

```text
g = (y(1) - y(6)) / (1 - 1/6)
a = y(6) - g/6
predicted y(3) = a + g/3
```

Only the register arm's thirteen endpoint differences supply the
`warp_group` database record. The report retains all differences, the
within-arm span-three interpolation check and the loaded-arm contrasts.
Neither the loaded-arm intervals nor any estimate of `a` enters the
database. Span three tests additivity within the same executable. This
diagnostic has no role in blind acceptance. Variation between arms is
evidence about transfer uncertainty beyond sample extrema.

## Application and limits

For `G` outer groups on the longest warp, `S` stripes per group, depth
`D`, per-value intensity `I`, miss fraction `m` and FFMA dependency
latency `F`, [the helper](dependency.py) uses

```text
L = (1 - m) × L2_latency + m × DRAM_latency
cycles = G × (warp_group + S × (L + I × max(D, F)))
```

This retains the previous per-stripe approximation. The new term occurs
once per outer group, including the last iteration's exit. It belongs
in the warp critical path. Aggregate instruction demand and shared-link
service remain separate competing bounds. Adding another barrier charge
or loading the measured stripe interval into this expression would count
work twice. Transfer to partially active warps, multiple resident warps,
different control flow and different compiler schedules remains uncertain.
Do not use this term on an operator without establishing the same loop
structure. A private warp dependency floor can distinguish different
group counts. It cannot predict arbitration delay when two warp groups
occasionally collide despite using less than the average issue capacity.

## Reproduction

Use a fresh result directory on an RTX 5090 and retain compiler, GPU,
clock and revision metadata alongside the files. Run from this directory.

```sh
mkdir "$RUN"
cp probes/dependency.cu "$RUN/"
nvcc -O3 -std=c++17 -arch=sm_120 "$RUN/dependency.cu" -o "$RUN/dependency"
cuobjdump --dump-sass "$RUN/dependency" | gzip > "$RUN/dependency.sass.gz"
"$RUN/dependency" > "$RUN/probe.csv" 2> "$RUN/check.log"
python3 dependency.py "$RUN" > "$RUN/report.json"
python3 -m unittest -v test_dependency
```

`dependency.import_stream(Path(run), db)` checks the source against this
checkout and verifies the device, pass marker, row geometry, register
consistency, work coverage and repetition pairing. It records SHA-256
digests for the probe source, log and CSV.
