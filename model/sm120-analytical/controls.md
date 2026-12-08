# Development controls for concurrent warp service

[The probe](probes/controls.cu) runs the complete 432-point Development
control grid from [the independent evaluator](custody.py). Its executable has
no blind shape, operator inputs or timing-file reader. This family measures a
foreground warp group while other warps in the same CTA issue instructions.
It tests resource sharing inside an SM. It cannot validate overlap between
independently launched kernels, DMA hardware or an operator speedup.

## Reproduction

Use the RTX 5090 with the CUDA 12.8 compiler and an empty run directory outside
the source tree. Record the revision, compiler, clocks and invocation with the
raw results. Pass a hardware database built separately from independent probes.

```bash
nvcc -std=c++17 -O3 -arch=sm_120 probes/controls.cu -o "$RUN/controls"
"$RUN/controls" > "$RUN/controls.csv" 2> "$RUN/controls.log"
python3 controls.py "$RUN/controls.csv" "$RUN/controls.log" "$PARAMETERS" > "$RUN/controls-report.json"
python3 -m unittest -v test_controls
```

The process fails on a different GPU, unexpected residency, local allocation,
missing SM, incorrect per-lane value, missing overlap or a CUDA error. Keep the
compiler diagnostics separate from the program log. [The evaluator](controls.py)
computes all predictions before opening observations. It requires every
configuration, nine distinct repetition numbers, exact work counts, finite
positive foreground times and the validation marker. It reports every sample,
elapsed absolute errors, APE distributions, matched ratios and all direction
comparisons. A report for this family alone cannot open blind validation.

## Work and measurement

One grid has 170 CTAs. Reserving 52 KiB dynamic shared memory limits residency
to one CTA per SM. The probe verifies 170 distinct SM identifiers on every
launch. Each CTA contains two groups of `W` warps, with `W` equal to four or
eight. Both groups cross the same start barrier. In the control arm the second
group is idle. The compute arm runs 64 FP32 FMAs per logical word across four
accumulators. The memory arm reads an equally sized disjoint contiguous array
and adds each value with one FMA. Neither arm changes the foreground grid,
inputs, active lanes or reserved storage. Rotate arm order across repetitions.
Each arm gets two warm-up executions and nine retained observations.

A sweep covers `N = MiB × 2^18` float words. A warp visits `D` adjacent
tiles of `T` words per group and advances by `170 W D T` words. The three tile
sizes are 16, 64 and 128. A 16-word tile activates half a warp and larger
tiles use full 32-lane stripes. Within each stripe the warp issues `D`
independent cache-global loads, then one or eight dependent FMAs per value
and a warp synchronization at the tile-group boundary. All sizes divide
`N` exactly. The model counts the last warp's potentially longer loop using
`ceil(N / (170 W D T)) × ceil(T / 32)` stripes at depth `D`.

The timer boundary is the first foreground warp's global-timer sample after
the CTA barrier through the last foreground warp's sample after writing
and synchronizing its lane sums. An auxiliary tail can continue beyond this
interval. CUDA launch, preparation, timestamp storage and host copies are
outside the interval. Auxiliary elapsed time is reported separately. The
program checks the intersection of the two group time ranges on every SM
in concurrent arms. It validates all output lanes against independent host
counts, including inactive lanes. Input values are small integers so the
FP32 accumulation stays exact. The low three address bits determine each
expected value. This detects dropped loads and low-bit addressing errors
but cannot distinguish permutations preserving those bits. Sector counts
are derived from the address rule and checked work, rather than hardware
performance counters.

## Requests and service

Each contiguous warp stripe requests two or four aligned sectors. The
scattered arm maps logical word `i` to
`(2654435761 i + 1013904223) mod N`. The multiplier is odd and the array
length is a power of two, so every input word occurs once. Each active lane
requests a distinct sector. Thus foreground demand is `N/8` contiguous
or `N` scattered sectors for the same `4N` unique bytes. No foreground
and competitor request can merge across their disjoint allocations.

The 256 MiB permutation has a useful reuse-distance bound. For two distinct
words in the same sector their physical index difference `k` is one of
`±1,…,±7`. At `N=2^26` the multiplier's modular inverse is 42,676,049.
The smallest positive `k × 42676049 mod N` is 6,189,581. Every shorter
interval in logical order therefore references distinct sectors, exceeding
the 96 MiB L2 capacity of 3,145,728 sectors before the earliest reuse.
This bound applies to the idealized logical traversal. Actual warp skew,
partition mapping and replacement can alter arrival order. The model
assumes no near-simultaneous merging for these streams. Both 16 MiB
allocations fit together in the nominal L2 after warm-up.

Each warp group has a separate [common resource demand](engine.py).
The per-warp outstanding limit uses its sectors per instruction and depth,
bounded by the hardware transaction window. The foreground dependency
floor per stripe is the estimated load latency plus
`intensity × max(D, FFMA latency)`, accounting for parallel accumulator
chains. The compute-only floor per stripe is
`D × max(64, 16 × FFMA latency)`. Address and loop work are structural
instruction counts. Their exact lowering, memory-level issue replay and the
cost of instrumentation require separate compiler and counter evidence.
The estimator charges one sum store per thread in each active group. It
excludes the idle group's zero checks and timestamp records. These diagnostic
stores can still overlap the foreground on the physical device.

The same max-min allocation used by the operator scheduler shares SM
issue, FFMA, integer, L2, fabric, DRAM and request-credit budgets. With
normalized rates `r_f, r_a`, advance by `1/max(r_f,r_a)` cycles. If the
auxiliary finishes first, serve the remaining foreground fraction at its
solo rate. Divide by the independently specified SM frequency in MHz to
obtain microseconds. This two-group model does not assign auxiliary
work to a fictitious DMA engine. No observed control duration enters
a demand, frequency, arbitration weight or per-configuration correction.

For each of the 144 matched triples the compute and memory slowdowns
are separately divided by the corresponding solo medians. Report all 288
slowdown errors, including improvements. Exclude a direction judgment only
when the two median ± three-MAD intervals overlap. The preregistered control
direction axes are tile, depth, locality and competitor. Other axes are
reported separately. A physical bandwidth cap requires its own intervention.

See the [independent loop transition experiment](dependency.md) for the outer-loop component of the recurrence.

## Finite population of dependent loads

A scattered warp issues a burst, waits for its values and updates dependent
accumulators before its next burst. The saturated service bound can predict
an exact tie for very different numbers of outstanding warps. Use a closed
single-server mean value recurrence for the homogeneous warp groups that
implement this dependency. Let `Z` be the [dependency floor](dependency.md)
per stripe, including the load delay, register chain and control. Let
`S = 32 × sectors_per_warp × depth × SMs × max(1/fabric_bw,
1/l2_scatter_bw, miss_fraction/dram_scatter_bw)`. This assigns each SM
an equal share of the limiting link. With `Q(0) = 0`, compute

```text
R(i) = S × (1 + Q(i-1))
X(i) = i / (Z + R(i))
Q(i) = X(i) × R(i)
cycles = stripes_on_longest_warp × (Z + R(resident_warps))
```

This is a steady-state approximation with an exponential server and a delay
center. The empirical load interval in Z already includes some isolated
service, so the recurrence can overstate low-population delays. The shared
scheduler still applies the link constraints via a maximum with the local
floor. Only scattered, round-synchronous streams have this measured template.
The operator gather includes partially correlated pages and overlapped bulk
copies, which have different dependencies.

[queue_check.py](queue_check.py) compares the original envelope and queue
prediction against lower populations of the [pointer chase](probes/latency.cu)
and a separate [burst experiment](probes/burst.cu). The chase excludes the
32-warp calibration endpoint. For bursts, every lane issues one, two or four
independent loads. Each later group depends on the accumulated values of all
previous groups through an address offset that evaluates to zero. The sum
oracle checks the low five bits. The maximum CTA interval divided by the
number of bursts measures the grid tail. Report both footprints separately.
A better average does not imply agreement about individual hardware queues.
