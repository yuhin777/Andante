# Independent tests of shared L2 predictions

The question is whether modeling finite residency, competing readers
and pending misses predicts *where reuse breaks down* and *how execution
changes*. A low average byte error can also result from scanning a shared
prefix that fits in cache. This note connects the tests to published
methods. The [validation protocol](https://github.com/yuhin777/Andante/blob/2773c1191fd21ef7e71d3d7df07e2d946e7da142/experiments/level2-sm120/e5-projection/v11-validation/protocol.md)
defines the actual comparisons and thresholds. The sources below motivate
experiments. No cache parameter, error target or acceptance threshold for
the RTX 5080 is inferred from another processor.

## Distinguish the quantities measured

Khairy et al., [Accel-Sim, ISCA 2020, Table VII and Figure 4](https://people.ece.ubc.ca/aamodt/publications/papers/accelsim.isca2020.pdf#page=7),
check L2 read counts, L2 read hits, DRAM reads and cycles separately. The
authors also discuss the difficulty of percentage errors at small or zero
reference values. In the present experiment the same wall time can hide
errors of opposite sign in the two clients.

| Quantity | Definition and test |
| --- | --- |
| Offered payload | Count the sectors covered by one issued access, then sum across issuers and visits. Account for alignment, partial sectors and repeated accesses. A request from one warp can touch multiple sectors. |
| Distinct input | Union of physical sectors in each history over the complete range, counting a shared sector once. For aligned prefix scans use the longest visible prefix in each shared history. Count disjoint background data separately. |
| L2 read bytes | Multiply the matching device L2 read-sector count by 32. Include all read clients in the profiled range. Check diagnostic overhead against the expected payload. |
| L2 read lookup hit ratio | Divide read lookup-hit sectors by all lookup sectors of the **same read class and scope**. Verify metric names and units on the actual GPU. Report unavailable counters explicitly. |
| DRAM reads and writes | Use separate memory-interface byte counts. The fraction of read traffic avoided is estimated by `1 − DRAM reads / L2 reads`. Even with the same L2 read denominator after unit conversion, the numerator counts traffic across a different interface. |
| Slowdown and elapsed time | Divide each active client's duration by its own independent solo measurement with matched input and cache state. Measure the total from first actual start through final completion. Report the observed overlap separately. |

The [NVIDIA Nsight Compute profiling guide, sections 2.2.3 and 2.11](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
distinguishes requests, sectors, lookup hits and destinations of misses.
Its application-range replay aggregates metrics over the selected range.
A total DRAM change cannot be assigned to a particular kernel without
extra evidence. Writes and victim traffic can cross range boundaries.
An aggregate read ratio should therefore be labeled a traffic proxy.

Nugteren et al., [A Detailed GPU Cache Model Based on Reuse Distance Theory,
HPCA 2014, sections 4.3–4.4 and Table 5](https://cnugteren.github.io/downloads/Nugteren2014b.pdf#page=5),
extend a locality model with associativity and finite outstanding requests.
A second read can join a pending fetch before a sector is resident. V11
counts ready hits, new fills, joins and retries separately in its
[cache implementation](../../sm120/model/v11/cache.hpp). Neither the
classification of a hardware lookup during a pending miss nor the timing
of a retry follows from byte conservation. Test close and distant repeats
of the same sector, plus different sectors under the same tag. V11's
retry counter alone gives no validation of queue-induced slowdown.

## Make a simpler model disagree before testing

For the [scanner design](https://github.com/yuhin777/Andante/blob/2773c1191fd21ef7e71d3d7df07e2d946e7da142/experiments/level2-sm120/e4-operator/v11-validation/scan/design.py)
define `U` as distinct input and `L` as total offered bytes. The one-read
control M0 predicts U, even if L is much larger. If M5 also predicts U,
an accurate result checks a cold footprint and generator consistency. It
cannot select a replacement policy. For a demanding comparison use the
predeclared separation rule on *predictions*, before observing counters.
Retain every condition in the overall table. The gate and placement
records are diagnostics and must not decide inclusion.

Several publications suggest complementary tests.

* **Capacity and replacement.** Jaleel et al., [RRIP, ISCA 2010, Figure 1](https://jaleels.org/ajaleel/publications/isca2010-rrip.pdf#page=2),
  distinguish cyclic thrashing from streams and from scans interleaved
  with a reusable set. In a fully associative immediate-fill LRU cache,
  a previously filled block hits if fewer than the capacity in distinct
  other blocks intervene. In a set-associative LRU cache count only
  conflicting lines in that set and check sector validity separately.
  A total footprint just above capacity does not determine the misses of
  a partially overlapping traversal. Sweep footprint at fixed release,
  then release at fixed footprint. Include early reuse and separated
  passes. Report actual byte sizes after 1,088-byte group rounding.
* **Interleaving and pollution.** Rogers et al., [Cache-Conscious Wavefront
  Scheduling, MICRO 2012, section 3.3](https://people.ece.ubc.ca/aamodt/publications/papers/tgrogers.micro2012.pdf#page=4),
  use evicted tags to detect lost intra-wavefront locality in the GPU L1.
  A shared-L2 test can preserve reference counts, history identities and
  background footprint while moving the interfering reads into or out
  of the interval between K visits. Compare signed whole-range DRAM byte
  differences. An increased total is consistent with lost reuse. The
  counters alone cannot show which client lost a resident line.
* **Sampling.** Qureshi and Patt, [Utility-Based Cache Partitioning,
  MICRO 2006, sections 3.3–3.4](https://users.ece.northwestern.edu/~rjoseph/eecs453/papers/quereshi-micro2006.pdf#page=4),
  connect sampled-set uncertainty to variation across sets in a CPU
  monitor. In this GPU study preserve all accesses to each retained set.
  Compare sample densities against identical full-set traces near a
  transition and away from it. Separate sampling differences from hardware
  mismatch. A change to the mapping hash changes conflicts as well.
* **Transport and issue pressure.** Jin et al., [Uncovering Real GPU NoC
  Characteristics, MICRO 2024](https://doi.org/10.1109/MICRO61859.2024.00070),
  measure location-dependent communication between GPU cores and memory
  partitions. Their [bandwidth experiment](https://people.ece.ubc.ca/aamodt/publications/papers/realgpu-noc.micro2024.pdf#page=3)
  uses an L2-warmed stream. Separate rate sweeps with identical addresses
  from footprint sweeps. An observed hot-stream rate can include a fabric
  limit. A single measured ceiling cannot identify arbitration or latency
  at lower load.

Use the registered DRAM-to-compulsory ratio on single-history cases
without competing readers. For each release or size, bracket the first
sampled crossing by the preceding sample and the crossing sample. Keep
nonmonotonic points visible. An onset already present at the first sample
is left-censored. If no point crosses, the experiment supplies no upper
bound. Report prediction and observation brackets side by side. A missed
crossing is informative even when mean error is small.

## Separate proxy occupancy from cache interference

Dai et al., [Accelerate GPU Concurrent Kernel Execution by Mitigating
Memory Pipeline Stalls, HPCA 2018, Table 2 and Figure 2](https://hzhou.wordpress.ncsu.edu/files/2022/12/HPCA18.pdf#page=3),
distinguish static resource allocation from compute use and memory
pipeline stalls in intra-SM sharing. Elvinger et al., [Understanding GPU
Resource Interference One Level Deeper, SoCC 2025, sections 4.2–4.3](https://anakli.inf.ethz.ch/papers/gpu_interference_socc25.pdf#page=3),
show that a lightweight colocated kernel can obstruct admission. Their
disjoint-SM experiments vary the working set to study pollution and
vary pressure to study bandwidth. These mechanisms can coexist.

The [native experiment](https://github.com/yuhin777/Andante/blob/2773c1191fd21ef7e71d3d7df07e2d946e7da142/experiments/level2-sm120/e4-operator/v11-validation/real/design.py)
uses a CUDA scanner as a proxy for proposed hardware. It occupies SM
resources on the same board as the native consumer. A scheduled launch
in another stream does not guarantee concurrent service. Use matched
solo, both serial orders, joint and staggered releases, and a control with
the same scanner kernel launch footprint. The [control branch](https://github.com/yuhin777/Andante/blob/2773c1191fd21ef7e71d3d7df07e2d946e7da142/experiments/level2-sm120/e4-operator/v11-validation/real/proxy.cu)
executes arithmetic for a target duration. It retains static reservations
and can introduce its own scheduler and execution pressure. A control
slowdown reveals a possible confound. Subtracting it from the scanner
slowdown cannot isolate a causal DRAM component.

Preserve actual launch and completion markers, achieved overlap, scanner
SM IDs, duration of each arm, and profiling shifts. Keep warm and cold
cases separate. A marker before a load records readiness to issue. It
cannot certify memory acceptance, fill order, warp synchronization or
residency of a different kernel. Where the kernel inputs have been seen
before, the new experiment tests concurrent conditions. It supplies no
independent test of unseen model families or of 170 dedicated scanners.

## Interpreting errors

Use per-condition signed and absolute errors, tail cases and paired wins
against simple controls. Also report byte or time differences directly.
For a signed joint-minus-serial change, compare the changes in native units
and normalize by the positive serial reference. Dividing by a small change
can turn counter noise into an arbitrarily large relative error. Report
each serial order separately because a warm successor may inherit state.

A shared solo denominator cancels from relative slowdown error. To expose
the magnitude of a missed slowdown, also report
`100 × (predicted joint duration − measured joint duration) / measured solo duration`
in percentage points. A small batch error can coexist with a large error
on the shorter arm. Summarize repeated releases within their common
geometry when assessing uncertainty. A second profiler pass checks
repeatability of the same input. Fresh holdouts are necessary if
diagnostics lead to parameter or model changes.
