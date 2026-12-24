# K-sector traffic validation on SM120

Use the [registered scoring rules](../../../e5-projection/v11-validation/protocol.md).
[design.py](design.py) generates the panel and launch specifications.
[scan.cu](scan.cu) extends the earlier [continuous half-group proxy](../../v11-scan/scan.cu).
The source order follows the [continuous DMA datapath](../../../../../doc/sm120/datapath.md#continuous-issue-model).
The earlier scans and the three development shapes are disjoint from this panel.
This document explains acquisition and reduction. The frozen panel and
predictions establish which values were chosen before measurement.

## Workloads

All addresses are byte offsets from one CUDA allocation. A history of
`groups` complete 16-key groups occupies `groups*1088` bytes. For each
half `h` the scheduled time of sector `j` in cycles is
`start_cycles+h*half_period+j`. For `j=0..15` the address is
`base_byte+32*(34*(h//2)+16*(h%2)+j)`. At `j=16` use
`base_byte+32*(34*(h//2)+32+h%2)`. Each source issues
`2*groups` halves. A request identifies one distinct history. All
sources of a request scan the same prefix. Separate histories start on
4 KiB boundaries without overlap. Address equality is controlled.
Device page placement, interconnect routing and L2 indexing remain unknown.
The target in MiB is rounded to the nearest whole 16-key group. The
actual logical payload and physical address union appear separately in
`cases.csv`. The union is a compulsory byte count for cold storage.
Repeated service and incidental system traffic can change the measured
DRAM count.

| Panel | Designed contrasts |
| --- | --- |
| Fixed logical | Each row requests 688128 groups total, exactly 714 MiB. Hold reader count fixed at 64 or 84 within a ladder. Increase fan-out by reducing the number of independent requests. The two ladders overlap at 1, 2 and 4 readers per history. Each CTA covers 10752 or 8192 groups respectively. |
| Fixed physical | One 24 MiB target history. The reader count equals fan-out. This preserves the unique address set and varies logical bytes and active SMs. |
| Capacity and stair | Two cohorts of 16 scan one shared history. The offsets are fractions of the first cohort's nominal scan duration. Every target has 0, 1/32, 3/4 and 5/4. Three targets add 1/4, 1/2, 5/8, 7/8 and 1 to resolve changes in reuse. |
| Speed | Keep 32 scanners and a 3/4 lag. Compare 128, 256 and 1024 cycles per half to the 512-cycle capacity control. The short periods test the original issue targets. |
| Interleave | Divide each cohort between two histories by alternating the request ID across CTAs. Preserve aggregate logical volume. The physical union doubles and each request's fan-out halves. |
| Pollution | Add two private, disjoint K streams of equal length. In one condition start both after a quarter scan, in the other after two scans. The foreground lag is 3/4. Timings vary while the logical payload, address union and reader identities stay fixed. Background addresses are included in all device totals. |
| Divergence | All 84 readers share one prefix. Test ungated inter-CTA startup at period 640, four cohorts at periods 512, 538, 563 and 589, and two cohorts with period ratio 1 to 2. Ungated startup still uses the common local 4096-cycle guard in each CTA. |

The panel varies several factors in a controlled subset of combinations.
Increasing sharing with fixed aggregate logical bytes changes the
working set. Holding a shared prefix fixed while changing fan-out also
changes demand and occupancy. The two contrasts must be interpreted
together. The background proxy uses independent K streams. It cannot
identify the traffic of a concurrent native attention kernel.

## Placement and evidence

A cooperative grid uses one 256-thread CTA per active SM and a 64 KiB
dynamic shared reservation. Occupancy is checked at run time. Across every
launch verify unique SM identifiers and compare each warp's 32-bit
checksum to a CPU traversal in physical sector order. A checksum cannot
rule out collisions or verify order. Condition the cache with a separate
384 MiB read before each launch. Displacement approximates a cold start.
The profiler leaves cache and clock control off.

Each warp waits on its own SM clock for half `h` with `h%8` equal to
the warp number. All lanes then issue 16-byte global-cache loads for
the value sectors, followed by a scale load in two lanes. This produces
the required 17 sectors using two warp instructions. GPU sector issue
within a half is not programmable. Warp progress can differ. The
ideal schedule therefore describes a prior. Measuring gates cannot
recover hardware acceptance times, selector stops, SRAM commit times
or in-flight occupancy in a dedicated Indexer.

A device global timestamp aligns cohorts across SMs while SM cycle
counts capture the local pace. The host records each warp's first,
middle and last gates and its completion. Gate slip is positive when
the SM clock has already passed the programmed target. A miss counts
when slip reaches one half period. A CTA's observed period in cycles
is the difference between the latest and earliest gate clocks divided
by the number of half intervals. The normalized rate is target period
divided by that observed period. The median warp ratio of SM cycles
to global nanoseconds converts CTA start differences back into cycles.
The maximum midpoint drift compares the observed midpoint to a linear
interpolation of the two endpoints in the same warp and normalizes
by the CTA span. Even this additional sample cannot recover every
transient. The endpoint timing files are for diagnostic replay only.

Cross-cohort gate overlap uses the first and last foreground cohorts
in global nanoseconds. Full separation additionally requires the
first cohort to complete by the last cohort's first gate. Each row
reports counts over all launches. Cases with no second cohort are
assigned zero overlap and no separation flag. Elapsed time includes
the largest completion time relative to the earliest observed gate.
It excludes conditioning, host launch, trace copy and postprocessing.
The measure is for pace verification only.

## Processing

[run.sh](run.sh) records five independent unprofiled rounds and two
shuffled profiling rounds. The observed NCU metric set requires two
application replays. All replay gate samples are preserved. Match the
two executions of the profiling command by ordered range ID and
identical case and repetition labels. Only the profiler's **two**
counter samples per condition are independent aggregate rows. Each
counter can originate from a different pass. The full launch includes
metadata, synchronization and traces. Device totals may include
background clients visible to the counters. Dirty data can write back
later. Keep reads and writes separate.

L2 reads and writes are 32 times the measured read or write sector
counts. DRAM reads and writes are measured bytes. L2 read lookup hit
percentage is 100 times the read lookup hit sector count divided by
the read sector count, using means across the two captures. This
counter may combine different application passes with the denominator.
It is distinct from the apparent traffic saving derived from DRAM
bytes. Pair spread is the absolute difference between the two
measurements divided by their mean.

Run from this directory with Python 3, a reserved RTX 5080, nvcc 13.2
and Nsight Compute 2026.2.1 with performance counter access. Use a
fresh directory for each acquisition. Copy the five acquisition files
into it before invoking the script.

```bash
python3 -B test_panel.py
python3 -B design.py test "$dest/design"
cp scan.cu design.py run.sh reduce.py submit.sh "$acquire/"
(cd "$acquire" && bash submit.sh test)
python3 -B reduce.py "$acquire/output" "$dest/summary"
```

For development substitute `smoke` for `test`. The
[submission wrapper](submit.sh) also emits early copies of the
three analysis input files. Recheck them against a fresh reduction
after fetching the full archive. The final summary contains these files.

| File | Scope |
| --- | --- |
| `scan.csv` | One row per condition, profiles averaged for counters and per-field median times in distinct series. |
| `profiles.csv` | Every NCU range with its aggregate counters, once each. |
| `samples.csv` | Every launch in each pass, including primary and profiler gate diagnostics. |
| `cta.csv.gz` | CTA placement and timing metrics for each launch. |
| `observed_sources.csv`, `profile_sources.csv` | The original source geometry with per-source median start and half period observed in the unprofiled and profiled series. |

The reducer requires the sector lookup metric and the same two-pass replay
structure used here. A different profiler configuration will fail validation
if the lookup metric or replay count changes.

The original `time.csv.gz`, `order.csv.gz` and `counters.csv.gz`
remain in the raw directory. No scheduled input is replaced in the
prior table and no row is discarded on the basis of a measured error.

## Additional gate audit

Run `python3 -B gates.py "$dest/design" "$dest/summary"` after reduction.
This writes `gates.csv` independently of the endpoint replay conversion.
For each launch, compute the leading and trailing cohorts' first-gate
difference using the device-global timer. Divide by the leading cohort's
measured gate duration scaled from H−1 intervals to H for H half groups.
Compare against the planned fraction of the leading scan. Report the
signed median and maximum absolute error in percentage points. No
clock-rate estimate enters this check. The same report provides actual
cohort rates and counts launches where the final cohort first starts
after the first has finished. A one-reader condition has no second
cohort. The general release audit refers only to the first and last
cohort in the four-speed cases.

The [second holdout](extra.md) is a separate follow-up with finer
capacity steps. Pass its own design and summary paths to the gate audit.
