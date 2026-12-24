# SM120 reuse timing probe

This test uses CUDA device clocks and ordinary global loads only. It does
not request performance counters, profiler APIs, clock control or admin
privileges. It can test for a change in dependent read time near reported
L2 capacity. It cannot determine L2 hits or DRAM traffic from elapsed time.

## Registration

Read the runtime capacity C with CUDA device properties. The full panel
uses target history sizes of 32, 48, 56, 60, 63, 64, 65, 68, 72, 80,
96 and 128 units of C/64. Round each history to the nearest whole set
of 32 groups. A group holds 16 keys and 34 aligned sectors of 32 bytes.
Observe each condition in seven rounds in shuffled order by default.
A quick run uses two sizes, 48 and 80. It serves only to check the tools.
Displace earlier data with reads across a disjoint 6C region before
each paired observation. Initializing the rings and displacement are
outside the observed intervals.

Use 32 independent chains. Chain i visits groups i, i+32, i+64 and so
on. A load reads the first four-byte word of one sector through
`ld.global.cg.u32`. That word identifies the next sector. The first
half visits 0 through 15 then 32. The second visits 16 through 31 then
33. This compresses the payload into a pointer while preserving sector
identity and the within-group sequence. Neither the sector footprint
nor the scalar requested byte count is a measurement of physical traffic.

In the immediate control, one CTA per chain traverses the ring, then
the same CTAs synchronize and revisit it without an intervening flush.
Run the linear order and a fixed shuffle of whole 32-group stripes.
Every chain visits every sector in its assigned shard once per pass.
A second visit by that chain reuses each address after all other sectors
of that chain. Interleaving among SMs makes the precise chip-wide reuse
distance unknown.

In the paced pairs, 32 leader CTAs and 32 reader CTAs have disjoint
SM placement. The two cohorts start 0, 1/32, 3/4 or 5/4 of a programmed
scan apart. They start a chain of seventeen dependent reads every
10240 ns. The second cohort reads either the same ring or an independent
copy at a fixed 3C byte offset. Equal release commands and scalar work
control for time and concurrency. Sharing reduces the unique footprint.
Each paired repetition compares the dependent read cycles in the two
second cohorts. These launches have independent cache conditioning.
Synchronous duplicates may merge before fill. Delayed reads can be
served by a resident line or after eviction. This probe does not identify
these paths separately.

Use the sum of 17-load chain intervals in SM cycles divided by 17 times
the number of half groups. Take the median over 32 CTAs for each cohort.
The terminal pointer controls a trap predicate before the end clock is
read. The metric includes clock and address generation overhead. Global
timer stamps include pacing and report first release, final release,
completion, overlap and lag. Report late half gates with slips at least
one programmed period. Do not remove missed gates or outlying times.
A timestamp is not an interconnect acceptance event.

For a descriptive timing transition, normalize the paired reread ratio
to its median at the smallest full-panel footprint, 0.5C. Use the median
of ratios over rounds. For paced conditions divide shared by independent
second-cohort cycles. For immediate conditions divide the second pass
by the first. Report the first sampled size with a normalized ratio at
least 1.10, including an explicit no-crossing state. Do not interpolate
or fit. The ratio may vary for reasons unrelated to cache residency,
including address translation, memory placement, other clients or
the device clock. The step threshold is a timing diagnostic only.

On the development RTX 5080, compare with separately archived scanner
counter runs at matching nominal sizes and commanded fractions.
The older 32-CTA experiment uses 16 complete readers per cohort and
vector loads. This probe stripes a single history over 32 CTAs and
serializes sector loads. Compare trends and sampled crossing locations
only. The independent NCU criterion uses DRAM reads above 1.10 times
the compulsory history, directly measured for the prior workload.
These two ratios are not quantitatively interchangeable. No calibration
or conversion between them is used.
