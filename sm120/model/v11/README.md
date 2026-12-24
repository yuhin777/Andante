# V11 shared-memory prediction for the SM120 study

This research model estimates prepared sparse prefill on a hypothetical
170-SM GPU with one additional Indexer per SM. The operator, input format
and completion boundary come from [V10](../heap.md). A V10-format record
contains enough information to replay heap timing. V11 additionally needs
a KV map, a traffic calibration and a cache configuration. With only
`prefill` on the command line the binary executes V10.

* [Literature and source audit](../../../doc/sm120/v11-sources.md)
* [Mapping and kernel evidence](../../../experiments/level2-sm120/e5-projection/v11/mapping.md)
* [Experiments, inputs and reproduction](../../../experiments/level2-sm120/e5-projection/v11/README.md)

## From a tile to a sector request

`heap.tiles` still computes 128 eight-row tiles. The V10 event loop owns
producer admission, the shared 8-row heap, launch, clear, sort, visibility,
the last-writer join and native grid retirement. The only hooks needed in
the old engine are inheritance of its grid interface and an optional
deadline on the native work clock. The default deadline is infinite.
The service remains nonpreemptive at the original task boundaries.

[feedback.hpp](feedback.hpp) records launch edges, K-ready times, native grid
starts and eight noncontiguous ID publication windows. The Indexer preload
issues one 32 B sector per edge with 136 credits and a one-cycle release gap.
K has a command edge and 17-sector bursts every 8P cycles. Within each group
of 16 keys it fetches 0–15, 32, 16–31, 33. For physical sector s, [issue](trace.hpp)
inverts this permutation to burst ordinal b. Relative to the K-ready edge,

```text
t = 1 + floor(b/17) × 8P + b mod 17
      + floor(b/136) × max(0, L + 21 − 57P)
```

P is 16 or 32, L follows the frozen reply latency. Coincident readers are
stored as a run and expanded individually at tag lookup. Causal lengths
determine the active reader count at every sector. Only readers of the
same request share K addresses. Writers export one 32-bit ID every two
cycles. Cache allocation occurs at the final ID of a 32 B sector.

Each KV template is the mapped byte-offset stream of one request. Count
all 32 B sectors touched by each load envelope. A 656 B visit touches
672 B. A CSA visit has a 576 B part and a separate 8 B scale access.
The CTAs advance through 32- or 64-ID chunks in waves. CSA interleaves
two CTAs per row. SGLang splits heads across distinct launches. Eight equal
fractions of *grid time* receive their own exact KV byte counts, including
the partial last wave. These counts set L2 offers. A separate calibrated
residual covers other reads, writes and writebacks. An ID read aliases the
producer's written ID range. The auxiliary scratch streams use disjoint,
cyclic address ranges to approximate pollution.

The 24 GiB stride between disjoint request arenas is a tag namespace,
not an allocation size. Pool offsets are real. Allocation bases, cache
slice hash and inter-warp ordering are assumptions. Batches use translations
of request zero because the archive includes only hashes for the other
candidate streams. Both the phase and the selected-set translation are
deterministic. Changing the sample seed also changes the abstract set hash.

## Which read reaches memory?

[cache.hpp](cache.hpp) is a finite-way tag simulator. It samples **whole
sets** for all clients together, including requests that will later hit.
Each 128 B line has four independent 32 B validity bits, dirty bits, fill
times and waiter counts. Use a cold cache at batch entry and keep it across
requests, including idle intervals. For every sampled read, enforce

```text
offered sectors = resident hits + new fills + joined waiters + retry observations
```

A pending hit avoids a new read. Merge-list overflow is an ideal retry
after fill. It increments the retry count with zero additional transfer.
A full global miss table or a set with all ways reserved defers tag service
until the earliest completion. Pending capacity scales with sampled sets.
Only resident lines can be evicted. Whole-sector writes allocate without
read-for-ownership. Track dirty victims separately. The schedule already
charges ID stores at export and the fitted background writes at the native
range boundary. Adding dirty victims again would charge those writes twice.

The service clock does not receive a second stall term from waiters, tag
retries or the sampled blocking queue. This approximation captures changes
to reuse and link traffic. It does not identify warp-level waiting time,
partition queues, bank contention or the latency of a retry. The disabled
merge control can produce unstable feedback. Inspect the residuals.

The alternative `rd` counts distinct intervening sectors with a Fenwick
tree and applies a fully associative LRU threshold at sampled capacity.
It has no pending table. `fifo` changes victim choice with sector and
pending state intact. These controls test different simplifications.
They are local implementations, independent of the code in the cited
projects.

## Progress and wall time

On the first pass every requested read is cold for **scheduling**. Replay
the issue traces against empty initial tags on each iteration. The next pass
uses the resulting fills, normalized by sampled offers in a K launch cohort
or a native time bin and expanded by the corresponding exact byte counts.
K demand sums the products of active per-tile rates and their cohort fractions.
The main offer in bin j uses eight times that bin's KV bytes plus the
uniform background, divided by the measured whole-grid duration. The same
calculation with KV fill fractions, fitted residual reads, estimated ID
misses and writebacks sets the DRAM offer. Both clocks map virtual issue
times onto the wall timeline via the previous interval grants.

For each interval, reserve live writer bytes on both ports. The V10
per-source grant allocates the remaining capacities subject to

```text
f × scan_L2   + g × Main_L2   ≤ available_L2
f × scan_DRAM + g × Main_DRAM ≤ available_DRAM
0 < f, g ≤ 1
```

Advance each work clock by its own grant times elapsed wall cycles.
When neither link binds, native progress is one. The measured grid floor
already includes memory and dispatch is charged once outside the batch.
The nominal replay runs three feedback passes and one final schedule.
`wall_cycles` includes the all-cold bootstrap. `relative_change` measures
the last two schedules. `max_bin_residual` measures the largest fraction
change including K cohorts. Neither is a hardware error bar.

The sampled `kv_fraction` is a diagnostic. Use `effective_kv_fraction`
for accounting, as it weights bins by their exact bytes. `full` counts
170 active K producers during a native grid, including its tail. The separate
[inspection tool](inspect.cpp) intersects these intervals with the modeled
full CTA waves. Even that intersection is an occupancy assumption.

## Supported scope and tests

Use the prepared 170-SM V10 grid, no strict priority, B from 1 to 16, and
positive bandwidth. Strict priority can stop one work clock and is outside
this implementation's interpolation contract. Trace replay does not model
cache compression, partition hashing, writeback scheduling, exact physical
addresses, policy hints, dynamic warp scheduling, or complete device timing.
It measures neither physical Andante performance nor model quality.

```sh
make -C sm120/model/runtime test
make -C sm120/model/v11 test build/inspect build/scan
ANDANTE_EXPERIMENTS=/absolute/path/to/Andante/experiments \
  python3 -B -m unittest discover -s sm120/model/tests -v
```

The C++ tests independently enumerate DMA sector order and credit timing,
sector masks, capacity retries, pinning, replacement, dirty eviction, sampled
set translation, clock inversion and an explicit LRU stack. The Python tests
check the original scheduler, numerical frontend, request-zero digests and
hot-path address transformations. Set the archive variable to include the
cross-checks against the original 84 batches.
