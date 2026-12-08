# Joint scan and consumer replay

This C++17 host program predicts a B32 cached-prefill schedule on 170 SMs. The only supported layout has 1,024 new queries per request, 64 heads, 512 compressed and 128 local entries, eight rows per scan, four to six active Key slots (six by default) and feedback disabled. Use one verified seed-713 capture per context. Timing uses a 2,895 MHz core clock. This is a trace estimate. It does not execute the consumer instructions or validate their arithmetic.

## Build and run

Run from this directory with Bash, Python 3 and a C++17 compiler supporting pthreads. The build tests cache behavior, tail placement, staging intervals and differential accounting. The local build and check commands forward to the [CSA replay engine](../../../../../model/hybrid/workloads/csa/replay/). To build it directly from the checkout root, run `bash model/hybrid/workloads/csa/replay/build.sh "$work/replay"`. This requires no simulator or GPU. For a flat remote build, stage that engine directory with [cache.hpp](../../../../../model/hybrid/hardware/cache.hpp), its `cache_test.cpp`, and `scan.h`, `types.h` and `wave.h` from the same [controller revision](../../../../../model/hybrid/hardware/andante/). Use the engine's own build and check scripts in that directory.

```bash
./build.sh "$work/replay"
"$work/replay" "$H_K" "$fixture" "$trace" "$median_ms" "$efficiency" 1 26 0 "$results/joint.json"
"$work/replay" "$H_K" "$fixture" "$trace" "$median_ms" "$efficiency" 1 26 0 "$results/p2.json" --no-overlap
python3 -B diagnostics.py "$results/p2.json" "$results/joint.json" > "$results/diagnostics.json"
python3 -B test_diagnostics.py
"$work/replay" "$H_K" "$fixture" "$trace" "$median_ms" "$efficiency" 1 2 1 "$results/dense.json" --serial
python3 check.py "$results/joint.json" --dense "$results/dense.json"
```

Choose `H_K` from 128, 256 and 512. Use a separate results directory per run and context. The fixture contains little-endian signed 32-bit `ids.bin`, `extra.bin` and `local.bin` for all 32,768 rows in request order, with widths 512, 512 and 128 respectively. Verify the Top-K identities, physical slots, BF16 output and FP32 LSE independently before using the timing result. The adapter preserves scan grants, selector reservations, ID export and fence timing. It substitutes the verified IDs for numerical score evaluation.

The trace directory contains a little-endian unsigned 64-bit `trace.bin` of shape [25,170,36]. Each record stores the SM identifier, CTA start, eight groups of four timestamps (map start, first pass, second pass, row end), local completion and synchronized completion. Use a native per-row instrumented trajectory of the same kernel and the **no-timer** median CUDA-event milliseconds for the entire consumer graph. That graph includes descriptor construction, startup and grid synchronizations. A tile-only timestamp file cannot supply per-row fractions.

Set `efficiency` to independently measured sustained DRAM throughput divided by the model peak in the same units. The following argument scales fixed memory delays. Use one for the nominal clock-domain assumptions. The final numeric pair selects the wave count and dense mode. Dense mode visits every reader cycle. The accelerated mode elides idle edges between grants, returns, transfer opportunities, stage reads and selector completion. Both modes use reader-before-consumer tie breaking in ordinal order. Compare at least one mixed wave as well as the scan-only fill.

Use `--no-overlap` for P2. Every consumer on a mixed wave waits until one edge after the last scan publication, even if its own CTA skipped submission. The independent cache applies the same start gate. The default P3 schedule overlaps scans and consumption of the preceding tile. Run `check.py` on each arm and repeat the dense prefix with matching options. Use `--slots 4`, `--slots 5` or `--slots 6` to change the number of active Key slots without changing installed storage. Sweep the median in milliseconds, absolute DRAM efficiency and relative fixed delay separately.

Pass `--serial` for one host thread. The default overlaps an independent consumer control on a second host thread, with no change to simulated ordering. Pass `--panels 1` or `--panels 2` and `--registers N` to check the native occupancy against the model's rounded allocation. Default values are two panels and 168 registers. A new layout or different placement requires an appropriate trace and model.

For the independent 512K native pressure sensitivity, run the two controls against the same fixture, then use the following command.

```bash
python3 -B contention.py "$results/joint.json" "$adjacent/bench.json" "$framed/bench.json" \
  --manifest "$fixture/manifest.json" > "$results/contention.json"
```

See [joint accounting and limits](../../../../../model/hybrid/workloads/csa/joint.md) for timing edges, P1 scoring, measured pressure transfers, queue statistics and shared tensor dispatch bounds.

## Accounting

For the disjoint control, repeat the command with the same trace, timing and
wave count and add `--disjoint-key`. Each reader in each generation receives
a separate symbolic Key tag above the address bits used for routing. The
driver checks both the partition and set for every remapped request. The
logical requests, grant opportunities and consumer stream are unchanged.
The control must forward every Key sector, including both copies of every
paired sector. Use the normal run for all operator estimates.

- The native trajectory sets relative segment and synchronization durations. A single scaling factor fits the independent median. The default `--launch-credit 5501` removes one model launch from that budget, then the driver places launch once before the first wave. This is an assumed split. A separately measured launch credit can replace it. Descriptor construction remains inside the calibrated timeline. The 1,336-cycle acceptance offset and following issue edge represent the extra marked submission. Only an SM submitting a scan waits for them. In P3 an omitted scan opens its consumer at the preceding release. The first wave has no consumer and charges one release edge. Each later wave includes its scaled exposed barrier once. The final store proxy excludes the trailing release.
- Two independent initially cold caches retain their state across all waves. The reference sees the same consumer segments, addresses and CTA placement without scan traffic or ID export. It starts each wave at the joint epoch or its own preceding release, whichever is later. This preserves service order when the control takes longer. The raw joint schedule determines scan service, address issue, retries and counters. For each CTA the corrected duration equals its native duration plus the joint response extension minus the control response extension. Signed changes permit ID reuse. Select the slowest corrected CTA **after** subtraction, take the maximum with the scan fence, then add the exposed barrier. This second accounting pass leaves the raw cache trajectory intact. It does not iterate corrected epochs back into memory arbitration.
- For the hybrid graph-completion comparison, use `calibrated_release` plus common preparation for complete time, `calibrated_release` for index-to-output time and `calibrated_last_output − calibrated_first_grant` for first QK through the final store proxy. The historical `compare.py` report uses `calibrated_last_output` plus preparation for its full-to-store interval. All edges are relative to the sparse launch and exclude preparation. Also report `last_output`, `first_grant` and `release` as raw model sensitivities. Partial runs have no final operator result. All JSON timing fields are core cycles except `consumer_ms`. Empty paths end at the wave's nominal begin edge. The first eligible CTA starts at `consumer_begin`.
- `attention_checks`, `attention_misses`, `attention_first_checks` and `attention_first_misses` filter staging events by the same SM's first accepted post-map input through its last consumer completion, half open. Calculate service as one minus misses divided by checks. Use first misses divided by first checks for the first-opportunity miss fraction. An empty denominator is unavailable. Use the corresponding unprefixed counters for the entire scan. The `*_sm_cycles` sums integrate occupancy over ordinals. The exposed and overlap cycle counters use the wall-clock envelopes of the two paths and exclude submission-only cycles and release. They describe the raw trajectory.
- `critical_scan_selector_tail` and `critical_scan_export_tail` measure the slowest reader from final rank through selector completion and then through publication. They are included in the scan duration. Only the fill and positive mixed-wave scan overrun extend a consumer-limited schedule. When scan service dominates, report the affected waves and compare these tails to the exposed overrun before attributing delay to selection. Removing a hidden selector reservation cannot shorten a wave.

The sector generator spreads requests within each native segment, reserves up to 1,024 cycles for its response tail and allows one sector per CTA per cycle. The cache uses synthetic aligned bases, a finite lookup queue, finite miss and merge slots, and per-channel FCFS service. Traffic omits spill addresses, descriptor access, detailed fabric arbitration, post-run dirty flush and detailed DRAM commands. Measured consumer timing already contains its native spills and local synchronization. Corrected timing cannot recover missing contention from omitted streams. Treat sensitivity to timing, traffic and measured clocks separately from the raw CUDA-event dispersion.
