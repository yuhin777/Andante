# C12 P0 activity checks

The C12 H16 experiment exercises only the first Main cohort. Its finite two-request window can validate clocks, service, activity files and diagnostic cost ownership. [The experiment contract](../../../../../doc/andante-openbpu4/experiments.md) excludes completed-row throughput and E13 power on partial heads. Every generated binding stays ineligible for power. The future Tcl template stops before reading a design.

## Inputs and commands

Use Python 3.11+ with bytecode writes disabled. Run from this directory. Set `E13` to the absolute main-checkout `experiments/level3-rtl/e13-ppa/results` path. Use an unused directory for each output.

```sh
R="$E13/20261215-v2-p0-activity"
mkdir -p "$R/bindings"
for arm in native andante
do
    python3 -B bind.py "$E13" "$R/bindings/$arm" "$arm" || exit 1
done
python3 -B test_power.py "$E13" "$R/bindings"
python3 -B probe.py --prepare-only --output "$R/probe-fixtures"
```

The local steps run no EDA. The binding processes one uncompressed cluster graph at a time in temporary storage. It verifies the inventory and final graph intervention, regenerates each charged netlist with the sealed reversible patch, indexes actual post-repair drivers, and verifies physical bank membership. It retains input-only and full selected-pin SAIFs separately. They represent alternative scopes for the same samples. Never import both.

Use one reserved, managed 5080 diagnostic job with just `probe.py`, `activity.py` and `monitor.lib` in its input directory. The Python entry point runs only the synthetic reader cases, sequentially, with a pinned OpenSTA executable. Return the entire `reports` directory.

```sh
python3 -B probe.py --output reports
```

After fetching both 3333 ps timing jobs and producing their JSON audits with [c12_point_audit.py](../c12_point_audit.py), set `READER` to the fetched directory containing `reader.json`.

```sh
python3 -B test_power.py "$E13" "$R/bindings" --timing native andante --reader "$READER"
python3 -B eligibility.py "$E13" "$R/bindings" "$READER" "$R/checks"
```

The final command recomputes the reader measurements from raw reports, both timing audits and both post-repair pin maps. It requires byte equality of every binding artifact. It ties the clock and area to the same final graph as the activity, retaining both common and arm-specific evidence. The old map stamp, old timing screen and external opportunity interval are independent of the effective core period.

The profile depends on existing sealed archives. Missing evidence is an error. Updating the profile requires independent source, workload and graph review.

| Archive relative to E13 results | Purpose |
|---|---|
| `20261214-v2-ppa-method/pair.json` | Hardware, bench, ordered sources, Main, replay, oracle, scope, tool and graph inventory |
| `20261214-v2-c12-integration` | Original cluster reports, sealed cluster-c12 helpers and prices, driver-followup release and rollback inputs |
| `20261214-v2-physical-preflight` | Historical 5 ns writer and energy controls, physical driver and hierarchy helpers |
| `20261214-v2-timing-closure/t3-andante-map-a/work/SEQ.lib` | Clock pin capacitance table under the exact C12 Liberty digest |
| `20261215-v2-p0-300mhz` | Both ob4-p0-300 timing stages, raw reports and Native and Andante JSONs |
| Sibling E12 results | Original ob4-v2-csa88-1214a and ob4-v2-c12-3333ps-ict32-1214a input histories |

## Validation boundary

* Two-state pre-edge histories cover configuration through final status, including invalid or held buses. Initial host reset is outside the interval. The actual core clock is ideal with a specified slew. Validate period, rising and falling edges, unit report and path clocks independently. The external slot remains 5000 ps. An opportunity is not one sample.
* Durations and dwell use integer picoseconds. Density is TC × 10¹² / duration_ps. Duty is ones / ticks. The synthetic receiver exposes density via its single output load, using ½ CV² per transition. Its conditional leakage exposes duty. The synthetic library has no role in the ASIC estimate. A failed long-token test blocks the reader.
* Each pin in `pins.tsv` records the observed source, transform and both terminal states. A named inverter output and its upstream complemented QN are distinct pins sharing one observation. Count source bits once. SMEM and TMEM read aliases follow the packed bank-major, descending-word contract. The remaining roles, absent observations, propagation and default activity require independent coverage. Direct matches do not establish energy accuracy.
* Timing-only RAMs receive no internal Liberty power. Bank component costs charge captures, reads, writes and standby once per removed bank. The ungated increment and scorer wiring are separate sensitivities. Retained logic, tags, queues and RF remain in the mapped graph. External ideal clock pin energy would use C_fF × 0.70² × ticks / 1000 pJ exactly once. The clock tree, extracted data wires, DDR and host have no measured owner here. Resolve group versus instance sums and validate dominant blocks on held-out samples before a separately reviewed full-head experiment.

## Bounded captures

For a future replay, use a fresh two-state sampler at each chosen pre-edge boundary. Retain the same complete TSV schema and probe order with local sample indices starting at zero. Record the absolute start and sample count, and keep replay provenance and raw vectors for gate comparisons. The original whole-window summary supplies only its own first and last states. It cannot create intermediate histories.

Provide a JSON list of contiguous intervals in order. Each entry has `file` (gzip TSV relative to the manifest), `sha256`, `start`, `ticks`, `core_ps` and `slot_ps`. The checker requires full coverage and exact equality to every selected pin's full-window history. It charges the previous last to current first transition to the receiving interval exactly once. Equality of aggregates verifies bookkeeping only. Held-out gate vectors still require capture.

```sh
python3 -B segments.py "$E13" "$R/bindings" "$MANIFEST" "$R/bounded-native" native
```

## Bounded power accounting

After validating the installed reader, compare its flat nine-digit instance reports and exact monitor ownership against every group and the Total row.

```sh
python3 -B reconcile.py "$READER" "$E13/20261214-v2-physical-preflight"
python3 -B test_reconcile.py "$READER" "$E13/20261214-v2-physical-preflight"
```

The negative controls require the archived group/Total discrepancies to be detected. Summation uses separate compensated totals for internal, switching and leakage power. Preserve negative values where the library permits them. The diagnostic tolerance covers printing and aggregation on this small monitor only. For a real block require its complete independent instance inventory, unambiguous group classification, the executed graph and activity certificate, and the same units. Keep partial blocks ineligible for whole-chip power. Missing owners and unreconciled group sums must be investigated before any energy claim.
