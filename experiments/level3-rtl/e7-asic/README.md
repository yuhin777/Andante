# E7. ASIC Power, Performance and Area

Compare the complete [Baseline and Andante clusters](../README.md#hardware-configuration).
Both run two CSA requests at 24 Ki with four causal rows each, 64 index heads,
exact Top-512 and 16 of 64 Main heads. Native completes request A before
starting B on Baseline. The R-B kernel reuses K across two rows of a
single request. Andante Async overlaps indexing the second request with
Main on the first. Both link the same Main binary and use a 3333 ps
core period and 5000 ps memory slots.

The [Prepared-input Sparse Attention Batch Speedup](../../../doc/openbpu4/batch.md)
here is Native pair time divided by Andante Async pair time. Price the
same two complete intervals, including runtime transfers, conversions and
ID visibility waits. Preparation and Output Projection are outside both.

The [capture windows](../e13-ppa/replay/cluster/windows.py) require
`nativeA`, `nativeB` on Baseline and `scanA`, `mixed`, `attendB` on Andante.
The capture label `U` and host mode `resident` identify the same R-B run.
Use the complete measured pair in the activity ledger. The input capsule
also retains timing fields from an earlier reference run.

**Fastest Native / Andante Async** equals the primary pair ratio because
E7 has one eligible Native run. The [24 Ki software controls](../e12-kernel-performance/diagnostics.md#native-controls-for-24-ki-csa)
have no separate price here. E7 has no Andante Serial activity capture.
Do not infer its energy from E6 timings, the idle reference or the mixed
stage. Keep the 3333 ps period for E7 pricing. Use only the versioned
capsules below with this RTL.

## Prepare the inputs

Use Python 3.11+ with assertions enabled. The [driver](run.py) takes one
portable input directory. It contains the pinned workload and reference
checks, FPU, SRAM model and activity accounting tools. It contains no
previous cluster measurements to use in the comparison. The binary inputs
are local archive dependencies and are excluded from Git.

If the input directory is already available, skip packing. Otherwise run
the following from the repository root with `MAIN` pointing to the main
Andante checkout that holds the local archives. The [input list](inputs.tsv)
pins every required file. The [archive path](../README.md)
still uses `e13-ppa`. Packing reads only those files.

```bash
set -euo pipefail
e7=experiments/level3-rtl/e7-asic
python3 -B "$e7/run.py" pack "${MAIN:?Set MAIN}/experiments/level3-rtl/e13-ppa/results" "$PWD/build/e7-inputs"
```

## Run the comparison

Use the same checkout and a copy of the input directory on a reserved
64-bit Linux ASIC host. Use Bash, GNU coreutils, tar, gzip, Make, G++ with
C++17, Verilator 5 and the [pinned ORFS tools and ASAP7 libraries](../../../openbpu4/asic/technology.py).
Set `OB4_ORFS` to the absolute installation root if it differs from
`/OpenROAD-flow-scripts`. Use a new output path without spaces. Run from
the repository root.

```bash
set -euo pipefail
e7=experiments/level3-rtl/e7-asic
kit="$PWD/build/e7-inputs"
out="$PWD/build/e7"
python3 -B "$e7/run.py" check "$kit"
python3 -B "$e7/run.py" run "$kit" "$out" --jobs 1
cat "$out/summary.csv"
```

`check` compares the actual RTL files, Main binaries, input hashes and
memory service. To prepare both map configurations and the replay
sources offline, run the following command. It starts no simulation,
synthesis or STA.

```bash
python3 -B "$e7/run.py" stage "$kit" "$PWD/build/e7-check"
```

The complete run captures both programs, checks their outputs, builds and
repairs each cluster, checks timing, then replays the matching activity.
It checks SRAM accesses against RTL. Each arm uses a single `replay.v.gz`
for area, timing and gate activity. Both arms use the same generic repair
sequence. The mapper keeps the original Native implementation and sizes
the private C2 K selector. Both retain a continuously running common clock
without dedicated clock gates. Charge every flip-flop clock edge, even
when a register holds its value. Count the shared FP4 units once.

## Read the results

Use the full pair from the first post-reset host tick through the last
status read. Include setup, program loads, waits, synchronization and
drain. Preserve Total Power and Total Energy for that interval. For each
arm, park the same cluster after the pair with the clock and memory service
running. Skip 1,024 warm-up cycles and price one 175,000-cycle block after
checking stability across three successive blocks.

Follow the [Virgo active-power convention](https://people.eecs.berkeley.edu/~ysshao/assets/papers/virgo-asplos2025.pdf#page=11)
separately for each design. With power in mW and pair time in ms,

- Active Power = Total Power − Idle Power.
- Active Energy per request = Active Power × pair time / 2.
- Total Energy per request = Total Power × pair time / 2.

`summary.csv` gives all three powers, both energy measures in µJ, pair
cycles, netlist hashes, area in mm² and pre-layout timing in ps. The
model uses ASAP7 RVT TT logic and a Modified NeuroSim SRAM estimate.
It excludes routed parasitics, a complete clock tree and off-chip energy.
The stage window overlaps the pair and supports attribution only.

To regenerate the tables, point `out` at an existing evidence tree. For
each of `native/` and `andante/` the report reads `physical/summary.json`,
`physical/propagated/sta.json` and `evidence/physical.json`. Check the
archive hashes before reporting. Rebuilding the tables skips simulation,
STA and activity replay.

```bash
python3 -B "$e7/run.py" report "$out" "$PWD/build/e7-report"
```

Keep `source.json`, `inputs.tsv`, both arm directories, `analysis/` and
the [run record](../../run-record.md). Preserve failed checks and use a
new output path for a repeat.

<a id="reproduce-historical-experiments"></a>

[ASIC flow](../../../openbpu4/asic/README.md) · [Activity windows](../e13-ppa/replay/cluster/actb.md#window-definitions) · [Engineering checks and archived recipes](../e13-ppa/README.md)
