# E6. Verilator Kernel Performance

[Baseline and Andante](../README.md#hardware-configuration) process six
independent CSA requests at 18 Ki. Each request has four causal rows, all
64 index heads, exact Top-512 and 16 of 64 Main heads. The simulated core
clock is 300 MHz. Both builds use the same 5 ns service slots for 64 B transfers.

## Run the comparison

Use 64-bit Linux, Bash, Python 3.11+, GNU coreutils, Make, patch, Git,
G++ with C++17, Verilator 5 and a bare-metal RV64 toolchain.
Set `CROSS_COMPILE` if the prefix differs from `riscv64-unknown-elf-`.
The [FPU builder](../../../openbpu4/tools/prepare-fpu.sh) uses a local
`VORTEX_SOURCE` checkout or fetches its pinned version. Run from the
repository root with a new output directory on a reserved host.

```bash
set -euo pipefail
e6=experiments/level3-rtl/e6-verilator
out="$PWD/build/e6"
JOBS=1 python3 -B "$e6/run.py" run "$out"
cat "$out/summary.csv"
```

The [driver](run.py) builds both images, generates one fixture, audits
the linked programs and executes all three schedules from configuration
to final status. Native runs one Baseline launch per request and waits for its
Main to finish before starting the next request. Its R-B kernel reuses K
across two rows of the same request on each core and keeps scores and
IDs local. Andante Serial uses the same request order with separate scan
and Main launches. Andante Async overlaps Main with indexing the next
request. The three schedules take six, twelve and seven launches,
respectively.

The [stream checks](../e12-kernel-performance/stream/README.md#interpreting-the-evidence) validate
launch order, ID publication, arithmetic and outputs. The driver also
reconstructs both final DDR images from the captured page changes.

## Read the results

Use [Prepared-input Sparse Attention Batch Speedup](../../../doc/openbpu4/batch.md)
for the six requests together. The clock starts at tick zero, includes
configuration and every launch, and stops after the last global status
read. Count the Indexer, Top-K, ID writes, handoff and visibility waits,
Mapping, KV Gather and Sparse Attention. Include program loads, runtime
transfers and conversions, synchronization, contention, fill and drain.
Exclude Preparation, Output Projection and simulator wall time.

`summary.csv` gives `batch_cycles` and `batch_ms` at 300 MHz. Each
`batch_speedup` divides the complete Native batch time by that row's
batch time. The Andante Serial row gives `native_over_serial` for the
dedicated path. The Async row gives
`serial_over_async` for scheduling on the same hardware and
`native_over_async` for the overall gain. Historical pairs leave the
Serial comparisons empty. Preserve first completion and interior rates in
`metrics.json` as diagnostics. Use the full six-request interval for all ratios.

For **Fastest Native / Andante Async**, the same `native_over_async`
applies here. The driver requires R-B and runs one Native schedule.
The [alternative U kernel](../e12-kernel-performance/stream/README.md#physical-and-software-controls)
and [24 Ki controls](../e12-kernel-performance/diagnostics.md#native-controls-for-24-ki-csa)
test software choices. They supply no additional Native timing in this
18 Ki comparison.

Check the same linked Main and numerical oracle for all schedules.
Compare the two Andante readbacks byte for byte. Native scratch differs,
so reconstruct Native and Async independently.

Retain `source.json`, the build log, `case/`, `pages.gz`, `ddr.json`,
`metrics.json` and the [run record](../../run-record.md). To recheck
an existing six-request evidence directory without rebuilding, run

```bash
python3 -B "$e6/run.py" report "$out/case/evidence" "$out/rechecked" --pages "$out/pages.gz"
```

For an archive with just the logs, linked images and hashes, omit
`--pages`. This checks the evidence without reconstructing DDR.

<a id="experimental-csa-schedules"></a>

[Finite diagnostics and earlier schedules](../e12-kernel-performance/README.md) use the original
`run.sh` and retain their own clocks, launch boundaries and kernel options.
