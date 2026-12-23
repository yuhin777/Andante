# E8. FPGA Implementation and Performance

Use one [Baseline and Andante](../README.md#hardware-configuration) image
pair on the same U250. Both use two cores, a 40 MHz compute unit, one AXI
port and DDR bank 0. Each profile uses all index and Main heads.

For the three-way comparison, use the [single-command experiment](../e12-kernel-performance/stream/one/README.md)
uses the same two hardware images and a separate software preparation and
report. It exposes a single final completion for each of the three arms.
Native and Andante Serial synchronize the two cores between requests.
Andante Async overlaps the next scan with Main on each core. Native
passes ordered IDs locally. Both Andante paths publish them through DDR.

### Multi-command control

By default, for six independent requests, the [XRT host](../../../openbpu4/fpga/host/host.cpp)
uses the following launch sequences. It waits for completion and checks
drain and status after every launch.

| Schedule | Host mode | Launches | Request order |
| --- | --- | ---: | --- |
| Native | `native` | 6 | Complete indexing and Main for one request before starting the next. |
| Andante Serial | `serial` | 12 | Alternate a scan and a separate Main for each request. |
| Andante Async | `mixed` | 7 | Scan A, run five mixed launches, then finish Main F. |

Native keeps each selected list on chip for Main. Both cores and the
helper warps work within a request. Only Andante Async overlaps different
requests. The short correctness cases use their own request counts.

## Build and prepare without a board

Use 64-bit Linux, Bash, Python 3.11+, GNU coreutils, patch, Git, tar,
G++ with C++17, Verilator 5, zip, unzip, flock and a bare-metal RV64
toolchain. Set `CROSS_COMPILE` for a different prefix. Enable Vivado and
Vitis 2023.2, XRT 2.16 including `xclbinutil` and the
`xilinx_u250_gen3x16_xdma_4_1_202210_1` platform. The [device build](../../../openbpu4/fpga/README.md#build-both-devices)
accepts a local `VORTEX_SOURCE` checkout. Use new output paths without
spaces and run from the repository root. When exporting only part of the
tree, include [the integer reference](../../../openbpu4/test/folded/score/arithmetic.h)
alongside the kernel references. The token fixture compiles the dots3
oracle even for a one-request Kimi check. Verify the header against the
source revision before preparing inputs.

```bash
set -euo pipefail
e8=experiments/level3-rtl/e8-fpga
device="$PWD/build/e8-device"
inputs="$PWD/build/e8-inputs"
python3 -B "$e8/run.py" build "$device"
cat "$device/implementation.csv"
python3 -B "$e8/run.py" prepare "$inputs" --jobs 1
one="$PWD/build/e8-one"
python3 -B "$e8/one.py" "$inputs" "$one" --jobs 1
```

The [driver](run.py) prepares three short correctness cases, then seven
[profiles](../e14-fpga/stream/README.md) at 128, 256 and 512 Ki with six independent
requests each. It builds one checked input and XRT host per case for both
images. Allow at least 24 GiB of host RAM for large cases and space for
the fixtures, three full readbacks per case and build products. To prepare
only one case, append `--case csa-128` to the preparation command.
Pass the same `--case` to [one.py](one.py). Use `prepare --help` for all
case names. Keep the original fixtures immutable. The new directory must
be on the same filesystem because the single-command programs reuse the
fixture files via hard links.

## Run on a reserved board

Review each build's `route/routed-cdc.rpt`, timing exceptions and locked
shell verification. Confirm exclusive access to an idle board. Set `BDF`
to its canonical user-function PCI address and `SHARED_LOCK` to the
absolute path of the existing site lock file or directory. Use the same
inode as the other board users so that the launcher's exclusive, nonblocking
`flock` detects a concurrent reservation. Only the following step
**programs the device**. It uses the [guarded XRT launcher](../../../openbpu4/fpga/host/run.sh)
for each image and stops on a failed check.

```bash
export BDF SHARED_LOCK
out="$PWD/build/e8-board"
OB4_ONE=1 python3 -B "$e8/run.py" board "$device" "$one" "$out"
cat "$out/summary.csv"
```

To reproduce the multi-command control separately, unset `OB4_ONE`, pass
`"$inputs"` instead of `"$one"` and use a fresh output directory. Keep
the launch policies separate when comparing the three arms.

## Read the results

- `implementation.csv` reports shell-inclusive LUTs, registers, BRAM
  tiles, URAM and DSPs, plus routed compute-unit setup and hold slack.
  Match the image UUID to the board run.
- [Prepared-input Sparse Attention Batch Speedup](../../../doc/openbpu4/batch.md)
  uses `command_s` from the initial idle check through program upload and
  status checks on the final drained command. This covers the Indexer,
  Top-K, ID writeback and visibility waits, Mapping, KV Gather, Sparse
  Attention, program loads, runtime movement and conversion, polling,
  synchronization, contention, fill and drain. Exclude Preparation, Output
  Projection, device initialization, bulk input upload and final readback.
- In `summary.csv`, `batch_ms` converts command seconds to milliseconds.
  Each `batch_speedup` divides Native command time by that row's time.
  The Serial row reports `native_over_serial` for the dedicated path.
  The Async row reports `serial_over_async` for scheduling on the same
  image, including changes in CTA count and synchronization, and
  `native_over_async` for the overall gain. The same ratio also gives
  **Fastest Native / Andante Async** because each case runs one Native
  schedule. Match the profile, length, request count, inputs and images.
  Keep CU cycles, historical interior rates and transfer-inclusive times
  as separate diagnostics. One external completion provides no
  per-request rate. Historical interior rates omit fill and drain.
- Keep all three logs, readbacks, manifests and `comparison.json` with the
  [run record](../../run-record.md). Use the [offline checks](../e14-fpga/stream/README.md#compare)
  to recheck each case. Validate each complete readback against its oracle.
  Serial and Async must agree byte for byte. Native uses different scratch.

Recompute one case without opening the board, using a new output directory.

```bash
python3 -B "$e8/run.py" report "$out/csa-128" "$PWD/build/e8-rechecked"
```

For a historical Native/Async pair, pass the directory containing
`native/` and `mixed/` and append `--pair-fixture path/to/fixture.json`.
This checks logs and manifests without rereading full DDR images and
leaves both Serial ratios empty. Verify the original archive hashes and
readback checks before citing such a pair.

Report board power only with a measurement tied to the same images,
workload and interval. This driver collects no power samples. Keep
earlier deployments tied to their original images and kernel revisions.
The [release archive](../../../doc/openbpu4/releases.md) preserves the
previous build scripts and host patches.
