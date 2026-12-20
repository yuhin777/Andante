# E8. FPGA Implementation and Performance

Use one [Baseline and Andante](../README.md#hardware-configuration) image
pair on the same U250. Both use two cores, a 40 MHz compute unit, one AXI
port and DDR bank 0. Each profile uses all index and Main heads.

## Build and prepare without a board

Use 64-bit Linux, Bash, Python 3.11+, GNU coreutils, patch, Git, tar,
G++ with C++17, Verilator 5, zip, unzip, flock and a bare-metal RV64
toolchain. Set `CROSS_COMPILE` for a different prefix. Enable Vivado and
Vitis 2023.2, XRT 2.16 including `xclbinutil` and the
`xilinx_u250_gen3x16_xdma_4_1_202210_1` platform. The [device build](../../../openbpu4/fpga/README.md#build-both-devices)
accepts a local `VORTEX_SOURCE` checkout. Use new output paths without
spaces and run from the repository root.

```bash
set -euo pipefail
e8=experiments/level3-rtl/e8-fpga
device="$PWD/build/e8-device"
inputs="$PWD/build/e8-inputs"
python3 -B "$e8/run.py" build "$device"
cat "$device/implementation.csv"
python3 -B "$e8/run.py" prepare "$inputs" --jobs 1
```

The [driver](run.py) prepares three short correctness cases, then seven
[profiles](../e14-fpga/stream/README.md) at 128, 256 and 512 Ki with six independent
requests each. It builds one checked input and XRT host per case for both
images. Allow at least 24 GiB of host RAM for large cases and space for
the fixtures, three full readbacks per case and build products. To prepare
only one case, append `--case csa-128` to the preparation command.
Use `prepare --help` for all case names.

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
python3 -B "$e8/run.py" board "$device" "$inputs" "$out"
cat "$out/summary.csv"
```

## Read the results

- `implementation.csv` reports shell-inclusive LUTs, registers, BRAM
  tiles, URAM and DSPs, plus routed compute-unit setup and hold slack.
  Match the image UUID to the board run.
- `summary.csv` compares Native, Andante Serial and Andante Async.
  Use `command_s` from immediately before the first launch through
  status checks on the last drained command. It includes program uploads,
  launch and polling, synchronization, fill and drain. Prepared inputs are
  already resident. Initial bulk upload, final readback and setup are
  excluded. Report the transfer-inclusive interval separately.
- Both Andante modes run the same image. Serial alternates scan and
  attention for each request. Async pairs the preceding attention with
  the next scan. Divide Native time by each Andante time, and Serial by
  Async for the scheduling contribution. Include changes in launch count
  and cache resets. Never substitute an interior rate for a batch ratio.
- Keep all three logs, readbacks, manifests and `comparison.json` with the
  [run record](../../run-record.md). Use the [offline checks](../e14-fpga/stream/README.md#compare)
  to recheck each case. This experiment covers only the sparse path.

Report board power only with a measurement tied to the same images,
workload and interval. This driver collects no power samples. Keep
earlier deployments tied to their original images and kernel revisions.
The [release archive](../../../doc/openbpu4/releases.md) preserves the
previous build scripts and host patches.
