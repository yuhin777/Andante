# OpenBPU4 on Alveo U250

The [U250 build](u250/build.sh) packages the production XRT wrapper.
The [host](host/host.cpp) uses `xrt::ip` and the [shell register map](u250/registers.h).
Its transport derives from the E14 host at `e89ae26`. It accepts newly
prepared [OpenBPU4 inputs](../sim/README.md) and checks the full DDR image
without an experiment checkout or historical result bundle.

## Prepare the host and input

Run from the repository root. Source the XRT environment on the host.
The build uses C++17 and `XILINX_XRT` (default `/opt/xilinx/xrt`).
Input generation needs the [RISC-V tools](../kernels/README.md).
Freeze one input directory per comparison and reuse it unchanged across
all arms. In particular, the dots3 normal distribution can differ between
libstdc++ and libc++ even with the same seed. Copy the whole prepared
directory when switching hosts. Use a fresh output directory per run.

```sh
work=$(mktemp -d)
profile=csa24
openbpu4/sim/build-inputs.sh "$work/input" "$profile"
openbpu4/fpga/host/build.sh "$work/host" "$profile"
"$work/host/board" --help
```

Use the same profile in both commands. `csa24` (default) and `csa24x32`
allocate two 16 MiB arenas. `csa88` and `dots3` allocate two 32 MiB arenas.
Use the normal DDR score layout. Resident SMEM scores require the
simulator's internal score probes and are outside this host's contract.

Before opening a device, the host reads all seven programs and verifies
that the five consumers share the exact linked Main bytes, matching the
standalone sections and IRAM padding. Keep the full set even when
launching only one arm.

The following CPU check needs prepared inputs and a C++17 compiler.
It exercises register handshakes with a mock, checks launch order, compares
the serial and mixed oracles, and rejects mismatched programs, wrong capabilities, failed
launches, incomplete drain, stale inputs and corrupted readback.

```sh
openbpu4/fpga/host/test.sh "$profile" "$work/input" "$work/check"
```

## Package and link

On the build machine, enable Vivado and Vitis with the
`xilinx_u250_gen3x16_xdma_4_1_202210_1` platform installed.

```sh
export OB4_BUILD="$work/device"
ENABLE_FOLD=0 openbpu4/fpga/u250/build.sh
ENABLE_FOLD=1 openbpu4/fpga/u250/build.sh
```

Use `--package-only` to stop after generating the XO. The two link jobs
target a single `openbpu4_xrt_1` unit connected to DDR[0]. The requested
50 MHz board clock is a build setting. Check timing reports before making
a frequency claim.

## Run on a reserved board

The following commands program the selected device. Set `BDF` to the
canonical PCI address of the reserved U250 user function. The host expects
the XRT 2.16 user PF, the U250 shell and an idle `kdsstat`. These checks
cannot establish a reservation. Use a distinct output directory per arm.

```sh
board="$work/host/board"
"$board" native "$work/input" "$work/native" "$BDF" "$OB4_BUILD/u250_ip/openbpu4.xclbin"
"$board" mixed "$work/input" "$work/mixed" "$BDF" "$OB4_BUILD/folded/u250_ip/openbpu4.xclbin"
```

| Mode | Hardware | Ordered launches | CTAs per core |
| --- | --- | --- | --- |
| `native` | Native | nativeA, nativeB | 2 |
| `mixed` | Folded | scanA, mixed, attendB | 1 |
| `serial` | Folded | scanA, attendA, scanB, attendB | 1 |

The host uploads both requests once, loads a 32 KiB program per launch
and keeps DDR live across launches. Only Folded hardware receives scan
row writes. Each scan or mixed launch sets four rows. Attention-only
launches clear this field. The device timeout is 80 million core cycles
per launch. The host waits for done and idle before reusing buffers,
including after faults. A stalled AXI drain can therefore block polling.

The host checks error state, drain, CTA releases and engine status before
reading DDR. It writes `output.bin` in the new output directory and
compares every byte against an independently assembled image. CSA uses
per-request expected output, LSE and dense source rows for scores or IDs.
The dots3 fixture supplies a combined attention image and compact scores
or IDs in `expected/`. Only the active output and selected scratch spans
may differ from the original input. Check process exit status and the
final PASS line. A failing comparison also leaves a diagnostic dump.

The board cannot expose the simulator's intermediate dots, register writes,
SMEM-only Native IDs or execution traces. Use [simulation](../sim/README.md)
for those checks. Host transfer time, polling time and device elapsed cycles
are separate observations. Board DDR service differs from the controlled
simulation service.
