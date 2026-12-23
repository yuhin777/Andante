# OpenBPU4 on Alveo U250

Use [E8](../../experiments/level3-rtl/e8-fpga/README.md) for the paired U250 build and full-head board run.
This reference describes the individual engineering steps.

The [device build](u250/build.sh) produces two dual-core images from the
[shared manifest](../rtl/files.f). The [XRT host](host/host.cpp) drives
the [CSR interface](../README.md#u250-host-interface) with `xrt::ip`.
Build from the repository root on 64-bit Linux. Use fresh output paths
without spaces. The FPGA engineering flow runs independently of the
paper experiment tree.

## Build both devices

Use Vivado and Vitis 2023.2, the `xilinx_u250_gen3x16_xdma_4_1_202210_1`
platform, XRT 2.16 (including `xclbinutil`), Bash, GNU coreutils,
`flock`, `zip`, `unzip`, Tcl, Python 3.11 and the
[pinned Vortex source](../tools/README.md). Enable the Xilinx tool and
XRT environments. For a CPU check without vendor tools, run only the
first command. It tests the orchestration with stand-ins, the MMCM
checks and rejection of unrelated DFX verdicts.

```bash
openbpu4/fpga/u250/test.sh
export OB4_BUILD="$PWD/build/device"
openbpu4/fpga/u250/build.sh
```

The default runs Baseline followed by Andante. Set `ENABLE_FOLD=0` or `1`
to build just that arm. Both use one `openbpu4_xrt_1` and DDR[0].
Placement inside the compute unit is automatic. Keep the platform
partition and PCIe pipeline constraints. There are no per-core, L2 or
execution-unit SLR assignments.

| Arm | Placement | Physical optimization | Route |
| --- | --- | --- | --- |
| Baseline (G) | `AltSpreadLogic_high` | `RuntimeOptimized` | `AlternateCLBRouting` |
| Andante (B) | `SSI_SpreadSLLs` | `RuntimeOptimized` | `AlternateCLBRouting` |

For the [synchronous L2 Tag bank](../../doc/openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#tag-port-and-installation),
check that memory inference preserves the registered output on writes and
idle cycles. Qualify timing and board behavior for the actual RTL in each
image. Results from earlier Tag implementations apply only to those images.

**Clock domains.** The actual CU uses the Clocking Wizard MMCM (100 MHz
reference × 8 / 20 = 40 MHz, 25 ns). The [link check](u250/clock.py)
inspects reset, wiring and generated IP. The [checkpoint checks](u250/platform.tcl)
confirm the propagated CU clock, the 20 ns shell control clock, the
4 ns PCIe clock and the platform clocks. XCLBIN topology entries for
300 and 500 MHz describe scalable platform clocks. The [standalone
50 MHz OOC constraint](u250/ooc_50mhz.xdc) only estimates isolated
synthesis timing. It is excluded from the linked build. The
[synthesis XDC](u250/synth.xdc) selects Block RAM.

Each optional flag runs **one stage** in the same absolute output
directory under `$OB4_BUILD/u250/{native,andante}`. Use the same source
revision, tools and platform throughout. The two arms in one build root must match on the
RTL manifest, every listed source, generated FPU, FPU recipe and build
scripts. Preserve `sources.sha256` and `scripts.sha256` with each arm.
Start a fresh build root after
a failure or input change. A stale file, missing verdict or incompatible
platform must be investigated before continuing.

| Flag | Output and checks |
| --- | --- |
| `--package-only` | Package a user-managed XO and XML with the corresponding hardware parameters. |
| `--link` | Configure Vitis, validate the CU clock and produce the optimized DCP and locked platform. |
| `--route` | Place, optimize and route. Record partition pins, clock coverage on both cores, routed timing, Query RAM paths on Andante, DRC, bus skew and CDC. |
| `--verify` | Run full `pr_verify` against the locked shell, require a positive verdict for this exact pair and [check reports](u250/audit.py). |
| `--image` | Reuse the verified routed DCP. Match the imported DCP, partial bitstream, kernel arguments, interface UUID, connectivity and clock metadata. |

Only use `openbpu4.xclbin` with its completed `image.json` and
`image.sha256` from the same trusted build. Keep the logs and manifests.
Review `route/routed-cdc.rpt` and timing exceptions for each new build.
The checker rejects critical CU and unclassified critical crossings.
Recognized platform shell, throttling and calibration paths still require
engineering review. Passing these checks does not establish board
correctness. Building never programs a device.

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

The paired diagnostic above uses two independent requests. For full-head
streams use `openbpu4/fpga/host/build.sh OUT --stream FAMILY INPUT`
with `FAMILY` set to `csa`, `token` or `fp8` and the generated `layout.h`
in `INPUT`. This builds the same host and runs `--check` for both modes.
The stream path accepts one, two or six requests within a single 4 GiB
address window. It transfers bounded chunks and allows two billion
cycles per launch. The [E8 procedure](../../experiments/level3-rtl/e8-fpga/README.md)
defines the fixtures and matched measurement boundaries.

## Run on a reserved board

These commands **program the selected U250**. Confirm exclusive access
and idle status with the site operator or scheduler first. Set `BDF` to
the canonical user-function PCI address and `SHARED_LOCK` to the existing
shared lock path for that board. The [launcher](host/run.sh) checks the
fixture, takes the advisory lock, checks the shell and DDR calibration
with `xbutil`, and validates the image record. The host also checks the
interface UUID, memory bank and idle `kdsstat`. These checks cannot
detect every other user. Do not reset a shared card.

```bash
set -euo pipefail
export SHARED_LOCK
board="$work/host/board"
device="$OB4_BUILD/u250"
openbpu4/fpga/host/run.sh native "$board" "$work/input" "$work/native" "$BDF" "$device/native"
openbpu4/fpga/host/run.sh mixed "$board" "$work/input" "$work/mixed" "$BDF" "$device/andante"
```

The output directory must be new. Keep `board.log`, `platform.txt`,
`image.json`, `raw/output.bin` and `output.sha256`. The launch table and
watchdog below apply to the paired diagnostic only.

| Mode | Hardware | Ordered launches | CTAs per core |
| --- | --- | --- | --- |
| `native` | Baseline | nativeA, nativeB | 2 |
| `mixed` | Folded | scanA, mixed, attendB | 1 |
| `serial` | Folded | scanA, attendA, scanB, attendB | 1 |

The host uploads both requests once, loads a 32 KiB program per launch
and keeps DDR live across launches. Only Folded hardware receives scan
row writes. Each scan or mixed launch sets four rows. Attention-only
launches clear this field. The device timeout is 80 million core cycles
per launch. The host waits for done and idle before reusing buffers,
including after faults. A stalled AXI drain can therefore block polling.

The host checks error state, drain, CTA releases and engine status before
reading DDR. It writes `raw/output.bin` under the launch directory and
compares every byte against an independently assembled image. CSA uses
per-request expected output, LSE and dense source rows for scores or IDs.
The dots3 fixture supplies a combined attention image and compact scores
or IDs in `expected/`. Only the active output and selected scratch spans
may differ from the original input. Check process exit status and the
final PASS line. A failing comparison also leaves a diagnostic dump.

The board cannot expose the simulator's intermediate dots, register writes,
SMEM-only Baseline IDs or execution traces. Use [simulation](../sim/README.md)
for those checks. Host transfer time, polling time and device elapsed cycles
are separate observations. Board DDR service differs from the controlled
simulation service.
