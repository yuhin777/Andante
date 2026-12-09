# OpenBPU4 baseline RTL

[RTL sources](../../../rtl/openbpu4/baseline/) · [ISA](../../../doc/openbpu4/supported_instructions.md) · [Module contracts](../../../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md) · [Regression](../../../test/openbpu4_baseline/run.sh)

The same `openbpu4_core_top` implements every core. Set `HART_ID` to its
cluster index and `DOT_P` to the number of paired wide and FP4 dot units.
The cluster broadcasts the 32 KiB I-RAM image and shares L2 and one 512-bit
AXI4 master. Each core has its own scheduler, register files, L1D, 64 KiB
SMEM, 64 KiB TMEM, barriers, DXA, commit tracker and MMA engine.

| Build | Entry point | Cores | `DOT_P` | L2 |
| --- | --- | ---: | ---: | ---: |
| Single-core verification | `openbpu4_cluster_top` | 1 | 4 | 256 KiB |
| `OpenBPU4SimConfig` | `openbpu4_cluster_top` | 4 | 4 | 256 KiB |
| `OpenBPU4FPGAConfig` | `openbpu4_xrt` → `openbpu4_u250_wrapper` | 2 | 2 | 128 KiB |

## Build and run

Use a case-sensitive checkout on the RTX 5080. Install Git, GNU patch,
Verilator 5, a C++17 compiler, Python 3.11 or later, GNU Make and a bare-metal RV64IMAFD
toolchain with Zicsr. Run from the repository root.

```sh
test/openbpu4_baseline/run.sh all
```

| Target | Coverage |
| --- | --- |
| `lint` | Elaborate and lint the core, four-core cluster and two-core XRT top with Verilator assertions enabled. |
| `unit` | Control, SMEM, DXA, caches, AXI stalls, atomics, scalar FP and both dot widths. Includes blocked FP writeback, delayed D acknowledgments, partial old-C responses and window stalls. |
| `fp-diff` | Optional Linux x86-64 differential test against Berkeley SoftFloat. Run separately from `all`. |
| `single` | Run the one-core profile through the cluster pins. |
| `sim` | Run the four-core profile. |
| `fpga` | Run the two-core profile and the AXI4-Lite/preload test. |
| `u250` | Test the XRT pin adapter, stalled and consecutive CSR reads, launch rejection, preload, timeout, completion status and restart. |

For a separate synthesis check, run [`test/openbpu4_baseline/synth.sh`](../../../test/openbpu4_baseline/synth.sh)
with the `openroad/orfs:latest` Docker image. It elaborates both cluster
profiles and imports the complete XRT hierarchy into Yosys before process
lowering. It maps `openbpu4_iram`, `openbpu4_tc_commit_tracker`,
`openbpu4_counters`, `openbpu4_l1d_cache`, `openbpu4_l2_cache`,
`openbpu4_simt_core`, `openbpu4_cmd_router`, `openbpu4_tmem_fabric` and
`openbpu4_smem_fabric` for UltraScale+ (`xcup`), runs `check -assert` and
prints cell and RAM (`RAMB*`/`RAM*`) usage summaries. Pass `fpu` to keep the
elaboration and hierarchy checks and map only `openbpu4_simt_fpu`. Use the Vitis build
(with `u250/synth.xdc` applying `RAM_STYLE BLOCK` on `blackwell_banked_sram`
for Vivado BRAM inference) for whole-device results.

Each profile runs fault injection and recovery, an [eight-warp CTA followed
by a fresh one-warp CTA](../../../test/openbpu4_baseline/smoke/smoke.S) and
both [M3 cases](msa/README.md) with shared and independent pools. The driver
applies AXI backpressure, returns reads out of order, checks per-core counters
and compares all 16 MiB of DDR against the oracle, including untouched bytes.
The smoke kernel checks single- and double-precision results and exception
flags for fused subtraction, overflow, underflow, exact subnormal products
and comparisons with quiet and signaling NaNs. The cluster driver checks
that a standard fence invalidates only the issuing core's private cache.
It only uses the public cluster ports. Pass `+trace` to a built driver to
trace instructions on core 0, for example

```sh
out=build/openbpu4-baseline
"$out/core1/Vopenbpu4_cluster_top" smoke "$out/images1/smoke" "$out/debug.bin" +trace
```

`JOBS` sets build parallelism. `OB4_BUILD` selects the output directory.
`CROSS_COMPILE` defaults to `riscv64-unknown-elf-`. The [32-lane prototype](../README.md)
has a separate file list and incompatible command encodings.

## Scalar floating point

[prepare-fpu.sh](prepare-fpu.sh) reads Vortex v3.0 commit
`7fe19369587c087f902c3e2bc2add612aa910a95` from `VORTEX_SOURCE` (default
`build/vortex`, cloned if absent). It exports the pinned sources into a private
directory, leaving any RV32 configuration and local changes untouched. It sets
`XLEN=FLEN=64` and selects the eight-lane [Vortex STD backend](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/fpu/VX_fpu_std.sv)
for simulation and synthesis. The mantissa multiplies allow DSP inference.
Subnormal arithmetic and all five RISC-V rounding modes remain enabled.

The [integration patch](vortex-fpu.patch) fixes FMA alignment with zero and
subnormal addends, tininess after rounding, the square-root remainder sign,
single-precision division carry, narrowing overflow and integer saturation. It also disambiguates
library macros, tree nodes and index widths for Verilator. The build regenerates
`VortexFPU.sv` when the script or patch changes. Compile this file before
[files.f](../../../rtl/openbpu4/baseline/files.f) so the Vortex packages are visible.

Run `test/openbpu4_baseline/run.sh fp-diff` for directed and seeded random
comparisons of FP32 and FP64 results and active-lane flags. It builds Vortex's
pinned SoftFloat revision with `SPECIALIZE_TYPE=RISCV` in a private directory.
It uses the Vortex submodule if initialized and otherwise clones SoftFloat.
Set `SOFTFLOAT_SOURCE` to use another local Git checkout containing that commit.

## Execution model

- Eight warps of eight lanes share a round-robin scheduler and synchronous
  fetch. Each warp has one PC. Use uniform control flow and `SIMTMASK` for
  predication. The first active lane supplies branch and CSR operands.
  Explicit mask writes can restore a zero mask. Each allocated warp must set
  up its own registers, including the stack pointer, before reading them.
- Each core has one eight-lane `VX_fpu_std`. The adapter holds one warp request
  through acceptance, checks single-precision NaN boxes except on raw moves
  and holds the result and active-lane flags through writeback stalls. The
  warp's `fcsr` accrues flags on acceptance by the writeback unit. Other warps
  can issue non-FP instructions while the FPU is busy.
- Loads retain the owner and remaining lane set per aperture. Use naturally
  aligned scalar accesses. A misalignment raises the LSU fault.
- Commands retire in order within a warp. A waiter remembers the response
  and wake independently. Window scoreboards allow other registers to proceed
  while preventing RAW and WAW conflicts. The last `END_WARP` waits for local
  drain. Warp 0 resumes after its own `END_WARP`.
- The RV64A path drains ordinary accesses, flushes private caches, serializes
  ownership across cores and services lanes in ascending order. Ordinary
  stores can conservatively invalidate LR reservations. RV64 `FENCE` and
  `FENCE.I` pause the issuing core, drain its memory requests through write
  acknowledgment and invalidate its L1D. Instruction memory is immutable
  during execution. The custom SMEM and GMEM fences also remain core-local.
  Use disjoint writable regions across cores.
- Fetch begins at `0x80000000`. The completion PC is `0x80004000`.
  I-RAM is instruction-only. SMEM starts at `0x08000000` and logical DDR
  starts at `0x100000000`. The cluster adds the offset within DDR to the
  host-provided data buffer address. Any failing active lane cancels the
  whole access before either memory request is presented.

## U250 host interface

[Build the kernel](u250/build.sh) with Vivado and Vitis for
`xilinx_u250_gen3x16_xdma_4_1_202210_1`. The [IP packaging script](u250/package.tcl)
uses the [user-managed kernel protocol](https://docs.amd.com/r/en-US/ug1702-vitis-accelerated-reference/package_xo-Command)
and associates both [buffer pointers with the memory master](https://docs.amd.com/r/2024.2-English/Vitis-Tutorials-Vitis-Hardware-Acceleration/4-Associate-AXI-Master-Port-to-Pointer-Argument-and-Set-Data-Width).
The link requests 50 MHz, connects the master to `DDR[0]` and places L2 in
SLR0. Verify timing and utilization in the linked design before board use.

Use `xrt::ip` to access the 32-bit AXI4-Lite registers. For 64-bit registers,
write the low word at the listed byte offset and the high word at offset + 4.
Allocate 64-byte-aligned buffers in DDR[0], synchronize both to the device,
write configuration while idle and write one to control bit 0. Poll bit 1.
A new accepted launch clears the previous result. Read the fault before
copying data back. Discard output after any fault, even when the bus drained.
The read channel samples a register on the address handshake and holds the
response until accepted. It accepts the next address on the cycle after the
response handshake, allowing one read every two cycles with no stalls.

| Offset | Value |
| --- | --- |
| `0x00` | Start [0], done [1], idle [2], ready [3] |
| `0x10`, `0x18` | Code and data device addresses, 64 bits each |
| `0x20` | DDR bytes, 64 bits, a multiple of 64 from 16 MiB to 4 GiB |
| `0x28`, `0x30` | CTA target per core (32 bits) and cycle limit (64 bits). Zero disables each check. |
| `0x38`, `0x40` | [First fault](../../../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) [3:0], core [8], and 64-bit address |
| `0x3c` | Core idle [1:0], L1D drained [9:8], L2 drained [16], preload drained [17] |
| `0x48` | Execution cycles through drain, 64 bits |
| `0x50..0x5c` | L2 hits, primary misses, DXA hits and L1D hits |
| `0x60`, `0x64` | Total CTA releases and five idle bits per core at [4:0] and [12:8]. Low to high order is scheduler, MMA and commits, DXA, barrier, window. |
| `0x100`, `0x200` | Run counters for cores 0 and 1. Add `0x80` for the last released CTA. |

Each bank contains 18 independent 32-bit words in
[`core_perf_t`](../../../rtl/openbpu4/baseline/openbpu4_pkg.sv) order from
least significant to most significant. The first word counts CTA releases,
followed by DXA commands, bursts and lines, MMA commands, wide and FP4 beats,
D words, barrier flips, commits, `ARRIVE_EXPECT_TX` expected bytes, phase waits
and tests, SMEM and GMEM fences, DXA/MMA and MMA/window overlap cycles and the
inclusive interval from the first MMA to the last accepted global store.

The run bank counts events before, during and between CTAs. The snapshot
includes only events after a successful `START_WARP` allocation through the
CTA release edge, including drain cycles. A `FENCE.GMEM` between two CTAs
increments the run count and leaves both snapshots unchanged. The run's
MMA-to-store interval is the sum of the per-CTA intervals.
