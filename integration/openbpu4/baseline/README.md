# OpenBPU4 baseline and Andante RTL

[Baseline RTL](../../../rtl/openbpu4/baseline/) · [Folded RTL](../../../rtl/openbpu4/folded/) · [ISA](../../../doc/openbpu4/supported_instructions.md) · [Module contracts](../../../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md) · [Regression](../../../test/openbpu4_baseline/run.sh)

The same `openbpu4_core_top` implements every core. Set `HART_ID` to its
cluster index and `DOT_P` to the number of paired wide and FP4 dot units.
The cluster broadcasts the 32 KiB I-RAM image and shares L2 and one 512-bit
AXI4 master. Each core has its own scheduler, register files, L1D, 64 KiB
SMEM, 64 KiB TMEM, barriers, TMA, commit tracker and MMA engine.

| Build | Entry point | Cores | `DOT_P` | L2 |
| --- | --- | ---: | ---: | ---: |
| Single-core verification | `openbpu4_cluster_top` | 1 | 4 | 256 KiB |
| `OpenBPU4SimConfig` | `openbpu4_cluster_top` | 4 | 4 | 256 KiB |
| `OpenBPU4FPGAConfig` | `openbpu4_xrt` → `openbpu4_u250_wrapper` | 2 | 2 | 128 KiB |

## Andante option

Use the [common manifest](../../../rtl/openbpu4/baseline/files.f) and select one configuration at the cluster or XRT top. The baseline SIMT, Tensor Core, SMEM, TMEM, TMA, L1D and cluster control remain shared.

| ENABLE_FOLD | ENABLE_IDX | Capability | Program |
| --- | --- | --- | --- |
| 0 | 0 | 00 | Native and single-warp control |
| 1 | 0 | 01 | [Two-row scan, native idle control and mixed CSA](../../../experiments/level3-rtl/e12-kernel-performance/folded/README.md) |
| 0 | 1 | 10 | [Revision 1](../../../rtl/openbpu4/andante/) |

The [folded programming interface](../../../doc/andante-openbpu4/supported_instructions.md) uses `.insn r 0x5b, 1, 3`. Set launch rows even when they are zero. Only issue after fencing the descriptor at `0x0800ff80`. Retry status 1. Check the launch error after done and idle before reading any IDs. Use the [qualification commands](../../../doc/andante-openbpu4/verification.md#executable-rtl-coverage) for the shared paths, both arithmetic engines, folded control and XRT. The regression switch `ENABLE_IDX` below selects revision 1 only.

### Revision 1

The [revision 1 contract](../../../doc/andante-openbpu4/revision-1.md)
defines submission, descriptor layout and the cycle model. The revision 1
RV64 command uses `.insn r 0x5b, 0, 3`. A disabled core reports an illegal
instruction. On an enabled core, inspect the uniform status before waiting.
An accepted job owns one barrier slot until its final SMEM write ACK.
A rejection returns `0xffffffff` and produces no arrival.

Publish the aligned descriptor at `0x0800ff80` and execute `FENCE.ASYNC.SMEM`
before submission. Reserve the two 2 KiB result buffers at `0x0800e000`
and `0x0800e800`. The software consumer must finish with a result before
reusing its destination. The [E12 CSA kernel](../../../experiments/level3-rtl/e12-kernel-performance/csa/)
exercises the phase join, result readback and BF16 consumer.

The Indexer can issue alongside K16. A native K64 offer always wins.
Finite native bursts let a stalled IDX beat resume, while an unbounded
stream of eligible native K64 offers can indefinitely postpone it. Native
completion tracks native returns. CTA teardown waits for both streams.
The CSA pair lanes and adder use seven-stage RNE Vortex pipelines with
one issue per clock. Their registered results are readable on edge eight.

## Build and run

Use a case-sensitive filesystem. Install Git, GNU patch,
Verilator 5, a C++17 compiler, Python 3.11 or later, GNU Make and a bare-metal RV64IMAFD
toolchain with Zicsr. Run from the repository root.

```sh
test/openbpu4_baseline/run.sh all
ENABLE_IDX=1 test/openbpu4_baseline/run.sh all
test/openbpu4_baseline/run.sh fp-diff
for idx in 0 1; do ENABLE_IDX=$idx test/openbpu4_baseline/run.sh pe-count; done
```

| Target | Coverage |
| --- | --- |
| `lint` | Elaborate and lint the core, four-core cluster and two-core XRT top with Verilator assertions enabled. |
| `pe-count` | Check per-core arithmetic instances in Verilator XML for both production tops. Each FMA PE has a single-precision and a double-precision unit. Run separately from `all`. This checks hierarchy only. |
| `unit` | Control, SMEM, TMA, caches, AXI stalls, atomics, both SIMT FP configurations and both dot widths. Compare parallel lane and byte selection, first-fault decoding and signed integer partial products against independent references. Includes [SIMT dependency, saturation, writeback and restart tests](../../../test/openbpu4_baseline/tb_simt_fp.sv), blocked FP writeback, delayed D acknowledgments, partial old-C responses and window stalls. |
| `fp-diff` | Linux x86-64 differential tests for the SIMT adapter and both concurrent seven-stage CSA leaf streams against Berkeley SoftFloat. Run separately from `all`. |
| `single` | Run the one-core profile through the cluster pins. |
| `sim` | Run the four-core profile. |
| `fpga` | Run the two-core profile, the AXI4-Lite/preload bench and a memory-backed replay through the XRT pins. |
| `u250` | Test the XRT pin adapter, stalled and consecutive CSR reads, launch rejection, preload, timeout, completion status and restart. |

Enabled profiles repeat the native `smoke` image, then run [directed RV64 jobs](../../../test/openbpu4_andante/jobs.S)
for CSA, masked tails, numeric faults, overlap, teardown, atomics and
relaunch. [Indexer unit tests and the FP32 differential driver](../../../test/openbpu4_andante/)
share the baseline regression entry point. The enabled build appends `/idx`
to the build directory. Use
`IDX_LONG=1 ENABLE_IDX=1 test/openbpu4_baseline/run.sh single` to include the
131,072-Key CSA case. Pass `+idx-trace` to the cluster executable to trace the
job admissions, Key replies, dot issues, selector boundaries, writes and
arrivals of each hart.

Run `test/openbpu4_baseline/synth.sh vivado` to elaborate both XRT settings
and synthesize the complete two-lane Indexer out of context. The
`vivado-full` target also maps both U250 top configurations and writes
hierarchical utilization and estimated timing reports under `OB4_BUILD`.
These reports precede platform linking and routing. The standalone XRT
synthesis reads [the OOC constraints](u250/ooc_50mhz.xdc) for a 20 ns
`ap_clk`. Input and output delays are zero at the kernel boundary. The
input set uses `[all_inputs -no_clock]`. Vitis supplies its own platform
constraints during linking.

For a separate synthesis check, run [`test/openbpu4_baseline/synth.sh`](../../../test/openbpu4_baseline/synth.sh)
with the `openroad/orfs:latest` Docker image. It elaborates both cluster
profiles and imports the complete XRT hierarchy into Yosys before process
lowering. It maps `openbpu4_iram`, `openbpu4_tc_commit_tracker`,
`openbpu4_counters`, `openbpu4_l1d_cache`, `openbpu4_l2_cache`,
`openbpu4_simt_core`, `openbpu4_cmd_router`, `openbpu4_tmem_fabric` and
`openbpu4_smem_fabric` for UltraScale+ (`xcup`), runs `check -assert` and
prints cell and RAM (`RAMB*`/`RAM*`) usage summaries. Pass `fpu` to keep the
elaboration and hierarchy checks and map only `openbpu4_simt_fpu`.
The isolated SIMT and FPU targets use their full-width defaults. Use
`vivado-full` for the shared-PE U250 hierarchy. Use the Vitis build
(with `u250/synth.xdc` applying `RAM_STYLE BLOCK` on `blackwell_banked_sram`
for Vivado BRAM inference) for whole-device results.

Each profile runs fault injection and recovery and an [eight-warp CTA followed
by a fresh one-warp CTA](../../../test/openbpu4_baseline/smoke/smoke.S). The driver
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
comparisons of FP32 and FP64 results and active-lane flags for both PE
configurations. The mixed
stream also checks multiple in-flight results by destination with randomized
backpressure and cancellation. The differential test builds Vortex's
pinned SoftFloat revision with `SPECIALIZE_TYPE=RISCV` in a private directory.
It uses the Vortex submodule if initialized and otherwise clones SoftFloat.
Set `SOFTFLOAT_SOURCE` to use another local Git checkout containing that commit.
Use the [microbenchmark driver](../../../experiments/level3-rtl/e12-kernel-performance/simt-fpu/)
for matched program timing and the isolated capacity sweep.

## Execution model

- Eight warps of eight lanes share a round-robin scheduler and synchronous
  fetch. Each warp has one PC. Use uniform control flow and `SIMTMASK` for
  predication. The first active lane supplies branch and CSR operands.
  Explicit mask writes can restore a zero mask. Each allocated warp must set
  up its own registers, including the stack pointer, before reading them.
- The [SIMT FPU](../../../doc/openbpu4/rtl_specs/simt/openbpu4_simt_fpu.md)
  shares eight tagged records across the warps on one eight-lane
  `VX_fpu_std`. Independent FMAs can issue every two clocks. The U250
  profile uses four PEs for FMA, CVT and NCP and one shared DIV/SQRT
  PE. Division occupies the input for eight enabled clocks. The simulation
  profile uses eight PEs in each class. Both profiles register the response
  and backpressure in Vortex's two-entry output buffer.
  The input slot snapshots all operands and rounding. A held return
  retains its mask and register hazard until writeback, which accrues
  exceptions in the original warp. Dependent FP, integer, command and
  memory instructions wait for their operands. Ordered FP CSRs and
  `END_WARP` drain the issuing warp's outstanding FP results.
- Integer multiplies register four partial products per lane. The next
  fetch shares an edge with X writeback, delayed only for an AMO pulse.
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

[Build the kernel](u250/build.sh) with both options off, `ENABLE_FOLD=1` or `ENABLE_IDX=1`.
The script selects separate output directories and sets the packaged IP
parameters. Pass `--package-only` to stop at the Vivado `.xo` and kernel XML.
Use Vivado and Vitis for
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
| `0x2c` | Folded image only. Write 0..1,024 scan rows while idle. |
| `0x38`, `0x40` | [First fault](../../../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) [3:0], core [8], and 64-bit address |
| `0x3c` | Core idle [1:0], L1D drained [9:8], L2 drained [16], preload drained [17] |
| `0x48` | Execution cycles through drain, 64 bits |
| `0x50..0x5c` | L2 hits, primary misses, TMA hits and L1D hits |
| `0x60`, `0x64` | Total CTA releases and five idle bits per core at [4:0] and [12:8]. Low to high order is scheduler, MMA and commits, TMA, barrier, window. Bits 31 and 30 of `0x64` report `ENABLE_IDX` and `ENABLE_FOLD`. |
| `0x68`, `0x6c` | Folded numerical fault. Tile and row in the first word, ID and head in the second. |
| `0x100`, `0x200` | Run counters for cores 0 and 1. Add `0x80` for the last released CTA. |

Each native bank contains 18 independent 32-bit words in
[`core_perf_t`](../../../rtl/openbpu4/baseline/openbpu4_pkg.sv) order from
least significant to most significant. The first word counts CTA releases,
followed by TMA commands, bursts and lines, MMA commands, wide and FP4 beats,
D words, barrier flips, commits, `ARRIVE_EXPECT_TX` expected bytes, phase waits
and tests, SMEM and GMEM fences, TMA/MMA and MMA/window overlap cycles and the
inclusive interval from the first MMA to the last accepted global store.

The run bank counts events before, during and between CTAs. The snapshot
includes only events after a successful `START_WARP` allocation through the
CTA release edge, including drain cycles. A `FENCE.GMEM` between two CTAs
increments the run count and leaves both snapshots unchanged. The run's
MMA-to-store interval is the sum of the per-CTA intervals.

### Enabled register banks

The following cookie, detail and per-core banks describe revision 1 only. The L2 bank is shared by both extensions. Check both capability bits before reading [optional registers](u250/registers.h).
Disabled images return `SLVERR` for these addresses. Read the low word at
the listed address and the high word at `+4` after completion, before starting
the next launch. The first named IDX field has the lowest address.

| Byte offset | Enabled read-only contents |
| --- | --- |
| `0x068`, `0x06c` | Fault cookie and `{7'd0, group[15:0], lane[5:0], field[2:0]}`. Only the winning error 8 sets these words. Its address is `0x0800ff80`. |
| `B = 0x400 + 0x200 × core` | 24 launch totals, 64 bits each. |
| `B + 0xc0` | Last released CTA, the same 24 fields followed by ten 64-bit timestamps for its latest admitted job. |
| `0x800..0x864` | Shared hits, misses and joins in L1D, TMA, IDX order, then installs, extra fill grants, AXI R and W bytes. |

The [package script](u250/package.tcl) gives each counter a name and address.
Run totals include work between CTAs. An abort cancels the current edge and
preserves the last successful snapshot. The L2 byte counters include accepted
beats during drain and exclude instruction preload.
