# Andante on OpenBPU4

Build Baseline and Andante from this directory tree. Run commands from the checkout root unless a component guide specifies a different working directory. The design and build inputs can travel together without the paper experiment tree.

| Task | Guide |
| --- | --- |
| Choose an image and inspect the manifest | [Synthesizable RTL](rtl/README.md) |
| Assemble CSA or dots3 images | [RV64 kernels](kernels/README.md) |
| Prepare inputs and replay with Verilator | [Simulation](sim/README.md) |
| Prepare SRAM models, synthesis and STA jobs | [ASIC](asic/README.md) |
| Package the U250 target and check a launch | [FPGA and XRT](fpga/README.md) |
| Exercise interfaces, arithmetic and timing contracts | [Tests](test/README.md) |
| Bind the pinned external arithmetic source | [Vortex tools](tools/README.md) |

## Hardware profiles

[Shared RTL](rtl/core/) · [Folded RTL](rtl/folded/) · [ISA](../doc/openbpu4/supported_instructions.md) · [Module contracts](../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md) · [Regression](test/core/run.sh)

The same `openbpu4_core_top` implements every core. Set `HART_ID` to its
cluster index and `DOT_P` to the number of paired wide and FP4 dot units.
The cluster broadcasts the 32 KiB I-RAM image and shares L2 and one 512-bit
AXI4 master. Each core has its own scheduler, register files, L1D, 64 KiB
SMEM, 64 KiB TMEM, barriers, TMA, commit tracker and MMA engine.

| Build | Entry point | Cores | `DOT_P` | L2 |
| --- | --- | ---: | ---: | ---: |
| Single-core verification | `openbpu4_cluster_top` | 1 | 4 | 256 KiB |
| `OpenBPU4SimConfig` (diagnostic) | `openbpu4_cluster_top` | 4 | 4 | 256 KiB |
| Production ASIC | `openbpu4_cluster_top` | 2 | 2 | 128 KiB |
| Production simulation and U250 | `openbpu4_xrt` → `openbpu4_u250_wrapper` | 2 | 2 | 128 KiB |

In the two-core profile, [L2](../doc/openbpu4/rtl_specs/cache/openbpu4_l2_cache.md) selects one client before a 512 × 196-bit synchronous Tag read. Each Andante core shares two K64 lanes between native FP4 MMA and [streaming scoring](../doc/openbpu4/streaming.md). Four D32 query banks feed the lanes. One iterative heap unit updates two rows of 52-bit records. The 20-bit IDs support contexts up to 1,048,576 tokens. The same two banks hold the stable ID sort before publication through L2. The characterized ASIC profiles retain the [C2 binding](asic/README.md).

## Build and run

The production image enables K32, Direct Fetch, Vector and the four-warp attention profile. Only `ENABLE_FOLD` changes between arms. The one- and four-core configurations test the wider diagnostic ISA. Broad smoke tests explicitly override the attention settings.

Use Linux with Bash, Git, Python 3.11, Verilator, Make, patch and a C++17 compiler. Run from the repository root. The preparation script reads Vortex commit `7fe19369587c087f902c3e2bc2add612aa910a95` from `VORTEX_SOURCE` or clones its release into build/. Use a new build directory when changing tools.

```sh
export OB4_BUILD="$PWD/build/check" JOBS=4
openbpu4/tools/prepare-fpu.sh
openbpu4/test/folded/system/run.sh hierarchy
openbpu4/test/folded/score/run.sh
openbpu4/test/folded/engine/run.sh
openbpu4/test/isa/run.sh all
```

From a full checkout, run [the streaming suite](test/streaming/README.md)
with `openbpu4/test/streaming/run.sh`. Its engine oracle imports the V10
Python model. The folded engine command above exercises C2 compatibility.

See the [attention checks](test/README.md), [Folded contract](../doc/openbpu4/folded/supported_instructions.md) and [pipeline](../doc/openbpu4/pipeline.md). The optional full smoke suite requires a RISC-V compiler. For historical baselines use [the releases](../doc/openbpu4/releases.md).

## U250 host interface

The [U250 build](fpga/u250/build.sh) produces Baseline and Andante by
default. Both link one CU at 40 MHz to `DDR[0]`. The [FPGA guide](fpga/README.md)
covers selection of one arm, placement, clock and platform checks,
bitstream packaging and XRT launch. It separates the linked design from
standalone OOC constraints. The [packager](fpga/u250/package.tcl)
uses the user-managed kernel protocol.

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
| `0x38`, `0x40` | [First fault](../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) [3:0], core [8], and 64-bit address |
| `0x3c` | Core idle [1:0], L1D drained [9:8], L2 drained [16], preload drained [17] |
| `0x48` | Execution cycles through drain, 64 bits |
| `0x50..0x5c` | L2 hits, primary misses, TMA hits and L1D hits |
| `0x60`, `0x64` | Total CTA releases and five idle bits per core at [4:0] and [12:8]. Low to high order is scheduler, MMA and commits, TMA, barrier, window. Bit 31 of `0x64` is zero. Bit 30 reports `ENABLE_FOLD`. |
| `0x68`, `0x6c` | Folded numerical fault. Tile and row in the first word, ID and head in the second. |
| `0x100`, `0x200` | Run counters for cores 0 and 1. Add `0x80` for the last released CTA. |

Each native bank contains 18 independent 32-bit words in
[`core_perf_t`](rtl/core/openbpu4_pkg.sv) order from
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


The Folded image exposes the L2 bank at `0x800..0x864`. Read each 64-bit counter low word first after completion. The [package script](fpga/u250/package.tcl) enumerates all thirteen fields.
