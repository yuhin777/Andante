# E14. FPGA prototype

**[Folded Andante-OpenBPU4 plan](../../../doc/andante-openbpu4/experiments.md#physical-evidence)** — Use the common two-core RTL and workload for the new U250 image. Keep revision 1 bring-up separate.

Keep Xilinx U250 build configurations, board-run instructions, and readback analysis here. Record the scaled compute resources, shared memory, and external bandwidth for each design.

Report output checks, board cycles, post-route frequency, runtime, and resource use. Identify the configuration corresponding to each bitstream.

## Two-core native and folded flow

Use the same 50 MHz kernel, user-managed XRT interface and DDR[0] bank in
both builds. The hardware entry point fixes revision 1 off. Each build uses
the production RTL list, two eight-lane cores, two paired dot units per
core, a 128 KiB shared L2 and a 64-byte AXI port. Only the folded image
includes the two Indexers.

### Implementation and memory inference

Run from the repository root. Use the [baseline Vortex setup](../../../integration/openbpu4/baseline/README.md)
and a new scratch path on a case-sensitive Linux filesystem. For physical
runs use the U250 XDMA 4_1 202210_1 platform, Vivado/Vitis 2023.2 and XRT
2.16.204 on ICT server 32. Set up the tool environments, platform path
and license before running. Keep all products outside the source tree.

```bash
e=experiments/level3-rtl/e14-fpga
d=$(mktemp -d)
python3 -B "$e/test_check_reports.py"

"$e/physical.sh" native ooc "$d/native-ooc"
"$e/physical.sh" native default "$d/native"

# First generate this RTL transcript on the simulation host and copy it over.
"$e/binding.sh" rtl "$d/reference"
"$e/physical.sh" engine ooc "$d/engine"
"$e/binding.sh" mapped "$d/mapped" "$d/engine" "$d/reference/engine.trace"

"$e/physical.sh" folded ooc "$d/folded-ooc"
"$e/physical.sh" folded default "$d/integrated"
```

The [OOC flow](../../../integration/openbpu4/baseline/u250/ooc.tcl) runs
synthesis for the wrappers. The engine also runs placement and routing.
Only OOC uses a modelled clock source and zero external I/O delays. Recheck
the BUFGCE site if the platform changes. The script checks all data and
reset inputs, all outputs, register clocks, and setup, hold and pulse
coverage. Inspect the [verbose timing checks](https://docs.amd.com/r/2023.2-English/ug835-vivado-tcl-commands/check_timing)
and the individual unconstrained pins before accepting a run. A missing
shell delay needs investigation even if the kernel has positive slack.
Keep the platform XDC intact. Do not apply OOC boundary delays to the shell.

Inspect the hierarchy, [RAM mapping](https://docs.amd.com/r/2023.2-English/ug835-vivado-tcl-commands/report_ram_utilization)
and primitives for Q slices, metadata, candidate banks, masks, K slots,
shared memories, I-RAM and DSP usage. The mapped replay
compares the post-synthesis functional netlist against RTL under the same
deterministic request, reply and write stalls. It checks clear and restart,
read addresses, all winning IDs, reordered write completion, same-edge
acceptance and retirement, and final drain on a two-row H32,
D128, K512 scan with a nonterminal merge. Use routed STA for timing.

The default Vitis link retains the baseline L2 placement hint. If placement
shows local congestion, repeat with the same inputs and replace `default`
with `split` in new directories. The optional [split trial](../../../integration/openbpu4/baseline/u250/split.tcl)
checks the existing DFX hierarchy and proposes core 0 and L2 in SLR0,
core 1 in SLR2. Inspect pre-placement child Pblock reports for headroom,
including LUTRAM sites. Check placed utilization by core and SLR to see
whether the placer followed the hints. Compare crossings, directional
congestion, fanout and critical paths with the default link. Preserve each
checkpoint, report and failing log.

The linked reports live under `u250_ip/reports` in the build directory,
one level deeper under `folded/` for the integrated image. Review the
fixed 20 ns clock at the ULP and CU pins, the clock on both cores, the
separate 4 ns PCIe paths, DFX checks, [route status](https://docs.amd.com/r/2023.2-English/ug835-vivado-tcl-commands/report_route_status)
and global slacks. A hook failure leaves a diagnostic and blocks acceptance.
Require a successful link, passing final reports and matching image hashes.
The Vitis connection summary and packaged metadata must agree on the fixed
clock. The scalable clock table alone cannot establish the CU frequency.

### Optional UltraScale+ synthesis diagnostic

Use this CPU-only check to inspect array choices before Vivado is
available. It uses the production RTL list and the same Vortex input as
the engine test. Run on Linux with Yosys, the Slang plugin, Python 3
and Icarus Verilog. Override `YOSYS` and `SLANG` for a nonstandard install.
Set `models` to the Yosys data directory containing `simlib.v` and
`simcells.v`. Set `unisim` to `verilog/src` in the
[Xilinx open simulation library](https://github.com/Xilinx/XilinxUnisimLibrary/tree/1c8e05fd1e9a79ceb8b996a0996674122eed086f).
Use a scratch path without spaces.

```bash
e=experiments/level3-rtl/e14-fpga
d=$(mktemp -d)
"$e/binding.sh" rtl "$d/reference"
for target in engine native folded; do
    "$e/inference/map.sh" "$target" "$d/reference/VortexFPU.sv" "$d/$target"
done
"$e/inference/replay.sh" "$d/engine/memory.v" "$models" "$unisim" \
    "$d/reference/engine.trace" "$d/replay"
```

The standalone engine runs `synth_xilinx -family xcup -uram` without pad
or clock buffers. Compare `memory.json` after RAM selection with
`final.json` after logic mapping. The replay exercises the RAM checkpoint
using the engine test and requires an identical control trace. In the
scratch copy, it checks for unknown controls with a four-state reduction
to avoid an Icarus 12 issue with `$isunknown` on a concatenation.
Both cluster runs use generic coarse synthesis with sharing disabled,
then the Xilinx RAM mapper. They stop before expanding residual memories
to logic. Review `arrays.csv` for those arrays and `primitives.csv` for
the selected RAMs. Check `ram36.il` for 72-bit simple dual-port writes.
Older Yosys builds can duplicate the lower parity inputs on the upper
port. See the [upstream template fix](https://github.com/YosysHQ/yosys/commit/aba5b279c6ea3c7ef0867f43d2f7d8dc23d9f440).
These counts depend on the synthesis flow. The
Vivado functional replay, timing reports and board checks remain required.

Use `xrt-native` and `xrt-folded` in place of the target argument for
full logic mapping at the `openbpu4_xrt` kernel boundary. Both include
the same two-core wrapper and disable the legacy Indexer. These larger
jobs keep Xilinx DSP inference and ABC, omitting the coarse SAT-based
`share` pass. Budget them separately from the cluster memory checks.

### Driver regression

Use the [two-request E12 replay](../e12-kernel-performance/folded/) with
four rows per request, H64, D128, K512 and eight attention heads. Point
`pair` to its completed directory containing `build/` and `out/`.
Use the same E12 source revision and RV64 toolchain that produced the pair.
For the frozen replay, use the E12 scripts and models from `1db6328`.
The stage script rechecks hashes and reruns the numerical checker on
the archived RTL samples. It copies the initial image, code and host-side
DDR reference into a bundle. Keep the traces and expected output on the
host. The board path has no private score or SMEM tap.

```bash
f=experiments/level3-rtl/e12-kernel-performance/folded
"$e/host/build.sh" "$d/pins" "$pair/build"
"$d/pins/pins1" probes "$d/pins"
for n in 24576 49152; do
    WORKERS=2 OPT_PACK=1 OPT_TOPK=1 "$f/build.sh" "$d/input$n" "$n"
    "$e/host/stage.sh" "$n" "$d/input$n" "$pair/out" "$d/bundle$n"
    (cd "$d/bundle$n" && sha256sum -c SHA256SUMS)
    "$d/pins/pins0" native "$d/bundle$n" "$d/native$n.bin"
    for mode in idle serial mixed; do
        "$d/pins/pins1" "$mode" "$d/bundle$n" "$d/$mode$n.bin"
    done
done
```

The pins transport uses one outstanding read and write each, stalls the
two write channels independently, checks every preload beat and watches
for outstanding responses at completion. Use it for driver correctness.
The E12 memory model and the physical DDR controller have different service
conditions. The directed folded probe checks ties at the K512 cutoff,
an additional candidate region, two submitting harts at K2048, irregular
row lengths, missing submissions, numerical faults, timeout, drain and
restart. Each successful test checks the complete 32 MiB image, including
guard bytes. Full CSA checks cover DDR-visible ID lists, attention and LSE.
Native lists in SMEM, folded intermediate scores and simultaneous internal
issues require the E12 RTL probes.

### U250 execution

Build the host with a C++17 compiler, XRT development files, libuuid headers
and the same RV64 compiler. Use a fresh directory and verify the image and
bundle hashes at the destination. Identify the user PF with `xbutil examine`.
Check the site reservation, user processes, memory allocations, KDS contexts
and pending commands. Avoid programming any occupied or ambiguous device.

```bash
"$e/host/build.sh" "$d/xrt"
xbutil examine
xbutil examine --device "$bdf" --report all
pf="/sys/bus/pci/devices/$bdf"
cat "$pf/kdsstat" "$pf/memstat"
for node in "$pf"/drm/renderD*; do fuser -v "/dev/dri/$(basename "$node")"; done
```

The commands below program the device. Use only after verifying exclusive
availability, the matching 4_1 shell, the passing routed images and the
intended canonical BDF. The host checks interface UUID, bank and active
contexts before loading. Recheck availability between invocations. Never
force a reset or unload another user's context.

```bash
native="$d/native/u250_ip/openbpu4.xclbin"
folded="$d/integrated/folded/u250_ip/openbpu4.xclbin"
"$d/xrt/board" probes "$d/xrt" "$bdf" "$folded"
for n in 24576 49152; do
    (cd "$d/bundle$n" && sha256sum -c SHA256SUMS)
    "$d/xrt/board" native "$d/bundle$n" "$d/hw-native$n.bin" "$bdf" "$native"
    for mode in idle serial mixed; do
        "$d/xrt/board" "$mode" "$d/bundle$n" "$d/hw-$mode$n.bin" "$bdf" "$folded"
    done
done
```

Archive stdout, stderr, image UUIDs, complete dumps, independent clock
readback and timestamped idle and load power samples. The elapsed CSR
covers execution through drain. Program upload, I-RAM preload, host gaps
and PCIe are outside that counter. Report start-to-idle wall time and
both transfer directions separately. The folded L2 byte counters count
whole accepted data beats and exclude instruction preload. The native
image needs separate traffic instrumentation for write bytes. Report
execution time from cycles only with an independently verified clock.
Integrate board power over the stated interval only when the sampling
rate and workload duration support the measurement.

## OpenBPU4 bring-up

This section specifies the U250 FPGA wrapper, memory architecture, synthesizable instrumentation, acceptance tests, and measurement methodology for the 2-core, 8-lane, `P = 2` (`2 K16 + 2 K64` per core) OpenBPU4 baseline defined in the [two-core U250 baseline configuration](../../../doc/openbpu4/proposal.md#1-two-core-and-four-core-clusters), [instruction interface](../../../doc/openbpu4/supported_instructions.md), and [RTL module specifications](../../../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md#module-index). The [U250 build target](../../../integration/openbpu4/baseline/u250/build.sh) requests a platform link. RTL acceptance alone makes no claim about board operation.

For RTL acceptance, run the [two-core profile](../../../integration/openbpu4/baseline/README.md#build-and-run)
with both values of `ENABLE_IDX`. Each core has the same [eight-tag SIMT
FPU](../../../doc/openbpu4/rtl_specs/simt/openbpu4_simt_fpu.md) with four
FMA, one DIV/SQRT, four CVT and four NCP processing elements. Use
`FP_SHARED=1` in the isolated comparison for this profile. Check the
native images with IDX disabled and idle. Use the same code and initial
DDR image across RTL revisions for each path. Check the full DDR dumps
from the cluster and XRT pin replays, including unwritten bytes. Run the
[isolated FP comparison](../e12-kernel-performance/simt-fpu/) separately
for issue intervals, stalls and tag occupancy. The existing hardware
counters and host layout are unchanged.

Run `test/openbpu4_baseline/run.sh pe-count` for each feature setting
to check the elaborated native instance counts. For a later physical check,
use the [standalone 20 ns constraints](../../../integration/openbpu4/baseline/u250/ooc_50mhz.xdc)
only in the out-of-context XRT run. Report LUT, RAM and DSP usage per core,
the full kernel including L2 and each SLR separately. Compare the two-core
baseline with the 380–450 kLUT planning range. In the linked design, record
shell occupancy, local SLL demand, congestion and routed setup and hold.
Inspect paths from tensor admission to SMEM, from the command router to
TMEM validity, and from faults to local cancellation. Include I-RAM's
actual RAM type and distinguish storage from adjacent flattened logic.

### Kernel wrapper, memory map and Cluster L2

1. **Platform, tools, and clock.** Check the installed base and shell partitions against the [XDMA 4_1 platform](https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U250-Gen3x16-XDMA-4_1-Platform). Record the installed platform ID, XRT and Vivado tool versions, the requested `50 MHz` (`20 ns`) kernel clock, and the actual programmed clock. Keep simulation evidence separate from implementation and board results.
2. **Two-core cluster and clean synthesis entry.** Wrap two `NutCore`-derived 8-lane RV64 SIMT cores (`SIMT_Width=8`, `Warp_Max=8`, `mhartid` = `0` and `1`) as a single XRT RTL kernel. Each core instantiates `2 wide K16 + 2 MXFP4 K64` paired local dot units (`4 + 4` across the cluster), a `64 KiB` 32-bank SMEM, a `64 KiB` 4-row-group TMEM (`L_rd=3`, `L_ACK=3`), a `32 KiB` preloaded on-chip I-RAM, a `16 KiB` private L1D, and decoupled `4`-record MMA (`8` commit records), `8`-entry TMA, and `16`-slot barrier engines. A clean synthesis entry replaces the historical 32-lane [prototype wrapper](../../../integration/openbpu4/README.md) with tracing, test monitors, and `ENABLE_TEST_STALLS` disabled.
3. **Cluster L2 and external DDR port.** Connect both cores' `16 KiB` private L1Ds and pipelined multi-outstanding TMAs (`8` outstanding `64 B` bursts per core) to a shared **`128 KiB` non-blocking Cluster L2 (`16` MSHRs, `64 B/cycle`, `WT-WNA`)**. The Cluster L2 feeds one **512-bit AXI4 master on `DDR[0]` (`16` outstanding read/write IDs, `3.20 GB/s` theoretical peak @ 50 MHz)**. Both cores issue independent L1D refills, write-through stores, and pipelined `64 B` TMA bursts concurrently through the Cluster L2 without single-transaction serialization.
4. **AXI4-Lite control and boot sequence.** Pass `64 B`-aligned `code_buffer` and `data_buffer` device addresses, `ddr_bytes` (a multiple of `64 B` from `16 MiB` through `4 GiB`), `expected_ctas_per_core` and `timeout_cycles`. Reject a restart while busy. On each accepted launch, clear run status and invalidate the shared L2 before preloading both `32 KiB` I-RAMs. Hold the cores in reset through preload, then release both at `0x8000_0000`. Preserve L2 across CTAs within a launch.

```mermaid
flowchart TB
    Host["XRT Host (AXI4-Lite Control)"] -->|"code_buffer, data_buffer, ddr_bytes, expected_ctas_per_core, timeout_cycles"| Wrap["U250 Kernel Wrapper (Fault Capture and Latched Counters)"]
    Wrap -->|"32 KiB I-RAM Preload in Reset"| Core0
    Wrap -->|"32 KiB I-RAM Preload in Reset"| Core1

    subgraph Core0["Core 0 (mhartid = 0, SIMT_Width = 8, Warp_Max = 8)"]
        IR0["32 KiB I-RAM"] --> RV0["8-lane RV64 SIMT Core"]
        RV0 <--> L10["16 KiB Private L1D"]
        RV0 <-->|"LSU"| SM0["64 KiB 32-bank SMEM"]
        RV0 --> TMA0["8-entry TMA (8 x 64 B bursts)"]
        RV0 --> MMA0["4-record MMA (8 commit) + 16-slot Barrier"]
        TMA0 -->|"128 B line"| SM0
        SM0 --> DOT0["P = 2 Paired Dot Units (2 K16 + 2 K64)"]
        MMA0 --> DOT0
        DOT0 <--> TM0["64 KiB 4-row-group TMEM (L_rd = 3, L_ACK = 3)"]
        RV0 <-->|"8x16 window"| TM0
    end

    subgraph Core1["Core 1 (mhartid = 1, SIMT_Width = 8, Warp_Max = 8)"]
        IR1["32 KiB I-RAM"] --> RV1["8-lane RV64 SIMT Core"]
        RV1 <--> L11["16 KiB Private L1D"]
        RV1 <-->|"LSU"| SM1["64 KiB 32-bank SMEM"]
        RV1 --> TMA1["8-entry TMA (8 x 64 B bursts)"]
        RV1 --> MMA1["4-record MMA (8 commit) + 16-slot Barrier"]
        TMA1 -->|"128 B line"| SM1
        SM1 --> DOT1["P = 2 Paired Dot Units (2 K16 + 2 K64)"]
        MMA1 --> DOT1
        DOT1 <--> TM1["64 KiB 4-row-group TMEM (L_rd = 3, L_ACK = 3)"]
        RV1 <-->|"8x16 window"| TM1
    end

    L10 <--> L2["128 KiB Non-blocking Cluster L2 (16 MSHRs, 64 B/cycle)"]
    TMA0 --> L2
    L11 <--> L2
    TMA1 --> L2
    L2 <-->|"512-bit AXI4 Master (16 R/W IDs, 3.20 GB/s @ 50 MHz)"| DDR["DDR[0]"]
```

| Core physical address range (exclusive end) | Target resource and translation | Layout and behavior |
| --- | --- | --- |
| `[0x0000_0000_0800_0000, 0x0000_0000_0801_0000)` | `64 KiB` private 32-bank SMEM | Uncached; shared by LSU, TMA, and TC (`TC > TMA > LSU`); reserves `[0x0800_e000, 0x0800_f000)` for IDX output slots and `[0x0800_ff80, 0x0801_0000)` for the IDX descriptor when enabled. |
| `[0x0000_0000_8000_0000, 0x0000_0000_8000_8000)` | `32 KiB` preloaded on-chip I-RAM | `0x8000_0000` reset vector, `0x8000_4000` completion loop; out-of-range fetches fault; zero AXI4 instruction refills. |
| `[0x0000_0001_0000_0000, 0x0000_0001_0000_0000 + ddr_bytes)` | Shared global DDR (`axi_addr = data_buffer + (paddr - 0x1_0000_0000)`) | `64 B`-aligned `16 MiB .. 4 GiB` launch aperture backed by Cluster L2 (`WT-WNA`) and `DDR[0]`. |

5. **Range checks, fault capture and drain.** Check full physical byte spans before translation. An invalid `TMA_DESC` or `TMA_ISSUE_1D` returns `UINT32_MAX` with no allocation, AXI traffic or host fault from that command. Out-of-range fetches and LSU accesses, unexpected MMIO, illegal instructions, AXI4 response errors and execution timeout latch `first_err`, `err_core_id` and `err_addr` under [cluster run control](../../../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper). Use `FENCE.GMEM` before TMA reads CPU-produced lines and before kernel completion.
   - On success require the expected CTA releases, idle cores and engines, and complete memory drain. On failure cancel core-local work, including parked waiters, and drain all accepted AXI4 traffic before reporting `done`. Discard failed output. A timeout cannot waive a pending response.
   - Test two launches without platform reset. Change a previously cached line at the same physical address, including a run that reuses the device buffer. The first read must see the new image. Also time out a warp parked after `BAR_INIT(s, 1)` and `PHASE_WAIT(s, 0)` with no producer. Stall each half of an AXI4 write in turn, restore service and check that failure waits for the matching response and permits a fresh launch.

### Synthesizable instrumentation, acceptance and measurement

1. **Synthesizable status and performance counter ports.** Export synthesizable status and performance counter ports directly from each core (`mhartid = 0, 1`) and the Cluster L2 into the U250 wrapper, latching per-CTA counter snapshots before `cta_clear` resets CTA-scoped state. Expose via AXI4-Lite:
   - Per-core and cluster-wide CTA release counts, engine idle status (scheduler, MMA queue, TMA, barrier, and TMEM window), and L1D/Cluster L2/AXI4 drain status.
   - Cluster L2 hit and miss counters (disaggregating shared input hits from misses), TMA command/burst/SMEM-line-write counters, accepted local dot-pair beat counters by format (MXFP4 K64 vs. BF16/FP16 wide K16), acknowledged 128-bit TMEM D word counters, barrier flip counters (including `MMA_COMMIT`, `ARRIVE_EXPECT_TX`, `PHASE_WAIT`, and `PHASE_TEST` polls), and concurrent `TMA+MMA` and `MMA+Window` overlap cycle counters.
2. **Stage 1 bring-up.** Run an 8-warp (`64`-thread) CTA followed sequentially by a fresh 1-warp (`8`-thread) CTA on both cores (`mhartid` = `0` and `1`), verifying via hardware readback and latched counters:
   - `mhartid` identity (`0` vs. `1`) and `THREAD_BASEID` values `0, 8, 16, 24, 32, 40, 48, 56` (`0..56` across the 8 warps).
   - 1-cycle 8-lane `SHFL.*` (`SHFL.UP`, `SHFL.DOWN`, `SHFL.BFLY`, `SHFL.IDX`) across physical lanes `0..7`.
   - `SIMTMASK` initialization to `0xff` on warp entry and `SIMTMASK = 0x00` no-op/rejection behavior.
   - Banked SMEM arbitration strictly honoring `TC > TMA > LSU` under concurrent pressure.
   - `MMA_COMMIT` + `ARRIVE_EXPECT_TX` + consumer-only `PHASE_WAIT` parking and wake without polling (`0` `PHASE_TEST` polls).
   - `cta_clear` resetting all `2,048` `(rg, col)` TMEM valid bits (`4` row groups × `512` columns), barrier slots, and TMA descriptors so the fresh 1-warp CTA observes phase `0` and completely unwritten TMEM.
3. **Stage 2 CSA and XRT pin validation.** Run the `2-core` [E12 CSA kernel replays](../e12-kernel-performance/README.md#paired-operator-replays) across `native`, `serial IDX`, and `overlapped IDX` alongside XRT wrapper pin tests (`test/openbpu4_baseline/run.sh fpga`), requiring exact output/LSE matches, `first_err == 0`, idle engines, drained L1D/L2, and all AXI write responses acknowledged before host `done`.
4. **Filing results.** Record source and image hashes, build commands, bitstream identity, per-SLR resource utilization, timing constraints, routed setup and hold slack, requested vs. actual programmed clock, synthesizable counters, and DDR readback checks using the [run record](../../run-record.md) format under the main checkout's local `experiments/level3-rtl/e14-fpga/results/<run-id>/` directory.
