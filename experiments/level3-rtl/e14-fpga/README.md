# E14. FPGA prototype

Use the [U250 and XRT guide](../../../openbpu4/fpga/README.md) for the current image, host and preflight. This experiment defines the board acceptance checks and evidence to archive.

Compare Native and Folded with the same two-core RTL, inputs and external
service under the [physical evidence plan](../../../doc/openbpu4/folded/experiments.md#physical-evidence).
Record output checks, board cycles, post-route timing, runtime, resources
and the exact configuration and source revision of each bitstream.

For the earlier Xilinx flow, restore `openbpu4/v1-physical` (`e89ae26`)
using the [archive instructions](../e13-ppa/README.md#reproduce-historical-experiments).
Start from `experiments/level3-rtl/e14-fpga/README.md` in that revision.
Use its `physical.sh`, `binding.sh`, `inference/map.sh`, `host/build.sh`,
Tcl hooks, constraints and matching RTL together. Recheck clock source and
shell assumptions before reusing any constraint with another image.

See [full-head request streams](stream/) for the E12-derived board fixtures,
XRT host overlay, readback checks and paired completion measurements.

## Automatic placement experiment

Use the [U250 automatic placement flow](autoplace/README.md) to compare
routing strategies and fixed CU clocks without steering the cores, L2
or internal engines. It reuses the production XO for each arm and keeps
the PCIe and platform constraints. The default build below remains the
initial reference.

## OpenBPU4 bring-up

The [U250 build target](../../../openbpu4/fpga/u250/build.sh)
packages the attention profile with `ENABLE_FOLD=0` or `1`. The
[register map](../../../openbpu4/fpga/u250/registers.h)
defines the host interface. Check bit 30 of `Engines` before accessing
`ScanRows`, the fault coordinates and the L2 bank on the Folded image.

Run `openbpu4/test/core/run.sh fpga` with each value of `ENABLE_FOLD`.
The control bench checks the packaged RTL defaults. The separate cluster
and XRT pin smoke replays use the broad ISA diagnostic configuration with
scan disabled. Compare all DDR bytes including unwritten regions. These
checks establish neither board operation nor attention workload performance.

Run `openbpu4/test/core/run.sh pe-count` for each feature setting
to check the elaborated native instance counts. For a later physical check,
use the [standalone 20 ns constraints](../../../openbpu4/fpga/u250/ooc_50mhz.xdc)
only in the out-of-context XRT run. Report LUT, RAM and DSP usage per core,
the full kernel including L2 and each SLR separately. Compare the two-core
baseline with the 380–450 kLUT planning range. In the linked design, record
shell occupancy, local SLL demand, congestion and routed setup and hold.
Inspect paths from tensor admission to SMEM, from the command router to
TMEM validity, and from faults to local cancellation. Include I-RAM's
actual RAM type and distinguish storage from adjacent flattened logic.

### Kernel wrapper, memory map and Cluster L2

1. **Platform, tools, and clock.** Check the installed base and shell partitions against the [XDMA 4_1 platform](https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U250-Gen3x16-XDMA-4_1-Platform). Record the installed platform ID, XRT and Vivado tool versions, the requested `50 MHz` (`20 ns`) kernel clock, and the actual programmed clock. Keep simulation evidence separate from implementation and board results.
2. **Two-core cluster and clean synthesis entry.** Wrap two `NutCore`-derived 8-lane RV64 SIMT cores (`SIMT_Width=8`, `Warp_Max=4`, `mhartid` = `0` and `1`) as a single XRT RTL kernel. Each core instantiates `2 wide K16 + 2 MXFP4 K64` paired local dot units (`4 + 4` across the cluster), a `64 KiB` 32-bank SMEM, a `64 KiB` 4-row-group TMEM (`L_rd=3`, `L_ACK=3`), a `32 KiB` preloaded on-chip I-RAM, a `16 KiB` private L1D, and decoupled `4`-record MMA (`8` commit records), `8`-entry TMA, and `16`-slot barrier engines. Use the attention configuration with tracing and test monitors disabled. The Folded image adds one private Indexer per core.
3. **Cluster L2 and external DDR port.** Connect both cores' `16 KiB` private L1Ds and pipelined multi-outstanding TMAs (`8` outstanding `64 B` bursts per core) to a shared **`128 KiB` non-blocking Cluster L2 (`16` MSHRs, `64 B/cycle`, `WT-WNA`)**. The Cluster L2 feeds one **512-bit AXI4 master on `DDR[0]` (`16` outstanding read/write IDs, `3.20 GB/s` theoretical peak @ 50 MHz)**. Both cores issue independent L1D refills, write-through stores, and pipelined `64 B` TMA bursts concurrently through the Cluster L2 without single-transaction serialization.
4. **AXI4-Lite control and boot sequence.** Pass `64 B`-aligned `code_buffer` and `data_buffer` device addresses, `ddr_bytes` (a multiple of `64 B` from `16 MiB` through `4 GiB`), `expected_ctas_per_core` and `timeout_cycles`. Reject a restart while busy. On each accepted launch, clear run status and invalidate the shared L2 before preloading both `32 KiB` I-RAMs. Hold the cores in reset through preload, then release both at `0x8000_0000`. Preserve L2 across CTAs within a launch.

```mermaid
flowchart TB
    Host["XRT Host (AXI4-Lite Control)"] -->|"code_buffer, data_buffer, ddr_bytes, expected_ctas_per_core, timeout_cycles"| Wrap["U250 Kernel Wrapper (Fault Capture and Latched Counters)"]
    Wrap -->|"32 KiB I-RAM Preload in Reset"| Core0
    Wrap -->|"32 KiB I-RAM Preload in Reset"| Core1

    subgraph Core0["Core 0 (mhartid = 0, SIMT_Width = 8, Warp_Max = 4)"]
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

    subgraph Core1["Core 1 (mhartid = 1, SIMT_Width = 8, Warp_Max = 4)"]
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
| `[0x0000_0000_0800_0000, 0x0000_0000_0801_0000)` | `64 KiB` private 32-bank SMEM | TC reads take priority over same-row TMA writes. Folded descriptor reads share the read port and defer to a conflicting TMA write. The LSU uses the remaining bank opportunities. |
| `[0x0000_0000_8000_0000, 0x0000_0000_8000_8000)` | `32 KiB` preloaded on-chip I-RAM | `0x8000_0000` reset vector, `0x8000_4000` completion loop; out-of-range fetches fault; zero AXI4 instruction refills. |
| `[0x0000_0001_0000_0000, 0x0000_0001_0000_0000 + ddr_bytes)` | Shared global DDR (`axi_addr = data_buffer + (paddr - 0x1_0000_0000)`) | `64 B`-aligned `16 MiB .. 4 GiB` launch aperture backed by Cluster L2 (`WT-WNA`) and `DDR[0]`. |

5. **Range checks, fault capture and drain.** Check full physical byte spans before translation. An invalid `TMA_DESC` or `TMA_ISSUE_1D` returns `UINT32_MAX` with no allocation, AXI traffic or host fault from that command. Out-of-range fetches and LSU accesses, unexpected MMIO, illegal instructions, AXI4 response errors and execution timeout latch `first_err`, `err_core_id` and `err_addr` under [cluster run control](../../../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md#openbpu4_u250_wrapper-integration-faults-counters-and-drain-gate). Use `FENCE.GMEM` before TMA reads CPU-produced lines and before kernel completion.
   - On success require the expected CTA releases, idle cores and engines, and complete memory drain. On failure cancel core-local work, including parked waiters, and drain all accepted AXI4 traffic before reporting `done`. Discard failed output. A timeout cannot waive a pending response.
   - Test two launches without platform reset. Change a previously cached line at the same physical address, including a run that reuses the device buffer. The first read must see the new image. Also time out a warp parked after `BAR_INIT(s, 1)` and `PHASE_WAIT(s, 0)` with no producer. Stall each half of an AXI4 write in turn, restore service and check that failure waits for the matching response and permits a fresh launch.

### Synthesizable instrumentation, acceptance and measurement

1. **Synthesizable status and performance counter ports.** Export synthesizable status and performance counter ports directly from each core (`mhartid = 0, 1`) and the Cluster L2 into the U250 wrapper, latching per-CTA counter snapshots before `cta_clear` resets CTA-scoped state. Expose the following fields via AXI4-Lite.
   - Per-core and cluster-wide CTA release counts, engine idle status (scheduler, MMA queue, TMA, barrier, and TMEM window), and L1D/Cluster L2/AXI4 drain status.
   - Cluster L2 hit and miss counters (disaggregating shared input hits from misses), TMA command/burst/SMEM-line-write counters, accepted local dot-pair beat counters by format (MXFP4 K64 vs. BF16/FP16 wide K16), acknowledged 128-bit TMEM D word counters, barrier flip counters (including `MMA_COMMIT`, `ARRIVE_EXPECT_TX`, `PHASE_WAIT`, and `PHASE_TEST` polls), and concurrent `TMA+MMA` and `MMA+Window` overlap cycle counters.
2. **Diagnostic pin replay.** With `ATTENTION_ONLY=0`, `ENABLE_K32=0`, `ENABLE_DIRECT=0` and `ENABLE_VEC=0`, run an 8-warp (`64`-thread) CTA followed sequentially by a fresh 1-warp (`8`-thread) CTA on both cores (`mhartid` = `0` and `1`), and check the DDR readback and latched counters.
   - `mhartid` identity (`0` vs. `1`) and `THREAD_BASEID` values `0, 8, 16, 24, 32, 40, 48, 56` (`0..56` across the 8 warps).
   - 1-cycle 8-lane `SHFL.*` (`SHFL.UP`, `SHFL.DOWN`, `SHFL.BFLY`, `SHFL.IDX`) across physical lanes `0..7`.
   - `SIMTMASK` initialization to `0xff` on warp entry and `SIMTMASK = 0x00` no-op/rejection behavior.
   - Banked SMEM arbitration strictly honoring `TC > TMA > LSU` under concurrent pressure.
   - `MMA_COMMIT` + `ARRIVE_EXPECT_TX` + consumer-only `PHASE_WAIT` parking and wake without polling (`0` `PHASE_TEST` polls).
   - `cta_clear` resetting all `2,048` `(rg, col)` TMEM valid bits (`4` row groups × `512` columns), barrier slots, and TMA descriptors so the fresh 1-warp CTA observes phase `0` and completely unwritten TMEM.
3. **Attention acceptance.** Use the actual four-warp attention profile and the [paired kernel protocol](../../../doc/openbpu4/folded/experiments.md#paired-replay). Compare selected IDs and complete numerical outputs for Native and Folded. Require `first_err == 0`, idle engines, drained L1D/L2 and acknowledgement of every write before host `done`. Check private Q slice and candidate bank inference against the storage contract.
4. **Filing results.** Record source and image hashes, build commands, bitstream identity, per-SLR resource utilization, timing constraints, routed setup and hold slack, requested vs. actual programmed clock, synthesizable counters, and DDR readback checks using the [run record](../../run-record.md) format under the main checkout's local `experiments/level3-rtl/e14-fpga/results/<run-id>/` directory.
