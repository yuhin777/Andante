# E14. FPGA prototype

Keep Xilinx U250 build configurations, board-run instructions, and readback analysis here. Record the scaled compute resources, shared memory, and external bandwidth for each design.

Report output checks, board cycles, post-route frequency, runtime, and resource use. Identify the configuration corresponding to each bitstream.

## OpenBPU4 bring-up

This section specifies the U250 FPGA wrapper, memory architecture, synthesizable instrumentation, acceptance tests, and measurement methodology for the 2-core, 8-lane, `P = 2` (`2 K16 + 2 K64` per core) OpenBPU4 baseline defined in the [two-core U250 baseline configuration](../../../doc/openbpu4/proposal.md#1-two-core-and-four-core-clusters), [instruction interface](../../../doc/openbpu4/supported_instructions.md), and [RTL module specifications](../../../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md#module-index). The [U250 build target](../../../integration/openbpu4/baseline/u250/build.sh) requests a platform link. RTL acceptance alone makes no claim about board operation.

For RTL acceptance, run the [two-core profile](../../../integration/openbpu4/baseline/README.md#build-and-run)
with both values of `ENABLE_IDX`. Each core has the same [eight-tag SIMT
FPU](../../../doc/openbpu4/rtl_specs/simt/openbpu4_simt_fpu.md) with four
FMA, one DIV/SQRT, four CVT and four NCP processing elements. Use
`FP_SHARED=1` in the isolated comparison for this profile. Check the
native images with IDX disabled and idle, then compare the enabled
diagnostic images against the same oracle. Use the same code and initial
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

1. **Platform, tools, and clock.** Check the installed base and shell partitions against the [XDMA 4_1 platform](https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U250-Gen3x16-XDMA-4_1-Platform). Record the installed platform ID, XRT and Vivado tool versions, the requested `50 MHz` (`20 ns`) kernel clock, and the actual programmed clock. Use ICT server 32 by default for RTL checks. Keep simulation evidence separate from implementation and board results.
2. **Two-core cluster and clean synthesis entry.** Wrap two `NutCore`-derived 8-lane RV64 SIMT cores (`SIMT_Width=8`, `Warp_Max=8`, `mhartid` = `0` and `1`) as a single XRT RTL kernel. Each core instantiates `2 wide K16 + 2 MXFP4 K64` paired local dot units (`4 + 4` across the cluster), a `64 KiB` 32-bank SMEM, a `64 KiB` 4-row-group TMEM (`L_rd=3`, `L_ACK=3`), a `32 KiB` preloaded on-chip I-RAM, a `16 KiB` private L1D, and decoupled `4`-record MMA (`8` commit records), `8`-entry DXA, and `16`-slot barrier engines. A clean synthesis entry replaces the historical 32-lane [prototype wrapper](../../../integration/openbpu4/README.md) with tracing, test monitors, and `ENABLE_TEST_STALLS` disabled.
3. **Cluster L2 and external DDR port.** Connect both cores' `16 KiB` private L1Ds and pipelined multi-outstanding DXAs (`8` outstanding `64 B` bursts per core) to a shared **`128 KiB` non-blocking Cluster L2 (`16` MSHRs, `64 B/cycle`, `WT-WNA`)**. The Cluster L2 feeds one **512-bit AXI4 master on `DDR[0]` (`16` outstanding read/write IDs, `3.20 GB/s` theoretical peak @ 50 MHz)**. Both cores issue independent L1D refills, write-through stores, and pipelined `64 B` DXA bursts concurrently through the Cluster L2 without single-transaction serialization.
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
        RV0 --> DXA0["8-entry DXA (8 x 64 B bursts)"]
        RV0 --> MMA0["4-record MMA (8 commit) + 16-slot Barrier"]
        DXA0 -->|"128 B line"| SM0
        SM0 --> DOT0["P = 2 Paired Dot Units (2 K16 + 2 K64)"]
        MMA0 --> DOT0
        DOT0 <--> TM0["64 KiB 4-row-group TMEM (L_rd = 3, L_ACK = 3)"]
        RV0 <-->|"8x16 window"| TM0
    end

    subgraph Core1["Core 1 (mhartid = 1, SIMT_Width = 8, Warp_Max = 8)"]
        IR1["32 KiB I-RAM"] --> RV1["8-lane RV64 SIMT Core"]
        RV1 <--> L11["16 KiB Private L1D"]
        RV1 <-->|"LSU"| SM1["64 KiB 32-bank SMEM"]
        RV1 --> DXA1["8-entry DXA (8 x 64 B bursts)"]
        RV1 --> MMA1["4-record MMA (8 commit) + 16-slot Barrier"]
        DXA1 -->|"128 B line"| SM1
        SM1 --> DOT1["P = 2 Paired Dot Units (2 K16 + 2 K64)"]
        MMA1 --> DOT1
        DOT1 <--> TM1["64 KiB 4-row-group TMEM (L_rd = 3, L_ACK = 3)"]
        RV1 <-->|"8x16 window"| TM1
    end

    L10 <--> L2["128 KiB Non-blocking Cluster L2 (16 MSHRs, 64 B/cycle)"]
    DXA0 --> L2
    L11 <--> L2
    DXA1 --> L2
    L2 <-->|"512-bit AXI4 Master (16 R/W IDs, 3.20 GB/s @ 50 MHz)"| DDR["DDR[0]"]
```

| Core physical address range (exclusive end) | Target resource and translation | M3 layout and behavior |
| --- | --- | --- |
| `[0x0000_0000_0800_0000, 0x0000_0000_0801_0000)` | `64 KiB` private 32-bank SMEM | Uncached; shared by LSU, DXA, and TC (`TC > DXA > LSU`); holds on-chip M3 softmax BF16 `P` weights. |
| `[0x0000_0000_8000_0000, 0x0000_0000_8000_8000)` | `32 KiB` preloaded on-chip I-RAM | `0x8000_0000` reset vector, `0x8000_4000` completion loop; out-of-range fetches fault; zero AXI4 instruction refills. |
| `[0x0000_0001_0000_0000, 0x0000_0001_0000_0000 + ddr_bytes)` | Shared global DDR (`axi_addr = data_buffer + (paddr - 0x1_0000_0000)`) | M3 shared `74,496 B` input pool at `0x1_0000_0000` (`768 B` Q + `49,152 B` case-0/case-1 MXFP4 Keys + `12,288 B` BF16 Keys + `12,288 B` BF16 Values); shared constants at `0x1_0002_0000`; `1 MiB` per-core private workspace at `0x1_0080_0000 + mhartid * 0x0010_0000` (results at `+0x0000`, stacks at `+0x10000`). |

5. **Range checks, fault capture and drain.** Check full physical byte spans before translation. An invalid `DXA_DESC` or `DXA_ISSUE_1D` returns `UINT32_MAX` with no allocation, AXI traffic or host fault from that command. Out-of-range fetches and LSU accesses, unexpected MMIO, illegal instructions, AXI4 response errors and execution timeout latch `first_err`, `err_core_id` and `err_addr` under [cluster run control](../../../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper). Use `FENCE.GMEM` before DXA reads CPU-produced lines and before kernel completion.
   - On success require the expected CTA releases, idle cores and engines, and complete memory drain. On failure cancel core-local work, including parked waiters, and drain all accepted AXI4 traffic before reporting `done`. Discard failed output. A timeout cannot waive a pending response.
   - Test two launches without platform reset. Change a previously cached line at the same physical address, including a run that reuses the device buffer. The first read must see the new image. Also time out a warp parked after `BAR_INIT(s, 1)` and `PHASE_WAIT(s, 0)` with no producer. Stall each half of an AXI4 write in turn, restore service and check that failure waits for the matching response and permits a fresh launch.

### Synthesizable instrumentation, acceptance and measurement

1. **Synthesizable status and performance counter ports.** Export synthesizable status and performance counter ports directly from each core (`mhartid = 0, 1`) and the Cluster L2 into the U250 wrapper, latching per-CTA counter snapshots before `cta_clear` resets CTA-scoped state. Expose via AXI4-Lite:
   - Per-core and cluster-wide CTA release counts, engine idle status (scheduler, MMA queue, DXA, barrier, and TMEM window), and L1D/Cluster L2/AXI4 drain status.
   - Cluster L2 hit and miss counters (disaggregating shared input hits from misses), DXA command/burst/SMEM-line-write counters, accepted local dot-pair beat counters by format (MXFP4 K64 vs. BF16/FP16 wide K16), acknowledged 128-bit TMEM D word counters, barrier flip counters (including `MMA_COMMIT`, `ARRIVE_EXPECT_TX`, `PHASE_WAIT`, and `PHASE_TEST` polls), and concurrent `DXA+MMA` and `MMA+Window` overlap cycle counters.
2. **Stage 1 bring-up.** Run an 8-warp (`64`-thread) CTA followed sequentially by a fresh 1-warp (`8`-thread) CTA on both cores (`mhartid` = `0` and `1`), verifying via hardware readback and latched counters:
   - `mhartid` identity (`0` vs. `1`) and `THREAD_BASEID` values `0, 8, 16, 24, 32, 40, 48, 56` (`0..56` across the 8 warps).
   - 1-cycle 8-lane `SHFL.*` (`SHFL.UP`, `SHFL.DOWN`, `SHFL.BFLY`, `SHFL.IDX`) across physical lanes `0..7`.
   - `SIMTMASK` initialization to `0xff` on warp entry and `SIMTMASK = 0x00` no-op/rejection behavior.
   - Banked SMEM arbitration strictly honoring `TC > DXA > LSU` under concurrent pressure.
   - `MMA_COMMIT` + `ARRIVE_EXPECT_TX` + consumer-only `PHASE_WAIT` parking and wake without polling (`0` `PHASE_TEST` polls).
   - `cta_clear` resetting all `2,048` `(rg, col)` TMEM valid bits (`4` row groups × `512` columns), barrier slots, and DXA descriptors so the fresh 1-warp CTA observes phase `0` and completely unwritten TMEM.
3. **Stage 2 M3 two-case acceptance.** Execute `2` sequential CTAs per core (`expected_ctas_per_core = 2`, `4` CTA releases cluster-wide) under two configurations: (a) **shared inputs**, with both cores reading the shared `74,496 B` pool at `0x1_0000_0000` to verify Cluster L2 Key/KV sharing, and (b) **distinct per-core inputs**, with each core operating on independent input cases using matching local barrier/CTA IDs to verify functional and memory isolation. After completion, synchronize `data_buffer` back to the host and check each core's two 96-byte records at `0x1_0080_0000 + mhartid * 0x0010_0000 + 96 * case_id` against the reference oracle values and 96-byte record layout in [fixture.cpp](../../../integration/openbpu4/msa/fixture.cpp) and [check.py](../../../integration/openbpu4/msa/check.py): `10` stage IDs (`0..9`) at byte `0`, `3` FP32 scores at byte `40`, `2` selected block IDs at byte `52`, error word (`0`) at byte `60`, and `16` BF16 outputs at byte `64`. Require `first_err == 0`, all `4` CTA releases, idle engines, drained L1D/L2, and all AXI write responses acknowledged before host `done`.

| Category | Required per-case M3 counter verification |
| --- | --- |
| `Panel delivery` | `49` DXA commands (`41,728 B`), `652` 64-byte bursts, `326` 128-byte SMEM line writes, plus Cluster L2 hits and misses. |
| `Tensor work` | `24` MXFP4 (`M8N32K64`) + `24` BF16 (`8 × M8N32K16` QK + `16 × M8N16K16` PV) = `48` MMA commands, `320` `8 × 4` writeback slices, `5,120` accepted U250 dot-pair beats (`P=2`), and `2,560` acknowledged 128-bit TMEM D words. |
| `Synchronization and overlap` | Hardware `PHASE_WAIT` with `0` `PHASE_TEST` polls, `MMA_COMMIT` batch arrivals, `ARRIVE_EXPECT_TX` byte totals (`41,728 B`), `2` `FENCE.ASYNC.SMEM`, `1` `FENCE.GMEM`, and verified `DXA+MMA` and `MMA+Window` concurrent overlap cycles. |
| `Elapsed cycles` | First accepted `MMA` edge to last accepted final-output store edge, plus reset-release-to-DDR-drain wall time at the actual programmed clock (host PCIe/XRT transfers reported separately). |

4. **Filing results.** Record source and image hashes, build commands, bitstream identity, per-SLR resource utilization, timing constraints, routed setup and hold slack, requested vs. actual programmed clock, synthesizable counters, and DDR readback checks using the [run record](../../run-record.md) format under the main checkout's local `experiments/level3-rtl/e14-fpga/results/<run-id>/` directory.
