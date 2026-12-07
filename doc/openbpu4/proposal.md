# OpenBPU4 Blackwell-style Tensor Core microarchitecture

## 1. First Alveo U250 configuration

Build **one complete OpenBPU4 SM with one Tensor Core** for the first [E14 board run](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up). Run the two reduced MiniMax M3 sparse-attention cases on the same image. Each case uses one warp. A separate four-warp program checks that another warp can advance while a consumer waits. The [instruction contract](supported_instructions.md) applies to both programs.

The core and tensor path exist in RTL. The U250 wrapper, memory bridge, host software and bitstream are proposed work. Frequency, utilization and board execution remain unverified.

| Resource | First build | Reason |
| --- | --- | --- |
| Board and tool flow | Alveo U250, `xilinx_u250_gen3x16_xdma_4_1_202210_1`, one XRT-managed RTL kernel, one **50 MHz** user clock (20 ns target) | Keep NutCore, the tensor path and the kernel side of the bridge in one clock domain. Start with a relaxed timing constraint for the wide operand paths. |
| SIMT core | One two-issue RV64 NutCore with the FPU, existing L1I and L1D, one resident CTA, four hardware warp slots × 32 lanes | The [host patch](../../integration/openbpu4/openbpu3.patch) requires four slots and 32 lanes. The FP window uses the second issue port's register-file read resources. Launching fewer warps only changes occupancy. |
| Tensor Core | One 8 × 4 array, 32 BF16 K16 and 32 block-scaled MXFP4 K64 dot lanes, one shared issue port, FP32 C and D | The same core scores in MXFP4 and computes attention in BF16. All 32 outputs of a slice use the same format. |
| Command and operand state | Two ordered MMA records, two A slots, sixteen B slots, four old-C entries and eight D credits | A second command can fetch operands while the first drains. Both share one writeback path. |
| CTA storage | Private 64 KiB scratchpad, separate 64 KiB TMEM, one x16 register window, eight copy descriptors and eight phase slots | The M3 kernel uses TMEM columns 496–511 for its scale window. The two stores have different addressing and ports. |
| Boot and data | 32 KiB on-chip instruction RAM, one 256 KiB data image in `DDR[0]`, one 512-bit AXI4 master and AXI4-Lite control | Preserve the existing kernel address map and include real DDR service in the run. L1D and the copy engine share the core's 64-bit data port. |

Keep the [backend parameters](../../rtl/vortex_blackwell/vbw_subsystem_top.sv) at `NUM_WIN_PORTS=1`, `LOCAL_MEM_BYTES=65536`, `BAR_ADDR_W=8`, `L_ACK=3` and `ENABLE_TEST_STALLS=0`. The adapter zero-extends a four-bit tag (valid bit and three-bit slot ID) onto the eight-bit event channel. The [package constants](../../rtl/vortex_blackwell/vbw_pkg.sv) fix the array width and queue depths. Changing `LOCAL_MEM_BYTES` alone changes descriptor bounds while the adapter still instantiates 512 scratchpad lines.

### What carries over from Virgo

[Virgo, Table 2 and §5.3](https://people.eecs.berkeley.edu/~ysshao/assets/papers/virgo-asplos2025.pdf#page=10) describe one cluster, eight warps of eight lanes per core, 128 KB of shared memory and one cluster matrix unit with a 16 × 16 FP16 or 8 × 8 FP32 array and 32 KB of accumulator memory. The authors matched arithmetic capacity across their comparison designs. They used FireSim on a U250 for functional verification and a 16 nm flow for the 400 MHz synthesis study.

For OpenBPU4, scale the number of SMs first. A single SM preserves the 32-lane warp interface and the [Vortex backend timing](../vortex_blackwell/proposal.md#issue-traces). OpenBPU4 splits storage between two independent 64 KiB memories. DXA writes the scratchpad, while the dot array writes TMEM. Halving the physical output width at fixed K would double the issue cycles per tile from 64 to 128 under ideal service. That change would require new scheduling, buffer-release and writeback logic.

For a future comparison, match physical K16 and K64 unit counts, scratchpad service and external bytes per core cycle across designs. This one-SM run targets the native path with software selection. The [two-core Andante comparison](../../experiments/level3-rtl/e13-ppa/README.md#arithmetic-and-reuse-controls) also needs a shared indexer and its storage, which are outside this image.

### Physical planning

Use the dynamic region of the [U250 XDMA 4_1 platform](https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U250-Gen3x16-XDMA-4_1-Platform). The four regions together offer about 1,456K LUTs, 2,915K registers, 2,384 block RAM tiles, 1,068 UltraRAMs and 10,634 DSPs after the platform is installed. Check each super logic region (SLR) separately. Start the DDR bridge near `DDR[0]` in SLR0. Inspect crossings on the 1,024-bit scratchpad and FP window paths before constraining the array placement. The platform's 300 MHz default is independent of the [requested kernel clock](https://docs.amd.com/r/2023.2-English/ug1393-vitis-application-acceleration/Identifying-Platform-Clocks).

One **packing estimate** uses 64 payload bits per [512 × 72 simple dual-port RAMB36](https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/Block-RAM-Summary). The 512 × 1,024-bit scratchpad uses 16 blocks in parallel. The sixteen independent 256 × 128-bit TMEM banks use two each, leaving half the depth unused. A 4,096 × 64-bit instruction store uses eight more. These three memories total **56 blocks** under this mapping. Caches, register files, buffering, replication and the platform interconnect add cost. Check actual inference, read latency and byte enables after synthesis. Inspect both physical arithmetic paths, the lane shuffle multiplexers and the 32-lane LSU store-mask chain in the timing and utilization reports.

## 2. Data flow and ownership

The [OpenBPU3-SM integration](../../integration/openbpu4/README.md) replaces the legacy `MAT4X4` unit with [openbpu4_tc](../../rtl/openbpu4/openbpu4_tc.sv). The adapter connects the warp execution unit to the same [tensor backend](../../rtl/vortex_blackwell/vbw_subsystem_top.sv) as Vortex. Solid arrows show command and data flow in the proposed U250 system. Dashed arrows show completion and scheduling events.

```mermaid
flowchart TB
    Mem["U250 DDR bridge"] <--> Bus["64-bit SimpleBus arbiter"]
    L1["Warp LSU and L1D"] <--> Bus
    Bus --> Copy["Panel copy engine"]
    Issue["OpenBPU4 warp adapter"] -->|"COPY or DXA"| Copy
    Issue -->|"STORE"| SP["64 KiB scratchpad"]
    Issue -->|"MMA"| Q["Two ordered records"]
    Copy -->|"128 B line"| SP
    SP --> Fetch["Operand buffers"]
    Q --> Fetch
    Fetch --> Array["8 × 4 dot array"] --> WB["D FIFO"] --> TM["64 KiB TMEM"]
    TM -->|"A, scales and old C"| Fetch
    RF["Warp f0–f15"] <-->|"x16 window"| TM
    TM -.->|"D acknowledgements"| Retire["In-order MMA completion"]
    Retire -.-> Phase["CTA phases"]
    Copy -.->|"Final line write"| Phase
    Phase -.->|"Park or wake"| Scheduler["Warp scheduler"]
```

With no active CTA, a valid `START` reserves the CTA at retirement and records the warp count before allocation. A nested `START` advances without a new allocation. The warps share the scratchpad, TMEM, descriptors and phases. Each keeps private integer and FP registers. The scheduler counts every accepted warp, including those awaiting allocation. An intermediate `END` may retire while a peer is parked. The last `END` waits until the backend and copy engine are idle, the adapter is back in `IDLE` and no warp is parked. CTA release clears descriptor validity, TMEM writer bits and phase state. Software initializes scratchpad bytes before first use in every CTA.

On a rising edge, a request transfers when both valid and ready are high. The execution unit presents the warp ID, mask, operation and two vectors of 32-bit words only at the head of the warp's queue, with no flush or CTA clear. It holds the instruction tag until the corresponding response transfers. The adapter has one request in service and holds its response stable under backpressure. For a simple request accepted on edge `e`, the earliest response handshake is `e+1` and the next adapter request can transfer on `e+2`. A successful MMA response reports **admission**. Its record stays live until the backend delivers completion.

### Copy and compute overlap

The [panel engine](../../rtl/openbpu4/openbpu4_panel_copy.sv) takes a snapshot of the source, destination and length on acceptance. It requests one 64-byte burst, takes eight ordered 64-bit beats and then requests the next burst. The sixteenth accepted beat supplies the high word of a 128-byte line. The last line write both publishes the line and credits the bound phase. The engine can accept a new copy on the next edge if the adapter and backend permit it.

The copy engine and warp stores share one scratchpad write port. The backend has a separate synchronous 128-byte read port. An accepted read on `e` returns its data and tag together for use on `e+1` under normal service. The scratchpad lies outside the LSU address space. A warp stages computed values through `STORE`. DXA reads physical memory alongside L1D, so keep input panels immutable during the run.

| Work already active | What the adapter can admit once it is idle |
| --- | --- |
| Panel copy only | An MMA whose scratchpad inputs miss the entire destination range. A warp store also needs a disjoint line and a cycle without a copy write. Another copy or `WAIT_COPY` waits through the last line write. |
| MMA only | A second MMA if a record is free, phase operations, descriptor programming or a legal `WAIT_COPY`. New copies, scratchpad stores, `WAIT`, scalar reads and register windows wait for backend drain. |
| Copy and MMA | Both sets of restrictions apply. A phase can collect both completions on one edge. |

**Launch order matters.** With bytes `[0,3072)` ready, launch a copy to `[3072,6144)`, then issue an MMA using A at 0 and B at 1,024. The MMA may issue slices during the copy. Reversing the two requests makes that same copy wait for the MMA to drain. If the MMA instead reads B at 4,096, it must wait until the edge after the final copy write. [The score loop](../../integration/openbpu4/msa/kernel.cpp) uses the first ordering and waits for both phases before consuming the upper panel.

A 3,072-byte panel requires 48 request edges and 384 return edges. The engine cannot request and receive on the same edge. With immediate grants and consecutive responses starting one edge after each request, the last write is **432 cycles after launch**. At 50 MHz that gives a predicted upper bound of about 356 MB/s of panel payload before arbitration or DDR latency. An MMA needs 64 ideal slice issues. Even uninterrupted issue of one MMA cannot hide the transfer of a fresh panel. Measure copy stalls and actual overlap separately.

## 3. Tensor execution and result visibility

For zero-based slice `s = 16g + j`, the [dot array](../../rtl/vortex_blackwell/vbw_dot_array.sv) computes rows `8g..8g+7` and columns `d+4j..d+4j+3`. Four row groups and sixteen column groups cover 2,048 FP32 outputs. One ready issue consumes 512 BF16 products or 2,048 E2M1 products. Every lane instantiates both arithmetic paths. The scheduler selects one format per edge.

| [Buffer](../../rtl/vortex_blackwell/vbw_operand_buffers.sv) | Payload | Release event |
| --- | --- | --- |
| A | 2 × 256 B with 16 B of scales per slot | Issue of column group 15 frees the current eight rows. Older refills retain priority. TMEM A uses two four-column reads per row group and no scratchpad A reads. |
| B | 16 × 128 B with 8 B of scales per slot | Slice `48+j` consumes slot `j` for the fourth and last time. |
| C | 4 × 128 B | An accumulating issue consumes the assembled FIFO head. Overwrite supplies FP32 +0. |
| D | 8 × 128 B, including reservations for in-flight results | Issue reserves a credit. Grant of the last outstanding bank write frees the head. Acknowledgements are tracked separately. |

A released A or B slot can first be claimed on the following edge. In the [two-overwrite example](../vortex_blackwell/proposal.md#issue-traces), older slices issue on edges 0–63. B slot 0 is last read on 48 and becomes eligible on 49. The younger A halves occupy the read port on 48–49, so B slot 0 receives its grant on 50 and its data on 51. A delayed return holds its own reservation. With ready operands and a D credit, the younger command can start on 64 while older D writes drain.

[TMEM](../../rtl/vortex_blackwell/vbw_tmem_partition.sv) holds 32 rows × 512 columns of 32-bit cells. For row `r` and column `c`, the [mapping](../../rtl/vortex_blackwell/vbw_pkg.sv) selects group `c[2] XOR r[3]`, bank `r[2:0]` within the group, word `{r[4:3], c[8:3]}` and cell `c[1:0]`. Each bank grants one read and one write per edge to different words. A same-word write defers the read. With test stalls disabled, a granted read is usable by the dot path three edges later and a granted write returns its acknowledgement three edges later.

### From the last issue to reuse

Let the oldest legal command issue its final slice on edge `e`. Assume that the FIFO holds no older entry after `e+5`, all eight bank writes receive immediate grants together and the event sink is ready.

| Rising edge | Observable event |
| --- | --- |
| `e+5` | The dot result and its record and slice tags enter the [D FIFO](../../rtl/vortex_blackwell/vbw_d_writeback.sv). |
| `e+6` | All eight 16-byte writes transfer. Under partial service the head retries only ungranted words. |
| `e+7` | The returned D credit can authorize another issue. |
| `e+9` | The [dependency tracker](../../rtl/vortex_blackwell/vbw_dep_tracker.sv) samples the final eight acknowledgements, bringing this command to 512. |
| `e+10` | The [queue](../../rtl/vortex_blackwell/vbw_cmd_queue.sv) delivers the oldest event. Its phase can flip on this edge. A full queue still blocks a third command on this edge. |
| `e+11` | The freed record can accept the waiting command. |

A younger old-C or TMEM A read of an overlapping 8 × 4 block becomes eligible for a grant on the edge after that block's last acknowledgement. A younger scale read inside older D becomes eligible on the edge after all 512 acknowledgements. Both still require arbitration and the three-edge read latency. D writes leave the FIFO in order. A warp reading a shared destination after two overwrites sees the final writer. Save an intermediate result before submitting its replacement.

The [phase unit](../../rtl/openbpu4/openbpu4_phases.sv) combines accepted arrivals and both completion credits before deciding whether to flip. For example, a slot with all arrivals, two pending events and phase 0 receives the MMA and copy credits on `e`. The count becomes zero and phase 1 takes effect. A warp waiting on 0 wakes, and a new `PHASE_WAIT` on 0 accepted on that edge never parks. A `TEST` accepted instead samples the old bit and returns 0. A parked warp blocks its own fetch and issue while its peers remain eligible.

## 4. Acceptance

Run RTL checks exclusively on the RTX 5080 host. The [full-core and adapter suites](../../test/openbpu4/README.md) specify the commands and directed cases. Use the [E14 procedure](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up) for the additional board checks.

- **Operand and result coverage.** Exercise both formats, both A sources, overwrite and accumulation. Check all 2,048 cells, unequal K32 scales, last legal bases, rejected overlaps, unaligned windows and preservation of inactive lanes. Check that TMEM A generates zero scratchpad A reads.
- **Ordering and backpressure.** Hold a third MMA at a full queue, delay the oldest completion and check next-edge reuse. Stall a scratchpad response and a window write acknowledgement. Check held payloads, one response per request and no duplicate bank writes.
- **Shared state.** Run the two copy orders and the conflicting example above. Test coincident credits, late waits, duplicate arrivals, staggered warp exits and CTA isolation. Verify that the final release follows all outstanding operations.
- **Workload.** Run the [two-case M3 replay](../../integration/openbpu4/msa/README.md). Check the scores, selected IDs, output bits, command order and overlap against the independent reference. Keep simulated core cycles, routed timing and board readback as separate evidence.
