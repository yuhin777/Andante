# OpenBPU4 Blackwell-style Tensor Core microarchitecture

## 1. Two-core and four-core clusters

Use one cluster with **four SIMT cores for architecture simulation** and **two for the [Alveo U250 prototype](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up)**. Both targets share one square Tensor Core array. Each core runs its own CTA and owns its tensor state. The [current build](../../integration/openbpu4/README.md) connects one core directly to one full-width array. The cluster, eight-lane execution path, square array, XRT wrapper and bitstream are design targets. Neither profile is selectable in RTL yet.

| Resource | OpenBPU4SimConfig | OpenBPU4FPGAConfig |
| --- | --- | --- |
| SIMT cores per cluster | 4 | 2 |
| Warps per core × logical threads per warp | 4 × 32 | 4 × 32 |
| Physical SIMT lanes per core | 8 | 8 |
| Physical SIMT lanes per cluster | 32 | 16 |
| Eight-thread groups per full warp | 4 | 4 |
| Maximum resident threads per cluster | 512 | 256 |
| Resident CTAs per cluster | Up to 4 | Up to 2 |
| Physical output array per cluster (M × N) | 16 × 16 | 8 × 8 |
| BF16 K16 or MXFP4 K64 products per active step | 256 or 1,024 | 64 or 256 |
| K steps per square tile, either format | 16 | 16 |
| Square tiles per M32N64 MMA | 2 × 4 = 8 | 4 × 8 = 32 |
| 8 × 4 writeback fragments per square tile | 8 | 2 |
| Ideal compute cycles per MMA, exclusive access | 128 | 512 |
| Scratchpad + TMEM per core | 64 KiB + 64 KiB | 64 KiB + 64 KiB |
| Scratchpad + TMEM per cluster | 256 KiB + 256 KiB | 128 KiB + 128 KiB |

The [Virgo artifact](https://zenodo.org/records/14835069) provides two reference points. In Chipyard `aeb45170`, `VirgoHopperConfig` selects four cores and one 16 × 16 FP16 array. At `ef9c9a1a`, the U250 metasim script in FireSim `d314c785` selects `FireSimRadianceClusterSynConfig`, which resolves to two cores and one 8 × 8 FP32 array. The script runs VCS. The [paper, §5.3](https://people.eecs.berkeley.edu/~ysshao/assets/papers/virgo-asplos2025.pdf#page=11) reports U250 functional verification without identifying the bitstream configuration.

Match Virgo's core count, physical SIMT width per core and square array dimensions. OpenBPU4 keeps BF16 and block-scaled MXFP4 inputs with FP32 results. Virgo's systolic dataflow and input formats are independent of this choice. Virgo uses eight warps of eight threads per core. OpenBPU4 retains four warps of 32 threads, so it stores twice as many thread contexts per core. Account for the register files, group buffers, L1I and L1D separately when estimating area. Product counts alone cannot establish FPGA area or timing.

### Eight physical lanes per core

Keep `SIMT_Width=32` and `Warp_Max=4` as required by the [current patch](../../integration/openbpu4/openbpu3.patch). Introduce a separate physical execution width of eight for integer, FP and address generation. For group `g = 0..3`, physical lane `p = 0..7` serves logical thread `8g+p` within the warp. A full warp takes four group launches at best. Latency also depends on operand collection, stalls and writeback. The Tensor Core's physical dot rows are independent of this grouping.

- **Warp execution.** Hold the issuing warp's PC, mask and operand versions until all required groups complete. Advance a group only on acceptance. Retire once and prevent younger operations in that warp from observing partial results. Use the full logical mask for control flow and preserve inactive destinations.
- **Shuffle and memory.** Collect the original 32 source words before any shuffle destination write, including for in-place shuffles across groups. Gather addresses, store data and enables before applying the existing [warp-wide LSU rules](../../integration/openbpu4/README.md#intra-warp-64-bit-simplebus-lsu-coalescing). Preserve lane order for conflicting accesses and route load data by logical thread ID.
- **Warp commands.** Validate the full mask and uniform controls before issuing a single adapter request. Gather all 32 words into one 128-byte scratchpad store. Distribute `READ` results by logical row. For each x16 window beat, gather or distribute four eight-word groups in logical row order. Buffer a received beat until all four groups consume it. Wait for the final bank acknowledgement before reporting `ST16` success. Preserve rejection and inactive-lane behavior. A retry cannot duplicate a launch, phase credit, arrival or warp exit.

### Square Tensor Core arrays

Keep the [instruction interface](supported_instructions.md) local to a core. Each core owns its scheduler, copy engine, eight descriptors, eight phase slots, x16 window, scratchpad, TMEM, two ordered MMA records, dependency tracker, two A slots, sixteen B slots, four old-C entries and eight D credits with local writeback. Preserve the 512 TMEM columns because the M3 scale window uses columns 496–511. A core can release and relaunch a CTA while another core is active. Its final `END` waits for all its own work, including shared-array results in flight. Local release cannot clear a peer's state or reset the array.

For array side `S`, traverse the M32N64 output in row-major order over square tiles. At tile origin `(m,n)`, processing element `(i,j)` owns output `D[m+i,n+j]` relative to the destination base. At step `t = 0..15`, broadcast A along rows and B along columns. Each element forms one BF16 product at `k=t` or four MXFP4 products at `k=4t..4t+3`. Select the second pair of K32 block scales starting at step 8. Preserve the reference dot reduction, scale application, special values and rounding. Incorporate old C once per output. For BF16, retain products until the common exponent is known and [align each term before reduction](../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md#decode-align-reduce-and-pack). With C zero and nonzero products +1, −1 and 2^−26 in that order, the reference gives +0 while sequential FP32 additions retain 2^−26. Require bitwise agreement with the full-width reference before accepting either profile.

One accepted step per cycle gives a compute lower bound of `(32/S) × (64/S) × 16` cycles. With all cores continuously eligible, each core receives one tile per round, giving 512 cycles per MMA in simulation and 1,024 on U250 on average. These compute-only bounds exclude operand stalls, reduction, writeback and drain. A SIM tile reserves all eight D credits, so the next tile on that core must wait for all eight to return. The SIM target halves BF16 and MXFP4 product throughput relative to the existing 8 × 4 full-dot RTL. The U250 target preserves the product throughput of the earlier 1 × 4 full-dot proposal.

### Tile admission and writeback

1. Stage a full tile per requesting core. Stage commands in local issue order. Consume A and B by tile coordinates and release each buffered operand after its last staging use. For accumulation, drain the four-entry C FIFO into tile storage as fragments arrive. A 16 × 16 tile needs eight 128-byte C fragments, so waiting for all eight in the FIFO would deadlock. Overwrite uses positive zero.
2. At a free tile boundary, arbitrate round-robin among cores with staged inputs and enough free local D credits. On acceptance reserve eight credits for SIM or two for U250, capture the owner, record, tile coordinates, format and inputs, then rotate priority. Only the winner advances its tile cursor. Keep the owner through all 16 accepted steps and result drain. A continuously eligible core waits behind at most three peer grants in SIM or one on U250.
3. Buffer the completed square and enqueue one 8 × 4 fragment at a time into the owner's reserved D entries. Hold the tile until the last fragment transfers. Order fragments by row then column within the tile. Each fragment writes eight 128-bit words. Each MMA still writes 64 fragments and receives 512 word acknowledgements. Route all results and events by core ID and local record, including when two cores use identical local tags.
4. Track an eight-word acknowledgement mask per logical fragment and record. At local fragment origin `(r,c)`, use ID `16 × (r/8) + c/4`. The first 16 × 16 tile emits IDs 0–3 and 16–19. After the fifth fragment completes, ID 4 is still unwritten. The existing [linear prefix counter](../../rtl/vortex_blackwell/vbw_dep_tracker.sv) would release it too early. Gate overlapping old-C and TMEM A reads on the exact older fragments starting the edge after their last acknowledgements. Keep full-command waits for overlapping scales and retire in local command order.

### Physical planning

Target one XRT-managed RTL kernel on `xilinx_u250_gen3x16_xdma_4_1_202210_1` at 50 MHz (20 ns) with AXI4-Lite control and one 512-bit AXI4 master to `DDR[0]`. Use one 32 KiB instruction RAM per core and a separate 256 KiB DDR image per core. Retain `NUM_WIN_PORTS=1`, `LOCAL_MEM_BYTES=65536`, `BAR_ADDR_W=8`, `L_ACK=3` and `ENABLE_TEST_STALLS=0` per core. The adapter zero-extends the valid bit and three-bit phase slot onto the local eight-bit event channel. Carry core identity separately.

Use the dynamic region of the [U250 XDMA 4_1 platform](https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U250-Gen3x16-XDMA-4_1-Platform). The four regions together offer about 1,456K LUTs, 2,915K registers, 2,384 block RAM tiles, 1,068 UltraRAMs and 10,634 DSPs after the platform is installed. Check each super logic region (SLR) separately. Start the DDR bridge near `DDR[0]` in SLR0. Inspect crossings on the 1,024-bit scratchpad and FP window paths before constraining the array placement. The platform's 300 MHz default is independent of the [requested kernel clock](https://docs.amd.com/r/2023.2-English/ug1393-vitis-application-acceleration/Identifying-Platform-Clocks).

One **packing estimate** uses 64 payload bits per [512 × 72 simple dual-port RAMB36](https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/Block-RAM-Summary). The 512 × 1,024-bit scratchpad uses 16 blocks in parallel. The sixteen independent 256 × 128-bit TMEM banks use two each, leaving half the depth unused. A 4,096 × 64-bit instruction store uses eight more. These memories total **56 blocks per core and 112 for two cores** under this mapping. Caches, register files, buffering, replication and the platform interconnect add cost. Check actual inference, read latency and byte enables after synthesis. Inspect both physical arithmetic paths, the lane shuffle multiplexers and the warp-wide LSU store-mask chain in the timing and utilization reports.

## 2. Data flow and ownership

The [OpenBPU3-SM integration](../../integration/openbpu4/README.md) replaces the legacy `MAT4X4` unit with [openbpu4_tc](../../rtl/openbpu4/openbpu4_tc.sv). The adapter connects the warp execution unit to the same [tensor backend](../../rtl/vortex_blackwell/vbw_subsystem_top.sv) as Vortex. The diagram shows the existing single-core datapath with the proposed DDR bridge. In a cluster, the dot array and DDR bridge are shared across core instances. Sections 2 and 3 give single-core, full-width timings. The proposed clusters use the [tile schedule](#tile-admission-and-writeback) in section 1. The slice issue and completion edges below apply only to the existing RTL. Dashed arrows show completion and scheduling events.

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

- **Eight-lane execution.** Compare against the full-width core with in-place shuffles across lanes 7 and 8 and lanes 0 and 31, masked destinations, conflicting stores across groups and a stalled final group. Check all 32 TMEM rows and one acceptance per warp command.
- **Square arrays.** Check both tile grids, every K index, the step 7 to 8 scale change, cancellation, overwrite and accumulation. Stall the fifth SIM fragment and verify that ID 4 remains blocked even after ID 16 completes. Check all 512 word acknowledgements.
- **Cluster isolation and progress.** Exercise both profiles with matching local tags, distinct inputs and mixed formats. Stall one writeback, release and relaunch a peer CTA, and verify fair grants, one result per fragment and owner-only phase flips. Compare every output against the single-core reference.
- **Operand and result coverage.** Exercise both formats, both A sources, overwrite and accumulation. Check all 2,048 cells, unequal K32 scales, last legal bases, rejected overlaps, unaligned windows and preservation of inactive lanes. Check that TMEM A generates zero scratchpad A reads.
- **Ordering and backpressure.** Hold a third MMA at a full queue, delay the oldest completion and check next-edge reuse. Stall a scratchpad response and a window write acknowledgement. Check held payloads, one response per request and no duplicate bank writes.
- **Shared state.** Run the two copy orders and the conflicting example above. Test coincident credits, late waits, duplicate arrivals, staggered warp exits and CTA isolation. Verify that the final release follows all outstanding operations.
- **Workload.** Run the [two-case M3 replay](../../integration/openbpu4/msa/README.md). Check the scores, selected IDs, output bits, command order and overlap against the independent reference. Keep simulated core cycles, routed timing and board readback as separate evidence.
