# OpenBPU4 Blackwell-style baseline microarchitecture

OpenBPU4 defines a Blackwell-style RV64 SIMT baseline across two cluster configurations: **four eight-lane cores for architecture simulation (`OpenBPU4SimConfig`)** and **two eight-lane cores for the [Alveo U250 prototype](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up) (`OpenBPU4FPGAConfig`)**. Both profiles execute the identical eight-lane ISA and compiled binary image, using core-private paired dot units, four-row-group Tensor Memory (`TMEM`), unified 32-bank Shared Memory (`SMEM`), pipelined 64-bit `DXA`, a shared non-blocking Cluster L2 cache (`WT-WNA`), decoupled `MMA_COMMIT` tracking, and 16-slot byte/arrival barriers, detailed in the [RTL module specifications](rtl_specs/top/openbpu4_cluster_top.md#module-index). The [historical 32-lane prototype](../../integration/openbpu4/README.md) is retained only as an archival build reference and is superseded by this specification.

## 1. Two-core and four-core clusters

Each core hosts one active Cooperative Thread Array (CTA) of 1–8 warps (`8 × 8 = 64` threads per core), private tensor state, and private paired dot arithmetic. Cores execute independently without inter-core tensor arbitration and share a coherent Cluster L2 backing global DDR memory.

| Resource | `OpenBPU4SimConfig` | `OpenBPU4FPGAConfig` (Alveo U250 @ 50 MHz / 20 ns) |
| --- | --- | --- |
| SIMT cores per cluster | `4` | `2` |
| Warps per core × logical threads per warp | `8 × 8` (`64` threads/core; `256` cluster threads; `1` CTA of `1..8` warps/core) | `8 × 8` (`64` threads/core; `128` cluster threads; `1` CTA of `1..8` warps/core) |
| Physical SIMT lanes per core / cluster | `8 / 32` | `8 / 16` |
| Paired dot units per core (`P`) | `4` wide `K16` + `4` `MXFP4 K64` | `2` wide `K16` + `2` `MXFP4 K64` |
| Paired dot units per cluster | `16` wide `K16` + `16` `MXFP4 K64` | `4` wide `K16` + `4` `MXFP4 K64` |
| BF16 or FP16 products/cycle, core / cluster | `64 / 256` | `32 / 64` |
| MXFP4 products/cycle, core / cluster | `256 / 1,024` | `128 / 256` |
| Architectural MMA shapes (identical ISA & binary) | `M8N8`, `M8N16` (primary), `M8N32` (`K16` BF16/FP16, `K64` MXFP4) | `M8N8`, `M8N16` (primary), `M8N32` (`K16` BF16/FP16, `K64` MXFP4) |
| Ideal issue cycles per `M8N8` / `M8N16` / `M8N32` | `16 / 32 / 64` | `32 / 64 / 128` |
| Ideal issue cycles for tiled `M32N64` (1 core / cluster via `mhartid`) | `512 / 128` | `1,024 / 512` |
| Banked SMEM + TMEM per core | `64 KiB + 64 KiB` | `64 KiB + 64 KiB` |
| Banked SMEM + TMEM per cluster | `256 KiB + 256 KiB` | `128 KiB + 128 KiB` |
| Preloaded I-RAM + private L1D per core | `32 KiB + 16 KiB` | `32 KiB + 16 KiB` |
| Shared non-blocking Cluster L2 | `256 KiB` (`64 B/cycle`, `16` MSHRs, `WT-WNA`) | `128 KiB` (`64 B/cycle`, `16` MSHRs, `WT-WNA`, 512-bit AXI4 master to `DDR[0]`) |

These cluster sizes align directly with two reference points in the [Virgo artifact](https://zenodo.org/records/14835069): in Chipyard `aeb45170`, `VirgoHopperConfig` selects 4 cores with an `8 × 8` warp geometry and a `16 × 16` FP16 array (`256` MACs/cycle), while at `ef9c9a1a` the FireSim `d314c785` VCS metasim script selects `FireSimRadianceClusterSynConfig` with 2 cores and an `8 × 8` FP32 array (`64` MACs/cycle), matching the U250 functional verification point in [paper §5.3](https://people.eecs.berkeley.edu/~ysshao/assets/papers/virgo-asplos2025.pdf#page=11). OpenBPU4 preserves Virgo's cluster core counts (`4` and `2`), `8 × 8` warp capacity, 8 physical lanes per core, and cluster-wide wide MAC rates (`256` and `64` products/cycle) while moving dot arithmetic inside each core.

Every OpenBPU4 paired dot unit joins a physically separate wide `K16` datapath and `MXFP4 K64` datapath, preserving exact **1:1 `K16 : K64` unit parity** (`4 + 4` per core on `OpenBPU4SimConfig`, `2 + 2` per core on `OpenBPU4FPGAConfig`) with Allegro-Lite (`32 + 32`). Because `K16` and `K64` occupy independent pipelines, an SM120-style autonomous per-core Andante indexer can claim each core's `P` `K64` units (fed from private indexer SRAM and the shared Cluster L2 after reading a `128 B` descriptor from Banked SMEM) to score and select the current query tile while the resident CTA concurrently executes `K16` attention on the preceding tile—independent of whether the cluster has 2 or 4 cores (contrast the earlier two-core Vortex cluster design in [andante-vortex](../andante-vortex/proposal.md), where `16` or `4` `K64` units correspond to `8` or `2` tandem `D=128` lanes at equal FP4 arithmetic count).

### Eight-lane SIMT cores

Each core sets `SIMT_Width = 8` and `Warp_Max = 8` (`64` resident threads per core), establishing a **1:1 correspondence between physical SIMT lanes `0..7` and logical threads `0..7`** within every warp. All eight lanes of a warp issue and execute together on a single clock beat without multi-beat lane folding.

- **Core and thread identification.** Reading `mhartid` (`0xf14`) returns the zero-based core ID (`0..3` on `OpenBPU4SimConfig`, `0..1` on `OpenBPU4FPGAConfig`), allowing identical instruction images to partition work across cores in software. `LANE_ID` returns physical/logical lane index `0..7`. `START_WARP` accepts a uniform count in `rs1` (`0..1` launches `1` warp; `2..8` launches `2..8` warps) when no CTA is active and assigns CSR `THREAD_BASEID` (`0x00e`) to `8 * wid` (`0, 8, ..., 56`), yielding CTA thread IDs `0..63` via `THREAD_BASEID + LANE_ID`. Nested `START_WARP` instructions advance without allocating a new CTA. Each warp retires via `END_WARP`; intermediate warps exit independently while the final exiting warp drains all decoupled core engines (`MMA`, `DXA`, `TMEM` windows, and commit barriers) and asserts `cta_clear`, resetting CTA validity and barrier state before a successor CTA can launch.
- **Active lane mask (`SIMTMASK`).** CSR `SIMTMASK` (`0x00a`) holds an 8-bit lane mask `[7:0]`, hardware-initialized to `0xff` on reset and upon `START_WARP` allocation. A value of `0x00` uniformly means zero active lanes across all instructions: scalar/SIMT ALU, FPU, LSU, and `SHFL.*` operations execute as a clean no-op preserving all architectural registers and memory state, whereas `funct7 = 0, 1` commands require `SIMTMASK == 0xff` and reject any `SIMTMASK != 0xff` (including `0x00`) by writing `UINT32_MAX` into `rd` across all 8 lanes while leaving all architectural state (`SMEM`, `TMEM`, `f0..f15`, descriptors, queues, and barriers) untouched.
- **One-cycle shuffle crossbar.** `SHFL.UP`, `SHFL.DOWN`, `SHFL.BFLY`, and `SHFL.IDX` traverse an 8-lane crossbar over lanes `0..7` in a single cycle, reading pre-instruction source registers across all 8 lanes before writing active destinations and falling back to the issuing lane's own word when the computed source lane is out of bounds or inactive in `SIMTMASK`.
- **One-cycle LSU coalescing.** The 8-lane LSU coalesces aligned per-lane memory accesses up to an `8 × 8 B = 64 B` contiguous span (matching one `64 B` cache/bus line beat) in a single cycle, while strictly preserving ascending lane order `0..7` when serializing bank conflicts, uncached MMIO operations, or traps/faults.

### Paired dot units and M8 MMA shapes

Each core owns `P` paired `(wide K16, scaled K64)` dot units (`P = 4` on `OpenBPU4SimConfig`, `P = 2` on `OpenBPU4FPGAConfig`) feeding a shared `128 B` slice assembler. The `wide K16` datapath implements [BF16/FP16 decode, align, reduce and pack](../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md#decode-align-reduce-and-pack) with runtime 1-bit dtype selection (`BF16` or `FP16`) producing an `FP32` result. The `MXFP4 K64` datapath implements [scaled FP4 arithmetic](../allegro/rtl_specs/dot/blackwell_fp4_dot.md), reducing two `K32` `UE8M0` scale groups (`K0–31` in bits `[7:0]`, `K32–63` in bits `[15:8]`) per `K64` vector into `FP32`. Both profiles execute the identical architectural `M8` shapes defined in [supported instructions](supported_instructions.md):

| MMA shape | `8 × 4` slices (`S`) | Outputs (`FP32` cells / bytes) | A operand (`SMEM` or `TMEM`) | B operand (`SMEM`) | `MXFP4` scales (`A + B` in `TMEM`) | Ideal cycles (`SIM` `P=4` / `U250` `P=2`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `M8N8` | `2` | `64` / `256 B` | `256 B` SMEM A or `8`-col TMEM A | `256 B` | `16 B + 16 B` | `16 / 32` |
| `M8N16` (primary) | `4` | `128` / `512 B` | `256 B` SMEM A or `8`-col TMEM A | `512 B` | `16 B + 32 B` | `32 / 64` |
| `M8N32` | `8` | `256` / `1,024 B` | `256 B` SMEM A or `8`-col TMEM A | `1,024 B` | `16 B + 64 B` | `64 / 128` |

`M8N16` is the primary MMA shape because its `8 × 16` output tile (`8` rows × `16` columns) aligns 1:1 with the 8-lane × 16-register `LD16`/`ST16` TMEM window (`f0–f15`). Because `M8N8`, `M8N16`, and `M8N32` share fixed 8-row descriptors and `K16`/`K64` operand packing, identical kernel binaries execute unchanged on both four-core and two-core clusters.

For a software-tiled `M32N64` workload (`32 × 64 = 2,048` FP32 outputs partitioned into `4` row groups × `2` `M8N32` tiles = `8` `M8N32` commands), executing all 8 tiles on one core takes `512` ideal issue cycles on `OpenBPU4SimConfig` and `1,024` on `OpenBPU4FPGAConfig`. Partitioning row groups across cores via `mhartid` reduces ideal tile time to **`128` cycles** on the 4-core SIM cluster (`1` row group × `2` `M8N32` tiles per core) and **`512` cycles** on the 2-core U250 cluster (`2` row groups × `2` `M8N32` tiles per core).

### TMEM row groups, operand buffers and folding

Each core's `64 KiB` TMEM stores `32 rows × 512 columns` of 32-bit cells (`FP32` outputs, packed TMEM A vectors, or MXFP4 scales), physically implemented as **16 independent `256 × 128-bit` `1R1W` banks** organized into two bank groups of 8 banks with 32-bit per-cell write enables. For logical `(row, col)` (`row` in `0..31`, `col` in `0..511`):

| Physical TMEM field | Logical address bits | Range |
| --- | --- | --- |
| Bank group | `col[2] ^ row[3]` | `0..1` |
| Bank within group | `row[2:0]` | `0..7` |
| Word address within bank | `{row[4:3], col[8:3]}` | `0..255` |
| 32-bit cell within 128-bit word | `col[1:0]` | `0..3` |

Each TMEM bank accepts at most one read and one write per cycle to distinct words; a same-word write defers the read without forming a combinational path from read arbitration to write grant. Under normal service, TMEM read latency is `L_rd = 3` cycles and write acknowledgement latency is `L_ACK = 3` cycles.

TMEM is logically partitioned into **4 row groups `rg = 0..3`** covering rows `8*rg + 0 .. 8*rg + 7` (`row[4:3] == rg`). For any 4-column-aligned `8 × 4` block at `(rg, col_base)` (`col_base[1:0] == 2'b00`), `row[3]` and `col[8:2]` are invariant across all 32 cells while `row[2:0]` sweeps `0..7` and `col[1:0]` sweeps `0..3`. Every `8 × 4` block therefore maps to **one identical word address `{rg, col_base[8:3]}` across all 8 banks of a single group `col_base[2] ^ rg[0]`**, transferring `128 B` in a **single cycle with zero multi-round partial writes**. Consecutive 4-column slices alternate between bank groups `0` and `1` as `col[2]` toggles.

A **`2,048`-bit validity bitmap `valid_q[3:0][511:0]`** tracks written columns per row group (`rg = 0..3`, `col = 0..511`). Hardware sets `valid_q[rg][d + c]` (`c = 0..N-1`) upon legal `MMA` admission and sets `valid_q[rg][base + j]` (`j = 0..15`) on the final bank acknowledgement of `ST16(rg, base)`. Rejected operations leave `valid_q` unchanged, and `cta_clear` resets all 2,048 bits to zero. Per-row-group tracking ensures an `M8` tile written in row group `rg` never marks untouched row groups valid.

**Folding schedule.** An `M8N{N}` command (`S = N / 4` slices) executes in triple-nested order: slice `s = 0..S-1`, column `j = 0..3` outer, and row chunk `u = 0..(8/P - 1)` inner (`8` sub-slice beats per slice on SIM `P=4`, `16` on U250 `P=2`). On each accepted sub-slice beat `(s, j, u)`:
1. One B column `4s + j` (`32 B` vector + `2 B` `UE8M0` scale) broadcasts to all `P` paired dot units.
2. Each unit `p` (`0..P-1`) receives A row `P*u + p` (`P × 32 B` data + `P × 2 B` scale A total) and old-C scalar `P*u + p` (`P × 4 B`, or `FP32 +0` in overwrite mode).
3. Operands enter the 5-stage dot pipeline (`S0..S4`, initiation interval `1`), depositing `P` FP32 outputs five cycles later into the shared `128 B` slice assembler.
4. Five cycles after the slice's final beat `(j = 3, u_max)` issues, the completed `128 B` `8 × 4` D slice pushes into the D writeback FIFO.

| Operand / writeback buffer | Capacity per core | Use and release rule |
| --- | ---: | --- |
| A ping-pong buffer | `2 × 256 B + 2 × 16 B` (`544 B`) | Holds `8` A rows and `8` A scales for an entire `M8` command while the alternate slot prefetches the next command's A fragment (`256 B` SMEM or two `128 B` TMEM halves + `16 B` A scales). Released on final sub-slice issue `(S-1, 3, u_max)`. |
| B streaming ping-pong buffer | `2 × 128 B + 2 × 8 B` (`272 B`) | Holds one `4`-column (`128 B`) B slice and its `8 B` B scales for `8` SIM or `16` U250 beats while the alternate slot refills the next slice (`1` SMEM cycle + `4` TMEM B-scale words in `L_rd = 3` cycles). Released on `(s, 3, u_max)`. |
| C read FIFO | `2 × 128 B` (`256 B`) | Streams `8 × 4` old-C slices (`1` TMEM grant + `L_rd = 3` cycles) ahead of slice execution; overwrite mode injects `FP32 +0`. |
| Slice assembler | `128 B` | Collects `P` FP32 outputs per beat across `j = 0..3`, `u = 0..u_max` and pushes the assembled `8 × 4` slice to the D FIFO at `(j = 3, u_max) + 5`. |
| D writeback FIFO | `2 × 128 B` (`256 B`, `2` credits) | Credit reserved on slice start `(s, 0, 0)`; head writes `8` TMEM banks in `1` cycle and returns its credit on the edge after grant. |

**Zero-bubble credit proof and `e + 1` cross-MMA handoff.** Total operand and writeback buffering is `1,456 B` per core, yet sustains full issue bandwidth without credit stalls:
- On **SIM (`P = 4`, `8` beats/slice)**: slice `0` reserves credit 1 at `e_0` and slice `1` reserves credit 2 at `e_0 + 8`. Slice `0`'s final beat `(0, 3, 1)` issues at `e_0 + 7`, enqueues into the D FIFO at `e_0 + 12`, grants all 8 TMEM bank writes at `e_0 + 13`, and returns its D credit for issue at **`e_0 + 14`**, strictly before slice `2` requests a credit at **`e_0 + 16`** (`e_0 + 14 < e_0 + 16`).
- On **U250 (`P = 2`, `16` beats/slice)**: slice `0` reserves credit 1 at `e_0` and slice `1` reserves credit 2 at `e_0 + 16`. Slice `0`'s final beat `(0, 3, 3)` issues at `e_0 + 15`, enqueues at `e_0 + 20`, grants all 8 TMEM writes at `e_0 + 21`, and returns its credit at **`e_0 + 22`**, strictly before slice `2` starts at **`e_0 + 32`** (`e_0 + 22 < e_0 + 32`).
- **Cross-MMA issue on `e + 1`**: when command `X` issues its final sub-slice beat `(S-1, 3, u_max)` on edge `e`, its penultimate slice `S-2` has already returned its D credit at `e - 1` (SIM) or `e - 9` (U250). Because the alternate A, B, and C slots prefetch command `Y`'s initial operands while `X` executes, `Y` holds ready operands and a free D credit to issue its first sub-slice beat back-to-back on **`e + 1`**.

### Cluster memory hierarchy and U250 physical planning

All cores use full 64-bit physical addresses across `LSU`/`L1D`, `DXA` descriptors and coordinates, and Cluster `L2`:

| Byte range (exclusive end) | Size | Scope and backing store |
| --- | ---: | --- |
| `[0x0800_0000, 0x0801_0000)` | `64 KiB` | Per-core 32-bank SMEM (shared by LSU, DXA, and Tensor Core) |
| `[0x8000_0000, 0x8000_8000)` | `32 KiB` | Per-core preloaded I-RAM (loaded during reset; separate from DDR/L2) |
| `[0x1_0000_0000, 0x1_0000_0000 + ddr_bytes)` | Up to `4 GiB` | Shared global DDR via private `16 KiB` L1D, pipelined DXA, and Cluster L2 |

Each core's pipelined DXA sustains up to **`8` outstanding `64 B` bursts**, feeding the shared non-blocking Cluster L2 (`256 KiB` on SIM, `128 KiB` on U250, `64 B/cycle`, `16` MSHRs, **`WT-WNA`** with a `16`-ID AXI4 write tracker and zero dirty-line writebacks) alongside per-core `16 KiB` `WT-WNA` L1D caches (`4`-entry coalescing write buffer). On U250, the Cluster L2 connects to `DDR[0]` through one **`512-bit` AXI4 master** supporting **`16` outstanding AXI read and write IDs**. At `50 MHz` (`20 ns`), peak AXI bandwidth is `64 B/cycle × 50 MHz = 3.20 GB/s`. Sixteen in-flight `64 B` bursts (`8` bursts/core × `2` cores = `1,024 B` total) cover **`1,024 B / 3.20 GB/s = 320 ns`** by Little's Law, hiding **`> 300 ns`** of DDR4 controller latency without starving either core.

For FPGA implementation, target `xilinx_u250_gen3x16_xdma_4_1_202210_1` ([U250 XDMA 4_1 platform](https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U250-Gen3x16-XDMA-4_1-Platform)), whose dynamic region provides **`1,456K` LUTs, `2,915K` FFs, `2,384` BRAMs, `1,068` URAMs, and `10,634` DSPs**. Request a **`50 MHz` kernel clock** independently of the platform's 300 MHz default ([requested kernel clock](https://docs.amd.com/r/2023.2-English/ug1393-vitis-application-acceleration/Identifying-Platform-Clocks)), and place Cluster L2 and the 512-bit AXI4 bridge in **SLR0** adjacent to `DDR[0]` so cross-SLR wiring remains narrow.

Under UltraScale+ BRAM packing, the primary per-core SRAMs map as follows:
- **Banked SMEM (`64 KiB`, `32 × 512 × 32b`)**: `32` independent `512 × 36` `RAMB18E2` primitives = **`16` `RAMB36`** per core (with native 4-bit byte-write enables).
- **TMEM (`64 KiB`, `16 × 256 × 128b` `1R1W`)**: `2` `512 × 72` simple dual-port `RAMB36` primitives per bank (half depth unused) = **`32` `RAMB36`** per core.
- **I-RAM (`32 KiB`, `4,096 × 64b`)**: **`8` `RAMB36`** per core.

These primary arrays consume **`56` `RAMB36` per core (`112` `RAMB36` for 2 cores)**. Per-core `16 KiB` L1D caches, the `128 KiB` Cluster L2, integer/FP register files, operand/DXA/D FIFOs, and AXI interconnect add extra BRAM, URAM, and logic cost to be verified from post-synthesis utilization and timing reports.

## 2. Decoupled engines, banked SMEM and data flow

Within each core, a non-blocking router ([RTL module specifications](rtl_specs/top/openbpu4_cluster_top.md#module-index)) dispatches instructions from the 8-lane warp execution unit into four decoupled execution domains—scalar/SIMT/LSU, the Tensor Core (`MMA` queue + commit tracker), the pipelined `DXA` engine, and the `TMEM` register-window engine—coordinated by the 16-slot byte/arrival barrier unit. Solid edges carry commands and data; dashed edges carry write acknowledgements, commit completions, `COMPLETE_TX` notifications, and warp wakeups.

```mermaid
flowchart TB
    DDR["512-bit AXI4 DDR[0]"] <-->|"16 read IDs, 64 B/cyc"| L2["Cluster L2 (16 MSHRs, 64 B/cyc)"]
    L2 <--> L1D["16 KiB L1D"]
    L2 <--> DXA["8-entry DXA FIFO"]
    EXU["8-lane Warp EXU & non-blocking router"] <-->|"LSU global"| L1D
    EXU <-->|"LSU SMEM"| SMEM["64 KiB 32-bank SMEM"]
    EXU -->|"MMA"| MMAQ["4-record MMA queue"]
    EXU -->|"MMA_COMMIT"| CT["8-record commit tracker"]
    EXU -->|"DXA_DESC / DXA_ISSUE_1D"| DXA
    EXU <-->|"LD16 / ST16 / READ"| WIN["8-lane TMEM window (f0–f15)"]
    EXU <-->|"EXPECT_TX / PHASE_WAIT / TEST"| BAR["16-slot byte/arrival barriers"]
    DXA -->|"128 B line"| SMEM
    SMEM -->|"128 B/cyc"| BUF["Right-sized A/B/C buffers"]
    MMAQ --> BUF
    BUF --> DOT["P paired K16+K64 lanes + 128 B assembler"]
    DOT --> DFIFO["2-entry D FIFO"]
    DFIFO -->|"128 B/cyc"| TMEM["64 KiB 4-row-group TMEM"]
    TMEM -->|"TMEM A, scales, old C"| BUF
    WIN <-->|"8x16 window"| TMEM
    TMEM -.->|"D write ACKs"| MMAQ
    MMAQ -.->|"engine_done"| CT
    CT -.->|"ARRIVE(1)"| BAR
    DXA -.->|"COMPLETE_TX(bytes)"| BAR
    BAR -.->|"Wake parked warps"| EXU
```

### Banked SMEM and memory spaces

Each core exposes its `64 KiB` banked SMEM at `[0x0800_0000, 0x0801_0000)` as a unified memory space directly readable and writable by warp LSU loads/stores, pipelined `DXA`, and Tensor Core operand refills. Thirty-two independent `512 × 32b` banks deliver `128 B/cycle` aggregate throughput. For byte offset `off[15:0]` within SMEM:

| Physical SMEM field | Offset bits | Definition |
| --- | --- | --- |
| Word bank | `off[6:2]` | Selects one of `32` `32-bit` banks (`0..31`) |
| Line row | `off[15:7]` | Selects one of `512` `128-byte` rows (`0..511`) |
| Bank group | `off[6:4]` | Selects one of `8` four-bank (`16 B`) groups (`0..7`) |
| Byte in word | `off[1:0]` | Selects byte within the `32-bit` bank word |

Port arbitration resolves contenders in strict priority order **`TC > DXA > LSU`**, guaranteeing uninterrupted operand streaming for active `MMA` tiles ahead of `DXA` transfers (assembling pairs of `64 B` L2 returns into aligned `128 B` full-line SMEM writes across all `32` banks) and warp `LSU` requests. Non-conflicting and broadcast `LSU` accesses across lanes `0..7` complete in **1 cycle**, whereas distinct-word accesses hitting the same bank replay conflict subsets across cycles in ascending active-lane order.

SMEM (`[0x0800_0000, 0x0801_0000)`) and global DDR (`[0x1_0000_0000, ...)`) maintain explicit software-visible synchronization fences:
- **`FENCE.ASYNC.SMEM`** orders prior generic warp `LSU` stores into Banked SMEM before any younger asynchronous engine operation (`TC` MMA operand reads or `DXA` transfers) consumes those SMEM addresses.
- **`FENCE.GMEM`** drains prior warp `LSU` global-memory stores from the core's private `16 KiB` **`WT-WNA`** (`Write-Through, Write-Update-on-Hit, No-Write-Allocate`) L1D (`4`-entry coalescing write buffer) through the shared Cluster L2 (`16`-ID AXI4 write tracker) until all `DDR[0]` `BVALID` responses settle, followed by a `1`-cycle L1D clean-line flash-invalidation—establishing visibility at Cluster L2 and DRAM scope before cross-core barriers or `DXA` global-memory reads.

### Concurrent overlap and hazard interlocks

Because the non-blocking router issues directly to independent queues without coarse engine-wide locks, disjoint work across all four per-core engines overlaps freely:

| Already active work | Concurrent admission and execution rule |
| --- | --- |
| `DXA` active (`1..8` bursts) | New `MMA` commands admit and execute concurrently on any SMEM addresses (bank arbitration uses `TC > DXA > LSU`); synchronization between a producer `DXA` and consumer `MMA` uses `EXPECT_TX`/`ARRIVE_EXPECT_TX` + `PHASE_WAIT`. Additional `DXA` commands enqueue while the `8-entry DXA FIFO` has space. |
| `MMA` active (`1..4` live records) | Younger `MMA` commands admit into free queue slots and prefetch into alternate A/B/C ping-pong slots; `DXA` transfers launch and stream freely into Banked SMEM; `LD16`/`ST16`/`READ` execute concurrently on any disjoint `(rg, col)` range. |
| `LD16`/`ST16`/`READ` active | `DXA`, `MMA` (on disjoint `(rg, col)` ranges), and sibling warps' ALU/FPU/LSU/SHFL operations execute concurrently. Same-warp `f0–f15` consumers/producers are gated per register by `win_freg_busy[wid][15:0]`. |

Hazard correctness relies on targeted hardware interlocks across the producer-consumer DAG:
1. **`DXA <-> MMA`**: `DXA` writes SMEM bursts asynchronously and notifies a bound barrier slot via `COMPLETE_TX(bytes)` on final line write; `MMA` relies on `PHASE_WAIT` (for `DXA` inputs) and `FENCE.ASYNC.SMEM` (for warp-`LSU`-staged SMEM inputs). Bank-level arbitration arbitrates cycle-by-cycle collisions at `TC > DXA > LSU`.
2. **`MMA <-> MMA`**: The `4-record MMA queue` checks `valid_q[rg][col]` at admission and enforces slice-level `(rg, cb)` TMEM RAW dependencies (`TMEM A`, `old C`, and scales) and FIFO WAW ordering without stalling disjoint row groups.
3. **`Window <-> MMA` and `win_freg_busy[wid][15:0]`**: An explicit `LD16(rg, base)` or `READ` blocks only on older in-flight `MMA` records whose D destination `(rg, cb)` overlaps `[base, base+15]` (or the targeted cell), proceeding immediately for disjoint row groups or columns. Similarly, `ST16(rg, base)` waits only if an older live `MMA` has unread TMEM A/scale/old-C operands or unfinished D writes overlapping `(rg, [base, base+15])`. Conversely, an active `ST16` exports its registered window range so overlapping younger `MMA` (and `READ`) admissions stall **before checking `valid_q`** until **`e_st_ack + 1`**—even when `ST16` specifies `rd = x0` or `rd` is unread—while disjoint `(rg, col)` work continues freely. On warp `wid`, `LD16`/`ST16` sets **`win_freg_busy[wid][15:0]`** in the per-warp FP register scoreboard; younger instructions from warp `wid` stall only if they reference a busy `f[j]`, clearing each bit as `ST16` captures `f[j]` or `LD16` writes back `f[j]`, while other warps and independent registers continue executing without stalls.

Together, these mechanisms sustain full **3-way pipeline overlap (`DXA(t+1) + MMA(t) + LD16/ST16(t-1)`)** on a single core: while `LD16(t-1)` drains tile `t-1`'s completed row group out of TMEM (or `ST16` writes updated scales), `MMA(t)` executes tile `t` across the paired dot units, and `DXA(t+1)` concurrently streams tile `t+1` from Cluster L2 / `512-bit AXI4` into Banked SMEM.

## 3. Slice timing, dependency tracking and barriers

### From the last sub-slice issue to record retirement

Let edge `e` be the rising edge on which the oldest command in the `4-record MMA queue` issues its final sub-slice beat `(s = S-1, j = 3, u = u_max)` into the 5-stage dot pipeline. Assume the D FIFO holds no older pending entry ahead of this slice on `e + 5`, all 8 TMEM banks grant together, `L_ACK = 3`, and the completion sink is ready:

| Rising edge | Observable architectural / microarchitectural event |
| --- | --- |
| `e` | Oldest `MMA` issues its final sub-slice beat `(S-1, 3, u_max)` and makes its final read from its active A and B ping-pong slots. |
| `e + 1` | Released A and B operand slots are eligible for refill grants; a queued younger `MMA` with ready operands in alternate slots and an available D credit issues its first sub-slice beat back-to-back on `e + 1`. |
| `e + 5` | Five dot stages complete; the shared `128 B` slice assembler pushes the final `8 × 4` D slice (`128 B`) with its record ID and `(rg, cb)` destination into the 2-entry D writeback FIFO. |
| `e + 6` | D FIFO head issues all eight 16-byte writes across the 8 banks of group `cb[0] ^ rg[0]` in one cycle (under partial bank grants, the head retries only ungranted banks). |
| `e + 7` | D FIFO head pops after final grant and returns its D credit, authorizing a new slice start on `e + 7`. |
| `e + 9` | With `L_ACK = 3`, all 8 bank write acknowledgements arrive (`e + 6 + 3`), settling `(rg, cb)` in the dependency tracker and asserting `engine_done` for the oldest record. |
| `e + 10` | The `4-record MMA queue` retires the completed record and clears its bit in the `8-record commit tracker`; any eligible `MMA_COMMIT` whose cutoff mask becomes zero delivers `ARRIVE(1)` to its barrier slot, and any younger TMEM read waiting on `(rg, cb)` becomes eligible for a bank read grant (`e_ack + 1`). A full 4-record queue still blocks a 5th admission through this edge. |
| `e + 11` | The freed record in the `4-record MMA queue` is empty and can accept a waiting 5th `MMA` command. |

**Slice-level `(rg, cb)` dependency eligibility (`e_ack + 1`).** Every D write slice `(rg_o, cb_o)` (`cb_o = d_o + 4*s_o`, 4-column aligned) corresponds to one aligned `8 × 4` block in row group `rg_o`. Younger consumers test overlap at `(rg, cb)` granularity:
- A younger `MMA` reading TMEM A half `(rg_y, a_y + 4h)` (`h ∈ {0, 1}`) or old-C slice `(rg_y, d_y + 4*s_y)`, or an explicit `LD16(rg_y, base)` / `READ`, checks whether `rg_y == rg_o` and its 4-column block `cb_y` matches an older unacknowledged `(rg_o, cb_o)` slice (`cb_y = d_o + 4*s_o`, `0 <= s_o < S_o`). When `rg_y != rg_o` or columns are disjoint, zero wait applies; when matched, the younger TMEM read becomes eligible for bank grant on **`e_ack + 1`**, the cycle immediately after all 8 banks of `(rg_o, cb_o)` return their write acknowledgements (with data usable `L_rd = 3` cycles after grant).
- A younger `MXFP4` scale read inside an older live `MMA`'s `(rg_o, [d_o, d_o + N_o - 1])` range waits until all overlapping slices in that range are acknowledged (`e_ack_last + 1`).
- Younger D writes to the same `(rg, cb)` require no separate comparator wait because the 2-entry D FIFO and per-bank `1R1W` write ports preserve strict FIFO grant order.

### Commit tracking, byte barriers and visibility fences

Synchronization separates asynchronous engine execution from phase signaling through two cooperating structures per core:

- **16-slot byte/arrival barrier unit (`slot = 0..15`).** Each slot maintains five fields: **`valid`** (1 bit), **`parity`** (1 bit, initialized to `0`), **`init_arrivals`** (`8-bit` unsigned count `1..255` loaded at initialization), **`rem_arrivals`** (`8-bit` remaining arrivals), and **signed 25-bit `tx_bytes`** (`[-16,777,216, +16,777,215]`). A phase completes atomically on any update edge where `valid == 1` and post-update **`rem_arrivals' == 0 && tx_bytes' == 0`**. On completion, hardware flips **`parity <= ~parity`**, reloads **`rem_arrivals <= init_arrivals`**, retains `tx_bytes == 0`, and broadcasts the flip to wake parked warps.
- **`MMA_COMMIT(slot)` and 8-record commit tracker.** Rather than binding at `MMA` issue, software decouples MMA admission from completion via `MMA_COMMIT(slot)`. On acceptance at edge `c`, `MMA_COMMIT` requires `valid[slot] == 1`, allocates one of **`8` commit records**, and atomically snapshots a **cutoff bitmask** over all prior **uncommitted `MMA` entries issued by the issuing warp (`wid`)** that are still unfinished in the 4-record queue (subtracting any `engine_done` completing on `c` and excluding any simultaneous new `MMA` admission on `c`), clearing `wid`'s uncommitted mask. As each covered `MMA` finishes D write acknowledgements (`engine_done`), hardware clears its bit across all commit records. An empty snapshot satisfies immediately and delivers `ARRIVE(1)` to `slot` on `c + 1`; a non-empty snapshot delivers `ARRIVE(1)` on the edge after its final covered `MMA` finishes D acknowledgements (`e + 10` in the timeline above) and frees its commit record. Multiple satisfied `MMA_COMMIT` records deliver `ARRIVE(1)` **in parallel on the same edge without same-issuer serialization** and are summed per barrier slot (`commit_arr_cnt`) in the single-cycle barrier aggregator (`ARRIVE_EXPECT_TX` enforces `rem_arrivals >= commit_arr_cnt + 1`).
- **`EXPECT_TX`, `ARRIVE_EXPECT_TX`, and `COMPLETE_TX`.** `EXPECT_TX(slot, bytes)` enforces `valid[slot] == 1`, `bytes <= 16,777,215`, and the signed 25-bit overflow check `tx_bytes + bytes <= 16,777,215` (rejecting overflow with `UINT32_MAX` and zero state mutation) before adding unsigned `bytes` into signed 25-bit `tx_bytes`. `ARRIVE_EXPECT_TX(slot, bytes)` enforces the same slot, range, and `tx_bytes + bytes <= 16,777,215` overflow checks together with `rem_arrivals >= 1`, atomically computing `rem_arrivals' = rem_arrivals - 1` and `tx_bytes' = tx_bytes + bytes` on the same update edge and eliminating the window in which an early `DXA` completion could race with arrival registration. When a `DXA` transfer finishes its final SMEM write, it issues `COMPLETE_TX(bytes)` (`tx_bytes' = tx_bytes - bytes`); because `tx_bytes` is signed 25-bit, an early `COMPLETE_TX` safely records `tx_bytes < 0` until `EXPECT_TX`/`ARRIVE_EXPECT_TX` brings the total back to `0`.
- **Non-arriving consumers (`PHASE_WAIT` / `PHASE_TEST`) and same-edge flip semantics.** Consumer warps do not need to participate in arrival counts: a consumer polls `PHASE_TEST(slot, old_parity)` or blocks with `PHASE_WAIT(slot, old_parity)` against a saved parity bit. On rising edge `e`, the barrier unit commits all `ARRIVE_EXPECT_TX`, `EXPECT_TX`, `MMA_COMMIT -> ARRIVE(1)`, and `DXA -> COMPLETE_TX` updates first:
  - Already-parked warps waiting on `(slot, pre_parity)` wake on `e` if `parity` flips, resuming fetch/issue on `e + 1`.
  - A **`PHASE_WAIT(slot, pre_parity)`** accepted on `e` observes the post-edge flipped parity (`next_parity != pre_parity`), returning **`1` immediately without parking**; otherwise hardware parks the warp until the flip edge.
  - A **`PHASE_TEST(slot, old_parity)`** accepted on `e` samples the **pre-edge** parity bit (returning `1` if already flipped, else `0`) without parking.
- **Visibility fences.** Producers staging SMEM via warp `LSU` stores execute `FENCE.ASYNC.SMEM` before launching `MMA` or `ARRIVE_EXPECT_TX`, while producers publishing global results via `LSU` execute `FENCE.GMEM` before cross-core notification or `DXA` reads.

## 4. Acceptance

Execute all RTL lint, unit, full-core, and cluster simulations exclusively on the RTX 5080 verification host, and follow [E14](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up) for Alveo U250 synthesis and board readback. Report simulated core cycles, post-route FPGA timing/utilization, and board readback separately.

1. **Eight-lane SIMT core and CTA execution.** Verify `SIMT_Width = 8` and `Warp_Max = 8` (`mhartid` `0..3`/`0..1`, `LANE_ID` `0..7`, `THREAD_BASEID` `0..56`), `SIMTMASK = 0x00` zero-active no-ops on ALU/FPU/LSU/`SHFL.*` alongside `UINT32_MAX` rejection on `funct7 = 0, 1` when `SIMTMASK != 0xff`, 1-cycle 8-lane `SHFL.{UP, DOWN, BFLY, IDX}` with inactive-lane preservation, 1-cycle `64 B` LSU coalescing preserving ascending lane order `0..7` on conflicts/uncached/faults, and `START_WARP`/`END_WARP` CTA drain.
2. **Paired dot units, M8 shapes, and TMEM row-group folding.** Validate `OpenBPU4SimConfig` (`P = 4`) and `OpenBPU4FPGAConfig` (`P = 2`) across `BF16`, `FP16`, and `MXFP4 K64` for `M8N8`, `M8N16`, and `M8N32` (`S = 2/4/8` slices, `8`/`16` beats/slice), confirming zero D-credit bubbles (`e_0 + 14 < e_0 + 16` SIM, `e_0 + 22 < e_0 + 32` U250), single-cycle `128 B` slice writes with zero multi-round partial writes, `valid_q[3:0][511:0]` per-row-group isolation, and bit-exact identical-binary `mhartid`-partitioned `M32N64`.
3. **Banked SMEM and 64-bit memory hierarchy.** Test `32`-bank `64 KiB` SMEM addressing (`bank = off[6:2]`, `row = off[15:7]`, `group = off[6:4]`), `TC > DXA > LSU` arbitration priority, 1-cycle broadcast/non-conflicting LSU vs bank-conflict replay, `FENCE.ASYNC.SMEM` and `FENCE.GMEM`, full 64-bit addressing across pipelined `8`-burst `DXA` transfers, non-blocking `16`-MSHR Cluster L2 at `64 B/cycle`, and U250 `512-bit AXI4` `DDR[0]` read/write ID pipelining.
4. **Cross-engine overlap and hazard interlocks.** Exercise concurrent 3-way **`DXA(t+1) + MMA(t) + LD16/ST16(t-1)`** execution under SMEM bank contention, verify `LD16`/`ST16`/`READ` overlapping live `MMA` on disjoint `(rg, col)` ranges, and verify `win_freg_busy[wid][15:0]` stalls only conflicting `f0..f15` instructions in the issuing warp while sibling warps and independent registers run uninterrupted.
5. **Slice timing, queue backpressure, and dependency tracking.** Confirm the exact `e`, `e+1`, `e+5`, `e+6`, `e+7`, `e+9`, `e+10`, `e+11` progression, back-to-back `e + 1` cross-MMA issue, 4-record MMA queue saturation with `e + 11` fifth-command admission, `(rg, cb)` ACK dependency eligibility at `e_ack + 1` for TMEM A / old C vs full-drain for overlapping scales, and FIFO write order under stalled bank ACKs.
6. **Commit tracking and 16-slot byte/arrival barriers.** Verify per-warp `8`-record `MMA_COMMIT` cutoff snapshots (including empty snapshots and out-of-order engine completions), signed 25-bit `tx_bytes` handling of early `COMPLETE_TX` before `EXPECT_TX`/`ARRIVE_EXPECT_TX`, non-arriving consumer `PHASE_WAIT`/`PHASE_TEST`, and same-edge flip behavior waking parked warps while allowing same-edge `PHASE_WAIT` to pass without parking.
7. **Cluster isolation, U250 synthesis, and M3 workload.** Run multi-core workloads on both 4-core SIM and 2-core U250 with distinct DDR images and matching local slot IDs, verify independent peer CTA release/relaunch, check U250 XDMA `4_1` `@ 50 MHz` SLR0 `DDR[0]` placement and BRAM packing (`56` `RAMB36`/core, `112` for 2 cores) per [E14](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up), and complete the end-to-end M3 sparse-attention replay matching the [E14 M3 acceptance](../../experiments/level3-rtl/e14-fpga/README.md#synthesizable-instrumentation-acceptance-and-measurement) counts and the independent golden reference from the [historical 32-lane M3 replay](../../integration/openbpu4/msa/README.md).
