# OpenBPU4 Blackwell-style baseline microarchitecture

The [V2 specification](v2/README.md) extends this baseline with native E4M3 K32 and direct operand fetch. This page describes V1.

**OpenBPU4 is the native baseline for [Andante-OpenBPU4](../andante-openbpu4/README.md).** Its Blackwell-style execution model combines asynchronous matrix operations, explicit tensor memory, bulk copies and byte-counted barriers. The [Tensor Memory Accelerator (TMA)](rtl_specs/tma/openbpu4_tma_engine.md) performs asynchronous, contiguous 1D copies from global memory to shared memory (SMEM). Each eight-lane RV64 SIMT core executes the [OpenBPU4 instruction set](supported_instructions.md) with M8 tile shapes. The [SM120 design](../andante-sm120/README.md) supplies the reference indexer architecture for the extension.

The [baseline RTL](../../integration/openbpu4/baseline/README.md) runs with `ENABLE_IDX=0` and `ENABLE_FOLD=0`. Both configurations use the same ISA and binary format. A four-core simulation cluster has four paired dot units per core. The two-core [Alveo U250 cluster](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up) has two per core. The [module specifications](rtl_specs/top/openbpu4_cluster_top.md#module-index) describe the eight-lane implementations. The [32-lane prototype](../../integration/openbpu4/README.md) is historical.

The [RTL review](rtl-review.md) records differences from the original plan, including grouped MXFP4, RF sampling, SMEM eligibility and TMA quiescence. The [two-request CSA programs](../../experiments/level3-rtl/e12-kernel-performance/folded/) share one consumer on both hardware builds.

## Native sparse attention

For all [five cached-prefill workloads](../workloads.md), software owns scoring, selection and attention. In the [native row kernel](sparse-attention.md#native-row-kernel), the M dimension covers eight **keys** of one query. Each register window supplies 16 head results per key lane. In the extension, two **queries** share each streamed key on the [common two-core hardware target](../andante-openbpu4/experiments.md#common-build).

```mermaid
flowchart TB
    TMA["TMA and LSU stage packed Q and K"] --> S["SMEM operands and TMEM scales"]
    S --> LOW["M8N16K64 with C = 0"]
    LOW -->|"Low FP32 D in TMEM"| HIGH["M8N16K64 with accumulation"]
    HIGH -->|"Commit and wait"| LD["LD16 gives 16 head results per key lane"]
    LD --> FP["Warp FP32 weighted reduction"]
    FP --> SEL["Software Top-k in SMEM"]
    SEL -->|"Ordered logical IDs"| MAP["Native KV mapping and attention"]
```

| Stage | OpenBPU4 baseline | [Andante-OpenBPU4](../andante-openbpu4/proposal.md) |
| --- | --- | --- |
| D128 scoring | Two dependent M8N16K64 commands with FP32 feedback through TMEM | Dedicated query SRAM-CIM and two ordered K64 alignment steps |
| Head reduction | Warp FP32 multiply, FMA and four interleaved sums | Same order on dedicated MUL/FMA and ADD pipelines shared by two rows |
| Exact Top-k | Software byte histograms and stable compaction in SMEM | Cutoff filtering, bit counts and stable copy in candidate SRAM-CIM |
| ID visibility | Owner finishes and fences one local list | All DDR writers retire before one request join |
| Mapping and attention | Native K16, SIMT, LSU and TMA | Identical consumer after loading a joined row |

Keep native formats, queues, arithmetic widths and memory service fixed in the comparison. Qualify the [K64 arithmetic](sparse-attention.md#bit-and-list-contract) and charge [software FP8 support](sparse-attention.md#mixed-precision) on both paths. The [existing CSA-only extension](../andante-openbpu4/README.md#what-runs-today) uses a different data path.

## 1. Two-core and four-core clusters

Each core hosts one active Cooperative Thread Array (CTA) of 1–8 warps (`8 × 8 = 64` threads per core), private tensor state, and private paired dot arithmetic. Cores execute independently without inter-core tensor arbitration and share a Cluster L2 backing global DDR. Private L1D caches require explicit synchronization and local invalidation.

| Resource | `OpenBPU4SimConfig` | `OpenBPU4FPGAConfig` (Alveo U250 target of 50 MHz / 20 ns) |
| --- | --- | --- |
| SIMT cores per cluster | `4` | `2` |
| Warps per core × logical threads per warp | `8 × 8` (`64` threads/core; `256` cluster threads; `1` CTA of `1..8` warps/core) | `8 × 8` (`64` threads/core; `128` cluster threads; `1` CTA of `1..8` warps/core) |
| Physical SIMT lanes per core / cluster | `8 / 32` | `8 / 16` |
| Native RV64D FPU per core | 8 lanes, 8 live tags, one warp instruction every 2 clocks at peak | Same |
| Native FP tag capacity per cluster | 32, private groups of 8 | 16, private groups of 8 |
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

Each pair contains physically distinct K16 and K64 pipelines. The native issuer selects one format per beat. One assembler and one D FIFO serve both formats. The baseline has no independent indexer issue stream.

### Eight-lane SIMT cores

Each core sets `SIMT_Width = 8` and `Warp_Max = 8` (`64` resident threads per core), establishing a **1:1 correspondence between physical SIMT lanes `0..7` and logical threads `0..7`** within every warp. A warp issues one instruction for its active lanes. The U250 FPU can process a single issue in multiple batches.

- **Core and thread identification.** Reading `mhartid` (`0xf14`) returns the zero-based core ID (`0..3` on `OpenBPU4SimConfig`, `0..1` on `OpenBPU4FPGAConfig`), allowing identical instruction images to partition work across cores in software. `LANE_ID` returns physical/logical lane index `0..7`. `START_WARP` accepts a uniform count in `rs1` (`0..1` launches `1` warp; `2..8` launches `2..8` warps) when no CTA is active and assigns CSR `THREAD_BASEID` (`0x00e`) to `8 * wid` (`0, 8, ..., 56`), yielding CTA thread IDs `0..63` via `THREAD_BASEID + LANE_ID`. Nested `START_WARP` instructions advance without allocating a new CTA. Each warp drains its own FP tags and retires via `END_WARP`; intermediate warps exit independently while the final exiting warp drains all decoupled core engines (`MMA`, `TMA`, `TMEM` windows, and commit barriers) and asserts `cta_clear`, resetting CTA validity and barrier state before a successor CTA can launch.
- **Active lane mask (`SIMTMASK`).** CSR `SIMTMASK` (`0x00a`) holds an 8-bit lane mask `[7:0]`, hardware-initialized to `0xff` on reset and upon `START_WARP` allocation. A value of `0x00` uniformly means zero active lanes across all instructions: scalar/SIMT ALU, FPU, LSU, and `SHFL.*` operations execute as a clean no-op preserving all architectural registers and memory state, whereas `funct7 = 0, 1` commands require `SIMTMASK == 0xff` and reject any `SIMTMASK != 0xff` (including `0x00`) by writing `UINT32_MAX` into `rd` across all 8 lanes while leaving all architectural state (`SMEM`, `TMEM`, `f0..f15`, descriptors, queues, and barriers) untouched.
- **One-cycle shuffle crossbar.** `SHFL.UP`, `SHFL.DOWN`, `SHFL.BFLY`, and `SHFL.IDX` traverse an 8-lane crossbar over lanes `0..7` in a single cycle, reading pre-instruction source registers across all 8 lanes before writing active destinations and falling back to the issuing lane's own word when the computed source lane is out of bounds or inactive in `SIMTMASK`.
- **One-cycle LSU coalescing.** The 8-lane LSU coalesces aligned per-lane memory accesses up to an `8 × 8 B = 64 B` contiguous span (matching one `64 B` cache/bus line beat) in a single cycle, while strictly preserving ascending lane order `0..7` when serializing bank conflicts, uncached MMIO operations, or traps/faults.

### Native floating-point execution

The [SIMT FPU](rtl_specs/simt/openbpu4_simt_fpu.md) uses the existing
eight-lane Vortex STD arithmetic in all feature configurations. The core
alternates synchronous fetch and execute. A warp can issue independent
FP instructions on consecutive execute opportunities, interleave other
instructions or yield to other warps. Eight shared tags retain destinations,
masks and flag policy until writeback. The same warp may own all eight.

For an unstalled FMA, issue at 0 captures the operands. The full-width
profile consumes all lanes at 1. U250 consumes four lanes at 1 and four
at 2, matching the shared front end. Both write at 15 and permit the
first dependent issue at 16.
Independent instructions can issue at 2, 4, …, 14. This is why eight tags
cover the FMA stream even though its arithmetic alone has twelve stages.
The shared issue limit is four active lane FMAs or eight FLOPs per clock
per core at full mask. Division, dependencies, return contention and
non-FP instructions can lower it. The [sizing comparison](rtl_specs/simt/openbpu4_simt_fpu.md#latency-and-sizing)
and [scan service calculation](../andante-openbpu4/analysis.md#score-production)
separate these limits from predictions for complete schedules.

For [U250](rtl_specs/simt/openbpu4_simt_fpu.md#physical-lanes-on-u250)
use 4 FMA, 1 DIV/SQRT, 4 conversion and 4 miscellaneous PEs per core.
The eight-batch divider holds the common request slot for eight enabled
clocks. Its unstalled writeback moves to 42, and an isolated dependent
chain can issue every 44 clocks. Both arms use the same [tag and buffer
budget](rtl_specs/simt/openbpu4_simt_fpu.md#predicted-cost-and-verification). The register files retain two X and three F instruction reads per
lane, a separate synchronous low-word F window read and one write per file.
The [SRAM-CIM epilogue](../andante-openbpu4/analysis.md#score-production) has its own arithmetic and does not consume these FP tags.

The [revision 1 CSA kernel](../../experiments/level3-rtl/e12-kernel-performance/csa/)
uses 32 heads in B per command. The [paired E12 kernel](../../experiments/level3-rtl/e12-kernel-performance/folded/)
uses 16 heads per command in both the single-warp implementation and the producer
with reduction workers. The latter separates reader release from MMA completion
and overlaps successive panels. See the [ownership and synchronization review](rtl-review.md#native-row-ownership)
for the scratch layout, fences and controls.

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
| Old-C reservations | `2 × 128 B` (`256 B`) | Two ordered slots hold one `8 × 4` slice each. Bank responses fill rows independently. Only the complete head supplies C. Overwrite mode injects FP32 positive zero. |
| Slice assembler | `128 B` | Collects `P` FP32 outputs per beat across `j = 0..3`, `u = 0..u_max` and pushes the assembled `8 × 4` slice to the D FIFO at `(j = 3, u_max) + 5`. |
| D writeback FIFO | `2 × 128 B` (`256 B`, `2` credits) | Reserve a credit at slice start `(s, 0, 0)`. Pop the head and restore the credit on the last of its eight bank grants (`g`). Issue can use that credit from `g + 1`. |

**Zero-bubble credit proof and `e + 1` cross-MMA handoff.** Total operand and writeback buffering is `1,456 B` per core, yet sustains full issue bandwidth without credit stalls:
- On **SIM (`P = 4`, `8` beats/slice)**: slice `0` reserves credit 1 at `e_0` and slice `1` reserves credit 2 at `e_0 + 8`. Slice `0`'s final beat `(0, 3, 1)` issues at `e_0 + 7`, enqueues into the D FIFO at `e_0 + 12`, grants all 8 TMEM bank writes at `e_0 + 13`, and returns its D credit for issue at **`e_0 + 14`**, strictly before slice `2` requests a credit at **`e_0 + 16`** (`e_0 + 14 < e_0 + 16`).
- On **U250 (`P = 2`, `16` beats/slice)**: slice `0` reserves credit 1 at `e_0` and slice `1` reserves credit 2 at `e_0 + 16`. Slice `0`'s final beat `(0, 3, 3)` issues at `e_0 + 15`, enqueues at `e_0 + 20`, grants all 8 TMEM writes at `e_0 + 21`, and returns its credit at **`e_0 + 22`**, strictly before slice `2` starts at **`e_0 + 32`** (`e_0 + 22 < e_0 + 32`).
- **Cross-MMA issue on `e + 1`.** With unstalled service, X's penultimate slice has a credit available by `e - 1` on SIM or `e - 9` on U250, where `e` is X's last beat. Y can issue at `e + 1` if its prefetched operands are ready and it has a credit. If Y instead reads X's last D block as TMEM A, the final ACK at `e + 9` permits a grant at `e + 10` at the earliest. That operand is first usable at `e + 13`.

### Cluster memory hierarchy and U250 physical planning

All cores use full 64-bit physical addresses across `LSU`/`L1D`, `TMA` descriptors and coordinates, and Cluster `L2`:

| Byte range (exclusive end) | Size | Scope and backing store |
| --- | ---: | --- |
| `[0x0800_0000, 0x0801_0000)` | `64 KiB` | Per-core 32-bank SMEM (shared by LSU, TMA, and Tensor Core) |
| `[0x8000_0000, 0x8000_8000)` | `32 KiB` | Per-core preloaded I-RAM (loaded during reset; separate from DDR/L2) |
| `[0x1_0000_0000, 0x1_0000_0000 + ddr_bytes)` | Up to `4 GiB` | Shared global DDR via private `16 KiB` L1D, pipelined TMA, and Cluster L2 |

Both buffer bases and `ddr_bytes` are multiples of `64 B` so a legal final-byte access has a full cache line of backing storage. On each accepted launch, invalidate the shared L2 before preload, even when the host reuses the same buffer address. Preserve L2 across CTAs in one launch. On faults, [cluster run control](rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) cancels core work and finishes outstanding AXI4 transfers before reporting failure.

Each core's pipelined TMA sustains up to **`8` outstanding `64 B` bursts**, feeding the shared non-blocking Cluster L2 (`256 KiB` on SIM, `128 KiB` on U250, `64 B/cycle`, `16` MSHRs, **`WT-WNA`** with a `16`-ID AXI4 write tracker and zero dirty-line writebacks) alongside per-core `16 KiB` `WT-WNA` L1D caches (`4`-entry coalescing write buffer). On U250, the Cluster L2 connects to `DDR[0]` through one **`512-bit` AXI4 master** supporting **`16` outstanding AXI read and write IDs**. At `50 MHz` (`20 ns`), peak AXI bandwidth is `64 B/cycle × 50 MHz = 3.20 GB/s`. Sixteen in-flight `64 B` bursts (`8` bursts/core × `2` cores = `1,024 B` total) cover **`1,024 B / 3.20 GB/s = 320 ns`** by Little's Law, as a necessary concurrency budget at peak. Lookups and fills share one L2 port. Distinct cold reads alone therefore cap useful service at 32 B/clock before arbitration, write traffic and latency. No latency-hiding guarantee follows from the ID count.

For FPGA implementation, target `xilinx_u250_gen3x16_xdma_4_1_202210_1` ([U250 XDMA 4_1 platform](https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U250-Gen3x16-XDMA-4_1-Platform)), whose dynamic region provides **`1,456K` LUTs, `2,915K` FFs, `2,384` BRAMs, `1,068` URAMs, and `10,634` DSPs**. Request a **`50 MHz` kernel clock** independently of the platform's 300 MHz default ([requested kernel clock](https://docs.amd.com/r/2023.2-English/ug1393-vitis-application-acceleration/Identifying-Platform-Clocks)), and place Cluster L2 and the 512-bit AXI4 bridge in **SLR0** adjacent to `DDR[0]` so cross-SLR wiring remains narrow.

For a two-core baseline including L2, use 380–450 kLUT as a placement planning range. Check each core against 40–50% of one physical SLR and report the available sites after the shell separately. Check the SLL load at each boundary, setup and hold after routing, and local congestion. A count of elaborated arithmetic units alone cannot predict any of these results.

Under an all-BRAM packing assumption, the primary per-core SRAMs map as follows.
- **Banked SMEM (`64 KiB`, `32 × 512 × 32b`)**: `32` independent `512 × 36` `RAMB18E2` primitives = **`16` `RAMB36`** per core (with native 4-bit byte-write enables).
- **TMEM (`64 KiB`, `16 × 256 × 128b` `1R1W`)**: `2` `512 × 72` simple dual-port `RAMB36` primitives per bank (half depth unused) = **`32` `RAMB36`** per core.
- **I-RAM (`32 KiB`, `4,096 × 64b`)**: **`8` `RAMB36`** per core.

This budget gives **`56` `RAMB36` equivalents per core (`112` for two cores)**. I-RAM has no forced implementation. If each 4,096 × 64 array maps to one UltraRAM, budget 48 BRAM equivalents and one URAM per core (96 BRAM equivalents and two URAM for the pair). Per-core `16 KiB` L1D caches, the `128 KiB` Cluster L2, integer/FP register files, operand/TMA/D FIFOs, and AXI interconnect add extra BRAM, URAM, and logic cost to be verified from post-synthesis utilization and timing reports.

## 2. Decoupled engines, banked SMEM and data flow

Within each core, a non-blocking router ([RTL module specifications](rtl_specs/top/openbpu4_cluster_top.md#module-index)) dispatches instructions from the 8-lane warp execution unit into four decoupled execution domains—scalar/SIMT/LSU, the Tensor Core (`MMA` queue + commit tracker), the pipelined `TMA` engine, and the `TMEM` register-window engine—coordinated by the 16-slot byte/arrival barrier unit. Solid edges carry commands and data; dashed edges carry write acknowledgements, commit completions, `COMPLETE_TX` notifications, and warp wakeups.

```mermaid
flowchart TB
    DDR["512-bit AXI4 DDR[0]"] <-->|"16 read IDs, 64 B/cyc"| L2["Cluster L2 (16 MSHRs, 64 B/cyc)"]
    L2 <--> L1D["16 KiB L1D"]
    L2 <--> TMA["8-entry TMA FIFO"]
    EXU["8-lane Warp EXU & non-blocking router"] <-->|"LSU global"| L1D
    EXU <-->|"LSU SMEM"| SMEM["64 KiB 32-bank SMEM"]
    EXU -->|"MMA"| MMAQ["4-record MMA queue"]
    EXU -->|"MMA_COMMIT"| CT["8-record commit tracker"]
    EXU -->|"TMA_DESC / TMA_ISSUE_1D"| TMA
    EXU <-->|"LD16 / ST16 / READ"| WIN["8-lane TMEM window (f0–f15)"]
    EXU <-->|"EXPECT_TX / PHASE_WAIT / TEST"| BAR["16-slot byte/arrival barriers"]
    TMA -->|"128 B line"| SMEM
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
    TMA -.->|"COMPLETE_TX(bytes) on final ACK"| BAR
    BAR -.->|"Wake parked warps"| EXU
```

### Banked SMEM and memory spaces

Each core exposes its `64 KiB` banked SMEM at `[0x0800_0000, 0x0801_0000)` as a unified memory space directly readable and writable by warp LSU loads/stores, pipelined `TMA`, and Tensor Core operand refills. Thirty-two independent `512 × 32b` banks deliver `128 B/cycle` aggregate throughput. For byte offset `off[15:0]` within SMEM:

| Physical SMEM field | Offset bits | Definition |
| --- | --- | --- |
| Word bank | `off[6:2]` | Selects one of `32` `32-bit` banks (`0..31`) |
| Line row | `off[15:7]` | Selects one of `512` `128-byte` rows (`0..511`) |
| Bank group | `off[6:4]` | Selects one of `8` four-bank (`16 B`) groups (`0..7`) |
| Byte in word | `off[1:0]` | Selects byte within the `32-bit` bank word |

The baseline [SMEM arbiter](rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) applies `TC > TMA > LSU` by direction and conflicting row. TC reads take priority over conflicting TMA transfers (assembling pairs of `64 B` L2 returns into aligned `128 B` full-line SMEM writes across all `32` banks) and warp `LSU` requests. Non-conflicting and broadcast `LSU` accesses across lanes `0..7` complete in **1 cycle**, whereas distinct-word accesses hitting the same bank replay conflict subsets across cycles in ascending active-lane order.

SMEM (`[0x0800_0000, 0x0801_0000)`) and global DDR (`[0x1_0000_0000, ...)`) maintain explicit software-visible synchronization fences:
- **`FENCE.ASYNC.SMEM`** orders prior generic warp `LSU` stores into Banked SMEM before any younger asynchronous engine operation (`TC` MMA operand reads or `TMA` transfers) consumes those SMEM addresses.
- **`FENCE.GMEM`** drains prior warp `LSU` global-memory stores from the core's private `16 KiB` **`WT-WNA`** (`Write-Through, Write-Update-on-Hit, No-Write-Allocate`) L1D (`4`-entry coalescing write buffer) through the shared Cluster L2 (`16`-ID AXI4 write tracker) until all `DDR[0]` write responses for the issuing core have transferred, followed by a `1`-cycle L1D clean-line flash-invalidation—establishing visibility at Cluster L2 and DRAM scope before cross-core barriers or `TMA` global-memory reads.

### Concurrent overlap and hazard interlocks

Because the non-blocking router issues directly to independent queues without coarse engine-wide locks, disjoint work across all four per-core engines overlaps freely:

| Already active work | Concurrent admission and execution rule |
| --- | --- |
| Native FP outstanding | A live X or F destination blocks same-warp readers and writers through accepted writeback. Independent work can proceed. FP CSRs and warp exit wait for the issuing warp's tags. |
| `TMA` active (`1..8` bursts) | New `MMA` commands can use independent SMEM ranges. A consumer of a transfer waits for `WAIT_TMA` or a correctly budgeted `PHASE_WAIT`. Software gives each live transfer a disjoint destination, including transfers still in the 8-entry FIFO. |
| `MMA` active (`1..4` live records) | Younger `MMA` commands admit into free queue slots and prefetch into alternate A/B/C ping-pong slots; `TMA` can stream into independent SMEM ranges; `LD16`/`ST16`/`READ` execute concurrently on any disjoint `(rg, col)` range. |
| `LD16`/`ST16`/`READ` active | `TMA`, `MMA` (on disjoint `(rg, col)` ranges), and sibling warps' ALU/FPU/LSU/SHFL operations execute concurrently. Same-warp `f0–f15` consumers/producers are gated per register by `win_freg_busy[wid][15:0]`. |

Hazard correctness relies on targeted hardware interlocks across the producer-consumer DAG:
1. **TMA and MMA.** The last SMEM line commits on grant `g`. Its registered ACK at `g + 1` retires the transfer and supplies the bound barrier's single `COMPLETE_TX(128*L)`. Software keeps the source immutable and excludes LSU, MMA and other TMA writes from the destination until completion. Use `FENCE.ASYNC.SMEM` for operands staged by warp LSU stores.
2. **`MMA <-> MMA`**: The `4-record MMA queue` checks `valid_q[rg][col]` at admission and enforces slice-level `(rg, cb)` TMEM RAW dependencies (`TMEM A`, `old C`, and scales) and FIFO WAW ordering without stalling disjoint row groups.
3. **Window and MMA.** Check the full column range of `LD16` or `READ` against older unacknowledged D slices. `ST16` also waits for all overlapping TMEM source reads, including future slices. A source stops blocking on the edge after its last required response enters protected operand storage, even if dot issue is later. A pending D write remains a separate hazard. An active `ST16` blocks overlapping younger MMA admission before `valid_q` inspection through the final write ACK (`e_st_ack`), even with `rd = x0`. The window engine serializes other window commands.
4. **Register hazards.** Per-warp `win_freg_busy` releases each FP register as `ST16` captures it or `LD16` writes it back. A pending window result in a nonzero GPR blocks both reads and writes of that register by the same warp through `async_ireg_wr.fire`, including WBU stalls. Independent registers and other warps remain eligible.

With sufficient service and disjoint live storage these mechanisms permit **3-way pipeline overlap (`TMA(t+1) + MMA(t) + LD16/ST16(t-1)`)** on a single core. While `LD16(t-1)` drains tile `t-1`'s completed row group out of TMEM (or `ST16` writes updated scales), `MMA(t)` executes tile `t` across the paired dot units, and `TMA(t+1)` concurrently streams tile `t+1` from Cluster L2 / `512-bit AXI4` into Banked SMEM.

## 3. Slice timing, dependency tracking and barriers

### From the last sub-slice issue to record retirement

Let edge `e` be the rising edge on which the oldest command in the `4-record MMA queue` issues its final sub-slice beat `(s = S-1, j = 3, u = u_max)` into the 5-stage dot pipeline. Assume the D FIFO holds no older pending entry ahead of this slice on `e + 5`, all 8 TMEM banks grant together, `L_ACK = 3`, and the completion sink is ready:

| Rising edge | Observable architectural / microarchitectural event |
| --- | --- |
| `e` | Oldest `MMA` issues its final sub-slice beat `(S-1, 3, u_max)` and makes its final read from its active A and B ping-pong slots. |
| `e + 1` | Released A and B operand slots are eligible for refill grants; a queued younger `MMA` with ready operands in alternate slots and an available D credit issues its first sub-slice beat back-to-back on `e + 1`. |
| `e + 5` | Five dot stages complete; the shared `128 B` slice assembler pushes the final `8 × 4` D slice (`128 B`) with its record ID and `(rg, cb)` destination into the 2-entry D writeback FIFO. |
| `e + 6` | All eight D writes to group `cb[0] ^ rg[0]` grant. The FIFO pops and restores the credit on this last grant. With partial grants, retry only the missing banks and defer the pop until the last grant. |
| `e + 7` | The restored credit is first usable by a new slice. |
| `e + 9` | All eight final ACKs transfer (`L_ACK = 3`). The engine settles `(rg, cb)` and pulses the record bit in `engine_done_mask`. The tracker clears that bit from its masks on this edge. |
| `e + 10` | The engine retires the head. Each satisfied commit delivers `ARRIVE(1)` and frees its entry. A younger dependent TMEM read is eligible for arbitration. A previously full MMA queue still blocks a fifth admission. |
| `e + 11` | The freed record in the `4-record MMA queue` is empty and can accept a waiting 5th `MMA` command. |

**Slice-level dependency eligibility.** Use a 9-bit column and a 7-bit block index `cb = col[8:2]` throughout the [engine](rtl_specs/tensor_core/openbpu4_tc_mma_engine.md) and [fabric](rtl_specs/tmem/openbpu4_tmem_fabric.md). Older D slice `s_o` has `cb_o = (d_o >> 2) + s_o` and covers columns `[4*cb_o, 4*cb_o + 3]` in row group `rg_o`. For `rg_o = 0`, `d_o = 0` and `s_o = 1`, columns `4..7` select `cb_o = 1`, bank group `1` and word `0`.
- Younger TMEM A half `h` uses `(a_y >> 2) + h`. Old C slice `s_y` uses `(d_y >> 2) + s_y`. Match both row group and block. For a window, test every intersecting block before admission, including unaligned endpoints. After the last matching D ACK on `e_ack`, the dependency permits arbitration from `e_ack + 1`. For an actual grant on `g` the engine captures the response at `g + 2` and can use the data at `g + 3`.
- A younger `MXFP4` scale read inside an older live `MMA`'s `(rg_o, [d_o, d_o + N_o - 1])` range waits until all overlapping slices in that range are acknowledged (`e_ack_last + 1`).
- Younger D writes to the same `(rg, cb)` require no separate comparator wait because the 2-entry D FIFO and per-bank `1R1W` write ports preserve strict FIFO grant order.
- Each legal MMA writes at least two consecutive slices and covers both groups. FIFO write grants and ordered ACKs within each bank force the older command to complete first, even if one bank stalls. The tracker can still be tested independently with arbitrary completion masks.

### Commit tracking, byte barriers and visibility fences

Synchronization separates asynchronous engine execution from phase signaling through two cooperating structures per core:

- **16-slot byte/arrival barrier unit (`slot = 0..15`).** Each slot maintains five fields: **`valid`** (1 bit), **`parity`** (1 bit, initialized to `0`), **`init_arrivals`** (`8-bit` unsigned count `1..255` loaded at initialization), **`rem_arrivals`** (`8-bit` remaining arrivals), and **signed 25-bit `tx_bytes`** (`[-16,777,216, +16,777,215]`). A phase completes atomically on any update edge where `valid == 1` and post-update **`rem_arrivals' == 0 && tx_bytes' == 0`**. On completion, hardware flips **`parity <= ~parity`**, reloads **`rem_arrivals <= init_arrivals`**, retains `tx_bytes == 0`, and broadcasts the flip to wake parked warps.
- **Commit snapshots.** Each core shares eight commit records. On admission `c`, `MMA_COMMIT(s)` snapshots the issuing warp's prior uncommitted records, subtracts `engine_done_mask` on `c`, excludes any new admission on `c` and clears that warp's prior mask. An empty snapshot delivers on `c + 1`. Otherwise delivery follows the last covered ACK by one edge. All satisfied records deliver in parallel and free on delivery.
- **Arrival budget.** `commit_slot_count[s]` counts all live records for slot `s` before the edge, including those delivering now. `MMA_COMMIT` and `ARRIVE_EXPECT_TX` each require a valid slot with `rem_arrivals > commit_slot_count`. A commit reserves one arrival until delivery. Only current deliveries (`commit_arr_cnt`) and an accepted `ARRIVE_EXPECT_TX` decrement `rem_arrivals`. An exhausted budget rejects the new command with `UINT32_MAX` and preserves independent deliveries.
- **Byte budget.** `EXPECT_TX` and `ARRIVE_EXPECT_TX` require a valid slot, an unsigned 24-bit argument and `tx_bytes + bytes <= 2^24 - 1` before any same-edge deduction. A bound `TMA_ISSUE_1D` of `L` lines requires `tx_bytes - 128*(pending_lines + L) >= -2^24` in widened signed arithmetic. A failed check returns `UINT32_MAX` with no contribution from that instruction. Reserve all `L` lines from acceptance through the final ACK, across the FIFO and the active table. On that ACK remove the reservation and subtract `128*L` exactly once. The barrier evaluates the combined update before testing for a flip. Early completions may leave a negative balance until software supplies the matching bytes.
- **Non-arriving consumers (`PHASE_WAIT` / `PHASE_TEST`) and same-edge flip semantics.** Consumer warps do not need to participate in arrival counts: a consumer polls `PHASE_TEST(slot, old_parity)` or blocks with `PHASE_WAIT(slot, old_parity)` against a saved parity bit. On rising edge `e`, the barrier unit commits all `ARRIVE_EXPECT_TX`, `EXPECT_TX`, `MMA_COMMIT -> ARRIVE(1)`, and `TMA -> COMPLETE_TX` updates first:
  - A matching flip wakes an already parked warp on `e`. SIMT retains the wake and the response independently. If the response transfers on `r`, issue can resume from `max(e, r) + 1` subject to writeback. A delayed response cannot park the warp again.
  - A `PHASE_WAIT` accepted on `e` compares its saved parity with post-update parity. A mismatch produces status `1` without parking, including a same-edge flip away from the saved value. A match installs a waiter.
  - A **`PHASE_TEST(slot, old_parity)`** accepted on `e` samples the **pre-edge** parity bit (returning `1` if already flipped, else `0`) without parking.
- **Visibility fences.** Producers staging SMEM via warp `LSU` stores execute `FENCE.ASYNC.SMEM` before launching `MMA` or `ARRIVE_EXPECT_TX`, while producers publishing global results via `LSU` execute `FENCE.GMEM` before cross-core notification or `TMA` reads.

## 4. Acceptance

Apply the [same correctness gates as offload](../andante-openbpu4/verification.md) to every [native profile](sparse-attention.md) as it is qualified. Follow the [E12 protocol](../andante-openbpu4/experiments.md) for targeted regressions and full evaluation. Keep the revision 1 tests below as hardware regressions. A BF16 CSA replay cannot establish mixed-precision attention or Top-2,048 coverage.

Run RTL lint and simulate the unit, full-core and cluster tests. Follow [E14](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up) for Alveo U250 synthesis and board readback. Report simulated core cycles, post-route FPGA timing/utilization, and board readback separately.

1. **Eight-lane SIMT core and CTA execution.** Verify `SIMT_Width = 8` and `Warp_Max = 8` (`mhartid` `0..3`/`0..1`, `LANE_ID` `0..7`, `THREAD_BASEID` `0..56`), `SIMTMASK = 0x00` zero-active no-ops on ALU/FPU/LSU/`SHFL.*` alongside `UINT32_MAX` rejection on `funct7 = 0, 1` when `SIMTMASK != 0xff`, 1-cycle 8-lane `SHFL.{UP, DOWN, BFLY, IDX}` with inactive-lane preservation, 1-cycle `64 B` LSU coalescing preserving ascending lane order `0..7` on conflicts/uncached/faults, and `START_WARP`/`END_WARP` CTA drain. Check overlapping FP starts, out-of-order returns, held payloads, register and CSR hazards, cancellation and [matched throughput](../../experiments/level3-rtl/e12-kernel-performance/simt-fpu/) in both builds.
2. **Paired dot units, M8 shapes, and TMEM row-group folding.** Validate `OpenBPU4SimConfig` (`P = 4`) and `OpenBPU4FPGAConfig` (`P = 2`) across `BF16`, `FP16`, and `MXFP4 K64` for `M8N8`, `M8N16`, and `M8N32` (`S = 2/4/8` slices, `8`/`16` beats/slice), confirming zero D-credit bubbles (`e_0 + 14 < e_0 + 16` SIM, `e_0 + 22 < e_0 + 32` U250), single-cycle `128 B` slice writes with zero multi-round partial writes, `valid_q[3:0][511:0]` per-row-group isolation, and bit-exact identical-binary `mhartid`-partitioned `M32N64`.
3. **Banked SMEM and 64-bit memory hierarchy.** Test `32`-bank `64 KiB` SMEM addressing (`bank = off[6:2]`, `row = off[15:7]`, `group = off[6:4]`), `TC > TMA > LSU` arbitration priority, 1-cycle broadcast/non-conflicting LSU vs bank-conflict replay, `FENCE.ASYNC.SMEM` and `FENCE.GMEM`, full 64-bit addressing across pipelined `8`-burst `TMA` transfers, non-blocking `16`-MSHR Cluster L2 at `64 B/cycle`, and U250 `512-bit AXI4` `DDR[0]` read/write ID pipelining.
4. **Cross-engine overlap and hazard interlocks.** Exercise concurrent 3-way **`TMA(t+1) + MMA(t) + LD16/ST16(t-1)`** execution under SMEM bank contention, verify `LD16`/`ST16`/`READ` overlapping live `MMA` on disjoint `(rg, col)` ranges, and verify `win_freg_busy[wid][15:0]` stalls only conflicting `f0..f15` instructions in the issuing warp while sibling warps and independent registers run uninterrupted.
5. **Slice timing, queue backpressure, and dependency tracking.** Confirm the exact `e`, `e+1`, `e+5`, `e+6`, `e+7`, `e+9`, `e+10`, `e+11` progression, back-to-back `e + 1` cross-MMA issue, 4-record MMA queue saturation with `e + 11` fifth-command admission, `(rg, cb)` ACK dependency eligibility at `e_ack + 1` for TMEM A / old C vs full-drain for overlapping scales, and FIFO write order under stalled bank ACKs.
6. **Commit tracking and 16-slot barriers.** Verify the shared eight-record tracker with per-warp snapshots, parallel delivery and rejection when all arrivals are reserved. Stall one bank and check completion order in the integrated engine. Inject younger-first completions only at the tracker unit boundary. Exercise early `COMPLETE_TX`, reserving the last representable bytes, simultaneous completion and issue, and `BAR_INIT` with a bound command still queued. Test `PHASE_TEST` against `PHASE_WAIT` on a flip edge. Delay the wait response past a wake one edge after parking and check for exactly one retirement.
7. **Cluster isolation and U250 synthesis.** Run multi-core workloads on both 4-core SIM and 2-core U250 with distinct DDR images and matching local slot IDs, verify independent peer CTA release/relaunch, check U250 XDMA `4_1` `@ 50 MHz` SLR0 `DDR[0]` placement and actual SMEM, TMEM and I-RAM primitive packing per [E14](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up), and run the [E12 CSA kernel replays](../../experiments/level3-rtl/e12-kernel-performance/README.md#paired-operator-replays) and [E14 XRT validation](../../experiments/level3-rtl/e14-fpga/README.md#synthesizable-instrumentation-acceptance-and-measurement).
