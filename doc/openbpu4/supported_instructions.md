# OpenBPU4 Blackwell-style baseline instruction interface

[Native five-profile kernels](sparse-attention.md) · [Baseline datapath](proposal.md) · [Proposed SRAM-CIM submission](../andante-openbpu4/supported_instructions.md)

The proposed native schedule for the five D128 MXFP4 scans uses the existing 20 CUSTOM-2 operations with RV64 arithmetic and memory instructions. The [two K64 steps](sparse-attention.md#direct-score-windows) use the same D address with `accum=0` then `1`. The layout and ordering requirements below apply at both H values and both selection budgets. `fmt=3` remains illegal. The [FP8 consumer](sparse-attention.md#mixed-precision) uses software where the native instruction set lacks the required arithmetic.

The [proposed V2 instructions](v2/isa.md) define a separate capability profile for native K32, direct B layouts and TMEM vector commands. The tables below describe V1.

## 1. Eight-lane warp interface and CTA control

Each core in the [OpenBPU4 cluster](proposal.md) executes a single active CTA of `1..8` warps (`wid = 0..W-1`), with `8` lanes (`0..7`) per warp and up to `64` threads per CTA per core. Both `OpenBPU4SimConfig` (`P = 4` K16 dot units per core, 4 cores per cluster) and `OpenBPU4FPGAConfig` (`P = 2` K16 dot units per core, 2 cores per cluster) expose the exact same ISA, descriptor encodings, and programmer-visible semantics; see the [RTL module specifications](rtl_specs/top/openbpu4_cluster_top.md#module-index) for hardware interfaces and cycle timing.

All execution and synchronization namespaces are strictly core-local: warp IDs (`0..7`), integer and floating-point register files (`x0..x31`, `f0..f31`), `SIMTMASK`, Banked SMEM (`64 KiB`), TMEM (`4` row groups × `8` rows × `512` columns × `32` bits = `64 KiB`), TMA descriptors (`0..7`), barrier slots (`0..15`), the 4-record MMA command queue, the 8-entry MMA commit tracker, the 8-entry TMA FIFO, and all wait and fence operations. Any wait, barrier, or fence observes only the issuing core's work. Kernels target RV64IMAFD_Zicsr (`LP64D`): integer operands `rs1` and `rs2` are 64-bit, and 32-bit CUSTOM-2 status or scalar results returned in `rd` are zero-extended to 64 bits (for example, `UINT32_MAX` returns `0x0000_0000_ffff_ffff`).

### Identification, SIMT mask, and CTA control

| Mechanism | Encoding / CSR | Semantics |
| --- | --- | --- |
| `mhartid` | CSR `0xf14` (read-only) | Returns the core ID (`0..3` in `OpenBPU4SimConfig`, `0..1` in `OpenBPU4FPGAConfig`). |
| `LANE_ID` | `.insn r 0x33, 0, 0x60, rd, x0, x0` | Writes the zero-extended lane index `0..7` into `rd` for each active lane (`SIMTMASK[i] == 1`). |
| `THREAD_BASEID` | CSR `0x00e` (read-only) | Returns `8 * wid` in `0..56` (`0, 8, …, 56`). Adding `LANE_ID` yields the CTA-local thread ID `0..63`. |
| `SIMTMASK` | CSR `0x00a` | 8-bit active-lane mask `[7:0]`, hardware-initialized to `0xff` on reset and `START_WARP` allocation. `0x00` means zero active lanes uniformly everywhere: ALU, FPU, LSU, and `SHFL.*` execute as masked no-ops writing zero destinations, while `CUSTOM-2` `funct7 = 0, 1` instructions reject any `SIMTMASK != 0xff` (including `0x00`) by writing `UINT32_MAX` into `rd` across all 8 lanes with zero architectural state mutation. |
| `START_WARP` | `opcode = 0x7b`, `funct3 = 0`, `bits[31:20] = 0x00c`, `rs1`, `rd = x0` | With no active CTA on the core, a uniform `rs1` value of `0` or `1` allocates `1` warp, and `2..8` allocates `2..8` warps (`wid = 0..W-1`) with `SIMTMASK` initialized to `0xff`. A uniform `rs1 > 8` or a nested `START_WARP` (when a CTA is already active) advances the PC without allocating a CTA. |
| `END_WARP` | `opcode = 0x7b`, `funct3 = 0`, `bits[31:20] = 0x00e`, `rs1 = x0`, `rd = x0` | Each warp waits for its own FP results and accrued flags before retiring. On the final active warp of the CTA, `END_WARP` drains all core async queues (4-record MMA command queue, 8-entry MMA commit tracker, 8-entry TMA FIFO and four active transfers), TMEM register windows (`LD16`/`ST16`/`READ`), and parked barrier waits, then fires `cta_clear` to release the CTA and reset descriptor validity, barrier slots, commit state, and TMEM `valid_q` bits. |
| Legacy `MAT4X4` | `opcode = 0x2b` | Unmapped; traps as an illegal instruction (`mcause = 2`). |

### Integer multiplication

`MUL`, `MULH`, `MULHSU`, `MULHU` and `MULW` capture operands on execute
and write the active lanes on the next available fetch edge. The core
interlocks the next instruction until that write. No software delay slot
is required. The architectural results and `x0` suppression are unchanged.
Both profiles execute eight logical FP lanes. The [FPGA serializer](rtl_specs/simt/openbpu4_simt_fpu.md#physical-lanes-on-u250)
can delay younger work, including an independent operation following a divide.

### RV64F and RV64D ordering

The [tagged FP unit](rtl_specs/simt/openbpu4_simt_fpu.md) preserves the
instruction encodings, 64-bit register precision and in-order operand
semantics. Up to eight instructions per core can overlap, including
independent instructions of one warp. Software needs no delay slots or
extra fences. Hardware interlocks used sources, including the FMA addend,
and pending destinations in both files. A mask change cannot alter an
older result. An inactive lane keeps its old register value. A zero-mask
FP operation contributes no exception or dirty-state update.

- Single-precision results in F are NaN-boxed. An improperly boxed
  computational input is a canonical quiet NaN. Raw moves preserve the
  transferred bits. RV64 `FMV.X.W` and both signed and unsigned FP-to-W
  conversions sign-extend the 32-bit result. Register f0 is writable.
  Targeting x0 discards the data but preserves exception processing.
- Dynamic rounding uses the issuing warp's `frm` sampled at issue. The five
  defined rounding modes and accrued NV, DZ, OF, UF and NX flags are
  unchanged. A reserved rounding mode on an operation that uses it
  produces the illegal-instruction fault.
- Reads and writes of `fflags` (0x001), `frm` (0x002), `fcsr` (0x003)
  and `mstatus.FS` (0x300) observe older same-warp FP work before younger
  FP issue. Writeback ORs exceptions across active lanes and sets FS Dirty.
  FS also observes preceding FP loads and window loads. As before,
  software initializes its registers and CSR state when reusing a warp.
  A new launch resets the per-warp CSRs. A normal CTA transition does
  not clear an already accrued flag.

### CUSTOM-2 (`opcode = 0x5b`) R-type instructions

All 20 Blackwell-style baseline instructions use `CUSTOM-2` (`opcode = 0x5b`) R-type encoding (`.insn r 0x5b, funct3, funct7, rd, rs1, rs2`), partitioned across `funct7 = 0` (`funct3 = 0..7`), `funct7 = 1` (`funct3 = 0..7`), and `funct7 = 2` (`funct3 = 0..3`).

| funct7 | funct3 | Mnemonic | `rs1` (`[63:0]`) | `rs2` (`[63:0]`) | Result / Behavior |
| ---: | ---: | --- | --- | --- | --- |
| 0 | 0 | `MMA` | `A`, `D`, and `sa` descriptor | `B`, mode, and `sb` descriptor | `0` on admission; `UINT32_MAX` on rejection. |
| 0 | 1 | `MMA_COMMIT` | Barrier slot `0..15` | `x0` | `0` on commit snapshot; `UINT32_MAX` on rejection. |
| 0 | 2 | `WAIT_MMA` | `x0` | `x0` | `0` after core MMA queue and commits drain. |
| 0 | 3 | `READ` | `{46'd0, rg[1:0], 7'd0, col[8:0]}` | `x0` | Zero-extended cell `(8*rg + i, col)` or `UINT32_MAX`. |
| 0 | 4 | `TMA_DESC` | 64B-aligned 64-bit `global_base` | `slot`, `elem_log2`, `tile_lines`, `total_bursts` | `0` on update; `UINT32_MAX` on rejection. |
| 0 | 5 | `TMA_ISSUE_1D` | `smem_offset`, `desc_slot`, `bar_slot`, `bar_en` | 64-bit `elem_coord` | `0` on admission; `UINT32_MAX` on rejection. |
| 0 | 6 | `LD16` | `{46'd0, rg[1:0], 7'd0, base_col[8:0]}` | `x0` | `0` and 16 NaN-boxed words in `f0..f15`; `UINT32_MAX` on rejection (`f0..f15` unchanged). |
| 0 | 7 | `ST16` | `{46'd0, rg[1:0], 7'd0, base_col[8:0]}` | `x0` | `0` after final bank ACK; `UINT32_MAX` on rejection (TMEM unchanged). |
| 1 | 0 | `BAR_INIT` | Barrier slot `0..15` | Initial arrival count `init_arrivals` (`1..255`) | `0` on initialization; `UINT32_MAX` on rejection. |
| 1 | 1 | `EXPECT_TX` | Barrier slot `0..15` | Byte count `0..16,777,215` | `0` on update; `UINT32_MAX` on rejection. |
| 1 | 2 | `ARRIVE_EXPECT_TX` | Barrier slot `0..15` | Byte count `0..16,777,215` | Pre-arrival phase bit (`0` or `1`); `UINT32_MAX` on rejection. |
| 1 | 3 | `PHASE_TEST` | Barrier slot `0..15` | Expected phase `0` or `1` | `1` if phase flipped, `0` otherwise; `UINT32_MAX` on rejection. |
| 1 | 4 | `PHASE_WAIT` | Barrier slot `0..15` | Expected phase `0` or `1` | `1` once phase flips (parks warp if needed); `UINT32_MAX` on rejection. |
| 1 | 5 | `WAIT_TMA` | `x0` | `x0` | `0` after queued and active TMA transfers drain. |
| 1 | 6 | `FENCE.ASYNC.SMEM` | `x0` | `x0` | `0` after prior warp SMEM LSU stores are visible to Tensor Core and TMA. |
| 1 | 7 | `FENCE.GMEM` | `x0` | `x0` | `0` after prior warp GMEM LSU stores are visible globally. |
| 2 | 0 | `SHFL.UP` | Lane word `rs1[31:0]` | `{mask[14:12], c[8:6], b[2:0]}` | `rs1[s]` for `s = i - b` if `i - b >= lo` and `SIMTMASK[s] == 1`, else `rs1[i]`. |
| 2 | 1 | `SHFL.DOWN` | Lane word `rs1[31:0]` | `{mask[14:12], c[8:6], b[2:0]}` | `rs1[s]` for `s = i + b` if `s <= hi` and `SIMTMASK[s] == 1`, else `rs1[i]`. |
| 2 | 2 | `SHFL.BFLY` | Lane word `rs1[31:0]` | `{mask[14:12], c[8:6], b[2:0]}` | `rs1[s]` for `s = i ^ b` if `s <= hi` and `SIMTMASK[s] == 1`, else `rs1[i]`. |
| 2 | 3 | `SHFL.IDX` | Lane word `rs1[31:0]` | `{mask[14:12], c[8:6], b[2:0]}` | `rs1[s]` for `s = lo OR (b AND ~mask)` if `s <= hi` and `SIMTMASK[s] == 1`, else `rs1[i]`. |

The baseline rejects `funct7=3` as illegal. The [existing CSA image](../andante-openbpu4/revision-1.md#submit) enables `funct3=0` there, with a [local phase lock](rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation). The [proposed SRAM-CIM image](../andante-openbpu4/supported_instructions.md#capability-and-instruction) uses `funct3=1` and a request join. Both require full function decode before constructing the [148-bit request](rtl_specs/top/openbpu4_cmd_router.md#router-types). Neither changes the native table. `WAIT_MMA` and `WAIT_TMA` cover only their native engines.

**Warp-command rules (`funct7 = 0, 1`):**
Every instruction with `funct7 = 0` or `funct7 = 1` requires `SIMTMASK == 0xff` and uniform 64-bit `rs1` and `rs2` across all lanes `0..7` (instructions taking `x0` require `0` across all lanes). Return values are 32-bit unsigned integers zero-extended into RV64 `rd`. On any rejection (`SIMTMASK != 0xff` including `0x00`, non-uniform operands, nonzero reserved bits, illegal encodings, out-of-range offsets, disjointness failure, or invalid state), hardware writes `UINT32_MAX` (`0x0000_0000_ffff_ffff`) into `rd` across all 8 lanes with **zero architectural state mutation**.

**One-cycle 8-lane shuffle rules (`funct7 = 2`, `funct3 = 0..3`):**
`SHFL.{UP, DOWN, BFLY, IDX}` executes in one cycle across the 8 physical lanes, reading all eight original `rs1[31:0]` values before writing any destination `rd` (safe for in-place shuffles). For lane `i` (`0..7`), extract 3-bit fields `b = rs2[2:0]`, `c = rs2[8:6]`, and `mask = rs2[14:12]`, then compute `lo = i & mask` and `hi = lo | (c & ~mask)` (both in `0..7`). Compute the candidate source lane `s` using mathematical integer arithmetic for `SHFL.UP` (`s = i - b`, valid when `i >= b` and `i - b >= lo`), `SHFL.DOWN` (`s = i + b <= hi`), `SHFL.BFLY` (`s = i ^ b <= hi`), or `SHFL.IDX` (`s = lo | (b & ~mask) <= hi`). If `s` is out of range or `SIMTMASK[s] == 0`, lane `i` falls back to its own `rs1[31:0]`. The selected 32-bit word is zero-extended into `rd` for active destination lanes (`SIMTMASK[i] == 1`); inactive destination lanes (`SIMTMASK[i] == 0`) preserve their existing `rd`. When `SIMTMASK == 0x00`, no destination register is written. Hardware ignores `rs1[63:32]` as well as unused `rs2` bits (`rs2[63:15]`, `rs2[11:9]`, `rs2[5:3]`), which software should set to zero.

## 2. M8 MMA descriptors and operand layouts

`MMA` (`opcode = 0x5b, funct7 = 0, funct3 = 0`) performs an `M = 8` matrix multiply-accumulate `D = A × B + C` producing an `8 × N` FP32 result tile in TMEM, where `N ∈ {8, 16, 32}` and format is `BF16` (`K = 16`), `FP16` (`K = 16`), or block-scaled `MXFP4` (`K = 64`). Both `rs1` and `rs2` are 64-bit uniform operands; every bit `[63:0]` is specified below.

| Register | Bits | Field | Encoding and legal range |
| --- | --- | --- | --- |
| `rs1` | `[15:0]` | `a_addr` | If `a_tmem == 0`: 128-byte-aligned SMEM byte offset `0..65280` (`a_addr[6:0] == 0`, `a_addr + 256 <= 65536`). If `a_tmem == 1`: 4-column-aligned TMEM base column `a_col` in `0..504` (`a_addr[1:0] == 0`, `a_addr[15:9] == 0`, `a_col + 8 <= 512`). |
| `rs1` | `[17:16]` | `a_rg` | TMEM row group `0..3` when `a_tmem == 1`; must be `0` when `a_tmem == 0`. |
| `rs1` | `[23:18]` | `reserved` | Must be `0`. |
| `rs1` | `[32:24]` | `d_col` | 4-column-aligned TMEM base column for `D` and old `C` (`d_col[1:0] == 0`, `d_col + N <= 512`). |
| `rs1` | `[34:33]` | `d_rg` | TMEM row group `0..3` for `D` and old `C`. |
| `rs1` | `[39:35]` | `reserved` | Must be `0`. |
| `rs1` | `[48:40]` | `sa_col` | `MXFP4` `A` scale column `0..511` when `fmt == 2`; must be `0` for `BF16`/`FP16`. |
| `rs1` | `[50:49]` | `sa_rg` | `MXFP4` `A` scale row group `0..3` when `fmt == 2`; must be `0` for `BF16`/`FP16`. |
| `rs1` | `[63:51]` | `reserved` | Must be `0`. |
| `rs2` | `[15:0]` | `b_offset` | 128-byte-aligned SMEM byte offset (`b_offset[6:0] == 0`, `b_offset + 32*N <= 65536`): `0..65280` (`N=8`), `0..65024` (`N=16`), or `0..64512` (`N=32`). |
| `rs2` | `[17:16]` | `n_code` | `0 -> N = 8`, `1 -> N = 16`, `2 -> N = 32`, `3 -> illegal`. |
| `rs2` | `[19:18]` | `fmt` | `0 -> BF16 (K = 16)`, `1 -> FP16 (K = 16)`, `2 -> MXFP4 (K = 64)`, `3 -> illegal`. |
| `rs2` | `[20]` | `a_tmem` | `0 -> SMEM A`, `1 -> TMEM A`. |
| `rs2` | `[21]` | `accum` | `0 -> overwrite` (`C = +0.0` FP32), `1 -> accumulate` (reads existing `D` cells in `(d_rg, [d_col, d_col + N))` as `C`). |
| `rs2` | `[39:22]` | `reserved` | Must be `0`. |
| `rs2` | `[48:40]` | `sb_col` | `MXFP4` `B` scale base column `0 .. (512 - N/8)` (`0..511` for `N=8`, `0..510` for `N=16`, `0..508` for `N=32`) when `fmt == 2`; must be `0` for `BF16`/`FP16`. |
| `rs2` | `[50:49]` | `sb_rg` | `MXFP4` `B` scale row group `0..3` when `fmt == 2`; must be `0` for `BF16`/`FP16`. |
| `rs2` | `[63:51]` | `reserved` | Must be `0`. |

### Operand layouts, packing, and validity tracking

| Operand | Footprint | Addressing and alignment |
| --- | --- | --- |
| `SMEM A` (`a_tmem = 0`) | `256 B` | `a_addr` is 128B-aligned in `0..65280`. Row `r` (`0..7`) starts at `a_addr + 32*r` (`32 B` per row). |
| `SMEM B` | `32*N B` | `b_offset` is 128B-aligned (`256 / 512 / 1,024 B` for `N = 8 / 16 / 32`). Column `c` (`0..N-1`) starts at `b_offset + 32*c` (`32 B` per column). |
| `TMEM A` (`a_tmem = 1`) | `8 × 8` cells | `a_col` is 4-col-aligned in `0..504`. Occupies `(a_rg, [a_col, a_col + 8))`; row `r` reads 8 packed 32-bit words at TMEM row `8*a_rg + r`, columns `a_col .. a_col + 7`. |
| `D` / old `C` | `8 × N` cells | `d_col` is 4-col-aligned with `d_col + N <= 512`. Occupies `(d_rg, [d_col, d_col + N))`; element `(r, c)` resides at TMEM row `8*d_rg + r`, column `d_col + c`. |
| `MXFP4 A` scales (`fmt = 2`) | `8 × 1` cells | `sa_col` in `0..511`, `sa_rg` in `0..3`. Row `r` (`0..7`) reads TMEM cell `(8*sa_rg + r, sa_col)`. |
| `MXFP4 B` scales (`fmt = 2`) | `8 × (N/8)` cells | `sb_col` in `0 .. 512 - N/8`, `sb_rg` in `0..3`. Column `c` (`0..N-1`) reads TMEM cell `(8*sb_rg + (c mod 8), sb_col + floor(c / 8))`. |

**K-packing and scales:**
Each 32-byte row (`A`) or column (`B`) holds `8` consecutive 32-bit words (`w = 0..7`) with increasing `K` packed from the least significant bits first:
- `BF16` and `FP16` (`K = 16`): `2` elements per 32-bit word (`bits[15:0]` holds `k = 2w`, `bits[31:16]` holds `k = 2w + 1`).
- `MXFP4` (`K = 64`): `8` E2M1 4-bit nibbles per 32-bit word (`bits[4m + 3 : 4m]` holds `k = 8w + m` for `m = 0..7`).
- Each 32-bit `MXFP4` scale cell holds two 8-bit E8M0 scale exponents: `bits[7:0]` scales `K = 0..31` and `bits[15:8]` scales `K = 32..63` (bits `[31:16]` are ignored).

**`2,048`-bit `valid_q` checks, admission marking, and disjointness:**
TMEM maintains a `2,048`-bit validity vector `valid_q[3:0][511:0]` covering every `(rg, col)` pair (`4` row groups × `512` columns), cleared to `0` on reset and `cta_clear`.
- Every `(rg, col)` read by an `MMA` (`TMEM A` `(a_rg, [a_col, a_col + 8))` when `a_tmem = 1`, `old C` `(d_rg, [d_col, d_col + N))` when `accum = 1`, `sa` `(sa_rg, sa_col)` and `sb` `(sb_rg, [sb_col, sb_col + N/8))` when `fmt = 2`) must satisfy `valid_q[rg][col] == 1` at `MMA` issue.
- Within a single `MMA` command, the destination range `(d_rg, [d_col, d_col + N))` must be completely disjoint from `TMEM A` (when `a_tmem = 1`), `sa` (when `fmt = 2`), and `sb` (when `fmt = 2`).
- Upon admission of a legal `MMA`, hardware marks `valid_q[d_rg][d_col .. d_col + N - 1] = 1` immediately, allowing back-to-back dependent `MMA`s (such as accumulation chains or consuming `D` as `TMEM A`) without an intervening wait; hardware per-`(rg, col)` dependency tracking delays younger TMEM reads until older overlapping `D` write acknowledgements settle.

**4-record MMA command queue:**
Each core implements a `4`-record ordered `MMA` command queue.
- **Admission:** A legal `MMA` acquires a free queue record, marks `valid_q[d_rg][d_col .. d_col + N - 1]`, registers as an uncommitted `MMA` for the issuing warp's next `MMA_COMMIT`, and returns `0`. When all `4` records are occupied, a legal `MMA` stalls the issuing warp cleanly (while peer warps and TMA continue) until the oldest record retires on rising edge `e` after all its `D` write acknowledgements settle, becoming available for admission on `e + 1`.
- **Rejection:** Any `MMA` failing mask/uniformity, reserved-zero bits, `n_code`/`fmt` legality, `a_rg`/scale zeroing rules, alignment/bounds, within-command disjointness, or prior-writer `valid_q` checks is rejected immediately with `UINT32_MAX` and **zero state mutation**: it allocates no queue record, accesses no SMEM or TMEM operands, updates no `valid_q` bits, and is excluded from `MMA_COMMIT`.

## 3. Banked SMEM and 64-bit 1D TMA

Each core owns `64 KiB` of Banked SMEM directly mapped into the core LSU address space over `[0x0800_0000, 0x0801_0000)` (`SMEM_BASE = 0x0800_0000`), organized as `32` banks × `32` bits (word at SMEM byte offset `off` maps to bank `(off >> 2) & 31`; each aligned `128 B` line spans all 32 banks once). Warps read and write SMEM directly using ordinary RV64 LSU loads and stores (honoring `SIMTMASK`). Before a Tensor Core `MMA` reads SMEM bytes written by prior LSU stores, software must execute `FENCE.ASYNC.SMEM` (`funct7 = 1, funct3 = 6`). See the [U250 memory map](../../experiments/level3-rtl/e14-fpga/README.md#kernel-wrapper-memory-map-and-cluster-l2) for the physical DRAM aperture and cluster L2 organization.

### `TMA_DESC` (`funct7 = 0, funct3 = 4`) and `TMA_ISSUE_1D` (`funct7 = 0, funct3 = 5`)

| Instruction | Operand | Bits | Field | Encoding and validation rules |
| --- | --- | --- | --- | --- |
| `TMA_DESC` | `rs1` | `[63:0]` | `global_base` | 64-byte-aligned 64-bit DRAM byte address (`global_base[5:0] == 0`). |
| `TMA_DESC` | `rs2` | `[2:0]` | `slot` | Descriptor slot `0..7`. |
| `TMA_DESC` | `rs2` | `[4:3]` | `elem_log2` | Log2 element size in bytes (`0 -> 1 B`, `1 -> 2 B`, `2 -> 4 B`, `3 -> 8 B`). |
| `TMA_DESC` | `rs2` | `[5]` | `reserved` | Must be `0`. |
| `TMA_DESC` | `rs2` | `[15:6]` | `tile_lines` (`L`) | Number of `128 B` SMEM lines per transfer, `1 <= L <= 512`. |
| `TMA_DESC` | `rs2` | `[47:16]` | `total_bursts` (`T`) | Total `64 B` bursts covered by this descriptor, `2*L <= T <= 2^32 - 1`. |
| `TMA_DESC` | `rs2` | `[63:48]` | `reserved` | Must be `0`. |
| `TMA_ISSUE_1D` | `rs1` | `[15:0]` | `smem_offset` | 128-byte-aligned SMEM byte offset (`smem_offset[6:0] == 0`), `smem_offset + 128*L <= 65536`. |
| `TMA_ISSUE_1D` | `rs1` | `[18:16]` | `desc_slot` | Valid descriptor slot `0..7` previously programmed by `TMA_DESC` in this CTA. |
| `TMA_ISSUE_1D` | `rs1` | `[22:19]` | `bar_slot` | Initialized barrier slot `0..15` (`valid[bar_slot] == 1`) when `bar_en == 1`; must be `0` if `bar_en == 0`. |
| `TMA_ISSUE_1D` | `rs1` | `[23]` | `bar_en` | `1` to debit `128*L` from `tx_bytes[bar_slot]` on the final registered SMEM write ACK. `0` selects an unbound transfer. |
| `TMA_ISSUE_1D` | `rs1` | `[63:24]` | `reserved` | Must be `0`. |
| `TMA_ISSUE_1D` | `rs2` | `[63:0]` | `elem_coord` | Unsigned 64-bit starting element coordinate. |

**64-bit bounds and admission semantics:**
- `TMA_DESC` evaluates `[global_base, global_base + 64*T)` in full 64-bit unsigned arithmetic with no 32-bit truncation and no 64-bit address wrap, verifying that the entire range lies within the platform DRAM aperture ([U250 memory map](../../experiments/level3-rtl/e14-fpga/README.md#kernel-wrapper-memory-map-and-cluster-l2)). A rejected `TMA_DESC` returns `UINT32_MAX` and leaves the target descriptor slot unmodified.
- `TMA_ISSUE_1D` computes `off = elem_coord << elem_log2` without 64-bit overflow (`elem_coord >> (64 - elem_log2) == 0` for `elem_log2 > 0`), requiring `off[5:0] == 0` and `(off >> 6) + 2*L <= T` (checked without overflow).
- A bound issue of `L` lines to slot `s` requires `tx_bytes[s] - 128*(pending_lines[s] + L) >= -2^24` in widened signed arithmetic. Count every line of each accepted bound transfer until its final ACK, including commands still in the FIFO. This reserves room for completions that precede `EXPECT_TX`. An invalid issue returns `UINT32_MAX` without allocating a transfer or changing reservations.
- A valid issue waits for space in the **8-entry TMA FIFO**, including space from a simultaneous pop. Admission snapshots `(global_base + off, smem_offset, L, bar_en, bar_slot)`. Reprogramming the descriptor cannot change a queued or active transfer. Moving to one of four active entries preserves its reservation.
- TMA assembles `2*L` bursts of `64 B` into `L` SMEM lines. The final line commits on grant `g`. On its registered ACK at `g + 1`, retire the transfer and, if bound, release all `L` reserved lines and deliver one `COMPLETE_TX(128*L)`. This deduction can leave a negative balance until the matching expectation arrives.
- Software keeps source bytes immutable after publishing prior LSU stores with `FENCE.GMEM`. Give all live transfers pairwise disjoint SMEM destination ranges `[smem_offset, smem_offset + 128*L)`. Exclude LSU and MMA accesses to each range until `WAIT_TMA` or a correctly budgeted `PHASE_WAIT` proves completion. Hardware does not detect overlapping destinations or guarantee their write order.

## 4. Asynchronous commits, byte barriers and fences

Each core provides **16 core-local barrier slots (`0..15`)**. Every slot holds `valid` (`1b`), `parity` (`1b`, initialized to `0`), `init_arrivals` (`8b`, `1..255`), `rem_arrivals` (`8b`, `0..255`), and a **signed 25-bit byte counter `tx_bytes` (`[-16,777,216, +16,777,215]`)**. All 16 slots are cleared to zero on reset and `cta_clear`.

**Phase accounting.** Let `C` count all pre-edge live commits for this slot, including those delivering now, and let `D` count just those deliveries. A new `MMA_COMMIT` or `ARRIVE_EXPECT_TX` needs `rem_arrivals > C`. This reserves one arrival for each admitted commit through delivery. A new commit contributes to `C` on the next edge and does not itself decrement `rem_arrivals` at admission.

For a native slot combine updates once per edge. Subtract `D` and one more for an accepted `ARRIVE_EXPECT_TX` from `rem_arrivals`. Add accepted expectation bytes and subtract the final bound TMA ACK's bytes from `tx_bytes`. Test the positive limit before the deduction. When a valid slot's resulting counts are both zero, flip parity, reload `rem_arrivals = init_arrivals` and wake matching waiters. Software must budget all transfers for a phase before its last arrival can complete it. Reservations protect the numeric bounds and do not themselves contribute to phase completion.

| Instruction | `rs1` (`[63:0]`) | `rs2` (`[63:0]`) | Rules and state transitions |
| --- | --- | --- | --- |
| `BAR_INIT` `(1, 0)` | `slot` (`0..15`, `rs1[63:4] == 0`) | `init_arrivals` (`1..255`, `rs2[63:8] == 0`) | Requires no pre-edge waiter, queued or active bound TMA, or live commit on this slot. A final ACK or delivery on this edge still blocks initialization. Sets `valid = 1`, `parity = 0`, `init_arrivals = rem_arrivals = rs2[7:0]` and `tx_bytes = 0`. Returns `0`. |
| `EXPECT_TX` `(1, 1)` | `slot` (`0..15`, `rs1[63:4] == 0`, `valid[slot] == 1`) | `bytes` (`0..16,777,215`, `rs2[63:24] == 0`) | Requires `tx_bytes + bytes <= 16,777,215`. Adds the specified bytes with no arrival and returns `0`. |
| `ARRIVE_EXPECT_TX` `(1, 2)` | `slot` (`0..15`, `rs1[63:4] == 0`, `valid[slot] == 1`) | `bytes` (`0..16,777,215`, `rs2[63:24] == 0`) | Requires `rem_arrivals > C` and `tx_bytes + bytes <= 16,777,215`. Adds the specified bytes and consumes one arrival atomically. Returns the pre-edge parity bit. |
| `MMA_COMMIT` `(0, 1)` | `bar_slot` (`0..15`, `rs1[63:4] == 0`, `valid[bar_slot] == 1`) | `x0` (`0`) | Requires `rem_arrivals > C`. Waits for a free entry in the shared eight-record tracker. On acceptance `c`, snapshot prior uncommitted MMA records of this warp, excluding completions and admissions on `c`. Clear the prior warp mask and return `0`. An empty snapshot delivers one arrival on `c + 1`. Otherwise deliver one edge after the final covered D ACK. Satisfied records deliver in parallel and free on delivery. |
| `PHASE_TEST` `(1, 3)` | `slot` (`0..15`, `rs1[63:4] == 0`, `valid[slot] == 1`) | `expected_phase` (`0` or `1`, `rs2[63:1] == 0`) | **Consumer-only, non-arriving poll.** Requires `valid[slot] == 1`. Modifies no counts and never parks. Samples pre-edge `parity[slot]`: returns `1` if `parity[slot] != expected_phase`, or `0` otherwise. |
| `PHASE_WAIT` `(1, 4)` | `slot` (`0..15`, `rs1[63:4] == 0`, `valid[slot] == 1`) | `expected_phase` (`0` or `1`, `rs2[63:1] == 0`) | **Consumer-only, non-arriving wait.** Requires `valid[slot] == 1`. Modifies no counts. Evaluates post-same-edge `parity'[slot]`: returns `1` immediately if `parity'[slot] != expected_phase`; otherwise parks only the issuing warp until `parity'[slot] != expected_phase`, then wakes and returns `1`. |
| `WAIT_MMA` `(0, 2)` | `x0` (`0`) | `x0` (`0`) | Parks the issuing warp until all live commands in the core's 4-record MMA command queue and any pending `MMA_COMMIT` arrivals drain and all `D` write acknowledgements settle; returns `0`. Does not wait for the TMA FIFO. |
| `WAIT_TMA` `(1, 5)` | `x0` (`0`) | `x0` (`0`) | Returns `0` when both the 8-entry FIFO and the four-entry active table have drained through final SMEM ACKs and any corresponding byte deductions. Independent of the MMA queue. |
| `FENCE.ASYNC.SMEM` `(1, 6)` | `x0` (`0`) | `x0` (`0`) | Orders all prior warp LSU stores to Banked SMEM `[0x0800_0000, 0x0801_0000)` before subsequent asynchronous Tensor Core (`MMA`) reads or `TMA` transfers; returns `0` once prior SMEM stores commit to the 32-bank SMEM fabric. |
| `FENCE.GMEM` `(1, 7)` | `x0` (`0`) | `x0` (`0`) | Drains prior warp `LSU` global stores from the core's **`WT-WNA`** (`Write-Through, Write-Update-on-Hit, No-Write-Allocate`) `16 KiB` L1D write buffer through the Cluster L2 until the issuing core has received all of its `DDR[0]` AXI4 write responses—making stores visible at Cluster L2 and DRAM scope—then executes a `1`-cycle L1D clean-line flash-invalidation and returns `0`. Consumer cores reloading shared global buffers written by another core must execute consumer `FENCE.GMEM` invalidation or use disjoint addresses. |

**Retirement and rejection.** A parked wait or fence requires both its response and its wake. The two can arrive in either order or together. The warp writes its result once and may resume on the edge after the later event, subject to writeback. An unparked command needs only its response.

Invalid mask, uniformity, encoding, slot, count or phase checks, conflicting `BAR_INIT` references, exhausted arrival capacity and expectation overflow reject the command. Return `UINT32_MAX` across the eight lanes without parking or modifying the target state. Concurrent independent deliveries and TMA ACKs still take effect. Observe the prior flip with `PHASE_WAIT` or `PHASE_TEST == 1` before reusing a phase.

## 5. Row-grouped TMEM register windows

`LD16` `(0, 6)`, `ST16` `(0, 7)`, and `READ` `(0, 3)` transfer TMEM data directly to and from the issuing warp's registers using uniform 64-bit `rs1` with exact layout `{46'd0, rg[1:0], 7'd0, base_col[8:0]}` and `rs2 = x0`.

- **Address bounds:** `base_col <= 496` for `LD16` and `ST16` (`base_col + 16 <= 512`, no alignment restriction within `0..496`); `col <= 511` for `READ`. Bits `rs1[63:18]` and `rs1[15:9]` must be `0`.
- **Lane and row-group mapping:** Lane `i` (`0..7`) maps to TMEM row `r = 8*rg + i` (`rows 0..7` for `rg = 0`, `8..15` for `rg = 1`, `16..23` for `rg = 2`, `24..31` for `rg = 3`).
- **`LD16`:** Loads `16` consecutive 32-bit cells `(8*rg + i, base_col + j)` (`j = 0..15`) into lane `i`'s floating-point registers `f0..f15`, writing each 32-bit payload **NaN-boxed** (`0xffff_ffff_0000_0000 | payload32`) via `SIMD_WBU`. For any column `base_col + j` where `valid_q[rg][base_col + j] == 0`, hardware substitutes `0xffff_ffff` (NaN-boxed) while returning status `0`. A **rejected `LD16`** returns `UINT32_MAX` and **leaves `f0..f15` completely unchanged**.
- **`ST16`:** Reads the low 32 payload bits of `f0..f15` through the warp's FP register-file port and writes `(8*rg + i, base_col + j)` (`j = 0..15`). `ST16` returns `0` only after the **final TMEM bank write acknowledgement** settles and marks `valid_q[rg][base_col +: 16] = 1`. A **rejected `ST16`** returns `UINT32_MAX` and **changes no TMEM cells and no `valid_q` bits**.
- **`READ`:** Reads the single cell `(8*rg + i, col)` for lane `i` when `valid_q[rg][col] == 1` and returns the zero-extended 32-bit word in `rd` (without touching `f0..f15`). If `col > 511`, reserved bits are nonzero, `SIMTMASK != 0xff`, operands are non-uniform, or `valid_q[rg][col] == 0`, `READ` returns `UINT32_MAX` (`0x0000_0000_ffff_ffff`) with zero state mutation (note that `0xffff_ffff` can also be a valid stored cell payload).

**Concurrency and scoreboards.** Disjoint window and MMA accesses can overlap. An `ST16` waits for older overlapping D ACKs and the final capture of each overlapping TMEM source, including any future reads. The engine can still use its captured copy. While `ST16` is active, a younger overlapping MMA waits until `e_st_ack + 1` before inspecting validity, including when `rd = x0`. Software can synchronize MMA results with `MMA_COMMIT` plus `PHASE_WAIT` or with `WAIT_MMA`.

Each warp tracks `f0..f15` through `LD16` writeback and `ST16` source capture. A window result targeting `rd != x0` blocks younger reads **and writes** of that GPR in the same warp until the edge after integer writeback transfers. A stalled `READ` preserves all eight independently zero-extended lane values. A stalled `ST16` status write extends the GPR hazard without extending the TMEM write hazard.

## 6. Three-way overlapped BF16 example

The self-contained RV64 C11 example below processes `num_tiles` (`1..112`) contiguous `768 B` BF16 input panels starting at 64-byte-aligned 64-bit DRAM address `panel_base`:
- Each `768 B` panel holds `256 B` of `SMEM A` (`8 × 16` BF16, `8` rows × `32 B`) followed immediately by `512 B` of `SMEM B` (`16 × 16` BF16, `16` columns × `32 B`), representing `6` `128 B` lines (`elem_log2 = 2`, `192` 4-byte elements per tile, `12` `64 B` bursts per tile).
- Inputs double-buffer between Banked SMEM `0x0800_0000` (offset `0x0000`) and `0x0800_0400` (offset `0x0400`), `M8N16` `BF16` outputs double-buffer in TMEM `rg = 0, d_col = 0` and `d_col = 16`, and finalized FP32 rows (`512 B` per tile) are written to Banked SMEM starting at `0x0800_2000`.
- Ping-pong barrier slots `0, 1` (`TMA`) and `2, 3` (`MMA_COMMIT`) prevent phase double-flips across iterations and protect SMEM buffer reuse until `MMA(t - 1)` finishes. In each steady-state iteration `t`, `MMA(t)` + `MMA_COMMIT` enters the 4-record Tensor Core queue first; once `PHASE_WAIT` confirms `MMA(t - 1)` completed, `TMA(t + 1)` launches into the freed SMEM buffer and `LD16(t - 1)` + Banked SMEM output stores execute concurrently with **both** `TMA(t + 1)` and `MMA(t)`. A trailing `FENCE.ASYNC.SMEM` ensures all Banked SMEM output stores reach the SMEM fabric.

```c
#include <stdint.h>

typedef struct {
    uint32_t words[16];
} ob4_window_t;

static inline uint32_t ob4_float_bits(float v) {
    union {
        float f;
        uint32_t u;
    } cvt = { .f = v };
    return cvt.u;
}

static inline uint32_t ob4_lane_id(void) {
    uint64_t lane;
    __asm__ volatile (".insn r 0x33, 0, 0x60, %0, x0, x0" : "=r"(lane));
    return (uint32_t)lane;
}

static inline uint32_t ob4_tma_desc_1d(uint32_t slot, uint64_t global_base,
                                       uint32_t elem_log2, uint32_t tile_lines,
                                       uint32_t total_bursts) {
    if (slot > 7u || elem_log2 > 3u || tile_lines == 0u || tile_lines > 512u ||
        total_bursts < 2u * tile_lines) {
        return UINT32_MAX;
    }
    const uint64_t cfg = (uint64_t)(slot & 7u)
                       | ((uint64_t)(elem_log2 & 3u) << 3)
                       | ((uint64_t)(tile_lines & 0x3ffu) << 6)
                       | ((uint64_t)total_bursts << 16);
    uint64_t status;
    __asm__ volatile (".insn r 0x5b, 4, 0, %0, %1, %2"
                      : "=r"(status)
                      : "r"(global_base), "r"(cfg)
                      : "memory");
    return (uint32_t)status;
}

static inline uint32_t ob4_tma_issue_1d(uint32_t desc_slot, uint32_t smem_offset,
                                        uint64_t elem_coord, uint32_t bar_en,
                                        uint32_t bar_slot) {
    if (desc_slot > 7u || smem_offset > 65535u || bar_en > 1u ||
        bar_slot > 15u || (bar_en == 0u && bar_slot != 0u)) {
        return UINT32_MAX;
    }
    const uint64_t req = (uint64_t)(smem_offset & 0xffffu)
                       | ((uint64_t)(desc_slot & 7u) << 16)
                       | ((uint64_t)(bar_slot & 0xfu) << 19)
                       | ((uint64_t)(bar_en & 1u) << 23);
    uint64_t status;
    __asm__ volatile (".insn r 0x5b, 5, 0, %0, %1, %2"
                      : "=r"(status)
                      : "r"(req), "r"(elem_coord)
                      : "memory");
    return (uint32_t)status;
}

static inline uint32_t ob4_bar_init(uint32_t bar_slot, uint32_t init_arrivals) {
    if (bar_slot > 15u || init_arrivals == 0u || init_arrivals > 255u) {
        return UINT32_MAX;
    }
    const uint64_t slot = (uint64_t)bar_slot;
    const uint64_t count = (uint64_t)init_arrivals;
    uint64_t status;
    __asm__ volatile (".insn r 0x5b, 0, 1, %0, %1, %2"
                      : "=r"(status)
                      : "r"(slot), "r"(count)
                      : "memory");
    return (uint32_t)status;
}

static inline uint32_t ob4_arrive_expect_tx(uint32_t bar_slot, uint32_t tx_bytes) {
    if (bar_slot > 15u || tx_bytes > 0x00ffffffu) {
        return UINT32_MAX;
    }
    const uint64_t slot = (uint64_t)bar_slot;
    const uint64_t bytes = (uint64_t)tx_bytes;
    uint64_t old_phase;
    __asm__ volatile (".insn r 0x5b, 2, 1, %0, %1, %2"
                      : "=r"(old_phase)
                      : "r"(slot), "r"(bytes)
                      : "memory");
    return (uint32_t)old_phase;
}

static inline uint32_t ob4_phase_wait(uint32_t bar_slot, uint32_t expected_phase) {
    if (bar_slot > 15u || expected_phase > 1u) {
        return UINT32_MAX;
    }
    const uint64_t slot = (uint64_t)bar_slot;
    const uint64_t phase = (uint64_t)expected_phase;
    uint64_t status;
    __asm__ volatile (".insn r 0x5b, 4, 1, %0, %1, %2"
                      : "=r"(status)
                      : "r"(slot), "r"(phase)
                      : "memory");
    return (uint32_t)status;
}

static inline uint32_t ob4_mma_m8n16_bf16(uint32_t a_offset, uint32_t b_offset,
                                          uint32_t d_rg, uint32_t d_col,
                                          uint32_t accum) {
    if (a_offset > 65280u || b_offset > 65024u || d_rg > 3u ||
        d_col > 496u || accum > 1u) {
        return UINT32_MAX;
    }
    const uint64_t rs1 = (uint64_t)(a_offset & 0xffffu)
                       | ((uint64_t)(d_col & 0x1ffu) << 24)
                       | ((uint64_t)(d_rg & 3u) << 33);
    const uint64_t rs2 = (uint64_t)(b_offset & 0xffffu)
                       | (UINT64_C(1) << 16)
                       | ((uint64_t)(accum & 1u) << 21);
    uint64_t status;
    __asm__ volatile (".insn r 0x5b, 0, 0, %0, %1, %2"
                      : "=r"(status)
                      : "r"(rs1), "r"(rs2)
                      : "memory");
    return (uint32_t)status;
}

static inline uint32_t ob4_mma_commit(uint32_t bar_slot) {
    if (bar_slot > 15u) {
        return UINT32_MAX;
    }
    const uint64_t slot = (uint64_t)bar_slot;
    uint64_t status;
    __asm__ volatile (".insn r 0x5b, 1, 0, %0, %1, x0"
                      : "=r"(status)
                      : "r"(slot)
                      : "memory");
    return (uint32_t)status;
}

static inline uint32_t ob4_tmem_ld16(uint32_t rg, uint32_t base_col, ob4_window_t *out) {
    if (rg > 3u || base_col > 496u) {
        return UINT32_MAX;
    }
    const uint64_t addr = ((uint64_t)(rg & 3u) << 16) | (uint64_t)(base_col & 0x1ffu);
    register float reg0  __asm__("f0"),  reg1  __asm__("f1"),
                   reg2  __asm__("f2"),  reg3  __asm__("f3"),
                   reg4  __asm__("f4"),  reg5  __asm__("f5"),
                   reg6  __asm__("f6"),  reg7  __asm__("f7"),
                   reg8  __asm__("f8"),  reg9  __asm__("f9"),
                   reg10 __asm__("f10"), reg11 __asm__("f11"),
                   reg12 __asm__("f12"), reg13 __asm__("f13"),
                   reg14 __asm__("f14"), reg15 __asm__("f15");
    uint64_t status;
    __asm__ volatile (
        ".insn r 0x5b, 6, 0, %[st], %[a], x0"
        : [st] "=&r"(status),
          "=f"(reg0),  "=f"(reg1),  "=f"(reg2),  "=f"(reg3),
          "=f"(reg4),  "=f"(reg5),  "=f"(reg6),  "=f"(reg7),
          "=f"(reg8),  "=f"(reg9),  "=f"(reg10), "=f"(reg11),
          "=f"(reg12), "=f"(reg13), "=f"(reg14), "=f"(reg15)
        : [a] "r"(addr)
        : "memory"
    );
    if ((uint32_t)status != 0u) {
        return (uint32_t)status;
    }
    out->words[0]  = ob4_float_bits(reg0);  out->words[1]  = ob4_float_bits(reg1);
    out->words[2]  = ob4_float_bits(reg2);  out->words[3]  = ob4_float_bits(reg3);
    out->words[4]  = ob4_float_bits(reg4);  out->words[5]  = ob4_float_bits(reg5);
    out->words[6]  = ob4_float_bits(reg6);  out->words[7]  = ob4_float_bits(reg7);
    out->words[8]  = ob4_float_bits(reg8);  out->words[9]  = ob4_float_bits(reg9);
    out->words[10] = ob4_float_bits(reg10); out->words[11] = ob4_float_bits(reg11);
    out->words[12] = ob4_float_bits(reg12); out->words[13] = ob4_float_bits(reg13);
    out->words[14] = ob4_float_bits(reg14); out->words[15] = ob4_float_bits(reg15);
    return 0u;
}

static inline uint32_t ob4_fence_async_smem(void) {
    uint64_t status;
    __asm__ volatile (".insn r 0x5b, 6, 1, %0, x0, x0" : "=r"(status) :: "memory");
    return (uint32_t)status;
}

uint32_t run_bf16_pipeline(uint64_t panel_base, uint32_t num_tiles) {
    if (num_tiles == 0u || num_tiles > 112u) {
        return UINT32_MAX;
    }
    if (ob4_tma_desc_1d(0u, panel_base, 2u, 6u, 12u * num_tiles) != 0u) {
        return UINT32_MAX;
    }
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (ob4_bar_init(s, 1u) != 0u) {
            return UINT32_MAX;
        }
    }

    const uint32_t lane = ob4_lane_id();
    uint32_t tma_phase[2] = {0u, 0u};
    uint32_t mma_phase[2] = {0u, 0u};

    tma_phase[0] = ob4_arrive_expect_tx(0u, 768u);
    if (tma_phase[0] > 1u ||
        ob4_tma_issue_1d(0u, 0x0000u, 0ULL, 1u, 0u) != 0u) {
        return UINT32_MAX;
    }

    for (uint32_t t = 0u; t < num_tiles; ++t) {
        const uint32_t cur = t & 1u;
        const uint32_t smem_cur = cur ? 0x0400u : 0x0000u;

        if (ob4_phase_wait(cur, tma_phase[cur]) != 1u) {
            return UINT32_MAX;
        }
        if (ob4_mma_m8n16_bf16(smem_cur, smem_cur + 256u, 0u, 16u * cur, 0u) != 0u ||
            ob4_mma_commit(2u + cur) != 0u) {
            return UINT32_MAX;
        }

        if (t > 0u) {
            const uint32_t prev = (t - 1u) & 1u;
            if (ob4_phase_wait(2u + prev, mma_phase[prev]) != 1u) {
                return UINT32_MAX;
            }
            mma_phase[prev] ^= 1u;

            if (t + 1u < num_tiles) {
                const uint32_t nxt = (t + 1u) & 1u;
                const uint32_t smem_nxt = nxt ? 0x0400u : 0x0000u;
                tma_phase[nxt] = ob4_arrive_expect_tx(nxt, 768u);
                if (tma_phase[nxt] > 1u ||
                    ob4_tma_issue_1d(0u, smem_nxt, (uint64_t)(t + 1u) * 192ULL, 1u, nxt) != 0u) {
                    return UINT32_MAX;
                }
            }

            ob4_window_t win;
            if (ob4_tmem_ld16(0u, 16u * prev, &win) != 0u) {
                return UINT32_MAX;
            }
            volatile uint32_t *const dst = (volatile uint32_t *)(uintptr_t)(
                0x08002000ULL + (uint64_t)(t - 1u) * 512ULL + (uint64_t)lane * 64ULL);
            for (uint32_t j = 0u; j < 16u; ++j) {
                dst[j] = win.words[j];
            }
        } else if (num_tiles > 1u) {
            tma_phase[1] = ob4_arrive_expect_tx(1u, 768u);
            if (tma_phase[1] > 1u ||
                ob4_tma_issue_1d(0u, 0x0400u, 192ULL, 1u, 1u) != 0u) {
                return UINT32_MAX;
            }
        }
    }

    const uint32_t last = num_tiles - 1u;
    const uint32_t last_idx = last & 1u;
    if (ob4_phase_wait(2u + last_idx, mma_phase[last_idx]) != 1u) {
        return UINT32_MAX;
    }
    ob4_window_t win;
    if (ob4_tmem_ld16(0u, 16u * last_idx, &win) != 0u) {
        return UINT32_MAX;
    }
    volatile uint32_t *const dst = (volatile uint32_t *)(uintptr_t)(
        0x08002000ULL + (uint64_t)last * 512ULL + (uint64_t)lane * 64ULL);
    for (uint32_t j = 0u; j < 16u; ++j) {
        dst[j] = win.words[j];
    }

    if (ob4_fence_async_smem() != 0u) {
        return UINT32_MAX;
    }
    return 0u;
}
```
