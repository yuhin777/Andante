# openbpu4_cluster_top

## Description

Top-level cluster RTL specification parameterizing both OpenBPU4 cluster profiles—**`OpenBPU4SimConfig` (`NUM_CORES = 4, DOT_P = 4, L2_BYTES = 262144`)** and **`OpenBPU4FPGAConfig` (`NUM_CORES = 2, DOT_P = 2, L2_BYTES = 131072`)**—from one unified SystemVerilog module hierarchy with **zero `#ifdef` forks**. Instantiates `NUM_CORES` independent `8`-lane RV64 SIMT cores (`openbpu4_core_top #(HART_ID, DOT_P)`), a shared non-blocking `64 B/cycle` Cluster L2 cache (`openbpu4_l2_cache #(NUM_CORES, L2_BYTES)`), reset-phase I-RAM preload logic, pre-translation 64-bit fault capture, synthesizable E14 counter latches, and the `openbpu4_u250_wrapper` XRT AXI4-Lite/AXI4 integration boundary. See [OpenBPU4 microarchitecture](../../proposal.md) and [E14](../../../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up).

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Platform clock (`50 MHz` on U250) | Rising edge samples all synchronous cluster, core, L2, and AXI4 state. |
| `rst_n` | Input | `1` bit | Platform reset | Active-low synchronous reset; resets control state without clearing bulk SRAM payloads. |
| `core_run_en_i` | Input | `1` bit | `openbpu4_u250_wrapper` | Level; held `0` during reset-phase I-RAM preload, asserted `1` to start execution at `0x8000_0000`. |
| `code_buffer_i`, `data_buffer_i` | Input | `64`, `64` bits | `openbpu4_u250_wrapper` | Static `64 B`-aligned device base addresses for I-RAM preload and DDR `axi_addr` offset. |
| `ddr_bytes_i` | Input | `64` bits | `openbpu4_u250_wrapper` | Valid DDR aperture size (`>= 16 MiB` default, up to `4 GiB`) enforced by 64-bit span checks. |
| `expected_ctas_per_core_i` | Input | `32` bits | `openbpu4_u250_wrapper` | Target CTA release count per core (`cta_release_cnt[c] == expected_ctas_per_core_i`). |
| `timeout_cycles_i` | Input | `64` bits | `openbpu4_u250_wrapper` | Maximum active cycles (`0` disables timeout) before latching `ERR_TIMEOUT`. |
| `iram_preload_we_i`, `iram_preload_addr_i`, `iram_preload_wdata_i` | Input | `1` bit, `12` bits, `64` bits | `openbpu4_u250_wrapper` | Writes `4,096 × 64b` (`32 KiB`) identically into all cores' `openbpu4_iram` while `!core_run_en_i`. |
| `m_axi_ar*`, `m_axi_r*` | Output / Input | `512`-bit AXI4 (`ARID[3:0]`, `ARADDR[63:0]`) | `DDR[0]` via `openbpu4_u250_wrapper` | Read master (`16` IDs, `ARLEN=0`, `AWSIZE/ARSIZE=6`, `64 B/cycle`) driven by `openbpu4_l2_cache`. |
| `m_axi_aw*`, `m_axi_w*`, `m_axi_b*` | Output / Input | `512`-bit AXI4 (`AWID[3:0]`, `AWADDR[63:0]`) | `DDR[0]` via `openbpu4_u250_wrapper` | Write master (`16` IDs, `AWLEN=0`, `WLAST=1`, `WSTRB[63:0]`) driven by `openbpu4_l2_cache`. |
| `cluster_done_o` | Output | `1` bit | `openbpu4_u250_wrapper` | Level asserted only after `expected_ctas_per_core`, engines idle, L1D/L2 drained, and all `BVALID`s settled. |
| `first_err_o`, `err_core_id_o`, `err_addr_o` | Output | `4`, `clog2(NUM_CORES)`, `64` bits | `openbpu4_u250_wrapper` | Latched on first fault edge (`ERR_* != 0`), recording offending core ID and 64-bit byte address. |
| `perf_counters_o` | Output | Synthesizable counter bundle | `openbpu4_u250_wrapper` | Per-CTA latched and cumulative E14 counters (CTA releases, L2 hit/miss, DXA, dot beats, D words, barriers, overlap). |

```mermaid
flowchart TB
    WRAP["openbpu4_u250_wrapper (AXI4-Lite CSR, I-RAM Preload, Fault Latch, E14 Counters)"] -->|"core_run_en_i, iram_preload, ddr_bytes_i"| TOP["openbpu4_cluster_top #(NUM_CORES, DOT_P, L2_BYTES)"]
    TOP --> C0["openbpu4_core_top #(HART_ID=0, DOT_P)"]
    TOP --> C1["openbpu4_core_top #(HART_ID=1, DOT_P)"]
    TOP -.->|"NUM_CORES=4 only"| CN["openbpu4_core_top #(HART_ID=2..3, DOT_P)"]
    C0 & C1 & CN <-->|"l1d_l2_rd / wr, dxa_l2_rd"| L2["openbpu4_l2_cache #(NUM_CORES, L2_BYTES)"]
    L2 <-->|"512-bit AXI4 (16 R/W IDs)"| DDR["DDR[0] (SLR0)"]
```

## Functionality

<a id="common-protocol"></a>

### Common protocol, `openbpu4_pkg`, and CTA lifecycle

All `12` OpenBPU4 modules follow one uniform clocking, handshake, and packing contract:

1. **Clock, reset, and `fire` semantics:**
   - Single synchronous clock `clk` sampled on the rising edge (`50 MHz` / `20 ns` target on U250 `OpenBPU4FPGAConfig`).
   - `rst_n` is an active-low **synchronous** reset clearing control valid bits, queues, credits, scoreboards, barrier slots, and `valid_q` bitmaps without requiring array-wide resets on bulk data SRAMs.
   - Logical channel `x : T` expands to `x_valid`, `x_ready`, and `x_payload : T`, with `fire = valid && ready` immediately before the rising edge. While `valid && !ready`, `valid` and the full payload remain stable. A sender generates `valid` independently of `ready`; `openbpu4_cmd_router` qualifies dispatch only by purely registered capacity-ready levels (`mma_cmd_ready`, `commit_req_ready`, `win_cmd_ready`, `dxa_issue_req_ready`, `l1d_fence_req_ready`), preventing combinational `valid -> ready` loops.
   - Packed structs pack fields high-to-low (`MSB..LSB`); array indices place low index in low bits (`bits[w*i +: w]`); multi-byte data places ascending byte addresses in ascending bit slices.

2. **Canonical `openbpu4_pkg` shared channel types (identical across all 12 specs):**

| Type | Packed fields (high to low) | Bit counts | Total bits | Owner / peer |
| --- | --- | --- | ---: | --- |
| `custom2_req_t` | `funct7_bit`, `funct3`, `rd`, `simt_mask`, `rs1_uniform`, `rs2_uniform`, `rs1`, `rs2` | `1, 3, 5, 8, 1, 1, 64, 64` | `147` | `simt_core` -> `cmd_router` |
| `custom2_sync_rsp_t` | `wid`, `rd`, `is_async_win`, `park_warp`, `status` | `3, 5, 1, 1, 32` | `42` | `cmd_router` -> `simt_core` |
| `async_ireg_wr_t` | `wid`, `rd`, `lane_mask`, `data` (`8 × 64b`) | `3, 5, 8, 512` | `528` | `tmem_window` -> `SIMD_WBU` |
| `win_freg_wr_t` | `wid`, `freg_idx`, `lane_mask`, `set_dirty_fs`, `data32` (`8 × 32b`) | `3, 4, 8, 1, 256` | `272` | `tmem_window` -> `SIMD_WBU` |
| `win_freg_rd_req_t` | `wid`, `freg_idx` (replies 1-cyc `win_freg_rd_rsp_data`: `256b`) | `3, 4` | `7` | `tmem_window` <-> FP RF |
| `mma_cmd_t` | `wid`, `fmt`, `n_code`, `a_tmem`, `accum`, `a_rg`, `a_addr`, `b_offset`, `d_rg`, `d_col`, `sa_rg`, `sa_col`, `sb_rg`, `sb_col` | `3, 2, 2, 1, 1, 2, 16, 16, 2, 9, 2, 9, 2, 9` | `76` | `cmd_router` -> `tc_mma_engine` |
| `commit_req_t` | `wid`, `bar_slot` | `3, 4` | `7` | `cmd_router` -> `tc_commit_tracker` |
| `win_cmd_t` | `wid`, `rd`, `op` (`0=LD16, 1=ST16, 2=READ`), `rg`, `col` | `3, 5, 2, 2, 9` | `21` | `cmd_router` -> `tmem_window` |
| `win_active_t` | `busy`, `is_st16`, `rg`, `col_lo`, `col_hi` | `1, 1, 2, 9, 9` | `22` | `tmem_window` -> `cmd_router` |
| `dxa_desc_t` | `elem_log2`, `tile_lines`, `total_bursts`, `global_base` | `2, 10, 32, 64` | `108` | `cmd_router` / `dxa_engine` |
| `dxa_desc_wr_t` | `slot`, `desc` | `3, 108` | `111` | `cmd_router` -> `dxa_engine` |
| `dxa_issue_req_t` | `global_addr`, `smem_row`, `tile_lines`, `bar_en`, `bar_slot` | `64, 9, 10, 1, 4` | `88` | `cmd_router` -> `dxa_engine` |
| `dxa_complete_tx_t` | `bar_slot`, `bytes` | `4, 17` | `21` | `dxa_engine` -> `barrier_unit` |
| `bar_router_req_t` | `op`, `wid`, `slot`, `arg` | `3, 3, 4, 24` | `34` | `cmd_router` -> `barrier_unit` |
| `bar_router_rsp_t` | `legal`, `park_warp`, `status` | `1, 1, 32` | `34` | `barrier_unit` -> `cmd_router` |
| `dxa_l2_rd_req_t` | `line_addr`, `burst_tag` | `58, 3` | `61` | `dxa_engine` -> `l2_cache` |
| `dxa_l2_rd_rsp_t` | `burst_tag`, `data`, `err` | `3, 512, 1` | `516` | `l2_cache` -> `dxa_engine` |
| `l1d_l2_rd_req_t` | `line_addr` | `58` | `58` | `l1d_cache` -> `l2_cache` |
| `l1d_l2_rd_rsp_t` | `data`, `err` | `512, 1` | `513` | `l2_cache` -> `l1d_cache` |
| `l1d_l2_wr_req_t` | `line_addr`, `wdata`, `wstrb` | `58, 512, 64` | `634` | `l1d_cache` -> `l2_cache` |

3. **CTA lifecycle (`START_WARP` / `END_WARP` -> `cta_clear`):**
   - `START_WARP` launches `W = (rs1 <= 1) ? 1 : rs1` warps (`1..8`) when no CTA is active (`!cta_active_q`), initializing `SIMTMASK = 8'hFF` and assigning `THREAD_BASEID = 8 * wid` (`0..56`). A uniform `rs1 > 8` or nested `START_WARP` advances PC without allocating a CTA.
   - Intermediate warps retiring via `END_WARP` deactivate independently (`warp_active_q[wid] <= 0`). When the final active warp retires via `END_WARP`, `simt_core` asserts `cta_close_req` to `openbpu4_cmd_router`, which waits for all core async engines, fabrics, and pending window/barrier waiters to drain, latches per-CTA E14 performance snapshots, and pulses `cta_clear` for `1` cycle—synchronously clearing TMEM `valid_q[3:0][511:0]`, DXA `dxa_desc_valid_q[7:0]`, commit tracker masks (`occupied_q`, `uncommitted_mask_q`), and all `16` barrier slots + `8` waiter entries before acknowledging `cta_close_ack`.

<a id="memory-map"></a>

### 64-bit physical memory map and pre-translation range checks

Every core operates on a unified 64-bit physical address space across instruction fetch, `LSU`, `DXA`, and Cluster `L2`:

| Physical byte range (exclusive end) | Size | Target resource and address translation |
| --- | ---: | --- |
| `[0x0000_0000_0800_0000, 0x0000_0000_0801_0000)` | `64 KiB` | Per-core uncached 32-bank SMEM (`off[15:0] = paddr[15:0]`), arbitrated `TC > DXA > LSU`. |
| `[0x0000_0000_8000_0000, 0x0000_0000_8000_8000)` | `32 KiB` | Per-core preloaded `openbpu4_iram` (`0x8000_0000` reset vector; zero AXI4 instruction refills). |
| `[0x0000_0001_0000_0000, 0x0000_0001_0000_0000 + ddr_bytes_i)` | Up to `4 GiB` | Shared global DDR via private `16 KiB` L1D, pipelined `DXA`, and Cluster `L2`: `axi_addr = data_buffer_i + (paddr - 64'h0000_0001_0000_0000)`. |

- **Pre-translation 64-bit byte-span checks (65-bit overflow-free arithmetic):**
  - **Instruction fetch:** Every instruction fetch `[pc, pc + 4)` must satisfy `(pc >= 64'h8000_0000) && ({1'b0, pc} + 65'd4 <= 65'h0_0000_8000_8000)`. Any out-of-range fetch faults (`ERR_FETCH_OOB`) without wrap or AXI access.
  - **`LSU` loads/stores:** For every active lane (`SIMTMASK[i] == 1`), compute `end_paddr = {1'b0, lane_paddr} + (65'd1 << size)` before aperture routing. Every active lane must lie completely inside SMEM (`[0x0800_0000, 0x0801_0000)`) or DDR (`[0x1_0000_0000, 0x1_0000_0000 + ddr_bytes_i)`), and all active lanes within one instruction must target the same aperture. Cross-aperture lanes, unexpected MMIO addresses, or out-of-range spans fault in ascending lane order (`0..7`) with `ERR_LSU_OOB` / `ERR_MMIO` without issuing to SMEM or L1D.
  - **`DXA` descriptors/issues:** `openbpu4_cmd_router` checks `[global_base, global_base + (total_bursts << 6))` against `[0x1_0000_0000, 0x1_0000_0000 + ddr_bytes_i)` in `65`-bit arithmetic on `DXA_DESC` and overflow-free `(elem_coord << elem_log2)` + burst bounds on `DXA_ISSUE_1D`, rejecting illegal transfers with `UINT32_MAX`.

<a id="core-boundary"></a>

### `openbpu4_core_top #(HART_ID, DOT_P)` and `openbpu4_async_subsystem_top`

Each of the `NUM_CORES` parameterized core instances `openbpu4_core_top #(parameter int HART_ID = 0, parameter int DOT_P = 4)` contains four core-local subsystems (`56 RAMB36` primary SRAM budget per core on U250):

1. **`openbpu4_iram` (`32 KiB`, `4,096 × 64b`, `8 RAMB36`):** Synchronous instruction memory preloaded from `code_buffer` during `!core_run_en_i`, read-only during execution at `[0x8000_0000, 0x8000_8000)`.
2. **`openbpu4_simt_core` (`NutCore`-derived RV64IMAFD_Zicsr, `SIMT_Width = 8`, `Warp_Max = 8`):**
   - Exposes `mhartid` (`0xf14`) = `HART_ID` (`0..3` SIM / `0..1` FPGA), `THREAD_BASEID` (`0x00e`) = `8 * wid`, `LANE_ID`, and `SIMTMASK` (`0x00a`, reset/entry `8'hFF`; `8'h00` executes ALU/FPU/LSU/`SHFL.*` as zero-mutation no-ops while `funct7 = 0, 1` rejects `SIMTMASK != 0xFF`).
   - Executes `SHFL.{UP, DOWN, BFLY, IDX}` (`funct7 = 2`) in `1` cycle across the `8`-lane crossbar in `ALU_SIMT`.
   - Implements `1`-cycle `64 B` coalescing in `LSU` (up to `8 × 8 B` contiguous line beat), preserving strict ascending lane order (`0..7`) on bank conflicts, uncached serialization, and faults. Routes SMEM `[0x0800_0000, 0x0801_0000)` to `openbpu4_smem_fabric` and DDR `[0x1_0000_0000, ...)` to `openbpu4_l1d_cache`.
   - Connects scoreboard & async writeback ports to `SIMD_ISU` / `SIMD_WBU` / `FRegFile`: `win_freg_busy[7:0][15:0]`, `win_ireg_busy[7:0][31:1]`, `warp_waiting[7:0]`, `warp_woke[7:0]`, `async_ireg_wr` (`528b`), `win_freg_wr` (`272b`, NaN-boxed to `64'hffff_ffff_0000_0000 | word32` and setting `csr.fpu.dirty_fs` inside `SIMD_WBU`), `win_freg_rd_req` (`7b`) / `win_freg_rd_rsp_data` (`256b`, `1`-cycle synchronous RF read), and `custom2_req[8]` / `custom2_rsp[8]`.
   - Legacy `MAT4X4` (`opcode = 0x2b`) traps as illegal instruction (`mcause = 2` -> `ERR_ILLEGAL_INSTR`).
3. **`openbpu4_l1d_cache` (`16 KiB` `WT-WNA`):** Connects `simt_core`'s DDR `LSU` port to `openbpu4_l2_cache` (`l1d_l2_rd_*`, `l1d_l2_wr_*`) and accepts `FENCE.GMEM` triggers from `openbpu4_cmd_router`.
4. **`openbpu4_async_subsystem_top` (core-local async subsystem grouping):** Instantiates and interconnects the `9` core-local asynchronous engines and fabrics:
   - [openbpu4_cmd_router](openbpu4_cmd_router.md) <-> `simt_core`, [openbpu4_tc_mma_engine](../tensor_core/openbpu4_tc_mma_engine.md), [openbpu4_tc_commit_tracker](../tensor_core/openbpu4_tc_commit_tracker.md), [openbpu4_tmem_window](../tmem/openbpu4_tmem_window.md), [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md), [openbpu4_dxa_engine](../dxa/openbpu4_dxa_engine.md), [openbpu4_barrier_unit](../barrier/openbpu4_barrier_unit.md), [openbpu4_smem_fabric](../smem/openbpu4_smem_fabric.md), and [openbpu4_l1d_cache](../cache/openbpu4_l1d_cache.md).
   - Connects [openbpu4_tc_dot_array](../tensor_core/openbpu4_tc_dot_array.md) (`#(DOT_P)`) to `openbpu4_tc_mma_engine`, tying `idx_fp4_beat_valid = 1'b0` in baseline single-CTA builds.
   - Maintains the sole authoritative `2,048`-bit `valid_q` bitmap inside [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md#valid-bitmap) (`valid_map_o`), updated synchronously on `mma_cmd.fire` (`mma_valid_set_en` from `openbpu4_cmd_router`) and `e_st_ack` (`win_st16_valid_set_en` from `openbpu4_tmem_window`), and distributes `cta_clear` across all CTA-scoped state.

<a id="u250-wrapper"></a>

### `openbpu4_u250_wrapper` integration, faults, counters, and drain gate

`openbpu4_u250_wrapper` packages `openbpu4_cluster_top #(.NUM_CORES(2), .DOT_P(2), .L2_BYTES(131072))` (`ENABLE_TEST_STALLS = 0`) as a clean XRT RTL kernel targeting `xilinx_u250_gen3x16_xdma_4_1_202210_1` at a requested **`50 MHz` (`20 ns`)** kernel clock, with `openbpu4_l2_cache` and the `512`-bit AXI4 master floorplanned in **SLR0** adjacent to `DDR[0]` (`112 RAMB36` primary SMEM/TMEM/I-RAM across `2` cores).

1. **AXI4-Lite control and reset-phase I-RAM preload:**
   - Host programs `code_buffer` (`64b`), `data_buffer` (`64b`), `ddr_bytes` (`64b`), `expected_ctas_per_core` (`32b`), and `timeout_cycles` (`64b`), then pulses `ap_start`.
   - Wrapper rejects any restart write while `!run_drained` (`!cores_idle || !l1d_drained || !l2_drained || !axi_wr_drained`).
   - Wrapper holds `core_run_en_i = 1'b0` (cores in reset) while an internal preload engine reads `32 KiB` (`512 × 64 B` AXI4 beats) from `code_buffer` over `DDR[0]` and writes `iram_preload_*` into both cores' `openbpu4_iram`, then releases `core_run_en_i = 1'b1` synchronously so both cores boot at `0x8000_0000`.
2. **Fault latching (`first_err`, `err_core_id`, `err_addr`):**
   - Latches the **first** non-zero error without subsequent overwrite: `ERR_FETCH_OOB` (`1`), `ERR_LSU_OOB` (`2`), `ERR_MMIO` (`3`), `ERR_ILLEGAL_INSTR` (`4`), `ERR_AXI_RD_ERR` (`5`), `ERR_AXI_WR_ERR` (`6`), `ERR_TIMEOUT` (`7`), recording the offending core index (or `0` for L2/timeout) and 64-bit byte address.
3. **Synthesizable E14 performance counter ports (latched before `cta_clear`):**
   - Each core exports CTA-scoped counters latched into `per_cta_snapshot` right before `cta_clear` pulses (plus cumulative totals across CTAs), exposed via AXI4-Lite alongside `openbpu4_l2_cache` counters:
     - Per-core `cta_release_cnt[c]`, engine idle bits, and L1D/L2/AXI drain flags
     - Cluster L2 `l2_hit_cnt`, `l2_miss_cnt`, `l2_dxa_hit_cnt`, `l2_l1d_hit_cnt`
     - DXA commands, `64 B` bursts, and `128 B` SMEM line writes
     - Accepted dot-pair beats (`K64` vs `K16`) and acknowledged `128`-bit TMEM D words
     - Barrier flips, `MMA_COMMIT`, `ARRIVE_EXPECT_TX` bytes, `PHASE_WAIT`, and `PHASE_TEST` polls
     - Concurrent `DXA+MMA` and `MMA+Window` overlap cycles, first-`MMA`-to-last-store elapsed cycles, and reset-release-to-DDR-drain cycle count.
4. **End-of-run drain gate (`cluster_done_o` / `ap_done`):**
   Asserts `1'b1` **only when all 5 gates hold simultaneously** (or if `first_err_o != 0` after halting/draining):
   - Every core `c = 0..NUM_CORES-1` satisfies `cta_release_cnt[c] == expected_ctas_per_core_i` (when `expected_ctas_per_core_i != 0`),
   - All core `simt_core`, `mma_engine`, `commit_tracker`, `dxa_engine`, `tmem_window`, `barrier_unit`, `smem_fabric`, and `tmem_fabric` modules report idle/drained,
   - All per-core `openbpu4_l1d_cache` instances assert `l1d_drained_o`,
   - Shared `openbpu4_l2_cache` asserts `l2_drained_o`, and
   - Every outstanding `AXI4` write (`DDR[0]` `BVALID`) has returned (`axi_wr_inflight_cnt == 0`).

### Reset, drain, and SVA rules

- `!rst_n` clears wrapper control FSM, preload counters, fault latches, E14 counters, and distributes reset synchronously across all `NUM_CORES` cores and `openbpu4_l2_cache`.
- Simulation assertions verify: `NUM_CORES inside {2, 4}` and `DOT_P inside {2, 4}`, `mhartid == HART_ID`, zero `AXI4` accesses when `!core_run_en_i` outside I-RAM preload, `first_err_o` latches monotonically once per run, and `cluster_done_o` implies `l2_drained_o && (&l1d_drained) && (axi_wr_inflight_cnt == 0)`.

## Submodules

| Submodule | Instances | Connections and parent control |
| --- | ---: | --- |
| `openbpu4_core_top` | `NUM_CORES` | Encapsulates `openbpu4_iram`, `openbpu4_simt_core`, [openbpu4_l1d_cache](../cache/openbpu4_l1d_cache.md), and `openbpu4_async_subsystem_top` (`HART_ID = 0..NUM_CORES-1`, `DOT_P`). |
| [openbpu4_l2_cache](../cache/openbpu4_l2_cache.md) | `1` | Shared non-blocking Cluster L2 (`L2_BYTES = 262144` SIM / `131072` U250, `16` MSHRs, `512`-bit AXI4 master to `DDR[0]`). |

<a id="module-index"></a>

### Module index

All `12` OpenBPU4 RTL specifications (with `openbpu4_async_subsystem_top` documented in [core boundary](#core-boundary)) and `9` reused Allegro primitive specifications are listed below:

| Subsystem | OpenBPU4 RTL specification |
| --- | --- |
| `top` | [openbpu4_cluster_top](openbpu4_cluster_top.md), [openbpu4_cmd_router](openbpu4_cmd_router.md) |
| `smem` | [openbpu4_smem_fabric](../smem/openbpu4_smem_fabric.md) |
| `cache` | [openbpu4_l1d_cache](../cache/openbpu4_l1d_cache.md), [openbpu4_l2_cache](../cache/openbpu4_l2_cache.md) |
| `dxa` | [openbpu4_dxa_engine](../dxa/openbpu4_dxa_engine.md) |
| `tmem` | [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md), [openbpu4_tmem_window](../tmem/openbpu4_tmem_window.md) |
| `tensor_core` | [openbpu4_tc_mma_engine](../tensor_core/openbpu4_tc_mma_engine.md), [openbpu4_tc_dot_array](../tensor_core/openbpu4_tc_dot_array.md), [openbpu4_tc_commit_tracker](../tensor_core/openbpu4_tc_commit_tracker.md) |
| `barrier` | [openbpu4_barrier_unit](../barrier/openbpu4_barrier_unit.md) |

#### Reused Allegro primitives

| Subsystem | Allegro RTL specification | OpenBPU4 use |
| --- | --- | --- |
| `base` | [blackwell_banked_sram](../../../allegro/rtl_specs/base/blackwell_banked_sram.md) | `32`-bank `SMEM` (`32 × 512 × 32b`) and `16`-bank `TMEM` (`16 × 256 × 128b`). |
| `base` | [blackwell_fifo](../../../allegro/rtl_specs/base/blackwell_fifo.md) | `8`-entry `DXA` snapshot FIFO (`88b`), depth-2 `C` (`1,024b`) & `D` (`1,036b`) FIFOs. |
| `base` | [blackwell_pipeline_reg](../../../allegro/rtl_specs/base/blackwell_pipeline_reg.md) | Elastic pipeline stages across `F16`/`FP4` dot datapaths and fabric skid stages. |
| `dot` | [blackwell_f16tf32_dot](../../../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md) | `DOT_P` per-core `5`-stage wide `K16` (`BF16`/`FP16`) pipelines. |
| `dot` | [blackwell_fp4_dot](../../../allegro/rtl_specs/dot/blackwell_fp4_dot.md) | `DOT_P` per-core `5`-stage `MXFP4 K64` pipelines (`2x` `UE8M0` scale replication). |
| `dot` | [blackwell_dot_align_fixed_rz](../../../allegro/rtl_specs/dot/blackwell_dot_align_fixed_rz.md) | Fixed-point RZ magnitude alignment leaf inside `f16tf32_dot` and `fp4_dot`. |
| `dot` | [blackwell_dot_emax_tree](../../../allegro/rtl_specs/dot/blackwell_dot_emax_tree.md) | Signed exponent maximum reduction tree inside `f16tf32_dot` and `fp4_dot`. |
| `dot` | [blackwell_dot_fp32_pack](../../../allegro/rtl_specs/dot/blackwell_dot_fp32_pack.md) | Combinational FP32 special-value resolution and RZ pack leaf. |
| `dot` | [blackwell_dot_signed_reduce_tree](../../../allegro/rtl_specs/dot/blackwell_dot_signed_reduce_tree.md) | Carry-save signed integer reduction tree inside `f16tf32_dot` and `fp4_dot`. |
