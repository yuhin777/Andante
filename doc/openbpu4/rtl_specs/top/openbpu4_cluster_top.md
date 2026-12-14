# openbpu4_cluster_top

## Description

Top-level cluster RTL specification parameterizing both OpenBPU4 cluster profiles—**`OpenBPU4SimConfig` (`NUM_CORES = 4, DOT_P = 4, L2_BYTES = 262144`)** and **`OpenBPU4FPGAConfig` (`NUM_CORES = 2, DOT_P = 2, L2_BYTES = 131072`)**—from one unified SystemVerilog module hierarchy with **zero `#ifdef` forks**. Instantiates `NUM_CORES` independent `8`-lane RV64 SIMT cores (`openbpu4_core_top #(HART_ID, DOT_P)`), a shared non-blocking `64 B/cycle` Cluster L2 cache (`openbpu4_l2_cache #(NUM_CORES, L2_BYTES)`), reset-phase I-RAM preload logic, pre-translation 64-bit fault capture, synthesizable E14 counter latches, and the `openbpu4_u250_wrapper` XRT AXI4-Lite/AXI4 integration boundary. See [OpenBPU4 microarchitecture](../../proposal.md) and [E14](../../../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up).

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Platform clock (`50 MHz` on U250) | Rising edge samples all synchronous cluster, core, L2, and AXI4 state. |
| `rst_n` | Input | `1` bit | Platform reset | Active-low synchronous reset; resets control state without clearing bulk SRAM payloads. |
| `launch_clear_i` | Input | `1` bit | Wrapper or SIM driver | Single pulse on an accepted, drained launch before preload. Forward to L2 and clear run state. |
| `core_run_en_i` | Input | `1` bit | Wrapper or SIM driver | Low through preload. High starting on the first execution edge. Local abort overrides execution. |
| `preload_drained_i` | Input | `1` bit | Wrapper or SIM driver | No held preload request, outstanding read or pending I-RAM write. |
| `preload_err_valid_i`, `preload_err_addr_i` | Input | `1`, `64` bits | Wrapper or SIM driver | Pulse on a failing preload `R` handshake with the failing device byte address. |
| `code_buffer_i`, `data_buffer_i` | Input | `64`, `64` bits | `openbpu4_u250_wrapper` | Static `64 B`-aligned device base addresses for I-RAM preload and DDR `axi_addr` offset. |
| `ddr_bytes_i` | Input | `64` bits | `openbpu4_u250_wrapper` | DDR size in bytes, a multiple of `64` from `16 MiB` through `4 GiB`. |
| `expected_ctas_per_core_i` | Input | `32` bits | `openbpu4_u250_wrapper` | Target CTA release count per core (`cta_release_cnt[c] == expected_ctas_per_core_i`). |
| `timeout_cycles_i` | Input | `64` bits | `openbpu4_u250_wrapper` | Maximum active cycles (`0` disables timeout) before latching `ERR_TIMEOUT`. |
| `iram_preload_we_i`, `iram_preload_addr_i`, `iram_preload_wdata_i` | Input | `1` bit, `12` bits, `64` bits | `openbpu4_u250_wrapper` | Writes `4,096 × 64b` (`32 KiB`) identically into all cores' `openbpu4_iram` while `!core_run_en_i`. |
| `m_axi_ar*`, `m_axi_r*` | Output / Input | `512`-bit AXI4 (`ARID[3:0]`, `ARADDR[63:0]`) | `DDR[0]` via `openbpu4_u250_wrapper` | Read master (`16` IDs, `ARLEN=0`, `AWSIZE/ARSIZE=6`, `64 B/cycle`) driven by `openbpu4_l2_cache`. |
| `m_axi_aw*`, `m_axi_w*`, `m_axi_b*` | Output / Input | `512`-bit AXI4 (`AWID[3:0]`, `AWADDR[63:0]`) | `DDR[0]` via `openbpu4_u250_wrapper` | Write master (`16` IDs, `AWLEN=0`, `WLAST=1`, `WSTRB[63:0]`) driven by `openbpu4_l2_cache`. |
| `cluster_done_o` | Output | `1` bit | `openbpu4_u250_wrapper` | Latched after [normal or failed drain](#u250-wrapper). Read `first_err_o` to distinguish the outcome. |
| `scan_rows_i` | Input | 11 bits | Launch controller | Latched on launch clear. Zero disables submissions. Active only in the folded image. |
| `first_err_o`, `err_core_id_o`, `err_addr_o` | Output | `4`, `clog2(NUM_CORES)`, `64` bits | `openbpu4_u250_wrapper` | Latched once per run under [fault priority and address rules](#u250-wrapper). |
| `perf_counters_o` | Output | `core_perf_t` per core | `openbpu4_u250_wrapper` | Cumulative E14 counters for the current launch. |
| `per_cta_snapshot_o` | Output | `core_perf_t` per core | `openbpu4_u250_wrapper` | E14 counters for the last CTA released on each core. |

```mermaid
flowchart TB
    WRAP["openbpu4_u250_wrapper (AXI4-Lite CSR and I-RAM preload)"] -->|"launch_clear_i, core_run_en_i, preload, configuration"| TOP["openbpu4_cluster_top #(NUM_CORES, DOT_P, L2_BYTES)"]
    TOP --> C0["openbpu4_core_top #(HART_ID=0, DOT_P)"]
    TOP --> C1["openbpu4_core_top #(HART_ID=1, DOT_P)"]
    TOP -.->|"NUM_CORES=4 only"| CN["openbpu4_core_top #(HART_ID=2..3, DOT_P)"]
    C0 & C1 & CN <-->|"l1d_l2_rd / wr, tma_l2_rd, optional idx_rd"| L2["openbpu4_l2_cache #(NUM_CORES, L2_BYTES)"]
    L2 <-->|"512-bit AXI4 (16 R/W IDs)"| DDR["DDR[0] (SLR0)"]
```

## Functionality

<a id="common-protocol"></a>

### Common protocol, `openbpu4_pkg`, and CTA lifecycle

The OpenBPU4 modules follow one uniform clocking, handshake, and packing contract:

1. **Clock, reset, and `fire` semantics:**
   - Single synchronous clock `clk` sampled on the rising edge (`50 MHz` / `20 ns` target on U250 `OpenBPU4FPGAConfig`).
   - `rst_n` is an active-low **synchronous** reset clearing control valid bits, queues, credits, scoreboards, barrier slots, and `valid_q` bitmaps without requiring array-wide resets on bulk data SRAMs.
   - Logical channel `x : T` expands to `x_valid`, `x_ready` and `x_payload : T`. Both peers sample `fire = valid && ready` immediately before the rising edge. A stalled sender holds `valid` and its payload through transfer. Local reset cancels internal channels. [Abort](#u250-wrapper) preserves external AXI4 obligations.
   - A sender offers a transaction independently of downstream acceptance. For command dispatch the router chooses among buffered requests using capacity signals independent of the new dispatch's `valid`. These signals may include a scheduled FIFO pop based on the existing head. No combinational path may feed dispatch back into its own eligibility.
   - Packed structs pack fields high-to-low (`MSB..LSB`); array indices place low index in low bits (`bits[w*i +: w]`); multi-byte data places ascending byte addresses in ascending bit slices.

2. **Canonical `openbpu4_pkg` shared channel types:**

| Type | Packed fields (high to low) | Bit counts | Total bits | Owner / peer |
| --- | --- | --- | ---: | --- |
| `custom2_req_t` | `funct7_lo`, `funct3`, `rd`, `simt_mask`, `rs1_uniform`, `rs2_uniform`, `rs1`, `rs2` | `2, 3, 5, 8, 1, 1, 64, 64` | `148` | `simt_core` -> `cmd_router` |
| `custom2_sync_rsp_t` | `wid`, `rd`, `is_async_win`, `park_warp`, `status` | `3, 5, 1, 1, 32` | `42` | `cmd_router` -> `simt_core` |
| `async_ireg_wr_t` | `wid`, `rd`, `lane_mask`, `data` (`8 × 64b`) | `3, 5, 8, 512` | `528` | `tmem_window` -> `SIMD_WBU` |
| `win_freg_wr_t` | `wid`, `freg_idx`, `lane_mask`, `set_dirty_fs`, `data32` (`8 × 32b`) | `3, 4, 8, 1, 256` | `272` | `tmem_window` -> `SIMD_WBU` |
| `win_freg_rd_req_t` | `wid`, `freg_idx` (replies 1-cyc `win_freg_rd_rsp_data`: `256b`) | `3, 4` | `7` | `tmem_window` <-> FP RF |
| `mma_cmd_t` | `wid`, `fmt`, `n_code`, `a_tmem`, `accum`, `a_rg`, `a_addr`, `b_offset`, `d_rg`, `d_col`, `sa_rg`, `sa_col`, `sb_rg`, `sb_col` | `3, 2, 2, 1, 1, 2, 16, 16, 2, 9, 2, 9, 2, 9` | `76` | `cmd_router` -> `tc_mma_engine` |
| `commit_req_t` | `wid`, `bar_slot` | `3, 4` | `7` | `cmd_router` -> `tc_commit_tracker` |
| `win_cmd_t` | `wid`, `rd`, `op` (`0=LD16, 1=ST16, 2=READ`), `rg`, `col` | `3, 5, 2, 2, 9` | `21` | `cmd_router` -> `tmem_window` |
| `win_active_t` | `busy`, `is_st16`, `rg`, `col_lo`, `col_hi` | `1, 1, 2, 9, 9` | `22` | `tmem_window` -> `cmd_router` |
| `tma_desc_t` | `elem_log2`, `tile_lines`, `total_bursts`, `global_base` | `2, 10, 32, 64` | `108` | `cmd_router` / `tma_engine` |
| `tma_desc_wr_t` | `slot`, `desc` | `3, 108` | `111` | `cmd_router` -> `tma_engine` |
| `tma_issue_req_t` | `global_addr`, `smem_row`, `tile_lines`, `bar_en`, `bar_slot` | `64, 9, 10, 1, 4` | `88` | `cmd_router` -> `tma_engine` |
| `tma_complete_tx_t` | `bar_slot`, `bytes` | `4, 17` | `21` | `tma_engine` -> `barrier_unit` |
| `bar_router_req_t` | `op`, `wid`, `slot`, `arg` | `3, 3, 4, 24` | `34` | `cmd_router` -> `barrier_unit` |
| `bar_router_rsp_t` | `legal`, `park_warp`, `status` | `1, 1, 32` | `34` | `barrier_unit` -> `cmd_router` |
| `tma_l2_rd_req_t` | `line_addr`, `burst_tag` | `58, 3` | `61` | `tma_engine` -> `l2_cache` |
| `tma_l2_rd_rsp_t` | `burst_tag`, `data`, `err` | `3, 512, 1` | `516` | `l2_cache` -> `tma_engine` |
| `l1d_l2_rd_req_t` | `line_addr` | `58` | `58` | `l1d_cache` -> `l2_cache` |
| `l1d_l2_rd_rsp_t` | `data`, `err` | `512, 1` | `513` | `l2_cache` -> `l1d_cache` |
| `l1d_l2_wr_req_t` | `line_addr`, `wdata`, `wstrb` | `58, 512, 64` | `634` | `l1d_cache` -> `l2_cache` |

3. **CTA lifecycle (`START_WARP` / `END_WARP` -> `cta_clear`):**
   - `START_WARP` launches `W = (rs1 <= 1) ? 1 : rs1` warps (`1..8`) when no CTA is active (`!cta_active_q`), initializing `SIMTMASK = 8'hFF` and assigning `THREAD_BASEID = 8 * wid` (`0..56`). A uniform `rs1 > 8` or nested `START_WARP` advances PC without allocating a CTA.
   - Before allocating a CTA, drain any pre-CTA FP instructions. A nested start never waits for peer FP traffic. A warp waits for its own live FP tags, including outstanding flag updates, before exit. The completion PC cannot declare idle with a pending FP result.
   - Intermediate warps retiring via `END_WARP` deactivate independently. When the final active warp retires, `simt_core` asserts `cta_close_req` and keeps `cta_active_o` high through drain. Once all core async engines, fabrics and pending window/barrier waiters have drained, the command router registers `cta_clear` and `cta_close_ack` high for one cycle. On the next edge, the core samples both pulses, latches the CTA snapshot and clears TMEM `valid_q[3:0][511:0]`, TMA `tma_desc_valid_q[7:0]`, commit tracker masks (`occupied_q`, `uncommitted_mask_q`), all 16 barrier slots and 8 waiter entries.

<a id="memory-map"></a>

### 64-bit physical memory map and pre-translation range checks

Every core operates on a unified 64-bit physical address space across instruction fetch, `LSU`, `TMA`, and Cluster `L2`:

| Physical byte range (exclusive end) | Size | Target resource and address translation |
| --- | ---: | --- |
| `[0x0000_0000_0800_0000, 0x0000_0000_0801_0000)` | `64 KiB` | Per-core uncached 32-bank SMEM (`off[15:0] = paddr[15:0]`), arbitrated `TC > TMA > LSU`. |
| `[0x0000_0000_8000_0000, 0x0000_0000_8000_8000)` | `32 KiB` | Per-core preloaded `openbpu4_iram` (`0x8000_0000` reset vector; zero AXI4 instruction refills). |
| `[0x0000_0001_0000_0000, 0x0000_0001_0000_0000 + ddr_bytes_i)` | Up to `4 GiB` | Shared global DDR via private `16 KiB` L1D, pipelined `TMA`, and Cluster `L2`: `axi_addr = data_buffer_i + (paddr - 64'h0000_0001_0000_0000)`. |

- **Pre-translation 64-bit byte-span checks (65-bit overflow-free arithmetic):**
  - **Instruction fetch:** Every instruction fetch `[pc, pc + 4)` must satisfy `(pc >= 64'h8000_0000) && ({1'b0, pc} + 65'd4 <= 65'h0_0000_8000_8000)`. Any out-of-range fetch faults (`ERR_FETCH_OOB`) without wrap or AXI access.
  - **`LSU` loads/stores:** For every active lane (`SIMTMASK[i] == 1`), compute `end_paddr = {1'b0, lane_paddr} + (65'd1 << size)` before aperture routing. Every active lane must lie completely inside SMEM (`[0x0800_0000, 0x0801_0000)`) or DDR (`[0x1_0000_0000, 0x1_0000_0000 + ddr_bytes_i)`), and all active lanes within one instruction must target the same aperture. Cross-aperture lanes, unexpected MMIO addresses, or out-of-range spans fault in ascending lane order (`0..7`) with `ERR_LSU_OOB` / `ERR_MMIO` without issuing to SMEM or L1D.
  - **`TMA` descriptors/issues:** `openbpu4_cmd_router` checks `[global_base, global_base + (total_bursts << 6))` against `[0x1_0000_0000, 0x1_0000_0000 + ddr_bytes_i)` in `65`-bit arithmetic on `TMA_DESC` and overflow-free `(elem_coord << elem_log2)` + burst bounds on `TMA_ISSUE_1D`, rejecting illegal transfers with `UINT32_MAX`.

<a id="core-boundary"></a>

### `openbpu4_core_top #(HART_ID, DOT_P)` and `openbpu4_async_subsystem_top`

Each of the `NUM_CORES` parameterized core instances `openbpu4_core_top #(parameter int HART_ID = 0, parameter int DOT_P = 4)` contains four core-local subsystems (`56 RAMB36` primary SRAM equivalents per core under the [all-BRAM assumption](../../proposal.md#1-two-core-and-four-core-clusters)):

1. **`openbpu4_iram` (`32 KiB`, `4,096 × 64b`, `8 RAMB36` or `1 URAM`):** Synchronous instruction memory preloaded from `code_buffer` during `!core_run_en_i`, read-only during execution at `[0x8000_0000, 0x8000_8000)`.
2. **`openbpu4_simt_core` (RV64IMAFD_Zicsr, `SIMT_Width = 8`, `Warp_Max = 8`):**
   - The [SIMT FPU](../simt/openbpu4_simt_fpu.md) shares eight tagged slots across warps. Fetch and execute permit one independent instruction every two clocks. Sample all operands, mask and rounding on issue. Check X and F destinations through accepted writeback, which updates the originating warp's flags and FS. Rotate admission among capacity waiters and arbitrate one write per file. The optional IDX reducer and native tensor dot units consume no SIMT FP slots.
   - `DOT_P=2` sets `SHARE_PES=1` for both feature settings. Four FMA PEs serve two batches without losing an independent issue opportunity. DIV/SQRT uses one PE and holds the sole operand slot through eight enabled batches. `DOT_P=4` retains eight PEs per class.
   - `MUL`, `MULH`, `MULHSU`, `MULHU` and `MULW` capture four signed 33-bit by 33-bit partial products per lane on execute edge `e`. Extend low halves with zero and high halves according to the operation. Combine the cross terms and two-bit carry in the following fetch beat. Sign-extend the low 32 bits for `MULW`. A nonempty mask and nonzero destination reserve the X port on `e+1`, behind a non-retryable AMO pulse and ahead of retryable responses. Hold the product and delay fetch on a loss. The fetch on the winning edge makes the result visible to execute one edge later. A prior X writer can still retire at `e`. Only one multiply result can be pending, with no extra RF port or per-warp scoreboard. Reset drops its valid bit.
   - Exposes `mhartid` (`0xf14`) = `HART_ID` (`0..3` SIM / `0..1` FPGA), `THREAD_BASEID` (`0x00e`) = `8 * wid`, `LANE_ID`, and `SIMTMASK` (`0x00a`, reset/entry `8'hFF`; `8'h00` executes ALU/FPU/LSU/`SHFL.*` as zero-mutation no-ops while `funct7 = 0, 1` rejects `SIMTMASK != 0xFF`).
   - Executes `SHFL.{UP, DOWN, BFLY, IDX}` (`funct7 = 2`) in `1` cycle across the `8`-lane crossbar in `ALU_SIMT`.
   - Implements `1`-cycle `64 B` coalescing in `LSU` (up to `8 × 8 B` contiguous line beat), preserving strict ascending lane order (`0..7`) on bank conflicts, uncached serialization, and faults. Routes SMEM `[0x0800_0000, 0x0801_0000)` to `openbpu4_smem_fabric` and DDR `[0x1_0000_0000, ...)` to `openbpu4_l1d_cache`.
   - Each core samples the stable launch aperture in separate registers for SIMT and async commands. Preload and the first synchronous fetch precede all consumers. Compare all lane addresses in parallel with the shared last legal DDR start, `DdrBase + ddr_bytes_i − (1 << size)`, retaining the carry above bit 63. Natural alignment guarantees an in-range SMEM start fits. Compare each active aperture with earlier active lanes. A one-hot lowest-fault selection determines the error class and address before any memory request.
   - The LSU tracks one returning load instruction per memory port, retaining its warp, destination, size, extension rule and remaining lane mask. A new load may take over on the last response transfer. SMEM returns one group per read grant and L1D one per serviced line. On each 520-bit response transfer, accept only previously pending lanes, extend the right-aligned data for those lanes as required by the instruction and clear their mask bits. Retire once after all requested lanes have transferred. Stores have no data response.
   - Before issuing a window, wait for any older synchronous response of that warp and settle prior writes to its nonzero `rd` and any older conflicting FP accesses to `f0..f15`. From presentation through `custom2_rsp[w].fire`, hold younger instructions of that warp. Successful window admission sets the register masks before this hold can end. An asynchronous decision never writes `rd` itself. A rejected command uses normal synchronous writeback.
   - Connects scoreboard & async writeback ports to `SIMD_ISU` / `SIMD_WBU` / `FRegFile`: `win_freg_busy[7:0][15:0]`, `win_ireg_busy[7:0][31:1]`, `warp_waiting[7:0]`, `warp_woke[7:0]`, `async_ireg_wr` (`528b`), `win_freg_wr` (`272b`, NaN-boxed to `64'hffff_ffff_0000_0000 | word32` and setting `csr.fpu.dirty_fs` inside `SIMD_WBU`), `win_freg_rd_req` (`7b`) / `win_freg_rd_rsp_data` (`256b`, `1`-cycle synchronous RF read), and `custom2_req[8]` / `custom2_rsp[8]`.
   - Reserve a pending entry per warp on acceptance of a wait or fence. Capture the response even while parked and remember a wake even before the response. Retire exactly once when both required events have occurred. Resume on the next issue edge subject to writeback, following [router retirement](openbpu4_cmd_router.md#drain-control).
   - For each pending window `rd != x0`, gate both younger reads and younger writes of that GPR in the same warp through `async_ireg_wr.fire`. Release on the following edge. WBU accepts all eight lane words with their original warp, destination and mask, including after a stall.
   - Legacy `MAT4X4` (`opcode = 0x2b`) traps as illegal instruction (`mcause = 2` -> `ERR_ILLEGAL_INSTR`).
3. **`openbpu4_l1d_cache` (`16 KiB` `WT-WNA`):** Connects `simt_core`'s DDR `LSU` port to `openbpu4_l2_cache` (`l1d_l2_rd_*`, `l1d_l2_wr_*`) and accepts `FENCE.GMEM` triggers from `openbpu4_cmd_router`.
4. **`openbpu4_async_subsystem_top` (core-local async subsystem grouping):** Instantiates and interconnects the core-local asynchronous engines and fabrics:
   - [openbpu4_cmd_router](openbpu4_cmd_router.md) <-> `simt_core`, [openbpu4_tc_mma_engine](../tensor_core/openbpu4_tc_mma_engine.md), [openbpu4_tc_commit_tracker](../tensor_core/openbpu4_tc_commit_tracker.md), [openbpu4_tmem_window](../tmem/openbpu4_tmem_window.md), [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md), [openbpu4_tma_engine](../tma/openbpu4_tma_engine.md), [openbpu4_barrier_unit](../barrier/openbpu4_barrier_unit.md), [openbpu4_smem_fabric](../smem/openbpu4_smem_fabric.md), and [openbpu4_l1d_cache](../cache/openbpu4_l1d_cache.md).
   - Connects [openbpu4_tc_dot_array](../tensor_core/openbpu4_tc_dot_array.md) (`#(DOT_P)`) to `openbpu4_tc_mma_engine`, tying `idx_fp4_beat_valid = 1'b0` when disabled. The [revision 1 subsystem](../../../andante-openbpu4/rtl_specs/openbpu4_idx_top.md#enable-idx-delta) adds per-core read tags, a full-row SMEM client, K64 source tags and one phase lock. Native retirement uses `native_empty_o`. CTA close needs combined emptiness and complete IDX drain.
   - Maintains the sole authoritative `2,048`-bit `valid_q` bitmap inside [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md#valid-bitmap) (`valid_map_o`), updated synchronously on `mma_cmd.fire` (`mma_valid_set_en` from `openbpu4_cmd_router`) and `e_st_ack` (`win_st16_valid_set_en` from `openbpu4_tmem_window`), and distributes `cta_clear` across all CTA-scoped state.
   - For each of the 16 barrier slots, route the TMA engine's unsigned 13-bit `tma_pending_lines_o` and the barrier's signed 25-bit `bar_tx_bytes_o` to the router. Connect TMA's nonzero reservation bits to the barrier. The tracker supplies 4-bit `commit_slot_count` per slot to the barrier, which exports `bar_can_arrive_o` to the router. These admission checks use pre-edge state.

<a id="u250-wrapper"></a>

### `openbpu4_u250_wrapper` integration, faults, counters, and drain gate

`openbpu4_u250_wrapper` packages `openbpu4_cluster_top #(.NUM_CORES(2), .DOT_P(2), .L2_BYTES(131072))` (`ENABLE_TEST_STALLS = 0`) as a clean XRT RTL kernel targeting `xilinx_u250_gen3x16_xdma_4_1_202210_1` at a requested **`50 MHz` (`20 ns`)** kernel clock, with `openbpu4_l2_cache` and the `512`-bit AXI4 master floorplanned in **SLR0** adjacent to `DDR[0]` (`112 RAMB36` equivalents for primary SMEM/TMEM/I-RAM, or `96 RAMB36` equivalents and `2 URAM` if I-RAM uses UltraRAM).

1. **Launch and preload.**
   - Accept `ap_start` only while idle and drained, with no pending preload or AXI4 traffic. Reject a busy restart or invalid configuration without disturbing the current run or pulsing `launch_clear_i`. Require `64 B` alignment of both buffers and the DDR size, and verify that both device ranges (`32 KiB` of code and `ddr_bytes` of data) fit the 64-bit address space without wrap. Hold the accepted configuration stable through drain.
   - Pulse `launch_clear_i` once on acceptance. Clear `cluster_done_o`, fault latches, CTA counts, snapshots and cumulative counters. Forward the pulse to [L2](../cache/openbpu4_l2_cache.md#run-control) to invalidate all lines before any preload or core request, including when the host rewrites the same buffer. A normal `cta_clear` leaves L2 and run totals intact. SIM uses the same launch sequence.
   - Hold cores in synchronous reset during preload. The wrapper owns the external read channels until it has copied all `512 × 64 B` from `code_buffer` into every I-RAM and `preload_drained_i` is high. For a simple preload implementation, allow one outstanding read, write eight `64`-bit words per successful beat and issue the next read only after those writes. On a bad response stop preload, report the error, discard the beat and keep cores reset. On success switch the master to L2 and assert `core_run_en_i` so cores boot together at `0x8000_0000`.
   - For `ENABLE_FOLD=1` check the per-hart next ordinals separately from the CTA target. A drained all-core exit with an unsubmitted tile fails with code 9 even if the target would also fail. A live numeric fault has code 8. Read the [fault coordinates](../../../andante-openbpu4/supported_instructions.md#faults-and-restart) before relaunch. Success requires all local writers, native clients and external responses to have drained. Failed launches reset the PCs, so only memory drain flags are required alongside done, idle and a nonzero error.
2. **First fault and abort.**
   - Cluster top latches the first fault once. For simultaneous events choose preload error first, then a core fault (lowest core ID, then SIMT before IDX), then L2 read before write, then timeout. Core codes are `ERR_FETCH_OOB = 1`, `ERR_LSU_OOB = 2`, `ERR_MMIO = 3` and `ERR_ILLEGAL_INSTR = 4`. Record the core ID and offending PC or lane address. A live IDX numeric fault uses `ERR_IDX_DATA = 8`, the descriptor address `0x0800_ff80` and the [fault record](../../../andante-openbpu4/rtl_specs/openbpu4_idx_top.md#fault-priority). For preload and L2 use core ID zero, `ERR_AXI_RD_ERR = 5` or `ERR_AXI_WR_ERR = 6` and the preload device address or L2 physical line address. An invalid TMA command returns status locally without raising a cluster fault.
   - Count execution edges from the first `core_run_en_i` edge as one. If `timeout_cycles_i = N > 0` and normal completion is still false on edge `N`, latch `ERR_TIMEOUT = 7` with ID and address zero. Normal completion on the deadline wins over timeout. Any other fault on that edge wins over normal completion.
   - At detection edge `e` reduce raw fault presence independently of the priority encoder. Assert `abort_run` and L2 `abort_i` on `e` and through failed drain. Block new core-to-L2 transfers, SIMT RF writes, SMEM writes, counter increments and CTA publication on `e`. Keep same-edge cancellation local to SMEM and, when enabled, the IDX leaves, command router and barrier lock. Raw numeric fault data and native K64 priority remain observable to fault selection.
   - Drive distributed `core_rst_n` from platform reset, launch control and the registered first error. On `e+1` reset the SIMT tag pool, pending FP requests and returns, multiply reservation, parked waits, writebacks, engines, fabrics and L1D. Any internal native update on `e` is discarded before the next launch. Retain first-error metadata and the counter prefix outside local reset. No synthetic `END_WARP`, CTA release or barrier arrival is needed.
   - Keep the L2 master and response paths live. Finish every accepted L2 transaction, including stalled requests and partially transferred `AW`/`W` pairs, through `R` or `B`. L2 discards core replies during abort. Its error detection is independent of `abort_i`. The host must treat output from a failed run as invalid because accepted writes can still reach DDR.
3. **Synthesizable E14 performance counter ports**
   - Each core counts events throughout a launch in `perf_counters_o`. The per-CTA bank counts from the first edge after a successful `START_WARP` allocation through the edge that samples `cta_clear`, including the drain and release events. On that edge, publish the completed bank in `per_cta_snapshot_o` before clearing the accumulator. Hold the snapshot until the next release or launch clear. A `FENCE.GMEM` accepted between CTAs increments only the run total. The cumulative MMA-to-store interval sums the intervals measured within CTAs.
   - Check [capability and scan rows](../../../andante-openbpu4/supported_instructions.md#capability-and-instruction) before selecting a binary. `0x064[31:30]` gives native 00, folded 01 or revision 1 10. The shared L2 counters are accessible in both enabled builds. The revision 1 per-core IDX bank is exclusive to 10. The E12 folded phase probes are passive simulation ports.
     - Per-core `cta_release_cnt[c]`, engine idle bits, and L1D/L2/AXI drain flags
     - Cluster L2 `l2_hit_cnt`, `l2_miss_cnt`, `l2_tma_hit_cnt`, `l2_l1d_hit_cnt`
     - TMA commands, `64 B` bursts, and `128 B` SMEM line writes
     - Accepted dot-pair beats (`K64` vs `K16`) and acknowledged `128`-bit TMEM D words
     - Barrier flips, `MMA_COMMIT`, `ARRIVE_EXPECT_TX` bytes, `PHASE_WAIT`, `PHASE_TEST` polls and SMEM and GMEM fences
     - Concurrent `TMA+MMA` and `MMA+Window` overlap cycles, first-`MMA`-to-last-store elapsed cycles, and reset-release-to-DDR-drain cycle count.
4. **Completion and restart.**
   - Both paths require `preload_drained_i`, every `l1d_drained_o`, `l2_drained_o` and no outstanding AXI4 work, including held requests and pending responses. The wrapper reports `ap_done` on the rising transition of `cluster_done_o`. Hold the result and run status until the next accepted launch.
   - **Success** requires execution to have started, no fault, all cores at the completion loop (`0x8000_4000`) with no active CTA, idle engines and fabrics, and `cta_release_cnt[c] == expected_ctas_per_core_i` on every core when the target is nonzero.
   - **Failure** requires a latched fault, one completed edge of local reset and a subsequent drain sample. With an empty fabric the earliest failed completion is `e+2`, one clock later than with a combinational reset. It bypasses the completion loop, expected CTA count and normal waiter retirement. Eventual AXI4 acceptance and responses are required for failed drain. An unresponsive slave keeps completion and restart blocked.

### Reset, drain, and SVA rules

- `!rst_n` clears wrapper control FSM, preload counters, fault latches, E14 counters, and distributes reset synchronously across all `NUM_CORES` cores and `openbpu4_l2_cache`.
- Assert that `launch_clear_i` requires a drained, inactive run and excludes `abort_i`. Check for no core requests during preload or abort, no normal CTA release on abort, stable first-fault metadata and no completion with pending AXI4 traffic. Check both `NUM_CORES` and `DOT_P` in `{2, 4}` and `mhartid == HART_ID`.

## Submodules

| Submodule | Instances | Connections and parent control |
| --- | ---: | --- |
| `openbpu4_core_top` | `NUM_CORES` | Encapsulates `openbpu4_iram`, `openbpu4_simt_core`, [openbpu4_l1d_cache](../cache/openbpu4_l1d_cache.md), and `openbpu4_async_subsystem_top` (`HART_ID = 0..NUM_CORES-1`, `DOT_P`). |
| [openbpu4_l2_cache](../cache/openbpu4_l2_cache.md) | `1` | Shared non-blocking Cluster L2 (`L2_BYTES = 262144` SIM / `131072` U250, `16` MSHRs, `512`-bit AXI4 master to `DDR[0]`). |

<a id="module-index"></a>

### Module index

All `13` OpenBPU4 RTL specifications (with `openbpu4_async_subsystem_top` documented in [core boundary](#core-boundary)) and `9` reused Allegro primitive specifications are listed below:

| Subsystem | OpenBPU4 RTL specification |
| --- | --- |
| `top` | [openbpu4_cluster_top](openbpu4_cluster_top.md), [openbpu4_cmd_router](openbpu4_cmd_router.md) |
| `simt` | [openbpu4_simt_fpu, issue scoreboard and writeback](../simt/openbpu4_simt_fpu.md) |
| `smem` | [openbpu4_smem_fabric](../smem/openbpu4_smem_fabric.md) |
| `cache` | [openbpu4_l1d_cache](../cache/openbpu4_l1d_cache.md), [openbpu4_l2_cache](../cache/openbpu4_l2_cache.md) |
| `tma` | [openbpu4_tma_engine](../tma/openbpu4_tma_engine.md) |
| `tmem` | [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md), [openbpu4_tmem_window](../tmem/openbpu4_tmem_window.md) |
| `tensor_core` | [openbpu4_tc_mma_engine](../tensor_core/openbpu4_tc_mma_engine.md), [openbpu4_tc_dot_array](../tensor_core/openbpu4_tc_dot_array.md), [openbpu4_tc_commit_tracker](../tensor_core/openbpu4_tc_commit_tracker.md) |
| `barrier` | [openbpu4_barrier_unit](../barrier/openbpu4_barrier_unit.md) |

#### Reused Allegro primitives

| Subsystem | Allegro RTL specification | OpenBPU4 use |
| --- | --- | --- |
| `base` | [blackwell_banked_sram](../../../allegro/rtl_specs/base/blackwell_banked_sram.md) | `32`-bank `SMEM` (`32 × 512 × 32b`) and `16`-bank `TMEM` (`16 × 256 × 128b`). |
| `base` | [blackwell_fifo](../../../allegro/rtl_specs/base/blackwell_fifo.md) | `8`-entry TMA snapshot FIFO (`88b`) and depth-2 D writeback FIFO (`1,036b`). C uses directly writable bank slots. |
| `base` | [blackwell_pipeline_reg](../../../allegro/rtl_specs/base/blackwell_pipeline_reg.md) | Elastic pipeline stages across `F16`/`FP4` dot datapaths and fabric skid stages. |
| `dot` | [blackwell_f16tf32_dot](../../../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md) | `DOT_P` per-core `5`-stage wide `K16` (`BF16`/`FP16`) pipelines. |
| `dot` | [blackwell_fp4_dot](../../../allegro/rtl_specs/dot/blackwell_fp4_dot.md) | `DOT_P` per-core `5`-stage `MXFP4 K64` pipelines (`2x` `UE8M0` scale replication). |
| `dot` | [blackwell_dot_align_fixed_rz](../../../allegro/rtl_specs/dot/blackwell_dot_align_fixed_rz.md) | Fixed-point RZ magnitude alignment leaf inside `f16tf32_dot` and `fp4_dot`. |
| `dot` | [blackwell_dot_emax_tree](../../../allegro/rtl_specs/dot/blackwell_dot_emax_tree.md) | Signed exponent maximum reduction tree inside `f16tf32_dot` and `fp4_dot`. |
| `dot` | [blackwell_dot_fp32_pack](../../../allegro/rtl_specs/dot/blackwell_dot_fp32_pack.md) | Combinational FP32 special-value resolution and RZ pack leaf. |
| `dot` | [blackwell_dot_signed_reduce_tree](../../../allegro/rtl_specs/dot/blackwell_dot_signed_reduce_tree.md) | Carry-save signed integer reduction tree inside `f16tf32_dot` and `fp4_dot`. |
