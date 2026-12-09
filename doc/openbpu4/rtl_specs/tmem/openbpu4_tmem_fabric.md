# openbpu4_tmem_fabric

## Description

Owns the core-private `64 KiB` Tensor Memory (`TMEM`) array (`32 rows × 512 cols × 32 bits`, organized as `4` row groups of `8 × 512` cells) implemented as a single `16`-bank × `256`-word × `128`-bit `1R1W` [banked SRAM](../../../allegro/rtl_specs/base/blackwell_banked_sram.md) partitioned into two bank groups of eight banks. Arbitrates four per-bank read clients in strict priority (`tc_c_rd > tc_scale_rd > tc_a_rd > win_rd`) and two per-bank write clients in strict priority (`tc_d_wr > win_wr`), enforces per-bank same-word read deferral without a combinational path from reads to write grants, aligns pipeline timing to `L_rd = 3` and `L_ACK = 3`, and owns the authoritative `2,048`-bit `valid_q[3:0][511:0]` column validity bitmap.

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | 1 bit | Core clock / reset | Rising edge samples synchronous control, pipeline registers, SRAM enables, and `valid_q`. |
| `rst_n` | Input | 1 bit | Core clock / reset | Active-low synchronous reset; clears arbitration, pipelines, and `valid_q` without resetting SRAM payload. |
| `cta_clear` | Input | 1 bit | [Command router](../top/openbpu4_cmd_router.md#drain-control) | Active-high synchronous CTA teardown pulse; clears `valid_q` to zero once all engines are drained. |
| `tc_d_wr_req[16]` | Input | [tmem_wr_req_t](#tmem-transactions) (`140 + TC_D_WR_TAG_W` bits) | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | Transfer on `tc_d_wr_req[b].fire`. Highest write priority per bank (`8`-bank `8 × 4` block writes). |
| `tc_d_wr_ack[16]` | Output | [tmem_wr_ack_t](#tmem-transactions) (`TC_D_WR_TAG_W` bits) | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) | Transfer on `tc_d_wr_ack[b].fire` at `L_ACK = 3` cycles after `wr_grant`. |
| `win_wr_req[16]` | Input | [tmem_wr_req_t](#tmem-transactions) (`140 + WIN_WR_TAG_W` bits) | [TMEM window](openbpu4_tmem_window.md) | Transfer on `win_wr_req[b].fire`. Writes `8`-bank `ST16` blocks with 32-bit per-cell masks. |
| `win_wr_ack[16]` | Output | [tmem_wr_ack_t](#tmem-transactions) (`WIN_WR_TAG_W` bits) | [TMEM window](openbpu4_tmem_window.md) | Transfer on `win_wr_ack[b].fire` at `L_ACK = 3` cycles after `wr_grant`. |
| `tc_c_rd_req[16]` | Input | [tmem_rd_req_t](#tmem-transactions) (`8 + TC_C_RD_TAG_W` bits) | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | Transfer on `tc_c_rd_req[b].fire`. Highest read priority per bank (old-C slice reads). |
| `tc_c_rd_rsp[16]` | Output | [tmem_rd_rsp_t](#tmem-transactions) (`128 + TC_C_RD_TAG_W` bits) | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | Transfer on `tc_c_rd_rsp[b].fire` at `g + 2` (data usable at `g + 3`). |
| `tc_scale_rd_req[16]` | Input | [tmem_rd_req_t](#tmem-transactions) (`8 + TC_SCALE_RD_TAG_W` bits) | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | Transfer on `tc_scale_rd_req[b].fire`. Second read priority per bank (`MXFP4` `sa`/`sb` reads). |
| `tc_scale_rd_rsp[16]` | Output | [tmem_rd_rsp_t](#tmem-transactions) (`128 + TC_SCALE_RD_TAG_W` bits) | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | Transfer on `tc_scale_rd_rsp[b].fire` at `g + 2` (data usable at `g + 3`). |
| `tc_a_rd_req[16]` | Input | [tmem_rd_req_t](#tmem-transactions) (`8 + TC_A_RD_TAG_W` bits) | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | Transfer on `tc_a_rd_req[b].fire`. Third read priority per bank (TMEM A half reads). |
| `tc_a_rd_rsp[16]` | Output | [tmem_rd_rsp_t](#tmem-transactions) (`128 + TC_A_RD_TAG_W` bits) | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | Transfer on `tc_a_rd_rsp[b].fire` at `g + 2` (data usable at `g + 3`). |
| `win_rd_req[16]` | Input | [tmem_rd_req_t](#tmem-transactions) (`8 + WIN_RD_TAG_W` bits) | [TMEM window](openbpu4_tmem_window.md) | Transfer on `win_rd_req[b].fire`. Lowest read priority per bank (`LD16`/`READ` requests). |
| `win_rd_rsp[16]` | Output | [tmem_rd_rsp_t](#tmem-transactions) (`128 + WIN_RD_TAG_W` bits) | [TMEM window](openbpu4_tmem_window.md) | Transfer on `win_rd_rsp[b].fire` at `g + 2` (data usable at `g + 3`). |
| `mma_valid_set_en` | Input | 1 bit | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Sampled on rising edge; pulses on legal `MMA` admission to set `valid_q[d_rg][d_col +: N]`. |
| `mma_valid_d_rg` | Input | 2 bits | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Sampled when `mma_valid_set_en` is high. Destination row group `0..3`. |
| `mma_valid_d_col` | Input | 9 bits | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Sampled when `mma_valid_set_en` is high. 4-column-aligned destination base column `0..504`. |
| `mma_valid_n_code` | Input | 2 bits | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Sampled when `mma_valid_set_en` is high (`0 -> N=8`, `1 -> N=16`, `2 -> N=32`). |
| `win_st16_valid_set_en` | Input | 1 bit | [TMEM window](openbpu4_tmem_window.md#window-interlock) | Sampled on `e_st_ack` when final `ST16` bank ACK retires; sets `valid_q[win_st16_rg][win_st16_base +: 16]`. |
| `win_st16_rg` | Input | 2 bits | [TMEM window](openbpu4_tmem_window.md#window-interlock) | Sampled when `win_st16_valid_set_en` is high. Active `ST16` row group `0..3`. |
| `win_st16_base` | Input | 9 bits | [TMEM window](openbpu4_tmem_window.md#window-interlock) | Sampled when `win_st16_valid_set_en` is high. Active `ST16` base column `0..496`. |
| `valid_map_o` | Output | `4 × 512` bits (`2,048` bits) | [Command router](../top/openbpu4_cmd_router.md), [TMEM window](openbpu4_tmem_window.md) | Registered level (`valid_q`). Read by `MMA`/`READ` admission checks and `LD16` masking. |
| `same_word_defer_o` | Output | 16 bits | Core perf / trace | Combinational per-bank indicator asserted when any requesting read is deferred by a same-word write. |
| `drained_o` | Output | 1 bit | [Command router](../top/openbpu4_cmd_router.md#drain-control) | Level asserted when all 16 banks have empty read, write, and ACK pipelines. |

```mermaid
flowchart LR
    TCW["tc_d_wr (priority 0)"] --> WARB["Per-bank fixed write arbiter"]
    WINW["win_wr (priority 1)"] --> WARB
    WARB -->|"wr_grant and wr_win_addr"| DEF["Per-bank same-word read mask"]
    TCCR["tc_c_rd (priority 0)"] --> DEF
    TCSR["tc_scale_rd (priority 1)"] --> DEF
    TCAR["tc_a_rd (priority 2)"] --> DEF
    WINR["win_rd (priority 3)"] --> DEF
    DEF --> RARB["Per-bank fixed read arbiter"]
    WARB -->|"bank_wr_en_q"| SRAM["16-bank 256x128b 1R1W SRAM"]
    RARB -->|"bank_rd_en_q"| SRAM
    WARB -->|"L_ACK = 3 pipe"| ACKMUX["Route ACK by client"]
    SRAM -->|"L_rd = 3 pipe"| RSPMUX["Route read data by client"]
    MMASET["Legal MMA admission"] --> VMAP["2,048-bit valid_q bitmap"]
    WINACK["ST16 final e_st_ack"] --> VMAP
```

## Functionality

Each of the 16 physical banks operates independently with at most `1R + 1W` per cycle to distinct `128`-bit words. All per-bank request, response, and acknowledgement channels use independent `valid`/`ready` handshakes (`fire = valid && ready` before the rising edge). In production mode (`ENABLE_TEST_STALLS = 0`), response and ACK sinks tie `ready = 1'b1`, eliminating skid and ACK FIFO overhead while maintaining exact `L_rd = 3` and `L_ACK = 3` pipeline alignment.

<a id="tmem-layout"></a>

### Logical-to-physical TMEM layout

Logical TMEM stores `32` rows (`row = 0..31`) × `512` columns (`col = 0..511`) of `32`-bit cells (`65,536 B` = `64 KiB`), partitioned into four `8`-row row groups (`rg = 0..3`, covering rows `8*rg + 0 .. 8*rg + 7` with `row[4:3] == rg`). Physical storage maps onto `16` banks (`0..15`) arranged as two bank groups (`0..1`) of eight banks (`0..7`), with `256` words per bank and `4` `32`-bit cells per `128`-bit word:

| Physical field | Width | Logical derivation | Range |
| --- | ---: | --- | --- |
| Bank group | 1 bit | `col[2] ^ row[3]` | `0..1` |
| Bank within group | 3 bits | `row[2:0]` | `0..7` |
| Physical bank index | 4 bits | `{col[2] ^ row[3], row[2:0]}` | `0..15` |
| Word address in bank | 8 bits | `{row[4:3], col[8:3]}` (`{rg, col[8:3]}`) | `0..255` |
| Cell index in `128`-bit word | 2 bits | `col[1:0]` | `0..3` |

For any `4`-column-aligned `8 × 4` block at `(rg, col_base)` (`col_base[1:0] == 2'b00`), `row[3] = rg[0]` and `col[8:2] = col_base[8:2]` are constant across all `32` cells while `row[2:0]` sweeps `0..7` and `col[1:0]` sweeps `0..3`. Every `8 × 4` block therefore maps to the single identical word address `{rg, col_base[8:3]}` across all eight banks of bank group `col_base[2] ^ rg[0]`, allowing both `tc_d_wr` and aligned `win_wr` / `win_rd` / `tc_c_rd` / `tc_a_rd` block accesses to transfer `128 B` in a single cycle with zero multi-round partial writes. Consecutive `4`-column blocks alternate bank groups (`0` vs `1`) as `col_base[2]` toggles.

<a id="tmem-transactions"></a>

### Per-bank transaction types and priority arbitration

All fields pack high-to-low with default parameter values `TMEM_ADDR_W = 8`, `TMEM_WORD_W = 128`, and client-specific tag widths (`TC_C_RD_TAG_W`, `TC_SCALE_RD_TAG_W`, `TC_A_RD_TAG_W`, `WIN_RD_TAG_W`, `TC_D_WR_TAG_W`, `WIN_WR_TAG_W`, each `>= 1`).

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `tmem_rd_req_t` | `addr`, `tag` | `8`, `TAG_W` | `8 + TAG_W` |
| `tmem_rd_rsp_t` | `data`, `tag` | `128`, `TAG_W` | `128 + TAG_W` |
| `tmem_wr_req_t` | `addr`, `cell_en`, `data`, `tag` | `8`, `4`, `128`, `TAG_W` | `140 + TAG_W` |
| `tmem_wr_ack_t` | `tag` | `TAG_W` | `TAG_W` |

Cell enable bit `cell_en[c]` (`c = 0..3`) expands to a 16-bit byte-write mask `write_byte_mask[b] = {{4{cell_en[3]}}, {4{cell_en[2]}}, {4{cell_en[1]}}, {4{cell_en[0]}}}` driving `blackwell_banked_sram`. Unselected `32`-bit cells preserve their prior SRAM contents on writes. Read responses return the full `128`-bit SRAM word `read_q[b]` together with the originating client's `tag`.

#### Per-bank arbitration and same-word read deferral

Every bank `b` (`0..15`) resolves writes first and reads second on each rising edge `g`:

1. **Write arbitration (`tc_d_wr > win_wr`, zero read dependence):**
   - `wr_can_grant[b]` is `1'b1` in baseline production mode (`ENABLE_TEST_STALLS == 0`), or reflects available ACK-credit capacity (`ack_credits_q != 0 || ack_fire`) when `ENABLE_TEST_STALLS == 1`.
   - If `wr_can_grant[b] && tc_d_wr_req_valid[b]`, grant `tc_d_wr` (`tc_d_wr_req_ready[b] = 1'b1`, `wr_win_addr[b] = tc_d_wr_req[b].addr`).
   - Otherwise, if `wr_can_grant[b] && win_wr_req_valid[b]`, grant `win_wr` (`win_wr_req_ready[b] = 1'b1`, `wr_win_addr[b] = win_wr_req[b].addr`).
   - There is **zero combinational path** from any read `valid`, `addr`, or read arbitration signal to `wr_grant[b]`, `tc_d_wr_req_ready[b]`, or `win_wr_req_ready[b]`.

2. **Per-bank same-word read deferral:**
   - For each read client `c` (`tc_c_rd`, `tc_scale_rd`, `tc_a_rd`, `win_rd`):
     - `rd_same_word[c] = wr_grant[b] && (rd_req_addr[c][b] == wr_win_addr[b])`
     - `rd_cand_vld[c] = rd_can_grant[b] && rd_req_valid[c][b] && !rd_same_word[c]`
   - If a requesting read targets the same physical `128`-bit word `wr_win_addr[b]` granted to a write on edge `g`, its `ready` is suppressed on edge `g` (`same_word_defer_o[b]` asserts) while an eligible lower-priority read targeting a **different** word on bank `b` may still win the read port on the same edge `g`.
   - This guarantees that whenever `bank_rd_en_q[b]` and `bank_wr_en_q[b]` are both `1` on the SRAM sampling edge `g + 1`, `sram_rd_addr[b] != sram_wr_addr[b]` holds unconditionally, satisfying the `blackwell_banked_sram` same-word assertion (`read_enable[b] && write_enable[b] |-> read_addr[b] != write_addr[b]`). Same-word collisions can arise even between column-disjoint accesses—for example, when an unaligned `ST16` updates cells `1..3` of word `0` while an independent `MMA` reads `sa`/`sb` at cell `0` of word `0`.

3. **Read arbitration (`tc_c_rd > tc_scale_rd > tc_a_rd > win_rd`):**
   - Among non-deferred candidates (`rd_cand_vld[c] == 1`), bank `b` grants strictly the highest-priority client in order `tc_c_rd` (`0`), `tc_scale_rd` (`1`), `tc_a_rd` (`2`), `win_rd` (`3`).
   - `rd_can_grant[b]` is `1'b1` when `ENABLE_TEST_STALLS == 0`, or `(rd_credit_q != 0)` (depth-3 read credit counter) when `ENABLE_TEST_STALLS == 1`.

#### Pipeline timing (`L_rd = 3` and `L_ACK = 3`)

The fabric registers arbitration outputs at the grant edge before driving `blackwell_banked_sram` enables, matching the exact `L_rd = 3` read and `L_ACK = 3` write acknowledgement alignments required by [openbpu4_tc_mma_engine](../tensor_core/openbpu4_tc_mma_engine.md#edge-timeline) and [openbpu4_tmem_window](openbpu4_tmem_window.md#window-interlock):

| Path | Grant edge | SRAM sample edge | Response / ACK transfer edge | Consumer-usable edge |
| --- | --- | --- | --- | --- |
| Write (`L_ACK = 3`) | `w` (`e + 6` for final D slice): `wr_grant` latches `bank_wr_*_q` and `ack_pipe_vld_q[0]` | `w + 1` (`e + 7`): SRAM commits masked write; `ack_pipe_vld_q[1]` advances | `w + 3` (`e + 9`): `ack_pipe_vld_q[2]` drives `wr_ack_valid` (`wr_ack.fire`) | `w + 4` (`e + 10` = `e_ack + 1`): updated `dep_tracker`, `valid_q`, and `win_active_o` visible |
| Read (`L_rd = 3`) | `g`: `rd_grant` latches `bank_rd_en_q`, `bank_rd_addr_q`, client, and tag | `g + 1`: SRAM samples `read_enable` and updates `read_q`; `sram_out_vld_q <= 1'b1` | `g + 2`: `sram_out_vld_q` drives `rd_rsp_valid` with `sram_read_q[b]`; client captures data | `g + 3`: client registered operand/staging buffer holds usable read data |

When `ENABLE_TEST_STALLS == 0`, `ack_pipe_vld_q[L_ACK - 1]` (`L_ACK = 3`) drives `*_wr_ack_valid` directly and `sram_out_vld_q` drives `*_rd_rsp_valid` directly (`*_rd_rsp_ready` and `*_wr_ack_ready` are asserted in simulation to be `1'b1`). When `ENABLE_TEST_STALLS == 1`, each bank adds a depth-3 bypassable read skid buffer (`3` read credits) and a depth-16 bypassable write ACK FIFO (`16` ACK credits) without altering zero-stall latency. Each bank returns write ACKs in grant order across both clients. A stalled head holds its tag and blocks all later ACKs on that bank, including bypass traffic. Other banks progress independently. Under stalls, clients count actual transfers for dependency release and completion.

<a id="valid-bitmap"></a>

### `2,048`-bit `valid_q[3:0][511:0]` validity bitmap

`openbpu4_tmem_fabric` owns the authoritative `2,048`-bit column validity bitmap `valid_q[3:0][511:0]`, indexed by row group `rg` (`0..3`) and column `col` (`0..511`), and exports it as registered `valid_map_o`:

```systemverilog
always_ff @(posedge clk) begin
  if (!rst_n || cta_clear) begin
    valid_q <= '0;
  end else begin
    valid_q <= valid_q | mma_set_mask | win_st16_set_mask;
  end
end
```

- **Legal `MMA` admission (`mma_valid_set_en`):** When `openbpu4_cmd_router` admits a legal `MMA` command (`n_code` mapping `0 -> 8`, `1 -> 16`, `2 -> 32`), `mma_set_mask[mma_valid_d_rg][mma_valid_d_col +: N]` sets `N` contiguous bits to `1'b1` on the admission rising edge, enabling back-to-back dependent `MMA`s without waiting for `D` writebacks to finish.
- **`ST16` final bank ACK (`win_st16_valid_set_en`):** On edge `e_st_ack` when the final `ST16` bank `wr_ack_valid` retires and `win_st16_valid_set_en` pulses from `openbpu4_tmem_window`, `win_st16_set_mask[win_st16_rg][win_st16_base +: 16]` sets `16'hffff` synchronously on `e_st_ack` so `valid_map_o` reflects all `16` columns on `e_st_ack + 1`.
- **Segment decoding.** For MMA, form one 16-bit mask in units of four columns from `n_code` and `d_col[4:2]`. The lower and upper eight bits apply to the selected 32-column segment and its successor. For an unaligned `ST16`, form a 32-bit mask with 16 set bits shifted by `base[3:0]` and select two adjacent 16-column segments. Decode the row and high bits independently. OR both updates with the old map on the same edge. Neither update wraps to segment zero. A reset or CTA clear wins over both.
- **Rejections:** Rejected `MMA`, `LD16`, `ST16`, and `READ` instructions never assert `mma_valid_set_en` or `win_st16_valid_set_en`, guaranteeing zero mutation to `valid_q`.
- **Reset and `cta_clear`:** Both `!rst_n` and `cta_clear` synchronously clear all `2,048` bits of `valid_q` to `0`.

### Reset, drain, and SVA rules

- `!rst_n` clears arbitration pipeline registers (`bank_rd_en_q`, `sram_out_vld_q`, `bank_wr_en_q`, `ack_pipe_vld_q`), optional test-stall skid/ACK state, and `valid_q` without resetting `blackwell_banked_sram` payload data.
- `cta_clear` clears `valid_q` to `'0` and requires `drained_o == 1'b1` (all 16 bank read, write, and ACK pipelines empty; static `valid_q` bits do not deassert `drained_o`).
- Simulation assertions verify per bank `b`:
  1. At most one write grant and at most one read grant per cycle across all clients.
  2. `rd_grant[b] && wr_grant[b] |-> (rd_win_addr[b] != wr_win_addr[b])`.
  3. When `ENABLE_TEST_STALLS == 0`, `rd_rsp_valid` and `wr_ack_valid` are never backpressured (`ready == 1'b1`).
  4. `mma_valid_set_en |-> (mma_valid_n_code <= 2'd2) && (({1'b0, mma_valid_d_col} + N) <= 10'd512)`.
  5. `win_st16_valid_set_en |-> (win_st16_base <= 9'd496)`.
  6. `cta_clear |-> drained_o`.

## Submodules

| Submodule | Instances | Connections and parent control |
| --- | --- | --- |
| [blackwell_banked_sram](../../../allegro/rtl_specs/base/blackwell_banked_sram.md) | 1 | Parameterized as `BANKS = 16`, `DEPTH = 256`, `WORD_W = 128` (`64 KiB` total). Driven by registered per-bank `bank_rd_en_q`/`bank_rd_addr_q` and `bank_wr_en_q`/`bank_wr_addr_q`/`bank_wr_data_q`/`bank_wr_mask_q`. |
