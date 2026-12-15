// Cut at SIMT saved_q. Only the retained fields are observable at the boundary.
module ob4_saved_capture import openbpu4_pkg::*; #(
  parameter int unsigned STATUS_W = 32
) (
  input  logic clk, rst_n,
  input  logic [7:0] rsp_valid,
  input  custom2_sync_rsp_t [7:0] rsp,
  output logic [7:0] rsp_ready,
  output logic [7:0][STATUS_W+6:0] saved_o
);
  assign rsp_ready = '1;
  for (genvar w = 0; w < 8; ++w) begin : gen_saved
    // Like the core, reset inhibits capture but does not clear the payload.
    always_ff @(posedge clk) begin
      if (rst_n && rsp_valid[w])
        saved_o[w] <= {rsp[w].rd, rsp[w].is_async_win, rsp[w].park_warp,
                       rsp[w].status[STATUS_W-1:0]};
    end
  end
endmodule

module ob4_barrier_screen import openbpu4_pkg::*; #(
  parameter bit ENABLE_FOLD = 1'b0,
`ifdef OB4_COMPACT
  localparam int unsigned STATUS_W = 2
`else
  localparam int unsigned STATUS_W = 32
`endif
) (
  input logic clk, rst_n, abort_i,
  input logic [63:0] ddr_bytes_i,
  input logic [7:0] req_valid,
  input custom2_req_t command_i,
  output logic [7:0] req_ready, warp_waiting_o, warp_woke_o,
  output logic [7:0][STATUS_W+6:0] saved_o,
  input logic lsu_smem_store_inflight_i, lsu_gmem_store_inflight_i,
  input logic cta_close_req_i,
  output logic cta_close_ack_o, cta_clear_o,
  input logic [9:0] fold_next_i,
  input logic idx_probe_done, idx_probe_ok, idx_busy_i, dot_empty_i,
  output logic idx_probe_req, idx_probe_abort, idx_step1_reject_o, idx_pending_o,
  output logic idx_start_valid,
  output idx_start_t idx_start,
  output logic mma_cmd_valid,
  input logic mma_cmd_ready,
  output mma_cmd_t mma_cmd,
  output logic [1:0] win_qry_rg,
  output logic [8:0] win_qry_col,
  output logic win_qry_is_ld16,
  input logic mma_live_rd_overlap, mma_live_wr_overlap, mma_any_live_i,
  output logic commit_req_valid,
  input logic commit_req_ready, commit_any_live_i,
  output commit_req_t commit_req,
  input logic [7:0] commit_deliver_valid,
  input logic [7:0][3:0] commit_deliver_slot,
  input logic [15:0][3:0] commit_slot_count_i,
  input logic tma_complete_tx_valid,
  input tma_complete_tx_t tma_complete_tx,
  input logic [15:0] tma_bar_slot_busy_i,
  output logic vec_cmd_valid,
  output vec_cmd_t vec_cmd,
  input logic vec_cmd_ready, vec_hazard, vec_busy, vec_done,
  input vec_cmd_t vec_active,
  input logic [1:0] vec_slot_live,
  input logic [1:0][2:0] vec_slot_wid,
  input logic [3:0][511:0] valid_map_i,
  output logic mma_valid_set_en,
  output logic [1:0] mma_valid_d_rg,
  output logic [8:0] mma_valid_d_col,
  output logic [1:0] mma_valid_n_code,
  input logic tmem_drained_i,
  output logic win_cmd_valid,
  input logic win_cmd_ready,
  output win_cmd_t win_cmd,
  input win_active_t win_active_i,
  input logic win_drained_i,
  output logic tma_desc_wr_valid,
  output tma_desc_wr_t tma_desc_wr,
  input logic [7:0] tma_desc_valid_i,
  input tma_desc_t [7:0] tma_desc_i,
  output logic tma_issue_req_valid,
  input logic tma_issue_req_ready,
  output tma_issue_req_t tma_issue_req,
  input logic [15:0][12:0] tma_pending_lines_i,
  input logic tma_drained_i,
  output logic memory_pending_o,
  input logic smem_lsu_wr_drained_i, smem_drained_i,
  output logic smem_fence_fire_o, l1d_fence_req_valid,
  input logic l1d_fence_req_ready, l1d_fence_done_i,
  output logic bar_quiet_o,
  output logic [15:0] phase_flip_o
);
  wire local_rst_n = rst_n && !abort_i;
  logic [7:0] rsp_ready, rsp_valid, bar_wait, bar_woke;
  custom2_sync_rsp_t [7:0] rsp;
  logic [15:0] idx_claimable, bar_parity, idx_locked, bar_valid, can_arrive;
  logic [15:0][24:0] bar_bytes;
  logic bar_router_req_valid, bar_drained;
  bar_router_req_t bar_router_req;
  bar_router_rsp_t bar_router_rsp;

  openbpu4_cmd_router #(
    .ENABLE_VEC(1'b1), .ENABLE_K32(1'b1), .ENABLE_DIRECT(1'b1),
    .ENABLE_IDX(1'b0), .ENABLE_FOLD(ENABLE_FOLD)
`ifdef OB4_COMPACT
    , .COMPACT_STATUS(1'b1)
`endif
  ) u_router (
    .rst_n(local_rst_n), .req({8{command_i}}),
    .idx_probe_done(ENABLE_FOLD && idx_probe_done), .idx_probe_ok(ENABLE_FOLD && idx_probe_ok),
    .idx_busy_i(ENABLE_FOLD && idx_busy_i), .idx_drained_i(!ENABLE_FOLD || !idx_busy_i),
    .idx_claimable_i(idx_claimable), .bar_parity_i(bar_parity), .idx_locked_i(idx_locked),
    .bar_tx_bytes_i(bar_bytes), .bar_valid_i(bar_valid), .bar_can_arrive_i(can_arrive),
    .bar_warp_waiting_i(bar_wait), .bar_warp_woke_i(bar_woke), .bar_drained_i(bar_drained),
    .*
  );

  openbpu4_barrier_unit #(.ENABLE_IDX(1'b0)) u_barrier (
    .clk, .rst_n(local_rst_n), .cta_clear(cta_clear_o),
    .idx_start_valid, .idx_start, .idx_arrive_valid(1'b0), .idx_arrive_slot(4'b0),
    .idx_claimable_o(idx_claimable), .bar_parity_o(bar_parity), .idx_locked_o(idx_locked),
    .idx_waiter_wake_o(), .bar_router_req_valid, .bar_router_req, .bar_router_rsp,
    .commit_deliver_valid, .commit_deliver_slot, .commit_slot_count_i,
    .tma_complete_tx_valid, .tma_complete_tx, .tma_bar_slot_busy_i,
    .bar_valid_o(bar_valid), .bar_can_arrive_o(can_arrive), .bar_tx_bytes_o(bar_bytes),
    .warp_waiting_o(bar_wait), .warp_woke_o(bar_woke), .bar_drained_o(bar_drained),
    .bar_quiet_o, .phase_flip_o
  );

  ob4_saved_capture #(.STATUS_W(STATUS_W)) u_capture (
    .clk, .rst_n, .rsp_valid, .rsp, .rsp_ready, .saved_o
  );
endmodule
