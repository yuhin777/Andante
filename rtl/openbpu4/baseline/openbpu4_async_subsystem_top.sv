// The router owns admission. Only the engines mutate their resource state.
module openbpu4_async_subsystem_top import openbpu4_pkg::*; #(
  parameter int unsigned HART_ID = 0,
  parameter int unsigned NUM_CORES = 2,
  parameter int unsigned DOT_P = 4,
  parameter bit ENABLE_K32 = 1'b0,
  parameter bit ENABLE_DIRECT = 1'b0,
  parameter bit ENABLE_VEC = 1'b0,
  parameter bit ENABLE_FOLD = 1'b0,
  parameter bit ENABLE_IDX = 1'b0,
  parameter bit ATTENTION_ONLY = 1'b0
) (
  input logic clk,
  input logic rst_n,
  input logic platform_rst_n, launch_clear_i, abort_i,
  input logic [10:0] scan_rows_i,
  output logic fold_complete_o,
  output logic fold_wr_valid,
  input logic fold_wr_ready, fold_wr_retire,
  output l1d_l2_wr_req_t fold_wr_req,
  output logic idx_rd_req_valid,
  input logic idx_rd_req_ready,
  output idx_l2_rd_req_t idx_rd_req,
  input logic idx_rd_rsp_valid,
  output logic idx_rd_rsp_ready,
  input idx_l2_rd_rsp_t idx_rd_rsp,
  output logic idx_err_valid_o,
  output idx_fault_info_t idx_fault_info_o,
  output idx_perf_t idx_perf_o,
  output idx_totals_t idx_totals_o,
  input logic cta_active_i,
  output logic idx_store_o,
  input logic [63:0] ddr_bytes_i,
  input logic [7:0] req_valid,
  output logic [7:0] req_ready,
  input custom2_req_t [7:0] req,
  output logic [7:0] rsp_valid,
  input logic [7:0] rsp_ready,
  output custom2_sync_rsp_t [7:0] rsp,
  output logic [7:0] warp_waiting_o,
  output logic [7:0] warp_woke_o,
  output logic [7:0] vec_owners,
  output logic vec_publish,
  output logic [2:0] vec_wid,
  output logic [4:0] vec_flags,
  input logic lsu_smem_store_inflight_i,
  input logic lsu_gmem_store_inflight_i,
  input logic cta_close_req_i,
  output logic cta_close_ack_o,
  output logic l1d_fence_req_valid,
  input logic l1d_fence_req_ready,
  input logic l1d_fence_done_i,
  output logic tma_l2_rd_req_valid,
  input logic tma_l2_rd_req_ready,
  output tma_l2_rd_req_t tma_l2_rd_req,
  input logic tma_l2_rd_rsp_valid,
  output logic tma_l2_rd_rsp_ready,
  input tma_l2_rd_rsp_t tma_l2_rd_rsp,
  input logic lsu_smem_req_valid,
  output logic lsu_smem_req_ready,
  input lsu_smem_req_t lsu_smem_req,
  output logic lsu_smem_rsp_valid,
  input logic lsu_smem_rsp_ready,
  output lsu_smem_rsp_t lsu_smem_rsp,
  output logic win_freg_wr_valid,
  input logic win_freg_wr_ready,
  output win_freg_wr_t win_freg_wr,
  output logic win_freg_rd_req_valid,
  output win_freg_rd_req_t win_freg_rd_req,
  input logic [255:0] win_freg_rd_rsp_data,
  output logic async_ireg_wr_valid,
  input logic async_ireg_wr_ready,
  output async_ireg_wr_t async_ireg_wr,
  output logic [7:0][15:0] win_freg_busy_o,
  output logic [7:0][31:1] win_ireg_busy_o,
  output logic async_idle_o, exit_idle_o,
  output logic [3:0] engines_idle_o,
  output logic memory_idle_o,
  output logic tma_store_o,
  output core_perf_t events_o
);
  logic cta_clear;
  logic mma_cmd_valid;
  logic mma_cmd_ready;
  mma_cmd_t mma_cmd;
  logic [1:0] win_qry_rg;
  logic [8:0] win_qry_col;
  logic win_qry_is_ld16;
  logic mma_live_rd_overlap;
  logic mma_live_wr_overlap;
  logic mma_any_live;
  logic commit_req_valid;
  logic commit_req_ready;
  commit_req_t commit_req;
  logic commit_any_live;
  logic [3:0][511:0] valid_map;
  logic mma_valid_set_en;
  logic [1:0] mma_valid_d_rg;
  logic [8:0] mma_valid_d_col;
  logic [1:0] mma_valid_n_code;
  logic tmem_drained;
  logic win_cmd_valid;
  logic win_cmd_ready;
  win_cmd_t win_cmd;
  win_active_t win_active;
  logic win_drained;
  logic tma_desc_wr_valid;
  tma_desc_wr_t tma_desc_wr;
  logic [7:0] tma_desc_valid;
  tma_desc_t [7:0] tma_desc;
  logic tma_issue_req_valid;
  logic tma_issue_req_ready;
  tma_issue_req_t tma_issue_req;
  logic [15:0][12:0] tma_pending_lines;
  logic tma_drained, memory_pending;
  logic bar_router_req_valid;
  bar_router_req_t bar_router_req;
  bar_router_rsp_t bar_router_rsp;
  logic [15:0][24:0] bar_tx_bytes;
  logic [15:0] bar_valid;
  logic [15:0] bar_can_arrive;
  logic [7:0] bar_warp_waiting;
  logic [7:0] bar_warp_woke;
  logic bar_drained, bar_quiet;
  logic smem_lsu_wr_drained;
  logic smem_drained;
  logic smem_fence_fire;
  logic [7:0] commit_deliver_valid;
  logic [7:0][3:0] commit_deliver_slot;
  logic [15:0][3:0] commit_slot_count;
  logic tma_complete_tx_valid;
  tma_complete_tx_t tma_complete_tx;
  logic [15:0] tma_bar_slot_busy;
  logic [15:0] phase_flip;
  logic mma_admit_fire;
  logic [2:0] mma_admit_wid;
  logic [1:0] mma_admit_rec;
  logic [3:0] engine_done_mask;
  logic tma_smem_wr_valid;
  logic tma_smem_wr_ready;
  logic [8:0] tma_smem_wr_row;
  logic [1023:0] tma_smem_wr_data;
  logic [1:0] tma_smem_wr_tag;
  logic tma_smem_wr_ack_valid;
  logic [1:0] tma_smem_wr_ack_tag;
  logic tc_smem_rd_req_valid;
  logic tc_smem_rd_req_ready;
  tc_smem_rd_req_t tc_smem_rd_req;
  logic tc_smem_rd_rsp_valid;
  logic tc_smem_rd_rsp_ready;
  tc_smem_rd_rsp_t tc_smem_rd_rsp;
  logic vec_cmd_valid, vec_cmd_ready, vec_hazard, vec_busy, vec_done;
  vec_cmd_t vec_cmd, vec_active;
  logic [1:0] vec_slot_live;
  logic [1:0][2:0] vec_slot_wid;
  assign vec_owners = (vec_slot_live[0] ? 8'd1 << vec_slot_wid[0] : 8'd0) |
                      (vec_slot_live[1] ? 8'd1 << vec_slot_wid[1] : 8'd0);
  assign vec_publish = vec_done && rst_n && !abort_i;
  assign vec_wid = vec_active.wid;
  logic [15:0] same_word_defer;
  logic wide_beat;
  logic fp4_beat;
  logic [4:0] d_ack_count;

  logic idx_probe_req, idx_probe_done, idx_probe_ok, idx_probe_abort;
  logic idx_start_valid, idx_busy, idx_drained, idx_arrive_valid;
  idx_start_t idx_start;
  logic [3:0] idx_arrive_slot;
  logic [15:0] idx_claimable, bar_parity, idx_locked;
  logic idx_step1_reject, idx_waiter_wake, idx_pending, dot_empty;
  logic [7:0] idx_present;
  logic idx_smem_rd_req_valid, idx_smem_rd_req_ready, idx_smem_rd_rsp_valid;
  logic [8:0] idx_smem_rd_req;
  logic [1023:0] idx_smem_rd_rsp;
  logic idx_smem_wr_valid, idx_smem_wr_ready, idx_smem_wr_ack_valid;
  idx_smem_wr_req_t idx_smem_wr;
  logic idx_fp4_beat_valid, idx_fp4_beat_ready, idx_fp4_rsp_valid;
  logic [289+304*DOT_P-1:0] idx_fp4_beat;
  logic [17+32*DOT_P-1:0] idx_fp4_rsp;

  localparam bit HasIndexer = ENABLE_IDX || ENABLE_FOLD;
  logic [9:0] fold_next;
  if (!ENABLE_FOLD) begin : gen_no_fold
    assign fold_complete_o = 1'b1;
    assign fold_next = 10'd512;
    assign fold_wr_valid = 1'b0;
    assign fold_wr_req = '0;
  end
  if (ENABLE_FOLD) begin : gen_fold
    logic [511:0] descriptor;
    logic [8:0] active_tile;
    logic [63:0] wr_addr;
    logic [511:0] wr_data;
    logic fault_row;
    logic [18:0] fault_id;
    logic [5:0] fault_head;

    openbpu4_fold_ctrl #(.NUM_CORES(NUM_CORES), .HART_ID(HART_ID)) ctrl (
      .clk, .rst_n, .abort_i, .rows_i(scan_rows_i), .ddr_bytes_i,
      .next_o(fold_next), .complete_o(fold_complete_o),
      .probe_i(idx_probe_req), .start_i(idx_start_valid), .reject_i(idx_probe_abort),
      .done_o(idx_probe_done), .ok_o(idx_probe_ok),
      .smem_intent_o(idx_smem_rd_req_valid), .smem_valid_o(),
      .smem_ready_i(idx_smem_rd_req_ready),
      .smem_rsp_valid_i(idx_smem_rd_rsp_valid), .smem_rsp_i(idx_smem_rd_rsp),
      .desc_o(descriptor), .active_tile_o(active_tile)
    );
    openbpu4_fold_engine engine (
      .clk, .rst_n, .clear_i(abort_i), .start_i(idx_start_valid), .desc_i(descriptor),
      .busy_o(idx_busy), .rd_valid_o(idx_rd_req_valid), .rd_ready_i(idx_rd_req_ready),
      .rd_o(idx_rd_req), .rsp_valid_i(idx_rd_rsp_valid), .rsp_ready_o(idx_rd_rsp_ready),
      .rsp_i(idx_rd_rsp), .wr_valid_o(fold_wr_valid), .wr_ready_i(fold_wr_ready),
      .wr_addr_o(wr_addr), .wr_data_o(wr_data), .wr_retire_i(fold_wr_retire),
      .fault_o(idx_err_valid_o), .fault_row_o(fault_row),
      .fault_id_o(fault_id), .fault_head_o(fault_head)
    );
    assign fold_wr_req = {wr_addr[63:6],wr_data,64'hffff_ffff_ffff_ffff};
    assign idx_fault_info_o = {22'd0,active_tile,fault_row,fault_id,fault_head};
    assign idx_drained = !idx_busy;
    assign idx_smem_rd_req = 9'd511;
    for (genvar w = 0; w < 8; w++)
      assign idx_present[w] = req_valid[w] && req[w].funct7_lo == 2'd3 && req[w].funct3 < 2;
    // No barrier slot, native dot lane or SMEM export for this image.
    assign idx_arrive_valid = 1'b0;
    assign idx_arrive_slot = '0;
    assign idx_smem_wr_valid = 1'b0;
    assign idx_smem_wr = '0;
    assign idx_fp4_beat_valid = 1'b0;
    assign idx_fp4_beat = '0;
    assign idx_perf_o = '0;
    assign idx_totals_o = '0;
  end else if (ENABLE_IDX) begin : gen_idx
    // The optional IDX leaves cancel even private bank ownership and
    // outstanding probes on the fault edge. Keep this reset local to IDX.
    openbpu4_idx_top #(.DOT_P(DOT_P)) u_idx (
      .clk, .rst_n(rst_n && !abort_i), .platform_rst_n, .launch_clear_i,
      .abort_i, .cta_active_i, .cta_clear,
      .ddr_bytes_i, .idx_probe_req, .idx_probe_done, .idx_probe_ok, .idx_probe_abort,
      .idx_start_valid, .idx_start, .idx_busy_o(idx_busy), .idx_drained_o(idx_drained),
      .idx_arrive_valid, .idx_arrive_slot, .idx_smem_rd_req_valid, .idx_smem_rd_req_ready,
      .idx_smem_rd_req, .idx_smem_rd_rsp_valid, .idx_smem_rd_rsp, .idx_smem_wr_valid,
      .idx_smem_wr_ready, .idx_smem_wr, .idx_smem_wr_ack_valid,
      .idx_fp4_beat_valid, .idx_fp4_beat_ready, .idx_fp4_beat, .idx_fp4_rsp_valid, .idx_fp4_rsp,
      .idx_rd_req_valid, .idx_rd_req_ready, .idx_rd_req, .idx_rd_rsp_valid, .idx_rd_rsp_ready,
      .idx_rd_rsp, .idx_err_valid_o, .idx_fault_info_o, .idx_perf_o, .idx_totals_o,
      .idx_step1_reject_i(idx_step1_reject), .idx_waiter_wake_i(idx_waiter_wake),
      .native_k16_fire_i(wide_beat), .native_k64_fire_i(fp4_beat)
    );
    for (genvar w = 0; w < 8; w++) begin : gen_present
      assign idx_present[w] = req_valid[w] && req[w].funct7_lo == 2'd3 && req[w].funct3 < 2;
    end
  end else begin : gen_no_idx
    assign idx_probe_done = 1'b0;
    assign idx_probe_ok = 1'b0;
    assign idx_busy = 1'b0;
    assign idx_drained = 1'b1;
    assign idx_present = '0;
    assign idx_arrive_valid = 1'b0;
    assign idx_arrive_slot = '0;
    assign idx_smem_rd_req_valid = 1'b0;
    assign idx_smem_rd_req = '0;
    assign idx_smem_wr_valid = 1'b0;
    assign idx_smem_wr = '0;
    assign idx_fp4_beat_valid = 1'b0;
    assign idx_fp4_beat = '0;
    assign idx_rd_req_valid = 1'b0;
    assign idx_rd_req = '0;
    assign idx_rd_rsp_ready = 1'b0;
    assign idx_err_valid_o = 1'b0;
    assign idx_fault_info_o = '0;
    assign idx_perf_o = '0;
    assign idx_totals_o = '0;
  end

  // A failed second visit must neither return success nor acquire the
  // barrier lock. Cancel both ends with the same edge as the IDX leaves.
  openbpu4_cmd_router #(
    .ENABLE_K32(ENABLE_K32), .ENABLE_DIRECT(ENABLE_DIRECT), .ENABLE_VEC(ENABLE_VEC),
    .ENABLE_IDX(ENABLE_IDX), .ENABLE_FOLD(ENABLE_FOLD),
    .COMPACT_STATUS(ATTENTION_ONLY), .ATTENTION_ONLY(ATTENTION_ONLY)
  ) u_cmd_router (
    .fold_next_i(fold_next),
    .idx_probe_req, .idx_probe_done, .idx_probe_ok, .idx_start_valid, .idx_start,
    .idx_probe_abort, .idx_busy_i(idx_busy), .idx_drained_i(idx_drained), .dot_empty_i(dot_empty),
    .idx_claimable_i(idx_claimable), .bar_parity_i(bar_parity), .idx_locked_i(idx_locked),
    .idx_step1_reject_o(idx_step1_reject), .idx_pending_o(idx_pending),
    .clk,
    .rst_n(rst_n && !abort_i),
    .ddr_bytes_i,
    .req_valid,
    .req_ready,
    .req,
    .rsp_valid,
    .rsp_ready,
    .rsp,
    .warp_waiting_o,
    .warp_woke_o,
    .lsu_smem_store_inflight_i,
    .lsu_gmem_store_inflight_i,
    .cta_close_req_i,
    .cta_close_ack_o,
    .cta_clear_o(cta_clear),
    .mma_cmd_valid,
    .mma_cmd_ready,
    .mma_cmd,
    .win_qry_rg,
    .win_qry_col,
    .win_qry_is_ld16,
    .mma_live_rd_overlap,
    .mma_live_wr_overlap,
    .mma_any_live_i(mma_any_live),
    .commit_req_valid,
    .commit_req_ready,
    .commit_req,
    .commit_any_live_i(commit_any_live),
    .valid_map_i(valid_map),
    .mma_valid_set_en,
    .mma_valid_d_rg,
    .mma_valid_d_col,
    .mma_valid_n_code,
    .tmem_drained_i(tmem_drained),
    .vec_cmd_valid, .vec_cmd_ready, .vec_cmd, .vec_hazard, .vec_busy, .vec_done,
    .vec_active, .vec_slot_live, .vec_slot_wid,
    .win_cmd_valid,
    .win_cmd_ready,
    .win_cmd,
    .win_active_i(win_active),
    .win_drained_i(win_drained),
    .tma_desc_wr_valid,
    .tma_desc_wr,
    .tma_desc_valid_i(tma_desc_valid),
    .tma_desc_i(tma_desc),
    .tma_issue_req_valid,
    .tma_issue_req_ready,
    .tma_issue_req,
    .tma_pending_lines_i(tma_pending_lines),
    .tma_drained_i(tma_drained), .memory_pending_o(memory_pending),
    .bar_router_req_valid,
    .bar_router_req,
    .bar_router_rsp,
    .bar_tx_bytes_i(bar_tx_bytes),
    .bar_valid_i(bar_valid),
    .bar_can_arrive_i(bar_can_arrive),
    .bar_warp_waiting_i(bar_warp_waiting),
    .bar_warp_woke_i(bar_warp_woke),
    .bar_drained_i(bar_drained),
    .smem_lsu_wr_drained_i(smem_lsu_wr_drained),
    .smem_drained_i(smem_drained),
    .smem_fence_fire_o(smem_fence_fire),
    .l1d_fence_req_valid,
    .l1d_fence_req_ready,
    .l1d_fence_done_i
  );

  openbpu4_barrier_unit #(.ENABLE_IDX(ENABLE_IDX)) u_barrier_unit (
    .idx_start_valid, .idx_start, .idx_arrive_valid, .idx_arrive_slot,
    .idx_claimable_o(idx_claimable), .bar_parity_o(bar_parity), .idx_locked_o(idx_locked),
    .idx_waiter_wake_o(idx_waiter_wake),
    .clk,
    .rst_n(rst_n && !abort_i),
    .cta_clear,
    .bar_router_req_valid,
    .bar_router_req,
    .bar_router_rsp,
    .commit_deliver_valid,
    .commit_deliver_slot,
    .commit_slot_count_i(commit_slot_count),
    .tma_complete_tx_valid,
    .tma_complete_tx,
    .tma_bar_slot_busy_i(tma_bar_slot_busy),
    .bar_valid_o(bar_valid),
    .bar_can_arrive_o(bar_can_arrive),
    .bar_tx_bytes_o(bar_tx_bytes),
    .warp_waiting_o(bar_warp_waiting),
    .warp_woke_o(bar_warp_woke),
    .bar_drained_o(bar_drained), .bar_quiet_o(bar_quiet),
    .phase_flip_o(phase_flip)
  );

  openbpu4_tc_commit_tracker u_tc_commit_tracker (
    .clk,
    .rst_n,
    .cta_clear,
    .commit_req_valid,
    .commit_req_ready,
    .commit_req,
    .mma_admit_fire,
    .mma_admit_wid,
    .mma_admit_rec,
    .engine_done_mask,
    .commit_deliver_valid,
    .commit_deliver_slot,
    .commit_slot_count,
    .commit_any_live
  );

  openbpu4_tma_engine u_tma_engine (
    .clk,
    .rst_n,
    .cta_clear,
    .tma_desc_wr_valid,
    .tma_desc_wr,
    .tma_desc_valid_o(tma_desc_valid),
    .tma_desc_o(tma_desc),
    .tma_issue_req_valid,
    .tma_issue_req_ready,
    .tma_issue_req,
    .tma_l2_rd_req_valid,
    .tma_l2_rd_req_ready,
    .tma_l2_rd_req,
    .tma_l2_rd_rsp_valid,
    .tma_l2_rd_rsp_ready,
    .tma_l2_rd_rsp,
    .tma_smem_wr_valid,
    .tma_smem_wr_ready,
    .tma_smem_wr_row,
    .tma_smem_wr_data,
    .tma_smem_wr_tag,
    .tma_smem_wr_ack_valid,
    .tma_smem_wr_ack_tag,
    .tma_complete_tx_valid,
    .tma_complete_tx,
    .tma_pending_lines_o(tma_pending_lines),
    .tma_bar_slot_busy_o(tma_bar_slot_busy),
    .tma_drained_o(tma_drained)
  );

  openbpu4_smem_fabric #(.ENABLE_IDX(HasIndexer)) u_smem_fabric (
    .idx_smem_rd_req_valid, .idx_smem_rd_req_ready, .idx_smem_rd_req,
    .idx_smem_rd_rsp_valid, .idx_smem_rd_rsp, .idx_smem_wr_valid, .idx_smem_wr_ready,
    .idx_smem_wr, .idx_smem_wr_ack_valid, .idx_store_o,
    .clk,
    .rst_n(rst_n && !abort_i),
    .tc_smem_rd_req_valid,
    .tc_smem_rd_req_ready,
    .tc_smem_rd_req,
    .tc_smem_rd_rsp_valid,
    .tc_smem_rd_rsp_ready,
    .tc_smem_rd_rsp,
    .tma_smem_wr_valid,
    .tma_smem_wr_ready,
    .tma_smem_wr_row,
    .tma_smem_wr_data,
    .tma_smem_wr_tag,
    .tma_smem_wr_ack_valid,
    .tma_smem_wr_ack_tag,
    .lsu_smem_req_valid,
    .lsu_smem_req_ready,
    .lsu_smem_req,
    .lsu_smem_rsp_valid,
    .lsu_smem_rsp_ready,
    .lsu_smem_rsp,
    .smem_lsu_wr_drained_o(smem_lsu_wr_drained),
    .smem_drained_o(smem_drained)
  );

  openbpu4_tensor #(.ENABLE_K32(ENABLE_K32), .ENABLE_DIRECT(ENABLE_DIRECT), .ENABLE_VEC(ENABLE_VEC), .DOT_P(DOT_P), .ENABLE_IDX(ENABLE_IDX)) u_tensor (
    .idx_fp4_beat_valid, .idx_fp4_beat_ready, .idx_fp4_beat, .idx_fp4_rsp_valid, .idx_fp4_rsp,
    .dot_empty_o(dot_empty), .vec_flags,
    .clk,
    .rst_n(rst_n && !abort_i),
    .cta_clear,
    .mma_cmd_valid,
    .mma_cmd_ready,
    .mma_cmd,
    .mma_admit_fire,
    .mma_admit_wid,
    .mma_admit_rec,
    .engine_done_mask,
    .mma_any_live,
    .win_qry_rg,
    .win_qry_col,
    .win_qry_is_ld16,
    .mma_live_rd_overlap,
    .mma_live_wr_overlap,
    .tc_smem_rd_req_valid,
    .tc_smem_rd_req_ready,
    .tc_smem_rd_req,
    .tc_smem_rd_rsp_valid,
    .tc_smem_rd_rsp_ready,
    .tc_smem_rd_rsp,
    .mma_valid_set_en,
    .mma_valid_d_rg,
    .mma_valid_d_col,
    .mma_valid_n_code,
    .valid_map_o(valid_map),
    .same_word_defer_o(same_word_defer),
    .vec_cmd_valid, .vec_cmd_ready, .vec_cmd, .vec_hazard, .vec_busy, .vec_done,
    .vec_active, .vec_slot_live, .vec_slot_wid,
    .win_cmd_valid,
    .win_cmd_ready,
    .win_cmd,
    .win_active_o(win_active),
    .win_freg_wr_valid,
    .win_freg_wr_ready,
    .win_freg_wr,
    .win_freg_rd_req_valid,
    .win_freg_rd_req,
    .win_freg_rd_rsp_data,
    .async_ireg_wr_valid,
    .async_ireg_wr_ready,
    .async_ireg_wr,
    .win_freg_busy_o,
    .win_ireg_busy_o,
    .wide_beat_o(wide_beat),
    .fp4_beat_o(fp4_beat),
    .d_ack_count_o(d_ack_count),
    .tmem_drained_o(tmem_drained),
    .win_drained_o(win_drained)
  );

  // A held SIMT offer survives a pause. Do not start the AMO flush while
  // that offer is waiting to enter the router, even before probe ownership.
  assign memory_idle_o = smem_drained && tma_drained && !memory_pending &&
                         (!HasIndexer || (!(|idx_present) && !idx_pending && idx_drained));
  assign tma_store_o = tma_smem_wr_valid && tma_smem_wr_ready;
  assign engines_idle_o = {win_drained && vec_slot_live == 0, bar_drained, tma_drained,
                           !mma_any_live && !commit_any_live};
  // The live barrier request remains part of ordinary engine status and
  // CTA drain. At program exit SIMT has no pending Router transaction.
  wire other_idle = engines_idle_o[3] && (&engines_idle_o[1:0]) &&
                    tmem_drained && smem_drained && dot_empty &&
                    (!HasIndexer || (!idx_pending && idx_drained));
  assign async_idle_o = other_idle && bar_drained;
  assign exit_idle_o = other_idle && bar_quiet;
  always_comb begin
    events_o = '0;
    events_o.cta_releases = 32'(cta_clear);
    events_o.tma_commands = 32'(tma_issue_req_valid && tma_issue_req_ready);
    events_o.tma_bursts = 32'(tma_l2_rd_req_valid && tma_l2_rd_req_ready);
    events_o.tma_lines = 32'(tma_smem_wr_valid && tma_smem_wr_ready);
    events_o.mma_commands = 32'(mma_admit_fire);
    events_o.wide_beats = 32'(wide_beat);
    events_o.fp4_beats = 32'(fp4_beat);
    events_o.d_words = 32'(d_ack_count);
    events_o.barrier_flips = $countones(phase_flip);
    events_o.commits = 32'(commit_req_valid && commit_req_ready);
    if (bar_router_req_valid && bar_router_rsp.legal) begin
      if (bar_router_req.op == 2) events_o.expected_bytes = {8'b0, bar_router_req.arg};
      events_o.phase_tests = 32'(bar_router_req.op == 3);
      events_o.phase_waits = 32'(bar_router_req.op == 4);
    end
    events_o.smem_fences = 32'(smem_fence_fire);
    events_o.gmem_fences = 32'(l1d_fence_req_valid && l1d_fence_req_ready);
    events_o.tma_mma_cycles = 32'(!tma_drained && mma_any_live);
    events_o.mma_window_cycles = 32'(mma_any_live && win_active.busy);
  end
`ifndef SYNTHESIS
  if (HasIndexer) begin : gen_abort_checks
    assert property (@(posedge clk) disable iff (!platform_rst_n || launch_clear_i)
      abort_i |-> !(idx_probe_req || idx_start_valid || idx_probe_abort ||
                    idx_step1_reject || (|rsp_valid)));
    assert property (@(posedge clk) disable iff (!platform_rst_n || launch_clear_i)
      abort_i |=> idx_locked == '0);
  end
  // Optional replay checks count commands at the window input, separately
  // from the register writes and the MMA overlap counters.
  int unsigned expected_ld, expected_st, loads_q, stores_q;
  logic check_ld, check_st;
  initial begin
    check_ld = $value$plusargs("expect-ld16=%d", expected_ld);
    check_st = $value$plusargs("expect-st16=%d", expected_st);
  end
  always_ff @(posedge clk) begin
    if (rst_n && cta_clear) begin
      if (check_ld) assert (loads_q == expected_ld);
      if (check_st) assert (stores_q == expected_st);
    end
    if (!rst_n || cta_clear) begin
      loads_q <= 0;
      stores_q <= 0;
    end else if (cta_active_i && win_cmd_valid && win_cmd_ready) begin
      if (win_cmd.op == 2'd0) loads_q <= loads_q + 1;
      if (win_cmd.op == 2'd1) stores_q <= stores_q + 1;
    end
  end
`endif
endmodule
