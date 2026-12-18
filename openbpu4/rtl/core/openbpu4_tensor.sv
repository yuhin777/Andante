module openbpu4_tensor
  import openbpu4_pkg::*;
  import openbpu4_tensor_pkg::*;
#(
  parameter int unsigned DOT_P = 4,
  parameter bit SHARE_FP4 = 1'b0,
  parameter bit ENABLE_K32 = 1'b0,
  parameter bit ENABLE_DIRECT = 1'b0,
  parameter bit ENABLE_VEC = 1'b0
) (
  input logic clk,
  input logic rst_n,
  input logic cta_clear,
  input logic mma_cmd_valid,
  output logic mma_cmd_ready,
  input mma_cmd_t mma_cmd,
  output logic mma_admit_fire,
  output logic [2:0] mma_admit_wid,
  output logic [1:0] mma_admit_rec,
  output logic [3:0] engine_done_mask,
  output logic mma_any_live,
  input logic [1:0] win_qry_rg,
  input logic [8:0] win_qry_col,
  input logic win_qry_is_ld16,
  output logic mma_live_rd_overlap,
  output logic mma_live_wr_overlap,
  output logic tc_smem_rd_req_valid,
  input logic tc_smem_rd_req_ready,
  output tc_smem_rd_req_t tc_smem_rd_req,
  input logic tc_smem_rd_rsp_valid,
  output logic tc_smem_rd_rsp_ready,
  input tc_smem_rd_rsp_t tc_smem_rd_rsp,
  input logic mma_valid_set_en,
  input logic [1:0] mma_valid_d_rg,
  input logic [8:0] mma_valid_d_col,
  input logic [1:0] mma_valid_n_code,
  output logic [3:0][511:0] valid_map_o,
  output logic [15:0] same_word_defer_o,
  input logic vec_cmd_valid,
  output logic vec_cmd_ready, vec_hazard, vec_busy, vec_done,
  input vec_cmd_t vec_cmd,
  output vec_cmd_t vec_active,
  output logic [4:0] vec_flags,
  output logic [1:0] vec_slot_live,
  output logic [1:0][2:0] vec_slot_wid,
  input logic win_cmd_valid,
  output logic win_cmd_ready,
  input win_cmd_t win_cmd,
  output win_active_t win_active_o,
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
  output logic dot_empty_o,
  output logic wide_beat_o,
  input logic fp4_owned_i,
  output cim_beat_t cim_beat_o,
  input logic [1:0][31:0] cim_data_i,
  output logic fp4_beat_o,
  output logic [4:0] d_ack_count_o,
  output logic tmem_drained_o,
  output logic win_drained_o
);
  logic [15:0] tc_d_wr_req_valid;
  logic [15:0] tc_d_wr_req_ready;
  tc_d_wr_req_t [15:0] tc_d_wr_req;
  logic [15:0] tc_d_wr_ack_valid;
  logic [15:0] tc_d_wr_ack_ready;
  tc_d_wr_ack_t [15:0] tc_d_wr_ack;
  logic [15:0] tc_c_rd_req_valid;
  logic [15:0] tc_c_rd_req_ready;
  tc_c_rd_req_t [15:0] tc_c_rd_req;
  logic [15:0] tc_c_rd_rsp_valid;
  logic [15:0] tc_c_rd_rsp_ready;
  tc_c_rd_rsp_t [15:0] tc_c_rd_rsp;
  logic [15:0] tc_scale_rd_req_valid;
  logic [15:0] tc_scale_rd_req_ready;
  tc_scale_rd_req_t [15:0] tc_scale_rd_req;
  logic [15:0] tc_scale_rd_rsp_valid;
  logic [15:0] tc_scale_rd_rsp_ready;
  tc_scale_rd_rsp_t [15:0] tc_scale_rd_rsp;
  logic [15:0] tc_a_rd_req_valid;
  logic [15:0] tc_a_rd_req_ready;
  tc_a_rd_req_t [15:0] tc_a_rd_req;
  logic [15:0] tc_a_rd_rsp_valid;
  logic [15:0] tc_a_rd_rsp_ready;
  tc_a_rd_rsp_t [15:0] tc_a_rd_rsp;
  logic [15:0] win_rd_req_valid;
  logic [15:0] win_rd_req_ready;
  win_rd_req_t [15:0] win_rd_req;
  logic [15:0] win_rd_rsp_valid;
  logic [15:0] win_rd_rsp_ready;
  win_rd_rsp_t [15:0] win_rd_rsp;
  logic [15:0] win_wr_req_valid;
  logic [15:0] win_wr_req_ready;
  win_wr_req_t [15:0] win_wr_req;
  logic [15:0] win_wr_ack_valid;
  logic [15:0] win_wr_ack_ready;
  win_wr_ack_t [15:0] win_wr_ack;
  logic win_st16_valid_set_en;
  logic [1:0] win_st16_rg;
  logic [8:0] win_st16_base;
  logic [1:0] win_dep_rg_o;
  logic [8:0] win_dep_col_lo_o;
  logic [8:0] win_dep_col_hi_o;
  logic win_dep_is_st16_o;
  logic win_dep_ok_i;
  logic k32_beat_valid, k32_beat_ready, block_short;
  logic wide_beat_valid;
  logic wide_beat_ready;
  logic [274+288*DOT_P-1:0] wide_beat;
  logic fp4_beat_valid;
  logic fp4_beat_ready;
  logic [289+304*DOT_P-1:0] fp4_beat;
  logic d_slice_valid;
  logic d_slice_ready;
  d_slice_req_t d_slice;
  logic scalar_win_ready, scalar_win_drained;
  logic mma_rd_valid, mma_rd_ready, vec_rd_valid, vec_rd_ready, vec_ready;
  tc_smem_rd_req_t mma_rd, vec_rd;
  logic [15:0] scalar_rd_v, scalar_wr_v, vector_rd_v, vector_wr_v;
  win_rd_req_t [15:0] scalar_rd, vector_rd;
  win_wr_req_t [15:0] scalar_wr, vector_wr;
  logic rr_vec_q, held_q, owner_q, return_vec_q;
  wire select_vec = held_q ? owner_q : vec_rd_valid && (!mma_rd_valid || rr_vec_q);
  assign tc_smem_rd_req_valid = mma_rd_valid || vec_rd_valid;
  assign tc_smem_rd_req = select_vec ? vec_rd : mma_rd;
  assign mma_rd_ready = !select_vec && tc_smem_rd_req_ready;
  assign vec_rd_ready = select_vec && tc_smem_rd_req_ready;
  assign tc_smem_rd_rsp_ready = 1'b1;
  // Hold the selected offer through denial. The g+1 return follows the
  // previous grant, independently of the winner for this clock.
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      held_q <= 1'b0;
      owner_q <= 1'b0;
      rr_vec_q <= 1'b0;
      return_vec_q <= 1'b0;
    end else begin
      held_q <= tc_smem_rd_req_valid && !tc_smem_rd_req_ready;
      owner_q <= select_vec;
      if (tc_smem_rd_req_valid && tc_smem_rd_req_ready) begin
        rr_vec_q <= !select_vec;
        return_vec_q <= select_vec;
      end
    end
  end

  // One common window port. The owner cannot change with replies outstanding.
  assign win_cmd_ready = scalar_win_ready && !vec_busy;
  // Admission uses registered occupancy only. Feeding the fault-qualified
  // leaf ready back into arbitration would make cluster idle depend on abort.
  assign vec_cmd_ready = ENABLE_VEC && scalar_win_ready && !vec_busy;
  assign win_drained_o = scalar_win_drained && !vec_busy;
  assign win_rd_req_valid = vec_busy ? vector_rd_v : scalar_rd_v;
  assign win_wr_req_valid = vec_busy ? vector_wr_v : scalar_wr_v;
  assign win_rd_req = vec_busy ? vector_rd : scalar_rd;
  assign win_wr_req = vec_busy ? vector_wr : scalar_wr;
  assign win_rd_rsp_ready = '1;
  assign win_wr_ack_ready = '1;
  logic vec_settled;
  if (ENABLE_VEC) begin : g_vector
    openbpu4_vec #(.FIXED_TMEM_ACK(1'b1)) vector (
      .clk, .rst_n, .cta_clear, .vec_cmd_valid, .vec_cmd_ready(vec_ready), .vec_cmd,
      .busy_o(vec_busy), .done_o(vec_done), .settled_o(vec_settled), .active_o(vec_active), .flags_o(vec_flags),
      .slot_live_o(vec_slot_live), .slot_wid_o(vec_slot_wid),
      .tc_smem_rd_intent_o(vec_rd_valid), .tc_smem_rd_req_valid(),
      .tc_smem_rd_req_ready(vec_rd_ready),
      .tc_smem_rd_req(vec_rd), .tc_smem_rd_rsp_valid(tc_smem_rd_rsp_valid && return_vec_q),
      .tc_smem_rd_rsp_ready(), .tc_smem_rd_rsp,
      .win_rd_req_valid(vector_rd_v), .win_rd_req_ready, .win_rd_req(vector_rd),
      .win_rd_rsp_valid(win_rd_rsp_valid & {16{vec_busy}}), .win_rd_rsp_ready(), .win_rd_rsp,
      .win_wr_req_valid(vector_wr_v), .win_wr_req_ready, .win_wr_req(vector_wr),
      .win_wr_ack_valid(win_wr_ack_valid & {16{vec_busy}}), .win_wr_ack_ready(), .win_wr_ack
    );
  end else begin : g_no_vector
    assign {vec_ready,vec_busy,vec_done,vec_settled,vec_active,vec_flags,vec_slot_live,vec_slot_wid,
            vec_rd_valid,vec_rd,vector_rd_v,vector_rd,vector_wr_v,vector_wr} = '0;
  end

  openbpu4_tc_mma_engine #(.DOT_P(DOT_P), .ENABLE_DIRECT(ENABLE_DIRECT)) engine (
    .fp4_owned_i(SHARE_FP4 && fp4_owned_i),
    .tc_smem_rd_req_valid(mma_rd_valid), .tc_smem_rd_req_ready(mma_rd_ready),
    .tc_smem_rd_req(mma_rd), .tc_smem_rd_rsp_valid(tc_smem_rd_rsp_valid && !return_vec_q),
    .tc_smem_rd_rsp_ready(), .dot_empty_i(dot_empty_o),
    .win_dep_rg_i(win_dep_rg_o),
    .win_dep_col_lo_i(win_dep_col_lo_o),
    .win_dep_col_hi_i(win_dep_col_hi_o),
    .win_dep_is_st16_i(win_dep_is_st16_o),
    .win_dep_ok_o(win_dep_ok_i),
    .*
  );
  // The ordering below the tag is identical to cim_beat_t for DOT_P=2.
  assign cim_beat_o = SHARE_FP4 ? cim_beat_t'(fp4_beat) : '0;
  openbpu4_tc_dot_array #(.DOT_P(DOT_P), .ENABLE_K32(ENABLE_K32), .SHARE_FP4(SHARE_FP4)) dots (
    .empty_o(dot_empty_o), .*
  );
  openbpu4_tmem_window window (
    .win_cmd_ready(scalar_win_ready),
    .win_rd_req_valid(scalar_rd_v), .win_rd_req(scalar_rd),
    .win_rd_rsp_valid(win_rd_rsp_valid & {16{!vec_busy}}), .win_rd_rsp_ready(),
    .win_wr_req_valid(scalar_wr_v), .win_wr_req(scalar_wr),
    .win_wr_ack_valid(win_wr_ack_valid & {16{!vec_busy}}), .win_wr_ack_ready(),
    .valid_map_i(valid_map_o), .drained_o(scalar_win_drained), .*
  );
  // No response stalls. The valid map has the same synchronous clear
  // as Vector, so abort cannot publish a settled command.
  openbpu4_tmem_fabric #(.ENABLE_TEST_STALLS(1'b0)) tmem (
    .vec_done(vec_settled), .drained_o(tmem_drained_o), .*
  );
`ifndef SYNTHESIS
  // Check the fixed return promise bank by bank, including ownership
  // changes and split grants. No delayed grant survives a clear.
  logic [2:0][15:0] granted_q;
  win_wr_ack_t [2:0][15:0] granted_tag_q;
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) granted_q <= '0;
    else begin
      assert (win_wr_ack_valid == granted_q[2]);
      granted_q <= {granted_q[1:0], win_wr_req_valid & win_wr_req_ready};
      for (int b = 0; b < 16; b++) begin
        if (granted_q[2][b]) assert (win_wr_ack[b] == granted_tag_q[2][b]);
        granted_tag_q[0][b] <= win_wr_req[b].tag;
      end
      granted_tag_q[2:1] <= granted_tag_q[1:0];
    end
  end
  assert property (@(posedge clk) disable iff (!rst_n)
      vec_cmd_valid |-> vec_cmd_ready && vec_ready && !vec_hazard && !win_cmd_valid);
  assert property (@(posedge clk) disable iff (!rst_n)
      vec_busy |-> !win_active_o.busy && !win_cmd_valid);
  assert property (@(posedge clk) disable iff (!rst_n || cta_clear)
      tc_smem_rd_req_valid && !tc_smem_rd_req_ready |=>
      tc_smem_rd_req_valid && $stable(tc_smem_rd_req));
  assert property (@(posedge clk) disable iff (!rst_n)
      cta_clear |-> (!mma_any_live && dot_empty_o && !d_slice_valid &&
                     !wide_beat_valid && !fp4_beat_valid && !k32_beat_valid &&
                     tmem_drained_o && win_drained_o));
  assert property (@(posedge clk) disable iff (!rst_n)
      !mma_any_live |-> dot_empty_o);
`endif
endmodule
