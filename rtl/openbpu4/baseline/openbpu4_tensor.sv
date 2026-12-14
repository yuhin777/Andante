module openbpu4_tensor
  import openbpu4_pkg::*;
  import openbpu4_tensor_pkg::*;
#(
  parameter int unsigned DOT_P = 4,
  parameter bit ENABLE_K32 = 1'b0,
  parameter bit ENABLE_DIRECT = 1'b0,
  parameter bit ENABLE_IDX = 1'b0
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
  input logic idx_fp4_beat_valid,
  output logic idx_fp4_beat_ready,
  input logic [289+304*DOT_P-1:0] idx_fp4_beat,
  output logic idx_fp4_rsp_valid,
  output logic [17+32*DOT_P-1:0] idx_fp4_rsp,
  output logic dot_empty_o,
  output logic wide_beat_o,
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
  logic native_empty;

  openbpu4_tc_mma_engine #(.DOT_P(DOT_P), .ENABLE_DIRECT(ENABLE_DIRECT)) engine (
    .dot_empty_i(native_empty),
    .win_dep_rg_i(win_dep_rg_o),
    .win_dep_col_lo_i(win_dep_col_lo_o),
    .win_dep_col_hi_i(win_dep_col_hi_o),
    .win_dep_is_st16_i(win_dep_is_st16_o),
    .win_dep_ok_o(win_dep_ok_i),
    .*
  );
  openbpu4_tc_dot_array #(.DOT_P(DOT_P), .ENABLE_K32(ENABLE_K32), .ENABLE_IDX(ENABLE_IDX)) dots (
    .native_empty_o(native_empty), .empty_o(dot_empty_o), .*
  );
  openbpu4_tmem_window window (
    .valid_map_i(valid_map_o), .drained_o(win_drained_o), .*
  );
  openbpu4_tmem_fabric tmem (.drained_o(tmem_drained_o), .*);
`ifndef SYNTHESIS
  assert property (@(posedge clk) disable iff (!rst_n)
      cta_clear |-> (!mma_any_live && dot_empty_o && !d_slice_valid &&
                     !wide_beat_valid && !fp4_beat_valid && !k32_beat_valid &&
                     tmem_drained_o && win_drained_o));
  assert property (@(posedge clk) disable iff (!rst_n)
      !mma_any_live |-> native_empty);
`endif
endmodule
