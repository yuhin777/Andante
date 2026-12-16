// Local projection of gen_folded. Keep the descriptor internal. External ownership
// remains with the router, SMEM fabric, launch controller and shared L2.
module openbpu4_fold_boundary import openbpu4_pkg::*; (
  input logic clk, rst_n, abort_i, start_i, probe_i, reject_i,
  input logic [10:0] rows_i,
  input logic [63:0] ddr_bytes_i,
  output logic [9:0] next_o,
  output logic complete_o, done_o, ok_o,
  output logic smem_intent_o,
  input logic smem_ready_i, smem_rsp_valid_i,
  input logic [1023:0] smem_rsp_i,
  output logic [8:0] active_tile_o,
  output logic busy_o, rd_valid_o,
  input logic rd_ready_i,
  output idx_l2_rd_req_t rd_o,
  input logic rsp_valid_i,
  output logic rsp_ready_o,
  input idx_l2_rd_rsp_t rsp_i,
  output logic wr_valid_o,
  input logic wr_ready_i, wr_retire_i,
  output logic [63:0] wr_addr_o,
  output logic [511:0] wr_data_o,
  output logic fault_o, fault_row_o,
  output logic [18:0] fault_id_o,
  output logic [5:0] fault_head_o
);
  logic [511:0] descriptor;
  openbpu4_fold_ctrl #(.NUM_CORES(2), .HART_ID(0)) ctrl (
    .clk, .rst_n, .abort_i, .rows_i, .ddr_bytes_i, .next_o, .complete_o,
    .probe_i, .start_i, .reject_i, .done_o, .ok_o, .smem_intent_o, .smem_valid_o(),
    .smem_ready_i, .smem_rsp_valid_i, .smem_rsp_i, .desc_o(descriptor), .active_tile_o
  );
  openbpu4_fold_engine engine (
    .clk, .rst_n, .clear_i(abort_i), .start_i, .desc_i(descriptor), .busy_o,
    .rd_valid_o, .rd_ready_i, .rd_o, .rsp_valid_i, .rsp_ready_o, .rsp_i,
    .wr_valid_o, .wr_ready_i, .wr_retire_i, .wr_addr_o, .wr_data_o,
    .fault_o, .fault_row_o, .fault_id_o, .fault_head_o
  );
endmodule
