// Passive probes at scheduled pipeline boundaries.
module tb_score (
  input logic clk, rst_n, clear_i, q_wr_i, scale_wr_i, weight_wr_i, start_i, h64_i,
  input logic [6:0] q_addr_i,
  input logic [1:0] q_slice_i,
  input logic [127:0] q_data_i,
  input logic [14:0] group_i,
  input logic [1:0][19:0] bounds_i,
  input logic [511:0] key_data_i,
  output logic key_rd_o,
  output logic [4:0] key_line_o,
  output logic release_o, rank_valid_o, rank_row_o,
  output logic [18:0] rank_id_o,
  output logic [31:0] rank_o,
  output logic done_o, fault_o, fault_row_o,
  output logic [18:0] fault_id_o,
  output logic [5:0] fault_head_o,
  output logic issue_o, live_o,
  output logic [6:0] addr,
  output logic [3:0] q_rd,
  output logic meta_rd,
  output logic partial_live, low_live, high_live, mf_live, add_live,
  output logic [7:0][15:0] partial,
  output logic [3:0] active,
  output logic [31:0] low_dot, high_dot, mf, add
);
  openbpu4_fold_score dut (
    .native_i(1'b0), .native_beat_i('0), .native_data_o(), .chain_o(), .scan_i(1'b1), .*
  );
  assign addr = dut.issue_addr;
  assign meta_rd = dut.meta_rd;
  for (genvar s = 0; s < 4; s++)
    assign q_rd[s] = dut.g_lane[s/2].unit.g_slice[s%2].slice.read_i;
  assign partial_live = dut.owner_q[7].live;
  assign active = dut.active;
  for (genvar i = 0; i < 8; i++)
    assign partial[i] = 16'($signed(dut.partial[i]));
  assign low_live = dut.owner_q[11].live;
  assign high_live = dut.owner_q[19].live;
  assign low_dot = dut.low_dot;
  assign high_dot = dut.high_dot;
  assign mf_live = dut.mf.live;
  assign mf = dut.mf_q;
  assign add_live = dut.wb.owner.live;
  assign add = dut.add_q;
endmodule
