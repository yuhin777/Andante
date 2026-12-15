// Flatten L2 payloads and expose passive pre-edge checks.
module tb_fold_engine import openbpu4_pkg::*; (
  input logic clk, rst_n, clear_i, start_i,
  input logic [511:0] desc_i, rsp_data,
  input logic rd_ready_i, rsp_valid_i, wr_ready_i, wr_retire_i,
  output logic busy_o, rd_valid_o, rsp_ready_o, wr_valid_o,
  output logic [63:0] rd_addr, wr_addr_o,
  output logic [511:0] wr_data_o,
  output logic fault_o, fault_row_o,
  output logic [18:0] fault_id_o,
  output logic [5:0] fault_head_o,
  output logic group_start, group_done, release_key, issue, live, merge,
  output logic rank_valid, rank_row,
  output logic [18:0] rank_id,
  output logic [31:0] rank_value,
  output logic q_wr, scale_wr, weight_wr,
  output logic [6:0] q_addr,
  output logic [1:0] q_slice,
  output logic [127:0] q_data,
  output logic [1:0] full_slots,
  output logic [4:0] pending
);
  idx_l2_rd_req_t rd;
  openbpu4_fold_engine dut (
    .clk, .rst_n, .clear_i, .start_i, .desc_i,
    .rd_valid_o, .rd_ready_i, .rd_o(rd),
    .rsp_valid_i, .rsp_ready_o, .rsp_i({3'b0, rsp_data, 1'b0}),
    .busy_o, .wr_valid_o, .wr_ready_i, .wr_addr_o, .wr_data_o, .wr_retire_i,
    .fault_o, .fault_row_o, .fault_id_o, .fault_head_o
  );
  assign rd_addr = {rd.line_addr, 6'b0};
  assign full_slots = dut.fetch.full_q;
  assign pending = dut.wr_pending_q;
  assign group_start = dut.group_start;
  assign group_done = dut.group_done;
  assign release_key = dut.release_key;
  assign issue = dut.issue;
  assign live = dut.live;
  assign merge = dut.select_merge;
  assign rank_valid = dut.rank_valid;
  assign rank_row = dut.rank_row;
  assign rank_id = dut.rank_id;
  assign rank_value = dut.rank;
  assign q_wr = dut.q_wr;
  assign scale_wr = dut.scale_wr;
  assign weight_wr = dut.weight_wr;
  assign q_addr = dut.q_addr;
  assign q_slice = dut.q_slice;
  assign q_data = dut.q_data;
  // A synchronous abort invalidates ownership but does not mask the
  // current programming beat between the fetcher and the selected bank.
  for (genvar s = 0; s < 4; s++) begin : check_write
    always_ff @(posedge clk) if (rst_n)
      assert (dut.scorer.g_slice[s].slice.write_i == (q_wr && q_slice == 2'(s)));
  end
  always_ff @(posedge clk) if (rst_n && !clear_i && rd_valid_o)
    assert (rd.burst_tag == 0);
endmodule
