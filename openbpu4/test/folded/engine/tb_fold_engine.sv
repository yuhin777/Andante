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
  // Saturate every available native slot, including group start and
  // the first edge after done. Tag both rows with distinct exact C values.
  wire owned;
  wire fire = rst_n && !clear_i && !owned;
  wire [1:0][31:0] data;
  logic [4:0] valid_q;
  logic [4:0][1:0][31:0] expect_q;
  logic [7:0] sequence_q;
  cim_beat_t beat;
  assign beat.a = {{64{4'ha}},{64{4'h2}}};
  assign beat.b = {64{4'h2}};
  assign beat.sa = {4{8'd127}};
  assign beat.sb = {2{8'd127}};
  // +/-[64,128) + (+/-64) = +/-[128,192).
  assign beat.c = {{16'hc280,sequence_q,8'd0},{16'h4280,sequence_q,8'd0}};
  always_ff @(posedge clk) begin
    if (!rst_n || clear_i) begin
      valid_q <= '0;
      sequence_q <= '0;
    end else begin
      assert (!group_start || fire);
      assert (!group_done || owned);
      if (valid_q[4]) assert (data == expect_q[4]);
      valid_q <= {valid_q[3:0],fire};
      if (fire) sequence_q <= sequence_q + 8'd1;
      expect_q <= {expect_q[3:0],16'hc300,1'b0,sequence_q,7'd0,
                   16'h4300,1'b0,sequence_q,7'd0};
    end
  end

  openbpu4_fold_engine dut (
    .native_i(fire), .native_beat_i(beat), .native_data_o(data), .fp4_owned_o(owned),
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
      assert (dut.scorer.g_lane[s/2].unit.g_slice[s%2].slice.write_i == (q_wr && q_slice == 2'(s)));
  end
  always_ff @(posedge clk) if (rst_n && !clear_i && rd_valid_o)
    assert (rd.burst_tag == 0);
endmodule
