// Observe pre-edge transfers. Keep requesting native FP4 on every free
// edge, including initial launch, a supply gap and the first drain edge.
module tb_stream import openbpu4_pkg::*; (
  input logic clk, rst_n, clear_i, start_i,
  input logic [511:0] desc_i, rsp_data,
  input logic [2:0] rsp_tag,
  input logic rd_ready_i, rsp_valid_i, wr_ready_i, wr_retire_i,
  output logic busy_o, rd_valid_o, rsp_ready_o, wr_valid_o, owned,
  output logic [63:0] rd_addr, wr_addr_o,
  output logic [2:0] rd_tag,
  output logic [511:0] wr_data_o,
  output logic fault_o, fault_row_o,
  output logic [18:0] fault_id_o,
  output logic [5:0] fault_head_o,
  output logic [2:0] query_write,
  output logic [6:0] query_addr,
  output logic [1:0] query_slice,
  output logic [127:0] query_data,
  output logic group_start, group_done, release_key, issue, live,
  output logic rank_valid, rank_row, queued, present, pop, accepted, order_start, clearing,
  output logic [4:0] pending_writes,
  output logic [18:0] rank_id,
  output logic [31:0] rank_value, word_data,
  output logic word_valid, word_ready, word_last
);
  idx_l2_rd_req_t rd;
  idx_l2_rd_rsp_t rsp;
  cim_beat_t beat;
  wire fire = rst_n && !clear_i && !owned;
  wire [1:0][31:0] data;
  logic [4:0] valid_q;
  logic [4:0][1:0][31:0] expect_q;
  logic [7:0] seq_q;
  assign beat.a = {{64{4'ha}},{64{4'h2}}};
  assign beat.b = {64{4'h2}};
  assign beat.sa = {4{8'd127}};
  assign beat.sb = {2{8'd127}};
  assign beat.c = {{16'hc280,seq_q,8'd0},{16'h4280,seq_q,8'd0}};
  always_ff @(posedge clk) begin
    if (!rst_n || clear_i) begin
      valid_q <= '0;
      seq_q <= '0;
    end else begin
      if (valid_q[4]) assert (data == expect_q[4]);
      valid_q <= {valid_q[3:0],fire};
      if (fire) seq_q <= seq_q + 8'd1;
      expect_q <= {expect_q[3:0],16'hc300,1'b0,seq_q,7'd0,16'h4300,1'b0,seq_q,7'd0};
    end
  end

  assign rsp = {rsp_tag, rsp_data, 1'b0};
  openbpu4_fold_engine dut (
    .native_i(fire), .native_beat_i(beat), .native_data_o(data), .fp4_owned_o(owned),
    .rd_o(rd), .rsp_i(rsp), .*
  );
  assign rd_addr = {rd.line_addr,6'b0};
  assign rd_tag = rd.burst_tag;
  assign query_write = {dut.weight_wr,dut.scale_wr,dut.q_wr};
  assign query_addr = dut.q_addr;
  assign query_slice = dut.q_slice;
  assign query_data = dut.q_data;
  assign group_start = dut.group_start;
  assign group_done = dut.group_done;
  assign release_key = dut.release_key;
  assign issue = dut.issue;
  assign live = dut.live;
  assign rank_valid = dut.rank_valid;
  assign rank_row = dut.rank_row;
  assign rank_id = dut.rank_id;
  assign rank_value = dut.rank;
  assign queued = dut.selector.queued_q;
  assign present = dut.selector.present_q;
  assign pop = dut.selector.pop;
  assign accepted = dut.selector.accepted;
  assign order_start = dut.selector.order_start;
  assign clearing = dut.clearing;
  assign word_valid = dut.word_valid;
  assign word_ready = dut.word_ready;
  assign word_data = dut.word_data;
  assign word_last = dut.word_last;
  assign pending_writes = dut.wr_pending_q;
endmodule
