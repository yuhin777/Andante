// Export pre-edge issue and ordering events without changing the datapath.
module tb_select (
  input  logic clk, rst_n, clear_i, start_i, k2048_i, two_rows_i, finish_i,
  input  logic rank_valid_i, rank_row_i,
  input  logic [18:0] rank_id_i,
  input  logic [31:0] rank_i,
  output logic clearing_o, word_valid_o, word_last_o,
  output logic [31:0] word_o,
  input  logic word_ready_i,
  output logic available, pop, pop_row, accepted, order_start, order_row,
  output logic [18:0] pop_id
);
  openbpu4_stream_select dut (.*);
  assign available = dut.available;
  assign pop = dut.pop;
  assign accepted = dut.accepted;
  assign pop_row = dut.head_q[51];
  assign pop_id = dut.head_q[18:0];
  assign order_start = dut.order_start;
  assign order_row = dut.row_q;
endmodule
