// Export pre-edge issue and ordering events without changing the datapath.
module tb_select (
  input  logic clk, rst_n, clear_i, start_i, k2048_i, two_rows_i, finish_i,
  input  logic [1:0][20:0] bounds_i,
  input  logic rank_valid_i, rank_row_i,
  input  logic [19:0] rank_id_i,
  input  logic [31:0] rank_i,
  output logic clearing_o, word_valid_o, word_last_o,
  output logic [31:0] word_o,
  input  logic word_ready_i,
  output logic available, pop, pop_row, accepted, order_start, order_row,
  output logic [19:0] pop_id,
  output logic [31:0] pop_rank,
  output logic queued, present,
  output logic [1:0] order_reads, bank_reads,
  output logic [1:0][1:0] bank_writes,
  output logic [1:0][9:0] bank_addr
);
  openbpu4_stream_select dut (.*);
  assign available = dut.available;
  assign queued = dut.queued_q;
  assign present = dut.present_q;
  assign pop = dut.pop;
  assign accepted = dut.accepted;
  assign pop_row = dut.head_q[52];
  assign pop_rank = dut.head_q[51:20];
  assign pop_id = dut.head_q[19:0];
  assign order_start = dut.order_start;
  assign order_row = dut.row_q;
  assign order_reads = dut.order_ids.read_o;
  for (genvar b = 0; b < 2; b++) begin : g_ports
    assign bank_reads[b] = dut.heap.g_bank[b].read;
    assign bank_writes[b] = dut.heap.g_bank[b].write;
    assign bank_addr[b] = dut.heap.g_bank[b].addr;
  end
endmodule
