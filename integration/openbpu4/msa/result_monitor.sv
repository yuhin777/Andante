// Observe the LSU store admission into the data cache, before cache service.
module openbpu4_msa_lsu_monitor(
  input logic clk, rst, valid, ready,
  input logic [3:0] cmd,
  input logic [31:0] address,
  input logic [7:0] enables,
  input logic [63:0] data
);
  logic [63:0] cycle_q;
  bit enabled;
  initial enabled = $test$plusargs("msa_trace");
  always_ff @(posedge clk) begin
    if (rst) cycle_q <= '0;
    else begin
      cycle_q <= cycle_q + 64'd1;
      if (enabled && valid && ready && (cmd == 4'd1))
        $display("OB4_LSU_STORE cycle=%0d addr=%08x mask=%02x data=%016x",
                 cycle_q, address, enables, data);
    end
  end
endmodule

bind L1D_Cache_simplebus openbpu4_msa_lsu_monitor msa_lsu_monitor (
  .clk(clock), .rst(reset),
  .valid(io_in_req_valid), .ready(io_in_req_ready),
  .cmd(io_in_req_bits_cmd), .address(io_in_req_bits_addr),
  .enables(io_in_req_bits_wmask), .data(io_in_req_bits_wdata)
);

module openbpu4_msa_command_monitor (
  input logic clk, rst_n, valid, ready,
  input logic [31:0] flags, a, b, d, scale_a, scale_b
);
  logic [63:0] cycle_q;
  bit enabled;
  initial enabled = $test$plusargs("msa_trace");
  always_ff @(posedge clk) begin
    if (!rst_n) cycle_q <= '0;
    else begin
      cycle_q <= cycle_q + 64'd1;
      if (enabled && valid && ready)
        $display("OB4_MSA_CMD cycle=%0d flags=%0h a=%0d b=%0d d=%0d sa=%0d sb=%0d",
                 cycle_q, flags, a, b, d, scale_a, scale_b);
    end
  end
endmodule

bind vbw_subsystem_top openbpu4_msa_command_monitor msa_command_monitor (
  .clk, .rst_n, .valid(cmd_req_valid), .ready(cmd_req_ready), .flags(cmd_flags),
  .a(cmd_a), .b(cmd_b), .d(cmd_d), .scale_a(cmd_scale_a), .scale_b(cmd_scale_b)
);
