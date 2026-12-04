// Drive the FP32 FADD close path elaborated inside NutCore. The input producer
// may change its rounding mode and inversion after the transaction transfers.
`ifndef OB4_CLOSE_PATH
`define OB4_CLOSE_PATH ClosePath_128
`endif
`default_nettype none
module tb_close_path_stall;
  bit clock;
  always #5 clock = !clock;
  logic reset, io_flush, io_in_ready, io_in_valid, io_out_ready, io_out_valid;
  logic io_in_bits_a_sign, io_in_bits_inv, io_in_bits_needShift;
  logic [7:0] io_in_bits_a_exp, io_in_bits_b_exp;
  logic [47:0] io_in_bits_a_sig, io_in_bits_b_sig;
  logic [2:0] io_in_bits_roundingMode;
  logic [31:0] io_out_bits_result;
  logic io_out_bits_near_path_of, io_out_bits_near_path_ix, io_out_bits_near_path_uf;
  `OB4_CLOSE_PATH dut (.*);

  task automatic check_stall(input logic [47:0] significand, input logic inv,
                             input logic [2:0] rm, next_rm, input logic [31:0] expected);
    io_in_bits_a_sig = significand;
    io_in_bits_inv = inv;
    io_in_bits_roundingMode = rm;
    io_in_valid = 1;
    @(posedge clock);
    if (!io_in_ready) $fatal(1, "close path failed to accept test input");
    @(negedge clock);
    io_in_valid = 0;
    if (!io_out_valid || io_out_bits_result !== expected)
      $fatal(1, "wrong result before input change: expected %h got %h", expected, io_out_bits_result);
    io_in_bits_inv = !inv;
    io_in_bits_roundingMode = next_rm;
    repeat (3) begin
      @(negedge clock);
      if (!io_out_valid || io_out_bits_result !== expected)
        $fatal(1, "held result changed: rm=%d next_rm=%d expected %h got %h",
               rm, next_rm, expected, io_out_bits_result);
    end
    io_out_ready = 1;
    @(negedge clock);
    io_out_ready = 0;
    if (io_out_valid) $fatal(1, "consumed result remained valid");
  endtask

  initial begin
    reset = 1;
    io_flush = 0;
    io_in_valid = 0;
    io_out_ready = 0;
    io_in_bits_a_sign = 0;
    io_in_bits_needShift = 0;
    io_in_bits_a_exp = 8'd127;
    io_in_bits_b_exp = 8'd127;
    io_in_bits_b_sig = 48'h8000_0000_0000;
    repeat (3) @(negedge clock);
    reset = 0;
    check_stall(48'h8000_0000_0000, 0, 2, 0, 32'h8000_0000); // 1 - 1, RDN
    check_stall(48'h8000_0000_0000, 0, 0, 2, 32'h0000_0000); // 1 - 1, RNE
    check_stall(48'hc000_0000_0000, 1, 0, 0, 32'hbf00_0000); // -(1.5 - 1)
    $display("PASS FP32 close path retained three results under backpressure");
    $finish;
  end
endmodule
`default_nettype wire
