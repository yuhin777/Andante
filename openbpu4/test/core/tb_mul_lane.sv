// Full-width reference checks signedness, the two-bit middle carry, and hold.
module tb_mul_lane;
  logic clk = 0, mul_start_i = 0;
  logic [63:0] a_i, b_i, mul_result_o;
  logic [31:0] instr_i;
  always #1 clk = !clk;
  openbpu4_int_lane dut (
    .clk, .mul_start_i, .a_i, .b_i, .instr_i, .mask_i('0), .words_i('0),
    .result_o(), .take_o(), .mul_result_o
  );
  localparam logic [63:0] Edges [8] = '{
    '0, '1, 64'd1, 64'h8000_0000_0000_0000, 64'h7fff_ffff_ffff_ffff,
    64'hffff_ffff_0000_0001, 64'h0000_0000_ffff_ffff, 64'h0000_0000_8000_0000
  };
  initial begin
    logic signed [64:0] lhs, rhs;
    logic signed [129:0] product;
    logic [63:0] want;
    for (int i = 0; i < 10064; ++i) begin
      for (int mode = 0; mode < 5; ++mode) begin
        a_i = i < 64 ? Edges[i[5:3]] : {$urandom, $urandom};
        b_i = i < 64 ? Edges[i[2:0]] : {$urandom, $urandom};
        instr_i = {7'd1, 10'd0, 1'b0, mode[1:0], 5'd7, mode == 4 ? 7'h3b : 7'h33};
        lhs = $signed({mode != 3 && a_i[63], a_i});
        rhs = $signed({mode == 1 && b_i[63], b_i});
        product = lhs * rhs;
        want = mode == 4 ? {{32{product[31]}}, product[31:0]} :
               mode == 0 ? product[63:0] : product[127:64];
        mul_start_i = 1;
        @(negedge clk);
        assert (mul_result_o == want) else $fatal(1, "mode=%d a=%h b=%h", mode, a_i, b_i);
        mul_start_i = 0;
        a_i = ~a_i;
        b_i = ~b_i;
        instr_i = '0;
        @(negedge clk);
        assert (mul_result_o == want);
      end
    end
    $display("PASS MUL/MULH/MULHSU/MULHU/MULW reference and hold");
    $finish;
  end
endmodule
