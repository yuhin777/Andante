// Eight restoring dividers run in lockstep. The zero-divisor quotient is
// all ones. Two's-complement magnitude arithmetic also covers MIN / -1.
module openbpu4_divider (
  input logic clk, rst_n, start_i, accept_i, word_i, signed_i, rem_i,
  input logic [7:0][63:0] a_i, b_i,
  output logic busy_o, done_o,
  output logic [7:0][63:0] result_o
);
  logic [6:0] steps_q;
  logic rem_q, word_q;
  assign busy_o = steps_q != 7'd0;
  assign done_o = steps_q == 7'd1;
  always_ff @(posedge clk) begin
    if (!rst_n) steps_q <= 7'd0;
    else if (start_i) begin
      steps_q <= 7'd64;
      rem_q <= rem_i;
      word_q <= word_i;
    end else if (done_o) begin
      // Hold done_o and result_o until WBU accepts the writeback.
      if (accept_i) steps_q <= 7'd0;
    end else if (busy_o) steps_q <= steps_q - 7'd1;
  end
  for (genvar i = 0; i < 8; ++i) begin : gen_div
    logic [63:0] quot_q, divisor_q, remainder_q;
    logic negative_q;
    wire [63:0] a = word_i ? {{32{signed_i && a_i[i][31]}}, a_i[i][31:0]} : a_i[i];
    wire [63:0] b = word_i ? {{32{signed_i && b_i[i][31]}}, b_i[i][31:0]} : b_i[i];
    wire [64:0] step = {remainder_q, quot_q[63]};
    wire ge = step >= {1'b0, divisor_q};
    wire [63:0] r_next = ge ? step[63:0] - divisor_q : step[63:0];
    wire [63:0] q_next = {quot_q[62:0], ge};
    wire [63:0] magnitude = rem_q ? r_next : q_next;
    wire [63:0] adjusted = negative_q ? -magnitude : magnitude;
    assign result_o[i] = word_q ? {{32{adjusted[31]}}, adjusted[31:0]} : adjusted;
    always_ff @(posedge clk) begin
      if (start_i) begin
        quot_q <= signed_i && a[63] ? -a : a;
        divisor_q <= signed_i && b[63] ? -b : b;
        remainder_q <= '0;
        negative_q <= signed_i && (rem_i ? a[63] : ((a[63] ^ b[63]) && b != 0));
      end else if (busy_o && !done_o) begin
        quot_q <= q_next;
        remainder_q <= r_next;
      end
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    if (start_i) assert (!busy_o);
  end
  assert property (@(posedge clk) disable iff (!rst_n)
    done_o && !accept_i |=> done_o && busy_o && $stable(result_o));
`endif
endmodule
