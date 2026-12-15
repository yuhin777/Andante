// Isolated post-read D32. Mode pairs select registered quad or direct D16.
// 20/21 factored, 22/23 deferred sign, 24/25 in-read PP, 26/27 three-way.
module d32 #(
  parameter int MODE = 20,
  localparam bit DIRECT = (MODE % 2) == 1,
  localparam bit LATE = MODE == 22 || MODE == 23,
  localparam bit PP = MODE == 24 || MODE == 25,
  localparam bit THREE = MODE == 26 || MODE == 27,
  localparam int W = PP ? 7 : 4,
  localparam int C = PP ? 64 : 32
) (
  input logic clk, read_i, load_key_i,
  input logic [127:0] key_i,
  input logic [32*W-1:0] response_i,
  output logic [C-1:0] steer_o,
  output logic active_o,
  output logic [25:0] partial_o
);
  function automatic logic [1:0] offset(input logic [1:0] e);
    return {&e,e == 2'd2};
  endfunction
  function automatic logic [3:0] recode(input logic [3:0] pp);
    logic carry;
    carry = pp[2] && pp[1];
    return {carry,pp[3]^carry,pp[2]^pp[1],pp[0]};
  endfunction
  function automatic logic [3:0] three(input logic [1:0] a,b);
    case (a)
      2'd1: return {2'b00,b};
      2'd2: return {1'b0,b,1'b0};
      2'd3: return {2'b00,b} + {1'b0,b,1'b0};
      default: return 4'd0;
    endcase
  endfunction

  logic [127:0] parent_q;
  always_ff @(posedge clk) begin
    if (load_key_i) parent_q <= key_i;
  end
  wire signed [8:0] term [0:31];
  wire [31:0] nonzero;
  for (genvar i=0; i<32; i++) begin : lane
    wire [3:0] k = parent_q[4*i+:4];
    wire [1:0] b = {|k[2:1],k[0]};
    wire enable = |b;
    wire [1:0] e;
    wire qs;
    wire [3:0] mag;
    if (PP) begin : external_pp
      assign steer_o[2*i+:2] = {2{read_i}} & b;
      assign qs = response_i[7*i+6];
      assign e = response_i[7*i+4+:2];
      assign mag = recode(response_i[7*i+:4]);
      assign nonzero[i] = enable && (|response_i[7*i+:4]);
    end else begin : local_pp
      wire [3:0] q = response_i[4*i+:4];
      wire [1:0] a = {|q[2:1],q[0]};
      assign steer_o[i] = read_i && enable;
      assign qs = q[3];
      assign e = q[2:1];
      assign mag = THREE ? three(a,b) : recode({a[1]&b[1],a[1]&b[0],a[0]&b[1],a[0]&b[0]});
      assign nonzero[i] = enable && (|q[2:0]);
    end
    wire neg = qs ^ k[3];
    wire [2:0] shift = {1'b0,offset(e)} + {1'b0,offset(k[2:1])};
    wire signed [4:0] small_signed = neg ? -$signed({1'b0,mag}) : $signed({1'b0,mag});
    wire signed [8:0] shifted = $signed({{4{small_signed[4]}},small_signed}) <<< shift;
    wire [7:0] magnitude = {4'd0,mag} << shift;
    wire signed [8:0] biased = $signed({neg,magnitude ^ {8{neg}}});
    assign term[i] = !enable ? 9'sd0 : LATE ? biased : shifted;
  end

  // Negative terms use one's complement only in LATE modes. A negative zero
  // contributes -1 and a correction of +1. Active is independent of cancellation.
  wire signed [10:0] group [0:7];
  wire signed [10:0] reduced [0:7];
  logic active_1_q, active_2_q;
  logic [25:0] sum_2_q;
  for (genvar i=0; i<8; i++) begin : quad
    wire signed [10:0] a = 11'(term[4*i]);
    wire signed [10:0] b = 11'(term[4*i+1]);
    wire signed [10:0] c = 11'(term[4*i+2]);
    wire signed [10:0] d = 11'(term[4*i+3]);
    wire signed [10:0] corr = $signed({10'd0,a[10]}) + $signed({10'd0,b[10]}) +
                              $signed({10'd0,c[10]}) + $signed({10'd0,d[10]});
    assign group[i] = (a+b) + (c+d) + (LATE ? corr : 11'sd0);
    if (DIRECT) assign reduced[i] = group[i];
    else begin : cut
      logic signed [10:0] quad_q;
      always_ff @(posedge clk) quad_q <= group[i];
      assign reduced[i] = quad_q;
    end
  end
  for (genvar i=0; i<2; i++) begin : d16
    wire signed [12:0] sum = (13'(reduced[4*i]) + 13'(reduced[4*i+1])) +
                             (13'(reduced[4*i+2]) + 13'(reduced[4*i+3]));
    if (DIRECT) begin : align
      logic signed [12:0] sum_1_q;
      always_ff @(posedge clk) begin
        sum_1_q <= sum;
        sum_2_q[13*i+:13] <= sum_1_q;
      end
    end else always_ff @(posedge clk) sum_2_q[13*i+:13] <= sum;
  end
  always_ff @(posedge clk) begin
    active_1_q <= |nonzero;
    active_2_q <= active_1_q;
    active_o <= active_2_q;
    partial_o <= sum_2_q;
  end
endmodule
