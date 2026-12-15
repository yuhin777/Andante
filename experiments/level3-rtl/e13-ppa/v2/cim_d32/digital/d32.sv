// Arithmetic immediately after the synchronous Q bank. One response per edge.
// 0 = production, 1 = factored, 2 = three-way, 3 = delayed sign correction.
// 4/5 = external partial products (sign now/later), 6/7/8 = 1/2/3 with lane enables.
module d32 #(
  parameter integer MODE = 0,
  localparam bit CUT = MODE == 4 || MODE == 5,
  localparam bit MASK = MODE >= 6,
  localparam bit LATE = MODE == 3 || MODE == 5 || MODE == 8,
  localparam int W = CUT ? 7 : 4,
  localparam int C = CUT ? 64 : MASK ? 32 : 1
) (
  input logic clk, read_i,
  input logic [127:0] key_i,
  input logic [32*W-1:0] response_i,
  output logic [C-1:0] steer_o,
  output logic active_o,
  output logic [25:0] partial_o
);
  // The production formula is extracted from the same C12 source as the reference.
  `include "production.svh"

  // An E2M1 code is (-1)^s * {e!=0,f} * 2^offset / 2.
  function automatic logic [1:0] offset(input logic [1:0] e);
    return {&e,e == 2'd2};
  endfunction

  // A * B with two-bit A and B. PP order is hh, hl, lh, ll.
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

  logic [127:0] key_q;
  logic signed [8:0] term_q [0:31];
  logic signed [10:0] quad_q [0:7];
  logic [31:0] nonzero;
  logic active_q;
  always_ff @(posedge clk) begin
    if (read_i) key_q <= key_i;
  end

  // Ordinary read replaces the whole bank output. Masked loads may hold arbitrary
  // stale nibbles for signed-zero keys. PP cuts must also suppress stale signs.
  if (!MASK && !CUT) assign steer_o = read_i;
  for (genvar i = 0; i < 32; i++) begin : lane
    wire [3:0] incoming = key_i[4*i+:4];
    wire [3:0] k = key_q[4*i+:4];
    wire [1:0] b = {|k[2:1],k[0]};
    wire [1:0] qe;
    wire qs;
    wire [3:0] mag;
    if (CUT) begin : pp_cut
      assign steer_o[2*i+:2] = {2{read_i}} & {|incoming[2:1],incoming[0]};
      assign qs = response_i[7*i+6];
      assign qe = response_i[7*i+4+:2];
      assign mag = recode(response_i[7*i+:4]);
    end else begin : digital
      wire [3:0] q = response_i[4*i+:4];
      wire [1:0] a = {|q[2:1],q[0]};
      if (MASK) assign steer_o[i] = read_i && (|incoming[2:0]);
      assign qs = q[3];
      assign qe = q[2:1];
      if (MODE == 2 || MODE == 7) assign mag = three(a,b);
      else assign mag = recode({a[1]&b[1],a[1]&b[0],a[0]&b[1],a[0]&b[0]});
    end
    wire neg = qs ^ k[3];
    wire [2:0] shift = {1'b0,offset(qe)} + {1'b0,offset(k[2:1])};
    wire signed [4:0] small_signed = neg ? -$signed({1'b0,mag}) : $signed({1'b0,mag});
    wire signed [8:0] shifted = $signed({{4{small_signed[4]}},small_signed}) <<< shift;
    wire [7:0] magnitude = {4'd0,mag} << shift;
    // One's complement plus a deferred correction in each quad. Negative zero
    // is legal here and must leave active low unless some other lane is nonzero.
    wire signed [8:0] biased = $signed({neg,magnitude ^ {8{neg}}});
    always_ff @(posedge clk) begin
      if (MODE == 0) term_q[i] <= product(response_i[4*i+:4],k);
      else if ((MASK || CUT) && !(|k[2:0])) term_q[i] <= 9'sd0;
      else term_q[i] <= LATE ? biased : shifted;
    end
    if (LATE) assign nonzero[i] = term_q[i][7:0] != {8{term_q[i][8]}};
    else assign nonzero[i] = |term_q[i];
  end

  // Fixed partition into two separately rounded D16 contributions. Four values
  // fit [-576,576]. Sixteen fit [-2304,2304]. Never saturate or combine them.
  for (genvar i = 0; i < 8; i++) begin : quad
    wire signed [10:0] t0 = 11'(term_q[4*i]);
    wire signed [10:0] t1 = 11'(term_q[4*i+1]);
    wire signed [10:0] t2 = 11'(term_q[4*i+2]);
    wire signed [10:0] t3 = 11'(term_q[4*i+3]);
    wire signed [10:0] corr = $signed({10'd0,t0[10]}) + $signed({10'd0,t1[10]}) +
                              $signed({10'd0,t2[10]}) + $signed({10'd0,t3[10]});
    always_ff @(posedge clk) begin
      quad_q[i] <= (t0 + t1) + (t2 + t3) + (LATE ? corr : 11'sd0);
    end
  end
  always_ff @(posedge clk) begin
    for (int i = 0; i < 2; i++)
      partial_o[13*i+:13] <= (13'(quad_q[4*i]) + 13'(quad_q[4*i+1])) +
                             (13'(quad_q[4*i+2]) + 13'(quad_q[4*i+3]));
    active_q <= |nonzero;
    active_o <= active_q;
  end
endmodule
