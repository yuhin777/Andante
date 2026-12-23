// Each 1RW Q bank and its retained K pair share a local multiplier array with
// the native operand port. Only the two reduced D16 words leave the bank
// along with the activity used to select the alignment exponent.
module openbpu4_cim_d32 (
  input logic clk, scan_i, fire_i,
  input logic [127:0] a_i, b_i,
  input logic write_i, read_i, load_key_i,
  input logic [6:0] addr_i,
  input logic [127:0] data_i, key_i, key_odd_i,
  input logic key_sel_i,
  output logic active_o,
  output logic [1:0][12:0] sign_mag_o
);
  logic [127:0] key_odd_q;
  logic [127:0] rows [0:127];
  logic [127:0] resident_q, key_q;
  wire signed [8:0] term [0:31];
  wire [31:0] nonzero;
  logic signed [10:0] quad_q [0:7];

  // E2M1 absolute values in half units are 0, 1, 2, 3, 4, 6, 8, 12.
  // Both exponent codes 0 and 1 use an unshifted significand.
  function automatic logic [1:0] offset(input logic [1:0] e);
    return {&e,e == 2'd2};
  endfunction

  wire [127:0] lhs = scan_i ? resident_q : a_i;
  // Select one source at a time, including the native port.
  wire [127:0] rhs = ({128{scan_i && !key_sel_i}} & key_q) |
                     ({128{scan_i &&  key_sel_i}} & key_odd_q) |
                     ({128{!scan_i}} & b_i);
  for (genvar i = 0; i < 32; i++) begin : g_lane
    wire [3:0] q = lhs[4*i+:4];
    wire [3:0] k = rhs[4*i+:4];
    wire [1:0] a = {|q[2:1],q[0]};
    wire [1:0] b = {|k[2:1],k[0]};
    wire [2:0] shift = {1'b0,offset(q[2:1])} + {1'b0,offset(k[2:1])};
    logic [3:0] mag;
    always_comb begin
      case (a)
        2'd1: mag = {2'b00,b};
        2'd2: mag = {1'b0,b,1'b0};
        2'd3: mag = {2'b00,b} + {1'b0,b,1'b0};
        default: mag = 4'd0;
      endcase
    end
    wire signed [4:0] small_product = (q[3] ^ k[3]) ?
        -$signed({1'b0,mag}) : $signed({1'b0,mag});
    // A zero K mantissa already gives zero for every choice of a.
    assign term[i] = $signed({{4{small_product[4]}},small_product}) <<< shift;
    assign nonzero[i] = (|a) && (|b);
  end

  always_ff @(posedge clk) begin
    // E. Retain the full Q word across idle and programming cycles.
    if (write_i) rows[addr_i] <= data_i;
    else if (read_i) resident_q <= rows[addr_i];
    if (load_key_i) key_q <= key_i;
    if (load_key_i) key_odd_q <= key_odd_i;

    // S0 captures the old operands on an edge shared with a new read.
    if (fire_i) begin
      for (int i = 0; i < 8; i++)
        quad_q[i] <= (11'(term[4*i]) + 11'(term[4*i+1])) +
                     (11'(term[4*i+2]) + 11'(term[4*i+3]));
      active_o <= |nonzero;
    end
  end

  // S1. The exact D16 bound is 2304, so magnitude needs 12 bits.
  for (genvar i = 0; i < 2; i++) begin : g_sum
    wire signed [12:0] sigma = (13'(quad_q[4*i]) + 13'(quad_q[4*i+1])) +
                               (13'(quad_q[4*i+2]) + 13'(quad_q[4*i+3]));
    wire [11:0] mag = sigma[12] ? -sigma[11:0] : sigma[11:0];
    always_ff @(posedge clk) sign_mag_o[i] <= {sigma[12],mag};
  end
endmodule
