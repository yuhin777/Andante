// One vector lane. Commands do not overlap, so operation and packing
// controls are invariant from launch through the last arithmetic return.
module openbpu4_vec_lane (
  input logic clk, clear,
  input logic valid_i, fma_i, pack_bf16_i, pack_e4m3_i, mulmax_i,
  input logic [31:0] a_i, b_i, c_i, maximum_i,
  output logic [31:0] result_o, maximum_o,
  output logic [4:0] flags_o
);
  typedef struct packed {
    logic [4:0] flags;
    logic [31:0] bits;
  } rounded_t;

  function automatic logic is_nan(input logic [31:0] x);
    return x[30:0] > 31'h7f80_0000;
  endfunction
  function automatic logic signaling(input logic [31:0] x);
    return is_nan(x) && !x[22];
  endfunction
  function automatic logic [31:0] maximum(input logic [31:0] x, y);
    if (is_nan(x)) return is_nan(y) ? 32'h7fc0_0000 : y;
    if (is_nan(y)) return x;
    if (x[31] != y[31]) return x[31] ? y : x;
    return ((x[30:0] > y[30:0]) ^ x[31]) ? x : y;
  endfunction

  // IEEE tininess after rounding first tests the destination precision
  // with unbounded exponent. The second rounding packs the subnormal.
  function automatic rounded_t to_bf16(input logic [31:0] x);
    logic [14:0] m;
    logic nx, uf, of;
    m = x[30:16] + 15'(x[15] && (x[16] || (|x[14:0])));
    nx = |x[15:0];
    uf = nx && x[30:0] < 31'h007f_c000;
    of = nx && m == 15'h7f80;
    if (is_nan(x)) return {signaling(x),4'd0,32'h0000_7fc0};
    return {2'b00,of,uf,nx,16'd0,x[31],m};
  endfunction

  function automatic rounded_t to_e4m3(input logic [31:0] x);
    logic [6:0] m;
    logic guard_bit, sticky, nx, uf;
    // Normal E4M3 exponents are FP32 exponents minus 120. The hidden
    // one shifts through the low three bits down to the half-ULP tie.
    m = {x[26:23] - 4'd8, x[22:20]};
    guard_bit = x[19];
    sticky = |x[18:0];
    case (x[30:23])
      8'd120: {m,guard_bit,sticky} = {4'd0,1'b1,x[22:20],|x[19:0]};
      8'd119: {m,guard_bit,sticky} = {5'd0,1'b1,x[22:21],|x[20:0]};
      8'd118: {m,guard_bit,sticky} = {6'd0,1'b1,x[22],|x[21:0]};
      8'd117: {m,guard_bit,sticky} = {7'd0,1'b1,|x[22:0]};
      default: if (x[30:23] < 8'd117)
        {m,guard_bit,sticky} = {8'd0,|x[30:0]};
    endcase
    nx = guard_bit || sticky;
    uf = nx && x[30:0] < 31'h3c78_0000;
    m = m + 7'(guard_bit && (m[0] || sticky));
    if (is_nan(x)) return {signaling(x),4'd0,32'h0000_007f};
    if (x[30:0] > 31'h43e0_0000) return {5'b00101,24'd0,x[31],7'h7e};
    return {3'b000,uf,nx,24'd0,x[31],m};
  endfunction

  // One input stage, ten active leaf stages and a registered result.
  // BF16 PACK converts the input directly at +1 and skips the leaf.
  logic valid_q, fma_q;
  logic [31:0] a_q, b_q, c_q, value, value_q;
  logic [4:0] flags, flags_q;
  always_ff @(posedge clk) begin
    valid_q <= !clear && valid_i && !pack_bf16_i;
    if (valid_i) begin
      a_q <= a_i;
      b_q <= b_i;
      c_q <= c_i;
      fma_q <= fma_i;
    end
    value_q <= value;
    flags_q <= flags;
  end
  VX_fma_unit_rtl #(
    .MAN_BITS(23), .EXP_BITS(8), .SUBNORM_ENABLE(1), .EXCEPT_ENABLE(1),
    .USE_DSP(1), .LATENCY(10)
  ) arithmetic (
    .clk, .reset(clear), .enable(1'b1), .mask(valid_q),
    .op_type(fma_q ? VX_gpu_pkg::INST_FPU_MADD : VX_gpu_pkg::INST_FPU_MUL),
    .fmt(2'b00), .frm(VX_gpu_pkg::INST_FRM_RNE),
    .dataa(a_q), .datab(b_q), .datac(c_q), .result(value), .fflags(flags)
  );

  rounded_t packed_value;
  always_comb begin
    packed_value = pack_bf16_i ? to_bf16(a_q) : to_e4m3(value_q);
    maximum_o = maximum(maximum_i, value_q);
    result_o = pack_bf16_i || pack_e4m3_i ? packed_value.bits : value_q;
    flags_o = pack_bf16_i ? '0 : flags_q;
    if (pack_bf16_i || pack_e4m3_i) flags_o = flags_o | packed_value.flags;
    if (mulmax_i && (signaling(maximum_i) || signaling(value_q))) flags_o[4] = 1'b1;
  end
endmodule
