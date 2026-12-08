// Integer execution and the one-beat subwarp shuffle crossbar.
module openbpu4_int_lane #(
  parameter int unsigned LANE = 0
) (
  input logic [31:0] instr_i,
  input logic [63:0] a_i, b_i,
  input logic [7:0][31:0] words_i,
  input logic [7:0] mask_i,
  output logic [63:0] result_o,
  output logic take_o
);
  wire [2:0] fn = instr_i[14:12];
  wire [6:0] op = instr_i[6:0];
  wire word_op = op[3];
  wire reg_op = op[5];
  wire [63:0] b = reg_op ? b_i : {{52{instr_i[31]}}, instr_i[31:20]};
  wire [5:0] sh = {b[5] & ~word_op, b[4:0]};
  wire [63:0] shifted_a = !word_op ? a_i :
    {{32{instr_i[30] && a_i[31]}}, a_i[31:0]};
  wire signed [64:0] lhs = $signed({(fn != 3) && a_i[63], a_i});
  wire signed [64:0] rhs = $signed({(fn == 1) && b_i[63], b_i});
  wire signed [129:0] product = lhs * rhs;
  logic [63:0] value;
  logic [2:0] lo, hi, src;
  logic [3:0] sum, difference;
  logic in_range;
  always_comb begin
    lo = LANE[2:0] & b_i[14:12];
    hi = lo | (b_i[8:6] & ~b_i[14:12]);
    sum = {1'b0, LANE[2:0]} + {1'b0, b_i[2:0]};
    difference = {1'b0, LANE[2:0]} - {1'b0, b_i[2:0]};
    case (fn[1:0])
      0: src = LANE[2:0] - b_i[2:0];
      1: src = sum[2:0];
      2: src = LANE[2:0] ^ b_i[2:0];
      default: src = lo | (b_i[2:0] & ~b_i[14:12]);
    endcase
    in_range = fn == 0 ? (!difference[3] && src >= lo) :
                         (src <= hi && (fn != 1 || !sum[3]));
    case (fn)
      0: take_o = a_i == b_i;
      1: take_o = a_i != b_i;
      4: take_o = $signed(a_i) < $signed(b_i);
      5: take_o = $signed(a_i) >= $signed(b_i);
      6: take_o = a_i < b_i;
      default: take_o = a_i >= b_i;
    endcase
    case (fn)
      0: value = (reg_op && instr_i[30]) ? a_i - b : a_i + b;
      1: value = a_i << sh;
      2: value = {63'b0, $signed(a_i) < $signed(b)};
      3: value = {63'b0, a_i < b};
      4: value = a_i ^ b;
      5: value = instr_i[30] ? $unsigned($signed(shifted_a) >>> sh) : shifted_a >> sh;
      6: value = a_i | b;
      default: value = a_i & b;
    endcase
    if (reg_op && instr_i[31:25] == 7'd1)
      value = fn == 0 ? product[63:0] : product[127:64];
    result_o = word_op ? {{32{value[31]}}, value[31:0]} : value;
    if (op == 7'h5b)
      result_o = {32'b0, in_range && mask_i[src] ? words_i[src] : a_i[31:0]};
    if (instr_i[31:15] == {7'h60,10'b0} && op == 7'h33 && fn == 0)
      result_o = {61'b0, LANE[2:0]};
  end
endmodule
