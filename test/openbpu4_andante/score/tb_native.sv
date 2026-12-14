// Probe the two real native OpenBPU4 lanes on the ordinary FP4 route.
module tb_native (
  input logic clk, rst_n, fire_i,
  input logic [1:0][255:0] a_i,
  input logic [255:0] b_i,
  input logic [1:0][15:0] sa_i,
  input logic [15:0] sb_i,
  input logic [1:0][31:0] c_i,
  output logic ready_o, valid_o,
  output logic [1:0][31:0] result_o
);
  openbpu4_tc_dot_array #(.DOT_P(2), .ENABLE_IDX(0)) dut (
    .clk, .rst_n, .cta_clear(1'b0),
    .k32_beat_valid(1'b0), .k32_beat_ready(), .block_short(),
    .wide_beat_valid(1'b0), .wide_beat_ready(), .wide_beat('0),
    .fp4_beat_valid(fire_i), .fp4_beat_ready(ready_o),
    .fp4_beat({17'd1,a_i,b_i,sa_i,sb_i,c_i}),
    .d_slice_valid(), .d_slice_ready(1'b1), .d_slice(),
    .empty_o(), .native_empty_o(), .idx_fp4_beat_valid(1'b0),
    .idx_fp4_beat_ready(), .idx_fp4_beat('0),
    .idx_fp4_rsp_valid(), .idx_fp4_rsp()
  );
  assign valid_o = dut.f_rsp[0];
  assign result_o = dut.f_data;
endmodule
