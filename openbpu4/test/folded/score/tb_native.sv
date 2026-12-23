// Compare both physical implementations and the independent integer oracle.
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
  wire [1:0][31:0] shared_data;
  for (genvar p = 0; p < 2; ++p) begin : g_lane
    openbpu4_cim_k64 lane (
      .clk, .native_i(fire_i), .a_i(a_i[p]), .b_i, .sa_i(sa_i[p]), .sb_i, .c_i(c_i[p]),
      .scan_i(1'b0), .live_i(1'b0), .qs_i('0), .ks_i('0),
      .q_wr_i(1'b0), .q_slice_i(1'b0), .q_addr_i('0), .q_data_i('0),
      .q_rd_i(1'b0), .read_addr_i('0), .load_key_i(1'b0), .key_i('0), .key_odd_i('0), .key_sel_i(1'b0),
      .dot_o(shared_data[p]), .partial_o(), .active_o()
    );
  end
  wire [1:0] ready, valid;
  openbpu4_tensor_pkg::d_slice_req_t [1:0] result;
  for (genvar i = 0; i < 2; ++i) begin : g_arm
    openbpu4_tc_dot_array #(.DOT_P(2), .SHARE_FP4(i == 1)) dut (
      .clk, .rst_n, .cta_clear(1'b0), .cim_data_i(shared_data),
      .k32_beat_valid(1'b0), .k32_beat_ready(), .block_short(),
      .wide_beat_valid(1'b0), .wide_beat_ready(), .wide_beat('0),
      .fp4_beat_valid(fire_i), .fp4_beat_ready(ready[i]),
      .fp4_beat({17'd1,a_i,b_i,sa_i,sb_i,c_i}),
      .d_slice_valid(valid[i]), .d_slice_ready(1'b1), .d_slice(result[i]), .empty_o()
    );
  end
  assign ready_o = &ready;
  assign valid_o = valid[1];
  assign result_o = {result[1].data[7][3],result[1].data[6][3]};
  always_ff @(posedge clk) if (rst_n) begin
    assert (valid[0] == valid[1]);
    if (valid_o)
      assert (result_o == {result[0].data[7][3],result[0].data[6][3]});
  end
endmodule
