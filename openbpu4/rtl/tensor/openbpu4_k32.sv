// Two E4M3 positions share a decoded B column. The destination reserves
// a slice credit before the first beat, so neither return can be stalled.
module openbpu4_k32
  import blackwell_dot_pkg::*;
  import openbpu4_tensor_pkg::*;
#(parameter int unsigned DOT_P = 2) (
  input logic clk, rst_n,
  input logic req_valid,
  output logic req_ready,
  input dot_tag_t req_tag,
  input logic [DOT_P-1:0][255:0] a,
  input logic [255:0] b,
  input logic [DOT_P-1:0][31:0] c,
  output logic rsp_valid,
  output dot_tag_t rsp_tag,
  output logic [DOT_P-1:0][31:0] d,
  output logic block_short_o, empty_o
);
  low_t [31:0] shared_b;
  logic [DOT_P-1:0] ready, returned;
  logic [5:0] valid_q;
  dot_tag_t [5:0] tags_q;

  assign req_ready = &ready;
  wire fire = req_valid && req_ready;
  for (genvar k = 0; k < 32; ++k) begin : g_b
    assign shared_b[k] = req_valid ? low_decode(b[8*k+:8], 4'd3, 1'b0) : '0;
  end
  for (genvar p = 0; p < DOT_P; ++p) begin : g_position
    low_req_t payload;
    always_comb begin
      // These are decoded binary exponents. Zero in this domain is unity.
      payload.sa = '0;
      payload.sb = '0;
      payload.b = shared_b;
      payload.c = c[p];
      for (int k = 0; k < 32; ++k)
        payload.a[k] = req_valid ? low_decode(a[p][8*k+:8], 4'd3, 1'b0) : '0;
    end
    blackwell_f4f6f8_dot dot (
      .clk, .rst_n, .req_valid(fire), .req_ready(ready[p]), .req_payload(payload),
      .rsp_valid(returned[p]), .rsp_ready(1'b1), .rsp_payload(d[p])
    );
  end

  always_ff @(posedge clk) begin
    if (!rst_n) valid_q <= '0;
    else valid_q <= {valid_q[4:0], fire};
    if (fire) tags_q[0] <= req_tag;
    for (int s = 1; s < 6; ++s)
      if (valid_q[s-1]) tags_q[s] <= tags_q[s-1];
  end
  assign rsp_valid = valid_q[5];
  assign rsp_tag = tags_q[5];
  assign empty_o = !(|valid_q);
  // A short beat on the immediately following edge would also return at e+6.
  assign block_short_o = valid_q[0];
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    assert (req_ready);
    assert (returned == {DOT_P{rsp_valid}});
  end
`endif
endmodule
