// A continuously requesting client gets at least one of every N service
// opportunities. If the preferred client is absent, use fixed priority.
module openbpu4_wb_arbiter #(
  parameter int unsigned N = 4
) (
  input  logic clk, rst_n, enable_i,
  input  logic [N-1:0] req_i,
  output logic [N-1:0] grant_o
);
  logic [N-1:0] prefer_q;
  always_comb begin
    grant_o = '0;
    if (enable_i) begin
      for (int i = N-1; i >= 0; --i) begin
        if (req_i[i]) grant_o = N'(1) << i;
      end
      if (|(prefer_q & req_i)) grant_o = prefer_q & req_i;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) prefer_q <= N'(1);
    else if (|grant_o) prefer_q <= {prefer_q[N-2:0], prefer_q[N-1]};
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    assert ($onehot(prefer_q) && $onehot0(grant_o));
    assert ((|grant_o) == (enable_i && |req_i) && !(|(grant_o & ~req_i)));
  end
`endif
endmodule
