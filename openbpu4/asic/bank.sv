// One rising-edge response per read. Hold the previous word on a disabled read.
module ob4_logical_bank #(
  parameter int WORDS = 256, WIDTH = 64,
  localparam int AW = $clog2(WORDS),
  localparam int GRAIN = WORDS == 512 && WIDTH == 196 ? 49 :
                         WORDS == 1024 && WIDTH == 104 ? 52 : 8,
  localparam int ENABLES = (WIDTH + GRAIN - 1) / GRAIN
) (
  input logic clk, re, we,
  input logic [AW-1:0] ra, wa,
  input logic [WIDTH-1:0] wd,
  input logic [ENABLES-1:0] mask,
  output logic [WIDTH-1:0] rd
);
`ifdef SYNTHESIS
  `include "ports.svh"
`else
  `include "dual.svh"
  logic [WIDTH-1:0] mem [0:WORDS-1];
  wire [WIDTH-1:0] bit_enable;
  for (genvar b = 0; b < WIDTH; b++)
    assign bit_enable[b] = mask[b / GRAIN];
  always_ff @(posedge clk) begin
    assert (!(re && we) || (DUAL && ra != wa));
    assert (!re || int'(ra) < WORDS);
    assert (!we || (int'(wa) < WORDS && |mask));
    if (re) rd <= mem[ra];
    if (we) mem[wa] <= (wd & bit_enable) | (mem[wa] & ~bit_enable);
  end
`endif
endmodule
