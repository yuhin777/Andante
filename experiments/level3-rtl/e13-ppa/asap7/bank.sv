// One rising-edge response per read. Hold the previous word on a disabled read.
module ob4_logical_bank #(
  parameter int WORDS = 256, WIDTH = 64,
  localparam int AW = $clog2(WORDS),
  localparam int BYTES = (WIDTH + 7) / 8
) (
  input logic clk, re, we,
  input logic [AW-1:0] ra, wa,
  input logic [WIDTH-1:0] wd,
  input logic [BYTES-1:0] mask,
  output logic [WIDTH-1:0] rd
);
`ifdef SYNTHESIS
  `include "ports.svh"
`else
  `include "dual.svh"
  logic [WIDTH-1:0] mem [0:WORDS-1];
  wire [WIDTH-1:0] bit_enable;
  for (genvar b = 0; b < WIDTH; b++)
    assign bit_enable[b] = mask[b / 8];
  longint unsigned reads = 0, writes = 0, clocks = 0, written_bits = 0;
  always_ff @(posedge clk) begin
    if (re) rd <= mem[ra];
    if (we) mem[wa] <= (wd & bit_enable) | (mem[wa] & ~bit_enable);
    if ($root.tb_folded.ap_rst_n) begin
      assert (!(re && we) || (DUAL && ra != wa));
      assert (!re || int'(ra) < WORDS);
      assert (!we || (int'(wa) < WORDS && |mask));
      clocks <= clocks + 64'd1;
      if (re) reads <= reads + 64'd1;
      if (we) begin
        writes <= writes + 64'd1;
        written_bits <= written_bits + 64'($countones(bit_enable));
      end
    end
  end
  final $display("MACRO %m %0d %0d %0d", clocks, reads, writes);
  final $display("E13_BITS %m %0d", written_bits);
`endif
endmodule
