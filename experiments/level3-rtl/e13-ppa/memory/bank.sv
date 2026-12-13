// OpenRAM 1RW1R. Port 0 only writes and port 1 only reads.
// The caller excludes simultaneous accesses to the same word.
module ob4_sky130_bank #(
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
  localparam int MW = WORDS <= 64 ? 80 : (WIDTH <= 64 ? 64 : 128);
  localparam int MA = MW == 80 ? 6 : 8;
  localparam int NC = (WIDTH + MW - 1) / MW;
  localparam int NR = (WORDS + (1 << MA) - 1) >> MA;
  localparam int SEL = NR > 1 ? $clog2(NR) : 1;

  wire [NC*MW-1:0] padded = (NC*MW)'(wd);
  wire [NC*MW/8-1:0] lanes = (NC*MW/8)'(mask);
  wire [MA-1:0] raddr = MA'(ra);
  wire [MA-1:0] waddr = MA'(wa);
  wire [SEL-1:0] rs = SEL'(ra >> MA);
  wire [SEL-1:0] ws = SEL'(wa >> MA);
  wire [NR-1:0][NC*MW-1:0] data;
  for (genvar r = 0; r < NR; r++) begin : g_row
    wire csb0 = !(we && ws == SEL'(r));
    wire csb1 = !(re && rs == SEL'(r));
    for (genvar c = 0; c < NC; c++) begin : g_col
      wire [MW-1:0] din0 = padded[c*MW +: MW];
      wire [MW/8-1:0] wmask0 = lanes[c*(MW/8) +: MW/8];
      wire [MW-1:0] dout1;
      assign data[r][c*MW +: MW] = dout1;
      if (MW == 64) begin : g_64
        sky130_sram_1rw1r_64x256_8 sram (
          .clk0(clk), .csb0, .web0(1'b0), .wmask0, .addr0(waddr), .din0, .dout0(),
          .clk1(clk), .csb1, .addr1(raddr), .dout1
        );
      end else if (MW == 80) begin : g_80
        sky130_sram_1rw1r_80x64_8 sram (
          .clk0(clk), .csb0, .web0(1'b0), .wmask0, .addr0(waddr), .din0, .dout0(),
          .clk1(clk), .csb1, .addr1(raddr), .dout1
        );
      end else begin : g_128
        sky130_sram_1rw1r_128x256_8 sram (
          .clk0(clk), .csb0, .web0(1'b0), .wmask0, .addr0(waddr), .din0, .dout0(),
          .clk1(clk), .csb1, .addr1(raddr), .dout1
        );
      end
    end
  end

  // The physical read is launched at the falling edge. A consumer can
  // sample it at the next rising edge. When the next cycle has no read,
  // preserve this word even if its SRAM address is overwritten.
  logic valid_q;
  logic [SEL-1:0] row_q;
  logic [WIDTH-1:0] saved_q;
  wire [WIDTH-1:0] fresh = data[row_q][WIDTH-1:0];
  always_ff @(posedge clk) begin
    valid_q <= re;
    if (re) row_q <= rs;
    if (valid_q && !re) saved_q <= fresh;
  end
  assign rd = valid_q ? fresh : saved_q;
`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (re) assert (int'(ra) < WORDS);
    if (we) assert (int'(wa) < WORDS);
    if (re && we) assert (ra != wa);
  end
`endif
endmodule
