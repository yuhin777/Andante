// Keep a separate read register per logical lane. OpenRAM invalidates
// dout1 even on disabled cycles. Save its value before the first cycle
// that does not read this lane, including a read of just its neighbor.
module ob4_lane_hold #(parameter int WIDTH = 51) (
  input logic clk, re,
  input logic [WIDTH-1:0] fresh,
  output logic [WIDTH-1:0] rd
);
  logic valid_q;
  logic [WIDTH-1:0] saved_q;
  always_ff @(posedge clk) begin
    valid_q <= re;
    if (valid_q && !re) saved_q <= fresh;
  end
  assign rd = valid_q ? fresh : saved_q;
endmodule

// K has one incoming reply and one selected reader. Address bit 5
// separates the two slots even when both request the same line index.
module ob4_packed_keys (
  input logic clk, re, we, rslot, wslot,
  input logic [4:0] ra, wa,
  input logic [511:0] wd,
  output wire [1:0][511:0] rd
);
  wire read_ok = re && !(we && rslot == wslot);
  wire [559:0] padded = {48'b0, wd};
  wire [559:0] data;
  for (genvar c = 0; c < 7; c++) begin : g_col
    wire [79:0] din0 = padded[c*80 +: 80];
    wire [9:0] wmask0 = c == 6 ? 10'h00f : 10'h3ff;
    wire [79:0] dout1;
    assign data[c*80 +: 80] = dout1;
    sky130_sram_1rw1r_80x64_8 sram (
      .clk0(clk), .csb0(!we), .web0(1'b0), .wmask0,
      .addr0({wslot, wa}), .din0, .dout0(),
      .clk1(clk), .csb1(!read_ok), .addr1({rslot, ra}), .dout1
    );
  end
  for (genvar s = 0; s < 2; s++) begin : g_slot
    wire active = read_ok && rslot == s;
    wire [511:0] held;
    assign rd[s] = held;
    ob4_lane_hold #(.WIDTH(512)) hold (
      .clk, .re(active), .fresh(data[511:0]), .rd(held)
    );
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (re) assert (ra < 5'd17) else $fatal(1, "K read range");
    if (we) assert (wa < 5'd17) else $fatal(1, "K write range");
    if (we && re) assert (wslot != rslot) else $fatal(1, "K slot collision");
  end
`endif
endmodule

// Both lanes use the same address on a split. All other accesses are
// scalar. One 51-bit record occupies seven bytes of its own 64-bit half.
module ob4_packed_candidates (
  input logic clk, re, we, lane, split,
  input logic [9:0] addr,
  input logic [50:0] wd,
  output wire [1:0][50:0] rd
);
  wire read_ok = re && !we;
  wire [127:0] data [3];
  logic [1:0] row_q;
  always_ff @(posedge clk) if (read_ok) row_q <= addr[9:8];
  wire [127:0] fresh = data[row_q];
  for (genvar r = 0; r < 3; r++) begin : g_row
    wire selected = addr[9:8] == r;
    wire [127:0] dout1;
    assign data[r] = dout1;
    sky130_sram_1rw1r_128x256_8 sram (
      .clk0(clk), .csb0(!(selected && we)), .web0(1'b0),
      .wmask0(lane ? 16'h7f00 : 16'h007f),
      .addr0(addr[7:0]), .din0({2{13'b0, wd}}), .dout0(),
      .clk1(clk), .csb1(!(selected && read_ok)), .addr1(addr[7:0]), .dout1
    );
  end
  for (genvar i = 0; i < 2; i++) begin : g_lane
    wire active = read_ok && (split || lane == i);
    wire [50:0] record = fresh[i*64 +: 51];
    wire [50:0] held;
    assign rd[i] = held;
    ob4_lane_hold #(.WIDTH(51)) hold (
      .clk, .re(active), .fresh(record), .rd(held)
    );
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (re || we) assert (addr < 10'd640) else $fatal(1, "candidate range");
    if (we) assert (!re) else $fatal(1, "candidate collision");
    if (split) assert (re) else $fatal(1, "split requires both lanes");
  end
`endif
endmodule
