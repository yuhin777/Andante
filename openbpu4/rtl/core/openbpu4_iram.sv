// The same image is broadcast to every core before execution is enabled.
module openbpu4_iram (
  input logic clk,
  input logic we_i,
  input logic [11:0] addr_i,
  input logic [63:0] wdata_i,
  input logic [12:0] fetch_i,
  output logic [31:0] instr_o
);
  logic [63:0] mem [0:4095];
  logic [63:0] fetch_q;
  logic upper_q;
  always_ff @(posedge clk) begin
    if (we_i) mem[addr_i] <= wdata_i;
    else fetch_q <= mem[fetch_i[12:1]];
    upper_q <= fetch_i[0];
  end
  assign instr_o = upper_q ? fetch_q[63:32] : fetch_q[31:0];
endmodule
