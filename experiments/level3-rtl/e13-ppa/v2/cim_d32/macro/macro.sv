// Behavioral 1RW storage and held sense response. The sense-enable input
// controls output updates only. A read selects every bitline pair on a row.
// Replace this model with a characterized hard array for physical work.
module q_1rw #(
  parameter int LANES = 32
) (
  input logic clk, write_i, read_i,
  input logic [6:0] addr_i,
  input logic [4*LANES-1:0] data_i,
  input logic [LANES-1:0] update_i,
  output logic [4*LANES-1:0] response_o
);
  logic [4*LANES-1:0] words [0:127];
  always_ff @(posedge clk) begin
    if (write_i) words[addr_i] <= data_i;
    else if (read_i)
      for (int i=0; i<LANES; i++)
        if (update_i[i]) response_o[4*i+:4] <= words[addr_i][4*i+:4];
  end
endmodule

// One slice per 32 values. Launch at E, partial_o and active_o valid
// just after E+3. The consumer samples them at E+4, unless clearing.
// Topology 0 has one row decoder. 1 and 2 have two lockstep half-banks.
// Topology 2 wires the upper half in reverse nibble order at both ports.
module d32_macro #(
  parameter int MODE = 26,
  parameter int TOPOLOGY = 0,
  parameter bit HOLD_ZERO = 1'b0
) (
  input logic clk, clear_i,
  input logic write_i, read_i,
  input logic [6:0] addr_i,
  input logic [127:0] data_i,
  input logic load_key_i,
  input logic [127:0] key_i,
  output logic valid_o, active_o,
  output logic [25:0] partial_o
);
  wire launch = read_i && !clear_i;
  wire wr = write_i && !clear_i;
  wire load = load_key_i && !clear_i;
  logic [3:0] live_q;
  always_ff @(posedge clk) begin
    if (clear_i) live_q <= '0;
    else live_q <= {live_q[2:0],launch};
  end
  assign valid_o = live_q[3];

  wire [31:0] steer;
  wire [31:0] update = HOLD_ZERO ? steer : '1;
  wire [127:0] response;
  if (TOPOLOGY == 0) begin : wide
    q_1rw #(.LANES(32)) bank (
      .clk, .write_i(wr), .read_i(launch), .addr_i, .data_i,
      .update_i(update), .response_o(response)
    );
  end else begin : split
    for (genvar h=0; h<2; h++) begin : half
      wire [63:0] data, result;
      wire [15:0] enable;
      for (genvar j=0; j<16; j++) begin : route
        localparam int I = (h==1 && TOPOLOGY==2) ? 31-j : 16*h+j;
        assign data[4*j+:4] = data_i[4*I+:4];
        assign enable[j] = update[I];
        assign response[4*I+:4] = result[4*j+:4];
      end
      q_1rw #(.LANES(16)) bank (
        .clk, .write_i(wr), .read_i(launch), .addr_i, .data_i(data),
        .update_i(enable), .response_o(result)
      );
    end
  end

  // These are the same arithmetic sources as the earlier mapped studies.
  // The parent K word has moved into this macro. Keep exactly one copy
  // in the held cases. Mode zero also includes the original issue copy.
  if (MODE == 0 || MODE == 9) begin : original
    wire rd;
    baseline #(.MODE(MODE)) math (
      .clk, .read_i(launch), .load_key_i(load), .key_i,
      .response_i(response), .steer_o(rd), .active_o, .partial_o
    );
    assign steer = {32{rd}};
  end else if (MODE == 15) begin : term
    baseline #(.MODE(MODE)) math (
      .clk, .read_i(launch), .load_key_i(load), .key_i,
      .response_i(response), .steer_o(steer), .active_o, .partial_o
    );
  end else begin : fused
    d32 #(.MODE(MODE)) math (
      .clk, .read_i(launch), .load_key_i(load), .key_i,
      .response_i(response), .steer_o(steer), .active_o, .partial_o
    );
  end

`ifndef SYNTHESIS
  initial begin
    if (TOPOLOGY < 0 || TOPOLOGY > 2) $fatal(1,"Unsupported geometry");
    if (MODE != 0 && MODE != 9 && MODE != 15 && MODE != 26 && MODE != 27)
      $fatal(1,"Unsupported arithmetic");
    if (HOLD_ZERO && (MODE == 0 || MODE == 9)) $fatal(1,"Ordinary full row");
  end
  always @(posedge clk) begin
    if (!clear_i && read_i && (write_i || load_key_i))
      $fatal(1,"One read conflicts with a Q write or K update");
  end
`endif
endmodule
