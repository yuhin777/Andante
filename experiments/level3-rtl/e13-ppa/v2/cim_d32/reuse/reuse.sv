// One two-row scorer. MODE 0,2,4 select at the local product input.
// MODE 1,3,5 register the selected central K word on each live issue.
// d32 below is the unchanged masked digital datapath with only its key
// capture removed. The bank response holds independently across K switches.
module reuse #(
  parameter integer MODE = 0,
  localparam integer M = 1 << (MODE/2),
  localparam bit CAPTURE = MODE[0]
) (
  input logic clk, clear_i,
  // Three consecutive one-cycle returns per loaded key. The first two
  // deliver the half-planes and the third delivers the four UE8M0 bytes.
  input logic load_i,
  input logic [1:0] leg_i, slot_i,
  input logic [255:0] payload_i,
  input logic [31:0] scale_i,
  // Prefix membership is stable through this scheduled Q reuse run.
  input logic issue_i,
  input logic [3:0] prefix_i,
  output logic read_o,
  output logic [127:0] enable_o,
  input logic [511:0] response_i,
  output logic [31:0] kscale_o,
  output logic [3:0] active_o,
  output logic [103:0] partial_o,
  output logic valid_o,
  // The ADD input tags and +8 result tags come from the external schedule.
  // op = 0 lane, 1 pair01, 2 pair23, 3 total. Destinations 4,5 hold pairs.
  input logic [1:0] add_slot_i, lane_i, op_i,
  input logic row_i, first_i,
  input logic [31:0] madd_i,
  output logic [31:0] lhs_o, rhs_o,
  input logic wb_i, wb_row_i,
  input logic [1:0] wb_slot_i,
  input logic [2:0] destination_i,
  input logic [31:0] result_i
);
  logic [511:0] keys [0:M-1];
  logic [31:0] scales [0:M-1];
  logic [M-1:0] select, delayed_q;
  logic [3:0] valid_q;
  logic [511:0] selected, key;
  logic [31:0] scale;
  wire live = issue_i && prefix_i[slot_i];
  assign read_o = live && slot_i == 2'd0;
  assign valid_o = valid_q[3];
  for (genvar k=0; k<M; k++) begin : bank
    assign select[k] = slot_i == 2'(k);
    always_ff @(posedge clk) begin
      if (load_i && select[k]) begin
        if (leg_i == 2'd0) keys[k][255:0] <= payload_i;
        if (leg_i == 2'd1) keys[k][511:256] <= payload_i;
        if (leg_i == 2'd2) scales[k] <= scale_i;
      end
    end
  end
  always_ff @(posedge clk) begin
    if (clear_i) valid_q <= '0;
    else valid_q <= {valid_q[2:0],live};
    if (live) kscale_o <= scale;
  end
  // Preserve raw negative zero and the selected scale byte even when
  // all products vanish. No bit of a previous descriptor is assumed zero.
  always_comb begin
    selected = '0;
    scale = '0;
    enable_o = '0;
    for (int k=0; k<M; k++) begin
      if (select[k]) scale = scales[k];
      if (M==1 || (CAPTURE ? select[k] : delayed_q[k])) selected = keys[k];
      for (int i=0; i<128; i++)
        enable_o[i] |= read_o && prefix_i[k] && (|keys[k][4*i+:3]);
    end
  end
  if (CAPTURE) begin : broadcast
    always_ff @(posedge clk) if (live) key <= selected;
    assign delayed_q = '0;
  end else begin : local_select
    always_ff @(posedge clk) if (live) delayed_q <= select;
    assign key = selected;
  end
  for (genvar s=0; s<4; s++) begin : slice
    wire [31:0] unused;
    d32 #(.MODE(6)) arithmetic (
        .clk, .read_i(1'b1), .key_i(key[128*s+:128]),
        .response_i(response_i[128*s+:128]), .steer_o(unused),
        .active_o(active_o[s]), .partial_o(partial_o[26*s+:26]));
  end
  // Four accumulation lanes and two pair sums per row, per key.
  logic [31:0] values [0:M*2-1][0:5];
  logic [31:0] words [0:5];
  for (genvar j=0; j<6; j++) begin : word
    for (genvar b=0; b<2*M; b++) begin : context_bank
      always_ff @(posedge clk)
        if (wb_i && !clear_i && {wb_slot_i,wb_row_i} == 3'(b) && destination_i == 3'(j))
          values[b][j] <= result_i;
    end
    always_comb begin
      words[j] = '0;
      for (int b=0; b<2*M; b++)
        if ({add_slot_i,row_i} == 3'(b)) words[j] = values[b][j];
    end
  end
  always_comb begin
    lhs_o = first_i ? 32'd0 : words[{1'b0,lane_i}];
    rhs_o = madd_i;
    case (op_i)
      2'd1: begin lhs_o=words[0]; rhs_o=words[1]; end
      2'd2: begin lhs_o=words[2]; rhs_o=words[3]; end
      2'd3: begin lhs_o=words[4]; rhs_o=words[5]; end
      default: ;
    endcase
  end
endmodule
