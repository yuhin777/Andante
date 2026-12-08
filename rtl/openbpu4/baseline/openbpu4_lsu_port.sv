// One elastic request slot and one load owner per aperture. The fabric can
// split the response into any number of disjoint lane groups.
module openbpu4_lsu_port import openbpu4_pkg::*; (
  input logic clk, rst_n,
  input logic issue_i,
  output logic ready_o,
  input logic [2:0] wid_i,
  input logic [4:0] rd_i,
  input logic [2:0] funct3_i,
  input logic fp_i,
  input lsu_gmem_req_t op_i,
  output logic req_valid,
  input logic req_ready,
  output lsu_gmem_req_t req,
  input logic rsp_valid,
  output logic rsp_ready,
  input lsu_gmem_rsp_t rsp,
  output logic [7:0] blocked_o,
  output logic store_inflight_o,
  output logic [2:0] wid_o,
  output logic [4:0] rd_o,
  output logic fp_o,
  output logic [7:0] mask_o,
  output logic [7:0][63:0] result_o
);
  logic [7:0] pending_q;
  logic [2:0] fn_q;
  logic waiting;
  assign rsp_ready = 1'b1;
  assign mask_o = rsp_valid ? (pending_q & rsp.lane_mask) : '0;
  assign waiting = |pending_q;
  assign store_inflight_o = req_valid && req.is_write;
  assign blocked_o = (waiting || req_valid) ? 8'b1 << wid_o : '0;
  assign ready_o = (!req_valid || req_ready) && (pending_q == mask_o);
  for (genvar i = 0; i < 8; ++i) begin : gen_extend
    wire [63:0] d = rsp.rdata[i];
    always_comb begin
      case (fn_q)
        0: result_o[i] = {{56{d[7]}}, d[7:0]};
        1: result_o[i] = {{48{d[15]}}, d[15:0]};
        2: result_o[i] = {{32{fp_o || d[31]}}, d[31:0]};
        4: result_o[i] = {56'b0, d[7:0]};
        5: result_o[i] = {48'b0, d[15:0]};
        6: result_o[i] = {32'b0, d[31:0]};
        default: result_o[i] = d;
      endcase
    end
  end
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      req_valid <= 1'b0;
      pending_q <= '0;
    end else if (issue_i) begin
      req_valid <= 1'b1;
      req <= op_i;
      pending_q <= op_i.is_write ? '0 : op_i.lane_mask;
      wid_o <= wid_i;
      rd_o <= rd_i;
      fn_q <= funct3_i;
      fp_o <= fp_i;
    end else begin
      if (req_ready) req_valid <= 1'b0;
      pending_q <= pending_q & ~mask_o;
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    if (rsp_valid) assert (rsp.lane_mask != 0 && (rsp.lane_mask & ~pending_q) == 0);
    if (issue_i) assert (ready_o && op_i.lane_mask != 0);
  end
`endif
endmodule
