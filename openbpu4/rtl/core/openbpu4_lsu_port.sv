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
  input logic wb_ready_i,
  output logic [7:0] blocked_o,
  output logic store_inflight_o,
  output logic [2:0] wid_o,
  output logic [4:0] rd_o,
  output logic fp_o,
  output logic [7:0] mask_o,
  output logic [7:0][63:0] result_o
);
  logic [7:0] pending_q, hold_mask_q, incoming_mask;
  logic [7:0][63:0] hold_data_q, rsp_result;
  logic [2:0] fn_q;
  logic hold_valid_q, waiting;
  // Backpressure upstream only after a held writeback occupies the skid buffer.
  assign rsp_ready = !hold_valid_q;
  assign incoming_mask = (!hold_valid_q && rsp_valid) ? (pending_q & rsp.lane_mask) : '0;
  assign mask_o = hold_valid_q ? hold_mask_q : incoming_mask;
  assign result_o = hold_valid_q ? hold_data_q : rsp_result;
  assign waiting = |pending_q;
  assign store_inflight_o = req_valid && req.is_write;
  assign blocked_o = (waiting || req_valid || hold_valid_q) ? 8'b1 << wid_o : '0;
  assign ready_o = (!req_valid || req_ready) && !hold_valid_q &&
                   (pending_q == '0 || (wb_ready_i && pending_q == incoming_mask));
  for (genvar i = 0; i < 8; ++i) begin : gen_extend
    wire [63:0] d = rsp.rdata[i];
    always_comb begin
      case (fn_q)
        0: rsp_result[i] = {{56{d[7]}}, d[7:0]};
        1: rsp_result[i] = {{48{d[15]}}, d[15:0]};
        2: rsp_result[i] = {{32{fp_o || d[31]}}, d[31:0]};
        4: rsp_result[i] = {56'b0, d[7:0]};
        5: rsp_result[i] = {48'b0, d[15:0]};
        6: rsp_result[i] = {32'b0, d[31:0]};
        default: rsp_result[i] = d;
      endcase
    end
  end
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      req_valid <= 1'b0;
      pending_q <= '0;
      hold_valid_q <= 1'b0;
      hold_mask_q <= '0;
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
      if (!hold_valid_q && rsp_valid) begin
        pending_q <= pending_q & ~incoming_mask;
        if ((|incoming_mask) && !wb_ready_i) begin
          hold_valid_q <= 1'b1;
          hold_mask_q <= incoming_mask;
          hold_data_q <= rsp_result;
        end
      end else if (hold_valid_q && wb_ready_i) begin
        hold_valid_q <= 1'b0;
      end
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    if (rsp_valid) assert (rsp.lane_mask != 0 && (rsp.lane_mask & ~pending_q) == 0);
    if (issue_i) assert (ready_o && op_i.lane_mask != 0);
    if (hold_valid_q) assert (!rsp_ready && !ready_o && (|hold_mask_q));
  end
  assert property (@(posedge clk) disable iff (!rst_n)
    (|mask_o) && !wb_ready_i |=> (|mask_o) &&
    $stable({wid_o, rd_o, fp_o, mask_o, result_o}));
`endif
endmodule
