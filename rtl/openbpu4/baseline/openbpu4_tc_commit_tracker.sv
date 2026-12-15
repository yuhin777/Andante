// A record owns one barrier arrival until the edge on which it delivers.
module openbpu4_tc_commit_tracker import openbpu4_pkg::*; (
  input logic clk, rst_n, cta_clear,
  input logic commit_req_valid,
  output logic commit_req_ready,
  input commit_req_t commit_req,
  input logic mma_admit_fire,
  input logic [2:0] mma_admit_wid,
  input logic [1:0] mma_admit_rec,
  input logic [3:0] engine_done_mask,
  output logic [7:0] commit_deliver_valid,
  output logic [7:0][3:0] commit_deliver_slot,
  output logic [15:0][3:0] commit_slot_count,
  output logic commit_any_live
);
  logic [7:0] occupied_q;
  logic [7:0][3:0] slot_q, pending_q, uncommitted_q, uncommitted_d;
  logic [2:0] free_id;
  logic accept;

  assign commit_req_ready = !(&occupied_q);
  assign accept = commit_req_valid && commit_req_ready;
  assign commit_any_live = (|occupied_q) || (|uncommitted_q);
  assign commit_deliver_slot = slot_q;

  // Only pre-edge free IDs participate. A delivery cannot bypass allocation.
  always_comb begin
    free_id = '0;
    for (int r = 7; r >= 0; r--) begin
      commit_deliver_valid[r] = occupied_q[r] && pending_q[r] == '0;
      if (!occupied_q[r]) free_id = 3'(r);
    end
  end

  // Reserve through the delivery edge. Count each slot's eight pre-edge
  // matches independently so the records do not form a chain of adders.
  for (genvar s = 0; s < 16; ++s) begin : gen_count
    logic [7:0] members;
    for (genvar r = 0; r < 8; ++r)
      assign members[r] = occupied_q[r] && slot_q[r] == 4'(s);
    assign commit_slot_count[s] = 4'($countones(members));
  end

  always_comb begin
    for (int w = 0; w < 8; w++) uncommitted_d[w] = uncommitted_q[w] & ~engine_done_mask;
    if (accept) uncommitted_d[commit_req.wid] = '0;
    if (mma_admit_fire) uncommitted_d[mma_admit_wid][mma_admit_rec] = 1'b1;
  end

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      occupied_q <= '0;
      slot_q <= '0;
      pending_q <= '0;
      uncommitted_q <= '0;
    end else begin
      uncommitted_q <= uncommitted_d;
      for (int r = 0; r < 8; r++) begin
        if (accept && free_id == 3'(r)) begin
          occupied_q[r] <= 1'b1;
          slot_q[r] <= commit_req.bar_slot;
          // A concurrent admission belongs to the next snapshot.
          pending_q[r] <= uncommitted_q[commit_req.wid] & ~engine_done_mask;
        end else if (commit_deliver_valid[r]) begin
          occupied_q[r] <= 1'b0;
          slot_q[r] <= '0;
          pending_q[r] <= '0;
        end else begin
          pending_q[r] <= pending_q[r] & ~engine_done_mask;
        end
      end
    end
  end

`ifndef SYNTHESIS
  // Check the parallel reductions against ordered reservation insertion.
  logic [15:0][3:0] reserved;
  always_comb begin
    reserved = '0;
    for (int r = 0; r < 8; ++r)
      if (occupied_q[r]) reserved[slot_q[r]] = reserved[slot_q[r]] + 4'd1;
  end
  assert property (@(posedge clk) disable iff (!rst_n) reserved == commit_slot_count);
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |-> !commit_any_live);
  assert property (@(posedge clk) disable iff (!rst_n) accept |-> !occupied_q[free_id]);
  assert property (@(posedge clk) disable iff (!rst_n)
                   mma_admit_fire |-> !engine_done_mask[mma_admit_rec]);
  for (genvar r = 0; r < 8; r++) begin : gen_retire
    assert property (@(posedge clk) disable iff (!rst_n) commit_deliver_valid[r] |=> !occupied_q[r]);
  end
`endif
endmodule
