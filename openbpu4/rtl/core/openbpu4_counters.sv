// Counters survive local fault cancellation. Sum fields independently so a
// 32-bit wrap cannot carry into a neighboring counter in the AXI-Lite bank.
module openbpu4_counters import openbpu4_pkg::*; (
  input logic clk, clear_i, enable_i, cta_active_i,
  input core_perf_t events_i,
  input logic store_i,
  output core_perf_t totals_o, snapshot_o
);
  localparam int Words = $bits(core_perf_t) / 32;
  core_perf_t current_q, current_next, total_next;
  logic timing_q;
  logic [31:0] age_q, interval;
  always_comb begin
    interval = timing_q ? age_q + 1'b1 : 32'd1;
    for (int i = 0; i < Words; i++) begin
      current_next[i*32 +: 32] = current_q[i*32 +: 32] + events_i[i*32 +: 32];
      total_next[i*32 +: 32] = totals_o[i*32 +: 32] + events_i[i*32 +: 32];
    end
    if (cta_active_i && store_i && (timing_q || events_i.mma_commands != 0)) begin
      current_next.mma_to_store_cycles = interval;
      total_next.mma_to_store_cycles = totals_o.mma_to_store_cycles +
                                       interval - current_q.mma_to_store_cycles;
    end
  end
  always_ff @(posedge clk) begin
    if (clear_i) begin
      totals_o <= '0;
      current_q <= '0;
      snapshot_o <= '0;
      timing_q <= 1'b0;
      age_q <= '0;
    end else if (enable_i) begin
      // Warp 0 can issue commands between CTAs. Only the run bank counts
      // those events. The releasing CTA still owns the close-ack edge.
      totals_o <= total_next;
      if (events_i.cta_releases != 0) begin
        snapshot_o <= current_next;
        current_q <= '0;
        timing_q <= 1'b0;
      end else if (cta_active_i) begin
        current_q <= current_next;
        if (events_i.mma_commands != 0) timing_q <= 1'b1;
        age_q <= interval;
      end
    end
  end
endmodule
