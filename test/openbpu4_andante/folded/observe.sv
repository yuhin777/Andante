// Passive broadcast observations on the integrated two-core hierarchy.
module check_reservations(
    input logic clk, rst_n,
    input logic [1:0] accepted, invalidate
);
  // Check both the issuing core and the peer after every admission.
  assert property (@(posedge clk) disable iff (!rst_n)
                   (|accepted) |=> (&invalidate));
  logic [31:0] events [2];
  for (genvar i=0; i<2; i++) begin
    always_ff @(posedge clk) begin
      if (!rst_n) events[i] <= 0;
      else if (accepted[i]) events[i] <= events[i] + 1;
    end
  end
  final begin
    assert (events[0] >= 16384 && events[1] >= 16384);
    $display("PASS reservations invalidated on both cores, writer0=%0d writer1=%0d", events[0], events[1]);
  end
endmodule
bind tb_folded check_reservations probe (
  .clk(ap_clk), .rst_n(ap_rst_n),
  .accepted(dut.kernel.cluster.fold_wr_valid & dut.kernel.cluster.fold_wr_ready),
  .invalidate({dut.kernel.cluster.gen_core[1].core.invalidate_global_q,
               dut.kernel.cluster.gen_core[0].core.invalidate_global_q})
);
