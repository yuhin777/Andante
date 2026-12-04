// Passive monitor. Cycle zero is the first rising edge out of reset, as at WBU.
module openbpu4_completion_monitor (
  input logic clk, rst_n, barrier_valid, barrier_ready
);
  logic [63:0] cycle_q;
  always_ff @(posedge clk) begin
    if (!rst_n) cycle_q <= '0;
    else begin
      cycle_q <= cycle_q + 64'd1;
      if (barrier_valid && barrier_ready) $display("OB4_DONE cycle=%0d", cycle_q);
    end
  end
endmodule

bind openbpu4_tc openbpu4_completion_monitor completion_monitor (.*);
