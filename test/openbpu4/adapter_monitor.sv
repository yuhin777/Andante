// Passive monitor. Cycle zero is the first rising edge out of reset, as at WBU.
module openbpu4_completion_monitor (
  input logic clk, rst_n, barrier_valid, barrier_ready,
  input logic req_valid, req_ready, cmd_ready,
  input logic [1:0] req_op,
  input logic [31:0][31:0] req_rs1, req_rs2,
  input logic rec_accept_valid, rec_accept_id, rec_retire_valid, rec_retire_id
);
  logic [63:0] cycle_q;
  always_ff @(posedge clk) begin
    if (!rst_n) cycle_q <= '0;
    else begin
      cycle_q <= cycle_q + 64'd1;
      if (barrier_valid && barrier_ready) $display("OB4_DONE cycle=%0d", cycle_q);
      if (rec_accept_valid) $display("OB4_ACCEPT cycle=%0d id=%0d", cycle_q, rec_accept_id);
      if (rec_retire_valid) $display("OB4_RETIRE cycle=%0d id=%0d", cycle_q, rec_retire_id);
      if (req_valid && (req_op == 2'd1) && !req_ready && !cmd_ready)
        $display("OB4_FULL cycle=%0d a=%08x b=%08x", cycle_q, req_rs1[0], req_rs2[0]);
    end
  end
endmodule

bind openbpu4_tc openbpu4_completion_monitor completion_monitor (
  .rec_accept_valid(u_backend.rec_accept_valid),
  .rec_accept_id(u_backend.rec_accept_id),
  .rec_retire_valid(u_backend.rec_retire_valid),
  .rec_retire_id(u_backend.rec_retire_id),
  .*
);

// Log accepted port transactions, independently of the dependency tracker.
module openbpu4_tmem_monitor
  import vbw_pkg::*;
(
  input logic clk, rst_n,
  input logic [TMEM_BANKS-1:0] tc_wr_ack_valid, tc_rd_req_valid, tc_rd_req_ready,
  input vbw_tc_wr_tag_t [TMEM_BANKS-1:0] tc_wr_ack_tag,
  input vbw_tc_rd_tag_t [TMEM_BANKS-1:0] tc_rd_req_tag,
  input logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0] tc_rd_req_addr
);
  logic [63:0] cycle_q;
  always_ff @(posedge clk) begin
    if (!rst_n) cycle_q <= '0;
    else begin
      cycle_q <= cycle_q + 64'd1;
      for (int bank = 0; bank < TMEM_BANKS; bank++) begin
        if (tc_wr_ack_valid[bank])
          $display("OB4_ACK cycle=%0d id=%0d slice=%0d row=%0d bank=%0d", cycle_q,
                   tc_wr_ack_tag[bank].rec_id, tc_wr_ack_tag[bank].slice_idx,
                   tc_wr_ack_tag[bank].row_in_grp, bank);
        if (tc_rd_req_valid[bank] && tc_rd_req_ready[bank] && tc_rd_req_tag[bank].kind == TC_RD_C)
          $display("OB4_CREAD cycle=%0d id=%0d addr=%0d bank=%0d", cycle_q,
                   tc_rd_req_tag[bank].rec_id, tc_rd_req_addr[bank], bank);
      end
    end
  end
endmodule

bind vbw_subsystem_top openbpu4_tmem_monitor tmem_monitor (.*);
