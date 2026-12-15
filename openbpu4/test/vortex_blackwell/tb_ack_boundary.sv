// L_ACK=16 with a continuous stream to a single bank.
`default_nettype none

module ack_boundary_case
  import vbw_pkg::*;
#(parameter bit TEST_STALLS = 1'b0) (
  input logic clk,
  input logic rst_n,
  output logic done
);
  localparam int LATENCY = 16;
  localparam int WRITES  = 80;
  localparam int TAG_W   = $bits(vbw_tc_wr_tag_t);

  logic [TMEM_BANKS-1:0] wr_valid, wr_ready, ack_valid;
  logic [TMEM_BANKS-1:0][TAG_W-1:0] wr_tag, ack_tag;
  logic [TMEM_BANKS-1:0] ack_stall;
  int edge_count, sent, received;

  assign wr_valid  = 16'(sent < WRITES);
  assign wr_tag    = (TMEM_BANKS*TAG_W)'(TAG_W'(sent));
  // With sixteen outstanding writes, stop ACKs for six edges. Further
  // grants must stop until the first returning credit can transfer.
  assign ack_stall = 16'(TEST_STALLS && edge_count >= 48 && edge_count < 54);

  vbw_tmem_partition #(
    .L_ACK(LATENCY), .ENABLE_TEST_STALLS(TEST_STALLS)
  ) dut (
    .clk, .rst_n,
    .tc_rd_req_valid('0), .tc_rd_req_ready(), .tc_rd_req_addr('0),
    .tc_rd_req_tag('0), .tc_rd_rsp_valid(), .tc_rd_rsp_ready('1),
    .tc_rd_rsp_data(), .tc_rd_rsp_tag(),
    .tc_wr_req_valid(wr_valid), .tc_wr_req_ready(wr_ready), .tc_wr_req_addr('0),
    .tc_wr_req_data('0), .tc_wr_req_cell_en('1), .tc_wr_req_tag(wr_tag),
    .tc_wr_ack_valid(ack_valid), .tc_wr_ack_ready('1), .tc_wr_ack_tag(ack_tag),
    .win_rd_req_valid('0), .win_rd_req_ready(), .win_rd_req_addr('0),
    .win_rd_req_tag('0), .win_rd_rsp_valid(), .win_rd_rsp_ready('1),
    .win_rd_rsp_data(), .win_rd_rsp_tag(),
    .win_wr_req_valid('0), .win_wr_req_ready(), .win_wr_req_addr('0),
    .win_wr_req_data('0), .win_wr_req_cell_en('0), .win_wr_req_tag('0),
    .win_wr_ack_valid(), .win_wr_ack_ready('1), .win_wr_ack_tag(),
    .test_rd_stall_i('0), .test_rd_rsp_stall_i('0), .test_wr_stall_i('0),
    .test_wr_ack_stall_i(ack_stall), .tc_rd_grant_o(), .win_rd_grant_o(),
    .tc_wr_grant_o(), .win_wr_grant_o(), .same_word_defer_o()
  );

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      edge_count <= 0;
      received   <= 0;
      sent       <= 0;
      done       <= 1'b0;
    end else if (!done) begin
      logic expect_grant, expect_ack;
      expect_grant = sent < WRITES && !ack_stall[0];
      expect_ack   = edge_count >= LATENCY && !ack_stall[0];
      if ((wr_valid & wr_ready) !== 16'(expect_grant) ||
          ack_valid !== 16'(expect_ack)) begin
        $fatal(1, "L_ACK=16 stalls=%b edge=%0d grant=%h expected=%b ACK=%h expected=%b",
               TEST_STALLS, edge_count, wr_valid & wr_ready, expect_grant, ack_valid, expect_ack);
      end
      edge_count <= edge_count + 1;
      if (wr_valid[0] && wr_ready[0]) sent <= sent + 1;
      if (ack_valid[0]) begin
        if (ack_tag[0] !== TAG_W'(received))
          $fatal(1, "L_ACK=16 ACK tag %0d expected %0d", ack_tag[0], received);
        received <= received + 1;
        if (received == WRITES - 1) begin
          $display("  PASS L_ACK=16 stalls=%b first ACK=16, %0d ordered writes, final ACK=%0d",
                   TEST_STALLS, WRITES, edge_count);
          done <= 1'b1;
        end
      end
    end
  end
endmodule

module tb_ack_boundary;
  bit clk;
  always #5 clk = ~clk;
  logic rst_n;
  logic prod_done, injected_done;
  ack_boundary_case prod (.clk, .rst_n, .done(prod_done));
  ack_boundary_case #(.TEST_STALLS(1'b1)) injected (.clk, .rst_n, .done(injected_done));

  initial begin
    rst_n = 1'b0;
    repeat (2) @(negedge clk);
    rst_n = 1'b1;
    repeat (110) @(negedge clk);
    if (!(prod_done && injected_done)) $fatal(1, "Timed out waiting for ACKs");
    $display("PASS tb_ack_boundary");
    $finish;
  end
endmodule

`default_nettype wire
