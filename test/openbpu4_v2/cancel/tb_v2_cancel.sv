// Direct Fetch and a Folded probe compete for SMEM during a TMA write.
// The detecting edge clears the fabric and Tensor. The TMA engine sees
// the registered core reset one edge later, as in the async subsystem.
module tb_v2_cancel import openbpu4_pkg::*; ();
  logic clk, rst_n, abort_run, cta_clear;
  wire local_rst_n = rst_n && !abort_run;
  logic cmd_valid, cmd_ready, busy, cmd_gen;
  mma_cmd_t cmd;
  logic slice_valid, slice_gen;
  logic [1:0] slice_rec;
  logic [2:0] slice_idx;
  logic [3:0][255:0] slice_data;
  logic tc_smem_rd_intent_o, tc_smem_rd_req_valid, tc_smem_rd_req_ready;
  logic tc_smem_rd_rsp_valid, tc_smem_rd_rsp_ready;
  tc_smem_rd_req_t tc_smem_rd_req;
  tc_smem_rd_rsp_t tc_smem_rd_rsp;
  logic tma_issue_req_valid, tma_issue_req_ready;
  tma_issue_req_t tma_issue_req;
  logic tma_l2_rd_req_valid, tma_l2_rd_rsp_valid, tma_l2_rd_rsp_ready;
  tma_l2_rd_req_t tma_l2_rd_req;
  tma_l2_rd_rsp_t tma_l2_rd_rsp;
  logic tma_smem_wr_valid, tma_smem_wr_ready, tma_smem_wr_ack_valid;
  logic [8:0] tma_smem_wr_row;
  logic [1023:0] tma_smem_wr_data;
  logic [1:0] tma_smem_wr_tag, tma_smem_wr_ack_tag;
  logic tma_complete_tx_valid, tma_drained_o, smem_drained_o;
  logic [15:0][12:0] tma_pending_lines_o;
  tma_complete_tx_t tma_complete_tx;

  localparam logic [8:0] Descriptor = 9'd511;
  logic probe, fold_intent, fold_valid, fold_ready, fold_rsp_valid;
  logic fold_done, fold_ok, fold_complete;
  logic [9:0] fold_next;
  logic [511:0] fold_desc;
  logic [1023:0] fold_rsp;

  openbpu4_fold_ctrl fold (
    .clk, .rst_n, .abort_i(abort_run), .rows_i(11'd2), .ddr_bytes_i(64'd65536),
    .next_o(fold_next), .complete_o(fold_complete),
    .probe_i(probe), .start_i(fold_done && fold_ok), .reject_i(1'b0),
    .done_o(fold_done), .ok_o(fold_ok), .smem_intent_o(fold_intent),
    .smem_valid_o(fold_valid), .smem_ready_i(fold_ready),
    .smem_rsp_valid_i(fold_rsp_valid), .smem_rsp_i(fold_rsp),
    .desc_o(fold_desc), .active_tile_o()
  );
  openbpu4_direct_fetch direct (
    .rst_n(local_rst_n), .cmd_rec(2'd2), .live_records(4'b0100),
    .live_gen({4{cmd_gen}}), .slice_ready(1'b1), .*
  );
  openbpu4_tma_engine tma (
    .tma_l2_rd_req_ready(1'b1), .tma_desc_wr_valid(1'b0), .tma_desc_wr('0),
    .tma_desc_valid_o(), .tma_desc_o(), .tma_bar_slot_busy_o(), .*
  );
  openbpu4_smem_fabric #(.ENABLE_IDX(1'b1)) fabric (
    .rst_n(local_rst_n), .tc_smem_rd_req_valid(tc_smem_rd_intent_o),
    .idx_smem_rd_req_valid(fold_intent), .idx_smem_rd_req(Descriptor),
    .idx_smem_rd_req_ready(fold_ready), .idx_smem_rd_rsp_valid(fold_rsp_valid),
    .idx_smem_rd_rsp(fold_rsp), .idx_smem_wr_valid(1'b0),
    .idx_smem_wr('0), .idx_smem_wr_ready(), .idx_smem_wr_ack_valid(), .idx_store_o(),
    .lsu_smem_req_valid(1'b0), .lsu_smem_req('0), .lsu_smem_req_ready(),
    .lsu_smem_rsp_ready(1'b1), .lsu_smem_rsp_valid(), .lsu_smem_rsp(),
    .smem_lsu_wr_drained_o(), .*
  );

  localparam logic [8:0] Base = 9'd7, Pitch = 9'd5;
  logic [1023:0] memory [512];
  logic [255:0] panel [16];
  int clocks, reads, slices;

  // Check accepted traffic at g and tag, data and byte credit at g+1.
  // Sample old contents first, even when another row writes in parallel.
  task automatic tick;
    logic rd, wr, idx;
    logic [4:0] read_tag;
    logic [1:0] write_tag;
    logic [1023:0] expected;
    #1;
    rd = tc_smem_rd_req_valid && tc_smem_rd_req_ready;
    idx = fold_valid && fold_ready;
    wr = tma_smem_wr_valid && tma_smem_wr_ready;
    read_tag = tc_smem_rd_req.tag;
    write_tag = tma_smem_wr_tag;
    expected = memory[idx ? Descriptor : tc_smem_rd_req.line];
    assert (fabric.idx_read_fire == idx && !(rd && idx));
    if (fold_done) assert (fold_ok && fold_desc == memory[Descriptor][511:0]);
    assert (fabric.tc_fire == rd && fabric.tma_fire == wr);
    assert (fabric.read_enable == {32{rd || idx}} && fabric.write_enable == {32{wr}});
    if (rd) begin
      assert (reads < 16 && tc_smem_rd_req.line == Base + 9'(reads)*Pitch);
      assert (read_tag == {2'd2,1'b1,cmd_gen,1'b1});
      panel[reads] = expected[255:0];
      reads++;
    end
    if (wr) memory[tma_smem_wr_row] = tma_smem_wr_data;
    if (slice_valid) begin
      assert (reads == 16 && slices < 4 && slice_rec == 2 && slice_gen == cmd_gen);
      assert (slice_idx == 3'(slices));
      for (int j = 0; j < 4; j++) assert (slice_data[j] == panel[4*slices+j]);
      slices++;
    end
    clk = 1;
    #2;
    clk = 0;
    #1;
    assert (tc_smem_rd_rsp_valid == rd && tma_smem_wr_ack_valid == wr);
    assert (tma_complete_tx_valid == wr);
    assert (fold_rsp_valid == idx);
    if (idx) assert (fold_rsp == expected);
    if (rd) assert (tc_smem_rd_rsp == {expected, read_tag} && tc_smem_rd_rsp_ready);
    if (wr) assert (tma_smem_wr_ack_tag == write_tag && tma_complete_tx == {4'd14,17'd128});
    clocks++;
    if (clocks > 2000) $fatal(1, "cancel test timeout");
  endtask

  task automatic offer_panel;
    assert (cmd_ready && !fold_complete && fold_next == 0);
    probe = 1;
    cmd_gen = !cmd_gen;
    cmd_valid = 1;
    reads = 0;
    slices = 0;
  endtask

  task automatic finish_panel;
    while (busy) tick();
    assert (reads == 16 && slices == 4 && tma_drained_o && smem_drained_o);
    assert (tma_pending_lines_o == '0);
    assert (fold_complete && fold_next == 512);
    rst_n = 0;
    tick();
    rst_n = 1;
    #1;
  endtask

  // Return the two 64-byte beats in reverse order. The second reply and
  // the new Direct Fetch descriptor can land on the same edge.
  task automatic transfer(input logic [8:0] row, input logic [7:0] stamp, input logic race);
    logic [1023:0] data;
    logic [1:0][2:0] tags;
    for (int j = 0; j < 32; j++) data[32*j+:32] = {stamp, row, 10'h155, 5'(j)};
    if (row == Descriptor)
      data = {704'd0, 32'd2, 32'd1, 32'd10, 32'd1, DdrBase + 64'd16384,
              DdrBase + 64'd12288, DdrBase};
    tma_issue_req = {DdrBase, row, 10'd1, 1'b1, 4'd14};
    tma_issue_req_valid = 1;
    #1;
    assert (tma_issue_req_ready && tma_drained_o);
    tick();
    tma_issue_req_valid = 0;
    for (int j = 0; j < 2; j++) begin
      while (!tma_l2_rd_req_valid) tick();
      assert (tma_l2_rd_req.line_addr == DdrBase[63:6] + 58'(j));
      tags[j] = tma_l2_rd_req.burst_tag;
      tick();
    end
    assert (tma_l2_rd_rsp_ready && tags[0] != tags[1]);
    tma_l2_rd_rsp_valid = 1;
    tma_l2_rd_rsp = {tags[1], data[1023:512], 1'b0};
    tick();
    assert (!tma_smem_wr_valid);
    tma_l2_rd_rsp = {tags[0], data[511:0], 1'b0};
    if (race) offer_panel();
    tick();
    tma_l2_rd_rsp_valid = 0;
    cmd_valid = 0;
    probe = 0;
    assert (tma_smem_wr_valid && tma_smem_wr_row == row && tma_smem_wr_data == data);
    assert (tma_pending_lines_o[14] == 1);
    if (!race) begin
      assert (tma_smem_wr_ready);
      tick();
      tick();
      assert (tma_drained_o && smem_drained_o);
    end
  endtask

  // Direct Fetch wins the first read. Folded takes the gap one edge later.
  // Kill on the TC grant (1), TC return and Folded grant (2), or Folded
  // return (3). A zero selects the normal transaction.
  task automatic collide(input logic same, input int kill, input logic [7:0] stamp);
    logic [8:0] row;
    row = same ? Base : Base + Pitch;
    transfer(row, stamp, 1'b1);
    assert (tc_smem_rd_req_valid && tc_smem_rd_req_ready && tc_smem_rd_req.line == Base);
    assert (tma_smem_wr_ready == !same && fold_valid && !fold_ready);
    if (kill != 1) begin
      tick();
      assert (tc_smem_rd_rsp_valid && !tc_smem_rd_req_valid);
      assert (tma_smem_wr_valid == same && tma_smem_wr_ready);
      assert (tma_smem_wr_ack_valid == !same && fold_valid && fold_ready);
    end
    if (kill == 3) begin
      tick();
      assert (fold_rsp_valid && !fold_intent && !fold_done);
    end
    if (kill == 0) begin
      finish_panel();
    end else begin
      abort_run = 1;
      #1;
      if (kill == 1) begin
        assert (tc_smem_rd_intent_o && fabric.read_addr == {32{Base}});
        if (!same) assert (fabric.write_addr == {32{row}});
      end
      if (kill == 2) assert (fold_intent && fabric.read_addr == {32{Descriptor}});
      assert (!fold_ready && !fold_valid);
      assert (!tc_smem_rd_req_valid && !tc_smem_rd_req_ready && !tma_smem_wr_ready);
      assert (!slice_valid && !fabric.lsu_smem_req_ready && !fabric.idx_smem_rd_req_ready);
      tick();
      assert (!busy && !tc_smem_rd_intent_o && !slice_valid && smem_drained_o);
      assert (!fold_done && !fold_intent && !fold_complete);
      if (kill == 1 || (same && kill == 2)) assert (tma_smem_wr_valid && tma_pending_lines_o[14] == 1);
      rst_n = 0;
      tick();
      assert (tma_drained_o && tma_pending_lines_o == '0);
      abort_run = 0;
      rst_n = 1;
      #1;
      assert (!tc_smem_rd_rsp_valid && !tma_smem_wr_ack_valid && !tma_complete_tx_valid);
    end
    // Read back all 16 lines, including a contested row and its neighbor,
    // using a new generation. SMEM contents survive a canceled transfer.
    offer_panel();
    tick();
    cmd_valid = 0;
    probe = 0;
    finish_panel();
  endtask

  initial begin
    clk = 0;
    rst_n = 0;
    abort_run = 0;
    cta_clear = 0;
    cmd_valid = 0;
    probe = 0;
    cmd_gen = 0;
    tma_issue_req_valid = 0;
    tma_l2_rd_rsp_valid = 0;
    clocks = 0;
    cmd = '0;
    cmd.layout = 3'd2;
    cmd.n_code = 2'd1;
    cmd.pitch = Pitch[5:0];
    cmd.b_offset = {Base,7'd0};
    repeat (2) tick();
    rst_n = 1;
    for (int j = 0; j < 16; j++) transfer(Base + 9'(j)*Pitch, 8'(j), 1'b0);
    transfer(Descriptor, 0, 1'b0);
    for (int k = 0; k < 4; k++) begin
      collide(1'b1, k, 8'h40 + 8'(k));
      collide(1'b0, k, 8'h80 + 8'(k));
    end
    $display("PASS Direct Fetch, Folded and TMA, same and different rows, kill at grant and return, recovery");
    $finish;
  end
endmodule
