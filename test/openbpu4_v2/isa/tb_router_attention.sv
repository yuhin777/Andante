// Compare the four-port paired router with the eight-port 44de0b4 router.
// One instruction broadcasts to the eight ports and every reply transfers.
module tb_router_attention import openbpu4_pkg::*; #(parameter bit ENABLE_FOLD = 1'b0) ();
  localparam logic [4:0] Commit = 5'h01, Store = 5'h07, Smem = 5'h0e, Gmem = 5'h0f, Fold = 5'h19;
  logic clk = 0, rst_n = 0;
  logic [7:0] req_valid;
  custom2_req_t [7:0] req;
  logic lsu_smem_store_inflight_i, lsu_gmem_store_inflight_i, cta_close_req_i;
  logic idx_probe_done, idx_probe_ok, commit_req_ready, win_cmd_ready, mma_live_wr_overlap;
  logic l1d_fence_req_ready, l1d_fence_done_i;
  logic [15:0] bar_can_arrive_i;

`define ROUTER_PEERS \
    .clk, .rst_n, .ddr_bytes_i(64'h4000000), .req_valid, .req, .req_ready(), \
    .rsp_ready('1), .rsp_valid(), .rsp(), .warp_waiting_o(), .warp_woke_o(), \
    .lsu_smem_store_inflight_i, .lsu_gmem_store_inflight_i, .cta_close_req_i, \
    .cta_close_ack_o(), .cta_clear_o(), .fold_next_i('0), .idx_probe_done, .idx_probe_ok, \
    .idx_busy_i('0), .idx_drained_i('1), .dot_empty_i('1), .idx_claimable_i('0), \
    .bar_parity_i('0), .idx_locked_i('0), .idx_probe_req(), .idx_probe_abort(), \
    .idx_start_valid(), .idx_start(), .idx_step1_reject_o(), .idx_pending_o(), \
    .mma_cmd_valid(), .mma_cmd_ready('1), .mma_cmd(), .win_qry_rg(), .win_qry_col(), \
    .win_qry_is_ld16(), .mma_live_rd_overlap('0), .mma_live_wr_overlap, .mma_any_live_i('0), \
    .commit_req_valid(), .commit_req_ready, .commit_req(), .commit_any_live_i('0), \
    .vec_cmd_valid(), .vec_cmd(), .vec_cmd_ready('1), .vec_hazard('0), .vec_busy('0), \
    .vec_done('0), .vec_active('0), .vec_slot_live('0), .vec_slot_wid('0), .valid_map_i('1), \
    .mma_valid_set_en(), .mma_valid_d_rg(), .mma_valid_d_col(), .mma_valid_n_code(), \
    .tmem_drained_i('1), .win_cmd_valid(), .win_cmd_ready, .win_cmd(), .win_active_i('0), \
    .win_drained_i(win_cmd_ready), .tma_desc_wr_valid(), .tma_desc_wr(), .tma_desc_valid_i('0), \
    .tma_desc_i('0), .tma_issue_req_valid(), .tma_issue_req_ready('1), .tma_issue_req(), \
    .tma_pending_lines_i('0), .tma_drained_i('1), .memory_pending_o(), .bar_router_req_valid(), \
    .bar_router_req(), .bar_router_rsp('0), .bar_tx_bytes_i('0), .bar_valid_i('1), \
    .bar_can_arrive_i, .bar_warp_waiting_i('0), .bar_warp_woke_i('0), .bar_drained_i('1), \
    .smem_lsu_wr_drained_i('1), .smem_drained_i('1), .smem_fence_fire_o(), \
    .l1d_fence_req_valid(), .l1d_fence_req_ready, .l1d_fence_done_i

  openbpu4_cmd_router #(.ATTENTION_ONLY(1'b1), .COMPACT_STATUS(1'b1), .ENABLE_VEC(1'b1),
                        .ENABLE_DIRECT(1'b1), .ENABLE_K32(1'b1), .ENABLE_FOLD(ENABLE_FOLD))
    dut (`ROUTER_PEERS);
  reference_cmd_router #(.COMPACT_STATUS(1'b1), .ENABLE_VEC(1'b1),
                         .ENABLE_DIRECT(1'b1), .ENABLE_K32(1'b1), .ENABLE_FOLD(ENABLE_FOLD))
    orig (`ROUTER_PEERS);
`undef ROUTER_PEERS

  always_ff @(posedge clk) if (rst_n) begin
    assert ($onehot0(req_valid) && (req_valid & ~dut.req_ready) == 0);
    assert (dut.req_ready == (orig.req_ready & 8'h0f) && dut.rsp_valid == orig.rsp_valid &&
            dut.rsp_valid[7:4] == 0 && dut.held_valid_q == 0 && dut.req_q[7:4] == 0);
    for (int w = 0; w < 4; w++)
      if (dut.rsp_valid[w]) assert (dut.rsp[w] == orig.rsp[w]);
    // The reference cursor may be four, wrapping over four inactive ports.
    assert (dut.rr_q == {1'b0, orig.rr_q[1:0]} && orig.rr_q <= 4 &&
            dut.probe_rr_q == {1'b0, orig.probe_rr_q[1:0]} && orig.probe_rr_q <= 4);
    assert (dut.grant == orig.grant && dut.pending_q == orig.pending_q &&
            dut.query_q == orig.query_q && dut.query_pick == orig.query_pick &&
            dut.owns == orig.owns && dut.warp_waiting_o == orig.warp_waiting_o &&
            dut.warp_woke_o == orig.warp_woke_o && dut.memory_pending_o == orig.memory_pending_o &&
            dut.cta_close_ack_o == orig.cta_close_ack_o && dut.cta_clear_o == orig.cta_clear_o);
    assert (dut.smem_fence_fire_o == orig.smem_fence_fire_o &&
            dut.l1d_fence_req_valid == orig.l1d_fence_req_valid &&
            dut.commit_req_valid == orig.commit_req_valid && dut.win_cmd_valid == orig.win_cmd_valid &&
            dut.idx_pending_o == orig.idx_pending_o && dut.idx_probe_req == orig.idx_probe_req &&
            dut.idx_probe_abort == orig.idx_probe_abort && dut.idx_start_valid == orig.idx_start_valid &&
            dut.idx_step1_reject_o == orig.idx_step1_reject_o);
    if (dut.commit_req_valid) assert (dut.commit_req == orig.commit_req);
    if (dut.win_cmd_valid) assert (dut.win_cmd == orig.win_cmd);
    if (dut.idx_start_valid) assert (dut.idx_start == orig.idx_start);
    assert (!(dut.vec_cmd_valid || dut.mma_cmd_valid || dut.tma_desc_wr_valid ||
              dut.tma_issue_req_valid || dut.bar_router_req_valid));
  end

  task automatic tick;
    #2 clk = 1;
    #2 clk = 0;
    #1;
  endtask
  task automatic offer(input logic [2:0] w, input logic [4:0] op, input logic [63:0] a = 0);
    req = {8{{op,5'd12 + 5'(w),8'hff,2'b11,a,64'd0}}};
    req_valid = 8'd1 << w;
    tick();
    req_valid = 0;
    #1;
  endtask
  task automatic reply(input logic [2:0] w, input logic [31:0] status,
                       input logic [1:0] flags = 0);
    #1;
    assert (dut.rsp_valid == (8'd1 << w) && dut.rsp[w] == {w,5'd12 + 5'(w),flags,status})
      else $fatal(1,"W%0d expected status %h flags %b got %h/%h",w,status,flags,dut.rsp_valid,dut.rsp[w]);
  endtask

  task automatic fences;
    // A full tracker and a stalled cache leave W3 eligible to park on SMEM.
    offer(0,Commit,3);
    offer(1,Gmem);
    assert (dut.grant == 0 && dut.memory_pending_o);
    lsu_smem_store_inflight_i = 1;
    offer(3,Smem);
    reply(3,0,1);
    assert (dut.smem_fence_fire_o && !dut.l1d_fence_req_valid);
    tick();
    assert (orig.rr_q == 4 && dut.rr_q == 0);
    commit_req_ready = 1;
    l1d_fence_req_ready = 1;
    lsu_smem_store_inflight_i = 0;
    reply(0,0);
    assert (dut.commit_req_valid && dut.commit_req == {3'd0,4'd3} &&
            !dut.l1d_fence_req_valid && dut.warp_woke_o == 8'h08);
    tick();
    reply(1,0,1);
    assert (dut.l1d_fence_req_valid && dut.memory_pending_o);
    tick();
    l1d_fence_done_i = 1;
    #1;
    assert (dut.warp_woke_o == 2 && !dut.memory_pending_o);
    tick();
    l1d_fence_done_i = 0;

    // Rejects bypass backpressure but may never pulse either fence.
    commit_req_ready = 0;
    bar_can_arrive_i[5] = 0;
    lsu_gmem_store_inflight_i = 1;
    offer(2,Gmem,1);
    reply(2,'1);
    assert (!dut.l1d_fence_req_valid);
    offer(3,Commit,5);
    reply(3,'1);
    assert (!dut.commit_req_valid);
    offer(0,Gmem);
    assert (dut.grant == 0 && dut.memory_pending_o);
    offer(1,Smem,1);
    reply(1,'1);
    assert (!dut.smem_fence_fire_o);
    tick();
    lsu_gmem_store_inflight_i = 0;
    reply(0,0,1);
    assert (dut.l1d_fence_req_valid);
    tick();
  endtask

  task automatic probe;
    offer(3,Fold,SmemBase + 64'hff80);
    if (ENABLE_FOLD) begin
      assert (dut.idx_probe_req && dut.rsp_valid == 0);
    end else reply(3,'1);
    tick();
    // The owner survives a competing Fold and a concurrent GMEM wake.
    offer(1,Fold,SmemBase + 64'hff80);
    l1d_fence_done_i = 1;
    reply(1,ENABLE_FOLD ? 32'd1 : 32'hffff_ffff);
    assert (dut.warp_woke_o == 1 && dut.idx_pending_o == ENABLE_FOLD &&
            dut.req_ready[3] == !ENABLE_FOLD && !dut.idx_probe_req);
    tick();
    l1d_fence_done_i = 0;
    if (ENABLE_FOLD) begin
      lsu_smem_store_inflight_i = 1;
      offer(2,Smem);
      reply(2,0,1);
      tick();
      lsu_smem_store_inflight_i = 0;
      idx_probe_done = 1;
      reply(3,'1);
      assert (dut.idx_probe_abort && !dut.req_ready[3] && dut.warp_woke_o == 4);
      tick();
      idx_probe_done = 0;
      assert (dut.req_ready[3] && !dut.idx_pending_o);
      offer(0,Fold,SmemBase + 64'hff80);
      assert (dut.idx_probe_req && dut.rsp_valid == 0);
      tick();
      idx_probe_done = 1;
      idx_probe_ok = 1;
      reply(0,0);
      assert (dut.idx_start_valid && dut.idx_start == 0);
      tick();
      idx_probe_done = 0;
      idx_probe_ok = 0;
    end
  endtask

  task automatic queries;
    mma_live_wr_overlap = 1;
    offer(3,Store,64'h1_0040);
    offer(0,Store,64'h2_0080);
    assert (dut.query_owner == 8 && dut.query_pick == 1 && dut.query_rotate && dut.grant == 0);
    tick();
    assert (orig.probe_rr_q == 4 && dut.probe_rr_q == 0 && dut.query_owner == 1);
    mma_live_wr_overlap = 0;
    reply(0,0,2);
    assert (dut.win_cmd_valid && dut.win_cmd.col == 128);
    tick();
    win_cmd_ready = 0;
    #1;
    assert (dut.query_owner == 8 && dut.rsp_valid == 0);
    tick();
    win_cmd_ready = 1;
    reply(3,0,2);
    assert (dut.win_cmd_valid && dut.win_cmd.col == 64);
    tick();
    assert (orig.probe_rr_q == 4 && dut.probe_rr_q == 0 && dut.query_owner == 0);
  endtask

  initial begin
    req = '0;
    req_valid = 0;
    cta_close_req_i = 0;
    lsu_smem_store_inflight_i = 0;
    lsu_gmem_store_inflight_i = 0;
    commit_req_ready = 0;
    bar_can_arrive_i = '1;
    l1d_fence_req_ready = 0;
    l1d_fence_done_i = 0;
    idx_probe_done = 0;
    idx_probe_ok = 0;
    win_cmd_ready = 1;
    mma_live_wr_overlap = 0;
    repeat (2) tick();
    rst_n = 1;
    fences();
    probe();
    queries();
    cta_close_req_i = 1;
    tick();
    assert (dut.req_ready == 0 && !dut.cta_close_ack_o);
    tick();
    assert (dut.cta_close_ack_o && dut.cta_clear_o && dut.req_ready == 8'h0f);
    cta_close_req_i = 0;
    tick();
    $display("PASS four-port Router vs 44de0b4, Fold=%b, arbitration, fences, wake, probe, query wrap", ENABLE_FOLD);
    $finish;
  end
endmodule
