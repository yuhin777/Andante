// Exercise the five control modules together. Stand-ins for SIMT, tensor and
// L2 drive only the interfaces that cross this boundary.
module tb_control import openbpu4_pkg::*; #(parameter bit ENABLE_IDX = 1'b0) ();
  logic clk, rst_n;
  logic [63:0] ddr_bytes_i;
  logic [7:0] req_valid, req_ready, rsp_valid, rsp_ready;
  custom2_req_t [7:0] req;
  custom2_sync_rsp_t [7:0] rsp;
  logic [7:0] warp_waiting_o, warp_woke_o;
  logic lsu_smem_store_inflight_i, lsu_gmem_store_inflight_i;
  logic cta_close_req_i, cta_close_ack_o, cta_clear_o;

  logic mma_cmd_valid, mma_cmd_ready, mma_any_live_i, mma_admit_fire;
  mma_cmd_t mma_cmd;
  logic [2:0] mma_admit_wid;
  logic [1:0] mma_admit_rec;
  logic [3:0] engine_done_mask;
  logic [1:0] win_qry_rg, mma_valid_d_rg, mma_valid_n_code;
  logic [8:0] win_qry_col, mma_valid_d_col;
  logic win_qry_is_ld16, mma_live_rd_overlap, mma_live_wr_overlap, mma_valid_set_en;
  logic commit_req_valid, commit_req_ready, commit_any_live_i;
  commit_req_t commit_req;
  logic [7:0] commit_deliver_valid;
  logic [7:0][3:0] commit_deliver_slot;
  logic [15:0][3:0] commit_slot_count;
  logic [3:0][511:0] valid_map_i;
  logic tmem_drained_i, win_cmd_valid, win_cmd_ready, win_drained_i;
  win_cmd_t win_cmd;
  win_active_t win_active_i;

  logic tma_desc_wr_valid, tma_issue_req_valid, tma_issue_req_ready, tma_drained_i;
  tma_desc_wr_t tma_desc_wr;
  logic [7:0] tma_desc_valid_i;
  tma_desc_t [7:0] tma_desc_i;
  tma_issue_req_t tma_issue_req;
  logic [15:0][12:0] tma_pending_lines_i;
  logic [15:0] tma_bar_slot_busy_i;
  logic tma_l2_rd_req_valid, tma_l2_rd_req_ready, tma_l2_rd_rsp_valid, tma_l2_rd_rsp_ready;
  tma_l2_rd_req_t tma_l2_rd_req;
  tma_l2_rd_rsp_t tma_l2_rd_rsp;
  logic tma_smem_wr_valid, tma_smem_wr_ready, tma_smem_wr_ack_valid, tma_complete_tx_valid;
  logic [8:0] tma_smem_wr_row;
  logic [1023:0] tma_smem_wr_data;
  logic [1:0] tma_smem_wr_tag, tma_smem_wr_ack_tag;
  tma_complete_tx_t tma_complete_tx;
  logic bar_router_req_valid, bar_drained_i;
  bar_router_req_t bar_router_req;
  bar_router_rsp_t bar_router_rsp;
  logic [15:0][24:0] bar_tx_bytes_i;
  logic [15:0] bar_valid_i, bar_can_arrive_i, phase_flip_o;
  logic [7:0] bar_warp_waiting_i, bar_warp_woke_i;
  logic smem_lsu_wr_drained_i, smem_drained_i;
  logic smem_fence_fire_o;
  logic l1d_fence_req_valid, l1d_fence_req_ready, l1d_fence_done_i;
  logic tc_smem_rd_req_valid, tc_smem_rd_req_ready, tc_smem_rd_rsp_valid, tc_smem_rd_rsp_ready;
  tc_smem_rd_req_t tc_smem_rd_req;
  tc_smem_rd_rsp_t tc_smem_rd_rsp;
  logic lsu_smem_req_valid, lsu_smem_req_ready, lsu_smem_rsp_valid, lsu_smem_rsp_ready;
  lsu_smem_req_t lsu_smem_req;
  lsu_smem_rsp_t lsu_smem_rsp;

  logic memory_pending_o;
  logic idx_probe_done, idx_probe_ok, idx_busy_i, idx_drained_i, dot_empty_i;
  logic [15:0] idx_claimable_i, bar_parity_i, idx_locked_i;
  logic idx_probe_req, idx_probe_abort, idx_start_valid, idx_step1_reject_o, idx_pending_o;
  idx_start_t idx_start;
  logic idx_arrive_valid, idx_waiter_wake_o;
  logic [3:0] idx_arrive_slot;
  logic idx_smem_rd_req_valid, idx_smem_rd_req_ready, idx_smem_rd_rsp_valid;
  logic [8:0] idx_smem_rd_req;
  logic [1023:0] idx_smem_rd_rsp;
  logic idx_smem_wr_valid, idx_smem_wr_ready, idx_smem_wr_ack_valid, idx_store_o;
  idx_smem_wr_req_t idx_smem_wr;

  openbpu4_cmd_router #(.ENABLE_IDX(ENABLE_IDX)) router (
    .vec_cmd_valid(), .vec_cmd(), .vec_cmd_ready(1'b0), .vec_hazard(1'b0),
    .vec_busy(1'b0), .vec_done(1'b0), .vec_active('0), .vec_slot_live('0), .vec_slot_wid('0),
    .fold_next_i(10'd512), .*);
  openbpu4_tc_commit_tracker tracker (
    .cta_clear(cta_clear_o), .commit_any_live(commit_any_live_i), .*
  );
  openbpu4_barrier_unit #(.ENABLE_IDX(ENABLE_IDX)) barriers (
    .idx_claimable_o(idx_claimable_i), .bar_parity_o(bar_parity_i), .idx_locked_o(idx_locked_i),
    .cta_clear(cta_clear_o), .commit_slot_count_i(commit_slot_count),
    .bar_valid_o(bar_valid_i), .bar_can_arrive_o(bar_can_arrive_i),
    .bar_tx_bytes_o(bar_tx_bytes_i), .warp_waiting_o(bar_warp_waiting_i),
    .warp_woke_o(bar_warp_woke_i), .bar_quiet_o(), .bar_drained_o(bar_drained_i), .*
  );
  openbpu4_tma_engine tma (
    .cta_clear(cta_clear_o), .tma_desc_valid_o(tma_desc_valid_i), .tma_desc_o(tma_desc_i),
    .tma_pending_lines_o(tma_pending_lines_i), .tma_bar_slot_busy_o(tma_bar_slot_busy_i),
    .tma_drained_o(tma_drained_i), .*
  );
  openbpu4_smem_fabric #(.ENABLE_IDX(ENABLE_IDX)) smem (
    .smem_lsu_wr_drained_o(smem_lsu_wr_drained_i), .smem_drained_o(smem_drained_i), .*
  );

  task automatic tick();
    #4 clk = 1'b1;
    #4 clk = 1'b0;
    #1;
  endtask

  task automatic enqueue(input logic [2:0] w, input logic [3:0] op,
                         input logic [63:0] a, b);
    if (!req_ready[w]) $fatal(1, "warp %d unexpectedly busy", w);
    req_valid[w] = 1'b1;
    req[w] = {1'b0, op, 5'd9, 8'hff, 2'b11, a, b};
    tick();
    req_valid[w] = 1'b0;
    #1;
  endtask

  task automatic check_rsp(input logic [2:0] w, input logic [31:0] status,
                           input logic park = 1'b0, input logic window = 1'b0);
    if (!rsp_valid[w] || rsp[w] !== {w, 5'd9, window, park, status})
      $fatal(1, "warp %d response %h (valid %b), wanted status %h park %b window %b",
             w, rsp[w], rsp_valid[w], status, park, window);
  endtask

  task automatic execute(input logic [2:0] w, input logic [3:0] op,
                         input logic [63:0] a, b, input logic [31:0] status = '0);
    enqueue(w, op, a, b);
    check_rsp(w, status);
    tick();
  endtask

  task automatic submit(input logic [2:0] w, input logic [63:0] bits);
    if (!req_ready[w]) $fatal(1, "submit owner blocked at ingress");
    req[w] = {5'h18, 5'd9, 8'hff, 2'b11, SmemBase + 64'hff80, bits};
    req_valid[w] = 1;
    tick();
    req_valid[w] = 0;
    #1;
  endtask

  task automatic check_idx_control();
    // Mutate the slot while the descriptor is being validated. The saved
    // owner must compete again and reject the now stale parity.
    execute(1, 8, 5, 1);
    submit(0, 5);
    if (!idx_probe_req || rsp_valid[0] || !idx_pending_o) $fatal(1, "first visit");
    tick();
    if (req_ready[0] || idx_probe_req || rsp_valid[0]) $fatal(1, "lost probe ownership");
    execute(1, 10, 5, 0);
    idx_probe_done = 1;
    idx_probe_ok = 1;
    #1;
    check_rsp(0, '1);
    if (!idx_probe_abort || idx_start_valid || !bar_parity_i[5]) $fatal(1, "stale claim");
    tick();
    idx_probe_done = 0;

    submit(0, 64'h35);
    if (!idx_probe_req || rsp_valid[0]) $fatal(1, "second probe");
    tick();
    rsp_ready[0] = 0;
    idx_probe_done = 1;
    #1;
    check_rsp(0, 0);
    if (!idx_start_valid || idx_start != {3'd0, 4'd5, 2'b11}) $fatal(1, "promotion");
    tick();
    idx_probe_done = 0;
    idx_busy_i = 1;
    idx_drained_i = 0;
    #1;
    if (idx_pending_o || req_ready[0] || !idx_locked_i[5] || bar_can_arrive_i[5] ||
        idx_claimable_i[5] || bar_drained_i || idx_start_valid) $fatal(1, "slot lock");

    // Static rejection bypasses busy. The lock excludes every native producer.
    submit(1, 64'h45);
    check_rsp(1, '1);
    if (!idx_step1_reject_o || idx_probe_req || bar_router_req_valid) $fatal(1, "static reject");
    tick();
    execute(1, 8, 5, 1, '1);
    execute(1, 9, 5, 1, '1);
    execute(1, 1, 5, 0, '1);
    execute(1, 4, DdrBase, 64'h2_0040);
    execute(1, 5, 64'ha8_0000, 0, '1);
    if (!tma_drained_i || commit_any_live_i) $fatal(1, "lock leaked a reservation");
    execute(1, 2, 0, 0);
    execute(1, 13, 0, 0);
    enqueue(2, 12, 5, 1);
    check_rsp(2, 1, 1);
    tick();
    enqueue(1, 10, 5, 0);
    idx_arrive_slot = 5;
    idx_arrive_valid = 1;
    #1;
    check_rsp(1, '1);
    if (!idx_waiter_wake_o || !warp_woke_o[2] || !phase_flip_o[5])
      $fatal(1, "lost ACK edge wake");
    tick();
    idx_arrive_valid = 0;
    idx_busy_i = 0;
    idx_drained_i = 1;
    #1;
    check_rsp(0, 0);
    if (idx_waiter_wake_o || bar_parity_i[5] || !idx_claimable_i[5] || idx_locked_i != 0)
      $fatal(1, "post-ACK reuse");
    rsp_ready[0] = 1;
    execute(1, 8, 5, 1);
    if (rsp_valid[0] || !req_ready[0]) $fatal(1, "held status replay");

    // A close requested during a probe waits for promotion and publication.
    submit(0, 5);
    cta_close_req_i = 1;
    tick();
    idx_probe_done = 1;
    #1;
    if (!idx_start_valid || req_ready != '0 || cta_clear_o) $fatal(1, "closing probe");
    tick();
    idx_probe_done = 0;
    idx_busy_i = 1;
    idx_drained_i = 0;
    tick();
    idx_arrive_valid = 1;
    tick();
    idx_arrive_valid = 0;
    idx_busy_i = 0;
    idx_drained_i = 1;
    if (cta_clear_o) $fatal(1, "premature ACK release");
    tick();
    if (!cta_clear_o || !cta_close_ack_o) $fatal(1, "missing ACK+2 release");
    cta_close_req_i = 0;
    tick();
  endtask

  task automatic admit(input logic [1:0] id);
    mma_admit_rec = id;
    mma_admit_fire = 1'b1;
    tick();
    mma_admit_fire = 1'b0;
  endtask

  task automatic burst(input logic [2:0] tag, input logic [31:0] value);
    tma_l2_rd_rsp_valid = 1'b1;
    tma_l2_rd_rsp = {tag, {16{value}}, 1'b0};
    tick();
    tma_l2_rd_rsp_valid = 1'b0;
  endtask

  task automatic read_requests();
    logic [3:0] seen;
    seen = '0;
    tma_l2_rd_req_ready = 1'b0;
    repeat (6) tick();
    tma_l2_rd_req_ready = 1'b1;
    for (int i = 0; i < 4; i++) begin
      logic [2:0] tag;
      tag = tma_l2_rd_req.burst_tag;
      if (!tma_l2_rd_req_valid || tag[2] || seen[tag[1:0]] ||
          tma_l2_rd_req.line_addr != DdrBase[63:6] + {55'd0, tag})
        $fatal(1, "missing, duplicate or misaddressed request %h", tma_l2_rd_req);
      seen[tag[1:0]] = 1'b1;
      tick();
    end
    tma_l2_rd_req_ready = 1'b0;
  endtask

  // One-cycle L2 responder for 512-line transfers. Count both requests and
  // committed lines independently to catch premature transfer retirement.
  task automatic full_transfer();
    int bursts, writes, cycles;
    bursts = 0;
    writes = 0;
    cycles = 0;
    execute(0, 5, 64'hb0_0000, 0);
    enqueue(0, 13, 0, 0);
    check_rsp(0, 0, 1);
    tick();
    tma_l2_rd_req_ready = 1;
    while (!tma_drained_i && cycles < 2048) begin
      logic sent;
      logic [2:0] tag;
      sent = tma_l2_rd_req_valid;
      tag = tma_l2_rd_req.burst_tag;
      if (sent) bursts++;
      if (tma_smem_wr_valid && tma_smem_wr_ready) writes++;
      if (tma_pending_lines_i[6] != 13'd512) $fatal(1, "partial reservation release");
      tick();
      tma_l2_rd_rsp_valid = sent;
      tma_l2_rd_rsp = {tag, 512'd0, 1'b0};
      cycles++;
    end
    tma_l2_rd_req_ready = 0;
    if (!warp_woke_o[0] || bursts != 1024 || writes != 512 || tma_pending_lines_i[6] != 0)
      $fatal(1, "full transfer: %d bursts, %d writes, %d cycles", bursts, writes, cycles);
    tick();
  endtask

  initial begin
    clk = 0;
    rst_n = 0;
    ddr_bytes_i = 64'h100_0000;
    req_valid = '0;
    req = '0;
    idx_probe_done = 0;
    idx_probe_ok = 0;
    idx_busy_i = 0;
    idx_drained_i = 1;
    dot_empty_i = 1;
    idx_arrive_valid = 0;
    idx_arrive_slot = '0;
    idx_smem_rd_req_valid = 0;
    idx_smem_rd_req = '0;
    idx_smem_wr_valid = 0;
    idx_smem_wr = '0;
    rsp_ready = '1;
    lsu_smem_store_inflight_i = 0;
    lsu_gmem_store_inflight_i = 0;
    cta_close_req_i = 0;
    mma_cmd_ready = 1;
    mma_any_live_i = 0;
    mma_admit_fire = 0;
    mma_admit_wid = 0;
    mma_admit_rec = 0;
    engine_done_mask = '0;
    mma_live_rd_overlap = 0;
    mma_live_wr_overlap = 0;
    win_active_i = '0;
    valid_map_i = '0;
    win_cmd_ready = 1;
    win_drained_i = 1;
    tmem_drained_i = 1;
    l1d_fence_req_ready = 1;
    l1d_fence_done_i = 0;
    tc_smem_rd_req_valid = 0;
    tc_smem_rd_req = '0;
    tc_smem_rd_rsp_ready = 1;
    lsu_smem_req_valid = 0;
    lsu_smem_req = '0;
    lsu_smem_rsp_ready = 1;
    tma_l2_rd_req_ready = 0;
    tma_l2_rd_rsp_valid = 0;
    tma_l2_rd_rsp = '0;
    tick();
    rst_n = 1;

    // A younger completion cannot release the older record. Both snapshots
    // deliver at once, excluding new reservations through their delivery edge.
    execute(0, 8, 3, 2);
    admit(0);
    admit(1);
    execute(0, 1, 3, 0);
    admit(2);
    execute(0, 1, 3, 0);
    engine_done_mask = 4'b0010;
    tick();
    engine_done_mask = 0;
    if ((|commit_deliver_valid) || commit_slot_count[3] != 2 || bar_can_arrive_i[3])
      $fatal(1, "arrival reservation lost");
    execute(0, 1, 3, 0, '1);
    execute(0, 10, 3, 0, '1);
    rsp_ready[2] = 0;
    enqueue(2, 12, 3, 0);
    check_rsp(2, 1, 1);
    tick();
    engine_done_mask = 4'b0101;
    enqueue(1, 11, 3, 0);
    engine_done_mask = 0;
    check_rsp(1, 0);
    if (commit_deliver_valid != 8'h03 || !phase_flip_o[3] || !warp_woke_o[2] ||
        !warp_waiting_o[2] || bar_can_arrive_i[3]) $fatal(1, "parallel delivery timing");
    tick();
    check_rsp(2, 1, 1);
    if (warp_woke_o[2] || warp_waiting_o[2] || !bar_can_arrive_i[3] || commit_any_live_i)
      $fatal(1, "wake or release repeated");
    rsp_ready[2] = 1;
    tick();
    execute(1, 11, 3, 0, 1);

    // A wait admitted on a flip observes the new phase. A final D ACK on
    // snapshot admission leaves an empty snapshot that delivers at c+1.
    execute(0, 8, 3, 1);
    admit(0);
    enqueue(0, 1, 3, 0);
    engine_done_mask = 1;
    enqueue(1, 12, 3, 0);
    engine_done_mask = 0;
    check_rsp(1, 1);
    if (!phase_flip_o[3] || commit_deliver_valid != 1) $fatal(1, "empty snapshot timing");
    tick();

    // A pending ST16 blocks the overlapping TMEM A read before validity
    // rejection. An unrelated illegal warp bypasses the occupied queue.
    win_active_i = {1'b1, 1'b1, 2'd1, 9'd0, 9'd15};
    mma_cmd_ready = 0;
    enqueue(0, 0, 64'h1_0000, 64'h10_0000);
    if (rsp_valid[0]) $fatal(1, "premature TMEM rejection");
    execute(1, 0, 64'h1, 0, '1);
    win_active_i = '0;
    valid_map_i[1][7:0] = '1;
    tick();
    if (rsp_valid[0]) $fatal(1, "capacity bypass");
    mma_cmd_ready = 1;
    #1;
    check_rsp(0, 0);
    if (!mma_valid_set_en || !mma_cmd.a_tmem || mma_cmd.a_rg != 1) $fatal(1, "lost MMA");
    tick();
    mma_cmd_ready = 0;
    execute(0, 0, 0, 64'h20_0000, '1);
    mma_cmd_ready = 1;

    // Descriptor arithmetic must reject wrap, allow exact DDR end equality,
    // and reject an overflowing element coordinate.
    execute(0, 4, 64'hffff_ffff_ffff_ffc0, 64'h4_0080, '1);
    execute(0, 4, DdrBase + ddr_bytes_i - 64'd256, 64'h4_0080);
    execute(0, 4, DdrBase, 64'h4_0098);
    execute(0, 5, 0, 64'h2000_0000_0000_0000, '1);
    execute(0, 8, 5, 1);
    execute(0, 10, 5, 256);
    execute(0, 5, 64'ha8_0000, 0);
    if (tma_pending_lines_i[5] != 2 || tma_drained_i) $fatal(1, "missing TMA reservation");
    execute(0, 8, 5, 1, '1);
    read_requests();
    burst(3, 32'h33);
    burst(2, 32'h22);
    tc_smem_rd_req_valid = 1;
    tc_smem_rd_req = {9'd1, 5'd7};
    #1;
    if (!tma_smem_wr_valid || tma_smem_wr_ready || tma_smem_wr_row != 1)
      $fatal(1, "TC read did not defer TMA");
    // The losing TMA write cannot block a disjoint IDX write.
    idx_smem_wr = {9'd448, {32{32'hca11_ab1e}}};
    idx_smem_wr_valid = ENABLE_IDX;
    #1;
    if (idx_store_o != ENABLE_IDX) $fatal(1, "IDX write blocked by deferred TMA");
    burst(1, 32'h11);
    idx_smem_wr_valid = 0;
    if (idx_smem_wr_ack_valid != ENABLE_IDX) $fatal(1, "IDX write ACK timing");
    tc_smem_rd_req.line = 9'd7;
    burst(0, 32'h00);
    tc_smem_rd_req_valid = 0;
    if (!tma_smem_wr_ack_valid || tma_complete_tx_valid || tma_smem_wr_row != 0 ||
        !tma_smem_wr_valid || tma_pending_lines_i[5] != 2) $fatal(1, "partial ACK");
    // Next issue and previous final ACK use the same slot.
    enqueue(1, 5, 64'ha8_0100, 0);
    check_rsp(1, 0);
    if (!tma_complete_tx_valid || tma_complete_tx.bytes != 256 || !phase_flip_o[5] ||
        !tma_issue_req_valid || tma_drained_i) $fatal(1, "final ACK timing");
    tick();
    if (tma_pending_lines_i[5] != 2 || bar_tx_bytes_i[5] != 0) $fatal(1, "reservation sum");
    read_requests();
    burst(0, 32'h44);
    burst(2, 32'h66);
    burst(1, 32'h55);
    burst(3, 32'h77);
    enqueue(2, 13, 0, 0);
    check_rsp(2, 0, 1);
    if (!tma_complete_tx_valid || tma_drained_i) $fatal(1, "final ACK failed to block WAIT_TMA");
    tick();
    if (!warp_woke_o[2] || !tma_drained_i || tma_pending_lines_i[5] != 0 ||
        $signed(bar_tx_bytes_i[5]) != -25'sd256) $fatal(1, "early debit or wake timing");
    execute(0, 10, 5, 256, 1);

    if (ENABLE_IDX) begin
      idx_smem_rd_req = 9'd448;
      idx_smem_rd_req_valid = 1;
      #1;
      if (!idx_smem_rd_req_ready) $fatal(1, "IDX read grant");
      tick();
      idx_smem_rd_req_valid = 0;
      if (!idx_smem_rd_rsp_valid || idx_smem_rd_rsp !== {32{32'hca11_ab1e}} || smem_drained_i)
        $fatal(1, "IDX read response");
      tick();
    end

    // Two same-row lanes broadcast and a different row replays. Hold the
    // first group across a TC read that replaces all 32 SRAM outputs.
    lsu_smem_req = '0;
    lsu_smem_req.lane_mask = 8'h07;
    lsu_smem_req.size = {8{2'd3}};
    lsu_smem_req.addr[0] = 64;
    lsu_smem_req.addr[2] = 64;
    lsu_smem_req.addr[1] = 192;
    lsu_smem_req_valid = 1;
    lsu_smem_rsp_ready = 0;
    tick();
    lsu_smem_req_valid = 0;
    tc_smem_rd_req_valid = 1;
    tc_smem_rd_req = {9'd2, 5'd15};
    tick();
    tc_smem_rd_req_valid = 0;
    if (!lsu_smem_rsp_valid || lsu_smem_rsp.lane_mask != 5 ||
        lsu_smem_rsp.rdata[0] != {2{32'h11}} || lsu_smem_rsp.rdata[2] != {2{32'h11}} ||
        !tc_smem_rd_rsp_valid || tc_smem_rd_rsp.tag != 15 ||
        tc_smem_rd_rsp.data != {{16{32'h55}}, {16{32'h44}}}) $fatal(1, "held LSU response");
    lsu_smem_rsp_ready = 1;
    tick();
    if (!lsu_smem_rsp_valid || lsu_smem_rsp.lane_mask != 2 ||
        lsu_smem_rsp.rdata[1] != {2{32'h33}}) $fatal(1, "conflict replay");
    tick();

    // Disjoint subwords merge immediately, then the higher overlapping
    // lane overwrites its byte and store drain becomes visible.
    lsu_smem_req = '0;
    lsu_smem_req.is_write = 1;
    lsu_smem_req.lane_mask = 7;
    lsu_smem_req.addr[1] = 1;
    lsu_smem_req.wdata[0] = 'h12;
    lsu_smem_req.wdata[1] = 'h34;
    lsu_smem_req.wdata[2] = 'h56;
    lsu_smem_req_valid = 1;
    tick();
    lsu_smem_req_valid = 0;
    #1;
    if (smem_lsu_wr_drained_i) $fatal(1, "store drained before replay");
    tick();
    if (!smem_lsu_wr_drained_i) $fatal(1, "store replay did not finish");
    lsu_smem_req.is_write = 0;
    lsu_smem_req.lane_mask = 1;
    lsu_smem_req.size[0] = 1;
    lsu_smem_req_valid = 1;
    tick();
    lsu_smem_req_valid = 0;
    if (!lsu_smem_rsp_valid || lsu_smem_rsp.rdata[0] != 64'h3456) $fatal(1, "byte merge");

    // An overlapping window candidate rotates away from the single probe.
    // An unblocked sibling can dispatch before it.
    valid_map_i[0][1:0] = 2'b11;
    req[0] = {1'b0, 4'd3, 5'd9, 8'hff, 2'b11, 64'd0, 64'd0};
    req[1] = {1'b0, 4'd3, 5'd9, 8'hff, 2'b11, 64'd1, 64'd0};
    req_valid = 3;
    mma_live_rd_overlap = 1;
    tick();
    req_valid = 0;
    if (router.have_probe || win_cmd_valid || rsp_valid != 0) $fatal(1, "window bypassed query stage");
    tick();
    if (win_qry_col != 0 || win_cmd_valid) $fatal(1, "wrong first probe");
    tick();
    mma_live_rd_overlap = 0;
    #1;
    check_rsp(1, 0, 0, 1);
    if (!win_cmd_valid || win_cmd.op != 2 || win_cmd.col != 1) $fatal(1, "blocked probe");
    tick();
    check_rsp(0, 0, 0, 1);
    tick();

    // FENCE.GMEM must see the LSU drain before starting. Its one-shot wake
    // may precede retirement of the parked response.
    lsu_gmem_store_inflight_i = 1;
    rsp_ready[3] = 0;
    enqueue(3, 15, 0, 0);
    if (rsp_valid[3] || l1d_fence_req_valid) $fatal(1, "early global fence");
    execute(4, 14, 0, 0);
    lsu_gmem_store_inflight_i = 0;
    #1;
    check_rsp(3, 0, 1);
    if (!l1d_fence_req_valid) $fatal(1, "missing global fence");
    tick();
    l1d_fence_done_i = 1;
    #1;
    if (!warp_woke_o[3] || l1d_fence_req_valid) $fatal(1, "global fence wake");
    tick();
    l1d_fence_done_i = 0;
    check_rsp(3, 0, 1);
    rsp_ready[3] = 1;
    lsu_smem_store_inflight_i = 1;
    enqueue(4, 14, 0, 0);
    check_rsp(4, 0, 1);
    if (!smem_fence_fire_o) $fatal(1, "missing SMEM fence count");
    tick();
    lsu_smem_store_inflight_i = 0;
    #1;
    if (!warp_waiting_o[4] || !warp_woke_o[4]) $fatal(1, "SMEM fence wake");
    tick();

    // Reach exactly -2^24 bytes by retiring 256 full transfers. Attempt
    // 257 must reject, then the same length fits after one credit.
    execute(0, 8, 6, 1);
    execute(0, 4, DdrBase, 64'h400_8000);
    repeat (256) full_transfer();
    if (bar_tx_bytes_i[6] != 25'h100_0000) $fatal(1, "wrong negative boundary");
    execute(0, 5, 64'hb0_0000, 0, '1);
    if (!tma_drained_i) $fatal(1, "rejected transfer mutated the FIFO");
    execute(0, 9, 6, 65536);
    full_transfer();
    execute(0, 8, 6, 1);
    execute(0, 9, 6, 16777215);
    execute(0, 10, 6, 1, '1);
    if (bar_tx_bytes_i[6] != 25'hff_ffff || !bar_can_arrive_i[6])
      $fatal(1, "rejected credit changed the barrier");

    // Window backpressure stalls valid/invalid window ops while letting
    // static rejections and non-window commands pass without probe rotation.
    begin
      logic [2:0] saved_probe_rr;
      saved_probe_rr = router.probe_rr_q;
      win_cmd_ready = 0;
      enqueue(0, 6, 0, 0); // Legal LD16(0, 0) blocked by win_cmd_ready = 0.
      if (win_cmd_valid || rsp_valid[0] || router.probe_rr_q != saved_probe_rr)
        $fatal(1, "window bypassed win_cmd_ready=0");
      enqueue(3, 3, 99, 0); // Legal READ to invalid col 99 waits on Step 2 capacity.
      if (win_cmd_valid || rsp_valid[3] || router.probe_rr_q != saved_probe_rr)
        $fatal(1, "READ rejected before win_cmd_ready=1");
      execute(1, 6, 500, 0, '1); // Static LD16 > 496 rejection bypasses win_cmd_ready=0.
      execute(2, 8, 1, 1); // Non-window BAR_INIT(1, 1) bypasses stalled windows.
      if (rsp_valid[0] || rsp_valid[3] || router.probe_rr_q != saved_probe_rr)
        $fatal(1, "win_cmd_ready=0 mutated window or probe state");
      win_cmd_ready = 1;
      #1;
      if (!router.have_probe) $fatal(1, "missing probe on win_cmd_ready=1");
      while (rsp_valid[0] || rsp_valid[3] || router.pending_q[0] || router.pending_q[3]) begin
        if (rsp_valid[0]) check_rsp(0, 0, 0, 1);
        if (rsp_valid[3]) check_rsp(3, '1);
        tick();
      end
    end

    // Unblocked window probe losing main arbitration retains probe_rr_q;
    // blocked probe rotates probe_rr_q and yields to peer window warp.
    enqueue(2, 3, 64'd0, 64'd0); // READ(0, 0) -> probe_rr_q=3, rr_q=3.
    if (rsp_valid[2] || win_cmd_valid) $fatal(1, "READ bypassed query stage");
    tick();
    check_rsp(2, 0, 0, 1);
    tick();
    execute(0, 11, 1, 0); // PHASE_TEST(1, 0) -> rr_q=1, probe_rr_q stays 3.
    if (router.probe_rr_q != 3'd3 || router.rr_q != 3'd1)
      $fatal(1, "unexpected RR setup: probe=%0d rr=%0d", router.probe_rr_q, router.rr_q);
    valid_map_i[0][3:2] = 2'b11;
    req[1] = {1'b0, 4'd11, 5'd9, 8'hff, 2'b11, 64'd1, 64'd0};
    req[3] = {1'b0, 4'd3,  5'd9, 8'hff, 2'b11, 64'd2, 64'd0};
    req[4] = {1'b0, 4'd3,  5'd9, 8'hff, 2'b11, 64'd3, 64'd0};
    req_valid = 8'b0001_1000;
    tick();
    // W1 arrives on the probe capture edge and wins the shared arbiter.
    req_valid = 8'b0000_0010;
    tick();
    req_valid = '0;
    if (win_qry_col != 9'd2 || win_cmd_valid || !rsp_valid[1])
      $fatal(1, "unblocked probe should have lost main arbitration to warp 1");
    check_rsp(1, 0);
    tick();
    if (router.probe_rr_q != 3'd3 || win_qry_col != 9'd2 || !win_cmd_valid || win_cmd.col != 9'd2)
      $fatal(1, "probe_rr_q rotated on arbitration loss");
    check_rsp(3, 0, 0, 1);
    tick();
    if (router.probe_rr_q != 3'd4 || !win_cmd_valid || win_cmd.col != 9'd3)
      $fatal(1, "probe_rr_q failed to advance after dispatch");
    check_rsp(4, 0, 0, 1);
    tick();
    if (router.probe_rr_q != 3'd5) $fatal(1, "probe_rr_q did not advance past warp 4");
    req[3] = {1'b0, 4'd3, 5'd9, 8'hff, 2'b11, 64'd2, 64'd0};
    req[4] = {1'b0, 4'd3, 5'd9, 8'hff, 2'b11, 64'd3, 64'd0};
    req_valid = 8'b0001_1000;
    mma_live_rd_overlap = 1;
    tick();
    req_valid = '0;
    if (win_cmd_valid || rsp_valid != 0) $fatal(1, "wrapped read bypassed query stage");
    tick();
    if (win_qry_col != 9'd2 || win_cmd_valid) $fatal(1, "wrong initial wrapped probe");
    tick();
    if (router.probe_rr_q != 3'd4 || win_qry_col != 9'd3)
      $fatal(1, "blocked probe did not rotate to warp 4");
    mma_live_rd_overlap = 0;
    #1;
    if (!win_cmd_valid || win_cmd.col != 9'd3) $fatal(1, "warp 4 did not dispatch after rotation");
    check_rsp(4, 0, 0, 1);
    tick();
    if (!win_cmd_valid || win_cmd.col != 9'd2) $fatal(1, "warp 3 did not dispatch after warp 4");
    check_rsp(3, 0, 0, 1);
    tick();

    // WAIT_MMA rejects nonzero operands, returns immediately when idle, and
    // otherwise parks until both mma_any_live_i and commit_any_live_i clear.
    execute(0, 2, 64'd1, 0, '1);
    execute(0, 2, 0, 64'd1, '1);
    enqueue(0, 2, 0, 0);
    check_rsp(0, 0, 0);
    if (warp_waiting_o[0]) $fatal(1, "WAIT_MMA parked when idle");
    tick();

    execute(0, 8, 2, 1);
    mma_admit_wid = 0;
    admit(0);
    execute(0, 1, 2, 0);
    mma_any_live_i = 1;
    rsp_ready[4] = 0;
    enqueue(4, 2, 0, 0);
    check_rsp(4, 0, 1);
    tick();
    if (!warp_waiting_o[4] || warp_woke_o[4]) $fatal(1, "WAIT_MMA failed to park");
    mma_any_live_i = 0;
    tick();
    check_rsp(4, 0, 1);
    if (!warp_waiting_o[4] || warp_woke_o[4]) $fatal(1, "WAIT_MMA woke before commit drain");
    engine_done_mask = 4'b0001;
    tick();
    engine_done_mask = 0;
    if (!warp_waiting_o[4] || warp_woke_o[4]) $fatal(1, "WAIT_MMA woke before commit delivery");
    tick();
    if (!warp_waiting_o[4] || !warp_woke_o[4]) $fatal(1, "WAIT_MMA wake timing");
    check_rsp(4, 0, 1);
    tick();
    if (warp_waiting_o[4] || warp_woke_o[4]) $fatal(1, "WAIT_MMA wake or wait repeated");
    check_rsp(4, 0, 1);
    rsp_ready[4] = 1;
    tick();
    if (rsp_valid[4]) $fatal(1, "held WAIT_MMA response did not clear");

    // Saturate all 8 commit tracker records; verify stalling of a 9th valid commit,
    // Step 1/3 rejection bypass, and parallel release on completion.
    execute(0, 8, 4, 10);
    for (int i = 0; i < 8; i++) begin
      mma_admit_wid = 3'(i);
      admit(i[1:0]);
      execute(3'(i), 1, 4, 0);
    end
    mma_admit_wid = 0;
    if (commit_req_ready || commit_slot_count[4] != 4'd8)
      $fatal(1, "commit tracker did not saturate at 8");
    enqueue(0, 1, 4, 0);
    if (rsp_valid[0] || commit_req_valid) $fatal(1, "9th commit bypassed full tracker");
    execute(1, 1, 16, 0, '1);
    execute(2, 1, 9, 0, '1);
    if (rsp_valid[0] || commit_req_ready) $fatal(1, "9th commit or ready mutated on bypass");
    engine_done_mask = 4'b1111;
    tick();
    engine_done_mask = 0;
    if (commit_deliver_valid != 8'hff || commit_req_ready || rsp_valid[0])
      $fatal(1, "commit_req_ready bypassed during delivery edge");
    tick();
    if (!commit_req_ready || commit_slot_count[4] != 0 || !commit_req_valid)
      $fatal(1, "9th commit did not dispatch after release");
    check_rsp(0, 0);
    tick();
    tick();
    execute(0, 10, 4, 0);
    if (commit_any_live_i || !bar_drained_i) $fatal(1, "commit saturation cleanup failed");

    // cta_close_req_i must block new admissions and wait for MMA, commit,
    // TMEM/window, and TMA drain before asserting cta_clear_o / cta_close_ack_o.
    execute(0, 4, DdrBase, 64'h2_0040);
    execute(0, 5, 64'd0, 64'd0);
    execute(0, 8, 7, 1);
    mma_admit_wid = 0;
    admit(0);
    execute(0, 1, 7, 0);
    mma_any_live_i = 1;
    tmem_drained_i = 0;
    win_drained_i = 0;
    cta_close_req_i = 1;
    tick();
    if (req_ready != '0 || cta_clear_o || cta_close_ack_o)
      $fatal(1, "CTA closed or admitted while MMA/TMA active");
    mma_any_live_i = 0;
    tick();
    if (cta_clear_o || cta_close_ack_o) $fatal(1, "CTA closed before TMEM/window/commit drain");
    tmem_drained_i = 1;
    win_drained_i = 1;
    tick();
    if (cta_clear_o || cta_close_ack_o) $fatal(1, "CTA closed before commit/TMA drain");
    engine_done_mask = 4'b0001;
    tick();
    engine_done_mask = 0;
    tick();
    if (commit_any_live_i || cta_clear_o || cta_close_ack_o)
      $fatal(1, "CTA closed before TMA drain");
    tma_l2_rd_req_ready = 1;
    while (!tma_drained_i) begin
      logic sent;
      logic [2:0] tag;
      sent = tma_l2_rd_req_valid;
      tag = tma_l2_rd_req.burst_tag;
      if (cta_clear_o || cta_close_ack_o) $fatal(1, "CTA closed while TMA still active");
      tick();
      tma_l2_rd_rsp_valid = sent;
      tma_l2_rd_rsp = {tag, 512'd0, 1'b0};
    end
    tma_l2_rd_req_ready = 0;
    tma_l2_rd_rsp_valid = 0;
    if (cta_clear_o || cta_close_ack_o) $fatal(1, "CTA closed before post-drain edge");
    tick();
    if (!cta_clear_o || !cta_close_ack_o) $fatal(1, "CTA release");
    cta_close_req_i = 0;
    tick();
    if (bar_valid_i != 0 || tma_desc_valid_i != 0 || cta_clear_o || cta_close_ack_o ||
        req_ready != '1)
      $fatal(1, "CTA teardown");
    // Only the disabled build can buffer behind a held response.
    rsp_ready[3] = 0;
    enqueue(3, 8, 1, 1);
    tick();
    check_rsp(3, 0);
    if (req_ready[3] == ENABLE_IDX) $fatal(1, "held lookahead");
    req[3] = {5'd10, 5'd9, 8'hff, 2'b11, 64'd1, 64'd0};
    req_valid[3] = 1;
    tick();
    if (bar_router_req_valid || phase_flip_o[1]) $fatal(1, "redispatch while held");
    if (!ENABLE_IDX) req_valid[3] = 0;
    rsp_ready[3] = 1;
    tick();
    if (ENABLE_IDX) begin
      tick();
      req_valid[3] = 0;
    end
    check_rsp(3, 0);
    if (!phase_flip_o[1]) $fatal(1, "lost buffered arrival");
    tick();
    if (ENABLE_IDX) check_idx_control();
    $display("PASS tb_control ENABLE_IDX=%0d", ENABLE_IDX);
    $finish;
  end
endmodule
