// Standalone router tests with all eight request ports active.
module tb_router_parallel import openbpu4_pkg::*; #(parameter bit ENABLE_IDX = 1'b0, ENABLE_FOLD = 1'b0) ();
  logic clk, rst_n;
  logic [63:0] ddr_bytes_i;
  logic [7:0] req_valid, req_ready, rsp_valid, rsp_ready;
  custom2_req_t [7:0] req;
  custom2_sync_rsp_t [7:0] rsp;
  logic [7:0] warp_waiting_o, warp_woke_o;
  logic lsu_smem_store_inflight_i, lsu_gmem_store_inflight_i;
  logic cta_close_req_i, cta_close_ack_o, cta_clear_o;

  logic mma_cmd_valid, mma_cmd_ready, mma_any_live_i;
  mma_cmd_t mma_cmd;
  logic [1:0] win_qry_rg, mma_valid_d_rg, mma_valid_n_code;
  logic [8:0] win_qry_col, mma_valid_d_col;
  logic win_qry_is_ld16, mma_live_rd_overlap, mma_live_wr_overlap, mma_valid_set_en;
  logic commit_req_valid, commit_req_ready, commit_any_live_i;
  commit_req_t commit_req;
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
  logic bar_router_req_valid, bar_drained_i;
  bar_router_req_t bar_router_req;
  bar_router_rsp_t bar_router_rsp;
  logic [15:0][24:0] bar_tx_bytes_i;
  logic [15:0] bar_valid_i, bar_can_arrive_i;
  logic [7:0] bar_warp_waiting_i, bar_warp_woke_i;
  logic smem_lsu_wr_drained_i, smem_drained_i;
  logic smem_fence_fire_o;
  logic l1d_fence_req_valid, l1d_fence_req_ready, l1d_fence_done_i;
  logic memory_pending_o;
  logic idx_probe_done, idx_probe_ok, idx_busy_i, idx_drained_i, dot_empty_i;
  logic [15:0] idx_claimable_i, bar_parity_i, idx_locked_i;
  logic idx_probe_req, idx_probe_abort, idx_start_valid, idx_step1_reject_o, idx_pending_o;
  idx_start_t idx_start;
  logic [9:0] fold_next_i;
  openbpu4_cmd_router #(.ENABLE_IDX(ENABLE_IDX), .ENABLE_FOLD(ENABLE_FOLD)) router (
    .vec_cmd_valid(), .vec_cmd(), .vec_cmd_ready(1'b0), .vec_hazard(1'b0),
    .vec_busy(1'b0), .vec_done(1'b0), .vec_active('0), .vec_slot_live('0), .vec_slot_wid('0),
    .*);

  logic [2:0] cursor;

  task automatic tick();
    #4 clk = 1'b1;
    #4 clk = 1'b0;
    #1;
  endtask

  function automatic custom2_req_t request(input int w, input logic [3:0] op,
                                           input logic [63:0] a, b);
    return {1'b0, op, 5'(w + 1), 8'hff, 2'b11, a, b};
  endfunction

  task automatic offer(input logic [7:0] mask);
    if ((req_ready & mask) != mask) $fatal(1, "request port blocked: %h", req_ready);
    req_valid = mask;
    tick();
    req_valid = '0;
    #1;
  endtask

  function automatic logic [2:0] first(input logic [7:0] eligible);
    for (int i = 0; i < 8; i++) begin
      if (eligible[cursor + 3'(i)]) return cursor + 3'(i);
    end
    return '0;
  endfunction

  task automatic check_rsp(input logic [2:0] w, input logic ok,
                           input logic [7:0] held = '0);
    if (rsp_valid !== (held | (8'd1 << w)) ||
        rsp[w] !== {w, req[w].rd, 2'b00, ok ? 32'd0 : 32'hffff_ffff})
      $fatal(1, "RR %d expected warp %d ok=%b, got valid=%h payload=%h",
             cursor, w, ok, rsp_valid, rsp[w]);
    cursor = w + 3'd1;
  endtask

  task automatic descriptors();
    custom2_sync_rsp_t saved;
    // Start in the middle of the simultaneous descriptor batch.
    req[4] = request(4, 4'h2, '0, '0);
    offer(8'h10);
    check_rsp(3'd4, 1'b1);
    tick();
    for (int w = 0; w < 8; w++) req[w] = request(w, 4'h4, DdrBase, 64'h2_0040 + 64'(w));
    req[1].rs1 = DdrBase + ddr_bytes_i - 64'd128;
    req[2].rs1 = DdrBase + ddr_bytes_i - 64'd64;
    req[3].rs1 = DdrBase - 64'd64;
    req[4].rs1 = 64'hffff_ffff_ffff_ffc0;
    req[5].rs1 = DdrBase + 64'd1;
    req[6].rs2_uniform = 1'b0;
    req[7].rs2[47:16] = 32'd1;
    rsp_ready[5] = 1'b0;
    offer('1);
    saved = rsp[5];
    for (int i = 0; i < 8; i++) begin
      logic [2:0] w;
      w = cursor;
      check_rsp(w, w < 3'd2, 8'h20);
      if (rsp[5] !== saved || tma_desc_wr_valid !== (w < 3'd2) ||
          (tma_desc_wr_valid && (tma_desc_wr.slot != w || tma_desc_wr.desc.global_base != req[w].rs1)))
        $fatal(1, "descriptor mismatch for warp %0d", w);
      tick();
    end
    if (rsp_valid !== 8'h20 || tma_desc_wr_valid) $fatal(1, "held response repeated a write");
    rsp_ready = '1;
    tick();
  endtask

  task automatic issues(input int scale);
    logic [7:0] remaining;
    tma_desc_valid_i = 8'd1;
    tma_desc_i[0] = {2'(scale), 10'd1, 32'hffff_ffff, DdrBase};
    for (int w = 0; w < 8; w++) req[w] = request(w, 4'h5, '0, '0);
    req[1].rs2 = 64'hffff_fffd << (6 - scale);
    req[2].rs2 = 64'hffff_fffe << (6 - scale);
    req[3].rs2 = 64'hffff_ffff << (6 - scale);
    req[4].rs2 = 64'd1 << 38;
    req[5].rs2 = 64'd1 << (38 - scale);
    req[6].rs2 = 64'd1 << 63;
    req[7].rs2 = 64'd1;
    tma_issue_req_ready = 1'b0;
    remaining = '1;
    offer(remaining);
    for (int i = 0; i < 8; i++) begin
      logic [2:0] w;
      tma_issue_req_ready = (remaining & 8'hfc) == '0;
      #1;
      w = first(tma_issue_req_ready ? remaining : (remaining & 8'hfc));
      check_rsp(w, w < 3'd2);
      if (tma_issue_req_valid !== (w < 3'd2) ||
          (tma_issue_req_valid && tma_issue_req.global_addr != DdrBase + (req[w].rs2 << scale)))
        $fatal(1, "TMA offset mismatch for warp %0d scale %0d", w, scale);
      remaining[w] = 1'b0;
      tick();
    end
  endtask

  // A live Window probe arbitrates against two TMA issues. The older
  // valid Issue supplies the speculative payload. With a full FIFO the
  // younger malformed offset can reject without consuming that payload.
  task automatic issue_contention();
    logic [63:0] coord, updated_base;
    custom2_sync_rsp_t rejected, accepted;
    req[7] = request(7, 4'h2, 0, 0);
    offer(8'h80);
    check_rsp(3'd7, 1'b1);
    tick();
    valid_map_i = '1;
    win_cmd_ready = 1'b1;
    req[0] = request(0, 4'h3, 64'h2_01ff, 0);
    offer(8'h01);
    assert (!rsp_valid[0] && !win_cmd_valid);

    bar_valid_i[12] = 1'b1;
    tma_desc_valid_i = 8'h84;
    tma_desc_i[7] = {2'd3,10'd503,32'hffff_ffff,DdrBase};
    tma_desc_i[2] = {2'd2,10'd1,32'd64,DdrBase + 64'd128};
    coord = 64'hffff_fc00 << 3;
    req[1] = request(1, 4'h5, {40'd0,1'b1,4'd12,3'd7,9'd9,7'd0}, coord);
    req[3] = request(3, 4'h5, {45'd0,3'd2,16'd0}, 64'd1);
    tma_issue_req_ready = 1'b1;
    offer(8'h0a);
    assert (win_cmd_valid && rsp_valid == 8'h01 && !tma_issue_req_valid);
    mma_live_rd_overlap = 1'b1;
    #1;
    assert (!win_cmd_valid && rsp_valid == 8'h02 && tma_issue_req_valid);
    assert (tma_issue_req == {DdrBase + (coord << 3),9'd9,10'd503,1'b1,4'd12});

    tma_issue_req_ready = 1'b0;
    rsp_ready[3] = 1'b0;
    #1;
    check_rsp(3'd3, 1'b0);
    assert (!tma_issue_req_valid && !win_cmd_valid);
    rejected = rsp[3];
    tick();
    assert (rsp_valid == 8'h08 && !tma_issue_req_valid && !win_cmd_valid);
    // The visible descriptor is live until dispatch. Exercise a carry
    // across the high burst bits and the last legal SMEM line.
    updated_base = DdrBase + 64'hffff_ffc0;
    tma_desc_i[7].global_base = updated_base;
    mma_live_rd_overlap = 1'b0;
    tma_issue_req_ready = 1'b1;
    #1;
    assert (win_cmd_valid && !tma_issue_req_valid && rsp_valid == 8'h09);
    assert (rsp[0] == {3'd0,5'd1,2'b10,32'd0} && rsp[3] == rejected);
    cursor = 3'd1;
    tick();
    rsp_ready[1] = 1'b0;
    #1;
    check_rsp(3'd1, 1'b1, 8'h08);
    assert (!win_cmd_valid && tma_issue_req_valid && rsp[3] == rejected);
    assert (tma_issue_req == {updated_base + (coord << 3),9'd9,10'd503,1'b1,4'd12});
    accepted = rsp[1];
    repeat (3) begin
      tick();
      assert (!tma_issue_req_valid && !win_cmd_valid && rsp_valid == 8'h0a);
      assert (rsp[1] == accepted && rsp[3] == rejected && !memory_pending_o);
    end
    rsp_ready = '1;
    tick();
    assert (!tma_issue_req_valid && rsp_valid == 0);
    bar_valid_i = '0;
    win_cmd_ready = 1'b0;
    $display("PASS Window override, TMA full-FIFO reject, dynamic address and held replies");
  endtask

  // The Window can suppress a waiting scalar in the same cycle. Only
  // actual winners may capture a response or enter a drain. Exercise
  // simultaneous retained replies while all of their live sources change.
  task automatic reply_contention();
    custom2_sync_rsp_t [7:0] saved;
    req[7] = request(7, 4'h2, 0, 0);
    offer(8'h80);
    check_rsp(3'd7, 1'b1);
    tick();
    valid_map_i = '1;
    win_cmd_ready = 1'b1;
    mma_live_rd_overlap = 1'b1;
    mma_any_live_i = 1'b1;
    tma_drained_i = 1'b0;
    lsu_smem_store_inflight_i = 1'b1;
    l1d_fence_req_ready = 1'b1;
    bar_router_rsp = {2'b11,32'd1};
    rsp_ready = '0;
    req[0] = request(0, 4'h3, 64'h1_0010, 0);
    req[2] = request(2, 4'h2, 0, 0); // WAIT.MMA
    req[3] = request(3, 4'hc, 0, 0); // phase wait
    req[4] = request(4, 4'hd, 0, 0); // WAIT.TMA
    req[5] = request(5, 4'hf, 0, 0); // global fence
    req[6] = request(6, 4'he, 0, 0); // shared fence
    req[7] = request(7, 4'h3, 64'h4_0000, 0); // malformed READ
    offer(8'h01);
    offer(8'hfc);
    assert (rsp_valid == 8'h04 && rsp[2].park_warp && !win_cmd_valid);
    mma_live_rd_overlap = 1'b0;
    #1;
    assert (rsp_valid == 8'h01 && rsp[0] == {3'd0,5'd1,2'b10,32'd0} && win_cmd_valid);
    saved[0] = rsp[0];
    tick();
    assert (warp_waiting_o == 0);
    for (int w = 2; w < 8; ++w) begin
      assert (rsp_valid == ((8'hff >> (7-w)) & 8'hfd));
      assert (rsp[w] == {3'(w),5'(w+1),1'b0,w != 7,
                         w == 3 ? 32'd1 : w == 7 ? 32'hffff_ffff : 32'd0});
      assert (bar_router_req_valid == (w == 3));
      assert (l1d_fence_req_valid == (w == 5));
      assert (smem_fence_fire_o == (w == 6));
      saved[w] = rsp[w];
      tick();
      if (w == 3) bar_router_rsp = '0;
    end
    cursor = 3'd0;
    assert (rsp_valid == 8'hfd && warp_waiting_o == 8'h74);
    // Without an Indexer the pending slot can accept a different request
    // even while the older response owns the reply port.
    if (!ENABLE_IDX && !ENABLE_FOLD) begin
      req[0] = request(0, 4'h2, 0, 0);
      req[0].rd = 5'd31;
      offer(8'h01);
    end else assert (req_ready == 8'h02);
    valid_map_i = '0;
    win_cmd_ready = 1'b0;
    mma_any_live_i = 1'b0;
    tma_drained_i = 1'b1;
    lsu_smem_store_inflight_i = 1'b0;
    l1d_fence_done_i = 1'b1;
    #1;
    assert (warp_woke_o == 8'h74 && !bar_router_req_valid && !l1d_fence_req_valid &&
            !smem_fence_fire_o && !win_cmd_valid);
    tick();
    l1d_fence_done_i = 1'b0;
    l1d_fence_req_ready = 1'b0;
    assert (rsp_valid == 8'hfd && warp_waiting_o == '0 && warp_woke_o == '0);
    for (int w = 0; w < 8; ++w) if (w != 1) assert (saved[w] == rsp[w]);
    rsp_ready = '1;
    tick();
    if (!ENABLE_IDX && !ENABLE_FOLD) begin
      check_rsp(3'd0, 1'b1);
      tick();
    end
    assert (rsp_valid == 0 && req_ready == '1);
    $display("PASS late Window selection, local park, simultaneous wakes and held reply reuse");
  endtask

  // Compare the banked reads with a scalar walk of each required column.
  // Rotate row groups and vary every source independently of the RR cursor.
  task automatic sources(input int n, trial);
    logic [7:0] remaining, good;
    int width;
    width = 8 << n;
    valid_map_i = '0;
    for (int w = 0; w < 8; w++) begin
      int a, c, sa, sb;
      a = 4 * ((trial + 17 * w) % 127);
      c = 4 * ((trial + 13 * w) % (129 - width / 4));
      sa = (11 * trial + 7 * w) % 512;
      sb = (trial + 43 * w) % (513 - (1 << n));
      req[w] = request(w, 4'h0, '0, '0);
      req[w].rs1[17:0] = {2'(trial), 16'(a)};
      req[w].rs1[34:24] = {2'(trial + 1), 9'(c)};
      req[w].rs1[50:40] = {2'(trial + 2), 9'(sa)};
      req[w].rs2[21:16] = {2'b11, 2'd2, 2'(n)};
      req[w].rs2[50:40] = {2'(trial + 3), 9'(sb)};
      valid_map_i[2'(trial)][a +: 8] = '1;
      for (int j = 0; j < width; j++) valid_map_i[2'(trial + 1)][c + j] = 1'b1;
      valid_map_i[2'(trial + 2)][sa] = 1'b1;
      for (int j = 0; j < (1 << n); j++) valid_map_i[2'(trial + 3)][sb + j] = 1'b1;
    end
    for (int w = 0; w < 8; w++) begin
      case ((trial + w) % 6)
        0: valid_map_i[2'(trial)][32'(req[w].rs1[8:0]) + trial % 8] = 1'b0;
        1: valid_map_i[2'(trial + 1)][32'(req[w].rs1[32:24]) + trial % width] = 1'b0;
        2: valid_map_i[2'(trial + 2)][req[w].rs1[48:40]] = 1'b0;
        3: valid_map_i[2'(trial + 3)][32'(req[w].rs2[48:40]) + trial % (1 << n)] = 1'b0;
        default: ;
      endcase
    end
    for (int w = 0; w < 8; w++) begin
      good[w] = valid_map_i[2'(trial + 2)][req[w].rs1[48:40]];
      for (int j = 0; j < 8; j++)
        good[w] &= valid_map_i[2'(trial)][32'(req[w].rs1[8:0]) + j];
      for (int j = 0; j < width; j++)
        good[w] &= valid_map_i[2'(trial + 1)][32'(req[w].rs1[32:24]) + j];
      for (int j = 0; j < (1 << n); j++)
        good[w] &= valid_map_i[2'(trial + 3)][32'(req[w].rs2[48:40]) + j];
    end
    remaining = '1;
    mma_cmd_ready = 1'b0;
    offer(remaining);
    for (int i = 0; i < 8; i++) begin
      logic [2:0] w;
      mma_cmd_ready = trial[0] || (remaining & ~good) == '0;
      #1;
      w = first(mma_cmd_ready ? remaining : (remaining & ~good));
      check_rsp(w, good[w]);
      if (mma_cmd_valid !== good[w] || mma_valid_set_en !== good[w] ||
          (good[w] && {mma_cmd.wid, mma_valid_d_rg, mma_valid_d_col, mma_valid_n_code} !==
                      {w, req[w].rs1[34:24], 2'(n)}))
        $fatal(1, "MMA mismatch for warp %0d n=%0d trial=%0d", w, n, trial);
      remaining[w] = 1'b0;
      tick();
    end
  endtask

  task automatic submits();
    custom2_req_t legal;
    custom2_sync_rsp_t saved;
    logic [2:0] owner, rival;
    fold_next_i = 10'd511;
    legal = {2'd3, 3'd1, 5'd21, 8'hff, 2'b11, SmemBase + 64'hff80, 64'd511};
    // Malformed requests reject before probing, even when busy.
    idx_busy_i = 1;
    for (int i = 0; i < 6; i++) begin
      req[0] = legal;
      case (i)
        0: req[0].rs1[32] = !legal.rs1[32];
        1: req[0].rs2[9] = 1;
        2: req[0].rs2_uniform = 0;
        3: req[0].simt_mask[7] = 0;
        4: req[0].funct3 = 0;
        5: fold_next_i = 10'd512;
        default: ;
      endcase
      offer(1);
      assert (idx_step1_reject_o && !idx_probe_req);
      check_rsp(0, 0);
      tick();
    end
    fold_next_i = 10'd511;
    offer(1);
    assert (rsp_valid == 1 && rsp[0] == {3'd0,5'd21,2'b00,32'd1} && !idx_probe_req);
    tick();
    idx_busy_i = 0;
    for (int good = 0; good <= 1; good++) begin
      owner = cursor;
      rival = cursor + 3'd1;
      req[owner] = legal;
      req[rival] = legal;
      rsp_ready[owner] = 0;
      offer((8'd1 << owner) | (8'd1 << rival));
      assert (idx_probe_req && rsp_valid == 0);
      tick();
      assert (!idx_probe_req && !req_ready[owner] && rsp_valid == (8'd1 << rival) &&
              rsp[rival] == {rival,5'd21,2'b00,32'd1});
      tick();
      assert (rsp_valid == 0 && idx_pending_o);
      idx_probe_done = 1;
      idx_probe_ok = good[0];
      #1;
      assert (idx_start_valid == good[0] && idx_probe_abort != good[0]);
      check_rsp(owner,good[0]);
      saved = rsp[owner];
      tick();
      idx_probe_done = 0;
      repeat (4) begin
        tick();
        assert (rsp_valid == (8'd1 << owner) && rsp[owner] == saved && !req_ready[owner] &&
                idx_pending_o && !idx_probe_abort && !idx_start_valid && !idx_probe_req);
      end
      rsp_ready = '1;
      tick();
      assert (!idx_pending_o);
    end
    $display("PASS folded command, ordinal 511, BUSY, probe collision and held replies");
  endtask

  initial begin
    logic [2:0] losing;
    fold_next_i = 10'd512;
    clk = 1'b0;
    rst_n = 1'b0;
    cursor = '0;
    ddr_bytes_i = 64'h1_0000_0000;
    req_valid = '0;
    req = '0;
    rsp_ready = '1;
    {lsu_smem_store_inflight_i, lsu_gmem_store_inflight_i, cta_close_req_i} = '0;
    {idx_probe_done, idx_probe_ok, idx_busy_i, idx_claimable_i, bar_parity_i, idx_locked_i} = '0;
    {mma_cmd_ready, mma_live_rd_overlap, mma_live_wr_overlap, mma_any_live_i} = '0;
    {commit_req_ready, commit_any_live_i, win_cmd_ready, win_active_i, valid_map_i} = '0;
    {tma_desc_valid_i, tma_desc_i, tma_issue_req_ready, tma_pending_lines_i} = '0;
    {bar_router_rsp, bar_tx_bytes_i, bar_valid_i, bar_can_arrive_i} = '0;
    {bar_warp_waiting_i, bar_warp_woke_i, l1d_fence_req_ready, l1d_fence_done_i} = '0;
    {idx_drained_i, dot_empty_i, tmem_drained_i, win_drained_i, tma_drained_i} = '1;
    {bar_drained_i, smem_lsu_wr_drained_i, smem_drained_i} = '1;
    tick();
    rst_n = 1'b1;
    descriptors();
    // A one-line tile ends exactly at a 4 GiB aperture, then exceeds
    // it by one burst. Exercise the reachable descriptor limit first.
    tma_desc_valid_i = 8'd1;
    tma_desc_i[0] = {2'd0, 10'd1, 32'h0400_0000, DdrBase};
    tma_issue_req_ready = 1'b1;
    for (int k = 0; k < 2; k++) begin
      req[0] = request(0, 4'h5, 0, 64'hffff_ff80 + 64'(k)*64'd64);
      offer(1);
      check_rsp(0, k == 0);
      assert (tma_issue_req_valid == (k == 0));
      tick();
    end
    // An older warp wins the grant. A valid TMA is already pending even
    // though neither the engine nor its launch pulse indicates activity.
    req[cursor] = request(int'(cursor), 4'h2, 0, 0);
    losing = cursor + 3'd1;
    req[losing] = request(int'(losing), 4'h5, 0, 0);
    req_valid = (8'b1 << cursor) | (8'b1 << losing);
    #1;
    assert (memory_pending_o && !tma_issue_req_valid);
    tick();
    req_valid = '0;
    #1;
    assert (memory_pending_o && !tma_issue_req_valid);
    check_rsp(cursor, 1);
    tick();
    assert (memory_pending_o && tma_issue_req_valid);
    check_rsp(cursor, 1);
    tick();
    assert (!memory_pending_o);
    for (int scale = 0; scale < 4; scale++) issues(scale);
    issue_contention();
    reply_contention();
    for (int n = 0; n < 3; n++) begin
      for (int trial = 0; trial < 512; trial++) sources(n, trial);
    end
    if (ENABLE_FOLD) submits();
    if (rsp_valid != '0 || req_ready != '1) $fatal(1, "router did not drain");
    $display("PASS router parallel arbitration, descriptor checks and MMA source banks");
    $finish;
  end
endmodule
