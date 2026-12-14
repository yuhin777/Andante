// Exercise register descriptors after the SIMT core has decoded all opcode
// bits. A small peer supplies memory pressure and publishes retained slots.
module tb_v2_router import openbpu4_pkg::*; #(
  parameter bit ENABLE_K32 = 1'b1,
  parameter bit ENABLE_DIRECT = 1'b1,
  parameter bit ENABLE_VEC = 1'b1,
  parameter bit COMPACT_STATUS = 1'b0
) ();
  logic clk = 0, rst_n = 0;
  logic [7:0] req_valid, req_ready, rsp_valid, rsp_ready;
  custom2_req_t [7:0] req;
  custom2_sync_rsp_t [7:0] rsp;
  logic [7:0] warp_waiting_o, warp_woke_o;
  logic cta_close_req_i, cta_close_ack_o, cta_clear_o;
  logic [3:0][511:0] valid_map_i;
  logic mma_cmd_valid, mma_cmd_ready, mma_valid_set_en;
  logic [1:0] mma_valid_d_rg, mma_valid_n_code;
  logic [8:0] mma_valid_d_col;
  mma_cmd_t mma_cmd;
  logic vec_cmd_valid, vec_cmd_ready, vec_hazard, vec_busy, vec_done, permit;
  vec_cmd_t vec_cmd, vec_active;
  logic [1:0] vec_slot_live;
  logic [1:0][2:0] vec_slot_wid;
  logic idx_busy_i, idx_probe_req, idx_probe_abort, idx_pending_o, idx_step1_reject_o, idx_start_valid;
  logic commit_req_valid, tma_desc_wr_valid, tma_issue_req_valid, bar_router_req_valid;
  bar_router_req_t bar_router_req;
  bar_router_rsp_t bar_router_rsp;
  logic [7:0] bar_warp_waiting_i, bar_warp_woke_i;
  logic expect_bar, mma_live_wr_overlap;
  logic expect_memory, expect_fence, l1d_fence_req_ready, l1d_fence_done_i;
  logic win_cmd_valid, smem_fence_fire_o, l1d_fence_req_valid, memory_pending_o;
  win_active_t win_active_i;
  win_cmd_t win_cmd;
  logic win_cmd_ready;
  int cases, vector_starts;

  assign win_cmd_ready = !win_active_i.busy && !vec_busy;
  assign vec_cmd_ready = win_cmd_ready && permit;
  openbpu4_cmd_router #(.ENABLE_K32(ENABLE_K32), .ENABLE_DIRECT(ENABLE_DIRECT),
                         .ENABLE_VEC(ENABLE_VEC), .ENABLE_FOLD(1'b1),
                         .COMPACT_STATUS(COMPACT_STATUS)) dut (
    .ddr_bytes_i(64'h4000000), .lsu_smem_store_inflight_i('0), .lsu_gmem_store_inflight_i('0),
    .fold_next_i('0), .idx_probe_done('0), .idx_probe_ok('0), .idx_drained_i(!idx_busy_i),
    .dot_empty_i(1'b1), .idx_claimable_i('0), .bar_parity_i('0), .idx_locked_i('0), .idx_start(),
    .win_qry_rg(), .win_qry_col(), .win_qry_is_ld16(), .mma_live_rd_overlap('0),
    .mma_any_live_i('0), .commit_req_ready(1'b1),
    .commit_req(), .commit_any_live_i('0), .tmem_drained_i(1'b1),
    .win_drained_i(win_cmd_ready), .tma_desc_wr(), .tma_desc_valid_i('0),
    .tma_desc_i('0), .tma_issue_req_ready(1'b1), .tma_issue_req(), .tma_pending_lines_i('0),
    .tma_drained_i(1'b1), .bar_tx_bytes_i('0), .bar_valid_i('0), .bar_can_arrive_i('0),
    .bar_drained_i(1'b1), .smem_lsu_wr_drained_i(1'b1), .smem_drained_i(1'b1),
    .*
  );

  always_ff @(posedge clk) begin
    if (!rst_n) vector_starts <= 0;
    if (!rst_n || cta_clear_o) begin
      vec_active <= '0;
      vec_busy <= 0;
      vec_slot_live <= '0;
      vec_slot_wid <= '0;
    end else if (vec_cmd_valid) begin
      assert (!vec_busy && vec_cmd_ready);
      vector_starts <= vector_starts + 1;
      vec_busy <= 1;
      vec_active <= vec_cmd;
    end else if (vec_done) begin
      assert (vec_busy);
      vec_busy <= 0;
      if (!vec_active.mode && vec_active.op == 3) begin
        vec_slot_live[vec_active.slot] <= 1;
        vec_slot_wid[vec_active.slot] <= vec_active.wid;
      end
      if (!vec_active.mode && vec_active.op == 4)
        vec_slot_live[vec_active.slot] <= 0;
    end
    if (rst_n)
      assert (!(idx_probe_req || idx_probe_abort || idx_start_valid || idx_step1_reject_o ||
                idx_pending_o || commit_req_valid || tma_desc_wr_valid || tma_issue_req_valid ||
                (bar_router_req_valid !== expect_bar) || (l1d_fence_req_valid !== expect_fence) ||
                (memory_pending_o !== expect_memory)));
  end

  function automatic custom2_req_t mma(input int fmt, n, layout = 0, base = 'h4000,
                                        pitch = 5, footer = 0, index = 0);
    custom2_req_t r;
    logic [21:0] ext;
    r = {2'd0,3'd0,5'd7,8'hff,2'b11,64'd0,64'd0};
    ext = {1'b0,3'(layout),6'(pitch),9'(footer),3'(index)};
    r.rs1[34:24] = {2'd3,9'd480};
    r.rs2[19:0] = {2'(fmt),2'(n),16'(base)};
    {r.rs1[50:40],r.rs2[50:40]} = layout == 0 ? 22'd0 : ext;
    return r;
  endfunction
  function automatic custom2_req_t vec(input int op, x, y, z, s,
                                        input int index = 0, mode = 0, slot = 0);
    return {2'd3,3'(op),5'd21,8'hff,2'b11,
            31'd0,11'(z),11'(y),11'(x),op == 2 ? 32'h2edb_e6ff : 32'd0,
            11'd0,1'(slot),1'(mode),3'(index),16'(s)};
  endfunction

  task automatic tick;
    #4 clk = 1;
    #4 clk = 0;
    #1;
  endtask
  task automatic offer(input custom2_req_t r, input logic [2:0] w);
    assert (req_ready[w]);
    req[w] = r;
    req_valid = 8'b1 << w;
    tick();
    req_valid = '0;
    #1;
    // All vectors, including malformed ones, and the legal windows in
    // these tests take one edge to launch the registered dependency query.
    if ((r.funct7_lo == 3 && ENABLE_VEC) ||
        (r.funct7_lo == 0 && r.funct3 inside {3'd3,3'd6,3'd7})) begin
      assert (!rsp_valid[w] && !vec_cmd_valid && !win_cmd_valid);
      tick();
    end
  endtask
  task automatic check_decision(input logic [2:0] w, input bit ok);
    custom2_req_t r;
    logic is_vec, is_mma;
    logic [21:0] ext;
    r = req[w];
    ext = {r.rs1[50:40],r.rs2[50:40]};
    is_vec = ok && r.funct7_lo == 3;
    is_mma = ok && {r.funct7_lo,r.funct3} == 0;
    if (rsp_valid !== (8'b1 << w) ||
        rsp[w] !== {w,r.rd,1'b0,is_vec,ok ? 32'd0 : 32'hffff_ffff} ||
        mma_cmd_valid !== is_mma || mma_valid_set_en !== is_mma ||
        vec_cmd_valid !== is_vec || win_cmd_valid)
      $fatal(1, "decision %0d w=%0d op=%0d/%0d a=%h b=%h ok=%b rsp=%h/%h",
             cases,w,r.funct7_lo,r.funct3,r.rs1,r.rs2,ok,rsp_valid,rsp[w]);
    if (is_mma) begin
      assert ({mma_cmd.wid,mma_cmd.fmt,mma_cmd.n_code,mma_cmd.a_tmem,mma_cmd.accum,
               mma_cmd.a_rg,mma_cmd.a_addr,mma_cmd.b_offset, mma_cmd.d_rg,mma_cmd.d_col} ==
              {w,r.rs2[19:16],r.rs2[20],r.rs2[21],r.rs1[17:0],r.rs2[15:0],r.rs1[34:24]});
      assert ({mma_valid_d_rg,mma_valid_d_col,mma_valid_n_code} == {r.rs1[34:24],r.rs2[17:16]});
      if (mma_cmd.fmt == 2) begin
        assert ({mma_cmd.sa_rg,mma_cmd.sa_col,mma_cmd.sb_rg,mma_cmd.sb_col} == ext);
        assert (mma_cmd.layout == 0);
      end else begin
        assert ({mma_cmd.layout,mma_cmd.pitch,mma_cmd.footer_line,mma_cmd.scale_idx} == ext[20:0]);
      end
    end
    if (is_vec)
      assert (vec_cmd == {w,r.rd,r.funct3,r.rs1[10:0],r.rs1[21:11],r.rs1[32:22],
                          r.rs2[15:0],r.rs2[18:16],r.rs2[19],r.rs2[20],r.rs2[63:32]});
    cases++;
    tick();
  endtask
  task automatic complete_vec;
    logic [7:0] warp;
    warp = 8'b1 << vec_active.wid;
    assert (vec_busy && warp_waiting_o == warp && warp_woke_o == 0);
    vec_done = 1;
    #1;
    assert (warp_woke_o == warp && warp_waiting_o == warp);
    tick();
    vec_done = 0;
    #1;
    assert (!vec_busy && warp_waiting_o == 0 && warp_woke_o == 0);
  endtask
  task automatic send(input custom2_req_t r, input bit ok, input logic [2:0] w = 0);
    offer(r,w);
    check_decision(w,ok);
    if (ok && r.funct7_lo == 3) complete_vec();
  endtask

  function automatic custom2_req_t barrier(input logic [2:0] op, input logic [4:0] rd,
                                            input logic [3:0] slot, input logic [63:0] arg);
    return {2'd1,op,rd,8'hff,2'b11,60'd0,slot,arg};
  endfunction

  // W2's first reply stays backpressured through every subsequent decision.
  // Poison the peer response on other grants. Its request payload is a don't-care
  // until valid, even when the next legal barrier has already been selected.
  task automatic check_contender(input logic [2:0] w, input bit fire,
                                 input logic [31:0] status, input bit park = 0);
    custom2_req_t r;
    logic window, vector;
    r = req[w];
    window = r.funct7_lo == 0;
    vector = r.funct7_lo == 3;
    expect_bar = fire;
    bar_router_rsp = fire ? {1'b1,park,status} : {2'b11,32'hbad0_cafe};
    #1;
    assert (rsp_valid === (8'h04 | (8'd1 << w)) && !req_ready[2] &&
            rsp[2] === {3'd2,5'd12,2'b01,32'd1} &&
            rsp[w] === {w,r.rd,window,park || vector,status})
      else $fatal(1, "barrier arbitration W%0d replies=%h W2=%h winner=%h",w,rsp_valid,rsp[2],rsp[w]);
    assert (warp_waiting_o == (bar_warp_waiting_i | (vec_busy ? 8'h02 : 8'h00)) &&
            warp_woke_o == bar_warp_woke_i);
    assert (!mma_cmd_valid && !mma_valid_set_en && win_cmd_valid == window &&
            vec_cmd_valid == vector && bar_router_req_valid == fire);
    if (bar_router_req_valid)
      assert (bar_router_req === {r.funct3,w,r.rs1[3:0],r.rs2[23:0]});
    if (window)
      assert (win_cmd_ready && win_cmd == {w,r.rd,1'b0,r.funct3[0],r.rs1[17:16],r.rs1[8:0]});
    if (vector)
      assert (vec_cmd_ready && vec_cmd == {w,r.rd,r.funct3,r.rs1[10:0],r.rs1[21:11],r.rs1[32:22],
                                           r.rs2[15:0],r.rs2[18:16],r.rs2[19],r.rs2[20],r.rs2[63:32]});
    cases++;
    tick();
    expect_bar = 0;
  endtask

  task automatic barrier_contention;
    // Set the main cursor to W1. A barrier parks on slot 11 during
    // query capture. Its held response cannot block the next decision.
    send(mma(0,1),1,0);
    req[0] = barrier(4,10,5,2);               // Invalid Wait phase.
    req[1] = ENABLE_VEC ? vec(2,64,128,384,'hfa00) :
                         {2'd0,3'd7,5'd11,8'hff,2'b11,64'h2_0080,64'd0};
    req[2] = barrier(4,12,11,1);
    req[3] = barrier(0,13,1,0);               // Zero Init count.
    req[4] = {2'd0,3'd6,5'd14,8'hff,2'b11,64'h1_0100,64'd0};
    req[5] = barrier(0,15,4,255);
    req[6] = barrier(2,16,7,64'h100_0000);    // Arrive overflow before truncation.
    req[7] = barrier(2,17,11,0);
    vec_hazard = ENABLE_VEC;
    mma_live_wr_overlap = !ENABLE_VEC;
    rsp_ready[2] = 0;
    assert (req_ready == '1);
    req_valid = '1;
    tick();
    req_valid = '0;
    check_contender(2,1,1,1);
    bar_warp_waiting_i = 8'h04;
    // W1 rotates on the blocked probe as W3 rejects. W4 beats a legal Init.
    check_contender(3,0,'1);
    vec_hazard = 0;
    mma_live_wr_overlap = 0;
    check_contender(4,0,0);
    // Refill lower-numbered ports. W7's Arrive must still beat W3 and W4
    // in round-robin order, even with the malformed W6 ahead of it.
    assert (req_ready[3] && req_ready[4]);
    req[3] = barrier(1,23,4,64'hdb_7788);
    req[4] = barrier(3,24,4,1);
    req_valid = 8'h18;
    check_contender(5,1,0);
    req_valid = '0;
    check_contender(6,0,'1);
    bar_warp_woke_i = 8'h04;
    check_contender(7,1,1);
    bar_warp_woke_i = 0;
    bar_warp_waiting_i = 0;

    // After wrap W1 dispatches once before either younger barrier.
    check_contender(0,0,'1);
    check_contender(1,0,0);
    check_contender(3,1,0);
    check_contender(4,1,1);
    assert (rsp_valid == 8'h04 && rsp[2] == {3'd2,5'd12,2'b01,32'd1} &&
            !bar_router_req_valid && !win_cmd_valid && !vec_cmd_valid);
    rsp_ready = '1;
    tick();
    assert (rsp_valid == 0 && req_ready == '1);
    if (ENABLE_VEC) complete_vec();
  endtask

  // A well-formed TEST can still be rejected by the Barrier. The full
  // reply must survive backpressure and unrelated invalid peer data.
  task automatic barrier_status(input logic [31:0] status);
    custom2_sync_rsp_t expected;
    expected = {3'd5,5'd31,2'b00,status};
    rsp_ready[5] = 0;
    offer(barrier(3,31,9,0),5);
    expect_bar = 1;
    bar_router_rsp = {status != 32'hffff_ffff,1'b0,status};
    #1;
    assert (bar_router_req_valid && rsp_valid == 8'h20 && rsp[5] === expected);
    tick();
    expect_bar = 0;
    bar_router_rsp = {2'b11,32'hbad0_cafe};
    repeat (2) begin
      #1;
      assert (!bar_router_req_valid && !req_ready[5] && rsp_valid == 8'h20 &&
              rsp[5] === expected);
      tick();
    end
    rsp_ready[5] = 1;
    #1;
    assert (rsp_valid == 8'h20 && rsp[5] === expected);
    tick();
    assert (req_ready == '1 && rsp_valid == 0);
    cases++;
  endtask

  task automatic check_mma;
    custom2_req_t r;
    bit good;
    int last_base, width, fmt, n;
    for (int f = 0; f < 4; ++f)
      for (int p = 0; p < 4; ++p)
        for (int l = 0; l < 8; ++l) begin
          good = p < 3 && (f != 3 || ENABLE_K32) &&
                 (f == 2 || l == 0 || (ENABLE_DIRECT &&
                  ((f == 0 && p == 1 && l inside {1,2}) ||
                   (f == 0 && p == 2 && l inside {3,4}) ||
                   (f == 3 && p == 2 && l == 5))));
          send(mma(f,p,l), good);
        end
    if (!ENABLE_K32 || !ENABLE_DIRECT) return;
    for (int l = 1; l <= 5; ++l) begin
      width = l == 1 ? 16 : l == 4 ? 64 : 32;
      fmt = l == 5 ? 3 : 0;
      n = l < 3 ? 1 : 2;
      last_base = 65536 - (l == 5 ? 31 : 15)*128*5 - width;
      send(mma(fmt,n,l,last_base),1);
      send(mma(fmt,n,l,last_base+width),0);
      send(mma(fmt,n,l,last_base-1),0);
      send(mma(fmt,n,l,0,0),0);
      send(mma(fmt,n,l,0,5,511,6),l == 1);
      send(mma(fmt,n,l,0,5,0,7),0);
      r = mma(fmt,n,l);
      r.rs1[50] = 1;
      send(r,0);
    end
    send(mma(3,2,5,'h3000,63),0);
    send(mma(3,2,0,'hfc00),1);
    send(mma(3,2,0,'hfc80),0);
    r = mma(3,2,5);
    r.rs1 = 64'h00028a01000000c0;
    r.rs2 = 64'h00000000001e4000;
    send(r,1);
    r.rs1 = 64'h00028a01000000c8;
    r.rs2 = 64'h00000000003e9000;
    send(r,1);
    for (int j = 0; j < 64; ++j) begin
      r = mma(3,2,5);
      if (j inside {[18:23],[35:39],[51:63]}) begin
        r.rs1[j] = 1;
        send(r,0);
      end
      r = mma(3,2,5);
      if (j inside {[22:39],[51:63]}) begin
        r.rs2[j] = 1;
        send(r,0);
      end
    end
    r = mma(3,2,5);
    r.rs2[21:20] = 3;
    r.rs1[15:0] = 504;
    send(r,1);
    for (int j = 0; j < 32; ++j) begin
      valid_map_i[3][480+j] = 0;
      send(r,0);
      valid_map_i = '1;
      if (j < 8) begin
        valid_map_i[0][504+j] = 0;
        send(r,0);
        valid_map_i = '1;
      end
    end
    r.rs1[17:16] = 3;
    send(r,0);
    r.rs1[17:0] = 508;
    send(r,0);
    r = mma(3,2,5);
    r.rs1[32:24] = 484;
    send(r,0);
    // Layout zero reserves its entire extension outside MXFP4.
    r = mma(3,2);
    r.rs2[40] = 1;
    send(r,0);
  endtask

  task automatic check_vector;
    custom2_req_t r, scale, pack, update, rotary, bf16;
    scale = vec(2,64,128,508,'hfe00,6);
    pack = vec(3,128,192,0,'hffc0);
    update = vec(4,512,256,0,'hffe0);
    rotary = vec(4,960,0,0,'hffe0,0,1);
    bf16 = vec(3,64,224,0,0,0,1);
    send(scale,1);
    send(bf16,1);
    send(rotary,1);
    send(vec(2,64,128,508,'hfe80),0);
    send(vec(2,64,128,508,64),0);
    send(vec(2,64,128,508,0,7),0);
    send(vec(2,64,128,508,0,2,1),0);
    send(vec(2,64,128,508,0,2,0,1),0);
    send(vec(2,64,64,384,0),0);
    send(vec(2,64,128,124,0),0);
    send(vec(2,64,128,188,0),0);
    send(vec(2,64,128,510,0),0);
    send(vec(2,64,160,508,0),0);
    send(vec(2,96,128,508,0),0);
    send(vec(3,128,160,0,0),0);
    send(vec(3,128,208,0,0),0);
    send(vec(3,128,192,4,0),0);
    send(vec(3,128,192,0,'hffe0),0);
    send(vec(3,128,192,0,0,1),0);
    send(vec(3,128,192,0,64,0,1),0);
    send(vec(3,128,192,0,0,0,1,1),0);
    send(vec(4,960,64,0,0,0,1),0);
    send(vec(4,960,0,0,0,0,1,1),0);
    send(vec(4,960,0,0,'hfff0,0,1),0);
    send(vec(4,960,0,4,0,0,1),0);
    send(vec(4,960,0,0,0,1,1),0);
    for (int j = 0; j < 64; ++j) begin
      if (j >= 33) begin
        r = scale;
        r.rs1[j] = 1;
        send(r,0);
      end
      if (j >= 21) begin
        r = pack;
        r.rs2[j] = 1;
        send(r,0);
      end
      valid_map_i[0][64+j] = 0;
      send(scale,0);
      valid_map_i = '1;
    end

    // Reentrant software cannot reuse a live slot or consume its peer.
    // Mode 1 and intermediate waits preserve ownership of both slots.
    send(update,0);
    send(pack,1,2);
    send(pack,0,2);
    send(pack,0,3);
    send(update,0,3);
    r = pack;
    r.rs2[20] = 1;
    send(r,1,3);
    send(rotary,1,2);
    send(bf16,1,3);
    send({2'd0,3'd2,5'd0,8'hff,2'b11,128'd0},1,2);
    send({2'd1,3'd6,5'd0,8'hff,2'b11,128'd0},1,3);
    assert (vec_slot_live == 3 && vec_slot_wid == {3'd3,3'd2});
    send(vec(4,512,512,0,0),0,2);
    for (int j = 0; j < 64; ++j) begin
      valid_map_i[0][256+j] = 0;
      send(update,0,2);
      valid_map_i = '1;
    end
    send(update,1,2);
    assert (vec_slot_live == 2);
    send(update,0,2);
    update.rs2[20] = 1;
    send(update,1,3);
    assert (!(|vec_slot_live));

    for (int j = 0; j < 4; ++j) begin
      case (j)
        0: r = mma(3,2,5);
        1: r = scale;
        2: r = bf16;
        default: r = rotary;
      endcase
      for (int i = 0; i < 8; ++i) begin
        r.simt_mask[i] = 0;
        send(r,0);
        r.simt_mask = '1;
      end
      r.rs1_uniform = 0;
      send(r,0);
      r.rs1_uniform = 1;
      r.rs2_uniform = 0;
      send(r,0);
      r.rs2_uniform = 1;
      r.rd = 0;
      send(r,1,7);
    end
  endtask

  task automatic interlocks;
    custom2_req_t r, pack, scale;
    custom2_sync_rsp_t saved;
    int count;
    pack = vec(3,128,192,0,0,0,1);
    scale = vec(2,64,128,384,'hfa00);
    // The vector probe must wait for an older MMA to publish a missing
    // input. No transfer may escape with a stale validity decision.
    valid_map_i[0][65] = 0;
    vec_hazard = 1;
    offer(scale,1);
    repeat (64) begin
      assert (rsp_valid == 0 && !vec_cmd_valid && vec_cmd.wid == 1);
      tick();
    end
    valid_map_i[0][65] = 1;
    vec_hazard = 0;
    permit = 0;
    tick();
    assert (rsp_valid == 0 && !vec_cmd_valid);
    permit = 1;
    #1;
    check_decision(1,1);
    // A malformed mask is a static error. Warp 3 needs no vector resource
    // to reject it while warp 1 is parked on an in-flight command.
    count = vector_starts;
    r = scale;
    r.simt_mask = 8'h7f;
    assert (vec_busy && !vec_cmd_ready && warp_waiting_o == 8'h02);
    send(r,0,3);
    assert (vec_busy && vec_active.wid == 1 && warp_waiting_o == 8'h02 &&
            warp_woke_o == 0 && vector_starts == count);
    // Read-only X may be shared. A read of Y is fenced through completion.
    r = mma(3,2,5);
    r.rs2[20] = 1;
    r.rs1[15:0] = 64;
    send(r,1,2);
    r.rs1[15:0] = 128;
    offer(r,2);
    assert (rsp_valid == 0 && !mma_cmd_valid);
    complete_vec();
    check_decision(2,1);

    // PACK reserves the complete destination. Simulate invalidating its
    // upper 16 columns at publication and reject the held read on recheck.
    pack.rs2[19] = 0;
    offer(pack,4);
    check_decision(4,1);
    r.rs1[15:0] = 208;
    offer(r,3);
    repeat (4) begin
      assert (rsp_valid == 0 && !mma_cmd_valid);
      tick();
    end
    vec_done = 1;
    #1;
    assert (!mma_cmd_valid && rsp_valid == 0 && warp_woke_o == 8'h10);
    tick();
    vec_done = 0;
    valid_map_i[0][208+:16] = '0;
    #1;
    check_decision(3,0);
    valid_map_i = '1;
    send(vec(4,512,256,0,0),1,4);

    // An UPDATE to numerator [384,448) leaves [448,512) usable. Block
    // overlapping writes to X and any future read of Y by a younger D.
    offer(vec(4,896,256,0,0,0,1),1);
    // The scale-only form forbids Y.
    check_decision(1,0);
    offer(vec(4,896,0,0,0,0,1),1);
    check_decision(1,1);
    r = mma(0,2,4);
    r.rs1[34:24] = 11'd960;
    send(r,1,5);
    r.rs1[34:24] = 11'd928;
    offer(r,5);
    assert (!mma_cmd_valid && rsp_valid == 0);
    complete_vec();
    check_decision(5,1);

    // An independently accepted reply can outlive the vector's wake.
    // Keep the held status stable and never resubmit the operation.
    count = vector_starts;
    rsp_ready[6] = 0;
    offer(scale,6);
    saved = rsp[6];
    check_decision(6,1);
    complete_vec();
    repeat (4) begin
      assert (rsp_valid == 8'h40 && rsp[6] == saved && !vec_cmd_valid);
      tick();
    end
    rsp_ready = '1;
    tick();
    assert (rsp_valid == 0 && vector_starts == count+1);

    // A live scalar window prevents vector acceptance. A live vector
    // prevents a window transfer, including its completion edge.
    win_active_i = {1'b1,1'b1,2'd0,9'd64,9'd79};
    offer(scale,0);
    assert (rsp_valid == 0 && !vec_cmd_valid);
    win_active_i = '0;
    #1;
    check_decision(0,1);
    offer({2'd0,3'd6,5'd7,8'hff,2'b11,64'd128,64'd0},1);
    assert (rsp_valid == 0 && !win_cmd_valid);
    complete_vec();
    assert (rsp_valid == 2 && rsp[1].is_async_win && win_cmd_valid);
    tick();
    // Final close waits for the parked owner's publication and wake.
    offer(scale,2);
    check_decision(2,1);
    idx_busy_i = 0;
    cta_close_req_i = 1;
    repeat (4) begin
      tick();
      assert (!cta_clear_o && !cta_close_ack_o);
    end
    complete_vec();
    assert (!cta_clear_o && !cta_close_ack_o);
    tick();
    assert (cta_clear_o && cta_close_ack_o);
    cta_close_req_i = 0;
    tick();
  endtask

  // A sibling MMA wins on the first hazard-free vector query. Its new D
  // invalidates that permission. A disjoint LD16 can still make progress.
  task automatic probe_recheck;
    custom2_req_t r;
    send(mma(0,1),1,7);
    req[1] = vec(2,64,128,384,'hfa00);
    req_valid = 8'h02;
    tick();
    assert (!rsp_valid[1] && !vec_cmd_valid && !req_ready[1]);
    r = mma(0,1);
    r.rs1[34:24] = 11'd128;
    req[0] = r;
    req[2] = {2'd0,3'd6,5'd7,8'hff,2'b11,64'h3_01f0,64'd0};
    req_valid = 8'h05;
    tick();
    req_valid = '0;
    assert (vec_cmd.wid == 1 && !vec_hazard && !vec_cmd_valid);
    check_decision(0,1);
    vec_hazard = 1;
    #1;
    assert (vec_cmd.wid == 1 && rsp_valid == 0 && !vec_cmd_valid && !win_cmd_valid);
    tick();
    assert (rsp_valid == 8'h04 && rsp[2].is_async_win && win_cmd_valid &&
            win_cmd == {3'd2,5'd7,2'd0,2'd3,9'd496});
    tick();
    assert (vec_cmd.wid == 1 && rsp_valid == 0 && !vec_cmd_valid);
    vec_hazard = 0;
    #1;
    check_decision(1,1);
    complete_vec();
    assert (req_ready == '1 && rsp_valid == 0);

    // Reset cancels a blocked resident query and all refill candidates.
    req[0] = req[1];
    vec_hazard = 1;
    req_valid = 8'h03;
    tick();
    req_valid = '0;
    tick();
    assert (req_ready == 8'hfc && rsp_valid == 0 && !vec_cmd_valid);
    rst_n = 0;
    vec_hazard = 0;
    #1;
    assert (!vec_cmd_valid && rsp_valid == 0);
    tick();
    rst_n = 1;
    repeat (3) begin
      assert (req_ready == '1 && rsp_valid == 0 && !vec_cmd_valid);
      tick();
    end
  endtask

  // Count FENCE.GMEM from the incoming offer through dispatch. A held
  // response cannot reissue the fence, even when its warp has woken.
  task automatic fence_drain;
    custom2_req_t r;
    r = {2'd1,3'd7,5'd4,8'hff,2'b11,64'd0,64'd0};
    l1d_fence_req_ready = 0;
    expect_memory = 1;
    rsp_ready[3] = 0;
    offer(r, 3);
    repeat (2) begin
      assert (!req_ready[3] && !rsp_valid[3]);
      tick();
    end
    l1d_fence_req_ready = 1;
    expect_fence = 1;
    #1;
    assert (rsp_valid[3] && rsp[3].park_warp && rsp[3].status == 0);
    tick();
    expect_memory = 0;
    expect_fence = 0;
    l1d_fence_req_ready = 0;
    assert (warp_waiting_o[3] && !warp_woke_o[3] && rsp_valid[3]);
    tick();
    l1d_fence_done_i = 1;
    #1;
    assert (warp_woke_o[3] && !req_ready[3] && rsp_valid[3]);
    tick();
    l1d_fence_done_i = 0;
    rsp_ready[3] = 1;
    tick();
    assert (req_ready[3] && !(|warp_waiting_o) && !rsp_valid[3]);
    // A rejected offer also counts while pending but never reaches L1D.
    l1d_fence_req_ready = 1;
    expect_memory = 1;
    r.rs1 = 1;
    offer(r, 3);
    assert (rsp_valid[3] && rsp[3].status == '1 && !rsp[3].park_warp);
    tick();
    expect_memory = 0;
    tick();
  endtask

  initial begin
    expect_memory = 0;
    expect_fence = 0;
    l1d_fence_req_ready = 1;
    l1d_fence_done_i = 0;
    req = '0;
    req_valid = 0;
    rsp_ready = '1;
    valid_map_i = '1;
    win_active_i = '0;
    mma_live_wr_overlap = 0;
    expect_bar = 0;
    bar_router_rsp = '0;
    bar_warp_waiting_i = 0;
    bar_warp_woke_i = 0;
    idx_busy_i = 1;
    vec_done = 0;
    vec_hazard = 0;
    permit = 1;
    mma_cmd_ready = 1;
    cta_close_req_i = 0;
    cases = 0;
    repeat (2) tick();
    rst_n = 1;
    barrier_contention();
    barrier_status(0);
    barrier_status(1);
    barrier_status('1);
    if (!COMPACT_STATUS) barrier_status(32'h8123_4567);
    check_mma();
    if (ENABLE_VEC) begin
      probe_recheck();
      check_vector();
      interlocks();
    end
    fence_drain();
    assert (rsp_valid == 0 && req_ready == 8'hff && !vec_busy && !(|vec_slot_live));
    $display("PASS V2 router decisions=%0d vector_starts=%0d K32=%b direct=%b vector=%b compact=%b",
             cases,vector_starts,ENABLE_K32,ENABLE_DIRECT,ENABLE_VEC,COMPACT_STATUS);
    $finish;
  end
endmodule
