// Exercise the real record, dot, credit and commit paths with a bank model.
// Old C is read back from granted writes. ACKs are independently delayed.
module tb_v2_tensor import openbpu4_pkg::*; import openbpu4_tensor_pkg::*; ();
  localparam int DOT_P = 2;
  logic clk = 0, rst_n = 0, cta_clear = 0;
  always #5 clk = ~clk;
  int cycles, admitted, completed, issued, slices, writes, acks, arrivals, guards;
  int expected_beats, expected_slices;
  logic exhausted, free_service;
  logic mma_cmd_valid, mma_cmd_ready, mma_admit_fire, mma_any_live;
  mma_cmd_t mma_cmd;
  logic [2:0] mma_admit_wid;
  logic [1:0] mma_admit_rec;
  logic [3:0] engine_done_mask;
  logic commit_req_valid, commit_req_ready, commit_any_live;
  commit_req_t commit_req;
  logic [7:0] commit_deliver_valid;
  logic [7:0][3:0] commit_deliver_slot;
  logic [15:0][3:0] commit_slot_count;
  logic tc_smem_rd_req_valid, tc_smem_rd_req_ready, tc_smem_rd_rsp_valid, tc_smem_rd_rsp_ready;
  tc_smem_rd_req_t tc_smem_rd_req;
  tc_smem_rd_rsp_t tc_smem_rd_rsp;
  logic [15:0] tc_d_wr_req_valid, tc_d_wr_req_ready, tc_d_wr_ack_valid, tc_d_wr_ack_ready;
  tc_d_wr_req_t [15:0] tc_d_wr_req;
  tc_d_wr_ack_t [15:0] tc_d_wr_ack;
  logic [15:0] tc_c_rd_req_valid, tc_c_rd_req_ready, tc_c_rd_rsp_valid, tc_c_rd_rsp_ready;
  tc_c_rd_req_t [15:0] tc_c_rd_req;
  tc_c_rd_rsp_t [15:0] tc_c_rd_rsp;
  logic [15:0] tc_a_rd_req_valid, tc_a_rd_req_ready, tc_a_rd_rsp_valid, tc_a_rd_rsp_ready;
  tc_a_rd_req_t [15:0] tc_a_rd_req;
  tc_a_rd_rsp_t [15:0] tc_a_rd_rsp;
  logic [15:0] tc_scale_rd_req_valid, tc_scale_rd_req_ready, tc_scale_rd_rsp_valid, tc_scale_rd_rsp_ready;
  tc_scale_rd_req_t [15:0] tc_scale_rd_req;
  tc_scale_rd_rsp_t [15:0] tc_scale_rd_rsp;
  logic wide_beat_valid, wide_beat_ready, wide_beat_o, k32_beat_valid, k32_beat_ready, block_short;
  logic fp4_beat_valid, fp4_beat_ready, fp4_beat_o, d_slice_valid, d_slice_ready, dot_empty_i;
  logic [274+288*DOT_P-1:0] wide_beat;
  logic [289+304*DOT_P-1:0] fp4_beat;
  d_slice_req_t d_slice;
  logic [4:0] d_ack_count_o;
  // Emulate scans taking the K64 input mid-slice. K16/K32 can still
  // issue and all outstanding requests must drain at the original latency.
  logic reserve;
  wire owned = reserve && cycles[3];
  int held, wide_overlap, k32_overlap;
  openbpu4_tc_commit_tracker commits (.*);
  openbpu4_tc_mma_engine #(.DOT_P(DOT_P), .ENABLE_DIRECT(1'b1)) engine (
    .fp4_owned_i(owned),
    .vec_cmd('0), .vec_hazard(),
    .win_qry_rg('0), .win_qry_col('0), .win_qry_is_ld16(1'b0),
    .mma_live_rd_overlap(), .mma_live_wr_overlap(), .win_dep_rg_i('0),
    .win_dep_col_lo_i('0), .win_dep_col_hi_i('0), .win_dep_is_st16_i(1'b0),
    .win_dep_ok_o(), .*
  );
  openbpu4_tc_dot_array #(.DOT_P(DOT_P), .ENABLE_K32(1'b1)) dots (
    .cim_data_i('0),
    .empty_o(dot_empty_i), .*
  );
  assign tc_smem_rd_req_ready = free_service || cycles % 7 != 4;
  assign tc_d_wr_req_ready = free_service ? '1 :
      cycles < 76 ? '0 : cycles % 5 == 3 ? 16'h5555 : 16'hffff;
  assign tc_a_rd_req_ready = !free_service && cycles % 3 == 1 ? 16'h3333 : '1;
  assign tc_c_rd_req_ready = !free_service && cycles % 3 == 2 ? 16'hcccc : '1;
  assign tc_scale_rd_req_ready = '1;

  function automatic logic [1023:0] panel(input logic [8:0] line);
    logic [1023:0] row;
    if (line == 500) return {128{8'd127}};
    if (line >= 128) begin
      case ((int'(line) - 128) % 5)
        0: return {128{8'h38}};
        1,2: return {64{16'h3f80}};
        default: return {64{16'hb838}};
      endcase
    end
    if (line == 64 || line == 65) begin
      for (int i = 0; i < 4; ++i)
        row[256*i+:256] = i[0] ? {32{8'hb8}} : {32{8'h38}};
      return row;
    end
    case (line[5:4])
      2'd0: return {64{16'h3f80}};
      2'd1: return {64{16'h3c00}};
      2'd2: return {256{4'h2}};
      default: return {128{8'h38}};
    endcase
  endfunction
  always_ff @(posedge clk) begin
    tc_smem_rd_rsp_valid <= rst_n && tc_smem_rd_req_valid && tc_smem_rd_req_ready;
    tc_smem_rd_rsp <= {panel(tc_smem_rd_req.line),tc_smem_rd_req.tag};
  end
  for (genvar b = 0; b < 16; ++b) begin : g_bank
    logic [127:0] ram [256];
    logic [2:0] wr;
    logic [2:0][7:0] tags;
    logic a_pending, c_pending, s_pending;
    tc_c_rd_rsp_t old_c;
    tc_a_rd_rsp_t old_a;
    tc_scale_rd_rsp_t old_s;
    wire grant = tc_d_wr_req_valid[b] && tc_d_wr_req_ready[b];
    always_ff @(posedge clk) begin
      if (grant) ram[tc_d_wr_req[b].addr] <= tc_d_wr_req[b].data;
      wr <= rst_n ? {wr[1:0],grant} : '0;
      tags <= {tags[1:0], tc_d_wr_req[b].tag};
      a_pending <= rst_n && tc_a_rd_req_valid[b] && tc_a_rd_req_ready[b];
      c_pending <= rst_n && tc_c_rd_req_valid[b] && tc_c_rd_req_ready[b];
      s_pending <= rst_n && tc_scale_rd_req_valid[b] && tc_scale_rd_req_ready[b];
      old_c <= {ram[tc_c_rd_req[b].addr],tc_c_rd_req[b].tag};
      old_a <= {{16{8'h38}},tc_a_rd_req[b].tag};
      old_s <= {{8{16'h7f7f}},tc_scale_rd_req[b].tag};
      tc_a_rd_rsp[b] <= old_a;
      tc_c_rd_rsp[b] <= old_c;
      tc_scale_rd_rsp[b] <= old_s;
      tc_a_rd_rsp_valid[b] <= rst_n && a_pending;
      tc_c_rd_rsp_valid[b] <= rst_n && c_pending;
      tc_scale_rd_rsp_valid[b] <= rst_n && s_pending;
    end
    assign tc_d_wr_ack_valid[b] = wr[2];
    assign tc_d_wr_ack[b] = tags[2];
  end

  logic [3:0][31:0] expected;
  logic [5:0] long_tail;
  logic [4:0] short_tail;
  logic [3:0] last_done;
  // Cold contiguous N8 under free service grants A0, A1 and B0 at
  // admission +1, +2 and +3. The first beat waits for the stored B0
  // even though all other sources are usable on its return edge.
  int cold_admit;
  always_ff @(posedge clk) if (rst_n && free_service) begin
    if (mma_admit_fire && !mma_any_live) cold_admit <= cycles;
    if (mma_any_live && cycles <= cold_admit + 36) begin
      assert (engine.issue == (cycles >= cold_admit + 5));
      if (cycles == cold_admit + 3)
        assert (tc_smem_rd_req_valid && tc_smem_rd_req_ready &&
                tc_smem_rd_req.tag == {engine.exec_q,3'b100});
      if (cycles == cold_admit + 4) begin
        assert (tc_smem_rd_rsp_valid && tc_smem_rd_rsp.tag == {engine.exec_q,3'b100});
        assert (engine.first_beat && (&engine.a_ready) && !engine.b_ready &&
                !engine.operands_ready && !block_short && engine.credits_q == 2);
        if (engine.cmd.fmt == 2)
          assert ((&engine.sa_rcvd_q[engine.exec_q[0]]) && (&engine.sb_rcvd_q[0]));
      end
      if (cycles == cold_admit + 5)
        assert (engine.first_beat && engine.b_line_rcvd_q[0] && engine.operands_ready);
      if (cycles == cold_admit + 36) assert (engine.end_cmd);
    end
  end
  always_ff @(posedge clk) if (rst_n) begin
    cycles <= cycles + 1;
    if (owned) begin
      assert (!fp4_beat_valid);
      if (engine.operands_ready && engine.cmd.fmt == 2 && !block_short) held <= held + 1;
      if (wide_beat_o) wide_overlap <= wide_overlap + 1;
      if (k32_beat_valid && k32_beat_ready) k32_overlap <= k32_overlap + 1;
    end
    if (cycles > 10000) $fatal(1, "Tensor watchdog");
    if (mma_admit_fire) begin
      assert (mma_admit_rec == admitted[1:0] && !last_done[mma_admit_rec]);
      admitted <= admitted + 1;
      expected[mma_admit_rec] <= mma_cmd.fmt == 2'd3 ?
          (mma_cmd.accum ? 32'h42800000 : 32'h42000000) :
          (mma_cmd.fmt == 2'd2 ? 32'h42800000 : 32'h41800000);
    end
    last_done <= engine_done_mask;
    completed <= completed + $countones(engine_done_mask);
    issued <= issued + int'(engine.issue);
    writes <= writes + $countones(tc_d_wr_req_valid & tc_d_wr_req_ready);
    acks <= acks + int'(d_ack_count_o);
    arrivals <= arrivals + $countones(commit_deliver_valid);
    if (engine.credits_q == 0 && engine.first_beat && engine.executing) exhausted <= 1;
    if (block_short && engine.operands_ready && engine.cmd.fmt != 3) begin
      guards <= guards + 1;
      assert (!wide_beat_valid && !fp4_beat_valid && !engine.issue);
    end
    long_tail <= {long_tail[4:0],engine.end_slice && k32_beat_valid};
    short_tail <= {short_tail[3:0],engine.end_slice && !k32_beat_valid};
    assert (d_slice_valid == (long_tail[5] || short_tail[4]));
    if (d_slice_valid) begin
      slices <= slices + 1;
      assert (d_slice_ready);
      if (engine.rec_cmd_q[d_slice.rec_id].layout == 5) begin
        for (int r = 0; r < 8; ++r)
          for (int j = 0; j < 4; ++j)
            assert (d_slice.data[r][j] == {r[0]^j[0],expected[d_slice.rec_id][30:0]});
      end else if (d_slice.data !== {32{expected[d_slice.rec_id]}})
        $fatal(1, "Bad assembled D at cycle %0d id %0d got %h expected %h",
               cycles, d_slice.rec_id,d_slice.data,expected[d_slice.rec_id]);
    end
  end
  // Sample before the rising-edge updates. Four N8 commands occupy the
  // queue. The held N16 request must get exactly the vacated head ID.
  // The next slice needs 16 accepted beats, beyond this observation window.
  task automatic check_reuse(input logic [1:0] fmt);
    int e, latency, capture, grant, ack, retire, deliver;
    logic [1:0] id;
    id = admitted[1:0];
    latency = fmt == 3 ? 6 : 5;
    do begin
      @(posedge clk);
      assert (mma_cmd_valid && !mma_cmd_ready && !mma_admit_fire);
      assert (!engine.retire && !engine_done_mask[id] && commit_deliver_valid == 0);
    end while (!engine.end_cmd);
    e = cycles;
    assert (engine.beat_tag == {id,2'd1,7'd121,1'b1,2'd3,2'd3,1'b1});
    assert ({k32_beat_valid && k32_beat_ready,fp4_beat_o,wide_beat_o} ==
            {fmt == 3,fmt == 2,!fmt[1]});
    for (int dt = 0; dt <= latency+6; ++dt) begin
      if (dt != 0) @(posedge clk);
      assert (cycles == e + dt && mma_cmd_valid && mma_admit_rec == id);
      assert (d_slice_valid == (dt == latency));
      assert (engine.pop == (dt == latency+1));
      assert (engine.d_occupancy == 2'(dt == latency+1));
      assert (engine.wr_fire == (dt == latency+1 ? 16'h00ff : 16'd0));
      assert (tc_d_wr_ack_valid == (dt == latency+4 ? 16'h00ff : 16'd0));
      assert (engine_done_mask == (dt == latency+4 ? (4'd1 << id) : 4'd0));
      assert (engine.retire == (dt == latency+5));
      assert (commit_deliver_valid == 8'(dt == latency+5));
      assert (commit_slot_count[9] == 4'(dt <= latency+5));
      assert (commits.pending_q[0] == (dt <= latency+4 ? (4'd1 << id) : 4'd0));
      assert (mma_cmd_ready == (dt == latency+6) && mma_admit_fire == mma_cmd_ready);
      assert (engine.rec_valid_q[id] == !mma_cmd_ready);
      assert (engine.rec_count_q == (mma_cmd_ready ? 3'd3 : 3'd4));
      if (d_slice_valid) begin
        capture = cycles;
        assert (d_slice_ready && d_slice.rec_id == id && d_slice.last_slice && d_slice.cb == 121);
      end
      if (engine.pop) begin
        grant = cycles;
        for (int b = 0; b < 8; ++b)
          assert (tc_d_wr_req[b].tag == {id,3'd1,b[2:0]} && tc_d_wr_req[b].addr == 124);
      end
      if (|tc_d_wr_ack_valid) begin
        ack = cycles;
        for (int b = 0; b < 8; ++b)
          assert (tc_d_wr_ack_ready[b] && tc_d_wr_ack[b] == {id,3'd1,b[2:0]});
      end
      if (engine.retire) begin
        retire = cycles;
        assert (engine.head_q == id);
      end
      if (commit_deliver_valid[0]) begin
        deliver = cycles;
        assert (commit_deliver_slot[0] == 9);
      end
    end
    $display("FREE fmt=%0d record=%0d e=%0d capture=%0d grant=%0d ack_done=%0d retire=%0d commit=%0d reuse=%0d",
             fmt,id,e,capture,grant,ack,retire,deliver,cycles);
  endtask

  task automatic send(input logic [1:0] fmt, n, input logic from_tmem, accum,
                      input logic [2:0] layout = 0, input bit timed = 0);
    mma_cmd = '0;
    mma_cmd.wid = 1;
    mma_cmd.n_code = n;
    mma_cmd.fmt = fmt;
    // Read the two K64 scale banks together so B0 is the last operand.
    if (free_service && fmt == 2) mma_cmd.sb_col = 9'd4;
    mma_cmd.a_tmem = from_tmem;
    mma_cmd.a_addr = from_tmem ? 16'd64 : (16'(fmt) << 11);
    mma_cmd.b_offset = (16'(fmt) << 11) + 16'd256;
    if (layout != 0) begin
      mma_cmd.layout = layout;
      mma_cmd.pitch = 5;
      case (layout)
        1: begin
          mma_cmd.b_offset = 16'h4010;
          mma_cmd.footer_line = 500;
          mma_cmd.scale_idx = 6;
        end
        2: mma_cmd.b_offset = 16'h40a0;
        4: mma_cmd.b_offset = 16'h4140;
        5: begin
          mma_cmd.a_addr = 16'h2000;
          mma_cmd.b_offset = 16'h41a0;
        end
        default: $fatal(1, "Unsupported layout");
      endcase
    end
    mma_cmd.d_rg = 1;
    mma_cmd.d_col = 9'd480;
    mma_cmd.accum = accum;
    mma_cmd_valid = 1;
    if (timed) check_reuse(fmt);
    else do @(posedge clk); while (!mma_cmd_ready);
    @(negedge clk);
    mma_cmd_valid = 0;
    expected_slices += 2 << n;
    expected_beats += 32 << n;
  endtask
  task automatic commit;
    commit_req_valid = 1;
    do @(posedge clk); while (!commit_req_ready);
    @(negedge clk);
    commit_req_valid = 0;
  endtask
  task automatic free_timing;
    for (int f = 0; f < 4; ++f) begin
      send(f[1:0], 0, 0, 0);
      commit(); // Snapshot just the head, before filling the other entries.
      repeat (3) send(f[1:0], 0, 0, 0);
      send(f[1:0], 1, 0, 0, 0, 1);
      // Five admissions per case rotate the reused ID through 0..3.
      assert (engine.rec_valid_q[f[1:0]] && engine.rec_cmd_q[f[1:0]].n_code == 1 &&
              !engine.rec_terminal_q[f[1:0]] && engine.slice_ack_q[f[1:0]] == '0);
      commit();
      while (mma_any_live || commit_any_live || !dot_empty_i) @(negedge clk);
      assert (dot_empty_i && engine.credits_q == 2 && arrivals == 2*(f+1));
    end
    assert (admitted == 20 && completed == 20 && issued == 768 && slices == 48);
    assert (writes == 384 && acks == writes && !exhausted);
    cta_clear = 1;
    @(negedge clk);
    $display("TENSOR FREE PASS records=%0d commits=%0d beats=%0d slices=%0d ACKs=%0d",
             admitted,arrivals,issued,slices,acks);
  endtask

  task automatic contention;
    commit();
    // Alternate N and A locations and read every result back as C.
    for (int n = 0; n < 3; ++n) begin
      for (int loc = 0; loc < 2; ++loc) begin
        send(3, n[1:0], loc[0], 0);
        send(3, n[1:0], loc[0], 1);
        send(2'(n), 0, 0, 0);
        commit();
      end
    end
    send(0, 1, 0, 0, 1);
    send(0, 1, 0, 0, 2);
    send(3, 2, 0, 0, 5);
    send(3, 2, 0, 1, 5);
    send(0, 2, 0, 0, 4);
    send(3, 0, 0, 0);
    commit();
    while (mma_any_live || commit_any_live || !dot_empty_i) @(negedge clk);
    repeat (6) @(negedge clk);
    assert (dot_empty_i && exhausted && guards >= 6);
    assert (admitted == 24 && completed == 24 && arrivals == 8 && issued == expected_beats);
    assert (slices == expected_slices && writes == 8*slices && acks == writes);
    cta_clear = 1;
    @(negedge clk);
    $display("TENSOR PASS records=%0d commits=%0d guards=%0d beats=%0d slices=%0d ACKs=%0d",
             admitted,arrivals,guards,issued,slices,acks);
  endtask

  initial begin
    reserve = $test$plusargs("reserve");
    free_service = $test$plusargs("free_service");
    commit_req = {3'd1,4'd9};
    commit_req_valid = 0;
    mma_cmd_valid = 0;
    mma_cmd = '0;
    repeat (3) @(negedge clk);
    rst_n = 1;
    if (free_service) free_timing();
    else contention();
    if (reserve) begin
      assert (held > 0 && wide_overlap > 0 && k32_overlap > 0);
      $display("K64 blocked=%0d K16 overlap=%0d K32 overlap=%0d",held,wide_overlap,k32_overlap);
    end
    $finish;
  end
endmodule
