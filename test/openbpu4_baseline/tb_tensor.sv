module tb_tensor
  import openbpu4_pkg::*;
#(parameter int unsigned DOT_P = 4, parameter bit ENABLE_IDX = 1'b0);
  logic clk;
  logic rst_n;
  logic cta_clear;
  logic mma_cmd_valid;
  logic mma_cmd_ready;
  mma_cmd_t mma_cmd;
  logic mma_admit_fire;
  logic [2:0] mma_admit_wid;
  logic [1:0] mma_admit_rec;
  logic [3:0] engine_done_mask;
  logic mma_any_live;
  logic [1:0] win_qry_rg;
  logic [8:0] win_qry_col;
  logic win_qry_is_ld16;
  logic mma_live_rd_overlap;
  logic mma_live_wr_overlap;
  logic tc_smem_rd_req_valid;
  logic tc_smem_rd_req_ready;
  tc_smem_rd_req_t tc_smem_rd_req;
  logic tc_smem_rd_rsp_valid;
  logic tc_smem_rd_rsp_ready;
  tc_smem_rd_rsp_t tc_smem_rd_rsp;
  logic mma_valid_set_en;
  logic [1:0] mma_valid_d_rg;
  logic [8:0] mma_valid_d_col;
  logic [1:0] mma_valid_n_code;
  logic [3:0][511:0] valid_map_o;
  logic [15:0] same_word_defer_o;
  logic win_cmd_valid;
  logic win_cmd_ready;
  win_cmd_t win_cmd;
  win_active_t win_active_o;
  logic win_freg_wr_valid;
  logic win_freg_wr_ready;
  win_freg_wr_t win_freg_wr;
  logic win_freg_rd_req_valid;
  win_freg_rd_req_t win_freg_rd_req;
  logic [255:0] win_freg_rd_rsp_data;
  logic async_ireg_wr_valid;
  logic async_ireg_wr_ready;
  async_ireg_wr_t async_ireg_wr;
  logic [7:0][15:0] win_freg_busy_o;
  logic [7:0][31:1] win_ireg_busy_o;
  logic wide_beat_o;
  logic fp4_beat_o;
  logic [4:0] d_ack_count_o;
  logic tmem_drained_o;
  logic win_drained_o;
  localparam int BEATS = 32 / DOT_P;
  logic stalls_done;
  tb_tensor_stalls #(.DOT_P(DOT_P)) stalls (.clk, .rst_n, .done(stalls_done));
  logic idx_fp4_beat_valid, idx_fp4_beat_ready, idx_fp4_rsp_valid, dot_empty_o;
  logic [289+304*DOT_P-1:0] idx_fp4_beat;
  logic [17+32*DOT_P-1:0] idx_fp4_rsp;
  openbpu4_tensor #(.DOT_P(DOT_P), .ENABLE_IDX(ENABLE_IDX)) dut (
    .vec_cmd_valid(1'b0), .vec_cmd('0), .vec_cmd_ready(), .vec_hazard(), .vec_busy(),
    .vec_done(), .vec_active(), .vec_flags(), .vec_slot_live(), .vec_slot_wid(), .*
  );
  // Unit E2M1 inputs and unit UE8M0 factors give exactly 64.0 per lane.
  logic [16:0] idx_tag_q;
  logic [4:0] idx_due_q;
  logic [4:0][16:0] idx_expected_q;
  logic saw_parallel_q, saw_priority_q, saw_return_q;
  assign idx_fp4_beat = {idx_tag_q, {(DOT_P*64){4'h2}}, {64{4'h2}},
                         {DOT_P{16'h7f7f}}, 16'h7f7f, {DOT_P{32'd0}}};
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      idx_tag_q <= '0;
      idx_due_q <= '0;
      saw_parallel_q <= 0;
      saw_priority_q <= 0;
      saw_return_q <= 0;
    end else begin
      idx_due_q <= {idx_due_q[3:0], idx_fp4_beat_valid && idx_fp4_beat_ready};
      idx_expected_q <= {idx_expected_q[3:0], idx_tag_q};
      if (idx_fp4_beat_valid && idx_fp4_beat_ready) idx_tag_q <= idx_tag_q + 17'd1;
      if (idx_fp4_beat_valid && wide_beat_o && idx_fp4_beat_ready) saw_parallel_q <= 1;
      if (idx_fp4_beat_valid && fp4_beat_o && !idx_fp4_beat_ready) saw_priority_q <= 1;
      if (idx_fp4_rsp_valid && dut.d_slice_valid) saw_return_q <= 1;
      if (idx_fp4_beat_ready != !fp4_beat_o) $fatal(1, "native priority");
      if (idx_fp4_rsp_valid != idx_due_q[4]) $fatal(1, "IDX latency");
      if (idx_fp4_rsp_valid && idx_fp4_rsp !== {idx_expected_q[4], {DOT_P{32'h4280_0000}}})
        $fatal(1, "IDX tag or data");
    end
  end

  assign mma_valid_set_en = mma_admit_fire;
  assign mma_valid_d_rg = mma_cmd.d_rg;
  assign mma_valid_d_col = mma_cmd.d_col;
  assign mma_valid_n_code = mma_cmd.n_code;
  assign tc_smem_rd_req_ready = 1'b1;
  initial clk = 1'b0;
  always #5 clk = ~clk;

  // Three SMEM panels contain +1 in their respective encodings. Alternating
  // FP16 rows/columns carry negative signs to expose any transposition.
  function automatic logic [1023:0] line_data(input logic [8:0] line);
    logic [1023:0] data;
    case (line[5:4])
      2'd0: data = {64{16'h3f80}};
      2'd1: for (int v = 0; v < 4; v++)
        data[256*v+:256] = {16{(line[3:0] < 2 ? v[0] : v[1]), 15'h3c00}};
      default: data = {256{4'h2}};
    endcase
    return data;
  endfunction
  function automatic logic [31:0] rf_word(input int lane, input int freg);
    case (freg)
      0: return 32'hbeef_807f;  // UE8M0 factors 1, 2
      1, 2, 3, 4: return 32'h1234_7f7f;
      default: return 32'h5100_0000 + 32'(256*lane + freg);
    endcase
  endfunction
  always_ff @(posedge clk) begin
    tc_smem_rd_rsp_valid <= rst_n && tc_smem_rd_req_valid;
    tc_smem_rd_rsp <= {line_data(tc_smem_rd_req.line), tc_smem_rd_req.tag};
    if (win_freg_rd_req_valid)
      for (int i = 0; i < 8; i++)
        win_freg_rd_rsp_data[32*i+:32] <= rf_word(i, int'(win_freg_rd_req.freg_idx));
  end

  int cycles, admissions, completions, beats, first_cycle, last_cycle, first_done;
  logic [8:0] slice_tail, cmd_tail;
  logic check_train;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cycles <= 0;
      admissions <= 0;
      completions <= 0;
      beats <= 0;
      first_cycle <= 0;
      last_cycle <= 0;
      first_done <= 0;
      slice_tail <= '0;
      cmd_tail <= '0;
    end else begin
      cycles <= cycles + 1;
      if (cycles > 10000) $fatal(1, "tensor watchdog");
      if (mma_admit_fire) begin
        if (mma_admit_rec != admissions[1:0] || mma_admit_wid != mma_cmd.wid)
          $fatal(1, "queue ID");
        if (admissions == 4 && cycles != first_done + 2) $fatal(1, "fifth admission");
        admissions <= admissions + 1;
      end
      if (wide_beat_o || fp4_beat_o) begin
        if (check_train && beats != 0 && cycles != last_cycle + 1) $fatal(1, "issue bubble");
        if (beats == 0) first_cycle <= cycles;
        last_cycle <= cycles;
        beats <= beats + 1;
      end
      slice_tail <= {slice_tail[7:0], dut.engine.end_slice};
      cmd_tail <= {cmd_tail[7:0], dut.engine.end_cmd};
      if (dut.d_slice_valid != slice_tail[4]) $fatal(1, "assembler latency");
      if ($countones(dut.tc_d_wr_req_valid) != (slice_tail[5] ? 8 : 0))
        $fatal(1, "D grant latency");
      if (d_ack_count_o != (slice_tail[8] ? 5'd8 : 5'd0)) $fatal(1, "D ACK latency");
      if ((|engine_done_mask) != cmd_tail[8]) $fatal(1, "completion latency");
      if (|engine_done_mask) begin
        if (engine_done_mask != (4'd1 << completions[1:0])) $fatal(1, "completion ID");
        if (completions == 0) first_done <= cycles;
        completions <= completions + 1;
      end
    end
  end

  task automatic send_mma(input logic [1:0] fmt, n_code, rg, input logic [8:0] base,
                          input logic accum, a_tmem,
                          input logic [1:0] a_rg = 2'd0, input logic [8:0] a_col = 9'd352);
    mma_cmd = '0;
    mma_cmd.wid = 3'd6;
    mma_cmd.fmt = fmt;
    mma_cmd.n_code = n_code;
    mma_cmd.d_rg = rg;
    mma_cmd.d_col = base;
    mma_cmd.accum = accum;
    mma_cmd.a_tmem = a_tmem;
    mma_cmd.a_rg = a_tmem ? a_rg : 2'd0;
    mma_cmd.a_addr = a_tmem ? {7'd0, a_col} : (16'(fmt) << 11);
    mma_cmd.b_offset = (16'(fmt) << 11) + 16'd256;
    if (fmt == 2'd2) begin
      mma_cmd.sa_rg = 2'd3;
      mma_cmd.sb_rg = 2'd3;
      mma_cmd.sa_col = 9'd3;
      mma_cmd.sb_col = 9'd4;
    end
    mma_cmd_valid = 1'b1;
    do @(posedge clk); while (!mma_cmd_ready);
    @(negedge clk);
    mma_cmd_valid = 1'b0;
    if (!valid_map_o[rg][base]) $fatal(1, "missing D validity");
  endtask

  task automatic send_win(input logic [1:0] op, rg, input logic [8:0] col, input logic [4:0] rd);
    win_cmd = {3'd2, rd, op, rg, col};
    win_cmd_valid = 1'b1;
    do @(posedge clk); while (!win_cmd_ready);
    @(negedge clk);
    win_cmd_valid = 1'b0;
    if (!win_active_o.busy) $fatal(1, "missing window interlock");
    if (rd != 0 && !win_ireg_busy_o[2][rd]) $fatal(1, "missing integer scoreboard");
    if (op != 2'd2 && win_freg_busy_o[2] != '1) $fatal(1, "missing FP scoreboard");
  endtask

  task automatic read_col(input logic [1:0] rg, input logic [8:0] col,
                          input logic [31:0] expected, input logic signed_rows);
    send_win(2'd2, rg, col, 5'd7);
    while (!async_ireg_wr_valid) @(negedge clk);
    for (int i = 0; i < 8; i++) begin
      logic [31:0] value;
      value = expected;
      if (signed_rows) value[31] = i[0] ^ col[1];
      if (async_ireg_wr.data[64*i+:64] !== {32'd0, value})
        $fatal(1, "rg=%0d col=%0d row=%0d got %h expected %h", rg, col, i,
               async_ireg_wr.data[64*i+:64], value);
    end
    @(negedge clk);
    if (!win_drained_o) $fatal(1, "READ did not drain");
  endtask

  initial begin
    int before_beats, expected_beats, first_end;
    async_ireg_wr_t saved;
    rst_n = 1'b0;
    cta_clear = 1'b0;
    idx_fp4_beat_valid = 1'b0;
    mma_cmd_valid = 1'b0;
    mma_cmd = '0;
    win_cmd_valid = 1'b0;
    win_cmd = '0;
    win_qry_rg = 2'd0;
    win_qry_col = 9'd0;
    win_qry_is_ld16 = 1'b0;
    win_freg_wr_ready = 1'b1;
    async_ireg_wr_ready = 1'b1;
    check_train = 1'b1;
    repeat (3) @(negedge clk);
    rst_n = 1'b1;
    idx_fp4_beat_valid = ENABLE_IDX;

    // Saturate the four entries, then wait with a fifth command held valid.
    for (int i = 0; i < 5; i++) send_mma(0, 0, 0, 9'(8*i), 0, 0);
    while (mma_any_live) @(negedge clk);
    if (completions != 5 || beats != 10*BEATS || last_cycle-first_cycle+1 != 10*BEATS)
      $fatal(1, "train throughput");
    check_train = 1'b0;
    if (valid_map_o[0][39:0] != '1 || valid_map_o[1] != '0) $fatal(1, "row isolation");
    read_col(0, 39, 32'h4180_0000, 0);

    // An unaligned ST16 crosses five blocks. Status is suppressed for x0.
    send_win(1, 3, 3, 0);
    while (!dut.win_st16_valid_set_en) begin
      if (valid_map_o[3] != '0 || async_ireg_wr_valid) $fatal(1, "early ST16 status");
      @(negedge clk);
    end
    if (!win_active_o.busy || valid_map_o[3] != '0) $fatal(1, "ST16 ACK bypass");
    // Disjoint updates in one row on the same edge. Both cross a segment.
    assert (mma_cmd_ready);
    send_mma(0, 2, 3, 28, 0, 0);
    if (!win_drained_o || valid_map_o[3] != ((512'hffff << 3) | (512'hffff_ffff << 28)))
      $fatal(1, "concurrent ST16 release and MMA admission");
    while (mma_any_live) @(negedge clk);

    async_ireg_wr_ready = 1'b0;
    send_win(2, 3, 18, 31);
    while (!async_ireg_wr_valid) @(negedge clk);
    saved = async_ireg_wr;
    for (int i = 0; i < 8; i++)
      if (saved.data[64*i+:64] !== {32'd0, rf_word(i, 15)}) $fatal(1, "distinct lane data");
    repeat (4) begin
      @(negedge clk);
      if (win_active_o.busy || !async_ireg_wr_valid || async_ireg_wr !== saved ||
          win_cmd_ready || !win_ireg_busy_o[2][31]) $fatal(1, "READ spill");
    end
    async_ireg_wr_ready = 1'b1;
    @(negedge clk);
    if (!win_drained_o) $fatal(1, "spill drain");

    send_win(0, 3, 1, 5);
    for (int j = 0; j < 16; j++) begin
      while (!win_freg_wr_valid) @(negedge clk);
      if (win_freg_wr.freg_idx != j[3:0] || !win_freg_busy_o[2][j] ||
          !win_freg_wr.set_dirty_fs || win_freg_wr.lane_mask != '1) $fatal(1, "LD16 metadata");
      for (int i = 0; i < 8; i++)
        if (win_freg_wr.data32[32*i+:32] !== (j < 2 ? 32'hffff_ffff : rf_word(i,j-2)))
          $fatal(1, "LD16 lane=%0d j=%0d", i, j);
      @(negedge clk);
      if (win_freg_busy_o[2][j]) $fatal(1, "lingering FP scoreboard");
    end
    if (!async_ireg_wr_valid || async_ireg_wr.data != '0) $fatal(1, "LD16 status");
    @(negedge clk);

    // Both K paths, all three shapes and every output cell, including the
    // combinational bypass in the bottom-right corner of the final slice.
    for (int f = 0; f < 3; f++) begin
      for (int n = 0; n < 3; n++) begin
        before_beats = beats;
        expected_beats = (2 << n)*BEATS;
        send_mma(f[1:0], n[1:0], 1, 480, 0, 0);
        while (!(wide_beat_o || fp4_beat_o)) @(negedge clk);
        repeat (expected_beats) begin
          if ((f == 2) != fp4_beat_o || (f != 2) != wide_beat_o) $fatal(1, "fold bubble");
          @(negedge clk);
        end
        while (mma_any_live) @(negedge clk);
        if (beats - before_beats != expected_beats) $fatal(1, "issue count");
        for (int col = 480; col < 480 + (8 << n); col++)
          read_col(1, 9'(col), f == 2 ? 32'h42c0_0000 : 32'h4180_0000, f == 1);
      end
    end

    // The second command reads the first one's D as packed BF16. Each row
    // has eight copies of {16.0, 0.0}, so its product against ones is 128.
    win_qry_col = 9'd352;
    send_mma(0, 0, 0, 352, 0, 0);
    send_mma(0, 0, 2, 64, 0, 1);
    if (!mma_live_wr_overlap || !mma_live_rd_overlap) $fatal(1, "missing dependency");
    while (!dut.engine.end_cmd) @(negedge clk);
    first_end = cycles;
    @(negedge clk);
    while (!wide_beat_o) @(negedge clk);
    if (cycles - first_end != 13 || mma_live_rd_overlap || mma_live_wr_overlap)
      $fatal(1, "TMEM A dependency release");
    while (mma_any_live) @(negedge clk);
    read_col(2, 71, 32'h4300_0000, 0);

    send_mma(0, 2, 2, 128, 0, 0);
    send_mma(0, 2, 2, 128, 1, 0);
    while (mma_any_live) @(negedge clk);
    for (int col = 128; col < 160; col++) read_col(2, 9'(col), 32'h4200_0000, 0);

    // Window overlap queries near the top of TMEM must saturate at 511 rather than wrapping.
    send_mma(0, 0, 1, 504, 0, 0);
    win_qry_rg = 2'd1;
    win_qry_col = 9'd504;
    win_qry_is_ld16 = 1'b1;
    #1;
    if (!mma_live_rd_overlap || !mma_live_wr_overlap) $fatal(1, "504 LD16 query missed 504..511");
    win_qry_is_ld16 = 1'b0;
    #1;
    if (!mma_live_rd_overlap || !mma_live_wr_overlap) $fatal(1, "504 READ/WR query missed 504..511");
    win_qry_col = 9'd500;
    win_qry_is_ld16 = 1'b1;
    #1;
    if (!mma_live_rd_overlap || !mma_live_wr_overlap) $fatal(1, "500 LD16 query missed 504..511");
    win_qry_col = 9'd0;
    win_qry_is_ld16 = 1'b1;
    #1;
    if (mma_live_rd_overlap || mma_live_wr_overlap) $fatal(1, "false overlap at col 0");
    while (mma_any_live) @(negedge clk);
    win_qry_col = 9'd504;
    #1;
    if (mma_live_rd_overlap || mma_live_wr_overlap) $fatal(1, "stale 504 overlap after drain");

    send_mma(0, 0, 1, 0, 0, 0);
    win_qry_rg = 2'd1;
    win_qry_col = 9'd504;
    win_qry_is_ld16 = 1'b1;
    #1;
    if (mma_live_rd_overlap || mma_live_wr_overlap) $fatal(1, "504 query wrapped onto col 0..7");
    win_qry_is_ld16 = 1'b0;
    #1;
    if (mma_live_rd_overlap || mma_live_wr_overlap) $fatal(1, "504 WR query wrapped onto col 0..7");
    while (mma_any_live) @(negedge clk);

    send_mma(0, 0, 2, 200, 0, 1, 2'd1, 9'd504);
    win_qry_rg = 2'd1;
    win_qry_col = 9'd504;
    win_qry_is_ld16 = 1'b1;
    #1;
    if (mma_live_rd_overlap || !mma_live_wr_overlap) $fatal(1, "504 TMEM A capture hazard");
    while (mma_any_live) @(negedge clk);

    // Concurrent TMEM A capture hazard: ST16 reaching ST_ISSUE while MMA 0 retired D
    // but MMA 1 is still capturing TMEM A (0, 352..359) stalls through g + 2,
    // releases at g + 3 (+13), and leaves MMA 1's captured TMEM A intact.
    win_qry_rg = 2'd0;
    win_qry_col = 9'd352;
    win_qry_is_ld16 = 1'b1;
    send_mma(0, 0, 0, 352, 0, 0);
    send_mma(0, 0, 2, 160, 0, 1);
    while (!dut.engine.end_cmd) @(negedge clk);
    first_end = cycles;
    @(negedge clk);
    send_win(1, 0, 352, 0);
    while (cycles < first_end + 10) @(negedge clk);
    for (int k = 10; k <= 12; k++) begin
      if (cycles != first_end + k) $fatal(1, "unexpected cycle alignment");
      if (dut.window.state_q != 4'd7 || mma_live_rd_overlap || !mma_live_wr_overlap ||
          dut.window.win_dep_ok_i || (|dut.window.win_wr_req_valid))
        $fatal(1, "ST16 bypassed TMEM A capture hazard at +%0d", k);
      @(negedge clk);
    end
    if (cycles != first_end + 13 || !wide_beat_o || mma_live_rd_overlap ||
        mma_live_wr_overlap || !dut.window.win_dep_ok_i || !(|dut.window.win_wr_req_valid))
      $fatal(1, "TMEM A capture hazard did not release at +13");
    while (mma_any_live || !win_drained_o) @(negedge clk);
    read_col(2, 167, 32'h4300_0000, 0);
    read_col(0, 352, 32'hbeef_807f, 0);
    read_col(0, 356, 32'h1234_7f7f, 0);

    if (!win_drained_o || !tmem_drained_o || admissions != completions) $fatal(1, "drain");
    if (ENABLE_IDX) begin
      if (!saw_parallel_q || !saw_priority_q || !saw_return_q || !dut.native_empty || dot_empty_o)
        $fatal(1, "IDX overlap or independent completion");
      idx_fp4_beat_valid = 0;
      repeat (5) @(negedge clk);
      if (!dot_empty_o) $fatal(1, "IDX drain");
    end
    // Publish ST16 with the last ACK even if X cannot accept its status.
    async_ireg_wr_ready = 1'b0;
    send_win(2'd1, 2'd3, 9'd493, 5'd31);
    while (!dut.win_st16_valid_set_en) begin
      if (async_ireg_wr_valid || (|valid_map_o[3][508:493])) $fatal(1, "early ST16 publish");
      @(negedge clk);
    end
    if ($countones(dut.win_wr_ack_valid) != 8 || !win_active_o.busy ||
        !async_ireg_wr_valid || async_ireg_wr !== {3'd2, 5'd31, 8'hff, 512'd0} ||
        (|valid_map_o[3][508:493])) $fatal(1, "final ST16 ACK or status");
    saved = async_ireg_wr;
    repeat (4) begin
      @(negedge clk);
      if (dut.win_st16_valid_set_en || win_active_o.busy || win_cmd_ready || win_drained_o ||
          !async_ireg_wr_valid || async_ireg_wr !== saved || !win_ireg_busy_o[2][31] ||
          valid_map_o[3][508:493] != '1) $fatal(1, "ST16 status hold");
    end
    async_ireg_wr_ready = 1'b1;
    @(negedge clk);
    if (!win_drained_o || !win_cmd_ready || win_ireg_busy_o[2][31] || async_ireg_wr_valid)
      $fatal(1, "ST16 first reuse edge");

    cta_clear = 1'b1;
    @(negedge clk);
    if (!stalls_done) $fatal(1, "stall tests did not finish");
    if (valid_map_o != '0) $fatal(1, "CTA validity clear");
    $display("PASS tb_tensor DOT_P=%0d commands=%0d beats=%0d", DOT_P, completions, beats);
    $finish;
  end
endmodule

// Exercise stalls that cannot be created by the always-ready production
// sinks. A separate bank fabric drives the real engine's two old-C slots.
module tb_tensor_stalls
  import openbpu4_pkg::*;
  import openbpu4_tensor_pkg::*;
#(parameter int unsigned DOT_P = 4) (
  input logic clk, rst_n,
  output logic done
);
  logic [15:0] tc_d_wr_req_valid;
  logic [15:0] tc_d_wr_req_ready;
  tc_d_wr_req_t [15:0] tc_d_wr_req;
  logic [15:0] tc_d_wr_ack_valid;
  logic [15:0] tc_d_wr_ack_ready;
  tc_d_wr_ack_t [15:0] tc_d_wr_ack;
  logic [15:0] tc_c_rd_req_valid;
  logic [15:0] tc_c_rd_req_ready;
  tc_c_rd_req_t [15:0] tc_c_rd_req;
  logic [15:0] tc_c_rd_rsp_valid;
  logic [15:0] tc_c_rd_rsp_ready;
  tc_c_rd_rsp_t [15:0] tc_c_rd_rsp;
  logic [15:0] tc_scale_rd_req_valid;
  logic [15:0] tc_scale_rd_req_ready;
  tc_scale_rd_req_t [15:0] tc_scale_rd_req;
  logic [15:0] tc_scale_rd_rsp_valid;
  logic [15:0] tc_scale_rd_rsp_ready;
  tc_scale_rd_rsp_t [15:0] tc_scale_rd_rsp;
  logic [15:0] tc_a_rd_req_valid;
  logic [15:0] tc_a_rd_req_ready;
  tc_a_rd_req_t [15:0] tc_a_rd_req;
  logic [15:0] tc_a_rd_rsp_valid;
  logic [15:0] tc_a_rd_rsp_ready;
  tc_a_rd_rsp_t [15:0] tc_a_rd_rsp;
  logic [15:0] win_rd_req_valid;
  logic [15:0] win_rd_req_ready;
  win_rd_req_t [15:0] win_rd_req;
  logic [15:0] win_rd_rsp_valid;
  logic [15:0] win_rd_rsp_ready;
  win_rd_rsp_t [15:0] win_rd_rsp;
  logic [15:0] win_wr_req_valid;
  logic [15:0] win_wr_req_ready;
  win_wr_req_t [15:0] win_wr_req;
  logic [15:0] win_wr_ack_valid;
  logic [15:0] win_wr_ack_ready;
  win_wr_ack_t [15:0] win_wr_ack;
  logic [15:0] same_word_defer_o;
  logic drained_o;
  logic mma_cmd_valid, mma_cmd_ready, checking_c, mma_any_live;
  logic [3:0] engine_done_mask;
  logic [15:0] d_req_valid, d_ack_ready, ack_allow;
  tc_d_wr_req_t [15:0] d_req;
  // After direct initialization, let the engine drive writes. Gate both
  // sides of the ACK handshake so the fabric retains every blocked tag.
  openbpu4_tmem_fabric #(.ENABLE_TEST_STALLS(1'b1)) fabric (
    .vec_done(1'b0), .vec_active('0),
    .tc_d_wr_req_valid(checking_c ? d_req_valid : tc_d_wr_req_valid),
    .tc_d_wr_req(checking_c ? d_req : tc_d_wr_req),
    .tc_d_wr_ack_ready(checking_c ? d_ack_ready & ack_allow : tc_d_wr_ack_ready),
    .cta_clear(1'b0), .mma_valid_set_en(1'b0), .mma_valid_d_rg('0),
    .mma_valid_d_col('0), .mma_valid_n_code('0), .win_st16_valid_set_en(1'b0),
    .win_st16_rg('0), .win_st16_base('0), .valid_map_o(), .*
  );
  mma_cmd_t mma_cmd;
  logic [15:0] c_req_valid, c_allow;
  tc_c_rd_req_t [15:0] c_req;
  tc_smem_rd_req_t smem_req;
  tc_smem_rd_rsp_t smem_rsp;
  logic smem_req_v, smem_rsp_v;
  logic k32_beat_valid, k32_beat_ready, block_short;
  logic wide_beat_valid, wide_beat_ready, d_slice_valid, d_slice_ready, dot_empty;
  d_slice_req_t d_slice;
  logic [274+288*DOT_P-1:0] wide_beat;
  openbpu4_tc_dot_array #(.DOT_P(DOT_P)) dots (
    .clk, .rst_n, .cta_clear(1'b0), .k32_beat_valid, .k32_beat_ready, .block_short,
    .wide_beat_valid, .wide_beat_ready, .wide_beat,
    .fp4_beat_valid(1'b0), .fp4_beat_ready(), .fp4_beat('0),
    .idx_fp4_beat_valid(1'b0), .idx_fp4_beat('0), .idx_fp4_beat_ready(),
    .idx_fp4_rsp_valid(), .idx_fp4_rsp(),
    .d_slice_valid, .d_slice_ready, .d_slice, .native_empty_o(dot_empty), .empty_o()
  );
  openbpu4_tc_mma_engine #(.DOT_P(DOT_P)) engine (
    .vec_cmd('0), .vec_hazard(),
    .clk, .rst_n, .cta_clear(1'b0), .mma_cmd_valid, .mma_cmd_ready, .mma_cmd,
    .mma_admit_fire(), .mma_admit_wid(), .mma_admit_rec(), .engine_done_mask, .mma_any_live,
    .win_qry_rg('0), .win_qry_col('0), .win_qry_is_ld16(1'b0),
    .mma_live_rd_overlap(), .mma_live_wr_overlap(),
    .win_dep_rg_i('0), .win_dep_col_lo_i('0), .win_dep_col_hi_i('0),
    .win_dep_is_st16_i(1'b0), .win_dep_ok_o(),
    .tc_smem_rd_req_valid(smem_req_v), .tc_smem_rd_req_ready(1'b1), .tc_smem_rd_req(smem_req),
    .tc_smem_rd_rsp_valid(smem_rsp_v), .tc_smem_rd_rsp_ready(), .tc_smem_rd_rsp(smem_rsp),
    .tc_c_rd_req_valid(c_req_valid), .tc_c_rd_req_ready(tc_c_rd_req_ready & c_allow),
    .tc_c_rd_req(c_req), .tc_c_rd_rsp_valid(checking_c ? tc_c_rd_rsp_valid : '0),
    .tc_c_rd_rsp_ready(), .tc_c_rd_rsp,
    .tc_scale_rd_req_valid(), .tc_scale_rd_req_ready('0), .tc_scale_rd_req(),
    .tc_scale_rd_rsp_valid('0), .tc_scale_rd_rsp_ready(), .tc_scale_rd_rsp('0),
    .tc_a_rd_req_valid(), .tc_a_rd_req_ready('0), .tc_a_rd_req(),
    .tc_a_rd_rsp_valid('0), .tc_a_rd_rsp_ready(), .tc_a_rd_rsp('0),
    .tc_d_wr_req_valid(d_req_valid), .tc_d_wr_req_ready, .tc_d_wr_req(d_req),
    .tc_d_wr_ack_valid(tc_d_wr_ack_valid & ack_allow), .tc_d_wr_ack_ready(d_ack_ready),
    .tc_d_wr_ack, .k32_beat_valid, .k32_beat_ready, .block_short,
    .wide_beat_valid, .wide_beat_ready, .wide_beat,
    .fp4_beat_valid(), .fp4_beat_ready(1'b1), .fp4_beat(),
    .d_slice_valid, .d_slice_ready, .d_slice, .dot_empty_i(dot_empty),
    .wide_beat_o(), .fp4_beat_o(), .d_ack_count_o()
  );
  always_ff @(posedge clk) begin
    smem_rsp_v <= smem_req_v && rst_n;
    smem_rsp <= {{64{16'h3f80}}, smem_req.tag};
  end
  logic direct_read;
  assign tc_c_rd_req_valid = checking_c ? c_req_valid & c_allow : {15'd0, direct_read};
  always_comb begin
    tc_c_rd_req = c_req;
    if (!checking_c) tc_c_rd_req[0] = {8'd9, 6'd5};
  end

  // Every M8N8 writes each bank once. The low group carries slice 0.
  // Count grants and ACKs independently to catch reordering or duplication.
  logic [15:0][2:0] grants, acks;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      grants <= '0;
      acks <= '0;
    end else if (checking_c) begin
      for (int b = 0; b < 16; b++) begin
        if (d_req_valid[b] && tc_d_wr_req_ready[b]) begin
          if (grants[b] >= 4 || d_req[b].tag != {grants[b][1:0], 2'b00, b[3:0]} ||
              d_req[b].addr != 8'(grants[b]) || d_req[b].cell_en != '1)
            $fatal(1, "D write order bank=%0d", b);
          for (int j = 0; j < 4; j++) begin
            logic [31:0] expected;
            expected = grants[b] == 0 ? 32'h4188_0000 + ((4*b+j) << 13) : 32'h4180_0000;
            if (d_req[b].data[32*j+:32] !== expected) $fatal(1, "D data bank=%0d", b);
          end
          grants[b] <= grants[b] + 3'd1;
        end
        if (tc_d_wr_ack_valid[b]) begin
          if (acks[b] >= grants[b] || tc_d_wr_ack[b] != {acks[b][1:0], 2'b00, b[3:0]})
            $fatal(1, "D ACK order bank=%0d", b);
          if (ack_allow[b] && d_ack_ready[b]) acks[b] <= acks[b] + 3'd1;
        end
      end
      if (!ack_allow[0] && (engine_done_mask != '0 || engine.rec_terminal_q != '0 ||
                            engine.head_q != 0)) $fatal(1, "early completion or retirement");
    end
  end

  initial begin
    done = 1'b0;
    checking_c = 1'b0;
    ack_allow = '0;
    direct_read = 1'b0;
    c_allow = '0;
    mma_cmd_valid = 1'b0;
    mma_cmd = '0;
    tc_c_rd_rsp_ready = '1;
    tc_c_rd_rsp_ready[0] = 1'b0;
    tc_scale_rd_req_valid = '0;
    tc_scale_rd_req = '0;
    tc_scale_rd_rsp_ready = '1;
    tc_a_rd_req_valid = '0;
    tc_a_rd_req = '0;
    tc_a_rd_rsp_ready = '1;
    win_rd_req = '0;
    win_rd_req_valid = '0;
    win_rd_rsp_ready = '1;
    tc_d_wr_req = '0;
    tc_d_wr_req_valid = '0;
    tc_d_wr_ack_ready = '1;
    tc_d_wr_ack_ready[0] = 1'b0;
    win_wr_req = '0;
    win_wr_req_valid = '0;
    win_wr_ack_ready = '1;
    @(posedge rst_n);
    @(negedge clk);
    direct_read = 1'b1;
    win_rd_req_valid[0] = 1'b1;
    win_rd_req[0] = {8'd10, 6'd17};
    tc_d_wr_req_valid[0] = 1'b1;
    tc_d_wr_req[0] = {8'd9, 4'hf, 128'h1234, 8'haa};
    @(posedge clk);
    if (!same_word_defer_o[0] || tc_c_rd_req_ready[0] || !win_rd_req_ready[0] ||
        !tc_d_wr_req_ready[0]) $fatal(1, "deferred read consumed bank");
    @(negedge clk);
    tc_d_wr_req_valid = '0;
    win_rd_req_valid = '0;
    win_wr_req_valid[0] = 1'b1;
    win_wr_req[0] = {8'd10, 4'hf, 128'd0, 6'h3b};
    @(posedge clk);
    if (!tc_c_rd_req_ready[0] || !win_wr_req_ready[0]) $fatal(1, "1R1W grant");
    @(negedge clk);
    direct_read = 1'b0;
    win_wr_req_valid = '0;
    tc_d_wr_req_valid[1] = 1'b1;
    tc_d_wr_req[1] = {8'd9, 4'hf, 128'd0, 8'hff};
    if (!win_rd_rsp_valid[0] || win_rd_rsp[0].tag != 6'd17) $fatal(1, "read latency");
    @(negedge clk);
    tc_d_wr_req_valid = '0;
    for (int t = 3; t <= 6; t++) begin
      if (!tc_c_rd_rsp_valid[0] || tc_c_rd_rsp[0] !== {128'h1234, 6'd5} ||
          !tc_d_wr_ack_valid[0] || tc_d_wr_ack[0] != 8'haa || win_wr_ack_valid[0] ||
          tc_d_wr_ack_valid[1] != (t == 5)) $fatal(1, "bank return order t=%0d", t);
      if (t == 6) begin
        tc_d_wr_ack_ready[0] = 1'b1;
        tc_c_rd_rsp_ready[0] = 1'b1;
      end
      @(negedge clk);
    end
    if (!win_wr_ack_valid[0] || win_wr_ack[0] != 6'h3b) $fatal(1, "missing queued ACK");
    @(negedge clk);
    if (!drained_o) $fatal(1, "elastic fabric did not drain");

    // Store two known C slices. Delay only row 3 of the first slice.
    tc_d_wr_req_valid = '1;
    for (int b = 0; b < 16; b++) begin
      tc_d_wr_req[b] = '0;
      tc_d_wr_req[b].cell_en = '1;
      for (int j = 0; j < 4; j++) tc_d_wr_req[b].data[32*j+:32] = 32'h3f80_0000 + ((4*b+j) << 17);
    end
    @(negedge clk);
    tc_d_wr_req_valid = '0;
    while (!drained_o) @(negedge clk);
    checking_c = 1'b1;
    ack_allow = 16'hfffe;
    c_allow = 16'hfff7;
    mma_cmd.accum = 1'b1;
    mma_cmd_valid = 1'b1;
    @(negedge clk);
    mma_cmd_valid = 1'b0;
    if (c_req_valid != '1) $fatal(1, "C reservations");
    repeat (6) begin
      @(negedge clk);
      if (wide_beat_valid || c_req_valid != 16'h0008 || c_req[3].tag != 6'd3)
        $fatal(1, "partial C retry");
    end
    c_allow = '1;
    repeat (3) begin
      if (wide_beat_valid) $fatal(1, "C response bypass");
      @(negedge clk);
    end
    for (int t = 0; t < 64 / DOT_P; t++) begin
      if (!wide_beat_valid || c_req_valid != '0) $fatal(1, "C issue");
      for (int p = 0; p < DOT_P; p++) begin
        int row, j;
        row = (t*DOT_P)%8 + p + 8*((t*DOT_P)/32);
        j = ((t*DOT_P)/8)%4;
        if (wide_beat[32*p+:32] !== 32'h3f80_0000 + ((4*row+j) << 17)) $fatal(1, "C slot data");
      end
      @(negedge clk);
    end

    // Stall bank 0 of the oldest command through three independent MMAs.
    // Their other 15 ACKs can arrive, but none can bypass the held ACK.
    mma_cmd.accum = 1'b0;
    mma_cmd_valid = 1'b1;
    for (int r = 1; r < 4; r++) begin
      mma_cmd.d_col = 9'(8*r);
      @(posedge clk);
      if (!mma_cmd_ready) $fatal(1, "missing younger admission");
      @(negedge clk);
    end
    mma_cmd_valid = 1'b0;
    while (acks[15:1] != {15{3'd4}}) begin
      if (mma_cmd_ready || !tc_d_wr_ack_valid[0] || drained_o)
        $fatal(1, "lost stalled ACK or full queue");
      @(negedge clk);
    end
    if (grants != {16{3'd4}} || acks[0] != 0) $fatal(1, "missing stalled writes");
    ack_allow = '1;
    for (int r = 0; r < 4; r++) begin
      @(posedge clk);
      if (!tc_d_wr_ack_valid[0] || !d_ack_ready[0] || engine_done_mask != (4'd1 << r) ||
          mma_cmd_ready != (r >= 2) || !mma_any_live)
        $fatal(1, "last ACK and retirement rec=%0d", r);
      @(negedge clk);
      if (engine.rec_terminal_q != (4'd1 << r) || engine.rec_valid_q != (4'hf << r))
        $fatal(1, "record lifetime rec=%0d", r);
    end
    @(negedge clk);
    if (mma_any_live || !drained_o || engine_done_mask != 0 || acks != {16{3'd4}})
      $fatal(1, "stalled MMA drain");
    done = 1'b1;
  end
endmodule
