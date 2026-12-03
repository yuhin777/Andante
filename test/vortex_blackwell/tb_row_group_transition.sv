// Acceptance Test 1 (doc/vortex_blackwell/proposal.md Section 3 #1):
// Exercises the row-group transition with BF16 TMEM A, accumulate mode,
// resident 1-cycle SMEM B, ready barrier consumer, and zero external traffic.
// Traces C grants/returns, both TMEM A-half grants/returns, A prefetch in the
// bank group unused by C, verifies zero-bubble issue across slices 15 -> 16
// (and all row-group transitions), verifies bit-exact FP32 outputs, and prints
// full latency/grant/stall telemetry.

`default_nettype none

module tb_row_group_transition;
  import vbw_pkg::*;

  localparam int LOCAL_MEM_BYTES = 65536;
  localparam int BAR_ADDR_W      = 8;
  localparam int L_ACK           = 3;
  localparam int SMEM_LINES      = LOCAL_MEM_BYTES / 128;

  logic clk;
  logic rst_n;

  initial clk = 1'b0;
  always #5 clk = ~clk;

  // Global watchdog prevents silent hangs if any handshake stalls
  initial begin
    #2_000_000;
    $fatal(1, "tb_row_group_transition global watchdog timeout");
  end

  // MMA launch & barrier ports
  logic                  cmd_req_valid;
  logic                  cmd_req_ready;
  logic                  cmd_tmask0;
  logic [31:0]           cmd_a;
  logic [31:0]           cmd_b;
  logic [31:0]           cmd_d;
  logic [31:0]           cmd_flags;
  logic [31:0]           cmd_scale_a;
  logic [31:0]           cmd_scale_b;
  logic [31:0]           cmd_rs2_reserved;
  logic [BAR_ADDR_W-1:0] cmd_bar_addr;
  logic [31:0]           cmd_rsp_status;

  logic                  bar_ev_valid;
  logic                  bar_ev_ready;
  logic [BAR_ADDR_W-1:0] bar_ev_addr;

  // SMEM 128 B/cycle port
  logic                  smem_rd_req_valid;
  logic                  smem_rd_req_ready;
  logic [8:0]            smem_rd_req_line;
  vbw_smem_tag_t         smem_rd_req_tag;
  logic                  smem_rd_rsp_valid;
  logic                  smem_rd_rsp_ready;
  logic [1023:0]         smem_rd_rsp_data;
  vbw_smem_tag_t         smem_rd_rsp_tag;

  // Explicit TMEM window port (NUM_WIN_PORTS = 1)
  logic [0:0]                               win_req_valid;
  logic [0:0]                               win_req_ready;
  logic [0:0]                               win_req_is_store;
  logic [0:0][31:0]                         win_req_tmask;
  logic [0:0][31:0]                         win_req_base;
  logic [0:0]                               win_req_base_uniform;
  logic [0:0]                               win_st_beat_valid;
  logic [0:0]                               win_st_beat_ready;
  logic [0:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0] win_st_beat_data;
  logic [0:0]                               win_st_done_valid;
  logic [0:0]                               win_st_done_ready;
  logic [0:0][31:0]                         win_st_done_status;
  logic [0:0]                               win_ld_beat_valid;
  logic [0:0]                               win_ld_beat_ready;
  logic [0:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0] win_ld_beat_data;

  // Status, perf, trace
  logic       cta_busy_o;
  vbw_perf_t  perf_o;
  logic       perf_clear_i;
  vbw_trace_t trace_o;

  vbw_subsystem_top #(
    .NUM_WIN_PORTS     (1),
    .L_ACK             (L_ACK),
    .LOCAL_MEM_BYTES   (LOCAL_MEM_BYTES),
    .BAR_ADDR_W        (BAR_ADDR_W),
    .ENABLE_TEST_STALLS(1'b0)
  ) dut (
    .clk                     (clk),
    .rst_n                   (rst_n),
    .cmd_req_valid           (cmd_req_valid),
    .cmd_req_ready           (cmd_req_ready),
    .cmd_tmask0              (cmd_tmask0),
    .cmd_a                   (cmd_a),
    .cmd_b                   (cmd_b),
    .cmd_d                   (cmd_d),
    .cmd_flags               (cmd_flags),
    .cmd_scale_a             (cmd_scale_a),
    .cmd_scale_b             (cmd_scale_b),
    .cmd_rs2_reserved        (cmd_rs2_reserved),
    .cmd_bar_addr            (cmd_bar_addr),
    .cmd_rsp_status          (cmd_rsp_status),
    .bar_ev_valid            (bar_ev_valid),
    .bar_ev_ready            (bar_ev_ready),
    .bar_ev_addr             (bar_ev_addr),
    .smem_rd_req_valid       (smem_rd_req_valid),
    .smem_rd_req_ready       (smem_rd_req_ready),
    .smem_rd_req_line        (smem_rd_req_line),
    .smem_rd_req_tag         (smem_rd_req_tag),
    .smem_rd_rsp_valid       (smem_rd_rsp_valid),
    .smem_rd_rsp_ready       (smem_rd_rsp_ready),
    .smem_rd_rsp_data        (smem_rd_rsp_data),
    .smem_rd_rsp_tag         (smem_rd_rsp_tag),
    .win_req_valid           (win_req_valid),
    .win_req_ready           (win_req_ready),
    .win_req_is_store        (win_req_is_store),
    .win_req_tmask           (win_req_tmask),
    .win_req_base            (win_req_base),
    .win_req_base_uniform    (win_req_base_uniform),
    .win_st_beat_valid       (win_st_beat_valid),
    .win_st_beat_ready       (win_st_beat_ready),
    .win_st_beat_data        (win_st_beat_data),
    .win_st_done_valid       (win_st_done_valid),
    .win_st_done_ready       (win_st_done_ready),
    .win_st_done_status      (win_st_done_status),
    .win_ld_beat_valid       (win_ld_beat_valid),
    .win_ld_beat_ready       (win_ld_beat_ready),
    .win_ld_beat_data        (win_ld_beat_data),
    .cta_busy_o              (cta_busy_o),
    .perf_o                  (perf_o),
    .perf_clear_i            (perf_clear_i),
    .trace_o                 (trace_o),
    .test_tmem_rd_stall_i    (16'h0000),
    .test_tmem_rd_rsp_stall_i(16'h0000),
    .test_tmem_wr_stall_i    (16'h0000),
    .test_tmem_wr_ack_stall_i(16'h0000)
  );

  // ---------------------------------------------------------------------------
  // 1-cycle synchronous SMEM model (128 B/edge)
  // ---------------------------------------------------------------------------
  logic [1023:0] smem_mem [0:SMEM_LINES-1];
  assign smem_rd_req_ready = 1'b1;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      smem_rd_rsp_valid <= 1'b0;
      smem_rd_rsp_data  <= '0;
      smem_rd_rsp_tag   <= '0;
    end else begin
      if (smem_rd_req_valid && smem_rd_req_ready) begin
        smem_rd_rsp_valid <= 1'b1;
        smem_rd_rsp_data  <= smem_mem[smem_rd_req_line];
        smem_rd_rsp_tag   <= smem_rd_req_tag;
      end else if (smem_rd_rsp_ready) begin
        smem_rd_rsp_valid <= 1'b0;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Golden vector storage
  // ---------------------------------------------------------------------------
  logic [31:0] vec_a [0:255];
  logic [31:0] vec_b [0:511];
  logic [31:0] vec_c [0:2047];
  logic [31:0] vec_d [0:2047];
  logic [31:0] win_buf_st [0:TMEM_ROWS-1][0:15];
  logic [31:0] win_buf_ld [0:TMEM_ROWS-1][0:15];

  // ---------------------------------------------------------------------------
  // Cycle counter and trace monitor
  // ---------------------------------------------------------------------------
  int  cyc;
  bit  monitor_active;
  int  accept_edge;
  int  bar_fire_edge;
  int  issue_count;
  int  issue_edge [0:63];
  int  c_grant_edge_first;
  int  c_rsp_edge_first;
  int  a_h0_grant_cnt;
  int  a_h1_grant_cnt;
  int  a_h0_rsp_cnt;
  int  a_h1_rsp_cnt;
  int  a_pref_opp_grp_cnt;
  int  wr_grant_edge_by_slice [0:63];
  int  wr_ack_edge_by_slice [0:63];
  int  measured_l_rd_rsp;
  int  measured_l_ack;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cyc <= 0;
    end else begin
      cyc <= cyc + 1;
    end
  end

  always @(posedge clk) begin
    if (rst_n && monitor_active) begin
      logic [15:0] c_rsp_mask;
      logic [15:0] a_rsp_mask;
      vbw_tc_rd_tag_t rtag;
      vbw_tc_wr_tag_t wtag;

      c_rsp_mask = 16'h0000;
      a_rsp_mask = 16'h0000;

      if (cmd_req_valid && cmd_req_ready && (accept_edge < 0)) begin
        accept_edge = cyc;
      end

      // Track C and TMEM A-half grants
      if (|trace_o.tc_c_rd_grant_mask) begin
        if (c_grant_edge_first < 0) c_grant_edge_first = cyc;
      end
      if (|trace_o.tc_a_rd_grant_mask) begin
        for (int b = 0; b < TMEM_BANKS; b++) begin
          if (trace_o.tc_a_rd_grant_mask[b]) begin
            rtag = vbw_tc_rd_tag_t'(dut.tc_rd_req_tag[b]);
            if (!rtag.half_idx) a_h0_grant_cnt++;
            else                a_h1_grant_cnt++;
          end
        end
      end

      // Verify simultaneous C and A prefetch occupy opposite bank groups
      if ((|trace_o.tc_c_rd_grant_mask) && (|trace_o.tc_a_rd_grant_mask)) begin
        if ((trace_o.tc_c_rd_grant_mask & trace_o.tc_a_rd_grant_mask) != 16'h0000) begin
          $fatal(1, "cyc %0d: C and A grants collided on same bank mask %h & %h",
                 cyc, trace_o.tc_c_rd_grant_mask, trace_o.tc_a_rd_grant_mask);
        end
        if (!((trace_o.tc_c_rd_grant_mask == 16'h00FF && trace_o.tc_a_rd_grant_mask == 16'hFF00) ||
              (trace_o.tc_c_rd_grant_mask == 16'hFF00 && trace_o.tc_a_rd_grant_mask == 16'h00FF))) begin
          $fatal(1, "cyc %0d: unexpected partial group overlap C=%h A=%h",
                 cyc, trace_o.tc_c_rd_grant_mask, trace_o.tc_a_rd_grant_mask);
        end
        a_pref_opp_grp_cnt++;
      end

      // Track TMEM read returns by client kind
      for (int b = 0; b < TMEM_BANKS; b++) begin
        if (dut.tc_rd_rsp_valid[b]) begin
          rtag = vbw_tc_rd_tag_t'(dut.tc_rd_rsp_tag[b]);
          if (rtag.kind == TC_RD_C) begin
            c_rsp_mask[b] = 1'b1;
            if (c_rsp_edge_first < 0) begin
              c_rsp_edge_first = cyc;
              measured_l_rd_rsp = cyc - c_grant_edge_first;
            end
          end else if (rtag.kind == TC_RD_A) begin
            a_rsp_mask[b] = 1'b1;
            if (!rtag.half_idx) a_h0_rsp_cnt++;
            else                a_h1_rsp_cnt++;
          end
        end
      end

      // Track D write grants and ACKs to verify exact L_ack
      for (int b = 0; b < TMEM_BANKS; b++) begin
        if (trace_o.d_wr_grant_mask[b]) begin
          wtag = vbw_tc_wr_tag_t'(dut.tc_wr_req_tag[b]);
          if (wr_grant_edge_by_slice[wtag.slice_idx] < 0) begin
            wr_grant_edge_by_slice[wtag.slice_idx] = cyc;
          end
        end
        if (trace_o.d_wr_ack_mask[b]) begin
          wtag = vbw_tc_wr_tag_t'(dut.tc_wr_ack_tag[b]);
          if (wr_ack_edge_by_slice[wtag.slice_idx] < 0) begin
            wr_ack_edge_by_slice[wtag.slice_idx] = cyc;
            measured_l_ack = cyc - wr_grant_edge_by_slice[wtag.slice_idx];
            if (measured_l_ack != L_ACK) begin
              $fatal(1, "cyc %0d: slice %0d L_ack=%0d != expected %0d",
                     cyc, wtag.slice_idx, measured_l_ack, L_ACK);
            end
          end
        end
      end

      // Track dot issue beats
      if (trace_o.dot_issue_valid) begin
        if (int'(trace_o.dot_issue_slice) != issue_count) begin
          $fatal(1, "cyc %0d: expected dot slice %0d, got %0d",
                 cyc, issue_count, trace_o.dot_issue_slice);
        end
        issue_edge[issue_count] = cyc;
        issue_count++;
      end

      // Trace around startup and row-group transition 15 -> 16
      if ((accept_edge >= 0) && ((cyc - accept_edge) <= 28)) begin
        $display("  [T1 +%02d] c_gr=%04h c_rsp=%04h a_gr=%04h a_rsp=%04h rdy(A=%b B=%b C=%b) issue=%b(s=%02d)",
                 cyc - accept_edge,
                 trace_o.tc_c_rd_grant_mask, c_rsp_mask,
                 trace_o.tc_a_rd_grant_mask, a_rsp_mask,
                 dut.u_operand_buffers.a_ready_eff,
                 dut.u_operand_buffers.b_ready_eff,
                 dut.u_operand_buffers.c_ready,
                 trace_o.dot_issue_valid, trace_o.dot_issue_slice);
      end

      if (trace_o.bar_ev_fire) begin
        if (bar_fire_edge >= 0) $fatal(1, "cyc %0d: duplicate barrier event", cyc);
        if (bar_ev_addr != 8'h51) $fatal(1, "cyc %0d: wrong bar_ev_addr %h", cyc, bar_ev_addr);
        bar_fire_edge = cyc;
      end

      if ((accept_edge >= 0) && ((cyc - accept_edge) > 500)) $fatal(1, "Test 1 timeout");
    end
  end

  // ---------------------------------------------------------------------------
  // Explicit TMEM window helper tasks
  // ---------------------------------------------------------------------------
  task automatic win_store_16(input logic [31:0] base_col);
    logic [31:0] status;
    @(negedge clk);
    win_req_valid[0]        = 1'b1;
    win_req_is_store[0]     = 1'b1;
    win_req_tmask[0]        = 32'hFFFF_FFFF;
    win_req_base[0]         = base_col;
    win_req_base_uniform[0] = 1'b1;
    do @(posedge clk); while (!win_req_ready[0]);
    @(negedge clk);
    win_req_valid[0]        = 1'b0;

    for (int beat = 0; beat < 16; beat++) begin
      win_st_beat_valid[0] = 1'b1;
      for (int r = 0; r < TMEM_ROWS; r++) begin
        win_st_beat_data[0][r] = win_buf_st[r][beat];
      end
      do @(posedge clk); while (!win_st_beat_ready[0]);
      @(negedge clk);
    end
    win_st_beat_valid[0] = 1'b0;
    win_st_done_ready[0] = 1'b1;
    do @(posedge clk); while (!win_st_done_valid[0]);
    status = win_st_done_status[0];
    if (status != 32'd0) begin
      $fatal(1, "win_store_16(base=%0d) failed with status=%08h", base_col, status);
    end
    @(negedge clk);
    win_st_done_ready[0] = 1'b0;
  endtask

  task automatic win_load_16(input logic [31:0] base_col);
    @(negedge clk);
    win_req_valid[0]        = 1'b1;
    win_req_is_store[0]     = 1'b0;
    win_req_tmask[0]        = 32'hFFFF_FFFF;
    win_req_base[0]         = base_col;
    win_req_base_uniform[0] = 1'b1;
    win_ld_beat_ready[0]    = 1'b1;
    do @(posedge clk); while (!win_req_ready[0]);
    @(negedge clk);
    win_req_valid[0]        = 1'b0;

    for (int beat = 0; beat < 16; beat++) begin
      do @(posedge clk); while (!win_ld_beat_valid[0]);
      for (int r = 0; r < TMEM_ROWS; r++) begin
        win_buf_ld[r][beat] = win_ld_beat_data[0][r];
      end
    end
    @(negedge clk);
    win_ld_beat_ready[0] = 1'b0;
  endtask

  // ---------------------------------------------------------------------------
  // Main test sequence
  // ---------------------------------------------------------------------------
  initial begin
    string vec_dir;
    int consec;
    int max_consec;
    int mid_bubbles;
    int mismatches;
    int elapsed;

    vec_dir = "vectors";
    void'($value$plusargs("VEC_DIR=%s", vec_dir));

    $readmemh({vec_dir, "/t1_a.hex"}, vec_a);
    $readmemh({vec_dir, "/t1_b.hex"}, vec_b);
    $readmemh({vec_dir, "/t1_c.hex"}, vec_c);
    $readmemh({vec_dir, "/t1_d.hex"}, vec_d);

    for (int i = 0; i < SMEM_LINES; i++) smem_mem[i] = '0;
    // Load B into SMEM lines 0..15 (byte offset 0)
    for (int j = 0; j < 16; j++) begin
      for (int cl = 0; cl < 4; cl++) begin
        for (int w = 0; w < 8; w++) begin
          smem_mem[j][256*cl + 32*w +: 32] = vec_b[(4*j + cl)*8 + w];
        end
      end
    end

    // Reset and initialize inputs
    rst_n                = 1'b0;
    cmd_req_valid        = 1'b0;
    cmd_tmask0           = 1'b0;
    cmd_a                = 32'd0;
    cmd_b                = 32'd0;
    cmd_d                = 32'd0;
    cmd_flags            = 32'd0;
    cmd_scale_a          = 32'd0;
    cmd_scale_b          = 32'd0;
    cmd_rs2_reserved     = 32'd0;
    cmd_bar_addr         = '0;
    bar_ev_ready         = 1'b1;
    win_req_valid        = '0;
    win_req_is_store     = '0;
    win_req_tmask        = '0;
    win_req_base         = '0;
    win_req_base_uniform = '0;
    win_st_beat_valid    = '0;
    win_st_beat_data     = '0;
    win_st_done_ready    = '0;
    win_ld_beat_ready    = '0;
    perf_clear_i         = 1'b0;
    monitor_active       = 1'b0;

    repeat (4) @(negedge clk);
    rst_n = 1'b1;
    repeat (2) @(negedge clk);

    // Preload TMEM A at cols 0..7 (sentinel in 8..15)
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int w = 0; w < 8; w++) win_buf_st[r][w] = vec_a[r*8 + w];
      for (int w = 8; w < 16; w++) win_buf_st[r][w] = 32'hCAFE_0000 | (32'(r) << 8) | 32'(w);
    end
    win_store_16(32'd0);

    // Preload old C at cols 64..127 (four 16-col windows)
    for (int blk = 0; blk < 4; blk++) begin
      for (int r = 0; r < TMEM_ROWS; r++) begin
        for (int c = 0; c < 16; c++) begin
          win_buf_st[r][c] = vec_c[r*64 + blk*16 + c];
        end
      end
      win_store_16(32'(64 + blk*16));
    end

    // Clear perf counters cleanly before launch
    @(negedge clk);
    perf_clear_i = 1'b1;
    @(posedge clk);
    @(negedge clk);
    perf_clear_i = 1'b0;

    // Reset trace state
    accept_edge        = -1;
    bar_fire_edge      = -1;
    issue_count        = 0;
    c_grant_edge_first = -1;
    c_rsp_edge_first   = -1;
    a_h0_grant_cnt     = 0;
    a_h1_grant_cnt     = 0;
    a_h0_rsp_cnt       = 0;
    a_h1_rsp_cnt       = 0;
    a_pref_opp_grp_cnt = 0;
    measured_l_rd_rsp  = -1;
    measured_l_ack     = -1;
    for (int s = 0; s < 64; s++) begin
      issue_edge[s]             = -1;
      wr_grant_edge_by_slice[s] = -1;
      wr_ack_edge_by_slice[s]   = -1;
    end

    // Launch BF16 TMEM A accumulate (flags = 5'b10010)
    $display("=== Test 1: Row-group transition (BF16 TMEM A, accumulate, resident B) ===");
    monitor_active   = 1'b1;
    cmd_req_valid    = 1'b1;
    cmd_tmask0       = 1'b1;
    cmd_a            = 32'd0;
    cmd_b            = 32'd0;
    cmd_d            = 32'd64;
    cmd_flags        = 32'b10010;
    cmd_scale_a      = 32'd0;
    cmd_scale_b      = 32'd0;
    cmd_rs2_reserved = 32'd0;
    cmd_bar_addr     = 8'h51;
    bar_ev_ready     = 1'b1;
    do @(posedge clk); while (!cmd_req_ready);
    if (cmd_rsp_status != 32'd0) begin
      $fatal(1, "Test 1: legal launch rejected with status=%08h", cmd_rsp_status);
    end
    accept_edge = cyc;
    @(negedge clk);
    cmd_req_valid = 1'b0;

    // Wait for barrier event delivery
    while (bar_fire_edge < 0) @(posedge clk);
    @(negedge clk);
    monitor_active = 1'b0;

    if (cta_busy_o) $fatal(1, "Test 1: cta_busy_o remained asserted after barrier retirement");

    // Verify full slice coverage and zero-bubble row-group transitions
    if (issue_count != 64) $fatal(1, "Test 1: expected 64 dot issues, got %0d", issue_count);
    if (issue_edge[16] != issue_edge[15] + 1) begin
      $fatal(1, "Test 1: bubble across row-group transition 15->16 (e15=%0d, e16=%0d)",
             issue_edge[15], issue_edge[16]);
    end
    if (issue_edge[32] != issue_edge[31] + 1) begin
      $fatal(1, "Test 1: bubble across row-group transition 31->32 (e31=%0d, e32=%0d)",
             issue_edge[31], issue_edge[32]);
    end
    if (issue_edge[48] != issue_edge[47] + 1) begin
      $fatal(1, "Test 1: bubble across row-group transition 47->48 (e47=%0d, e48=%0d)",
             issue_edge[47], issue_edge[48]);
    end

    consec      = 1;
    max_consec  = 1;
    mid_bubbles = 0;
    for (int s = 1; s < 64; s++) begin
      if (issue_edge[s] == issue_edge[s-1] + 1) begin
        consec++;
        if (consec > max_consec) max_consec = consec;
      end else begin
        mid_bubbles += (issue_edge[s] - issue_edge[s-1] - 1);
        consec = 1;
      end
    end
    if (mid_bubbles != 0 || max_consec != 64) begin
      $fatal(1, "Test 1: expected 64 consecutive issue beats (0 mid-command bubbles), got max_consec=%0d bubbles=%0d",
             max_consec, mid_bubbles);
    end

    // Verify exact grant counts and latencies
    if (measured_l_rd_rsp != 2) begin
      $fatal(1, "Test 1: expected TMEM grant->rsp latency 2 (L_rd=3 to dot), got %0d", measured_l_rd_rsp);
    end
    if (a_pref_opp_grp_cnt == 0) begin
      $fatal(1, "Test 1: expected A prefetch grants in bank group unused by C");
    end
    if (a_h0_grant_cnt != 32 || a_h1_grant_cnt != 32 || a_h0_rsp_cnt != 32 || a_h1_rsp_cnt != 32) begin
      $fatal(1, "Test 1: TMEM A-half counts mismatch gr=(%0d,%0d) rsp=(%0d,%0d)",
             a_h0_grant_cnt, a_h1_grant_cnt, a_h0_rsp_cnt, a_h1_rsp_cnt);
    end
    if (perf_o.smem_rd_grants_a != 32'd0) begin
      $fatal(1, "Test 1: TMEM A generated %0d SMEM A reads (must be 0)", perf_o.smem_rd_grants_a);
    end
    if (perf_o.smem_rd_grants_b != 32'd16) begin
      $fatal(1, "Test 1: expected 16 SMEM B grants, got %0d", perf_o.smem_rd_grants_b);
    end
    if (perf_o.tmem_rd_grants_c != 32'd512 || perf_o.tmem_rd_grants_a != 32'd64 ||
        perf_o.tmem_wr_grants_d != 32'd512 || perf_o.dot_issue_beats != 32'd64) begin
      $fatal(1, "Test 1: unexpected perf counts C=%0d A=%0d D=%0d beats=%0d",
             perf_o.tmem_rd_grants_c, perf_o.tmem_rd_grants_a,
             perf_o.tmem_wr_grants_d, perf_o.dot_issue_beats);
    end
    if (perf_o.no_issue_cycles != (perf_o.stall_missing_operand
                                   + perf_o.stall_cross_cmd_dep
                                   + perf_o.stall_no_d_credit)) begin
      $fatal(1, "Test 1: stall breakdown does not sum to no_issue_cycles");
    end

    // Verify bit-exact FP32 D output against reference.py
    mismatches = 0;
    for (int blk = 0; blk < 4; blk++) begin
      win_load_16(32'(64 + blk*16));
      for (int r = 0; r < TMEM_ROWS; r++) begin
        for (int c = 0; c < 16; c++) begin
          logic [31:0] got_val, exp_val;
          got_val = win_buf_ld[r][c];
          exp_val = vec_d[r*64 + blk*16 + c];
          if (got_val !== exp_val) begin
            if (mismatches < 8) begin
              $display("ERROR Test 1 D[%0d][%0d]: got=%08h exp=%08h",
                       r, blk*16 + c, got_val, exp_val);
            end
            mismatches++;
          end
        end
      end
    end
    if (mismatches != 0) $fatal(1, "Test 1: %0d FP32 output mismatches", mismatches);

    elapsed = bar_fire_edge - accept_edge;
    $display("  Report: L_rd=%0d (grant->rsp=%0d, usable=%0d) L_ack=%0d",
             measured_l_rd_rsp + 1, measured_l_rd_rsp, measured_l_rd_rsp + 1, measured_l_ack);
    $display("  Grants: TMEM_RD(C=%0d A=%0d SA=%0d SB=%0d WIN=%0d) TMEM_WR(D=%0d WIN=%0d) SMEM(A=%0d B=%0d)",
             perf_o.tmem_rd_grants_c, perf_o.tmem_rd_grants_a,
             perf_o.tmem_rd_grants_sa, perf_o.tmem_rd_grants_sb, perf_o.tmem_rd_grants_win,
             perf_o.tmem_wr_grants_d, perf_o.tmem_wr_grants_win,
             perf_o.smem_rd_grants_a, perf_o.smem_rd_grants_b);
    $display("  Issues: beats=%0d max_consec=%0d s15=%0d s16=%0d opp_grp_A_pref=%0d",
             perf_o.dot_issue_beats, max_consec,
             issue_edge[15] - accept_edge, issue_edge[16] - accept_edge, a_pref_opp_grp_cnt);
    $display("  Bubbles: mid_cmd=%0d total_no_issue=%0d (missing_op=%0d cross_dep=%0d no_d_credit=%0d)",
             mid_bubbles, perf_o.no_issue_cycles,
             perf_o.stall_missing_operand, perf_o.stall_cross_cmd_dep, perf_o.stall_no_d_credit);
    $display("  Elapsed: accept->barrier=%0d cycles (active_cycles=%0d)",
             elapsed, perf_o.active_cycles);
    $display("PASS tb_row_group_transition");
    $finish;
  end
endmodule

`default_nettype wire
