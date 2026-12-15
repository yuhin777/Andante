// Acceptance Test 5 (doc/vortex_blackwell/proposal.md Section 3 #5):
//   Sub-test A: Hold bar_ev_ready=0 on older legal L1 while disjoint L2 issues
//               all 64 slices and drains, and L3 stalls at issue. Verify stable
//               bar_ev_valid/bar_ev_addr, exact e+1 record reuse for L3, and
//               in-order single barrier delivery [L1, L2, L3].
//   Sub-test B: L1 (legal) -> M (malformed) -> L2 (legal): verify M returns
//               UINT32_MAX, stalls L2 while both records are occupied, never
//               overtakes L1, settles strictly between L1 and L2, and allows
//               L2 to execute immediately once L1 retires even while M's
//               barrier waits on bar_ev_ready=0.
//   Sub-test C: Verify cta_busy_o remains asserted across MMA execution,
//               stalled barrier events, explicit window stores (including
//               stalled st_done_ready), backpressured window loads, and
//               malformed window ops, dropping cleanly only after full drain.

`default_nettype none

module tb_delayed_completion;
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
    $fatal(1, "tb_delayed_completion global watchdog timeout");
  end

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

  logic                  smem_rd_req_valid;
  logic                  smem_rd_req_ready;
  logic [8:0]            smem_rd_req_line;
  vbw_smem_tag_t         smem_rd_req_tag;
  logic                  smem_rd_rsp_valid;
  logic                  smem_rd_rsp_ready;
  logic [1023:0]         smem_rd_rsp_data;
  vbw_smem_tag_t         smem_rd_rsp_tag;

  logic [0:0]                                 win_req_valid;
  logic [0:0]                                 win_req_ready;
  logic [0:0]                                 win_req_is_store;
  logic [0:0][31:0]                           win_req_tmask;
  logic [0:0][31:0]                           win_req_base;
  logic [0:0]                                 win_req_base_uniform;
  logic [0:0]                                 win_st_beat_valid;
  logic [0:0]                                 win_st_beat_ready;
  logic [0:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0] win_st_beat_data;
  logic [0:0]                                 win_st_done_valid;
  logic [0:0]                                 win_st_done_ready;
  logic [0:0][31:0]                           win_st_done_status;
  logic [0:0]                                 win_ld_beat_valid;
  logic [0:0]                                 win_ld_beat_ready;
  logic [0:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0] win_ld_beat_data;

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

  // 1-cycle synchronous SMEM model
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

  // Cycle counter + barrier stability and delivery monitor
  int                    cyc;
  logic                  bar_held_q;
  logic [BAR_ADDR_W-1:0] bar_held_addr_q;
  logic [BAR_ADDR_W-1:0] bar_log_addr [0:15];
  int                    bar_log_cyc  [0:15];
  int                    bar_log_cnt;

  always_ff @(posedge clk) begin
    if (!rst_n) cyc <= 0;
    else        cyc <= cyc + 1;
  end

  always @(posedge clk) begin
    if (!rst_n) begin
      bar_held_q      = 1'b0;
      bar_held_addr_q = '0;
      bar_log_cnt     = 0;
    end else begin
      if (bar_held_q) begin
        if (!bar_ev_valid) begin
          $fatal(1, "cyc %0d: bar_ev_valid dropped while bar_ev_ready was 0", cyc);
        end
        if (bar_ev_addr !== bar_held_addr_q) begin
          $fatal(1, "cyc %0d: bar_ev_addr changed from %02h to %02h while stalled",
                 cyc, bar_held_addr_q, bar_ev_addr);
        end
      end
      bar_held_q      = bar_ev_valid && !bar_ev_ready;
      bar_held_addr_q = bar_ev_addr;

      if (trace_o.bar_ev_fire) begin
        if (bar_log_cnt < 16) begin
          bar_log_addr[bar_log_cnt] = bar_ev_addr;
          bar_log_cyc[bar_log_cnt]  = cyc;
        end
        bar_log_cnt++;
      end
    end
  end

  // Golden BF16 vectors
  logic [31:0] bf16_a     [0:255];
  logic [31:0] bf16_b     [0:511];
  logic [31:0] bf16_d_ovw [0:2047];
  logic [31:0] win_ld_buf [0:TMEM_ROWS-1][0:15];

  task automatic load_smem_a(input int byte_off, input logic [31:0] src_a [0:255]);
    int line0;
    line0 = byte_off / 128;
    for (int l = 0; l < 8; l++)
      for (int rl = 0; rl < 4; rl++)
        for (int w = 0; w < 8; w++)
          smem_mem[line0 + l][256*rl + 32*w +: 32] = src_a[(4*l + rl)*8 + w];
  endtask

  task automatic load_smem_b(input int byte_off, input logic [31:0] src_b [0:511]);
    int line0;
    line0 = byte_off / 128;
    for (int j = 0; j < 16; j++)
      for (int cl = 0; cl < 4; cl++)
        for (int w = 0; w < 8; w++)
          smem_mem[line0 + j][256*cl + 32*w +: 32] = src_b[(4*j + cl)*8 + w];
  endtask

  task automatic clear_perf();
    @(negedge clk);
    perf_clear_i = 1'b1;
    @(posedge clk);
    @(negedge clk);
    perf_clear_i = 1'b0;
  endtask

  task automatic win_load_16(input int base_col);
    @(negedge clk);
    win_req_valid[0]        = 1'b1;
    win_req_is_store[0]     = 1'b0;
    win_req_tmask[0]        = 32'hFFFF_FFFF;
    win_req_base[0]         = 32'(base_col);
    win_req_base_uniform[0] = 1'b1;
    win_ld_beat_ready[0]    = 1'b1;
    do @(posedge clk); while (!win_req_ready[0]);
    @(negedge clk);
    win_req_valid[0]        = 1'b0;
    for (int beat = 0; beat < 16; beat++) begin
      do @(posedge clk); while (!win_ld_beat_valid[0]);
      for (int r = 0; r < TMEM_ROWS; r++) win_ld_buf[r][beat] = win_ld_beat_data[0][r];
    end
    @(negedge clk);
    win_ld_beat_ready[0] = 1'b0;
  endtask

  task automatic verify_tile_d(input string label, input int d_col);
    int mismatches;
    mismatches = 0;
    for (int blk = 0; blk < 4; blk++) begin
      win_load_16(d_col + blk*16);
      for (int r = 0; r < TMEM_ROWS; r++) begin
        for (int c = 0; c < 16; c++) begin
          if (win_ld_buf[r][c] !== bf16_d_ovw[r*64 + blk*16 + c]) begin
            if (mismatches < 8) begin
              $display("ERROR [%s] D[%0d][%0d]: got=%08h exp=%08h",
                       label, r, blk*16 + c, win_ld_buf[r][c], bf16_d_ovw[r*64 + blk*16 + c]);
            end
            mismatches++;
          end
        end
      end
    end
    if (mismatches != 0) $fatal(1, "[%s] %0d FP32 mismatches", label, mismatches);
  endtask

  task automatic launch_mma(
    input logic [31:0] a_arg,
    input logic [31:0] b_arg,
    input logic [31:0] d_arg,
    input logic [31:0] flags_arg,
    input logic [7:0]  bar_arg,
    input logic [31:0] exp_status
  );
    @(negedge clk);
    cmd_req_valid    = 1'b1;
    cmd_tmask0       = 1'b1;
    cmd_a            = a_arg;
    cmd_b            = b_arg;
    cmd_d            = d_arg;
    cmd_flags        = flags_arg;
    cmd_scale_a      = 32'd0;
    cmd_scale_b      = 32'd0;
    cmd_rs2_reserved = 32'd0;
    cmd_bar_addr     = bar_arg;
    do @(posedge clk); while (!cmd_req_ready);
    if (cmd_rsp_status !== exp_status) begin
      $fatal(1, "launch_mma(bar=%02h): status=%08h exp=%08h", bar_arg, cmd_rsp_status, exp_status);
    end
    @(negedge clk);
    cmd_req_valid = 1'b0;
  endtask

  initial begin
    string vec_dir;
    int    retire_edge;
    int    timeout;

    vec_dir = "vectors";
    void'($value$plusargs("VEC_DIR=%s", vec_dir));

    $readmemh({vec_dir, "/t2_bf16_a.hex"},     bf16_a);
    $readmemh({vec_dir, "/t2_bf16_b.hex"},     bf16_b);
    $readmemh({vec_dir, "/t2_bf16_d_ovw.hex"}, bf16_d_ovw);

    for (int i = 0; i < SMEM_LINES; i++) smem_mem[i] = '0;
    load_smem_a(0, bf16_a);
    load_smem_b(1024, bf16_b);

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
    bar_ev_ready         = 1'b0;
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

    repeat (4) @(negedge clk);
    rst_n = 1'b1;
    repeat (2) @(negedge clk);

    // =========================================================================
    // Sub-test A: Stalled L1 barrier + disjoint L2 full drain + L3 stalls + e+1 reuse
    // =========================================================================
    $display("=== Test 5A: Stalled L1 barrier, disjoint L2 drain, L3 stall & exact e+1 reuse ===");
    clear_perf();
    bar_log_cnt  = 0;
    bar_ev_ready = 1'b0;

    launch_mma(32'd0, 32'd1024, 32'd0,  32'b00000, 8'hA1, 32'd0); // L1
    launch_mma(32'd0, 32'd1024, 32'd64, 32'b00000, 8'hB2, 32'd0); // L2

    // Drive L3 continuously while both records are occupied
    @(negedge clk);
    cmd_req_valid    = 1'b1;
    cmd_tmask0       = 1'b1;
    cmd_a            = 32'd0;
    cmd_b            = 32'd1024;
    cmd_d            = 32'd128;
    cmd_flags        = 32'b00000;
    cmd_scale_a      = 32'd0;
    cmd_scale_b      = 32'd0;
    cmd_rs2_reserved = 32'd0;
    cmd_bar_addr     = 8'hC3;

    // Wait for BOTH L1 and L2 to issue all 128 slices and grant all 1024 D words
    // while L1's barrier is held stalled!
    timeout = 0;
    while (perf_o.dot_issue_beats < 32'd128 || perf_o.tmem_wr_grants_d < 32'd1024) begin
      @(posedge clk);
      if (cmd_req_ready) $fatal(1, "Test 5A: L3 accepted while both records were occupied!");
      if (!cta_busy_o)   $fatal(1, "Test 5A: cta_busy_o dropped while L1/L2 active!");
      timeout++;
      if (timeout > 2000) $fatal(1, "Test 5A: timeout waiting for L2 drain under stalled L1 barrier");
    end

    // Hold bar_ev_ready=0 for 25 extra cycles and confirm rock-solid stability
    for (int k = 0; k < 25; k++) begin
      @(posedge clk);
      if (!bar_ev_valid || bar_ev_addr !== 8'hA1) begin
        $fatal(1, "Test 5A: L1 barrier unstable (%b, %02h)", bar_ev_valid, bar_ev_addr);
      end
      if (cmd_req_ready) $fatal(1, "Test 5A: cmd_req_ready high before L1 retired");
      if (!cta_busy_o)   $fatal(1, "Test 5A: cta_busy_o low while barrier pending");
    end

    // Pulse bar_ev_ready=1 for ONE edge e: L1 retires on e, L3 MUST NOT accept on e!
    @(negedge clk);
    bar_ev_ready = 1'b1;
    @(posedge clk);
    if (!trace_o.bar_ev_fire || bar_ev_addr !== 8'hA1) begin
      $fatal(1, "Test 5A: L1 did not transfer on edge e");
    end
    if (cmd_req_ready) begin
      $fatal(1, "Test 5A: L3 accepted on SAME edge e as L1 retirement (must be e+1!)");
    end
    retire_edge = cyc;

    // Deassert bar_ev_ready before e+1 to inspect L2 barrier; keep L3 valid for exact e+1 accept
    @(negedge clk);
    bar_ev_ready = 1'b0;
    @(posedge clk);
    if (!cmd_req_ready || cmd_rsp_status !== 32'd0) begin
      $fatal(1, "Test 5A: L3 was NOT accepted on exact edge e+1 (ready=%b status=%08h)",
             cmd_req_ready, cmd_rsp_status);
    end
    if (cyc != retire_edge + 1) begin
      $fatal(1, "Test 5A: L3 accept edge %0d != retire_edge+1 (%0d)", cyc, retire_edge + 1);
    end
    if (!bar_ev_valid || bar_ev_addr !== 8'hB2) begin
      $fatal(1, "Test 5A: L2 barrier did not appear next on e+1 (%b, %02h)",
             bar_ev_valid, bar_ev_addr);
    end

    // Deassert cmd_req_valid, keep L2 barrier stalled for 8 cycles, then release all
    @(negedge clk);
    cmd_req_valid = 1'b0;
    for (int k = 0; k < 8; k++) begin
      @(posedge clk);
      if (!bar_ev_valid || bar_ev_addr !== 8'hB2) begin
        $fatal(1, "Test 5A: L2 barrier unstable (%b, %02h)", bar_ev_valid, bar_ev_addr);
      end
    end

    @(negedge clk);
    bar_ev_ready = 1'b1;
    timeout = 0;
    while (bar_log_cnt < 3) begin
      @(posedge clk);
      timeout++;
      if (timeout > 2000) $fatal(1, "Test 5A: timeout waiting for L2/L3 barriers");
    end
    @(negedge clk);
    if (cta_busy_o) $fatal(1, "Test 5A: cta_busy_o high after all 3 commands retired");
    if (bar_log_cnt != 3 ||
        bar_log_addr[0] !== 8'hA1 ||
        bar_log_addr[1] !== 8'hB2 ||
        bar_log_addr[2] !== 8'hC3) begin
      $fatal(1, "Test 5A: barrier sequence mismatch cnt=%0d [%02h, %02h, %02h]",
             bar_log_cnt, bar_log_addr[0], bar_log_addr[1], bar_log_addr[2]);
    end
    verify_tile_d("Test 5A L1", 0);
    verify_tile_d("Test 5A L2", 64);
    verify_tile_d("Test 5A L3", 128);
    $display("  PASS Test 5A: L1(A1@%0d)->L2(B2@%0d)->L3(C3@%0d), exact e+1 reuse verified, bit-exact D",
             bar_log_cyc[0], bar_log_cyc[1], bar_log_cyc[2]);

    // =========================================================================
    // Sub-test B: L1 (legal) -> M (malformed) -> L2 (legal)
    // =========================================================================
    $display("=== Test 5B: L1 (legal) -> M (malformed) -> L2 (legal) ===");
    clear_perf();
    bar_log_cnt  = 0;
    bar_ev_ready = 1'b0;

    launch_mma(32'd0, 32'd1024, 32'd0, 32'b00000, 8'h11, 32'd0);        // L1 legal
    launch_mma(32'd0, 32'd1024, 32'd2, 32'b00000, 8'h22, INVALID_U32);  // M malformed (misaligned D=2)

    // Present L2 immediately while L1 and M occupy both records
    @(negedge clk);
    cmd_req_valid = 1'b1;
    cmd_tmask0    = 1'b1;
    cmd_a         = 32'd0;
    cmd_b         = 32'd1024;
    cmd_d         = 32'd64;
    cmd_flags     = 32'b00000;
    cmd_bar_addr  = 8'h33;

    // Wait for L1 to drain while asserting M NEVER overtakes L1 and L2 stalls
    timeout = 0;
    while (!bar_ev_valid) begin
      @(posedge clk);
      if (cmd_req_ready) $fatal(1, "Test 5B: L2 accepted while L1+M occupied both records");
      timeout++;
      if (timeout > 1000) $fatal(1, "Test 5B: timeout waiting for L1 drain");
    end
    if (bar_ev_addr !== 8'h11) begin
      $fatal(1, "Test 5B: malformed M overtook older legal L1! got bar=%02h", bar_ev_addr);
    end
    if (perf_o.dot_issue_beats != 32'd64 || perf_o.tmem_wr_grants_d != 32'd512) begin
      $fatal(1, "Test 5B: unexpected activity beats=%0d wr=%0d",
             perf_o.dot_issue_beats, perf_o.tmem_wr_grants_d);
    end

    // Pulse bar_ev_ready=1 for ONE edge e to retire L1, then hold 0 so M stalls
    @(negedge clk);
    bar_ev_ready = 1'b1;
    @(posedge clk);
    if (!trace_o.bar_ev_fire || bar_ev_addr !== 8'h11 || cmd_req_ready) begin
      $fatal(1, "Test 5B: bad retire edge e (fire=%b addr=%02h ready=%b)",
             trace_o.bar_ev_fire, bar_ev_addr, cmd_req_ready);
    end
    retire_edge = cyc;

    @(negedge clk);
    bar_ev_ready = 1'b0;
    @(posedge clk);
    if (!cmd_req_ready || cmd_rsp_status !== 32'd0 || cyc != retire_edge + 1) begin
      $fatal(1, "Test 5B: L2 did not accept on exact e+1");
    end
    if (!bar_ev_valid || bar_ev_addr !== 8'h22) begin
      $fatal(1, "Test 5B: M barrier (22) did not appear on e+1 (%b, %02h)",
             bar_ev_valid, bar_ev_addr);
    end

    @(negedge clk);
    cmd_req_valid = 1'b0;

    // Keep M's barrier stalled (bar_ev_ready=0) and verify L2 executes ALL 64 slices & drains!
    timeout = 0;
    while (perf_o.dot_issue_beats < 32'd128 || perf_o.tmem_wr_grants_d < 32'd1024) begin
      @(posedge clk);
      if (!bar_ev_valid || bar_ev_addr !== 8'h22) begin
        $fatal(1, "Test 5B: M barrier (22) destabilized during L2 execution (%b, %02h)",
               bar_ev_valid, bar_ev_addr);
      end
      timeout++;
      if (timeout > 2000) $fatal(1, "Test 5B: L2 stalled behind M's held barrier!");
    end

    // Release bar_ev_ready=1 and verify M (22) settles strictly before L2 (33)
    @(negedge clk);
    bar_ev_ready = 1'b1;
    timeout = 0;
    while (bar_log_cnt < 3) begin
      @(posedge clk);
      timeout++;
      if (timeout > 200) $fatal(1, "Test 5B: timeout waiting for M & L2 barriers");
    end
    @(negedge clk);
    if (cta_busy_o) $fatal(1, "Test 5B: cta_busy_o high after drain");
    if (bar_log_cnt != 3 ||
        bar_log_addr[0] !== 8'h11 ||
        bar_log_addr[1] !== 8'h22 ||
        bar_log_addr[2] !== 8'h33) begin
      $fatal(1, "Test 5B: barrier order mismatch [%02h, %02h, %02h]",
             bar_log_addr[0], bar_log_addr[1], bar_log_addr[2]);
    end
    verify_tile_d("Test 5B L2", 64);
    $display("  PASS Test 5B: L1(11@%0d)->M(22@%0d)->L2(33@%0d), L2 executed while M stalled, strict order",
             bar_log_cyc[0], bar_log_cyc[1], bar_log_cyc[2]);

    // =========================================================================
    // Sub-test C: cta_busy_o through explicit window stores, loads & malformed ops
    // =========================================================================
    $display("=== Test 5C: cta_busy_o across explicit window stores/loads & malformed windows ===");
    if (cta_busy_o) $fatal(1, "Test 5C: expected cta_busy_o == 0 at idle");

    // C1: Legal window store with stalled st_done_ready
    @(negedge clk);
    win_req_valid[0]        = 1'b1;
    win_req_is_store[0]     = 1'b1;
    win_req_tmask[0]        = 32'hFFFF_FFFF;
    win_req_base[0]         = 32'd256;
    win_req_base_uniform[0] = 1'b1;
    win_st_done_ready[0]    = 1'b0;
    do @(posedge clk); while (!win_req_ready[0]);
    @(negedge clk);
    win_req_valid[0] = 1'b0;
    if (!cta_busy_o) $fatal(1, "Test 5C1: cta_busy_o low during window store");

    for (int beat = 0; beat < 16; beat++) begin
      win_st_beat_valid[0] = 1'b1;
      for (int r = 0; r < TMEM_ROWS; r++) begin
        win_st_beat_data[0][r] = 32'hBEEF_0000 | (32'(r) << 8) | 32'(beat);
      end
      do begin
        @(posedge clk);
        if (!cta_busy_o) $fatal(1, "Test 5C1: cta_busy_o dropped during store beat %0d", beat);
      end while (!win_st_beat_ready[0]);
      @(negedge clk);
    end
    win_st_beat_valid[0] = 1'b0;

    // Wait for st_done_valid while holding st_done_ready = 0 for 10 cycles
    while (!win_st_done_valid[0]) begin
      @(posedge clk);
      if (!cta_busy_o) $fatal(1, "Test 5C1: cta_busy_o dropped while waiting for store ACKs");
    end
    for (int k = 0; k < 10; k++) begin
      @(posedge clk);
      if (!cta_busy_o || !win_st_done_valid[0] || win_st_done_status[0] !== 32'd0) begin
        $fatal(1, "Test 5C1: window store done unstable (%b, %b, %08h)",
               cta_busy_o, win_st_done_valid[0], win_st_done_status[0]);
      end
    end
    @(negedge clk);
    win_st_done_ready[0] = 1'b1;
    @(posedge clk);
    @(negedge clk);
    win_st_done_ready[0] = 1'b0;
    if (cta_busy_o) $fatal(1, "Test 5C1: cta_busy_o did not drop after store completion");

    // C2: Legal window load with backpressured ld_beat_ready
    @(negedge clk);
    win_req_valid[0]        = 1'b1;
    win_req_is_store[0]     = 1'b0;
    win_req_tmask[0]        = 32'hFFFF_FFFF;
    win_req_base[0]         = 32'd256;
    win_req_base_uniform[0] = 1'b1;
    win_ld_beat_ready[0]    = 1'b0;
    do @(posedge clk); while (!win_req_ready[0]);
    @(negedge clk);
    win_req_valid[0] = 1'b0;

    for (int beat = 0; beat < 16; beat++) begin
      // Backpressure for 2 cycles before accepting each beat
      win_ld_beat_ready[0] = 1'b0;
      repeat (2) begin
        @(posedge clk);
        if (!cta_busy_o) $fatal(1, "Test 5C2: cta_busy_o dropped during backpressured load");
      end
      @(negedge clk);
      win_ld_beat_ready[0] = 1'b1;
      do begin
        @(posedge clk);
        if (!cta_busy_o) $fatal(1, "Test 5C2: cta_busy_o dropped before load beat %0d", beat);
      end while (!win_ld_beat_valid[0]);
      for (int r = 0; r < TMEM_ROWS; r++) begin
        logic [31:0] exp_w;
        exp_w = 32'hBEEF_0000 | (32'(r) << 8) | 32'(beat);
        if (win_ld_beat_data[0][r] !== exp_w) begin
          $fatal(1, "Test 5C2: load[%0d][%0d] got=%08h exp=%08h",
                 r, beat, win_ld_beat_data[0][r], exp_w);
        end
      end
      @(negedge clk);
    end
    win_ld_beat_ready[0] = 1'b0;
    if (cta_busy_o) $fatal(1, "Test 5C2: cta_busy_o stayed high after final load beat");

    // C3: Malformed window store (base=500 -> 500+16 > 512) & malformed load (partial tmask)
    clear_perf();
    @(negedge clk);
    win_req_valid[0]        = 1'b1;
    win_req_is_store[0]     = 1'b1;
    win_req_tmask[0]        = 32'hFFFF_FFFF;
    win_req_base[0]         = 32'd500;
    win_req_base_uniform[0] = 1'b1;
    do @(posedge clk); while (!win_req_ready[0]);
    @(negedge clk);
    win_req_valid[0] = 1'b0;
    for (int beat = 0; beat < 16; beat++) begin
      win_st_beat_valid[0] = 1'b1;
      win_st_beat_data[0]  = '0;
      do @(posedge clk); while (!win_st_beat_ready[0]);
      @(negedge clk);
    end
    win_st_beat_valid[0] = 1'b0;
    win_st_done_ready[0] = 1'b1;
    do @(posedge clk); while (!win_st_done_valid[0]);
    if (win_st_done_status[0] !== INVALID_U32) begin
      $fatal(1, "Test 5C3: malformed window store status=%08h (exp FFFF_FFFF)", win_st_done_status[0]);
    end
    @(negedge clk);
    win_st_done_ready[0] = 1'b0;
    if (cta_busy_o || perf_o.tmem_wr_grants_win != 32'd0) begin
      $fatal(1, "Test 5C3: malformed store busy=%b wr_grants=%0d", cta_busy_o, perf_o.tmem_wr_grants_win);
    end

    @(negedge clk);
    win_req_valid[0]        = 1'b1;
    win_req_is_store[0]     = 1'b0;
    win_req_tmask[0]        = 32'hAAAA_5555;
    win_req_base[0]         = 32'd0;
    win_req_base_uniform[0] = 1'b1;
    win_ld_beat_ready[0]    = 1'b1;
    do @(posedge clk); while (!win_req_ready[0]);
    @(negedge clk);
    win_req_valid[0] = 1'b0;
    for (int beat = 0; beat < 16; beat++) begin
      do @(posedge clk); while (!win_ld_beat_valid[0]);
      for (int r = 0; r < TMEM_ROWS; r++) begin
        logic [31:0] exp_ill;
        exp_ill = (32'hAAAA_5555 & (32'd1 << r)) != 0 ? INVALID_U32 : 32'd0;
        if (win_ld_beat_data[0][r] !== exp_ill) begin
          $fatal(1, "Test 5C3: malformed load[%0d][%0d] got=%08h exp=%08h",
                 r, beat, win_ld_beat_data[0][r], exp_ill);
        end
      end
    end
    @(negedge clk);
    win_ld_beat_ready[0] = 1'b0;
    if (cta_busy_o || perf_o.tmem_rd_grants_win != 32'd0) begin
      $fatal(1, "Test 5C3: malformed load busy=%b rd_grants=%0d", cta_busy_o, perf_o.tmem_rd_grants_win);
    end
    $display("  PASS Test 5C: cta_busy_o and malformed window semantics verified");

    // =========================================================================
    // Sub-test D: Malformed 3rd launch stalling when both records occupied,
    //             exact e+1 accept, and exact e+1 reuse after malformed retires
    // =========================================================================
    $display("=== Test 5D: Malformed 3rd launch stall + e+1 reuse after malformed retires ===");
    clear_perf();
    bar_log_cnt  = 0;
    bar_ev_ready = 1'b0;

    launch_mma(32'd0, 32'd1024, 32'd0,  32'b00000, 8'hD1, 32'd0); // L1 legal
    launch_mma(32'd0, 32'd1024, 32'd64, 32'b00000, 8'hD2, 32'd0); // L2 legal

    // Present malformed 3rd launch M3 (misaligned D=2) while L1 and L2 occupy both records
    @(negedge clk);
    cmd_req_valid = 1'b1;
    cmd_tmask0    = 1'b1;
    cmd_a         = 32'd0;
    cmd_b         = 32'd1024;
    cmd_d         = 32'd2;
    cmd_flags     = 32'b00000;
    cmd_bar_addr  = 8'hD3;

    timeout = 0;
    while (!bar_ev_valid) begin
      @(posedge clk);
      if (cmd_req_ready) $fatal(1, "Test 5D: malformed M3 accepted while L1+L2 occupied both records");
      timeout++;
      if (timeout > 1000) $fatal(1, "Test 5D: timeout waiting for L1 drain");
    end
    if (bar_ev_addr !== 8'hD1) $fatal(1, "Test 5D: expected L1 barrier D1, got %02h", bar_ev_addr);

    // Pulse bar_ev_ready=1 for 1 edge e to retire L1 -> M3 MUST NOT accept on e
    @(negedge clk);
    bar_ev_ready = 1'b1;
    @(posedge clk);
    if (!trace_o.bar_ev_fire || bar_ev_addr !== 8'hD1 || cmd_req_ready) begin
      $fatal(1, "Test 5D: bad L1 retire edge (fire=%b addr=%02h ready=%b)",
             trace_o.bar_ev_fire, bar_ev_addr, cmd_req_ready);
    end
    retire_edge = cyc;

    // On exact e+1: M3 accepts with INVALID_U32
    @(negedge clk);
    bar_ev_ready = 1'b0;
    @(posedge clk);
    if (!cmd_req_ready || cmd_rsp_status !== INVALID_U32 || cyc != retire_edge + 1) begin
      $fatal(1, "Test 5D: M3 did not accept on exact e+1 with INVALID_U32 (rdy=%b st=%08h cyc=%0d exp=%0d)",
             cmd_req_ready, cmd_rsp_status, cyc, retire_edge + 1);
    end
    @(negedge clk);
    cmd_req_valid = 1'b0;

    // Wait for L2 to drain, then retire L2 so M3 becomes head
    timeout = 0;
    while (!bar_ev_valid) begin
      @(posedge clk);
      timeout++;
      if (timeout > 1000) $fatal(1, "Test 5D: timeout waiting for L2 drain");
    end
    if (bar_ev_addr !== 8'hD2) $fatal(1, "Test 5D: expected L2 barrier D2, got %02h", bar_ev_addr);
    @(negedge clk);
    bar_ev_ready = 1'b1;
    @(posedge clk);
    if (!trace_o.bar_ev_fire || bar_ev_addr !== 8'hD2) $fatal(1, "Test 5D: L2 did not retire");
    @(negedge clk);
    bar_ev_ready = 1'b0;

    // M3 is now head with stalled barrier; accept legal L4 into the free slot, then stall legal L5
    launch_mma(32'd0, 32'd1024, 32'd128, 32'b00000, 8'hD4, 32'd0);
    @(negedge clk);
    cmd_req_valid = 1'b1;
    cmd_tmask0    = 1'b1;
    cmd_a         = 32'd0;
    cmd_b         = 32'd1024;
    cmd_d         = 32'd192;
    cmd_flags     = 32'b00000;
    cmd_bar_addr  = 8'hD5;

    for (int k = 0; k < 5; k++) begin
      @(posedge clk);
      if (cmd_req_ready) $fatal(1, "Test 5D: L5 accepted while M3+L4 occupied both records");
      if (!bar_ev_valid || bar_ev_addr !== 8'hD3) begin
        $fatal(1, "Test 5D: M3 barrier D3 unstable (%b, %02h)", bar_ev_valid, bar_ev_addr);
      end
    end

    // Retire malformed M3 on edge e_m3 -> L5 MUST NOT accept on e_m3 and MUST accept on exact e_m3 + 1
    @(negedge clk);
    bar_ev_ready = 1'b1;
    @(posedge clk);
    if (!trace_o.bar_ev_fire || bar_ev_addr !== 8'hD3 || cmd_req_ready) begin
      $fatal(1, "Test 5D: bad M3 retire edge (fire=%b addr=%02h ready=%b)",
             trace_o.bar_ev_fire, bar_ev_addr, cmd_req_ready);
    end
    retire_edge = cyc;

    @(negedge clk);
    bar_ev_ready = 1'b1;
    @(posedge clk);
    if (!cmd_req_ready || cmd_rsp_status !== 32'd0 || cyc != retire_edge + 1) begin
      $fatal(1, "Test 5D: L5 did not reuse M3's record on exact e+1 (rdy=%b st=%08h cyc=%0d exp=%0d)",
             cmd_req_ready, cmd_rsp_status, cyc, retire_edge + 1);
    end
    @(negedge clk);
    cmd_req_valid = 1'b0;

    timeout = 0;
    while (bar_log_cnt < 5) begin
      @(posedge clk);
      timeout++;
      if (timeout > 2000) $fatal(1, "Test 5D: timeout waiting for L4/L5 barriers");
    end
    @(negedge clk);
    if (cta_busy_o) $fatal(1, "Test 5D: cta_busy_o high after drain");
    if (bar_log_cnt != 5 ||
        bar_log_addr[0] !== 8'hD1 || bar_log_addr[1] !== 8'hD2 ||
        bar_log_addr[2] !== 8'hD3 || bar_log_addr[3] !== 8'hD4 ||
        bar_log_addr[4] !== 8'hD5) begin
      $fatal(1, "Test 5D: barrier order mismatch [%02h,%02h,%02h,%02h,%02h]",
             bar_log_addr[0], bar_log_addr[1], bar_log_addr[2], bar_log_addr[3], bar_log_addr[4]);
    end
    verify_tile_d("Test 5D L4", 128);
    verify_tile_d("Test 5D L5", 192);
    $display("  PASS Test 5D: M3 stalled as 3rd launch, accepted e+1, L5 reused M3 record on exact e+1");

    $display("PASS tb_delayed_completion");
    $finish;
  end
endmodule

`default_nettype wire
