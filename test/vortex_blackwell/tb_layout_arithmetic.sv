// Acceptance Test 2 (doc/vortex_blackwell/proposal.md Section 3 #2):
// Verifies bit-exact BF16 and MXFP4 (unequal K32 scales) arithmetic across
// SMEM A / TMEM A, overwrite / accumulate, (a % 8, d % 8) in {0, 4}^2,
// last legal bases, full 64 KiB TMEM sentinel preservation (including
// 0xFFFF_FFFF and quiet/signaling NaN encodings), zero SMEM A reads for
// TMEM A, BF16 ignoring out-of-range scales, and an exhaustive malformed
// descriptor matrix returning UINT32_MAX with zero accesses and ordered
// barrier settlement.

`default_nettype none

module tb_layout_arithmetic;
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
    #5_000_000;
    $fatal(1, "tb_layout_arithmetic global watchdog timeout");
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

  // ---------------------------------------------------------------------------
  // Second instance with LOCAL_MEM_BYTES = 32768 to verify parameterized bounds
  // ---------------------------------------------------------------------------
  logic                  l32_cmd_req_valid;
  logic                  l32_cmd_req_ready;
  logic [31:0]           l32_cmd_a;
  logic [31:0]           l32_cmd_b;
  logic [BAR_ADDR_W-1:0] l32_cmd_bar_addr;
  logic [31:0]           l32_cmd_rsp_status;
  logic                  l32_bar_ev_valid;
  logic [BAR_ADDR_W-1:0] l32_bar_ev_addr;
  logic                  l32_smem_rd_req_valid;
  logic [8:0]            l32_smem_rd_req_line;
  vbw_smem_tag_t         l32_smem_rd_req_tag;
  logic                  l32_smem_rd_rsp_valid;
  logic                  l32_smem_rd_rsp_ready;
  vbw_smem_tag_t         l32_smem_rd_rsp_tag;
  logic                  l32_cta_busy;
  vbw_perf_t             l32_perf;
  vbw_trace_t            l32_trace;
  logic [0:0]                                 l32_win_req_ready;
  logic [0:0]                                 l32_win_st_beat_ready;
  logic [0:0]                                 l32_win_st_done_valid;
  logic [0:0][31:0]                           l32_win_st_done_status;
  logic [0:0]                                 l32_win_ld_beat_valid;
  logic [0:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0] l32_win_ld_beat_data;

  vbw_subsystem_top #(
    .NUM_WIN_PORTS     (1),
    .L_ACK             (L_ACK),
    .LOCAL_MEM_BYTES   (32768),
    .BAR_ADDR_W        (BAR_ADDR_W),
    .ENABLE_TEST_STALLS(1'b0)
  ) dut_lmem32k (
    .clk                     (clk),
    .rst_n                   (rst_n),
    .cmd_req_valid           (l32_cmd_req_valid),
    .cmd_req_ready           (l32_cmd_req_ready),
    .cmd_tmask0              (1'b1),
    .cmd_a                   (l32_cmd_a),
    .cmd_b                   (l32_cmd_b),
    .cmd_d                   (32'd0),
    .cmd_flags               (32'b00000),
    .cmd_scale_a             (32'd0),
    .cmd_scale_b             (32'd0),
    .cmd_rs2_reserved        (32'd0),
    .cmd_bar_addr            (l32_cmd_bar_addr),
    .cmd_rsp_status          (l32_cmd_rsp_status),
    .bar_ev_valid            (l32_bar_ev_valid),
    .bar_ev_ready            (1'b1),
    .bar_ev_addr             (l32_bar_ev_addr),
    .smem_rd_req_valid       (l32_smem_rd_req_valid),
    .smem_rd_req_ready       (1'b1),
    .smem_rd_req_line        (l32_smem_rd_req_line),
    .smem_rd_req_tag         (l32_smem_rd_req_tag),
    .smem_rd_rsp_valid       (l32_smem_rd_rsp_valid),
    .smem_rd_rsp_ready       (l32_smem_rd_rsp_ready),
    .smem_rd_rsp_data        (1024'd0),
    .smem_rd_rsp_tag         (l32_smem_rd_rsp_tag),
    .win_req_valid           (1'b0),
    .win_req_ready           (l32_win_req_ready),
    .win_req_is_store        (1'b0),
    .win_req_tmask           ('0),
    .win_req_base            ('0),
    .win_req_base_uniform    (1'b0),
    .win_st_beat_valid       (1'b0),
    .win_st_beat_ready       (l32_win_st_beat_ready),
    .win_st_beat_data        ('0),
    .win_st_done_valid       (l32_win_st_done_valid),
    .win_st_done_ready       (1'b0),
    .win_st_done_status      (l32_win_st_done_status),
    .win_ld_beat_valid       (l32_win_ld_beat_valid),
    .win_ld_beat_ready       (1'b0),
    .win_ld_beat_data        (l32_win_ld_beat_data),
    .cta_busy_o              (l32_cta_busy),
    .perf_o                  (l32_perf),
    .perf_clear_i            (1'b0),
    .trace_o                 (l32_trace),
    .test_tmem_rd_stall_i    (16'h0000),
    .test_tmem_rd_rsp_stall_i(16'h0000),
    .test_tmem_wr_stall_i    (16'h0000),
    .test_tmem_wr_ack_stall_i(16'h0000)
  );

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      l32_smem_rd_rsp_valid <= 1'b0;
      l32_smem_rd_rsp_tag   <= '0;
    end else begin
      if (l32_smem_rd_req_valid) begin
        l32_smem_rd_rsp_valid <= 1'b1;
        l32_smem_rd_rsp_tag   <= l32_smem_rd_req_tag;
      end else if (l32_smem_rd_rsp_ready) begin
        l32_smem_rd_rsp_valid <= 1'b0;
      end
    end
  end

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

  // Golden datasets
  logic [31:0] bf16_a     [0:255];
  logic [31:0] bf16_b     [0:511];
  logic [31:0] bf16_c     [0:2047];
  logic [31:0] bf16_d_ovw [0:2047];
  logic [31:0] bf16_d_acc [0:2047];

  logic [31:0] bf16_ta     [0:255];
  logic [31:0] bf16_tb     [0:511];
  logic [31:0] bf16_tc     [0:2047];
  logic [31:0] bf16_td_ovw [0:2047];
  logic [31:0] bf16_td_acc [0:2047];

  logic [31:0] fp4_a     [0:255];
  logic [31:0] fp4_b     [0:511];
  logic [31:0] fp4_sa    [0:31];
  logic [31:0] fp4_sb    [0:63];
  logic [31:0] fp4_c     [0:2047];
  logic [31:0] fp4_d_ovw [0:2047];
  logic [31:0] fp4_d_acc [0:2047];

  logic [31:0] fp4_ta     [0:255];
  logic [31:0] fp4_tb     [0:511];
  logic [31:0] fp4_tsa    [0:31];
  logic [31:0] fp4_tsb    [0:63];
  logic [31:0] fp4_tc     [0:2047];
  logic [31:0] fp4_td_ovw [0:2047];
  logic [31:0] fp4_td_acc [0:2047];

  // Full 32 x 512 TMEM golden shadow + window scratch buffers
  logic [31:0] shadow_tmem [0:TMEM_ROWS-1][0:TMEM_COLS-1];
  logic [31:0] win_buf_ld  [0:TMEM_ROWS-1][0:15];

  int legal_cases_passed;
  int malformed_cases_passed;

  // Deterministic sentinel pattern covering 0xFFFF_FFFF, quiet/signaling NaNs, -0.0, and unique coords
  function automatic logic [31:0] sentinel_word(input int r, input int col);
    case ((r + col) % 6)
      0:       return 32'hFFFF_FFFF;
      1:       return 32'h7FC0_0000 | (32'(r) << 10) | 32'(col); // quiet NaN
      2:       return 32'h7F80_0001 | (32'(r) << 10) | 32'(col); // signaling NaN
      3:       return 32'hFF80_0001 | (32'(r) << 10) | 32'(col); // negative sNaN
      4:       return 32'h8000_0000;                               // -0.0
      default: return 32'hA500_0000 | (32'(r) << 12) | 32'(col);
    endcase
  endfunction

  // Explicit window store reading directly from shadow_tmem[r][base + beat]
  task automatic flush_shadow_window(input int base_col);
    logic [31:0] status;
    @(negedge clk);
    win_req_valid[0]        = 1'b1;
    win_req_is_store[0]     = 1'b1;
    win_req_tmask[0]        = 32'hFFFF_FFFF;
    win_req_base[0]         = 32'(base_col);
    win_req_base_uniform[0] = 1'b1;
    do @(posedge clk); while (!win_req_ready[0]);
    @(negedge clk);
    win_req_valid[0]        = 1'b0;

    for (int beat = 0; beat < 16; beat++) begin
      win_st_beat_valid[0] = 1'b1;
      for (int r = 0; r < TMEM_ROWS; r++) begin
        win_st_beat_data[0][r] = shadow_tmem[r][base_col + beat];
      end
      do @(posedge clk); while (!win_st_beat_ready[0]);
      @(negedge clk);
    end
    win_st_beat_valid[0] = 1'b0;
    win_st_done_ready[0] = 1'b1;
    do @(posedge clk); while (!win_st_done_valid[0]);
    status = win_st_done_status[0];
    if (status != 32'd0) $fatal(1, "flush_shadow_window(%0d) status=%08h", base_col, status);
    @(negedge clk);
    win_st_done_ready[0] = 1'b0;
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
      for (int r = 0; r < TMEM_ROWS; r++) begin
        win_buf_ld[r][beat] = win_ld_beat_data[0][r];
      end
    end
    @(negedge clk);
    win_ld_beat_ready[0] = 1'b0;
  endtask

  // Write the full 32x512 shadow_tmem to DUT TMEM
  task automatic sync_all_shadow_to_tmem();
    for (int base = 0; base < TMEM_COLS; base += 16) begin
      flush_shadow_window(base);
    end
  endtask

  // Reset shadow_tmem to unique sentinels across all 16,384 cells
  task automatic reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int c = 0; c < TMEM_COLS; c++) begin
        shadow_tmem[r][c] = sentinel_word(r, c);
      end
    end
  endtask

  // Verify ALL 32 x 512 = 16,384 cells of DUT TMEM bit-for-bit against shadow_tmem
  task automatic verify_full_tmem(input string label);
    int mismatches;
    mismatches = 0;
    for (int base = 0; base < TMEM_COLS; base += 16) begin
      win_load_16(base);
      for (int r = 0; r < TMEM_ROWS; r++) begin
        for (int beat = 0; beat < 16; beat++) begin
          if (win_buf_ld[r][beat] !== shadow_tmem[r][base + beat]) begin
            if (mismatches < 10) begin
              $display("ERROR [%s] TMEM[%0d][%0d]: got=%08h exp=%08h",
                       label, r, base + beat, win_buf_ld[r][beat], shadow_tmem[r][base + beat]);
            end
            mismatches++;
          end
        end
      end
    end
    if (mismatches != 0) $fatal(1, "[%s] %0d TMEM mismatches", label, mismatches);
  endtask

  task automatic load_smem_a(input int byte_off, input logic [31:0] src_a [0:255]);
    int line0;
    line0 = byte_off / 128;
    for (int l = 0; l < 8; l++) begin
      for (int rl = 0; rl < 4; rl++) begin
        for (int w = 0; w < 8; w++) begin
          smem_mem[line0 + l][256*rl + 32*w +: 32] = src_a[(4*l + rl)*8 + w];
        end
      end
    end
  endtask

  task automatic load_smem_b(input int byte_off, input logic [31:0] src_b [0:511]);
    int line0;
    line0 = byte_off / 128;
    for (int j = 0; j < 16; j++) begin
      for (int cl = 0; cl < 4; cl++) begin
        for (int w = 0; w < 8; w++) begin
          smem_mem[line0 + j][256*cl + 32*w +: 32] = src_b[(4*j + cl)*8 + w];
        end
      end
    end
  endtask

  task automatic clear_perf();
    @(negedge clk);
    perf_clear_i = 1'b1;
    @(posedge clk);
    @(negedge clk);
    perf_clear_i = 1'b0;
  endtask

  task automatic run_legal_case(
    input string           label,
    input logic [31:0]     a_arg,
    input logic [31:0]     b_arg,
    input logic [31:0]     d_arg,
    input logic [31:0]     flags_arg,
    input logic [31:0]     sa_arg,
    input logic [31:0]     sb_arg,
    input logic [7:0]      bar_arg,
    input logic [31:0]     exp_d [0:2047]
  );
    int timeout;
    clear_perf();

    @(negedge clk);
    cmd_req_valid    = 1'b1;
    cmd_tmask0       = 1'b1;
    cmd_a            = a_arg;
    cmd_b            = b_arg;
    cmd_d            = d_arg;
    cmd_flags        = flags_arg;
    cmd_scale_a      = sa_arg;
    cmd_scale_b      = sb_arg;
    cmd_rs2_reserved = 32'd0;
    cmd_bar_addr     = bar_arg;
    bar_ev_ready     = 1'b1;

    do @(posedge clk); while (!cmd_req_ready);
    if (cmd_rsp_status !== 32'd0) begin
      $fatal(1, "[%s] legal launch rejected with status=%08h", label, cmd_rsp_status);
    end
    @(negedge clk);
    cmd_req_valid = 1'b0;

    timeout = 0;
    while (1) begin
      @(posedge clk);
      if (trace_o.bar_ev_fire) begin
        if (bar_ev_addr !== bar_arg) begin
          $fatal(1, "[%s] barrier addr got %02h exp %02h", label, bar_ev_addr, bar_arg);
        end
        break;
      end
      timeout++;
      if (timeout > 2000) $fatal(1, "[%s] timeout waiting for barrier", label);
    end
    @(negedge clk);

    if (cta_busy_o) $fatal(1, "[%s] cta_busy_o high after completion", label);
    if (perf_o.dot_issue_beats != 32'd64) begin
      $fatal(1, "[%s] expected 64 dot beats, got %0d", label, perf_o.dot_issue_beats);
    end
    if (perf_o.tmem_wr_grants_d != 32'd512) begin
      $fatal(1, "[%s] expected 512 D write grants, got %0d", label, perf_o.tmem_wr_grants_d);
    end
    if (flags_arg[4]) begin
      if (perf_o.smem_rd_grants_a != 32'd0) begin
        $fatal(1, "[%s] TMEM A generated %0d SMEM A reads (must be 0)", label, perf_o.smem_rd_grants_a);
      end
      if (perf_o.tmem_rd_grants_a != 32'd64) begin
        $fatal(1, "[%s] expected 64 TMEM A read grants, got %0d", label, perf_o.tmem_rd_grants_a);
      end
    end else begin
      if (perf_o.smem_rd_grants_a != 32'd8) begin
        $fatal(1, "[%s] expected 8 SMEM A grants, got %0d", label, perf_o.smem_rd_grants_a);
      end
      if (perf_o.tmem_rd_grants_a != 32'd0) begin
        $fatal(1, "[%s] SMEM A generated %0d TMEM A reads", label, perf_o.tmem_rd_grants_a);
      end
    end
    if (perf_o.smem_rd_grants_b != 32'd16) begin
      $fatal(1, "[%s] expected 16 SMEM B grants, got %0d", label, perf_o.smem_rd_grants_b);
    end
    if (flags_arg[1]) begin
      if (perf_o.tmem_rd_grants_c != 32'd512) begin
        $fatal(1, "[%s] accumulate expected 512 C grants, got %0d", label, perf_o.tmem_rd_grants_c);
      end
    end else begin
      if (perf_o.tmem_rd_grants_c != 32'd0) begin
        $fatal(1, "[%s] overwrite generated %0d C grants", label, perf_o.tmem_rd_grants_c);
      end
    end
    if (flags_arg[0]) begin
      if (perf_o.tmem_rd_grants_sa != 32'd32 || perf_o.tmem_rd_grants_sb != 32'd64) begin
        $fatal(1, "[%s] MXFP4 scale grants got sa=%0d sb=%0d (exp 32, 64)",
               label, perf_o.tmem_rd_grants_sa, perf_o.tmem_rd_grants_sb);
      end
    end else begin
      if (perf_o.tmem_rd_grants_sa != 32'd0 || perf_o.tmem_rd_grants_sb != 32'd0) begin
        $fatal(1, "[%s] BF16 generated scale reads sa=%0d sb=%0d",
               label, perf_o.tmem_rd_grants_sa, perf_o.tmem_rd_grants_sb);
      end
    end

    // Update shadow_tmem ONLY in [d, d+64) and verify ALL 16,384 cells
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int c = 0; c < 64; c++) begin
        shadow_tmem[r][int'(d_arg) + c] = exp_d[r*64 + c];
      end
    end
    verify_full_tmem(label);
    legal_cases_passed++;
    $display("  PASS legal [%s]: a=%0d b=%0d d=%0d flags=%05b sa=%0d sb=%0d active_cyc=%0d",
             label, a_arg, b_arg, d_arg, flags_arg[4:0], sa_arg, sb_arg, perf_o.active_cycles);
  endtask

  task automatic run_malformed_case(
    input string       label,
    input logic        tmask0_arg,
    input logic [31:0] a_arg,
    input logic [31:0] b_arg,
    input logic [31:0] d_arg,
    input logic [31:0] flags_arg,
    input logic [31:0] sa_arg,
    input logic [31:0] sb_arg,
    input logic [31:0] rs2_res_arg,
    input logic [7:0]  bar_arg
  );
    int timeout;
    clear_perf();

    @(negedge clk);
    cmd_req_valid    = 1'b1;
    cmd_tmask0       = tmask0_arg;
    cmd_a            = a_arg;
    cmd_b            = b_arg;
    cmd_d            = d_arg;
    cmd_flags        = flags_arg;
    cmd_scale_a      = sa_arg;
    cmd_scale_b      = sb_arg;
    cmd_rs2_reserved = rs2_res_arg;
    cmd_bar_addr     = bar_arg;
    bar_ev_ready     = 1'b1;

    do @(posedge clk); while (!cmd_req_ready);
    if (cmd_rsp_status !== INVALID_U32) begin
      $fatal(1, "[%s] malformed launch returned %08h (expected FFFF_FFFF)", label, cmd_rsp_status);
    end
    @(negedge clk);
    cmd_req_valid = 1'b0;

    timeout = 0;
    while (1) begin
      @(posedge clk);
      if (trace_o.bar_ev_fire) begin
        if (bar_ev_addr !== bar_arg) begin
          $fatal(1, "[%s] malformed barrier addr got %02h exp %02h", label, bar_ev_addr, bar_arg);
        end
        break;
      end
      timeout++;
      if (timeout > 50) $fatal(1, "[%s] malformed barrier did not settle", label);
    end
    @(negedge clk);

    if (perf_o.smem_rd_grants_a != 0 || perf_o.smem_rd_grants_b != 0 ||
        perf_o.tmem_rd_grants_c != 0 || perf_o.tmem_rd_grants_a != 0 ||
        perf_o.tmem_rd_grants_sa != 0 || perf_o.tmem_rd_grants_sb != 0 ||
        perf_o.tmem_wr_grants_d != 0 || perf_o.dot_issue_beats != 0) begin
      $fatal(1, "[%s] malformed launch caused operand/dot activity!", label);
    end
    malformed_cases_passed++;
  endtask

  task automatic run_lmem32k_case(
    input string       label,
    input logic [31:0] a_arg,
    input logic [31:0] b_arg,
    input logic [7:0]  bar_arg,
    input logic [31:0] exp_status
  );
    int timeout;
    @(negedge clk);
    l32_cmd_req_valid = 1'b1;
    l32_cmd_a         = a_arg;
    l32_cmd_b         = b_arg;
    l32_cmd_bar_addr  = bar_arg;
    do @(posedge clk); while (!l32_cmd_req_ready);
    if (l32_cmd_rsp_status !== exp_status) begin
      $fatal(1, "[%s] lmem32k status=%08h exp=%08h", label, l32_cmd_rsp_status, exp_status);
    end
    @(negedge clk);
    l32_cmd_req_valid = 1'b0;
    timeout = 0;
    while (1) begin
      @(posedge clk);
      if (l32_trace.bar_ev_fire) begin
        if (l32_bar_ev_addr !== bar_arg) begin
          $fatal(1, "[%s] lmem32k bar=%02h exp=%02h", label, l32_bar_ev_addr, bar_arg);
        end
        break;
      end
      timeout++;
      if (timeout > 2000) $fatal(1, "[%s] lmem32k timeout", label);
    end
    @(negedge clk);
  endtask

  initial begin
    string vec_dir;
    vec_dir = "vectors";
    void'($value$plusargs("VEC_DIR=%s", vec_dir));

    $readmemh({vec_dir, "/t2_bf16_a.hex"},      bf16_a);
    $readmemh({vec_dir, "/t2_bf16_b.hex"},      bf16_b);
    $readmemh({vec_dir, "/t2_bf16_c.hex"},      bf16_c);
    $readmemh({vec_dir, "/t2_bf16_d_ovw.hex"},  bf16_d_ovw);
    if ($test$plusargs("CORRUPT_VEC")) begin
      bf16_d_ovw[0] ^= 32'h0000_0001;
    end
    $readmemh({vec_dir, "/t2_bf16_d_acc.hex"},  bf16_d_acc);

    $readmemh({vec_dir, "/t2_bf16_ta.hex"},     bf16_ta);
    $readmemh({vec_dir, "/t2_bf16_tb.hex"},     bf16_tb);
    $readmemh({vec_dir, "/t2_bf16_tc.hex"},     bf16_tc);
    $readmemh({vec_dir, "/t2_bf16_td_ovw.hex"}, bf16_td_ovw);
    $readmemh({vec_dir, "/t2_bf16_td_acc.hex"}, bf16_td_acc);

    $readmemh({vec_dir, "/t2_fp4_a.hex"},       fp4_a);
    $readmemh({vec_dir, "/t2_fp4_b.hex"},       fp4_b);
    $readmemh({vec_dir, "/t2_fp4_sa.hex"},      fp4_sa);
    $readmemh({vec_dir, "/t2_fp4_sb.hex"},      fp4_sb);
    $readmemh({vec_dir, "/t2_fp4_c.hex"},       fp4_c);
    $readmemh({vec_dir, "/t2_fp4_d_ovw.hex"},   fp4_d_ovw);
    $readmemh({vec_dir, "/t2_fp4_d_acc.hex"},   fp4_d_acc);

    $readmemh({vec_dir, "/t2_fp4_ta.hex"},      fp4_ta);
    $readmemh({vec_dir, "/t2_fp4_tb.hex"},      fp4_tb);
    $readmemh({vec_dir, "/t2_fp4_tsa.hex"},     fp4_tsa);
    $readmemh({vec_dir, "/t2_fp4_tsb.hex"},     fp4_tsb);
    $readmemh({vec_dir, "/t2_fp4_tc.hex"},      fp4_tc);
    $readmemh({vec_dir, "/t2_fp4_td_ovw.hex"},  fp4_td_ovw);
    $readmemh({vec_dir, "/t2_fp4_td_acc.hex"},  fp4_td_acc);

    for (int i = 0; i < SMEM_LINES; i++) smem_mem[i] = '0;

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
    l32_cmd_req_valid    = 1'b0;
    l32_cmd_a            = 32'd0;
    l32_cmd_b            = 32'd0;
    l32_cmd_bar_addr     = '0;
    legal_cases_passed     = 0;
    malformed_cases_passed = 0;

    repeat (4) @(negedge clk);
    rst_n = 1'b1;
    repeat (2) @(negedge clk);

    $display("=== Test 2: Layout, Bit-Exact Arithmetic, Sentinels, and Malformed Matrix ===");

    // ------------------------------------------------------------------
    // Case 1: BF16 SMEM A overwrite, d=0 (d%8==0), BF16 ignores scale=999
    // ------------------------------------------------------------------
    reset_sentinels();
    sync_all_shadow_to_tmem();
    load_smem_a(0, bf16_a);
    load_smem_b(1024, bf16_b);
    run_legal_case("bf16_smem_ovw_d0_ign_scales",
                   32'd0, 32'd1024, 32'd0, 32'b00000, 32'd999, 32'd999, 8'h01, bf16_d_ovw);

    // ------------------------------------------------------------------
    // Case 2: BF16 SMEM A accumulate, last legal SMEM A (64512), d=4 (d%8==4)
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++)
      for (int c = 0; c < 64; c++) shadow_tmem[r][4 + c] = bf16_c[r*64 + c];
    sync_all_shadow_to_tmem();
    load_smem_a(64512, bf16_a);
    load_smem_b(1024, bf16_b);
    run_legal_case("bf16_smem_acc_last_a_d4",
                   32'd64512, 32'd1024, 32'd4, 32'b00010, 32'hDEAD_BEEF, 32'hFFFF_FFFF, 8'h02, bf16_d_acc);

    // ------------------------------------------------------------------
    // Case 3: BF16 SMEM A accumulate, last legal SMEM B (63488), last legal D (448)
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++)
      for (int c = 0; c < 64; c++) shadow_tmem[r][448 + c] = bf16_c[r*64 + c];
    sync_all_shadow_to_tmem();
    load_smem_a(0, bf16_a);
    load_smem_b(63488, bf16_b);
    run_legal_case("bf16_smem_acc_last_b_d448",
                   32'd0, 32'd63488, 32'd448, 32'b00010, 32'd0, 32'd0, 8'h03, bf16_d_acc);

    // ------------------------------------------------------------------
    // Case 4: BF16 TMEM A overwrite, a=0 (a%8==0), d=64 (d%8==0)
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++)
      for (int w = 0; w < 8; w++) shadow_tmem[r][0 + w] = bf16_ta[r*8 + w];
    sync_all_shadow_to_tmem();
    load_smem_b(2048, bf16_tb);
    run_legal_case("bf16_tmem_ovw_a0_d64",
                   32'd0, 32'd2048, 32'd64, 32'b10000, 32'd999, 32'd999, 8'h04, bf16_td_ovw);

    // ------------------------------------------------------------------
    // Case 5: BF16 TMEM A overwrite, a=4 (a%8==4), d=68 (d%8==4)
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++)
      for (int w = 0; w < 8; w++) shadow_tmem[r][4 + w] = bf16_ta[r*8 + w];
    sync_all_shadow_to_tmem();
    run_legal_case("bf16_tmem_ovw_a4_d68",
                   32'd4, 32'd2048, 32'd68, 32'b10000, 32'd0, 32'd0, 8'h05, bf16_td_ovw);

    // ------------------------------------------------------------------
    // Case 6: BF16 TMEM A accumulate, last legal TMEM A (a=504), adjacent d=440
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int w = 0; w < 8; w++) shadow_tmem[r][504 + w] = bf16_ta[r*8 + w];
      for (int c = 0; c < 64; c++) shadow_tmem[r][440 + c] = bf16_tc[r*64 + c];
    end
    sync_all_shadow_to_tmem();
    run_legal_case("bf16_tmem_acc_last_a504_d440",
                   32'd504, 32'd2048, 32'd440, 32'b10010, 32'd0, 32'd0, 8'h06, bf16_td_acc);

    // ------------------------------------------------------------------
    // Case 7: BF16 TMEM A accumulate, a=436 (a%8==4), last legal d=448 (d%8==0)
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int w = 0; w < 8; w++) shadow_tmem[r][436 + w] = bf16_ta[r*8 + w];
      for (int c = 0; c < 64; c++) shadow_tmem[r][448 + c] = bf16_tc[r*64 + c];
    end
    sync_all_shadow_to_tmem();
    run_legal_case("bf16_tmem_acc_a436_last_d448",
                   32'd436, 32'd2048, 32'd448, 32'b10010, 32'd0, 32'd0, 8'h07, bf16_td_acc);

    // ------------------------------------------------------------------
    // Case 8: MXFP4 SMEM A overwrite, unequal K32 scales, last legal scale_a=511
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++) shadow_tmem[r][511] = fp4_sa[r];
    for (int c = 0; c < 64; c++) shadow_tmem[c % 32][508 + (c / 32)] = fp4_sb[c];
    sync_all_shadow_to_tmem();
    load_smem_a(4096, fp4_a);
    load_smem_b(5120, fp4_b);
    run_legal_case("fp4_smem_ovw_last_sa511_d0",
                   32'd4096, 32'd5120, 32'd0, 32'b00001, 32'd511, 32'd508, 8'h08, fp4_d_ovw);

    // ------------------------------------------------------------------
    // Case 9: MXFP4 SMEM A accumulate, unequal K32 scales, last legal scale_b=510, d=444
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++) begin
      shadow_tmem[r][509] = fp4_sa[r];
      for (int c = 0; c < 64; c++) shadow_tmem[r][444 + c] = fp4_c[r*64 + c];
    end
    for (int c = 0; c < 64; c++) shadow_tmem[c % 32][510 + (c / 32)] = fp4_sb[c];
    sync_all_shadow_to_tmem();
    run_legal_case("fp4_smem_acc_last_sb510_d444",
                   32'd4096, 32'd5120, 32'd444, 32'b00011, 32'd509, 32'd510, 8'h09, fp4_d_acc);

    // ------------------------------------------------------------------
    // Case 10: MXFP4 TMEM A overwrite, a=4 (a%8==4), d=68 (d%8==4)
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int w = 0; w < 8; w++) shadow_tmem[r][4 + w] = fp4_ta[r*8 + w];
      shadow_tmem[r][13] = fp4_tsa[r];
    end
    for (int c = 0; c < 64; c++) shadow_tmem[c % 32][14 + (c / 32)] = fp4_tsb[c];
    sync_all_shadow_to_tmem();
    load_smem_b(7168, fp4_tb);
    run_legal_case("fp4_tmem_ovw_a4_d68",
                   32'd4, 32'd7168, 32'd68, 32'b10001, 32'd13, 32'd14, 8'h0A, fp4_td_ovw);

    // ------------------------------------------------------------------
    // Case 11: MXFP4 TMEM A accumulate, a=504 (a%8==0), d=436 (d%8==4)
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int w = 0; w < 8; w++) shadow_tmem[r][504 + w] = fp4_ta[r*8 + w];
      shadow_tmem[r][500] = fp4_tsa[r];
      for (int c = 0; c < 64; c++) shadow_tmem[r][436 + c] = fp4_tc[r*64 + c];
    end
    for (int c = 0; c < 64; c++) shadow_tmem[c % 32][501 + (c / 32)] = fp4_tsb[c];
    sync_all_shadow_to_tmem();
    run_legal_case("fp4_tmem_acc_a504_d436",
                   32'd504, 32'd7168, 32'd436, 32'b10011, 32'd500, 32'd501, 8'h0B, fp4_td_acc);

    // ------------------------------------------------------------------
    // Case 12: MXFP4 TMEM A accumulate, a=12 (a%8==4), d=128 (d%8==0)
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int w = 0; w < 8; w++) shadow_tmem[r][12 + w] = fp4_ta[r*8 + w];
      shadow_tmem[r][192] = fp4_tsa[r];
      for (int c = 0; c < 64; c++) shadow_tmem[r][128 + c] = fp4_tc[r*64 + c];
    end
    for (int c = 0; c < 64; c++) shadow_tmem[c % 32][193 + (c / 32)] = fp4_tsb[c];
    sync_all_shadow_to_tmem();
    run_legal_case("fp4_tmem_acc_a12_d128",
                   32'd12, 32'd7168, 32'd128, 32'b10011, 32'd192, 32'd193, 8'h0C, fp4_td_acc);

    // ------------------------------------------------------------------
    // Case 13: BF16 TMEM A overwrite, a=0 (a%8==0), d=68 (d%8==4),
    //          scales overlap D (68, 69) — BF16 must ignore them & stay legal
    // ------------------------------------------------------------------
    reset_sentinels();
    for (int r = 0; r < TMEM_ROWS; r++)
      for (int w = 0; w < 8; w++) shadow_tmem[r][0 + w] = bf16_ta[r*8 + w];
    sync_all_shadow_to_tmem();
    load_smem_b(2048, bf16_tb);
    run_legal_case("bf16_tmem_ovw_a0_d68_ign_ovl_scales",
                   32'd0, 32'd2048, 32'd68, 32'b10000, 32'd68, 32'd69, 8'h0D, bf16_td_ovw);

    // ------------------------------------------------------------------
    // Exhaustive malformed descriptor matrix
    // ------------------------------------------------------------------
    $display("  Running malformed descriptor matrix...");
    // tmask0 == 0
    run_malformed_case("mal_tmask0",        1'b0, 32'd0, 32'd1024, 32'd0, 32'b00000, 32'd0, 32'd0, 32'd0, 8'h80);
    // rs2_reserved != 0
    run_malformed_case("mal_rs2_res_1",     1'b1, 32'd0, 32'd1024, 32'd0, 32'b00000, 32'd0, 32'd0, 32'd1, 8'h81);
    run_malformed_case("mal_rs2_res_msb",   1'b1, 32'd0, 32'd1024, 32'd0, 32'b00000, 32'd0, 32'd0, 32'h8000_0000, 8'h82);
    // flags[31:5] != 0
    run_malformed_case("mal_flags_bit5",    1'b1, 32'd0, 32'd1024, 32'd0, 32'h0000_0020, 32'd0, 32'd0, 32'd0, 8'h83);
    run_malformed_case("mal_flags_bit31",   1'b1, 32'd0, 32'd1024, 32'd0, 32'h8000_0000, 32'd0, 32'd0, 32'd0, 8'h84);
    // Illegal N codes (flags[3:2] in {1, 2, 3})
    run_malformed_case("mal_n_code_1",      1'b1, 32'd0, 32'd1024, 32'd0, 32'b00100, 32'd0, 32'd0, 32'd0, 8'h85);
    run_malformed_case("mal_n_code_2",      1'b1, 32'd0, 32'd1024, 32'd0, 32'b01000, 32'd0, 32'd0, 32'd0, 8'h86);
    run_malformed_case("mal_n_code_3",      1'b1, 32'd0, 32'd1024, 32'd0, 32'b01100, 32'd0, 32'd0, 32'd0, 8'h87);
    // Misaligned SMEM A / B (+64)
    run_malformed_case("mal_smem_a_align",  1'b1, 32'd64, 32'd1024, 32'd0, 32'b00000, 32'd0, 32'd0, 32'd0, 8'h88);
    run_malformed_case("mal_smem_b_align",  1'b1, 32'd0, 32'd1088, 32'd0, 32'b00000, 32'd0, 32'd0, 32'd0, 8'h89);
    // First overflowing SMEM A / B and 32-bit wraparound
    run_malformed_case("mal_smem_a_ovf",    1'b1, 32'd64640, 32'd1024, 32'd0, 32'b00000, 32'd0, 32'd0, 32'd0, 8'h8A);
    run_malformed_case("mal_smem_b_ovf",    1'b1, 32'd0, 32'd63616, 32'd0, 32'b00000, 32'd0, 32'd0, 32'd0, 8'h8B);
    run_malformed_case("mal_smem_a_wrap",   1'b1, 32'hFFFF_FF80, 32'd1024, 32'd0, 32'b00000, 32'd0, 32'd0, 32'd0, 8'h8C);
    run_malformed_case("mal_smem_b_wrap",   1'b1, 32'd0, 32'hFFFF_FF80, 32'd0, 32'b00000, 32'd0, 32'd0, 32'd0, 8'h8D);
    // Misaligned / overflowing / wraparound TMEM A
    run_malformed_case("mal_tmem_a_align",  1'b1, 32'd2, 32'd1024, 32'd64, 32'b10000, 32'd0, 32'd0, 32'd0, 8'h8E);
    run_malformed_case("mal_tmem_a_ovf",    1'b1, 32'd508, 32'd1024, 32'd0, 32'b10000, 32'd0, 32'd0, 32'd0, 8'h8F);
    run_malformed_case("mal_tmem_a_wrap",   1'b1, 32'hFFFF_FFFC, 32'd1024, 32'd0, 32'b10000, 32'd0, 32'd0, 32'd0, 8'h90);
    // Misaligned / overflowing / wraparound D
    run_malformed_case("mal_d_align",       1'b1, 32'd0, 32'd1024, 32'd2, 32'b00000, 32'd0, 32'd0, 32'd0, 8'h91);
    run_malformed_case("mal_d_ovf",         1'b1, 32'd0, 32'd1024, 32'd452, 32'b00000, 32'd0, 32'd0, 32'd0, 8'h92);
    run_malformed_case("mal_d_wrap",        1'b1, 32'd0, 32'd1024, 32'hFFFF_FFFC, 32'b00000, 32'd0, 32'd0, 32'd0, 8'h93);
    // Overflowing / wraparound scale_a and scale_b under MXFP4
    run_malformed_case("mal_sa_ovf",        1'b1, 32'd0, 32'd1024, 32'd0, 32'b00001, 32'd512, 32'd100, 32'd0, 8'h94);
    run_malformed_case("mal_sa_wrap",       1'b1, 32'd0, 32'd1024, 32'd0, 32'b00001, 32'hFFFF_FFFF, 32'd100, 32'd0, 8'h95);
    run_malformed_case("mal_sb_ovf",        1'b1, 32'd0, 32'd1024, 32'd0, 32'b00001, 32'd100, 32'd511, 32'd0, 8'h96);
    run_malformed_case("mal_sb_wrap",       1'b1, 32'd0, 32'd1024, 32'd0, 32'b00001, 32'd100, 32'hFFFF_FFFF, 32'd0, 8'h97);
    // Intra-command D overlapping TMEM A
    run_malformed_case("mal_ovl_tma_lo",    1'b1, 32'd60, 32'd1024, 32'd64, 32'b10000, 32'd0, 32'd0, 32'd0, 8'h98);
    run_malformed_case("mal_ovl_tma_in",    1'b1, 32'd64, 32'd1024, 32'd64, 32'b10000, 32'd0, 32'd0, 32'd0, 8'h99);
    run_malformed_case("mal_ovl_tma_hi",    1'b1, 32'd124, 32'd1024, 32'd64, 32'b10000, 32'd0, 32'd0, 32'd0, 8'h9A);
    // Intra-command D overlapping scale_a
    run_malformed_case("mal_ovl_sa_lo",     1'b1, 32'd0, 32'd1024, 32'd64, 32'b00001, 32'd64, 32'd200, 32'd0, 8'h9B);
    run_malformed_case("mal_ovl_sa_hi",     1'b1, 32'd0, 32'd1024, 32'd64, 32'b00001, 32'd127, 32'd200, 32'd0, 8'h9C);
    // Intra-command D overlapping scale_b (scale_b = d - 1 and scale_b = d + 63)
    run_malformed_case("mal_ovl_sb_lo",     1'b1, 32'd0, 32'd1024, 32'd64, 32'b00001, 32'd200, 32'd63, 32'd0, 8'h9D);
    run_malformed_case("mal_ovl_sb_hi",     1'b1, 32'd0, 32'd1024, 32'd64, 32'b00001, 32'd200, 32'd127, 32'd0, 8'h9E);

    // Verify all 16,384 TMEM cells are completely unchanged after malformed matrix
    verify_full_tmem("post_malformed_matrix");

    // ------------------------------------------------------------------
    // Parameterized LOCAL_MEM_BYTES = 32768 bounds verification
    // ------------------------------------------------------------------
    $display("  Checking LOCAL_MEM_BYTES=32768 SMEM bounds...");
    run_lmem32k_case("lmem32k_a_legal_31744",   32'd31744, 32'd0,     8'hB0, 32'd0);
    run_lmem32k_case("lmem32k_a_ovf_31872",     32'd31872, 32'd0,     8'hB1, INVALID_U32);
    run_lmem32k_case("lmem32k_b_legal_30720",   32'd0,     32'd30720, 8'hB2, 32'd0);
    run_lmem32k_case("lmem32k_b_ovf_30848",     32'd0,     32'd30848, 8'hB3, INVALID_U32);
    if (l32_cta_busy) $fatal(1, "lmem32k cta_busy stayed high after drain");

    $display("PASS tb_layout_arithmetic (%0d legal full-TMEM cases, %0d malformed cases, 4 LOCAL_MEM_BYTES=32K cases)",
             legal_cases_passed, malformed_cases_passed);
    $finish;
  end
endmodule

`default_nettype wire
