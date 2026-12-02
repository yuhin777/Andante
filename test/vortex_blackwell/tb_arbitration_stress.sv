// Acceptance Test 3 (doc/vortex_blackwell/proposal.md Section 3 #3):
//   Sub-test A: Two-warp unaligned TMEM windows (reading & writing disjoint
//               cells of the SAME bank word) contending concurrently with
//               an MXFP4 TMEM A accumulate MMA. Verifies <=1R+1W per bank,
//               never same-word RW (exercising tmem_same_word_defer_mask!=0),
//               bit-exact window data, preserved neighbor cells, and exact D.
//   Sub-test B: Independent stalls on TMEM read returns, writes, and write
//               acknowledgements during BF16 and MXFP4 MMAs.
//   Sub-test C: Rolling A/B/scale release timing (>= e+1 after last consuming
//               issue), exact reproduction of proposal.md Section 2.6
//               credit-based issue and stalled writeback table (edges 0..17),
//               and partial-head bank write retry.

`default_nettype none

module tb_arbitration_stress;
  import vbw_pkg::*;

  localparam int LOCAL_MEM_BYTES = 65536;
  localparam int BAR_ADDR_W      = 8;
  localparam int L_ACK           = 3;
  localparam int NUM_WIN_PORTS   = 2;
  localparam int SMEM_LINES      = LOCAL_MEM_BYTES / 128;

  logic clk;
  logic rst_n;

  initial clk = 1'b0;
  always #5 clk = ~clk;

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

  logic [NUM_WIN_PORTS-1:0]                                 win_req_valid;
  logic [NUM_WIN_PORTS-1:0]                                 win_req_ready;
  logic [NUM_WIN_PORTS-1:0]                                 win_req_is_store;
  logic [NUM_WIN_PORTS-1:0][31:0]                           win_req_tmask;
  logic [NUM_WIN_PORTS-1:0][31:0]                           win_req_base;
  logic [NUM_WIN_PORTS-1:0]                                 win_req_base_uniform;
  logic [NUM_WIN_PORTS-1:0]                                 win_st_beat_valid;
  logic [NUM_WIN_PORTS-1:0]                                 win_st_beat_ready;
  logic [NUM_WIN_PORTS-1:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0] win_st_beat_data;
  logic [NUM_WIN_PORTS-1:0]                                 win_st_done_valid;
  logic [NUM_WIN_PORTS-1:0]                                 win_st_done_ready;
  logic [NUM_WIN_PORTS-1:0][31:0]                           win_st_done_status;
  logic [NUM_WIN_PORTS-1:0]                                 win_ld_beat_valid;
  logic [NUM_WIN_PORTS-1:0]                                 win_ld_beat_ready;
  logic [NUM_WIN_PORTS-1:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0] win_ld_beat_data;

  logic       cta_busy_o;
  vbw_perf_t  perf_o;
  logic       perf_clear_i;
  vbw_trace_t trace_o;

  logic [TMEM_BANKS-1:0] test_tmem_rd_stall_i;
  logic [TMEM_BANKS-1:0] test_tmem_rd_rsp_stall_i;
  logic [TMEM_BANKS-1:0] test_tmem_wr_stall_i;
  logic [TMEM_BANKS-1:0] test_tmem_wr_ack_stall_i;

  vbw_subsystem_top #(
    .NUM_WIN_PORTS     (NUM_WIN_PORTS),
    .L_ACK             (L_ACK),
    .LOCAL_MEM_BYTES   (LOCAL_MEM_BYTES),
    .BAR_ADDR_W        (BAR_ADDR_W),
    .ENABLE_TEST_STALLS(1'b1)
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
    .test_tmem_rd_stall_i    (test_tmem_rd_stall_i),
    .test_tmem_rd_rsp_stall_i(test_tmem_rd_rsp_stall_i),
    .test_tmem_wr_stall_i    (test_tmem_wr_stall_i),
    .test_tmem_wr_ack_stall_i(test_tmem_wr_ack_stall_i)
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

  // Golden datasets
  logic [31:0] bf16_a     [0:255];
  logic [31:0] bf16_b     [0:511];
  logic [31:0] bf16_c     [0:2047];
  logic [31:0] bf16_d_ovw [0:2047];
  logic [31:0] bf16_d_acc [0:2047];

  logic [31:0] fp4_a      [0:255];
  logic [31:0] fp4_b      [0:511];
  logic [31:0] fp4_sa     [0:31];
  logic [31:0] fp4_sb     [0:63];
  logic [31:0] fp4_d_ovw  [0:2047];

  logic [31:0] fp4_ta     [0:255];
  logic [31:0] fp4_tb     [0:511];
  logic [31:0] fp4_tsa    [0:31];
  logic [31:0] fp4_tsb    [0:63];
  logic [31:0] fp4_tc     [0:2047];
  logic [31:0] fp4_td_acc [0:2047];

  logic [31:0] orig_win_area [0:TMEM_ROWS-1][0:47];
  logic [31:0] w1_store_pat  [0:TMEM_ROWS-1][0:15];
  logic [31:0] w0_store_pat  [0:TMEM_ROWS-1][0:15];
  logic [31:0] p0_ld_buf     [0:TMEM_ROWS-1][0:15];
  logic [31:0] p1_ld_buf     [0:TMEM_ROWS-1][0:15];
  logic [31:0] tmp_st_buf    [0:TMEM_ROWS-1][0:15];

  // ---------------------------------------------------------------------------
  // Global cycle counter + continuous invariant monitors
  // ---------------------------------------------------------------------------
  int cyc;

  // Credit / D FIFO independent scoreboard
  int         mon_inflight;
  int         mon_fifo_occ;
  int         mon_credits;
  logic [7:0] mon_head_rem;

  // Rolling A/B/scale release timing scoreboard
  int a_last_rel_edge [0:A_SLOTS-1];
  int b_last_rel_edge [0:B_SLOTS-1];
  int a_repl_grants_checked;
  int b_repl_grants_checked;
  int same_word_defer_events;

  // Credit-stall table capture state (Sub-test C2 / C3)
  bit         c_table_active;
  int         c_table_e0;
  bit         c_table_iss_vld    [0:20];
  int         c_table_iss_slice  [0:20];
  bit         c_table_enq_vld    [0:20];
  int         c_table_enq_slice  [0:20];
  logic [15:0] c_table_wr_mask   [0:20];
  int         c_table_cred_after [0:20];
  bit         c_table_no_cred    [0:20];
  int         c_table_iss_tags   [0:63];
  int         c_table_enq_tags   [0:63];
  int         c_table_iss_cnt;
  int         c_table_enq_cnt;
  int         c_table_wr_word_cnt;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cyc <= 0;
    end else begin
      cyc <= cyc + 1;
    end
  end

  always @(posedge clk) begin
    if (!rst_n) begin
      mon_inflight           = 0;
      mon_fifo_occ           = 0;
      mon_credits            = D_FIFO_DEPTH;
      mon_head_rem           = 8'hFF;
      a_last_rel_edge[0]     = -10;
      a_last_rel_edge[1]     = -10;
      for (int j = 0; j < B_SLOTS; j++) b_last_rel_edge[j] = -10;
      a_repl_grants_checked  = 0;
      b_repl_grants_checked  = 0;
      same_word_defer_events = 0;
    end else begin
      // 1) Per-bank <= 1R + 1W and NEVER same-word RW on same rising edge
      for (int b = 0; b < TMEM_BANKS; b++) begin
        int rd_cnt, wr_cnt;
        logic [TMEM_ADDR_W-1:0] rd_a, wr_a;
        rd_cnt = int'(dut.tc_rd_grant[b])
                 + int'(dut.win_rd_grant[0][b])
                 + int'(dut.win_rd_grant[1][b]);
        wr_cnt = int'(dut.tc_wr_grant[b])
                 + int'(dut.win_wr_grant[0][b])
                 + int'(dut.win_wr_grant[1][b]);
        if (rd_cnt > 1) $fatal(1, "cyc %0d: bank %0d granted %0d reads", cyc, b, rd_cnt);
        if (wr_cnt > 1) $fatal(1, "cyc %0d: bank %0d granted %0d writes", cyc, b, wr_cnt);

        rd_a = '0;
        wr_a = '0;
        if (dut.tc_rd_grant[b])      rd_a = dut.tc_rd_req_addr[b];
        if (dut.win_rd_grant[0][b])  rd_a = dut.win_rd_req_addr[0][b];
        if (dut.win_rd_grant[1][b])  rd_a = dut.win_rd_req_addr[1][b];
        if (dut.tc_wr_grant[b])      wr_a = dut.tc_wr_req_addr[b];
        if (dut.win_wr_grant[0][b])  wr_a = dut.win_wr_req_addr[0][b];
        if (dut.win_wr_grant[1][b])  wr_a = dut.win_wr_req_addr[1][b];

        if ((rd_cnt == 1) && (wr_cnt == 1) && (rd_a == wr_a)) begin
          $fatal(1, "cyc %0d: bank %0d granted simultaneous R+W to SAME word %02h", cyc, b, rd_a);
        end
      end

      if (|trace_o.tmem_same_word_defer_mask) begin
        same_word_defer_events++;
      end

      // 2) Rolling A / B / scale release timing (>= last_consuming_issue + 1)
      begin
        vbw_tc_rd_tag_t rtag;
        // SMEM A / B refill grants
        if (trace_o.smem_req_fire) begin
          if (!trace_o.smem_req_tag.is_b) begin
            int s_idx;
            s_idx = int'(trace_o.smem_req_tag.slot_idx[0]);
            if (trace_o.dot_issue_valid
                && (trace_o.dot_issue_slice[3:0] == 4'd15)
                && (int'(trace_o.dot_issue_slice[4]) == s_idx)) begin
              $fatal(1, "cyc %0d: SMEM A slot %0d granted on SAME edge as last consuming issue!",
                     cyc, s_idx);
            end
            if (a_last_rel_edge[s_idx] >= 0) begin
              if (cyc < a_last_rel_edge[s_idx] + 1) begin
                $fatal(1, "cyc %0d: SMEM A slot %0d granted earlier than e+1 (%0d)",
                       cyc, s_idx, a_last_rel_edge[s_idx]);
              end
              a_repl_grants_checked++;
            end
          end else begin
            int j_idx;
            j_idx = int'(trace_o.smem_req_tag.slot_idx);
            if (trace_o.dot_issue_valid
                && (trace_o.dot_issue_slice[5:4] == 2'd3)
                && (int'(trace_o.dot_issue_slice[3:0]) == j_idx)) begin
              $fatal(1, "cyc %0d: SMEM B slot %0d granted on SAME edge as last consuming issue!",
                     cyc, j_idx);
            end
            if (b_last_rel_edge[j_idx] >= 0) begin
              if (cyc < b_last_rel_edge[j_idx] + 1) begin
                $fatal(1, "cyc %0d: SMEM B slot %0d granted earlier than e+1 (%0d)",
                       cyc, j_idx, b_last_rel_edge[j_idx]);
              end
              b_repl_grants_checked++;
            end
          end
        end

        // TMEM A / A-scale / B-scale refill grants
        for (int b = 0; b < TMEM_BANKS; b++) begin
          if (trace_o.tc_a_rd_grant_mask[b] || trace_o.tc_sa_rd_grant_mask[b]) begin
            int s_idx;
            rtag  = vbw_tc_rd_tag_t'(dut.tc_rd_req_tag[b]);
            s_idx = int'(rtag.slot_idx[0]);
            if (trace_o.dot_issue_valid
                && (trace_o.dot_issue_slice[3:0] == 4'd15)
                && (int'(trace_o.dot_issue_slice[4]) == s_idx)) begin
              $fatal(1, "cyc %0d: TMEM A/SA slot %0d granted on SAME edge as last consuming issue!",
                     cyc, s_idx);
            end
            if (a_last_rel_edge[s_idx] >= 0) begin
              if (cyc < a_last_rel_edge[s_idx] + 1) begin
                $fatal(1, "cyc %0d: TMEM A/SA slot %0d granted earlier than e+1 (%0d)",
                       cyc, s_idx, a_last_rel_edge[s_idx]);
              end
              a_repl_grants_checked++;
            end
          end
          if (trace_o.tc_sb_rd_grant_mask[b]) begin
            int j_idx;
            rtag  = vbw_tc_rd_tag_t'(dut.tc_rd_req_tag[b]);
            j_idx = int'(rtag.slot_idx);
            if (trace_o.dot_issue_valid
                && (trace_o.dot_issue_slice[5:4] == 2'd3)
                && (int'(trace_o.dot_issue_slice[3:0]) == j_idx)) begin
              $fatal(1, "cyc %0d: TMEM SB slot %0d granted on SAME edge as last consuming issue!",
                     cyc, j_idx);
            end
            if (b_last_rel_edge[j_idx] >= 0) begin
              if (cyc < b_last_rel_edge[j_idx] + 1) begin
                $fatal(1, "cyc %0d: TMEM SB slot %0d granted earlier than e+1 (%0d)",
                       cyc, j_idx, b_last_rel_edge[j_idx]);
              end
              b_repl_grants_checked++;
            end
          end
        end

        // Update last release edge AFTER checking grants on this edge
        if (trace_o.dot_issue_valid) begin
          if (trace_o.dot_issue_slice[3:0] == 4'd15) begin
            a_last_rel_edge[trace_o.dot_issue_slice[4]] = cyc;
          end
          if (trace_o.dot_issue_slice[5:4] == 2'd3) begin
            b_last_rel_edge[trace_o.dot_issue_slice[3:0]] = cyc;
          end
        end
      end

      // 3) 8-entry D FIFO limit and exact credit conservation
      begin
        bit         head_done_now;
        logic [7:0] grp_grants;
        int         next_credits;

        if (mon_credits != int'(dut.u_d_writeback.credits_q)) begin
          $fatal(1, "cyc %0d: credit mismatch tb=%0d dut=%0d",
                 cyc, mon_credits, dut.u_d_writeback.credits_q);
        end
        if (mon_fifo_occ > D_FIFO_DEPTH) begin
          $fatal(1, "cyc %0d: D FIFO occupancy %0d exceeded %0d", cyc, mon_fifo_occ, D_FIFO_DEPTH);
        end
        if (trace_o.dot_issue_valid && (mon_credits < 1)) begin
          $fatal(1, "cyc %0d: dot issue fired with 0 credits!", cyc);
        end
        if (trace_o.d_enq_valid && (mon_fifo_occ >= D_FIFO_DEPTH)) begin
          $fatal(1, "cyc %0d: D enqueue fired into full 8-entry FIFO!", cyc);
        end

        // Check partial-head bank grant mask and head completion
        head_done_now = 1'b0;
        if (mon_fifo_occ > 0) begin
          if (|trace_o.d_wr_grant_mask) begin
            if ((|trace_o.d_wr_grant_mask[7:0]) && (|trace_o.d_wr_grant_mask[15:8])) begin
              $fatal(1, "cyc %0d: D write granted across both bank groups simultaneously (%04h)",
                     cyc, trace_o.d_wr_grant_mask);
            end
            grp_grants = (|trace_o.d_wr_grant_mask[7:0])
                         ? trace_o.d_wr_grant_mask[7:0]
                         : trace_o.d_wr_grant_mask[15:8];
            if ((grp_grants & ~mon_head_rem) != 8'h00) begin
              $fatal(1, "cyc %0d: D write re-granted already-serviced banks (grant=%02h rem=%02h)",
                     cyc, grp_grants, mon_head_rem);
            end
            mon_head_rem = mon_head_rem & ~grp_grants;
            if (mon_head_rem == 8'h00) begin
              head_done_now = 1'b1;
              mon_head_rem  = 8'hFF;
            end
          end
        end else if (|trace_o.d_wr_grant_mask) begin
          $fatal(1, "cyc %0d: D write granted with empty D FIFO!", cyc);
        end

        if (trace_o.dot_issue_valid) mon_inflight++;
        if (trace_o.d_enq_valid) begin
          mon_inflight--;
          mon_fifo_occ++;
        end
        if (head_done_now) begin
          mon_fifo_occ--;
        end

        next_credits = mon_credits
                       - (trace_o.dot_issue_valid ? 1 : 0)
                       + (head_done_now ? 1 : 0);
        if ((next_credits + mon_inflight + mon_fifo_occ) != D_FIFO_DEPTH) begin
          $fatal(1, "cyc %0d: credit conservation broken cred=%0d inf=%0d occ=%0d",
                 cyc, next_credits, mon_inflight, mon_fifo_occ);
        end
        mon_credits = next_credits;

        // Capture Sub-test C2/C3 exact credit-stall trace (edges 0..20)
        if (c_table_active) begin
          if (trace_o.dot_issue_valid) begin
            if (c_table_e0 < 0) c_table_e0 = cyc;
            if (c_table_iss_cnt < 64) begin
              c_table_iss_tags[c_table_iss_cnt] = int'(trace_o.dot_issue_slice);
            end
            c_table_iss_cnt++;
          end
          if (trace_o.d_enq_valid) begin
            if (c_table_enq_cnt < 64) begin
              c_table_enq_tags[c_table_enq_cnt] = int'(trace_o.d_enq_slice);
            end
            c_table_enq_cnt++;
          end
          for (int b = 0; b < TMEM_BANKS; b++) begin
            if (trace_o.d_wr_grant_mask[b]) c_table_wr_word_cnt++;
          end
          if ((c_table_e0 >= 0) && ((cyc - c_table_e0) <= 20)) begin
            int rel;
            rel = cyc - c_table_e0;
            c_table_iss_vld[rel]    = trace_o.dot_issue_valid;
            c_table_iss_slice[rel]  = int'(trace_o.dot_issue_slice);
            c_table_enq_vld[rel]    = trace_o.d_enq_valid;
            c_table_enq_slice[rel]  = int'(trace_o.d_enq_slice);
            c_table_wr_mask[rel]    = trace_o.d_wr_grant_mask;
            c_table_cred_after[rel] = mon_credits;
            c_table_no_cred[rel]    = dut.stall_no_d_credit;
          end
        end
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Helper tasks for SMEM loading, window transfers (port 0 / port 1), MMA
  // ---------------------------------------------------------------------------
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

  task automatic win_store_p0(input int base_col);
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
        win_st_beat_data[0][r] = tmp_st_buf[r][beat];
      end
      do @(posedge clk); while (!win_st_beat_ready[0]);
      @(negedge clk);
    end
    win_st_beat_valid[0] = 1'b0;
    win_st_done_ready[0] = 1'b1;
    do @(posedge clk); while (!win_st_done_valid[0]);
    status = win_st_done_status[0];
    if (status != 32'd0) $fatal(1, "win_store_p0(%0d) failed status=%08h", base_col, status);
    @(negedge clk);
    win_st_done_ready[0] = 1'b0;
  endtask

  task automatic win_load_p0(input int base_col);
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
        p0_ld_buf[r][beat] = win_ld_beat_data[0][r];
      end
    end
    @(negedge clk);
    win_ld_beat_ready[0] = 1'b0;
  endtask

  task automatic preload_fp4_tmem_a_cmd(
    input int a_col,
    input int sa_col,
    input int sb_col,
    input int d_col
  );
    // Load TMEM A [a_col..a_col+7]
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int w = 0; w < 8; w++) tmp_st_buf[r][w] = fp4_ta[r*8 + w];
      for (int w = 8; w < 16; w++) tmp_st_buf[r][w] = 32'h1111_0000 | (32'(r) << 8) | 32'(w);
    end
    win_store_p0(a_col);

    // Load scales at [sa_col] and [sb_col, sb_col+1] (both inside [sa_col..sa_col+15])
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int c = 0; c < 16; c++) tmp_st_buf[r][c] = 32'h2222_0000 | (32'(r) << 8) | 32'(c);
      tmp_st_buf[r][0] = fp4_tsa[r];
      tmp_st_buf[r][sb_col - sa_col]     = fp4_tsb[r];
      tmp_st_buf[r][sb_col - sa_col + 1] = fp4_tsb[32 + r];
    end
    win_store_p0(sa_col);

    // Load old C at [d_col..d_col+63]
    for (int blk = 0; blk < 4; blk++) begin
      for (int r = 0; r < TMEM_ROWS; r++) begin
        for (int c = 0; c < 16; c++) tmp_st_buf[r][c] = fp4_tc[r*64 + blk*16 + c];
      end
      win_store_p0(d_col + blk*16);
    end
  endtask

  task automatic verify_tile_d(
    input string       label,
    input int          d_col,
    input logic [31:0] exp_d [0:2047]
  );
    int mismatches;
    mismatches = 0;
    for (int blk = 0; blk < 4; blk++) begin
      win_load_p0(d_col + blk*16);
      for (int r = 0; r < TMEM_ROWS; r++) begin
        for (int c = 0; c < 16; c++) begin
          if (p0_ld_buf[r][c] !== exp_d[r*64 + blk*16 + c]) begin
            if (mismatches < 8) begin
              $display("ERROR [%s] D[%0d][%0d]: got=%08h exp=%08h",
                       label, r, blk*16 + c, p0_ld_buf[r][c], exp_d[r*64 + blk*16 + c]);
            end
            mismatches++;
          end
        end
      end
    end
    if (mismatches != 0) $fatal(1, "[%s] %0d FP32 D mismatches", label, mismatches);
  endtask

  task automatic launch_mma(
    input logic [31:0] a_arg,
    input logic [31:0] b_arg,
    input logic [31:0] d_arg,
    input logic [31:0] flags_arg,
    input logic [31:0] sa_arg,
    input logic [31:0] sb_arg,
    input logic [7:0]  bar_arg
  );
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
    do @(posedge clk); while (!cmd_req_ready);
    if (cmd_rsp_status !== 32'd0) $fatal(1, "launch_mma rejected status=%08h", cmd_rsp_status);
    @(negedge clk);
    cmd_req_valid = 1'b0;
  endtask

  task automatic wait_bar(input logic [7:0] exp_bar);
    int timeout;
    timeout = 0;
    while (1) begin
      @(posedge clk);
      if (trace_o.bar_ev_fire) begin
        if (bar_ev_addr !== exp_bar) begin
          $fatal(1, "wait_bar: got %02h exp %02h", bar_ev_addr, exp_bar);
        end
        break;
      end
      timeout++;
      if (timeout > 4000) $fatal(1, "wait_bar(%02h) timeout", exp_bar);
    end
  endtask

  task automatic clear_perf();
    @(negedge clk);
    perf_clear_i = 1'b1;
    @(posedge clk);
    @(negedge clk);
    perf_clear_i = 1'b0;
  endtask

  // Synchronization counter/flag for Sub-test A same-word collision
  int w1_iter_trig;
  bit w0_hit_blk0_rdy;

  // Local FSM states for Sub-test 3A single-thread arbitration loop
  localparam int P1_ST_REQ  = 0;
  localparam int P1_ST_BEAT = 1;
  localparam int P1_ST_DONE = 2;
  localparam int P1_LD_REQ  = 3;
  localparam int P1_LD_BEAT = 4;
  localparam int P1_DONE    = 5;

  localparam int P0_LD_WAIT = 0;
  localparam int P0_LD_REQ  = 1;
  localparam int P0_LD_BEAT = 2;
  localparam int P0_ST_WAIT = 3;
  localparam int P0_ST_REQ  = 4;
  localparam int P0_ST_BEAT = 5;
  localparam int P0_ST_DONE = 6;
  localparam int P0_DONE    = 7;

  task automatic run_test_3a();
    bit bar_done;
    bit p1_done;
    bit p0_done;
    int p1_state;
    int p1_iter;
    int p1_beat;
    int p0_state;
    int p0_iter;
    int p0_beat;
    int timeout_cyc;

    // =========================================================================
    // Sub-test A: Two-warp unaligned window + MXFP4 TMEM A accumulate contention
    // Warp 1 writes base=2 (cols 2..17 -> cells 0..1 of word 4) while
    // Warp 0 reads  base=18 (cols 18..33 -> cells 2..3 of word 4) — disjoint
    // cells of the EXACT SAME bank word (word 4 = cols 16..19)!
    // =========================================================================
    $display("=== Test 3A: Two-warp unaligned same-word windows + MXFP4 TMEM A MMA ===");
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int c = 0; c < 48; c++) begin
        orig_win_area[r][c] = 32'hD000_0000 | (32'(r) << 12) | 32'(c);
      end
      for (int j = 0; j < 16; j++) begin
        w1_store_pat[r][j] = 32'h5100_0000 | (32'(r) << 12) | 32'(j);
        w0_store_pat[r][j] = 32'h5000_0000 | (32'(r) << 12) | 32'(j);
      end
    end
    for (int blk = 0; blk < 3; blk++) begin
      for (int r = 0; r < TMEM_ROWS; r++) begin
        for (int c = 0; c < 16; c++) tmp_st_buf[r][c] = orig_win_area[r][blk*16 + c];
      end
      win_store_p0(blk * 16);
    end

    load_smem_b(0, fp4_tb);
    preload_fp4_tmem_a_cmd(64, 80, 81, 128);
    clear_perf();
    same_word_defer_events = 0;
    w1_iter_trig           = 0;
    w0_hit_blk0_rdy        = 1'b0;

    launch_mma(32'd64, 32'd0, 32'd128, 32'b10011, 32'd80, 32'd81, 8'h31);

    bar_done    = 1'b0;
    p1_done     = 1'b0;
    p0_done     = 1'b0;
    p1_state    = P1_ST_REQ;
    p1_iter     = 0;
    p1_beat     = 0;
    p0_state    = P0_LD_WAIT;
    p0_iter     = 0;
    p0_beat     = 0;
    timeout_cyc = 0;

    while (!(bar_done && p1_done && p0_done)) begin
      @(negedge clk);

      // MMA barrier watcher drive
      bar_ev_ready = !bar_done;

      // Port 1 (Warp 1) drive
      win_req_valid[1]        = 1'b0;
      win_req_is_store[1]     = 1'b0;
      win_req_tmask[1]        = 32'd0;
      win_req_base[1]         = 32'd0;
      win_req_base_uniform[1] = 1'b0;
      win_st_beat_valid[1]    = 1'b0;
      win_st_beat_data[1]     = '0;
      win_st_done_ready[1]    = 1'b0;
      win_ld_beat_ready[1]    = 1'b0;

      case (p1_state)
        P1_ST_REQ: begin
          win_req_valid[1]        = 1'b1;
          win_req_is_store[1]     = 1'b1;
          win_req_tmask[1]        = 32'hFFFF_FFFF;
          win_req_base[1]         = 32'd2;
          win_req_base_uniform[1] = 1'b1;
        end
        P1_ST_BEAT: begin
          win_st_beat_valid[1] = 1'b1;
          for (int r = 0; r < TMEM_ROWS; r++) begin
            win_st_beat_data[1][r] = w1_store_pat[r][p1_beat] ^ (32'(p1_iter) << 20);
          end
        end
        P1_ST_DONE: begin
          win_st_done_ready[1] = 1'b1;
        end
        P1_LD_REQ: begin
          win_req_valid[1]        = 1'b1;
          win_req_is_store[1]     = 1'b0;
          win_req_tmask[1]        = 32'hFFFF_FFFF;
          win_req_base[1]         = 32'd2;
          win_req_base_uniform[1] = 1'b1;
          win_ld_beat_ready[1]    = 1'b1;
        end
        P1_LD_BEAT: begin
          win_ld_beat_ready[1] = 1'b1;
        end
        default: begin
          // P1_DONE: keep Port 1 idle
        end
      endcase

      // Port 0 (Warp 0) drive & trigger transitions
      if ((p0_state == P0_LD_WAIT) && (w1_iter_trig > p0_iter)) begin
        p0_state = P0_LD_REQ;
      end else if ((p0_state == P0_ST_WAIT) && w0_hit_blk0_rdy) begin
        p0_state = P0_ST_REQ;
      end

      win_req_valid[0]        = 1'b0;
      win_req_is_store[0]     = 1'b0;
      win_req_tmask[0]        = 32'd0;
      win_req_base[0]         = 32'd0;
      win_req_base_uniform[0] = 1'b0;
      win_st_beat_valid[0]    = 1'b0;
      win_st_beat_data[0]     = '0;
      win_st_done_ready[0]    = 1'b0;
      win_ld_beat_ready[0]    = 1'b0;

      case (p0_state)
        P0_LD_REQ: begin
          win_req_valid[0]        = 1'b1;
          win_req_is_store[0]     = 1'b0;
          win_req_tmask[0]        = 32'hFFFF_FFFF;
          win_req_base[0]         = 32'd18;
          win_req_base_uniform[0] = 1'b1;
          win_ld_beat_ready[0]    = 1'b1;
        end
        P0_LD_BEAT: begin
          win_ld_beat_ready[0] = 1'b1;
        end
        P0_ST_REQ: begin
          win_req_valid[0]        = 1'b1;
          win_req_is_store[0]     = 1'b1;
          win_req_tmask[0]        = 32'hFFFF_FFFF;
          win_req_base[0]         = 32'd18;
          win_req_base_uniform[0] = 1'b1;
        end
        P0_ST_BEAT: begin
          win_st_beat_valid[0] = 1'b1;
          for (int r = 0; r < TMEM_ROWS; r++) begin
            win_st_beat_data[0][r] = w0_store_pat[r][p0_beat];
          end
        end
        P0_ST_DONE: begin
          win_st_done_ready[0] = 1'b1;
        end
        default: begin
          // P0_LD_WAIT, P0_ST_WAIT, P0_DONE: keep Port 0 idle
        end
      endcase

      @(posedge clk);
      timeout_cyc++;
      if (timeout_cyc > 8000) begin
        $fatal(1, "Test 3A timeout (bar_done=%0b p1_done=%0b p0_done=%0b p1_state=%0d p0_state=%0d)",
               bar_done, p1_done, p0_done, p1_state, p0_state);
      end

      // MMA barrier watcher sample
      if (!bar_done && bar_ev_valid && (bar_ev_addr == 8'h31)) begin
        bar_done = 1'b1;
      end else if (!bar_done && bar_ev_valid) begin
        $fatal(1, "Test 3A: got bar %02h exp 31", bar_ev_addr);
      end

      // Port 1 (Warp 1) sample & state update
      case (p1_state)
        P1_ST_REQ: begin
          if (win_req_ready[1]) begin
            p1_beat  = 0;
            p1_state = P1_ST_BEAT;
          end
        end
        P1_ST_BEAT: begin
          if (win_st_beat_ready[1]) begin
            // Beat 14 is col 16 (first cell of word 4); trigger Warp 0 load at base=18
            if (p1_beat == 14) w1_iter_trig = p1_iter + 1;
            if (p1_beat == 15) begin
              p1_state = P1_ST_DONE;
            end else begin
              p1_beat++;
            end
          end
        end
        P1_ST_DONE: begin
          if (win_st_done_valid[1]) begin
            if (win_st_done_status[1] !== 32'd0) begin
              $fatal(1, "Test 3A: Warp 1 store failed status=%08h", win_st_done_status[1]);
            end
            if (p1_iter < 2) begin
              p1_iter++;
              p1_state = P1_ST_REQ;
            end else begin
              p1_state = P1_LD_REQ;
            end
          end
        end
        P1_LD_REQ: begin
          if (win_req_ready[1]) begin
            p1_beat  = 0;
            p1_state = P1_LD_BEAT;
          end
        end
        P1_LD_BEAT: begin
          if (win_ld_beat_valid[1]) begin
            for (int r = 0; r < TMEM_ROWS; r++) begin
              p1_ld_buf[r][p1_beat] = win_ld_beat_data[1][r];
            end
            if (p1_beat == 12) w0_hit_blk0_rdy = 1'b1;
            if (p1_beat == 15) begin
              p1_state = P1_DONE;
              p1_done  = 1'b1;
            end else begin
              p1_beat++;
            end
          end
        end
        default: begin
          // P1_DONE
        end
      endcase

      // Port 0 (Warp 0) sample & state update
      case (p0_state)
        P0_LD_REQ: begin
          if (win_req_ready[0]) begin
            p0_beat  = 0;
            p0_state = P0_LD_BEAT;
          end
        end
        P0_LD_BEAT: begin
          if (win_ld_beat_valid[0]) begin
            for (int r = 0; r < TMEM_ROWS; r++) begin
              if (win_ld_beat_data[0][r] !== orig_win_area[r][18 + p0_beat]) begin
                $fatal(1, "Test 3A iter %0d: Warp 0 load[%0d][col=%0d] got=%08h exp=%08h",
                       p0_iter, r, 18 + p0_beat, win_ld_beat_data[0][r], orig_win_area[r][18 + p0_beat]);
              end
            end
            if (p0_beat == 15) begin
              if (p0_iter < 2) begin
                p0_iter++;
                p0_state = P0_LD_WAIT;
              end else begin
                p0_state = P0_ST_WAIT;
              end
            end else begin
              p0_beat++;
            end
          end
        end
        P0_ST_REQ: begin
          if (win_req_ready[0]) begin
            p0_beat  = 0;
            p0_state = P0_ST_BEAT;
          end
        end
        P0_ST_BEAT: begin
          if (win_st_beat_ready[0]) begin
            if (p0_beat == 15) begin
              p0_state = P0_ST_DONE;
            end else begin
              p0_beat++;
            end
          end
        end
        P0_ST_DONE: begin
          if (win_st_done_valid[0]) begin
            if (win_st_done_status[0] !== 32'd0) begin
              $fatal(1, "Test 3A: Warp 0 store failed status=%08h", win_st_done_status[0]);
            end
            p0_state = P0_DONE;
            p0_done  = 1'b1;
          end
        end
        default: begin
          // P0_LD_WAIT, P0_ST_WAIT, P0_DONE
        end
      endcase
    end
    @(negedge clk);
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

    if (perf_o.dot_issue_beats != 32'd64) begin
      $fatal(1, "Test 3A: expected 64 MMA beats, got %0d", perf_o.dot_issue_beats);
    end
    if (perf_o.tmem_rw_same_word_defers == 32'd0 || same_word_defer_events == 0) begin
      $fatal(1, "Test 3A: same-word deferral was NOT exercised (defers=%0d)",
             perf_o.tmem_rw_same_word_defers);
    end

    // Verify Warp 1's load of cols 2..17 matched iter=2 written data
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int beat = 0; beat < 16; beat++) begin
        logic [31:0] exp_w1;
        exp_w1 = w1_store_pat[r][beat] ^ (32'd2 << 20);
        if (p1_ld_buf[r][beat] !== exp_w1) begin
          $fatal(1, "Test 3A: Warp 1 load[%0d][%0d] got=%08h exp=%08h",
                 r, beat, p1_ld_buf[r][beat], exp_w1);
        end
      end
    end

    // Read back full cols 0..47 and check untouched neighbor cells + both warp ranges
    for (int blk = 0; blk < 3; blk++) begin
      win_load_p0(blk * 16);
      for (int r = 0; r < TMEM_ROWS; r++) begin
        for (int c = 0; c < 16; c++) begin
          int col;
          logic [31:0] exp_cell;
          col = blk * 16 + c;
          if (col >= 2 && col <= 17)       exp_cell = w1_store_pat[r][col - 2] ^ (32'd2 << 20);
          else if (col >= 18 && col <= 33) exp_cell = w0_store_pat[r][col - 18];
          else                             exp_cell = orig_win_area[r][col];
          if (p0_ld_buf[r][c] !== exp_cell) begin
            $fatal(1, "Test 3A post-check TMEM[%0d][%0d]: got=%08h exp=%08h",
                   r, col, p0_ld_buf[r][c], exp_cell);
          end
        end
      end
    end
    verify_tile_d("Test 3A MXFP4_TMEM_A_ACC", 128, fp4_td_acc);
    $display("  PASS Test 3A: same_word_defers=%0d (%0d cycles) win_rd=%0d win_wr=%0d",
             perf_o.tmem_rw_same_word_defers, same_word_defer_events,
             perf_o.tmem_rd_grants_win, perf_o.tmem_wr_grants_win);
  endtask

  task automatic run_test_3b();
    // =========================================================================
    // Sub-test B: Independent stalls on read returns, writes, and ACKs
    // =========================================================================
    $display("=== Test 3B: Independent stalls on read returns, writes, and ACKs ===");

    // B1: Read-return stalls ONLY (MXFP4 TMEM A accumulate)
    preload_fp4_tmem_a_cmd(64, 80, 81, 128);
    clear_perf();
    launch_mma(32'd64, 32'd0, 32'd128, 32'b10011, 32'd80, 32'd81, 8'h32);
    begin
      int s_cyc;
      s_cyc = 0;
      while (1) begin
        @(negedge clk);
        case (s_cyc % 5)
          0:       test_tmem_rd_rsp_stall_i = 16'h00FF;
          1:       test_tmem_rd_rsp_stall_i = 16'hFF00;
          2:       test_tmem_rd_rsp_stall_i = 16'h55AA;
          3:       test_tmem_rd_rsp_stall_i = 16'hFFFF;
          default: test_tmem_rd_rsp_stall_i = 16'h0000;
        endcase
        @(posedge clk);
        s_cyc++;
        if (trace_o.bar_ev_fire) begin
          if (bar_ev_addr !== 8'h32) $fatal(1, "Test 3B1: wrong bar %02h", bar_ev_addr);
          break;
        end
        if (s_cyc > 4000) $fatal(1, "Test 3B1 timeout");
      end
      @(negedge clk);
      test_tmem_rd_rsp_stall_i = 16'h0000;
    end
    verify_tile_d("Test 3B1 rd_rsp_stall", 128, fp4_td_acc);
    $display("  PASS Test 3B1 (rd_rsp_stall): active_cyc=%0d beats=%0d",
             perf_o.active_cycles, perf_o.dot_issue_beats);

    // B2: Write stalls ONLY (BF16 SMEM A accumulate)
    load_smem_a(0, bf16_a);
    load_smem_b(1024, bf16_b);
    for (int blk = 0; blk < 4; blk++) begin
      for (int r = 0; r < TMEM_ROWS; r++)
        for (int c = 0; c < 16; c++) tmp_st_buf[r][c] = bf16_c[r*64 + blk*16 + c];
      win_store_p0(192 + blk*16);
    end
    clear_perf();
    launch_mma(32'd0, 32'd1024, 32'd192, 32'b00010, 32'd0, 32'd0, 8'h33);
    begin
      int s_cyc;
      s_cyc = 0;
      while (1) begin
        @(negedge clk);
        case (s_cyc % 4)
          0:       test_tmem_wr_stall_i = 16'h0F0F;
          1:       test_tmem_wr_stall_i = 16'hF0F0;
          2:       test_tmem_wr_stall_i = 16'hFFFF;
          default: test_tmem_wr_stall_i = 16'h0000;
        endcase
        @(posedge clk);
        s_cyc++;
        if (trace_o.bar_ev_fire) begin
          if (bar_ev_addr !== 8'h33) $fatal(1, "Test 3B2: wrong bar %02h", bar_ev_addr);
          break;
        end
        if (s_cyc > 4000) $fatal(1, "Test 3B2 timeout");
      end
      @(negedge clk);
      test_tmem_wr_stall_i = 16'h0000;
    end
    verify_tile_d("Test 3B2 wr_stall", 192, bf16_d_acc);
    $display("  PASS Test 3B2 (wr_stall): active_cyc=%0d no_d_credit=%0d",
             perf_o.active_cycles, perf_o.stall_no_d_credit);

    // B3: Write-ACK stalls ONLY (MXFP4 TMEM A accumulate)
    load_smem_b(0, fp4_tb);
    preload_fp4_tmem_a_cmd(64, 80, 81, 128);
    clear_perf();
    launch_mma(32'd64, 32'd0, 32'd128, 32'b10011, 32'd80, 32'd81, 8'h34);
    begin
      int s_cyc;
      s_cyc = 0;
      while (1) begin
        @(negedge clk);
        if ((s_cyc % 10) < 6)      test_tmem_wr_ack_stall_i = 16'h00FF;
        else if ((s_cyc % 10) < 8) test_tmem_wr_ack_stall_i = 16'hFF00;
        else                       test_tmem_wr_ack_stall_i = 16'h0000;
        @(posedge clk);
        s_cyc++;
        if (trace_o.bar_ev_fire) begin
          if (bar_ev_addr !== 8'h34) $fatal(1, "Test 3B3: wrong bar %02h", bar_ev_addr);
          break;
        end
        if (s_cyc > 4000) $fatal(1, "Test 3B3 timeout");
      end
      @(negedge clk);
      test_tmem_wr_ack_stall_i = 16'h0000;
    end
    verify_tile_d("Test 3B3 wr_ack_stall", 128, fp4_td_acc);
    $display("  PASS Test 3B3 (wr_ack_stall): active_cyc=%0d beats=%0d",
             perf_o.active_cycles, perf_o.dot_issue_beats);
  endtask

  task automatic run_test_3c();
    // =========================================================================
    // Sub-test C1: Rolling A/B/scale release timing across back-to-back MXFP4
    // =========================================================================
    $display("=== Test 3C1: Rolling A/B/scale release timing (>= e+1) ===");
    load_smem_a(0, fp4_a);
    load_smem_b(1024, fp4_b);
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int c = 0; c < 16; c++) tmp_st_buf[r][c] = 32'd0;
      tmp_st_buf[r][0] = fp4_sa[r];
      tmp_st_buf[r][1] = fp4_sb[r];
      tmp_st_buf[r][2] = fp4_sb[32 + r];
    end
    win_store_p0(300);

    a_repl_grants_checked = 0;
    b_repl_grants_checked = 0;
    launch_mma(32'd0, 32'd1024, 32'd0,  32'b00001, 32'd300, 32'd301, 8'h40);
    // Accept younger MXFP4 command immediately so every slot refills at earliest legal e+1
    launch_mma(32'd0, 32'd1024, 32'd64, 32'b00001, 32'd300, 32'd301, 8'h41);
    wait_bar(8'h40);
    wait_bar(8'h41);
    verify_tile_d("Test 3C1 fp4_smem_Y", 64, fp4_d_ovw);

    // Also run back-to-back MXFP4 TMEM A commands
    load_smem_b(0, fp4_tb);
    preload_fp4_tmem_a_cmd(64, 80, 81, 128);
    preload_fp4_tmem_a_cmd(64, 80, 81, 192);
    launch_mma(32'd64, 32'd0, 32'd128, 32'b10011, 32'd80, 32'd81, 8'h42);
    launch_mma(32'd64, 32'd0, 32'd192, 32'b10011, 32'd80, 32'd81, 8'h43);
    wait_bar(8'h42);
    wait_bar(8'h43);
    @(negedge clk);

    if (a_repl_grants_checked == 0 || b_repl_grants_checked < 16) begin
      $fatal(1, "Test 3C1: insufficient replacement checks a=%0d b=%0d",
             a_repl_grants_checked, b_repl_grants_checked);
    end
    verify_tile_d("Test 3C1 fp4_tmem_Y", 192, fp4_td_acc);
    $display("  PASS Test 3C1: checked %0d A/SA and %0d B/SB rolling refill grants >= e+1",
             a_repl_grants_checked, b_repl_grants_checked);

    // =========================================================================
    // Sub-test C2: EXACT proposal.md Section 2.6 credit-stall table (edges 0..17)
    // =========================================================================
    $display("=== Test 3C2: Exact Section 2.6 credit-stall table (edges 0..17) ===");
    load_smem_a(0, bf16_a);
    load_smem_b(1024, bf16_b);
    clear_perf();

    c_table_e0          = -1;
    c_table_iss_cnt     = 0;
    c_table_enq_cnt     = 0;
    c_table_wr_word_cnt = 0;
    c_table_active      = 1'b1;

    // Withhold all D writes from before edge 0 through edge 10
    @(negedge clk);
    test_tmem_wr_stall_i = 16'hFFFF;
    launch_mma(32'd0, 32'd1024, 32'd0, 32'b00000, 32'd0, 32'd0, 8'h44);

    // Wait until negedge right before relative edge 11, then release writes for edge 11
    do @(negedge clk); while (c_table_e0 < 0 || (cyc - c_table_e0) < 11);
    test_tmem_wr_stall_i = 16'h0000;

    wait_bar(8'h44);
    @(negedge clk);
    c_table_active = 1'b0;

    // Verify EVERY SINGLE ROW of the Section 2.6 table!
    // Edges 0..4: Issue 0..4, no enqueue, no writes, credits after edge 4 == 3
    for (int e = 0; e <= 4; e++) begin
      if (!c_table_iss_vld[e] || c_table_iss_slice[e] != e ||
          c_table_enq_vld[e] || c_table_wr_mask[e] != 16'h0000 ||
          c_table_cred_after[e] != (7 - e)) begin
        $fatal(1, "Test 3C2 edge %0d mismatch: iss=%b(%0d) enq=%b wr=%04h cred=%0d",
               e, c_table_iss_vld[e], c_table_iss_slice[e],
               c_table_enq_vld[e], c_table_wr_mask[e], c_table_cred_after[e]);
      end
    end
    // Edges 5..7: Issue 5..7, enqueue 0..2, no writes, credits drop 2->1->0
    for (int e = 5; e <= 7; e++) begin
      if (!c_table_iss_vld[e] || c_table_iss_slice[e] != e ||
          !c_table_enq_vld[e] || c_table_enq_slice[e] != (e - 5) ||
          c_table_wr_mask[e] != 16'h0000 || c_table_cred_after[e] != (7 - e)) begin
        $fatal(1, "Test 3C2 edge %0d mismatch: iss=%b(%0d) enq=%b(%0d) wr=%04h cred=%0d",
               e, c_table_iss_vld[e], c_table_iss_slice[e],
               c_table_enq_vld[e], c_table_enq_slice[e],
               c_table_wr_mask[e], c_table_cred_after[e]);
      end
    end
    // Edges 8..10: No credit -> no issue, enqueue 3..5, no writes, credits == 0
    for (int e = 8; e <= 10; e++) begin
      if (c_table_iss_vld[e] || !c_table_no_cred[e] ||
          !c_table_enq_vld[e] || c_table_enq_slice[e] != (e - 5) ||
          c_table_wr_mask[e] != 16'h0000 || c_table_cred_after[e] != 0) begin
        $fatal(1, "Test 3C2 edge %0d mismatch: iss=%b no_cred=%b enq=%b(%0d) wr=%04h cred=%0d",
               e, c_table_iss_vld[e], c_table_no_cred[e],
               c_table_enq_vld[e], c_table_enq_slice[e],
               c_table_wr_mask[e], c_table_cred_after[e]);
      end
    end
    // Edge 11: Grant all 8 writes of slice 0 (group 0 = 00FF), enqueue 6, NO issue, credits -> 1
    if (c_table_iss_vld[11] || !c_table_no_cred[11] ||
        !c_table_enq_vld[11] || c_table_enq_slice[11] != 6 ||
        c_table_wr_mask[11] != 16'h00FF || c_table_cred_after[11] != 1) begin
      $fatal(1, "Test 3C2 edge 11 mismatch: iss=%b enq=%b(%0d) wr=%04h cred=%0d",
             c_table_iss_vld[11], c_table_enq_vld[11], c_table_enq_slice[11],
             c_table_wr_mask[11], c_table_cred_after[11]);
    end
    // Edge 12: Issue 8 with slice 0's credit, grant slice 1 (group 1 = FF00), enqueue 7, credits == 1
    if (!c_table_iss_vld[12] || c_table_iss_slice[12] != 8 ||
        !c_table_enq_vld[12] || c_table_enq_slice[12] != 7 ||
        c_table_wr_mask[12] != 16'hFF00 || c_table_cred_after[12] != 1) begin
      $fatal(1, "Test 3C2 edge 12 mismatch: iss=%b(%0d) enq=%b(%0d) wr=%04h cred=%0d",
             c_table_iss_vld[12], c_table_iss_slice[12],
             c_table_enq_vld[12], c_table_enq_slice[12],
             c_table_wr_mask[12], c_table_cred_after[12]);
    end
    // Edges 13..16: Issue 9..12, grant slices 2..5 (alternating 00FF / FF00), no enqueue, credits == 1
    for (int e = 13; e <= 16; e++) begin
      logic [15:0] exp_mask;
      exp_mask = ((e - 11) % 2 == 0) ? 16'h00FF : 16'hFF00;
      if (!c_table_iss_vld[e] || c_table_iss_slice[e] != (e - 4) ||
          c_table_enq_vld[e] || c_table_wr_mask[e] != exp_mask ||
          c_table_cred_after[e] != 1) begin
        $fatal(1, "Test 3C2 edge %0d mismatch: iss=%b(%0d) enq=%b wr=%04h cred=%0d",
               e, c_table_iss_vld[e], c_table_iss_slice[e],
               c_table_enq_vld[e], c_table_wr_mask[e], c_table_cred_after[e]);
      end
    end
    // Edge 17: Issue 13, grant slice 6 (00FF), enqueue slice 8, credits == 1
    if (!c_table_iss_vld[17] || c_table_iss_slice[17] != 13 ||
        !c_table_enq_vld[17] || c_table_enq_slice[17] != 8 ||
        c_table_wr_mask[17] != 16'h00FF || c_table_cred_after[17] != 1) begin
      $fatal(1, "Test 3C2 edge 17 mismatch: iss=%b(%0d) enq=%b(%0d) wr=%04h cred=%0d",
             c_table_iss_vld[17], c_table_iss_slice[17],
             c_table_enq_vld[17], c_table_enq_slice[17],
             c_table_wr_mask[17], c_table_cred_after[17]);
    end

    // Verify tag sequence equality and 1x word grant per required write
    if (c_table_iss_cnt != 64 || c_table_enq_cnt != 64 || c_table_wr_word_cnt != 512) begin
      $fatal(1, "Test 3C2 counts mismatch iss=%0d enq=%0d wr_words=%0d",
             c_table_iss_cnt, c_table_enq_cnt, c_table_wr_word_cnt);
    end
    for (int i = 0; i < 64; i++) begin
      if (c_table_iss_tags[i] != i || c_table_enq_tags[i] != i) begin
        $fatal(1, "Test 3C2 tag sequence mismatch at %0d: iss=%0d enq=%0d",
               i, c_table_iss_tags[i], c_table_enq_tags[i]);
      end
    end
    verify_tile_d("Test 3C2 credit_stall", 0, bf16_d_ovw);
    $display("  PASS Test 3C2: exact Section 2.6 edges 0..17 verified (4 stall edges 8..11)");

    // =========================================================================
    // Sub-test C3: Partial-head bank write retry (4 of 8 banks on edge 11)
    // =========================================================================
    $display("=== Test 3C3: Partial-head retry delays credit return & slice 8 by 1 edge ===");
    clear_perf();
    c_table_e0          = -1;
    c_table_iss_cnt     = 0;
    c_table_enq_cnt     = 0;
    c_table_wr_word_cnt = 0;
    c_table_active      = 1'b1;

    @(negedge clk);
    test_tmem_wr_stall_i = 16'hFFFF;
    launch_mma(32'd0, 32'd1024, 32'd0, 32'b00000, 32'd0, 32'd0, 8'h45);

    // On edge 11, allow ONLY banks 0..3 (stall banks 4..7 with 16'h00F0)
    do @(negedge clk); while (c_table_e0 < 0 || (cyc - c_table_e0) < 11);
    test_tmem_wr_stall_i = 16'h00F0;

    // On edge 12, release remaining banks 4..7
    do @(negedge clk); while ((cyc - c_table_e0) < 12);
    test_tmem_wr_stall_i = 16'h0000;

    wait_bar(8'h45);
    @(negedge clk);
    c_table_active = 1'b0;

    // Edge 11: partial grant 000F, credit stays 0, no issue
    if (c_table_iss_vld[11] || c_table_wr_mask[11] != 16'h000F || c_table_cred_after[11] != 0) begin
      $fatal(1, "Test 3C3 edge 11 mismatch: iss=%b wr=%04h cred=%0d",
             c_table_iss_vld[11], c_table_wr_mask[11], c_table_cred_after[11]);
    end
    // Edge 12: retry ONLY outstanding banks 00F0, STILL no issue, credit becomes 1
    if (c_table_iss_vld[12] || c_table_wr_mask[12] != 16'h00F0 || c_table_cred_after[12] != 1) begin
      $fatal(1, "Test 3C3 edge 12 mismatch: iss=%b wr=%04h cred=%0d",
             c_table_iss_vld[12], c_table_wr_mask[12], c_table_cred_after[12]);
    end
    // Edge 13: slice 8 issues (delayed by EXACTLY 1 edge), slice 1 grants all 8 banks FF00
    if (!c_table_iss_vld[13] || c_table_iss_slice[13] != 8 ||
        c_table_wr_mask[13] != 16'hFF00 || c_table_cred_after[13] != 1) begin
      $fatal(1, "Test 3C3 edge 13 mismatch: iss=%b(%0d) wr=%04h cred=%0d",
             c_table_iss_vld[13], c_table_iss_slice[13],
             c_table_wr_mask[13], c_table_cred_after[13]);
    end
    if (c_table_wr_word_cnt != 512) begin
      $fatal(1, "Test 3C3 expected exactly 512 total D word grants, got %0d", c_table_wr_word_cnt);
    end
    verify_tile_d("Test 3C3 partial_head_retry", 0, bf16_d_ovw);
    $display("  PASS Test 3C3: partial head (000F @ e11, 00F0 @ e12, slice 8 @ e13) verified");
  endtask

  initial begin
    string vec_dir;
    vec_dir = "vectors";
    void'($value$plusargs("VEC_DIR=%s", vec_dir));

    $readmemh({vec_dir, "/t2_bf16_a.hex"},     bf16_a);
    $readmemh({vec_dir, "/t2_bf16_b.hex"},     bf16_b);
    $readmemh({vec_dir, "/t2_bf16_c.hex"},     bf16_c);
    $readmemh({vec_dir, "/t2_bf16_d_ovw.hex"}, bf16_d_ovw);
    $readmemh({vec_dir, "/t2_bf16_d_acc.hex"}, bf16_d_acc);

    $readmemh({vec_dir, "/t2_fp4_a.hex"},      fp4_a);
    $readmemh({vec_dir, "/t2_fp4_b.hex"},      fp4_b);
    $readmemh({vec_dir, "/t2_fp4_sa.hex"},     fp4_sa);
    $readmemh({vec_dir, "/t2_fp4_sb.hex"},     fp4_sb);
    $readmemh({vec_dir, "/t2_fp4_d_ovw.hex"},  fp4_d_ovw);

    $readmemh({vec_dir, "/t2_fp4_ta.hex"},     fp4_ta);
    $readmemh({vec_dir, "/t2_fp4_tb.hex"},     fp4_tb);
    $readmemh({vec_dir, "/t2_fp4_tsa.hex"},    fp4_tsa);
    $readmemh({vec_dir, "/t2_fp4_tsb.hex"},    fp4_tsb);
    $readmemh({vec_dir, "/t2_fp4_tc.hex"},     fp4_tc);
    $readmemh({vec_dir, "/t2_fp4_td_acc.hex"}, fp4_td_acc);

    for (int i = 0; i < SMEM_LINES; i++) smem_mem[i] = '0;

    // Reset & initialize
    rst_n                    = 1'b0;
    cmd_req_valid            = 1'b0;
    cmd_tmask0               = 1'b0;
    cmd_a                    = 32'd0;
    cmd_b                    = 32'd0;
    cmd_d                    = 32'd0;
    cmd_flags                = 32'd0;
    cmd_scale_a              = 32'd0;
    cmd_scale_b              = 32'd0;
    cmd_rs2_reserved         = 32'd0;
    cmd_bar_addr             = '0;
    bar_ev_ready             = 1'b1;
    win_req_valid            = '0;
    win_req_is_store         = '0;
    win_req_tmask            = '0;
    win_req_base             = '0;
    win_req_base_uniform     = '0;
    win_st_beat_valid        = '0;
    win_st_beat_data         = '0;
    win_st_done_ready        = '0;
    win_ld_beat_ready        = '0;
    perf_clear_i             = 1'b0;
    test_tmem_rd_stall_i     = 16'h0000;
    test_tmem_rd_rsp_stall_i = 16'h0000;
    test_tmem_wr_stall_i     = 16'h0000;
    test_tmem_wr_ack_stall_i = 16'h0000;
    c_table_active           = 1'b0;
    c_table_e0               = -1;
    w1_iter_trig             = 0;
    w0_hit_blk0_rdy          = 1'b0;

    repeat (4) @(negedge clk);
    rst_n = 1'b1;
    repeat (2) @(negedge clk);

    run_test_3a();
    run_test_3b();
    run_test_3c();

    $display("PASS tb_arbitration_stress");
    $finish;
  end
endmodule

`default_nettype wire
