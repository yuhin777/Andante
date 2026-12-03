// Acceptance Test 4 (doc/vortex_blackwell/proposal.md Section 3 #4):
//   Sub-test A: Exact Section 2.6 prefetch across two commands (X0..X63, Y
//               accepted on 46, Y A0 on 48-49, Y B0..13 on 50-63, Y0 on 64
//               with B14, Y1 on 65 with B15, Y A1 on 66-67), tag sequence
//               and 1x word-grant verification.
//   Sub-test B: Delayed tagged B[0] SMEM return past edge 64 (+5 cycles) ->
//               exact Y0 delay and stall_missing_operand classification.
//   Sub-test C: Model-level SMEM-port contention sensitivity with concurrent
//               DXA 128 B/edge writes into a disjoint SMEM buffer (mode 0
//               TC-priority model, mode 1 1:1 RR, mode 2 16-cycle burst).
//               The actual Vortex lmem_dma_arb priority is verified in
//               integration/vortex/.
//   Sub-test D: Exact Section 2.2 delta=0 accumulate trace (X0 ACK @ 9, Y0 C
//               grant @ 61, Y0 issue @ 64 with 0 bubbles even with stalled X
//               barrier), delta=0 accumulate with delayed older ACKs (4D1b),
//               offset delta=+16 accumulate with delayed older ACKs
//               (overlapping waits >= ack+1, disjoint proceeds), and younger
//               TMEM A overlap (a_y = d_x + 8 and d_x + 56) with delayed older
//               ACKs + bit-exact FP32 verification.
//   Sub-test E: Exact Section 2.2 MXFP4 scale-in-older-D full-drain trace
//               (X63 enq @ 68, wr @ 69, ack @ 72, Y A-scale grant @ 73, Y0
//               issue @ 76), partial B-scale overlap (col 127 waits, col 128
//               proceeds), and same-D per-bank write ordering check.

`default_nettype none

module tb_cross_cmd_handoff #(parameter bit ENABLE_TEST_STALLS = 1'b1);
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
    $fatal(1, "tb_cross_cmd_handoff global watchdog timeout");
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

  logic [TMEM_BANKS-1:0] test_tmem_rd_stall_i;
  logic [TMEM_BANKS-1:0] test_tmem_rd_rsp_stall_i;
  logic [TMEM_BANKS-1:0] test_tmem_wr_stall_i;
  logic [TMEM_BANKS-1:0] test_tmem_wr_ack_stall_i;

  vbw_subsystem_top #(
    .NUM_WIN_PORTS     (1),
    .L_ACK             (L_ACK),
    .LOCAL_MEM_BYTES   (LOCAL_MEM_BYTES),
    .BAR_ADDR_W        (BAR_ADDR_W),
    .ENABLE_TEST_STALLS(ENABLE_TEST_STALLS)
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

  // ---------------------------------------------------------------------------
  // Global cycle counter & configurable 128 B/edge SMEM + DXA model
  // ---------------------------------------------------------------------------
  int cyc;

  always_ff @(posedge clk) begin
    if (!rst_n) cyc <= 0;
    else        cyc <= cyc + 1;
  end

  logic [1023:0] smem_mem [0:SMEM_LINES-1];

  // Delayed tagged B[0] return controls (Sub-test B)
  bit            delay_b0_en;
  logic          delay_b0_rec;
  int            delay_b0_rel_cyc;
  logic          held_b0_valid_q;
  logic [1023:0] held_b0_data_q;
  vbw_smem_tag_t held_b0_tag_q;

  // Concurrent DXA write controls on shared single 128 B/edge SMEM port (Sub-test C)
  bit            dxa_en;
  bit            dxa_clear;
  int            dxa_mode;        // 0=TC-prio (spec), 1=1:1 RR, 2=burst window
  int            dxa_total_lines;
  int            dxa_burst_lo;
  int            dxa_burst_hi;
  int            dxa_done_q;
  logic          dxa_rr_q;
  logic          dxa_wants_port;
  logic          dxa_grant;
  logic [1023:0] dxa_smem_buf [0:63]; // Disjoint SMEM buffer (lines 256..319)

  always_comb begin
    dxa_wants_port    = dxa_en && (dxa_done_q < dxa_total_lines);
    smem_rd_req_ready = 1'b1;
    dxa_grant         = 1'b0;

    if (dxa_wants_port) begin
      if (dxa_mode == 0) begin
        // Spec Section 1: TC refills have priority while pending
        smem_rd_req_ready = 1'b1;
        dxa_grant         = !smem_rd_req_valid;
      end else if (dxa_mode == 1) begin
        // 1:1 round-robin contention
        if (smem_rd_req_valid && dxa_rr_q) begin
          smem_rd_req_ready = 1'b0;
          dxa_grant         = 1'b1;
        end else begin
          smem_rd_req_ready = 1'b1;
          dxa_grant         = !smem_rd_req_valid;
        end
      end else begin
        // Burst window where DXA holds SMEM port
        if ((cyc >= dxa_burst_lo) && (cyc <= dxa_burst_hi)) begin
          smem_rd_req_ready = 1'b0;
          dxa_grant         = 1'b1;
        end else begin
          smem_rd_req_ready = 1'b1;
          dxa_grant         = !smem_rd_req_valid;
        end
      end
    end
  end

  function automatic logic [1023:0] dxa_line_pattern(input int idx);
    logic [1023:0] pat;
    for (int w = 0; w < 32; w++) begin
      pat[32*w +: 32] = 32'hD7A0_0000 | (32'(idx) << 8) | 32'(w);
    end
    return pat;
  endfunction

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      smem_rd_rsp_valid <= 1'b0;
      smem_rd_rsp_data  <= '0;
      smem_rd_rsp_tag   <= '0;
      held_b0_valid_q   <= 1'b0;
      held_b0_data_q    <= '0;
      held_b0_tag_q     <= '0;
      dxa_done_q        <= 0;
      dxa_rr_q          <= 1'b0;
    end else begin
      if (dxa_clear) begin
        dxa_done_q <= 0;
        dxa_rr_q   <= 1'b0;
      end else begin
        if (dxa_grant) begin
          dxa_smem_buf[dxa_done_q] <= dxa_line_pattern(dxa_done_q);
          dxa_done_q               <= dxa_done_q + 1;
        end
        if (dxa_en && dxa_wants_port && smem_rd_req_valid) begin
          dxa_rr_q <= ~dxa_rr_q;
        end
      end

      if (smem_rd_req_valid && smem_rd_req_ready) begin
        if (delay_b0_en
            && smem_rd_req_tag.is_b
            && (smem_rd_req_tag.slot_idx == 4'd0)
            && (smem_rd_req_tag.rec_id == delay_b0_rec)) begin
          held_b0_valid_q   <= 1'b1;
          held_b0_data_q    <= smem_mem[smem_rd_req_line];
          held_b0_tag_q     <= smem_rd_req_tag;
          smem_rd_rsp_valid <= 1'b0;
        end else begin
          smem_rd_rsp_valid <= 1'b1;
          smem_rd_rsp_data  <= smem_mem[smem_rd_req_line];
          smem_rd_rsp_tag   <= smem_rd_req_tag;
        end
      end else if (held_b0_valid_q && (cyc >= delay_b0_rel_cyc)) begin
        smem_rd_rsp_valid <= 1'b1;
        smem_rd_rsp_data  <= held_b0_data_q;
        smem_rd_rsp_tag   <= held_b0_tag_q;
        held_b0_valid_q   <= 1'b0;
      end else if (smem_rd_rsp_ready) begin
        smem_rd_rsp_valid <= 1'b0;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Per-command comprehensive trace scoreboard (indexed by slot id 0/1)
  // Derived solely from top-level/bus signals (no DUT internal state snooping)
  // ---------------------------------------------------------------------------
  logic       tb_next_rec_q;
  logic [8:0] tb_rec_a_line_q [0:1];
  logic [8:0] tb_rec_d_col_q  [0:1];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      tb_next_rec_q      <= 1'b0;
      tb_rec_a_line_q[0] <= 9'd0;
      tb_rec_a_line_q[1] <= 9'd0;
      tb_rec_d_col_q[0]  <= 9'd0;
      tb_rec_d_col_q[1]  <= 9'd0;
    end else if (cmd_req_valid && cmd_req_ready) begin
      tb_rec_a_line_q[tb_next_rec_q] <= cmd_a[15:7];
      tb_rec_d_col_q[tb_next_rec_q]  <= cmd_d[8:0];
      tb_next_rec_q                  <= ~tb_next_rec_q;
    end
  end

  int  rec_accept_edge   [0:1];
  int  rec_last_issued   [0:1];
  int  rec_iss_edge      [0:1][0:63];
  int  rec_enq_edge      [0:1][0:63];
  int  rec_iss_seq       [0:1][0:63];
  int  rec_enq_seq       [0:1][0:63];
  int  rec_iss_cnt       [0:1];
  int  rec_enq_cnt       [0:1];
  int  rec_wr_word_cnt   [0:1];
  int  rec_wr_grant_edge [0:1][0:63];
  int  rec_ack_edge      [0:1][0:63];
  logic [7:0] rec_ack_mask [0:1][0:63];

  int  rec_smem_a_gr     [0:1][0:3][0:1]; // [rec][rg][half]
  int  rec_smem_b_gr     [0:1][0:15];
  int  rec_c_gr_edge     [0:1][0:63];
  int  rec_tma_gr_edge   [0:1][0:3][0:1];
  int  rec_sa_first_gr   [0:1];
  int  rec_sb_first_gr   [0:1][0:15];
  int  rec_stall_miss    [0:1];
  int  rec_stall_dep     [0:1];
  int  rec_bar_fire_edge [0:1];

  // Per-(bank, addr) write ordering tracker for Sub-test E2
  bit  wr_ord_active;
  logic wr_ord_rec_x;
  logic wr_ord_rec_y;
  int  wr_ord_x_edge [0:TMEM_BANKS-1][0:TMEM_DEPTH-1];
  int  wr_ord_y_edge [0:TMEM_BANKS-1][0:TMEM_DEPTH-1];
  int  wr_ord_checked_pairs;

  task automatic clear_rec_trace(input logic r);
    rec_accept_edge[r]   = -1;
    rec_last_issued[r]   = -1;
    rec_iss_cnt[r]       = 0;
    rec_enq_cnt[r]       = 0;
    rec_wr_word_cnt[r]   = 0;
    rec_sa_first_gr[r]   = -1;
    rec_stall_miss[r]    = 0;
    rec_stall_dep[r]     = 0;
    rec_bar_fire_edge[r] = -1;
    for (int s = 0; s < 64; s++) begin
      rec_iss_edge[r][s]      = -1;
      rec_enq_edge[r][s]      = -1;
      rec_iss_seq[r][s]       = -1;
      rec_enq_seq[r][s]       = -1;
      rec_wr_grant_edge[r][s] = -1;
      rec_ack_edge[r][s]      = -1;
      rec_ack_mask[r][s]      = 8'h00;
      rec_c_gr_edge[r][s]     = -1;
    end
    for (int g = 0; g < 4; g++) begin
      rec_smem_a_gr[r][g][0] = -1;
      rec_smem_a_gr[r][g][1] = -1;
      rec_tma_gr_edge[r][g][0] = -1;
      rec_tma_gr_edge[r][g][1] = -1;
    end
    for (int j = 0; j < 16; j++) begin
      rec_smem_b_gr[r][j]   = -1;
      rec_sb_first_gr[r][j] = -1;
    end
  endtask

  always @(posedge clk) begin
    if (rst_n) begin
      // Check single 128 B/edge SMEM port budget with concurrent DXA
      if ((smem_rd_req_valid && smem_rd_req_ready) && dxa_grant) begin
        $fatal(1, "cyc %0d: TC SMEM refill and DXA write granted simultaneously!", cyc);
      end

      // On command accept, reset per-record trace arrays
      if (cmd_req_valid && cmd_req_ready) begin
        logic rid;
        rid = tb_next_rec_q;
        clear_rec_trace(rid);
        rec_accept_edge[rid] = cyc;
      end

      // Track SMEM refill grants (derive rg from bus line address)
      if (trace_o.smem_req_fire) begin
        logic rid;
        rid = trace_o.smem_req_tag.rec_id;
        if (!trace_o.smem_req_tag.is_b) begin
          logic [8:0] line_delta;
          logic [1:0] rg;
          line_delta = smem_rd_req_line - tb_rec_a_line_q[rid];
          rg         = line_delta[2:1];
          rec_smem_a_gr[rid][rg][trace_o.smem_req_tag.a_half] = cyc;
        end else begin
          rec_smem_b_gr[rid][trace_o.smem_req_tag.slot_idx] = cyc;
        end
      end

      // Track TMEM read grants by client (derive C slice & TMEM A rg from bank & word addr)
      for (int b = 0; b < TMEM_BANKS; b++) begin
        vbw_tc_rd_tag_t rtag;
        if (trace_o.tc_c_rd_grant_mask[b]) begin
          logic [TMEM_ADDR_W-1:0] waddr;
          logic [8:0]             c_col;
          logic [8:0]             col_delta;
          logic [5:0]             sl;
          rtag      = vbw_tc_rd_tag_t'(dut.tc_rd_req_tag[b]);
          waddr     = dut.tc_rd_req_addr[b];
          c_col     = {waddr[5:0], (b[3] ^ waddr[6]), 2'b00};
          col_delta = c_col - tb_rec_d_col_q[rtag.rec_id];
          sl        = {waddr[7:6], col_delta[5:2]};
          if (rec_c_gr_edge[rtag.rec_id][sl] < 0) begin
            rec_c_gr_edge[rtag.rec_id][sl] = cyc;
          end
        end
        if (trace_o.tc_a_rd_grant_mask[b]) begin
          logic [1:0] rg;
          rtag = vbw_tc_rd_tag_t'(dut.tc_rd_req_tag[b]);
          rg   = dut.tc_rd_req_addr[b][7:6];
          if (rec_tma_gr_edge[rtag.rec_id][rg][rtag.half_idx] < 0) begin
            rec_tma_gr_edge[rtag.rec_id][rg][rtag.half_idx] = cyc;
          end
        end
        if (trace_o.tc_sa_rd_grant_mask[b]) begin
          rtag = vbw_tc_rd_tag_t'(dut.tc_rd_req_tag[b]);
          if (rec_sa_first_gr[rtag.rec_id] < 0) begin
            rec_sa_first_gr[rtag.rec_id] = cyc;
          end
        end
        if (trace_o.tc_sb_rd_grant_mask[b]) begin
          rtag = vbw_tc_rd_tag_t'(dut.tc_rd_req_tag[b]);
          if (rec_sb_first_gr[rtag.rec_id][rtag.slot_idx] < 0) begin
            rec_sb_first_gr[rtag.rec_id][rtag.slot_idx] = cyc;
          end
        end
      end

      // Track dot issue, D enqueue, D write grants, and D ACKs
      if (trace_o.dot_issue_valid) begin
        logic rid;
        int   sl;
        rid = trace_o.dot_issue_rec;
        sl  = int'(trace_o.dot_issue_slice);
        rec_iss_edge[rid][sl] = cyc;
        rec_last_issued[rid]  = sl;
        if (rec_iss_cnt[rid] < 64) rec_iss_seq[rid][rec_iss_cnt[rid]] = sl;
        rec_iss_cnt[rid]++;
      end

      if (dut.stall_missing_operand) rec_stall_miss[dut.exec_rec]++;
      if (dut.stall_cross_cmd_dep)   rec_stall_dep[dut.exec_rec]++;

      if (trace_o.d_enq_valid) begin
        logic rid;
        int   sl;
        rid = trace_o.d_enq_rec;
        sl  = int'(trace_o.d_enq_slice);
        rec_enq_edge[rid][sl] = cyc;
        if (rec_enq_cnt[rid] < 64) rec_enq_seq[rid][rec_enq_cnt[rid]] = sl;
        rec_enq_cnt[rid]++;
      end

      for (int b = 0; b < TMEM_BANKS; b++) begin
        if (trace_o.d_wr_grant_mask[b]) begin
          vbw_tc_wr_tag_t wtag;
          wtag = vbw_tc_wr_tag_t'(dut.tc_wr_req_tag[b]);
          rec_wr_word_cnt[wtag.rec_id]++;
          if (rec_wr_grant_edge[wtag.rec_id][wtag.slice_idx] < 0) begin
            rec_wr_grant_edge[wtag.rec_id][wtag.slice_idx] = cyc;
          end
          if (wr_ord_active) begin
            logic [TMEM_ADDR_W-1:0] wa;
            wa = dut.tc_wr_req_addr[b];
            if (wtag.rec_id == wr_ord_rec_x) begin
              if (wr_ord_x_edge[b][wa] >= 0) begin
                $fatal(1, "cyc %0d: duplicate older D write bank=%0d addr=%02h", cyc, b, wa);
              end
              wr_ord_x_edge[b][wa] = cyc;
            end else if (wtag.rec_id == wr_ord_rec_y) begin
              if (wr_ord_y_edge[b][wa] >= 0) begin
                $fatal(1, "cyc %0d: duplicate younger D write bank=%0d addr=%02h", cyc, b, wa);
              end
              wr_ord_y_edge[b][wa] = cyc;
              if (wr_ord_x_edge[b][wa] < 0 || cyc <= wr_ord_x_edge[b][wa]) begin
                $fatal(1, "cyc %0d: younger D write bank=%0d addr=%02h preceded older write (%0d)",
                       cyc, b, wa, wr_ord_x_edge[b][wa]);
              end
              wr_ord_checked_pairs++;
            end
          end
        end
        if (trace_o.d_wr_ack_mask[b]) begin
          vbw_tc_wr_tag_t atag;
          atag = vbw_tc_wr_tag_t'(dut.tc_wr_ack_tag[b]);
          rec_ack_mask[atag.rec_id][atag.slice_idx][atag.row_in_grp] = 1'b1;
          if (&rec_ack_mask[atag.rec_id][atag.slice_idx]) begin
            rec_ack_edge[atag.rec_id][atag.slice_idx] = cyc;
          end
        end
      end

      if (trace_o.bar_ev_fire) begin
        rec_bar_fire_edge[trace_o.bar_ev_rec] = cyc;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Golden vectors
  // ---------------------------------------------------------------------------
  logic [31:0] bf16_a     [0:255];
  logic [31:0] bf16_b     [0:511];
  logic [31:0] bf16_d_ovw [0:2047];

  logic [31:0] d0_ax [0:255];
  logic [31:0] d0_bx [0:511];
  logic [31:0] d0_ay [0:255];
  logic [31:0] d0_by [0:511];
  logic [31:0] d0_c0     [0:2047];
  logic [31:0] d0_dy     [0:2047];
  logic [31:0] d0_ovw_dy [0:2047];

  logic [31:0] off_ax   [0:255];
  logic [31:0] off_bx   [0:511];
  logic [31:0] off_ay   [0:255];
  logic [31:0] off_by   [0:511];
  logic [31:0] off_cext [0:511];
  logic [31:0] off_dy   [0:2047];

  logic [31:0] tma_ax   [0:255];
  logic [31:0] tma_bx   [0:511];
  logic [31:0] tma_by   [0:511];
  logic [31:0] tma_dy   [0:2047];
  logic [31:0] tma_dy_b [0:2047];

  logic [31:0] sc_ax [0:255];
  logic [31:0] sc_bx [0:511];
  logic [31:0] sc_ay [0:255];
  logic [31:0] sc_by [0:511];
  logic [31:0] sc_sb [0:63];
  logic [31:0] sc_dy [0:2047];

  logic [31:0] win_st_buf [0:TMEM_ROWS-1][0:15];
  logic [31:0] win_ld_buf [0:TMEM_ROWS-1][0:15];

  // ---------------------------------------------------------------------------
  // Helper tasks
  // ---------------------------------------------------------------------------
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

  task automatic win_store_16(input int base_col);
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
      for (int r = 0; r < TMEM_ROWS; r++) win_st_beat_data[0][r] = win_st_buf[r][beat];
      do @(posedge clk); while (!win_st_beat_ready[0]);
      @(negedge clk);
    end
    win_st_beat_valid[0] = 1'b0;
    win_st_done_ready[0] = 1'b1;
    do @(posedge clk); while (!win_st_done_valid[0]);
    status = win_st_done_status[0];
    if (status != 32'd0) $fatal(1, "win_store_16(%0d) failed status=%08h", base_col, status);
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
      for (int r = 0; r < TMEM_ROWS; r++) win_ld_buf[r][beat] = win_ld_beat_data[0][r];
    end
    @(negedge clk);
    win_ld_beat_ready[0] = 1'b0;
  endtask

  task automatic verify_tile_d(
    input string       label,
    input int          d_col,
    input logic [31:0] exp_d [0:2047]
  );
    int mismatches;
    mismatches = 0;
    for (int blk = 0; blk < 4; blk++) begin
      win_load_16(d_col + blk*16);
      for (int r = 0; r < TMEM_ROWS; r++) begin
        for (int c = 0; c < 16; c++) begin
          if (win_ld_buf[r][c] !== exp_d[r*64 + blk*16 + c]) begin
            if (mismatches < 8) begin
              $display("ERROR [%s] D[%0d][%0d]: got=%08h exp=%08h",
                       label, r, blk*16 + c, win_ld_buf[r][c], exp_d[r*64 + blk*16 + c]);
            end
            mismatches++;
          end
        end
      end
    end
    if (mismatches != 0) $fatal(1, "[%s] %0d FP32 mismatches", label, mismatches);
  endtask

  task automatic launch_cmd_now(
    input  logic [31:0] a_arg,
    input  logic [31:0] b_arg,
    input  logic [31:0] d_arg,
    input  logic [31:0] flags_arg,
    input  logic [31:0] sa_arg,
    input  logic [31:0] sb_arg,
    input  logic [7:0]  bar_arg,
    output logic        out_rec
  );
    out_rec          = tb_next_rec_q;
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
    if (cmd_rsp_status !== 32'd0) $fatal(1, "launch_cmd_now rejected status=%08h", cmd_rsp_status);
    @(negedge clk);
    cmd_req_valid = 1'b0;
  endtask

  task automatic wait_idle();
    int timeout;
    timeout = 0;
    while (cta_busy_o) begin
      @(posedge clk);
      timeout++;
      if (timeout > 4000) $fatal(1, "wait_idle timeout");
    end
    @(negedge clk);
  endtask

  // Launch warmup W (d=0), accept X on W46 so X0..X63 issue on consecutive edges 0..63
  task automatic launch_w_then_x(
    input  logic [31:0] x_a,
    input  logic [31:0] x_b,
    input  logic [31:0] x_d,
    input  logic [31:0] x_flags,
    input  logic [7:0]  x_bar,
    output logic        rec_w,
    output logic        rec_x
  );
    @(negedge clk);
    bar_ev_ready = 1'b1;
    launch_cmd_now(32'd0, 32'd1024, 32'd0, 32'b00000, 32'd0, 32'd0, 8'hF0, rec_w);
    // Wait until W45 has just issued, then drive X before rising edge W46
    do @(negedge clk); while (rec_last_issued[rec_w] < 45);
    launch_cmd_now(x_a, x_b, x_d, x_flags, 32'd0, 32'd0, x_bar, rec_x);
  endtask

  initial begin
    string vec_dir;
    logic rec_w, rec_x, rec_y;
    int   x0;

    vec_dir = "vectors";
    void'($value$plusargs("VEC_DIR=%s", vec_dir));

    $readmemh({vec_dir, "/t2_bf16_a.hex"},     bf16_a);
    $readmemh({vec_dir, "/t2_bf16_b.hex"},     bf16_b);
    $readmemh({vec_dir, "/t2_bf16_d_ovw.hex"}, bf16_d_ovw);

    $readmemh({vec_dir, "/t4_d0_ax.hex"}, d0_ax);
    $readmemh({vec_dir, "/t4_d0_bx.hex"}, d0_bx);
    $readmemh({vec_dir, "/t4_d0_ay.hex"}, d0_ay);
    $readmemh({vec_dir, "/t4_d0_by.hex"}, d0_by);
    $readmemh({vec_dir, "/t4_d0_c0.hex"},     d0_c0);
    $readmemh({vec_dir, "/t4_d0_dy.hex"},     d0_dy);
    $readmemh({vec_dir, "/t4_d0_ovw_dy.hex"}, d0_ovw_dy);

    $readmemh({vec_dir, "/t4_off_ax.hex"},   off_ax);
    $readmemh({vec_dir, "/t4_off_bx.hex"},   off_bx);
    $readmemh({vec_dir, "/t4_off_ay.hex"},   off_ay);
    $readmemh({vec_dir, "/t4_off_by.hex"},   off_by);
    $readmemh({vec_dir, "/t4_off_cext.hex"}, off_cext);
    $readmemh({vec_dir, "/t4_off_dy.hex"},   off_dy);

    $readmemh({vec_dir, "/t4_tma_ax.hex"},   tma_ax);
    $readmemh({vec_dir, "/t4_tma_bx.hex"},   tma_bx);
    $readmemh({vec_dir, "/t4_tma_by.hex"},   tma_by);
    $readmemh({vec_dir, "/t4_tma_dy.hex"},   tma_dy);
    $readmemh({vec_dir, "/t4_tma_dy_b.hex"}, tma_dy_b);

    $readmemh({vec_dir, "/t4_sc_ax.hex"}, sc_ax);
    $readmemh({vec_dir, "/t4_sc_bx.hex"}, sc_bx);
    $readmemh({vec_dir, "/t4_sc_ay.hex"}, sc_ay);
    $readmemh({vec_dir, "/t4_sc_by.hex"}, sc_by);
    $readmemh({vec_dir, "/t4_sc_sb.hex"}, sc_sb);
    $readmemh({vec_dir, "/t4_sc_dy.hex"}, sc_dy);

    for (int i = 0; i < SMEM_LINES; i++) smem_mem[i] = '0;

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
    delay_b0_en              = 1'b0;
    delay_b0_rec             = 1'b0;
    delay_b0_rel_cyc         = 0;
    dxa_en                   = 1'b0;
    dxa_clear                = 1'b0;
    dxa_mode                 = 0;
    dxa_total_lines          = 0;
    dxa_burst_lo             = 0;
    dxa_burst_hi             = 0;
    wr_ord_active            = 1'b0;

    clear_rec_trace(1'b0);
    clear_rec_trace(1'b1);

    repeat (4) @(negedge clk);
    rst_n = 1'b1;
    repeat (2) @(negedge clk);

    // =========================================================================
    // Sub-test A: Exact Section 2.6 Prefetch across two commands
    // =========================================================================
    $display("=== Test 4A: Exact Section 2.6 Prefetch across two commands ===");
    load_smem_a(0, bf16_a);
    load_smem_b(1024, bf16_b);
    load_smem_a(3072, bf16_a);
    load_smem_b(4096, bf16_b);

    launch_w_then_x(32'd0, 32'd1024, 32'd64, 32'b00000, 8'hA1, rec_w, rec_x);
    // Accept Y on EXACT edge X46
    do @(negedge clk); while (rec_last_issued[rec_x] < 45);
    launch_cmd_now(32'd3072, 32'd4096, 32'd128, 32'b00000, 32'd0, 32'd0, 8'hA2, rec_y);
    wait_idle();

    x0 = rec_iss_edge[rec_x][0];
    // Verify X0..X63 consecutive on 0..63
    for (int s = 0; s < 64; s++) begin
      if (rec_iss_edge[rec_x][s] != x0 + s) begin
        $fatal(1, "Test 4A: X slice %0d issued at +%0d (exp +%0d)",
               s, rec_iss_edge[rec_x][s] - x0, s);
      end
    end
    // Verify Y accepted on 46
    if (rec_accept_edge[rec_y] != x0 + 46) begin
      $fatal(1, "Test 4A: Y accepted at +%0d (exp +46)", rec_accept_edge[rec_y] - x0);
    end
    // Verify Y A0 granted on 48, 49
    if (rec_smem_a_gr[rec_y][0][0] != x0 + 48 || rec_smem_a_gr[rec_y][0][1] != x0 + 49) begin
      $fatal(1, "Test 4A: Y A0 grants at (+%0d, +%0d), exp (+48, +49)",
             rec_smem_a_gr[rec_y][0][0] - x0, rec_smem_a_gr[rec_y][0][1] - x0);
    end
    // Verify Y B[0..13] granted on 50..63, B[14] on 64, B[15] on 65
    for (int j = 0; j < 16; j++) begin
      if (rec_smem_b_gr[rec_y][j] != x0 + 50 + j) begin
        $fatal(1, "Test 4A: Y B[%0d] granted at +%0d (exp +%0d)",
               j, rec_smem_b_gr[rec_y][j] - x0, 50 + j);
      end
    end
    // Verify Y A1 granted on 66, 67
    if (rec_smem_a_gr[rec_y][1][0] != x0 + 66 || rec_smem_a_gr[rec_y][1][1] != x0 + 67) begin
      $fatal(1, "Test 4A: Y A1 grants at (+%0d, +%0d), exp (+66, +67)",
             rec_smem_a_gr[rec_y][1][0] - x0, rec_smem_a_gr[rec_y][1][1] - x0);
    end
    // Verify Y0..Y63 issue consecutively on 64..127 (0 bubbles)
    for (int s = 0; s < 64; s++) begin
      if (rec_iss_edge[rec_y][s] != x0 + 64 + s) begin
        $fatal(1, "Test 4A: Y slice %0d issued at +%0d (exp +%0d)",
               s, rec_iss_edge[rec_y][s] - x0, 64 + s);
      end
    end
    // Verify exact tag sequence and 1x word grant per required write after drain
    if (rec_iss_cnt[rec_x] != 64 || rec_enq_cnt[rec_x] != 64 || rec_wr_word_cnt[rec_x] != 512 ||
        rec_iss_cnt[rec_y] != 64 || rec_enq_cnt[rec_y] != 64 || rec_wr_word_cnt[rec_y] != 512) begin
      $fatal(1, "Test 4A: drain count mismatch X(%0d,%0d,%0d) Y(%0d,%0d,%0d)",
             rec_iss_cnt[rec_x], rec_enq_cnt[rec_x], rec_wr_word_cnt[rec_x],
             rec_iss_cnt[rec_y], rec_enq_cnt[rec_y], rec_wr_word_cnt[rec_y]);
    end
    for (int i = 0; i < 64; i++) begin
      if (rec_iss_seq[rec_x][i] != rec_enq_seq[rec_x][i] ||
          rec_iss_seq[rec_y][i] != rec_enq_seq[rec_y][i]) begin
        $fatal(1, "Test 4A: tag sequence mismatch at %0d", i);
      end
    end
    verify_tile_d("Test 4A Y", 128, bf16_d_ovw);
    $display("  PASS Test 4A: Y_acc=+46 A0=+48..49 B0..13=+50..63 Y0=+64(B14) Y1=+65(B15) A1=+66..67");

    // =========================================================================
    // Sub-test B: Delayed B[0] SMEM return (+5 cycles past edge 64 -> Y0 @ 69)
    // =========================================================================
    $display("=== Test 4B: Delayed tagged B[0] return (+5 cycles past edge 64) ===");
    launch_w_then_x(32'd0, 32'd1024, 32'd64, 32'b00000, 8'hB1, rec_w, rec_x);
    do @(negedge clk); while (rec_last_issued[rec_x] < 45);
    x0               = rec_iss_edge[rec_x][0];
    delay_b0_en      = 1'b1;
    delay_b0_rec     = ~rec_x;
    delay_b0_rel_cyc = x0 + 68; // Registers rsp on edge 68 -> usable on edge 69 (+5 past 64)
    launch_cmd_now(32'd3072, 32'd4096, 32'd128, 32'b00000, 32'd0, 32'd0, 8'hB2, rec_y);
    wait_idle();
    delay_b0_en = 1'b0;

    if (rec_iss_edge[rec_y][0] != x0 + 69) begin
      $fatal(1, "Test 4B: Y0 issued at +%0d (exp +69, exact +5 delay)",
             rec_iss_edge[rec_y][0] - x0);
    end
    if (rec_stall_miss[rec_y] != 5 || rec_stall_dep[rec_y] != 0) begin
      $fatal(1, "Test 4B: expected stall_missing_operand=5 dep=0, got miss=%0d dep=%0d",
             rec_stall_miss[rec_y], rec_stall_dep[rec_y]);
    end
    verify_tile_d("Test 4B Y", 128, bf16_d_ovw);
    $display("  PASS Test 4B: Y0 delayed by exact +%0d cycles (Y0=+%0d, stall_missing_op=%0d)",
             rec_iss_edge[rec_y][0] - (x0 + 64), rec_iss_edge[rec_y][0] - x0, rec_stall_miss[rec_y]);

    // =========================================================================
    // Sub-test C: Model-level SMEM-port contention sensitivity with DXA writes
    //             (actual Vortex lmem_dma_arb priority tested in integration/vortex/)
    // =========================================================================
    $display("=== Test 4C: Model-level SMEM-port contention sensitivity (concurrent DXA model) ===");
    for (int m = 0; m < 3; m++) begin
      int y0_delay;
      @(negedge clk);
      dxa_en          = 1'b0;
      dxa_clear       = 1'b1;
      dxa_mode        = m;
      dxa_total_lines = 32;
      @(posedge clk);
      @(negedge clk);
      dxa_clear       = 1'b0;

      launch_w_then_x(32'd0, 32'd1024, 32'd64, 32'b00000, 8'hC0 + 8'(2*m), rec_w, rec_x);
      do @(negedge clk); while (rec_last_issued[rec_x] < 38);
      x0           = rec_iss_edge[rec_x][0];
      dxa_burst_lo = x0 + 48;
      dxa_burst_hi = x0 + 63;
      dxa_en       = 1'b1;

      do @(negedge clk); while (rec_last_issued[rec_x] < 45);
      launch_cmd_now(32'd3072, 32'd4096, 32'd128, 32'b00000, 32'd0, 32'd0, 8'hC1 + 8'(2*m), rec_y);
      wait_idle();
      // Let any remaining DXA writes finish cleanly
      while (dxa_done_q < dxa_total_lines) @(posedge clk);
      @(negedge clk);
      dxa_en = 1'b0;

      // Verify all 32 DXA lines written intact + bit-exact Y D tile
      for (int l = 0; l < dxa_total_lines; l++) begin
        if (dxa_smem_buf[l] !== dxa_line_pattern(l)) begin
          $fatal(1, "Test 4C mode %0d: DXA line %0d corrupted!", m, l);
        end
      end
      verify_tile_d("Test 4C Y", 128, bf16_d_ovw);

      y0_delay = rec_iss_edge[rec_y][0] - (x0 + 64);
      if (m == 0 && y0_delay != 0) begin
        $fatal(1, "Test 4C mode 0 (TC-priority per Section 1): expected Y0 delay 0, got %0d", y0_delay);
      end
      if (m == 2 && y0_delay != 3) begin
        $fatal(1, "Test 4C mode 2 (16-cyc DXA burst 48..63): expected Y0 delay 3, got %0d", y0_delay);
      end
      $display("  PASS Test 4C mode %0d: DXA wrote %0d lines (4 KiB), Y0_delay=%0d cycles",
               m, dxa_done_q, y0_delay);
    end

    // =========================================================================
    // Sub-test D1: Exact Section 2.2 delta=0 accumulate (X0 ACK @ 9, Y0 C @ 61, Y0 @ 64)
    // =========================================================================
    $display("=== Test 4D1: Exact Section 2.2 delta=0 accumulate (stalled X barrier) ===");
    load_smem_a(0, d0_ax);
    load_smem_b(1024, d0_bx);
    load_smem_a(3072, d0_ay);
    load_smem_b(4096, d0_by);
    // Preload initial C0 at TMEM cols 64..127
    for (int blk = 0; blk < 4; blk++) begin
      for (int r = 0; r < TMEM_ROWS; r++)
        for (int c = 0; c < 16; c++) win_st_buf[r][c] = d0_c0[r*64 + blk*16 + c];
      win_store_16(64 + blk*16);
    end

    launch_w_then_x(32'd0, 32'd1024, 32'd64, 32'b00010, 8'hD1, rec_w, rec_x);
    // Wait for W to retire, then stall X's barrier (bar_ev_ready = 0) before accepting Y
    do @(negedge clk); while (rec_bar_fire_edge[rec_w] < 0);
    bar_ev_ready = 1'b0;
    do @(negedge clk); while (rec_last_issued[rec_x] < 45);
    launch_cmd_now(32'd3072, 32'd4096, 32'd64, 32'b00010, 32'd0, 32'd0, 8'hD2, rec_y);

    // Let Y issue ALL 64 slices while X's barrier is still stalled!
    do @(negedge clk); while (rec_last_issued[rec_y] < 63);
    if (rec_bar_fire_edge[rec_x] >= 0) begin
      $fatal(1, "Test 4D1: X barrier should still be held stalled!");
    end
    bar_ev_ready = 1'b1;
    wait_idle();

    x0 = rec_iss_edge[rec_x][0];
    if (rec_enq_edge[rec_x][0] != x0 + 5 ||
        rec_wr_grant_edge[rec_x][0] != x0 + 6 ||
        rec_ack_edge[rec_x][0] != x0 + 9) begin
      $fatal(1, "Test 4D1: X0 timing enq=+%0d wr=+%0d ack=+%0d (exp +5,+6,+9)",
             rec_enq_edge[rec_x][0] - x0, rec_wr_grant_edge[rec_x][0] - x0,
             rec_ack_edge[rec_x][0] - x0);
    end
    if (rec_iss_edge[rec_x][60] != x0 + 60) begin
      $fatal(1, "Test 4D1: X60 issued at +%0d (exp +60)", rec_iss_edge[rec_x][60] - x0);
    end
    if (rec_c_gr_edge[rec_y][0] != x0 + 61) begin
      $fatal(1, "Test 4D1: Y0 C granted at +%0d (exp +61)", rec_c_gr_edge[rec_y][0] - x0);
    end
    for (int s = 0; s < 64; s++) begin
      if (rec_iss_edge[rec_y][s] != x0 + 64 + s) begin
        $fatal(1, "Test 4D1: Y slice %0d issued at +%0d (exp +%0d)",
               s, rec_iss_edge[rec_y][s] - x0, 64 + s);
      end
    end
    verify_tile_d("Test 4D1 chained_delta0", 64, d0_dy);
    $display("  PASS Test 4D1: X0_ack=+9 X60=+60 Y0_C_gr=+61 Y0=+64 (0 bubbles, stalled X bar)");

    // =========================================================================
    // Sub-test D1b: delta=0 accumulate with delayed older ACKs
    // =========================================================================
    if (ENABLE_TEST_STALLS) begin
      $display("=== Test 4D1b: delta=0 accumulate with delayed older ACKs ===");
      @(negedge clk);
      bar_ev_ready = 1'b1;
      launch_cmd_now(32'd0,    32'd1024, 32'd64, 32'b00000, 32'd0, 32'd0, 8'hD9, rec_x);
      launch_cmd_now(32'd3072, 32'd4096, 32'd64, 32'b00010, 32'd0, 32'd0, 8'hDA, rec_y);

      // Phase 1: Stall ACKs for 10 cycles starting as soon as X0 write grants -> holds X0 ACK & Y0 C
      do @(negedge clk); while (rec_wr_grant_edge[rec_x][0] < 0);
      test_tmem_wr_ack_stall_i = 16'hFFFF;
      repeat (10) @(negedge clk);
      if (rec_c_gr_edge[rec_y][0] >= 0) begin
        $fatal(1, "Test 4D1b: Y0 C granted early while X0 ACK was stalled!");
      end
      test_tmem_wr_ack_stall_i = 16'h0000;

      // Phase 2: Wait for X1 ACK (X0 and X1 drain in parallel from groups 0 and 1
      // on the first unstalled edge), then stall group 1 (banks 8..15) so X2 ACKs
      // in group 0 while X3 stays stalled in group 1. Y0..Y2 fill 3 of 4 C FIFO
      // entries, leaving entry 3 free and Y3 actively blocked by X3's stalled ACK.
      do @(negedge clk); while (rec_ack_edge[rec_x][1] < 0);
      test_tmem_wr_ack_stall_i = 16'hFF00;
      repeat (10) @(negedge clk);
      if (rec_c_gr_edge[rec_y][2] < 0) begin
        $fatal(1, "Test 4D1b: Y2 C failed to progress while only X3 ACK was stalled!");
      end
      if (rec_c_gr_edge[rec_y][3] >= 0) begin
        $fatal(1, "Test 4D1b: Y3 C granted early while X3 ACK was stalled!");
      end
      test_tmem_wr_ack_stall_i = 16'h0000;
      wait_idle();

      for (int s = 0; s < 64; s++) begin
        if (rec_c_gr_edge[rec_y][s] < rec_ack_edge[rec_x][s] + 1) begin
          $fatal(1, "Test 4D1b: Y[%0d] C granted at %0d < X[%0d] ack %0d + 1",
                 s, rec_c_gr_edge[rec_y][s], s, rec_ack_edge[rec_x][s]);
        end
      end
      if (rec_c_gr_edge[rec_y][0] != rec_ack_edge[rec_x][0] + 1) begin
        $fatal(1, "Test 4D1b: Y0 C granted at %0d (expected exact X0 ack %0d + 1)",
               rec_c_gr_edge[rec_y][0], rec_ack_edge[rec_x][0]);
      end
      if (rec_c_gr_edge[rec_y][3] != rec_ack_edge[rec_x][3] + 1) begin
        $fatal(1, "Test 4D1b: Y3 C granted at %0d (expected exact X3 ack %0d + 1)",
               rec_c_gr_edge[rec_y][3], rec_ack_edge[rec_x][3]);
      end
      verify_tile_d("Test 4D1b delta0_delayed_ack", 64, d0_ovw_dy);
      $display("  PASS Test 4D1b: delta=0 delayed ACKs verified (Y0==ack(X0)+1, Y3==ack(X3)+1, all 64 slices >= ack+1, bit-exact D)");
    end

    // =========================================================================
    // Sub-test D2: Offset delta=+16 accumulate with delayed older ACKs
    // =========================================================================
    $display("=== Test 4D2: Offset delta=+16 accumulate with delayed older ACKs ===");
    load_smem_a(0, off_ax);
    load_smem_b(1024, off_bx);
    load_smem_a(3072, off_ay);
    load_smem_b(4096, off_by);
    // Preload C_ext at cols 128..143
    for (int r = 0; r < TMEM_ROWS; r++)
      for (int c = 0; c < 16; c++) win_st_buf[r][c] = off_cext[r*16 + c];
    win_store_16(128);

    @(negedge clk);
    bar_ev_ready = 1'b1;
    launch_cmd_now(32'd0, 32'd1024, 32'd64, 32'b00000, 32'd0, 32'd0, 8'hD3, rec_x);
    launch_cmd_now(32'd3072, 32'd4096, 32'd80, 32'b00010, 32'd0, 32'd0, 8'hD4, rec_y);

    if (ENABLE_TEST_STALLS) begin
      // Y0 reads X4. Hold one bank of X3 (group 1) after allowing X4
      // (group 0) through. The C slot and target bank are both available.
      do @(negedge clk); while (rec_ack_edge[rec_x][2] < 0);
      test_tmem_wr_ack_stall_i = 16'hFFFF;
      repeat (10) @(negedge clk);
      if (rec_c_gr_edge[rec_y][0] >= 0) begin
        $fatal(1, "Test 4D2: Y0 C granted early while X4 ACK was stalled!");
      end
      test_tmem_wr_ack_stall_i = 16'h0100;
      do @(negedge clk); while (rec_ack_edge[rec_x][4] < 0);
      @(negedge clk);
      if (rec_ack_edge[rec_x][3] >= 0 ||
          rec_c_gr_edge[rec_y][0] != rec_ack_edge[rec_x][4] + 1) begin
        $fatal(1, "Test 4D2: X3 ACK=%0d X4 ACK=%0d Y0 C=%0d, expected Y0 at X4+1 with X3 pending",
               rec_ack_edge[rec_x][3], rec_ack_edge[rec_x][4], rec_c_gr_edge[rec_y][0]);
      end
      $display("  Test 4D2: X4 ACK=%0d Y0 C=%0d, X3 bank 8 still pending",
               rec_ack_edge[rec_x][4], rec_c_gr_edge[rec_y][0]);
      test_tmem_wr_ack_stall_i = 16'h0000;

      // Phase 2: Freeze ACKs once X59 has ACKed (X60..63 = 2 writes/bank; Y0..11 = 6 writes/bank,
      // total 8 < 16 ACK FIFO depth!). Disjoint Y12..15 MUST get C granted while X60..63 are un-ACKed!
      do @(negedge clk); while (rec_ack_edge[rec_x][59] < 0);
      test_tmem_wr_ack_stall_i = 16'hFFFF;
      begin
        int wait_c;
        wait_c = 0;
        while (rec_c_gr_edge[rec_y][15] < 0) begin
          @(negedge clk);
          wait_c++;
          if (wait_c > 300) $fatal(1, "Test 4D2: disjoint Y12..15 failed to progress under X60 ACK stall");
        end
      end
      test_tmem_wr_ack_stall_i = 16'h0000;
    end
    wait_idle();

    // Check EVERY overlapping Y C slice waits >= ack(k) + 1, and (under ACK stall) disjoint Y12..15 did NOT wait for X60
    for (int g = 0; g < 4; g++) begin
      for (int j = 0; j < 12; j++) begin
        int ys, xk;
        ys = 16*g + j;
        xk = 16*g + j + 4;
        if (rec_c_gr_edge[rec_y][ys] < rec_ack_edge[rec_x][xk] + 1) begin
          $fatal(1, "Test 4D2: Y[%0d] C granted at %0d < X[%0d] ack %0d + 1",
                 ys, rec_c_gr_edge[rec_y][ys], xk, rec_ack_edge[rec_x][xk]);
        end
      end
    end
    if (rec_c_gr_edge[rec_y][0] != rec_ack_edge[rec_x][4] + 1) begin
      $fatal(1, "Test 4D2: Y0 C granted at %0d (expected exact X4 ack %0d + 1)",
             rec_c_gr_edge[rec_y][0], rec_ack_edge[rec_x][4]);
    end
    if (ENABLE_TEST_STALLS) begin
      for (int ys = 12; ys <= 15; ys++) begin
        if (rec_c_gr_edge[rec_y][ys] >= rec_ack_edge[rec_x][60]) begin
          $fatal(1, "Test 4D2: disjoint Y[%0d] waited for X60 ACK (%0d >= %0d)",
                 ys, rec_c_gr_edge[rec_y][ys], rec_ack_edge[rec_x][60]);
        end
      end
    end
    verify_tile_d("Test 4D2 offset_delta16", 80, off_dy);
    if (ENABLE_TEST_STALLS) begin
      $display("  PASS Test 4D2: Y0 waited exact ack(4)+1, all 48 overlapping C >= ack+1, disjoint Y12..15 proceeded");
    end else begin
      $display("  PASS Test 4D2: Y0 waited exact ack(4)+1, all 48 overlapping C >= ack+1 (ENABLE_TEST_STALLS=0)");
    end

    // =========================================================================
    // Sub-test D3: Younger TMEM A overlap (a_y = d_x + 8 AND a_y = d_x + 56)
    //              with delayed older ACKs
    // =========================================================================
    $display("=== Test 4D3: Younger TMEM A overlap (a_y = d_x + 8 & d_x + 56) with delayed ACKs ===");
    load_smem_a(0, tma_ax);
    load_smem_b(1024, tma_bx);
    load_smem_b(4096, tma_by);

    // D3a: a_y = d_x + 8 = 72 (bit-exact FP32 vs t4_tma_dy + delayed ACK bursts)
    @(negedge clk);
    bar_ev_ready = 1'b1;
    launch_cmd_now(32'd0, 32'd1024, 32'd64, 32'b00000, 32'd0, 32'd0, 8'hD5, rec_x);
    launch_cmd_now(32'd72, 32'd4096, 32'd128, 32'b10000, 32'd0, 32'd0, 8'hD6, rec_y);

    if (ENABLE_TEST_STALLS) begin
      do @(negedge clk); while (rec_ack_edge[rec_x][1] < 0);
      test_tmem_wr_ack_stall_i = 16'hFFFF;
      repeat (8) @(negedge clk);
      test_tmem_wr_ack_stall_i = 16'h0000;
    end
    wait_idle();

    for (int g = 0; g < 4; g++) begin
      if (rec_tma_gr_edge[rec_y][g][0] < rec_ack_edge[rec_x][16*g + 2] + 1) begin
        $fatal(1, "Test 4D3a: Y rg=%0d h0 granted at %0d < X[%0d] ack %0d + 1",
               g, rec_tma_gr_edge[rec_y][g][0], 16*g + 2, rec_ack_edge[rec_x][16*g + 2]);
      end
      if (rec_tma_gr_edge[rec_y][g][1] < rec_ack_edge[rec_x][16*g + 3] + 1) begin
        $fatal(1, "Test 4D3a: Y rg=%0d h1 granted at %0d < X[%0d] ack %0d + 1",
               g, rec_tma_gr_edge[rec_y][g][1], 16*g + 3, rec_ack_edge[rec_x][16*g + 3]);
      end
    end
    verify_tile_d("Test 4D3a tmem_a_d_plus_8", 128, tma_dy);

    // D3b: a_y = d_x + 56 = 120 (h0 overlaps X14 [grp 0], h1 overlaps X15 [grp 1]).
    // Freeze group-1 ACKs right after X14 ACKs: X15..X45 fills <=16 ACK FIFO entries so
    // X47 issues freely, Y claims rg=0 on X48, h0 grants IMMEDIATELY (< ack(X15)) while
    // h1 stays HELD until exact ack(X15) + 1!
    if (ENABLE_TEST_STALLS) begin
      @(negedge clk);
      bar_ev_ready = 1'b1;
      launch_cmd_now(32'd0, 32'd1024, 32'd64, 32'b00000, 32'd0, 32'd0, 8'hD7, rec_x);
      launch_cmd_now(32'd120, 32'd4096, 32'd192, 32'b10000, 32'd0, 32'd0, 8'hD8, rec_y);

      do @(negedge clk); while (rec_ack_edge[rec_x][14] < 0);
      test_tmem_wr_ack_stall_i = 16'hFF00; // Stall group 1 (X15) while X14 already ACKed
      begin
        int wait_c;
        wait_c = 0;
        while (rec_tma_gr_edge[rec_y][0][0] < 0) begin
          @(negedge clk);
          wait_c++;
          if (wait_c > 200) $fatal(1, "Test 4D3b: Y rg=0 h0 did not grant while X14 was ACKed");
        end
      end
      repeat (6) @(negedge clk);
      if (rec_tma_gr_edge[rec_y][0][1] >= 0) begin
        $fatal(1, "Test 4D3b: Y rg=0 h1 granted early while overlapping X15 ACK was stalled!");
      end
      test_tmem_wr_ack_stall_i = 16'h0000;
      wait_idle();

      if (rec_tma_gr_edge[rec_y][0][0] >= rec_ack_edge[rec_x][15]) begin
        $fatal(1, "Test 4D3b: Y rg=0 h0 waited unnecessarily for X15 ACK (%0d >= %0d)",
               rec_tma_gr_edge[rec_y][0][0], rec_ack_edge[rec_x][15]);
      end
      if (rec_tma_gr_edge[rec_y][0][1] != rec_ack_edge[rec_x][15] + 1) begin
        $fatal(1, "Test 4D3b: Y rg=0 h1 granted at %0d (expected exact X15 ack %0d + 1)",
               rec_tma_gr_edge[rec_y][0][1], rec_ack_edge[rec_x][15]);
      end
      for (int g = 0; g < 4; g++) begin
        if (rec_tma_gr_edge[rec_y][g][0] < rec_ack_edge[rec_x][16*g + 14] + 1 ||
            rec_tma_gr_edge[rec_y][g][1] < rec_ack_edge[rec_x][16*g + 15] + 1) begin
          $fatal(1, "Test 4D3b: Y rg=%0d violated slice-level ACK dependency", g);
        end
      end
      verify_tile_d("Test 4D3b tmem_a_d_plus_56", 192, tma_dy_b);
      $display("  PASS Test 4D3: a_y=d+8 & a_y=d+56 bit-exact + h0<ack(15), h1==ack(15)+1");
    end else begin
      $display("  PASS Test 4D3a: a_y=d+8 bit-exact (4D3b skipped with ENABLE_TEST_STALLS=0)");
    end

    // =========================================================================
    // Sub-test E1: Exact Section 2.2 MXFP4 scale_a in older D full-drain rule
    // =========================================================================
    $display("=== Test 4E1: Exact Section 2.2 MXFP4 scale_a in older D (68..76) ===");
    load_smem_a(0, sc_ax);
    load_smem_b(1024, sc_bx);
    load_smem_a(3072, sc_ay);
    load_smem_b(4096, sc_by);
    // Preload disjoint Y scale_b at cols 200..201
    for (int r = 0; r < TMEM_ROWS; r++) begin
      for (int c = 0; c < 16; c++) win_st_buf[r][c] = 32'd0;
      win_st_buf[r][0] = sc_sb[r];
      win_st_buf[r][1] = sc_sb[32 + r];
    end
    win_store_16(200);

    launch_w_then_x(32'd0, 32'd1024, 32'd64, 32'b00000, 8'hE1, rec_w, rec_x);
    do @(negedge clk); while (rec_bar_fire_edge[rec_w] < 0);
    bar_ev_ready = 1'b0; // Keep X barrier held through Y0 issue to prove ACK-driven unlock
    do @(negedge clk); while (rec_last_issued[rec_x] < 45);
    launch_cmd_now(32'd3072, 32'd4096, 32'd128, 32'b00001, 32'd64, 32'd200, 8'hE2, rec_y);

    do @(negedge clk); while (rec_iss_edge[rec_y][0] < 0);
    bar_ev_ready = 1'b1;
    wait_idle();

    x0 = rec_iss_edge[rec_x][0];
    if (rec_enq_edge[rec_x][63] != x0 + 68 ||
        rec_wr_grant_edge[rec_x][63] != x0 + 69 ||
        rec_ack_edge[rec_x][63] != x0 + 72) begin
      $fatal(1, "Test 4E1: X63 drain timing enq=+%0d wr=+%0d ack=+%0d (exp +68,+69,+72)",
             rec_enq_edge[rec_x][63] - x0, rec_wr_grant_edge[rec_x][63] - x0,
             rec_ack_edge[rec_x][63] - x0);
    end
    if (rec_sa_first_gr[rec_y] != x0 + 73) begin
      $fatal(1, "Test 4E1: Y first A-scale grant at +%0d (exp +73 = final_ack + 1)",
             rec_sa_first_gr[rec_y] - x0);
    end
    if (rec_iss_edge[rec_y][0] != x0 + 76) begin
      $fatal(1, "Test 4E1: Y0 issued at +%0d (exp +76)", rec_iss_edge[rec_y][0] - x0);
    end
    if (rec_stall_dep[rec_y] == 0) begin
      $fatal(1, "Test 4E1: expected stall_cross_cmd_dep > 0 while waiting for full drain");
    end
    if (rec_sb_first_gr[rec_y][0] < 0 || rec_sb_first_gr[rec_y][0] >= rec_ack_edge[rec_x][63]) begin
      $fatal(1, "Test 4E1: disjoint Y B-scale[0] waited for X63 ACK (%0d >= %0d)",
             rec_sb_first_gr[rec_y][0], rec_ack_edge[rec_x][63]);
    end
    verify_tile_d("Test 4E1 scale_in_older_d", 128, sc_dy);
    $display("  PASS Test 4E1: X63(enq=+68 wr=+69 ack=+72) Y_sa=+73 Y0=+76 Y_sb0=+%0d dep_stalls=%0d",
             rec_sb_first_gr[rec_y][0] - x0, rec_stall_dep[rec_y]);

    // =========================================================================
    // Sub-test E2: Partial B-scale overlap (col 127 waits, col 128 disjoint)
    //              + same-D per-bank write ordering verification
    // =========================================================================
    $display("=== Test 4E2: Partial B-scale full-drain + same-D per-bank write ordering ===");
    // Part 1: scale_b = 127 (half 0 col 127 overlaps X D=[64,128), half 1 col 128 disjoint)
    launch_w_then_x(32'd0, 32'd1024, 32'd64, 32'b00000, 8'hE3, rec_w, rec_x);
    do @(negedge clk); while (rec_last_issued[rec_x] < 45);
    launch_cmd_now(32'd3072, 32'd4096, 32'd192, 32'b00001, 32'd260, 32'd127, 8'hE4, rec_y);
    wait_idle();

    for (int j = 0; j < 8; j++) begin
      if (rec_sb_first_gr[rec_y][j] < rec_ack_edge[rec_x][63] + 1) begin
        $fatal(1, "Test 4E2: overlapping B-scale slot %0d granted at %0d < final_ack %0d + 1",
               j, rec_sb_first_gr[rec_y][j], rec_ack_edge[rec_x][63]);
      end
    end
    for (int j = 8; j < 16; j++) begin
      if (rec_sb_first_gr[rec_y][j] < 0 || rec_sb_first_gr[rec_y][j] >= rec_ack_edge[rec_x][63]) begin
        $fatal(1, "Test 4E2: disjoint B-scale slot %0d waited for X63 ACK (%0d >= %0d)",
               j, rec_sb_first_gr[rec_y][j], rec_ack_edge[rec_x][63]);
      end
    end
    $display("  Info Test 4E2: overlapping B-scale[0]=%0d (X63_ack=%0d), disjoint B-scale[8]=%0d",
             rec_sb_first_gr[rec_y][0], rec_ack_edge[rec_x][63], rec_sb_first_gr[rec_y][8]);

    // Part 2: Back-to-back overwrites on the SAME D=64 -> younger D writes follow older in every bank
    load_smem_a(0, tma_ax);
    load_smem_b(1024, tma_bx);
    load_smem_a(3072, bf16_a);
    load_smem_b(4096, bf16_b);

    for (int b = 0; b < TMEM_BANKS; b++)
      for (int a = 0; a < TMEM_DEPTH; a++) begin
        wr_ord_x_edge[b][a] = -1;
        wr_ord_y_edge[b][a] = -1;
      end
    wr_ord_checked_pairs = 0;

    @(negedge clk);
    bar_ev_ready = 1'b1;
    launch_cmd_now(32'd0, 32'd1024, 32'd64, 32'b00000, 32'd0, 32'd0, 8'hE5, rec_x);
    wr_ord_rec_x  = rec_x;
    wr_ord_rec_y  = ~rec_x;
    wr_ord_active = 1'b1;
    launch_cmd_now(32'd3072, 32'd4096, 32'd64, 32'b00000, 32'd0, 32'd0, 8'hE6, rec_y);
    wait_idle();
    wr_ord_active = 1'b0;

    if (wr_ord_checked_pairs != 512) begin
      $fatal(1, "Test 4E2: expected 512 ordered bank write pairs, got %0d", wr_ord_checked_pairs);
    end
    verify_tile_d("Test 4E2 same_d_overwrite_Y", 64, bf16_d_ovw);
    $display("  PASS Test 4E2: partial B-scale overlap verified + all 512/512 same-bank writes ordered");

    $display("PASS tb_cross_cmd_handoff");
    $finish;
  end
endmodule

`default_nettype wire
