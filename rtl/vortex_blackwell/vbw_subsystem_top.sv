// Standalone top-level Vortex Blackwell-style Tensor Core subsystem.
// Integrates the 2-record in-order command queue, per-slice ACK dependency
// tracker, rolling A/B/C operand buffers, 5-stage 8x4 dot array, 8-entry
// credit-managed D writeback engine, 64 KiB 16-bank 1R1W TMEM partition,
// NUM_WIN_PORTS explicit register-window engines, performance counters, and
// cycle-accurate trace taps.

`default_nettype none

module vbw_subsystem_top
  import vbw_pkg::*;
#(
  parameter int NUM_WIN_PORTS      = 1,
  parameter int L_ACK              = DEFAULT_L_ACK,
  parameter int LOCAL_MEM_BYTES    = 65536,
  parameter int BAR_ADDR_W         = 8,
  parameter bit ENABLE_TEST_STALLS = 1'b0
) (
  input  logic                                                      clk,
  input  logic                                                      rst_n,

  // MMA launch interface
  input  logic                                                      cmd_req_valid,
  output logic                                                      cmd_req_ready,
  input  logic                                                      cmd_tmask0,
  input  logic [31:0]                                               cmd_a,
  input  logic [31:0]                                               cmd_b,
  input  logic [31:0]                                               cmd_d,
  input  logic [31:0]                                               cmd_flags,
  input  logic [31:0]                                               cmd_scale_a,
  input  logic [31:0]                                               cmd_scale_b,
  input  logic [31:0]                                               cmd_rs2_reserved,
  input  logic [BAR_ADDR_W-1:0]                                     cmd_bar_addr,
  output logic [31:0]                                               cmd_rsp_status,

  // CTA transaction barrier event output
  output logic                                                      bar_ev_valid,
  input  logic                                                      bar_ev_ready,
  output logic [BAR_ADDR_W-1:0]                                     bar_ev_addr,

  // SMEM 128 B/cycle read port
  output logic                                                      smem_rd_req_valid,
  input  logic                                                      smem_rd_req_ready,
  output logic [8:0]                                                smem_rd_req_line,
  output vbw_smem_tag_t                                             smem_rd_req_tag,
  input  logic                                                      smem_rd_rsp_valid,
  output logic                                                      smem_rd_rsp_ready,
  input  logic [1023:0]                                             smem_rd_rsp_data,
  input  vbw_smem_tag_t                                             smem_rd_rsp_tag,

  // Explicit TMEM register-window ports
  input  logic [NUM_WIN_PORTS-1:0]                                  win_req_valid,
  output logic [NUM_WIN_PORTS-1:0]                                  win_req_ready,
  input  logic [NUM_WIN_PORTS-1:0]                                  win_req_is_store,
  input  logic [NUM_WIN_PORTS-1:0][31:0]                            win_req_tmask,
  input  logic [NUM_WIN_PORTS-1:0][31:0]                            win_req_base,
  input  logic [NUM_WIN_PORTS-1:0]                                  win_req_base_uniform,
  input  logic [NUM_WIN_PORTS-1:0]                                  win_st_beat_valid,
  output logic [NUM_WIN_PORTS-1:0]                                  win_st_beat_ready,
  input  logic [NUM_WIN_PORTS-1:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0]  win_st_beat_data,
  output logic [NUM_WIN_PORTS-1:0]                                  win_st_done_valid,
  input  logic [NUM_WIN_PORTS-1:0]                                  win_st_done_ready,
  output logic [NUM_WIN_PORTS-1:0][31:0]                            win_st_done_status,
  output logic [NUM_WIN_PORTS-1:0]                                  win_ld_beat_valid,
  input  logic [NUM_WIN_PORTS-1:0]                                  win_ld_beat_ready,
  output logic [NUM_WIN_PORTS-1:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0]  win_ld_beat_data,

  // CTA busy status, performance counters, and trace outputs
  output logic                                                      cta_busy_o,
  output vbw_perf_t                                                 perf_o,
  input  logic                                                      perf_clear_i,
  output vbw_trace_t                                                trace_o,

  // Optional per-bank TMEM stall injection hooks (active when ENABLE_TEST_STALLS == 1)
  input  logic [TMEM_BANKS-1:0]                                     test_tmem_rd_stall_i,
  input  logic [TMEM_BANKS-1:0]                                     test_tmem_rd_rsp_stall_i,
  input  logic [TMEM_BANKS-1:0]                                     test_tmem_wr_stall_i,
  input  logic [TMEM_BANKS-1:0]                                     test_tmem_wr_ack_stall_i
);
  localparam int TC_RD_TAG_W  = $bits(vbw_tc_rd_tag_t);
  localparam int TC_WR_TAG_W  = $bits(vbw_tc_wr_tag_t);
  localparam int WIN_RD_TAG_W = 6;
  localparam int WIN_WR_TAG_W = 2;

  // Command queue interconnect
  vbw_cmd_rec_t [NUM_RECORDS-1:0] cmd_rec;
  logic                           cmd_head;
  logic [1:0]                     cmd_count;
  logic                           exec_valid;
  logic                           exec_rec;
  logic [5:0]                     exec_slice;
  logic                           rec_accept_valid;
  logic                           rec_accept_id;
  logic                           rec_accept_malformed;
  logic                           rec_retire_valid;
  logic                           rec_retire_id;
  logic                           bar_ev_rec;
  logic                           cmd_queue_busy;

  // Dependency tracker interconnect
  logic [NUM_RECORDS-1:0][6:0]    acked_prefix;
  logic [NUM_RECORDS-1:0]         acks_done;
  logic                           q_c_rec;
  logic [5:0]                     q_c_slice;
  logic                           q_c_dep_ok;
  logic [A_SLOTS-1:0]             q_a_rec;
  logic [A_SLOTS-1:0][1:0]        q_a_rg;
  logic [A_SLOTS-1:0]             q_a_h0_dep_ok;
  logic [A_SLOTS-1:0]             q_a_h1_dep_ok;
  logic [A_SLOTS-1:0]             q_sa_rec;
  logic [A_SLOTS-1:0]             q_sa_dep_ok;
  logic                           q_sb_rec;
  logic [3:0]                     q_sb_slot;
  logic                           q_sb_dep_ok;
  logic [NUM_RECORDS-1:0][1:0]    sb_half_dep_ok;
  logic                           exec_c_dep_ok;
  logic                           exec_a_h0_dep_ok;
  logic                           exec_a_h1_dep_ok;
  logic                           exec_sa_dep_ok;
  logic                           exec_sb_dep_ok;

  // Dot issue & response interconnect
  logic                           d_credit_avail;
  logic [3:0]                     d_credits;
  logic [NUM_RECORDS-1:0]         d_grants_done;
  logic                           operands_ready;
  logic                           dot_issue_fire;
  logic                           dot_is_fp4;
  logic                           dot_acc_en;
  vbw_slice_tag_t                 dot_tag;
  logic [DOT_ROWS-1:0][255:0]     dot_a;
  logic [DOT_COLS-1:0][255:0]     dot_b;
  logic [DOT_ROWS-1:0][15:0]      dot_sa;
  logic [DOT_COLS-1:0][15:0]      dot_sb;
  logic [DOT_ROWS-1:0][DOT_COLS-1:0][31:0] dot_c;

  logic                           dot_rsp_valid;
  vbw_slice_tag_t                 dot_rsp_tag;
  logic [DOT_ROWS-1:0][DOT_COLS-1:0][31:0] dot_rsp_d;

  // Stall classification and per-client TC TMEM read grants
  logic                           stall_no_d_credit;
  logic                           stall_cross_cmd_dep;
  logic                           stall_missing_operand;
  logic [TMEM_BANKS-1:0]          tc_c_rd_grant;
  logic [TMEM_BANKS-1:0]          tc_a_rd_grant;
  logic [TMEM_BANKS-1:0]          tc_sa_rd_grant;
  logic [TMEM_BANKS-1:0]          tc_sb_rd_grant;

  // TMEM partition TC channels
  logic [TMEM_BANKS-1:0]                   tc_rd_req_valid;
  logic [TMEM_BANKS-1:0]                   tc_rd_req_ready;
  logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]  tc_rd_req_addr;
  logic [TMEM_BANKS-1:0][TC_RD_TAG_W-1:0]  tc_rd_req_tag;
  logic [TMEM_BANKS-1:0]                   tc_rd_rsp_valid;
  logic [TMEM_BANKS-1:0]                   tc_rd_rsp_ready;
  logic [TMEM_BANKS-1:0][TMEM_WORD_W-1:0]  tc_rd_rsp_data;
  logic [TMEM_BANKS-1:0][TC_RD_TAG_W-1:0]  tc_rd_rsp_tag;

  logic [TMEM_BANKS-1:0]                   tc_wr_req_valid;
  logic [TMEM_BANKS-1:0]                   tc_wr_req_ready;
  logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]  tc_wr_req_addr;
  logic [TMEM_BANKS-1:0][TMEM_WORD_W-1:0]  tc_wr_req_data;
  logic [TMEM_BANKS-1:0][3:0]              tc_wr_req_cell_en;
  logic [TMEM_BANKS-1:0][TC_WR_TAG_W-1:0]  tc_wr_req_tag;
  logic [TMEM_BANKS-1:0]                   tc_wr_ack_valid;
  logic [TMEM_BANKS-1:0][TC_WR_TAG_W-1:0]  tc_wr_ack_tag;

  // TMEM partition window channels
  logic [NUM_WIN_PORTS-1:0]                                    win_busy;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                    win_rd_req_valid;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                    win_rd_req_ready;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]   win_rd_req_addr;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][WIN_RD_TAG_W-1:0]  win_rd_req_tag;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                    win_rd_rsp_valid;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                    win_rd_rsp_ready;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][TMEM_WORD_W-1:0]   win_rd_rsp_data;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][WIN_RD_TAG_W-1:0]  win_rd_rsp_tag;

  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                    win_wr_req_valid;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                    win_wr_req_ready;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]   win_wr_req_addr;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][TMEM_WORD_W-1:0]   win_wr_req_data;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][3:0]               win_wr_req_cell_en;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][WIN_WR_TAG_W-1:0]  win_wr_req_tag;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                    win_wr_ack_valid;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                    win_wr_ack_ready;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][WIN_WR_TAG_W-1:0]  win_wr_ack_tag;

  // TMEM partition instrumentation masks
  logic [TMEM_BANKS-1:0]                    tc_rd_grant;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0] win_rd_grant;
  logic [TMEM_BANKS-1:0]                    tc_wr_grant;
  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0] win_wr_grant;
  logic [TMEM_BANKS-1:0]                    same_word_defer;
  logic [TMEM_BANKS-1:0]                    win_rd_grant_or;
  logic [TMEM_BANKS-1:0]                    win_wr_grant_or;

  // ---------------------------------------------------------------------------
  // Submodule instantiations
  // ---------------------------------------------------------------------------
  vbw_cmd_queue #(
    .BAR_ADDR_W     (BAR_ADDR_W),
    .LOCAL_MEM_BYTES(LOCAL_MEM_BYTES)
  ) u_cmd_queue (
    .clk                   (clk),
    .rst_n                 (rst_n),
    .cmd_req_valid         (cmd_req_valid),
    .cmd_req_ready         (cmd_req_ready),
    .cmd_tmask0            (cmd_tmask0),
    .cmd_a                 (cmd_a),
    .cmd_b                 (cmd_b),
    .cmd_d                 (cmd_d),
    .cmd_flags             (cmd_flags),
    .cmd_scale_a           (cmd_scale_a),
    .cmd_scale_b           (cmd_scale_b),
    .cmd_rs2_reserved      (cmd_rs2_reserved),
    .cmd_bar_addr          (cmd_bar_addr),
    .cmd_rsp_status        (cmd_rsp_status),
    .bar_ev_valid          (bar_ev_valid),
    .bar_ev_ready          (bar_ev_ready),
    .bar_ev_addr           (bar_ev_addr),
    .bar_ev_rec_o          (bar_ev_rec),
    .rec_o                 (cmd_rec),
    .head_o                (cmd_head),
    .count_o               (cmd_count),
    .exec_valid_o          (exec_valid),
    .exec_rec_o            (exec_rec),
    .exec_slice_o          (exec_slice),
    .rec_accept_valid_o    (rec_accept_valid),
    .rec_accept_id_o       (rec_accept_id),
    .rec_accept_malformed_o(rec_accept_malformed),
    .rec_retire_valid_o    (rec_retire_valid),
    .rec_retire_id_o       (rec_retire_id),
    .busy_o                (cmd_queue_busy),
    .dot_issue_fire_i      (dot_issue_fire),
    .d_grants_done_i       (d_grants_done),
    .acks_done_i           (acks_done)
  );

  vbw_dep_tracker #(
    .TC_WR_TAG_W(TC_WR_TAG_W)
  ) u_dep_tracker (
    .clk               (clk),
    .rst_n             (rst_n),
    .rec_i             (cmd_rec),
    .head_i            (cmd_head),
    .count_i           (cmd_count),
    .rec_accept_valid_i(rec_accept_valid),
    .rec_accept_id_i   (rec_accept_id),
    .rec_retire_valid_i(rec_retire_valid),
    .rec_retire_id_i   (rec_retire_id),
    .tc_wr_ack_valid_i (tc_wr_ack_valid),
    .tc_wr_ack_tag_i   (tc_wr_ack_tag),
    .acked_prefix_o    (acked_prefix),
    .acks_done_o       (acks_done),
    .q_c_rec_i         (q_c_rec),
    .q_c_slice_i       (q_c_slice),
    .q_c_dep_ok_o      (q_c_dep_ok),
    .q_a_rec_i         (q_a_rec),
    .q_a_rg_i          (q_a_rg),
    .q_a_h0_dep_ok_o   (q_a_h0_dep_ok),
    .q_a_h1_dep_ok_o   (q_a_h1_dep_ok),
    .q_sa_rec_i        (q_sa_rec),
    .q_sa_dep_ok_o     (q_sa_dep_ok),
    .q_sb_rec_i        (q_sb_rec),
    .q_sb_slot_i       (q_sb_slot),
    .q_sb_dep_ok_o     (q_sb_dep_ok),
    .sb_half_dep_ok_o  (sb_half_dep_ok),
    .exec_rec_i        (exec_rec),
    .exec_slice_i      (exec_slice),
    .exec_c_dep_ok_o   (exec_c_dep_ok),
    .exec_a_h0_dep_ok_o(exec_a_h0_dep_ok),
    .exec_a_h1_dep_ok_o(exec_a_h1_dep_ok),
    .exec_sa_dep_ok_o  (exec_sa_dep_ok),
    .exec_sb_dep_ok_o  (exec_sb_dep_ok)
  );

  vbw_operand_buffers #(
    .TC_RD_TAG_W(TC_RD_TAG_W)
  ) u_operand_buffers (
    .clk                    (clk),
    .rst_n                  (rst_n),
    .rec_i                  (cmd_rec),
    .head_i                 (cmd_head),
    .count_i                (cmd_count),
    .exec_valid_i           (exec_valid),
    .exec_rec_i             (exec_rec),
    .exec_slice_i           (exec_slice),
    .rec_accept_valid_i     (rec_accept_valid),
    .rec_accept_id_i        (rec_accept_id),
    .rec_accept_malformed_i (rec_accept_malformed),
    .q_c_rec_o              (q_c_rec),
    .q_c_slice_o            (q_c_slice),
    .q_c_dep_ok_i           (q_c_dep_ok),
    .q_a_rec_o              (q_a_rec),
    .q_a_rg_o               (q_a_rg),
    .q_a_h0_dep_ok_i        (q_a_h0_dep_ok),
    .q_a_h1_dep_ok_i        (q_a_h1_dep_ok),
    .q_sa_rec_o             (q_sa_rec),
    .q_sa_dep_ok_i          (q_sa_dep_ok),
    .q_sb_rec_o             (q_sb_rec),
    .q_sb_slot_o            (q_sb_slot),
    .q_sb_dep_ok_i          (q_sb_dep_ok),
    .sb_half_dep_ok_i       (sb_half_dep_ok),
    .exec_c_dep_ok_i        (exec_c_dep_ok),
    .exec_a_h0_dep_ok_i     (exec_a_h0_dep_ok),
    .exec_a_h1_dep_ok_i     (exec_a_h1_dep_ok),
    .exec_sa_dep_ok_i       (exec_sa_dep_ok),
    .exec_sb_dep_ok_i       (exec_sb_dep_ok),
    .smem_req_valid         (smem_rd_req_valid),
    .smem_req_ready         (smem_rd_req_ready),
    .smem_req_line          (smem_rd_req_line),
    .smem_req_tag           (smem_rd_req_tag),
    .smem_rsp_valid         (smem_rd_rsp_valid),
    .smem_rsp_ready         (smem_rd_rsp_ready),
    .smem_rsp_data          (smem_rd_rsp_data),
    .smem_rsp_tag           (smem_rd_rsp_tag),
    .tc_rd_req_valid        (tc_rd_req_valid),
    .tc_rd_req_ready        (tc_rd_req_ready),
    .tc_rd_req_addr         (tc_rd_req_addr),
    .tc_rd_req_tag          (tc_rd_req_tag),
    .tc_rd_rsp_valid        (tc_rd_rsp_valid),
    .tc_rd_rsp_ready        (tc_rd_rsp_ready),
    .tc_rd_rsp_data         (tc_rd_rsp_data),
    .tc_rd_rsp_tag          (tc_rd_rsp_tag),
    .d_credit_avail_i       (d_credit_avail),
    .operands_ready_o       (operands_ready),
    .dot_issue_fire_o       (dot_issue_fire),
    .dot_is_fp4_o           (dot_is_fp4),
    .dot_acc_en_o           (dot_acc_en),
    .dot_tag_o              (dot_tag),
    .dot_a_o                (dot_a),
    .dot_b_o                (dot_b),
    .dot_sa_o               (dot_sa),
    .dot_sb_o               (dot_sb),
    .dot_c_o                (dot_c),
    .stall_no_d_credit_o    (stall_no_d_credit),
    .stall_cross_cmd_dep_o  (stall_cross_cmd_dep),
    .stall_missing_operand_o(stall_missing_operand),
    .tc_c_rd_grant_o        (tc_c_rd_grant),
    .tc_a_rd_grant_o        (tc_a_rd_grant),
    .tc_sa_rd_grant_o       (tc_sa_rd_grant),
    .tc_sb_rd_grant_o       (tc_sb_rd_grant)
  );

  vbw_dot_array u_dot_array (
    .clk       (clk),
    .rst_n     (rst_n),
    .req_valid (dot_issue_fire),
    .req_is_fp4(dot_is_fp4),
    .req_acc_en(dot_acc_en),
    .req_tag   (dot_tag),
    .req_a     (dot_a),
    .req_b     (dot_b),
    .req_sa    (dot_sa),
    .req_sb    (dot_sb),
    .req_c     (dot_c),
    .rsp_valid (dot_rsp_valid),
    .rsp_tag   (dot_rsp_tag),
    .rsp_d     (dot_rsp_d)
  );

  vbw_d_writeback #(
    .TC_WR_TAG_W(TC_WR_TAG_W)
  ) u_d_writeback (
    .clk               (clk),
    .rst_n             (rst_n),
    .dot_issue_fire_i  (dot_issue_fire),
    .credit_avail_o    (d_credit_avail),
    .credits_o         (d_credits),
    .rec_accept_valid_i(rec_accept_valid),
    .rec_accept_id_i   (rec_accept_id),
    .rec_retire_valid_i(rec_retire_valid),
    .rec_retire_id_i   (rec_retire_id),
    .d_grants_done_o   (d_grants_done),
    .dot_rsp_valid_i   (dot_rsp_valid),
    .dot_rsp_tag_i     (dot_rsp_tag),
    .dot_rsp_data_i    (dot_rsp_d),
    .tc_wr_req_valid   (tc_wr_req_valid),
    .tc_wr_req_ready   (tc_wr_req_ready),
    .tc_wr_req_addr    (tc_wr_req_addr),
    .tc_wr_req_data    (tc_wr_req_data),
    .tc_wr_req_cell_en (tc_wr_req_cell_en),
    .tc_wr_req_tag     (tc_wr_req_tag)
  );

  vbw_tmem_partition #(
    .L_ACK             (L_ACK),
    .NUM_WIN_PORTS     (NUM_WIN_PORTS),
    .TC_RD_TAG_W       (TC_RD_TAG_W),
    .TC_WR_TAG_W       (TC_WR_TAG_W),
    .WIN_RD_TAG_W      (WIN_RD_TAG_W),
    .WIN_WR_TAG_W      (WIN_WR_TAG_W),
    .ENABLE_TEST_STALLS(ENABLE_TEST_STALLS)
  ) u_tmem_partition (
    .clk                (clk),
    .rst_n              (rst_n),
    .tc_rd_req_valid    (tc_rd_req_valid),
    .tc_rd_req_ready    (tc_rd_req_ready),
    .tc_rd_req_addr     (tc_rd_req_addr),
    .tc_rd_req_tag      (tc_rd_req_tag),
    .tc_rd_rsp_valid    (tc_rd_rsp_valid),
    .tc_rd_rsp_ready    (tc_rd_rsp_ready),
    .tc_rd_rsp_data     (tc_rd_rsp_data),
    .tc_rd_rsp_tag      (tc_rd_rsp_tag),
    .tc_wr_req_valid    (tc_wr_req_valid),
    .tc_wr_req_ready    (tc_wr_req_ready),
    .tc_wr_req_addr     (tc_wr_req_addr),
    .tc_wr_req_data     (tc_wr_req_data),
    .tc_wr_req_cell_en  (tc_wr_req_cell_en),
    .tc_wr_req_tag      (tc_wr_req_tag),
    .tc_wr_ack_valid    (tc_wr_ack_valid),
    .tc_wr_ack_ready    ({TMEM_BANKS{1'b1}}),
    .tc_wr_ack_tag      (tc_wr_ack_tag),
    .win_rd_req_valid   (win_rd_req_valid),
    .win_rd_req_ready   (win_rd_req_ready),
    .win_rd_req_addr    (win_rd_req_addr),
    .win_rd_req_tag     (win_rd_req_tag),
    .win_rd_rsp_valid   (win_rd_rsp_valid),
    .win_rd_rsp_ready   (win_rd_rsp_ready),
    .win_rd_rsp_data    (win_rd_rsp_data),
    .win_rd_rsp_tag     (win_rd_rsp_tag),
    .win_wr_req_valid   (win_wr_req_valid),
    .win_wr_req_ready   (win_wr_req_ready),
    .win_wr_req_addr    (win_wr_req_addr),
    .win_wr_req_data    (win_wr_req_data),
    .win_wr_req_cell_en (win_wr_req_cell_en),
    .win_wr_req_tag     (win_wr_req_tag),
    .win_wr_ack_valid   (win_wr_ack_valid),
    .win_wr_ack_ready   (win_wr_ack_ready),
    .win_wr_ack_tag     (win_wr_ack_tag),
    .test_rd_stall_i    (test_tmem_rd_stall_i),
    .test_rd_rsp_stall_i(test_tmem_rd_rsp_stall_i),
    .test_wr_stall_i    (test_tmem_wr_stall_i),
    .test_wr_ack_stall_i(test_tmem_wr_ack_stall_i),
    .tc_rd_grant_o      (tc_rd_grant),
    .win_rd_grant_o     (win_rd_grant),
    .tc_wr_grant_o      (tc_wr_grant),
    .win_wr_grant_o     (win_wr_grant),
    .same_word_defer_o  (same_word_defer)
  );

  for (genvar gp = 0; gp < NUM_WIN_PORTS; gp++) begin : gen_win
    vbw_tmem_window #(
      .WIN_RD_TAG_W(WIN_RD_TAG_W),
      .WIN_WR_TAG_W(WIN_WR_TAG_W)
    ) u_win (
      .clk             (clk),
      .rst_n           (rst_n),
      .req_valid       (win_req_valid[gp]),
      .req_ready       (win_req_ready[gp]),
      .req_is_store    (win_req_is_store[gp]),
      .req_tmask       (win_req_tmask[gp]),
      .req_base        (win_req_base[gp]),
      .req_base_uniform(win_req_base_uniform[gp]),
      .st_beat_valid   (win_st_beat_valid[gp]),
      .st_beat_ready   (win_st_beat_ready[gp]),
      .st_beat_data    (win_st_beat_data[gp]),
      .st_done_valid   (win_st_done_valid[gp]),
      .st_done_ready   (win_st_done_ready[gp]),
      .st_done_status  (win_st_done_status[gp]),
      .ld_beat_valid   (win_ld_beat_valid[gp]),
      .ld_beat_ready   (win_ld_beat_ready[gp]),
      .ld_beat_data    (win_ld_beat_data[gp]),
      .busy_o          (win_busy[gp]),
      .rd_req_valid    (win_rd_req_valid[gp]),
      .rd_req_ready    (win_rd_req_ready[gp]),
      .rd_req_addr     (win_rd_req_addr[gp]),
      .rd_req_tag      (win_rd_req_tag[gp]),
      .rd_rsp_valid    (win_rd_rsp_valid[gp]),
      .rd_rsp_ready    (win_rd_rsp_ready[gp]),
      .rd_rsp_data     (win_rd_rsp_data[gp]),
      .rd_rsp_tag      (win_rd_rsp_tag[gp]),
      .wr_req_valid    (win_wr_req_valid[gp]),
      .wr_req_ready    (win_wr_req_ready[gp]),
      .wr_req_addr     (win_wr_req_addr[gp]),
      .wr_req_data     (win_wr_req_data[gp]),
      .wr_req_cell_en  (win_wr_req_cell_en[gp]),
      .wr_req_tag      (win_wr_req_tag[gp]),
      .wr_ack_valid    (win_wr_ack_valid[gp]),
      .wr_ack_ready    (win_wr_ack_ready[gp]),
      .wr_ack_tag      (win_wr_ack_tag[gp])
    );
  end

  // ---------------------------------------------------------------------------
  // CTA busy flag, cycle trace tap, and performance counter accumulation
  // ---------------------------------------------------------------------------
  assign cta_busy_o = cmd_queue_busy || (|win_busy);

  always_comb begin
    win_rd_grant_or = '0;
    win_wr_grant_or = '0;
    for (int p = 0; p < NUM_WIN_PORTS; p++) begin
      win_rd_grant_or = win_rd_grant_or | win_rd_grant[p];
      win_wr_grant_or = win_wr_grant_or | win_wr_grant[p];
    end
  end

  logic smem_req_fire;
  logic smem_rsp_fire;
  logic bar_ev_fire;
  logic no_issue_cycle;

  assign smem_req_fire  = smem_rd_req_valid && smem_rd_req_ready;
  assign smem_rsp_fire  = smem_rd_rsp_valid && smem_rd_rsp_ready;
  assign bar_ev_fire    = bar_ev_valid && bar_ev_ready;
  assign no_issue_cycle = exec_valid && !dot_issue_fire;

  always_comb begin
    trace_o.dot_issue_valid           = dot_issue_fire;
    trace_o.dot_issue_rec             = exec_rec;
    trace_o.dot_issue_slice           = exec_slice;
    trace_o.d_enq_valid               = dot_rsp_valid;
    trace_o.d_enq_rec                 = dot_rsp_tag.rec_id;
    trace_o.d_enq_slice               = dot_rsp_tag.slice_idx;
    trace_o.d_wr_grant_mask           = tc_wr_grant;
    trace_o.d_wr_ack_mask             = tc_wr_ack_valid;
    trace_o.tc_c_rd_grant_mask        = tc_c_rd_grant;
    trace_o.tc_a_rd_grant_mask        = tc_a_rd_grant;
    trace_o.tc_sa_rd_grant_mask       = tc_sa_rd_grant;
    trace_o.tc_sb_rd_grant_mask       = tc_sb_rd_grant;
    trace_o.win_rd_grant_mask         = win_rd_grant_or;
    trace_o.win_wr_grant_mask         = win_wr_grant_or;
    trace_o.tmem_rd_grant_mask        = tc_rd_grant | win_rd_grant_or;
    trace_o.tmem_wr_grant_mask        = tc_wr_grant | win_wr_grant_or;
    trace_o.tmem_same_word_defer_mask = same_word_defer;
    trace_o.smem_req_fire             = smem_req_fire;
    trace_o.smem_req_tag              = smem_rd_req_tag;
    trace_o.smem_rsp_fire             = smem_rsp_fire;
    trace_o.smem_rsp_tag              = smem_rd_rsp_tag;
    trace_o.bar_ev_fire               = bar_ev_fire;
    trace_o.bar_ev_rec                = bar_ev_rec;
  end

  function automatic logic [31:0] popcount16(input logic [TMEM_BANKS-1:0] mask);
    logic [4:0] cnt;
    cnt = 5'd0;
    for (int i = 0; i < TMEM_BANKS; i++) begin
      cnt = cnt + {4'd0, mask[i]};
    end
    return {27'd0, cnt};
  endfunction

  vbw_perf_t perf_q;
  assign perf_o = perf_q;

  always_ff @(posedge clk) begin
    if (!rst_n || perf_clear_i) begin
      perf_q <= '0;
    end else begin
      perf_q.tmem_rd_grants_c         <= perf_q.tmem_rd_grants_c
                                         + popcount16(tc_c_rd_grant);
      perf_q.tmem_rd_grants_a         <= perf_q.tmem_rd_grants_a
                                         + popcount16(tc_a_rd_grant);
      perf_q.tmem_rd_grants_sa        <= perf_q.tmem_rd_grants_sa
                                         + popcount16(tc_sa_rd_grant);
      perf_q.tmem_rd_grants_sb        <= perf_q.tmem_rd_grants_sb
                                         + popcount16(tc_sb_rd_grant);
      perf_q.tmem_rd_grants_win       <= perf_q.tmem_rd_grants_win
                                         + popcount16(win_rd_grant_or);
      perf_q.tmem_wr_grants_d         <= perf_q.tmem_wr_grants_d
                                         + popcount16(tc_wr_grant);
      perf_q.tmem_wr_grants_win       <= perf_q.tmem_wr_grants_win
                                         + popcount16(win_wr_grant_or);
      perf_q.tmem_rw_same_word_defers <= perf_q.tmem_rw_same_word_defers
                                         + popcount16(same_word_defer);
      perf_q.smem_rd_grants_a         <= perf_q.smem_rd_grants_a
                                         + {31'd0, smem_req_fire && !smem_rd_req_tag.is_b};
      perf_q.smem_rd_grants_b         <= perf_q.smem_rd_grants_b
                                         + {31'd0, smem_req_fire && smem_rd_req_tag.is_b};
      perf_q.dot_issue_beats          <= perf_q.dot_issue_beats
                                         + {31'd0, dot_issue_fire};
      perf_q.active_cycles            <= perf_q.active_cycles
                                         + {31'd0, cmd_queue_busy};
      perf_q.no_issue_cycles          <= perf_q.no_issue_cycles
                                         + {31'd0, no_issue_cycle};
      perf_q.stall_missing_operand    <= perf_q.stall_missing_operand
                                         + {31'd0, stall_missing_operand};
      perf_q.stall_cross_cmd_dep      <= perf_q.stall_cross_cmd_dep
                                         + {31'd0, stall_cross_cmd_dep};
      perf_q.stall_no_d_credit        <= perf_q.stall_no_d_credit
                                         + {31'd0, stall_no_d_credit};
    end
  end

  logic _unused_ok;
  assign _unused_ok = &{1'b0, acked_prefix, d_credits, operands_ready};

`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (rst_n) begin
      assert ((tc_c_rd_grant | tc_a_rd_grant | tc_sa_rd_grant | tc_sb_rd_grant) == tc_rd_grant)
        else $error("vbw_subsystem_top: per-client TC read grant union != tc_rd_grant");
    end
  end
`endif
endmodule

`default_nettype wire
