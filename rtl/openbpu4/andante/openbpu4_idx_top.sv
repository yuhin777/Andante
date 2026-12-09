// A job owns one immutable descriptor and one barrier lock. Responses from
// the dot pipe and L2 always land in space reserved before issue.
module openbpu4_idx_top import openbpu4_pkg::*; #(
  parameter int unsigned DOT_P = 4
) (
  input logic clk, rst_n, platform_rst_n, launch_clear_i, abort_i, cta_active_i, cta_clear,
  input logic [63:0] ddr_bytes_i,
  input logic idx_probe_req,
  output logic idx_probe_done, idx_probe_ok,
  input logic idx_start_valid,
  input idx_start_t idx_start,
  input logic idx_probe_abort,
  output logic idx_busy_o, idx_drained_o, idx_arrive_valid,
  output logic [3:0] idx_arrive_slot,
  output logic idx_smem_rd_req_valid,
  input logic idx_smem_rd_req_ready,
  output logic [8:0] idx_smem_rd_req,
  input logic idx_smem_rd_rsp_valid,
  input logic [1023:0] idx_smem_rd_rsp,
  output logic idx_smem_wr_valid,
  input logic idx_smem_wr_ready,
  output idx_smem_wr_req_t idx_smem_wr,
  input logic idx_smem_wr_ack_valid,
  output logic idx_fp4_beat_valid,
  input logic idx_fp4_beat_ready,
  output logic [289+304*DOT_P-1:0] idx_fp4_beat,
  input logic idx_fp4_rsp_valid,
  input logic [17+32*DOT_P-1:0] idx_fp4_rsp,
  output logic idx_rd_req_valid,
  input logic idx_rd_req_ready,
  output idx_l2_rd_req_t idx_rd_req,
  input logic idx_rd_rsp_valid,
  output logic idx_rd_rsp_ready,
  input idx_l2_rd_rsp_t idx_rd_rsp,
  output logic idx_err_valid_o,
  output idx_fault_info_t idx_fault_info_o,
  input logic idx_step1_reject_i, native_k16_fire_i, native_k64_fire_i, idx_waiter_wake_i,
  output idx_perf_t idx_perf_o,
  output idx_totals_t idx_totals_o
);
  logic job_init_valid, grp_exec_start, grp_exec_done;
  idx_job_cfg_t job_cfg;
  logic grp_fetch_req_valid, grp_fetch_req_ready, setup_ready;
  idx_grp_req_t grp_fetch_req, grp_exec_cfg;
  logic [1:0] slot_busy, slot_ready, slot_release, msa_free, msa_release;
  logic fetch_drained, issue_drained, reduce_drained, select_drained;
  idx_num_fault_t issue_fault, reduce_fault;
  logic csa_rsv_valid, csa_rsv_ready;
  idx_csa_rsv_t csa_rsv_payload;
  logic exp_row_start, exp_word_valid, exp_row_done;
  logic [3:0] exp_row_idx;
  logic [4:0] exp_word_idx;
  logic [31:0] exp_word_data;
  logic operand_rd, dot_rsp_valid, alloc_valid, alloc_par;
  logic [6:0] operand_addr;
  logic [511:0] operand_data;
  logic [1:0] hi_free;
  logic [32*DOT_P-1:0] weights;
  logic [17+33*DOT_P-1:0] dot_rsp;
  logic blk_valid, rank_valid, rank_last;
  idx_msa_blk_t blk;
  logic [5:0] max_addr;
  logic [31:0] max_data, rank_data;

  idx_ctrl_perf_t ctrl_perf;
  idx_fetch_perf_t fetch_perf;
  idx_issue_perf_t issue_perf;
  idx_select_perf_t select_perf;
  logic [3:0] ctrl_stall;
  logic [1:0] fetch_stall;
  logic [2:0] issue_stall, useful_lanes;
  logic key_rsp, sel_close, sel_merge;
  logic [9:0] winners;

  openbpu4_idx_ctrl #(.DOT_P(DOT_P)) ctrl (
    .clk, .rst_n, .platform_rst_n, .launch_clear_i, .abort_i, .cta_active_i, .cta_clear,
    .ddr_bytes_i, .idx_probe_req, .idx_probe_done, .idx_probe_ok, .idx_start_valid,
    .idx_start, .idx_probe_abort, .idx_busy_o, .idx_drained_o, .idx_arrive_valid,
    .idx_arrive_slot, .idx_smem_rd_req_valid, .idx_smem_rd_req_ready, .idx_smem_rd_req,
    .idx_smem_rd_rsp_valid, .idx_smem_rd_rsp, .idx_smem_wr_valid, .idx_smem_wr_ready,
    .idx_smem_wr, .idx_smem_wr_ack_valid, .job_init_valid, .job_cfg,
    .grp_fetch_req_valid, .grp_fetch_req_ready, .grp_fetch_req,
    .setup_ready_i(setup_ready), .slot_ready_i(slot_ready), .slot_busy_i(slot_busy),
    .fetch_drained_i(fetch_drained), .grp_exec_start, .grp_exec_cfg,
    .grp_exec_done_i(grp_exec_done), .msa_bank_ready_i(msa_free),
    .issue_num_fault_i(issue_fault), .reduce_num_fault_i(reduce_fault),
    .issue_drained_i(issue_drained), .reduce_drained_i(reduce_drained),
    .csa_rsv_valid, .csa_rsv_ready, .csa_rsv_payload, .select_drained_i(select_drained),
    .exp_row_start, .exp_row_idx, .exp_word_valid, .exp_word_idx, .exp_word_data,
    .exp_row_done_i(exp_row_done), .idx_err_valid_o, .idx_fault_info_o,
    .idx_ctrl_perf_o(ctrl_perf), .ctrl_stall_mask_o(ctrl_stall)
  );

  openbpu4_idx_fetch #(.DOT_P(DOT_P)) fetch (
    .clk, .rst_n, .cta_active_i, .cta_clear, .job_init_valid, .job_cfg,
    .grp_fetch_req_valid, .grp_fetch_req_ready, .grp_fetch_req,
    .setup_ready_o(setup_ready), .slot_ready_o(slot_ready), .slot_busy_o(slot_busy),
    .fetch_drained_o(fetch_drained), .slot_release_i(slot_release),
    .op_sram_rd_en_i(operand_rd), .op_sram_rd_addr_i(operand_addr),
    .op_sram_rd_data_o(operand_data), .idx_rd_req_valid, .idx_rd_req_ready,
    .idx_rd_req, .idx_rd_rsp_valid, .idx_rd_rsp_ready, .idx_rd_rsp,
    .idx_fetch_perf_o(fetch_perf), .fetch_stall_mask_o(fetch_stall), .key_rsp_o(key_rsp)
  );

  openbpu4_idx_issue #(.DOT_P(DOT_P)) issue (
    .clk, .rst_n, .abort_i, .cta_active_i, .cta_clear, .job_init_valid, .job_cfg,
    .grp_exec_start, .grp_exec_cfg, .issue_num_fault_o(issue_fault),
    .issue_drained_o(issue_drained), .op_sram_rd_en_o(operand_rd),
    .op_sram_rd_addr_o(operand_addr), .op_sram_rd_data_i(operand_data),
    .idx_fp4_beat_valid, .idx_fp4_beat, .idx_fp4_beat_ready, .idx_fp4_rsp_valid,
    .idx_fp4_rsp, .hi_bank_free_i(hi_free), .hi_bank_alloc_valid_o(alloc_valid),
    .hi_bank_alloc_par_o(alloc_par), .hi_bank_weights_o(weights),
    .dot_rsp_valid_o(dot_rsp_valid), .dot_rsp_o(dot_rsp), .idx_issue_perf_o(issue_perf),
    .useful_lanes_inc_o(useful_lanes), .issue_stall_mask_o(issue_stall)
  );

  openbpu4_idx_reduce #(.DOT_P(DOT_P)) reduce (
    .clk, .rst_n, .cta_clear, .job_init_valid, .job_cfg, .grp_exec_start, .grp_exec_cfg,
    .grp_exec_done_o(grp_exec_done), .reduce_num_fault_o(reduce_fault),
    .reduce_drained_o(reduce_drained), .slot_release_o(slot_release),
    .hi_bank_free_o(hi_free), .hi_bank_alloc_valid_i(alloc_valid),
    .hi_bank_alloc_par_i(alloc_par), .hi_bank_weights_i(weights),
    .dot_rsp_valid_i(dot_rsp_valid), .dot_rsp_i(dot_rsp), .msa_bank_free_o(msa_free),
    .msa_blk_ready_valid_o(blk_valid), .msa_blk_ready_o(blk), .msa_max_rd_addr_i(max_addr),
    .msa_max_rd_data_o(max_data), .msa_bank_rel_i(msa_release),
    .csa_rank_wr_valid_o(rank_valid), .csa_rank_wr_last_grp_o(rank_last),
    .csa_rank_wr_data_o(rank_data)
  );

  openbpu4_idx_select #(.DOT_P(DOT_P)) select_ids (
    .clk, .rst_n, .cta_active_i, .cta_clear, .job_init_valid, .job_cfg,
    .csa_rsv_valid_i(csa_rsv_valid), .csa_rsv_ready_o(csa_rsv_ready),
    .csa_rsv_payload_i(csa_rsv_payload), .exp_row_start_i(exp_row_start),
    .exp_row_idx_i(exp_row_idx), .exp_word_valid_o(exp_word_valid),
    .exp_word_idx_o(exp_word_idx), .exp_word_data_o(exp_word_data),
    .exp_row_done_o(exp_row_done), .select_drained_o(select_drained),
    .msa_blk_ready_valid_i(blk_valid), .msa_blk_ready_i(blk), .msa_max_rd_addr_o(max_addr),
    .msa_max_rd_data_i(max_data), .msa_bank_rel_o(msa_release),
    .csa_rank_wr_valid_i(rank_valid), .csa_rank_wr_last_grp_i(rank_last),
    .csa_rank_wr_data_i(rank_data), .sel_close_o(sel_close), .sel_merge_o(sel_merge),
    .sel_winners_o(winners), .idx_select_perf_o(select_perf)
  );

  logic req_fire, rsp_fire, dot_fire, wr_fire, count_job_q;
  logic [6:0] reasons, stalls;
  logic [6:0][63:0] stall_counts_q;
  logic [63:0] step1_q, requests_q, replies_q, wide_q, fp4_q, overlap_q;
  logic [63:0] cycle_q;
  idx_totals_t increments;
  idx_time_t times_q;

  assign req_fire = idx_rd_req_valid && idx_rd_req_ready;
  assign rsp_fire = idx_rd_rsp_valid && idx_rd_rsp_ready;
  assign dot_fire = idx_fp4_beat_valid && idx_fp4_beat_ready;
  assign wr_fire = idx_smem_wr_valid && idx_smem_wr_ready;

  // A late prefetch is charged only when it actually blocks the scan.
  always_comb begin
    reasons = {ctrl_stall[3] && fetch_stall[1], ctrl_stall[3] && fetch_stall[0],
               issue_stall[2] || (ctrl_stall[3] && !(|fetch_stall)),
               issue_stall[1], ctrl_stall[2] || issue_stall[0], ctrl_stall[1:0]};
    stalls = '0;
    for (int i = 0; i < 7; i++)
      if (reasons[i]) stalls = 7'b1 << i;

    increments = '0;
    increments[23] = 64'(idx_start_valid);
    increments[22] = 64'(idx_step1_reject_i || idx_probe_abort);
    increments[21] = 64'(req_fire);
    increments[20] = 64'(rsp_fire);
    increments[19] = 64'(req_fire) << 6;
    increments[18] = 64'(rsp_fire) << 6;
    increments[17] = 64'(dot_fire);
    increments[16] = 64'(useful_lanes);
    increments[15] = 64'(native_k16_fire_i);
    increments[14] = 64'(native_k64_fire_i);
    increments[13] = 64'(native_k16_fire_i && dot_fire);
    increments[12] = 64'(grp_exec_start);
    increments[11] = 64'(sel_merge && job_cfg.mode == 2'd1);
    increments[10] = 64'(winners);
    increments[9] = 64'(wr_fire);
    increments[8] = 64'(idx_smem_wr_ack_valid);
    increments[7] = 64'(idx_arrive_valid);
    for (int i = 0; i < 7; i++) increments[i] = 64'(stalls[i]);
  end

  // Run totals also include work accepted between CTAs. Preserve the prefix
  // preceding a fault, even when reset cancels the current edge.
  always_ff @(posedge clk) begin
    if (!platform_rst_n || launch_clear_i) begin
      idx_totals_o <= '0;
      cycle_q <= 64'd1;
    end else if (rst_n) begin
      cycle_q <= cycle_q + 64'd1;
      for (int i = 0; i < 24; i++) idx_totals_o[i] <= idx_totals_o[i] + increments[i];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      step1_q <= '0;
      requests_q <= '0;
      replies_q <= '0;
      wide_q <= '0;
      fp4_q <= '0;
      overlap_q <= '0;
      stall_counts_q <= '0;
      times_q <= '0;
      count_job_q <= 1'b0;
    end else if (cta_active_i) begin
      step1_q <= step1_q + 64'(idx_step1_reject_i);
      requests_q <= requests_q + increments[21];
      replies_q <= replies_q + increments[20];
      wide_q <= wide_q + increments[15];
      fp4_q <= fp4_q + increments[14];
      overlap_q <= overlap_q + increments[13];
      for (int i = 0; i < 7; i++) stall_counts_q[i] <= stall_counts_q[i] + increments[i];
      if (idx_start_valid) begin
        times_q <= {cycle_q, 576'd0};
        count_job_q <= 1'b1;
      end else if (count_job_q) begin
        if (key_rsp) begin
          if (times_q.ts_first_key_rsp == 0) times_q.ts_first_key_rsp <= cycle_q;
          times_q.ts_last_key_rsp <= cycle_q;
        end
        if (dot_fire) begin
          if (times_q.ts_first_dot_issue == 0) times_q.ts_first_dot_issue <= cycle_q;
          times_q.ts_last_dot_issue <= cycle_q;
        end
        if (sel_close) times_q.ts_last_sel_close <= cycle_q;
        if (sel_merge) times_q.ts_last_sel_merge <= cycle_q;
        if (wr_fire) times_q.ts_last_smem_grant <= cycle_q;
        if (idx_smem_wr_ack_valid) times_q.ts_last_smem_ack <= cycle_q;
        if (idx_waiter_wake_i) times_q.ts_barrier_wake <= cycle_q;
        if (idx_arrive_valid) count_job_q <= 1'b0;
      end
    end
  end

  assign idx_perf_o = {ctrl_perf.idx_accept_cnt, ctrl_perf.idx_reject_cnt + step1_q,
                       requests_q, replies_q, fetch_perf.l2_rd_req_bytes, fetch_perf.l2_rd_rsp_bytes,
                       issue_perf.k64_fires, issue_perf.useful_lanes, wide_q, fp4_q, overlap_q,
                       ctrl_perf.idx_groups_cnt, select_perf.csa_regions_done, select_perf.winner_count,
                       ctrl_perf.idx_smem_wr_cnt, ctrl_perf.idx_smem_ack_cnt, ctrl_perf.idx_arrive_cnt,
                       stall_counts_q, times_q, reasons};

`ifndef SYNTHESIS
  // Trace the original edges, even for jobs that a later submission in
  // the same CTA will replace in the timestamp bank. %m identifies the hart.
  always_ff @(posedge clk) begin
    if ($test$plusargs("idx-trace") && platform_rst_n && !launch_clear_i) begin
      if (rst_n && idx_start_valid)
        $display("%m cycle=%0d admit slot=%0d dest=%0d mode=%0d keys=%0d",
                 cycle_q, idx_start.slot, idx_start.dest, job_cfg.mode, job_cfg.live_keys_j);
      if (rst_n && (key_rsp || dot_fire || sel_close || sel_merge || wr_fire || idx_smem_wr_ack_valid))
        $display("%m cycle=%0d key=%b dot=%b k16=%b close=%b merge=%b grant=%b ack=%b arrive=%b wake=%b",
                 cycle_q, key_rsp, dot_fire, native_k16_fire_i, sel_close, sel_merge, wr_fire,
                 idx_smem_wr_ack_valid, idx_arrive_valid, idx_waiter_wake_i);
      if (idx_err_valid_o) $display("%m cycle=%0d numeric=%h", cycle_q, idx_fault_info_o);
    end
  end
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |-> idx_drained_o && !(|increments));
  assert property (@(posedge clk) disable iff (!rst_n) dot_fire |-> !native_k64_fire_i);
  assert property (@(posedge clk) disable iff (!rst_n)
                   idx_arrive_valid |-> idx_smem_wr_ack_valid && idx_busy_o);
  assert property (@(posedge clk) disable iff (!rst_n)
                   idx_arrive_valid |=> !idx_busy_o);
  assert property (@(posedge clk) disable iff (!platform_rst_n || launch_clear_i)
                   abort_i |-> !(idx_rd_req_valid || idx_fp4_beat_valid || idx_arrive_valid));
`endif
endmodule
