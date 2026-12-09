// One immutable descriptor, two Key slots and one outstanding SMEM transaction.
module openbpu4_idx_ctrl import openbpu4_pkg::*;
#(parameter int unsigned DOT_P = 4) (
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
  output logic job_init_valid,
  output idx_job_cfg_t job_cfg,
  output logic grp_fetch_req_valid,
  input logic grp_fetch_req_ready,
  output idx_grp_req_t grp_fetch_req,
  input logic setup_ready_i,
  input logic [1:0] slot_ready_i, slot_busy_i,
  input logic fetch_drained_i,
  output logic grp_exec_start,
  output idx_grp_req_t grp_exec_cfg,
  input logic grp_exec_done_i,
  input logic [1:0] msa_bank_ready_i,
  input idx_num_fault_t issue_num_fault_i, reduce_num_fault_i,
  input logic issue_drained_i, reduce_drained_i,
  output logic csa_rsv_valid,
  input logic csa_rsv_ready,
  output idx_csa_rsv_t csa_rsv_payload,
  input logic select_drained_i,
  output logic exp_row_start,
  output logic [3:0] exp_row_idx,
  input logic exp_word_valid,
  input logic [4:0] exp_word_idx,
  input logic [31:0] exp_word_data,
  input logic exp_row_done_i,
  output logic idx_err_valid_o,
  output idx_fault_info_t idx_fault_info_o,
  output idx_ctrl_perf_t idx_ctrl_perf_o,
  output logic [3:0] ctrl_stall_mask_o
);
  typedef enum logic [3:0] {
    ST_IDLE, ST_PROBE_RD, ST_PROBE_CHK, ST_PROBE_WAIT, ST_SETUP, ST_FILL, ST_SCAN,
    ST_FINISH, ST_EXPORT_BUILD, ST_EXPORT_WR, ST_PUBLISH
  } state_t;
  state_t state_q;
  logic [1023:0] desc_snap_q, out_row_buf_q;
  logic probe_rd_sent_q, probe_acc_ok_q;
  logic [2:0] probe_chk_step_q;
  logic [19:0] probe_j_q;
  logic [7:0] mode, rows;
  logic [31:0] q0, capacity;
  logic [32:0] q_avail;
  logic [6:0] vectors;
  logic [19:0] live_keys;
  logic hdr_ok, plane_ok, plane_used;
  logic [63:0] plane_base;
  logic [64:0] span, ddr_end;
  logic [3:0] active_slot_q, row_idx_q, exp_last_row_q;
  logic dest_q, exp_started_q, wr_granted_q, exec_active_q;
  logic [15:0] exec_group_q, candidate;
  logic run, all_drained, rd_fire, wr_fire, fetch_fire;
  logic has_candidate, has_next, slot_blocked, candidate_ready, sink_ready;
  logic err_latched_q;
  idx_fault_info_t idx_fault_info_q;
  idx_num_fault_t win_fault;

  // Raw detection remains live when the cluster cancels transfers on this edge.
  always_comb begin
    win_fault = reduce_num_fault_i;
    if (issue_num_fault_i.valid && (!reduce_num_fault_i.valid ||
        (issue_num_fault_i[24:0] <= reduce_num_fault_i[24:0]))) begin
      win_fault = issue_num_fault_i;
    end
    idx_err_valid_o = platform_rst_n && !launch_clear_i && !err_latched_q &&
                      (issue_num_fault_i.valid || reduce_num_fault_i.valid);
    idx_fault_info_o = idx_err_valid_o ? {desc_snap_q[127:96], win_fault[24:0]} :
                                         idx_fault_info_q;
  end
  always_ff @(posedge clk) begin
    if (!platform_rst_n || launch_clear_i) begin
      err_latched_q <= 1'b0;
      idx_fault_info_q <= '0;
    end else if (idx_err_valid_o) begin
      err_latched_q <= 1'b1;
      idx_fault_info_q <= idx_fault_info_o;
    end
  end

  assign run = rst_n && !cta_clear && !abort_i && !idx_err_valid_o;
  assign mode = desc_snap_q[23:16];
  assign rows = desc_snap_q[31:24];
  assign q0 = desc_snap_q[63:32];
  assign capacity = desc_snap_q[95:64];
  assign q_avail = ({1'b0, q0} + 33'd1) >> 2;

  always_comb begin
    hdr_ok = desc_snap_q[15:0] == 16'd1 && mode <= 8'd2 &&
             (mode == 8'd0 ? (rows >= 8'd1 && rows <= 8'd32) : rows == 8'd1) &&
             (mode == 8'd1 ? capacity <= 32'd131072 : capacity == 32'd0) &&
             {1'b0, q0} + {25'd0, rows} <= 33'd524288 &&
             (mode != 8'd0 || {2'd0, q0[6:0]} + {1'b0, rows} <= 9'd128) &&
             (mode != 8'd2 || q0 == 32'd383) && desc_snap_q[1023:448] == '0;
    vectors = mode == 8'd1 ? 7'd64 : {1'b0, rows[5:0]};
    case (mode)
      8'd1: live_keys = {1'b0, capacity} <= q_avail ? capacity[19:0] : q_avail[19:0];
      8'd2: live_keys = 20'd384;
      default: live_keys = {1'b0, q0[18:7], 7'd0};
    endcase
    job_cfg.mode = mode[1:0];
    job_cfg.rows = rows[5:0];
    job_cfg.last_chunk = 5'((vectors - 7'd1) >> $clog2(DOT_P));
    job_cfg.forced_block = mode == 8'd1 ? 12'd0 : q0[18:7];
    job_cfg.total_groups = 16'(({1'b0, probe_j_q} + 21'd15) >> 4);
    job_cfg.live_keys_j = probe_j_q;
    job_cfg.qval_line = desc_snap_q[191:134];
    job_cfg.qscale_line = desc_snap_q[255:198];
    job_cfg.weight_line = desc_snap_q[319:262];
    job_cfg.kval_line = desc_snap_q[383:326];
    job_cfg.kscale_line = desc_snap_q[447:390];
  end

  // Select the plane before adding its padded extent. Equality at the end is legal.
  always_comb begin
    plane_used = 1'b1;
    case (probe_chk_step_q)
      3'd1: begin
        plane_base = desc_snap_q[191:128];
        span = (({58'd0, vectors} + 65'd7) & ~65'd7) << 6;
      end
      3'd2: begin
        plane_base = desc_snap_q[255:192];
        plane_used = mode != 8'd2;
        span = (({58'd0, vectors} + 65'd15) & ~65'd15) << 2;
      end
      3'd3: begin
        plane_base = desc_snap_q[319:256];
        plane_used = mode == 8'd1;
        span = 65'd256;
      end
      3'd4: begin
        plane_base = desc_snap_q[383:320];
        span = (({45'd0, probe_j_q} + 65'd31) & ~65'd31) << 6;
      end
      default: begin
        plane_base = desc_snap_q[447:384];
        plane_used = mode != 8'd2;
        span = (({45'd0, probe_j_q} + 65'd15) & ~65'd15) << 2;
      end
    endcase
    ddr_end = {1'b0, DdrBase} + {1'b0, ddr_bytes_i};
    plane_ok = (!plane_used || probe_j_q == '0) ? plane_base == '0 :
               (plane_base[5:0] == '0 && plane_base >= DdrBase &&
                {1'b0, plane_base} + span <= ddr_end);
  end

  function automatic idx_grp_req_t group_request(input logic [15:0] g, input logic [19:0] j);
    logic [19:0] left;
    left = j - {g, 4'd0};
    return {g, g[0], left >= 20'd16 ? 5'd16 : left[4:0]};
  endfunction

  assign all_drained = fetch_drained_i && issue_drained_i && reduce_drained_i && select_drained_i;
  assign idx_drained_o = state_q == ST_IDLE && !idx_busy_o && all_drained;
  assign idx_probe_done = state_q == ST_PROBE_WAIT;
  assign idx_probe_ok = idx_probe_done && probe_acc_ok_q;
  assign job_init_valid = run && idx_start_valid && idx_probe_ok;
  assign idx_smem_rd_req = 9'd511;
  assign idx_smem_rd_req_valid = run && state_q == ST_PROBE_RD && !probe_rd_sent_q;
  assign rd_fire = idx_smem_rd_req_valid && idx_smem_rd_req_ready;
  assign exp_row_start = run && state_q == ST_EXPORT_BUILD && !exp_started_q;
  assign exp_row_idx = row_idx_q;
  assign idx_smem_wr.row = 9'd448 + {4'd0, dest_q, row_idx_q};
  assign idx_smem_wr.data = out_row_buf_q;
  assign idx_smem_wr_valid = run && state_q == ST_EXPORT_WR && !wr_granted_q;
  assign wr_fire = idx_smem_wr_valid && idx_smem_wr_ready;
  assign idx_arrive_valid = run && state_q == ST_PUBLISH && idx_smem_wr_ack_valid;
  assign idx_arrive_slot = active_slot_q;

  // Reservation payload depends only on registered state. The current slot stays
  // owned through retirement, so its reuse never depends on a release bypass.
  assign has_candidate = state_q == ST_FILL || (state_q == ST_SCAN && !exec_active_q);
  assign candidate = state_q == ST_FILL ? 16'd0 : exec_group_q + 16'd1;
  assign grp_exec_cfg = group_request(candidate, probe_j_q);
  assign has_next = candidate + 16'd1 < job_cfg.total_groups;
  assign slot_blocked = has_next && slot_busy_i[~candidate[0]];
  assign candidate_ready = has_candidate && issue_drained_i && slot_ready_i[candidate[0]];
  assign csa_rsv_payload = {{12'd0, candidate, 4'd0}, grp_exec_cfg.live};
  assign csa_rsv_valid = run && candidate_ready && !slot_blocked && mode == 8'd1;
  assign sink_ready = mode == 8'd1 ? csa_rsv_ready :
                      (candidate[2:0] != '0 || msa_bank_ready_i[candidate[3]]);
  assign grp_exec_start = run && candidate_ready && !slot_blocked && sink_ready;
  assign grp_fetch_req = group_request(state_q == ST_SETUP ? 16'd0 : candidate + 16'd1, probe_j_q);
  assign grp_fetch_req_valid = (run && state_q == ST_SETUP && setup_ready_i) ||
                               (grp_exec_start && has_next);
  assign fetch_fire = grp_fetch_req_valid && grp_fetch_req_ready;

  always_comb begin
    ctrl_stall_mask_o = '0;
    if (run) begin
      ctrl_stall_mask_o[3] = (state_q == ST_SETUP && !setup_ready_i) ||
                            (has_candidate && !slot_ready_i[candidate[0]]);
      ctrl_stall_mask_o[2] = (candidate_ready && !slot_blocked && !sink_ready) ||
                            (state_q == ST_FINISH && (!reduce_drained_i || !select_drained_i));
      ctrl_stall_mask_o[1] = (idx_smem_rd_req_valid && !idx_smem_rd_req_ready) ||
                            (idx_smem_wr_valid && !idx_smem_wr_ready);
      ctrl_stall_mask_o[0] = (state_q == ST_SETUP && setup_ready_i && !grp_fetch_req_ready) ||
                            (candidate_ready && slot_blocked);
    end
  end

  always_ff @(posedge clk) begin
    if (!run) begin
      state_q <= ST_IDLE;
      idx_busy_o <= 1'b0;
      probe_rd_sent_q <= 1'b0;
      probe_chk_step_q <= '0;
      probe_acc_ok_q <= 1'b0;
      probe_j_q <= '0;
      active_slot_q <= '0;
      dest_q <= 1'b0;
      exec_active_q <= 1'b0;
      exec_group_q <= '0;
      row_idx_q <= '0;
      exp_last_row_q <= '0;
      exp_started_q <= 1'b0;
      wr_granted_q <= 1'b0;
    end else begin
      case (state_q)
        ST_IDLE: if (idx_probe_req) begin
          state_q <= ST_PROBE_RD;
          probe_acc_ok_q <= 1'b0;
        end
        ST_PROBE_RD: begin
          if (rd_fire) probe_rd_sent_q <= 1'b1;
          if (probe_rd_sent_q && idx_smem_rd_rsp_valid) begin
            desc_snap_q <= idx_smem_rd_rsp;
            probe_rd_sent_q <= 1'b0;
            probe_chk_step_q <= '0;
            state_q <= ST_PROBE_CHK;
          end
        end
        ST_PROBE_CHK: begin
          if (probe_chk_step_q == '0) begin
            probe_j_q <= hdr_ok ? live_keys : '0;
            probe_acc_ok_q <= hdr_ok;
          end else begin
            probe_acc_ok_q <= probe_acc_ok_q && plane_ok;
          end
          if (probe_chk_step_q == 3'd5) state_q <= ST_PROBE_WAIT;
          else probe_chk_step_q <= probe_chk_step_q + 3'd1;
        end
        ST_PROBE_WAIT: begin
          if (idx_probe_abort) state_q <= ST_IDLE;
          else if (job_init_valid) begin
            idx_busy_o <= 1'b1;
            active_slot_q <= idx_start.slot;
            dest_q <= idx_start.dest;
            row_idx_q <= '0;
            exp_started_q <= 1'b0;
            wr_granted_q <= 1'b0;
            exec_active_q <= 1'b0;
            exp_last_row_q <= mode == 8'd1 ? 4'd15 : 4'((job_cfg.rows - 6'd1) >> 1);
            state_q <= probe_j_q == '0 ? ST_EXPORT_BUILD : ST_SETUP;
          end
        end
        ST_SETUP: if (fetch_fire) state_q <= ST_FILL;
        ST_FILL, ST_SCAN: begin
          if (grp_exec_start) begin
            exec_group_q <= candidate;
            exec_active_q <= 1'b1;
            state_q <= ST_SCAN;
          end else if (exec_active_q && grp_exec_done_i) begin
            exec_active_q <= 1'b0;
            if (exec_group_q + 16'd1 == job_cfg.total_groups) state_q <= ST_FINISH;
          end
        end
        ST_FINISH: if (all_drained) state_q <= ST_EXPORT_BUILD;
        ST_EXPORT_BUILD: begin
          if (exp_row_start) exp_started_q <= 1'b1;
          if (exp_word_valid) out_row_buf_q[{exp_word_idx, 5'd0} +: 32] <= exp_word_data;
          if (exp_row_done_i) state_q <= ST_EXPORT_WR;
        end
        ST_EXPORT_WR: begin
          if (wr_fire) begin
            wr_granted_q <= 1'b1;
            if (row_idx_q == exp_last_row_q) state_q <= ST_PUBLISH;
          end else if (wr_granted_q && idx_smem_wr_ack_valid) begin
            row_idx_q <= row_idx_q + 4'd1;
            wr_granted_q <= 1'b0;
            exp_started_q <= 1'b0;
            state_q <= ST_EXPORT_BUILD;
          end
        end
        ST_PUBLISH: if (idx_arrive_valid) begin
          idx_busy_o <= 1'b0;
          wr_granted_q <= 1'b0;
          state_q <= ST_IDLE;
        end
        default: state_q <= ST_IDLE;
      endcase
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) idx_ctrl_perf_o <= '0;
    else if (run && cta_active_i) begin
      if (job_init_valid) idx_ctrl_perf_o.idx_accept_cnt <= idx_ctrl_perf_o.idx_accept_cnt + 64'd1;
      if (idx_probe_abort) idx_ctrl_perf_o.idx_reject_cnt <= idx_ctrl_perf_o.idx_reject_cnt + 64'd1;
      if (grp_exec_start) idx_ctrl_perf_o.idx_groups_cnt <= idx_ctrl_perf_o.idx_groups_cnt + 64'd1;
      if (rd_fire) idx_ctrl_perf_o.idx_smem_rd_cnt <= idx_ctrl_perf_o.idx_smem_rd_cnt + 64'd1;
      if (wr_fire) idx_ctrl_perf_o.idx_smem_wr_cnt <= idx_ctrl_perf_o.idx_smem_wr_cnt + 64'd1;
      if (idx_smem_wr_ack_valid)
        idx_ctrl_perf_o.idx_smem_ack_cnt <= idx_ctrl_perf_o.idx_smem_ack_cnt + 64'd1;
      if (idx_arrive_valid) idx_ctrl_perf_o.idx_arrive_cnt <= idx_ctrl_perf_o.idx_arrive_cnt + 64'd1;
      if (ctrl_stall_mask_o[3])
        idx_ctrl_perf_o.stall_setup_fetch_cycles <= idx_ctrl_perf_o.stall_setup_fetch_cycles + 64'd1;
      if (ctrl_stall_mask_o[2])
        idx_ctrl_perf_o.stall_sink_cycles <= idx_ctrl_perf_o.stall_sink_cycles + 64'd1;
      if (ctrl_stall_mask_o[1])
        idx_ctrl_perf_o.stall_smem_grant_cycles <= idx_ctrl_perf_o.stall_smem_grant_cycles + 64'd1;
    end
  end

`ifndef SYNTHESIS
  assert property (@(posedge clk) disable iff (!run) idx_probe_req |-> state_q == ST_IDLE);
  assert property (@(posedge clk) disable iff (!run) idx_start_valid |-> idx_probe_ok);
  assert property (@(posedge clk) disable iff (!run) idx_probe_done && !idx_start_valid &&
                   !idx_probe_abort |=> idx_probe_done && $stable(idx_probe_ok));
  assert property (@(posedge clk) disable iff (!run) grp_exec_start && has_next |-> fetch_fire);
  assert property (@(posedge clk) disable iff (!run) grp_exec_done_i |-> exec_active_q);
  assert property (@(posedge clk) disable iff (!run) idx_smem_wr_valid && !idx_smem_wr_ready
                   |=> idx_smem_wr_valid && $stable(idx_smem_wr));
  assert property (@(posedge clk) disable iff (!run) exp_word_valid |->
                   state_q == ST_EXPORT_BUILD && exp_row_done_i == (exp_word_idx == 5'd31));
  assert property (@(posedge clk) disable iff (!run) idx_arrive_valid |=> idx_drained_o);
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |-> idx_drained_o);
  assert property (@(posedge clk) disable iff (!platform_rst_n || launch_clear_i)
                   idx_err_valid_o |=> err_latched_q && idx_fault_info_q == $past(idx_fault_info_o));
  assert property (@(posedge clk) (abort_i || idx_err_valid_o) |->
                   !(idx_smem_rd_req_valid || idx_smem_wr_valid || grp_fetch_req_valid ||
                     grp_exec_start || csa_rsv_valid || exp_row_start || idx_arrive_valid || job_init_valid));
`endif
endmodule
