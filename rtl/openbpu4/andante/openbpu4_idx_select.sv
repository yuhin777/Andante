// Stable selection in logical ID order. MSA removes the last minimum, while
// CSA discards the earliest cutoff ties during its final compaction pass.
module openbpu4_idx_select import openbpu4_pkg::*;
#(parameter int unsigned DOT_P = 4) (
  input logic clk, rst_n, cta_active_i, cta_clear,
  input logic job_init_valid,
  input idx_job_cfg_t job_cfg,
  input logic csa_rsv_valid_i,
  output logic csa_rsv_ready_o,
  input idx_csa_rsv_t csa_rsv_payload_i,
  input logic exp_row_start_i,
  input logic [3:0] exp_row_idx_i,
  output logic exp_word_valid_o,
  output logic [4:0] exp_word_idx_o,
  output logic [31:0] exp_word_data_o,
  output logic exp_row_done_o, select_drained_o,
  input logic msa_blk_ready_valid_i,
  input idx_msa_blk_t msa_blk_ready_i,
  output logic [5:0] msa_max_rd_addr_o,
  input logic [31:0] msa_max_rd_data_i,
  output logic [1:0] msa_bank_rel_o,
  input logic csa_rank_wr_valid_i, csa_rank_wr_last_grp_i,
  input logic [31:0] csa_rank_wr_data_i,
  output logic sel_close_o, sel_merge_o,
  output logic [9:0] sel_winners_o,
  output idx_select_perf_t idx_select_perf_o
);
  typedef enum logic [2:0] {MSA_IDLE, MSA_SCAN, MSA_CONTROL, MSA_SHIFT, MSA_APPEND} msa_state_t;
  typedef enum logic [1:0] {REG_FREE, REG_FILLING, REG_QUEUED, REG_MERGING} region_t;
  typedef enum logic [2:0] {MERGE_IDLE, DIRECT, HISTOGRAM, BIN_WALK, COMPACT} merge_state_t;
  logic run, init;
  logic [1:0] mode_q;
  logic [5:0] rows_q;
  logic [11:0] forced_q;
  logic [9:0] w_len_q;

  // A synthetic export constant occupies a pipeline slot just like a memory
  // read, but leaves both read ports idle.
  (* ram_style = "block" *) logic [63:0] winners [512];
  (* ram_style = "block" *) logic [31:0] ranks [512];
  logic w_rd_en, w_wr_en, r_rd_en, r_wr_en;
  logic [8:0] w_rd_addr, w_wr_addr, r_rd_addr, r_wr_addr;
  logic [63:0] w_wr_data, w_rd_q, cap_q;
  logic [31:0] r_rd_q, rd_value_q;
  logic rd_valid_q, rd_w_q, rd_r_q, cap_valid_q;
  logic [9:0] rd_index, rd_index_q, cap_idx_q;

  msa_state_t msa_state_q;
  idx_msa_blk_t block_q;
  logic [31:0][3:0] msa_len_q;
  logic [2:0][31:0] diag_max_q;
  logic [4:0] row_q, msa_idx_q;
  logic [3:0] cap, row_len, worst_idx_q;
  logic [31:0] canon, new_rank, new_rank_q, worst_rank_q, worst_rank;
  logic take_worst, bypass, grow, last_msa_item, row_done, bank_done;

  region_t reg_state_q [2];
  logic [1:0][31:0] reg_base_id_q;
  logic [1:0][8:0] rsv_cnt_q, wr_cnt_q;
  logic fill_reg_q, merge_ptr_q;
  logic [9:0] reserved_sum;
  logic rsv_fire, close_region, merge_start, merge_done;

  merge_state_t merge_state_q;
  logic [9:0] merge_idx_q, rank_offset, wr_idx_q, k_rem_q, discard_rem_q;
  logic [10:0] n;
  logic [9:0] stream_len;
  logic [2:0] pass_q;
  logic [3:0] bin_q, digit;
  logic [4:0] digit_shift;
  logic [31:0] prefix_q, prefix_mask, cutoff_q;
  logic [15:0][9:0] hist_bin_q;
  logic found_q, prefix_match, last_merge_item, merge_read, keep, discard_tie;

  logic exp_active_q, exp_issue, exp_stored;
  logic [5:0] exp_pos_q;
  logic [3:0] exp_row_q, exp_row;
  logic [4:0] exp_col, exp_half;
  logic [8:0] exp_addr;
  logic [31:0] exp_const;

  assign run = rst_n && !cta_clear;
  assign init = !run || job_init_valid;
  assign select_drained_o = msa_state_q == MSA_IDLE && merge_state_q == MERGE_IDLE &&
                            reg_state_q[0] == REG_FREE && reg_state_q[1] == REG_FREE &&
                            !exp_active_q && !rd_valid_q && !cap_valid_q;
  assign sel_close_o = run && (msa_blk_ready_valid_i || close_region);
  assign sel_merge_o = run && (bank_done || merge_done);
  assign sel_winners_o = run && exp_row_start_i && exp_row_idx_i == '0 ? w_len_q : 10'd0;

  // For MSA the total of all row lengths is the number of historical winners.
  always_ff @(posedge clk) begin
    if (init) begin
      mode_q <= run ? job_cfg.mode : '0;
      rows_q <= run ? job_cfg.rows : '0;
      forced_q <= run ? job_cfg.forced_block : '0;
      w_len_q <= '0;
    end else if (grow) begin
      w_len_q <= w_len_q + 10'd1;
    end else if (merge_done) begin
      w_len_q <= merge_state_q == DIRECT ? n[9:0] : 10'd512;
    end
  end

  // The bank remains frozen until the last row has committed or rejected.
  assign msa_max_rd_addr_o = {block_q.bank, row_q};
  assign canon = msa_max_rd_data_i == 32'h8000_0000 ? 32'd0 : msa_max_rd_data_i;
  assign new_rank = canon[31] ? ~canon : (canon ^ 32'h8000_0000);
  assign cap = mode_q == 2'd2 ? 4'd1 : 4'd15;
  assign row_len = msa_len_q[row_q];
  assign bypass = mode_q == 2'd2 && block_q.block == 12'd2;
  assign grow = msa_state_q == MSA_SCAN && !bypass && row_len < cap;
  assign take_worst = cap_idx_q == '0 || cap_q[63:32] <= worst_rank_q;
  assign worst_rank = take_worst ? cap_q[63:32] : worst_rank_q;
  assign last_msa_item = cap_valid_q && cap_idx_q == {6'd0, cap} - 10'd1;
  assign row_done = msa_state_q == MSA_APPEND ||
                    (msa_state_q == MSA_SCAN &&
                     (bypass || grow || (last_msa_item && new_rank_q <= worst_rank)));
  assign bank_done = row_done && {1'b0, row_q} + 6'd1 == block_q.rows;
  assign msa_bank_rel_o = run && bank_done ? (2'b01 << block_q.bank) : 2'b00;

  always_ff @(posedge clk) begin
    if (init) begin
      msa_state_q <= MSA_IDLE;
      msa_len_q <= '0;
      diag_max_q <= '0;
      row_q <= '0;
      msa_idx_q <= '0;
    end else begin
      if (msa_blk_ready_valid_i) begin
        block_q <= msa_blk_ready_i;
        row_q <= '0;
        msa_idx_q <= '0;
        msa_state_q <= MSA_SCAN;
      end
      if (msa_state_q == MSA_SCAN && msa_idx_q == '0) begin
        new_rank_q <= new_rank;
        if (mode_q == 2'd2) diag_max_q[block_q.block[1:0]] <= canon;
      end
      if (grow) msa_len_q[row_q] <= row_len + 4'd1;
      if (row_done) begin
        row_q <= row_q + 5'd1;
        msa_idx_q <= '0;
        msa_state_q <= bank_done ? MSA_IDLE : MSA_SCAN;
      end else begin
        case (msa_state_q)
          MSA_SCAN: begin
            if (w_rd_en) msa_idx_q <= msa_idx_q + 5'd1;
            if (cap_valid_q && take_worst) begin
              worst_idx_q <= cap_idx_q[3:0];
              worst_rank_q <= cap_q[63:32];
            end
            if (last_msa_item) msa_state_q <= MSA_CONTROL;
          end
          MSA_CONTROL: begin
            msa_idx_q <= '0;
            msa_state_q <= MSA_SHIFT;
          end
          MSA_SHIFT: begin
            if (w_rd_en) msa_idx_q <= msa_idx_q + 5'd1;
            if (last_msa_item) msa_state_q <= MSA_APPEND;
          end
          default: ;
        endcase
      end
    end
  end

  // A closing fill region and a completing merge can advance independently.
  // Each pointer moves once even on a full final region.
  assign reserved_sum = {1'b0, rsv_cnt_q[fill_reg_q]} + {5'd0, csa_rsv_payload_i.count};
  assign csa_rsv_ready_o = run && (reg_state_q[fill_reg_q] == REG_FREE ||
                                   reg_state_q[fill_reg_q] == REG_FILLING) && reserved_sum <= 10'd256;
  assign rsv_fire = csa_rsv_valid_i && csa_rsv_ready_o;
  assign r_wr_en = run && csa_rank_wr_valid_i;
  assign r_wr_addr = {fill_reg_q, wr_cnt_q[fill_reg_q][7:0]};
  assign close_region = r_wr_en && (wr_cnt_q[fill_reg_q] == 9'd255 || csa_rank_wr_last_grp_i);
  assign merge_start = merge_state_q == MERGE_IDLE && reg_state_q[merge_ptr_q] == REG_QUEUED;
  assign merge_done = last_merge_item && (merge_state_q == DIRECT || merge_state_q == COMPACT);
  always_ff @(posedge clk) begin
    if (init) begin
      fill_reg_q <= 1'b0;
      merge_ptr_q <= 1'b0;
      reg_state_q[0] <= REG_FREE;
      reg_state_q[1] <= REG_FREE;
      rsv_cnt_q <= '0;
      wr_cnt_q <= '0;
    end else begin
      if (rsv_fire) begin
        if (reg_state_q[fill_reg_q] == REG_FREE) begin
          reg_base_id_q[fill_reg_q] <= csa_rsv_payload_i.base_id;
          reg_state_q[fill_reg_q] <= REG_FILLING;
        end
        rsv_cnt_q[fill_reg_q] <= reserved_sum[8:0];
      end
      if (r_wr_en) wr_cnt_q[fill_reg_q] <= wr_cnt_q[fill_reg_q] + 9'd1;
      if (close_region) begin
        reg_state_q[fill_reg_q] <= REG_QUEUED;
        fill_reg_q <= ~fill_reg_q;
      end
      if (merge_start) reg_state_q[merge_ptr_q] <= REG_MERGING;
      if (merge_done) begin
        reg_state_q[merge_ptr_q] <= REG_FREE;
        rsv_cnt_q[merge_ptr_q] <= '0;
        wr_cnt_q[merge_ptr_q] <= '0;
        merge_ptr_q <= ~merge_ptr_q;
      end
    end
  end

  // A direct append reads only the incoming ranks. Each radix pass instead
  // scans old winners followed by new ranks in increasing ID order.
  assign n = {1'b0, w_len_q} + {2'b0, wr_cnt_q[merge_ptr_q]};
  assign stream_len = merge_state_q == DIRECT ? {1'b0, wr_cnt_q[merge_ptr_q]} : n[9:0];
  assign rank_offset = merge_state_q == DIRECT ? merge_idx_q : merge_idx_q - w_len_q;
  assign merge_read = (merge_state_q == DIRECT || merge_state_q == HISTOGRAM ||
                       merge_state_q == COMPACT) && merge_idx_q < stream_len;
  assign last_merge_item = cap_valid_q && cap_idx_q + 10'd1 == stream_len;
  assign digit_shift = {~pass_q, 2'd0};
  assign digit = cap_q[{1'b1, digit_shift} +: 4];
  assign prefix_mask = ~(32'hffff_ffff >> {pass_q, 2'd0});
  assign prefix_match = ((cap_q[63:32] ^ prefix_q) & prefix_mask) == '0;
  assign discard_tie = cap_q[63:32] == cutoff_q && discard_rem_q != '0;
  assign keep = cap_q[63:32] >= cutoff_q && !discard_tie;

  always_ff @(posedge clk) begin
    if (init) begin
      merge_state_q <= MERGE_IDLE;
      merge_idx_q <= '0;
      hist_bin_q <= '0;
      wr_idx_q <= '0;
      pass_q <= '0;
      bin_q <= '0;
      prefix_q <= '0;
      found_q <= 1'b0;
      k_rem_q <= '0;
      discard_rem_q <= '0;
    end else begin
      if (merge_read) merge_idx_q <= merge_idx_q + 10'd1;
      case (merge_state_q)
        MERGE_IDLE: if (merge_start) begin
          merge_state_q <= (n <= 11'd512) ? DIRECT : HISTOGRAM;
          merge_idx_q <= '0;
          pass_q <= '0;
          k_rem_q <= 10'd512;
          prefix_q <= '0;
          found_q <= 1'b0;
        end
        DIRECT: if (merge_done) merge_state_q <= MERGE_IDLE;
        HISTOGRAM: begin
          if (cap_valid_q && prefix_match) hist_bin_q[digit] <= hist_bin_q[digit] + 10'd1;
          if (last_merge_item) begin
            bin_q <= 4'd15;
            merge_state_q <= BIN_WALK;
          end
        end
        BIN_WALK: begin
          // Walk every bin, including those below the selected digit. On the
          // last pass save the number of low-ID ties to remove immediately.
          hist_bin_q[bin_q] <= '0;
          if (!found_q) begin
            if (hist_bin_q[bin_q] < k_rem_q) k_rem_q <= k_rem_q - hist_bin_q[bin_q];
            else begin
              found_q <= 1'b1;
              prefix_q[digit_shift +: 4] <= bin_q;
              if (pass_q == 3'd7) begin
                cutoff_q <= {prefix_q[31:4], bin_q};
                discard_rem_q <= hist_bin_q[bin_q] - k_rem_q;
              end
            end
          end
          if (bin_q != '0) bin_q <= bin_q - 4'd1;
          else begin
            found_q <= 1'b0;
            merge_idx_q <= '0;
            if (pass_q == 3'd7) begin
              wr_idx_q <= '0;
              merge_state_q <= COMPACT;
            end else begin
              pass_q <= pass_q + 3'd1;
              merge_state_q <= HISTOGRAM;
            end
          end
        end
        COMPACT: if (cap_valid_q) begin
          if (discard_tie) discard_rem_q <= discard_rem_q - 10'd1;
          if (keep) wr_idx_q <= wr_idx_q + 10'd1;
          if (merge_done) merge_state_q <= MERGE_IDLE;
        end
        default: merge_state_q <= MERGE_IDLE;
      endcase
    end
  end

  // Word zero issues on the start edge. Keep ownership through the delayed
  // word 31 so the controller never sees a gap during the two drain edges.
  assign exp_issue = run && (exp_row_start_i || (exp_active_q && exp_pos_q < 6'd32));
  assign exp_row = exp_row_start_i ? exp_row_idx_i : exp_row_q;
  assign exp_col = exp_row_start_i ? 5'd0 : exp_pos_q[4:0];
  assign exp_half = {exp_row, exp_col[4]};
  assign exp_word_valid_o = run && exp_active_q && cap_valid_q;
  assign exp_word_idx_o = cap_idx_q[4:0];
  assign exp_word_data_o = cap_q[31:0];
  assign exp_row_done_o = exp_word_valid_o && exp_word_idx_o == 5'd31;
  always_comb begin
    exp_stored = 1'b0;
    exp_addr = {exp_row, exp_col};
    exp_const = 32'hffff_ffff;
    case (mode_q)
      2'd0: if ({1'b0, exp_half} < rows_q) begin
        exp_stored = exp_col[3:0] < msa_len_q[exp_half];
        if (exp_col[3:0] == msa_len_q[exp_half]) exp_const = {20'd0, forced_q};
      end
      2'd1: exp_stored = {1'b0, exp_addr} < w_len_q;
      default: begin
        if (exp_col == '0) exp_stored = w_len_q != '0;
        if (exp_col == 5'd1) exp_const = 32'd2;
        if (exp_col >= 5'd16 && exp_col <= 5'd18) exp_const = diag_max_q[exp_col[1:0]];
        if (exp_col >= 5'd19) exp_const = '0;
      end
    endcase
  end
  always_ff @(posedge clk) begin
    if (init) begin
      exp_active_q <= 1'b0;
      exp_pos_q <= '0;
    end else if (exp_row_start_i) begin
      exp_active_q <= 1'b1;
      exp_row_q <= exp_row_idx_i;
      exp_pos_q <= 6'd1;
    end else if (exp_issue) exp_pos_q <= exp_pos_q + 6'd1;
    else if (exp_row_done_o) exp_active_q <= 1'b0;
  end

  // The three phases are exclusive. Delayed shifts and compaction writes
  // trail the source cursor, preserving the unread suffix in place.
  always_comb begin
    w_rd_en = 1'b0;
    r_rd_en = 1'b0;
    w_wr_en = 1'b0;
    w_rd_addr = '0;
    r_rd_addr = {merge_ptr_q, rank_offset[7:0]};
    w_wr_addr = '0;
    w_wr_data = '0;
    rd_index = '0;
    if (run && msa_state_q != MSA_IDLE) begin
      rd_index = {5'd0, msa_idx_q};
      w_rd_addr = {row_q, msa_idx_q[3:0]};
      w_rd_en = (msa_state_q == MSA_SHIFT || (msa_state_q == MSA_SCAN && !bypass && !grow)) &&
                msa_idx_q < {1'b0, cap};
      if (grow) begin
        w_wr_en = 1'b1;
        w_wr_addr = {row_q, row_len};
        w_wr_data = {new_rank, 20'd0, block_q.block};
      end else if (msa_state_q == MSA_SHIFT && cap_valid_q && cap_idx_q[3:0] > worst_idx_q) begin
        w_wr_en = 1'b1;
        w_wr_addr = {row_q, cap_idx_q[3:0]} - 9'd1;
        w_wr_data = cap_q;
      end else if (msa_state_q == MSA_APPEND) begin
        w_wr_en = 1'b1;
        w_wr_addr = {row_q, cap} - 9'd1;
        w_wr_data = {new_rank_q, 20'd0, block_q.block};
      end
    end else if (run && merge_state_q != MERGE_IDLE) begin
      rd_index = merge_idx_q;
      w_rd_addr = merge_idx_q[8:0];
      w_rd_en = merge_read && merge_state_q != DIRECT && merge_idx_q < w_len_q;
      r_rd_en = merge_read && !w_rd_en;
      w_wr_en = cap_valid_q && (merge_state_q == DIRECT || (merge_state_q == COMPACT && keep));
      w_wr_addr = merge_state_q == DIRECT ? w_len_q[8:0] + cap_idx_q[8:0] : wr_idx_q[8:0];
      w_wr_data = cap_q;
    end else if (exp_issue) begin
      rd_index = {5'd0, exp_col};
      w_rd_en = exp_stored;
      w_rd_addr = exp_addr;
    end
  end

  always_ff @(posedge clk) begin
    if (w_wr_en) winners[w_wr_addr] <= w_wr_data;
    if (w_rd_en) w_rd_q <= winners[w_rd_addr];
    if (r_wr_en) ranks[r_wr_addr] <= csa_rank_wr_data_i;
    if (r_rd_en) r_rd_q <= ranks[r_rd_addr];
  end
  always_ff @(posedge clk) begin
    if (init) begin
      rd_valid_q <= 1'b0;
      cap_valid_q <= 1'b0;
    end else begin
      rd_valid_q <= w_rd_en || r_rd_en || exp_issue;
      rd_w_q <= w_rd_en;
      rd_r_q <= r_rd_en;
      rd_index_q <= rd_index;
      rd_value_q <= r_rd_en ? reg_base_id_q[merge_ptr_q] + {24'd0, rank_offset[7:0]} : exp_const;
      cap_valid_q <= rd_valid_q;
      cap_idx_q <= rd_index_q;
      cap_q <= rd_w_q ? w_rd_q : {rd_r_q ? r_rd_q : 32'd0, rd_value_q};
    end
  end

  always_ff @(posedge clk) begin
    if (!run) idx_select_perf_o <= '0;
    else if (cta_active_i) begin
      if (merge_done) idx_select_perf_o.csa_regions_done <= idx_select_perf_o.csa_regions_done + 64'd1;
      if (bank_done) idx_select_perf_o.msa_blocks_done <= idx_select_perf_o.msa_blocks_done + 64'd1;
      idx_select_perf_o.winner_count <= idx_select_perf_o.winner_count + {54'd0, sel_winners_o};
      if (!select_drained_o)
        idx_select_perf_o.select_busy_cycles <= idx_select_perf_o.select_busy_cycles + 64'd1;
      if (csa_rsv_valid_i && !csa_rsv_ready_o)
        idx_select_perf_o.rsv_backpressure_cycles <= idx_select_perf_o.rsv_backpressure_cycles + 64'd1;
    end
  end

`ifndef SYNTHESIS
  // Count actual service from the first scan edge, excluding queue wait
  // and the merge initialization edge. A final tail may wait behind a merge.
  logic [12:0] merge_edges_q;
  logic [5:0] row_edges_q;
  logic empty_job_q, exported_q;
  always_ff @(posedge clk) begin
    if (init) begin
      merge_edges_q <= '0;
      row_edges_q <= '0;
      empty_job_q <= run && job_cfg.total_groups == 0;
      exported_q <= 1'b0;
    end else begin
      if (merge_state_q == MERGE_IDLE) merge_edges_q <= '0;
      else begin
        assert (merge_edges_q < 13'd7058);
        merge_edges_q <= merge_edges_q + 13'd1;
      end
      if (merge_state_q == HISTOGRAM && merge_idx_q == 0) assert (hist_bin_q == '0);
      if (msa_state_q != MSA_IDLE) assert (row_edges_q < 6'd36);
      if (msa_state_q == MSA_IDLE || row_done) row_edges_q <= '0;
      else row_edges_q <= row_edges_q + 6'd1;
      if (mode_q == 2'd2) assert (msa_len_q[0] <= 4'd1);
      if (empty_job_q) assert (!(w_rd_en || r_rd_en || w_wr_en || r_wr_en));
      if (exp_row_start_i) begin
        assert (exported_q == (exp_row_idx_i != 0));
        exported_q <= 1'b1;
      end
    end
  end
  assert property (@(posedge clk) !run |=> idx_select_perf_o == '0);
  assert property (@(posedge clk) run && !cta_active_i |=> $stable(idx_select_perf_o));
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |-> select_drained_o);
  assert property (@(posedge clk) disable iff (!run) (job_init_valid || exp_row_start_i)
                   |-> select_drained_o);
  assert property (@(posedge clk) disable iff (!run) msa_blk_ready_valid_i |-> msa_state_q == MSA_IDLE);
  assert property (@(posedge clk) disable iff (!run) w_rd_en && w_wr_en |-> w_rd_addr != w_wr_addr);
  assert property (@(posedge clk) disable iff (!run) r_rd_en && r_wr_en |-> r_rd_addr[8] != r_wr_addr[8]);
  assert property (@(posedge clk) disable iff (!run) w_len_q <= 10'd512);
  assert property (@(posedge clk) disable iff (!run) rsv_fire |->
                   wr_cnt_q[fill_reg_q] == rsv_cnt_q[fill_reg_q] &&
                   (rsv_cnt_q[fill_reg_q] == '0 || csa_rsv_payload_i.base_id ==
                    reg_base_id_q[fill_reg_q] + {23'd0, rsv_cnt_q[fill_reg_q]}));
  assert property (@(posedge clk) disable iff (!run) r_wr_en |-> wr_cnt_q[fill_reg_q] < rsv_cnt_q[fill_reg_q]);
  assert property (@(posedge clk) disable iff (!run) close_region |->
                   wr_cnt_q[fill_reg_q] + 9'd1 == rsv_cnt_q[fill_reg_q]);
  assert property (@(posedge clk) disable iff (!run) merge_state_q == MERGE_IDLE |-> hist_bin_q == '0);
  assert property (@(posedge clk) disable iff (!run) merge_state_q == COMPACT && merge_done |->
                   wr_idx_q + {9'd0, keep} == 10'd512 && discard_rem_q == {9'd0, discard_tie});
  assert property (@(posedge clk) !run |-> !(w_rd_en || r_rd_en || w_wr_en || r_wr_en ||
                   exp_word_valid_o || sel_close_o || sel_merge_o || csa_rsv_ready_o));
`endif
endmodule
