// MSA and E14 freeze block maxima for the selector. CSA reuses the same
// 64 FF words for four running sums per Key, then the three tree passes.
module openbpu4_idx_reduce
  import openbpu4_pkg::*;
#(parameter int unsigned DOT_P = 4) (
  input logic clk, rst_n, cta_clear,
  input logic job_init_valid,
  input idx_job_cfg_t job_cfg,
  input logic grp_exec_start,
  input idx_grp_req_t grp_exec_cfg,
  output logic grp_exec_done_o,
  output idx_num_fault_t reduce_num_fault_o,
  output logic reduce_drained_o,
  output logic [1:0] slot_release_o, hi_bank_free_o,
  input logic hi_bank_alloc_valid_i, hi_bank_alloc_par_i,
  input logic [32*DOT_P-1:0] hi_bank_weights_i,
  input logic dot_rsp_valid_i,
  input logic [17+33*DOT_P-1:0] dot_rsp_i,
  output logic [1:0] msa_bank_free_o,
  output logic msa_blk_ready_valid_o,
  output idx_msa_blk_t msa_blk_ready_o,
  input logic [5:0] msa_max_rd_addr_i,
  output logic [31:0] msa_max_rd_data_o,
  input logic [1:0] msa_bank_rel_i,
  output logic csa_rank_wr_valid_o, csa_rank_wr_last_grp_o,
  output logic [31:0] csa_rank_wr_data_o
);
  localparam int unsigned PAIR_LANES = DOT_P / 2;
  localparam int unsigned FP_LAT = 7;
  localparam logic [6:0] SUM_END = (DOT_P == 4) ? 7'd55 : 7'd39;
  typedef struct packed {
    idx_dot_tag_t tag;
    logic [DOT_P-1:0] mask;
    logic [DOT_P-1:0][31:0] data;
  } idx_dot_chk_rsp_t;

  function automatic logic [31:0] canonical(input logic [31:0] value);
    return (value == 32'h8000_0000) ? 32'd0 : value;
  endfunction
  function automatic logic [31:0] ordered(input logic [31:0] value);
    return value[31] ? ~value : (value ^ 32'h8000_0000);
  endfunction
  function automatic logic nonfinite(input logic [31:0] value);
    return &value[30:23];
  endfunction

  wire clear = !rst_n || cta_clear;
  logic [1:0] mode_q;
  logic [5:0] rows_q;
  logic [4:0] last_chunk_q;
  logic [15:0] last_group_q;
  logic active_q, last_group_active_q;
  idx_grp_req_t group_q;
  logic msa_bank_q, handoff_q;
  idx_dot_chk_rsp_t rsp;
  assign rsp = dot_rsp_i;
  wire csa = mode_q == 2'd1;
  wire high_return = dot_rsp_valid_i && rsp.tag.high;
  wire chunk_end = high_return && rsp.tag.t == 4'd15;
  wire msa_done = !csa && chunk_end && rsp.tag.chunk == last_chunk_q;
  wire [5:0] row_base = DOT_P == 4 ? {rsp.tag.chunk[3:0], 2'd0} : {rsp.tag.chunk, 1'b0};

  // Maxima initialize from the first token, including for negative rows.
  // Only the selector can release a frozen bank.
  logic [31:0] acc_arr_q [0:63];
  logic [DOT_P-1:0][5:0] max_addr;
  logic [DOT_P-1:0][31:0] next_max;
  assign msa_max_rd_data_o = acc_arr_q[msa_max_rd_addr_i];
  assign msa_blk_ready_valid_o = handoff_q && !clear;
  always_comb begin
    for (int p = 0; p < DOT_P; p++) begin
      logic [31:0] d, old_max;
      max_addr[p] = {msa_bank_q, row_base[4:0] + 5'(p)};
      old_max = acc_arr_q[max_addr[p]];
      d = canonical(rsp.data[p]);
      if ((group_q.group[2:0] == 3'd0 && rsp.tag.t == 4'd0) ||
          (!(nonfinite(d) && (|d[22:0])) && ordered(d) > ordered(old_max)))
        next_max[p] = d;
      else
        next_max[p] = old_max;
    end
  end

  // A completed high bank starts the pair engine on the following edge.
  // Pair inputs run at offsets 0..31. The independent adder uses offsets
  // 24..SUM_END and keeps counting through 119 only for the last chunk.
  logic mf_active_q, add_active_q;
  logic [4:0] mf_step_q, mf_chunk_q, add_chunk_q;
  logic [6:0] add_age_q;
  wire mf_even = mf_step_q[4];
  wire [3:0] mf_key = mf_step_q[3:0];
  wire mf_last = mf_active_q && mf_step_q == 5'd31;
  wire add_start = mf_active_q && mf_step_q == 5'd23;
  wire sum_input = add_active_q && add_age_q <= SUM_END;
  wire tree_input = add_active_q && add_age_q >= 7'd63 && add_age_q <= 7'd110;
  wire csa_done = add_active_q && add_age_q == 7'd119;
  assign grp_exec_done_o = !clear && (msa_done || csa_done);
  assign slot_release_o = grp_exec_done_o ? (2'b01 << group_q.slot) : 2'b00;

  always_ff @(posedge clk) begin
    if (clear) begin
      active_q <= 1'b0;
      group_q <= '0;
      mode_q <= '0;
      rows_q <= '0;
      last_chunk_q <= '0;
      last_group_q <= '0;
      last_group_active_q <= 1'b0;
      msa_bank_q <= 1'b0;
      msa_bank_free_o <= 2'b11;
      hi_bank_free_o <= 2'b11;
      handoff_q <= 1'b0;
      msa_blk_ready_o <= '0;
    end else begin
      handoff_q <= 1'b0;
      if (job_init_valid) begin
        mode_q <= job_cfg.mode;
        rows_q <= job_cfg.rows;
        last_chunk_q <= job_cfg.last_chunk;
        last_group_q <= job_cfg.total_groups == 0 ? 16'd0 : job_cfg.total_groups - 16'd1;
        msa_bank_q <= 1'b0;
        msa_bank_free_o <= 2'b11;
        hi_bank_free_o <= 2'b11;
      end
      if (grp_exec_start) begin
        active_q <= 1'b1;
        group_q <= grp_exec_cfg;
        last_group_active_q <= grp_exec_cfg.group == last_group_q;
        if (!csa && grp_exec_cfg.group[2:0] == 3'd0)
          msa_bank_free_o[msa_bank_q] <= 1'b0;
      end
      if (grp_exec_done_o) active_q <= 1'b0;
      if (msa_done && group_q.group[2:0] == 3'd7) begin
        handoff_q <= 1'b1;
        msa_blk_ready_o <= {group_q.group[14:3], msa_bank_q, rows_q};
        msa_bank_q <= ~msa_bank_q;
      end
      for (int b = 0; b < 2; b++)
        if (msa_bank_rel_i[b]) msa_bank_free_o[b] <= 1'b1;
      if (hi_bank_alloc_valid_i) hi_bank_free_o[hi_bank_alloc_par_i] <= 1'b0;
      if (mf_last) hi_bank_free_o[mf_chunk_q[0]] <= 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (clear) begin
      mf_active_q <= 1'b0;
      mf_step_q <= '0;
      mf_chunk_q <= '0;
      add_active_q <= 1'b0;
      add_age_q <= '0;
      add_chunk_q <= '0;
    end else begin
      // The next high-15 return may coincide with the last even read.
      if (csa && chunk_end) begin
        mf_active_q <= 1'b1;
        mf_step_q <= '0;
        mf_chunk_q <= rsp.tag.chunk;
      end else if (mf_active_q) begin
        mf_step_q <= mf_step_q + 5'd1;
        if (mf_last) mf_active_q <= 1'b0;
      end
      // Likewise, a new adder sequence may start immediately after the
      // previous pair-1 pass. Preserve all older writeback tags below.
      if (add_start) begin
        add_active_q <= 1'b1;
        add_age_q <= 7'd24;
        add_chunk_q <= mf_chunk_q;
      end else if (add_active_q) begin
        add_age_q <= add_age_q + 7'd1;
        if ((add_age_q == SUM_END && add_chunk_q != last_chunk_q) || csa_done)
          add_active_q <= 1'b0;
      end
    end
  end

  logic [DOT_P-1:0][31:0] hi_bank_q [0:1][0:15];
  logic [DOT_P-1:0][31:0] weight_snap_q [0:1];
  logic [PAIR_LANES-1:0][31:0] odd_reg_q [0:15], fused_reg_q [0:15];
  logic [PAIR_LANES-1:0][31:0] mf_result;
  logic [31:0] add_lhs, add_rhs, add_result;
  logic [5:0] add_dst, lhs_addr, rhs_addr;
  wire mf_launch = mf_active_q && !clear;
  wire add_launch = (sum_input || tree_input) && !clear;

  // MUL must retain the sign of a zero product. MADD consumes this
  // registered term without rounding its own product before the addition.
  for (genvar j = 0; j < PAIR_LANES; j++) begin : g_pair
    wire [31:0] d = mf_even ? hi_bank_q[mf_chunk_q[0]][mf_key][2*j] :
                              hi_bank_q[mf_chunk_q[0]][mf_key][2*j+1];
    wire [31:0] w = mf_even ? weight_snap_q[mf_chunk_q[0]][2*j] :
                              weight_snap_q[mf_chunk_q[0]][2*j+1];
    VX_fma_unit_rtl #(
      .MAN_BITS(23), .EXP_BITS(8), .SUBNORM_ENABLE(1), .EXCEPT_ENABLE(1),
      .USE_DSP(1), .LATENCY(FP_LAT)
    ) mul_fma (
      .clk, .reset(clear), .enable(1'b1), .mask(mf_launch),
      .op_type(mf_even ? VX_gpu_pkg::INST_FPU_MADD : VX_gpu_pkg::INST_FPU_MUL),
      .fmt(2'b00), .frm(VX_gpu_pkg::INST_FRM_RNE),
      .dataa(d[31] ? 32'd0 : d), .datab(w),
      .datac(mf_even ? odd_reg_q[mf_key][j] : 32'd0), .result(mf_result[j]), .fflags()
    );
  end

  // The four physical lanes rotate by PAIR_LANES on each chunk. The
  // first visit to a lane starts at +0, so no accumulator clear is needed.
  wire pair_sel = DOT_P == 4 && add_age_q >= 7'd40;
  wire [1:0] sum_lane = DOT_P == 4 ? {add_chunk_q[0], pair_sel} : add_chunk_q[1:0];
  wire first_visit = add_chunk_q < 5'(4/PAIR_LANES);
  wire [3:0] sum_key = add_age_q[3:0] - 4'd8;   // (age - 24) mod 16
  wire [3:0] tree_key = add_age_q[3:0] - 4'd15; // (age - 63) mod 16
  wire [31:0] fused_term;
  if (PAIR_LANES == 2) begin : g_two_terms
    assign fused_term = fused_reg_q[sum_key][pair_sel];
  end else begin : g_one_term
    assign fused_term = fused_reg_q[sum_key][0];
  end
  always_comb begin
    lhs_addr = {sum_lane, sum_key};
    rhs_addr = '0;
    add_dst = lhs_addr;
    if (tree_input) begin
      if (add_age_q < 7'd79) begin
        lhs_addr = {2'd0, tree_key};
        rhs_addr = {2'd1, tree_key};
        add_dst = {2'd0, tree_key};
      end else if (add_age_q < 7'd95) begin
        lhs_addr = {2'd2, tree_key};
        rhs_addr = {2'd3, tree_key};
        add_dst = {2'd2, tree_key};
      end else begin
        lhs_addr = {2'd0, tree_key};
        rhs_addr = {2'd2, tree_key};
        add_dst = {2'd1, tree_key};
      end
    end
    add_lhs = sum_input && first_visit ? 32'd0 : acc_arr_q[lhs_addr];
    add_rhs = tree_input ? acc_arr_q[rhs_addr] : fused_term;
  end
  VX_fma_unit_rtl #(
    .MAN_BITS(23), .EXP_BITS(8), .SUBNORM_ENABLE(1), .EXCEPT_ENABLE(1),
    .USE_DSP(1), .LATENCY(FP_LAT)
  ) acc_add (
    .clk, .reset(clear), .enable(1'b1), .mask(add_launch),
`ifdef VERILATOR
    // With Verilator 5.020 a crash occurs in V3Gate when this leaf has a constant
    // opcode alongside dynamic MUL/MADD leaves. Vary only masked bubbles.
    .op_type(add_active_q ? VX_gpu_pkg::INST_FPU_ADD : VX_gpu_pkg::INST_FPU_MUL),
`else
    .op_type(VX_gpu_pkg::INST_FPU_ADD),
`endif
    .fmt(2'b00), .frm(VX_gpu_pkg::INST_FRM_RNE),
    .dataa(add_lhs), .datab(add_rhs), .datac(32'd0), .result(add_result), .fflags()
  );

  // Tag and valid pipelines advance through bubbles with enable tied high.
  // The leaf's current input mask has no bearing on a capture due now.
  logic [FP_LAT-1:0] mf_valid_q, add_valid_q;
  logic [FP_LAT-1:0][4:0] mf_tag_q;
  logic [FP_LAT-1:0][5:0] add_tag_q;
  wire mf_cap = mf_valid_q[FP_LAT-1];
  wire fused_cap = mf_tag_q[FP_LAT-1][4];
  wire [3:0] mf_wr_key = mf_tag_q[FP_LAT-1][3:0];
  wire add_cap = add_valid_q[FP_LAT-1];
  wire [5:0] add_wr_addr = add_tag_q[FP_LAT-1];
  always_ff @(posedge clk) begin
    if (clear) begin
      mf_valid_q <= '0;
      add_valid_q <= '0;
    end else begin
      mf_valid_q <= {mf_valid_q[FP_LAT-2:0], mf_launch};
      add_valid_q <= {add_valid_q[FP_LAT-2:0], add_launch};
    end
    mf_tag_q <= {mf_tag_q[FP_LAT-2:0], mf_step_q};
    add_tag_q <= {add_tag_q[FP_LAT-2:0], add_dst};
  end

  always_ff @(posedge clk) begin
    if (!clear) begin
      if (hi_bank_alloc_valid_i) weight_snap_q[hi_bank_alloc_par_i] <= hi_bank_weights_i;
      if (high_return && csa)
        for (int p = 0; p < DOT_P; p++)
          hi_bank_q[rsp.tag.chunk[0]][rsp.tag.t][p] <= rsp.mask[p] ? rsp.data[p] : 32'd0;
      if (mf_cap) begin
        if (fused_cap) fused_reg_q[mf_wr_key] <= mf_result;
        else odd_reg_q[mf_wr_key] <= mf_result;
      end
      if (add_cap) acc_arr_q[add_wr_addr] <= add_result;
      else if (high_return && !csa)
        for (int p = 0; p < DOT_P; p++)
          if (rsp.mask[p]) acc_arr_q[max_addr[p]] <= next_max[p];
    end
  end

  wire [3:0] rank_key = add_age_q[3:0] - 4'd7; // (age - 103) mod 16
  wire [5:0] rank_addr = {2'd1, rank_key};
  wire rank_window = add_active_q && add_age_q >= 7'd103 && add_age_q <= 7'd118;
  assign csa_rank_wr_valid_o = !clear && rank_window && {1'b0, rank_key} < group_q.live;
  assign csa_rank_wr_last_grp_o = csa_rank_wr_valid_o && last_group_active_q &&
                                  {1'b0, rank_key} + 5'd1 == group_q.live;
  assign csa_rank_wr_data_o = ordered(canonical(acc_arr_q[rank_addr]));
  assign reduce_drained_o = !active_q && !handoff_q && !mf_active_q && !add_active_q &&
                            !(|mf_valid_q) && !(|add_valid_q) &&
                            (&hi_bank_free_o) && (&msa_bank_free_o);

  // Resolve raw captures by (lane, field) before any write or abort gate.
  // A maximum reports the local Key, while a dot reports the row/head.
  logic [8:0] best_fault;
  logic bad_max, bad_pair;
  always_comb begin
    best_fault = 9'h1ff;
    bad_max = 1'b0;
    bad_pair = 1'b0;
    for (int p = DOT_P-1; p >= 0; p--) begin
      if (dot_rsp_valid_i && rsp.mask[p] && nonfinite(rsp.data[p]))
        best_fault = {row_base + 6'(p), 3'd3};
      if (!csa && high_return && rsp.mask[p] && nonfinite(next_max[p])) bad_max = 1'b1;
    end
    for (int j = 0; j < PAIR_LANES; j++)
      if (nonfinite(mf_result[j])) bad_pair = 1'b1;
    if (bad_max && {1'b0, rsp.tag.t} < group_q.live && {2'd0, rsp.tag.t, 3'd4} < best_fault)
      best_fault = {2'd0, rsp.tag.t, 3'd4};
    if (mf_cap && bad_pair && {1'b0, mf_wr_key} < group_q.live &&
        {2'd0, mf_wr_key, 3'd4} < best_fault)
      best_fault = {2'd0, mf_wr_key, 3'd4};
    if (add_cap && nonfinite(add_result) && {1'b0, add_wr_addr[3:0]} < group_q.live &&
        {2'd0, add_wr_addr[3:0], 3'd4} < best_fault)
      best_fault = {2'd0, add_wr_addr[3:0], 3'd4};
    reduce_num_fault_o = '0;
    if (best_fault != 9'h1ff) reduce_num_fault_o = {1'b1, group_q.group, best_fault};
  end

`ifndef SYNTHESIS
  initial assert (DOT_P == 2 || DOT_P == 4);
  logic [4:0] ranks_q;
  always_ff @(posedge clk) begin
    if (clear) begin
      ranks_q <= '0;
      assert (!(grp_exec_done_o || (|slot_release_o) || msa_blk_ready_valid_o ||
                csa_rank_wr_valid_o || mf_launch || add_launch));
    end else begin
      if (job_init_valid) assert (reduce_drained_o);
      if (grp_exec_start) begin
        assert (!active_q);
        ranks_q <= '0;
        if (!csa && grp_exec_cfg.group[2:0] == 0)
          assert (msa_bank_free_o[msa_bank_q] && msa_bank_q == grp_exec_cfg.group[3]);
      end
      if (dot_rsp_valid_i) assert (active_q && group_q.slot == rsp.tag.key_slot);
      assert (!(|(msa_bank_rel_i & msa_bank_free_o)));
      if (hi_bank_alloc_valid_i) assert (csa && hi_bank_free_o[hi_bank_alloc_par_i]);
      if (high_return && csa) assert (!hi_bank_free_o[rsp.tag.chunk[0]]);
      if (mf_active_q) assert (!hi_bank_free_o[mf_chunk_q[0]]);
      if (csa && chunk_end) assert (!mf_active_q || mf_last);
      if (add_start) assert (!add_active_q || add_age_q == SUM_END);
      if (mf_cap && fused_cap && sum_input) assert (mf_wr_key != sum_key);
      if (mf_cap && !fused_cap && mf_active_q && mf_even) assert (mf_wr_key != mf_key);
      if (add_cap && add_launch) begin
        assert (add_wr_addr != lhs_addr);
        if (tree_input) assert (add_wr_addr != rhs_addr);
      end
      if (csa_rank_wr_valid_o) begin
        assert (ranks_q == {1'b0, rank_key});
        if (add_cap) assert (add_wr_addr != rank_addr);
        ranks_q <= ranks_q + 5'd1;
      end
      if (csa_done) assert (ranks_q == group_q.live);
      if (grp_exec_done_o) assert (active_q && $onehot(slot_release_o));
    end
    if (rst_n && cta_clear) assert (reduce_drained_o);
  end
`endif
endmodule
