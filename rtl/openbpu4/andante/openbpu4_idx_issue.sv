// A grant at a fills a reserved latch at a+1. Only the registered latch
// participates in the offer at a+2, even when native K64 wins arbitration.
module openbpu4_idx_issue
  import openbpu4_pkg::*;
#(parameter int unsigned DOT_P = 4) (
  input logic clk, rst_n, abort_i, cta_active_i, cta_clear,
  input logic job_init_valid,
  input idx_job_cfg_t job_cfg,
  input logic grp_exec_start,
  input idx_grp_req_t grp_exec_cfg,
  output idx_num_fault_t issue_num_fault_o,
  output logic issue_drained_o,
  output logic op_sram_rd_en_o,
  output logic [6:0] op_sram_rd_addr_o,
  input logic [511:0] op_sram_rd_data_i,
  output logic idx_fp4_beat_valid,
  output logic [289+304*DOT_P-1:0] idx_fp4_beat,
  input logic idx_fp4_beat_ready, idx_fp4_rsp_valid,
  input logic [17+32*DOT_P-1:0] idx_fp4_rsp,
  input logic [1:0] hi_bank_free_i,
  output logic hi_bank_alloc_valid_o, hi_bank_alloc_par_o,
  output logic [32*DOT_P-1:0] hi_bank_weights_o,
  output logic dot_rsp_valid_o,
  output logic [17+33*DOT_P-1:0] dot_rsp_o,
  output idx_issue_perf_t idx_issue_perf_o,
  output logic [2:0] useful_lanes_inc_o, issue_stall_mask_o
);
  typedef struct packed {
    idx_dot_tag_t tag;
    logic [DOT_P-1:0][255:0] a;
    logic [255:0] b;
    logic [DOT_P-1:0][15:0] sa;
    logic [15:0] sb;
    logic [DOT_P-1:0][31:0] c;
  } dot_fp4_beat_t;
  typedef struct packed {
    idx_dot_tag_t tag;
    logic [DOT_P-1:0][31:0] data;
  } idx_fp4_rsp_t;
  typedef struct packed {
    logic [1:0][255:0] val;
    logic [1:0][15:0] sa;
    logic [31:0] weight;
  } query_t;

  typedef enum logic [1:0] {ST_IDLE, ST_STARTUP, ST_ISSUE} state_t;
  typedef enum logic [2:0] {RD_NONE, RD_KS, RD_QS, RD_W, RD_Q, RD_K} rd_kind_t;
  typedef struct packed {
    rd_kind_t kind;
    logic bank, high, pair_sel;
    logic [3:0] line_offset;
  } rd_dst_t;
  state_t state_q;
  logic [1:0] mode_q;
  logic [6:0] u_q;
  logic [4:0] last_chunk_q, chunk_q, beat_q, active_live_q;
  logic [3:0] init_step_q;
  logic [15:0] active_group_q;
  logic key_slot_q;
  logic [2:0] outstanding_rsp_cnt_q;
  logic sram_rd_pipe_valid_q;
  rd_dst_t rd_dst, sram_rd_pipe_dst_q;
  logic [1:0][255:0] b_latch_q [0:1];
  logic [15:0][1:0][15:0] k_scale_latch_q;
  query_t q_latch_q [0:1][0:DOT_P-1];
  logic [DOT_P-1:0][31:0] low_part_q [0:15];

  function automatic logic [5:0] vector_base(input logic [4:0] chunk);
    return (DOT_P == 4) ? {chunk[3:0], 2'b00} : {chunk, 1'b0};
  endfunction

  wire cancel = !rst_n || abort_i || cta_clear;
  wire startup = state_q == ST_STARTUP;
  wire issuing = state_q == ST_ISSUE;
  wire high = beat_q[4];
  wire [3:0] t = beat_q[3:0];
  wire key_live = {1'b0, t} < active_live_q;
  wire needs_bank = mode_q == 2'd1 && beat_q == 5'd16;
  wire credit_ok = !needs_bank || hi_bank_free_i[chunk_q[0]];
  // ST_ISSUE itself guarantees operand readiness. The last startup read
  // lands on step 9. A prefetch advances only with its consuming sequence,
  // and a low return precedes the corresponding high offer by >= 11 edges.
  wire issue_candidate = issuing && credit_ok;
  wire would_fire = issue_candidate && idx_fp4_beat_ready;
  assign idx_fp4_beat_valid = issue_candidate && !cancel;
  wire fire = idx_fp4_beat_valid && idx_fp4_beat_ready;
  assign hi_bank_alloc_valid_o = fire && needs_bank;
  assign hi_bank_alloc_par_o = chunk_q[0];
  assign issue_drained_o = state_q == ST_IDLE && !sram_rd_pipe_valid_q &&
                           outstanding_rsp_cnt_q == 3'd0;

  // Steps 1..6 fetch scales, weights and two Q pairs. Reuse the same
  // decode for the alternate chunk on odd beats 1,3,...,11.
  wire [6:0] slot_base = key_slot_q ? 7'd89 : 7'd72;
  wire has_next_chunk = chunk_q < last_chunk_q;
  wire [5:0] rd_base = startup ? 6'd0 : vector_base(chunk_q + 5'd1);
  wire [3:0] step = startup ? init_step_q : beat_q[4:1] + 4'd1;
  wire [5:0] v_pair = rd_base + (step >= 4'd5 ? 6'd2 : 6'd0);
  always_comb begin
    rd_dst = '0;
    op_sram_rd_addr_o = '0;
    if (issuing && !beat_q[0]) begin
      if (beat_q != 5'd30 || has_next_chunk) begin
        rd_dst.kind = RD_K;
        rd_dst.bank = ~beat_q[1];
        op_sram_rd_addr_o = slot_base + {3'd0, (beat_q[4:1] + 4'd1)};
      end
    end else if (startup || (issuing && has_next_chunk && beat_q < 5'd12)) begin
      rd_dst.bank = !startup && !chunk_q[0];
      rd_dst.line_offset = rd_base[3:0];
      case (step)
        4'd0: if (mode_q != 2'd2) begin
          rd_dst.kind = RD_KS;
          op_sram_rd_addr_o = slot_base + 7'd16;
        end
        4'd1: if (mode_q != 2'd2) begin
          rd_dst.kind = RD_QS;
          op_sram_rd_addr_o = 7'd64 + {5'd0, rd_base[5:4]};
        end
        4'd2: if (mode_q == 2'd1) begin
          rd_dst.kind = RD_W;
          op_sram_rd_addr_o = 7'd68 + {5'd0, rd_base[5:4]};
        end
        4'd3, 4'd4, 4'd5, 4'd6: if (step < 4'd5 || DOT_P == 4) begin
          rd_dst.kind = RD_Q;
          rd_dst.high = !step[0];
          rd_dst.pair_sel = step >= 4'd5;
          op_sram_rd_addr_o = {1'b0, v_pair[5:3], !step[0], v_pair[2:1]};
        end
        4'd8: begin
          rd_dst.kind = RD_K;
          op_sram_rd_addr_o = slot_base;
        end
        default: ;
      endcase
    end
  end
  assign op_sram_rd_en_o = !cancel && (startup || fire) && rd_dst.kind != RD_NONE;

  idx_fp4_rsp_t rsp;
  dot_fp4_beat_t beat;
  logic [DOT_P-1:0] lane_beat_live, rsp_mask;
  assign rsp = idx_fp4_rsp;
  assign dot_rsp_valid_o = idx_fp4_rsp_valid;
  assign dot_rsp_o = {rsp.tag, rsp_mask, rsp.data};
  assign idx_fp4_beat = beat;
  always_comb begin
    beat.tag = {6'd0, key_slot_q, chunk_q, high, t};
    beat.b = key_live ? b_latch_q[beat_q[1]][t[0]] : 256'd0;
    beat.sb = key_live ? k_scale_latch_q[t][high] : 16'h7f7f;
    for (int p = 0; p < DOT_P; p++) begin
      lane_beat_live[p] = key_live && {1'b0, vector_base(chunk_q) + 6'(p)} < u_q;
      beat.a[p] = lane_beat_live[p] ? q_latch_q[chunk_q[0]][p].val[high] : 256'd0;
      beat.sa[p] = lane_beat_live[p] ? q_latch_q[chunk_q[0]][p].sa[high] : 16'h7f7f;
      beat.c[p] = (lane_beat_live[p] && high) ? low_part_q[t][p] : 32'd0;
      hi_bank_weights_o[32*p+:32] = q_latch_q[chunk_q[0]][p].weight;
    end
  end
  // The current chunk can have advanced while five old returns are due.
  always_comb begin
    for (int p = 0; p < DOT_P; p++)
      rsp_mask[p] = {1'b0, rsp.tag.t} < active_live_q &&
                    {1'b0, vector_base(rsp.tag.chunk) + 6'(p)} < u_q;
  end

  function automatic logic bad_scale(input logic [15:0] scale);
    return (&scale[7:0]) || (&scale[15:8]);
  endfunction

  // Keep detection outside all reset/abort gates. Resolve Q vs weight in
  // ascending vector order, then compare the scalar Key's (lane, field).
  logic [8:0] best_fault;
  always_comb begin
    best_fault = 9'h1ff;
    for (int p = DOT_P-1; p >= 0; p--) begin
      if (lane_beat_live[p] && mode_q != 2'd2) begin
        if (bad_scale(beat.sa[p]))
          best_fault = {vector_base(chunk_q) + 6'(p), 3'd0};
        else if (mode_q == 2'd1 && (&q_latch_q[chunk_q[0]][p].weight[30:23]))
          best_fault = {vector_base(chunk_q) + 6'(p), 3'd2};
      end
    end
    if (key_live && mode_q != 2'd2 && bad_scale(beat.sb) && {2'd0, t, 3'd1} < best_fault)
      best_fault = {2'd0, t, 3'd1};
    issue_num_fault_o = '0;
    if (would_fire && best_fault != 9'h1ff)
      issue_num_fault_o = {1'b1, active_group_q, best_fault};
  end

  always_comb begin
    issue_stall_mask_o = '0;
    if (!cancel) begin
      if (startup) issue_stall_mask_o = 3'b100;
      else if (issuing && !credit_ok) issue_stall_mask_o = 3'b001;
      else if (issue_candidate && !idx_fp4_beat_ready) issue_stall_mask_o = 3'b010;
    end
    useful_lanes_inc_o = fire ? 3'($countones(lane_beat_live)) : 3'd0;
  end

  always_ff @(posedge clk) begin
    if (cancel) begin
      state_q <= ST_IDLE;
      init_step_q <= '0;
      chunk_q <= '0;
      beat_q <= '0;
      mode_q <= '0;
      u_q <= '0;
      last_chunk_q <= '0;
      active_group_q <= '0;
      active_live_q <= '0;
      key_slot_q <= '0;
      sram_rd_pipe_valid_q <= 1'b0;
      sram_rd_pipe_dst_q <= '0;
      outstanding_rsp_cnt_q <= '0;
      idx_issue_perf_o <= '0;
    end else begin
      if (job_init_valid) begin
        mode_q <= job_cfg.mode;
        u_q <= job_cfg.mode == 2'd1 ? 7'd64 :
               job_cfg.mode == 2'd2 ? 7'd1 : {1'b0, job_cfg.rows};
        last_chunk_q <= job_cfg.last_chunk;
      end
      if (grp_exec_start) begin
        {active_group_q, key_slot_q, active_live_q} <= grp_exec_cfg;
        state_q <= ST_STARTUP;
        init_step_q <= '0;
        chunk_q <= '0;
        beat_q <= '0;
      end else if (startup) begin
        if (init_step_q == 4'd9) state_q <= ST_ISSUE;
        else init_step_q <= init_step_q + 4'd1;
      end else if (fire) begin
        beat_q <= beat_q + 5'd1;
        if (beat_q == 5'd31) begin
          if (has_next_chunk) chunk_q <= chunk_q + 5'd1;
          else state_q <= ST_IDLE;
        end
      end
      sram_rd_pipe_valid_q <= op_sram_rd_en_o;
      if (op_sram_rd_en_o) sram_rd_pipe_dst_q <= rd_dst;
      case ({fire, idx_fp4_rsp_valid})
        2'b10: outstanding_rsp_cnt_q <= outstanding_rsp_cnt_q + 3'd1;
        2'b01: outstanding_rsp_cnt_q <= outstanding_rsp_cnt_q - 3'd1;
        default: ;
      endcase
      if (cta_active_i) begin
        if (fire) begin
          idx_issue_perf_o.k64_fires <= idx_issue_perf_o.k64_fires + 64'd1;
          idx_issue_perf_o.useful_lanes <= idx_issue_perf_o.useful_lanes +
                                           {61'd0, useful_lanes_inc_o};
        end
        if (issue_stall_mask_o[2])
          idx_issue_perf_o.stall_missing_operand_cycles <=
              idx_issue_perf_o.stall_missing_operand_cycles + 64'd1;
        if (issue_stall_mask_o[1])
          idx_issue_perf_o.stall_native_prio_cycles <=
              idx_issue_perf_o.stall_native_prio_cycles + 64'd1;
        if (issue_stall_mask_o[0])
          idx_issue_perf_o.stall_hi_bank_credit_cycles <=
              idx_issue_perf_o.stall_hi_bank_credit_cycles + 64'd1;
      end
    end
  end

  // All payload storage is unreset. A read already granted must land even
  // if the current offer stalls. The pending destination owns the write.
  wire dst_bank = sram_rd_pipe_dst_q.bank;
  always_ff @(posedge clk) begin
    if (!cancel) begin
      if (idx_fp4_rsp_valid && !rsp.tag.high) low_part_q[rsp.tag.t] <= rsp.data;
      if (startup && mode_q == 2'd2 && init_step_q == 4'd0)
        k_scale_latch_q <= {16{32'h7f7f_7f7f}};
      if (startup && mode_q == 2'd2 && init_step_q == 4'd1)
        q_latch_q[0][0].sa <= 32'h807e_807e;
      if (sram_rd_pipe_valid_q) begin
        if (sram_rd_pipe_dst_q.kind == RD_KS) k_scale_latch_q <= op_sram_rd_data_i;
        if (sram_rd_pipe_dst_q.kind == RD_K) b_latch_q[dst_bank] <= op_sram_rd_data_i;
        for (int p = 0; p < DOT_P; p++) begin
          if (sram_rd_pipe_dst_q.kind == RD_QS)
            q_latch_q[dst_bank][p].sa <=
                op_sram_rd_data_i[32*(int'(sram_rd_pipe_dst_q.line_offset)+p)+:32];
          if (sram_rd_pipe_dst_q.kind == RD_W)
            q_latch_q[dst_bank][p].weight <=
                op_sram_rd_data_i[32*(int'(sram_rd_pipe_dst_q.line_offset)+p)+:32];
          if (sram_rd_pipe_dst_q.kind == RD_Q && sram_rd_pipe_dst_q.pair_sel == 1'(p/2))
            q_latch_q[dst_bank][p].val[sram_rd_pipe_dst_q.high] <=
                op_sram_rd_data_i[256*(p%2)+:256];
        end
      end
    end
  end

`ifndef SYNTHESIS
  initial assert (DOT_P == 2 || DOT_P == 4);
  logic [4:0] expected_q;
  idx_dot_tag_t [4:0] tag_q;
  logic stalled_q;
  dot_fp4_beat_t held_q;
  always_ff @(posedge clk) begin
    if (cancel) begin
      expected_q <= '0;
      stalled_q <= 1'b0;
      assert (!idx_fp4_beat_valid && !op_sram_rd_en_o && !hi_bank_alloc_valid_o);
    end else begin
      expected_q <= {expected_q[3:0], fire};
      tag_q <= {tag_q[3:0], beat.tag};
      stalled_q <= idx_fp4_beat_valid && !idx_fp4_beat_ready;
      if (idx_fp4_beat_valid) held_q <= beat;
      if (stalled_q) assert (idx_fp4_beat_valid && beat == held_q);
      assert (idx_fp4_rsp_valid == expected_q[4]);
      if (idx_fp4_rsp_valid) assert (rsp.tag == tag_q[4] && outstanding_rsp_cnt_q != 0);
      assert (outstanding_rsp_cnt_q == 3'($countones(expected_q)));
      if (grp_exec_start) assert (issue_drained_o);
      if (startup || issuing) assert ($onehot({fire, issue_stall_mask_o}));
      if (op_sram_rd_en_o) assert (op_sram_rd_addr_o <= 7'd105 && (startup || fire));
      if (issue_candidate) begin
        if (!key_live) assert (beat.b == '0 && beat.sb == 16'h7f7f);
        for (int p = 0; p < DOT_P; p++)
          if (!lane_beat_live[p])
            assert (beat.a[p] == '0 && beat.sa[p] == 16'h7f7f && beat.c[p] == '0);
      end
    end
    if (rst_n && cta_clear) assert (issue_drained_o);
    if (idx_fp4_rsp_valid) assert (dot_rsp_valid_o && dot_rsp_o == {rsp.tag, rsp_mask, rsp.data});
    assert (issue_num_fault_o.valid == (would_fire && best_fault != 9'h1ff));
  end
`endif
endmodule
