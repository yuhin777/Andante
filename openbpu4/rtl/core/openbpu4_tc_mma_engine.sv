module openbpu4_tc_mma_engine
  import openbpu4_pkg::*;
  import openbpu4_tensor_pkg::*;
#(parameter int unsigned DOT_P = 4, parameter bit ENABLE_DIRECT = 1'b0) (
  input logic clk,
  input logic rst_n,
  input logic cta_clear,
  input logic mma_cmd_valid,
  output logic mma_cmd_ready,
  input mma_cmd_t mma_cmd,
  output logic mma_admit_fire,
  output logic [2:0] mma_admit_wid,
  output logic [1:0] mma_admit_rec,
  output logic [3:0] engine_done_mask,
  output logic mma_any_live,
  input vec_cmd_t vec_cmd,
  output logic vec_hazard,
  input logic [1:0] win_qry_rg,
  input logic [8:0] win_qry_col,
  input logic win_qry_is_ld16,
  output logic mma_live_rd_overlap,
  output logic mma_live_wr_overlap,
  output logic tc_smem_rd_req_valid,
  input logic tc_smem_rd_req_ready,
  output tc_smem_rd_req_t tc_smem_rd_req,
  input logic tc_smem_rd_rsp_valid,
  output logic tc_smem_rd_rsp_ready,
  input tc_smem_rd_rsp_t tc_smem_rd_rsp,
  output logic [15:0] tc_d_wr_req_valid,
  input logic [15:0] tc_d_wr_req_ready,
  output tc_d_wr_req_t [15:0] tc_d_wr_req,
  input logic [15:0] tc_d_wr_ack_valid,
  output logic [15:0] tc_d_wr_ack_ready,
  input tc_d_wr_ack_t [15:0] tc_d_wr_ack,
  output logic [15:0] tc_c_rd_req_valid,
  input logic [15:0] tc_c_rd_req_ready,
  output tc_c_rd_req_t [15:0] tc_c_rd_req,
  input logic [15:0] tc_c_rd_rsp_valid,
  output logic [15:0] tc_c_rd_rsp_ready,
  input tc_c_rd_rsp_t [15:0] tc_c_rd_rsp,
  output logic [15:0] tc_scale_rd_req_valid,
  input logic [15:0] tc_scale_rd_req_ready,
  output tc_scale_rd_req_t [15:0] tc_scale_rd_req,
  input logic [15:0] tc_scale_rd_rsp_valid,
  output logic [15:0] tc_scale_rd_rsp_ready,
  input tc_scale_rd_rsp_t [15:0] tc_scale_rd_rsp,
  output logic [15:0] tc_a_rd_req_valid,
  input logic [15:0] tc_a_rd_req_ready,
  output tc_a_rd_req_t [15:0] tc_a_rd_req,
  input logic [15:0] tc_a_rd_rsp_valid,
  output logic [15:0] tc_a_rd_rsp_ready,
  input tc_a_rd_rsp_t [15:0] tc_a_rd_rsp,
  output logic wide_beat_valid,
  input logic wide_beat_ready,
  output logic [274+288*DOT_P-1:0] wide_beat,
  output logic k32_beat_valid,
  input logic k32_beat_ready, block_short,
  input logic fp4_owned_i,
  output logic fp4_beat_valid,
  input logic fp4_beat_ready,
  output logic [289+304*DOT_P-1:0] fp4_beat,
  input logic d_slice_valid,
  output logic d_slice_ready,
  input d_slice_req_t d_slice,
  input logic dot_empty_i,
  output logic wide_beat_o,
  output logic fp4_beat_o,
  output logic [4:0] d_ack_count_o,
  input logic [1:0] win_dep_rg_i,
  input logic [8:0] win_dep_col_lo_i,
  input logic [8:0] win_dep_col_hi_i,
  input logic win_dep_is_st16_i,
  output logic win_dep_ok_o
);
  localparam logic [1:0] U_MAX = 2'(8 / DOT_P - 1);
  typedef logic [1:0] rec_t;
  typedef logic [2:0] slice_t;
  typedef struct packed {
    logic valid;
    rec_t rec;
    slice_t s;
  } owner_t;
  function automatic slice_t last_slice(input mma_cmd_t cmd);
    return (3'd2 << cmd.n_code) - 3'd1;
  endfunction

  rec_t head_q, tail_q, exec_q;
  logic [2:0] rec_count_q;
  logic [3:0] rec_valid_q, rec_exec_done_q, rec_terminal_q;
  mma_cmd_t [3:0] rec_cmd_q;
  logic [3:0][7:0][7:0] slice_ack_q, slice_ack_d;
  logic [3:0][1:0] a_captured_q;
  logic [3:0] sa_captured_q;
  logic [3:0][7:0] sb_captured_q;
  logic [1:0] j_q, u_q;
  slice_t s_q;
  mma_cmd_t cmd;
  logic executing, last_s, last_beat, first_beat, issue, end_slice, end_cmd;
  assign cmd = rec_cmd_q[exec_q];
  assign executing = rec_valid_q[exec_q] && !rec_exec_done_q[exec_q];
  assign last_s = s_q == last_slice(cmd);
  assign first_beat = j_q == 2'd0 && u_q == 2'd0;
  assign last_beat = j_q == 2'd3 && u_q == U_MAX;
  wire k32_beat = k32_beat_valid && k32_beat_ready;
  assign issue = wide_beat_o || fp4_beat_o || k32_beat;
  assign end_slice = issue && last_beat;
  assign end_cmd = end_slice && last_s;
  assign mma_cmd_ready = rec_count_q < 3'd4 && !cta_clear;
  assign mma_admit_fire = mma_cmd_ready && mma_cmd_valid;
  assign mma_admit_wid = mma_cmd.wid;
  assign mma_admit_rec = tail_q;
  assign mma_any_live = rec_count_q != '0;
  wire retire = rec_valid_q[head_q] && rec_terminal_q[head_q];

  // The issue cursor can pass records that still await their last D ACK.
  // Reuse of their queue IDs waits for registered, in-order retirement.
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      rec_count_q <= '0;
      rec_valid_q <= '0;
      rec_exec_done_q <= '0;
      rec_terminal_q <= '0;
      slice_ack_q <= '0;
      head_q <= '0;
      tail_q <= '0;
      exec_q <= '0;
      s_q <= '0;
      j_q <= '0;
      u_q <= '0;
    end else begin
      rec_count_q <= rec_count_q + 3'(mma_admit_fire) - 3'(retire);
      rec_terminal_q <= rec_terminal_q | engine_done_mask;
      slice_ack_q <= slice_ack_d;
      if (retire) begin
        rec_valid_q[head_q] <= 1'b0;
        rec_exec_done_q[head_q] <= 1'b0;
        rec_terminal_q[head_q] <= 1'b0;
        slice_ack_q[head_q] <= '0;
        head_q <= head_q + 2'd1;
      end
      if (mma_admit_fire) begin
        rec_cmd_q[tail_q] <= mma_cmd;
        rec_valid_q[tail_q] <= 1'b1;
        tail_q <= tail_q + 2'd1;
      end
      if (issue) begin
        u_q <= u_q == U_MAX ? 2'd0 : u_q + 2'd1;
        if (u_q == U_MAX) j_q <= j_q + 2'd1;
        if (last_beat) s_q <= last_s ? 3'd0 : s_q + 3'd1;
        if (end_cmd) begin
          rec_exec_done_q[exec_q] <= 1'b1;
          exec_q <= exec_q + 2'd1;
        end
      end
    end
  end

  // Only registered ACKs remove a RAW dependency. Compare rank modulo four,
  // including the case where the live queue spans record 3 and record 0.
  function automatic logic blocked(input rec_t reader, input logic [1:0] rg,
                                   input logic [8:0] lo, hi);
    logic conflict;
    conflict = 1'b0;
    for (int r = 0; r < 4; r++) begin
      if (rec_valid_q[r] && (rec_t'(r) - head_q) < (reader - head_q) &&
          rec_cmd_q[r].d_rg == rg) begin
        for (int s = 0; s < 8; s++) begin
          logic [6:0] cb;
          cb = rec_cmd_q[r].d_col[8:2] + 7'(s);
          if (s[2:0] <= last_slice(rec_cmd_q[r]) && cb >= lo[8:2] && cb <= hi[8:2] &&
              !(&slice_ack_q[r][s])) conflict = 1'b1;
        end
      end
    end
    return conflict;
  endfunction

  // A live old-C source occupies the same block as its own outstanding D,
  // which always outlives that source. The D test therefore covers both.
  function automatic logic overlap(input logic [1:0] rg, input logic [8:0] lo, hi,
                                   input logic check_sources);
    logic hazard;
    hazard = 1'b0;
    for (int r = 0; r < 4; r++) begin
      mma_cmd_t x;
      x = rec_cmd_q[r];
      if (rec_valid_q[r]) begin
        for (int s = 0; s < 8; s++) begin
          logic [6:0] cb;
          logic [8:0] sb_col;
          cb = x.d_col[8:2] + 7'(s);
          sb_col = x.sb_col + 9'(s/2);
          if (s[2:0] <= last_slice(x)) begin
            if (x.d_rg == rg && cb >= lo[8:2] && cb <= hi[8:2] && !(&slice_ack_q[r][s]))
              hazard = 1'b1;
            if (check_sources && x.fmt == 2'd2 && x.sb_rg == rg &&
                sb_col >= lo && sb_col <= hi && !sb_captured_q[r][s]) hazard = 1'b1;
          end
        end
        if (check_sources && x.fmt == 2'd2 && x.sa_rg == rg &&
            x.sa_col >= lo && x.sa_col <= hi && !sa_captured_q[r]) hazard = 1'b1;
        for (int h = 0; h < 2; h++)
          if (check_sources && x.a_tmem && x.a_rg == rg && !a_captured_q[r][h] &&
              x.a_addr[8:2] + 7'(h) >= lo[8:2] && x.a_addr[8:2] + 7'(h) <= hi[8:2])
            hazard = 1'b1;
      end
    end
    return hazard;
  endfunction
  // The vector query shares the registered command probe with the window.
  // X is a writer only for UPDATE. PACK reserves both halves of its slot.
  always_comb begin
    vec_hazard = overlap(vec_cmd.x[10:9], vec_cmd.x[8:0],
                         vec_cmd.x[8:0] | 9'd63, vec_cmd.op == 4);
    if (vec_cmd.op != 4 || !vec_cmd.mode)
      vec_hazard |= overlap(vec_cmd.y[10:9], vec_cmd.y[8:0],
                            vec_cmd.y[8:0] | (vec_cmd.op == 3 ? 9'd31 : 9'd63),
                            vec_cmd.op != 4);
    if (vec_cmd.op == 2)
      vec_hazard |= overlap(vec_cmd.z[10:9], vec_cmd.z[8:0], vec_cmd.z[8:0], 1'b1);
  end
  logic [9:0] win_qry_hi_sum;
  logic [8:0] win_qry_hi16;
  assign win_qry_hi_sum = {1'b0, win_qry_col} + 10'd15;
  assign win_qry_hi16 = win_qry_hi_sum[9] ? 9'd511 : win_qry_hi_sum[8:0];
  assign mma_live_rd_overlap = overlap(win_qry_rg, win_qry_col,
      win_qry_is_ld16 ? win_qry_hi16 : win_qry_col, 1'b0);
  assign mma_live_wr_overlap = overlap(win_qry_rg, win_qry_col, win_qry_hi16, 1'b1);
  assign win_dep_ok_o = !overlap(win_dep_rg_i, win_dep_col_lo_i, win_dep_col_hi_i,
                                 win_dep_is_st16_i);

  // Owners are the first two unconsumed commands (A), slices (B), or
  // accumulating slices (C). All legal commands have an even slice count,
  // so parity gives a fixed slot until its last use, even across commands.
  owner_t [1:0] a_owner, b_owner, c_owner;
  always_comb begin
    rec_t next_rec;
    next_rec = exec_q + 2'd1;
    a_owner[0] = {executing, exec_q, 3'd0};
    a_owner[1] = {executing && rec_valid_q[next_rec] && !rec_exec_done_q[next_rec],
                  next_rec, 3'd0};
    b_owner[0] = {executing, exec_q, s_q};
    b_owner[1] = last_s ? a_owner[1] : {executing, exec_q, s_q + 3'd1};
    c_owner = '0;
    for (int i = 0; i < 4; i++) begin
      rec_t r;
      slice_t s;
      r = exec_q + rec_t'(i);
      s = i == 0 ? s_q : 3'd0;
      if (rec_valid_q[r] && !rec_exec_done_q[r] && rec_cmd_q[r].accum && !c_owner[1].valid) begin
        if (!c_owner[0].valid) begin
          c_owner[0] = {1'b1, r, s};
          if (s != last_slice(rec_cmd_q[r])) c_owner[1] = {1'b1, r, s + 3'd1};
        end else c_owner[1] = {1'b1, r, s};
      end
    end
  end

  logic [1:0][7:0][255:0] a_q;
  logic [1:0][3:0][255:0] b_q;
  logic [1:0][7:0][15:0] sa_q;
  logic [1:0][3:0][15:0] sb_q;
  logic [1:0][7:0][3:0][31:0] c_q;
  logic [1:0][1:0] a_line_sent_q, a_line_rcvd_q;
  logic [1:0] b_line_sent_q, b_line_rcvd_q;
  logic [1:0][1:0][7:0] a_sent_q, a_rcvd_q, a_returns;
  logic [1:0][7:0] c_sent_q, c_rcvd_q, sa_sent_q, sa_rcvd_q, sa_returns;
  logic [1:0][3:0] sb_sent_q, sb_rcvd_q, sb_returns;

  // Select the oldest direct descriptor which has not reached the collector.
  // Record reuse requires the final D ACK, strictly after the last stripe copy.
  logic [3:0] direct_pending_q, generation_q;
  logic raw_valid, raw_ready, direct_busy, copy_valid, copy_ready, copy_gen;
  logic direct_valid, direct_ready;
  rec_t direct_rec, copy_rec;
  slice_t copy_idx;
  logic [3:0][255:0] copy_data;
  tc_smem_rd_req_t raw_req;
  wire raw_rsp = tc_smem_rd_rsp_valid && tc_smem_rd_rsp.tag[2] && tc_smem_rd_rsp.tag[0];
  always_comb begin
    direct_valid = 1'b0;
    direct_rec = head_q;
    for (int i = 0; i < 4; i++) begin
      rec_t r;
      r = head_q + rec_t'(i);
      if (!direct_valid && direct_pending_q[r]) begin
        direct_valid = 1'b1;
        direct_rec = r;
      end
    end
    copy_ready = 1'b0;
    for (int k = 0; k < 2; k++)
      if (b_owner[k].valid && b_owner[k].rec == copy_rec && b_owner[k].s == copy_idx &&
          rec_cmd_q[copy_rec].layout != 0 && copy_gen == generation_q[copy_rec] &&
          !b_line_sent_q[copy_idx[0]] &&
          !(tc_smem_rd_rsp_valid && tc_smem_rd_rsp.tag[2] && !tc_smem_rd_rsp.tag[0]))
        copy_ready = 1'b1;
  end
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      direct_pending_q <= '0;
      generation_q <= '0;
    end else begin
      if (mma_admit_fire) begin
        generation_q[tail_q] <= ~generation_q[tail_q];
        direct_pending_q[tail_q] <= ENABLE_DIRECT && mma_cmd.layout != 0;
      end
      if (direct_valid && direct_ready) direct_pending_q[direct_rec] <= 1'b0;
    end
  end
  if (ENABLE_DIRECT) begin : g_fetch
    openbpu4_direct_fetch fetch (
      .clk, .rst_n, .cta_clear, .cmd_valid(direct_valid), .cmd_ready(direct_ready),
      .cmd(rec_cmd_q[direct_rec]), .cmd_rec(direct_rec), .cmd_gen(generation_q[direct_rec]),
      .live_records(rec_valid_q), .live_gen(generation_q),
      .tc_smem_rd_intent_o(raw_valid), .tc_smem_rd_req_valid(),
      .tc_smem_rd_req_ready(raw_ready),
      .tc_smem_rd_req(raw_req), .tc_smem_rd_rsp_valid(raw_rsp), .tc_smem_rd_rsp_ready(),
      .tc_smem_rd_rsp, .slice_valid(copy_valid), .slice_ready(copy_ready),
      .slice_rec(copy_rec), .slice_gen(copy_gen), .slice_idx(copy_idx),
      .slice_data(copy_data), .busy(direct_busy)
    );
  end else begin : g_contiguous
    assign {direct_ready,raw_valid,raw_req,copy_valid,copy_rec,copy_gen,copy_idx,copy_data,direct_busy} = '0;
  end

  tc_smem_rd_req_t smem_pick, smem_hold_q;
  logic smem_pick_valid, smem_hold_valid_q;
  always_comb begin
    smem_pick = '0;
    smem_pick_valid = 1'b0;
    for (int i = 0; i < 2; i++) begin
      rec_t r;
      r = a_owner[i].rec;
      for (int h = 0; h < 2; h++)
        if (a_owner[i].valid && !rec_cmd_q[r].a_tmem &&
            !a_line_sent_q[r[0]][h] && !smem_pick_valid) begin
          smem_pick_valid = 1'b1;
          smem_pick = {rec_cmd_q[r].a_addr[15:7] + 9'(h), r, 1'b0, r[0], h[0]};
        end
      for (int k = 0; k < 2; k++) begin
        slice_t s;
        s = b_owner[k].s;
        if (b_owner[k].valid && b_owner[k].rec == r && rec_cmd_q[r].layout == 0 &&
            !b_line_sent_q[s[0]] && !smem_pick_valid) begin
          smem_pick_valid = 1'b1;
          smem_pick = {rec_cmd_q[r].b_offset[15:7] + 9'(s), r, 1'b1, s[0], 1'b0};
        end
      end
    end
    if (!smem_pick_valid && raw_valid) begin
      smem_pick_valid = 1'b1;
      smem_pick = raw_req;
    end
  end
  assign tc_smem_rd_req_valid = smem_hold_valid_q || smem_pick_valid;
  assign tc_smem_rd_req = smem_hold_valid_q ? smem_hold_q : smem_pick;
  assign tc_smem_rd_rsp_ready = 1'b1;
  wire [4:0] smem_req_tag = tc_smem_rd_req.tag;
  wire [4:0] smem_rsp_tag = tc_smem_rd_rsp.tag;
  assign raw_ready = tc_smem_rd_req_valid && tc_smem_rd_req_ready &&
                     smem_req_tag[2] && smem_req_tag[0];
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      smem_hold_valid_q <= 1'b0;
      a_line_sent_q <= '0;
      a_line_rcvd_q <= '0;
      b_line_sent_q <= '0;
      b_line_rcvd_q <= '0;
    end else begin
      smem_hold_valid_q <= tc_smem_rd_req_valid && !tc_smem_rd_req_ready;
      if (!smem_hold_valid_q) smem_hold_q <= smem_pick;
      if (tc_smem_rd_req_valid && tc_smem_rd_req_ready && !raw_ready) begin
        if (smem_req_tag[2]) b_line_sent_q[smem_req_tag[1]] <= 1'b1;
        else a_line_sent_q[smem_req_tag[1]][smem_req_tag[0]] <= 1'b1;
      end
      if (copy_valid && copy_ready) begin
        b_q[copy_idx[0]] <= copy_data;
        b_line_sent_q[copy_idx[0]] <= 1'b1;
        b_line_rcvd_q[copy_idx[0]] <= 1'b1;
      end
      if (tc_smem_rd_rsp_valid && !raw_rsp) begin
        if (smem_rsp_tag[2]) begin
          b_line_rcvd_q[smem_rsp_tag[1]] <= 1'b1;
          b_q[smem_rsp_tag[1]] <= tc_smem_rd_rsp.data;
        end else a_line_rcvd_q[smem_rsp_tag[1]][smem_rsp_tag[0]] <= 1'b1;
      end
      if (end_slice) begin
        b_line_sent_q[s_q[0]] <= 1'b0;
        b_line_rcvd_q[s_q[0]] <= 1'b0;
      end
      if (end_cmd) begin
        a_line_sent_q[exec_q[0]] <= '0;
        a_line_rcvd_q[exec_q[0]] <= '0;
      end
    end
  end

  // Pick requests independently per bank. A held request wins even when an
  // older operand becomes eligible during a stall on a younger transaction.
  logic [15:0] a_pick_v, c_pick_v, scale_pick_v;
  tc_a_rd_req_t [15:0] a_pick, a_hold_q;
  tc_c_rd_req_t [15:0] c_pick, c_hold_q;
  tc_scale_rd_req_t [15:0] scale_pick, scale_hold_q;
  logic [15:0] a_hold_v_q, c_hold_v_q, scale_hold_v_q;
  always_comb begin
    a_pick_v = '0;
    c_pick_v = '0;
    scale_pick_v = '0;
    a_pick = '0;
    c_pick = '0;
    scale_pick = '0;
    for (int i = 0; i < 2; i++) begin
      rec_t ar, cr;
      mma_cmd_t ax, cx;
      logic [6:0] c_cb;
      logic c_eligible, sa_eligible;
      ar = a_owner[i].rec;
      cr = c_owner[i].rec;
      ax = rec_cmd_q[ar];
      cx = rec_cmd_q[cr];
      c_cb = cx.d_col[8:2] + 7'(c_owner[i].s);
      c_eligible = c_owner[i].valid && !blocked(cr, cx.d_rg, {c_cb, 2'b00}, {c_cb, 2'b11});
      for (int l = 0; l < 8; l++) begin
        logic [3:0] b;
        b = {c_cb[0] ^ cx.d_rg[0], l[2:0]};
        if (c_eligible && !c_sent_q[c_owner[i].s[0]][l] && !c_pick_v[b]) begin
          c_pick_v[b] = 1'b1;
          c_pick[b] = {cx.d_rg, c_cb[6:1], cr, c_owner[i].s[0], l[2:0]};
        end
      end
      for (int h = 0; h < 2; h++) begin
        logic [6:0] cb;
        logic a_eligible;
        cb = ax.a_addr[8:2] + 7'(h);
        a_eligible = a_owner[i].valid && ax.a_tmem && !blocked(ar, ax.a_rg, {cb, 2'b00}, {cb, 2'b11});
        for (int l = 0; l < 8; l++) begin
          logic [3:0] b;
          b = {cb[0] ^ ax.a_rg[0], l[2:0]};
          if (a_eligible && !a_sent_q[ar[0]][h][l] && !a_pick_v[b]) begin
            a_pick_v[b] = 1'b1;
            a_pick[b] = {ax.a_rg, cb[6:1], ar, ar[0], h[0], l[2:0]};
          end
        end
      end
      sa_eligible = a_owner[i].valid && ax.fmt == 2'd2 && !blocked(ar, ax.sa_rg, ax.sa_col, ax.sa_col);
      for (int l = 0; l < 8; l++) begin
        logic [3:0] b;
        b = {ax.sa_col[2] ^ ax.sa_rg[0], l[2:0]};
        if (sa_eligible && !sa_sent_q[ar[0]][l] && !scale_pick_v[b]) begin
          scale_pick_v[b] = 1'b1;
          scale_pick[b] = {ax.sa_rg, ax.sa_col[8:3], 1'b0, ar, ar[0], ax.sa_col[1:0], l[2:0]};
        end
      end
    end
    for (int i = 0; i < 2; i++) begin
      rec_t r;
      mma_cmd_t x;
      slice_t s;
      logic [8:0] col, hi;
      logic sb_eligible;
      r = b_owner[i].rec;
      x = rec_cmd_q[r];
      s = b_owner[i].s;
      col = x.sb_col + 9'(s[2:1]);
      hi = x.sb_col + ((9'd1 << x.n_code) - 9'd1);
      sb_eligible = b_owner[i].valid && x.fmt == 2'd2 && !blocked(r, x.sb_rg, x.sb_col, hi);
      for (int j = 0; j < 4; j++) begin
        logic [3:0] b;
        b = {col[2] ^ x.sb_rg[0], s[0], j[1:0]};
        if (sb_eligible && !sb_sent_q[s[0]][j] && !scale_pick_v[b]) begin
          scale_pick_v[b] = 1'b1;
          scale_pick[b] = {x.sb_rg, col[8:3], 1'b1, r, s[0], col[1:0], b[2:0]};
        end
      end
    end
  end
  assign tc_a_rd_req_valid = a_pick_v | a_hold_v_q;
  assign tc_c_rd_req_valid = c_pick_v | c_hold_v_q;
  assign tc_scale_rd_req_valid = scale_pick_v | scale_hold_v_q;
  assign tc_a_rd_rsp_ready = '1;
  assign tc_c_rd_rsp_ready = '1;
  assign tc_scale_rd_rsp_ready = '1;
  for (genvar b = 0; b < 16; b++) begin : g_pending
    assign tc_a_rd_req[b] = a_hold_v_q[b] ? a_hold_q[b] : a_pick[b];
    assign tc_c_rd_req[b] = c_hold_v_q[b] ? c_hold_q[b] : c_pick[b];
    assign tc_scale_rd_req[b] = scale_hold_v_q[b] ? scale_hold_q[b] : scale_pick[b];
  end
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      a_hold_v_q <= '0;
      c_hold_v_q <= '0;
      scale_hold_v_q <= '0;
    end else begin
      a_hold_v_q <= tc_a_rd_req_valid & ~tc_a_rd_req_ready;
      c_hold_v_q <= tc_c_rd_req_valid & ~tc_c_rd_req_ready;
      scale_hold_v_q <= tc_scale_rd_req_valid & ~tc_scale_rd_req_ready;
      a_hold_q <= tc_a_rd_req;
      c_hold_q <= tc_c_rd_req;
      scale_hold_q <= tc_scale_rd_req;
    end
  end

  // The last successful return ends source protection on the following
  // edge. This is independent of the later release of the actual data slot.
  logic [3:0][1:0] a_cap_set;
  logic [3:0] sa_cap_set;
  logic [3:0][7:0] sb_cap_set;
  logic [15:0][6:0] a_rsp_tag;
  logic [15:0][8:0] scale_rsp_tag;
  logic [15:0][15:0] scale_rsp_data;
  always_comb begin
    a_returns = '0;
    sa_returns = '0;
    sb_returns = '0;
    a_cap_set = '0;
    sa_cap_set = '0;
    sb_cap_set = '0;
    for (int b = 0; b < 16; b++) begin
      a_rsp_tag[b] = tc_a_rd_rsp[b].tag;
      scale_rsp_tag[b] = tc_scale_rd_rsp[b].tag;
      scale_rsp_data[b] = tc_scale_rd_rsp[b].data[32*int'(scale_rsp_tag[b][4:3])+:16];
      if (tc_a_rd_rsp_valid[b]) a_returns[a_rsp_tag[b][4]][a_rsp_tag[b][3]][b[2:0]] = 1'b1;
      if (tc_scale_rd_rsp_valid[b]) begin
        if (scale_rsp_tag[b][8]) sb_returns[scale_rsp_tag[b][5]][b[1:0]] = 1'b1;
        else sa_returns[scale_rsp_tag[b][5]][b[2:0]] = 1'b1;
      end
    end
    for (int i = 0; i < 2; i++) begin
      rec_t r;
      slice_t s;
      r = a_owner[i].rec;
      s = b_owner[i].s;
      if (a_owner[i].valid) begin
        for (int h = 0; h < 2; h++) begin
          if (&(a_rcvd_q[r[0]][h] | a_returns[r[0]][h])) a_cap_set[r][h] = 1'b1;
        end
        if (&(sa_rcvd_q[r[0]] | sa_returns[r[0]])) sa_cap_set[r] = 1'b1;
      end
      if (b_owner[i].valid && (&(sb_rcvd_q[s[0]] | sb_returns[s[0]])))
        sb_cap_set[b_owner[i].rec][s] = 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      a_sent_q <= '0;
      a_rcvd_q <= '0;
      c_sent_q <= '0;
      c_rcvd_q <= '0;
      sa_sent_q <= '0;
      sa_rcvd_q <= '0;
      sb_sent_q <= '0;
      sb_rcvd_q <= '0;
      a_captured_q <= '0;
      sa_captured_q <= '0;
      sb_captured_q <= '0;
    end else begin
      a_rcvd_q <= a_rcvd_q | a_returns;
      sa_rcvd_q <= sa_rcvd_q | sa_returns;
      sb_rcvd_q <= sb_rcvd_q | sb_returns;
      for (int r = 0; r < 4; r++) begin
        if (mma_admit_fire && tail_q == rec_t'(r)) begin
          a_captured_q[r] <= a_cap_set[r];
          sa_captured_q[r] <= sa_cap_set[r];
          sb_captured_q[r] <= sb_cap_set[r];
        end else begin
          a_captured_q[r] <= a_captured_q[r] | a_cap_set[r];
          sa_captured_q[r] <= sa_captured_q[r] | sa_cap_set[r];
          sb_captured_q[r] <= sb_captured_q[r] | sb_cap_set[r];
        end
      end

      // Vivado 2021.2 cannot assign a variable part-select of packed rows
      // after a dynamic index. Each half still captures on the return edge.
      if (tc_smem_rd_rsp_valid && !smem_rsp_tag[2]) begin
        if (smem_rsp_tag[0]) a_q[smem_rsp_tag[1]][7:4] <= tc_smem_rd_rsp.data;
        else a_q[smem_rsp_tag[1]][3:0] <= tc_smem_rd_rsp.data;
      end
      for (int b = 0; b < 16; b++) begin
        if (tc_c_rd_req_valid[b] && tc_c_rd_req_ready[b])
          c_sent_q[tc_c_rd_req[b].tag[3]][b[2:0]] <= 1'b1;
        if (tc_a_rd_req_valid[b] && tc_a_rd_req_ready[b])
          a_sent_q[tc_a_rd_req[b].tag[4]][tc_a_rd_req[b].tag[3]][b[2:0]] <= 1'b1;
        if (tc_scale_rd_req_valid[b] && tc_scale_rd_req_ready[b]) begin
          if (tc_scale_rd_req[b].tag[8])
            sb_sent_q[tc_scale_rd_req[b].tag[5]][b[1:0]] <= 1'b1;
          else sa_sent_q[tc_scale_rd_req[b].tag[5]][b[2:0]] <= 1'b1;
        end
        if (tc_c_rd_rsp_valid[b]) begin
          c_rcvd_q[tc_c_rd_rsp[b].tag[3]][b[2:0]] <= 1'b1;
          c_q[tc_c_rd_rsp[b].tag[3]][b[2:0]] <= tc_c_rd_rsp[b].data;
        end
        if (tc_a_rd_rsp_valid[b])
          a_q[a_rsp_tag[b][4]][b[2:0]][128*int'(a_rsp_tag[b][3])+:128] <= tc_a_rd_rsp[b].data;
        if (tc_scale_rd_rsp_valid[b]) begin
          if (scale_rsp_tag[b][8]) sb_q[scale_rsp_tag[b][5]][b[1:0]] <= scale_rsp_data[b];
          else sa_q[scale_rsp_tag[b][5]][b[2:0]] <= scale_rsp_data[b];
        end
      end
      if (end_slice) begin
        sb_sent_q[s_q[0]] <= '0;
        sb_rcvd_q[s_q[0]] <= '0;
        if (cmd.accum) begin
          c_sent_q[s_q[0]] <= '0;
          c_rcvd_q[s_q[0]] <= '0;
        end
      end
      if (end_cmd) begin
        a_sent_q[exec_q[0]] <= '0;
        a_rcvd_q[exec_q[0]] <= '0;
        sa_sent_q[exec_q[0]] <= '0;
        sa_rcvd_q[exec_q[0]] <= '0;
      end
    end
  end

  logic [1:0] credits_q, d_occupancy;
  logic [DOT_P-1:0][255:0] a;
  logic [DOT_P-1:0][15:0] sa;
  logic [DOT_P-1:0][31:0] c;
  logic [255:0] b_col;
  logic [1:0] a_ready;
  logic b_ready, operands_ready;
  dot_tag_t beat_tag;
  always_comb begin
    logic [7:0][255:0] a_rows;
    logic [3:0][255:0] b_columns;
    a_rows = a_q[exec_q[0]];
    a_ready = a_line_rcvd_q[exec_q[0]];
    b_columns = b_q[s_q[0]];
    b_ready = b_line_rcvd_q[s_q[0]];
    // Direct-enabled builds consume every operand from a completed slot.
    // Capture SMEM at g+1 and first use it at g+2, including contiguous
    // layouts. Only the original engine forwards returns into the dots.
    if (!ENABLE_DIRECT && tc_smem_rd_rsp_valid && !raw_rsp && smem_rsp_tag[4:3] == exec_q) begin
      if (!smem_rsp_tag[2]) begin
        if (smem_rsp_tag[0]) a_rows[7:4] = tc_smem_rd_rsp.data;
        else a_rows[3:0] = tc_smem_rd_rsp.data;
        a_ready[smem_rsp_tag[0]] = 1'b1;
      end else if (smem_rsp_tag[1] == s_q[0]) begin
        b_columns = tc_smem_rd_rsp.data;
        b_ready = 1'b1;
      end
    end
    b_col = b_columns[j_q];
    for (int p = 0; p < DOT_P; p++) begin
      logic [2:0] row;
      row = 3'(DOT_P*int'(u_q) + p);
      a[p] = a_rows[row];
      sa[p] = sa_q[exec_q[0]][row];
      c[p] = cmd.accum ? c_q[s_q[0]][row][j_q] : 32'd0;
    end
  end
  assign operands_ready = executing && b_ready &&
      (cmd.a_tmem ? (&a_rcvd_q[exec_q[0]]) : (&a_ready)) &&
      (!cmd.accum || (&c_rcvd_q[s_q[0]])) &&
      (cmd.fmt != 2'd2 || ((&sa_rcvd_q[exec_q[0]]) && (&sb_rcvd_q[s_q[0]]))) &&
      (!first_beat || credits_q != '0);
  assign beat_tag = {exec_q, cmd.d_rg, cmd.d_col[8:2] + 7'(s_q), last_s, j_q, u_q, last_beat};
  assign wide_beat = {beat_tag, cmd.fmt[0], a, b_col, c};
  assign fp4_beat = {beat_tag, a, b_col, sa, sb_q[s_q[0]][j_q], c};
  // Suppress the request itself, so the held cursor cannot feed a short
  // leaf on the one edge reserved by an older six-cycle K32 return.
  assign wide_beat_valid = operands_ready && !block_short && !cmd.fmt[1];
  assign fp4_beat_valid = operands_ready && !block_short && !fp4_owned_i && cmd.fmt == 2'd2;
  assign k32_beat_valid = operands_ready && cmd.fmt == 2'd3;
  assign wide_beat_o = wide_beat_valid && wide_beat_ready;
  assign fp4_beat_o = fp4_beat_valid && fp4_beat_ready;

  d_slice_req_t d_head;
  logic d_valid, pop;
  logic [7:0] pending_q, remaining;
  logic [15:0] wr_fire;
  logic d_group;
  slice_t d_s;
  blackwell_fifo #(.DEPTH(2), .WIDTH($bits(d_slice_req_t))) d_fifo (
    .clk, .rst_n(rst_n && !cta_clear),
    .in_valid(d_slice_valid), .in_ready(d_slice_ready), .in_payload(d_slice),
    .out_valid(d_valid), .out_ready(pop), .out_payload(d_head), .occupancy(d_occupancy)
  );
  assign d_group = d_head.cb[0] ^ d_head.rg[0];
  assign d_s = 3'(d_head.cb - rec_cmd_q[d_head.rec_id].d_col[8:2]);
  for (genvar b = 0; b < 16; b++) begin : g_d
    localparam logic [2:0] ROW = 3'(b % 8);
    assign tc_d_wr_req_valid[b] = d_valid && d_group == 1'(b / 8) && pending_q[ROW];
    assign tc_d_wr_req[b] = {d_head.rg, d_head.cb[6:1], 4'hf, d_head.data[ROW],
                             d_head.rec_id, d_s, ROW};
  end
  assign wr_fire = tc_d_wr_req_valid & tc_d_wr_req_ready;
  assign remaining = pending_q & ~(wr_fire[7:0] | wr_fire[15:8]);
  assign pop = d_valid && remaining == '0;
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      pending_q <= '1;
      credits_q <= 2'd2;
    end else begin
      pending_q <= pop ? 8'hff : remaining;
      credits_q <= credits_q + 2'(pop) - 2'(first_beat && issue);
    end
  end
  assign tc_d_wr_ack_ready = '1;
  assign d_ack_count_o = 5'($countones(tc_d_wr_ack_valid));
  always_comb begin
    slice_ack_d = slice_ack_q;
    for (int b = 0; b < 16; b++)
      if (tc_d_wr_ack_valid[b])
        slice_ack_d[tc_d_wr_ack[b][7:6]][tc_d_wr_ack[b][5:3]][b[2:0]] = 1'b1;
    engine_done_mask = rec_valid_q & rec_exec_done_q & ~rec_terminal_q;
    for (int r = 0; r < 4; r++)
      for (int s = 0; s < 8; s++)
        if (s[2:0] <= last_slice(rec_cmd_q[r]) && !(&slice_ack_d[r][s]))
          engine_done_mask[r] = 1'b0;
  end

`ifndef SYNTHESIS
  logic [1:0] inflight_q;
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) inflight_q <= '0;
    else begin
      inflight_q <= inflight_q + 2'(first_beat && issue) - 2'(d_slice_valid && d_slice_ready);
      assert (rec_count_q <= 3'd4 && int'(rec_count_q) == $countones(rec_valid_q));
      assert (credits_q <= 2'd2 && int'(credits_q) + int'(d_occupancy) + int'(inflight_q) == 2);
      assert (!d_slice_valid || d_slice_ready);
      assert (!direct_busy || mma_any_live);
      assert (!raw_ready || raw_valid);
      if (ENABLE_DIRECT && (wide_beat_valid || fp4_beat_valid || k32_beat_valid)) begin
        assert (b_line_rcvd_q[s_q[0]] && b_col == b_q[s_q[0]][j_q]);
        if (!cmd.a_tmem) assert (&a_line_rcvd_q[exec_q[0]]);
        for (int p = 0; p < DOT_P; ++p)
          assert (a[p] == a_q[exec_q[0]][DOT_P*int'(u_q)+p]);
      end
      if (copy_valid && copy_ready) begin
        assert (!b_line_rcvd_q[copy_idx[0]]);
        assert (!end_slice || s_q[0] != copy_idx[0]);
        assert (!tc_smem_rd_rsp_valid || !smem_rsp_tag[2] || raw_rsp);
      end
      assert (mma_any_live || (dot_empty_i && !d_valid));
      assert (!(|(engine_done_mask & rec_terminal_q)));
      if (mma_admit_fire) begin
        assert (!rec_valid_q[tail_q] && mma_cmd.n_code != 2'd3);
        assert (mma_cmd.d_col[1:0] == '0 && (mma_cmd.layout != 0 || mma_cmd.b_offset[6:0] == '0));
        assert ({1'b0, mma_cmd.d_col} + (10'd8 << mma_cmd.n_code) <= 10'd512);
        assert (mma_cmd.a_tmem ? (mma_cmd.a_addr <= 16'd504 && mma_cmd.a_addr[1:0] == '0) :
                (mma_cmd.a_addr[6:0] == '0 && mma_cmd.a_addr <= 16'd65280));
      end
      for (int b = 0; b < 16; b++) begin
        if (tc_d_wr_ack_valid[b]) begin
          assert (rec_valid_q[tc_d_wr_ack[b][7:6]] && tc_d_wr_ack[b][2:0] == b[2:0]);
          assert (!slice_ack_q[tc_d_wr_ack[b][7:6]][tc_d_wr_ack[b][5:3]][b[2:0]]);
        end
        if (tc_a_rd_rsp_valid[b]) assert (rec_valid_q[tc_a_rd_rsp[b].tag[6:5]]);
        if (tc_scale_rd_rsp_valid[b]) assert (rec_valid_q[tc_scale_rd_rsp[b].tag[7:6]]);
        if (tc_c_rd_rsp_valid[b]) begin
          assert (rec_valid_q[tc_c_rd_rsp[b].tag[5:4]]);
          assert (!c_rcvd_q[tc_c_rd_rsp[b].tag[3]][b[2:0]]);
        end
      end
    end
  end
`endif
endmodule
