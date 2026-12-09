// One pending request and one independent writeback holding register per warp.
module openbpu4_cmd_router import openbpu4_pkg::*; #(
  parameter bit ENABLE_IDX = 1'b0
) (
  input logic clk, rst_n,
  input logic [63:0] ddr_bytes_i,
  input logic [7:0] req_valid,
  output logic [7:0] req_ready,
  input custom2_req_t [7:0] req,
  output logic [7:0] rsp_valid,
  input logic [7:0] rsp_ready,
  output custom2_sync_rsp_t [7:0] rsp,
  output logic [7:0] warp_waiting_o, warp_woke_o,
  input logic lsu_smem_store_inflight_i, lsu_gmem_store_inflight_i,
  input logic cta_close_req_i,
  output logic cta_close_ack_o, cta_clear_o,

  input logic idx_probe_done, idx_probe_ok, idx_busy_i, idx_drained_i, dot_empty_i,
  input logic [15:0] idx_claimable_i, bar_parity_i, idx_locked_i,
  output logic idx_probe_req, idx_probe_abort, idx_start_valid,
  output idx_start_t idx_start,
  output logic idx_step1_reject_o, idx_pending_o,

  output logic mma_cmd_valid,
  input logic mma_cmd_ready,
  output mma_cmd_t mma_cmd,
  output logic [1:0] win_qry_rg,
  output logic [8:0] win_qry_col,
  output logic win_qry_is_ld16,
  input logic mma_live_rd_overlap, mma_live_wr_overlap, mma_any_live_i,
  output logic commit_req_valid,
  input logic commit_req_ready,
  output commit_req_t commit_req,
  input logic commit_any_live_i,

  input logic [3:0][511:0] valid_map_i,
  output logic mma_valid_set_en,
  output logic [1:0] mma_valid_d_rg,
  output logic [8:0] mma_valid_d_col,
  output logic [1:0] mma_valid_n_code,
  input logic tmem_drained_i,
  output logic win_cmd_valid,
  input logic win_cmd_ready,
  output win_cmd_t win_cmd,
  input win_active_t win_active_i,
  input logic win_drained_i,

  output logic dxa_desc_wr_valid,
  output dxa_desc_wr_t dxa_desc_wr,
  input logic [7:0] dxa_desc_valid_i,
  input dxa_desc_t [7:0] dxa_desc_i,
  output logic dxa_issue_req_valid,
  input logic dxa_issue_req_ready,
  output dxa_issue_req_t dxa_issue_req,
  input logic [15:0][12:0] dxa_pending_lines_i,
  input logic dxa_drained_i,

  output logic bar_router_req_valid,
  output bar_router_req_t bar_router_req,
  input bar_router_rsp_t bar_router_rsp,
  input logic [15:0][24:0] bar_tx_bytes_i,
  input logic [15:0] bar_valid_i, bar_can_arrive_i,
  input logic [7:0] bar_warp_waiting_i, bar_warp_woke_i,
  input logic bar_drained_i,
  input logic smem_lsu_wr_drained_i, smem_drained_i,
  output logic smem_fence_fire_o,
  output logic l1d_fence_req_valid,
  input logic l1d_fence_req_ready, l1d_fence_done_i
);
  localparam logic [3:0] Mma = 4'h0, Commit = 4'h1, WaitMma = 4'h2, Read = 4'h3,
                         Desc = 4'h4, Issue = 4'h5, Ld16 = 4'h6, St16 = 4'h7,
                         Init = 4'h8, ExpectTx = 4'h9, Arrive = 4'ha, Test = 4'hb,
                         PhaseWait = 4'hc, WaitDxa = 4'hd, FenceSmem = 4'he, FenceGmem = 4'hf;
  typedef enum logic [2:0] {Idle, MmaDrain, DxaDrain, SmemDrain, GmemDrain} drain_t;
  custom2_req_t [7:0] req_q;
  custom2_sync_rsp_t [7:0] held_q;
  custom2_sync_rsp_t decision;
  drain_t [7:0] drain_q;
  drain_t park_kind;
  logic [7:0] pending_q, held_valid_q, candidate, probe_candidates, eligible;
  logic [7:0] drain_active, drain_woke, static_ok, dynamic_ok, is_window;
  logic [7:0][3:0] opcode;
  mma_cmd_t [7:0] decoded;
  logic [3:0][127:0] valid_blk;
  dxa_desc_t picked_desc;
  logic [66:0] picked_offset;
  logic win_read_ok, decision_park;
  logic [31:0] decision_status;
  logic [2:0] rr_q, probe_rr_q, probe, winner;
  logic have_probe, blocked, selected, accepted, closing_q, drained;
  logic mma_idle, smem_idle;
  idx_probe_ctx_t probe_ctx_q;
  logic [7:0] owns, visit2, non_native, idx_static_ok;
  logic probe_valid_q, first_visit, final_visit, claim_ok;
  custom2_req_t picked;
  logic [3:0] cmd;

  function automatic logic [2:0] first_from(input logic [7:0] mask, input logic [2:0] start);
    logic [2:0] result;
    result = start;
    for (int k = 7; k >= 0; k--)
      if (mask[start + 3'(k)]) result = start + 3'(k);
    return result;
  endfunction

  function automatic mma_cmd_t decode_mma(input logic [2:0] w, input custom2_req_t r);
    return {w, r.rs2[19:18], r.rs2[17:16], r.rs2[20], r.rs2[21], r.rs1[17:16],
            r.rs1[15:0], r.rs2[15:0], r.rs1[34:24], r.rs1[50:40], r.rs2[50:40]};
  endfunction

  // Use exclusive 10-bit endpoints so column 511 can be the last valid cell.
  function automatic logic overlap(input logic [1:0] rg, input logic [8:0] lo,
      input logic [9:0] hi, input logic [1:0] other_rg, input logic [8:0] other_lo,
      input logic [9:0] other_hi);
    return rg == other_rg && {1'b0, lo} < other_hi && {1'b0, other_lo} < hi;
  endfunction

  function automatic logic source_overlap(input mma_cmd_t m, input logic [1:0] rg,
      input logic [8:0] lo, input logic [9:0] hi);
    return (m.a_tmem && overlap(rg, lo, hi, m.a_rg, m.a_addr[8:0],
                                {1'b0, m.a_addr[8:0]} + 10'd8)) ||
           (m.fmt == 2'd2 &&
            (overlap(rg, lo, hi, m.sa_rg, m.sa_col, {1'b0, m.sa_col} + 10'd1) ||
             overlap(rg, lo, hi, m.sb_rg, m.sb_col, {1'b0, m.sb_col} + (10'd1 << m.n_code))));
  endfunction

  function automatic logic window_hazard(input mma_cmd_t m, input win_active_t win);
    logic [9:0] win_end, d_end;
    win_end = {1'b0, win.col_hi} + 10'd1;
    d_end = {1'b0, m.d_col} + (10'd8 << m.n_code);
    return win.busy && (overlap(win.rg, win.col_lo, win_end, m.d_rg, m.d_col, d_end) ||
                        (win.is_st16 && source_overlap(m, win.rg, win.col_lo, win_end)));
  endfunction

  function automatic logic legal_mma(input custom2_req_t r, input mma_cmd_t m);
    logic [9:0] d_end, sb_end;
    logic [16:0] b_end;
    d_end = {1'b0, m.d_col} + (10'd8 << m.n_code);
    sb_end = {1'b0, m.sb_col} + (10'd1 << m.n_code);
    b_end = {1'b0, m.b_offset} + (17'd256 << m.n_code);
    return {r.rs1[63:51], r.rs1[39:35], r.rs1[23:18], r.rs2[63:51], r.rs2[39:22]} == '0 &&
           m.n_code != 2'd3 && m.fmt != 2'd3 && m.d_col[1:0] == '0 && d_end <= 10'd512 &&
           m.b_offset[6:0] == '0 && b_end <= 17'd65536 &&
           (m.a_tmem ? (m.a_addr[1:0] == '0 && m.a_addr <= 16'd504) :
                       (m.a_rg == '0 && m.a_addr[6:0] == '0 && m.a_addr <= 16'd65280)) &&
           (m.fmt == 2'd2 ? sb_end <= 10'd512 : {m.sa_rg, m.sa_col, m.sb_rg, m.sb_col} == '0) &&
           !source_overlap(m, m.d_rg, m.d_col, d_end);
  endfunction

  // Pre-reduce 4-column blocks so MMA validity avoids wide slices and OOB selects.
  always_comb begin
    for (int rg = 0; rg < 4; rg++) begin
      for (int blk = 0; blk < 128; blk++) begin
        valid_blk[rg][blk] = &valid_map_i[rg][4*blk+:4];
      end
    end
  end

  function automatic logic valid_sources(input mma_cmd_t m, input logic [3:0][127:0] blk_map,
      input logic [3:0][511:0] bitmap);
    logic [127:0] c_shift, a_shift;
    logic [511:0] sb_shift;
    logic c_valid, a_valid, sb_valid;
    c_shift = blk_map[m.d_rg] >> m.d_col[8:2];
    a_shift = blk_map[m.a_rg] >> m.a_addr[8:2];
    sb_shift = bitmap[m.sb_rg] >> m.sb_col;
    case (m.n_code)
      2'd0: begin
        c_valid = &c_shift[1:0];
        sb_valid = sb_shift[0];
      end
      2'd1: begin
        c_valid = &c_shift[3:0];
        sb_valid = &sb_shift[1:0];
      end
      default: begin
        c_valid = &c_shift[7:0];
        sb_valid = &sb_shift[3:0];
      end
    endcase
    a_valid = &a_shift[1:0];
    return (!m.accum || c_valid) && (!m.a_tmem || a_valid) &&
           (m.fmt != 2'd2 || (bitmap[m.sa_rg][m.sa_col] && sb_valid));
  endfunction

  function automatic logic legal_static(input logic [3:0] op, input custom2_req_t r,
      input mma_cmd_t m, input logic [63:0] aperture);
    logic [63:0] a, b;
    logic [64:0] limit;
    logic ok;
    a = r.rs1;
    b = r.rs2;
    limit = {1'b0, a} + {27'b0, b[47:16], 6'b0};
    case (op)
      Mma: ok = legal_mma(r, m);
      Commit: ok = a[63:4] == '0 && b == '0;
      Read, Ld16, St16: ok = a[63:18] == '0 && a[15:9] == '0 && b == '0 &&
                             (op == Read || a[8:0] <= 9'd496);
      Desc: ok = !b[5] && b[63:48] == '0 && a[5:0] == '0 && b[15:6] != '0 &&
                 b[15:6] <= 10'd512 && b[47:16] >= {21'd0, b[15:6], 1'b0} &&
                 a >= DdrBase && limit <= {1'b0, DdrBase} + {1'b0, aperture};
      Issue: ok = a[63:24] == '0 && a[6:0] == '0 && (a[23] || a[22:19] == '0);
      Init: ok = a[63:4] == '0 && b[63:8] == '0 && b[7:0] != '0;
      ExpectTx, Arrive: ok = a[63:4] == '0 && b[63:24] == '0;
      Test, PhaseWait: ok = a[63:4] == '0 && b[63:1] == '0;
      default: ok = a == '0 && b == '0;
    endcase
    return ok && (&r.simt_mask) && r.rs1_uniform && r.rs2_uniform;
  endfunction

  assign req_ready = ~pending_q & {8{!closing_q}} &
                     ~(ENABLE_IDX ? (owns | held_valid_q) : 8'd0);
  assign idx_pending_o = ENABLE_IDX && (probe_valid_q || |(pending_q & non_native));
  assign candidate = pending_q & ~held_valid_q;
  for (genvar w = 0; w < 8; w++) begin : gen_decode
    assign owns[w] = probe_valid_q && probe_ctx_q.wid == 3'(w);
    assign visit2[w] = owns[w] && idx_probe_done && !held_valid_q[w];
    assign non_native[w] = req_q[w].funct7_lo[1];
    assign idx_static_ok[w] = ENABLE_IDX && req_q[w].funct7_lo == 2'd3 &&
                              req_q[w].funct3 == 3'd0 && (&req_q[w].simt_mask) &&
                              req_q[w].rs1_uniform && req_q[w].rs2_uniform &&
                              req_q[w].rs1 == SmemBase + 64'hff80 && req_q[w].rs2[63:6] == '0;
    assign opcode[w] = {req_q[w].funct7_lo[0], req_q[w].funct3};
    assign decoded[w] = decode_mma(3'(w), req_q[w]);
    assign static_ok[w] = !non_native[w] &&
                          legal_static(opcode[w], req_q[w], decoded[w], ddr_bytes_i);
    assign is_window[w] = !non_native[w] &&
                          (opcode[w] == Read || opcode[w] == Ld16 || opcode[w] == St16);
  end

  // A single dependency query serves the legal window candidates. A blocked
  // probe rotates independently so a disjoint sibling can reach arbitration.
  assign probe_candidates = candidate & static_ok & is_window;
  assign have_probe = win_cmd_ready && (|probe_candidates);
  assign probe = first_from(probe_candidates, probe_rr_q);
  assign win_qry_rg = req_q[probe].rs1[17:16];
  assign win_qry_col = req_q[probe].rs1[8:0];
  assign win_qry_is_ld16 = opcode[probe] != Read;
  assign blocked = opcode[probe] == St16 ? mma_live_wr_overlap : mma_live_rd_overlap;

  always_comb begin
    for (int w = 0; w < 8; w++) begin
      logic [63:0] a;
      logic [66:0] offset;
      logic [3:0] slot;
      logic [13:0] lines;
      logic signed [25:0] balance;
      logic hazard, capacity;
      dxa_desc_t desc;
      a = req_q[w].rs1;
      slot = a[22:19];
      desc = dxa_desc_i[a[18:16]];
      offset = {3'd0, req_q[w].rs2} << desc.elem_log2;
      lines = {1'b0, dxa_pending_lines_i[slot]} + {4'd0, desc.tile_lines};
      balance = $signed({bar_tx_bytes_i[slot][24], bar_tx_bytes_i[slot]}) -
                $signed({5'd0, lines, 7'd0});
      hazard = 1'b0;
      capacity = 1'b1;
      dynamic_ok[w] = 1'b1;
      if (!non_native[w]) case (opcode[w])
        Mma: begin
          capacity = mma_cmd_ready;
          hazard = window_hazard(decoded[w], win_active_i);
          dynamic_ok[w] = valid_sources(decoded[w], valid_blk, valid_map_i);
        end
        Commit: begin
          capacity = commit_req_ready;
          dynamic_ok[w] = bar_can_arrive_i[a[3:0]];
        end
        Read, Ld16, St16: begin
          hazard = !have_probe || probe != 3'(w) || blocked;
        end
        Issue: begin
          capacity = dxa_issue_req_ready;
          dynamic_ok[w] = dxa_desc_valid_i[a[18:16]] && offset[66:64] == '0 && offset[5:0] == '0 &&
                          {1'b0, offset[63:6]} + {48'd0, desc.tile_lines, 1'b0} <=
                          {27'd0, desc.total_bursts} &&
                          {2'd0, a[15:7]} + {1'b0, desc.tile_lines} <= 11'd512 &&
                          (!a[23] || (bar_valid_i[slot] && !(ENABLE_IDX && idx_locked_i[slot]) &&
                                      balance >= -26'sd16777216));
        end
        FenceGmem: capacity = !lsu_gmem_store_inflight_i && l1d_fence_req_ready;
        default: ;
      endcase
      eligible[w] = visit2[w] || (candidate[w] && (non_native[w] ?
                    (!idx_static_ok[w] || (!probe_valid_q && !idx_busy_i)) :
                    (!static_ok[w] || (!hazard && (!dynamic_ok[w] || capacity)))));
    end
  end

  assign selected = |eligible;
  assign winner = first_from(eligible, rr_q);
  assign picked = req_q[winner];
  // A first visit consumes the request without answering it. The second
  // competes in the same arbitration using only the retained context.
  assign first_visit = selected && candidate[winner] && idx_static_ok[winner];
  assign final_visit = selected && visit2[winner];
  assign claim_ok = idx_probe_ok && idx_claimable_i[probe_ctx_q.slot] &&
                    bar_parity_i[probe_ctx_q.slot] == probe_ctx_q.parity;
  assign idx_probe_req = rst_n && first_visit;
  assign idx_start_valid = rst_n && final_visit && claim_ok;
  assign idx_probe_abort = rst_n && final_visit && !claim_ok;
  assign idx_step1_reject_o = ENABLE_IDX && rst_n && selected && candidate[winner] &&
                              non_native[winner] && !idx_static_ok[winner];
  assign idx_start = {probe_ctx_q.wid, probe_ctx_q.slot, probe_ctx_q.dest, probe_ctx_q.parity};

  always_ff @(posedge clk) begin
    if (!rst_n || final_visit) begin
      probe_valid_q <= 1'b0;
      probe_ctx_q <= '0;
    end else if (first_visit) begin
      probe_valid_q <= 1'b1;
      probe_ctx_q <= {winner, picked.rd, picked.rs2[3:0], picked.rs2[4], picked.rs2[5]};
    end
  end

  assign cmd = opcode[winner];
  assign picked_desc = dxa_desc_i[picked.rs1[18:16]];
  assign picked_offset = {3'd0, picked.rs2} << picked_desc.elem_log2;
  assign win_read_ok = (cmd != Read) || valid_map_i[picked.rs1[17:16]][picked.rs1[8:0]];
  assign accepted = selected && candidate[winner] && static_ok[winner] &&
                    dynamic_ok[winner] && win_read_ok;
  assign mma_cmd_valid = accepted && cmd == Mma;
  assign mma_cmd = decoded[winner];
  assign mma_valid_set_en = mma_cmd_valid && mma_cmd_ready;
  assign mma_valid_d_rg = mma_cmd.d_rg;
  assign mma_valid_d_col = mma_cmd.d_col;
  assign mma_valid_n_code = mma_cmd.n_code;
  assign commit_req_valid = accepted && cmd == Commit;
  assign commit_req = {winner, picked.rs1[3:0]};
  assign win_cmd_valid = accepted && is_window[winner];
  assign win_cmd = {winner, picked.rd, cmd == Read ? 2'd2 : (cmd == St16 ? 2'd1 : 2'd0),
                    picked.rs1[17:16], picked.rs1[8:0]};
  assign dxa_desc_wr_valid = accepted && cmd == Desc;
  assign dxa_desc_wr = {picked.rs2[2:0], picked.rs2[4:3], picked.rs2[15:6],
                        picked.rs2[47:16], picked.rs1};
  assign dxa_issue_req_valid = accepted && cmd == Issue;
  assign dxa_issue_req = {picked_desc.global_base + picked_offset[63:0],
                          picked.rs1[15:7], picked_desc.tile_lines,
                          picked.rs1[23], picked.rs1[22:19]};
  assign bar_router_req_valid = accepted && cmd >= Init && cmd <= PhaseWait;
  assign bar_router_req = {picked.funct3, winner, picked.rs1[3:0], picked.rs2[23:0]};
  assign smem_fence_fire_o = accepted && cmd == FenceSmem;
  assign l1d_fence_req_valid = accepted && cmd == FenceGmem;

  assign mma_idle = !mma_any_live_i && !commit_any_live_i;
  assign smem_idle = smem_lsu_wr_drained_i && !lsu_smem_store_inflight_i;
  always_comb begin
    park_kind = Idle;
    if (accepted) begin
      case (cmd)
        WaitMma: if (!mma_idle) park_kind = MmaDrain;
        WaitDxa: if (!dxa_drained_i) park_kind = DxaDrain;
        FenceSmem: if (!smem_idle) park_kind = SmemDrain;
        FenceGmem: park_kind = GmemDrain;
        default: ;
      endcase
    end
  end
  assign decision_park = bar_router_req_valid ? bar_router_rsp.park_warp : (park_kind != Idle);
  assign decision_status = bar_router_req_valid ? bar_router_rsp.status :
                                                  (accepted ? 32'd0 : 32'hffff_ffff);
  assign decision = final_visit ?
                    {probe_ctx_q.wid, probe_ctx_q.rd, 2'b00, claim_ok ? 32'd0 : 32'hffff_ffff} :
                    {winner, picked.rd, win_cmd_valid, decision_park, decision_status};

  always_comb begin
    for (int w = 0; w < 8; w++) begin
      drain_active[w] = drain_q[w] != Idle;
      case (drain_q[w])
        MmaDrain: drain_woke[w] = mma_idle;
        DxaDrain: drain_woke[w] = dxa_drained_i;
        SmemDrain: drain_woke[w] = smem_idle;
        GmemDrain: drain_woke[w] = l1d_fence_done_i;
        default: drain_woke[w] = 1'b0;
      endcase
    end
  end
  assign warp_waiting_o = bar_warp_waiting_i | drain_active;
  assign warp_woke_o = bar_warp_woke_i | drain_woke;
  assign drained = pending_q == '0 && held_valid_q == '0 && drain_active == '0 &&
                   mma_idle && dxa_drained_i && win_drained_i && bar_drained_i &&
                   smem_drained_i && tmem_drained_i &&
                   (!ENABLE_IDX || (!probe_valid_q && !idx_busy_i && idx_drained_i && dot_empty_i));

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rr_q <= '0;
      probe_rr_q <= '0;
      closing_q <= 1'b0;
      cta_clear_o <= 1'b0;
      cta_close_ack_o <= 1'b0;
    end else begin
      cta_clear_o <= closing_q && drained;
      cta_close_ack_o <= closing_q && drained;
      if (closing_q && drained) closing_q <= 1'b0;
      else if (cta_close_req_i && !cta_close_ack_o) closing_q <= 1'b1;
      if (have_probe) begin
        if (blocked || (selected && winner == probe)) probe_rr_q <= probe + 3'd1;
        else probe_rr_q <= probe;
      end
      if (selected) rr_q <= winner + 3'd1;
    end
  end

  for (genvar w = 0; w < 8; w++) begin : gen_warp_q
    logic warp_hit, consume;
    assign consume = selected && winner == 3'(w) && candidate[w];
    assign warp_hit = (consume && !first_visit) || (final_visit && owns[w]);
    assign rsp_valid[w] = (!ENABLE_IDX || rst_n) && (held_valid_q[w] || warp_hit);
    assign rsp[w] = warp_hit ? decision : held_q[w];
    always_ff @(posedge clk) begin
      if (!rst_n) begin
        pending_q[w] <= 1'b0;
        req_q[w] <= '0;
        held_q[w] <= '0;
        held_valid_q[w] <= 1'b0;
        drain_q[w] <= Idle;
      end else begin
        if (req_ready[w] && req_valid[w]) req_q[w] <= req[w];
        if (consume) pending_q[w] <= 1'b0;
        else if (req_ready[w] && req_valid[w]) pending_q[w] <= 1'b1;

        if (warp_hit && !rsp_ready[w]) begin
          held_q[w] <= decision;
          held_valid_q[w] <= 1'b1;
        end else if (held_valid_q[w] && rsp_ready[w]) begin
          held_valid_q[w] <= 1'b0;
        end

        if (warp_hit && park_kind != Idle) drain_q[w] <= park_kind;
        else if (drain_woke[w]) drain_q[w] <= Idle;
      end
    end
  end

`ifndef SYNTHESIS
  initial assert ($bits(req_q[0]) == 148 && $bits(decision) == 42 && $bits(probe_ctx_q) == 14);
  assert property (@(posedge clk) disable iff (!rst_n)
                   $onehot0({idx_probe_req, idx_start_valid, idx_probe_abort}));
  assert property (@(posedge clk) disable iff (!rst_n) idx_probe_req |->
                   !probe_valid_q && !idx_busy_i && !rsp_valid[winner]);
  assert property (@(posedge clk) disable iff (!rst_n) idx_start_valid || idx_probe_abort |->
                   probe_valid_q && idx_probe_done && rsp_valid[probe_ctx_q.wid]);
  assert property (@(posedge clk) disable iff (!rst_n) selected |-> !held_valid_q[winner]);
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear_o |->
                   drained && !probe_valid_q && !idx_start_valid);
  if (!ENABLE_IDX) begin : gen_disabled
    assert property (@(posedge clk) disable iff (!rst_n)
                     req_ready == (~pending_q & {8{!closing_q}}) &&
                     !(idx_probe_req || idx_start_valid || idx_probe_abort || idx_step1_reject_o));
  end
  assert property (@(posedge clk) disable iff (!rst_n) mma_cmd_valid |->
                   mma_cmd_ready && !window_hazard(mma_cmd, win_active_i));
  assert property (@(posedge clk) disable iff (!rst_n) commit_req_valid |->
                   commit_req_ready && bar_can_arrive_i[commit_req.bar_slot]);
  for (genvar w = 0; w < 8; w++) begin : gen_hold
    assert property (@(posedge clk) disable iff (!rst_n) rsp_valid[w] && !rsp_ready[w] |=>
                     rsp_valid[w] && $stable(rsp[w]));
    assert property (@(posedge clk) disable iff (!rst_n) warp_woke_o[w] |-> warp_waiting_o[w]);
    assert property (@(posedge clk) disable iff (!rst_n) warp_woke_o[w] |=> !warp_waiting_o[w]);
  end
  for (genvar s = 0; s < 16; s++) begin : gen_reservation
    assert property (@(posedge clk) disable iff (!rst_n)
                     $signed({bar_tx_bytes_i[s][24], bar_tx_bytes_i[s]}) -
                     $signed({6'd0, dxa_pending_lines_i[s], 7'd0}) >= -26'sd16777216);
  end
`endif
endmodule
